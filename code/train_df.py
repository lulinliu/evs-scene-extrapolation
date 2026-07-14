"""EVS Diffusion-Forcing trainer (accelerate FSDP, full DiT FT + camera adapter + ray/evidence embeds).

Per step (one cached clip / rank):
  * per-FRAME noise: context frames (first n_ctx_lat) stay clean (t=0); target frames get independent
    t ~ U(0,1). Rectified flow: x_t=(1-t)x0+t*noise, target v=noise-x0, timestep=t*1000.
  * camera latents computed on-GPU from the clip's poses (SimpleAdapter control);
  * ray plucker + evidence loaded from cache (the sensor-token geometry).
  * flow-matching MSE on TARGET frames only (context is conditioning, not a prediction target).
FSDP-safe consolidated checkpoint via accelerator.get_state_dict (guards against block-free saves).

Launch: accelerate launch --config_file <fsdp.yaml> train_df.py --data <cache> --out <run> ...
"""
import os, sys, glob, re, time, argparse
import numpy as np
import torch
from accelerate import Accelerator

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
from evs_model import build_model, camera_latents_from_poses  # noqa: E402

DIT_DIR = os.path.join(SE, "models/Wan2.1-VACE-14B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", default=DIT_DIR)
    ap.add_argument("--size", default="14B")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    acc = Accelerator()
    dev = acc.device
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed + acc.process_index)
    np.random.seed(args.seed)

    files = sorted(glob.glob(os.path.join(args.data, "*.pt")))
    assert files, f"no cached clips in {args.data}"
    mine = files[acc.process_index::acc.num_processes]
    acc.print(f"[data] {len(files)} clips, {len(mine)} on rank {acc.process_index}")

    # build on CPU (bf16), then FSDP-shard via prepare. Full DiT FT + new modules all trainable.
    model, cfg = build_model(args.size, model_dir=args.model_dir, device="cpu",
                             dtype=torch.bfloat16, full_ft=True)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9
    acc.print(f"[model] {args.size} trainable={n_tr:.2f}B  (full DiT FT + camera + ray/evidence)")

    # resume-from-latest (requeue-safe): load newest step*.pt into rank0; sync_module_states broadcasts it.
    def _latest(out):
        cks = glob.glob(os.path.join(out, "step*.pt"))
        if not cks:
            return None, 0
        cks.sort(key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
        return cks[-1], int(re.search(r"step(\d+)", cks[-1]).group(1))
    resume_path, start_step = _latest(args.out)
    if resume_path is not None and acc.is_main_process:
        sd = torch.load(resume_path, map_location="cpu")
        miss, unexp = model.load_state_dict(sd, strict=False)
        assert len(miss) < 5, f"resume key mismatch: {len(miss)} missing e.g. {miss[:5]}"
        print(f"[resume] loaded {resume_path} (step {start_step}) missing={len(miss)} unexpected={len(unexp)}",
              flush=True)
        del sd
    model = acc.prepare(model)
    # foreach=False avoids AdamW's large fused temporary (matters when the shard is big, e.g. few GPUs);
    # negligible cost vs a 14B step.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.0, foreach=False)
    opt = acc.prepare(opt)

    def save(step):
        acc.wait_for_everyone()
        sd = acc.get_state_dict(model)                    # collective: consolidated on main
        if acc.is_main_process:
            p = os.path.join(args.out, f"step{step}.pt")
            torch.save(sd, p)
            gb = os.path.getsize(p) / 1e9
            print(f"[ckpt] saved {p}  ({gb:.1f} GB)", flush=True)
            assert gb > (20 if args.size == "14B" else 2), f"ckpt too small ({gb:.1f}GB) -> block-free save!"
            keep = sorted(glob.glob(os.path.join(args.out, "step*.pt")),
                          key=lambda q: int(re.search(r"step(\d+)", q).group(1)))
            for old in keep[:-3]:                                  # keep last 3 checkpoints
                try:
                    os.remove(old)
                except OSError:
                    pass
        acc.wait_for_everyone()

    model.train()
    step, t0, losses = start_step, time.time(), []
    order = list(range(len(mine)))
    while step < args.steps:
        np.random.shuffle(order)
        for idx in order:
            clip = torch.load(mine[idx], map_location="cpu")
            x0 = clip["latents"].to(dev, torch.bfloat16).unsqueeze(0)      # [1,16,Fl,h,w]
            Fl = x0.shape[2]
            n_ctx = int(clip["n_ctx_lat"])
            cam = camera_latents_from_poses(clip["poses"].numpy(), clip["intr"].numpy(),
                                            int(clip["W"]), int(clip["H"]), Fl,
                                            device=dev, dtype=torch.bfloat16).unsqueeze(0)
            ray = clip["ray"].to(dev, torch.bfloat16).unsqueeze(0)         # [1,L,6]
            evi = clip["evi"].to(dev, torch.bfloat16).unsqueeze(0)         # [1,L]
            ctx = torch.zeros(1, 32, cfg["text_dim"], device=dev, dtype=torch.bfloat16)

            tf = torch.rand(Fl, device=dev)
            tf[:n_ctx] = 0.0                                               # context clean (memory)
            noise = torch.randn_like(x0.float())
            tfb = tf.view(1, 1, Fl, 1, 1)
            x_t = ((1 - tfb) * x0.float() + tfb * noise).to(torch.bfloat16)
            v = (noise - x0.float())
            timestep = (tf * 1000.0).view(1, Fl)

            pred = model(x_t, timestep, ctx, control_camera_latents_input=cam,
                         token_ray_plucker=ray, token_evidence=evi, use_gradient_checkpointing=True)
            err = (pred.float() - v) ** 2
            m = (tf > 0).view(1, 1, Fl, 1, 1).expand_as(err).float()      # loss on target frames only
            loss = (err * m).sum() / m.sum().clamp(min=1.0)

            opt.zero_grad(set_to_none=True)
            acc.backward(loss)
            acc.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1

            if step % args.log_every == 0:
                acc.print(f"[step {step}/{args.steps}] loss={np.mean(losses[-args.log_every:]):.4f} "
                          f"{(time.time()-t0)/step:.2f}s/step")
            if step % args.save_every == 0 or step >= args.steps:
                save(step)
            if step >= args.steps:
                break
    acc.print(f"[done] {step} steps in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
