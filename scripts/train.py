"""Dataset trainer for MCSDF (I2V-14B or VACE). Streams cached clips from --data.

Each cached clip (.pt) is produced by scripts/re10k_cache.py or cache_carla.py and carries
{x0, z_mem, k_tok, context, ref, Xtok, r_conf, slot_P, slot_F, th, tw, N,H,W}.

Example:
  python scripts/train.py --data data/re10k/cache --backbone i2v14b --lora 32 \
         --steps 3000 --out runs/re10k_i2v14b
"""
import os, sys, time, glob, random, argparse, numpy as np, torch
import torch.distributed as dist
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
from PIL import Image
from mcsdf import model as M
from mcsdf.sampling import up2, to_img, prep_cond, fwd, sample, mem_source


def train_step(pipe, d, unknown_w, lam):
    """Flow from the memory-informed source to x0 (matches the sampler): the model learns to CLEAN
    the splat where known and GENERATE where unknown. Unknown tokens are up-weighted to force
    generation quality (the half that a plain splat baseline cannot provide)."""
    x0 = d["x0"]; C, F, h, w = x0.shape[1:]; th, tw = d["th"], d["tw"]; L = F * th * tw
    K = d["k"]
    src = mem_source(d, lam)                                       # known<-z_mem, unknown<-noise
    tbar = torch.rand(F, 1, 1, device=x0.device)                  # per-frame t + mild jitter, full range
    t_tok = (tbar + 0.05 * torch.randn(F, th, tw, device=x0.device)).clamp(0.0, 1.0)
    t_lat = up2(t_tok)[None, None].expand(1, C, F, h, w)
    x_t = ((1 - t_lat) * x0 + t_lat * src).to(torch.bfloat16)
    v = src - x0
    pred = fwd(pipe, d, x_t, t_tok.reshape(1, L) * 1000, grad_ckpt=True)
    wlat = up2(1.0 + (unknown_w - 1.0) * (1 - K))[None, None].expand(1, C, F, h, w)
    return ((pred.float() - v) ** 2 * wlat).mean() / wlat.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir of *.pt caches (or comma-sep files)")
    ap.add_argument("--backbone", default="i2v14b", choices=["vace13b", "vace14b", "i2v14b"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora", type=int, default=32)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--unknown_w", type=float, default=4.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--viz_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # optional 2+ GPU data parallelism (torchrun): manual grad all-reduce (works with custom forward)
    world = int(os.environ.get("WORLD_SIZE", 1)); rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0)); ddp = world > 1
    if ddp:
        dist.init_process_group("nccl"); torch.cuda.set_device(local); dev = f"cuda:{local}"
    else:
        dev = "cuda"
    is_main = rank == 0
    random.seed(1234 + rank)                                   # each rank draws different clips
    if is_main: os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(f"{args.data}/*.pt")) if os.path.isdir(args.data) else args.data.split(",")
    assert files, f"no caches under {args.data}"
    viz_files = files[:2]
    if is_main: print(f"dataset: {len(files)} clips from {args.data}  (world={world})", flush=True)

    pipe = M.load_pipe(kind=args.backbone, device=dev); pipe.text_encoder.to("cpu")
    for p in pipe.text_encoder.parameters(): p.requires_grad_(False)
    mem_params = []
    if args.backbone == "i2v14b":
        M.attach_mem(pipe, slot_feat=3, tok_feat=16, every=args.every); pipe._mem_mods.train()
        mem_params = list(pipe._mem_mods.parameters())
    if getattr(pipe, "image_encoder", None) is not None:
        for p in pipe.image_encoder.parameters(): p.requires_grad_(False)
    params = M.add_lora(pipe, rank=args.lora, kind=args.backbone) + mem_params
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        pipe.dit.load_state_dict(ck.get("lora", {}), strict=False)
        if "mem_mods" in ck and getattr(pipe, "_mem_mods", None) is not None:
            pipe._mem_mods.load_state_dict(ck["mem_mods"])
        print(f"resumed {args.resume} @ {ck.get('step')}", flush=True)
    pipe.dit.train()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if is_main:
        print(f"backbone={args.backbone} lora={args.lora} trainable={sum(p.numel() for p in params)/1e6:.0f}M", flush=True)

    def save_ckpt(step):
        sd = {"step": step, "lora": {k: v for k, v in pipe.dit.state_dict().items() if "lora" in k}}
        if getattr(pipe, "_mem_mods", None) is not None: sd["mem_mods"] = pipe._mem_mods.state_dict()
        torch.save(sd, f"{args.out}/ckpt_last.pt")

    def do_viz(step):
        pipe.dit.eval()
        if getattr(pipe, "_mem_mods", None) is not None: pipe._mem_mods.eval()
        for f in viz_files:
            d = prep_cond(pipe, torch.load(f), dev)
            vid = M.vae_decode(pipe, sample(pipe, d, lam=args.lam, steps=24)[0])
            name = os.path.basename(f).replace(".pt", "")
            Image.fromarray(np.concatenate([to_img(vid[:, i]) for i in
                            [0, vid.shape[1] // 4, vid.shape[1] // 2, 3 * vid.shape[1] // 4, vid.shape[1] - 1]], 1)
                            ).save(f"{args.out}/viz_{name}_step{step}.png")
        pipe.dit.train()
        if getattr(pipe, "_mem_mods", None) is not None: pipe._mem_mods.train()

    ema = None; t0 = time.time()
    for step in range(1, args.steps + 1):
        d = prep_cond(pipe, torch.load(random.choice(files)), dev)
        loss = train_step(pipe, d, args.unknown_w, args.lam)
        opt.zero_grad(set_to_none=True); loss.backward()
        if ddp:                                                # average grads on GPU (NCCL), per dtype
            from collections import defaultdict
            buckets = defaultdict(list)
            for p in params:
                if p.grad is not None: buckets[p.grad.dtype].append(p.grad)
            for grads in buckets.values():
                flat = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat); flat.div_(world)
                for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)): g.copy_(s)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        L_ = float(loss); ema = L_ if ema is None else 0.9 * ema + 0.1 * L_
        if is_main and step % 20 == 0:
            print(f"step {step:5d} loss {L_:.4f} ema {ema:.4f} {(time.time()-t0)/step:.1f}s/it "
                  f"mem {torch.cuda.max_memory_allocated()/1e9:.0f}GB", flush=True)
        if is_main and (step % args.ckpt_every == 0 or step == args.steps): save_ckpt(step)
        if is_main and (step % args.viz_every == 0 or step == args.steps): do_viz(step); print(f"  [viz @ {step}]", flush=True)
    if is_main: print("DONE")
    if ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main()
