"""EVS Diffusion-Forcing inference: given a clip's context frames (clean) + target camera trajectory,
sample the target frames and decode to video. Runs for one model (base OR finetuned ckpt).

DF sampling: context latent frames held at the GT clean latents (t=0) the whole time; target frames start
from noise and are Euler-integrated down the rectified-flow ODE (t: 1 -> 0). Same noise seed per clip so a
base-vs-finetuned diff isolates the weights.
"""
import os, sys, glob, argparse
import numpy as np
import torch
import imageio.v2 as imageio

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
from evs_model import build_model, camera_latents_from_poses  # noqa: E402
from diffsynth.models.wan_video_vae import WanVideoVAE  # noqa: E402

VAE_W = os.path.join(SE, "models/Wan2.1-VACE-14B/Wan2.1_VAE.pth")
DIT_DIR = os.path.join(SE, "models/Wan2.1-VACE-14B")


def load_vae(device):
    vae = WanVideoVAE(z_dim=16)
    sd = WanVideoVAE.state_dict_converter().from_civitai(torch.load(VAE_W, map_location="cpu"))
    vae.load_state_dict(sd, strict=False)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


@torch.no_grad()
def vae_decode(vae, z, device):
    v = vae.decode([z.float().to(device)], device)[0]           # [3,T,H,W] in [-1,1]
    return v.permute(1, 0, 2, 3).clamp(-1, 1).cpu()             # [T,3,H,W]


def to_uint8(vid):                                              # [T,3,H,W] in [-1,1] -> [T,H,W,3] uint8
    x = ((vid.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return x


@torch.no_grad()
def df_sample(model, clip, device, steps=40, seed=0):
    x0 = clip["latents"].to(device, torch.bfloat16).unsqueeze(0)          # [1,16,Fl,h,w] GT
    Fl = x0.shape[2]
    n_ctx = int(clip["n_ctx_lat"])
    cam = camera_latents_from_poses(clip["poses"].numpy(), clip["intr"].numpy(),
                                    int(clip["W"]), int(clip["H"]), Fl, device=device,
                                    dtype=torch.bfloat16).unsqueeze(0)
    ray = clip["ray"].to(device, torch.bfloat16).unsqueeze(0)
    evi = clip["evi"].to(device, torch.bfloat16).unsqueeze(0)
    ctx = torch.zeros(1, 32, model.cfg["text_dim"], device=device, dtype=torch.bfloat16)

    g = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g, device=device, dtype=torch.float32)
    x = x0.float().clone()
    x[:, :, n_ctx:] = noise[:, :, n_ctx:]                                 # target <- noise; context <- GT
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        tf = torch.full((Fl,), float(t), device=device); tf[:n_ctx] = 0.0
        timestep = (tf * 1000.0).view(1, Fl)
        v = model(x.to(torch.bfloat16), timestep, ctx, control_camera_latents_input=cam,
                  token_ray_plucker=ray, token_evidence=evi).float()
        x[:, :, n_ctx:] = x[:, :, n_ctx:] + (tn - t) * v[:, :, n_ctx:]    # Euler down the ODE
        x[:, :, :n_ctx] = x0.float()[:, :, :n_ctx]                        # keep context clean
    return x[0], x0[0], n_ctx                                             # pred, gt latents [16,Fl,h,w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)                # "base" | "ft"
    ap.add_argument("--ckpt", default=None)                # None -> base weights; else load finetuned
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--save_gt", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"
    os.makedirs(os.path.join(args.out, args.tag), exist_ok=True)
    if args.save_gt:
        os.makedirs(os.path.join(args.out, "gt"), exist_ok=True)

    if args.ckpt:
        model, _ = build_model("14B", device="cpu", dtype=torch.bfloat16, random_init=True, full_ft=False)
        sd = torch.load(args.ckpt, map_location="cpu")
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[load] {args.ckpt} missing={len(miss)} unexpected={len(unexp)}", flush=True)
        del sd
    else:
        model, _ = build_model("14B", model_dir=DIT_DIR, device="cpu", dtype=torch.bfloat16,
                               random_init=False, full_ft=False)   # base + zero-init modules = pre-FT
    model = model.to(dev).eval()
    vae = load_vae(dev)

    files = sorted(glob.glob(os.path.join(args.data, "*.pt")))[:args.n]
    print(f"[infer:{args.tag}] {len(files)} clips, {args.steps} steps", flush=True)
    for i, f in enumerate(files):
        cid = os.path.basename(f)[:-3]
        clip = torch.load(f, map_location="cpu")
        pred, gt, n_ctx = df_sample(model, clip, dev, steps=args.steps, seed=1000 + i)
        vp = to_uint8(vae_decode(vae, pred, dev))
        imageio.mimwrite(os.path.join(args.out, args.tag, f"{cid}.mp4"), vp, fps=12, quality=8)
        if args.save_gt:
            vg = to_uint8(vae_decode(vae, gt, dev))
            imageio.mimwrite(os.path.join(args.out, "gt", f"{cid}.mp4"), vg, fps=12, quality=8)
            # record how many decoded frames are context (given) vs generated
            with open(os.path.join(args.out, f"{cid}.meta"), "w") as fh:
                fh.write(f"{n_ctx}\n")
        print(f"[{args.tag}] {i+1}/{len(files)} {cid} n_ctx_lat={n_ctx}", flush=True)
    print(f"[infer:{args.tag}] done", flush=True)


if __name__ == "__main__":
    main()
