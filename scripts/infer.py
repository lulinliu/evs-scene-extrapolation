"""Inference from a trained MCSDF checkpoint -> mp4 (dataset-agnostic).

GT reference is taken from the cached x0 (VAE-decoded), so it needs no frames/ dir — works for
RE10K and CARLA caches alike. Stacks GT / generated / memory-reprojection.

  python scripts/infer.py --ckpt runs/re10k_i2v14b/ckpt_last.pt \
         --clips data/re10k/cache/<key>.pt --out runs/re10k_i2v14b/infer
"""
import os, sys, argparse, subprocess, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from mcsdf import model as M
from mcsdf.sampling import prep_cond, sample, to_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="comma-sep cache .pt paths")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lora", type=int, default=32); ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--hard", type=float, default=0.0)
    ap.add_argument("--out", default="runs/infer")
    args = ap.parse_args()
    dev = "cuda"; os.makedirs(args.out, exist_ok=True)

    pipe = M.load_pipe(kind="i2v14b", device=dev); pipe.text_encoder.to("cpu")
    M.attach_mem(pipe, slot_feat=3, tok_feat=16, every=args.every)
    M.add_lora(pipe, rank=args.lora, kind="i2v14b")
    ck = torch.load(args.ckpt, map_location="cpu")
    pipe.dit.load_state_dict(ck["lora"], strict=False)
    pipe._mem_mods.load_state_dict(ck["mem_mods"])
    pipe.dit.eval(); pipe._mem_mods.eval()
    print(f"loaded ckpt @ step {ck.get('step')}", flush=True)

    for cf in args.clips.split(","):
        c = torch.load(cf); key = c["clip"]
        d = prep_cond(pipe, c, dev)
        gen = M.vae_decode(pipe, sample(pipe, d, lam=args.lam, steps=24, hard=args.hard)[0])
        gt = M.vae_decode(pipe, c["x0"].to(dev).float())      # GT reference from cached latents
        mem = M.vae_decode(pipe, c["z_mem"].to(dev).float())  # memory reprojection
        n = gen.shape[1]
        tmp = f"{args.out}/_f_{key}"; os.makedirs(tmp, exist_ok=True)
        for i in range(n):
            Image.fromarray(np.concatenate([to_img(gt[:, i]), to_img(gen[:, i]), to_img(mem[:, i])], 0)
                            ).save(f"{tmp}/{i:03d}.png")
        out = f"{args.out}/infer_{key}_step{ck.get('step')}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16",
                        "-i", f"{tmp}/%03d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        # also a still strip for quick viewing
        cols = [np.concatenate([to_img(gt[:, i]), to_img(gen[:, i]), to_img(mem[:, i])], 0)
                for i in [0, n // 4, n // 2, 3 * n // 4, n - 1]]
        Image.fromarray(np.concatenate(cols, 1)).save(f"{args.out}/strip_{key}_step{ck.get('step')}.png")
        print(f"WROTE {out} + strip ({n} frames; stack GT/generated/memory)", flush=True)


if __name__ == "__main__":
    main()
