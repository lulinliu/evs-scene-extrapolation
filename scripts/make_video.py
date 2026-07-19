"""Render demo videos from the trained I2V-14B + 3D-RoPE MCSDF checkpoint.

Samples the full sequence for a cache, decodes, and writes an mp4 with GT (top),
generated (middle), and the memory control/reprojection (bottom) stacked, at 20 fps.
"""
import os, sys, argparse, subprocess, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK = os.environ.get("MCSDF_WORK", "/DATA/lulin/evs_work")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from mcsdf import model as M, mem_data as MD
from mcsdf.sampling import prep_cond, sample, to_img as _toimg

def to_img(x):
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="cache name, e.g. traj_01 or traj_01_ob")
    ap.add_argument("--ckpt", default=f"{WORK}/runs/i2v14b_rope_ckpt.pt")
    ap.add_argument("--lora", type=int, default=32); ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--hard", type=float, default=0.0)
    args = ap.parse_args()
    dev = "cuda"

    pipe = M.load_pipe(kind="i2v14b", device=dev); pipe.text_encoder.to("cpu")
    M.attach_mem(pipe, slot_feat=3, tok_feat=16, every=args.every)
    M.add_lora(pipe, rank=args.lora, kind="i2v14b")
    ck = torch.load(args.ckpt, map_location="cpu")
    pipe.dit.load_state_dict(ck["lora"], strict=False)
    pipe._mem_mods.load_state_dict(ck["mem_mods"])
    pipe.dit.eval(); pipe._mem_mods.eval()

    c = torch.load(f"{WORK}/cache/{args.clip}.pt")
    d = prep_cond(pipe, c, dev)
    W, H, N = c["W"], c["H"], c["N"]
    sched = c.get("sched", list(range(N)))
    base = args.clip.replace("_ob", "")
    gt = MD.load_frames(f"{WORK}/frames/{base}", sched, W, H, dev)          # [N,3,H,W]
    ctrl = M.vae_decode(pipe, d["z_mem"][0])                               # memory reprojection [3,N,H,W]

    xhat = sample(pipe, d, lam=args.lam, steps=24, hard=args.hard)
    gen = M.vae_decode(pipe, xhat[0])                                     # [3,N,H,W]
    n = min(gen.shape[1], len(sched))

    tmp = f"{WORK}/runs/_frames_{args.clip}"; os.makedirs(tmp, exist_ok=True)
    for i in range(n):
        stack = np.concatenate([to_img(gt[i]), to_img(gen[:, i]), to_img(ctrl[:, i])], axis=0)
        Image.fromarray(stack).save(f"{tmp}/{i:03d}.png")
    out = f"{WORK}/runs/demo_{args.clip}_hard{args.hard}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20",
                    "-i", f"{tmp}/%03d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
    print(f"WROTE {out}  ({n} frames, stack: GT / generated / memory-reprojection)", flush=True)


if __name__ == "__main__":
    main()
