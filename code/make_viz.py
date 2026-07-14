"""Compose GT | Baseline(pre-FT) | Finetuned side-by-side comparison videos + a README for HF."""
import os, glob, argparse
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw

LABELS = ["GT (target)", "Baseline (pre-finetune)", "Finetuned (EVS)"]


def read_mp4(p):
    return np.stack(list(imageio.mimread(p, memtest=False)))          # [T,H,W,3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt_tag", default="step?")
    args = ap.parse_args()
    cdir = os.path.join(args.out, "compare"); os.makedirs(cdir, exist_ok=True)
    cids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.out, "gt", "*.mp4")))
    print(f"[viz] {len(cids)} clips")
    done = []
    for cid in cids:
        try:
            gt = read_mp4(os.path.join(args.out, "gt", cid + ".mp4"))
            base = read_mp4(os.path.join(args.out, "base", cid + ".mp4"))
            ft = read_mp4(os.path.join(args.out, "ft", cid + ".mp4"))
        except Exception as e:
            print(f"[viz] skip {cid}: {e}"); continue
        T = min(len(gt), len(base), len(ft)); H, W = gt.shape[1:3]
        n_ctx_lat = 5
        mp = os.path.join(args.out, cid + ".meta")
        if os.path.exists(mp):
            n_ctx_lat = int(open(mp).read().split()[0])
        n_ctx_real = min(T, n_ctx_lat * 4)                            # ~real frames given as context
        frames = []
        for t in range(T):
            panel = np.concatenate([gt[t], base[t], ft[t]], axis=1)   # [H, 3W, 3]
            im = Image.fromarray(panel); d = ImageDraw.Draw(im)
            for j, lab in enumerate(LABELS):
                d.rectangle([j * W, 0, j * W + 200, 16], fill=(0, 0, 0))
                d.text((j * W + 4, 3), lab, fill=(255, 255, 0))
            ctx = t < n_ctx_real
            banner = f"frame {t+1}/{T}  " + ("CONTEXT (given to all)" if ctx else "GENERATED (target trajectory)")
            d.rectangle([0, H - 18, 3 * W, H], fill=(0, 0, 0))
            d.text((6, H - 15), banner, fill=(80, 255, 80) if ctx else (255, 90, 90))
            frames.append(np.array(im))
        imageio.mimwrite(os.path.join(cdir, cid + ".mp4"), frames, fps=12, quality=8)
        done.append(cid)
        print(f"[viz] {cid} T={T} n_ctx_real={n_ctx_real}")

    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("# EVS scene-extrapolation — baseline vs finetuned\n\n")
        f.write("Diffusion-Forcing video model on Wan-VACE-14B with geometry-aware **sensor tokens** "
                "(ray position embedding + depth-hypothesis evidence co-visibility) + Plücker camera "
                f"control. Finetuned checkpoint: `{args.ckpt_tag}`.\n\n")
        f.write("Each `compare/<clip>.mp4` shows **GT | Baseline (pre-finetune) | Finetuned** side-by-side. "
                "The first frames are the given context (clean, identical for all); the rest are generated "
                "along the target camera trajectory, which loops back to re-observe context regions "
                "(revisit-consistency test). Same noise seed per clip, so differences isolate the finetuning.\n\n")
        f.write("## clips\n\n")
        for cid in done:
            f.write(f"- [`compare/{cid}.mp4`](compare/{cid}.mp4)\n")
    print(f"[viz] wrote {len(done)} comparisons + README")


if __name__ == "__main__":
    main()
