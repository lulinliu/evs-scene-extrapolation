"""Forward-split extrapolation metrics: PSNR/SSIM on the GENERATED (target) frames vs GT, per model."""
import os, sys, glob, json
import numpy as np
import imageio.v2 as imageio
try:
    from skimage.metrics import structural_similarity as _ssim
    HAS_SSIM = True
except Exception:
    HAS_SSIM = False

OUT = sys.argv[1]


def read(p):
    return np.stack(list(imageio.mimread(p, memtest=False))).astype(np.float32)


def psnr(a, b):
    return float(20 * np.log10(255.0) - 10 * np.log10(((a - b) ** 2).mean() + 1e-8))


def main():
    cids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "gt", "*.mp4")))
    res = {}
    for tag in ["base", "ft"]:
        if not os.path.isdir(os.path.join(OUT, tag)):
            continue
        ps, ss = [], []
        for cid in cids:
            try:
                gt = read(os.path.join(OUT, "gt", cid + ".mp4"))
                pr = read(os.path.join(OUT, tag, cid + ".mp4"))
            except Exception:
                continue
            T = min(len(gt), len(pr))
            nlat = 5
            mp = os.path.join(OUT, cid + ".meta")
            if os.path.exists(mp):
                nlat = int(open(mp).read().split()[0])
            nc = min(T, nlat * 4)                                  # context real frames; target = nc:T
            g, p = gt[nc:T], pr[nc:T]
            if len(g) == 0:
                continue
            ps.append(psnr(g, p))
            if HAS_SSIM:
                ss.append(float(np.mean([_ssim(g[i], p[i], channel_axis=2, data_range=255)
                                         for i in range(len(g))])))
        res[tag] = {"psnr_target": float(np.mean(ps)) if ps else None,
                    "ssim_target": float(np.mean(ss)) if ss else None, "n_clips": len(ps)}
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    print("=== forward-split extrapolation metrics (on generated target frames) ===")
    for tag, m in res.items():
        print(f"  {tag:5s} PSNR={m['psnr_target']} SSIM={m['ssim_target']} (n={m['n_clips']})")


if __name__ == "__main__":
    main()
