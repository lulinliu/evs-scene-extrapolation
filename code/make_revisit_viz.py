"""Revisit qualitative viz (project format): per clip, the GT|Baseline|Finetuned video PLUS a
RETURN-FRAME comparison strip -- the generated frame at a revisit pose next to the OBSERVED GT frame
at that same pose ("did it come back to the same thing?"). Emits a self-contained index.html.

Runs on the login node (reads already-decoded mp4s + cached poses; no GPU)."""
import os, sys, glob
import numpy as np
import imageio.v2 as imageio
import torch

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
from evs_model import _prep_cams  # noqa: E402

OUT = os.environ.get("OUT", "/scratch/project/prj-02-phai-lab/lulin/evs/runs/infer_viz")
CACHE = os.path.join(SE, "..", "evs", "data_cache", "revisit_static")


def read(p):
    return np.stack(list(imageio.mimread(p, memtest=False)))


def main():
    assets = os.path.join(OUT, "assets"); os.makedirs(assets, exist_ok=True)
    cids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "gt", "*.mp4")))
    cards = []
    for cid in cids:
        clip = torch.load(os.path.join(CACHE, cid + ".pt"), map_location="cpu")
        poses, intr = clip["poses"].numpy(), clip["intr"].numpy()
        c2w, _ = _prep_cams(poses, intr)
        centers = c2w[:, :3, 3]
        F = centers.shape[0]
        n_ctx = min(F, int(clip["n_ctx_lat"]) * 4)
        gt, base, ft = (read(os.path.join(OUT, t, cid + ".mp4")) for t in ("gt", "base", "ft"))
        T = min(len(gt), len(base), len(ft), F)
        # return frame = the target frame (>= n_ctx) whose camera center is closest to a context frame
        best = None
        for r in range(n_ctx, T):
            d = np.linalg.norm(centers[:n_ctx] - centers[r], axis=1)
            c, dist = int(d.argmin()), float(d.min())
            if best is None or dist < best[2]:
                best = (r, c, dist)
        r, c, dist = best

        def sv(name, img):
            imageio.imwrite(os.path.join(assets, f"{cid}_{name}.png"), img)
            return f"assets/{cid}_{name}.png"
        cells = [("observed GT @ctx pose (f%d)" % c, sv("obs", gt[c])),
                 ("GT @return (f%d)" % r, sv("gtret", gt[r])),
                 ("Baseline @return", sv("bret", base[r])),
                 ("Finetuned (EVS) @return", sv("ftret", ft[r]))]
        strip = "".join(
            f'<figure><img src="{p}"><figcaption>{cap}</figcaption></figure>' for cap, p in cells)
        cards.append(f"""
<div class="card">
  <h3>{cid}</h3>
  <div class="sub">return frame f{r} revisits context frame f{c} (camera-center dist {dist:.3f}) —
      Finetuned@return should match "observed GT @ctx pose"</div>
  <video src="compare/{cid}.mp4" controls loop muted playsinline></video>
  <div class="strip">{strip}</div>
</div>""")

    html = f"""<!doctype html><meta charset=utf-8><title>EVS revisit qual</title>
<style>
 body{{background:#111;color:#ddd;font-family:system-ui,sans-serif;margin:20px}}
 h1{{color:#fff}} .card{{border:1px solid #333;border-radius:8px;padding:14px;margin:18px 0;background:#181818}}
 .card h3{{margin:0 0 2px;color:#ffd24a;font-family:monospace}} .sub{{color:#9ad;font-size:13px;margin-bottom:8px}}
 video{{width:100%;max-width:1400px;border-radius:6px;display:block}}
 .strip{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}}
 figure{{margin:0}} figure img{{width:100%;border-radius:4px}}
 figcaption{{font-size:12px;color:#bbb;text-align:center;margin-top:3px}}
</style>
<h1>EVS scene-extrapolation — revisit qualitative</h1>
<p>Per clip: <b>GT | Baseline (pre-finetune) | Finetuned (EVS)</b> video (first 20 frames = given context),
then a <b>return-frame comparison</b>: at the revisit pose, the generated return frame vs the observed GT
frame at that same pose. Finetuned checkpoint: step2000 (mid-training). Clips are from the training set.</p>
{''.join(cards)}
"""
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write(html)
    print(f"[revisit-viz] wrote index.html + {len(cids)*4} return frames for {len(cids)} clips")


if __name__ == "__main__":
    main()
