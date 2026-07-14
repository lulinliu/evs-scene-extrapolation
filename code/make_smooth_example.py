"""Preview stride=3 SMOOTH out-and-back clips (real DL3DV frames in schedule order): mp4 + filmstrip.
Login-only (no GPU/VAE) — this is the DATA the smooth retrain would use, so you can eyeball smoothness."""
import os, sys, glob, json
import numpy as np
import imageio.v2 as imageio
import cv2
from PIL import Image, ImageDraw

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
POSES = os.path.join(SE, "data", "poses")
SCENES = os.path.join(SE, "data", "scenes")
OUT = "/scratch/project/prj-02-phai-lab/lulin/evs/runs/smooth_examples"
W, H = 832, 480
STRIDE, N_OUT, N_OBS = 3, 40, 20


def out_and_back(F, stride, n_out, start, n=77):
    fwd = [min(start + stride * i, F - 1) for i in range(n_out)]
    sch = fwd + fwd[::-1][1:]
    return (sch + [sch[-1]] * max(0, n - len(sch)))[:n]


def read_frame(scene_dir, basename):
    im = imageio.imread(os.path.join(scene_dir, "images_4", basename))[:, :, :3]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def main():
    os.makedirs(OUT, exist_ok=True)
    pjs = sorted(glob.glob(os.path.join(POSES, "*.json")))
    made = 0
    for pj in pjs:
        if made >= 3:
            break
        h = os.path.basename(pj)[:-5]
        sd = os.path.join(SCENES, h)
        if not os.path.isdir(os.path.join(sd, "images_4")):
            continue
        fr = sorted(json.load(open(pj))["frames"], key=lambda x: x["file_path"])
        F = len(fr)
        if F < 130:
            continue
        sch = out_and_back(F, STRIDE, N_OUT, 0)
        frames = [read_frame(sd, os.path.basename(fr[n]["file_path"])) for n in sch]
        cid = h[:16]
        imageio.mimwrite(os.path.join(OUT, f"{cid}_stride3.mp4"), frames, fps=12, quality=8)
        # filmstrip: 12 frames evenly across the out-and-back, 2 rows x 6, labeled with schedule index
        picks = np.linspace(0, len(sch) - 1, 12).astype(int)
        tw, th = 300, 173
        strip = Image.new("RGB", (tw * 6, th * 2), (0, 0, 0))
        for k, i in enumerate(picks):
            t = Image.fromarray(frames[i]).resize((tw, th))
            d = ImageDraw.Draw(t)
            d.rectangle([0, 0, 110, 14], fill=(0, 0, 0))
            phase = "out" if i < N_OUT else "back"
            d.text((3, 2), f"f{i} idx{sch[i]} {phase}", fill=(255, 220, 60))
            strip.paste(t, ((k % 6) * tw, (k // 6) * th))
        strip.save(os.path.join(OUT, f"{cid}_stride3_strip.png"))
        made += 1
        print(f"[example] {cid}: F={F} sched[:6]={sch[:6]} ... peak_idx={max(sch)} -> mp4 + strip")
    print(f"[example] wrote {made} stride-3 examples to {OUT}")


if __name__ == "__main__":
    main()
