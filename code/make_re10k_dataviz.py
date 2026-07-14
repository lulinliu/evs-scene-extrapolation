"""Data viz of the RE10K training clips (what the model is fed): per clip a RGB filmstrip + a top-down
camera-path plot (colored by frame, showing the smooth out-and-back / revisit) + the video. Login, no GPU."""
import os, sys, glob
import numpy as np
import torch, torchvision
from torchvision.transforms.functional import resize as tvresize
import imageio.v2 as imageio
from PIL import Image, ImageDraw
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

OUT = "/scratch/project/prj-02-phai-lab/lulin/evs/runs/re10k_dataviz"
TMP = "/tmp/claude-1881412215/-scratch-project-prj-02-phai-lab-lulin/765ccbba-fba5-4a1d-8b32-4eb53f8a89bd/scratchpad/re10k_torch"
W, H, N_OUT, N_OBS = 832, 480, 39, 20
SHARDS = ["test/000004.torch", "test/000010.torch", "test/000022.torch"]


def out_and_back(F, stride, n_out, n=77):
    fwd = [min(stride * i, F - 1) for i in range(n_out)]
    sch = fwd + fwd[::-1][1:]
    return (sch + [sch[-1]] * max(0, n - len(sch)))[:n]


def main():
    A = os.path.join(OUT, "assets"); os.makedirs(A, exist_ok=True)
    clips = []
    for sf in SHARDS:
        p = hf_hub_download("Hualingchu/RealEstate10K_test", sf, repo_type="dataset",
                            local_dir=TMP, token=os.environ.get("HF_TOKEN"))
        for s in torch.load(p, map_location="cpu", weights_only=False):
            if len(s["cameras"]) >= 90 and len(clips) < 5:
                clips.append(s)
        if len(clips) >= 5:
            break
    cards = []
    for s in clips:
        cam = s["cameras"].numpy(); F = len(cam); key = str(s["key"])
        stride = int(np.clip((F - 1) // N_OUT, 1, 6)); sch = out_and_back(F, stride, N_OUT)
        frames = [tvresize(torchvision.io.decode_jpeg(s["images"][n]), [H, W], antialias=True).permute(1, 2, 0).numpy()
                  for n in sch]
        imageio.mimwrite(os.path.join(A, f"{key}.mp4"), frames, fps=12, quality=8)
        # filmstrip
        picks = np.linspace(0, 76, 12).astype(int); tw, th = 280, 158
        strip = Image.new("RGB", (tw * 6, th * 2), (0, 0, 0))
        for k, i in enumerate(picks):
            t = Image.fromarray(frames[i]).resize((tw, th)); d = ImageDraw.Draw(t)
            d.rectangle([0, 0, 120, 14], fill=(0, 0, 0))
            d.text((3, 2), f"f{i} idx{sch[i]} {'out' if i < N_OUT else 'back'}", fill=(255, 220, 60))
            strip.paste(t, ((k % 6) * tw, (k // 6) * th))
        strip.save(os.path.join(A, f"{key}_strip.png"))
        # top-down camera path
        w2c = cam[:, 6:18].reshape(F, 3, 4); R = w2c[:, :3, :3]; tv = w2c[:, :3, 3]
        C = np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)), -tv)[sch]
        fig, ax = plt.subplots(figsize=(4.2, 4))
        ax.plot(C[:, 0], C[:, 2], "-", alpha=0.35, color="gray")
        sc = ax.scatter(C[:, 0], C[:, 2], c=np.arange(len(sch)), cmap="viridis", s=14)
        ax.scatter(*C[0, [0, 2]], marker="*", s=240, color="red", label="start (context)", zorder=5)
        ax.scatter(*C[N_OUT - 1, [0, 2]], marker="^", s=120, color="orange", label="farthest", zorder=5)
        ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("z (forward)")
        ax.set_title(f"{key[:14]}  camera path (top-down)\nout then retrace -> revisit", fontsize=9)
        ax.legend(fontsize=7); plt.colorbar(sc, label="frame index", shrink=0.8)
        fig.savefig(os.path.join(A, f"{key}_traj.png"), dpi=95, bbox_inches="tight"); plt.close()
        cards.append(key)
        print(f"[dataviz] {key} F={F} stride={stride}")

    html = ["<!doctype html><meta charset=utf-8><title>RE10K data viz</title>",
            "<style>body{background:#111;color:#ddd;font-family:system-ui;margin:20px}"
            ".card{border:1px solid #333;border-radius:8px;padding:12px;margin:16px 0;background:#181818}"
            "h3{color:#ffd24a;font-family:monospace;margin:0 0 8px}.row{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}"
            "video{width:100%;max-width:1200px;border-radius:6px}img.s{width:100%;max-width:1200px;border-radius:6px}"
            "img.t{width:340px;border-radius:6px;background:#fff}</style>",
            "<h1>RealEstate10K — training data (smooth out-and-back, static scenes)</h1>",
            "<p>Each clip = a smooth out-and-back over consecutive RE10K frames: glide forward (frames 0–38) "
            "then retrace back (39–76) to revisit the start. Filmstrip = RGB; plot = top-down camera path "
            "colored by frame (the path goes out and returns → real revisit, no teleports).</p>"]
    for key in cards:
        html.append(f'<div class="card"><h3>{key}</h3>'
                    f'<video src="assets/{key}.mp4" controls loop muted playsinline></video>'
                    f'<img class="s" src="assets/{key}_strip.png">'
                    f'<div class="row"><img class="t" src="assets/{key}_traj.png"></div></div>')
    open(os.path.join(OUT, "index.html"), "w").write("\n".join(html))
    print(f"[dataviz] wrote {len(cards)} clips + index.html")


if __name__ == "__main__":
    main()
