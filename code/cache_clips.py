"""Cache revisit_static clips for EVS DF training (GPU: VAE encode; CPU-cheap: poses->ray+evidence).

Per clip -> <out>/<cid>.pt = {
  latents [16,Fl,h,w] bf16,          # VAE-encoded GT video
  poses (F,7) f32, intr (F,4) f32,   # for on-the-fly camera latents in the trainer
  ray [L,6] bf16,                    # per-token world-frame Plücker (ray-PE)   [L=Fl*(h/2)*(w/2)]
  evi [L] bf16,                      # per-token depth-hypothesis co-visibility (evidence)
  n_ctx_lat int,                     # first n_ctx_lat latent frames are clean context (from n_obs)
  W, H, cid }
Run on GPU:  python cache_clips.py --out <dir> [--limit N --start K]
"""
import os, sys, json, argparse
import numpy as np
import torch

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
from diffsynth.models.wan_video_vae import WanVideoVAE  # noqa: E402
from evs_model import token_ray_plucker, evidence_weight  # noqa: E402

DATA = os.path.join(SE, "data/revisit_static_vace_dataset")
VAE_W = os.path.join(SE, "models/Wan2.1-VACE-14B/Wan2.1_VAE.pth")


def load_vae(device, dtype=torch.float32):
    vae = WanVideoVAE(z_dim=16)
    sd = torch.load(VAE_W, map_location="cpu")
    sd = WanVideoVAE.state_dict_converter().from_civitai(sd)
    vae.load_state_dict(sd, strict=False)
    return vae.to(device=device, dtype=dtype).eval().requires_grad_(False)


def read_video(path):
    """mp4 -> [T,3,H,W] float in [-1,1]."""
    try:
        import decord
        vr = decord.VideoReader(path)
        frames = vr.get_batch(list(range(len(vr)))).asnumpy()      # [T,H,W,3] uint8
    except Exception:
        import imageio.v3 as iio
        frames = iio.imread(path, plugin="pyav")                   # [T,H,W,3]
    t = torch.from_numpy(np.ascontiguousarray(frames)).float() / 127.5 - 1.0
    return t.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n_depths", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    meta = json.load(open(os.path.join(args.data, "metadata.json")))
    if args.limit:
        meta = meta[args.start:args.start + args.limit]
    if args.nshards > 1:
        meta = meta[args.shard::args.nshards]      # parallel caching across GPUs
    vae = load_vae(device)
    print(f"[cache] {len(meta)} clips -> {args.out} on {device}", flush=True)

    done = 0
    for m in meta:
        cid = m["cid"]
        outp = os.path.join(args.out, cid + ".pt")
        if os.path.exists(outp):
            done += 1
            continue
        video = read_video(os.path.join(args.data, m["file_path"]))      # [F,3,H,W]
        F, H, W = video.shape[0], video.shape[2], video.shape[3]
        z = vae.encode([video.permute(1, 0, 2, 3).to(device)], device)[0]  # [16,Fl,h,w]
        Fl, h, w = z.shape[1], z.shape[2], z.shape[3]
        th, tw = h // 2, w // 2
        poses = np.load(os.path.join(args.data, "poses", cid, "poses.npy")).astype(np.float32)
        intr = np.load(os.path.join(args.data, "poses", cid, "intrinsics.npy")).astype(np.float32)
        ray = token_ray_plucker(poses, intr, th, tw, Fl, device=device)      # [L,6]
        evi = evidence_weight(poses, intr, th, tw, Fl, device=device, n_depths=args.n_depths)  # [L]
        n_ctx_lat = int(max(1, min(Fl - 1, round(m["n_obs"] / m["n_frames"] * Fl))))
        torch.save({
            "latents": z.to(torch.bfloat16).cpu(),
            "poses": torch.from_numpy(poses), "intr": torch.from_numpy(intr),
            "ray": ray.to(torch.bfloat16).cpu(), "evi": evi.to(torch.bfloat16).cpu(),
            "n_ctx_lat": n_ctx_lat, "W": W, "H": H, "cid": cid,
        }, outp)
        done += 1
        if done % 20 == 0 or done <= 3:
            print(f"[cache] {done}/{len(meta)} {cid} Fl={Fl} h={h} w={w} n_ctx={n_ctx_lat} "
                  f"evi[{float(evi.min()):.2f},{float(evi.max()):.2f}]", flush=True)
    print(f"[cache] done: {done} clips", flush=True)


if __name__ == "__main__":
    main()
