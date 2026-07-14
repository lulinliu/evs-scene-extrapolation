"""Build SMOOTH continuous-trajectory clips directly from raw DL3DV scenes and cache them for DF training.

Fixes the jumpy revisit_static (hand-crafted teleporting schedule). Here each clip is a SMOOTH
OUT-AND-BACK over CONSECUTIVE real frames: forward with small stride, then retrace backward -> smooth
(~10x smaller per-frame motion), a genuine revisit (returns to the start), real GT on every frame, no
teleports. Poses: DL3DV OpenGL c2w -> validated GL->OpenCV flip -> permavid_pose_io poses.npy.

Output per clip: <out>/<cid>.pt = {latents,poses,intr,ray,evi,n_ctx_lat,W,H,cid} (== cache_clips schema).
Run on GPU (VAE), shardable: python cache_smooth.py --out <dir> --shard i --nshards 8
"""
import os, sys, glob, json, argparse
import numpy as np
import torch
import imageio.v2 as imageio
import cv2

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(SE, "code", "revisit"))
from evs_model import token_ray_plucker, evidence_weight  # noqa: E402
from diffsynth.models.wan_video_vae import WanVideoVAE  # noqa: E402
import permavid_pose_io as ppio  # noqa: E402

W, H = 832, 480
VAE_W = os.path.join(SE, "models/Wan2.1-VACE-14B/Wan2.1_VAE.pth")
POSES = os.path.join(SE, "data", "poses")
SCENES = os.path.join(SE, "data", "scenes")


def load_vae(device):
    vae = WanVideoVAE(z_dim=16)
    vae.load_state_dict(WanVideoVAE.state_dict_converter().from_civitai(torch.load(VAE_W, map_location="cpu")),
                        strict=False)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def flip_gl_cv(c2w):
    c = np.array(c2w, np.float64).copy()
    c[:3, :3] = c[:3, :3] @ np.diag([1.0, -1.0, -1.0])     # validated DL3DV OpenGL->OpenCV
    return c


def out_and_back(F, stride, n_out, start, n_total=77):
    fwd = [min(start + stride * i, F - 1) for i in range(n_out)]
    sch = fwd + fwd[::-1][1:]
    sch = sch[:n_total] + [sch[-1]] * max(0, n_total - len(sch))
    return sch[:n_total]


def read_frame(scene_dir, basename):
    im = imageio.imread(os.path.join(scene_dir, "images_4", basename))[:, :, :3]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--n_out", type=int, default=40)
    ap.add_argument("--n_obs", type=int, default=20)
    ap.add_argument("--windows", type=int, default=2)        # windows per scene (varied start)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max_scenes", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vae = load_vae(dev)

    pjs = sorted(glob.glob(os.path.join(POSES, "*.json")))
    pjs = pjs[args.shard::args.nshards]
    if args.max_scenes:
        pjs = pjs[:args.max_scenes]
    print(f"[smooth] {len(pjs)} scenes on shard {args.shard}/{args.nshards}", flush=True)
    done = 0
    for pj in pjs:
        h = os.path.basename(pj)[:-5]
        scene_dir = os.path.join(SCENES, h)
        if not os.path.isdir(os.path.join(scene_dir, "images_4")):
            continue
        d = json.load(open(pj))
        fr = sorted(d["frames"], key=lambda x: x["file_path"])
        F = len(fr)
        if F < args.n_out * args.stride // 2 + 5:
            continue
        intr_norm = np.array([d["fl_x"] / d["w"], d["fl_y"] / d["h"], d["cx"] / d["w"], d["cy"] / d["h"]],
                             np.float32)
        c2w_cv = [flip_gl_cv(f["transform_matrix"]) for f in fr]
        starts = [int(k * (F - args.n_out * args.stride) / max(1, args.windows)) for k in range(args.windows)]
        for wi, start in enumerate(starts):
            start = max(0, start)
            cid = f"{h[:16]}_sm{wi}"
            outp = os.path.join(args.out, cid + ".pt")
            if os.path.exists(outp):
                done += 1; continue
            sch = out_and_back(F, args.stride, args.n_out, start)
            frames = np.stack([read_frame(scene_dir, os.path.basename(fr[n]["file_path"])) for n in sch])
            video = (torch.from_numpy(frames).float() / 127.5 - 1.0).permute(0, 3, 1, 2)   # [77,3,H,W]
            z = vae.encode([video.permute(1, 0, 2, 3).to(dev)], dev)[0]                     # [16,Fl,h,w]
            Fl, hl, wl = z.shape[1], z.shape[2], z.shape[3]
            th, tw = hl // 2, wl // 2
            poses = ppio.c2ws_to_poses_npy([c2w_cv[n] for n in sch])                        # (77,7)
            intr = np.tile(intr_norm, (len(sch), 1))
            ray = token_ray_plucker(poses, intr, th, tw, Fl, device=dev)
            evi = evidence_weight(poses, intr, th, tw, Fl, device=dev)
            n_ctx_lat = int(max(1, min(Fl - 1, round(args.n_obs / len(sch) * Fl))))
            torch.save({"latents": z.to(torch.bfloat16).cpu(),
                        "poses": torch.from_numpy(poses), "intr": torch.from_numpy(intr),
                        "ray": ray.to(torch.bfloat16).cpu(), "evi": evi.to(torch.bfloat16).cpu(),
                        "n_ctx_lat": n_ctx_lat, "W": W, "H": H, "cid": cid}, outp)
            done += 1
            if done % 25 == 0 or done <= 3:
                print(f"[smooth] {done} {cid} F={F} Fl={Fl} n_ctx={n_ctx_lat} "
                      f"evi[{float(evi.min()):.2f},{float(evi.max()):.2f}]", flush=True)
    print(f"[smooth] done: {done} clips", flush=True)


if __name__ == "__main__":
    main()
