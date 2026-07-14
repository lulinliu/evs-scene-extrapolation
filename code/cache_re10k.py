"""Cache RealEstate10K (static, smooth) sensor-token clips for DF training.

RE10K = pixelSplat .torch shards (Hualingchu/RealEstate10K_test): each shard = ~10 scenes, each scene
{cameras (N,18)=[fx,fy,cx,cy,0,0, w2c-3x4], images (N JPEG-byte tensors), key}. Static real-estate
walkthroughs, smooth camera. We take a SMOOTH out-and-back window over consecutive frames (adaptive
stride) -> smooth + genuine revisit + real GT. Output == cache schema {latents,poses,intr,ray,evi,...}.

Shards read from --shards_dir if present, else downloaded from HF. Run on GPU, sharded across GPUs.
"""
import os, sys, glob, argparse
import numpy as np
import torch
import torchvision
from torchvision.transforms.functional import resize as tvresize

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(SE, "code", "revisit"))
from evs_model import token_ray_plucker, evidence_weight  # noqa: E402
from diffsynth.models.wan_video_vae import WanVideoVAE  # noqa: E402
import permavid_pose_io as ppio  # noqa: E402

W, H = 832, 480
VAE_W = os.path.join(SE, "models/Wan2.1-VACE-14B/Wan2.1_VAE.pth")
REPO = "Hualingchu/RealEstate10K_test"


def load_vae(device):
    vae = WanVideoVAE(z_dim=16)
    vae.load_state_dict(WanVideoVAE.state_dict_converter().from_civitai(torch.load(VAE_W, map_location="cpu")),
                        strict=False)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def out_and_back(F, stride, n_out, n=77):
    fwd = [min(stride * i, F - 1) for i in range(n_out)]
    sch = fwd + fwd[::-1][1:]
    return (sch + [sch[-1]] * max(0, n - len(sch)))[:n]


def forward_only(F, n=77):
    """continuous forward sweep (no retrace) -> novel-trajectory extrapolation eval."""
    stride = int(np.clip((F - 1) // n, 1, 4))
    sch = [min(stride * i, F - 1) for i in range(n)]
    return sch


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards_dir", default="")     # local shards; else download
    ap.add_argument("--n_shards", type=int, default=300)
    ap.add_argument("--shard_start", type=int, default=0)      # held-out eval: use shards >= this
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n_out", type=int, default=39)
    ap.add_argument("--n_obs", type=int, default=20)
    ap.add_argument("--mode", default="outback")               # outback (train) | forward (eval)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vae = load_vae(dev)

    if args.shards_dir and os.path.isdir(args.shards_dir):
        shard_files = sorted(glob.glob(os.path.join(args.shards_dir, "**", "*.torch"), recursive=True))[args.shard_start:args.shard_start + args.n_shards]
        get = lambda sf: sf
    else:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        shard_files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".torch"))[args.shard_start:args.shard_start + args.n_shards]
        get = lambda sf: hf_hub_download(REPO, sf, repo_type="dataset",
                                         local_dir=os.path.join(args.out, "_shards"),
                                         token=os.environ.get("HF_TOKEN"))
    shard_files = shard_files[args.shard::args.nshards]
    print(f"[re10k] {len(shard_files)} shards on {args.shard}/{args.nshards}", flush=True)

    done = 0
    for sf in shard_files:
        p = get(sf)
        scenes = torch.load(p, map_location="cpu", weights_only=False)
        for s in scenes:
            cam = s["cameras"].numpy()
            F = len(cam)
            if F < 46:
                continue
            cid = "re10k_" + str(s.get("key", os.path.basename(sf)))
            outp = os.path.join(args.out, cid + ".pt")
            if os.path.exists(outp):
                done += 1; continue
            if args.mode == "forward":
                sch = forward_only(F)                          # novel-trajectory extrapolation eval
            else:
                sch = out_and_back(F, int(np.clip((F - 1) // args.n_out, 1, 6)), args.n_out)
            imgs = torch.stack([tvresize(torchvision.io.decode_jpeg(s["images"][n]), [H, W], antialias=True)
                                for n in sch]).float() / 127.5 - 1.0     # [77,3,H,W]
            z = vae.encode([imgs.permute(1, 0, 2, 3).to(dev)], dev)[0]    # [16,Fl,h,w]
            Fl, hl, wl = z.shape[1], z.shape[2], z.shape[3]
            th, tw = hl // 2, wl // 2
            w2c = cam[:, 6:18].reshape(F, 3, 4)
            poses = np.stack([ppio.w2c_to_pose_row(w2c[n]) for n in sch]).astype(np.float32)
            intr = np.tile(cam[0, :4].astype(np.float32), (len(sch), 1))
            ray = token_ray_plucker(poses, intr, th, tw, Fl, device=dev)
            evi = evidence_weight(poses, intr, th, tw, Fl, device=dev)
            n_ctx_lat = int(np.clip(round(args.n_obs / len(sch) * Fl), 1, Fl - 1))
            torch.save({"latents": z.to(torch.bfloat16).cpu(),
                        "poses": torch.from_numpy(poses), "intr": torch.from_numpy(intr),
                        "ray": ray.to(torch.bfloat16).cpu(), "evi": evi.to(torch.bfloat16).cpu(),
                        "n_ctx_lat": n_ctx_lat, "W": W, "H": H, "cid": cid}, outp)
            done += 1
            if done % 50 == 0 or done <= 3:
                print(f"[re10k] {done} {cid} F={F} stride={stride} Fl={Fl} n_ctx={n_ctx_lat} "
                      f"evi[{float(evi.min()):.2f},{float(evi.max()):.2f}]", flush=True)
        if not args.shards_dir:
            try: os.remove(p)
            except OSError: pass
    print(f"[re10k] done: {done} clips", flush=True)


if __name__ == "__main__":
    main()
