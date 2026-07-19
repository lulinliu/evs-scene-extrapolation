"""Precompute + cache per-clip training tensors for MCSDF.

For each clip: build a world point memory from a set of OBSERVED frames, render the memory
into every target pose to get the VACE control video + unknown mask, VAE-encode the GT clip,
build vace_context, and compute the per-token world-space knownness field.

Cached so the (slow, VAE-heavy) geometry step runs once; fit.py then trains dit+vace only.
"""
import os, sys, argparse, numpy as np, torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from mcsdf import mem_data as MD
from mcsdf import model as M
from mcsdf.world_memory import PointMemory, render, knownness_field

BASE = "/DATA/lulin/scene/extracted"
CLIPS = {
    "traj_01": ("/DATA/lulin/evs_work/frames/traj_01", f"{BASE}/camera_poses/traj_01_static_left_backward.json"),
    "traj_02": ("/DATA/lulin/evs_work/frames/traj_02", f"{BASE}/camera_poses/traj_02_static_right_backward.json"),
}


def to_img(x):
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--W", type=int, default=832); ap.add_argument("--H", type=int, default=480)
    ap.add_argument("--nframes", type=int, default=81)
    ap.add_argument("--obs", type=str, default="0-20", help="observed frame range a-b for memory")
    ap.add_argument("--voxel", type=float, default=0.10)
    ap.add_argument("--max_depth", type=float, default=55.0, help="cull points beyond this (sky/far -> generate)")
    ap.add_argument("--blur", type=float, default=1.0, help="gaussian sigma to de-speckle control image")
    ap.add_argument("--out", default="/DATA/lulin/evs_work/cache")
    args = ap.parse_args()

    W, H, N = args.W, args.H, args.nframes
    th, tw = H // 16, W // 16                    # token grid (VAE/8 then patch/2)
    a, b = [int(x) for x in args.obs.split("-")]
    obs = list(range(a, b + 1))
    frame_dir, pose_json = CLIPS[args.clip]
    K = MD.intrinsics(W, H)
    dev = "cuda"

    print(f"[{args.clip}] loading pipe + depth ...")
    pipe = M.load_pipe(device=dev)
    depth = MD.MetricDepth(device=dev)
    c2w, _ = MD.load_clip_poses(pose_json)

    # ---- world memory from observed frames ----
    print(f"[{args.clip}] building memory from obs frames {obs[0]}..{obs[-1]} ...")
    mem = PointMemory(voxel=args.voxel, device=dev)
    fobs = MD.load_frames(frame_dir, obs, W, H, dev)
    dobs = depth(frame_dir, obs, W, H).to(dev)
    for j, i in enumerate(obs):
        pts, uv, valid = MD.backproject(dobs[j], c2w[i], K)
        valid = valid & (dobs[j].reshape(-1) < args.max_depth)   # cull sky/far -> becomes unknown
        rgb = fobs[j].permute(1, 2, 0).reshape(-1, 3)
        mem.write(pts[valid], rgb[valid], cam_center=c2w[i][:3, 3], provenance=1.0)
    print(f"[{args.clip}] memory points: {len(mem)}  (culled depth>{args.max_depth}m)")

    # ---- render memory into all target poses -> control video + mask ----
    print(f"[{args.clip}] rendering control video ({N} poses) ...")
    ctrl = torch.zeros(3, N, H, W)
    mask = torch.ones(1, N, H, W)                # 1 = unknown
    Fl = (N - 1) // 4 + 1
    lat_src = [min(4 * i, N - 1) for i in range(Fl)]   # representative real frame per latent frame
    kcov, kcnt, kndir, kxyz = [], [], [], []
    for i in range(N):
        r = render(mem, c2w[i], K, W, H, splat=2)
        ctrl[:, i] = r["rgb"].cpu()
        mask[0, i] = (1.0 - r["cover"]).cpu()    # covered -> known -> 0
        if i in lat_src:
            kcov.append(r["cover"]); kcnt.append(r["count"]); kndir.append(r["ndir"]); kxyz.append(r["xyz"])
    # per-token knownness + per-token 3D world position + confidence on the 21 latent frames
    import torch.nn.functional as Fn
    kfields, xyzfields, conffields = [], [], []
    for cov, cnt, nd, xyz in zip(kcov, kcnt, kndir, kxyz):
        k, _ = knownness_field({"cover": cov, "count": cnt, "ndir": nd, "prov": cov}, th, tw)
        kfields.append(k)
        xyzfields.append(Fn.adaptive_avg_pool2d(xyz[None], (th, tw))[0])          # [3,th,tw]
        conffields.append(torch.tanh(Fn.adaptive_avg_pool2d(cnt[None, None], (th, tw))[0, 0] / 6.0))
    k_tok = torch.stack(kfields)                  # [21,th,tw]
    Xtok = torch.stack(xyzfields).permute(0, 2, 3, 1)   # [21,th,tw,3]
    r_conf = torch.stack(conffields)              # [21,th,tw]
    slot_P, slot_F, slot_conf, slot_prov = mem.to_slots(coarse=0.5, max_slots=4096)

    # de-speckle the control image (point-splat leaves isolated wrong pixels)
    if args.blur > 0:
        from torchvision.transforms.functional import gaussian_blur
        ctrl = gaussian_blur(ctrl.permute(1, 0, 2, 3), kernel_size=5, sigma=args.blur).permute(1, 0, 2, 3)

    # ---- VAE encode GT clip + vace_context ----
    print(f"[{args.clip}] VAE encode + vace_context ...")
    vid = MD.load_frames(frame_dir, list(range(N)), W, H, dev).permute(1, 0, 2, 3)  # [3,N,H,W]
    x0 = M.vae_encode(pipe, vid)                                                     # [16,21,60,104]
    ctx = M.encode_prompt(pipe, "a photorealistic street driving scene, daytime, clear")
    vace_context = M.build_vace_context(pipe, ctrl.to(dev), mask.to(dev))            # [1,96,21,60,104]
    z_mem = M.vae_encode(pipe, ctrl.to(dev))                # memory latent for latent-init (both backbones)
    ref = vid[:, 0].cpu()                                   # first frame -> I2V reference

    os.makedirs(args.out, exist_ok=True)
    outp = f"{args.out}/{args.clip}.pt"
    torch.save({"x0": x0.cpu(), "vace_context": vace_context.cpu(), "k_tok": k_tok.cpu(),
                "z_mem": z_mem.cpu(), "ref": ref, "context": ctx.cpu(), "obs": obs,
                "Xtok": Xtok.cpu(), "r_conf": r_conf.cpu(),
                "slot_P": slot_P.cpu(), "slot_F": slot_F.cpu(), "slot_conf": slot_conf.cpu(),
                "W": W, "H": H, "N": N, "th": th, "tw": tw, "clip": args.clip}, outp)
    print(f"[{args.clip}] saved {outp}  x0{tuple(x0.shape)} vace{tuple(vace_context.shape)} "
          f"k{tuple(k_tok.shape)} k.mean={float(k_tok.mean()):.3f}")

    # preview: GT | control | mask for a few frames
    prev = []
    for i in [0, 20, 40, 60, 80][:min(5, N)]:
        gt = MD.load_frames(frame_dir, [i], W, H, dev)[0]
        m3 = mask[0, i][None].repeat(3, 1, 1) * 2 - 1
        prev.append(np.concatenate([to_img(gt), to_img(ctrl[:, i]), to_img(m3)], axis=1))
    Image.fromarray(np.concatenate(prev, 0)).save(f"/DATA/lulin/evs_work/viz/precompute_{args.clip}.png")
    print(f"[{args.clip}] preview saved. columns: GT | control | unknown-mask")


if __name__ == "__main__":
    main()
