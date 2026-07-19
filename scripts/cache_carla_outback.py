"""Out-and-back precompute: the genuine within-window revisit experiment.

Schedule = forward leg (0..turn) then retrace (turn-1..0). The return leg revisits the exact
poses of the forward leg, so its GROUND TRUTH is the forward frames -> a real revisit with GT.
World memory is built from the FORWARD leg only; the return leg must reproduce that content.

This is the cleanest test of "sample unknown once, then render it consistently on revisit,"
and it fits in one attention window (no autoregressive rollout needed).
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


def out_and_back(turn, n=81):
    fwd = list(range(turn + 1))
    sch = fwd + fwd[::-1][1:]
    return (sch + [sch[-1]] * max(0, n - len(sch)))[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--W", type=int, default=832); ap.add_argument("--H", type=int, default=480)
    ap.add_argument("--turn", type=int, default=40)
    ap.add_argument("--obs_stride", type=int, default=4, help="build memory from every k-th forward frame")
    ap.add_argument("--voxel", type=float, default=0.10)
    ap.add_argument("--out", default="/DATA/lulin/evs_work/cache")
    args = ap.parse_args()
    W, H, N = args.W, args.H, 81
    th, tw = H // 16, W // 16
    frame_dir, pose_json = CLIPS[args.clip]
    K = MD.intrinsics(W, H); dev = "cuda"
    sched = out_and_back(args.turn, N)
    turn_idx = args.turn                                    # position in sched where return starts
    obs = list(range(0, args.turn + 1, args.obs_stride))   # forward-leg observations for memory

    print(f"[{args.clip}] outback turn={args.turn} sched len={len(sched)} obs={obs}")
    pipe = M.load_pipe(device=dev); depth = MD.MetricDepth(device=dev)
    c2w, _ = MD.load_clip_poses(pose_json)

    mem = PointMemory(voxel=args.voxel, device=dev)
    fobs = MD.load_frames(frame_dir, obs, W, H, dev); dobs = depth(frame_dir, obs, W, H).to(dev)
    for j, i in enumerate(obs):
        pts, uv, valid = MD.backproject(dobs[j], c2w[i], K)
        rgb = fobs[j].permute(1, 2, 0).reshape(-1, 3)
        mem.write(pts[valid], rgb[valid], cam_center=c2w[i][:3, 3], provenance=1.0)
    print(f"[{args.clip}] memory points: {len(mem)}")

    # render memory into every scheduled pose
    ctrl = torch.zeros(3, N, H, W); mask = torch.ones(1, N, H, W)
    Fl = (N - 1) // 4 + 1
    lat_src = [min(4 * i, N - 1) for i in range(Fl)]
    kcov, kcnt, kndir, kxyz = [], [], [], []
    for p, fi in enumerate(sched):
        r = render(mem, c2w[fi], K, W, H, splat=2)
        ctrl[:, p] = r["rgb"].cpu(); mask[0, p] = (1.0 - r["cover"]).cpu()
        if p in lat_src:
            kcov.append(r["cover"]); kcnt.append(r["count"]); kndir.append(r["ndir"]); kxyz.append(r["xyz"])
    import torch.nn.functional as Fn
    kfields, xyzfields, conffields = [], [], []
    for cov, cnt, nd, xyz in zip(kcov, kcnt, kndir, kxyz):
        kfields.append(knownness_field({"cover": cov, "count": cnt, "ndir": nd, "prov": cov}, th, tw)[0])
        xyzfields.append(Fn.adaptive_avg_pool2d(xyz[None], (th, tw))[0])
        conffields.append(torch.tanh(Fn.adaptive_avg_pool2d(cnt[None, None], (th, tw))[0, 0] / 6.0))
    k_tok = torch.stack(kfields)
    Xtok = torch.stack(xyzfields).permute(0, 2, 3, 1)
    r_conf = torch.stack(conffields)
    slot_P, slot_F, slot_conf, slot_prov = mem.to_slots(coarse=0.5, max_slots=4096)

    # GT video follows the schedule (return-leg GT == forward frames)
    vid = MD.load_frames(frame_dir, sched, W, H, dev).permute(1, 0, 2, 3)
    x0 = M.vae_encode(pipe, vid)
    ctx = M.encode_prompt(pipe, "a photorealistic street driving scene, daytime, clear")
    vace_context = M.build_vace_context(pipe, ctrl.to(dev), mask.to(dev))
    z_mem = M.vae_encode(pipe, ctrl.to(dev)); ref = vid[:, 0].cpu()

    os.makedirs(args.out, exist_ok=True)
    outp = f"{args.out}/{args.clip}_ob.pt"
    torch.save({"x0": x0.cpu(), "vace_context": vace_context.cpu(), "k_tok": k_tok.cpu(),
                "z_mem": z_mem.cpu(), "ref": ref, "Xtok": Xtok.cpu(), "r_conf": r_conf.cpu(),
                "slot_P": slot_P.cpu(), "slot_F": slot_F.cpu(), "slot_conf": slot_conf.cpu(),
                "context": ctx.cpu(), "sched": sched, "turn": turn_idx, "obs": obs,
                "W": W, "H": H, "N": N, "th": th, "tw": tw, "clip": args.clip + "_ob"}, outp)
    print(f"[{args.clip}] saved {outp}  k.mean={float(k_tok.mean()):.3f}")

    prev = []
    for p in [0, 20, args.turn, args.turn + 20, 80]:
        gt = MD.load_frames(frame_dir, [sched[p]], W, H, dev)[0]
        prev.append(np.concatenate([to_img(gt), to_img(ctrl[:, p])], 1))
    Image.fromarray(np.concatenate(prev, 0)).save(f"/DATA/lulin/evs_work/viz/outback_{args.clip}.png")
    print(f"[{args.clip}] preview saved (rows: fwd0, fwd20, turn, ret+20, ret-end; cols GT|control)")


if __name__ == "__main__":
    main()
