"""Validate the geometry stack: build point memory from a few observed frames, render it
into held-out target poses, and compare to GT. If coords are right, the reprojected
control image aligns with the GT frame.

Three tests:
  A) small-baseline self-reproject inside traj_01 (sanity)
  B) cross-clip: memory from traj_01 -> render into traj_02 shared-start poses (revisit)
  C) knownness field on the latent-token grid
"""
import sys, numpy as np, torch
from PIL import Image
WORK = os.environ.get("MCSDF_WORK", "/DATA/lulin/evs_work")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcsdf import mem_data as MD
from mcsdf.world_memory import PointMemory, render, knownness_field

W, H = 832, 480
th, tw = 30, 52
DEV = "cuda"
BASE = os.environ.get("MCSDF_DATA", "/DATA/lulin/scene/extracted")
FR1 = f"{WORK}/frames/traj_01"
FR2 = f"{WORK}/frames/traj_02"
P1 = f"{BASE}/camera_poses/traj_01_static_left_backward.json"
P2 = f"{BASE}/camera_poses/traj_02_static_right_backward.json"
K = MD.intrinsics(W, H)

def to_img(x):  # [3,H,W] in [-1,1] -> uint8 HWC
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)

def gray_to_img(x):  # [H,W] 0..1 -> uint8 rgb
    a = (x.clamp(0, 1) * 255).cpu().numpy().astype(np.uint8)
    return np.stack([a, a, a], -1)

print("loading depth model...")
depth = MD.MetricDepth(device=DEV)
c2w1, _ = MD.load_clip_poses(P1)
c2w2, _ = MD.load_clip_poses(P2)

# ---- build memory from traj_01 observed frames ----
obs = [0, 3, 6, 9, 12]
print(f"backprojecting obs frames {obs} of traj_01 into memory...")
mem = PointMemory(voxel=0.10, device=DEV)
frames1 = MD.load_frames(FR1, obs, W, H, DEV)         # [N,3,H,W] [-1,1]
depths1 = depth(FR1, obs, W, H).to(DEV)               # [N,H,W] meters
for j, i in enumerate(obs):
    pts, uv, valid = MD.backproject(depths1[j], c2w1[i], K)
    rgb = frames1[j].permute(1, 2, 0).reshape(-1, 3)  # [P,3]
    mem.write(pts[valid], rgb[valid], cam_center=c2w1[i][:3, 3], provenance=1.0)
print(f"memory points: {len(mem)}   depth range obs0: {depths1[0].min():.1f}..{depths1[0].max():.1f} m")

def panel(name, tgt_c2w, gt_dir, gt_idx):
    r = render(mem, tgt_c2w, K, W, H, splat=2)
    gt = MD.load_frames(gt_dir, [gt_idx], W, H, DEV)[0]
    k, comp = knownness_field(r, th, tw)
    kfull = torch.nn.functional.interpolate(k[None, None], size=(H, W), mode="nearest")[0, 0]
    row = np.concatenate([to_img(gt), to_img(r["rgb"]), gray_to_img(r["cover"]), gray_to_img(kfull)], axis=1)
    cov = float(r["cover"].mean())
    print(f"  [{name}] target {gt_dir.split('/')[-1]}#{gt_idx}: coverage={cov:.3f}  k.mean={float(k.mean()):.3f}")
    return row

rows = []
# A) held-out traj_01 frame 15 (just past last obs) — small baseline
rows.append(panel("A self t01#15", c2w1[15], FR1, 15))
# B) cross-clip: traj_02 frames in the shared-start region (should be well covered by t01 memory)
rows.append(panel("B revisit t02#4", c2w2[4], FR2, 4))
rows.append(panel("B revisit t02#8", c2w2[8], FR2, 8))
# C) diverged region: traj_02 frame 40 (t01 memory should NOT cover it -> low knownness)
rows.append(panel("C novel t02#40", c2w2[40], FR2, 40))

grid = np.concatenate(rows, axis=0)
Image.fromarray(grid).save(f"{WORK}/viz/geom_validate.png")
print(f"saved {WORK}/viz/geom_validate.png")
print("columns: [GT | reprojected control | coverage | knownness]")
