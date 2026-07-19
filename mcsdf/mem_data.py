"""Data + geometry layer for Memory-Conditioned Scene Diffusion Forcing (MCSDF).

Loads CARLA clips (frames + GT poses), converts CARLA/Unreal left-handed poses to an
OpenCV camera basis, builds intrinsics from FOV, and runs feed-forward metric depth.

Coordinate conventions
----------------------
CARLA/Unreal actor frame: X forward, Y right, Z up, LEFT-handed. `c2w_unreal_row_major`
is the camera actor's object->world matrix in that frame.

OpenCV optical frame: x right, y down, z forward (into scene). A point p_opt maps to the
UE actor frame by the permutation  p_ue = M @ p_opt  with
    M = [[0,0,1],[1,0,0],[0,-1,0]]     (orthogonal, det=-1 -> also flips handedness)
so world = R_ue @ M @ p_opt + t.  We fold M into the rotation and store an OpenCV c2w.
"""
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# optical(OpenCV) -> UE-actor axis permutation
M_OPT2UE = np.array([[0, 0, 1],
                     [1, 0, 0],
                     [0, -1, 0]], dtype=np.float64)

ORIG_W, ORIG_H, FOV_H_DEG = 1280, 720, 90.0


def intrinsics(W, H):
    """Pinhole K for a target resolution, from the 90-deg-horizontal-FOV source cam."""
    fx0 = ORIG_W / (2.0 * np.tan(np.deg2rad(FOV_H_DEG) / 2.0))   # = 640
    fy0 = fx0                                                    # square pixels
    cx0, cy0 = ORIG_W / 2.0, ORIG_H / 2.0
    sx, sy = W / ORIG_W, H / ORIG_H
    K = np.array([[fx0 * sx, 0, cx0 * sx],
                  [0, fy0 * sy, cy0 * sy],
                  [0, 0, 1]], dtype=np.float64)
    return K


def load_clip_poses(pose_json):
    """-> c2w_cv [N,4,4] OpenCV, and raw CARLA locations [N,3] (for sanity/extent)."""
    d = json.load(open(pose_json))
    c2w_cv, locs = [], []
    for fr in d["frames"]:
        Tue = np.array(fr["c2w_unreal_row_major"], dtype=np.float64)   # 4x4 object->world (UE)
        R, t = Tue[:3, :3], Tue[:3, 3]
        Rcv = R @ M_OPT2UE                                              # OpenCV cam -> world rotation
        C = np.eye(4); C[:3, :3] = Rcv; C[:3, 3] = t
        c2w_cv.append(C)
        loc = fr["carla_transform"]["location"]; locs.append([loc["x"], loc["y"], loc["z"]])
    return np.stack(c2w_cv), np.array(locs)


def load_frames(frame_dir, idxs, W, H, device="cpu"):
    """PNG frames -> float tensor [N,3,H,W] in [-1,1] (Wan VAE input range)."""
    imgs = []
    for i in idxs:
        im = Image.open(f"{frame_dir}/{i:03d}.png").convert("RGB").resize((W, H), Image.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im, np.float32)))
    x = torch.stack(imgs).permute(0, 3, 1, 2) / 127.5 - 1.0
    return x.to(device)


class MetricDepth:
    """Depth-Anything-V2 metric (outdoor). Returns per-pixel metric depth in meters."""
    def __init__(self, device="cuda",
                 repo="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
                 dtype=torch.float32):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForDepthEstimation.from_pretrained(repo, torch_dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, frame_dir, idxs, W, H):
        """PNG files -> depth [N,H,W] meters at the TARGET (W,H) grid."""
        imgs = [Image.open(f"{frame_dir}/{i:03d}.png").convert("RGB") for i in idxs]
        return self._run(imgs, W, H)

    @torch.no_grad()
    def infer_tensor(self, imgs):
        """imgs [N,3,H,W] in [-1,1] (in-memory frames) -> depth [N,H,W] meters at the same grid."""
        H, W = imgs.shape[-2:]
        pil = [Image.fromarray((((im.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8))
               for im in imgs]
        return self._run(pil, W, H).to(imgs.device)

    @torch.no_grad()
    def _run(self, pil_imgs, W, H):
        out = []
        for im in pil_imgs:
            inp = self.proc(images=im, return_tensors="pt").to(self.device)
            inp = {k: v.to(self.dtype) if v.is_floating_point() else v for k, v in inp.items()}
            pred = self.model(**inp).predicted_depth                      # [1,h,w] meters
            out.append(F.interpolate(pred[:, None].float(), size=(H, W), mode="bilinear",
                                     align_corners=False)[0, 0].cpu())
        return torch.stack(out)


def backproject(depth, c2w_cv, K):
    """depth [H,W] meters + OpenCV c2w [4,4] + K [3,3] -> world points [H*W,3] and valid mask.

    Torch, runs on depth.device. Returns (pts_world [P,3], uv [P,2] int, valid [H*W] bool)."""
    H, W = depth.shape
    dev = depth.device
    K = torch.as_tensor(K, dtype=torch.float32, device=dev)
    c2w = torch.as_tensor(c2w_cv, dtype=torch.float32, device=dev)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    z = depth
    x = (uu - cx) / fx * z
    y = (vv - cy) / fy * z
    p_opt = torch.stack([x, y, z], -1).reshape(-1, 3)                     # [P,3] OpenCV cam
    p_world = (c2w[:3, :3] @ p_opt.T).T + c2w[:3, 3]                      # [P,3]
    valid = (z.reshape(-1) > 0.1) & (z.reshape(-1) < 200.0)
    uv = torch.stack([uu.reshape(-1), vv.reshape(-1)], -1)               # [P,2]
    return p_world, uv, valid


def project(pts_world, c2w_cv, K, W, H):
    """world points [P,3] -> pixel uv [P,2] float + depth z [P] in the given camera.

    Inverse of backproject: p_opt = R^T (p_world - t); u=fx x/z+cx; v=fy y/z+cy."""
    dev = pts_world.device
    K = torch.as_tensor(K, dtype=torch.float32, device=dev)
    c2w = torch.as_tensor(c2w_cv, dtype=torch.float32, device=dev)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R, t = c2w[:3, :3], c2w[:3, 3]
    p_opt = (R.T @ (pts_world - t).T).T                                  # [P,3]
    z = p_opt[:, 2].clamp(min=1e-6)
    u = fx * p_opt[:, 0] / z + cx
    v = fy * p_opt[:, 1] / z + cy
    return torch.stack([u, v], -1), p_opt[:, 2]
