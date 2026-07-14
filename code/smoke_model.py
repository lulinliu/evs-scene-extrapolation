"""CPU wiring smoke for the sensor-token WanCameraDFModel (1.3B, random init -> no weights/GPU).

Checks:
  1. forward runs with per-frame timesteps + camera latents + ray plucker + evidence; output shape ok;
  2. ALL new modules (camera adapter, ray-PE, evidence embeds) are no-ops at init -> full == base;
  3. geometry helpers from synthetic poses return the right shapes; evidence in [0,1], own-frame >= 1/F.
"""
import os, sys
import numpy as np
import torch

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
sys.path.insert(0, os.path.dirname(__file__))
import diffsynth.models.wan_video_dit as D
D.FLASH_ATTN_3_AVAILABLE = D.FLASH_ATTN_2_AVAILABLE = D.SAGE_ATTN_AVAILABLE = False

from evs_model import (build_model, camera_latents_from_poses, token_ray_plucker,  # noqa: E402
                       evidence_weight)


def synth_poses(F=12):
    poses = np.zeros((F, 7), np.float32)
    poses[:, 0] = np.linspace(0, 1.1, F)          # translate along x
    poses[:, 6] = 1.0                             # quat xyzw = identity
    intr = np.tile(np.array([0.45, 0.8, 0.5, 0.5], np.float32), (F, 1))
    return poses, intr


def main():
    torch.manual_seed(0)
    m, cfg = build_model("1.3B", device="cpu", dtype=torch.float32, random_init=True, full_ft=True)
    m.eval()

    F, hl, wl, Hf, Wf = 3, 16, 16, 128, 128       # latent F=3, latent 16x16, full 128, token 8x8
    th, tw = hl // 2, wl // 2
    L = F * th * tw
    x = torch.randn(1, 16, F, hl, wl)
    context = torch.zeros(1, 32, cfg["text_dim"])
    timestep = torch.tensor([[0.0, 500.0, 999.0]])  # DF: frame0 clean context, rest target

    poses, intr = synth_poses(12)
    cam = camera_latents_from_poses(poses, intr, Wf, Hf, F).unsqueeze(0)        # [1,24,F,Hf,Wf]
    ray = token_ray_plucker(poses, intr, th, tw, F).unsqueeze(0)               # [1,L,6]
    evi = evidence_weight(poses, intr, th, tw, F).unsqueeze(0)                 # [1,L]

    with torch.no_grad():
        y_base = m(x, timestep, context)
        y_full = m(x, timestep, context, control_camera_latents_input=cam,
                   token_ray_plucker=ray, token_evidence=evi)

    d = (y_full - y_base).abs().max().item()
    n_tr = sum(p.numel() for p in m.trainable_parameters()) / 1e6
    checks = {
        "output shape == input": y_base.shape == x.shape,
        "sensor-token no-op @init (full==base)": d < 1e-3,
        "cam latents [1,24,F,Hf,Wf]": tuple(cam.shape) == (1, 24, F, Hf, Wf),
        "ray plucker [1,L,6]": tuple(ray.shape) == (1, L, 6),
        "evidence [1,L] in [0,1]": tuple(evi.shape) == (1, L) and float(evi.min()) >= 0 and float(evi.max()) <= 1.0,
        "evidence own-frame >= 1/F": float(evi.min()) >= 1.0 / F - 1e-4,
    }
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'XX'}] {k}")
    print(f"  |Δ|max(full-base) = {d:.2e}   evidence[min,max]=[{float(evi.min()):.3f},{float(evi.max()):.3f}]")
    print(f"  trainable params (full FT) = {n_tr:.1f}M")
    ok = all(checks.values())
    print("\nSMOKE:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
