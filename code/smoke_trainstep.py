"""CPU one-step DF training-logic test (1.3B random, no FSDP) -- catch step bugs before spending GPU.

Exercises exactly train_df.py's per-step math: on-the-fly camera latents, per-frame DF noise
(context clean / target noised), flow-matching target-masked loss, backward, grads on the new modules.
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
    poses = np.zeros((F, 7), np.float32); poses[:, 0] = np.linspace(0, 1.1, F); poses[:, 6] = 1.0
    intr = np.tile(np.array([0.45, 0.8, 0.5, 0.5], np.float32), (F, 1))
    return poses, intr


def main():
    torch.manual_seed(0)
    m, cfg = build_model("1.3B", device="cpu", dtype=torch.float32, random_init=True, full_ft=True)
    m.train()
    Fl, hl, wl, Hf, Wf = 3, 16, 16, 128, 128
    th, tw = hl // 2, wl // 2
    n_ctx = 1
    poses, intr = synth_poses(12)
    x0 = torch.randn(1, 16, Fl, hl, wl)
    cam = camera_latents_from_poses(poses, intr, Wf, Hf, Fl).unsqueeze(0)
    ray = token_ray_plucker(poses, intr, th, tw, Fl).unsqueeze(0)
    evi = evidence_weight(poses, intr, th, tw, Fl).unsqueeze(0)
    ctx = torch.zeros(1, 32, cfg["text_dim"])

    tf = torch.rand(Fl); tf[:n_ctx] = 0.0
    noise = torch.randn_like(x0)
    tfb = tf.view(1, 1, Fl, 1, 1)
    x_t = (1 - tfb) * x0 + tfb * noise
    v = noise - x0
    timestep = (tf * 1000.0).view(1, Fl)

    pred = m(x_t, timestep, ctx, control_camera_latents_input=cam,
             token_ray_plucker=ray, token_evidence=evi, use_gradient_checkpointing=True)
    err = (pred.float() - v.float()) ** 2
    mask = (tf > 0).view(1, 1, Fl, 1, 1).expand_as(err).float()
    loss = (err * mask).sum() / mask.sum().clamp(min=1.0)
    loss.backward()

    # grads should flow into the zero-init new modules (nonzero inputs -> nonzero dW even at init)
    g_ray = m.ray_embed.mlp[0].weight.grad
    g_cam = m.wan.control_adapter.conv.weight.grad
    g_evi = m.evi_tok.mlp[0].weight.grad
    n_with_grad = sum(1 for p in m.trainable_parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    checks = {
        "loss finite": torch.isfinite(loss).item(),
        "pred shape == x0": pred.shape == x0.shape,
        "n_ctx frames excluded from loss": int(mask[0, 0, :, 0, 0].sum().item()) == (Fl - n_ctx),
        "ray_embed has grad": g_ray is not None and torch.isfinite(g_ray).all().item(),
        "camera adapter has grad": g_cam is not None,
        "evidence embed has grad": g_evi is not None and torch.isfinite(g_evi).all().item(),
        "many params updated": n_with_grad > 50,
    }
    for k, val in checks.items():
        print(f"  [{'ok' if val else 'XX'}] {k}")
    print(f"  loss={loss.item():.4f}  params_with_nonzero_grad={n_with_grad}")
    ok = all(checks.values())
    print("\nTRAINSTEP SMOKE:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
