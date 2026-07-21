"""Shared conditioning + Diffusion-Forcing sampling helpers (used by train / eval / video).

Keeping these in the package (rather than importing across scripts) is what keeps the repo
tidy: scripts depend on `mcsdf`, never on each other.
"""
import numpy as np
import torch
import torch.nn.functional as Fn
from . import model as M


def up2(t):
    """token grid -> latent grid (x2 on both spatial axes)."""
    return t.repeat_interleave(2, -2).repeat_interleave(2, -1)


def to_img(x):
    return (((x.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy()).astype(np.uint8)


def prep_cond(pipe, c, dev):
    """Move a cached clip to device and build backbone-specific conditioning once.

    Cache dict must contain: x0, z_mem, k_tok, context, th, tw (+ N,H,W); for i2v also
    ref, Xtok, r_conf, slot_P, slot_F; for vace also vace_context."""
    d = {"x0": c["x0"].to(dev).float()[None], "z_mem": c["z_mem"].to(dev).float()[None],
         "k": c["k_tok"].to(dev).clamp(0, 1), "ctx": c["context"].to(dev),
         "th": c["th"], "tw": c["tw"]}
    C, F, h, w = d["x0"].shape[1:]
    L = F * d["th"] * d["tw"]
    if pipe._mcsdf_kind.startswith("vace"):
        d["vace"] = c["vace_context"].to(dev)
    else:
        y, clip = M.build_i2v_cond(pipe, c["ref"].to(dev), c["N"], c["H"], c["W"])
        d["y"], d["clip"] = y, clip
        r_feat = Fn.avg_pool2d(d["z_mem"][0].permute(1, 0, 2, 3), 2).permute(0, 2, 3, 1).reshape(1, L, C)
        d["mem"] = dict(Xtok=c["Xtok"].to(dev).reshape(1, L, 3),
                        slot_P=c["slot_P"].to(dev)[None], slot_F=c["slot_F"].to(dev)[None],
                        slot_mask=torch.ones(1, c["slot_P"].shape[0], device=dev),
                        r_feat=r_feat, r_conf=c["r_conf"].to(dev).reshape(1, L),
                        r_known=d["k"].reshape(1, L))
    return d


def fwd(pipe, d, x_t, tok_ts, grad_ckpt):
    if pipe._mcsdf_kind.startswith("vace"):
        return M.mcsdf_forward(pipe, x_t, tok_ts, d["ctx"], vace_context=d["vace"], grad_ckpt=grad_ckpt)
    return M.mcsdf_forward(pipe, x_t, tok_ts, d["ctx"], y=d["y"], clip_feature=d["clip"],
                           mem=d.get("mem"), grad_ckpt=grad_ckpt)


def mem_source(d, lam):
    """Memory-informed flow source: known tokens <- memory latent z_mem, unknown <- noise.
    Both train and sample use the interpolant x_t = (1-t)x0 + t*src, so the model learns to CLEAN
    the splat (known) and GENERATE (unknown) rather than denoise from an OOD memory init."""
    x0 = d["x0"]; C, F, h, w = x0.shape[1:]
    a = up2((lam * d["k"]).clamp(0, 1))[None, None].expand(1, C, F, h, w)   # per-token memory trust
    return a * d["z_mem"] + (1 - a) * torch.randn_like(x0)


@torch.no_grad()
def sample(pipe, d, lam=0.95, steps=24, hard=0.0):
    """Flow sampler from the memory-informed source to x0 (matches training)."""
    dev = pipe.device
    x0 = d["x0"]; C, F, h, w = x0.shape[1:]; th, tw = d["th"], d["tw"]; L = F * th * tw
    x = mem_source(d, lam).clone()
    us = torch.linspace(1, 0, steps + 1, device=dev)
    for i in range(steps):
        tok = torch.full((1, L), float(us[i]) * 1000, device=dev)
        pred = fwd(pipe, d, x.to(torch.bfloat16), tok, grad_ckpt=False)
        x = x + (us[i + 1] - us[i]) * pred.float()
    return x
