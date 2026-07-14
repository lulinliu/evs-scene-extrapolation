"""EVS model: Wan-14B + Plücker camera control + Diffusion Forcing + geometry-aware "sensor tokens".

Token redesign — each token carries:
  (1) content latent (patch-embed + camera SimpleAdapter control),
  (2) a ray position code (world-frame Plücker) added to self-attn Q/K -> geometry-aware retrieval:
      when the target camera revisits a context pose, their rays coincide and attention retrieves them;
  (3) an evidence weight e_i (depth-hypothesis co-visibility): how many context frames observe this
      content. Injected as (a) a learned KEY embedding (well-observed tokens are more retrievable) and
      (b) a learned CONTENT channel (the model represents "well-observed vs weakly-observed").

Diffusion Forcing: independent per-frame noise; context frames sit clean (t=0) in-context = memory.
All new modules are ZERO-INIT, so an untrained model == the base Wan-T2V model.
Ray code + evidence are pure functions of the camera poses -> precomputable / cacheable.

Backbone = Wan-T2V DiT from the local Wan2.1-VACE-14B checkpoint (from_civitai strips vace* keys; the
VACE control branch is unused). Trained: full DiT fine-tune + camera adapter + ray/evidence embeds.
"""
import os, sys, glob
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

SE = os.environ.get("SE", "/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation")
sys.path.insert(0, os.path.join(SE, "code", "permavid_src", "prismworld"))
from diffsynth.models.wan_video_dit import (  # noqa: E402
    WanModel, SimpleAdapter, sinusoidal_embedding_1d, rope_apply, modulate,
)
from diffsynth.models.wan_video_camera_controller import ray_condition  # noqa: E402

WAN_CONFIGS = {
    "1.3B": dict(has_image_input=False, patch_size=(1, 2, 2), in_dim=16, dim=1536, ffn_dim=8960,
                 freq_dim=256, text_dim=4096, out_dim=16, num_heads=12, num_layers=30, eps=1e-6,
                 add_control_adapter=True, in_dim_control_adapter=24),
    "14B": dict(has_image_input=False, patch_size=(1, 2, 2), in_dim=16, dim=5120, ffn_dim=13824,
                freq_dim=256, text_dim=4096, out_dim=16, num_heads=40, num_layers=40, eps=1e-6,
                add_control_adapter=True, in_dim_control_adapter=24),
}


# ------------------------------------------------------------------ backbone loading
def load_wan_backbone(size, model_dir, device="cpu", dtype=torch.float32):
    from safetensors.torch import load_file
    cfg = dict(WAN_CONFIGS[size])
    shards = sorted(glob.glob(os.path.join(model_dir, "diffusion_pytorch_model*.safetensors")))
    assert shards, f"no safetensors in {model_dir}"
    sd = {}
    for s in shards:
        sd.update(load_file(s))
    sd2, _ = WanModel.state_dict_converter().from_civitai(sd)
    model = WanModel(**cfg)
    missing, unexpected = model.load_state_dict(sd2, strict=False)
    allow = ("freqs", "control_adapter")
    crit = [m for m in missing if not any(a in m for a in allow)]
    assert not crit, f"missing base keys: {crit[:8]}"
    assert not unexpected, f"unexpected base keys: {unexpected[:8]}"
    return model.to(device=device, dtype=dtype), cfg


def zero_init_camera_adapter(adapter: SimpleAdapter):
    nn.init.zeros_(adapter.conv.weight); nn.init.zeros_(adapter.conv.bias)
    for rb in adapter.residual_blocks:
        nn.init.zeros_(rb.conv2.weight); nn.init.zeros_(rb.conv2.bias)


# ------------------------------------------------------------------ pose -> geometry (cacheable)
def _prep_cams(poses_np, intr_np):
    """poses.npy (F,7) w2c[t,quat-xyzw] + intrinsics.npy (F,4) normalized ->
       (c2w_rel [F,4,4] rebased to frame0, intr_norm [F,4]) via the verified PermaVid path."""
    from utils.camera_convert import quaternion_to_w2c, poses_intrinsics_to_coordinates
    from diffsynth.models.wan_video_camera_controller import Camera, get_relative_pose
    w2c34 = quaternion_to_w2c(np.asarray(poses_np, np.float32))
    coords = poses_intrinsics_to_coordinates(w2c_poses=w2c34, intrinsics=np.asarray(intr_np, np.float32))
    cams = [Camera(c) for c in coords]
    c2w_rel = np.asarray(get_relative_pose(cams), np.float32)                         # (F,4,4)
    intr_norm = np.asarray([[c.fx, c.fy, c.cx, c.cy] for c in cams], np.float32)      # normalized
    return c2w_rel, intr_norm


def _latent_frame_src(F, F_lat):
    """latent temporal index -> representative source frame (Wan VAE stride 4, first-frame special)."""
    if F_lat <= 1:
        return [0]
    return [0] + [min(1 + (k - 1) * 4, F - 1) for k in range(1, F_lat)]


def camera_latents_from_poses(poses_np, intr_np, W, H, F_lat, device="cpu", dtype=torch.float32):
    """Full-res per-frame Plücker + 4-frame pack -> [24, F_lat, H, W] for the camera SimpleAdapter."""
    c2w, intr = _prep_cams(poses_np, intr_np)
    F = c2w.shape[0]
    Kpx = intr * np.array([W, H, W, H], np.float32)
    K = torch.as_tensor(Kpx, device=device).view(1, F, 4).float()
    c2w_t = torch.as_tensor(c2w, device=device).view(1, F, 4, 4).float()
    pl = ray_condition(K, c2w_t, H, W, device=device)[0].permute(0, 3, 1, 2).contiguous()  # [F,6,H,W]
    Fp = (F // 4) * 4
    pl = pl[:Fp].view(Fp // 4, 4, 6, H, W).reshape(Fp // 4, 24, H, W).permute(1, 0, 2, 3)   # [24,F//4,H,W]
    if pl.shape[1] < F_lat:
        pad = torch.zeros(24, F_lat - pl.shape[1], H, W, device=device, dtype=pl.dtype)
        pl = torch.cat([pad, pl], dim=1)
    return pl[:, :F_lat].to(dtype)


def token_ray_plucker(poses_np, intr_np, th, tw, F_lat, device="cpu", dtype=torch.float32):
    """Per-TOKEN world-frame Plücker ray at the DiT token grid -> [F_lat*th*tw, 6] (order f,h,w)."""
    c2w, intr = _prep_cams(poses_np, intr_np)
    F = c2w.shape[0]
    src = _latent_frame_src(F, F_lat)
    c2w_l = torch.as_tensor(c2w[src], device=device).view(1, F_lat, 4, 4).float()
    Kpx = intr[src] * np.array([tw, th, tw, th], np.float32)
    K = torch.as_tensor(Kpx, device=device).view(1, F_lat, 4).float()
    pl = ray_condition(K, c2w_l, th, tw, device=device)[0]                            # [F_lat,th,tw,6]
    return pl.reshape(F_lat * th * tw, 6).to(dtype)


def evidence_weight(poses_np, intr_np, th, tw, F_lat, device="cpu", n_depths=8, dtype=torch.float32):
    """(B) depth-hypothesis co-visibility. For each token ray, sample n_depths candidate depths, project
    the 3D points into every latent frame, and take e_i = max_over_depth(fraction of frames that see it).
    Depth-free (hypothesize depth, marginalize by max). -> [F_lat*th*tw] in [0,1]. Own frame always sees
    it, so e_i>=1/F_lat; content covered by many frames -> higher e_i."""
    c2w, intr = _prep_cams(poses_np, intr_np)
    F = c2w.shape[0]
    src = _latent_frame_src(F, F_lat)
    Fl = len(src)
    c2w_l = torch.as_tensor(c2w[src], device=device).float()                          # [Fl,4,4]
    w2c_l = torch.inverse(c2w_l)
    Kpx = torch.as_tensor(intr[src], device=device).float() * torch.tensor([tw, th, tw, th], device=device)
    ys, xs = torch.meshgrid(torch.arange(th, device=device).float() + 0.5,
                            torch.arange(tw, device=device).float() + 0.5, indexing="ij")
    xs = xs.reshape(-1); ys = ys.reshape(-1)                                          # [P]
    P = th * tw
    fx, fy, cx, cy = Kpx[:, 0:1], Kpx[:, 1:2], Kpx[:, 2:3], Kpx[:, 3:4]               # [Fl,1]
    d_cam = torch.stack([(xs[None] - cx) / fx, (ys[None] - cy) / fy, torch.ones(Fl, P, device=device)], -1)
    d_world = torch.einsum("fij,fpj->fpi", c2w_l[:, :3, :3], d_cam)
    d_world = d_world / d_world.norm(dim=-1, keepdim=True)                            # [Fl,P,3]
    o_world = c2w_l[:, :3, 3][:, None, :]                                             # [Fl,1,3]
    R = float(c2w_l[:, :3, 3].std(0).norm().clamp(min=1e-3))
    depths = torch.logspace(np.log10(0.3 * R), np.log10(5.0 * R), n_depths, device=device)  # [D]
    pts = o_world[:, :, None, :] + depths.view(1, 1, -1, 1) * d_world[:, :, None, :]  # [Fl,P,D,3]
    pts_h = torch.cat([pts, torch.ones(Fl, P, n_depths, 1, device=device)], -1)      # [Fl,P,D,4]
    vis = torch.zeros(Fl, P, n_depths, device=device)
    for g in range(Fl):
        pc = torch.einsum("ij,fpdj->fpdi", w2c_l[g], pts_h)                          # cam coords in frame g
        z = pc[..., 2].clamp(min=1e-4)
        u = Kpx[g, 0] * pc[..., 0] / z + Kpx[g, 2]
        v = Kpx[g, 1] * pc[..., 1] / z + Kpx[g, 3]
        vis += ((pc[..., 2] > 1e-3) & (u >= 0) & (u < tw) & (v >= 0) & (v < th)).float()
    e = vis.max(dim=-1).values / Fl                                                  # [Fl,P]
    return e.reshape(Fl * P).to(dtype)


# ------------------------------------------------------------------ new (zero-init) modules
class RayPositionEmbed(nn.Module):
    """world-frame Plücker (6) -> dim additive position code for self-attn Q/K (zero-init)."""
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(6, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, plucker):
        return self.mlp(plucker.to(self.mlp[0].weight.dtype))


class EvidenceEmbed(nn.Module):
    """scalar evidence e in [0,1] -> dim embedding (Fourier feats + MLP, zero-init)."""
    def __init__(self, dim, n_freq=8):
        super().__init__()
        self.n_freq = n_freq
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq + 1, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, e):
        wdt = self.mlp[0].weight.dtype
        freqs = (2.0 ** torch.arange(self.n_freq, device=e.device)).view(1, 1, -1) * np.pi
        ang = e.unsqueeze(-1) * freqs
        feat = torch.cat([e.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(feat.to(wdt))


def _self_attn_inject(sa, x, freqs, ray_add, evi_k):
    q = sa.norm_q(sa.q(x)); k = sa.norm_k(sa.k(x)); v = sa.v(x)
    q = rope_apply(q, freqs, sa.num_heads)
    k = rope_apply(k, freqs, sa.num_heads)
    if ray_add is not None:
        q = q + ray_add; k = k + ray_add          # geometry: matching rays -> high q.k
    if evi_k is not None:
        k = k + evi_k                             # evidence: well-observed keys more retrievable
    return sa.o(sa.attn(q, k, v))


class RayBlockWrapper(nn.Module):
    """Base DiTBlock with ray + evidence injected into self-attn Q/K (reimplements block.forward)."""
    def __init__(self, base_block):
        super().__init__()
        self.base = base_block

    def forward(self, x, context, t_mod, freqs, ray_add=None, evi_k=None):
        b = self.base
        has_seq = len(t_mod.shape) == 4
        mod = (b.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=2 if has_seq else 1)
        if has_seq:
            mod = [m.squeeze(2) for m in mod]
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = mod
        x = b.gate(x, g_msa, _self_attn_inject(b.self_attn, modulate(b.norm1(x), s_msa, sc_msa),
                                               freqs, ray_add, evi_k))
        x = x + b.cross_attn(b.norm3(x), context)
        x = b.gate(x, g_mlp, b.ffn(modulate(b.norm2(x), s_mlp, sc_mlp)))
        return x


# ------------------------------------------------------------------ full model
class WanCameraDFModel(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.wan = base
        self.cfg = cfg
        assert self.wan.control_adapter is not None, "backbone built without add_control_adapter"
        zero_init_camera_adapter(self.wan.control_adapter)
        dim = cfg["dim"]
        self.ray_embed = RayPositionEmbed(dim)
        self.evi_key = EvidenceEmbed(dim)    # evidence -> key boost (retrievability)
        self.evi_tok = EvidenceEmbed(dim)    # evidence -> content property channel
        for i in range(len(self.wan.blocks)):
            self.wan.blocks[i] = RayBlockWrapper(self.wan.blocks[i])

    def set_trainable(self, full_ft=True):
        for p in self.wan.parameters():
            p.requires_grad_(full_ft)
        for p in self.wan.control_adapter.parameters():
            p.requires_grad_(True)
        for m in (self.ray_embed, self.evi_key, self.evi_tok):
            for p in m.parameters():
                p.requires_grad_(True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x, timestep, context, control_camera_latents_input=None,
                token_ray_plucker=None, token_evidence=None, use_gradient_checkpointing=False):
        wan = self.wan
        wdt = wan.patch_embedding.weight.dtype
        B = x.shape[0]
        x = wan.patch_embedding(x)                                   # [B,dim,F,h,w]
        if control_camera_latents_input is not None:
            x = x + wan.control_adapter(control_camera_latents_input.to(wdt))
        f, h, w = x.shape[2], x.shape[3], x.shape[4]
        x = rearrange(x, "b d f h w -> b (f h w) d")
        L = f * h * w
        if token_evidence is not None:                              # evidence content channel
            x = x + self.evi_tok(token_evidence.to(wdt))
        # per-frame timestep -> per-token (Diffusion Forcing)
        if timestep.dim() == 1:
            timestep = timestep[:, None].expand(B, f)
        tok_ts = timestep.reshape(B, f, 1).expand(B, f, h * w).reshape(B, L)
        temb = sinusoidal_embedding_1d(wan.freq_dim, tok_ts.reshape(-1)).to(wdt)
        t = wan.time_embedding(temb).view(B, L, wan.dim)
        t_mod = wan.time_projection(t).unflatten(2, (6, wan.dim))    # [B,L,6,dim] (block has_seq path)
        context = wan.text_embedding(context)
        freqs = torch.cat([
            wan.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            wan.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            wan.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(L, 1, -1).to(x.device)
        ray_add = self.ray_embed(token_ray_plucker) if token_ray_plucker is not None else None
        evi_k = self.evi_key(token_evidence) if token_evidence is not None else None

        for block in wan.blocks:
            if use_gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, ray_add, evi_k,
                                                      use_reentrant=False)
            else:
                x = block(x, context, t_mod, freqs, ray_add, evi_k)
        x = wan.head(x, t)
        x = wan.unpatchify(x, (f, h, w))
        return x


def build_model(size, model_dir=None, device="cpu", dtype=torch.float32, random_init=False, full_ft=True):
    if random_init:
        cfg = dict(WAN_CONFIGS[size])
        base = WanModel(**cfg).to(device=device, dtype=dtype)
    else:
        base, cfg = load_wan_backbone(size, model_dir, device=device, dtype=dtype)
    m = WanCameraDFModel(base, cfg).to(device=device, dtype=dtype)
    m.set_trainable(full_ft=full_ft)
    return m, cfg
