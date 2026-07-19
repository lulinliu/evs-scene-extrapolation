"""3D-geometry information-exchange modules for I2V-MCSDF.

Three explicit pathways beyond I2V's native concat+self-attn (which carries the reprojected
memory through the `y` channel):

  * Pos3D          — world-3D position embedding added to attention Q/K (RoPE-like), so tokens
                     and memory that share a 3D location share a code -> geometry-keyed matching.
  * MemoryRead     — (a) geometry-keyed CROSS-ATTENTION from target tokens to a persistent slot
                     bank (read content, incl. outside the current reprojection); and
                     (b) a confidence-gated ResNet SHORTCUT that copies the per-token reprojected
                     memory feature straight through -> hard preservation of known content.

All output projections are zero-initialised, so at init these modules are no-ops and the model
equals the base I2V network (safe warm start).
"""
import torch
import torch.nn as nn


def fourier3d(X, n=8):
    """X [...,3] world meters -> [..., 3*2*n] sin/cos features (additive-PE variant, legacy)."""
    freqs = (2.0 ** torch.arange(n, device=X.device, dtype=X.dtype)) * torch.pi
    a = X.unsqueeze(-1) * freqs                     # [...,3,n]
    return torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)


def _rot_half_interleaved(x):
    """(x0,x1,x2,x3,...) -> (-x1,x0,-x3,x2,...) for interleaved rotary pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


class Rope3D(nn.Module):
    """True 3D rotary position embedding: relative, translation-equivariant, norm-preserving.

    head_dim is partitioned into 3 axis groups (x,y,z); each pair is rotated by
    angle = world_coord[axis] * scale * freq. After rotation q_i . k_j depends only on the
    RELATIVE displacement (X_i - P_j) -> the same 3D world point (Δ=0) gives identity rotation
    -> content aligns regardless of which frame/camera/time observed it. No learned params.
    """
    def __init__(self, head_dim, theta=100.0, scale=0.05):
        super().__init__()
        assert head_dim % 2 == 0
        P = head_dim // 2                            # number of rotary pairs
        base = P // 3
        pairs = [base, base, P - 2 * base]           # pairs per axis (x,y,z)
        freqs, axis = [], []
        for a, np_ in enumerate(pairs):
            for k in range(np_):
                freqs.append(theta ** (-k / max(np_, 1)))
                axis.append(a)
        self.register_buffer("freqs", torch.tensor(freqs), persistent=False)   # [P]
        self.register_buffer("axis", torch.tensor(axis), persistent=False)     # [P] in {0,1,2}
        self.scale = scale

    def forward(self, x, coords):
        """x [B,H,L,head_dim]; coords [B,L,3] world meters. Returns rotated x (same shape)."""
        c = coords[..., self.axis] * self.scale                     # [B,L,P] per-pair coord
        ang = c * self.freqs.to(c.dtype)                            # [B,L,P]
        cos = ang.cos().repeat_interleave(2, -1)[:, None]           # [B,1,L,head_dim]
        sin = ang.sin().repeat_interleave(2, -1)[:, None]
        return x * cos.to(x.dtype) + _rot_half_interleaved(x) * sin.to(x.dtype)


class Pos3D(nn.Module):
    """3D world-position -> dim additive code for attention Q/K (zero-init)."""
    def __init__(self, dim, n=8, scale=0.03):
        super().__init__()
        self.n, self.scale = n, scale
        self.mlp = nn.Sequential(nn.Linear(3 * 2 * n, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, X):                            # X [...,3] meters
        return self.mlp(fourier3d(X * self.scale, self.n).to(self.mlp[0].weight.dtype))


class MemoryRead(nn.Module):
    """Geometry-keyed cross-attn read of a slot bank + confidence-gated ResNet shortcut.
    Runs in a compact internal dim `md` (<< model dim) to stay light on the 14B backbone."""
    def __init__(self, dim, heads, slot_feat=3, tok_feat=16, md=1024, mheads=8):
        super().__init__()
        self.h, self.dh = mheads, md // mheads
        self.q = nn.Linear(dim, md)
        self.mem_k = nn.Linear(slot_feat, md)
        self.mem_v = nn.Linear(slot_feat, md)
        self.o = nn.Linear(md, dim); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.rope = Rope3D(self.dh)                 # true 3D rotary on the memory cross-attn
        # ResNet shortcut: per-token reprojected feature -> dim, gated by (confidence, knownness)
        self.sc_proj = nn.Linear(tok_feat, dim)
        nn.init.zeros_(self.sc_proj.weight); nn.init.zeros_(self.sc_proj.bias)
        self.sc_gate = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, Xtok, slot_P, slot_F, slot_mask, r_feat, r_conf, r_known):
        """x [B,L,dim]; Xtok [B,L,3]; slot_P [B,S,3]; slot_F [B,S,slot_feat];
        slot_mask [B,S] (1=valid); r_feat [B,L,tok_feat]; r_conf,r_known [B,L]."""
        B, L, D = x.shape
        dt = x.dtype
        # ---- geometry-keyed cross-attention read with true 3D RoPE (relative world position) ----
        q = self.q(x).view(B, L, self.h, self.dh).transpose(1, 2)                  # [B,H,L,dh]
        k = self.mem_k(slot_F.to(dt)).view(B, -1, self.h, self.dh).transpose(1, 2)
        v = self.mem_v(slot_F.to(dt)).view(B, -1, self.h, self.dh).transpose(1, 2)
        q = self.rope(q, Xtok)                     # rotate query by token world position
        k = self.rope(k, slot_P)                   # rotate key by slot world position -> relative
        bias = torch.where(slot_mask.bool(), 0.0, float("-inf")).view(B, 1, 1, -1).to(dt)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)   # flash
        x = x + self.o(out.transpose(1, 2).reshape(B, L, self.h * self.dh))
        # ---- confidence-gated ResNet shortcut (hard preservation of known content) ----
        alpha = torch.sigmoid(self.sc_gate(torch.stack([r_conf, r_known], -1).to(dt)))   # [B,L,1]
        x = x + alpha * self.sc_proj(r_feat.to(dt))
        return x
