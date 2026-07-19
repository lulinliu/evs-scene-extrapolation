"""Persistent world-space point memory + reader (the knownness estimator).

Memory  = voxel-hashed 3D points, each with fused RGB feature, observation count,
          accumulated viewing direction, and an observed/hypothesis provenance flag.
Reader  = project the memory into a target camera with a z-buffer -> (a) a reprojected
          control image (the "known content" VACE conditions on) and (b) a per-token
          world-space knownness field k in [0,1] on the latent-token grid.

This is the geometry that turns "how many times / from where has this world surface been
seen" into a target-view signal, so it survives camera motion (a 2D map cannot).
"""
import numpy as np
import torch
from . import mem_data as MD

OBSERVED, HYPOTHESIS = 1.0, 0.0


class PointMemory:
    def __init__(self, voxel=0.10, device="cuda"):
        self.voxel = voxel
        self.device = device
        # per-point buffers (grown by write); dedup by voxel key
        self.pos = torch.zeros(0, 3, device=device)
        self.rgb = torch.zeros(0, 3, device=device)          # [-1,1]
        self.n = torch.zeros(0, device=device)               # observation/gen count
        self.vdir = torch.zeros(0, 3, device=device)         # summed unit viewing dir (cam->pt)
        self.prov = torch.zeros(0, device=device)            # 1 observed, 0 hypothesis
        self._key2idx = {}                                   # voxel key -> row

    def _keys(self, pos):
        q = torch.floor(pos / self.voxel).to(torch.int64).cpu().numpy()
        return [(int(a), int(b), int(c)) for a, b, c in q]

    @torch.no_grad()
    def write(self, pts_world, rgb, cam_center, provenance=OBSERVED, conf=1.0):
        """Fuse a set of world points (with per-point rgb) into the voxel memory.

        Additive, order-independent, NO decay. New voxels are created; existing voxels
        accumulate count + running-mean RGB + viewing direction. Hypothesis writes never
        overwrite an OBSERVED voxel's provenance (observation dominates)."""
        if pts_world.numel() == 0:
            return
        pts_world = pts_world.to(self.device); rgb = rgb.to(self.device)
        cam_center = torch.as_tensor(cam_center, dtype=torch.float32, device=self.device)
        vdir = pts_world - cam_center
        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        keys = self._keys(pts_world)
        # group by voxel so repeated keys in one write don't create duplicate rows
        new_pos, new_rgb, new_vdir, new_keys = [], [], [], []
        upd_idx, upd_rgb, upd_vdir = [], [], []
        seen_new = {}
        for i, k in enumerate(keys):
            if k in self._key2idx:
                upd_idx.append(self._key2idx[k]); upd_rgb.append(rgb[i]); upd_vdir.append(vdir[i])
            elif k in seen_new:
                j = seen_new[k]; new_rgb[j] = (new_rgb[j] + rgb[i]) / 2; new_vdir[j] = new_vdir[j] + vdir[i]
            else:
                seen_new[k] = len(new_pos)
                new_pos.append(pts_world[i]); new_rgb.append(rgb[i]); new_vdir.append(vdir[i]); new_keys.append(k)
        # apply updates to existing rows
        if upd_idx:
            idx = torch.tensor(upd_idx, device=self.device)
            r = torch.stack(upd_rgb); vd = torch.stack(upd_vdir)
            nprev = self.n[idx].clamp(min=1).unsqueeze(-1)
            self.rgb[idx] = (self.rgb[idx] * nprev + r) / (nprev + 1)
            self.vdir[idx] = self.vdir[idx] + vd
            self.n[idx] = self.n[idx] + conf
            self.prov[idx] = torch.maximum(self.prov[idx], torch.full_like(self.prov[idx], provenance))
        # append new rows
        if new_pos:
            P = torch.stack(new_pos); R = torch.stack(new_rgb); V = torch.stack(new_vdir)
            base = self.pos.shape[0]
            self.pos = torch.cat([self.pos, P]); self.rgb = torch.cat([self.rgb, R])
            self.vdir = torch.cat([self.vdir, V])
            self.n = torch.cat([self.n, torch.full((P.shape[0],), float(conf), device=self.device)])
            self.prov = torch.cat([self.prov, torch.full((P.shape[0],), float(provenance), device=self.device)])
            for j, k in enumerate(new_keys):
                self._key2idx[k] = base + j

    def __len__(self):
        return self.pos.shape[0]

    @torch.no_grad()
    def to_slots(self, coarse=0.5, max_slots=4096):
        """Voxel-pool points into a compact slot bank for cross-attention.
        Returns P [S,3] centroid, F [S,3] mean rgb, conf [S], prov [S]."""
        if len(self) == 0:
            z = torch.zeros(0, device=self.device)
            return z.view(0, 3), z.view(0, 3), z, z
        q = torch.floor(self.pos / coarse).to(torch.int64)
        key = q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791
        uniq, inv = torch.unique(key, return_inverse=True)
        S = uniq.shape[0]
        def pool(v, C):
            out = torch.zeros(S, C, device=self.device)
            out.index_add_(0, inv, v)
            cnt = torch.zeros(S, 1, device=self.device).index_add_(
                0, inv, torch.ones(len(self), 1, device=self.device))
            return out / cnt.clamp(min=1)
        P = pool(self.pos, 3); F = pool(self.rgb, 3)
        conf = torch.zeros(S, device=self.device).index_add_(0, inv, self.n)
        prov = pool(self.prov[:, None], 1)[:, 0]
        conf = torch.tanh(conf / 20.0)                         # squashed occupation count
        if S > max_slots:                                      # keep the best-observed slots
            idx = torch.topk(conf, max_slots).indices
            P, F, conf, prov = P[idx], F[idx], conf[idx], prov[idx]
        return P, F, conf, prov


@torch.no_grad()
def render(mem: PointMemory, c2w_cv, K, W, H, splat=2):
    """Z-buffered point splat of the memory into a target camera.

    Returns dict with:
      rgb      [3,H,W]  reprojected control image in [-1,1] (0 where uncovered)
      cover    [H,W]    1 where a memory point projected, else 0
      count    [H,W]    observation count n of the nearest point (0 where uncovered)
      ndir     [H,W]    #distinct-ish view dirs proxy = |sum vdir| (low = repeated same view)
      prov     [H,W]    provenance of nearest point (1 observed / 0 hypothesis)
    """
    dev = mem.device
    uv, z = MD.project(mem.pos, c2w_cv, K, W, H)
    u = uv[:, 0].round().long(); v = uv[:, 1].round().long()
    inb = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[inb], v[inb], z[inb]
    rgb = mem.rgb[inb]; n = mem.n[inb]; prov = mem.prov[inb]
    vdirnorm = mem.vdir[inb].norm(dim=-1) / n.clamp(min=1)   # ~1 if all same dir, ->0 if diverse
    out_rgb = torch.zeros(3, H, W, device=dev)
    out_xyz = torch.zeros(3, H, W, device=dev)                 # nearest-hit world position / pixel
    cover = torch.zeros(H, W, device=dev)
    count = torch.zeros(H, W, device=dev)
    ndir = torch.zeros(H, W, device=dev)
    provm = torch.zeros(H, W, device=dev)
    xyz_pts = mem.pos[inb]                                     # [M,3] world pos of visible points
    # sort ONCE far->near so nearer points overwrite (z-buffer via write order)
    order = torch.argsort(z, descending=True)
    u, v = u[order], v[order]
    rgb, n, prov, vdirnorm, xyz_pts = rgb[order], n[order], prov[order], vdirnorm[order], xyz_pts[order]
    flat_rgb = out_rgb.reshape(3, -1); flat_xyz = out_xyz.reshape(3, -1); flat_cov = cover.reshape(-1)
    flat_cnt = count.reshape(-1); flat_nd = ndir.reshape(-1); flat_pr = provm.reshape(-1)
    for du in range(-splat, splat + 1):                        # small square splat fills holes
        for dv in range(-splat, splat + 1):
            uu = (u + du).clamp(0, W - 1); vv = (v + dv).clamp(0, H - 1)
            lin = vv * W + uu
            flat_rgb[:, lin] = rgb.T
            flat_xyz[:, lin] = xyz_pts.T
            flat_cov[lin] = 1.0
            flat_cnt[lin] = n
            flat_nd[lin] = vdirnorm
            flat_pr[lin] = prov
    return {"rgb": out_rgb, "xyz": out_xyz, "cover": cover, "count": count, "ndir": ndir, "prov": provm}


def knownness_field(rendered, th, tw, n0=6.0):
    """Pool the pixel-grid render to the latent-token grid (th,tw) and fuse channels into
    a scalar knownness k in [0,1] plus its component channels.

    k combines: coverage (was anything seen), observation count (seen a lot -> known),
    and view diversity (seen from varied angles -> more reliably known)."""
    import torch.nn.functional as Fn
    def pool(x):  # avg-pool [H,W] -> [th,tw]
        return Fn.adaptive_avg_pool2d(x[None, None], (th, tw))[0, 0]
    cover = pool(rendered["cover"])
    cnt = pool(rendered["count"])
    ndir = pool(rendered["ndir"])
    prov = pool(rendered["prov"])
    nbar = torch.tanh(cnt / n0)                     # observation-count axis
    div = (1.0 - ndir).clamp(0, 1)                  # view diversity (0 if always same dir)
    k = cover * (0.5 * nbar + 0.3 * div + 0.2)      # covered & well-observed -> ~1
    k = (k * cover).clamp(0, 1)                     # uncovered -> 0
    return k, {"cover": cover, "nbar": nbar, "div": div, "prov": prov}
