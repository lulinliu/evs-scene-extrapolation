# MCSDF — Memory-Conditioned Scene Diffusion Forcing

> **Sample unknown regions once, then remember and render them consistently.**

An implementation of the *knowingness / persistent-memory* mechanism for EVS scene
extrapolation, built on **Wan2.1-VACE-1.3B** (diffsynth 2.0.17). Design rationale lives in
[`../docs/KNOWINGNESS_DESIGN.md`](../docs/KNOWINGNESS_DESIGN.md).

The thesis: a video-diffusion model doing arbitrary posed extrapolation should not re-guess
already-seen geometry. It should maintain a **persistent world-space memory**, decide per
target token whether the corresponding world surface is **known** (in memory) or **unknown**,
reuse known content, and generate unknown content **once** — after which that content becomes
persistent world state and is reproduced consistently on any future revisit.

## Method

Two conditioning channels, both driven by the **same** world-space knownness field
`k ∈ [0,1]` (not a 2D per-clip map — a 3D memory *rendered* into the current camera):

1. **VACE control** — the memory is z-buffer-rendered into the target view to produce a
   reprojected control image + an unknown mask `(1-k)`. VACE reuses the known content and
   inpaints the unknown (native `vace_video` / `vace_video_mask` interface).
2. **Per-token Diffusion Forcing** — the DiT runs with an arbitrary per-token timestep
   `t_i` (the `DiTBlock` `has_seq` path, `t_mod` shape `[B,L,6,dim]`). Known tokens denoise
   from a low noise ceiling seeded from the reprojected-memory latent; unknown tokens from
   full noise. `t_i = min(u, 1 − λ·k_i)` — a strict generalization of the binary
   clean-context / noisy-target split (`λ=0` recovers the stock synchronous sampler).

Training uses an AsyncPatch-style sampler: never draw per-token `t` i.i.d. (concentration of
measure makes the inference-time states measure-zero); draw a global mean, spread it **along
knownness**, and keep a fraction of plain per-frame Diffusion-Forcing steps in-distribution.
Loss is the flow-matching velocity `v = noise − x0`, up-weighted on unknown tokens.

### Why the memory is 3D, not a 2D noise map

Knownness must survive camera motion — once you rotate, the old image plane is gone. So the
state is a **persistent voxel-hashed point memory** in world coordinates; the per-token noise
map is its *render* into the current camera, exactly as a depth buffer is the render of 3D
geometry. Depth (feed-forward metric) is used only as a **memory index** to place content in
3D — never as a pixel source.

## Layout

```
mcsdf/
  mcsdf/
    mem_data.py       frame/pose loading, CARLA-UE -> OpenCV coords, intrinsics, metric depth
    world_memory.py   PointMemory (voxel-hash fuse/write) + render (z-buffer) + knownness_field
    model.py          Wan2.1-VACE-1.3B loader + per-token DF forward + VACE conditioning
  precompute.py         build memory, render control video+mask, VAE-encode, cache per clip
  precompute_outback.py out-and-back variant (genuine within-window revisit with real GT)
  fit.py                overfit dit+vace with per-token knownness DF + periodic sampling viz
  validate_geometry.py  sanity: build memory, reproject into held-out/cross-clip poses vs GT
```

## Setup

Environment (torch 2.6 / CUDA 12.8 / numpy pinned 1.26.4, diffsynth 2.0.17, PermaVid, depth
model) is documented in [`../SETUP_LOCAL.md`](../SETUP_LOCAL.md). Weights used:

- `Wan-AI/Wan2.1-VACE-1.3B` (~19 GB) → `$MCSDF_VACE`
- `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` (~1.3 GB, via `transformers`)

Paths are configurable by env var (defaults target the dev box):

| var | meaning | default |
|-----|---------|---------|
| `MCSDF_VACE` | Wan2.1-VACE-1.3B checkpoint dir | `/DATA/lulin/ckpts/Wan2.1-VACE-1.3B` |
| `MCSDF_DATA` | CARLA bundle (`camera_poses/`, videos) | `/DATA/lulin/scene/extracted` |
| `MCSDF_WORK` | frames / cache / runs / viz | `/DATA/lulin/evs_work` |

Extract frames first (one dir of `%03d.png` per clip under `$MCSDF_WORK/frames/<clip>`).

## Run

```bash
export CUDA_VISIBLE_DEVICES=1                      # pick a free GPU

# 0. sanity-check the geometry (reprojection must align with GT)
python validate_geometry.py

# 1. precompute per-clip memory + control + knownness cache
python precompute.py --clip traj_01 --obs 0-20
python precompute.py --clip traj_02 --obs 0-20
#    or the genuine within-window revisit setup (forward then retrace):
python precompute_outback.py --clip traj_01 --turn 40

# 2. overfit the memory-conditioned model
python fit.py --clips traj_01,traj_02 --steps 700 --lr 2e-5 --viz_every 100 --tag v1
```

`fit.py` writes reconstruction previews and checkpoints to `$MCSDF_WORK/runs/`.

## Status

Prototype, actively developed. Verified end-to-end on the CARLA `traj_01`/`traj_02` clips:

- **Geometry** — metric depth + GT poses fuse into a consistent world point cloud;
  cross-clip reprojection (traj_01 memory → traj_02 shared-start poses) aligns with GT, and
  the knownness field cleanly separates the shared region (high) from the diverged region
  (low). See `validate_geometry.py`.
- **Model** — VACE-1.3B loads under diffsynth 2.0.17; the per-token DF forward + VACE hint
  injection run forward+backward (grad-checkpointed, ~26 GB at 6 latent frames).
- **Fit** — the memory-conditioned per-token DF training loss decreases and the sampler
  produces trajectory-aligned street video.

Next: the out-and-back revisit evaluation (return-leg vs forward-leg consistency, with real
GT) and the cross-path shared-region consistency metric; then the autoregressive rollout for
cross-window (unbounded) extrapolation.

## Notes

- Built directly on the diffsynth 2.0.17 `WanVideoPipeline`; the repo's older `code/evs_model.py`
  targets a 1.x diffsynth API and is not used here.
- `permavid_pose_io.py` (in `../code`) is a reconstruction of PermaVid's private pose-IO glue,
  round-trip-verified against `utils.camera_convert.quaternion_to_w2c`.
