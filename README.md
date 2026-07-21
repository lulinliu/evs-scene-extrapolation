# EVS / MCSDF — Memory-Conditioned Scene Diffusion Forcing

> **Sample the unknown once, then remember and render it consistently.**

Diffusion-native **posed scene extrapolation**: given sparse observed frames and an arbitrary
target camera trajectory, generate the video along it — *reusing* what a persistent 3D world
memory already knows, *generating* the unknown, and keeping it *consistent* when the camera
revisits. The aim is to replace a 3DGS reconstruction with a single generative model that can
also imagine unobserved regions.

Built on **Wan2.1** (I2V-14B, and a VACE variant), finetuned with LoRA + small geometry modules.

![architecture](docs/architecture.png)

---

## 1. Thesis

3DGS renders a fixed reconstructed world faithfully but cannot imagine the unobserved. A plain
video diffusion model can extrapolate but has no persistent world state, so it re-hallucinates
inconsistently on revisit. MCSDF adds a **persistent, geometry-indexed world memory** to a video
diffusion model and drives generation by a **world-space knownness** signal:

- content the memory has established → **reused** (low effective noise, memory-informed source);
- unobserved content → **generated once**, then **written back** into the memory so a later
  revisit reads back the same world (consistency by construction of the memory, not by luck).

The per-token noise “map” is **not** a 2D per-clip map — it is the 3D memory *rendered into the
current camera*, so knownness survives camera motion.

## 2. Design

### 2.1 Persistent world memory (`mcsdf/world_memory.py`)
A voxel-hashed set of 3D points in **world coordinates**, each carrying position, appearance,
observation count `n`, accumulated viewing directions, and an observed/hypothesis flag. It is
built by lifting frames to 3D (feed-forward metric depth + camera poses; **depth is a memory
index, never a pixel source**), accumulates additively across the trajectory, and does not
forget. This is the state that stands in for a 3DGS fit.

### 2.2 Reader → knownness (per target view)
The memory is z-buffer-**rendered** into the target camera, producing per token:
- **knownness** `k ∈ [0,1]` = coverage × observation-count × view-diversity;
- **`z_mem`** = the reprojected memory latent (the content to reuse);
- **`X`** = the token’s 3D world position (key for geometry-keyed attention).

### 2.3 Four conditioning channels into the Wan DiT (`mcsdf/model.py`, `mcsdf/mem3d.py`)
1. **concat + self-attn** — I2V-native reference-image latent `y` + CLIP.
2. **3D-RoPE cross-attention** — target tokens (Q at `X`) read a slot bank (K,V at `P`) with a
   *true relative 3D rotary* (`Rope3D`): the same world point matches across any frame/camera.
3. **confidence-gated ResNet shortcut** — exact-3D-match memory feature copied through (hard
   preservation), gated by confidence/knownness (observation over hypothesis).
4. **per-token Diffusion Forcing** — knownness sets the per-token noise level (known low / unknown
   high). The DiT already accepts per-token timesteps (`t_mod` `[B,L,6,dim]`).

### 2.4 The training objective (the key correctness fix — see §6)
Train a rectified flow from a **memory-informed source** to the clean latent, matching inference:
```
src_i = a_i · z_mem_i + (1 - a_i) · noise_i,     a_i = clip(λ · k_i, 0, 1)
x_t   = (1 - t) · x0 + t · src ,   target v = src - x0
```
So the model learns to **clean the splat** where known (`src ≈ z_mem → x0`) and **generate** where
unknown (`src ≈ noise → x0`); unknown tokens are up-weighted in the loss to force generation. The
sampler starts at `x = src` and integrates to `x0` — identical construction, no train/inference gap.

### 2.5 Write-back (sample-once)
Generated unknown content is back-projected into the memory as hypothesis points, so revisiting
the region reads back the same world. (Designed; exercised by the out-and-back setup.)

## 3. Repository layout

```
evs/
  mcsdf/                 core package (single source of shared code)
    mem_data.py          frame/pose loading, CARLA-UE & OpenCV coords, intrinsics, metric depth
    world_memory.py      PointMemory (voxel fuse) + z-buffer render (rgb/xyz/knownness) + slot bank
    mem3d.py             Rope3D (relative 3D rotary) + MemoryRead (geometry-keyed cross-attn + shortcut)
    model.py             Wan loaders (i2v14b / vace14b / vace13b), VAE, VACE & I2V conditioning,
                         per-token forward, attach_mem, LoRA
    sampling.py          memory-informed source + shared prep_cond / flow sampler (train & eval)
  scripts/
    re10k_curate.py      pick ~1000 RE10K pixelSplat scenes -> manifest (+ train/val split)
    re10k_cache.py       manifest -> cached clips (out-and-back, pose<->depth scale-align,
                         memory/knownness/slots/VAE); shardable across GPUs
    cache_carla*.py      CARLA prototype caching (incl. out-and-back revisit)
    train.py             dataset trainer, LoRA + memory modules, 2+ GPU DDP (torchrun)
    infer.py             checkpoint -> mp4 (GT / generated / memory), dataset-agnostic
    eval.py              out-and-back revisit + memory ON/OFF ablation
    diagnose.py          localize model-vs-sampler quality (SDEdit recon vs full sampler)
    make_video.py, validate_geometry.py, push_hf_space.py
  docs/                  architecture.svg/.png (+ make_arch.py)
  configs/               training configs
  data/  runs/  checkpoints/     (gitignored — large artifacts)
  viz.html               self-contained results page (architecture + inference videos)
```

## 4. Environment

torch 2.6 / CUDA 12.8 (NGC image), **numpy pinned 1.26.4** (any pip install must re-pin it),
diffsynth 2.0.17. Weights under `$MCSDF_*`: Wan2.1-I2V-14B-480P / VACE-14B / VACE-1.3B, and
Depth-Anything-V2-Metric (Indoor for RE10K, Outdoor for CARLA), via `transformers`.

**Blackwell/NCCL fix (RTX PRO 6000, sm_120):** the container’s NCCL 2.25.1 lacks Blackwell
kernels — *every* multi-GPU collective fails `Cuda failure invalid argument`. Fix: `pip install
'nvidia-nccl-cu12>=2.27'`, point `/usr/lib/x86_64-linux-gnu/libnccl.so.2` at it, and move the old
`libnccl.so.2.25.1` out of the lib dir (else `ldconfig` reverts the symlink by soname). Then 2-GPU
DDP works with GPU-resident gradients.

## 5. Pipeline

```bash
export CUDA_VISIBLE_DEVICES=...        # pick free GPUs (this box is shared)

# RE10K: curate 1000 clips -> cache (8-GPU parallel) -> finetune -> infer/eval
python scripts/re10k_curate.py --target 1000 --out data/re10k/manifest.json
for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python scripts/re10k_cache.py \
    --manifest data/re10k/manifest.json --shard $i --nshards 8 & done; wait
CUDA_VISIBLE_DEVICES=6,7 python -m torch.distributed.run --nproc_per_node=2 scripts/train.py \
    --data data/re10k/cache --backbone i2v14b --lora 32 --steps 3000 --out runs/re10k_i2v14b
python scripts/infer.py --ckpt runs/re10k_i2v14b/ckpt_last.pt --clips data/re10k/cache/<key>.pt
python scripts/diagnose.py --clip data/re10k/cache/<key>.pt   # model-vs-sampler localization
```
Data source: `yiren-lu/re10k_pixelsplat` (train split; frames + poses in-shard, no YouTube).

## 6. Results & honest findings

**CARLA prototype (overfit 2 clips).** End-to-end verified; an out-and-back **memory ON/OFF
ablation** showed the geometry memory *causally* improves revisit self-consistency (**+2.4 dB**,
isolated from confounds). Absolute quality rough (2-clip overfit).

**RE10K 1000-clip finetune (I2V-14B + LoRA, 2-GPU).** A rigorous diagnosis (`diagnose.py`,
control experiments) established:
- **The model learns.** SDEdit reconstruction of *training* clips reaches **36.7 dB** — the DiT,
  VAE, conditioning and training are sound.
- **But the first sampler was the weak link, and deeper: the model behaved as a *splat cleaner*.**
  Versus a trivial “decode the memory reprojection” baseline, the model helped where coverage was
  good (frame-0 24.0 vs 16.8 dB) but **did not beat the splat where generation was actually needed**
  (uncovered frame 15.5 vs 16.2 dB). The generation half — the whole reason to use diffusion over
  3DGS — was not working.
- **Root cause:** train/inference mismatch. Training denoised *noised clean x0*; inference started
  known tokens from the *degraded splat* `z_mem` — a distribution the model never saw — so it
  reproduced the splat’s degradation instead of cleaning/generating.
- **Fix (§2.4):** train from the same **memory-informed source** used at inference, with unknown
  tokens up-weighted. KPI to accept the fix: **unknown-region PSNR must beat the splat baseline.**

This repo records the negative results and controls, not just the wins — the KPI-gated retrain is
the current state.

## 7. Notes
- **VACE vs I2V:** VACE’s control-video+mask is the natural “reuse known / inpaint unknown”
  interface and has a 1.3B variant; I2V has no 1.3B and no per-region control. Both are supported;
  the RE10K run uses I2V-14B. (The comparison is a deliberate open axis, per request.)
- `code/permavid_pose_io.py` (older tree) is a reconstruction of PermaVid’s private pose-IO glue,
  round-trip-verified against `utils.camera_convert.quaternion_to_w2c`.
- Design rationale and the 60-agent design study live in `docs/` and the project memory.

## 8. Status
Prototype, actively developed. Geometry validated; CARLA ablation positive; RE10K diagnosis done;
the memory-informed-source retrain is running and gated on beating the splat baseline in unknown
regions. Not yet a finished NVS system.
