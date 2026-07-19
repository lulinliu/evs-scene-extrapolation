# EVS — Memory-Conditioned Scene Diffusion Forcing (MCSDF)

Diffusion-native posed scene extrapolation with a **persistent world memory**: given sparse
observations and a target camera trajectory, generate video along it — reusing content the
world memory has already established (hard consistency) and generating unknown regions once.

Built on **Wan2.1** (I2V-14B or VACE) with:
- a persistent **3D point memory** (depth + poses → world voxel hash),
- **per-token world-space knownness** driving a Diffusion-Forcing noise schedule,
- geometry-keyed **3D-RoPE cross-attention** read of the memory + a confidence-gated
  **ResNet shortcut** (hard preservation of known content).

## Folder structure

```
evs/
  mcsdf/                       core package (the ONLY source of shared code)
    mem_data.py                frame/pose loading, coords, intrinsics, metric depth
    world_memory.py            PointMemory (voxel fuse) + z-buffer render + knownness + slots
    mem3d.py                   Rope3D (true 3D rotary) + MemoryRead (cross-attn + shortcut)
    model.py                   Wan loaders (i2v14b/vace*), VAE, conditioning, per-token forward, LoRA
    sampling.py                shared prep_cond / DF sampler (train & eval import from here)
  scripts/
    re10k_curate.py            pick ~1000 good RE10K scenes -> data/re10k/manifest.json
    re10k_cache.py             manifest -> cached clips (shardable across GPUs)
    cache_carla.py, cache_carla_outback.py   CARLA prototype caching
    train.py                   dataset trainer (streams caches), LoRA + memory modules
    eval.py                    out-and-back revisit + mem ON/OFF ablation
    make_video.py              decode a sampled sequence to mp4
    validate_geometry.py       reprojection-vs-GT sanity
  data/
    re10k/{shards, cache, manifest.json}      RE10K pixelSplat shards + cached clips
    carla/{frames, cache}                     CARLA prototype clips
  configs/                     training configs (yaml)
  runs/                        run outputs (viz, ckpts, logs); runs/carla_prototype = first results
  checkpoints/                 exported checkpoints
```

Nothing shared lives in a script — scripts depend on `mcsdf`, never on each other.

## Environment

torch 2.6 / CUDA 12.8, **numpy pinned 1.26.4** (NGC image — any install must pin numpy).
diffsynth 2.0.17 (`/DATA/lulin/DiffSynth-Studio`). Weights: Wan2.1-I2V-14B-480P / VACE-14B /
VACE-1.3B under `/DATA/lulin/ckpts`; Depth-Anything-V2-Metric (Indoor for RE10K, Outdoor for
CARLA) via `transformers`.

## Pipeline (RE10K → 1k clips → finetune 3k steps)

```bash
cd /DATA/lulin/evs

# 1) curate ~1000 clips (downloads pixelSplat train shards, writes manifest + train/val split)
python scripts/re10k_curate.py --target 1000 --out data/re10k/manifest.json

# 2) cache the manifest to per-clip tensors — parallel across 8 GPUs (~1-2h)
for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python scripts/re10k_cache.py \
    --manifest data/re10k/manifest.json --shard $i --nshards 8 --out data/re10k/cache & done; wait

# 3) finetune I2V-14B MCSDF, 3000 steps
python scripts/train.py --data data/re10k/cache --backbone i2v14b --lora 32 \
    --steps 3000 --lr 5e-5 --out runs/re10k_i2v14b

# 4) evaluate revisit consistency (mem ON vs OFF ablation)
python scripts/eval.py --clip <key>_ob --ckpt runs/re10k_i2v14b/ckpt_last.pt
```

## Status

- Method + full pipeline implemented; geometry (RE10K depth+pose→memory→reproject) verified.
- CARLA prototype (overfit on 2 clips) in `runs/carla_prototype`: the geometry-memory
  mechanism causally improves revisit self-consistency (mem ON vs OFF, +2.4 dB), isolated via
  ablation. Absolute quality is rough (2-clip overfit) — hence the RE10K finetune.
- Next: 1k-clip RE10K finetune (this pipeline), then the self-attn hybrid 3D-RoPE.
