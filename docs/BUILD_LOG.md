# EVS build log

## 2026-07-12 (later 2) — sensor tokens + full 14B DF training pipeline; smoke PASSED, full run submitted

**Sensor-token model** (`code/evs_model.py`): each token = content + **ray position code** (world Plücker
-> `RayPositionEmbed` added to self-attn Q/K, zero-init; matching poses -> coincident rays -> retrieval) +
**evidence** `e_i` (depth-hypothesis co-visibility `evidence_weight`: sample K depths along the token ray,
project into all frames, e_i=max_depth(frac frames seeing it); -> `evi_key` KEY-boost + `evi_tok` content
channel). FSDP wraps `RayBlockWrapper` (reimplements block.forward to inject ray/evi; params gather at the
wrapper boundary). Geometry is pure-fn-of-poses -> cached. Camera control = PermaVid Plücker SimpleAdapter.

**Pipeline** (`code/`): `cache_clips.py` (VAE latents + poses + ray + evidence; `--shard/--nshards`),
`train_df.py` (accelerate FSDP, per-frame DF noise [context clean / target U(0,1)], TARGET-masked
flow-matching MSE, foreach=False AdamW, resume-from-latest + keep-last-3, `get_state_dict` consolidated save
w/ >20GB assert), `evs_fsdp.yaml` (16-GPU, no offload) + `evs_fsdp_2gpu.yaml` (offload, smoke),
`smoke_2gpu / cache_full / train_full_16gpu` sbatch. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**3 CPU smokes pass** (model no-op@init; sensor-token shapes + evidence∈[0.33,1]; DF train-step grads).
**2-GPU 14B smoke PASSED** (SLURM 274291, offload): 14.87B trainable, 8 steps loss ~0.4-0.6, **59.5 GB
CONSOLIDATED ckpt** (not block-free), ~110s/step (offload-slow, irrelevant to full run). Ckpt keys verified
reloadable (1113 keys, no FSDP prefix, blocks 0-39) -> resume works. Learned: 14B *full* FT OOMs 2xH200 at
AdamW (optimizer temp) -> offload for 2-GPU; 16-GPU shards optim 8x smaller -> fine.

**FULL RUN LIVE:** cache done (5784 clips). First 16-GPU launch (274328) FAILED on multi-node NCCL
(`socketPollConnect` — socket fallback on a non-routable ib* iface). Fabric: nodes have InfiniBand
(mlx5_0..11) + routable `bond0`; fix = `NCCL_SOCKET_IFNAME=bond0` + `GLOO_SOCKET_IFNAME=bond0` in the sbatch.
Resubmitted **274345 RUNNING** on dgx[035,047]: NCCL bootstrap on bond0 -> "Connected all trees",
**[step 10] loss~0.46, 19.75s/step** => ~33h for 6000 steps (fits 2-day wall). Checkpoints -> runs/full16gpu/.

### Next after training launches / produces checkpoints
- confirm 16-GPU step timing + loss trend; eval on held-out revisit clips (revisit consistency vs base floor).
- add knownness head (supervise from geometric co-visibility) — the calibration/novelty figure.


## 2026-07-12 (later) — PIVOT to Diffusion Forcing (memory is in-context, not a module)

User redirect: do scene extrapolation as **Diffusion Forcing** — input = context video + target
trajectory, output = target video; train with independent **per-frame noise levels**. Context frames
sit in the same latent sequence at noise≈0 (clean); target frames noised + denoised. So the "memory" is
the clean context tokens (native self-attention), and overlap→consistency is free (no warp, no separate
memory module). **The external MemAttn KV-bank from the earlier entry is DROPPED.** Positioning = DFoT /
History-Guided Video Diffusion recipe on Wan-VACE-14B + Plücker camera for posed scene extrapolation.

**Done + verified.** Rewrote `code/evs_model.py` → `WanCameraDFModel`: Wan-T2V backbone (VACE-14B, vace
stripped) + zero-init Plücker camera `SimpleAdapter` (additive at patch-embed, NOT via VACE module) +
**per-frame timesteps**. No surgery needed — `DiTBlock` takes 4-D `t_mod` (has_seq), `Head` takes per-token
`t` (len==3); we build a per-frame timestep and expand to that frame's tokens. Train = full DiT FT + camera
adapter. Added `build_control_camera_latents` (c2w+K → [24,F//4,H,W] packed Plücker). `code/smoke_model.py`
PASS: per-frame-t forward, scalar broadcast, camera no-op at init (Δ=0), cam-latent shape (24,3,128,128).

### Next (not started)
1. **Data pipeline** — mp4 datasets → clips: video→VAE latents [16,F,h,w]; per-frame c2w+K → camera latents
   [24,F//4,H,W]; designate first Tc frames as context. Start `data/revisit_static` (observe→away→return =
   overlap-consistency test). Loader for mp4+poses (warp control/mask now unused).
2. **DF training loop** — per-frame noise scheme (context~clean + target independent t; flow-matching
   velocity MSE, weight target frames); full DiT FT + camera adapter; FSDP for 14B.
3. **1.3B validation (1 GPU)** — does camera control learn + overlap stay consistent **vs base floor**; then 14B FSDP.

**Open:** exact per-frame noise scheme (fully-independent DF vs context-clean/target-noised); LoRA vs full-FT.

---

## 2026-07-12 — model wired + verified (SUPERSEDED memory part: external MemAttn, now dropped for DF)

**Done.** `code/evs_model.py` = `WanCameraMemModel`: frozen Wan-T2V backbone (from VACE-14B, `vace*`
keys stripped) + trainable **camera `SimpleAdapter`** (6-ch Plücker × 4-frame pack → 24ch, PixelUnshuffle8
+ Conv stride2 → additive at patch-embed; zero-init) + trainable **`MemAttn`** zero-init cross-attn at 8
blocks (14B: `[0,5,10,15,20,25,30,35]`). This is the `memattn-v2` lineage with the **warp branch replaced
by the camera adapter** → depth-free, end-to-end. Ported from `ref/scene_extrapolation/code/research/memattn/`
+ `.../diffsynth/models/wan_video_{dit,camera_controller}.py`.

**Verified.** `code/smoke_model.py` (CPU, 1.3B, random init — flips `FLASH_ATTN_*_AVAILABLE` to hit the
SDPA path): output shape == input latent; camera / memory / cam+mem are exact no-ops at init (Δ=0);
trainable = 204.8M (camera + 8× MemAttn), base 1419M frozen. `envs/cosmos-transfer2p5/bin/python`.

**Key facts locked in:** 14B cfg dim=5120/ffn=13824/heads=40/layers=40/in_dim=16; camera-latent packing
`[b,f,6,H,W]→[b,24,f//4,H,W]` (front-zero-pad to align to latents); base frozen, train {camera adapter, MemAttn}.

### Next (not started)
1. **Data pipeline** — adapt an existing dataset (start `data/longhorizon` or `data/revisit_static`) → clips:
   GT video→VAE latents, observed-frame memory bank, `c2w`+`K` → camera latents (full-res Plücker, 4-pack)
   + per-token pose/time for MemAttn. NOTE the prototype used preprocessed `.pt` (Kubric); mp4 datasets need a loader.
2. **Training loop** — port `ref/.../memattn/train_eval.py` rectified-flow velocity MSE; base frozen; train
   {camera adapter, MemAttn}; return/dynamic-region upweight. Parametric 1.3B/14B; FSDP for 14B (sbatch harness exists).
3. **1.3B validation (1 GPU)** — cheap go/no-go: does camera control learn (generation follows target camera?)
   and does memory improve revisit consistency **vs the base(+camera) floor** (the clean test the proto never ran)?
4. **14B FSDP run** — the real result once 1.3B is green.

**Open decision that shapes (1)–(2):** start **teacher-forced single-window** (proto style — fastest to a
base-floor signal) then add **persistent recurrent rollout** (the real thesis), vs go straight to rollout.
Recommendation: single-window first to de-risk that camera+memory trains at all, then rollout.
