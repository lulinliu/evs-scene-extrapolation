# EVS — Extrapolative Visual Sensing from Posed Images

> Working codename: **EVS** (system) / **GEM** = Generative Evidence Memory (the mechanism).
> This folder is the clean consolidation of the memory-mechanism work that currently lives
> scattered as prototypes inside `../scene_extrapolation/` (`runs/memattn_proto*`,
> `runs/revisit_train`, `code/revisit/`, `loop_closure_*.json`). See `ref/scene_extrapolation`.

> ## ⚠ PIVOT (2026-07-12) — WARP IS DROPPED
> Warp+inpaint requires depth and is a 2-stage crutch that contradicts the depth-free thesis.
> **New base = camera-controlled video diffusion: condition directly on camera pose (Plücker ray maps),
> end-to-end, no warp / no depth.** Sections 3–5 below still describe the old warp framing and are being
> rewritten. Current truth:
> - **V0 base already EXISTS and works**: `Wan2.1-I2V-14B-480P` (NOT VACE) + PermaVid `SimpleAdapter`
>   Plücker camera control (6-ch Plücker → PixelUnshuffle8 → Conv2d stride2 → ResidualBlock, additive on
>   patch tokens). Complete 67.6GB ckpt → `evs/ckpts/v0_camera_i2v14b_permavid/step-3500.safetensors`.
>   Trainer = PermaVid/diffsynth `train.py` via `code/revisit/i2v14b_train_entry_permavid.py` (FSDP-safe save).
>   GAP: no quantitative eval yet → establishing the V0 camera-fidelity number is the immediate next step.
> - **Memory = Diffusion Forcing, in-context (NOT a module).** [SUPERSEDES the external MemAttn/GEM idea.]
>   Train with independent per-frame noise: context video frames sit in the same latent sequence at noise≈0
>   (clean), target frames are noised + denoised. Self-attention reads the clean context; overlap between
>   target trajectory and context stays consistent (3DGS-like) with no warp. Per-frame noise => arbitrary
>   trajectory + autoregressive rollout. Wan needs NO surgery (DiTBlock 4-D `t_mod`, Head per-token `t`).
>   Positioning = DFoT / History-Guided Video Diffusion, on Wan-VACE-14B + Plücker camera. See `BUILD_LOG.md`.
> - **Ladder**: base camera-control Wan (single-timestep) → +Diffusion Forcing (in-context memory, revisit
>   consistency) → optional extensions (knownness map; hypothesis revision — supervise knownness from offline
>   geometric co-visibility, depth for LABELS only so inference stays depth-free).

## 1. Thesis (the framing we are committing to)

Not "memory + RPE + diffusion." The paper is about a capability gap:

> **A generative video model should behave like a *sensor* under partial observation:
> it must maintain visual *evidence* (not just visual context), know which parts of a
> synthesized view are *observed* vs *hypothesized*, and revise hypotheses when the truth
> is later revealed.**

Formally, instead of ordinary NVS `p(I_q | I_1:T, P_1:T, P_q)` we model

    p(I_q, C_q, M_q | I_1:T, P_1:T, P_q)

- `I_q` — synthesized target view
- `C_q` — **knownness map**: per-pixel evidence support (observed vs guessed)
- `M_q` — persistent **visual evidence memory** state

Three requirements the system must satisfy (each maps to data we already built):
1. **Multiple visit** (A→B→A): returning to A reads back the *same* evidence → revisit consistency.
2. **Partial condition** (seen corner → unseen side): obey evidence where it exists, generate where it doesn't, and *know the difference*.
3. **Reveal-after-extrapolate**: a region guessed while unobserved must be *corrected* to observed evidence once actually seen.

## 2. Why this is not "module soup" (the honest version)

The current method (warp+inpaint VACE-14B) is a **stateless, geometry-forced inpainter**:
each target frame's control is a reprojection of nearby observed frames; there is no
persistent state. Consequences we can point to as the gap:
- On A→B→A it cannot *guarantee* the second A matches the first — it re-inpaints from
  whatever happens to be warpable at that moment.
- It has no representation of "what do I actually know," so it cannot expose calibrated
  uncertainty or revise a wrong guess.

The reframing adds **evidence state carried across the trajectory** + **exposed knownness**.
That is a capability, not a bag of parts.

### Two claims to keep honest (reviewers will know the priors)
- **Pose-aware / ray-pair / epipolar query in isolation is close to prior epipolar-attention
  NVS** (GNT, epipolar transformers) and camera-conditioned video (CameraCtrl / CamCo).
  Its novelty must be carried by being the **read op of a persistent, epistemically-tagged
  evidence memory that supports revisit + knownness** — not by "a new RoPE." Do not oversell the RPE.
- **Self-tracking evidence memory without 3D is the genuinely novel and genuinely risky part.**
  It is learned persistent slots written across an autoregressive rollout. The make-or-break
  question is *supervision / re-association on revisit* — must be concrete or it won't train.

## 3. Architecture: a persistent, pose-indexed, epistemically-tagged KV memory on frozen Wan-VACE-14B

Wan2.1-VACE-14B is a frozen pretrained video DiT. Long trajectories are generated
**autoregressively in chunks** (the `vace14b_longhorizon` runs already do rolling generation).
GEM is an **external fixed-size slot bank** with a write path and a read path; the base T2V is
frozen — we train only the write module, the read cross-attention adapter, and the knownness head
(same philosophy as how VACE itself was bolted on).

A memory slot is `m_i = (f_i, S_i, c_i, h_i)`:
- `f_i` latent appearance feature
- `S_i` support set — the (pose, ray/pixel) evidence that wrote it
- `c_i` confidence
- `h_i` ∈ {observed, hypothesis} flag

**Write** (after each generated/observed chunk): slot-attention / gated write reads the chunk's
VAE-latent tokens + their camera pose and updates the bank (add / merge / refresh; set `h_i`).

**Read** (into the next chunk's denoising): a cross-attention adapter injects retrieved slots at
the VACE injection layers `[0,5,10,15,20,25,30,35]`. Retrieval is **gated by the pose-aware
relation** between the query chunk's camera and each slot's support rays (epipolar / ray-pair
compatibility) — depth-free. This is the "pose-aware evidence query."

Reviewer-facing analogy: **we give a video diffusion model a persistent, pose-indexed,
epistemically-tagged KV cache (evidence memory) with an epipolar read.**

## 4. Supervision — two of the three signals are *free* from existing infra

- **Knownness `C_q` is free from the warp pipeline.** The warp coverage mask (holes =
  unobserved) is ground-truth knownness for the target view. Train the knownness head with a
  supervised loss against warp coverage. Reuses `build_vace_data.py` / `warp_lib.py`. No new data.
- **Hypothesis revision is free from the revisit / out-back data.** `revisit` (multi_visit) and
  `moving_back` / out-back sets + `loop_closure_*.json` are exactly reveal-after-extrapolate.
  When a slot's support goes none→real observation, flip `h_i` hypothesis→observed and overwrite
  `f_i`; loss rewards *correction* (post-reveal error should drop) and persistence of the corrected content.
- **Base generation / extrapolation** — standard diffusion loss on GT target frames (existing).

## 5. Ablation ladder = the paper's main table (each rung = one contribution + the benchmark it unlocks)

| Rung | Adds | Benchmark it unlocks |
|------|------|----------------------|
| V0 | warp+inpaint VACE (existing) — stateless baseline | extrapolation fidelity |
| V1 | + persistent evidence memory (write+read, full attn) | revisit / loop-closure consistency |
| V2 | + pose-aware epipolar query (gated, depth-free) | same metric ↑, enables image-pose-only |
| V3 | + knownness head | **knownness calibration** (new money metric) |
| V4 | + hypothesis revision | revision-gain on out-back / reveal |

Baselines already have envs: **PermaVid** (persistent-memory video — the direct competitor),
**VMem**, **SpMem**, plus geometry-NVS methods, Voyager, and the WorldScore harness.

## 6. Metrics (two already coded, one new)

- (a) Extrapolation fidelity in unseen region — masked PSNR/SSIM/LPIPS (`ref/.../code/eval_metrics.py`). ✔ exists
- (b) Revisit / loop-closure consistency (`loop_closure_*.json`). ✔ exists
- (c) **NEW: knownness calibration** — bin pixels by predicted knownness, plot vs actual error;
  report ECE / AUSE / correlation. This is the figure that sells the "sensor" claim.

## 7. First milestone — de-risk the riskiest thing first

Before knownness/revision, prove **V1→V2 beats V0 on loop-closure consistency on the *static*
revisit set** (cleanest, no dynamics confound; `data/revisit_static`). If a persistent slot memory
+ epipolar read measurably improves A→B→A consistency over stateless warp+inpaint, the thesis has
legs. If not, we learn early and cheaply. ~1–2 training runs; reuses existing data + metric.

## 8. Layout / reuse

```
evs/
  code/        NEW mechanism (memory write/read, epipolar query, knownness head, revision)
  configs/     training/eval configs
  data/        -> revisit_static, revisit_dynamic, longhorizon (symlinks into scene_extrapolation)
  models/      -> Wan2.1-VACE-14B (70G), Wan2.1-VACE-1.3B (fast smoke)   [symlinks]
  third_party/ -> VideoX-Fun (trainer)                                    [symlink]
  ref/         -> scene_extrapolation (warp_lib, build_vace_data, eval_metrics, memattn_proto)  [symlink]
  runs/ logs/  outputs
```

## 9. Open decisions (need user call)
- **Codename / folder name**: EVS vs GEM vs other (folder currently `evs`, trivially renamable).
- **Scope for this cycle**: full V0→V4, or ship V0→V3 and treat revision (V4) as stretch?
- **Start from `memattn_proto` code or clean-room the mechanism here?** (need to read the proto first.)
