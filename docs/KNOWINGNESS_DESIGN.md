I've now read the actual model, trainer, sampler, eval, and cache code end to end. I have independent grounding. Here is the recommendation.

---

# EVS Knowingness / Memory Module — Technical Recommendation

Scope note on sources: I verified every line-number claim below against the code. Where the brief's external evidence is thin or contested (the AsyncPatch paper, the "VAE can't hold content" assertion), I flag it inline rather than lean on it. Two facts are load-bearing and both check out in the repo: **(a)** per-token noise is already fully wired — `t_mod` is `[B,L,6,dim]` (`evs_model.py:256`), `wan.head(x,t)` consumes per-token `t` (`:272`), and the *only* thing forcing per-frame granularity is the broadcast at `:251-253`; **(b)** `revisit_static` clips are a single 21-latent-frame window in which the return frames and the context they revisit are simultaneously in the attention window (`cache_clips.py:85`, `infer_df.py:56`). Fact (b) reshapes the entire problem and most proposals missed it.

---

## 1. Reframing the question

**"2D noise map or some other mechanism?" — the map is the right *actuator* and the wrong *state*, and it is only half the mechanism you need.**

Three distinctions the question collapses, that must be kept apart:

**(i) Interface vs. state.** The per-token noise level is the correct actuator for a confidence signal, and it costs nothing (the arch is already per-token). But a *2D per-clip map* is the wrong thing to store. Knowingness has to persist across windows or it is not memory — it is just a re-derived per-clip prior, which is what `evi` already is. The right object is a **persistent, 3D, geometry-indexed field**; the 2D per-token map is its *rendering into the current camera*, exactly as a depth buffer is the 2D rendering of 3D geometry. Same interface you have now (`token_evidence` slots straight in), different state behind it.

**(ii) "How much" vs. "what."** A scalar field — 2D or 3D — modulating the noise level answers *how much should I generate here*. It cannot answer *what is here*. This is the deepest error in the framing, and it is why every proposal that stops at "κ → noise level" gets attacked on the same point: under a fresh seed, κ=0.9 will confidently generate a **different** known-looking shelf. Content consistency (the thing that makes 3DGS deterministic) is an **orthogonal second channel**. Fusing "how much" and "what" into one noise map is the actual mistake behind the user's unease.

**(iii) Correlation vs. equality.** There are exactly two ways to buy determinism from a stochastic denoiser: make the randomness a function of world coordinates (geometry-keyed noise → kills *semantic* divergence: same object, roughly same layout), or store and re-inject the content itself (→ kills *appearance* divergence: same texture). The noise level does neither directly.

So the answer is: **keep the noise level as the actuator; replace the 2D map with a rendered 3D confidence field; and add a separate content-binding channel — but be honest that the cheap content channel (geometry-keyed noise) buys correlation, not equality.** Equality requires a GEN3C-shaped re-render, which is a real cost and a much less novel claim. The design below is built around that decomposition.

---

## 2. The recommended design

One coherent architecture, three layers by cost and certainty. Layers 0–2 are the recommendation; layer 3 is gated behind an experiment (§6, §7) and I argue against building it in v1.

Concrete shapes (revisit_static / RE10K): `W,H=832,480` → latent `h,w=60,104` → token grid `th,tw=30,52`, `P=1560`, `Fl=21`, **`L=32760`**, `dim=5120`, 40 blocks.

### Layer 0 — fix the substrate (days, correct regardless)

`evidence_weight` (`evs_model.py:115-148`) has three defects that must be fixed before it can drive anything:

1. **Context/target leak.** The loop `for g in range(Fl)` (`:141`) and `/Fl` (`:147`) count *all* frames including still-noisy future targets; the docstring (`:7-8`) says context frames. At inference a token gets high evidence because a future noisy frame's *pose* frusta-covers it. Add `n_ctx_lat`, loop `for g in range(n_ctx_lat)`, normalize by `n_ctx_lat`. This is a real bug, not a design change — the signal must mean "supported by frames whose clean latents are actually in context."

2. **Discarded reliability signal.** `vis` is `[Fl,P,D]` and `:147` collapses it with `.max(-1)`, throwing away the depth profile. The *peakedness* of that profile is the "actually triangulated vs. merely frustum-covered" bit. Retain it.

3. **No occlusion test.** `:146` is frustum-membership only; a point behind a wall counts as seen. Fixed structurally in Layer 1 by first-hit ray-marching.

Emit a **4-channel** κ, not a scalar (multiple proposals converged on this and it is right):

```
κ_i = [ n̄_i ,  a_i ,  s_i ,  hit_i ]  ∈ R^4        # per token, [L,4]
  n̄_i = tanh(n_i / n0),   n0≈6           observation count      (the "seen 20×" axis)
  a_i = 1 − λ_max(S̄_i)/tr(S̄_i)          angular diversity       (parallax, not repeat views)
  s_i = 1 − H(p_i)/log D                 depth peakedness        (triangulated vs frustum-covered)
  hit_i                                   occupancy hit/miss      (unknown vs known-empty)
```

`a_i` is the channel the current metric silently passes: a box seen 30× head-on and never from the side has high `n̄` and low `a`. `s_i` is free from defect #2 above and neutralizes the small-baseline degeneracy where `R=‖std(cam)‖` clamps to `1e-3` (`:136`) and all 8 log-depths collapse.

### Layer 1 — persistent geometry-indexed field → per-token noise schedule (the novel spine)

**State.** A sparse voxel hash `M` in world coordinates, **fixed metric voxel size** `v` established once from the first window's scale and held constant across windows. (This is not `R/128` per window — a per-window `R` makes the same 3D point hash to different cells on the outbound vs. return leg. That drift bug sinks persistence; I'm calling it out because two proposals shipped it.) Per occupied cell `j`:

```
n_j   scalar            soft observation count
S_j   3×3 sym (6 f)     Σ w·d dᵀ   viewing-direction second moment  → angular diversity
τ_j   scalar            last-write step (recency; optional)
```

~7 floats/cell, no content in v1. A 40 m scene at ~5 cm cells, 3% occupancy ≈ 1.5 M cells ≈ **~45 MB**. It is not an `nn.Module`, has no parameters, is not in the FSDP graph.

**Update** (additive, order-independent, no learned gate, no decay). After a frame's tokens reach low noise (`t < t_commit≈0.1`) — context frames enter immediately — for each token with world anchor `X` (from its own ray + committed depth):

```
j = hash(⌊X / v⌋)
w = conf · |cos θ| · 1[depth valid]          # geometric only, NOT a function of κ
n_j += w ;   S_j += w · d dᵀ ;   τ_j = step
```

Write weight is deliberately **not** gated on κ — gating on confidence creates a rich-get-richer loop where only already-known content is ever committed. Content becomes known by being generated. No forgetting: you are choosing FramePack's "freeze errors" side of the forgetting/drifting tradeoff on purpose, because forgetting is what breaks revisit.

**Read** (occupancy-aware, fixes the occlusion bug for free). For token `i`, ray `(o_i,d_i)`, march `D=16` log-spaced depths, gather `n` per depth, form `p_i(d) ∝ softmax(α·n)`, take **first** cell with `n>τ` (= occlusion handling), emit `κ_i∈R^4` (Layer 0) and the argmax-depth anchor `z*_i∈R^3` (for noise seeding). Cost: `32760×16` hash lookups/step, <5 ms fused.

**κ → noise schedule.** In rectified flow `t` *is* the noise level (`x_t=(1−t)x0+t·ε`, verified `train_df.py:117`). Map with one tiny learned head and the AsyncPatch single-progress abstraction:

```
K_i    = σ(w·κ_i + b)                w∈R^4, b∈R      # 5 learned params total, init so K≈sharpened e
T_i    = 1 − λ·K_i                   λ≈0.9           # per-token noise CEILING
τ_i(u) = min(u, T_i)                 u: 1→0          # per-token monotone schedule
```

Context pinning is the special case `K=1,λ=1 ⇒ T=0` — the design **strictly generalizes** the current `tf[:n_ctx]=0` (`infer_df.py:60`), it does not replace it. Setting `λ=0` recovers today's synchronous sampler exactly, which is your escape hatch and warm-start guarantee.

**Training sampler — this is the one place you will silently break the model.** Do **not** draw per-token `t` i.i.d.; concentration of measure means the near-homogeneous and sharp-partition states inference visits become measure-zero. Draw a global mean, then spread it *along κ*, and keep the current frame-partition mode alive:

```python
# replaces train_df.py:113-119
t̄  = rand();  δ = min(t̄, 1−t̄, 0.5);  ρ = rand()
t_i = clip(t̄ + δ·ρ·(1 − 2·K_i) + 0.02·ε_i, 0, 1)          # κ-coupled spread
if rand() < 0.25:  t_i = frame_partition_mode()            # today's tf; keeps ckpt in-distribution
t_lat = upsample_2x(t_i.view(Fl,th,tw))                     # token grid → latent grid (×2 each axis)
x_t = (1 − t_lat)*x0 + t_lat*noise;  timestep = (t_i*1000).view(1,L)
loss_mask = (t_lat > 0.02)
```

`t̄` (mean corruption) and `ρ` (κ-coupling strength) are independent knobs — that decoupling is the whole point and your primary ablation axis. **Caveat on the evidence:** the "sample mean-then-spread" principle is sound and load-bearing, but I would *not* quote AsyncPatch's "~46% FID" number in the paper. That paper (arXiv 2606.07079) is real — four independent endpoint confirmations — but ~6 weeks old with thin external corroboration, and the number comes from a from-scratch image **UNet+FiLM on a 2D timestep map**, which the authors themselves say gives no transformer recipe. Use the mechanism; don't borrow the magnitude as if it predicts a 14B DiT.

Watch the resolution mismatch: κ and `t` live on the **token** grid `(30,52)`; noising happens on the **latent** grid `(60,104)`. The `repeat_interleave ×2` on both axes is needed to build `x_t` *and* to broadcast per-token `dt` in the sampler — get the axis order wrong and κ silently mis-registers against content.

### Layer 2 — geometry-keyed noise (training-free determinism)

Seed a revisited token's initial noise from its 3D anchor, not its frame index:

```
ε_i = randn(generator = seed(clip_seed ⊕ hash(⌊z*_i / v⌋)))     # per token → its 2×2 latent block
```

Same 3D point on the return leg → same ε → correlated ODE trajectory. This is the ∫-noise / ConsistDreamer trick, ~15 lines in `df_sample`, no training. Novel tokens (no field hit) fall back to per-clip random noise — correct, because unknown content *should* be free. Use variance-preserving trilinear blending across the 8 neighbor cells to avoid voxel-boundary flicker, or accept flicker on a small fraction.

### Layer 3 — content re-injection (GATED; I argue: not v1)

If §7's VAE experiment passes, add content the **GEN3C way**: maintain a point cloud, render it to RGB under the target camera, re-encode, and condition through the existing `control_adapter` path — a fresh re-encode per view, *not* an averaged VAE-latent cache. Do **not** store running-mean VAE latents in cells (the explicit-cache / hybrid / determinism-tier-2 approach): the Wan latent is 16-channel with **temporal stride 4** (`_latent_frame_src:80-84`), so one latent "frame" mixes 4 real frames, and a conv decoder's latents are not Euclidean-averageable or spatially resamplable. That is precisely what VMem published an argument *against*, and it is the single most likely thing to fail its own decodability gate. If you need pixel-exact revisit, this is the tier — but it is GEN3C-in-latent-space, it competes head-on with GEN3C, and it carries all the risk and none of the novelty.

---

## 3. Why this over the alternatives

**Runner-up: `explicit-cache` (committed VAE-latent voxel cache).** Killed by the substrate. Storing and re-injecting a running-mean VAE latent per voxel assumes latent space is Euclidean-averageable and viewpoint-stable; the correctness and novelty critiques both land the same blow, and the temporal-stride-4 packing makes "the latent at this 3D point" ill-defined. Its own go/no-go (`vae_decode(Ẑ)` PSNR) tests decodability — a stronger property than the additive conditioning actually needs — so it is likely to fail for partly the wrong reason. And it re-introduces the explicit 3D cache that the README's differentiator-vs-GEN3C is built on *not* having. The one genuinely sharp idea (4-channel knownness incl. `K[:,2]=⟨d_q, s̄⟩` direction) I've kept.

**Runner-up: `semantic-field` (VGGT + DINOv3 + object identity).** Best *diagnosis* in the set ("identity is object-level, appearance is ray-level"), but it stakes the thesis on 3D-connected-component object identity being stable in the exact regime it was designed for — dense near-identical shelf products — where the feasibility, correctness, and novelty critiques *all three* predict it fails (components split/merge under noisy depth, slot indices flip, and a low noise ceiling then renders the *wrong* product with confidence, strictly worse than the current system). Its own kill experiment (OIA<0.80 on shelf scenes) is the one most likely to fire. Scope is also 6–9 months, not 3. I've kept its object-vs-ray framing and folded object structure into Layer 1 for free (§5).

**Runner-up: `learned-uncertainty` (self-estimated denoising error → noise).** The most sophisticated conception, and the epistemic/aleatoric split is a real insight. But it builds an estimator on top of an unvalidated actuator, and the closed loop (head sets noise → determines residual → confirms head) has a documented collapse fixed point ("everything known, everything low-noise") that its own §10 names as the top risk. Plus concrete unit incoherence (`σ(log-variance)` fed as a probability). Correct call, per its own §11: **do not build the learned head in v1.** Geometric κ is a pure function of poses with no collapse risk; the learned head is a month-4+ refinement *if* geometric κ proves insufficient. I've taken the inter-seed-variance signal as a *diagnostic*, not a control input.

**Runner-up: `determinism` (two-tier: fixed noise field + committed latent cache).** The sharpest *analysis* of the whole set — the "fixed noise kills semantic divergence, committed cache kills appearance divergence, knownness picks which governs" decomposition is the backbone of my §1, and E0/E1 are its experiments. What killed it as a whole: tier 2 is the same fragile latent cache as `explicit-cache`, and its E0 as written tests a globally-coherent warped latent, not the cell-assembled mosaic the design actually uses (the correctness critique caught this). I kept the decomposition and the experiments, dropped tier 2 into the gated Layer 3.

**Runner-up: `hybrid` (LoRA, 3-month, PCA-16 content code).** Closest to a shippable plan and the right instinct on scope/metrics-first. Two things demoted it to "source of parts": (a) "PCA-16 of the VAE latent" is a no-op — the Wan latent is *already* 16-D (`WanVideoVAE(z_dim=16)`, `infer_df.py:24`); (b) its content pathway has the actuator/content contradiction — you cannot both seed `x_t` from hash-noise (Layer 2) and from warped content (low-`T` init) at once, and its kill experiment (full-latent SDEdit warp) tests a *stronger* mechanism than the 16-D additive channel it ships. I kept its metrics-first sequencing and the ceiling/schedule formulation.

The through-line: every proposal's novel core is **knownness → per-token noise**, and every proposal's risk concentrates in the **content cache**. So the recommendation keeps the shared novel core, makes the determinism decomposition explicit, and gates the content cache behind the one experiment that decides it.

---

## 4. The consistency problem, honestly

**Does this give 3DGS-level revisit consistency? At Layers 0–2: no — it gives correlation-level, not equality-level.** I want to be blunt about this because it determines the paper's claim.

- **What Layers 0–2 deliver:** within-window, clean-context attention already retrieves revisited content (this is why the current `ft` model shows *some* revisit behavior at all). Layer 2 (geometry-keyed noise) removes the *catastrophic* failure — two seeds producing a *different object/layout* — because both views start from the same world-indexed noise. Layer 1 (κ→schedule) buys compute allocation and resolution ordering. Together that is "comes back to a plausibly-same, semantically-stable scene." It is **not** "query the same pose twice, get the same pixels."

- **Why not equality.** The rectified-flow map `Φ: ε ↦ x0` does not commute with the 3D warp `W`. Even with `ε` warped correctly (Layer 2), `Φ(Wε) ≠ WΦ(ε)` because the Wan VAE is not equivariant to perspective warp, RoPE/patch grid is camera-aligned (`:258-262`), and the conditioning (camera latents, attention neighbors) differs. Geometry-keyed noise gives you the left side; the network does not preserve it to the right. Equality needs the content channel (Layer 3).

- **Where it fails, concretely:** (1) **Cross-window is untested and unbuilt.** The current sampler is single-window synchronous (`infer_df.py:42-66`); the "aisle walk-back, seen 20×" scenario is a *long rollout* where the original observation has left the attention window. That regime — the one that motivates the whole module — requires the autoregressive `df_sample` rewrite *and* hits the Self-Forcing exposure-bias gap (train single-window, deploy cross-window). This is most of the real work and it is where the module earns its existence. (2) **Occlusion-induced false knownness** — first-hit marching helps, but a thin occluder with low `n` still lets the ray march through; a high-κ occluded token denoised early under low noise commits wrong content permanently. This is risk #1 and Layer 2 does not fix it. (3) **Depth error > v** at write time scatters content across cells → revisit reads a neighbor → silent loss. (4) **Low parallax** (pure rotation): `R→1e-3`, depths collapse, `a→0`, κ→0 — correct fallback (free generation), but no benefit. (5) **Non-static scenes** — the field has no time axis; restocking/people break it by construction.

- **The redundancy trap.** Because within-window attention already does most of the retrieval, the κ→schedule contribution can be *second-order* over `λ=0`. If your eval only measures within-window revisit (which is all `revisit_static` + `make_revisit_viz.py` currently do), you may see a null and conclude the module is worthless when its value is entirely cross-window. **You must report revisit-frame metrics separately from extrapolation metrics** (`make_eval_metrics.py` averages everything and will hide the contribution) and you must build the cross-window test (§6).

Defensible claim, given SEVA (loop closure without 3D distillation, via anchored sampling) and CAT3D (determinism relocated into a 3DGS fit): **"EVS achieves in-context revisit consistency without an explicit 3D cache (GEN3C) or a 3D-distillation stage (CAT3D)."** That is directly testable, benchmark against GEN3C (public weights). Do not claim "replaces 3DGS on Mip-NeRF360" unless you build Layer 3 and report the every-8th-frame splits + LPIPS.

---

## 5. Semantics: what is actually worth doing

**The user's instinct is right and the honest answer is "not yet, and not via a semantic pipeline."**

What object-awareness genuinely buys that geometry cannot: distinguishing "this shelf product is 70% observed" from "70% of an *object* is observed, the last 30% must be consistent with it." The correct operationalization is **min-pool (or low-percentile) κ over object members**, not mean — a product seen well from one side and never the other has high mean and near-zero min, and min is the case the per-ray metric passes silently.

But here is the cost/benefit that settles it:

- **You do not need SAM 3 / DINO / Gaussian-Grouping to get object structure.** Once Layer 1's field exists, objects are **connected components of the occupied voxel graph** (radius-ball, computed from geometry you already have). Min-pool κ over components is a ~50-line change on a tensor you already materialize. Zero new dependencies, zero cross-view association problem (the 3D cell *is* the association).
- **The full semantic pipeline is net-negative in the motivating regime.** SAM3 + 3D-connected-components lifting is 2–3 weeks; in a shelf of near-identical bottles, the components split/merge under noisy feed-forward depth and instance IDs flip on revisit — and a *flipped identity under a low noise ceiling* renders the wrong product confidently. The one thing semantics buy that geometry can't (separating adjacent identical instances) is exactly where the lifting is most fragile. It's a wash at best, a regression at worst.
- **Semantics belong on the noise field's *inputs* never, and on *labels* maybe.** If you later build a learned knownness head, object-pooling the *residual labels* (semantics as a variance-reducer on supervision, not as a conditioning feature) is the one cheap, safe entry. Not v1.

**Recommendation: get object structure for free from the field's connected components in month 4+; do not build a semantic segmentation pipeline. Revisit only if a product requirement demands open-vocabulary *query*, which knownness does not.**

---

## 6. Build sequence

**Run the three zero-training experiments first (§7 is E1). Nothing downstream is worth building until they pass.** All three run on the existing `ft` checkpoint.

**Weeks 0–1 — Metrics + kill experiments (no training).**
- **Eval harness first** (prerequisite for measuring anything, correct regardless): in `make_revisit_viz.py:37-44`, the revisit `dist` is already computed and thrown away — return *all* pairs above a co-visibility threshold, gate on **viewing-direction angle** as well as center distance (a 180°-flipped camera at the same point currently scores as a perfect revisit), and have `make_eval_metrics.py` emit `psnr_revisit`/`lpips_revisit` **separately** from target metrics. Add LPIPS (PSNR alone punishes a generative model for plausible-but-shifted texture) and MIND's GT-free **GSC** (forward-pass vs reverse-pass frame at the same pose — scales to trajectories with no GT). Fix the bare `except: continue` (`make_eval_metrics.py:33`) and the `nlat=5` default (`:37`).
- **E0 (VAE ceiling, ~½ day incl. adding MoGe):** on co-visible pairs, PSNR(`decode(encode(warp(A→B)))`, `decode(encode(B))`) vs pixel-space PSNR(`warp(A→B)`, B). If latent ceiling is >2 dB below pixel ceiling, **Layer 3 in latent space is dead** — the content channel must be GEN3C pixel-space or you accept correlation-level. *Gate for Layer 3 only.*
- **E1 (§7):** the actuator intervention test. *Gate for the whole thesis.*
- **E2 (fixed-noise binding, ~1 day):** generate the return leg twice, independent vs 3D-warped noise; measure **DINOv2 patch-cosine** at revisit (semantic divergence — the load-bearing metric) + LPIPS. If warped noise doesn't move the cosine, **Layer 2 is dead**.

**Weeks 2–4 — Layer 0 + Layer 1 single-window (train).** Fix `evidence_weight`, build 4-channel κ, add the `[B,L]` timestep branch (`evs_model.py:251-253`), κ-coupled sampler (`train_df.py:113-119`), per-token loss mask. Regenerate the cache (`cache_clips.py` — new κ fields invalidate `evi`). Train 300–500 steps LoRA; A/B `λ=0` vs `λ>0` on revisit-PSNR *reported separately*. **Falsifier:** if κ-coupled doesn't beat frame-partition on within-window revisit *and* E1 said the actuator works, you have a training/OOD problem (sharp intra-frame AdaLN discontinuities — see §7), not a signal problem.

**Weeks 4–8 — Layer 1 persistent field + Layer 2 + autoregressive rollout.** This is the load-bearing build: `evs_memory.py` (fixed-`v` hash, additive update, occupancy read), geometry-keyed noise, and the chunked autoregressive `df_sample` rewrite (write committed frames back to `M`, slide the window). **Falsifier:** the cross-window test from E1b — does κ→schedule + geometry-keyed noise beat pure extrapolation when the revisited content is *outside* the window? If not, the module's value is compute-allocation, not memory — pivot the framing.

**Weeks 8–12 — Close the exposure-bias gap + benchmark.** A Self-Forcing-style phase where κ comes from the model rolling out against its own memory (train-cache = GT, deploy-cache = generated is otherwise a hard distribution gap). Benchmark vs GEN3C and ENkG. One long-corridor demo.

**Cut from v1:** SAM3/Gaussian-Grouping, slot attention, learned knownness head, calibration losses, Layer 3 latent cache, full-FT before week 8, any "replaces 3DGS on Mip-NeRF360" claim.

---

## 7. The riskiest assumption

**That per-token noise modulation buys *consistency* rather than merely *compute allocation* — which requires that starting a revisited token at low `t` from remembered content actually reproduces that content, instead of the model overwriting it or the effect being subsumed by clean-context attention.**

This is the crux because of an asymmetry the proposals underplay: in rectified flow, starting a token at low `t` is only meaningful if you have a clean-ish `x0` estimate to put there (`x_t=(1−t)x0+t·ε` with `t≈0.05` is 95% *signal*). For a *known* token you either (a) have its content in the in-window context and attention already handles it, or (b) it's cross-window and you have no content unless Layer 3 exists. So κ→noise may only be able to *hold unknown tokens high* (a quality/allocation effect), not *anchor known tokens low* (a consistency effect). If that's the case, the novel core is a compute-allocation contribution wearing a memory-module costume.

**Test in under a week, on the existing checkpoint, no training — the intervention test (not a correlation).** Correlating κ with denoising error on the current model is confounded: the model already conditions on κ's inputs (`ray_add`, `evi_k`), so a strong ρ(κ,error) is consistent with the actuator being inert. Instead:

1. **In-window arm:** modify `df_sample` to take a per-token schedule. On `revisit_static`, seed revisited target tokens (identified by GT co-visibility with context) with the context content **warped through MoGe depth** at `t=T_i=0.15`, hold `t*` per-token, integrate. Compare revisit LPIPS/PSNR vs `λ=0` (current synchronous), sweeping the coupling. Report target LPIPS too, to catch "went blurry."
2. **Cross-window arm (the decisive one):** manually split a clip into two non-overlapping windows. Generate window 1. For window 2, remove window-1 frames from context (simulate eviction) and provide *only* (a) nothing, (b) geometry-keyed noise from window-1 anchors, (c) an oracle κ schedule + warped content at low `t`. Measure revisit at the poses that re-enter window-1 content.

Decision: if (c) beats (b) beats (a) on cross-window revisit → the actuator carries consistency, build Layer 1. If (c) ≈ (b) → the consistency comes from geometry-keyed noise alone (Layer 2, not novel) and κ→noise is compute-allocation — pivot the paper to that honestly. If warped content at low `t` reverts to the model's own prior → low-`t` init doesn't bind, and you need Layer 3 (content re-injection) for any equality-level claim. Any of these outcomes is worth knowing in week 1 rather than month 3.

Secondary risk worth naming: **base Wan has never seen sharp intra-frame timestep discontinuities.** Current DF is per-*frame* homogeneous; the new thing is a within-frame known/unknown boundary in the pretrained AdaLN `time_projection` (not zero-init — the zero-init trick does *not* protect you here). Expect seam artifacts at κ edges. Mitigations (λ-warmup, 3×3 box-filter on κ, permanent homogeneous branch) are unvalidated guesses; the E1 in-window arm will surface it early.

---

## 8. Open questions for discussion

1. **Correlation-level or equality-level — what is the actual product bar?** This is the single decision that sets scope. Correlation-level (Layers 0–2) is novel, cheap, and honest but the claim is "semantically-stable revisit," not "pixel-exact." Equality-level needs Layer 3, competes with GEN3C, and is mostly engineering. My lean is correlation-level for the first paper with Layer 3 as a clearly-scoped follow-up — but this depends on whether "3DGS replacement" is a real requirement or an aspiration, and that's your call.

2. **Is the target regime long-horizon rollout, or is stronger single-window revisit already a win?** If long-horizon, the autoregressive rollout + Self-Forcing-style training is *mandatory and is most of the work*, and the module only demonstrates value there. If a stronger single-window revisit is a valid contribution, scope collapses by half. The `revisit_static` data is single-window today; do you have (or can you build) genuine out-and-back clips where the revisit is beyond one 21-frame window?

3. **How much depth-free purity are you willing to trade?** The persistent field's write path — and any content cache — needs feed-forward depth (MoGe/VGGT) on generated frames. "Depth as memory index, never as pixel source" is a defensible reframing of the depth-free thesis, but it *is* an erosion. Is that acceptable to the project's identity, or is depth-free a hard constraint that rules out the persistent field and leaves only per-clip κ?

4. **Fixed geometric κ forever, or eventually a learned epistemic head?** Geometric κ is a pure pose-function with no collapse risk but is occlusion-blind and optimistic. The learned self-uncertainty head is strictly more informative but has a real closed-loop calibration-collapse failure mode. Is the calibrated learned head a research goal you want, or is geometric κ the permanent design and the head a distraction?

5. **What's the honest static-scene scope statement?** The whole design assumes a static world (no time axis in the field). Retail shelves are *mostly* static but not fully. Is "static-scene revisit consistency" an acceptable paper scope, and where exactly do you draw the line for the demo — because a single moving object is a permanent inconsistency generator and reviewers will look for it.

One meta-point to close: the strongest thing across all six proposals is not any mechanism, it's the **discipline of a zero-training kill experiment before the build**. I've kept that as the spine. If E1 comes back negative, the right move is not a better κ — it's to publish "geometry-keyed noise + a proper revisit benchmark" and reframe κ→noise as compute allocation. Knowing that in week 1 is worth more than any amount of architecture.