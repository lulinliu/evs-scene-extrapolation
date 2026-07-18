# Local environment setup (this box)

Reproduces the working env. The repo ships no `requirements.txt`, and it path-injects an
external tree at `$SE/code/permavid_src/prismworld` that is not vendored.

## 0. Hardware present

8x NVIDIA RTX PRO 6000 Blackwell (97 GB each), driver 580.173.02, CUDA 13.0 runtime.
Base image already provides `torch 2.6.0a0+ecf3bae40a.nv25.01` (built against CUDA 12.8).

## 1. CRITICAL: numpy must stay at 1.26.4

The NGC torch/cv2/numba/thinc stack is built against numpy 1.x. A bare
`pip install <anything>` will pull numpy 2.x and break `cv2` with
`ImportError: numpy.core.multiarray failed to import`. Always pin:

```bash
pip3 install <pkgs> "numpy==1.26.4"
```

## 2. Python deps

Already in the base image: torch, cv2, numpy, PIL, scipy, tqdm, einops, safetensors.

Installed on top:

```bash
pip3 install --no-cache-dir \
  diffusers transformers accelerate huggingface_hub \
  imageio imageio-ffmpeg scikit-image ftfy omegaconf matplotlib decord noise \
  "numpy==1.26.4"
```

`ffmpeg`/`ffprobe` are not in apt on this image; they come from `imageio-ffmpeg` and are
symlinked into `PATH`:

```bash
FF=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
ln -sf "$FF" /usr/local/bin/ffmpeg && ln -sf "$FF" /usr/local/bin/ffprobe
```

## 3. diffsynth (DiffSynth-Studio)

```bash
git clone --depth 1 https://github.com/modelscope/DiffSynth-Studio.git /DATA/lulin/DiffSynth-Studio
pip3 install --no-deps -e /DATA/lulin/DiffSynth-Studio
pip3 install --no-cache-dir modelscope "numpy==1.26.4"   # diffsynth.core.loader needs it
```

Pinned at upstream `fb337fb` (v2.0.17). Supplies `diffsynth.models.wan_video_dit`,
`wan_video_vae`, and `wan_video_camera_controller` (`ray_condition`, `Camera`,
`get_relative_pose`) — all three exist at that commit.

## 4. PermaVid (provides `utils.camera_convert`)

The code does `sys.path.insert(0, $SE/code/permavid_src/prismworld)`, so PermaVid's repo
root goes exactly there:

```bash
git clone --depth 1 https://github.com/YS-IMTech/PermaVid.git \
  /DATA/lulin/evs-scene-extrapolation/code/permavid_src/prismworld
```

**Gotcha:** PermaVid vendors a *stripped* `diffsynth/` (no `models/` subpackage at all).
Because prismworld is inserted at `sys.path[0]`, it shadows the real DiffSynth-Studio and
import fails with `No module named 'diffsynth.models.model_manager'`. It was moved aside:

```bash
mv code/permavid_src/prismworld/diffsynth \
   code/permavid_src/prismworld/_diffsynth_permavid_stripped_unused
```

Nothing in this repo imports from PermaVid's diffsynth — only `utils.camera_convert` — so
this is safe and reversible.

## 5. `permavid_pose_io` — RECONSTRUCTED, not original

`code/cache_re10k.py:102` and `code/cache_smooth.py:104` import `permavid_pose_io`, which
lives in the authors' private tree and is **not** in the public PermaVid release. Only two
functions are used: `w2c_to_pose_row` and `c2ws_to_poses_npy`.

`code/permavid_pose_io.py` is a reimplementation derived from PermaVid's own
`utils.camera_convert.quaternion_to_w2c`, which is their exact inverse and pins the
convention: row = `[tx,ty,tz,qx,qy,qz,qw]`, quaternion **scalar-last (xyzw)**, and the row
encodes **world-to-camera** (built as `[R(q)|t]`, no inversion).

Verified numerically — `quaternion_to_w2c(w2c_to_pose_row(M)) == M` for 64 random SE(3)
matrices, max error 2.3e-07 (float32 precision).

Treat it as a best-effort reconstruction: it is only exercised when caching RE10K/DL3DV
data, and neither dataset is on this box yet.

## 6. Running

`$SE` must point at the repo (it defaults to a dead cluster path):

```bash
export SE=/DATA/lulin/evs-scene-extrapolation
cd $SE/code
python3 smoke_model.py       # -> SMOKE: PASS
python3 smoke_trainstep.py   # -> TRAINSTEP SMOKE: PASS
```

Both pass on CPU with random init (1478.1M trainable params, full FT).

## 7. Not done / still needed for real training

- **Wan2.1-VACE-14B checkpoints** — not downloaded. Budget ~65-80 GB; only ~398 GB free on `/`.
- **RealEstate10K cached clips** — the current training config expects 5,784 clips.
- The `.sbatch` files are SLURM-specific (`--account=prj-02-phai-lab`, `bond0` NCCL
  interface, a hardcoded venv at `/scratch/.../envs/cosmos-transfer2p5/bin/python`). On this
  single node, launch `accelerate` directly with `code/evs_fsdp.yaml` instead.
- Two scripts fail at import only because they read args at module scope, which is expected:
  `make_eval_metrics.py` (`sys.argv[1]`) and `upload_hf.py` (`os.environ["HF_TOKEN"]`).
