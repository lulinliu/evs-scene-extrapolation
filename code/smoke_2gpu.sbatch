#!/bin/bash
#SBATCH --job-name=evs_smoke2
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/smoke2gpu_%j.out
# 2-GPU 14B Diffusion-Forcing SMOKE: cache 8 clips (1 GPU), then FSDP-train 12 steps + save.
# Verifies: FSDP wrap of the sensor-token 14B model, DF step, and a CONSOLIDATED (>20GB) checkpoint.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/revisit_static_smoke
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation
mkdir -p $EVS/logs $CACHE $EVS/runs/smoke2gpu
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== [1/2] cache 8 clips (1 GPU) ==="
CUDA_VISIBLE_DEVICES=0 $ENVPY $EVS/code/cache_clips.py --out $CACHE --limit 8

# 2-GPU config uses CPU param/optim offload so full-FT 14B fits on 2xH200 (the real 16-GPU run does NOT).
echo "=== [2/2] 2-GPU 14B DF train smoke (8 steps, save@4, CPU-offload) ==="
$ENVPY -m accelerate.commands.launch --config_file $EVS/code/evs_fsdp_2gpu.yaml \
  $EVS/code/train_df.py --data $CACHE --out $EVS/runs/smoke2gpu \
  --size 14B --steps 8 --save_every 4 --log_every 1
echo "=== SMOKE DONE (rc=$?) ==="
ls -la $EVS/runs/smoke2gpu/
