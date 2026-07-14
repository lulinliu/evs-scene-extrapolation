#!/bin/bash
#SBATCH --job-name=evs_infer
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/infer_%j.out
# Infer 10 clips with base (pre-FT) and finetuned, in parallel on 2 GPUs, then compose comparison videos.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/revisit_static
OUT=$EVS/runs/infer_viz
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $EVS/logs $OUT
CKPT=$(ls -t $EVS/runs/full16gpu/step*.pt 2>/dev/null | head -1)
echo "finetuned ckpt = $CKPT"

echo "=== infer base (gpu0) + finetuned (gpu1) ==="
CUDA_VISIBLE_DEVICES=0 $ENVPY $EVS/code/infer_df.py --data $CACHE --out $OUT --tag base --n 10 \
  --save_gt 1 --steps 40 > $EVS/logs/infer_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $ENVPY $EVS/code/infer_df.py --data $CACHE --out $OUT --tag ft --ckpt "$CKPT" --n 10 \
  --steps 40 > $EVS/logs/infer_ft.log 2>&1 &
wait
echo "--- base log tail ---"; tail -4 $EVS/logs/infer_base.log
echo "--- ft log tail ---"; tail -4 $EVS/logs/infer_ft.log

echo "=== compose comparison videos ==="
$ENVPY $EVS/code/make_viz.py --out $OUT --ckpt_tag "$(basename "$CKPT")"
echo "=== INFER+VIZ DONE ==="
ls -la $OUT/compare/ 2>&1 | head