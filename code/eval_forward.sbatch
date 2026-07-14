#!/bin/bash
#SBATCH --job-name=evs_evalfwd
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=0-03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/evalfwd_%j.out
# Forward-split novel-trajectory eval on HELD-OUT RE10K clips (shards 400+, not in training 0-299):
# cache forward clips -> infer base [+ finetuned if a checkpoint exists] -> PSNR/SSIM on target -> viz.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
EVALC=$EVS/data_cache/re10k_eval_fwd
OUT=$EVS/runs/re10k_eval_fwd
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $EVS/logs $EVALC $OUT

echo "=== 1. cache held-out forward eval clips ==="
CUDA_VISIBLE_DEVICES=0 $ENVPY $EVS/code/cache_re10k.py --out $EVALC --mode forward \
  --shard_start 400 --n_shards 4 --shard 0 --nshards 1

CKPT=$(ls -t $EVS/runs/re10k16gpu/step*.pt 2>/dev/null | head -1)
echo "=== 2. infer base (gpu0) + finetuned (gpu1, ckpt=$CKPT) ==="
CUDA_VISIBLE_DEVICES=0 $ENVPY $EVS/code/infer_df.py --data $EVALC --out $OUT --tag base --n 12 \
  --save_gt 1 --steps 40 > $EVS/logs/evalfwd_base.log 2>&1 &
if [ -n "$CKPT" ]; then
  CUDA_VISIBLE_DEVICES=1 $ENVPY $EVS/code/infer_df.py --data $EVALC --out $OUT --tag ft --ckpt "$CKPT" \
    --n 12 --steps 40 > $EVS/logs/evalfwd_ft.log 2>&1 &
fi
wait

echo "=== 3. metrics + viz ==="
$ENVPY $EVS/code/make_eval_metrics.py $OUT
$ENVPY $EVS/code/make_viz.py --out $OUT --ckpt_tag "$(basename ${CKPT:-none})"
echo "=== EVAL DONE ==="; cat $OUT/metrics.json 2>/dev/null