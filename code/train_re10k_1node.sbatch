#!/bin/bash
#SBATCH --job-name=evs_re10k1
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/re10k1_%j.out
# 1-node / 8-GPU RE10K training to grab progress in the pre-maintenance gap (fits before 07-14 08:00).
# Same out dir + resume-from-latest, so the queued 16-GPU job continues it after maintenance.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/re10k
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $EVS/logs $EVS/runs/re10k16gpu
$ENVPY -m accelerate.commands.launch --config_file $EVS/code/evs_fsdp.yaml \
  --num_machines 1 --num_processes 8 \
  $EVS/code/train_df.py --data $CACHE --out $EVS/runs/re10k16gpu \
  --size 14B --steps 6000 --save_every 500 --log_every 10
