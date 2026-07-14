#!/bin/bash
#SBATCH --job-name=evs_cache
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=0-08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/cache_full_%j.out
# Cache the FULL revisit_static dataset (VAE latents + poses + ray + evidence), sharded across 8 GPUs.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/revisit_static
mkdir -p $EVS/logs $CACHE

for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i $ENVPY $EVS/code/cache_clips.py --out $CACHE --shard $i --nshards 8 \
    > $EVS/logs/cache_shard${i}.log 2>&1 &
done
wait
echo "=== CACHE DONE: $(ls $CACHE/*.pt | wc -l) clips ==="
