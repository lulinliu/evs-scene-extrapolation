#!/bin/bash
#SBATCH --job-name=evs_re10kc
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=0-08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/re10kcache_%j.out
# Cache RealEstate10K (static, smooth) sensor-token clips: ~300 shards (~3000 clips), 8-GPU sharded.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/re10k
export HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p $EVS/logs $CACHE
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i $ENVPY $EVS/code/cache_re10k.py --out $CACHE --n_shards 300 --shard $i --nshards 8 \
    > $EVS/logs/re10kcache_shard${i}.log 2>&1 &
done
wait
echo "=== RE10K CACHE DONE: $(ls $CACHE/*.pt 2>/dev/null | wc -l) clips ==="
rm -rf $CACHE/_shards 2>/dev/null || true
