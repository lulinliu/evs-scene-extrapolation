#!/bin/bash
#SBATCH --job-name=evs_full16
#SBATCH --partition=def
#SBATCH --account=prj-02-phai-lab
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/evs/logs/full16_%j.out
# FULL EVS DF training: 16 GPU (2 nodes x 8) FSDP, full DiT FT + camera + ray/evidence sensor tokens.
set -uo pipefail
export SE=/scratch/project/prj-02-phai-lab/lulin/scene_extrapolation
EVS=/scratch/project/prj-02-phai-lab/lulin/evs
ENVPY=/scratch/project/prj-02-phai-lab/lulin/envs/cosmos-transfer2p5/bin/python
CACHE=$EVS/data_cache/revisit_static
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# multi-node fabric: nodes have InfiniBand (mlx5_*) + routable bond0. Pin NCCL/Gloo bootstrap to bond0
# (the earlier failure was NCCL falling back to socket on a non-routable ib* iface); IB used for data.
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_DEBUG=INFO
mkdir -p $EVS/logs $EVS/runs/full16gpu
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
HEAD_IP=$(getent hosts "$MASTER_ADDR" | awk '{print $1}')
echo "head=$MASTER_ADDR ip=$HEAD_IP nodes=$SLURM_JOB_NUM_NODES"

srun --ntasks=2 --ntasks-per-node=1 bash -c "\
  export SE=$SE; \
  $ENVPY -m accelerate.commands.launch \
    --config_file $EVS/code/evs_fsdp.yaml \
    --num_machines 2 --num_processes 16 --machine_rank \$SLURM_NODEID \
    --main_process_ip $HEAD_IP --main_process_port 29500 \
    $EVS/code/train_df.py --data $CACHE --out $EVS/runs/full16gpu \
    --size 14B --steps 6000 --save_every 1000 --log_every 10"
