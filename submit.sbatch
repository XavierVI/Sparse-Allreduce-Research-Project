#!/bin/bash
#SBATCH --job-name=sparse_allreduce
#SBATCH --output=logs/%x.out
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --partition=l40s
#SBATCH --gpus-per-node=1


source /users/xbarr/python-venvs/pytorch-gpu/bin/activate
echo "Starting job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
export MASTER_ADDR=$SLURMD_NODENAME
export MASTER_PORT=29500

srun torchrun \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=$SLURM_NTASKS_PER_NODE \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        --rdzv_backend=c10d \
        nccl_test.py --backend=nccl