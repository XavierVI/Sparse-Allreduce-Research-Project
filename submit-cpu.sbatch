#!/bin/bash
#SBATCH --job-name=sparse_allreduce_cpu
#SBATCH --output=logs/%x.out
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --time=00:10:00
#SBATCH --partition=general

source /users/xbarr/python-venvs/pytorch-gpu/bin/activate

echo "Starting job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS


srun python -m sparse_allreduce.main --backend=gloo --alg=$1