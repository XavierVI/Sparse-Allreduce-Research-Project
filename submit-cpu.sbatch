#!/bin/bash
#SBATCH --job-name=sparse_allreduce_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:10:00
#SBATCH --partition=general

source /users/xbarr/python-venvs/pytorch-gpu/bin/activate

echo "Starting job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS

FUNCTION=$1

for nnz in 1000 5000 10000 50000 100000 500000 1000000
do
  echo "Running benchmark with nnz=$nnz"
  srun python -m sparse_allreduce.main --backend=gloo --alg=$FUNCTION --nnz=$nnz
done