#!/bin/bash
#SBATCH --job-name=sparse_allreduce_alg_test
#SBATCH --output=logs/%x.out
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --time=00:10:00
#SBATCH --partition=scavenger
#SBATCH --gpus-per-node=2

#export NCCL_IB_HCA=mlx5

source /users/xbarr/python-venvs/pytorch-gpu/bin/activate
echo "Starting job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
export NCCL_IB_ENABLE=1
export NCCL_SOCKET_IFNAME=$(ip -o link show | grep -oP 'ib\w+' | head -n 1)

export MASTER_ADDR=$(ip addr show $NCCL_SOCKET_IFNAME | grep 'inet ' | awk '{print $2}' | cut -d'/' -f1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS

#export TORCH_CPP_LOG_LEVEL=INFO
#export TORCH_DISTRIBUTED_DEBUG=INFO
#export TORCH_SHOW_CPP_STACKTRACES=1


#export NCCL_DEBUG=INFO
#export NCCL_DEBUG_SUBSYS=ALL

echo "Detected IB Interface: $NCCL_SOCKET_IFNAME"

echo "==================================================="
echo "Master Node: $MASTER_ADDR"
echo "Master Port: $MASTER_PORT"
echo "Interface: $NCCL_SOCKET_IFNAME"
echo "Number of Nodes: $SLURM_NNODES"
echo "Tasks per Node: $SLURM_NTASKS_PER_NODE"
echo "==================================================="


srun python test/dist_algorithm_test.py --backend=nccl --alg=$1