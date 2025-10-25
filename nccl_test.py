import os
import sys
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import socket


def ptp(rank, size):
    # group = dist.new_group([0, 1])
    tensor = torch.randn(100, 100)

    recv_tensor = torch.zeros(tensor.indices().shape)

    if rank == 0:
        dist.recv(tensor.indices(), src=1)

    else:
        dist.send(recv_tensor, dst=0)
        print(f'Rank {rank} received tensor: {recv_tensor}')

def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Example')

    parser.add_argument('--backend', type=str, default='nccl',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: nccl)')

    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    backend = args.backend
    hostname = socket.gethostname()
    device = torch.device(f'cuda:{rank}'
                          if backend == 'nccl' and torch.cuda.is_available()
                          else 'cpu')
    print(f'Rank {rank} using device {device} on host {hostname}')
    n = torch.cuda.device_count()
    print(f"Number of GPUs: {n}")

    dist.destroy_process_group()
    

    print("All processes have completed.")

if __name__ == "__main__":
    main()