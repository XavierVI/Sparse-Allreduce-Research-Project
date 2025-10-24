import os
import sys
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import socket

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