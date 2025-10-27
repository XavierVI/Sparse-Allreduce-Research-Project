import os
import argparse

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.sparse_allreduce_algorithms import *
from utils.profiler import init_profiler, stop_profiler

def test(rank, size):
    print(f"Hello from rank {rank} out of {size} processes")


def init_process(rank, size, fn, args):
    """ Initialize the distributed environment. """
    profiler = None
    device = torch.device('cuda'
        if args.backend == 'nccl' and torch.cuda.is_available()
        else 'cpu')

    sparse_tensor = generate_random_sparse_tensor((100 * 1_000_000, 100 * 1_000_000), 100 * 1_000).to(device)

    # set address and port
    if 'MASTER_ADDR' not in os.environ:
        os.environ['MASTER_ADDR'] = 'localhost'
    
    if 'MASTER_PORT' not in os.environ:
        os.environ['MASTER_PORT'] = '9090'

    print(f'Rank {rank} using device {device}')

    if args.profile:
        profiler = init_profiler()
        print(f'Rank {rank} enabled profiler')

    dist.init_process_group(
        args.backend,
        rank=rank,
        world_size=size
    )
    
    # reduced_tensor = fn(rank, size, sparse_tensor)
    send = sparse_tensor.clone()
    recv = sparse_tensor.clone()
    sparse_tensor = fn(rank, size, send, recv)

    print(f'Rank {rank} reduced tensor: {sparse_tensor}')

    if args.profile:
        stop_profiler(profiler, f'profiler_rank_{rank}.prof')

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Implementations')

    parser.add_argument('--backend', type=str, default='gloo',
                        choices=['nccl', 'gloo', 'mpi'],
                        help='Distributed backend (default: gloo)')
    parser.add_argument('--world-size', type=int, default=2,
                        help='Number of processes to launch (default: 2)')

    parser.add_argument('--tensor-size', type=int, default=100,
                        help='Size of the square sparse tensor (default: 100)')
    parser.add_argument('--nnz', type=int, default=10,
                        help='Number of non-zero elements in the sparse tensor (default: 10)')

    parser.add_argument('--profile', action='store_true',
                        help='Enable profiling of the all-reduce operation')

    args = parser.parse_args()

    processes = []

    # Set the start method to spawn for cleaner
    # multiprocessing
    mp.set_start_method("spawn")

    # spawn processes
    for rank in range(args.world_size):
        p = mp.Process(
            target=init_process,
            args=(
                rank,
                args.world_size,
                ring_allreduce,
                args
            )
        )
        p.start()
        processes.append(p)

    # wait for all to finish
    for p in processes:
        p.join()


if __name__ == "__main__":
   main()
