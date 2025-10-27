import os
import sys
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import socket


def ptp(rank, size, send_tensor, recv_tensor):
    if rank == 0:
        dist.recv(recv_tensor, src=1)
        print(f'Rank {rank} received tensor: {recv_tensor}')

    else:
        dist.send(send_tensor, dst=0)
        print(f'Rank {rank} sent tensor: {send_tensor}')


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Example')

    parser.add_argument('--backend', type=str, default='nccl',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: nccl)')

    args = parser.parse_args()

    # -----------------------------------------------------------
    #
    #                    Initialize Process Group
    #
    # NOTE: We can specify the master address, port, and world size
    # using environment variables (in slurm script)
    # -----------------------------------------------------------
    rank = int(os.environ.get('SLURM_PROCID', 0))
    world_size = int(os.environ.get('SLURM_NTASKS', 1))
    local_rank = int(os.environ.get('SLURM_LOCALID', 0))

    hostname = socket.gethostname()

    local_rank = rank % torch.cuda.device_count()
    device = torch.device(f'cuda:{local_rank}'
                          if args.backend == 'nccl' and torch.cuda.is_available()
                          else 'cpu')

    dist.init_process_group(
        backend=args.backend,
        init_method='env://',
        world_size=world_size,
        rank=rank
    )

    print(f'Rank {rank} using device {device} on host {hostname}')

    n_gpus = torch.cuda.device_count()
    print(f"Number of GPUs: {n_gpus} on host {hostname}")

    # perform point-to-point communication
    send_tensor = torch.randn(100, 100).to(device)
    recv_tensor = torch.zeros(100, 100).to(device)
    ptp(rank, world_size, send_tensor, recv_tensor)

    # Basically MPI finalize
    dist.destroy_process_group()

    print("All processes have completed.")


if __name__ == "__main__":
    main()
