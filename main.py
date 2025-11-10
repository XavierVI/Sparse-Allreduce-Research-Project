import argparse
import socket
import os
import time
import torch
import torch.distributed as dist
from src.sparse_allreduce_algorithms import *
from utils.profiler import *
import numpy as np

def ptp(rank, size):
    # group = dist.new_group([0, 1])
    tensor = torch.randn(100, 100)

    recv_tensor = torch.zeros(tensor.indices().shape)

    if rank == 0:
        dist.recv(tensor.indices(), src=1)

    else:
        dist.send(recv_tensor, dst=0)
        print(f'Rank {rank} received tensor: {recv_tensor}')


def save_data_to_csv(timings, world_size, device, function_name):
    # save rewards data to a CSV file using numpy
    # appends new data if file exists
    os.makedirs("data", exist_ok=True)
    filename = f"data/{function_name}_timings_{device.type}.csv"
    exists = os.path.exists(filename)

    # append world size to each timing entry
    data = np.array([[world_size, t] for t in timings])

    with open(filename, 'a') as f:
        if not exists:
            # write header once
            np.savetxt(f, data, delimiter=',', header='world_size,timing',
                       comments='', fmt='%d,%.6f')
        else:
            # just append rows (no header)
            np.savetxt(f, data, delimiter=',', comments='', fmt='%d,%.6f')
    
    print(f"Saved rewards to {filename}")


def cpu_benchmark(rank, world_size, sparse_tensor, function, device):
    timings = []

    # Warm-up runs
    for _ in range(10):
        function(rank, world_size, sparse_tensor, device=device)

    dist.barrier()

    for _ in range(25):
        start = time.perf_counter()
        _ = function(rank, world_size, sparse_tensor, device=device)
        end = time.perf_counter()
        
        elapsed_time = (end - start) * 1000  # convert to ms
        max_time = torch.tensor([elapsed_time])
        
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        
        timings.append(max_time.item())

    if rank == 0:
        save_data_to_csv(timings, world_size, device, function.__name__)


def cuda_benchmark(rank, world_size, sparse_tensor, function, device):
    timings = []  # values are in ms

    # Warm-up runs
    for _ in range(10):
        function(rank, world_size, sparse_tensor, device=device)

    
    torch.cuda.synchronize()
    dist.barrier()

    for _ in range(25):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        _ = function(rank, world_size, sparse_tensor, device=device)
        end.record()

        torch.cuda.synchronize()

        # get the largest time among all ranks
        max_time = torch.tensor([start.elapsed_time(end)], device=device)
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        
        timings.append(max_time.item())

    if rank == 0:
        save_data_to_csv(timings, world_size, device, function.__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Example')

    parser.add_argument('--backend', type=str, default='nccl',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: nccl)')
    parser.add_argument('--alg', type=str, default='basic',
                        choices=['gloo', 'basic', 'gather', 'ring', 'opt_ring', 'ok'],)
    parser.add_argument('--size', type=int, default=100_000_000,
                        help='Size of the tensor (default: 100,000,000)')
    parser.add_argument('--sparsity', type=int, default=99,
                        help='Sparsity percentage (num of zero elements / total elements) (default: 99)')
    parser.add_argument('--profile', action='store_true',
                        help='Enable PyTorch profiler (disables timer)')

    args = parser.parse_args()

    # -----------------------------------------------------------
    #
    #                    Initialize Process Group
    #
    # NOTE: We can specify the master address, port, and world size
    # using environment variables (in slurm script)
    # -----------------------------------------------------------
    function = {
        'gloo': gloo_sparse_allreduce,
        'basic': basic_sparse_allreduce,
        'gather': gather_sparse_allreduce,
        'ring': ring_allreduce,
        'opt_ring': ring_allreduce_chunks,
        'ok': topk_allreduce,
    }.get(args.alg, basic_sparse_allreduce)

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

    #### Create a random sparse tensor
    # by default, the tensor will be will be
    sparse_tensor = generate_random_sparse_tensor(
        (args.size, args.size),
        int(args.size * ((100 - args.sparsity) / 100))
    ).to(device)

    if args.profile:
        result, profiler = profile_function(
            function,
            rank,
            world_size,
            sparse_tensor,
            device=device,
            use_cuda=(device.type == 'cuda'),
            profile_memory=True
        )

        save_torch_profile(profiler, use_cuda=(device.type == 'cuda'),
            filename=f"{function.__name__}_profile_rank_{rank}_{device.type}_world-size_{world_size}.txt")
    
    elif device.type == 'cuda':
        cuda_benchmark(rank, world_size, sparse_tensor, function, device) 

    else:
        cpu_benchmark(rank, world_size, sparse_tensor, function, device)

    # Basically MPI finalize
    dist.destroy_process_group()

    print("All processes have completed.")


if __name__ == "__main__":
    main()
