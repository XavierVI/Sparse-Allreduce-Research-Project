import socket
import os
import time
import torch
import torch.distributed as dist
from sparse_allreduce.sparse_allreduce_algorithms import *
from sparse_allreduce.utils.profiler import *
from sparse_allreduce.utils.args_parser import *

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


def save_data_to_csv(timings, world_size, device, function_name, args):
    # save rewards data to a CSV file using numpy
    # appends new data if file exists
    os.makedirs("data", exist_ok=True)
    filename = f"data/{args.alg}_device-{device.type}.csv"
    exists = os.path.exists(filename)

    # append world size and nnz to each timing entry
    data = np.array([[world_size, args.size, args.nnz, t] for t in timings])

    with open(filename, 'a') as f:
        if not exists:
            # write header once
            np.savetxt(f, data, delimiter=',', header='world_size,size,nnz,timing',
                       comments='', fmt='%d,%d,%d,%.6f')
        else:
            # just append rows (no header)
            np.savetxt(f, data, delimiter=',', comments='', fmt='%d,%d,%d,%.6f')
    
    print(f"Saved rewards to {filename}")


def cpu_benchmark(rank, world_size, sparse_tensor, function, device, args):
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
        save_data_to_csv(timings, world_size, device, function.__name__, args)


def dense_cpu_benchmark(rank, world_size, dense_tensor, device, args):
    timings = []

    # Warm-up runs
    for _ in range(10):
        dist.all_reduce(dense_tensor)

    dist.barrier()

    for _ in range(25):
        start = time.perf_counter()
        dist.all_reduce(dense_tensor)
        end = time.perf_counter()
        
        elapsed_time = (end - start) * 1000  # convert to ms
        max_time = torch.tensor([elapsed_time])
        
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        
        timings.append(max_time.item())

    if rank == 0:
        save_data_to_csv(timings, world_size, device, 'dense', args)


def cuda_benchmark(rank, world_size, sparse_tensor, function, device, args):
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
        save_data_to_csv(timings, world_size, device, function.__name__, args)


def dense_cuda_benchmark(rank, world_size, dense_tensor, device, args):
    timings = []  # values are in ms

    # Warm-up runs
    for _ in range(10):
        dist.all_reduce(dense_tensor)

    
    torch.cuda.synchronize()
    dist.barrier()

    for _ in range(25):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        dist.all_reduce(dense_tensor)
        end.record()

        torch.cuda.synchronize()

        # get the largest time among all ranks
        max_time = torch.tensor([start.elapsed_time(end)], device=device)
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        
        timings.append(max_time.item())

    if rank == 0:
        save_data_to_csv(timings, world_size, device, 'dense', args)


def main():
    args = Args(description='Sparse All-Reduce Benchmarking')

    # -----------------------------------------------------------
    #
    #                    Initialize Process Group
    #
    # NOTE: We can specify the master address, port, and world size
    # using environment variables (in slurm script)
    # -----------------------------------------------------------
    function = args.get_sparse_allreduce_function()

    rank = int(os.environ.get('SLURM_PROCID', 0))
    world_size = int(os.environ.get('SLURM_NTASKS', 1))
    local_rank = int(os.environ.get('SLURM_LOCALID', 0))

    hostname = socket.gethostname()

    if torch.cuda.is_available() and args.backend == 'nccl':
        local_rank = rank % torch.cuda.device_count()
        device = torch.device(f'cuda:{local_rank}')

    else:
        device = torch.device('cpu')
        
    if args.backend == 'mpi':
        dist.init_process_group(backend='mpi')
    else:
        dist.init_process_group(
            backend=args.backend,
            init_method='env://',
            world_size=world_size,
            rank=rank
        )

    if device.type == 'cuda':
        n_gpus = torch.cuda.device_count()
        print(f"Number of GPUs: {n_gpus} on host {hostname}")
        print(f'Rank {rank} using device {torch.cuda.get_device_name(device.index)} on host {hostname}')

    else:
        print(f'Rank {rank} using device {device} on host {hostname}')

    #### Create a random sparse tensor
    if function == dist.all_reduce:
        sparse_tensor = generate_random_sparse_tensor(
            (args.size, args.size),
            args.nnz
        ).to(device).to_dense()

    else:
        sparse_tensor = generate_random_sparse_tensor(
            (args.size, args.size),
            args.nnz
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
            filename=f"{function.__name__}_profile_rank_{rank}_{device.type}_world-size_{world_size}_{args.nnz}.txt")
    
    elif device.type == 'cuda' and function != dist.all_reduce:
        cuda_benchmark(rank, world_size, sparse_tensor, function, device, args)

    elif device.type == 'cuda' and function == dist.all_reduce:
        dense_cuda_benchmark(rank, world_size, sparse_tensor, device, args)

    elif device.type == 'cpu' and function == dist.all_reduce:
        dense_cpu_benchmark(rank, world_size, sparse_tensor, device, args)
    
    else:
        cpu_benchmark(rank, world_size, sparse_tensor, function, device, args)

    # Basically MPI finalize
    dist.destroy_process_group()

    print(f"{rank} completed successfully.")


if __name__ == "__main__":
    main()
