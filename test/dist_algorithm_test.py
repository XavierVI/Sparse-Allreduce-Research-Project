import argparse
import socket
import os
import torch
import torch.distributed as dist
from src.sparse_allreduce_algorithms import *


"""
This script is mostly used to test our algorithms in a distributed setting,
such as on Easley.

"""


def basic_alg_correctness_test(
    rank, size, test_tensor: torch.sparse_coo_tensor, device, fn=basic_sparse_allreduce):
    """
    Test that basic_sparse_allreduce produces correct sum across ranks.
    Each rank gets the same tensor, 
    so the result should be tensor * size.
    """

    result = fn(rank, size, test_tensor, device=device)

    # Expected result: sum of all ranks' tensors
    # Since all ranks have the same tensor, expected = tensor * size
    expected_values = test_tensor.values() * size

    if rank == 0:
        print(f"\n=== Test: {fn.__name__} correctness ===")
        print(f"Original values: {test_tensor.values()}")
        print(f"Result values: {result.values()}")
        print(f"Expected values: {expected_values}")

    # Check if values match (within tolerance)
    if torch.allclose(result.values(), expected_values, rtol=1e-4):
        print(f"{rank}: ✓ Test PASSED: Values match expected result")
    else:
        print(f"{rank}: ✗ Test FAILED: Values do not match")
        print(f"Difference: {(result.values() - expected_values).abs()}")


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Tests for Distributed Processes')

    parser.add_argument('--backend', type=str, default='nccl',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: nccl)')
    parser.add_argument('--alg', type=str, default='basic',
                        choices=['gloo', 'basic', 'gather', 'ring', 'opt_ring', 'topk'],)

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

    # Manually create a small test tensor
    indices = torch.tensor([
        [6, 17, 61, 88, 81,  1, 95, 39, 10, 53, 22, 33, 44, 55, 66, 77],
        [57,  3, 64, 41, 62, 37,  5, 14, 30, 80, 11, 22, 33, 44, 55, 66]
    ])
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                            9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0])

    test_tensor = torch.sparse_coo_tensor(
        indices,
        values,
        size=(100, 100)
    ).to(device).coalesce()

    dist.init_process_group(
        backend=args.backend,
        init_method='env://',
        world_size=world_size,
        rank=rank,
        device_id=device if device.type == 'cuda' else None
    )

    print(f'Rank {rank} using device {device} on host {hostname}')

    n_gpus = torch.cuda.device_count()
    print(f"Number of GPUs: {n_gpus} on host {hostname}")

    function = {
        'gloo': gloo_sparse_allreduce,
        'basic': basic_sparse_allreduce,
        'gather': gather_sparse_allreduce,
        'ring': ring_allreduce,
        'opt_ring': ring_allreduce_chunks,
        'topk': topk_allreduce
    }.get(args.alg, basic_sparse_allreduce)

    basic_alg_correctness_test(
        rank, world_size, test_tensor, device,
        fn=function
    )

    dist.destroy_process_group()

    print("All processes have completed.")


if __name__ == "__main__":
    main()
