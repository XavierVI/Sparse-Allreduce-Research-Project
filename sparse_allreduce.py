import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def generate_random_sparse_tensor(size, num_nonzero):
    """Generate a random sparse COO tensor."""
    indices = torch.randint(0, size[0], (2, num_nonzero))
    values = torch.randn(num_nonzero)
    return torch.sparse_coo_tensor(indices, values, size)


""" Built in "Sparse All-Reduce" example."""
def run(rank, size):
    """ Simple collective communication. This will be our baseline."""
    group = dist.new_group([0, 1])
    tensor_size = (100, 100)
    num_nonzero = 10

    # Create sparse COO tensor
    tensor = generate_random_sparse_tensor(tensor_size, num_nonzero).coalesce()
    
    print(f'Rank {rank} sparse tensor before all_reduce:')
    print(f'  Number of non-zero elements: {tensor._nnz()}')
    print(f'  Indices shape: {tensor.indices().shape}')
    print(f'  Values: {tensor.values()}')
    
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    
    print(f'Rank {rank} sparse tensor after all_reduce:')
    print(f'  Values: {tensor.values()}')




def sparse_allreduce():
    """
    This will be the actual implementation of sparse all-reduce.
    The goal is to out perform the built-in version above.

    Especially for GPUs.
    """
    pass


def init_process(rank, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size)


if __name__ == "__main__":
    world_size = 2
    processes = []

    # Set the start method to spawn for cleaner
    # multiprocessing
    mp.set_start_method("spawn")

    for rank in range(world_size):
        p = mp.Process(target=init_process, args=(rank, world_size, run))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
