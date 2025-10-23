import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def generate_random_sparse_tensor(size, num_nonzero):
    """Generate a random sparse COO tensor."""
    indices = torch.randint(0, size[0], (2, num_nonzero))
    values = torch.randn(num_nonzero)
    return torch.sparse_coo_tensor(indices, values, size).coalesce()


""" Built in "Sparse All-Reduce" example."""
def gloo_sparse_allreduce(rank, size, device):
    """ Simple collective communication. This will be our baseline."""
    group = dist.new_group([0, 1])
    tensor_size = (100, 100)
    num_nonzero = 10

    # Create sparse COO tensor
    tensor = generate_random_sparse_tensor(tensor_size, num_nonzero).to(device)
    
    print(f'Rank {rank} sparse tensor before all_reduce:')
    print(f'  Number of non-zero elements: {tensor._nnz()}')
    print(f'  Indices shape: {tensor.indices().shape}')
    print(f'  Values: {tensor.values()}')
    
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    
    print(f'Rank {rank} sparse tensor after all_reduce:')
    print(f'  Values: {tensor.values()}')




def sparse_allreduce(rank, world_size, device):
    """
    This will be the actual implementation of sparse all-reduce.
    The goal is to out perform the built-in version above.

    Especially for GPUs.
    """
    n = 100
    # coalesce to remove duplicate indices
    tensor = generate_random_sparse_tensor((n, n), 10).to(device)

    # perform an allgather for the sparse tensors (COO format)
    indices_buf = [
        torch.zeros((2, tensor._nnz()), dtype=torch.int64)
        for _ in range(world_size)
    ]
    values_buf = [
        torch.zeros(tensor._nnz(), dtype=torch.float32)
        for _ in range(world_size)
    ]

    if rank == 0:
        print(f"Initial indices buffer shape: {len(indices_buf)}")

    dist.all_gather(indices_buf, tensor.indices())
    dist.all_gather(values_buf, tensor.values())

    if rank == 0:
        print(f'Indices buffer shape after all_gather: {len(indices_buf)}')
        # print(f'Values buffer shape after all_gather: {values_buf.shape}')
        print(f'Sparse tensor after custom all_reduce:')
        for i in range(world_size):
            print(f'  Indices from rank {i}: {indices_buf[i]}')

        for i in range(world_size):
            print(f'  Values from rank {i}: {values_buf[i]}')



def init_process(rank, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    device = torch.device('cuda'
        if backend == 'nccl' and torch.cuda.is_available()
        else 'cpu')
    print(f'Rank {rank} using device {device}')
    dist.init_process_group(backend, rank=rank, world_size=size)
    fn(rank, size, device)


if __name__ == "__main__":
    world_size = 2
    processes = []

    # Set the start method to spawn for cleaner
    # multiprocessing
    mp.set_start_method("spawn")

    for rank in range(world_size):
        p = mp.Process(
            target=init_process,
            args=(
                rank,
                world_size,
                sparse_allreduce,
                'nccl'
            )
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
