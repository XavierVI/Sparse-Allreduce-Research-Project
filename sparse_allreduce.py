import os
import argparse

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def test(rank, size):
    print(f"Hello from rank {rank} out of {size} processes")

def generate_random_sparse_tensor(size, num_nonzero):
    """Generate a random sparse COO tensor."""
    indices = torch.randint(0, size[0], (2, num_nonzero))
    values = torch.randn(num_nonzero)
    return torch.sparse_coo_tensor(indices, values, size).coalesce()


def gloo_sparse_allreduce(rank, size, device):
    """
    Built in "Sparse All-Reduce" example. (Only for CPU tensors with Gloo)
    """
    group = dist.new_group([0, 1])
    tensor_size = (100, 100)
    num_nonzero = 10

    # Create sparse COO tensor
    tensor = generate_random_sparse_tensor(tensor_size, num_nonzero).to(device)
    
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    

def basic_sparse_allreduce(rank, size, sparse_tensor: torch.sparse_coo_tensor):
    """
    This function implements a basic sparse all-reduce using point-to-point
    communication. It gathers sparse tensors from all ranks to rank 0, performs
    the reduction there, and then broadcasts the result back to all ranks.

    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be reduced. We will assume
                    they are the same size across all ranks.
    """
    T_send_buf = sparse_tensor.clone()
    
    indices_send_buf = sparse_tensor.indices().clone()
    values_send_buf = sparse_tensor.values().clone()

    indices_recv_buf = torch.zeros(sparse_tensor.indices().shape, dtype=torch.int64)
    values_recv_buf = torch.zeros(sparse_tensor.values().shape, dtype=torch.float32)

    # receive from all other ranks
    if rank == 0:
        for r in range(1, size):
            # receive a sparse tensor in COO format
            dist.recv(indices_recv_buf, src=r)
            dist.recv(values_recv_buf, src=r)

            # reconstruct the sparse tensor
            tmp = torch.sparse_coo_tensor(
                indices_recv_buf,
                values_recv_buf,
                size=sparse_tensor.size()
            ).coalesce()

            # perform the reduction
            T_send_buf += tmp
            T_send_buf = T_send_buf.coalesce()

    else:
        # send the sparse tensor to rank 0
        
        dist.send(indices_send_buf, dst=0)
        dist.send(values_send_buf, dst=0)
    
    indices_shape = torch.Tensor(
        [T_send_buf.indices().shape[0],
         T_send_buf.indices().shape[1]]
    )
    values_shape = torch.Tensor([T_send_buf.values().shape[0]])
    
    # prepare to broadcast the result
    if rank == 0:
        # avg. the result
        values_send_buf /= size

        # send the size of the shape of the reduced tensor to all ranks
        for r in range(1, size):
            dist.send(indices_shape, dst=r)
            dist.send(values_shape, dst=r)

        indices_send_buf = T_send_buf.indices()
        values_send_buf = T_send_buf.values()

    else:
        # receive the shape of the reduced tensor
        dist.recv(indices_shape, src=0)
        dist.recv(values_shape, src=0)
        # recreate the buffers with the correct shape
        indices_send_buf = torch.zeros(
            size=(int(indices_shape[0].item()), int(indices_shape[1].item())),
            dtype=torch.int64
        )
        values_send_buf = torch.zeros(
            size=(int(values_shape[0].item()),),
            dtype=torch.float32
        )    

    # broadcast the result to all ranks
    dist.broadcast(indices_send_buf, src=0)
    dist.broadcast(values_send_buf, src=0)

    return torch.sparse_coo_tensor(
        indices_send_buf,
        values_send_buf,
        size=sparse_tensor.size()
    ).coalesce()


def init_process(rank, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    device = torch.device('cuda'
        if backend == 'nccl' and torch.cuda.is_available()
        else 'cpu')

    sparse_tensor = generate_random_sparse_tensor((100, 100), 10).to(device)

    # set address and port
    if 'MASTER_ADDR' not in os.environ:
        os.environ['MASTER_ADDR'] = 'localhost'
    
    if 'MASTER_PORT' not in os.environ:
        os.environ['MASTER_PORT'] = '9090'

    print(f'Rank {rank} using device {device}')

    dist.init_process_group(
        backend,
        rank=rank,
        world_size=size
    )
    
    reduced_tensor = fn(rank, size, sparse_tensor)

    # print(f'Rank {rank} reduced tensor: {reduced_tensor}')

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Implementations')

    parser.add_argument('--backend', type=str, default='gloo',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: gloo)')
    parser.add_argument('--world-size', type=int, default=2,
                        help='Number of processes to launch (default: 2)')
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
                basic_sparse_allreduce,
                args.backend
            )
        )
        p.start()
        processes.append(p)

    # wait for all to finish
    for p in processes:
        p.join()


if __name__ == "__main__":
   main()
