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



def ring_allreduce(rank, size, send: torch.sparse_coo_tensor, recv: torch.sparse_coo_tensor):
    """
    Ring All-Reduce implementation for sparse COO tensors.
    
    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param send: The sparse tensor to be sent.
    @param recv: The sparse tensor to be received.
        This will hold the final reduced result.
    """
    indices_send_buff = send.indices().clone()
    values_send_buff = send.values().clone()

    indices_recv_buff = recv.indices().clone()
    values_recv_buff = recv.values().clone()

    reduced_tensor = send.clone()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size

    for i in range(size - 1):
        if i % 2 == 0:
            indices_send_req = dist.isend(indices_send_buff, right)
            values_send_req = dist.isend(values_send_buff, right)

            dist.recv(indices_recv_buff, left)
            dist.recv(values_recv_buff, left)

            tmp = torch.sparse_coo_tensor(
                indices_recv_buff,
                values_recv_buff,
                size=reduced_tensor.size()
            ).coalesce()

            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()  

        else:
            indices_send_req = dist.isend(indices_recv_buff, right)
            values_send_req = dist.isend(values_recv_buff, right)
            dist.recv(indices_send_buff, left)
            dist.recv(values_send_buff, left)
           
            tmp = torch.sparse_coo_tensor(
               indices_send_buff,
               values_send_buff,
               size=reduced_tensor.size()
            ).coalesce()

            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()

        indices_send_req.wait()
        values_send_req.wait()

    # avg. the result
    avg_values = reduced_tensor.values() / size

    # copy to recv tensor
    return torch.sparse_coo_tensor(
        reduced_tensor.indices(),
        avg_values,
        size=reduced_tensor.size()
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
    
    # reduced_tensor = fn(rank, size, sparse_tensor)
    send = sparse_tensor.clone()
    recv = sparse_tensor.clone()
    sparse_tensor = fn(rank, size, send, recv)

    print(f'Rank {rank} reduced tensor: {sparse_tensor}')

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Implementations')

    parser.add_argument('--backend', type=str, default='gloo',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend (default: gloo)')
    parser.add_argument('--world-size', type=int, default=2,
                        help='Number of processes to launch (default: 2)')

    parser.add_argument('--tensor-size', type=int, default=100,
                        help='Size of the square sparse tensor (default: 100)')
    parser.add_argument('--nnz', type=int, default=10,
                        help='Number of non-zero elements in the sparse tensor (default: 10)')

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
