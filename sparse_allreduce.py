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


def add_sparse_tensors(T1_indices, T1_values, T2_indices, T2_values):
    T_dict = {}

    for row, col, val in zip(T1_indices[0], T1_indices[1], T1_values):
        if (row.item(), col.item()) in T_dict:
            T_dict[(row.item(), col.item())] += val.item()
        
        else:
            T_dict[(row.item(), col.item())] = val.item()

    for row, col, val in zip(T2_indices[0], T2_indices[1], T2_values):
        if (row.item(), col.item()) in T_dict:
            T_dict[(row.item(), col.item())] += val.item()
        
        else:
            T_dict[(row.item(), col.item())] = val.item()

    # Create new sparse tensors from the dictionary
    new_indices = torch.tensor(list(T_dict.keys()), dtype=torch.int64).t()
    new_values = torch.tensor(list(T_dict.values()), dtype=torch.float32)

    return new_indices, new_values


def basic_sparse_allreduce(rank, size, sparse_tensor: torch.sparse_coo_tensor):    
    indices_send_buf = sparse_tensor.indices().clone()
    values_send_buf = sparse_tensor.values().clone()
    
    indices_recv_buf = torch.zeros(sparse_tensor.indices().shape, dtype=torch.int64)
    values_recv_buf = torch.zeros(sparse_tensor.values().shape, dtype=torch.float32)

    # receive from all other ranks
    if rank == 0:
        for r in range(1, size):
            dist.recv(indices_recv_buf, src=r)
            dist.recv(values_recv_buf, src=r)

            # new_indices, new_values = add_sparse_tensors(
            #     indices_send_buf,
            #     values_send_buf,
            #     indices_recv_buf,
            #     values_recv_buf
            # )

            T_send_buf = torch.sparse_coo_tensor(
                indices_send_buf,
                values_send_buf,
                size=sparse_tensor.size()
            ).coalesce()

            tmp = torch.sparse_coo_tensor(
                indices_recv_buf,
                values_recv_buf,
                size=sparse_tensor.size()
            ).coalesce()

            T_send_buf = T_send_buf + tmp
            T_send_buf = T_send_buf.coalesce()

            indices_send_buf = T_send_buf.indices()
            values_send_buf = T_send_buf.values()

    else:
        dist.send(indices_send_buf, dst=0)
        dist.send(values_send_buf, dst=0)

    print(f"{rank}: combined indices {indices_send_buf}")

    # send the size of the data to all ranks
    indices_shape = torch.Tensor([indices_send_buf.shape[0], indices_send_buf.shape[1]])
    values_shape = torch.Tensor([values_send_buf.shape[0]])

    print(f"{rank}: indices shape {indices_shape}")
    print(f"{rank}: values shape {values_shape}")

    # avg. the result
    if rank == 0:
        values_send_buf /= size

        # send the size of the data to all ranks
        for r in range(1, size):
            dist.send(indices_shape, dst=r)
            dist.send(values_shape, dst=r)

    else:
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


def ring_allreduce(send, recv):
   rank = dist.get_rank()
   size = dist.get_world_size()
   send_buff = send.clone()
   recv_buff = send.clone()
   accum = send.clone()

   left = ((rank - 1) + size) % size
   right = (rank + 1) % size

   for i in range(size - 1):
       if i % 2 == 0:
           # Send send_buff
           send_req = dist.isend(send_buff, right)
           dist.recv(recv_buff, left)
           accum[:] += recv_buff[:]
       else:
           # Send recv_buff
           send_req = dist.isend(recv_buff, right)
           dist.recv(send_buff, left)
           accum[:] += send_buff[:]
       send_req.wait()
   recv[:] = accum[:]




def sparse_allreduce(rank, world_size, device):
    """
    This will be the actual implementation of sparse all-reduce.
    The goal is to out perform the built-in version above.

    Especially for GPUs.
    """
    n = 100
    # coalesce to remove duplicate indices
    # tensor = generate_random_sparse_tensor((n, n), 10).to(device)
    tensor = torch.randn(n, n)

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
