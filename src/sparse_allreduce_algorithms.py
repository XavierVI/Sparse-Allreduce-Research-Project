import torch
import torch.distributed as dist

"""
This file contains various sparse all-reduce algorithms
designed around PyTorch's sparse tensors and distributed API.

NOTE: All of these implementations do not average the reduced
tensor. This is intended to be done during the training step in SGD,
rather than in the all-reduce itself (see Ok-Topk paper as a reference).

All functions must follow the same signature:
def algorithm_name(
    rank: int, size: int,
    sparse_tensor: torch.sparse_coo_tensor,
    device='cpu'
) -> torch.sparse_coo_tensor:
"""

def generate_random_sparse_tensor(size, num_nonzero):
    """Generate a random sparse COO tensor."""
    indices = torch.randint(0, size[0], (2, num_nonzero))
    values = torch.randn(num_nonzero)
    return torch.sparse_coo_tensor(indices, values, size).coalesce()


def gloo_sparse_allreduce(rank, size, 
    send_buf: torch.sparse_coo_tensor,
    device='cpu'):
    """
    Built in "Sparse All-Reduce" example. (Only for CPU tensors with Gloo).
    """
    dist.all_reduce(send_buf, op=dist.ReduceOp.SUM)

    return send_buf.coalesce()


def basic_sparse_allreduce(
    rank, size,
    sparse_tensor: torch.sparse_coo_tensor, device='cpu'):
    """
    This function implements a basic sparse all-reduce using point-to-point
    communication. It gathers sparse tensors from all ranks to rank 0, performs
    the reduction there, and then broadcasts the result back to all ranks.

    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be reduced. We will assume
                    they are the same size across all ranks.
    @param device: The device to perform the operations on.
    @return: The reduced sparse tensor.
    """
    T_send_buf = sparse_tensor.clone()

    indices_send_buf = sparse_tensor.indices().clone()
    values_send_buf = sparse_tensor.values().clone()

    indices_recv_buf = torch.zeros(
        sparse_tensor.indices().shape,
        dtype=torch.int64,
        device=device    
    )
    values_recv_buf = torch.zeros(
        sparse_tensor.values().shape,
        dtype=torch.float32,
        device=device
    )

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
                size=sparse_tensor.size(),
                device=device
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
         T_send_buf.indices().shape[1]],
    ).to(device)
    values_shape = torch.Tensor([T_send_buf.values().shape[0]]).to(device)

    # prepare to broadcast the result
    if rank == 0:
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
            dtype=torch.int64,
            device=device
        )
        values_send_buf = torch.zeros(
            size=(int(values_shape[0].item()),),
            dtype=torch.float32,
            device=device
        )

    # broadcast the result to all ranks
    dist.broadcast(indices_send_buf, src=0)
    dist.broadcast(values_send_buf, src=0)

    return torch.sparse_coo_tensor(
        indices_send_buf,
        values_send_buf,
        size=sparse_tensor.size(),
        device=device
    ).coalesce()


def ring_allreduce(rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    device='cpu'):
    """
    Ring All-Reduce implementation for sparse COO tensors.

    NOTE: This implementation does not work if the world size is 2.
    
    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be sent.
    @param device: The device to perform the operations on.
    @return : The reduced sparse tensor.
    """
    indices_send_buff = sparse_tensor.indices().clone()
    values_send_buff = sparse_tensor.values().clone()

    indices_recv_buff = torch.zeros_like(indices_send_buff, device=device)
    values_recv_buff = torch.zeros_like(values_send_buff, device=device)

    reduced_tensor = sparse_tensor.clone()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size

    for i in range(size - 1):
        if i % 2 == 0:
            # NOTE: I am doing this to avoid deadlocks, because
            # nccl isend/irecv CAN block
            if rank == 0:
                dist.recv(indices_recv_buff, left)
                dist.recv(values_recv_buff, left)

                dist.send(indices_send_buff, right)
                dist.send(values_send_buff, right)
            
            else:
                dist.send(indices_send_buff, right)
                dist.send(values_send_buff, right)

                dist.recv(indices_recv_buff, left)
                dist.recv(values_recv_buff, left)

            tmp = torch.sparse_coo_tensor(
                indices_recv_buff,
                values_recv_buff,
                size=reduced_tensor.size(),
                device=device
            ).coalesce()

            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()

        else:
            if rank == 0:
                dist.recv(indices_send_buff, left)
                dist.recv(values_send_buff, left)
                
                dist.send(indices_recv_buff, right)
                dist.send(values_recv_buff, right)
            else:
                dist.send(indices_recv_buff, right)
                dist.send(values_recv_buff, right)
                
                dist.recv(indices_send_buff, left)
                dist.recv(values_send_buff, left)

            tmp = torch.sparse_coo_tensor(
                indices_send_buff,
                values_send_buff,
                size=reduced_tensor.size()
            ).coalesce()

            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()

    # copy to recv tensor
    return reduced_tensor



def ring_allreduce_chunks(rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    device: torch.device='cpu'):
    """
    This implementation uses scatter-reduce from
    - https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/

    The size of a chunk is nnz / world_size. Cases like this are where
    load balancing could be useful.
    """
    split_size = sparse_tensor._nnz() // size
    # Split the indices and values into chunks (then lists so they can be modified)
    # indices need to be split along dim=1 to maintain the 2D shape
    # Convert tuples to lists so we can modify elements
    indices_send_buff = list(torch.chunk(sparse_tensor.indices().clone(), split_size, dim=1))
    values_send_buff = list(torch.chunk(sparse_tensor.values().clone(), split_size))
    print(f"Rank {rank} split into {len(indices_send_buff)} chunks of size ~{split_size}")
    print(f"Rank {rank} split into {len(values_send_buff)} chunks of size ~{split_size}")

    indices_recv_buff = list(torch.chunk(sparse_tensor.indices().clone(), split_size, dim=1))
    values_recv_buff = list(torch.chunk(sparse_tensor.values().clone(), split_size))

    reduced_tensor = sparse_tensor.clone()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size
    chunk_idx = rank

    # scatter-reduce phase
    for i in range(size - 1):
        # STEP 1: Exchange nnz sizes with left/right neighbors
        print(f"Rank {rank} scatter-reduce iteration {i}, chunk_idx {chunk_idx}; {len(indices_send_buff)}")
        nnz_send = torch.tensor([indices_send_buff[chunk_idx].shape[1]],
                                 dtype=torch.int64, device=device)
        nnz_recv = torch.zeros(1, dtype=torch.int64, device=device)

        if left != rank:
            nnz_send_req = dist.isend(nnz_send, dst=right)

        if right != rank:
            nnz_recv_req = dist.irecv(nnz_recv, src=left)

        nnz_recv_req.wait()
        nnz_send_req.wait()

        # Allocate recv buffers based on received sizes
        # if needed
        recv_nnz = int(nnz_recv.item())
        if recv_nnz > values_recv_buff[chunk_idx].shape[0]:
            indices_recv_buff[chunk_idx] = torch.zeros(
                (2, recv_nnz), dtype=torch.int64, device=device)
            
            values_recv_buff[chunk_idx] = torch.zeros(
                recv_nnz, dtype=torch.float32, device=device)

        # STEP 2: Exchange data
        indices_send_req = dist.isend(
            indices_send_buff[chunk_idx].contiguous(),
            dst=right)
        values_send_req = dist.isend(
            values_send_buff[chunk_idx].contiguous(),
            dst=right)

        # receive a chunk from the left rank
        dist.recv(indices_recv_buff[chunk_idx].contiguous(), src=left)
        dist.recv(values_recv_buff[chunk_idx].contiguous(), src=left)

        # wait for sends to complete before performing reduction
        indices_send_req.wait()
        values_send_req.wait()

        # STEP 3: Perform reduction
        # reconstruct the sparse tensor chunk
        tmp = torch.sparse_coo_tensor(
            indices_recv_buff[chunk_idx],
            values_recv_buff[chunk_idx],
            size=reduced_tensor.size(),
            device=device
        ).coalesce()
        
        tmp2 = torch.sparse_coo_tensor(
            indices_send_buff[chunk_idx],
            values_send_buff[chunk_idx],
            size=reduced_tensor.size(),
            device=device
        ).coalesce()
        # perform the reduction on the received chunk
        tmp2 += tmp
        tmp2 = tmp2.coalesce()
        
        # update the send buffers with the reduced chunk
        indices_send_buff[chunk_idx] = tmp2.indices()
        values_send_buff[chunk_idx] = tmp2.values()

        chunk_idx = (chunk_idx - 1 + size) % size

    # all-gather phase
    chunk_idx = rank + 1 % size
    for i in range(size - 1):
        # STEP 1: Exchange nnz sizes with left/right neighbors
        nnz_send = torch.tensor([indices_send_buff[chunk_idx].shape[1]],
                                dtype=torch.int64, device=device)
        nnz_recv = torch.zeros(1, dtype=torch.int64, device=device)

        nnz_send_req = dist.isend(nnz_send, dst=right)
        nnz_recv_req = dist.irecv(nnz_recv, src=left)

        nnz_recv_req.wait()
        nnz_send_req.wait()

        # Allocate recv buffers based on received sizes
        # if needed
        recv_nnz = int(nnz_recv.item())
        if recv_nnz > values_recv_buff[chunk_idx].shape[0]:
            indices_recv_buff[chunk_idx] = torch.zeros(
                (2, recv_nnz), dtype=torch.int64, device=device)

            values_recv_buff[chunk_idx] = torch.zeros(
                recv_nnz, dtype=torch.float32, device=device)

        # send the chunk to the right rank
        indices_send_req = dist.isend(
            indices_send_buff[chunk_idx].contiguous(),
            dst=right)
        values_send_req = dist.isend(
            values_send_buff[chunk_idx].contiguous(),
            dst=right)

        # receive a chunk from the left rank
        dist.recv(indices_recv_buff[chunk_idx].contiguous(), src=left)
        dist.recv(values_recv_buff[chunk_idx].contiguous(), src=left)

        # update chunk index
        chunk_idx = (chunk_idx - 1 + size) % size

        # wait for sends to complete before next iteration
        indices_send_req.wait()
        values_send_req.wait()

    # reconstruct the sparse tensor chunk and place in reduced tensor
    reduced_indices = torch.cat(indices_recv_buff, dim=1)
    reduced_values = torch.cat(values_recv_buff, dim=0)
    reduced_tensor = torch.sparse_coo_tensor(
        reduced_indices,
        reduced_values,
        size=reduced_tensor.size(),
        device=device
    ).coalesce()

    return reduced_tensor
