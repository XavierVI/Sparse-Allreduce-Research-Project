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
    send: torch.sparse_coo_tensor, recv: torch.sparse_coo_tensor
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
    recv_buf: torch.sparse_coo_tensor = None,
    device='cpu'):
    """
    Built in "Sparse All-Reduce" example. (Only for CPU tensors with Gloo).
    """
    dist.all_reduce(send_buf, op=dist.ReduceOp.SUM)

    return send_buf.coalesce()


def basic_sparse_allreduce(
    rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    recv_buff: torch.sparse_coo_tensor = None,
    device='cpu'):
    """
    This function implements a basic sparse all-reduce using point-to-point
    communication. It gathers sparse tensors from all ranks to rank 0, performs
    the reduction there, and then broadcasts the result back to all ranks.

    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be reduced. We will assume
                    they are the same size across all ranks.
    @param recv_buff: only added so functions have the same signature.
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
    send: torch.sparse_coo_tensor, recv: torch.sparse_coo_tensor,
    device='cpu'):
    indices_send_buff = send.indices().clone()
    values_send_buff = send.values().clone()

    reduced_tensor = send.clone()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size

    for i in range(size - 1):
        if i % 2 == 0:
            send_indices = indices_send_buff
            send_values = values_send_buff
        else:
            send_indices = indices_recv_buff
            send_values = values_recv_buff

        # PHASE 1: Exchange sizes
        nnz_send = torch.tensor([send_indices.shape[1]],
                                dtype=torch.int64, device=device)
        nnz_recv = torch.zeros(1, dtype=torch.int64, device=device)

        nnz_send_req = dist.isend(nnz_send, dst=right)
        nnz_recv_req = dist.irecv(nnz_recv, src=left)

        nnz_recv_req.wait()
        nnz_send_req.wait()

        # PHASE 2: Allocate buffers before posting recv
        recv_nnz = int(nnz_recv.item())
        indices_recv_buff = torch.zeros(
            (2, recv_nnz), dtype=torch.int64, device=device)
        values_recv_buff = torch.zeros(
            recv_nnz, dtype=torch.float32, device=device)

        # PHASE 3: Exchange data with correct buffers
        indices_send_req = dist.isend(send_indices, dst=right)
        values_send_req = dist.isend(send_values, dst=right)

        indices_recv_req = dist.irecv(indices_recv_buff, src=left)
        values_recv_req = dist.irecv(values_recv_buff, src=left)

        indices_recv_req.wait()
        values_recv_req.wait()
        indices_send_req.wait()
        values_send_req.wait()

        # Reduce
        tmp = torch.sparse_coo_tensor(
            indices_recv_buff,
            values_recv_buff,
            size=reduced_tensor.size(),
            device=device
        ).coalesce()

        reduced_tensor += tmp
        reduced_tensor = reduced_tensor.coalesce()

    return reduced_tensor



def ring_allreduce_chunks(rank, size,
    send: torch.sparse_coo_tensor,
    recv: torch.sparse_coo_tensor,
    device: torch.device='cpu'):
    """
    This implementation uses scatter-reduce from
    - https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/

    The size of a chunk is nnz / world_size. Cases like this are where
    load balancing could be useful.
    """
    split_size = send._nnz() // size
    # Split the indices and values into chunks (then lists so they can be modified)
    # indices need to be split along dim=1 to maintain the 2D shape
    # Convert tuples to lists so we can modify elements
    indices_send_buff = list(torch.chunk(send.indices().clone(), split_size, dim=1))
    values_send_buff = list(torch.chunk(send.values().clone(), split_size))

    indices_recv_buff = list(torch.chunk(recv.indices().clone(), split_size, dim=1))
    values_recv_buff = list(torch.chunk(recv.values().clone(), split_size))

    reduced_tensor = send.clone()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size
    chunk_idx = rank

    # scatter-reduce phase
    for i in range(size - 1):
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

        # wait for sends to complete before performing reduction
        indices_send_req.wait()
        values_send_req.wait()

        # reconstruct the sparse tensor chunk
        tmp = torch.sparse_coo_tensor(
            indices_recv_buff[chunk_idx],
            values_recv_buff[chunk_idx],
            size=reduced_tensor.size(),
            device=device
        ).coalesce()
        # I think we can get away without coalesce here since
        tmp2 = torch.sparse_coo_tensor(
            indices_send_buff[chunk_idx],
            values_send_buff[chunk_idx],
            size=reduced_tensor.size(),
            device=device
        ).coalesce()
        # perform the reduction on the received chunk
        tmp2 += tmp
        tmp2 = tmp2.coalesce()

        print(f"Rank {rank} reduced chunk {chunk_idx} at iteration {i}")
        print(f"Rank {rank} tmp2 size {tmp2._nnz()}")
        
        indices_send_buff[chunk_idx] = tmp2.indices()
        values_send_buff[chunk_idx] = tmp2.values()

    # all-gather phase
    chunk_idx = rank + 1 % size
    for i in range(size - 1): 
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


    return reduced_tensor
