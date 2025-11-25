import torch
import torch.distributed as dist

"""
This file contains various sparse all-reduce algorithms
designed around PyTorch's sparse tensors and distributed API.

NOTE: All of these implementations do not average the reduced
tensor. This is intended to be done during the training step in SGD,
rather than in the all-reduce itself (see Ok-Topk paper as a reference).

We also assume that all ranks initially have sparse tensors
of the same shape (and nnz).

All functions must follow the same signature:
def algorithm_name(
    rank: int, size: int,
    sparse_tensor: torch.sparse_coo_tensor,
    device='cpu'
) -> torch.sparse_coo_tensor:

"""

def generate_random_sparse_tensor(size, num_nonzero):
    """Generate a random sparse COO tensor."""
    N, M = size
    total = N * M
    # sample without replacement
    flat = torch.randperm(total)[:num_nonzero]
    i = flat // M
    j = flat % M
    indices = torch.stack([i, j])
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


def gather_sparse_allreduce(
    rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    device='cpu'):
    """
    All-Gather based All-Reduce implementation for sparse COO tensors. This algorithm
    gathers sparse tensors from all ranks to all ranks, and then performs the reduction locally.

    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be sent.
    @param device: The device to perform the operations on.
    @return : The reduced sparse tensor.
    """
    indices_list = [
        torch.zeros_like(sparse_tensor.indices(), device=device)
        for _ in range(size)
    ]
    values_list = [
        torch.zeros_like(sparse_tensor.values(), device=device)
        for _ in range(size)
    ]
    indices_buff = None
    values_buff = None
    reduced_tensor = None

    # Gather all sparse tensors to rank 0
    if rank == 0:
        dist.gather(sparse_tensor.indices(), gather_list=indices_list, dst=0)
        dist.gather(sparse_tensor.values(), gather_list=values_list, dst=0)
    else:
        dist.gather(sparse_tensor.indices(), dst=0)
        dist.gather(sparse_tensor.values(), dst=0)


    # Perform reduction on rank 0
    if rank == 0:
        reduced_tensor = torch.sparse_coo_tensor(
            indices_list[0],
            values_list[0],
            size=sparse_tensor.size(),
            device=device
        ).coalesce()

        for r in range(1, size):
            tmp = torch.sparse_coo_tensor(
                indices_list[r],
                values_list[r],
                size=sparse_tensor.size(),
                device=device
            ).coalesce()

            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()

    # Broadcast reduced tensor to all ranks
    # First, broadcast the nnz so all ranks can allocate buffers
    if rank == 0:
        nnz_buff = torch.tensor([reduced_tensor._nnz()], dtype=torch.int64, device=device)
    else:
        nnz_buff = torch.zeros(1, dtype=torch.int64, device=device)
    
    dist.broadcast(nnz_buff, src=0)
    
    if rank == 0:
        indices_buff = reduced_tensor.indices()
        values_buff = reduced_tensor.values()
    else:
        indices_buff = torch.zeros((2, nnz_buff[0]), dtype=torch.int64, device=device)
        values_buff = torch.zeros(nnz_buff[0], dtype=torch.float32, device=device)
    
    dist.broadcast(indices_buff.contiguous(), src=0)
    dist.broadcast(values_buff.contiguous(), src=0)
    
    # Reconstruct the sparse tensor on non-rank-0 processes
    if rank != 0:
        reduced_tensor = torch.sparse_coo_tensor(
            indices_buff,
            values_buff,
            size=sparse_tensor.size(),
            device=device
        ).coalesce()

    dist.barrier()

    return reduced_tensor


def ring_allreduce(rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    device='cpu'):
    """
    Ring All-Reduce implementation for sparse COO tensors. This algorithm
    performs a ring-based all-reduce by sending its local copy of the sparse tensor
    to the right neighbor and receiving from the left neighbor.

    We do not need to communicate nnz values, because we only have to accumulate
    what we receive into a local buffer.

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

    dist.barrier()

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
    indices_buff = list(torch.chunk(sparse_tensor.indices().clone(), size, dim=1))
    values_buff = list(torch.chunk(sparse_tensor.values().clone(), size))

    # make all chunks contiguous
    for i in range(size):
        indices_buff[i] = indices_buff[i].contiguous()
        values_buff[i] = values_buff[i].contiguous()

    left = ((rank - 1) + size) % size
    right = (rank + 1) % size
    
    send_chunk_idx = rank
    recv_chunk_idx = left
    # ============== reduce-scatter phase ==============
    for i in range(size - 1):
        # STEP 1: Exchange nnz size with left/right neighbors
        nnz_send = torch.tensor([values_buff[send_chunk_idx].shape[0]],
                                dtype=torch.int64, device=device)
        nnz_recv = torch.zeros(1, dtype=torch.int64, device=device)

        if rank == 0:
            dist.recv(nnz_recv, src=left)
            dist.send(nnz_send, dst=right)

        else:
            dist.send(nnz_send, dst=right)
            dist.recv(nnz_recv, src=left)

        # Allocate recv buffers based on received sizes
        expected_nnz = int(nnz_recv.item())
        indices_recv_buff = torch.zeros(
            (2, expected_nnz), dtype=torch.int64, device=device)

        values_recv_buff = torch.zeros(
            expected_nnz, dtype=torch.float32, device=device)

        # STEP 2: Send/recv the chunks
        if rank == 0:
            dist.recv(indices_recv_buff, src=left)
            dist.recv(values_recv_buff, src=left)

            dist.send(indices_buff[send_chunk_idx], dst=right)
            dist.send(values_buff[send_chunk_idx], dst=right)

        else:
            dist.send(indices_buff[send_chunk_idx], dst=right)
            dist.send(values_buff[send_chunk_idx], dst=right)

            dist.recv(indices_recv_buff, src=left)
            dist.recv(values_recv_buff, src=left)

        # STEP 3: Perform reduction on received chunk
        received_chunk = torch.sparse_coo_tensor(
            indices_recv_buff,
            values_recv_buff,
            size=sparse_tensor.size(),
            device=device
        ).coalesce()
        
        curr_chunk = torch.sparse_coo_tensor(
            indices_buff[recv_chunk_idx],
            values_buff[recv_chunk_idx],
            size=sparse_tensor.size(),
            device=device
        ).coalesce()
        # perform the reduction on the received chunk
        curr_chunk += received_chunk
        curr_chunk = curr_chunk.coalesce()
        
        # update the buffers with the reduced chunk
        indices_buff[recv_chunk_idx] = curr_chunk.indices()
        values_buff[recv_chunk_idx] = curr_chunk.values()

        # make them contiguous again
        indices_buff[recv_chunk_idx] = indices_buff[recv_chunk_idx].contiguous()
        values_buff[recv_chunk_idx] = values_buff[recv_chunk_idx].contiguous()

        # go to the next chunk (iterate backwards)
        send_chunk_idx = (send_chunk_idx - 1 + size) % size
        recv_chunk_idx = (recv_chunk_idx - 1 + size) % size


    # ============== all-gather phase ==============
    send_chunk_idx = right
    recv_chunk_idx = rank
    for i in range(size - 1):
        # STEP 1: Exchange nnz size with left/right neighbors
        nnz_send = torch.tensor([values_buff[send_chunk_idx].shape[0]],
                                dtype=torch.int64, device=device)
        nnz_recv = torch.zeros(1, dtype=torch.int64, device=device)

        if rank == 0:
            dist.recv(nnz_recv, src=left)
            dist.send(nnz_send, dst=right)

        else:
            dist.send(nnz_send, dst=right)
            dist.recv(nnz_recv, src=left)

        # Allocate recv buffers based on received sizes
        expected_nnz = int(nnz_recv.item())
        indices_recv_buff = torch.zeros(
            (2, expected_nnz), dtype=torch.int64, device=device)

        values_recv_buff = torch.zeros(
            expected_nnz, dtype=torch.float32, device=device)

        # STEP 2: Send/recv the chunks
        if rank == 0:
            dist.recv(indices_recv_buff, src=left)
            dist.recv(values_recv_buff, src=left)

            dist.send(indices_buff[send_chunk_idx], dst=right)
            dist.send(values_buff[send_chunk_idx], dst=right)
        else:
            dist.send(indices_buff[send_chunk_idx], dst=right)
            dist.send(values_buff[send_chunk_idx], dst=right)

            dist.recv(indices_recv_buff, src=left)
            dist.recv(values_recv_buff, src=left)

        # Update send buffer with received chunk (propagate for next iteration)
        indices_buff[recv_chunk_idx] = indices_recv_buff
        values_buff[recv_chunk_idx] = values_recv_buff

        # update chunk indices
        send_chunk_idx = (send_chunk_idx - 1 + size) % size
        recv_chunk_idx = (recv_chunk_idx - 1 + size) % size

    # reconstruct the sparse tensor from the send buffers (which now contain all reduced chunks)
    reduced_indices = torch.cat(indices_buff, dim=1)
    reduced_values = torch.cat(values_buff)
    reduced_tensor = torch.sparse_coo_tensor(
        reduced_indices,
        reduced_values,
        size=sparse_tensor.size(),
        device=device
    ).coalesce()

    dist.barrier()

    return reduced_tensor


def topk_allreduce(rank, size,
    sparse_tensor: torch.sparse_coo_tensor,
    k: int = None,
    device='cpu'):
    """
    TopK All-Reduce implementation for sparse COO tensors. This algorithm
    compresses the sparse tensor by selecting only the top-k elements by absolute
    value before performing all-reduce. This reduces communication volume at the
    cost of some gradient information.
    
    If k is None or greater than nnz, all elements are kept (no compression).
    
    This is useful for communication-efficient distributed training where
    gradient sparsification is acceptable.
    
    @param rank: The rank of the current process.
    @param size: The total number of processes.
    @param sparse_tensor: The sparse tensor to be reduced.
    @param k: Number of top elements to keep (by absolute value). If None, keeps all.
    @param device: The device to perform the operations on.
    @return: The reduced sparse tensor (sum of top-k from all ranks).
    """
    # Get current nnz
    current_nnz = sparse_tensor._nnz()
    
    # If k is not specified or k >= current_nnz, keep all elements
    if k is None or k >= current_nnz:
        k = current_nnz
    
    # Select top-k elements by absolute value
    values = sparse_tensor.values()
    indices = sparse_tensor.indices()
    
    # Get top-k indices based on absolute values
    abs_values = torch.abs(values)
    topk_values, topk_idx = torch.topk(abs_values, k=min(k, current_nnz))
    
    # Extract the top-k values and their indices
    selected_values = values[topk_idx]
    selected_indices = indices[:, topk_idx]
    
    # Create compressed sparse tensor
    compressed_tensor = torch.sparse_coo_tensor(
        selected_indices,
        selected_values,
        size=sparse_tensor.size(),
        device=device
    ).coalesce()
    
    # Now perform all-reduce on the compressed tensor
    # Using a gather-reduce-broadcast approach
    
    # Step 1: Gather the nnz from all ranks to determine buffer sizes
    nnz_local = torch.tensor([compressed_tensor._nnz()], dtype=torch.int64, device=device)
    
    if rank == 0:
        nnz_list = [torch.zeros(1, dtype=torch.int64, device=device) for _ in range(size)]
        dist.gather(nnz_local, gather_list=nnz_list, dst=0)
        nnz_values = [int(n.item()) for n in nnz_list]
    else:
        dist.gather(nnz_local, dst=0)
        nnz_values = None
    
    # Step 2: Gather compressed tensors to rank 0
    if rank == 0:
        # Prepare buffers for receiving
        indices_list = []
        values_list = []
        
        for r in range(size):
            if r == 0:
                indices_list.append(compressed_tensor.indices())
                values_list.append(compressed_tensor.values())
            else:
                # Receive from rank r
                recv_indices = torch.zeros((2, nnz_values[r]), dtype=torch.int64, device=device)
                recv_values = torch.zeros(nnz_values[r], dtype=torch.float32, device=device)
                
                dist.recv(recv_indices, src=r)
                dist.recv(recv_values, src=r)
                
                indices_list.append(recv_indices)
                values_list.append(recv_values)
        
        # Perform reduction on rank 0
        reduced_tensor = torch.sparse_coo_tensor(
            indices_list[0],
            values_list[0],
            size=sparse_tensor.size(),
            device=device
        ).coalesce()
        
        for r in range(1, size):
            tmp = torch.sparse_coo_tensor(
                indices_list[r],
                values_list[r],
                size=sparse_tensor.size(),
                device=device
            ).coalesce()
            
            reduced_tensor += tmp
            reduced_tensor = reduced_tensor.coalesce()
    
    else:
        # Send compressed tensor to rank 0
        dist.send(compressed_tensor.indices(), dst=0)
        dist.send(compressed_tensor.values(), dst=0)
        reduced_tensor = None
    
    # Step 3: Broadcast the reduced tensor back to all ranks
    if rank == 0:
        nnz_buff = torch.tensor([reduced_tensor._nnz()], dtype=torch.int64, device=device)
    else:
        nnz_buff = torch.zeros(1, dtype=torch.int64, device=device)
    
    dist.broadcast(nnz_buff, src=0)
    
    if rank == 0:
        indices_buff = reduced_tensor.indices()
        values_buff = reduced_tensor.values()
    else:
        indices_buff = torch.zeros((2, nnz_buff[0]), dtype=torch.int64, device=device)
        values_buff = torch.zeros(nnz_buff[0], dtype=torch.float32, device=device)
    
    dist.broadcast(indices_buff, src=0)
    dist.broadcast(values_buff, src=0)
    
    # Reconstruct the sparse tensor on non-rank-0 processes
    if rank != 0:
        reduced_tensor = torch.sparse_coo_tensor(
            indices_buff,
            values_buff,
            size=sparse_tensor.size(),
            device=device
        ).coalesce()

    dist.barrier()
    
    return reduced_tensor
