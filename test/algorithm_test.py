import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sparse_allreduce import *


def test_basic_sparse_allreduce_correctness(
    rank, size,
    test_tensor,
    fn=basic_sparse_allreduce):
    """
    Test that basic_sparse_allreduce produces correct sum across ranks.
    Each rank gets the same test tensor, so the result should be tensor * size.
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    dist.init_process_group('gloo', rank=rank, world_size=size)
    
    # Clone the test tensor for this rank
    sparse_tensor = test_tensor.clone()
    
    # Perform allreduce
    result = fn(rank, size, sparse_tensor)

    # Expected result: sum of all ranks' tensors
    # Since all ranks have the same tensor, expected = tensor * size
    expected_values = test_tensor.values() * size
    
    if rank == 0:
        print(f"\n=== Test: {fn.__name__} correctness ===")
        print(f"Original values: {test_tensor.values()}")
        print(f"Result values: {result.values()}")
        print(f"Expected values: {expected_values}")
        print(f"Result shape : {result.values().shape} vs. expected shape: {expected_values.shape} ")
        
        # Check if values match (within tolerance)
        if torch.allclose(result.values(), expected_values, rtol=1e-4):
            print("✓ Test PASSED: Values match expected result")
        else:
            print("✗ Test FAILED: Values do not match")
            print(f"Difference: {(result.values() - expected_values).abs()}")
    
    dist.destroy_process_group()


def test_sparse_allreduce_preserves_sparsity(rank, size, test_tensor):
    """
    Test that allreduce preserves sparsity structure.
    When all ranks have same sparse pattern, result should have same pattern.
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356'
    
    dist.init_process_group('gloo', rank=rank, world_size=size)
    
    sparse_tensor = test_tensor.clone()
    original_nnz = sparse_tensor._nnz()
    
    result = basic_sparse_allreduce(rank, size, sparse_tensor)
    
    if rank == 0:
        print(f"\n=== Test: sparse pattern preservation ===")
        print(f"Original non-zeros: {original_nnz}")
        print(f"Result non-zeros: {result._nnz()}")
        
        if result._nnz() == original_nnz:
            print("✓ Test PASSED: Sparsity pattern preserved")
        else:
            print("✗ Test FAILED: Sparsity pattern changed")
    
    dist.destroy_process_group()


def test_sparse_allreduce_different_values(rank, size, fn=basic_sparse_allreduce):
    """
    Test allreduce with different values per rank.
    Each rank has different values but same sparse structure.
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12357'
    
    dist.init_process_group('gloo', rank=rank, world_size=size)
    
    # Create tensor with same indices but different values per rank
    indices = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
    values = torch.ones(8, dtype=torch.float32) * (rank + 1)  # rank 0: [1,1,1,...], rank 1: [2,2,2,...]
    sparse_tensor = torch.sparse_coo_tensor(indices, values, (16, 16)).coalesce()
    
    result = fn(rank, size, sparse_tensor)
    
    if rank == 0:
        print(f"\n=== Test: different values per rank ===")
        print(f"\n=== {fn.__name__} ===")
        # Expected: sum of all ranks
        # rank 0 has [1,1,1], rank 1 has [2,2,2]
        # sum = [3,3,3]
        expected_sum = sum(range(1, size + 1))
        expected_values = torch.ones(8) * expected_sum
        
        print(f"Result values: {result.values()}")
        print(f"Expected values: {expected_values}")
        
        if torch.allclose(result.values(), expected_values, rtol=1e-4):
            print("✓ Test PASSED: Correct sum computed")
        else:
            print("✗ Test FAILED: Incorrect sum")
            print(f"Difference: {(result.values() - expected_values).abs()}")
    
    dist.destroy_process_group()


def test_sparse_allreduce_identity(rank, size):
    """
    Test that allreduce with single process returns the same tensor.
    """
    if size != 1:
        return  # Skip this test for multi-process
    
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12358'
    
    dist.init_process_group('gloo', rank=rank, world_size=size)
    
    sparse_tensor = generate_random_sparse_tensor((1024, 1024), 8)
    original_values = sparse_tensor.values().clone()
    
    result = basic_sparse_allreduce(rank, size, sparse_tensor)
    
    print(f"\n=== Test: identity (single process) ===")
    print(f"Original values: {original_values}")
    print(f"Result values: {result.values()}")
    
    if torch.allclose(result.values(), original_values, rtol=1e-4):
        print("✓ Test PASSED: Single process returns identity")
    else:
        print("✗ Test FAILED: Values changed unexpectedly")
    
    dist.destroy_process_group()


def run_test(test_fn, world_size, *args):
    """Helper to spawn processes for a test."""
    processes = []
    mp.set_start_method("spawn", force=True)
    
    for rank in range(world_size):
        p = mp.Process(target=test_fn, args=(rank, world_size, *args))
        p.start()
        processes.append(p)
    
    for p in processes:
        p.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Sparse All-Reduce Test for Local Machine')

    
    # NOTE: setting backend is not necessary here
    parser.add_argument('--alg', type=str, default='basic',
                        choices=['gloo', 'basic', 'gather', 'ring', 'opt_ring', 'topk'],)
    args = parser.parse_args()

    function = {
        'gloo': gloo_sparse_allreduce,
        'basic': basic_sparse_allreduce,
        'gather': gather_sparse_allreduce,
        'ring': ring_allreduce,
        'opt_ring': ring_allreduce_chunks,
        'topk': topk_allreduce,
    }.get(args.alg, basic_sparse_allreduce)

    print("Running sparse allreduce algorithm tests...\n")
    
    # Create a test tensor to share across tests
    test_tensor = generate_random_sparse_tensor((1024, 1024), 8)
    
    # Test 1: Correctness with 2 processes
    print("=" * 60)
    run_test(test_basic_sparse_allreduce_correctness, 4, test_tensor, function)
    
    # Test 2: Sparsity preservation (may be used in the future)
    # print("\n" + "=" * 60)
    # run_test(test_sparse_allreduce_preserves_sparsity, 2, test_tensor)
    
    # Test 3: Different values per rank
    print("\n" + "=" * 60)
    run_test(test_sparse_allreduce_different_values, 4, function)
    
    # Test 4: Identity test (single process)
    # print("\n" + "=" * 60)
    # run_test(test_sparse_allreduce_identity, 1)
    
    print("\n" + "=" * 60)
    print("All tests completed!")
