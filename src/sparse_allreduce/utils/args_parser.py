import argparse
from sparse_allreduce.sparse_allreduce_algorithms import *

class Args:
    def __init__(self, description=''):
        parser = argparse.ArgumentParser(
            description=description)

        parser.add_argument('--backend', type=str, default='nccl',
                            choices=['nccl', 'gloo', 'mpi'],
                            help='Distributed backend (default: nccl)')
        parser.add_argument('--alg', type=str, default='basic',
                            choices=['gloo', 'basic', 'gather', 'ring', 'opt_ring', 'topk', 'dense'],)
        parser.add_argument('--size', type=int, default=10_000,
                            help='Shape of the sparse tensor (default: 10000)')
        parser.add_argument('--sparsity', type=int, default=99,
                            help='Sparsity percentage (num of zero elements / size * size) (default: 99)')
        parser.add_argument('--nnz', type=int, default=1_000_000,
                            help='Number of non-zero elements in the sparse tensor (default: 1,000,000)')
        parser.add_argument('--profile', action='store_true',
                            help='Enable PyTorch profiler (disables timer)')

        self.args = parser.parse_args()
        self.backend = self.args.backend
        self.alg = self.args.alg
        self.size = self.args.size
        self.sparsity = self.args.sparsity
        self.nnz = self.args.nnz
        self.profile = self.args.profile

    def get_sparse_allreduce_function(self):
        function = {
            'gloo': gloo_sparse_allreduce,
            'basic': basic_sparse_allreduce,
            'gather': gather_sparse_allreduce,
            'ring': ring_allreduce,
            'opt_ring': ring_allreduce_chunks,
            'topk': topk_allreduce,
            'dense': dist.all_reduce
        }.get(self.args.alg, basic_sparse_allreduce)
        
        return function
