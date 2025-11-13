from setuptools import setup, find_packages

setup(
    name="sparse-allreduce",
    version="0.1.0",
    description="Research project for sparse all-reduce algorithms in distributed PyTorch",
    author="Xavier",
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    entry_points={
        'console_scripts': [
            'sparse-allreduce=sparse_allreduce.main:main',
        ],
    },
)
