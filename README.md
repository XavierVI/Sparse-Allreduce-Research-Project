# Install

If you have your own version of PyTorch, just run the following in the project root directory.

```bash
pip install -e .
```

If you don't have PyTorch, you can install it using the following.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```


# Running
To run the algorithms on Easley, just use the following batch script

```bash
sbatch submit-cpu.sbatch <algorithm name>
# or this for GPUs
sbatch submit-gpu.sbatch <algorithm name>
```


To run the algorithm test, just run

```bash
sbatch submit-gpu.sbatch <algorithm-name>
```

The algorithm names are:
- gloo
- basic: this was only used for testing communication
- gather
- ring
- opt_ring
- topk