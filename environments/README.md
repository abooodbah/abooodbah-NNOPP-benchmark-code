# Environment Notes

The Python scripts in this bundle were staged around a CUDA-capable PyTorch stack. The deterministic engine and packet builders can run on CPU-only machines. The observed benchmark harness expects a CUDA runtime and, for the distributed paths, the usual local cluster tooling such as `torchrun`, `nvidia-smi`, and optionally DeepSpeed and Slurm.

Use `requirements.txt` as the baseline Python environment and adjust the exact PyTorch build to match your local CUDA installation.
