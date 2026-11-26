"""Verify that this project's PyTorch installation can use the NVIDIA GPU."""

import os
import sys

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

import torch


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"Python executable: {sys.executable}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Visible CUDA GPUs: {torch.cuda.device_count()}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Confirm that the NVIDIA driver is installed, "
            "restart Windows, and reinstall requirements.txt."
        )

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU: {properties.name}")
    print(f"Compute capability: {properties.major}.{properties.minor}")
    print(f"VRAM: {properties.total_memory / (1024 ** 3):.2f} GB")

    left = torch.randn(512, 512, device=device)
    right = torch.randn(512, 512, device=device)
    result = left @ right
    torch.cuda.synchronize()
    print(f"CUDA matrix test: OK ({tuple(result.shape)})")


if __name__ == "__main__":
    main()
