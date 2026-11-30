"""Device selection, synchronization, and peak memory helpers for CUDA / MPS / CPU."""

from __future__ import annotations

import os
import psutil
import torch


def get_best_device(preferred: str | None = None) -> torch.device:
    """Return the best available accelerator (cuda > mps > cpu) unless overridden."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_default_dtype(device: torch.device) -> torch.dtype:
    """Choose a numerically stable default dtype for the given device."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        # float16 works smoothly on Apple Silicon MPS and cuts memory in half.
        return torch.float16
    return torch.float32


def sync_device(device: torch.device) -> None:
    """Block CPU until all queued GPU kernels finish — essential for accurate timing!"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def get_memory_mb(device: torch.device) -> float:
    """Return currently allocated accelerator (or process RSS for CPU) memory in MB."""
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / (1024 ** 2)
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / (1024 ** 2)
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def reset_peak_memory(device: torch.device) -> None:
    """Reset peak memory counter where supported."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device: torch.device) -> float:
    """Return peak allocated memory in MB (CUDA exact; MPS/CPU current snapshot)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return get_memory_mb(device)
