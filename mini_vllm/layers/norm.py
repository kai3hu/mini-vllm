"""Root Mean Square Layer Normalization (RMSNorm) implemented from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight.

    Why modern LLMs (Llama, Qwen, Gemma, DeepSeek) prefer RMSNorm over LayerNorm:
    - Drops mean-centering (no beta shift parameter, one fewer reduction pass over HBM).
    - Empirically matches LayerNorm quality while being faster (fewer memory reads/writes).
    - Always computes variance in fp32 to avoid fp16 overflow/underflow on large activations.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)  # [B, T, 1]
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)  # [B, T, H]
        return self.weight * x_normed.to(input_dtype)
