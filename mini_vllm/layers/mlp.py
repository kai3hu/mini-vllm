"""SwiGLU Feed-Forward Network (MLP) used in Llama and Qwen2/2.5."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vllm.config import ModelConfig


class SwiGLUMLP(nn.Module):
    """SwiGLU MLP: down_proj(SiLU(gate_proj(x)) * up_proj(x)).

    Note on parameters & FLOPs:
    - Unlike classic Transformer FFN (2 matrices: W1, W2 with 4*H intermediate),
      SwiGLU has 3 projection matrices (gate, up, down) and typically uses
      intermediate_size ~= (8/3)*H (or custom rounded multiple of 128/256 for Tensor Cores).
    - No bias terms on linear projections.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H] -> gate & up: [B, T, I] -> out: [B, T, H]
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
