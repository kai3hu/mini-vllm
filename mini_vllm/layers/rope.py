"""Rotary Positional Embedding (RoPE) implemented from scratch (HF Llama/Qwen2 convention)."""

from __future__ import annotations

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dimension in half and return [-x2, x1].

    If x = [x_0, ..., x_{d/2 - 1}, x_{d/2}, ..., x_{d - 1}],
    returns [-x_{d/2}, ..., -x_{d - 1}, x_0, ..., x_{d/2 - 1}].
    This matches HuggingFace's Llama / Qwen2 RoPE pairing convention.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply precomputed cos/sin rotations to Q and K tensors.

    Args:
        q: [B, num_heads, T, head_dim]
        k: [B, num_kv_heads, T, head_dim]
        cos: [B, 1, T, head_dim] or [1, 1, T, head_dim]
        sin: [B, 1, T, head_dim] or [1, 1, T, head_dim]
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """Computes rotary cos/sin tables for arbitrary position_ids.

    inv_freq[i] = 1 / (theta ** (2i / head_dim)), for i in [0, head_dim/2).
    For a token at position m, angle = m * inv_freq.
    Because inner product <RoPE(q, m), RoPE(k, n)> depends only on (m - n),
    RoPE injects relative positional information directly into QK^T attention scores.
    """

    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.rope_theta = rope_theta

        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        # persistent=False so inv_freq is not expected in checkpoint state_dict
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos and sin tensors for the given position_ids.

        Args:
            position_ids: [B, T] integer token positions (e.g., [[0, 1, 2, ...]]).
            dtype: Target dtype matching Q/K activations.

        Returns:
            cos, sin each of shape [B, 1, T, head_dim].
        """
        # Compute angles in fp32 for high-position precision, then cast at the end.
        # inv_freq: [head_dim/2], position_ids: [B, T] -> freqs: [B, T, head_dim/2]
        freqs = torch.einsum("bt,d->btd", position_ids.to(torch.float32), self.inv_freq)
        # Concatenate to [B, T, head_dim] so cos/sin align with rotate_half pairing
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(1).to(dtype)  # [B, 1, T, head_dim]
        sin = emb.sin().unsqueeze(1).to(dtype)  # [B, 1, T, head_dim]
        return cos, sin
