"""Grouped-Query Attention (GQA) implemented from scratch in PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vllm.config import ModelConfig
from mini_vllm.layers.rope import apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast KV heads so they match the number of query heads.

    Args:
        hidden_states: [B, num_kv_heads, S, head_dim]
        n_rep: num_attention_heads // num_kv_heads

    Returns:
        Tensor of shape [B, num_kv_heads * n_rep, S, head_dim].
    """
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE.

    Why GQA matters for LLM Inference (favorite ML Infra interview question!):
    - Standard MHA has num_kv_heads == num_attention_heads -> huge KV cache memory!
    - In Decode phase, loading the KV cache from HBM is the primary memory-bandwidth bottleneck.
    - Qwen2.5-0.5B uses 14 Q heads but only 2 KV heads (7x smaller KV cache!).
    - Llama-3-8B uses 32 Q heads and 8 KV heads (4x smaller KV cache!).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_kv_groups
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        # Note: even in Qwen2 (where Q/K/V have bias), o_proj has NO bias.
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute explicit causal Grouped-Query Attention (no KV cache yet — M1 baseline).

        Args:
            hidden_states: [B, T, H]
            cos, sin: [B, 1, T, head_dim]
            attention_mask: optional additive mask [B, 1, T, S] with 0 for keep and -inf for mask.

        Returns:
            output: [B, T, H]
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 1. Linear projections -> reshape to multi-head layout [B, n_heads, T, head_dim]
        q = self.q_proj(hidden_states).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_states).view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        # 2. Inject relative position information into Q and K via RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 3. Expand K/V heads to match Q heads for grouped dot-product attention
        k_expanded = repeat_kv(k, self.num_kv_groups)  # [B, num_heads, S, head_dim]
        v_expanded = repeat_kv(v, self.num_kv_groups)  # [B, num_heads, S, head_dim]

        # 4. Scaled Dot-Product Attention: softmax((Q @ K^T) / sqrt(d) + mask) @ V
        # Computing explicitly (instead of black-box SDPA) so every tensor shape is transparent.
        attn_scores = torch.matmul(q, k_expanded.transpose(-2, -1)) * self.scale  # [B, n_h, T, S]

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask

        # Softmax in fp32 for numerical stability, then cast back to input dtype
        attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)

        attn_output = torch.matmul(attn_probs, v_expanded)  # [B, n_h, T, head_dim]

        # 5. Merge heads back to [B, T, H] and apply output projection
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        )
        return self.o_proj(attn_output)
