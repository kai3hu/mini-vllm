"""Grouped-Query Attention (GQA) supporting Naive (M1), Contiguous KV Cache (M3), and PagedAttention (M4)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vllm.config import ModelConfig
from mini_vllm.layers.rope import apply_rotary_pos_emb

if TYPE_CHECKING:
    from mini_vllm.kv_cache import KVCache
    from mini_vllm.paged_cache import PagedAttentionContext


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


def repeat_kv_blocks(kv_blocks: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast KV heads inside fetched physical blocks.

    Args:
        kv_blocks: [num_seq_blocks, block_size, num_kv_heads, head_dim]
        n_rep: num_attention_heads // num_kv_heads

    Returns:
        Tensor of shape [num_seq_blocks, block_size, num_heads, head_dim].
    """
    if n_rep == 1:
        return kv_blocks
    num_blocks, block_size, num_kv_heads, head_dim = kv_blocks.shape
    expanded = kv_blocks[:, :, :, None, :].expand(
        num_blocks, block_size, num_kv_heads, n_rep, head_dim
    )
    return expanded.reshape(num_blocks, block_size, num_kv_heads * n_rep, head_dim)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE, Contiguous KV Cache, and PagedAttention."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_kv_groups
        self.scale = 1.0 / math.sqrt(self.head_dim)
        # Optional fused FlashAttention / cuDNN SDPA fast path (off by default for eager teaching parity)
        self.use_sdpa: bool = False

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

    def _paged_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        paged_ctx: PagedAttentionContext,
    ) -> torch.Tensor:
        """Compute exact block-wise PagedAttention over non-contiguous physical KV blocks.

        Args:
            q: [1, num_heads, total_tokens, head_dim]   (packed across all sequences in batch)
            k: [1, num_kv_heads, total_tokens, head_dim]
            v: [1, num_kv_heads, total_tokens, head_dim]
            paged_ctx: Metadata mapping packed tokens -> physical KV blocks.

        Returns:
            output: [1, total_tokens, hidden_size]
        """
        cm = paged_ctx.cache_manager
        block_size = cm.block_size
        device = q.device
        dtype = q.dtype

        # 1. Single vectorized scatter write into the physical KV block pool:
        #    [1, n_kv, total_tokens, d] -> [total_tokens, n_kv, d]
        k_flat = k.squeeze(0).transpose(0, 1).contiguous()
        v_flat = v.squeeze(0).transpose(0, 1).contiguous()
        cm.write_kv(self.layer_idx, k_flat, v_flat, paged_ctx.slot_mapping)

        # 2. Compute block-wise attention for each sequence directly over its physical blocks
        q_packed = q.squeeze(0)  # [num_heads, total_tokens, head_dim]
        seq_outputs: list[torch.Tensor] = []
        token_offset = 0

        for seq_id, q_len, past_len in zip(
            paged_ctx.seq_ids, paged_ctx.query_lens, paged_ctx.past_lens
        ):
            q_seq = q_packed[:, token_offset : token_offset + q_len, :]  # [n_h, q_len, d]
            token_offset += q_len
            total_len = past_len + q_len

            # Fetch ONLY this sequence's non-contiguous physical blocks:
            # shape = [num_seq_blocks, block_size, n_kv, d]
            k_blocks, v_blocks = cm.get_sequence_kv_blocks(self.layer_idx, seq_id)
            num_seq_blocks = k_blocks.shape[0]
            padded_len = num_seq_blocks * block_size

            if self.use_sdpa:
                # Fused Flash/cuDNN SDPA directly over sliced physical blocks without materializing [n_h, q, S]
                k_kv = k_blocks.permute(2, 0, 1, 3).reshape(
                    self.num_kv_heads, padded_len, self.head_dim
                )[:, :total_len, :].unsqueeze(0)  # [1, n_kv, total_len, d]
                v_kv = v_blocks.permute(2, 0, 1, 3).reshape(
                    self.num_kv_heads, padded_len, self.head_dim
                )[:, :total_len, :].unsqueeze(0)
                q_4d = q_seq.unsqueeze(0)  # [1, n_h, q_len, d]
                if q_len == 1:
                    attn_4d = F.scaled_dot_product_attention(
                        q_4d, k_kv, v_kv, is_causal=False, enable_gqa=(self.num_kv_groups > 1)
                    )
                elif past_len == 0:
                    attn_4d = F.scaled_dot_product_attention(
                        q_4d, k_kv, v_kv, is_causal=True, enable_gqa=(self.num_kv_groups > 1)
                    )
                else:
                    key_positions = torch.arange(total_len, device=device)
                    query_positions = torch.arange(past_len, total_len, device=device)
                    bool_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
                    attn_4d = F.scaled_dot_product_attention(
                        q_4d,
                        k_kv,
                        v_kv,
                        attn_mask=bool_mask,
                        enable_gqa=(self.num_kv_groups > 1),
                    )
                out_seq = (
                    attn_4d.squeeze(0).transpose(0, 1).contiguous().view(q_len, self.hidden_size)
                )
            else:
                # Expand GQA KV heads -> [num_seq_blocks, block_size, n_h, d]
                k_blocks_exp = repeat_kv_blocks(k_blocks, self.num_kv_groups)
                v_blocks_exp = repeat_kv_blocks(v_blocks, self.num_kv_groups)

                # Reshape blocks and slice strictly to valid `total_len` slots:
                # avoids touching unused tail slots (immune to NaN * 0.0) and skips wasted tail FLOPs.
                k_phys = k_blocks_exp.permute(2, 0, 1, 3).reshape(
                    self.num_heads, padded_len, self.head_dim
                )[:, :total_len, :]
                v_phys = v_blocks_exp.permute(2, 0, 1, 3).reshape(
                    self.num_heads, padded_len, self.head_dim
                )[:, :total_len, :]

                # Attention scores over valid physical block slots: [n_h, q_len, total_len]
                scores = torch.matmul(q_seq, k_phys.transpose(-2, -1)) * self.scale

                # Causal mask needed only when q_len > 1 (prefill / chunked prefill)
                if q_len > 1:
                    key_positions = torch.arange(total_len, device=device)  # [total_len]
                    query_positions = torch.arange(past_len, total_len, device=device)  # [q_len]
                    invalid_mask = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
                    scores = scores.masked_fill(invalid_mask.unsqueeze(0), float("-inf"))

                # Softmax across all physical block slots in fp32 for stability
                probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)

                # Weighted sum of physical V blocks: [n_h, q_len, d] -> [q_len, hidden_size]
                out_seq = (
                    torch.matmul(probs, v_phys)
                    .transpose(0, 1)
                    .contiguous()
                    .view(q_len, self.hidden_size)
                )
            seq_outputs.append(out_seq)

        # Concatenate packed outputs back to [1, total_tokens, hidden_size]
        return torch.cat(seq_outputs, dim=0).unsqueeze(0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        paged_ctx: PagedAttentionContext | None = None,
    ) -> torch.Tensor:
        """Compute causal Grouped-Query Attention (Naive / Contiguous KV Cache / PagedAttention)."""
        batch_size, seq_len, _ = hidden_states.shape

        # 1. Project Q, K, V only for the NEW tokens -> [B, n_heads, T, head_dim]
        q = self.q_proj(hidden_states).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_states).view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        # 2. Apply RoPE to the NEW tokens BEFORE caching K
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 3a. Milestone 4 path: PagedAttention (non-contiguous physical blocks, packed batch)
        if paged_ctx is not None:
            assert batch_size == 1, "PagedAttention expects packed input shape [1, total_tokens, H]"
            attn_output = self._paged_attention(q, k, v, paged_ctx)
            return self.o_proj(attn_output)

        # 3b. Milestone 1 / Milestone 3 path: Naive or Contiguous static KV Cache
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        if self.use_sdpa:
            # Fused Flash/cuDNN SDPA with native GQA (skips materializing repeat_kv in HBM!)
            if attention_mask is None:
                attn_output = F.scaled_dot_product_attention(
                    q, k, v, is_causal=False, enable_gqa=(self.num_kv_groups > 1)
                )
            elif q.shape[2] == k.shape[2]:
                attn_output = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=(self.num_kv_groups > 1)
                )
            else:
                attn_output = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, enable_gqa=(self.num_kv_groups > 1)
                )
        else:
            k_expanded = repeat_kv(k, self.num_kv_groups)  # [B, num_heads, S, head_dim]
            v_expanded = repeat_kv(v, self.num_kv_groups)  # [B, num_heads, S, head_dim]

            attn_scores = torch.matmul(q, k_expanded.transpose(-2, -1)) * self.scale
            if attention_mask is not None:
                attn_scores = attn_scores + attention_mask

            attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_output = torch.matmul(attn_probs, v_expanded)  # [B, n_h, T, head_dim]

        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        )
        return self.o_proj(attn_output)
