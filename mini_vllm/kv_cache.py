"""Pre-allocated contiguous KV Cache for Prefill & Decode (Milestone 3)."""

from __future__ import annotations

import torch

from mini_vllm.config import ModelConfig


class KVCache:
    """Static pre-allocated KV Cache: [num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim].

    Design note (favorite ML Infra interview question!):
    - Why pre-allocate instead of calling `torch.cat([past_k, new_k], dim=2)` every decode step?
      Because `torch.cat` allocates a brand-new GPU buffer and copies the entire growing history
      at every step -> O(N^2) HBM memory traffic and allocator churn!
    - In-place slice assignment into a pre-allocated buffer is O(1) write per step.
    - Trade-off (the exact motivation for Milestone 4 — PagedAttention!):
      If we pre-allocate `max_seq_len=2048` for every request, a request that stops at 64 tokens
      wastes ~97% of its reserved KV cache memory (internal fragmentation).
    """

    def __init__(
        self,
        config: ModelConfig,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.num_layers = config.num_hidden_layers
        self.batch_size = batch_size
        self.num_kv_heads = config.num_key_value_heads
        self.max_seq_len = max_seq_len
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        # Separate K and V contiguous buffers per layer:
        # shape = [num_layers, batch_size, num_kv_heads, max_seq_len, head_dim]
        cache_shape = (
            self.num_layers,
            batch_size,
            self.num_kv_heads,
            max_seq_len,
            self.head_dim,
        )
        self.k_cache = torch.empty(cache_shape, device=self.device, dtype=dtype)
        self.v_cache = torch.empty(cache_shape, device=self.device, dtype=dtype)

        # Number of tokens currently stored (same across all layers after a full forward pass)
        self.seq_len: int = 0

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V tokens into the cache for `layer_idx` and return views up to `end_pos`.

        Args:
            layer_idx: Transformer layer index in [0, num_layers).
            k_new: [B, num_kv_heads, T_new, head_dim]
            v_new: [B, num_kv_heads, T_new, head_dim]

        Returns:
            (k_full, v_full): Zero-copy slice views of shape [B, num_kv_heads, past + T_new, head_dim].
        """
        new_tokens = k_new.shape[2]
        start_pos = self.seq_len
        end_pos = start_pos + new_tokens

        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV Cache overflow: trying to store {end_pos} tokens, "
                f"but max_seq_len={self.max_seq_len}."
            )

        # In-place O(1) write into pre-allocated buffer
        self.k_cache[layer_idx, :, :, start_pos:end_pos, :] = k_new
        self.v_cache[layer_idx, :, :, start_pos:end_pos, :] = v_new

        # Advance logical sequence length once the final layer finishes updating
        if layer_idx == self.num_layers - 1:
            self.seq_len = end_pos

        # Return zero-copy slices covering [0, end_pos)
        return (
            self.k_cache[layer_idx, :, :, :end_pos, :],
            self.v_cache[layer_idx, :, :, :end_pos, :],
        )

    def reset(self) -> None:
        """Logically clear the cache without freeing GPU memory (O(1) reuse)."""
        self.seq_len = 0

    def truncate(self, new_seq_len: int) -> None:
        """O(1) KV Cache rollback used by Speculative Decoding when draft tokens are rejected."""
        if not (0 <= new_seq_len <= self.seq_len):
            raise ValueError(f"Cannot truncate seq_len={self.seq_len} to {new_seq_len}")
        self.seq_len = new_seq_len

    def allocated_memory_mb(self) -> float:
        """Total GPU memory reserved by this static KV cache in MB."""
        total_bytes = (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )
        return total_bytes / (1024 ** 2)

    def utilization(self) -> float:
        """Fraction of reserved KV cache slots actually used (highlights internal fragmentation!)."""
        return self.seq_len / self.max_seq_len if self.max_seq_len > 0 else 0.0
