"""PagedAttention KV Cache Manager (Milestone 4).

Models GPU KV-cache memory like OS Virtual Memory:
  - Physical memory is divided into fixed-size blocks (`block_size` tokens each, e.g. 16).
  - Each sequence owns a `block_table: list[int]` mapping logical block i -> physical block ID.
  - Physical blocks are allocated on demand as a sequence grows and immediately returned to the
    free list when the sequence finishes -> zero external fragmentation, bounded internal
    fragmentation (at most `block_size - 1` tokens per sequence, i.e. < 4% on average!).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch

from mini_vllm.config import ModelConfig


class BlockAllocator:
    """O(1) physical KV-block allocator (analogous to an OS free page frame list)."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.num_blocks = num_blocks
        self._free_blocks: deque[int] = deque(range(num_blocks))
        self._ref_counts: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_blocks)

    def can_allocate(self, count: int) -> bool:
        return len(self._free_blocks) >= count

    def allocate(self, count: int = 1) -> list[int]:
        """Allocate `count` physical block IDs in O(count) time."""
        if count == 0:
            return []
        if not self.can_allocate(count):
            raise MemoryError(
                f"Out of KV cache blocks: requested {count}, available {len(self._free_blocks)}"
            )
        allocated = [self._free_blocks.popleft() for _ in range(count)]
        for bid in allocated:
            self._ref_counts[bid] = 1
        return allocated

    def free(self, block_ids: list[int]) -> None:
        """Decrement reference counts and recycle physical blocks whose ref_count reaches 0."""
        for bid in block_ids:
            ref = self._ref_counts.get(bid, 0)
            if ref <= 0:
                raise ValueError(f"Double-free or invalid block_id={bid}")
            if ref == 1:
                del self._ref_counts[bid]
                self._free_blocks.append(bid)
            else:
                self._ref_counts[bid] = ref - 1


@dataclass
class PagedAttentionContext:
    """Per-forward-step metadata passed to Attention layers during PagedAttention execution.

    Supports BOTH single-sequence and variable-length multi-sequence batches (directly reused
    by Milestone 5's Continuous Batching Scheduler!).
    """

    cache_manager: "PagedKVCacheManager"
    seq_ids: list[int]
    query_lens: list[int]          # Number of new tokens for each sequence in this step
    past_lens: list[int]           # Number of tokens already cached BEFORE this step
    slot_mapping: torch.Tensor     # [total_new_tokens] flat physical slot = block_id * block_size + offset


class PagedKVCacheManager:
    """Manages the physical GPU KV block pool and per-sequence logical-to-physical block tables.

    Physical pool layout:
        k_pool: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        v_pool: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]

    Why `[num_blocks, block_size, num_kv_heads, head_dim]`?
    - Flattening `(num_blocks, block_size)` gives `[total_slots, num_kv_heads, head_dim]`.
    - Writing ALL new tokens across an entire variable-length batch takes a SINGLE vectorized
      GPU scatter: `k_pool[layer].view(-1, n_kv, d)[slot_mapping] = k_new_flat`!
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        self.allocator = BlockAllocator(num_blocks)
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

        pool_shape = (
            self.num_layers,
            self.num_blocks,
            self.block_size,
            self.num_kv_heads,
            self.head_dim,
        )
        self.k_pool = torch.empty(pool_shape, device=self.device, dtype=dtype)
        self.v_pool = torch.empty(pool_shape, device=self.device, dtype=dtype)

    @classmethod
    def from_memory_budget_mb(
        cls,
        config: ModelConfig,
        budget_mb: float,
        block_size: int = 16,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "PagedKVCacheManager":
        """Compute how many physical blocks fit in `budget_mb` of GPU memory and allocate pool."""
        dtype_bytes = torch.tensor([], dtype=dtype).element_size()
        bytes_per_token = config.estimate_kv_cache_bytes_per_token(dtype_bytes)
        bytes_per_block = bytes_per_token * block_size
        num_blocks = max(1, int((budget_mb * 1024 ** 2) // bytes_per_block))
        return cls(
            config=config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=device,
            dtype=dtype,
        )

    def has_sequence(self, seq_id: int) -> bool:
        return seq_id in self.block_tables

    def num_blocks_needed(self, seq_id: int, num_new_tokens: int) -> int:
        """How many additional physical blocks are required to append `num_new_tokens`."""
        cur_len = self.seq_lens.get(seq_id, 0)
        cur_blocks = len(self.block_tables.get(seq_id, []))
        total_blocks = math.ceil((cur_len + num_new_tokens) / self.block_size)
        return max(0, total_blocks - cur_blocks)

    def can_append_batch(self, seq_ids: list[int], query_lens: list[int]) -> bool:
        """Check atomically whether enough free blocks exist for every sequence in a step."""
        total_needed = sum(
            self.num_blocks_needed(sid, qlen) for sid, qlen in zip(seq_ids, query_lens)
        )
        return self.allocator.can_allocate(total_needed)

    def prepare_step(
        self,
        seq_ids: list[int],
        query_lens: list[int],
    ) -> PagedAttentionContext:
        """Allocate on-demand physical blocks and build the flat `slot_mapping` for this forward step."""
        if not self.can_append_batch(seq_ids, query_lens):
            raise MemoryError("Insufficient free physical KV blocks for batch step.")

        past_lens: list[int] = []
        slots: list[int] = []

        for seq_id, q_len in zip(seq_ids, query_lens):
            if seq_id not in self.block_tables:
                self.block_tables[seq_id] = []
                self.seq_lens[seq_id] = 0

            past_len = self.seq_lens[seq_id]
            past_lens.append(past_len)

            need = self.num_blocks_needed(seq_id, q_len)
            if need > 0:
                self.block_tables[seq_id].extend(self.allocator.allocate(need))

            table = self.block_tables[seq_id]
            for pos in range(past_len, past_len + q_len):
                logical_blk = pos // self.block_size
                offset = pos % self.block_size
                phys_blk = table[logical_blk]
                slots.append(phys_blk * self.block_size + offset)

        slot_mapping = torch.tensor(slots, device=self.device, dtype=torch.long)
        return PagedAttentionContext(
            cache_manager=self,
            seq_ids=list(seq_ids),
            query_lens=list(query_lens),
            past_lens=past_lens,
            slot_mapping=slot_mapping,
        )

    def commit_step(self, ctx: PagedAttentionContext) -> None:
        """Advance stored sequence lengths after all Transformer layers finish writing KV."""
        for seq_id, q_len in zip(ctx.seq_ids, ctx.query_lens):
            self.seq_lens[seq_id] += q_len

    def write_kv(
        self,
        layer_idx: int,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Vectorized O(1) scatter of new K/V tokens into their assigned physical slots.

        Args:
            layer_idx: Layer index in [0, num_layers).
            k_flat: [total_new_tokens, num_kv_heads, head_dim]
            v_flat: [total_new_tokens, num_kv_heads, head_dim]
            slot_mapping: [total_new_tokens] physical slot indices.
        """
        k_slots = self.k_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        v_slots = self.v_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        k_slots[slot_mapping] = k_flat
        v_slots[slot_mapping] = v_flat

    def get_sequence_kv_blocks(
        self,
        layer_idx: int,
        seq_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch non-contiguous physical K/V blocks for `seq_id`.

        Returns:
            k_blocks, v_blocks: each of shape [num_seq_blocks, block_size, num_kv_heads, head_dim]
        """
        block_ids = self.block_tables[seq_id]
        idx = torch.tensor(block_ids, device=self.device, dtype=torch.long)
        return self.k_pool[layer_idx].index_select(0, idx), self.v_pool[layer_idx].index_select(0, idx)

    def free_sequence(self, seq_id: int) -> None:
        """Release all physical blocks held by `seq_id` back to the free pool."""
        block_ids = self.block_tables.pop(seq_id, None)
        self.seq_lens.pop(seq_id, None)
        if block_ids:
            self.allocator.free(block_ids)

    def pool_memory_mb(self) -> float:
        """Total GPU memory owned by the entire physical block pool."""
        total_bytes = (
            self.k_pool.numel() * self.k_pool.element_size()
            + self.v_pool.numel() * self.v_pool.element_size()
        )
        return total_bytes / (1024 ** 2)

    def active_tokens(self) -> int:
        return sum(self.seq_lens.values())

    def allocated_slots(self) -> int:
        return self.allocator.num_used_blocks * self.block_size

    def internal_utilization(self) -> float:
        """Ratio of actual stored tokens to allocated block slots (measures internal fragmentation)."""
        slots = self.allocated_slots()
        return self.active_tokens() / slots if slots > 0 else 0.0

    def pool_utilization(self) -> float:
        """Ratio of used physical blocks to total physical blocks in the pool."""
        return self.allocator.num_used_blocks / self.num_blocks
