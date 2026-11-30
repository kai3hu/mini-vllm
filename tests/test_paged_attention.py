"""Unit, numerical parity, and non-contiguous block tests for Milestone 4 PagedAttention."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer

from mini_vllm.config import ModelConfig
from mini_vllm.engine import generate_with_kv_cache, generate_with_paged_attention
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import BlockAllocator, PagedKVCacheManager


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=True,
    )


def test_block_allocator_lifecycle_and_oom() -> None:
    alloc = BlockAllocator(num_blocks=4)
    assert alloc.num_free_blocks == 4

    b1 = alloc.allocate(2)
    b2 = alloc.allocate(2)
    assert len(set(b1 + b2)) == 4
    assert alloc.num_free_blocks == 0

    with pytest.raises(MemoryError, match="Out of KV cache blocks"):
        alloc.allocate(1)

    alloc.free(b1)
    assert alloc.num_free_blocks == 2
    b3 = alloc.allocate(2)
    assert set(b3) == set(b1)

    # Double-free must raise
    alloc.free(b3)
    with pytest.raises(ValueError, match="Double-free"):
        alloc.free(b3)


def test_paged_attention_parity_with_scrambled_noncontiguous_blocks() -> None:
    """Verify exact logit parity even when physical blocks are heavily fragmented & out-of-order."""
    torch.manual_seed(123)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()

    # Intentionally scramble physical block pool so logical blocks map to non-contiguous physical IDs
    cache_mgr = PagedKVCacheManager(
        config=cfg, num_blocks=12, block_size=4, device="cpu", dtype=torch.float32
    )
    # Drain the pool, then recycle blocks in scrambled, non-contiguous order
    all_blocks = cache_mgr.allocator.allocate(12)
    cache_mgr.allocator.free([all_blocks[9], all_blocks[2], all_blocks[7], all_blocks[0], all_blocks[11]])

    # Sequence of length 15 -> spans 4 physical blocks (4 + 4 + 4 + 3 tokens, 1 tail slot unused)
    full_ids = torch.randint(0, cfg.vocab_size, (1, 15))

    with torch.no_grad():
        naive_logits = model(full_ids)  # [1, 15, V]

        # Prefill 9 tokens, then decode 6 tokens one-by-one using PagedAttention
        ctx_pre = cache_mgr.prepare_step(seq_ids=[1], query_lens=[9])
        logits_parts = [model(full_ids[:, :9], paged_ctx=ctx_pre)]
        for pos in range(9, 15):
            ctx_dec = cache_mgr.prepare_step(seq_ids=[1], query_lens=[1])
            logits_parts.append(model(full_ids[:, pos : pos + 1], paged_ctx=ctx_dec))

        paged_logits = torch.cat(logits_parts, dim=1)

    # Confirm physical blocks were indeed non-contiguous
    phys_table = cache_mgr.block_tables[1]
    assert len(phys_table) == 4
    assert phys_table != sorted(phys_table) or any(
        phys_table[i + 1] - phys_table[i] != 1 for i in range(len(phys_table) - 1)
    )

    max_diff = (naive_logits - paged_logits).abs().max().item()
    assert max_diff < 5e-5, f"PagedAttention diverged from naive forward: max_diff={max_diff}"

    # Verify clean block recycling
    cache_mgr.free_sequence(1)
    assert 1 not in cache_mgr.block_tables


def test_paged_attention_heterogeneous_mixed_prefill_and_decode_batch() -> None:
    """Pack a Prefill sequence + a Decode sequence of DIFFERENT lengths in ONE forward pass!"""
    torch.manual_seed(99)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()
    cache_mgr = PagedKVCacheManager(
        config=cfg, num_blocks=16, block_size=4, device="cpu", dtype=torch.float32
    )

    seq_a = torch.randint(0, cfg.vocab_size, (1, 11))  # Will prefill 10, then decode token 10
    seq_b = torch.randint(0, cfg.vocab_size, (1, 7))   # Will prefill all 7 alongside seq_a's decode!

    with torch.no_grad():
        ref_a = model(seq_a)[:, -1, :]  # [1, V]
        ref_b = model(seq_b)[:, -1, :]  # [1, V]

        # Step 1: Prefill seq_a[:10]
        ctx1 = cache_mgr.prepare_step(seq_ids=[100], query_lens=[10])
        _ = model(seq_a[:, :10], paged_ctx=ctx1, last_token_only=True)

        # Step 2: Mixed batch! Decode seq_a[10:11] (q_len=1) + Prefill seq_b[:7] (q_len=7)
        packed_ids = torch.cat([seq_a[:, 10:11], seq_b], dim=1)  # [1, 8]
        ctx2 = cache_mgr.prepare_step(seq_ids=[100, 200], query_lens=[1, 7])
        mixed_logits = model(packed_ids, paged_ctx=ctx2, last_token_only=True)  # [2, 1, V]

    assert mixed_logits.shape == (2, 1, cfg.vocab_size)
    assert torch.allclose(mixed_logits[0, 0], ref_a[0], atol=5e-5)
    assert torch.allclose(mixed_logits[1, 0], ref_b[0], atol=5e-5)

    # Free seq_a and confirm its 3 blocks are immediately reusable
    free_before = cache_mgr.allocator.num_free_blocks
    cache_mgr.free_sequence(100)
    assert cache_mgr.allocator.num_free_blocks == free_before + 3


def test_real_qwen25_paged_vs_contiguous_exact_parity() -> None:
    """Real Qwen2.5-0.5B generation with PagedAttention must match contiguous KVCache identically."""
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = MiniLLMForCausalLM.from_pretrained(model_id, device="cpu", dtype=torch.float32)

    input_ids = tokenizer(
        "PagedAttention eliminates KV cache memory fragmentation by", return_tensors="pt"
    )["input_ids"]

    contig_out, _ = generate_with_kv_cache(model, input_ids, max_new_tokens=20, stop_on_eos=False)
    paged_out, _ = generate_with_paged_attention(
        model, input_ids, max_new_tokens=20, block_size=8, stop_on_eos=False
    )
    assert torch.equal(contig_out, paged_out), (
        f"Mismatch!\nContig: {contig_out.tolist()}\nPaged : {paged_out.tolist()}"
    )
