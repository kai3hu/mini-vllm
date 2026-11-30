"""Unit and parity tests verifying Milestone 3 KV Cache correctness."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer

from mini_vllm.config import ModelConfig
from mini_vllm.engine import generate_naive, generate_with_kv_cache
from mini_vllm.kv_cache import KVCache
from mini_vllm.model import MiniLLMForCausalLM


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=True,
    )


def test_kv_cache_exact_logit_parity_batched() -> None:
    """Step-by-step cached logits must match full naive forward logits for batch_size > 1."""
    torch.manual_seed(42)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()

    batch_size = 2
    prompt_len = 5
    decode_steps = 4
    full_ids = torch.randint(0, cfg.vocab_size, (batch_size, prompt_len + decode_steps))

    # 1. Full sequence forward without cache
    with torch.no_grad():
        naive_logits = model(full_ids)  # [B, 9, V]

    # 2. Prefill first 5 tokens, then decode 1 token at a time using KVCache
    kv_cache = KVCache(cfg, batch_size=batch_size, max_seq_len=16, device="cpu", dtype=torch.float32)
    cached_logits_list = []
    with torch.no_grad():
        prefill_logits = model(full_ids[:, :prompt_len], kv_cache=kv_cache)
        cached_logits_list.append(prefill_logits)
        assert kv_cache.seq_len == prompt_len

        for t in range(prompt_len, prompt_len + decode_steps):
            step_logits = model(full_ids[:, t : t + 1], kv_cache=kv_cache)
            cached_logits_list.append(step_logits)

    cached_logits = torch.cat(cached_logits_list, dim=1)
    assert kv_cache.seq_len == prompt_len + decode_steps
    max_diff = (naive_logits - cached_logits).abs().max().item()
    assert max_diff < 5e-5, f"KV Cache logits diverged from naive forward: max_diff={max_diff}"


def test_chunked_prefill_parity() -> None:
    """Feeding a prompt in two chunks into KVCache must match single-shot prefill."""
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 10))

    with torch.no_grad():
        full_logits = model(input_ids)

        kv_cache = KVCache(cfg, batch_size=1, max_seq_len=16, device="cpu", dtype=torch.float32)
        chunk1 = model(input_ids[:, :4], kv_cache=kv_cache)
        chunk2 = model(input_ids[:, 4:], kv_cache=kv_cache)
        chunked_logits = torch.cat([chunk1, chunk2], dim=1)

    assert torch.allclose(full_logits, chunked_logits, atol=1e-5)


def test_kv_cache_overflow_raises() -> None:
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()
    kv_cache = KVCache(cfg, batch_size=1, max_seq_len=4, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="KV Cache overflow"):
        with torch.no_grad():
            model(torch.randint(0, cfg.vocab_size, (1, 5)), kv_cache=kv_cache)


def test_real_qwen25_greedy_generation_parity() -> None:
    """Naive vs KV-Cache greedy decoding on real Qwen2.5-0.5B must produce IDENTICAL tokens."""
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = MiniLLMForCausalLM.from_pretrained(model_id, device="cpu", dtype=torch.float32)

    input_ids = tokenizer("The key benefit of KV Cache in LLM inference is", return_tensors="pt")[
        "input_ids"
    ]
    naive_out, _ = generate_naive(model, input_ids, max_new_tokens=16, stop_on_eos=False)
    cached_out, _ = generate_with_kv_cache(model, input_ids, max_new_tokens=16, stop_on_eos=False)

    assert torch.equal(naive_out, cached_out), (
        f"Token mismatch!\nNaive : {naive_out.tolist()}\nCached: {cached_out.tolist()}"
    )
