"""Unit, parity, dynamic admission, and preemption tests for Milestone 5 Continuous Batching."""

from __future__ import annotations

import torch
from transformers import AutoTokenizer

from mini_vllm.config import ModelConfig
from mini_vllm.engine import generate_with_kv_cache
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager
from mini_vllm.scheduler import ContinuousBatchingEngine, RequestStatus, run_static_batching_baseline


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=True,
    )


def test_continuous_batching_exact_parity_heterogeneous_requests() -> None:
    """5 variable-length prompts/outputs served via ContinuousBatchingEngine must match single-request generation."""
    torch.manual_seed(42)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()

    prompts = [
        torch.randint(0, cfg.vocab_size, (5,)).tolist(),
        torch.randint(0, cfg.vocab_size, (11,)).tolist(),
        torch.randint(0, cfg.vocab_size, (3,)).tolist(),
        torch.randint(0, cfg.vocab_size, (9,)).tolist(),
        torch.randint(0, cfg.vocab_size, (7,)).tolist(),
    ]
    max_new_list = [4, 14, 2, 10, 6]

    # Reference: run each request independently with contiguous KVCache
    ref_outputs: list[list[int]] = []
    for p, m in zip(prompts, max_new_list):
        inp = torch.tensor([p], dtype=torch.long)
        out, _ = generate_with_kv_cache(model, inp, max_new_tokens=m, stop_on_eos=False)
        ref_outputs.append(out[0, len(p) :].tolist())

    # Continuous Batching with max_num_seqs=3 (forces staggered admission & immediate eviction)
    cache_mgr = PagedKVCacheManager(cfg, num_blocks=40, block_size=4, device="cpu", dtype=torch.float32)
    engine = ContinuousBatchingEngine(model, cache_mgr, max_num_seqs=3, max_tokens_per_step=64)
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)

    finished, metrics = engine.run_until_complete()

    assert len(finished) == 5
    assert cache_mgr.allocator.num_used_blocks == 0, "Physical KV blocks leaked after completion!"
    assert metrics.total_output_tokens == sum(max_new_list)

    for req, ref in zip(finished, ref_outputs):
        assert req.status == RequestStatus.FINISHED
        assert req.generated_ids == ref, f"Req {req.request_id} mismatch: {req.generated_ids} vs {ref}"


def test_continuous_batching_fewer_steps_than_static_batching() -> None:
    """With bimodal lengths [3, 3, 20, 3, 3, 3], Continuous Batching must finish in far fewer steps than Static."""
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()

    prompts = [torch.randint(0, cfg.vocab_size, (6,)).tolist() for _ in range(6)]
    max_new_list = [3, 3, 20, 3, 3, 3]

    # Static batching (BS=3): Batch 1 takes 20 steps (2 short reqs sit idle 17 steps!); Batch 2 takes 3 steps -> 23 steps
    static_reqs, m_static = run_static_batching_baseline(
        model, prompts, max_new_list, batch_size=3, stop_on_eos=False
    )

    # Continuous batching (max_bs=3): Short reqs finish at step 3, reqs 3/4/5 jump in immediately -> 20 steps total!
    cache_mgr = PagedKVCacheManager(cfg, num_blocks=40, block_size=4, device="cpu", dtype=torch.float32)
    engine = ContinuousBatchingEngine(model, cache_mgr, max_num_seqs=3, max_tokens_per_step=128)
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)
    cont_reqs, m_cont = engine.run_until_complete()

    assert m_cont.num_steps < m_static.num_steps
    for r_s, r_c in zip(static_reqs, cont_reqs):
        assert r_s.generated_ids == r_c.generated_ids


def test_preemption_and_recomputation_under_tight_kv_budget() -> None:
    """Tight physical block pool must trigger LIFO preemption & still yield bit-exact outputs."""
    torch.manual_seed(11)
    cfg = _tiny_config()
    model = MiniLLMForCausalLM(cfg).eval()

    # 3 requests, each starts with 4 prompt tokens (1 block) and grows by 10 tokens (total 14 -> 4 blocks each).
    # Total pool = 7 blocks: all 3 can be admitted initially (3 blocks), but as they grow past 8 tokens
    # they require 9 -> 12 blocks > 7, forcing LIFO preemption & transparent recomputation!
    prompts = [torch.randint(0, cfg.vocab_size, (4,)).tolist() for _ in range(3)]
    max_new_list = [10, 10, 10]

    ref_outputs = []
    for p, m in zip(prompts, max_new_list):
        out, _ = generate_with_kv_cache(model, torch.tensor([p]), max_new_tokens=m, stop_on_eos=False)
        ref_outputs.append(out[0, len(p) :].tolist())

    cache_mgr = PagedKVCacheManager(cfg, num_blocks=7, block_size=4, device="cpu", dtype=torch.float32)
    engine = ContinuousBatchingEngine(model, cache_mgr, max_num_seqs=3, max_tokens_per_step=64)
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)

    finished, metrics = engine.run_until_complete()

    assert metrics.num_preemptions >= 1, "Expected at least one preemption under tight 7-block pool!"
    assert cache_mgr.allocator.num_used_blocks == 0
    for req, ref in zip(finished, ref_outputs):
        assert req.generated_ids == ref


def test_real_qwen25_continuous_batching_parity() -> None:
    """Real Qwen2.5-0.5B: 4 diverse prompts served concurrently must match individual KVCache outputs."""
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = MiniLLMForCausalLM.from_pretrained(model_id, device="cpu", dtype=torch.float32)

    texts = [
        "1 + 1 =",
        "What is Continuous Batching in LLM serving?",
        "Name two GPU memory tiers:",
        "Why does Decode phase become memory-bandwidth bound?",
    ]
    prompts = [tokenizer.encode(t) for t in texts]
    max_new_list = [6, 12, 5, 10]

    ref_outputs = []
    for p, m in zip(prompts, max_new_list):
        out, _ = generate_with_kv_cache(model, torch.tensor([p]), max_new_tokens=m, stop_on_eos=False)
        ref_outputs.append(out[0, len(p) :].tolist())

    cache_mgr = PagedKVCacheManager(
        model.config, num_blocks=64, block_size=8, device="cpu", dtype=torch.float32
    )
    engine = ContinuousBatchingEngine(model, cache_mgr, max_num_seqs=2, max_tokens_per_step=256)
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)

    finished, _ = engine.run_until_complete()
    assert cache_mgr.allocator.num_used_blocks == 0
    for req, ref in zip(finished, ref_outputs):
        assert req.generated_ids == ref
