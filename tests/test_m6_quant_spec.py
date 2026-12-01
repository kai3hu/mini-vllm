"""Unit & mathematical correctness tests for Milestone 6 (W8A16/W4A16 + Speculative Decoding)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vllm.config import ModelConfig
from mini_vllm.engine import generate_with_kv_cache
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.quantization import (
    Int4WeightOnlyLinear,
    Int8WeightOnlyLinear,
    measure_model_storage,
    quantize_model_weights,
)
from mini_vllm.speculative import speculative_generate


def _tiny_config(num_layers: int = 2) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=True,
    )


def test_int8_weight_only_linear_compression_and_accuracy() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=True).to(torch.float16)
    q_lin = Int8WeightOnlyLinear.from_linear(lin)

    assert q_lin.qweight.dtype == torch.int8
    # Weight storage: int8 (1 byte) vs fp16 (2 bytes) -> ~2x compression
    orig_bytes = lin.weight.numel() * lin.weight.element_size()
    quant_bytes = q_lin.qweight.numel() * q_lin.qweight.element_size() + q_lin.scale.numel() * q_lin.scale.element_size()
    assert orig_bytes / quant_bytes > 1.9

    x = torch.randn(2, 5, 256, dtype=torch.float16)
    y_ref = lin(x).float()
    y_q = q_lin(x).float()
    cos_sim = F.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()
    assert cos_sim > 0.9995, f"INT8 cosine similarity too low: {cos_sim}"


def test_int4_bitpacked_linear_compression_and_accuracy() -> None:
    torch.manual_seed(1)
    lin = nn.Linear(256, 128, bias=True).to(torch.float16)
    q_lin = Int4WeightOnlyLinear.from_linear(lin, group_size=64)

    # Verify TRUE bit packing: 2 x 4-bit values per uint8 byte -> shape [128, 128]
    assert q_lin.qweight_packed.dtype == torch.uint8
    assert q_lin.qweight_packed.shape == (128, 128)

    orig_bytes = lin.weight.numel() * lin.weight.element_size()
    quant_bytes = (
        q_lin.qweight_packed.numel() * q_lin.qweight_packed.element_size()
        + q_lin.scales.numel() * q_lin.scales.element_size()
    )
    assert orig_bytes / quant_bytes > 3.4, f"Expected >3.4x compression, got {orig_bytes / quant_bytes:.2f}x"

    x = torch.randn(2, 5, 256, dtype=torch.float16)
    y_ref = lin(x).float()
    y_q = q_lin(x).float()
    cos_sim = F.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()
    assert cos_sim > 0.99, f"INT4 cosine similarity too low: {cos_sim}"


def test_quantize_model_weights_reduces_linear_memory() -> None:
    torch.manual_seed(2)
    model = MiniLLMForCausalLM(_tiny_config()).to(torch.float16).eval()
    fp16_mem = measure_model_storage(model)

    m_int8 = quantize_model_weights(model, bits=8)
    int8_mem = measure_model_storage(m_int8)

    m_int4 = quantize_model_weights(model, bits=4, group_size=64)
    int4_mem = measure_model_storage(m_int4)

    assert fp16_mem.linear_mb / int8_mem.linear_mb > 1.9
    assert fp16_mem.linear_mb / int4_mem.linear_mb > 3.4

    # Forward pass works cleanly across all quantized models
    inp = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        assert m_int8(inp).shape == (1, 8, 128)
        assert m_int4(inp).shape == (1, 8, 128)


def test_speculative_decoding_lossless_greedy_parity_with_rejections() -> None:
    """Speculative Decoding with a DIFFERENT Draft model must still be 100% BIT-EXACT with Target!"""
    cfg_t = _tiny_config(num_layers=3)
    cfg_t.tie_word_embeddings = False
    cfg_d = _tiny_config(num_layers=1)
    cfg_d.tie_word_embeddings = False

    torch.manual_seed(10)
    target = MiniLLMForCausalLM(cfg_t).eval()
    torch.manual_seed(20)
    draft = MiniLLMForCausalLM(cfg_d).eval()  # Independent weights -> frequent rejections & rollbacks!

    input_ids = torch.randint(0, 128, (1, 6))
    ref_out, _ = generate_with_kv_cache(target, input_ids, max_new_tokens=20, stop_on_eos=False)
    spec_out, metrics = speculative_generate(
        target_model=target,
        draft_model=draft,
        input_ids=input_ids,
        max_new_tokens=20,
        gamma=4,
        temperature=0.0,
        stop_on_eos=False,
    )

    assert torch.equal(ref_out, spec_out), (
        f"Speculative greedy output diverged from Target!\nRef : {ref_out.tolist()}\nSpec: {spec_out.tolist()}"
    )
    assert metrics.generated_tokens == 20
    # Different random draft should have low acceptance rate, exercising KV cache rollback heavily
    assert metrics.acceptance_rate < 0.5


def test_speculative_decoding_identical_draft_achieves_100pct_acceptance() -> None:
    """When Draft == Target, acceptance rate must be 100% and Target calls drop by ~gamma+1."""
    torch.manual_seed(33)
    target = MiniLLMForCausalLM(_tiny_config(num_layers=2)).eval()
    input_ids = torch.randint(0, 128, (1, 6))

    ref_out, _ = generate_with_kv_cache(target, input_ids, max_new_tokens=21, stop_on_eos=False)
    spec_out, metrics = speculative_generate(
        target_model=target,
        draft_model=target,
        input_ids=input_ids,
        max_new_tokens=21,
        gamma=4,
        temperature=0.0,
        stop_on_eos=False,
    )

    assert torch.equal(ref_out, spec_out)
    assert metrics.acceptance_rate == 1.0
    # 1 prefill (1 tok) + 4 verify rounds * 5 toks/round = 21 tokens in just 5 Target forward calls!
    assert metrics.target_forward_calls == 5
    assert metrics.mean_tokens_per_target_call >= 4.0


def test_speculative_decoding_stochastic_sampling_runs_cleanly() -> None:
    """Stochastic rejection sampling (temperature > 0) produces valid sequence length without NaNs."""
    torch.manual_seed(55)
    target = MiniLLMForCausalLM(_tiny_config(num_layers=2)).eval()
    draft = quantize_model_weights(target, bits=4, group_size=64)
    input_ids = torch.randint(0, 128, (1, 5))

    spec_out, metrics = speculative_generate(
        target_model=target,
        draft_model=draft,
        input_ids=input_ids,
        max_new_tokens=18,
        gamma=3,
        temperature=0.8,
        stop_on_eos=False,
    )
    assert spec_out.shape == (1, 5 + 18)
    assert metrics.generated_tokens == 18
    assert 0.0 <= metrics.acceptance_rate <= 1.0
