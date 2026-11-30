"""Fast unit tests for Milestone 1 from-scratch Transformer layers."""

from __future__ import annotations

import torch

from mini_vllm.config import ModelConfig
from mini_vllm.layers import (
    GroupedQueryAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUMLP,
    apply_rotary_pos_emb,
)
from mini_vllm.model import MiniLLMForCausalLM, build_causal_mask


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=True,
        tie_word_embeddings=True,
    )


def test_rmsnorm_unit_rms() -> None:
    norm = RMSNorm(hidden_size=64, eps=1e-6)
    x = torch.randn(2, 5, 64) * 10.0
    y = norm(x)
    assert y.shape == x.shape
    # With default weight=1, RMS of each vector along last dim should be ~1.0
    rms = torch.sqrt(y.pow(2).mean(dim=-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rope_preserves_norm_and_relative_dot_product() -> None:
    head_dim = 16
    rope = RotaryEmbedding(head_dim=head_dim, rope_theta=10000.0)
    q = torch.randn(1, 2, 4, head_dim)
    k = torch.randn(1, 2, 4, head_dim)
    pos = torch.tensor([[0, 1, 2, 3]])
    cos, sin = rope(pos, dtype=q.dtype)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    # Rotation is orthogonal -> Euclidean norms are preserved
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)

    # Relative position invariance: <RoPE(q, m), RoPE(k, n)> == <RoPE(q, m+d), RoPE(k, n+d)>
    pos_shifted = pos + 7
    cos_s, sin_s = rope(pos_shifted, dtype=q.dtype)
    q_s, k_s = apply_rotary_pos_emb(q, k, cos_s, sin_s)
    dot_orig = torch.matmul(q_rot, k_rot.transpose(-2, -1))
    dot_shifted = torch.matmul(q_s, k_s.transpose(-2, -1))
    assert torch.allclose(dot_orig, dot_shifted, atol=1e-4)


def test_gqa_causality() -> None:
    """Changing future tokens must NOT affect attention outputs at earlier positions."""
    torch.manual_seed(0)
    cfg = _tiny_config()
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    x1 = torch.randn(1, 6, cfg.hidden_size)
    x2 = x1.clone()
    x2[:, 4:, :] = torch.randn(1, 2, cfg.hidden_size)  # Perturb tokens 4 and 5

    pos = torch.arange(6).unsqueeze(0)
    cos, sin = rope(pos, dtype=x1.dtype)
    mask = build_causal_mask(query_len=6, past_len=0, device=x1.device, dtype=x1.dtype)

    out1 = attn(x1, cos, sin, attention_mask=mask)
    out2 = attn(x2, cos, sin, attention_mask=mask)

    # Positions 0..3 must be identical; positions 4..5 should differ
    assert torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-6)
    assert not torch.allclose(out1[:, 4:, :], out2[:, 4:, :], atol=1e-3)


def test_swiglu_and_tiny_model_forward() -> None:
    cfg = _tiny_config()
    mlp = SwiGLUMLP(cfg)
    x = torch.randn(2, 5, cfg.hidden_size)
    assert mlp(x).shape == x.shape

    model = MiniLLMForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 7))
    logits = model(input_ids)
    assert logits.shape == (2, 7, cfg.vocab_size)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
