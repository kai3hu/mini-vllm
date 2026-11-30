"""Model configuration compatible with HuggingFace Qwen2 / Qwen2.5 and Llama-3 configs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    """Hyperparameters for a modern Decoder-only Transformer (Qwen2 / Llama family)."""

    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = True  # Qwen2 uses bias on Q/K/V projections; Llama-3 uses False
    tie_word_embeddings: bool = True
    bos_token_id: int | None = 151643
    eos_token_id: int = 151645
    model_type: str = "qwen2"

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        """How many query heads share a single KV head in GQA."""
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_hf_json(cls, config_path: str | Path) -> "ModelConfig":
        """Load ModelConfig from a HuggingFace config.json file."""
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        model_type = raw.get("model_type", "qwen2")
        # Qwen2 always has bias on q_proj, k_proj, v_proj (and no bias on o_proj).
        # Llama has attention_bias=False by default.
        default_attn_bias = model_type == "qwen2"

        eos = raw.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = eos[0]

        # Handle rope_theta stored either at top level or inside rope_parameters
        rope_theta = raw.get("rope_theta")
        if rope_theta is None and isinstance(raw.get("rope_parameters"), dict):
            rope_theta = raw["rope_parameters"].get("rope_theta", 10000.0)
        if rope_theta is None:
            rope_theta = 10000.0

        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw.get("num_key_value_heads", raw["num_attention_heads"]),
            max_position_embeddings=raw.get("max_position_embeddings", 32768),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            attention_bias=raw.get("attention_bias", default_attn_bias),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            bos_token_id=raw.get("bos_token_id"),
            eos_token_id=eos,
            model_type=model_type,
        )

    def estimate_weight_memory_mb(self, dtype_bytes: int = 2) -> float:
        """Back-of-the-envelope estimate of model parameter memory (interview staple!)."""
        h = self.hidden_size
        i = self.intermediate_size
        kv_dim = self.num_key_value_heads * self.head_dim

        embed_params = self.vocab_size * h
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * h
        # Per layer: Q (h*h) + K (h*kv) + V (h*kv) + O (h*h) + MLP gate/up/down (3*h*i) + 2 norms (2*h)
        per_layer_params = (2 * h * h) + (2 * h * kv_dim) + (3 * h * i) + (2 * h)
        total_params = embed_params + lm_head_params + self.num_hidden_layers * per_layer_params + h
        return total_params * dtype_bytes / (1024 ** 2)

    def estimate_kv_cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Exact KV cache bytes consumed by 1 token across all layers: 2 * L * n_kv * head_dim * bytes."""
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * dtype_bytes
