"""From-scratch Qwen2 / Llama Causal Language Model with direct safetensors loading & KV Cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open

from mini_vllm.config import ModelConfig
from mini_vllm.layers import (
    GroupedQueryAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUMLP,
)

if TYPE_CHECKING:
    from mini_vllm.kv_cache import KVCache


def build_causal_mask(
    query_len: int,
    past_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Create an additive causal mask of shape [1, 1, query_len, past_len + query_len].

    - Decode step (`query_len == 1`): the single new token attends to ALL `past_len + 1` tokens,
      so no masking is needed (returns None, saving an elementwise GPU kernel launch!).
    - Prefill (`past_len == 0, query_len > 1`): standard upper-triangular `-inf` mask.
    - Chunked prefill (`past_len > 0, query_len > 1`): all `past_len` prefix columns are 0.0,
      followed by an upper-triangular causal block for the new `query_len` tokens.
    """
    if query_len == 1:
        return None

    causal_block = torch.full((query_len, query_len), float("-inf"), device=device, dtype=dtype)
    causal_block = torch.triu(causal_block, diagonal=1)

    if past_len > 0:
        past_zeros = torch.zeros((query_len, past_len), device=device, dtype=dtype)
        mask = torch.cat([past_zeros, causal_block], dim=-1)
    else:
        mask = causal_block

    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, past + T]


class DecoderLayer(nn.Module):
    """Pre-Norm Transformer Decoder Block: RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        # Pre-Norm Attention + Residual Connection
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        hidden_states = residual + hidden_states

        # Pre-Norm SwiGLU MLP + Residual Connection
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class TransformerBackbone(nn.Module):
    """Token embeddings + N DecoderLayers + final RMSNorm (matches HF `model.*` prefix)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        # input_ids: [B, T]  (Prefill: T=prompt_len; Decode: T=1)
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        hidden_states = self.embed_tokens(input_ids)  # [B, T, H]

        if position_ids is None:
            position_ids = (
                torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        cos, sin = self.rotary_emb(position_ids=position_ids, dtype=hidden_states.dtype)
        causal_mask = build_causal_mask(
            query_len=seq_len,
            past_len=past_len,
            device=device,
            dtype=hidden_states.dtype,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=causal_mask,
                kv_cache=kv_cache,
            )

        return self.norm(hidden_states)  # [B, T, H]


class MiniLLMForCausalLM(nn.Module):
    """Full Causal LM built from scratch, weight-compatible with Qwen2.5 & Llama-3 checkpoints."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = TransformerBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Run forward pass and return next-token logits.

        Args:
            input_ids: [B, T]
            position_ids: optional [B, T]
            kv_cache: optional pre-allocated KVCache
            last_token_only: If True, only project the final hidden state [B, 1, H] through
                `lm_head` -> saves huge memory & compute during Prefill (vocab_size=151,936!).
        """
        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
        )
        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]  # [B, 1, H]
        logits = self.lm_head(hidden_states)  # [B, 1 or T, vocab_size]
        return logits

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "MiniLLMForCausalLM":
        """Download (if needed) and load safetensors weights directly into our from-scratch model."""
        local_dir = Path(model_id_or_path)
        if not local_dir.exists():
            local_dir = Path(
                snapshot_download(
                    repo_id=str(model_id_or_path),
                    allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
                )
            )

        config = ModelConfig.from_hf_json(local_dir / "config.json")
        # Instantiate model in target dtype to avoid allocating double memory on large models
        model = cls(config).to(dtype=dtype)

        # Discover either sharded or single-file safetensors weights
        index_path = local_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shard_files = sorted({local_dir / fname for fname in weight_map.values()})
        else:
            shard_files = sorted(local_dir.glob("*.safetensors"))
            if not shard_files:
                raise FileNotFoundError(f"No .safetensors files found in {local_dir}")

        state_dict: dict[str, torch.Tensor] = {}
        for shard_path in shard_files:
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key).to(dtype=dtype)

        if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        assert not missing and not unexpected, (
            f"Weight mismatch! missing={missing}, unexpected={unexpected}"
        )

        # Re-tie weights after load_state_dict so lm_head and embed_tokens share storage
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

        model = model.to(device=device)
        model.eval()
        return model
