"""From-scratch Qwen2 / Llama Causal LM supporting Naive, Contiguous KV Cache, and PagedAttention."""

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
    from mini_vllm.paged_cache import PagedAttentionContext


def build_causal_mask(
    query_len: int,
    past_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Create an additive causal mask of shape [1, 1, query_len, past_len + query_len]."""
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


def build_packed_position_ids(
    paged_ctx: PagedAttentionContext,
    device: torch.device,
) -> torch.Tensor:
    """Build packed [1, total_new_tokens] position_ids matching each sequence's offset."""
    pos_chunks = [
        torch.arange(past, past + q_len, device=device, dtype=torch.long)
        for past, q_len in zip(paged_ctx.past_lens, paged_ctx.query_lens)
    ]
    return torch.cat(pos_chunks, dim=0).unsqueeze(0)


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
        paged_ctx: PagedAttentionContext | None = None,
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
            paged_ctx=paged_ctx,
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
        paged_ctx: PagedAttentionContext | None = None,
    ) -> torch.Tensor:
        if kv_cache is not None and paged_ctx is not None:
            raise ValueError("Pass either kv_cache or paged_ctx, not both.")

        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        hidden_states = self.embed_tokens(input_ids)  # [B, T, H]

        if paged_ctx is not None:
            if position_ids is None:
                position_ids = build_packed_position_ids(paged_ctx, device=device)
            causal_mask = None  # Handled per-sequence inside PagedAttention
        else:
            past_len = kv_cache.seq_len if kv_cache is not None else 0
            if position_ids is None:
                position_ids = (
                    torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )
            causal_mask = build_causal_mask(
                query_len=seq_len,
                past_len=past_len,
                device=device,
                dtype=hidden_states.dtype,
            )

        cos, sin = self.rotary_emb(position_ids=position_ids, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=causal_mask,
                kv_cache=kv_cache,
                paged_ctx=paged_ctx,
            )

        if paged_ctx is not None:
            paged_ctx.cache_manager.commit_step(paged_ctx)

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

    def set_use_sdpa(self, enabled: bool = True) -> "MiniLLMForCausalLM":
        """Toggle fused FlashAttention / cuDNN SDPA across all Transformer layers."""
        for layer in self.model.layers:
            layer.self_attn.use_sdpa = enabled
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        paged_ctx: PagedAttentionContext | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Run forward pass and return next-token logits.

        When `paged_ctx` is provided with `last_token_only=True`:
            Extracts the final hidden state of EACH packed sequence and returns
            shape `[num_seqs, 1, vocab_size]` — zero wasted lm_head compute on prompt prefixes!
        """
        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            paged_ctx=paged_ctx,
        )
        if last_token_only:
            if paged_ctx is not None:
                # Extract the final token position of each sequence in the packed [1, total_T, H] tensor
                end_indices = []
                running = 0
                for q_len in paged_ctx.query_lens:
                    running += q_len
                    end_indices.append(running - 1)
                idx = torch.tensor(end_indices, device=hidden_states.device, dtype=torch.long)
                hidden_states = hidden_states[0, idx, :].unsqueeze(1)  # [num_seqs, 1, H]
            else:
                hidden_states = hidden_states[:, -1:, :]  # [B, 1, H]
        logits = self.lm_head(hidden_states)  # [B_or_num_seqs, 1 or T, vocab_size]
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
        model = cls(config).to(dtype=dtype)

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

        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

        model = model.to(device=device)
        model.eval()
        return model
