"""Inference engine utilities: Naive vs KV-Cached generation with standardized M2 metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from mini_vllm.device import get_peak_memory_mb, reset_peak_memory, sync_device
from mini_vllm.kv_cache import KVCache
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager
from mini_vllm.sampler import sample_next_token


@dataclass
class GenerationMetrics:
    """Standardized LLM Serving performance metrics (M2 benchmark schema)."""

    mode: str
    prompt_tokens: int
    generated_tokens: int
    batch_size: int
    ttft_ms: float
    tpot_ms: float
    total_time_ms: float
    throughput_tok_s: float
    peak_memory_mb: float
    kv_cache_allocated_mb: float = 0.0
    kv_cache_utilization: float = 0.0


@torch.no_grad()
def generate_naive(
    model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_on_eos: bool = True,
) -> tuple[torch.Tensor, GenerationMetrics]:
    """Naive autoregressive decoding (NO KV Cache): recomputes full sequence every step."""
    device = input_ids.device
    batch_size, prompt_len = input_ids.shape
    eos_token_id = model.config.eos_token_id

    generated = input_ids.clone()
    reset_peak_memory(device)
    sync_device(device)
    t_start = time.perf_counter()
    ttft_s = 0.0
    steps_run = 0

    for step in range(max_new_tokens):
        logits = model(generated, last_token_only=True)  # [B, 1, vocab]
        next_token = sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
        )
        generated = torch.cat([generated, next_token], dim=1)
        steps_run += 1

        if step == 0:
            sync_device(device)
            ttft_s = time.perf_counter() - t_start

        if stop_on_eos and batch_size == 1 and next_token.item() == eos_token_id:
            break

    sync_device(device)
    total_s = time.perf_counter() - t_start
    decode_tokens = max(steps_run - 1, 1)
    tpot_ms = ((total_s - ttft_s) / decode_tokens) * 1000.0 if steps_run > 1 else 0.0
    total_generated = steps_run * batch_size

    metrics = GenerationMetrics(
        mode="naive",
        prompt_tokens=prompt_len,
        generated_tokens=steps_run,
        batch_size=batch_size,
        ttft_ms=ttft_s * 1000.0,
        tpot_ms=tpot_ms,
        total_time_ms=total_s * 1000.0,
        throughput_tok_s=total_generated / total_s,
        peak_memory_mb=get_peak_memory_mb(device),
    )
    return generated, metrics


@torch.no_grad()
def generate_with_kv_cache(
    model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    max_seq_len: int | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_on_eos: bool = True,
) -> tuple[torch.Tensor, GenerationMetrics]:
    """Two-phase Prefill + Decode generation using a pre-allocated contiguous KVCache."""
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    batch_size, prompt_len = input_ids.shape
    eos_token_id = model.config.eos_token_id

    if max_seq_len is None:
        max_seq_len = prompt_len + max_new_tokens

    kv_cache = KVCache(
        config=model.config,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        device=device,
        dtype=dtype,
    )

    reset_peak_memory(device)
    sync_device(device)
    t_start = time.perf_counter()

    # ---- Phase 1: PREFILL (process entire prompt in parallel, populate KV cache) ----
    logits = model(input_ids, kv_cache=kv_cache, last_token_only=True)  # [B, 1, vocab]
    next_token = sample_next_token(
        logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
    )
    sync_device(device)
    ttft_s = time.perf_counter() - t_start

    generated_tokens = [next_token]
    steps_run = 1

    # ---- Phase 2: DECODE (feed ONLY 1 new token per step, read past K/V from cache) ----
    if not (stop_on_eos and batch_size == 1 and next_token.item() == eos_token_id):
        for _ in range(1, max_new_tokens):
            logits = model(next_token, kv_cache=kv_cache, last_token_only=True)  # [B, 1, vocab]
            next_token = sample_next_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
            )
            generated_tokens.append(next_token)
            steps_run += 1

            if stop_on_eos and batch_size == 1 and next_token.item() == eos_token_id:
                break

    sync_device(device)
    total_s = time.perf_counter() - t_start
    generated = torch.cat([input_ids, *generated_tokens], dim=1)

    decode_tokens = max(steps_run - 1, 1)
    tpot_ms = ((total_s - ttft_s) / decode_tokens) * 1000.0 if steps_run > 1 else 0.0
    total_generated = steps_run * batch_size

    metrics = GenerationMetrics(
        mode="kv_cache",
        prompt_tokens=prompt_len,
        generated_tokens=steps_run,
        batch_size=batch_size,
        ttft_ms=ttft_s * 1000.0,
        tpot_ms=tpot_ms,
        total_time_ms=total_s * 1000.0,
        throughput_tok_s=total_generated / total_s,
        peak_memory_mb=get_peak_memory_mb(device),
        kv_cache_allocated_mb=kv_cache.allocated_memory_mb(),
        kv_cache_utilization=kv_cache.utilization(),
    )
    return generated, metrics


@torch.no_grad()
def generate_with_paged_attention(
    model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    block_size: int = 16,
    num_blocks: int | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_on_eos: bool = True,
) -> tuple[torch.Tensor, GenerationMetrics]:
    """Single-sequence or uniform-batch Prefill + Decode using PagedAttention (Milestone 4)."""
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    batch_size, prompt_len = input_ids.shape
    eos_token_id = model.config.eos_token_id

    if num_blocks is None:
        blocks_per_seq = (prompt_len + max_new_tokens + block_size - 1) // block_size
        num_blocks = blocks_per_seq * batch_size + 4

    cache_mgr = PagedKVCacheManager(
        config=model.config,
        num_blocks=num_blocks,
        block_size=block_size,
        device=device,
        dtype=dtype,
    )
    seq_ids = list(range(batch_size))

    reset_peak_memory(device)
    sync_device(device)
    t_start = time.perf_counter()

    # ---- Phase 1: PREFILL (pack all sequences into [1, B * prompt_len]) ----
    packed_prefill = input_ids.reshape(1, -1)
    ctx = cache_mgr.prepare_step(seq_ids=seq_ids, query_lens=[prompt_len] * batch_size)
    logits = model(packed_prefill, paged_ctx=ctx, last_token_only=True)  # [B, 1, vocab]
    next_token = sample_next_token(
        logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
    )  # [B, 1]
    sync_device(device)
    ttft_s = time.perf_counter() - t_start

    generated_tokens = [next_token]
    steps_run = 1

    # ---- Phase 2: DECODE (pack [B, 1] -> [1, B], allocate new blocks strictly on demand) ----
    if not (stop_on_eos and batch_size == 1 and next_token.item() == eos_token_id):
        for _ in range(1, max_new_tokens):
            packed_decode = next_token.reshape(1, -1)
            ctx = cache_mgr.prepare_step(seq_ids=seq_ids, query_lens=[1] * batch_size)
            logits = model(packed_decode, paged_ctx=ctx, last_token_only=True)  # [B, 1, vocab]
            next_token = sample_next_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
            )
            generated_tokens.append(next_token)
            steps_run += 1

            if stop_on_eos and batch_size == 1 and next_token.item() == eos_token_id:
                break

    sync_device(device)
    total_s = time.perf_counter() - t_start
    internal_util = cache_mgr.internal_utilization()
    used_mb = (
        cache_mgr.allocator.num_used_blocks
        * block_size
        * model.config.estimate_kv_cache_bytes_per_token(torch.tensor([], dtype=dtype).element_size())
        / (1024 ** 2)
    )

    for sid in seq_ids:
        cache_mgr.free_sequence(sid)

    generated = torch.cat([input_ids, *generated_tokens], dim=1)
    decode_tokens = max(steps_run - 1, 1)
    tpot_ms = ((total_s - ttft_s) / decode_tokens) * 1000.0 if steps_run > 1 else 0.0
    total_generated = steps_run * batch_size

    metrics = GenerationMetrics(
        mode=f"paged(bs={block_size})",
        prompt_tokens=prompt_len,
        generated_tokens=steps_run,
        batch_size=batch_size,
        ttft_ms=ttft_s * 1000.0,
        tpot_ms=tpot_ms,
        total_time_ms=total_s * 1000.0,
        throughput_tok_s=total_generated / total_s,
        peak_memory_mb=get_peak_memory_mb(device),
        kv_cache_allocated_mb=used_mb,
        kv_cache_utilization=internal_util,
    )
    return generated, metrics
