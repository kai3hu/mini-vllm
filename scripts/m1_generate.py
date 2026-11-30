"""Milestone 1 Demo: From-scratch Qwen2.5-0.5B inference (naive baseline, no KV cache yet)."""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoTokenizer

from mini_vllm.device import get_best_device, get_default_dtype, get_memory_mb, sync_device
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.sampler import sample_next_token


@torch.no_grad()
def naive_generate(
    model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    """Naive autoregressive decoding: recomputes the ENTIRE sequence on every step (O(N^2) wasted compute!).

    We intentionally build this slow baseline first in M1 so we can measure the dramatic
    speedup when we add KV Cache in M3!
    """
    generated = input_ids.clone()
    sync_device(device)
    t_start = time.perf_counter()
    ttft = 0.0

    for step in range(max_new_tokens):
        logits = model(generated)  # [1, cur_len, vocab]
        next_token = sample_next_token(logits[:, -1, :], temperature=0.0)
        generated = torch.cat([generated, next_token], dim=1)

        if step == 0:
            sync_device(device)
            ttft = time.perf_counter() - t_start

        if next_token.item() == eos_token_id:
            break

    sync_device(device)
    total_time = time.perf_counter() - t_start
    return generated, ttft, total_time


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 from-scratch LLM generation demo")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", type=str, default="Explain what PagedAttention is in 3 bullet points:")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default=None, help="cuda / mps / cpu")
    args = parser.parse_args()

    device = get_best_device(args.device)
    dtype = get_default_dtype(device)
    dtype_bytes = torch.tensor([], dtype=dtype).element_size()

    print(f"Device: {device} | Dtype: {dtype}")
    print(f"Loading weights directly from safetensors: {args.model} ...")
    model = MiniLLMForCausalLM.from_pretrained(args.model, device=device, dtype=dtype)
    cfg = model.config

    print(
        f"\n[Hardware Accounting]\n"
        f"  Layers={cfg.num_hidden_layers}, Hidden={cfg.hidden_size}, "
        f"Q_heads={cfg.num_attention_heads}, KV_heads={cfg.num_key_value_heads} (GQA {cfg.num_kv_groups}x)\n"
        f"  Estimated weight memory : {cfg.estimate_weight_memory_mb(dtype_bytes):.1f} MB\n"
        f"  Actual allocated memory : {get_memory_mb(device):.1f} MB\n"
        f"  KV cache per token      : {cfg.estimate_kv_cache_bytes_per_token(dtype_bytes) / 1024:.2f} KB/token\n"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)

    # Warmup 1 forward pass so GPU shader/kernel compilation doesn't skew timing
    _ = model(input_ids)
    sync_device(device)

    output_ids, ttft, total_time = naive_generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=cfg.eos_token_id,
        device=device,
    )

    new_tokens = output_ids.shape[1] - input_ids.shape[1]
    tpot_ms = ((total_time - ttft) / max(new_tokens - 1, 1)) * 1000.0
    tps = new_tokens / total_time

    response = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Prompt:\n{args.prompt}\n")
    print(f"Response (from-scratch MiniLLM):\n{response}\n")
    print(
        f"[M1 Naive Baseline Metrics (NO KV Cache)]\n"
        f"  Generated tokens : {new_tokens}\n"
        f"  TTFT             : {ttft * 1000:.1f} ms\n"
        f"  TPOT             : {tpot_ms:.1f} ms/token\n"
        f"  Throughput       : {tps:.1f} tokens/s\n"
        f"  Memory           : {get_memory_mb(device):.1f} MB"
    )


if __name__ == "__main__":
    main()
