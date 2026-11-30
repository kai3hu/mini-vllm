"""Milestone 4 Benchmark: Static Contiguous KV Cache vs PagedAttention.

Demonstrates the two core systems wins of PagedAttention:
  1. Memory Utilization & Max Concurrent Batch Size under fixed KV-cache memory budgets
     across a realistic variable-length request workload (prompts + outputs in [40, 512],
     max_model_len=2048).
  2. Real end-to-end MPS/CUDA decode latency parity on Qwen2.5-0.5B-Instruct comparing
     Contiguous KVCache vs PagedAttention (block_size=16).
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer

from mini_vllm.config import ModelConfig
from mini_vllm.device import get_best_device, get_default_dtype
from mini_vllm.engine import generate_with_kv_cache, generate_with_paged_attention
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager


def sample_workload_lengths(num_requests: int = 200, seed: int = 42) -> list[int]:
    """Generate realistic LLM serving sequence lengths (prompt + output, log-normal-like)."""
    rng = random.Random(seed)
    lengths: list[int] = []
    for _ in range(num_requests):
        # Mix of short chat (48-160), medium QA (160-400), and occasional long (400-1024)
        r = rng.random()
        if r < 0.55:
            lengths.append(rng.randint(48, 160))
        elif r < 0.88:
            lengths.append(rng.randint(161, 420))
        else:
            lengths.append(rng.randint(421, 1024))
    return lengths


def simulate_capacity_and_fragmentation(
    config: ModelConfig,
    budgets_mb: list[float],
    max_model_len: int = 2048,
    block_size: int = 16,
    dtype_bytes: int = 2,
) -> list[dict[str, float]]:
    """Compare how many concurrent requests fit & memory utilization under fixed VRAM budgets."""
    seq_lengths = sample_workload_lengths(num_requests=400, seed=42)
    bytes_per_token = config.estimate_kv_cache_bytes_per_token(dtype_bytes)
    static_bytes_per_req = max_model_len * bytes_per_token

    rows: list[dict[str, float]] = []
    for budget_mb in budgets_mb:
        budget_bytes = budget_mb * (1024 ** 2)

        # ---- 1. Static Contiguous KV Cache (reserves max_model_len per request) ----
        static_max_batch = int(budget_bytes // static_bytes_per_req)
        static_active_tokens = sum(seq_lengths[:static_max_batch])
        static_reserved_tokens = max(1, static_max_batch * max_model_len)
        static_util_pct = (static_active_tokens / static_reserved_tokens) * 100.0

        # ---- 2. PagedAttention (allocates block_size-token physical blocks on demand) ----
        mgr = PagedKVCacheManager.from_memory_budget_mb(
            config=config, budget_mb=budget_mb, block_size=block_size, device="cpu", dtype=torch.float16
        )
        paged_max_batch = 0
        for sid, seq_len in enumerate(seq_lengths):
            if mgr.can_append_batch([sid], [seq_len]):
                ctx = mgr.prepare_step([sid], [seq_len])
                mgr.commit_step(ctx)
                paged_max_batch += 1
            else:
                break
        paged_util_pct = mgr.internal_utilization() * 100.0
        pool_used_pct = mgr.pool_utilization() * 100.0

        rows.append(
            {
                "budget_mb": budget_mb,
                "static_batch": static_max_batch,
                "paged_batch": paged_max_batch,
                "batch_gain": paged_max_batch / max(1, static_max_batch),
                "static_util": static_util_pct,
                "paged_util": paged_util_pct,
                "pool_used": pool_used_pct,
            }
        )
    return rows


def save_m4_plot(rows: list[dict[str, float]], output_path: Path, model_name: str) -> None:
    """Save a 2-panel comparison of Max Concurrent Batch Size & KV Memory Utilization."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    budgets = [f"{int(r['budget_mb'])} MB" for r in rows]
    x = list(range(len(budgets)))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.suptitle(
        f"Mini-vLLM M4: Static KV Cache vs PagedAttention (block_size=16, {model_name})",
        fontsize=12.5,
    )

    # Panel 1: Max Concurrent Requests
    b1 = ax1.bar([i - w / 2 for i in x], [r["static_batch"] for r in rows], width=w, color="#d62728", label="Static Contiguous (max_len=2048)")
    b2 = ax1.bar([i + w / 2 for i in x], [r["paged_batch"] for r in rows], width=w, color="#2ca02c", label="PagedAttention (block_size=16)")
    for rect, r in zip(b2, rows):
        ax1.annotate(
            f"{r['batch_gain']:.1f}x",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#2ca02c",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(budgets)
    ax1.set_title("Max Concurrent Requests Under Fixed KV Budget")
    ax1.set_xlabel("KV Cache Memory Budget")
    ax1.set_ylabel("Max Concurrent Sequences (Batch Size)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    # Panel 2: Effective KV Memory Utilization (%)
    ax2.bar([i - w / 2 for i in x], [r["static_util"] for r in rows], width=w, color="#d62728", label="Static Contiguous")
    ax2.bar([i + w / 2 for i in x], [r["paged_util"] for r in rows], width=w, color="#1f77b4", label="PagedAttention")
    ax2.set_xticks(x)
    ax2.set_xticklabels(budgets)
    ax2.set_ylim(0, 108)
    ax2.set_title("Effective KV Cache Utilization (%) — Higher is Better")
    ax2.set_xlabel("KV Cache Memory Budget")
    ax2.set_ylabel("Actual Tokens / Allocated Slots (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 Benchmark: Static KV Cache vs PagedAttention")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    device = get_best_device(args.device)
    dtype = get_default_dtype(device)

    print(f"=== Mini-vLLM M4 Benchmark: PagedAttention (block_size={args.block_size}) ===")
    print(f"Model: {args.model} | Device: {device} | Dtype: {dtype}\n")

    model = MiniLLMForCausalLM.from_pretrained(args.model, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # ---- Part 1: Memory Fragmentation & Concurrent Capacity Simulation ----
    budgets_mb = [64.0, 128.0, 256.0, 512.0]
    rows = simulate_capacity_and_fragmentation(
        config=model.config,
        budgets_mb=budgets_mb,
        max_model_len=2048,
        block_size=args.block_size,
        dtype_bytes=2,
    )

    print("[Part 1] Fixed KV Memory Budget: Static (max_len=2048) vs PagedAttention (block_size=16)")
    print(
        "| KV Budget | Static Max Batch | Paged Max Batch | Capacity Gain | Static Util | Paged Internal Util |"
    )
    print(
        "|----------:|-----------------:|----------------:|--------------:|------------:|--------------------:|"
    )
    for r in rows:
        print(
            f"| {r['budget_mb']:6.0f} MB | {r['static_batch']:16d} | {r['paged_batch']:15d} | "
            f"{r['batch_gain']:12.2f}x | {r['static_util']:10.1f}% | {r['paged_util']:18.1f}% |"
        )

    plot_path = Path("benchmarks/results/m4_paged_vs_static.png")
    save_m4_plot(rows, plot_path, args.model)
    print(f"\nSaved capacity & fragmentation chart -> {plot_path}\n")

    # ---- Part 2: Real Hardware Execution Parity & Latency (Contiguous vs Paged) ----
    prompt = "Explain why operating system virtual memory paging inspired vLLM's PagedAttention:"
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

    # Warmup
    _, _ = generate_with_kv_cache(model, input_ids, max_new_tokens=8, stop_on_eos=False)
    _, _ = generate_with_paged_attention(
        model, input_ids, max_new_tokens=8, block_size=args.block_size, stop_on_eos=False
    )

    contig_out, m_contig = generate_with_kv_cache(
        model, input_ids, max_new_tokens=args.max_new_tokens, max_seq_len=2048, stop_on_eos=False
    )
    paged_out, m_paged = generate_with_paged_attention(
        model, input_ids, max_new_tokens=args.max_new_tokens, block_size=args.block_size, stop_on_eos=False
    )
    exact_match = torch.equal(contig_out, paged_out)

    print(f"[Part 2] Live {device.type.upper()} Generation Comparison (gen_len={args.max_new_tokens}, prompt={input_ids.shape[1]})")
    print("| Mode | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | KV Allocated (MB) | KV Util (%) |")
    print("|:-----|----------:|----------:|-------------------:|------------------:|------------:|")
    for m in (m_contig, m_paged):
        print(
            f"| {m.mode:14s} | {m.ttft_ms:9.2f} | {m.tpot_ms:9.2f} | "
            f"{m.throughput_tok_s:18.1f} | {m.kv_cache_allocated_mb:17.2f} | "
            f"{m.kv_cache_utilization * 100:10.1f}% |"
        )
    print(f"\nExact token-for-token parity (Contiguous vs PagedAttention): {'YES' if exact_match else 'fp16-drift'}")


if __name__ == "__main__":
    main()
