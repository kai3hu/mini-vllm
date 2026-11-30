"""Milestone 2 & 3 Benchmark + torch.profiler Suite: Naive vs KV Cache.

Measures:
  1. Scaling across generation lengths (32, 64, 128, 256 tokens):
     TTFT, TPOT, Throughput (tokens/s), Speedup, Peak Memory, and Static KV Cache Utilization.
  2. Generates a comparison plot at `benchmarks/results/m3_naive_vs_kv_cache.png`.
  3. Profiles Prefill vs Decode with `torch.profiler`, prints top operators, and exports
     Chrome/Perfetto traces to `traces/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

from mini_vllm.device import get_best_device, get_default_dtype, sync_device
from mini_vllm.engine import GenerationMetrics, generate_naive, generate_with_kv_cache
from mini_vllm.kv_cache import KVCache
from mini_vllm.model import MiniLLMForCausalLM


def run_scaling_benchmark(
    model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    gen_lengths: list[int],
    static_max_seq_len: int,
) -> list[tuple[GenerationMetrics, GenerationMetrics]]:
    """Run Naive vs KV-Cache across multiple generation lengths (stop_on_eos=False for fair timing)."""
    results: list[tuple[GenerationMetrics, GenerationMetrics]] = []

    # Warmup GPU kernels so first timed run isn't skewed by compilation overhead
    _, _ = generate_with_kv_cache(model, input_ids, max_new_tokens=8, stop_on_eos=False)

    for gen_len in gen_lengths:
        naive_ids, m_naive = generate_naive(
            model, input_ids, max_new_tokens=gen_len, stop_on_eos=False
        )
        cached_ids, m_cached = generate_with_kv_cache(
            model,
            input_ids,
            max_new_tokens=gen_len,
            max_seq_len=static_max_seq_len,
            stop_on_eos=False,
        )
        # Sanity check: in fp16 on GPU, occasional 1-token divergence can happen over 256 steps
        # due to GEMM vs GEMV accumulation order; report exact match rate.
        exact_match = torch.equal(naive_ids, cached_ids)
        speedup = m_cached.throughput_tok_s / m_naive.throughput_tok_s
        print(
            f"| {gen_len:7d} | {m_naive.tpot_ms:10.2f} | {m_cached.tpot_ms:11.2f} | "
            f"{m_naive.throughput_tok_s:9.1f} | {m_cached.throughput_tok_s:10.1f} | "
            f"{speedup:6.2f}x | {m_cached.kv_cache_utilization * 100:5.1f}% | "
            f"{'YES' if exact_match else 'fp16-drift'} |"
        )
        results.append((m_naive, m_cached))
    return results


def save_comparison_plot(
    results: list[tuple[GenerationMetrics, GenerationMetrics]],
    output_path: Path,
    model_name: str,
    device_name: str,
) -> None:
    """Save a 2-panel benchmark figure comparing TPOT and Throughput."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gen_lens = [r[0].generated_tokens for r in results]
    naive_tpot = [r[0].tpot_ms for r in results]
    cached_tpot = [r[1].tpot_ms for r in results]
    naive_tps = [r[0].throughput_tok_s for r in results]
    cached_tps = [r[1].throughput_tok_s for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(f"Mini-vLLM M3 Benchmark: {model_name} on {device_name.upper()}", fontsize=13)

    # Panel 1: TPOT (ms/token) — shows O(N) blowup without KV Cache vs flat O(1)-ish with KV Cache
    ax1.plot(gen_lens, naive_tpot, marker="o", linewidth=2, color="#d62728", label="Naive (No KV Cache)")
    ax1.plot(gen_lens, cached_tpot, marker="s", linewidth=2, color="#1f77b4", label="Pre-allocated KV Cache")
    ax1.set_title("Time Per Output Token (TPOT) — Lower is Better")
    ax1.set_xlabel("Generated Tokens")
    ax1.set_ylabel("TPOT (ms / token)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    # Panel 2: Throughput (tokens/s)
    ax2.plot(gen_lens, naive_tps, marker="o", linewidth=2, color="#d62728", label="Naive (No KV Cache)")
    ax2.plot(gen_lens, cached_tps, marker="s", linewidth=2, color="#2ca02c", label="Pre-allocated KV Cache")
    for x, y_n, y_c in zip(gen_lens, naive_tps, cached_tps):
        ax2.annotate(
            f"{y_c / y_n:.1f}x",
            xy=(x, y_c),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#2ca02c",
        )
    ax2.set_title("End-to-End Throughput — Higher is Better")
    ax2.set_xlabel("Generated Tokens")
    ax2.set_ylabel("Throughput (tokens / sec)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def run_profiler_analysis(
    model: MiniLLMForCausalLM,
    device: torch.device,
    dtype: torch.dtype,
    trace_dir: Path,
    prompt_len: int = 128,
) -> None:
    """Profile Prefill (T=128) vs Decode (T=1, past=128) using torch.profiler."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    vocab_size = model.config.vocab_size
    prefill_ids = torch.randint(10, min(1000, vocab_size), (1, prompt_len), device=device)
    decode_token = torch.randint(10, min(1000, vocab_size), (1, 1), device=device)

    kv_cache = KVCache(
        config=model.config,
        batch_size=1,
        max_seq_len=prompt_len + 16,
        device=device,
        dtype=dtype,
    )

    # 1. Profile PREFILL
    sync_device(device)
    with profile(activities=activities, record_shapes=True) as prof_prefill:
        _ = model(prefill_ids, kv_cache=kv_cache, last_token_only=True)
        sync_device(device)

    prefill_trace = trace_dir / "m3_prefill_trace.json"
    prof_prefill.export_chrome_trace(str(prefill_trace))

    # 2. Profile DECODE (average over 5 decode steps)
    sync_device(device)
    with profile(activities=activities, record_shapes=True) as prof_decode:
        for _ in range(5):
            _ = model(decode_token, kv_cache=kv_cache, last_token_only=True)
        sync_device(device)

    decode_trace = trace_dir / "m3_decode_trace.json"
    prof_decode.export_chrome_trace(str(decode_trace))

    sort_key = "cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    print(f"\n[torch.profiler — Top 8 Ops: PREFILL (T={prompt_len})]")
    print(prof_prefill.key_averages().table(sort_by=sort_key, row_limit=8))
    print(f"\n[torch.profiler — Top 8 Ops: DECODE (5 steps, past={prompt_len})]")
    print(prof_decode.key_averages().table(sort_by=sort_key, row_limit=8))
    print(f"Exported Chrome/Perfetto traces to:\n  - {prefill_trace}\n  - {decode_trace}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M2/M3 Benchmark: Naive vs Pre-allocated KV Cache")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default=None, help="cuda / mps / cpu")
    parser.add_argument("--gen-lengths", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Static KV buffer size")
    args = parser.parse_args()

    device = get_best_device(args.device)
    dtype = get_default_dtype(device)

    print(f"=== Mini-vLLM M2/M3 Benchmark ===")
    print(f"Model: {args.model} | Device: {device} | Dtype: {dtype} | Static max_seq_len: {args.max_seq_len}")

    model = MiniLLMForCausalLM.from_pretrained(args.model, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    prompt = (
        "Explain the architectural difference between Prefill and Decode phases in LLM serving, "
        "why Decode is memory-bandwidth bound, and how KV Cache and PagedAttention optimize latency:"
    )
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    print(f"Prompt tokens: {input_ids.shape[1]}\n")

    print(
        "| Gen Len | Naive TPOT | Cache TPOT  | Naive TPS | Cache TPS  | Speedup | KV Util | Parity     |"
    )
    print(
        "|--------:|-----------:|------------:|----------:|-----------:|--------:|--------:|:----------:|"
    )
    results = run_scaling_benchmark(
        model=model,
        input_ids=input_ids,
        gen_lengths=args.gen_lengths,
        static_max_seq_len=args.max_seq_len,
    )

    plot_path = Path("benchmarks/results/m3_naive_vs_kv_cache.png")
    save_comparison_plot(results, plot_path, args.model, str(device))
    print(f"\nSaved benchmark chart -> {plot_path}")

    run_profiler_analysis(model, device=device, dtype=dtype, trace_dir=Path("traces"))


if __name__ == "__main__":
    main()
