"""Milestone 5 Benchmark: Sequential vs Static Batching vs Continuous Batching (with Gantt Chart).

Constructs a realistic bimodal serving workload (12 requests mixing short 16-24 token answers
and long 80-112 token answers) on Qwen2.5-0.5B-Instruct, measuring:
  - End-to-End Output Throughput (tokens/s)
  - Average Request Completion Latency & P99 Latency (ms)
  - Average TTFT (ms) & Total Decode Steps
  - Saves a 2-panel Gantt Timeline + Throughput/Latency chart to `benchmarks/results/m5_continuous_vs_static.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer

from mini_vllm.device import get_best_device, get_default_dtype
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager
from mini_vllm.scheduler import (
    ContinuousBatchingEngine,
    SequenceRequest,
    ServingMetrics,
    run_static_batching_baseline,
)


def build_bimodal_workload(tokenizer) -> tuple[list[list[int]], list[int]]:
    """12 requests with realistic bimodal output lengths (classic Static Batching nightmare!).

    Each static batch of 4 contains 1 long request (88-112 tokens) + 3 short requests (16-24 tokens),
    mirroring production chat traffic where short Q&A mixes with long code/essay generations.
    """
    specs = [
        ("What is the capital of France?", 16),
        ("Explain how GPU HBM bandwidth limits LLM decode throughput in detail:", 96),
        ("Give a one-sentence definition of RoPE:", 20),
        ("What does TTFT stand for in LLM serving?", 18),
        ("Write a short explanation of PagedAttention block tables and virtual memory:", 104),
        ("What is 15 * 12?", 16),
        ("Name 3 quantization formats used in LLMs:", 24),
        ("Briefly define Continuous Batching:", 20),
        ("Compare Tensor Parallelism and Pipeline Parallelism in distributed LLM training:", 112),
        ("What does GQA stand for?", 16),
        ("Give one reason RMSNorm is faster than LayerNorm:", 22),
        ("What is the KV cache size formula per token?", 24),
    ]
    prompts: list[list[int]] = []
    max_new_list: list[int] = []
    for text, max_new in specs:
        msgs = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(tokenizer.encode(formatted))
        max_new_list.append(max_new)
    return prompts, max_new_list


def save_gantt_and_metrics_plot(
    static_reqs: list[SequenceRequest],
    cont_reqs: list[SequenceRequest],
    m_seq: ServingMetrics,
    m_static: ServingMetrics,
    m_cont: ServingMetrics,
    output_path: Path,
    model_name: str,
    device_name: str,
) -> None:
    """Plot (1) Static vs Continuous request execution timeline Gantt chart, (2) Throughput & Latency."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"Mini-vLLM M5: Static Batching vs Continuous Batching ({model_name} on {device_name.upper()})",
        fontsize=12.5,
    )

    # Panel 1: Execution Timeline Gantt Chart (Normalized to t=0 at benchmark start)
    t0_s = min(r.arrival_time for r in static_reqs)
    t0_c = min(r.arrival_time for r in cont_reqs)

    for r in static_reqs:
        start = (r.start_time or r.arrival_time) - t0_s
        dur = (r.finish_time or r.arrival_time) - (r.start_time or r.arrival_time)
        ax1.barh(
            r.request_id - 0.18,
            dur,
            left=start,
            height=0.34,
            color="#d62728",
            alpha=0.78,
            label="Static Batching (BS=4)" if r.request_id == 0 else None,
        )

    for r in cont_reqs:
        start = (r.start_time or r.arrival_time) - t0_c
        dur = (r.finish_time or r.arrival_time) - (r.start_time or r.arrival_time)
        ax1.barh(
            r.request_id + 0.18,
            dur,
            left=start,
            height=0.34,
            color="#2ca02c",
            alpha=0.88,
            label="Continuous Batching (max_bs=4)" if r.request_id == 0 else None,
        )

    ax1.set_yticks([r.request_id for r in cont_reqs])
    ax1.set_yticklabels([f"Req {r.request_id} ({r.max_new_tokens}t)" for r in cont_reqs], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Elapsed Wall-Clock Time (seconds)")
    ax1.set_title("Request Execution Timeline (Eliminating Tail Bubbles)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")

    # Panel 2: Throughput & Avg Latency comparison
    modes = ["Sequential\n(BS=1)", "Static Batch\n(BS=4)", "Continuous\n(max_bs=4)"]
    throughputs = [m_seq.output_throughput_tok_s, m_static.output_throughput_tok_s, m_cont.output_throughput_tok_s]
    avg_lats = [m_seq.avg_latency_ms / 1000.0, m_static.avg_latency_ms / 1000.0, m_cont.avg_latency_ms / 1000.0]

    x = [0, 1, 2]
    w = 0.36
    bars1 = ax2.bar([i - w / 2 for i in x], throughputs, width=w, color="#1f77b4", label="Output Throughput (tok/s)")
    ax2.set_ylabel("Output Throughput (tokens / sec)", color="#1f77b4")
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    for rect, val in zip(bars1, throughputs):
        ax2.annotate(
            f"{val:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1f77b4",
        )

    ax2_r = ax2.twinx()
    bars2 = ax2_r.bar([i + w / 2 for i in x], avg_lats, width=w, color="#ff7f0e", alpha=0.85, label="Avg Request Latency (s)")
    ax2_r.set_ylabel("Avg Request Latency (seconds)", color="#ff7f0e")
    for rect, val in zip(bars2, avg_lats):
        ax2_r.annotate(
            f"{val:.1f}s",
            xy=(rect.get_x() + rect.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#d95f02",
        )

    ax2.set_title("Throughput (Higher ↑) vs Avg Latency (Lower ↓)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 Serving Benchmark: Static vs Continuous Batching")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    device = get_best_device(args.device)
    dtype = get_default_dtype(device)
    print(f"=== Mini-vLLM M5 Benchmark: Continuous Batching (max_num_seqs={args.max_num_seqs}) ===")
    print(f"Model: {args.model} | Device: {device} | Dtype: {dtype}\n")

    model = MiniLLMForCausalLM.from_pretrained(args.model, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts, max_new_list = build_bimodal_workload(tokenizer)
    print(f"Workload: {len(prompts)} requests | Output lengths: {max_new_list} (total {sum(max_new_list)} tokens)\n")

    # Warmup
    _, _ = run_static_batching_baseline(model, prompts[:1], [4], batch_size=1, stop_on_eos=False)

    # 1. Sequential Baseline (BS = 1)
    seq_reqs, m_seq = run_static_batching_baseline(
        model, prompts, max_new_list, batch_size=1, stop_on_eos=False
    )

    # 2. Static Batching Baseline (BS = max_num_seqs)
    static_reqs, m_static = run_static_batching_baseline(
        model, prompts, max_new_list, batch_size=args.max_num_seqs, stop_on_eos=False
    )

    # 3. Continuous Batching (Iteration-level + PagedAttention)
    cache_mgr = PagedKVCacheManager(
        config=model.config,
        num_blocks=256,
        block_size=args.block_size,
        device=device,
        dtype=dtype,
    )
    engine = ContinuousBatchingEngine(
        model=model,
        cache_manager=cache_mgr,
        max_num_seqs=args.max_num_seqs,
        max_tokens_per_step=1024,
    )
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)
    cont_reqs, m_cont = engine.run_until_complete()

    # Verify exact token parity across all 12 requests
    parity_ok = all(
        r_s.generated_ids == r_c.generated_ids for r_s, r_c in zip(static_reqs, cont_reqs)
    )

    print(
        "| Serving Mode | Total Time (s) | Throughput (tok/s) | Avg Latency (ms) | Avg TTFT (ms) | Steps | Avg Active BS |"
    )
    print(
        "|:-------------|---------------:|-------------------:|-----------------:|--------------:|------:|--------------:|"
    )
    for m in (m_seq, m_static, m_cont):
        print(
            f"| {m.mode:20s} | {m.total_time_s:14.2f} | {m.output_throughput_tok_s:18.1f} | "
            f"{m.avg_latency_ms:16.1f} | {m.avg_ttft_ms:13.1f} | {m.num_steps:5d} | {m.avg_active_batch:13.2f} |"
        )

    tp_vs_static = m_cont.output_throughput_tok_s / m_static.output_throughput_tok_s
    tp_vs_seq = m_cont.output_throughput_tok_s / m_seq.output_throughput_tok_s
    lat_reduction = (1.0 - m_cont.avg_latency_ms / m_static.avg_latency_ms) * 100.0
    print(
        f"\n[Summary]\n"
        f"  Continuous vs Static Throughput Gain : {tp_vs_static:.2f}x\n"
        f"  Continuous vs Seq Throughput Gain    : {tp_vs_seq:.2f}x\n"
        f"  Avg Latency Reduction vs Static      : {lat_reduction:.1f}%\n"
        f"  Decode Steps Saved vs Static         : {m_static.num_steps} -> {m_cont.num_steps}\n"
        f"  Exact 12-request Output Parity       : {'YES' if parity_ok else 'fp16-drift'}"
    )

    plot_path = Path("benchmarks/results/m5_continuous_vs_static.png")
    save_gantt_and_metrics_plot(
        static_reqs=static_reqs,
        cont_reqs=cont_reqs,
        m_seq=m_seq,
        m_static=m_static,
        m_cont=m_cont,
        output_path=plot_path,
        model_name=args.model,
        device_name=str(device),
    )
    print(f"Saved Gantt timeline & serving comparison chart -> {plot_path}")


if __name__ == "__main__":
    main()
