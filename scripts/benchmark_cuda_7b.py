"""Flagship NVIDIA CUDA 7B Benchmark Suite (RTX PRO 6000 Blackwell).

Runs all 4 portfolio-grade experiments on Qwen/Qwen2.5-7B-Instruct (BF16):
  Exp A (M3): Naive vs KV-Cache (Eager) vs KV-Cache (Flash-SDPA) across 64..512 tokens
              + real `torch.profiler` CUDA GPU kernel profiling & Perfetto traces.
  Exp B (M4): PagedAttention vs Static Contiguous KV Cache at 7B scale (1 GB .. 8 GB budgets).
  Exp C (M5): High-concurrency Serving (32 bimodal requests, max_num_seqs=16):
              Sequential vs Static Batching (BS=16) vs Continuous Batching (max_bs=16) + Gantt chart.
  Exp D (M6): 7B Weight-Only Quantization (BF16 vs W8A16 vs W4A16 g=128) + REAL Cross-Model
              Speculative Decoding (`Qwen2.5-0.5B-Instruct` Draft -> `Qwen2.5-7B-Instruct` Target)
              measuring TRUE wall-clock tokens/sec speedup!
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

from mini_vllm.config import ModelConfig
from mini_vllm.device import get_best_device, get_default_dtype, sync_device
from mini_vllm.engine import generate_naive, generate_with_kv_cache
from mini_vllm.kv_cache import KVCache
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager
from mini_vllm.quantization import measure_model_storage, quantize_model_weights
from mini_vllm.scheduler import (
    ContinuousBatchingEngine,
    SequenceRequest,
    ServingMetrics,
    run_static_batching_baseline,
)
from mini_vllm.speculative import speculative_generate


def exp_a_kv_cache_and_profiler(
    model: MiniLLMForCausalLM,
    tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    trace_dir: Path,
) -> dict:
    print("\n" + "=" * 80)
    print("[Exp A — M3] Naive vs KV-Cache (Eager) vs KV-Cache (Flash-SDPA) + CUDA Profiler")
    print("=" * 80)

    prompt = (
        "Explain the roofline model for LLM inference, distinguishing compute-bound prefill "
        "from memory-bandwidth-bound autoregressive decode, and how FlashAttention and KV Cache help:"
    )
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    gen_lengths = [64, 128, 256, 512]

    # Warmup both eager & SDPA paths
    model.set_use_sdpa(False)
    generate_with_kv_cache(model, input_ids, max_new_tokens=8, stop_on_eos=False)
    model.set_use_sdpa(True)
    generate_with_kv_cache(model, input_ids, max_new_tokens=8, stop_on_eos=False)

    print(
        "| Gen Len | Naive TPOT | Eager KV TPOT | SDPA KV TPOT | Naive TPS | SDPA KV TPS | Speedup (SDPA/Naive) | Peak VRAM |"
    )
    print(
        "|--------:|-----------:|--------------:|-------------:|----------:|------------:|---------------------:|----------:|"
    )
    rows = []
    for gl in gen_lengths:
        model.set_use_sdpa(False)
        _, m_naive = generate_naive(model, input_ids, max_new_tokens=gl, stop_on_eos=False)
        _, m_eager = generate_with_kv_cache(
            model, input_ids, max_new_tokens=gl, max_seq_len=4096, stop_on_eos=False
        )
        model.set_use_sdpa(True)
        _, m_sdpa = generate_with_kv_cache(
            model, input_ids, max_new_tokens=gl, max_seq_len=4096, stop_on_eos=False
        )
        speedup = m_sdpa.throughput_tok_s / m_naive.throughput_tok_s
        print(
            f"| {gl:7d} | {m_naive.tpot_ms:10.2f} | {m_eager.tpot_ms:13.2f} | "
            f"{m_sdpa.tpot_ms:12.2f} | {m_naive.throughput_tok_s:9.1f} | "
            f"{m_sdpa.throughput_tok_s:11.1f} | {speedup:19.2f}x | {m_sdpa.peak_memory_mb:7.0f}MB |"
        )
        rows.append(
            {
                "gen_len": gl,
                "naive_tpot_ms": round(m_naive.tpot_ms, 2),
                "eager_tpot_ms": round(m_eager.tpot_ms, 2),
                "sdpa_tpot_ms": round(m_sdpa.tpot_ms, 2),
                "naive_tps": round(m_naive.throughput_tok_s, 2),
                "eager_tps": round(m_eager.throughput_tok_s, 2),
                "sdpa_tps": round(m_sdpa.throughput_tok_s, 2),
                "speedup": round(speedup, 2),
                "peak_vram_mb": round(m_sdpa.peak_memory_mb, 1),
            }
        )

    # Save Exp A chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    fig.suptitle(f"Mini-vLLM M3 (7B BF16 on {gpu_name}): Naive vs KV-Cache vs Flash-SDPA", fontsize=12)

    xs = [r["gen_len"] for r in rows]
    ax1.plot(xs, [r["naive_tpot_ms"] for r in rows], "o-", color="#d62728", lw=2, label="Naive (No KV Cache)")
    ax1.plot(xs, [r["eager_tpot_ms"] for r in rows], "s-", color="#1f77b4", lw=2, label="KV Cache (Eager)")
    ax1.plot(xs, [r["sdpa_tpot_ms"] for r in rows], "^-", color="#2ca02c", lw=2, label="KV Cache (Flash-SDPA)")
    ax1.set_title("Time Per Output Token (TPOT) — Lower is Better")
    ax1.set_xlabel("Generated Tokens")
    ax1.set_ylabel("TPOT (ms / token)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(xs, [r["naive_tps"] for r in rows], "o-", color="#d62728", lw=2, label="Naive (No KV Cache)")
    ax2.plot(xs, [r["eager_tps"] for r in rows], "s-", color="#1f77b4", lw=2, label="KV Cache (Eager)")
    ax2.plot(xs, [r["sdpa_tps"] for r in rows], "^-", color="#2ca02c", lw=2, label="KV Cache (Flash-SDPA)")
    for r in rows:
        ax2.annotate(
            f"{r['speedup']:.1f}x",
            xy=(r["gen_len"], r["sdpa_tps"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#2ca02c",
        )
    ax2.set_title("End-to-End Throughput — Higher is Better")
    ax2.set_xlabel("Generated Tokens")
    ax2.set_ylabel("Throughput (tokens / sec)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    chart_path = out_dir / "cuda_7b_m3_kv_cache.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)

    # Real CUDA torch.profiler on Prefill (T=512) vs Decode (past=512)
    trace_dir.mkdir(parents=True, exist_ok=True)
    model.set_use_sdpa(True)
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if device.type == "cuda" else [ProfilerActivity.CPU]
    prompt_len = 512
    p_ids = torch.randint(10, 1000, (1, prompt_len), device=device)
    d_tok = torch.randint(10, 1000, (1, 1), device=device)
    kv = KVCache(model.config, 1, prompt_len + 16, device=device, dtype=dtype)

    sync_device(device)
    with profile(activities=activities, record_shapes=True) as prof_pre:
        with torch.no_grad():
            _ = model(p_ids, kv_cache=kv, last_token_only=True)
        sync_device(device)
    prof_pre.export_chrome_trace(str(trace_dir / "cuda_7b_prefill_trace.json"))

    sync_device(device)
    with profile(activities=activities, record_shapes=True) as prof_dec:
        with torch.no_grad():
            for _ in range(5):
                _ = model(d_tok, kv_cache=kv, last_token_only=True)
        sync_device(device)
    prof_dec.export_chrome_trace(str(trace_dir / "cuda_7b_decode_trace.json"))

    sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    print("\n[CUDA Profiler — Top 8 Ops: 7B PREFILL (T=512)]")
    print(prof_pre.key_averages().table(sort_by=sort_key, row_limit=8))
    print("\n[CUDA Profiler — Top 8 Ops: 7B DECODE (5 steps, past=512)]")
    print(prof_dec.key_averages().table(sort_by=sort_key, row_limit=8))
    return {"scaling": rows, "chart": str(chart_path)}


def exp_b_paged_attention_7b(config: ModelConfig, out_dir: Path) -> dict:
    print("\n" + "=" * 80)
    print("[Exp B — M4] PagedAttention vs Static KV Cache Capacity at 7B Scale (max_len=4096)")
    print("=" * 80)

    rng = random.Random(42)
    seq_lengths = []
    for _ in range(800):
        r = rng.random()
        if r < 0.55:
            seq_lengths.append(rng.randint(64, 256))
        elif r < 0.88:
            seq_lengths.append(rng.randint(257, 768))
        else:
            seq_lengths.append(rng.randint(769, 2048))

    max_model_len = 4096
    block_size = 16
    bytes_per_token = config.estimate_kv_cache_bytes_per_token(dtype_bytes=2)
    static_bytes_per_req = max_model_len * bytes_per_token
    budgets_gb = [1.0, 2.0, 4.0, 8.0]

    print(f"7B KV cache per token (BF16): {bytes_per_token / 1024:.1f} KB/token | Static req (4096t): {static_bytes_per_req / (1024**2):.1f} MB\n")
    print("| KV Budget | Static Max Batch | Paged Max Batch | Capacity Gain | Static Util | Paged Internal Util |")
    print("|----------:|-----------------:|----------------:|--------------:|------------:|--------------------:|")

    rows = []
    for gb in budgets_gb:
        budget_mb = gb * 1024.0
        budget_bytes = budget_mb * (1024 ** 2)
        static_batch = int(budget_bytes // static_bytes_per_req)
        static_active = sum(seq_lengths[:static_batch])
        static_util = (static_active / max(1, static_batch * max_model_len)) * 100.0

        # Logical block simulation (no need to allocate 8GB on CPU)
        num_blocks = int(budget_bytes // (bytes_per_token * block_size))
        used_blocks = 0
        active_tokens = 0
        paged_batch = 0
        for sl in seq_lengths:
            need = math.ceil(sl / block_size)
            if used_blocks + need <= num_blocks:
                used_blocks += need
                active_tokens += sl
                paged_batch += 1
            else:
                break
        paged_util = (active_tokens / max(1, used_blocks * block_size)) * 100.0
        gain = paged_batch / max(1, static_batch)
        print(
            f"| {gb:6.0f} GB | {static_batch:16d} | {paged_batch:15d} | {gain:12.2f}x | {static_util:10.1f}% | {paged_util:18.1f}% |"
        )
        rows.append(
            {
                "budget_gb": gb,
                "static_batch": static_batch,
                "paged_batch": paged_batch,
                "gain": round(gain, 2),
                "static_util": round(static_util, 1),
                "paged_util": round(paged_util, 1),
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.suptitle("Mini-vLLM M4 (Qwen2.5-7B BF16, max_len=4096): Static KV Cache vs PagedAttention", fontsize=12)
    x = list(range(len(rows)))
    w = 0.35
    b_labels = [f"{int(r['budget_gb'])} GB" for r in rows]

    ax1.bar([i - w / 2 for i in x], [r["static_batch"] for r in rows], width=w, color="#d62728", label="Static (max_len=4096)")
    b2 = ax1.bar([i + w / 2 for i in x], [r["paged_batch"] for r in rows], width=w, color="#2ca02c", label="PagedAttention (bs=16)")
    for rect, r in zip(b2, rows):
        ax1.annotate(
            f"{r['gain']:.1f}x",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#2ca02c",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels)
    ax1.set_title("Max Concurrent Sequences (7B Model)")
    ax1.set_ylabel("Max Concurrent Batch Size")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.bar([i - w / 2 for i in x], [r["static_util"] for r in rows], width=w, color="#d62728", label="Static Contiguous")
    ax2.bar([i + w / 2 for i in x], [r["paged_util"] for r in rows], width=w, color="#1f77b4", label="PagedAttention")
    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels)
    ax2.set_ylim(0, 108)
    ax2.set_title("Effective KV Cache Utilization (%)")
    ax2.set_ylabel("Actual Tokens / Allocated Slots (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    chart_path = out_dir / "cuda_7b_m4_paged_capacity.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)
    return {"rows": rows, "chart": str(chart_path)}


def exp_c_continuous_batching_7b(
    model: MiniLLMForCausalLM,
    tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> dict:
    print("\n" + "=" * 80)
    print("[Exp C — M5] High-Concurrency Serving (32 Bimodal Requests, max_num_seqs=16, 7B BF16)")
    print("=" * 80)
    model.set_use_sdpa(True)

    base_prompts = [
        "Explain GPU memory coalescing in CUDA kernels:",
        "What is the difference between HBM and SRAM?",
        "Compare Tensor Parallelism and FSDP2 in distributed training:",
        "Summarize how PagedAttention reduces KV cache fragmentation:",
        "What does arithmetic intensity mean on a roofline plot?",
        "Define Continuous Batching in one concise paragraph:",
        "Why is LLM decode memory-bandwidth bound at small batch sizes?",
        "Explain how RoPE encodes relative token positions:",
    ]
    # 32 bimodal requests: 2 batches of 16, each batch has 2 long (160-192t) + 14 short (16-28t) requests
    rng = random.Random(2026)
    prompts = []
    max_new_list = []
    for i in range(32):
        text = base_prompts[i % len(base_prompts)]
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        prompts.append(tokenizer.encode(formatted))
        if i % 8 == 1:
            max_new_list.append(rng.choice([160, 176, 192]))
        else:
            max_new_list.append(rng.choice([16, 20, 24, 28]))

    print(f"Workload: {len(prompts)} requests | Total output tokens: {sum(max_new_list)}\n")

    # Warmup
    run_static_batching_baseline(model, prompts[:2], [4, 4], batch_size=2, stop_on_eos=False)

    # 1. Sequential (BS=1)
    _, m_seq = run_static_batching_baseline(model, prompts, max_new_list, batch_size=1, stop_on_eos=False)

    # 2. Static Batching (BS=16)
    static_reqs, m_static = run_static_batching_baseline(
        model, prompts, max_new_list, batch_size=16, stop_on_eos=False
    )

    # 3. Continuous Batching (max_num_seqs=16)
    cache_mgr = PagedKVCacheManager(
        config=model.config, num_blocks=512, block_size=16, device=device, dtype=dtype
    )
    engine = ContinuousBatchingEngine(
        model=model, cache_manager=cache_mgr, max_num_seqs=16, max_tokens_per_step=2048
    )
    for p, m in zip(prompts, max_new_list):
        engine.add_request(p, max_new_tokens=m, stop_on_eos=False, arrival_time=0.0)
    cont_reqs, m_cont = engine.run_until_complete()

    print("| Serving Mode | Total Time (s) | Throughput (tok/s) | Avg Latency (ms) | Avg TTFT (ms) | Steps | Avg Active BS |")
    print("|:-------------|---------------:|-------------------:|-----------------:|--------------:|------:|--------------:|")
    for m in (m_seq, m_static, m_cont):
        print(
            f"| {m.mode:20s} | {m.total_time_s:14.2f} | {m.output_throughput_tok_s:18.1f} | "
            f"{m.avg_latency_ms:16.1f} | {m.avg_ttft_ms:13.1f} | {m.num_steps:5d} | {m.avg_active_batch:13.2f} |"
        )

    tp_vs_static = m_cont.output_throughput_tok_s / m_static.output_throughput_tok_s
    tp_vs_seq = m_cont.output_throughput_tok_s / m_seq.output_throughput_tok_s
    lat_drop = (1.0 - m_cont.avg_latency_ms / m_static.avg_latency_ms) * 100.0
    print(
        f"\n  Continuous vs Static Throughput : {tp_vs_static:.2f}x\n"
        f"  Continuous vs Seq Throughput    : {tp_vs_seq:.2f}x\n"
        f"  Avg Latency Reduction vs Static : {lat_drop:.1f}%\n"
        f"  Decode Steps Saved vs Static    : {m_static.num_steps} -> {m_cont.num_steps}"
    )

    # Plot Gantt + Throughput/Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    fig.suptitle(f"Mini-vLLM M5 (Qwen2.5-7B BF16 on {gpu_name}): 32 Bimodal Requests (max_bs=16)", fontsize=12)

    t0_s = min(r.arrival_time for r in static_reqs)
    t0_c = min(r.arrival_time for r in cont_reqs)
    for r in static_reqs:
        start = (r.start_time or r.arrival_time) - t0_s
        dur = (r.finish_time or r.arrival_time) - (r.start_time or r.arrival_time)
        ax1.barh(r.request_id - 0.18, dur, left=start, height=0.34, color="#d62728", alpha=0.72,
                 label="Static Batching (BS=16)" if r.request_id == 0 else None)
    for r in cont_reqs:
        start = (r.start_time or r.arrival_time) - t0_c
        dur = (r.finish_time or r.arrival_time) - (r.start_time or r.arrival_time)
        ax1.barh(r.request_id + 0.18, dur, left=start, height=0.34, color="#2ca02c", alpha=0.88,
                 label="Continuous Batching (max_bs=16)" if r.request_id == 0 else None)
    ax1.set_yticks([r.request_id for r in cont_reqs[::2]])
    ax1.set_yticklabels([f"Req {r.request_id} ({r.max_new_tokens}t)" for r in cont_reqs[::2]], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Elapsed Wall-Clock Time (seconds)")
    ax1.set_title("Execution Timeline Gantt Chart (Zero Tail Bubbles)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")

    modes = ["Sequential\n(BS=1)", "Static\n(BS=16)", "Continuous\n(max_bs=16)"]
    tps = [m_seq.output_throughput_tok_s, m_static.output_throughput_tok_s, m_cont.output_throughput_tok_s]
    lats = [m_seq.avg_latency_ms / 1000.0, m_static.avg_latency_ms / 1000.0, m_cont.avg_latency_ms / 1000.0]
    x = [0, 1, 2]
    w = 0.36
    b1 = ax2.bar([i - w / 2 for i in x], tps, width=w, color="#1f77b4", label="Throughput (tok/s)")
    for rect, val in zip(b1, tps):
        ax2.annotate(f"{val:.0f}", xy=(rect.get_x() + rect.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#1f77b4")
    ax2.set_ylabel("Output Throughput (tokens / sec)", color="#1f77b4")
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar([i + w / 2 for i in x], lats, width=w, color="#ff7f0e", alpha=0.85, label="Avg Latency (s)")
    for rect, val in zip(b2, lats):
        ax2_r.annotate(f"{val:.1f}s", xy=(rect.get_x() + rect.get_width() / 2, val),
                       xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#d95f02")
    ax2_r.set_ylabel("Avg Request Latency (seconds)", color="#ff7f0e")
    ax2.set_title("Throughput (↑) vs Avg Latency (↓)")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    plt.tight_layout()
    chart_path = out_dir / "cuda_7b_m5_continuous_batching.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)
    return {
        "seq": vars(m_seq),
        "static": vars(m_static),
        "continuous": vars(m_cont),
        "tp_vs_static": round(tp_vs_static, 2),
        "tp_vs_seq": round(tp_vs_seq, 2),
        "lat_drop_pct": round(lat_drop, 1),
        "chart": str(chart_path),
    }


@torch.no_grad()
def _eval_ppl(model: MiniLLMForCausalLM, input_ids: torch.Tensor, ref_logits: torch.Tensor | None = None):
    logits = model(input_ids, last_token_only=False)
    loss = F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
    )
    ppl = math.exp(loss.item())
    if ref_logits is None:
        return logits, ppl, 1.0, 1.0
    cos = F.cosine_similarity(logits.float().flatten(), ref_logits.float().flatten(), dim=0).item()
    top1 = (logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    return logits, ppl, cos, top1


def exp_d_quant_and_cross_model_speculative(
    target_model: MiniLLMForCausalLM,
    draft_model_id: str,
    tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> dict:
    print("\n" + "=" * 80)
    print("[Exp D — M6] 7B Quantization (BF16/W8A16/W4A16) + Cross-Model Speculative (0.5B -> 7B)")
    print("=" * 80)
    target_model.set_use_sdpa(True)

    # ---- Part 1: 7B Quantization ----
    eval_passage = (
        "Modern large language model inference is split into two distinct phases: prefill and decode. "
        "During prefill, all prompt tokens are processed in parallel via dense matrix multiplications, "
        "making the phase compute-bound. During autoregressive decode, each step processes only a single "
        "token per sequence while reading the entire model weights and KV cache from high-bandwidth memory, "
        "making decode strictly memory-bandwidth bound. Techniques such as Grouped-Query Attention, "
        "PagedAttention, Continuous Batching, Weight-Only Quantization, and Speculative Decoding directly "
        "target these hardware bottlenecks to maximize serving throughput."
    )
    eval_ids = tokenizer(eval_passage, return_tensors="pt")["input_ids"].to(device)
    ref_logits, ppl_bf16, _, _ = _eval_ppl(target_model, eval_ids)
    mem_bf16 = measure_model_storage(target_model)

    m_int8 = quantize_model_weights(target_model, bits=8)
    _, ppl_int8, cos_int8, top1_int8 = _eval_ppl(m_int8, eval_ids, ref_logits)
    mem_int8 = measure_model_storage(m_int8)
    del m_int8
    torch.cuda.empty_cache()

    m_int4 = quantize_model_weights(target_model, bits=4, group_size=128)
    _, ppl_int4, cos_int4, top1_int4 = _eval_ppl(m_int4, eval_ids, ref_logits)
    mem_int4 = measure_model_storage(m_int4)
    del m_int4
    torch.cuda.empty_cache()

    q_rows = [
        {"name": "BF16 (7B)", "linear_mb": mem_bf16.linear_mb, "total_mb": mem_bf16.total_mb,
         "ratio": 1.0, "total_ratio": 1.0, "ppl": ppl_bf16, "cos": 1.0, "top1": 1.0},
        {"name": "W8A16 (INT8)", "linear_mb": mem_int8.linear_mb, "total_mb": mem_int8.total_mb,
         "ratio": mem_bf16.linear_mb / mem_int8.linear_mb, "total_ratio": mem_bf16.total_mb / mem_int8.total_mb,
         "ppl": ppl_int8, "cos": cos_int8, "top1": top1_int8},
        {"name": "W4A16 (g=128)", "linear_mb": mem_int4.linear_mb, "total_mb": mem_int4.total_mb,
         "ratio": mem_bf16.linear_mb / mem_int4.linear_mb, "total_ratio": mem_bf16.total_mb / mem_int4.total_mb,
         "ppl": ppl_int4, "cos": cos_int4, "top1": top1_int4},
    ]
    print("| Precision | Linear GB | Total GB | Linear Comp | Total Comp | Perplexity | CosSim | Top-1 Agree |")
    print("|:----------|----------:|---------:|------------:|-----------:|-----------:|-------:|------------:|")
    for r in q_rows:
        print(
            f"| {r['name']:13s} | {r['linear_mb']/1024:9.2f} | {r['total_mb']/1024:8.2f} | "
            f"{r['ratio']:10.2f}x | {r['total_ratio']:9.2f}x | {r['ppl']:10.2f} | "
            f"{r['cos']:6.4f} | {r['top1']*100:10.1f}% |"
        )

    # ---- Part 2: REAL Cross-Model Speculative Decoding (Qwen2.5-0.5B -> Qwen2.5-7B) ----
    print(f"\nLoading Draft model: {draft_model_id} ...")
    draft_model = MiniLLMForCausalLM.from_pretrained(draft_model_id, device=device, dtype=dtype)
    draft_model.set_use_sdpa(True)

    prompt = (
        "Write a clear, concise technical explanation of how PagedAttention and Continuous Batching "
        "work together in vLLM to increase GPU utilization during LLM serving:"
    )
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to(device)
    gen_tokens = 128

    # Warmup
    generate_with_kv_cache(target_model, prompt_ids, max_new_tokens=8, stop_on_eos=False)
    speculative_generate(target_model, draft_model, prompt_ids, max_new_tokens=8, gamma=5, stop_on_eos=False)

    ref_out, m_target = generate_with_kv_cache(
        target_model, prompt_ids, max_new_tokens=gen_tokens, stop_on_eos=False
    )

    spec_results = []
    print(f"\n[Cross-Model Speculative Decoding: {draft_model_id} -> Qwen2.5-7B-Instruct, gen={gen_tokens}t]")
    print("| Mode | Throughput (tok/s) | Wall-Clock Speedup | Target Calls | Acceptance | Tok/Target Call | Exact Parity |")
    print("|:-----|-------------------:|-------------------:|-------------:|-----------:|----------------:|:------------:|")
    print(
        f"| Target Only (7B)   | {m_target.throughput_tok_s:18.1f} |              1.00x | {gen_tokens:12d} |     —      |            1.00 |   Baseline   |"
    )
    for gamma in (3, 5, 7):
        spec_out, m_spec = speculative_generate(
            target_model=target_model,
            draft_model=draft_model,
            input_ids=prompt_ids,
            max_new_tokens=gen_tokens,
            gamma=gamma,
            temperature=0.0,
            stop_on_eos=False,
        )
        exact = torch.equal(ref_out, spec_out)
        wall_speedup = m_spec.throughput_tok_s / m_target.throughput_tok_s
        print(
            f"| Spec (gamma={gamma})     | {m_spec.throughput_tok_s:18.1f} | {wall_speedup:17.2f}x | "
            f"{m_spec.target_forward_calls:12d} | {m_spec.acceptance_rate*100:9.1f}% | "
            f"{m_spec.mean_tokens_per_target_call:15.2f} | {'YES' if exact else 'bf16-drift':^12s} |"
        )
        spec_results.append(
            {
                "gamma": gamma,
                "tps": round(m_spec.throughput_tok_s, 1),
                "wall_speedup": round(wall_speedup, 2),
                "target_calls": m_spec.target_forward_calls,
                "acceptance_pct": round(m_spec.acceptance_rate * 100, 1),
                "tok_per_target": round(m_spec.mean_tokens_per_target_call, 2),
                "exact_parity": exact,
            }
        )

    # Save Exp D chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    fig.suptitle(f"Mini-vLLM M6 ({gpu_name}): 7B Quantization & Cross-Model Speculative (0.5B -> 7B)", fontsize=12)

    q_labels = [r["name"] for r in q_rows]
    q_gbs = [r["total_mb"] / 1024.0 for r in q_rows]
    q_ppls = [r["ppl"] for r in q_rows]
    qx = list(range(len(q_rows)))
    qb = ax1.bar(qx, q_gbs, width=0.46, color=["#1f77b4", "#2ca02c", "#ff7f0e"], alpha=0.88)
    for rect, r in zip(qb, q_rows):
        ax1.annotate(
            f"{r['total_mb']/1024:.2f} GB\n({r['total_ratio']:.2f}x)",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold",
        )
    ax1.set_xticks(qx)
    ax1.set_xticklabels(q_labels)
    ax1.set_ylabel("Total Model VRAM (GB)")
    ax1.set_ylim(0, max(q_gbs) * 1.25)
    ax1.set_title("Qwen2.5-7B Weight-Only Quantization: VRAM vs PPL")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1_r = ax1.twinx()
    ax1_r.plot(qx, q_ppls, color="#d62728", marker="D", lw=2, markersize=7, label="Perplexity (↓)")
    ax1_r.set_ylabel("Perplexity (Lower is Better)", color="#d62728")
    ax1_r.set_ylim(min(q_ppls) * 0.85, max(q_ppls) * 1.25)
    ax1_r.legend(loc="upper right")

    s_labels = ["Target Only\n(7B BF16)"] + [f"Spec 0.5B->7B\n(gamma={r['gamma']})" for r in spec_results]
    s_tps = [m_target.throughput_tok_s] + [r["tps"] for r in spec_results]
    sx = list(range(len(s_labels)))
    sb = ax2.bar(sx, s_tps, width=0.48, color=["#7f7f7f", "#9467bd", "#2ca02c", "#1f77b4"], alpha=0.9)
    for idx, (rect, val) in enumerate(zip(sb, s_tps)):
        lbl = f"{val:.1f} tok/s" if idx == 0 else f"{val:.1f} tok/s\n({spec_results[idx-1]['wall_speedup']:.2f}x)"
        ax2.annotate(
            lbl, xy=(rect.get_x() + rect.get_width() / 2, val),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold",
        )
    ax2.set_xticks(sx)
    ax2.set_xticklabels(s_labels)
    ax2.set_ylabel("End-to-End Throughput (tokens / sec)")
    ax2.set_ylim(0, max(s_tps) * 1.25)
    ax2.set_title("Real Wall-Clock Speedup: Speculative Decoding (0.5B -> 7B)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    chart_path = out_dir / "cuda_7b_m6_quant_spec.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)
    return {
        "quantization": q_rows,
        "target_only_tps": round(m_target.throughput_tok_s, 1),
        "speculative": spec_results,
        "chart": str(chart_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Flagship CUDA 7B Benchmark Suite")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_best_device(args.device)
    dtype = get_default_dtype(device)
    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = Path("traces")

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"=== Mini-vLLM Flagship CUDA Benchmark ===")
    print(f"GPU: {gpu_name} | Model: {args.model} | Dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = MiniLLMForCausalLM.from_pretrained(args.model, device=device, dtype=dtype)

    summary = {
        "gpu": gpu_name,
        "model": args.model,
        "dtype": str(dtype),
        "exp_a_m3": exp_a_kv_cache_and_profiler(model, tokenizer, device, dtype, out_dir, trace_dir),
        "exp_b_m4": exp_b_paged_attention_7b(model.config, out_dir),
        "exp_c_m5": exp_c_continuous_batching_7b(model, tokenizer, device, dtype, out_dir),
        "exp_d_m6": exp_d_quant_and_cross_model_speculative(
            model, args.draft_model, tokenizer, device, dtype, out_dir
        ),
    }

    json_path = out_dir / "cuda_7b_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll 4 CUDA 7B experiments complete! Summary saved -> {json_path}")


if __name__ == "__main__":
    main()
