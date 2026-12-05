"""Benchmark: Eliminating CPU Launch Overhead with Static CUDA Graphs on RTX PRO 6000 Blackwell!

Directly tests the hypothesis uncovered by `torch.profiler` (Self CPU 113 ms vs Self CUDA 56 ms):
  1. Single-model Decode Progression on Qwen2.5-7B-Instruct (BF16):
     Naive -> Eager KV Cache -> Flash-SDPA KV Cache -> Static CUDA Graph (with Effective HBM BW %!)
  2. Single-model Decode on Qwen2.5-0.5B-Instruct (BF16):
     Eager Flash-SDPA vs Static CUDA Graph (watch CPU-launch-bound 0.5B skyrocket!)
  3. REAL Wall-Clock Cross-Model Speculative Decoding (`CUDA-Graphed 0.5B` -> `CUDA-Graphed 7B`):
     Compares Eager Speculative (CPU-launch-bound) vs CUDA-Graphed Speculative -> TRUE wall-clock speedup!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer

from mini_vllm.cuda_graph import (
    CUDAGraphRunner,
    generate_with_cuda_graph,
    speculative_generate_cuda_graph,
)
from mini_vllm.engine import generate_with_kv_cache
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.quantization import measure_model_storage


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA Graph Decode & Speculative Speedup Benchmark")
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--gen-tokens", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--peak-bw-gbs", type=float, default=1792.0, help="RTX PRO 6000 Blackwell GDDR7 peak GB/s")
    parser.add_argument("--compile", action="store_true", help="Enable TorchInductor Triton fusion inside CUDA Graph")
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Mini-vLLM CUDA Graph Optimization Benchmark ({gpu_name}) ===\n")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    target = MiniLLMForCausalLM.from_pretrained(args.target_model, device=device, dtype=dtype)
    draft = MiniLLMForCausalLM.from_pretrained(args.draft_model, device=device, dtype=dtype)

    target_weight_gb = measure_model_storage(target).total_mb / 1024.0
    draft_weight_gb = measure_model_storage(draft).total_mb / 1024.0

    prompt = (
        "Write a clear, detailed explanation of how CUDA Graphs eliminate CPU kernel launch "
        "overhead during autoregressive LLM decoding, and why this matters even more for "
        "speculative decoding with a small draft model:"
    )
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to(device)
    print(f"Prompt tokens: {prompt_ids.shape[1]} | Generating: {args.gen_tokens} tokens\n")

    # ---- 1. Single-Model Decode Progression (7B & 0.5B) ----
    target.set_use_sdpa(False)
    generate_with_kv_cache(target, prompt_ids, max_new_tokens=8, stop_on_eos=False)
    _, m_7b_eager = generate_with_kv_cache(
        target, prompt_ids, max_new_tokens=args.gen_tokens, max_seq_len=args.max_seq_len, stop_on_eos=False
    )

    target.set_use_sdpa(True)
    generate_with_kv_cache(target, prompt_ids, max_new_tokens=8, stop_on_eos=False)
    ref_7b_ids, m_7b_sdpa = generate_with_kv_cache(
        target, prompt_ids, max_new_tokens=args.gen_tokens, max_seq_len=args.max_seq_len, stop_on_eos=False
    )

    target_cg_1 = CUDAGraphRunner(
        target, max_seq_len=args.max_seq_len, step_tokens=1, use_torch_compile=args.compile
    )
    # Warmup replay
    generate_with_cuda_graph(target_cg_1, prompt_ids, max_new_tokens=8)
    cg_7b_ids, m_7b_cg = generate_with_cuda_graph(target_cg_1, prompt_ids, max_new_tokens=args.gen_tokens)
    parity_7b_cg = torch.equal(ref_7b_ids, cg_7b_ids)

    draft.set_use_sdpa(True)
    generate_with_kv_cache(draft, prompt_ids, max_new_tokens=8, stop_on_eos=False)
    _, m_05b_sdpa = generate_with_kv_cache(
        draft, prompt_ids, max_new_tokens=args.gen_tokens, max_seq_len=args.max_seq_len, stop_on_eos=False
    )
    draft_cg_1 = CUDAGraphRunner(
        draft, max_seq_len=args.max_seq_len, step_tokens=1, use_torch_compile=args.compile
    )
    generate_with_cuda_graph(draft_cg_1, prompt_ids, max_new_tokens=8)
    _, m_05b_cg = generate_with_cuda_graph(draft_cg_1, prompt_ids, max_new_tokens=args.gen_tokens)

    # Effective memory bandwidth achieved during decode: bytes_read_per_token / TPOT
    bw_7b_eager = target_weight_gb / (m_7b_eager.tpot_ms / 1000.0)
    bw_7b_sdpa = target_weight_gb / (m_7b_sdpa.tpot_ms / 1000.0)
    bw_7b_cg = target_weight_gb / (m_7b_cg.tpot_ms / 1000.0)
    bw_05b_cg = draft_weight_gb / (m_05b_cg.tpot_ms / 1000.0)

    print("[Part 1] Single-Model Decode: Eliminating CPU Launch Overhead via Static CUDA Graphs")
    print("| Model & Backend | TPOT (ms) | Throughput (tok/s) | Speedup vs Eager | Effective BW (GB/s) | % Peak GDDR7 |")
    print("|:----------------|----------:|-------------------:|-----------------:|--------------------:|-------------:|")
    print(f"| 7B Eager KV Cache      | {m_7b_eager.tpot_ms:9.2f} | {m_7b_eager.throughput_tok_s:18.1f} |            1.00x | {bw_7b_eager:19.0f} | {bw_7b_eager/args.peak_bw_gbs*100:11.1f}% |")
    print(f"| 7B Flash-SDPA Eager    | {m_7b_sdpa.tpot_ms:9.2f} | {m_7b_sdpa.throughput_tok_s:18.1f} | {m_7b_sdpa.throughput_tok_s/m_7b_eager.throughput_tok_s:15.2f}x | {bw_7b_sdpa:19.0f} | {bw_7b_sdpa/args.peak_bw_gbs*100:11.1f}% |")
    print(f"| **7B Static CUDA Graph**| **{m_7b_cg.tpot_ms:7.2f}** | **{m_7b_cg.throughput_tok_s:16.1f}** | **{m_7b_cg.throughput_tok_s/m_7b_eager.throughput_tok_s:13.2f}x** | **{bw_7b_cg:17.0f}** | **{bw_7b_cg/args.peak_bw_gbs*100:9.1f}%** |")
    print(f"| 0.5B Flash-SDPA Eager  | {m_05b_sdpa.tpot_ms:9.2f} | {m_05b_sdpa.throughput_tok_s:18.1f} |            1.00x | {draft_weight_gb/(m_05b_sdpa.tpot_ms/1000.0):19.0f} | {draft_weight_gb/(m_05b_sdpa.tpot_ms/1000.0)/args.peak_bw_gbs*100:11.1f}% |")
    print(f"| **0.5B Static CUDA Graph**| **{m_05b_cg.tpot_ms:7.2f}** | **{m_05b_cg.throughput_tok_s:16.1f}** | **{m_05b_cg.throughput_tok_s/m_05b_sdpa.throughput_tok_s:13.2f}x** | **{bw_05b_cg:17.0f}** | **{bw_05b_cg/args.peak_bw_gbs*100:9.1f}%** |")
    print(f"  (7B CUDA Graph vs Flash-SDPA exact token parity: {'YES' if parity_7b_cg else 'bf16-drift'})\n")

    # ---- 2. CUDA-Graphed Cross-Model Speculative Decoding (0.5B -> 7B) ----
    print(f"[Part 2] CUDA-Graphed Cross-Model Speculative Decoding (0.5B -> 7B, gen={args.gen_tokens}t)")
    print("| Strategy | Throughput (tok/s) | Speedup vs 7B CG | Speedup vs 7B Eager | Acceptance | Tok/Target | Exact Parity |")
    print("|:---------|-------------------:|-----------------:|--------------------:|-----------:|-----------:|:------------:|")
    print(
        f"| 7B CUDA Graph Baseline | {m_7b_cg.throughput_tok_s:18.1f} |            1.00x | "
        f"{m_7b_cg.throughput_tok_s/m_7b_eager.throughput_tok_s:18.2f}x |     —      |       1.00 |   Baseline   |"
    )

    spec_rows = []
    for gamma in (3, 5, 7):
        target_cg_ver = CUDAGraphRunner(
            target, max_seq_len=args.max_seq_len, step_tokens=gamma + 1, use_torch_compile=args.compile
        )
        # Warmup
        speculative_generate_cuda_graph(target_cg_ver, draft_cg_1, prompt_ids, max_new_tokens=16)
        spec_ids, m_spec = speculative_generate_cuda_graph(
            target_cg_ver, draft_cg_1, prompt_ids, max_new_tokens=args.gen_tokens
        )
        exact = torch.equal(cg_7b_ids, spec_ids)
        sp_vs_cg = m_spec.throughput_tok_s / m_7b_cg.throughput_tok_s
        sp_vs_eager = m_spec.throughput_tok_s / m_7b_eager.throughput_tok_s
        print(
            f"| Spec CG (gamma={gamma})      | {m_spec.throughput_tok_s:18.1f} | {sp_vs_cg:15.2f}x | "
            f"{sp_vs_eager:18.2f}x | {m_spec.acceptance_rate*100:9.1f}% | "
            f"{m_spec.mean_tokens_per_target_call:10.2f} | {'YES' if exact else 'bf16-drift':^12s} |"
        )
        spec_rows.append(
            {
                "gamma": gamma,
                "tps": round(m_spec.throughput_tok_s, 1),
                "speedup_vs_cg": round(sp_vs_cg, 2),
                "speedup_vs_eager": round(sp_vs_eager, 2),
                "acceptance_pct": round(m_spec.acceptance_rate * 100, 1),
                "tok_per_target": round(m_spec.mean_tokens_per_target_call, 2),
                "target_calls": m_spec.target_forward_calls,
                "exact_parity": exact,
            }
        )
        del target_cg_ver
        torch.cuda.empty_cache()

    # Save 2-panel optimization journey chart!
    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle(f"Mini-vLLM Optimization Journey on {gpu_name} (Qwen2.5-7B BF16)", fontsize=12.5)

    # Panel 1: 7B Decode Progression (Eager -> SDPA -> CUDA Graph -> CUDA-Graphed Speculative)
    best_spec = max(spec_rows, key=lambda r: r["tps"])
    p1_labels = [
        "7B Eager\nKV Cache",
        "7B Flash-SDPA\nEager",
        "7B Static\nCUDA Graph",
        f"7B + Spec (0.5B)\nCUDA Graph (g={best_spec['gamma']})",
    ]
    p1_tps = [m_7b_eager.throughput_tok_s, m_7b_sdpa.throughput_tok_s, m_7b_cg.throughput_tok_s, best_spec["tps"]]
    p1_colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"]
    bars = ax1.bar(range(len(p1_labels)), p1_tps, width=0.52, color=p1_colors, alpha=0.9)
    for idx, (rect, val) in enumerate(zip(bars, p1_tps)):
        mult = val / p1_tps[0]
        ax1.annotate(
            f"{val:.1f} tok/s\n({mult:.2f}x)",
            xy=(rect.get_x() + rect.get_width() / 2, val),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold",
        )
    ax1.set_xticks(range(len(p1_labels)))
    ax1.set_xticklabels(p1_labels, fontsize=8.5)
    ax1.set_ylabel("End-to-End Decode Throughput (tokens / sec)")
    ax1.set_ylim(0, max(p1_tps) * 1.25)
    ax1.set_title("Qwen2.5-7B Single-Request Throughput Ladder")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Why CUDA Graphs Unlock Speculative Decoding (0.5B Draft Eager vs CUDA Graph)
    p2_labels = ["0.5B Draft\nEager SDPA", "0.5B Draft\nCUDA Graph", "7B Target\nEager SDPA", "7B Target\nCUDA Graph"]
    p2_tpot = [m_05b_sdpa.tpot_ms, m_05b_cg.tpot_ms, m_7b_sdpa.tpot_ms, m_7b_cg.tpot_ms]
    p2_colors = ["#ff9896", "#2ca02c", "#aec7e8", "#1f77b4"]
    b2 = ax2.bar(range(len(p2_labels)), p2_tpot, width=0.5, color=p2_colors, alpha=0.9)
    for rect, val in zip(b2, p2_tpot):
        ax2.annotate(
            f"{val:.2f} ms",
            xy=(rect.get_x() + rect.get_width() / 2, val),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold",
        )
    ax2.set_xticks(range(len(p2_labels)))
    ax2.set_xticklabels(p2_labels, fontsize=8.5)
    ax2.set_ylabel("TPOT (ms / token) — Lower is Better")
    ax2.set_ylim(0, max(p2_tpot) * 1.25)
    ax2.set_title("CPU Launch Overhead Eliminated: Eager vs CUDA Graph TPOT")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    chart_path = out_dir / "cuda_7b_cudagraph_ladder.png"
    plt.savefig(chart_path, dpi=160)
    plt.close(fig)

    summary = {
        "gpu": gpu_name,
        "target_weight_gb": round(target_weight_gb, 2),
        "draft_weight_gb": round(draft_weight_gb, 2),
        "7b_eager_tps": round(m_7b_eager.throughput_tok_s, 1),
        "7b_eager_tpot_ms": round(m_7b_eager.tpot_ms, 2),
        "7b_sdpa_tps": round(m_7b_sdpa.throughput_tok_s, 1),
        "7b_sdpa_tpot_ms": round(m_7b_sdpa.tpot_ms, 2),
        "7b_cg_tps": round(m_7b_cg.throughput_tok_s, 1),
        "7b_cg_tpot_ms": round(m_7b_cg.tpot_ms, 2),
        "7b_cg_bw_gbs": round(bw_7b_cg, 1),
        "7b_cg_bw_pct": round(bw_7b_cg / args.peak_bw_gbs * 100.0, 1),
        "05b_sdpa_tps": round(m_05b_sdpa.throughput_tok_s, 1),
        "05b_sdpa_tpot_ms": round(m_05b_sdpa.tpot_ms, 2),
        "05b_cg_tps": round(m_05b_cg.throughput_tok_s, 1),
        "05b_cg_tpot_ms": round(m_05b_cg.tpot_ms, 2),
        "speculative_cg": spec_rows,
        "chart": str(chart_path),
    }
    json_path = out_dir / "cuda_7b_cudagraph_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved CUDA Graph ladder chart -> {chart_path}")
    print(f"Saved summary -> {json_path}")


if __name__ == "__main__":
    main()
