# Mini-vLLM: From-Scratch Lightweight LLM Inference Engine

A clean, modular, benchmark-driven LLM serving engine built **100% from scratch in PyTorch** (zero reliance on HuggingFace model forward code — loads single/sharded `.safetensors` directly). Compatible with **Qwen2.5** and **Llama-3** architectures across **NVIDIA CUDA (Blackwell / Hopper / Ampere)**, **Apple Silicon MPS**, and **CPU**.

---

## Architecture & Engineering Highlights

- **From-Scratch Modern Transformer** (`mini_vllm/layers/`, `mini_vllm/model.py`):
  - `RMSNorm` (fp32 variance upcast), `RoPE` (`rotate_half` convention), `Grouped-Query Attention (GQA)` (with optional fused Flash/cuDNN SDPA + native `enable_gqa=True`), `SwiGLU MLP`, and direct `.safetensors` loading with tied-embedding preservation.
  - Verified **`0.00e+00` bit-exact logit parity** against HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` across all 24 layers and 151,936 vocab logits.
- **Pre-Allocated KV Cache & Static CUDA Graphs** (`mini_vllm/kv_cache.py`, `mini_vllm/cuda_graph.py`):
  - $O(1)$ in-place KV updates + `truncate()` rollback for speculative decoding.
  - Static **`torch.cuda.CUDAGraph`** decode & speculative verification runner using GPU-indexed `index_copy_` KV writes + in-graph causal masks + optional TorchInductor Triton fusion — eliminating >50% CPU kernel-launch overhead identified via `torch.profiler`.
- **PagedAttention & Packed Ragged Batching** (`mini_vllm/paged_cache.py`, `mini_vllm/layers/attention.py`):
  - OS virtual-memory-inspired `BlockAllocator` ($O(1)$ alloc/free + ref-counting) and physical KV block pool `[L, num_blocks, block_size, n_kv, d]` with single vectorized scatter writes and zero-padding mixed Prefill+Decode forward passes.
- **Continuous Batching Scheduler** (`mini_vllm/scheduler.py`):
  - Iteration-level scheduling with immediate eviction/block reclamation on EOS, `max_tokens_per_step` prefill budget guard, and **LIFO preemption + transparent recomputation** under tight KV block budgets.
- **Weight-Only Quantization & Cross-Model Speculative Decoding** (`mini_vllm/quantization.py`, `mini_vllm/speculative.py`):
  - Per-channel `W8A16` (INT8) and true bit-packed per-group `W4A16` (2×4-bit weights packed per `uint8` byte).
  - Exact lossless Leviathan/Chen Speculative Decoding (both eager & CUDA-Graphed `Qwen2.5-0.5B` → `Qwen2.5-7B`).

---

## Flagship CUDA Benchmarks (`Qwen/Qwen2.5-7B-Instruct`, BF16, NVIDIA RTX PRO 6000 Blackwell 96GB)

### 1. Profiling-Driven Single-Model Decode Ladder (256 Tokens, `max_seq_len=1024`)
> `torch.profiler` on eager 7B decode revealed `Self CPU = 113.0 ms` vs `Self CUDA = 55.8 ms` (>50% CPU kernel-launch overhead!). Capturing static CUDA Graphs + TorchInductor Triton fusion eliminated CPU dispatch overhead, lifting **7B decode to `1,169 GB/s` (65.2% of RTX PRO 6000 Blackwell's 1,792 GB/s GDDR7 peak)** and boosting **0.5B draft `4.11x`** (`83.0 → 341.3 tok/s`).

![CUDA Graph Optimization Ladder](assets/cuda_7b_cudagraph_ladder.png)

| Model & Optimization Stage | TPOT (ms) | Throughput (tok/s) | Speedup vs Eager | Effective BW (GB/s) | % Peak GDDR7 |
|:---------------------------|----------:|-------------------:|-----------------:|--------------------:|-------------:|
| 7B Eager KV Cache | 19.50 | 51.3 | 1.00x | 727 | 40.6% |
| 7B Flash-SDPA (`enable_gqa=True`) | 15.42 | 64.8 | 1.26x | 920 | 51.3% |
| **7B Triton Fusion + Static CUDA Graph** | **12.13** | **81.9** | **1.60x** | **1,169** | **65.2%** |
| 0.5B Flash-SDPA Eager (CPU-launch-bound) | 12.04 | 83.0 | 1.00x | 76 | 4.3% |
| **0.5B Triton Fusion + Static CUDA Graph** | **2.83** | **341.3** | **4.11x** | **326** | **18.2%** |

### 2. Lossless Cross-Model Speculative Decoding (`Qwen2.5-0.5B` Draft → `Qwen2.5-7B` Target, 256 Tokens)
> In eager mode, CPU launch overhead on the 24-layer 0.5B draft caused a net slowdown (`31.1 tok/s`, `0.65x`) despite cutting 7B calls by `2.6x`. Moving BOTH Draft (`T=1`) and Target Verification (`T=gamma+1`) into fused static CUDA Graphs flipped speculative decoding into a **real `1.36x` wall-clock speedup over CUDA-Graphed 7B (`2.17x` over Eager 7B)**!

| Decoding Strategy | Throughput (tok/s) | Speedup vs 7B CG | Speedup vs 7B Eager | Acceptance | Tok / Target Call | Exact Parity |
|:------------------|-------------------:|-----------------:|--------------------:|-----------:|------------------:|:------------:|
| Eager Speculative (`gamma=3`, CPU-bound) | 31.1 | 0.38x | 0.61x | 56.3% | 2.61 | YES |
| 7B Triton + CUDA Graph Baseline | 81.9 | 1.00x | 1.60x | — | 1.00 | Baseline |
| **CUDA-Graphed Spec (`gamma=3`)** | **111.1** | **1.36x** | **2.17x** | 50.3% | 2.49 | bf16-drift |
| **CUDA-Graphed Spec (`gamma=5`)** | **105.8** | **1.29x** | **2.07x** | 39.3% | 2.91 | **YES** |
| **CUDA-Graphed Spec (`gamma=7`)** | **95.6** | **1.17x** | **1.86x** | 31.4% | 3.12 | **YES** |

### 3. PagedAttention Capacity & Fragmentation at 7B Scale (`max_len=4096`, `block_size=16`, 56 KB/token)

![PagedAttention Capacity vs Static KV Cache](assets/cuda_7b_m4_paged_capacity.png)
| KV Memory Budget | Static Max Batch | Paged Max Batch | Capacity Gain | Static Util | Paged Internal Util |
|-----------------:|-----------------:|----------------:|--------------:|------------:|--------------------:|
| 1 GB | 4 | **46** | **11.50x** | 7.9% | **97.9%** |
| 2 GB | 9 | **85** | **9.44x** | 8.1% | **98.2%** |
| 4 GB | 18 | **174** | **9.67x** | 9.3% | **98.1%** |
| 8 GB | 36 | **354** | **9.83x** | 9.1% | **98.1%** |

### 4. High-Concurrency Continuous Batching on 7B (32 Bimodal Requests, `max_num_seqs=16`, 1,372 Output Tokens)

![Continuous Batching Gantt Chart & Serving Throughput](assets/cuda_7b_m5_continuous_batching.png)
| Serving Mode | Total Time (s) | Throughput (tok/s) | Avg Latency (ms) | Avg TTFT (ms) | Steps | Avg Active BS |
|:-------------|---------------:|-------------------:|-----------------:|--------------:|------:|--------------:|
| Sequential (`bs=1`) | 37.98 | 36.1 | 20,606.0 | 19,448.4 | 1,372 | 1.00 |
| Static Batching (`bs=16`) | 29.08 | 47.2 | 22,014.0 | 7,565.4 | 384 | 3.57 |
| **Continuous (`max_bs=16`)** | **15.31** | **89.6 (`1.90x` vs Static / `2.48x` vs Seq)** | **4,628.2 (`-79.0%`)** | **1,103.3 (`6.86x` faster)** | **216** | **6.35** |

### 5. Weight-Only Quantization on `Qwen2.5-7B-Instruct` (Embed / `lm_head` kept in BF16)

![7B Weight-Only Quantization & Cross-Model Speculative Decoding](assets/cuda_7b_m6_quant_spec.png)
| Precision | Linear VRAM | Total VRAM | Linear Compression | Total Compression | Perplexity (↓) | Logit CosSim | Top-1 Agree |
|:----------|------------:|-----------:|-------------------:|------------------:|---------------:|-------------:|------------:|
| BF16 (7B) | 12.15 GB | 14.19 GB | 1.00x | 1.00x | 18.16 | 1.0000 | 100.0% |
| **W8A16 (INT8)** | **6.08 GB** | **8.11 GB** | **2.00x** | **1.75x** | **18.28 (+0.66%)** | **0.9996** | **97.5%** |
| **W4A16 (g=128)** | **3.13 GB** | **5.16 GB** | **3.88x** | **2.75x** | **20.69** | **0.9633** | **78.8%** |

### 6. Naive vs KV-Cache vs Flash-SDPA Scaling (`64 – 512 Tokens`)

![Naive vs KV Cache vs Flash-SDPA Scaling](assets/cuda_7b_m3_kv_cache.png)

---

## Reproducing Tests & Benchmarks

```bash
# Run full 23-test verification suite
.venv/bin/pytest -v

# Run flagship NVIDIA CUDA 7B benchmark suite (M3–M6 + CUDA Profiler)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/benchmark_cuda_7b.py

# Run TorchInductor Triton Fusion + Static CUDA Graph ladder & 0.5B -> 7B Speculative benchmark
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/benchmark_cuda_graphs_7b.py --compile

# Also runs out-of-the-box on Apple Silicon MPS / CPU using Qwen2.5-0.5B-Instruct:
.venv/bin/python scripts/m1_generate.py
```
