# Mini-vLLM: From-Scratch Lightweight LLM Inference Engine

A clean, modular, benchmark-driven LLM serving engine built **100% from scratch in PyTorch** (zero reliance on HuggingFace model forward code — loads raw `.safetensors` directly). Compatible with **Qwen2.5** and **Llama-3** architectures across **NVIDIA CUDA**, **Apple Silicon MPS**, and **CPU**.

---

## Architecture & Engineering Highlights

- **From-Scratch Modern Transformer** (`mini_vllm/layers/`, `mini_vllm/model.py`):
  - `RMSNorm` (fp32 variance upcast), `RoPE` (exact `rotate_half` convention), `Grouped-Query Attention (GQA)`, `SwiGLU MLP`, direct single/sharded `.safetensors` weight loading with tied-embedding preservation.
  - Verified **`0.00e+00` bit-exact logit parity** against official HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` across all 24 layers and 151,936 vocab logits.
- **Pre-Allocated Contiguous KV Cache** (`mini_vllm/kv_cache.py`):
  - $O(1)$ in-place slice writes eliminating `torch.cat` allocator churn and $O(N^2)$ recomputation, plus $O(1)$ `truncate()` rollback for speculative decoding.
- **PagedAttention & Packed Ragged Batching** (`mini_vllm/paged_cache.py`, `mini_vllm/layers/attention.py`):
  - OS virtual-memory-inspired `BlockAllocator` ($O(1)$ alloc/free + ref-counting) and physical KV block pool `[L, num_blocks, block_size, n_kv, d]` with single vectorized scatter writes.
  - Zero-padding packed forward pass supporting mixed Prefill + Decode sequences in the same step.
- **Continuous Batching Scheduler** (`mini_vllm/scheduler.py`):
  - Iteration-level scheduling with immediate eviction/reclamation on EOS, `max_tokens_per_step` prefill budget guard, and **LIFO preemption + transparent recomputation** under tight KV block budgets.
- **Weight-Only Quantization & Lossless Speculative Decoding** (`mini_vllm/quantization.py`, `mini_vllm/speculative.py`):
  - Per-channel `W8A16` (INT8) and true bit-packed per-group `W4A16` (2×4-bit weights packed per `uint8` byte).
  - Exact Leviathan/Chen Speculative Decoding with parallel target verification, greedy/stochastic residual rejection sampling, and $O(1)$ KV cache rollback.

---

## Benchmark Results (`Qwen/Qwen2.5-0.5B-Instruct`, FP16, Apple Silicon MPS)

> Every script supports `--model Qwen/Qwen2.5-7B-Instruct --device cuda` for direct NVIDIA GPU benchmarking.

### 1. M3: Naive vs Pre-Allocated KV Cache (`max_seq_len=2048`)
| Gen Len | Naive TPOT (ms) | KV-Cache TPOT (ms) | Naive TPS | KV-Cache TPS | Speedup | Static KV Util | Exact Parity |
|--------:|----------------:|-------------------:|----------:|-------------:|--------:|---------------:|:------------:|
| 32 | 40.06 | 43.13 | 24.8 | 23.2 | 0.93x | 3.2% | YES |
| 64 | 55.28 | 30.02 | 18.1 | 32.8 | 1.81x | 4.8% | YES |
| 128 | 90.61 | 31.65 | 11.1 | 31.3 | 2.83x | 7.9% | YES |
| 256 | 150.48 | 34.11 | 6.7 | 29.2 | **4.39x** | 14.2% | YES |

### 2. M4: Static KV Cache (`max_len=2048`) vs PagedAttention (`block_size=16`)
| KV Budget | Static Max Batch | Paged Max Batch | Capacity Gain | Static Util | Paged Internal Util |
|----------:|-----------------:|----------------:|--------------:|------------:|--------------------:|
| 64 MB | 2 | **28** | **14.00x** | 11.2% | **96.5%** |
| 128 MB | 5 | **50** | **10.00x** | 12.2% | **96.8%** |
| 256 MB | 10 | **93** | **9.30x** | 10.1% | **97.0%** |
| 512 MB | 21 | **181** | **8.62x** | 8.8% | **97.2%** |

### 3. M5: Sequential vs Static Batching vs Continuous Batching (12 Bimodal Requests, 488 Output Tokens)
| Serving Mode | Total Time (s) | Throughput (tok/s) | Avg Latency (ms) | Avg TTFT (ms) | Steps | Avg Active BS |
|:-------------|---------------:|-------------------:|-----------------:|--------------:|------:|--------------:|
| Sequential (`bs=1`) | 29.69 | 16.4 | 16,706.5 | 14,358.1 | 488 | 1.00 |
| Static Batch (`bs=4`) | 51.34 | 9.5 | 34,338.4 | 17,650.6 | 312 | 1.56 |
| **Continuous (`max_bs=4`)** | **21.03** | **23.2 (2.44x vs Static)** | **10,479.7 (-69.5%)** | **4,688.3** | **156** | **3.13** |

### 4. M6: Weight-Only Quantization & Speculative Decoding
| Precision | Linear MB | Compression | Total MB | Perplexity | Logit CosSim | Top-1 Agree |
|:----------|----------:|------------:|---------:|-----------:|-------------:|------------:|
| FP16 | 682.6 | 1.00x | 942.3 | 42.45 | 1.00000 | 100.0% |
| **W8A16 (INT8)** | **341.9** | **2.00x** | 601.6 | **42.57** | **0.99890** | **97.5%** |
| **W4A16 (g=128)** | **176.0** | **3.88x** | 435.7 | 56.22 | 0.90504 | 70.3% |

- **Speculative Decoding (`gamma=4`, 64 tokens)**:
  - `W4A16 Draft → FP16 Target`: `41.1%` acceptance → **`2.46x` fewer Target calls** (`64 → 26`)
  - `W8A16 Draft → FP16 Target`: `89.1%` acceptance → **`4.00x` fewer Target calls** (`64 → 16`)

---

## Reproducing Tests & Benchmarks

```bash
# Run full 23-test verification suite (layers, HF parity, KV cache, PagedAttention, Scheduler, Quant & Spec)
.venv/bin/pytest -v

# Individual milestone benchmarks & charts
.venv/bin/python scripts/m1_generate.py
.venv/bin/python scripts/benchmark_m2_m3.py --gen-lengths 32 64 128 256
.venv/bin/python scripts/benchmark_m4_paged.py --block-size 16 --max-new-tokens 128
.venv/bin/python scripts/benchmark_m5_continuous_batching.py --max-num-seqs 4 --block-size 16
.venv/bin/python scripts/benchmark_m6_quant_spec.py --group-size 128 --gen-tokens 64 --gamma 4
```
