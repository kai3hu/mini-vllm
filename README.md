# Mini-vLLM: From-Scratch Lightweight LLM Inference Engine

A clean, educational yet benchmark-driven LLM inference engine built from scratch in PyTorch (compatible with **Qwen2.5** and **Llama-3** weights on **CUDA**, **Apple Silicon MPS**, and **CPU**).

## Project Roadmap

- [x] **M0**: Project setup, device/memory utilities, PyTorch environment
- [x] **M1**: From-scratch modern Transformer (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) + direct `safetensors` loading + `0.00e+00` numerical parity with HuggingFace
- [x] **M2**: Standardized benchmark harness (`TTFT`, `TPOT`, `Throughput`, `Peak VRAM`, `torch.profiler`)
- [x] **M3**: Pre-allocated contiguous KV Cache (`O(1)` in-place update) + Naive vs Cached scaling benchmark & profiler analysis
- [x] **M4**: PagedAttention (`BlockAllocator`, `PagedKVCacheManager`, packed ragged batching, 97% KV utilization & 8.6x–14x concurrent batch capacity)
- [x] **M5**: Continuous Batching Scheduler (iteration-level mixed Prefill/Decode, LIFO preemption & recomputation, **2.44x throughput** & **69.5% latency reduction** vs Static Batching)
- [ ] **M6**: Weight Quantization (`W8A16`/`W4A16`) or Speculative Decoding + final benchmark charts

## Quickstart

```bash
# Run all 17 unit & parity tests (layers, HF parity, KV cache, PagedAttention, Continuous Batching)
.venv/bin/pytest -v -s

# Run M1 from-scratch generation on Qwen2.5-0.5B-Instruct
.venv/bin/python scripts/m1_generate.py

# Run M2/M3 Naive vs KV-Cache benchmark + torch.profiler analysis
.venv/bin/python scripts/benchmark_m2_m3.py --gen-lengths 32 64 128 256

# Run M4 Static KV Cache vs PagedAttention capacity & latency benchmark
.venv/bin/python scripts/benchmark_m4_paged.py --block-size 16 --max-new-tokens 128

# Run M5 Sequential vs Static vs Continuous Batching benchmark + Gantt chart
.venv/bin/python scripts/benchmark_m5_continuous_batching.py --max-num-seqs 4 --block-size 16
```

## M3 Benchmark Snapshot (`Qwen2.5-0.5B-Instruct`, FP16, Apple Silicon MPS)

| Gen Len | Naive TPOT (ms) | KV-Cache TPOT (ms) | Naive TPS | KV-Cache TPS | Speedup | Static KV Util (`max_len=2048`) | Exact Parity |
|--------:|----------------:|-------------------:|----------:|-------------:|--------:|--------------------------------:|:------------:|
| 32 | 40.06 | 43.13 | 24.8 | 23.2 | 0.93x | 3.2% | YES |
| 64 | 55.28 | 30.02 | 18.1 | 32.8 | 1.81x | 4.8% | YES |
| 128 | 90.61 | 31.65 | 11.1 | 31.3 | 2.83x | 7.9% | YES |
| 256 | 150.48 | 34.11 | 6.7 | 29.2 | **4.39x** | 14.2% | YES |
