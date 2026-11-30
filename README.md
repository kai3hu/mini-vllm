# Mini-vLLM: From-Scratch Lightweight LLM Inference Engine

A clean, educational yet benchmark-driven LLM inference engine built from scratch in PyTorch (compatible with **Qwen2.5** and **Llama-3** weights on **CUDA**, **Apple Silicon MPS**, and **CPU**).

## Project Roadmap

- [x] **M0**: Project setup, device/memory utilities, PyTorch environment
- [x] **M1**: From-scratch modern Transformer (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) + direct `safetensors` loading + `< 1e-4` numerical parity with HuggingFace
- [ ] **M2**: Standardized benchmark harness (`TTFT`, `TPOT`, `Throughput`, `Peak VRAM`, `torch.profiler`)
- [ ] **M3**: KV Cache implementation + naive vs cached speedup & profiling analysis
- [ ] **M4**: PagedAttention (`BlockManager`, physical KV block pool, block tables, zero fragmentation)
- [ ] **M5**: Continuous Batching Scheduler (iteration-level Prefill/Decode scheduling)
- [ ] **M6**: Weight Quantization (`W8A16`/`W4A16`) or Speculative Decoding + final benchmark charts

## Quickstart

```bash
# Run unit tests + HuggingFace numerical parity check
.venv/bin/pytest -v -s

# Run M1 from-scratch generation on Qwen2.5-0.5B-Instruct
.venv/bin/python scripts/m1_generate.py
```
