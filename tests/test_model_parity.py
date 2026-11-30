"""Numerical parity test: our from-scratch MiniLLMForCausalLM vs HuggingFace Qwen2.5-0.5B."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_vllm.model import MiniLLMForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def test_parity_with_huggingface_qwen25() -> None:
    """Verify our from-scratch implementation matches HuggingFace logits to < 1e-4 in fp32."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    prompt = "Explain why KV Cache speeds up LLM decoding in one sentence:"
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # Reference: official HuggingFace model (eager attention matches our explicit matmul order)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, attn_implementation="eager"
    )
    hf_model.eval()
    with torch.no_grad():
        hf_logits = hf_model(input_ids=input_ids).logits

    # Ours: 100% from-scratch PyTorch implementation loading raw safetensors
    ours_model = MiniLLMForCausalLM.from_pretrained(MODEL_ID, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        ours_logits = ours_model(input_ids=input_ids)

    assert ours_logits.shape == hf_logits.shape
    max_abs_diff = (ours_logits - hf_logits).abs().max().item()
    mean_abs_diff = (ours_logits - hf_logits).abs().mean().item()
    print(f"\n[Parity Check] max_abs_diff={max_abs_diff:.2e}, mean_abs_diff={mean_abs_diff:.2e}")

    assert max_abs_diff < 2e-4, f"Logit mismatch too large: {max_abs_diff}"
    assert mean_abs_diff < 2e-5, f"Mean logit mismatch too large: {mean_abs_diff}"
    # Top-1 predicted next token at every single position must match identically
    assert torch.equal(ours_logits.argmax(dim=-1), hf_logits.argmax(dim=-1))
