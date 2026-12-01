"""Weight-Only Quantization (W8A16 per-channel & bit-packed W4A16 per-group) (Milestone 6).

Implements industry-standard post-training weight-only quantization from scratch:
  - Int8WeightOnlyLinear (W8A16): Per-output-channel symmetric quantization (1 byte/weight).
  - Int4WeightOnlyLinear (W4A16): Per-group (e.g. group_size=128) symmetric quantization with
    TRUE 4-bit bit-packing (2 weights packed into 1 uint8 byte -> 0.5 bytes/weight!).

Systems trade-off note (classic ML Infra interview talking point):
  - Weight-only quantization immediately cuts Transformer linear weight VRAM by ~2x (INT8) and
    ~3.6x (INT4), unlocking larger models or larger KV-cache batch sizes on limited VRAM.
  - Achieving wall-clock *speedup* in W4A16 decode requires a fused CUDA/Triton dequant-GEMV
    kernel (like Marlin / AWQ) that unpacks INT4 -> FP16 inside GPU registers on the fly,
    avoiding writing the full dequantized FP16 matrix back to HBM (which we explore in Project 2!).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT8 weight-only linear layer (W8A16)."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "Int8WeightOnlyLinear":
        w = linear.weight.detach().to(torch.float32)  # [out, in]
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        qweight = torch.round(w / scale).clamp(-128, 127).to(torch.int8)

        layer = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        layer.qweight.copy_(qweight)
        layer.scale.copy_(scale.to(linear.weight.dtype))
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.detach().to(linear.weight.dtype))
        return layer.to(linear.weight.device)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return self.qweight.to(dtype) * self.scale.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class Int4WeightOnlyLinear(nn.Module):
    """Per-group symmetric bit-packed INT4 weight-only linear layer (W4A16).

    Two 4-bit weights (stored as unsigned [0, 15] = signed [-8, 7] + 8) are packed into a
    single `uint8` byte: `byte = low_nibble | (high_nibble << 4)`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError(f"in_features must be even for INT4 packing, got {in_features}")
        # Fallback cleanly if in_features is smaller than requested group_size
        eff_group_size = group_size if (in_features % group_size == 0) else in_features
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = eff_group_size
        self.num_groups = in_features // eff_group_size

        self.register_buffer(
            "qweight_packed", torch.empty((out_features, in_features // 2), dtype=torch.uint8)
        )
        self.register_buffer(
            "scales", torch.empty((out_features, self.num_groups, 1), dtype=torch.float16)
        )
        if has_bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "Int4WeightOnlyLinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            group_size=group_size,
            has_bias=linear.bias is not None,
        )
        w = linear.weight.detach().to(torch.float32)  # [out, in]
        w_grouped = w.view(layer.out_features, layer.num_groups, layer.group_size)

        # Symmetric quantization to signed [-7, 7] -> shift by +8 into unsigned [1, 15]
        # (Using [-7, 7] avoids asymmetric clipping bias at -8 vs +7)
        scales = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        q_signed = torch.round(w_grouped / scales).clamp(-8, 7).to(torch.int16)
        q_unsigned = (q_signed + 8).to(torch.uint8).view(layer.out_features, layer.in_features)

        # Bit-pack adjacent pairs along in_features: 2 x 4-bit -> 1 uint8 byte
        low = q_unsigned[:, 0::2] & 0x0F
        high = (q_unsigned[:, 1::2] & 0x0F) << 4
        packed = low | high

        layer.qweight_packed.copy_(packed)
        layer.scales.copy_(scales.to(linear.weight.dtype))
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.detach().to(linear.weight.dtype))
        return layer.to(linear.weight.device)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        # Unpack low and high nibbles back to [out, in]
        low = (self.qweight_packed & 0x0F).to(torch.int16) - 8
        high = ((self.qweight_packed >> 4) & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack((low, high), dim=-1).reshape(
            self.out_features, self.num_groups, self.group_size
        )
        w = unpacked.to(dtype) * self.scales.to(dtype)
        return w.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


@dataclass
class QuantizationMemoryReport:
    """Breakdown of parameter + buffer memory before/after weight-only quantization."""

    linear_mb: float
    other_mb: float  # Embeddings, RMSNorm, tied/untied lm_head
    total_mb: float


def measure_model_storage(model: nn.Module) -> QuantizationMemoryReport:
    """Measure exact tensor storage (parameters + persistent buffers, deduplicating tied weights)."""
    seen_ptrs: set[int] = set()
    linear_bytes = 0
    other_bytes = 0

    for module_name, module in model.named_modules():
        is_block_linear = (
            isinstance(module, (nn.Linear, Int8WeightOnlyLinear, Int4WeightOnlyLinear))
            and module_name != "lm_head"
        )
        for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
            ptr = tensor.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            nbytes = tensor.numel() * tensor.element_size()
            if is_block_linear:
                linear_bytes += nbytes
            else:
                other_bytes += nbytes

    return QuantizationMemoryReport(
        linear_mb=linear_bytes / (1024 ** 2),
        other_mb=other_bytes / (1024 ** 2),
        total_mb=(linear_bytes + other_bytes) / (1024 ** 2),
    )


def quantize_model_weights(
    model: nn.Module,
    bits: int = 4,
    group_size: int = 128,
    inplace: bool = False,
) -> nn.Module:
    """Replace all Transformer block nn.Linear layers with W8A16 or W4A16 quantized layers.

    Keeps `embed_tokens`, `RMSNorm`, and `lm_head` at full precision (standard production practice).
    """
    if bits not in (4, 8):
        raise ValueError(f"Supported quantization bits are 4 or 8, got {bits}")

    target_model = model if inplace else copy.deepcopy(model)
    for layer in target_model.model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, attr)
            q_layer = (
                Int8WeightOnlyLinear.from_linear(orig)
                if bits == 8
                else Int4WeightOnlyLinear.from_linear(orig, group_size=group_size)
            )
            setattr(layer.self_attn, attr, q_layer)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(layer.mlp, attr)
            q_layer = (
                Int8WeightOnlyLinear.from_linear(orig)
                if bits == 8
                else Int4WeightOnlyLinear.from_linear(orig, group_size=group_size)
            )
            setattr(layer.mlp, attr, q_layer)
    return target_model
