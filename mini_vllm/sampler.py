"""Token sampling strategies: Greedy, Temperature, Top-k, and Top-p (Nucleus)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample next token IDs from last-step logits.

    Args:
        logits: [B, vocab_size] raw unnormalized log-probabilities.
        temperature: 0.0 means deterministic greedy decoding (argmax).
        top_k: Keep only the top-k highest-probability tokens (0 disables).
        top_p: Keep smallest set of tokens whose cumulative prob >= top_p (1.0 disables).

    Returns:
        next_tokens: [B, 1] integer token IDs.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # Always sample in fp32 for numerical stability
    scaled = logits.to(torch.float32) / temperature

    if top_k > 0:
        top_k = min(top_k, scaled.shape[-1])
        kth_values = torch.topk(scaled, top_k, dim=-1).values[..., -1, None]
        scaled = scaled.masked_fill(scaled < kth_values, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Mask tokens after cumulative probability exceeds top_p (always keep top-1 token)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        # Scatter mask back to original vocabulary indices
        mask = torch.zeros_like(scaled, dtype=torch.bool)
        mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
        scaled = scaled.masked_fill(mask, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)
