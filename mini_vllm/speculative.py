"""Lossless Speculative Decoding (Leviathan et al. / Chen et al.) with O(1) KV Cache Rollback (M6).

Core insight (favorite LLM Inference interview question!):
  - Standard autoregressive decode is memory-bandwidth bound: reading model weights from HBM once
    produces only 1 token!
  - Speculative Decoding uses a tiny/fast Draft model to propose `gamma` tokens, then runs ONE
    parallel Target forward pass over all `gamma + 1` tokens simultaneously (almost the same latency
    as 1 decode step!).
  - Exact Rejection Sampling mathematically guarantees the output distribution is **100% identical**
    to sampling from the Target model alone — zero quality degradation!
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_vllm.device import sync_device
from mini_vllm.kv_cache import KVCache
from mini_vllm.model import MiniLLMForCausalLM


@dataclass
class SpeculativeMetrics:
    """Telemetry for evaluating Speculative Decoding efficiency."""

    generated_tokens: int
    gamma: int
    total_draft_tokens: int
    accepted_draft_tokens: int
    acceptance_rate: float
    target_forward_calls: int
    draft_forward_calls: int
    mean_tokens_per_target_call: float
    total_time_ms: float
    throughput_tok_s: float


def _logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return F.softmax(logits.to(torch.float32) / temperature, dim=-1)


@torch.no_grad()
def speculative_generate(
    target_model: MiniLLMForCausalLM,
    draft_model: MiniLLMForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    stop_on_eos: bool = True,
) -> tuple[torch.Tensor, SpeculativeMetrics]:
    """Run lossless Speculative Decoding with KV Cache rollback on rejections.

    Args:
        target_model: Larger, accurate target LLM (batch_size=1).
        draft_model: Smaller/faster draft LLM sharing the same vocabulary/tokenizer.
        input_ids: [1, prompt_len] input token IDs.
        max_new_tokens: Maximum number of new tokens to generate.
        gamma: Number of speculative draft tokens proposed per target verification pass.
        temperature: 0.0 for deterministic greedy (bit-exact parity with target greedy!),
            > 0.0 for exact stochastic rejection sampling.
        stop_on_eos: Whether to stop on target_model.config.eos_token_id.
    """
    assert input_ids.shape[0] == 1, "Speculative decoding currently supports batch_size=1."
    device = input_ids.device
    target_dtype = next(target_model.parameters()).dtype
    draft_dtype = next(draft_model.parameters()).dtype
    eos_id = target_model.config.eos_token_id

    prompt_len = input_ids.shape[1]
    max_seq_len = prompt_len + max_new_tokens + gamma + 4

    target_cache = KVCache(target_model.config, 1, max_seq_len, device=device, dtype=target_dtype)
    draft_cache = KVCache(draft_model.config, 1, max_seq_len, device=device, dtype=draft_dtype)

    sync_device(device)
    t_start = time.perf_counter()

    # ---- Step 0: Prefill BOTH Target and Draft on the prompt ----
    # Target gives us our very first verified token immediately!
    target_logits = target_model(input_ids, kv_cache=target_cache, last_token_only=True)[:, -1, :]
    _ = draft_model(input_ids, kv_cache=draft_cache, last_token_only=True)
    target_calls = 1
    draft_calls = 1

    if temperature <= 0.0:
        first_token = torch.argmax(target_logits, dim=-1, keepdim=True)  # [1, 1]
    else:
        first_token = torch.multinomial(_logits_to_probs(target_logits, temperature), num_samples=1)

    generated: list[int] = [first_token.item()]
    total_drafted = 0
    total_accepted = 0

    if stop_on_eos and generated[-1] == eos_id:
        sync_device(device)
        total_s = time.perf_counter() - t_start
        out = torch.cat([input_ids, first_token], dim=1)
        return out, SpeculativeMetrics(
            generated_tokens=1,
            gamma=gamma,
            total_draft_tokens=0,
            accepted_draft_tokens=0,
            acceptance_rate=1.0,
            target_forward_calls=target_calls,
            draft_forward_calls=draft_calls,
            mean_tokens_per_target_call=1.0,
            total_time_ms=total_s * 1000.0,
            throughput_tok_s=1.0 / max(total_s, 1e-9),
        )

    # Invariant at start of each loop:
    #   - `generated[-1]` is verified and NOT yet fed into either `target_cache` or `draft_cache`.
    #   - Both caches hold exactly `prompt_len + len(generated) - 1` tokens!
    while len(generated) < max_new_tokens:
        cur_verified_len = prompt_len + len(generated) - 1
        remaining = max_new_tokens - len(generated)
        k_steps = min(gamma, remaining)

        # ---- Phase 1: Draft model proposes `k_steps` speculative tokens ----
        draft_tokens: list[int] = []
        draft_probs: list[torch.Tensor] = []

        last_tok_tensor = torch.tensor([[generated[-1]]], device=device, dtype=torch.long)
        for _ in range(k_steps):
            d_logits = draft_model(last_tok_tensor, kv_cache=draft_cache, last_token_only=True)[
                :, -1, :
            ]
            draft_calls += 1
            if temperature <= 0.0:
                d_tok = torch.argmax(d_logits, dim=-1, keepdim=True)
                draft_probs.append(d_logits)  # Unused in greedy, kept for uniform shape
            else:
                q_prob = _logits_to_probs(d_logits, temperature)
                d_tok = torch.multinomial(q_prob, num_samples=1)
                draft_probs.append(q_prob)

            draft_tokens.append(d_tok.item())
            last_tok_tensor = d_tok

        total_drafted += k_steps

        # ---- Phase 2: Target verifies ALL `k_steps` tokens in ONE parallel forward pass! ----
        # Feed [last_verified_token, d_0, d_1, ..., d_{k-1}] -> shape [1, k_steps + 1]
        # Output logits at index i predict the token AFTER input[i]:
        #   - verify_logits[:, 0, :] verifies d_0
        #   - verify_logits[:, i, :] verifies d_i
        #   - verify_logits[:, k_steps, :] gives the FREE BONUS token if all k_steps are accepted!
        verify_input = torch.tensor(
            [[generated[-1], *draft_tokens]], device=device, dtype=torch.long
        )
        verify_logits = target_model(verify_input, kv_cache=target_cache, last_token_only=False)
        target_calls += 1

        # ---- Phase 3: Exact Rejection Sampling (100% lossless!) ----
        accepted_this_round = 0
        correction_token: int | None = None

        for i in range(k_steps):
            p_logits = verify_logits[:, i, :]  # [1, V]
            d_tok_id = draft_tokens[i]

            if temperature <= 0.0:
                target_tok_id = torch.argmax(p_logits, dim=-1).item()
                if target_tok_id == d_tok_id:
                    accepted_this_round += 1
                else:
                    correction_token = target_tok_id
                    break
            else:
                p_prob = _logits_to_probs(p_logits, temperature)  # [1, V]
                q_prob = draft_probs[i]  # [1, V]
                p_x = p_prob[0, d_tok_id].item()
                q_x = max(q_prob[0, d_tok_id].item(), 1e-12)
                accept_prob = min(1.0, p_x / q_x)
                if torch.rand(1).item() < accept_prob:
                    accepted_this_round += 1
                else:
                    # Sample exact residual distribution: norm(max(0, p - q))
                    residual = torch.clamp(p_prob - q_prob, min=0.0)
                    res_sum = residual.sum(dim=-1, keepdim=True)
                    if res_sum.item() > 1e-9:
                        residual = residual / res_sum
                        correction_token = torch.multinomial(residual, num_samples=1).item()
                    else:
                        correction_token = torch.multinomial(p_prob, num_samples=1).item()
                    break

        total_accepted += accepted_this_round

        # Append accepted draft tokens + either correction token OR free bonus token!
        new_tokens_round = draft_tokens[:accepted_this_round]
        if correction_token is not None:
            new_tokens_round.append(correction_token)
        else:
            # All `k_steps` draft tokens accepted! Grab the free bonus token from index `k_steps`
            if len(generated) + len(new_tokens_round) < max_new_tokens:
                bonus_logits = verify_logits[:, k_steps, :]
                if temperature <= 0.0:
                    bonus_tok = torch.argmax(bonus_logits, dim=-1).item()
                else:
                    bonus_tok = torch.multinomial(
                        _logits_to_probs(bonus_logits, temperature), num_samples=1
                    ).item()
                new_tokens_round.append(bonus_tok)

        # Check EOS inside newly produced tokens
        hit_eos = False
        for tok in new_tokens_round:
            generated.append(tok)
            if stop_on_eos and tok == eos_id:
                hit_eos = True
                break
            if len(generated) >= max_new_tokens:
                break

        if hit_eos or len(generated) >= max_new_tokens:
            break

        # ---- Phase 4: O(1) KV Cache Rollback to maintain loop invariant! ----
        # We want BOTH caches to contain `[prompt + generated[:-1]]` (so `generated[-1]` is the
        # next token to be fed in the next iteration).
        # Target cache currently holds `cur_verified_len + 1 + k_steps` tokens -> truncate cleanly!
        # Draft cache currently holds `cur_verified_len + k_steps` tokens.
        # Note: if all k_steps were accepted + bonus token added, draft_cache is missing `draft_tokens[-1]`,
        # so sync draft_cache cleanly if needed.
        desired_cached_len = prompt_len + len(generated) - 1
        target_cache.truncate(desired_cached_len)

        if draft_cache.seq_len >= desired_cached_len:
            draft_cache.truncate(desired_cached_len)
        else:
            # All k_steps accepted + bonus token added: feed the one accepted draft token not yet in draft_cache
            missing_tok = torch.tensor(
                [[generated[-2]]], device=device, dtype=torch.long
            )
            _ = draft_model(missing_tok, kv_cache=draft_cache, last_token_only=True)
            draft_calls += 1

    sync_device(device)
    total_s = time.perf_counter() - t_start
    out_tensor = torch.cat(
        [input_ids, torch.tensor([generated], device=device, dtype=torch.long)], dim=1
    )
    metrics = SpeculativeMetrics(
        generated_tokens=len(generated),
        gamma=gamma,
        total_draft_tokens=total_drafted,
        accepted_draft_tokens=total_accepted,
        acceptance_rate=total_accepted / max(total_drafted, 1),
        target_forward_calls=target_calls,
        draft_forward_calls=draft_calls,
        mean_tokens_per_target_call=len(generated) / max(target_calls, 1),
        total_time_ms=total_s * 1000.0,
        throughput_tok_s=len(generated) / max(total_s, 1e-9),
    )
    return out_tensor, metrics
