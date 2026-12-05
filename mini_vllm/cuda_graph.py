"""Static CUDA Graph Decode & Speculative Verification Runner (Blackwell / CUDA Optimization).

Eliminates Python CPU kernel-launch overhead discovered by `torch.profiler` on RTX PRO 6000
(where Self CPU time = 113 ms was >2x Self CUDA time = 56 ms in eager decode!).

Key systems techniques implemented from scratch:
  1. Fixed-shape static KV Cache `[L, B, n_kv, max_seq_len, d]` updated in-place via
     GPU-indexed `index_copy_(2, static_positions, k_new)` — zero Python int slices, zero sync!
  2. In-graph boolean causal mask `arange(max_seq_len) <= static_positions` — handles BOTH
     single-token Decode (`T=1`) AND parallel Speculative Verification (`T=gamma+1`) seamlessly!
  3. Full 24/28-layer Transformer captured into ONE `torch.cuda.CUDAGraph`:
     CPU dispatch drops from ~1,500 Python launches (~10 ms) -> 1 `graph.replay()` (~0.02 ms)!
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_vllm.device import sync_device
from mini_vllm.layers.rope import apply_rotary_pos_emb
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.speculative import SpeculativeMetrics


class CUDAGraphRunner:
    """Captures and replays a fixed-width (`step_tokens` = 1 or gamma+1) Transformer forward graph."""

    def __init__(
        self,
        model: MiniLLMForCausalLM,
        max_seq_len: int,
        step_tokens: int = 1,
        batch_size: int = 1,
        use_torch_compile: bool = False,
    ) -> None:
        assert batch_size == 1, "CUDAGraphRunner currently targets batch_size=1 low-latency decode."
        self.model = model
        self.config = model.config
        self.max_seq_len = max_seq_len
        self.step_tokens = step_tokens
        self.batch_size = batch_size
        self.use_torch_compile = use_torch_compile
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        assert self.device.type == "cuda", "CUDAGraphRunner requires a CUDA GPU."

        # Pre-allocate zero-initialized static KV buffers (immune to IEEE-754 0.0 * NaN)
        cache_shape = (
            self.config.num_hidden_layers,
            batch_size,
            self.config.num_key_value_heads,
            max_seq_len,
            self.config.head_dim,
        )
        self.k_cache = torch.zeros(cache_shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.zeros(cache_shape, device=self.device, dtype=self.dtype)
        self.arange_max = torch.arange(max_seq_len, device=self.device, dtype=torch.long)

        # Static graph I/O buffers (fixed GPU memory addresses across every replay)
        self.static_input_ids = torch.zeros(
            (batch_size, step_tokens), device=self.device, dtype=torch.long
        )
        self.static_positions = torch.arange(step_tokens, device=self.device, dtype=torch.long)
        self.static_logits: torch.Tensor | None = None
        self.graph: torch.cuda.CUDAGraph | None = None

        self._forward_fn = (
            torch.compile(self._static_forward, mode="default")
            if use_torch_compile
            else self._static_forward
        )
        self._capture_graph()

    @torch.no_grad()
    def _static_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Pure tensor-op forward pass (no Python control flow on tensor values) for CUDA Graph capture."""
        B, T = input_ids.shape
        backbone = self.model.model
        hidden_states = backbone.embed_tokens(input_ids)  # [B, T, H]

        pos_2d = positions.unsqueeze(0).expand(B, T)  # [B, T]
        cos, sin = backbone.rotary_emb(position_ids=pos_2d, dtype=hidden_states.dtype)

        # Exact causal mask over static [max_seq_len] KV buffer: [1, 1, T, max_seq_len]
        attn_mask = (self.arange_max.unsqueeze(0) <= positions.unsqueeze(1)).view(
            1, 1, T, self.max_seq_len
        )

        for layer_idx, layer in enumerate(backbone.layers):
            # --- Pre-Norm Attention ---
            residual = hidden_states
            h = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            q = attn.q_proj(h).view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(B, T, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(B, T, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # In-place GPU-indexed write into static KV cache (100% CUDA Graph safe!)
            self.k_cache[layer_idx].index_copy_(2, positions, k)
            self.v_cache[layer_idx].index_copy_(2, positions, v)

            attn_out = F.scaled_dot_product_attention(
                q,
                self.k_cache[layer_idx],
                self.v_cache[layer_idx],
                attn_mask=attn_mask,
                enable_gqa=(attn.num_kv_groups > 1),
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, attn.hidden_size)
            hidden_states = residual + attn.o_proj(attn_out)

            # --- Pre-Norm SwiGLU MLP ---
            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        hidden_states = backbone.norm(hidden_states)
        return self.model.lm_head(hidden_states)  # [B, T, vocab_size]

    def _capture_graph(self) -> None:
        """Warmup on a side stream (NVIDIA requirement) and capture the static CUDA Graph."""
        if self.use_torch_compile:
            # Trigger Inductor Triton compilation cleanly on default stream before side-stream warmup
            _ = self._forward_fn(self.static_input_ids, self.static_positions)
            torch.cuda.synchronize(self.device)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._forward_fn(self.static_input_ids, self.static_positions)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._forward_fn(
                self.static_input_ids, self.static_positions
            )
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run eager prefill on prompt and populate static KV cache [0..prompt_len).

        Returns:
            last_logits: [1, vocab_size] logits predicting the first generated token.
        """
        B, T = input_ids.shape
        assert B == 1 and T <= self.max_seq_len
        positions = torch.arange(T, device=self.device, dtype=torch.long)

        # Populate static KV cache using eager prefill (runs once per request, compute-bound)
        backbone = self.model.model
        hidden_states = backbone.embed_tokens(input_ids)
        cos, sin = backbone.rotary_emb(position_ids=positions.unsqueeze(0), dtype=hidden_states.dtype)

        for layer_idx, layer in enumerate(backbone.layers):
            residual = hidden_states
            h = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            q = attn.q_proj(h).view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(B, T, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(B, T, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            self.k_cache[layer_idx, :, :, :T, :].copy_(k)
            self.v_cache[layer_idx, :, :, :T, :].copy_(v)

            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=(attn.num_kv_groups > 1)
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, attn.hidden_size)
            hidden_states = residual + attn.o_proj(attn_out)

            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        last_hidden = backbone.norm(hidden_states[:, -1:, :])  # [1, 1, H]
        return self.model.lm_head(last_hidden)[:, -1, :]  # [1, vocab_size]

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Replay captured CUDA Graph for `token_ids` ([1, step_tokens]) starting at `start_pos`.

        Returns:
            logits: [1, step_tokens, vocab_size] (view of static output buffer).
        """
        assert token_ids.shape == (1, self.step_tokens)
        assert start_pos + self.step_tokens <= self.max_seq_len
        self.static_input_ids.copy_(token_ids)
        # Update positions [start_pos, ..., start_pos + step_tokens - 1] with zero host allocs
        if self.step_tokens == 1:
            self.static_positions.fill_(start_pos)
        else:
            torch.arange(
                start_pos, start_pos + self.step_tokens, device=self.device, out=self.static_positions
            )
        assert self.graph is not None and self.static_logits is not None
        self.graph.replay()
        return self.static_logits


@dataclass
class CUDAGraphGenMetrics:
    ttft_ms: float
    tpot_ms: float
    total_time_ms: float
    throughput_tok_s: float
    generated_tokens: int


@torch.no_grad()
def generate_with_cuda_graph(
    runner: CUDAGraphRunner,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_on_eos: bool = False,
) -> tuple[torch.Tensor, CUDAGraphGenMetrics]:
    """Greedy generation driven by a captured `step_tokens=1` CUDAGraphRunner."""
    assert runner.step_tokens == 1
    device = runner.device
    eos_id = runner.config.eos_token_id
    prompt_len = input_ids.shape[1]

    sync_device(device)
    t0 = time.perf_counter()

    # Phase 1: Prefill
    first_logits = runner.prefill(input_ids)
    next_tok = torch.argmax(first_logits, dim=-1, keepdim=True)  # [1, 1]
    sync_device(device)
    ttft_s = time.perf_counter() - t0

    # Keep generated tokens on GPU during decode loop -> ZERO CPU-GPU sync per step!
    out_tokens = torch.empty((1, max_new_tokens), device=device, dtype=torch.long)
    out_tokens[:, 0:1] = next_tok
    cur_pos = prompt_len
    steps_run = 1

    # Phase 2: Pure CUDA Graph Decode Loop (zero sync unless stop_on_eos=True)
    for step in range(1, max_new_tokens):
        if stop_on_eos and next_tok.item() == eos_id:
            break
        logits = runner.step(next_tok, start_pos=cur_pos)  # [1, 1, V]
        next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        out_tokens[:, step : step + 1] = next_tok
        cur_pos += 1
        steps_run += 1

    sync_device(device)
    total_s = time.perf_counter() - t0
    decode_tokens = max(steps_run - 1, 1)
    tpot_ms = ((total_s - ttft_s) / decode_tokens) * 1000.0 if steps_run > 1 else 0.0

    full_out = torch.cat([input_ids, out_tokens[:, :steps_run]], dim=1)
    return full_out, CUDAGraphGenMetrics(
        ttft_ms=ttft_s * 1000.0,
        tpot_ms=tpot_ms,
        total_time_ms=total_s * 1000.0,
        throughput_tok_s=steps_run / max(total_s, 1e-9),
        generated_tokens=steps_run,
    )


@torch.no_grad()
def speculative_generate_cuda_graph(
    target_runner: CUDAGraphRunner,
    draft_runner: CUDAGraphRunner,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, SpeculativeMetrics]:
    """Lossless Greedy Speculative Decoding with BOTH Draft (T=1) and Target (T=gamma+1) CUDA-Graphed!

    - `draft_runner` must be captured with `step_tokens = 1`.
    - `target_runner` must be captured with `step_tokens = gamma + 1`.
    - Because KV rollback only moves an integer cursor `cur_pos`, rollback is O(1) with ZERO copies!
    """
    assert draft_runner.step_tokens == 1
    gamma = target_runner.step_tokens - 1
    assert gamma >= 1

    device = target_runner.device
    prompt_len = input_ids.shape[1]

    sync_device(device)
    t0 = time.perf_counter()

    # Step 0: Prefill both models
    target_first_logits = target_runner.prefill(input_ids)
    _ = draft_runner.prefill(input_ids)
    target_calls = 1
    draft_calls = 1

    first_tok = torch.argmax(target_first_logits, dim=-1).item()
    generated: list[int] = [first_tok]
    total_drafted = 0
    total_accepted = 0

    tok_buf = torch.empty((1, 1), device=device, dtype=torch.long)
    verify_buf = torch.empty((1, gamma + 1), device=device, dtype=torch.long)

    # Loop invariant:
    #   - `generated[-1]` is verified and NOT yet written into either static KV cache.
    #   - Valid prefix in BOTH static KV caches is `[0 .. cur_pos)` where `cur_pos = prompt_len + len(generated) - 1`.
    while len(generated) < max_new_tokens:
        cur_pos = prompt_len + len(generated) - 1

        # ---- Phase 1: Draft model proposes `gamma` tokens via CUDA Graph (zero CPU launch overhead!) ----
        draft_tok_ids: list[int] = []
        tok_buf.fill_(generated[-1])
        draft_pos = cur_pos
        for g in range(gamma):
            d_logits = draft_runner.step(tok_buf, start_pos=draft_pos)  # [1, 1, V]
            d_next = torch.argmax(d_logits[:, -1, :], dim=-1, keepdim=True)
            tok_buf.copy_(d_next)
            verify_buf[0, g + 1] = d_next[0, 0]
            draft_pos += 1
            draft_calls += 1
        verify_buf[0, 0] = generated[-1]

        # ---- Phase 2: Target verifies ALL `gamma` draft tokens in ONE CUDA-Graphed forward pass! ----
        verify_logits = target_runner.step(verify_buf, start_pos=cur_pos)  # [1, gamma+1, V]
        target_calls += 1

        # Single batched GPU->CPU transfer of [gamma+1] target argmax tokens + [gamma] draft tokens
        target_preds = torch.argmax(verify_logits[0], dim=-1).tolist()  # len = gamma + 1
        draft_tok_ids = verify_buf[0, 1:].tolist()  # len = gamma

        remaining = max_new_tokens - len(generated)
        effective_k = min(gamma, remaining)
        total_drafted += effective_k

        # ---- Phase 3: Exact Greedy Verification ----
        accepted = 0
        correction: int | None = None
        for i in range(effective_k):
            if target_preds[i] == draft_tok_ids[i]:
                accepted += 1
            else:
                correction = target_preds[i]
                break

        total_accepted += accepted
        round_tokens = draft_tok_ids[:accepted]
        if correction is not None:
            round_tokens.append(correction)
        elif len(generated) + len(round_tokens) < max_new_tokens:
            # All `effective_k` tokens accepted -> grab FREE BONUS token!
            round_tokens.append(target_preds[effective_k])

        generated.extend(round_tokens)
        if len(generated) >= max_new_tokens:
            generated = generated[:max_new_tokens]
            break

        # ---- Phase 4: O(1) Cache Sync ----
        # If all `gamma` tokens were accepted + bonus added, draft_runner hasn't cached `draft_tok_ids[-1]` yet
        if correction is None and accepted == gamma:
            tok_buf.fill_(generated[-2])
            _ = draft_runner.step(tok_buf, start_pos=cur_pos + gamma)
            draft_calls += 1

    sync_device(device)
    total_s = time.perf_counter() - t0
    out_tensor = torch.cat(
        [input_ids, torch.tensor([generated], device=device, dtype=torch.long)], dim=1
    )
    return out_tensor, SpeculativeMetrics(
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
