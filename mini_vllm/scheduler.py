"""Iteration-level Continuous Batching Scheduler + Static Batching Baseline (Milestone 5).

Implements core vLLM / Orca serving mechanics on top of M4's PagedKVCacheManager:
  - Dynamic iteration-level scheduling: finished requests exit immediately and free physical
    KV blocks; waiting requests enter on the very next step alongside running decode requests.
  - Zero-padding packed forward pass: mixes Prefill (q_len=L) and Decode (q_len=1) in one step.
  - Preemption & recomputation: if free KV blocks run out mid-generation, LIFO-preempts the
    newest running request instead of crashing with OOM, then transparently recomputes it later.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch

from mini_vllm.device import sync_device
from mini_vllm.model import MiniLLMForCausalLM
from mini_vllm.paged_cache import PagedKVCacheManager
from mini_vllm.sampler import sample_next_token


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


@dataclass
class SequenceRequest:
    """Tracks lifecycle, token state, and latency telemetry for a single serving request."""

    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    stop_on_eos: bool = True

    status: RequestStatus = RequestStatus.WAITING
    generated_ids: list[int] = field(default_factory=list)
    arrival_time: float = 0.0
    start_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def full_token_ids(self) -> list[int]:
        return self.prompt_ids + self.generated_ids

    @property
    def ttft_ms(self) -> float:
        if self.first_token_time is None:
            return 0.0
        return (self.first_token_time - self.arrival_time) * 1000.0

    @property
    def latency_ms(self) -> float:
        if self.finish_time is None:
            return 0.0
        return (self.finish_time - self.arrival_time) * 1000.0


@dataclass
class ServingMetrics:
    """Aggregate serving metrics across a completed request workload."""

    mode: str
    num_requests: int
    total_output_tokens: int
    total_time_s: float
    output_throughput_tok_s: float
    avg_ttft_ms: float
    avg_latency_ms: float
    p99_latency_ms: float
    avg_active_batch: float
    num_steps: int
    num_preemptions: int = 0
    peak_pool_util: float = 0.0


class ContinuousBatchingEngine:
    """Iteration-level scheduler driving MiniLLMForCausalLM over PagedKVCacheManager."""

    def __init__(
        self,
        model: MiniLLMForCausalLM,
        cache_manager: PagedKVCacheManager,
        max_num_seqs: int = 8,
        max_tokens_per_step: int = 1024,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.device = cache_manager.device
        self.max_num_seqs = max_num_seqs
        self.max_tokens_per_step = max_tokens_per_step

        self.waiting: deque[SequenceRequest] = deque()
        self.running: list[SequenceRequest] = []
        self.finished: list[SequenceRequest] = []

        self._next_req_id = 0
        self.num_steps = 0
        self.num_preemptions = 0
        self.peak_pool_util = 0.0
        self._active_batch_history: list[int] = []

    def add_request(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        arrival_time: float | None = None,
    ) -> SequenceRequest:
        req = SequenceRequest(
            request_id=self._next_req_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_on_eos=stop_on_eos,
            arrival_time=time.perf_counter() if arrival_time is None else arrival_time,
        )
        self._next_req_id += 1
        self.waiting.append(req)
        return req

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_newest_running(self) -> None:
        """LIFO preemption: evict newest running sequence to free physical blocks for older ones."""
        victim = self.running.pop()
        self.cache_manager.free_sequence(victim.request_id)
        victim.status = RequestStatus.PREEMPTED
        # Put back at the FRONT of waiting queue so it resumes as soon as blocks free up
        self.waiting.appendleft(victim)
        self.num_preemptions += 1

    @torch.no_grad()
    def step(self) -> list[SequenceRequest]:
        """Execute ONE iteration-level scheduling + packed forward + sampling + eviction cycle.

        Returns:
            List of requests that finished on this step.
        """
        if not self.has_unfinished_requests():
            return []

        scheduled_reqs: list[SequenceRequest] = []
        token_chunks: list[list[int]] = []
        query_lens: list[int] = []
        tokens_budget_used = 0

        # ---- 1. Ensure all RUNNING decode requests have enough free blocks (preempt if OOM) ----
        while self.running and not self.cache_manager.can_append_batch(
            [r.request_id for r in self.running],
            [1] * len(self.running),
        ):
            if len(self.running) == 1:
                raise MemoryError(
                    f"Single request {self.running[0].request_id} exceeds total KV block pool capacity!"
                )
            self._preempt_newest_running()

        for req in self.running:
            scheduled_reqs.append(req)
            # Feed only the last generated token (q_len = 1)
            token_chunks.append([req.generated_ids[-1]])
            query_lens.append(1)
            tokens_budget_used += 1

        # ---- 2. Dynamically admit WAITING / PREEMPTED requests into the same forward step ----
        newly_admitted: list[SequenceRequest] = []
        while self.waiting and len(scheduled_reqs) < self.max_num_seqs:
            cand = self.waiting[0]
            # For a fresh request, feed prompt_ids; for a preempted request, recompute prompt + generated
            cand_tokens = cand.full_token_ids
            cand_len = len(cand_tokens)

            # Respect token budget unless nothing is scheduled yet (prevents starvation on long prompts)
            if scheduled_reqs and (tokens_budget_used + cand_len > self.max_tokens_per_step):
                break

            trial_ids = [r.request_id for r in scheduled_reqs] + [cand.request_id]
            trial_qlens = query_lens + [cand_len]
            if not self.cache_manager.can_append_batch(trial_ids, trial_qlens):
                if not scheduled_reqs:
                    raise MemoryError(
                        f"Prompt length {cand_len} for request {cand.request_id} "
                        f"exceeds total KV block pool capacity!"
                    )
                break

            self.waiting.popleft()
            cand.status = RequestStatus.RUNNING
            if cand.start_time is None:
                cand.start_time = time.perf_counter()
            scheduled_reqs.append(cand)
            newly_admitted.append(cand)
            token_chunks.append(cand_tokens)
            query_lens.append(cand_len)
            tokens_budget_used += cand_len

        self.running.extend(newly_admitted)

        # ---- 3. Single packed, zero-padding forward pass over PagedAttention ----
        flat_tokens = [tok for chunk in token_chunks for tok in chunk]
        packed_ids = torch.tensor([flat_tokens], device=self.device, dtype=torch.long)
        seq_ids = [r.request_id for r in scheduled_reqs]

        ctx = self.cache_manager.prepare_step(seq_ids=seq_ids, query_lens=query_lens)
        logits = self.model(packed_ids, paged_ctx=ctx, last_token_only=True)  # [num_sched, 1, V]
        sync_device(self.device)
        now = time.perf_counter()

        self.num_steps += 1
        self._active_batch_history.append(len(scheduled_reqs))
        self.peak_pool_util = max(self.peak_pool_util, self.cache_manager.pool_utilization())

        # ---- 4. Sample next token per sequence & immediately evict finished sequences ----
        eos_id = self.model.config.eos_token_id
        newly_finished: list[SequenceRequest] = []
        still_running: list[SequenceRequest] = []

        for idx, req in enumerate(scheduled_reqs):
            next_tok = sample_next_token(
                logits[idx : idx + 1, -1, :],
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
            ).item()
            req.generated_ids.append(next_tok)
            if req.first_token_time is None:
                req.first_token_time = now

            hit_eos = req.stop_on_eos and (next_tok == eos_id)
            hit_limit = req.num_generated >= req.max_new_tokens
            if hit_eos or hit_limit:
                req.status = RequestStatus.FINISHED
                req.finish_time = now
                self.cache_manager.free_sequence(req.request_id)
                self.finished.append(req)
                newly_finished.append(req)
            else:
                still_running.append(req)

        self.running = still_running
        return newly_finished

    def run_until_complete(self) -> tuple[list[SequenceRequest], ServingMetrics]:
        """Run the scheduling loop until all queued requests finish and return metrics."""
        t_start = time.perf_counter()
        # Reset arrival timestamps to benchmark start for fair offline queue comparison
        for req in self.waiting:
            if req.arrival_time == 0.0:
                req.arrival_time = t_start

        while self.has_unfinished_requests():
            self.step()

        total_time_s = time.perf_counter() - t_start
        completed = sorted(self.finished, key=lambda r: r.request_id)
        metrics = _summarize_serving_metrics(
            mode=f"continuous(max_bs={self.max_num_seqs})",
            requests=completed,
            total_time_s=total_time_s,
            active_batch_history=self._active_batch_history,
            num_steps=self.num_steps,
            num_preemptions=self.num_preemptions,
            peak_pool_util=self.peak_pool_util,
        )
        return completed, metrics


@torch.no_grad()
def run_static_batching_baseline(
    model: MiniLLMForCausalLM,
    prompts: list[list[int]],
    max_new_tokens_list: list[int],
    batch_size: int = 4,
    stop_on_eos: bool = True,
) -> tuple[list[SequenceRequest], ServingMetrics]:
    """Classic Static Batching baseline (suffers from head-of-line blocking / tail bubbles!).

    Groups incoming requests into fixed batches of `batch_size`. Every request in a batch must
    wait until the LONGEST request in that batch finishes before the next batch can begin!
    Uses PagedAttention under the hood (zero prompt padding, fair per-op speed comparison),
    isolating purely the scheduling advantage of Continuous Batching vs Static Batching.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    eos_id = model.config.eos_token_id

    t_start = time.perf_counter()
    requests = [
        SequenceRequest(
            request_id=i,
            prompt_ids=list(p),
            max_new_tokens=m,
            stop_on_eos=stop_on_eos,
            arrival_time=t_start,
        )
        for i, (p, m) in enumerate(zip(prompts, max_new_tokens_list))
    ]

    max_needed_tokens = sum(len(p) + m for p, m in zip(prompts, max_new_tokens_list))
    block_size = 16
    num_blocks = (max_needed_tokens // block_size) + len(prompts) * 2 + 16
    cache_mgr = PagedKVCacheManager(
        config=model.config,
        num_blocks=num_blocks,
        block_size=block_size,
        device=device,
        dtype=dtype,
    )

    num_steps = 0
    active_history: list[int] = []
    peak_util = 0.0

    for batch_start in range(0, len(requests), batch_size):
        batch = requests[batch_start : batch_start + batch_size]
        batch_now = time.perf_counter()
        for r in batch:
            r.status = RequestStatus.RUNNING
            r.start_time = batch_now

        # Step 0: Prefill the whole static batch together
        seq_ids = [r.request_id for r in batch]
        query_lens = [len(r.prompt_ids) for r in batch]
        flat_prefill = [tok for r in batch for tok in r.prompt_ids]
        packed_prefill = torch.tensor([flat_prefill], device=device, dtype=torch.long)

        ctx = cache_mgr.prepare_step(seq_ids=seq_ids, query_lens=query_lens)
        logits = model(packed_prefill, paged_ctx=ctx, last_token_only=True)
        sync_device(device)
        now = time.perf_counter()
        num_steps += 1
        active_history.append(len(batch))
        peak_util = max(peak_util, cache_mgr.pool_utilization())

        done_flags = [False] * len(batch)
        for idx, r in enumerate(batch):
            tok = sample_next_token(logits[idx : idx + 1, -1, :], temperature=0.0).item()
            r.generated_ids.append(tok)
            r.first_token_time = now
            if (stop_on_eos and tok == eos_id) or r.num_generated >= r.max_new_tokens:
                done_flags[idx] = True

        # Decode loop: static batch runs until ALL requests in the batch are done!
        # Short requests still occupy their batch slot (classic static batching tail bubble).
        while not all(done_flags):
            decode_tokens = [r.generated_ids[-1] for r in batch]
            packed_decode = torch.tensor([decode_tokens], device=device, dtype=torch.long)
            ctx = cache_mgr.prepare_step(seq_ids=seq_ids, query_lens=[1] * len(batch))
            logits = model(packed_decode, paged_ctx=ctx, last_token_only=True)
            sync_device(device)
            now = time.perf_counter()
            num_steps += 1
            # Effective useful active requests (excluding already-done tail bubbles)
            active_history.append(sum(1 for d in done_flags if not d))
            peak_util = max(peak_util, cache_mgr.pool_utilization())

            for idx, r in enumerate(batch):
                if done_flags[idx]:
                    continue
                tok = sample_next_token(logits[idx : idx + 1, -1, :], temperature=0.0).item()
                r.generated_ids.append(tok)
                if (stop_on_eos and tok == eos_id) or r.num_generated >= r.max_new_tokens:
                    done_flags[idx] = True

        # In static batching, responses & KV blocks are only released once the ENTIRE batch completes
        batch_end = time.perf_counter()
        for r in batch:
            r.status = RequestStatus.FINISHED
            r.finish_time = batch_end
            cache_mgr.free_sequence(r.request_id)

    total_time_s = time.perf_counter() - t_start
    metrics = _summarize_serving_metrics(
        mode=f"static(bs={batch_size})",
        requests=requests,
        total_time_s=total_time_s,
        active_batch_history=active_history,
        num_steps=num_steps,
        peak_pool_util=peak_util,
    )
    return requests, metrics


def _summarize_serving_metrics(
    mode: str,
    requests: list[SequenceRequest],
    total_time_s: float,
    active_batch_history: list[int],
    num_steps: int,
    num_preemptions: int = 0,
    peak_pool_util: float = 0.0,
) -> ServingMetrics:
    total_out = sum(r.num_generated for r in requests)
    ttfts = [r.ttft_ms for r in requests]
    latencies = sorted(r.latency_ms for r in requests)
    p99_idx = min(len(latencies) - 1, int(0.99 * len(latencies)))
    return ServingMetrics(
        mode=mode,
        num_requests=len(requests),
        total_output_tokens=total_out,
        total_time_s=total_time_s,
        output_throughput_tok_s=total_out / max(total_time_s, 1e-9),
        avg_ttft_ms=sum(ttfts) / max(len(ttfts), 1),
        avg_latency_ms=sum(latencies) / max(len(latencies), 1),
        p99_latency_ms=latencies[p99_idx] if latencies else 0.0,
        avg_active_batch=sum(active_batch_history) / max(len(active_batch_history), 1),
        num_steps=num_steps,
        num_preemptions=num_preemptions,
        peak_pool_util=peak_pool_util,
    )
