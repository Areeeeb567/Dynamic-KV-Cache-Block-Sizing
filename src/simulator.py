#!/usr/bin/env python3
"""Discrete-event paged KV-cache simulator with analytical block-size selector.

Models vLLM's V1 continuous batching loop with:
  - Fixed KV-cache byte pool (exact TinyLlama-1.1B FP16: 22,528 B/token)
  - Paged block allocation (B in {8, 16, 32, 64, 128})
  - LIFO recomputation preemption on KV exhaustion
  - Optional block-aligned prefix caching
  - Calibrated per-step GPU latency model (fit via calibrate.py)
  - Analytical workload-aware block selector B*(L_bar, eps) and per-workload Oracle
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

# TinyLlama-1.1B-Chat-v1.0 FP16: 2 (K+V) * 22 layers * 4 KV heads * 64 dim * 2 B
TINYLLAMA_KV_BYTES_PER_TOKEN = 2 * 22 * 4 * 64 * 2  # 22,528 bytes/token
DEFAULT_KV_BYTES = 512 * 1024**2  # 536,870,912 bytes (512 MiB)


@dataclass
class StepTimingParams:
    """Linear physical model of one vLLM scheduler iteration (seconds).

    dt = c0
         + c_prefill * prefill_tokens
         + c_decode  * decode_reqs
         + c_kv      * (active_tokens / 1000)
         + c_blk     * (active_blocks / 100)
    """
    c0: float = 0.0020
    c_prefill: float = 1.8e-5
    c_decode: float = 3.5e-5
    c_kv: float = 2.0e-4
    c_blk: float = 1.2e-4


@dataclass
class _Req:
    rid: int
    prompt: int
    output: int
    arrive_t: float
    generated: int = 0
    blocks: int = 0
    first_token_t: float | None = None
    finish_t: float | None = None
    prefilled: bool = False


def total_kv_blocks(
    block_size: int,
    kv_bytes: int = DEFAULT_KV_BYTES,
    bytes_per_token: int = TINYLLAMA_KV_BYTES_PER_TOKEN,
) -> int:
    return kv_bytes // (bytes_per_token * block_size)


def blocks_for_tokens(n_tokens: int, block_size: int) -> int:
    return (n_tokens + block_size - 1) // block_size


def select_block_size(
    mean_total_len: float,
    epsilon: float = 0.02,
    candidates: tuple[int, ...] = (16, 32, 64, 128),
) -> int:
    """Analytical waste-bounded block selector:
       B <= 1 + 2 * eps * L_bar / (1 - eps)
    Returns the largest candidate satisfying the bound (or min candidate).
    """
    upper = 1.0 + (2.0 * epsilon * mean_total_len) / (1.0 - epsilon)
    valid = [b for b in candidates if b <= upper]
    return max(valid) if valid else min(candidates)


def simulate_workload(
    requests: list[tuple[int, int]],
    block_size: int,
    params: StepTimingParams | None = None,
    kv_bytes: int = DEFAULT_KV_BYTES,
    bytes_per_token: int = TINYLLAMA_KV_BYTES_PER_TOKEN,
    concurrency: int = 512,
    max_num_seqs: int = 1024,
    max_prefill_tokens_per_step: int = 2048,
    shared_prefix_len: int = 0,
    prefix_match_unit: int | None = None,
) -> dict:
    """Simulate a closed-loop benchmark matching gpu_bench.py.

    Returns throughput, latency percentiles, preemption count, mean active
    concurrency, internal fragmentation waste share, and KV utilization.
    """
    if params is None:
        params = StepTimingParams()

    n_blocks_total = total_kv_blocks(block_size, kv_bytes, bytes_per_token)
    free_blocks = n_blocks_total

    # Prefix caching: if enabled, a single shared prefix of length shared_prefix_len
    # pins floor(shared_prefix_len / match_unit) prefix tokens once warmed up.
    match_unit = prefix_match_unit or block_size
    cached_prefix_tokens = (
        (shared_prefix_len // match_unit) * match_unit
        if shared_prefix_len > 0
        else 0
    )
    pinned_prefix_blocks = (
        blocks_for_tokens(cached_prefix_tokens, block_size)
        if cached_prefix_tokens > 0
        else 0
    )
    if pinned_prefix_blocks > 0:
        free_blocks -= pinned_prefix_blocks

    # Pending queue of arrivals gated by closed-loop concurrency
    next_idx = 0
    n_total = len(requests)
    waiting: deque[_Req] = deque()
    running: list[_Req] = []
    finished: list[_Req] = []

    t = 0.0
    preemptions = 0

    # Time-weighted accumulators
    step_count = 0
    running_sum = 0.0
    kv_util_sum = 0.0
    kv_util_max = 0.0
    waste_tokens_sum = 0.0
    alloc_tokens_sum = 0.0

    # Accumulators of step feature vectors (for exact least-squares calibration)
    feat_steps = 0.0
    feat_prefill = 0.0
    feat_decode = 0.0
    feat_kv_k = 0.0
    feat_blk_h = 0.0

    def refill_concurrency():
        nonlocal next_idx
        while len(waiting) + len(running) < concurrency and next_idx < n_total:
            p, g = requests[next_idx]
            waiting.append(_Req(rid=next_idx, prompt=p, output=g, arrive_t=t))
            next_idx += 1

    def req_blocks(r: _Req) -> int:
        # Exclude shared prefix blocks counted separately when prefix caching is active
        total_toks = r.prompt + r.generated
        eff_toks = max(1, total_toks - cached_prefix_tokens)
        return blocks_for_tokens(eff_toks, block_size)

    refill_concurrency()

    while waiting or running:
        prefill_toks_this_step = 0

        # 1. Admit from waiting queue (FCFS) while KV blocks & token budget allow
        while waiting and len(running) < max_num_seqs:
            cand = waiting[0]
            need = req_blocks(cand)
            prompt_compute = max(1, cand.prompt - cached_prefix_tokens)
            if (
                prefill_toks_this_step > 0
                and prefill_toks_this_step + prompt_compute
                > max_prefill_tokens_per_step
            ):
                break
            if need <= free_blocks:
                waiting.popleft()
                free_blocks -= need
                cand.blocks = need
                cand.prefilled = True
                running.append(cand)
                prefill_toks_this_step += prompt_compute
            else:
                break

        # Safety: if nothing running (e.g., request exceeds pool), abort cleanly
        if not running:
            break

        # 2. Compute step time for current running batch
        decode_reqs = len(running)
        active_tokens = sum(r.prompt + r.generated for r in running)
        active_blocks = pinned_prefix_blocks + sum(r.blocks for r in running)
        alloc_tokens = active_blocks * block_size
        waste_tokens = max(0, alloc_tokens - active_tokens)

        dt = (
            params.c0
            + params.c_prefill * prefill_toks_this_step
            + params.c_decode * decode_reqs
            + params.c_kv * (active_tokens / 1000.0)
            + params.c_blk * (active_blocks / 100.0)
        )
        t += dt

        # Record time-weighted & step-feature stats
        feat_steps += 1.0
        feat_prefill += prefill_toks_this_step
        feat_decode += decode_reqs
        feat_kv_k += active_tokens / 1000.0
        feat_blk_h += active_blocks / 100.0

        used_blocks = n_blocks_total - free_blocks
        util = used_blocks / n_blocks_total
        running_sum += decode_reqs * dt
        kv_util_sum += util * dt
        if util > kv_util_max:
            kv_util_max = util
        waste_tokens_sum += waste_tokens * dt
        alloc_tokens_sum += alloc_tokens * dt
        step_count += 1

        # 3. Advance every running request by 1 generated token
        completed_now = []
        still_running = []
        for r in running:
            r.generated += 1
            if r.first_token_t is None:
                r.first_token_t = t
            if r.generated >= r.output:
                r.finish_t = t
                free_blocks += r.blocks
                r.blocks = 0
                completed_now.append(r)
            else:
                still_running.append(r)
        finished.extend(completed_now)
        running = still_running

        # 4. Allocate any newly needed KV blocks for continuing requests;
        #    if exhausted, preempt newest running request (LIFO, like vLLM).
        idx = 0
        while idx < len(running):
            r = running[idx]
            need = req_blocks(r)
            extra = need - r.blocks
            if extra > 0:
                while free_blocks < extra and len(running) > 1:
                    victim = running.pop()
                    if victim is r:
                        # Should not happen since len > 1, safeguard
                        running.append(victim)
                        break
                    free_blocks += victim.blocks
                    victim.blocks = 0
                    victim.generated = 0
                    victim.prefilled = False
                    waiting.appendleft(victim)
                    preemptions += 1
                if free_blocks >= extra:
                    free_blocks -= extra
                    r.blocks = need
            idx += 1

        refill_concurrency()

    ttfts = np.array([r.first_token_t - r.arrive_t for r in finished])
    tpots = np.array(
        [(r.finish_t - r.first_token_t) / max(r.output - 1, 1) for r in finished]
    )
    total_out = sum(r.output for r in finished)
    duration = max(t, 1e-9)

    return {
        "block": block_size,
        "ok": len(finished),
        "duration_s": duration,
        "req_per_s": len(finished) / duration,
        "output_tok_per_s": total_out / duration,
        "ttft_p50": float(np.percentile(ttfts, 50)),
        "ttft_p99": float(np.percentile(ttfts, 99)),
        "tpot_p50": float(np.percentile(tpots, 50)),
        "tpot_p99": float(np.percentile(tpots, 99)),
        "preemptions": preemptions,
        "kv_usage_mean": kv_util_sum / duration,
        "kv_usage_max": kv_util_max,
        "running_mean": running_sum / duration,
        "runtime_waste_share": (
            waste_tokens_sum / alloc_tokens_sum if alloc_tokens_sum > 0 else 0.0
        ),
        "total_blocks": n_blocks_total,
        "steps": step_count,
        "features": {
            "steps": feat_steps,
            "prefill": feat_prefill,
            "decode": feat_decode,
            "kv_k": feat_kv_k,
            "blk_h": feat_blk_h,
        },
    }


def simulate_online_shifting(
    requests: list[tuple[int, int]],
    params: StepTimingParams,
    initial_block: int = 64,
    epsilon: float = 0.02,
    candidates: tuple[int, ...] = (16, 32, 64, 128),
    window_size: int = 64,
    check_interval: int = 32,
    confirm_windows: int = 2,
    handoff_mode: str = "blue_green",
    switch_overhead_s: float = 0.0,
    kv_bytes: int = DEFAULT_KV_BYTES,
    bytes_per_token: int = TINYLLAMA_KV_BYTES_PER_TOKEN,
    concurrency: int = 512,
    max_num_seqs: int = 1024,
    max_prefill_tokens_per_step: int = 2048,
) -> dict:
    """True online sliding-window dynamic block-size controller on a continuous stream.

    Starts from initial_block (e.g., vLLM default B=64) with ZERO knowledge of
    phase boundaries or future output lengths. Observes completed request lengths
    in a rolling window of size `window_size`; every `check_interval` completions
    evaluates B*(L_hat, epsilon). After `confirm_windows` consecutive windows
    agree on a new block size (hysteresis), switches via:
      - handoff_mode='blue_green': newly admitted requests immediately use the
        new block size while existing running requests finish on their current
        blocks (modeling zero-stall blue-green replica rotation in cloud clusters).
      - handoff_mode='in_place_drain': halts new admissions until all in-flight
        requests finish, then re-partitions the single GPU KV pool (plus optional
        switch_overhead_s), quantifying why naive single-replica draining stalls.
    """
    cur_block = initial_block
    # Track KV capacity in bytes so blue-green transition accounts exact memory
    # of both draining (old block size) and newly admitted (new block size) requests.
    kv_capacity_bytes = kv_bytes
    used_bytes = 0

    def req_block_size(r: _Req) -> int:
        return getattr(r, "block_size", cur_block)

    def req_blocks(r: _Req, b: int | None = None) -> int:
        bs = b if b is not None else req_block_size(r)
        return blocks_for_tokens(r.prompt + r.generated, bs)

    def req_bytes(n_blk: int, bs: int) -> int:
        return n_blk * bs * bytes_per_token

    next_idx = 0
    n_total = len(requests)
    waiting: deque[_Req] = deque()
    running: list[_Req] = []
    finished: list[_Req] = []

    t = 0.0
    preemptions = 0
    step_count = 0
    running_sum = 0.0
    kv_util_sum = 0.0
    kv_util_max = 0.0
    waste_tokens_sum = 0.0
    alloc_tokens_sum = 0.0

    # Online controller state
    recent_lens: deque[int] = deque(maxlen=window_size)
    last_check_done = 0
    pending_target: int | None = None
    agree_streak = 0
    draining_for_block: int | None = None
    switch_events: list[dict] = []

    def refill_concurrency():
        nonlocal next_idx
        while len(waiting) + len(running) < concurrency and next_idx < n_total:
            p, g = requests[next_idx]
            waiting.append(_Req(rid=next_idx, prompt=p, output=g, arrive_t=t))
            next_idx += 1

    refill_concurrency()

    while waiting or running:
        # In-place drain completion
        if draining_for_block is not None and not running:
            old_b = cur_block
            cur_block = draining_for_block
            draining_for_block = None
            used_bytes = 0
            t += switch_overhead_s
            switch_events.append({
                "at_completed": len(finished),
                "time_s": t,
                "window_mean_len": float(np.mean(recent_lens)) if recent_lens else 0.0,
                "old_block": old_b,
                "new_block": cur_block,
            })

        prefill_toks_this_step = 0
        # 1. Admit from waiting queue (paused only during in_place_drain)
        if draining_for_block is None:
            while waiting and len(running) < max_num_seqs:
                cand = waiting[0]
                need = req_blocks(cand, cur_block)
                need_b = req_bytes(need, cur_block)
                if (
                    prefill_toks_this_step > 0
                    and prefill_toks_this_step + cand.prompt
                    > max_prefill_tokens_per_step
                ):
                    break
                if used_bytes + need_b <= kv_capacity_bytes:
                    waiting.popleft()
                    used_bytes += need_b
                    cand.blocks = need
                    cand.block_size = cur_block  # type: ignore[attr-defined]
                    cand.prefilled = True
                    running.append(cand)
                    prefill_toks_this_step += cand.prompt
                else:
                    break

        if not running:
            break

        # 2. Step time
        decode_reqs = len(running)
        active_tokens = sum(r.prompt + r.generated for r in running)
        active_blocks = sum(r.blocks for r in running)
        alloc_tokens = sum(r.blocks * req_block_size(r) for r in running)
        waste_tokens = max(0, alloc_tokens - active_tokens)

        dt = (
            params.c0
            + params.c_prefill * prefill_toks_this_step
            + params.c_decode * decode_reqs
            + params.c_kv * (active_tokens / 1000.0)
            + params.c_blk * (active_blocks / 100.0)
        )
        t += dt

        util = used_bytes / kv_capacity_bytes
        running_sum += decode_reqs * dt
        kv_util_sum += util * dt
        if util > kv_util_max:
            kv_util_max = util
        waste_tokens_sum += waste_tokens * dt
        alloc_tokens_sum += alloc_tokens * dt
        step_count += 1

        # 3. Advance running requests
        completed_now = []
        still_running = []
        for r in running:
            r.generated += 1
            if r.first_token_t is None:
                r.first_token_t = t
            if r.generated >= r.output:
                r.finish_t = t
                used_bytes -= req_bytes(r.blocks, req_block_size(r))
                r.blocks = 0
                completed_now.append(r)
                recent_lens.append(r.prompt + r.output)
            else:
                still_running.append(r)
        finished.extend(completed_now)
        running = still_running

        # 4. Allocate newly needed blocks (LIFO preemption if full)
        idx = 0
        while idx < len(running):
            r = running[idx]
            bs = req_block_size(r)
            need = req_blocks(r, bs)
            extra = need - r.blocks
            if extra > 0:
                extra_b = req_bytes(extra, bs)
                while used_bytes + extra_b > kv_capacity_bytes and len(running) > 1:
                    victim = running.pop()
                    if victim is r:
                        running.append(victim)
                        break
                    used_bytes -= req_bytes(victim.blocks, req_block_size(victim))
                    victim.blocks = 0
                    victim.generated = 0
                    victim.prefilled = False
                    waiting.appendleft(victim)
                    preemptions += 1
                if used_bytes + extra_b <= kv_capacity_bytes:
                    used_bytes += extra_b
                    r.blocks = need
            idx += 1

        # 5. Online sliding-window check (uses completed lengths only, zero oracle)
        if (
            draining_for_block is None
            and len(recent_lens) >= min(window_size, check_interval)
            and (len(finished) - last_check_done) >= check_interval
            and (waiting or next_idx < n_total)
        ):
            last_check_done = len(finished)
            l_hat = float(np.mean(recent_lens))
            target = select_block_size(l_hat, epsilon=epsilon, candidates=candidates)
            if target != cur_block:
                if target == pending_target:
                    agree_streak += 1
                else:
                    pending_target = target
                    agree_streak = 1
                if agree_streak >= confirm_windows:
                    if handoff_mode == "blue_green":
                        old_b = cur_block
                        cur_block = target
                        t += switch_overhead_s
                        switch_events.append({
                            "at_completed": len(finished),
                            "time_s": t,
                            "window_mean_len": l_hat,
                            "old_block": old_b,
                            "new_block": cur_block,
                        })
                    else:
                        draining_for_block = target
                    pending_target = None
                    agree_streak = 0
            else:
                pending_target = None
                agree_streak = 0

        refill_concurrency()

    ttfts = np.array([r.first_token_t - r.arrive_t for r in finished])
    tpots = np.array(
        [(r.finish_t - r.first_token_t) / max(r.output - 1, 1) for r in finished]
    )
    total_out = sum(r.output for r in finished)
    duration = max(t, 1e-9)

    return {
        "initial_block": initial_block,
        "handoff_mode": handoff_mode,
        "epsilon": epsilon,
        "window_size": window_size,
        "check_interval": check_interval,
        "confirm_windows": confirm_windows,
        "switch_overhead_s": switch_overhead_s,
        "ok": len(finished),
        "duration_s": duration,
        "req_per_s": len(finished) / duration,
        "output_tok_per_s": total_out / duration,
        "ttft_p50": float(np.percentile(ttfts, 50)),
        "ttft_p99": float(np.percentile(ttfts, 99)),
        "tpot_p50": float(np.percentile(tpots, 50)),
        "tpot_p99": float(np.percentile(tpots, 99)),
        "preemptions": preemptions,
        "kv_usage_mean": kv_util_sum / duration,
        "kv_usage_max": kv_util_max,
        "running_mean": running_sum / duration,
        "runtime_waste_share": (
            waste_tokens_sum / alloc_tokens_sum if alloc_tokens_sum > 0 else 0.0
        ),
        "steps": step_count,
        "num_switches": len(switch_events),
        "switch_events": switch_events,
    }


def simulate_heterogeneous_cluster(
    requests: list[tuple[int, int]],
    replica_blocks: tuple[int, int],
    params: StepTimingParams,
    prompt_threshold: int | None = 64,
    work_conserving: bool = True,
    kv_bytes_per_replica: int = DEFAULT_KV_BYTES,
    bytes_per_token: int = TINYLLAMA_KV_BYTES_PER_TOKEN,
    total_concurrency: int = 512,
    max_num_seqs_per_replica: int = 1024,
    max_prefill_tokens_per_step: int = 2048,
) -> dict:
    """Simulate a 2-replica cloud cluster with a central length-aware router.

    Each replica runs an unmodified vLLM instance with its own fixed block size
    (replica_blocks[0], replica_blocks[1]) and 512 MiB KV pool.
    Incoming requests enter a central gateway queue (closed-loop concurrency).
    - If prompt_threshold is None: homogeneous FIFO pull by whichever replica
      has free capacity.
    - If prompt_threshold is set: replica 0 (small block, e.g., B=16) prefers
      queued short prompts (P <= prompt_threshold), while replica 1 (larger block,
      e.g., B=32/64) prefers long prompts (P > prompt_threshold), inspecting ONLY
      prompt length known at arrival. When work_conserving=True, if a replica's
      preferred class is empty, it pulls from the other class so no GPU idles.
    """
    n_rep = 2
    n_blocks = [
        total_kv_blocks(b, kv_bytes_per_replica, bytes_per_token)
        for b in replica_blocks
    ]
    free = list(n_blocks)
    # Central router queues + per-replica preempted re-admit queues
    requeue: list[deque[_Req]] = [deque(), deque()]
    central_short: deque[_Req] = deque()
    central_long: deque[_Req] = deque()
    central_fifo: deque[_Req] = deque()

    running: list[list[_Req]] = [[], []]
    finished: list[_Req] = []
    next_t = [0.0, 0.0]
    preemptions = [0, 0]
    waste_sum = [0.0, 0.0]
    alloc_sum = [0.0, 0.0]
    running_sum = [0.0, 0.0]
    served_counts = [0, 0]
    overflow_counts = [0, 0]

    next_idx = 0
    n_total = len(requests)
    t_now = 0.0

    def in_flight_total() -> int:
        c = len(central_fifo) if prompt_threshold is None else (len(central_short) + len(central_long))
        return c + sum(len(requeue[i]) + len(running[i]) for i in range(n_rep))

    def refill():
        nonlocal next_idx
        while in_flight_total() < total_concurrency and next_idx < n_total:
            p, g = requests[next_idx]
            r = _Req(rid=next_idx, prompt=p, output=g, arrive_t=t_now)
            if prompt_threshold is None:
                central_fifo.append(r)
            elif p <= prompt_threshold:
                central_short.append(r)
            else:
                central_long.append(r)
            next_idx += 1

    def peek_next_for(ri: int) -> tuple[_Req | None, deque[_Req] | None, bool]:
        if requeue[ri]:
            return requeue[ri][0], requeue[ri], False
        if prompt_threshold is None:
            return (central_fifo[0], central_fifo, False) if central_fifo else (None, None, False)
        pref_q = central_short if ri == 0 else central_long
        other_q = central_long if ri == 0 else central_short
        if pref_q:
            return pref_q[0], pref_q, False
        if work_conserving and other_q:
            return other_q[0], other_q, True
        return None, None, False

    def has_work(ri: int) -> bool:
        if running[ri] or requeue[ri]:
            return True
        cand, _, _ = peek_next_for(ri)
        return cand is not None

    refill()

    while any(has_work(i) for i in range(n_rep)):
        active_reps = [i for i in range(n_rep) if has_work(i)]
        if not active_reps:
            break
        ri = min(active_reps, key=lambda i: next_t[i])
        t_now = max(t_now, next_t[ri])
        b = replica_blocks[ri]

        prefill_toks = 0
        while len(running[ri]) < max_num_seqs_per_replica:
            cand, src_q, is_ovf = peek_next_for(ri)
            if cand is None or src_q is None:
                break
            need = blocks_for_tokens(cand.prompt + cand.generated, b)
            if (
                prefill_toks > 0
                and prefill_toks + cand.prompt > max_prefill_tokens_per_step
            ):
                break
            if need <= free[ri]:
                src_q.popleft()
                free[ri] -= need
                cand.blocks = need
                cand.prefilled = True
                running[ri].append(cand)
                prefill_toks += cand.prompt
                if src_q is not requeue[ri]:
                    served_counts[ri] += 1
                    if is_ovf:
                        overflow_counts[ri] += 1
            else:
                break

        if not running[ri]:
            # If replica couldn't admit (unlikely), advance clock to other replica
            other = 1 - ri
            if has_work(other) and next_t[other] > next_t[ri]:
                next_t[ri] = next_t[other]
                continue
            break

        decode_reqs = len(running[ri])
        active_tokens = sum(r.prompt + r.generated for r in running[ri])
        active_blocks = sum(r.blocks for r in running[ri])
        alloc_tokens = active_blocks * b
        waste_tokens = max(0, alloc_tokens - active_tokens)

        dt = (
            params.c0
            + params.c_prefill * prefill_toks
            + params.c_decode * decode_reqs
            + params.c_kv * (active_tokens / 1000.0)
            + params.c_blk * (active_blocks / 100.0)
        )
        next_t[ri] = t_now + dt
        t_step = next_t[ri]

        running_sum[ri] += decode_reqs * dt
        waste_sum[ri] += waste_tokens * dt
        alloc_sum[ri] += alloc_tokens * dt

        still = []
        for r in running[ri]:
            r.generated += 1
            if r.first_token_t is None:
                r.first_token_t = t_step
            if r.generated >= r.output:
                r.finish_t = t_step
                free[ri] += r.blocks
                r.blocks = 0
                finished.append(r)
            else:
                still.append(r)
        running[ri] = still

        idx = 0
        while idx < len(running[ri]):
            r = running[ri][idx]
            need = blocks_for_tokens(r.prompt + r.generated, b)
            extra = need - r.blocks
            if extra > 0:
                while free[ri] < extra and len(running[ri]) > 1:
                    victim = running[ri].pop()
                    if victim is r:
                        running[ri].append(victim)
                        break
                    free[ri] += victim.blocks
                    victim.blocks = 0
                    victim.generated = 0
                    victim.prefilled = False
                    requeue[ri].appendleft(victim)
                    preemptions[ri] += 1
                if free[ri] >= extra:
                    free[ri] -= extra
                    r.blocks = need
            idx += 1

        refill()

    duration = max(max(next_t), 1e-9)
    ttfts = np.array([r.first_token_t - r.arrive_t for r in finished])
    tpots = np.array(
        [(r.finish_t - r.first_token_t) / max(r.output - 1, 1) for r in finished]
    )
    total_out = sum(r.output for r in finished)
    tot_alloc = sum(alloc_sum)
    return {
        "replica_blocks": list(replica_blocks),
        "prompt_threshold": prompt_threshold,
        "work_conserving": work_conserving,
        "ok": len(finished),
        "duration_s": duration,
        "req_per_s": len(finished) / duration,
        "output_tok_per_s": total_out / duration,
        "ttft_p50": float(np.percentile(ttfts, 50)),
        "ttft_p99": float(np.percentile(ttfts, 99)),
        "tpot_p50": float(np.percentile(tpots, 50)),
        "preemptions": sum(preemptions),
        "preemptions_per_replica": preemptions,
        "routed_counts": served_counts,
        "overflow_counts": overflow_counts,
        "runtime_waste_share": sum(waste_sum) / tot_alloc if tot_alloc > 0 else 0.0,
    }


def evaluate_policies(
    workloads: dict,
    params: StepTimingParams,
    block_sizes: tuple[int, ...] = (8, 16, 32, 64, 128),
    cuda_blocks: tuple[int, ...] = (16, 32, 64, 128),
    epsilons: tuple[float, ...] = (0.02, 0.05),
) -> dict:
    """Compare fixed block sizes, analytical selector, and oracle across workloads."""
    static_names = ["short", "long", "code", "mixed"]
    grid = {}
    for wname in static_names:
        reqs = workloads[wname]
        mean_l = float(np.mean([p + g for p, g in reqs]))
        grid[wname] = {"mean_len": mean_l, "blocks": {}}
        for b in block_sizes:
            res = simulate_workload(reqs, b, params=params)
            grid[wname]["blocks"][str(b)] = {
                k: v for k, v in res.items() if k != "features"
            }

    # Evaluate policies on static workloads
    policies = {}
    for b in block_sizes:
        policies[f"Fixed-{b}"] = {
            w: grid[w]["blocks"][str(b)] for w in static_names
        }

    for eps in epsilons:
        # CUDA-feasible selector (B in {16, 32, 64, 128})
        key = f"Selector-CUDA(eps={eps:.0%})"
        policies[key] = {}
        for w in static_names:
            chosen = select_block_size(
                grid[w]["mean_len"], epsilon=eps, candidates=cuda_blocks
            )
            policies[key][w] = {
                **grid[w]["blocks"][str(chosen)],
                "chosen_block": chosen,
            }
        # Full-range selector (B in {8, 16, 32, 64, 128})
        key_all = f"Selector-All(eps={eps:.0%})"
        policies[key_all] = {}
        for w in static_names:
            chosen = select_block_size(
                grid[w]["mean_len"], epsilon=eps, candidates=block_sizes
            )
            policies[key_all][w] = {
                **grid[w]["blocks"][str(chosen)],
                "chosen_block": chosen,
            }

    # Oracle (CUDA-feasible and full-range)
    for label, cand in [("Oracle-CUDA", cuda_blocks), ("Oracle-All", block_sizes)]:
        policies[label] = {}
        for w in static_names:
            best_b = max(
                cand, key=lambda b: grid[w]["blocks"][str(b)]["req_per_s"]
            )
            policies[label][w] = {
                **grid[w]["blocks"][str(best_b)],
                "chosen_block": best_b,
            }

    # Shifting 3-phase workload (short -> conv -> code)
    phases = workloads["shifting_phases"]
    shifting = {}
    phase_grid = {}
    for pname, preqs in phases:
        pmean = float(np.mean([p + g for p, g in preqs]))
        phase_grid[pname] = {"mean_len": pmean, "blocks": {}}
        for b in block_sizes:
            res = simulate_workload(preqs, b, params=params)
            phase_grid[pname]["blocks"][str(b)] = {
                k: v for k, v in res.items() if k != "features"
            }

    def agg_phases(chooser):
        tot_reqs = 0
        tot_toks = 0
        tot_dur = 0.0
        tot_preempt = 0
        chosen_seq = []
        for pname, preqs in phases:
            b = chooser(pname, phase_grid[pname]["mean_len"])
            r = phase_grid[pname]["blocks"][str(b)]
            tot_reqs += r["ok"]
            tot_toks += sum(g for _, g in preqs)
            tot_dur += r["duration_s"]
            tot_preempt += r["preemptions"]
            chosen_seq.append(b)
        return {
            "chosen_blocks": chosen_seq,
            "duration_s": tot_dur,
            "req_per_s": tot_reqs / tot_dur,
            "output_tok_per_s": tot_toks / tot_dur,
            "preemptions": tot_preempt,
        }

    for b in block_sizes:
        shifting[f"Fixed-{b}"] = agg_phases(lambda _p, _m, bb=b: bb)
    for eps in epsilons:
        shifting[f"Selector-CUDA(eps={eps:.0%})"] = agg_phases(
            lambda _p, m, e=eps: select_block_size(m, e, cuda_blocks)
        )
        shifting[f"Selector-All(eps={eps:.0%})"] = agg_phases(
            lambda _p, m, e=eps: select_block_size(m, e, block_sizes)
        )
    shifting["Oracle-CUDA"] = agg_phases(
        lambda p, _m: max(
            cuda_blocks, key=lambda b: phase_grid[p]["blocks"][str(b)]["req_per_s"]
        )
    )
    shifting["Oracle-All"] = agg_phases(
        lambda p, _m: max(
            block_sizes, key=lambda b: phase_grid[p]["blocks"][str(b)]["req_per_s"]
        )
    )

    # True online sliding-window controller on the continuous concatenated stream
    # (no phase-boundary knowledge, starting cold from vLLM default B=64)
    continuous_stream = [req for _, preqs in phases for req in preqs]
    online_shifting = {
        "Fixed-64 (continuous)": simulate_workload(continuous_stream, 64, params=params),
        "Fixed-16 (continuous)": simulate_workload(continuous_stream, 16, params=params),
        "Fixed-32 (continuous)": simulate_workload(continuous_stream, 32, params=params),
        "Fixed-128 (continuous)": simulate_workload(continuous_stream, 128, params=params),
        "Online-BlueGreen(eps=2%)": simulate_online_shifting(
            continuous_stream, params, initial_block=64, epsilon=0.02,
            candidates=cuda_blocks, window_size=64, check_interval=32,
            confirm_windows=2, handoff_mode="blue_green", switch_overhead_s=0.0,
        ),
        "Online-InPlaceDrain(eps=2%)": simulate_online_shifting(
            continuous_stream, params, initial_block=64, epsilon=0.02,
            candidates=cuda_blocks, window_size=64, check_interval=32,
            confirm_windows=2, handoff_mode="in_place_drain", switch_overhead_s=0.0,
        ),
    }
    # Strip internal features from continuous static baselines
    for k, v in online_shifting.items():
        v.pop("features", None)

    # Heterogeneous 2-replica cloud cluster evaluation (mixed workloads)
    # 1) 50/50 mixed (1000 reqs from workloads["mixed"])
    # 2) Short-heavy realistic API gateway mix (1600 short + 200 long, shuffled)
    import random as _random
    rng_cl = _random.Random(77)
    short_heavy_mix = rng_cl.sample(workloads["short"], 1600) + rng_cl.sample(workloads["long"], 200)
    rng_cl.shuffle(short_heavy_mix)

    hetero_cluster = {}
    for mlabel, mreqs in [("mixed_50_50", workloads["mixed"]), ("mixed_89_11_api", short_heavy_mix)]:
        hetero_cluster[mlabel] = {
            "Homo-64+64": simulate_heterogeneous_cluster(
                mreqs, (64, 64), params, prompt_threshold=None, work_conserving=True
            ),
            "Homo-64+64(P<=64)": simulate_heterogeneous_cluster(
                mreqs, (64, 64), params, prompt_threshold=64, work_conserving=True
            ),
            "Homo-32+32": simulate_heterogeneous_cluster(
                mreqs, (32, 32), params, prompt_threshold=None, work_conserving=True
            ),
            "Homo-16+16": simulate_heterogeneous_cluster(
                mreqs, (16, 16), params, prompt_threshold=None, work_conserving=True
            ),
            "Homo-16+16(P<=64)": simulate_heterogeneous_cluster(
                mreqs, (16, 16), params, prompt_threshold=64, work_conserving=True
            ),
            "Hetero-16+32(P<=64)": simulate_heterogeneous_cluster(
                mreqs, (16, 32), params, prompt_threshold=64, work_conserving=True
            ),
            "Hetero-16+64(P<=64)": simulate_heterogeneous_cluster(
                mreqs, (16, 64), params, prompt_threshold=64, work_conserving=True
            ),
        }

    return {
        "grid": grid,
        "policies": policies,
        "shifting": shifting,
        "phase_grid": phase_grid,
        "online_shifting": online_shifting,
        "hetero_cluster": hetero_cluster,
    }


if __name__ == "__main__":
    import json
    import pathlib
    from workload import build_sim_workloads

    work = build_sim_workloads()
    params_path = pathlib.Path("results/calibrated_params.json")
    if params_path.exists():
        d = json.loads(params_path.read_text())["params"]
        params = StepTimingParams(**d)
        print("Loaded calibrated params:", params)
    else:
        params = StepTimingParams()
        print("Using default uncalibrated params (run calibrate.py first)")

    out = evaluate_policies(work, params)
    out_path = pathlib.Path("results/sim_policy_eval.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("\nShifting 3-phase workload summary:")
    for name, res in out["shifting"].items():
        print(
            f"  {name:<26} blocks={res['chosen_blocks']} "
            f"dur={res['duration_s']:.1f}s "
            f"req/s={res['req_per_s']:.2f} "
            f"tok/s={res['output_tok_per_s']:.1f} "
            f"preempt={res['preemptions']}"
        )
