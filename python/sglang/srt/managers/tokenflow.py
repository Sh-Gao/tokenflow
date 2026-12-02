# SPDX-License-Identifier: Apache-2.0
"""TokenFlow's two-stage streaming scheduler and GPU/CPU KV transfer policy."""

from __future__ import annotations

import json
import logging
import math
import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BufferState:
    tokens: float = 0.0
    produced: int = 0
    rebuffer_s: float = 0.0
    arrival: int = 0

    def update(self, produced: int, speed: float, elapsed: float):
        # Consumption starts at the first token; an empty buffer carries no debt.
        if self.produced:
            self.rebuffer_s += max(elapsed - self.tokens / speed, 0.0)
            self.tokens = max(self.tokens - elapsed * speed, 0.0)
        self.tokens += produced - self.produced
        self.produced = produced


def working_set_size(memory_tokens, mean_tokens, running, relaxation, maximum):
    static = min(maximum, max(1, int(memory_tokens / mean_tokens)))
    scheduled = max(1, math.floor(static - relaxation * max(static - running, 0)))
    return static, scheduled


class TokenFlow:
    def __init__(self, config, tree_cache, memory_tokens, page_size):
        self.interval = config.tokenflow_interval
        self.output_speed = config.tokenflow_output_speed
        self.conservativeness = config.tokenflow_buffer_conservativeness
        self.relaxation = config.tokenflow_working_set_lambda
        self.gamma = config.tokenflow_buffer_penalty
        self.ablation = config.tokenflow_ablation
        self.maximum = config.max_running_requests or tree_cache.req_to_token_pool.size
        if (
            not all(
                math.isfinite(x) and x > 0
                for x in (
                    self.interval,
                    self.output_speed,
                    self.conservativeness,
                    self.gamma,
                )
            )
            or not 0 <= self.relaxation <= 1
            or self.conservativeness < 1
        ):
            raise ValueError(
                "Invalid TokenFlow time, speed, safety or utility parameters"
            )
        self.tree_cache = tree_cache
        self.memory_tokens = memory_tokens
        self.page_size = page_size
        self.states: dict[str, BufferState] = {}
        self.members: set[str] = set()
        self.allowed: set[str] = set()
        self.output_limits: dict[str, int] | None = {}
        self.decode_reserve = math.ceil(self.interval / 0.02)
        self.last_update = time.monotonic()
        self.last_schedule = -math.inf
        self.arrivals = 0
        self.decode_samples = deque(maxlen=32)
        self.prefill_samples = deque(maxlen=32)
        self.transfer_samples = {k: deque(maxlen=32) for k in ("load", "write")}
        self.transfer_origin = None
        self.seen_acks = {"write": {}, "load": {}}
        self.transfer_intervals = deque(maxlen=128)
        self.counters = Counter()
        self.last_plan = {}
        self.forward_start = None
        self.service_samples = deque(maxlen=128)
        self.last_result = None
        self.urgent = set()
        self.running_tails = {}
        self.fcfs = False
        self.prefill_groups = {}
        self.preload_event = None
        self.windows = deque()
        self.gpu_samples = {"decode": deque(maxlen=32), "prefill": deque(maxlen=32)}
        cc = tree_cache.cache_controller
        cc.tokenflow_write_budget = 0
        cc.tokenflow_load_chunk = page_size
        cc.tokenflow_transfer_counts = Counter()
        cc.tokenflow_serial_io = self.ablation == "serial-io"
        cc.tokenflow_states = self.states
        cc.tokenflow_reorder = self.ablation != "no-write-reorder"
        cc.tokenflow_retiring = set()
        cc.tokenflow_owner = None
        # One independently evictable radix segment, in whole allocator pages.
        cc.tokenflow_segment = max(page_size, 256 // page_size * page_size)
        if self.ablation == "no-load-evict-overlap":
            cc.tokenflow_serial_recovery = True

    def speed(self, req):
        return (req.sampling_params.custom_params or {}).get(
            "output_speed", self.output_speed
        )

    def begin_forward(self, batch):
        self.forward_start = time.monotonic()
        self.forward_tokens = (
            batch.extend_num_tokens
            if batch.forward_mode.is_extend()
            else len(batch.reqs)
        )

    def end_forward(self, batch):
        now = time.monotonic()
        elapsed = now - self.forward_start
        cycle = now - (self.last_result or self.forward_start)
        self.last_result = now
        self.service_samples.append(
            (elapsed if batch.forward_mode.is_decode() else 0, cycle)
        )
        if batch.forward_mode.is_decode():
            self.decode_samples.append((len(batch.reqs), elapsed))
        elif batch.forward_mode.is_extend() and self.forward_tokens:
            self.prefill_samples.append((self.forward_tokens, elapsed))

    def decode_seconds(self, size):
        if not self.decode_samples:
            return 0.02  # Cold-start estimate, replaced by measured step times.
        counts, seconds = zip(*self.decode_samples)
        n, mean = statistics.mean(counts), statistics.mean(seconds)
        variance = sum((x - n) ** 2 for x in counts)
        slope = (
            max(
                0.0,
                sum((x - n) * (y - mean) for x, y in self.decode_samples) / variance,
            )
            if variance
            else 0.0
        )
        return max(0.001, mean + slope * (size - n))

    def prefill_seconds(self, tokens):
        per_token = (
            sum(t for _, t in self.prefill_samples)
            / sum(n for n, _ in self.prefill_samples)
            if self.prefill_samples
            else 0.0002
        )
        return tokens * per_token

    def observe_transfers(self):
        cc = self.tree_cache.cache_controller
        while self.windows:
            start, end, kind, units, ack = self.windows[0]
            if not end.query() or (ack is not None and not ack.finish_event.query()):
                break
            self.windows.popleft()
            seconds = start.elapsed_time(end) / 1000
            self.gpu_samples[kind].append((units, seconds))
            if ack is not None:
                self.counters["timed_write_windows"] += 1
                overrun = end.elapsed_time(ack.finish_event) / 1000
                self.counters["write_window_overruns"] += overrun > 0
                self.counters["write_window_overrun_s"] += max(0, overrun)
        for direction, samples in self.transfer_samples.items():
            seen = {}
            for ack in getattr(cc, f"ack_{direction}_queue"):
                if ack.timing_enabled and ack.finish_event.query():
                    key = id(ack.finish_event)
                    seen[key] = ack.finish_event
                    if key in self.seen_acks[direction]:
                        continue
                    elapsed = ack.start_event.elapsed_time(ack.finish_event) / 1000
                    if elapsed > 0:
                        samples.append((ack.num_tokens, elapsed))
                        if self.transfer_origin is None:
                            self.transfer_origin = ack.start_event
                        start = (
                            self.transfer_origin.elapsed_time(ack.start_event) / 1000
                        )
                        end = start + elapsed
                        for other, low, high in self.transfer_intervals:
                            if other != direction:
                                self.counters["io_event_overlap_s"] += max(
                                    0.0, min(end, high) - max(start, low)
                                )
                        self.transfer_intervals.append((direction, start, end))
            self.seen_acks[direction] = seen

    def bandwidth(self, direction):
        samples = self.transfer_samples[direction]
        if samples:
            return sum(n for n, _ in samples) / sum(t for _, t in samples)
        # Bootstrap only: 8 GiB/s, expressed in actual KV-token bytes.
        return (
            8 * 1024**3 / self.tree_cache.cache_controller.mem_pool_host.size_per_token
        )

    def transfer_seconds(self, direction, tokens):
        cc = self.tree_cache.cache_controller
        pending = sum(
            len(op.device_indices) for op in getattr(cc, f"{direction}_queue")
        )
        pending += sum(a.num_tokens for a in getattr(cc, f"ack_{direction}_queue"))
        return (pending + tokens) / self.bandwidth(direction)

    def resume_cost(self, req, ready=0.0, io_ready=None):
        missing = max(
            len(req.origin_input_ids) + len(req.output_ids) - req.prefix_len - 1, 0
        )
        host = min(req.host_hit_length, missing)
        recompute = ready + self.prefill_seconds(missing)
        if io_ready is None:
            io_ready = self.transfer_seconds("load", 0) + self.transfer_seconds(
                "write", 0
            )
        load = (
            max(ready, io_ready)
            + host / self.bandwidth("load")
            + self.prefill_seconds(missing - host)
        )
        return (
            ("recompute", recompute)
            if not host or (self.ablation != "always-load" and recompute < load)
            else ("load", load)
        )

    def prepare_resume(self, req):
        if req.host_hit_length:
            mode, _ = self.resume_cost(req)
            if (
                mode == "load"
                and req.output_ids
                and self.ablation == "no-load-evict-overlap"
                and self.pending_evict()
            ):
                self.counters["serialized_recovery_waits"] += 1
                return "wait"
            self.counters[f"{mode}_choices"] += 1
            if mode == "recompute":
                req.host_hit_length = 0
                req.host_loaded_length = 0
                req.best_match_node = req.last_node
            return mode
        return "recompute"

    def partition_prefill(self, req, adder, mode):
        # Keep long replays out of first-token batches. The native adder owns
        # page alignment, remaining capacity and the continuation of each chunk.
        uncovered = len(req.origin_input_ids) + len(req.output_ids) - req.prefix_len - 1
        if mode == "load":
            uncovered -= req.host_hit_length
        replay = bool(req.output_ids) and uncovered >= self.page_size
        if self.ablation == "no-prefill-partition":
            return False
        if (
            adder.can_run_list
            and self.prefill_groups.get(adder.can_run_list[0].rid) != replay
        ):
            self.counters["prefill_partitions"] += 1
            return True
        self.prefill_groups[req.rid] = replay
        if replay and adder.rem_chunk_tokens:
            per_token = self.prefill_seconds(1)
            limit = max(
                self.page_size,
                int(self.interval / per_token) // self.page_size * self.page_size,
            )
            adder.rem_chunk_tokens = min(adder.rem_chunk_tokens, limit)
        return False

    def safe_to_pause(self, req):
        if self.ablation == "no-safety":
            return bool(req.output_ids)
        tail = max(req.kv.kv_committed_len - req.kv.cache_protected_len, 0)
        switch = (
            self.interval
            + self.transfer_seconds("write", tail)
            + self.transfer_seconds("load", req.kv.kv_committed_len)
        )
        return (
            bool(req.output_ids)
            and self.states[req.rid].tokens
            >= self.conservativeness * self.speed(req) * switch
        )

    def footprint(self, req):
        remaining = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
        growth = min(remaining, self.decode_reserve)
        if self.ablation == "no-slice-budget" or self.fcfs:
            growth = remaining
        tokens = len(req.origin_input_ids) + len(req.output_ids) + growth
        # Match PrefillAdder's extra page for allocator alignment.
        return math.ceil(tokens / self.page_size) * self.page_size + self.page_size

    def utility(self, req, delay, size):
        if self.ablation == "no-score-io":
            delay = 0.0
        state = self.states[req.rid]
        rate = 1 / self.decode_seconds(size)
        duration = max(self.interval - delay, 0.0)
        generated = min(
            rate * duration, req.sampling_params.max_new_tokens - len(req.output_ids)
        )
        if self.ablation == "no-buffer-utility":
            return generated
        # Use the known output limit as the online proxy for Eq. 1's length.
        tau = max(1.0, 0.1 * req.sampling_params.max_new_tokens)
        value = min(1.0, max(0.0, 2 - state.tokens / tau))
        off_buffer = max(state.tokens - self.speed(req) * self.interval, 0.0)
        before_forward = max(
            state.tokens - self.speed(req) * min(delay, self.interval), 0.0
        )
        on_buffer = max(0.0, before_forward + generated - self.speed(req) * duration)
        # Marginal Eq.3 utility versus not running: avoids the paper's sign
        # ambiguity (subtracting exp(-b) alone would favor a fuller buffer).
        score = value * generated + self.gamma * (
            math.exp(-off_buffer) - math.exp(-on_buffer)
        )
        if state.produced and self.ablation != "no-urgent-resume":
            cover = state.tokens / self.speed(req)
            # Waiting another slice delays the next deliverable token even
            # when restoring the request already takes longer than one slice.
            saved_stall = min(self.interval, max(0.0, delay + self.interval - cover))
            score += self.gamma * self.speed(req) * saved_stall
        return score

    def choose(self, order, pinned, running_ids):
        selected = list(pinned)
        used = sum(self.footprint(r) for r in pinned)
        for req in order:
            cost = self.footprint(req)
            if used + cost <= self.memory_tokens and len(selected) < self.maximum:
                selected.append(req)
                used += cost
        victim_write = sum(self.running_tails.values()) - sum(
            self.running_tails.get(r.rid, 0) for r in selected
        )
        io_ready = self.transfer_seconds("write", victim_write) + self.transfer_seconds(
            "load", 0
        )
        delay, total = 0.0, 0.0
        for req in selected:
            if req.rid not in running_ids:
                _, delay = self.resume_cost(req, delay, io_ready)
            total += self.utility(req, delay, len(selected))
        return selected, (sum(r.rid in self.urgent for r in selected), total)

    def slice_limits(self, selected):
        return {
            r.rid: min(
                r.sampling_params.max_new_tokens,
                len(r.output_ids) + self.decode_reserve,
            )
            for r in selected
        }

    def update(self, running, waiting, chunked_req=None, *, now=None):
        now = time.monotonic() if now is None else now
        elapsed = now - self.last_update
        self.last_update = now
        live = list(running) + list(waiting) + ([chunked_req] if chunked_req else [])
        live = [r for r in live if not r.finished()]
        previous = self.states
        self.states = {}
        for req in live:
            if req.rid not in previous:
                previous[req.rid] = BufferState(arrival=self.arrivals)
                self.arrivals += 1
            state = previous[req.rid]
            state.update(
                len(req.output_ids), self.speed(req), elapsed if state.produced else 0.0
            )
            self.states[req.rid] = state
        self.members.intersection_update(self.states)
        self.allowed.intersection_update(self.states)
        self.tree_cache.cache_controller.tokenflow_states = self.states
        self.tree_cache.cache_controller.tokenflow_retiring.intersection_update(
            r.rid for r in waiting
        )
        self.prefill_groups.clear()
        if not live:
            if previous:
                self.log_state()
                self.decode_samples.clear()
                self.prefill_samples.clear()
                self.service_samples.clear()
                self.last_result = None
            self.last_schedule = -math.inf
            self.output_limits = {}
            return []
        if self.ablation == "native-scheduler":
            self.allowed = set(self.states)
            self.output_limits = None
            if now - self.last_schedule >= self.interval:
                self.last_schedule = now
                self.counters["schedules"] += 1
                self.last_plan = dict(
                    working_set=0,
                    resident=len(running),
                    selected=len(running),
                    victims=[],
                )
                self.log_state()
            return []
        if chunked_req is not None:
            return []
        exhausted = self.output_limits is not None and any(
            len(r.output_ids) >= self.output_limits.get(r.rid, math.inf)
            for r in running
        )
        if now - self.last_schedule < self.interval and self.allowed and not exhausted:
            return []
        self.counters["slice_exhaustions"] += exhausted
        # Conservative next-slice headroom from the fastest recent decode step.
        seconds = (
            min(t for _, t in self.decode_samples) if self.decode_samples else 0.02
        )
        self.decode_reserve = math.ceil(self.interval / seconds)
        critical = any(
            self.states[r.rid].tokens / self.speed(r)
            <= self.interval * self.conservativeness
            for r in running
        )
        if not waiting and not critical and self.ablation != "no-pressure-gate":
            self.fcfs = False
            self.members = {r.rid for r in running}
            self.allowed = self.members.copy()
            self.output_limits = (
                None
                if self.ablation == "no-slice-budget"
                else self.slice_limits(running)
            )
            self.counters["unpressured_slices"] += 1
            self.last_schedule = now
            return []
        self.last_schedule = now
        self.counters["schedules"] += 1
        for req in waiting:
            req.init_next_round_input(self.tree_cache)
        running_ids = {r.rid for r in running}
        self.members.update(running_ids)
        mean_tokens = statistics.mean(
            len(r.origin_input_ids) + len(r.output_ids) for r in live
        )
        static, limit = working_set_size(
            self.memory_tokens, mean_tokens, len(running), self.relaxation, self.maximum
        )
        if self.ablation == "no-working-set":
            limit = self.maximum
        # Finish established streams before admitting replacements. A resident
        # stream whose buffer cannot cover a switch keeps its seat until safe.
        if len(self.members) > limit:
            old = [r for r in live if r.rid in self.members]
            fixed = {r.rid for r in running if not self.safe_to_pause(r)}
            old.sort(
                key=lambda r: (
                    r.rid not in fixed,
                    not bool(r.output_ids),
                    self.states[r.rid].tokens / self.speed(r)
                    - (0 if r.rid in running_ids else self.resume_cost(r)[1]),
                    self.states[r.rid].arrival,
                )
            )
            keep = {r.rid for r in old[: max(limit, len(fixed))]}
            self.counters["working_set_removals"] += len(self.members - keep)
            self.members = keep
        capacity = (
            static / self.decode_seconds(static) if self.decode_samples else math.inf
        )
        if self.service_samples and self.decode_samples:
            decoding, service = map(sum, zip(*self.service_samples))
            if decoding > 0:
                capacity *= decoding / service
        if self.ablation == "no-capacity":
            capacity = math.inf
        demand = sum(self.speed(r) for r in live if r.rid in self.members)
        fallback = demand > capacity
        if fallback:
            self.counters["fcfs_fallbacks"] += 1
        safe = not running or all(self.safe_to_pause(r) for r in running)
        for req in sorted(
            waiting, key=lambda r: (not bool(r.output_ids), self.states[r.rid].arrival)
        ):
            if req.rid in self.members:
                continue
            if fallback or len(self.members) >= limit:
                break
            if demand + self.speed(req) > capacity:
                self.counters["capacity_blocks"] += 1
                if self.members:
                    break
                # An unsatisfiable consumer rate must not prevent all progress.
                # Serve the oldest request alone in best-effort FCFS mode.
                fallback = True
                self.counters["fcfs_fallbacks"] += 1
            if not safe:
                self.counters["safe_admission_blocks"] += 1
                break
            self.members.add(req.rid)
            demand += self.speed(req)
            self.counters["working_set_admissions"] += 1
            if fallback:
                break
        self.fcfs = fallback
        pinned = [
            r
            for r in running
            if (not r.output_ids if fallback else not self.safe_to_pause(r))
        ]
        pinned_ids = {r.rid for r in pinned}
        candidates = [
            r for r in live if r.rid in self.members and r.rid not in pinned_ids
        ]
        self.running_tails = {
            r.rid: max(0, r.kv.kv_committed_len - r.kv.cache_protected_len)
            for r in running
        }
        self.urgent = (
            {
                r.rid
                for r in candidates
                if r.rid not in running_ids
                and r.output_ids
                and self.states[r.rid].tokens / self.speed(r)
                <= self.interval + self.resume_cost(r)[1]
            }
            if not fallback and self.ablation != "no-urgent-resume"
            else set()
        )
        if fallback:
            candidates.sort(key=lambda r: self.states[r.rid].arrival)
        else:
            candidates.sort(
                key=lambda r: (
                    r.rid not in self.urgent,
                    -self.utility(
                        r,
                        0 if r.rid in running_ids else self.resume_cost(r)[1],
                        len(self.members),
                    ),
                    self.states[r.rid].arrival,
                )
            )
        selected, objective = self.choose(candidates, pinned, running_ids)
        if fallback and not selected and candidates:
            selected = candidates[:1]
        if not fallback and self.ablation != "no-local-search":
            for _ in range(5):
                improved = False
                for i in range(len(candidates) - 1):
                    trial = list(candidates)
                    trial[i], trial[i + 1] = trial[i + 1], trial[i]
                    trial_set, value = self.choose(trial, pinned, running_ids)
                    if value > objective:
                        candidates, selected, objective = trial, trial_set, value
                        self.counters["local_swaps"] += 1
                        improved = True
                        break
                if not improved:
                    break
        self.allowed = {r.rid for r in selected}
        self.output_limits = (
            None
            if fallback or self.ablation == "no-slice-budget"
            else self.slice_limits(selected)
        )
        for i, req in enumerate(selected):
            req.priority = len(selected) - i
        victims = [r for r in running if r.rid not in self.allowed]
        self.tree_cache.cache_controller.tokenflow_retiring.update(
            r.rid for r in victims
        )
        self.counters["proactive_preemptions"] += len(victims)
        self.last_plan = dict(
            static=static,
            working_set=len(self.members),
            limit=limit,
            resident=len(running),
            selected=len(selected),
            demand=demand,
            capacity=capacity if math.isfinite(capacity) else None,
            fallback=fallback,
            decode_reserve=self.decode_reserve,
            victims=[r.rid for r in victims],
            urgent_selected=len(self.urgent & self.allowed),
        )
        self.log_state()
        return victims

    def write_budget(self, size):
        if self.ablation == "no-transfer-budget":
            return self.memory_tokens
        seconds = self.decode_seconds(max(size, 1))
        return max(
            self.page_size,
            int(0.8 * self.bandwidth("write") * seconds)
            // self.page_size
            * self.page_size,
        )

    def begin_compute(self, batch):
        from sglang.srt.mem_cache.l2_transfer import make_timing_event_pair

        cc = self.tree_cache.cache_controller
        kind = "decode" if batch.forward_mode.is_decode() else "prefill"
        units = len(batch.reqs) if kind == "decode" else max(batch.extend_num_tokens, 1)
        samples = self.gpu_samples[kind]
        seconds = (
            self.decode_seconds(units)
            if kind == "decode"
            else self.prefill_seconds(units)
        )
        if samples:
            if kind == "prefill":
                seconds = (
                    units * sum(t for _, t in samples) / sum(n for n, _ in samples)
                )
            else:
                nearest = min(abs(n - units) for n, _ in samples)
                seconds = statistics.mean(
                    t for n, t in samples if abs(n - units) == nearest
                )
        budget = max(
            self.page_size,
            int(0.8 * seconds * self.bandwidth("write"))
            // self.page_size
            * self.page_size,
        )
        budget -= sum(
            a.num_tokens for a in cc.ack_write_queue if not a.finish_event.query()
        )
        cc.tokenflow_write_budget = (
            self.memory_tokens if self.ablation == "no-transfer-budget" else budget
        )
        start, end, timed = make_timing_event_pair()
        start.record()
        before = len(cc.ack_write_queue)
        cc.start_writing()
        cc.tokenflow_write_budget = 0
        ack = cc.ack_write_queue[-1] if len(cc.ack_write_queue) > before else None
        if timed:
            self.windows.append((start, end, kind, units, ack))
        self.compute_end = end

    def pending_evict(self):
        cc = self.tree_cache.cache_controller
        retiring = cc.tokenflow_retiring
        return any(op.tokenflow_owner in retiring for op in cc.write_queue) or any(
            retiring.intersection(ack.tokenflow_owners) for ack in cc.ack_write_queue
        )

    def advance_load(self, waiting, running, chunked_req):
        """Stage one host-backed prefix segment before native whole-request admission."""
        from sglang.srt.mem_cache.common import match_kv_cache

        cc = self.tree_cache.cache_controller
        if self.preload_event is not None:
            if not self.preload_event.query():
                return True
            self.preload_event = None
        if chunked_req is not None:
            return False
        resuming = [r for r in waiting if r.output_ids and r.rid in self.allowed]
        if not resuming:
            return False
        req = max(resuming, key=lambda r: r.priority)
        req.init_next_round_input(self.tree_cache)
        if not req.host_hit_length or self.resume_cost(req)[0] != "load":
            return False
        pending_evict = self.pending_evict()
        if self.ablation == "no-load-evict-overlap" and pending_evict:
            self.counters["serialized_recovery_waits"] += 1
            return True
        # Native matching can split an existing shared radix edge at this
        # page boundary; load_back pins its source and destination until ACK.
        available = self.tree_cache.token_to_kv_pool_allocator.available_size()
        segment = min(
            req.host_hit_length, cc.tokenflow_segment, cc.tokenflow_load_chunk
        )
        headroom = (len(running) + 1) * self.page_size
        if available + self.tree_cache.full_evictable_size() < segment + headroom:
            return False
        original = req.host_hit_length
        match = match_kv_cache(
            req,
            self.tree_cache,
            req.full_untruncated_fill_ids,
            max_prefix_len=req.prefix_len + segment,
        )
        if not match.host_hit_length or not self.tree_cache.has_free_load_back_slot():
            return False
        if not self.tree_cache.load_back(match.best_match_node, req=req):
            return False
        cc.start_loading()
        self.preload_event = cc.ack_load_queue[-1].finish_event
        cc.tokenflow_read_event = self.preload_event
        self.counters["staged_loads"] += 1
        self.counters["staged_load_tokens"] += match.host_hit_length
        self.counters["loads_before_last_evict"] += pending_evict
        self.counters["loads_without_whole_free_space"] += available < original
        return True

    def checkpoint(self, reqs):
        budget = self.write_budget(len(reqs))
        cc = self.tree_cache.cache_controller
        cc.tokenflow_load_chunk = max(
            self.page_size,
            int(0.8 * self.decode_seconds(max(1, len(reqs))) * self.bandwidth("load"))
            // self.page_size
            * self.page_size,
        )
        self.counters["checkpoint_steps"] += 1
        if self.ablation == "no-proactive-write":
            return
        # Larger virtual buffers are likelier to be preempted (§5.2).
        ordered = (
            reqs
            if self.ablation == "no-write-reorder"
            else sorted(
                reqs,
                key=lambda r: self.states.get(r.rid, BufferState()).tokens,
                reverse=True,
            )
        )
        self.counters["write_reorders"] += ordered != reqs
        for req in ordered:
            if req.finished() or not req.kv.holds_kv or req.skip_radix_cache_insert:
                continue
            length = req.kv.kv_committed_len // self.page_size * self.page_size
            amount = min(length - req.kv.cache_protected_len, budget)
            if amount >= self.page_size:
                req.refresh_fill_ids()
                self.tree_cache.checkpoint(
                    req, up_to=req.kv.cache_protected_len + amount
                )
                self.counters["checkpoint_tokens"] += amount
                budget -= amount

    def flush_idle(self):
        cc = self.tree_cache.cache_controller
        cc.tokenflow_write_budget = self.write_budget(1)
        cc.start_writing()
        cc.tokenflow_write_budget = 0

    def log_state(self):
        logger.info(
            "TokenFlowPaper %s",
            json.dumps(
                {
                    "ablation": self.ablation,
                    **self.last_plan,
                    "counters": dict(self.counters),
                    "transfers": dict(
                        self.tree_cache.cache_controller.tokenflow_transfer_counts
                    ),
                }
            ),
        )
