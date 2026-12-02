"""Exercise Fig. 10 with real radix locks, GPU rows, KV bytes and CUDA kernels."""

import argparse
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.managers.tokenflow import BufferState, TokenFlow
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import match_prefix
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures


class Probe(UnifiedRadixCacheFixtures, unittest.TestCase):
    cfg = CacheConfig(
        page_size=16,
        kv_size=2048,
        max_context_len=1536,
        num_layers=16,
        head_num=8,
        head_dim=128,
    )

    def run_probe(self, mode, *, transfer_range=torch.cuda.nvtx.range, cancel=False):
        cache, allocator, row_pool = self._build_hicache_fixture()
        cache.write_through_threshold = 1
        cc = cache.cache_controller
        policy = TokenFlow(
            SimpleNamespace(
                tokenflow_interval=1.0,
                tokenflow_output_speed=20.0,
                tokenflow_buffer_conservativeness=1.0,
                tokenflow_working_set_lambda=0.5,
                tokenflow_buffer_penalty=1.0,
                tokenflow_ablation=mode,
                max_running_requests=4,
            ),
            cache,
            self.cfg.kv_size,
            self.cfg.page_size,
        )
        segment = cc.tokenflow_segment
        cc.tokenflow_load_chunk = segment
        kv = allocator.get_kvcache()

        def mark(rows, shift):
            token = (torch.arange(len(rows), device=rows.device) % 71).reshape(-1, 1, 1)
            for layer in range(self.cfg.num_layers):
                kv.get_key_buffer(layer)[rows] = (token + shift + layer).to(
                    self.cfg.dtype
                )
                kv.get_value_buffer(layer)[rows] = (token + shift - layer).to(
                    self.cfg.dtype
                )

        def verify(rows, shift):
            token = (torch.arange(len(rows), device=rows.device) % 71).reshape(-1, 1, 1)
            for layer in range(self.cfg.num_layers):
                assert (
                    (kv.get_key_buffer(layer)[rows] == token + shift + layer)
                    .all()
                    .item()
                )
                assert (
                    (kv.get_value_buffer(layer)[rows] == token + shift - layer)
                    .all()
                    .item()
                )

        def retire(start, size, shift):
            tokens = list(range(start, start + size))
            req, rows = self._make_inflight_req(
                cache, allocator, row_pool, tokens, allocated=True
            )
            req.output_ids.append(start + size)
            req.priority = 1
            req.sampling_params.max_new_tokens = 2048
            mark(rows, shift)
            release_kv_cache(req, cache, checkpoint=True)
            req.reset_for_retract()
            return req, rows, tokens

        print(mode, "back up B", flush=True)
        b, _, btokens = retire(10000, 3 * segment, 30)
        cc.start_writing(force=True)
        cache.writing_check(write_back=True)
        cache.evict(EvictParams(num_tokens=len(btokens)))
        assert match_prefix(cache, btokens).host_hit_length == len(btokens)
        print(mode, "release A", flush=True)
        a, arows, atokens = retire(20000, 4 * segment, 60)
        shared = cache.lock(match_prefix(cache, atokens[:segment]).last_device_node)
        busy = allocator.alloc(allocator.available_size() - self.cfg.page_size)
        initial_free = allocator.available_size()
        assert initial_free < len(btokens)
        policy.allowed = {b.rid}
        policy.states = {a.rid: BufferState(tokens=200), b.rid: BufferState(tokens=0)}
        cc.tokenflow_states = policy.states
        cc.tokenflow_retiring = {a.rid}
        writes = []
        loads = []
        reused = []
        first_gpu = cc.l2_transfer_engine.device_to_host_stream
        second_gpu = cc.l2_transfer_engine.host_to_device_stream
        print(mode, "start segmented transfers", flush=True)
        target = segment if cancel else len(btokens)
        with transfer_range(mode):
            for _ in range(24):
                previous = len(cc.ack_load_queue)
                policy.advance_load([b] if not cancel or not loads else [], [], None)
                if len(cc.ack_load_queue) > previous:
                    loads.append(cc.ack_load_queue[-1])
                if cc.write_queue:
                    old = len(cc.ack_write_queue)
                    cc.tokenflow_write_budget = segment
                    cc.start_writing()
                    if len(cc.ack_write_queue) > old:
                        writes.append(cc.ack_write_queue[-1])
                # Split a still-pinned range, as a second request matching the
                # same prefix would. Neither its ACK nor its source can be lost.
                if len(writes) == 1:
                    match_prefix(cache, atokens[: -self.cfg.page_size])
                first_gpu.synchronize()
                second_gpu.synchronize()
                cache.writing_check(finish_count=len(cc.ack_write_queue))
                cache.loading_check(finish_count=len(cc.ack_load_queue))
                m = match_prefix(cache, btokens)
                if m.device_prefix_len:
                    rows = cache.path_device_indices(m.last_device_node)
                    reused.append(len(set(rows.tolist()) & set(arows.tolist())))
                if not cc.write_queue and m.device_prefix_len == target:
                    break
        m = match_prefix(cache, btokens)
        assert len(loads) == target // segment and m.device_prefix_len == target
        verify(cache.path_device_indices(m.last_device_node), 30)
        shared_m = match_prefix(cache, atokens[:segment])
        assert shared_m.device_prefix_len == segment
        verify(cache.path_device_indices(shared_m.last_device_node), 60)
        assert reused[-1] >= target - initial_free
        lead_ms = loads[0].start_event.elapsed_time(writes[-1].finish_event)
        assert (lead_ms > 0) == (mode == "none"), lead_ms
        origin = writes[0].start_event
        span_overlap_ms = sum(
            max(
                0,
                min(
                    origin.elapsed_time(w.finish_event),
                    origin.elapsed_time(load.finish_event),
                )
                - max(
                    origin.elapsed_time(w.start_event),
                    origin.elapsed_time(load.start_event),
                ),
            )
            for w in writes
            for load in loads
        )
        cache.unlock(shared)
        allocator.free(busy)
        cache.evict(EvictParams(num_tokens=self.cfg.kv_size))
        cache.sanity_check()
        assert allocator.available_size() == self.cfg.kv_size
        return dict(
            mode=mode,
            initial_free_tokens=initial_free,
            restored_tokens=target,
            reused_victim_rows=reused[-1],
            reuse_after_steps=reused,
            load_before_last_write_ms=lead_ms,
            copy_event_overlap_ms=span_overlap_ms,
            write_chunks=len(writes),
            load_chunks=len(loads),
            written_kv_bytes=len(atokens)
            * self.cfg.num_layers
            * self.cfg.head_num
            * self.cfg.head_dim
            * 2
            * self.cfg.dtype.itemsize,
            all_layers_bitwise_equal=True,
            shared_prefix_verified=True,
            cancelled_after_first_segment=cancel,
            free_tokens_after=allocator.available_size(),
            counters=dict(policy.counters),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cancel",
        action="store_true",
        help="Remove the waiting request after its first H2D submission",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for mode in ("none", "no-load-evict-overlap"):
        probe = Probe()
        try:
            result = probe.run_probe(mode, cancel=args.cancel)
        finally:
            probe.doCleanups()
        (args.output / f"{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
