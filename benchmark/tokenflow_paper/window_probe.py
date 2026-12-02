"""Observe queue priority and GPU write/compute boundaries with alternating GEMMs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.managers.tokenflow import BufferState, TokenFlow
from sglang.srt.mem_cache.common import release_kv_cache
from segment_probe import Probe


def run(probe):
    cache, allocator, row_pool = probe._build_hicache_fixture()
    cache.write_through_threshold = 1
    config = SimpleNamespace(
        tokenflow_interval=1.0,
        tokenflow_output_speed=20.0,
        tokenflow_buffer_conservativeness=1.0,
        tokenflow_working_set_lambda=0.5,
        tokenflow_buffer_penalty=1.0,
        tokenflow_ablation="none",
        max_running_requests=4,
    )
    policy = TokenFlow(config, cache, probe.cfg.kv_size, probe.cfg.page_size)
    cc = cache.cache_controller
    matrix = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(matrix)
    torch.mm(matrix, matrix, out=out)
    torch.cuda.synchronize()
    # Calibrate the write path on real rows before comparing the two owners.
    warm, rows = probe._make_inflight_req(
        cache, allocator, row_pool, list(range(256)), allocated=True
    )
    probe._fill_full_kv(allocator, rows, 1)
    release_kv_cache(warm, cache, checkpoint=True)
    cc.start_writing(force=True)
    cc.ack_write_queue[-1].finish_event.synchronize()
    policy.observe_transfers()
    cache.writing_check(finish_count=1)
    records = []

    def step(kind):
        batch = SimpleNamespace(
            reqs=[None] * 2,
            extend_num_tokens=128,
            forward_mode=SimpleNamespace(is_decode=lambda: kind == "decode"),
        )
        policy.begin_compute(batch)
        for _ in range(8 if kind == "decode" else 40):
            torch.mm(matrix, matrix, out=out)
        policy.compute_end.record()
        start, end, _, _, ack = policy.windows[-1]
        end.synchronize()
        if ack:
            ack.finish_event.synchronize()
            records.append(
                dict(
                    kind=kind,
                    owners=list(ack.tokenflow_owners),
                    tokens=ack.num_tokens,
                    compute_ms=start.elapsed_time(end),
                    write_start_ms=start.elapsed_time(ack.start_event),
                    write_end_ms=start.elapsed_time(ack.finish_event),
                    write_duration_ms=ack.start_event.elapsed_time(ack.finish_event),
                )
            )
        policy.observe_transfers()
        cache.writing_check(finish_count=len(cc.ack_write_queue))

    for _ in range(3):
        step("decode")
        step("prefill")
    reqs = []
    for origin, level in [(10000, 8), (20000, 220)]:
        req, rows = probe._make_inflight_req(
            cache,
            allocator,
            row_pool,
            list(range(origin, origin + 768)),
            allocated=True,
        )
        probe._fill_full_kv(allocator, rows, level)
        policy.states[req.rid] = BufferState(tokens=level)
        cache.checkpoint(req, up_to=768)
        reqs.append(req)
    assert cc.write_queue[0].tokenflow_owner == reqs[0].rid
    for iteration in range(128):
        if not cc.write_queue:
            break
        step("decode" if iteration % 2 == 0 else "prefill")
    assert not cc.write_queue
    assert records[0]["owners"] == [reqs[1].rid], records[0]
    assert sum(r["tokens"] for r in records) == 1536
    for req in reqs:
        release_kv_cache(req, cache, checkpoint=False)
    cache.sanity_check()
    return dict(
        older_low_buffer_rid=reqs[0].rid,
        newer_high_buffer_rid=reqs[1].rid,
        windows=records,
        counters=dict(policy.counters),
        transfers=dict(cc.tokenflow_transfer_counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture = Probe()
    try:
        result = run(fixture)
    finally:
        fixture.doCleanups()
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
    print(
        json.dumps(
            {
                "first_submission": result["windows"][0],
                "counters": result["counters"],
                "transfers": result["transfers"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
