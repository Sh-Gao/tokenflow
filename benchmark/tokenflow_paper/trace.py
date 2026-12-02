"""Record both Figure 10 directions using GPU memcpy and kernel start/end timestamps."""

import argparse
import ctypes
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path


def transfer_overlap(path, time_range, expected_write_bytes):
    activities = []
    for line in path.read_text().splitlines():
        start, end, stream, name = line.split("\t", 3)
        start, end = int(start), int(end)
        if time_range[0] <= start <= end <= time_range[1]:
            activities.append((start, end, int(stream), name))
    staging = [r for r in activities if "hicache_relayout_kernel" in r[3]]
    loads = [r for r in activities if "hicache_transfer_per_layer" in r[3]]
    write_streams = {r[2] for r in staging}
    load_streams = {r[2] for r in loads}
    assert len(write_streams) == len(load_streams) == 1 and write_streams.isdisjoint(
        load_streams
    )
    # This page-first backend packs pages into GPU scratch. Only the following
    # D2H memcpy transfers KV to the host. Ignore metadata on other streams.
    copies = [
        r
        for r in activities
        if r[2] in write_streams and r[3].startswith("memcpy.D2H.")
    ]
    write_bytes = sum(int(r[3].rsplit(".", 1)[1]) for r in copies)
    assert write_bytes == expected_write_bytes, (write_bytes, expected_write_bytes)

    def intersection(left, right):
        return (
            sum(max(0, min(a[1], b[1]) - max(a[0], b[0])) for a in left for b in right)
            / 1e6
        )

    return dict(
        write_relayout_kernels=len(staging),
        load_kernels=len(loads),
        write_copies=len(copies),
        write_bytes=write_bytes,
        d2h_dma_ms=sum(r[1] - r[0] for r in copies) / 1e6,
        h2d_kernel_ms=sum(r[1] - r[0] for r in loads) / 1e6,
        relayout_kernel_overlap_ms=intersection(staging, loads),
        device_transfer_overlap_ms=intersection(copies, loads),
        streams={"write": sorted(write_streams), "load": sorted(load_streams)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["none", "no-load-evict-overlap"])
    parser.add_argument(
        "--heads",
        type=int,
        default=1,
        help="KV heads in the probe. One keeps each 16-token K or V page below the CUDA 12.8 batched-copy threshold.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output / f"{args.mode}-kernels.tsv"
    if trace.exists():
        raise FileExistsError(trace)
    collector = ctypes.CDLL(str(args.library.resolve()), mode=ctypes.RTLD_GLOBAL)
    status = collector.register_kernel_trace(os.fsencode(trace))
    if status:
        raise RuntimeError(f"CUPTI register returned {status}")
    status = collector.start_kernel_trace()
    if status:
        raise RuntimeError(f"CUPTI start returned {status}")
    # CUPTI must be enabled before torch/SGLang create a CUDA context.
    import torch
    from segment_probe import Probe

    cupti = ctypes.CDLL("libcupti.so.12")
    times = []

    def timestamp():
        torch.cuda.synchronize()
        value = ctypes.c_uint64()
        if cupti.cuptiGetTimestamp(ctypes.byref(value)):
            raise RuntimeError("CUPTI timestamp unavailable")
        times.append(value.value)

    @contextmanager
    def capture(_mode):
        timestamp()
        yield
        timestamp()

    probe = Probe()
    probe.cfg = replace(probe.cfg, head_num=args.heads)
    try:
        result = probe.run_probe(args.mode, transfer_range=capture)
    finally:
        status = collector.stop_kernel_trace()
        probe.doCleanups()
    if status:
        raise RuntimeError(f"CUPTI flush returned {status}")
    result.update(
        kv_heads=args.heads,
        range_ns=times,
        **transfer_overlap(trace, times, result["written_kv_bytes"]),
    )
    (args.output / f"{args.mode}-cupti.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
