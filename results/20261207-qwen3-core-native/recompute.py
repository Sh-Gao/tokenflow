"""Recompute pooled metrics from the per-request numeric table. Python 3.10+."""
from pathlib import Path
from csv import DictReader
from statistics import mean, median, quantiles
import math

def read(name):
    with Path(__file__).with_name(name).open() as stream:
        return list(DictReader(stream))

for expected in read("overall.csv"):
    method = expected["method"]
    rows = [r for r in read("per-request.csv") if r["method"] == method]
    runs = [r for r in read("measurements.csv") if r["method"] == method]
    elapsed = sum(float(r["duration_s"]) for r in runs)
    ttft = [float(r["ttft_s"]) for r in rows]
    stalls = [float(r["stall_s"]) for r in rows]
    gaps = [float(r["longest_s"]) for r in rows]
    values = dict(
        observations=len(rows),
        raw_tps=sum(int(r["output"]) for r in rows) / elapsed,
        effective_tps=sum(float(r["weighted"]) for r in rows) / elapsed,
        ttft_s=mean(ttft),
        stall_s=mean(stalls),
        wait_s=mean(ttft) + mean(stalls),
        median_stall_s=median(stalls),
        p95_stall_s=quantiles(stalls, n=100, method="inclusive")[94],
        over_1s=sum(x > 1 for x in stalls),
        single_over_10s=sum(x > 10 for x in gaps),
        max_single_s=max(gaps),
        retractions=sum(int(r["retractions"]) for r in rows),
    )
    for key, value in values.items():
        if not math.isclose(value, float(expected[key]), abs_tol=1e-9):
            raise ValueError((method, key, value, expected[key]))
    print(method, values)
