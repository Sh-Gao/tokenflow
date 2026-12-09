"""CPU cost of one resume_cost call on synthetic queue states."""

import csv
import os
import runpy
import statistics
from pathlib import Path
from timeit import Timer
from types import SimpleNamespace

here = Path(__file__).resolve().parent
src = here.parents[1]
test = runpy.run_path(str(src / "test/registered/unit/managers/test_tokenflow.py"))
p = test["policy"](memory=16384)
req = test["request"](prompt=1024, output=513)
req.prefix_len = 512
cc = p.tree_cache.cache_controller
cc.mem_pool_host.size_per_token = 144 * 1024
for _ in range(32):
    p.prefill_samples.append((1000, 0.15))
    for direction in ("load", "write"):
        p.transfer_samples[direction].append((400, 0.01))


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


samples = []
results = []
timer = Timer("cost(req)", globals=dict(cost=p.resume_cost, req=req))
for queued in (0, 4, 8, 12):
    cc.write_queue = [
        SimpleNamespace(device_indices=range(256)) for _ in range(queued // 2)
    ]
    cc.load_queue = [
        SimpleNamespace(device_indices=range(256)) for _ in range(queued // 2)
    ]
    for host in (128, 512, 1024):
        req.host_hit_length = host
        method, seconds = p.resume_cost(req)
        queue_ms = queued * 256 / 40
        predicted_load = queue_ms + host / 40 + (1024 - host) * 0.15
        assert method == ("load" if predicted_load <= 153.6 else "recompute")
        assert abs(seconds * 1000 - min(153.6, predicted_load)) < 1e-6
        timer.timeit(200)
        times = [s * 1e6 / 2000 for s in timer.repeat(15, 2000)]
        results.append(
            dict(
                queued=queued,
                queue_ms=queue_ms,
                host=host,
                load_ms=predicted_load,
                recompute_ms=153.6,
                choice=method,
                median_us=statistics.median(times),
            )
        )
        samples.extend(
            dict(queued=queued, host=host, rep=k, us_per_call=v)
            for k, v in enumerate(times)
        )
write(Path("replay-samples.csv"), samples)
write(Path("replay-decision.csv"), results)
print(results)
