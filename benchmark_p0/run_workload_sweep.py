"""Paired benchmark comparing full-production Native SGLang vs TokenFlow Streaming-SLA
across 5 diverse workload parameter regimes on dedicated idle A5000 GPUs.

Both arms use identical production flags:
- Overlap Scheduler ON
- Decode CUDA Graph ON (--cuda-graph-max-bs-decode 32)
- 20 GB HiCache write_through + kernel backend
- max-total-tokens 16384, page-size 16, chunked-prefill-size 2048
"""
import csv
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, "/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0")
import run_p0_bench as b

WORKLOAD_DIR = Path("/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0/workloads_sweep")


def load_real_token_pools():
    """Load real tokenized Qwen3-8B prompts from existing burst80.jsonl so every
    generated prompt uses authentic Qwen3 token IDs with unique prefixes."""
    src = b.INPUTS / "burst80.jsonl"
    rows = [json.loads(line) for line in src.read_text().splitlines()]
    # Strip the 3-token Qwen3 chat header [151644, 872, 198] so we can re-attach cleanly
    header = rows[0]["input_ids"][:3]
    bodies = [r["input_ids"][3:] for r in rows]
    return header, bodies


def make_prompt(header, bodies, target_len: int, idx: int, rng: random.Random):
    """Build a unique valid Qwen3 prompt of exact length target_len."""
    # Start from a distinct body segment & inject a unique prefix token pair so no accidental prefix sharing
    base = bodies[idx % len(bodies)]
    # Pick unique 2-token salt from different body positions
    salt_body = bodies[(idx * 7 + 13) % len(bodies)]
    salt_pos = (idx * 17) % max(1, len(salt_body) - 8)
    toks = list(header) + list(salt_body[salt_pos : salt_pos + 6]) + list(base)
    k = 1
    while len(toks) < target_len:
        extra = bodies[(idx + k * 11) % len(bodies)]
        toks.extend(extra)
        k += 1
    return toks[:target_len]


def generate_workloads():
    WORKLOAD_DIR.mkdir(parents=True, exist_ok=True)
    header, bodies = load_real_token_pools()

    specs = {}

    # 1. long_ctx_burst60: Long prompts (1200-2400, mean ~1800), outputs (1000-2000, mean ~1500), n=60, burst t=0, speed=20
    rng = random.Random(202612101)
    reqs = []
    for i in range(60):
        in_len = rng.randint(1200, 2400)
        out_len = rng.randint(1000, 2000)
        reqs.append({
            "id": f"longctx-{i:03d}",
            "input_ids": make_prompt(header, bodies, in_len, i, rng),
            "output_tokens": out_len,
            "output_speed": 20,
            "arrival_s": 0.0,
        })
    specs["long_ctx_burst60"] = {"reqs": reqs, "default_speed": 20}

    # 2. slow_reader_burst80: Human slow reading speed=10 tok/s, high concurrency n=80, Poisson 4 req/s, prompt 300-800, out 800-1600
    rng = random.Random(202612102)
    reqs = []
    t = 0.0
    for i in range(80):
        if i > 0:
            t += rng.expovariate(4.0)
        in_len = rng.randint(300, 800)
        out_len = rng.randint(800, 1600)
        reqs.append({
            "id": f"slow10-{i:03d}",
            "input_ids": make_prompt(header, bodies, in_len, i, rng),
            "output_tokens": out_len,
            "output_speed": 10,
            "arrival_s": round(t, 4),
        })
    specs["slow_reader_burst80"] = {"reqs": reqs, "default_speed": 10}

    # 3. mixed_hetero60: Heterogeneous speeds (10/20/35 tok/s) + bimodal outputs (50% short 250-600, 50% long 1800-3000), Poisson 1.5 req/s
    rng = random.Random(202612103)
    # Stratified assignment of (speed, is_long) across 60 requests, then shuffled
    strata = []
    for spd in (10, 20, 35):
        for is_long in (False, True):
            strata.extend([(spd, is_long)] * 10)
    rng.shuffle(strata)
    reqs = []
    t = 0.0
    for i, (spd, is_long) in enumerate(strata):
        if i > 0:
            t += rng.expovariate(1.5)
        in_len = rng.randint(250, 1200)
        out_len = rng.randint(1800, 3000) if is_long else rng.randint(250, 600)
        reqs.append({
            "id": f"mixed-s{spd}-{'L' if is_long else 'S'}-{i:03d}",
            "input_ids": make_prompt(header, bodies, in_len, i, rng),
            "output_tokens": out_len,
            "output_speed": spd,
            "arrival_s": round(t, 4),
        })
    specs["mixed_hetero60"] = {"reqs": reqs, "default_speed": 20}

    # 4. sustained_poisson_035: Realistic sustained online arrival (0.35 req/s, ~170s span), prompt 600-1400, out 800-1800, speed=20
    rng = random.Random(202612104)
    reqs = []
    t = 0.0
    for i in range(60):
        if i > 0:
            t += rng.expovariate(0.35)
        in_len = rng.randint(600, 1400)
        out_len = rng.randint(800, 1800)
        reqs.append({
            "id": f"sustained-{i:03d}",
            "input_ids": make_prompt(header, bodies, in_len, i, rng),
            "output_tokens": out_len,
            "output_speed": 20,
            "arrival_s": round(t, 4),
        })
    specs["sustained_poisson_035"] = {"reqs": reqs, "default_speed": 20}

    # 5. short_burst100: High-concurrency short outputs (300-700, mean ~500), prompt 400-800, n=100, burst t=0, speed=20
    rng = random.Random(202612105)
    reqs = []
    for i in range(100):
        in_len = rng.randint(400, 800)
        out_len = rng.randint(300, 700)
        reqs.append({
            "id": f"short100-{i:03d}",
            "input_ids": make_prompt(header, bodies, in_len, i, rng),
            "output_tokens": out_len,
            "output_speed": 20,
            "arrival_s": 0.0,
        })
    specs["short_burst100"] = {"reqs": reqs, "default_speed": 20}

    meta = {}
    for name, cfg in specs.items():
        path = WORKLOAD_DIR / f"{name}.jsonl"
        with path.open("w") as f:
            for r in cfg["reqs"]:
                f.write(json.dumps(r) + "\n")
        in_lens = [len(r["input_ids"]) for r in cfg["reqs"]]
        out_lens = [r["output_tokens"] for r in cfg["reqs"]]
        arrs = [r["arrival_s"] for r in cfg["reqs"]]
        spds = sorted(set(r["output_speed"] for r in cfg["reqs"]))
        meta[name] = {
            "path": str(path),
            "default_speed": cfg["default_speed"],
            "n": len(cfg["reqs"]),
            "mean_in": round(float(np.mean(in_lens)), 1),
            "mean_out": round(float(np.mean(out_lens)), 1),
            "total_out": int(sum(out_lens)),
            "arrival_span_s": round(float(max(arrs)), 1),
            "speeds": spds,
        }
        print(f"[WORKLOAD] {name}: {meta[name]}", flush=True)
    (WORKLOAD_DIR / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def run_one_case(
    out_root: Path,
    gpu_id: int,
    port: int,
    server_cpus: str,
    client_cpus: str,
    case: str,
    workload_path: Path,
    default_speed: int,
    arm_name: str,
):
    arm = b.ARMS[arm_name]
    job = out_root / f"gpu{gpu_id}-{case}-{arm_name}"
    job.mkdir(parents=True, exist_ok=True)
    b.check_gpu_idle(gpu_id)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))

    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "PYTHONPATH": str(arm["source"] / "python"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [
        "taskset", "-c", server_cpus,
        str(b.PYTHON), "-m", "sglang.launch_server",
        "--model-path", str(b.MODEL),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--tp", "1",
        "--attention-backend", "triton",
        # Overlap Scheduler ON, Decode CUDA Graph ON, 20 GB HiCache ON
        "--cuda-graph-max-bs-decode", "32",
        "--cuda-graph-backend-prefill", "disabled",
        "--mem-fraction-static", "0.76",
        "--max-total-tokens", "16384",
        "--max-running-requests", "128",
        "--chunked-prefill-size", "2048",
        "--context-length", "8192",
        "--page-size", "16",
        "--random-seed", "1",
        "--enable-priority-scheduling",
        "--default-priority-value", "0",
        "--enable-hierarchical-cache",
        "--hicache-size", "20",
        "--hicache-write-policy", "write_through",
        "--hicache-io-backend", "kernel",
        "--log-level", "info",
    ]
    if arm["enable_tokenflow"]:
        cmd += [
            "--enable-tokenflow",
            "--tokenflow-interval", "1",
            "--tokenflow-output-speed", str(default_speed),
        ]

    server = client = None
    try:
        with (job / "server.log").open("w") as log:
            server = subprocess.Popen(
                cmd, env=env, cwd=job, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 360
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"{case}/{arm_name} server exited early ({server.returncode})")
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"{case}/{arm_name} server startup timeout")
            time.sleep(1)
        info = requests.get(url + "/get_server_info", timeout=10).json()
        assert info["max_total_num_tokens"] == 16384, info["max_total_num_tokens"]
        assert not info["disable_cuda_graph"], "CUDA Graph must be ON"
        assert not info["disable_overlap_schedule"], "Overlap Scheduler must be ON"
        assert info["enable_hierarchical_cache"], "HiCache must be ON"
        print(f"[READY] gpu={gpu_id} case={case} arm={arm_name} kv=16384 cg=ON overlap=ON", flush=True)

        client_cmd = [
            "taskset", "-c", client_cpus,
            str(b.PYTHON), str(b.CLIENT),
            "--url", url,
            "--method", arm["client_method"],
            "--requests", str(workload_path),
            "--output-dir", str(job / "out"),
            "--start-at", str(time.time() + 12),
            "--timeout-seconds", "2400",
        ]
        with (job / "client.log").open("w") as log:
            client = subprocess.Popen(
                client_cmd, cwd=job, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        if client.wait(timeout=2450) != 0:
            raise RuntimeError(f"{case}/{arm_name} client failed")

        summary = json.loads((job / "out/summary.json").read_text())
        records = [json.loads(line) for line in (job / "out/requests.jsonl").read_text().splitlines()]
        assert summary["failed"] == 0 and len(records) == summary["requested"], summary
        vals = [b.request_metrics(r) for r in records]
        toks = np.array([v[0] for v in vals])
        w = np.array([v[1] for v in vals])
        ttft = np.array([v[2] for v in vals])
        stall = np.array([v[3] for v in vals])
        longest = np.array([v[4] for v in vals])
        e2e = np.array([r["end_s"] - r["send_s"] for r in records])
        dur = max(r["end_s"] for r in records)
        row = {
            "gpu": gpu_id,
            "case": case,
            "arm": "native-sglang" if arm_name == "native-hicache" else "tokenflow-sla",
            "requests": len(records),
            "total_out_tokens": int(toks.sum()),
            "duration_s": round(float(dur), 2),
            "raw_tps": round(float(toks.sum() / dur), 2),
            "effective_tps": round(float(w.sum() / dur), 2),
            "mean_ttft_s": round(float(ttft.mean()), 2),
            "p50_ttft_s": round(float(np.percentile(ttft, 50)), 2),
            "p95_ttft_s": round(float(np.percentile(ttft, 95)), 2),
            "p99_ttft_s": round(float(np.percentile(ttft, 99)), 2),
            "mean_e2e_s": round(float(e2e.mean()), 2),
            "mean_stall_s": round(float(stall.mean()), 3),
            "p95_stall_s": round(float(np.percentile(stall, 95)), 2),
            "max_single_stall_s": round(float(longest.max()), 2),
            "stall_gt_1s": int((stall > 1.0).sum()),
            "single_gt_10s": int((longest > 10.0).sum()),
            "smooth_lt_1s_pct": round(float((stall <= 1.0).mean() * 100.0), 1),
            "ttft_plus_stall_s": round(float(ttft.mean() + stall.mean()), 2),
            "retractions": int(summary["total_retractions"]),
        }
        (job / "parsed.json").write_text(json.dumps(row, indent=2) + "\n")
        print(f"[DONE] {json.dumps(row)}", flush=True)
        return row
    finally:
        b.stop_proc(client)
        b.stop_proc(server)
        time.sleep(4)


def run_lane(out_root, gpu_id, port, server_cpus, client_cpus, case, workload_path, default_speed, arms):
    rows = []
    for arm_name in arms:
        rows.append(
            run_one_case(
                out_root, gpu_id, port, server_cpus, client_cpus, case, workload_path, default_speed, arm_name
            )
        )
    return rows


def main():
    meta = generate_workloads()
    out_root = Path("/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0/results_workload_sweep")
    if out_root.exists():
        out_root = Path(f"/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0/results_workload_sweep_{int(time.time())}")
    out_root.mkdir(parents=True)
    arms = ["native-hicache", "core-after-p0"]
    lanes = [
        # NUMA 0 (CPUs 0-11, 24-35)
        (0, 26600, "0-2,24-26", "3,27", "short_burst100"),
        (2, 26620, "4-6,28-30", "7,31", "long_ctx_burst60"),
        (3, 26630, "8-10,32-34", "11,35", "mixed_hetero60"),
        # NUMA 1 (CPUs 12-23, 36-47)
        (5, 26650, "12-14,36-38", "15,39", "slow_reader_burst80"),
        (6, 26660, "16-18,40-42", "19,43", "sustained_poisson_035"),
    ]
    all_rows = []
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        futs = [
            pool.submit(
                run_lane,
                out_root,
                gpu_id,
                port,
                scpu,
                ccpu,
                case,
                Path(meta[case]["path"]),
                meta[case]["default_speed"],
                arms,
            )
            for (gpu_id, port, scpu, ccpu, case) in lanes
        ]
        for fut in futs:
            all_rows.extend(fut.result())

    with (out_root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (out_root / "summary.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\n=== WORKLOAD SWEEP DONE: {out_root / 'summary.csv'} ===", flush=True)
    for r in all_rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()
