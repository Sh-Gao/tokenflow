"""Controlled Overlap ON + Decode CUDA Graph ON + 20GB HiCache paired benchmark on idle GPUs 5 & 6."""
import csv
import json
import os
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


def run_one_overlap(out_root: Path, gpu_id: int, port: int, server_cpus: str, client_cpus: str, case: str, arm_name: str):
    arm = b.ARMS[arm_name]
    job = out_root / f"gpu{gpu_id}-{case}-{arm_name}-overlap"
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
        # Overlap Scheduler ENABLED (no --disable-overlap-schedule)!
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
            "--tokenflow-output-speed", "20",
        ]

    server = client = None
    try:
        with (job / "server.log").open("w") as log:
            server = subprocess.Popen(cmd, env=env, cwd=job, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 300
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"{arm_name} overlap server exited early ({server.returncode})")
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"{arm_name} overlap server startup timeout")
            time.sleep(1)
        info = requests.get(url + "/get_server_info", timeout=10).json()
        assert info["max_total_num_tokens"] == 16384, info["max_total_num_tokens"]
        assert not info["disable_cuda_graph"], "CUDA Graph must be ON"
        assert not info["disable_overlap_schedule"], "Overlap Scheduler must be ON"
        assert info["enable_hierarchical_cache"], "HiCache must be ON"
        print(f"[READY] gpu={gpu_id} case={case} arm={arm_name}+overlap kv=16384 cg=ON overlap=ON", flush=True)

        client_cmd = [
            "taskset", "-c", client_cpus,
            str(b.PYTHON), str(b.CLIENT),
            "--url", url,
            "--method", arm["client_method"],
            "--requests", str(b.INPUTS / f"{case}.jsonl"),
            "--output-dir", str(job / "out"),
            "--start-at", str(time.time() + 10),
            "--timeout-seconds", "1800",
        ]
        with (job / "client.log").open("w") as log:
            client = subprocess.Popen(client_cmd, cwd=job, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if client.wait(timeout=1850) != 0:
            raise RuntimeError(f"{arm_name} overlap client failed")

        summary = json.loads((job / "out/summary.json").read_text())
        records = [json.loads(line) for line in (job / "out/requests.jsonl").read_text().splitlines()]
        assert summary["failed"] == 0 and len(records) == summary["requested"]
        vals = [b.request_metrics(r) for r in records]
        toks = np.array([v[0] for v in vals])
        w = np.array([v[1] for v in vals])
        ttft = np.array([v[2] for v in vals])
        stall = np.array([v[3] for v in vals])
        longest = np.array([v[4] for v in vals])
        dur = max(r["end_s"] for r in records)
        row = {
            "gpu": gpu_id,
            "case": case,
            "arm": f"{arm_name}+overlap",
            "requests": len(records),
            "duration_s": round(float(dur), 2),
            "raw_tps": round(float(toks.sum() / dur), 2),
            "effective_tps": round(float(w.sum() / dur), 2),
            "mean_ttft_s": round(float(ttft.mean()), 2),
            "p99_ttft_s": round(float(np.percentile(ttft, 99)), 2),
            "mean_stall_s": round(float(stall.mean()), 3),
            "p95_stall_s": round(float(np.percentile(stall, 95)), 2),
            "max_single_stall_s": round(float(longest.max()), 2),
            "stall_gt_1s": int((stall > 1.0).sum()),
            "single_gt_10s": int((longest > 10.0).sum()),
            "ttft_plus_stall_s": round(float(ttft.mean() + stall.mean()), 2),
            "retractions": int(summary["total_retractions"]),
        }
        (job / "parsed.json").write_text(json.dumps(row, indent=2) + "\n")
        print(f"[DONE] {json.dumps(row)}", flush=True)
        return row
    finally:
        b.stop_proc(client)
        b.stop_proc(server)
        time.sleep(3)


def run_lane(out_root, gpu_id, port, server_cpus, client_cpus, case, arms):
    return [run_one_overlap(out_root, gpu_id, port, server_cpus, client_cpus, case, a) for a in arms]


def main():
    out_root = Path("/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0/results_p1_overlap")
    if out_root.exists():
        out_root = Path(f"/home/iwin204/shanggao/Project/TokenFlow/benchmark_p0/results_p1_overlap_{int(time.time())}")
    out_root.mkdir(parents=True)
    arms = ["native-hicache", "core-after-p0"]
    lanes = [
        (5, 26550, "12-14,36-38", "15,39", "burst60"),
        (6, 26560, "16-18,40-42", "19,43", "poisson4"),
    ]
    all_rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_lane, out_root, *lane, arms) for lane in lanes]
        for fut in futs:
            all_rows.extend(fut.result())
    with (out_root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (out_root / "summary.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\n=== ALL OVERLAP BENCHMARKS DONE: {out_root / 'summary.csv'} ===", flush=True)
    for r in all_rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()
