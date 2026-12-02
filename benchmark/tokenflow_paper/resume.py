"""Resume a frozen, interrupted local suite; adopt only its own server and client PIDs."""

import argparse
import csv
import fcntl
import json
import os
import runpy
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import requests

from run import HARNESS, LAB, check_consistency, variant_options, write


def alive_in_job(pid, job):
    try:
        p = psutil.Process(pid)
        return (
            p.is_running()
            and p.status() != psutil.STATUS_ZOMBIE
            and Path(p.cwd()) == job
        )
    except psutil.NoSuchProcess:
        return False


def previous_client(directory, job):
    cmdpath = directory / "client-command.json"
    if not cmdpath.exists():
        return None
    command = json.loads(cmdpath.read_text())
    script = command[4]
    output = command[command.index("--output-dir") + 1]
    for p in psutil.process_iter(["pid", "cmdline"]):
        args = p.info["cmdline"] or []
        if script in args and output in args and alive_in_job(p.pid, job):
            return p
    return None


def finish_existing(suite, job, meta, resource, cfg, snapshot):
    pid = json.loads((job / "pid.json").read_text())["server"]
    assert alive_in_job(pid, job) and os.getpgid(pid) == pid
    server = psutil.Process(pid)
    args = server.cmdline()
    assert "sglang.launch_server" in args and args[args.index("--port") + 1] == str(
        resource["port"]
    )
    # A live original controller still owns this server. It must be allowed to finish.
    parent = server.parent()
    if (
        parent is not None
        and parent.pid != 1
        and any("tokenflow_paper/run.py" in arg for arg in parent.cmdline())
    ):
        raise RuntimeError(f"Active controller {parent.pid} still owns {job.name}")
    method = "sglang" if meta["variant"] == "baseline" else "tokenflow"
    url = f"http://127.0.0.1:{resource['port']}"
    template = json.loads((job / meta["cases"][0] / "client-command.json").read_text())
    recovery = []
    log_path = job / "server.log"
    offset = 0
    for idx, case in enumerate(meta["cases"]):
        d = job / case
        summary_file = d / method / "summary.json"
        if (d / "scheduler.log").exists() and summary_file.exists():
            raw = (d / "scheduler.log").read_bytes()
            pos = log_path.read_bytes().find(raw, offset)
            if pos >= 0:
                offset = pos + len(raw)
            continue
        was_complete = summary_file.exists()
        client = previous_client(d, job) if d.exists() and not was_complete else None
        if not was_complete and client is None:
            if d.exists():
                d.rename(job / f"{case}.interrupted-{time.time_ns()}")
            d.mkdir()
            offset = log_path.stat().st_size
            (d / "start-offset").write_text(str(offset))
            command = [arg for arg in template if arg != "--verify-tokens"]
            if case in ("smoke", "consistency"):
                command.append("--verify-tokens")
            command[command.index("--requests") + 1] = str(
                suite / "inputs" / f"{case}.jsonl"
            )
            command[command.index("--output-dir") + 1] = str(d / method)
            command[command.index("--start-at") + 1] = str(time.time() + 15)
            write(d / "client-command.json", command)
            with (d / "client.log").open("wb") as log:
                client = subprocess.Popen(
                    command,
                    cwd=job,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        if client is not None:
            client.wait(timeout=1950)
        assert summary_file.is_file(), d
        summary = json.loads(summary_file.read_text())
        assert summary["completed"] == summary["requested"] and summary["failed"] == 0
        manifest = json.loads((d / method / "config.json").read_text())
        assert manifest["requests_sha256"] == cfg["inputs"][case]
        assert (
            json.loads((d / method / "server-info.json").read_text())[
                "max_total_num_tokens"
            ]
            == cfg["kv"]
        )
        if (d / "start-offset").is_file():
            offset = int((d / "start-offset").read_text())
        next_dir = (
            job / meta["cases"][idx + 1] if idx + 1 < len(meta["cases"]) else None
        )
        end = log_path.stat().st_size
        if next_dir and (next_dir / "start-offset").exists():
            end = int((next_dir / "start-offset").read_text())
        with log_path.open("rb") as f:
            f.seek(offset)
            (d / "scheduler.log").write_bytes(f.read(end - offset))
        offset = end
        if not (next_dir and next_dir.exists()):
            response = requests.get(url + "/metrics", timeout=10)
            response.raise_for_status()
            (d / "metrics.txt").write_text(response.text)
            (d / "gpu-after-case.csv").write_text(snapshot())
        recovery.append(
            dict(
                case=case,
                already_measured=was_complete,
                client_pid=client.pid if client else None,
            )
        )
        write(job / "recovery.json", recovery)
        print("COLLECTED", job.name, case, summary["completed"], flush=True)
    if alive_in_job(pid, job):
        os.killpg(pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except psutil.TimeoutExpired:
            if alive_in_job(pid, job):
                os.killpg(pid, signal.SIGKILL)
    meta.update(status="complete", end_time=time.time())
    write(job / "status.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    cfg = json.loads((suite / "config.json").read_text())
    methods = cfg["methods"]
    gpus = cfg["gpus"]
    if (suite / "status.json").exists() and json.loads(
        (suite / "status.json").read_text()
    ).get("status") == "complete":
        return
    lock = (suite / "resume.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(suite / "resume-pid.json", dict(pid=os.getpid(), started_at=time.time()))
    harness = runpy.run_path(str(HARNESS))
    protocol = json.loads((LAB / "configs/paper-ablation.json").read_text())
    protocol.update(
        model=cfg["model"],
        model_revision=cfg.get("model_revision", protocol["model_revision"]),
        mem_fraction=cfg.get("mem_fraction", protocol["mem_fraction"]),
    )
    resources = {r["gpu"]: dict(r) for r in protocol["resources"]}
    # The first round's frozen commands supply exact CPU bindings and ports,
    # including any extra experiment lanes.
    for job in suite.glob("r*-gpu*"):
        meta = json.loads((job / "status.json").read_text())
        gpu = meta["gpu"]
        cmd = json.loads((job / "server-command.json").read_text())["command"]
        client = json.loads(next(job.glob("*/client-command.json")).read_text())
        resources[gpu] = dict(
            gpu=gpu,
            port=int(cmd[cmd.index("--port") + 1]),
            server_cpus=cmd[cmd.index("-c") + 1],
            client_cpus=client[client.index("-c") + 1],
        )

    def run_one(rep, pos):
        variant = methods[pos]
        gpu = gpus[(pos + rep) % len(gpus)]
        r = resources[gpu]
        phase = f"r{rep}"
        job = suite / f"{phase}-gpu{gpu}-{pos:02d}-{variant}"
        if job.exists():
            meta = json.loads((job / "status.json").read_text())
            if meta["status"] == "complete":
                return meta
            return finish_existing(suite, job, meta, r, cfg, harness["gpu_snapshot"])
        return harness["run_variant"](
            suite,
            protocol,
            r,
            phase,
            pos,
            variant,
            cfg["cases"],
            cfg["kv"],
            **variant_options(cfg["stage"], variant, suite / "runtime"),
        )

    jobs = []
    with ThreadPoolExecutor(len(gpus)) as pool:
        for rep in range(cfg["repeats"]):
            for first in range(0, len(methods), len(gpus)):
                group = [
                    pool.submit(run_one, rep, pos)
                    for pos in range(first, min(first + len(gpus), len(methods)))
                ]
                jobs.extend(f.result() for f in group)
                write(suite / "jobs.json", jobs)
                if any(j["status"] != "complete" for j in jobs):
                    raise RuntimeError("A measurement failed; see job status")
    assert len(jobs) == len(methods) * cfg["repeats"]
    if cfg["stage"] == "correctness" and not check_consistency(suite, jobs):
        raise RuntimeError("Forced retraction or output ID check failed")
    write(suite / "status.json", dict(status="complete", jobs=len(jobs), resumed=True))
    with (LAB / "runs/index.csv").open("a", newline="") as f:
        csv.writer(f).writerow(
            [
                suite.name,
                "complete",
                protocol["model"],
                protocol["model_revision"],
                "paper-complete",
                ",".join(cfg["cases"]),
                1,
                ",".join(map(str, gpus)),
                cfg["revision"],
                str(suite),
                cfg["stage"] + " resumed",
            ]
        )
    print("COMPLETE", suite, flush=True)


if __name__ == "__main__":
    main()
