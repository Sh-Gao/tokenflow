"""Run the paper workloads against the two frozen lab baselines on local GPUs."""

import argparse
import csv
import hashlib
import json
import runpy
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SOURCE = Path(__file__).resolve().parents[2]
LAB = SOURCE.parent / "tokenflow"
FROZEN = LAB / "runs/20261114-214316_paper-ablation-formal"
HARNESS = LAB / "scripts/paper-ablation/run.py"
MAIN = ["burst60", "burst80", "poisson2", "poisson4"]
METHODS = ["full", "previous", "baseline"]
ABLATIONS = [
    "full",
    "no-load-evict-overlap",
    "no-pressure-gate",
    "no-urgent-resume",
    "no-write-reorder",
    "no-prefill-partition",
    "no-transfer-budget",
    "no-capacity",
]


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def snapshot(source):
    patch = subprocess.check_output(["git", "diff", "HEAD"], cwd=source)
    files = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=source, text=True
    ).splitlines()
    for name in files:
        p = subprocess.run(
            ["git", "diff", "--no-index", "/dev/null", name],
            cwd=source,
            capture_output=True,
        )
        if p.returncode != 1:
            raise RuntimeError(p.stderr.decode())
        patch += p.stdout
    return patch


def workloads(suite, cases, model="Meta-Llama-3-8B-Instruct"):
    for case in cases:
        base = {
            "consistency": "smoke",
            "light": "smoke",
            "mixed": "rotation",
            "overload": "rotation",
            "replay": "rotation",
        }.get(case, case)
        rows = [
            json.loads(line)
            for line in (FROZEN / "inputs" / f"{base}.jsonl").read_text().splitlines()
        ]
        if model == "Qwen3-8B":
            table = {
                "burst80": "burst-long",
                "poisson2": "poisson-2",
                "poisson4": "poisson-4",
            }.get(base, "burst-short")
            path = LAB / "data/processed/qwen3-8b/section7.3" / f"{table}-seed1.jsonl"
            native = [
                json.loads(line) for line in path.read_text().splitlines()[: len(rows)]
            ]
            for row, qwen in zip(rows, native, strict=True):
                assert all(
                    row[k] == qwen[k] for k in ("id", "source_id", "source_index")
                )
                assert len(row["input_ids"]) == len(qwen["input_ids"])
                row["input_ids"] = qwen["input_ids"]
        if case in ("burst60", "poisson2", "poisson4"):
            for row in rows:
                # SL mean 512/2048, same fixed CV and prompts.
                row["output_tokens"] *= 2
        if case == "mixed":
            for i, row in enumerate(rows):
                row["output_speed"] = (10, 20, 30)[i % 3]
                row["arrival_s"] = (i // 4) * 0.5
        if case == "replay":
            for i, row in enumerate(rows):
                row.update(
                    arrival_s=0 if i < 8 else 1.2 + 0.4 * (i - 8),
                    output_tokens=320,
                    output_speed=10,
                )
        if case == "consistency":
            # Native retraction preserves the last resident request.
            for row in rows:
                row["output_tokens"] = 128
        if case == "light":
            rows = rows[:2]
            for i, row in enumerate(rows):
                row.update(arrival_s=4 * i, output_tokens=96, output_speed=10)
        if case == "overload":
            for i, row in enumerate(rows):
                row.update(
                    output_tokens=192,
                    output_speed=300 if i < 8 else 10,
                    arrival_s=0 if i < 8 else 8,
                )
        path = suite / "inputs" / f"{case}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def variant_options(stage, method, source):
    sources = {
        "baseline": LAB / "source/sglang-latest-baseline",
        "previous": LAB / "source/sglang-paper-tokenflow",
    }
    env = (
        {"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "32"}
        if method == "forced"
        else {}
    )
    if stage == "recompute":
        env.update(
            SGLANG_RADIX_FORCE_MISS="1",
            SGLANG_TEST_RETRACT="1",
            SGLANG_TEST_RETRACT_INTERVAL="24",
        )
    return dict(
        source=sources.get(method, source),
        ablation="none" if method in ("full", "previous", "forced") else method,
        server_env=env,
    )


def check_consistency(suite, jobs):
    outputs = {}
    retractions = {}
    for j in jobs:
        path = next((suite / j["name"] / "consistency").glob("*/requests.jsonl"))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        outputs[j["variant"]] = {
            r["id"]: [v[1] for v in r["meta_info"]["output_token_logprobs"]]
            for r in records
        }
        retractions[j["variant"]] = sum(
            r["meta_info"]["num_retractions"] for r in records
        )
    matched = {method: ids == outputs["baseline"] for method, ids in outputs.items()}
    write(
        suite / "token-equality.json",
        dict(
            matches=matched,
            retractions=retractions,
            baseline_output_tokens=sum(map(len, outputs["baseline"].values())),
        ),
    )
    return all(matched.values()) and retractions["forced"] > 0


def main():
    stages = {
        "formal": (METHODS, MAIN, 3, 16384),
        "ablation": (ABLATIONS, ["rotation", "mixed", "light", "overload"], 3, 4096),
        "smoke": (METHODS, ["smoke", "rotation", "mixed"], 1, 4096),
        "correctness": (["baseline", "full", "forced"], ["consistency"], 1, 4096),
        "recompute": (["full", "no-prefill-partition"], ["replay"], 2, 8192),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument(
        "--model",
        choices=["Meta-Llama-3-8B-Instruct", "Qwen3-8B"],
        default="Meta-Llama-3-8B-Instruct",
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 4, 6])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--port-base", type=int, default=24710)
    parser.add_argument("--mem-fraction", type=float)
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    model_tag = "-qwen3-8b" if args.model == "Qwen3-8B" else ""
    suite = LAB / "runs" / f"{stamp}_paper-complete{model_tag}-{args.stage}"
    suite.mkdir()
    print(f"SUITE {suite}", flush=True)
    (suite / "scripts").mkdir()
    (suite / "inputs").mkdir()
    for path in (
        Path(__file__),
        HARNESS,
        LAB / "scripts/paper-port/bench_stream.py",
        LAB / "scripts/stream_metrics.py",
    ):
        dst = "ablation_harness.py" if path == HARNESS else path.name
        shutil.copyfile(path, suite / "scripts" / dst)
    harness = runpy.run_path(str(HARNESS))
    protocol = json.loads((LAB / "configs/paper-ablation.json").read_text())
    if args.mem_fraction is not None:
        protocol["mem_fraction"] = args.mem_fraction
    if args.model == "Qwen3-8B":
        protocol.update(
            model=args.model,
            model_revision=json.loads((LAB / "env/model-manifest.json").read_text())[
                "revision"
            ],
        )
    resources = {r["gpu"]: r for r in protocol["resources"]}
    resources.update(
        {
            5: dict(gpu=5, server_cpus="5-7,29-31", client_cpus="11", port=34105),
            7: dict(gpu=7, server_cpus="8-9,32-33", client_cpus="35", port=34107),
        }
    )
    default_methods, default_cases, default_repeats, kv = stages[args.stage]
    methods = args.methods or default_methods
    cases = args.cases or default_cases
    repeats = args.repeats or default_repeats
    for resource in resources.values():
        resource["port"] = args.port_base + resource["gpu"]
    workloads(suite, cases, args.model)
    patch = snapshot(SOURCE)
    (suite / "source.patch").write_bytes(patch)
    frozen_source = suite / "runtime"
    shutil.copytree(
        SOURCE / "python",
        frozen_source / "python",
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True
    ).strip()
    config = dict(
        stage=args.stage,
        cases=cases,
        methods=methods,
        repeats=repeats,
        kv=kv,
        gpus=args.gpus,
        model=protocol["model"],
        model_revision=protocol["model_revision"],
        mem_fraction=protocol["mem_fraction"],
        revision=revision,
        patch_sha256=hashlib.sha256(patch).hexdigest(),
        previous_sha256=hashlib.sha256(
            (FROZEN / "source.patch").read_bytes()
        ).hexdigest(),
        inputs={
            p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (suite / "inputs").iterdir()
        },
        qos_weights={"ttft": 1, "stall": 1},
    )
    write(suite / "config.json", config)
    jobs = []

    def run_job(gpu, rep, position, method):
        return harness["run_variant"](
            suite,
            protocol,
            resources[gpu],
            f"r{rep}",
            position,
            method,
            cases,
            kv,
            **variant_options(args.stage, method, frozen_source),
        )

    with ThreadPoolExecutor(len(args.gpus)) as pool:
        for rep in range(repeats):
            for i in range(0, len(methods), len(args.gpus)):
                futures = [
                    pool.submit(
                        run_job,
                        args.gpus[(i + j + rep) % len(args.gpus)],
                        rep,
                        i + j,
                        m,
                    )
                    for j, m in enumerate(methods[i : i + len(args.gpus)])
                ]
                jobs.extend(f.result() for f in futures)
                write(suite / "jobs.json", jobs)
                if any(j["status"] != "complete" for j in jobs):
                    break
            if any(j["status"] != "complete" for j in jobs):
                break
    status = (
        "complete"
        if len(jobs) == repeats * len(methods)
        and all(j["status"] == "complete" for j in jobs)
        else "failed"
    )
    if args.stage == "correctness" and status == "complete":
        if not check_consistency(suite, jobs):
            status = "failed"
    write(suite / "status.json", {"status": status, "jobs": len(jobs)})
    with (LAB / "runs/index.csv").open("a", newline="") as f:
        csv.writer(f).writerow(
            [
                suite.name,
                status,
                protocol["model"],
                protocol["model_revision"],
                "paper-complete",
                ",".join(cases),
                1,
                ",".join(map(str, args.gpus)),
                revision,
                str(suite),
                args.stage,
            ]
        )
    print(status, suite, flush=True)
    return int(status != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
