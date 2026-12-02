"""Recompute the serving metrics from streamed tokens and create same-GPU comparisons."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def request_metrics(record):
    events = record["events"]
    length = events[-1][1]
    speed = record["output_speed"]
    buffer = weighted = stall = 0.0
    last, produced = events[0][0], 0
    for at, count in events:
        elapsed = at - last
        stall += max(0.0, elapsed - buffer / speed)
        buffer = max(0.0, buffer - elapsed * speed)
        for _ in range(count - produced):
            buffer += 1
            weighted += min(1.0, max(0.0, 2.0 - buffer / (0.1 * length)))
        last, produced = at, count
    return length, weighted, events[0][0] - record["send_s"], stall


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def read_suite(root):
    protocol = read_json(root / "config.json")
    assert read_json(root / "status.json")["status"] == "complete", root
    rows, details, counters = [], [], []
    jobs = read_json(root / "jobs.json")
    assert len(jobs) == len(protocol["methods"]) * protocol["repeats"]
    for job in jobs:
        assert job["status"] == "complete"
        previous = Counter()
        for case in job["cases"]:
            directory = root / job["name"] / case
            method = job["variant"]
            client = directory / ("sglang" if method == "baseline" else "tokenflow")
            summary = read_json(client / "summary.json")
            inputs = root / "inputs" / f"{case}.jsonl"
            assert (
                hashlib.sha256(inputs.read_bytes()).hexdigest()
                == protocol["inputs"][case]
                == read_json(client / "config.json")["requests_sha256"]
            )
            info = read_json(client / "server-info.json")
            assert info["max_total_num_tokens"] == protocol["kv"]
            assert Path(info["model_path"]).name == protocol["model"]
            assert (
                info["tp_size"],
                info["pp_size"],
                info["page_size"],
                info["chunked_prefill_size"],
            ) == (1, 1, 16, 2048)
            assert (
                info["mem_fraction_static"] == protocol.get("mem_fraction", 0.75)
                and info["attention_backend"] == "triton"
            )
            assert (
                info["disable_overlap_schedule"]
                and info["cuda_graph_backend_decode"]
                == info["cuda_graph_backend_prefill"]
                == "disabled"
            )
            assert (
                bool(info.get("enable_tokenflow"))
                == info["enable_hierarchical_cache"]
                == (method != "baseline")
            )
            if method != "baseline":
                assert info["tokenflow_ablation"] == (
                    "none" if method in ("full", "previous", "forced") else method
                )
                assert (
                    info["hicache_write_policy"] == "write_through"
                    and info["hicache_storage_backend"] is None
                )
            expected = {r["id"]: r for r in read_jsonl(inputs)}
            records = read_jsonl(client / "requests.jsonl")
            assert (
                len(records)
                == len(expected)
                == summary["completed"]
                == summary["requested"]
            )
            assert {r["id"] for r in records} == expected.keys()
            assert all(
                r["success"]
                and r["meta_info"]["prompt_tokens"]
                == len(expected[r["id"]]["input_ids"])
                and r["events"][-1][1] == expected[r["id"]]["output_tokens"]
                and r["output_speed"] == expected[r["id"]]["output_speed"]
                for r in records
            )
            tokens, weighted, ttft, stall = map(
                np.array, zip(*(request_metrics(r) for r in records))
            )
            duration = max(r["end_s"] for r in records)
            raw = tokens.sum() / duration
            effective = weighted.sum() / duration
            assert np.allclose(
                [raw, effective, ttft.mean(), stall.mean(), duration],
                [
                    summary["raw_output_tps"],
                    summary["effective_output_tps"],
                    summary["mean_ttft_s"],
                    summary["mean_stall_s"],
                    summary["duration_s"],
                ],
            )
            key = dict(
                suite=root.name,
                model=protocol["model"],
                method=method,
                case=case,
                gpu=job["gpu"],
                round=job["phase"],
            )
            rows.append(
                dict(
                    **key,
                    requests=len(records),
                    output_tokens=tokens.sum(),
                    duration_s=duration,
                    raw_tps=raw,
                    effective_tps=effective,
                    ttft_s=ttft.mean(),
                    p99_ttft_s=np.percentile(ttft, 99),
                    stall_s=stall.mean(),
                    p95_stall_s=np.percentile(stall, 95),
                    stalled_over_1s=int((stall > 1).sum()),
                    qos_1_1=(weighted.sum() - ttft.sum() - stall.sum()) / duration,
                    qos_1_20=(weighted.sum() - ttft.sum() - 20 * stall.sum())
                    / duration,
                    retractions=summary["total_retractions"],
                )
            )
            for i, r in enumerate(records):
                details.append(
                    dict(
                        **key,
                        rid=r["id"],
                        rate=r["output_speed"],
                        output=int(tokens[i]),
                        weighted=weighted[i],
                        ttft_s=ttft[i],
                        stall_s=stall[i],
                    )
                )
            last = None
            for line in (directory / "scheduler.log").read_text().splitlines():
                if "TokenFlowPaper {" in line:
                    last = json.loads(line.split("TokenFlowPaper ", 1)[1])
            if last is not None:
                cur = Counter(last["counters"])
                cur.update(last["transfers"])
                counters.append(
                    dict(**key, **{k: v - previous[k] for k, v in cur.items()})
                )
                previous = cur
    return rows, details, counters


METRICS = (
    "raw_tps",
    "effective_tps",
    "ttft_s",
    "p99_ttft_s",
    "stall_s",
    "p95_stall_s",
    "qos_1_1",
    "qos_1_20",
)


def paired_comparisons(rows, references):
    by_key = defaultdict(list)
    for r in rows:
        by_key[r["case"], r["gpu"], r["method"]].append(r)
    pairs = []
    for (case, gpu, method), values in by_key.items():
        if method != "full":
            continue
        for ref in references:
            reference = by_key[case, gpu, ref]
            # Each method runs once on each GPU in the cross-over design.
            assert len(reference) == len(values) == 1, (case, gpu, ref)
            diff = {}
            for k in METRICS:
                a, b = values[0][k], reference[0][k]
                if k in ("raw_tps", "effective_tps", "ttft_s", "p99_ttft_s"):
                    diff[k + "_pct"] = 100 * (a / b - 1)
                else:
                    diff[k + "_diff"] = a - b
            pairs.append(dict(case=case, gpu=gpu, reference=ref, **diff))
    return pairs


def table(header, rows):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def aggregate(rows, key):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in key)].append(r)
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("ablation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    f, fd, fc = read_suite(args.formal)
    a, ad, ac = read_suite(args.ablation)
    model = read_json(args.formal / "config.json")["model"]
    assert model == read_json(args.ablation / "config.json")["model"]
    references = [
        m for m in read_json(args.ablation / "config.json")["methods"] if m != "full"
    ]
    fp = paired_comparisons(f, ["previous", "baseline"])
    ap = paired_comparisons(a, references)
    for name, values in [
        ("measurements", f + a),
        ("per-request", fd + ad),
        ("mechanisms", fc + ac),
        ("formal-pairs", fp),
        ("ablation-pairs", ap),
    ]:
        write_csv(args.output / f"{name}.csv", values)

    def means(group, cols):
        return [statistics.mean(r[k] for r in group) for k in cols]

    txt = [
        f"# {model} 的 TokenFlow 论文机制重建实验",
        "",
        f"正式对照共 {len(f)} 项测量、{sum(r['requests'] for r in f)} 个请求。消融共 {len(a)} 项测量、{sum(r['requests'] for r in a)} 个请求。每项均从原始 SSE 重算并核验请求清单、输出长度与 KV 容量。",
        "",
        "## 三种方法的绝对指标",
        "",
        "每格为三张卡上该方法测量的均值。TTFT 和卡顿单位为秒，吞吐单位为输出 token/s。",
        "",
    ]
    body = []
    for (case, method), group in sorted(aggregate(f, ["case", "method"]).items()):
        body.append([case, method, *[f"{v:.2f}" for v in means(group, METRICS)]])
    txt += [
        table(
            [
                "负载",
                "方法",
                "原始吞吐",
                "有效吞吐",
                "平均 TTFT",
                "P99 TTFT",
                "平均卡顿",
                "P95 卡顿",
                "QoS(1,1)",
                "QoS(1,20)",
            ],
            body,
        ),
        "",
        "## 同卡配对差异",
        "",
        "以新版减去对照。百分比先按同一张 GPU 配对计算，再跨卡取均值。吞吐正值和延迟负值分别表示改善。卡顿列给出秒数差。",
        "",
    ]
    cols = [
        "raw_tps_pct",
        "effective_tps_pct",
        "ttft_s_pct",
        "p99_ttft_s_pct",
        "stall_s_diff",
        "p95_stall_s_diff",
    ]

    def comparison(pairs):
        return table(
            [
                "负载",
                "参照",
                "原始吞吐 %",
                "有效吞吐 %",
                "平均 TTFT %",
                "P99 TTFT %",
                "平均卡顿 Δs",
                "P95 卡顿 Δs",
            ],
            [
                [case, ref, *[f"{v:+.2f}" for v in means(g, cols)]]
                for (case, ref), g in sorted(
                    aggregate(pairs, ["case", "reference"]).items()
                )
            ],
        )

    mixed = [
        r
        for r in ad
        if r["case"] == "mixed" and r["method"] in ("full", "no-urgent-resume")
    ]
    rate_rows = [
        [
            method,
            speed,
            len(group),
            f"{statistics.mean(r['ttft_s'] for r in group):.2f}",
            f"{statistics.mean(r['stall_s'] for r in group):.2f}",
            f"{np.percentile([r['stall_s'] for r in group], 95):.2f}",
        ]
        for (method, speed), group in sorted(
            aggregate(mixed, ["method", "rate"]).items()
        )
    ]
    txt += [
        comparison(fp),
        "",
        "## 单因素消融",
        "",
        "每个配置在 GPU 5、7 各运行一轮。表中显示保留该机制相对于关闭该机制的差异。轮换支持同卡配对，样本量为两张卡、同一输入种子。",
        "",
        comparison(ap),
        "",
        "## 混合速率下的请求",
        "",
        "按请求声明的消费速度分组。每档使用四个固定请求，在两张卡上各测一次。P95 在该档全部请求测量上计算。",
        "",
        table(
            [
                "方法",
                "消费 token/s",
                "请求测量数",
                "平均 TTFT (s)",
                "平均卡顿 (s)",
                "P95 卡顿 (s)",
            ],
            rate_rows,
        ),
        "",
        "## 指标口径",
        "",
        "按每条请求实际完成的输出长度计算 10% / 20% 分段线性权重。首 token 之后按轨迹指定速率模拟消费。同一 SSE 块内新增的 token 共用到达时间。T 为从测量起点至最后请求结束的墙钟时间。公式 2 按 (加权 token 总量 − λ × TTFT 总秒数 − μ × 卡顿总秒数) / T 计算。两组权重是本次实验选择，保留原始分项供其他权重重算。",
        "",
        "机制计数来自每负载最后一次服务端状态记录与上一负载之差，包含预热，可能漏掉最后一次记录之后的活动。归因应同时检查分支次数、同卡差值与请求级分布。",
        "",
        f"[正式原始数据]({args.formal.resolve()}) · [消融原始数据]({args.ablation.resolve()})",
    ]
    (args.output / "metrics-report.md").write_text("\n".join(txt) + "\n")
    counts = {
        "formal_measurements": len(f),
        "formal_requests": len(fd),
        "ablation_measurements": len(a),
        "ablation_requests": len(ad),
        "failed_requests": 0,
        "same_inputs_and_KV_capacity": True,
        "server_prompt_lengths_verified": True,
        "server_model_topology_backend_and_variant_verified": True,
        "SSE_metrics_recomputed": True,
    }
    (args.output / "validation.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
