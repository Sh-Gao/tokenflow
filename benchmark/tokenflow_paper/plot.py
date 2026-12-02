"""Plot measured same-GPU results and the two Figure 10 CUPTI traces."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"baseline": "#6f7780", "previous": "#c67835", "full": "#167d7f"}
CASES = ["burst60", "burst80", "poisson2", "poisson4"]
LABELS = {
    "baseline": "SGLang",
    "previous": "Prior reconstruction",
    "full": "This reconstruction",
}


def performance(metrics, output):
    with metrics.open() as f:
        rows = [r for r in csv.DictReader(f) if r["case"] in CASES]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    x = np.arange(len(CASES))
    for ax, (key, label) in zip(
        axes.flat,
        [
            ("raw_tps", "Output tokens / second"),
            ("effective_tps", "Effective tokens / second"),
            ("ttft_s", "Mean time to first token (s)"),
            ("p95_stall_s", "P95 cumulative stall per request (s)"),
        ],
    ):
        for offset, method in enumerate(COLORS):
            col = [
                [
                    float(r[key])
                    for r in rows
                    if r["method"] == method and r["case"] == case
                ]
                for case in CASES
            ]
            means = np.array([statistics.mean(c) for c in col])
            lows = np.array([min(c) for c in col])
            highs = np.array([max(c) for c in col])
            ax.bar(
                x + (offset - 1) * 0.24,
                means,
                0.22,
                label=LABELS[method],
                color=COLORS[method],
            )
            ax.errorbar(
                x + (offset - 1) * 0.24,
                means,
                yerr=[means - lows, highs - means],
                fmt="none",
                ecolor="#30343a",
                capsize=2,
                lw=0.9,
            )
        ax.set_title(label, fontsize=11, loc="left")
        ax.set_xticks(x, ["Burst 60", "Burst 80", "Poisson 2/s", "Poisson 4/s"])
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        f"{rows[0].get('model', 'Llama 3 8B Instruct')} · RTX A5000 · 16K KV tokens\nMean and range over three paired GPU runs",
        fontsize=13,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def transfers(trace_dir, output):
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.9), sharex=True, layout="constrained")
    for ax, mode, title in zip(
        axes,
        ["none", "no-load-evict-overlap"],
        ["Segmented load–evict", "Serialized recovery"],
    ):
        meta = json.loads((trace_dir / f"{mode}-cupti.json").read_text())
        low, high = meta["range_ns"]
        streams = meta["streams"]
        records = []
        for line in (trace_dir / f"{mode}-kernels.tsv").read_text().splitlines():
            start, end, st, name = line.split("\t", 3)
            start, end, st = int(start), int(end), int(st)
            if not low <= start <= end <= high:
                continue
            direction = (
                "write"
                if st in streams["write"] and name.startswith("memcpy.D2H.")
                else "load"
                if st in streams["load"] and "hicache_transfer_per_layer" in name
                else None
            )
            if direction:
                records.append((direction, start, end))
        origin = min(r[1] for r in records)
        for direction, y, color in [("write", 1, "#c67835"), ("load", 0, "#167d7f")]:
            spans = [
                ((a - origin) / 1e6, (b - a) / 1e6)
                for d, a, b in records
                if d == direction
            ]
            ax.broken_barh(spans, (y - 0.23, 0.46), facecolors=color)
        ax.set_yticks([0, 1], ["CPU → GPU", "GPU → CPU"])
        ax.set_ylim(-0.5, 1.5)
        ax.set_title(
            f"{title}  ·  transfer overlap {meta['device_transfer_overlap_ms']:.3f} ms",
            fontsize=11,
            loc="left",
        )
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["right", "top", "left"]].set_visible(False)
    axes[-1].set_xlabel("Device time since the first data transfer (ms)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.metrics:
        performance(args.metrics, args.output / "performance.png")
    if args.trace:
        transfers(args.trace, args.output / "segment-trace.png")
