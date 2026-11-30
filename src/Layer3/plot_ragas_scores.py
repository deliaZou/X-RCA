"""Plot per-case RAGAS score distributions by fault type.

Run from the repository root:
    python src/Layer3/plot_ragas_scores.py

By default, reads the 2026-11-30 simple-explanation evaluation and writes a
PNG beside it. Optional positional paths override the input JSON and output PNG.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "Dataset/Rag-LLM_output/explain/20261130_191933_ragas_eval.json"
DEFAULT_OUTPUT = DEFAULT_INPUT.with_name("20261130_191933_ragas_scores.png")
FAULTS = ("cpu", "delay", "disk", "loss", "mem", "socket")
FAULT_LABELS = ("CPU", "Delay", "Disk", "Loss", "Memory", "Socket")
METRICS = (
    ("faithfulness", "Faithfulness", "#6680a8"),
    ("context_utilization", "Context Utilization", "#4ca58f"),
    ("response_relevancy", "Response Relevancy", "#d48761"),
)


def fault_type(case_id: str) -> str:
    match = re.search(r"_(cpu|delay|disk|loss|mem|socket)_\d+$", case_id.lower())
    if not match:
        raise ValueError(f"Cannot infer fault type from case_id: {case_id}")
    return match.group(1)


def load_scores(path: Path) -> dict[str, dict[str, list[float]]]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("evaluation") != "RAGAS" or not isinstance(data.get("per_case"), list):
        raise ValueError(f"Not a per-case RAGAS evaluation JSON: {path}")

    scores = {
        metric: {fault: [] for fault in FAULTS}
        for metric, _, _ in METRICS
    }
    for row in data["per_case"]:
        fault = fault_type(str(row.get("case_id", "")))
        for metric, _, _ in METRICS:
            value = row.get(metric)
            if isinstance(value, (int, float)):
                scores[metric][fault].append(float(value))
    return scores


def plot(input_path: Path, output_path: Path) -> None:
    scores = load_scores(input_path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3), sharey=True)

    for axis, (metric, title, color) in zip(axes, METRICS):
        values = [scores[metric][fault] for fault in FAULTS]
        if any(not group for group in values):
            missing = [label for label, group in zip(FAULT_LABELS, values) if not group]
            raise ValueError(f"No {metric} scores for fault type(s): {', '.join(missing)}")

        bp = axis.boxplot(
            values,
            positions=range(1, len(FAULTS) + 1),
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": color, "linewidth": 2},
            whiskerprops={"color": color, "linewidth": 1.1},
            capprops={"color": color, "linewidth": 1.1},
            boxprops={"edgecolor": color, "linewidth": 1.1},
        )
        for box in bp["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.18)

        for x, group in enumerate(values, start=1):
            jitter = [((i % 5) - 2) * 0.035 for i in range(len(group))]
            axis.scatter(
                [x + j for j in jitter], group,
                s=18, color=color, alpha=0.72, edgecolors="white", linewidths=0.35,
                zorder=3,
            )
            mean = sum(group) / len(group)
            axis.scatter(
                x, mean, marker="D", s=40, color="#1f2937", edgecolors="white",
                linewidths=0.45, zorder=4,
            )

        axis.set_title(title, fontsize=11, fontweight="semibold", pad=12)
        axis.set_xticks(range(1, len(FAULTS) + 1), FAULT_LABELS)
        axis.set_ylim(0, 1.04)
        axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axis.grid(axis="y", color="#d9dee7", linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#aab3c2")
        axis.spines["bottom"].set_color("#aab3c2")
        axis.tick_params(colors="#46536a", labelsize=8, length=0, pad=7)

    axes[0].set_ylabel("RAGAS score", color="#46536a")
    fig.legend(
        handles=[
            plt.Line2D([], [], color="#64748b", lw=1.5, label="Median"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#94a3b8", alpha=0.18,
                          edgecolor="#64748b", label="IQR"),
            plt.Line2D([], [], marker="D", linestyle="none", color="#1f2937",
                       markersize=5, label="Mean"),
            plt.Line2D([], [], marker="o", linestyle="none", color="#64748b",
                       markersize=4, label="Individual case"),
        ],
        loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.015),
        fontsize=8,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.24, wspace=0.24)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT,
                        help="per-case RAGAS evaluation JSON")
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT,
                        help="output PNG path")
    args = parser.parse_args()
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
