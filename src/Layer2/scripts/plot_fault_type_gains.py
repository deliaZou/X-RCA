"""Plot Fine AC@1 and Fine Avg@5 by fault type for L1, Stage 1, and Stage 2.

Run from the repository root:
    python src/Layer2/plot_fault_type_gains.py

Edit the result directories, labels, colors, and output path in the settings
section. Requires matplotlib. Metrics are macro-averaged over cases per fault.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Dataset" / "RCAEval_ds"

# Choose the three result folders to compare. The current Stage 1 directory is
# Egress=30, Multi-caller=10; change it here if plotting another configuration.
EXPERIMENTS = [
    ("L1", "l1", DATASET / "RE2-OB_layer1_output"),
    ("+ Stage 1", "stage_a", DATASET / "RE2-OB_layer2_stageA_output_egress=30_multi_caller=10"),
    ("+ Stage 2", "stage_b", DATASET / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.2"),
]

FAULTS = ["cpu", "delay", "disk", "loss", "mem", "socket"]
FAULT_LABELS = {"cpu": "CPU", "delay": "Delay", "disk": "Disk",
                "loss": "Loss", "mem": "Mem", "socket": "Socket"}
COLORS = ["#c6dbea", "#6baed6", "#08519c"]
OUTPUT_PNG = DATASET / "RE2-OB_fault_type_gains.png"
OUTPUT_CSV = DATASET / "RE2-OB_fault_type_gains.csv"
FIGSIZE = (12, 4.8)
DPI = 300


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def get_case_id(payload: Mapping[str, Any], path: Path) -> str:
    return str(payload.get("case_id") or (payload.get("_meta") or {}).get("case_id")
               or re.sub(r"_stage_[ab]$", "", path.stem))


def ground_truth() -> dict[str, dict[str, str]]:
    result = {}
    # L1 JSON carries the ground truth in _meta.ground_truth.
    for path in EXPERIMENTS[0][2].glob("*.json"):
        payload = load_json(path)
        if not payload:
            continue
        gt = (payload.get("_meta") or {}).get("ground_truth") or payload.get("ground_truth") or {}
        if gt.get("fault") and gt.get("metric"):
            result[get_case_id(payload, path)] = {
                "fault": str(gt["fault"]).strip().lower(),
                "metric": str(gt["metric"]).strip().lower(),
            }
    return result


def read_rankings(kind: str, directory: Path) -> dict[str, list[dict[str, Any]]]:
    pattern = {"l1": "*.json", "stage_a": "*_stage_a.json", "stage_b": "*_stage_b.json"}[kind]
    result = {}
    for path in directory.glob(pattern):
        payload = load_json(path)
        if not payload:
            continue
        if kind == "l1":
            ranking = payload.get("metrics_list") or []
        else:
            ranking = payload.get("ranked_metrics") or []
        result[get_case_id(payload, path)] = [row for row in ranking if isinstance(row, dict)]
    return result


def fine_scores(ranking: list[dict[str, Any]], target_metric: str) -> tuple[float, float]:
    hits = [str(row.get("name") or "").strip().lower() == target_metric for row in ranking[:5]]
    hits.extend([False] * (5 - len(hits)))
    ac1 = 100.0 if hits[0] else 0.0
    avg5 = sum(100.0 if any(hits[:k]) else 0.0 for k in range(1, 6)) / 5
    return ac1, avg5


def main() -> None:
    gt = ground_truth()
    if not gt:
        raise FileNotFoundError("No ground truth found in the configured L1 result directory.")

    # Scores are accumulated case-wise first, then averaged within each fault.
    values: dict[str, dict[str, dict[str, list[float]]]] = {
        label: {fault: {"Fine AC@1": [], "Fine Avg@5": []} for fault in FAULTS + ["all"]}
        for label, _, _ in EXPERIMENTS
    }
    for label, kind, directory in EXPERIMENTS:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing result directory: {directory}")
        rankings = read_rankings(kind, directory)
        matched = sorted(gt.keys() & rankings.keys())
        if not matched:
            raise RuntimeError(f"No paired cases found for {label}: {directory}")
        for cid in matched:
            info = gt[cid]
            if info["fault"] not in FAULTS:
                continue
            ac1, avg5 = fine_scores(rankings[cid], info["metric"])
            for fault in (info["fault"], "all"):
                values[label][fault]["Fine AC@1"].append(ac1)
                values[label][fault]["Fine Avg@5"].append(avg5)
        print(f"{label}: paired {len(matched)} cases")

    labels = [FAULT_LABELS[f] for f in FAULTS] + ["All"]
    group_keys = FAULTS + ["all"]
    metrics = [("Fine AC@1", "(a) Fine AC@1", "Fine AC@1 (%)"),
               ("Fine Avg@5", "(b) Fine Avg@5", "Fine Avg@5 (%)")]
    x = np.arange(len(labels))
    width = 0.22
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)

    for ax, (metric_key, title, ylabel) in zip(axes, metrics):
        for i, (label, _, _) in enumerate(EXPERIMENTS):
            means = [
                (sum(values[label][fault][metric_key]) / len(values[label][fault][metric_key]))
                if values[label][fault][metric_key] else 0.0
                for fault in group_keys
            ]
            positions = x + (i - (len(EXPERIMENTS) - 1) / 2) * width
            bars = ax.bar(positions, means, width, label=label, color=COLORS[i],
                          edgecolor="#333333", linewidth=0.55)
            ax.bar_label(bars, fmt="%.1f", padding=2, rotation=90, fontsize=8)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 118)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)
        ax.axvline(len(FAULTS) - 0.5, color="#888888", linestyle="--", linewidth=0.8)
    axes[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    fig.tight_layout(w_pad=2.2)
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # Also save the plotted values to make the figure easy to reproduce/check.
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fault", "experiment", "fine_ac1_percent", "fine_avg5_percent", "n"])
        for fault, fault_label in zip(group_keys, labels):
            for label, _, _ in EXPERIMENTS:
                ac_values = values[label][fault]["Fine AC@1"]
                avg_values = values[label][fault]["Fine Avg@5"]
                writer.writerow([fault_label, label,
                                 round(sum(ac_values) / len(ac_values), 2) if ac_values else "",
                                 round(sum(avg_values) / len(avg_values), 2) if avg_values else "",
                                 len(ac_values)])
    print(f"Saved plot: {OUTPUT_PNG}")
    print(f"Saved plotted data: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
