"""Plot Stage 1 and Stage 2 sensitivity results from the combined CSV.

Run from the repository root:
    python src/Layer2/plot_sensitivity_analysis.py

Input is the existing summarize_sensitivity.py output. Edit the paths, metric
labels, and output options below if the summary file moves or the figure needs
different measures. The disk-threshold panel uses a logarithmic x-axis.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Dataset" / "RCAEval_ds"
INPUT_CSV = DATASET / "RE2-OB_sensitivity_summary" / "RE2-OB_sensitivity_summary.csv"
OUTPUT_PNG = DATASET / "RE2-OB_sensitivity_analysis.png"
OUTPUT_PDF = DATASET / "RE2-OB_sensitivity_analysis.pdf"

# Measures to plot (both are percentages). Change these to e.g. Coarse AC@1 (%).
METRICS = ["Fine AC@1 (%)", "Fine Avg@5 (%)"]
COLORS = {"Fine AC@1 (%)": "#1769aa", "Fine Avg@5 (%)": "#e07a24"}
MARKERS = {"Fine AC@1 (%)": "o", "Fine Avg@5 (%)": "s"}
FIGSIZE = (12.6, 8.0)
DPI = 300


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def value(row: dict[str, str], metric: str) -> float:
    try:
        return float(row[metric])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid metric {metric!r} in row: {row}") from exc


def stage1_threshold(row: dict[str, str], parameter: str) -> float | None:
    label = row["Experiment"]
    if parameter == "egress":
        match = re.search(r"Egress=(\d+), Multi-caller=10", label)
    else:
        match = re.search(r"Egress=30, Multi-caller=(\d+)", label)
    return float(match.group(1)) if match else None


def resource_ratio(row: dict[str, str]) -> float | None:
    match = re.search(r"resource ratio=([0-9.]+)", row["Experiment"])
    return float(match.group(1)) if match else None


def disk_threshold(row: dict[str, str]) -> float | None:
    match = re.search(r"diskio threshold=([0-9.eE+-]+) B/s", row["Experiment"])
    return float(match.group(1)) if match else None


def unique_sorted(rows: list[dict[str, str]], get_x: Any) -> list[dict[str, str]]:
    selected = [row for row in rows if row["Fault"].upper() == "ALL" and get_x(row) is not None]
    return sorted(selected, key=lambda row: get_x(row))


def add_metric_lines(ax: Any, rows: list[dict[str, str]], x_values: list[float],
                     x_label: str, title: str) -> None:
    for metric in METRICS:
        ys = [value(row, metric) for row in rows]
        ax.plot(x_values, ys, marker=MARKERS[metric], linewidth=1.8,
                markersize=5, color=COLORS[metric], label=metric)
        for x, y in zip(x_values, ys):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7,
                        color=COLORS[metric])
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    rows = read_rows(INPUT_CSV)
    required = {"Experiment", "Fault", *METRICS}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{INPUT_CSV} is empty or lacks columns: {sorted(required)}")

    egress_rows = unique_sorted(rows, lambda row: stage1_threshold(row, "egress"))
    caller_rows = unique_sorted(rows, lambda row: stage1_threshold(row, "multi_caller"))
    ratio_rows = unique_sorted(rows, resource_ratio)
    disk_rows = unique_sorted(rows, disk_threshold)
    if not all((egress_rows, caller_rows, ratio_rows, disk_rows)):
        raise ValueError("Could not find all four expected sensitivity series in the CSV.")

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    axes = axes.ravel()
    add_metric_lines(axes[0], egress_rows,
                     [stage1_threshold(row, "egress") for row in egress_rows],
                     "Egress threshold (Multi-caller fixed at 10)", "(a) Stage 1: Egress")
    add_metric_lines(axes[1], caller_rows,
                     [stage1_threshold(row, "multi_caller") for row in caller_rows],
                     "Multi-caller threshold (Egress fixed at 30)", "(b) Stage 1: Multi-caller")
    add_metric_lines(axes[2], ratio_rows,
                     [resource_ratio(row) for row in ratio_rows],
                     "Minimum resource change ratio", "(c) Stage 2: Resource ratio")
    add_metric_lines(axes[3], disk_rows,
                     [disk_threshold(row) for row in disk_rows],
                     "Disk I/O threshold (B/s, log scale)", "(d) Stage 2: Disk I/O threshold")

    # Mark the selected Stage 1 and Stage 2 parameter settings.
    axes[0].axvline(30, color="#666666", linestyle="--", linewidth=0.9)
    axes[1].axvline(5, color="#666666", linestyle="--", linewidth=0.9)
    axes[2].axvline(0.20, color="#666666", linestyle="--", linewidth=0.9)
    axes[0].text(30, 3, "selected: 30", rotation=90, va="bottom", ha="right", fontsize=7)
    axes[1].text(5, 3, "selected: 5", rotation=90, va="bottom", ha="right", fontsize=7)
    axes[2].text(0.20, 3, "selected: 0.20", rotation=90, va="bottom", ha="right", fontsize=7)

    disk_x = [disk_threshold(row) for row in disk_rows]
    axes[3].set_xscale("log")
    axes[3].axvspan(1e5, 3e8, color="#d9ead3", alpha=0.35,
                    label="Stable interval in tested results")
    axes[3].axvline(1e8, color="#666666", linestyle="--", linewidth=0.9,
                    label="Selected: 1e8 B/s")
    axes[3].legend(frameon=False, fontsize=7, loc="lower left")

    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Sensitivity Analysis on RE2-OB (N = 90)", fontsize=13, y=1.02)
    fig.tight_layout()
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=DPI, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {OUTPUT_PNG}")
    print(f"Saved plot: {OUTPUT_PDF}")
    print("Note: Disk I/O runs in the CSV use resource ratio = 0.20.")


if __name__ == "__main__":
    main()
