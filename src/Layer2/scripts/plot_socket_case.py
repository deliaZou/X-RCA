"""Plot the time-series evidence for checkoutservice_socket_1.

Run from the repository root:
    python src/Layer2/plot_socket_case.py

The script plots the four service metrics from simple_metrics.csv and uses
the exact baseline/anomaly windows recorded by Stage 1. Time zero is the
injection timestamp. Edit the paths and display settings below as needed.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Dataset" / "RCAEval_ds"
CASE_DIR = DATASET / "RE2-OB" / "checkoutservice_socket" / "1"
STAGE1_JSON = DATASET / "RE2-OB_layer2_stageA_output" / "checkoutservice_socket_1_stage_a.json"
METRICS_CSV = CASE_DIR / "simple_metrics.csv"
INJECT_TIME_TXT = CASE_DIR / "inject_time.txt"
OUTPUT_PNG = DATASET / "checkoutservice_socket_1_timeseries.png"
OUTPUT_PDF = DATASET / "checkoutservice_socket_1_timeseries.pdf"

# Plot this many seconds on each side of injection; set to None for all samples.
TIME_RANGE_SECONDS: float | None = 300
FIGSIZE = (10.5, 8.0)
DPI = 300


def read_windows(path: Path) -> tuple[tuple[float, float], tuple[float, float]]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    evidence = (data.get("stage_b_input") or {}).get("evidence") or {}
    baseline = evidence.get("baseline_window")
    anomaly = evidence.get("anomaly_window")
    if not baseline or not anomaly:
        raise ValueError(f"No baseline/anomaly windows found in {path}")
    return (tuple(map(float, baseline)), tuple(map(float, anomaly)))  # type: ignore[return-value]


def read_injection_time(path: Path) -> float:
    return float(path.read_text(encoding="utf-8").strip())


def read_metric_series(path: Path, columns: list[str]) -> dict[str, tuple[list[float], list[float]]]:
    result = {name: ([], []) for name in columns}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise KeyError(f"Missing columns in {path}: {missing}")
        if "time" not in (reader.fieldnames or []):
            raise KeyError(f"No 'time' column in {path}")
        for row in reader:
            try:
                timestamp = float(row["time"])
            except (TypeError, ValueError):
                continue
            for name in columns:
                try:
                    value = float(row[name])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    result[name][0].append(timestamp)
                    result[name][1].append(value)
    return result


def main() -> None:
    inject_time = read_injection_time(INJECT_TIME_TXT)
    baseline, anomaly = read_windows(STAGE1_JSON)
    columns = [
        "checkoutservice_socket",
        "checkoutservice_cpu",
        "checkoutservice_mem",
        "checkoutservice_latency-90",
    ]
    series = read_metric_series(METRICS_CSV, columns)

    # Panel title, source column, y-axis label, unit conversion.
    panels = [
        ("Socket count", columns[0], "Sockets", 1.0, "#156082"),
        ("CPU", columns[1], "CPU metric value", 1.0, "#c55a11"),
        ("Memory", columns[2], "Memory (MiB)", 1.0 / (1024 * 1024), "#548235"),
        # simple_metrics.csv contains latency-90 (P90), not a P95 column.
        ("Latency (P90)", columns[3], "P90 latency (ms)", 1000.0, "#7030a0"),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=FIGSIZE, sharex=True)
    for ax, (title, column, ylabel, scale, color) in zip(axes, panels):
        absolute_times, values = series[column]
        relative_times = [t - inject_time for t in absolute_times]
        values = [v * scale for v in values]
        if TIME_RANGE_SECONDS is not None:
            selected = [(x, y) for x, y in zip(relative_times, values)
                        if -TIME_RANGE_SECONDS <= x <= TIME_RANGE_SECONDS]
            relative_times = [item[0] for item in selected]
            values = [item[1] for item in selected]

        ax.axvspan(baseline[0] - inject_time, baseline[1] - inject_time,
                   color="#dceaf5", alpha=0.8, label="Stage 1 baseline window")
        ax.axvspan(anomaly[0] - inject_time, anomaly[1] - inject_time,
                   color="#fce4d6", alpha=0.8, label="Stage 1 fault window")
        ax.plot(relative_times, values, color=color, linewidth=0.9, label=title)
        ax.axvline(0, color="#333333", linestyle="--", linewidth=1.0,
                   label="Fault injection" if ax is axes[0] else None)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Time relative to fault injection (s)")
    if TIME_RANGE_SECONDS is not None:
        axes[-1].set_xlim(-TIME_RANGE_SECONDS, TIME_RANGE_SECONDS)

    # Keep one compact legend for the window colors and injection marker.
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.005), fontsize=8)
    fig.suptitle("Socket fault case: checkoutservice_socket_1", y=1.035, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=DPI, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")
    print(f"Baseline window relative to injection: {baseline[0]-inject_time:.1f} to {baseline[1]-inject_time:.1f} s")
    print(f"Fault window relative to injection: {anomaly[0]-inject_time:.1f} to {anomaly[1]-inject_time:.1f} s")


if __name__ == "__main__":
    main()
