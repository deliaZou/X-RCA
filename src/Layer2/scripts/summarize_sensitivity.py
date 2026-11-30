"""Summarize L1/L2 sensitivity output folders into one CSV table.

Run from the repository root:
    python src/Layer2/summarize_sensitivity.py

Edit EXPERIMENTS and METRICS_TO_REPORT below to choose result folders and
metrics. By default, the CSV contains one overall row and per-fault rows for
each configured experiment.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "Dataset" / "RCAEval_ds"
GROUND_TRUTH_DIR = DATASET_ROOT / "RE2-OB_layer1_output"
OUTPUT_CSV = DATASET_ROOT / "RE2-OB_sensitivity_summary" / "RE2-OB_sensitivity_summary.csv"

# Add, remove, or rename entries to include the result folders you want.
# Supported kinds:
#   "l1"       -> Layer 1 raw output, files: *.json
#   "stage_a"  -> L2 Stage 1 output, files: *_stage_a.json
#   "stage_b"  -> L2 Stage 2 output, files: *_stage_b.json
EXPERIMENTS = [
    {
        "label": "L1",
        "kind": "l1",
        "directory": DATASET_ROOT / "RE2-OB_layer1_output",
    },

    {
        "label": "L2 Stage 1 (Egress=30, Multi-caller=5)",
        "kind": "stage_a",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageA_output",
    },
    {
        "label": "L2 Stage 1 (Egress=30, Multi-caller=10)",
        "kind": "stage_a",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageA_output_egress=30_multi_caller=10",
    },
    {
        "label": "L2 Stage 1 (Egress=10, Multi-caller=10)",
        "kind": "stage_a",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageA_output_egress_threshold=10",
    },
    {
        "label": "L2 Stage 1 (Egress=50, Multi-caller=10)",
        "kind": "stage_a",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageA_output_egress_threshold=50",
    },
    {
        "label": "L2 Stage 1 (Egress=30, Multi-caller=2)",
        "kind": "stage_a",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageA_output_egress=30_multi_caller=2",
    },
    {
        "label": "L2 Stage 2 (resource ratio=0.05)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.05",
    },
    {
        "label": "L2 Stage 2 (resource ratio=0.10)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.1",
    },
    {
        "label": "L2 Stage 2 (resource ratio=0.20)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.2",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=1e4 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_1e4",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=1e5 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_1e5",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=1e6 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_1e6",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=1e7 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_1e7",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=5e7 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_5e7",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=1e8 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_1e8",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=2e8 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_2e8",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=3e8 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_3e8",
    },
    {
        "label": "L2 Stage 2 (diskio threshold=4e8 B/s)",
        "kind": "stage_b",
        "directory": DATASET_ROOT / "RE2-OB_layer2_stageB_output_diskio_sens_4e8",
    },
]

# Every metric currently supported by the evaluator.
ALL_METRICS = [
    "AC@1_coarse", "AC@3_coarse", "AC@5_coarse", "Avg@3_coarse", "Avg@5_coarse",
    "AC@1_fine", "AC@3_fine", "AC@5_fine", "Avg@3_fine", "Avg@5_fine",
]

# Default columns match the requested table. Edit this list to choose columns,
# or set METRICS_TO_REPORT = ALL_METRICS to include every metric above.
METRICS_TO_REPORT = [
    "AC@1_coarse", "Avg@3_coarse", "Avg@5_coarse",
    "AC@1_fine", "AC@3_fine", "AC@5_fine", "Avg@3_fine", "Avg@5_fine",
]

# Set False for one overall row per experiment only.
INCLUDE_PER_FAULT_ROWS = True

METRIC_LABELS = {
    "AC@1_coarse": "Coarse AC@1 (%)",
    "AC@3_coarse": "Coarse AC@3 (%)",
    "AC@5_coarse": "Coarse AC@5 (%)",
    "Avg@3_coarse": "Coarse Avg@3 (%)",
    "Avg@5_coarse": "Coarse Avg@5 (%)",
    "AC@1_fine": "Fine AC@1 (%)",
    "AC@3_fine": "Fine AC@3 (%)",
    "AC@5_fine": "Fine AC@5 (%)",
    "Avg@3_fine": "Fine Avg@3 (%)",
    "Avg@5_fine": "Fine Avg@5 (%)",
}


def _canonical_service(value: Any) -> str:
    return re.sub(r"service$", "", str(value or "").strip().lower())


def _case_id(payload: Mapping[str, Any], path: Path) -> str:
    meta = payload.get("_meta") or {}
    case_id = payload.get("case_id") or meta.get("case_id")
    if case_id:
        return str(case_id)
    return re.sub(r"_stage_[ab]$", "", path.stem)


def _load_ground_truth() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for path in sorted(GROUND_TRUTH_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta = payload.get("_meta") or {}
        gt = meta.get("ground_truth") or payload.get("ground_truth") or {}
        if not gt.get("service") or not gt.get("metric"):
            continue
        case_id = _case_id(payload, path)
        fault = gt.get("fault")
        if not fault:
            pieces = case_id.rsplit("_", 2)
            fault = pieces[-2] if len(pieces) == 3 else "unknown"
        result[case_id] = {
            "service": str(gt["service"]),
            "metric": str(gt["metric"]),
            "fault": str(fault).lower(),
        }
    return result


def _ranking(payload: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    if kind in {"stage_a", "stage_b"}:
        rows = payload.get("ranked_metrics") or []
        return [dict(row) for row in rows if isinstance(row, Mapping)]

    # L1 metrics are already ranked in metrics_list. Recover the service from
    # service_list using the longest matching service-name prefix.
    services = [
        str(row.get("service"))
        for row in (payload.get("service_list") or [])
        if isinstance(row, Mapping) and row.get("service")
    ]
    services.sort(key=len, reverse=True)
    result = []
    for row in payload.get("metrics_list") or []:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "")
        service = next((s for s in services if name.startswith(s + "_")), "")
        result.append({**dict(row), "name": name, "service": service})
    return result


def _case_metrics(ranking: list[dict[str, Any]], gt_service: str,
                  gt_metric: str) -> dict[str, float]:
    coarse_hits = [
        _canonical_service(row.get("service")) == _canonical_service(gt_service)
        for row in ranking[:5]
    ]
    fine_hits = [
        str(row.get("name") or "").strip().lower() == gt_metric.strip().lower()
        for row in ranking[:5]
    ]
    coarse_hits.extend([False] * (5 - len(coarse_hits)))
    fine_hits.extend([False] * (5 - len(fine_hits)))

    def ac(hits: list[bool], k: int) -> float:
        return 100.0 if any(hits[:k]) else 0.0

    values: dict[str, float] = {}
    for kind, hits in (("coarse", coarse_hits), ("fine", fine_hits)):
        for k in (1, 3, 5):
            values[f"AC@{k}_{kind}"] = ac(hits, k)
        for k in (3, 5):
            values[f"Avg@{k}_{kind}"] = round(
                sum(ac(hits, j) for j in range(1, k + 1)) / k, 2
            )
    return values


def _experiment_rows(experiment: Mapping[str, Any],
                     ground_truth: Mapping[str, Mapping[str, str]]) -> list[dict[str, Any]]:
    directory = Path(experiment["directory"])
    kind = str(experiment["kind"])
    pattern = {"l1": "*.json", "stage_a": "*_stage_a.json",
               "stage_b": "*_stage_b.json"}.get(kind)
    if pattern is None:
        raise ValueError(f"Unsupported experiment kind: {kind}")
    if not directory.is_dir():
        print(f"[skip] Missing result directory: {directory}")
        return []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_no_gt = 0
    for path in sorted(directory.glob(pattern)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[skip] Cannot read {path.name}: {exc}")
            continue
        case_id = _case_id(payload, path)
        gt = ground_truth.get(case_id)
        if gt is None:
            skipped_no_gt += 1
            continue
        metrics = _case_metrics(_ranking(payload, kind), gt["service"], gt["metric"])
        grouped[gt["fault"]].append(metrics)

    rows: list[dict[str, Any]] = []
    for fault in (sorted(grouped) if INCLUDE_PER_FAULT_ROWS else []):
        cases = grouped[fault]
        rows.append(_aggregate(experiment, fault, cases))
    all_cases = [item for cases in grouped.values() for item in cases]
    if all_cases:
        rows.insert(0, _aggregate(experiment, "ALL", all_cases))
    print(f"[{experiment['label']}] cases={len(all_cases)}, no_ground_truth={skipped_no_gt}")
    return rows


def _aggregate(experiment: Mapping[str, Any], fault: str,
               cases: list[Mapping[str, float]]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "Experiment": experiment["label"],
        "Stage": experiment["kind"],
        "Fault": fault,
        "N": len(cases),
    }
    for metric in METRICS_TO_REPORT:
        row[METRIC_LABELS[metric]] = round(
            sum(float(case[metric]) for case in cases) / len(cases), 2
        )
    return row


def main() -> int:
    invalid = [metric for metric in METRICS_TO_REPORT if metric not in ALL_METRICS]
    if invalid:
        raise ValueError(f"Unknown metric(s) in METRICS_TO_REPORT: {invalid}")
    ground_truth = _load_ground_truth()
    if not ground_truth:
        raise FileNotFoundError(f"No ground truth found in {GROUND_TRUTH_DIR}")

    rows = []
    for experiment in EXPERIMENTS:
        rows.extend(_experiment_rows(experiment, ground_truth))
    if not rows:
        raise FileNotFoundError("No matching result files were found in EXPERIMENTS.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    columns = ["Experiment", "Stage", "Fault", "N",
               *(METRIC_LABELS[metric] for metric in METRICS_TO_REPORT)]
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCombined summary: {OUTPUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
