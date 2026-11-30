"""Count per-case corrections/regressions attributed to L2 rules.

Run from the repository root:
    python src/Layer2/summarize_rule_contributions.py

Edit the four directory constants below to select the paired result sets.
Stage 1 groups each case by the source of its top-ranked service (Egress,
Multi-caller, or coverage). Stage 2 groups a case under every evidence branch
that fired; these groups can overlap and are descriptive, not causal ablations.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Dataset" / "RCAEval_ds"

# Set these to the outputs for the configurations you want to compare.
L1_DIR = DATASET / "RE2-OB_layer1_output"
STAGE1_DIR = DATASET / "RE2-OB_layer2_stageA_output_egress=30_multi_caller=10"
STAGE2_DIR = DATASET / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.2"

# Ground truth is read from each L1 result's _meta.ground_truth.
STAGE1_SUMMARY = DATASET / "RE2-OB_rule_contribution" / "stage1_by_rule.csv"
STAGE1_CASES = DATASET / "RE2-OB_rule_contribution" / "stage1_case_details.csv"
STAGE2_SUMMARY = DATASET / "RE2-OB_rule_contribution" / "stage2_by_rule.csv"
STAGE2_CASES = DATASET / "RE2-OB_rule_contribution" / "stage2_case_details.csv"


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def case_id(payload: Mapping[str, Any], path: Path) -> str:
    return str(payload.get("case_id") or (payload.get("_meta") or {}).get("case_id")
               or re.sub(r"_stage_[ab]$", "", path.stem))


def norm(value: Any) -> str:
    return re.sub(r"service$", "", str(value or "").strip().lower())


def top_service(payload: Mapping[str, Any]) -> str:
    services = payload.get("ranked_services") or []
    if services:
        return str(services[0].get("service") or "")
    metrics = payload.get("ranked_metrics") or payload.get("metrics_list") or []
    if not metrics:
        return ""
    if metrics[0].get("service"):
        return str(metrics[0]["service"])
    # L1 metric rows store names such as checkoutservice_cpu, while the
    # corresponding service names live separately in service_list.
    services = [str(row.get("service") or "") for row in payload.get("service_list", [])]
    services.sort(key=len, reverse=True)
    name = str(metrics[0].get("name") or "")
    return next((service for service in services if name.startswith(service + "_")), "")


def top_metric(payload: Mapping[str, Any]) -> str:
    rows = payload.get("ranked_metrics") or payload.get("metrics_list") or []
    return str(rows[0].get("name") or "").strip().lower() if rows else ""


def gt_map() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for path in L1_DIR.glob("*.json"):
        payload = read_json(path)
        if not payload:
            continue
        gt = (payload.get("_meta") or {}).get("ground_truth") or payload.get("ground_truth") or {}
        if gt.get("service") and gt.get("metric"):
            result[case_id(payload, path)] = {
                "service": str(gt["service"]), "metric": str(gt["metric"]).strip().lower()
            }
    return result


def files_by_case(directory: Path, pattern: str) -> dict[str, tuple[Path, dict[str, Any]]]:
    found = {}
    for path in directory.glob(pattern):
        payload = read_json(path)
        if payload:
            found[case_id(payload, path)] = (path, payload)
    return found


def outcome(before_ok: bool, after_ok: bool) -> str:
    if not before_ok and after_ok:
        return "corrected"
    if before_ok and not after_ok:
        return "regressed"
    return "unchanged_correct" if before_ok else "unchanged_wrong"


def source_rule(payload: Mapping[str, Any]) -> str:
    ranked = payload.get("ranked_services") or []
    source = str(ranked[0].get("source", "coverage")).lower() if ranked else "coverage"
    return {"egress_network": "Rule E (Egress)", "egress": "Rule E (Egress)",
            "multi_caller": "Rule M (Multi-caller)", "coverage": "Coverage"}.get(source, source)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def stage1(gt: Mapping[str, Mapping[str, str]]) -> None:
    l1 = files_by_case(L1_DIR, "*.json")
    s1 = files_by_case(STAGE1_DIR, "*_stage_a.json")
    detail: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for cid in sorted(gt.keys() & l1.keys() & s1.keys()):
        truth = gt[cid]["service"]
        l1_payload, s1_payload = l1[cid][1], s1[cid][1]
        before = norm(top_service(l1_payload)) == norm(truth)
        after = norm(top_service(s1_payload)) == norm(truth)
        rule = source_rule(s1_payload)
        state = outcome(before, after)
        counts[rule][state] += 1
        detail.append({"case_id": cid, "rule": rule, "ground_truth_service": truth,
                       "L1_top_service": top_service(l1_payload),
                       "Stage1_top_service": top_service(s1_payload),
                       "L1_correct": before, "Stage1_correct": after, "transition": state})
    rules = ["Coverage", "Rule E (Egress)", "Rule M (Multi-caller)"]
    summary = []
    for rule in rules:
        c = counts[rule]
        corrected, regressed = c["corrected"], c["regressed"]
        summary.append({"rule": rule, "cases": sum(c.values()), "corrected": corrected,
                        "regressed_or_misjudged": regressed, "net_gain": corrected - regressed,
                        "unchanged_correct": c["unchanged_correct"], "unchanged_wrong": c["unchanged_wrong"]})
    cols = ["rule", "cases", "corrected", "regressed_or_misjudged", "net_gain", "unchanged_correct", "unchanged_wrong"]
    write_csv(STAGE1_SUMMARY, summary, cols)
    write_csv(STAGE1_CASES, detail, ["case_id", "rule", "ground_truth_service", "L1_top_service", "Stage1_top_service", "L1_correct", "Stage1_correct", "transition"])
    print(f"Stage 1 paired cases: {len(detail)}; wrote {STAGE1_SUMMARY} and {STAGE1_CASES}")


def fired_stage2_rules(payload: Mapping[str, Any]) -> list[str]:
    stage = payload.get("stage_b") or {}
    rules = []
    if stage.get("loss_rule_triggered"):
        rules.append("Trace Loss")
    if stage.get("delay_rule_triggered"):
        rules.append("Trace Delay")
    disk = stage.get("diskio_signal") or {}
    if disk.get("strong_diskio_evidence"):
        rules.append("Disk I/O")
    # IQR resource evidence: at least one Stage-B ranked metric received an IQR score.
    metrics = payload.get("ranked_metrics") or []
    if any(row.get("stage_b_effect_iqr") is not None for row in metrics):
        rules.append("Resource IQR")
    return rules or ["No Stage 2 evidence rule fired"]


def stage2(gt: Mapping[str, Mapping[str, str]]) -> None:
    s1 = files_by_case(STAGE1_DIR, "*_stage_a.json")
    s2 = files_by_case(STAGE2_DIR, "*_stage_b.json")
    detail: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for cid in sorted(gt.keys() & s1.keys() & s2.keys()):
        truth = gt[cid]["metric"].lower()
        before_metric, after_metric = top_metric(s1[cid][1]), top_metric(s2[cid][1])
        before, after = before_metric == truth, after_metric == truth
        state = outcome(before, after)
        rules = fired_stage2_rules(s2[cid][1])
        for rule in rules:  # Can overlap: a case may activate multiple branches.
            counts[rule][state] += 1
            detail.append({"case_id": cid, "evidence_rule": rule, "ground_truth_metric": gt[cid]["metric"],
                           "Stage1_top_metric": before_metric, "Stage2_top_metric": after_metric,
                           "Stage1_correct": before, "Stage2_correct": after, "transition": state})
    desired = ["Trace Loss", "Trace Delay", "Resource IQR", "Disk I/O", "No Stage 2 evidence rule fired"]
    rules = desired + sorted(set(counts) - set(desired))
    summary = []
    for rule in rules:
        c = counts[rule]
        corrected, regressed = c["corrected"], c["regressed"]
        summary.append({"evidence_rule": rule, "rule_case_assignments": sum(c.values()),
                        "corrected": corrected, "regressed_or_misjudged": regressed,
                        "net_gain": corrected - regressed, "unchanged_correct": c["unchanged_correct"],
                        "unchanged_wrong": c["unchanged_wrong"]})
    cols = ["evidence_rule", "rule_case_assignments", "corrected", "regressed_or_misjudged", "net_gain", "unchanged_correct", "unchanged_wrong"]
    write_csv(STAGE2_SUMMARY, summary, cols)
    write_csv(STAGE2_CASES, detail, ["case_id", "evidence_rule", "ground_truth_metric", "Stage1_top_metric", "Stage2_top_metric", "Stage1_correct", "Stage2_correct", "transition"])
    print(f"Stage 2 paired cases: {len(s1.keys() & s2.keys() & gt.keys())}; wrote {STAGE2_SUMMARY} and {STAGE2_CASES}")


def main() -> None:
    gt = gt_map()
    if not gt:
        raise FileNotFoundError(f"No ground truth found in {L1_DIR}")
    stage1(gt)
    stage2(gt)
    print("Note: rule-group counts are descriptive and may overlap; causal contributions require leave-one-rule-out ablations.")


if __name__ == "__main__":
    main()
