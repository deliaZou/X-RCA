"""Stage 2: evidence-weighted metric reranking using Stage 1 windows.

Stage 2 does not choose a service or declare a root cause. It only reorders
the metrics belonging to Stage A's first-ranked service and leaves the
remaining Stage A metric order intact.

Trace evidence follows the fault semantics of RCAEval (Sec. 3.2):
  * Loss  (error spans present + p95 latency rise): the root-cause indicator
    is the failed-request / error metric, so ``error`` metrics get the
    strongest weight; latency is only a shared symptom and gets a lower one.
  * Delay (no error spans + p95 latency rise): the root-cause indicator is
    the latency metric, so only latency metrics are weighted.

Resource evidence (cpu / memory / network) is independent of the Trace branch
and uses a BARO-style score: the maximum absolute anomaly-window deviation
from the baseline median, divided by the baseline IQR, plus the existing
minimum practical effect. Stage 1's windows are reused as-is. A signal counts
as evidence only if BOTH hold:
  1. deviation     : the BARO-IQR score is positive (it ranks candidates; BARO
                     does not define a fixed score cutoff);
  2. practical    : change_ratio >= 1 + MIN_RELATIVE_EFFECT.
RCAEval resource faults are stress injections, so only increases count.

Disk candidates are evaluated separately using the Stage 1 ``service_diskio``
counter: its per-second rate must exceed the baseline rate, pass a minimum
sample gate, and exceed a dataset-calibrated practical threshold. Generic
filesystem byte activity alone does not score a disk candidate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


DEFAULT_MIN_SPAN_COUNT = 20
DEFAULT_DATASET_DIR_NAME = "RE2-OB"
DISKIO_MIN_RATE_PER_SECOND = 1.0e8  # 1MB=10^6bytes --> 1.0e8=100MB
MIN_DISKIO_EFFECT_SAMPLES = 20
LOSS_LATENCY_RATIO = 1.30
DELAY_LATENCY_RATIO = 1.30

# --- resource evidence: BARO-style IQR score + minimum effect ----------------------
# BARO uses this score to rank candidates; it does not prescribe a fixed cutoff.
# Minimum practical effect: the signal must also rise by at least this fraction
# of its baseline level. A user-set floor against statistically "significant"
# but operationally negligible drift (slow gauges have a tiny baseline MAD).
# Report it as a sensitivity parameter (try 0.05 / 0.10 / 0.20).
MIN_RELATIVE_EFFECT = 0.2
# Enable the practical-effect gate; vary --min-relative-effect for sensitivity runs.
USE_MIN_RELATIVE_EFFECT = True
MIN_EFFECT_SAMPLES = 20
RESOURCE_SCORE = 3
# Optional (OFF): order tied resource candidates by change_ratio instead of SHAP.
# Tested on RE2-OB and rejected: memory-stress faults also drive cpu 36-68x
# (injected memory only 3-25x), so cross-kind change_ratio picks cpu over the true
# memory metric (fine AC@1 54/90 -> 51/90). Kept only for the ablation.
ORDER_RESOURCE_TIES_BY_CHANGE = False

KIND_SIGNAL_KEYS = {
    "cpu": ("cpu_usage",),
    "memory": ("memory_working_set_bytes", "memory_usage_bytes"),
    "network": ("sockets", "network_transmit_errors", "network_receive_errors",
                "network_transmit_drops", "network_receive_drops"),
}

_RESOURCE_METRIC_KEYS = {
    "memory_working_set_bytes": ("gauge", "memory-working-set-bytes"),
    "memory_usage_bytes": ("gauge", "memory-usage-bytes"),
    "sockets": ("gauge", "sockets"),
    "cpu_usage": ("counter", "cpu-usage-seconds-total"),
    "network_transmit_errors": ("counter", "network-transmit-errors-total"),
    "network_receive_errors": ("counter", "network-receive-errors-total"),
    "network_transmit_drops": ("counter", "network-transmit-packets-dropped-total"),
    "network_receive_drops": ("counter", "network-receive-packets-dropped-total"),
}

# Trace-branch weights (score 3 = strong, 2 = medium, 1 = weak).
LOSS_ERROR_SCORE = 3     # Loss: error metric is the root-cause indicator.
LOSS_LATENCY_SCORE = 2   # Loss: latency is a shared symptom, below error.
DELAY_LATENCY_SCORE = 3  # Delay: latency metric is the root-cause indicator.

_LEVELS = {3: "strong", 2: "medium", 1: "weak", 0: "none"}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _canonical_service(value: Any) -> str:
    return re.sub(r"service$", "", str(value or "").strip().lower())


def _metric_kind(row: Mapping[str, Any]) -> str:
    raw = str(row.get("metric") or row.get("name") or "").lower()
    raw = raw.rsplit("_", 1)[-1]
    if "latency" in raw or raw in {"loss", "packet_loss", "network_loss"}:
        return "loss_delay"
    if "error" in raw:
        return "error"
    if "disk" in raw or "filesystem" in raw or "fs_" in raw:
        return "disk"
    if "mem" in raw or "memory" in raw:
        return "memory"
    if "cpu" in raw or "processor" in raw:
        return "cpu"
    if "socket" in raw or "network" in raw or "packet" in raw:
        return "network"
    return raw


def _trace_record(evidence: Mapping[str, Any], service: str) -> Mapping[str, Any]:
    traces = evidence.get("traces") or {}
    services = traces.get("services") or {}
    key = _canonical_service(service)
    for name, record in services.items():
        if _canonical_service(name) == key:
            return record if isinstance(record, Mapping) else {}
    return {}


def _filesystem_io_anomaly(evidence: Mapping[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    resources = evidence.get("resources") or {}
    signals = resources.get("signals") or {}
    filesystem = signals.get("filesystem_io") or {}
    positive = []
    for metric_name, values in filesystem.items():
        if not isinstance(values, Mapping):
            continue
        rate = _number(values.get("anomaly_rate_per_second"))
        if rate is not None and rate > 0:
            positive.append({"metric": metric_name, "anomaly_rate_per_second": rate})
    return bool(positive), positive


def _resource_effect(evidence: Mapping[str, Any], kind: str,
                     min_relative_effect: float) -> tuple[dict[str, Any] | None, list[str]]:
    """Best signal of ``kind`` passing both gates, plus why the others did not.

    Returns (best, notes). ``best`` has the largest BARO-IQR score among passing signals;
    ``notes`` explains every signal that was missing or rejected (so a missing
    cpu_usage shows up in the evidence text instead of silently scoring 0).
    """
    effects = (evidence.get("baro_iqr_effects") or {}).get("signals") or {}
    changes = (evidence.get("resources") or {}).get("signals") or {}
    best: dict[str, Any] | None = None
    notes: list[str] = []
    for key in KIND_SIGNAL_KEYS.get(kind, ()):
        item = effects.get(key)
        if not item:
            notes.append(f"{key}: no effect-size record (the metric column is missing or the window has no samples).")
            continue
        n = int(min(_number(item.get("n_baseline")) or 0, _number(item.get("n_anomaly")) or 0))
        if n < MIN_EFFECT_SAMPLES:
            notes.append(f"{key}: insufficient samples (n={n} < {MIN_EFFECT_SAMPLES}).")
            continue
        score = _number(item.get("baro_iqr_score"))
        if score is None:
            notes.append(f"{key}: BARO-IQR score is undefined because baseline IQR is zero or sample data is insufficient.")
            continue
        ratio = _number((changes.get(key) or {}).get("change_ratio"))
        if score <= 0:
            notes.append(f"{key}: the anomaly window did not deviate from the baseline median.")
            continue
        if USE_MIN_RELATIVE_EFFECT and (ratio is None or ratio < 1.0 + min_relative_effect):
            shown = "NA" if ratio is None else f"{ratio:.3f}"
            notes.append(f"{key}: BARO-IQR score={score:.2f}, but change_ratio={shown} is below "
                         f"{1.0 + min_relative_effect:.2f}; the minimum practical effect was not met.")
            continue
        if best is None or score > best["baro_iqr_score"]:
            best = {"signal": key, "baro_iqr_score": score, "change_ratio": ratio,
                    "baseline_median": item.get("baseline_median"),
                    "baseline_iqr": item.get("baseline_iqr")}
    return best, notes


def _percentile(values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile, matching the common NumPy default."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _baro_iqr_evidence(stage1: Mapping[str, Any], dataset_dir: Path) -> dict[str, Any]:
    """Compute BARO-style pointwise IQR scores using Stage 1's exact windows."""
    stage_input = stage1.get("stage_b_input") or {}
    evidence = stage_input.get("evidence") or {}
    baseline, anomaly = evidence.get("baseline_window"), evidence.get("anomaly_window")
    if not _valid_window(baseline) or not _valid_window(anomaly):
        return {"available": False, "reason": "Stage 1 windows are missing or invalid."}
    case_id = str(stage1.get("case_id") or "")
    match = re.match(
        r"^(?P<service>.+)_(?P<fault>cpu|delay|disk|loss|mem|socket)_(?P<run>\d+)$",
        case_id, re.IGNORECASE,
    )
    service = str(stage_input.get("service") or "").strip()
    if not match or not service:
        return {"available": False, "reason": "Cannot resolve Stage 1 case_id/service."}
    case_dir = dataset_dir / f"{match.group('service')}_{match.group('fault').lower()}" / match.group("run")
    metrics_path = case_dir / "metrics.csv"
    if not metrics_path.is_file():
        return {"available": False, "reason": f"Missing metric data: {metrics_path}"}
    try:
        from .case_evidence import _read_csv, _selected_values
        from .effect_size import _rates
    except ImportError:  # direct execution
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from src.Layer2.case_evidence import _read_csv, _selected_values
        from src.Layer2.effect_size import _rates

    rows = _read_csv(metrics_path)
    if not rows:
        return {"available": False, "reason": f"No metric samples in {metrics_path}"}
    prefix = f"{service}_container-"
    signals: dict[str, Any] = {}
    for name, (series_kind, suffix) in _RESOURCE_METRIC_KEYS.items():
        key = prefix + suffix
        if key not in rows[0]:
            continue
        before_values = _selected_values(rows, key, float(baseline[0]), float(baseline[1]))
        anomaly_values = _selected_values(rows, key, float(anomaly[0]), float(anomaly[1]))
        if series_kind == "counter":
            before = _rates(before_values)
            during = _rates(anomaly_values)
        else:
            before = [value for _, value in before_values]
            during = [value for _, value in anomaly_values]
        if not before or not during:
            continue
        baseline_median = _percentile(before, 0.5)
        baseline_iqr = _percentile(before, 0.75) - _percentile(before, 0.25)
        if baseline_iqr <= 0:
            baro_score = None
        else:
            baro_score = max(abs(value - baseline_median) / baseline_iqr for value in during)
        signals[name] = {
            "n_baseline": len(before), "n_anomaly": len(during),
            "baseline_median": baseline_median, "baseline_iqr": baseline_iqr,
            "baro_iqr_score": baro_score,
        }
    return {"available": True, "method": "max(abs(anomaly - baseline_median) / baseline_IQR)",
            "signals": signals}


def _counter_rate_samples(values: list[tuple[float, float]]) -> list[float]:
    """Expand cumulative-counter increments into per-interval rates."""
    if len(values) < 2:
        return []
    rates: list[float] = []
    pending = 0
    last_t, last_v = values[0]
    changed = False
    for t, value in values[1:]:
        if t <= last_t:
            continue
        pending += 1
        if value != last_v:
            changed = True
            increase = value - last_v if value >= last_v else value
            rates.extend([increase / (t - last_t)] * pending)
            pending = 0
            last_t, last_v = t, value
    if not changed:
        return [0.0] * pending
    return rates


def _diskio_evidence(stage1: Mapping[str, Any], dataset_dir: Path,
                     min_rate_per_second: float = DISKIO_MIN_RATE_PER_SECOND) -> dict[str, Any]:
    """Measure the target service diskio counter in Stage 1's exact windows."""
    stage_input = stage1.get("stage_b_input") or {}
    evidence = stage_input.get("evidence") or {}
    baseline, anomaly = evidence.get("baseline_window"), evidence.get("anomaly_window")
    if not _valid_window(baseline) or not _valid_window(anomaly):
        return {"available": False, "reason": "Stage 1 windows are missing or invalid."}
    case_id = str(stage1.get("case_id") or "")
    match = re.match(
        r"^(?P<service>.+)_(?P<fault>cpu|delay|disk|loss|mem|socket)_(?P<run>\d+)$",
        case_id, re.IGNORECASE,
    )
    service = str(stage_input.get("service") or "").strip()
    if not match or not service:
        return {"available": False, "reason": "Cannot resolve Stage 1 case_id/service."}
    case_dir = dataset_dir / f"{match.group('service')}_{match.group('fault').lower()}" / match.group("run")
    metrics_path = case_dir / "simple_metrics.csv"
    if not metrics_path.is_file():
        return {"available": False, "reason": f"Missing diskio data: {metrics_path}"}

    key = f"{service}_diskio"
    values: list[tuple[float, float]] = []
    last_value = 0.0
    has_metric_value = False
    with metrics_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = _number(row.get("time"))
            if timestamp is None:
                continue
            value = _number(row.get(key))
            if value is not None:
                last_value = value
                has_metric_value = True
            # Match Stage 1 preprocessing: forward-fill, then fill leading
            # missing values with zero before its anomaly-window analysis.
            values.append((timestamp, last_value))
    values.sort(key=lambda item: item[0])
    if not values or not has_metric_value:
        return {"available": False, "signal": key, "reason": "No valid diskio samples."}

    # Use the same inclusive interval selection as Stage 1 metric evidence.
    before = [(t, v) for t, v in values if baseline[0] <= t <= baseline[1]]
    during = [(t, v) for t, v in values if anomaly[0] <= t <= anomaly[1]]
    before_rates, during_rates = _counter_rate_samples(before), _counter_rate_samples(during)

    def median(items: list[float]) -> float | None:
        if not items:
            return None
        ordered = sorted(items)
        middle = len(ordered) // 2
        return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2

    baseline_rate, anomaly_rate = median(before_rates), median(during_rates)
    enough = min(len(before_rates), len(during_rates)) >= MIN_DISKIO_EFFECT_SAMPLES
    increased = baseline_rate is not None and anomaly_rate is not None and anomaly_rate > baseline_rate
    strong = bool(enough and increased and anomaly_rate >= min_rate_per_second)
    return {
        "available": True, "signal": key,
        "n_baseline": len(before_rates), "n_anomaly": len(during_rates),
        "baseline_median_rate_per_second": baseline_rate,
        "anomaly_median_rate_per_second": anomaly_rate,
        "min_anomaly_rate_per_second": min_rate_per_second,
        "increased_over_baseline": increased,
        "strong_diskio_evidence": strong,
        "reason": ("diskio rate rose above baseline and exceeded the practical threshold."
                   if strong else "diskio signal did not meet sample, increase, and magnitude gates."),
    }


def _loss_triggered(spans_sufficient: bool, has_error_spans: bool,
                    latency_ratio: float | None) -> bool:
    return bool(spans_sufficient and has_error_spans and latency_ratio is not None
                and latency_ratio >= LOSS_LATENCY_RATIO)


def _delay_triggered(spans_sufficient: bool, has_error_spans: bool,
                     latency_ratio: float | None) -> bool:
    return bool(spans_sufficient and not has_error_spans and latency_ratio is not None
                and latency_ratio >= DELAY_LATENCY_RATIO)


def _weight_for_metric(
    row: Mapping[str, Any],
    *,
    trace: Mapping[str, Any],
    latency_ratio: float | None,
    has_error_spans: bool,
    spans_sufficient: bool,
    disk_anomaly: bool,
    disk_signals: list[dict[str, Any]],
    evidence: Mapping[str, Any],
    min_relative_effect: float,
) -> dict[str, Any]:
    kind = _metric_kind(row)
    score = 0
    reasons: list[str] = []
    effect_iqr: float | None = None
    effect_ratio: float | None = None

    if _loss_triggered(spans_sufficient, has_error_spans, latency_ratio):
        # Loss: the failed-request / error metric is the root-cause indicator.
        if kind == "error":
            score = LOSS_ERROR_SCORE
            reasons.append("Loss: trace errors were observed in the fault window and p95 latency met the increase threshold; "
                           "error metrics are treated as the root-cause indicators for Loss.")
        elif kind == "loss_delay":
            score = LOSS_LATENCY_SCORE
            reasons.append("Loss: increased latency is treated as a shared symptom and receives less weight than error metrics.")
    elif _delay_triggered(spans_sufficient, has_error_spans, latency_ratio):
        # Delay: only the latency metric is the root-cause indicator.
        if kind == "loss_delay":
            score = DELAY_LATENCY_SCORE
            reasons.append("Delay: no trace errors were observed in the fault window and p95 latency met the increase threshold; "
                           "latency metrics are treated as the root-cause indicators for Delay.")

    if kind == "disk":
        # Diskio is evaluated independently; generic filesystem byte activity
        # is not used as a substitute for the dataset's diskio indicator.
        diskio = evidence.get("diskio_signal") or {}
        if diskio.get("strong_diskio_evidence"):
            score = 3
            reasons.append(
                f"{diskio.get('signal')}: the fault-window median rate was "
                f"{diskio.get('anomaly_median_rate_per_second'):.3g}/s, above the baseline median of "
                f"{diskio.get('baseline_median_rate_per_second'):.3g}/s, and it met the separate disk threshold."
            )
        else:
            score = 0
            reasons.append(diskio.get("reason", "No Stage 1 disk I/O evidence was available; no additional weight was assigned."))
    elif kind in {"cpu", "memory", "network"}:
        effect, notes = _resource_effect(evidence, kind, min_relative_effect)
        if effect is not None:
            effect_iqr = effect["baro_iqr_score"]
            effect_ratio = effect["change_ratio"]
            score = max(score, RESOURCE_SCORE)
            if USE_MIN_RELATIVE_EFFECT:
                reasons.append(f"Signal {effect['signal']}: BARO-IQR score={effect_iqr:.2f}; "
                               f"change_ratio={effect_ratio:.3f} met the minimum threshold of "
                               f"{1.0 + min_relative_effect:.2f}, indicating a fault-window deviation with a practically meaningful increase.")
            else:
                shown_ratio = "NA" if effect_ratio is None else f"{effect_ratio:.3f}"
                reasons.append(f"Signal {effect['signal']}: BARO-IQR score={effect_iqr:.2f}; "
                               f"change_ratio={shown_ratio} (the minimum-effect gate is disabled).")
        else:
            reasons.extend(notes)

    return {"weight": _LEVELS[score], "weight_score": score, "evidence": reasons,
            "effect_iqr": effect_iqr, "effect_ratio": effect_ratio}


def _order_resource_ties(items: list[dict[str, Any]], order_by_change: bool = False) -> list[dict[str, Any]]:
    """Within each weight tier, rank resource candidates by their BARO-IQR score.

    Only the slots already occupied by resource candidates (with an IQR score)
    are permuted; every other candidate keeps its position. Equal IQR scores
    preserve Stage A order unless the optional change-ratio tie break is enabled.
    """
    result = list(items)
    tiers: dict[int, list[int]] = {}
    for index, item in enumerate(result):
        if item.get("stage_b_effect_iqr") is not None:
            tiers.setdefault(item["stage_b_weight_score"], []).append(index)
    for slots in tiers.values():
        ordered = sorted(
            (result[i] for i in slots),
            key=lambda it: (-(_number(it.get("stage_b_effect_iqr")) or 0.0),
                            -(_number(it.get("stage_b_change_ratio")) or 0.0)
                            if order_by_change else 0.0),
        )
        for slot, item in zip(slots, ordered):
            result[slot] = item
    return result


def _valid_window(value: Any) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and _number(value[0]) is not None and _number(value[1]) is not None
            and _number(value[0]) <= _number(value[1]))


def rerank_stage_b(stage_a: Mapping[str, Any], min_span_count: int = DEFAULT_MIN_SPAN_COUNT,
                   min_relative_effect: float = MIN_RELATIVE_EFFECT,
                   order_ties_by_change: bool = ORDER_RESOURCE_TIES_BY_CHANGE,
                   dataset_dir: Path | str | None = None,
                   diskio_min_rate_per_second: float = DISKIO_MIN_RATE_PER_SECOND) -> dict[str, Any]:
    """Return a Stage B result for a single Stage A result object."""
    result = dict(stage_a)
    stage_input = stage_a.get("stage_b_input") or {}
    metrics = [dict(item) for item in stage_a.get("ranked_metrics", [])]
    service = stage_input.get("service")
    service_key = _canonical_service(service)
    target_metrics = [item for item in metrics
                      if _canonical_service(item.get("service")) == service_key]

    if not stage_input.get("should_run") or not service or len(target_metrics) <= 1:
        result["stage_b"] = {
            "ran": False,
            "reason": "Stage A top service has at most one metric or should_run is false.",
            "min_span_count": min_span_count,
        }
        result["ranked_metrics"] = metrics
        return result

    evidence = stage_input.get("evidence") or {}
    # Stage 1 supplies the exact windows used to build this evidence. Stage 2
    # consumes them as-is and never derives a new baseline/anomaly interval.
    baseline_window = evidence.get("baseline_window")
    anomaly_window = evidence.get("anomaly_window")
    if not _valid_window(baseline_window) or not _valid_window(anomaly_window):
        raise ValueError(
            "Stage 1 evidence must include valid baseline_window and anomaly_window; "
            "Stage 2 will not construct replacement windows."
        )
    if dataset_dir is None:
        dataset_dir = Path(__file__).resolve().parents[2] / "Dataset" / "RCAEval_ds" / DEFAULT_DATASET_DIR_NAME
    diskio_signal = _diskio_evidence(
        stage_a, Path(dataset_dir), min_rate_per_second=diskio_min_rate_per_second
    )
    scoring_evidence = dict(evidence)
    scoring_evidence["diskio_signal"] = diskio_signal
    scoring_evidence["baro_iqr_effects"] = _baro_iqr_evidence(stage_a, Path(dataset_dir))
    trace = _trace_record(evidence, service)
    baseline_spans = int(_number(trace.get("baseline_spans")) or 0)
    anomaly_spans = int(_number(trace.get("anomaly_spans")) or 0)
    spans_sufficient = baseline_spans >= min_span_count and anomaly_spans >= min_span_count
    baseline_errors = int(_number(trace.get("baseline_error_spans")) or 0)
    anomaly_errors = int(_number(trace.get("anomaly_error_spans")) or 0)
    latency_ratio = _number(trace.get("p95_change_ratio"))
    has_error_spans = anomaly_errors > 0
    disk_anomaly, disk_signals = _filesystem_io_anomaly(evidence)

    annotated = []
    for stage_rank, item in enumerate(target_metrics):
        weight = _weight_for_metric(
            item, trace=trace, latency_ratio=latency_ratio,
            has_error_spans=has_error_spans, spans_sufficient=spans_sufficient,
            disk_anomaly=disk_anomaly, disk_signals=disk_signals, evidence=scoring_evidence,
            min_relative_effect=min_relative_effect,
        )
        annotated.append((stage_rank, {**item, "stage_b_weight": weight["weight"],
                                        "stage_b_weight_score": weight["weight_score"],
                                        "stage_b_evidence": weight["evidence"],
                                        "stage_b_effect_iqr": weight.get("effect_iqr"),
                                        "stage_b_change_ratio": weight.get("effect_ratio")}))

    # Sort: weight tier, then Stage A order, then SHAP (same as before).
    annotated.sort(key=lambda pair: (-pair[1]["stage_b_weight_score"],
                                     pair[0],
                                     -(_number(pair[1].get("shap")) or 0.0)))
    reranked_service_metrics = [item for _, item in annotated]
    reranked_service_metrics = _order_resource_ties(
        reranked_service_metrics, order_by_change=order_ties_by_change
    )
    metric_iter = iter(reranked_service_metrics)
    reordered = [next(metric_iter) if _canonical_service(item.get("service")) == service_key else item
                 for item in metrics]
    for rank, item in enumerate(reordered, 1):
        item["rank"] = rank

    result["ranked_metrics"] = reordered
    result["stage_b"] = {
        "ran": True,
        "service": service,
        "baseline_window": list(baseline_window),
        "anomaly_window": list(anomaly_window),
        "min_span_count": min_span_count,
        "trace_evidence_sufficient": spans_sufficient,
        "trace_counts": {"baseline_spans": baseline_spans, "anomaly_spans": anomaly_spans,
                         "baseline_error_spans": baseline_errors,
                         "anomaly_error_spans": anomaly_errors},
        "latency_p95_change_ratio": latency_ratio,
        "loss_rule_triggered": _loss_triggered(spans_sufficient, has_error_spans, latency_ratio),
        "delay_rule_triggered": _delay_triggered(spans_sufficient, has_error_spans, latency_ratio),
        "disk_filesystem_io_anomaly": disk_anomaly,
        "disk_filesystem_io_signals": disk_signals,
        "diskio_signal": diskio_signal,
        "resource_effect_available": bool((evidence.get("resource_effects") or {}).get("available")),
        "baro_iqr_effects_available": bool(scoring_evidence["baro_iqr_effects"].get("available")),
        "baro_iqr_effects": scoring_evidence["baro_iqr_effects"],
        "order_resource_ties_by_change": order_ties_by_change,
        "min_relative_effect": min_relative_effect,
        "minimum_effect_gate_enabled": USE_MIN_RELATIVE_EFFECT,
        "ranking": [item.get("name") for item in reranked_service_metrics],
    }
    return result


def main() -> int:
    """Run one Stage A JSON or every Stage A JSON in a folder."""
    project_root = Path(__file__).resolve().parents[2]
    default_in = project_root / "Dataset" / "RCAEval_ds" / "RE2-OB_layer2_stageA_output"
    default_out = project_root / "Dataset" / "RCAEval_ds" / "RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.2"
    default_dataset = project_root / "Dataset" / "RCAEval_ds" / DEFAULT_DATASET_DIR_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_in, help="Stage A JSON file or folder")
    parser.add_argument("--output", type=Path, default=default_out)
    parser.add_argument("--dataset-dir", type=Path, default=default_dataset,
                        help="RCAEval case directory containing metrics.csv and simple_metrics.csv")
    parser.add_argument("--min-relative-effect", type=float, default=MIN_RELATIVE_EFFECT,
                        help="minimum fractional rise over baseline (0.10 = +10%%)")
    parser.add_argument("--diskio-min-rate-per-second", type=float,
                        default=DISKIO_MIN_RATE_PER_SECOND,
                        help="minimum fault-window median disk I/O rate in bytes/second")
    parser.add_argument("--tie-order", action="store_true",
                        help="ablation: order tied resource candidates by change_ratio")
    args = parser.parse_args()

    stage_a_input, output_dir = args.input, args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    if stage_a_input.is_file():
        input_paths = [stage_a_input]
    elif stage_a_input.is_dir():
        input_paths = sorted(stage_a_input.glob("*_stage_a.json"))
    else:
        raise FileNotFoundError(f"Stage A 输入路径不存在：{stage_a_input}")
    if not input_paths:
        raise FileNotFoundError(f"没有找到 Stage A JSON：{stage_a_input}")

    failures = []
    for index, input_path in enumerate(input_paths, 1):
        try:
            stage_a = json.loads(input_path.read_text(encoding="utf-8"))
            result = rerank_stage_b(stage_a, min_relative_effect=args.min_relative_effect,
                                    order_ties_by_change=args.tie_order,
                                    dataset_dir=args.dataset_dir,
                                    diskio_min_rate_per_second=args.diskio_min_rate_per_second)
            output_path = output_dir / input_path.name.replace("_stage_a.json", "_stage_b.json")
            output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
            stage_b = result.get("stage_b", {})
            top = (result.get("ranked_metrics") or [{}])[0].get("name")
            print(f"[{index}/{len(input_paths)}] {input_path.name}: ran={stage_b.get('ran')}, top_metric={top}")
        except Exception as exc:
            failures.append({"file": input_path.name, "error": str(exc)})
            print(f"[ERROR] {input_path.name}: {exc}")

    if failures:
        (output_dir / "stage_b_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
