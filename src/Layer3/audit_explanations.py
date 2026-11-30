"""Deterministic audit of saved simple-explanation reports (no LLM call, no RAGAS).

Checks per case
  generation   : explanation_source == "llm" and non-empty root_cause_explanation
  citations    : every [E#] / [S#] / [K#] marker (single, "[E3]-[E5]" ranges, "[E1, E2]" lists)
                 must point to an available item in retrieved_context
  structure    : (a) 2-3 paragraphs, (b) mentions the top-ranked candidate by full name,
                 (c) acknowledges uncertainty (keyword heuristic)
  extras       : unknown candidate names (service_metric tokens not in the ranking),
                 share of provided items never cited, per-case citation counts

The structure checks (b) and (c) are rule-based approximations, not semantic judgements.

From the repository root:
    python -m src.rag_llm.audit_explanations --report <reports.json>
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MARKER_RE = re.compile(r"\[((?:[ESK]\d+)(?:\s*[,;]\s*[ESK]?\d+)*)\]|"
                       r"\[([ESK])(\d+)\]\s*[\u2013\u2014-]\s*\[?([ESK])?(\d+)\]?")
SINGLE_RE = re.compile(r"\[([ESK])(\d+)\]")
LIST_RE = re.compile(r"\[([ESK]\d+(?:\s*[,;]\s*[ESK]?\d+)+)\]")
# Accept both compact ranges (for example, ``[K2–K4]``) and ranges with
# individually bracketed endpoints (for example, ``[K2]-[K4]``).
RANGE_RE = re.compile(r"\[([ESK])(\d+)\]?\s*[\u2013\u2014-]\s*\[?([ESK])?(\d+)\]")
NAME_RE = re.compile(r"\b([a-z]+(?:service)?|redis|frontend)_(cpu|mem|diskio|socket|latency|workload|error)\b")
UNCERTAINTY_RE = re.compile(
    r"cannot (?:prove|establish|be compared|distinguish|decide|confirm|validate)|can ?not|"
    r"not (?:a )?(?:causal|proof|establish|confirm)|does not (?:establish|confirm|prove)|"
    r"no (?:stage b|service-level|evidence)|uncertain|unclear|may be|could be|plausible|"
    r"insufficient|not enough|cannot be", re.I)


def extract_citations(text: str) -> list[tuple[str, int]]:
    """All cited (kind, index) pairs, with ranges and lists expanded, in order of appearance."""
    found: list[tuple[int, str, int]] = []
    for m in RANGE_RE.finditer(text):
        kind, lo, kind2, hi = m.group(1), int(m.group(2)), m.group(3) or m.group(1), int(m.group(4))
        if kind2 != kind or hi < lo:
            found.append((m.start(), kind, lo))
            continue
        found += [(m.start(), kind, i) for i in range(lo, hi + 1)]
    spans = [m.span() for m in RANGE_RE.finditer(text)]
    for m in LIST_RE.finditer(text):
        kind = m.group(1)[0]
        for part in re.split(r"\s*[,;]\s*", m.group(1)):
            letter = part[0] if part[0] in "ESK" else kind
            found.append((m.start(), letter, int(re.sub(r"\D", "", part))))
            kind = letter
        spans.append(m.span())
    for m in SINGLE_RE.finditer(text):
        if any(s <= m.start() < e for s, e in spans):
            continue
        found.append((m.start(), m.group(1), int(m.group(2))))
    found.sort()
    return [(k, i) for _, k, i in found]


def audit_report(report: dict[str, Any]) -> dict[str, Any]:
    src = report.get("source_xai_report") or {}
    case_id = src.get("case_id") or "unknown"
    text = (report.get("root_cause_explanation") or "").strip()
    ctx = report.get("retrieved_context") or {}
    available = {"E": len(ctx.get("evidence") or []),
                 "S": len(ctx.get("service_ranking") or []),
                 "K": len(ctx.get("knowledge") or [])}
    row: dict[str, Any] = {"case_id": case_id,
                           "generation_ok": report.get("explanation_source") == "llm" and bool(text)}
    if not row["generation_ok"]:
        row["error"] = report.get("error") or "no successful LLM response"
        return row

    cites = extract_citations(text)
    invalid = [f"{k}{i}" for k, i in cites if not 1 <= i <= available[k]]
    cited = {(k, i) for k, i in cites if 1 <= i <= available[k]}
    provided = sum(available.values())
    row.update({
        "n_citations": len(cites),
        "n_invalid_citations": len(invalid),
        "invalid_citations": sorted(set(invalid)),
        "citation_valid": bool(cites) and not invalid,
        "uncited_share": round(1 - len(cited) / provided, 4) if provided else None,
        "uncited_knowledge": [i for i in range(1, available["K"] + 1) if ("K", i) not in cited],
    })

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    top = report.get("root_cause") or ((report.get("root_cause_ranking") or [{}])[0].get("name"))
    allowed = {str(c.get("name", "")).lower() for c in report.get("root_cause_ranking") or []}
    unknown = sorted({f"{a}_{b}" for a, b in NAME_RE.findall(text.lower())} - allowed)
    low = text.lower()
    top_service, _, top_metric = str(top or "").lower().rpartition("_")
    metric_words = {"mem": r"mem(?:ory)?", "diskio": r"disk", "cpu": r"cpu", "socket": r"socket",
                    "latency": r"latenc", "workload": r"workload", "error": r"error"}
    strict = bool(top) and str(top).lower() in low
    loose = strict or (bool(top_service) and top_service in low
                       and bool(re.search(metric_words.get(top_metric, re.escape(top_metric)), low)))
    cites_top1 = ("E", 1) in cited
    row.update({
        "n_paragraphs": len(paragraphs),
        "format_ok": 2 <= len(paragraphs) <= 3,
        "mentions_top1_strict": strict,
        "mentions_top1_loose": loose,
        "cites_top1_evidence": cites_top1,
        "mentions_top1": cites_top1 or loose,
        "acknowledges_uncertainty": bool(UNCERTAINTY_RE.search(text)),
        "unknown_candidate_names": unknown,
    })
    row["structure_ok"] = row["format_ok"] and row["mentions_top1"] and row["acknowledges_uncertainty"]
    row["all_checks_ok"] = row["citation_valid"] and row["structure_ok"] and not unknown
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = [r for r in rows if r["generation_ok"]]

    def rate(key: str) -> float | None:
        return round(sum(bool(r[key]) for r in ok) / len(ok), 4) if ok else None

    all_cites = sum(r["n_citations"] for r in ok)
    bad_cites = sum(r["n_invalid_citations"] for r in ok)
    uncited = [r["uncited_share"] for r in ok if r.get("uncited_share") is not None]
    return {
        "n_reports": n, "n_generated": len(ok), "generation_success_rate": round(len(ok) / n, 4) if n else None,
        "citation_valid_rate": rate("citation_valid"),
        "citation_marker_validity": round(1 - bad_cites / all_cites, 4) if all_cites else None,
        "n_citation_markers": all_cites, "n_invalid_markers": bad_cites,
        "format_ok_rate": rate("format_ok"), "mentions_top1_rate": rate("mentions_top1"),
        "mentions_top1_strict_rate": rate("mentions_top1_strict"),
        "mentions_top1_loose_rate": rate("mentions_top1_loose"),
        "cites_top1_evidence_rate": rate("cites_top1_evidence"),
        "acknowledges_uncertainty_rate": rate("acknowledges_uncertainty"),
        "structure_ok_rate": rate("structure_ok"),
        "unknown_name_cases": sum(bool(r["unknown_candidate_names"]) for r in ok),
        "all_checks_ok_rate": rate("all_checks_ok"),
        "mean_uncited_share": round(statistics.mean(uncited), 4) if uncited else None,
        "median_uncited_share": round(statistics.median(uncited), 4) if uncited else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # parser.add_argument("--report", type=Path, required=True, help="saved *_simple_explain_reports.json")
    # parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    args.report = r"D:\projects\X-RCA\Dataset\Rag-LLM_output\explain\20261130_191933_simple_explain_reports.json"
    args.output = r"D:\projects\X-RCA\Dataset\Rag-LLM_output\explain"

    # reports = json.loads(args.report.read_text(encoding="utf-8"))
    with open(args.report, encoding="utf-8") as f:
        reports = json.load(f)
    if not isinstance(reports, list):
        parser.error("report JSON must contain a list")
    rows = [audit_report(r) for r in reports]
    summary = summarize(rows)
    out = Path(args.output) / args.report.replace("_simple_explain_reports.json", "_audit.json")  # 按实际输出文件名修改
    # out = args.output or args.report.with_name(
    #     args.report.replace("_simple_explain_reports.json", "_audit.json"))
    out.write_text(json.dumps({
        "audited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_report": str(Path(args.report).resolve()),
        "notes": ["Format, top-1 mention and uncertainty checks are rule-based approximations.",
                  "These checks measure traceability and structure, not causal correctness."],
        "summary": summary, "per_case": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    for key, value in summary.items():
        print(f"  {key}: {value}")
    for r in rows:
        if not r["generation_ok"]:
            print(f"  failed generation: {r['case_id']}: {r['error']}")
        elif not r["all_checks_ok"]:
            flags = [k for k in ("citation_valid", "format_ok", "mentions_top1", "acknowledges_uncertainty") if not r[k]]
            print(f"  check failed: {r['case_id']}: {flags or ''} {r['unknown_candidate_names'] or ''}")
    print(f"Saved audit to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
