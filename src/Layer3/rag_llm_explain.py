"""Small, auditable RAG-LLM explanation experiment.

This script keeps the Stage A/B ranking fixed, retrieves explanation knowledge,
sends the complete prompt to the LLM, and saves the retrieval context, prompt,
and raw answer. It deliberately has no output-schema validation, retries, or
template fallback so the experiment exposes what retrieval and generation did.

From the repository root:
    python -m src.rag_llm.rag_llm_explain_simple_1031 \
        --stage-b src/rag_llm/stageB_output_1015_z --limit 3

This version uses the same Chroma playbook collection and processed topology as
``rag_llm_layer.py``. Playbooks are retrieved by the repository's BM25 retriever.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.knowledge_base.retriever import COLLECTION_NAME, EMBED_MODEL, KnowledgeBase, get_chroma_path
    import chromadb
    from .l3_config import load_l3_config
except ImportError:  # direct script execution from src/rag_llm
    from knowledge_base.retriever import COLLECTION_NAME, EMBED_MODEL, KnowledgeBase, get_chroma_path
    import chromadb
    from l3_config import load_l3_config


SYSTEM_PROMPT = """You explain a microservice root-cause candidate ranking produced by the existing RCA pipeline. Do not change or recompute any ranking.

Interpret the evidence according to its source:
- L1 uses PCC and KernelSHAP to produce the Top-5 metric candidates. SHAP indicates attribution to the model's anomaly score; it is not causal proof.
- L2 Stage A ranks only services represented in the L1 Top-5 metrics. Its service-rule priority is E > M > coverage: E uses a candidate service's own TraceService/Export client span when its fault-to-baseline duration ratio is at least 30; M uses a non-frontend candidate target called slowly by at least two distinct non-frontend callers, with each qualifying ratio at least 10; otherwise, topology-based coverage among the Top-5 candidates is used. The supplied evidence may show which rule fired and its support. These are ranking rules, not proof of causation.
- L2 Stage B reorders metrics only within Stage A's top-ranked service; it does not create a new global service ranking. Its Loss trace rule requires at least 20 spans in both baseline and fault windows, at least one fault-window error span, and a p95 fault-to-baseline ratio of at least 1.30. It gives error metrics stronger weight than latency metrics, which are treated as a shared symptom. Its Delay trace rule requires the same span minimum, no fault-window error spans, and a p95 ratio of at least 1.30; it gives latency metrics stronger weight. If trace evidence is insufficient or a rule did not fire, do not imply that it did.
- Stage B's disk rule uses the target service's disk I/O counter: the fault-window median rate must exceed baseline, both windows must contain at least 20 rate samples, and the fault-window rate must meet the configured practical threshold (100 MB/s by default). Generic filesystem byte activity alone does not satisfy this rule.
- For CPU, memory, and socket/resource evidence, BARO-IQR is the maximum pointwise absolute deviation from the baseline median divided by the baseline IQR over the fault window. The default minimum-effect gate also requires at least a 20% increase over baseline. Treat this as evidence used by the ranking procedure, not as causal proof; a larger score alone does not establish a root cause.
- Retrieved knowledge provides general mechanisms or diagnostic guidance. It may help interpret observations, but it cannot by itself prove the cause of this incident.

Explain rather than repeat the candidate table. Select the most informative observations and, only when the retrieved material is relevant, connect each observation to a specific mechanism in the knowledge and state what that mechanism supports in this case. If the retrieved knowledge does not explain an observation, say so; do not fill the gap with generic assumptions. Distinguish observed facts, algorithmic rankings, and general domain knowledge. If the evidence cannot distinguish between multiple significant candidates, state that uncertainty.

Do not invent service dependencies, errors, timeouts, or temporal order. Write the explanation in concise English in 2–3 paragraphs. Cite metric/case observations as [E#], Stage A service-ranking evidence as [S#], and retrieved knowledge as [K#]."""


def load_stage_b(path: str | Path) -> list[dict[str, Any]]:
    """Load one Stage B JSON file or sorted ``*_stage_b.json`` files in a directory."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*_stage_b.json"))
    if not files:
        raise FileNotFoundError(f"no Stage B JSON found at {path}")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def make_user_prompt(ctx: Mapping[str, Any]) -> str:
    lines = ["This is a fixed Stage A/B case. Do not change the supplied rankings.", ""]
    lines.append("## Stage A service ranking and evidence")
    if ctx.get("service_ranking"):
        lines.extend(f"[S{i}] {text}" for i, text in enumerate(ctx["service_ranking"], 1))
    else:
        lines.append("(No Stage A service ranking was provided.)")
    lines += ["", "## Metric candidates and case evidence"]
    lines.extend(f"[E{i}] {text}" for i, text in enumerate(ctx["evidence"], 1))
    lines += ["", "## Retrieved playbook knowledge"]
    if ctx["knowledge"]:
        lines.extend(f"[K{i}] {doc['text']}" for i, doc in enumerate(ctx["knowledge"], 1))
    else:
        lines.append("(No playbook knowledge was retrieved.)")
    lines += ["", "## Service topology", ctx["topology"] or "(No topology information was retrieved.)"]
    return "\n".join(lines)


def _stage_evidence_in_english(text: str) -> str:
    """Translate Stage B's program-generated evidence notes for the English prompt."""
    text = re.sub(
        r"信号 (.+?)：robust z=([\d.]+) ≥ ([\d.]+)，change_ratio=([\d.]+) ≥ ([\d.]+)，显著且达最小效应。",
        r"Signal \1: robust z=\2 (threshold \3), change_ratio=\4 (threshold \5); both significance and minimum-effect thresholds passed.",
        text,
    )
    text = re.sub(
        r"(.+?)：robust z=([\d.]+) < ([\d.]+)（未达显著或方向为下降）。",
        r"\1: robust z=\2 is below the threshold \3 (not significant or the direction is downward).",
        text,
    )
    text = re.sub(
        r"(.+?)：robust z=([\d.]+) 达标，但 change_ratio=(NA|[\d.]+) < ([\d.]+)，未达最小效应。",
        r"\1: robust z=\2 passed, but change_ratio=\3 is below \4; the minimum-effect threshold was not met.",
        text,
    )
    text = re.sub(r"(.+?)：无效应量记录（缺列或窗口内无样本）。",
                  r"\1: no effect-size record (the column is missing or there are no samples in the window).", text)
    text = re.sub(r"(.+?)：样本不足 \(n=(\d+) < (\d+)\)。",
                  r"\1: insufficient samples (n=\2 < \3).", text)
    text = re.sub(r"(.+?)：基线无波动，robust z 不可定义。",
                  r"\1: the baseline has no variation, so robust z is undefined.", text)
    translations = {
        "Loss：故障窗存在 Trace error 且 p95 延迟上升达到阈值，error 类指标为 Loss 的根因指标。":
            "Loss: trace errors were observed in the anomaly window and p95 latency crossed its threshold; error metrics are treated as the Loss root-cause indicators.",
        "Loss：延迟上升是共有症状，权重低于 error 类指标。":
            "Loss: increased latency is treated as a shared symptom and receives less weight than error metrics.",
        "Delay：故障窗无 Trace error 且 p95 延迟上升达到阈值，延迟指标为 Delay 的根因指标。":
            "Delay: no trace errors were observed in the anomaly window and p95 latency crossed its threshold; latency metrics are treated as the Delay root-cause indicators.",
        "故障窗至少一个 filesystem I/O anomaly rate 大于 0。":
            "At least one filesystem I/O anomaly rate was greater than zero in the anomaly window.",
        "未观测到 filesystem I/O；disk/diskio 候选不加权。":
            "No filesystem I/O was observed; disk/diskio candidates receive no additional weight.",
    }
    return translations.get(text, text)


def build_context(stage_output: Mapping[str, Any], kb: KnowledgeBase, top_n: int) -> dict[str, Any]:
    metrics = sorted(stage_output.get("ranked_metrics", []), key=lambda c: c.get("rank", 999))
    services = sorted(stage_output.get("ranked_services", []), key=lambda c: c.get("rank", 999))
    chain = [c["name"] for c in metrics if c.get("name")]
    stage_b = stage_output.get("stage_b") or {}
    loss_triggered = bool(stage_b.get("loss_rule_triggered"))
    delay_triggered = bool(stage_b.get("delay_rule_triggered"))
    preferred_fault_types: list[str] = []
    if loss_triggered and not delay_triggered:
        preferred_fault_types = ["Loss"]
    elif delay_triggered and not loss_triggered:
        preferred_fault_types = ["Delay"]
    retrieved = kb.retrieve_by_type(
        chain,
        top_k_each=top_n,
        current_case_id=stage_output.get("case_id"),
        preferred_fault_types=preferred_fault_types,
    )
    evidence = []
    for c in metrics:
        direction = {"up": "increased", "down": "decreased"}.get(c.get("direction"), c.get("direction"))
        detail = (f"Metric candidate {c.get('name')} (final_rank={c.get('rank')}, "
                  f"L1_rank={c.get('l2_rank')}, service_rank={c.get('service_rank')}, "
                  f"service={c.get('service')}, metric={c.get('metric')}, "
                  f"direction={direction}, SHAP={c.get('shap')})")
        stage_evidence = [_stage_evidence_in_english(str(item)) for item in (c.get("stage_b_evidence") or [])]
        detail += "; Stage B evidence: " + " | ".join(stage_evidence) if stage_evidence else "; no Stage B evidence supplied"
        evidence.append(detail)
    service_ranking = []
    for service in services:
        reason = service.get("reason") or {}
        service_ranking.append(
            f"Service {service.get('service')} (rank={service.get('rank')}, "
            f"source={service.get('source')}, coverage_score={service.get('coverage_score')}, "
            f"support_score={service.get('support_score')}, reason={reason})"
        )
    return {
        "chain": chain,
        "service_ranking": service_ranking,
        "evidence": evidence,
        "knowledge": retrieved.get("playbooks", []),
        "topology": retrieved.get("topology_docs", ""),
        "retrieval_log": {
            "method": "BM25 playbooks with Stage B Loss/Delay priority when a trace rule fires + processed topology",
            "query_chain": chain,
            "top_k_each": top_n,
            "playbook_count": len(retrieved.get("playbooks", [])),
            "playbook_fault_type_policy": {
                "preferred": preferred_fault_types,
            },
        },
    }


def load_repository_kb() -> KnowledgeBase:
    """Use rag_llm_layer's Chroma collection; its active retrieval path is BM25."""
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb.embed_model = EMBED_MODEL
    client = chromadb.PersistentClient(path=get_chroma_path(EMBED_MODEL))
    kb.collection = client.get_collection(COLLECTION_NAME)
    kb.embedder = None  # retrieve_by_type does not use embeddings in the active path
    return kb


def create_llm_client():
    """Initialize one reusable client, matching RAGDiagnosticLayer.__init__."""
    from openai import OpenAI
    from src.config import llm_config

    if not llm_config.api_key:
        raise RuntimeError("LLM_API_KEY not found; check the .env file")
    client = OpenAI(api_key=llm_config.api_key, base_url=llm_config.base_url,
                    timeout=llm_config.timeout)
    return client, llm_config.llm_model


def call_llm(client, model: str, messages: list[dict[str, str]],
             config: Mapping[str, Any]) -> str:
    """Call once using the same Chat Completions path as rag_llm_layer.

    Keep free-text output: the experiment evaluates explanation quality, while
    rag_llm_layer's JSON schema is specific to its ranking+explanation response.
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=float(config.get("temperature", 0.1)),
    )
    return response.choices[0].message.content or ""


def explain_one(
    stage_output: Mapping[str, Any],
    *,
    kb: KnowledgeBase,
    llm_client: Any,
    model: str,
    top_n: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Retrieve, prompt, call once, and preserve all material for review."""
    ctx = build_context(stage_output, kb, top_n)
    user_prompt = make_user_prompt(ctx)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    case_id = stage_output.get("case_id")
    ranking = [
        {"rank": c["rank"], "name": c["name"], "service": c.get("service"), "metric": c.get("metric")}
        for c in sorted(stage_output.get("ranked_metrics", []), key=lambda item: item.get("rank", 999))
    ]
    base = {
        "source_xai_report": {
            "case_id": case_id,
            "stage_b": {
                "ran": (stage_output.get("stage_b") or {}).get("ran"),
                "ranking": (stage_output.get("stage_b") or {}).get("ranking"),
            },
        },
        "root_cause_ranking": ranking,
        "root_cause": ranking[0]["name"],
        "knowledge_base": "data/vector_db/chroma_re2ob_kb__all-MiniLM-L6-v2 (re2ob_knowledge) + data/KnowledgeBase_processed/service_topology_0930.json",
        "retrieval_log": ctx["retrieval_log"],
        "knowledge_ids": [
            {k: item[k] for k in ("id", "fault_type", "triggers", "source", "source_category") if k in item}
            for item in ctx["knowledge"]
        ],
        "retrieved_context": {
            "evidence": ctx["evidence"],
            "service_ranking": ctx["service_ranking"],
            "knowledge": [k["text"] for k in ctx["knowledge"]],
            "topology": ctx["topology"],
        },
        "prompt": {
            "system": SYSTEM_PROMPT,
            "user": user_prompt,
            "messages": messages,
        },
    }
    try:
        raw = call_llm(llm_client, model, messages, config)
        return {
            **base,
            "explanation_source": "llm",
            "model": model,
            "raw_response": raw,
            "root_cause_explanation": raw,
        }
    except Exception as exc:
        return {
            **base,
            "explanation_source": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "error_traceback": traceback.format_exc(),
            "model": model,
            "raw_response": None,
            "root_cause_explanation": "",
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # parser.add_argument("--stage-b", required=True, help="Stage B JSON file or directory of *_stage_b.json")
    parser.add_argument("--output-dir", default=r"D:\projects\X-RCA\Dataset\Rag-LLM_output\explain")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    args.stage_b = r"D:\projects\X-RCA\Dataset\RCAEval_ds\RE2-OB_layer2_stageB_output_iqr_MIN_RELATIVE_EFFECT0.2"

    kb = load_repository_kb()
    config = load_l3_config()
    llm_client, model = create_llm_client()
    stage_outputs = load_stage_b(args.stage_b)
    if args.limit is not None:
        stage_outputs = stage_outputs[:args.limit]

    reports = []
    for i, stage_output in enumerate(stage_outputs, 1):
        case_id = stage_output.get("case_id")
        print(f"[{i}/{len(stage_outputs)}] {case_id} ...", flush=True)
        report = explain_one(stage_output, kb=kb, llm_client=llm_client, model=model,
                             top_n=args.top_n, config=config)
        if report["explanation_source"] == "error":
            print(f"  error: {report.get('error', 'unknown error')}", flush=True)
        else:
            print(f"  llm ({report.get('model', 'unknown model')})", flush=True)
        reports.append(report)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{run_id}_simple_explain_reports.json"
    out_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(reports)} reports to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
