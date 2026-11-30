"""Evaluate saved simple-explanation reports with RAGAS.

This is deliberately separate from explanation generation. It reads the saved
JSON report and evaluates only successful LLM responses; it never calls the
generator again.

From the repository root:
    python -m src.rag_llm.ragas_eval_explain_simple_1031 --report <reports.json>

The default report is the successful DeepSeek explanation run from 2026-10-31.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import re
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_REPORT = (
    PROJECT_ROOT
    / "Dataset/Rag-LLM_output/explain/20261130_191933_simple_explain_reports.json"
)
TASK_QUESTION = (
    "Based on the supplied L1 metric candidates, L2 Stage A service ranking, Stage B "
    "within-service metric evidence, and retrieved domain knowledge, explain the fixed "
    "RCA ranking. Focus on the top-ranked candidate, the strongest competing candidate, "
    "and what the evidence can and cannot support. Do not change the ranking."
)
METRICS = ("faithfulness", "response_relevancy", "context_utilization")


def _stage_a_contexts(report: dict[str, Any]) -> list[str]:
    """Load Stage A service evidence, including from older prompt-only reports."""
    context = report.get("retrieved_context") or {}
    service_ranking = context.get("service_ranking") or []
    if service_ranking:
        return [
            text if re.match(r"^\[S\d+\]\s+", text) else f"[S{i}] {text}"
            for i, text in enumerate(service_ranking, 1) if text
        ]
    prompt_user = ((report.get("prompt") or {}).get("user") or "")
    return [line for line in prompt_user.splitlines() if re.match(r"^\[S\d+\]\s+", line)]


def _tagged_contexts(report: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (all_supporting_contexts, retrieved_domain_contexts).

    Faithfulness sees the complete evidence available to generation (E, S, K, and
    topology). Context Utilization focuses on retrieved knowledge/topology, so it
    measures whether RAG context was useful rather than whether the model repeated
    supplied L1/L2 facts.
    """
    context = report.get("retrieved_context") or {}
    evidence = context.get("evidence") or []
    service_ranking = _stage_a_contexts(report)
    knowledge = context.get("knowledge") or []
    topology = context.get("topology") or ""

    evidence_contexts = [f"[E{i}] {text}" for i, text in enumerate(evidence, 1) if text]
    knowledge_contexts = [f"[K{i}] {text}" for i, text in enumerate(knowledge, 1) if text]
    topology_contexts = [f"[T] {topology}"] if topology.strip() else []
    domain_contexts = knowledge_contexts + topology_contexts
    return evidence_contexts + service_ranking + domain_contexts, domain_contexts


def prepare_samples(reports: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert reports to RAGAS inputs and report skipped failed generations."""
    samples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for index, report in enumerate(reports):
        src = report.get("source_xai_report") or {}
        case_id = src.get("case_id") or report.get("case_id") or f"row_{index + 1}"
        response = (report.get("root_cause_explanation") or "").strip()
        if report.get("explanation_source") != "llm" or not response:
            skipped.append({
                "case_id": case_id,
                "reason": report.get("error") or "no successful LLM response",
            })
            continue

        all_contexts, domain_contexts = _tagged_contexts(report)
        if not all_contexts:
            skipped.append({"case_id": case_id, "reason": "no evaluation contexts found"})
            continue

        samples.append({
            "case_id": case_id,
            "user_input": TASK_QUESTION,
            "response": response,
            "faithfulness_contexts": all_contexts,
            "utilization_contexts": domain_contexts,
            "source_model": report.get("model"),
            "n_evidence": len((report.get("retrieved_context") or {}).get("evidence") or []),
            "n_service_ranking": len(_stage_a_contexts(report)),
            "n_knowledge": len((report.get("retrieved_context") or {}).get("knowledge") or []),
        })

    return samples, skipped


def _make_ragas_components(embedding_model: str, device: str, judge_max_tokens: int):
    # Match ragas_eval.py: RAGAS 0.4.3's import chain still references this
    # removed LangChain module, although this evaluation never uses Vertex AI.
    vertex_module = "langchain_community.chat_models.vertexai"
    if vertex_module not in sys.modules:
        stub = types.ModuleType(vertex_module)
        stub.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[vertex_module] = stub

    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextUtilization,
            Faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"RAGAS import failed under {sys.executable}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    from src.config import llm_config

    api_key = llm_config.ragas_api_key or llm_config.api_key
    base_url = llm_config.ragas_base_url or llm_config.base_url
    if not api_key or not base_url:
        raise RuntimeError("RAGAS evaluator API key/base URL is not configured in .env")

    # Use RAGAS-specific evaluator settings when configured; otherwise use the
    # primary LLM model. DeepSeek is OpenAI-compatible, and the evaluator remains
    # fully separate from the already completed explanation call.
    use_ragas_settings = bool(llm_config.ragas_api_key or llm_config.ragas_base_url)
    model = llm_config.ragas_model if use_ragas_settings else llm_config.llm_model
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=llm_config.timeout,
    )
    llm_kwargs: dict[str, Any] = {"temperature": 0, "max_tokens": judge_max_tokens}
    if "deepseek" in base_url.lower():
        # DeepSeek V4 defaults to thinking mode. Structured metric outputs were
        # exhausting the token budget on reasoning before the JSON was completed.
        llm_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    judge_llm = llm_factory(model, client=client, **llm_kwargs)
    embeddings = HuggingFaceEmbeddings(model=embedding_model, device=device)

    scorers = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "response_relevancy": AnswerRelevancy(llm=judge_llm, embeddings=embeddings),
        "context_utilization": ContextUtilization(llm=judge_llm),
    }
    return scorers, model


async def evaluate_samples(
    samples: list[dict[str, Any]],
    selected_metrics: Sequence[str],
    embedding_model: str,
    device: str,
    judge_max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, float | None], str]:
    scorers, evaluator_model = _make_ragas_components(embedding_model, device, judge_max_tokens)
    per_case: list[dict[str, Any]] = []

    for sample in samples:
        row: dict[str, Any] = {
            "case_id": sample["case_id"],
            "source_model": sample["source_model"],
            "n_evidence": sample["n_evidence"],
            "n_service_ranking": sample["n_service_ranking"],
            "n_knowledge": sample["n_knowledge"],
        }
        for metric_name in selected_metrics:
            scorer = scorers[metric_name]
            if metric_name == "context_utilization" and not sample["utilization_contexts"]:
                row[metric_name] = None
                row[f"{metric_name}_error"] = "no retrieved domain knowledge/topology"
                continue
            contexts = (
                sample["utilization_contexts"]
                if metric_name == "context_utilization"
                else sample["faithfulness_contexts"]
            )
            try:
                score_args = {
                    "user_input": sample["user_input"],
                    "response": sample["response"],
                }
                if metric_name != "response_relevancy":
                    score_args["retrieved_contexts"] = contexts
                result = await scorer.ascore(**score_args)
                row[metric_name] = round(float(result.value), 6)
            except Exception as exc:  # keep other metrics/cases evaluable
                row[metric_name] = None
                row[f"{metric_name}_error"] = f"{type(exc).__name__}: {exc}"
        per_case.append(row)

    summary: dict[str, float | None] = {}
    for metric_name in selected_metrics:
        values = [
            row[metric_name]
            for row in per_case
            if isinstance(row.get(metric_name), (int, float))
        ]
        summary[metric_name] = round(sum(values) / len(values), 6) if values else None
    return per_case, summary, evaluator_model


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="saved simple explanation reports JSON")
    parser.add_argument("--output", type=Path, default=None,
                        help="output JSON path (defaults beside the input report)")
    parser.add_argument("--metrics", default=",".join(METRICS),
                        help="comma-separated: faithfulness,response_relevancy,context_utilization")
    parser.add_argument("--embedding-model", default=os.getenv(
        "XRAG_RAGAS_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    parser.add_argument("--device", default=os.getenv("XRAG_RAGAS_DEVICE", "cpu"))
    parser.add_argument("--judge-max-tokens", type=int, default=4096,
                        help="completion token budget for structured RAGAS judge outputs")
    parser.add_argument("--prepare-only", action="store_true",
                        help="validate/preview inputs without calling RAGAS or the evaluator API")
    args = parser.parse_args(argv)

    selected_metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = sorted(set(selected_metrics) - set(METRICS))
    if unknown:
        parser.error(f"unknown metric(s): {', '.join(unknown)}")
    if not args.report.exists():
        parser.error(f"report file not found: {args.report}")

    reports = json.loads(args.report.read_text(encoding="utf-8"))
    if not isinstance(reports, list):
        parser.error("report JSON must contain a list of report objects")
    samples, skipped = prepare_samples(reports)
    print(f"Loaded {len(reports)} reports; evaluable={len(samples)}, skipped={len(skipped)}")
    for item in skipped:
        print(f"  skipped {item['case_id']}: {item['reason']}")
    if args.prepare_only:
        for sample in samples:
            print(f"  {sample['case_id']}: evidence={sample['n_evidence']}, "
                  f"services={sample['n_service_ranking']}, knowledge={sample['n_knowledge']}")
        return 0
    if not samples:
        parser.error("no successful explanation responses to evaluate")

    per_case, summary, evaluator_model = asyncio.run(
        evaluate_samples(samples, selected_metrics, args.embedding_model, args.device,
                         args.judge_max_tokens)
    )
    output_path = args.output or args.report.with_name(
        args.report.name.replace("_simple_explain_reports.json", "_ragas_eval.json")
    )
    result = {
        "evaluation": "RAGAS",
        "ragas_version": importlib.metadata.version("ragas"),
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_report": str(args.report.resolve()),
        "n_reports": len(reports),
        "n_evaluated": len(samples),
        "n_skipped": len(skipped),
        "metrics": selected_metrics,
        "evaluator_model": evaluator_model,
        "judge_max_tokens": args.judge_max_tokens,
        "embedding_model": args.embedding_model if "response_relevancy" in selected_metrics else None,
        "context_utilization_scope": "retrieved playbook knowledge + topology; excludes L1/Stage A/Stage B case evidence",
        "faithfulness_scope": "L1 metric evidence + Stage A service ranking + Stage B metric evidence + retrieved playbook knowledge + topology",
        "summary": summary,
        "per_case": per_case,
        "skipped": skipped,
        "notes": [
            "RAGAS scores are evaluator-model judgments, not proof of causal correctness.",
            "Context Utilization measures whether retrieved knowledge/topology is useful for the response; it does not verify that a knowledge mechanism is causally true for this case.",
            "Response Relevancy checks task alignment, not factual accuracy.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evaluator model: {evaluator_model}")
    for metric_name, value in summary.items():
        print(f"  {metric_name}: {value}")
    print(f"Saved evaluation to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
