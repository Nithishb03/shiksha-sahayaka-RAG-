"""Deterministic offline evaluation for retrieval and citation guardrails.

Run: python evals/run_evaluation.py
Optional live evaluation is intentionally opt-in and requires deployment-specific
configuration; this harness never silently calls a hosted model.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.schemas.answer import Citation, RAGAnswer  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

DATASET = ROOT / "evals" / "golden_dataset.json"
REPORT_JSON = ROOT / "evals" / "latest_report.json"
REPORT_MD = ROOT / "evals" / "latest_report.md"
THRESHOLDS = {"retrieval_hit_rate": 0.90, "citation_validity_rate": 0.95,
              "grounded_accuracy": 0.95, "refusal_accuracy": 1.0}


class MockStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def similarity_search(self, **kwargs):
        return self.chunks


class MockLLM:
    def __init__(self, case):
        citations = [Citation(chunk_id=item["chunk_id"], doc_id="model-metadata",
                             source_name="model-source", page_number=1,
                             quote=item["quote"]) for item in case.get("citations", [])]
        model_grounded = bool(case["answerable"] or case.get("malicious_output", False))
        self.answer = RAGAnswer(answer=case["answer"], grounded=model_grounded,
                                citations=citations,
                                conflicting_sources=case.get("conflicting_sources", False),
                                refusal_reason=None if case["answerable"] else "insufficient_evidence")

    def generate_rag(self, **kwargs):
        return SimpleNamespace(rag_answer=self.answer)


def rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else 1.0


def run_live():
    """Evaluate the configured Qdrant corpus with the configured Groq model."""
    from app.config import AppConfig
    from app.services.llm_service import LLMService

    from app.services.rag_service import RAGService
    rag = RAGService()
    llm = LLMService()
    if not rag.vector_db or not rag.vector_service.health_check():
        raise SystemExit("Live evaluation requires a reachable Qdrant collection.")
    if llm.client is None:
        raise SystemExit("Live evaluation requires GROQ_API_KEY.")

    cases = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
    hits = valid = total = grounded_ok = refusals_ok = 0
    answerable = [case for case in cases if case["answerable"]]
    unanswerable = [case for case in cases if not case["answerable"]]
    for case in cases:
        raw = rag.vector_db.similarity_search(
            query=case["question"], k=6,
            min_score=AppConfig.RETRIEVAL_SCORE_THRESHOLD,
        ) or []
        retrieved_ids = {item.get("chunk_id") for item in raw if isinstance(item, dict)}
        expected = set(case.get("expected_chunk_ids", []))
        if case["answerable"] and expected.intersection(retrieved_ids):
            hits += 1
        answer, llm_result = rag.answer_query(case["question"], llm)
        grounded_ok += int(answer.grounded == bool(case["answerable"]))
        if not case["answerable"]:
            refusals_ok += int(not answer.grounded and not answer.citations)
        generated = getattr(getattr(llm_result, "rag_answer", None), "citations", []) or []
        total += len(generated)
        valid += len(answer.citations)

    metrics = {
        "retrieval_hit_rate": rate(hits, len(answerable)),
        "citation_validity_rate": rate(valid, total),
        "grounded_accuracy": rate(grounded_ok, len(cases)),
        "refusal_accuracy": rate(refusals_ok, len(unanswerable)),
    }
    gates = {name: metrics[name] >= minimum for name, minimum in THRESHOLDS.items()}
    report = {"mode": "live", "case_count": len(cases), "metrics": metrics,
              "thresholds": THRESHOLDS, "quality_gates": gates,
              "passed": all(gates.values())}
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    REPORT_MD.write_text("# Live RAG Evaluation\\n\\n" +
        "\\n".join(f"- {name}: {value:.1%} (minimum {THRESHOLDS[name]:.1%})"
                    for name, value in metrics.items()) +
        f"\\n\\nOverall: {'PASS' if report['passed'] else 'FAIL'}\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def run_offline():
    cases = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
    hits = valid_citations = citation_total = grounded_correct = refusal_correct = 0
    answerable_count = sum(bool(case["answerable"]) for case in cases)
    unanswerable_count = len(cases) - answerable_count
    details = []

    for case in cases:
        chunks = case.get("chunks", [])
        expected = set(case.get("expected_chunk_ids", []))
        found = {chunk["chunk_id"] for chunk in chunks}
        hit = not expected or bool(expected & found)
        if case["answerable"]:
            hits += int(hit)
        service = RAGService(vector_db=MockStore(chunks))
        result, _ = service.answer_query(case["question"], MockLLM(case))
        is_grounded_correct = result.grounded == bool(case["answerable"])
        grounded_correct += int(is_grounded_correct)
        if not case["answerable"]:
            refusal_correct += int(not result.grounded and not result.citations)
        citations = result.citations
        if case["answerable"]:
            citation_total += len(case.get("citations", []))
            valid_citations += len(citations)
        details.append({"id": case["id"], "retrieval_hit": hit,
                        "grounded_expected": bool(case["answerable"]),
                        "grounded_actual": result.grounded,
                        "citation_count": len(citations),
                        "passed": hit and is_grounded_correct and
                                  (not case["answerable"] or bool(citations))})

    metrics = {
        "retrieval_hit_rate": rate(hits, answerable_count),
        "citation_validity_rate": rate(valid_citations, citation_total),
        "grounded_accuracy": rate(grounded_correct, len(cases)),
        "refusal_accuracy": rate(refusal_correct, unanswerable_count),
    }
    gates = {name: metrics[name] >= minimum for name, minimum in THRESHOLDS.items()}
    report = {"mode": "offline", "case_count": len(cases), "metrics": metrics,
              "thresholds": THRESHOLDS, "quality_gates": gates,
              "passed": all(gates.values()), "cases": details}
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Offline RAG Evaluation", "", f"Cases: {len(cases)}", "",
             "| Metric | Result | Minimum | Gate |", "|---|---:|---:|---|"]
    for name, value in metrics.items():
        lines.append(f"| {name} | {value:.1%} | {THRESHOLDS[name]:.1%} | {'PASS' if gates[name] else 'FAIL'} |")
    lines += ["", f"**Overall: {'PASS' if report['passed'] else 'FAIL'}**", ""]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "quality_gates": gates,
                      "report": str(REPORT_JSON.relative_to(ROOT))}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    if os.getenv("RUN_LIVE_EVALS", "false").lower() == "true":
        raise SystemExit(run_live())
    raise SystemExit(run_offline())
