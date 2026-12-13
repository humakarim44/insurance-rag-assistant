"""Evaluate the RAG pipeline on a small labelled question set.

    python -m eval.run_eval                    # retrieval + answer metrics (needs GROQ_API_KEY)
    python -m eval.run_eval --retrieval-only   # retrieval metrics only, no LLM calls

Metrics
- Hit rate@k: share of answerable questions where the expected policy file is in the top-k chunks.
- MRR (mean reciprocal rank): 1/rank of the first chunk from the expected file, averaged.
  1.0 means the right file is always ranked first.
- Answer accuracy: share of answerable questions whose answer contains every expected keyword.
- Citation rate: share of answerable questions whose answer cites at least one source.
- Refusal accuracy: share of unanswerable questions where the assistant correctly says it could not find
  the answer instead of inventing one.
- Mean latency per question.

Results are printed and written to eval/results.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from app.rag import RAGPipeline

EVAL_FILE = Path(__file__).parent / "questions.jsonl"
RESULTS_FILE = Path(__file__).parent / "results.md"


def load_questions(path: Path = EVAL_FILE) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def reciprocal_rank(retrieved_sources: list[str], expected: str) -> float:
    for rank, source in enumerate(retrieved_sources, start=1):
        if source == expected:
            return 1.0 / rank
    return 0.0


def evaluate(pipeline: RAGPipeline, questions: list[dict], retrieval_only: bool = False) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]
    rows = []

    # Retrieval is scored without the relevance threshold, to measure ranking quality on its own.
    for q in answerable:
        hits = pipeline.vectorstore.similarity_search_with_relevance_scores(q["question"], k=pipeline.top_k)
        sources = [doc.metadata.get("source") for doc, _ in hits]
        rows.append({"q": q, "rr": reciprocal_rank(sources, q["expected_source"])})

    metrics = {
        "questions": len(questions),
        f"hit_rate@{pipeline.top_k}": mean(1.0 if r["rr"] > 0 else 0.0 for r in rows),
        "mrr": mean(r["rr"] for r in rows),
    }

    if not retrieval_only:
        latencies, correct, cited = [], [], []
        for r in rows:
            result = pipeline.answer(r["q"]["question"])
            latencies.append(result.latency_ms)
            answer = result.answer.lower()
            correct.append(all(k.lower() in answer for k in r["q"]["expected_keywords"]))
            cited.append(len(result.sources) > 0)
            r["answer"] = result.answer
        refusals = []
        for q in unanswerable:
            result = pipeline.answer(q["question"])
            latencies.append(result.latency_ms)
            refusals.append(not result.found)
        metrics.update(
            {
                "answer_accuracy": mean(correct),
                "citation_rate": mean(cited),
                "refusal_accuracy": mean(refusals) if refusals else None,
                "mean_latency_ms": round(mean(latencies), 1),
            }
        )
    return {"metrics": metrics, "rows": rows}


def write_report(report: dict, path: Path = RESULTS_FILE) -> None:
    lines = ["# Evaluation results", "", "| Metric | Value |", "| --- | --- |"]
    for name, value in report["metrics"].items():
        shown = f"{value:.2f}" if isinstance(value, float) else str(value)
        lines.append(f"| {name} | {shown} |")
    lines += ["", "## Per-question retrieval", "", "| Question | Expected file | Reciprocal rank |", "| --- | --- | --- |"]
    for r in report["rows"]:
        lines.append(f"| {r['q']['question']} | {r['q']['expected_source']} | {r['rr']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM calls; score retrieval only")
    args = parser.parse_args()

    if args.retrieval_only:
        from app.vectorstore import get_vectorstore

        # The LLM is never called in retrieval-only mode, so no API key is needed.
        pipeline = RAGPipeline(vectorstore=get_vectorstore(), llm=None)  # type: ignore[arg-type]
    else:
        from app.rag import build_default_pipeline

        pipeline = build_default_pipeline()

    report = evaluate(pipeline, load_questions(), retrieval_only=args.retrieval_only)
    for name, value in report["metrics"].items():
        print(f"{name:>20}: {value:.3f}" if isinstance(value, float) else f"{name:>20}: {value}")
    write_report(report)
    print(f"\nWrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()
