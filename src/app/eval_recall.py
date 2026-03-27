from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.config import load_settings
from src.retrieve import LocalVectorIndex, create_embedder


@dataclass(slots=True)
class EvalSample:
    sample_id: str
    query: str
    ground_truth_doc: str
    question_type: str
    notes: str


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _load_eval_samples(eval_path: Path) -> list[EvalSample]:
    if not eval_path.exists():
        raise RuntimeError(f"Evaluation file not found: {eval_path}")

    samples: list[EvalSample] = []
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        samples.append(
            EvalSample(
                sample_id=data["id"],
                query=data["query"],
                ground_truth_doc=data["ground_truth_doc"],
                question_type=data.get("question_type", "unknown"),
                notes=data.get("notes", ""),
            )
        )
    return samples


def _unique_docs_in_order(hits) -> list[str]:
    seen: set[str] = set()
    docs: list[str] = []
    for hit in hits:
        doc_id = hit.chunk.doc_id
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append(doc_id)
    return docs


def _compute_recall(details: list[dict], ks: list[int]) -> dict[str, float]:
    total = len(details)
    metrics: dict[str, float] = {}
    for k in ks:
        hit_count = sum(1 for item in details if item[f"hit@{k}"])
        metrics[f"Recall@{k}"] = round(hit_count / total, 4) if total else 0.0
    return metrics


def _compute_type_breakdown(details: list[dict], ks: list[int]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in details:
        grouped[item["question_type"]].append(item)

    breakdown: dict[str, dict[str, float]] = {}
    for question_type, items in grouped.items():
        breakdown[question_type] = _compute_recall(items, ks)
    return breakdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate document-level recall for FinanceRAG retrieval.")
    parser.add_argument(
        "--eval-file",
        dest="eval_file",
        default="eval/eval_queries.jsonl",
        help="Path to eval_queries.jsonl.",
    )
    parser.add_argument(
        "--index-dir",
        dest="index_dir",
        default=None,
        help="Override index directory.",
    )
    parser.add_argument(
        "--max-k",
        dest="max_k",
        type=int,
        default=10,
        help="Maximum retrieval depth for evaluation.",
    )
    parser.add_argument(
        "--ks",
        dest="ks",
        default="1,3,5,10",
        help="Comma-separated list of K values for Recall@K.",
    )
    args = parser.parse_args()

    settings = load_settings()
    eval_file = _resolve_path(args.eval_file, settings.project_root / "eval" / "eval_queries.jsonl", settings.project_root)
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    result_dir = settings.project_root / "eval" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    ks = sorted({int(part.strip()) for part in args.ks.split(",") if part.strip()})
    max_k = max(max(ks, default=0), args.max_k)

    samples = _load_eval_samples(eval_file)
    embedder = create_embedder(settings)
    store = LocalVectorIndex(index_dir=index_dir)

    details: list[dict] = []
    for sample in samples:
        query_vector = embedder.embed_query(sample.query)
        hits = store.search(query_vector=query_vector, top_k=max_k)
        retrieved_docs = _unique_docs_in_order(hits)

        record = {
            "id": sample.sample_id,
            "query": sample.query,
            "ground_truth_doc": sample.ground_truth_doc,
            "question_type": sample.question_type,
            "notes": sample.notes,
            "retrieved_docs": retrieved_docs,
        }
        for k in ks:
            record[f"hit@{k}"] = sample.ground_truth_doc in retrieved_docs[:k]
        details.append(record)

    summary = {
        "eval_file": str(eval_file),
        "index_dir": str(index_dir),
        "sample_count": len(details),
        "metrics": _compute_recall(details, ks),
        "by_question_type": _compute_type_breakdown(details, ks),
        "ks": ks,
        "embedding_backend": settings.embedding_backend,
        "embedding_model": settings.embedding_model,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = result_dir / f"recall_eval_{timestamp}.json"
    result_path.write_text(
        json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 72)
    print("Recall Evaluation")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 72)
    print(f"Detailed results saved to: {result_path}")


if __name__ == "__main__":
    main()
