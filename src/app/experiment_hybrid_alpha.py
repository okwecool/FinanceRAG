from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.app.ask import _retrieve_hits
from src.app.eval_recall import (
    _compute_recall,
    _compute_type_breakdown,
    _load_eval_samples,
    _unique_docs_in_order,
)
from src.config import load_settings
from src.retrieve import LocalBM25Retriever, LocalVectorIndex, create_embedder, create_reranker


VALID_CATEGORIES = ["Software", "Automobile", "ELectronic", "Semi-Conductor"]


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _filter_samples_by_category(samples, eval_category: str | None):
    if eval_category is None:
        return samples
    prefix = f"{eval_category}/"
    return [sample for sample in samples if sample.ground_truth_doc.startswith(prefix)]


def _markdown_table(rows: list[dict], ks: list[int]) -> str:
    headers = ["hybrid_alpha", "sample_count"] + [f"Recall@{k}" for k in ks]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = [f"{row['hybrid_alpha']:.2f}", str(row["sample_count"])]
        values.extend(f"{row['metrics'][f'Recall@{k}']:.4f}" for k in ks)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare hybrid retrieval with different alpha values.")
    parser.add_argument(
        "--alphas",
        default="0.3,0.5,0.7",
        help="Comma-separated HYBRID_ALPHA values to compare.",
    )
    parser.add_argument(
        "--eval-file",
        default="eval/eval_queries_software.jsonl",
        help="Path to eval queries file.",
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Path to existing index directory.",
    )
    parser.add_argument(
        "--ks",
        default="1,3,5,10",
        help="Comma-separated Recall@K values.",
    )
    parser.add_argument(
        "--final-top-k",
        type=int,
        default=None,
        help="Final top-k used for metric calculation.",
    )
    parser.add_argument(
        "--category-filter",
        default=None,
        choices=VALID_CATEGORIES,
        help="Optional retrieval-time category filter applied to every query.",
    )
    parser.add_argument(
        "--eval-category",
        default=None,
        choices=VALID_CATEGORIES,
        help="Optional eval-set subset. Only keeps samples whose ground-truth doc belongs to this category.",
    )
    parser.add_argument(
        "--apply-reranker",
        action="store_true",
        help="Apply the configured reranker after retrieval for each alpha.",
    )
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    base_settings = load_settings()
    project_root = base_settings.project_root
    eval_file = _resolve_path(args.eval_file, project_root / "eval" / "eval_queries_software.jsonl", project_root)
    index_dir = _resolve_path(args.index_dir, base_settings.index_dir, project_root)
    result_dir = project_root / "eval" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    alphas = [float(part.strip()) for part in args.alphas.split(",") if part.strip()]
    invalid_alphas = [alpha for alpha in alphas if not 0.0 <= alpha <= 1.0]
    if invalid_alphas:
        raise RuntimeError(f"HYBRID_ALPHA must be between 0 and 1, got: {invalid_alphas}")

    ks = sorted({int(part.strip()) for part in args.ks.split(",") if part.strip()})
    final_top_k = args.final_top_k or base_settings.top_k
    max_k_needed = max(max(ks, default=0), final_top_k)

    samples = _filter_samples_by_category(_load_eval_samples(eval_file), args.eval_category)
    if not samples:
        raise RuntimeError("No evaluation samples matched the requested filters.")

    embedder = create_embedder(base_settings)
    reranker = create_reranker(base_settings) if args.apply_reranker else None
    store = LocalVectorIndex(index_dir=index_dir)
    chunks = store.load_chunks()
    bm25 = LocalBM25Retriever(chunks)

    rows: list[dict] = []

    for alpha in alphas:
        print("=" * 72)
        print(f"Running hybrid_alpha={alpha:.2f}")
        details: list[dict] = []
        settings = replace(base_settings, retrieval_mode="hybrid", hybrid_alpha=alpha)

        for sample in samples:
            query_vector = embedder.embed_query(sample.query)
            hits = _retrieve_hits(
                query=sample.query,
                query_vector=query_vector,
                store=store,
                bm25=bm25,
                settings=settings,
                top_k=max_k_needed,
                category=args.category_filter,
            )
            if reranker is not None and hits:
                hits = reranker.rerank(sample.query, hits)[:final_top_k]
            else:
                hits = hits[:final_top_k]

            retrieved_docs = _unique_docs_in_order(hits)
            record = {
                "id": sample.sample_id,
                "query": sample.query,
                "ground_truth_doc": sample.ground_truth_doc,
                "question_type": sample.question_type,
                "retrieved_docs": retrieved_docs,
            }
            for k in ks:
                record[f"hit@{k}"] = sample.ground_truth_doc in retrieved_docs[:k]
            details.append(record)

        row = {
            "hybrid_alpha": alpha,
            "sample_count": len(details),
            "metrics": _compute_recall(details, ks),
            "by_question_type": _compute_type_breakdown(details, ks),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eval_file": str(eval_file),
        "index_dir": str(index_dir),
        "embedding_backend": base_settings.embedding_backend,
        "embedding_model": base_settings.embedding_model,
        "retrieval_mode": "hybrid",
        "alphas": alphas,
        "dense_candidate_k": base_settings.dense_candidate_k,
        "final_top_k": final_top_k,
        "ks": ks,
        "category_filter": args.category_filter,
        "eval_category": args.eval_category,
        "apply_reranker": args.apply_reranker,
        "rerank_model": base_settings.rerank_model if args.apply_reranker else None,
        "results": rows,
    }

    json_path = result_dir / f"hybrid_alpha_experiment_{timestamp}.json"
    md_path = result_dir / f"hybrid_alpha_experiment_{timestamp}.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_table(rows, ks), encoding="utf-8")

    print("=" * 72)
    print("Experiment Summary")
    print(_markdown_table(rows, ks))
    print("=" * 72)
    print(f"JSON saved to: {json_path}")
    print(f"Markdown saved to: {md_path}")


if __name__ == "__main__":
    main()
