from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.app.ask import _infer_category, _resolve_path, _retrieve_hits
from src.app.eval_recall import (
    _compute_recall,
    _compute_type_breakdown,
    _load_eval_samples,
    _unique_docs_in_order,
)
from src.config import load_settings
from src.retrieve import LocalBM25Retriever, LocalVectorIndex, create_embedder, create_query_rewriter, create_reranker


VALID_CATEGORIES = ["Software", "Automobile", "ELectronic", "Semi-Conductor"]


def _filter_samples_by_category(samples, eval_category: str | None):
    if eval_category is None:
        return samples
    prefix = f"{eval_category}/"
    return [sample for sample in samples if sample.ground_truth_doc.startswith(prefix)]


def _markdown_table(rows: list[dict], ks: list[int]) -> str:
    headers = ["rewrite", "sample_count", "rewrite_hit_rate", "avg_rewrite_queries"] + [f"Recall@{k}" for k in ks]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = [
            row["rewrite_mode"],
            str(row["sample_count"]),
            f"{row['rewrite_hit_rate']:.4f}",
            f"{row['avg_rewrite_queries']:.2f}",
        ]
        values.extend(f"{row['metrics'][f'Recall@{k}']:.4f}" for k in ks)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare query rewrite OFF vs ON on the eval set.")
    parser.add_argument("--eval-file", default="eval/eval_queries.jsonl", help="Path to eval queries file.")
    parser.add_argument("--index-dir", default=None, help="Path to existing index directory.")
    parser.add_argument("--ks", default="1,3,5,10", help="Comma-separated Recall@K values.")
    parser.add_argument("--final-top-k", type=int, default=None, help="Final top-k used for metric calculation.")
    parser.add_argument("--category-filter", default=None, choices=VALID_CATEGORIES, help="Optional retrieval-time category filter applied to every query.")
    parser.add_argument("--eval-category", default=None, choices=VALID_CATEGORIES, help="Optional eval-set subset filter by ground-truth category.")
    parser.add_argument("--apply-reranker", action="store_true", help="Apply configured reranker after retrieval.")
    parser.add_argument("--rewrite-model", default=None, help="Optional override for QUERY_REWRITE_MODEL during rewrite-on runs.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit for debugging or cost control.")
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    base_settings = load_settings()
    project_root = base_settings.project_root
    eval_file = _resolve_path(args.eval_file, project_root / "eval" / "eval_queries.jsonl", project_root)
    index_dir = _resolve_path(args.index_dir, base_settings.index_dir, project_root)
    result_dir = project_root / "eval" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    ks = sorted({int(part.strip()) for part in args.ks.split(",") if part.strip()})
    final_top_k = args.final_top_k or base_settings.top_k
    max_k_needed = max(max(ks, default=0), final_top_k)

    samples = _filter_samples_by_category(_load_eval_samples(eval_file), args.eval_category)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("No evaluation samples matched the requested filters.")

    embedder = create_embedder(base_settings)
    reranker = create_reranker(base_settings) if args.apply_reranker else None
    store = LocalVectorIndex(index_dir=index_dir)
    chunks = store.load_chunks()
    bm25 = LocalBM25Retriever(chunks)

    rows: list[dict] = []
    modes = [("off", False, False), ("on", True, False), ("summary-only", True, True)]

    for label, enabled, summary_only in modes:
        print("=" * 72)
        print(f"Running query_rewrite={label}")
        settings = replace(base_settings, query_rewrite_enabled=enabled)
        if enabled and args.rewrite_model:
            settings = replace(settings, query_rewrite_model=args.rewrite_model)
        query_rewriter = create_query_rewriter(settings)

        details: list[dict] = []
        rewrite_used_count = 0
        rewrite_query_total = 0

        for sample in samples:
            active_rewriter = query_rewriter
            if summary_only and sample.question_type != "summary":
                active_rewriter = None

            category = args.category_filter or _infer_category(sample.query)
            hits, rewrite_plan = _retrieve_hits(
                query=sample.query,
                store=store,
                bm25=bm25,
                settings=settings,
                top_k=max_k_needed,
                category=category,
                embedder=embedder,
                query_rewriter=active_rewriter,
            )
            if not hits and category is not None:
                hits, rewrite_plan = _retrieve_hits(
                    query=sample.query,
                    store=store,
                    bm25=bm25,
                    settings=settings,
                    top_k=max_k_needed,
                    category=None,
                    embedder=embedder,
                    query_rewriter=active_rewriter,
                )
                category = None

            if reranker is not None and hits:
                hits = reranker.rerank(sample.query, hits)[:final_top_k]
            else:
                hits = hits[:final_top_k]

            retrieved_docs = _unique_docs_in_order(hits)
            rewrite_queries = rewrite_plan.retrieval_queries if rewrite_plan is not None else []
            if rewrite_queries:
                rewrite_used_count += 1
                rewrite_query_total += len(rewrite_queries)

            record = {
                "id": sample.sample_id,
                "query": sample.query,
                "ground_truth_doc": sample.ground_truth_doc,
                "question_type": sample.question_type,
                "retrieved_docs": retrieved_docs,
                "rewrite_queries": rewrite_queries,
            }
            for k in ks:
                record[f"hit@{k}"] = sample.ground_truth_doc in retrieved_docs[:k]
            details.append(record)

        row = {
            "rewrite_mode": label,
            "sample_count": len(details),
            "rewrite_hit_rate": round(rewrite_used_count / len(details), 4) if details else 0.0,
            "avg_rewrite_queries": round(rewrite_query_total / rewrite_used_count, 2) if rewrite_used_count else 0.0,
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
        "retrieval_mode": base_settings.retrieval_mode,
        "dense_candidate_k": base_settings.dense_candidate_k,
        "hybrid_alpha": base_settings.hybrid_alpha,
        "final_top_k": final_top_k,
        "ks": ks,
        "category_filter": args.category_filter,
        "eval_category": args.eval_category,
        "apply_reranker": args.apply_reranker,
        "rerank_model": base_settings.rerank_model if args.apply_reranker else None,
        "rewrite_model": args.rewrite_model or base_settings.query_rewrite_model,
        "results": rows,
    }

    json_path = result_dir / f"query_rewrite_experiment_{timestamp}.json"
    md_path = result_dir / f"query_rewrite_experiment_{timestamp}.md"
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
