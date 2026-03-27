from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.app.eval_recall import _compute_recall, _compute_type_breakdown, _load_eval_samples, _unique_docs_in_order
from src.config import load_settings
from src.retrieve import LocalVectorIndex, create_embedder, create_reranker


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _markdown_table(rows: list[dict], ks: list[int]) -> str:
    headers = ['rerank_candidate_k', 'final_top_k'] + [f'Recall@{k}' for k in ks]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for row in rows:
        values = [str(row['rerank_candidate_k']), str(row['final_top_k'])]
        values.extend(f"{row['metrics'][f'Recall@{k}']:.4f}" for k in ks)
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run reranker candidate-size experiments for FinanceRAG.')
    parser.add_argument('--candidate-ks', default='5,10,15,20,30', help='Comma-separated reranker candidate K values.')
    parser.add_argument('--final-top-k', type=int, default=None, help='Final top-k after reranking.')
    parser.add_argument('--eval-file', default='eval/eval_queries.jsonl', help='Path to eval queries file.')
    parser.add_argument('--index-dir', default=None, help='Path to existing index directory.')
    parser.add_argument('--ks', default='1,3,5,10', help='Comma-separated Recall@K values.')
    parser.add_argument('--category', default=None, choices=['Software', 'Automobile', 'ELectronic', 'Semi-Conductor'], help='Optional category filter for all queries.')
    args = parser.parse_args()

    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    base_settings = load_settings()
    if not base_settings.rerank_enabled:
        raise RuntimeError('Reranker is disabled. Set RERANK_ENABLED=true in .env before running this experiment.')

    project_root = base_settings.project_root
    eval_file = _resolve_path(args.eval_file, project_root / 'eval' / 'eval_queries.jsonl', project_root)
    index_dir = _resolve_path(args.index_dir, base_settings.index_dir, project_root)
    result_dir = project_root / 'eval' / 'results'
    result_dir.mkdir(parents=True, exist_ok=True)

    candidate_ks = [int(part.strip()) for part in args.candidate_ks.split(',') if part.strip()]
    ks = sorted({int(part.strip()) for part in args.ks.split(',') if part.strip()})
    final_top_k = args.final_top_k or base_settings.top_k
    max_k_needed = max(max(ks, default=0), max(candidate_ks, default=0), final_top_k)

    samples = _load_eval_samples(eval_file)
    embedder = create_embedder(base_settings)
    reranker = create_reranker(base_settings)
    store = LocalVectorIndex(index_dir=index_dir)

    rows: list[dict] = []

    for candidate_k in candidate_ks:
        print('=' * 72)
        print(f'Running rerank_candidate_k={candidate_k}')
        settings = replace(base_settings, rerank_candidate_k=candidate_k)
        details: list[dict] = []

        for sample in samples:
            query_vector = embedder.embed_query(sample.query)
            hits = store.search(query_vector=query_vector, top_k=max(candidate_k, max_k_needed), category=args.category)
            if reranker is not None:
                hits = reranker.rerank(sample.query, hits)[:final_top_k]
            else:
                hits = hits[:final_top_k]

            retrieved_docs = _unique_docs_in_order(hits)
            record = {
                'id': sample.sample_id,
                'query': sample.query,
                'ground_truth_doc': sample.ground_truth_doc,
                'question_type': sample.question_type,
                'retrieved_docs': retrieved_docs,
            }
            for k in ks:
                record[f'hit@{k}'] = sample.ground_truth_doc in retrieved_docs[:k]
            details.append(record)

        row = {
            'rerank_candidate_k': candidate_k,
            'final_top_k': final_top_k,
            'metrics': _compute_recall(details, ks),
            'by_question_type': _compute_type_breakdown(details, ks),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eval_file': str(eval_file),
        'index_dir': str(index_dir),
        'embedding_backend': base_settings.embedding_backend,
        'embedding_model': base_settings.embedding_model,
        'rerank_model': base_settings.rerank_model,
        'candidate_ks': candidate_ks,
        'final_top_k': final_top_k,
        'ks': ks,
        'category': args.category,
        'results': rows,
    }
    json_path = result_dir / f'rerank_candidate_experiment_{timestamp}.json'
    md_path = result_dir / f'rerank_candidate_experiment_{timestamp}.md'
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    md_path.write_text(_markdown_table(rows, ks), encoding='utf-8')

    print('=' * 72)
    print('Experiment Summary')
    print(_markdown_table(rows, ks))
    print('=' * 72)
    print(f'JSON saved to: {json_path}')
    print(f'Markdown saved to: {md_path}')


if __name__ == '__main__':
    main()
