from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.app.eval_recall import _compute_recall, _compute_type_breakdown, _load_eval_samples, _unique_docs_in_order
from src.config import load_settings
from src.ingest import build_corpus
from src.retrieve import LocalVectorIndex, create_embedder


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _markdown_table(rows: list[dict], ks: list[int]) -> str:
    headers = ['chunk_size', 'chunk_overlap', 'chunk_count', 'build_seconds'] + [f'Recall@{k}' for k in ks]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for row in rows:
        values = [
            str(row['chunk_size']),
            str(row['chunk_overlap']),
            str(row['chunk_count']),
            f"{row['build_seconds']:.2f}",
        ]
        values.extend(f"{row['metrics'][f'Recall@{k}']:.4f}" for k in ks)
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run chunk overlap experiments for FinanceRAG.')
    parser.add_argument('--overlaps', default='0,100,200', help='Comma-separated overlap values.')
    parser.add_argument('--chunk-size', type=int, default=None, help='Chunk size to use for all overlap experiments.')
    parser.add_argument('--eval-file', default='eval/eval_queries.jsonl', help='Path to eval queries file.')
    parser.add_argument('--ks', default='1,3,5,10', help='Comma-separated Recall@K values.')
    parser.add_argument('--max-k', type=int, default=10, help='Maximum retrieval depth.')
    parser.add_argument('--index-root', default='artifacts/experiments_overlap', help='Root directory for experiment indexes.')
    args = parser.parse_args()

    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    base_settings = load_settings()
    project_root = base_settings.project_root
    eval_file = _resolve_path(args.eval_file, project_root / 'eval' / 'eval_queries.jsonl', project_root)
    index_root = _resolve_path(args.index_root, project_root / 'artifacts' / 'experiments_overlap', project_root)
    result_dir = project_root / 'eval' / 'results'
    result_dir.mkdir(parents=True, exist_ok=True)
    index_root.mkdir(parents=True, exist_ok=True)

    overlaps = [int(part.strip()) for part in args.overlaps.split(',') if part.strip()]
    ks = sorted({int(part.strip()) for part in args.ks.split(',') if part.strip()})
    max_k = max(max(ks, default=0), args.max_k)
    samples = _load_eval_samples(eval_file)

    effective_chunk_size = args.chunk_size if args.chunk_size is not None else base_settings.chunk_size
    embedder = create_embedder(base_settings)
    rows: list[dict] = []

    for overlap in overlaps:
        print('=' * 72)
        print(f'Running chunk_size={effective_chunk_size}, chunk_overlap={overlap}')
        settings = replace(base_settings, chunk_size=effective_chunk_size, chunk_overlap=overlap)
        index_dir = index_root / f'chunk_{effective_chunk_size}_overlap_{overlap}'

        build_start = time.time()
        chunks = build_corpus(settings.pdf_root, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
        if not chunks:
            raise RuntimeError(f'No chunks extracted for overlap={overlap}')
        vectors = embedder.embed_texts(chunk.text for chunk in chunks)
        manifest = LocalVectorIndex(index_dir=index_dir).save(chunks, vectors)
        build_seconds = time.time() - build_start

        store = LocalVectorIndex(index_dir=index_dir)
        details: list[dict] = []
        for sample in samples:
            query_vector = embedder.embed_query(sample.query)
            hits = store.search(query_vector=query_vector, top_k=max_k)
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
            'chunk_size': effective_chunk_size,
            'chunk_overlap': overlap,
            'chunk_count': manifest['chunk_count'],
            'dimension': manifest['dimension'],
            'index_backend': manifest['backend'],
            'build_seconds': round(build_seconds, 2),
            'metrics': _compute_recall(details, ks),
            'by_question_type': _compute_type_breakdown(details, ks),
            'index_dir': str(index_dir),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'eval_file': str(eval_file),
        'embedding_backend': base_settings.embedding_backend,
        'embedding_model': base_settings.embedding_model,
        'chunk_size': effective_chunk_size,
        'overlaps': overlaps,
        'ks': ks,
        'results': rows,
    }
    json_path = result_dir / f'overlap_experiment_{timestamp}.json'
    md_path = result_dir / f'overlap_experiment_{timestamp}.md'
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
