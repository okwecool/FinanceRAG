from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from src.app.ask import _infer_category, _resolve_path, _retrieve_hits
from src.config import load_settings
from src.generate import QwenAnswerGenerator
from src.retrieve import LocalBM25Retriever, LocalVectorIndex, create_embedder, create_query_rewriter, create_reranker


@dataclass(slots=True)
class MultiEntityEvalSample:
    sample_id: str
    query: str
    ground_truth_doc: str
    question_type: str
    table_title: str | None
    ground_truth_pages: list[int]
    expected_values: dict[str, dict[str, str]]
    answer_hint: str
    notes: str


def _load_samples(eval_file: Path) -> list[MultiEntityEvalSample]:
    if not eval_file.exists():
        raise RuntimeError(f'Evaluation file not found: {eval_file}')

    samples: list[MultiEntityEvalSample] = []
    for line in eval_file.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        samples.append(
            MultiEntityEvalSample(
                sample_id=data['id'],
                query=data['query'],
                ground_truth_doc=data['ground_truth_doc'],
                question_type=data.get('question_type', 'table_multi_value'),
                table_title=data.get('table_title'),
                ground_truth_pages=data.get('ground_truth_pages', []),
                expected_values=data.get('expected_values', {}),
                answer_hint=data.get('answer_hint', ''),
                notes=data.get('notes', ''),
            )
        )
    return samples


def _normalize_text(text: str) -> str:
    text = text.replace('：', ':').replace('（', '(').replace('）', ')')
    text = text.replace('，', ',').replace('；', ';').replace('。', '.')
    text = re.sub(r'\s+', '', text)
    return text.lower()


def _entity_value_in_answer(answer: str, entity: str, value: str) -> bool:
    compact_answer = _normalize_text(answer)
    compact_entity = _normalize_text(entity)
    compact_value = _normalize_text(value)
    idx = compact_answer.find(compact_entity)
    if idx == -1:
        return False
    window = compact_answer[idx : idx + 160]
    return compact_value in window


def _entity_in_hits(entity: str, hit_texts: list[str]) -> bool:
    return any(entity in text for text in hit_texts)


def _compute_summary(details: list[dict]) -> dict[str, float]:
    sample_count = len(details)
    if sample_count == 0:
        return {
            'sample_count': 0,
            'doc_hit_rate': 0.0,
            'page_hit_rate': 0.0,
            'entity_recall': 0.0,
            'answer_pair_coverage': 0.0,
            'full_answer_rate': 0.0,
            'generation_success_rate': 0.0,
        }

    total_entity_pairs = sum(item['entity_pair_total'] for item in details)
    total_entities = sum(item['entity_total'] for item in details)

    return {
        'sample_count': sample_count,
        'doc_hit_rate': round(sum(1 for item in details if item['doc_hit']) / sample_count, 4),
        'page_hit_rate': round(sum(1 for item in details if item['page_hit']) / sample_count, 4),
        'entity_recall': round(sum(item['entity_hit_count'] for item in details) / total_entities, 4) if total_entities else 0.0,
        'answer_pair_coverage': round(sum(item['answer_pair_hit_count'] for item in details) / total_entity_pairs, 4) if total_entity_pairs else 0.0,
        'full_answer_rate': round(sum(1 for item in details if item['all_pairs_answered']) / sample_count, 4),
        'generation_success_rate': round(sum(1 for item in details if item['generation_ok']) / sample_count, 4),
    }


def _compute_type_breakdown(details: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in details:
        grouped[item['question_type']].append(item)
    return {question_type: _compute_summary(items) for question_type, items in grouped.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate multi-entity table QA coverage for FinanceRAG.')
    parser.add_argument('--eval-file', default='eval/eval_queries_table_multi_entity.jsonl', help='Path to multi-entity table eval set.')
    parser.add_argument('--index-dir', default=None, help='Override index directory.')
    parser.add_argument('--top-k', type=int, default=None, help='Final retrieval top-k.')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranker during evaluation.')
    parser.add_argument('--skip-generation', action='store_true', help='Only evaluate retrieval/entity coverage, skip answer generation.')
    parser.add_argument('--max-samples', type=int, default=None, help='Optional limit for debugging.')
    args = parser.parse_args()

    settings = load_settings()
    if args.no_rerank and settings.rerank_enabled:
        settings = replace(settings, rerank_enabled=False)

    eval_file = _resolve_path(args.eval_file, settings.project_root / 'eval' / 'eval_queries_table_multi_entity.jsonl', settings.project_root)
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    top_k = args.top_k or settings.top_k

    result_dir = settings.project_root / 'eval' / 'results'
    result_dir.mkdir(parents=True, exist_ok=True)

    samples = _load_samples(eval_file)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    query_rewriter = create_query_rewriter(settings)
    store = LocalVectorIndex(index_dir=index_dir)
    chunks = store.load_chunks()
    bm25 = LocalBM25Retriever(chunks)
    generator = None if args.skip_generation else QwenAnswerGenerator(
        api_key=settings.dashscope_api_key or '',
        base_url=settings.dashscope_base_url,
        model=settings.generation_model,
        context_char_limit=settings.context_char_limit,
    )

    details: list[dict] = []
    for sample in samples:
        category = _infer_category(sample.query)
        hits, rewrite_plan = _retrieve_hits(sample.query, store, bm25, settings, top_k, category, embedder, query_rewriter)
        if not hits and category is not None:
            hits, rewrite_plan = _retrieve_hits(sample.query, store, bm25, settings, top_k, None, embedder, query_rewriter)
            category = None
        if reranker is not None and hits:
            hits = reranker.rerank(sample.query, hits)[:top_k]
        else:
            hits = hits[:top_k]

        answer = ''
        generation_ok = False
        generation_error = None
        if generator is not None and hits:
            try:
                answer = generator.answer(query=sample.query, hits=hits)
                generation_ok = True
            except Exception as exc:  # pragma: no cover - resilience path
                generation_error = f'{type(exc).__name__}: {exc}'
        elif generator is None:
            generation_ok = False

        retrieved_docs = [hit.chunk.doc_id for hit in hits]
        retrieved_pages = [hit.chunk.page_num for hit in hits if hit.chunk.doc_id == sample.ground_truth_doc]
        retrieved_texts = [hit.chunk.text for hit in hits]

        entity_hit_count = 0
        entity_total = len(sample.expected_values)
        answer_pair_hit_count = 0
        entity_pair_total = sum(len(field_map) for field_map in sample.expected_values.values())

        entity_results: dict[str, dict[str, object]] = {}
        for entity, field_map in sample.expected_values.items():
            entity_in_hits = _entity_in_hits(entity, retrieved_texts)
            if entity_in_hits:
                entity_hit_count += 1
            pair_results: dict[str, bool] = {}
            for field_label, expected_value in field_map.items():
                covered = generation_ok and _entity_value_in_answer(answer, entity, expected_value)
                pair_results[field_label] = covered
                if covered:
                    answer_pair_hit_count += 1
            entity_results[entity] = {
                'retrieved': entity_in_hits,
                'pair_hits': pair_results,
                'expected': field_map,
            }

        details.append(
            {
                'id': sample.sample_id,
                'query': sample.query,
                'question_type': sample.question_type,
                'ground_truth_doc': sample.ground_truth_doc,
                'ground_truth_pages': sample.ground_truth_pages,
                'table_title': sample.table_title,
                'notes': sample.notes,
                'retrieval_mode': settings.retrieval_mode,
                'rerank_enabled': reranker is not None,
                'doc_hit': sample.ground_truth_doc in retrieved_docs,
                'page_hit': any(page in sample.ground_truth_pages for page in retrieved_pages),
                'entity_hit_count': entity_hit_count,
                'entity_total': entity_total,
                'entity_pair_total': entity_pair_total,
                'answer_pair_hit_count': answer_pair_hit_count,
                'all_pairs_answered': generation_ok and answer_pair_hit_count == entity_pair_total,
                'generation_ok': generation_ok,
                'generation_error': generation_error,
                'retrieved_files': [Path(hit.chunk.file_path).name for hit in hits],
                'retrieved_pages': retrieved_pages,
                'answer': answer,
                'answer_hint': sample.answer_hint,
                'entity_results': entity_results,
                'rewrite_queries': rewrite_plan.retrieval_queries if rewrite_plan is not None else [],
            }
        )

    summary = {
        'eval_file': str(eval_file),
        'index_dir': str(index_dir),
        'retrieval_mode': settings.retrieval_mode,
        'rerank_enabled': reranker is not None,
        'skip_generation': args.skip_generation,
        'metrics': _compute_summary(details),
        'by_question_type': _compute_type_breakdown(details),
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    mode = 'retrieval_only' if args.skip_generation else ('no_rerank' if reranker is None else 'with_rerank')
    result_path = result_dir / f'multi_entity_table_eval_{mode}_{timestamp}.json'
    result_path.write_text(json.dumps({'summary': summary, 'details': details}, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=' * 72)
    print('Multi-Entity Table QA Evaluation')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=' * 72)
    print(f'Detailed results saved to: {result_path}')


if __name__ == '__main__':
    main()
