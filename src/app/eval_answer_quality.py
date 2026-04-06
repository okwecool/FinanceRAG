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
class AnswerQualitySample:
    sample_id: str
    query: str
    ground_truth_doc: str
    question_type: str
    judge_mode: str
    ground_truth_pages: list[int]
    expected_values: dict[str, dict[str, str]]
    notes: str


REFUSAL_PATTERNS = [
    '无法确认',
    '暂时无法确认',
    '证据不足',
    '资料不足',
    '现有证据不足',
]


def _load_samples(eval_file: Path) -> list[AnswerQualitySample]:
    if not eval_file.exists():
        raise RuntimeError(f'Evaluation file not found: {eval_file}')

    samples: list[AnswerQualitySample] = []
    for line in eval_file.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        expected_values = data.get('expected_values') or data.get('expected_answer') or {}
        judge_mode = data.get('judge_mode', 'rule')
        if judge_mode != 'rule':
            continue
        if not expected_values:
            continue
        samples.append(
            AnswerQualitySample(
                sample_id=data['id'],
                query=data['query'],
                ground_truth_doc=data['ground_truth_doc'],
                question_type=data.get('question_type', 'unknown'),
                judge_mode=judge_mode,
                ground_truth_pages=data.get('ground_truth_pages', []),
                expected_values=expected_values,
                notes=data.get('notes', ''),
            )
        )
    return samples


def _normalize_text(text: str) -> str:
    text = text.replace('：', ':').replace('（', '(').replace('）', ')')
    text = text.replace('，', ',').replace('；', ';').replace('。', '.')
    text = re.sub(r'\s+', '', text)
    return text.lower()


def _contains_refusal(answer: str) -> bool:
    compact = _normalize_text(answer)
    return any(_normalize_text(pattern) in compact for pattern in REFUSAL_PATTERNS)


def _entity_value_in_answer(answer: str, entity: str, value: str) -> bool:
    compact_answer = _normalize_text(answer)
    compact_entity = _normalize_text(entity)
    compact_value = _normalize_text(value)
    idx = compact_answer.find(compact_entity)
    if idx == -1:
        return False
    window = compact_answer[idx : idx + 200]
    return compact_value in window


def _entity_value_in_hits(entity: str, value: str, hit_texts: list[str]) -> bool:
    compact_entity = _normalize_text(entity)
    compact_value = _normalize_text(value)
    for text in hit_texts:
        compact = _normalize_text(text)
        idx = compact.find(compact_entity)
        if idx == -1:
            continue
        window = compact[idx : idx + 240]
        if compact_value in window:
            return True
    return False


def _compute_summary(details: list[dict]) -> dict[str, float]:
    sample_count = len(details)
    if sample_count == 0:
        return {
            'sample_count': 0,
            'doc_hit_rate': 0.0,
            'page_hit_rate': 0.0,
            'answer_pair_coverage': 0.0,
            'supported_answer_precision': 0.0,
            'first_pass_resolution_rate': 0.0,
            'generation_success_rate': 0.0,
            'refusal_rate': 0.0,
        }

    total_pairs = sum(item['pair_total'] for item in details)
    total_answered_pairs = sum(item['answered_pair_count'] for item in details)
    total_supported_pairs = sum(item['supported_pair_count'] for item in details)

    return {
        'sample_count': sample_count,
        'doc_hit_rate': round(sum(1 for item in details if item['doc_hit']) / sample_count, 4),
        'page_hit_rate': round(sum(1 for item in details if item['page_hit']) / sample_count, 4),
        'answer_pair_coverage': round(total_answered_pairs / total_pairs, 4) if total_pairs else 0.0,
        'supported_answer_precision': round(total_supported_pairs / total_answered_pairs, 4) if total_answered_pairs else 0.0,
        'first_pass_resolution_rate': round(sum(1 for item in details if item['all_pairs_answered']) / sample_count, 4),
        'generation_success_rate': round(sum(1 for item in details if item['generation_ok']) / sample_count, 4),
        'refusal_rate': round(sum(1 for item in details if item['refused']) / sample_count, 4),
    }


def _compute_type_breakdown(details: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in details:
        grouped[item['question_type']].append(item)
    return {question_type: _compute_summary(items) for question_type, items in grouped.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate answer quality for rule-based FinanceRAG eval sets.')
    parser.add_argument('--eval-file', default='eval/eval_queries_table_multi_entity.jsonl', help='Path to eval file.')
    parser.add_argument('--index-dir', default=None, help='Override index directory.')
    parser.add_argument('--top-k', type=int, default=None, help='Final retrieval top-k.')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranker during evaluation.')
    parser.add_argument('--max-samples', type=int, default=None, help='Optional sample limit for debugging.')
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
    generator = QwenAnswerGenerator(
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
        try:
            if hits:
                answer = generator.answer(query=sample.query, hits=hits)
                generation_ok = True
        except Exception as exc:
            generation_error = f'{type(exc).__name__}: {exc}'

        hit_texts = [hit.chunk.text for hit in hits]
        retrieved_docs = [hit.chunk.doc_id for hit in hits]
        retrieved_pages = [hit.chunk.page_num for hit in hits if hit.chunk.doc_id == sample.ground_truth_doc]

        answered_pair_count = 0
        supported_pair_count = 0
        pair_total = sum(len(field_map) for field_map in sample.expected_values.values())
        pair_results: dict[str, dict[str, dict[str, object]]] = {}

        for entity, field_map in sample.expected_values.items():
            field_results: dict[str, dict[str, object]] = {}
            for field_label, expected_value in field_map.items():
                answered = generation_ok and _entity_value_in_answer(answer, entity, expected_value)
                supported = answered and _entity_value_in_hits(entity, expected_value, hit_texts)
                if answered:
                    answered_pair_count += 1
                if supported:
                    supported_pair_count += 1
                field_results[field_label] = {
                    'expected_value': expected_value,
                    'answered': answered,
                    'supported': supported,
                }
            pair_results[entity] = field_results

        refused = _contains_refusal(answer) if generation_ok else False
        all_pairs_answered = generation_ok and answered_pair_count == pair_total
        supported_answer_precision = round(supported_pair_count / answered_pair_count, 4) if answered_pair_count else 0.0
        answer_pair_coverage = round(answered_pair_count / pair_total, 4) if pair_total else 0.0

        details.append(
            {
                'id': sample.sample_id,
                'query': sample.query,
                'question_type': sample.question_type,
                'judge_mode': sample.judge_mode,
                'ground_truth_doc': sample.ground_truth_doc,
                'ground_truth_pages': sample.ground_truth_pages,
                'notes': sample.notes,
                'retrieval_mode': settings.retrieval_mode,
                'rerank_enabled': reranker is not None,
                'rewrite_queries': rewrite_plan.retrieval_queries if rewrite_plan is not None else [],
                'doc_hit': sample.ground_truth_doc in retrieved_docs,
                'page_hit': any(page in sample.ground_truth_pages for page in retrieved_pages),
                'pair_total': pair_total,
                'answered_pair_count': answered_pair_count,
                'supported_pair_count': supported_pair_count,
                'all_pairs_answered': all_pairs_answered,
                'supported_answer_precision': supported_answer_precision,
                'answer_pair_coverage': answer_pair_coverage,
                'first_pass_resolved': all_pairs_answered,
                'refused': refused,
                'generation_ok': generation_ok,
                'generation_error': generation_error,
                'retrieved_files': [Path(hit.chunk.file_path).name for hit in hits],
                'retrieved_pages': retrieved_pages,
                'answer': answer,
                'pair_results': pair_results,
            }
        )

    summary = {
        'eval_file': str(eval_file),
        'index_dir': str(index_dir),
        'retrieval_mode': settings.retrieval_mode,
        'rerank_enabled': reranker is not None,
        'metrics': _compute_summary(details),
        'by_question_type': _compute_type_breakdown(details),
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    mode = 'no_rerank' if reranker is None else 'with_rerank'
    result_path = result_dir / f'answer_quality_eval_{mode}_{timestamp}.json'
    result_path.write_text(json.dumps({'summary': summary, 'details': details}, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=' * 72)
    print('Answer Quality Evaluation')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=' * 72)
    print(f'Detailed results saved to: {result_path}')


if __name__ == '__main__':
    main()
