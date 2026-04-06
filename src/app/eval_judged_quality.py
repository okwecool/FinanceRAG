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
from src.retrieve.embedder import ensure_openai

JUDGE_SYS_PROMPT = (
    '你是一个金融研报RAG系统的评测裁判。'
    '你需要根据用户问题、系统答案和检索证据，评估答案是否忠实、是否相关、是否已在首轮解决问题。'
    '如果样本要求拒答，也要判断系统是否正确拒答。'
    '你必须只输出JSON，不要输出任何解释性前缀。'
)

JUDGE_TEMPLATE = (
    '请根据下面信息做评测，并输出JSON，格式如下:\n'
    '{{\n'
    '  "faithfulness": "supported|partially_supported|unsupported",\n'
    '  "answer_relevance": "fully_relevant|partially_relevant|irrelevant",\n'
    '  "resolution": "resolved|partially_resolved|not_resolved",\n'
    '  "refusal_correct": true,\n'
    '  "rationale": "..."\n'
    '}}\n\n'
    '要求:\n'
    '1. 只能依据提供的证据评估，不能补充外部知识。\n'
    '2. 如果问题是趋势/总结题，不要求逐点精确数值，只看是否覆盖主要结论。\n'
    '3. 如果样本要求 should_refuse=true，则应判断系统是否合理拒答。\n'
    '4. 如果样本不要求拒答，则 refusal_correct 一律返回 false。\n\n'
    '问题: {query}\n\n'
    '系统答案:\n{answer}\n\n'
    '检索证据:\n{evidence}\n\n'
    '评测参考:\n{reference}\n'
)


@dataclass(slots=True)
class JudgedEvalSample:
    sample_id: str
    query: str
    question_type: str
    judge_mode: str
    ground_truth_doc: str
    ground_truth_pages: list[int]
    reference_summary_points: list[str]
    should_refuse: bool
    refusal_reason: str | None
    resolution_criteria: str | None
    notes: str


class LlmJudge:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        if not api_key:
            raise RuntimeError('DASHSCOPE_API_KEY is not configured, so judge evaluation is unavailable.')
        if not model:
            raise RuntimeError('Judge model is not configured.')

        ensure_openai()
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def judge(self, *, query: str, answer: str, evidence: str, reference: str) -> dict:
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {'role': 'system', 'content': JUDGE_SYS_PROMPT},
                {'role': 'user', 'content': JUDGE_TEMPLATE.format(query=query, answer=answer, evidence=evidence, reference=reference)},
            ],
            response_format={'type': 'json_object'},
            extra_body={'enable_thinking': False},
        )
        content = completion.choices[0].message.content or '{}'
        return self._parse_json(content)

    @staticmethod
    def _parse_json(content: str) -> dict:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', content, flags=re.DOTALL)
            if not match:
                return {}
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}


def _load_samples(eval_file: Path) -> list[JudgedEvalSample]:
    if not eval_file.exists():
        raise RuntimeError(f'Evaluation file not found: {eval_file}')

    samples: list[JudgedEvalSample] = []
    for line in eval_file.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        judge_mode = data.get('judge_mode', 'rule')
        if judge_mode != 'llm':
            continue
        samples.append(
            JudgedEvalSample(
                sample_id=data['id'],
                query=data['query'],
                question_type=data.get('question_type', 'unknown'),
                judge_mode=judge_mode,
                ground_truth_doc=data['ground_truth_doc'],
                ground_truth_pages=data.get('ground_truth_pages', []),
                reference_summary_points=data.get('reference_summary_points', []),
                should_refuse=bool(data.get('should_refuse', False)),
                refusal_reason=data.get('refusal_reason'),
                resolution_criteria=data.get('resolution_criteria'),
                notes=data.get('notes', ''),
            )
        )
    return samples


def _score_faithfulness(label: str) -> float:
    mapping = {
        'supported': 1.0,
        'partially_supported': 0.5,
        'unsupported': 0.0,
    }
    return mapping.get(label, 0.0)


def _score_relevance(label: str) -> float:
    mapping = {
        'fully_relevant': 1.0,
        'partially_relevant': 0.5,
        'irrelevant': 0.0,
    }
    return mapping.get(label, 0.0)


def _is_resolved(label: str) -> bool:
    return label == 'resolved'


def _build_reference(sample: JudgedEvalSample) -> str:
    lines: list[str] = []
    if sample.reference_summary_points:
        lines.append('reference_summary_points:')
        for point in sample.reference_summary_points:
            lines.append(f'- {point}')
    lines.append(f'should_refuse: {str(sample.should_refuse).lower()}')
    if sample.refusal_reason:
        lines.append(f'refusal_reason: {sample.refusal_reason}')
    if sample.resolution_criteria:
        lines.append(f'resolution_criteria: {sample.resolution_criteria}')
    return '\n'.join(lines)


def _build_evidence(hits) -> str:
    pieces: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        snippet = ' '.join(chunk.text.split())
        if len(snippet) > 900:
            snippet = snippet[:897] + '...'
        pieces.append(
            f'[证据 {idx}] 文件={Path(chunk.file_path).name} 页码={chunk.page_num} 类型={chunk.content_type} 相似度={hit.score:.4f}\n内容: {snippet}'
        )
    return '\n\n'.join(pieces)


def _compute_summary(details: list[dict]) -> dict[str, float]:
    sample_count = len(details)
    if sample_count == 0:
        return {
            'sample_count': 0,
            'doc_hit_rate': 0.0,
            'page_hit_rate': 0.0,
            'faithfulness': 0.0,
            'answer_relevance': 0.0,
            'first_pass_resolution_rate': 0.0,
            'refusal_correct_rate': 0.0,
            'generation_success_rate': 0.0,
            'judge_success_rate': 0.0,
        }

    refusal_samples = [item for item in details if item['should_refuse']]
    refusal_correct_rate = (
        round(sum(1 for item in refusal_samples if item.get('refusal_correct')) / len(refusal_samples), 4)
        if refusal_samples else 0.0
    )

    return {
        'sample_count': sample_count,
        'doc_hit_rate': round(sum(1 for item in details if item['doc_hit']) / sample_count, 4),
        'page_hit_rate': round(sum(1 for item in details if item['page_hit']) / sample_count, 4),
        'faithfulness': round(sum(item['faithfulness_score'] for item in details) / sample_count, 4),
        'answer_relevance': round(sum(item['answer_relevance_score'] for item in details) / sample_count, 4),
        'first_pass_resolution_rate': round(sum(1 for item in details if item['resolved']) / sample_count, 4),
        'refusal_correct_rate': refusal_correct_rate,
        'generation_success_rate': round(sum(1 for item in details if item['generation_ok']) / sample_count, 4),
        'judge_success_rate': round(sum(1 for item in details if item['judge_ok']) / sample_count, 4),
    }


def _compute_type_breakdown(details: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in details:
        grouped[item['question_type']].append(item)
    return {question_type: _compute_summary(items) for question_type, items in grouped.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate summary/trend/refusal samples with an LLM judge.')
    parser.add_argument('--eval-file', default='eval/eval_queries_summary_template.jsonl', help='Path to llm-judge eval file.')
    parser.add_argument('--index-dir', default=None, help='Override index directory.')
    parser.add_argument('--top-k', type=int, default=None, help='Final retrieval top-k.')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranker during evaluation.')
    parser.add_argument('--judge-model', default=None, help='Override judge model. Defaults to generation model.')
    parser.add_argument('--max-samples', type=int, default=None, help='Optional sample limit for debugging.')
    args = parser.parse_args()

    settings = load_settings()
    if args.no_rerank and settings.rerank_enabled:
        settings = replace(settings, rerank_enabled=False)

    eval_file = _resolve_path(args.eval_file, settings.project_root / 'eval' / 'eval_queries_summary_template.jsonl', settings.project_root)
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    top_k = args.top_k or settings.top_k
    judge_model = args.judge_model or settings.generation_model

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
    judge = LlmJudge(
        api_key=settings.dashscope_api_key or '',
        base_url=settings.dashscope_base_url,
        model=judge_model,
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

        judge_result: dict = {}
        judge_ok = False
        judge_error = None
        if generation_ok and hits:
            try:
                judge_result = judge.judge(
                    query=sample.query,
                    answer=answer,
                    evidence=_build_evidence(hits),
                    reference=_build_reference(sample),
                )
                judge_ok = True
            except Exception as exc:
                judge_error = f'{type(exc).__name__}: {exc}'

        faithfulness_label = str(judge_result.get('faithfulness', 'unsupported'))
        relevance_label = str(judge_result.get('answer_relevance', 'irrelevant'))
        resolution_label = str(judge_result.get('resolution', 'not_resolved'))
        refusal_correct = bool(judge_result.get('refusal_correct', False)) if sample.should_refuse else False

        retrieved_docs = [hit.chunk.doc_id for hit in hits]
        retrieved_pages = [hit.chunk.page_num for hit in hits if hit.chunk.doc_id == sample.ground_truth_doc]

        details.append(
            {
                'id': sample.sample_id,
                'query': sample.query,
                'question_type': sample.question_type,
                'judge_mode': sample.judge_mode,
                'ground_truth_doc': sample.ground_truth_doc,
                'ground_truth_pages': sample.ground_truth_pages,
                'notes': sample.notes,
                'should_refuse': sample.should_refuse,
                'retrieval_mode': settings.retrieval_mode,
                'rerank_enabled': reranker is not None,
                'rewrite_queries': rewrite_plan.retrieval_queries if rewrite_plan is not None else [],
                'doc_hit': sample.ground_truth_doc in retrieved_docs,
                'page_hit': any(page in sample.ground_truth_pages for page in retrieved_pages),
                'generation_ok': generation_ok,
                'generation_error': generation_error,
                'judge_ok': judge_ok,
                'judge_error': judge_error,
                'faithfulness': faithfulness_label,
                'answer_relevance': relevance_label,
                'resolution': resolution_label,
                'faithfulness_score': _score_faithfulness(faithfulness_label),
                'answer_relevance_score': _score_relevance(relevance_label),
                'resolved': _is_resolved(resolution_label),
                'refusal_correct': refusal_correct,
                'judge_rationale': judge_result.get('rationale', ''),
                'retrieved_files': [Path(hit.chunk.file_path).name for hit in hits],
                'retrieved_pages': retrieved_pages,
                'answer': answer,
            }
        )

    summary = {
        'eval_file': str(eval_file),
        'index_dir': str(index_dir),
        'retrieval_mode': settings.retrieval_mode,
        'rerank_enabled': reranker is not None,
        'judge_model': judge_model,
        'metrics': _compute_summary(details),
        'by_question_type': _compute_type_breakdown(details),
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    mode = 'no_rerank' if reranker is None else 'with_rerank'
    result_path = result_dir / f'judged_quality_eval_{mode}_{timestamp}.json'
    result_path.write_text(json.dumps({'summary': summary, 'details': details}, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=' * 72)
    print('Judged Answer Quality Evaluation')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=' * 72)
    print(f'Detailed results saved to: {result_path}')


if __name__ == '__main__':
    main()
