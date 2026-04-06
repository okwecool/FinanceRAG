from __future__ import annotations

import argparse
import math
import re
from dataclasses import replace
from pathlib import Path

from src.app.session_state import (
    clear_conversation_state,
    extract_metric_candidates,
    extract_time_refs,
    load_conversation_state,
    merge_state,
    save_conversation_state,
)
from src.config import load_settings
from src.generate import QwenAnswerGenerator
from src.models import SearchHit
from src.retrieve import (
    LocalBM25Retriever,
    LocalVectorIndex,
    QueryRewritePlan,
    create_embedder,
    create_query_rewriter,
    create_reranker,
)

CATEGORY_KEYWORDS = {
    'Software': ['软件', '互联网', 'agent', '大模型', 'ai', '应用'],
    'Automobile': ['汽车', '乘用车', '商用车', '智驾', 'robotaxi', '新能源车'],
    'ELectronic': ['电子', '消费电子', '手机', '苹果', '面板', '可穿戴'],
    'Semi-Conductor': ['半导体', '芯片', '晶圆', '存储', '算力', 'gpu', 'cpu'],
}

NUMERIC_HINTS = ['多少', '几', '同比', '增长', '收入', '利润', '规模', '市盈率', 'pe', '估值', '金额', '销量', '增速', '交付量', 'eps']
FIGURE_HINTS = ['走势', '趋势', '曲线', '图', '图表', '变化', '历史', '历年', '月度', '季度', '年度']
SUMMARY_HINTS = ['走势', '趋势', '变化', '如何', '怎么看', '主要', '概括', '总结', '原因', '影响', '展望', '判断', '分析']
FACT_HINTS = ['多少', '几', '分别', '同比', '增长', '收入', '利润', '规模', '市盈率', 'pe', 'eps', '交付量', '销量', '股价', '金额']
FOLLOW_UP_HINTS = ['那', '那么', '还有', '另外', '对应', '同比', '增速', '增长', '今年', '明年', '后年']
ENTITY_STOPWORDS = {
    '根据', '请问', '请', '一下', '分别', '哪些', '多少', '什么', '重点公司', '重点关注公司', '重点公司表', '重点关注公司表',
    '投资评级表', '盈利预测表', '估值表', '重点公司一览表', '一览表', '公司表', '表中', '表里', '预测表', '销量预测表',
    '车企销量预测表', '重点公司估值表', '行业研究', '行业投资策略', '年度策略', '行业周报', '主线周报', '周报',
}


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _truncate(text: str, limit: int = 220) -> str:
    compact = ' '.join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + '...'


def _infer_category(query: str) -> str | None:
    lowered = query.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return category
    return None


def _extract_title_candidates(query: str) -> list[str]:
    candidates: list[str] = []

    for match in re.findall(r'《([^》]{2,40})》', query):
        value = match.strip()
        if value:
            candidates.append(value)

    prefix_patterns = [
        r'([^，。！？；\s]{4,40})里',
        r'([^，。！？；\s]{4,40})中',
        r'根据([^，。！？；]{4,40})',
    ]
    for pattern in prefix_patterns:
        match = re.search(pattern, query)
        if not match:
            continue
        value = match.group(1).strip('“”"《》 ')
        value = re.sub(r'^(根据|关于)', '', value)
        if len(value) >= 4:
            candidates.append(value)

    cleaned: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate in seen:
            continue
        seen.add(candidate)
        cleaned.append(candidate)
    return cleaned


def _extract_entity_candidates(query: str) -> list[str]:
    text = re.sub(r'《[^》]+》', ' ', query)
    text = text.replace('（', '(').replace('）', ')')
    segments: list[str] = []

    for splitter in ['，', ',', '：', ':']:
        if splitter in text:
            segments.append(text.split(splitter)[-1])
    segments.append(text)

    candidates: list[str] = []
    for segment in segments:
        if '的' not in segment:
            continue
        prefix = segment.split('的', 1)[0]
        prefix = re.sub(r'^(根据|请问|请|在|从)', '', prefix).strip()
        if not prefix:
            continue
        normalized = prefix.replace('以及', '、').replace('及', '、').replace('和', '、').replace('与', '、')
        for token in normalized.split('、'):
            token = token.strip(' ，。！？；:：()（）[]【】"“”')
            if len(token) < 2 or len(token) > 20:
                continue
            if any(stop in token for stop in ENTITY_STOPWORDS):
                continue
            if token not in candidates:
                candidates.append(token)
    return candidates


def _needs_table_boost(query: str) -> bool:
    lowered = query.lower()
    return any(hint in lowered for hint in NUMERIC_HINTS)


def _needs_figure_boost(query: str) -> bool:
    lowered = query.lower()
    return any(hint in lowered for hint in FIGURE_HINTS)


def _should_enable_query_rewrite(query: str) -> bool:
    lowered = query.lower()
    has_summary_hint = any(hint in lowered for hint in SUMMARY_HINTS)
    has_fact_hint = any(hint in lowered for hint in FACT_HINTS)
    if has_summary_hint and not has_fact_hint:
        return True
    if any(hint in lowered for hint in ['走势', '趋势', '变化', '怎么看']):
        return True
    return False


def _looks_like_follow_up(query: str) -> bool:
    lowered = query.lower()
    if any(hint in lowered for hint in FOLLOW_UP_HINTS):
        return True
    return len(query.strip()) <= 12


def _build_conversation_summary(state) -> str | None:
    if state is None:
        return None
    parts: list[str] = []
    if state.topic_summary:
        parts.append(state.topic_summary)
    if state.last_answer_summary:
        parts.append(f'上轮结论={state.last_answer_summary}')
    if state.resolved_facts:
        parts.append(f'已确认事实={"；".join(state.resolved_facts[:3])}')
    if state.open_questions:
        parts.append(f'待解决={"；".join(state.open_questions[:2])}')
    return '；'.join(parts) if parts else None


def _build_session_augmented_query(query: str, state) -> tuple[str, str | None]:
    conversation_summary = _build_conversation_summary(state)
    if state is None:
        return query, conversation_summary

    explicit_entities = _extract_entity_candidates(query)
    explicit_metrics = extract_metric_candidates(query)
    explicit_time_refs = extract_time_refs(query)
    follow_up = _looks_like_follow_up(query)
    additions: list[str] = []

    if (follow_up or not explicit_entities) and state.entities and not explicit_entities:
        additions.extend(state.entities[:4])
    if (follow_up or not explicit_metrics) and state.metrics and not explicit_metrics:
        additions.extend(state.metrics[:3])
    if follow_up and state.time_refs and not explicit_time_refs:
        additions.extend(state.time_refs[:3])

    if not additions:
        return query, conversation_summary

    unique_additions: list[str] = []
    lowered_query = query.lower()
    for item in additions:
        if item.lower() in lowered_query or item in unique_additions:
            continue
        unique_additions.append(item)
    if not unique_additions:
        return query, conversation_summary
    return f"{query} {' '.join(unique_additions)}", conversation_summary


def _content_priority(hit: SearchHit) -> int:
    content_type = hit.chunk.content_type
    if content_type == 'table_row':
        return 4
    if content_type == 'table':
        return 3
    if content_type == 'figure':
        return 2
    return 1


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _apply_rule_boosts(query: str, hits: list[SearchHit], settings) -> list[SearchHit]:
    if not hits:
        return hits

    title_candidates = _extract_title_candidates(query)
    lowered_titles = [title.lower() for title in title_candidates]
    table_boost_on = _needs_table_boost(query)
    figure_boost_on = _needs_figure_boost(query)

    title_docs: set[str] = set()
    for hit in hits:
        chunk_text = hit.chunk.text.lower()
        if any(title in chunk_text for title in lowered_titles):
            title_docs.add(hit.chunk.doc_id)

    boosted_hits: list[SearchHit] = []
    for hit in hits:
        boosted = SearchHit(score=hit.score, chunk=hit.chunk, rerank_score=hit.rerank_score)
        if table_boost_on and hit.chunk.content_type.startswith('table'):
            boosted.score += settings.table_boost
        if figure_boost_on and hit.chunk.content_type == 'figure':
            boosted.score += settings.table_boost * 0.85
        if title_docs and hit.chunk.doc_id in title_docs:
            boosted.score += settings.title_boost
        elif lowered_titles and any(title in hit.chunk.text.lower() for title in lowered_titles):
            boosted.score += settings.title_boost
        boosted_hits.append(boosted)

    return sorted(boosted_hits, key=lambda item: item.score, reverse=True)


def _merge_entity_candidates(query: str, extra_entities: list[str] | None = None) -> list[str]:
    entities = _extract_entity_candidates(query)
    for item in extra_entities or []:
        if item and item not in entities:
            entities.append(item)
    return entities


def _entity_match_score(hit: SearchHit, entity: str, time_refs: list[str] | None = None, metrics: list[str] | None = None) -> tuple[int, int, int, float]:
    text = hit.chunk.text
    has_entity = entity in text
    has_time = any(time_ref in text for time_ref in (time_refs or []))
    has_metric = any(metric in text for metric in (metrics or []))
    return (1 if has_entity else 0, 1 if has_time else 0, 1 if has_metric else 0, _content_priority(hit) + hit.score)


def _enforce_entity_coverage(query: str, hits: list[SearchHit], extra_entities: list[str] | None = None, preferred_time_refs: list[str] | None = None, preferred_metrics: list[str] | None = None) -> list[SearchHit]:
    entities = _merge_entity_candidates(query, extra_entities)
    if len(entities) < 2 or not hits:
        return hits

    selected: list[SearchHit] = []
    selected_ids: set[str] = set()

    for entity in entities:
        matched = [hit for hit in hits if entity in hit.chunk.text]
        if not matched:
            continue
        best = max(matched, key=lambda item: _entity_match_score(item, entity, preferred_time_refs, preferred_metrics))
        if best.chunk.chunk_id in selected_ids:
            continue
        selected.append(best)
        selected_ids.add(best.chunk.chunk_id)

    if not selected:
        return hits

    remaining = [hit for hit in hits if hit.chunk.chunk_id not in selected_ids]
    return selected + remaining


def _enforce_figure_presence(query: str, hits: list[SearchHit]) -> list[SearchHit]:
    if not _needs_figure_boost(query) or not hits:
        return hits

    best_figure = None
    for hit in hits:
        if hit.chunk.content_type == 'figure':
            best_figure = hit
            break
    if best_figure is None:
        return hits
    if hits[0].chunk.chunk_id == best_figure.chunk.chunk_id:
        return hits

    remaining = [hit for hit in hits if hit.chunk.chunk_id != best_figure.chunk.chunk_id]
    return [best_figure] + remaining


def _hybrid_merge(dense_hits: list[SearchHit], bm25_hits: list[SearchHit], top_k: int, alpha: float) -> list[SearchHit]:
    doc_map: dict[str, SearchHit] = {}

    def normalized_scores(hits: list[SearchHit]) -> dict[str, float]:
        if not hits:
            return {}
        values = [hit.score for hit in hits]
        min_v = min(values)
        max_v = max(values)
        if max_v - min_v < 1e-8:
            return {hit.chunk.chunk_id: 1.0 for hit in hits}
        return {hit.chunk.chunk_id: (hit.score - min_v) / (max_v - min_v) for hit in hits}

    dense_norm = normalized_scores(dense_hits)
    bm25_norm = normalized_scores(bm25_hits)

    for hit in dense_hits:
        merged = SearchHit(score=0.0, chunk=hit.chunk)
        merged.score = alpha * dense_norm.get(hit.chunk.chunk_id, 0.0)
        doc_map[hit.chunk.chunk_id] = merged

    for hit in bm25_hits:
        existing = doc_map.get(hit.chunk.chunk_id)
        if existing is None:
            existing = SearchHit(score=0.0, chunk=hit.chunk)
            doc_map[hit.chunk.chunk_id] = existing
        existing.score += (1 - alpha) * bm25_norm.get(hit.chunk.chunk_id, 0.0)

    merged_hits = sorted(doc_map.values(), key=lambda item: item.score, reverse=True)
    return merged_hits[:top_k]


def _retrieve_hits_single(query: str, query_vector: list[float], store: LocalVectorIndex, bm25: LocalBM25Retriever, settings, top_k: int, category: str | None, extra_entities: list[str] | None = None, preferred_time_refs: list[str] | None = None, preferred_metrics: list[str] | None = None) -> list[SearchHit]:
    retrieval_mode = settings.retrieval_mode.lower()
    entity_candidates = _merge_entity_candidates(query, extra_entities)
    dense_candidate_k = max(top_k, settings.dense_candidate_k, settings.rerank_candidate_k if settings.rerank_enabled else top_k)
    if len(entity_candidates) >= 2:
        dense_candidate_k = max(dense_candidate_k, top_k + len(entity_candidates) * 4, 20)
    if _needs_figure_boost(query):
        dense_candidate_k = max(dense_candidate_k, top_k + 5, 15)

    if retrieval_mode == 'dense':
        hits = store.search(query_vector=query_vector, top_k=dense_candidate_k, category=category)
    elif retrieval_mode == 'bm25':
        hits = bm25.search(query=query, top_k=dense_candidate_k, category=category)
    elif retrieval_mode == 'hybrid':
        dense_hits = store.search(query_vector=query_vector, top_k=dense_candidate_k, category=category)
        bm25_hits = bm25.search(query=query, top_k=dense_candidate_k, category=category)
        hits = _hybrid_merge(dense_hits, bm25_hits, dense_candidate_k, settings.hybrid_alpha)
    else:
        raise RuntimeError(f'Unsupported retrieval mode: {settings.retrieval_mode}')

    hits = _apply_rule_boosts(query, hits, settings)
    hits = _enforce_entity_coverage(query, hits, extra_entities, preferred_time_refs, preferred_metrics)
    hits = _enforce_figure_presence(query, hits)
    return hits


def _build_rewrite_plan(query: str, embedder, query_rewriter, settings) -> QueryRewritePlan | None:
    if query_rewriter is None:
        return None

    try:
        plan = query_rewriter.rewrite(query)
    except Exception:
        return None
    if not plan.need_expansion or not plan.retrieval_queries:
        return plan

    original_vector = embedder.embed_query(query)
    accepted_queries: list[str] = []
    for candidate in plan.retrieval_queries:
        candidate_vector = embedder.embed_query(candidate)
        similarity = _cosine_similarity(original_vector, candidate_vector)
        if similarity >= settings.query_rewrite_similarity_threshold and candidate not in accepted_queries:
            accepted_queries.append(candidate)

    return QueryRewritePlan(
        need_expansion=bool(accepted_queries),
        intent=plan.intent,
        entities=plan.entities,
        time_refs=plan.time_refs,
        metrics=plan.metrics,
        retrieval_queries=accepted_queries,
    )


def _merge_hits_by_query(query_hits: list[tuple[str, list[SearchHit]]], top_k: int) -> list[SearchHit]:
    merged: dict[str, SearchHit] = {}
    for query_index, (_, hits) in enumerate(query_hits):
        decay = 1.0 if query_index == 0 else 0.97
        for rank, hit in enumerate(hits):
            adjusted_score = hit.score * decay - rank * 1e-4
            existing = merged.get(hit.chunk.chunk_id)
            if existing is None or adjusted_score > existing.score:
                merged[hit.chunk.chunk_id] = SearchHit(score=adjusted_score, chunk=hit.chunk, rerank_score=hit.rerank_score)
    return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:top_k]


def _retrieve_hits(query: str, store: LocalVectorIndex, bm25: LocalBM25Retriever, settings, top_k: int, category: str | None, embedder, query_rewriter=None, extra_entities: list[str] | None = None, preferred_time_refs: list[str] | None = None, preferred_metrics: list[str] | None = None) -> tuple[list[SearchHit], QueryRewritePlan | None]:
    active_rewriter = query_rewriter if _should_enable_query_rewrite(query) else None
    rewrite_plan = _build_rewrite_plan(query, embedder, active_rewriter, settings)
    retrieval_queries = [query]
    if rewrite_plan is not None:
        retrieval_queries.extend(rewrite_plan.retrieval_queries)

    query_hits: list[tuple[str, list[SearchHit]]] = []
    for retrieval_query in retrieval_queries:
        query_vector = embedder.embed_query(retrieval_query)
        hits = _retrieve_hits_single(retrieval_query, query_vector, store, bm25, settings, top_k, category, extra_entities=extra_entities, preferred_time_refs=preferred_time_refs, preferred_metrics=preferred_metrics)
        query_hits.append((retrieval_query, hits))

    merged_hits = _merge_hits_by_query(query_hits, top_k=max(top_k, settings.dense_candidate_k))
    return merged_hits, rewrite_plan


def main() -> None:
    parser = argparse.ArgumentParser(description='Ask question against the local FinanceRAG index.')
    parser.add_argument('--query', required=True, help='Question to ask.')
    parser.add_argument('--top-k', type=int, default=None, help='Final retrieval top-k after reranking.')
    parser.add_argument('--index-dir', dest='index_dir', default=None, help='Override index directory.')
    parser.add_argument(
        '--category',
        choices=['Software', 'Automobile', 'ELectronic', 'Semi-Conductor'],
        default=None,
        help='Optional category filter for retrieval.',
    )
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranking for this query.')
    parser.add_argument('--session-id', default=None, help='Optional session id for multi-turn structured cache.')
    parser.add_argument('--reset-session', action='store_true', help='Reset the structured cache before answering.')
    args = parser.parse_args()

    settings = load_settings()
    if args.no_rerank and settings.rerank_enabled:
        settings = replace(settings, rerank_enabled=False)
    top_k = args.top_k or settings.top_k
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    category = args.category or _infer_category(args.query)

    embedder = create_embedder(settings)
    query_rewriter = create_query_rewriter(settings)
    reranker = create_reranker(settings)
    store = LocalVectorIndex(index_dir=index_dir)
    chunks = store.load_chunks()
    bm25 = LocalBM25Retriever(chunks)

    session_state = None
    if args.session_id:
        if args.reset_session:
            clear_conversation_state(settings.session_dir, args.session_id)
        session_state = load_conversation_state(settings.session_dir, args.session_id)

    retrieval_query, conversation_summary = _build_session_augmented_query(args.query, session_state)
    session_entities = session_state.entities if session_state is not None else None
    preferred_time_refs = extract_time_refs(args.query) or (session_state.time_refs if session_state is not None and _looks_like_follow_up(args.query) else None)
    preferred_metrics = extract_metric_candidates(args.query) or (session_state.metrics if session_state is not None and _looks_like_follow_up(args.query) else None)
    hits, rewrite_plan = _retrieve_hits(retrieval_query, store, bm25, settings, top_k, category, embedder, query_rewriter, extra_entities=session_entities, preferred_time_refs=preferred_time_refs, preferred_metrics=preferred_metrics)

    if not hits and category is not None:
        hits, rewrite_plan = _retrieve_hits(retrieval_query, store, bm25, settings, top_k, None, embedder, query_rewriter, extra_entities=session_entities, preferred_time_refs=preferred_time_refs, preferred_metrics=preferred_metrics)
        category = None
    if reranker is not None and hits:
        hits = reranker.rerank(args.query, hits)[:top_k]
    else:
        hits = hits[:top_k]
    if not hits:
        print('No relevant chunks were found.')
        return

    generator = QwenAnswerGenerator(
        api_key=settings.dashscope_api_key or '',
        base_url=settings.dashscope_base_url,
        model=settings.generation_model,
        context_char_limit=settings.context_char_limit,
    )
    answer = generator.answer(query=args.query, hits=hits, conversation_summary=conversation_summary)

    if args.session_id:
        entities = _extract_entity_candidates(args.query)
        metrics = extract_metric_candidates(args.query)
        time_refs = extract_time_refs(args.query)
        if not entities and session_state is not None and _looks_like_follow_up(args.query):
            entities = session_state.entities
        if not metrics and session_state is not None and _looks_like_follow_up(args.query):
            metrics = session_state.metrics
        if not time_refs and session_state is not None and _looks_like_follow_up(args.query):
            time_refs = session_state.time_refs
        updated_state = merge_state(
            session_state,
            session_id=args.session_id,
            category=category,
            query=args.query,
            entities=entities,
            metrics=metrics,
            time_refs=time_refs,
            answer=answer,
        )
        save_conversation_state(settings.session_dir, updated_state)

    print('=' * 72)
    print('Question')
    print(args.query)
    print('=' * 72)
    print(f'Retrieval Mode: {settings.retrieval_mode}')
    print('=' * 72)
    if category:
        print(f'Category Filter: {category}')
        print('=' * 72)
    if args.session_id:
        print(f'Session: {args.session_id}')
        if retrieval_query != args.query:
            print(f'Contextual Query: {retrieval_query}')
        print('=' * 72)
    if rewrite_plan is not None and rewrite_plan.retrieval_queries:
        print('Rewrite Queries')
        for item in rewrite_plan.retrieval_queries:
            print(f'- {item}')
        print('=' * 72)
    print(f'Boosts: table={settings.table_boost:.2f} title={settings.title_boost:.2f}')
    print('=' * 72)
    if reranker is not None:
        print(f'Reranker: {settings.rerank_model}')
        print('=' * 72)
    print('Answer')
    print(answer)
    print('=' * 72)
    print('Retrieved Chunks')
    for idx, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        extra = f' rerank={hit.rerank_score:.4f}' if hit.rerank_score is not None else ''
        print(
            f'[{idx}] score={hit.score:.4f}{extra} '
            f'category={chunk.category} page={chunk.page_num} '
            f'type={chunk.content_type} source={chunk.extraction_method} '
            f'file={Path(chunk.file_path).name}'
        )
        print(f'    snippet: {_truncate(chunk.text)}')
    print('=' * 72)


if __name__ == '__main__':
    main()
