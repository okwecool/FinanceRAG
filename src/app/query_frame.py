from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(slots=True)
class QueryFrame:
    original_query: str
    resolved_query: str
    question_type: str
    entities: list[str]
    metrics: list[str]
    time_refs: list[str]
    titles: list[str]
    is_follow_up: bool
    conversation_summary: str | None
    explicit_entities: list[str]
    explicit_metrics: list[str]
    explicit_time_refs: list[str]


def build_conversation_summary(state) -> str | None:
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


def looks_like_follow_up(query: str, state=None, *, follow_up_hints: list[str] | tuple[str, ...] = ()) -> bool:
    if state is None:
        return False
    lowered = query.lower()
    if any(hint in lowered for hint in follow_up_hints):
        return True
    compact = ''.join(query.split())
    if len(compact) <= 12:
        return True
    if not compact:
        return False
    return False


def infer_question_type(
    query: str,
    *,
    entities: list[str],
    summary_hints: list[str] | tuple[str, ...] = (),
    fact_hints: list[str] | tuple[str, ...] = (),
    figure_hints: list[str] | tuple[str, ...] = (),
) -> str:
    lowered = query.lower()
    has_summary = any(hint in lowered for hint in summary_hints)
    has_fact = any(hint in lowered for hint in fact_hints)
    has_figure = any(hint in lowered for hint in figure_hints)
    if len(entities) >= 2 and ('分别' in query or has_fact):
        return 'table_multi_value'
    if has_figure:
        return 'figure_trend'
    if has_summary and not has_fact:
        return 'summary'
    return 'fact'


def build_query_frame(
    query: str,
    state,
    *,
    extract_entities: Callable[[str], list[str]],
    extract_titles: Callable[[str], list[str]],
    extract_metrics: Callable[[str], list[str]],
    extract_time_refs: Callable[[str], list[str]],
    follow_up_hints: list[str] | tuple[str, ...] = (),
    summary_hints: list[str] | tuple[str, ...] = (),
    fact_hints: list[str] | tuple[str, ...] = (),
    figure_hints: list[str] | tuple[str, ...] = (),
) -> QueryFrame:
    explicit_entities = extract_entities(query)
    explicit_titles = extract_titles(query)
    explicit_metrics = extract_metrics(query)
    explicit_time_refs = extract_time_refs(query)
    conversation_summary = build_conversation_summary(state)
    is_follow_up = looks_like_follow_up(query, state, follow_up_hints=follow_up_hints)

    if is_follow_up and state is not None:
        entities = explicit_entities or list(state.entities)
        metrics = explicit_metrics or list(state.metrics)
        time_refs = explicit_time_refs or list(state.time_refs)
    else:
        entities = explicit_entities
        metrics = explicit_metrics
        time_refs = explicit_time_refs

    titles = explicit_titles
    question_type = infer_question_type(
        query,
        entities=entities,
        summary_hints=summary_hints,
        fact_hints=fact_hints,
        figure_hints=figure_hints,
    )
    resolved_query = _build_retrieval_query(
        query,
        is_follow_up=is_follow_up,
        entities=entities,
        metrics=metrics,
        time_refs=time_refs,
        titles=titles,
    )

    return QueryFrame(
        original_query=query,
        resolved_query=resolved_query,
        question_type=question_type,
        entities=entities,
        metrics=metrics,
        time_refs=time_refs,
        titles=titles,
        is_follow_up=is_follow_up,
        conversation_summary=conversation_summary,
        explicit_entities=explicit_entities,
        explicit_metrics=explicit_metrics,
        explicit_time_refs=explicit_time_refs,
    )


def _build_retrieval_query(
    query: str,
    *,
    is_follow_up: bool,
    entities: list[str],
    metrics: list[str],
    time_refs: list[str],
    titles: list[str],
) -> str:
    if not is_follow_up:
        return query

    parts: list[str] = []
    parts.extend(titles[:2])
    parts.extend(entities[:6])
    parts.extend(time_refs[:4])
    parts.extend(metrics[:4])

    unique_parts: list[str] = []
    for item in parts:
        token = item.strip()
        if token and token not in unique_parts:
            unique_parts.append(token)

    return ' '.join(unique_parts) if unique_parts else query
