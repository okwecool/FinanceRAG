from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


METRIC_HINTS = [
    '交付量', '销量', '同比', '增速', '增长', '收入', '营收', '利润', '净利润',
    '市盈率', 'pe', 'eps', '估值', '规模', '份额', '渗透率', '订单', '价格',
]


@dataclass(slots=True)
class ConversationState:
    session_id: str
    topic_summary: str | None
    entities: list[str]
    metrics: list[str]
    time_refs: list[str]
    resolved_facts: list[str]
    open_questions: list[str]
    last_answer_summary: str | None
    last_category: str | None
    turn_count: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ConversationState":
        return cls(
            session_id=data["session_id"],
            topic_summary=data.get("topic_summary"),
            entities=_unique_strings(data.get("entities", [])),
            metrics=_unique_strings(data.get("metrics", [])),
            time_refs=_unique_strings(data.get("time_refs", [])),
            resolved_facts=_unique_strings(data.get("resolved_facts", [])),
            open_questions=_unique_strings(data.get("open_questions", [])),
            last_answer_summary=data.get("last_answer_summary"),
            last_category=data.get("last_category"),
            turn_count=int(data.get("turn_count", 0)),
        )


def load_conversation_state(session_dir: Path, session_id: str) -> ConversationState | None:
    path = _session_path(session_dir, session_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return ConversationState.from_dict(data)


def save_conversation_state(session_dir: Path, state: ConversationState) -> Path:
    path = _session_path(session_dir, state.session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def clear_conversation_state(session_dir: Path, session_id: str) -> None:
    path = _session_path(session_dir, session_id)
    if path.exists():
        path.unlink()


def extract_metric_candidates(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for hint in METRIC_HINTS:
        if hint.lower() in lowered and hint not in found:
            found.append(hint)
    return found


def extract_time_refs(text: str) -> list[str]:
    patterns = [
        r'20\d{2}E',
        r'20\d{2}年(?:Q[1-4]|[上中下]半年)?',
        r'\d{2}年E',
        r'20\d{2}Q[1-4]',
        r'\d{2}Q[1-4]',
        r'20\d{2}-20\d{2}年',
    ]
    matches: list[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            cleaned = _normalize_time_ref(match)
            if cleaned and cleaned not in matches:
                matches.append(cleaned)
    return matches


def summarize_answer(answer: str, max_items: int = 3) -> tuple[list[str], str | None]:
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    facts: list[str] = []
    for line in lines:
        if line.startswith('- '):
            facts.append(line[2:].strip())
        elif re.match(r'^\d+[\.、]', line):
            facts.append(re.sub(r'^\d+[\.、]\s*', '', line))
        if len(facts) >= max_items:
            break
    if not facts and lines:
        facts.append(lines[0][:140])
    summary = facts[0] if facts else None
    return facts[:max_items], summary


def merge_state(
    existing: ConversationState | None,
    *,
    session_id: str,
    category: str | None,
    query: str,
    entities: list[str],
    metrics: list[str],
    time_refs: list[str],
    answer: str,
) -> ConversationState:
    facts, answer_summary = summarize_answer(answer)
    refused = any(token in answer for token in ['无法确认', '证据不足', '暂时无法确认'])
    merged_entities = _merge_lists(existing.entities if existing else [], entities, limit=8)
    merged_metrics = _merge_lists(existing.metrics if existing else [], metrics, limit=6)
    merged_times = _merge_lists(existing.time_refs if existing else [], time_refs, limit=6)
    merged_facts = _merge_lists(existing.resolved_facts if existing else [], facts, limit=8)
    topic_summary = _build_topic_summary(category, merged_entities, merged_metrics, merged_times)
    return ConversationState(
        session_id=session_id,
        topic_summary=topic_summary or (existing.topic_summary if existing else None),
        entities=merged_entities,
        metrics=merged_metrics,
        time_refs=merged_times,
        resolved_facts=merged_facts,
        open_questions=[query[:120]] if refused else [],
        last_answer_summary=answer_summary,
        last_category=category or (existing.last_category if existing else None),
        turn_count=(existing.turn_count if existing else 0) + 1,
    )


def _session_path(session_dir: Path, session_id: str) -> Path:
    safe_id = re.sub(r'[^0-9A-Za-z_.-]+', '_', session_id).strip('._') or 'default'
    return session_dir / f'{safe_id}.json'


def _normalize_time_ref(value: str) -> str:
    token = value.strip()
    if re.fullmatch(r'\d{2}年E', token):
        return f'20{token[:2]}E'
    if re.fullmatch(r'\d{2}Q[1-4]', token, flags=re.IGNORECASE):
        return f'20{token}'
    return token


def _build_topic_summary(category: str | None, entities: list[str], metrics: list[str], time_refs: list[str]) -> str | None:
    parts: list[str] = []
    if category:
        parts.append(f'分类={category}')
    if entities:
        parts.append(f'实体={"、".join(entities[:4])}')
    if metrics:
        parts.append(f'指标={"、".join(metrics[:3])}')
    if time_refs:
        parts.append(f'时间={"、".join(time_refs[:3])}')
    return '；'.join(parts) if parts else None


def _merge_lists(existing: list[str], incoming: list[str], limit: int) -> list[str]:
    merged = list(existing)
    for item in incoming:
        if item and item not in merged:
            merged.append(item)
    return merged[-limit:]


def _unique_strings(values: list[str]) -> list[str]:
    items: list[str] = []
    for value in values:
        if isinstance(value, str) and value.strip() and value.strip() not in items:
            items.append(value.strip())
    return items
