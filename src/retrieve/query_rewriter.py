from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.retrieve.embedder import ensure_openai

SYS_PROMPT = (
    "你是一个RAG检索改写助手。"
    "你的任务不是回答问题，而是把用户问题转换成更适合检索的辅助query。"
    "不要补充原问题中没有的新事实，不要改变原问题主语义。"
    "优先抽取实体、时间、指标，并给出最多3条简洁的辅助检索query。"
    "必须只输出JSON，不要输出解释。"
)

USER_TEMPLATE = (
    "请阅读下面的问题，并输出JSON，格式为:\n"
    "{{\n"
    '  "need_expansion": true/false,\n'
    '  "intent": "...",\n'
    '  "entities": ["..."],\n'
    '  "time_refs": ["..."],\n'
    '  "metrics": ["..."],\n'
    '  "retrieval_queries": ["...", "..."]\n'
    "}}\n"
    "要求:\n"
    "1. retrieval_queries 最多3条。\n"
    "2. 不要重复原问题。\n"
    "3. 不要扩展到原问题没有提及的主题。\n"
    "4. 如果原问题已经足够清晰，则 need_expansion=false，retrieval_queries 输出空数组。\n\n"
    "问题: {query}"
)


@dataclass(slots=True)
class QueryRewritePlan:
    need_expansion: bool
    intent: str | None
    entities: list[str]
    time_refs: list[str]
    metrics: list[str]
    retrieval_queries: list[str]


class SemanticQueryRewriter:
    def __init__(self, api_key: str, base_url: str, model: str, max_queries: int = 3) -> None:
        if not api_key:
            raise RuntimeError('DASHSCOPE_API_KEY is not configured, so query rewrite is unavailable.')
        if not model:
            raise RuntimeError('QUERY_REWRITE_MODEL is not configured.')

        ensure_openai()
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_queries = max(1, max_queries)

    def rewrite(self, query: str) -> QueryRewritePlan:
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {'role': 'system', 'content': SYS_PROMPT},
                {'role': 'user', 'content': USER_TEMPLATE.format(query=query)},
            ],
            response_format={'type': 'json_object'},
            extra_body={'enable_thinking': False},
        )
        content = completion.choices[0].message.content or '{}'
        data = self._parse_json(content)
        retrieval_queries = [
            item.strip() for item in data.get('retrieval_queries', [])
            if isinstance(item, str) and item.strip() and item.strip() != query.strip()
        ][: self.max_queries]
        return QueryRewritePlan(
            need_expansion=bool(data.get('need_expansion')) and bool(retrieval_queries),
            intent=self._as_text(data.get('intent')),
            entities=self._as_list(data.get('entities')),
            time_refs=self._as_list(data.get('time_refs')),
            metrics=self._as_list(data.get('metrics')),
            retrieval_queries=retrieval_queries,
        )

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

    @staticmethod
    def _as_text(value) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @staticmethod
    def _as_list(value) -> list[str]:
        if not isinstance(value, list):
            return []
        items: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip() and item.strip() not in items:
                items.append(item.strip())
        return items


def create_query_rewriter(settings) -> SemanticQueryRewriter | None:
    if not settings.query_rewrite_enabled:
        return None
    return SemanticQueryRewriter(
        api_key=settings.dashscope_api_key or '',
        base_url=settings.dashscope_base_url,
        model=settings.query_rewrite_model or '',
        max_queries=settings.query_rewrite_max_queries,
    )
