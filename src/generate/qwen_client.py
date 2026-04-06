from __future__ import annotations

from pathlib import Path

from src.models import SearchHit
from src.retrieve.embedder import ensure_openai

SYS_PROMPT = (
    "你是一个金融研报问答助手。"
    "只能基于提供的检索证据回答，不能补充证据之外的事实。"
    "如果证据不足，请明确回答：根据当前检索到的资料，暂时无法确认。"
    "如果问题涉及多个公司、多个主体或‘分别是多少’，必须逐个核对检索证据，不要遗漏已出现的明确数值。"
    "如果证据里出现了表格行或结构化键值对，应优先抽取其中的数值，不要因为表格来自同一页就忽略后续证据。"
    "先给出简洁结论，再给出2到4条依据。"
    "最后单独输出一行‘引用来源：’，列出你实际使用的文件名和页码。"
)

USER_SUFFIX = (
    "请严格基于检索证据作答，不要引入证据之外的信息。"
)


class QwenAnswerGenerator:
    def __init__(self, api_key: str, base_url: str, model: str, context_char_limit: int) -> None:
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not configured, so generation is unavailable.")

        ensure_openai()
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.context_char_limit = context_char_limit

    def answer(self, query: str, hits: list[SearchHit], conversation_summary: str | None = None) -> str:
        context = self._build_context(hits)
        conversation_block = f"会话摘要：{conversation_summary}\n\n" if conversation_summary else ""
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {
                "role": "user",
                "content": f"{conversation_block}问题：{query}\n\n检索证据：\n{context}\n\n{USER_SUFFIX}",
            },
        ]

        completion = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            extra_body={"enable_thinking": False},
        )
        return completion.choices[0].message.content or ""

    def _build_context(self, hits: list[SearchHit]) -> str:
        pieces: list[str] = []
        remaining = self.context_char_limit
        seen_chunk_ids: set[str] = set()
        per_doc_count: dict[str, int] = {}
        per_page_non_table_count: dict[tuple[str, int], int] = {}

        for idx, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            if chunk.chunk_id in seen_chunk_ids:
                continue

            doc_key = chunk.doc_id
            page_key = (chunk.doc_id, chunk.page_num)
            is_table_like = chunk.content_type.startswith("table")

            if not is_table_like and per_page_non_table_count.get(page_key, 0) >= 1:
                continue
            if per_doc_count.get(doc_key, 0) >= 4:
                continue

            snippet_limit = 1200 if is_table_like else 900
            snippet = chunk.text[: min(len(chunk.text), snippet_limit)]
            block = (
                f"[证据 {idx}]\n"
                f"文件: {Path(chunk.file_path).name}\n"
                f"分类: {chunk.category}\n"
                f"页码: {chunk.page_num}\n"
                f"类型: {chunk.content_type}\n"
                f"相似度: {hit.score:.4f}\n"
                f"内容: {snippet}\n"
            )
            if len(block) > remaining:
                break
            pieces.append(block)
            remaining -= len(block)
            seen_chunk_ids.add(chunk.chunk_id)
            per_doc_count[doc_key] = per_doc_count.get(doc_key, 0) + 1
            if not is_table_like:
                per_page_non_table_count[page_key] = per_page_non_table_count.get(page_key, 0) + 1

        return "\n".join(pieces)
