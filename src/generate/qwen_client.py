from __future__ import annotations

from pathlib import Path

from src.models import SearchHit
from src.retrieve.embedder import ensure_openai

SYS_PROMPT = (
    "\u4f60\u662f\u4e00\u4e2a\u91d1\u878d\u7814\u62a5\u95ee\u7b54\u52a9\u624b\u3002"
    "\u53ea\u80fd\u57fa\u4e8e\u63d0\u4f9b\u7684\u68c0\u7d22\u8bc1\u636e\u56de\u7b54\uff0c\u4e0d\u80fd\u8865\u5145\u8bc1\u636e\u4e4b\u5916\u7684\u4e8b\u5b9e\u3002"
    "\u5982\u679c\u8bc1\u636e\u4e0d\u8db3\uff0c\u8bf7\u660e\u786e\u56de\u7b54\uff1a\u6839\u636e\u5f53\u524d\u68c0\u7d22\u5230\u7684\u8d44\u6599\uff0c\u6682\u65f6\u65e0\u6cd5\u786e\u8ba4\u3002"
    "\u5982\u679c\u95ee\u9898\u6d89\u53ca\u591a\u4e2a\u516c\u53f8\u3001\u591a\u4e2a\u4e3b\u4f53\u6216\u2018\u5206\u522b\u662f\u591a\u5c11\u2019\uff0c\u5fc5\u987b\u9010\u4e2a\u6838\u5bf9\u68c0\u7d22\u8bc1\u636e\uff0c\u4e0d\u8981\u9057\u6f0f\u5df2\u51fa\u73b0\u7684\u660e\u786e\u6570\u503c\u3002"
    "\u5982\u679c\u8bc1\u636e\u91cc\u51fa\u73b0\u4e86\u8868\u683c\u884c\u6216\u7ed3\u6784\u5316\u952e\u503c\u5bf9\uff0c\u5e94\u4f18\u5148\u62bd\u53d6\u5176\u4e2d\u7684\u6570\u503c\uff0c\u4e0d\u8981\u56e0\u4e3a\u8868\u683c\u6765\u81ea\u540c\u4e00\u9875\u5c31\u5ffd\u7565\u540e\u7eed\u8bc1\u636e\u3002"
    "\u5148\u7ed9\u51fa\u7b80\u6d01\u7ed3\u8bba\uff0c\u518d\u7ed9\u51fa2\u52304\u6761\u4f9d\u636e\u3002"
    "\u6700\u540e\u5355\u72ec\u8f93\u51fa\u4e00\u884c\u2018\u5f15\u7528\u6765\u6e90\uff1a\u2019\uff0c\u5217\u51fa\u4f60\u5b9e\u9645\u4f7f\u7528\u7684\u6587\u4ef6\u540d\u548c\u9875\u7801\u3002"
)

USER_SUFFIX = (
    "\u8bf7\u4e25\u683c\u57fa\u4e8e\u68c0\u7d22\u8bc1\u636e\u4f5c\u7b54\uff0c\u4e0d\u8981\u5f15\u5165\u8bc1\u636e\u4e4b\u5916\u7684\u4fe1\u606f\u3002"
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

    def answer(self, query: str, hits: list[SearchHit]) -> str:
        context = self._build_context(hits)
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {
                "role": "user",
                "content": f"\u95ee\u9898\uff1a{query}\n\n\u68c0\u7d22\u8bc1\u636e\uff1a\n{context}\n\n{USER_SUFFIX}",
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
                f"[\u8bc1\u636e {idx}]\n"
                f"\u6587\u4ef6: {Path(chunk.file_path).name}\n"
                f"\u5206\u7c7b: {chunk.category}\n"
                f"\u9875\u7801: {chunk.page_num}\n"
                f"\u7c7b\u578b: {chunk.content_type}\n"
                f"\u76f8\u4f3c\u5ea6: {hit.score:.4f}\n"
                f"\u5185\u5bb9: {snippet}\n"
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
