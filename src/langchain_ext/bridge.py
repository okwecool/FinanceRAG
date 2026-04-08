from __future__ import annotations

from pathlib import Path
from typing import Any

from src.app.ask import (
    FACT_HINTS,
    FIGURE_HINTS,
    FOLLOW_UP_HINTS,
    SUMMARY_HINTS,
    _extract_entity_candidates,
    _extract_title_candidates,
    _infer_category,
    _retrieve_hits,
)
from src.app.query_frame import build_query_frame
from src.app.session_state import extract_metric_candidates, extract_time_refs, load_conversation_state, merge_state, save_conversation_state
from src.config import load_settings
from src.langchain_ext.memory import FileChatMessageHistoryFactory
from src.retrieve import LocalBM25Retriever, LocalVectorIndex, create_embedder, create_query_rewriter, create_reranker


def _ensure_langchain() -> None:
    try:
        import langchain_core  # noqa: F401
        import langchain_openai  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            'Missing LangChain dependencies. Run `pip install langchain langchain-core langchain-openai` first.'
        ) from exc


class FinanceRAGRetrieverFactory:
    @staticmethod
    def create(index_dir: Path | None = None, category: str | None = None, top_k: int | None = None, no_rerank: bool = False):
        _ensure_langchain()
        from langchain_core.retrievers import BaseRetriever

        settings = load_settings()
        if no_rerank and settings.rerank_enabled:
            from dataclasses import replace
            settings = replace(settings, rerank_enabled=False)
        resolved_index_dir = index_dir or settings.index_dir
        resolved_top_k = top_k or settings.top_k
        embedder = create_embedder(settings)
        query_rewriter = create_query_rewriter(settings)
        reranker = create_reranker(settings)
        store = LocalVectorIndex(index_dir=resolved_index_dir)
        chunks = store.load_chunks()
        bm25 = LocalBM25Retriever(chunks)

        class FinanceRAGRetriever(BaseRetriever):
            model_config = {'arbitrary_types_allowed': True}

            settings: Any
            store: Any
            bm25: Any
            embedder: Any
            query_rewriter: Any = None
            reranker: Any = None
            top_k: int
            category: str | None = None

            def _get_relevant_documents(self, query: str, *, run_manager=None):
                return retrieve_documents_with_state(self, query, category=self.category)

        return FinanceRAGRetriever(
            settings=settings,
            store=store,
            bm25=bm25,
            embedder=embedder,
            query_rewriter=query_rewriter,
            reranker=reranker,
            top_k=resolved_top_k,
            category=category,
        )


def _hits_to_documents(hits):
    from langchain_core.documents import Document

    documents = []
    for hit in hits:
        chunk = hit.chunk
        documents.append(
            Document(
                page_content=chunk.text,
                metadata={
                    'doc_id': chunk.doc_id,
                    'file_path': chunk.file_path,
                    'category': chunk.category,
                    'page_num': chunk.page_num,
                    'chunk_id': chunk.chunk_id,
                    'content_type': chunk.content_type,
                    'extraction_method': chunk.extraction_method,
                    'score': float(hit.score),
                    'rerank_score': hit.rerank_score,
                },
            )
        )
    return documents


def _build_frame(query: str, state):
    return build_query_frame(
        query,
        state,
        extract_entities=_extract_entity_candidates,
        extract_titles=_extract_title_candidates,
        extract_metrics=extract_metric_candidates,
        extract_time_refs=extract_time_refs,
        follow_up_hints=FOLLOW_UP_HINTS,
        summary_hints=SUMMARY_HINTS,
        fact_hints=FACT_HINTS,
        figure_hints=FIGURE_HINTS,
    )


def retrieve_documents_with_state(
    retriever,
    query: str,
    *,
    state=None,
    category: str | None = None,
):
    frame = _build_frame(query, state)
    effective_category = category or retriever.category or _infer_category(query)
    hits, _ = _retrieve_hits(
        frame.resolved_query,
        retriever.store,
        retriever.bm25,
        retriever.settings,
        retriever.top_k,
        effective_category,
        retriever.embedder,
        retriever.query_rewriter,
        extra_entities=frame.entities or None,
        preferred_time_refs=frame.time_refs or None,
        preferred_metrics=frame.metrics or None,
    )
    if not hits and effective_category is not None:
        hits, _ = _retrieve_hits(
            frame.resolved_query,
            retriever.store,
            retriever.bm25,
            retriever.settings,
            retriever.top_k,
            None,
            retriever.embedder,
            retriever.query_rewriter,
            extra_entities=frame.entities or None,
            preferred_time_refs=frame.time_refs or None,
            preferred_metrics=frame.metrics or None,
        )
    if retriever.reranker is not None and hits:
        hits = retriever.reranker.rerank(query, hits)[: retriever.top_k]
    else:
        hits = hits[: retriever.top_k]
    return _hits_to_documents(hits)


def _format_docs(docs) -> str:
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        blocks.append(
            f"[证据 {idx}]\n文件: {Path(doc.metadata.get('file_path', '')).name}\n页码: {doc.metadata.get('page_num')}\n类型: {doc.metadata.get('content_type')}\n内容: {doc.page_content[:900]}"
        )
    return '\n\n'.join(blocks)


def create_langchain_qa_chain(index_dir: Path | None = None, category: str | None = None, top_k: int | None = None, no_rerank: bool = False):
    _ensure_langchain()
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough
    from langchain_openai import ChatOpenAI

    settings = load_settings()
    retriever = FinanceRAGRetrieverFactory.create(
        index_dir=index_dir,
        category=category,
        top_k=top_k,
        no_rerank=no_rerank,
    )
    llm = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        model=settings.generation_model,
        model_kwargs={'extra_body': {'enable_thinking': False}},
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            '你是一个金融研报问答助手。只能基于提供的检索证据回答，不能补充证据之外的事实。若证据不足，请明确回答：根据当前检索到的资料，暂时无法确认。先给出简洁结论，再给出2到4条依据，最后单独输出一行引用来源。',
        ),
        (
            'human',
            '问题：{question}\n\n检索证据：\n{context}\n\n请严格基于检索证据作答，不要引入证据之外的信息。',
        ),
    ])

    chain = (
        {
            'question': RunnablePassthrough(),
            'context': retriever | RunnableLambda(_format_docs),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def create_langchain_conversational_chain(index_dir: Path | None = None, category: str | None = None, top_k: int | None = None, no_rerank: bool = False):
    _ensure_langchain()
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.runnables import RunnableLambda
    from langchain_core.runnables.history import RunnableWithMessageHistory
    from langchain_openai import ChatOpenAI

    settings = load_settings()
    retriever = FinanceRAGRetrieverFactory.create(
        index_dir=index_dir,
        category=category,
        top_k=top_k,
        no_rerank=no_rerank,
    )
    llm = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        model=settings.generation_model,
        model_kwargs={'extra_body': {'enable_thinking': False}},
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            '你是一个金融研报多轮问答助手。只能基于提供的检索证据回答，不能补充证据之外的事实。若证据不足，请明确回答：根据当前检索到的资料，暂时无法确认。先给出简洁结论，再给出2到4条依据，最后单独输出一行引用来源。',
        ),
        MessagesPlaceholder(variable_name='history'),
        (
            'human',
            '会话摘要：{conversation_summary}\n\n当前问题：{question}\n\n检索证据：\n{context}\n\n请严格基于检索证据作答，不要引入证据之外的信息。',
        ),
    ])

    def _invoke(payload: dict) -> str:
        question = payload['question']
        session_id = payload.get('session_id') or 'default'
        history = payload.get('history', [])
        state = load_conversation_state(settings.session_dir, session_id)
        frame = _build_frame(question, state)
        docs = retrieve_documents_with_state(retriever, frame.resolved_query, state=state, category=category)
        messages = prompt.invoke({
            'history': history,
            'conversation_summary': frame.conversation_summary or '无',
            'question': question,
            'context': _format_docs(docs),
        })
        response = llm.invoke(messages)
        answer = response.content if hasattr(response, 'content') else str(response)

        updated_state = merge_state(
            state,
            session_id=session_id,
            category=category or _infer_category(question),
            query=question,
            entities=frame.entities,
            metrics=frame.metrics,
            time_refs=frame.time_refs,
            answer=answer,
        )
        save_conversation_state(settings.session_dir, updated_state)
        return answer

    runnable = RunnableLambda(_invoke)
    with_history = RunnableWithMessageHistory(
        runnable,
        lambda session_id: FileChatMessageHistoryFactory.create(settings.session_dir / 'langchain_history', session_id),
        input_messages_key='question',
        history_messages_key='history',
    )
    return with_history, retriever
