from __future__ import annotations

import argparse
from pathlib import Path

from src.app.ask import FACT_HINTS, FIGURE_HINTS, FOLLOW_UP_HINTS, SUMMARY_HINTS, _extract_entity_candidates, _extract_title_candidates
from src.app.query_frame import build_query_frame
from src.app.session_state import clear_conversation_state, extract_metric_candidates, extract_time_refs, load_conversation_state
from src.config import load_settings
from src.langchain_ext import create_langchain_conversational_chain
from src.langchain_ext.bridge import retrieve_documents_with_state


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description='Ask question through the LangChain conversational bridge.')
    parser.add_argument('--query', required=True, help='Question to ask.')
    parser.add_argument('--session-id', required=True, help='Session id for LangChain memory/history.')
    parser.add_argument('--top-k', type=int, default=None, help='Final retrieval top-k after reranking.')
    parser.add_argument('--index-dir', dest='index_dir', default=None, help='Override index directory.')
    parser.add_argument(
        '--category',
        choices=['Software', 'Automobile', 'ELectronic', 'Semi-Conductor'],
        default=None,
        help='Optional category filter for retrieval.',
    )
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranking for this query.')
    parser.add_argument('--reset-session', action='store_true', help='Reset the structured cache and chat history before answering.')
    args = parser.parse_args()

    settings = load_settings()
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    if args.reset_session:
        clear_conversation_state(settings.session_dir, args.session_id)
        history_path = settings.session_dir / 'langchain_history' / f"{args.session_id}.json"
        if history_path.exists():
            history_path.unlink()

    chain, retriever = create_langchain_conversational_chain(
        index_dir=index_dir,
        category=args.category,
        top_k=args.top_k or settings.top_k,
        no_rerank=args.no_rerank,
    )

    state = load_conversation_state(settings.session_dir, args.session_id)
    frame = build_query_frame(
        args.query,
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
    contextual_query = frame.resolved_query
    docs = retrieve_documents_with_state(retriever, contextual_query, state=state, category=args.category)
    answer = chain.invoke(
        {'question': args.query, 'session_id': args.session_id},
        config={'configurable': {'session_id': args.session_id}},
    )

    print('=' * 72)
    print('Question')
    print(args.query)
    print('=' * 72)
    if args.category:
        print(f'Category Filter: {args.category}')
        print('=' * 72)
    print(f'Session: {args.session_id}')
    if contextual_query != args.query:
        print(f'Contextual Query: {contextual_query}')
    print('=' * 72)
    print('Answer')
    print(answer)
    print('=' * 72)
    print('Retrieved Documents')
    for idx, doc in enumerate(docs, start=1):
        print(
            f"[{idx}] score={doc.metadata.get('score', 0.0):.4f} category={doc.metadata.get('category')} "
            f"page={doc.metadata.get('page_num')} type={doc.metadata.get('content_type')} "
            f"source={doc.metadata.get('extraction_method')} file={Path(doc.metadata.get('file_path', '')).name}"
        )
        snippet = ' '.join(str(doc.page_content).split())
        print(f"    snippet: {snippet[:220]}{'...' if len(snippet) > 220 else ''}")
    print('=' * 72)


if __name__ == '__main__':
    main()
