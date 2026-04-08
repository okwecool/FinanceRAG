from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_settings
from src.langchain_ext import create_langchain_qa_chain


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description='Ask question through the LangChain bridge.')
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
    args = parser.parse_args()

    settings = load_settings()
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    chain, retriever = create_langchain_qa_chain(
        index_dir=index_dir,
        category=args.category,
        top_k=args.top_k or settings.top_k,
        no_rerank=args.no_rerank,
    )
    docs = retriever.invoke(args.query)
    answer = chain.invoke(args.query)

    print('=' * 72)
    print('Question')
    print(args.query)
    print('=' * 72)
    if args.category:
        print(f'Category Filter: {args.category}')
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
