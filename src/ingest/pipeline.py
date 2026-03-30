from __future__ import annotations

from pathlib import Path

from src.ingest.chunker import split_text
from src.ingest.pdf_loader import extract_page_contents
from src.models import ChunkRecord


def iter_pdf_files(pdf_root: Path) -> list[Path]:
    return sorted(pdf_root.rglob('*.pdf'))


def build_corpus(pdf_root: Path, chunk_size: int, overlap: int, figure_output_root: Path | None = None) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []

    for pdf_path in iter_pdf_files(pdf_root):
        relative_path = pdf_path.relative_to(pdf_root)
        category = relative_path.parts[0] if len(relative_path.parts) > 1 else 'default'
        doc_id = relative_path.as_posix()

        for page in extract_page_contents(pdf_path, figure_output_root=figure_output_root):
            page_chunks = split_text(page.text, chunk_size=chunk_size, overlap=overlap)
            for chunk_index, chunk_text in enumerate(page_chunks, start=1):
                chunks.append(
                    ChunkRecord(
                        doc_id=doc_id,
                        file_path=str(pdf_path.resolve()),
                        category=category,
                        page_num=page.page_num,
                        chunk_id=f'{doc_id}::p{page.page_num}::c{chunk_index}',
                        text=chunk_text,
                        sparse_text=chunk_text,
                        content_type='text',
                        extraction_method='text',
                    )
                )

            for table_index, (dense_text, sparse_text, table_title, content_type) in enumerate(page.tables, start=1):
                chunks.append(
                    ChunkRecord(
                        doc_id=doc_id,
                        file_path=str(pdf_path.resolve()),
                        category=category,
                        page_num=page.page_num,
                        chunk_id=f'{doc_id}::p{page.page_num}::t{table_index}',
                        text=dense_text,
                        sparse_text=sparse_text,
                        content_type=content_type,
                        extraction_method='table',
                        table_title=table_title,
                    )
                )

            for figure_index, (dense_text, sparse_text, figure_caption, image_path) in enumerate(page.figures, start=1):
                chunks.append(
                    ChunkRecord(
                        doc_id=doc_id,
                        file_path=str(pdf_path.resolve()),
                        category=category,
                        page_num=page.page_num,
                        chunk_id=f'{doc_id}::p{page.page_num}::f{figure_index}',
                        text=dense_text,
                        sparse_text=sparse_text,
                        content_type='figure',
                        extraction_method='figure',
                        figure_caption=figure_caption,
                        image_path=image_path,
                    )
                )

    return chunks
