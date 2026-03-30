from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.ingest.figure_extractor import extract_figures_from_page
from src.ingest.table_extractor import format_table_chunks


@dataclass(slots=True)
class PageContent:
    page_num: int
    text: str
    tables: list[tuple[str, str, str | None, str]]
    figures: list[tuple[str, str, str | None, str]]


def ensure_pymupdf() -> None:
    try:
        import fitz  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency PyMuPDF. Run `pip install -r requirements.txt` first."
        ) from exc


def _extract_tables_from_page(page, page_num: int, page_text: str) -> list[tuple[str, str, str | None, str]]:
    tables: list[tuple[str, str, str | None, str]] = []
    try:
        finder = page.find_tables()
    except Exception:
        return tables

    raw_tables = getattr(finder, 'tables', None) or []
    for table_index, table in enumerate(raw_tables, start=1):
        try:
            rows = table.extract()
        except Exception:
            continue
        tables.extend(format_table_chunks(rows, page_num=page_num, table_index=table_index, page_text=page_text))
    return tables


def extract_page_contents(pdf_path: Path, figure_output_root: Path | None = None) -> list[PageContent]:
    ensure_pymupdf()
    import fitz

    pages: list[PageContent] = []
    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = page.get_text('text') or ''
            table_texts = _extract_tables_from_page(page, page_index, text)
            figure_chunks = extract_figures_from_page(page, page_index, pdf_path, figure_output_root) if figure_output_root else []
            if text.strip() or table_texts or figure_chunks:
                pages.append(PageContent(page_num=page_index, text=text, tables=table_texts, figures=figure_chunks))
    return pages


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    return [(item.page_num, item.text) for item in extract_page_contents(pdf_path) if item.text.strip()]
