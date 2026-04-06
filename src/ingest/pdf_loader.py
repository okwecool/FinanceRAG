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
    ocr_text: str | None = None
    ocr_confidence: float | None = None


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


def _should_run_ocr(page_text: str, min_text_chars: int, tables: list[tuple[str, str, str | None, str]], figures: list[tuple[str, str, str | None, str]]) -> bool:
    if len(page_text.strip()) >= min_text_chars:
        return False
    if tables:
        return False
    if figures:
        return False
    return True


def extract_page_contents(
    pdf_path: Path,
    figure_output_root: Path | None = None,
    ocr_engine=None,
    ocr_min_text_chars: int = 80,
) -> list[PageContent]:
    ensure_pymupdf()
    import fitz

    pages: list[PageContent] = []
    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = page.get_text('text') or ''
            table_texts = _extract_tables_from_page(page, page_index, text)
            figure_chunks = extract_figures_from_page(page, page_index, pdf_path, figure_output_root) if figure_output_root else []
            ocr_text: str | None = None
            ocr_confidence: float | None = None

            if ocr_engine is not None and _should_run_ocr(text, ocr_min_text_chars, table_texts, figure_chunks):
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    ocr_result = ocr_engine.ocr_image_bytes(pix.tobytes('png'))
                    if ocr_result.text.strip():
                        ocr_text = ocr_result.text
                        ocr_confidence = ocr_result.avg_confidence
                except Exception:
                    ocr_text = None
                    ocr_confidence = None

            if text.strip() or table_texts or figure_chunks or (ocr_text and ocr_text.strip()):
                pages.append(
                    PageContent(
                        page_num=page_index,
                        text=text,
                        tables=table_texts,
                        figures=figure_chunks,
                        ocr_text=ocr_text,
                        ocr_confidence=ocr_confidence,
                    )
                )
    return pages


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    return [(item.page_num, item.text) for item in extract_page_contents(pdf_path) if item.text.strip()]
