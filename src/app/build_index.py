from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from src.config import load_settings
from src.ingest import build_corpus
from src.retrieve import LocalVectorIndex, create_embedder


def _resolve_path(raw_path: str | None, default: Path, project_root: Path) -> Path:
    if raw_path is None:
        return default
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local vector index from PDFs.")
    parser.add_argument("--pdf-root", dest="pdf_root", default=None, help="Override PDF root directory.")
    parser.add_argument("--index-dir", dest="index_dir", default=None, help="Override index output directory.")
    args = parser.parse_args()

    settings = load_settings()
    pdf_root = _resolve_path(args.pdf_root, settings.pdf_root, settings.project_root)
    index_dir = _resolve_path(args.index_dir, settings.index_dir, settings.project_root)
    figure_output_root = settings.project_root / 'artifacts' / 'figures'

    start = time.time()
    print(f"[1/4] Scanning PDFs from: {pdf_root}")

    chunks = build_corpus(
        pdf_root,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        figure_output_root=figure_output_root,
        ocr_enabled=settings.ocr_enabled,
        ocr_backend=settings.ocr_backend,
        ocr_min_text_chars=settings.ocr_min_text_chars,
        ocr_lang=settings.ocr_lang,
        ocr_tesseract_cmd=settings.ocr_tesseract_cmd,
    )
    if not chunks:
        raise RuntimeError("No text was extracted from the PDFs. Check PDF_ROOT and PDF contents.")

    content_type_counts = Counter(chunk.content_type for chunk in chunks)
    extraction_method_counts = Counter(chunk.extraction_method for chunk in chunks)
    print(f"[2/4] Extracted {len(chunks)} chunks. content_types={dict(content_type_counts)} extraction_methods={dict(extraction_method_counts)}")

    embedder = create_embedder(settings)
    vectors = embedder.embed_texts(chunk.text for chunk in chunks)
    print(
        f"[3/4] Generated {len(vectors)} embeddings with "
        f"{settings.embedding_backend}:{settings.embedding_model}."
    )

    store = LocalVectorIndex(index_dir=index_dir)
    manifest = store.save(chunks, vectors)
    elapsed = time.time() - start

    print("[4/4] Index build finished.")
    print(
        json.dumps(
            {
                "elapsed_seconds": round(elapsed, 2),
                "content_type_counts": dict(content_type_counts),
                "extraction_method_counts": dict(extraction_method_counts),
                **manifest,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
