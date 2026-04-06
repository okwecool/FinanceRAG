from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists() or dotenv_path.is_dir():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.lstrip("\ufeff").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(
            key.lstrip("\ufeff").strip(),
            value.strip().strip('"').strip("'"),
        )


@dataclass(slots=True)
class Settings:
    project_root: Path
    pdf_root: Path
    index_dir: Path
    session_dir: Path
    dashscope_api_key: str | None
    dashscope_base_url: str
    embedding_backend: str
    embedding_model: str
    embedding_device: str
    generation_model: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    embed_batch_size: int
    context_char_limit: int
    retrieval_mode: str
    dense_candidate_k: int
    hybrid_alpha: float
    table_boost: float
    title_boost: float
    ocr_enabled: bool
    ocr_backend: str
    ocr_min_text_chars: int
    ocr_lang: str
    ocr_tesseract_cmd: str | None
    rerank_enabled: bool
    rerank_model: str | None
    rerank_device: str
    rerank_candidate_k: int
    rerank_batch_size: int
    rerank_max_text_chars: int
    query_rewrite_enabled: bool
    query_rewrite_model: str | None
    query_rewrite_max_queries: int
    query_rewrite_similarity_threshold: float


def load_settings() -> Settings:
    project_root = Path(__file__).resolve().parents[2]
    _load_dotenv(project_root / ".env")

    pdf_root = Path(os.getenv("PDF_ROOT", project_root / "pdfs")).resolve()
    index_dir = Path(os.getenv("INDEX_DIR", project_root / "artifacts" / "index")).resolve()
    session_dir = Path(os.getenv("SESSION_DIR", project_root / "artifacts" / "sessions")).resolve()
    ocr_enabled = os.getenv("OCR_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    rerank_enabled = os.getenv("RERANK_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    rerank_model = os.getenv("RERANK_MODEL") or None
    query_rewrite_enabled = os.getenv("QUERY_REWRITE_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    query_rewrite_model = os.getenv("QUERY_REWRITE_MODEL") or None
    ocr_tesseract_cmd = os.getenv("OCR_TESSERACT_CMD") or None

    return Settings(
        project_root=project_root,
        pdf_root=pdf_root,
        index_dir=index_dir,
        session_dir=session_dir,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        dashscope_base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "local"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "auto"),
        generation_model=os.getenv("GENERATION_MODEL", "qwen3.5-plus"),
        top_k=int(os.getenv("TOP_K", "5")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
        embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", "8")),
        context_char_limit=int(os.getenv("CONTEXT_CHAR_LIMIT", "7000")),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "dense"),
        dense_candidate_k=int(os.getenv("DENSE_CANDIDATE_K", "20")),
        hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.5")),
        table_boost=float(os.getenv("TABLE_BOOST", "0.18")),
        title_boost=float(os.getenv("TITLE_BOOST", "0.22")),
        ocr_enabled=ocr_enabled,
        ocr_backend=os.getenv("OCR_BACKEND", "tesseract"),
        ocr_min_text_chars=int(os.getenv("OCR_MIN_TEXT_CHARS", "80")),
        ocr_lang=os.getenv("OCR_LANG", "chi_sim+eng"),
        ocr_tesseract_cmd=ocr_tesseract_cmd,
        rerank_enabled=rerank_enabled,
        rerank_model=rerank_model,
        rerank_device=os.getenv("RERANK_DEVICE", "auto"),
        rerank_candidate_k=int(os.getenv("RERANK_CANDIDATE_K", "12")),
        rerank_batch_size=int(os.getenv("RERANK_BATCH_SIZE", "4")),
        rerank_max_text_chars=int(os.getenv("RERANK_MAX_TEXT_CHARS", "1200")),
        query_rewrite_enabled=query_rewrite_enabled,
        query_rewrite_model=query_rewrite_model,
        query_rewrite_max_queries=int(os.getenv("QUERY_REWRITE_MAX_QUERIES", "3")),
        query_rewrite_similarity_threshold=float(os.getenv("QUERY_REWRITE_SIMILARITY_THRESHOLD", "0.72")),
    )
