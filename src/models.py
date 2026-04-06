from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class ChunkRecord:
    doc_id: str
    file_path: str
    category: str
    page_num: int
    chunk_id: str
    text: str
    sparse_text: str | None = None
    content_type: str = "text"
    extraction_method: str = "text"
    table_title: str | None = None
    figure_caption: str | None = None
    image_path: str | None = None
    ocr_confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ChunkRecord":
        return cls(
            doc_id=data["doc_id"],
            file_path=data["file_path"],
            category=data["category"],
            page_num=data["page_num"],
            chunk_id=data["chunk_id"],
            text=data["text"],
            sparse_text=data.get("sparse_text"),
            content_type=data.get("content_type", "text"),
            extraction_method=data.get("extraction_method", "text"),
            table_title=data.get("table_title"),
            figure_caption=data.get("figure_caption"),
            image_path=data.get("image_path"),
            ocr_confidence=data.get("ocr_confidence"),
        )


@dataclass(slots=True)
class SearchHit:
    score: float
    chunk: ChunkRecord
    rerank_score: float | None = None
