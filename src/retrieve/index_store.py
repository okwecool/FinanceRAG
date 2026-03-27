from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.models import ChunkRecord, SearchHit


def _maybe_import_faiss():
    try:
        import faiss  # type: ignore
    except ImportError:
        return None
    return faiss


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalVectorIndex:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.metadata_path = index_dir / "chunks.jsonl"
        self.vectors_path = index_dir / "vectors.npy"
        self.faiss_path = index_dir / "index.faiss"
        self.manifest_path = index_dir / "manifest.json"
        self._chunks_cache: list[ChunkRecord] | None = None
        self._matrix_cache: np.ndarray | None = None
        self._manifest_cache: dict | None = None
        self._faiss_index_cache = None

    def save(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> dict:
        self.index_dir.mkdir(parents=True, exist_ok=True)

        matrix = np.asarray(vectors, dtype="float32")
        matrix = _normalize(matrix)
        np.save(self.vectors_path, matrix)

        with self.metadata_path.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

        backend = "numpy"
        faiss = _maybe_import_faiss()
        if faiss is not None and len(matrix) > 0:
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            faiss.write_index(index, str(self.faiss_path))
            backend = "faiss"

        manifest = {
            "backend": backend,
            "chunk_count": len(chunks),
            "dimension": int(matrix.shape[1]) if len(matrix) else 0,
        }
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest

    def load_chunks(self) -> list[ChunkRecord]:
        if self._chunks_cache is not None:
            return self._chunks_cache
        if not self.metadata_path.exists():
            raise RuntimeError(f"Index metadata not found: {self.metadata_path}")

        items: list[ChunkRecord] = []
        for line in self.metadata_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(ChunkRecord.from_dict(json.loads(line)))
        self._chunks_cache = items
        return items

    def search(self, query_vector: list[float], top_k: int, category: str | None = None) -> list[SearchHit]:
        chunks = self.load_chunks()
        matrix = self._load_matrix()
        query = np.asarray([query_vector], dtype="float32")
        query = _normalize(query)

        if category:
            return self._search_with_category_filter(chunks, matrix, query, top_k, category)

        manifest = self._load_manifest()
        backend = manifest.get("backend", "numpy")

        if backend == "faiss" and self.faiss_path.exists():
            faiss = _maybe_import_faiss()
            if faiss is not None:
                index = self._load_faiss_index(faiss)
                scores, indices = index.search(query, top_k)
                ranked_indices = indices[0]
                ranked_scores = scores[0]
            else:
                ranked_indices, ranked_scores = self._search_numpy(matrix, query, top_k)
        else:
            ranked_indices, ranked_scores = self._search_numpy(matrix, query, top_k)

        hits: list[SearchHit] = []
        for idx, score in zip(ranked_indices, ranked_scores):
            if idx < 0:
                continue
            hits.append(SearchHit(score=float(score), chunk=chunks[int(idx)]))
        return hits


    def _load_matrix(self) -> np.ndarray:
        if self._matrix_cache is None:
            self._matrix_cache = np.load(self.vectors_path)
        return self._matrix_cache

    def _load_manifest(self) -> dict:
        if self._manifest_cache is None:
            self._manifest_cache = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return self._manifest_cache

    def _load_faiss_index(self, faiss):
        if self._faiss_index_cache is None:
            self._faiss_index_cache = faiss.read_index(str(self.faiss_path))
        return self._faiss_index_cache

    def _search_with_category_filter(
        self,
        chunks: list[ChunkRecord],
        matrix: np.ndarray,
        query: np.ndarray,
        top_k: int,
        category: str,
    ) -> list[SearchHit]:
        filtered_indices = [idx for idx, chunk in enumerate(chunks) if chunk.category == category]
        if not filtered_indices:
            return []

        filtered_matrix = matrix[filtered_indices]
        ranked_local_indices, ranked_scores = self._search_numpy(filtered_matrix, query, top_k)

        hits: list[SearchHit] = []
        for local_idx, score in zip(ranked_local_indices, ranked_scores):
            global_idx = filtered_indices[int(local_idx)]
            hits.append(SearchHit(score=float(score), chunk=chunks[global_idx]))
        return hits

    @staticmethod
    def _search_numpy(
        matrix: np.ndarray,
        query: np.ndarray,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        similarities = matrix @ query[0]
        top_k = min(top_k, len(similarities))
        if top_k == 0:
            return np.array([], dtype=int), np.array([], dtype="float32")
        indices = np.argsort(similarities)[::-1][:top_k]
        scores = similarities[indices]
        return indices, scores
