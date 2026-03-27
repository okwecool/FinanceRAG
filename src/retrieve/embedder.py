from __future__ import annotations

from typing import Iterable


def ensure_openai() -> None:
    try:
        import openai  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: openai. Run `pip install -r requirements.txt` first."
        ) from exc


def ensure_sentence_transformers() -> None:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: sentence-transformers. Run `pip install -r requirements.txt` first."
        ) from exc


class DashScopeEmbedder:
    def __init__(self, api_key: str, base_url: str, model: str, batch_size: int = 16) -> None:
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not configured.")

        ensure_openai()
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.batch_size = max(1, min(batch_size, 10))

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        response = self._client.embeddings.create(model=self.model, input=[query])
        return response.data[0].embedding


class LocalSentenceTransformerEmbedder:
    def __init__(self, model: str, device: str = "auto", batch_size: int = 16) -> None:
        ensure_sentence_transformers()
        from sentence_transformers import SentenceTransformer

        resolved_device = self._resolve_device(device)
        self._model = SentenceTransformer(model, device=resolved_device)
        self.model = model
        self.device = resolved_device
        self.batch_size = max(1, batch_size)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device

        try:
            import torch
        except ImportError:
            return "cpu"

        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []

        vectors = self._model.encode(
            items,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self._model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


class LocalCrossEncoderReranker:
    def __init__(self, model: str, device: str = "auto", batch_size: int = 4, max_text_chars: int = 1200) -> None:
        if not model:
            raise RuntimeError("RERANK_MODEL is not configured.")

        ensure_sentence_transformers()
        from sentence_transformers import CrossEncoder

        resolved_device = LocalSentenceTransformerEmbedder._resolve_device(device)
        self._model = CrossEncoder(model, device=resolved_device)
        self.model = model
        self.device = resolved_device
        self.batch_size = max(1, batch_size)
        self.max_text_chars = max(200, max_text_chars)

    def rerank(self, query: str, hits: list) -> list:
        if not hits:
            return []

        pairs = [(query, hit.chunk.text[: self.max_text_chars]) for hit in hits]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)

        reranked = []
        for hit, score in zip(hits, scores):
            hit.rerank_score = float(score)
            reranked.append(hit)
        reranked.sort(key=lambda item: item.rerank_score if item.rerank_score is not None else item.score, reverse=True)
        return reranked


def create_embedder(settings) -> DashScopeEmbedder | LocalSentenceTransformerEmbedder:
    backend = settings.embedding_backend.lower()
    if backend == "local":
        return LocalSentenceTransformerEmbedder(
            model=settings.embedding_model,
            device=settings.embedding_device,
            batch_size=settings.embed_batch_size,
        )
    if backend == "dashscope":
        return DashScopeEmbedder(
            api_key=settings.dashscope_api_key or "",
            base_url=settings.dashscope_base_url,
            model=settings.embedding_model,
            batch_size=settings.embed_batch_size,
        )
    raise RuntimeError(f"Unsupported embedding backend: {settings.embedding_backend}")


def create_reranker(settings) -> LocalCrossEncoderReranker | None:
    if not settings.rerank_enabled:
        return None
    return LocalCrossEncoderReranker(
        model=settings.rerank_model or "",
        device=settings.rerank_device,
        batch_size=settings.rerank_batch_size,
        max_text_chars=settings.rerank_max_text_chars,
    )
