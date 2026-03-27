from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from src.models import ChunkRecord, SearchHit

TOKEN_PATTERN = re.compile(r'[A-Za-z0-9]+|[\u4e00-\u9fff]')


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class LocalBM25Retriever:
    def __init__(self, chunks: list[ChunkRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(chunk.sparse_text or chunk.text) for chunk in chunks]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.term_doc_freq: dict[str, int] = defaultdict(int)
        self.term_freqs: list[Counter[str]] = []

        for tokens in self.doc_tokens:
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf.keys():
                self.term_doc_freq[term] += 1

    def search(self, query: str, top_k: int, category: str | None = None) -> list[SearchHit]:
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: list[tuple[int, float]] = []
        total_docs = len(self.chunks)

        for idx, chunk in enumerate(self.chunks):
            if category and chunk.category != category:
                continue
            score = 0.0
            doc_len = self.doc_lens[idx] or 1
            tf = self.term_freqs[idx]

            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.term_doc_freq.get(term, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1.0))
                score += idf * (freq * (self.k1 + 1) / denom)

            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        hits: list[SearchHit] = []
        for idx, score in scores[:top_k]:
            hits.append(SearchHit(score=float(score), chunk=self.chunks[idx]))
        return hits
