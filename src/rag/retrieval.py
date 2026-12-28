import re

import numpy as np
from rank_bm25 import BM25Okapi

METHODS = ("keyword", "dense", "hybrid")


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, passages: list[str], encoder):
        """encoder: anything with encode(texts, normalize_embeddings=True)."""
        self.passages = passages
        self.encoder = encoder
        self.bm25 = BM25Okapi([words(p) for p in passages])
        self.vectors = encoder.encode(passages, normalize_embeddings=True)

    def rank(self, query: str, method: str = "hybrid") -> np.ndarray:
        """Passage indices, best first."""
        if method == "keyword":
            return np.argsort(-self.bm25.get_scores(words(query)))
        if method == "dense":
            vector = self.encoder.encode([query], normalize_embeddings=True)[0]
            return np.argsort(-(self.vectors @ vector))
        if method == "hybrid":  # reciprocal rank fusion
            score = np.zeros(len(self.passages))
            for name in ("keyword", "dense"):
                score[self.rank(query, name)] += 1 / (60 + np.arange(1, len(score) + 1))
            return np.argsort(-score)
        raise ValueError(f"Unknown method: {method}")
