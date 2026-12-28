import numpy as np
import pytest

from rag.evaluate import metrics
from rag.retrieval import METHODS, Retriever

PASSAGES = ["Paris is the capital of France.", "Python is a programming language.",
            "The Nile is a river in Africa."]


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True):
        v = np.array([[t.count(w) + 0.01 for w in ("Paris", "Python", "Nile")] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("method", METHODS)
def test_finds_right_passage(method):
    assert Retriever(PASSAGES, FakeEncoder()).rank("What is Python?", method)[0] == 1


def test_unknown_method():
    with pytest.raises(ValueError):
        Retriever(PASSAGES, FakeEncoder()).rank("x", "magic")


def test_metrics():
    assert metrics([1, 2]) == {"recall@1": 0.5, "recall@3": 1.0, "mrr": 0.75}
