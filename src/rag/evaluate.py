import random

import numpy as np

from . import config, data
from .retrieval import METHODS, Retriever


def metrics(ranks: list[int]) -> dict[str, float]:
    r = np.array(ranks)
    return {"recall@1": float(np.mean(r == 1)), "recall@3": float(np.mean(r <= 3)),
            "mrr": float(np.mean(1 / r))}


def main(n: int = 500) -> None:
    from sentence_transformers import SentenceTransformer

    passages, questions = data.load()
    retriever = Retriever(passages, SentenceTransformer(config.EMBEDDER))
    sample = random.Random(42).sample(questions, n)
    lines = ["| Method | Recall@1 | Recall@3 | MRR |", "|---|---|---|---|"]
    for method in METHODS:
        ranks = [int(np.where(retriever.rank(q, method) == gold)[0][0]) + 1 for q, gold in sample]
        lines.append(f"| {method} | " + " | ".join(f"{v:.3f}" for v in metrics(ranks).values()) + " |")
    report = "\n".join(lines) + f"\n\n{n} questions, {len(passages)} passages.\n"
    config.REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.REPORT_FILE.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
