# RAG with Receipts

Ask a question and get an answer from Wikipedia passages, with the sources shown and each sentence scored for possible lack of support.

![Demo](demo.png)

## Features
- Three retrieval methods: keyword (BM25), dense (MiniLM) and hybrid (reciprocal rank fusion)
- Answers generated locally by Qwen2.5-0.5B-Instruct
- Sentence-level support check using attention patterns
- FastAPI backend, web page, unit tests and Dockerfile

## Architecture
```mermaid
flowchart LR
    Q[Question] --> R[Retriever] --> P[Top 3 passages]
    P --> L[Qwen2.5-0.5B] --> A[Answer] --> D[Attention detector] --> S[Scored sentences]
```

## Setup
Needs Python 3.10 to 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
uvicorn rag.api:app
```
Open http://localhost:8000. The first start downloads the models and data.

## Support checking (optional)
Place `detector.joblib` in `models/`. It is not included in this repository, and without it answers show as "not checked". Use the same scikit-learn version that trained it.

## Results

### Retrieval (500 SQuAD dev questions)
Run `python -m rag.evaluate`.

| Method | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| keyword | 0.806 | 0.906 | 0.861 |
| dense |  0.684 | 0.844 | 0.775 |
| hybrid | 0.770 | 0.908 | 0.846 |

### Detector
0.895 sentence-level AUROC on 300 RAGTruth QA test answers. This was measured with the standalone detector, not on answers from this app.

## Limitations
- Only covers the topics in the SQuAD dev passages.
- Always retrieves three passages, even when none is relevant, so it can answer confidently and wrongly.
- The detector can miss small factual errors, such as a wrong year.

## Credits
- Detector adapted from [arXiv:2602.18145](https://arxiv.org/abs/2602.18145)
- Data: [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) and [RAGTruth](https://github.com/ParticleMedia/RAGTruth)
