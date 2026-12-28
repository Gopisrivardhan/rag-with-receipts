from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, data
from .retrieval import Retriever


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    method: Literal["keyword", "dense", "hybrid"] = "hybrid"


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import SentenceTransformer

    from .model import Model

    passages, _ = data.load()
    app.state.retriever = Retriever(passages, SentenceTransformer(config.EMBEDDER))
    app.state.model = Model()
    yield


app = FastAPI(title="RAG with Receipts", lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/ask")
def ask(query: Query, request: Request):
    retriever, model = request.app.state.retriever, request.app.state.model
    ranked = retriever.rank(query.question, query.method)[: config.TOP_K]
    sources = [retriever.passages[i] for i in ranked]
    context = "\n\n".join(sources)
    answer = model.generate(query.question, context)
    return {"sentences": model.check(query.question, context, answer), "sources": sources}
