"""HTTP API: ingest documents and ask questions per assistant profile."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .factory import build_pipeline
from .profiles import PROFILES, get_profile
from .rag import RagPipeline

app = FastAPI(
    title="AuraMind & MedAI",
    version=__version__,
    description="Private RAG assistants on local LLMs.",
)

_pipeline: RagPipeline | None = None


def get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline(get_settings())
    return _pipeline


Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


class DocumentIn(BaseModel):
    profile: str = Field(examples=["auramind"])
    source: str = Field(examples=["politica-home-office.md"])
    text: str = Field(min_length=1)


class AskIn(BaseModel):
    profile: str = Field(examples=["medai"])
    question: str = Field(min_length=3, max_length=2000)


class SourceOut(BaseModel):
    source: str
    score: float
    excerpt: str


class AskOut(BaseModel):
    profile: str
    answer: str
    sources: list[SourceOut]
    redactions: dict[str, int]
    emergency: bool
    refused: bool
    timings_ms: dict[str, float]


def _profile(name: str):
    try:
        return get_profile(name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/health")
def health(pipeline: Pipeline) -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "chunks": {name: pipeline.store.count(p.collection) for name, p in PROFILES.items()},
    }


@app.post("/documents", status_code=201)
def add_document(doc: DocumentIn, pipeline: Pipeline) -> dict:
    result = pipeline.ingest(_profile(doc.profile), doc.source, doc.text)
    return {"source": result.source, "chunks": result.chunks, "redactions": result.redactions}


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, pipeline: Pipeline) -> AskOut:
    answer = pipeline.ask(_profile(body.profile), body.question)
    return AskOut(
        profile=answer.profile,
        answer=answer.answer,
        sources=[
            SourceOut(source=s.source, score=round(s.score, 4), excerpt=s.text[:280])
            for s in answer.sources
        ],
        redactions=answer.redactions,
        emergency=answer.emergency,
        refused=answer.refused,
        timings_ms=answer.timings_ms,
    )


def ingest_folder(pipeline: RagPipeline, folder: Path) -> list[tuple[str, int]]:
    """Index every .md/.txt file under folder/<profile>/."""
    results = []
    for name, profile in PROFILES.items():
        for path in sorted((folder / name).glob("*.[mt][dx]*")):
            if path.suffix not in {".md", ".txt"}:
                continue
            r = pipeline.ingest(profile, path.name, path.read_text(encoding="utf-8"))
            results.append((f"{name}/{path.name}", r.chunks))
    return results
