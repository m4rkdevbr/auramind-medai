"""The retrieval-augmented generation pipeline shared by AuraMind and MedAI."""

import time
from dataclasses import dataclass, field

from . import guardrails
from .chunking import chunk_text
from .profiles import Profile
from .providers import ChatProvider, EmbeddingProvider
from .redaction import redact
from .store import StoredChunk, VectorStore


@dataclass
class IngestResult:
    source: str
    chunks: int
    redactions: dict[str, int]


@dataclass
class Answer:
    profile: str
    answer: str
    sources: list[StoredChunk]
    redactions: dict[str, int] = field(default_factory=dict)
    emergency: bool = False
    refused: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class RagPipeline:
    def __init__(
        self,
        embeddings: EmbeddingProvider,
        chat: ChatProvider,
        store: VectorStore,
        top_k: int = 4,
        chunk_words: int = 120,
        chunk_overlap: int = 30,
        min_score: float = 0.05,
    ):
        self.embeddings = embeddings
        self.chat = chat
        self.store = store
        self.top_k = top_k
        self.chunk_words = chunk_words
        self.chunk_overlap = chunk_overlap
        self.min_score = min_score

    def ingest(self, profile: Profile, source: str, text: str) -> IngestResult:
        """Redact personal data, chunk, embed and store a document."""
        clean = redact(text)
        chunks = chunk_text(clean.text, self.chunk_words, self.chunk_overlap)
        if not chunks:
            return IngestResult(source, 0, clean.counts)
        texts = [c.text for c in chunks]
        vectors = self.embeddings.embed(texts)
        self.store.add(profile.collection, source, texts, vectors)
        return IngestResult(source, len(texts), clean.counts)

    def ask(self, profile: Profile, question: str) -> Answer:
        timings: dict[str, float] = {}
        clean = redact(question)
        question = clean.text

        check = guardrails.check_question(question) if profile.medical else None
        if check is not None and not check.allowed:
            return Answer(profile.name, check.message or "", [], clean.counts, refused=True)

        t = time.perf_counter()
        query_vector = self.embeddings.embed([question])[0]
        timings["embed"] = _ms(t)

        t = time.perf_counter()
        hits = [
            h
            for h in self.store.search(profile.collection, query_vector, self.top_k)
            if h.score >= self.min_score
        ]
        timings["retrieve"] = _ms(t)

        if not hits:
            text = "Não encontrei essa informação nos documentos indexados."
        else:
            context = "\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))
            t = time.perf_counter()
            text = self.chat.complete(
                profile.system_prompt, f"Pergunta: {question}\n\nFontes:\n{context}"
            )
            timings["generate"] = _ms(t)

        emergency = bool(check and check.emergency)
        if profile.medical:
            text = guardrails.finalize_answer(text, emergency)

        timings["total"] = round(sum(timings.values()), 2)
        return Answer(profile.name, text, hits, clean.counts, emergency, False, timings)
