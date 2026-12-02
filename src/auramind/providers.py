"""Model providers.

Production runs on local models served by Ollama, so documents and questions never leave
the network. The ``hash`` embeddings and ``extractive`` chat providers need no model at
all: they keep tests deterministic and let the API run on any laptop.
"""

import hashlib
import math
import re
import unicodedata
from typing import Protocol

import httpx

from .config import Settings


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ChatProvider(Protocol):
    def complete(self, system: str, user: str) -> str: ...


_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def _terms(text: str) -> list[str]:
    """Lowercase, strip accents, drop stopwords and keep a 5-letter stem."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t[:5] for t in _tokens(text) if t not in _STOPWORDS_ASCII and len(t) > 1]


class HashEmbeddings:
    """Bag-of-words feature hashing. Fast, deterministic, no model download."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in _terms(text):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str, dim: int, timeout: float = 60.0):
        self.dim = dim
        self._model = model
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post("/api/embed", json={"model": self._model, "input": texts})
        response.raise_for_status()
        vectors = response.json()["embeddings"]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"Model {self._model} returned {len(vectors[0])} dims, "
                f"AURAMIND_EMBED_DIM is {self.dim}"
            )
        return vectors


class OllamaChat:
    def __init__(self, base_url: str, model: str, timeout: float = 60.0):
        self._model = model
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def complete(self, system: str, user: str) -> str:
        response = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class ExtractiveChat:
    """Answers with the context sentences that best overlap the question.

    A no-model fallback: it never invents text, it only quotes the retrieved sources.
    """

    _SENTENCE = re.compile(r"(?<=[.!?])\s+")

    def complete(self, system: str, user: str) -> str:
        question, _, context = user.partition("\n\nFontes:\n")
        q_tokens = set(_tokens(question)) - _STOPWORDS
        scored: list[tuple[int, str]] = []
        for line in context.splitlines():
            line = re.sub(r"^\[\d+\]\s*", "", line).strip()
            for sentence in self._SENTENCE.split(line):
                overlap = len(q_tokens & set(_tokens(sentence)))
                if overlap:
                    scored.append((overlap, sentence.strip()))
        if not scored:
            return "Não encontrei essa informação nos documentos indexados."
        scored.sort(key=lambda item: item[0], reverse=True)
        best = []
        for _, sentence in scored:
            if sentence not in best:
                best.append(sentence)
            if len(best) == 3:
                break
        return " ".join(best)


_STOPWORDS = {
    "a",
    "o",
    "as",
    "os",
    "de",
    "da",
    "do",
    "das",
    "dos",
    "e",
    "é",
    "em",
    "no",
    "na",
    "para",
    "por",
    "com",
    "um",
    "uma",
    "que",
    "qual",
    "quais",
    "como",
    "quando",
    "the",
    "is",
    "of",
    "to",
    "and",
    "what",
    "how",
    "se",
    "ao",
    "à",
    "eu",
    "meu",
    "minha",
}


def build_embeddings(settings: Settings) -> EmbeddingProvider:
    if settings.embeddings_provider == "ollama":
        return OllamaEmbeddings(
            settings.ollama_url,
            settings.embed_model,
            settings.embed_dim,
            settings.request_timeout_s,
        )
    return HashEmbeddings(settings.embed_dim)


def build_chat(settings: Settings) -> ChatProvider:
    if settings.llm_provider == "ollama":
        return OllamaChat(settings.ollama_url, settings.chat_model, settings.request_timeout_s)
    return ExtractiveChat()


_STOPWORDS_ASCII = {
    unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode() for w in _STOPWORDS
} | {"ate", "sao", "ser", "tem", "mais", "nao", "deve", "devem", "pelo", "pela", "cada"}
