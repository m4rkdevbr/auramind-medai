"""Vector stores: in-memory for tests and demos, PostgreSQL + pgvector for real use."""

import math
import uuid
from dataclasses import dataclass
from typing import Protocol

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector


@dataclass
class StoredChunk:
    id: str
    collection: str
    source: str
    text: str
    score: float = 0.0


class VectorStore(Protocol):
    def add(
        self, collection: str, source: str, texts: list[str], vectors: list[list[float]]
    ) -> int: ...

    def search(self, collection: str, vector: list[float], k: int) -> list[StoredChunk]: ...

    def count(self, collection: str | None = None) -> int: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryStore:
    def __init__(self) -> None:
        self._rows: list[tuple[StoredChunk, list[float]]] = []

    def add(self, collection, source, texts, vectors):
        for text, vector in zip(texts, vectors, strict=True):
            chunk = StoredChunk(str(uuid.uuid4()), collection, source, text)
            self._rows.append((chunk, vector))
        return len(texts)

    def search(self, collection, vector, k):
        scored = [
            StoredChunk(c.id, c.collection, c.source, c.text, _cosine(vector, v))
            for c, v in self._rows
            if c.collection == collection
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:k]

    def count(self, collection=None):
        return sum(1 for c, _ in self._rows if collection in (None, c.collection))


class PgVectorStore:
    """Chunks live in one table with an HNSW cosine index, filtered by collection."""

    def __init__(self, dsn: str, dim: int, table: str = "chunks"):
        if not table.isidentifier():
            raise ValueError("table must be a plain SQL identifier")
        self._dim = dim
        self._t = table
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self._t} (
                id uuid PRIMARY KEY,
                collection text NOT NULL,
                source text NOT NULL,
                content text NOT NULL,
                embedding vector({dim}) NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_embedding_idx "
            f"ON {table} USING hnsw (embedding vector_cosine_ops)"
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_collection_idx ON {table} (collection)"
        )
        existing = self._conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attname = 'embedding'",
            (table,),
        ).fetchone()
        if existing and existing[0] != dim:
            raise ValueError(
                f"Table {table} stores {existing[0]}-dim vectors but the embedding model "
                f"produces {dim}. Use a new table or re-index."
            )

    def add(self, collection, source, texts, vectors):
        with self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self._t} (id, collection, source, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (uuid.uuid4(), collection, source, text, Vector(vector))
                    for text, vector in zip(texts, vectors, strict=True)
                ],
            )
        return len(texts)

    def search(self, collection, vector, k):
        rows = self._conn.execute(
            "SELECT id, collection, source, content, 1 - (embedding <=> %s) AS score "
            f"FROM {self._t} WHERE collection = %s ORDER BY embedding <=> %s LIMIT %s",
            (Vector(vector), collection, Vector(vector), k),
        ).fetchall()
        return [StoredChunk(str(r[0]), r[1], r[2], r[3], float(r[4])) for r in rows]

    def count(self, collection=None):
        if collection is None:
            return self._conn.execute(f"SELECT count(*) FROM {self._t}").fetchone()[0]
        return self._conn.execute(
            f"SELECT count(*) FROM {self._t} WHERE collection = %s", (collection,)
        ).fetchone()[0]

    def reset(self) -> None:
        self._conn.execute(f"TRUNCATE {self._t}")
