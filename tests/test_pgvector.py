"""Runs against a real PostgreSQL + pgvector when AURAMIND_TEST_DATABASE_URL is set."""

import os

import pytest

from auramind.providers import HashEmbeddings
from auramind.store import PgVectorStore

DSN = os.getenv("AURAMIND_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="AURAMIND_TEST_DATABASE_URL not set")


def test_pgvector_roundtrip():
    emb = HashEmbeddings(64)
    store = PgVectorStore(DSN, 64, table="chunks_test")
    store.reset()
    texts = ["auxílio home office de 150 reais", "triagem cor amarela 60 minutos"]
    store.add("auramind", "a.md", texts[:1], emb.embed(texts[:1]))
    store.add("medai", "b.md", texts[1:], emb.embed(texts[1:]))

    hits = store.search("medai", emb.embed(["cor amarela"])[0], 5)
    assert [h.source for h in hits] == ["b.md"]
    assert hits[0].score > 0
    assert store.count() == 2 and store.count("auramind") == 1


def test_dimension_mismatch_is_reported():
    PgVectorStore(DSN, 64, table="chunks_test")
    with pytest.raises(ValueError, match="64-dim"):
        PgVectorStore(DSN, 32, table="chunks_test")
