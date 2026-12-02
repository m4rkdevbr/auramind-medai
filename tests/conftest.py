from pathlib import Path

import pytest

from auramind.api import ingest_folder
from auramind.providers import ExtractiveChat, HashEmbeddings
from auramind.rag import RagPipeline
from auramind.store import InMemoryStore

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


@pytest.fixture
def pipeline() -> RagPipeline:
    p = RagPipeline(HashEmbeddings(256), ExtractiveChat(), InMemoryStore(), top_k=3)
    ingest_folder(p, SAMPLE_DOCS)
    return p
