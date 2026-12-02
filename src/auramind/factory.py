from .config import Settings
from .providers import build_chat, build_embeddings
from .rag import RagPipeline
from .store import InMemoryStore, PgVectorStore, VectorStore


def build_store(settings: Settings) -> VectorStore:
    if settings.vector_store == "pgvector":
        return PgVectorStore(settings.database_url, settings.embed_dim)
    return InMemoryStore()


def build_pipeline(settings: Settings) -> RagPipeline:
    return RagPipeline(
        embeddings=build_embeddings(settings),
        chat=build_chat(settings),
        store=build_store(settings),
        top_k=settings.top_k,
        chunk_words=settings.chunk_words,
        chunk_overlap=settings.chunk_overlap,
    )
