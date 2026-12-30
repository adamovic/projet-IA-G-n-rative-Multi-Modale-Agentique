"""Tables vectorielles PGVector gérées par LlamaIndex."""

from functools import lru_cache

from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.vector_stores.postgres import PGVectorStore

from config import settings


def _store(table: str, dimension: int) -> PGVectorStore:
    return PGVectorStore.from_params(
        host=settings.POSTGRES_HOST,
        port=str(settings.POSTGRES_PORT),
        database=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        table_name=table,
        embed_dim=dimension,
        use_jsonb=True,
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )


@lru_cache(maxsize=1)
def text_store() -> PGVectorStore:
    """Passages, tableaux et descriptions d'images (embeddings de texte)."""
    return _store("maintidoc_text", settings.TEXT_EMBEDDING_DIM)


@lru_cache(maxsize=1)
def clip_store() -> PGVectorStore:
    """Images (embeddings CLIP)."""
    return _store("maintidoc_clip", settings.CLIP_EMBEDDING_DIM)


def document_filter(doc_hash: str, kind: str | None = None) -> MetadataFilters:
    filters = [MetadataFilter(key="doc_hash", value=doc_hash)]
    if kind:
        filters.append(MetadataFilter(key="kind", value=kind))
    return MetadataFilters(filters=filters)
