"""Recherche vectorielle dans les index PGVector."""

import re
from dataclasses import dataclass
from functools import lru_cache

from llama_index.core.vector_stores import VectorStoreQuery

from config import settings
from database.vector_stores import clip_store, document_filter, text_store
from embeddings.clip import embed_texts
from embeddings.text import text_embedding
from llm.ollama_client import ollama_client


@dataclass(frozen=True)
class Source:
    kind: str
    page: int
    text: str
    score: float
    image_path: str = ""


def local_image(path: str) -> str:
    """Chemin de l'image sur cette machine : l'index a pu être créé sous Windows et lu dans Docker."""
    return str(settings.EXTRACTED_IMAGES_DIR.joinpath(*re.split(r"[\\/]", path)[-2:])) if path else ""


@lru_cache(maxsize=256)
def to_english(query: str) -> str:
    """CLIP et nomic-embed-text sont surtout anglophones : on cherche aussi en anglais."""
    translation = ollama_client.generate(
        f"Translate to English:\n{query}",
        system_prompt=(
            "You are a translator. Output only the English translation of the text, on one line. "
            "Never answer the question. If the text is already in English, repeat it."
        ),
        temperature=0,
    )
    return translation.splitlines()[0] if translation else query


def _query(store, vector: list[float], doc_hash: str, kind: str | None, top_k: int) -> list[Source]:
    result = store.query(
        VectorStoreQuery(
            query_embedding=vector, similarity_top_k=top_k, filters=document_filter(doc_hash, kind)
        )
    )
    return [
        Source(
            kind=node.metadata["kind"],
            page=node.metadata["page"],
            text=node.text,
            score=float(score),
            image_path=local_image(node.metadata.get("image_path", "")),
        )
        for node, score in zip(result.nodes, result.similarities)
    ]


def search(
    query: str, doc_hash: str, kind: str | None = None, top_k: int = settings.TOP_K_RETRIEVAL
) -> list[Source]:
    """Passages, tableaux et descriptions d'images les plus proches de la requête.

    La requête est posée telle quelle et en anglais ; chaque élément garde son meilleur score.
    """
    best: dict[str, Source] = {}
    for text in dict.fromkeys((query, to_english(query))):
        vector = text_embedding.get_query_embedding(text)
        for source in _query(text_store(), vector, doc_hash, kind, top_k):
            key = f"{source.page}{source.image_path}{source.text}"
            if key not in best or source.score > best[key].score:
                best[key] = source
    return sorted(best.values(), key=lambda source: source.score, reverse=True)[:top_k]


def is_covered(question: str, doc_hash: str) -> bool:
    """Le document contient-il au moins un extrait assez proche de la question ?"""
    best = search(question, doc_hash, top_k=1)
    return bool(best) and best[0].score >= settings.MIN_SIMILARITY


def search_images(query: str, doc_hash: str, top_k: int = 2) -> list[Source]:
    """Images trouvées par leur contenu (CLIP) et par leur description (texte).

    Les deux espaces ont des échelles de score différentes : on fusionne les rangs.
    """
    rankings = (
        _query(clip_store(), embed_texts([to_english(query)])[0], doc_hash, "image", 10),
        search(query, doc_hash, "image", 10),
    )
    scores: dict[str, float] = {}
    found: dict[str, Source] = {}
    for ranking in rankings:
        for rank, source in enumerate(ranking):
            scores[source.image_path] = scores.get(source.image_path, 0) + 1 / (60 + rank)
            found[source.image_path] = source
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [found[path] for path in best]
