"""Recherche documentaire à partir d'une photo, avec demande de précision en cas de doute."""

import os
from dataclasses import dataclass, field

from retrieval.search import Source

# Deux images sans rapport peuvent déjà obtenir un score CLIP élevé : le seuil reste prudent.
PHOTO_MIN_SIMILARITY = float(os.environ.get("PHOTO_MIN_SIMILARITY", "0.85"))


@dataclass
class PhotoAnswer:
    text: str
    image_type: str
    score: float
    sources: list[Source] = field(default_factory=list)


def analyze_photo(path: str, doc_hash: str) -> PhotoAnswer:
    """Compare la photo aux figures indexées. CLIP ne lit ni le texte ni une panne sur la photo."""
    from database.vector_stores import clip_store
    from embeddings.clip import classify_image, embed_image
    from retrieval.search import _query

    vector = embed_image(path)
    image_type, _ = classify_image(vector)
    matches = _query(clip_store(), vector, doc_hash, "image", 1)
    best = matches[0].score if matches else 0.0
    if best < PHOTO_MIN_SIMILARITY:
        return PhotoAnswer(
            f"Type probable : {image_type}. Aucune figure du document n'est assez proche "
            f"(similarité {best:.2f}). Précisez l'équipement, le voyant ou le symptôme.",
            image_type, best,
        )
    source = matches[0]
    return PhotoAnswer(
        f"Figure correspondante, page {source.page} (similarité {best:.2f}) :\n{source.text}",
        image_type, best, [source],
    )
