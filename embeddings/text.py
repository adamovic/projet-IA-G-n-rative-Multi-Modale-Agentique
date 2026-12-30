"""Embeddings de texte open source (nomic-embed-text) servis par Ollama, au format LlamaIndex."""

from typing import List

import requests
from llama_index.core.base.embeddings.base import BaseEmbedding

from config import settings


class OllamaTextEmbedding(BaseEmbedding):
    """nomic-embed-text distingue les documents des requêtes par un préfixe."""

    def _embed(self, texts: List[str]) -> List[List[float]]:
        response = requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/embed",
            json={"model": self.model_name, "input": texts},
            timeout=settings.OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["embeddings"]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embeddings([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed([f"search_document: {text}" for text in texts])

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([f"search_query: {query}"])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)


text_embedding = OllamaTextEmbedding(model_name=settings.TEXT_EMBEDDING_MODEL, embed_batch_size=16)
