"""Indexation d'un PDF dans PGVector : texte, tableaux et images."""

import hashlib
import re
from pathlib import Path
from typing import Callable

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document as LlamaDocument
from llama_index.core.schema import TextNode

from config import settings, setup_logger
from database.connection import get_db_session, init_database
from database.models import Document
from database.vector_stores import clip_store, document_filter, text_store
from embeddings.clip import classify_image, embed_image
from embeddings.text import text_embedding
from ingestion.pdf_reader import MaintiDocPDFReader
from llm.ollama_client import ollama_client

logger = setup_logger("ingestion.indexer")

# À augmenter quand l'extraction change : les documents déjà indexés sont alors refaits.
INDEX_VERSION = 2


def describe_image(image: LlamaDocument, image_type: str, texts: list[LlamaDocument]) -> str:
    """Description en français, rédigée par Qwen à partir de la légende et du texte voisin.

    Qwen 2.5 1.5B ne voit pas l'image : seul CLIP l'analyse (type d'image).
    """
    caption = image.metadata["caption"]
    label = re.match(r"\w+\.?\s*\d+", caption)
    mentions = []
    for document in texts:
        for paragraph in document.text.split("\n\n"):
            if label and re.match(rf"{re.escape(label.group())}\s*[:.]", paragraph):
                continue
            near = abs(document.metadata["page"] - image.metadata["page"]) <= 1
            if label and label.group() in paragraph or not label and near:
                mentions.append(paragraph)
    context = "\n".join(mentions)[:1500]
    if not caption and not context:
        return f"Image de type {image_type}, sans légende."
    return ollama_client.generate(
        f"Légende : {caption or 'aucune'}\nType d'image : {image_type}\n"
        f"Texte du document sur cette image :\n{context}\n\n"
        "Décris cette image en deux phrases en français.",
        system_prompt=(
            "Tu rédiges des descriptions d'images pour un moteur de recherche. "
            "Utilise uniquement la légende et le texte fournis, garde les termes techniques "
            "anglais et n'invente aucun détail visuel."
        ),
        temperature=0,
    )


def is_indexed(doc_hash: str) -> bool:
    with get_db_session() as session:
        row = session.query(Document).filter_by(file_hash=doc_hash).one_or_none()
        return row is not None and (row.doc_metadata or {}).get("version") == INDEX_VERSION


def index_pdf(
    pdf_bytes: bytes, filename: str, progress: Callable[[str], None] = lambda message: None
) -> str:
    """Indexe le PDF s'il ne l'est pas déjà et renvoie son empreinte SHA-256."""
    doc_hash = hashlib.sha256(pdf_bytes).hexdigest()
    if not init_database():
        raise ConnectionError("PostgreSQL est injoignable.")
    if is_indexed(doc_hash):
        return doc_hash

    short = doc_hash[:12]
    pdf_path = settings.DOCUMENTS_DIR / filename
    if not pdf_path.is_file() or pdf_path.read_bytes() != pdf_bytes:
        pdf_path = settings.DATA_DIR / "uploads" / f"{short}.pdf"
        pdf_path.parent.mkdir(exist_ok=True)
        pdf_path.write_bytes(pdf_bytes)

    progress("Extraction du texte, des tableaux et des images…")
    documents = MaintiDocPDFReader().load_data(pdf_path, settings.EXTRACTED_IMAGES_DIR / short)
    by_kind = {
        kind: [document for document in documents if document.metadata["kind"] == kind]
        for kind in ("text", "table", "image")
    }
    for kind, folder in (("text", settings.EXTRACTED_TEXT_DIR), ("table", settings.EXTRACTED_TABLES_DIR)):
        (folder / f"{short}.md").write_text(
            "\n\n".join(f"<!-- page {d.metadata['page']} -->\n{d.text}" for d in by_kind[kind]),
            encoding="utf-8",
        )

    splitter = SentenceSplitter(
        chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
    )
    nodes = splitter.get_nodes_from_documents(by_kind["text"])
    nodes += [TextNode(text=d.text, metadata=dict(d.metadata)) for d in by_kind["table"]]

    image_nodes = []
    for position, image in enumerate(by_kind["image"], 1):
        progress(f"Description de l'image {position}/{len(by_kind['image'])}…")
        vector = embed_image(image.metadata["image_path"])
        image_type, score = classify_image(vector)
        description = describe_image(image, image_type, by_kind["text"])
        metadata = {**image.metadata, "image_type": image_type, "image_type_score": round(score, 3)}
        text = "\n".join(part for part in (metadata["caption"], description) if part)
        nodes.append(TextNode(text=text, metadata=dict(metadata)))
        image_nodes.append(TextNode(text=text, metadata=dict(metadata), embedding=vector))

    progress(f"Calcul des embeddings de {len(nodes)} éléments…")
    for node in nodes + image_nodes:
        node.metadata["doc_hash"] = doc_hash
        node.metadata["filename"] = filename
    vectors = text_embedding.get_text_embedding_batch([node.text for node in nodes])
    for node, vector in zip(nodes, vectors, strict=True):
        node.embedding = vector

    # Une indexation interrompue ou une ancienne version est remplacée, jamais doublée.
    for store, items in ((text_store(), nodes), (clip_store(), image_nodes)):
        store.delete_nodes(filters=document_filter(doc_hash))
        if items:
            store.add(items)

    counts = {kind: sum(n.metadata["kind"] == kind for n in nodes) for kind in by_kind}
    with get_db_session() as session:
        row = session.query(Document).filter_by(file_hash=doc_hash).one_or_none()
        if row is None:
            row = Document(file_hash=doc_hash)
            session.add(row)
        row.filename = filename
        row.file_path = str(pdf_path)
        row.total_pages = max(d.metadata["page"] for d in documents)
        row.doc_metadata = {"version": INDEX_VERSION, "counts": counts}
    logger.info("Document %s indexé : %s", filename, counts)
    return doc_hash
