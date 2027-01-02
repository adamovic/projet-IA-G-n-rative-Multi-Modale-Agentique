"""Streamlit entry point for MaintiDoc."""

import sys
from dataclasses import asdict
from pathlib import Path

import pymupdf
import requests
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

st.set_page_config(page_title="MaintiDoc", page_icon="📄")
st.title("MaintiDoc")

from maintenance import accounts
from ui.auth import require_login

user = require_login()["username"]

# PyTorch et LangChain mettent plusieurs secondes à se charger : la page s'affiche avant.
with st.spinner("Chargement des bibliothèques…"):
    from agents.document_agent import ask_agent
    from config import settings
    from ingestion.indexer import index_pdf
    from rag.pipeline import KIND_LABELS, Answer, answer_question, warnings
    from retrieval.search import Source, local_image

sample = settings.DOCUMENTS_DIR / "Attention is all you need.pdf"
uploaded = st.file_uploader("Importer un PDF (20 Mo maximum)", type=["pdf"], max_upload_size=20)
if uploaded is None and not sample.is_file():
    st.info("Importez un PDF pour commencer.")
    st.stop()

if uploaded is not None and uploaded.size > 20 * 1024 * 1024:
    st.error("Le PDF dépasse la limite de 20 Mo.")
    st.stop()

pdf_bytes = uploaded.getvalue() if uploaded is not None else sample.read_bytes()
filename = uploaded.name if uploaded is not None else sample.name
st.caption(filename if uploaded is not None else f"Document exemple · {filename}")

try:
    with st.status("Indexation du document…") as status:
        doc_hash = index_pdf(pdf_bytes, filename, status.write)
        status.update(label="Document indexé dans PGVector", state="complete")
except (ValueError, pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
    st.error(str(error) if isinstance(error, ValueError) else "Impossible de lire ce PDF.")
    st.stop()
except (ConnectionError, SQLAlchemyError):
    st.error("PostgreSQL est injoignable. Lancez `docker compose up -d --wait`.")
    st.stop()
except (requests.RequestException, RuntimeError):
    st.error("Ollama n’a pas pu traiter le document. Vérifiez que le service et les modèles sont disponibles.")
    st.stop()

if st.session_state.get("chat", ("",))[0] != doc_hash:
    saved = []
    for row in accounts.exchanges(user, doc_hash):
        answer = row["answer"]
        sources = [Source(**{**s, "image_path": local_image(s["image_path"])}) for s in answer["sources"]]
        saved.append((row["question"], Answer(answer["text"], sources, answer["steps"])))
    st.session_state.chat = (doc_hash, saved)
exchanges = st.session_state.chat[1]

agentic = st.toggle("Mode agent (LangChain choisit les outils)", value=True)

for question, answer in exchanges:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        st.text(answer.text)
        if answer.sources:
            for message in warnings(answer):
                st.warning(f"{message} À vérifier.")
        if not answer.sources:
            continue
        images = [s for s in answer.sources if s.image_path and Path(s.image_path).is_file()]
        asked_for_image = any(step.startswith("rechercher_images") for step in answer.steps)
        if asked_for_image:
            for source in images:
                st.image(source.image_path, width=280, caption=f"{source.text.splitlines()[0]} (p. {source.page})")
        pages = sorted({source.page for source in answer.sources})
        st.caption("Pages consultées : " + ", ".join(map(str, pages)))
        with st.expander("Extraits consultés"):
            st.caption("Outils : " + " → ".join(answer.steps))
            for source in answer.sources:
                st.markdown(f"**Page {source.page}** · {KIND_LABELS[source.kind]}")
                if source in images and not asked_for_image:
                    st.image(source.image_path, width=280)
                if source.kind == "table":
                    st.markdown(source.text)
                else:
                    st.text(source.text)

st.caption(
    "Les réponses sont générées et peuvent contenir des erreurs : "
    "vérifiez les extraits consultés avant toute intervention."
)
question = st.chat_input("Votre question sur le document", max_chars=500)
if question and question.strip():
    question = question.strip()
    history = [
        message
        for asked, answer in exchanges
        for message in (("user", asked), ("assistant", answer.text))
    ]
    try:
        with st.spinner("Recherche dans le document…"):
            answer = (
                ask_agent(question, doc_hash, history)
                if agentic
                else answer_question(question, doc_hash)
            )
        exchanges.append((question, answer))
        accounts.save_exchange(user, doc_hash, filename, question, asdict(answer))
        st.rerun()
    except SQLAlchemyError:
        st.error("PostgreSQL est injoignable. Lancez `docker compose up -d --wait`.")
    except Exception as error:  # LangChain relaie les erreurs d'Ollama sous plusieurs types
        st.error(f"La réponse n’a pas pu être générée ({type(error).__name__}). Vérifiez qu’Ollama est démarré.")
