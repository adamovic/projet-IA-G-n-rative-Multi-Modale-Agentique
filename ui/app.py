"""Streamlit entry point for MaintiDoc."""

import hashlib
import sys
from pathlib import Path

import pymupdf
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings
from rag.pdf_qa import answer_question, extract_passages

st.set_page_config(page_title="MaintiDoc", page_icon="📄")
st.title("MaintiDoc")

sample = settings.DOCUMENTS_DIR / "Attention is all you need.pdf"
uploaded = st.file_uploader("Importer un PDF (20 Mo maximum)", type=["pdf"])
if uploaded is None and not sample.is_file():
    st.info("Importez un PDF pour commencer.")
    st.stop()

if uploaded is not None and uploaded.size > 20 * 1024 * 1024:
    st.error("Le PDF dépasse la limite de 20 Mo.")
    st.stop()

pdf_bytes = uploaded.getvalue() if uploaded is not None else sample.read_bytes()
st.caption(uploaded.name if uploaded is not None else f"Document exemple · {sample.name}")

document_hash = hashlib.sha256(pdf_bytes).hexdigest()
if st.session_state.get("document_hash") != document_hash:
    st.session_state.pop("result", None)
    try:
        st.session_state.passages = extract_passages(pdf_bytes)
    except (ValueError, pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        st.error(str(error) if isinstance(error, ValueError) else "Impossible de lire ce PDF.")
        st.stop()
    st.session_state.document_hash = document_hash

with st.form("question"):
    question = st.text_input("Votre question sur le document", max_chars=500)
    submitted = st.form_submit_button("Poser la question", type="primary")

if submitted:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Saisissez une question.")
    else:
        try:
            with st.spinner("Recherche dans le document…"):
                answer, sources = answer_question(question.strip(), st.session_state.passages)
            st.session_state.result = (question.strip(), answer, sources)
        except (requests.RequestException, RuntimeError):
            st.error("Ollama n’a pas pu répondre. Vérifiez que le service et le modèle sont disponibles.")

if "result" in st.session_state:
    question, answer, sources = st.session_state.result
    st.subheader("Réponse")
    st.text(question)
    st.text(answer)
    if sources:
        with st.expander("Extraits consultés"):
            for source in sources:
                st.markdown(f"**Page {source.page}**")
                st.text(source.text)
