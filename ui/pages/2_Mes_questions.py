"""Questions et réponses de l'utilisateur connecté, tous documents confondus."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from maintenance import accounts
from ui.auth import require_login

st.set_page_config(page_title="MaintiDoc · Mes questions", page_icon="💬")
st.title("Mes questions")
user = require_login()["username"]

rows = accounts.exchanges(user)
if not rows:
    st.info("Aucune question pour le moment.")
    st.stop()

st.caption("Vous seul voyez cette liste dans MaintiDoc. Les dates sont en heure UTC.")
for row in reversed(rows):
    with st.expander(row["question"].replace("\n", " ")):
        st.caption(f"{row['filename']} · {row['created_at']}")
        st.text(row["answer"]["text"])
        pages = sorted({source["page"] for source in row["answer"]["sources"]})
        if pages:
            st.caption("Pages consultées : " + ", ".join(map(str, pages)))

with st.popover("Effacer mes questions"):
    st.write("Toutes vos questions et réponses seront supprimées définitivement.")
    if st.button("Tout effacer", type="primary"):
        accounts.delete_exchanges(user)
        st.session_state.pop("chat", None)
        st.rerun()
