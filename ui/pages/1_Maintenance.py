"""Page de démonstration : historique, tickets et approbation humaine."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents.maintenance_graph import decide, run
from maintenance.store import EQUIPMENT, USERS

st.set_page_config(page_title="MaintiDoc · Maintenance", page_icon="🔧")
st.title("Maintenance")
st.caption("Service simulé, données fictives. Un ticket n'est créé qu'après votre approbation.")

user = st.selectbox("Utilisateur (démonstration)", list(USERS), format_func=lambda u: f"{u} · {USERS[u][0]}")
equipment = st.selectbox(
    "Équipement", [item[0] for item in EQUIPMENT], format_func=lambda i: f"{i} · {dict((e[0], e[2]) for e in EQUIPMENT)[i]}"
)
# Changer d'utilisateur abandonne l'affichage du brouillon d'un autre.
if st.session_state.get("maintenance_user") != user:
    st.session_state.maintenance_user = user
    st.session_state.result = None

left, right = st.columns(2)
if left.button("Voir l'historique", width="stretch"):
    st.session_state.result = run(user, f"Historique de {equipment}")
if right.button("Voir les tickets ouverts", width="stretch"):
    st.session_state.result = run(user, f"Tickets de {equipment}")

with st.form("ticket"):
    problem = st.text_area("Problème constaté", max_chars=1000)
    if st.form_submit_button("Préparer un ticket") and problem.strip():
        st.session_state.result = run(user, f"Créer un ticket pour {equipment} : {problem.strip()}")

result = st.session_state.get("result")
if result and result.get("draft"):
    draft = result["draft"]
    st.subheader("Brouillon à approuver")
    st.text(f"Équipement : {draft['equipment_id']}\nTitre : {draft['title']}\n{draft['description']}")
    yes, no = st.columns(2)
    approved = yes.button("Approuver et créer", type="primary", width="stretch")
    if approved or no.button("Annuler", width="stretch"):
        st.session_state.result = decide(user, result["thread_id"], approved)
        st.rerun()
elif result:
    st.text(result["answer"])
