"""Mot de passe de l'utilisateur connecté et, pour le responsable, gestion des comptes."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from maintenance import accounts
from maintenance.store import FAMILIES, ROLES
from ui.auth import require_login

st.set_page_config(page_title="MaintiDoc · Comptes", page_icon="👤")
st.title("Comptes")
account = require_login()
user = account["username"]


def password_input(label: str, kind: str = "new-password") -> str:
    return st.text_input(label, type="password", max_chars=accounts.MAX_PASSWORD, autocomplete=kind)


def attempt(action, *args) -> bool:
    try:
        action(*args)
    except accounts.AccountError as error:
        st.error(str(error))
        return False
    return True


if message := st.session_state.pop("account_message", None):
    st.success(message)

with st.form("password", clear_on_submit=True):
    st.subheader("Changer mon mot de passe")
    current = password_input("Mot de passe actuel", "current-password")
    new, again = password_input("Nouveau mot de passe"), password_input("Confirmer le nouveau mot de passe")
    if st.form_submit_button("Changer"):
        if new != again:
            st.error("Les deux mots de passe sont différents.")
        elif attempt(accounts.change_password, user, current, new):
            st.session_state.login = (user, accounts.get(user)["password_hash"])
            st.success("Mot de passe changé.")

st.subheader("Telegram")
if accounts.has_telegram(user):
    st.write("Un compte Telegram est relié à votre compte.")
    if st.button("Supprimer le lien"):
        accounts.unlink_telegram(user)
        st.rerun()
else:
    st.write("Reliez votre compte Telegram pour poser vos questions et gérer vos tickets depuis le bot.")
    if st.button("Obtenir un code"):
        st.code(f"/link {accounts.telegram_code(user)}", language=None)
        st.caption("Envoyez ce message au bot dans les dix minutes. Ne le partagez pas.")

if account["role"] != "responsable":
    st.stop()

HELP = "Le responsable accède à tous les équipements."
with st.form("create"):
    st.subheader("Ajouter un utilisateur")
    name = st.text_input("Identifiant", max_chars=30, autocomplete="off")
    password = password_input("Mot de passe provisoire")
    role = st.selectbox("Rôle", ROLES, index=1)
    families = st.multiselect("Équipements autorisés", FAMILIES, help=HELP, placeholder="Choisir")
    if st.form_submit_button("Ajouter") and attempt(accounts.create, user, name, password, role, families):
        st.session_state.account_message = f"Compte {accounts.normalize(name)} créé."
        st.rerun()

st.subheader("Modifier un utilisateur")
people = {row["username"]: row for row in accounts.list_all(user)}
chosen = st.selectbox("Utilisateur", list(people), format_func=lambda u: f"{u} · {people[u]['role']}")
with st.form(f"update-{chosen}"):
    role = st.selectbox("Rôle", ROLES, index=ROLES.index(people[chosen]["role"]))
    families = st.multiselect(
        "Équipements autorisés", FAMILIES, default=[f for f in people[chosen]["families"].split(",") if f],
        help=HELP, placeholder="Choisir",
    )
    password = password_input("Nouveau mot de passe (vide : inchangé)")
    if st.form_submit_button("Enregistrer") and attempt(accounts.update, user, chosen, role, families, password):
        if chosen == user:
            st.session_state.login = (user, accounts.get(user)["password_hash"])
        st.session_state.account_message = f"Compte {chosen} modifié."
        st.rerun()
