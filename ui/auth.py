"""Connexion Streamlit. Chaque page appelle require_login() avant d'afficher quoi que ce soit."""

import streamlit as st

from maintenance import accounts


def _open_session(account: dict) -> None:
    st.session_state.clear()
    # L'empreinte du mot de passe ferme la session si le mot de passe change.
    st.session_state.login = (account["username"], account["password_hash"])


def _login_form() -> None:
    first = not accounts.has_accounts()
    st.subheader("Créer le compte responsable" if first else "Connexion")
    if first:
        st.caption("Aucun compte n'existe encore. Ce premier compte pourra ensuite créer les autres.")
    with st.form("login_form"):
        username = st.text_input("Identifiant", max_chars=30, autocomplete="username")
        password = st.text_input(
            "Mot de passe", type="password", max_chars=accounts.MAX_PASSWORD,
            autocomplete="new-password" if first else "current-password",
        )
        again = st.text_input(
            "Confirmer le mot de passe", type="password", max_chars=accounts.MAX_PASSWORD, autocomplete="new-password"
        ) if first else password
        if not st.form_submit_button("Créer le compte" if first else "Se connecter", type="primary"):
            return
    try:
        if password != again:
            raise accounts.AccountError("Les deux mots de passe sont différents.")
        if first:
            accounts.create_first(username, password)
        _open_session(accounts.authenticate(username, password))
    except accounts.AccountError as error:
        st.error(str(error))
        return
    st.rerun()


def require_login() -> dict:
    """Renvoie le compte connecté, relu dans la base à chaque affichage. Sinon, affiche la connexion."""
    username, password_hash = st.session_state.get("login", ("", ""))
    account = accounts.get(username)
    if account is None or account["password_hash"] != password_hash:
        if username:  # sinon clear() effacerait aussi le clic sur « Se connecter »
            st.session_state.clear()
        _login_form()
        st.stop()
    with st.sidebar:
        st.caption(f"Connecté : {username} · {account['role']}")
        if st.button("Se déconnecter", width="stretch"):
            st.session_state.clear()
            st.rerun()
    return account
