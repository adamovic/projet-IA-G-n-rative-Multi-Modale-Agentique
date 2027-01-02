"""Jetons d'approbation : une signature qui lie l'accord humain au contenu exact du ticket."""

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VALIDITY_SECONDS = 600


class InvalidApproval(Exception):
    """Le jeton est absent, modifié, expiré ou ne correspond pas au ticket."""


def local_secret(name: str) -> bytes:
    """Secret de l'environnement, sinon secret aléatoire créé dans data/ (ignoré par git)."""
    if value := os.environ.get(name):
        return value.encode()
    path = DATA_DIR / f".{name.lower()}"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as file:
                file.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    return path.read_bytes()


def _sign(draft_id: str, expires: int, user: str, equipment_id: str, title: str, description: str) -> str:
    content = json.dumps([draft_id, expires, user, equipment_id, title, description], ensure_ascii=False)
    return hmac.new(local_secret("APPROVAL_SECRET"), content.encode(), hashlib.sha256).hexdigest()


def issue_token(draft_id: str, user: str, equipment_id: str, title: str, description: str) -> str:
    """À appeler uniquement après l'accord explicite de l'utilisateur."""
    expires = int(time.time()) + VALIDITY_SECONDS
    return f"{draft_id}.{expires}.{_sign(draft_id, expires, user, equipment_id, title, description)}"


def verify_token(token: str, user: str, equipment_id: str, title: str, description: str) -> str:
    """Vérifie le jeton et renvoie l'identifiant du brouillon approuvé."""
    try:
        draft_id, expires, signature = token.split(".")
        expected = _sign(draft_id, int(expires), user, equipment_id, title, description)
    except (ValueError, AttributeError):
        raise InvalidApproval("Jeton d'approbation invalide.") from None
    if not hmac.compare_digest(signature.encode(), expected.encode()):
        raise InvalidApproval("L'approbation ne correspond pas à ce ticket ou à cet utilisateur.")
    if int(expires) < time.time():
        raise InvalidApproval("L'approbation a expiré.")
    return draft_id
