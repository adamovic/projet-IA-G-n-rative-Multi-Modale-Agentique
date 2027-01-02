"""Comptes, connexion et conversations, dans la même base SQLite que la maintenance."""

import hashlib
import hmac
import json
import re
import secrets
import time
from contextlib import closing

from maintenance.store import FAMILIES, ROLES, connect

MIN_PASSWORD = 8
MAX_PASSWORD = 128
MAX_FAILURES = 5
LOCK_SECONDS = 300
CODE_SECONDS = 600
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # sans 0/O ni 1/I


class AccountError(ValueError):
    """Saisie refusée ; le message peut être affiché tel quel."""


def _scrypt(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=5).hex()


def _hash(password: str) -> str:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise AccountError(f"Le mot de passe doit contenir de {MIN_PASSWORD} à {MAX_PASSWORD} caractères.")
    salt = secrets.token_hex(16)
    return f"{salt}${_scrypt(password, salt)}"


def _matches(password: str, stored: str) -> bool:
    salt, expected = stored.split("$")
    return hmac.compare_digest(_scrypt(password[: MAX_PASSWORD + 1], salt), expected)


# Comparé quand le compte n'existe pas, pour que la durée ne révèle pas les noms existants.
_UNKNOWN = f"{'00' * 16}${'00' * 64}"


def normalize(username: str) -> str:
    return username.strip().lower()


def _check_rights(role: str, families) -> str:
    if role not in ROLES or not set(families) <= set(FAMILIES):
        raise AccountError("Rôle ou famille d'équipements inconnu.")
    return ",".join(sorted(families))


def _check_name(username: str) -> str:
    username = normalize(username)
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,29}", username):
        raise AccountError("L'identifiant doit contenir de 3 à 30 lettres sans accent, chiffres, points ou tirets.")
    return username


def has_accounts() -> bool:
    with closing(connect()) as db:
        return db.execute("SELECT 1 FROM accounts LIMIT 1").fetchone() is not None


def create_first(username: str, password: str) -> None:
    """Le premier compte est responsable. Impossible dès qu'un compte existe."""
    username, password_hash = _check_name(username), _hash(password)
    with closing(connect()) as db, db:
        created = db.execute(
            "INSERT INTO accounts (username, password_hash, role, families)"
            " SELECT ?, ?, 'responsable', '' WHERE NOT EXISTS (SELECT 1 FROM accounts)",
            (username, password_hash),
        ).rowcount
    if not created:
        raise AccountError("Un compte existe déjà. Demandez un accès au responsable.")


def get(username: str) -> dict | None:
    with closing(connect()) as db:
        row = db.execute("SELECT * FROM accounts WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def _require_manager(db, actor: str) -> None:
    row = db.execute("SELECT role FROM accounts WHERE username = ?", (actor,)).fetchone()
    if row is None or row["role"] != "responsable":
        raise AccountError("Seul un responsable peut gérer les comptes.")


def list_all(actor: str) -> list[dict]:
    with closing(connect()) as db:
        _require_manager(db, actor)
        return [dict(r) for r in db.execute("SELECT username, role, families FROM accounts ORDER BY username")]


def create(actor: str, username: str, password: str, role: str, families=()) -> None:
    username, rights = _check_name(username), _check_rights(role, families)
    with closing(connect()) as db, db:
        _require_manager(db, actor)
        created = db.execute(
            "INSERT OR IGNORE INTO accounts (username, password_hash, role, families) VALUES (?, ?, ?, ?)",
            (username, _hash(password), role, rights),
        ).rowcount
    if not created:
        raise AccountError("Cet identifiant est déjà utilisé.")


def update(actor: str, username: str, role: str, families=(), password: str = "") -> None:
    """Change les droits et, si un mot de passe est donné, le remplace."""
    rights = _check_rights(role, families)
    if actor == username and role != "responsable":
        raise AccountError("Vous ne pouvez pas retirer votre propre rôle de responsable.")
    with closing(connect()) as db, db:
        _require_manager(db, actor)
        db.execute("UPDATE accounts SET role = ?, families = ? WHERE username = ?", (role, rights, username))
        if password:
            _set_password(db, username, password)


def _set_password(db, username: str, password: str) -> None:
    db.execute("UPDATE accounts SET password_hash = ? WHERE username = ?", (_hash(password), username))
    db.execute("DELETE FROM login_failures WHERE username = ?", (username,))


def change_password(username: str, current: str, new: str) -> None:
    authenticate(username, current)
    with closing(connect()) as db, db:
        _set_password(db, username, new)


def authenticate(username: str, password: str) -> dict:
    """Renvoie le compte, ou lève une erreur. Cinq échecs bloquent l'identifiant cinq minutes."""
    username = normalize(username)[:30]
    now = time.time()
    with closing(connect()) as db:
        with db:
            # L'essai est compté avant la vérification : des essais simultanés comptent tous.
            db.execute("DELETE FROM login_failures WHERE at < ?", (now - LOCK_SECONDS,))
            tried = db.execute("SELECT COUNT(*) FROM login_failures WHERE username = ?", (username,)).fetchone()[0]
            if tried < MAX_FAILURES:
                db.execute("INSERT INTO login_failures VALUES (?, ?)", (username, now))
        if tried >= MAX_FAILURES:
            raise AccountError("Trop d'essais. Réessayez dans cinq minutes.")
        account = db.execute("SELECT * FROM accounts WHERE username = ?", (username,)).fetchone()
        if not _matches(password, account["password_hash"] if account else _UNKNOWN) or account is None:
            raise AccountError("Identifiant ou mot de passe incorrect.")
        with db:
            db.execute("DELETE FROM login_failures WHERE username = ?", (username,))
        return dict(account)


# Telegram : un code à usage unique relie un compte Telegram au compte connecté.


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


def telegram_code(username: str) -> str:
    """Nouveau code, valable dix minutes. Il remplace le précédent."""
    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(10))
    with closing(connect()) as db, db:
        db.execute(
            "INSERT OR REPLACE INTO telegram_codes VALUES (?, ?, ?)",
            (_code_hash(code), username, time.time() + CODE_SECONDS),
        )
    return code


def link_telegram(telegram_id: int, code: str) -> str:
    """Consomme le code et renvoie le nom du compte relié."""
    with closing(connect()) as db, db:
        row = db.execute(
            "DELETE FROM telegram_codes WHERE code_hash = ? RETURNING username, expires", (_code_hash(code),)
        ).fetchone()
        if row is not None and row["expires"] >= time.time():
            # REPLACE retire aussi l'ancien lien de ce compte ou de ce Telegram.
            db.execute("INSERT OR REPLACE INTO telegram_links VALUES (?, ?)", (telegram_id, row["username"]))
            return row["username"]
    raise AccountError("Code inconnu ou expiré. Créez-en un nouveau dans la page Comptes.")


def telegram_user(telegram_id: int) -> str | None:
    with closing(connect()) as db:
        row = db.execute("SELECT username FROM telegram_links WHERE telegram_id = ?", (telegram_id,)).fetchone()
        return row["username"] if row else None


def has_telegram(username: str) -> bool:
    with closing(connect()) as db:
        return db.execute("SELECT 1 FROM telegram_links WHERE username = ?", (username,)).fetchone() is not None


def unlink_telegram(username: str) -> None:
    with closing(connect()) as db, db:
        db.execute("DELETE FROM telegram_links WHERE username = ?", (username,))
        db.execute("DELETE FROM telegram_codes WHERE username = ?", (username,))


# Conversations : chaque fonction filtre sur l'utilisateur connecté.


def save_exchange(username: str, doc_hash: str, filename: str, question: str, answer: dict) -> None:
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO exchanges (username, doc_hash, filename, question, answer) VALUES (?, ?, ?, ?, ?)",
            (username, doc_hash, filename, question, json.dumps(answer, ensure_ascii=False)),
        )


def exchanges(username: str, doc_hash: str | None = None) -> list[dict]:
    """Échanges de l'utilisateur, du plus ancien au plus récent."""
    with closing(connect()) as db:
        rows = db.execute(
            "SELECT * FROM exchanges WHERE username = ? AND (? IS NULL OR doc_hash = ?) ORDER BY id",
            (username, doc_hash, doc_hash),
        )
        return [{**dict(row), "answer": json.loads(row["answer"])} for row in rows]


def delete_exchanges(username: str) -> None:
    with closing(connect()) as db, db:
        db.execute("DELETE FROM exchanges WHERE username = ?", (username,))
