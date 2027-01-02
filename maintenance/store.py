"""Service de maintenance simulé : équipements, historique, tickets et droits (SQLite).

Toutes les données sont fictives. Les contrôles d'autorisation sont faits ici, côté serveur :
ni l'interface, ni le LLM, ni le bot ne peuvent les contourner.
"""

import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from maintenance.approval import verify_token

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "maintenance.db"

# Le responsable gère les comptes et accède à tous les équipements (voir maintenance/accounts.py).
ROLES = ("responsable", "technicien", "lecteur")
FAMILIES = ("pompe", "convoyeur")
EQUIPMENT = [
    ("PMP-101", "pompe", "Pompe hydraulique, atelier A"),
    ("PMP-102", "pompe", "Pompe de secours, atelier A"),
    ("CNV-201", "convoyeur", "Convoyeur à bande, ligne 2"),
]
HISTORY = [
    ("PMP-101", "2026-10-12", "Remplacement du joint d'étanchéité"),
    ("PMP-101", "2026-11-20", "Vibrations signalées, fixation resserrée"),
    ("PMP-101", "2026-12-18", "Contrôle de pression, rien à signaler"),
    ("PMP-102", "2026-09-03", "Vidange et remplacement du filtre"),
    ("CNV-201", "2026-12-02", "Réglage de la tension de la bande"),
]
OPEN_TICKETS = [("CNV-201", "Bruit au démarrage", "Bruit métallique pendant les premières secondes.", "sara")]


class AccessDenied(Exception):
    """L'utilisateur n'a pas le droit de faire cette action."""


def connect() -> sqlite3.Connection:
    path = Path(os.environ.get("MAINTENANCE_DB", DEFAULT_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS equipment (id TEXT PRIMARY KEY, family TEXT, name TEXT);
        CREATE TABLE IF NOT EXISTS history (equipment_id TEXT, date TEXT, event TEXT,
            UNIQUE (equipment_id, date, event));
        CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT,
            title TEXT, description TEXT, created_by TEXT, status TEXT DEFAULT 'ouvert',
            draft_id TEXT UNIQUE, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS accounts (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,
            role TEXT NOT NULL, families TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS telegram_links (telegram_id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE);
        CREATE TABLE IF NOT EXISTS telegram_codes (code_hash TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
            expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS login_failures (username TEXT, at REAL);
        CREATE TABLE IF NOT EXISTS exchanges (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
            doc_hash TEXT, filename TEXT, question TEXT, answer TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """
    )
    if db.execute("SELECT 1 FROM equipment LIMIT 1").fetchone():
        return db
    with db:
        db.executemany("INSERT OR IGNORE INTO equipment VALUES (?, ?, ?)", EQUIPMENT)
        db.executemany("INSERT OR IGNORE INTO history VALUES (?, ?, ?)", HISTORY)
        for position, ticket in enumerate(OPEN_TICKETS):
            db.execute(
                "INSERT OR IGNORE INTO tickets (equipment_id, title, description, created_by, draft_id)"
                " VALUES (?, ?, ?, ?, ?)",
                (*ticket, f"exemple-{position}"),
            )
    return db


def _authorize(db: sqlite3.Connection, user: str, equipment_id: str, write: bool = False) -> sqlite3.Row:
    account = db.execute("SELECT role, families FROM accounts WHERE username = ?", (user,)).fetchone()
    role, families = (account["role"], account["families"].split(",")) if account else ("", [])
    if role == "responsable":
        families = FAMILIES
    equipment = db.execute("SELECT * FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
    # Même message dans les deux cas : on ne révèle pas l'existence d'un équipement interdit.
    if equipment is None or equipment["family"] not in families:
        raise AccessDenied(f"Équipement {equipment_id} inconnu ou non autorisé pour cet utilisateur.")
    if write and role not in ("technicien", "responsable"):
        raise AccessDenied("Seul un technicien ou un responsable peut créer un ticket.")
    return equipment


def equipment_history(user: str, equipment_id: str) -> list[dict]:
    """Interventions et tickets. `user` est l'auteur du ticket, vide pour une intervention d'exemple."""
    with closing(connect()) as db:
        _authorize(db, user, equipment_id)
        rows = db.execute(
            "SELECT date, event, '' AS user, 0 AS position FROM history WHERE equipment_id = ?1"
            " UNION ALL SELECT date(created_at), 'Ticket n° ' || id || ' créé par ' || created_by || ' : ' || title,"
            " created_by, id FROM tickets WHERE equipment_id = ?1 ORDER BY date DESC, position DESC",
            (equipment_id,),
        )
        return [{"date": row["date"], "event": row["event"], "user": row["user"]} for row in rows]


def open_tickets(user: str, equipment_id: str) -> list[dict]:
    with closing(connect()) as db:
        _authorize(db, user, equipment_id)
        rows = db.execute(
            "SELECT id, title, description, created_by, created_at FROM tickets"
            " WHERE equipment_id = ? AND status = 'ouvert' ORDER BY id DESC",
            (equipment_id,),
        )
        return [dict(row) for row in rows]


def check_can_create(user: str, equipment_id: str) -> None:
    with closing(connect()) as db:
        _authorize(db, user, equipment_id, write=True)


def create_ticket(user: str, equipment_id: str, title: str, description: str, token: str) -> dict:
    """Crée le ticket approuvé. Rejouer la même approbation renvoie le même ticket."""
    with closing(connect()) as db:
        _authorize(db, user, equipment_id, write=True)
        draft_id = verify_token(token, user, equipment_id, title, description)
        with db:
            created = db.execute(
                "INSERT OR IGNORE INTO tickets (equipment_id, title, description, created_by, draft_id)"
                " VALUES (?, ?, ?, ?, ?)",
                (equipment_id, title, description, user, draft_id),
            ).rowcount
        row = db.execute("SELECT id FROM tickets WHERE draft_id = ?", (draft_id,)).fetchone()
        return {"ticket_id": row["id"], "already_existed": not created}


def find_equipment_id(text: str) -> str | None:
    match = re.search(r"\b([A-Za-z]{3})[- ]?(\d{3})\b", text)
    return f"{match[1].upper()}-{match[2]}" if match else None
