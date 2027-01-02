"""API FastAPI de MaintiDoc, utilisée par le bot. Chaque clé d'API correspond à un utilisateur."""

import io
import os
import secrets
import tempfile
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from agents.maintenance_graph import decide, run
from config import BASE_DIR, settings
from maintenance import accounts
from mcp_server.client import ToolRefused, call_tool

load_dotenv(BASE_DIR / ".env")
app = FastAPI(title="MaintiDoc")

CALLS_PER_MINUTE = 20
MAX_PHOTO_BYTES = 5 * 1024 * 1024
_calls: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


def current_user(x_api_key: Annotated[str, Header()] = "") -> str:
    """API_KEYS=cle1:adam,cle2:sara, avec des comptes MaintiDoc existants. Sans clé, tout est refusé."""
    user = None
    for entry in filter(None, os.environ.get("API_KEYS", "").split(",")):
        key, _, name = entry.strip().partition(":")
        if key and secrets.compare_digest(key.encode(), x_api_key.encode()):
            user = name
    if user is None or accounts.get(user) is None:
        raise HTTPException(401, "Clé d'API absente ou inconnue.")
    now = time.monotonic()
    with _lock:
        calls = _calls[user]
        while calls and now - calls[0] > 60:
            calls.popleft()
        if len(calls) >= CALLS_PER_MINUTE:
            raise HTTPException(429, "Trop de demandes. Réessayez dans une minute.")
        calls.append(now)
    return user


User = Annotated[str, Depends(current_user)]


@lru_cache(maxsize=1)
def document_hash() -> str:
    """Indexe le document de référence au premier appel."""
    from ingestion.indexer import index_pdf

    pdf: Path = settings.DOCUMENTS_DIR / "Attention is all you need.pdf"
    return index_pdf(pdf.read_bytes(), pdf.name)


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class TicketRequest(BaseModel):
    equipment_id: str = Field(pattern=r"^[A-Z]{3}-\d{3}$")
    problem: str = Field(min_length=3, max_length=1000)


class Decision(BaseModel):
    thread_id: str


def _tool(user: str, name: str, equipment_id: str):
    try:
        return call_tool(user, name, equipment_id=equipment_id)
    except ToolRefused as error:
        raise HTTPException(403, str(error)) from None


def _decide(user: str, thread_id: str, approved: bool) -> dict:
    try:
        return decide(user, thread_id, approved)
    except PermissionError as error:
        raise HTTPException(404, str(error)) from None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, user: User):
    from agents.document_agent import ask_agent

    answer = ask_agent(body.message, document_hash())
    return {"answer": answer.text, "pages": sorted({source.page for source in answer.sources})}


@app.post("/analyze")
def analyze(user: User, photo: Annotated[UploadFile, File()]):
    from vision.photo import analyze_photo

    content = photo.file.read(MAX_PHOTO_BYTES + 1)
    if len(content) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "La photo dépasse 5 Mo.")
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(415, "Ce fichier n'est pas une image lisible.") from None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "photo.png"
        image.save(path)
        result = analyze_photo(str(path), document_hash())
    return {"answer": result.text, "pages": sorted({source.page for source in result.sources})}


@app.get("/equipment/{equipment_id}/history")
def history(equipment_id: str, user: User):
    return _tool(user, "get_equipment_history", equipment_id)


@app.get("/equipment/{equipment_id}/tickets")
def tickets(equipment_id: str, user: User):
    return _tool(user, "get_open_tickets", equipment_id)


@app.post("/tickets/draft")
def draft(body: TicketRequest, user: User):
    result = run(user, f"Créer un ticket pour {body.equipment_id} : {body.problem}")
    if not result["draft"]:
        raise HTTPException(403, result["answer"])
    return result


@app.post("/tickets/approve")
def approve(body: Decision, user: User):
    return _decide(user, body.thread_id, True)


@app.post("/tickets/cancel")
def cancel(body: Decision, user: User):
    return _decide(user, body.thread_id, False)
