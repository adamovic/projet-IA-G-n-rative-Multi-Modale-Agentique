"""Bot Telegram de MaintiDoc. Il appelle seulement l'API, qui vérifie les droits.

Variables : TELEGRAM_BOT_TOKEN, MAINTIDOC_API_URL et TELEGRAM_USERS=<id Telegram>:<clé d'API>,...
"""

import logging
import os
import re
from pathlib import Path

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

HELP = (
    "MaintiDoc, assistant documentaire.\n"
    "/ask <question>\n/analyze puis envoyez une photo\n/history PMP-101\n/tickets PMP-101\n"
    "/create_ticket PMP-101 <problème>\n/approve : créer le ticket affiché\n/cancel : annuler"
)


def user_keys() -> dict[int, str]:
    entries = filter(None, os.environ.get("TELEGRAM_USERS", "").split(","))
    return {int(chat): key for chat, _, key in (entry.strip().partition(":") for entry in entries)}


async def call(update: Update, method: str, path: str, **options):
    """Réponse JSON de l'API, ou None après avoir affiché le refus."""
    key = user_keys().get(update.effective_user.id)
    if key is None:
        await update.effective_message.reply_text("Compte non autorisé.")
        return None
    url = os.environ.get("MAINTIDOC_API_URL", "http://127.0.0.1:8000")
    try:
        async with httpx.AsyncClient(base_url=url, timeout=300) as client:
            response = await client.request(method, path, headers={"X-API-Key": key}, **options)
    except httpx.HTTPError:
        await update.effective_message.reply_text("L'API MaintiDoc est injoignable.")
        return None
    if response.is_success:
        return response.json()
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError):
        detail = None
    await update.effective_message.reply_text(detail if isinstance(detail, str) else "Demande refusée.")
    return None


def _with_pages(result: dict) -> str:
    pages = ", ".join(map(str, result["pages"]))
    return result["answer"] + (f"\n\nPages consultées : {pages}" if pages else "")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(HELP)


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = " ".join(context.args)
    if not question:
        await update.effective_message.reply_text("Exemple : /ask Combien de couches contient l'encodeur ?")
    elif result := await call(update, "POST", "/ask", json={"message": question}):
        await update.effective_message.reply_text(_with_pages(result))


async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text("Envoyez la photo à analyser.")


async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in user_keys():
        await update.effective_message.reply_text("Compte non autorisé.")
        return
    file = await update.effective_message.photo[-1].get_file()
    content = bytes(await file.download_as_bytearray())
    if result := await call(update, "POST", "/analyze", files={"photo": ("photo.jpg", content)}):
        await update.effective_message.reply_text(_with_pages(result))


async def _list(update, context, name: str, empty: str, line):
    equipment_id = context.args[0].upper() if context.args else ""
    if not re.fullmatch(r"[A-Z]{3}-\d{3}", equipment_id):
        await update.effective_message.reply_text("Indiquez un équipement, par exemple PMP-101.")
        return
    rows = await call(update, "GET", f"/equipment/{equipment_id}/{name}")
    if rows is not None:
        await update.effective_message.reply_text("\n".join(map(line, rows)) or empty)


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _list(update, context, "history", "Aucune intervention.", lambda r: f"{r['date']} : {r['event']}")


async def tickets(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _list(
        update, context, "tickets", "Aucun ticket ouvert.",
        lambda r: f"n° {r['id']} : {r['title']} (créé par {r['created_by']})"
    )


async def create_ticket(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) < 2:
        await update.effective_message.reply_text("Exemple : /create_ticket PMP-101 Fuite au niveau du joint")
        return
    body = {"equipment_id": context.args[0].upper(), "problem": " ".join(context.args[1:])}
    if result := await call(update, "POST", "/tickets/draft", json=body):
        context.user_data["draft"] = result["thread_id"]
        draft = result["draft"]
        await update.effective_message.reply_text(
            f"BROUILLON, rien n'est encore créé\nÉquipement : {draft['equipment_id']}\n"
            f"Titre : {draft['title']}\n{draft['description']}\n\n/approve ou /cancel"
        )


async def _decide(update, context, action: str):
    thread_id = context.user_data.get("draft")
    if not thread_id:
        await update.effective_message.reply_text("Aucun brouillon en attente.")
    elif result := await call(update, "POST", f"/tickets/{action}", json={"thread_id": thread_id}):
        context.user_data.pop("draft", None)
        await update.effective_message.reply_text(result["answer"])


async def approve(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _decide(update, context, "approve")


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _decide(update, context, "cancel")


def build(token: str) -> Application:
    application = Application.builder().token(token).build()
    for command in (start, ask, analyze, history, tickets, create_ticket, approve, cancel):
        application.add_handler(CommandHandler(command.__name__, command))
    application.add_handler(MessageHandler(filters.PHOTO, photo))
    return application


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    # httpx écrit l'URL de chaque appel, donc le jeton du bot : on masque ces lignes.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    build(os.environ["TELEGRAM_BOT_TOKEN"]).run_polling()
