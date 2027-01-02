"""Workflow LangGraph : documentation, historique, tickets et création avec approbation humaine.

    analyser ─┬─ documentation ─────────────────────── fin
              ├─ historique (MCP) ──────────────────── fin
              ├─ tickets (MCP) ─────────────────────── fin
              ├─ préciser (équipement manquant) ────── fin
              └─ brouillon ── approbation (pause) ─┬─ création (MCP) ── fin
                                                   └─ annulation ────── fin
"""

import re
import unicodedata
import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from maintenance import store
from maintenance.approval import issue_token
from mcp_server.client import ToolRefused, call_tool


class State(TypedDict, total=False):
    user: str
    message: str
    doc_hash: str
    intent: str
    equipment_id: str | None
    draft: dict
    approved: bool
    answer: str
    sources: list
    ticket_id: int


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(character for character in text if unicodedata.category(character) != "Mn")


def detect_intent(message: str) -> str:
    """Règles explicites : seul le message de l'utilisateur, jamais un document, choisit l'action."""
    text = _plain(message)
    if re.search(r"\b(cree|creer|ouvre|ouvrir|prepare|preparer|signale|signaler)\b.*\btickets?\b", text):
        return "brouillon"
    if re.search(r"\btickets?\b", text):
        return "tickets"
    if re.search(r"\b(historique|interventions?)\b", text):
        return "historique"
    return "documentation"


def analyze(state: State) -> dict:
    return {
        "intent": detect_intent(state["message"]),
        "equipment_id": store.find_equipment_id(state["message"]),
    }


def route(state: State) -> str:
    if state["intent"] != "documentation" and not state["equipment_id"]:
        return "preciser"
    return state["intent"]


def clarify(state: State) -> dict:
    return {"answer": "Quel équipement ? Indiquez son identifiant, par exemple PMP-101."}


def documentation(state: State) -> dict:
    # Import tardif : les modèles ne sont chargés que pour une question documentaire.
    from agents.document_agent import ask_agent

    answer = ask_agent(state["message"], state["doc_hash"])
    return {"answer": answer.text, "sources": [(s.page, s.text[:300]) for s in answer.sources]}


def history(state: State) -> dict:
    try:
        rows = call_tool(state["user"], "get_equipment_history", equipment_id=state["equipment_id"])
    except ToolRefused as error:
        return {"answer": str(error)}
    lines = [f"- {row['date']} : {row['event']}" for row in rows] or ["Aucune intervention."]
    return {"answer": f"Historique de {state['equipment_id']}\n" + "\n".join(lines)}


def tickets(state: State) -> dict:
    try:
        rows = call_tool(state["user"], "get_open_tickets", equipment_id=state["equipment_id"])
    except ToolRefused as error:
        return {"answer": str(error)}
    lines = [f"- n° {row['id']} : {row['title']} (créé par {row['created_by']})" for row in rows] or ["Aucun ticket ouvert."]
    return {"answer": f"Tickets ouverts de {state['equipment_id']}\n" + "\n".join(lines)}


def prepare_draft(state: State) -> dict:
    """Reprend les mots du technicien après « : » et la dernière intervention connue."""
    try:
        store.check_can_create(state["user"], state["equipment_id"])
        rows = call_tool(state["user"], "get_equipment_history", equipment_id=state["equipment_id"])
    except (ToolRefused, store.AccessDenied) as error:
        return {"answer": str(error), "draft": {}}
    past = [row for row in rows if not row["user"]]  # les tickets ne sont pas des interventions
    problem = state["message"].split(":", 1)[-1].strip()[:1000]
    description = f"Signalé par {state['user']} : {problem}"
    if past:
        description += f"\nDernière intervention : {past[0]['date']}, {past[0]['event']}"
    title = problem.splitlines()[0][:80] if problem else "Intervention demandée"
    return {
        "draft": {
            "draft_id": uuid.uuid4().hex,
            "equipment_id": state["equipment_id"],
            "title": title,
            "description": description,
        }
    }


def approval(state: State) -> Command:
    """Met le graphe en pause. Rien n'est créé tant qu'un humain n'a pas répondu."""
    decision = interrupt(state["draft"])
    # Seul le booléen True vaut accord.
    return Command(update={"approved": decision is True}, goto="creation" if decision is True else "annulation")


def create(state: State) -> dict:
    draft = dict(state["draft"])
    token = issue_token(user=state["user"], **draft)
    del draft["draft_id"]
    try:
        result = call_tool(state["user"], "create_ticket", **draft, approval_token=token)
    except ToolRefused as error:
        return {"answer": str(error)}
    return {"answer": f"Ticket n° {result['ticket_id']} créé.", "ticket_id": result["ticket_id"]}


def cancel(state: State) -> dict:
    return {"answer": "Brouillon annulé. Aucun ticket n'a été créé."}


def build_graph():
    graph = StateGraph(State)
    nodes = {
        "analyser": analyze, "preciser": clarify, "documentation": documentation, "historique": history,
        "tickets": tickets, "brouillon": prepare_draft, "creation": create, "annulation": cancel,
    }
    for name, function in nodes.items():
        graph.add_node(name, function)
    graph.add_node("approbation", approval, destinations=("creation", "annulation"))
    graph.add_edge(START, "analyser")
    graph.add_conditional_edges(
        "analyser", route, ["preciser", "documentation", "historique", "tickets", "brouillon"]
    )
    graph.add_conditional_edges(
        "brouillon", lambda state: "approbation" if state["draft"] else END, ["approbation", END]
    )
    for name in ("preciser", "documentation", "historique", "tickets", "creation", "annulation"):
        graph.add_edge(name, END)
    return graph.compile(checkpointer=InMemorySaver())


workflow = build_graph()


def run(user: str, message: str, doc_hash: str = "") -> dict:
    """Lance le workflow. Si `draft` est présent dans le résultat, une approbation est attendue."""
    thread_id = uuid.uuid4().hex
    state = workflow.invoke(
        {"user": user, "message": message, "doc_hash": doc_hash}, {"configurable": {"thread_id": thread_id}}
    )
    pending = state.get("__interrupt__")
    return {
        "thread_id": thread_id if pending else None,
        "draft": state["draft"] if pending else None,
        "answer": state.get("answer", "Brouillon prêt : relisez-le, puis approuvez ou annulez."),
        "sources": state.get("sources", []),
    }


def decide(user: str, thread_id: str, approved: bool) -> dict:
    """Reprend le workflow. Seul l'auteur du brouillon peut décider, une seule fois."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = workflow.get_state(config)
    if snapshot.values.get("user") != user:
        raise PermissionError("Brouillon introuvable pour cet utilisateur.")
    if snapshot.next:
        state = workflow.invoke(Command(resume=approved is True), config)
    else:
        state = snapshot.values  # déjà traité : on renvoie le même résultat
    return {"answer": state["answer"], "ticket_id": state.get("ticket_id")}
