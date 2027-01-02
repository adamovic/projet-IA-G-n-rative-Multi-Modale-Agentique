"""Agent LangChain : Qwen choisit un outil de recherche, puis rédige la réponse."""

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from config import settings
from rag.pipeline import ANSWER_RULES, NOT_COVERED, QUESTION_REMINDER, Answer, format_sources
from retrieval.search import Source, is_covered, search, search_images

SYSTEM_PROMPT = (
    "Tu es MaintiDoc, l'assistant documentaire des techniciens de maintenance. " + ANSWER_RULES
)
ROUTER_PROMPT = """Choose the search tool for the user's last question about a document.
rechercher_images: the user asks to see or explain a figure, diagram, schema or photo.
rechercher_tableaux: the user asks for a score, a cost, a measurement or a comparison of results.
rechercher_texte: everything else (definitions, explanations, procedures, components).
In requete, rewrite the question so that it is understood without the conversation. Never answer it.

Examples:
"Quel est le couple de serrage maximal ?" -> rechercher_tableaux
"Quel modèle obtient le meilleur score ?" -> rechercher_tableaux
"Montre le schéma du circuit" -> rechercher_images
"Comment remplacer le filtre ?" -> rechercher_texte
"Combien de vannes contient le circuit ?" -> rechercher_texte"""
HISTORY_MESSAGES = 4
HISTORY_CHARACTERS = 600


class ToolChoice(BaseModel):
    outil: Literal["rechercher_texte", "rechercher_tableaux", "rechercher_images"]
    requete: str


@wrap_model_call
def route_then_answer(request, handler):
    """Impose un choix d'outil structuré, puis une réponse sans nouvel appel d'outil.

    Qwen 2.5 1.5B n'appelle presque jamais un outil de lui-même ; une sortie contrainte par
    schéma JSON rend ce choix fiable.
    """
    if isinstance(request.messages[-1], ToolMessage):
        question = next(m.text for m in reversed(request.messages) if isinstance(m, HumanMessage))
        reminder = HumanMessage(QUESTION_REMINDER.format(question=question))
        return handler(request.override(tools=[], messages=[*request.messages, reminder]))
    try:
        choice = request.model.with_structured_output(ToolChoice).invoke(
            [SystemMessage(ROUTER_PROMPT), *request.messages]
        )
    except (OutputParserException, ValidationError):  # choix illisible, par exemple coupé par la limite
        choice = ToolChoice(outil="rechercher_texte", requete=request.messages[-1].text)
    call = {"name": choice.outil, "args": {"requete": choice.requete}, "id": "recherche"}
    return AIMessage(content="", tool_calls=[call])


def _tools(doc_hash: str) -> list:
    def result(sources: list[Source]) -> tuple[str, list[Source]]:
        return format_sources(sources) or "Aucun résultat.", sources

    @tool(response_format="content_and_artifact")
    def rechercher_texte(requete: str):
        """Cherche des explications, définitions ou procédures dans tout le document."""
        return result(search(requete, doc_hash))

    @tool(response_format="content_and_artifact")
    def rechercher_tableaux(requete: str):
        """Cherche des valeurs chiffrées dans les tableaux et le texte qui les commente."""
        return result(search(requete, doc_hash, "table", 1) + search(requete, doc_hash, "text", 2))

    @tool(response_format="content_and_artifact")
    def rechercher_images(requete: str):
        """Cherche une figure, un schéma ou une photo, avec le texte qui l'explique."""
        return result(search_images(requete, doc_hash, 1) + search(requete, doc_hash, "text", 2))

    return [rechercher_texte, rechercher_tableaux, rechercher_images]


def ask_agent(question: str, doc_hash: str, history: list[tuple[str, str]] = ()) -> Answer:
    """Répond avec l'agent ; history contient les couples (rôle, texte) précédents."""
    covered = is_covered(question, doc_hash)
    if not covered and not history:
        return Answer(NOT_COVERED)
    agent = create_agent(
        ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
            num_ctx=4096,
            num_predict=settings.OLLAMA_MAX_TOKENS,
            client_kwargs={"timeout": settings.OLLAMA_TIMEOUT},
        ),
        tools=_tools(doc_hash),
        system_prompt=SYSTEM_PROMPT,
        middleware=[route_then_answer],
    )
    messages = [(role, text[:HISTORY_CHARACTERS]) for role, text in history[-HISTORY_MESSAGES:]]
    state = agent.invoke({"messages": [*messages, ("user", question)]})

    call = next(m.tool_calls[0] for m in state["messages"] if getattr(m, "tool_calls", None))
    query = call["args"]["requete"]
    steps = [f"{call['name']}({query!r})"]
    # La requête reformulée porte le contexte d'une question de suite (« et le deuxième ? »).
    if not covered and not is_covered(query, doc_hash):
        return Answer(NOT_COVERED, steps=steps)
    sources = next(m.artifact for m in state["messages"] if isinstance(m, ToolMessage))
    text = state["messages"][-1].text.strip()
    if not text:
        raise RuntimeError("Ollama a renvoyé une réponse vide.")
    return Answer(text, sources, steps)
