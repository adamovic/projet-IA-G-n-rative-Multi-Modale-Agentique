"""Serveur MCP du service de maintenance simulé (transport stdio).

L'identité vient de la variable MAINTIDOC_USER, fixée par l'application qui lance le serveur.
Elle n'est pas un paramètre des outils : un LLM ou un document ne peut donc pas la changer.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from maintenance import store
from maintenance.approval import InvalidApproval

server = MCPServer("maintidoc-maintenance")


def _call(function, *args):
    try:
        return function(os.environ.get("MAINTIDOC_USER", ""), *args)
    except (store.AccessDenied, InvalidApproval) as error:
        raise ToolError(str(error)) from None


@server.tool()
def get_equipment_history(equipment_id: str) -> list[dict]:
    """Historique des interventions sur un équipement, de la plus récente à la plus ancienne."""
    return _call(store.equipment_history, equipment_id)


@server.tool()
def get_open_tickets(equipment_id: str) -> list[dict]:
    """Tickets ouverts pour un équipement."""
    return _call(store.open_tickets, equipment_id)


@server.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict[str, int | bool]:
    """Crée un ticket. Exige le jeton émis après l'approbation humaine de ce contenu exact."""
    return _call(store.create_ticket, equipment_id, title, description, approval_token)


if __name__ == "__main__":
    server.run(transport="stdio")
