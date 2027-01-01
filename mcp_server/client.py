"""Client MCP : lance le serveur au nom d'un utilisateur et appelle un outil."""

import asyncio
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).with_name("server.py")
# Seules ces variables sont transmises au serveur, en plus de celles du système.
FORWARDED = ("APPROVAL_SECRET", "MAINTENANCE_DB")


class ToolRefused(Exception):
    """Le serveur MCP a refusé l'appel."""


def _parameters(user: str) -> StdioServerParameters:
    env = {name: os.environ[name] for name in FORWARDED if name in os.environ}
    return StdioServerParameters(
        command=sys.executable, args=[str(SERVER)], env={**env, "MAINTIDOC_USER": user, "PYTHONUTF8": "1"}
    )


async def _call(user: str, tool: str, arguments: dict):
    async with Client(_parameters(user), read_timeout_seconds=30) as client:
        result = await client.call_tool(tool, arguments)
    if result.is_error:
        text = result.content[0].text if result.content else "Appel refusé."
        raise ToolRefused(text.removeprefix(f"Error executing tool {tool}: "))
    data = result.structured_content
    return data["result"] if set(data) == {"result"} else data


def call_tool(user: str, tool: str, **arguments):
    return asyncio.run(_call(user, tool, arguments))


async def _names(user: str) -> list[str]:
    async with Client(_parameters(user), read_timeout_seconds=30) as client:
        return [tool.name for tool in (await client.list_tools()).tools]


def list_tools(user: str = "") -> list[str]:
    return asyncio.run(_names(user))
