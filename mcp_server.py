"""MCP server: lets an AI app such as Claude Desktop use GroundCheck as tools.

The app starts this file as a child process and talks to it over stdin and
stdout. There is no port and no URL.

    python mcp_server.py
"""

import os
import sys
from pathlib import Path
from typing import Annotated, Any

# The client chooses the working directory, but src/ uses relative paths such
# as "chroma_db". Move to the project folder before importing anything from it.
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from src import store

server = MCPServer(
    "groundcheck",
    instructions=(
        "Answers questions from a small set of indexed PDFs. Use "
        "ask_groundcheck for a checked answer with citations, and "
        "search_documents to read the raw passages."
    ),
)


def _check_source(source: str) -> None:
    """Reject an unknown document, and tell the model which ones exist."""
    names = [s["source"] for s in store.list_sources()]
    if source not in names:
        raise ToolError(f"No document named {source!r}. Available: {names}")


@server.tool()
def list_documents() -> list[dict[str, Any]]:
    """List the indexed PDFs and how many chunks each one has."""
    return store.list_sources()


@server.tool()
def search_documents(
    query: Annotated[str, Field(min_length=1, max_length=2000)],
    k: Annotated[int, Field(ge=1, le=10)] = 5,
    source: str | None = None,
) -> list[dict[str, Any]]:
    """Find the k passages closest in meaning to the query, with citations.

    Returns raw text, not an answer. Set source to search only one document.
    """
    if source is not None:
        _check_source(source)
    return store.search(query, k=k, source=source)


@server.tool()
def preview_document(
    source: str,
    chars: Annotated[int, Field(ge=1, le=800)] = 220,
) -> str:
    """Show the opening text of one document, to see what it is about."""
    _check_source(source)
    return store.sample_text(source, chars=chars)


@server.tool()
def ask_groundcheck(question: str) -> dict[str, Any]:
    """Answer a question from the documents, with every claim verified.

    Runs the full pipeline. Declines when the documents do not support an
    answer. Rely on the claims and their quotes: the summary is not verified.
    Uses the Groq API, so each call costs a little.
    """
    # Imported here because src/llm.py needs a Groq key. The other three
    # tools work without one.
    from src.graph import ask

    state = ask(question)
    answer = state["answer"]
    return {
        **answer.model_dump(mode="json"),
        "attempts": state.get("attempt", 1),
        "cost_usd": state.get("total_cost_usd", 0.0),
    }


if __name__ == "__main__":
    # stdout carries the protocol, so a stray print() from src/ would corrupt
    # it. mcp redirects prints to stderr while it runs, but text still sitting
    # in Python's buffer would escape at shutdown. Flush on every line.
    sys.stdout.reconfigure(line_buffering=True)
    server.run()
