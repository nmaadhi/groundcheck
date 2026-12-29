"""MCP server tests. A real MCP client, connected in-process. No Groq calls."""

import asyncio

import pytest
from mcp import Client

import mcp_server
from src.schemas import Answer, RefusalReason

pytestmark = pytest.mark.usefixtures("index_copy")

HOSTEL = "hostel_mess_rules.pdf"


def call(tool, **arguments):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(tool, arguments)
    return asyncio.run(run())


def test_all_four_tools_are_offered():
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.list_tools()
    names = {tool.name for tool in asyncio.run(run()).tools}
    assert names == {"list_documents", "search_documents",
                     "preview_document", "ask_groundcheck"}


def test_search_respects_k_and_source():
    result = call("search_documents", query="mess rules", k=2, source=HOSTEL)
    hits = result.structured_content["result"]
    assert [h["source"] for h in hits] == [HOSTEL, HOSTEL]


def test_preview_respects_chars():
    result = call("preview_document", source=HOSTEL, chars=50)
    assert len(result.structured_content["result"]) == 50


@pytest.mark.parametrize("tool, arguments", [
    ("preview_document", {"source": "missing.pdf"}),
    ("search_documents", {"query": "rules", "source": "missing.pdf"}),
])
def test_unknown_document_error_lists_the_real_ones(tool, arguments):
    result = call(tool, **arguments)
    assert result.is_error
    assert HOSTEL in result.content[0].text


def test_search_rejects_a_k_out_of_range():
    assert call("search_documents", query="rules", k=1000).is_error


def test_ask_passes_a_refusal_through(monkeypatch):
    from src import graph

    refusal = Answer(answered=False, summary="Not covered.",
                     refusal_reason=RefusalReason.OUT_OF_SCOPE)
    monkeypatch.setattr(graph, "ask", lambda question: {"answer": refusal})

    result = call("ask_groundcheck", question="What is the weather?")
    assert result.structured_content["refusal_reason"] == "out_of_scope"
