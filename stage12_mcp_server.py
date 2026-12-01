"""Stage 12: expose read-only Study Buddy functions over MCP stdio."""

import json
import sys
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from stage10_workflow import execute_tool


mcp = FastMCP("Study Buddy Tools")


def retrieve_chunks(query: str) -> list[dict[str, str]]:
    from stage07_rag import retrieve

    return retrieve(query)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
def search_knowledge(query: Annotated[str, Field(strict=True)]) -> dict[str, object]:
    """Search Study Buddy's knowledge base. Returns numbered sources with titles and text."""
    print(f"MCP search_knowledge({query!r})", file=sys.stderr, flush=True)
    return execute_tool("search_knowledge", json.dumps({"query": query}), retrieve_chunks)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
def multiply_numbers(
    left: Annotated[int, Field(strict=True)],
    right: Annotated[int, Field(strict=True)],
) -> dict[str, object]:
    """Multiply two integers, each with absolute value at most one billion."""
    print(f"MCP multiply_numbers({left}, {right})", file=sys.stderr, flush=True)
    return execute_tool(
        "multiply_numbers",
        json.dumps({"left": left, "right": right}),
        retrieve_chunks,
    )


if __name__ == "__main__":
    # stdout is reserved for MCP protocol messages, not diagnostic prints.
    mcp.run(transport="stdio")
