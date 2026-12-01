"""Stage 12: discover local MCP tools and use them from a Foundry-backed agent."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent_framework import Agent, InMemoryHistoryProvider, MCPStdioTool
from agent_framework.foundry import FoundryChatClient
from azure.ai.projects.aio import AIProjectClient
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv

from stage10b_framework import validate_response
from stage10_workflow import INSTRUCTIONS
from stage11_memory import PreferenceMemory, PreferenceStore


SERVER_PATH = Path(__file__).resolve().with_name("stage12_mcp_server.py")
QUESTION = (
    "Search Study Buddy's knowledge base for its embedding model and dimensions. "
    "Then use multiplication to count vector components for 1000 document chunks. "
    "Cite the retrieved source title. Count components, not bytes."
)


def create_mcp_tool() -> MCPStdioTool:
    return MCPStdioTool(
        name="study-buddy",
        command=sys.executable,
        args=[str(SERVER_PATH)],
        cwd=str(SERVER_PATH.parent),
        allowed_tools=["search_knowledge", "multiply_numbers"],
        load_prompts=False,
        request_timeout=120,
    )


def build_agent(
    client: FoundryChatClient, tools: MCPStdioTool, store: PreferenceStore
) -> Agent:
    client.function_invocation_configuration.update(
        {
            "max_iterations": 5,
            "max_function_calls": 4,
            "max_duration_seconds": 90.0,
            "allow_concurrent_invocation": False,
        }
    )
    return Agent(
        client=client,
        name="StudyBuddyMCP",
        instructions=INSTRUCTIONS,
        tools=tools,
        context_providers=[
            InMemoryHistoryProvider("chat-history", load_messages=True),
            PreferenceMemory(store),
        ],
        default_options={
            "max_tokens": 800,
            "store": False,
            "allow_multiple_tool_calls": False,
            "tool_choice": "required",
        },
    )


async def run(check_only: bool = False) -> None:
    load_dotenv()
    async with create_mcp_tool() as tools:
        names = [function.name for function in tools.functions]
        if len(names) != 2:
            raise RuntimeError(f"Expected two allowed MCP tools, discovered: {names!r}")
        print(f"Discovered MCP tools: {names}")
        if check_only:
            result = await tools.call_tool("multiply_numbers", left=6, right=7)
            text = result if isinstance(result, str) else "".join(item.text or "" for item in result)
            if json.loads(text) != {"result": 42}:
                raise RuntimeError(f"Unexpected MCP calculation result: {text!r}")
            print("MCP check passed: 6 * 7 = 42. No Azure calls were made.")
            return

        async with DefaultAzureCredential() as credential:
            async with AIProjectClient(
                endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
            ) as project:
                client = FoundryChatClient(
                    project_client=project, model=os.environ["CHAT_DEPLOYMENT"]
                )
                async with client.client:
                    async with build_agent(client, tools, PreferenceStore()) as agent:
                        print(f"\nQ: {QUESTION}")
                        response = await agent.run(QUESTION, session=agent.create_session())
                        print(f"\nAnswer:\n{validate_response(response)}")
    print("\nMCP connection closed; its local server process has been stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Discover tools and test multiplication without calling Azure",
    )
    asyncio.run(run(check_only=parser.parse_args().check))
