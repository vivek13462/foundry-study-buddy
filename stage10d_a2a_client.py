"""Stage 10d: discover the remote Researcher, request research, then run Tutor."""

import asyncio
import os

import httpx
from a2a.client import A2ACardResolver
from a2a.types import Task, TaskState
from agent_framework.a2a import A2AAgent
from agent_framework.foundry import FoundryChatClient
from azure.ai.projects.aio import AIProjectClient
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv

from stage10b_framework import validate_response
from stage10c_multi_agent import ResearchNotes, build_tutor
from stage10d_a2a_server import A2A_URL


TOPIC = "vector embeddings"


async def request_research(http_client: httpx.AsyncClient, topic: str) -> ResearchNotes:
    resolver = A2ACardResolver(httpx_client=http_client, base_url=A2A_URL)
    card = await resolver.get_agent_card()
    # A discovered card must not redirect this demo to an arbitrary endpoint.
    if not card.supported_interfaces or any(
        interface.url != A2A_URL for interface in card.supported_interfaces
    ):
        raise ValueError("Agent Card advertises an unexpected endpoint")
    print(f"Discovered: {card.name}, version {card.version}")
    print(f"Capabilities: {[skill.name for skill in card.skills]}")

    async with A2AAgent(agent_card=card, http_client=http_client, timeout=120.0) as remote:
        response = await remote.run(
            f"Research the topic {topic!r}. Return only sourced ResearchNotes JSON, "
            "not a quiz. The local Tutor will create the quiz."
        )
    text = validate_response(response)
    raw = response.raw_representation
    if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], Task):
        raise RuntimeError(f"Expected one remote A2A task, received: {raw!r}")
    task = raw[0]
    if task.status.state != TaskState.TASK_STATE_COMPLETED:
        raise RuntimeError(f"Remote research task did not complete successfully: {task!r}")
    notes = ResearchNotes.model_validate_json(text)
    if not notes.facts and not (notes.missing_information or "").strip():
        raise RuntimeError("Remote agent returned neither facts nor a missing-evidence explanation")
    print(f"A2A task: {task.id}, state: COMPLETED")
    print(f"\nRemote research:\n{notes.model_dump_json(indent=2)}")
    return notes


async def main() -> None:
    load_dotenv()
    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as http_client:
        notes = await request_research(http_client, TOPIC)

    async with DefaultAzureCredential() as credential:
        async with AIProjectClient(
            endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
        ) as project:
            client = FoundryChatClient(
                project_client=project, model=os.environ["CHAT_DEPLOYMENT"]
            )
            async with client.client:
                async with build_tutor(client) as tutor:
                    response = await tutor.run(notes.model_dump_json())
                    validate_response(response)
    print("\nResearch arrived over A2A; the Tutor ran in this process.")


if __name__ == "__main__":
    asyncio.run(main())
