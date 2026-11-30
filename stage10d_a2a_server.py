"""Stage 10d: expose the validated Researcher over a loopback-only A2A endpoint."""

import asyncio
import os
from contextlib import asynccontextmanager

import uvicorn
from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from agent_framework import Agent
from agent_framework.a2a import A2AExecutor
from agent_framework.foundry import FoundryChatClient
from azure.ai.projects.aio import AIProjectClient
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv
from starlette.applications import Starlette

from stage10c_multi_agent import build_researcher


A2A_URL = "http://127.0.0.1:8765/"


class SerialResearchExecutor(A2AExecutor):
    def __init__(self, agent: Agent) -> None:
        super().__init__(agent, stream=False)
        self.lock = asyncio.Lock()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # Stage 10c's evidence ledger belongs to one run at a time.
        async with self.lock:
            await super().execute(context, event_queue)


def create_app(researcher: Agent, url: str = A2A_URL) -> Starlette:
    card = AgentCard(
        name="Study Buddy Researcher",
        description="Retrieves source-checked research notes from Study Buddy's knowledge base.",
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        skills=[
            AgentSkill(
                id="research-notes",
                name="Research notes",
                description="Returns a ResearchNotes JSON record; facts are checked against retrieved text.",
                tags=["research", "azure-ai"],
                examples=["Research vector embeddings for a beginner quiz."],
            )
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=SerialResearchExecutor(researcher),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, "/"),
        ]
    )


@asynccontextmanager
async def lifespan(app: Starlette):
    load_dotenv()
    from stage07_rag import retrieve

    async with DefaultAzureCredential() as credential:
        async with AIProjectClient(
            endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
        ) as project:
            client = FoundryChatClient(
                project_client=project, model=os.environ["CHAT_DEPLOYMENT"]
            )
            async with client.client:
                async with build_researcher(client, retrieve) as researcher:
                    app.mount("/", create_app(researcher))
                    print(f"Researcher A2A endpoint: {A2A_URL}")
                    print(f"Agent Card: {A2A_URL}.well-known/agent-card.json")
                    print("Local learning demo: no HTTP authentication; do not expose to a network.")
                    yield


if __name__ == "__main__":
    uvicorn.run(Starlette(lifespan=lifespan), host="127.0.0.1", port=8765)
