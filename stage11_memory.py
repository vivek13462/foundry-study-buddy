"""Stage 11: short-term conversation history and explicit durable preferences."""

import argparse
import asyncio
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from agent_framework import (
    Agent,
    AgentSession,
    ContextProvider,
    InMemoryHistoryProvider,
    SessionContext,
    SupportsAgentRun,
)
from agent_framework.foundry import FoundryChatClient
from azure.ai.projects.aio import AIProjectClient
from azure.identity.aio import DefaultAzureCredential
from dotenv import load_dotenv

from stage09_agent import AGENT_INSTRUCTIONS
from stage10b_framework import validate_response


MEMORY_PATH = Path(__file__).resolve().with_name("stage11_memory.sqlite3")
STYLE_GUIDANCE = {
    "analogy": "Use a simple everyday analogy when teaching a concept.",
    "concise": "Give a compact explanation in no more than three sentences.",
    "steps": "Teach using a short numbered list of steps.",
}


class PreferenceStore:
    """A single-demo-user store. Only explicit CLI commands write memory."""

    def __init__(self, path: Path = MEMORY_PATH) -> None:
        self.path = path
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS preferences "
                "(name TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )

    def save_style(self, style: str) -> None:
        if style not in STYLE_GUIDANCE:
            raise ValueError(f"Unknown learning style: {style!r}")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO preferences (name, value, updated_at) "
                "VALUES ('learning_style', ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(name) DO UPDATE SET "
                "value = excluded.value, updated_at = excluded.updated_at",
                (style,),
            )

    def load_style(self) -> str | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT value FROM preferences WHERE name = 'learning_style'"
            ).fetchone()
        if row is None:
            return None
        style = row[0]
        if style not in STYLE_GUIDANCE:
            raise ValueError(f"Stored learning style is invalid: {style!r}")
        return style

    def forget_style(self) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM preferences WHERE name = 'learning_style'")


class PreferenceMemory(ContextProvider):
    def __init__(self, store: PreferenceStore) -> None:
        super().__init__("learning-preference")
        self.store = store

    async def before_run(
        self,
        *,
        agent: SupportsAgentRun,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        style = await asyncio.to_thread(self.store.load_style)
        print(f"Memory read: learning_style={style!r}")
        if style is not None:
            # Only a validated enum selects our own trusted instruction text.
            context.extend_instructions(self.source_id, STYLE_GUIDANCE[style])


def build_memory_agent(client: FoundryChatClient, store: PreferenceStore) -> Agent:
    return Agent(
        client=client,
        name="StudyBuddyMemory",
        instructions=AGENT_INSTRUCTIONS,
        context_providers=[
            InMemoryHistoryProvider("chat-history", load_messages=True),
            PreferenceMemory(store),
        ],
        default_options={"max_tokens": 800, "store": False},
    )


async def chat(store: PreferenceStore) -> None:
    load_dotenv()
    async with DefaultAzureCredential() as credential:
        async with AIProjectClient(
            endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
        ) as project:
            client = FoundryChatClient(
                project_client=project, model=os.environ["CHAT_DEPLOYMENT"]
            )
            async with client.client:
                async with build_memory_agent(client, store) as agent:
                    session = agent.create_session()
                    print(f"Fresh conversation: {session.session_id}")
                    print("Only the chosen style is saved locally; transcript history stays in RAM.")
                    for question in [
                        "My study topic is embeddings. Explain the concept to me.",
                        "Give me one practical use of my study topic.",
                    ]:
                        print(f"\nQ: {question}")
                        response = await agent.run(question, session=session)
                        print(f"Answer:\n{validate_response(response)}")
                    print("\nConversation ended. The saved style remains until --forget.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument(
        "--remember",
        choices=list(STYLE_GUIDANCE),
        help="Save a teaching style and exit without an Azure call",
    )
    commands.add_argument(
        "--forget",
        action="store_true",
        help="Delete the saved preference and exit without an Azure call",
    )
    args = parser.parse_args()
    store = PreferenceStore()
    print(f"Single-demo-user memory database: {store.path}")
    if args.remember is not None:
        store.save_style(args.remember)
        print(f"Saved by explicit user request: learning_style={args.remember!r}")
    elif args.forget:
        store.forget_style()
        print("Saved learning style deleted. This does not delete Azure response data or backups.")
    else:
        asyncio.run(chat(store))


if __name__ == "__main__":
    main()
