from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.apps.jsonrpc.fastapi_app import A2AFastAPIApplication
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Part,
    TextPart,
)
from fastapi import FastAPI

DEFAULT_ENDPOINT_URL = "http://127.0.0.1:8765/a2a"
MAX_INPUT_CHARS = 4_000
AGENT_CARD_PATH = "/.well-known/agent-card.json"
A2A_RPC_PATH = "/a2a"


def create_agent_card(endpoint_url: str = DEFAULT_ENDPOINT_URL) -> AgentCard:
    """Describe the demo agent and the A2A endpoint clients should use."""
    skill = AgentSkill(
        id="research-notes",
        name="Format supplied research notes",
        description=(
            "Returns caller-supplied notes as a clearly labeled evidence brief. "
            "Does not browse external sources."
        ),
        tags=["research", "notes"],
        examples=["Format these source notes as a brief."],
        input_modes=["text/plain"],
        output_modes=["text/plain"],
    )
    return AgentCard(
        name="Research Notes Agent",
        description=(
            "A deterministic A2A lesson agent that formats supplied notes; "
            "it does not perform external research."
        ),
        url=endpoint_url,
        version="1.0.0",
        protocol_version="0.3.0",
        capabilities=AgentCapabilities(
            streaming=False,
            push_notifications=False,
        ),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[skill],
    )


class ResearchNotesExecutor(AgentExecutor):
    """Turn caller-supplied text into a labeled, non-verified notes artifact."""

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        updater = self._task_updater(context, event_queue)
        notes = context.get_user_input().strip()
        if not notes:
            await updater.failed(
                message=updater.new_agent_message(
                    parts=[Part(root=TextPart(text="The request must include text notes."))]
                )
            )
            return
        if len(notes) > MAX_INPUT_CHARS:
            await updater.failed(
                message=updater.new_agent_message(
                    parts=[
                        Part(
                            root=TextPart(
                                text=(
                                    f"Notes must be no longer than "
                                    f"{MAX_INPUT_CHARS} characters."
                                )
                            )
                        )
                    ]
                )
            )
            return

        await updater.start_work()
        brief = (
            "Caller-supplied notes (not independently verified):\n"
            f"{notes}\n\n"
            "This demo did not search external sources."
        )
        await updater.add_artifact(
            name="research-notes",
            parts=[Part(root=TextPart(text=brief))],
            last_chunk=True,
        )
        await updater.complete()

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        await self._task_updater(context, event_queue).cancel()

    @staticmethod
    def _task_updater(
        context: RequestContext,
        event_queue: EventQueue,
    ) -> TaskUpdater:
        if not context.task_id or not context.context_id:
            raise RuntimeError("The A2A request is missing its task or context ID.")
        return TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id,
            context_id=context.context_id,
        )


def create_agent_app(endpoint_url: str = DEFAULT_ENDPOINT_URL) -> FastAPI:
    """Build the FastAPI app with A2A discovery and JSON-RPC routes."""
    card = create_agent_card(endpoint_url)
    handler = DefaultRequestHandler(
        agent_executor=ResearchNotesExecutor(),
        task_store=InMemoryTaskStore(),
    )
    return A2AFastAPIApplication(
        agent_card=card,
        http_handler=handler,
    ).build(
        agent_card_url=AGENT_CARD_PATH,
        rpc_url=A2A_RPC_PATH,
    )
