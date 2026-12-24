import pytest

pytest.importorskip("a2a", reason="Run this lesson's tests in the Day 20 environment.")

import httpx
from a2a.client import (
    A2ACardResolver,
    ClientConfig,
    ClientFactory,
    create_text_message_object,
)
from a2a.types import Task, TaskState, TextPart
from a2a_lesson.service import create_agent_app


@pytest.mark.asyncio
async def test_client_discovers_agent_and_receives_completed_research_notes():
    app = create_agent_app("http://testserver/a2a")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        resolver = A2ACardResolver(
            httpx_client=http_client,
            base_url="http://testserver",
        )
        card = await resolver.get_agent_card()
        assert card.name == "Research Notes Agent"
        assert card.skills[0].id == "research-notes"

        client_factory = ClientFactory(
            ClientConfig(streaming=False, httpx_client=http_client)
        )
        async with client_factory.create(card) as client:
            responses = [
                response
                async for response in client.send_message(
                    create_text_message_object(
                        content="The pilot improved reviewability."
                    )
                )
            ]

    assert len(responses) == 1
    task, _update = responses[0]
    assert isinstance(task, Task)
    assert task.status.state == TaskState.completed
    assert task.artifacts is not None
    assert len(task.artifacts) == 1
    result_part = task.artifacts[0].parts[0]
    assert isinstance(result_part.root, TextPart)
    assert "not independently verified" in result_part.root.text


@pytest.mark.asyncio
async def test_agent_returns_failed_task_for_empty_input():
    app = create_agent_app("http://testserver/a2a")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        resolver = A2ACardResolver(
            httpx_client=http_client,
            base_url="http://testserver",
        )
        card = await resolver.get_agent_card()
        client_factory = ClientFactory(
            ClientConfig(streaming=False, httpx_client=http_client)
        )
        async with client_factory.create(card) as client:
            responses = [
                response
                async for response in client.send_message(
                    create_text_message_object(content="  ")
                )
            ]

    assert len(responses) == 1
    task, _update = responses[0]
    assert isinstance(task, Task)
    assert task.status.state == TaskState.failed


@pytest.mark.asyncio
async def test_agent_returns_failed_task_when_input_exceeds_limit():
    app = create_agent_app("http://testserver/a2a")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        resolver = A2ACardResolver(
            httpx_client=http_client,
            base_url="http://testserver",
        )
        card = await resolver.get_agent_card()
        client_factory = ClientFactory(
            ClientConfig(streaming=False, httpx_client=http_client)
        )
        async with client_factory.create(card) as client:
            responses = [
                response
                async for response in client.send_message(
                    create_text_message_object(content="x" * 4_001)
                )
            ]

    assert len(responses) == 1
    task, _update = responses[0]
    assert isinstance(task, Task)
    assert task.status.state == TaskState.failed
