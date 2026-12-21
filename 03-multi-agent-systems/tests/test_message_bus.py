import json

import pytest
from multi_agent.models.message_bus import AgentMessage
from multi_agent.message_bus import RedisStreamsMessageBus
from redis.exceptions import ResponseError


class FakeRedis:
    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.delivered: dict[tuple[str, str], int] = {}
        self.pending: dict[tuple[str, str], set[str]] = {}
        self.next_id = 0
        self.raised_group_error: ResponseError | None = None

    async def xgroup_create(self, *, name, groupname, id, mkstream):
        assert id == "0"
        assert mkstream is True
        group = (name, groupname)
        if group in self.groups:
            raise ResponseError("BUSYGROUP Consumer Group name already exists")
        if self.raised_group_error is not None:
            raise self.raised_group_error
        self.groups.add(group)
        self.streams.setdefault(name, [])
        self.delivered[group] = 0
        self.pending[group] = set()

    async def xadd(self, name, fields):
        self.next_id += 1
        entry_id = f"{self.next_id}-0"
        self.streams.setdefault(name, []).append((entry_id, fields))
        return entry_id

    async def xreadgroup(
        self,
        *,
        groupname,
        consumername,
        streams,
        count,
        block,
    ):
        del consumername, block
        stream, requested_id = next(iter(streams.items()))
        assert requested_id == ">"
        group = (stream, groupname)
        start = self.delivered[group]
        entries = self.streams[stream][start : start + count]
        self.delivered[group] += len(entries)
        self.pending[group].update(entry_id for entry_id, _ in entries)
        return [(stream, entries)] if entries else []

    async def xack(self, name, groupname, *entry_ids):
        pending = self.pending[(name, groupname)]
        acknowledged = 0
        for entry_id in entry_ids:
            if entry_id in pending:
                pending.remove(entry_id)
                acknowledged += 1
        return acknowledged


def sample_message(**overrides) -> AgentMessage:
    values = {
        "task_id": "decision-001",
        "sender": "supervisor",
        "recipient": "researcher",
        "message_type": "task",
        "payload": {"question": "Evaluate the proposal"},
    }
    values.update(overrides)
    return AgentMessage(**values)


@pytest.mark.asyncio
async def test_messages_are_routed_to_recipient_and_acknowledged():
    redis = FakeRedis()
    bus = RedisStreamsMessageBus(redis)
    message = sample_message()

    await bus.ensure_consumer_group("researcher")
    await bus.ensure_consumer_group("researcher")
    entry_id = await bus.publish(message)
    deliveries = await bus.consume("researcher", "worker-1", count=2)

    assert entry_id == deliveries[0].stream_id
    assert deliveries[0].message == message
    assert await bus.consume("supervisor", "worker-2", block_ms=None) == []
    assert await bus.acknowledge("researcher", entry_id) is True
    assert await bus.acknowledge("researcher", entry_id) is False


@pytest.mark.asyncio
async def test_unexpected_consumer_group_errors_are_not_suppressed():
    redis = FakeRedis()
    redis.raised_group_error = ResponseError("ERR invalid stream key")
    bus = RedisStreamsMessageBus(redis)

    with pytest.raises(ResponseError, match="invalid stream key"):
        await bus.ensure_consumer_group("researcher")


@pytest.mark.asyncio
async def test_consume_rejects_malformed_stream_payload_without_acknowledging():
    redis = FakeRedis()
    bus = RedisStreamsMessageBus(redis)
    await bus.ensure_consumer_group("researcher")
    await redis.xadd("multiagent:inbox:researcher", {"message": json.dumps({"bad": True})})

    with pytest.raises(ValueError, match="contains an invalid message"):
        await bus.consume("researcher", "worker-1")


def test_message_envelope_rejects_invalid_recipient_name():
    with pytest.raises(ValueError):
        sample_message(recipient="research team")
