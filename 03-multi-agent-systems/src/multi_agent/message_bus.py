import re
from dataclasses import dataclass

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import ResponseError
from multi_agent.models.message_bus import AgentMessage

_AGENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")



@dataclass(frozen=True)
class StreamDelivery:
    """A message together with its Redis Stream entry ID for acknowledgement."""

    stream_id: str
    message: AgentMessage


class RedisStreamsMessageBus:
    """Routes messages through a Redis Stream dedicated to each recipient."""

    def __init__(
        self,
        client: Redis,
        *,
        stream_prefix: str = "multiagent:inbox",
        consumer_group: str = "agents",
    ) -> None:
        if not stream_prefix or any(character.isspace() for character in stream_prefix):
            raise ValueError("stream_prefix must be non-empty and contain no spaces")
        if not _AGENT_NAME_PATTERN.fullmatch(consumer_group):
            raise ValueError("consumer_group must be a simple agent-safe name")
        self._client = client
        self._stream_prefix = stream_prefix
        self._consumer_group = consumer_group

    def _stream_key(self, agent: str) -> str:
        if not _AGENT_NAME_PATTERN.fullmatch(agent):
            raise ValueError("agent must contain only letters, numbers, '_' or '-'")
        return f"{self._stream_prefix}:{agent}"

    async def ensure_consumer_group(self, agent: str) -> None:
        """Create the recipient's group and its stream if they do not exist."""
        try:
            await self._client.xgroup_create(
                name=self._stream_key(agent),
                groupname=self._consumer_group,
                id="0",
                mkstream=True,
            )
        except ResponseError as error:
            if not str(error).startswith("BUSYGROUP"):
                raise

    async def publish(self, message: AgentMessage) -> str:
        """Append a message to the inbox stream of its recipient."""
        entry_id = await self._client.xadd(
            self._stream_key(message.recipient),
            {"message": message.model_dump_json()},
        )
        if isinstance(entry_id, bytes):
            return entry_id.decode("utf-8")
        return str(entry_id)

    async def consume(
        self,
        agent: str,
        consumer: str,
        *,
        count: int = 10,
        block_ms: int | None = 1_000,
    ) -> list[StreamDelivery]:
        """Read new messages for an agent; callers acknowledge after handling."""
        if not _AGENT_NAME_PATTERN.fullmatch(consumer):
            raise ValueError("consumer must contain only letters, numbers, '_' or '-'")
        if count < 1:
            raise ValueError("count must be positive")
        if block_ms is not None and block_ms < 1:
            raise ValueError("block_ms must be positive or None")

        stream = self._stream_key(agent)
        await self.ensure_consumer_group(agent)
        batches = await self._client.xreadgroup(
            groupname=self._consumer_group,
            consumername=consumer,
            streams={stream: ">"},
            count=count,
            block=block_ms,
        )

        deliveries = []
        for _stream_name, entries in batches:
            for entry_id, fields in entries:
                raw_message = fields.get("message", fields.get(b"message"))
                if raw_message is None:
                    raise ValueError(
                        f"Stream entry {_decode(entry_id)} has no message field"
                    )
                try:
                    message = AgentMessage.model_validate_json(raw_message)
                except ValidationError as error:
                    raise ValueError(
                        f"Stream entry {_decode(entry_id)} contains an invalid message"
                    ) from error
                deliveries.append(
                    StreamDelivery(
                        stream_id=_decode(entry_id),
                        message=message,
                    )
                )
        return deliveries

    async def acknowledge(self, agent: str, stream_id: str) -> bool:
        """Acknowledge successful handling; return False if it was not pending."""
        acknowledged = await self._client.xack(
            self._stream_key(agent),
            self._consumer_group,
            stream_id,
        )
        return acknowledged > 0


def _decode(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value
