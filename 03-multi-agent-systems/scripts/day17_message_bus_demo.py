import asyncio
import os
import sys
from pathlib import Path

from redis.asyncio import Redis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent.message_bus import AgentMessage, RedisStreamsMessageBus  # noqa: E402


async def main() -> None:
    redis = Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        decode_responses=True,
    )
    bus = RedisStreamsMessageBus(redis)
    try:
        await redis.ping()
        await bus.ensure_consumer_group("researcher")
        await bus.ensure_consumer_group("supervisor")

        task = AgentMessage(
            task_id="decision-001",
            sender="supervisor",
            recipient="researcher",
            message_type="task",
            payload={"question": "What are the trade-offs of Redis Streams?"},
        )
        request_id = await bus.publish(task)
        print(f"Supervisor published task as stream entry {request_id}")

        deliveries = await bus.consume("researcher", "researcher-1", count=1)
        for delivery in deliveries:
            print(f"Researcher received: {delivery.message.payload}")
            result = AgentMessage(
                task_id=delivery.message.task_id,
                sender="researcher",
                recipient="supervisor",
                message_type="result",
                payload={
                    "summary": (
                        "Streams persist ordered events and support consumer groups; "
                        "the application must handle retries and duplicate work."
                    )
                },
            )
            result_id = await bus.publish(result)
            await bus.acknowledge("researcher", delivery.stream_id)
            print(f"Researcher acknowledged its task and published {result_id}")

        replies = await bus.consume("supervisor", "supervisor-1", count=1)
        for delivery in replies:
            print(f"Supervisor received: {delivery.message.payload}")
            await bus.acknowledge("supervisor", delivery.stream_id)
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
