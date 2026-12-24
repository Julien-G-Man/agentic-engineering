import argparse
import asyncio

import httpx
from a2a.client import (
    A2ACardResolver,
    ClientConfig,
    ClientFactory,
    create_text_message_object,
)


async def send_request(agent_url: str, message_text: str) -> None:
    async with httpx.AsyncClient() as http_client:
        resolver = A2ACardResolver(
            httpx_client=http_client,
            base_url=agent_url,
        )
        agent_card = await resolver.get_agent_card()
        print(
            f"Discovered {agent_card.name}: "
            f"{', '.join(skill.name for skill in agent_card.skills)}"
        )

        client_factory = ClientFactory(
            ClientConfig(streaming=False, httpx_client=http_client)
        )
        async with client_factory.create(agent_card) as client:
            responses = [
                response
                async for response in client.send_message(
                    create_text_message_object(content=message_text)
                )
            ]
        print("\nA2A response:")
        for response in responses:
            if isinstance(response, tuple):
                task, _update = response
                print(task.model_dump_json(indent=2, by_alias=True))
            else:
                print(response.model_dump_json(indent=2, by_alias=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and call a Day 20 A2A agent.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--message",
        default=(
            "The pilot improved reviewability but required extra coordination. "
            "Long-term reliability was not measured."
        ),
    )
    args = parser.parse_args()
    asyncio.run(send_request(args.url, args.message))


if __name__ == "__main__":
    main()
