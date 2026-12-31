import asyncio

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from suture.api import create_app
from suture.graph import FixAgent
from test_suture_graph import INCIDENT, PASSED, ScriptedModel, ScriptedSandbox, failed

AMA, KOFI = "a" * 32, "k" * 32


class Api:
    """Calls the API in memory, without a real server."""

    def __init__(self, folder, *runs) -> None:
        self.folder = folder
        agent = FixAgent(
            ScriptedModel(),
            ScriptedSandbox(*runs),
            output_dir=folder,
            checkpointer=InMemorySaver(),
        )
        app = create_app(agent, {"ama": AMA, "kofi": KOFI})
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://suture"
        )

    async def call(self, method, path, token=AMA, **options) -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}"}
        return await self.client.request(method, path, headers=headers, **options)

    async def submit(self) -> dict:
        response = await self.call("POST", "/incidents", json=INCIDENT.model_dump())
        assert response.status_code == 202
        assert response.json()["state"] == "working"
        return await self.wait(response.json()["incident_id"])

    async def wait(self, incident_id: str) -> dict:
        async with asyncio.timeout(5):
            while True:
                view = (await self.call("GET", f"/incidents/{incident_id}")).json()
                if view["state"] != "working":
                    return view
                await asyncio.sleep(0.01)

    async def decide(self, view: dict, token=AMA, **answer) -> httpx.Response:
        path = f"/reviews/{view['incident_id']}/decision"
        return await self.call("POST", path, token, json=answer)


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path, failed("original"), PASSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/reviews", "/incidents/any"])
async def test_every_request_needs_a_known_token(api, path):
    assert (await api.client.get(path)).status_code == 401
    assert (await api.call("GET", path, token="x" * 32)).status_code == 401


@pytest.mark.asyncio
async def test_approval_records_who_gave_it(api):
    view = await api.submit()
    waiting = (await api.call("GET", "/reviews")).json()
    assert [item["incident_id"] for item in waiting] == [view["incident_id"]]

    code_hash = view["review"]["code_hash"]
    response = await api.decide(view, KOFI, action="approve", code_hash=code_hash)
    assert response.status_code == 202
    done = await api.wait(view["incident_id"])
    assert (done["status"], done["decided_by"]) == ("fixed", "kofi")
    assert len(list(api.folder.iterdir())) == 1
    assert (await api.call("GET", "/reviews")).json() == []


@pytest.mark.asyncio
async def test_reviewer_cannot_claim_to_be_someone_else(api):
    view = await api.submit()
    response = await api.decide(view, action="reject", reviewer="kofi")
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_only_one_of_two_clashing_answers_counts(api):
    view = await api.submit()
    code_hash = view["review"]["code_hash"]
    responses = await asyncio.gather(
        api.decide(view, AMA, action="approve", code_hash=code_hash),
        api.decide(view, KOFI, action="reject"),
    )
    assert sorted(item.status_code for item in responses) == [202, 409]

    done = await api.wait(view["incident_id"])
    applied = len(list(api.folder.iterdir()))
    assert (done["status"], applied) in [("fixed", 1), ("rejected", 0)]
    assert (await api.decide(view, action="reject")).status_code == 409


@pytest.mark.asyncio
async def test_refused_answer_leaves_the_review_open(api):
    view = await api.submit()
    response = await api.decide(view, action="approve", code_hash="old")
    assert response.status_code == 422
    assert "different version" in response.json()["detail"]
    assert (await api.wait(view["incident_id"]))["state"] == "waiting"


@pytest.mark.asyncio
async def test_background_error_is_reported(tmp_path):
    api = Api(tmp_path)  # no scripted test runs, so the sandbox crashes
    view = await api.submit()
    assert view["state"] == "stopped"
    assert "RuntimeError" in view["error"]
