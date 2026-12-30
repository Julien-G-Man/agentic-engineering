import pytest
from suture.graph import FixAgent, RunStateError
from suture.models import Status
from suture.store import open_checkpoints
from test_suture_graph import INCIDENT, PASSED, ScriptedModel, ScriptedSandbox, failed


def new_agent(folder, checkpoints, *runs) -> FixAgent:
    return FixAgent(
        ScriptedModel(),
        ScriptedSandbox(*runs),
        output_dir=folder / "fixes",
        checkpointer=checkpoints,
    )


@pytest.mark.asyncio
async def test_paused_run_survives_a_restart(tmp_path):
    database = tmp_path / "runs.db"
    async with open_checkpoints(database) as checkpoints:
        agent = new_agent(tmp_path, checkpoints, failed("original"), PASSED)
        await agent.start("incident-1", INCIDENT)

    # A new connection and a new agent: nothing is left in memory. It has no
    # scripted test runs either, so it would crash if it repeated any work.
    async with open_checkpoints(database) as checkpoints:
        agent = new_agent(tmp_path, checkpoints)
        request = await agent.pending("incident-1")
        answer = {"action": "approve", "code_hash": request.code_hash}
        state = await agent.resume("incident-1", answer)

    assert state["status"] is Status.FIXED
    assert [file.read_text() for file in (tmp_path / "fixes").iterdir()] == [
        request.source
    ]


@pytest.mark.asyncio
async def test_a_run_starts_once_and_is_answered_once(tmp_path):
    async with open_checkpoints(tmp_path / "runs.db") as checkpoints:
        agent = new_agent(tmp_path, checkpoints, failed("original"), PASSED)
        await agent.start("incident-1", INCIDENT)
        with pytest.raises(RunStateError, match="already been started"):
            await agent.start("incident-1", INCIDENT)

        await agent.resume("incident-1", {"action": "reject"})
        with pytest.raises(RunStateError, match="not waiting"):
            await agent.resume("incident-1", {"action": "reject"})
