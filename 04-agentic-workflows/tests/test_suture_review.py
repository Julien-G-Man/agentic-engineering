import pytest
from langgraph.checkpoint.memory import InMemorySaver
from suture.graph import FixAgent
from suture.models import Status
from test_suture_graph import (
    INCIDENT,
    PASSED,
    ScriptedModel,
    ScriptedSandbox,
    dispute,
    failed,
    failing,
)


class Review:
    """Drives one incident, playing the part of the human."""

    def __init__(self, folder, *runs, model=None) -> None:
        self.folder = folder
        self.model = model or ScriptedModel()
        self.agent = FixAgent(
            self.model,
            ScriptedSandbox(*runs),
            output_dir=folder,
            checkpointer=InMemorySaver(),
        )

    async def start(self, **options) -> dict:
        self.state = await self.agent.start("incident-1", INCIDENT, **options)
        return self.request

    async def answer(self, **answer) -> dict:
        self.state = await self.agent.resume("incident-1", answer)
        return self.state

    @property
    def request(self) -> dict:
        return self.state["__interrupt__"][0].value

    @property
    def files(self) -> list:
        return list(self.folder.iterdir())


@pytest.mark.asyncio
async def test_nothing_is_applied_until_a_human_approves(tmp_path):
    review = Review(tmp_path, failed("original"), PASSED)
    request = await review.start()
    assert request["reason"] == "fix_ready"
    assert review.files == []

    state = await review.answer(action="approve", code_hash=request["code_hash"])
    assert state["status"] is Status.FIXED
    assert [file.read_text() for file in review.files] == [request["source"]]


@pytest.mark.asyncio
async def test_rejected_fix_is_never_applied(tmp_path):
    review = Review(tmp_path, failed("original"), PASSED)
    await review.start()
    state = await review.answer(action="reject")
    assert state["status"] is Status.REJECTED
    assert review.files == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [{"action": "approve", "code_hash": "old"}, {"action": "hint"}, {"action": "yes"}],
    ids=["wrong version", "empty hint", "unknown action"],
)
async def test_invalid_answer_asks_again(tmp_path, answer):
    review = Review(tmp_path, failed("original"), PASSED)
    await review.start()
    await review.answer(**answer)
    assert review.request["error"]
    assert review.files == []


@pytest.mark.asyncio
async def test_hint_gives_a_stuck_agent_more_attempts(tmp_path):
    review = Review(tmp_path, failed("original"), failed("a"), PASSED)
    request = await review.start(max_attempts=1)
    assert request["reason"] == "out_of_attempts"

    await review.answer(action="hint", hint="give the first people the extra cent")
    assert review.request["reason"] == "fix_ready"
    assert "give the first people the extra cent" in review.model.calls[-1][1]


@pytest.mark.asyncio
async def test_code_without_passing_tests_cannot_be_approved(tmp_path):
    review = Review(tmp_path, failed("original"), failed("a"))
    request = await review.start(max_attempts=1)
    await review.answer(action="approve", code_hash=request["code_hash"])
    assert "no working fix" in review.request["error"]


@pytest.mark.asyncio
async def test_human_settles_a_disputed_test(tmp_path):
    model = ScriptedModel(dispute("add must return the sum"))
    run = failing("test_a")
    review = Review(tmp_path, failed("original"), run, run, model=model)
    request = await review.start()
    assert request["reason"] == "test_disputed"
    assert request["dispute"]["test_name"] == "test_a"

    state = await review.answer(action="approve", code_hash=request["code_hash"])
    assert state["status"] is Status.TEST_DISPUTED
    assert review.files == []
