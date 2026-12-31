import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from suture.graph import FixAgent, check_decision
from suture.models import Answer, Contract, Incident, ReviewRequest, Status

logger = logging.getLogger(__name__)


class IncidentView(Contract):
    """What the API says about one incident."""

    incident_id: str
    state: Literal["working", "waiting", "finished", "stopped"]
    review: ReviewRequest | None = None
    status: Status | None = None
    decided_by: str | None = None
    error: str | None = None


class Jobs:
    """Runs agent work in the background, one job per incident at a time."""

    def __init__(self) -> None:
        self.busy: set[str] = set()
        self.errors: dict[str, str] = {}
        self.tasks: set[asyncio.Task] = set()

    def claim(self, incident_id: str) -> None:
        # No await between the check and the add, so no other request can get
        # in between them. That makes this a lock, within one server process.
        if incident_id in self.busy:
            raise HTTPException(409, "Suture is already working on this incident")
        self.busy.add(incident_id)

    def release(self, incident_id: str) -> None:
        self.busy.discard(incident_id)

    def run(self, incident_id: str, work) -> None:
        """Do the work in the background. The incident must be claimed first."""
        task = asyncio.create_task(self._run(incident_id, work))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _run(self, incident_id: str, work) -> None:
        try:
            await work
        except Exception as error:
            # Nobody is waiting for this result, so an error must be kept or lost.
            logger.exception("Incident %s stopped", incident_id)
            self.errors[incident_id] = f"{type(error).__name__}: {error}"
        finally:
            self.release(incident_id)

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


def create_app(agent: FixAgent, reviewers: dict[str, str]) -> FastAPI:
    """Build the API. `reviewers` maps each reviewer's name to their token."""
    if not reviewers or any(len(token) < 32 for token in reviewers.values()):
        raise ValueError("Every reviewer needs a token of at least 32 characters")
    jobs = Jobs()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await jobs.stop()

    def current_reviewer(
        login: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
    ) -> str:
        for name, token in reviewers.items():
            # compare_digest takes the same time however much of the token matches.
            if secrets.compare_digest(token.encode(), login.credentials.encode()):
                return name
        raise HTTPException(401, "Unknown token")

    async def view(incident_id: str) -> IncidentView:
        if incident_id in jobs.busy:
            return IncidentView(incident_id=incident_id, state="working")
        review = await agent.pending(incident_id)
        if review:
            return IncidentView(incident_id=incident_id, state="waiting", review=review)
        saved = await agent.saved_state(incident_id)
        error = jobs.errors.get(incident_id)
        if not saved and not error:
            raise HTTPException(404, "No such incident")
        decision = saved.get("decision")
        return IncidentView(
            incident_id=incident_id,
            state="finished" if saved.get("status") else "stopped",
            status=saved.get("status"),
            decided_by=decision.reviewer if decision else None,
            error=error,
        )

    # Every route needs a token: even reading shows private source code.
    app = FastAPI(
        title="Suture", lifespan=lifespan, dependencies=[Depends(current_reviewer)]
    )

    @app.post("/incidents", status_code=202)
    async def create_incident(incident: Incident) -> IncidentView:
        incident_id = uuid4().hex
        jobs.claim(incident_id)
        jobs.run(incident_id, agent.start(incident_id, incident))
        return await view(incident_id)

    @app.get("/incidents/{incident_id}")
    async def get_incident(incident_id: str) -> IncidentView:
        return await view(incident_id)

    @app.get("/reviews")
    async def list_reviews() -> list[IncidentView]:
        views = [await view(item) for item in sorted(await agent.incident_ids())]
        return [item for item in views if item.state == "waiting"]

    @app.post("/reviews/{incident_id}/decision", status_code=202)
    async def decide(
        incident_id: str,
        answer: Answer,
        reviewer: Annotated[str, Depends(current_reviewer)],
    ) -> IncidentView:
        jobs.claim(incident_id)
        try:
            review = await agent.pending(incident_id)
            if review is None:
                raise HTTPException(409, "This incident is not waiting for a human")
            decision = {**answer.model_dump(), "reviewer": reviewer}
            try:
                check_decision(review, decision)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
        except BaseException:
            jobs.release(incident_id)
            raise
        jobs.run(incident_id, agent.resume(incident_id, decision))
        return await view(incident_id)

    return app
