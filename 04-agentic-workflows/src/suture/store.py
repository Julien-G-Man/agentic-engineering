from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from suture.models import Attempt, Decision, Incident, Lesson, Plan, Status, TestRun

# The only classes of ours that may be rebuilt from the database file.
SAVED_TYPES = [Attempt, Decision, Incident, Lesson, Plan, Status, TestRun]


@asynccontextmanager
async def open_checkpoints(path: Path):
    """Keep each run's progress in a file, so it survives a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as connection:
        yield AsyncSqliteSaver(
            connection, serde=JsonPlusSerializer(allowed_msgpack_modules=SAVED_TYPES)
        )
