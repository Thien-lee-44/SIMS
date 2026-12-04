"""Open a separate PostgreSQL schema and apply migrations for each test."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest_asyncio
from alembic import command
from alembic.config import Config
from incident_platform.persistence import PostgresStore
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

API = Path(__file__).resolve().parents[2] / "apps" / "api"


def change_schema(connection: Connection, *, remove: bool = False, revision: str | None = None) -> None:
    config = Config(str(API / "alembic.ini"))
    config.attributes["connection"] = connection
    if remove:
        command.downgrade(config, revision or "base")
    else:
        command.upgrade(config, revision or "head")


@dataclass
class Database:
    store: PostgresStore
    url: str
    schema: str


@asynccontextmanager
async def open_test_schema() -> AsyncIterator[Database]:
    # This is an explicit integration suite; an absent server is a failed gate.
    url = os.environ["TEST_DATABASE_URL"]
    schema = "test_" + uuid4().hex
    admin = create_async_engine(url, hide_parameters=True)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(
        url,
        hide_parameters=True,
        connect_args={"server_settings": {"search_path": schema}},
    )
    try:
        async with engine.begin() as connection:
            await connection.run_sync(change_schema)
        yield Database(PostgresStore(engine), url, schema)
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest_asyncio.fixture
async def database() -> AsyncIterator[Database]:
    async with open_test_schema() as schema:
        yield schema


@pytest_asyncio.fixture
async def store(database: Database) -> PostgresStore:
    return database.store
