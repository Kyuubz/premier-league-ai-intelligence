from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator

import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from src.db.models import Base
from src.db.session import DATABASE_URL


@pytest_asyncio.fixture
async def throwaway_session_factory() -> AsyncGenerator[async_sessionmaker[AsyncSession], None]:
    """Creates an isolated throwaway Postgres database with pgvector and drops it on teardown."""
    base_url = make_url(DATABASE_URL)
    admin_url = base_url.set(database="postgres")
    temp_db_name = f"tactical_test_{uuid.uuid4().hex[:12]}"
    temp_url = base_url.set(database=temp_db_name)

    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    async with admin_engine.connect() as conn:
        await conn.execute(text(f'CREATE DATABASE "{temp_db_name}"'))
    await admin_engine.dispose()

    test_engine = create_async_engine(temp_url)
    try:
        async with test_engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)

        factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        yield factory
    finally:
        await test_engine.dispose()
        cleanup_engine = create_async_engine(
            admin_url,
            isolation_level="AUTOCOMMIT",
            poolclass=NullPool,
        )
        try:
            async with cleanup_engine.connect() as conn:
                await conn.execute(
                    text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :db_name AND pid <> pg_backend_pid()"
                    ),
                    {"db_name": temp_db_name},
                )
                for attempt in range(5):
                    try:
                        await conn.execute(
                            text(f'DROP DATABASE IF EXISTS "{temp_db_name}" WITH (FORCE)')
                        )
                        break
                    except DBAPIError as exc:
                        sqlstate = getattr(exc.orig, "sqlstate", None)
                        if "ObjectInUseError" not in str(exc) and sqlstate != "55006":
                            raise
                        if attempt == 4:
                            raise
                        await asyncio.sleep(0.25)
        finally:
            await cleanup_engine.dispose()