from __future__ import annotations

import os

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import ensure_env_loaded

ensure_env_loaded()

_DEV_DATABASE_URL = (
    "postgresql+asyncpg://tactical_user:tactical_dev_password@localhost:5432/tactical_ai"
)


def resolve_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        return url
    if os.getenv("APP_ENV", "").strip().lower() == "dev":
        return _DEV_DATABASE_URL
    raise RuntimeError(
        "DATABASE_URL environment variable is required unless APP_ENV=dev is set."
    )


DATABASE_URL = resolve_database_url()

engine = create_async_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)