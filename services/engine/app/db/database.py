"""Async SQLite engine and session lifecycle with WAL mode enabled."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from .models import Base


class Database:
    """Manages SQLAlchemy async engine and sessions for Voice Studio."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.engine: AsyncEngine = create_async_engine(
            f"sqlite+aiosqlite:///{db_path}",
            future=True,
        )
        self.session_factory = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )

        @event.listens_for(self.engine.sync_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.close()

    async def init_schema(self) -> None:
        """Create tables if they do not exist and apply additive column migrations."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            rows = (await conn.exec_driver_sql("PRAGMA table_info(api_keys)")).fetchall()
            cols = {row[1] for row in rows}
            if cols and "secret_key" not in cols:
                await conn.exec_driver_sql("ALTER TABLE api_keys ADD COLUMN secret_key TEXT")

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield an async SQLAlchemy session."""
        async with self.session_factory() as session:
            yield session

    async def close(self) -> None:
        """Dispose database engine connections."""
        await self.engine.dispose()
