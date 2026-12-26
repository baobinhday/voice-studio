# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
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

            model_rows = (await conn.exec_driver_sql("PRAGMA table_info(models)")).fetchall()
            model_cols = {row[1] for row in model_rows}
            if model_cols and "default_voice" not in model_cols:
                await conn.exec_driver_sql("ALTER TABLE models ADD COLUMN default_voice TEXT")

            vp_rows = (await conn.exec_driver_sql("PRAGMA table_info(voice_profiles)")).fetchall()
            vp_cols = {row[1] for row in vp_rows}
            if vp_cols:
                vp_migrations: tuple[tuple[str, str], ...] = (
                    ("voice_type", "TEXT NOT NULL DEFAULT 'cloned'"),
                    ("source_model_id", "TEXT"),
                    ("preset_voice_id", "TEXT"),
                    ("gender", "TEXT NOT NULL DEFAULT ''"),
                    ("age", "TEXT NOT NULL DEFAULT ''"),
                    ("accent", "TEXT NOT NULL DEFAULT ''"),
                    ("style", "TEXT NOT NULL DEFAULT ''"),
                    ("favorite", "INTEGER NOT NULL DEFAULT 0"),
                    ("is_default", "INTEGER NOT NULL DEFAULT 0"),
                    ("is_customized", "INTEGER NOT NULL DEFAULT 0"),
                )
                for col_name, col_def in vp_migrations:
                    if col_name not in vp_cols:
                        await conn.exec_driver_sql(
                            f"ALTER TABLE voice_profiles ADD COLUMN {col_name} {col_def}"
                        )
                await conn.exec_driver_sql(
                    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_voice_type "
                    "ON voice_profiles (voice_type)"
                )
                await conn.exec_driver_sql(
                    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_source_model_id "
                    "ON voice_profiles (source_model_id)"
                )
                await conn.exec_driver_sql(
                    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_preset_voice_id "
                    "ON voice_profiles (preset_voice_id)"
                )

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield an async SQLAlchemy session."""
        async with self.session_factory() as session:
            yield session

    async def close(self) -> None:
        """Dispose database engine connections."""
        await self.engine.dispose()
