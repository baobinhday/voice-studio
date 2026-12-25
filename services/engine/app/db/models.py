# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""SQLAlchemy 2.x ORM tables for Voice Studio Engine."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _uuid() -> str:
    return str(uuid4())


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class ModelRecord(Base):
    """Installed or installing Hugging Face model."""

    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    hf_repo_id: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    revision_sha: Mapped[str] = mapped_column(String(64), default="main")
    task_type: Mapped[str] = mapped_column(String(16), index=True)  # tts | stt
    driver_id: Mapped[str] = mapped_column(String(64))
    local_path: Mapped[str] = mapped_column(Text, default="")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    trust_remote_code_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), default="ready")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    # Voice for requests without one: `preset:<vid>` or a saved voice ID.
    default_voice: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)


class AdapterRecord(Base):
    """Registered built-in driver or user adapter plugin."""

    __tablename__ = "adapters"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    venv_path: Mapped[str] = mapped_column(Text, default="")
    manifest_json: Mapped[str] = mapped_column(Text, default="{}")
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=True)


class VoiceProfile(Base):
    """Voice profile metadata for cloned, designed, and model-bundled preset voices."""

    __tablename__ = "voice_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    voice_type: Mapped[str] = mapped_column(String(16), default="cloned", index=True)
    source_model_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=True, index=True
    )
    preset_voice_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(128), index=True)
    language: Mapped[str] = mapped_column(String(32), default="vi")
    description: Mapped[str] = mapped_column(Text, default="")
    default_model_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    design_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    gender: Mapped[str] = mapped_column(String(16), default="")
    age: Mapped[str] = mapped_column(String(16), default="")
    accent: Mapped[str] = mapped_column(String(32), default="")
    style: Mapped[str] = mapped_column(String(32), default="")
    favorite: Mapped[bool] = mapped_column(Boolean, default=False)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    is_customized: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class VoiceSample(Base):
    """Reference audio sample belonging to a voice profile."""

    __tablename__ = "voice_samples"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    voice_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("voice_profiles.id", ondelete="CASCADE"), index=True
    )
    audio_path: Mapped[str] = mapped_column(Text)
    transcript: Mapped[str] = mapped_column(Text, default="")
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)


class GenerationRecord(Base):
    """Generated audio output history record."""

    __tablename__ = "generations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("models.id", ondelete="SET NULL"), nullable=True
    )
    voice_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("voice_profiles.id", ondelete="SET NULL"), nullable=True
    )
    text_input: Mapped[str] = mapped_column(Text)
    audio_path: Mapped[str] = mapped_column(Text)
    sample_rate: Mapped[int] = mapped_column(Integer, default=24000)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    params_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class JobRecord(Base):
    """Persistent job log for queue tasks and downloads."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_type: Mapped[str] = mapped_column(String(64), index=True)
    priority: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SettingRecord(Base):
    """Key-value persistent application settings."""

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, default="null")


class ApiKeyRecord(Base):
    """Hashed Bearer API keys for optional LAN access."""

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128))
    key_prefix: Mapped[str] = mapped_column(String(16))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    secret_key: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ProjectRecord(Base):
    """Multi-track timeline project."""

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128))
    project_type: Mapped[str] = mapped_column(String(32), default="timeline")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TimelineTrackRecord(Base):
    """Track within a multi-track timeline project."""

    __tablename__ = "timeline_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(128), default="Track")
    track_type: Mapped[str] = mapped_column(String(16), default="voice")  # voice | bgm | sfx
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    gain_db: Mapped[float] = mapped_column(Float, default=0.0)
    pan: Mapped[float] = mapped_column(Float, default=0.0)
    muted: Mapped[bool] = mapped_column(Boolean, default=False)
    solo: Mapped[bool] = mapped_column(Boolean, default=False)


class TimelineClipRecord(Base):
    """Audio clip placed on a timeline track."""

    __tablename__ = "timeline_clips"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    track_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("timeline_tracks.id", ondelete="CASCADE"), index=True
    )
    generation_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("generations.id", ondelete="SET NULL"), nullable=True
    )
    label: Mapped[str] = mapped_column(String(128), default="Clip")
    audio_path: Mapped[str] = mapped_column(Text)
    start_sec: Mapped[float] = mapped_column(Float, default=0.0)
    offset_sec: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    fade_in_sec: Mapped[float] = mapped_column(Float, default=0.0)
    fade_out_sec: Mapped[float] = mapped_column(Float, default=0.0)
    gain_db: Mapped[float] = mapped_column(Float, default=0.0)


class MusicTrackRecord(Base):
    """Generated, covered, repainted, separated, or voice-swapped music track."""

    __tablename__ = "music_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String(200), default="Untitled Track")
    mode: Mapped[str] = mapped_column(String(24), default="create")  # create|cover|repaint|stems|voice_swap
    parent_track_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("music_tracks.id", ondelete="SET NULL"), nullable=True
    )
    model_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("models.id", ondelete="SET NULL"), nullable=True
    )
    voice_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("voice_profiles.id", ondelete="SET NULL"), nullable=True
    )
    prompt: Mapped[str] = mapped_column(Text, default="")
    lyrics: Mapped[str] = mapped_column(Text, default="")
    style_tags: Mapped[str] = mapped_column(Text, default="")
    instrumental: Mapped[bool] = mapped_column(Boolean, default=False)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    bpm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    musical_key: Mapped[str | None] = mapped_column(String(32), nullable=True)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    sample_rate: Mapped[int] = mapped_column(Integer, default=44100)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_path: Mapped[str] = mapped_column(Text)
    stems_json: Mapped[str] = mapped_column(Text, default="{}")
    params_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
