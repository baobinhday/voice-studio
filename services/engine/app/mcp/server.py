"""Voice Studio MCP Server exposing models, voice cloning, TTS, and STT tools."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy import select

from ..core.inference import run_stt_pipeline, run_tts_pipeline
from ..core.model_voices import collect_installed_preset_voices
from ..core.production import (
    AudiobookChapter,
    DialogueLine,
    dub_srt_pipeline,
    export_audiobook_pipeline,
    render_dialogue_pipeline,
)
from ..db.models import ModelRecord, VoiceProfile, VoiceSample
from ..hf.downloader import install_hf_model_job
from ..hf.inspector import inspect_repo_sync
from ..media.audio_ops import (
    format_segments_as_srt,
    format_segments_as_vtt,
    normalize_voice_sample,
)


def create_mcp_server(app_getter: Callable[[], FastAPI]) -> MCPServer:
    """Create the MCPServer instance wired to the shared FastAPI orchestrator state."""
    mcp = MCPServer("Voice Studio")

    @mcp.tool()
    async def list_models() -> dict[str, Any]:
        """List all installed TTS/STT models and currently loaded RAM/VRAM pool slots."""
        state = app_getter().state
        pool_status = state.pool.status()
        loaded_ids = {slot["model_id"] for slot in pool_status["slots"].values()}
        async with state.db.session_factory() as session:
            rows = (
                await session.execute(select(ModelRecord).order_by(ModelRecord.created_at.desc()))
            ).scalars().all()
        return {
            "models": [
                {
                    "id": m.id,
                    "hf_repo_id": m.hf_repo_id,
                    "task_type": m.task_type,
                    "driver_id": m.driver_id,
                    "loaded": m.id in loaded_ids,
                }
                for m in rows
            ],
            "pool": pool_status,
        }

    @mcp.tool()
    async def inspect_hf_model(repo_id: str) -> dict[str, Any]:
        """Inspect a Hugging Face repo for compatibility, size estimate, and security status."""
        state = app_getter().state
        res = await asyncio.to_thread(
            inspect_repo_sync,
            repo_id,
            state.hardware,
            state.settings.hf_token,
        )
        return res.model_dump()

    @mcp.tool()
    async def install_hf_model(
        repo_id: str,
        driver_override: str | None = None,
    ) -> dict[str, Any]:
        """Download and install a safe Hugging Face model (rejects unapproved trust_remote_code)."""
        state = app_getter().state
        inspect_res = await asyncio.to_thread(
            inspect_repo_sync,
            repo_id,
            state.hardware,
            state.settings.hf_token,
        )
        if inspect_res.security.requires_trust_remote_code:
            return {
                "installed": False,
                "error": (
                    "Repository requires trust_remote_code=True; please review Python files and "
                    "approve installation inside the Voice Studio Desktop UI."
                ),
                "python_files": inspect_res.security.python_files,
            }
        job_id, _future = await install_hf_model_job(
            repo_id=repo_id,
            driver_override=driver_override,
            trust_remote_code_approved=False,
            settings=state.settings,
            db=state.db,
            event_bus=state.event_bus,
            hardware=state.hardware,
            queue=state.queue,
        )
        return {"installed": True, "job_id": job_id, "status": "queued"}

    @mcp.tool()
    async def list_voices(
        model_id: str | None = None,
        include_presets: bool = True,
    ) -> dict[str, Any]:
        """List saved cloned voices and built-in preset voices of installed TTS models."""
        state = app_getter().state
        async with state.db.session_factory() as session:
            profiles = (
                await session.execute(select(VoiceProfile).order_by(VoiceProfile.created_at.desc()))
            ).scalars().all()
            samples = (await session.execute(select(VoiceSample))).scalars().all()
        counts: dict[str, int] = {}
        for sample in samples:
            counts[sample.voice_id] = counts.get(sample.voice_id, 0) + 1
        cloned_voices = [
            {
                "id": p.id,
                "voice_id": p.id,
                "type": "cloned",
                "name": p.name,
                "language": p.language,
                "description": p.description,
                "samples_count": counts.get(p.id, 0),
                "model_id": p.default_model_id,
            }
            for p in profiles
        ]
        preset_voices = (
            await collect_installed_preset_voices(state, model_id_or_repo=model_id)
            if include_presets
            else []
        )
        return {
            "voices": [*cloned_voices, *preset_voices],
            "cloned_voices": cloned_voices,
            "preset_voices": preset_voices,
            "cloned_count": len(cloned_voices),
            "preset_count": len(preset_voices),
        }

    @mcp.tool()
    async def clone_voice(
        name: str,
        audio_path: str,
        language: str = "vi",
        transcript: str = "",
        auto_transcribe: bool = False,
    ) -> dict[str, Any]:
        """Create a new Voice Profile from a local reference audio file."""
        state = app_getter().state
        src = Path(audio_path).expanduser().resolve()
        if not src.is_file():
            raise ValueError(f"Audio file not found: {audio_path}")

        async with state.db.session_factory() as session:
            profile = VoiceProfile(name=name.strip(), language=language)
            session.add(profile)
            await session.commit()
            await session.refresh(profile)

        dst_wav = state.settings.voices_dir / f"voice_{profile.id[:8]}_{uuid4().hex[:10]}.wav"
        duration_sec = await asyncio.to_thread(normalize_voice_sample, src, dst_wav)

        final_transcript = transcript.strip()
        if auto_transcribe and not final_transcript:
            stt_res = await run_stt_pipeline(
                state,
                model_id_or_repo=None,
                audio_path=dst_wav,
                language=language,
                priority=0,
            )
            final_transcript = str(stt_res.get("text", "")).strip()

        async with state.db.session_factory() as session:
            sample = VoiceSample(
                voice_id=profile.id,
                audio_path=str(dst_wav),
                transcript=final_transcript,
                duration_sec=duration_sec,
            )
            session.add(sample)
            await session.commit()
            await session.refresh(sample)

        return {
            "voice_id": profile.id,
            "name": profile.name,
            "sample_id": sample.id,
            "duration_sec": duration_sec,
            "transcript": final_transcript,
        }

    @mcp.tool()
    async def speak_text(
        text: str,
        model_id: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize text ([pause Xs]/emotion tags) using cloned voices or preset:<id> / preset names."""
        return await run_tts_pipeline(
            app_getter().state,
            model_id_or_repo=model_id,
            text=text,
            voice_id_or_name=voice,
            speed=speed,
            language=language,
            priority=1,
        )

    @mcp.tool()
    async def transcribe_audio(
        audio_path: str,
        model_id: str | None = None,
        language: str | None = None,
        response_format: str = "json",
    ) -> dict[str, Any]:
        """Transcribe a local audio file into text, SRT, or WebVTT."""
        src = Path(audio_path).expanduser().resolve()
        if not src.is_file():
            raise ValueError(f"Audio file not found: {audio_path}")

        res = await run_stt_pipeline(
            app_getter().state,
            model_id_or_repo=model_id,
            audio_path=src,
            language=language,
            priority=0,
        )
        fmt = response_format.lower().strip()
        segments = list(res.get("segments") or [])
        if fmt == "srt":
            return {"srt": format_segments_as_srt(segments), "text": res.get("text", "")}
        if fmt == "vtt":
            return {"vtt": format_segments_as_vtt(segments), "text": res.get("text", "")}
        return res

    @mcp.tool()
    async def render_dialogue(
        lines: list[dict[str, Any]],
        default_model_id: str | None = None,
        pause_between_sec: float = 0.35,
        output_format: str = "wav",
    ) -> dict[str, Any]:
        """Synthesize multi-speaker podcast dialogue from a list of speaker turns."""
        parsed = [DialogueLine.model_validate(item) for item in lines]
        fmt = output_format if output_format in {"wav", "mp3", "flac"} else "wav"
        return await render_dialogue_pipeline(
            app_getter().state,
            lines=parsed,
            default_model_id=default_model_id,
            pause_between_sec=pause_between_sec,
            output_format=fmt,  # type: ignore[arg-type]
        )

    @mcp.tool()
    async def dub_srt(
        srt_text: str,
        default_model_id: str | None = None,
        default_voice_id: str | None = None,
        time_stretch: bool = True,
        output_format: str = "wav",
    ) -> dict[str, Any]:
        """Synthesize timestamp-synced dubbing audio from .srt subtitle content."""
        fmt = output_format if output_format in {"wav", "mp3", "flac"} else "wav"
        return await dub_srt_pipeline(
            app_getter().state,
            srt_text=srt_text,
            default_model_id=default_model_id,
            default_voice_id=default_voice_id,
            time_stretch=time_stretch,
            output_format=fmt,  # type: ignore[arg-type]
        )

    @mcp.tool()
    async def export_audiobook(
        title: str,
        chapters: list[dict[str, Any]],
        author: str = "Voice Studio",
        default_model_id: str | None = None,
        default_voice_id: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize chapters and export a chaptered .m4b audiobook."""
        parsed = [AudiobookChapter.model_validate(c) for c in chapters]
        return await export_audiobook_pipeline(
            app_getter().state,
            title=title,
            author=author,
            chapters=parsed,
            default_model_id=default_model_id,
            default_voice_id=default_voice_id,
        )

    @mcp.tool()
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Get status and progress of an active or completed job."""
        job = app_getter().state.queue.get_job(job_id)
        if job is None:
            return {"found": False, "job_id": job_id}
        return {"found": True, **job.to_dict()}

    @mcp.tool()
    async def get_system_status() -> dict[str, Any]:
        """Return host hardware, active pool slots, and queue summary."""
        state = app_getter().state
        return {
            "status": "ok",
            "hardware": state.hardware.model_dump(),
            "pool": state.pool.status(),
            "jobs_count": len(state.queue.list_jobs()),
        }

    return mcp


def build_mcp_asgi_app(mcp: MCPServer):  # type: ignore[no-untyped-def]
    """Build stateless Streamable HTTP ASGI sub-app (our SecurityMiddleware guards Host/Origin)."""
    return mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
