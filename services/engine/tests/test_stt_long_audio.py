"""Tests for OOM-safe long-audio STT chunking, streaming uploads, progress, and local path API."""

from __future__ import annotations

import asyncio
import copy
import itertools
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.core.inference import run_stt_pipeline
from app.db.models import ModelRecord
from app.main import create_app
from app.media.audio_ops import get_wav_duration_sec, plan_stt_chunks, slice_pcm16_wav_chunk


def _write_pcm16_16k_wav(path: Path, duration_sec: float) -> None:
    sr = 16000
    n_frames = round(duration_sec * sr)
    frames = struct.pack("<" + "h" * n_frames, *([120] * n_frames))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)


def test_plan_stt_chunks_silence_aware_and_fallback() -> None:
    # Short audio stays as a single chunk
    assert plan_stt_chunks(120.0, [40.0, 90.0], target_chunk_sec=180.0) == [(0.0, 120.0)]

    # Long audio selects silence midpoints nearest to each 180s ideal cut
    silences = [176.5, 189.0, 358.2, 541.8, 560.0]
    chunks = plan_stt_chunks(600.0, silences, target_chunk_sec=180.0)
    assert chunks[0] == (0.0, 176.5)
    assert chunks[1] == (176.5, 358.2)
    assert chunks[2][0] == 358.2
    assert chunks[-1][1] == 600.0
    for (s1, e1), (s2, _e2) in itertools.pairwise(chunks):
        assert e1 == s2

    # Long audio without silence falls back cleanly to max_chunk_sec
    no_silence = plan_stt_chunks(500.0, [], target_chunk_sec=180.0, max_chunk_sec=200.0)
    assert no_silence == [(0.0, 200.0), (200.0, 400.0), (400.0, 500.0)]


def test_slice_pcm16_wav_chunk_exact_frames(tmp_path: Path) -> None:
    src = tmp_path / "full.wav"
    dst = tmp_path / "slice.wav"
    _write_pcm16_16k_wav(src, duration_sec=6.0)

    slice_pcm16_wav_chunk(src, dst, start_sec=1.5, end_sec=4.0)
    with wave.open(str(dst), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 40000
    assert get_wav_duration_sec(dst) == pytest.approx(2.5, abs=0.001)


@pytest.mark.asyncio
async def test_stt_long_audio_chunked_timestamps_progress_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    events_log: list[tuple[str, dict[str, Any]]] = []

    async with app.router.lifespan_context(app):
        orig_publish = app.state.event_bus.publish

        def _capture_publish(event_type: str, payload: dict[str, Any]) -> None:
            events_log.append((event_type, copy.deepcopy(payload)))
            orig_publish(event_type, payload)

        monkeypatch.setattr(app.state.event_bus, "publish", _capture_publish)

        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="stt_long_1",
                    hf_repo_id="Systran/faster-whisper-small",
                    revision_sha="main",
                    task_type="stt",
                    driver_id="faster-whisper",
                    local_path=str(tmp_path),
                    size_bytes=128,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        call_count = 0

        class _FakeChunkedSttWorker:
            async def call(self, method: str, params: dict[str, Any], timeout: float = 300.0):
                nonlocal call_count
                assert method == "transcribe"
                call_count += 1
                idx = call_count
                return {
                    "text": f"chunk {idx}",
                    "language": "en",
                    "segments": [{"start": 0.1, "end": 1.2, "text": f"chunk {idx}"}],
                }

        async def _fake_ensure_env(*_args: Any, **_kwargs: Any) -> Path:
            return Path(sys.executable)

        async def _fake_acquire(*_args: Any, **_kwargs: Any) -> _FakeChunkedSttWorker:
            return _FakeChunkedSttWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)
        monkeypatch.setattr("app.core.inference.detect_silence_midpoints", lambda _p: [2.0, 4.0])

        wav_path = tmp_path / "long_5s.wav"
        _write_pcm16_16k_wav(wav_path, duration_sec=5.0)

        res = await run_stt_pipeline(
            app.state,
            model_id_or_repo="stt_long_1",
            audio_path=wav_path,
            language="en",
            task="transcribe",
            priority=1,
            chunk_target_sec=2.0,
        )

        assert res["chunks_count"] == 3
        assert res["text"] == "chunk 1 chunk 2 chunk 3"
        segs = res["segments"]
        assert len(segs) == 3
        assert segs[0]["start"] == pytest.approx(0.1, abs=0.01)
        assert segs[1]["start"] == pytest.approx(2.1, abs=0.01)
        assert segs[2]["start"] == pytest.approx(4.1, abs=0.01)

        stages = [
            payload.get("meta", {}).get("stage")
            for ev_type, payload in events_log
            if ev_type == "job.status" and payload.get("job_type") == "stt_transcribe"
        ]
        assert "extracting" in stages
        assert "transcribing" in stages
        assert not list(cfg.outputs_dir.glob(".stt_chunk_*.wav"))

        # Test mid-run cancellation cleans up temp chunks and raises CancelledError
        cancel_calls = 0

        class _CancellingSttWorker:
            async def call(self, method: str, params: dict[str, Any], timeout: float = 300.0):
                nonlocal cancel_calls
                cancel_calls += 1
                if cancel_calls == 1:
                    active = [
                        j
                        for j in app.state.queue.list_jobs()
                        if j["status"] == "running" and j["job_type"] == "stt_transcribe"
                    ]
                    assert active
                    app.state.queue.cancel(active[0]["id"])
                return {
                    "text": "first part",
                    "language": "en",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "first part"}],
                }

        async def _fake_cancel_acquire(*_args: Any, **_kwargs: Any) -> _CancellingSttWorker:
            return _CancellingSttWorker()

        monkeypatch.setattr(app.state.pool, "acquire", _fake_cancel_acquire)
        with pytest.raises(asyncio.CancelledError):
            await run_stt_pipeline(
                app.state,
                model_id_or_repo="stt_long_1",
                audio_path=wav_path,
                language="en",
                task="transcribe",
                priority=1,
                chunk_target_sec=2.0,
            )
        assert cancel_calls == 1
        assert not list(cfg.outputs_dir.glob(".stt_chunk_*.wav"))


@pytest.mark.asyncio
async def test_stt_transcribe_path_security_and_streaming_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="stt_path_1",
                    hf_repo_id="Systran/faster-whisper-small",
                    revision_sha="main",
                    task_type="stt",
                    driver_id="faster-whisper",
                    local_path=str(tmp_path),
                    size_bytes=128,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        class _FakePathWorker:
            async def call(self, method: str, params: dict[str, Any], timeout: float = 300.0):
                return {
                    "text": "Local path ok",
                    "language": "en",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "Local path ok"}],
                }

        async def _fake_ensure_env(*_args: Any, **_kwargs: Any) -> Path:
            return Path(sys.executable)

        async def _fake_acquire(*_args: Any, **_kwargs: Any) -> _FakePathWorker:
            return _FakePathWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        media_wav = tmp_path / "lecture.wav"
        _write_pcm16_16k_wav(media_wav, duration_sec=0.5)
        bad_txt = tmp_path / "notes.txt"
        bad_txt.write_text("not audio", encoding="utf-8")

        # Non-loopback client is rejected with 403
        lan_transport = ASGITransport(app=app, client=("192.168.1.50", 51234))
        async with AsyncClient(transport=lan_transport, base_url="http://127.0.0.1") as lan_client:
            denied = await lan_client.post(
                "/api/v1/stt/transcribe-path",
                json={"file_path": str(media_wav), "model_id": "stt_path_1"},
            )
            assert denied.status_code == 403

        local_transport = ASGITransport(app=app, client=("127.0.0.1", 51235))
        async with AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as client:
            # Disallowed extension returns 400
            bad_ext = await client.post(
                "/api/v1/stt/transcribe-path",
                json={"file_path": str(bad_txt), "model_id": "stt_path_1"},
            )
            assert bad_ext.status_code == 400

            # Localhost transcribe-path succeeds and keeps original file intact
            ok = await client.post(
                "/api/v1/stt/transcribe-path",
                json={"file_path": str(media_wav), "model_id": "stt_path_1", "task": "transcribe"},
            )
            assert ok.status_code == 200
            assert ok.json()["text"] == "Local path ok"
            assert media_wav.is_file()

            # Streaming upload endpoint works and cleans up temp upload
            with media_wav.open("rb") as fh:
                up = await client.post(
                    "/api/v1/stt/transcribe",
                    data={"model_id": "stt_path_1", "task": "transcribe"},
                    files={"file": ("lecture.wav", fh, "audio/wav")},
                )
            assert up.status_code == 200
            assert up.json()["text"] == "Local path ok"
            assert not list(cfg.outputs_dir.glob("stt_*"))
