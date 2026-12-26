"""Tests for OpenAI-compatible audio endpoints and Streamable HTTP MCP tools."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.models import ModelRecord
from app.hf.inspector import HFInspectResult, HFSecurityReport
from app.main import create_app

MOCK_BOTH_ADAPTER = '''
from pathlib import Path
import struct
import wave
from voice_studio_sdk import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
)

class Adapter(BaseTTSAdapter, BaseSTTAdapter):
    def load(self, model_dir: str, device: str, config: dict) -> None:
        self._dir = model_dir

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        sr = 24000
        frames = struct.pack("<" + "h" * 2400, *([500] * 2400))
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(frames)
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=0.1)

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        return TranscriptionResult(
            text="Xin chào Voice Studio",
            language=req.language or "vi",
            segments=[{"start": 0.0, "end": 1.2, "text": "Xin chào Voice Studio"}],
        )

    def unload(self) -> None:
        pass
'''


def _parse_mcp_response(content_type: str, text: str) -> dict[str, object]:
    if "text/event-stream" in content_type or text.lstrip().startswith(("event:", "data:")):
        for line in text.splitlines():
            if line.startswith("data:"):
                return dict(json.loads(line[5:].strip()))
    return dict(json.loads(text))


@pytest.mark.asyncio
async def test_openai_speech_and_transcriptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drivers_dir = tmp_path / "drivers"
    mock_driver = drivers_dir / "mock_both"
    mock_driver.mkdir(parents=True)
    (mock_driver / "manifest.yaml").write_text(
        "id: mock-both\nname: Mock Both\ntask: both\npython: '3.12'\n",
        encoding="utf-8",
    )
    (mock_driver / "adapter.py").write_text(MOCK_BOTH_ADAPTER, encoding="utf-8")

    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        drivers_dir=drivers_dir,
    )
    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)

        async with app.state.db.session_factory() as session:
            tts_model = ModelRecord(
                hf_repo_id="mock/tts-demo",
                task_type="tts",
                driver_id="mock-both",
                local_path=str(tmp_path),
            )
            stt_model = ModelRecord(
                hf_repo_id="mock/stt-demo",
                task_type="stt",
                driver_id="mock-both",
                local_path=str(tmp_path),
            )
            session.add_all([tts_model, stt_model])
            await session.commit()

        # GET /v1/models
        models_res = await client.get("/v1/models")
        assert models_res.status_code == 200
        assert len(models_res.json()["data"]) == 2

        # POST /v1/audio/speech (WAV)
        wav_res = await client.post(
            "/v1/audio/speech",
            json={
                "model": "mock/tts-demo",
                "input": "Xin chào! [nghỉ 0.1s] Test xong.",
                "response_format": "wav",
            },
        )
        assert wav_res.status_code == 200
        assert wav_res.headers["content-type"].startswith("audio/wav")
        assert wav_res.content[:4] == b"RIFF"

        # save_history=False leaves no file behind
        outputs_dir = app.state.settings.outputs_dir
        files_before = set(outputs_dir.iterdir())
        unsaved_res = await client.post(
            "/v1/audio/speech",
            json={
                "model": "mock/tts-demo",
                "input": "Xin chào",
                "response_format": "wav",
                "save_history": False,
            },
        )
        assert unsaved_res.status_code == 200
        assert unsaved_res.content[:4] == b"RIFF"
        assert set(outputs_dir.iterdir()) == files_before

        # POST /v1/audio/speech (MP3 when ffmpeg is available)
        if shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").is_file():
            mp3_res = await client.post(
                "/v1/audio/speech",
                json={
                    "model": "mock/tts-demo",
                    "input": "Hello MP3",
                    "response_format": "mp3",
                },
            )
            assert mp3_res.status_code == 200
            assert mp3_res.headers["content-type"].startswith("audio/mpeg")
            assert len(mp3_res.content) > 100

        # POST /v1/audio/transcriptions (JSON + SRT)
        stt_json = await client.post(
            "/v1/audio/transcriptions",
            data={"model": "mock/stt-demo", "response_format": "json"},
            files={"file": ("test.wav", wav_res.content, "audio/wav")},
        )
        assert stt_json.status_code == 200
        assert stt_json.json()["text"] == "Xin chào Voice Studio"

        stt_srt = await client.post(
            "/v1/audio/transcriptions",
            data={"model": "mock/stt-demo", "response_format": "srt"},
            files={"file": ("test.wav", wav_res.content, "audio/wav")},
        )
        assert stt_srt.status_code == 200
        assert "00:00:00,000 --> 00:00:01,200" in stt_srt.text


@pytest.mark.asyncio
async def test_mcp_streamable_http_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        init_res = await client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert init_res.status_code == 200
        init_body = _parse_mcp_response(init_res.headers.get("content-type", ""), init_res.text)
        assert "result" in init_body

        tools_res = await client.post(
            "/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert tools_res.status_code == 200
        tools_body = _parse_mcp_response(tools_res.headers.get("content-type", ""), tools_res.text)
        tool_names = {t["name"] for t in tools_body["result"]["tools"]}  # type: ignore[index]
        assert {"list_models", "speak_text", "clone_voice", "transcribe_audio", "install_hf_model"} <= tool_names

        # Call get_system_status via MCP
        status_res = await client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_system_status", "arguments": {}},
            },
        )
        assert status_res.status_code == 200
        status_body = _parse_mcp_response(status_res.headers.get("content-type", ""), status_res.text)
        assert not status_body["result"].get("isError", False)  # type: ignore[union-attr]

        # Ensure install_hf_model blocks trust_remote_code repos via MCP
        remote_inspect = HFInspectResult(
            repo_id="unsafe/remote-tts",
            revision_sha="deadbeef",
            task_type="tts",
            recommended_driver="transformers",
            supported_drivers=["transformers"],
            estimated_disk_bytes=1000,
            estimated_ram_bytes=2000,
            files_count=2,
            security=HFSecurityReport(
                badge="requires_remote_code",
                requires_trust_remote_code=True,
                python_files=["modeling.py"],
                summary="Requires remote code",
            ),
        )
        monkeypatch.setattr("app.mcp.server.inspect_repo_sync", lambda *a, **kw: remote_inspect)

        install_res = await client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "install_hf_model",
                    "arguments": {"repo_id": "unsafe/remote-tts"},
                },
            },
        )
        assert install_res.status_code == 200
        install_body = _parse_mcp_response(install_res.headers.get("content-type", ""), install_res.text)
        content_text = install_body["result"]["content"][0]["text"]  # type: ignore[index]
        assert "trust_remote_code" in content_text
