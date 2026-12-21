"""Tests for enriched voice metadata, expression_support, GET /api/v1/voices/{id}, MCP get_voice, and preview sample_text."""

from __future__ import annotations

import json
import struct
import sys
import wave
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.models import ModelRecord
from app.main import create_app
from app.media.text_processor import resolve_model_expression_support


def _write_test_wav(path: Path, duration_sec: float = 0.2, sr: int = 24000) -> None:
    frames_count = int(sr * duration_sec)
    frames = struct.pack("<" + "h" * frames_count, *([500] * frames_count))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)


def test_resolve_model_expression_support_matrix_parity() -> None:
    kokoro = resolve_model_expression_support("hexgrad/Kokoro-82M", "kokoro", "tts", False)
    assert kokoro["supports_emotion_tone"] is False
    assert kokoro["supports_style_prompt"] is False
    assert kokoro["style_prompt_mode"] == "none"

    qwen_preset = resolve_model_expression_support(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts", "tts", False
    )
    assert qwen_preset["supports_emotion_tone"] is True
    assert qwen_preset["supports_style_prompt"] is True
    assert qwen_preset["style_prompt_mode"] == "freeform"
    assert len(qwen_preset["emotion_presets"]) == 6  # type: ignore[arg-type]

    qwen_cloned = resolve_model_expression_support(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts", "tts", True
    )
    assert qwen_cloned["supports_emotion_tone"] is False
    assert qwen_cloned["supports_style_prompt"] is False

    omni_default = resolve_model_expression_support("k2-fsa/OmniVoice", "omnivoice", "tts", False)
    assert omni_default["supports_emotion_tone"] is False
    assert omni_default["supports_style_prompt"] is True
    assert omni_default["style_prompt_mode"] == "structured_omnivoice"
    assert omni_default["structured_style_hint"]

    omni_cloned = resolve_model_expression_support("k2-fsa/OmniVoice", "omnivoice", "tts", True)
    assert omni_cloned["supports_style_prompt"] is False


@pytest.mark.asyncio
async def test_voice_api_mcp_enrichment_get_voice_and_preview_sample_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    kokoro_dir = tmp_path / "kokoro"
    (kokoro_dir / "voices").mkdir(parents=True)
    (kokoro_dir / "voices" / "af_heart.safetensors").write_bytes(b"pt")

    qwen_dir = tmp_path / "qwen_cv"
    qwen_dir.mkdir(parents=True)

    vixtts_dir = tmp_path / "vixtts"
    (vixtts_dir / "samples").mkdir(parents=True)
    _write_test_wav(vixtts_dir / "samples" / "nu-nhe-nhang.wav", duration_sec=0.3, sr=24000)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add_all(
                [
                    ModelRecord(
                        id="m_kokoro_cap",
                        hf_repo_id="mlx-community/Kokoro-82M-bf16",
                        revision_sha="main",
                        task_type="tts",
                        driver_id="mlx-audio",
                        local_path=str(kokoro_dir),
                        size_bytes=128,
                        trust_remote_code_approved=False,
                        status="ready",
                    ),
                    ModelRecord(
                        id="m_qwen_cv_cap",
                        hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                        revision_sha="main",
                        task_type="tts",
                        driver_id="qwen3-tts",
                        local_path=str(qwen_dir),
                        size_bytes=128,
                        trust_remote_code_approved=False,
                        status="ready",
                    ),
                    ModelRecord(
                        id="m_vixtts_cap",
                        hf_repo_id="capleaf/viXTTS",
                        revision_sha="main",
                        task_type="tts",
                        driver_id="coqui-tts",
                        local_path=str(vixtts_dir),
                        size_bytes=128,
                        trust_remote_code_approved=False,
                        status="ready",
                    ),
                ]
            )
            await session.commit()

        # Create a cloned voice to verify compatible_models
        created = (
            await client.post(
                "/api/v1/voices",
                json={"name": "My Clone", "language": "en", "description": "Warm narrator"},
            )
        ).json()

        # 1. GET /api/v1/voices includes enriched fields on preset and cloned voices
        voices_res = await client.get("/api/v1/voices")
        assert voices_res.status_code == 200
        voices = voices_res.json()["voices"]
        heart = next(v for v in voices if v.get("preset_voice_id") == "af_heart")
        assert heart["name"] == "Heart"
        assert heart["gender"] == "female"
        assert heart["accent"] == "us"
        assert heart["supported_tags"]["syntax"] == "pause_only"
        assert heart["expression_support"]["supports_emotion_tone"] is False

        vivian = next(v for v in voices if v.get("preset_voice_id") == "Vivian")
        assert len(vivian["supported_tags"]["delivery"]) == 10
        assert vivian["expression_support"]["supports_emotion_tone"] is True

        cloned = next(v for v in voices if v["id"] == created["id"])
        assert "compatible_models" in cloned
        assert isinstance(cloned["compatible_models"], list)
        assert cloned["supported_tags"]

        # 2. GET /v1/audio/voices returns same enriched metadata
        oai_res = await client.get("/v1/audio/voices")
        assert oai_res.status_code == 200
        oai_heart = next(v for v in oai_res.json()["data"] if v.get("preset_voice_id") == "af_heart")
        assert oai_heart["supported_tags"]["syntax"] == "pause_only"
        assert oai_heart["expression_support"]["supports_emotion_tone"] is False

        # 3. GET /api/v1/voices/{voice_id} works by name, preset_voice_id, and UUID
        by_name = await client.get("/api/v1/voices/Heart")
        assert by_name.status_code == 200
        assert by_name.json()["voice"]["preset_voice_id"] == "af_heart"
        assert "usage_hint" in by_name.json()
        assert by_name.json()["delivery_instructions"] == {}

        by_vivian = await client.get("/api/v1/voices/Vivian")
        assert by_vivian.status_code == 200
        assert "[whispering]" in by_vivian.json()["delivery_instructions"]

        by_uuid = await client.get(f"/api/v1/voices/{created['id']}")
        assert by_uuid.status_code == 200
        assert by_uuid.json()["voice"]["id"] == created["id"]

        not_found = await client.get("/api/v1/voices/does-not-exist-xyz")
        assert not_found.status_code == 404

        # 4. GET /api/v1/models/{id}/voices includes top-level and per-voice tags/expression_support
        mv_res = await client.get("/api/v1/models/m_qwen_cv_cap/voices")
        assert mv_res.status_code == 200
        mv_body = mv_res.json()
        assert len(mv_body["supported_tags"]["delivery"]) == 10
        assert mv_body["expression_support"]["supports_emotion_tone"] is True
        assert mv_body["voices"][0]["expression_support"]["supports_emotion_tone"] is True

        # 5. MCP list_voices and get_voice return enriched metadata
        mcp_headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        mcp_list = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_voices", "arguments": {}},
            },
        )
        assert mcp_list.status_code == 200
        mcp_list_raw = mcp_list.text
        if mcp_list_raw.startswith("event:"):
            for line in mcp_list_raw.splitlines():
                if line.startswith("data:"):
                    mcp_list_raw = line[len("data:") :].strip()
                    break
        mcp_list_payload = json.loads(json.loads(mcp_list_raw)["result"]["content"][0]["text"])
        mcp_heart = next(
            v for v in mcp_list_payload["preset_voices"] if v.get("preset_voice_id") == "af_heart"
        )
        assert mcp_heart["gender"] == "female"
        assert mcp_heart["supported_tags"]["syntax"] == "pause_only"
        assert mcp_heart["expression_support"]["supports_emotion_tone"] is False

        mcp_get = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_voice", "arguments": {"voice": "Vivian"}},
            },
        )
        assert mcp_get.status_code == 200
        mcp_get_raw = mcp_get.text
        if mcp_get_raw.startswith("event:"):
            for line in mcp_get_raw.splitlines():
                if line.startswith("data:"):
                    mcp_get_raw = line[len("data:") :].strip()
                    break
        mcp_get_payload = json.loads(json.loads(mcp_get_raw)["result"]["content"][0]["text"])
        assert mcp_get_payload["voice"]["preset_voice_id"] == "Vivian"
        assert "[whispering]" in mcp_get_payload["delivery_instructions"]
        assert "usage_hint" in mcp_get_payload

        # 6. POST /api/v1/models/{id}/voices/preview returns sample_text (None for bundled, text for synthesized/cached)
        bundled_prev = await client.post(
            "/api/v1/models/m_vixtts_cap/voices/preview",
            json={"voice_id": "nu-nhe-nhang", "language": "vi"},
        )
        assert bundled_prev.status_code == 200
        assert bundled_prev.json()["sample_text"] is None

        class _FakeWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                out_path = Path(str(params["output_path"]))
                _write_test_wav(out_path, duration_sec=0.25, sr=24000)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.25}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        synth_prev = await client.post(
            "/api/v1/models/m_kokoro_cap/voices/preview",
            json={"voice_id": "af_heart", "language": "en"},
        )
        assert synth_prev.status_code == 200
        assert synth_prev.json()["sample_text"]
        cached_prev = await client.post(
            "/api/v1/models/m_kokoro_cap/voices/preview",
            json={"voice_id": "af_heart", "language": "en"},
        )
        assert cached_prev.status_code == 200
        assert cached_prev.json()["cached"] is True
        assert cached_prev.json()["sample_text"] == synth_prev.json()["sample_text"]
