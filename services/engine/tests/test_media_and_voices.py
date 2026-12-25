# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Tests for smart text chunking, pause/emotion tags, WAV stitching, Voices, and Adapters."""

from __future__ import annotations

import json
import shutil
import struct
import sys
import wave
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.models import ModelRecord, VoiceSample
from app.main import create_app
from app.media.audio_ops import StreamingWavWriter, stitch_wav_segments
from app.media.text_processor import prepare_speech_segments


def _write_test_wav(path: Path, duration_sec: float = 0.1, sr: int = 16000) -> None:
    frames_count = int(sr * duration_sec)
    frames = struct.pack("<" + "h" * frames_count, *([1000] * frames_count))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)


def test_prepare_speech_segments_tags_and_chunking() -> None:
    text = (
        "Xin chào mọi người! [cười] Hôm nay trời rất đẹp. [nghỉ 0.5s] "
        "Chúng ta cùng kiểm tra tính năng tách câu thông minh [thở dài] và lọc thẻ lạ [unknown]. "
        "Đây là câu thứ ba rất quan trọng để đảm bảo không vượt giới hạn ký tự."
    )
    segs = prepare_speech_segments(text, supported_emotions=["[laugh]"], max_chars=80)
    assert len(segs) >= 3
    # [cười] mapped to [laugh]; [thở dài] and [unknown] stripped cleanly
    assert "[laugh]" in segs[0].text
    assert "[thở dài]" not in " ".join(s.text for s in segs)
    assert "[unknown]" not in " ".join(s.text for s in segs)
    assert any(abs(s.pause_after_sec - 0.5) < 1e-6 for s in segs)
    assert all(len(s.text) <= 80 for s in segs)


def test_prepare_speech_segments_canonical_en_and_driver_mappings() -> None:
    text = "Hello! [pause 0.5s] Great news [laugh] Let's continue [pause 1.0s] Hmm [sigh] Wait [clear throat] Done."

    # VieNeu-TTS expects Vietnamese tags
    vieneu_segs = prepare_speech_segments(
        text, supported_emotions=["[cười]", "[thở dài]", "[hắng giọng]"]
    )
    assert [round(s.pause_after_sec, 2) for s in vieneu_segs] == [0.5, 1.0, 0.0]
    vieneu_joined = " ".join(s.text for s in vieneu_segs)
    assert "[cười]" in vieneu_joined
    assert "[thở dài]" in vieneu_joined
    assert "[hắng giọng]" in vieneu_joined

    # Chatterbox maps [clear throat] -> [cough]
    cb_segs = prepare_speech_segments(
        text, supported_emotions=["[laugh]", "[sigh]", "[chuckle]", "[cough]"]
    )
    cb_joined = " ".join(s.text for s in cb_segs)
    assert "[laugh]" in cb_joined
    assert "[sigh]" in cb_joined
    assert "[cough]" in cb_joined

    # OmniVoice maps [laugh] -> [laughter], keeps [sigh], strips unsupported [clear throat]
    omni_segs = prepare_speech_segments(text, supported_emotions=["[laughter]", "[sigh]"])
    omni_joined = " ".join(s.text for s in omni_segs)
    assert "[laughter]" in omni_joined
    assert "[sigh]" in omni_joined
    assert "[clear throat]" not in omni_joined

    # Fish Speech maps [laugh] -> (laughing), strips unsupported sigh/clear throat
    fish_segs = prepare_speech_segments(
        text, supported_emotions=["(angry)", "(happy)", "(sad)", "(laughing)", "(whispering)"]
    )
    fish_joined = " ".join(s.text for s in fish_segs)
    assert "(laughing)" in fish_joined
    assert "[sigh]" not in fish_joined
    assert "[clear throat]" not in fish_joined

    # Models without emotion tags strip all emotion tags cleanly while keeping pauses
    plain_segs = prepare_speech_segments(text, supported_emotions=[])
    plain_joined = " ".join(s.text for s in plain_segs)
    assert "[laugh]" not in plain_joined
    assert "[sigh]" not in plain_joined
    assert "[clear throat]" not in plain_joined
    assert [round(s.pause_after_sec, 2) for s in plain_segs] == [0.5, 1.0, 0.0]


def test_prepare_speech_segments_sentence_and_newline_pauses() -> None:
    # Single-line text without \n stays intact at default 0.0 / 0.0
    same_line_segs = prepare_speech_segments("Câu một. Câu hai!")
    assert [s.text for s in same_line_segs] == ["Câu một. Câu hai!"]
    assert [round(s.pause_after_sec, 2) for s in same_line_segs] == [0.0]

    # Single \n splits with natural 0.25s pause, blank-line \n\n splits with 0.45s pause
    sample = "Câu một. Câu hai!\nCâu ba?\n\nĐoạn mới."
    default_newline_segs = prepare_speech_segments(sample)
    assert [s.text for s in default_newline_segs] == [
        "Câu một. Câu hai!",
        "Câu ba?",
        "Đoạn mới.",
    ]
    assert [round(s.pause_after_sec, 2) for s in default_newline_segs] == [0.25, 0.45, 0.0]

    # Custom sentence (0.35s) and newline (0.8s) sliders override defaults
    paused_segs = prepare_speech_segments(
        "Câu một. Câu hai!\nCâu ba?",
        sentence_pause_sec=0.35,
        newline_pause_sec=0.8,
    )
    assert [s.text for s in paused_segs] == ["Câu một.", "Câu hai!", "Câu ba?"]
    assert [round(s.pause_after_sec, 2) for s in paused_segs] == [0.35, 0.8, 0.0]

    # Explicit [nghỉ Xs] tag overrides automatic newline/sentence pauses cleanly without doubling
    explicit_segs = prepare_speech_segments(
        "Câu một.\n[nghỉ 1.5s]\nCâu hai. Câu ba.",
        sentence_pause_sec=0.3,
        newline_pause_sec=0.7,
    )
    assert [s.text for s in explicit_segs] == ["Câu một.", "Câu hai.", "Câu ba."]
    assert [round(s.pause_after_sec, 2) for s in explicit_segs] == [1.5, 0.3, 0.0]

    # Only newline pause active keeps same-line sentences grouped together
    nl_only_segs = prepare_speech_segments(
        "Câu một. Câu hai!\nCâu ba?",
        sentence_pause_sec=0.0,
        newline_pause_sec=0.6,
    )
    assert [s.text for s in nl_only_segs] == ["Câu một. Câu hai!", "Câu ba?"]
    assert [round(s.pause_after_sec, 2) for s in nl_only_segs] == [0.6, 0.0]


def test_smart_chunking_clause_split_and_anti_orphan() -> None:
    # Long single sentence should prefer breaking at comma/colon boundaries
    long_sentence = (
        "Hôm nay trời rất đẹp, gió thổi nhẹ qua từng hàng cây xanh: "
        "mọi người đều cảm thấy thư thái, nhẹ nhàng và tràn đầy năng lượng tích cực."
    )
    clause_segs = prepare_speech_segments(long_sentence, max_chars=90)
    assert len(clause_segs) == 2
    assert all(len(s.text) <= 90 for s in clause_segs)
    assert clause_segs[0].text.endswith((",", ":"))

    # Naive split on a ~92-char two-sentence text at max_chars=80 would leave a tiny trailing word
    near_limit = (
        "Đây là đoạn văn bản mẫu khá dài để kiểm tra khả năng cân bằng câu khi bị tràn. Kết thúc."
    )
    balanced_segs = prepare_speech_segments(near_limit, max_chars=80)
    assert len(balanced_segs) == 2
    assert all(len(s.text) <= 80 for s in balanced_segs)
    assert len(balanced_segs[-1].text) >= 24


def test_stitch_wav_segments_with_pause(tmp_path: Path) -> None:
    w1 = tmp_path / "c1.wav"
    w2 = tmp_path / "c2.wav"
    _write_test_wav(w1, duration_sec=0.1, sr=16000)
    _write_test_wav(w2, duration_sec=0.1, sr=16000)

    out = tmp_path / "merged.wav"
    sr, dur = stitch_wav_segments([(w1, 0.25), (w2, 0.0)], out)
    assert sr == 16000
    assert abs(dur - 0.45) < 0.02
    assert out.is_file()


def test_streaming_wav_writer_matches_expected_duration_and_crossfade(tmp_path: Path) -> None:
    w1 = tmp_path / "s1.wav"
    w2 = tmp_path / "s2.wav"
    w3 = tmp_path / "s3.wav"
    _write_test_wav(w1, duration_sec=0.1, sr=16000)
    _write_test_wav(w2, duration_sec=0.1, sr=16000)
    _write_test_wav(w3, duration_sec=0.1, sr=16000)

    out = tmp_path / "streamed.wav"
    with StreamingWavWriter(out, crossfade_ms=15) as writer:
        # s1 -> s2 crossfades (no pause), then 0.2s pause before s3
        writer.append_wav(w1, pause_sec=0.0)
        writer.append_wav(w2, pause_sec=0.2)
        writer.append_wav(w3, pause_sec=0.05)

    assert writer.sample_rate == 16000
    expected_dur = 0.1 + 0.1 - 0.015 + 0.2 + 0.1 + 0.05
    assert abs(writer.duration_sec - expected_dur) < 0.01
    with wave.open(str(out), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        actual_dur = wf.getnframes() / 16000.0
        assert abs(actual_dur - expected_dur) < 0.01


@pytest.mark.asyncio
async def test_voice_crud_sample_upload_and_adapter_security(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    sample_wav = tmp_path / "ref.wav"
    _write_test_wav(sample_wav, duration_sec=0.2, sr=24000)

    example_adapter = Path(__file__).resolve().parents[3] / "packages" / "adapter-sdk" / "examples" / "hello_tts"
    staged_adapter = tmp_path / "hello_tts"
    shutil.copytree(example_adapter, staged_adapter)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        # Create voice profile
        create_res = await client.post(
            "/api/v1/voices",
            json={"name": "Minh Anh", "language": "vi", "description": "News anchor"},
        )
        assert create_res.status_code == 200
        voice_id = create_res.json()["id"]

        # Upload sample
        upload_res = await client.post(
            f"/api/v1/voices/{voice_id}/samples",
            data={"transcript": "Xin chào", "auto_transcribe": "false"},
            files={"file": ("ref.wav", sample_wav.read_bytes(), "audio/wav")},
        )
        assert upload_res.status_code == 200
        assert upload_res.json()["transcript"] == "Xin chào"

        # List voices includes uploaded sample
        list_res = await client.get("/api/v1/voices")
        assert len(list_res.json()["voices"]) == 1
        assert len(list_res.json()["voices"][0]["samples"]) == 1

        # Adapter import rejects unapproved
        denied = await client.post(
            "/api/v1/adapters/import",
            json={"source_dir": str(staged_adapter), "approved": False},
        )
        assert denied.status_code == 400

        # Adapter import succeeds when approved
        ok = await client.post(
            "/api/v1/adapters/import",
            json={"source_dir": str(staged_adapter), "approved": True},
        )
        assert ok.status_code == 200
        assert ok.json()["id"] == "hello-tts-example"

        # Cannot delete built-in driver
        builtin_del = await client.delete("/api/v1/adapters/transformers")
        assert builtin_del.status_code == 400


@pytest.mark.asyncio
async def test_voice_clone_trim_clean_sample_crud_and_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from app.db.models import ModelRecord

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    long_wav = tmp_path / "long_speech.wav"
    _write_test_wav(long_wav, duration_sec=1.5, sr=24000)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        voice_res = await client.post(
            "/api/v1/voices",
            json={"name": "Clone Tester", "language": "vi"},
        )
        assert voice_res.status_code == 200
        voice_id = voice_res.json()["id"]

        # Preview before uploading any sample returns 400
        empty_preview = await client.post(
            f"/api/v1/voices/{voice_id}/preview",
            json={"text": "Xin chào"},
        )
        assert empty_preview.status_code == 400

        # Upload sample with Start-End trim and clean_audio enabled
        up_res = await client.post(
            f"/api/v1/voices/{voice_id}/samples",
            data={
                "transcript": "",
                "auto_transcribe": "false",
                "trim_start_sec": "0.2",
                "trim_end_sec": "0.8",
                "clean_audio": "true",
            },
            files={"file": ("long_speech.wav", long_wav.read_bytes(), "audio/wav")},
        )
        assert up_res.status_code == 200
        sample = up_res.json()
        sample_id = sample["id"]
        assert 0.45 <= sample["duration_sec"] <= 0.75

        # Update sample transcript manually
        patch_res = await client.patch(
            f"/api/v1/voices/{voice_id}/samples/{sample_id}",
            json={"transcript": "Xin chào đây là giọng mẫu."},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["transcript"] == "Xin chào đây là giọng mẫu."

        # Register mock TTS model and test inline preview (must not add GenerationRecord)
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_clone_tts",
                    hf_repo_id="mock/tts",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="vieneu-tts",
                    local_path=str(tmp_path),
                    size_bytes=128,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        captured_samples: list[object] = []

        class _FakeWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                captured_samples.append(params.get("voice_sample_path"))
                out_path = Path(str(params["output_path"]))
                _write_test_wav(out_path, duration_sec=0.2, sr=24000)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.2}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        prev_res = await client.post(
            f"/api/v1/voices/{voice_id}/preview",
            json={"text": "Thử giọng nhân bản", "model_id": "m_clone_tts"},
        )
        assert prev_res.status_code == 200
        assert prev_res.json()["audio_url"].startswith("/api/v1/outputs/")
        assert len(captured_samples) == 1 and str(captured_samples[0]).endswith(".wav")

        # Confirm preview did NOT pollute generation history
        hist_res = await client.get("/api/v1/generations")
        assert hist_res.status_code == 200
        assert hist_res.json()["generations"] == []

        # Delete single sample leaves profile intact and unlinks WAV file
        saved_wav = cfg.voices_dir / sample["filename"]
        assert saved_wav.is_file()
        del_res = await client.delete(f"/api/v1/voices/{voice_id}/samples/{sample_id}")
        assert del_res.status_code == 200
        assert not saved_wav.exists()
        voices_after = await client.get("/api/v1/voices")
        assert voices_after.json()["voices"][0]["samples"] == []


@pytest.mark.asyncio
async def test_stt_transcribe_returns_srt_vtt_and_validates_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_stt_1",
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

        seen_calls: list[dict[str, object]] = []

        class _FakeSttWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                seen_calls.append({"method": method, "params": params})
                if params.get("task") == "translate":
                    return {
                        "text": "Hello world",
                        "language": "en",
                        "segments": [],
                    }
                return {
                    "text": "Xin chao Voice Studio",
                    "language": "vi",
                    "segments": [{"start": 0.0, "end": 2.25, "text": "Xin chao Voice Studio"}],
                }

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeSttWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        wav_path = tmp_path / "clip.wav"
        _write_test_wav(wav_path, duration_sec=0.25, sr=16000)

        with wav_path.open("rb") as fh:
            res = await client.post(
                "/api/v1/stt/transcribe",
                data={"model_id": "m_stt_1", "language": "auto", "task": "transcribe"},
                files={"file": ("clip.wav", fh, "audio/wav")},
            )
        assert res.status_code == 200
        body = res.json()
        assert body["text"] == "Xin chao Voice Studio"
        assert "00:00:00,000 --> 00:00:02,250" in body["srt"]
        assert "WEBVTT" in body["vtt"]
        assert seen_calls[-1]["params"]["language"] is None

        # Fallback segment when worker omits timestamps
        with wav_path.open("rb") as fh:
            tr_res = await client.post(
                "/api/v1/stt/transcribe",
                data={"model_id": "m_stt_1", "task": "translate"},
                files={"file": ("clip.wav", fh, "audio/wav")},
            )
        assert tr_res.status_code == 200
        tr_body = tr_res.json()
        assert len(tr_body["segments"]) == 1
        assert "Hello world" in tr_body["srt"]

        # Reject invalid task
        with wav_path.open("rb") as fh:
            bad_res = await client.post(
                "/api/v1/stt/transcribe",
                data={"task": "invalid"},
                files={"file": ("clip.wav", fh, "audio/wav")},
            )
        assert bad_res.status_code == 400


@pytest.mark.asyncio
async def test_voice_design_preview_bake_save_and_locked_sample_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_design_tts",
                    hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="qwen3-tts",
                    local_path=str(tmp_path),
                    size_bytes=256,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        worker_calls: list[dict[str, object]] = []

        class _FakeDesignWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                worker_calls.append({"method": method, "params": params})
                out_path = Path(str(params["output_path"]))
                _write_test_wav(out_path, duration_sec=0.6, sr=24000)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.6}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeDesignWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        # 1. Generate Voice Design preview take (must forward voice_design_prompt and leave library/history empty)
        prev_res = await client.post(
            "/api/v1/voices/design/preview",
            json={
                "model_id": "m_design_tts",
                "design_prompt": "Warm calm male narrator in his 30s",
                "preview_text": "Hello! This is a designed voice test.",
                "language": "en",
                "speed": 1.0,
            },
        )
        assert prev_res.status_code == 200
        prev_body = prev_res.json()
        preview_id = prev_body["preview_id"]
        assert prev_body["audio_url"] == f"/api/v1/voices/design/previews/{preview_id}"
        assert worker_calls[-1]["params"]["extra_params"] == {
            "voice_design_prompt": "Warm calm male narrator in his 30s"
        }

        voices_before = await client.get("/api/v1/voices")
        assert voices_before.json()["voices"] == []
        hist_before = await client.get("/api/v1/generations")
        assert hist_before.json()["generations"] == []

        # 2. Fetch temporary preview WAV and reject traversal/invalid IDs
        wav_res = await client.get(prev_body["audio_url"])
        assert wav_res.status_code == 200
        assert wav_res.headers["content-type"].startswith("audio/wav")

        bad_prev = await client.get("/api/v1/voices/design/previews/..%2Fsecret")
        assert bad_prev.status_code in (400, 404)

        # 3. Bake & save chosen preview into permanent VoiceProfile + VoiceSample
        save_res = await client.post(
            "/api/v1/voices/design/save",
            json={
                "name": "Morgan Narrator",
                "preview_id": preview_id,
                "design_prompt": "Warm calm male narrator in his 30s",
                "preview_text": "Hello! This is a designed voice test.",
                "language": "en",
                "description": "Audiobook narrator",
                "clean_audio": False,
                "tags": ["gender:male", "age:adult", "timbre:warm", "style:story"],
            },
        )
        assert save_res.status_code == 200
        saved = save_res.json()
        assert saved["name"] == "Morgan Narrator"
        assert saved["design_prompt"] == "Warm calm male narrator in his 30s"
        assert saved["tags"] == ["designed", "gender:male", "age:adult", "timbre:warm", "style:story"]
        assert len(saved["samples"]) == 1
        assert saved["samples"][0]["transcript"] == "Hello! This is a designed voice test."
        assert (cfg.voices_dir / saved["samples"][0]["filename"]).is_file()
        assert not (cfg.outputs_dir / ".design_previews" / f"design_{preview_id}.wav").exists()

        # 4. Subsequent synthesis with saved baked voice clones from sample without re-sending design_prompt
        gen_res = await client.post(
            "/api/v1/tts/generate",
            json={
                "model_id": "m_design_tts",
                "text": "Chapter one begins here.",
                "voice_id": saved["id"],
                "language": "en",
            },
        )
        assert gen_res.status_code == 200
        last_params = worker_calls[-1]["params"]
        assert str(last_params["voice_sample_path"]).endswith(".wav")
        assert "voice_design_prompt" not in last_params["extra_params"]  # type: ignore[operator]


def test_normalize_model_voice_across_drivers(tmp_path: Path) -> None:
    from app.core.model_voices import normalize_model_voice

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()

    kokoro_rec = ModelRecord(
        id="m_kokoro",
        hf_repo_id="mlx-community/Kokoro-82M-bf16",
        revision_sha="main",
        task_type="tts",
        driver_id="mlx-audio",
        local_path=str(tmp_path),
        size_bytes=100,
        status="ready",
    )
    k_voice = normalize_model_voice(
        {"id": "af_heart", "name": "af_heart", "description": "Warm expressive US English", "is_default": True},
        record=kokoro_rec,
        settings=cfg,
    )
    assert k_voice["id"] == "af_heart"
    assert k_voice["name"] == "Heart"
    assert k_voice["gender"] == "female"
    assert k_voice["language"] == "en"
    assert k_voice["accent"] == "us"
    assert k_voice["style"] == "calm"

    vieneu_rec = ModelRecord(
        id="m_vieneu",
        hf_repo_id="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
        revision_sha="main",
        task_type="tts",
        driver_id="vieneu-tts",
        local_path=str(tmp_path),
        size_bytes=100,
        status="ready",
    )
    v_male = normalize_model_voice(
        {"id": "Binh", "name": "Binh (nam miền Bắc)", "description": "⭐ Binh — Nam miền Bắc, ấm áp", "language": "vi"},
        record=vieneu_rec,
        settings=cfg,
    )
    assert v_male["id"] == "Binh"
    assert v_male["name"] == "Bình"
    assert v_male["gender"] == "male"
    assert v_male["accent"] == "north"
    assert v_male["style"] == "calm"

    # Regression check: "Nữ miền Nam" must stay female with south accent (not misclassified as male!)
    v_female = normalize_model_voice(
        {"id": "Ngoc", "name": "Ngoc (nữ miền Nam)", "description": "Nữ miền Nam nhẹ nhàng", "language": "vi"},
        record=vieneu_rec,
        settings=cfg,
    )
    assert v_female["name"] == "Ngọc"
    assert v_female["gender"] == "female"
    assert v_female["accent"] == "south"
    assert v_female["style"] == "calm"

    zerotts_rec = ModelRecord(
        id="m_zerotts",
        hf_repo_id="zeroweight-ai/ZeroTTS",
        revision_sha="main",
        task_type="tts",
        driver_id="zerotts",
        local_path=str(tmp_path),
        size_bytes=100,
        status="ready",
    )
    z_voice = normalize_model_voice(
        {"id": "maichi", "name": "maichi", "gender": "female", "accent": "north", "style": "story", "age": "young"},
        record=zerotts_rec,
        settings=cfg,
    )
    assert z_voice["id"] == "maichi"
    assert z_voice["name"] == "Mai Chi"
    assert z_voice["gender"] == "female"
    assert z_voice["accent"] == "north"
    assert z_voice["style"] == "story"
    assert z_voice["age"] == "young"


@pytest.mark.asyncio
async def test_model_preset_voice_preview_bundled_and_persistent_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    vixtts_dir = tmp_path / "vixtts"
    (vixtts_dir / "samples").mkdir(parents=True)
    _write_test_wav(vixtts_dir / "samples" / "nu-nhe-nhang.wav", duration_sec=0.3, sr=24000)

    kokoro_dir = tmp_path / "kokoro"
    (kokoro_dir / "voices").mkdir(parents=True)
    (kokoro_dir / "voices" / "af_heart.safetensors").write_bytes(b"pt")

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_vixtts_prev",
                    hf_repo_id="capleaf/viXTTS",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="coqui-tts",
                    local_path=str(vixtts_dir),
                    size_bytes=256,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            session.add(
                ModelRecord(
                    id="m_kokoro_prev",
                    hf_repo_id="mlx-community/Kokoro-82M-bf16",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="mlx-audio",
                    local_path=str(kokoro_dir),
                    size_bytes=256,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        synth_calls: list[dict[str, object]] = []

        class _FakePreviewWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                synth_calls.append({"method": method, "params": params})
                out_path = Path(str(params["output_path"]))
                _write_test_wav(out_path, duration_sec=0.4, sr=24000)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.4}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakePreviewWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        # 1. Bundled WAV sample serves instantly with 0 worker calls
        bundled_res = await client.post(
            "/api/v1/models/m_vixtts_prev/voices/preview",
            json={"voice_id": "nu-nhe-nhang", "language": "vi"},
        )
        assert bundled_res.status_code == 200
        bundled_body = bundled_res.json()
        assert bundled_body["cached"] is True
        assert bundled_body["duration_sec"] == pytest.approx(0.3, rel=1e-2)
        assert synth_calls == []

        wav_bundled = await client.get(bundled_body["audio_url"])
        assert wav_bundled.status_code == 200
        assert wav_bundled.headers["content-type"].startswith("audio/wav")

        # Reject traversal on bundled voice_id
        bad_bundled = await client.get("/api/v1/models/m_vixtts_prev/voices/bundled?voice_id=..%2Fsecret")
        assert bad_bundled.status_code == 404

        # 2. Embedded preset generates once, caches permanently on disk, leaves history untouched
        first_res = await client.post(
            "/api/v1/models/m_kokoro_prev/voices/preview",
            json={"voice_id": "af_heart", "language": "en"},
        )
        assert first_res.status_code == 200
        first_body = first_res.json()
        assert first_body["cached"] is False
        assert first_body["audio_url"].startswith("/api/v1/models/voice-previews/")
        assert len(synth_calls) == 1
        assert synth_calls[0]["params"]["extra_params"] == {"preset_voice_id": "af_heart"}

        # 3. Second call hits persistent disk cache (still only 1 worker call)
        second_res = await client.post(
            "/api/v1/models/m_kokoro_prev/voices/preview",
            json={"voice_id": "af_heart", "language": "en"},
        )
        assert second_res.status_code == 200
        assert second_res.json()["cached"] is True
        assert second_res.json()["audio_url"] == first_body["audio_url"]
        assert len(synth_calls) == 1

        # 4. Serve cached WAV and verify /voices advertises preview_cached=True
        wav_cached = await client.get(first_body["audio_url"])
        assert wav_cached.status_code == 200
        assert wav_cached.headers["content-type"].startswith("audio/wav")

        bad_key = await client.get("/api/v1/models/voice-previews/not-hex-key")
        assert bad_key.status_code == 400

        voices_res = await client.get("/api/v1/models/m_kokoro_prev/voices")
        assert voices_res.status_code == 200
        heart = voices_res.json()["voices"][0]
        assert heart["name"] == "Heart"
        assert heart["preview_cached"] is True
        assert heart["preview_audio_url"] == first_body["audio_url"]

        hist_res = await client.get("/api/v1/generations")
        assert hist_res.json()["generations"] == []


@pytest.mark.asyncio
async def test_model_preset_voice_meta_override_favorite_and_reset(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    kokoro_dir = tmp_path / "kokoro_meta"
    (kokoro_dir / "voices").mkdir(parents=True)
    (kokoro_dir / "voices" / "af_heart.safetensors").write_bytes(b"pt")

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_kokoro_meta",
                    hf_repo_id="mlx-community/Kokoro-82M-bf16",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="mlx-audio",
                    local_path=str(kokoro_dir),
                    size_bytes=256,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        # 1. Invalid gender attribute rejected with HTTP 400
        bad_res = await client.patch(
            "/api/v1/models/m_kokoro_meta/voices/meta",
            json={"voice_id": "af_heart", "gender": "robot"},
        )
        assert bad_res.status_code == 400

        # 2. Customize name, attributes, and favorite flag
        patch_res = await client.patch(
            "/api/v1/models/m_kokoro_meta/voices/meta",
            json={
                "voice_id": "af_heart",
                "name": "Minh Tâm",
                "gender": "female",
                "age": "young",
                "accent": "north",
                "style": "story",
                "language": "vi",
                "description": "Custom storyteller override",
                "favorite": True,
            },
        )
        assert patch_res.status_code == 200
        updated = patch_res.json()["voice"]
        assert updated["id"] == "af_heart"
        assert updated["name"] == "Minh Tâm"
        assert updated["age"] == "young"
        assert updated["accent"] == "north"
        assert updated["style"] == "story"
        assert updated["language"] == "vi"
        assert updated["favorite"] is True
        assert updated["is_customized"] is True

        # 3. GET /voices merges customized override & favorite status cleanly
        list_res = await client.get("/api/v1/models/m_kokoro_meta/voices")
        assert list_res.status_code == 200
        voice = list_res.json()["voices"][0]
        assert voice["id"] == "af_heart"
        assert voice["name"] == "Minh Tâm"
        assert voice["favorite"] is True
        assert voice["is_customized"] is True

        # 4. reset_meta=True restores default name/attributes while keeping favorite=True
        reset_res = await client.patch(
            "/api/v1/models/m_kokoro_meta/voices/meta",
            json={"voice_id": "af_heart", "reset_meta": True},
        )
        assert reset_res.status_code == 200
        restored = reset_res.json()["voice"]
        assert restored["name"] == "Heart"
        assert restored["accent"] == "us"
        assert restored["is_customized"] is False
        assert restored["favorite"] is True


@pytest.mark.asyncio
async def test_voices_and_mcp_expose_installed_model_presets_and_cleanup_on_delete(
    tmp_path: Path,
) -> None:
    from app.core.model_voices import (
        VOICE_PRESET_OVERRIDES_SETTING_KEY,
        voice_preview_cache_dir,
        voice_preview_cache_key,
    )
    from app.db.models import SettingRecord

    zero_dir = tmp_path / "hf" / "zerotts"
    for vid, meta in (
        ("maichi", {"language": "vi", "gender": "female"}),
        ("minh", {"language": "vi", "gender": "male"}),
    ):
        vdir = zero_dir / "voices" / vid
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (vdir / "voice.npz").write_bytes(b"npz")

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    mcp_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_zero_presets",
                    hf_repo_id="zeroweight-ai/ZeroTTS",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="zerotts",
                    local_path=str(zero_dir),
                    size_bytes=512,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        # Zero cloned voices -> /api/v1/voices queries voice_profiles and returns synced presets
        native_res = await client.get("/api/v1/voices")
        assert native_res.status_code == 200
        native_body = native_res.json()
        assert [v["preset_voice_id"] for v in native_body["voices"]] == ["maichi", "minh"]
        assert [v["preset_voice_id"] for v in native_body["preset_voices"]] == ["maichi", "minh"]
        assert native_body["voices"][0]["type"] == "preset"
        assert native_body["voices"][0]["source_model_id"] == "m_zero_presets"
        minh_profile_id = native_body["voices"][1]["id"]

        # Filter ?type=cloned vs ?type=preset
        cloned_only_res = await client.get("/api/v1/voices?type=cloned")
        assert cloned_only_res.status_code == 200
        assert cloned_only_res.json()["voices"] == []

        preset_only_res = await client.get("/api/v1/voices?type=preset&model_id=m_zero_presets")
        assert preset_only_res.status_code == 200
        assert [v["preset_voice_id"] for v in preset_only_res.json()["voices"]] == ["maichi", "minh"]

        # Preset rows are genuinely persisted in `voice_profiles`
        from sqlalchemy import select

        from app.core.model_voices import sync_all_installed_model_presets
        from app.db.models import VoiceProfile

        async with app.state.db.session_factory() as session:
            db_presets = (
                await session.execute(
                    select(VoiceProfile).where(VoiceProfile.voice_type == "preset")
                )
            ).scalars().all()
            assert {r.preset_voice_id for r in db_presets} == {"maichi", "minh"}

        # Preset voices cannot be deleted individually or given clone samples
        bad_del = await client.delete(f"/api/v1/voices/{minh_profile_id}")
        assert bad_del.status_code == 400
        bad_upload = await client.post(
            f"/api/v1/voices/{minh_profile_id}/samples",
            files={"file": ("ref.wav", b"dummy", "audio/wav")},
        )
        assert bad_upload.status_code == 400

        # OpenAI /v1/audio/voices returns installed presets even when no voice is cloned
        oa_res = await client.get("/v1/audio/voices")
        assert oa_res.status_code == 200
        assert oa_res.json()["object"] == "list"
        assert [v["preset_voice_id"] for v in oa_res.json()["voices"]] == ["maichi", "minh"]
        assert len(oa_res.json()["data"]) == 2

        # MCP list_voices returns preset voices backed by voice_profiles
        mcp_res = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "list_voices", "arguments": {}},
            },
        )
        assert mcp_res.status_code == 200
        mcp_raw = mcp_res.text
        for line in mcp_raw.splitlines():
            if line.startswith("data:"):
                mcp_raw = line[5:].strip()
                break
        mcp_payload = json.loads(json.loads(mcp_raw)["result"]["content"][0]["text"])
        assert mcp_payload["cloned_count"] == 0
        assert mcp_payload["preset_count"] == 2
        assert [v["preset_voice_id"] for v in mcp_payload["voices"]] == ["maichi", "minh"]

        # Customize preset voice directly via PATCH /api/v1/voices/{id} & write cached preview WAV
        patch_res = await client.patch(
            f"/api/v1/voices/{minh_profile_id}",
            json={"name": "Minh Studio", "favorite": True},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["is_customized"] is True
        assert patch_res.json()["favorite"] is True

        # Re-sync must NOT clobber user customizations
        await sync_all_installed_model_presets(db=app.state.db, settings=cfg)

        cache_dir = voice_preview_cache_dir(cfg)
        cache_dir.mkdir(parents=True, exist_ok=True)
        preview_wav = cache_dir / f"{voice_preview_cache_key('zeroweight-ai/ZeroTTS', 'minh')}.wav"
        _write_test_wav(preview_wav, duration_sec=0.1, sr=24000)
        assert preview_wav.is_file()

        oa_after_patch = await client.get("/v1/audio/voices")
        assert oa_after_patch.json()["voices"][0]["name"] == "Minh Studio"
        assert oa_after_patch.json()["voices"][0]["favorite"] is True

        # Reset metadata via PATCH /api/v1/voices/{id} preserves favorite=True
        reset_res = await client.patch(
            f"/api/v1/voices/{minh_profile_id}",
            json={"reset_meta": True},
        )
        assert reset_res.status_code == 200
        assert reset_res.json()["name"] == "Minh"
        assert reset_res.json()["is_customized"] is False
        assert reset_res.json()["favorite"] is True

        # Delete model -> cascade deletes preset VoiceProfile rows, overrides, and preview WAV
        del_res = await client.delete("/api/v1/models/m_zero_presets")
        assert del_res.status_code == 200
        assert del_res.json()["cleaned_preset_assets"] >= 3
        assert not preview_wav.exists()

        assert (await client.get("/api/v1/voices")).json()["voices"] == []
        assert (await client.get("/api/v1/voices")).json()["preset_voices"] == []
        assert (await client.get("/v1/audio/voices")).json()["voices"] == []

        mcp_after = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "list_voices", "arguments": {}},
            },
        )
        mcp_after_raw = mcp_after.text
        for line in mcp_after_raw.splitlines():
            if line.startswith("data:"):
                mcp_after_raw = line[5:].strip()
                break
        mcp_after_payload = json.loads(json.loads(mcp_after_raw)["result"]["content"][0]["text"])
        assert mcp_after_payload["voices"] == []
        assert mcp_after_payload["preset_count"] == 0

        async with app.state.db.session_factory() as session:
            remaining_presets = (
                await session.execute(
                    select(VoiceProfile).where(VoiceProfile.source_model_id == "m_zero_presets")
                )
            ).scalars().all()
            assert remaining_presets == []
            row = await session.get(SettingRecord, VOICE_PRESET_OVERRIDES_SETTING_KEY)
            saved_overrides = json.loads(row.value_json) if row else {}
            assert not any(k.startswith("zeroweight-ai/zerotts::") for k in saved_overrides)


@pytest.mark.asyncio
async def test_flexible_preset_voice_resolution_and_auto_model_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.inference import resolve_preset_voice

    zero_dir = tmp_path / "hf" / "zerotts"
    vdir = zero_dir / "voices" / "maichi"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "meta.json").write_text('{"language": "vi", "gender": "female"}', encoding="utf-8")
    (vdir / "voice.npz").write_bytes(b"npz")

    kokoro_dir = tmp_path / "hf" / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add_all(
                [
                    ModelRecord(
                        id="m_zero",
                        hf_repo_id="zeroweight-ai/ZeroTTS",
                        revision_sha="main",
                        task_type="tts",
                        driver_id="zerotts",
                        local_path=str(zero_dir),
                        size_bytes=256,
                        trust_remote_code_approved=False,
                        status="ready",
                    ),
                    ModelRecord(
                        id="m_kokoro",
                        hf_repo_id="hexgrad/Kokoro-82M",
                        revision_sha="main",
                        task_type="tts",
                        driver_id="kokoro",
                        local_path=str(kokoro_dir),
                        size_bytes=256,
                        trust_remote_code_approved=False,
                        status="ready",
                    ),
                ]
            )
            await session.commit()

        # Prefix preset:<id>
        m1, v1 = await resolve_preset_voice(app.state, "preset:af_heart")
        assert m1 is not None and m1.id == "m_kokoro" and v1 == "af_heart"

        # Bare ID without preset: prefix
        m2, v2 = await resolve_preset_voice(app.state, "maichi")
        assert m2 is not None and m2.id == "m_zero" and v2 == "maichi"

        # Bare display name
        m3, v3 = await resolve_preset_voice(app.state, "Mai Chi")
        assert m3 is not None and m3.id == "m_zero" and v3 == "maichi"

        # Explicit scoped preset:<model_id>:<voice_id>
        m4, v4 = await resolve_preset_voice(app.state, "preset:m_zero:maichi")
        assert m4 is not None and m4.id == "m_zero" and v4 == "maichi"

        # Persisted preset VoiceProfile UUID auto-selects owning model
        voices_list = (await client.get("/api/v1/voices?type=preset&model_id=m_kokoro")).json()["voices"]
        af_heart_row = next(v for v in voices_list if v["preset_voice_id"] == "af_heart")
        af_profile_id = af_heart_row["id"]
        m5, v5 = await resolve_preset_voice(app.state, af_profile_id)
        assert m5 is not None and m5.id == "m_kokoro" and v5 == "af_heart"

        # OpenAI /v1/audio/speech without `model` auto-picks owning model for voice="af_heart" & UUID
        captured_calls: list[dict[str, object]] = []

        class _FakeWorker:
            def __init__(self, model_id: str) -> None:
                self._model_id = model_id

            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                captured_calls.append(
                    {
                        "model_id": self._model_id,
                        "method": method,
                        "extra_params": dict(params.get("extra_params") or {}),
                    }
                )
                out_path = Path(str(params["output_path"]))
                _write_test_wav(out_path, duration_sec=0.15, sr=24000)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.15}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*, model_id: str, **_kwargs):
            return _FakeWorker(model_id)

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        speech_res = await client.post(
            "/v1/audio/speech",
            json={"input": "Hello world", "voice": "af_heart", "response_format": "wav"},
        )
        assert speech_res.status_code == 200
        assert len(captured_calls) == 1
        assert captured_calls[0]["model_id"] == "m_kokoro"
        assert captured_calls[0]["extra_params"] == {"preset_voice_id": "af_heart"}

        uuid_res = await client.post(
            "/v1/audio/speech",
            json={"input": "Hello UUID", "voice": af_profile_id, "response_format": "wav"},
        )
        assert uuid_res.status_code == 200
        assert len(captured_calls) == 2
        assert captured_calls[1]["model_id"] == "m_kokoro"
        assert captured_calls[1]["extra_params"] == {"preset_voice_id": "af_heart"}


@pytest.mark.asyncio
async def test_database_init_schema_upgrades_legacy_voice_profiles_table(tmp_path: Path) -> None:
    import sqlite3

    from sqlalchemy import select

    from app.db.database import Database
    from app.db.models import VoiceProfile

    db_path = tmp_path / "legacy_studio.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE voice_profiles (
                id VARCHAR(36) PRIMARY KEY,
                name VARCHAR(128) NOT NULL,
                language VARCHAR(32) NOT NULL DEFAULT 'vi',
                description TEXT NOT NULL DEFAULT '',
                default_model_id VARCHAR(36),
                design_prompt TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]',
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "INSERT INTO voice_profiles (id, name, language) VALUES ('vp-legacy-1', 'Legacy Voice', 'vi')"
        )
        conn.commit()
    finally:
        conn.close()

    db = Database(db_path)
    await db.init_schema()
    async with db.session_factory() as session:
        rows = (await session.execute(select(VoiceProfile))).scalars().all()
        assert len(rows) == 1
        assert rows[0].id == "vp-legacy-1"
        assert rows[0].voice_type == "cloned"
        assert rows[0].favorite is False
    await db.close()


@pytest.mark.asyncio
async def test_model_default_voice_applies_only_when_no_voice_is_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import select

    app = create_app(Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf"))
    vixtts_dir = tmp_path / "vixtts"
    _write_test_wav(vixtts_dir / "samples" / "nu-nhe-nhang.wav", duration_sec=0.3, sr=24000)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_vixtts",
                    hf_repo_id="capleaf/viXTTS",
                    task_type="tts",
                    driver_id="coqui-tts",
                    local_path=str(vixtts_dir),
                )
            )
            await session.commit()

        calls: list[dict[str, object]] = []

        class _FakeWorker:
            async def call(self, _method: str, params: dict[str, object], timeout: float = 300.0):
                calls.append(params)
                _write_test_wav(Path(str(params["output_path"])), duration_sec=0.2, sr=24000)
                return {"sample_rate": 24000, "duration_sec": 0.2}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        async def set_default(voice: str | None) -> int:
            res = await client.put(
                "/api/v1/models/m_vixtts/default-voice", json={"voice_id": voice}
            )
            return res.status_code

        async def synthesize(voice: str | None, **extra: object) -> dict[str, object]:
            res = await client.post(
                "/api/v1/tts/generate",
                json={
                    "model_id": "m_vixtts",
                    "voice_id": voice,
                    "text": "Xin chào",
                    "extra_params": extra,
                },
            )
            assert res.status_code == 200, res.text
            return calls[-1]

        assert "preset_voice_id" not in (await synthesize(None))["extra_params"]
        assert await set_default("preset:nobody") == 404
        assert await set_default("preset:nu-nhe-nhang") == 200
        listed = (await client.get("/api/v1/models")).json()["models"][0]
        assert listed["default_voice"] == "preset:nu-nhe-nhang"
        assert (await synthesize(None))["extra_params"] == {"preset_voice_id": "nu-nhe-nhang"}
        assert (await synthesize("preset:other"))["extra_params"] == {"preset_voice_id": "other"}
        for blank in (None, ""):
            params = await synthesize(None, preset_voice_id=blank)
            assert params["extra_params"] == {"preset_voice_id": "nu-nhe-nhang"}

        saved_id = (await client.post("/api/v1/voices", json={"name": "Saved"})).json()["id"]
        assert await set_default(saved_id) == 400
        ref = tmp_path / "ref.wav"
        _write_test_wav(ref, duration_sec=0.2, sr=24000)
        async with app.state.db.session_factory() as session:
            session.add(VoiceSample(voice_id=saved_id, audio_path=str(ref), transcript="ref"))
            await session.commit()
        assert await set_default(saved_id) == 200
        assert (await synthesize(None))["voice_sample_path"] == str(ref)
        assert (await synthesize(None, voice_design_prompt="calm"))["voice_sample_path"] is None

        async with app.state.db.session_factory() as session:
            stmt = select(VoiceSample.id).where(VoiceSample.voice_id == saved_id)
            sample_id = (await session.execute(stmt)).scalar_one()
        res = await client.delete(f"/api/v1/voices/{saved_id}/samples/{sample_id}")
        assert res.status_code == 200
        listed = (await client.get("/api/v1/models")).json()["models"][0]
        assert listed["default_voice"] is None

        _write_test_wav(ref, duration_sec=0.2, sr=24000)
        async with app.state.db.session_factory() as session:
            session.add(VoiceSample(voice_id=saved_id, audio_path=str(ref), transcript="ref"))
            await session.commit()
        assert await set_default(saved_id) == 200
        assert (await client.delete(f"/api/v1/voices/{saved_id}")).status_code == 200
        listed = (await client.get("/api/v1/models")).json()["models"][0]
        assert listed["default_voice"] is None
