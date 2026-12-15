"""Tests for smart text chunking, pause/emotion tags, WAV stitching, Voices, and Adapters."""

from __future__ import annotations

import shutil
import struct
import sys
import wave
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.models import ModelRecord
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
