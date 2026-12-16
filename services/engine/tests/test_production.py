"""Tests for Phase 3 Production Suite: Dialogue, SRT Dubbing, Batch ZIP, M4B Chapters, MCP."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.core.production import _format_cue_ts_filename, _sanitize_output_stem
from app.db.models import ModelRecord, VoiceProfile
from app.main import create_app
from app.media.srt_ops import parse_srt, serialize_srt

MOCK_PROD_ADAPTER = '''
import math
from pathlib import Path
import struct
import wave
from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

class Adapter(BaseTTSAdapter):
    def load(self, model_dir: str, device: str, config: dict) -> None:
        self._dir = model_dir

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        sr = 24000
        # Produce longer audio (~1.2s) for long text so SRT time-stretch exercises atempo
        duration = 1.2 if len(req.text) > 30 else 0.4
        count = int(sr * duration)
        frames = struct.pack(
            "<" + "h" * count,
            *[int(6000 * math.sin(2.0 * math.pi * 330.0 * i / sr)) for i in range(count)],
        )
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(frames)
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=duration)

    def unload(self) -> None:
        pass
'''


def test_srt_parse_and_serialize() -> None:
    raw = "\ufeff1\r\n00:00:00,500 --> 00:00:02,000\r\nDòng đầu tiên.\r\n\r\n2\n00:00:03,000 --> 00:00:05,250\nDòng thứ hai\ncó hai hàng.\n"
    entries = parse_srt(raw)
    assert len(entries) == 2
    assert entries[0].start_sec == 0.5
    assert entries[0].end_sec == 2.0
    assert entries[1].text == "Dòng thứ hai có hai hàng."
    rt = parse_srt(serialize_srt(entries))
    assert len(rt) == 2
    assert rt[1].end_sec == 5.25


def test_dub_filename_sanitizers() -> None:
    assert _sanitize_output_stem("CON.srt") == "CON_"
    assert _sanitize_output_stem('Tập 01: Giới/thiệu?.srt') == "Tập 01 Giới thiệu"
    assert _format_cue_ts_filename(0.2) == "00-00-00.200"
    assert _format_cue_ts_filename(3661.5) == "01-01-01.500"


def _setup_mock_engine(tmp_path: Path) -> tuple[Settings, Path]:
    drivers_dir = tmp_path / "drivers"
    mock_driver = drivers_dir / "mock_prod"
    mock_driver.mkdir(parents=True)
    (mock_driver / "manifest.yaml").write_text(
        "id: mock-prod\nname: Mock Prod\ntask: tts\npython: '3.12'\ncapabilities:\n  emotions: ['[cười]']\n",
        encoding="utf-8",
    )
    (mock_driver / "adapter.py").write_text(MOCK_PROD_ADAPTER, encoding="utf-8")
    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        drivers_dir=drivers_dir,
    )
    return cfg, drivers_dir


@pytest.mark.asyncio
async def test_production_dialogue_srt_batch_audiobook_and_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").is_file()):
        pytest.skip("ffmpeg binary not installed")

    cfg, _ = _setup_mock_engine(tmp_path)
    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)

        async with app.state.db.session_factory() as session:
            model = ModelRecord(
                hf_repo_id="mock/prod-tts",
                task_type="tts",
                driver_id="mock-prod",
                local_path=str(tmp_path),
            )
            voices = [
                VoiceProfile(name="Voice A", language="vi"),
                VoiceProfile(name="Voice B", language="vi"),
                VoiceProfile(name="Voice C", language="vi"),
            ]
            session.add(model)
            session.add_all(voices)
            await session.commit()
            for v in voices:
                await session.refresh(v)
            voice_ids = [v.id for v in voices]

        # 1. Multi-speaker 3-voice Podcast (-16 LUFS)
        dlg_res = await client.post(
            "/api/v1/tts/dialogue",
            json={
                "default_model_id": model.id,
                "normalize_lufs": -16.0,
                "output_format": "mp3",
                "lines": [
                    {"speaker": "A", "voice_id": voice_ids[0], "text": "Chào các bạn [cười]!"},
                    {"speaker": "B", "voice_id": voice_ids[1], "text": "Xin chào!"},
                    {"speaker": "C", "voice_id": voice_ids[2], "text": "Hẹn gặp lại."},
                ],
            },
        )
        assert dlg_res.status_code == 200
        dlg_data = dlg_res.json()
        assert dlg_data["lines_count"] == 3
        assert Path(dlg_data["audio_path"]).is_file()

        # 2. SRT timestamp-synced dubbing with atempo time-stretch
        srt_text = (
            "1\n00:00:00,200 --> 00:00:01,000\n"
            "Câu này dài hơn 30 ký tự để kích hoạt bộ nén tốc độ atempo.\n\n"
            "2\n00:00:01,500 --> 00:00:02,500\nCâu ngắn.\n"
        )
        dub_res = await client.post(
            "/api/v1/dubbing/srt",
            json={
                "srt_text": srt_text,
                "default_model_id": model.id,
                "time_stretch": True,
                "output_format": "wav",
                "output_stem": "tap-01.srt",
            },
        )
        assert dub_res.status_code == 200
        dub_data = dub_res.json()
        assert dub_data["cues_count"] == 2
        assert dub_data["download_filename"] == "tap-01.wav"
        assert dub_data["folder_name"] == "tap-01"
        assert dub_data["package_download_filename"] == "tap-01.zip"
        assert dub_data["timing_report"][0]["tempo"] > 1.0
        assert Path(dub_data["audio_path"]).is_file()

        pack_zip_path = cfg.outputs_dir / dub_data["package_zip_filename"]
        assert pack_zip_path.is_file()
        with zipfile.ZipFile(pack_zip_path, "r") as zf:
            assert sorted(zf.namelist()) == [
                "tap-01/cues/001_00-00-00.200_00-00-01.000.wav",
                "tap-01/cues/002_00-00-01.500_00-00-02.500.wav",
                "tap-01/tap-01.wav",
            ]
        pack_dl_res = await client.get(dub_data["package_zip_url"])
        assert pack_dl_res.status_code == 200

        # 2b. Batch ZIP bundle for completed dubbing outputs & packages + path traversal guard
        zip_bundle_res = await client.post(
            "/api/v1/dubbing/bundle-zip",
            json={
                "files": [
                    {"output_filename": dub_data["filename"], "archive_name": "tap-01.wav"},
                    {"output_filename": dub_data["filename"], "archive_name": "tap-01.wav"},
                ]
            },
        )
        assert zip_bundle_res.status_code == 200
        bundle_body = zip_bundle_res.json()
        assert bundle_body["count"] == 2
        bundle_zip_path = cfg.outputs_dir / bundle_body["filename"]
        assert bundle_zip_path.is_file()
        with zipfile.ZipFile(bundle_zip_path, "r") as zf:
            assert sorted(zf.namelist()) == ["tap-01 (2).wav", "tap-01.wav"]

        pkg_bundle_res = await client.post(
            "/api/v1/dubbing/bundle-zip",
            json={
                "packages": [
                    {
                        "package_zip_filename": dub_data["package_zip_filename"],
                        "folder_name": "tap-01",
                    },
                    {
                        "package_zip_filename": dub_data["package_zip_filename"],
                        "folder_name": "tap-01",
                    },
                ]
            },
        )
        assert pkg_bundle_res.status_code == 200
        pkg_bundle_body = pkg_bundle_res.json()
        assert pkg_bundle_body["count"] == 6
        with zipfile.ZipFile(cfg.outputs_dir / pkg_bundle_body["filename"], "r") as zf:
            assert sorted(zf.namelist()) == [
                "tap-01 (2)/cues/001_00-00-00.200_00-00-01.000.wav",
                "tap-01 (2)/cues/002_00-00-01.500_00-00-02.500.wav",
                "tap-01 (2)/tap-01.wav",
                "tap-01/cues/001_00-00-00.200_00-00-01.000.wav",
                "tap-01/cues/002_00-00-01.500_00-00-02.500.wav",
                "tap-01/tap-01.wav",
            ]

        zip_dl_res = await client.get(bundle_body["zip_url"])
        assert zip_dl_res.status_code == 200

        bad_zip_res = await client.post(
            "/api/v1/dubbing/bundle-zip",
            json={"files": [{"output_filename": "../secret.wav", "archive_name": "x.wav"}]},
        )
        assert bad_zip_res.status_code == 400

        bad_pkg_res = await client.post(
            "/api/v1/dubbing/bundle-zip",
            json={"packages": [{"package_zip_filename": "../evil.zip", "folder_name": "evil"}]},
        )
        assert bad_pkg_res.status_code == 400

        # 3. Batch CSV + ZIP bundle
        batch_res = await client.post(
            "/api/v1/batch",
            json={
                "csv_text": "id,text\nr1,Xin chào\nr2,Tạm biệt\n",
                "default_model_id": model.id,
                "output_format": "wav",
                "bundle_zip": True,
            },
        )
        assert batch_res.status_code == 200
        batch_data = batch_res.json()
        assert batch_data["count"] == 2
        zip_path = cfg.outputs_dir / batch_data["zip_filename"]
        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path, "r") as zf:
            assert len(zf.namelist()) == 2

        # 4. Chaptered .m4b audiobook + ffprobe verification
        book_res = await client.post(
            "/api/v1/audiobook/export",
            json={
                "title": "Test Audiobook",
                "author": "Tester",
                "default_model_id": model.id,
                "chapters": [
                    {"title": "Chapter One", "text": "Opening words."},
                    {"title": "Chapter Two", "text": "Closing words."},
                ],
            },
        )
        assert book_res.status_code == 200
        book_data = book_res.json()
        m4b_path = Path(book_data["audio_path"])
        assert m4b_path.is_file()
        ffprobe_bin = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
        if Path(ffprobe_bin).is_file():
            probe = await asyncio.to_thread(
                subprocess.run,
                [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_chapters", str(m4b_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            chapters = json.loads(probe.stdout).get("chapters", [])
            titles = [c.get("tags", {}).get("title") for c in chapters]
            assert titles == ["Chapter One", "Chapter Two"]

        # 5. MCP tools include & run render_dialogue
        mcp_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        tools_res = await client.post(
            "/mcp",
            headers=mcp_headers,
            json={"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}},
        )
        assert tools_res.status_code == 200
        raw_text = tools_res.text
        parsed_tools = None
        for line in raw_text.splitlines():
            if line.startswith("data:"):
                parsed_tools = json.loads(line[5:].strip())
                break
        if parsed_tools is None:
            parsed_tools = json.loads(raw_text)
        names = {t["name"] for t in parsed_tools["result"]["tools"]}
        assert {"render_dialogue", "dub_srt", "export_audiobook"} <= names


@pytest.mark.asyncio
async def test_production_progress_meta_and_mid_run_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _ = _setup_mock_engine(tmp_path)
    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)

        async with app.state.db.session_factory() as session:
            model = ModelRecord(
                hf_repo_id="mock/prod-cancel",
                task_type="tts",
                driver_id="mock-prod",
                local_path=str(tmp_path),
            )
            session.add(model)
            await session.commit()
            await session.refresh(model)

        seen_events: list[dict[str, object]] = []
        orig_publish = app.state.event_bus.publish
        first_chunk_done = asyncio.Event()
        job_id_holder: dict[str, str] = {}

        def _spy_publish(event_type: str, data: dict[str, object]) -> None:
            if event_type == "job.status":
                seen_events.append(data)
                if data.get("job_type") == "batch_tts":
                    job_id_holder["id"] = str(data["id"])
                    meta = data.get("meta")
                    if isinstance(meta, dict) and (meta.get("chunk") or 0) >= 1:
                        first_chunk_done.set()
            orig_publish(event_type, data)

        monkeypatch.setattr(app.state.event_bus, "publish", _spy_publish)

        async def _slow_batch_req() -> object:
            return await client.post(
                "/api/v1/batch",
                json={
                    "default_model_id": model.id,
                    "output_format": "wav",
                    "bundle_zip": True,
                    "items": [
                        {"id": f"row_{i}", "text": "Câu thoại đủ dài để test huỷ giữa chừng."}
                        for i in range(1, 5)
                    ],
                },
            )

        batch_task = asyncio.create_task(_slow_batch_req())
        await asyncio.wait_for(first_chunk_done.wait(), timeout=15.0)
        cancel_res = await client.post(f"/api/v1/jobs/{job_id_holder['id']}/cancel")
        assert cancel_res.status_code == 200

        res = await batch_task
        assert res.status_code == 499  # type: ignore[union-attr]

        batch_metas = [
            ev.get("meta")
            for ev in seen_events
            if ev.get("job_type") == "batch_tts" and isinstance(ev.get("meta"), dict)
        ]
        assert any(
            m.get("total_chunks") == 4 and m.get("chunk", 0) >= 1  # type: ignore[union-attr]
            for m in batch_metas
        )
        leftover_files = list(cfg.outputs_dir.iterdir())
        assert leftover_files == []


@pytest.mark.asyncio
async def test_auto_voice_anchor_locks_default_voice_and_dialogue_speakers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wave

    cfg, drivers_dir = _setup_mock_engine(tmp_path)
    zeroshot_dir = drivers_dir / "mock_zeroshot"
    zeroshot_dir.mkdir(parents=True)
    (zeroshot_dir / "manifest.yaml").write_text(
        "id: mock-zeroshot\nname: Mock ZeroShot\ntask: tts\npython: '3.12'\n"
        "capabilities:\n  voice_cloning: true\n  voice_design: true\n",
        encoding="utf-8",
    )
    (zeroshot_dir / "adapter.py").write_text(MOCK_PROD_ADAPTER, encoding="utf-8")

    vieneu_dir = drivers_dir / "vieneu_mock"
    vieneu_dir.mkdir(parents=True)
    (vieneu_dir / "manifest.yaml").write_text(
        "id: vieneu-tts\nname: VieNeu Mock\ntask: tts\npython: '3.12'\n"
        "capabilities:\n  voice_cloning: true\n",
        encoding="utf-8",
    )
    (vieneu_dir / "adapter.py").write_text(MOCK_PROD_ADAPTER, encoding="utf-8")

    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    calls: list[dict[str, object]] = []

    class _RecordingWorker:
        async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
            assert method == "synthesize"
            out_path = Path(str(params["output_path"]))
            sr = 24000
            # Produce 1.2s per call so chunk 0 (<2.5s) gets extended with chunk 1 (total ~2.5s)
            count = int(sr * 1.2)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"\x01\x00" * count)
            calls.append(
                {
                    "text": params["text"],
                    "voice_sample_path": params.get("voice_sample_path"),
                    "reference_text": params.get("reference_text"),
                    "extra_params": dict(params.get("extra_params") or {}),  # type: ignore[arg-type]
                }
            )
            return {"audio_path": str(out_path), "sample_rate": sr, "duration_sec": 1.2}

    async def _fake_acquire(*_args, **_kwargs):
        return _RecordingWorker()

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        async with app.state.db.session_factory() as session:
            zs_model = ModelRecord(
                hf_repo_id="mock/zeroshot-tts",
                task_type="tts",
                driver_id="mock-zeroshot",
                local_path=str(tmp_path),
            )
            vn_model = ModelRecord(
                hf_repo_id="pnnbao-ump/VieNeu-TTS-mock",
                task_type="tts",
                driver_id="vieneu-tts",
                local_path=str(tmp_path),
            )
            session.add_all([zs_model, vn_model])
            await session.commit()
            await session.refresh(zs_model)
            await session.refresh(vn_model)

        # 1. Multi-chunk TTS with default voice locks chunk 1 & 2 onto chunk 0 (+ chunk 1 extension)
        tts_res = await client.post(
            "/api/v1/tts/generate",
            json={
                "model_id": zs_model.id,
                "text": "Đoạn một ngắn. Đoạn hai vừa. Đoạn ba cuối.",
                "extra_params": {
                    "sentence_pause_sec": 0.3,
                    "voice_design_prompt": "Warm narrator",
                },
            },
        )
        assert tts_res.status_code == 200
        assert len(calls) == 3
        assert calls[0]["voice_sample_path"] is None
        assert calls[0]["extra_params"].get("voice_design_prompt") == "Warm narrator"  # type: ignore[union-attr]
        assert calls[1]["voice_sample_path"] is not None
        assert calls[1]["reference_text"] == "Đoạn một ngắn."
        assert "voice_design_prompt" not in calls[1]["extra_params"]  # type: ignore[operator]
        assert calls[2]["voice_sample_path"] == calls[1]["voice_sample_path"]
        assert calls[2]["reference_text"] == "Đoạn một ngắn. Đoạn hai vừa."
        assert "lock_default_voice" not in calls[0]["extra_params"]  # type: ignore[operator]
        # Temporary .anchor_*.wav must be cleaned up
        assert not any(p.name.startswith(".anchor_") for p in cfg.outputs_dir.iterdir())

        # 2. Turning off lock_default_voice leaves all chunks un-anchored
        calls.clear()
        unlocked_res = await client.post(
            "/api/v1/tts/generate",
            json={
                "model_id": zs_model.id,
                "text": "Câu A. Câu B.",
                "extra_params": {"sentence_pause_sec": 0.3, "lock_default_voice": False},
            },
        )
        assert unlocked_res.status_code == 200
        assert len(calls) == 2
        assert all(c["voice_sample_path"] is None for c in calls)

        # 3. Excluded preset driver (vieneu-tts) never overrides built-in default voice
        calls.clear()
        vn_res = await client.post(
            "/api/v1/tts/generate",
            json={
                "model_id": vn_model.id,
                "text": "Câu một. Câu hai.",
                "extra_params": {"sentence_pause_sec": 0.3},
            },
        )
        assert vn_res.status_code == 200
        assert len(calls) == 2
        assert all(c["voice_sample_path"] is None for c in calls)

        # 4. Studio Tools Dialogue locks a separate anchor per speaker when voice_id is None
        calls.clear()
        dlg_res = await client.post(
            "/api/v1/tts/dialogue",
            json={
                "default_model_id": zs_model.id,
                "normalize_lufs": None,
                "output_format": "wav",
                "lines": [
                    {"speaker": "Host", "text": "Host turn one."},
                    {"speaker": "Guest", "text": "Guest turn one."},
                    {"speaker": "Host", "text": "Host turn two."},
                    {"speaker": "Guest", "text": "Guest turn two."},
                ],
            },
        )
        assert dlg_res.status_code == 200
        assert len(calls) == 4
        assert calls[0]["voice_sample_path"] is None
        assert calls[1]["voice_sample_path"] is None
        assert calls[2]["voice_sample_path"] is not None
        assert calls[2]["reference_text"] == "Host turn one."
        assert calls[3]["voice_sample_path"] is not None
        assert calls[3]["reference_text"] == "Guest turn one."
        assert calls[2]["voice_sample_path"] != calls[3]["voice_sample_path"]
        assert not any(p.name.startswith(".prod_anchor_") for p in cfg.outputs_dir.iterdir())


@pytest.mark.asyncio
async def test_dubbing_video_path_security_and_mp4_mux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg") or (
        "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").is_file() else None
    )
    cfg, _ = _setup_mock_engine(tmp_path)
    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    sample_video = tmp_path / "clip.mp4"
    if ffmpeg_bin:
        gen_proc = await asyncio.to_thread(
            subprocess.run,
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=160x120:rate=15",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
                str(sample_video),
            ],
            capture_output=True,
            check=False,
        )
        assert gen_proc.returncode == 0
    else:
        sample_video.write_bytes(b"fake-mp4")

    bad_txt = tmp_path / "notes.txt"
    bad_txt.write_text("not video", encoding="utf-8")

    async with app.router.lifespan_context(app):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        async with app.state.db.session_factory() as session:
            model = ModelRecord(
                hf_repo_id="mock/prod-tts",
                task_type="tts",
                driver_id="mock-prod",
                local_path=str(tmp_path),
            )
            session.add(model)
            await session.commit()
            await session.refresh(model)

        srt_text = "1\n00:00:00,000 --> 00:00:01,500\nHello video dubbing.\n"

        # Non-loopback client cannot reference local video paths
        lan_transport = ASGITransport(app=app, client=("192.168.1.99", 51234))
        async with AsyncClient(transport=lan_transport, base_url="http://127.0.0.1") as lan_client:
            denied = await lan_client.post(
                "/api/v1/dubbing/srt",
                json={
                    "srt_text": srt_text,
                    "default_model_id": model.id,
                    "output_format": "mp4",
                    "video_path": str(sample_video),
                },
            )
            assert denied.status_code == 403

        local_transport = ASGITransport(app=app, client=("127.0.0.1", 51235))
        async with AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as client:
            # Disallowed extension returns 400
            bad_ext = await client.post(
                "/api/v1/dubbing/srt",
                json={
                    "srt_text": srt_text,
                    "default_model_id": model.id,
                    "output_format": "mp4",
                    "video_path": str(bad_txt),
                },
            )
            assert bad_ext.status_code == 400

            # MP4 format without video_path returns 400
            no_video = await client.post(
                "/api/v1/dubbing/srt",
                json={
                    "srt_text": srt_text,
                    "default_model_id": model.id,
                    "output_format": "mp4",
                },
            )
            assert no_video.status_code == 400

            if ffmpeg_bin:
                for mode in ("mute", "duck"):
                    ok = await client.post(
                        "/api/v1/dubbing/srt",
                        json={
                            "srt_text": srt_text,
                            "default_model_id": model.id,
                            "output_format": "mp4",
                            "video_path": str(sample_video),
                            "original_audio_mode": mode,
                            "original_volume": 0.2,
                        },
                    )
                    assert ok.status_code == 200
                    body = ok.json()
                    assert body["is_video"] is True
                    assert body["video_url"] == body["audio_url"]
                    assert Path(body["audio_path"]).is_file()
                assert sample_video.is_file()
