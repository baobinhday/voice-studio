"""Tests for Capability-Based Bundles, Music Studio drivers/SDK dispatch, Pool eviction & routes."""

from __future__ import annotations

import asyncio
import json
import struct
import sys
import threading
import time
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from voice_studio_sdk import worker_runner
from voice_studio_sdk.base import BaseMusicAdapter, BaseStemAdapter, BaseSVCAdapter
from voice_studio_sdk.schemas import (
    MusicGenerationRequest,
    MusicGenerationResult,
    StemSeparationRequest,
    StemSeparationResult,
    VoiceConversionRequest,
    VoiceConversionResult,
)

from app.config import Settings
from app.core.events import EventBus
from app.core.hardware import HardwareProfile
from app.core.pool import ModelPool
from app.db.models import ModelRecord, VoiceProfile, VoiceSample
from app.hf.catalog import (
    compute_model_dependents,
    resolve_feature_readiness,
    resolve_install_plan,
)
from app.hf.downloader import SecurityApprovalRequiredError, install_bundle_job
from app.hf.inspector import HFInspectResult, HFSecurityReport
from app.main import create_app


def _make_mac_hw() -> HardwareProfile:
    return HardwareProfile(
        os="darwin",
        arch="arm64",
        accelerators=["mlx", "mps", "cpu"],
        preferred_device="mlx",
        preferred_drivers=["mlx-audio", "ace-step", "demucs", "seed-vc"],
        total_ram_bytes=24 * 1024**3,
        available_ram_bytes=16 * 1024**3,
        vram_bytes=24 * 1024**3,
        recommended_slot_mode="dual",
    )


def _write_test_wav(path: Path, duration_sec: float = 0.25, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(sr * duration_sec))
    frames = struct.pack("<" + "h" * n_frames, *([120] * n_frames))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return path


def _fake_model(
    model_id: str,
    repo_id: str,
    task_type: str,
    driver_id: str,
    capabilities: list[str] | None = None,
) -> SimpleNamespace:
    meta = json.dumps({"capabilities": capabilities or []}) if capabilities is not None else "{}"
    return SimpleNamespace(
        id=model_id,
        hf_repo_id=repo_id,
        task_type=task_type,
        driver_id=driver_id,
        metadata_json=meta,
    )


def test_capability_bundle_readiness_and_dependency_resolution() -> None:
    hw = _make_mac_hw()

    # 1. Empty install -> all music bundles missing; Amphion Vevo plan pulls Audio Separator first
    empty_readiness = resolve_feature_readiness(hw, [], None)
    assert empty_readiness["music_core"]["ready"] is False
    assert empty_readiness["music_pro_all"]["ready"] is False
    assert empty_readiness["music_voice_swap"]["ready"] is False
    swap_tasks = [r["task"] for r in empty_readiness["music_voice_swap"]["missing_requirements"]]
    assert swap_tasks == ["stem", "svc"]

    plan_svc = resolve_install_plan(hw, [], None, repo_ids=["amphion/Vevo1.5"])
    assert [p["repo_id"] for p in plan_svc] == [
        "lainlives/audio-separator-models",
        "amphion/Vevo1.5",
    ]

    # 2. Only Audio Separator installed -> stems ready, Amphion Vevo plan skips stem dependency!
    sep = _fake_model("m-stem", "lainlives/audio-separator-models", "stem", "audio-separator")
    r_stem_only = resolve_feature_readiness(hw, [sep], None)
    assert r_stem_only["music_stems"]["ready"] is True
    assert r_stem_only["music_voice_swap"]["ready"] is False
    plan_svc_after_sep = resolve_install_plan(hw, [sep], None, repo_ids=["amphion/Vevo1.5"])
    assert [p["repo_id"] for p in plan_svc_after_sep] == ["amphion/Vevo1.5"]

    # 3. MusicGen Small (instrumental only) & HeartMuLa (vocals + instrumental, no cover/repaint)
    musicgen = _fake_model("m-mg", "facebook/musicgen-small", "music", "transformers")
    r_mg = resolve_feature_readiness(hw, [musicgen, sep], None)
    assert r_mg["music_core"]["ready"] is True
    assert r_mg["music_cover"]["ready"] is False
    assert r_mg["music_repaint"]["ready"] is False

    heartmula = _fake_model("m-hm", "HeartMuLa/HeartMuLa-oss-3B", "music", "heartmula")
    r_hm = resolve_feature_readiness(hw, [heartmula, sep], None)
    assert r_hm["music_core"]["ready"] is True
    assert r_hm["music_repaint"]["ready"] is False
    assert r_hm["music_cover"]["ready"] is False

    # 4. Full 3-model Music Pro (ACE-Step + Audio Separator + Amphion Vevo 1.5) satisfies every bundle
    ace = _fake_model("m-ace", "ACE-Step/Ace-Step1.5", "music", "ace-step")
    svc = _fake_model("m-svc", "amphion/Vevo1.5", "svc", "amphion-vevo")
    r_full = resolve_feature_readiness(hw, [ace, sep, svc], None)
    assert all(bundle["ready"] is True for bundle in r_full.values())


def test_soft_uninstall_dependents_matrix() -> None:
    sep = _fake_model("m-stem-1", "lainlives/audio-separator-models", "stem", "audio-separator")
    svc = _fake_model("m-svc", "amphion/Vevo1.5", "svc", "amphion-vevo")

    # Sole stem model -> warns about Amphion Vevo 1.5, music_stems, and music_voice_swap
    deps_sole = compute_model_dependents(sep, [sep, svc], None)
    assert "amphion/Vevo1.5" in deps_sole["models"]
    assert "music_stems" in deps_sole["features"]
    assert "music_voice_swap" in deps_sole["features"]

    # Second stem model installed -> deleting Audio Separator causes zero breakage warnings
    alt_sep = _fake_model("m-stem-2", "Politrees/audio-separator_UVR", "stem", "audio-separator")
    deps_redundant = compute_model_dependents(sep, [sep, alt_sep, svc], None)
    assert deps_redundant == {"models": [], "features": []}


def test_sdk_dispatch_music_stem_and_svc() -> None:
    class MockMusicAdapter(BaseMusicAdapter):
        def load(self, model_dir: str, device: str, config: dict) -> None:
            pass

        def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
            return MusicGenerationResult(
                audio_path=req.output_path,
                sample_rate=44100,
                duration_sec=req.duration_sec,
                lyrics="[Verse]\nHello",
            )

        def unload(self) -> None:
            pass

    class MockStemAdapter(BaseStemAdapter):
        def load(self, model_dir: str, device: str, config: dict) -> None:
            pass

        def separate_stems(self, req: StemSeparationRequest) -> StemSeparationResult:
            return StemSeparationResult(
                stems={"vocals": f"{req.output_dir}/vocals.wav"},
                sample_rate=44100,
                duration_sec=12.0,
            )

        def unload(self) -> None:
            pass

    class MockSvcAdapter(BaseSVCAdapter):
        def load(self, model_dir: str, device: str, config: dict) -> None:
            pass

        def convert_voice(self, req: VoiceConversionRequest) -> VoiceConversionResult:
            return VoiceConversionResult(
                audio_path=req.output_path,
                sample_rate=44100,
                duration_sec=12.0,
            )

        def unload(self) -> None:
            pass

    res_music, exit_m = worker_runner._dispatch(
        MockMusicAdapter(),
        "generate_music",
        {"prompt": "upbeat lo-fi", "output_path": "/tmp/out.wav", "duration_sec": 30.0},
    )
    assert exit_m is False
    assert res_music["lyrics"] == "[Verse]\nHello"

    res_stem, exit_st = worker_runner._dispatch(
        MockStemAdapter(),
        "separate_stems",
        {"audio_path": "/tmp/in.wav", "output_dir": "/tmp/stems", "stems": 2},
    )
    assert exit_st is False
    assert res_stem["stems"]["vocals"] == "/tmp/stems/vocals.wav"

    res_svc, exit_sv = worker_runner._dispatch(
        MockSvcAdapter(),
        "convert_voice",
        {
            "source_audio_path": "/tmp/vocals.wav",
            "target_voice_path": "/tmp/ref.wav",
            "output_path": "/tmp/swapped.wav",
            "pitch_shift": 4,
        },
    )
    assert exit_sv is False
    assert res_svc["sample_rate"] == 44100


@pytest.mark.asyncio
async def test_pool_exclusive_music_evicts_tts_and_vice_versa(tmp_path: Path) -> None:
    adapter_file = tmp_path / "dummy_tts.py"
    adapter_file.write_text(
        """
from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult
class Adapter(BaseTTSAdapter):
    def load(self, model_dir, device, config): pass
    def synthesize(self, req: SynthesisRequest): return SynthesisResult(audio_path=req.output_path, sample_rate=16000, duration_sec=0.1)
    def unload(self): pass
""",
        encoding="utf-8",
    )
    music_file = tmp_path / "dummy_music.py"
    music_file.write_text(
        """
from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult
class Adapter(BaseMusicAdapter):
    def load(self, model_dir, device, config): pass
    def generate_music(self, req: MusicGenerationRequest): return MusicGenerationResult(audio_path=req.output_path, sample_rate=44100, duration_sec=1.0)
    def unload(self): pass
""",
        encoding="utf-8",
    )

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    sdk_src = Path(__file__).resolve().parents[3] / "packages" / "adapter-sdk" / "src"
    pool = ModelPool(cfg, EventBus(), slot_mode="dual", idle_unload_sec=0)

    await pool.acquire(
        model_id="tts-1",
        hf_repo_id="org/tts",
        task_type="tts",
        driver_id="dummy",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=Path(sys.executable),
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    assert set(pool.status()["slots"].keys()) == {"tts"}

    # Loading a music model evicts existing tts slot exclusively
    await pool.acquire(
        model_id="music-1",
        hf_repo_id="ACE-Step/Ace-Step1.5",
        task_type="music",
        driver_id="ace-step",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=Path(sys.executable),
        adapter_path=music_file,
        extra_pythonpath=sdk_src,
    )
    assert set(pool.status()["slots"].keys()) == {"music"}

    # Loading TTS back evicts the heavy music slot
    await pool.acquire(
        model_id="tts-1",
        hf_repo_id="org/tts",
        task_type="tts",
        driver_id="dummy",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=Path(sys.executable),
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    assert set(pool.status()["slots"].keys()) == {"tts"}
    await pool.stop()


@pytest.mark.asyncio
async def test_install_bundle_job_security_and_skip_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    def _fake_inspect(repo_id: str, hardware: HardwareProfile, hf_token=None):  # type: ignore[no-untyped-def]
        needs_remote = "remote" in repo_id
        return HFInspectResult(
            repo_id=repo_id,
            revision_sha="main",
            pipeline_tag="audio-to-audio",
            task_type="stem" if "audio-separator" in repo_id else "svc",
            recommended_driver="audio-separator" if "audio-separator" in repo_id else "amphion-vevo",
            supported_drivers=["audio-separator", "amphion-vevo"],
            estimated_disk_bytes=100,
            estimated_ram_bytes=200,
            files_count=2,
            security=HFSecurityReport(
                badge="requires_remote_code" if needs_remote else "verified_safe",
                requires_trust_remote_code=needs_remote,
                summary="test",
            ),
        )

    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", _fake_inspect)

    snapshot_calls: list[dict[str, object]] = []

    def _fake_snapshot_download(**kwargs: object) -> str:
        snapshot_calls.append(kwargs)
        target = tmp_path / "hf_snap" / str(kwargs.get("repo_id", "repo")).replace("/", "_")
        target.mkdir(parents=True, exist_ok=True)
        (target / "README.md").write_text("ok", encoding="utf-8")
        return str(target)

    monkeypatch.setattr("app.hf.downloader.snapshot_download", _fake_snapshot_download)

    async with app.router.lifespan_context(app):
        with pytest.raises(SecurityApprovalRequiredError):
            await install_bundle_job(
                plan=[{"repo_id": "org/remote-repo", "name": "remote", "task_type": "svc", "estimated_disk_bytes": 10}],
                bundle_id="test",
                bundle_name="Test",
                trust_remote_code_approved=False,
                settings=cfg,
                db=app.state.db,
                event_bus=app.state.event_bus,
                hardware=app.state.hardware,
                queue=app.state.queue,
            )

        # Verify allow_patterns is forwarded for curated multi-model repos
        _job_id, fut = await install_bundle_job(
            plan=[
                {
                    "repo_id": "lainlives/audio-separator-models",
                    "name": "Audio Separator",
                    "task_type": "stem",
                    "estimated_disk_bytes": 100,
                }
            ],
            bundle_id="music_stems",
            bundle_name="Stems",
            trust_remote_code_approved=False,
            settings=cfg,
            db=app.state.db,
            event_bus=app.state.event_bus,
            hardware=app.state.hardware,
            queue=app.state.queue,
        )
        await fut
        assert len(snapshot_calls) == 1
        assert isinstance(snapshot_calls[0].get("allow_patterns"), list)
        assert "*htdemucs_ft*" in snapshot_calls[0]["allow_patterns"]  # type: ignore[operator]


@pytest.mark.asyncio
async def test_music_routes_424_and_full_pipeline_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    # Mock isolated adapter files for music, stem, svc
    mock_dir = tmp_path / "mock_adapters"
    mock_dir.mkdir(parents=True)
    music_adapter = mock_dir / "music_adapter.py"
    music_adapter.write_text(
        """
import struct, wave
from pathlib import Path
from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult

def _write_wav(p: Path, sr: int = 16000, sec: float = 0.3) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * sec)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n, *([200] * n)))

class Adapter(BaseMusicAdapter):
    def load(self, model_dir, device, config): pass
    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        _write_wav(Path(req.output_path), sec=0.35)
        return MusicGenerationResult(
            audio_path=req.output_path,
            sample_rate=16000,
            duration_sec=0.35,
            seed=42,
            lyrics=req.lyrics or "[Verse]\\nMock lyrics",
            style_tags=req.style_tags or req.prompt,
        )
    def unload(self): pass
""",
        encoding="utf-8",
    )
    stem_adapter = mock_dir / "stem_adapter.py"
    stem_adapter.write_text(
        """
import struct, wave
from pathlib import Path
from voice_studio_sdk import BaseStemAdapter, StemSeparationRequest, StemSeparationResult

def _write_wav(p: Path, sr: int = 16000, sec: float = 0.3) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * sec)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * n, *([150] * n)))

class Adapter(BaseStemAdapter):
    def load(self, model_dir, device, config): pass
    def separate_stems(self, req: StemSeparationRequest) -> StemSeparationResult:
        out_dir = Path(req.output_dir)
        names = ("vocals", "instrumental") if req.stems == 2 else ("vocals", "drums", "bass", "other")
        stems = {}
        for name in names:
            p = out_dir / f"{name}.wav"
            _write_wav(p, sec=0.35)
            stems[name] = str(p)
        return StemSeparationResult(stems=stems, sample_rate=16000, duration_sec=0.35)
    def unload(self): pass
""",
        encoding="utf-8",
    )
    svc_adapter = mock_dir / "svc_adapter.py"
    svc_adapter.write_text(
        """
import struct, wave
from pathlib import Path
from voice_studio_sdk import BaseSVCAdapter, VoiceConversionRequest, VoiceConversionResult

class Adapter(BaseSVCAdapter):
    def load(self, model_dir, device, config): pass
    def convert_voice(self, req: VoiceConversionRequest) -> VoiceConversionResult:
        p = Path(req.output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        n = int(sr * 0.35)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack("<" + "h" * n, *([300] * n)))
        return VoiceConversionResult(audio_path=str(p), sample_rate=sr, duration_sec=0.35)
    def unload(self): pass
""",
        encoding="utf-8",
    )

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        # 1. Bundles endpoint shows missing models initially, and /music/* returns 424
        bundles_res = await client.get("/api/v1/hf/bundles")
        assert bundles_res.status_code == 200
        assert bundles_res.json()["bundles"]["music_pro_all"]["ready"] is False

        gen_424 = await client.post("/api/v1/music/generate", json={"prompt": "Lo-fi beat"})
        assert gen_424.status_code == 424
        assert gen_424.json()["detail"]["code"] == "missing_models"

        swap_424 = await client.post(
            "/api/v1/music/voice-swap",
            data={"voice_id": "v1", "source_track_id": "t1"},
        )
        assert swap_424.status_code == 424
        assert swap_424.json()["detail"]["feature_id"] == "music_voice_swap"

        # 2. Register 3 installed models + 1 voice profile in SQLite and point workers to mocks
        ref_wav = _write_test_wav(tmp_path / "ref_voice.wav", duration_sec=0.5)
        async with app.state.db.session_factory() as session:
            m_music = ModelRecord(
                id="mod-music",
                hf_repo_id="ACE-Step/Ace-Step1.5",
                task_type="music",
                driver_id="ace-step",
                local_path=str(tmp_path),
            )
            m_stem = ModelRecord(
                id="mod-stem",
                hf_repo_id="lainlives/audio-separator-models",
                task_type="stem",
                driver_id="audio-separator",
                local_path=str(tmp_path),
            )
            m_svc = ModelRecord(
                id="mod-svc",
                hf_repo_id="amphion/Vevo1.5",
                task_type="svc",
                driver_id="amphion-vevo",
                local_path=str(tmp_path),
            )
            vp = VoiceProfile(id="singer-1", name="Linh Singer", language="vi")
            vs = VoiceSample(
                id="sample-1",
                voice_id="singer-1",
                audio_path=str(ref_wav),
                duration_sec=0.5,
            )
            session.add_all([m_music, m_stem, m_svc, vp, vs])
            await session.commit()

        from app.workers.manager import load_driver_registry

        real_registry = load_driver_registry(cfg)
        real_registry["ace-step"].adapter_path = music_adapter
        real_registry["audio-separator"].adapter_path = stem_adapter
        real_registry["amphion-vevo"].adapter_path = svc_adapter

        async def _fake_ensure_env(driver, hardware):  # type: ignore[no-untyped-def]
            return Path(sys.executable)

        monkeypatch.setattr("app.core.music.load_driver_registry", lambda _s: real_registry)
        monkeypatch.setattr("app.core.inference.load_driver_registry", lambda _s: real_registry)
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)

        # 3. /hf/bundles now reports 100% ready & /install-bundle returns already_satisfied
        bundles_ready = await client.get("/api/v1/hf/bundles")
        assert bundles_ready.status_code == 200
        assert bundles_ready.json()["bundles"]["music_pro_all"]["ready"] is True

        already_res = await client.post(
            "/api/v1/hf/install-bundle",
            json={"bundle_id": "music_pro_all"},
        )
        assert already_res.status_code == 200
        assert already_res.json()["already_satisfied"] is True

        # 4. Generate song
        gen_res = await client.post(
            "/api/v1/music/generate",
            json={"prompt": "Acoustic rain ballad", "duration_sec": 30},
        )
        assert gen_res.status_code == 200
        track = gen_res.json()["track"]
        track_id = track["id"]
        assert track["mode"] == "create"
        assert Path(track["audio_path"]).is_file()

        # 5. Cover / Remix
        cover_res = await client.post(
            "/api/v1/music/cover",
            data={"source_track_id": track_id, "style_tags": "EDM club remix"},
        )
        assert cover_res.status_code == 200
        assert cover_res.json()["track"]["mode"] == "cover"
        assert cover_res.json()["track"]["parent_track_id"] == track_id

        # 6. Repaint window
        repaint_res = await client.post(
            "/api/v1/music/repaint",
            json={
                "track_id": track_id,
                "repaint_start_sec": 0.05,
                "repaint_end_sec": 0.25,
                "style_tags": "Soft piano bridge",
            },
        )
        assert repaint_res.status_code == 200
        assert repaint_res.json()["track"]["mode"] == "repaint"

        # 7. Separate 2 stems + download stems ZIP + serve individual stem
        stems_res = await client.post(
            "/api/v1/music/stems",
            data={"track_id": track_id, "stems": "2"},
        )
        assert stems_res.status_code == 200
        stems_map = stems_res.json()["track"]["stems"]
        assert set(stems_map.keys()) == {"vocals", "instrumental"}

        stem_audio_res = await client.get(stems_map["vocals"]["audio_url"])
        assert stem_audio_res.status_code == 200

        zip_res = await client.post(f"/api/v1/music/tracks/{track_id}/stems-zip")
        assert zip_res.status_code == 200
        zip_path = cfg.outputs_dir / zip_res.json()["filename"]
        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            assert any(n.endswith("vocals.wav") for n in names)
            assert any(n.endswith("instrumental.wav") for n in names)

        # 8. Singing Voice Swap (reuses stems + converts via Seed-VC + mixes with FFmpeg)
        swap_res = await client.post(
            "/api/v1/music/voice-swap",
            data={
                "voice_id": "singer-1",
                "source_track_id": track_id,
                "pitch_shift": "2",
                "vocal_gain_db": "1.0",
            },
        )
        assert swap_res.status_code == 200
        swapped_track = swap_res.json()["track"]
        assert swapped_track["mode"] == "voice_swap"
        assert swapped_track["voice_id"] == "singer-1"
        assert Path(swapped_track["audio_path"]).is_file()

        # 9. Export MP3 + Delete track
        exp_res = await client.post(
            f"/api/v1/music/tracks/{swapped_track['id']}/export",
            json={"output_format": "mp3"},
        )
        assert exp_res.status_code == 200
        assert (cfg.outputs_dir / exp_res.json()["filename"]).is_file()

        del_res = await client.delete(f"/api/v1/music/tracks/{track_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True


@pytest.mark.asyncio
async def test_catalog_music_suite_filter(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            suite_res = await client.get("/api/v1/hf/catalog", params={"task": "music_suite"})
            assert suite_res.status_code == 200
            suite_items = suite_res.json()["items"]
            assert len(suite_items) >= 3
            suite_tasks = {item["task_type"] for item in suite_items}
            assert suite_tasks <= {"music", "stem", "svc"}
            assert {"music", "stem", "svc"} <= suite_tasks

            tts_res = await client.get("/api/v1/hf/catalog", params={"task": "tts"})
            assert tts_res.status_code == 200
            tts_items = tts_res.json()["items"]
            assert len(tts_items) >= 1
            assert all(item["task_type"] == "tts" for item in tts_items)

            music_res = await client.get("/api/v1/hf/catalog", params={"task": "music"})
            assert music_res.status_code == 200
            music_items = music_res.json()["items"]
            assert len(music_items) >= 1
            assert all(item["task_type"] == "music" for item in music_items)


@pytest.mark.asyncio
async def test_download_pause_resume_and_cancel_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.hf.catalog import ModelCompatibility
    from app.hf.inspector import HFInspectResult, HFSecurityReport

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    pause_incomplete = cfg.hf_home / "models--org--demo-pause" / "blobs" / "part.incomplete"
    pause_incomplete.parent.mkdir(parents=True, exist_ok=True)
    pause_incomplete.write_bytes(b"partial-bytes")

    cancel_incomplete = cfg.hf_home / "models--org--demo-cancel" / "blobs" / "blob.incomplete"
    cancel_incomplete.parent.mkdir(parents=True, exist_ok=True)
    cancel_incomplete.write_bytes(b"partial-bytes")

    def _fake_inspect(
        repo_id: str,
        hardware: HardwareProfile | None = None,
        hf_token: str | None = None,
    ) -> HFInspectResult:
        return HFInspectResult(
            repo_id=repo_id,
            revision_sha="rev123",
            pipeline_tag="text-to-speech",
            task_type="tts",
            recommended_driver="transformers",
            driver_reason="test",
            estimated_disk_bytes=1024 * 1024,
            estimated_ram_bytes=1024 * 1024,
            files_count=2,
            security=HFSecurityReport(
                badge="verified_safe",
                requires_trust_remote_code=False,
                summary="safe",
            ),
            compatibility=ModelCompatibility(
                tier="compatible",
                compatible=True,
                smooth=True,
                reason_code="compatible_device",
                estimated_ram_bytes=1024 * 1024,
                device_budget_bytes=10 * 1024 * 1024,
            ),
        )

    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", _fake_inspect)

    pause_attempts = 0
    attempt_lock = threading.Lock()

    def _fake_snapshot_download(**kwargs: object) -> str:
        repo_id = str(kwargs["repo_id"])
        tqdm_cls = kwargs.get("tqdm_class")
        bar = tqdm_cls(total=1024 * 1024, unit="B", desc="Downloading") if tqdm_cls else None

        if repo_id == "org/demo-pause":
            with attempt_lock:
                nonlocal pause_attempts
                pause_attempts += 1
                attempt = pause_attempts
            if attempt == 1:
                for _ in range(80):
                    if bar is not None:
                        bar.update(1024)
                    time.sleep(0.05)
                raise AssertionError("Expected first attempt of org/demo-pause to be paused")
            target = tmp_path / "hf_snap" / "org_demo_pause"
            target.mkdir(parents=True, exist_ok=True)
            (target / "config.json").write_text("{}", encoding="utf-8")
            return str(target)

        if repo_id == "org/demo-cancel":
            for _ in range(80):
                if bar is not None:
                    bar.update(1024)
                time.sleep(0.05)
            raise AssertionError("Expected org/demo-cancel to be cancelled")

        raise AssertionError(f"Unexpected repo_id: {repo_id}")

    monkeypatch.setattr("app.hf.downloader.snapshot_download", _fake_snapshot_download)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            # 1. Start pauseable download and wait until active in /hf/downloads
            start_res = await client.post("/api/v1/hf/install", json={"repo_id": "org/demo-pause"})
            assert start_res.status_code == 200

            for _ in range(50):
                dl_res = await client.get("/api/v1/hf/downloads")
                assert dl_res.status_code == 200
                active = [d for d in dl_res.json()["downloads"] if d["repo_id"] == "org/demo-pause"]
                if active:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("org/demo-pause did not become active in /hf/downloads")

            # The job is listed before its download starts. Pausing earlier would leave
            # the blocking first attempt to the resumed job.
            for _ in range(250):
                if pause_attempts:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("org/demo-pause did not start downloading")

            # 2. Pause preserves .incomplete blobs and records paused status
            pause_res = await client.post(
                "/api/v1/hf/downloads/pause",
                json={"repo_id": "org/demo-pause"},
            )
            assert pause_res.status_code == 200
            assert pause_res.json()["status"] == "paused"
            assert pause_incomplete.is_file()

            dl_after_pause = await client.get("/api/v1/hf/downloads")
            paused_items = [
                d for d in dl_after_pause.json()["downloads"] if d["repo_id"] == "org/demo-pause"
            ]
            assert len(paused_items) == 1
            assert paused_items[0]["status"] == "paused"

            # 3. Resume completes installation and registers model in DB
            resume_res = await client.post(
                "/api/v1/hf/downloads/resume",
                json={"repo_id": "org/demo-pause"},
            )
            assert resume_res.status_code == 200

            for _ in range(50):
                models_res = await client.get("/api/v1/models")
                assert models_res.status_code == 200
                repos = {m["hf_repo_id"] for m in models_res.json()["models"]}
                if "org/demo-pause" in repos:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("Resumed org/demo-pause did not finish installing")

            # 4. Start second download and cancel -> cleans .incomplete blobs and repo dir
            cancel_start = await client.post(
                "/api/v1/hf/install",
                json={"repo_id": "org/demo-cancel"},
            )
            assert cancel_start.status_code == 200

            for _ in range(50):
                dl_res = await client.get("/api/v1/hf/downloads")
                if any(d["repo_id"] == "org/demo-cancel" for d in dl_res.json()["downloads"]):
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("org/demo-cancel did not become active in /hf/downloads")

            cancel_res = await client.post(
                "/api/v1/hf/downloads/cancel",
                json={"repo_id": "org/demo-cancel"},
            )
            assert cancel_res.status_code == 200
            cancel_body = cancel_res.json()
            assert cancel_body["status"] == "cancelled"
            # The cancelled job cleans up too and may remove the blob first, so the count can be 0.
            assert cancel_body["removed_files"] in (0, 1)
            assert not cancel_incomplete.exists()
            assert not (cfg.hf_home / "models--org--demo-cancel").exists()

            final_downloads = await client.get("/api/v1/hf/downloads")
            assert not any(
                d["repo_id"] == "org/demo-cancel" for d in final_downloads.json()["downloads"]
            )


def test_ace_step_prepare_project_root_links_checkpoints(tmp_path: Path) -> None:
    import importlib.util

    hf_ace = tmp_path / "hf_ace"
    for sub in ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"):
        sub_dir = hf_ace / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "config.json").write_text("{}", encoding="utf-8")

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_adapter_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    project_root, ckpt_root, ckpt_link, tmp_dir = mod._prepare_project_root(hf_ace)
    try:
        assert (project_root / "checkpoints" / "acestep-v15-turbo" / "config.json").is_file()
        resolved_ckpt, dit_name, lm_name = mod._resolve_checkpoint_layout(project_root)
        assert resolved_ckpt == ckpt_root
        assert dit_name == "acestep-v15-turbo"
        assert lm_name == "acestep-5Hz-lm-1.7B"
    finally:
        mod._cleanup_workspace(ckpt_link, tmp_dir)

    assert not project_root.exists()
    assert (hf_ace / "acestep-v15-turbo" / "config.json").is_file()


@pytest.mark.asyncio
async def test_catalog_ace_step_alias_matching(tmp_path: Path) -> None:
    for stored_repo in ("ACE-Step/Ace-Step1.5", "ACE-Music/Ace-Step1.5"):
        cfg = Settings(
            data_dir=tmp_path / stored_repo.replace("/", "_") / "data",
            hf_home=tmp_path / stored_repo.replace("/", "_") / "hf",
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            async with app.state.db.session_factory() as session:
                rec = ModelRecord(
                    id=f"ace-{stored_repo.split('/')[0].lower()}",
                    hf_repo_id=stored_repo,
                    task_type="music",
                    driver_id="ace-step",
                    local_path=str(tmp_path),
                )
                session.add(rec)
                await session.commit()

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                cat_res = await client.get("/api/v1/hf/catalog", params={"task": "music_suite"})
                assert cat_res.status_code == 200
                items = cat_res.json()["items"]
                ace_item = next(i for i in items if i["recommended_driver"] == "ace-step")
                assert ace_item["repo_id"] == "ACE-Music/Ace-Step1.5"
                assert "ACE-Step/Ace-Step1.5" in ace_item["aliases"]
                assert ace_item["installed"] is True
                assert ace_item["installed_model_id"] == rec.id


@pytest.mark.asyncio
async def test_sync_local_hf_cache_registers_complete_and_skips_incomplete_and_deleted(
    tmp_path: Path,
) -> None:
    from app.hf.downloader import sync_local_hf_cache

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")

    # 1. Completed legacy ACE-Step cache snapshot -> auto-discovered under canonical ACE-Music/Ace-Step1.5
    ace_snap = cfg.hf_home / "models--ACE-Step--Ace-Step1.5" / "snapshots" / "sha-ace-1"
    (ace_snap / "acestep-v15-turbo").mkdir(parents=True, exist_ok=True)
    (ace_snap / "acestep-v15-turbo" / "model.safetensors").write_bytes(b"weights")
    refs_dir = cfg.hf_home / "models--ACE-Step--Ace-Step1.5" / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text("sha-ace-1", encoding="utf-8")

    # 2. Incomplete HeartMuLa cache -> must be skipped
    incomplete_root = cfg.hf_home / "models--HeartMuLa--HeartMuLa-oss-3B"
    (incomplete_root / "blobs").mkdir(parents=True, exist_ok=True)
    (incomplete_root / "blobs" / "chunk.incomplete").write_bytes(b"part")
    (incomplete_root / "snapshots" / "sha-hm").mkdir(parents=True, exist_ok=True)
    (incomplete_root / "snapshots" / "sha-hm" / "model.safetensors").write_bytes(b"weights")

    # 3. Non-audio LLM cache -> must be skipped
    llm_snap = cfg.hf_home / "models--org--random-llm" / "snapshots" / "sha-llm"
    llm_snap.mkdir(parents=True, exist_ok=True)
    (llm_snap / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (llm_snap / "model.safetensors").write_bytes(b"weights")

    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            models_res = await client.get("/api/v1/models")
            assert models_res.status_code == 200
            models = models_res.json()["models"]
            assert [m["hf_repo_id"] for m in models] == ["ACE-Music/Ace-Step1.5"]
            ace_id = models[0]["id"]
            assert models[0]["task_type"] == "music"
            assert models[0]["driver_id"] == "ace-step"

            # Deleting marks dismissed -> respect_dismissed=True skips re-adding
            del_res = await client.delete(f"/api/v1/models/{ace_id}")
            assert del_res.status_code == 200

            skipped = await sync_local_hf_cache(
                settings=cfg,
                db=app.state.db,
                hardware=app.state.hardware,
                respect_dismissed=True,
            )
            assert skipped == []

            # Manual rescan ignores dismissed -> re-imports cached model cleanly
            rescan_res = await client.post("/api/v1/hf/rescan")
            assert rescan_res.status_code == 200
            assert rescan_res.json()["count"] == 1
            assert rescan_res.json()["discovered"][0]["hf_repo_id"] == "ACE-Music/Ace-Step1.5"


@pytest.mark.asyncio
async def test_sync_local_hf_cache_ignores_hub_and_rejects_partial_or_unsupported(
    tmp_path: Path,
) -> None:
    from app.db.database import Database
    from app.hf.downloader import sync_local_hf_cache_report

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    cpu_hw = HardwareProfile(
        os="linux",
        arch="x86_64",
        accelerators=["cpu"],
        total_ram_bytes=16 * 1024**3,
        available_ram_bytes=12 * 1024**3,
        preferred_device="cpu",
        preferred_drivers=["transformers", "onnx-gguf"],
        recommended_slot_mode="dual",
    )

    # 1. Even a complete model inside HF_HOME/hub must be completely ignored
    hub_kokoro = cfg.hf_home / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots" / "sha-hub"
    hub_kokoro.mkdir(parents=True, exist_ok=True)
    (hub_kokoro / "config.json").write_text("{}", encoding="utf-8")
    (hub_kokoro / "kokoro-v1_0.pth").write_bytes(b"weights")

    # 2. Catalog entries in HF_HOME without real weights -> rejected ("missing_weights")
    kokoro_cfg_only = cfg.hf_home / "models--hexgrad--Kokoro-82M" / "snapshots" / "sha-cfg"
    kokoro_cfg_only.mkdir(parents=True, exist_ok=True)
    (kokoro_cfg_only / "config.json").write_text("{}", encoding="utf-8")

    whisper_tok_only = (
        cfg.hf_home / "models--openai--whisper-large-v3-turbo" / "snapshots" / "sha-tok"
    )
    whisper_tok_only.mkdir(parents=True, exist_ok=True)
    (whisper_tok_only / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (whisper_tok_only / "tokenizer.json").write_text("{}", encoding="utf-8")

    # 3. Sharded safetensors missing a referenced shard -> rejected ("incomplete_shards")
    sharded_snap = cfg.hf_home / "models--community--whisper-sharded" / "snapshots" / "sha-shard"
    sharded_snap.mkdir(parents=True, exist_ok=True)
    (sharded_snap / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (sharded_snap / "model-00001-of-00002.safetensors").write_bytes(b"part1")
    (sharded_snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    # 4. Auxiliary vocoder / audio tokenizer repos -> rejected ("auxiliary_repo")
    vocos_snap = cfg.hf_home / "models--charactr--vocos-mel-24khz" / "snapshots" / "sha-vocos"
    vocos_snap.mkdir(parents=True, exist_ok=True)
    (vocos_snap / "pytorch_model.bin").write_bytes(b"weights")

    tok_snap = (
        cfg.hf_home / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX" / "snapshots" / "sha1"
    )
    tok_snap.mkdir(parents=True, exist_ok=True)
    (tok_snap / "model.onnx").write_bytes(b"weights")

    # 5. Unsupported TTS architecture & stub onnx-gguf fallback -> rejected
    orpheus_snap = cfg.hf_home / "models--some-org--orpheus-tts" / "snapshots" / "sha-orph"
    orpheus_snap.mkdir(parents=True, exist_ok=True)
    (orpheus_snap / "config.json").write_text('{"model_type": "orpheus"}', encoding="utf-8")
    (orpheus_snap / "model.safetensors").write_bytes(b"weights")

    onnx_tts_snap = cfg.hf_home / "models--some-org--custom-voice-onnx" / "snapshots" / "sha-onnx"
    onnx_tts_snap.mkdir(parents=True, exist_ok=True)
    (onnx_tts_snap / "model.onnx").write_bytes(b"weights")

    # 6. MLX model on non-MLX hardware -> rejected ("requires_apple_silicon")
    mlx_snap = cfg.hf_home / "models--mlx-community--VoxCPM2-4bit" / "snapshots" / "sha-mlx"
    mlx_snap.mkdir(parents=True, exist_ok=True)
    (mlx_snap / "config.json").write_text('{"model_type": "voxcpm"}', encoding="utf-8")
    (mlx_snap / "model.safetensors").write_bytes(b"weights")

    # 7. Valid supported non-catalog Transformers STT model -> accepted!
    valid_whisper = cfg.hf_home / "models--community--whisper-vi-finetune" / "snapshots" / "sha-ok"
    valid_whisper.mkdir(parents=True, exist_ok=True)
    (valid_whisper / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (valid_whisper / "model.safetensors").write_bytes(b"weights")

    report = await sync_local_hf_cache_report(
        settings=cfg,
        db=db,
        hardware=cpu_hw,
        respect_dismissed=False,
    )
    assert report["count"] == 1
    assert report["discovered"][0]["hf_repo_id"] == "community/whisper-vi-finetune"
    assert report["discovered"][0]["task_type"] == "stt"
    assert report["discovered"][0]["driver_id"] == "transformers"

    skipped_by_repo = {item["repo_id"]: item["reason"] for item in report["skipped"]}
    assert "hexgrad/Kokoro-82M" in skipped_by_repo
    assert skipped_by_repo["hexgrad/Kokoro-82M"] == "missing_weights"
    assert skipped_by_repo["openai/whisper-large-v3-turbo"] == "missing_weights"
    assert skipped_by_repo["community/whisper-sharded"] == "incomplete_shards"
    assert skipped_by_repo["charactr/vocos-mel-24khz"] == "auxiliary_repo"
    assert skipped_by_repo["OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"] == "auxiliary_repo"
    assert skipped_by_repo["some-org/orpheus-tts"] == "unsupported_architecture"
    assert skipped_by_repo["some-org/custom-voice-onnx"] == "unsupported_driver"
    assert skipped_by_repo["mlx-community/VoxCPM2-4bit"] == "requires_apple_silicon"
    await db.close()


@pytest.mark.asyncio
async def test_sync_local_hf_cache_auto_prunes_hub_and_repairs_valid_hf_home(
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        hub_kokoro = cfg.hf_home / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots" / "sha1"
        hub_kokoro.mkdir(parents=True, exist_ok=True)
        (hub_kokoro / "config.json").write_text("{}", encoding="utf-8")

        hub_ace = cfg.hf_home / "hub" / "models--ACE-Music--Ace-Step1.5" / "snapshots" / "sha-hub"
        hub_ace.mkdir(parents=True, exist_ok=True)
        (hub_ace / "config.json").write_text("{}", encoding="utf-8")

        hf_home_ace = cfg.hf_home / "models--ACE-Music--Ace-Step1.5" / "snapshots" / "sha-good"
        (hf_home_ace / "acestep-v15-turbo").mkdir(parents=True, exist_ok=True)
        (hf_home_ace / "acestep-v15-turbo" / "model.safetensors").write_bytes(b"weights")

        manual_snap = cfg.hf_home / "models--community--manual-whisper" / "snapshots" / "sha-man"
        manual_snap.mkdir(parents=True, exist_ok=True)
        (manual_snap / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
        (manual_snap / "model.safetensors").write_bytes(b"weights")

        vocos_snap = cfg.hf_home / "models--charactr--vocos-mel-24khz" / "snapshots" / "sha-v"
        vocos_snap.mkdir(parents=True, exist_ok=True)
        (vocos_snap / "pytorch_model.bin").write_bytes(b"weights")

        async with app.state.db.session_factory() as session:
            session.add_all(
                [
                    ModelRecord(
                        hf_repo_id="hexgrad/Kokoro-82M",
                        revision_sha="sha1",
                        task_type="tts",
                        driver_id="kokoro",
                        local_path=str(hub_kokoro),
                        size_bytes=2,
                        status="ready",
                        metadata_json=json.dumps({"discovered_from_cache": True}),
                    ),
                    ModelRecord(
                        hf_repo_id="ACE-Music/Ace-Step1.5",
                        revision_sha="sha-hub",
                        task_type="music",
                        driver_id="ace-step",
                        local_path=str(hub_ace),
                        size_bytes=2,
                        status="ready",
                        metadata_json=json.dumps({"discovered_from_cache": True}),
                    ),
                    ModelRecord(
                        hf_repo_id="community/manual-whisper",
                        revision_sha="sha-man",
                        task_type="stt",
                        driver_id="transformers",
                        local_path=str(manual_snap),
                        size_bytes=9,
                        status="ready",
                        metadata_json="{}",
                    ),
                ]
            )
            await session.commit()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            rescan_res = await client.post("/api/v1/hf/rescan")
            assert rescan_res.status_code == 200
            body = rescan_res.json()
            assert body["count"] == 0
            assert body["pruned_count"] == 1
            assert body["pruned"][0]["hf_repo_id"] == "hexgrad/Kokoro-82M"
            assert body["pruned"][0]["reason"] == "hub_cache_excluded"
            assert hub_kokoro.exists()

            assert body["repaired_count"] == 1
            assert body["repaired"][0]["hf_repo_id"] == "ACE-Music/Ace-Step1.5"
            assert Path(body["repaired"][0]["local_path"]).resolve() == hf_home_ace.resolve()

            assert body["skipped_count"] == 1
            assert body["skipped"][0]["repo_id"] == "charactr/vocos-mel-24khz"
            assert body["skipped"][0]["reason"] == "auxiliary_repo"

            models_res = await client.get("/api/v1/models")
            assert models_res.status_code == 200
            models = {m["hf_repo_id"]: m for m in models_res.json()["models"]}
            assert set(models.keys()) == {"ACE-Music/Ace-Step1.5", "community/manual-whisper"}
            assert Path(models["ACE-Music/Ace-Step1.5"]["local_path"]).resolve() == (
                hf_home_ace.resolve()
            )


def test_ace_step_adapter_load_sets_offline_env_and_checks_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import os
    from types import ModuleType

    hf_ace = tmp_path / "hf_ace"
    for sub in ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"):
        sub_dir = hf_ace / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "config.json").write_text("{}", encoding="utf-8")

    captured: dict[str, object] = {"should_fail": False}

    class _FakeHandler:
        def initialize_service(
            self,
            project_root: str,
            config_path: str,
            device: str,
            **kwargs: object,
        ) -> tuple[str, bool]:
            captured["project_root"] = project_root
            captured["config_path"] = config_path
            captured["device"] = device
            captured["env_project_root"] = os.environ.get("ACESTEP_PROJECT_ROOT")
            captured["env_ckpt_dir"] = os.environ.get("ACESTEP_CHECKPOINT_DIR")
            captured["env_hf_offline"] = os.environ.get("HF_HUB_OFFLINE")
            captured["has_checkpoints_subdir"] = (Path(project_root) / "checkpoints" / config_path).is_dir()
            if captured["should_fail"]:
                return ("boom", False)
            return ("ok", True)

    class _FakeLLM:
        def initialize(self, checkpoint_dir: str, lm_model_path: str, backend: str, **kwargs: object) -> tuple[str, bool]:
            captured["lm_checkpoint_dir"] = checkpoint_dir
            captured["lm_model_path"] = lm_model_path
            captured["lm_backend"] = backend
            return ("ok", True)

    acestep_pkg = ModuleType("acestep")
    handler_mod = ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    llm_mod = ModuleType("acestep.llm_inference")
    llm_mod.LLMHandler = _FakeLLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", llm_mod)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_adapter_offline_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_detect_total_ram_bytes", lambda: 64 * 1024**3)

    adapter = mod.Adapter()
    adapter.load(str(hf_ace), "mlx", {})
    try:
        assert captured["config_path"] == "acestep-v15-turbo"
        assert captured["has_checkpoints_subdir"] is True
        assert captured["env_hf_offline"] == "1"
        assert captured["env_project_root"] == captured["project_root"]
        assert captured["env_ckpt_dir"] == captured["lm_checkpoint_dir"]
        assert captured["lm_backend"] == "mlx"
        assert "HF_HUB_OFFLINE" not in os.environ
    finally:
        adapter.unload()

    captured["should_fail"] = True
    with pytest.raises(RuntimeError, match="ACE-Step DiT initialization failed: boom"):
        adapter.load(str(hf_ace), "cpu", {})


def test_ace_step_mps_oom_and_low_ram_lm_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import os
    from types import ModuleType

    hf_ace = tmp_path / "hf_ace_oom"
    for sub in ("acestep-v15-turbo", "vae", "acestep-5Hz-lm-1.7B"):
        sub_dir = hf_ace / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "config.json").write_text("{}", encoding="utf-8")

    init_calls: list[dict[str, object]] = []
    lm_init_calls: list[dict[str, object]] = []
    gen_calls: list[dict[str, object]] = []
    state: dict[str, object] = {"fail_mps_count": 0, "fail_lm": False}

    class _FakeHandler:
        def initialize_service(
            self,
            project_root: str,
            checkpoint_dir: str,
            config_path: str,
            device: str,
            dtype: str = "float32",
            offload_to_cpu: bool = False,
            offload_dit_to_cpu: bool = False,
            use_mlx_dit: bool = True,
            compile_model: bool = False,
            **kwargs: object,
        ) -> tuple[str, bool]:
            init_calls.append(
                {
                    "device": device,
                    "dtype": dtype,
                    "env_dtype": os.environ.get("ACESTEP_DTYPE"),
                    "offload_to_cpu": offload_to_cpu,
                    "offload_dit_to_cpu": offload_dit_to_cpu,
                    "use_mlx_dit": use_mlx_dit,
                    "compile_model": compile_model,
                }
            )
            rem = int(state["fail_mps_count"])
            if rem > 0 and device == "mps":
                state["fail_mps_count"] = rem - 1
                return (
                    "Error initializing model: MPS backend out of memory (MPS allocated: 10.66 GiB)",
                    False,
                )
            return ("ok", True)

    class _FakeLLM:
        def initialize(self, **kwargs: object) -> tuple[str, bool]:
            lm_init_calls.append(dict(kwargs))
            if state["fail_lm"]:
                return ("MPS backend out of memory during LM load", False)
            return ("ok", True)

    from dataclasses import dataclass

    @dataclass
    class _FakeGenParams:
        task_type: str = ""
        caption: str = ""
        lyrics: str = ""
        instrumental: bool = False
        vocal_language: str = "unknown"
        bpm: int | None = None
        keyscale: str = ""
        duration: float = 60.0
        seed: int = -1
        inference_steps: int = 8
        shift: float = 3.0
        infer_method: str = "ode"
        use_tiled_decode: bool = True
        thinking: bool = False
        use_cot_caption: bool = False
        use_cot_metas: bool = False
        src_audio: str | None = None
        audio_cover_strength: float = 0.65
        repainting_start: float | None = None
        repainting_end: float | None = None

        @property
        def kwargs(self) -> dict[str, object]:
            return {
                "task_type": self.task_type,
                "caption": self.caption,
                "inference_steps": self.inference_steps,
                "shift": self.shift,
                "infer_method": self.infer_method,
                "use_tiled_decode": self.use_tiled_decode,
                "thinking": self.thinking,
            }

    class _FakeGenConfig:
        def __init__(self, batch_size: int = 1, audio_format: str = "wav", **kwargs: object) -> None:
            self.kwargs = {"batch_size": batch_size, "audio_format": audio_format, **kwargs}

    def _fake_generate(dit: object, lm: object, params: _FakeGenParams, cfg: _FakeGenConfig, save_dir: str) -> object:
        gen_calls.append({"lm": lm, **params.kwargs})
        out_wav = Path(save_dir) / "song.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<" + "h" * 1600, *([150] * 1600)))
        return SimpleNamespace(success=True, audios=[{"path": str(out_wav), "seed": 7}])

    acestep_pkg = ModuleType("acestep")
    handler_mod = ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    llm_mod = ModuleType("acestep.llm_inference")
    llm_mod.LLMHandler = _FakeLLM  # type: ignore[attr-defined]
    inf_mod = ModuleType("acestep.inference")
    inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", llm_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", inf_mod)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_adapter_oom_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. 24 GiB M4 Mac: single-copy bfloat16 on MPS (no MLX DiT duplicate, offload text/vae, persistent DiT, no LM preload)
    monkeypatch.setattr(mod, "_detect_total_ram_bytes", lambda: 24 * 1024**3)
    adapter = mod.Adapter()
    adapter.load(str(hf_ace), "mlx", {})
    try:
        assert len(init_calls) == 1
        assert init_calls[0] == {
            "device": "mps",
            "dtype": "bfloat16",
            "env_dtype": "bfloat16",
            "offload_to_cpu": True,
            "offload_dit_to_cpu": False,
            "use_mlx_dit": False,
            "compile_model": False,
        }
        assert os.environ.get("ACESTEP_SAVE_MEMORY") == "1"
        assert os.environ.get("ACESTEP_MLX_VAE_FP16") == "1"
        assert os.environ.get("ACESTEP_MLX_VAE_CHUNK") == "256"
        assert lm_init_calls == []
        assert adapter._lm is None

        # Default generation: Turbo 8 steps + tiled decode + no LM planner
        out1 = tmp_path / "out1.wav"
        adapter.generate_music(
            MusicGenerationRequest(prompt="Lofi chill beat", output_path=str(out1))
        )
        assert out1.is_file()
        assert gen_calls[-1]["lm"] is None
        assert gen_calls[-1]["thinking"] is False
        assert gen_calls[-1]["inference_steps"] == 8
        assert gen_calls[-1]["shift"] == 3.0
        assert gen_calls[-1]["use_tiled_decode"] is True

        # Optional AI Auto-Lyrics enabled -> lazily creates ephemeral LM & cleans up
        out2 = tmp_path / "out2.wav"
        adapter.generate_music(
            MusicGenerationRequest(
                prompt="Summer pop song",
                output_path=str(out2),
                extra_params={"use_lm_planner": True},
            )
        )
        assert len(lm_init_calls) == 1
        assert gen_calls[-1]["lm"] is not None
        assert gen_calls[-1]["thinking"] is True
        assert adapter._lm is None

        # If ephemeral LM hits OOM, falls back cleanly to DiT-only without raising
        state["fail_lm"] = True
        out3 = tmp_path / "out3.wav"
        adapter.generate_music(
            MusicGenerationRequest(
                prompt="Rock ballad",
                output_path=str(out3),
                extra_params={"use_lm_planner": True},
            )
        )
        assert gen_calls[-1]["lm"] is None
        assert gen_calls[-1]["thinking"] is False
    finally:
        adapter.unload()

    # 2. MPS OOM cascade: (mps, offload=True, offload_dit=False) -> (mps, True, True) -> (cpu, True, True)
    init_calls.clear()
    state["fail_mps_count"] = 2
    adapter2 = mod.Adapter()
    adapter2.load(str(hf_ace), "mlx", {})
    try:
        assert [(c["device"], c["offload_to_cpu"], c["offload_dit_to_cpu"]) for c in init_calls] == [
            ("mps", True, False),
            ("mps", True, True),
            ("cpu", True, True),
        ]
    finally:
        adapter2.unload()


def test_ace_step_mps_bf16_hook_and_generate_oom_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MPS bfloat16 handler subclass hook and generate_music() OOM / NaN fallback recovery."""
    import importlib.util
    from dataclasses import dataclass
    from types import ModuleType

    hf_ace = tmp_path / "hf_ace_rt"
    (hf_ace / "acestep-v15-turbo").mkdir(parents=True)
    (hf_ace / "vae").mkdir(parents=True)

    init_calls: list[dict[str, object]] = []
    gen_outcomes: list[object] = [
        SimpleNamespace(success=False, error="MPS backend out of memory (MPS allocated: 9.37 GiB)"),
        SimpleNamespace(success=False, error="MPS backend out of memory on retry"),
        "ok",
        RuntimeError("Generation produced NaN or Inf latents (dtype=torch.bfloat16)"),
        "ok",
    ]
    observed_dtypes_at_load: list[object] = []

    class _FakeHandler:
        def __init__(self) -> None:
            self.dtype = "float32"
            self.device = "cpu"
            self.offload_to_cpu = False
            self.offload_dit_to_cpu = False

        def initialize_service(
            self,
            device: str = "cpu",
            offload_to_cpu: bool = False,
            offload_dit_to_cpu: bool = False,
            **kwargs: object,
        ) -> tuple[str, bool]:
            self.device = device
            self.dtype = "float32"  # Mimic upstream hardcoding float32 on MPS
            self.offload_to_cpu = offload_to_cpu
            self.offload_dit_to_cpu = offload_dit_to_cpu
            self._load_main_model_from_checkpoint()
            init_calls.append(
                {
                    "device": device,
                    "dtype": self.dtype,
                    "offload_to_cpu": offload_to_cpu,
                    "offload_dit_to_cpu": offload_dit_to_cpu,
                }
            )
            return ("ok", True)

        def _load_main_model_from_checkpoint(self) -> None:
            observed_dtypes_at_load.append(self.dtype)

    class _FakeLLM:
        def initialize(self, **kwargs: object) -> tuple[str, bool]:
            return ("ok", True)

    @dataclass
    class _FakeGenParams:
        task_type: str = ""
        caption: str = ""
        lyrics: str = ""
        instrumental: bool = False
        vocal_language: str = "unknown"
        thinking: bool = False
        use_cot_caption: bool = False
        use_cot_metas: bool = False
        use_cot_language: bool = False

    class _FakeGenConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    def _fake_generate(dit: _FakeHandler, lm: object, params: _FakeGenParams, cfg: _FakeGenConfig, save_dir: str) -> object:
        outcome = gen_outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome != "ok":
            return outcome
        out_wav = Path(save_dir) / "song.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<" + "h" * 1600, *([150] * 1600)))
        return SimpleNamespace(success=True, audios=[{"path": str(out_wav), "seed": 11}])

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    acestep_pkg = ModuleType("acestep")
    handler_mod = ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    llm_mod = ModuleType("acestep.llm_inference")
    llm_mod.LLMHandler = _FakeLLM  # type: ignore[attr-defined]
    inf_mod = ModuleType("acestep.inference")
    inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", llm_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", inf_mod)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_rt_fallback_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_detect_total_ram_bytes", lambda: 24 * 1024**3)

    # 1. Initial load switches self.dtype -> bfloat16 via _make_handler_instance, then
    # generate_music() OOMs twice and recovers: (mps, T, F, bf16) -> (mps, T, T, bf16) -> (cpu, T, T, fp32)
    adapter = mod.Adapter()
    adapter.load(str(hf_ace), "mlx", {})
    try:
        assert observed_dtypes_at_load[0] == "bfloat16"
        out1 = tmp_path / "rt_oom.wav"
        res1 = adapter.generate_music(
            MusicGenerationRequest(
                prompt="Acoustic ballad",
                lyrics="[Verse]\nHello world",
                output_path=str(out1),
            )
        )
        assert out1.is_file()
        assert res1.seed == 11
        assert [(c["device"], c["dtype"], c["offload_to_cpu"], c["offload_dit_to_cpu"]) for c in init_calls] == [
            ("mps", "bfloat16", True, False),
            ("mps", "bfloat16", True, True),
            ("cpu", "float32", True, True),
        ]
    finally:
        adapter.unload()

    # 2. MPS bfloat16 NaN/Inf error during generate_music() retries cleanly on MPS float32 + full offload
    init_calls.clear()
    adapter2 = mod.Adapter()
    adapter2.load(str(hf_ace), "mlx", {})
    try:
        out2 = tmp_path / "rt_nan.wav"
        adapter2.generate_music(
            MusicGenerationRequest(
                prompt="Acoustic ballad",
                lyrics="[Verse]\nNaN recovery",
                output_path=str(out2),
            )
        )
        assert out2.is_file()
        assert [(c["device"], c["dtype"], c["offload_to_cpu"], c["offload_dit_to_cpu"]) for c in init_calls] == [
            ("mps", "bfloat16", True, False),
            ("mps", "float32", True, True),
        ]
    finally:
        adapter2.unload()


def test_ace_step_cuda_vram_offload_preampere_dtype_and_oom_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Windows/Linux CUDA VRAM tiering (64 GB RAM + 8 GB VRAM), float16 pre-Ampere, and OOM cascade."""
    import importlib.util
    from types import ModuleType

    hf_ace = tmp_path / "hf_ace_cuda"
    (hf_ace / "acestep-v15-turbo").mkdir(parents=True)
    (hf_ace / "vae").mkdir(parents=True)
    (hf_ace / "acestep-5Hz-lm-1.7B").mkdir(parents=True)

    init_calls: list[dict[str, object]] = []
    state: dict[str, object] = {"fail_cuda_count": 0, "bf16_supported": False}

    class _FakeHandler:
        def initialize_service(
            self,
            device: str = "cpu",
            dtype: str = "float32",
            offload_to_cpu: bool = False,
            **kwargs: object,
        ) -> tuple[str, bool]:
            init_calls.append({"device": device, "dtype": dtype, "offload_to_cpu": offload_to_cpu})
            rem = int(state["fail_cuda_count"])  # type: ignore[arg-type]
            if rem > 0 and device == "cuda":
                state["fail_cuda_count"] = rem - 1
                return ("CUDA out of memory while loading DiT", False)
            return ("ok", True)

    class _FakeLLM:
        def initialize(self, **kwargs: object) -> tuple[str, bool]:
            return ("ok", True)

    acestep_pkg = ModuleType("acestep")
    handler_mod = ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    llm_mod = ModuleType("acestep.llm_inference")
    llm_mod.LLMHandler = _FakeLLM  # type: ignore[attr-defined]
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_bf16_supported=lambda: bool(state["bf16_supported"]),
        get_device_properties=lambda _idx: SimpleNamespace(total_memory=8 * 1024**3),
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", llm_mod)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_cuda_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. 64 GiB system RAM + 8 GiB pre-Ampere CUDA VRAM -> offload_to_cpu=True, float16, no LM preload
    monkeypatch.setattr(mod, "_detect_total_ram_bytes", lambda: 64 * 1024**3)
    adapter = mod.Adapter()
    adapter.load(str(hf_ace), "cuda", {})
    try:
        assert init_calls == [{"device": "cuda", "dtype": "float16", "offload_to_cpu": True}]
        assert adapter._lm is None
    finally:
        adapter.unload()

    # 2. 24 GiB Ampere+ VRAM CUDA OOM cascade: cuda(offload=False) -> cuda(offload=True) -> cpu(float32)
    init_calls.clear()
    state["bf16_supported"] = True
    state["fail_cuda_count"] = 2
    monkeypatch.setattr(
        fake_torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=24 * 1024**3),
    )
    adapter2 = mod.Adapter()
    adapter2.load(str(hf_ace), "cuda", {})
    try:
        assert init_calls == [
            {"device": "cuda", "dtype": "bfloat16", "offload_to_cpu": False},
            {"device": "cuda", "dtype": "bfloat16", "offload_to_cpu": True},
            {"device": "cpu", "dtype": "float32", "offload_to_cpu": True},
        ]
    finally:
        adapter2.unload()


def test_heartmula_cross_platform_dtype_and_oom_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HeartMuLa uses bfloat16 on MPS, float16 on pre-Ampere CUDA, and falls back to CPU fp32 on OOM."""
    import importlib.util
    from types import ModuleType

    model_dir = tmp_path / "hf_heartmula"
    (model_dir / "HeartCodec-oss").mkdir(parents=True)
    (model_dir / "HeartMuLa-oss-3B").mkdir(parents=True)

    load_calls: list[dict[str, object]] = []
    state = {"fail_gpu": False, "mps_avail": True, "cuda_avail": True, "bf16_supported": False}

    class _FakeDev:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.device = _FakeDev  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: bool(state["cuda_avail"]),
        is_bf16_supported=lambda: bool(state["bf16_supported"]),
        empty_cache=lambda: None,
    )
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: bool(state["mps_avail"]))
    )
    fake_torch.mps = SimpleNamespace(empty_cache=lambda: None)  # type: ignore[attr-defined]

    class _FakePipeline:
        @staticmethod
        def from_pretrained(pretrained_path: str, device: _FakeDev, dtype: str, version: str) -> object:
            load_calls.append({"device": device.type, "dtype": dtype, "version": version})
            if state["fail_gpu"] and device.type in {"cuda", "mps"}:
                raise RuntimeError("CUDA out of memory during HeartMuLa load")
            return lambda **kwargs: kwargs

    heartlib_mod = ModuleType("heartlib")
    heartlib_mod.HeartMuLaGenPipeline = _FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "heartlib", heartlib_mod)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "heartmula" / "adapter.py"
    spec = importlib.util.spec_from_file_location("heartmula_cross_plat_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    adapter = mod.Adapter()
    # 1. macOS MPS -> bfloat16 (halves unified RAM usage)
    adapter.load(str(model_dir), "mlx", {})
    assert load_calls[-1] == {"device": "mps", "dtype": "bfloat16", "version": "3B"}
    adapter.unload()

    # 2. Pre-Ampere CUDA -> float16
    adapter.load(str(model_dir), "cuda", {})
    assert load_calls[-1] == {"device": "cuda", "dtype": "float16", "version": "3B"}
    adapter.unload()

    # 3. CUDA OOM -> automatic CPU float32 fallback
    load_calls.clear()
    state["fail_gpu"] = True
    adapter.load(str(model_dir), "cuda", {})
    assert load_calls == [
        {"device": "cuda", "dtype": "float16", "version": "3B"},
        {"device": "cpu", "dtype": "float32", "version": "3B"},
    ]
    adapter.unload()


def test_model_pool_auto_eviction_and_models_ram_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ModelPool evicts warm TTS/STT under tight RAM for stem/svc and preserves dual-slot otherwise."""

    async def _run() -> None:
        settings = Settings(
            data_dir=tmp_path / "data",
            hf_home=tmp_path / "hf",
            envs_dir=tmp_path / "envs",
            outputs_dir=tmp_path / "outputs",
            voices_dir=tmp_path / "voices",
        )
        settings.ensure_dirs()
        bus = EventBus()
        pool = ModelPool(settings=settings, event_bus=bus, slot_mode="dual", idle_unload_sec=0)

        terminated: list[str] = []

        class _FakeWorker:
            def __init__(self, python_exe: Path, adapter_path: Path, env: dict[str, str], extra_pythonpath: Path | None = None) -> None:
                self._alive = False
                self.label = adapter_path.stem

            @property
            def is_alive(self) -> bool:
                return self._alive

            async def start(self) -> None:
                self._alive = True

            async def call(self, method: str, params: dict[str, object], timeout: float = 120.0) -> dict[str, object]:
                return {"ok": True}

            async def terminate(self) -> None:
                self._alive = False
                terminated.append(self.label)

        monkeypatch.setattr("app.core.pool.WorkerProcess", _FakeWorker)
        fake_py = tmp_path / "python"
        fake_py.write_text("", encoding="utf-8")

        # Plentiful RAM: TTS + STT coexist cleanly in dual-slot mode
        monkeypatch.setattr(
            "app.core.pool.psutil.virtual_memory",
            lambda: SimpleNamespace(percent=40.0, available=16 * 1024**3, total=32 * 1024**3),
        )
        await pool.acquire(
            model_id="tts-1",
            hf_repo_id="hexgrad/Kokoro-82M",
            task_type="tts",
            driver_id="kokoro",
            model_dir=str(tmp_path),
            device="cpu",
            python_exe=fake_py,
            adapter_path=tmp_path / "tts_adapter.py",
            estimated_ram_bytes=1 * 1024**3,
        )
        await pool.acquire(
            model_id="stt-1",
            hf_repo_id="Systran/faster-whisper-small",
            task_type="stt",
            driver_id="faster-whisper",
            model_dir=str(tmp_path),
            device="cpu",
            python_exe=fake_py,
            adapter_path=tmp_path / "stt_adapter.py",
            estimated_ram_bytes=1 * 1024**3,
        )
        assert set(pool.status()["slots"].keys()) == {"tts", "stt"}

        # Tight RAM when acquiring Stem/SVC -> auto-evicts TTS & STT first
        monkeypatch.setattr(
            "app.core.pool.psutil.virtual_memory",
            lambda: SimpleNamespace(percent=84.0, available=3 * 1024**3, total=16 * 1024**3),
        )
        await pool.acquire(
            model_id="svc-1",
            hf_repo_id="amphion/Vevo1.5",
            task_type="svc",
            driver_id="amphion-vevo",
            model_dir=str(tmp_path),
            device="cpu",
            python_exe=fake_py,
            adapter_path=tmp_path / "svc_adapter.py",
            estimated_ram_bytes=4 * 1024**3,
        )
        assert set(pool.status()["slots"].keys()) == {"svc"}
        assert "tts_adapter" in terminated and "stt_adapter" in terminated
        await pool.stop()

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_models_endpoint_includes_estimated_ram_bytes(tmp_path: Path) -> None:
    """Verify GET /api/v1/models returns estimated_ram_bytes for frontend Memory Guard."""
    settings = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        envs_dir=tmp_path / "envs",
        outputs_dir=tmp_path / "outputs",
        voices_dir=tmp_path / "voices",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    hf_repo_id="ACE-Music/Ace-Step1.5",
                    revision_sha="main",
                    task_type="music",
                    driver_id="ace-step",
                    local_path=str(tmp_path / "ace"),
                    size_bytes=int(4.8 * 1024**3),
                    status="ready",
                )
            )
            await session.commit()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            resp = await client.get("/api/v1/models")
            assert resp.status_code == 200
            models = resp.json()["models"]
            assert len(models) == 1
            assert models[0]["estimated_ram_bytes"] == int(6.0 * 1024**3)


def test_compute_max_music_duration_and_lyrics_estimator() -> None:
    """Verify hardware/driver duration caps and lyrics+BPM auto-duration estimation."""
    from app.core.music import compute_max_music_duration_sec, estimate_lyrics_duration_sec

    gib = 1024**3
    mac_16 = HardwareProfile(
        os="darwin", arch="arm64", accelerators=["mps", "cpu"],
        preferred_device="mps", preferred_drivers=[],
        total_ram_bytes=16 * gib, available_ram_bytes=10 * gib, vram_bytes=16 * gib,
        recommended_slot_mode="single",
    )
    mac_24 = _make_mac_hw()
    linux_64 = HardwareProfile(
        os="linux", arch="x86_64", accelerators=["cuda", "cpu"],
        preferred_device="cuda", preferred_drivers=[],
        total_ram_bytes=64 * gib, available_ram_bytes=48 * gib, vram_bytes=24 * gib,
        recommended_slot_mode="dual",
    )
    win_8gb_vram = HardwareProfile(
        os="win32", arch="x86_64", accelerators=["cuda", "cpu"],
        preferred_device="cuda", preferred_drivers=[],
        total_ram_bytes=24 * gib, available_ram_bytes=16 * gib, vram_bytes=8 * gib,
        recommended_slot_mode="dual",
    )

    assert compute_max_music_duration_sec(mac_16, "ace-step") == 180
    assert compute_max_music_duration_sec(mac_24, "ace-step") == 240
    assert compute_max_music_duration_sec(linux_64, "ace-step") == 360
    assert compute_max_music_duration_sec(win_8gb_vram, "ace-step") == 180
    assert compute_max_music_duration_sec(linux_64, "transformers") == 30
    assert compute_max_music_duration_sec(linux_64, "heartmula") == 240

    assert estimate_lyrics_duration_sec("", instrumental=True, max_sec=240) == 60.0
    assert estimate_lyrics_duration_sec("   ", instrumental=False, max_sec=30) == 30.0

    short_lyrics = "[Verse]\nChiều nay mưa rơi nhẹ trên phố\nAnh nhớ em thật nhiều"
    short_est = estimate_lyrics_duration_sec(short_lyrics, bpm=90, max_sec=240)
    assert 30.0 <= short_est <= 90.0

    fast_est = estimate_lyrics_duration_sec(
        "\n".join([f"[Verse {i}]\nLine one two three four five six" for i in range(6)]),
        bpm=160,
        max_sec=240,
    )
    slow_est = estimate_lyrics_duration_sec(
        "\n".join([f"[Verse {i}]\nLine one two three four five six" for i in range(6)]),
        bpm=70,
        max_sec=240,
    )
    assert slow_est > fast_est

    long_song = "\n".join(
        ["[Intro]"] + [f"Sáng nay nắng ấm tràn qua phố nhỏ dòng thứ {i}" for i in range(90)] + ["[Outro]"]
    )
    assert estimate_lyrics_duration_sec(long_song, max_sec=240) == 240.0
    assert estimate_lyrics_duration_sec(long_song, max_sec=180) == 180.0

    # Calibrated singing pace: 20-line ballad (~160 words) at 90 BPM should estimate ~2:20-3:05
    ballad_20 = "\n".join(
        ["[Intro]", "[Verse]"]
        + ["Chiều nay mưa rơi nhẹ trên phố vắng" for _ in range(10)]
        + ["[Chorus]"]
        + ["Hát lên đi cho gió cuốn mây trôi" for _ in range(10)]
        + ["[Outro]"]
    )
    ballad_est = estimate_lyrics_duration_sec(ballad_20, bpm=90, max_sec=240)
    assert 140.0 <= ballad_est <= 185.0


def test_apply_vocal_style_tags() -> None:
    """Verify vocal style tag injection across male/female/duet/choir/auto/instrumental."""
    from app.core.music import apply_vocal_style_tags

    assert apply_vocal_style_tags("V-Pop ballad", "auto") == "V-Pop ballad"
    assert apply_vocal_style_tags("V-Pop ballad", None) == "V-Pop ballad"
    assert apply_vocal_style_tags("V-Pop ballad", "male") == "V-Pop ballad, male lead vocal"
    assert apply_vocal_style_tags("V-Pop ballad", "female") == "V-Pop ballad, female lead vocal"
    assert apply_vocal_style_tags("V-Pop ballad", "duet") == "V-Pop ballad, male and female duet vocals"
    assert apply_vocal_style_tags("V-Pop ballad", "choir") == "V-Pop ballad, choir, layered group vocals"
    assert apply_vocal_style_tags("V-Pop ballad", "duet", instrumental=True) == "V-Pop ballad"
    assert (
        apply_vocal_style_tags("V-Pop, male and female duet vocals", "duet")
        == "V-Pop, male and female duet vocals"
    )


@pytest.mark.asyncio
async def test_music_generate_auto_duration_resolves_for_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /api/v1/music/generate with duration_sec=None computes lyrics duration for worker."""
    from app.core.music import estimate_lyrics_duration_sec

    settings = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        envs_dir=tmp_path / "envs",
        outputs_dir=tmp_path / "outputs",
        voices_dir=tmp_path / "voices",
    )
    app = create_app(settings)
    captured_params: dict[str, object] = {}

    class _FakeWorker:
        async def call(self, method: str, params: dict[str, object], timeout: float = 120.0) -> dict[str, object]:
            captured_params.update(params)
            out_wav = _write_test_wav(Path(str(params["output_path"])), duration_sec=0.2)
            return {
                "audio_path": str(out_wav),
                "sample_rate": 16000,
                "duration_sec": float(params["duration_sec"]),
                "lyrics": params["lyrics"],
                "style_tags": params["style_tags"],
            }

    async def _fake_acquire(*args: object, **kwargs: object) -> _FakeWorker:
        return _FakeWorker()

    monkeypatch.setattr("app.core.music._acquire_worker", _fake_acquire)

    sample_lyrics = (
        "[Intro]\n\n"
        "[Verse]\n"
        "Chiều mưa rơi nhẹ trên con phố quen\n"
        "Ánh đèn vàng hắt hiu bên khung cửa sổ\n"
        "Tìm lại chút bình yên trong giai điệu cũ\n"
        "[Chorus]\n"
        "Hát lên đi cho gió cuốn mây trôi\n"
        "Những kỷ niệm sẽ mãi không phai nhòa\n"
        "[Outro]"
    )

    async with app.router.lifespan_context(app):
        app.state.hardware = _make_mac_hw()
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    hf_repo_id="ACE-Music/Ace-Step1.5",
                    revision_sha="main",
                    task_type="music",
                    driver_id="ace-step",
                    local_path=str(tmp_path / "ace"),
                    size_bytes=int(4.8 * 1024**3),
                    status="ready",
                )
            )
            await session.commit()

        expected = estimate_lyrics_duration_sec(sample_lyrics, bpm=92, max_sec=240)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            resp = await client.post(
                "/api/v1/music/generate",
                json={
                    "prompt": "",
                    "lyrics": sample_lyrics,
                    "style_tags": "Acoustic ballad",
                    "instrumental": False,
                    "bpm": 92,
                    "duration_sec": None,
                    "vocal_style": "duet",
                },
            )
            assert resp.status_code == 200
            assert captured_params["duration_sec"] == expected
            assert captured_params["style_tags"] == "Acoustic ballad, male and female duet vocals"
            assert resp.json()["track"]["duration_sec"] == expected
            assert resp.json()["track"]["style_tags"] == "Acoustic ballad, male and female duet vocals"


def test_ace_step_tag_normalization_and_sequential_lm_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stacked tag collapsing, audio-code trimming, and sequential Phase 1->Phase 2 LM execution."""
    import importlib.util
    from dataclasses import dataclass
    from types import ModuleType

    hf_ace = tmp_path / "hf_ace_seq"
    (hf_ace / "acestep-v15-turbo").mkdir(parents=True)
    (hf_ace / "vae").mkdir(parents=True)
    (hf_ace / "acestep-5Hz-lm-1.7B").mkdir(parents=True)

    events: list[str] = []
    lm_calls: list[dict[str, object]] = []
    dit_calls: list[dict[str, object]] = []

    class _FakeModel:
        def __init__(self) -> None:
            self.device = "cpu"

        def to(self, device: object, dtype: object = None) -> _FakeModel:
            dev_str = str(device)
            self.device = dev_str
            events.append(f"model_to:{dev_str}")
            return self

    class _FakeTensor:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def to(self, device: object, dtype: object = None) -> _FakeTensor:
            return _FakeTensor(str(device))

    class _FakeHandler:
        def __init__(self) -> None:
            self.dtype = "bfloat16"
            self.model = _FakeModel()
            self.silence_latent = _FakeTensor("mps")

        def initialize_service(self, device: str = "cpu", **kwargs: object) -> tuple[str, bool]:
            self.model.device = device
            events.append(f"dit_init:{device}")
            return ("ok", True)

    class _FakeLLM:
        def initialize(self, **kwargs: object) -> tuple[str, bool]:
            events.append("lm_init")
            return ("ok", True)

        def generate_with_stop_condition(self, **kwargs: object) -> dict[str, object]:
            events.append("lm_generate")
            lm_calls.append(dict(kwargs))
            # Emit 1300 codes (260s @ 5Hz) so max_duration_sec=240 clamps to 1200 codes (240.0s)
            codes = "".join(f"<|audio_code_{i}|>" for i in range(1300))
            return {
                "success": True,
                "audio_codes": codes,
                "metadata": {"duration": 260, "bpm": 88, "keyscale": "D minor"},
            }

        def unload(self) -> None:
            events.append("lm_unload")

    @dataclass
    class _FakeGenParams:
        task_type: str = ""
        caption: str = ""
        lyrics: str = ""
        instrumental: bool = False
        vocal_language: str = "unknown"
        bpm: int | None = None
        keyscale: str = ""
        duration: float = 60.0
        seed: int = -1
        audio_codes: str = ""
        thinking: bool = False
        use_cot_caption: bool = False
        use_cot_metas: bool = False
        use_cot_language: bool = False
        audio_cover_strength: float = 0.65

    class _FakeGenConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    def _fake_generate(
        dit: _FakeHandler,
        lm: object,
        params: _FakeGenParams,
        cfg: _FakeGenConfig,
        save_dir: str,
    ) -> object:
        events.append("dit_generate")
        dit_calls.append(
            {
                "lm": lm,
                "model_device": dit.model.device,
                "lyrics": params.lyrics,
                "audio_codes_len": len(params.audio_codes.split("<|audio_code_")) - 1,
                "thinking": params.thinking,
                "cover_strength": params.audio_cover_strength,
                "duration": params.duration,
                "bpm": params.bpm,
                "keyscale": params.keyscale,
            }
        )
        out_wav = Path(save_dir) / "seq.wav"
        _write_test_wav(out_wav, duration_sec=0.2)
        return SimpleNamespace(success=True, audios=[{"path": str(out_wav), "seed": 5}])

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    acestep_pkg = ModuleType("acestep")
    handler_mod = ModuleType("acestep.handler")
    handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    llm_mod = ModuleType("acestep.llm_inference")
    llm_mod.LLMHandler = _FakeLLM  # type: ignore[attr-defined]
    inf_mod = ModuleType("acestep.inference")
    inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.llm_inference", llm_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", inf_mod)

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "ace_step" / "adapter.py"
    spec = importlib.util.spec_from_file_location("ace_step_seq_test", adapter_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_detect_total_ram_bytes", lambda: 24 * 1024**3)

    stacked_lyrics = (
        "[Intro]\n[Ethereal Chants]\nNam Mo Phat\n\n"
        "[Bridge]\n[Epic Build-up]\n[Choir and Duet joined]\nCau nguyen binh an\n"
        "[Whispering]\nLoi thi tham"
    )
    normalized = mod._normalize_lyrics_tags(stacked_lyrics)
    assert "[Intro - Ethereal Chants]" in normalized
    assert "[Bridge - Epic Build-up, Choir and Duet joined]" in normalized
    assert "[Whispering]" in normalized

    trimmed, count = mod._trim_audio_codes("".join(f"<|audio_code_{i}|>" for i in range(15)), 10)
    assert count == 10
    assert trimmed.endswith("<|audio_code_9|>")

    adapter = mod.Adapter()
    adapter.load(str(hf_ace), "mlx", {})
    try:
        out = tmp_path / "seq_song.wav"
        res = adapter.generate_music(
            MusicGenerationRequest(
                prompt="",
                lyrics=stacked_lyrics,
                style_tags="Buddhist chant duet",
                duration_sec=200.0,
                language="vi",
                output_path=str(out),
                extra_params={
                    "use_lm_planner": True,
                    "auto_duration": True,
                    "max_duration_sec": 240,
                },
            )
        )
        assert out.is_file()
        assert res.lyrics == stacked_lyrics
        assert events == [
            "dit_init:mps",
            "model_to:cpu",
            "lm_init",
            "lm_generate",
            "lm_unload",
            "model_to:mps",
            "dit_generate",
        ]
        assert lm_calls[0]["use_cot_caption"] is False
        assert lm_calls[0]["use_cot_language"] is False
        assert lm_calls[0]["use_cot_metas"] is True
        assert lm_calls[0]["target_duration"] is None
        assert lm_calls[0]["lyrics"] == normalized
        assert dit_calls[0]["lm"] is None
        assert dit_calls[0]["model_device"] == "mps"
        assert dit_calls[0]["audio_codes_len"] == 1200
        assert dit_calls[0]["duration"] == 240.0
        assert dit_calls[0]["cover_strength"] == 1.0
        assert dit_calls[0]["thinking"] is False
        assert dit_calls[0]["bpm"] == 88
        assert dit_calls[0]["keyscale"] == "D minor"
    finally:
        adapter.unload()
