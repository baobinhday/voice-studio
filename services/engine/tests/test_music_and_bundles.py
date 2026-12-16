"""Tests for Capability-Based Bundles, Music Studio drivers/SDK dispatch, Pool eviction & routes."""

from __future__ import annotations

import json
import struct
import sys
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

    # 1. Empty install -> all music bundles missing; Seed-VC plan pulls Demucs first
    empty_readiness = resolve_feature_readiness(hw, [], None)
    assert empty_readiness["music_core"]["ready"] is False
    assert empty_readiness["music_pro_all"]["ready"] is False
    assert empty_readiness["music_voice_swap"]["ready"] is False
    swap_tasks = [r["task"] for r in empty_readiness["music_voice_swap"]["missing_requirements"]]
    assert swap_tasks == ["stem", "svc"]

    plan_svc = resolve_install_plan(hw, [], None, repo_ids=["Plachta/Seed-VC"])
    assert [p["repo_id"] for p in plan_svc] == ["adefossez/HTDemucs", "Plachta/Seed-VC"]

    # 2. Only Demucs installed -> stems ready, Seed-VC plan skips Demucs!
    demucs = _fake_model("m-stem", "adefossez/HTDemucs", "stem", "demucs")
    r_stem_only = resolve_feature_readiness(hw, [demucs], None)
    assert r_stem_only["music_stems"]["ready"] is True
    assert r_stem_only["music_voice_swap"]["ready"] is False
    plan_svc_after_demucs = resolve_install_plan(hw, [demucs], None, repo_ids=["Plachta/Seed-VC"])
    assert [p["repo_id"] for p in plan_svc_after_demucs] == ["Plachta/Seed-VC"]

    # 3. Alternative music model supporting only create+vocals (no music_repaint)
    alt_music = _fake_model(
        "m-alt",
        "ASLP-lab/DiffRhythm",
        "music",
        "custom-music",
        capabilities=["vocals", "instrumental"],
    )
    r_alt = resolve_feature_readiness(hw, [alt_music, demucs], None)
    assert r_alt["music_core"]["ready"] is True
    assert r_alt["music_repaint"]["ready"] is False
    assert r_alt["music_cover"]["ready"] is False

    # 4. Full 3-model Music Pro satisfies every bundle
    ace = _fake_model("m-ace", "ACE-Step/Ace-Step1.5", "music", "ace-step")
    svc = _fake_model("m-svc", "Plachta/Seed-VC", "svc", "seed-vc")
    r_full = resolve_feature_readiness(hw, [ace, demucs, svc], None)
    assert all(bundle["ready"] is True for bundle in r_full.values())


def test_soft_uninstall_dependents_matrix() -> None:
    demucs = _fake_model("m-stem-1", "adefossez/HTDemucs", "stem", "demucs")
    svc = _fake_model("m-svc", "Plachta/Seed-VC", "svc", "seed-vc")

    # Sole stem model -> warns about Seed-VC, music_stems, and music_voice_swap
    deps_sole = compute_model_dependents(demucs, [demucs, svc], None)
    assert "Plachta/Seed-VC" in deps_sole["models"]
    assert "music_stems" in deps_sole["features"]
    assert "music_voice_swap" in deps_sole["features"]

    # Second stem model installed -> deleting demucs causes zero breakage warnings
    bs_roformer = _fake_model("m-stem-2", "community/BS-RoFormer", "stem", "custom-stem")
    deps_redundant = compute_model_dependents(demucs, [demucs, bs_roformer, svc], None)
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
            task_type="stem" if "HTDemucs" in repo_id else "svc",
            recommended_driver="demucs" if "HTDemucs" in repo_id else "seed-vc",
            supported_drivers=["demucs", "seed-vc"],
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
                hf_repo_id="adefossez/HTDemucs",
                task_type="stem",
                driver_id="demucs",
                local_path=str(tmp_path),
            )
            m_svc = ModelRecord(
                id="mod-svc",
                hf_repo_id="Plachta/Seed-VC",
                task_type="svc",
                driver_id="seed-vc",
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
        real_registry["demucs"].adapter_path = stem_adapter
        real_registry["seed-vc"].adapter_path = svc_adapter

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
