"""Tests for Phase 4 Multi-track Timeline CRUD, FFmpeg BGM ducking mixdown, Mute/Solo, and LUFS."""

from __future__ import annotations

import math
import shutil
import struct
import wave
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app


def _write_tone_wav(path: Path, freq: float, duration_sec: float, sr: int = 24000, amp: int = 9000) -> None:
    count = int(sr * duration_sec)
    frames = struct.pack(
        "<" + "h" * count,
        *[int(amp * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(count)],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)


@pytest.mark.asyncio
async def test_timeline_crud_mix_ducking_mute_solo_and_export(tmp_path: Path) -> None:
    if not (shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").is_file()):
        pytest.skip("ffmpeg binary not installed")

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    voice_src = tmp_path / "voice.wav"
    bgm_src = tmp_path / "bgm.wav"
    _write_tone_wav(voice_src, freq=440.0, duration_sec=0.6)
    _write_tone_wav(bgm_src, freq=220.0, duration_sec=1.5, amp=5000)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        # 1. Create project
        create_res = await client.post("/api/v1/projects", json={"name": "Demo Timeline"})
        assert create_res.status_code == 200
        proj = create_res.json()
        project_id = proj["id"]
        assert len(proj["tracks"]) == 2

        # 2. Upload assets
        up_voice = await client.post(
            f"/api/v1/projects/{project_id}/upload-audio",
            files={"file": ("voice.wav", voice_src.read_bytes(), "audio/wav")},
        )
        assert up_voice.status_code == 200
        voice_asset = up_voice.json()

        up_bgm = await client.post(
            f"/api/v1/projects/{project_id}/upload-audio",
            files={"file": ("bgm.wav", bgm_src.read_bytes(), "audio/wav")},
        )
        assert up_bgm.status_code == 200
        bgm_asset = up_bgm.json()

        # 3. Save tracks & clips
        tracks = [
            {
                "name": "Voice 1",
                "track_type": "voice",
                "gain_db": 0.0,
                "pan": -0.2,
                "muted": False,
                "solo": False,
                "clips": [
                    {
                        "label": "Line 1",
                        "audio_path": voice_asset["audio_path"],
                        "start_sec": 0.3,
                        "offset_sec": 0.0,
                        "duration_sec": voice_asset["duration_sec"],
                        "fade_in_sec": 0.05,
                        "fade_out_sec": 0.05,
                        "gain_db": 0.0,
                    }
                ],
            },
            {
                "name": "Background Music",
                "track_type": "bgm",
                "gain_db": -6.0,
                "pan": 0.0,
                "muted": False,
                "solo": False,
                "clips": [
                    {
                        "label": "BGM",
                        "audio_path": bgm_asset["audio_path"],
                        "start_sec": 0.0,
                        "offset_sec": 0.0,
                        "duration_sec": bgm_asset["duration_sec"],
                        "fade_in_sec": 0.1,
                        "fade_out_sec": 0.2,
                        "gain_db": 0.0,
                    }
                ],
            },
        ]
        save_res = await client.put(
            f"/api/v1/projects/{project_id}",
            json={"name": "Demo Timeline v2", "tracks": tracks},
        )
        assert save_res.status_code == 200
        assert save_res.json()["name"] == "Demo Timeline v2"
        assert len(save_res.json()["tracks"][0]["clips"]) == 1

        # 4. Export MP3 with BGM sidechain ducking + -16 LUFS
        exp_mp3 = await client.post(
            f"/api/v1/projects/{project_id}/export",
            json={
                "output_format": "mp3",
                "normalize_lufs": -16.0,
                "bgm_ducking": True,
            },
        )
        assert exp_mp3.status_code == 200
        exp_data = exp_mp3.json()
        assert Path(exp_data["audio_path"]).is_file()
        assert exp_data["duration_sec"] >= 1.3

        # 5. Export WAV with solo on Voice track only (duration should match voice ~0.9s)
        solo_tracks = [dict(tracks[0], solo=True), dict(tracks[1], solo=False)]
        exp_solo = await client.post(
            f"/api/v1/projects/{project_id}/export",
            json={
                "output_format": "wav",
                "normalize_lufs": None,
                "bgm_ducking": False,
                "tracks": solo_tracks,
            },
        )
        assert exp_solo.status_code == 200
        assert exp_solo.json()["duration_sec"] < 1.2


@pytest.mark.asyncio
async def test_timeline_export_rejects_paths_outside_outputs_root(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    outside_file = tmp_path / "outside_secret.wav"
    _write_tone_wav(outside_file, freq=440.0, duration_sec=0.2)
    missing_outside = tmp_path / "nonexistent_secret.wav"

    sibling_dir = tmp_path / "outputs_evil"
    sibling_file = sibling_dir / "x.wav"
    _write_tone_wav(sibling_file, freq=330.0, duration_sec=0.2)

    nested_dir = cfg.outputs_dir / "stems_sub"
    nested_clip = nested_dir / "clip.wav"
    _write_tone_wav(nested_clip, freq=520.0, duration_sec=0.25)

    escape_link = cfg.outputs_dir / "escape_link.wav"
    symlink_supported = False
    try:
        escape_link.symlink_to(outside_file)
        symlink_supported = True
    except OSError:
        symlink_supported = False

    def _track_with(audio_path: str) -> list[dict[str, object]]:
        return [
            {
                "name": "Voice 1",
                "track_type": "voice",
                "clips": [
                    {
                        "label": "Clip",
                        "audio_path": audio_path,
                        "start_sec": 0.0,
                        "offset_sec": 0.0,
                        "duration_sec": 0.2,
                    }
                ],
            }
        ]

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        create_res = await client.post("/api/v1/projects", json={"name": "Containment Test"})
        assert create_res.status_code == 200
        project_id = create_res.json()["id"]

        # 1. Absolute existing outside path
        res_existing = await client.post(
            f"/api/v1/projects/{project_id}/export",
            json={"output_format": "wav", "tracks": _track_with(str(outside_file))},
        )
        assert res_existing.status_code == 400
        assert res_existing.json() == {"detail": "Invalid clip audio path"}

        # 2. Absolute non-existent outside path (must match byte-for-byte to avoid existence oracle)
        res_missing = await client.post(
            f"/api/v1/projects/{project_id}/export",
            json={"output_format": "wav", "tracks": _track_with(str(missing_outside))},
        )
        assert res_missing.status_code == 400
        assert res_missing.content == res_existing.content

        # 3. Relative traversal & sibling prefix bypass
        for bad_path in ("../outside_secret.wav", str(sibling_file)):
            res_bad = await client.post(
                f"/api/v1/projects/{project_id}/export",
                json={"output_format": "wav", "tracks": _track_with(bad_path)},
            )
            assert res_bad.status_code == 400
            assert res_bad.content == res_existing.content

        # 4. Symlink inside outputs_dir pointing outside
        if symlink_supported:
            for link_ref in ("escape_link.wav", str(escape_link)):
                res_link = await client.post(
                    f"/api/v1/projects/{project_id}/export",
                    json={"output_format": "wav", "tracks": _track_with(link_ref)},
                )
                assert res_link.status_code == 400
                assert res_link.content == res_existing.content

        # 5. DB-stored outside path exported with tracks=None
        save_res = await client.put(
            f"/api/v1/projects/{project_id}",
            json={"name": "Containment Test", "tracks": _track_with(str(outside_file))},
        )
        assert save_res.status_code == 200
        res_db = await client.post(
            f"/api/v1/projects/{project_id}/export",
            json={"output_format": "wav"},
        )
        assert res_db.status_code == 400
        assert res_db.content == res_existing.content

        # 6. Valid nested clip inside outputs_dir passes path containment
        if shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").is_file():
            res_valid = await client.post(
                f"/api/v1/projects/{project_id}/export",
                json={
                    "output_format": "wav",
                    "normalize_lufs": None,
                    "bgm_ducking": False,
                    "tracks": _track_with("stems_sub/clip.wav"),
                },
            )
            assert res_valid.status_code == 200
            assert Path(res_valid.json()["audio_path"]).is_file()
