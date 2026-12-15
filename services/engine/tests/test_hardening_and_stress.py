"""Phase 5 Hardening & Stress Tests: LAN multi-key fail-safe, settings redaction, 50-cycle pool."""

from __future__ import annotations

import socket
import sys
import wave
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.core.events import EventBus
from app.core.pool import ModelPool
from app.main import create_app

STRESS_ADAPTER_SOURCE = '''
from pathlib import Path
import struct
import wave
from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

class Adapter(BaseTTSAdapter):
    def load(self, model_dir: str, device: str, config: dict) -> None:
        self._dir = model_dir

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        frames = struct.pack("<" + "h" * 160, *([200] * 160))
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(frames)
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=0.01)

    def unload(self) -> None:
        pass
'''


@pytest.mark.asyncio
async def test_lan_mode_requires_api_key_and_failsafe_on_revoke(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf", lan_mode=False)
    app = create_app(cfg)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        # Cannot enable LAN mode without at least one active API key
        deny_lan = await client.patch("/api/v1/settings", json={"lan_mode": True})
        assert deny_lan.status_code == 400

        # Create API key (plaintext returned once)
        key_res = await client.post("/api/v1/api-keys", json={"name": "Cursor Remote"})
        assert key_res.status_code == 200
        raw_key = key_res.json()["api_key"]
        key_id = key_res.json()["id"]
        assert raw_key.startswith("vs_")

        # Loopback GET /api-keys exposes secret_key for UI copy button, never key_hash
        local_transport = ASGITransport(app=app, client=("127.0.0.1", 55555))
        async with AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as local_c:
            list_res = await local_c.get("/api/v1/api-keys")
            assert list_res.status_code == 200
            items = list_res.json()["api_keys"]
            assert len(items) == 1
            assert items[0]["secret_key"] == raw_key
            assert "api_key" not in items[0]
            assert "key_hash" not in items[0]

        # Enable LAN mode succeeds now and writes network.json
        ok_lan = await client.patch("/api/v1/settings", json={"lan_mode": True})
        assert ok_lan.status_code == 200
        ok_body = ok_lan.json()
        assert ok_body["lan_mode"] is True
        assert ok_body["port"] == 6868
        assert "lan_ip" in ok_body
        assert "lan_url" in ok_body
        assert '"lan_mode": true' in cfg.network_file.read_text(encoding="utf-8")

        # Non-loopback client requires Bearer token and never sees stored secret_key
        lan_transport = ASGITransport(app=app, client=("192.168.1.99", 55555))
        async with AsyncClient(transport=lan_transport, base_url="http://192.168.1.10") as lan_client:
            no_auth = await lan_client.get("/api/v1/system/status")
            assert no_auth.status_code == 401
            with_auth = await lan_client.get(
                "/api/v1/system/status",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert with_auth.status_code == 200
            lan_keys = await lan_client.get(
                "/api/v1/api-keys",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert lan_keys.status_code == 200
            assert lan_keys.json()["api_keys"][0]["secret_key"] is None

        # Revoking the last key auto-disables LAN mode (fail-safe) and updates network.json
        rev_res = await client.delete(f"/api/v1/api-keys/{key_id}")
        assert rev_res.status_code == 200
        assert rev_res.json()["lan_auto_disabled"] is True
        assert rev_res.json()["lan_mode"] is False
        assert '"lan_mode": false' in cfg.network_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_settings_persistence_and_secret_redaction(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    custom_hf = tmp_path / "custom_hf_disk"

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        upd = await client.patch(
            "/api/v1/settings",
            json={
                "hf_home": str(custom_hf),
                "hf_token": "hf_secret_12345",
                "idle_unload_sec": 120,
                "slot_mode": "single",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert Path(body["hf_home"]) == custom_hf.resolve()
        assert body["hf_token_configured"] is True
        assert "hf_secret_12345" not in upd.text
        assert body["idle_unload_sec"] == 120
        assert body["slot_mode"] == "single"


@pytest.mark.asyncio
async def test_pool_50_cycle_stress_single_and_dual_slot(tmp_path: Path) -> None:
    adapter_file = tmp_path / "stress_adapter.py"
    adapter_file.write_text(STRESS_ADAPTER_SOURCE, encoding="utf-8")

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    bus = EventBus()
    sdk_src = Path(__file__).resolve().parents[3] / "packages" / "adapter-sdk" / "src"
    python_exe = Path(sys.executable)

    pool = ModelPool(settings=cfg, event_bus=bus, slot_mode="single", idle_unload_sec=0)
    prev_worker = None
    for idx in range(50):
        # Alternate between two models on single-slot to force 50 real process spawns/evictions
        model_id = f"model_{idx % 2}"
        task_type = "tts" if idx % 2 == 0 else "stt"
        worker = await pool.acquire(
            model_id=model_id,
            hf_repo_id=f"org/{model_id}",
            task_type=task_type,
            driver_id="stress",
            model_dir=str(tmp_path),
            device="cpu",
            python_exe=python_exe,
            adapter_path=adapter_file,
            extra_pythonpath=sdk_src,
        )
        if prev_worker is not None:
            assert not prev_worker.is_alive
        assert worker.is_alive

        wav_path = tmp_path / f"cycle_{idx}.wav"
        res = await worker.call("synthesize", {"text": f"cycle {idx}", "output_path": str(wav_path)})
        assert res["sample_rate"] == 16000
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnframes() == 160
        prev_worker = worker

    # Switch to dual mode and acquire both slots, then unload_all
    await pool.set_slot_mode("dual")
    w_tts = await pool.acquire(
        model_id="dual_tts",
        hf_repo_id="org/dual-tts",
        task_type="tts",
        driver_id="stress",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=python_exe,
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    w_stt = await pool.acquire(
        model_id="dual_stt",
        hf_repo_id="org/dual-stt",
        task_type="stt",
        driver_id="stress",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=python_exe,
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    assert len(pool.status()["slots"]) == 2
    assert w_tts.is_alive and w_stt.is_alive

    # Switching back to single-slot evicts LRU cleanly
    await pool.set_slot_mode("single")
    assert len(pool.status()["slots"]) == 1

    unloaded_count = await pool.unload_all()
    assert unloaded_count == 1
    assert len(pool.status()["slots"]) == 0
    assert not w_tts.is_alive and not w_stt.is_alive
    await pool.stop()


@pytest.mark.asyncio
async def test_custom_port_validation_conflict_and_persistence(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            busy_port = occupied.getsockname()[1]

            conflict = await client.patch("/api/v1/settings", json={"port": busy_port})
            assert conflict.status_code == 409
            assert str(busy_port) in conflict.json()["detail"]
            assert '"port": 6868' in cfg.network_file.read_text(encoding="utf-8")

        bad_range = await client.patch("/api/v1/settings", json={"port": 80})
        assert bad_range.status_code == 422

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            free_port = probe.getsockname()[1]

        ok = await client.patch("/api/v1/settings", json={"port": free_port})
        assert ok.status_code == 200
        assert ok.json()["configured_port"] == free_port
        assert f'"port": {free_port}' in cfg.network_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_storage_stats_clear_outputs_and_clear_hf_token(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        local_transport = ASGITransport(app=app, client=("127.0.0.1", 55555))
        async with AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as client:
            save_tok = await client.patch("/api/v1/settings", json={"hf_token": "hf_abc_123"})
            assert save_tok.status_code == 200
            assert save_tok.json()["hf_token_configured"] is True

            cleared_tok = await client.patch("/api/v1/settings", json={"clear_hf_token": True})
            assert cleared_tok.status_code == 200
            assert cleared_tok.json()["hf_token_configured"] is False

            dummy_wav = cfg.outputs_dir / "sample_out.wav"
            dummy_wav.write_bytes(b"RIFF" + b"\x00" * 508)

            stats = await client.get("/api/v1/system/storage")
            assert stats.status_code == 200
            s_body = stats.json()
            assert s_body["outputs"]["files"] >= 1
            assert s_body["outputs"]["bytes"] >= 512
            assert isinstance(s_body["ffmpeg_available"], bool)

            cleared = await client.post("/api/v1/system/clear-outputs")
            assert cleared.status_code == 200
            c_body = cleared.json()
            assert c_body["deleted_files"] >= 1
            assert c_body["freed_bytes"] >= 512
            assert not dummy_wav.exists()

            after = await client.get("/api/v1/system/storage")
            assert after.status_code == 200
            assert after.json()["outputs"]["files"] == 0

        lan_transport = ASGITransport(app=app, client=("192.168.1.99", 55555))
        async with AsyncClient(transport=lan_transport, base_url="http://192.168.1.10") as lan:
            denied = await lan.post("/api/v1/system/clear-outputs")
            assert denied.status_code == 403
