"""Tests for PriorityJobQueue ordering, ModelPool LRU eviction, and real JSON-RPC Worker IPC."""

from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path

import pytest

from app.config import Settings
from app.core.events import EventBus
from app.core.pool import ModelPool
from app.core.queue import PriorityJobQueue

MOCK_ADAPTER_SOURCE = '''
from pathlib import Path
import struct
import wave
from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

class Adapter(BaseTTSAdapter):
    def __init__(self) -> None:
        self.loaded_dir = None

    def load(self, model_dir: str, device: str, config: dict) -> None:
        print("noisy third-party log should go to stderr!")
        self.loaded_dir = model_dir

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        frames = struct.pack("<" + "h" * 160, *([0] * 160))
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(frames)
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=0.01)

    def unload(self) -> None:
        self.loaded_dir = None
'''


@pytest.mark.asyncio
async def test_priority_queue_orders_p0_before_p2() -> None:
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()
    execution_order: list[str] = []
    gate = asyncio.Event()

    async def blocker() -> dict[str, str]:
        await gate.wait()
        execution_order.append("blocker")
        return {"ok": "blocker"}

    async def batch_job() -> dict[str, str]:
        execution_order.append("batch")
        return {"ok": "batch"}

    async def dictation_job() -> dict[str, str]:
        execution_order.append("dictation")
        return {"ok": "dictation"}

    _, f_blocker = queue.submit("blocker", 1, blocker)
    await asyncio.sleep(0.02)  # let blocker start running
    _, f_batch = queue.submit("batch", 2, batch_job)
    _, f_dict = queue.submit("dictation", 0, dictation_job)

    gate.set()
    await asyncio.gather(f_blocker, f_batch, f_dict)
    await queue.stop()

    assert execution_order == ["blocker", "dictation", "batch"]


@pytest.mark.asyncio
async def test_real_worker_ipc_and_slot_eviction(tmp_path: Path) -> None:
    adapter_file = tmp_path / "mock_adapter.py"
    adapter_file.write_text(MOCK_ADAPTER_SOURCE, encoding="utf-8")

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    bus = EventBus()
    sdk_src = Path(__file__).resolve().parents[3] / "packages" / "adapter-sdk" / "src"

    # Single-slot mode must evict TTS model when STT/another model is acquired
    pool = ModelPool(settings=cfg, event_bus=bus, slot_mode="single", idle_unload_sec=0)
    python_exe = Path(sys.executable)

    w1 = await pool.acquire(
        model_id="m1",
        hf_repo_id="org/tts-1",
        task_type="tts",
        driver_id="mock",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=python_exe,
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    out_wav = tmp_path / "out.wav"
    res = await w1.call("synthesize", {"text": "xin chao", "output_path": str(out_wav)})
    assert out_wav.is_file()
    assert res["sample_rate"] == 16000
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnframes() == 160

    # Acquire second model in single-slot mode -> evicts w1
    w2 = await pool.acquire(
        model_id="m2",
        hf_repo_id="org/stt-2",
        task_type="stt",
        driver_id="mock",
        model_dir=str(tmp_path),
        device="cpu",
        python_exe=python_exe,
        adapter_path=adapter_file,
        extra_pythonpath=sdk_src,
    )
    assert not w1.is_alive
    assert w2.is_alive
    assert len(pool.status()["slots"]) == 1

    await pool.stop()
    assert not w2.is_alive


def test_sanitized_env_and_vieneu_adapter_low_ram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.machinery
    import importlib.util
    import struct
    import types

    from voice_studio_sdk import AdapterManifest, SynthesisRequest

    from app.core.hardware import HardwareProfile
    from app.workers.manager import DriverSpec, EnvProvisioner, build_sanitized_env

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    env = build_sanitized_env(cfg)
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    if sys.platform == "darwin":
        assert env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.7"
        assert env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] == "0.35"

    # Verify EnvProvisioner triggers rebuild when manifest version != .provisioned marker
    venv_dir = cfg.envs_dir / "vieneu-tts"
    py_path = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_text("", encoding="utf-8")
    (venv_dir / ".provisioned").write_text("1.0.0", encoding="utf-8")

    called_cmds: list[list[str]] = []

    async def _fake_run_cmd(cmd: list[str]) -> None:
        called_cmds.append(cmd)
        py_path.parent.mkdir(parents=True, exist_ok=True)
        py_path.write_text("", encoding="utf-8")

    monkeypatch.setattr("app.workers.manager._run_cmd", _fake_run_cmd)
    prov = EnvProvisioner(cfg)
    driver = DriverSpec(
        manifest=AdapterManifest(id="vieneu-tts", name="VieNeu", version="2.0.0", python="3.12"),
        adapter_path=tmp_path / "adapter.py",
        is_builtin=True,
    )
    hw = HardwareProfile(
        os="darwin",
        arch="arm64",
        accelerators=["mlx", "mps", "cpu"],
        preferred_device="mps",
        preferred_drivers=["vieneu-tts"],
        total_ram_bytes=24 * 1024**3,
        available_ram_bytes=12 * 1024**3,
        recommended_slot_mode="dual",
    )
    asyncio.run(prov.ensure_env(driver, hw))
    assert len(called_cmds) == 2  # venv recreated + packages upgraded
    assert (venv_dir / ".provisioned").read_text(encoding="utf-8") == "2.0.0"

    # Verify vieneu_tts adapter uses Vieneu with CPU/ONNX codec and preset voice fallback
    init_calls: list[dict[str, object]] = []

    class _FakeVieneu:
        def __init__(
            self,
            backbone_repo: str = "",
            backbone_device: str = "cpu",
            codec_device: str = "cpu",
        ) -> None:
            init_calls.append(
                {
                    "backbone_repo": backbone_repo,
                    "backbone_device": backbone_device,
                    "codec_device": codec_device,
                }
            )
            self._default_voice = "Hải Đăng"
            self._preset_voices = {
                "Binh": {"description": "Nam Bắc"},
                "Hải Đăng": {
                    "description": "Nam · Bắc · Phong cách tự nhiên",
                    "aliases": ["Minh Quân Pro"],
                },
                "Adam bựa": {"description": "Nam · Bắc · Phong cách tự nhiên"},
            }
            self._voice_aliases = {"Minh Quân Pro": "Hải Đăng"}

        def list_preset_voices(self) -> list[tuple[str, str]]:
            return [
                ("Nam Bắc", "Binh"),
                ("Hải Đăng — Nam · Bắc · Phong cách tự nhiên", "Hải Đăng"),
                ("Adam bựa — Nam · Bắc · Phong cách tự nhiên", "Adam bựa"),
            ]

        def get_preset_voice(self, voice_id: str) -> dict[str, str]:
            if voice_id not in self._preset_voices:
                raise ValueError(f"Voice '{voice_id}' not found")
            return {"id": voice_id}

        def infer(self, text: str, voice=None, ref_audio=None, ref_text=None):  # type: ignore[no-untyped-def]
            assert text == "Xin chào"
            assert voice in ({"id": "Binh"}, {"id": "Hải Đăng"}, {"id": "Adam bựa"})
            self.last_voice = voice
            return [0.0, 0.1, -0.1]

        def save(self, audio, path: str) -> None:  # type: ignore[no-untyped-def]
            frames = struct.pack("<hhh", 0, 1000, -1000)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(frames)

    fake_mod = types.ModuleType("vieneu")
    fake_mod.Vieneu = _FakeVieneu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vieneu", fake_mod)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **_kwargs: "model.onnx")
    # The non-GGUF repo below needs torch to look installed.
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: (
            importlib.machinery.ModuleSpec("torch", loader=None)
            if name == "torch"
            else real_find_spec(name, package)
        ),
    )

    adapter_path = Path(__file__).resolve().parents[1] / "drivers" / "vieneu_tts" / "adapter.py"
    spec = importlib.util.spec_from_file_location("test_vieneu_adapter", adapter_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    adapter = mod.Adapter()
    adapter.load(
        str(tmp_path),
        "mps",
        {"hf_repo_id": "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"},
    )
    assert init_calls[0]["backbone_repo"] == "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"
    assert init_calls[0]["backbone_device"] == "cpu"
    assert init_calls[0]["codec_device"] == "cpu"

    # Also verify non-GGUF repo ID passes canonical namespace/repo_name (never local snapshot path)
    adapter.load(
        "/Users/example/.cache/huggingface/models--pnnbao-ump--VieNeu-TTS/snapshots/abc123",
        "mps",
        {"hf_repo_id": "pnnbao-ump/VieNeu-TTS"},
    )
    assert init_calls[1]["backbone_repo"] == "pnnbao-ump/VieNeu-TTS"
    assert init_calls[1]["codec_device"] == "cpu"

    out_wav = tmp_path / "vieneu_test.wav"
    res = adapter.synthesize(SynthesisRequest(text="Xin chào", output_path=str(out_wav)))
    assert out_wav.is_file()
    assert res.sample_rate == 24000
    assert [v["id"] for v in adapter.list_voices()] == ["Binh", "Hải Đăng", "Adam bựa"]
    assert adapter.list_voices()[1]["is_default"] is True
    assert adapter.list_voices()[1]["description"] == "Nam · Bắc · Phong cách tự nhiên"

    # Supports both canonical Vietnamese SDK keys and folded ASCII slugs / aliases
    for requested, expected in (
        ("Adam bựa", "Adam bựa"),
        ("adam_bua", "Adam bựa"),
        ("hai_dang", "Hải Đăng"),
        ("minh_quan_pro", "Hải Đăng"),
    ):
        res_preset = adapter.synthesize(
            SynthesisRequest(
                text="Xin chào",
                output_path=str(out_wav),
                extra_params={"preset_voice_id": requested},
            )
        )
        assert res_preset.sample_rate == 24000
        assert adapter._engine.last_voice == {"id": expected}
    adapter.unload()


@pytest.mark.asyncio
async def test_model_preset_voices_discovery_and_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace

    from httpx import ASGITransport, AsyncClient

    from app.core.inference import synthesize_to_wav_unlocked
    from app.db.models import ModelRecord
    from app.main import create_app

    model_dir = tmp_path / "vieneu_local"
    model_dir.mkdir(parents=True)
    (model_dir / "voices.json").write_text(
        json.dumps(
            {
                "default_voice": "Tuyen",
                "presets": {
                    "Binh": {"description": "Nam miền Bắc"},
                    "Tuyen": {"description": "Nam miền Trung"},
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        async with app.state.db.session_factory() as session:
            rec = ModelRecord(
                id="m_vieneu",
                hf_repo_id="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
                revision_sha="abc123",
                task_type="tts",
                driver_id="vieneu-tts",
                local_path=str(model_dir),
                size_bytes=1024,
                trust_remote_code_approved=False,
                status="ready",
            )
            session.add(rec)
            await session.commit()

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            resp = await client.get("/api/v1/models/m_vieneu/voices")
            assert resp.status_code == 200
            body = resp.json()
            assert body["source"] == "manifest"
            assert [v["id"] for v in body["voices"]] == ["Binh", "Tuyen"]
            assert body["voices"][0]["is_default"] is False
            assert body["voices"][1]["is_default"] is True

        captured_calls: list[dict[str, object]] = []

        class _FakeWorker:
            async def call(self, method: str, params: dict[str, object], timeout: float = 300.0):
                captured_calls.append({"method": method, "params": params})
                out_path = Path(str(params["output_path"]))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(out_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    wf.writeframes(b"\x00\x00" * 240)
                return {"audio_path": str(out_path), "sample_rate": 24000, "duration_sec": 0.01}

        async def _fake_ensure_env(*_args, **_kwargs):
            return Path(sys.executable)

        async def _fake_acquire(*_args, **_kwargs):
            return _FakeWorker()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        fake_state = SimpleNamespace(
            db=app.state.db,
            settings=app.state.settings,
            hardware=app.state.hardware,
            provisioner=app.state.provisioner,
            pool=app.state.pool,
        )
        res = await synthesize_to_wav_unlocked(
            fake_state,
            model_id_or_repo="m_vieneu",
            text="Xin chào",
            voice_id_or_name="preset:Tuyen",
            record_history=False,
        )
        assert res["sample_rate"] == 24000
        assert captured_calls[0]["params"]["extra_params"] == {"preset_voice_id": "Tuyen"}
        assert captured_calls[0]["params"]["voice_sample_path"] is None

        # Verify VieNeu-TTS-v3-Turbo prefers authoritative SDK voices_v3_turbo.json over gguf/voices/manifest.json
        turbo_snap = (
            cfg.hf_home
            / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo"
            / "snapshots"
            / "b5daee79"
        )
        (turbo_snap / "gguf" / "voices").mkdir(parents=True)
        (turbo_snap / "gguf" / "voices" / "manifest.json").write_text(
            json.dumps(
                {
                    "default": "minh_quan_pro",
                    "voices": [
                        {
                            "id": "minh_quan_pro",
                            "name": "Minh Quân Pro",
                            "label": "⭐ Minh Quân Pro — Nam · Bắc · Phong cách tự nhiên",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        sdk_assets = cfg.envs_dir / "vieneu-tts" / "lib" / "python3.12" / "site-packages" / "vieneu" / "assets"
        sdk_assets.mkdir(parents=True)
        (sdk_assets / "voices_v3_turbo.json").write_text(
            json.dumps(
                {
                    "default_voice": "Hải Đăng",
                    "presets": {
                        "Adam bựa": {"description": "Nam · Bắc · Phong cách tự nhiên"},
                        "Hải Đăng": {"description": "Nam · Bắc · Phong cách tự nhiên"},
                    },
                }
            ),
            encoding="utf-8",
        )
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_vieneu_turbo",
                    hf_repo_id="pnnbao-ump/VieNeu-TTS-v3-Turbo",
                    revision_sha="b5daee79",
                    task_type="tts",
                    driver_id="vieneu-tts",
                    local_path=str(turbo_snap),
                    size_bytes=2048,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            await session.commit()

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            turbo_resp = await client.get("/api/v1/models/m_vieneu_turbo/voices")
            assert turbo_resp.status_code == 200
            turbo_body = turbo_resp.json()
            assert turbo_body["source"] == "manifest"
            assert [v["id"] for v in turbo_body["voices"]] == ["Adam bựa", "Hải Đăng"]
            assert turbo_body["voices"][0]["is_default"] is False
            assert turbo_body["voices"][1]["is_default"] is True

        # Verify live loaded worker takes priority over disk manifest
        class _LiveWorker:
            is_alive = True

            async def call(self, method: str, params: dict[str, object], timeout: float = 15.0):
                assert method == "list_voices"
                return {
                    "voices": [
                        {"id": "Hải Đăng", "name": "Hải Đăng", "description": "Live", "is_default": True}
                    ]
                }

        monkeypatch.setattr(app.state.pool, "get_loaded_worker", lambda mid: _LiveWorker() if mid == "m_vieneu_turbo" else None)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            live_resp = await client.get("/api/v1/models/m_vieneu_turbo/voices")
            assert live_resp.status_code == 200
            assert live_resp.json()["source"] == "worker"
            assert live_resp.json()["voices"][0]["id"] == "Hải Đăng"


def test_worker_runner_releases_accelerator_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import ModuleType, SimpleNamespace

    from voice_studio_sdk import worker_runner

    calls: list[str] = []

    fake_mlx_core = ModuleType("mlx.core")
    fake_mlx_core.clear_cache = lambda: calls.append("mlx.clear_cache")  # type: ignore[attr-defined]
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: calls.append("torch.cuda.empty_cache"),
    )
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    worker_runner._release_accelerator_memory()
    assert calls == ["mlx.clear_cache", "torch.cuda.empty_cache"]


@pytest.mark.asyncio
async def test_pool_recycle_threshold_and_ram_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    pool = ModelPool(settings=cfg, event_bus=EventBus(), slot_mode="dual", idle_unload_sec=0)

    class _DummyWorker:
        is_alive = True

    from app.core.pool import LoadedSlot

    pool._slots["tts"] = LoadedSlot(
        model_id="m_long",
        hf_repo_id="org/m-long",
        task_type="tts",
        driver_id="mlx-audio",
        worker=_DummyWorker(),  # type: ignore[arg-type]
    )

    monkeypatch.setattr("app.core.pool.psutil.virtual_memory", lambda: SimpleNamespace(percent=90.0))
    # Should not recycle before 5 chunks even under high RAM
    for _ in range(4):
        assert pool.record_chunk_and_should_recycle("m_long", max_chunks=10, ram_percent_limit=85.0) is False
    # At chunk 5 with 90% RAM -> recycle triggers
    assert pool.record_chunk_and_should_recycle("m_long", max_chunks=10, ram_percent_limit=85.0) is True

    # Under normal RAM, triggers strictly at max_chunks
    pool._slots["tts"].chunks_processed = 0
    monkeypatch.setattr("app.core.pool.psutil.virtual_memory", lambda: SimpleNamespace(percent=40.0))
    assert pool.record_chunk_and_should_recycle("m_long", max_chunks=3, ram_percent_limit=85.0) is False
    assert pool.record_chunk_and_should_recycle("m_long", max_chunks=3, ram_percent_limit=85.0) is False
    assert pool.record_chunk_and_should_recycle("m_long", max_chunks=3, ram_percent_limit=85.0) is True


@pytest.mark.asyncio
async def test_queue_progress_meta_and_mid_run_cancel() -> None:
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()
    started = asyncio.Event()

    async def long_job() -> dict[str, str]:
        started.set()
        await asyncio.sleep(5)
        return {"ok": "never"}

    job_state, future = queue.submit("tts_generate", 1, long_job)
    await started.wait()

    queue.update_progress(job_state.id, 0.25, {"chunk": 2, "total_chunks": 8})
    assert job_state.progress == 0.25
    assert job_state.meta == {"chunk": 2, "total_chunks": 8}

    assert queue.cancel(job_state.id) is True
    assert queue.is_cancelled(job_state.id) is True
    with pytest.raises(asyncio.CancelledError):
        await future

    await queue.stop()

