# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Tests for Phase 1 hybrid native worker routing, runtimes, notifications, and pinned ModelPool."""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from voice_studio_sdk import AdapterManifest

from app.config import Settings
from app.core.events import EventBus
from app.core.hardware import HardwareProfile
from app.core.pool import LoadedSlot, ModelPool
from app.hf.inspector import _build_security_report, _select_driver
from app.workers.manager import (
    DriverSpec,
    EnvProvisioner,
    WorkerProcess,
    acquire_driver_worker,
    build_sanitized_env,
    load_driver_registry,
    resolve_native_binary_for_driver,
)
from app.workers.runtimes import (
    detect_local_model_format,
    is_format_compatible_with_native_binary,
    resolve_espeak_ng_dylib,
    resolve_ort_dylib,
    verify_file_sha256,
)

FAKE_NATIVE_WORKER = f"""#!{sys.executable}
import json
import sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "ping":
        res = {{"status": "ok"}}
    elif method == "load":
        res = {{"loaded": True}}
    elif method == "synthesize":
        notif = {{"jsonrpc": "2.0", "method": "notifications/progress", "params": {{"stage": "gen", "progress": 0.5}}}}
        sys.stdout.write(json.dumps(notif) + "\\n")
        sys.stdout.flush()
        res = {{"audio_path": msg["params"]["output_path"], "sample_rate": 24000, "duration_sec": 0.5}}
    elif method == "unload":
        res = {{"unloaded": True}}
    elif method == "shutdown":
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": {{"shutdown": True}}}}) + "\\n")
        sys.stdout.flush()
        break
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": "unknown"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": req_id, "result": res}}) + "\\n")
    sys.stdout.flush()
"""


def _write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _test_hw() -> HardwareProfile:
    return HardwareProfile(
        os="darwin",
        arch="arm64",
        accelerators=["mlx", "mps", "cpu"],
        preferred_device="mps",
        preferred_drivers=["zerotts", "faster-whisper"],
        total_ram_bytes=24 * 1024**3,
        available_ram_bytes=12 * 1024**3,
        recommended_slot_mode="dual",
    )


def test_detect_local_model_format_and_compatibility(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx_m"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "text_encoder.onnx").write_bytes(b"onnx")
    assert detect_local_model_format(onnx_dir) == "onnx"
    assert is_format_compatible_with_native_binary("vs-worker-onnx", "onnx") is True
    assert is_format_compatible_with_native_binary("vs-worker-whisper", "onnx") is False

    gguf_dir = tmp_path / "gguf_m"
    gguf_dir.mkdir()
    (gguf_dir / "model.gguf").write_bytes(b"GGUF")
    assert detect_local_model_format(gguf_dir) == "gguf"
    assert is_format_compatible_with_native_binary("vs-worker-gguf", "gguf") is True

    ggml_dir = tmp_path / "ggml_m"
    ggml_dir.mkdir()
    (ggml_dir / "whisper-custom.bin").write_bytes(b"lmgg\x01\x00\x00\x00")
    assert detect_local_model_format(ggml_dir) == "ggml_whisper"
    assert is_format_compatible_with_native_binary("vs-worker-whisper", "ggml_whisper") is True

    ct2_dir = tmp_path / "ct2_m"
    ct2_dir.mkdir()
    (ct2_dir / "model.bin").write_bytes(b"\x00\x01\x02\x03")
    (ct2_dir / "vocabulary.json").write_text("{}", encoding="utf-8")
    assert detect_local_model_format(ct2_dir) == "ctranslate2"
    assert is_format_compatible_with_native_binary("vs-worker-whisper", "ctranslate2") is False

    pt_dir = tmp_path / "pt_m"
    pt_dir.mkdir()
    (pt_dir / "model.safetensors").write_bytes(b"st")
    assert detect_local_model_format(pt_dir) == "pytorch"

    v3_dir = tmp_path / "v3_turbo"
    (v3_dir / "gguf").mkdir(parents=True)
    (v3_dir / "onnx").mkdir(parents=True)
    (v3_dir / "gguf" / "vieneu-v3-turbo-q8_0.gguf").write_bytes(
        b"GGUF\x03\x00\x00\x00general.architecture\x00audiocpp"
    )
    (v3_dir / "onnx" / "vieneu_prefill.onnx").write_bytes(b"onnx")
    assert detect_local_model_format(v3_dir) == "onnx"
    assert is_format_compatible_with_native_binary("vs-worker-gguf", "onnx") is False
    assert is_format_compatible_with_native_binary("vs-worker-onnx", "onnx") is True

    from app.workers.runtimes import is_vieneu_v3_onnx_dir

    assert is_vieneu_v3_onnx_dir(v3_dir) is True

    llama_dir = tmp_path / "llama_gguf"
    llama_dir.mkdir()
    (llama_dir / "model.gguf").write_bytes(
        b"GGUF\x03\x00\x00\x00general.architecture\x00qwen2"
    )
    assert detect_local_model_format(llama_dir) == "gguf"
    assert is_format_compatible_with_native_binary("vs-worker-gguf", "gguf") is True


def test_native_manifest_without_adapter_and_env_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drivers_dir = tmp_path / "drivers"
    native_drv = drivers_dir / "pure_native"
    native_drv.mkdir(parents=True)
    (native_drv / "manifest.yaml").write_text(
        'id: pure-native\n'
        'name: Pure Native Worker\n'
        'version: "1.0.0"\n'
        'task: stt\n'
        'runtime: native\n'
        'native_binary: vs-worker-whisper\n',
        encoding="utf-8",
    )

    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        drivers_dir=drivers_dir,
    )
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    assert "pure-native" in registry
    assert registry["pure-native"].adapter_path is None

    bin_name = "vs-worker-whisper.exe" if sys.platform == "win32" else "vs-worker-whisper"
    fake_bin = _write_executable(cfg.runtimes_dir / "bin" / bin_name, FAKE_NATIVE_WORKER)
    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "empty_workers"))

    ggml_dir = tmp_path / "ggml_model"
    ggml_dir.mkdir()
    (ggml_dir / "ggml-large-v3-turbo-q5_0.bin").write_bytes(b"lmgg\x00\x00\x00\x00")

    prov = EnvProvisioner(cfg)
    assert prov.is_env_ready(registry["pure-native"], model_dir=ggml_dir) is True
    resolved = asyncio.run(prov.ensure_env(registry["pure-native"], _test_hw(), model_dir=ggml_dir))
    assert resolved == fake_bin
    assert not (cfg.envs_dir / "pure-native").exists()

    # Incompatible CTranslate2 layout must not pick vs-worker-whisper
    ct2_dir = tmp_path / "ct2_model"
    ct2_dir.mkdir()
    (ct2_dir / "model.bin").write_bytes(b"ct2")
    (ct2_dir / "vocabulary.json").write_text("{}", encoding="utf-8")
    assert resolve_native_binary_for_driver(registry["pure-native"], ct2_dir, cfg) is None


def test_ort_dylib_env_and_sha256_verification(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    lib_name = (
        "onnxruntime.dll"
        if sys.platform == "win32"
        else ("libonnxruntime.dylib" if sys.platform == "darwin" else "libonnxruntime.so")
    )
    dylib = cfg.runtimes_dir / "onnxruntime" / lib_name
    dylib.parent.mkdir(parents=True, exist_ok=True)
    payload = b"ort-dylib-bytes"
    dylib.write_bytes(payload)

    assert resolve_ort_dylib(cfg) == dylib
    env = build_sanitized_env(cfg)
    assert env["ORT_DYLIB_PATH"] == str(dylib)
    assert env["VOICE_STUDIO_RUNTIMES_DIR"] == str(cfg.runtimes_dir)

    expected = hashlib.sha256(payload).hexdigest()
    assert verify_file_sha256(dylib, expected) is True
    assert verify_file_sha256(dylib, "0" * 64) is False


@pytest.mark.asyncio
async def test_native_worker_process_notifications_and_rss(tmp_path: Path) -> None:
    fake_bin = _write_executable(tmp_path / "bin" / "vs-worker-onnx", FAKE_NATIVE_WORKER)
    if os.name == "nt":
        pytest.skip("shebang fake executable test is POSIX-only")

    worker = WorkerProcess(native_binary=fake_bin, env=build_sanitized_env(Settings(data_dir=tmp_path)))
    await worker.start()
    try:
        assert worker.runtime_kind == "native"
        assert worker.pid is not None
        assert worker.rss_bytes() > 0

        notifications: list[tuple[str, dict[str, object]]] = []
        res = await worker.call(
            "synthesize",
            {"text": "xin chao", "output_path": str(tmp_path / "out.wav")},
            on_notification=lambda m, p: notifications.append((m, p)),
        )
        assert res["sample_rate"] == 24000
        assert notifications == [("notifications/progress", {"stage": "gen", "progress": 0.5})]
    finally:
        await worker.terminate()
    assert not worker.is_alive


@pytest.mark.asyncio
async def test_acquire_driver_worker_hybrid_fallback_to_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    onnx_dir = tmp_path / "zerotts_dir"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"onnx")

    bin_name = "vs-worker-onnx.exe" if sys.platform == "win32" else "vs-worker-onnx"
    _write_executable(cfg.runtimes_dir / "bin" / bin_name, FAKE_NATIVE_WORKER)
    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "missing"))

    driver = DriverSpec(
        manifest=AdapterManifest(
            id="zerotts",
            name="ZeroTTS",
            version="1.0.2",
            task="tts",
            runtime="hybrid",
            native_binary="vs-worker-onnx",
        ),
        adapter_path=tmp_path / "adapter.py",
        is_builtin=True,
    )
    record = SimpleNamespace(
        id="m_zero",
        hf_repo_id="zeroweight-ai/ZeroTTS",
        driver_id="zerotts",
        local_path=str(onnx_dir),
        trust_remote_code_approved=False,
    )

    calls: list[dict[str, object]] = []

    async def _fake_acquire(**kwargs: object):
        calls.append(dict(kwargs))
        if kwargs.get("runtime_kind") == "native":
            raise RuntimeError("simulated native load error")
        return SimpleNamespace(runtime_kind="python", is_alive=True)

    async def _fake_ensure_env(*_args: object, **_kwargs: object) -> Path:
        return Path(sys.executable)

    fake_state = SimpleNamespace(
        settings=cfg,
        hardware=_test_hw(),
        provisioner=SimpleNamespace(is_env_ready=lambda *_a, **_k: True, ensure_env=_fake_ensure_env),
        pool=SimpleNamespace(acquire=_fake_acquire, get_loaded_worker=lambda _id: None),
        queue=SimpleNamespace(update_progress=lambda *_a, **_k: None),
    )

    worker = await acquire_driver_worker(fake_state, record, driver, task_type="tts")
    assert worker.runtime_kind == "python"
    assert [c["runtime_kind"] for c in calls] == ["native", "python"] if "runtime_kind" in calls[1] else [
        c.get("runtime_kind", "python") for c in calls
    ] == ["native", "python"]


@pytest.mark.asyncio
async def test_pool_native_recycle_and_pinned_stt_survival(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    pool = ModelPool(settings=cfg, event_bus=EventBus(), slot_mode="dual", idle_unload_sec=10)

    class _DummyWorker:
        is_alive = True

        def rss_bytes(self) -> int:
            return 32 * 1024 * 1024

        async def call(self, _method: str, _params: dict[str, object], timeout: float = 15.0):
            return {"unloaded": True}

        async def terminate(self) -> None:
            self.is_alive = False

    pool._slots["stt"] = LoadedSlot(
        model_id="m_whisper",
        hf_repo_id="ggerganov/whisper.cpp",
        task_type="stt",
        driver_id="faster-whisper",
        worker=_DummyWorker(),  # type: ignore[arg-type]
        runtime_kind="native",
        pinned=True,
        last_used_at=0.0,
    )
    status_slot = pool.status()["slots"]["stt"]
    assert status_slot["runtime"] == "native"
    assert status_slot["pinned"] is True
    assert status_slot["rss_bytes"] == 32 * 1024 * 1024

    # Native worker ignores fixed max_chunks limit when system RAM is healthy
    monkeypatch.setattr("app.core.pool.psutil.virtual_memory", lambda: SimpleNamespace(percent=45.0))
    for _ in range(10):
        assert pool.record_chunk_and_should_recycle("m_whisper", max_chunks=3, ram_percent_limit=85.0) is False

    # Triggers recycle only under real RAM pressure
    monkeypatch.setattr("app.core.pool.psutil.virtual_memory", lambda: SimpleNamespace(percent=92.0))
    assert pool.record_chunk_and_should_recycle("m_whisper", max_chunks=3, ram_percent_limit=85.0) is True


def test_inspector_classifies_whisper_ggml_as_safe_faster_whisper() -> None:
    hw = _test_hw()
    driver, _ = _select_driver(
        "ggerganov/whisper.cpp",
        ["ggml-large-v3-turbo-q5_0.bin"],
        ["automatic-speech-recognition"],
        {},
        hw,
    )
    assert driver == "faster-whisper"
    sec = _build_security_report(["ggml-large-v3-turbo-q5_0.bin"], {})
    assert sec.badge == "verified_safe"
    assert sec.has_pickle_weights is False


@pytest.mark.asyncio
async def test_compiled_vs_worker_whisper_rpc_lifecycle(tmp_path: Path) -> None:
    exe_name = "vs-worker-whisper.exe" if sys.platform == "win32" else "vs-worker-whisper"
    repo_root = Path(__file__).resolve().parents[3]
    bin_path = repo_root / "packages" / "native-worker" / "target" / "release" / exe_name
    if not bin_path.is_file():
        pytest.skip("vs-worker-whisper release binary not built")

    empty_dir = tmp_path / "empty_whisper"
    empty_dir.mkdir()
    worker = WorkerProcess(
        native_binary=bin_path,
        env=build_sanitized_env(Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")),
    )
    await worker.start()
    try:
        assert worker.runtime_kind == "native"
        assert worker.pid is not None
        assert worker.rss_bytes() > 0
        assert await worker.call("ping", {}) == {"status": "ok"}

        with pytest.raises(RuntimeError, match=r"Worker RPC error \(load\).*GGML"):
            await worker.call("load", {"model_dir": str(empty_dir), "device": "cpu"})

        # Worker stays alive and responsive after a clean load error
        assert await worker.call("ping", {}) == {"status": "ok"}
    finally:
        await worker.terminate()
    assert not worker.is_alive


def test_espeak_ng_runtime_env_and_kokoro_hybrid_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    espeak_dir = cfg.runtimes_dir / "espeak-ng"
    (espeak_dir / "espeak-ng-data").mkdir(parents=True)
    lib_name = (
        "espeak-ng.dll"
        if sys.platform == "win32"
        else ("libespeak-ng.dylib" if sys.platform == "darwin" else "libespeak-ng.so.1")
    )
    espeak_lib = espeak_dir / lib_name
    espeak_lib.write_bytes(b"fake-espeak")

    monkeypatch.delenv("ESPEAK_NG_DYLIB_PATH", raising=False)
    monkeypatch.delenv("ESPEAK_NG_DATA_PATH", raising=False)
    found_lib, found_data = resolve_espeak_ng_dylib(cfg)
    assert found_lib == espeak_lib
    assert found_data == espeak_dir

    env = build_sanitized_env(cfg)
    assert env["ESPEAK_NG_DYLIB_PATH"] == str(espeak_lib)
    assert env["ESPEAK_NG_DATA_PATH"] == str(espeak_dir)

    registry = load_driver_registry(cfg)
    kokoro_drv = registry["kokoro"]
    assert kokoro_drv.manifest.runtime == "hybrid"
    assert kokoro_drv.manifest.native_binary == "vs-worker-onnx"

    bin_name = "vs-worker-onnx.exe" if sys.platform == "win32" else "vs-worker-onnx"
    fake_onnx_bin = _write_executable(cfg.runtimes_dir / "bin" / bin_name, FAKE_NATIVE_WORKER)
    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "empty_native"))

    onnx_dir = tmp_path / "kokoro_onnx"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(b"onnx")
    assert resolve_native_binary_for_driver(kokoro_drv, onnx_dir, cfg) == fake_onnx_bin

    pt_dir = tmp_path / "kokoro_pt"
    pt_dir.mkdir()
    (pt_dir / "kokoro-v1_0.pth").write_bytes(b"pt")
    assert resolve_native_binary_for_driver(kokoro_drv, pt_dir, cfg) is None

    driver, _ = _select_driver(
        "onnx-community/Kokoro-82M-v1.0-ONNX",
        ["config.json", "onnx/model_quantized.onnx", "voices/af_heart.bin"],
        ["text-to-speech", "onnx"],
        {},
        _test_hw(),
    )
    assert driver == "kokoro"


@pytest.mark.asyncio
async def test_compiled_vs_worker_gguf_rpc_lifecycle(tmp_path: Path) -> None:
    exe_name = "vs-worker-gguf.exe" if sys.platform == "win32" else "vs-worker-gguf"
    repo_root = Path(__file__).resolve().parents[3]
    bin_path = repo_root / "packages" / "native-worker" / "target" / "release" / exe_name
    if not bin_path.is_file():
        pytest.skip("vs-worker-gguf release binary not built")

    empty_dir = tmp_path / "empty_gguf"
    empty_dir.mkdir()
    worker = WorkerProcess(
        native_binary=bin_path,
        env=build_sanitized_env(Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")),
    )
    await worker.start()
    try:
        assert worker.runtime_kind == "native"
        assert worker.pid is not None
        assert worker.rss_bytes() > 0
        assert await worker.call("ping", {}) == {"status": "ok"}

        with pytest.raises(RuntimeError, match=r"Worker RPC error \(load\).*GGUF"):
            await worker.call("load", {"model_dir": str(empty_dir), "device": "cpu"})

        assert await worker.call("ping", {}) == {"status": "ok"}
    finally:
        await worker.terminate()
    assert not worker.is_alive


def test_vieneu_tts_hybrid_routing_only_for_gguf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    vieneu_drv = registry["vieneu-tts"]
    assert vieneu_drv.manifest.runtime == "hybrid"
    assert vieneu_drv.manifest.native_binary == "vs-worker-gguf"

    bin_name = "vs-worker-gguf.exe" if sys.platform == "win32" else "vs-worker-gguf"
    fake_gguf_bin = _write_executable(cfg.runtimes_dir / "bin" / bin_name, FAKE_NATIVE_WORKER)
    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "empty_native"))

    gguf_dir = tmp_path / "vieneu_gguf"
    gguf_dir.mkdir()
    (gguf_dir / "model-q4.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
    assert resolve_native_binary_for_driver(vieneu_drv, gguf_dir, cfg) == fake_gguf_bin

    pt_dir = tmp_path / "vieneu_pt"
    pt_dir.mkdir()
    (pt_dir / "model.safetensors").write_bytes(b"st")
    assert resolve_native_binary_for_driver(vieneu_drv, pt_dir, cfg) is None

    onnx_dir = tmp_path / "vieneu_onnx"
    (onnx_dir / "onnx_update").mkdir(parents=True)
    (onnx_dir / "onnx_update" / "model.onnx").write_bytes(b"onnx")
    assert resolve_native_binary_for_driver(vieneu_drv, onnx_dir, cfg) is None


@pytest.mark.asyncio
async def test_pool_rss_aware_lru_eviction_and_rss_recycle_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    pool = ModelPool(settings=cfg, event_bus=EventBus(), slot_mode="dual", idle_unload_sec=60)

    class _SizedWorker:
        def __init__(self, rss_mb: int) -> None:
            self.is_alive = True
            self._rss = rss_mb * 1024 * 1024

        def rss_bytes(self) -> int:
            return self._rss

        async def call(self, _method: str, _params: dict[str, object], timeout: float = 15.0):
            return {"unloaded": True}

        async def terminate(self) -> None:
            self.is_alive = False

    gib = 1024**3
    pool._slots["stt"] = LoadedSlot(
        model_id="m_stt_pinned",
        hf_repo_id="ggerganov/whisper.cpp",
        task_type="stt",
        driver_id="faster-whisper",
        worker=_SizedWorker(512),  # type: ignore[arg-type]
        runtime_kind="native",
        pinned=True,
        last_used_at=1.0,
    )
    pool._slots["tts"] = LoadedSlot(
        model_id="m_tts_heavy",
        hf_repo_id="openbmb/VoxCPM2",
        task_type="tts",
        driver_id="voxcpm",
        worker=_SizedWorker(4096),  # type: ignore[arg-type]
        runtime_kind="python",
        pinned=False,
        last_used_at=10.0,
    )
    assert pool.status()["total_workers_rss_bytes"] == (512 + 4096) * 1024 * 1024

    # Under tight headroom, evict unpinned heavy TTS slot while preserving pinned STT slot.
    monkeypatch.setattr(
        "app.core.pool.psutil.virtual_memory",
        lambda: SimpleNamespace(total=16 * gib, available=1 * gib, percent=88.0),
    )
    evicted = await pool._evict_for_ram_pressure_unlocked(
        keep_key="stem",
        required_headroom_bytes=4 * gib,
    )
    assert evicted is True
    assert "tts" not in pool._slots
    assert "stt" in pool._slots

    # Worker RSS ceiling triggers recycle even before chunk count threshold.
    assert (
        pool.record_chunk_and_should_recycle(
            "m_stt_pinned",
            max_chunks=50,
            max_worker_rss_bytes=256 * 1024 * 1024,
        )
        is True
    )


@pytest.mark.asyncio
async def test_inference_forwards_worker_notifications_to_queue_and_event_bus() -> None:
    from app.core.inference import _call_worker, _make_notification_handler

    published: list[tuple[str, dict[str, object]]] = []
    progress_updates: list[tuple[str, float, dict[str, object]]] = []

    class _FakeBus:
        def publish(self, event_type: str, data: dict[str, object]) -> None:
            published.append((event_type, data))

    class _FakeQueue:
        def update_progress(self, job_id: str, progress: float, meta: dict[str, object]) -> None:
            progress_updates.append((job_id, progress, meta))

    fake_state = SimpleNamespace(event_bus=_FakeBus(), queue=_FakeQueue())
    handler = _make_notification_handler(
        fake_state,
        job_id="job_1",
        chunk_idx=1,
        total_chunks=4,
        base_meta={"stage": "generating"},
    )

    class _NotifyingWorker:
        async def call(self, _method: str, _params: dict[str, object], timeout: float = 300.0, on_notification=None):
            assert on_notification is not None
            on_notification("notifications/progress", {"progress": 0.5, "stage": "decoding", "message": "step"})
            on_notification("notifications/audio_chunk", {"seq": 0, "sample_rate": 24000, "is_final": False})
            return {"ok": True}

    class _LegacyWorker:
        async def call(self, _method: str, _params: dict[str, object], timeout: float = 300.0):
            return {"legacy": True}

    assert await _call_worker(_NotifyingWorker(), "synthesize", {}, on_notification=handler) == {"ok": True}
    assert await _call_worker(_LegacyWorker(), "synthesize", {}, on_notification=handler) == {"legacy": True}

    assert len(progress_updates) == 1
    job_id, overall, meta = progress_updates[0]
    assert job_id == "job_1"
    assert abs(overall - 0.375) < 1e-6
    assert meta["stage"] == "decoding"
    assert meta["chunk"] == 2
    assert meta["total_chunks"] == 4

    assert len(published) == 1
    assert published[0][0] == "worker.audio_chunk"
    assert published[0][1]["seq"] == 0
    assert published[0][1]["job_id"] == "job_1"


def test_tier2_adapters_use_low_cpu_mem_usage_and_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import types

    calls: list[tuple[str, dict[str, object]]] = []

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_bf16_supported=lambda: True, is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeQwen:
        @staticmethod
        def from_pretrained(model_dir: str, device_map: str, torch_dtype: object = None, low_cpu_mem_usage: bool = False):
            calls.append(("qwen", {"device_map": device_map, "torch_dtype": torch_dtype, "low_cpu_mem_usage": low_cpu_mem_usage}))
            return object()

    class _FakeOmni:
        @staticmethod
        def from_pretrained(model_dir: str, device_map: str, dtype: object = None, low_cpu_mem_usage: bool = False, load_asr: bool = False):
            calls.append(("omni", {"device_map": device_map, "dtype": dtype, "low_cpu_mem_usage": low_cpu_mem_usage, "load_asr": load_asr}))
            return object()

    qwen_mod = types.ModuleType("qwen_tts")
    qwen_mod.Qwen3TTSModel = _FakeQwen  # type: ignore[attr-defined]
    omni_mod = types.ModuleType("omnivoice")
    omni_mod.OmniVoice = _FakeOmni  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen_mod)
    monkeypatch.setitem(sys.modules, "omnivoice", omni_mod)

    drivers_root = Path(__file__).resolve().parents[1] / "drivers"
    for name in ("qwen3_tts", "omnivoice"):
        spec = importlib.util.spec_from_file_location(f"drv_{name}", drivers_root / name / "adapter.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.Adapter().load("/tmp/m", "mps", {})

    assert calls == [
        ("qwen", {"device_map": "mps", "torch_dtype": "bf16", "low_cpu_mem_usage": True}),
        ("omni", {"device_map": "mps", "dtype": "fp16", "low_cpu_mem_usage": True, "load_asr": False}),
    ]


@pytest.mark.asyncio
async def test_openai_voices_for_a_model_match_its_current_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from httpx import ASGITransport, AsyncClient

    from app.db.models import ModelRecord, VoiceProfile
    from app.main import create_app

    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "empty_native"))
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    bin_name = "vs-worker-onnx.exe" if sys.platform == "win32" else "vs-worker-onnx"
    _write_executable(cfg.runtimes_dir / "bin" / bin_name, FAKE_NATIVE_WORKER)

    model_dir = tmp_path / "v3_turbo"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "onnx" / "vieneu_prefill.onnx").write_bytes(b"onnx")
    (model_dir / "gguf" / "voices").mkdir(parents=True)
    manifest = {
        "default": "ngoc_linh",
        "voices": [{"id": "ngoc_linh", "name": "Ngọc Linh"}, {"id": "mai_anh", "name": "Mai Anh"}],
    }
    (model_dir / "gguf" / "voices" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # The Python SDK, installed for another VieNeu model, names the same voices differently.
    sdk_assets = cfg.envs_dir / "vieneu-tts/lib/python3.12/site-packages/vieneu/assets"
    sdk_assets.mkdir(parents=True)
    (sdk_assets / "voices_v3_turbo.json").write_text(
        json.dumps({"presets": {"Ngọc Linh": {}, "Hải Đăng": {}}}), encoding="utf-8"
    )

    repo = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    id="m_turbo",
                    hf_repo_id=repo,
                    revision_sha="main",
                    task_type="tts",
                    driver_id="vieneu-tts",
                    local_path=str(model_dir),
                    size_bytes=1024,
                    trust_remote_code_approved=False,
                    status="ready",
                )
            )
            # A row left by an earlier version that listed the SDK voices.
            stale = VoiceProfile(
                voice_type="preset",
                source_model_id="m_turbo",
                preset_voice_id="Ngọc Linh",
                name="Ngọc Linh",
                language="vi",
                default_model_id="m_turbo",
                tags_json="[]",
            )
            session.add(stale)
            await session.commit()
            stale_id = stale.id

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            native = (await client.get("/api/v1/models/m_turbo/voices")).json()["voices"]
            assert {v["id"] for v in native} == {"ngoc_linh", "mai_anh"}
            for ref in ("m_turbo", repo):
                listed = (await client.get("/v1/audio/voices", params={"model": ref})).json()["voices"]
                assert len(listed) == 2
                assert {v["id"] for v in listed} == {v["profile_id"] for v in native}

        # The stale row is hidden, not deleted, so a client that saved its id keeps working.
        async with app.state.db.session_factory() as session:
            assert await session.get(VoiceProfile, stale_id) is not None


def test_qwen3_worker_voices_keep_the_preset_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "drivers" / "qwen3_tts" / "adapter.py"
    spec = importlib.util.spec_from_file_location("test_qwen3_adapter", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)

    adapter = mod.Adapter()
    adapter._variant = "customvoice"
    # The real library returns lowercase names, sorted.
    adapter._model = SimpleNamespace(get_supported_speakers=lambda: ["aiden", "uncle_fu", "vivian"])

    voices = adapter.list_voices()
    assert [v["id"] for v in voices] == ["Aiden", "Uncle_Fu", "Vivian"]
    assert [v["id"] for v in voices if v["is_default"]] == ["Vivian"]
