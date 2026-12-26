"""Regression tests for the Python Kokoro fallback adapter and hybrid ONNX guard."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from voice_studio_sdk import AdapterManifest, SynthesisRequest

from app.config import Settings
from app.core.hardware import HardwareProfile
from app.workers.manager import DriverSpec, acquire_driver_worker

_ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "kokoro" / "adapter.py"


def _load_kokoro_module():
    spec = importlib.util.spec_from_file_location("kokoro_adapter_test", _ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_hf_repo_id_rejects_local_paths() -> None:
    mod = _load_kokoro_module()
    assert mod._resolve_hf_repo_id({}) == "hexgrad/Kokoro-82M"
    assert (
        mod._resolve_hf_repo_id(
            {"hf_repo_id": "/Users/demo/.cache/huggingface/hub/models--onnx-community--Kokoro"}
        )
        == "hexgrad/Kokoro-82M"
    )
    assert mod._resolve_hf_repo_id({"hf_repo_id": r"C:\models\kokoro"}) == "hexgrad/Kokoro-82M"
    assert mod._resolve_hf_repo_id({"hf_repo_id": "hexgrad/Kokoro-82M"}) == "hexgrad/Kokoro-82M"


def test_kokoro_adapter_rejects_onnx_only_snapshot(tmp_path: Path) -> None:
    mod = _load_kokoro_module()
    onnx_dir = tmp_path / "kokoro_onnx"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(b"onnx")
    (onnx_dir / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="vs-worker-onnx"):
        mod.Adapter().load(str(onnx_dir), "cpu", {"hf_repo_id": "onnx-community/Kokoro-82M-v1.0-ONNX"})


def test_kokoro_adapter_loads_local_pytorch_weights_without_passing_path_as_repo_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_kokoro_module()
    pt_dir = tmp_path / "kokoro_pt"
    (pt_dir / "voices").mkdir(parents=True)
    (pt_dir / "config.json").write_text("{}", encoding="utf-8")
    (pt_dir / "kokoro-v1_0.pth").write_bytes(b"weights")
    voice_pt = pt_dir / "voices" / "af_heart.pt"
    voice_pt.write_bytes(b"voice")

    recorded: dict[str, object] = {}

    class _FakeKModel:
        def __init__(self, *, config: str, model: str) -> None:
            recorded["kmodel"] = (config, model)

    class _FakeKPipeline:
        def __init__(self, *, lang_code: str, repo_id: str, model: object = None, device: str) -> None:
            recorded["pipeline"] = {
                "lang_code": lang_code,
                "repo_id": repo_id,
                "has_model": model is not None,
                "device": device,
            }

        def __call__(self, text: str, *, voice: str, speed: float):
            recorded["call"] = (text, voice, speed)
            yield ("", "", [0.0, 0.1, -0.1])

    fake_kokoro = types.ModuleType("kokoro")
    fake_kokoro.KModel = _FakeKModel  # type: ignore[attr-defined]
    fake_kokoro.KPipeline = _FakeKPipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)

    class _FakeArray(list):
        def __mul__(self, factor: float):
            return _FakeArray(v * factor for v in self)

        def astype(self, _dtype: object):
            return _FakeArray(int(v) for v in self)

        def tobytes(self) -> bytes:
            import struct

            return struct.pack(f"<{len(self)}h", *self)

    fake_numpy = types.ModuleType("numpy")
    fake_numpy.float32 = float  # type: ignore[attr-defined]
    fake_numpy.int16 = int  # type: ignore[attr-defined]
    fake_numpy.asarray = lambda seq, dtype=None: _FakeArray(seq)  # type: ignore[attr-defined]
    fake_numpy.concatenate = lambda chunks: _FakeArray(v for c in chunks for v in c)  # type: ignore[attr-defined]
    fake_numpy.clip = lambda arr, lo, hi: _FakeArray(max(lo, min(hi, v)) for v in arr)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)

    adapter = mod.Adapter()
    adapter.load(str(pt_dir), "cpu", {"hf_repo_id": "hexgrad/Kokoro-82M"})
    assert recorded["kmodel"] == (str(pt_dir / "config.json"), str(pt_dir / "kokoro-v1_0.pth"))
    assert recorded["pipeline"] == {
        "lang_code": "a",
        "repo_id": "hexgrad/Kokoro-82M",
        "has_model": True,
        "device": "cpu",
    }

    out_wav = tmp_path / "out.wav"
    res = adapter.synthesize(
        SynthesisRequest(
            text="hello",
            output_path=str(out_wav),
            speed=1.0,
            extra_params={"preset_voice_id": "af_heart"},
        )
    )
    assert res.sample_rate == 24000
    assert out_wav.is_file()
    assert recorded["call"] == ("hello", str(voice_pt), 1.0)


@pytest.mark.asyncio
async def test_acquire_driver_worker_surfaces_native_error_for_kokoro_onnx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    onnx_dir = tmp_path / "kokoro_onnx"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(b"onnx")

    bin_name = "vs-worker-onnx.exe" if sys.platform == "win32" else "vs-worker-onnx"
    fake_bin = cfg.runtimes_dir / "bin" / bin_name
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("VOICE_STUDIO_NATIVE_WORKERS_DIR", str(tmp_path / "empty"))

    driver = DriverSpec(
        manifest=AdapterManifest(
            id="kokoro",
            name="Kokoro-82M",
            version="1.0.2",
            task="tts",
            runtime="hybrid",
            native_binary="vs-worker-onnx",
        ),
        adapter_path=_ADAPTER_PATH,
        is_builtin=True,
    )
    record = SimpleNamespace(
        id="m_kokoro",
        hf_repo_id="onnx-community/Kokoro-82M-v1.0-ONNX",
        driver_id="kokoro",
        local_path=str(onnx_dir),
        trust_remote_code_approved=False,
    )

    async def _fail_native(**_kwargs: object):
        raise RuntimeError("simulated ORT native load failure")

    fake_state = SimpleNamespace(
        settings=cfg,
        hardware=HardwareProfile(
            os="darwin",
            arch="arm64",
            accelerators=["mps", "cpu"],
            preferred_device="mps",
            preferred_drivers=["kokoro"],
            total_ram_bytes=24 * 1024**3,
            available_ram_bytes=12 * 1024**3,
            recommended_slot_mode="dual",
        ),
        provisioner=SimpleNamespace(is_env_ready=lambda *_a, **_k: True),
        pool=SimpleNamespace(acquire=_fail_native, get_loaded_worker=lambda _id: None),
        queue=SimpleNamespace(update_progress=lambda *_a, **_k: None),
    )

    with pytest.raises(RuntimeError, match="simulated ORT native load failure"):
        await acquire_driver_worker(fake_state, record, driver, task_type="tts")


def test_python_resolve_ort_dylib_ignores_macho_dsym(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workers.runtimes import resolve_ort_dylib

    monkeypatch.delenv("ORT_DYLIB_PATH", raising=False)
    monkeypatch.setattr("app.workers.runtimes.sys.platform", "darwin")
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    ort_dir = cfg.runtimes_dir / "onnxruntime"
    ort_dir.mkdir(parents=True)

    dsym_hdr = bytes([0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0])
    dylib_hdr = bytes([0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0])

    newer_dsym = ort_dir / "libonnxruntime.1.32.0.dylib"
    newer_dsym.write_bytes(dsym_hdr)
    assert resolve_ort_dylib(cfg) is None

    real_dylib = ort_dir / "libonnxruntime.1.31.0.dylib"
    real_dylib.write_bytes(dylib_hdr)
    assert resolve_ort_dylib(cfg) == real_dylib
