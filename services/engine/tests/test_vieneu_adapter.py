"""Unit tests for the VieNeu-TTS driver adapter and torch-free manifest split."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

_DRIVER_DIR = Path(__file__).resolve().parents[1] / "drivers" / "vieneu_tts"
_ADAPTER_PATH = _DRIVER_DIR / "adapter.py"
_MANIFEST_PATH = _DRIVER_DIR / "manifest.yaml"


def _load_vieneu_module():
    spec = importlib.util.spec_from_file_location("vieneu_adapter_test", _ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_fake_vieneu(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    class _FakeVieneu:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def list_preset_voices(self) -> list[tuple[str, str]]:
            return []

    fake_mod = types.ModuleType("vieneu")
    fake_mod.Vieneu = _FakeVieneu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vieneu", fake_mod)


def test_vieneu_v3_turbo_uses_torch_free_onnx_fp32_on_mps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_vieneu_module()
    v3_dir = tmp_path / "v3_turbo"
    (v3_dir / "gguf").mkdir(parents=True)
    (v3_dir / "onnx").mkdir(parents=True)
    (v3_dir / "gguf" / "vieneu-v3-turbo-q8_0.gguf").write_bytes(
        b"GGUF\x03\x00\x00\x00general.architecture\x00audiocpp"
    )
    (v3_dir / "onnx" / "vieneu_prefill.onnx").write_bytes(b"onnx")

    captured: dict[str, Any] = {}
    _install_fake_vieneu(monkeypatch, captured)

    mod.Adapter().load(
        str(v3_dir),
        "mps",
        {"hf_repo_id": "pnnbao-ump/VieNeu-TTS-v3-Turbo"},
    )
    assert captured["mode"] == "v3turbo"
    assert captured["backbone_device"] == "cpu"
    assert captured["codec_device"] == "cpu"
    assert captured.get("precision") != "int8"


def test_vieneu_v3_turbo_uses_cuda_on_nvidia_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_vieneu_module()
    captured: dict[str, Any] = {}
    _install_fake_vieneu(monkeypatch, captured)

    mod.Adapter().load(
        str(tmp_path),
        "cuda",
        {"hf_repo_id": "pnnbao-ump/VieNeu-TTS-v3-Turbo"},
    )
    assert captured["mode"] == "v3turbo"
    assert captured["backbone_device"] == "cuda"
    assert captured["codec_device"] == "cpu"


def test_legacy_vieneu_pytorch_raises_helpful_error_without_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_vieneu_module()
    captured: dict[str, Any] = {}
    _install_fake_vieneu(monkeypatch, captured)

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None):
        if name == "torch":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)

    with pytest.raises(RuntimeError, match="VieNeu-TTS-v3-Turbo") as exc_info:
        mod.Adapter().load(
            str(tmp_path),
            "mps",
            {"hf_repo_id": "pnnbao-ump/VieNeu-TTS"},
        )
    assert "VieNeu-TTS-0.3B-q4-gguf" in str(exc_info.value)


def test_vieneu_manifest_moves_torch_and_transformers_to_cuda() -> None:
    data = yaml.safe_load(_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert data["version"] == "1.0.4"
    common = data["dependencies"]["common"]
    cuda = data["dependencies"]["cuda"]
    assert "torch" not in common
    assert "transformers" not in common
    assert "torch" in cuda
    assert "transformers" in cuda
