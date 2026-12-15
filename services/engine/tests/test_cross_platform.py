"""Cross-platform packaging, macOS Intel ML fallback, and bundled binary resolution tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.api.routes_adapters import _evaluate_driver_host_status
from app.config import Settings
from app.core.hardware import HardwareProfile
from app.hf.catalog import summarize_hardware
from app.media.audio_ops import resolve_ffmpeg, resolve_ffprobe
from app.workers.manager import EnvProvisioner, load_driver_registry


def _macos_intel_hardware() -> HardwareProfile:
    return HardwareProfile(
        os="darwin",
        arch="x86_64",
        accelerators=["cpu"],
        preferred_device="cpu",
        preferred_drivers=["onnx-gguf", "faster-whisper", "vieneu-tts", "transformers"],
        total_ram_bytes=16 * 1024**3,
        available_ram_bytes=8 * 1024**3,
        recommended_slot_mode="dual",
    )


def _macos_arm_hardware() -> HardwareProfile:
    return HardwareProfile(
        os="darwin",
        arch="arm64",
        accelerators=["mlx", "mps", "cpu"],
        preferred_device="mps",
        preferred_drivers=["mlx-audio", "transformers", "onnx-gguf"],
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=16 * 1024**3,
        recommended_slot_mode="dual",
    )


def test_resolve_bundled_ffmpeg_and_sibling_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ff = tmp_path / "voice-studio-ffmpeg"
    fp = tmp_path / "voice-studio-ffprobe"
    ff.write_text("", encoding="utf-8")
    fp.write_text("", encoding="utf-8")

    monkeypatch.setenv("VOICE_STUDIO_FFMPEG_BIN", str(ff))
    monkeypatch.delenv("VOICE_STUDIO_FFPROBE_BIN", raising=False)

    assert resolve_ffmpeg() == str(ff)
    assert resolve_ffprobe() == str(fp)

    custom_fp = tmp_path / "custom-ffprobe"
    custom_fp.write_text("", encoding="utf-8")
    monkeypatch.setenv("VOICE_STUDIO_FFPROBE_BIN", str(custom_fp))
    assert resolve_ffprobe() == str(custom_fp)


def test_macos_intel_pytorch_package_pinning() -> None:
    intel_hw = _macos_intel_hardware()
    arm_hw = _macos_arm_hardware()

    raw_pkgs = ["torch", "torchaudio", "transformers", "numpy", "soundfile"]
    intel_pkgs = EnvProvisioner.adapt_packages_for_hardware(raw_pkgs, intel_hw)
    assert intel_pkgs == ["torch==2.2.2", "torchaudio==2.2.2", "transformers", "numpy<2", "soundfile"]

    # When numpy isn't listed alongside torch, numpy<2 is appended for PyTorch 2.2.2 ABI
    no_numpy_intel = EnvProvisioner.adapt_packages_for_hardware(["torch", "voxcpm"], intel_hw)
    assert no_numpy_intel == ["torch==2.2.2", "voxcpm", "numpy<2"]

    # Non-torch drivers (e.g. faster-whisper) should not force numpy<2
    whisper_intel = EnvProvisioner.adapt_packages_for_hardware(["faster-whisper"], intel_hw)
    assert whisper_intel == ["faster-whisper"]

    # Apple Silicon remains unpinned
    arm_pkgs = EnvProvisioner.adapt_packages_for_hardware(raw_pkgs, arm_hw)
    assert arm_pkgs == raw_pkgs


def test_macos_intel_driver_compatibility_and_hardware_summary(tmp_path: Path) -> None:
    intel_hw = _macos_intel_hardware()
    summary = summarize_hardware(intel_hw)
    assert summary["device_label"] == "Intel Mac (CPU)"
    assert summary["recommended_backends"] == ["GGUF", "ONNX", "CPU"]

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)

    mlx_status = _evaluate_driver_host_status(registry["mlx-audio"].manifest, intel_hw, cfg.envs_dir)
    assert mlx_status["compatible"] is False
    assert mlx_status["supported_accelerators"] == []

    for drv_id in ("onnx-gguf", "faster-whisper", "vieneu-tts", "transformers"):
        status = _evaluate_driver_host_status(registry[drv_id].manifest, intel_hw, cfg.envs_dir)
        assert status["compatible"] is True
        assert status["supported_accelerators"] == ["cpu"]

    # Verify .provisioned marker (written by EnvProvisioner) sets env_ready=True
    onnx_dir = cfg.envs_dir / "onnx-gguf"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / ".provisioned").write_text(registry["onnx-gguf"].manifest.version, encoding="utf-8")
    onnx_ready = _evaluate_driver_host_status(registry["onnx-gguf"].manifest, intel_hw, cfg.envs_dir)
    assert onnx_ready["env_ready"] is True
