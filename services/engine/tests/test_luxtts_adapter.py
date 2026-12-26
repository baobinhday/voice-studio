"""Regression tests for LuxTTS driver adapter PyTorch 2.16+ torch.jit shim."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "luxtts" / "adapter.py"


def _load_luxtts_module():
    spec = importlib.util.spec_from_file_location("luxtts_adapter_test", _ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_torch_jit_compat_fills_missing_apis_without_overwriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_luxtts_module()

    def _existing_script_method(fn):
        return fn

    fake_jit = types.SimpleNamespace(script_method=_existing_script_method)
    fake_nn = types.SimpleNamespace(Module=type("FakeModule", (), {}))
    fake_torch = types.ModuleType("torch")
    fake_torch.jit = fake_jit  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    mod._patch_torch_jit_compat()

    # Existing attribute preserved
    assert fake_jit.script_method is _existing_script_method

    # Missing attributes shimmed for eager mode
    @fake_jit.script
    def add_one(x: int) -> int:
        return x + 1

    @fake_jit.script(example_inputs=[])
    def mul_two(x: int) -> int:
        return x * 2

    assert add_one(4) == 5
    assert mul_two(4) == 8
    assert fake_jit.is_scripting() is False
    assert fake_jit.is_tracing() is False
    assert fake_jit.annotate(int, 42) == 42
    assert fake_jit.ScriptModule is fake_nn.Module


def test_global_worker_runner_torch_jit_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    import voice_studio_sdk.worker_runner as wr

    fake_jit = types.SimpleNamespace()
    fake_torch = types.ModuleType("torch")
    fake_torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
    fake_torch.jit = fake_jit  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(Module=type("FakeBaseModule", (), {}))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    wr._patch_torch_jit_compat()

    @fake_jit.script
    def double(n: int) -> int:
        return n * 2

    assert double(6) == 12
    assert fake_jit.is_scripting() is False
    assert fake_jit.ScriptModule is fake_torch.nn.Module
