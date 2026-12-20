#!/usr/bin/env python3
"""Tier 1 (dry-run dependency resolution) & Tier 2 (real venv + import smoke) driver verifier."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVERS_DIR = REPO_ROOT / "services" / "engine" / "drivers"
SDK_DIR = REPO_ROOT / "packages" / "adapter-sdk"

DRY_RUN_TARGETS: dict[str, dict[str, Any]] = {
    "linux": {
        "os": "linux",
        "arch": "x86_64",
        "accelerators": ["cuda", "cpu"],
        "uv_platform": "x86_64-unknown-linux-gnu",
    },
    "windows": {
        "os": "win32",
        "arch": "x86_64",
        "accelerators": ["cuda", "cpu"],
        "uv_platform": "x86_64-pc-windows-msvc",
    },
    "macos_arm64": {
        "os": "darwin",
        "arch": "arm64",
        "accelerators": ["mlx", "mps", "cpu"],
        "uv_platform": "aarch64-apple-darwin",
    },
    "macos_x86_64": {
        "os": "darwin",
        "arch": "x86_64",
        "accelerators": ["cpu"],
        "uv_platform": "x86_64-apple-darwin",
    },
}

DRIVER_GROUPS: dict[str, list[str]] = {
    "core": ["kokoro", "faster-whisper", "zerotts", "vieneu-tts", "onnx-gguf"],
    "tts-a": ["f5-tts", "luxtts", "chatterbox", "qwen3-tts", "cosyvoice"],
    "tts-b": ["coqui-tts", "fish-speech", "omnivoice", "voxcpm", "transformers"],
    "audio": ["ace-step", "heartmula", "amphion-vevo", "audio-separator", "mlx-audio"],
}

DRIVER_IMPORT_PROBES: dict[str, list[str]] = {
    "ace-step": ["import torch, numpy, soundfile, acestep.handler"],
    "amphion-vevo": ["import torch, numpy, soundfile, librosa"],
    "audio-separator": ["import torch, audio_separator.separator"],
    "chatterbox": ["import torch, chatterbox.tts, chatterbox.tts_turbo, chatterbox.mtl_tts"],
    "coqui-tts": ["import torch, TTS.tts.models.xtts, TTS.tts.configs.xtts_config"],
    "cosyvoice": ["import torch, torchaudio"],
    "f5-tts": ["import torch, f5_tts.api"],
    "faster-whisper": ["import faster_whisper"],
    "fish-speech": ["import torch, fish_speech"],
    "heartmula": ["import torch, soundfile, heartlib"],
    "kokoro": ["import kokoro, soundfile, numpy"],
    "luxtts": ["import torch, torchaudio, vocos, lhotse, tensorboard, onnxruntime, linacodec"],
    "mlx-audio": ["import mlx.core, mlx_audio.utils, transformers"],
    "omnivoice": ["import torch, omnivoice"],
    "onnx-gguf": ["import numpy, soundfile"],
    "qwen3-tts": ["import torch, qwen_tts"],
    "transformers": ["import torch, transformers, numpy"],
    "vieneu-tts": ["import numpy, soundfile, vieneu"],
    "voxcpm": ["import torch, voxcpm"],
    "zerotts": ["import numpy, soundfile, zerotts"],
}


def _detect_host_target() -> dict[str, Any]:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        key = "macos_arm64" if machine in {"arm64", "aarch64"} else "macos_x86_64"
    elif sys_name == "windows":
        key = "windows"
    else:
        key = "linux"
    return DRY_RUN_TARGETS[key]


def _resolve_uv() -> str:
    explicit = os.environ.get("VOICE_STUDIO_UV_BIN", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("uv")
    if found:
        return found
    for cand in (Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv"):
        if cand.is_file():
            return str(cand)
    return "uv"


def _load_manifests(selected_drivers: set[str] | None, group: str | None) -> list[dict[str, Any]]:
    group_ids = set(DRIVER_GROUPS[group]) if group else None
    manifests: list[dict[str, Any]] = []
    for folder in sorted(DRIVERS_DIR.iterdir()):
        mf = folder / "manifest.yaml"
        if not mf.is_file():
            continue
        data = yaml.safe_load(mf.read_text(encoding="utf-8")) or {}
        drv_id = str(data.get("id", "")).strip()
        if not drv_id:
            continue
        if selected_drivers and drv_id not in selected_drivers:
            continue
        if group_ids is not None and drv_id not in group_ids:
            continue
        data["_adapter_path"] = str(folder / "adapter.py")
        data["_folder"] = str(folder)
        manifests.append(data)
    return manifests


def _supported_for_target(manifest: dict[str, Any], target: dict[str, Any]) -> bool:
    hw_map: dict[str, list[str]] = manifest.get("hardware") or {}
    if not hw_map:
        return True
    os_name = target["os"]
    arch = target["arch"]
    if os_name == "darwin":
        key = "darwin_arm64" if arch == "arm64" else "darwin_x86_64"
        allowed = hw_map.get(key) or hw_map.get("darwin") or []
    elif os_name == "win32":
        allowed = hw_map.get("win32") or hw_map.get("windows") or []
    else:
        allowed = hw_map.get("linux") or []
    allowed_low = {str(a).lower() for a in allowed}
    return any(acc.lower() in allowed_low for acc in target["accelerators"])


def _adapt_packages(packages: list[str], target: dict[str, Any]) -> list[str]:
    is_macos_intel = target["os"] == "darwin" and target["arch"] in {"x86_64", "amd64"}
    if not is_macos_intel:
        return list(packages)
    adapted: list[str] = []
    has_torch = False
    has_numpy = False
    for pkg in packages:
        s = pkg.strip()
        low = s.lower()
        if low == "torch":
            adapted.append("torch==2.2.2")
            has_torch = True
        elif low == "torchaudio":
            adapted.append("torchaudio==2.2.2")
            has_torch = True
        elif low == "numpy":
            adapted.append("numpy<2")
            has_numpy = True
        else:
            if low.startswith(("torch==", "torch>=", "torch<=", "torchaudio")):
                has_torch = True
            if low.startswith("numpy"):
                has_numpy = True
            adapted.append(s)
    if has_torch and not has_numpy:
        adapted.append("numpy<2")
    return adapted


def _select_packages_and_flags(manifest: dict[str, Any], target: dict[str, Any]) -> tuple[list[str], list[str]]:
    deps: dict[str, list[str]] = manifest.get("dependencies") or {}
    raw: list[str] = list(deps.get("common") or [])
    for acc in target["accelerators"]:
        if acc in deps:
            raw.extend(deps[acc])
            break
    raw = _adapt_packages(raw, target)

    pkgs: list[str] = []
    flags: list[str] = []
    idx = 0
    while idx < len(raw):
        item = str(raw[idx]).strip()
        if item in {"--find-links", "-f", "--index-url", "--extra-index-url"} and idx + 1 < len(raw):
            flags.extend([item, str(raw[idx + 1]).strip()])
            idx += 2
            continue
        if item.startswith("-"):
            flags.append(item)
        else:
            pkgs.append(item)
        idx += 1

    excludes_file = Path(manifest["_folder"]) / "excludes.txt"
    if excludes_file.is_file():
        flags.extend(["--excludes", str(excludes_file)])
    if target["os"] != "darwin":
        if "cuda" in target["accelerators"]:
            flags.extend(
                [
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/cu124",
                    "--index-strategy",
                    "unsafe-best-match",
                ]
            )
        elif "rocm" in target["accelerators"]:
            flags.extend(
                [
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/rocm6.2",
                    "--index-strategy",
                    "unsafe-best-match",
                ]
            )
    return pkgs, flags


def _truncate(text: str, limit: int = 600) -> str:
    cleaned = text.strip().replace("\r\n", "\n")
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def _run_dry_run_one(uv_bin: str, manifest: dict[str, Any], target_name: str, target: dict[str, Any]) -> dict[str, Any]:
    drv_id = manifest["id"]
    if not _supported_for_target(manifest, target):
        return {"driver": drv_id, "target": target_name, "mode": "dry-run", "status": "SKIP", "elapsed_sec": 0.0, "detail": "unsupported hardware"}

    pkgs, flags = _select_packages_and_flags(manifest, target)
    if not pkgs:
        return {"driver": drv_id, "target": target_name, "mode": "dry-run", "status": "PASS", "elapsed_sec": 0.0, "detail": "no dependencies"}

    py_ver = str(manifest.get("python", "3.12"))
    host_target = _detect_host_target()
    cmd = [
        uv_bin,
        "pip",
        "compile",
        "-",
        "--python-version",
        py_ver,
    ]
    if target["os"] != host_target["os"] or target["arch"] != host_target["arch"]:
        cmd.extend(["--python-platform", target["uv_platform"]])
    cmd.extend(["--quiet", *flags])
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input="\n".join(pkgs) + "\n",
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"driver": drv_id, "target": target_name, "mode": "dry-run", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": "timeout after 180s"}

    elapsed = round(time.monotonic() - start, 2)
    if proc.returncode == 0:
        return {"driver": drv_id, "target": target_name, "mode": "dry-run", "status": "PASS", "elapsed_sec": elapsed, "detail": f"{len(pkgs)} specs"}
    return {"driver": drv_id, "target": target_name, "mode": "dry-run", "status": "FAIL", "elapsed_sec": elapsed, "detail": _truncate(proc.stderr or proc.stdout)}


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _rpc_handshake(venv_py: Path, adapter_path: Path) -> tuple[bool, str]:
    env = dict(os.environ)
    sdk_src = str(SDK_DIR / "src")
    env["PYTHONPATH"] = f"{sdk_src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else sdk_src
    payload = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "list_voices", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": {}})
        + "\n"
    )
    proc = subprocess.run(
        [str(venv_py), "-m", "voice_studio_sdk.worker_runner", "--adapter", str(adapter_path)],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        return False, _truncate(proc.stderr or proc.stdout)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False, f"expected 3 RPC responses, got {len(lines)}: {_truncate(proc.stderr or proc.stdout)}"
    for ln in lines:
        msg = json.loads(ln)
        if msg.get("error"):
            return False, _truncate(str(msg["error"]))
    return True, "rpc ok"


def _run_smoke_one(uv_bin: str, manifest: dict[str, Any], target: dict[str, Any], venv_root: Path, keep_venvs: bool) -> dict[str, Any]:
    drv_id = manifest["id"]
    target_name = f"{target['os']}-{target['arch']}"
    if not _supported_for_target(manifest, target):
        return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "SKIP", "elapsed_sec": 0.0, "detail": "unsupported hardware"}

    start = time.monotonic()
    venv_dir = venv_root / drv_id
    if venv_dir.exists():
        shutil.rmtree(venv_dir, ignore_errors=True)
    py_ver = str(manifest.get("python", "3.12"))
    pkgs, flags = _select_packages_and_flags(manifest, target)
    adapter_path = Path(manifest["_adapter_path"])

    try:
        r_venv = subprocess.run(
            [uv_bin, "venv", str(venv_dir), "--python", py_ver],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if r_venv.returncode != 0:
            return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": f"venv: {_truncate(r_venv.stderr)}"}

        venv_py = _venv_python(venv_dir)
        install_cmd = [uv_bin, "pip", "install", "--python", str(venv_py), "--upgrade", *flags, str(SDK_DIR), *pkgs]
        r_inst = subprocess.run(install_cmd, capture_output=True, text=True, timeout=600, check=False)
        if r_inst.returncode != 0:
            return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": f"install: {_truncate(r_inst.stderr or r_inst.stdout)}"}

        ok_rpc, rpc_detail = _rpc_handshake(venv_py, adapter_path)
        if not ok_rpc:
            return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": f"rpc: {rpc_detail}"}

        probes = DRIVER_IMPORT_PROBES.get(drv_id, [])
        if probes:
            probe_code = (
                "from voice_studio_sdk.worker_runner import _patch_torch_jit_compat\n"
                "_patch_torch_jit_compat()\n"
                + "\n".join(probes)
                + "\n"
            )
            env = dict(os.environ)
            sdk_src = str(SDK_DIR / "src")
            env["PYTHONPATH"] = f"{sdk_src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else sdk_src
            r_probe = subprocess.run(
                [str(venv_py), "-c", probe_code],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
                check=False,
            )
            if r_probe.returncode != 0:
                return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": f"import: {_truncate(r_probe.stderr or r_probe.stdout)}"}

        return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "PASS", "elapsed_sec": round(time.monotonic() - start, 2), "detail": "venv+rpc+import ok"}
    except subprocess.TimeoutExpired:
        return {"driver": drv_id, "target": target_name, "mode": "smoke", "status": "FAIL", "elapsed_sec": round(time.monotonic() - start, 2), "detail": "timeout"}
    finally:
        if not keep_venvs and venv_dir.exists():
            shutil.rmtree(venv_dir, ignore_errors=True)


def _print_table(results: list[dict[str, Any]]) -> None:
    headers = ("Driver", "Target", "Mode", "Status", "Time(s)", "Detail")
    rows = [
        (r["driver"], r["target"], r["mode"], r["status"], str(r["elapsed_sec"]), r["detail"].replace("\n", " ")[:100])
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Voice Studio driver dependencies and runtime imports.")
    parser.add_argument("--mode", choices=("dry-run", "smoke"), default="dry-run")
    parser.add_argument("--driver", default="all", help="Comma-separated driver IDs or 'all'")
    parser.add_argument("--group", choices=tuple(DRIVER_GROUPS.keys()), default=None)
    parser.add_argument("--os", dest="target_os", default="current", help="For dry-run: current, all, linux, windows, macos_arm64, macos_x86_64")
    parser.add_argument("--venv-root", default=None, help="Directory for temporary smoke-test venvs")
    parser.add_argument("--keep-venvs", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    selected = None if args.driver.strip().lower() in {"", "all"} else {d.strip() for d in args.driver.split(",") if d.strip()}
    manifests = _load_manifests(selected, args.group)
    if not manifests:
        print("No matching drivers found.", file=sys.stderr)
        return 1

    uv_bin = _resolve_uv()
    results: list[dict[str, Any]] = []

    if args.mode == "dry-run":
        if args.target_os == "all":
            targets = list(DRY_RUN_TARGETS.items())
        elif args.target_os == "current":
            t = _detect_host_target()
            targets = [(f"{t['os']}-{t['arch']}", t)]
        else:
            keys = [k.strip() for k in args.target_os.split(",") if k.strip()]
            targets = [(k, DRY_RUN_TARGETS[k]) for k in keys if k in DRY_RUN_TARGETS]
        for manifest in manifests:
            for tname, tspec in targets:
                results.append(_run_dry_run_one(uv_bin, manifest, tname, tspec))
    else:
        target = _detect_host_target()
        if args.venv_root:
            venv_root = Path(args.venv_root)
            venv_root.mkdir(parents=True, exist_ok=True)
            for manifest in manifests:
                results.append(_run_smoke_one(uv_bin, manifest, target, venv_root, args.keep_venvs))
        else:
            with tempfile.TemporaryDirectory(prefix="vs_driver_smoke_") as tmp:
                for manifest in manifests:
                    results.append(_run_smoke_one(uv_bin, manifest, target, Path(tmp), False))

    _print_table(results)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    failed = [r for r in results if r["status"] == "FAIL"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
