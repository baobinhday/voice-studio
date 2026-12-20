#!/usr/bin/env python3
"""Tier 3 local E2E model tester: loads installed (or requested) models and runs real inference."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any


def _api_request(
    base_url: str,
    method: str,
    path: str,
    *,
    api_key: str | None = None,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    timeout: int = 300,
) -> tuple[int, bytes]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _build_multipart(fields: dict[str, str], files: list[tuple[str, str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"----vsboundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    for field_name, filename, content, mime in files:
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            + content
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _generate_reference_wav(dst: Path, duration_sec: float = 3.5, sr: int = 24000) -> Path:
    """Create a 3.5s mono PCM16 speech/voiced sample WAV using macOS say or harmonic fallback."""
    if sys.platform == "darwin" and shutil.which("say") and shutil.which("afconvert"):
        aiff_path = dst.with_suffix(".aiff")
        try:
            r1 = subprocess.run(
                ["say", "-o", str(aiff_path), "Hello, this is a voice studio reference sample for testing."],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if r1.returncode == 0 and aiff_path.is_file():
                r2 = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr}", "-c", "1", str(aiff_path), str(dst)],
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if r2.returncode == 0 and dst.is_file():
                    return dst
        finally:
            aiff_path.unlink(missing_ok=True)

    # Pure stdlib multi-harmonic voiced fallback
    n_samples = int(duration_sec * sr)
    samples = bytearray()
    for i in range(n_samples):
        t = i / sr
        env = min(1.0, t / 0.08) * min(1.0, (duration_sec - t) / 0.08)
        f0 = 185.0 + 18.0 * math.sin(2.0 * math.pi * 2.1 * t)
        val = (
            0.45 * math.sin(2.0 * math.pi * f0 * t)
            + 0.25 * math.sin(2.0 * math.pi * f0 * 2.0 * t)
            + 0.12 * math.sin(2.0 * math.pi * f0 * 3.0 * t)
        ) * env
        pcm = max(-32767, min(32767, int(val * 16000)))
        samples.extend(struct.pack("<h", pcm))
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(samples))
    return dst


def _validate_wav_bytes(data: bytes) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        with wave.open(str(tmp_path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            raw = wf.readframes(frames)
        dur = frames / max(sr, 1)
        if dur < 0.15:
            return False, f"audio too short ({dur:.2f}s)"
        if sw == 2 and raw:
            count = len(raw) // 2
            step = max(1, count // 4000)
            vals = [struct.unpack_from("<h", raw, i * 2)[0] / 32768.0 for i in range(0, count, step)]
            rms = math.sqrt(sum(v * v for v in vals) / max(len(vals), 1))
            if rms < 1e-4:
                return False, f"audio appears silent (rms={rms:.6f})"
            return True, f"{dur:.2f}s rms={rms:.3f}"
        return True, f"{dur:.2f}s"
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid wav: {exc}"
    finally:
        tmp_path.unlink(missing_ok=True)


def _get_ram_percent(base_url: str, api_key: str | None) -> float:
    status, body = _api_request(base_url, "GET", "/api/v1/system/status", api_key=api_key, timeout=15)
    if status != 200:
        return 0.0
    data = json.loads(body.decode("utf-8"))
    return float((data.get("memory") or {}).get("percent") or 0.0)


def _create_temp_voice(base_url: str, api_key: str | None, ref_wav: Path) -> str:
    status, body = _api_request(
        base_url,
        "POST",
        "/api/v1/voices",
        api_key=api_key,
        json_body={
            "name": f"__vs_test_{uuid.uuid4().hex[:6]}",
            "language": "en",
            "description": "Temporary reference voice for scripts/test_models.py",
        },
        timeout=30,
    )
    if status not in (200, 201):
        raise RuntimeError(f"failed to create temp voice ({status}): {body.decode(errors='replace')}")
    voice_id = str(json.loads(body.decode("utf-8"))["id"])
    mp_body, mp_ct = _build_multipart(
        {"transcript": "Hello, this is a voice studio reference sample for testing."},
        [("file", ref_wav.name, ref_wav.read_bytes(), "audio/wav")],
    )
    up_status, up_body = _api_request(
        base_url,
        "POST",
        f"/api/v1/voices/{voice_id}/samples",
        api_key=api_key,
        raw_body=mp_body,
        content_type=mp_ct,
        timeout=60,
    )
    if up_status not in (200, 201):
        raise RuntimeError(f"failed to upload temp voice sample ({up_status}): {up_body.decode(errors='replace')}")
    return voice_id


def _delete_temp_voice(base_url: str, api_key: str | None, voice_id: str) -> None:
    _api_request(base_url, "DELETE", f"/api/v1/voices/{voice_id}", api_key=api_key, timeout=15)


def _install_and_wait(base_url: str, api_key: str | None, repo_id: str, timeout: int) -> None:
    print(f"Installing missing model {repo_id}...")
    status, body = _api_request(
        base_url,
        "POST",
        "/api/v1/hf/install",
        api_key=api_key,
        json_body={"repo_id": repo_id},
        timeout=60,
    )
    if status not in (200, 201, 202):
        raise RuntimeError(f"install request failed for {repo_id} ({status}): {body.decode(errors='replace')}")
    job_id = json.loads(body.decode("utf-8")).get("job_id")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st, jb = _api_request(base_url, "GET", "/api/v1/jobs", api_key=api_key, timeout=15)
        if st == 200:
            jobs = json.loads(jb.decode("utf-8")).get("jobs") or []
            matched = next((j for j in jobs if j.get("id") == job_id), None)
            if matched and matched.get("status") in {"completed", "failed", "cancelled"}:
                if matched["status"] != "completed":
                    raise RuntimeError(f"install job failed: {matched.get('error')}")
                return
        time.sleep(2.0)
    raise TimeoutError(f"install timed out for {repo_id}")


def _print_table(results: list[dict[str, Any]]) -> None:
    headers = ("Model", "Driver", "Task", "Load(s)", "Gen(s)", "RAM%", "Status", "Detail")
    rows = [
        (
            r["repo_id"][:36],
            r["driver_id"],
            r["task_type"],
            f"{r['load_sec']:.1f}",
            f"{r['gen_sec']:.1f}",
            f"{r['ram_pct']:.0f}%",
            r["status"],
            r["detail"].replace("\n", " ")[:70],
        )
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def _test_single_model(
    base_url: str,
    api_key: str | None,
    model: dict[str, Any],
    ref_wav: Path,
    temp_voice_id: str | None,
    timeout: int,
) -> dict[str, Any]:
    mid = model["id"]
    repo_id = model["hf_repo_id"]
    driver_id = model["driver_id"]
    task = model["task_type"]
    req_ref = bool(model.get("requires_reference_audio"))

    load_sec = 0.0
    gen_sec = 0.0
    ram_pct = 0.0
    try:
        t0 = time.monotonic()
        st, body = _api_request(base_url, "POST", f"/api/v1/models/{mid}/load", api_key=api_key, timeout=timeout)
        load_sec = time.monotonic() - t0
        if st != 200:
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": 0.0, "ram_pct": _get_ram_percent(base_url, api_key), "status": "FAIL", "detail": f"load {st}: {body.decode(errors='replace')[:140]}"}

        t1 = time.monotonic()
        if task == "tts":
            sample_text = "Xin chào, đây là câu kiểm tra tự động." if "vi" in repo_id.lower() or "viet" in repo_id.lower() else "Hello, this is an automated smoke test."
            payload: dict[str, Any] = {"model_id": mid, "text": sample_text, "speed": 1.0}
            if req_ref:
                payload["voice_id"] = temp_voice_id
            gs, gb = _api_request(base_url, "POST", "/api/v1/tts/generate", api_key=api_key, json_body=payload, timeout=timeout)
            gen_sec = time.monotonic() - t1
            ram_pct = _get_ram_percent(base_url, api_key)
            if gs != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"tts {gs}: {gb.decode(errors='replace')[:140]}"}
            audio_url = json.loads(gb.decode("utf-8")).get("audio_url", "")
            ast, ab = _api_request(base_url, "GET", audio_url, api_key=api_key, timeout=60)
            if ast != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"wav fetch {ast}"}
            ok, msg = _validate_wav_bytes(ab)
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "PASS" if ok else "FAIL", "detail": msg}

        if task == "stt":
            mp_body, mp_ct = _build_multipart({"model_id": mid}, [("file", ref_wav.name, ref_wav.read_bytes(), "audio/wav")])
            gs, gb = _api_request(base_url, "POST", "/api/v1/stt/transcribe", api_key=api_key, raw_body=mp_body, content_type=mp_ct, timeout=timeout)
            gen_sec = time.monotonic() - t1
            ram_pct = _get_ram_percent(base_url, api_key)
            if gs != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"stt {gs}: {gb.decode(errors='replace')[:140]}"}
            txt = str(json.loads(gb.decode("utf-8")).get("text", "")).strip()
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "PASS", "detail": f"text={txt[:40]!r}"}

        if task == "music":
            gs, gb = _api_request(
                base_url,
                "POST",
                "/api/v1/music/generate",
                api_key=api_key,
                json_body={"model_id": mid, "prompt": "calm acoustic guitar", "instrumental": True, "duration_sec": 10},
                timeout=timeout,
            )
            gen_sec = time.monotonic() - t1
            ram_pct = _get_ram_percent(base_url, api_key)
            if gs != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"music {gs}: {gb.decode(errors='replace')[:140]}"}
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "PASS", "detail": "music ok"}

        if task == "stem":
            mp_body, mp_ct = _build_multipart({"model_id": mid, "stems": "2"}, [("file", ref_wav.name, ref_wav.read_bytes(), "audio/wav")])
            gs, gb = _api_request(base_url, "POST", "/api/v1/music/stems", api_key=api_key, raw_body=mp_body, content_type=mp_ct, timeout=timeout)
            gen_sec = time.monotonic() - t1
            ram_pct = _get_ram_percent(base_url, api_key)
            if gs != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"stem {gs}: {gb.decode(errors='replace')[:140]}"}
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "PASS", "detail": "stems ok"}

        if task == "svc":
            if not temp_voice_id:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": 0.0, "ram_pct": ram_pct, "status": "SKIP", "detail": "no voice_id"}
            mp_body, mp_ct = _build_multipart(
                {"svc_model_id": mid, "voice_id": temp_voice_id},
                [("file", ref_wav.name, ref_wav.read_bytes(), "audio/wav")],
            )
            gs, gb = _api_request(base_url, "POST", "/api/v1/music/voice-swap", api_key=api_key, raw_body=mp_body, content_type=mp_ct, timeout=timeout)
            gen_sec = time.monotonic() - t1
            ram_pct = _get_ram_percent(base_url, api_key)
            if gs != 200:
                return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "FAIL", "detail": f"svc {gs}: {gb.decode(errors='replace')[:140]}"}
            return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": gen_sec, "ram_pct": ram_pct, "status": "PASS", "detail": "svc ok"}

        return {"repo_id": repo_id, "driver_id": driver_id, "task_type": task, "load_sec": load_sec, "gen_sec": 0.0, "ram_pct": ram_pct, "status": "SKIP", "detail": f"unknown task {task}"}
    finally:
        _api_request(base_url, "POST", f"/api/v1/models/{mid}/unload", api_key=api_key, timeout=30)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E2E load + inference tests against a live Voice Studio engine.")
    parser.add_argument("--base-url", default="http://127.0.0.1:6868")
    parser.add_argument("--api-key", default=os.environ.get("VOICE_STUDIO_API_KEY"))
    parser.add_argument("--repo", action="append", default=[], help="HF repo_id to test (installs if missing); repeatable")
    parser.add_argument("--all-featured", action="store_true", help="Install & test all featured catalog models")
    parser.add_argument("--driver", default=None, help="Filter by driver_id")
    parser.add_argument("--task", choices=("tts", "stt", "music", "stem", "svc"), default=None)
    parser.add_argument("--ref-audio", default=None, help="Optional WAV file path for cloning/STT/stem/SVC tests")
    parser.add_argument("--keep-temp-voice", action="store_true")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    st, hbody = _api_request(args.base_url, "GET", "/health", api_key=args.api_key, timeout=10)
    if st != 200:
        print(f"Engine not reachable at {args.base_url} (HTTP {st}): {hbody.decode(errors='replace')}", file=sys.stderr)
        return 1

    # Optionally install requested repos or featured catalog models
    to_install: list[str] = list(args.repo)
    if args.all_featured:
        cst, cbody = _api_request(args.base_url, "GET", "/api/v1/hf/catalog", api_key=args.api_key, timeout=30)
        if cst == 200:
            items = json.loads(cbody.decode("utf-8")).get("models") or []
            for item in items:
                if item.get("featured") and not item.get("installed"):
                    to_install.append(str(item["repo_id"]))

    mst, mbody = _api_request(args.base_url, "GET", "/api/v1/models", api_key=args.api_key, timeout=30)
    if mst != 200:
        print(f"Failed to list models ({mst}): {mbody.decode(errors='replace')}", file=sys.stderr)
        return 1
    installed = json.loads(mbody.decode("utf-8")).get("models") or []
    installed_repos = {str(m["hf_repo_id"]).lower() for m in installed}

    for repo_id in to_install:
        if repo_id.lower() not in installed_repos:
            _install_and_wait(args.base_url, args.api_key, repo_id, max(args.timeout, 900))
    if to_install:
        _, mbody = _api_request(args.base_url, "GET", "/api/v1/models", api_key=args.api_key, timeout=30)
        installed = json.loads(mbody.decode("utf-8")).get("models") or []

    models = installed
    if args.repo:
        wanted = {r.lower() for r in args.repo}
        models = [m for m in models if str(m["hf_repo_id"]).lower() in wanted]
    if args.driver:
        models = [m for m in models if m.get("driver_id") == args.driver]
    if args.task:
        models = [m for m in models if m.get("task_type") == args.task]

    if not models:
        print("No matching installed models to test.")
        return 0

    with tempfile.TemporaryDirectory(prefix="vs_e2e_") as tmp:
        ref_wav = Path(args.ref_audio) if args.ref_audio else _generate_reference_wav(Path(tmp) / "ref.wav")
        needs_voice = any(bool(m.get("requires_reference_audio")) or m.get("task_type") == "svc" for m in models)
        temp_voice_id: str | None = None
        results: list[dict[str, Any]] = []
        try:
            if needs_voice:
                temp_voice_id = _create_temp_voice(args.base_url, args.api_key, ref_wav)
            for model in models:
                print(f"Testing {model['hf_repo_id']} ({model['driver_id']}, {model['task_type']})...")
                results.append(
                    _test_single_model(args.base_url, args.api_key, model, ref_wav, temp_voice_id, args.timeout)
                )
        finally:
            if temp_voice_id and not args.keep_temp_voice:
                _delete_temp_voice(args.base_url, args.api_key, temp_voice_id)

    print()
    _print_table(results)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    return 1 if any(r["status"] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
