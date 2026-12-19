#!/usr/bin/env python3
"""Benchmark & parity harness comparing Python and Rust native worker subprocesses.

Measures:
  - spawn_ms, load_ms, first_audio_ms, rtf (Real-Time Factor)
  - idle_rss_mb (after load), peak_rss_mb (during inference)
  - TTS parity: duration_delta_pct + spectral cosine similarity (vs --baseline-wav)
  - STT parity: word error rate (WER) (vs --reference-text)

Example:
  uv run --directory services/engine python ../../scripts/bench_workers.py \
      --runtime native --binary packages/native-worker/target/release/vs-worker-onnx \
      --task tts --model-dir ~/.cache/huggingface/... --text "Xin chào Việt Nam"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "services" / "engine"
SDK_SRC = REPO_ROOT / "packages" / "adapter-sdk" / "src"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from app.config import Settings  # noqa: E402
from app.workers.manager import WorkerProcess, build_sanitized_env  # noqa: E402


def _read_pcm16_wav(path: Path) -> tuple[list[float], int]:
    import struct

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    raw = struct.unpack(f"<{len(frames) // 2}h", frames)
    if channels == 1:
        return [s / 32768.0 for s in raw], sr
    mono = [
        sum(raw[i : i + channels]) / (channels * 32768.0)
        for i in range(0, len(raw) - channels + 1, channels)
    ]
    return mono, sr


def _log_energy_bins(samples: list[float], bins: int = 32) -> list[float]:
    if not samples:
        return [0.0] * bins
    stride = max(1, len(samples) // bins)
    out: list[float] = []
    for i in range(bins):
        chunk = samples[i * stride : (i + 1) * stride]
        if not chunk:
            out.append(0.0)
            continue
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))
        out.append(math.log1p(rms * 100.0))
    return out


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def compute_wav_parity(candidate_wav: Path, baseline_wav: Path) -> dict[str, float]:
    """Compare duration delta (%) and envelope cosine similarity between two WAV files."""
    cand_samples, cand_sr = _read_pcm16_wav(candidate_wav)
    base_samples, base_sr = _read_pcm16_wav(baseline_wav)
    cand_dur = len(cand_samples) / max(cand_sr, 1)
    base_dur = len(base_samples) / max(base_sr, 1)
    delta_pct = abs(cand_dur - base_dur) / max(base_dur, 1e-6) * 100.0
    sim = _cosine_similarity(_log_energy_bins(cand_samples), _log_energy_bins(base_samples))
    return {"duration_delta_pct": round(delta_pct, 2), "envelope_similarity": round(sim, 4)}


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) via Levenshtein distance on lowercased tokens."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_tok in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if r_tok == h_tok else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(ref), 4)


class _RssMonitor:
    def __init__(self, pid: int, interval_sec: float = 0.02) -> None:
        self._pid = pid
        self._interval = interval_sec
        self._stop = threading.Event()
        self.peak_bytes = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.sample_once()
        self._thread.start()

    def sample_once(self) -> None:
        try:
            rss = int(psutil.Process(self._pid).memory_info().rss)
            if rss > self.peak_bytes:
                self.peak_bytes = rss
        except (psutil.Error, OSError):
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            time.sleep(self._interval)

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.sample_once()
        return self.peak_bytes


async def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings()
    env = build_sanitized_env(settings)

    if args.runtime == "native":
        if not args.binary:
            raise SystemExit("--binary is required for --runtime native")
        worker = WorkerProcess(native_binary=Path(args.binary), env=env)
    else:
        if not args.python or not args.adapter:
            raise SystemExit("--python and --adapter are required for --runtime python")
        worker = WorkerProcess(
            python_exe=Path(args.python),
            adapter_path=Path(args.adapter),
            env=env,
            extra_pythonpath=SDK_SRC,
        )

    t0 = time.perf_counter()
    await worker.start()
    spawn_ms = (time.perf_counter() - t0) * 1000.0

    monitor = _RssMonitor(worker.pid or 0)
    if worker.pid:
        monitor.start()

    t_load = time.perf_counter()
    await worker.call(
        "load",
        {"model_dir": args.model_dir, "device": args.device, "config": {}},
        timeout=300.0,
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0
    idle_rss_mb = worker.rss_bytes() / (1024 * 1024)

    first_audio_ms: float | None = None
    audio_dur = 0.0
    metrics: dict[str, Any] = {
        "runtime": args.runtime,
        "task": args.task,
        "model_dir": args.model_dir,
        "spawn_ms": round(spawn_ms, 1),
        "load_ms": round(load_ms, 1),
        "idle_rss_mb": round(idle_rss_mb, 2),
    }

    def _on_notification(method: str, _params: dict[str, Any]) -> None:
        nonlocal first_audio_ms
        if method == "notifications/audio_chunk" and first_audio_ms is None:
            first_audio_ms = (time.perf_counter() - t_infer) * 1000.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_wav = Path(args.output_wav) if args.output_wav else Path(tmpdir) / "bench_out.wav"
        t_infer = time.perf_counter()
        if args.task == "tts":
            res = await worker.call(
                "synthesize",
                {
                    "text": args.text,
                    "output_path": str(out_wav),
                    "speed": args.speed,
                    "language": args.language,
                    "extra_params": {},
                },
                timeout=300.0,
                on_notification=_on_notification,
            )
            infer_ms = (time.perf_counter() - t_infer) * 1000.0
            audio_dur = float(res.get("duration_sec") or 0.0)
            if first_audio_ms is None:
                first_audio_ms = infer_ms
            metrics["first_audio_ms"] = round(first_audio_ms, 1)
            metrics["duration_sec"] = round(audio_dur, 3)
            metrics["rtf"] = round((infer_ms / 1000.0) / max(audio_dur, 1e-6), 4)
            if args.baseline_wav:
                metrics.update(compute_wav_parity(out_wav, Path(args.baseline_wav)))
        else:
            if not args.audio:
                raise SystemExit("--audio is required for --task stt")
            res = await worker.call(
                "transcribe",
                {"audio_path": args.audio, "language": args.language, "task": "transcribe"},
                timeout=300.0,
                on_notification=_on_notification,
            )
            infer_ms = (time.perf_counter() - t_infer) * 1000.0
            audio_dur = len(_read_pcm16_wav(Path(args.audio))[0]) / max(
                _read_pcm16_wav(Path(args.audio))[1], 1
            )
            metrics["infer_ms"] = round(infer_ms, 1)
            metrics["duration_sec"] = round(audio_dur, 3)
            metrics["rtf"] = round((infer_ms / 1000.0) / max(audio_dur, 1e-6), 4)
            if args.reference_text is not None:
                metrics["wer"] = compute_wer(args.reference_text, str(res.get("text") or ""))

    peak_bytes = monitor.stop() if worker.pid else 0
    metrics["peak_rss_mb"] = round(peak_bytes / (1024 * 1024), 2)
    await worker.terminate()
    return metrics


def _format_markdown(result: dict[str, Any]) -> str:
    rows = [
        ("runtime", result.get("runtime")),
        ("task", result.get("task")),
        ("spawn_ms", result.get("spawn_ms")),
        ("load_ms", result.get("load_ms")),
        ("first_audio_ms", result.get("first_audio_ms", result.get("infer_ms"))),
        ("rtf", result.get("rtf")),
        ("idle_rss_mb", result.get("idle_rss_mb")),
        ("peak_rss_mb", result.get("peak_rss_mb")),
    ]
    for opt_key in ("duration_delta_pct", "envelope_similarity", "wer"):
        if opt_key in result:
            rows.append((opt_key, result[opt_key]))
    lines = ["| Metric | Value |", "| :--- | :--- |"]
    for k, v in rows:
        lines.append(f"| `{k}` | `{v}` |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Python vs Rust native workers.")
    parser.add_argument("--runtime", choices=("native", "python"), required=True)
    parser.add_argument("--task", choices=("tts", "stt"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--binary", help="Path to native worker binary")
    parser.add_argument("--python", help="Path to venv python executable")
    parser.add_argument("--adapter", help="Path to Python adapter.py")
    parser.add_argument("--text", default="Xin chào, đây là bài kiểm tra tốc độ tổng hợp giọng nói.")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--language", default=None)
    parser.add_argument("--audio", help="Input WAV path for STT benchmark")
    parser.add_argument("--output-wav", help="Optional path to keep TTS output WAV")
    parser.add_argument("--baseline-wav", help="Reference WAV for TTS parity check")
    parser.add_argument("--reference-text", help="Ground truth transcript for STT WER")
    parser.add_argument("--json-out", help="Write metrics JSON to this path")
    args = parser.parse_args()

    result = asyncio.run(_run_benchmark(args))
    print(_format_markdown(result))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
