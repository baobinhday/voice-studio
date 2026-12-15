"""Audio stitching (pure-stdlib PCM16) and FFmpeg conversion/normalization helpers."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import subprocess
import sys
import wave
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

STT_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".aac",
        ".wma",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".m4v",
        ".ts",
    }
)

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def subprocess_no_window_kwargs() -> dict[str, Any]:
    """Return Windows CREATE_NO_WINDOW kwargs so background binaries never flash consoles."""
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def resolve_ffmpeg() -> str:
    """Locate ffmpeg executable from env override, PATH, Homebrew, or Windows standard paths."""
    explicit = os.environ.get("VOICE_STUDIO_FFMPEG_BIN", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    found = shutil.which("ffmpeg")
    if found:
        return found

    candidates = [
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ]
    if sys.platform == "win32":
        candidates.append(Path("C:/ffmpeg/bin/ffmpeg.exe"))
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(
                Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
            )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("ffmpeg binary not found; install ffmpeg to convert/normalize audio")


def resolve_ffprobe() -> str:
    """Locate ffprobe executable from env override, sibling of ffmpeg, or PATH."""
    explicit = os.environ.get("VOICE_STUDIO_FFPROBE_BIN", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    try:
        ffmpeg_path = Path(resolve_ffmpeg())
        name = ffmpeg_path.name
        if "ffmpeg" in name.lower():
            sibling_name = re.sub("ffmpeg", "ffprobe", name, count=1, flags=re.IGNORECASE)
            sibling = ffmpeg_path.with_name(sibling_name)
            if sibling.is_file():
                return str(sibling)
    except FileNotFoundError:
        pass

    found = shutil.which("ffprobe")
    if found:
        return found

    for candidate in (Path("/opt/homebrew/bin/ffprobe"), Path("/usr/local/bin/ffprobe")):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("ffprobe binary not found; install ffprobe alongside ffmpeg")


def _read_pcm16_wav(path: Path) -> tuple[int, int, array[int]]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit in {path}")
        samples = array("h")
        samples.frombytes(wf.readframes(wf.getnframes()))
    return sample_rate, channels, samples


class StreamingWavWriter:
    """Stream-concatenates PCM16 WAV chunks to disk with O(1) RAM and optional crossfade."""

    _SILENCE_BLOCK_BYTES = 65536  # 32,768 int16 samples per write chunk

    def __init__(self, output_path: Path, crossfade_ms: int = 15) -> None:
        self._output_path = output_path
        self._crossfade_ms = crossfade_ms
        self._stack = contextlib.ExitStack()
        self._wf: wave.Wave_write | None = None
        self.sample_rate = 24000
        self.channels = 1
        self._fade_samples = 0
        self._tail: array[int] = array("h")
        self._pending_pause = 0.0
        self._total_samples = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    @property
    def duration_sec(self) -> float:
        return float(self._total_samples / max(self.sample_rate * self.channels, 1))

    def _write_array(self, samples: array[int]) -> None:
        if self._wf is None or not samples:
            return
        self._wf.writeframes(samples.tobytes())
        self._total_samples += len(samples)

    def _write_silence(self, sample_count: int) -> None:
        if self._wf is None or sample_count <= 0:
            return
        remaining_bytes = sample_count * 2
        zero_block = b"\x00" * self._SILENCE_BLOCK_BYTES
        while remaining_bytes > 0:
            chunk = min(remaining_bytes, self._SILENCE_BLOCK_BYTES)
            self._wf.writeframes(zero_block[:chunk] if chunk < self._SILENCE_BLOCK_BYTES else zero_block)
            remaining_bytes -= chunk
        self._total_samples += sample_count

    def _push_with_tail(self, samples: array[int]) -> None:
        if self._fade_samples > 0 and len(samples) > self._fade_samples:
            self._write_array(samples[: -self._fade_samples])
            self._tail = array("h", samples[-self._fade_samples :])
        else:
            self._tail = array("h", samples)

    def append_wav(self, seg_path: Path, pause_sec: float = 0.0) -> None:
        """Append one PCM16 WAV file onto the output stream, releasing it immediately."""
        seg_sr, seg_ch, samples = _read_pcm16_wav(seg_path)
        if self._wf is None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            self.sample_rate = seg_sr
            self.channels = seg_ch
            self._fade_samples = int((self._crossfade_ms / 1000.0) * seg_sr) * seg_ch
            wf = self._stack.enter_context(
                wave.open(str(self._output_path), "wb")  # noqa: SIM115 - managed by ExitStack
            )
            wf.setnchannels(seg_ch)
            wf.setsampwidth(2)
            wf.setframerate(seg_sr)
            self._wf = wf
            self._push_with_tail(samples)
            self._pending_pause = max(0.0, pause_sec)
            return

        if self._pending_pause > 0.0:
            self._write_array(self._tail)
            self._tail = array("h")
            silence_count = round(self._pending_pause * self.sample_rate) * self.channels
            self._write_silence(silence_count)
            self._push_with_tail(samples)
        elif (
            self._fade_samples > 0
            and len(self._tail) >= self._fade_samples
            and len(samples) > self._fade_samples
        ):
            if len(self._tail) > self._fade_samples:
                self._write_array(self._tail[: -self._fade_samples])
                tail_fade = self._tail[-self._fade_samples :]
            else:
                tail_fade = self._tail
            blended = array("h")
            for i in range(self._fade_samples):
                alpha = i / self._fade_samples
                val = int(tail_fade[i] * (1.0 - alpha) + samples[i] * alpha)
                blended.append(max(-32768, min(32767, val)))
            self._write_array(blended)
            self._tail = array("h")
            self._push_with_tail(samples[self._fade_samples :])
        else:
            self._write_array(self._tail)
            self._tail = array("h")
            self._push_with_tail(samples)

        self._pending_pause = max(0.0, pause_sec)

    def close(self) -> None:
        """Flush any buffered crossfade tail and trailing silence, then close the WAV handle."""
        if self._wf is None:
            return
        try:
            self._write_array(self._tail)
            self._tail = array("h")
            if self._pending_pause > 0.0:
                silence_count = round(self._pending_pause * self.sample_rate) * self.channels
                self._write_silence(silence_count)
                self._pending_pause = 0.0
        finally:
            self._stack.close()
            self._wf = None


def stitch_wav_segments(
    segment_paths_and_pauses: list[tuple[Path, float]],
    output_path: Path,
    crossfade_ms: int = 15,
) -> tuple[int, float]:
    """Concatenate synthesized WAV chunks with optional pauses and linear crossfade."""
    if not segment_paths_and_pauses:
        raise ValueError("Cannot stitch empty segment list")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(segment_paths_and_pauses) == 1 and segment_paths_and_pauses[0][1] <= 0.0:
        src = segment_paths_and_pauses[0][0]
        sample_rate, channels, samples = _read_pcm16_wav(src)
        shutil.copyfile(src, output_path)
        return sample_rate, float(len(samples) / max(sample_rate * channels, 1))

    with StreamingWavWriter(output_path, crossfade_ms=crossfade_ms) as writer:
        for seg_path, pause_sec in segment_paths_and_pauses:
            writer.append_wav(seg_path, pause_sec)
    return writer.sample_rate, writer.duration_sec


def convert_wav_to_format(wav_path: Path, target_format: str, output_path: Path) -> Path:
    """Convert a PCM WAV file to wav, mp3, opus, aac, flac, or raw pcm using ffmpeg."""
    fmt = target_format.lower().strip()
    if fmt == "wav":
        if wav_path != output_path:
            shutil.copyfile(wav_path, output_path)
        return output_path

    ffmpeg_bin = resolve_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codec_args: dict[str, list[str]] = {
        "mp3": ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"],
        "opus": ["-c:a", "libopus", "-b:a", "96k", "-f", "opus"],
        "aac": ["-c:a", "aac", "-b:a", "192k", "-f", "adts"],
        "flac": ["-c:a", "flac", "-f", "flac"],
        "pcm": ["-f", "s16le", "-acodec", "pcm_s16le"],
    }
    if fmt not in codec_args:
        raise ValueError(f"Unsupported response_format: {target_format}")

    cmd = [ffmpeg_bin, "-y", "-i", str(wav_path), *codec_args[fmt], str(output_path)]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg conversion to {fmt} failed: {err}")
    return output_path


def _run_ffmpeg_normalize(
    ffmpeg_bin: str,
    src_path: Path,
    dst_wav_path: Path,
    *,
    trim_start_sec: float | None,
    trim_end_sec: float | None,
    audio_filter: str | None,
) -> subprocess.CompletedProcess[bytes]:
    cmd = [ffmpeg_bin, "-y", "-i", str(src_path), "-vn"]
    if trim_start_sec is not None and trim_start_sec > 0.0:
        cmd.extend(["-ss", f"{trim_start_sec:.3f}"])
    if trim_end_sec is not None and trim_end_sec > 0.0:
        cmd.extend(["-to", f"{trim_end_sec:.3f}"])
    if audio_filter:
        cmd.extend(["-af", audio_filter])
    cmd.extend(["-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(dst_wav_path)])
    return subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())


def normalize_voice_sample(
    src_path: Path,
    dst_wav_path: Path,
    *,
    trim_start_sec: float | None = None,
    trim_end_sec: float | None = None,
    clean_audio: bool = False,
) -> float:
    """Normalize an uploaded audio/video sample to 24kHz mono PCM16 WAV with optional trim/clean."""
    if trim_start_sec is not None and trim_start_sec < 0.0:
        raise ValueError("trim_start_sec must be >= 0")
    if (
        trim_start_sec is not None
        and trim_end_sec is not None
        and trim_end_sec <= trim_start_sec
    ):
        raise ValueError("trim_end_sec must be greater than trim_start_sec")

    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ffmpeg_bin = resolve_ffmpeg()
        if clean_audio:
            clean_filter = (
                "highpass=f=70,"
                "afftdn=nf=-25,"
                "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-40dB"
                ":stop_periods=-1:stop_silence=0.25:stop_threshold=-40dB"
            )
            proc = _run_ffmpeg_normalize(
                ffmpeg_bin,
                src_path,
                dst_wav_path,
                trim_start_sec=trim_start_sec,
                trim_end_sec=trim_end_sec,
                audio_filter=clean_filter,
            )
            if proc.returncode == 0:
                sr, ch, samples = _read_pcm16_wav(dst_wav_path)
                dur = float(len(samples) / max(sr * ch, 1))
                if dur >= 0.2:
                    return dur

        proc = _run_ffmpeg_normalize(
            ffmpeg_bin,
            src_path,
            dst_wav_path,
            trim_start_sec=trim_start_sec,
            trim_end_sec=trim_end_sec,
            audio_filter=None,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg sample normalization failed: {err}")
    except FileNotFoundError:
        shutil.copyfile(src_path, dst_wav_path)

    sr, ch, samples = _read_pcm16_wav(dst_wav_path)
    return float(len(samples) / max(sr * ch, 1))


async def stream_upload_to_path(
    upload_file: Any,
    dst_path: Path,
    chunk_size: int = 1024 * 1024,
) -> int:
    """Write an incoming UploadFile to disk in fixed-size chunks (constant RAM)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with dst_path.open("wb") as out:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            total_bytes += len(chunk)
    return total_bytes


def is_pcm16_16k_mono_wav(path: Path) -> bool:
    """Return True if path is already a 16kHz mono 16-bit PCM WAV file."""
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
            )
    except (wave.Error, OSError):
        return False


def get_wav_duration_sec(path: Path) -> float:
    """Read WAV header duration in seconds with O(1) memory."""
    try:
        with wave.open(str(path), "rb") as wf:
            return float(wf.getnframes() / max(wf.getframerate(), 1))
    except (wave.Error, OSError):
        return 0.0


def extract_stt_wav(src_path: Path, dst_wav_path: Path) -> Path:
    """Convert non-WAV or non-16kHz audio/video inputs into 16kHz mono PCM16 WAV for STT."""
    if src_path.suffix.lower() == ".wav" and is_pcm16_16k_mono_wav(src_path):
        return src_path

    try:
        ffmpeg_bin = resolve_ffmpeg()
    except FileNotFoundError:
        return src_path

    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(dst_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        dst_wav_path.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio extraction failed: {err}")
    return dst_wav_path


async def extract_stt_wav_async(
    src_path: Path,
    dst_wav_path: Path,
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Extract 16kHz mono PCM16 WAV asynchronously without blocking the event loop."""
    if src_path.suffix.lower() == ".wav" and is_pcm16_16k_mono_wav(src_path):
        return src_path

    try:
        ffmpeg_bin = resolve_ffmpeg()
    except FileNotFoundError:
        return src_path

    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(dst_wav_path),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        **subprocess_no_window_kwargs(),
    )
    try:
        while proc.returncode is None:
            if is_cancelled is not None and is_cancelled():
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                with contextlib.suppress(TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
                dst_wav_path.unlink(missing_ok=True)
                raise asyncio.CancelledError("STT transcription cancelled")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=0.25)

        stderr_bytes = await proc.stderr.read() if proc.stderr is not None else b""
        if proc.returncode != 0:
            dst_wav_path.unlink(missing_ok=True)
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg audio extraction failed: {err}")
        return dst_wav_path
    except BaseException:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        dst_wav_path.unlink(missing_ok=True)
        raise


def detect_silence_midpoints(
    wav_path: Path,
    *,
    noise_db: float = -35.0,
    min_silence_sec: float = 0.4,
) -> list[float]:
    """Scan a WAV file with FFmpeg silencedetect and return sorted silence midpoints."""
    try:
        ffmpeg_bin = resolve_ffmpeg()
    except FileNotFoundError:
        return []

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(wav_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        return []

    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    pending_start: float | None = None
    midpoints: list[float] = []
    for line in stderr_text.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            pending_start = float(start_match.group(1))
            continue
        end_match = _SILENCE_END_RE.search(line)
        if end_match and pending_start is not None:
            end_val = float(end_match.group(1))
            if end_val >= pending_start:
                midpoints.append((pending_start + end_val) / 2.0)
            pending_start = None
    return sorted(midpoints)


def plan_stt_chunks(
    duration_sec: float,
    silence_points: list[float],
    *,
    target_chunk_sec: float = 180.0,
    min_chunk_sec: float = 60.0,
    search_window_sec: float = 35.0,
    max_chunk_sec: float = 220.0,
) -> list[tuple[float, float]]:
    """Split long audio into ~3-minute (start, end) ranges aligned to nearby silences."""
    if duration_sec <= 0.0:
        return [(0.0, 0.0)]
    if duration_sec <= target_chunk_sec:
        return [(0.0, duration_sec)]

    ranges: list[tuple[float, float]] = []
    cursor = 0.0
    tail_guard = min(15.0, min_chunk_sec * 0.5)
    while cursor < duration_sec:
        if duration_sec - cursor <= max_chunk_sec:
            ranges.append((cursor, duration_sec))
            break
        ideal = cursor + target_chunk_sec
        lo = max(cursor + min_chunk_sec, ideal - search_window_sec)
        hi = min(duration_sec - tail_guard, ideal + search_window_sec)
        candidates = [pt for pt in silence_points if lo <= pt <= hi]
        if candidates:
            cut = min(candidates, key=lambda pt: abs(pt - ideal))
        else:
            cut = min(cursor + max_chunk_sec, duration_sec)
        if cut <= cursor:
            cut = min(cursor + max_chunk_sec, duration_sec)
        ranges.append((cursor, cut))
        cursor = cut
    return ranges


def slice_pcm16_wav_chunk(
    src_wav: Path,
    dst_wav: Path,
    start_sec: float,
    end_sec: float,
) -> Path:
    """Slice a [start_sec, end_sec] frame range from a PCM WAV in 64 KB streaming blocks."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src_wav), "rb") as wf_in:
        channels = wf_in.getnchannels()
        sampwidth = wf_in.getsampwidth()
        framerate = wf_in.getframerate()
        total_frames = wf_in.getnframes()

        start_frame = max(0, min(total_frames, round(start_sec * framerate)))
        end_frame = max(start_frame, min(total_frames, round(end_sec * framerate)))
        wf_in.setpos(start_frame)

        with wave.open(str(dst_wav), "wb") as wf_out:
            wf_out.setnchannels(channels)
            wf_out.setsampwidth(sampwidth)
            wf_out.setframerate(framerate)
            remaining = end_frame - start_frame
            block_frames = 32768
            while remaining > 0:
                to_read = min(remaining, block_frames)
                data = wf_in.readframes(to_read)
                if not data:
                    break
                wf_out.writeframes(data)
                remaining -= to_read
    return dst_wav


def _format_ts(seconds: float, comma: bool) -> str:
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    sep = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def format_segments_as_srt(segments: list[dict[str, Any]]) -> str:
    """Format STT segments as SubRip (.srt) text."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = _format_ts(float(seg.get("start", 0.0)), comma=True)
        end = _format_ts(float(seg.get("end", 0.0)), comma=True)
        text = str(seg.get("text", "")).strip()
        blocks.append(f"{idx}\n{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_segments_as_vtt(segments: list[dict[str, Any]]) -> str:
    """Format STT segments as WebVTT (.vtt) text."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _format_ts(float(seg.get("start", 0.0)), comma=False)
        end = _format_ts(float(seg.get("end", 0.0)), comma=False)
        text = str(seg.get("text", "")).strip()
        lines.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(lines)
