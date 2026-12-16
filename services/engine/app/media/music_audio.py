"""FFmpeg and archive utilities for Music Studio (mixing, WAV/MP3/FLAC export, stem ZIPs)."""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Literal

from .audio_ops import resolve_ffmpeg, subprocess_no_window_kwargs
from .timeline_mixer import probe_audio_duration

_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _safe_stem(name: str, fallback: str = "music_track") -> str:
    cleaned = _UNSAFE_FILENAME_RE.sub("_", name).strip(" .")
    return cleaned[:80] if cleaned else fallback


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        **subprocess_no_window_kwargs(),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "FFmpeg command failed").strip()
        if len(err) > 800:
            err = f"...{err[-800:]}"
        raise RuntimeError(f"FFmpeg error: {err}")


def ensure_wav_input(src_path: Path, dst_wav: Path) -> Path:
    """Convert uploaded audio/media into standard stereo PCM16 WAV for ML workers."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Input audio not found: {src_path}")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if src_path.suffix.lower() == ".wav":
        shutil.copy2(src_path, dst_wav)
        return dst_wav

    ffmpeg_bin = resolve_ffmpeg()
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(dst_wav),
        ]
    )
    return dst_wav


def mix_vocal_and_instrumental(
    vocal_path: Path,
    instrumental_path: Path,
    output_path: Path,
    *,
    vocal_gain_db: float = 0.0,
    instrumental_gain_db: float = 0.0,
    normalize_lufs: float | None = -14.0,
) -> float:
    """Mix converted singing vocals with instrumental backing via FFmpeg and return duration."""
    if not vocal_path.is_file():
        raise FileNotFoundError(f"Vocal audio not found: {vocal_path}")
    if not instrumental_path.is_file():
        raise FileNotFoundError(f"Instrumental audio not found: {instrumental_path}")

    ffmpeg_bin = resolve_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    filter_parts = [
        f"[0:a]volume={vocal_gain_db:.2f}dB[v]",
        f"[1:a]volume={instrumental_gain_db:.2f}dB[b]",
        "[v][b]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[mixed]",
    ]
    final_pad = "[mixed]"
    if normalize_lufs is not None:
        filter_parts.append(f"[mixed]loudnorm=I={normalize_lufs:.1f}:TP=-1.0:LRA=11[out]")
        final_pad = "[out]"

    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(vocal_path),
            "-i",
            str(instrumental_path),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            final_pad,
            "-c:a",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(output_path),
        ]
    )
    return probe_audio_duration(output_path)


def export_music_audio(
    src_path: Path,
    dst_path: Path,
    output_format: Literal["wav", "mp3", "flac"],
) -> Path:
    """Transcode a generated WAV music track into WAV, MP3, or FLAC for export."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Music audio not found: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "wav" and src_path.suffix.lower() == ".wav":
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        return dst_path

    ffmpeg_bin = resolve_ffmpeg()
    if output_format == "wav":
        codec_args = ["-c:a", "pcm_s16le", "-f", "wav"]
    elif output_format == "mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"]
    else:
        codec_args = ["-c:a", "flac", "-f", "flac"]

    _run_ffmpeg([ffmpeg_bin, "-y", "-i", str(src_path), "-vn", *codec_args, str(dst_path)])
    return dst_path


def pack_stems_zip(stems: dict[str, Path], zip_path: Path, folder_stem: str) -> int:
    """Package separated stem WAV files into a clean ZIP archive."""
    folder = _safe_stem(folder_stem, "stems")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for stem_name, file_path in sorted(stems.items()):
            if not file_path.is_file():
                continue
            safe_name = _safe_stem(stem_name, "stem")
            ext = file_path.suffix or ".wav"
            zf.write(file_path, arcname=f"{folder}/{safe_name}{ext}")
            count += 1
    if count == 0:
        zip_path.unlink(missing_ok=True)
        raise FileNotFoundError("No valid stem files found to bundle into ZIP")
    return count
