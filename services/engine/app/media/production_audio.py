"""FFmpeg production audio ops: time-stretch, timestamped assembly, LUFS norm, M4B chapters."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .audio_ops import (
    convert_wav_to_format,
    normalize_voice_sample,
    resolve_ffmpeg,
    subprocess_no_window_kwargs,
)

VIDEO_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts"}
)
_SILENCE_CHUNK_BYTES = 65536
_STREAM_COPY_FRAMES = 32768


def wav_duration_sec(path: Path) -> float:
    """Read duration of a WAV file in seconds using stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return float(frames / max(rate, 1))


def _build_atempo_filter(tempo: float) -> str:
    """Chain FFmpeg atempo filters when tempo > 2.0 or < 0.5."""
    remaining = max(0.5, tempo)
    stages: list[str] = []
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.4f}")
    return ",".join(stages)


def time_stretch_wav(
    src_wav: Path,
    dst_wav: Path,
    target_duration_sec: float,
    max_speedup: float = 1.65,
) -> tuple[float, float]:
    """Speed up audio with pitch preservation if it exceeds target_duration_sec."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    actual = wav_duration_sec(src_wav)
    if target_duration_sec <= 0.05 or actual <= target_duration_sec + 0.02:
        shutil.copyfile(src_wav, dst_wav)
        return actual, 1.0

    raw_tempo = actual / target_duration_sec
    tempo = min(max_speedup, max(1.0, raw_tempo))
    if tempo <= 1.02:
        shutil.copyfile(src_wav, dst_wav)
        return actual, 1.0

    ffmpeg_bin = resolve_ffmpeg()
    af_chain = _build_atempo_filter(tempo)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_wav),
        "-filter:a",
        af_chain,
        "-ac",
        "1",
        "-ar",
        "24000",
        "-sample_fmt",
        "s16",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg atempo failed: {err}")

    return wav_duration_sec(dst_wav), round(tempo, 3)


def _write_silence_frames(wf: wave.Wave_write, frame_count: int) -> None:
    """Write PCM16 mono zero samples in fixed 64 KB blocks with O(1) memory."""
    remaining_bytes = max(0, frame_count) * 2
    zero_block = b"\x00" * _SILENCE_CHUNK_BYTES
    while remaining_bytes > 0:
        chunk = min(remaining_bytes, _SILENCE_CHUNK_BYTES)
        wf.writeframes(zero_block[:chunk] if chunk < _SILENCE_CHUNK_BYTES else zero_block)
        remaining_bytes -= chunk


def assemble_timestamped_track(
    cues: list[dict[str, Any]],
    output_wav: Path,
    sample_rate: int = 24000,
) -> tuple[float, list[dict[str, Any]]]:
    """Stream-assemble WAV cues at target timestamps onto disk with O(1) RAM and drift reporting."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cues, key=lambda c: (float(c["start_sec"]), int(c["index"])))

    current_cursor_sec = 0.0
    total_frames = 0
    timing_report: list[dict[str, Any]] = []

    with wave.open(str(output_wav), "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(sample_rate)

        for cue in ordered:
            src_path = Path(str(cue["wav_path"]))
            norm_path = src_path.with_suffix(".norm24k.wav")
            try:
                normalize_voice_sample(src_path, norm_path)
                with wave.open(str(norm_path), "rb") as wf_in:
                    cue_sr = wf_in.getframerate()
                    cue_ch = wf_in.getnchannels()
                    if cue_sr != sample_rate or cue_ch != 1:
                        raise ValueError(
                            f"Expected 24kHz mono normalized WAV, got {cue_sr}Hz ch={cue_ch}"
                        )
                    cue_frames = wf_in.getnframes()

                    target_start = float(cue["start_sec"])
                    target_end = float(cue["end_sec"])
                    actual_start = max(target_start, current_cursor_sec)
                    gap_sec = max(0.0, actual_start - current_cursor_sec)
                    gap_frames = round(gap_sec * sample_rate)
                    if gap_frames > 0:
                        _write_silence_frames(wf_out, gap_frames)
                        total_frames += gap_frames

                    remaining = cue_frames
                    while remaining > 0:
                        chunk_bytes = wf_in.readframes(min(remaining, _STREAM_COPY_FRAMES))
                        if not chunk_bytes:
                            break
                        wf_out.writeframes(chunk_bytes)
                        read_frames = len(chunk_bytes) // 2
                        total_frames += read_frames
                        remaining -= read_frames

                    actual_duration = cue_frames / sample_rate
                    current_cursor_sec = actual_start + actual_duration

                    timing_report.append(
                        {
                            "index": int(cue["index"]),
                            "target_start": round(target_start, 3),
                            "target_end": round(target_end, 3),
                            "actual_start": round(actual_start, 3),
                            "actual_duration": round(actual_duration, 3),
                            "tempo": float(cue.get("tempo", 1.0)),
                            "drift_sec": round(actual_start - target_start, 3),
                        }
                    )
            finally:
                norm_path.unlink(missing_ok=True)

    total_duration = total_frames / sample_rate
    return round(total_duration, 3), timing_report


def _run_video_mux_attempt(
    ffmpeg_bin: str,
    video_path: Path,
    dubbed_wav: Path,
    output_mp4: Path,
    *,
    use_duck: bool,
    vol: float,
    video_codec_args: list[str],
) -> subprocess.CompletedProcess[bytes]:
    if use_duck and vol > 0.01:
        filter_graph = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume={vol:.3f}[bg];"
            "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asplit=2[voice][sc];"
            "[bg][sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350[ducked];"
            "[ducked][voice]amix=inputs=2:duration=longest:normalize=0[aout]"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_wav),
            "-filter_complex",
            filter_graph,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            *video_codec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *video_codec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    return subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())


def mux_dubbed_video(
    video_path: Path,
    dubbed_wav: Path,
    output_mp4: Path,
    *,
    original_audio_mode: Literal["mute", "duck"] = "mute",
    original_volume: float = 0.2,
) -> Path:
    """Mux dubbed audio with a source video using -c:v copy (or H.264 fallback) and mute/ducking."""
    ffmpeg_bin = resolve_ffmpeg()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    vol = max(0.0, min(1.0, float(original_volume)))
    wants_duck = original_audio_mode == "duck" and vol > 0.01

    codec_attempts: list[list[str]] = [
        ["-c:v", "copy"],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
    ]
    last_err = ""
    for video_codec_args in codec_attempts:
        modes = [True, False] if wants_duck else [False]
        for use_duck in modes:
            proc = _run_video_mux_attempt(
                ffmpeg_bin,
                video_path,
                dubbed_wav,
                output_mp4,
                use_duck=use_duck,
                vol=vol,
                video_codec_args=video_codec_args,
            )
            if proc.returncode == 0:
                return output_mp4
            output_mp4.unlink(missing_ok=True)
            last_err = proc.stderr.decode("utf-8", errors="replace").strip()

    raise RuntimeError(f"ffmpeg video dub muxing failed: {last_err}")


def normalize_loudness(
    src_wav: Path,
    dst_path: Path,
    target_lufs: float = -16.0,
    output_format: str = "wav",
) -> Path:
    """Apply EBU R128 loudness normalization via FFmpeg loudnorm and convert to target format."""
    ffmpeg_bin = resolve_ffmpeg()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_norm = dst_path.parent / f".loudnorm_{uuid4().hex[:10]}.wav"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_wav),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-sample_fmt",
        "s16",
        str(temp_norm),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        temp_norm.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg loudnorm failed: {err}")

    try:
        return convert_wav_to_format(temp_norm, output_format, dst_path)
    finally:
        temp_norm.unlink(missing_ok=True)


def _escape_ffmetadata(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
    )


def _create_silence_wav(dst_path: Path, duration_sec: float, sample_rate: int = 24000) -> Path:
    """Write a short mono 24kHz PCM16 silence WAV file using O(1) memory."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = max(1, round(duration_sec * sample_rate))
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        _write_silence_frames(wf, frame_count)
    return dst_path


def export_m4b_audiobook(
    chapters: list[tuple[str, Path]],
    output_m4b: Path,
    title: str,
    author: str = "Voice Studio",
    target_lufs: float | None = -16.0,
    *,
    cover_image_path: Path | None = None,
    chapter_pause_sec: float = 0.0,
    output_format: Literal["m4b", "mp3"] = "m4b",
) -> tuple[Path, list[dict[str, Any]]]:
    """Concatenate chapter WAVs with optional pauses/cover art into .m4b or .mp3."""
    if not chapters:
        raise ValueError("Cannot export audiobook without chapters")

    ffmpeg_bin = resolve_ffmpeg()
    output_m4b.parent.mkdir(parents=True, exist_ok=True)
    work_id = uuid4().hex[:10]
    concat_file = output_m4b.parent / f".concat_{work_id}.txt"
    meta_file = output_m4b.parent / f".ffmeta_{work_id}.txt"
    norm_paths: list[Path] = []
    silence_wav: Path | None = None

    try:
        pause_ms = 0
        escaped_silence = ""
        if chapter_pause_sec > 0.05 and len(chapters) > 1:
            silence_wav = output_m4b.parent / f".ab_silence_{work_id}.wav"
            _create_silence_wav(silence_wav, chapter_pause_sec)
            pause_ms = round(wav_duration_sec(silence_wav) * 1000)
            escaped_silence = str(silence_wav.resolve()).replace("'", "'\\''")

        markers: list[dict[str, Any]] = []
        meta_lines = [
            ";FFMETADATA1",
            f"title={_escape_ffmetadata(title)}",
            f"artist={_escape_ffmetadata(author)}",
            f"album={_escape_ffmetadata(title)}",
            "",
        ]
        concat_lines: list[str] = []
        cursor_ms = 0

        for idx, (chap_title, chap_wav) in enumerate(chapters, start=1):
            norm_wav = output_m4b.parent / f".chap_{work_id}_{idx}.wav"
            normalize_voice_sample(chap_wav, norm_wav)
            norm_paths.append(norm_wav)

            dur_sec = wav_duration_sec(norm_wav)
            dur_ms = max(1, round(dur_sec * 1000))
            start_ms = cursor_ms
            end_ms = cursor_ms + dur_ms
            cursor_ms = end_ms

            escaped_path = str(norm_wav.resolve()).replace("'", "'\\''")
            concat_lines.append(f"file '{escaped_path}'")

            if silence_wav is not None and idx < len(chapters):
                concat_lines.append(f"file '{escaped_silence}'")
                cursor_ms += pause_ms

            meta_lines.extend(
                [
                    "[CHAPTER]",
                    "TIMEBASE=1/1000",
                    f"START={start_ms}",
                    f"END={end_ms}",
                    f"title={_escape_ffmetadata(chap_title)}",
                    "",
                ]
            )
            markers.append(
                {
                    "index": idx,
                    "title": chap_title,
                    "start_sec": round(start_ms / 1000.0, 3),
                    "end_sec": round(end_ms / 1000.0, 3),
                    "duration_sec": round(dur_sec, 3),
                }
            )

        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        meta_file.write_text("\n".join(meta_lines), encoding="utf-8")

        has_cover = cover_image_path is not None and cover_image_path.is_file()
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-i",
            str(meta_file),
        ]
        if has_cover:
            assert cover_image_path is not None
            cmd.extend(["-i", str(cover_image_path)])

        cmd.extend(["-map", "0:a", "-map_metadata", "1"])
        if output_format == "m4b":
            cmd.extend(["-map_chapters", "1"])
        if target_lufs is not None:
            cmd.extend(["-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"])

        if output_format == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k", "-id3v2_version", "3"])
            if has_cover:
                cmd.extend(
                    [
                        "-map",
                        "2:v:0",
                        "-c:v",
                        "mjpeg",
                        "-disposition:v:0",
                        "attached_pic",
                        "-metadata:s:v",
                        "title=Cover",
                    ]
                )
        else:
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])
            if has_cover:
                cmd.extend(
                    [
                        "-map",
                        "2:v:0",
                        "-c:v",
                        "mjpeg",
                        "-disposition:v:0",
                        "attached_pic",
                    ]
                )
            cmd.extend(["-movflags", "+faststart", "-f", "ipod"])

        cmd.append(str(output_m4b))

        proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg {output_format} muxing failed: {err}")

        return output_m4b, markers
    finally:
        concat_file.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)
        if silence_wav is not None:
            silence_wav.unlink(missing_ok=True)
        for p in norm_paths:
            p.unlink(missing_ok=True)
