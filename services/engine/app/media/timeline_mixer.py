"""FFmpeg Multi-track Timeline mixer with BGM sidechain auto-ducking and LUFS mastering."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .audio_ops import resolve_ffmpeg, resolve_ffprobe, subprocess_no_window_kwargs


class TimelineClipSpec(BaseModel):
    """Clip placement and envelope parameters for offline timeline mixdown."""

    id: str | None = None
    generation_id: str | None = None
    label: str = "Clip"
    audio_path: str
    start_sec: float = Field(default=0.0, ge=0.0)
    offset_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    fade_in_sec: float = Field(default=0.0, ge=0.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0)
    gain_db: float = Field(default=0.0, ge=-48.0, le=24.0)


class TimelineTrackSpec(BaseModel):
    """Track configuration and ordered clips for offline timeline mixdown."""

    id: str | None = None
    name: str = "Track"
    track_type: Literal["voice", "bgm", "sfx"] = "voice"
    order_index: int = 0
    gain_db: float = Field(default=0.0, ge=-48.0, le=24.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    muted: bool = False
    solo: bool = False
    clips: list[TimelineClipSpec] = Field(default_factory=list)


def probe_audio_duration(path: Path) -> float:
    """Measure audio file duration in seconds using ffprobe."""
    try:
        ffprobe_bin = resolve_ffprobe()
    except FileNotFoundError:
        return 0.0
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        **subprocess_no_window_kwargs(),
    )
    if proc.returncode != 0:
        return 0.0
    try:
        return max(0.0, round(float(proc.stdout.strip()), 3))
    except ValueError:
        return 0.0


def _encode_args(output_format: Literal["wav", "mp3", "flac", "m4b"]) -> list[str]:
    if output_format == "wav":
        return ["-c:a", "pcm_s16le", "-f", "wav"]
    if output_format == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"]
    if output_format == "flac":
        return ["-c:a", "flac", "-f", "flac"]
    return ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-f", "ipod"]


def render_timeline_mix(
    tracks: list[TimelineTrackSpec],
    output_path: Path,
    *,
    output_format: Literal["wav", "mp3", "flac", "m4b"] = "wav",
    normalize_lufs: float | None = -16.0,
    bgm_ducking: bool = True,
) -> tuple[Path, float]:
    """Mix audible timeline tracks with fades, pan, optional BGM ducking, and LUFS mastery."""
    any_solo = any(tr.solo for tr in tracks)
    audible_tracks = [
        tr for tr in tracks if (tr.solo if any_solo else not tr.muted) and tr.clips
    ]

    flat_clips: list[tuple[TimelineTrackSpec, TimelineClipSpec]] = []
    for tr in audible_tracks:
        for clip in tr.clips:
            if not Path(clip.audio_path).is_file():
                raise FileNotFoundError(f"Clip audio file not found: {clip.audio_path}")
            flat_clips.append((tr, clip))

    if not flat_clips:
        raise ValueError("No audible clips found to render")

    ffmpeg_bin = resolve_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    inputs: list[str] = []
    filter_parts: list[str] = []
    voice_labels: list[str] = []
    bgm_labels: list[str] = []
    max_end_sec = 0.0

    for idx, (tr, clip) in enumerate(flat_clips):
        inputs.extend(["-i", clip.audio_path])
        clip_dur = clip.duration_sec if clip.duration_sec > 0.0 else probe_audio_duration(Path(clip.audio_path))
        clip_dur = max(0.05, clip_dur)
        max_end_sec = max(max_end_sec, clip.start_sec + clip_dur)

        chain = [f"[{idx}:a]atrim=start={clip.offset_sec:.3f}:duration={clip_dur:.3f}"]
        chain.append("asetpts=PTS-STARTPTS")
        chain.append("aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=stereo")

        if clip.fade_in_sec > 0.01:
            fade_in = min(clip.fade_in_sec, clip_dur * 0.5)
            chain.append(f"afade=t=in:st=0:d={fade_in:.3f}")
        if clip.fade_out_sec > 0.01 and clip_dur > clip.fade_out_sec:
            fade_out = min(clip.fade_out_sec, clip_dur * 0.5)
            st = max(0.0, clip_dur - fade_out)
            chain.append(f"afade=t=out:st={st:.3f}:d={fade_out:.3f}")

        total_gain = tr.gain_db + clip.gain_db
        chain.append(f"volume={total_gain:.2f}dB")

        if abs(tr.pan) > 0.01:
            left_gain = min(1.0, 1.0 - tr.pan)
            right_gain = min(1.0, 1.0 + tr.pan)
            chain.append(f"pan=stereo|c0={left_gain:.3f}*c0|c1={right_gain:.3f}*c1")

        delay_ms = round(clip.start_sec * 1000)
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")

        label = f"[c{idx}]"
        filter_parts.append(",".join(chain) + label)
        if tr.track_type == "bgm":
            bgm_labels.append(label)
        else:
            voice_labels.append(label)

    # Combine voice/sfx group and bgm group separately
    voice_bus: str | None = None
    if len(voice_labels) == 1:
        voice_bus = voice_labels[0]
    elif len(voice_labels) > 1:
        voice_bus = "[voice_bus]"
        filter_parts.append(
            f"{''.join(voice_labels)}amix=inputs={len(voice_labels)}:duration=longest:normalize=0{voice_bus}"
        )

    bgm_bus: str | None = None
    if len(bgm_labels) == 1:
        bgm_bus = bgm_labels[0]
    elif len(bgm_labels) > 1:
        bgm_bus = "[bgm_bus]"
        filter_parts.append(
            f"{''.join(bgm_labels)}amix=inputs={len(bgm_labels)}:duration=longest:normalize=0{bgm_bus}"
        )

    if voice_bus and bgm_bus and bgm_ducking:
        pad_samples = max(24000, round((max_end_sec + 0.5) * 24000))
        filter_parts.append(f"{voice_bus}asplit=2[v_main][v_sc]")
        filter_parts.append(f"[v_sc]apad=whole_len={pad_samples}[v_sc_pad]")
        filter_parts.append(
            f"{bgm_bus}[v_sc_pad]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350:makeup=1[bgm_ducked]"
        )
        filter_parts.append("[v_main][bgm_ducked]amix=inputs=2:duration=longest:normalize=0[mixed]")
        final_bus = "[mixed]"
    elif voice_bus and bgm_bus:
        filter_parts.append(f"{voice_bus}{bgm_bus}amix=inputs=2:duration=longest:normalize=0[mixed]")
        final_bus = "[mixed]"
    else:
        final_bus = voice_bus or bgm_bus or "[c0]"

    if normalize_lufs is not None:
        filter_parts.append(
            f"{final_bus}loudnorm=I={normalize_lufs}:TP=-1.5:LRA=11[out_audio]"
        )
        map_label = "[out_audio]"
    else:
        map_label = final_bus

    temp_id = uuid4().hex[:8]
    _ = temp_id
    cmd = [
        ffmpeg_bin,
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        map_label,
        "-ar",
        "24000",
        "-ac",
        "2",
        *_encode_args(output_format),
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_no_window_kwargs())
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg timeline mix failed: {err}")

    duration = probe_audio_duration(output_path) or round(max_end_sec, 3)
    return output_path, duration
