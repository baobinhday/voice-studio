"""Phase 3 production pipelines: multi-speaker dialogue, SRT dubbing, batch, and M4B audiobooks."""

from __future__ import annotations

import asyncio
import base64
import binascii
import csv
import io
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from ..media.audio_ops import convert_wav_to_format, stitch_wav_segments
from ..media.production_audio import (
    assemble_timestamped_track,
    export_m4b_audiobook,
    mux_dubbed_video,
    normalize_loudness,
    time_stretch_wav,
    wav_duration_sec,
)
from ..media.srt_ops import SrtEntry, parse_srt
from .inference import VoiceAnchor, synthesize_to_wav_unlocked


class DialogueLine(BaseModel):
    """Single turn in a multi-speaker podcast or dialogue script."""

    speaker: str = "Speaker 1"
    text: str = Field(min_length=1)
    voice_id: str | None = None
    model_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pause_after_sec: float | None = Field(default=None, ge=0.0, le=10.0)


class BatchItem(BaseModel):
    """Single row for batch synthesis."""

    id: str | None = None
    text: str = Field(min_length=1)
    voice_id: str | None = None
    model_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str | None = None


class AudiobookChapter(BaseModel):
    """Chapter definition for chaptered .m4b/.mp3 audiobook export."""

    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    voice_id: str | None = None
    model_id: str | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


def parse_batch_csv(csv_text: str) -> list[BatchItem]:
    """Parse CSV text with a required 'text' column into BatchItem objects."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    items: list[BatchItem] = []
    for idx, row in enumerate(reader, start=1):
        text = (row.get("text") or "").strip()
        if not text:
            continue
        raw_speed = (row.get("speed") or "").strip()
        speed = float(raw_speed) if raw_speed else 1.0
        items.append(
            BatchItem(
                id=(row.get("id") or str(idx)).strip(),
                text=text,
                voice_id=(row.get("voice_id") or row.get("voice") or "").strip() or None,
                model_id=(row.get("model_id") or row.get("model") or "").strip() or None,
                speed=max(0.5, min(2.0, speed)),
                language=(row.get("language") or "").strip() or None,
            )
        )
    return items


def _check_cancelled(state: Any, job_holder: dict[str, str], label: str) -> None:
    job_id = job_holder.get("id")
    if job_id and state.queue.is_cancelled(job_id):
        raise asyncio.CancelledError(f"{label} cancelled")


def _report_prod_progress(
    state: Any,
    job_holder: dict[str, str],
    progress: float,
    *,
    chunk: int,
    total: int,
    stage: str = "synthesizing",
) -> None:
    job_id = job_holder.get("id")
    if job_id:
        state.queue.update_progress(
            job_id,
            progress,
            {"chunk": chunk, "total_chunks": total, "stage": stage},
        )


def _get_or_create_anchor(
    anchors: dict[str, VoiceAnchor],
    key: str,
    outputs_dir: Path,
    work_id: str,
) -> VoiceAnchor:
    anchor = anchors.get(key)
    if anchor is None:
        anchor = VoiceAnchor(outputs_dir / f".prod_anchor_{work_id}_{len(anchors)}.wav")
        anchors[key] = anchor
    return anchor


async def render_dialogue_pipeline(
    state: Any,
    *,
    lines: list[DialogueLine],
    default_model_id: str | None = None,
    pause_between_sec: float = 0.35,
    normalize_lufs: float | None = -16.0,
    output_format: Literal["wav", "mp3", "flac"] = "wav",
) -> dict[str, Any]:
    """Synthesize multi-speaker dialogue lines, stitch, normalize, and export."""
    if not lines:
        raise ValueError("Dialogue requires at least one line")

    work_id = uuid4().hex[:10]
    filename = f"dialogue_{work_id}.{output_format}"
    final_path = state.settings.outputs_dir / filename
    raw_wav = state.settings.outputs_dir / f".dlg_raw_{work_id}.wav"
    job_holder: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        temp_files: list[tuple[Path, float]] = []
        speaker_anchors: dict[str, VoiceAnchor] = {}
        try:
            total = len(lines)
            _report_prod_progress(state, job_holder, 0.0, chunk=0, total=total)
            for idx, line in enumerate(lines):
                _check_cancelled(state, job_holder, "Dialogue render")
                part_wav = state.settings.outputs_dir / f".dlg_part_{work_id}_{idx}.wav"
                eff_model = line.model_id or default_model_id
                anchor = (
                    _get_or_create_anchor(
                        speaker_anchors,
                        f"{eff_model or ''}::{line.speaker.strip().lower()}",
                        state.settings.outputs_dir,
                        work_id,
                    )
                    if line.voice_id is None
                    else None
                )
                await synthesize_to_wav_unlocked(
                    state,
                    model_id_or_repo=eff_model,
                    text=line.text,
                    voice_id_or_name=line.voice_id,
                    speed=line.speed,
                    output_path=part_wav,
                    record_history=False,
                    job_id=job_holder.get("id"),
                    report_progress=False,
                    voice_anchor=anchor,
                )
                pause = (
                    line.pause_after_sec
                    if line.pause_after_sec is not None
                    else (pause_between_sec if idx < total - 1 else 0.0)
                )
                temp_files.append((part_wav, pause))
                _report_prod_progress(
                    state,
                    job_holder,
                    (idx + 1) / (total + 1),
                    chunk=idx + 1,
                    total=total,
                )

            _check_cancelled(state, job_holder, "Dialogue render")
            _report_prod_progress(
                state,
                job_holder,
                total / (total + 1),
                chunk=total,
                total=total,
                stage="finalizing",
            )
            _, duration_sec = stitch_wav_segments(temp_files, raw_wav)
            if normalize_lufs is not None:
                await asyncio.to_thread(
                    normalize_loudness,
                    raw_wav,
                    final_path,
                    normalize_lufs,
                    output_format,
                )
            else:
                await asyncio.to_thread(convert_wav_to_format, raw_wav, output_format, final_path)

            return {
                "filename": filename,
                "audio_path": str(final_path),
                "audio_url": f"/api/v1/outputs/{filename}",
                "duration_sec": round(duration_sec, 3),
                "lines_count": total,
                "format": output_format,
                "lufs": normalize_lufs,
            }
        except BaseException:
            final_path.unlink(missing_ok=True)
            raise
        finally:
            raw_wav.unlink(missing_ok=True)
            for part, _ in temp_files:
                part.unlink(missing_ok=True)
            for anchor in speaker_anchors.values():
                anchor.cleanup()

    job_state, future = state.queue.submit("dialogue_render", 2, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}


_UNSAFE_STEM_CHARS_RE = re.compile(r'[\x00-\x1f/\\:*?"<>|]+')
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _sanitize_output_stem(raw: str | None) -> str:
    """Strip .srt suffix and unsafe filesystem characters while preserving Unicode names."""
    text = (raw or "").strip()
    if text.lower().endswith(".srt"):
        text = text[:-4]
    cleaned = _UNSAFE_STEM_CHARS_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = cleaned[:100].strip(" .")
    if cleaned.upper() in _WIN_RESERVED_NAMES:
        return f"{cleaned}_"
    return cleaned


def _format_cue_ts_filename(sec: float) -> str:
    """Format seconds as filesystem-safe HH-MM-SS.mmm without colons."""
    total_ms = round(max(0.0, float(sec)) * 1000)
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}-{mins:02d}-{secs:02d}.{ms:03d}"


def _build_cue_filename(
    index: int,
    start_sec: float,
    end_sec: float,
    ext: str,
    pad_width: int,
) -> str:
    """Build cross-platform safe per-cue filename: 001_00-00-00.200_00-00-01.000.wav."""
    return (
        f"{index:0{pad_width}d}_"
        f"{_format_cue_ts_filename(start_sec)}_"
        f"{_format_cue_ts_filename(end_sec)}.{ext}"
    )


def _deduplicate_folder_name(raw_folder: str, seen: set[str]) -> str:
    """Sanitize and deduplicate top-level archive folder names case-insensitively."""
    base = _sanitize_output_stem(raw_folder) or "dubbed"
    candidate = base
    counter = 2
    while candidate.lower() in seen:
        candidate = f"{base} ({counter})"
        counter += 1
    seen.add(candidate.lower())
    return candidate


def _deduplicate_archive_name(raw_name: str, seen: set[str]) -> str:
    base = Path(raw_name).name.strip() or "output.wav"
    base = _UNSAFE_STEM_CHARS_RE.sub("_", base)
    stem = Path(base).stem or "output"
    suffix = Path(base).suffix
    candidate = base
    counter = 2
    while candidate.lower() in seen:
        candidate = f"{stem} ({counter}){suffix}"
        counter += 1
    seen.add(candidate.lower())
    return candidate


def _deduplicate_archive_path(raw_path: str, seen: set[str]) -> str:
    """Deduplicate a nested POSIX archive path case-insensitively."""
    posix = PurePosixPath(raw_path)
    parent = "" if str(posix.parent) in ("", ".") else f"{posix.parent.as_posix()}/"
    safe_leaf = _UNSAFE_STEM_CHARS_RE.sub("_", posix.name.strip() or "output.wav")
    stem = PurePosixPath(safe_leaf).stem or "output"
    suffix = PurePosixPath(safe_leaf).suffix
    candidate = f"{parent}{safe_leaf}"
    counter = 2
    while candidate.lower() in seen:
        candidate = f"{parent}{stem} ({counter}){suffix}"
        counter += 1
    seen.add(candidate.lower())
    return candidate


def _resolve_output_child(resolved_root: Path, filename: str) -> Path:
    raw = (filename or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid output filename '{filename}'")
    target = (resolved_root / raw).resolve()
    if target.parent != resolved_root or not target.is_file():
        raise ValueError(f"Output file not found: {raw}")
    return target


def bundle_outputs_zip(
    outputs_dir: Path,
    files: list[tuple[str, str]] | None = None,
    packages: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Package generated outputs or per-SRT package ZIPs inside outputs_dir into a master ZIP."""
    file_entries = files or []
    pkg_entries = packages or []
    if not file_entries and not pkg_entries:
        raise ValueError("Provide at least one output file or package to bundle")

    resolved_root = outputs_dir.resolve()
    resolved_pairs: list[tuple[Path, str]] = []
    seen_names: set[str] = set()
    for output_filename, archive_name in file_entries:
        target = _resolve_output_child(resolved_root, output_filename)
        safe_arc = _deduplicate_archive_name(archive_name or output_filename, seen_names)
        resolved_pairs.append((target, safe_arc))

    resolved_packages: list[tuple[Path, str]] = []
    seen_folders: set[str] = set()
    for pkg_filename, folder_name in pkg_entries:
        target_zip = _resolve_output_child(resolved_root, pkg_filename)
        safe_folder = _deduplicate_folder_name(folder_name or Path(pkg_filename).stem, seen_folders)
        resolved_packages.append((target_zip, safe_folder))

    zip_filename = f"dubbing_batch_{uuid4().hex[:8]}.zip"
    zip_path = resolved_root / zip_filename
    seen_paths: set[str] = {name.lower() for _, name in resolved_pairs}
    written_count = 0

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arc_name in resolved_pairs:
            zf.write(src_path, arcname=arc_name)
            written_count += 1

        for src_zip, top_folder in resolved_packages:
            with zipfile.ZipFile(src_zip, "r") as inner_zf:
                for info in inner_zf.infolist():
                    if info.is_dir():
                        continue
                    posix_parts = [p for p in PurePosixPath(info.filename).parts if p not in ("", ".")]
                    if not posix_parts or any(
                        p == ".." or ":" in p or "\\" in p or p.startswith("/")
                        for p in posix_parts
                    ):
                        raise ValueError(f"Unsafe entry in package '{src_zip.name}'")
                    rel_parts = posix_parts[1:] if len(posix_parts) >= 2 else posix_parts
                    arc_path = _deduplicate_archive_path(
                        f"{top_folder}/{'/'.join(rel_parts)}",
                        seen_paths,
                    )
                    dst_info = zipfile.ZipInfo(arc_path, date_time=info.date_time)
                    dst_info.compress_type = zipfile.ZIP_DEFLATED
                    with inner_zf.open(info, "r") as src_stream, zf.open(dst_info, "w") as dst_stream:
                        shutil.copyfileobj(src_stream, dst_stream)
                    written_count += 1

    return {
        "filename": zip_filename,
        "zip_url": f"/api/v1/outputs/{zip_filename}",
        "count": written_count,
    }


async def dub_srt_pipeline(
    state: Any,
    *,
    srt_text: str | None = None,
    entries: list[SrtEntry] | None = None,
    default_model_id: str | None = None,
    default_voice_id: str | None = None,
    time_stretch: bool = True,
    max_speedup: float = 1.65,
    normalize_lufs: float | None = -16.0,
    output_format: Literal["wav", "mp3", "flac", "mp4"] = "wav",
    video_path: Path | None = None,
    original_audio_mode: Literal["mute", "duck"] = "mute",
    original_volume: float = 0.2,
    output_stem: str | None = None,
) -> dict[str, Any]:
    """Dub SRT subtitle cues onto exact target timestamps with optional atempo time-stretch and MP4 mux."""
    cues = entries if entries is not None else parse_srt(srt_text or "")
    if not cues:
        raise ValueError("No valid SRT cues found")
    if output_format == "mp4" and video_path is None:
        raise ValueError("MP4 video export requires a source video")

    work_id = uuid4().hex[:10]
    filename = f"dubbed_{work_id}.{output_format}"
    final_path = state.settings.outputs_dir / filename
    package_zip_filename = f"dubbed_{work_id}_pack.zip"
    package_zip_path = state.settings.outputs_dir / package_zip_filename
    raw_wav = state.settings.outputs_dir / f".dub_raw_{work_id}.wav"
    mastered_wav: Path | None = None
    job_holder: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        nonlocal mastered_wav
        temp_paths: list[Path] = []
        assembled_cues: list[dict[str, Any]] = []
        default_anchors: dict[str, VoiceAnchor] = {}
        try:
            total = len(cues)
            _report_prod_progress(state, job_holder, 0.0, chunk=0, total=total)
            for idx, cue in enumerate(cues):
                _check_cancelled(state, job_holder, "SRT dubbing")
                cue_wav = state.settings.outputs_dir / f".dub_cue_{work_id}_{idx}.wav"
                temp_paths.append(cue_wav)
                eff_model = cue.model_id or default_model_id
                eff_voice = cue.voice_id or default_voice_id
                anchor = (
                    _get_or_create_anchor(
                        default_anchors,
                        eff_model or "",
                        state.settings.outputs_dir,
                        work_id,
                    )
                    if eff_voice is None
                    else None
                )
                await synthesize_to_wav_unlocked(
                    state,
                    model_id_or_repo=eff_model,
                    text=cue.text,
                    voice_id_or_name=eff_voice,
                    speed=cue.speed,
                    output_path=cue_wav,
                    record_history=False,
                    job_id=job_holder.get("id"),
                    report_progress=False,
                    voice_anchor=anchor,
                )
                _check_cancelled(state, job_holder, "SRT dubbing")
                slot_dur = max(0.0, cue.end_sec - cue.start_sec)
                final_cue_wav = cue_wav
                tempo = 1.0
                if time_stretch and slot_dur > 0.05:
                    stretched_wav = state.settings.outputs_dir / f".dub_stretch_{work_id}_{idx}.wav"
                    temp_paths.append(stretched_wav)
                    _, tempo = await asyncio.to_thread(
                        time_stretch_wav,
                        cue_wav,
                        stretched_wav,
                        slot_dur,
                        max_speedup,
                    )
                    final_cue_wav = stretched_wav

                assembled_cues.append(
                    {
                        "index": cue.index,
                        "start_sec": cue.start_sec,
                        "end_sec": cue.end_sec,
                        "wav_path": str(final_cue_wav),
                        "tempo": tempo,
                    }
                )
                _report_prod_progress(
                    state,
                    job_holder,
                    (idx + 1) / (total + 1),
                    chunk=idx + 1,
                    total=total,
                )

            _check_cancelled(state, job_holder, "SRT dubbing")
            _report_prod_progress(
                state,
                job_holder,
                total / (total + 1),
                chunk=total,
                total=total,
                stage="finalizing",
            )
            duration_sec, timing_report = await asyncio.to_thread(
                assemble_timestamped_track,
                assembled_cues,
                raw_wav,
            )
            if output_format == "mp4":
                assert video_path is not None
                if normalize_lufs is not None:
                    mastered_wav = state.settings.outputs_dir / f".dub_master_{work_id}.wav"
                    await asyncio.to_thread(
                        normalize_loudness,
                        raw_wav,
                        mastered_wav,
                        normalize_lufs,
                        "wav",
                    )
                    mux_audio = mastered_wav
                else:
                    mux_audio = raw_wav
                await asyncio.to_thread(
                    mux_dubbed_video,
                    video_path,
                    mux_audio,
                    final_path,
                    original_audio_mode=original_audio_mode,
                    original_volume=original_volume,
                )
            elif normalize_lufs is not None:
                await asyncio.to_thread(
                    normalize_loudness,
                    raw_wav,
                    final_path,
                    normalize_lufs,
                    output_format,
                )
            else:
                await asyncio.to_thread(convert_wav_to_format, raw_wav, output_format, final_path)

            output_url = f"/api/v1/outputs/{filename}"
            safe_stem = _sanitize_output_stem(output_stem)
            download_filename = f"{safe_stem}.{output_format}" if safe_stem else filename
            folder_name = safe_stem or Path(filename).stem
            package_download_filename = f"{folder_name}.zip"
            cue_format: Literal["wav", "mp3", "flac"] = (
                "wav" if output_format == "mp4" else output_format
            )
            pad_width = max(3, len(str(max((c.index for c in cues), default=1))))

            seen_cue_names: set[str] = set()
            cue_arc_pairs: list[tuple[Path, str]] = []
            for cue_idx, cue_info in enumerate(assembled_cues):
                src_wav = Path(cue_info["wav_path"])
                if cue_format == "wav":
                    cue_export_path = src_wav
                else:
                    cue_export_path = (
                        state.settings.outputs_dir
                        / f".dub_cue_exp_{work_id}_{cue_idx}.{cue_format}"
                    )
                    temp_paths.append(cue_export_path)
                    await asyncio.to_thread(
                        convert_wav_to_format,
                        src_wav,
                        cue_format,
                        cue_export_path,
                    )
                raw_cue_name = _build_cue_filename(
                    int(cue_info["index"]),
                    float(cue_info["start_sec"]),
                    float(cue_info["end_sec"]),
                    cue_format,
                    pad_width,
                )
                safe_cue_name = _deduplicate_archive_name(raw_cue_name, seen_cue_names)
                cue_arc_pairs.append((cue_export_path, f"{folder_name}/cues/{safe_cue_name}"))

            def _write_package_zip() -> None:
                with zipfile.ZipFile(
                    package_zip_path,
                    "w",
                    compression=zipfile.ZIP_DEFLATED,
                ) as zf:
                    zf.write(final_path, arcname=f"{folder_name}/{download_filename}")
                    for src_path, arc_name in cue_arc_pairs:
                        zf.write(src_path, arcname=arc_name)

            await asyncio.to_thread(_write_package_zip)

            return {
                "filename": filename,
                "download_filename": download_filename,
                "folder_name": folder_name,
                "package_zip_filename": package_zip_filename,
                "package_zip_url": f"/api/v1/outputs/{package_zip_filename}",
                "package_download_filename": package_download_filename,
                "audio_path": str(final_path),
                "audio_url": output_url,
                "is_video": output_format == "mp4",
                "video_url": output_url if output_format == "mp4" else None,
                "duration_sec": duration_sec,
                "cues_count": total,
                "format": output_format,
                "timing_report": timing_report,
            }
        except BaseException:
            final_path.unlink(missing_ok=True)
            package_zip_path.unlink(missing_ok=True)
            raise
        finally:
            raw_wav.unlink(missing_ok=True)
            if mastered_wav is not None:
                mastered_wav.unlink(missing_ok=True)
            for p in temp_paths:
                p.unlink(missing_ok=True)
            for anchor in default_anchors.values():
                anchor.cleanup()

    job_state, future = state.queue.submit("srt_dubbing", 2, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}


async def run_batch_pipeline(
    state: Any,
    *,
    items: list[BatchItem],
    default_model_id: str | None = None,
    default_voice_id: str | None = None,
    output_format: Literal["wav", "mp3", "flac"] = "wav",
    bundle_zip: bool = True,
) -> dict[str, Any]:
    """Synthesize a batch of text items and optionally package them in a ZIP archive."""
    if not items:
        raise ValueError("Batch requires at least one item")

    batch_id = uuid4().hex[:10]
    job_holder: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        outputs: list[dict[str, Any]] = []
        created_files: list[Path] = []
        default_anchors: dict[str, VoiceAnchor] = {}
        active_raw_wav: Path | None = None
        zip_path: Path | None = None
        total = len(items)
        denom = total + (1 if bundle_zip else 0)
        try:
            _report_prod_progress(state, job_holder, 0.0, chunk=0, total=total)
            for idx, item in enumerate(items, start=1):
                _check_cancelled(state, job_holder, "Batch synthesis")
                item_slug = (item.id or f"item_{idx:03d}").replace("/", "_")
                raw_wav = state.settings.outputs_dir / f".batch_{batch_id}_{idx}.wav"
                active_raw_wav = raw_wav
                out_name = f"batch_{batch_id}_{item_slug}.{output_format}"
                out_path = state.settings.outputs_dir / out_name
                eff_model = item.model_id or default_model_id
                eff_voice = item.voice_id or default_voice_id
                anchor = (
                    _get_or_create_anchor(
                        default_anchors,
                        eff_model or "",
                        state.settings.outputs_dir,
                        batch_id,
                    )
                    if eff_voice is None
                    else None
                )

                await synthesize_to_wav_unlocked(
                    state,
                    model_id_or_repo=eff_model,
                    text=item.text,
                    voice_id_or_name=eff_voice,
                    speed=item.speed,
                    language=item.language,
                    output_path=raw_wav,
                    record_history=False,
                    job_id=job_holder.get("id"),
                    report_progress=False,
                    voice_anchor=anchor,
                )
                _check_cancelled(state, job_holder, "Batch synthesis")
                dur = wav_duration_sec(raw_wav)
                if output_format == "wav":
                    raw_wav.replace(out_path)
                else:
                    await asyncio.to_thread(convert_wav_to_format, raw_wav, output_format, out_path)
                    raw_wav.unlink(missing_ok=True)
                active_raw_wav = None

                created_files.append(out_path)
                outputs.append(
                    {
                        "id": item.id or str(idx),
                        "filename": out_name,
                        "audio_url": f"/api/v1/outputs/{out_name}",
                        "duration_sec": round(dur, 3),
                    }
                )
                _report_prod_progress(
                    state,
                    job_holder,
                    idx / denom,
                    chunk=idx,
                    total=total,
                )

            zip_filename: str | None = None
            zip_url: str | None = None
            if bundle_zip:
                _check_cancelled(state, job_holder, "Batch synthesis")
                _report_prod_progress(
                    state,
                    job_holder,
                    total / denom,
                    chunk=total,
                    total=total,
                    stage="finalizing",
                )
                zip_filename = f"batch_{batch_id}.zip"
                zip_path = state.settings.outputs_dir / zip_filename
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for path in created_files:
                        zf.write(path, arcname=path.name)
                zip_url = f"/api/v1/outputs/{zip_filename}"

            return {
                "count": len(outputs),
                "items": outputs,
                "zip_filename": zip_filename,
                "zip_url": zip_url,
            }
        except BaseException:
            if active_raw_wav is not None:
                active_raw_wav.unlink(missing_ok=True)
            for path in created_files:
                path.unlink(missing_ok=True)
            if zip_path is not None:
                zip_path.unlink(missing_ok=True)
            raise
        finally:
            for anchor in default_anchors.values():
                anchor.cleanup()

    job_state, future = state.queue.submit("batch_tts", 2, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}


_MAX_COVER_IMAGE_BYTES = 5 * 1024 * 1024


def _decode_cover_image_to_temp(cover_b64: str, dst_dir: Path, work_id: str) -> Path:
    """Validate and decode a base64 JPEG/PNG/WebP cover image into a temporary file."""
    payload = cover_b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid cover image base64 payload") from exc

    if not raw or len(raw) > _MAX_COVER_IMAGE_BYTES:
        raise ValueError("Cover image must be non-empty and under 5 MB")

    if raw.startswith(b"\xff\xd8\xff"):
        ext = ".jpg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        ext = ".png"
    elif len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        ext = ".webp"
    else:
        raise ValueError("Cover image must be a valid JPEG, PNG, or WebP file")

    dst_dir.mkdir(parents=True, exist_ok=True)
    cover_path = dst_dir / f".ab_cover_{work_id}{ext}"
    cover_path.write_bytes(raw)
    return cover_path


async def export_audiobook_pipeline(
    state: Any,
    *,
    title: str,
    author: str,
    chapters: list[AudiobookChapter],
    default_model_id: str | None = None,
    default_voice_id: str | None = None,
    normalize_lufs: float | None = -16.0,
    default_speed: float = 1.0,
    sentence_pause_sec: float = 0.0,
    newline_pause_sec: float = 0.0,
    chapter_pause_sec: float = 1.5,
    speak_chapter_title: bool = True,
    output_format: Literal["m4b", "mp3"] = "m4b",
    cover_image_base64: str | None = None,
) -> dict[str, Any]:
    """Synthesize chapters and mux them into a chaptered .m4b or .mp3 audiobook."""
    if not chapters:
        raise ValueError("Audiobook requires at least one chapter")

    work_id = uuid4().hex[:10]
    filename = f"audiobook_{work_id}.{output_format}"
    out_book = state.settings.outputs_dir / filename
    cover_path = (
        _decode_cover_image_to_temp(cover_image_base64, state.settings.outputs_dir, work_id)
        if cover_image_base64 and cover_image_base64.strip()
        else None
    )
    job_holder: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        chap_wavs: list[tuple[str, Path]] = []
        default_anchors: dict[str, VoiceAnchor] = {}
        try:
            total = len(chapters)
            _report_prod_progress(state, job_holder, 0.0, chunk=0, total=total)
            for idx, chap in enumerate(chapters):
                _check_cancelled(state, job_holder, "Audiobook export")
                chap_wav = state.settings.outputs_dir / f".ab_chap_{work_id}_{idx}.wav"
                eff_model = chap.model_id or default_model_id
                eff_voice = chap.voice_id or default_voice_id
                eff_speed = chap.speed if chap.speed is not None else default_speed
                clean_title = chap.title.strip()
                clean_body = chap.text.strip()
                if (
                    speak_chapter_title
                    and clean_title
                    and not clean_body.lower().startswith(clean_title.lower())
                ):
                    chap_input_text = f"{clean_title} [pause 1.2s]\n\n{clean_body}"
                else:
                    chap_input_text = clean_body

                anchor = (
                    _get_or_create_anchor(
                        default_anchors,
                        eff_model or "",
                        state.settings.outputs_dir,
                        work_id,
                    )
                    if eff_voice is None
                    else None
                )

                def _on_subchunk(
                    sub_done: int,
                    sub_total: int,
                    chap_idx: int = idx,
                ) -> None:
                    job_id = job_holder.get("id")
                    if not job_id:
                        return
                    frac = (chap_idx + sub_done / max(sub_total, 1)) / (total + 1)
                    state.queue.update_progress(
                        job_id,
                        frac,
                        {
                            "chunk": chap_idx + 1,
                            "total_chunks": total,
                            "sub_chunk": sub_done,
                            "sub_total": sub_total,
                            "stage": "synthesizing",
                        },
                    )

                await synthesize_to_wav_unlocked(
                    state,
                    model_id_or_repo=eff_model,
                    text=chap_input_text,
                    voice_id_or_name=eff_voice,
                    speed=eff_speed,
                    extra_params={
                        "sentence_pause_sec": sentence_pause_sec,
                        "newline_pause_sec": newline_pause_sec,
                    },
                    output_path=chap_wav,
                    record_history=False,
                    job_id=job_holder.get("id"),
                    report_progress=False,
                    voice_anchor=anchor,
                    on_chunk_progress=_on_subchunk,
                )
                chap_wavs.append((chap.title, chap_wav))
                _report_prod_progress(
                    state,
                    job_holder,
                    (idx + 1) / (total + 1),
                    chunk=idx + 1,
                    total=total,
                )

            _check_cancelled(state, job_holder, "Audiobook export")
            _report_prod_progress(
                state,
                job_holder,
                total / (total + 1),
                chunk=total,
                total=total,
                stage="finalizing",
            )
            _, markers = await asyncio.to_thread(
                export_m4b_audiobook,
                chap_wavs,
                out_book,
                title,
                author,
                normalize_lufs,
                cover_image_path=cover_path,
                chapter_pause_sec=chapter_pause_sec,
                output_format=output_format,
            )
            total_dur = markers[-1]["end_sec"] if markers else 0.0
            return {
                "filename": filename,
                "audio_path": str(out_book),
                "audio_url": f"/api/v1/outputs/{filename}",
                "format": output_format,
                "has_cover": cover_path is not None,
                "duration_sec": total_dur,
                "chapters": markers,
            }
        except BaseException:
            out_book.unlink(missing_ok=True)
            raise
        finally:
            if cover_path is not None:
                cover_path.unlink(missing_ok=True)
            for _, p in chap_wavs:
                p.unlink(missing_ok=True)
            for anchor in default_anchors.values():
                anchor.cleanup()

    job_state, future = state.queue.submit("audiobook_m4b", 2, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}
