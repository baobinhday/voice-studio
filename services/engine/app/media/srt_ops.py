"""SubRip (.srt) parser and serializer with per-cue voice/speed overrides."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

TIMESTAMP_RE = re.compile(
    r"(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{3})"
)


class SrtEntry(BaseModel):
    """Single subtitle cue with optional speaker voice/model/speed overrides."""

    index: int = Field(ge=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str
    voice_id: str | None = None
    model_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


def _to_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return int(hours) * 3600.0 + int(minutes) * 60.0 + int(seconds) + int(millis) / 1000.0


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_srt(raw: str) -> list[SrtEntry]:
    """Parse raw .srt content into ordered SrtEntry objects."""
    cleaned = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    blocks = re.split(r"\n\s*\n+", cleaned)
    entries: list[SrtEntry] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        ts_line_idx = 0
        cue_index = len(entries) + 1
        if lines[0].isdigit():
            cue_index = int(lines[0])
            ts_line_idx = 1

        if ts_line_idx >= len(lines):
            continue

        match = TIMESTAMP_RE.search(lines[ts_line_idx])
        if match is None:
            continue

        start_sec = _to_seconds(
            match.group("sh"),
            match.group("sm"),
            match.group("ss"),
            match.group("sms"),
        )
        end_sec = _to_seconds(
            match.group("eh"),
            match.group("em"),
            match.group("es"),
            match.group("ems"),
        )
        end_sec = max(end_sec, start_sec)

        text = " ".join(lines[ts_line_idx + 1 :]).strip()
        if not text:
            continue

        entries.append(
            SrtEntry(
                index=cue_index,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                text=text,
            )
        )
    return entries


def serialize_srt(entries: list[SrtEntry]) -> str:
    """Serialize SrtEntry list back into standard .srt format."""
    blocks: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        num = entry.index if entry.index > 0 else idx
        blocks.append(
            f"{num}\n{_format_srt_ts(entry.start_sec)} --> {_format_srt_ts(entry.end_sec)}\n"
            f"{entry.text.strip()}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")
