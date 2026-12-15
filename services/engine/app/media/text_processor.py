"""Smart text chunking and universal emotion/pause tag preprocessing."""

from __future__ import annotations

import re
from dataclasses import dataclass

PAUSE_TAG_RE = re.compile(
    r"\[(?:nghỉ|nghi|pause)\s+(\d+(?:\.\d+)?)\s*(ms|s)?\]",
    flags=re.IGNORECASE,
)
ANY_TAG_RE = re.compile(r"\[([^\[\]]{1,32})\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;…\n])\s+")
LINE_BREAK_CAPTURE_RE = re.compile(r"(\r?\n(?:[ \t]*\r?\n)*)")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?;…])\s+")
CLAUSE_SPLIT_RE = re.compile(r"(?<=[,:;—–])\s+|(?<=\s-)\s+")

DEFAULT_SINGLE_NEWLINE_PAUSE_SEC = 0.25
DEFAULT_PARAGRAPH_BREAK_PAUSE_SEC = 0.45
DEFAULT_OVERFLOW_PAUSE_SEC = 0.08
MIN_ORPHAN_CHUNK_CHARS = 24

# Map common Vietnamese and English paralinguistic tags to canonical equivalents
EMOTION_GROUPS: list[tuple[str, ...]] = [
    ("[laugh]", "[laughter]", "[chuckle]", "(laughing)", "[cười]"),
    ("[sigh]", "[thở dài]"),
    ("[clear throat]", "[cough]", "[hắng giọng]"),
]


@dataclass(frozen=True)
class SpeechSegment:
    """A single chunk of speech text with optional trailing silence duration."""

    text: str
    pause_after_sec: float = 0.0


def _map_emotion_tags(text: str, supported_emotions: list[str]) -> str:
    supported_lower = {tag.strip().lower(): tag.strip() for tag in supported_emotions}

    def _replace(match: re.Match[str]) -> str:
        raw_tag = f"[{match.group(1).strip()}]"
        lowered = raw_tag.lower()
        if lowered in supported_lower:
            return supported_lower[lowered]

        for group in EMOTION_GROUPS:
            if lowered in group:
                for candidate in group:
                    if candidate in supported_lower:
                        return supported_lower[candidate]
        # Strip unsupported bracketed tags so models do not speak them verbatim
        return ""

    cleaned = ANY_TAG_RE.sub(_replace, text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _rebalance_trailing_orphan(chunks: list[str], max_chars: int) -> list[str]:
    """Prevent tiny trailing overflow chunks by shifting a sentence, clause, or balanced word split."""
    if len(chunks) < 2:
        return chunks

    min_orphan = min(MIN_ORPHAN_CHUNK_CHARS, max(1, max_chars // 3))
    left, right = chunks[-2], chunks[-1]
    if len(right) >= min_orphan:
        return chunks

    # 1. Prefer shifting the trailing sentence from left to right
    sentences = [s.strip() for s in SENTENCE_BOUNDARY_RE.split(left) if s.strip()]
    if len(sentences) >= 2:
        cand_left = " ".join(sentences[:-1])
        cand_right = f"{sentences[-1]} {right}".strip()
        if (
            len(cand_left) >= min_orphan
            and len(cand_right) <= max_chars
            and min(len(cand_left), len(cand_right)) > len(right)
        ):
            return [*chunks[:-2], cand_left, cand_right]

    # 2. Next prefer shifting trailing clause(s) at punctuation boundaries (, : ; — -)
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(left) if c.strip()]
    if len(clauses) >= 2:
        best_clause_split: tuple[int, str, str] | None = None
        for idx in range(len(clauses) - 1, 0, -1):
            cand_left = " ".join(clauses[:idx])
            cand_right = f"{' '.join(clauses[idx:])} {right}".strip()
            if len(cand_right) > max_chars:
                break
            score = min(len(cand_left), len(cand_right))
            if score > len(right) and (best_clause_split is None or score > best_clause_split[0]):
                best_clause_split = (score, cand_left, cand_right)
        if best_clause_split is not None:
            return [*chunks[:-2], best_clause_split[1], best_clause_split[2]]

    # 3. Fallback: rebalance at word midpoint while respecting max_chars
    words = f"{left} {right}".split()
    best_word_split: tuple[int, str, str] | None = None
    for idx in range(1, len(words)):
        cand_left = " ".join(words[:idx])
        cand_right = " ".join(words[idx:])
        if len(cand_left) > max_chars or len(cand_right) > max_chars:
            continue
        score = min(len(cand_left), len(cand_right))
        if score > len(right) and (best_word_split is None or score > best_word_split[0]):
            best_word_split = (score, cand_left, cand_right)
    if best_word_split is not None:
        return [*chunks[:-2], best_word_split[1], best_word_split[2]]

    return chunks


def _chunk_text(text: str, max_chars: int) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_sentence(sentence, max_chars))
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return _rebalance_trailing_orphan(chunks, max_chars)


def _split_by_words(text: str, max_chars: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = word[:max_chars] if len(word) > max_chars else word
    if current:
        out.append(current)
    return out


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    if len(clauses) <= 1:
        return _split_by_words(sentence, max_chars)

    out: list[str] = []
    current = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                out.append(current)
                current = ""
            out.extend(_split_by_words(clause, max_chars))
            continue
        candidate = f"{current} {clause}".strip() if current else clause
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                out.append(current)
            current = clause
    if current:
        out.append(current)
    return out


def _split_lines_with_pauses(
    raw_text: str,
    emotions: list[str],
    nl_pause: float,
    outer_pause: float,
) -> list[tuple[str, float]]:
    """Split text at line breaks and assign natural or custom trailing pauses."""
    tokens = LINE_BREAK_CAPTURE_RE.split(raw_text)
    result: list[tuple[str, float]] = []
    pending_pause = 0.0

    for idx, token in enumerate(tokens):
        if idx % 2 == 1:
            sep_pause = (
                nl_pause
                if nl_pause > 0.0
                else (
                    DEFAULT_PARAGRAPH_BREAK_PAUSE_SEC
                    if token.count("\n") >= 2
                    else DEFAULT_SINGLE_NEWLINE_PAUSE_SEC
                )
            )
            pending_pause = max(pending_pause, sep_pause)
            continue

        cleaned = _map_emotion_tags(token, emotions)
        if not cleaned:
            continue
        if result and pending_pause > 0.0:
            prev_text, _ = result[-1]
            result[-1] = (prev_text, pending_pause)
        result.append((cleaned, outer_pause))
        pending_pause = 0.0

    return result


def _split_chunked_with_trailing_pause(
    cleaned_text: str,
    trailing_pause: float,
    max_chars: int,
) -> list[SpeechSegment]:
    sub_chunks = _chunk_text(cleaned_text, max_chars=max_chars)
    total = len(sub_chunks)
    return [
        SpeechSegment(
            text=chunk,
            pause_after_sec=trailing_pause if idx == total - 1 else DEFAULT_OVERFLOW_PAUSE_SEC,
        )
        for idx, chunk in enumerate(sub_chunks)
    ]


def prepare_speech_segments(
    text: str,
    supported_emotions: list[str] | None = None,
    max_chars: int = 280,
    sentence_pause_sec: float = 0.0,
    newline_pause_sec: float = 0.0,
) -> list[SpeechSegment]:
    """Parse pause/emotion tags and split long text into model-safe speech chunks."""
    emotions = supported_emotions or []
    sent_pause = max(0.0, min(float(sentence_pause_sec), 5.0))
    nl_pause = max(0.0, min(float(newline_pause_sec), 5.0))
    raw_parts: list[tuple[str, float]] = []

    cursor = 0
    for match in PAUSE_TAG_RE.finditer(text):
        part = text[cursor : match.start()].strip()
        value = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        pause_sec = value / 1000.0 if unit == "ms" else value
        pause_sec = max(0.0, min(pause_sec, 10.0))

        if _map_emotion_tags(part, emotions):
            raw_parts.append((part, pause_sec))
        elif raw_parts:
            prev_text, prev_pause = raw_parts[-1]
            raw_parts[-1] = (prev_text, min(10.0, prev_pause + pause_sec))
        cursor = match.end()

    tail = text[cursor:].strip()
    if _map_emotion_tags(tail, emotions):
        raw_parts.append((tail, 0.0))

    final_segments: list[SpeechSegment] = []
    for raw_text, outer_pause in raw_parts:
        lines_with_pauses = _split_lines_with_pauses(raw_text, emotions, nl_pause, outer_pause)
        for clean_line, line_trailing_pause in lines_with_pauses:
            sentences = (
                [s.strip() for s in SENTENCE_BOUNDARY_RE.split(clean_line) if s.strip()]
                if sent_pause > 0.0
                else [clean_line]
            )
            for sent_idx, sentence in enumerate(sentences):
                sent_trailing_pause = (
                    line_trailing_pause if sent_idx == len(sentences) - 1 else sent_pause
                )
                final_segments.extend(
                    _split_chunked_with_trailing_pause(sentence, sent_trailing_pause, max_chars)
                )

    return final_segments
