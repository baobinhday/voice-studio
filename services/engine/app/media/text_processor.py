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

# Canonical Voice Studio inline sound and delivery expression tags
CANONICAL_SOUND_TAGS: tuple[str, ...] = (
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
    "[sniff]",
    "[shush]",
    "[clear throat]",
)

CANONICAL_DELIVERY_TAGS: tuple[str, ...] = (
    "[angry]",
    "[crying]",
    "[dramatic]",
    "[fear]",
    "[happy]",
    "[narration]",
    "[sarcastic]",
    "[surprised]",
    "[whispering]",
    "[advertisement]",
)

_FISH_SOUND_CANONICAL: tuple[str, ...] = (
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
)
_FISH_DELIVERY_CANONICAL: tuple[str, ...] = (
    "[angry]",
    "[crying]",
    "[dramatic]",
    "[fear]",
    "[happy]",
    "[sarcastic]",
    "[surprised]",
    "[whispering]",
)
_FISH_NATIVE_TAGS: tuple[str, ...] = (
    "(laughing)",
    "(chuckling)",
    "(gasping)",
    "(coughing)",
    "(sighing)",
    "(groaning)",
    "(angry)",
    "(crying loudly)",
    "(dramatic)",
    "(scared)",
    "(happy)",
    "(sarcastic)",
    "(surprised)",
    "(whispering)",
)

_COSYVOICE_SOUND_CANONICAL: tuple[str, ...] = ("[laugh]", "[gasp]", "[cough]", "[sigh]")
_COSYVOICE_NATIVE_TAGS: tuple[str, ...] = ("<laughter>", "<gasp>", "<cough>", "<sigh>")

_OMNIVOICE_SOUND_CANONICAL: tuple[str, ...] = ("[laugh]", "[sigh]")
_OMNIVOICE_NATIVE_TAGS: tuple[str, ...] = ("[laughter]", "[sigh]")
_OMNIVOICE_DELIVERY_CANONICAL: tuple[str, ...] = ("[whispering]",)

_VIENEU_SOUND_CANONICAL: tuple[str, ...] = ("[laugh]", "[sigh]", "[clear throat]")
_VIENEU_NATIVE_TAGS: tuple[str, ...] = ("[cười]", "[thở dài]", "[hắng giọng]")

DELIVERY_INSTRUCTIONS: dict[str, str] = {
    "angry": "Speak in an angry, sharp, intense tone.",
    "furious": "Speak in an angry, sharp, intense tone.",
    "crying": "Speak in a tearful, sorrowful, trembling voice as if crying.",
    "sobbing": "Speak in a tearful, sorrowful, trembling voice as if crying.",
    "sad": "Speak in a tearful, sorrowful, trembling voice as if crying.",
    "dramatic": "Speak in a dramatic, theatrical, emotionally heightened tone.",
    "fear": "Speak in a fearful, anxious, tense voice.",
    "scared": "Speak in a fearful, anxious, tense voice.",
    "afraid": "Speak in a fearful, anxious, tense voice.",
    "happy": "Speak in a happy, bright, upbeat, cheerful tone.",
    "cheerful": "Speak in a happy, bright, upbeat, cheerful tone.",
    "excited": "Speak in a happy, bright, upbeat, cheerful tone.",
    "narration": "Speak in a smooth, clear, engaging audiobook narration style.",
    "story": "Speak in a smooth, clear, engaging audiobook narration style.",
    "storytelling": "Speak in a smooth, clear, engaging audiobook narration style.",
    "sarcastic": "Speak in a dry, ironic, sarcastic tone.",
    "surprised": "Speak in a surprised, astonished, wide-eyed tone.",
    "shocked": "Speak in a surprised, astonished, wide-eyed tone.",
    "whispering": "Speak softly in a quiet, intimate whisper.",
    "whisper": "Speak softly in a quiet, intimate whisper.",
    "advertisement": "Speak in an energetic, persuasive, upbeat commercial advertisement voice.",
    "promo": "Speak in an energetic, persuasive, upbeat commercial advertisement voice.",
    "ad": "Speak in an energetic, persuasive, upbeat commercial advertisement voice.",
    "warm": "Speak in a warm, gentle, friendly, reassuring tone.",
    "serious": "Speak in a serious, calm, composed, authoritative tone.",
    "energetic": "Speak in a lively, energetic, dynamic tone.",
}

# Map common Vietnamese, English, and model-native tags to canonical equivalents
EMOTION_GROUPS: list[tuple[str, ...]] = [
    # Canonical Sounds (9)
    ("[laugh]", "[laughter]", "(laughing)", "<laughter>", "[cười]"),
    ("[chuckle]", "(chuckling)", "[cười nhẹ]"),
    ("[gasp]", "(gasping)", "<gasp>"),
    ("[cough]", "(coughing)", "<cough>"),
    ("[sigh]", "(sighing)", "<sigh>", "[thở dài]"),
    ("[groan]", "(groaning)"),
    ("[sniff]", "(sniffing)"),
    ("[shush]", "(shushing)"),
    ("[clear throat]", "(clearing throat)", "[hắng giọng]"),
    # Canonical Delivery (10)
    ("[angry]", "(angry)", "(furious)", "[tức giận]"),
    ("[crying]", "(crying loudly)", "(sobbing)", "(crying)", "[khóc]"),
    ("[dramatic]", "(dramatic)", "[kịch tính]"),
    ("[fear]", "(scared)", "(fear)", "(fearful)", "[sợ hãi]"),
    ("[happy]", "(happy)", "(cheerful)", "[vui vẻ]"),
    ("[narration]", "(narration)", "[dẫn chuyện]"),
    ("[sarcastic]", "(sarcastic)", "[mỉa mai]"),
    ("[surprised]", "(surprised)", "[ngạc nhiên]"),
    ("[whispering]", "(whispering)", "(whisper)", "[thì thầm]"),
    ("[advertisement]", "(advertisement)", "[quảng cáo]"),
]


def is_omnivoice_model(repo_id: str, driver_id: str) -> bool:
    """Return True when the model belongs to the OmniVoice family (PyTorch or MLX)."""
    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    return driver == "omnivoice" or (driver == "mlx-audio" and "omnivoice" in repo)


def supports_delivery_instruct(repo_id: str, driver_id: str) -> bool:
    """Return True when the model accepts natural-language delivery instructions."""
    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    is_qwen3_voicedesign = "voicedesign" in repo or "voice-design" in repo
    is_qwen3_06b_non_design = "0.6b" in repo and not is_qwen3_voicedesign
    is_qwen3_instruct = (
        (driver == "qwen3-tts" or "qwen3-tts" in repo)
        and "-base" not in repo
        and "/base" not in repo
        and not repo.endswith("base")
        and not is_qwen3_06b_non_design
    )
    is_cosyvoice = driver == "cosyvoice" or "cosyvoice" in repo
    return is_qwen3_instruct or is_cosyvoice


def resolve_model_native_inline_tags(
    repo_id: str,
    driver_id: str,
    driver_emotions: list[str] | None = None,
) -> list[str]:
    """Return exact native inline tags understood by the model tokenizer."""
    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    if driver == "chatterbox":
        return list(CANONICAL_SOUND_TAGS) if "turbo" in repo else []
    if driver == "fish-speech":
        return list(_FISH_NATIVE_TAGS)
    if driver == "cosyvoice":
        return list(_COSYVOICE_NATIVE_TAGS)
    if driver == "omnivoice" or (driver == "mlx-audio" and "omnivoice" in repo):
        return list(_OMNIVOICE_NATIVE_TAGS)
    if driver == "kokoro" or "kokoro" in repo:
        return []
    if driver == "vieneu-tts":
        return list(_VIENEU_NATIVE_TAGS)
    return list(driver_emotions or [])


def resolve_model_supported_tags(
    repo_id: str,
    driver_id: str,
    task_type: str,
    driver_emotions: list[str] | None = None,
) -> dict[str, object]:
    """Resolve canonical sounds, delivery, and pause tags supported by a model."""
    if (task_type or "").lower() != "tts":
        return {"sounds": [], "delivery": [], "pause": None, "syntax": "none"}

    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    pause = "[pause Xs]"

    if driver == "chatterbox":
        if "turbo" in repo:
            return {
                "sounds": list(CANONICAL_SOUND_TAGS),
                "delivery": [],
                "pause": pause,
                "syntax": "brackets",
            }
        return {"sounds": [], "delivery": [], "pause": pause, "syntax": "pause_only"}
    if driver == "fish-speech":
        return {
            "sounds": list(_FISH_SOUND_CANONICAL),
            "delivery": list(_FISH_DELIVERY_CANONICAL),
            "pause": pause,
            "syntax": "parentheses",
        }
    if driver == "cosyvoice":
        return {
            "sounds": list(_COSYVOICE_SOUND_CANONICAL),
            "delivery": list(CANONICAL_DELIVERY_TAGS),
            "pause": pause,
            "syntax": "angle_and_instruct",
        }
    if driver == "qwen3-tts" or "qwen3-tts" in repo:
        if supports_delivery_instruct(repo_id, driver_id):
            return {
                "sounds": [],
                "delivery": list(CANONICAL_DELIVERY_TAGS),
                "pause": pause,
                "syntax": "instruct",
            }
        return {"sounds": [], "delivery": [], "pause": pause, "syntax": "pause_only"}
    if is_omnivoice_model(repo_id, driver_id):
        return {
            "sounds": list(_OMNIVOICE_SOUND_CANONICAL),
            "delivery": list(_OMNIVOICE_DELIVERY_CANONICAL),
            "pause": pause,
            "syntax": "brackets_and_structured_instruct",
        }
    if driver == "kokoro" or "kokoro" in repo:
        return {"sounds": [], "delivery": [], "pause": pause, "syntax": "pause_only"}
    if driver == "vieneu-tts":
        return {
            "sounds": list(_VIENEU_SOUND_CANONICAL),
            "delivery": [],
            "pause": pause,
            "syntax": "brackets_vi",
        }

    sounds: list[str] = []
    delivery: list[str] = []
    for raw in driver_emotions or []:
        low = raw.strip().lower()
        for group in EMOTION_GROUPS:
            if low in group:
                canon = group[0]
                if canon in CANONICAL_SOUND_TAGS and canon not in sounds:
                    sounds.append(canon)
                elif canon in CANONICAL_DELIVERY_TAGS and canon not in delivery:
                    delivery.append(canon)
                break
    return {
        "sounds": sounds,
        "delivery": delivery,
        "pause": pause,
        "syntax": "brackets" if (sounds or delivery) else "pause_only",
    }


CANONICAL_EMOTION_PRESETS: tuple[str, ...] = (
    "neutral",
    "happy",
    "warm",
    "serious",
    "story",
    "energetic",
)

OMNIVOICE_STRUCTURED_STYLE_HINT = (
    "Comma-separated attributes: gender (male, female), age (child, teenager, young adult, "
    "middle-aged, elderly), pitch (very low pitch, low pitch, moderate pitch, high pitch, "
    "very high pitch), style (whisper), English accents (e.g. british accent), or Chinese dialects."
)


def resolve_model_expression_support(
    repo_id: str,
    driver_id: str,
    task_type: str,
    is_cloned_voice: bool = False,
) -> dict[str, object]:
    """Resolve emotion/tone and style-prompt capabilities for a TTS model and voice kind."""
    if (task_type or "").lower() != "tts":
        return {
            "supports_emotion_tone": False,
            "emotion_presets": [],
            "supports_style_prompt": False,
            "style_prompt_mode": "none",
            "structured_style_hint": None,
        }

    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    is_qwen3 = driver == "qwen3-tts" or "qwen3-tts" in repo
    is_voxcpm = driver == "voxcpm" or (driver == "mlx-audio" and "voxcpm" in repo)
    is_omni = is_omnivoice_model(repo_id, driver_id)
    freeform_delivery = supports_delivery_instruct(repo_id, driver_id) and not (
        is_qwen3 and is_cloned_voice
    )

    if freeform_delivery or is_voxcpm:
        supports_style_prompt = True
        style_prompt_mode = "freeform"
        structured_style_hint: str | None = None
    elif is_omni and not is_cloned_voice:
        supports_style_prompt = True
        style_prompt_mode = "structured_omnivoice"
        structured_style_hint = OMNIVOICE_STRUCTURED_STYLE_HINT
    else:
        supports_style_prompt = False
        style_prompt_mode = "none"
        structured_style_hint = None

    return {
        "supports_emotion_tone": freeform_delivery,
        "emotion_presets": list(CANONICAL_EMOTION_PRESETS) if freeform_delivery else [],
        "supports_style_prompt": supports_style_prompt,
        "style_prompt_mode": style_prompt_mode,
        "structured_style_hint": structured_style_hint,
    }


def delivery_tag_to_instruction(tag_or_name: str | None) -> str | None:
    """Map a canonical delivery tag or preset emotion name to natural-language instructions."""
    if not tag_or_name:
        return None
    key = tag_or_name.strip().lstrip("[(<").rstrip("])>").strip().lower()
    return DELIVERY_INSTRUCTIONS.get(key)


def delivery_instructions_map() -> dict[str, str]:
    """Return canonical delivery tag -> instruction text mapping for API/MCP discovery."""
    return {
        tag: DELIVERY_INSTRUCTIONS[tag.strip("[]")]
        for tag in CANONICAL_DELIVERY_TAGS
        if tag.strip("[]") in DELIVERY_INSTRUCTIONS
    }


def _extract_delivery_tag(text: str) -> str | None:
    for match in ANY_TAG_RE.finditer(text):
        lowered = f"[{match.group(1).strip().lower()}]"
        if lowered in CANONICAL_DELIVERY_TAGS:
            return lowered
        for group in EMOTION_GROUPS:
            canon = group[0]
            if canon in CANONICAL_DELIVERY_TAGS and lowered in group:
                return canon
    return None


@dataclass(frozen=True)
class SpeechSegment:
    """A single chunk of speech text with optional trailing silence duration."""

    text: str
    pause_after_sec: float = 0.0
    delivery_tag: str | None = None


_EMOTION_FALLBACKS: dict[str, tuple[str, ...]] = {
    "[clear throat]": ("[cough]", "(coughing)", "<cough>", "[hắng giọng]"),
    "[chuckle]": ("[laugh]", "[laughter]", "(laughing)", "<laughter>", "[cười]"),
}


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
        for candidate in _EMOTION_FALLBACKS.get(lowered, ()):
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
) -> list[tuple[str, float, str | None]]:
    """Split text at line breaks and assign natural or custom trailing pauses."""
    tokens = LINE_BREAK_CAPTURE_RE.split(raw_text)
    result: list[tuple[str, float, str | None]] = []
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

        delivery_tag = _extract_delivery_tag(token)
        cleaned = _map_emotion_tags(token, emotions)
        if not cleaned:
            continue
        if result and pending_pause > 0.0:
            prev_text, _, prev_delivery = result[-1]
            result[-1] = (prev_text, pending_pause, prev_delivery)
        result.append((cleaned, outer_pause, delivery_tag))
        pending_pause = 0.0

    return result


def _split_chunked_with_trailing_pause(
    cleaned_text: str,
    trailing_pause: float,
    max_chars: int,
    delivery_tag: str | None = None,
) -> list[SpeechSegment]:
    sub_chunks = _chunk_text(cleaned_text, max_chars=max_chars)
    total = len(sub_chunks)
    return [
        SpeechSegment(
            text=chunk,
            pause_after_sec=trailing_pause if idx == total - 1 else DEFAULT_OVERFLOW_PAUSE_SEC,
            delivery_tag=delivery_tag,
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
        for clean_line, line_trailing_pause, delivery_tag in lines_with_pauses:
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
                    _split_chunked_with_trailing_pause(
                        sentence,
                        sent_trailing_pause,
                        max_chars,
                        delivery_tag=delivery_tag,
                    )
                )

    return final_segments
