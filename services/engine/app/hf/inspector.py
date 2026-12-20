"""Hugging Face Hub Inspector: task detection, driver routing, size estimation, and security."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from huggingface_hub import HfApi
from pydantic import BaseModel, Field

from ..core.hardware import HardwareProfile
from .catalog import (
    ModelCompatibility,
    ModelTaskType,
    estimate_ram_from_metadata,
    evaluate_compatibility,
)

CURATED_RECIPES: dict[str, dict[str, Any]] = {
    "pnnbao-ump/vieneu-tts": {"task": "tts", "driver": "vieneu-tts", "cloning": True},
    "pnnbao-ump/vieneu-tts-v3-turbo": {"task": "tts", "driver": "vieneu-tts", "cloning": True},
    "pnnbao-ump/vieneu-tts-0.3b-q4-gguf": {"task": "tts", "driver": "vieneu-tts", "cloning": True},
    "pnnbao-ump/vieneu-tts-0.3b": {"task": "tts", "driver": "vieneu-tts", "cloning": True},
    "zeroweight-ai/zerotts": {"task": "tts", "driver": "zerotts", "cloning": False},
    "onnx-community/kokoro-82m-v1.0-onnx": {"task": "tts", "driver": "kokoro", "cloning": False},
    "hexgrad/kokoro-82m": {"task": "tts", "driver": "kokoro", "cloning": False},
    "resembleai/chatterbox": {"task": "tts", "driver": "chatterbox", "cloning": True},
    "resembleai/chatterbox-turbo": {"task": "tts", "driver": "chatterbox", "cloning": True},
    "qwen/qwen3-tts-12hz-1.7b-customvoice": {"task": "tts", "driver": "qwen3-tts", "cloning": True},
    "qwen/qwen3-tts-12hz-0.6b-customvoice": {"task": "tts", "driver": "qwen3-tts", "cloning": False},
    "qwen/qwen3-tts-12hz-1.7b-base": {"task": "tts", "driver": "qwen3-tts", "cloning": True},
    "qwen/qwen3-tts-12hz-0.6b-base": {"task": "tts", "driver": "qwen3-tts", "cloning": True},
    "qwen/qwen3-tts-12hz-1.7b-voicedesign": {"task": "tts", "driver": "qwen3-tts", "cloning": True},
    "yatharths/luxtts": {"task": "tts", "driver": "luxtts", "cloning": True},
    "openbmb/voxcpm2": {"task": "tts", "driver": "voxcpm", "cloning": True},
    "mlx-community/voxcpm2-4bit": {"task": "tts", "driver": "mlx-audio", "cloning": True},
    "mlx-community/voxcpm2-bf16": {"task": "tts", "driver": "mlx-audio", "cloning": True},
    "k2-fsa/omnivoice": {"task": "tts", "driver": "omnivoice", "cloning": True},
    "mlx-community/omnivoice-8bit": {"task": "tts", "driver": "mlx-audio", "cloning": True},
    "mlx-community/omnivoice-bf16": {"task": "tts", "driver": "mlx-audio", "cloning": True},
    "systran/faster-whisper-large-v3": {"task": "stt", "driver": "faster-whisper", "cloning": False},
    "ggerganov/whisper.cpp": {"task": "stt", "driver": "faster-whisper", "cloning": False},
    "ggml-org/whisper.cpp": {"task": "stt", "driver": "faster-whisper", "cloning": False},
    "swivid/f5-tts": {"task": "tts", "driver": "f5-tts", "cloning": True},
    "hynt/f5-tts-vietnamese-vivoice": {"task": "tts", "driver": "f5-tts", "cloning": True},
    "mlx-community/f5-tts-mlx": {"task": "tts", "driver": "mlx-audio", "cloning": True},
    "fishaudio/openaudio-s1-mini": {"task": "tts", "driver": "fish-speech", "cloning": True},
    "fishaudio/fish-speech-1.5": {"task": "tts", "driver": "fish-speech", "cloning": True},
    "funaudiollm/cosyvoice2-0.5b": {"task": "tts", "driver": "cosyvoice", "cloning": True},
    "coqui/xtts-v2": {"task": "tts", "driver": "coqui-tts", "cloning": True},
    "capleaf/vixtts": {"task": "tts", "driver": "coqui-tts", "cloning": True},
    "openai/whisper-large-v3-turbo": {"task": "stt", "driver": "transformers", "cloning": False},
    "ace-step/ace-step1.5": {"task": "music", "driver": "ace-step", "cloning": False},
    "ace-music/ace-step1.5": {"task": "music", "driver": "ace-step", "cloning": False},
    "heartmula/heartmula-oss-3b": {"task": "music", "driver": "heartmula", "cloning": False},
    "facebook/musicgen-small": {"task": "music", "driver": "transformers", "cloning": False},
    "facebook/musicgen-medium": {"task": "music", "driver": "transformers", "cloning": False},
    "lainlives/audio-separator-models": {"task": "stem", "driver": "audio-separator", "cloning": False},
    "amphion/vevo1.5": {"task": "svc", "driver": "amphion-vevo", "cloning": True},
}

WEIGHT_EXTENSIONS = (".safetensors", ".onnx", ".gguf", ".bin", ".pt", ".ckpt", ".pth")
CACHE_WEIGHT_EXTENSIONS = (*WEIGHT_EXTENSIONS, ".th")
PICKLE_EXTENSIONS = (".bin", ".pt", ".ckpt", ".pth")
NON_WEIGHT_AUX_FILENAMES = frozenset(
    {"training_args.bin", "optimizer.pt", "scheduler.pt", "scaler.pt"}
)
AUXILIARY_REPO_KEYWORDS = (
    "tokenizer",
    "vocoder",
    "vocos",
    "feature-extractor",
    "feature_extractor",
    "embedding",
    "embed",
    "diariz",
    "aligner",
    "punctuation",
    "silero",
    "blink-code",
)
_VAD_SEGMENT_RE = re.compile(r"(?:^|[-_/])vad(?:[-_/]|$)")
SUPPORTED_TRANSFORMERS_TTS_MODEL_TYPES = frozenset(
    {
        "bark",
        "vits",
        "speecht5",
        "seamless_m4t",
        "seamless_m4t_v2",
        "fastspeech2_conformer",
        "csm",
        "mms",
    }
)
SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES = frozenset(
    {
        "whisper",
        "wav2vec2",
        "wav2vec2-bert",
        "wav2vec2_bert",
        "wav2vec2-conformer",
        "hubert",
        "sew",
        "sew-d",
        "unispeech",
        "unispeech-sat",
        "speech_to_text",
        "seamless_m4t",
        "seamless_m4t_v2",
        "moonshine",
        "granite_speech",
        "mms",
    }
)
SUPPORTED_TRANSFORMERS_MUSIC_MODEL_TYPES = frozenset({"musicgen", "musicgen_melody"})
NON_AUDIO_MODEL_TYPES = frozenset(
    {
        "llama",
        "mistral",
        "mixtral",
        "qwen2",
        "qwen3",
        "qwen2_vl",
        "qwen2_5_vl",
        "gemma",
        "gemma2",
        "gemma3",
        "phi",
        "phi3",
        "deepseek_v2",
        "deepseek_v3",
        "gpt2",
        "gpt_neox",
        "bert",
        "roberta",
        "xlm-roberta",
        "deberta",
        "electra",
        "t5",
        "mt5",
        "clip",
        "siglip",
        "vit",
        "llava",
        "internvl",
        "blip",
        "florence2",
    }
)


class HFSecurityReport(BaseModel):
    """Security assessment for a Hugging Face repository."""

    badge: Literal["verified_safe", "requires_remote_code", "pickle_warning"]
    requires_trust_remote_code: bool = False
    has_pickle_weights: bool = False
    python_files: list[str] = Field(default_factory=list)
    summary: str


class HFInspectResult(BaseModel):
    """Structured inspection output returned before downloading a repo."""

    repo_id: str
    revision_sha: str
    pipeline_tag: str | None = None
    task_type: ModelTaskType | Literal["unknown"]
    recommended_driver: str
    supported_drivers: list[str] = Field(default_factory=list)
    capabilities: dict[str, Any] = Field(default_factory=dict)
    estimated_disk_bytes: int
    estimated_ram_bytes: int
    files_count: int
    security: HFSecurityReport
    compatibility: ModelCompatibility | None = None
    tags: list[str] = Field(default_factory=list)


def normalize_repo_id(raw: str) -> str:
    """Extract canonical 'owner/repo' from a Hugging Face repo ID or URL."""
    text = raw.strip()
    if not text:
        raise ValueError("Repository ID or URL cannot be empty")

    if text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        if "huggingface.co" not in parsed.netloc.lower():
            raise ValueError("URL must point to huggingface.co")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid Hugging Face URL: {raw}")
        return f"{parts[0]}/{parts[1]}"

    text = text.strip("/")
    if text.count("/") != 1 or not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", text):
        raise ValueError(f"Expected 'owner/repo' format, got: {raw}")
    return text


def _classify_task(
    repo_id: str,
    pipeline_tag: str | None,
    tags: list[str],
    config_data: dict[str, Any],
) -> ModelTaskType | Literal["unknown"]:
    curated = CURATED_RECIPES.get(repo_id.lower())
    if curated:
        return curated["task"]

    lowered_repo = repo_id.lower()
    lowered_tags = {t.lower() for t in tags}
    if (
        "audio-separator" in lowered_repo
        or "roformer" in lowered_repo
        or "demucs" in lowered_repo
        or "demucs" in lowered_tags
        or pipeline_tag == "source-separation"
        or "source-separation" in lowered_tags
    ):
        return "stem"
    if (
        "vevo" in lowered_repo
        or "amphion/vevo" in lowered_repo
        or "vevo" in lowered_tags
        or pipeline_tag == "voice-conversion"
        or "voice-conversion" in lowered_tags
    ):
        return "svc"
    if (
        "ace-step" in lowered_repo
        or "ace-step" in lowered_tags
        or "heartmula" in lowered_repo
        or "heartmula" in lowered_tags
        or "musicgen" in lowered_repo
        or pipeline_tag in {"text-to-music", "music-generation"}
        or bool(lowered_tags & {"text-to-music", "music-generation"})
    ):
        return "music"
    if pipeline_tag in {"text-to-speech", "text-to-audio"} or "text-to-speech" in lowered_tags:
        return "tts"
    if pipeline_tag == "automatic-speech-recognition" or "automatic-speech-recognition" in lowered_tags:
        return "stt"

    model_type = str(config_data.get("model_type", "")).lower()
    model_arch = str(config_data.get("model", "")).lower()
    if any(k in model_type for k in ("whisper", "wav2vec2", "hubert", "parakeet", "sensevoice")):
        return "stt"
    if any(k in model_type for k in ("acestep", "ace_step", "musicgen")):
        return "music"
    if model_arch == "xtts" or any(
        k in model_type
        for k in (
            "bark",
            "vits",
            "speecht5",
            "kokoro",
            "qwen3_tts",
            "tts",
            "xtts",
            "voxcpm",
            "omnivoice",
            "f5-tts",
            "fish-speech",
            "openaudio",
            "cosyvoice",
        )
    ):
        return "tts"

    if any(
        k in lowered_repo
        for k in (
            "tts",
            "xtts",
            "voice",
            "kokoro",
            "chatterbox",
            "speech",
            "voxcpm",
            "omnivoice",
            "f5-tts",
            "fish-speech",
            "openaudio",
            "cosyvoice",
            "luxtts",
        )
    ):
        return "tts"
    if any(k in lowered_repo for k in ("whisper", "asr", "stt", "transcrib")):
        return "stt"
    return "unknown"


def _select_driver(
    repo_id: str,
    siblings: list[str],
    tags: list[str],
    config_data: dict[str, Any],
    hardware: HardwareProfile,
) -> tuple[str, list[str]]:
    lowered_files = [f.lower() for f in siblings]
    lowered_tags = {t.lower() for t in tags}
    lowered_repo = repo_id.lower()
    model_type = str(config_data.get("model_type", "")).lower()

    has_gguf = any(f.endswith(".gguf") for f in lowered_files)
    has_onnx = any(f.endswith(".onnx") for f in lowered_files)
    has_ggml_whisper = any(
        f.rsplit("/", 1)[-1].startswith("ggml-") and f.endswith(".bin") for f in lowered_files
    )
    is_mlx = "mlx" in lowered_tags or lowered_repo.startswith("mlx-community/") or "mlx" in lowered_repo

    candidates: list[str] = []
    if is_mlx and "mlx" in hardware.accelerators:
        candidates.append("mlx-audio")
    if has_onnx or has_gguf:
        candidates.append("onnx-gguf")
    if "config.json" in lowered_files or config_data or "transformers" in lowered_tags:
        candidates.append("transformers")

    curated = CURATED_RECIPES.get(lowered_repo)
    if curated:
        curated_driver = curated["driver"]
        if not (is_mlx and "mlx" in hardware.accelerators) or curated_driver == "mlx-audio":
            if curated_driver in candidates:
                candidates.remove(curated_driver)
            candidates.insert(0, curated_driver)
        elif curated_driver not in candidates:
            candidates.append(curated_driver)
    elif "vieneu-tts" in lowered_repo and not is_mlx and "vieneu-tts" not in candidates:
        candidates.insert(0, "vieneu-tts")
    elif (
        "zerotts" in lowered_repo
        and not has_gguf
        and "gguf" not in lowered_repo
        and not is_mlx
        and "zerotts" not in candidates
    ):
        candidates.insert(0, "zerotts")
    elif (
        ("faster-whisper" in lowered_repo or "whisper.cpp" in lowered_repo or has_ggml_whisper)
        and "faster-whisper" not in candidates
    ):
        candidates.insert(0, "faster-whisper")
    elif (
        ("qwen3-tts" in lowered_repo or model_type == "qwen3_tts")
        and not is_mlx
        and "qwen3-tts" not in candidates
    ):
        candidates.insert(0, "qwen3-tts")
    elif "chatterbox" in lowered_repo and not is_mlx and "chatterbox" not in candidates:
        candidates.insert(0, "chatterbox")
    elif "luxtts" in lowered_repo and not is_mlx and "luxtts" not in candidates:
        candidates.insert(0, "luxtts")
    elif (
        ("voxcpm" in lowered_repo or model_type == "voxcpm")
        and not is_mlx
        and "voxcpm" not in candidates
    ):
        candidates.insert(0, "voxcpm")
    elif (
        ("omnivoice" in lowered_repo or model_type == "omnivoice")
        and not is_mlx
        and "omnivoice" not in candidates
    ):
        candidates.insert(0, "omnivoice")
    elif "kokoro" in lowered_repo and not is_mlx and "kokoro" not in candidates:
        candidates.insert(0, "kokoro")
    elif "f5-tts" in lowered_repo and not is_mlx and "f5-tts" not in candidates:
        candidates.insert(0, "f5-tts")
    elif (
        ("fish-speech" in lowered_repo or "openaudio" in lowered_repo)
        and not is_mlx
        and "fish-speech" not in candidates
    ):
        candidates.insert(0, "fish-speech")
    elif (
        ("cosyvoice" in lowered_repo or "cosyvoice" in model_type)
        and not is_mlx
        and "cosyvoice" not in candidates
    ):
        candidates.insert(0, "cosyvoice")
    elif "ace-step" in lowered_repo and "ace-step" not in candidates:
        candidates.insert(0, "ace-step")
    elif "heartmula" in lowered_repo and "heartmula" not in candidates:
        candidates.insert(0, "heartmula")
    elif "musicgen" in lowered_repo:
        if "transformers" in candidates:
            candidates.remove("transformers")
        candidates.insert(0, "transformers")
    elif (
        ("audio-separator" in lowered_repo or "roformer" in lowered_repo or "demucs" in lowered_repo)
        and "audio-separator" not in candidates
    ):
        candidates.insert(0, "audio-separator")
    elif ("amphion/vevo" in lowered_repo or "vevosing" in lowered_repo) and "amphion-vevo" not in candidates:
        candidates.insert(0, "amphion-vevo")
    elif (
        (
            "xtts" in lowered_repo
            or model_type == "xtts"
            or str(config_data.get("model", "")).lower() == "xtts"
        )
        and not is_mlx
        and "coqui-tts" not in candidates
    ):
        candidates.insert(0, "coqui-tts")

    if not candidates:
        candidates.append("transformers")

    return candidates[0], candidates


def resolve_preferred_driver_for_local_model(
    *,
    hf_repo_id: str,
    local_path: str,
    current_driver_id: str,
    hardware: HardwareProfile,
    available_drivers: set[str],
) -> str:
    """Re-route stale 'transformers' (or missing) driver assignments to dedicated drivers."""
    if current_driver_id != "transformers" and current_driver_id in available_drivers:
        return current_driver_id

    config_data: dict[str, Any] = {}
    cfg_file = Path(local_path) / "config.json"
    if cfg_file.is_file():
        try:
            config_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config_data = {}

    _, candidates = _select_driver(hf_repo_id, [], [], config_data, hardware)
    for cand in candidates:
        if cand in available_drivers:
            return cand
    return current_driver_id


def _build_security_report(
    siblings: list[str],
    config_data: dict[str, Any],
) -> HFSecurityReport:
    py_files = [f for f in siblings if f.lower().endswith(".py")]
    has_auto_map = isinstance(config_data.get("auto_map"), dict) and bool(config_data["auto_map"])
    requires_remote = bool(py_files) or has_auto_map

    has_safetensors = any(f.lower().endswith(".safetensors") for f in siblings)
    has_pickle = any(
        f.lower().endswith(PICKLE_EXTENSIONS)
        and not (
            f.rsplit("/", 1)[-1].lower().startswith("ggml-") and f.lower().endswith(".bin")
        )
        for f in siblings
    ) and not has_safetensors

    if requires_remote:
        return HFSecurityReport(
            badge="requires_remote_code",
            requires_trust_remote_code=True,
            has_pickle_weights=has_pickle,
            python_files=py_files,
            summary="Repo contains Python code / auto_map requiring explicit user approval.",
        )
    if has_pickle:
        return HFSecurityReport(
            badge="pickle_warning",
            requires_trust_remote_code=False,
            has_pickle_weights=True,
            python_files=[],
            summary="Repo uses legacy pickle weights (.bin/.pt) instead of safetensors/onnx/gguf.",
        )
    return HFSecurityReport(
        badge="verified_safe",
        requires_trust_remote_code=False,
        has_pickle_weights=False,
        python_files=[],
        summary="Weights-only repository (safetensors/onnx/gguf); no executable Python code.",
    )


def inspect_repo_sync(
    raw_repo: str,
    hardware: HardwareProfile,
    hf_token: str | None = None,
    api: HfApi | None = None,
) -> HFInspectResult:
    """Inspect a Hugging Face repo synchronously (run inside thread executor)."""
    repo_id = normalize_repo_id(raw_repo)
    client = api or HfApi(token=hf_token)
    info = client.model_info(repo_id=repo_id, files_metadata=True, token=hf_token)

    siblings_meta = info.siblings or []
    filenames = [s.rfilename for s in siblings_meta]
    weight_bytes = sum(
        int(s.size or 0)
        for s in siblings_meta
        if s.rfilename.lower().endswith(WEIGHT_EXTENSIONS)
    )
    total_bytes = sum(int(s.size or 0) for s in siblings_meta)
    estimated_disk = total_bytes or weight_bytes
    estimated_ram = int((weight_bytes or estimated_disk) * 1.35) + 512 * 1024 * 1024

    config_data: dict[str, Any] = {}
    if "config.json" in filenames:
        try:
            cfg_path = client.hf_hub_download(repo_id=repo_id, filename="config.json", token=hf_token)
            config_data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config_data = {}

    tags = list(info.tags or [])
    task_type = _classify_task(repo_id, info.pipeline_tag, tags, config_data)
    recommended_driver, supported_drivers = _select_driver(
        repo_id, filenames, tags, config_data, hardware
    )
    security = _build_security_report(filenames, config_data)
    compatibility = evaluate_compatibility(
        repo_id=info.id or repo_id,
        task_type=task_type,
        pipeline_tag=info.pipeline_tag,
        tags=tags,
        driver=recommended_driver,
        estimated_ram_bytes=estimated_ram,
        hardware=hardware,
    )

    return HFInspectResult(
        repo_id=info.id or repo_id,
        revision_sha=info.sha or "main",
        pipeline_tag=info.pipeline_tag,
        task_type=task_type,
        recommended_driver=recommended_driver,
        supported_drivers=supported_drivers,
        capabilities={
            "voice_cloning": CURATED_RECIPES.get(repo_id.lower(), {}).get("cloning", False),
            "multilingual": len(tags) > 0,
        },
        estimated_disk_bytes=estimated_disk,
        estimated_ram_bytes=estimated_ram,
        files_count=len(filenames),
        security=security,
        compatibility=compatibility,
        tags=tags[:15],
    )


def search_hf_models_sync(
    query: str,
    task: str | None = None,
    limit: int = 12,
    hf_token: str | None = None,
    api: HfApi | None = None,
    hardware: HardwareProfile | None = None,
    compatible_only: bool = True,
    smooth_only: bool = False,
) -> dict[str, Any]:
    """Search Hugging Face Hub for TTS/STT models filtered for host compatibility."""
    client = api or HfApi(token=hf_token)
    if task == "tts":
        pipeline_filters = ["text-to-speech"]
    elif task == "stt":
        pipeline_filters = ["automatic-speech-recognition"]
    elif task == "music":
        pipeline_filters = ["text-to-audio"]
    elif task in {"stem", "svc"}:
        pipeline_filters = ["audio-to-audio"]
    elif task == "music_suite":
        pipeline_filters = ["text-to-audio", "audio-to-audio"]
    else:
        pipeline_filters = ["text-to-speech", "automatic-speech-recognition", "text-to-audio", "audio-to-audio"]

    fetch_limit = min(60, max(limit * 3, 24))
    seen_ids: set[str] = set()
    raw_models: list[Any] = []
    per_filter_limit = max(12, fetch_limit // len(pipeline_filters))

    for pipeline_filter in pipeline_filters:
        results = client.list_models(
            search=query.strip() or None,
            pipeline_tag=pipeline_filter,
            sort="downloads",
            limit=per_filter_limit,
        )
        for model in results:
            if model.id not in seen_ids:
                seen_ids.add(model.id)
                raw_models.append(model)

    if query.strip():
        fallback_results = client.list_models(
            search=query.strip(),
            sort="downloads",
            limit=per_filter_limit,
        )
        for model in fallback_results:
            if model.id not in seen_ids:
                seen_ids.add(model.id)
                raw_models.append(model)

    tier_rank = {"optimal": 0, "compatible": 1, "heavy": 2, "incompatible": 3}
    items: list[dict[str, Any]] = []
    filtered_out_count = 0

    for model in raw_models:
        repo_id = model.id
        pipeline_tag = getattr(model, "pipeline_tag", None)
        downloads = int(getattr(model, "downloads", 0) or 0)
        likes = int(getattr(model, "likes", 0) or 0)
        tags = list(getattr(model, "tags", []) or [])
        task_type = _classify_task(repo_id, pipeline_tag, tags, {})
        if task == "music_suite":
            if task_type not in {"music", "stem", "svc"}:
                filtered_out_count += 1
                continue
        elif task in {"tts", "stt", "music", "stem", "svc"} and task_type != task:
            filtered_out_count += 1
            continue
        est_ram = estimate_ram_from_metadata(repo_id, tags)

        recommended_driver = "transformers"
        compat_dict: dict[str, Any] | None = None
        tier_val = "compatible"

        if hardware is not None:
            recommended_driver, _ = _select_driver(repo_id, [], tags, {}, hardware)
            compat = evaluate_compatibility(
                repo_id=repo_id,
                task_type=task_type,
                pipeline_tag=pipeline_tag,
                tags=tags,
                driver=recommended_driver,
                estimated_ram_bytes=est_ram,
                hardware=hardware,
            )
            if compatible_only and not compat.compatible:
                filtered_out_count += 1
                continue
            if smooth_only and not compat.smooth:
                filtered_out_count += 1
                continue
            tier_val = compat.tier
            compat_dict = compat.model_dump()

        items.append(
            {
                "repo_id": repo_id,
                "pipeline_tag": pipeline_tag,
                "task_type": task_type,
                "recommended_driver": recommended_driver,
                "estimated_ram_bytes": est_ram,
                "downloads": downloads,
                "likes": likes,
                "tags": tags[:8],
                "compatibility": compat_dict,
                "_tier_rank": tier_rank.get(tier_val, 2),
            }
        )

    items.sort(key=lambda item: (item["_tier_rank"], -item["downloads"]))
    trimmed = [{k: v for k, v in item.items() if k != "_tier_rank"} for item in items[:limit]]
    return {"items": trimmed, "filtered_out_count": filtered_out_count}


def is_auxiliary_audio_repo(repo_id: str) -> bool:
    """Return True if repo looks like a non-standalone vocoder, tokenizer, embedder, or VAD helper."""
    lowered = repo_id.strip().lower()
    if lowered in CURATED_RECIPES:
        return False
    if any(kw in lowered for kw in AUXILIARY_REPO_KEYWORDS):
        return True
    return bool(_VAD_SEGMENT_RE.search(lowered))


def is_supported_transformers_config(task_type: str, config_data: dict[str, Any]) -> bool:
    """Check whether local `config.json` matches an architecture runnable via the transformers driver."""
    model_type = str(config_data.get("model_type") or "").strip().lower()
    architectures = [
        str(a) for a in (config_data.get("architectures") or []) if isinstance(a, str)
    ]
    if task_type == "tts":
        return model_type in SUPPORTED_TRANSFORMERS_TTS_MODEL_TYPES or any(
            "TextToAudio" in a or "VitsModel" in a or "BarkModel" in a or "SpeechT5ForTextToSpeech" in a
            for a in architectures
        )
    if task_type == "stt":
        return model_type in SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES or any(
            "ForCTC" in a or "ForSpeechSeq2Seq" in a for a in architectures
        )
    if task_type == "music":
        return model_type in SUPPORTED_TRANSFORMERS_MUSIC_MODEL_TYPES or any(
            "Musicgen" in a for a in architectures
        )
    return False


def is_supported_mlx_audio_config(config_data: dict[str, Any]) -> bool:
    """Reject known non-audio LLMs/vision models when evaluating local MLX snapshots."""
    model_type = str(config_data.get("model_type") or "").strip().lower()
    return not (model_type and model_type in NON_AUDIO_MODEL_TYPES)
