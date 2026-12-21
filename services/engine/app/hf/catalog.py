"""Hardware-aware curated model catalog and compatibility evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from ..core.hardware import HardwareProfile

CompatibilityTier = Literal["optimal", "compatible", "heavy", "incompatible"]
ModelTaskType = Literal["tts", "stt", "music", "stem", "svc"]
CatalogTaskFilter = Literal["tts", "stt", "music", "stem", "svc", "music_suite"]
ReasonCode = Literal[
    "mlx_apple_silicon",
    "gpu_accelerated",
    "gguf_fast_cpu",
    "compatible_device",
    "heavy_ram",
    "requires_apple_silicon",
    "requires_cuda_gpu",
    "unsupported_os",
    "non_audio_task",
]

AUDIO_PIPELINE_TAGS = {
    "text-to-speech",
    "text-to-audio",
    "text-to-music",
    "music-generation",
    "automatic-speech-recognition",
    "audio-to-audio",
    "source-separation",
    "voice-conversion",
}
CUDA_ONLY_KEYWORDS = ("tensorrt", "trt-llm", "exl2", "awq", "gptq", "vllm", "flash-attn", "cuda-only")
CPU_OFFLOADABLE_DRIVERS = {
    "vieneu-tts",
    "onnx-gguf",
    "faster-whisper",
    "kokoro",
    "zerotts",
    "coqui-tts",
    "audio-separator",
    "luxtts",
}
GPU_ACCEL_DRIVERS = {
    "transformers",
    "faster-whisper",
    "chatterbox",
    "qwen3-tts",
    "kokoro",
    "vieneu-tts",
    "voxcpm",
    "omnivoice",
    "f5-tts",
    "fish-speech",
    "cosyvoice",
    "coqui-tts",
    "ace-step",
    "audio-separator",
    "amphion-vevo",
    "heartmula",
    "luxtts",
}
PARAM_SIZE_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bm])(?:[-_/]|$)", re.IGNORECASE)
GIB = 1024**3
MIB = 1024**2


class ModelCompatibility(BaseModel):
    """Compatibility assessment for a model against the current host hardware."""

    tier: CompatibilityTier
    compatible: bool
    smooth: bool
    reason_code: ReasonCode
    estimated_ram_bytes: int
    device_budget_bytes: int


@dataclass(frozen=True)
class CatalogModelEntry:
    """Static metadata descriptor for a curated popular AI audio/music model."""

    repo_id: str
    name: str
    task_type: ModelTaskType
    recommended_driver: str
    summary_vi: str
    summary_en: str
    languages: list[str]
    capabilities: list[str]
    estimated_disk_bytes: int
    estimated_ram_bytes: int
    featured: bool = False
    requires_tasks: list[str] = field(default_factory=list)
    allow_patterns: list[str] | None = None
    required_accelerators: list[str] = field(default_factory=list)
    hide_if_accelerators: list[str] = field(default_factory=list)
    excluded_os: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    github_url: str | None = None


CURATED_CATALOG: list[CatalogModelEntry] = [
    CatalogModelEntry(
        repo_id="pnnbao-ump/VieNeu-TTS-v3-Turbo",
        name="VieNeu-TTS v3 Turbo",
        task_type="tts",
        recommended_driver="vieneu-tts",
        summary_vi="Tiếng Việt & tiếng Anh tự nhiên, phản hồi nhanh, hỗ trợ nhân bản giọng không cần lời mẫu.",
        summary_en="Fast natural Vietnamese & English speech with zero-transcript voice cloning.",
        languages=["VI", "EN"],
        capabilities=["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes=800 * MIB,
        estimated_ram_bytes=int(1.8 * GIB),
        featured=True,
        tags=["text-to-speech"],
        github_url="https://github.com/pnnbao97/VieNeu-TTS",
    ),
    CatalogModelEntry(
        repo_id="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
        name="VieNeu-TTS 0.3B (Q4 Lite)",
        task_type="tts",
        recommended_driver="vieneu-tts",
        summary_vi="Phiên bản GGUF nén nhẹ, chạy mượt cả trên máy RAM khiêm tốn hoặc chỉ dùng CPU.",
        summary_en="Compact Q4 GGUF build that runs smoothly even on lower-RAM or CPU-only systems.",
        languages=["VI", "EN"],
        capabilities=["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes=350 * MIB,
        estimated_ram_bytes=950 * MIB,
        featured=True,
        tags=["text-to-speech", "gguf"],
        github_url="https://github.com/pnnbao97/VieNeu-TTS",
    ),
    CatalogModelEntry(
        repo_id="pnnbao-ump/VieNeu-TTS",
        name="VieNeu-TTS Studio",
        task_type="tts",
        recommended_driver="vieneu-tts",
        summary_vi="Bản chuẩn tiếng Việt chất lượng cao với đầy đủ giọng đọc vùng miền và nhân bản giọng.",
        summary_en="Full-precision Vietnamese speech model with regional presets and voice cloning.",
        languages=["VI", "EN"],
        capabilities=["preset_voices", "voice_cloning"],
        estimated_disk_bytes=int(1.5 * GIB),
        estimated_ram_bytes=int(3.2 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/pnnbao97/VieNeu-TTS",
    ),
    CatalogModelEntry(
        repo_id="zeroweight-ai/ZeroTTS",
        name="ZeroTTS (48kHz Fast CPU)",
        task_type="tts",
        recommended_driver="zerotts",
        summary_vi="Tiếng Việt & tiếng Anh xen kẽ 48kHz tự nhiên, chạy thuần ONNX siêu nhanh trên CPU không cần GPU.",
        summary_en="Fast 48kHz Vietnamese & code-switched English speech running pure ONNX on CPU with no GPU required.",
        languages=["VI", "EN"],
        capabilities=["preset_voices", "fast"],
        estimated_disk_bytes=900 * MIB,
        estimated_ram_bytes=int(1.6 * GIB),
        featured=True,
        tags=["text-to-speech", "onnx", "vietnamese"],
        github_url="https://github.com/zeroweight-ai/ZeroTTS",
    ),
    CatalogModelEntry(
        repo_id="hynt/F5-TTS-Vietnamese-ViVoice",
        name="F5-TTS Vietnamese (ViVoice 6000h)",
        task_type="tts",
        recommended_driver="f5-tts",
        summary_vi="Bản F5-TTS tiếng Việt (6.000 giờ ViVoice) nhân bản giọng zero-shot tự nhiên. Cần giọng mẫu (.wav), phi thương mại (CC-BY-NC-SA).",
        summary_en="Vietnamese F5-TTS fine-tune (6,000h ViVoice) with natural zero-shot voice cloning. Requires a reference voice clip; non-commercial (CC-BY-NC-SA).",
        languages=["VI"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(2.6 * GIB),
        estimated_ram_bytes=int(2.8 * GIB),
        featured=True,
        tags=["text-to-speech", "vietnamese", "f5-tts"],
        github_url="https://github.com/SWivid/F5-TTS",
    ),
    CatalogModelEntry(
        repo_id="capleaf/viXTTS",
        name="viXTTS (Vietnamese + 17 Languages)",
        task_type="tts",
        recommended_driver="coqui-tts",
        summary_vi="Bản fine-tune XTTS-v2 hỗ trợ tiếng Việt (18 ngôn ngữ) kèm 10 giọng Việt mẫu & nhân bản giọng zero-shot. Trọng số phi thương mại (CPML).",
        summary_en="Vietnamese fine-tune of XTTS-v2 (18 languages) with 10 built-in Vietnamese reference voices and zero-shot cloning. Non-commercial weights (CPML).",
        languages=["VI", "EN", "18 languages", "ES", "FR", "DE", "ZH", "JA", "KO"],
        capabilities=["preset_voices", "voice_cloning"],
        estimated_disk_bytes=int(1.8 * GIB),
        estimated_ram_bytes=int(3.2 * GIB),
        featured=True,
        tags=["text-to-speech", "xtts", "vietnamese"],
        github_url="https://github.com/thinhlpg/vixtts-demo",
    ),
    CatalogModelEntry(
        repo_id="coqui/XTTS-v2",
        name="Coqui XTTS-v2",
        task_type="tts",
        recommended_driver="coqui-tts",
        summary_vi="TTS đa ngôn ngữ kinh điển (17 ngôn ngữ) với 58 giọng đọc sẵn & nhân bản giọng 6 giây không cần lời mẫu. Trọng số phi thương mại (CPML).",
        summary_en="Battle-tested 17-language TTS with 58 built-in speakers and 6s zero-transcript voice cloning. Non-commercial weights (CPML).",
        languages=["EN", "ES", "17 languages", "FR", "DE", "ZH", "JA", "KO"],
        capabilities=["preset_voices", "voice_cloning"],
        estimated_disk_bytes=int(1.95 * GIB),
        estimated_ram_bytes=int(3.2 * GIB),
        featured=True,
        tags=["text-to-speech", "xtts", "multilingual"],
        github_url="https://github.com/idiap/coqui-ai-TTS",
    ),
    CatalogModelEntry(
        repo_id="mlx-community/OmniVoice-8bit",
        name="OmniVoice 0.6B (MLX)",
        task_type="tts",
        recommended_driver="mlx-audio",
        summary_vi="Hỗ trợ hơn 600 ngôn ngữ, nhân bản giọng 3–10 giây và tạo giọng từ mô tả trên Apple Silicon.",
        summary_en="600+ language zero-shot TTS with 3–10s voice cloning and voice design on Apple Silicon.",
        languages=["VI", "EN", "600+ languages"],
        capabilities=["voice_cloning", "voice_design", "fast"],
        estimated_disk_bytes=800 * MIB,
        estimated_ram_bytes=int(1.6 * GIB),
        featured=True,
        required_accelerators=["mlx"],
        tags=["text-to-speech", "mlx"],
        github_url="https://github.com/k2-fsa/OmniVoice",
    ),
    CatalogModelEntry(
        repo_id="k2-fsa/OmniVoice",
        name="OmniVoice 0.6B",
        task_type="tts",
        recommended_driver="omnivoice",
        summary_vi="Mô hình đa ngôn ngữ (600+ ngôn ngữ) với nhân bản giọng linh hoạt và tạo giọng theo mô tả.",
        summary_en="Massively multilingual (600+ languages) zero-shot voice cloning and attribute voice design.",
        languages=["VI", "EN", "600+ languages"],
        capabilities=["voice_cloning", "voice_design"],
        estimated_disk_bytes=int(1.3 * GIB),
        estimated_ram_bytes=int(2.6 * GIB),
        featured=True,
        hide_if_accelerators=["mlx"],
        tags=["text-to-speech"],
        github_url="https://github.com/k2-fsa/OmniVoice",
    ),
    CatalogModelEntry(
        repo_id="mlx-community/VoxCPM2-4bit",
        name="VoxCPM2 2B (MLX 4-bit)",
        task_type="tts",
        recommended_driver="mlx-audio",
        summary_vi="Chất lượng 48kHz phòng thu (30 ngôn ngữ), tạo giọng từ mô tả và nhân bản giọng siêu thực.",
        summary_en="48kHz studio-grade multilingual TTS with creative voice design and ultra-realistic cloning.",
        languages=["VI", "EN", "ZH", "30 languages"],
        capabilities=["voice_cloning", "voice_design", "fast"],
        estimated_disk_bytes=int(1.8 * GIB),
        estimated_ram_bytes=int(3.6 * GIB),
        featured=True,
        required_accelerators=["mlx"],
        tags=["text-to-speech", "mlx"],
        github_url="https://github.com/OpenBMB/VoxCPM",
    ),
    CatalogModelEntry(
        repo_id="openbmb/VoxCPM2",
        name="VoxCPM2 2B",
        task_type="tts",
        recommended_driver="voxcpm",
        summary_vi="Mô hình 2B xuất âm thanh 48kHz hỗ trợ 30 ngôn ngữ, nhân bản giọng và thiết kế giọng nói.",
        summary_en="2B tokenizer-free 48kHz speech synthesis across 30 languages with voice design & cloning.",
        languages=["VI", "EN", "ZH", "30 languages"],
        capabilities=["voice_cloning", "voice_design"],
        estimated_disk_bytes=int(4.2 * GIB),
        estimated_ram_bytes=int(6.2 * GIB),
        featured=True,
        hide_if_accelerators=["mlx"],
        tags=["text-to-speech"],
        github_url="https://github.com/OpenBMB/VoxCPM",
    ),
    CatalogModelEntry(
        repo_id="onnx-community/Kokoro-82M-v1.0-ONNX",
        name="Kokoro 82M (ONNX Native)",
        task_type="tts",
        recommended_driver="kokoro",
        summary_vi="Đa ngôn ngữ siêu nhẹ (~120 MB) chạy thuần Rust ONNX tốc độ cao, nhiều giọng đọc sẵn.",
        summary_en="Ultra-lightweight (~120 MB) multilingual TTS running natively via Rust ONNX with built-in voices.",
        languages=["EN", "JA", "ZH", "ES", "FR"],
        capabilities=["preset_voices", "fast"],
        allow_patterns=["config.json", "onnx/model_quantized.onnx", "voices/*.bin"],
        estimated_disk_bytes=120 * MIB,
        estimated_ram_bytes=420 * MIB,
        featured=True,
        tags=["text-to-speech", "onnx"],
        github_url="https://github.com/hexgrad/kokoro",
    ),
    CatalogModelEntry(
        repo_id="mlx-community/Kokoro-82M-bf16",
        name="Kokoro 82M (MLX)",
        task_type="tts",
        recommended_driver="mlx-audio",
        summary_vi="Đa ngôn ngữ siêu nhanh tối ưu riêng cho chip Apple Silicon, nhiều giọng đọc sẵn.",
        summary_en="Ultra-fast multilingual TTS tuned for Apple Silicon with built-in speaker presets.",
        languages=["EN", "JA", "ZH", "ES", "FR"],
        capabilities=["preset_voices", "fast"],
        estimated_disk_bytes=320 * MIB,
        estimated_ram_bytes=1 * GIB,
        featured=True,
        required_accelerators=["mlx"],
        tags=["text-to-speech", "mlx"],
        github_url="https://github.com/hexgrad/kokoro",
    ),
    CatalogModelEntry(
        repo_id="hexgrad/Kokoro-82M",
        name="Kokoro 82M",
        task_type="tts",
        recommended_driver="kokoro",
        summary_vi="Mô hình đa ngôn ngữ gọn nhẹ, tốc độ tạo giọng nhanh và ít tốn tài nguyên.",
        summary_en="Lightweight multilingual speech synthesis with fast generation and low footprint.",
        languages=["EN", "JA", "ZH", "ES", "FR"],
        capabilities=["preset_voices", "fast"],
        estimated_disk_bytes=330 * MIB,
        estimated_ram_bytes=int(1.1 * GIB),
        featured=True,
        hide_if_accelerators=["mlx"],
        tags=["text-to-speech"],
        github_url="https://github.com/hexgrad/kokoro",
    ),
    CatalogModelEntry(
        repo_id="ResembleAI/chatterbox",
        name="Chatterbox TTS",
        task_type="tts",
        recommended_driver="chatterbox",
        summary_vi="Giọng đa ngôn ngữ (23 ngôn ngữ) & tiếng Anh biểu cảm giàu cảm xúc, thích hợp kể chuyện và nhân bản giọng.",
        summary_en="Expressive English & Multilingual (23 languages) speech with emotion control and zero-shot cloning.",
        languages=["EN", "ZH", "JA", "KO", "FR", "DE", "ES"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(2.1 * GIB),
        estimated_ram_bytes=int(4.8 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/resemble-ai/chatterbox",
    ),
    CatalogModelEntry(
        repo_id="ResembleAI/chatterbox-turbo",
        name="Chatterbox Turbo",
        task_type="tts",
        recommended_driver="chatterbox",
        summary_vi="Bản Turbo 350M siêu nhanh cho tiếng Anh, hỗ trợ sẵn thẻ biểu cảm ([laugh], [chuckle], [sigh], [cough]).",
        summary_en="Fast 350M English TTS with native paralinguistic tags ([laugh], [chuckle], [sigh], [cough]).",
        languages=["EN"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(1.1 * GIB),
        estimated_ram_bytes=int(2.6 * GIB),
        featured=True,
        tags=["text-to-speech"],
        github_url="https://github.com/resemble-ai/chatterbox",
    ),
    CatalogModelEntry(
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        name="Qwen3-TTS 1.7B CustomVoice",
        task_type="tts",
        recommended_driver="qwen3-tts",
        summary_vi="Đọc đa ngôn ngữ chất lượng phòng thu với 9 giọng có sẵn và điều khiển cảm xúc bằng câu lệnh.",
        summary_en="Studio-grade multilingual speech with 9 built-in speakers and style instruction control.",
        languages=["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities=["preset_voices"],
        estimated_disk_bytes=int(3.5 * GIB),
        estimated_ram_bytes=int(6.5 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/QwenLM/Qwen3-TTS",
    ),
    CatalogModelEntry(
        repo_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        name="Qwen3-TTS 0.6B CustomVoice",
        task_type="tts",
        recommended_driver="qwen3-tts",
        summary_vi="Bản nhẹ 0.6B đa ngôn ngữ với 9 giọng có sẵn, tối ưu cho máy 8-16GB RAM.",
        summary_en="Lightweight 0.6B multilingual model with 9 built-in speakers for 8-16GB RAM systems.",
        languages=["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities=["preset_voices"],
        estimated_disk_bytes=int(1.8 * GIB),
        estimated_ram_bytes=int(3.2 * GIB),
        featured=True,
        tags=["text-to-speech"],
        github_url="https://github.com/QwenLM/Qwen3-TTS",
    ),
    CatalogModelEntry(
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        name="Qwen3-TTS 1.7B Base",
        task_type="tts",
        recommended_driver="qwen3-tts",
        summary_vi="Bản nền 1.7B chuyên nhân bản giọng đa ngôn ngữ siêu tốc chỉ từ mẫu 3 giây.",
        summary_en="1.7B base checkpoint specialized for rapid 3-second multilingual voice cloning.",
        languages=["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(3.5 * GIB),
        estimated_ram_bytes=int(6.5 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/QwenLM/Qwen3-TTS",
    ),
    CatalogModelEntry(
        repo_id="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        name="Qwen3-TTS 0.6B Base",
        task_type="tts",
        recommended_driver="qwen3-tts",
        summary_vi="Bản nền nhẹ 0.6B nhân bản giọng đa ngôn ngữ từ mẫu 3 giây, tiết kiệm bộ nhớ.",
        summary_en="Lightweight 0.6B base model for fast 3-second multilingual voice cloning.",
        languages=["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(1.8 * GIB),
        estimated_ram_bytes=int(3.2 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/QwenLM/Qwen3-TTS",
    ),
    CatalogModelEntry(
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        name="Qwen3-TTS 1.7B VoiceDesign",
        task_type="tts",
        recommended_driver="qwen3-tts",
        summary_vi="Tạo giọng đọc mới hoàn toàn từ mô tả văn bản về tuổi tác, âm sắc và phong cách.",
        summary_en="Design custom voices from natural-language prompts describing tone and persona.",
        languages=["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities=["voice_design"],
        estimated_disk_bytes=int(3.5 * GIB),
        estimated_ram_bytes=int(6.5 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/QwenLM/Qwen3-TTS",
    ),
    CatalogModelEntry(
        repo_id="YatharthS/LuxTTS",
        name="LuxTTS",
        task_type="tts",
        recommended_driver="luxtts",
        summary_vi="Nhân bản giọng tiếng Anh 48kHz siêu nhanh, tiết kiệm CPU (ZipVoice distilled).",
        summary_en="Ultra-fast 48kHz CPU-friendly English zero-shot voice cloning (ZipVoice distilled).",
        languages=["EN"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(0.7 * GIB),
        estimated_ram_bytes=int(1.8 * GIB),
        featured=True,
        tags=["text-to-speech"],
        github_url="https://github.com/ysharma3501/LuxTTS",
    ),
    CatalogModelEntry(
        repo_id="SWivid/F5-TTS",
        name="F5-TTS",
        task_type="tts",
        recommended_driver="f5-tts",
        summary_vi="Nhân bản giọng tiếng Anh, Trung & hỗ trợ cộng đồng tiếng Việt theo ngữ điệu mẫu tham chiếu.",
        summary_en="Natural zero-shot voice cloning matching reference prosody across English & Chinese.",
        languages=["EN", "ZH", "VI (Community)"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(1.4 * GIB),
        estimated_ram_bytes=int(2.8 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/SWivid/F5-TTS",
    ),
    CatalogModelEntry(
        repo_id="fishaudio/openaudio-s1-mini",
        name="OpenAudio S1 Mini (Fish Speech)",
        task_type="tts",
        recommended_driver="fish-speech",
        summary_vi="Nhân bản giọng đa ngôn ngữ truyền cảm với thẻ cảm xúc tự nhiên.",
        summary_en="Expressive multilingual voice cloning with rich inline emotion markers.",
        languages=["EN", "ZH", "JA", "KO", "FR", "DE"],
        capabilities=["voice_cloning"],
        estimated_disk_bytes=int(1.8 * GIB),
        estimated_ram_bytes=int(3.4 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/fishaudio/fish-speech",
    ),
    CatalogModelEntry(
        repo_id="FunAudioLLM/CosyVoice2-0.5B",
        name="CosyVoice 2 (0.5B)",
        task_type="tts",
        recommended_driver="cosyvoice",
        summary_vi="Độ trễ thấp, hỗ trợ nhân bản giọng xuyên ngôn ngữ và điều khiển giọng bằng mô tả.",
        summary_en="Low-latency cross-lingual voice cloning and natural-language instruct control.",
        languages=["ZH", "EN", "JA", "KO"],
        capabilities=["voice_cloning", "voice_design"],
        estimated_disk_bytes=int(1.6 * GIB),
        estimated_ram_bytes=int(3.0 * GIB),
        tags=["text-to-speech"],
        github_url="https://github.com/FunAudioLLM/CosyVoice",
    ),
    CatalogModelEntry(
        repo_id="ggerganov/whisper.cpp",
        name="Whisper Large v3 Turbo (GGML Native)",
        task_type="stt",
        recommended_driver="faster-whisper",
        summary_vi="Nhận diện giọng nói GGML siêu nhẹ nạp tức thì bằng Rust, rất phù hợp đọc chính tả toàn cục.",
        summary_en="Ultra-lightweight GGML Whisper model with instant mmap loading, ideal for Global Dictation.",
        languages=["VI", "EN", "Multilingual"],
        capabilities=["fast"],
        allow_patterns=["ggml-large-v3-turbo-q5_0.bin"],
        estimated_disk_bytes=574 * MIB,
        estimated_ram_bytes=int(1.2 * GIB),
        featured=True,
        tags=["automatic-speech-recognition", "ggml"],
        github_url="https://github.com/ggml-org/whisper.cpp",
    ),
    CatalogModelEntry(
        repo_id="mlx-community/whisper-large-v3-turbo",
        name="Whisper Large v3 Turbo (MLX)",
        task_type="stt",
        recommended_driver="mlx-audio",
        summary_vi="Nhận diện giọng nói đa ngôn ngữ (có tiếng Việt) tối ưu tốc độ cao trên Apple Silicon.",
        summary_en="High-accuracy multilingual speech recognition accelerated natively on Apple Silicon.",
        languages=["VI", "EN", "Multilingual"],
        capabilities=["fast"],
        estimated_disk_bytes=int(1.6 * GIB),
        estimated_ram_bytes=3 * GIB,
        featured=True,
        required_accelerators=["mlx"],
        tags=["automatic-speech-recognition", "mlx"],
        github_url="https://github.com/Blaizzy/mlx-audio",
    ),
    CatalogModelEntry(
        repo_id="Systran/faster-whisper-large-v3",
        name="Faster-Whisper Large v3",
        task_type="stt",
        recommended_driver="faster-whisper",
        summary_vi="Nhận diện giọng nói độ chính xác cao cho phụ đề, đọc chính tả và bóc băng dài.",
        summary_en="High-precision speech recognition built for transcription, subtitles, and dictation.",
        languages=["VI", "EN", "Multilingual"],
        capabilities=[],
        estimated_disk_bytes=3 * GIB,
        estimated_ram_bytes=int(4.8 * GIB),
        featured=True,
        tags=["automatic-speech-recognition"],
        github_url="https://github.com/SYSTRAN/faster-whisper",
    ),
    CatalogModelEntry(
        repo_id="Systran/faster-whisper-small",
        name="Faster-Whisper Small",
        task_type="stt",
        recommended_driver="faster-whisper",
        summary_vi="Nhận diện giọng nói gọn nhẹ, khởi động tức thì cho đọc chính tả thời gian thực.",
        summary_en="Lightweight speech recognition with fast startup for live voice dictation.",
        languages=["VI", "EN", "Multilingual"],
        capabilities=["fast"],
        estimated_disk_bytes=500 * MIB,
        estimated_ram_bytes=int(1.2 * GIB),
        tags=["automatic-speech-recognition"],
        github_url="https://github.com/SYSTRAN/faster-whisper",
    ),
    CatalogModelEntry(
        repo_id="openai/whisper-large-v3-turbo",
        name="Whisper Large v3 Turbo",
        task_type="stt",
        recommended_driver="transformers",
        summary_vi="Nhận diện giọng nói thế hệ mới cân bằng giữa tốc độ nhanh và độ chuẩn xác cao.",
        summary_en="Balanced speech recognition delivering fast inference with large-model accuracy.",
        languages=["VI", "EN", "Multilingual"],
        capabilities=["fast"],
        estimated_disk_bytes=int(1.6 * GIB),
        estimated_ram_bytes=int(3.8 * GIB),
        hide_if_accelerators=["mlx"],
        tags=["automatic-speech-recognition"],
        github_url="https://github.com/openai/whisper",
    ),
    CatalogModelEntry(
        repo_id="ACE-Music/Ace-Step1.5",
        name="ACE-Step 1.5 (Music Studio)",
        task_type="music",
        recommended_driver="ace-step",
        summary_vi="Sáng tác bài hát hoàn chỉnh bằng AI (50+ ngôn ngữ gồm tiếng Việt), viết lời tự động, nhạc nền không lời, Cover/Remix và sửa từng đoạn (MIT).",
        summary_en="Full AI song generation across 50+ languages (incl. Vietnamese) with auto-lyrics, instrumental BGM, Cover/Remix, and section Repaint (MIT).",
        languages=["VI", "EN", "ZH", "JA", "KO", "50+ languages"],
        capabilities=["vocals", "instrumental", "music_cover", "music_repaint", "fast"],
        estimated_disk_bytes=int(4.8 * GIB),
        estimated_ram_bytes=int(6.0 * GIB),
        featured=True,
        tags=["text-to-audio", "music", "ace-step"],
        aliases=["ACE-Step/Ace-Step1.5"],
        github_url="https://github.com/ACE-Music/ACE-Step-1.5",
    ),
    CatalogModelEntry(
        repo_id="HeartMuLa/HeartMuLa-oss-3B",
        name="HeartMuLa 3B (48kHz Multilingual Songs)",
        task_type="music",
        recommended_driver="heartmula",
        summary_vi="Sinh bài hát 48kHz chất lượng phòng thu đa ngôn ngữ từ style tags và lời [Verse]/[Chorus] (Apache-2.0). Yêu cầu RAM/VRAM cao hơn ACE-Step.",
        summary_en="48kHz studio-grade multilingual song generation from style tags and [Verse]/[Chorus] lyrics (Apache-2.0). Higher RAM/VRAM requirement than ACE-Step.",
        languages=["EN", "ZH", "JA", "KO", "VI", "Multilingual"],
        capabilities=["vocals", "instrumental"],
        estimated_disk_bytes=int(6.8 * GIB),
        estimated_ram_bytes=int(14.0 * GIB),
        featured=True,
        tags=["text-to-audio", "music", "heartmula"],
        github_url="https://github.com/HeartMuLa/heartlib",
    ),
    CatalogModelEntry(
        repo_id="facebook/musicgen-small",
        name="MusicGen Small (Fast BGM via Transformers)",
        task_type="music",
        recommended_driver="transformers",
        summary_vi="Tạo nhạc nền BGM không lời gọn nhẹ qua Transformers (không cần gói audiocraft). Trọng số phi thương mại (CC-BY-NC 4.0).",
        summary_en="Lightweight instrumental BGM generator running natively via Transformers (no legacy audiocraft package required). Non-commercial weights (CC-BY-NC 4.0).",
        languages=["Instrumental"],
        capabilities=["instrumental", "fast"],
        estimated_disk_bytes=int(1.2 * GIB),
        estimated_ram_bytes=int(2.4 * GIB),
        featured=False,
        tags=["text-to-audio", "music", "musicgen"],
        github_url="https://github.com/facebookresearch/audiocraft",
    ),
    CatalogModelEntry(
        repo_id="lainlives/audio-separator-models",
        name="Audio Separator (BS-RoFormer & HTDemucs)",
        task_type="stem",
        recommended_driver="audio-separator",
        summary_vi="Tách Vocal, Instrumental siêu sạch (BS-RoFormer SOTA) và tách 4-stem (HTDemucs: Vocals, Drums, Bass, Other) qua 1 driver PyPI gọn nhẹ (MIT).",
        summary_en="SOTA BS-RoFormer 2-stem vocal/instrumental isolation plus 4-stem HTDemucs (Vocals, Drums, Bass, Other) in one PyPI driver (MIT).",
        languages=["Multilingual"],
        capabilities=["stem_2", "stem_4", "fast"],
        estimated_disk_bytes=640 * MIB,
        estimated_ram_bytes=int(2.0 * GIB),
        featured=True,
        allow_patterns=[
            "*model_bs_roformer_ep_317_sdr_12.9755*",
            "*htdemucs_ft*",
            "README.md",
        ],
        tags=["audio-to-audio", "source-separation", "audio-separator"],
        github_url="https://github.com/nomadkaraoke/python-audio-separator",
    ),
    CatalogModelEntry(
        repo_id="amphion/Vevo1.5",
        name="Amphion Vevo 1.5 (Singing Voice Swap)",
        task_type="svc",
        recommended_driver="amphion-vevo",
        summary_vi="Đổi giọng hát zero-shot từ thư viện Voices bằng Flow Matching (VevoSing), hỗ trợ chỉnh Pitch Shift ±12 bán cung. Trọng số phi thương mại (CC-BY-NC-ND-4.0).",
        summary_en="Zero-shot Singing Voice Conversion via Flow Matching (VevoSing) using saved Voices with ±12 semitone pitch shift. Non-commercial weights (CC-BY-NC-ND-4.0).",
        languages=["Multilingual"],
        capabilities=["voice_cloning", "pitch_shift"],
        requires_tasks=["stem"],
        estimated_disk_bytes=int(2.2 * GIB),
        estimated_ram_bytes=int(4.2 * GIB),
        featured=True,
        allow_patterns=[
            "tokenizer/contentstyle_fvq16384_12.5hz/*",
            "acoustic_modeling/fm_emilia101k_singnet7k/*",
            "acoustic_modeling/Vocoder/*",
            "README.md",
        ],
        tags=["audio-to-audio", "voice-conversion", "amphion"],
        github_url="https://github.com/open-mmlab/Amphion",
    ),
]


def summarize_hardware(hardware: HardwareProfile) -> dict[str, object]:
    """Build a concise user-facing hardware summary for the Models header."""
    accels = {a.lower() for a in hardware.accelerators}
    os_map = {"darwin": "macOS", "windows": "Windows", "linux": "Linux"}
    os_label = os_map.get(hardware.os.lower(), hardware.os)

    if "mlx" in accels:
        device_label = "Apple Silicon"
        recommended_backends = ["MLX", "GGUF", "ONNX"]
    elif "cuda" in accels:
        device_label = "NVIDIA CUDA"
        recommended_backends = ["CUDA", "GGUF", "PyTorch"]
    elif "rocm" in accels:
        device_label = "AMD ROCm"
        recommended_backends = ["ROCm", "GGUF", "PyTorch"]
    elif hardware.os.lower() == "darwin" and hardware.arch.lower() in {"x86_64", "amd64"}:
        device_label = "Intel Mac (CPU)"
        recommended_backends = ["GGUF", "ONNX", "CPU"]
    else:
        device_label = "CPU"
        recommended_backends = ["GGUF", "ONNX"]

    return {
        "os": hardware.os,
        "arch": hardware.arch,
        "os_label": os_label,
        "device_label": device_label,
        "accelerators": list(hardware.accelerators),
        "recommended_backends": recommended_backends,
        "total_ram_bytes": hardware.total_ram_bytes,
        "available_ram_bytes": hardware.available_ram_bytes,
        "vram_bytes": hardware.vram_bytes,
    }


def estimate_ram_from_metadata(
    repo_id: str,
    tags: list[str],
    estimated_disk_bytes: int | None = None,
) -> int:
    """Estimate runtime RAM/VRAM footprint from disk bytes or repo name/tags."""
    if estimated_disk_bytes and estimated_disk_bytes > 0:
        return int(estimated_disk_bytes * 1.35) + 512 * MIB

    lowered = f"{repo_id.lower()} {' '.join(t.lower() for t in tags)}"
    params_count: float | None = None

    match = PARAM_SIZE_RE.search(repo_id.lower())
    if match:
        qty = float(match.group(1))
        unit = match.group(2).lower()
        params_count = qty * (1e9 if unit == "b" else 1e6)
    elif "large-v3-turbo" in lowered or "large_v3_turbo" in lowered:
        params_count = 0.8e9
    elif "large" in lowered:
        params_count = 1.5e9
    elif "medium" in lowered:
        params_count = 0.77e9
    elif "small" in lowered:
        params_count = 0.24e9
    elif "base" in lowered:
        params_count = 0.08e9
    elif "tiny" in lowered:
        params_count = 0.04e9

    if params_count is None:
        return 2 * GIB

    if any(k in lowered for k in ("q4", "4bit", "4-bit", "int4")):
        bytes_per_param = 0.7
    elif any(k in lowered for k in ("q8", "8bit", "8-bit", "int8")):
        bytes_per_param = 1.2
    elif any(k in lowered for k in ("fp16", "bf16")):
        bytes_per_param = 2.2
    else:
        bytes_per_param = 2.0

    return int(params_count * bytes_per_param) + 512 * MIB


def _is_mlx_repo(lowered_repo: str, lowered_tags: set[str]) -> bool:
    return (
        "mlx" in lowered_tags
        or lowered_repo.startswith("mlx-community/")
        or "-mlx" in lowered_repo
        or "_mlx" in lowered_repo
        or "/mlx-" in lowered_repo
    )


def _device_budget_bytes(driver: str, hardware: HardwareProfile) -> int:
    accels = {a.lower() for a in hardware.accelerators}
    if "mlx" in accels:
        return int(hardware.total_ram_bytes * 0.68)
    if ("cuda" in accels or "rocm" in accels) and hardware.vram_bytes:
        if driver in CPU_OFFLOADABLE_DRIVERS:
            return max(int(hardware.vram_bytes * 0.85), int(hardware.total_ram_bytes * 0.60))
        return int(hardware.vram_bytes * 0.90)
    return int(hardware.total_ram_bytes * 0.60)


def _incompatible(
    reason_code: ReasonCode,
    estimated_ram_bytes: int,
    budget_bytes: int,
) -> ModelCompatibility:
    return ModelCompatibility(
        tier="incompatible",
        compatible=False,
        smooth=False,
        reason_code=reason_code,
        estimated_ram_bytes=estimated_ram_bytes,
        device_budget_bytes=budget_bytes,
    )


def evaluate_compatibility(
    *,
    repo_id: str,
    task_type: ModelTaskType | Literal["unknown"],
    pipeline_tag: str | None,
    tags: list[str],
    driver: str,
    estimated_ram_bytes: int,
    hardware: HardwareProfile,
    required_accelerators: list[str] | None = None,
    excluded_os: list[str] | None = None,
) -> ModelCompatibility:
    """Evaluate hardware/OS/task compatibility and smoothness tier for a model."""
    lowered_repo = repo_id.lower()
    lowered_tags = {t.lower() for t in tags}
    accels = {a.lower() for a in hardware.accelerators}
    budget = _device_budget_bytes(driver, hardware)

    if excluded_os and hardware.os.lower() in {item.lower() for item in excluded_os}:
        return _incompatible("unsupported_os", estimated_ram_bytes, budget)

    if pipeline_tag and pipeline_tag not in AUDIO_PIPELINE_TAGS:
        return _incompatible("non_audio_task", estimated_ram_bytes, budget)
    if task_type == "unknown" and pipeline_tag is None:
        return _incompatible("non_audio_task", estimated_ram_bytes, budget)

    requires_mlx = (required_accelerators and "mlx" in required_accelerators) or _is_mlx_repo(
        lowered_repo, lowered_tags
    )
    if requires_mlx and "mlx" not in accels:
        return _incompatible("requires_apple_silicon", estimated_ram_bytes, budget)

    requires_cuda = (required_accelerators and "cuda" in required_accelerators) or any(
        kw in lowered_repo or kw in lowered_tags for kw in CUDA_ONLY_KEYWORDS
    )
    if requires_cuda and "cuda" not in accels:
        return _incompatible("requires_cuda_gpu", estimated_ram_bytes, budget)

    if estimated_ram_bytes > budget:
        return ModelCompatibility(
            tier="heavy",
            compatible=True,
            smooth=False,
            reason_code="heavy_ram",
            estimated_ram_bytes=estimated_ram_bytes,
            device_budget_bytes=budget,
        )

    if "mlx" in accels and (driver == "mlx-audio" or _is_mlx_repo(lowered_repo, lowered_tags)):
        tier: CompatibilityTier = "optimal"
        reason: ReasonCode = "mlx_apple_silicon"
    elif ("cuda" in accels or "rocm" in accels) and driver in GPU_ACCEL_DRIVERS:
        tier = "optimal"
        reason = "gpu_accelerated"
    elif (
        "gguf" in lowered_repo
        or "onnx" in lowered_repo
        or driver in {"onnx-gguf", "vieneu-tts", "faster-whisper", "zerotts"}
    ) and estimated_ram_bytes <= int(2.5 * GIB):
        tier = "optimal"
        reason = "gguf_fast_cpu"
    else:
        tier = "compatible"
        reason = "compatible_device"

    return ModelCompatibility(
        tier=tier,
        compatible=True,
        smooth=True,
        reason_code=reason,
        estimated_ram_bytes=estimated_ram_bytes,
        device_budget_bytes=budget,
    )


def _pipeline_tag_for_task(task: ModelTaskType) -> str:
    if task == "tts":
        return "text-to-speech"
    if task == "stt":
        return "automatic-speech-recognition"
    if task == "music":
        return "text-to-audio"
    return "audio-to-audio"


def detect_native_runtime_hint(
    repo_id: str,
    driver_id: str,
    tags: list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Return Native Rust runtime kind ('onnx', 'gguf', or 'whisper') when eligible."""
    repo = (repo_id or "").lower()
    driver = (driver_id or "").lower()
    tag_set = {t.lower() for t in (tags or ())}
    if driver == "kokoro" and ("onnx" in repo or "onnx" in tag_set):
        return "onnx"
    if driver == "zerotts":
        return "onnx"
    if driver == "vieneu-tts" and "gguf" in repo:
        return "gguf"
    if driver == "faster-whisper" and (
        "whisper.cpp" in repo or "ggml" in repo or "ggml" in tag_set
    ):
        return "whisper"
    return None


def get_compatible_catalog(
    hardware: HardwareProfile,
    task: CatalogTaskFilter | None = None,
    smooth_only: bool = False,
) -> list[dict[str, Any]]:
    """Return curated popular models filtered and ranked for the host hardware."""
    accels = {a.lower() for a in hardware.accelerators}
    tier_order = {"optimal": 0, "compatible": 1, "heavy": 2, "incompatible": 3}
    items: list[dict[str, Any]] = []

    for entry in CURATED_CATALOG:
        if task == "music_suite":
            if entry.task_type not in {"music", "stem", "svc"}:
                continue
        elif task and entry.task_type != task:
            continue
        if entry.hide_if_accelerators and accels.intersection(
            {a.lower() for a in entry.hide_if_accelerators}
        ):
            continue

        pipeline_tag = _pipeline_tag_for_task(entry.task_type)
        compat = evaluate_compatibility(
            repo_id=entry.repo_id,
            task_type=entry.task_type,
            pipeline_tag=pipeline_tag,
            tags=entry.tags,
            driver=entry.recommended_driver,
            estimated_ram_bytes=entry.estimated_ram_bytes,
            hardware=hardware,
            required_accelerators=entry.required_accelerators,
            excluded_os=entry.excluded_os,
        )
        if not compat.compatible:
            continue
        if smooth_only and not compat.smooth:
            continue

        native_runtime = detect_native_runtime_hint(
            entry.repo_id, entry.recommended_driver, entry.tags
        )
        items.append(
            {
                "repo_id": entry.repo_id,
                "aliases": list(entry.aliases),
                "name": entry.name,
                "task_type": entry.task_type,
                "summary_vi": entry.summary_vi,
                "summary_en": entry.summary_en,
                "languages": entry.languages,
                "capabilities": entry.capabilities,
                "requires_tasks": entry.requires_tasks,
                "recommended_driver": entry.recommended_driver,
                "estimated_disk_bytes": entry.estimated_disk_bytes,
                "estimated_ram_bytes": entry.estimated_ram_bytes,
                "featured": entry.featured,
                "native_supported": native_runtime is not None,
                "native_runtime": native_runtime,
                "github_url": entry.github_url,
                "compatibility": compat.model_dump(),
            }
        )

    items.sort(
        key=lambda item: (
            0 if item["native_supported"] else 1,
            0 if item["featured"] else 1,
            tier_order.get(str(item["compatibility"]["tier"]), 9),
            int(item["estimated_ram_bytes"]),
        )
    )
    return items


@dataclass(frozen=True)
class FeatureRequirement:
    """Single role + capability predicate satisfied by any matching installed model."""

    task: ModelTaskType
    required_capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureBundleSpec:
    """Declarative capability bundle for multi-model features (Music Pro, Voice Swap, etc.)."""

    id: str
    name_en: str
    name_vi: str
    requirements: tuple[FeatureRequirement, ...]


FEATURE_BUNDLES: dict[str, FeatureBundleSpec] = {
    "music_core": FeatureBundleSpec(
        id="music_core",
        name_en="Music Studio Core",
        name_vi="Tạo nhạc cơ bản (Create)",
        requirements=(FeatureRequirement("music"),),
    ),
    "music_cover": FeatureBundleSpec(
        id="music_cover",
        name_en="Music Cover & Remix",
        name_vi="Cover & Remix bài hát",
        requirements=(FeatureRequirement("music", ("music_cover",)),),
    ),
    "music_repaint": FeatureBundleSpec(
        id="music_repaint",
        name_en="Music Section Repaint",
        name_vi="Sửa từng đoạn (Repaint)",
        requirements=(FeatureRequirement("music", ("music_repaint",)),),
    ),
    "music_stems": FeatureBundleSpec(
        id="music_stems",
        name_en="Stem Separation",
        name_vi="Tách Stems (Vocal / Beat)",
        requirements=(FeatureRequirement("stem"),),
    ),
    "music_voice_swap": FeatureBundleSpec(
        id="music_voice_swap",
        name_en="Singing Voice Swap",
        name_vi="Đổi giọng hát (Voice Swap)",
        requirements=(FeatureRequirement("stem"), FeatureRequirement("svc")),
    ),
    "music_pro_all": FeatureBundleSpec(
        id="music_pro_all",
        name_en="Full Music Pro Pack",
        name_vi="Trọn bộ Music Pro (3 gói)",
        requirements=(
            FeatureRequirement("music", ("vocals", "music_cover", "music_repaint")),
            FeatureRequirement("stem"),
            FeatureRequirement("svc"),
        ),
    ),
}

_CATALOG_BY_REPO: dict[str, CatalogModelEntry] = {}
for _entry in CURATED_CATALOG:
    _CATALOG_BY_REPO[_entry.repo_id.lower()] = _entry
    for _alias in _entry.aliases:
        _CATALOG_BY_REPO[_alias.lower()] = _entry

_BOOLEAN_CAPABILITY_KEYS = (
    "voice_cloning",
    "voice_design",
    "streaming",
    "vocals",
    "instrumental",
    "music_cover",
    "music_repaint",
    "stem_2",
    "stem_4",
    "pitch_shift",
)


def find_catalog_entry(repo_id: str) -> CatalogModelEntry | None:
    """Return curated catalog entry by case-insensitive repo ID or alias if present."""
    return _CATALOG_BY_REPO.get(repo_id.strip().lower())


def get_model_estimated_ram_bytes(repo_id: str, size_bytes: int | None = None) -> int:
    """Return estimated runtime RAM/VRAM footprint for an installed or curated repo."""
    entry = find_catalog_entry(repo_id)
    if entry is not None:
        return entry.estimated_ram_bytes
    for variant in repo_id_variants(repo_id):
        entry = find_catalog_entry(variant)
        if entry is not None:
            return entry.estimated_ram_bytes
    return estimate_ram_from_metadata(repo_id, [], size_bytes)


def repo_id_variants(repo_id: str) -> set[str]:
    """Return all lowercase repo IDs (canonical + aliases) associated with `repo_id`."""
    cleaned = repo_id.strip().lower()
    variants = {cleaned} if cleaned else set()
    entry = find_catalog_entry(repo_id)
    if entry is not None:
        variants.add(entry.repo_id.lower())
        variants.update(alias.lower() for alias in entry.aliases)
    return variants


def get_model_capabilities(
    *,
    repo_id: str,
    driver_id: str,
    metadata_json: str = "{}",
    driver_registry: dict[str, Any] | None = None,
) -> set[str]:
    """Collect union of capability flags from catalog, driver manifest, and DB metadata."""
    import json

    caps: set[str] = set()
    entry = find_catalog_entry(repo_id)
    if entry is not None:
        caps.update(entry.capabilities)

    if driver_registry and driver_id in driver_registry:
        manifest_caps = driver_registry[driver_id].manifest.capabilities
        for key in _BOOLEAN_CAPABILITY_KEYS:
            if bool(getattr(manifest_caps, key, False)):
                caps.add(key)

    if metadata_json:
        try:
            meta = json.loads(metadata_json)
            raw_caps = meta.get("capabilities")
            if isinstance(raw_caps, dict):
                for key, enabled in raw_caps.items():
                    if enabled:
                        caps.add(str(key))
            elif isinstance(raw_caps, list):
                caps.update(str(item) for item in raw_caps)
        except (ValueError, TypeError):
            pass

    return caps


def get_model_requires_tasks(
    *,
    repo_id: str,
    driver_id: str,
    driver_registry: dict[str, Any] | None = None,
) -> list[str]:
    """Return ordered list of required companion tasks for a model or driver."""
    tasks: list[str] = []
    entry = find_catalog_entry(repo_id)
    if entry is not None:
        for t in entry.requires_tasks:
            if t not in tasks:
                tasks.append(t)

    if driver_registry and driver_id in driver_registry:
        manifest_reqs = getattr(driver_registry[driver_id].manifest.capabilities, "requires_tasks", [])
        for t in manifest_reqs or []:
            if t not in tasks:
                tasks.append(str(t))

    return tasks


def _model_satisfies(
    model: Any,
    task: str,
    required_capabilities: tuple[str, ...],
    driver_registry: dict[str, Any] | None,
) -> bool:
    if getattr(model, "task_type", "") != task:
        return False
    if not required_capabilities:
        return True
    caps = get_model_capabilities(
        repo_id=getattr(model, "hf_repo_id", ""),
        driver_id=getattr(model, "driver_id", ""),
        metadata_json=getattr(model, "metadata_json", "{}") or "{}",
        driver_registry=driver_registry,
    )
    return set(required_capabilities).issubset(caps)


def _catalog_candidates_for_requirement(
    hardware: HardwareProfile,
    req: FeatureRequirement,
) -> list[dict[str, Any]]:
    candidates = get_compatible_catalog(hardware, task=req.task)
    req_caps = set(req.required_capabilities)
    if not req_caps:
        return candidates
    matching = [item for item in candidates if req_caps.issubset(set(item.get("capabilities") or []))]
    return matching or candidates


def resolve_feature_readiness(
    hardware: HardwareProfile,
    installed_models: list[Any],
    driver_registry: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate readiness of each capability bundle against installed models."""
    readiness: dict[str, dict[str, Any]] = {}
    for bundle_id, spec in FEATURE_BUNDLES.items():
        missing_reqs: list[dict[str, Any]] = []
        seen_default_repos: set[str] = set()
        total_missing_bytes = 0

        for req in spec.requirements:
            satisfied_by = [
                getattr(m, "id", "")
                for m in installed_models
                if _model_satisfies(m, req.task, req.required_capabilities, driver_registry)
            ]
            if satisfied_by:
                continue

            candidates = _catalog_candidates_for_requirement(hardware, req)
            default_item = candidates[0] if candidates else None
            default_repo = str(default_item["repo_id"]) if default_item else None
            if default_item and default_repo and default_repo.lower() not in seen_default_repos:
                seen_default_repos.add(default_repo.lower())
                total_missing_bytes += int(default_item.get("estimated_disk_bytes") or 0)

            missing_reqs.append(
                {
                    "task": req.task,
                    "required_capabilities": list(req.required_capabilities),
                    "default_repo_id": default_repo,
                    "candidates": [
                        {
                            "repo_id": c["repo_id"],
                            "name": c["name"],
                            "estimated_disk_bytes": c["estimated_disk_bytes"],
                            "estimated_ram_bytes": c["estimated_ram_bytes"],
                            "capabilities": c["capabilities"],
                            "tier": c["compatibility"]["tier"],
                        }
                        for c in candidates
                    ],
                }
            )

        readiness[bundle_id] = {
            "id": spec.id,
            "name_en": spec.name_en,
            "name_vi": spec.name_vi,
            "ready": len(missing_reqs) == 0,
            "missing_requirements": missing_reqs,
            "total_missing_bytes": total_missing_bytes,
        }
    return readiness


def resolve_install_plan(
    hardware: HardwareProfile,
    installed_models: list[Any],
    driver_registry: dict[str, Any] | None = None,
    *,
    bundle_id: str | None = None,
    repo_ids: list[str] | None = None,
    overrides: dict[str, str] | None = None,
    include_dependencies: bool = True,
) -> list[dict[str, Any]]:
    """Build dependency-first deduplicated repo download plan excluding already-installed models."""
    installed_repos = {getattr(m, "hf_repo_id", "").lower() for m in installed_models}
    override_map = {str(k): str(v).strip() for k, v in (overrides or {}).items() if v}

    seeds: list[str] = []
    if bundle_id:
        spec = FEATURE_BUNDLES.get(bundle_id)
        if spec is None:
            raise ValueError(f"Unknown feature bundle: {bundle_id}")
        for req in spec.requirements:
            if any(
                _model_satisfies(m, req.task, req.required_capabilities, driver_registry)
                for m in installed_models
            ):
                continue
            chosen = override_map.get(req.task)
            if not chosen:
                candidates = _catalog_candidates_for_requirement(hardware, req)
                if not candidates:
                    raise ValueError(f"No compatible catalog model found for task '{req.task}'")
                chosen = str(candidates[0]["repo_id"])
            seeds.append(chosen)

    for raw_repo in repo_ids or []:
        cleaned = raw_repo.strip()
        if cleaned:
            seeds.append(cleaned)

    ordered_plan: list[dict[str, Any]] = []
    visited: set[str] = set()

    def _visit(repo_id: str, stack: set[str]) -> None:
        key = repo_id.lower()
        if key in visited or key in stack:
            return
        entry = find_catalog_entry(repo_id)
        if include_dependencies and entry is not None:
            next_stack = stack | {key}
            req_tasks = get_model_requires_tasks(
                repo_id=entry.repo_id,
                driver_id=entry.recommended_driver,
                driver_registry=driver_registry,
            )
            for req_task in req_tasks:
                already_has_task = any(
                    _model_satisfies(m, req_task, (), driver_registry)
                    for m in installed_models
                )
                if already_has_task:
                    continue
                dep_repo = override_map.get(req_task)
                if not dep_repo:
                    dep_candidates = get_compatible_catalog(hardware, task=req_task)  # type: ignore[arg-type]
                    if dep_candidates:
                        dep_repo = str(dep_candidates[0]["repo_id"])
                if dep_repo:
                    _visit(dep_repo, next_stack)

        visited.add(key)
        if key in installed_repos:
            return
        ordered_plan.append(
            {
                "repo_id": entry.repo_id if entry is not None else repo_id,
                "name": entry.name if entry is not None else repo_id.split("/")[-1],
                "task_type": entry.task_type if entry is not None else "unknown",
                "estimated_disk_bytes": entry.estimated_disk_bytes if entry is not None else 0,
            }
        )

    for seed_repo in seeds:
        _visit(seed_repo, set())

    return ordered_plan


def compute_model_dependents(
    target_model: Any,
    all_installed_models: list[Any],
    driver_registry: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Compute installed models and feature bundles that would break if target_model is deleted."""
    target_id = getattr(target_model, "id", None)
    remaining = [m for m in all_installed_models if getattr(m, "id", None) != target_id]

    dependent_models: list[str] = []
    for m in remaining:
        req_tasks = get_model_requires_tasks(
            repo_id=getattr(m, "hf_repo_id", ""),
            driver_id=getattr(m, "driver_id", ""),
            driver_registry=driver_registry,
        )
        for req_task in req_tasks:
            was_satisfied = any(
                _model_satisfies(x, req_task, (), driver_registry) for x in all_installed_models
            )
            still_satisfied = any(
                _model_satisfies(x, req_task, (), driver_registry) for x in remaining
            )
            if was_satisfied and not still_satisfied:
                dependent_models.append(getattr(m, "hf_repo_id", ""))
                break

    dependent_features: list[str] = []
    for bundle_id, spec in FEATURE_BUNDLES.items():
        if bundle_id == "music_pro_all":
            continue
        was_ready = all(
            any(
                _model_satisfies(x, req.task, req.required_capabilities, driver_registry)
                for x in all_installed_models
            )
            for req in spec.requirements
        )
        still_ready = all(
            any(
                _model_satisfies(x, req.task, req.required_capabilities, driver_registry)
                for x in remaining
            )
            for req in spec.requirements
        )
        if was_ready and not still_ready:
            dependent_features.append(bundle_id)

    return {"models": dependent_models, "features": dependent_features}
