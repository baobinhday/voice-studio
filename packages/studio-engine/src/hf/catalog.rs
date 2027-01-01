// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Hardware-aware curated model catalog, capability bundles, and compatibility evaluation.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::db::ModelRow;
use crate::error::AppError;
use crate::hardware::HardwareProfile;
use crate::hf::inspector::upstream_hf_repo_id;
use crate::workers::DriverSpec;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;

const AUDIO_PIPELINE_TAGS: &[&str] = &[
    "text-to-speech",
    "text-to-audio",
    "text-to-music",
    "music-generation",
    "automatic-speech-recognition",
    "audio-to-audio",
    "source-separation",
    "voice-conversion",
];

const CUDA_ONLY_KEYWORDS: &[&str] = &[
    "tensorrt",
    "trt-llm",
    "exl2",
    "awq",
    "gptq",
    "vllm",
    "flash-attn",
    "cuda-only",
];

const CPU_OFFLOADABLE_DRIVERS: &[&str] = &[
    "vieneu-tts",
    "onnx-gguf",
    "faster-whisper",
    "tinyasr",
    "kokoro",
    "zerotts",
    "supertonic",
    "coqui-tts",
    "audio-separator",
    "luxtts",
    "chatterbox-onnx",
    "orpheus-tts",
    "moss-tts-nano",
    "libra-tts",
];

const GPU_ACCEL_DRIVERS: &[&str] = &[
    "transformers",
    "faster-whisper",
    "chatterbox",
    "chatterbox-onnx",
    "chatterbox-flash",
    "qwen3-tts",
    "kokoro",
    "supertonic",
    "vieneu-tts",
    "voxcpm",
    "omnivoice",
    "f5-tts",
    "fish-speech",
    "audio8-tts",
    "cosyvoice",
    "coqui-tts",
    "ace-step",
    "audio-separator",
    "amphion-vevo",
    "heartmula",
    "luxtts",
    "orpheus-tts",
    "dia",
    "dia2",
    "moss-tts",
    "moss-tts-nano",
    "vibevoice-tts",
    "vibevoice-asr",
    "libra-tts",
];

/// Compatibility assessment for a model against host hardware.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCompatibility {
    pub tier: String,
    pub compatible: bool,
    pub smooth: bool,
    pub reason_code: String,
    pub estimated_ram_bytes: u64,
    pub device_budget_bytes: u64,
}

/// Static metadata descriptor for a curated AI audio/music model.
#[derive(Debug, Clone)]
pub struct CatalogModelEntry {
    pub repo_id: &'static str,
    pub name: &'static str,
    pub task_type: &'static str,
    pub recommended_driver: &'static str,
    pub summary_vi: &'static str,
    pub summary_en: &'static str,
    pub languages: &'static [&'static str],
    pub capabilities: &'static [&'static str],
    pub estimated_disk_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub featured: bool,
    pub requires_tasks: &'static [&'static str],
    pub allow_patterns: &'static [&'static str],
    pub required_accelerators: &'static [&'static str],
    pub hide_if_accelerators: &'static [&'static str],
    pub excluded_os: &'static [&'static str],
    pub tags: &'static [&'static str],
    pub aliases: &'static [&'static str],
    pub github_url: Option<&'static str>,
}

/// Studio-only model id. The files live in the repository of the ONNX build, and models are
/// stored per repository id, so the q8 build needs an id of its own to be installed next to it.
pub const VIENEU_V3_Q8_ID: &str = "pnnbao-ump/VieNeu-TTS-v3-Turbo-q8-gguf";

/// Hugging Face repository that holds the files of `repo_id`.
#[must_use]
pub fn hf_source_repo(repo_id: &str) -> &str {
    if repo_id.eq_ignore_ascii_case(VIENEU_V3_Q8_ID) {
        "pnnbao-ump/VieNeu-TTS-v3-Turbo"
    } else {
        upstream_hf_repo_id(repo_id)
    }
}

/// Curated catalog matching `services/engine/app/hf/catalog.py`.
/// The q8 build of VieNeu-TTS v3 Turbo is only available in this engine.
pub const CURATED_CATALOG: &[CatalogModelEntry] = &[
    CatalogModelEntry {
        repo_id: "pnnbao-ump/VieNeu-TTS-v3-Turbo",
        name: "VieNeu-TTS v3 Turbo",
        task_type: "tts",
        recommended_driver: "vieneu-tts",
        summary_vi: "Tiếng Việt & tiếng Anh tự nhiên, phản hồi nhanh, hỗ trợ nhân bản giọng không cần lời mẫu.",
        summary_en: "Fast natural Vietnamese & English speech with zero-transcript voice cloning.",
        languages: &["VI", "EN"],
        capabilities: &["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes: 485 * MIB,
        estimated_ram_bytes: 1_843 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "onnx_update/*",
            "gguf/voices/*",
            "speaker_encoder.onnx",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/pnnbao97/VieNeu-TTS"),
    },
    CatalogModelEntry {
        repo_id: VIENEU_V3_Q8_ID,
        name: "VieNeu-TTS v3 Turbo · Q8",
        task_type: "tts",
        recommended_driver: "vieneu-tts",
        summary_vi: "Bản nén Q8 của v3 Turbo: nhanh hơn và tốn ít RAM hơn trên CPU, cùng bộ giọng mẫu, có nhân bản giọng.",
        summary_en: "Q8 build of v3 Turbo: faster and lighter on CPU, with the same preset voices and voice cloning.",
        languages: &["VI", "EN"],
        capabilities: &["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes: 207 * MIB,
        estimated_ram_bytes: 640 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[
            "gguf/vieneu-v3-turbo-q8_0.gguf",
            "gguf/voices/*",
            "speaker_encoder.onnx",
            "LICENSE",
            "NOTICE",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "gguf"],
        aliases: &[],
        github_url: Some("https://github.com/pnnbao97/VieNeu-TTS"),
    },
    CatalogModelEntry {
        repo_id: "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
        name: "VieNeu-TTS 0.3B · Q4",
        task_type: "tts",
        recommended_driver: "vieneu-tts",
        summary_vi: "Phiên bản GGUF nén nhẹ cho máy RAM thấp/CPU. Yêu cầu Hugging Face Token cho codec gated 'neuphonic/neucodec-onnx-decoder-int8' (khuyên dùng VieNeu-TTS v3 Turbo không cần token).",
        summary_en: "Compact Q4 GGUF build for lower-RAM or CPU-only systems. Requires a Hugging Face token for gated codec 'neuphonic/neucodec-onnx-decoder-int8' (recommended: ungated VieNeu-TTS v3 Turbo).",
        languages: &["VI", "EN"],
        capabilities: &["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes: 193 * MIB,
        estimated_ram_bytes: 950 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "gguf"],
        aliases: &[],
        github_url: Some("https://github.com/pnnbao97/VieNeu-TTS"),
    },
    CatalogModelEntry {
        repo_id: "pnnbao-ump/VieNeu-TTS",
        name: "VieNeu-TTS Studio",
        task_type: "tts",
        recommended_driver: "vieneu-tts",
        summary_vi: "Bản chuẩn tiếng Việt chất lượng cao với giọng vùng miền và nhân bản giọng. Yêu cầu Hugging Face Token cho codec gated 'neuphonic/neucodec-onnx-decoder-int8' (khuyên dùng VieNeu-TTS v3 Turbo không cần token).",
        summary_en: "Full-precision Vietnamese speech model with regional presets and voice cloning. Requires a Hugging Face token for gated codec 'neuphonic/neucodec-onnx-decoder-int8' (recommended: ungated VieNeu-TTS v3 Turbo).",
        languages: &["VI", "EN"],
        capabilities: &["preset_voices", "voice_cloning"],
        estimated_disk_bytes: 1_092 * MIB,
        estimated_ram_bytes: 3_276 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/pnnbao97/VieNeu-TTS"),
    },
    CatalogModelEntry {
        repo_id: "zeroweight-ai/ZeroTTS",
        name: "ZeroTTS",
        task_type: "tts",
        recommended_driver: "zerotts",
        summary_vi: "Tiếng Việt & tiếng Anh xen kẽ 48kHz tự nhiên, chạy thuần ONNX siêu nhanh trên CPU không cần GPU.",
        summary_en: "Fast 48kHz Vietnamese & code-switched English speech running pure ONNX on CPU with no GPU required.",
        languages: &["VI", "EN"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 1_002 * MIB,
        estimated_ram_bytes: 1_638 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/zeroweight-ai/ZeroTTS"),
    },
    CatalogModelEntry {
        repo_id: "Supertone/supertonic-3",
        name: "Supertonic 3 · ONNX",
        task_type: "tts",
        recommended_driver: "supertonic",
        summary_vi: "Đa ngôn ngữ siêu nhẹ (~383 MB, 31 ngôn ngữ có tiếng Việt), âm thanh 44.1kHz chạy thuần Rust ONNX siêu nhanh với 10 giọng mẫu và thẻ <laugh>, <sigh>, <breath>.",
        summary_en: "Ultra-fast 44.1kHz ONNX TTS (~383 MB) across 31 languages including Vietnamese, with 10 preset voices (F1–F5, M1–M5) and <laugh>, <sigh>, <breath> tags.",
        languages: &["VI", "EN", "KO", "JA", "31 languages", "FR", "DE", "ES", "AR"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 383 * MIB,
        estimated_ram_bytes: 900 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["onnx/*", "voice_styles/*", "config.json", "README.md", "LICENSE"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/supertone-inc/supertonic"),
    },
    CatalogModelEntry {
        repo_id: "hynt/F5-TTS-Vietnamese-ViVoice",
        name: "F5-TTS Vietnamese · ViVoice",
        task_type: "tts",
        recommended_driver: "f5-tts",
        summary_vi: "Bản F5-TTS tiếng Việt (6.000 giờ ViVoice) nhân bản giọng zero-shot tự nhiên. Cần giọng mẫu (.wav), phi thương mại (CC-BY-NC-SA).",
        summary_en: "Vietnamese F5-TTS fine-tune (6,000h ViVoice) with natural zero-shot voice cloning. Requires a reference voice clip; non-commercial (CC-BY-NC-SA).",
        languages: &["VI"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 1_286 * MIB,
        estimated_ram_bytes: 2_867 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["model_last_6000h.pt", "config_6000h.json", "config.json", "README.md"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese", "f5-tts"],
        aliases: &[],
        github_url: Some("https://github.com/SWivid/F5-TTS"),
    },
    CatalogModelEntry {
        repo_id: "capleaf/viXTTS",
        name: "viXTTS",
        task_type: "tts",
        recommended_driver: "coqui-tts",
        summary_vi: "Bản fine-tune XTTS-v2 hỗ trợ tiếng Việt (18 ngôn ngữ) kèm 10 giọng Việt mẫu & nhân bản giọng zero-shot. Trọng số phi thương mại (CPML).",
        summary_en: "Vietnamese fine-tune of XTTS-v2 (18 languages) with 10 built-in Vietnamese reference voices and zero-shot cloning. Non-commercial weights (CPML).",
        languages: &["VI", "EN", "18 languages", "ES", "FR", "DE", "ZH", "JA", "KO"],
        capabilities: &["preset_voices", "voice_cloning"],
        estimated_disk_bytes: 1_796 * MIB,
        estimated_ram_bytes: 3_276 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "xtts", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/thinhlpg/vixtts-demo"),
    },
    CatalogModelEntry {
        repo_id: "coqui/XTTS-v2",
        name: "Coqui XTTS-v2",
        task_type: "tts",
        recommended_driver: "coqui-tts",
        summary_vi: "TTS đa ngôn ngữ kinh điển (17 ngôn ngữ) với 58 giọng đọc sẵn & nhân bản giọng 6 giây không cần lời mẫu. Trọng số phi thương mại (CPML).",
        summary_en: "Battle-tested 17-language TTS with 58 built-in speakers and 6s zero-transcript voice cloning. Non-commercial weights (CPML).",
        languages: &["EN", "ES", "17 languages", "FR", "DE", "ZH", "JA", "KO"],
        capabilities: &["preset_voices", "voice_cloning"],
        estimated_disk_bytes: 1_993 * MIB,
        estimated_ram_bytes: 3_276 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "xtts", "multilingual"],
        aliases: &[],
        github_url: Some("https://github.com/idiap/coqui-ai-TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/OmniVoice-8bit",
        name: "OmniVoice 0.6B · MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Hỗ trợ hơn 600 ngôn ngữ, nhân bản giọng 3–10 giây và tạo giọng từ mô tả trên Apple Silicon.",
        summary_en: "600+ language zero-shot TTS with 3–10s voice cloning and voice design on Apple Silicon.",
        languages: &["VI", "EN", "600+ languages"],
        capabilities: &["voice_cloning", "voice_design", "fast"],
        estimated_disk_bytes: 1_382 * MIB,
        estimated_ram_bytes: 1_638 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/k2-fsa/OmniVoice"),
    },
    CatalogModelEntry {
        repo_id: "k2-fsa/OmniVoice",
        name: "OmniVoice 0.6B",
        task_type: "tts",
        recommended_driver: "omnivoice",
        summary_vi: "Mô hình đa ngôn ngữ (600+ ngôn ngữ) với nhân bản giọng linh hoạt và tạo giọng theo mô tả.",
        summary_en: "Massively multilingual (600+ languages) zero-shot voice cloning and attribute voice design.",
        languages: &["VI", "EN", "600+ languages"],
        capabilities: &["voice_cloning", "voice_design"],
        estimated_disk_bytes: 3_116 * MIB,
        estimated_ram_bytes: 2_662 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/k2-fsa/OmniVoice"),
    },
    CatalogModelEntry {
        repo_id: "splendor1811/omnivoice-vietnamese",
        name: "OmniVoice 0.6B · Vietnamese",
        task_type: "tts",
        recommended_driver: "omnivoice",
        summary_vi: "Bản fine-tune tiếng Việt đa vùng miền (~1.000 giờ audio) từ OmniVoice, hỗ trợ nhân bản giọng zero-shot & thiết kế giọng nói (Apache-2.0).",
        summary_en: "Vietnamese multi-region fine-tune (~1,000h audio) of OmniVoice with zero-shot cloning and voice design (Apache-2.0).",
        languages: &["VI"],
        capabilities: &["voice_cloning", "voice_design"],
        estimated_disk_bytes: 3_116 * MIB,
        estimated_ram_bytes: 2_662 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese"],
        aliases: &[],
        github_url: Some("https://huggingface.co/splendor1811/omnivoice-vietnamese"),
    },
    CatalogModelEntry {
        repo_id: "g-group-ai-lab/g-omnivoice",
        name: "OmniVoice 0.6B · G-OmniVoice (VI)",
        task_type: "tts",
        recommended_driver: "omnivoice",
        summary_vi: "Fine-tune tiếng Việt chuyên sâu từ OmniVoice (Apache-2.0, WER thấp), hỗ trợ nhân bản giọng & thiết kế giọng. Repo gated: cần chấp nhận điều khoản trên Hugging Face và thêm HF Token trong Settings.",
        summary_en: "Vietnamese OmniVoice fine-tune (Apache-2.0, low WER) with zero-shot cloning and voice design. Gated repo: accept terms on Hugging Face and configure your HF Token in Settings.",
        languages: &["VI"],
        capabilities: &["voice_cloning", "voice_design"],
        estimated_disk_bytes: 3_116 * MIB,
        estimated_ram_bytes: 2_662 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese"],
        aliases: &[],
        github_url: Some("https://huggingface.co/g-group-ai-lab/g-omnivoice"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/VoxCPM2-4bit",
        name: "VoxCPM2 2B · MLX 4-bit",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Chất lượng 48kHz phòng thu (30 ngôn ngữ), tạo giọng từ mô tả và nhân bản giọng siêu thực.",
        summary_en: "48kHz studio-grade multilingual TTS with creative voice design and ultra-realistic cloning.",
        languages: &["VI", "EN", "ZH", "30 languages"],
        capabilities: &["voice_cloning", "voice_design", "fast"],
        estimated_disk_bytes: 2_195 * MIB,
        estimated_ram_bytes: 3_686 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/OpenBMB/VoxCPM"),
    },
    CatalogModelEntry {
        repo_id: "openbmb/VoxCPM2",
        name: "VoxCPM2 2B",
        task_type: "tts",
        recommended_driver: "voxcpm",
        summary_vi: "Mô hình 2B xuất âm thanh 48kHz hỗ trợ 30 ngôn ngữ, nhân bản giọng và thiết kế giọng nói.",
        summary_en: "2B tokenizer-free 48kHz speech synthesis across 30 languages with voice design & cloning.",
        languages: &["VI", "EN", "ZH", "30 languages"],
        capabilities: &["voice_cloning", "voice_design"],
        estimated_disk_bytes: 4_731 * MIB,
        estimated_ram_bytes: 6_348 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/OpenBMB/VoxCPM"),
    },
    CatalogModelEntry {
        repo_id: "onnx-community/Kokoro-82M-v1.0-ONNX",
        name: "Kokoro 82M · ONNX",
        task_type: "tts",
        recommended_driver: "kokoro",
        summary_vi: "Đa ngôn ngữ siêu nhẹ (~115 MB) chạy thuần Rust ONNX tốc độ cao, nhiều giọng đọc sẵn.",
        summary_en: "Ultra-lightweight (~115 MB) multilingual TTS running natively via Rust ONNX with built-in voices.",
        languages: &["EN", "JA", "ZH", "ES", "FR"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 115 * MIB,
        estimated_ram_bytes: 420 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["config.json", "onnx/model_quantized.onnx", "voices/*.bin"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx"],
        aliases: &[],
        github_url: Some("https://github.com/hexgrad/kokoro"),
    },
    CatalogModelEntry {
        repo_id: "sahilmahendrakar/Paradee-8M-v1.3",
        name: "Paradee 8M v1.3 · ONNX",
        task_type: "tts",
        recommended_driver: "kokoro",
        summary_vi: "Siêu nhẹ (~8.5 MB) chưng cất từ Kokoro, chạy thuần Rust ONNX ~62x tốc độ thực trên CPU với 8 giọng (EN, HI, FR, ES).",
        summary_en: "Ultra-tiny (~8.5 MB) Kokoro distillation running natively via Rust ONNX at ~62x real-time on CPU with 8 voices (EN, HI, FR, ES).",
        languages: &["EN", "HI", "FR", "ES"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 8_500_000,
        estimated_ram_bytes: 96 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["config.json", "onnx/paradee_int8.onnx", "README.md", "LICENSE"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx", "paradee"],
        aliases: &[],
        github_url: Some("https://github.com/sahilmahendrakar/paradee"),
    },
    CatalogModelEntry {
        repo_id: "KittenML/kitten-tts-nano-0.8-int8",
        name: "KittenTTS Nano 15M · ONNX",
        task_type: "tts",
        recommended_driver: "kokoro",
        summary_vi: "Siêu nhẹ 15M (~25 MB, Apache-2.0) chạy thuần Rust ONNX cực nhanh trên CPU với 8 giọng tiếng Anh biểu cảm (Bella..Leo).",
        summary_en: "Ultra-tiny 15M (~25 MB, Apache-2.0) model running natively via Rust ONNX on CPU with 8 expressive English voices (Bella..Leo).",
        languages: &["EN"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 25 * MIB,
        estimated_ram_bytes: 180 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["config.json", "kitten_tts_nano_v0_8.onnx", "voices.npz", "README.md", "LICENSE"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx", "kittentts"],
        aliases: &[],
        github_url: Some("https://github.com/KittenML/KittenTTS"),
    },
    CatalogModelEntry {
        repo_id: "KittenML/kitten-tts-mini-0.8",
        name: "KittenTTS Mini 80M · ONNX",
        task_type: "tts",
        recommended_driver: "kokoro",
        summary_vi: "Bản 80M (~80 MB, Apache-2.0) chất lượng cao hơn Nano, chạy thuần Rust ONNX mượt trên CPU với 8 giọng tiếng Anh (Bella..Leo).",
        summary_en: "Higher-fidelity 80M (~80 MB, Apache-2.0) variant running natively via Rust ONNX on CPU with 8 English voices (Bella..Leo).",
        languages: &["EN"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 80 * MIB,
        estimated_ram_bytes: 320 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["config.json", "kitten_tts_mini_v0_8.onnx", "voices.npz", "README.md", "LICENSE"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx", "kittentts"],
        aliases: &[],
        github_url: Some("https://github.com/KittenML/KittenTTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/pocket-tts",
        name: "Kyutai Pocket TTS · MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Bản MLX tối ưu riêng cho Apple Silicon (~100M, CC-BY-4.0, không cần token), chạy siêu tốc trên Metal với giọng đọc sẵn (alba..azelma) & nhân bản giọng.",
        summary_en: "Apple Silicon MLX port of Kyutai Pocket TTS (~100M, CC-BY-4.0, ungated) running natively on Metal with preset voices (alba..azelma) and voice cloning.",
        languages: &["EN", "FR", "DE", "ES", "IT", "PT", "NL"],
        capabilities: &["preset_voices", "voice_cloning", "fast"],
        estimated_disk_bytes: 235 * MIB,
        estimated_ram_bytes: 550 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/kyutai-labs/pocket-tts"),
    },
    CatalogModelEntry {
        repo_id: "kyutai/pocket-tts-without-voice-cloning",
        name: "Kyutai Pocket TTS 100M",
        task_type: "tts",
        recommended_driver: "pocket-tts",
        summary_vi: "Siêu nhẹ ~100M chạy nhanh hơn thời gian thực ngay trên CPU (CC-BY-4.0), không cần GPU hay token, gồm 8 giọng tiếng Anh & 6 giọng EU.",
        summary_en: "Lightweight ~100M CPU-fast TTS (CC-BY-4.0) running faster than real-time without GPU or token, with 8 English & 6 EU preset voices.",
        languages: &["EN", "FR", "DE", "ES", "IT", "PT", "NL"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 235 * MIB,
        estimated_ram_bytes: 550 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["languages/english/*", "README.md", "LICENSE"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "cpu-fast"],
        aliases: &[],
        github_url: Some("https://github.com/kyutai-labs/pocket-tts"),
    },
    CatalogModelEntry {
        repo_id: "Ekam/Libra-TTS",
        name: "Libra-TTS 0.3B",
        task_type: "tts",
        recommended_driver: "libra-tts",
        summary_vi: "Đa ngôn ngữ 0.3B (16 ngôn ngữ), 8 giọng, 12 phong cách cảm xúc & 22 thẻ âm thanh — chạy nhanh trên MLX, CUDA và CPU ONNX.",
        summary_en: "0.3B multilingual TTS (16 languages), 8 voices, 12 speaking styles & 22 inline sound tags — fast on MLX, CUDA, and CPU ONNX.",
        languages: &[
            "EN", "ZH", "JA", "KO", "DE", "FR", "ES", "IT", "PT", "RU", "AR", "HI", "PA", "BN",
            "UR", "ID",
        ],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 954 * MIB,
        estimated_ram_bytes: 1_536 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "config.json",
            "tokenizer.json",
            "frontend/*",
            "model.safetensors",
            "codec.safetensors",
            "README.md",
            "LICENSE",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx", "onnx", "multilingual"],
        aliases: &[],
        github_url: Some("https://github.com/ekambrar100/Libra-TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/Kokoro-82M-bf16",
        name: "Kokoro 82M · MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Đa ngôn ngữ siêu nhanh tối ưu riêng cho chip Apple Silicon, nhiều giọng đọc sẵn.",
        summary_en: "Ultra-fast multilingual TTS tuned for Apple Silicon with built-in speaker presets.",
        languages: &["EN", "JA", "ZH", "ES", "FR"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 371 * MIB,
        estimated_ram_bytes: GIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/hexgrad/kokoro"),
    },
    CatalogModelEntry {
        repo_id: "hexgrad/Kokoro-82M",
        name: "Kokoro 82M",
        task_type: "tts",
        recommended_driver: "kokoro",
        summary_vi: "Mô hình đa ngôn ngữ gọn nhẹ, tốc độ tạo giọng nhanh và ít tốn tài nguyên.",
        summary_en: "Lightweight multilingual speech synthesis with fast generation and low footprint.",
        languages: &["EN", "JA", "ZH", "ES", "FR"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 347 * MIB,
        estimated_ram_bytes: 1_126 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/hexgrad/kokoro"),
    },
    CatalogModelEntry {
        repo_id: "ResembleAI/chatterbox",
        name: "Chatterbox TTS",
        task_type: "tts",
        recommended_driver: "chatterbox",
        summary_vi: "Giọng đa ngôn ngữ (23 ngôn ngữ) & tiếng Anh biểu cảm giàu cảm xúc, thích hợp kể chuyện và nhân bản giọng.",
        summary_en: "Expressive English & Multilingual (23 languages) speech with emotion control and zero-shot cloning.",
        languages: &["EN", "ZH", "JA", "KO", "FR", "DE", "ES"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 3_060 * MIB,
        estimated_ram_bytes: 4_915 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[
            "t3_mtl23ls_v2.safetensors",
            "s3gen.pt",
            "ve.pt",
            "conds.pt",
            "grapheme_mtl_merged_expanded_v1.json",
            "mtl_tokenizer.json",
            "Cangjie5_TC.json",
            "tokenizer.json",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/resemble-ai/chatterbox"),
    },
    CatalogModelEntry {
        repo_id: "ResembleAI/chatterbox-turbo",
        name: "Chatterbox Turbo",
        task_type: "tts",
        recommended_driver: "chatterbox",
        summary_vi: "Bản Turbo 350M siêu nhanh cho tiếng Anh, hỗ trợ sẵn thẻ biểu cảm ([laugh], [chuckle], [sigh], [cough]).",
        summary_en: "Fast 350M English TTS with native paralinguistic tags ([laugh], [chuckle], [sigh], [cough]).",
        languages: &["EN"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 2_850 * MIB,
        estimated_ram_bytes: 3_584 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "t3_turbo_v1.safetensors",
            "t3_turbo_v1.yaml",
            "s3gen_meanflow.safetensors",
            "ve.safetensors",
            "conds.pt",
            "*.json",
            "merges.txt",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/resemble-ai/chatterbox"),
    },
    CatalogModelEntry {
        repo_id: "ResembleAI/chatterbox-turbo-ONNX",
        name: "Chatterbox Turbo · ONNX Q8",
        task_type: "tts",
        recommended_driver: "chatterbox-onnx",
        summary_vi: "Bản ONNX nén Q8 gọn nhẹ (~1.05 GB) của Chatterbox Turbo 350M, không cần PyTorch, giữ chuẩn 9 thẻ biểu cảm ([laugh], [chuckle], [cough], [sigh]). Cần giọng mẫu (.wav).",
        summary_en: "Compact Q8 ONNX build (~1.05 GB) of Chatterbox Turbo 350M running via ONNX Runtime without PyTorch, preserving 9 native paralinguistic tags ([laugh], [chuckle], [cough], [sigh]). Requires a reference voice clip.",
        languages: &["EN"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 1_072 * MIB,
        estimated_ram_bytes: 2_304 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "README.md",
            "onnx/*_quantized.onnx",
            "onnx/*_quantized.onnx_data",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "onnx"],
        aliases: &[],
        github_url: Some("https://github.com/resemble-ai/chatterbox"),
    },
    CatalogModelEntry {
        repo_id: "ResembleAI/chatterbox-flash",
        name: "Chatterbox Flash 500M",
        task_type: "tts",
        recommended_driver: "chatterbox-flash",
        summary_vi: "Bản Block-Diffusion thế hệ mới (500M) giải mã song song nhanh gấp ~9x thời gian thực, hỗ trợ MLX (Apple Silicon) & CUDA. Cần giọng mẫu (.wav).",
        summary_en: "Block-diffusion 500M zero-shot TTS with parallel decoding up to ~9x real-time, supporting Apple Silicon MLX and CUDA. Requires a reference voice clip.",
        languages: &["EN"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 3_052 * MIB,
        estimated_ram_bytes: 5_120 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "block-diffusion"],
        aliases: &[],
        github_url: Some("https://github.com/resemble-ai/chatterbox-flash"),
    },
    CatalogModelEntry {
        repo_id: "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        name: "Qwen3-TTS 1.7B · CustomVoice",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Đọc đa ngôn ngữ chất lượng phòng thu với 9 giọng có sẵn và điều khiển cảm xúc bằng câu lệnh.",
        summary_en: "Studio-grade multilingual speech with 9 built-in speakers and style instruction control.",
        languages: &["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities: &["preset_voices"],
        estimated_disk_bytes: 4_311 * MIB,
        estimated_ram_bytes: 6_656 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/QwenLM/Qwen3-TTS"),
    },
    CatalogModelEntry {
        repo_id: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        name: "Qwen3-TTS 0.6B · CustomVoice",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Bản nhẹ 0.6B đa ngôn ngữ với 9 giọng có sẵn, tối ưu cho máy 8-16GB RAM.",
        summary_en: "Lightweight 0.6B multilingual model with 9 built-in speakers for 8-16GB RAM systems.",
        languages: &["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities: &["preset_voices"],
        estimated_disk_bytes: 2_383 * MIB,
        estimated_ram_bytes: 3_277 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/QwenLM/Qwen3-TTS"),
    },
    CatalogModelEntry {
        repo_id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        name: "Qwen3-TTS 1.7B · Base",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Bản nền 1.7B chuyên nhân bản giọng đa ngôn ngữ siêu tốc chỉ từ mẫu 3 giây.",
        summary_en: "1.7B base checkpoint specialized for rapid 3-second multilingual voice cloning.",
        languages: &["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 4_334 * MIB,
        estimated_ram_bytes: 6_656 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/QwenLM/Qwen3-TTS"),
    },
    CatalogModelEntry {
        repo_id: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        name: "Qwen3-TTS 0.6B · Base",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Bản nền nhẹ 0.6B nhân bản giọng đa ngôn ngữ từ mẫu 3 giây, tiết kiệm bộ nhớ.",
        summary_en: "Lightweight 0.6B base model for fast 3-second multilingual voice cloning.",
        languages: &["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 2_400 * MIB,
        estimated_ram_bytes: 3_277 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/QwenLM/Qwen3-TTS"),
    },
    CatalogModelEntry {
        repo_id: "g-group-ai-lab/gwen-tts-0.6B",
        name: "Gwen-TTS 0.6B · Vietnamese",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Fine-tune tiếng Việt (~1.000 giờ audio, MIT) từ Qwen3-TTS 0.6B, nhân bản giọng zero-shot cực tự nhiên. Cần giọng mẫu (.wav).",
        summary_en: "Vietnamese fine-tune (~1,000h audio, MIT) of Qwen3-TTS 0.6B with natural zero-shot voice cloning. Requires a reference voice clip.",
        languages: &["VI"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 1_800 * MIB,
        estimated_ram_bytes: 2_600 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese", "qwen3-tts"],
        aliases: &[],
        github_url: Some("https://huggingface.co/g-group-ai-lab/gwen-tts-0.6B"),
    },
    CatalogModelEntry {
        repo_id: "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        name: "Qwen3-TTS 1.7B · VoiceDesign",
        task_type: "tts",
        recommended_driver: "qwen3-tts",
        summary_vi: "Tạo giọng đọc mới hoàn toàn từ mô tả văn bản về tuổi tác, âm sắc và phong cách.",
        summary_en: "Design custom voices from natural-language prompts describing tone and persona.",
        languages: &["ZH", "EN", "JA", "KO", "DE", "FR", "ES"],
        capabilities: &["voice_design"],
        estimated_disk_bytes: 4_311 * MIB,
        estimated_ram_bytes: 6_656 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/QwenLM/Qwen3-TTS"),
    },
    CatalogModelEntry {
        repo_id: "YatharthS/LuxTTS",
        name: "LuxTTS",
        task_type: "tts",
        recommended_driver: "luxtts",
        summary_vi: "Nhân bản giọng tiếng Anh 48kHz siêu nhanh, tiết kiệm CPU (ZipVoice distilled).",
        summary_en: "Ultra-fast 48kHz CPU-friendly English zero-shot voice cloning (ZipVoice distilled).",
        languages: &["EN"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 1_126 * MIB,
        estimated_ram_bytes: 1_843 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/ysharma3501/LuxTTS"),
    },
    CatalogModelEntry {
        repo_id: "SWivid/F5-TTS",
        name: "F5-TTS",
        task_type: "tts",
        recommended_driver: "f5-tts",
        summary_vi: "Nhân bản giọng tiếng Anh, Trung & hỗ trợ cộng đồng tiếng Việt theo ngữ điệu mẫu tham chiếu.",
        summary_en: "Natural zero-shot voice cloning matching reference prosody across English & Chinese.",
        languages: &["EN", "ZH", "VI (Community)"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 1_286 * MIB,
        estimated_ram_bytes: 2_867 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &["F5TTS_v1_Base/*", "README.md"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/SWivid/F5-TTS"),
    },
    CatalogModelEntry {
        repo_id: "Edge0/Audio8-TTS-Realistic-Air",
        name: "Audio8 TTS · Realistic Air",
        task_type: "tts",
        recommended_driver: "audio8-tts",
        summary_vi: "Mô hình 0.6B siêu thực 44.1kHz (23 ngôn ngữ có tiếng Việt), nhân bản giọng zero-shot, mã nguồn mở Apache 2.0. Cần xác nhận trust_remote_code khi tải.",
        summary_en: "Compact 0.6B realistic 44.1kHz TTS (23 languages incl. Vietnamese) with zero-shot cloning under Apache 2.0. Requires trust_remote_code approval.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "23 languages", "FR", "DE", "ES"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 2_447 * MIB,
        estimated_ram_bytes: 2_600 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "model.safetensors",
            "codec.pth",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "preprocessor_config.json",
            "processor_config.json",
            "generation_config.json",
            "*.py",
            "README.md",
            "LICENSE",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/Edge0-AI/Audio8_TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/fish-audio-drama-3-4bit",
        name: "Fish Audio Drama 3 · MLX 4-bit",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "35B MoE (3B active) nén 4-bit trên Apple Silicon (80+ ngôn ngữ có tiếng Việt), đối thoại đa nhân vật 44.1 kHz, clone giọng & thẻ cảm xúc [sigh], [laugh], [whispering]. Chỉ phi thương mại (Fish Community License); cần Mac RAM >= 32 GB.",
        summary_en: "4-bit MLX Fish Audio Drama 3 (35B MoE / 3B active, 80+ languages incl. Vietnamese) with 44.1 kHz multi-speaker performance, cloning & inline [tag] expressions. Non-commercial (Fish Community License); requires 32 GB+ Apple Silicon RAM.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "80+ languages", "FR", "DE", "ES"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 22_679 * MIB,
        estimated_ram_bytes: 26 * GIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx", "vietnamese"],
        aliases: &[],
        github_url: Some("https://huggingface.co/fishaudio/drama-3"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/fish-audio-s2-pro-8bit",
        name: "Fish Audio S2 Pro · MLX 8-bit",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Bản MLX 8-bit trên Apple Silicon (80+ ngôn ngữ có tiếng Việt), nhân bản giọng và thẻ cảm xúc [whisper], [laugh]. Chỉ phi thương mại (Fish Research License); khuyến nghị RAM >= 16 GB.",
        summary_en: "8-bit MLX Fish Audio S2 Pro for Apple Silicon (80+ languages incl. Vietnamese) with cloning and inline [tag] expressions. Non-commercial (Fish Research License); 16 GB+ RAM recommended.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "80+ languages", "FR", "DE", "ES"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 6_420 * MIB,
        estimated_ram_bytes: 7 * GIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/fishaudio/fish-speech"),
    },
    CatalogModelEntry {
        repo_id: "fishaudio/s2-pro",
        name: "Fish Audio S2 Pro",
        task_type: "tts",
        recommended_driver: "fish-speech",
        summary_vi: "Dual-AR 4.6B đầu bảng (80+ ngôn ngữ có tiếng Việt) với hơn 15.000 thẻ biểu cảm [whisper], [laughing]. Chỉ phi thương mại (Fish Research License); yêu cầu >= 16 GB RAM/VRAM.",
        summary_en: "Flagship 4.6B Dual-AR TTS (80+ languages incl. Vietnamese) with fine-grained inline [tag] prosody control. Non-commercial (Fish Research License); requires 16 GB+ RAM/VRAM.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "80+ languages", "FR", "DE", "ES"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 10_502 * MIB,
        estimated_ram_bytes: 12 * GIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech", "vietnamese"],
        aliases: &[],
        github_url: Some("https://github.com/fishaudio/fish-speech"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/orpheus-3b-0.1-ft-4bit",
        name: "Orpheus 3B · MLX 4-bit",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Speech-LLM 3B tiếng Anh giàu cảm xúc (8 giọng đọc sẵn + 8 thẻ <laugh>, <sigh>, <gasp>) nén 4-bit chạy nhanh trên Apple Silicon.",
        summary_en: "4-bit MLX Orpheus 3B expressive English Speech-LLM with 8 preset voices and 8 inline tags (<laugh>, <sigh>, <gasp>) for Apple Silicon.",
        languages: &["EN"],
        capabilities: &["preset_voices", "fast"],
        estimated_disk_bytes: 1_798 * MIB,
        estimated_ram_bytes: 2_800 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/canopyai/Orpheus-TTS"),
    },
    CatalogModelEntry {
        repo_id: "unsloth/orpheus-3b-0.1-ft-GGUF",
        name: "Orpheus 3B · GGUF Q4",
        task_type: "tts",
        recommended_driver: "orpheus-tts",
        summary_vi: "Bản nén GGUF Q4_K_M chạy đa nền tảng qua llama.cpp + SNAC (không cần vLLM), 8 giọng tiếng Anh & 8 thẻ biểu cảm (<laugh>, <sigh>, <gasp>).",
        summary_en: "Cross-platform Q4_K_M GGUF Orpheus 3B running via llama.cpp + SNAC (no vLLM required), with 8 English voices and 8 emotive tags.",
        languages: &["EN"],
        capabilities: &["preset_voices"],
        estimated_disk_bytes: 1_996 * MIB,
        estimated_ram_bytes: 3_000 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["orpheus-3b-0.1-ft-Q4_K_M.gguf", "README.md"],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech", "gguf"],
        aliases: &["canopylabs/orpheus-3b-0.1-ft"],
        github_url: Some("https://github.com/canopyai/Orpheus-TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/Dia-1.6B",
        name: "Dia 1.6B · MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Chuyên tạo hội thoại 2 người ([S1]/[S2]) tiếng Anh siêu thực trên Apple Silicon, kèm âm thanh phi ngôn ngữ (laughs), (sighs), (coughs).",
        summary_en: "Expressive 2-speaker English dialogue TTS ([S1]/[S2]) with non-verbal tags (laughs), (sighs), (coughs) optimized for Apple Silicon MLX.",
        languages: &["EN"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 6_146 * MIB,
        estimated_ram_bytes: 7_500 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/nari-labs/dia"),
    },
    CatalogModelEntry {
        repo_id: "nari-labs/Dia-1.6B-0626",
        name: "Dia 1.6B Dialogue",
        task_type: "tts",
        recommended_driver: "dia",
        summary_vi: "Mô hình hội thoại tiếng Anh 2 người ([S1]/[S2]) kèm âm phi ngôn ngữ (laughs), (sighs) và nhân bản giọng mẫu. Apache 2.0.",
        summary_en: "1.6B English 2-speaker dialogue TTS ([S1]/[S2]) with non-verbal cues (laughs), (sighs) and audio-prompt voice cloning. Apache 2.0.",
        languages: &["EN"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 6_146 * MIB,
        estimated_ram_bytes: 7_500 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[
            "model-*.safetensors",
            "model.safetensors",
            "config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "preprocessor_config.json",
            "generation_config.json",
            "audio_tokenizer_config.json",
            "model.safetensors.index.json",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &["nari-labs/Dia-1.6B"],
        github_url: Some("https://github.com/nari-labs/dia"),
    },
    CatalogModelEntry {
        repo_id: "nari-labs/Dia2-1B",
        name: "Dia2 1B · Streaming Dialogue",
        task_type: "tts",
        recommended_driver: "dia2",
        summary_vi: "Thế hệ mới hỗ trợ streaming hội thoại tiếng Anh ([S1]/[S2]) + Mimi codec, nhanh và gọn hơn Dia2-2B. Khuyến nghị GPU CUDA (CPU chậm).",
        summary_en: "Next-gen 1B streaming English dialogue TTS ([S1]/[S2]) with Mimi codec. CUDA GPU strongly recommended (CPU fallback is slow).",
        languages: &["EN"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 4_110 * MIB,
        estimated_ram_bytes: 6_000 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/nari-labs/dia2"),
    },
    CatalogModelEntry {
        repo_id: "nari-labs/Dia2-2B",
        name: "Dia2 2B · Streaming Dialogue",
        task_type: "tts",
        recommended_driver: "dia2",
        summary_vi: "Bản đầu bảng 2B tạo hội thoại tiếng Anh ([S1]/[S2]) thời gian thực + audio prefix cloning. Khuyến nghị GPU CUDA >= 8 GB VRAM (CPU chậm).",
        summary_en: "Flagship 2B streaming English dialogue TTS ([S1]/[S2]) with audio prefix conditioning. CUDA GPU (8 GB+ VRAM) strongly recommended.",
        languages: &["EN"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 7_328 * MIB,
        estimated_ram_bytes: 9_500 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/nari-labs/dia2"),
    },
    CatalogModelEntry {
        repo_id: "fishaudio/openaudio-s1-mini",
        name: "OpenAudio S1 Mini",
        task_type: "tts",
        recommended_driver: "fish-speech",
        summary_vi: "Nhân bản giọng đa ngôn ngữ truyền cảm với thẻ cảm xúc tự nhiên.",
        summary_en: "Expressive multilingual voice cloning with rich inline emotion markers.",
        languages: &["EN", "ZH", "JA", "KO", "FR", "DE"],
        capabilities: &["voice_cloning"],
        estimated_disk_bytes: 3_442 * MIB,
        estimated_ram_bytes: 3_481 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/fishaudio/fish-speech"),
    },
    CatalogModelEntry {
        repo_id: "FunAudioLLM/CosyVoice2-0.5B",
        name: "CosyVoice 2 · 0.5B",
        task_type: "tts",
        recommended_driver: "cosyvoice",
        summary_vi: "Độ trễ thấp, hỗ trợ nhân bản giọng xuyên ngôn ngữ và điều khiển giọng bằng mô tả.",
        summary_en: "Low-latency cross-lingual voice cloning and natural-language instruct control.",
        languages: &["ZH", "EN", "JA", "KO"],
        capabilities: &["voice_cloning", "voice_design"],
        estimated_disk_bytes: 4_632 * MIB,
        estimated_ram_bytes: 3 * GIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/FunAudioLLM/CosyVoice"),
    },
    CatalogModelEntry {
        repo_id: "OpenMOSS-Team/MOSS-TTS-Nano",
        name: "MOSS-TTS Nano (100M)",
        task_type: "tts",
        recommended_driver: "moss-tts-nano",
        summary_vi: "Model 100M siêu nhẹ chạy real-time trên CPU, hỗ trợ clone giọng 20 ngôn ngữ (chưa hỗ trợ tiếng Việt ở bản Nano).",
        summary_en: "Ultra-light 100M real-time multilingual TTS for CPU with zero-shot voice cloning (20 languages).",
        languages: &["EN", "ZH", "JA", "KO", "FR", "DE", "ES", "20 languages"],
        capabilities: &["voice_cloning", "fast"],
        estimated_disk_bytes: 227 * MIB,
        estimated_ram_bytes: 900 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &["OpenMOSS-Team/MOSS-TTS-Nano-100M"],
        github_url: Some("https://github.com/OpenMOSS/MOSS-TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/MOSS-TTS-Local-Transformer-v1.5-4bit",
        name: "MOSS-TTS Local v1.5 · 4-bit MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "Bản lượng tử hoá 4-bit MLX cho Apple Silicon: 31 ngôn ngữ có tiếng Việt, clone giọng 48 kHz và streaming.",
        summary_en: "4-bit MLX quantized MOSS-TTS v1.5 for Apple Silicon: 31 languages including Vietnamese, 48 kHz cloning & streaming.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "31 languages"],
        capabilities: &["voice_cloning", "streaming"],
        estimated_disk_bytes: 2_500 * MIB,
        estimated_ram_bytes: 4_200 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/OpenMOSS/MOSS-TTS"),
    },
    CatalogModelEntry {
        repo_id: "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        name: "MOSS-TTS Local Transformer v1.5",
        task_type: "tts",
        recommended_driver: "moss-tts",
        summary_vi: "TTS chất lượng studio 48 kHz hỗ trợ 31 ngôn ngữ có tiếng Việt, clone giọng ổn định và kiểm soát độ dài.",
        summary_en: "48 kHz multilingual TTS supporting 31 languages including Vietnamese, stable zero-shot cloning & streaming.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "31 languages"],
        capabilities: &["voice_cloning", "streaming"],
        estimated_disk_bytes: 8_695 * MIB,
        estimated_ram_bytes: 11_200 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/OpenMOSS/MOSS-TTS"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/VibeVoice-Realtime-0.5B-4bit",
        name: "VibeVoice Realtime 0.5B · 4-bit MLX",
        task_type: "tts",
        recommended_driver: "mlx-audio",
        summary_vi: "TTS streaming siêu nhanh của Microsoft (4-bit MLX) với bộ giọng preset đa ngôn ngữ, tối ưu tiếng Anh.",
        summary_en: "Lightweight 4-bit MLX Microsoft VibeVoice streaming TTS with built-in presets (English-focused, 9 extra languages).",
        languages: &["EN", "DE", "FR", "IT", "JA", "KO", "NL", "PL", "PT", "ES"],
        capabilities: &["fast", "streaming"],
        estimated_disk_bytes: 699 * MIB,
        estimated_ram_bytes: 1_600 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-speech", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/microsoft/VibeVoice"),
    },
    CatalogModelEntry {
        repo_id: "microsoft/VibeVoice-Realtime-0.5B",
        name: "VibeVoice Realtime 0.5B",
        task_type: "tts",
        recommended_driver: "vibevoice-tts",
        summary_vi: "TTS streaming nhẹ 0.5B độ trễ thấp (~200ms) kèm 21 giọng preset, tối ưu cho tiếng Anh.",
        summary_en: "Low-latency 0.5B streaming TTS (~200ms first audio) with built-in presets, primarily tuned for English.",
        languages: &["EN", "DE", "FR", "IT", "JA", "KO", "NL", "PL", "PT", "ES"],
        capabilities: &["fast", "streaming"],
        estimated_disk_bytes: 1_941 * MIB,
        estimated_ram_bytes: 3_200 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["text-to-speech"],
        aliases: &[],
        github_url: Some("https://github.com/microsoft/VibeVoice"),
    },
    CatalogModelEntry {
        repo_id: "TelegramMessenger/TinyASR",
        name: "TinyASR · Core (12 Languages)",
        task_type: "stt",
        recommended_driver: "tinyasr",
        summary_vi: "Nhận diện giọng nói thuần Rust siêu nhẹ (~35 MB/ngôn ngữ, ~120 MB RAM), tiếng Việt rất chuẩn, kèm dấu câu, timestamps & Silero VAD. Gói Core gồm 12 ngôn ngữ chính.",
        summary_en: "Ultra-light pure Rust INT4 Zipformer STT (~120 MB RAM, up to 155x realtime) with punctuation, word timestamps, Silero VAD & auto language ID. Core pack covers 12 major languages.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "IT", "PT", "RU", "UK"],
        capabilities: &["fast"],
        estimated_disk_bytes: 250 * MIB,
        estimated_ram_bytes: 160 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "models/vi.tzf.gz",
            "models/en-es-it-pt.tzf.gz",
            "models/en-ru-uk.tzf.gz",
            "models/zh.tzf.gz",
            "models/ja.tzf.gz",
            "models/ko.tzf.gz",
            "models/fr-de.tzf.gz",
            "models/silero_vad.onnx.gz",
            "models/tinylid.bin.gz",
            "models/tinypar.tpar.gz",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "tinyasr"],
        aliases: &[],
        github_url: Some("https://github.com/dkaraush/tinyasr"),
    },
    CatalogModelEntry {
        repo_id: "TelegramMessenger/TinyASR#full",
        name: "TinyASR · Full (75 Languages)",
        task_type: "stt",
        recommended_driver: "tinyasr",
        summary_vi: "Trọn bộ 75 ngôn ngữ TinyASR thuần Rust chạy 100% offline (38 gói ngôn ngữ INT4 + nhận diện ngôn ngữ tinylid + Silero VAD).",
        summary_en: "Complete 75-language offline TinyASR bundle in pure Rust (all 38 INT4 packs + 78-language tinylid + Silero VAD).",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "75 languages"],
        capabilities: &["fast"],
        estimated_disk_bytes: 1_380 * MIB,
        estimated_ram_bytes: 200 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[
            "models/*.tzf.gz",
            "models/silero_vad.onnx.gz",
            "models/tinylid.bin.gz",
            "models/tinypar.tpar.gz",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "tinyasr"],
        aliases: &[],
        github_url: Some("https://github.com/dkaraush/tinyasr"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/cohere-transcribe-2.0-nano-8bit",
        name: "Cohere Transcribe 2.0 Nano · MLX 8-bit",
        task_type: "stt",
        recommended_driver: "mlx-audio",
        summary_vi: "Nhận diện giọng nói 450M siêu nhanh trên Apple Silicon (Apache-2.0, 14 ngôn ngữ gồm tiếng Việt), timestamps từng từ 10ms, chế độ nguyên văn/sạch & tự chia đoạn dài >35s.",
        summary_en: "Fast 450M Apache-2.0 STT on Apple Silicon MLX (14 languages incl. Vietnamese) with 10ms word timestamps, verbatim/clean mode & auto-chunking past 35s.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "IT", "PT", "NL", "PL", "AR", "EL"],
        capabilities: &["fast"],
        estimated_disk_bytes: 542 * MIB,
        estimated_ram_bytes: 700 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "mlx", "cohere-transcribe"],
        aliases: &[],
        github_url: Some("https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/cohere-transcribe-2.0-8bit",
        name: "Cohere Transcribe 2.0 (2B) · MLX 8-bit",
        task_type: "stt",
        recommended_driver: "mlx-audio",
        summary_vi: "Bản 2B độ chính xác cao trên Apple Silicon (Apache-2.0, 14 ngôn ngữ gồm tiếng Việt), timestamps từng từ 10ms, chế độ nguyên văn/sạch & tự chia đoạn dài >35s.",
        summary_en: "High-accuracy 2B Apache-2.0 STT on Apple Silicon MLX (14 languages incl. Vietnamese) with 10ms word timestamps, verbatim/clean mode & auto-chunking past 35s.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "IT", "PT", "NL", "PL", "AR", "EL"],
        capabilities: &[],
        estimated_disk_bytes: 2_460 * MIB,
        estimated_ram_bytes: 3 * GIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "mlx", "cohere-transcribe"],
        aliases: &[],
        github_url: Some("https://huggingface.co/CohereLabs/cohere-transcribe-2.0"),
    },
    CatalogModelEntry {
        repo_id: "CohereLabs/cohere-transcribe-2.0-nano",
        name: "Cohere Transcribe 2.0 Nano · 450M",
        task_type: "stt",
        recommended_driver: "transformers",
        summary_vi: "Nhận diện giọng nói 450M Apache-2.0 cho Windows/Linux (CUDA/CPU), 14 ngôn ngữ gồm tiếng Việt, timestamps từng từ 10ms, chế độ nguyên văn/sạch & tự chia đoạn >35s.",
        summary_en: "Compact 450M Apache-2.0 STT for CUDA/CPU (14 languages incl. Vietnamese) with 10ms word timestamps, verbatim/clean mode & auto-chunking past 35s.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "IT", "PT", "NL", "PL", "AR", "EL"],
        capabilities: &["fast"],
        estimated_disk_bytes: 880 * MIB,
        estimated_ram_bytes: 1_600 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[
            "*.safetensors",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "tokenizer*",
            "alignment_tokenizer/*",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "transformers", "cohere-transcribe"],
        aliases: &[],
        github_url: Some("https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano"),
    },
    CatalogModelEntry {
        repo_id: "CohereLabs/cohere-transcribe-2.0",
        name: "Cohere Transcribe 2.0 · 2B",
        task_type: "stt",
        recommended_driver: "transformers",
        summary_vi: "Bản 2B độ chính xác cao Apache-2.0 cho Windows/Linux (CUDA/CPU), 14 ngôn ngữ gồm tiếng Việt, timestamps từng từ 10ms, chế độ nguyên văn/sạch & tự chia đoạn >35s.",
        summary_en: "High-accuracy 2B Apache-2.0 STT for CUDA/CPU (14 languages incl. Vietnamese) with 10ms word timestamps, verbatim/clean mode & auto-chunking past 35s.",
        languages: &["VI", "EN", "ZH", "JA", "KO", "FR", "DE", "ES", "IT", "PT", "NL", "PL", "AR", "EL"],
        capabilities: &[],
        estimated_disk_bytes: 4_100 * MIB,
        estimated_ram_bytes: 5_600 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[
            "*.safetensors",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "tokenizer*",
            "alignment_tokenizer/*",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "transformers", "cohere-transcribe"],
        aliases: &[],
        github_url: Some("https://huggingface.co/CohereLabs/cohere-transcribe-2.0"),
    },
    CatalogModelEntry {
        repo_id: "ggerganov/whisper.cpp",
        name: "Whisper Large v3 Turbo · GGML",
        task_type: "stt",
        recommended_driver: "faster-whisper",
        summary_vi: "Nhận diện giọng nói GGML siêu nhẹ nạp tức thì bằng Rust, rất phù hợp đọc chính tả toàn cục.",
        summary_en: "Ultra-lightweight GGML Whisper model with instant mmap loading, ideal for Global Dictation.",
        languages: &["VI", "EN", "Multilingual"],
        capabilities: &["fast"],
        estimated_disk_bytes: 548 * MIB,
        estimated_ram_bytes: 1_228 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["ggml-large-v3-turbo-q5_0.bin"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "ggml"],
        aliases: &["ggml-org/whisper.cpp"],
        github_url: Some("https://github.com/ggml-org/whisper.cpp"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/whisper-large-v3-turbo",
        name: "Whisper Large v3 Turbo · MLX",
        task_type: "stt",
        recommended_driver: "mlx-audio",
        summary_vi: "Nhận diện giọng nói đa ngôn ngữ (có tiếng Việt) tối ưu tốc độ cao trên Apple Silicon.",
        summary_en: "High-accuracy multilingual speech recognition accelerated natively on Apple Silicon.",
        languages: &["VI", "EN", "Multilingual"],
        capabilities: &["fast"],
        estimated_disk_bytes: 1_539 * MIB,
        estimated_ram_bytes: 3 * GIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/Blaizzy/mlx-audio"),
    },
    CatalogModelEntry {
        repo_id: "Systran/faster-whisper-large-v3",
        name: "Faster-Whisper Large v3",
        task_type: "stt",
        recommended_driver: "faster-whisper",
        summary_vi: "Nhận diện giọng nói độ chính xác cao cho phụ đề, đọc chính tả và bóc băng dài.",
        summary_en: "High-precision speech recognition built for transcription, subtitles, and dictation.",
        languages: &["VI", "EN", "Multilingual"],
        capabilities: &[],
        estimated_disk_bytes: 2_948 * MIB,
        estimated_ram_bytes: 4_915 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition"],
        aliases: &[],
        github_url: Some("https://github.com/SYSTRAN/faster-whisper"),
    },
    CatalogModelEntry {
        repo_id: "Systran/faster-whisper-small",
        name: "Faster-Whisper Small",
        task_type: "stt",
        recommended_driver: "faster-whisper",
        summary_vi: "Nhận diện giọng nói gọn nhẹ, khởi động tức thì cho đọc chính tả thời gian thực.",
        summary_en: "Lightweight speech recognition with fast startup for live voice dictation.",
        languages: &["VI", "EN", "Multilingual"],
        capabilities: &["fast"],
        estimated_disk_bytes: 464 * MIB,
        estimated_ram_bytes: 1_228 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition"],
        aliases: &[],
        github_url: Some("https://github.com/SYSTRAN/faster-whisper"),
    },
    CatalogModelEntry {
        repo_id: "openai/whisper-large-v3-turbo",
        name: "Whisper Large v3 Turbo",
        task_type: "stt",
        recommended_driver: "transformers",
        summary_vi: "Nhận diện giọng nói thế hệ mới cân bằng giữa tốc độ nhanh và độ chuẩn xác cao.",
        summary_en: "Balanced speech recognition delivering fast inference with large-model accuracy.",
        languages: &["VI", "EN", "Multilingual"],
        capabilities: &["fast"],
        estimated_disk_bytes: 1_547 * MIB,
        estimated_ram_bytes: 3_891 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["automatic-speech-recognition"],
        aliases: &[],
        github_url: Some("https://github.com/openai/whisper"),
    },
    CatalogModelEntry {
        repo_id: "mlx-community/VibeVoice-ASR-4bit",
        name: "VibeVoice ASR 7B · 4-bit MLX",
        task_type: "stt",
        recommended_driver: "mlx-audio",
        summary_vi: "Nhận diện giọng nói 1 lượt dài tới 60 phút, tự phân tách người nói (diarization) và timestamp cho 50+ ngôn ngữ.",
        summary_en: "60-minute single-pass ASR with native speaker diarization and timestamps across 50+ languages (4-bit MLX).",
        languages: &["VI", "EN", "ZH", "JA", "KO", "50+ languages"],
        capabilities: &["long_form", "diarization"],
        estimated_disk_bytes: 5_449 * MIB,
        estimated_ram_bytes: 7_500 * MIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &["mlx"],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["automatic-speech-recognition", "mlx"],
        aliases: &[],
        github_url: Some("https://github.com/microsoft/VibeVoice"),
    },
    CatalogModelEntry {
        repo_id: "microsoft/VibeVoice-ASR-HF",
        name: "VibeVoice ASR 7B (60-min Diarization)",
        task_type: "stt",
        recommended_driver: "vibevoice-asr",
        summary_vi: "STT dài tới 60 phút trong 1 lượt, tự gộp nhận diện + phân tách người nói + timestamp cho 50+ ngôn ngữ (khuyến nghị GPU >= 16 GB).",
        summary_en: "60-minute single-pass unified ASR, speaker diarization & timestamping across 50+ languages (16 GB+ VRAM/RAM recommended).",
        languages: &["VI", "EN", "ZH", "JA", "KO", "50+ languages"],
        capabilities: &["long_form", "diarization"],
        estimated_disk_bytes: 15_901 * MIB,
        estimated_ram_bytes: 18_500 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &["mlx"],
        excluded_os: &[],
        tags: &["automatic-speech-recognition"],
        aliases: &["microsoft/VibeVoice-ASR"],
        github_url: Some("https://github.com/microsoft/VibeVoice"),
    },
    CatalogModelEntry {
        repo_id: "ACE-Music/Ace-Step1.5",
        name: "ACE-Step 1.5",
        task_type: "music",
        recommended_driver: "ace-step",
        summary_vi: "Sáng tác bài hát hoàn chỉnh bằng AI (50+ ngôn ngữ gồm tiếng Việt), viết lời tự động, nhạc nền không lời, Cover/Remix và sửa từng đoạn (MIT).",
        summary_en: "Full AI song generation across 50+ languages (incl. Vietnamese) with auto-lyrics, instrumental BGM, Cover/Remix, and section Repaint (MIT).",
        languages: &["VI", "EN", "ZH", "JA", "KO", "50+ languages"],
        capabilities: &["vocals", "instrumental", "music_cover", "music_repaint", "fast"],
        estimated_disk_bytes: 9_625 * MIB,
        estimated_ram_bytes: 6 * GIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-audio", "music", "ace-step"],
        aliases: &["ACE-Step/Ace-Step1.5"],
        github_url: Some("https://github.com/ACE-Music/ACE-Step-1.5"),
    },
    CatalogModelEntry {
        repo_id: "HeartMuLa/HeartMuLa-oss-3B",
        name: "HeartMuLa 3B",
        task_type: "music",
        recommended_driver: "heartmula",
        summary_vi: "Sinh bài hát 48kHz chất lượng phòng thu đa ngôn ngữ từ style tags và lời [Verse]/[Chorus] (Apache-2.0). Yêu cầu RAM/VRAM cao hơn ACE-Step.",
        summary_en: "48kHz studio-grade multilingual song generation from style tags and [Verse]/[Chorus] lyrics (Apache-2.0). Higher RAM/VRAM requirement than ACE-Step.",
        languages: &["EN", "ZH", "JA", "KO", "VI", "Multilingual"],
        capabilities: &["vocals", "instrumental"],
        estimated_disk_bytes: 15_023 * MIB,
        estimated_ram_bytes: 14 * GIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &[],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-audio", "music", "heartmula"],
        aliases: &[],
        github_url: Some("https://github.com/HeartMuLa/heartlib"),
    },
    CatalogModelEntry {
        repo_id: "facebook/musicgen-small",
        name: "MusicGen Small",
        task_type: "music",
        recommended_driver: "transformers",
        summary_vi: "Tạo nhạc nền BGM không lời gọn nhẹ qua Transformers (không cần gói audiocraft). Trọng số phi thương mại (CC-BY-NC 4.0).",
        summary_en: "Lightweight instrumental BGM generator running natively via Transformers (no legacy audiocraft package required). Non-commercial weights (CC-BY-NC 4.0).",
        languages: &["Instrumental"],
        capabilities: &["instrumental", "fast"],
        estimated_disk_bytes: 2_258 * MIB,
        estimated_ram_bytes: 2_457 * MIB,
        featured: false,
        requires_tasks: &[],
        allow_patterns: &["model.safetensors", "*.json", "spiece.model", "README.md"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["text-to-audio", "music", "musicgen"],
        aliases: &[],
        github_url: Some("https://github.com/facebookresearch/audiocraft"),
    },
    CatalogModelEntry {
        repo_id: "lainlives/audio-separator-models",
        name: "Audio Separator",
        task_type: "stem",
        recommended_driver: "audio-separator",
        summary_vi: "Tách Vocal, Instrumental siêu sạch (BS-RoFormer SOTA) và tách 4-stem (HTDemucs: Vocals, Drums, Bass, Other) qua 1 driver PyPI gọn nhẹ (MIT).",
        summary_en: "SOTA BS-RoFormer 2-stem vocal/instrumental isolation plus 4-stem HTDemucs (Vocals, Drums, Bass, Other) in one PyPI driver (MIT).",
        languages: &["Multilingual"],
        capabilities: &["stem_2", "stem_4", "fast"],
        estimated_disk_bytes: 610 * MIB,
        estimated_ram_bytes: 2 * GIB,
        featured: true,
        requires_tasks: &[],
        allow_patterns: &["*model_bs_roformer_ep_317_sdr_12.9755*", "*htdemucs_ft*", "README.md"],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["audio-to-audio", "source-separation", "audio-separator"],
        aliases: &[],
        github_url: Some("https://github.com/nomadkaraoke/python-audio-separator"),
    },
    CatalogModelEntry {
        repo_id: "amphion/Vevo1.5",
        name: "Amphion Vevo 1.5",
        task_type: "svc",
        recommended_driver: "amphion-vevo",
        summary_vi: "Đổi giọng hát zero-shot từ thư viện Voices bằng Flow Matching (VevoSing), hỗ trợ chỉnh Pitch Shift ±12 bán cung. Trọng số phi thương mại (CC-BY-NC-ND-4.0).",
        summary_en: "Zero-shot Singing Voice Conversion via Flow Matching (VevoSing) using saved Voices with ±12 semitone pitch shift. Non-commercial weights (CC-BY-NC-ND-4.0).",
        languages: &["Multilingual"],
        capabilities: &["voice_cloning", "pitch_shift"],
        requires_tasks: &["stem"],
        estimated_disk_bytes: 2_798 * MIB,
        estimated_ram_bytes: 4_300 * MIB,
        featured: true,
        allow_patterns: &[
            "tokenizer/contentstyle_fvq16384_12.5hz/*",
            "acoustic_modeling/fm_emilia101k_singnet7k/*",
            "acoustic_modeling/Vocoder/*",
            "README.md",
        ],
        required_accelerators: &[],
        hide_if_accelerators: &[],
        excluded_os: &[],
        tags: &["audio-to-audio", "voice-conversion", "amphion"],
        aliases: &[],
        github_url: Some("https://github.com/open-mmlab/Amphion"),
    },
];

/// Single role + capability predicate for a feature bundle.
pub struct FeatureRequirement {
    pub task: &'static str,
    pub required_capabilities: &'static [&'static str],
}

/// Declarative capability bundle descriptor.
pub struct FeatureBundleSpec {
    pub id: &'static str,
    pub name_en: &'static str,
    pub name_vi: &'static str,
    pub requirements: &'static [FeatureRequirement],
}

pub const FEATURE_BUNDLES: &[FeatureBundleSpec] = &[
    FeatureBundleSpec {
        id: "music_core",
        name_en: "Music Studio Core",
        name_vi: "Tạo nhạc cơ bản (Create)",
        requirements: &[FeatureRequirement { task: "music", required_capabilities: &[] }],
    },
    FeatureBundleSpec {
        id: "music_cover",
        name_en: "Music Cover & Remix",
        name_vi: "Cover & Remix bài hát",
        requirements: &[FeatureRequirement {
            task: "music",
            required_capabilities: &["music_cover"],
        }],
    },
    FeatureBundleSpec {
        id: "music_repaint",
        name_en: "Music Section Repaint",
        name_vi: "Sửa từng đoạn (Repaint)",
        requirements: &[FeatureRequirement {
            task: "music",
            required_capabilities: &["music_repaint"],
        }],
    },
    FeatureBundleSpec {
        id: "music_stems",
        name_en: "Stem Separation",
        name_vi: "Tách Stems (Vocal / Beat)",
        requirements: &[FeatureRequirement { task: "stem", required_capabilities: &[] }],
    },
    FeatureBundleSpec {
        id: "music_voice_swap",
        name_en: "Singing Voice Swap",
        name_vi: "Đổi giọng hát (Voice Swap)",
        requirements: &[
            FeatureRequirement { task: "stem", required_capabilities: &[] },
            FeatureRequirement { task: "svc", required_capabilities: &[] },
        ],
    },
    FeatureBundleSpec {
        id: "music_pro_all",
        name_en: "Full Music Pro Pack",
        name_vi: "Trọn bộ Music Pro (3 gói)",
        requirements: &[
            FeatureRequirement {
                task: "music",
                required_capabilities: &["vocals", "music_cover", "music_repaint"],
            },
            FeatureRequirement { task: "stem", required_capabilities: &[] },
            FeatureRequirement { task: "svc", required_capabilities: &[] },
        ],
    },
];

/// Find a feature bundle definition by ID.
#[must_use]
pub fn find_bundle(bundle_id: &str) -> Option<&'static FeatureBundleSpec> {
    FEATURE_BUNDLES.iter().find(|b| b.id == bundle_id)
}

/// Find curated catalog entry by case-insensitive repo ID or alias.
#[must_use]
pub fn find_catalog_entry(repo_id: &str) -> Option<&'static CatalogModelEntry> {
    let key = repo_id.trim().to_ascii_lowercase();
    CURATED_CATALOG.iter().find(|entry| {
        entry.repo_id.eq_ignore_ascii_case(&key)
            || entry.aliases.iter().any(|a| a.eq_ignore_ascii_case(&key))
    })
}

const LIBRA_SAFETENSORS_PATTERNS: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "frontend/*",
    "model.safetensors",
    "codec.safetensors",
    "README.md",
    "LICENSE",
];
const LIBRA_ONNX_PATTERNS: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "frontend/*",
    "onnx/*",
    "README.md",
    "LICENSE",
];

fn hw_uses_libra_safetensors(hw: &HardwareProfile) -> bool {
    hw.accelerators
        .iter()
        .any(|a| a.eq_ignore_ascii_case("mlx") || a.eq_ignore_ascii_case("cuda"))
}

/// Resolve download `allow_patterns` tailored to the host hardware when a repo ships multi-backend weights.
#[must_use]
pub fn resolve_catalog_allow_patterns(repo_id: &str, hw: &HardwareProfile) -> &'static [&'static str] {
    if repo_id.trim().eq_ignore_ascii_case("Ekam/Libra-TTS") {
        return if hw_uses_libra_safetensors(hw) {
            LIBRA_SAFETENSORS_PATTERNS
        } else {
            LIBRA_ONNX_PATTERNS
        };
    }
    find_catalog_entry(repo_id).map_or(&[], |e| e.allow_patterns)
}

/// Resolve estimated download size in bytes tailored to the host hardware when a repo ships multi-backend weights.
#[must_use]
pub fn resolve_catalog_estimated_disk_bytes(entry: &CatalogModelEntry, hw: &HardwareProfile) -> u64 {
    if entry.repo_id.eq_ignore_ascii_case("Ekam/Libra-TTS") {
        return if hw_uses_libra_safetensors(hw) {
            954 * MIB
        } else {
            1_672 * MIB
        };
    }
    entry.estimated_disk_bytes
}

/// Return lowercase canonical repo ID and aliases for `repo_id`.
#[must_use]
pub fn repo_id_variants(repo_id: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let cleaned = repo_id.trim().to_ascii_lowercase();
    if !cleaned.is_empty() {
        set.insert(cleaned);
    }
    if let Some(entry) = find_catalog_entry(repo_id) {
        set.insert(entry.repo_id.to_ascii_lowercase());
        for alias in entry.aliases {
            set.insert(alias.to_ascii_lowercase());
        }
    }
    set
}

/// Build user-facing hardware summary JSON for the Models header.
#[must_use]
pub fn summarize_hardware(hw: &HardwareProfile) -> Value {
    let accels: HashSet<String> = hw.accelerators.iter().map(|a| a.to_ascii_lowercase()).collect();
    let os_lower = hw.os.to_ascii_lowercase();
    let os_label = match os_lower.as_str() {
        "darwin" => "macOS",
        "windows" => "Windows",
        "linux" => "Linux",
        other => other,
    };
    let (device_label, recommended_backends): (&str, Vec<&str>) = if accels.contains("mlx") {
        ("Apple Silicon", vec!["MLX", "GGUF", "ONNX"])
    } else if accels.contains("cuda") {
        ("NVIDIA CUDA", vec!["CUDA", "GGUF", "PyTorch"])
    } else if accels.contains("rocm") {
        ("AMD ROCm", vec!["ROCm", "GGUF", "PyTorch"])
    } else if hw.os.eq_ignore_ascii_case("darwin")
        && matches!(hw.arch.to_ascii_lowercase().as_str(), "x86_64" | "amd64")
    {
        ("Intel Mac (CPU)", vec!["GGUF", "ONNX", "CPU"])
    } else {
        ("CPU", vec!["GGUF", "ONNX"])
    };
    json!({
        "os": hw.os,
        "arch": hw.arch,
        "os_label": os_label,
        "device_label": device_label,
        "accelerators": hw.accelerators,
        "recommended_backends": recommended_backends,
        "total_ram_bytes": hw.total_ram_bytes,
        "available_ram_bytes": hw.available_ram_bytes,
        "vram_bytes": hw.vram_bytes,
    })
}

fn parse_param_count(lowered_repo: &str) -> Option<f64> {
    let bytes = lowered_repo.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || matches!(bytes[i - 1], b'-' | b'_' | b'/');
        if at_boundary && bytes[i].is_ascii_digit() {
            let start = i;
            let mut seen_dot = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !seen_dot)) {
                if bytes[i] == b'.' {
                    seen_dot = true;
                }
                i += 1;
            }
            let num_end = i;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'b' | b'm') {
                let next_ok = i + 1 == bytes.len() || matches!(bytes[i + 1], b'-' | b'_' | b'/');
                if next_ok
                    && let Ok(qty) = lowered_repo[start..num_end].parse::<f64>()
                {
                    let mult = if bytes[i] == b'b' { 1e9 } else { 1e6 };
                    return Some(qty * mult);
                }
            }
        }
        i += 1;
    }
    None
}

/// Estimate runtime RAM/VRAM footprint from disk size or repo ID/tags.
#[must_use]
pub fn estimate_ram_from_metadata(
    repo_id: &str,
    tags: &[String],
    estimated_disk_bytes: Option<u64>,
) -> u64 {
    if let Some(disk) = estimated_disk_bytes
        && disk > 0
    {
        return ((disk as f64) * 1.35) as u64 + 512 * MIB;
    }
    let lowered_repo = repo_id.to_ascii_lowercase();
    let joined_tags = tags
        .iter()
        .map(|t| t.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    let lowered = format!("{lowered_repo} {joined_tags}");

    let params_count = parse_param_count(&lowered_repo).or_else(|| {
        if lowered.contains("large-v3-turbo") || lowered.contains("large_v3_turbo") {
            Some(0.8e9)
        } else if lowered.contains("large") {
            Some(1.5e9)
        } else if lowered.contains("medium") {
            Some(0.77e9)
        } else if lowered.contains("small") {
            Some(0.24e9)
        } else if lowered.contains("base") {
            Some(0.08e9)
        } else if lowered.contains("tiny") {
            Some(0.04e9)
        } else {
            None
        }
    });
    let Some(params) = params_count else {
        return 2 * GIB;
    };
    let bytes_per_param = if ["q4", "4bit", "4-bit", "int4"].iter().any(|k| lowered.contains(k)) {
        0.7
    } else if ["q8", "8bit", "8-bit", "int8"].iter().any(|k| lowered.contains(k)) {
        1.2
    } else if ["fp16", "bf16"].iter().any(|k| lowered.contains(k)) {
        2.2
    } else {
        2.0
    };
    (params * bytes_per_param) as u64 + 512 * MIB
}

/// Return estimated runtime RAM/VRAM footprint for an installed or curated repo.
#[must_use]
pub fn get_model_estimated_ram_bytes(repo_id: &str, size_bytes: i64) -> u64 {
    if let Some(entry) = find_catalog_entry(repo_id) {
        return entry.estimated_ram_bytes;
    }
    let disk = (size_bytes > 0).then_some(size_bytes as u64);
    estimate_ram_from_metadata(repo_id, &[], disk)
}

fn is_mlx_repo(lowered_repo: &str, lowered_tags: &HashSet<String>) -> bool {
    lowered_tags.contains("mlx")
        || lowered_repo.starts_with("mlx-community/")
        || lowered_repo.contains("-mlx")
        || lowered_repo.contains("_mlx")
        || lowered_repo.contains("/mlx-")
}

fn device_budget_bytes(driver: &str, hw: &HardwareProfile) -> u64 {
    let accels: HashSet<String> = hw.accelerators.iter().map(|a| a.to_ascii_lowercase()).collect();
    if accels.contains("mlx") {
        return ((hw.total_ram_bytes as f64) * 0.68) as u64;
    }
    if (accels.contains("cuda") || accels.contains("rocm"))
        && let Some(vram) = hw.vram_bytes
        && vram > 0
    {
        if CPU_OFFLOADABLE_DRIVERS.contains(&driver) {
            let v = ((vram as f64) * 0.85) as u64;
            let r = ((hw.total_ram_bytes as f64) * 0.60) as u64;
            return v.max(r);
        }
        return ((vram as f64) * 0.90) as u64;
    }
    ((hw.total_ram_bytes as f64) * 0.60) as u64
}

fn incompatible(reason_code: &str, estimated_ram_bytes: u64, budget: u64) -> ModelCompatibility {
    ModelCompatibility {
        tier: "incompatible".to_string(),
        compatible: false,
        smooth: false,
        reason_code: reason_code.to_string(),
        estimated_ram_bytes,
        device_budget_bytes: budget,
    }
}

/// Evaluate hardware/OS/task compatibility tier for a Hugging Face model.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_compatibility(
    repo_id: &str,
    task_type: &str,
    pipeline_tag: Option<&str>,
    tags: &[String],
    driver: &str,
    estimated_ram_bytes: u64,
    hw: &HardwareProfile,
    required_accelerators: &[&str],
    excluded_os: &[&str],
) -> ModelCompatibility {
    let lowered_repo = repo_id.to_ascii_lowercase();
    let lowered_tags: HashSet<String> = tags.iter().map(|t| t.to_ascii_lowercase()).collect();
    let accels: HashSet<String> = hw.accelerators.iter().map(|a| a.to_ascii_lowercase()).collect();
    let budget = device_budget_bytes(driver, hw);

    if excluded_os.iter().any(|os| os.eq_ignore_ascii_case(&hw.os)) {
        return incompatible("unsupported_os", estimated_ram_bytes, budget);
    }
    if let Some(pt) = pipeline_tag
        && !AUDIO_PIPELINE_TAGS.contains(&pt)
    {
        return incompatible("non_audio_task", estimated_ram_bytes, budget);
    }
    if task_type == "unknown" && pipeline_tag.is_none() {
        return incompatible("non_audio_task", estimated_ram_bytes, budget);
    }
    if driver == "onnx-gguf" {
        return incompatible("unsupported_format", estimated_ram_bytes, budget);
    }
    let requires_mlx =
        required_accelerators.contains(&"mlx") || is_mlx_repo(&lowered_repo, &lowered_tags);
    if requires_mlx && !accels.contains("mlx") {
        return incompatible("requires_apple_silicon", estimated_ram_bytes, budget);
    }
    let requires_cuda = required_accelerators.contains(&"cuda")
        || CUDA_ONLY_KEYWORDS
            .iter()
            .any(|kw| lowered_repo.contains(kw) || lowered_tags.contains(*kw));
    if requires_cuda && !accels.contains("cuda") {
        return incompatible("requires_cuda_gpu", estimated_ram_bytes, budget);
    }
    if estimated_ram_bytes > budget {
        return ModelCompatibility {
            tier: "heavy".to_string(),
            compatible: true,
            smooth: false,
            reason_code: "heavy_ram".to_string(),
            estimated_ram_bytes,
            device_budget_bytes: budget,
        };
    }
    let (tier, reason) = if accels.contains("mlx")
        && (driver == "mlx-audio" || is_mlx_repo(&lowered_repo, &lowered_tags))
    {
        ("optimal", "mlx_apple_silicon")
    } else if (accels.contains("cuda") || accels.contains("rocm"))
        && GPU_ACCEL_DRIVERS.contains(&driver)
    {
        ("optimal", "gpu_accelerated")
    } else if (lowered_repo.contains("gguf")
        || lowered_repo.contains("onnx")
        || matches!(driver, "onnx-gguf" | "vieneu-tts" | "faster-whisper" | "zerotts" | "supertonic"))
        && estimated_ram_bytes <= 2_560 * MIB
    {
        ("optimal", "gguf_fast_cpu")
    } else {
        ("compatible", "compatible_device")
    };
    ModelCompatibility {
        tier: tier.to_string(),
        compatible: true,
        smooth: true,
        reason_code: reason.to_string(),
        estimated_ram_bytes,
        device_budget_bytes: budget,
    }
}

/// Default Hugging Face pipeline tag for a Voice Studio task type.
#[must_use]
pub fn pipeline_tag_for_task(task: &str) -> &'static str {
    match task {
        "tts" => "text-to-speech",
        "stt" => "automatic-speech-recognition",
        "music" => "text-to-audio",
        _ => "audio-to-audio",
    }
}

fn tier_rank(tier: &str) -> u8 {
    match tier {
        "optimal" => 0,
        "compatible" => 1,
        "heavy" => 2,
        _ => 3,
    }
}

/// Return the Native Rust runtime kind (`"onnx"`, `"gguf"`, or `"whisper"`) when the model
/// runs directly via a compiled `vs-worker-*` binary without Python.
#[must_use]
pub fn detect_native_runtime_hint(
    repo_id: &str,
    driver_id: &str,
    tags: &[String],
) -> Option<&'static str> {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    let has_tag = |needle: &str| tags.iter().any(|t| t.eq_ignore_ascii_case(needle));
    if driver == "kokoro"
        && (repo.contains("onnx")
            || repo.contains("paradee")
            || repo.contains("kitten-tts")
            || repo.contains("kittentts")
            || has_tag("onnx"))
    {
        Some("onnx")
    } else if driver == "zerotts" || driver == "supertonic" {
        Some("onnx")
    } else if repo_id.eq_ignore_ascii_case(VIENEU_V3_Q8_ID) {
        Some("gguf")
    } else if driver == "vieneu-tts"
        && (repo.contains("v3-turbo")
            || repo.contains("v3turbo")
            || repo.contains("v3-nano")
            || repo.contains("v3nano"))
    {
        Some("onnx")
    } else if driver == "vieneu-tts" && repo.contains("gguf") {
        Some("gguf")
    } else if driver == "faster-whisper"
        && (repo.contains("whisper.cpp") || repo.contains("ggml") || has_tag("ggml"))
    {
        Some("whisper")
    } else if driver == "tinyasr" || repo.contains("tinyasr") || has_tag("tinyasr") {
        Some("tinyasr")
    } else {
        None
    }
}

/// Canonical `(family_id, display_label)` grouping multi-variant model lines together.
#[must_use]
pub fn resolve_model_family(repo_id: &str, driver_id: &str) -> (&'static str, &'static str) {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    if repo.contains("vieneu") || driver.contains("vieneu") {
        ("vieneu", "VieNeu-TTS")
    } else if repo.contains("supertonic") || driver.contains("supertonic") {
        ("supertonic", "Supertonic")
    } else if repo.contains("zerotts") || driver.contains("zerotts") {
        ("zerotts", "ZeroTTS")
    } else if repo.contains("kitten-tts") || repo.contains("kittentts") {
        ("kittentts", "KittenTTS")
    } else if repo.contains("pocket-tts") || driver == "pocket-tts" {
        ("pocket-tts", "Pocket TTS")
    } else if repo.contains("kokoro") || repo.contains("paradee") || driver.contains("kokoro") {
        ("kokoro", "Kokoro")
    } else if repo.contains("chatterbox") || driver.contains("chatterbox") {
        ("chatterbox", "Chatterbox")
    } else if repo.contains("qwen3-tts")
        || repo.contains("qwen3_tts")
        || repo.contains("gwen-tts")
        || driver.contains("qwen3")
    {
        ("qwen3-tts", "Qwen3-TTS")
    } else if driver == "dia"
        || driver == "dia2"
        || repo.contains("nari-labs/dia")
        || repo.contains("/dia-")
        || repo.contains("/dia2-")
    {
        ("dia", "Dia & Dia2")
    } else if repo.contains("orpheus") || driver.contains("orpheus") {
        ("orpheus", "Orpheus")
    } else if repo.contains("fishaudio/")
        || repo.contains("fish-audio")
        || repo.contains("fish-speech")
        || repo.contains("openaudio")
        || repo.contains("drama-3")
        || driver == "fish-speech"
    {
        ("fish-audio", "Fish Audio")
    } else if repo.contains("audio8") || driver.contains("audio8") {
        ("audio8", "Audio8 TTS")
    } else if repo.contains("f5-tts") || driver == "f5-tts" {
        ("f5-tts", "F5-TTS")
    } else if repo.contains("xtts") || driver == "coqui-tts" {
        ("xtts", "XTTS")
    } else if repo.contains("omnivoice") || driver == "omnivoice" {
        ("omnivoice", "OmniVoice")
    } else if repo.contains("voxcpm") || driver == "voxcpm" {
        ("voxcpm", "VoxCPM")
    } else if repo.contains("luxtts") || driver == "luxtts" {
        ("luxtts", "LuxTTS")
    } else if repo.contains("cosyvoice") || driver == "cosyvoice" {
        ("cosyvoice", "CosyVoice")
    } else if repo.contains("moss-tts") || driver.starts_with("moss-tts") {
        ("moss-tts", "MOSS-TTS")
    } else if repo.contains("vibevoice") || driver.starts_with("vibevoice") {
        ("vibevoice", "VibeVoice")
    } else if repo.contains("libra-tts") || driver == "libra-tts" {
        ("libra-tts", "Libra-TTS")
    } else if repo.contains("tinyasr") || driver == "tinyasr" {
        ("tinyasr", "TinyASR")
    } else if repo.contains("whisper") || driver == "faster-whisper" {
        ("whisper", "Whisper")
    } else if repo.contains("ace-step") || driver == "ace-step" {
        ("ace-step", "ACE-Step")
    } else if repo.contains("heartmula") || driver == "heartmula" {
        ("heartmula", "HeartMuLa")
    } else if repo.contains("musicgen") {
        ("musicgen", "MusicGen")
    } else if repo.contains("audio-separator")
        || repo.contains("roformer")
        || repo.contains("demucs")
        || driver == "audio-separator"
    {
        ("audio-separator", "Audio Separator")
    } else if repo.contains("vevo") || driver == "amphion-vevo" {
        ("vevo", "Vevo")
    } else if repo.contains("cohere-transcribe") || repo.contains("cohere_asr") {
        ("cohere-transcribe", "Cohere Transcribe 2")
    } else {
        ("other", "Other")
    }
}

/// Return `(gated_repo_id, recommended_ungated_repo_id)` for catalog models requiring an HF token.
#[must_use]
pub fn catalog_gated_requirement(repo_id: &str) -> Option<(&'static str, Option<&'static str>)> {
    match repo_id.trim().to_ascii_lowercase().as_str() {
        "pnnbao-ump/vieneu-tts" | "pnnbao-ump/vieneu-tts-0.3b-q4-gguf" => Some((
            "neuphonic/neucodec-onnx-decoder-int8",
            Some("pnnbao-ump/VieNeu-TTS-v3-Turbo"),
        )),
        "g-group-ai-lab/g-omnivoice" => Some((
            "g-group-ai-lab/g-omnivoice",
            Some("splendor1811/omnivoice-vietnamese"),
        )),
        _ => None,
    }
}

/// Return `true` when a model supports inline emotion/sound tags or Emotion & Tone presets.
#[must_use]
pub fn catalog_entry_supports_emotions(repo_id: &str, driver_id: &str, task_type: &str) -> bool {
    let tags = crate::media::resolve_model_supported_tags(repo_id, driver_id, task_type, &[]);
    if !tags.sounds.is_empty() || !tags.delivery.is_empty() {
        return true;
    }
    let expr = crate::media::resolve_model_expression_support(repo_id, driver_id, task_type, false);
    expr.supports_emotion_tone
}

/// Filter and rank curated catalog entries compatible with host hardware.
#[must_use]
pub fn get_compatible_catalog(
    hw: &HardwareProfile,
    task: Option<&str>,
    smooth_only: bool,
) -> Vec<Value> {
    let accels: HashSet<String> = hw.accelerators.iter().map(|a| a.to_ascii_lowercase()).collect();
    let mut rows: Vec<(u8, u8, u8, u64, Value)> = Vec::new();

    for entry in CURATED_CATALOG {
        match task {
            Some("music_suite") => {
                if !matches!(entry.task_type, "music" | "stem" | "svc") {
                    continue;
                }
            }
            Some(t) if !t.is_empty() && entry.task_type != t => continue,
            _ => {}
        }
        if entry
            .hide_if_accelerators
            .iter()
            .any(|a| accels.contains(&a.to_ascii_lowercase()))
        {
            continue;
        }
        let tags_owned: Vec<String> = entry.tags.iter().map(|s| (*s).to_string()).collect();
        let compat = evaluate_compatibility(
            entry.repo_id,
            entry.task_type,
            Some(pipeline_tag_for_task(entry.task_type)),
            &tags_owned,
            entry.recommended_driver,
            entry.estimated_ram_bytes,
            hw,
            entry.required_accelerators,
            entry.excluded_os,
        );
        if !compat.compatible || (smooth_only && !compat.smooth) {
            continue;
        }
        let native_runtime =
            detect_native_runtime_hint(entry.repo_id, entry.recommended_driver, &tags_owned);
        let native_supported = native_runtime.is_some();
        let supports_emotions = catalog_entry_supports_emotions(
            entry.repo_id,
            entry.recommended_driver,
            entry.task_type,
        );
        let (model_family, model_family_label) =
            resolve_model_family(entry.repo_id, entry.recommended_driver);
        let gated_req = catalog_gated_requirement(entry.repo_id);
        let mut capabilities: Vec<&str> = entry.capabilities.to_vec();
        if supports_emotions && !capabilities.contains(&"emotions") {
            capabilities.push("emotions");
        }
        let native_rank = u8::from(!native_supported);
        let feat_rank = u8::from(!entry.featured);
        let t_rank = tier_rank(&compat.tier);
        rows.push((
            native_rank,
            feat_rank,
            t_rank,
            entry.estimated_ram_bytes,
            json!({
                "repo_id": entry.repo_id,
                "aliases": entry.aliases,
                "name": entry.name,
                "task_type": entry.task_type,
                "summary_vi": entry.summary_vi,
                "summary_en": entry.summary_en,
                "languages": entry.languages,
                "capabilities": capabilities,
                "requires_tasks": entry.requires_tasks,
                "recommended_driver": entry.recommended_driver,
                "estimated_disk_bytes": resolve_catalog_estimated_disk_bytes(entry, hw),
                "estimated_ram_bytes": entry.estimated_ram_bytes,
                "featured": entry.featured,
                "native_supported": native_supported,
                "native_runtime": native_runtime,
                "supports_emotions": supports_emotions,
                "requires_hf_token": gated_req.is_some(),
                "gated_repo_id": gated_req.map(|g| g.0),
                "recommended_ungated_repo_id": gated_req.and_then(|g| g.1),
                "model_family": model_family,
                "model_family_label": model_family_label,
                "github_url": entry.github_url,
                "compatibility": compat,
            }),
        ));
    }
    rows.sort_by_key(|(n, f, t, ram, _)| (*n, *f, *t, *ram));
    rows.into_iter().map(|(_, _, _, _, v)| v).collect()
}

/// Collect union of capability flags from catalog, driver manifest, and DB metadata JSON.
#[must_use]
pub fn get_model_capabilities(
    repo_id: &str,
    driver_id: &str,
    metadata_json: &str,
    driver_registry: &HashMap<String, DriverSpec>,
) -> HashSet<String> {
    let mut caps = HashSet::new();
    if let Some(entry) = find_catalog_entry(repo_id) {
        for cap in entry.capabilities {
            caps.insert((*cap).to_string());
        }
    }
    if let Some(spec) = driver_registry.get(driver_id) {
        if spec.manifest.capabilities.voice_cloning {
            caps.insert("voice_cloning".to_string());
        }
        if spec.manifest.capabilities.voice_design {
            caps.insert("voice_design".to_string());
        }
        if spec.manifest.capabilities.streaming {
            caps.insert("streaming".to_string());
        }
        let manifest_path = spec.root_dir.join("manifest.yaml");
        if let Ok(raw) = std::fs::read_to_string(manifest_path)
            && let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(&raw)
            && let Some(map) = doc.get("capabilities").and_then(serde_yaml::Value::as_mapping)
        {
            for (k, v) in map {
                if v.as_bool() == Some(true)
                    && let Some(name) = k.as_str()
                {
                    caps.insert(name.to_string());
                }
            }
        }
    }
    if let Ok(meta) = serde_json::from_str::<Value>(metadata_json) {
        match meta.get("capabilities") {
            Some(Value::Object(map)) => {
                for (k, v) in map {
                    if v.as_bool() == Some(true) {
                        caps.insert(k.clone());
                    }
                }
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        caps.insert(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    caps
}

/// Return ordered companion task requirements for a model or driver.
#[must_use]
pub fn get_model_requires_tasks(repo_id: &str, _driver_id: &str) -> Vec<String> {
    let mut tasks = Vec::new();
    if let Some(entry) = find_catalog_entry(repo_id) {
        for t in entry.requires_tasks {
            tasks.push((*t).to_string());
        }
    }
    tasks
}

fn model_satisfies(
    model: &ModelRow,
    task: &str,
    required_capabilities: &[&str],
    registry: &HashMap<String, DriverSpec>,
) -> bool {
    if model.task_type != task {
        return false;
    }
    if required_capabilities.is_empty() {
        return true;
    }
    let caps =
        get_model_capabilities(&model.hf_repo_id, &model.driver_id, &model.metadata_json, registry);
    required_capabilities.iter().all(|c| caps.contains(*c))
}

fn catalog_candidates_for_req(hw: &HardwareProfile, req: &FeatureRequirement) -> Vec<Value> {
    let candidates = get_compatible_catalog(hw, Some(req.task), false);
    if req.required_capabilities.is_empty() {
        return candidates;
    }
    let matching: Vec<Value> = candidates
        .iter()
        .filter(|item| {
            let caps: HashSet<&str> = item
                .get("capabilities")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            req.required_capabilities.iter().all(|c| caps.contains(*c))
        })
        .cloned()
        .collect();
    if matching.is_empty() {
        candidates
    } else {
        matching
    }
}

/// Evaluate readiness of every multi-model feature bundle against installed models.
#[must_use]
pub fn resolve_feature_readiness(
    hw: &HardwareProfile,
    installed: &[ModelRow],
    registry: &HashMap<String, DriverSpec>,
) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    for spec in FEATURE_BUNDLES {
        let mut missing_reqs = Vec::new();
        let mut seen_defaults = HashSet::new();
        let mut total_missing_bytes = 0_u64;

        for req in spec.requirements {
            let satisfied = installed
                .iter()
                .any(|m| model_satisfies(m, req.task, req.required_capabilities, registry));
            if satisfied {
                continue;
            }
            let candidates = catalog_candidates_for_req(hw, req);
            let default_item = candidates.first();
            let default_repo = default_item
                .and_then(|c| c.get("repo_id").and_then(Value::as_str))
                .map(str::to_string);
            if let (Some(item), Some(repo)) = (default_item, default_repo.as_ref())
                && seen_defaults.insert(repo.to_ascii_lowercase())
            {
                total_missing_bytes += item
                    .get("estimated_disk_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            let compact_candidates: Vec<Value> = candidates
                .iter()
                .map(|c| {
                    json!({
                        "repo_id": c["repo_id"],
                        "name": c["name"],
                        "estimated_disk_bytes": c["estimated_disk_bytes"],
                        "estimated_ram_bytes": c["estimated_ram_bytes"],
                        "capabilities": c["capabilities"],
                        "tier": c["compatibility"]["tier"],
                        "recommended_driver": c["recommended_driver"],
                        "native_supported": c["native_supported"],
                    })
                })
                .collect();
            missing_reqs.push(json!({
                "task": req.task,
                "required_capabilities": req.required_capabilities,
                "default_repo_id": default_repo,
                "candidates": compact_candidates,
            }));
        }

        out.insert(
            spec.id.to_string(),
            json!({
                "id": spec.id,
                "name_en": spec.name_en,
                "name_vi": spec.name_vi,
                "ready": missing_reqs.is_empty(),
                "missing_requirements": missing_reqs,
                "total_missing_bytes": total_missing_bytes,
            }),
        );
    }
    out
}

/// Build dependency-first deduplicated install plan excluding already-installed models.
pub fn resolve_install_plan(
    hw: &HardwareProfile,
    installed: &[ModelRow],
    registry: &HashMap<String, DriverSpec>,
    bundle_id: Option<&str>,
    repo_ids: &[String],
    overrides: &HashMap<String, String>,
    include_dependencies: bool,
) -> Result<Vec<Value>, AppError> {
    let installed_repos: HashSet<String> = installed
        .iter()
        .map(|m| m.hf_repo_id.to_ascii_lowercase())
        .collect();
    let mut seeds = Vec::new();
    if let Some(bid) = bundle_id.filter(|s| !s.is_empty()) {
        let spec = find_bundle(bid)
            .ok_or_else(|| AppError::BadRequest(format!("Unknown feature bundle: {bid}")))?;
        for req in spec.requirements {
            if installed
                .iter()
                .any(|m| model_satisfies(m, req.task, req.required_capabilities, registry))
            {
                continue;
            }
            let chosen = if let Some(ov) = overrides.get(req.task).filter(|s| !s.trim().is_empty()) {
                ov.trim().to_string()
            } else {
                let cands = catalog_candidates_for_req(hw, req);
                cands
                    .first()
                    .and_then(|c| c.get("repo_id").and_then(Value::as_str))
                    .map(str::to_string)
                    .ok_or_else(|| {
                        AppError::BadRequest(format!(
                            "No compatible catalog model found for task '{}'",
                            req.task
                        ))
                    })?
            };
            seeds.push(chosen);
        }
    }
    for r in repo_ids {
        let cleaned = r.trim();
        if !cleaned.is_empty() {
            seeds.push(cleaned.to_string());
        }
    }

    let mut ordered = Vec::new();
    let mut visited = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn visit(
        repo_id: &str,
        stack: &mut HashSet<String>,
        visited: &mut HashSet<String>,
        ordered: &mut Vec<Value>,
        hw: &HardwareProfile,
        installed: &[ModelRow],
        installed_repos: &HashSet<String>,
        registry: &HashMap<String, DriverSpec>,
        overrides: &HashMap<String, String>,
        include_dependencies: bool,
    ) {
        let key = repo_id.to_ascii_lowercase();
        if visited.contains(&key) || stack.contains(&key) {
            return;
        }
        let entry = find_catalog_entry(repo_id);
        if include_dependencies
            && let Some(ent) = entry
        {
            stack.insert(key.clone());
            for req_task in get_model_requires_tasks(ent.repo_id, ent.recommended_driver) {
                if installed
                    .iter()
                    .any(|m| model_satisfies(m, &req_task, &[], registry))
                {
                    continue;
                }
                let dep_repo = overrides
                    .get(&req_task)
                    .filter(|s| !s.trim().is_empty())
                    .cloned()
                    .or_else(|| {
                        get_compatible_catalog(hw, Some(&req_task), false)
                            .first()
                            .and_then(|c| c.get("repo_id").and_then(Value::as_str))
                            .map(str::to_string)
                    });
                if let Some(dep) = dep_repo {
                    visit(
                        &dep,
                        stack,
                        visited,
                        ordered,
                        hw,
                        installed,
                        installed_repos,
                        registry,
                        overrides,
                        include_dependencies,
                    );
                }
            }
            stack.remove(&key);
        }
        visited.insert(key.clone());
        if installed_repos.contains(&key) {
            return;
        }
        let (canonical, name, task_type, disk) = match entry {
            Some(ent) => (ent.repo_id, ent.name, ent.task_type, ent.estimated_disk_bytes),
            None => (
                repo_id,
                repo_id.rsplit('/').next().unwrap_or(repo_id),
                "unknown",
                0,
            ),
        };
        ordered.push(json!({
            "repo_id": canonical,
            "name": name,
            "task_type": task_type,
            "estimated_disk_bytes": disk,
        }));
    }

    let mut stack = HashSet::new();
    for seed in seeds {
        visit(
            &seed,
            &mut stack,
            &mut visited,
            &mut ordered,
            hw,
            installed,
            &installed_repos,
            registry,
            overrides,
            include_dependencies,
        );
    }
    Ok(ordered)
}

/// Compute installed models and bundles that would break if `target` is removed.
#[must_use]
pub fn compute_model_dependents(
    target: &ModelRow,
    all_installed: &[ModelRow],
    registry: &HashMap<String, DriverSpec>,
) -> Value {
    let remaining: Vec<&ModelRow> = all_installed.iter().filter(|m| m.id != target.id).collect();
    let mut dep_models = Vec::new();
    for m in &remaining {
        for req_task in get_model_requires_tasks(&m.hf_repo_id, &m.driver_id) {
            let was_ok = all_installed
                .iter()
                .any(|x| model_satisfies(x, &req_task, &[], registry));
            let still_ok = remaining
                .iter()
                .any(|x| model_satisfies(x, &req_task, &[], registry));
            if was_ok && !still_ok {
                dep_models.push(m.hf_repo_id.clone());
                break;
            }
        }
    }
    let mut dep_features = Vec::new();
    for spec in FEATURE_BUNDLES {
        if spec.id == "music_pro_all" {
            continue;
        }
        let was_ready = spec.requirements.iter().all(|r| {
            all_installed
                .iter()
                .any(|x| model_satisfies(x, r.task, r.required_capabilities, registry))
        });
        let still_ready = spec.requirements.iter().all(|r| {
            remaining
                .iter()
                .any(|x| model_satisfies(x, r.task, r.required_capabilities, registry))
        });
        if was_ready && !still_ready {
            dep_features.push(spec.id.to_string());
        }
    }
    json!({ "models": dep_models, "features": dep_features })
}

#[cfg(test)]
mod tests {
    use super::{
        VIENEU_V3_Q8_ID, hf_source_repo,
        catalog_entry_supports_emotions, detect_native_runtime_hint, evaluate_compatibility,
        get_compatible_catalog, resolve_catalog_allow_patterns, resolve_model_family,
    };
    use crate::hardware::HardwareProfile;

    #[test]
    fn evaluate_compatibility_blocks_generic_onnx_gguf_driver() {
        let hw = HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cuda".to_string(), "cpu".to_string()],
            preferred_device: "cuda".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            vram_bytes: Some(12 * 1024 * 1024 * 1024),
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let compat = evaluate_compatibility(
            "cstr/qwen3-tts-1.7b-voicedesign-GGUF",
            "tts",
            Some("text-to-speech"),
            &["gguf".to_string()],
            "onnx-gguf",
            2 * 1024 * 1024 * 1024,
            &hw,
            &[],
            &[],
        );
        assert!(!compat.compatible);
        assert_eq!(compat.reason_code, "unsupported_format");
    }

    #[test]
    fn libra_tts_selects_allow_patterns_by_hardware_and_supports_emotions() {
        let mlx_hw = HardwareProfile {
            os: "macos".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mps".to_string(), "mlx".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 10 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let cuda_hw = HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cuda".to_string(), "cpu".to_string()],
            preferred_device: "cuda".to_string(),
            ..mlx_hw.clone()
        };
        let cpu_hw = HardwareProfile {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cpu".to_string()],
            preferred_device: "cpu".to_string(),
            ..mlx_hw.clone()
        };

        assert!(
            resolve_catalog_allow_patterns("Ekam/Libra-TTS", &mlx_hw)
                .contains(&"model.safetensors")
        );
        assert!(
            resolve_catalog_allow_patterns("Ekam/Libra-TTS", &cuda_hw)
                .contains(&"model.safetensors")
        );
        assert!(resolve_catalog_allow_patterns("Ekam/Libra-TTS", &cpu_hw).contains(&"onnx/*"));
        assert!(catalog_entry_supports_emotions("Ekam/Libra-TTS", "libra-tts", "tts"));
        assert_eq!(
            resolve_model_family("Ekam/Libra-TTS", "libra-tts"),
            ("libra-tts", "Libra-TTS")
        );
    }

    #[test]
    fn detects_native_runtime_hint_accurately() {
        let onnx_tags = vec!["text-to-speech".to_string(), "onnx".to_string()];
        let ggml_tags = vec!["automatic-speech-recognition".to_string(), "ggml".to_string()];
        let plain_tags = vec!["text-to-speech".to_string()];

        assert_eq!(
            detect_native_runtime_hint("onnx-community/Kokoro-82M-v1.0-ONNX", "kokoro", &onnx_tags),
            Some("onnx")
        );
        assert_eq!(
            detect_native_runtime_hint("sahilmahendrakar/Paradee-8M-v1.3", "kokoro", &[]),
            Some("onnx")
        );
        assert_eq!(
            resolve_model_family("sahilmahendrakar/Paradee-8M-v1.3", "kokoro"),
            ("kokoro", "Kokoro")
        );
        assert_eq!(
            detect_native_runtime_hint("zeroweight-ai/ZeroTTS", "zerotts", &onnx_tags),
            Some("onnx")
        );
        assert_eq!(
            detect_native_runtime_hint("Supertone/supertonic-3", "supertonic", &onnx_tags),
            Some("onnx")
        );
        assert_eq!(
            detect_native_runtime_hint("pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf", "vieneu-tts", &plain_tags),
            Some("gguf")
        );
        assert_eq!(
            detect_native_runtime_hint("ggerganov/whisper.cpp", "faster-whisper", &ggml_tags),
            Some("whisper")
        );
        assert_eq!(
            detect_native_runtime_hint("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts", &plain_tags),
            Some("onnx")
        );
        assert_eq!(
            detect_native_runtime_hint(VIENEU_V3_Q8_ID, "vieneu-tts", &plain_tags),
            Some("gguf")
        );
        assert_eq!(
            detect_native_runtime_hint("hexgrad/Kokoro-82M", "kokoro", &plain_tags),
            None
        );
        assert_eq!(
            detect_native_runtime_hint("k2-fsa/OmniVoice", "omnivoice", &plain_tags),
            None
        );
        assert_eq!(
            detect_native_runtime_hint("Systran/faster-whisper-small", "faster-whisper", &[]),
            None
        );
    }

    #[test]
    fn q8_build_installs_from_the_onnx_repository_without_its_weights() {
        use crate::hf::downloader::is_allowed_file;

        let onnx = super::find_catalog_entry("pnnbao-ump/VieNeu-TTS-v3-Turbo").unwrap();
        let q8 = super::find_catalog_entry(VIENEU_V3_Q8_ID).unwrap();
        assert_eq!(hf_source_repo(VIENEU_V3_Q8_ID), onnx.repo_id);
        assert_eq!(hf_source_repo(onnx.repo_id), onnx.repo_id);
        assert_eq!(hf_source_repo("TelegramMessenger/TinyASR#full"), "TelegramMessenger/TinyASR");

        let gguf = "gguf/vieneu-v3-turbo-q8_0.gguf";
        assert!(is_allowed_file(gguf, q8.allow_patterns));
        assert!(!is_allowed_file(gguf, onnx.allow_patterns));
        assert!(!is_allowed_file("onnx_update/vieneu_prefill.onnx", q8.allow_patterns));
    }

    #[test]
    fn compatible_catalog_marks_and_prioritizes_native_models() {
        let hw = HardwareProfile {
            os: "macos".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mps".to_string(), "mlx".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec![
                "mlx-audio".to_string(),
                "onnxruntime".to_string(),
                "llama-cpp".to_string(),
                "transformers".to_string(),
            ],
            total_ram_bytes: 24 * 1024 * 1024 * 1024,
            available_ram_bytes: 16 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let items = get_compatible_catalog(&hw, None, false);
        assert!(!items.is_empty());
        assert_eq!(items[0]["native_supported"], true);
        let first_non_native = items
            .iter()
            .position(|it| it["native_supported"] == false)
            .unwrap();
        assert!(
            items[..first_non_native]
                .iter()
                .all(|it| it["native_supported"] == true)
        );
        assert!(
            items[first_non_native..]
                .iter()
                .all(|it| it["native_supported"] == false)
        );
    }

    #[test]
    fn chatterbox_variants_filter_duplicates_and_route_properly() {
        use super::{MIB, find_catalog_entry};
        use crate::hf::downloader::is_allowed_file;

        let cb = find_catalog_entry("ResembleAI/chatterbox").expect("chatterbox in catalog");
        assert!(!cb.allow_patterns.is_empty());
        assert!(is_allowed_file("t3_mtl23ls_v2.safetensors", cb.allow_patterns));
        assert!(is_allowed_file("s3gen.pt", cb.allow_patterns));
        assert!(is_allowed_file("ve.pt", cb.allow_patterns));
        assert!(!is_allowed_file("s3gen.safetensors", cb.allow_patterns));
        assert!(!is_allowed_file("t3_cfg.pt", cb.allow_patterns));
        assert!(!is_allowed_file("t3_mtl23ls_v3.safetensors", cb.allow_patterns));

        let onnx =
            find_catalog_entry("ResembleAI/chatterbox-turbo-ONNX").expect("onnx variant");
        assert_eq!(onnx.recommended_driver, "chatterbox-onnx");
        assert!(is_allowed_file("onnx/language_model_quantized.onnx_data", onnx.allow_patterns));
        assert!(!is_allowed_file("onnx/language_model_q4.onnx_data", onnx.allow_patterns));
        assert!(!is_allowed_file("onnx/language_model.onnx_data", onnx.allow_patterns));
        assert!(!is_allowed_file("onnx/language_model_fp16.onnx_data", onnx.allow_patterns));

        let flash = find_catalog_entry("ResembleAI/chatterbox-flash").expect("flash variant");
        assert_eq!(flash.recommended_driver, "chatterbox-flash");
        assert_eq!(flash.estimated_disk_bytes, 3_052 * MIB);
    }

    #[test]
    fn emotion_support_and_model_family_grouping_are_accurate() {
        use super::{catalog_entry_supports_emotions, resolve_model_family};

        for (repo, driver) in [
            ("ResembleAI/chatterbox-turbo", "chatterbox"),
            ("ResembleAI/chatterbox", "chatterbox"),
            ("Supertone/supertonic-3", "supertonic"),
            ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts"),
            ("fishaudio/s2-pro", "fish-speech"),
            ("unsloth/orpheus-3b-0.1-ft-GGUF", "orpheus-tts"),
            ("nari-labs/Dia-1.6B-0626", "dia"),
            ("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts"),
        ] {
            assert!(
                catalog_entry_supports_emotions(repo, driver, "tts"),
                "expected emotions support for {repo}"
            );
        }

        assert!(!catalog_entry_supports_emotions(
            "onnx-community/Kokoro-82M-v1.0-ONNX",
            "kokoro",
            "tts"
        ));
        assert!(!catalog_entry_supports_emotions(
            "YatharthS/LuxTTS",
            "luxtts",
            "tts"
        ));
        assert!(!catalog_entry_supports_emotions(
            "ggerganov/whisper.cpp",
            "faster-whisper",
            "stt"
        ));

        assert_eq!(
            resolve_model_family("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "qwen3-tts").0,
            resolve_model_family("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "qwen3-tts").0
        );
        assert_eq!(
            resolve_model_family("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts").0,
            resolve_model_family("pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf", "vieneu-tts").0
        );
        assert_eq!(
            resolve_model_family("ResembleAI/chatterbox", "chatterbox").0,
            resolve_model_family("ResembleAI/chatterbox-turbo-ONNX", "chatterbox-onnx").0
        );
        assert_eq!(
            resolve_model_family("nari-labs/Dia-1.6B-0626", "dia").0,
            resolve_model_family("nari-labs/Dia2-2B", "dia2").0
        );
        assert_eq!(
            resolve_model_family("fishaudio/s2-pro", "fish-speech").0,
            resolve_model_family("mlx-community/fish-audio-s2-pro-8bit", "mlx-audio").0
        );
        assert!(catalog_entry_supports_emotions(
            "mlx-community/fish-audio-drama-3-4bit",
            "mlx-audio",
            "tts"
        ));
        assert_eq!(
            resolve_model_family("mlx-community/fish-audio-drama-3-4bit", "mlx-audio"),
            ("fish-audio", "Fish Audio")
        );
        assert_eq!(
            resolve_model_family("ggerganov/whisper.cpp", "faster-whisper").0,
            resolve_model_family("openai/whisper-large-v3-turbo", "transformers").0
        );
        assert_eq!(
            resolve_model_family("OpenMOSS-Team/MOSS-TTS-Nano", "moss-tts-nano").0,
            resolve_model_family("mlx-community/MOSS-TTS-Local-Transformer-v1.5-4bit", "mlx-audio").0
        );
        assert_eq!(
            resolve_model_family("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", "moss-tts").0,
            "moss-tts"
        );
        assert_eq!(
            resolve_model_family("microsoft/VibeVoice-Realtime-0.5B", "vibevoice-tts").0,
            resolve_model_family("mlx-community/VibeVoice-ASR-4bit", "mlx-audio").0
        );
        assert_eq!(
            resolve_model_family("microsoft/VibeVoice-ASR-HF", "vibevoice-asr").0,
            "vibevoice"
        );
    }

    #[test]
    fn catalog_gated_requirement_identifies_legacy_vieneu_and_g_omnivoice() {
        use super::catalog_gated_requirement;
        assert_eq!(
            catalog_gated_requirement("pnnbao-ump/VieNeu-TTS"),
            Some((
                "neuphonic/neucodec-onnx-decoder-int8",
                Some("pnnbao-ump/VieNeu-TTS-v3-Turbo"),
            ))
        );
        assert_eq!(
            catalog_gated_requirement("pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"),
            Some((
                "neuphonic/neucodec-onnx-decoder-int8",
                Some("pnnbao-ump/VieNeu-TTS-v3-Turbo"),
            ))
        );
        assert_eq!(
            catalog_gated_requirement("g-group-ai-lab/g-omnivoice"),
            Some((
                "g-group-ai-lab/g-omnivoice",
                Some("splendor1811/omnivoice-vietnamese"),
            ))
        );
        assert_eq!(catalog_gated_requirement("pnnbao-ump/VieNeu-TTS-v3-Turbo"), None);
    }

    #[test]
    fn tinyasr_core_and_full_variants_have_distinct_patterns_and_native_hint() {
        use super::{
            detect_native_runtime_hint, find_catalog_entry, resolve_model_family,
        };
        use crate::hf::downloader::is_allowed_file;

        let core = find_catalog_entry("TelegramMessenger/TinyASR").expect("core entry");
        let full = find_catalog_entry("TelegramMessenger/TinyASR#full").expect("full entry");

        assert_eq!(resolve_model_family(core.repo_id, core.recommended_driver).0, "tinyasr");
        assert_eq!(resolve_model_family(full.repo_id, full.recommended_driver).0, "tinyasr");
        assert_eq!(
            detect_native_runtime_hint(core.repo_id, core.recommended_driver, &[]),
            Some("tinyasr")
        );
        assert_eq!(
            detect_native_runtime_hint(full.repo_id, full.recommended_driver, &[]),
            Some("tinyasr")
        );

        assert!(is_allowed_file("models/vi.tzf.gz", core.allow_patterns));
        assert!(!is_allowed_file("models/am.tzf.gz", core.allow_patterns));
        assert!(is_allowed_file("models/am.tzf.gz", full.allow_patterns));
        assert!(!is_allowed_file("checkpoints/float32/model.safetensors", core.allow_patterns));
        assert!(!is_allowed_file("checkpoints/float32/model.safetensors", full.allow_patterns));
    }

    #[test]
    fn cohere_transcribe_v2_family_hardware_visibility_and_patterns() {
        use super::{find_catalog_entry, get_compatible_catalog, resolve_model_family};
        use crate::hf::downloader::is_allowed_file;

        let mlx_hw = HardwareProfile {
            os: "darwin".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mlx".to_string(), "mps".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let win_hw = HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cuda".to_string(), "cpu".to_string()],
            preferred_device: "cuda".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            vram_bytes: Some(8 * 1024 * 1024 * 1024),
            cuda_compute_cap: Some((8, 6)),
            recommended_slot_mode: "dual".to_string(),
        };

        let repos = [
            "mlx-community/cohere-transcribe-2.0-nano-8bit",
            "mlx-community/cohere-transcribe-2.0-8bit",
            "CohereLabs/cohere-transcribe-2.0-nano",
            "CohereLabs/cohere-transcribe-2.0",
        ];
        for repo in repos {
            let entry = find_catalog_entry(repo).expect("catalog entry should exist");
            assert_eq!(entry.task_type, "stt");
            assert_eq!(
                resolve_model_family(entry.repo_id, entry.recommended_driver),
                ("cohere-transcribe", "Cohere Transcribe 2")
            );
        }

        let mlx_visible: Vec<String> = get_compatible_catalog(&mlx_hw, Some("stt"), false)
            .into_iter()
            .filter_map(|v| v.get("repo_id").and_then(serde_json::Value::as_str).map(str::to_string))
            .filter(|id| repos.contains(&id.as_str()))
            .collect();
        assert_eq!(mlx_visible.len(), 2);
        assert!(mlx_visible.contains(&"mlx-community/cohere-transcribe-2.0-nano-8bit".to_string()));
        assert!(mlx_visible.contains(&"mlx-community/cohere-transcribe-2.0-8bit".to_string()));

        let win_visible: Vec<String> = get_compatible_catalog(&win_hw, Some("stt"), false)
            .into_iter()
            .filter_map(|v| v.get("repo_id").and_then(serde_json::Value::as_str).map(str::to_string))
            .filter(|id| repos.contains(&id.as_str()))
            .collect();
        assert_eq!(win_visible.len(), 2);
        assert!(win_visible.contains(&"CohereLabs/cohere-transcribe-2.0-nano".to_string()));
        assert!(win_visible.contains(&"CohereLabs/cohere-transcribe-2.0".to_string()));

        for repo in [
            "CohereLabs/cohere-transcribe-2.0-nano",
            "CohereLabs/cohere-transcribe-2.0",
        ] {
            let entry = find_catalog_entry(repo).expect("official entry");
            assert!(is_allowed_file("model.safetensors", entry.allow_patterns));
            assert!(is_allowed_file("config.json", entry.allow_patterns));
            assert!(is_allowed_file("alignment_tokenizer/tokenizer.json", entry.allow_patterns));
            assert!(!is_allowed_file("tests/audio/en.wav", entry.allow_patterns));
            assert!(!is_allowed_file("assets/benchmark.png", entry.allow_patterns));
        }
    }
}
