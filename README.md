<div align="center">
  <img src="apps/desktop/public/brand/app-icon.svg" width="88" height="88" alt="Voice Studio Pro Max logo" />
  <h1>Voice Studio Pro Max</h1>
  <p>
    <strong>The Open-Source, Local-First Alternative to ElevenLabs</strong><br />
    Clone voices, design personas from text, dub videos, produce chaptered audiobooks, transcribe 2+ hour media, and run any Hugging Face voice model privately on your own hardware — with an OpenAI-compatible REST API and native MCP server built in.
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4f5ee8?style=flat-square" alt="Apache 2.0 License" /></a>
    <img src="https://img.shields.io/badge/Platform-macOS_%7C_Windows_%7C_Linux-181c26?style=flat-square" alt="Platforms" />
    <img src="https://img.shields.io/badge/Desktop-Tauri_v2_+_Rust-f97316?style=flat-square" alt="Tauri v2 + Rust" />
    <img src="https://img.shields.io/badge/Engine-Rust_+_Native_Workers_+_uv-10b981?style=flat-square" alt="Rust Engine + Native Workers + uv" />
    <img src="https://img.shields.io/badge/API-OpenAI_Compatible_+_MCP-6366f1?style=flat-square" alt="OpenAI API & MCP" />
    <img src="https://img.shields.io/badge/Languages-600%2B_TTS_%7C_99_STT-0891b2?style=flat-square" alt="600+ TTS and 99 STT Languages" />
    <a href="https://t.me/+cnKrptqQetg1NTY1"><img src="https://img.shields.io/badge/Telegram-Support_Group-26A5E4?style=flat-square&logo=telegram&logoColor=white" alt="Telegram Support Group" /></a>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest"><img src="https://img.shields.io/github/v/release/nasa8x/voice-studio?style=flat-square&color=0ea5e9" alt="Latest Release" /></a>
  </p>

  <p>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest">
      <img src="https://img.shields.io/badge/Download_Latest_Installer-macOS_%C2%B7_Windows_%C2%B7_Linux-4f5ee8?style=for-the-badge&logo=github&logoColor=white" alt="Download Latest Installer" />
    </a>
  </p>
  <p>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest"><img src="https://img.shields.io/badge/macOS-Apple_Silicon_%26_Intel_(.dmg)-181c26?style=flat-square&logo=apple&logoColor=white" alt="Download for macOS" /></a>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest"><img src="https://img.shields.io/badge/Windows-x64_(.exe)-0078D4?style=flat-square&logo=windows&logoColor=white" alt="Download for Windows" /></a>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest"><img src="https://img.shields.io/badge/Linux-.AppImage_%2F_.deb-FCC624?style=flat-square&logo=linux&logoColor=181c26" alt="Download for Linux" /></a>
  </p>

  <p>
    <a href="https://github.com/nasa8x/voice-studio/releases/latest">Download</a> •
    <a href="#key-highlights--practical-benefits">Highlights</a> •
    <a href="#supported-ai-models--hardware">Models (65+)</a> •
    <a href="#why-voice-studio-pro-max">Why Voice Studio</a> •
    <a href="#feature-showcase">Features</a> •
    <a href="#installation--quick-start">Installation</a> •
    <a href="#user-guides">User Guides</a> •
    <a href="#openai-api--mcp-integration">API & MCP</a> •
    <a href="#architecture">Architecture</a> •
    <a href="#custom-adapter-sdk">Adapter SDK</a> •
    <a href="#license">License</a>
  </p>

  <p>
    <img src="docs/screenshots/hero-studio-dark.png" alt="Voice Studio Pro Max — Dark Mode" width="49%" />
    <img src="docs/screenshots/hero-studio-light.png" alt="Voice Studio Pro Max — Light Mode" width="49%" />
  </p>
</div>

> **Unofficial fork:** This is a modified version of [nasa8x/voice-studio](https://github.com/nasa8x/voice-studio) by NASA NGUYEN, based on version 1.1.4. It is not affiliated with or endorsed by the original author. It adds a browser build, Docker images, a server mode, and streaming speech output. See [`NOTICE`](./NOTICE).

---

## Key Highlights & Practical Benefits

- **71 Curated One-Click Models (12 Native Rust) + Any Hugging Face Model:** Ready-to-install catalog spanning **53 TTS**, **13 STT**, **3 Music**, **1 Stem Separation**, and **1 Voice Conversion** across **34 drivers**. Twelve core models (*VieNeu-TTS v3 Turbo, v3 Turbo Q8 & 0.3B Q4 GGUF, Supertonic 3, ZeroTTS, Kokoro 82M ONNX, KittenTTS v0.8 Nano & Mini, Paradee-8M v1.3, TinyASR Core & Full, Whisper.cpp*) run on compiled **Native Rust workers** — zero Python/PyTorch setup and near-instant load even on CPU-only machines.
- **215+ Built-In Preset Voices:** Instant multilingual and 3-region Vietnamese voices out of the box — **XTTS-v2 (58)**, **Kokoro 82M (54)**, **VibeVoice Realtime (21)**, **Kyutai Pocket TTS (14)**, **Supertonic 3 (10)**, **viXTTS (10)**, **Qwen3 CustomVoice (9)**, **KittenTTS (8)**, **Paradee-8M (8)**, **Libra-TTS (8)**, **Orpheus 3B (8)**, plus **VieNeu-TTS** and **ZeroTTS** regional Vietnamese presets.
- **600+ Speech Languages (TTS, STT & Lyrics):** Synthesize speech in **600+ languages** via *OmniVoice 0.6B*, **80+ languages** via *Fish Audio (Drama 3 / S2 Pro)*, **31 languages** natively via *Supertonic 3 ONNX* and *MOSS-TTS v1.5*, **30 languages** via *VoxCPM2*, **23 languages** via *Chatterbox Multilingual* & *Audio8 TTS*, and **16–20 languages** via *Libra-TTS*, *XTTS-v2*, and *MOSS-TTS Nano*, plus dedicated Vietnamese models (*VieNeu-TTS*, *ZeroTTS*, *OmniVoice Vietnamese*, *Gwen-TTS*, *F5-TTS ViVoice*, *viXTTS*). Transcribe **99 languages** with *Whisper* (**50+** with *VibeVoice-ASR*) and generate lyrics-driven songs in **50+ languages** with *ACE-Step 1.5* — all inside a **7-language desktop UI** (`EN`, `VI`, `ZH`, `JA`, `KO`, `FR`, `ES`).
- **19 Expression Tags + Natural Pacing (Studio, REST API & MCP):** Insert inline sounds (`[laugh]`, `[chuckle]`, `[gasp]`, `[cough]`, `[sigh]`, `[groan]`, `[sniff]`, `[shush]`, `[clear throat]`), delivery styles (`[angry]`, `[crying]`, `[dramatic]`, `[fear]`, `[happy]`, `[narration]`, `[sarcastic]`, `[surprised]`, `[whispering]`, `[advertisement]`), and exact pauses (`[pause Xs]`). Tags are automatically mapped to each model's native syntax and exposed per-voice through **REST API & MCP** so AI agents can direct lifelike, expressive speech.
- **Menubar Background Mode (True RAM-Saving) & Status Popover:** Closing the main window **destroys the UI WebView** (freeing ~150–400 MB RAM) and hides the macOS Dock icon while keeping `studio-engine` (**only ~20–30 MB idle RAM**), REST/MCP, and Global Dictation running. Left-clicking the menubar/tray icon opens a lightweight on-demand popover (CPU/RAM/Engine RSS, loaded models with 1-click unload, queue & usage stats, storage snapshot, Dictation toggle, copyable REST/MCP URLs) that auto-destroys 15 seconds after closing — plus **Launch at Login** and **Start Minimized** toggles.
- **Sentence-Preserving Long-Form Synthesis:** Balanced sentence-first chunking with seamless crossfade stitching prevents awkward mid-sentence word cutoffs and voice drift in long audiobooks, multi-speaker dialogues, and video dubbing.
- **Smart Storage, Safety & Maintenance:** Pre-download disk-space warnings, **`HF Token`** badges and pre-download alerts for gated models (with 1-click switching to ungated alternatives), 1-click delta model updates, physical weight + unused venv cleanup on delete, resilient HTTP `416` download resume, and a 1-click AI-ready GitHub bug reporter (appearing on the navbar only when an error occurs).

> [!TIP]
> **Smart Preset Voices & Clone-to-Keep**
> Every model's built-in preset voices **automatically activate when you install that model** and **automatically clean up when you uninstall it** to keep your library clutter-free.
>
> Love a preset voice? Click **Clone / Duplicate** to convert it into a **permanent standalone voice** (and optionally fine-tune **Pitch, Warmth, and Brightness** in Voice Design). It stays in your library even if you delete the original model and can be reused across *every* voice-cloning model in the app!

---

## Supported AI Models & Hardware

Voice Studio Pro Max ships with **71 curated, hardware-scored presets** across **34 drivers** (**53 TTS**, **13 STT**, **3 Music**, **1 Stem Separation**, **1 Voice Conversion** — including **12 Native Rust** models), **215+ built-in preset voices**, and broad multilingual coverage (**600+ TTS languages**, **99 STT languages**, and **50+ music lyric languages**) plus universal Hugging Face repository inspection.

### Curated Models (One-Click Install)

#### Text-to-Speech (TTS) — 53 Models

| Model | Highlight Capabilities | Emotions / Tags | Driver / Runtime | Est. RAM |
| :--- | :--- | :--- | :--- | :--- |
| **VieNeu-TTS** *(v3 Turbo ONNX, v3 Turbo Q8, 0.3B Q4 GGUF, Studio)* | ⚡ **Native Rust** (`v3 Turbo`, `v3 Turbo Q8` & `0.3B Q4`), **Vietnamese 3-region** + EN, presets & cloning *(legacy/Q4 require HF Token for gated codec; `v3 Turbo` & its Q8 build are ungated)* | `[laugh]`, `[sigh]`, `[clear throat]` | `vieneu-tts` (`vs-worker-onnx` / `vs-worker-vieneu` / `vs-worker-gguf`) | ~0.9–3.2 GB |
| **Supertonic 3 · ONNX** *(`Supertone/supertonic-3`)* | ⚡ **Native Rust**, **31 languages (incl. VI)**, 44.1 kHz, ~383 MB disk, **10 presets** (`F1–F5`, `M1–M5`) | `<laugh>`, `<sigh>`, `<breath>` | `supertonic` (`vs-worker-onnx` + Python fallback) | ~0.9 GB |
| **ZeroTTS** *(`zeroweight-ai/ZeroTTS`)* | ⚡ **Native Rust**, **48 kHz VI** & code-switched EN, pure ONNX CPU (no PyTorch), built-in presets | — | `zerotts` (`vs-worker-onnx`) | ~1.6 GB |
| **Kokoro 82M** *(ONNX ~115 MB, MLX, PyTorch)* | ⚡ **Native Rust** (`ONNX`), ultra-fast EN/JA/ZH/ES/FR with **54 built-in voices** | — | `kokoro` (`vs-worker-onnx`) / `mlx-audio` | ~0.4–1.1 GB |
| **Paradee 8M v1.3** *(ONNX ~8.5 MB)* | ⚡ **Native Rust** (`ONNX`), ultra-tiny ~8.5 MB CPU-fast (~62x RT) EN/HI/FR/ES with **8 built-in presets** | — | `kokoro` (`vs-worker-onnx`) | ~0.1 GB |
| **KittenTTS v0.8** *(Nano 15M ~25 MB, Mini 80M ~80 MB)* | ⚡ **Native Rust** (`ONNX`, Apache-2.0), ultra-light CPU-fast English TTS with **8 built-in voices** (`Bella`..`Leo`) | — | `kokoro` (`vs-worker-onnx`) | ~0.2–0.3 GB |
| **Kyutai Pocket TTS 100M** *(`mlx-community/pocket-tts`, `kyutai/pocket-tts-without-voice-cloning`)* | ~100M CPU/Metal-fast TTS (CC-BY-4.0, ungated); MLX port supports presets + cloning on Apple Silicon; CPU build offers **14 presets** (8 EN + 6 EU) | — | `mlx-audio` / `pocket-tts` | ~0.5 GB |
| **Libra-TTS 0.3B** *(MLX / CUDA ~1.0 GB, ONNX CPU ~1.75 GB)* | **16 languages**, **8 built-in voices** (`Nina`..`Sam`), hardware-aware weights (MLX 44x RT / CUDA 72x RT / CPU ONNX 2.4x RT) | 12 styles (`warm`..`documentary` + `slow`/`fast`) & 22 inline tags (`<laugh>`, `<sigh>`, `<gasp>`, `<cough>`, `<throat-clearing>`...) | `libra-tts` | ~1.5 GB |
| **OmniVoice 0.6B** *(MLX 8-bit, PyTorch, Vietnamese fine-tunes)* | **600+ languages**, zero-shot voice cloning & structured Voice Design; includes **`splendor1811/omnivoice-vietnamese`** (1,000h VI, Apache-2.0) & **`g-group-ai-lab/g-omnivoice`** (gated, Apache-2.0) | `[laugh]`, `[sigh]`, `[whispering]` | `mlx-audio` / `omnivoice` | ~1.6–2.6 GB |
| **MOSS-TTS** *(Nano, Local Transformer v1.5 MLX 4-bit / PyTorch)* | **20–31 languages**, expressive synthesis & low-latency speech generation across Apple Silicon, CUDA, and CPU | Delivery & expression controls | `moss-tts-nano` / `moss-tts` / `mlx-audio` | ~1.8–4.5 GB |
| **Microsoft VibeVoice Realtime 0.5B** *(MLX 4-bit / PyTorch)* | Streaming-friendly English TTS with **21 built-in preset speakers** | — | `vibevoice-tts` / `mlx-audio` | ~1.5–2.5 GB |
| **VoxCPM2 2B** *(MLX 4-bit / PyTorch)* | **48 kHz studio audio**, 30 languages (incl. VI), cloning & Voice Design | — | `mlx-audio` / `voxcpm` | ~3.6–6.2 GB |
| **Audio8 TTS · Realistic Air** *(Apache 2.0)* | 0.6B, **23 languages (incl. VI)**, 44.1 kHz zero-shot cloning (`trust_remote_code` gate) | — | `audio8-tts` | ~2.5 GB |
| **Qwen3-TTS** *(0.6B & 1.7B: CustomVoice, Base, VoiceDesign)* | **9 preset speakers** (CustomVoice), 3s multilingual cloning, prompt Voice Design | Delivery `instruct` & Emotion/Tone (`1.7B`) | `qwen3-tts` | ~3.2–6.5 GB |
| **Gwen-TTS 0.6B · Vietnamese** *(`g-group-ai-lab/gwen-tts-0.6B`, MIT)* | Fine-tune of Qwen3-TTS 0.6B on ~1,000h natural Vietnamese audio for zero-shot voice cloning | — | `qwen3-tts` | ~2.6 GB |
| **Chatterbox** *(Turbo ONNX Q8 ~1.05 GB, Turbo 350M, Flash 500M, Multilingual 500M)* | Zero-shot cloning, Block-Diffusion MLX/CUDA (`Flash`), pure ONNX (`Turbo ONNX Q8`) | 9 sound tags on Turbo/ONNX (`[laugh]`..`[clear throat]`); 6 Emotion & Tone presets on Multilingual | `chatterbox-onnx` / `chatterbox` / `chatterbox-flash` | ~2.3–5.0 GB |
| **Orpheus 3B** *(MLX 4-bit / GGUF Q4_K_M + SNAC)* | **8 English conversational voices** (`tara`..`zoe`), cross-platform without `vLLM` | 8 emotive tags (`<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`) | `mlx-audio` / `orpheus-tts` | ~2.8–3.0 GB |
| **Dia 1.6B & Dia2 (1B / 2B)** *(PyTorch / MLX)* | **2-speaker English dialogue (`[S1]`/`[S2]`)** & audio-prompt cloning (CUDA recommended for Dia2) | `(laughs)`, `(chuckles)`, `(coughs)`, `(sighs)`, `(gasps)`, `(groans)`, `(clears throat)` | `mlx-audio` / `dia` / `dia2` | ~6.0–9.5 GB |
| **Fish Audio** *(Drama 3 MLX 4-bit, S2 Pro 4.6B / MLX 8-bit, OpenAudio S1 Mini)* | **80+ languages incl. VI** (`Drama 3` 35B MoE/3B active 44.1 kHz multi-speaker on 32 GB+ Mac; `S2 Pro`), cloning *(Non-Commercial Fish License)* | Inline `[tag]` (`Drama 3` / `S2 Pro`) / `(tag)` (`S1`) sounds & delivery | `mlx-audio` / `fish-speech` | ~3.4–26 GB |
| **CosyVoice 2 (0.5B)** | Low-latency cross-lingual cloning & `instruct` control | `<laughter>`, `<gasp>`, `<cough>`, `<sigh>` & delivery | `cosyvoice` | ~3.0 GB |
| **F5-TTS** *(ViVoice VI 6000h & SWivid Base)* | Zero-shot prosody cloning (VI/EN/ZH) *(ViVoice: CC-BY-NC-SA)* | — | `f5-tts` | ~2.8 GB |
| **LuxTTS** *(`YatharthS/LuxTTS`)* | Ultra-fast 48 kHz CPU-friendly English zero-shot cloning (ZipVoice distilled) | — | `luxtts` | ~1.8 GB |
| **Coqui XTTS-v2 & viXTTS** *(CPML Non-Commercial)* | 17–18 languages (incl. VI), **58 built-in speakers (`XTTS-v2`) / 10 VI presets (`viXTTS`)**, 6s zero-shot cloning | — | `coqui-tts` | ~3.2 GB |

#### Speech-to-Text (STT) — 13 Models

| Model | Highlight Capabilities | Driver / Runtime | Est. RAM |
| :--- | :--- | :--- | :--- |
| **Cohere Transcribe 2.0 & 2.0 Nano** *(MLX 8-bit ~542 MB / ~2.5 GB, Transformers 450M / 2B)* | Apache-2.0, **14 languages (incl. VI)**, 10 ms word timestamps, verbatim/clean mode & auto-chunking >35s | `mlx-audio` / `transformers` | ~0.7–5.6 GB |
| **TinyASR** *(`Core` 12 langs ~250 MB / `Full` 75 langs ~1.38 GB)* | ⚡ **Native Rust** (pure Rust INT4 Zipformer, Apache-2.0), up to 155× RT, strong Vietnamese (6.2% CV17 WER), punctuation, word timestamps, Silero VAD & 78-lang `tinylid` | `tinyasr` (`vs-worker-tinyasr`) | ~160–200 MB |
| **Whisper Large v3 Turbo · GGML** *(`ggerganov/whisper.cpp`)* | ⚡ **Native Rust**, instant `mmap` load (~548 MB disk), ideal for Global Dictation | `faster-whisper` (`vs-worker-whisper`) | ~1.2 GB |
| **Whisper Large v3 Turbo** *(MLX / Transformers)* | High-speed 99-language transcription & English translation | `mlx-audio` / `transformers` | ~3.0 GB |
| **Faster-Whisper** *(Large v3 / Small)* | High-precision long-form transcription, subtitles & dictation | `faster-whisper` | ~1.2–4.9 GB |
| **Microsoft VibeVoice-ASR** *(MLX 4-bit / HF PyTorch)* | **50+ languages**, speaker-attributed long-form meeting & conversation transcription | `mlx-audio` / `vibevoice-asr` | ~4.0–7.0 GB |

#### Music, Stem Separation & Voice Conversion — 5 Models

| Model | Task | Highlight Capabilities | Driver / Runtime | Est. RAM |
| :--- | :--- | :--- | :--- | :--- |
| **ACE-Step 1.5** | Music | **50+ lyric languages**, full-song local generation with style tags, cover & repaint | `ace-step` | ~8.0 GB |
| **HeartMuLa 3B** | Music | Expressive lyrics-conditioned local music synthesis | `heartmula` | ~6.5 GB |
| **MusicGen Small** | Music | Fast instrumental background music generation | `transformers` | ~2.2 GB |
| **Audio Separator** | Stem | Vocal/instrumental & multi-stem separation (RoFormer / Demucs) | `audio-separator` | ~2.0 GB |
| **Amphion Vevo 1.5** | SVC | Singing & speech voice conversion | `amphion-vevo` | ~4.5 GB |

> Plus **any compatible TTS/STT/Music model on Hugging Face**: use the search bar in **Models** to inspect architecture compatibility, gated token requirements, security (`trust_remote_code` / pickle scan), disk space fit, and RAM fit before downloading.

### Hardware Acceleration & System Requirements

| Platform | Acceleration | Pool Behavior | Minimum / Recommended RAM |
| :--- | :--- | :--- | :--- |
| **macOS (Apple Silicon M1–M4)** | Native **MLX** (Metal) + MPS | Dual-Slot (`>=16 GB`) / Single-Slot (`<16 GB`) | 8 GB min / 16+ GB unified RAM |
| **Windows (x64)** | **NVIDIA CUDA** (cuDNN) or CPU (ONNX/GGUF) | Dual-Slot (`>=16 GB`) / Single-Slot (`<16 GB`) | 8 GB min / 8+ GB VRAM or 16+ GB RAM |
| **Linux (x64)** | **NVIDIA CUDA**, **AMD ROCm**, or CPU | Dual-Slot (`>=16 GB`) / Single-Slot (`<16 GB`) | 8 GB min / 8+ GB VRAM or 16+ GB RAM |

Required runtime tools for source builds & post-processing: **`FFmpeg`** (for audio normalization, MP4 video dubbing, and `.M4B`/`.MP3` export) and **`uv`** (managed automatically by the desktop shell in packaged builds).

---

## Why Voice Studio Pro Max?

Cloud AI voice platforms charge recurring monthly fees, enforce strict character quotas, and upload your private recordings, scripts, and client videos to external servers. Traditional open-source Python WebUIs, on the other hand, lock you into fragile dependency conflicts and give you a bare-bones form instead of a production workstation.

**Voice Studio Pro Max** replaces both. Built with a native **Tauri v2 + Rust** shell, a crisp **React 19 + HeroUI** studio interface (7 languages: `EN`, `VI`, `ZH`, `JA`, `KO`, `FR`, `ES`), a **Rust `studio-engine` orchestrator** with **Native Rust Workers** (`vs-worker-onnx`, `vs-worker-gguf`, `vs-worker-whisper`), and isolated **`uv`-managed Python workers** for PyTorch/MLX models, it runs **100% locally** on Apple Silicon (`MLX`/`MPS`), NVIDIA (`CUDA`), AMD (`ROCm`), and modern CPUs (`ONNX`/`GGUF`) — with zero subscriptions, zero character limits, and complete privacy.

| Capability | **Voice Studio Pro Max** | Cloud Voice SaaS (ElevenLabs, etc.) | Traditional Python WebUIs |
| :--- | :--- | :--- | :--- |
| **Pricing & Quotas** | **100% Free & Unlimited** (Apache-2.0) | Monthly subscriptions + character caps | Free, often abandoned or fragmented |
| **Privacy & Ownership** | **100% Local-First** — audio never leaves your device | Uploads voice samples & scripts to cloud | Local, rarely hardened for LAN/API |
| **Model Freedom** | **71 curated + any Hugging Face model** + custom adapters | Locked to vendor proprietary models | Usually hardcoded to 1 model |
| **Execution Engine** | **Native Rust ONNX/GGUF/Whisper workers** + isolated `uv` venvs | N/A | Heavy Python runtime & `torch`/CUDA breakage |
| **End-to-End Studio** | TTS, Clone, Design, STT, Dubbing, Dialogue, M4B, Music, DAW | TTS + basic dubbing (extra cost) | Single-prompt WAV output only |
| **AI Agent & SDK Ready** | **Drop-in OpenAI `/v1/*` API + Streamable HTTP & `stdio` MCP** | Proprietary SDKs + API billing | Rare or non-standard |
| **Desktop Footprint** | **Tauri v2 + Rust**, Menubar background mode (**~20–30 MB idle engine RAM**) & Global Dictation | Browser tab only | Terminal + local web tab |

---

## Feature Showcase

### 1. Studio Text-to-Speech (Smart Long-Form Synthesis & Expression Tags)
Write a single line or a 10,000-word script without worrying about RAM spikes or voice drift. Voice Studio Pro Max uses **sentence-preserving balanced chunking** with seamless crossfade stitching, enforces consistent timbre via automatic voice anchoring, lets you tune **Speed**, **Sentence Pause**, and **Line-Break Pause**, and supports **19 canonical Sound & Delivery expression tags** (`[laugh]`, `[chuckle]`, `[gasp]`, `[cough]`, `[sigh]`, `[groan]`, `[sniff]`, `[shush]`, `[clear throat]`, `[angry]`, `[crying]`, `[dramatic]`, `[fear]`, `[happy]`, `[narration]`, `[sarcastic]`, `[surprised]`, `[whispering]`, `[advertisement]`) plus `[pause Xs]` — automatically translated to each model's native syntax, with live chunk progress, mid-run cancellation, and instant docked playback.

### 2. Zero-Shot Voice Cloning (File, Mic & System Audio Loopback)
Clone any voice in seconds from an uploaded audio/video file, live microphone recording, **OS-native System Audio Loopback** (`ScreenCaptureKit` on macOS, `WASAPI` on Windows, `PipeWire` on Linux), or directly from any built-in **model preset voice**. Dial in the cleanest 3–15s clip with the interactive **waveform trimmer**, toggle automatic noise reduction & silence trimming, auto-transcribe the reference line, tag rich profile attributes (**Gender**, **6 Age Tiers**, **Timbre**, **10 Styles**), and confirm usage rights before saving.

<p align="center">
  <img src="docs/screenshots/voices-clone-dark.png" alt="Zero-Shot Voice Cloning with 3 Audio Sources" width="100%" />
</p>

### 3. Voice Design Studio (Prompt-to-Voice Persona Builder)
Have no audio sample? Describe the exact character in plain text — or build a prompt in two clicks using **Quick Presets** and guided **Voice Attributes** (Gender, Age from *Child* to *Senior*, Timbre, and 10 Styles). Generate multiple **audition takes** side by side, listen and compare, fine-tune **Pitch / Warmth / Brightness**, and **bake** the winning take into a locked reference sample that stays 100% consistent across *every* TTS model in the studio.

<p align="center">
  <img src="docs/screenshots/voices-design-dark.png" alt="Voice Design Studio with Guided Prompt Builder" width="100%" />
</p>

### 4. Long-Form Speech-to-Text & Subtitle Studio
Drop a 2-hour video, podcast, or meeting recording without crashing your machine. The engine extracts audio via FFmpeg, performs **OOM-safe silence-aware chunking** with live progress and mid-run cancellation, transcribes locally with `mlx-audio` Whisper, `faster-whisper`, or `VibeVoice-ASR`, or translates straight to English — ready for 1-click export to **SRT**, **WebVTT**, or **JSON**.

<p align="center">
  <img src="docs/screenshots/stt-dark.png" alt="Long-Form Speech to Text and Subtitle Export" width="100%" />
</p>

### 5. AI Video Dubbing (`.SRT` Time-Synced & Muxed MP4)
Turn subtitled videos into localized productions directly on your desktop. Upload your source video and `.srt` file, assign a default narrator or distinct character voices per cue (with **1-click Apply to All**), sync each spoken line to its exact subtitle window via FFmpeg `atempo`, optionally **auto-duck** the original soundtrack with `sidechaincompress`, and export a ready-to-publish `.mp4` or dubbed audio mix.

<p align="center">
  <img src="docs/screenshots/dubbing-dark.png" alt="AI Video Dubbing with SRT Synchronization" width="100%" />
</p>

### 6. Multi-Speaker Dialogue & Chaptered `.M4B` Audiobook Producer
- **Dialogue Studio:** Script podcasts, skits, and training scenarios with multiple speakers, per-turn voice overrides, natural turn-gap pacing, and `-16 LUFS` loudness normalization.
- **Audiobook Studio:** Import `.EPUB`, `.TXT`, or `.MD` manuscripts, attach **cover art** and author metadata, customize sentence, line-break, and chapter pauses, optionally narrate chapter headings, and export chapter-indexed **`.M4B`** or **`.MP3`** audiobooks with live chapter + sub-chunk progress.

<p align="center">
  <img src="docs/screenshots/dialogue-dark.png" alt="Multi-Speaker Dialogue Studio" width="49%" />
  <img src="docs/screenshots/audiobook-dark.png" alt="Chaptered Audiobook Creator (EPUB to M4B)" width="49%" />
</p>

### 7. Multi-Track Timeline Audio Editor
Layer generated voiceovers, dialogue stems, and background music on a responsive multi-track timeline. Preview mixes in real time via the **Web Audio API**, toggle **Mute / Solo**, adjust clip placement and gain, apply automatic voice-over-BGM ducking, and export loudness-normalized mixes via FFmpeg.

<p align="center">
  <img src="docs/screenshots/timeline-dark.png" alt="Multi-Track Timeline Audio Editor" width="100%" />
</p>

### 8. Universal Hugging Face Model Hub & Smart Dual-Slot Pool
Browse a curated, **hardware-scored catalog** organized into **grouped multi-variant model families** (e.g., *VieNeu-TTS*, *Qwen3-TTS*, *Chatterbox*, *Dia & Dia2*, *Fish Audio*, *Orpheus*, *MOSS-TTS*, *VibeVoice*, *Whisper*) with **Native Rust** badges, **`HF Token`** gated badges, and an **Emotions filter** — or search **any compatible TTS/STT/Music repository on Hugging Face**. Native ONNX/GGUF/Whisper models run directly via compiled Rust workers with zero Python/`uv` overhead; Python/MLX models run in isolated `uv` virtual environments. Deleting a model safely frees its physical weights and unused driver venv, while the **Smart Dual-Slot LRU Pool** keeps active models warm and automatically steps down to Single-Slot mode on `<16 GB` systems. Built-in **1-click AI-ready GitHub bug reporting** (with sanitized logs & offline fallback) appears on the navbar only when an error occurs.

Also included: **Music Studio** for local lyrics-conditioned song generation (**ACE-Step 1.5**, **HeartMuLa 3B**, **MusicGen**), vocal/instrumental stem separation (**Audio Separator**), and singing/speech voice conversion (**Amphion Vevo 1.5**).

<p align="center">
  <img src="docs/screenshots/models-dark.png" alt="Universal Hugging Face Model Hub" width="100%" />
</p>

### 9. OpenAI-Compatible REST API, Native MCP & Global Dictation
Automate your creative pipeline or give AI assistants a real voice. Connect any OpenAI TTS/STT client to `/v1/*`, wire **Claude Desktop**, **Cursor**, **Windsurf**, or **Antigravity** directly via **Streamable HTTP MCP** (`/mcp`) or the Rust `voice-studio-mcp` `stdio` bridge, and enable **Global Dictation** to speak into any desktop app with a system-wide hotkey — all while keeping the app tucked quietly in the **Menubar / System Tray** to save RAM.

<p align="center">
  <img src="docs/screenshots/api-mcp-dark.png" alt="OpenAI REST API Documentation and MCP Setup" width="100%" />
</p>

---

## Installation & Quick Start

### Option A: Pre-Built Desktop Installers (Recommended)

**macOS via Homebrew** *(auto-detects Apple Silicon / Intel and clears Gatekeeper quarantine)*:

```bash
# Install
brew install --cask nasa8x/tap/voice-studio-pro-max

# Upgrade to the latest release
brew upgrade --cask voice-studio-pro-max
```

Or download the latest installer manually:
1. Grab the installer for your OS from [**GitHub Releases (Latest)**](https://github.com/nasa8x/voice-studio/releases/latest):
   - **macOS (Apple Silicon M1–M4):** `aarch64.dmg`
   - **macOS (Intel x64):** `x64.dmg`
   - **Windows (x64):** `x64-setup.exe`
   - **Linux (x64):** `.AppImage` / `.deb`
2. Launch **Voice Studio Pro Max** — the Tauri desktop shell automatically starts the local Rust `studio-engine` sidecar (`127.0.0.1:6868` by default), runs compatible models on Native Rust workers (`vs-worker-onnx`, `vs-worker-gguf`, `vs-worker-whisper`), and provisions isolated `uv` Python environments on demand.

### Option B: Run or Build from Source (Developers)

**Prerequisites:** [Node.js 24+](https://nodejs.org/), [Rust](https://rustup.rs/), [`uv`](https://docs.astral.sh/uv/), and [`FFmpeg`](https://ffmpeg.org/).

```bash
# 1. Clone the repository
git clone https://github.com/nasa8x/voice-studio.git
cd voice-studio

# 2. Install desktop frontend dependencies
npm --prefix apps/desktop install

# 3. Launch the Tauri v2 Desktop App (auto-starts the Rust engine sidecar on port 6868)
npm run dev:desktop
```

Or run the frontend and engine separately with hot reload during backend development:

```bash
# Terminal 1 — FastAPI Engine (legacy/reference Python mode, with auto-reload)
uv run --directory services/engine uvicorn app.main:app --host 127.0.0.1 --port 6868 --reload

# Terminal 2 — Tauri Desktop App
npm run dev:desktop
```

**Verification & Build Commands:**

```bash
cargo test --manifest-path packages/studio-engine/Cargo.toml     # Test Rust studio-engine orchestrator
cargo test --manifest-path packages/native-worker/Cargo.toml     # Test Native Rust ONNX/GGUF/Whisper workers
npm run build:desktop                                            # Type-check & build React frontend
npm run build:web                                                # Build the browser version (apps/web)
npm run check:rust                                               # Check Tauri Rust crate
npm run check:mcp-bridge                                         # Test Rust stdio MCP bridge
npm run build:release                                            # Build production Tauri desktop bundle
npm run build:mcp                                                # Build release voice-studio-mcp CLI binary
```

### Option C: In the Browser with Docker (Self-Hosted)

Run the studio on one machine and use it from any browser. Everyone signs in with the same password and shares the same models, voices, and outputs.

**Requirements:** Docker with Compose, an x64 CPU (Whisper and GGUF models need AVX2: Intel Haswell, AMD Zen, or newer) or a 64-bit ARM CPU (ARMv8; the Dia and Dia2 models cannot be installed there), 8 GB RAM, and free disk space for the models you install.

```bash
git clone https://github.com/baobinhday/voice-studio.git
cd voice-studio
cp .env.example .env    # then set WEB_PASSWORD and ENGINE_API_KEY
docker compose up -d
```

Open **http://localhost:8080** and sign in as `admin` with your `WEB_PASSWORD`. A browser stays signed in for 30 days; to sign out, open **Settings** at the bottom of the sidebar. To sign out every browser, change the password in `.env` and run `docker compose up -d`. To build the images from source instead of downloading them, run `docker compose up -d --build`.

The browser version has the same studio pages in English and Vietnamese. Features that need the operating system stay in the desktop app: Global Dictation, system audio capture, and opening local folders.

<details>
<summary><strong>Open it to other devices (HTTPS)</strong></summary>

By default the page is reachable only from the machine that runs Docker. For other devices, put an HTTPS reverse proxy in front: without HTTPS the password travels unencrypted, and browsers block microphone recording.

Example with [Caddy](https://caddyserver.com/) on the same machine, which obtains the certificate for you:

```text
voice.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

With another proxy, keep the original `Host` header (otherwise requests are rejected with `403`), send `X-Forwarded-For` (otherwise one person's failed sign-ins lock everyone out for a minute) and `X-Forwarded-Proto`, allow 2 GB uploads, disable response buffering, and raise the read timeout, because long jobs answer only when they finish.

</details>

<details>
<summary><strong>Use an NVIDIA GPU</strong></summary>

Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then add the GPU file:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

The GPU is used by models that run on Python workers. The bundled native ONNX, GGUF, and Whisper workers run on the CPU.

</details>

<details>
<summary><strong>Connect API and MCP clients</strong></summary>

Create a key in **API & MCP**, then use `http://localhost:8080/v1` as the OpenAI base URL or `http://localhost:8080/mcp` as the MCP URL with `Authorization: Bearer <key>`. The web password does not work for these two paths. Treat every key like the password: it gives full access to the studio, and you can revoke it on the same page.

</details>

<details>
<summary><strong>Back up, restore, and upgrade</strong></summary>

Everything is stored in the `voice-studio-data` volume. Stop the stack before copying it:

```bash
docker compose stop
docker run --rm -v voice-studio-data:/data:ro -v "$PWD":/backup debian:trixie-slim tar czf /backup/voice-studio-data.tar.gz -C /data .
docker compose start
```

Restore into an empty volume, before the first `docker compose up` on the new machine. Compose then warns that it did not create the volume, which is expected:

```bash
docker run --rm -v voice-studio-data:/data -v "$PWD":/backup:ro debian:trixie-slim tar xzpf /backup/voice-studio-data.tar.gz -C /data
```

To upgrade, back up, set `VOICE_STUDIO_VERSION` in `.env` to the new release, then run `docker compose pull` and `docker compose up -d`. `docker compose down` keeps your data; `docker compose down -v` deletes it.

</details>

---

## User Guides

<details>
<summary><strong>1. Install Your First Model & Generate Speech</strong></summary>

1. Open **Models** in the left sidebar and pick a compatible model (e.g., **VieNeu-TTS v3 Turbo**, **Supertonic 3**, **Kokoro 82M ONNX**, or **OmniVoice 0.6B**).
2. Click **Install** and monitor live download progress in the queue.
3. Switch to **Text to Speech**, select your model and voice in the right panel, type or paste your script, optionally insert pauses (`[pause 0.5s]`, `[pause 1.0s]`) or supported expressions (`[laugh]`, `[sigh]`, `[clear throat]`), and click **Generate Speech**.

</details>

<details>
<summary><strong>2. Clone a Voice in 30 Seconds (or Clone a Built-In Preset)</strong></summary>

1. Open **Voices → Library & Clone** and click **Clone New Voice** (or click **Clone / Duplicate** directly on any built-in model preset voice to save a permanent copy you can tweak and keep even after uninstalling that model).
2. Choose an audio source: drag & drop an audio/video file, **Record Mic** using the built-in reading prompt, or capture **System Audio**.
3. Drag the **waveform trimmer** to isolate the cleanest **3–15 second** segment, keep **Auto-clean noise & trim dead silence** enabled, and optionally type or auto-transcribe the reference words.
4. Enter a **Voice name**, select language & optional profile tags (Gender, Age, Timbre, Style), check the rights/consent box, and click **Create & Save Cloned Voice**.

</details>

<details>
<summary><strong>3. Design a Brand-New Voice from Text</strong></summary>

1. Ensure at least one Voice Design model (**OmniVoice**, **VoxCPM2**, or **Qwen3-TTS VoiceDesign**) is installed in **Models**.
2. Open **Voices → Voice Design Studio**, pick a **Quick preset** or adjust **Gender, Age, Timbre, and Style** to auto-build an English voice prompt (edit freely if needed).
3. Enter an audition line and click **Generate Preview Take** multiple times to create **Take #1**, **Take #2**, etc.
4. Listen side by side, select the best take, name your voice, and click **Save to Library** — Voice Studio Pro Max bakes that take into a locked reference sample so it works consistently across *every* TTS model.

</details>

<details>
<summary><strong>4. Dub a Video with an `.SRT` Subtitle File</strong></summary>

1. Open **Dubbing**, upload your `.mp4`/`.mov`/`.mkv` video and matching `.srt` file (or generate the `.srt` first in **Speech to Text**).
2. In the right rail, select your TTS Model, Default Voice (click **Apply to all cues** or override individual lines for multi-character scenes), and configure **Duck original audio** + **Sync speed to subtitle window**.
3. Click **Export Dubbed Video** to render a time-synced, loudness-balanced `.mp4`.

</details>

<details>
<summary><strong>5. Turn an `.EPUB`, `.TXT`, or `.MD` Book into an `.M4B` Audiobook</strong></summary>

1. Open **Audiobook** and import an `.epub`, `.txt`, or `.md` manuscript — chapters and metadata populate automatically.
2. Upload **Cover Art**, set Book Title/Author, choose your narrator voice (or distinct voices per chapter), and tune **Sentence**, **Line-Break**, and **Chapter** pauses.
3. Choose **`.M4B`** (with chapter markers) or **`.MP3`** and click **Export Audiobook**.

</details>

<details>
<summary><strong>6. Transcribe Long Videos (2+ Hours) Safely</strong></summary>

1. Install a Whisper model (**Whisper.cpp GGML**, **Whisper Large v3 Turbo MLX**, or **Faster-Whisper**) in **Models**.
2. Open **Speech to Text**, pick your audio/video file, choose **Transcribe** (original language) or **Translate to English**, and start.
3. The engine streams audio in silence-aware chunks with live progress and instant export to **TXT**, **SRT**, **WebVTT**, or **JSON**.

</details>

---

## OpenAI API & MCP Integration

Voice Studio Pro Max runs a local HTTP & MCP server on **`http://127.0.0.1:6868`** by default (customizable in **System → Settings**).

### Drop-In OpenAI SDK Examples (`/v1/audio/speech` & `/v1/audio/transcriptions`)

<details open>
<summary><strong>JavaScript / TypeScript (OpenAI Node SDK)</strong></summary>

```ts
import fs from "node:fs";
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:6868/v1",
  apiKey: "local-dev", // Required when LAN mode is enabled
});

const audio = await client.audio.speech.create({
  model: "mlx-community/OmniVoice-8bit",
  voice: "Emma — Narration",
  input: "Hello! [pause 0.5s] Generated 100% locally with Voice Studio Pro Max.",
  speed: 1.0,
});

fs.writeFileSync("output.wav", Buffer.from(await audio.arrayBuffer()));
```

</details>

<details>
<summary><strong>Python (OpenAI SDK)</strong></summary>

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:6868/v1",
    api_key="local-dev",
)

with client.audio.speech.with_streaming_response.create(
    model="mlx-community/OmniVoice-8bit",
    voice="Emma — Narration",
    input="Hello! [pause 0.5s] Generated 100% locally with Voice Studio Pro Max.",
) as response:
    response.stream_to_file("output.wav")
```

</details>

<details>
<summary><strong>cURL (TTS + Transcription)</strong></summary>

```bash
# Text-to-Speech
curl -X POST http://127.0.0.1:6868/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/OmniVoice-8bit",
    "voice": "Emma — Narration",
    "input": "Hello! [pause 0.5s] This runs privately on localhost.",
    "response_format": "wav"
  }' \
  --output speech.wav

# Speech-to-Text (SRT output)
curl -X POST http://127.0.0.1:6868/v1/audio/transcriptions \
  -F "file=@meeting.mp4" \
  -F "model=mlx-community/whisper-large-v3-turbo" \
  -F "response_format=srt"
```

</details>

Add `"stream": true` with `response_format` `wav` or `pcm` to `/v1/audio/speech` to start playback before the whole text is done. The `X-Sample-Rate` header gives the PCM rate. You can turn this off under **Settings → General**.

Add `"save_history": false` to keep the request out of the history and delete the server's copy of the audio. Without it, every request is saved.

In addition to `/v1/models`, `/v1/audio/speech`, and `/v1/audio/transcriptions`, the native API (`/api/v1/*`) exposes full endpoints for Voice Cloning, Voice Design, Model Hub inspection, Multi-Speaker Dialogue, SRT Video Dubbing, `.M4B` Audiobooks, and Multi-Track Timeline export. Live interactive specs are built right into the **API & MCP** page inside the app.

### MCP Server Setup (Claude Desktop, Cursor, Windsurf, Antigravity)

Connect AI coding assistants and desktop agents using **Streamable HTTP** (when the app/engine is running) or the **Rust `stdio` bridge** (`voice-studio-mcp`, which automatically wakes the headless engine even when the desktop window is closed):

```json
{
  "mcpServers": {
    "voice-studio": {
      "url": "http://127.0.0.1:6868/mcp"
    }
  }
}
```

Or via `stdio` using the built `voice-studio-mcp` binary:

```json
{
  "mcpServers": {
    "voice-studio": {
      "command": "/path/to/voice-studio-mcp"
    }
  }
}
```

**Available MCP Tools:** `list_models`, `inspect_hf_model`, `install_hf_model`, `list_voices`, `get_voice` *(returns per-voice `supported_tags`, `expression_support`, `delivery_instructions` & compatible models)*, `clone_voice`, `speak_text`, `transcribe_audio`, `render_dialogue`, `dub_srt`, `export_audiobook`, `get_job_status`, `get_system_status`.

---

## Architecture

Voice Studio Pro Max enforces a **strict 3-tier boundary** so OS integration stays fast, UI rendering never stutters, and Python ML packages never collide:

```text
voice-studio/
├── apps/desktop/                 # Tauri v2 (Rust OS I/O) + React 19 / TypeScript / HeroUI v3 UI
│   ├── src-tauri/                # Global hotkeys, Dictation auto-paste, Audio Loopback, sidecar, Tray & Autostart
│   └── src/                      # Studio UI, code-split Tray Popover, Web Audio API timeline, 7-language i18n
├── apps/web/                     # Browser build of the same UI + nginx image (login, API proxy)
├── packages/studio-engine/       # Rust Axum Orchestrator (Dual-Slot LRU, Priority Queue, SQLite WAL, HF Hub, API & MCP)
├── packages/native-worker/       # Native Rust Workers: vs-worker-onnx, vs-worker-gguf, vs-worker-whisper, vs-worker-tinyasr
├── packages/vieneu-worker/       # Native Rust Worker for VieNeu v3 Turbo Q8 (vieneu-tts library): vs-worker-vieneu
├── services/engine/drivers/      # Isolated uv Python driver adapters (mlx-audio, audio8-tts, fish-speech, orpheus-tts, dia, dia2, etc.)
├── packages/adapter-sdk/         # voice-studio-sdk: plugin manifest + JSON-RPC 2.0 isolated worker runner
└── packages/mcp-bridge/          # Thin Rust stdio-to-HTTP MCP proxy with headless auto-wake
```

- **Rust Shell (`src-tauri`):** Exclusively handles native OS tasks (global hotkeys, dictation paste, Mic & System Audio Loopback capture, sidecar lifecycle, menubar/tray popover, launch at login). **Never** embeds ML inference or FFmpeg DSP.
- **React Frontend (`src`):** Renders studio workflows and real-time Web Audio API previews (with a tiny code-split bundle for the on-demand Menubar popover); never blocks the main thread with heavy DSP.
- **Rust Orchestrator (`packages/studio-engine`):** Schedules jobs via a Priority Queue (`P0 Dictation > P1 Interactive TTS/MCP > P2 Batch/SRT`), manages RAM/VRAM via a **Smart Dual-Slot LRU Pool**, serves OpenAI `/v1/*`, native `/api/v1/*`, and MCP `/mcp`, and routes inference over JSON-RPC 2.0 `stdin`/`stdout` to **Native Rust workers** (`packages/native-worker`) or isolated **`uv` Python workers** (`services/engine/drivers`).

---

## Custom Adapter SDK

Want to run a brand-new Hugging Face TTS or STT architecture released today? Drop a plugin directory with just two files into **Voice Studio Pro Max** — no need to touch the core engine:

```text
my-custom-driver/
├── manifest.yaml   # Metadata, capabilities, hardware targets, and isolated pip/uv dependencies
└── adapter.py      # Subclasses BaseTTSAdapter and/or BaseSTTAdapter from voice_studio_sdk
```

Example [`manifest.yaml`](packages/adapter-sdk/examples/hello_tts/manifest.yaml):

```yaml
id: hello-tts-example
name: Hello World TTS Example Adapter
version: 1.0.0
task: tts
python: "3.12"
capabilities:
  voice_cloning: false
  voice_design: false
  streaming: false
  emotions: ["[laugh]"]
hardware:
  darwin_arm64: ["cpu"]
  win32: ["cpu"]
  linux: ["cpu"]
dependencies:
  common: []
hf_match:
  repo_patterns: ["example/*"]
```

Import from **Models → Engines / Runtime → Import Adapter Plugin** (or `POST /api/v1/adapters/import`). Voice Studio Pro Max automatically creates a dedicated `uv` environment under `~/.voice-studio/envs/<adapter-id>` after your explicit security confirmation. See [`packages/adapter-sdk/README.md`](packages/adapter-sdk/README.md) and [`examples/hello_tts`](packages/adapter-sdk/examples/hello_tts) to get started.

---

## Security & Privacy Baseline

- **Localhost-Only by Default:** Binds strictly to `127.0.0.1` with Host/Origin validation to prevent DNS-rebinding attacks.
- **Authenticated LAN Access:** Opt-in LAN sharing (`0.0.0.0`) requires an active SHA-256 hashed **Bearer API Key** and automatically locks down if the last key is revoked.
- **Docker Deployment:** The engine port is never published. nginx requires the shared password, rejects cross-site requests, and listens on `127.0.0.1` until you change `WEB_BIND`.
- **Remote Code Gate:** Any Hugging Face repository containing executable Python (`trust_remote_code=True`), unsafe serialization weights, or custom `adapter.py` code requires explicit user inspection and approval before download or execution.
- **Isolated Execution:** Model runtimes never import into the main Rust orchestrator (`studio-engine`) process, isolating dependencies and protecting system stability.
- **Zero Telemetry:** No analytics, no usage tracking, and no cloud sync.

---

## Roadmap

- [ ] Real-time voice-to-voice conversion (RVC / live mic stream pipeline)
- [ ] Built-in batch CSV/JSON CLI & scheduled automation presets
- [ ] Expanded built-in emotion & prosody presets per model family
- [ ] Optional speaker diarization (`pyannote` / Sherpa speaker ID) in Long-Form STT
- [ ] One-click community adapter registry discovery

---

## Contributing & Community

Need help, want to report a bug, or share feedback? Join our [**Telegram Support Group**](https://t.me/+cnKrptqQetg1NTY1) or open an issue on GitHub (or use the 1-click **Report Bug** button on the desktop navbar when an error occurs).

Contributions are welcome! Whether it's a new driver adapter, UI polish, bug fix, or documentation improvement:

1. Fork the repository and create a feature branch (`git checkout -b feat/my-feature`).
2. Follow the architectural boundaries and guardrails in [`AGENTS.md`](AGENTS.md).
3. Run the verification suite (`cargo test --manifest-path packages/studio-engine/Cargo.toml`, `cargo test --manifest-path packages/native-worker/Cargo.toml`, `npm run build:desktop`, `npm run check:rust`, `npm run check:mcp-bridge`).
4. Open a Pull Request describing your changes clearly.

---

## License

Copyright 2026 **NASA NGUYEN** ([github.com/nasa8x](https://github.com/nasa8x)).

Licensed under the **Apache License 2.0** — see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE) for full terms, attribution rules, and trademark restrictions regarding the **Voice Studio Pro Max** name and brand assets.

This repository contains a modified version of the original work. The changes are described in [`NOTICE`](./NOTICE) and in the git history.

> **Third-Party AI Models Disclaimer:** Voice Studio Pro Max is a local execution workstation and does not distribute model weights. Models downloaded by users from Hugging Face or external registries remain governed by their respective upstream licenses.

<div align="center">
  <br />
  <p>If <strong>Voice Studio Pro Max</strong> saves you time or subscription costs, consider giving the repo a ⭐ on GitHub!</p>
</div>
