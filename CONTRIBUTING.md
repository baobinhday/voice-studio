# Contributing to Voice Studio Pro Max

Thank you for your interest in contributing to **Voice Studio Pro Max**! Contributions of all kinds — bug fixes, UI refinements, new model adapters, performance improvements, and documentation updates — are welcome.

## Prerequisites

- **Node.js** 24+ and **npm**
- **Rust** stable toolchain (`cargo`, `rustc`) + Tauri v2 platform system prerequisites
- **Python** 3.11+ and **[`uv`](https://docs.astral.sh/uv/)** (never invoke bare `pip`)
- **FFmpeg** (`ffmpeg` & `ffprobe`) available on `PATH`

## Local Development Setup

1. Clone the repository and create a feature branch:
   ```bash
   git clone https://github.com/nasa8x/voice-studio.git
   cd voice-studio
   git checkout -b feat/my-change
   ```
2. Install desktop dependencies and sync the Python engine environment:
   ```bash
   npm --prefix apps/desktop ci
   uv sync --directory services/engine --python 3.12
   ```
3. Run the local FastAPI engine (default port `6868`) and the Tauri desktop app in two terminals:
   ```bash
   npm run dev:engine
   npm run dev:desktop
   ```

## Architecture & Guardrails

Please follow the strict 3-tier boundaries and conventions documented in [`AGENTS.md`](AGENTS.md):
- **`apps/desktop/src-tauri` (Rust):** OS-native I/O only (global hotkeys, auto-paste, mic/system loopback audio capture, `uv` sidecar lifecycle, system tray). Do not embed ML inference or FFmpeg DSP in Rust.
- **`apps/desktop/src` (React + HeroUI v3):** UI and Web Audio timeline preview only.
- **`services/engine` (Python + `uv`):** FastAPI orchestrator + isolated `uv` worker subprocesses. Never import `torch`, `mlx`, `onnxruntime`, `llama_cpp`, or `transformers` inside the main orchestrator process.
- **`packages/adapter-sdk`:** Build and test custom Hugging Face model adapters cleanly inside isolated environments.

## Verification Checklist

Before opening a Pull Request, run the verification suite matching what CI enforces:

```bash
npm run lint:engine
npm run test:engine
npm run build:desktop
npm run check:rust
npm run check:mcp-bridge
```

## License

By contributing to Voice Studio Pro Max, you agree that your contributions will be licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
