# Voice Studio Adapter SDK (`voice-studio-sdk`)

Create isolated plugins to run any new or experimental Hugging Face TTS/STT architecture inside Voice Studio without polluting the main orchestrator environment.

## Plugin Structure

A valid adapter plugin directory contains two files:

1. `manifest.yaml` — declares metadata, hardware targets, capabilities, and Python dependencies (unpinned `latest` by default).
2. `adapter.py` — defines `class Adapter(BaseTTSAdapter)` and/or `BaseSTTAdapter`.

See [`examples/hello_tts`](examples/hello_tts) for a minimal working example.

## Installing a Custom Adapter

- **Desktop UI:** Open **Model Hub -> Drivers & User Adapter Plugins**, enter the local folder path, review `adapter.py`, check the security approval box, and click **Import Adapter Plugin**.
- **REST API:** `POST /api/v1/adapters/import` with `{"source_dir": "/path/to/plugin", "approved": true}`.

Voice Studio automatically provisions an isolated `uv` virtual environment under `~/.voice-studio/envs/<adapter-id>` and launches `python -m voice_studio_sdk.worker_runner --adapter <path/to/adapter.py>` over JSON-RPC 2.0 `stdin`/`stdout`.
