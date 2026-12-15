# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and released in the latest `1.0.x` build:

| Version | Supported |
| :--- | :--- |
| `1.0.x` / `main` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately via GitHub Security Advisories:
- **Security Advisories:** https://github.com/nasa8x/voice-studio/security/advisories/new

Please include as much of the following as possible:
- Affected component (`apps/desktop`, `services/engine`, `packages/mcp-bridge`, or `packages/adapter-sdk`)
- Clear reproduction steps or proof-of-concept
- Potential impact and any suggested mitigation

You can expect an initial acknowledgment within **3 business days** and status updates as the report is investigated and patched.

## Architecture & Security Boundaries

Voice Studio Pro Max is local-first by design and enforces the following boundaries:
- **Localhost Default:** The FastAPI engine binds strictly to `127.0.0.1` (default port `6868`) with Host/Origin validation to mitigate DNS-rebinding attacks.
- **Authenticated LAN Access:** Enabling LAN binding (`0.0.0.0`) requires an active SHA-256 hashed **Bearer API Key** and automatically reverts/locks down if keys are removed.
- **Explicit Remote Code Gate:** Hugging Face repositories requiring `trust_remote_code=True`, non-safetensors weights, or custom `adapter.py` plugins must surface a warning and receive explicit user approval before downloading or executing.
- **Process Isolation:** Model runtimes (`torch`, `mlx`, `onnxruntime`, `llama_cpp`, `transformers`) never import into the main FastAPI orchestrator process; each runs inside an isolated `uv` worker subprocess.
