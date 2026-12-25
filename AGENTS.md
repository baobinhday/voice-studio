<!-- TRELLIS:START -->
# Lean Trellis Memory Layer

This project uses Lean Trellis as a memory layer. Working knowledge lives under `.trellis/`:

- `.trellis/spec/` — durable contracts (short markdown; read `index.md` first)
- `.trellis/research/` — topic inbox (`<topic>.md`; `README.md` is not a topic)
- `.trellis/workspace/` — per-developer journals

Record a session with the `lean-trellis-remember` skill, `/lean-trellis-remember`, or `$lean-trellis-remember`. When earlier decisions or relevant project rules are needed, use `lean-trellis mem recall "<topic or path>"`; expand evidence with `lean-trellis mem read "<ref>"`. Promote lasting boundaries into spec with `lean-trellis-update-spec`.

For a confirmed update, follow this short order: read the existing topic; edit that file; read it back and check the new rule; run `python3 ./.trellis/scripts/add_session.py --title "..." --summary "..." --topic <actual-topic-path>`.
<!-- TRELLIS:END -->

<!-- Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE. -->
# Voice Studio Pro Max — AGENTS.md

## 1. Overview & 3-Tier Architecture (Strict Boundaries)

**Voice Studio Pro Max** is a local-first, cross-platform AI voice workstation (**macOS Apple Silicon [MLX/MPS]**, **Windows [CUDA/CPU]**, **Linux [CUDA/ROCm/CPU]**) supporting **any TTS & STT model on Hugging Face**, zero-shot Voice Cloning, Voice Design, long-form STT/SRT transcription, video dubbing, multi-speaker dialogue, chaptered audiobooks, multi-track timeline mixing, **OpenAI-compatible REST API**, and **MCP**.

### Monorepo Structure & Layer Boundaries
- **`apps/desktop` (Tauri v2 + Rust + React 19 / TypeScript / Vite / Tailwind / HeroUI v3 (`@heroui/react`, `@heroui/styles`) + `lucide-react` / Zustand / TanStack Query):**
  - **Rust (`src-tauri`):** Handles OS-native I/O ONLY — global hotkeys, Global Dictation auto-paste, Mic & System Audio Loopback (ScreenCaptureKit / WASAPI / PipeWire), `uv` sidecar lifecycle, and system tray. **Never** embed ML inference or FFmpeg DSP into Rust.
  - **React (`src`):** Studio UI (bilingual EN/VI) + Web Audio API real-time preview for the Multi-track Timeline Editor. **Never** run heavy DSP on the main thread.
- **`services/engine` (Python 3.11+ via `uv`):**
  - FastAPI Orchestrator + **Isolated `uv` Worker Subprocesses** per driver/model (`transformers`, `mlx-audio`, `onnxruntime`/`sherpa-onnx`, `llama.cpp`/GGUF, `faster-whisper`, curated adapters).
  - **Smart Dual-Slot LRU** (1 hot TTS + 1 hot STT; automatically downgrades to Single-Slot when RAM/VRAM `<16GB`), **Priority Job Queue** (`Dictation > Interactive TTS/MCP > Batch/SRT`), **SQLite** metadata + **Shared `HF_HOME`** (configurable storage directory).
  - **Integration:** OpenAI-compatible (`/v1/*`) + Native Studio (`/api/v1/*`) + Streamable HTTP MCP (`/mcp`) + FFmpeg offline rendering (mixing, LUFS loudness normalization, SRT timestamp sync, M4B chapters, MP4 video dubbing).
- **`packages/mcp-bridge` (Rust CLI):** Thin `stdio` MCP bridge proxying to the local server; automatically wakes the headless backend when the desktop app is closed.
- **`packages/adapter-sdk`:** Plugin SDK (`manifest.yaml` + `adapter.py`) to run new or custom Hugging Face model architectures inside isolated `uv` virtual environments.

---

## 2. Skills Routing Matrix (`.agents/skills/`)

All skills follow **Progressive Disclosure**: load only the `SKILL.md` for the exact skill needed at the current step; never read unrelated skill files upfront.

| Skill | Purpose | When to Activate | Token Optimization Rule |
| :--- | :--- | :--- | :--- |
| `spec-driven-development` | Lock down spec & scope before coding | Starting a new feature or when requirements are ambiguous | Skip for small bugfixes or tasks with a clear spec |
| `research` | Look up primary external docs | Working with unfamiliar APIs/libs (Tauri v2, ScreenCaptureKit, WASAPI, `mlx-audio`, FastMCP) | Delegate to a background subagent; return only one concise Markdown summary |
| `impeccable` | Craft polished, non-generic UI/UX | Designing, auditing, polishing, or refining frontend interfaces | Read `.agents/skills/impeccable/SKILL.md` and relevant references before building layouts |
| `heroui-react` | HeroUI v3 component & token standards | Building/editing React UI with `@heroui/react`, `@heroui/styles`, and `lucide-react` | Read `.agents/skills/heroui-react/SKILL.md`; prefer compound components & semantic tokens |
| `incremental-implementation` | Deliver thin vertical slices | Implementing changes touching multiple files or executing a plan | Ship end-to-end runnable slices; avoid broad unfinished edits |
| `api-and-interface-design` | Design clean contracts & boundaries | Creating/modifying REST endpoints, MCP tools, Tauri IPC, or `adapter-sdk` | Skip for purely internal logic or UI-only tweaks |
| `rust-skills` | Idiomatic, safe Rust conventions | Editing `.rs`, `Cargo.toml`, audio loopback FFI, async sidecar, or `serde` | Read `SKILL.md` index first; **only open** relevant `rules/<prefix>-*.md` (`own-`, `err-`, `async-`, `conc-`, `unsafe-`, `serde-`) |
| `code-simplification` | Trim complexity & shallow nesting | After major feature slices or when functions/modules grow bulky | Remove speculative abstractions; preserve exact behavior |
| `security-and-hardening` | Audit & enforce security boundaries | Touching `trust_remote_code`, `uv` subprocesses, LAN mode + API Keys, file/SRT inputs | Focus checks on external input and privilege boundaries |
| `debugging-and-error-recovery` | Systematic root-cause debugging | Failing tests, broken builds, CUDA/MLX/FFmpeg/Audio Loopback errors | Isolate and reproduce before patching; apply minimal fixes |
| `handoff` | Package context across sessions | Ending a phase or approaching ~150k context tokens (with `/compact`) | Write to `$TMPDIR`; keep the workspace clean |

---

## 3. Standard Workflow Pipeline

```text
[1. Lock Spec]   spec-driven-development  (when a new feature lacks a clear contract)
      │
[2. Check Docs]  research                 (when hitting unfamiliar libs/OS APIs — backgrounded)
      │
[3. Design UI]   impeccable + heroui-react (avoid slop, keep consistent layout/spacing, HeroUI v3 + lucide-react)
      │
[4. Code Slice]  incremental-implementation
                 ├── api-and-interface-design  (when touching API / MCP / IPC / Adapter SDK)
                 └── rust-skills               (when touching Rust / Tauri / mcp-bridge)
      │
[5. Fix & Trim]  debugging-and-error-recovery  (on errors)
                 └── code-simplification + security-and-hardening  (before finalizing a slice)
      │
[6. Handoff]     handoff                  (at phase boundaries or high token usage)
```

---

## 4. Mandatory Guardrails (Python, Code Brevity & Security)

- **Code Brevity & Anti-Over-Engineering (Pre-coding Ladder):**
  - Before writing code or adding a dependency, evaluate in order: `1. YAGNI` (omit if unnecessary) → `2. Reuse` (reuse existing repo utilities) → `3. Standard Library` (Python/Rust/TS stdlib) → `4. Native Platform` (Web Audio / Tauri / OS APIs / FFmpeg) → `5. Installed Dep` (existing project dependency) → `6. One-liner / Simple` → `7. Minimum Viable` (minimal clear implementation).
  - Prefer short, single-purpose functions, shallow nesting (`early return`), and flat module structure; avoid speculative abstract classes, factories, or wrappers before 2+ concrete implementations exist. **Never** weaken security, error handling, boundary validation, the 3-tier boundary, or worker process isolation. (Pre-check with the Ladder before coding; post-check with `code-simplification` after finishing each slice.)
- **Python & `uv`:** Always use `uv` (`uv run`, `uv sync`, `uv venv`) — never invoke bare `pip`. Use full type hints and Pydantic v2 for API/IPC schemas.
- **Process Isolation:** **Never** import `torch`, `mlx`, `onnxruntime`, `llama_cpp`, or `transformers` inside the main FastAPI orchestrator process — every model must run inside an isolated `uv` worker subprocess to prevent dependency conflicts and VRAM leaks.
- **Security Baseline:**
  - The engine binds to `127.0.0.1` by default; binding to LAN (`0.0.0.0`) requires an active **Bearer API Key**.
  - Any Hugging Face repository requiring `trust_remote_code=True` or a custom `adapter.py` plugin **must** surface a warning and wait for explicit user approval before downloading or executing.
- **Always-Latest Dependencies:** Always prefer the latest stable releases when installing dependencies (`npm install <pkg>@latest`, `cargo add`, `uv add` / `uv pip install --upgrade`) without pinning outdated versions in `package.json`/`Cargo.toml`/`pyproject.toml`/`manifest.yaml` (exceptions are allowed only inside an isolated `uv` worker venv if strictly required by a specific Hugging Face repo).
- **Auto-Commit After Verified Tasks:** Whenever a task is completed and its relevant build/verification checks succeed, stage **only** the files modified by that task and create a local `git commit` using English Conventional Commits (`feat:`, `fix:`, `build:`, `chore:`, `docs:`, `refactor:`). **Never** run `git push` automatically unless explicitly requested, and never commit failed builds or unrelated untracked/dirty files.


<!-- LEAN_TRELLIS_WORKFLOW:START -->
## Large Feature Development Workflow (Lean Trellis Workflow)
100% Conversational UX via Natural Chat (no manual terminal commands required by user):
1. When user chats: "Create task/feature <name>", "Plan <name>", "/plan <name>", "Tạo task <tên>", or "Lập kế hoạch <tên>":
   - Automatically initialize `.trellis/research/<slug>/` with `prd.md` (Status: Draft), `design.md` (Status: Draft), `implement.md` (Status: Planning).
   - Inspect codebase before asking questions; ask at most 1 high-value question with recommendation & trade-off.
   - Upon user confirmation of PRD, promote `prd.md` and `design.md` to Status: Approved.
2. When user chats: "Implement task <name>", "Triển khai task <tên>" (or "... theo TDD", "... kèm UI", "... dùng UIUX skill"):
   - Update `implement.md` header to Status: In Progress.
   - If the task involves Frontend / UI:
     - Read `.trellis/spec/design-system.md` as the authoritative source of truth for tokens and styling primitives.
     - Strictly enforce **The 6 Mandatory UI States**: Normal, Loading (Skeleton), Empty, Error, Validation, Responsive (Mobile 390px / Desktop 1280px).
     - If `uiux-orchestrator` / UIUX skills are installed, route capability slots to specialist skills (e.g. UI UX Pro Max for data table/form UX, Emil Kowalski for motion physics, Impeccable for contrast/polish).
   - Read `implement.md`, execute step-by-step directly in the current session (use Behavior-Slice TDD — Red test on public interface ➔ Green ➔ Refactor — when requested).
   - Test each step and check off `[x]` upon completion (strictly in Section 1 checklist; keep Risk Watchlist as plain bullet points).
   - Once all tasks are checked off (before verification/nghiệm thu):
     - Update `implement.md` header to Status: Verification.
     - Inspect `git status --porcelain` and `git log --oneline -5`; separate AI-edited files from unrecognized dirty files (never silently stage unrelated WIP).
     - Output 2 ready-to-run Git commands:
       1. `git add <specific AI-edited files>` (list specific files, avoid `git add .`)
       2. `git commit -m "<conventional commit message>"`
3. When user chats: "Check task <name>", "Verify task <name>", "Nghiệm thu task <tên>":
   - Verify Acceptance Criteria in `prd.md`, run test suite.
   - Upon successful verification, update `prd.md`, `design.md`, and `implement.md` to Status: Completed.
   - Update specs and log session with `add_session.py` (referencing the commit hash if committed).
4. When user chats: "Bootstrap specs", "Khởi tạo spec cho dự án":
   - Follow `lean-trellis-update-spec` (`references/bootstrap-codebase-specs.md`) to analyze repository architecture and write source-backed specs into `.trellis/spec/` with zero template placeholders.
5. When user chats: "Tạo spec design cho dự án", "Khởi tạo design spec", "Bootstrap design spec":
   - Follow `lean-trellis-update-spec` (`references/bootstrap-design-system-spec.md`) to scan repository styling, tokens, and write `.trellis/spec/design-system.md` with zero template placeholders.
<!-- LEAN_TRELLIS_WORKFLOW:END -->
