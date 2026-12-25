# Journal: hieuht (Part 1)



## Session 1: Bootstrap spec kỹ thuật và wiki Outline
<!-- trellis-session: v=2 fp=18105bc3b347d3fb -->

**Date**: 2026-12-24
**Task**: Bootstrap spec kỹ thuật và wiki Outline
**Branch**: `dev`

### Summary

Viết 8 spec và index từ code v1.1.0, ghi chỗ lệch tài liệu/code và 7 nghi vấn lỗi (2 đã tái hiện). Đăng 23 trang lên collection Voice studio trên Outline: https://outline.blogcuahieu.com/doc/bat-dau-tai-day-NNEX9gXD2P. Chưa sửa code.
Topics: [.trellis/spec/index.md](../../spec/index.md), [.trellis/research/spec-code-drift.md](../../research/spec-code-drift.md)

### Git Commits

| Hash | Message |
|------|---------|
| `ae373ef` | docs(spec): add source-backed technical specs and drift record |

### Testing

- [OK] studio-engine 78 pass/1 fail; mcp-bridge 2 pass; pytest 143 pass/7 fail/2 skip; ruff 21 lỗi (đều có từ trước)

### Status

[OK] **Completed**

### Next Steps

- Sửa treo dictation và lỗi cắt UTF-8 trong drivers.rs


## Session 2: Web and Docker version
<!-- trellis-session: v=2 fp=6bbfc894dceffcaf -->

**Date**: 2026-12-25
**Task**: Web and Docker version
**Branch**: `dev`

### Summary

Added a browser build of the desktop UI, engine server mode, Docker images, compose template and a release workflow. AC-1 to AC-12 pass; AC-13 needs a push and AC-14 needs an NVIDIA GPU.
Topics: [.trellis/research/web-docker/implement.md](../../research/web-docker/implement.md), [.trellis/spec/security.md](../../spec/security.md)

### Git Commits

| Hash | Message |
|------|---------|
| `94c3d65` | feat(engine): add server mode, video uploads and graceful shutdown |
| `21c142b` | feat(web): add browser build of the studio UI |
| `7d15000` | build(docker): add web and engine images with a compose template |
| `c7a5195` | fix(web): hide the desktop update check in the browser build |
| `365d62f` | ci: publish Docker images on release tags and build the web app |
| `cb38aae` | docs: document the Docker deployment and web app contracts |

### Testing

- [OK] Full stack through the web port: TTS, STT, dubbing, access rules, graceful stop, backup and restore
- [OK] studio-engine: 90 pass, 1 known failure

### Status

[OK] **Completed**

### Next Steps

- Run docker.yml manually on GitHub, then push a release tag
- Test docker-compose.gpu.yml on an NVIDIA machine


## Session 3: Docker images for ARM64 (v1.1.2)
<!-- trellis-session: v=2 fp=4ffc45e8d66e6ad0 -->

**Date**: 2026-12-25
**Task**: Docker images for ARM64 (v1.1.2)
**Branch**: `dev`

### Summary

Published linux/arm64 next to linux/amd64. sea-g2p is compiled in the engine image; AWS-LC jitter entropy is disabled because it aborted the engine under emulation. Verified with QEMU and GitHub ARM runners, not on real ARM hardware. Dia and Dia2 cannot be installed on ARM64.
Topics: [.trellis/research/web-docker/implement.md](../../research/web-docker/implement.md)

### Git Commits

(No commits - planning session)

### Status

[OK] **Completed**


## Session 4: Web sign-in page
<!-- trellis-session: v=2 fp=c6a140f9d909fb15 -->

**Date**: 2026-12-25
**Task**: Web sign-in page
**Branch**: `dev`

### Summary

Replaced nginx Basic Auth with an in-app sign-in page. nginx njs signs a 30-day HttpOnly cookie, so engine, .env and compose stay unchanged. Attempts are limited per address and in total. Sign-out only clears the browser cookie; changing the password ends every session.
Topics: [.trellis/research/web-docker/implement.md](../../research/web-docker/implement.md)

### Git Commits

(No commits - planning session)

### Status

[OK] **Completed**
