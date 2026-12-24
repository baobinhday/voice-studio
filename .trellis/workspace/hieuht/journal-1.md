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
