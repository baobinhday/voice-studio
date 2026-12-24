# Spec kỹ thuật — Voice Studio Pro Max

Hợp đồng kỹ thuật bền vững của dự án, rút ra từ code ở phiên bản `1.1.0`. Đọc file này trước, rồi chỉ mở spec liên quan đến phần đang sửa.

Khi spec, `AGENTS.md`/`README.md` và code nói khác nhau về **hiện trạng**, code là căn cứ. Các chỗ lệch đã biết nằm ở [`../research/spec-code-drift.md`](../research/spec-code-drift.md); đó là ghi nhận, không phải quy tắc.

| Spec | Đọc khi |
|---|---|
| [architecture.md](./architecture.md) | Quyết định code thuộc tầng nào, thêm package, chạm ranh giới giữa các tiến trình |
| [engine.md](./engine.md) | Sửa `packages/studio-engine`: state, hàng đợi, model pool, SQLite, pipeline TTS/STT |
| [workers-and-drivers.md](./workers-and-drivers.md) | Thêm driver/model, sửa JSON-RPC, native worker hoặc `adapter-sdk` |
| [api-contracts.md](./api-contracts.md) | Thêm hoặc đổi REST, `/v1/*`, MCP, SSE, Tauri IPC |
| [security.md](./security.md) | Chạm input bên ngoài, đường dẫn file, LAN, API key, `trust_remote_code` |
| [desktop.md](./desktop.md) | Sửa `apps/desktop` (Rust shell hoặc React) |
| [design-system.md](./design-system.md) | Dựng hoặc sửa giao diện |
| [build-test-release.md](./build-test-release.md) | Chạy local, kiểm thử, CI, đóng gói, nâng phiên bản |
| [guides/](./guides/index.md) | Checklist tư duy trước khi code, không riêng cho dự án này |
