# Desktop (`apps/desktop`)

## Rust shell (`src-tauri`)

- `sidecar.rs`: chọn cổng từ `network.json` (thử tối đa 18 cổng liên tiếp), spawn engine, chờ `/health` tối đa khoảng 30 giây, tắt bằng `/system/shutdown` rồi mới kill sau 3 giây.
- Truyền `VOICE_STUDIO_PARENT_PID` để engine tự tắt khi desktop chết. Đường dẫn binary đi kèm truyền qua `VOICE_STUDIO_*_BIN`, `VOICE_STUDIO_NATIVE_WORKERS_DIR`, `VOICE_STUDIO_DRIVERS_DIR`, `VOICE_STUDIO_SDK_DIR`.
- Tìm binary theo thứ tự: biến môi trường, binary đi kèm, bản build trong repo. Giữ `sidecar.rs` và `packages/mcp-bridge/src/lib.rs` khớp nhau vì logic này bị lặp ở hai nơi.
- `dictation.rs`: `idle → recording → transcribing → idle`; phím mặc định `CommandOrControl+Shift+Space`. Cấu hình dictation chỉ ở bộ nhớ.
- `audio/mod.rs`: thu qua `cpal` trong thread riêng vì stream là `!Send`. Loopback chọn thiết bị **theo tên**; macOS cần cài thiết bị ảo như BlackHole.
- Không giữ `MutexGuard` khi gọi hàm khoá lại cùng mutex (`snapshot()`), vì `tokio::sync::Mutex` không tái nhập.

## React (`src`)

- Không dùng router: `useNavStore` (`app/nav.ts`) giữ tab đang mở và chuyển dữ liệu giữa các trang qua cặp `pending*` / `consume*`.
- Dữ liệu server dùng TanStack Query; trạng thái UI và tiến độ dùng Zustand. `useEngineEvents` nhận SSE rồi cập nhật store và `invalidateQueries`.
- Gọi engine qua `apiFetch` (`lib/api.ts`). Trong Tauri, request JSON đi qua command `engine_http_request` để tránh timeout 60 giây của WKWebView; request có `signal` hoặc body không phải chuỗi dùng `fetch`.
- `MissingModelsError` (HTTP 424) mở luồng cài bundle. HTTP 499 là huỷ, không báo lỗi.
- Mỗi tính năng một thư mục trong `features/`. Component dùng chung ở `components/`.

## Bản web (`apps/web`)

- Build từ chính `src` này với `VITE_WEB_APP="true"`; không tạo component riêng cho web.
- `isTauriRuntime()` quyết định tính năng cần hệ điều hành; `useServerMode()` quyết định phần mạng và lưu trữ. Không suy cái này từ cái kia: `npm run dev:web` là trình duyệt với engine thường.
- `useSessionStore` (`lib/session.ts`) quyết định hiện `SignInPage` hay workspace. Trạng thái `open` là không có đăng nhập: desktop và `npm run dev:web`. API trả 401 thì gọi `refreshSession()`.
- `navigator.clipboard`, `crypto.randomUUID`, `navigator.mediaDevices` không có ngoài HTTPS/`localhost`. Dùng `lib/webCompat.ts`, `useMicRecorder`, `MicUnavailableAlert`.
- Cửa sổ desktop rộng tối thiểu 960px, nhưng trình duyệt có thể là 390px. Trang mới phải kiểm tra ở cả hai.

## i18n

7 ngôn ngữ: `en`, `vi`, `zh`, `ja`, `ko`, `es`, `fr`. `en.ts` là gốc; kiểu `LocaleDict` khiến `tsc` báo lỗi nếu thiếu khoá, nên chuỗi mới phải thêm vào cả 7 file. Bản web chỉ đóng gói `en` và `vi`.

Kiểm chứng: `npm run build:desktop`, `npm run build:web`, `npm run check:rust`.
