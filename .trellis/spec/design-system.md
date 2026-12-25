# Design system

Nguồn gốc của token là `apps/desktop/src/index.css`. Nền tảng: HeroUI v3 (`@heroui/react`, `@heroui/styles`), Tailwind CSS 4, icon `lucide-react`.

## Màu

| Biến | Light | Dark | Dùng cho |
|---|---|---|---|
| `--background` | `#fafafb` | `#0c1018` | Nền ứng dụng |
| `--foreground` | `#181c26` | `#eef1f7` | Chữ chính |
| `--surface` | `#ffffff` | `#141a26` | Card, popover |
| `--surface-secondary` | `#f3f4f6` | `#1b2232` | Vùng phụ |
| `--surface-tertiary` | `#e6e9ef` | `#252e42` | Vùng nhấn nhẹ |
| `--muted` | `#5c6578` | `#98a2b7` | Chữ phụ |
| `--accent` | `#4f5ee8` | `#6675ff` | Hành động chính, focus |
| `--separator` | `rgba(15,23,42,.08)` | `rgba(255,255,255,.08)` | Đường phân cách |

Ô nhập dùng nhóm `--field-*`; thanh bên dùng nhóm `--sidebar-*`. Trong component dùng class ngữ nghĩa (`text-foreground`, `text-muted`, `text-accent`, `text-danger`), không viết mã hex.

Theme: `useThemeStore` gắn class `light`/`dark` và `data-theme` lên `<html>`. Màu mới phải có đủ hai giá trị.

## Chữ và hình khối

- Font: Inter, dự phòng font hệ thống. Giao diện dày: phần lớn dùng `text-xs`, `text-[11px]`, `text-sm`.
- `--radius: 0.25rem`, `--field-radius: 0.375rem`. Card thường dùng `rounded-xl` hoặc `rounded-lg`; pill dùng `rounded-full`.
- Ô nhập cao `2.25rem`. Khoảng cách phổ biến: `gap-1.5`, `gap-2`, `gap-3`; padding card `p-3` đến `p-4`.

## Tương tác

- Trạng thái hover và focus của field đã định nghĩa trong `index.css`; không ghi đè từng nơi.
- Chuyển động ngắn (150–220 ms). `prefers-reduced-motion` tắt animation toàn cục, animation mới phải tuân theo.

## 6 trạng thái UI bắt buộc

Theo `AGENTS.md`, mỗi màn hình có đủ: Normal, Loading, Empty, Error (có cách thử lại), Validation, Responsive.

- Loading: `AGENTS.md` yêu cầu Skeleton, nhưng phần lớn code dùng `Spinner`; mẫu Skeleton ở `features/auth/SignInPage.tsx`. Màn hình mới theo quy tắc Skeleton; không cần đổi hàng loạt màn hình cũ.
- Responsive: `AGENTS.md` yêu cầu kiểm tra 390px và 1280px, trong khi cửa sổ Tauri có `minWidth: 960`. Luôn kiểm tra 960px và 1280px; 390px chỉ xem được khi chạy trên trình duyệt.

Kiểm chứng: `npm run build:desktop`, rồi xem ở cả hai theme và ít nhất hai ngôn ngữ (chuỗi tiếng Việt thường dài hơn tiếng Anh).
