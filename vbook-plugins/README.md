# Plugin vBook cho Voice Studio

Nghe truyện trong vBook bằng giọng đọc của Voice Studio.

## Cài đặt

1. Trong vBook, mở phần kho tiện ích mở rộng (Extensions → Repository), thêm địa chỉ này rồi cài **Voice Studio TTS**:

   ```text
   https://raw.githubusercontent.com/baobinhday/voice-studio/dev/vbook-plugins/plugins_list.json
   ```

2. Mở phần cài đặt của plugin và điền:
   - **Địa chỉ API**: địa chỉ Voice Studio mà điện thoại mở được, kết thúc bằng `/v1`.
   - **API key**: tạo ở trang **API & MCP** của Voice Studio.
   - **Model TTS**: chỉ hiện giọng có sẵn của model này. Để trống thì hiện giọng của mọi model và cả giọng đã clone.
3. Trong phần TTS của vBook, chọn **Voice Studio TTS**, rồi chọn giọng đọc.

Trong **ADVANCED OPTIONS**, chỉ mục xử lý văn bản tiếng Việt có tác dụng với Voice Studio. Các mục còn lại dành cho máy chủ `audio.cpp`.

## Khi sửa plugin

vBook cài từ `plugin.zip`, nên sau mỗi lần sửa cần:

1. Tăng `version` trong cả `voice-studio-tts/plugin.json` và `plugins_list.json`.
2. Đóng gói lại:

   ```bash
   cd vbook-plugins/voice-studio-tts
   rm -f plugin.zip && zip -rX plugin.zip plugin.json icon.png LICENSE src
   ```

## Nguồn

Plugin này sửa từ [`tts-openai`](https://github.com/phineas-pta/my-vbook-ext/tree/main/tts-openai) của phineas-pta (giấy phép MIT). Xem [LICENSE](voice-studio-tts/LICENSE).
