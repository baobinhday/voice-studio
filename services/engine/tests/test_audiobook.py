"""Tests for Audiobook e-book parsing (.epub/.txt/.md), cover art, chapter pauses, and .m4b/.mp3 export."""

from __future__ import annotations

import base64
import io
import shutil
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.models import ModelRecord, VoiceProfile
from app.main import create_app
from app.media.book_parser import parse_ebook_bytes

MOCK_AB_ADAPTER = '''
import math
from pathlib import Path
import struct
import wave
from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

class Adapter(BaseTTSAdapter):
    def load(self, model_dir: str, device: str, config: dict) -> None:
        self._dir = model_dir

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        sr = 24000
        duration = 0.25
        count = int(sr * duration)
        frames = struct.pack(
            "<" + "h" * count,
            *[int(5000 * math.sin(2.0 * math.pi * 260.0 * i / sr)) for i in range(count)],
        )
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(frames)
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=duration)

    def unload(self) -> None:
        pass
'''


def _make_tiny_png_bytes() -> bytes:
    """Create a valid 2x2 RGB PNG image using pure stdlib."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join([b"\x00" + b"\x4f\x5e\xe8" * 2 for _ in range(2)])
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )


def _make_synthetic_epub_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            "</container>",
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>Dế Mèn Phiêu Lưu Ký</dc:title><dc:creator>Tô Hoài</dc:creator>"
            "</metadata>"
            "<manifest>"
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
            '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine toc="ncx"><itemref idref="ch1"/><itemref idref="ch2"/></spine>'
            "</package>",
        )
        zf.writestr(
            "OEBPS/toc.ncx",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">'
            "<navMap>"
            '<navPoint id="n1"><navLabel><text>Chương 1: Tôi sống độc lập</text></navLabel><content src="ch1.xhtml"/></navPoint>'
            '<navPoint id="n2"><navLabel><text>Chương 2: Bài học đầu tiên</text></navLabel><content src="ch2.xhtml"/></navPoint>'
            "</navMap></ncx>",
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            "<html><body><h1>Bỏ qua tiêu đề cũ</h1><p>Tôi sống độc lập từ thuở bé và khỏe mạnh lắm.</p></body></html>",
        )
        zf.writestr(
            "OEBPS/ch2.xhtml",
            "<html><body><p>Bởi tôi ăn uống điều độ và làm việc có chừng mực.</p></body></html>",
        )
    return buf.getvalue()


def test_parse_txt_markdown_and_epub_books() -> None:
    md_bytes = (
        b"# Chapter 1: Dawn\n\nFirst morning paragraph in the quiet studio.\n\n"
        b"## Chapter 2: Noon\n\nSecond afternoon paragraph follows smoothly.\n"
    )
    md_parsed = parse_ebook_bytes("story.md", md_bytes)
    assert md_parsed["title"] == "story"
    assert len(md_parsed["chapters"]) == 2
    assert md_parsed["chapters"][0]["title"] == "Chapter 1: Dawn"

    vi_txt = (
        "Chương 1: Khởi đầu\nNgày đầu tiên trời nắng đẹp.\n\n"
        "Chương 2: Hành trình\nMọi thứ bắt đầu rõ ràng hơn.\n"
    ).encode()
    vi_parsed = parse_ebook_bytes("tieu_thuyet.txt", vi_txt)
    assert len(vi_parsed["chapters"]) == 2
    assert vi_parsed["chapters"][1]["title"] == "Chương 2: Hành trình"

    epub_parsed = parse_ebook_bytes("de_men.epub", _make_synthetic_epub_bytes())
    assert epub_parsed["title"] == "Dế Mèn Phiêu Lưu Ký"
    assert epub_parsed["author"] == "Tô Hoài"
    assert len(epub_parsed["chapters"]) == 2
    assert epub_parsed["chapters"][0]["title"] == "Chương 1: Tôi sống độc lập"
    assert "khỏe mạnh lắm" in epub_parsed["chapters"][0]["text"]


@pytest.mark.asyncio
async def test_audiobook_import_cover_pauses_and_mp3_m4b_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg") or (
        "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").is_file() else None
    )
    drivers_dir = tmp_path / "drivers"
    mock_driver = drivers_dir / "mock_ab"
    mock_driver.mkdir(parents=True)
    (mock_driver / "manifest.yaml").write_text(
        "id: mock-ab\nname: Mock AB\ntask: tts\npython: '3.12'\n",
        encoding="utf-8",
    )
    (mock_driver / "adapter.py").write_text(MOCK_AB_ADAPTER, encoding="utf-8")
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf", drivers_dir=drivers_dir)
    app = create_app(cfg)

    async def _fake_ensure_env(_driver, _hw):  # type: ignore[no-untyped-def]
        return Path(sys.executable)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)

        async with app.state.db.session_factory() as session:
            model = ModelRecord(
                hf_repo_id="mock/ab-tts",
                task_type="tts",
                driver_id="mock-ab",
                local_path=str(tmp_path),
            )
            voice = VoiceProfile(name="Narrator", language="vi")
            session.add_all([model, voice])
            await session.commit()
            await session.refresh(model)
            await session.refresh(voice)

        # 1. Import EPUB and Markdown via /api/v1/audiobook/import
        epub_res = await client.post(
            "/api/v1/audiobook/import",
            files={"file": ("de_men.epub", _make_synthetic_epub_bytes(), "application/epub+zip")},
        )
        assert epub_res.status_code == 200
        epub_body = epub_res.json()
        assert epub_body["title"] == "Dế Mèn Phiêu Lưu Ký"
        assert epub_body["chapters_count"] == 2

        # 2. Invalid cover image returns 400
        bad_cover = await client.post(
            "/api/v1/audiobook/export",
            json={
                "title": "Bad Cover Book",
                "chapters": [{"title": "Ch 1", "text": "Hello world."}],
                "default_model_id": model.id,
                "cover_image_base64": "data:image/png;base64,not-a-valid-png",
            },
        )
        assert bad_cover.status_code == 400

        if not ffmpeg_bin:
            return

        cover_b64 = "data:image/png;base64," + base64.b64encode(_make_tiny_png_bytes()).decode("ascii")
        for fmt in ("m4b", "mp3"):
            exp = await client.post(
                "/api/v1/audiobook/export",
                json={
                    "title": "Dế Mèn Phiêu Lưu Ký",
                    "author": "Tô Hoài",
                    "default_model_id": model.id,
                    "default_voice_id": voice.id,
                    "default_speed": 1.1,
                    "sentence_pause_sec": 0.25,
                    "newline_pause_sec": 0.4,
                    "chapter_pause_sec": 0.5,
                    "speak_chapter_title": True,
                    "normalize_lufs": None,
                    "output_format": fmt,
                    "cover_image_base64": cover_b64,
                    "chapters": [
                        {"title": "Chương 1", "text": "Đoạn một. Đoạn hai."},
                        {"title": "Chương 2", "text": "Đoạn ba."},
                    ],
                },
            )
            assert exp.status_code == 200
            data = exp.json()
            assert data["format"] == fmt
            assert data["has_cover"] is True
            assert data["filename"].endswith(f".{fmt}")
            assert Path(data["audio_path"]).is_file()
            markers = data["chapters"]
            assert len(markers) == 2
            assert markers[1]["start_sec"] >= markers[0]["end_sec"] + 0.45

        assert not any(p.name.startswith(".ab_") for p in cfg.outputs_dir.iterdir())
