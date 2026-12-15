"""Pure-stdlib .EPUB, .TXT, and .MD e-book chapter parser for Audiobook import."""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

MAX_BOOK_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_EPUB_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

_CHAPTER_LINE_RE = re.compile(
    r"^(?:#{1,3}\s+(.+)|((?:Chương|Phần|Hồi|Mục|Chapter|Part|Book|Prologue|Epilogue)"
    r"(?:\s+[\dIVXLCDM]+)?(?:\s*[:.\-–—]\s*.*)?))$",
    re.IGNORECASE,
)
_BLOCK_TAGS = frozenset(
    {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "br"}
)
_SKIP_TAGS = frozenset({"script", "style", "head", "title"})


class _XhtmlTextExtractor(HTMLParser):
    """Extract readable paragraphs and the first heading from EPUB XHTML content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_heading_tag: str | None = None
        self._heading_buf: list[str] = []
        self.first_heading: str = ""
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if low in _BLOCK_TAGS:
            self._parts.append("\n\n")
        if not self.first_heading and low in {"h1", "h2", "h3"}:
            self._in_heading_tag = low
            self._heading_buf = []

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if self._in_heading_tag == low:
            candidate = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if candidate and not self.first_heading:
                self.first_heading = candidate
            self._in_heading_tag = None
            self._heading_buf = []
        if low in _BLOCK_TAGS and low != "br":
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading_tag is not None:
            self._heading_buf.append(data)
        self._parts.append(data)

    def extracted_text(self) -> str:
        joined = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in joined.splitlines()]
        collapsed = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _is_safe_zip_member(member: str) -> bool:
    norm = posixpath.normpath(member.replace("\\", "/"))
    return bool(norm and not norm.startswith("/") and not norm.startswith(".."))


def _split_oversized_block(text: str, limit: int = 8000) -> list[str]:
    if len(text) <= 15000:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if current and current_len + len(p) + 2 > limit:
            chunks.append("\n\n".join(current))
            current = [p]
            current_len = len(p)
        else:
            current.append(p)
            current_len += len(p) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [text]


def _parse_plain_text_book(stem: str, raw_bytes: bytes) -> dict[str, Any]:
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    normalized = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("Uploaded book file contains no readable text")

    chapters: list[dict[str, str]] = []
    current_title: str | None = None
    buffer: list[str] = []

    def _flush(title: str | None, lines: list[str]) -> None:
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if not body:
            return
        resolved_title = title or ("Mở đầu" if chapters else stem or "Chapter 1")
        chapters.append({"title": resolved_title, "text": body})

    for line in normalized.splitlines():
        stripped = line.strip()
        match = _CHAPTER_LINE_RE.match(stripped) if stripped else None
        if match and len(stripped) <= 120:
            _flush(current_title, buffer)
            buffer = []
            current_title = (match.group(1) or match.group(2) or stripped).lstrip("#").strip()
            continue
        buffer.append(line)

    _flush(current_title, buffer)

    if not chapters:
        raise ValueError("No readable chapters found in text file")

    if len(chapters) == 1 and len(chapters[0]["text"]) > 15000:
        parts = _split_oversized_block(chapters[0]["text"])
        chapters = [
            {"title": f"Part {idx}", "text": part} for idx, part in enumerate(parts, start=1)
        ]

    return {
        "title": stem or "Audiobook",
        "author": "Voice Studio",
        "chapters": chapters,
    }


def _parse_epub_book(stem: str, raw_bytes: bytes) -> dict[str, Any]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid EPUB archive") from exc

    with zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > MAX_EPUB_UNCOMPRESSED_BYTES:
            raise ValueError("EPUB archive exceeds uncompressed size safety limit")

        members = {info.filename: info for info in zf.infolist() if _is_safe_zip_member(info.filename)}
        container_bytes = zf.read("META-INF/container.xml") if "META-INF/container.xml" in members else None
        opf_path: str | None = None
        if container_bytes:
            c_root = ET.fromstring(container_bytes)
            for elem in c_root.iter():
                if _local_tag(elem.tag) == "rootfile":
                    candidate = elem.attrib.get("full-path")
                    if candidate and candidate in members:
                        opf_path = candidate
                        break

        if opf_path is None:
            opf_path = next((name for name in members if name.lower().endswith(".opf")), None)
        if opf_path is None:
            raise ValueError("EPUB package metadata (.opf) not found")

        opf_dir = posixpath.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))

        book_title = stem or "Audiobook"
        book_author = "Voice Studio"
        manifest: dict[str, tuple[str, str]] = {}
        spine_ids: list[str] = []
        toc_id: str | None = None

        for elem in opf_root.iter():
            tag = _local_tag(elem.tag)
            if tag == "title" and (elem.text or "").strip():
                book_title = (elem.text or "").strip()
            elif tag == "creator" and (elem.text or "").strip():
                book_author = (elem.text or "").strip()
            elif tag == "item":
                item_id = elem.attrib.get("id", "")
                href = elem.attrib.get("href", "")
                media_type = elem.attrib.get("media-type", "")
                if item_id and href:
                    manifest[item_id] = (href, media_type)
            elif tag == "spine":
                toc_id = elem.attrib.get("toc")
            elif tag == "itemref":
                idref = elem.attrib.get("idref", "")
                if idref:
                    spine_ids.append(idref)

        ncx_labels: dict[str, str] = {}
        ncx_rel = manifest.get(toc_id, ("", ""))[0] if toc_id else ""
        if not ncx_rel:
            ncx_rel = next(
                (href for href, mtype in manifest.values() if "ncx" in mtype.lower() or href.lower().endswith(".ncx")),
                "",
            )
        if ncx_rel:
            ncx_full = posixpath.normpath(posixpath.join(opf_dir, ncx_rel)) if opf_dir else posixpath.normpath(ncx_rel)
            if ncx_full in members:
                ncx_dir = posixpath.dirname(ncx_full)
                ncx_root = ET.fromstring(zf.read(ncx_full))
                for elem in ncx_root.iter():
                    if _local_tag(elem.tag) != "navpoint":
                        continue
                    label_text = ""
                    src_href = ""
                    for child in elem.iter():
                        ctag = _local_tag(child.tag)
                        if ctag == "text" and (child.text or "").strip() and not label_text:
                            label_text = (child.text or "").strip()
                        elif ctag == "content" and child.attrib.get("src"):
                            src_href = child.attrib["src"].split("#", 1)[0]
                    if label_text and src_href:
                        resolved = (
                            posixpath.normpath(posixpath.join(ncx_dir, src_href))
                            if ncx_dir
                            else posixpath.normpath(src_href)
                        )
                        ncx_labels.setdefault(resolved, label_text)

        chapters: list[dict[str, str]] = []
        for idref in spine_ids:
            href, media_type = manifest.get(idref, ("", ""))
            if not href:
                continue
            if media_type and "html" not in media_type.lower() and "xml" not in media_type.lower():
                continue
            full_path = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
            if full_path not in members:
                continue

            raw_html = zf.read(full_path).decode("utf-8", errors="replace")
            parser = _XhtmlTextExtractor()
            parser.feed(raw_html)
            parser.close()
            text = parser.extracted_text()
            if len(re.sub(r"\s+", "", text)) < 15:
                continue

            chap_title = (
                ncx_labels.get(full_path)
                or parser.first_heading
                or f"Chapter {len(chapters) + 1}"
            )
            chapters.append({"title": chap_title, "text": text})

        if not chapters:
            raise ValueError("No readable text chapters found in EPUB")

        return {
            "title": book_title,
            "author": book_author,
            "chapters": chapters,
        }


def parse_ebook_bytes(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Parse an uploaded .epub, .txt, or .md file into book metadata and chapter entries."""
    if len(raw_bytes) > MAX_BOOK_UPLOAD_BYTES:
        raise ValueError("Book file exceeds 25 MB limit")

    path = Path(filename or "book.txt")
    suffix = path.suffix.lower()
    stem = path.stem.strip()

    if suffix == ".epub":
        return _parse_epub_book(stem, raw_bytes)
    if suffix in {".txt", ".md", ".markdown"}:
        return _parse_plain_text_book(stem, raw_bytes)
    raise ValueError("Unsupported book format; upload .epub, .txt, or .md")
