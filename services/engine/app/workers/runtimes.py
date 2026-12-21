"""Local model format detection, native worker binary lookup, and on-demand runtime manager."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import shutil
import struct
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx

from ..config import Settings

logger = logging.getLogger(__name__)

ModelFormat = Literal["onnx", "gguf", "ggml_whisper", "ctranslate2", "pytorch", "unknown"]

GGML_MAGIC_HEADERS: tuple[bytes, ...] = (b"lmgg", b"ggml", b"ggjt", b"ggmf", b"ggla")

NATIVE_BINARY_FORMATS: dict[str, frozenset[ModelFormat]] = {
    "vs-worker-onnx": frozenset({"onnx"}),
    "vs-worker-whisper": frozenset({"ggml_whisper"}),
    "vs-worker-gguf": frozenset({"gguf"}),
}

_SHA256_CHUNK_SIZE = 1024 * 1024
_MAX_SCAN_DEPTH = 3


def _has_ggml_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            header = fh.read(4)
    except OSError:
        return False
    return header in GGML_MAGIC_HEADERS


def _is_audiocpp_gguf(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            header = fh.read(1024)
    except OSError:
        return False
    return header.startswith(b"GGUF") and b"audiocpp" in header


def _iter_files_bounded(root: Path, max_depth: int = _MAX_SCAN_DEPTH) -> list[Path]:
    found: list[Path] = []
    if root.is_file():
        return [root]
    if not root.is_dir():
        return found

    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.parts) - root_depth
        if depth >= max_depth:
            dirnames.clear()
        for name in filenames:
            found.append(current / name)
    return found


def detect_local_model_format(model_dir: str | Path) -> ModelFormat:
    """Inspect files and magic bytes inside model_dir to determine its runtime weight format."""
    root = Path(model_dir)
    if not root.exists():
        return "unknown"

    files = _iter_files_bounded(root)
    if not files:
        return "unknown"

    lower_names = {p.name.lower() for p in files}
    lower_exts = {p.suffix.lower() for p in files}

    if any(p.suffix.lower() == ".gguf" and not _is_audiocpp_gguf(p) for p in files):
        return "gguf"

    has_ct2_vocab = "vocabulary.json" in lower_names or "vocabulary.txt" in lower_names
    if "model.bin" in lower_names and has_ct2_vocab:
        return "ctranslate2"

    for path in files:
        low = path.name.lower()
        if low.endswith(".bin") and (low.startswith("ggml-") or _has_ggml_magic(path)):
            return "ggml_whisper"

    if ".onnx" in lower_exts:
        return "onnx"

    if lower_exts & {".safetensors", ".pt", ".pth", ".ckpt", ".bin"}:
        return "pytorch"

    return "unknown"


def is_vieneu_v3_onnx_dir(model_dir: str | Path) -> bool:
    """Return True when model_dir contains VieNeu-TTS v3 Turbo/Nano ONNX graphs."""
    root = Path(model_dir)
    if not root.exists():
        return False
    return any(
        (root / rel).is_file()
        for rel in (
            "onnx_update/vieneu_prefill.onnx",
            "onnx_int8/vieneu_prefill.onnx",
            "onnx/vieneu_prefill.onnx",
            "vieneu_prefill.onnx",
        )
    )


def is_format_compatible_with_native_binary(native_binary: str, fmt: ModelFormat) -> bool:
    """Return True if the detected local model format can be executed by native_binary."""
    stem = Path(native_binary).name
    if stem.lower().endswith(".exe"):
        stem = stem[:-4]
    allowed = NATIVE_BINARY_FORMATS.get(stem)
    if allowed is None:
        return fmt in {"onnx", "gguf", "ggml_whisper"}
    return fmt in allowed


def _exe_name(binary_name: str) -> str:
    if sys.platform == "win32" and not binary_name.lower().endswith(".exe"):
        return f"{binary_name}.exe"
    return binary_name


def resolve_native_binary(binary_name: str, settings: Settings) -> Path | None:
    """Locate a compiled native worker binary from env override, bundle dir, runtimes, or PATH."""
    stem = Path(binary_name).name
    if stem.lower().endswith(".exe"):
        stem = stem[:-4]
    env_key = f"VOICE_STUDIO_NATIVE_WORKER_BIN_{stem.upper().replace('-', '_')}"
    explicit = os.environ.get(env_key, "").strip()
    if explicit:
        explicit_path = Path(explicit).expanduser()
        if explicit_path.is_file():
            return explicit_path

    exe = _exe_name(stem)
    candidates = (
        settings.native_workers_dir / exe,
        settings.runtimes_dir / "bin" / exe,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    found = shutil.which(exe)
    return Path(found) if found else None


def _is_macho_dsym(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(16)
    except OSError:
        return False
    if len(hdr) < 16:
        return False
    magic = hdr[:4]
    if magic in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe"):
        return int(struct.unpack("<I", hdr[12:16])[0]) == 10
    if magic in (b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce"):
        return int(struct.unpack(">I", hdr[12:16])[0]) == 10
    return False


def _parse_ort_semver(path: Path) -> tuple[int, int, int]:
    low = path.name.lower()
    idx = low.find("onnxruntime")
    if idx < 0:
        return (0, 0, 0)
    tail = low[idx + len("onnxruntime") :]
    nums = [int(n) for n in re.findall(r"\d+", tail)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def resolve_ort_dylib(settings: Settings) -> Path | None:
    """Locate dynamic ONNX Runtime shared library from ORT_DYLIB_PATH or runtimes/onnxruntime."""
    explicit = os.environ.get("ORT_DYLIB_PATH", "").strip()
    if explicit:
        explicit_path = Path(explicit).expanduser()
        if explicit_path.is_file():
            return explicit_path

    ort_dir = settings.runtimes_dir / "onnxruntime"
    if not ort_dir.is_dir():
        return None

    if sys.platform == "darwin":
        patterns = ("libonnxruntime*.dylib", "*.dylib")
    elif sys.platform == "win32":
        patterns = ("onnxruntime.dll", "*onnxruntime*.dll")
    else:
        patterns = ("libonnxruntime.so*", "libonnxruntime*.so*")

    candidates: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for match in ort_dir.rglob(pattern):
            low = match.name.lower()
            if (
                match.is_file()
                and match not in seen
                and "onnxruntime" in low
                and "providers" not in low
                and not (low.endswith(".dylib") and _is_macho_dsym(match))
            ):
                seen.add(match)
                candidates.append(match)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (-_parse_ort_semver(p)[0], -_parse_ort_semver(p)[1], -_parse_ort_semver(p)[2], str(p)))
    return candidates[0]


def _is_espeak_lib_file(path: Path) -> bool:
    low = path.name.lower()
    if low.endswith((".a", ".lib", ".py")):
        return False
    if low.endswith(".dylib") and _is_macho_dsym(path):
        return False
    return (low.startswith("libespeak-ng") or low.startswith("espeak-ng")) and (
        low.endswith((".dylib", ".dll")) or ".so" in low
    )


def resolve_espeak_ng_dylib(settings: Settings) -> tuple[Path | None, Path | None]:
    """Locate dynamic libespeak-ng shared library and optional espeak-ng-data parent directory."""
    explicit_lib = os.environ.get("ESPEAK_NG_DYLIB_PATH", "").strip()
    explicit_data = os.environ.get("ESPEAK_NG_DATA_PATH", "").strip()
    data_path: Path | None = None
    if explicit_data:
        cand_data = Path(explicit_data).expanduser()
        if cand_data.is_dir():
            data_path = cand_data

    if explicit_lib:
        cand_lib = Path(explicit_lib).expanduser()
        if cand_lib.is_file():
            if data_path is None and (cand_lib.parent / "espeak-ng-data").is_dir():
                data_path = cand_lib.parent
            return cand_lib, data_path

    if sys.platform == "darwin":
        lib_names = ("libespeak-ng.dylib", "libespeak-ng.1.dylib")
        os_paths = (
            Path("/opt/homebrew/lib/libespeak-ng.dylib"),
            Path("/usr/local/lib/libespeak-ng.dylib"),
        )
    elif sys.platform == "win32":
        lib_names = ("espeak-ng.dll", "libespeak-ng.dll")
        os_paths = (
            Path(r"C:\Program Files\eSpeak NG\libespeak-ng.dll"),
            Path(r"C:\Program Files\eSpeak NG\espeak-ng.dll"),
        )
    else:
        lib_names = ("libespeak-ng.so.1", "libespeak-ng.so")
        os_paths = (
            Path("/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1"),
            Path("/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1"),
            Path("/usr/lib/libespeak-ng.so.1"),
        )

    espeak_dir = settings.runtimes_dir / "espeak-ng"
    if espeak_dir.is_dir():
        if data_path is None and (espeak_dir / "espeak-ng-data").is_dir():
            data_path = espeak_dir
        for name in lib_names:
            cand = espeak_dir / name
            if cand.is_file():
                return cand, data_path
        fallback_libs = [p for p in _iter_files_bounded(espeak_dir) if _is_espeak_lib_file(p)]
        if fallback_libs:
            fallback_libs.sort(
                key=lambda p: (
                    not p.name.lower().startswith("libespeak-ng"),
                    len(p.name),
                    str(p),
                )
            )
            return fallback_libs[0], data_path

    for cand in os_paths:
        if cand.is_file():
            return cand, data_path
    return None, data_path


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Stream-hash path with SHA-256 and compare in constant time."""
    expected = expected_sha256.strip().lower()
    if not expected:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_SHA256_CHUNK_SIZE):
            digest.update(chunk)
    return hmac.compare_digest(digest.hexdigest().lower(), expected)


def _extract_archive_safe(archive_path: Path, dest_dir: Path) -> None:
    """Extract .zip or .tar.* archive while preventing path traversal outside dest_dir."""
    dest_resolved = dest_dir.resolve()
    name_lower = archive_path.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.infolist():
                target = (dest_resolved / member.filename).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"unsafe path in zip archive: {member.filename}")
            zf.extractall(dest_resolved)
        return

    if name_lower.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")):
        with tarfile.open(archive_path) as tf:
            for member in tf.getmembers():
                target = (dest_resolved / member.name).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"unsafe path in tar archive: {member.name}")
            tf.extractall(dest_resolved)
        return

    # Single bare binary / dylib file
    dest_resolved.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archive_path, dest_resolved / archive_path.name)


class RuntimeManager:
    """Downloads, SHA-256 verifies, and installs optional dynamic runtimes into data_dir/runtimes."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, runtime_id: str) -> asyncio.Lock:
        if runtime_id not in self._locks:
            self._locks[runtime_id] = asyncio.Lock()
        return self._locks[runtime_id]

    def runtime_dir(self, runtime_id: str) -> Path:
        return self._settings.runtimes_dir / runtime_id

    def is_installed(self, runtime_id: str, version: str) -> bool:
        target = self.runtime_dir(runtime_id)
        marker = target / ".installed"
        return (
            target.is_dir()
            and marker.is_file()
            and marker.read_text(encoding="utf-8").strip() == version
        )

    async def ensure_runtime(
        self,
        runtime_id: str,
        *,
        version: str,
        url: str,
        expected_sha256: str,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> Path | None:
        """Install runtime into runtimes_dir/runtime_id with SHA-256 verification; returns None on failure."""
        if not expected_sha256.strip():
            logger.warning("Refusing to download runtime '%s' without SHA-256 digest", runtime_id)
            return None

        async with self._lock_for(runtime_id):
            if self.is_installed(runtime_id, version):
                return self.runtime_dir(runtime_id)

            self._settings.runtimes_dir.mkdir(parents=True, exist_ok=True)
            parsed = urlparse(url)
            filename = Path(parsed.path).name or f"{runtime_id}.bin"
            tmp_archive = self._settings.runtimes_dir / f".{runtime_id}_{version}.download_{filename}"
            staging_dir = self._settings.runtimes_dir / f".{runtime_id}_{version}.staging"
            final_dir = self.runtime_dir(runtime_id)

            try:
                async with (
                    httpx.AsyncClient(follow_redirects=True, timeout=120.0) as client,
                    client.stream("GET", url) as resp,
                ):
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or 0)
                    downloaded = 0
                    with tmp_archive.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(_SHA256_CHUNK_SIZE):
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if on_progress is not None:
                                on_progress(downloaded, total)

                if not verify_file_sha256(tmp_archive, expected_sha256):
                    logger.warning("SHA-256 mismatch for runtime '%s' (%s)", runtime_id, version)
                    return None

                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
                staging_dir.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(_extract_archive_safe, tmp_archive, staging_dir)
                (staging_dir / ".installed").write_text(version, encoding="utf-8")

                if final_dir.exists():
                    shutil.rmtree(final_dir, ignore_errors=True)
                staging_dir.replace(final_dir)
                return final_dir
            except Exception as exc:  # noqa: BLE001 - safe fallback to CPU/Python runtime
                logger.warning("Failed to install runtime '%s' (%s): %s", runtime_id, version, exc)
                return None
            finally:
                tmp_archive.unlink(missing_ok=True)
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
