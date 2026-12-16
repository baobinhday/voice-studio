"""Isolated subprocess entrypoint for interruptible Hugging Face downloads."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any


class _NullTqdmFile:
    """Silent writable sink so tqdm updates track bytes without writing to stderr."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


_NULL_TQDM_FILE = _NullTqdmFile()


def _classify_bar_kind(desc: str, unit: str) -> str:
    lower_desc = desc.lower()
    if "downloading bytes" in lower_desc:
        return "transfer"
    if "reconstruct" in lower_desc:
        return "xet_reconstruct"
    if unit == "B":
        return "file_bytes"
    return "files"


def main() -> int:
    """Read one JSON job config from stdin and stream tqdm JSON progress on stdout."""
    raw = sys.stdin.readline()
    if not raw:
        return 2
    config = json.loads(raw)

    # Force tqdm progress bars ON even when stdin/stdout/stderr are pipes, and redirect
    # accidental library prints away from the JSON-line IPC channel.
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    if config.get("disable_xet"):
        os.environ["HF_HUB_DISABLE_XET"] = "1"

    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    write_lock = threading.Lock()

    def emit(payload: dict[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"))
        with write_lock:
            real_stdout.write(line + "\n")
            real_stdout.flush()

    from huggingface_hub import constants as hf_constants
    from huggingface_hub import snapshot_download
    from tqdm import tqdm as StdTqdm

    if config.get("disable_xet"):
        hf_constants.HF_HUB_DISABLE_XET = True

    bar_seq_lock = threading.Lock()
    bar_seq = 0

    def next_bar_id() -> int:
        nonlocal bar_seq
        with bar_seq_lock:
            bar_seq += 1
            return bar_seq

    class _SubprocessTqdm(StdTqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("name", None)
            kwargs.pop("log_level", None)
            kwargs["disable"] = False
            kwargs["file"] = _NULL_TQDM_FILE
            kwargs.setdefault("mininterval", 0.15)

            desc = str(kwargs.get("desc", "") or "")
            unit = str(kwargs.get("unit", "") or "")
            self._bar_id = next_bar_id()
            self._bar_kind = _classify_bar_kind(desc, unit)
            self._last_ipc_ts = 0.0
            super().__init__(*args, **kwargs)
            self._emit_bar(force=True)

        def _emit_bar(self, *, force: bool = False) -> None:
            now = time.monotonic()
            n = float(self.n or 0)
            total = float(self.total or 0)
            done = total > 0 and n >= total
            if not force and not done and (now - self._last_ipc_ts) < 0.15:
                return
            self._last_ipc_ts = now
            emit(
                {
                    "type": "bar",
                    "bar_id": self._bar_id,
                    "bar_kind": self._bar_kind,
                    "n": n,
                    "total": total,
                }
            )

        def update(self, n: float | None = 1) -> bool | None:
            res = super().update(n)
            self._emit_bar()
            return res

        def refresh(self, *args: Any, **kwargs: Any) -> None:
            super().refresh(*args, **kwargs)
            self._emit_bar()

        def close(self) -> None:
            self._emit_bar(force=True)
            super().close()

    snapshot_kwargs: dict[str, Any] = {
        "repo_id": config["repo_id"],
        "revision": config.get("revision"),
        "cache_dir": config["cache_dir"],
        "token": config.get("token"),
        "max_workers": 4,
        "etag_timeout": 20.0,
        "tqdm_class": _SubprocessTqdm,
    }
    allow_patterns = config.get("allow_patterns")
    if allow_patterns:
        snapshot_kwargs["allow_patterns"] = allow_patterns

    try:
        local_path = str(snapshot_download(**snapshot_kwargs))
    except Exception as exc:  # noqa: BLE001
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        emit(
            {
                "type": "error",
                "error": str(exc),
                "error_type": type(exc).__name__,
                "status_code": status_code,
            }
        )
        return 1

    emit({"type": "done", "local_path": local_path})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
