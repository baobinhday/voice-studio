"""Application configuration and directory layout for Voice Studio Engine."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    return Path(os.environ.get("VOICE_STUDIO_DATA_DIR", Path.home() / ".voice-studio")).expanduser()


def _default_hf_home() -> Path:
    return Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    ).expanduser()


def _default_sdk_dir() -> Path:
    explicit = os.environ.get("VOICE_STUDIO_SDK_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    sibling = Path(__file__).resolve().parent.parent.parent / "adapter-sdk"
    if (sibling / "pyproject.toml").is_file():
        return sibling
    return Path(__file__).resolve().parents[3] / "packages" / "adapter-sdk"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_prefix="VOICE_STUDIO_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 6868
    data_dir: Path = Field(default_factory=_default_data_dir)
    hf_home: Path = Field(default_factory=_default_hf_home)
    drivers_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "drivers"
    )
    sdk_dir: Path = Field(default_factory=_default_sdk_dir)
    idle_unload_sec: int = 300
    lan_mode: bool = False
    api_key_hash: str | None = None
    hf_token: str | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "studio.db"

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def envs_dir(self) -> Path:
        return self.data_dir / "envs"

    @property
    def runtimes_dir(self) -> Path:
        return self.data_dir / "runtimes"

    @property
    def native_workers_dir(self) -> Path:
        explicit = os.environ.get("VOICE_STUDIO_NATIVE_WORKERS_DIR", "").strip()
        if explicit:
            return Path(explicit).expanduser()
        bundled = Path(__file__).resolve().parent.parent / "native-workers"
        if bundled.exists():
            return bundled
        repo_target = Path(__file__).resolve().parents[3] / "packages" / "native-worker" / "target"
        release_dir = repo_target / "release"
        if release_dir.exists():
            return release_dir
        return repo_target / "debug"

    @property
    def adapters_dir(self) -> Path:
        return self.data_dir / "adapters"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def runtime_file(self) -> Path:
        return self.data_dir / "runtime.json"

    @property
    def network_file(self) -> Path:
        return self.data_dir / "network.json"

    def ensure_dirs(self) -> None:
        """Create required persistent directories if they do not exist."""
        for folder in (
            self.data_dir,
            self.voices_dir,
            self.outputs_dir,
            self.envs_dir,
            self.runtimes_dir,
            self.adapters_dir,
            self.logs_dir,
            self.hf_home,
        ):
            folder.mkdir(parents=True, exist_ok=True)
