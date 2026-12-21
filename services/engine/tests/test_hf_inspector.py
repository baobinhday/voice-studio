"""Tests for HF Inspector repo normalization, routing, and security gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.routes_adapters import _evaluate_driver_host_status
from app.config import Settings
from app.core.events import EventBus
from app.core.hardware import HardwareProfile
from app.core.queue import PriorityJobQueue
from app.db.database import Database
from app.db.models import ModelRecord
from app.hf.catalog import get_compatible_catalog
from app.hf.downloader import (
    SecurityApprovalRequiredError,
    _DownloadProgressTracker,
    _make_progress_tqdm_class,
    install_hf_model_job,
)
from app.hf.inspector import (
    _select_driver,
    inspect_repo_sync,
    normalize_repo_id,
    resolve_preferred_driver_for_local_model,
    search_hf_models_sync,
)
from app.main import create_app
from app.workers.manager import load_driver_registry


@dataclass
class _FakeSibling:
    rfilename: str
    size: int


@dataclass
class _FakeModelInfo:
    id: str
    sha: str
    pipeline_tag: str | None
    tags: list[str]
    siblings: list[_FakeSibling] = field(default_factory=list)
    downloads: int = 0
    likes: int = 0


class _FakeHfApi:
    def __init__(self, info: _FakeModelInfo, search_models: list[_FakeModelInfo] | None = None) -> None:
        self._info = info
        self._search_models = search_models or []

    def model_info(self, repo_id: str, files_metadata: bool = True, token=None) -> _FakeModelInfo:  # type: ignore[no-untyped-def]
        return self._info

    def list_models(
        self,
        *,
        filter: str | None = None,
        search: str | None = None,
        pipeline_tag: str | None = None,
        sort: str | None = None,
        limit: int | None = None,
    ) -> list[_FakeModelInfo]:
        items = list(self._search_models)
        tag_filter = pipeline_tag or filter
        if tag_filter:
            items = [m for m in items if m.pipeline_tag == tag_filter]
        if search:
            q = search.lower()
            items = [m for m in items if q in m.id.lower() or any(q in t.lower() for t in m.tags)]
        if sort == "downloads":
            items.sort(key=lambda m: m.downloads, reverse=True)
        return items[:limit] if limit is not None else items

    def hf_hub_download(self, repo_id: str, filename: str, token=None) -> str:  # type: ignore[no-untyped-def]
        raise FileNotFoundError(filename)


def _mac_hardware() -> HardwareProfile:
    return HardwareProfile(
        os="darwin",
        arch="arm64",
        accelerators=["mlx", "mps", "cpu"],
        preferred_device="mps",
        preferred_drivers=["mlx-audio", "transformers", "onnx-gguf"],
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=16 * 1024**3,
        recommended_slot_mode="dual",
    )


def test_normalize_repo_id() -> None:
    assert normalize_repo_id("openai/whisper-large-v3-turbo") == "openai/whisper-large-v3-turbo"
    assert (
        normalize_repo_id("https://huggingface.co/mlx-community/Kokoro-82M-bf16/tree/main")
        == "mlx-community/Kokoro-82M-bf16"
    )
    with pytest.raises(ValueError):
        normalize_repo_id("https://example.com/foo/bar")
    with pytest.raises(ValueError):
        normalize_repo_id("invalid-repo")


def test_inspect_repo_mlx_and_trust_remote_code() -> None:
    hw = _mac_hardware()
    mlx_api = _FakeHfApi(
        _FakeModelInfo(
            id="mlx-community/Kokoro-82M-bf16",
            sha="abc123",
            pipeline_tag="text-to-speech",
            tags=["mlx", "text-to-speech"],
            siblings=[_FakeSibling("model.safetensors", 300_000_000)],
        )
    )
    res = inspect_repo_sync("mlx-community/Kokoro-82M-bf16", hw, api=mlx_api)  # type: ignore[arg-type]
    assert res.task_type == "tts"
    assert res.recommended_driver == "mlx-audio"
    assert res.security.badge == "verified_safe"
    assert not res.security.requires_trust_remote_code

    remote_api = _FakeHfApi(
        _FakeModelInfo(
            id="custom-org/custom-tts",
            sha="def456",
            pipeline_tag="text-to-speech",
            tags=["transformers"],
            siblings=[
                _FakeSibling("model.safetensors", 100_000),
                _FakeSibling("modeling_custom.py", 5_000),
            ],
        )
    )
    remote_res = inspect_repo_sync("custom-org/custom-tts", hw, api=remote_api)  # type: ignore[arg-type]
    assert remote_res.security.requires_trust_remote_code
    assert remote_res.security.badge == "requires_remote_code"
    assert remote_res.security.python_files == ["modeling_custom.py"]


@pytest.mark.asyncio
async def test_install_rejects_unapproved_remote_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw = _mac_hardware()
    remote_res = inspect_repo_sync(
        "custom-org/custom-tts",
        hw,
        api=_FakeHfApi(  # type: ignore[arg-type]
            _FakeModelInfo(
                id="custom-org/custom-tts",
                sha="def456",
                pipeline_tag="text-to-speech",
                tags=["transformers"],
                siblings=[_FakeSibling("modeling_custom.py", 1200)],
            )
        ),
    )
    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", lambda *args, **kwargs: remote_res)

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    bus = EventBus()
    queue = PriorityJobQueue(bus)

    with pytest.raises(SecurityApprovalRequiredError):
        await install_hf_model_job(
            repo_id="custom-org/custom-tts",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
        )
    await db.close()


def test_inspect_vieneu_tts_variants_route_to_vieneu_driver() -> None:
    hw = _mac_hardware()
    for repo in ("pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf", "pnnbao-ump/VieNeu-TTS"):
        api = _FakeHfApi(
            _FakeModelInfo(
                id=repo,
                sha="abc999",
                pipeline_tag="text-to-speech",
                tags=["text-to-speech"],
                siblings=[_FakeSibling("model.gguf", 250_000_000)],
            )
        )
        res = inspect_repo_sync(repo, hw, api=api)  # type: ignore[arg-type]
        assert res.task_type == "tts"
        assert res.recommended_driver == "vieneu-tts"


def _windows_cuda_hardware(vram_gb: int = 8) -> HardwareProfile:
    return HardwareProfile(
        os="windows",
        arch="amd64",
        accelerators=["cuda", "cpu"],
        preferred_device="cuda",
        preferred_drivers=["transformers", "onnx-gguf"],
        total_ram_bytes=32 * 1024**3,
        available_ram_bytes=20 * 1024**3,
        vram_bytes=vram_gb * 1024**3,
        recommended_slot_mode="dual",
    )


def _low_ram_cpu_hardware() -> HardwareProfile:
    return HardwareProfile(
        os="linux",
        arch="x86_64",
        accelerators=["cpu"],
        preferred_device="cpu",
        preferred_drivers=["onnx-gguf", "transformers"],
        total_ram_bytes=8 * 1024**3,
        available_ram_bytes=4 * 1024**3,
        vram_bytes=None,
        recommended_slot_mode="single",
    )


def test_catalog_filters_by_os_gpu_and_memory() -> None:
    mac_items = get_compatible_catalog(_mac_hardware())
    assert all(
        isinstance(item.get("github_url"), str)
        and str(item["github_url"]).startswith("https://github.com/")
        for item in mac_items
    )
    mac_repos = {item["repo_id"] for item in mac_items}
    assert "mlx-community/Kokoro-82M-bf16" in mac_repos
    assert "mlx-community/whisper-large-v3-turbo" in mac_repos
    assert "mlx-community/OmniVoice-8bit" in mac_repos
    assert "mlx-community/VoxCPM2-4bit" in mac_repos
    assert "k2-fsa/OmniVoice" not in mac_repos
    assert "openbmb/VoxCPM2" not in mac_repos
    assert "hexgrad/Kokoro-82M" not in mac_repos
    assert "pnnbao-ump/VieNeu-TTS-v3-Turbo" in mac_repos

    win_items = get_compatible_catalog(_windows_cuda_hardware())
    win_repos = {item["repo_id"] for item in win_items}
    assert "mlx-community/Kokoro-82M-bf16" not in win_repos
    assert "mlx-community/whisper-large-v3-turbo" not in win_repos
    assert "mlx-community/OmniVoice-8bit" not in win_repos
    assert "mlx-community/VoxCPM2-4bit" not in win_repos
    assert "k2-fsa/OmniVoice" in win_repos
    assert "openbmb/VoxCPM2" in win_repos
    assert "hexgrad/Kokoro-82M" in win_repos
    assert "Systran/faster-whisper-large-v3" in win_repos

    cpu_all = get_compatible_catalog(_low_ram_cpu_hardware(), smooth_only=False)
    by_repo = {item["repo_id"]: item for item in cpu_all}
    assert by_repo["pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"]["compatibility"]["smooth"] is True
    assert by_repo["Systran/faster-whisper-small"]["compatibility"]["smooth"] is True
    assert by_repo["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]["compatibility"]["tier"] == "heavy"

    cpu_smooth = get_compatible_catalog(_low_ram_cpu_hardware(), smooth_only=True)
    assert all(item["compatibility"]["smooth"] for item in cpu_smooth)
    assert "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" not in {item["repo_id"] for item in cpu_smooth}


def test_search_hf_models_filters_incompatible_and_heavy() -> None:
    dummy = _FakeModelInfo(id="x/y", sha="1", pipeline_tag="text-to-speech", tags=[])
    fake_api = _FakeHfApi(
        dummy,
        search_models=[
            _FakeModelInfo(
                id="mlx-community/Kokoro-82M-bf16",
                sha="1",
                pipeline_tag="text-to-speech",
                tags=["mlx", "tts", "text-to-speech"],
                downloads=50000,
            ),
            _FakeModelInfo(
                id="org/custom-tensorrt-tts",
                sha="2",
                pipeline_tag="text-to-speech",
                tags=["tensorrt", "text-to-speech"],
                downloads=40000,
            ),
            _FakeModelInfo(
                id="org/huge-10b-tts",
                sha="3",
                pipeline_tag="text-to-speech",
                tags=["transformers", "text-to-speech"],
                downloads=30000,
            ),
            _FakeModelInfo(
                id="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
                sha="4",
                pipeline_tag="text-to-speech",
                tags=["gguf", "text-to-speech"],
                downloads=20000,
            ),
            _FakeModelInfo(
                id="meta-llama/Llama-3-8B",
                sha="5",
                pipeline_tag="text-generation",
                tags=["text-generation"],
                downloads=90000,
            ),
        ],
    )

    win_res = search_hf_models_sync(
        query="tts",
        task=None,
        limit=10,
        api=fake_api,  # type: ignore[arg-type]
        hardware=_windows_cuda_hardware(),
        compatible_only=True,
        smooth_only=True,
    )
    win_repos = [item["repo_id"] for item in win_res["items"]]
    assert "mlx-community/Kokoro-82M-bf16" not in win_repos
    assert "meta-llama/Llama-3-8B" not in win_repos
    assert "org/huge-10b-tts" not in win_repos
    assert "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf" in win_repos
    assert win_res["filtered_out_count"] >= 2

    mac_res = search_hf_models_sync(
        query="tts",
        task="tts",
        limit=10,
        api=fake_api,  # type: ignore[arg-type]
        hardware=_mac_hardware(),
        compatible_only=True,
        smooth_only=False,
    )
    mac_repos = [item["repo_id"] for item in mac_res["items"]]
    assert "mlx-community/Kokoro-82M-bf16" in mac_repos
    assert "org/custom-tensorrt-tts" not in mac_repos


def test_search_omnivoice_and_voxcpm2_without_pipeline_tag() -> None:
    dummy = _FakeModelInfo(id="x/y", sha="1", pipeline_tag="text-to-speech", tags=[])
    fake_api = _FakeHfApi(
        dummy,
        search_models=[
            _FakeModelInfo(
                id="k2-fsa/OmniVoice",
                sha="1",
                pipeline_tag=None,
                tags=["tts"],
                downloads=15000,
            ),
            _FakeModelInfo(
                id="mlx-community/OmniVoice-8bit",
                sha="2",
                pipeline_tag=None,
                tags=["mlx"],
                downloads=8000,
            ),
            _FakeModelInfo(
                id="mlx-community/VoxCPM2-4bit",
                sha="3",
                pipeline_tag=None,
                tags=["mlx"],
                downloads=6000,
            ),
            _FakeModelInfo(
                id="openbmb/VoxCPM2",
                sha="4",
                pipeline_tag=None,
                tags=["voxcpm"],
                downloads=25000,
            ),
            _FakeModelInfo(
                id="meta-llama/Llama-3-8B",
                sha="5",
                pipeline_tag="text-generation",
                tags=["omnivoice-finetune"],
                downloads=90000,
            ),
        ],
    )

    mac_omni = search_hf_models_sync(
        query="OmniVoice",
        task=None,
        limit=10,
        api=fake_api,  # type: ignore[arg-type]
        hardware=_mac_hardware(),
        compatible_only=True,
        smooth_only=True,
    )
    mac_omni_repos = [item["repo_id"] for item in mac_omni["items"]]
    assert "mlx-community/OmniVoice-8bit" in mac_omni_repos
    assert "k2-fsa/OmniVoice" in mac_omni_repos
    assert "meta-llama/Llama-3-8B" not in mac_omni_repos

    win_vox = search_hf_models_sync(
        query="VoxCPM2",
        task="tts",
        limit=10,
        api=fake_api,  # type: ignore[arg-type]
        hardware=_windows_cuda_hardware(),
        compatible_only=True,
        smooth_only=True,
    )
    win_vox_repos = [item["repo_id"] for item in win_vox["items"]]
    assert "openbmb/VoxCPM2" in win_vox_repos
    assert "mlx-community/VoxCPM2-4bit" not in win_vox_repos


@pytest.mark.asyncio
async def test_hf_catalog_route_marks_installed_models(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            session.add(
                ModelRecord(
                    hf_repo_id="pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
                    revision_sha="main",
                    task_type="tts",
                    driver_id="vieneu-tts",
                    local_path=str(tmp_path / "hf" / "vieneu"),
                    size_bytes=350_000_000,
                    status="ready",
                )
            )
            await session.commit()

        res = await client.get("/api/v1/hf/catalog?task=tts&smooth_only=true")
        assert res.status_code == 200
        body = res.json()
        assert "hardware" in body
        assert body["hardware"]["device_label"]
        by_repo = {item["repo_id"]: item for item in body["items"]}
        assert by_repo["pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"]["installed"] is True
        assert by_repo["pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"]["installed_model_id"] is not None


def test_select_and_heal_omnivoice_driver(tmp_path: Path) -> None:
    mac_hw = _mac_hardware()
    win_hw = _windows_cuda_hardware()

    # model_type='omnivoice' in config.json routes to dedicated driver (non-MLX) or mlx-audio (MLX)
    drv_win, _ = _select_driver(
        "custom-org/voice-mirror",
        ["config.json", "model.safetensors"],
        [],
        {"model_type": "omnivoice"},
        win_hw,
    )
    assert drv_win == "omnivoice"

    drv_mlx, _ = _select_driver(
        "mlx-community/OmniVoice-8bit",
        ["config.json", "model.safetensors"],
        ["mlx"],
        {"model_type": "omnivoice"},
        mac_hw,
    )
    assert drv_mlx == "mlx-audio"

    # Auto-heal previously installed record that had stale driver_id="transformers"
    local_dir = tmp_path / "omnivoice_local"
    local_dir.mkdir(parents=True)
    (local_dir / "config.json").write_text('{"model_type": "omnivoice"}', encoding="utf-8")

    available = {"transformers", "mlx-audio", "omnivoice", "voxcpm"}
    assert (
        resolve_preferred_driver_for_local_model(
            hf_repo_id="k2-fsa/OmniVoice",
            local_path=str(local_dir),
            current_driver_id="transformers",
            hardware=win_hw,
            available_drivers=available,
        )
        == "omnivoice"
    )
    assert (
        resolve_preferred_driver_for_local_model(
            hf_repo_id="mlx-community/OmniVoice-8bit",
            local_path=str(local_dir),
            current_driver_id="transformers",
            hardware=mac_hw,
            available_drivers=available,
        )
        == "mlx-audio"
    )


def test_new_popular_drivers_routing_and_host_status(tmp_path: Path) -> None:
    mac_hw = _mac_hardware()
    win_hw = _windows_cuda_hardware()

    for repo_id, expected in (
        ("SWivid/F5-TTS", "f5-tts"),
        ("fishaudio/openaudio-s1-mini", "fish-speech"),
        ("FunAudioLLM/CosyVoice2-0.5B", "cosyvoice"),
    ):
        drv, _ = _select_driver(repo_id, ["config.json"], [], {}, win_hw)
        assert drv == expected

    mlx_f5, _ = _select_driver("mlx-community/F5-TTS-MLX", ["config.json"], ["mlx"], {}, mac_hw)
    assert mlx_f5 == "mlx-audio"

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    assert len(registry) == 20
    for driver_id in (
        "f5-tts",
        "fish-speech",
        "cosyvoice",
        "mlx-audio",
        "vieneu-tts",
        "zerotts",
        "coqui-tts",
        "ace-step",
        "audio-separator",
        "amphion-vevo",
        "heartmula",
        "luxtts",
    ):
        assert driver_id in registry
    assert "demucs" not in registry
    assert "seed-vc" not in registry

    mlx_win_status = _evaluate_driver_host_status(registry["mlx-audio"].manifest, win_hw, cfg.envs_dir)
    assert mlx_win_status["compatible"] is False
    assert mlx_win_status["supported_accelerators"] == []
    assert mlx_win_status["env_ready"] is False

    f5_mac_status = _evaluate_driver_host_status(registry["f5-tts"].manifest, mac_hw, cfg.envs_dir)
    assert f5_mac_status["compatible"] is True
    assert f5_mac_status["supported_accelerators"] == ["mps", "cpu"]
    assert f5_mac_status["env_ready"] is False

    marker_dir = cfg.envs_dir / "f5-tts"
    marker_dir.mkdir(parents=True)
    (marker_dir / ".installed-version").write_text(
        registry["f5-tts"].manifest.version, encoding="utf-8"
    )
    f5_mac_ready = _evaluate_driver_host_status(registry["f5-tts"].manifest, mac_hw, cfg.envs_dir)
    assert f5_mac_ready["env_ready"] is True


@pytest.mark.asyncio
async def test_download_progress_tracker_emits_monotonic_bytes_and_speed() -> None:
    import asyncio
    import json

    bus = EventBus()
    received: list[dict[str, object]] = []

    async def _collect() -> None:
        async for raw in bus.subscribe():
            if raw.startswith("event: download.progress"):
                data_line = next(
                    (ln for ln in raw.splitlines() if ln.startswith("data: ")),
                    "",
                )
                payload = json.loads(data_line[6:])["data"]
                received.append(payload)
                if payload.get("downloaded_bytes", 0) >= 1000:
                    break

    collector = asyncio.create_task(_collect())
    await asyncio.sleep(0.02)

    loop = asyncio.get_running_loop()
    tracker = _DownloadProgressTracker(
        repo_id="mock/progress-tts",
        revision_sha="main",
        estimated_total_bytes=800,
        event_bus=bus,
        loop=loop,
    )
    tracker.emit_initial()
    tqdm_cls = _make_progress_tqdm_class(tracker)

    def _simulate_snapshot() -> None:
        import time

        transfer = tqdm_cls(desc="Downloading bytes", total=0, unit="B")
        reconstruct = tqdm_cls(desc="Reconstructing", total=0, unit="B")
        files = tqdm_cls(desc="Fetching 2 files", total=2, unit="it")

        reconstruct.total = 1000
        reconstruct.refresh()
        transfer.total = 1000

        transfer.update(300)
        reconstruct.update(300)
        files.update(1)
        time.sleep(0.55)
        files.update(1)
        transfer.update(700)
        reconstruct.update(700)

    await asyncio.to_thread(_simulate_snapshot)
    await asyncio.wait_for(collector, timeout=3.0)

    assert len(received) >= 3
    progress_values = [float(ev["progress"]) for ev in received]
    assert progress_values == sorted(progress_values)
    assert progress_values[0] == 0.0
    assert 0.0 < progress_values[-1] <= 0.99

    last = received[-1]
    assert last["downloaded_bytes"] == 1000
    assert last["total_bytes"] == 1000
    assert float(last["speed_bytes_per_sec"]) > 0.0
    assert last["files_done"] == 2
    assert last["files_total"] == 2


def test_zerotts_catalog_and_inspector_routing() -> None:
    mac_hw = _mac_hardware()
    win_hw = _windows_cuda_hardware()
    cpu_hw = HardwareProfile(
        os="windows",
        arch="amd64",
        accelerators=["cpu"],
        preferred_device="cpu",
        preferred_drivers=["onnx-gguf", "transformers"],
        total_ram_bytes=16 * 1024**3,
        available_ram_bytes=10 * 1024**3,
        recommended_slot_mode="dual",
    )

    for hw in (mac_hw, win_hw, cpu_hw):
        catalog = get_compatible_catalog(hw, task="tts")
        entry = next((item for item in catalog if item["repo_id"] == "zeroweight-ai/ZeroTTS"), None)
        assert entry is not None
        assert entry["featured"] is True
        assert entry["recommended_driver"] == "zerotts"
        assert entry["capabilities"] == ["preset_voices", "fast"]
        assert entry["compatibility"]["tier"] == "optimal"

    zerotts_api = _FakeHfApi(
        _FakeModelInfo(
            id="zeroweight-ai/ZeroTTS",
            sha="zt123",
            pipeline_tag="text-to-speech",
            tags=["onnx", "vietnamese", "text-to-speech"],
            siblings=[
                _FakeSibling("onnx/decoder.onnx", 860_000_000),
                _FakeSibling("voices/maichi/voice.npz", 32_000),
            ],
        )
    )
    inspected = inspect_repo_sync("zeroweight-ai/ZeroTTS", cpu_hw, api=zerotts_api)  # type: ignore[arg-type]
    assert inspected.task_type == "tts"
    assert inspected.recommended_driver == "zerotts"
    assert inspected.capabilities["voice_cloning"] is False
    assert inspected.security.badge == "verified_safe"

    gguf_drv, _ = _select_driver(
        "zeroweight-ai/ZeroTTS-GGUF",
        ["zerotts-q8.gguf", "config.json"],
        ["gguf"],
        {},
        cpu_hw,
    )
    assert gguf_drv == "onnx-gguf"


def test_vieneu_manifest_pins_tokenizers(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    manifest = registry["vieneu-tts"].manifest
    assert manifest.version == "1.0.4"
    assert "tokenizers>=0.20.0,<1" not in manifest.dependencies["common"]
    assert "tokenizers>=0.20.0,<1" in manifest.dependencies["cuda"]


def test_f5_vivoice_catalog_and_inspector_routing() -> None:
    win_hw = _windows_cuda_hardware()
    catalog = get_compatible_catalog(win_hw, task="tts")
    entry = next(
        (item for item in catalog if item["repo_id"] == "hynt/F5-TTS-Vietnamese-ViVoice"),
        None,
    )
    assert entry is not None
    assert entry["featured"] is True
    assert entry["recommended_driver"] == "f5-tts"
    assert entry["capabilities"] == ["voice_cloning"]

    class _ViVoiceHfApi(_FakeHfApi):
        def hf_hub_download(self, repo_id: str, filename: str, token=None) -> str:  # type: ignore[no-untyped-def]
            raise ValueError("plain-text vocab config.json is not JSON")

    vivoice_api = _ViVoiceHfApi(
        _FakeModelInfo(
            id="hynt/F5-TTS-Vietnamese-ViVoice",
            sha="vv6000",
            pipeline_tag="text-to-speech",
            tags=["text-to-speech", "vietnamese", "pytorch"],
            siblings=[
                _FakeSibling("config.json", 11_337),
                _FakeSibling("config_6000h.json", 11_342),
                _FakeSibling("model_last.pt", 1_348_597_231),
                _FakeSibling("model_last_6000h.pt", 1_348_601_263),
            ],
        )
    )
    inspected = inspect_repo_sync(
        "hynt/F5-TTS-Vietnamese-ViVoice",
        win_hw,
        api=vivoice_api,  # type: ignore[arg-type]
    )
    assert inspected.task_type == "tts"
    assert inspected.recommended_driver == "f5-tts"
    assert inspected.capabilities["voice_cloning"] is True
    assert inspected.security.badge == "pickle_warning"


@pytest.mark.asyncio
async def test_download_progress_tracker_close_suppresses_late_callbacks() -> None:
    import asyncio
    import json

    bus = EventBus()
    received: list[dict[str, object]] = []

    async def _collect() -> None:
        async for raw in bus.subscribe():
            if raw.startswith("event: download.progress"):
                data_line = next(
                    (ln for ln in raw.splitlines() if ln.startswith("data: ")),
                    "",
                )
                received.append(json.loads(data_line[6:])["data"])

    collector = asyncio.create_task(_collect())
    await asyncio.sleep(0.02)

    loop = asyncio.get_running_loop()
    tracker = _DownloadProgressTracker(
        repo_id="mock/late-callback",
        revision_sha="main",
        estimated_total_bytes=1000,
        event_bus=bus,
        loop=loop,
    )
    # Schedule an update and immediately close before the event loop runs the callback
    tracker.on_bar_update("transfer", 500, 1000, force=True)
    tracker.close()
    tracker.on_bar_update("transfer", 900, 1000, force=True)
    await asyncio.sleep(0.05)

    collector.cancel()
    with pytest.raises(asyncio.CancelledError):
        await collector
    assert received == []


@pytest.mark.asyncio
async def test_install_hf_model_job_attaches_repo_id_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw = _mac_hardware()
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.safetensors").write_bytes(b"weights")

    safe_res = inspect_repo_sync(
        "mlx-community/Kokoro-82M-bf16",
        hw,
        api=_FakeHfApi(  # type: ignore[arg-type]
            _FakeModelInfo(
                id="mlx-community/Kokoro-82M-bf16",
                sha="abc123",
                pipeline_tag="text-to-speech",
                tags=["mlx", "text-to-speech"],
                siblings=[_FakeSibling("model.safetensors", 300_000_000)],
            )
        ),
    )
    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", lambda *args, **kwargs: safe_res)
    monkeypatch.setattr(
        "app.hf.downloader.snapshot_download",
        lambda **_kwargs: str(snap_dir),
    )

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()

    try:
        job_id, future = await install_hf_model_job(
            repo_id="mlx-community/Kokoro-82M-bf16",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
        )
        job_state = queue.get_job(job_id)
        assert job_state is not None
        assert job_state.meta == {"repo_id": "mlx-community/Kokoro-82M-bf16"}
        payload = await future
        assert payload["hf_repo_id"] == "mlx-community/Kokoro-82M-bf16"
    finally:
        await queue.stop()
        await db.close()


@pytest.mark.asyncio
async def test_download_tracker_multi_file_http_sums_bars_without_premature_99() -> None:
    import asyncio
    import json

    bus = EventBus()
    received: list[dict[str, object]] = []

    async def _collect() -> None:
        async for raw in bus.subscribe():
            if raw.startswith("event: download.progress"):
                data_line = next(
                    (ln for ln in raw.splitlines() if ln.startswith("data: ")),
                    "",
                )
                received.append(json.loads(data_line[6:])["data"])

    collector = asyncio.create_task(_collect())
    await asyncio.sleep(0.02)

    loop = asyncio.get_running_loop()
    tracker = _DownloadProgressTracker(
        repo_id="mock/http-multi",
        revision_sha="main",
        estimated_total_bytes=0,
        event_bus=bus,
        loop=loop,
    )
    tqdm_cls = _make_progress_tqdm_class(tracker)
    files_bar = tqdm_cls(desc="Fetching 2 files", total=2, unit="it")
    bar1 = tqdm_cls(desc="model-1.safetensors", total=500, unit="B")
    bar2 = tqdm_cls(desc="model-2.safetensors", total=500, unit="B")

    # Complete bar 1 while bar 2 hasn't finished yet -> must stay <= 0.95 & "downloading"
    bar1.update(500)
    files_bar.update(1)
    await asyncio.sleep(0.04)
    assert received
    assert float(received[-1]["progress"]) <= 0.95
    assert received[-1]["status"] == "downloading"

    # Now finish bar 2 -> transitions cleanly to finalizing
    bar2.update(500)
    files_bar.update(1)
    await asyncio.sleep(0.04)
    assert float(received[-1]["progress"]) >= 0.95
    assert received[-1]["status"] == "finalizing"

    collector.cancel()
    with pytest.raises(asyncio.CancelledError):
        await collector


@pytest.mark.asyncio
async def test_download_tracker_xet_stages_and_finalizing() -> None:
    import asyncio
    import json

    bus = EventBus()
    received: list[dict[str, object]] = []

    async def _collect() -> None:
        async for raw in bus.subscribe():
            if raw.startswith("event: download.progress"):
                data_line = next(
                    (ln for ln in raw.splitlines() if ln.startswith("data: ")),
                    "",
                )
                received.append(json.loads(data_line[6:])["data"])

    collector = asyncio.create_task(_collect())
    await asyncio.sleep(0.02)

    loop = asyncio.get_running_loop()
    tracker = _DownloadProgressTracker(
        repo_id="mock/xet-repo",
        revision_sha="main",
        estimated_total_bytes=1000,
        event_bus=bus,
        loop=loop,
    )
    tqdm_cls = _make_progress_tqdm_class(tracker)
    transfer_bar = tqdm_cls(desc="Downloading bytes", total=1000, unit="B")
    reconstruct_bar = tqdm_cls(desc="Reconstructing files", total=1000, unit="B")

    transfer_bar.update(1000)
    await asyncio.sleep(0.04)
    assert float(received[-1]["progress"]) == pytest.approx(0.90, abs=1e-4)
    assert received[-1]["status"] == "finalizing"

    reconstruct_bar.update(1000)
    await asyncio.sleep(0.04)
    assert float(received[-1]["progress"]) == pytest.approx(0.99, abs=1e-4)
    assert received[-1]["status"] == "finalizing"

    collector.cancel()
    with pytest.raises(asyncio.CancelledError):
        await collector


@pytest.mark.asyncio
async def test_install_hf_model_job_falls_back_to_http_when_xet_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from huggingface_hub import constants as hf_constants

    hw = _mac_hardware()
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.safetensors").write_bytes(b"weights")

    safe_res = inspect_repo_sync(
        "mlx-community/Kokoro-82M-bf16",
        hw,
        api=_FakeHfApi(  # type: ignore[arg-type]
            _FakeModelInfo(
                id="mlx-community/Kokoro-82M-bf16",
                sha="abc123",
                pipeline_tag="text-to-speech",
                tags=["mlx", "text-to-speech"],
                siblings=[_FakeSibling("model.safetensors", 300_000_000)],
            )
        ),
    )
    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", lambda *args, **kwargs: safe_res)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_DISABLE_XET", False)

    xet_flags_seen: list[bool] = []

    def _flaky_snapshot(**_kwargs: object) -> str:
        xet_flags_seen.append(bool(hf_constants.HF_HUB_DISABLE_XET))
        if len(xet_flags_seen) == 1:
            raise RuntimeError("xet chunk timeout")
        return str(snap_dir)

    monkeypatch.setattr("app.hf.downloader.snapshot_download", _flaky_snapshot)

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()

    try:
        _job_id, future = await install_hf_model_job(
            repo_id="mlx-community/Kokoro-82M-bf16",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
        )
        payload = await future
        assert payload["hf_repo_id"] == "mlx-community/Kokoro-82M-bf16"
        assert xet_flags_seen == [False, True]
        assert hf_constants.HF_HUB_DISABLE_XET is False
    finally:
        await queue.stop()
        await db.close()


@pytest.mark.asyncio
async def test_install_hf_model_job_background_does_not_block_tts_and_dedupes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading

    hw = _mac_hardware()
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.safetensors").write_bytes(b"weights")

    safe_res = inspect_repo_sync(
        "mlx-community/Kokoro-82M-bf16",
        hw,
        api=_FakeHfApi(  # type: ignore[arg-type]
            _FakeModelInfo(
                id="mlx-community/Kokoro-82M-bf16",
                sha="abc123",
                pipeline_tag="text-to-speech",
                tags=["mlx", "text-to-speech"],
                siblings=[_FakeSibling("model.safetensors", 300_000_000)],
            )
        ),
    )
    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", lambda *args, **kwargs: safe_res)

    started_evt = threading.Event()
    release_evt = threading.Event()

    def _blocking_snapshot(**_kwargs: object) -> str:
        started_evt.set()
        release_evt.wait(timeout=5.0)
        return str(snap_dir)

    monkeypatch.setattr("app.hf.downloader.snapshot_download", _blocking_snapshot)

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()

    try:
        job_id1, future1 = await install_hf_model_job(
            repo_id="mlx-community/Kokoro-82M-bf16",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
        )
        await asyncio.to_thread(started_evt.wait, 2.0)

        # Duplicate request for same repo returns same job ID instead of double-downloading
        job_id2, future2 = await install_hf_model_job(
            repo_id="mlx-community/Kokoro-82M-bf16",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
        )
        assert job_id2 == job_id1
        assert future2 is future1

        # TTS inference job completes immediately without waiting for download to finish
        async def _fast_tts() -> dict[str, object]:
            return {"ok": True}

        _tts_id, tts_future = queue.submit("tts_generate", 1, _fast_tts)
        tts_result = await asyncio.wait_for(tts_future, timeout=1.0)
        assert tts_result == {"ok": True}
        assert not future1.done()

        release_evt.set()
        payload = await asyncio.wait_for(future1, timeout=2.0)
        assert payload["hf_repo_id"] == "mlx-community/Kokoro-82M-bf16"
    finally:
        release_evt.set()
        await queue.stop()
        await db.close()


def test_coqui_xtts_and_vixtts_catalog_and_inspector_routing() -> None:
    mac_hw = _mac_hardware()
    win_hw = _windows_cuda_hardware()

    for hw in (mac_hw, win_hw):
        catalog = get_compatible_catalog(hw, task="tts")
        by_repo = {item["repo_id"]: item for item in catalog}
        for repo_id in ("coqui/XTTS-v2", "capleaf/viXTTS"):
            assert repo_id in by_repo
            assert by_repo[repo_id]["featured"] is True
            assert by_repo[repo_id]["recommended_driver"] == "coqui-tts"
            assert by_repo[repo_id]["capabilities"] == ["preset_voices", "voice_cloning"]

    xtts_api = _FakeHfApi(
        _FakeModelInfo(
            id="coqui/XTTS-v2",
            sha="xtts2",
            pipeline_tag="text-to-speech",
            tags=["text-to-speech", "multilingual"],
            siblings=[
                _FakeSibling("config.json", 4_300),
                _FakeSibling("model.pth", 1_867_000_000),
                _FakeSibling("speakers_xtts.pth", 7_700_000),
            ],
        )
    )
    inspected_xtts = inspect_repo_sync("coqui/XTTS-v2", win_hw, api=xtts_api)  # type: ignore[arg-type]
    assert inspected_xtts.task_type == "tts"
    assert inspected_xtts.recommended_driver == "coqui-tts"
    assert inspected_xtts.capabilities["voice_cloning"] is True
    assert inspected_xtts.security.badge == "pickle_warning"

    vixtts_api = _FakeHfApi(
        _FakeModelInfo(
            id="capleaf/viXTTS",
            sha="vixtts1",
            pipeline_tag="text-to-speech",
            tags=["text-to-speech", "vietnamese"],
            siblings=[
                _FakeSibling("config.json", 4_400),
                _FakeSibling("model.pth", 1_875_000_000),
                _FakeSibling("vi_sample.wav", 800_000),
            ],
        )
    )
    inspected_vi = inspect_repo_sync("capleaf/viXTTS", mac_hw, api=vixtts_api)  # type: ignore[arg-type]
    assert inspected_vi.task_type == "tts"
    assert inspected_vi.recommended_driver == "coqui-tts"
    assert inspected_vi.capabilities["voice_cloning"] is True

    generic_drv, _ = _select_driver(
        "someone/custom-voice-model",
        ["config.json", "model.pth"],
        [],
        {"model": "xtts"},
        win_hw,
    )
    assert generic_drv == "coqui-tts"


@pytest.mark.asyncio
async def test_unhandled_exception_returns_cors_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("boom inside handler")

    monkeypatch.setattr("app.api.routes_hf.load_driver_registry", _boom)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://127.0.0.1",
        ) as client,
    ):
        res = await client.get(
            "/api/v1/drivers",
            headers={"Origin": "http://tauri.localhost"},
        )
        assert res.status_code == 500
        assert res.json()["detail"] == "boom inside handler"
        assert res.headers.get("access-control-allow-origin") == "http://tauri.localhost"


@pytest.mark.asyncio
async def test_load_model_async_reports_stages_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        async with app.state.db.session_factory() as session:
            rec = ModelRecord(
                hf_repo_id="hexgrad/Kokoro-82M",
                revision_sha="main",
                task_type="tts",
                driver_id="kokoro",
                local_path=str(tmp_path / "hf" / "kokoro"),
                size_bytes=100,
                status="ready",
            )
            session.add(rec)
            await session.commit()
            await session.refresh(rec)
            model_id = rec.id

        monkeypatch.setattr(app.state.provisioner, "is_env_ready", lambda _driver: False)

        async def _fake_ensure_env(_driver: object, _hw: object) -> Path:
            return Path("/usr/bin/python3")

        async def _fake_acquire(**_kwargs: object) -> object:
            return object()

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _fake_ensure_env)
        monkeypatch.setattr(app.state.pool, "acquire", _fake_acquire)

        res = await client.post(f"/api/v1/models/{model_id}/load?async=true")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "loading"
        assert body["loaded"] is False
        job_id = str(body["job_id"])

        for _ in range(40):
            job = app.state.queue.get_job(job_id)
            if job and job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.02)

        job = app.state.queue.get_job(job_id)
        assert job is not None
        assert job.status == "completed"
        assert job.meta["stage"] == "loading"
        assert job.meta["model_id"] == model_id

        # Failure path captures error into JobState instead of returning CORS-less 500
        async def _failing_ensure_env(_driver: object, _hw: object) -> Path:
            raise RuntimeError("uv install access denied")

        monkeypatch.setattr(app.state.provisioner, "ensure_env", _failing_ensure_env)
        res_fail = await client.post(f"/api/v1/models/{model_id}/load?async=true")
        assert res_fail.status_code == 200
        fail_job_id = str(res_fail.json()["job_id"])

        for _ in range(40):
            fail_job = app.state.queue.get_job(fail_job_id)
            if fail_job and fail_job.status in {"completed", "failed"}:
                break
            await asyncio.sleep(0.02)

        fail_job = app.state.queue.get_job(fail_job_id)
        assert fail_job is not None
        assert fail_job.status == "failed"
        assert "uv install access denied" in (fail_job.error_message or "")


@pytest.mark.asyncio
async def test_install_hf_model_job_preprovisions_driver_env_and_tolerates_prov_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import json

    hw = _mac_hardware()
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.safetensors").write_bytes(b"weights")

    safe_res = inspect_repo_sync(
        "mlx-community/Kokoro-82M-bf16",
        hw,
        api=_FakeHfApi(  # type: ignore[arg-type]
            _FakeModelInfo(
                id="mlx-community/Kokoro-82M-bf16",
                sha="abc123",
                pipeline_tag="text-to-speech",
                tags=["mlx", "text-to-speech"],
                siblings=[_FakeSibling("model.safetensors", 300_000_000)],
            )
        ),
    )
    monkeypatch.setattr("app.hf.downloader.inspect_repo_sync", lambda *args, **kwargs: safe_res)
    monkeypatch.setattr("app.hf.downloader.snapshot_download", lambda **_kwargs: str(snap_dir))

    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    await db.init_schema()
    bus = EventBus()
    queue = PriorityJobQueue(bus)
    queue.start()

    statuses_seen: list[str] = []

    async def _collect() -> None:
        async for raw in bus.subscribe():
            if raw.startswith("event: download.progress"):
                data_line = next((ln for ln in raw.splitlines() if ln.startswith("data: ")), "")
                payload = json.loads(data_line[6:])["data"]
                statuses_seen.append(str(payload["status"]))
                if payload["status"] == "completed":
                    break

    collector = asyncio.create_task(_collect())
    await asyncio.sleep(0.02)

    class _FlakyProvisioner:
        def is_env_ready(self, _driver: object) -> bool:
            return False

        async def ensure_env(self, _driver: object, _hw: object) -> Path:
            raise RuntimeError("offline during pre-provision")

    try:
        _job_id, future = await install_hf_model_job(
            repo_id="mlx-community/Kokoro-82M-bf16",
            driver_override=None,
            trust_remote_code_approved=False,
            settings=cfg,
            db=db,
            event_bus=bus,
            hardware=hw,
            queue=queue,
            provisioner=_FlakyProvisioner(),
        )
        payload = await asyncio.wait_for(future, timeout=2.0)
        await asyncio.wait_for(collector, timeout=2.0)
        assert payload["hf_repo_id"] == "mlx-community/Kokoro-82M-bf16"
        assert "provisioning" in statuses_seen
        assert statuses_seen[-1] == "completed"
    finally:
        await queue.stop()
        await db.close()


@pytest.mark.asyncio
async def test_ensure_env_installs_sdk_non_editable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workers.manager import EnvProvisioner

    sdk_dir = tmp_path / "adapter_sdk"
    sdk_dir.mkdir(parents=True)
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf", sdk_dir=sdk_dir)
    cfg.ensure_dirs()
    driver = load_driver_registry(cfg)["kokoro"]
    prov = EnvProvisioner(cfg)

    commands: list[list[str]] = []

    async def _fake_run_cmd(cmd: list[str]) -> None:
        commands.append(list(cmd))
        if len(cmd) > 2 and cmd[1] == "venv":
            Path(cmd[2]).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("app.workers.manager._run_cmd", _fake_run_cmd)
    await prov.ensure_env(driver, _windows_cuda_hardware())

    pip_cmds = [c for c in commands if len(c) > 2 and c[1] == "pip"]
    assert len(pip_cmds) == 1
    assert str(sdk_dir) in pip_cmds[0]
    assert "-e" not in pip_cmds[0]


def test_detect_native_runtime_hint_and_catalog_priority() -> None:
    from app.hf.catalog import detect_native_runtime_hint

    assert (
        detect_native_runtime_hint("onnx-community/Kokoro-82M-v1.0-ONNX", "kokoro", ["onnx"])
        == "onnx"
    )
    assert detect_native_runtime_hint("zeroweight-ai/ZeroTTS", "zerotts", ["onnx"]) == "onnx"
    assert (
        detect_native_runtime_hint("pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf", "vieneu-tts", [])
        == "gguf"
    )
    assert (
        detect_native_runtime_hint("ggerganov/whisper.cpp", "faster-whisper", ["ggml"])
        == "whisper"
    )
    assert (
        detect_native_runtime_hint("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts", ["text-to-speech"])
        == "onnx"
    )
    assert detect_native_runtime_hint("hexgrad/Kokoro-82M", "kokoro", []) is None
    assert detect_native_runtime_hint("k2-fsa/OmniVoice", "omnivoice", []) is None
    assert (
        detect_native_runtime_hint("Systran/faster-whisper-small", "faster-whisper", []) is None
    )

    items = get_compatible_catalog(_mac_hardware())
    assert items
    assert items[0]["native_supported"] is True
    first_non_native = next(i for i, it in enumerate(items) if not it["native_supported"])
    assert all(it["native_supported"] is True for it in items[:first_non_native])
    assert all(it["native_supported"] is False for it in items[first_non_native:])






