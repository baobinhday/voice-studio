// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Driver manifest registry, hybrid native routing, and isolated `uv` EnvProvisioner.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tokio::sync::Mutex;

use crate::config::Settings;
use crate::error::AppError;
use crate::hardware::HardwareProfile;
use crate::workers::runtimes::{
    ModelFormat, detect_local_model_format, is_format_compatible_with_native_binary,
    is_vieneu_v3_onnx_dir, is_vieneu_v3_q8_dir, resolve_native_binary,
};

/// Capability flags declared inside `manifest.yaml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DriverCapabilities {
    #[serde(default)]
    pub voice_cloning: bool,
    #[serde(default)]
    pub voice_design: bool,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub requires_reference_audio: bool,
    #[serde(default)]
    pub emotions: Vec<String>,
}

/// Parsed driver/adapter `manifest.yaml` schema matching `voice_studio_sdk.AdapterManifest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterManifest {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    pub task: String,
    #[serde(default = "default_runtime")]
    pub runtime: String,
    #[serde(default)]
    pub native_binary: Option<String>,
    #[serde(default = "default_python")]
    pub python: String,
    #[serde(default)]
    pub capabilities: DriverCapabilities,
    #[serde(default)]
    pub hardware: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub hf_match: BTreeMap<String, serde_yaml::Value>,
}

fn default_version() -> String {
    "1.0.0".to_string()
}

fn default_runtime() -> String {
    "python".to_string()
}

fn default_python() -> String {
    "3.12".to_string()
}

/// Resolved built-in driver or user adapter plugin on disk.
#[derive(Debug, Clone)]
pub struct DriverSpec {
    pub manifest: AdapterManifest,
    pub root_dir: PathBuf,
    pub adapter_path: Option<PathBuf>,
    pub is_builtin: bool,
}

/// Scan built-in `drivers_dir` and user `adapters_dir` for valid `manifest.yaml` definitions.
#[must_use]
pub fn load_driver_registry(settings: &Settings) -> HashMap<String, DriverSpec> {
    let mut registry = HashMap::new();
    let adapters_dir = settings.adapters_dir();
    let sources = [(settings.drivers_dir.as_path(), true), (adapters_dir.as_path(), false)];

    for (root, is_builtin) in sources {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for folder in dirs {
            let manifest_file = folder.join("manifest.yaml");
            let Ok(raw) = fs::read_to_string(&manifest_file) else {
                continue;
            };
            let Ok(manifest) = serde_yaml::from_str::<AdapterManifest>(&raw) else {
                continue;
            };
            let adapter_file = folder.join("adapter.py");
            let has_adapter = adapter_file.is_file();
            if manifest.runtime != "native" && !has_adapter {
                continue;
            }
            registry.insert(
                manifest.id.clone(),
                DriverSpec {
                    manifest,
                    root_dir: folder,
                    adapter_path: has_adapter.then_some(adapter_file),
                    is_builtin,
                },
            );
        }
    }
    registry
}

/// Return the effective native worker binary name for `driver` + `model_dir`.
///
/// Routes `vieneu-tts` v3 Turbo/Nano ONNX snapshots to `vs-worker-onnx` and the v3 Turbo q8
/// GGUF to `vs-worker-vieneu`, while keeping legacy VieNeu-TTS GGUF snapshots on `vs-worker-gguf`.
#[must_use]
pub fn resolve_effective_native_binary_name<'a>(
    driver: &'a DriverSpec,
    model_dir: Option<&Path>,
) -> Option<&'a str> {
    if driver.manifest.id == "vieneu-tts"
        && let Some(dir) = model_dir
    {
        if is_vieneu_v3_onnx_dir(dir) {
            return Some("vs-worker-onnx");
        }
        if is_vieneu_v3_q8_dir(dir) {
            return Some("vs-worker-vieneu");
        }
    }
    let binary_name = driver.manifest.native_binary.as_deref()?.trim();
    (!binary_name.is_empty()).then_some(binary_name)
}

/// Return a compiled native worker binary path when `driver` supports native execution for `model_dir`.
///
/// For `runtime == "hybrid"`, requires an existing `model_dir` whose detected weight format
/// matches `native_binary`, ensuring missing/unknown dirs stay on the Python fallback path.
#[must_use]
pub fn resolve_native_binary_for_driver(
    driver: &DriverSpec,
    model_dir: Option<&Path>,
    settings: &Settings,
) -> Option<PathBuf> {
    if !matches!(driver.manifest.runtime.as_str(), "native" | "hybrid") {
        return None;
    }
    let binary_name = resolve_effective_native_binary_name(driver, model_dir)?;
    let binary_path = resolve_native_binary(binary_name, settings)?;
    match model_dir {
        Some(dir) => {
            let fmt = detect_local_model_format(dir);
            if fmt != ModelFormat::Unknown && !is_format_compatible_with_native_binary(binary_name, fmt) {
                return None;
            }
            if fmt == ModelFormat::Unknown && driver.manifest.runtime == "hybrid" {
                return None;
            }
        }
        None if driver.manifest.runtime == "hybrid" => return None,
        None => {}
    }
    Some(binary_path)
}

/// Evaluate host compatibility, supported accelerators, and venv install readiness for a driver.
#[must_use]
pub fn evaluate_driver_host_status(
    manifest: &AdapterManifest,
    hardware: &HardwareProfile,
    envs_dir: &Path,
) -> (bool, bool, Vec<String>) {
    let supported_accelerators = if manifest.hardware.is_empty() {
        hardware.accelerators.clone()
    } else {
        let os_low = hardware.os.to_ascii_lowercase();
        let arch_low = hardware.arch.to_ascii_lowercase();
        let candidates = if os_low == "darwin" && matches!(arch_low.as_str(), "arm64" | "aarch64") {
            manifest
                .hardware
                .get("darwin_arm64")
                .or_else(|| manifest.hardware.get("darwin"))
        } else if os_low == "darwin" {
            manifest
                .hardware
                .get("darwin_x86_64")
                .or_else(|| manifest.hardware.get("darwin"))
        } else if os_low == "windows" {
            manifest
                .hardware
                .get("win32")
                .or_else(|| manifest.hardware.get("windows"))
        } else {
            manifest.hardware.get(&os_low)
        };
        let allowed: Vec<String> = candidates
            .into_iter()
            .flatten()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        hardware
            .accelerators
            .iter()
            .filter(|acc| allowed.contains(&acc.to_ascii_lowercase()))
            .cloned()
            .collect()
    };
    let compatible = !supported_accelerators.is_empty();

    let env_dir = envs_dir.join(&manifest.id);
    let expected_marker = env_provision_marker_value(&manifest.version, hardware);
    let env_ready = [".provisioned", ".installed-version"].iter().any(|marker| {
        fs::read_to_string(env_dir.join(marker))
            .is_ok_and(|content| content.trim() == expected_marker)
    });
    (env_ready, compatible, supported_accelerators)
}

/// Check whether `git` executable is available on `PATH`.
fn has_git_binary() -> bool {
    std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Rewrite GitHub `git+https://` dependencies into direct HTTPS `.zip` archive URLs
/// so `uv pip install` works cleanly on Windows PCs without `git.exe`.
pub(crate) fn rewrite_github_git_dep_to_archive(pkg: &str) -> String {
    let trimmed = pkg.trim();
    let (prefix, url_part) = if let Some((name, rest)) = trimmed.split_once(" @ ") {
        (Some(name.trim()), rest.trim())
    } else {
        (None, trimmed)
    };
    let Some(without_git) = url_part.strip_prefix("git+https://github.com/") else {
        return pkg.to_string();
    };
    let (path_and_ref, fragment) = match without_git.split_once('#') {
        Some((p, f)) => (p, Some(f)),
        None => (without_git, None),
    };
    let (repo_path, git_ref) = match path_and_ref.split_once('@') {
        Some((r, rf)) if !rf.trim().is_empty() => (r, rf.trim()),
        _ => (path_and_ref, "HEAD"),
    };
    let clean_repo = repo_path.trim_matches('/').strip_suffix(".git").unwrap_or(repo_path.trim_matches('/'));
    let mut parts = clean_repo.split('/');
    let (Some(owner), Some(repo), None) = (parts.next(), parts.next(), parts.next()) else {
        return pkg.to_string();
    };
    let mut zip_url = format!("https://github.com/{owner}/{repo}/archive/{git_ref}.zip");
    if let Some(frag) = fragment
        && !frag.trim().is_empty()
    {
        zip_url.push('#');
        zip_url.push_str(frag.trim());
    }
    match prefix {
        Some(name) => format!("{name} @ {zip_url}"),
        None => zip_url,
    }
}

fn is_legacy_cuda_gpu(hardware: &HardwareProfile) -> bool {
    hardware
        .accelerators
        .iter()
        .any(|a| a.eq_ignore_ascii_case("cuda"))
        && hardware
            .cuda_compute_cap
            .is_some_and(|(major, _)| major < 7)
}

/// Compute the `.provisioned` marker string scoped to CUDA/ROCm wheel revisions.
///
/// Non-darwin CUDA/ROCm hosts receive a `-v2` suffix (or `cuda-sm6` on pre-Volta GPUs)
/// so legacy venvs installed against incompatible wheel indices automatically re-provision;
/// macOS and CPU-only hosts keep plain versions.
#[must_use]
pub fn env_provision_marker_value(manifest_version: &str, hardware: &HardwareProfile) -> String {
    if !hardware.os.eq_ignore_ascii_case("darwin") {
        if is_legacy_cuda_gpu(hardware) {
            return format!("{manifest_version}|cuda-sm6");
        }
        if hardware.accelerators.iter().any(|a| a.eq_ignore_ascii_case("cuda")) {
            return format!("{manifest_version}|cuda-v2");
        }
        if hardware.accelerators.iter().any(|a| a.eq_ignore_ascii_case("rocm")) {
            return format!("{manifest_version}|rocm-v2");
        }
    }
    manifest_version.to_string()
}

fn normalize_override_pkg_name(spec: &str) -> String {
    let prefix = spec
        .trim()
        .split(['[', '<', '>', '=', '!', '~', '@', ';', ' ', '\t'])
        .next()
        .unwrap_or("");
    prefix.to_ascii_lowercase().replace('_', "-")
}

fn hardware_override_specs(hardware: &HardwareProfile) -> Vec<String> {
    if is_legacy_cuda_gpu(hardware) {
        return vec![
            "torch>=2.4,<2.7".to_string(),
            "torchaudio>=2.4,<2.7".to_string(),
            "torchvision>=0.19,<0.22".to_string(),
        ];
    }
    let is_macos_intel = hardware.os.eq_ignore_ascii_case("darwin")
        && matches!(hardware.arch.to_ascii_lowercase().as_str(), "x86_64" | "amd64");
    if is_macos_intel {
        return vec![
            "torch==2.2.2".to_string(),
            "torchaudio==2.2.2".to_string(),
            "torchvision==0.17.2".to_string(),
            "numpy<2".to_string(),
        ];
    }
    Vec::new()
}

/// Merge per-driver `overrides.txt` specs with hardware-mandated overrides, deduplicated by
/// normalized package name so hardware constraints win over driver defaults.
fn merge_override_specs(driver_overrides_file: &Path, hardware: &HardwareProfile) -> Vec<String> {
    let mut specs: Vec<String> = Vec::new();
    let mut index_by_pkg: HashMap<String, usize> = HashMap::new();

    if let Ok(raw) = fs::read_to_string(driver_overrides_file) {
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let key = normalize_override_pkg_name(trimmed);
            if key.is_empty() {
                continue;
            }
            if let Some(&idx) = index_by_pkg.get(&key) {
                specs[idx] = trimmed.to_string();
            } else {
                index_by_pkg.insert(key, specs.len());
                specs.push(trimmed.to_string());
            }
        }
    }

    for hw_spec in hardware_override_specs(hardware) {
        let key = normalize_override_pkg_name(&hw_spec);
        if key.is_empty() {
            continue;
        }
        if let Some(&idx) = index_by_pkg.get(&key) {
            specs[idx] = hw_spec;
        } else {
            index_by_pkg.insert(key, specs.len());
            specs.push(hw_spec);
        }
    }

    specs
}

fn build_uv_pip_install_args(
    python_exe: &Path,
    driver: &DriverSpec,
    hardware: &HardwareProfile,
    settings: &Settings,
    packages: &[String],
    use_torch_backend: bool,
    overrides_file: Option<&Path>,
) -> Vec<String> {
    let mut install_args = vec![
        "pip".to_string(),
        "install".to_string(),
        "--python".to_string(),
        python_exe.to_string_lossy().into_owned(),
        "--upgrade".to_string(),
    ];
    if !hardware.os.eq_ignore_ascii_case("darwin") {
        let has_cuda = hardware.accelerators.iter().any(|a| a.eq_ignore_ascii_case("cuda"));
        let has_rocm = hardware.accelerators.iter().any(|a| a.eq_ignore_ascii_case("rocm"));
        if has_cuda && is_legacy_cuda_gpu(hardware) {
            // Pre-Volta GPUs (e.g. GTX 1060 sm_61) were dropped from PyTorch 2.7+ cu128 wheels.
            install_args.push("--extra-index-url".to_string());
            install_args.push("https://download.pytorch.org/whl/cu124".to_string());
            install_args.push("--index-strategy".to_string());
            install_args.push("unsafe-best-match".to_string());
        } else if has_cuda || has_rocm {
            if use_torch_backend {
                install_args.push("--torch-backend".to_string());
                install_args.push("auto".to_string());
            } else if has_cuda {
                for url in [
                    "https://download.pytorch.org/whl/cu128",
                    "https://download.pytorch.org/whl/cu126",
                    "https://download.pytorch.org/whl/cu124",
                ] {
                    install_args.push("--extra-index-url".to_string());
                    install_args.push(url.to_string());
                }
                install_args.push("--index-strategy".to_string());
                install_args.push("unsafe-best-match".to_string());
            } else {
                for url in [
                    "https://download.pytorch.org/whl/rocm6.4",
                    "https://download.pytorch.org/whl/rocm6.2",
                ] {
                    install_args.push("--extra-index-url".to_string());
                    install_args.push(url.to_string());
                }
                install_args.push("--index-strategy".to_string());
                install_args.push("unsafe-best-match".to_string());
            }
        }
    }
    let excludes_file = driver.root_dir.join("excludes.txt");
    if excludes_file.is_file() {
        install_args.push("--excludes".to_string());
        install_args.push(excludes_file.to_string_lossy().into_owned());
    }
    if let Some(ov) = overrides_file {
        install_args.push("--overrides".to_string());
        install_args.push(ov.to_string_lossy().into_owned());
    }
    install_args.push(settings.sdk_dir.to_string_lossy().into_owned());
    install_args.extend(packages.iter().cloned());
    install_args
}

fn venv_python_path(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

/// Locate the `uv` executable in `VOICE_STUDIO_UV_BIN`, `PATH`, or common user install paths.
pub fn resolve_uv_binary() -> Result<PathBuf, AppError> {
    if let Ok(explicit) = env::var("VOICE_STUDIO_UV_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Ok(p);
        }
    }
    let uv_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(uv_name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        for rel in [".local/bin", ".cargo/bin"] {
            let cand = home.join(rel).join(uv_name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err(AppError::Internal(
        "uv binary not found; install uv or set VOICE_STUDIO_UV_BIN".to_string(),
    ))
}

async fn run_cmd(program: &Path, args: &[String]) -> Result<(), AppError> {
    let output = Command::new(program)
        .env("UV_NO_CONFIG", "1")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| AppError::Internal(format!("failed to execute {}: {e}", program.display())))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let start = stderr.ceil_char_boundary(stderr.len().saturating_sub(1000));
        let tail = &stderr[start..];
        return Err(AppError::Internal(format!(
            "Command failed ({}): {}",
            program.display(),
            tail.trim()
        )));
    }
    Ok(())
}

/// Adjust driver dependency specs for platform constraints (macOS Intel, legacy CUDA, missing git).
#[must_use]
pub fn adapt_packages_for_hardware(
    packages: Vec<String>,
    hardware: &HardwareProfile,
) -> Vec<String> {
    adapt_packages_for_hardware_with_git(packages, hardware, true)
}

/// Adjust driver dependency specs for platform constraints and optional missing `git` binary.
#[must_use]
pub fn adapt_packages_for_hardware_with_git(
    packages: Vec<String>,
    hardware: &HardwareProfile,
    git_available: bool,
) -> Vec<String> {
    let is_macos_intel = hardware.os.eq_ignore_ascii_case("darwin")
        && matches!(hardware.arch.to_ascii_lowercase().as_str(), "x86_64" | "amd64");
    let legacy_cuda = is_legacy_cuda_gpu(hardware);

    let mut adapted = Vec::with_capacity(packages.len() + 1);
    let mut has_torch = false;
    let mut has_numpy = false;
    for pkg in packages {
        let rewritten = if !git_available {
            rewrite_github_git_dep_to_archive(&pkg)
        } else {
            pkg
        };
        let stripped = rewritten.trim();
        let lowered = stripped.to_ascii_lowercase();
        if is_macos_intel && lowered == "torch" {
            adapted.push("torch==2.2.2".to_string());
            has_torch = true;
        } else if is_macos_intel && lowered == "torchaudio" {
            adapted.push("torchaudio==2.2.2".to_string());
            has_torch = true;
        } else if is_macos_intel && lowered == "numpy" {
            adapted.push("numpy<2".to_string());
            has_numpy = true;
        } else if legacy_cuda && lowered == "torch" {
            adapted.push("torch>=2.4,<2.7".to_string());
            has_torch = true;
        } else if legacy_cuda && lowered == "torchaudio" {
            adapted.push("torchaudio>=2.4,<2.7".to_string());
            has_torch = true;
        } else {
            if lowered.starts_with("torch==")
                || lowered.starts_with("torch>=")
                || lowered.starts_with("torch<=")
                || lowered.starts_with("torchaudio")
            {
                has_torch = true;
            }
            if lowered.starts_with("numpy") {
                has_numpy = true;
            }
            adapted.push(stripped.to_string());
        }
    }
    if is_macos_intel && has_torch && !has_numpy {
        adapted.push("numpy<2".to_string());
    }
    adapted
}

/// Manages isolated `uv` Python virtual environments for Tier-2 Python driver fallback.
#[derive(Clone, Default)]
pub struct EnvProvisioner {
    locks: std::sync::Arc<Mutex<HashMap<String, std::sync::Arc<Mutex<()>>>>>,
}

impl EnvProvisioner {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    async fn lock_for(&self, env_id: &str) -> std::sync::Arc<Mutex<()>> {
        let mut guard = self.locks.lock().await;
        guard
            .entry(env_id.to_string())
            .or_insert_with(|| std::sync::Arc::new(Mutex::new(())))
            .clone()
    }

    /// Return `true` if a compatible native binary exists or the isolated venv matches manifest version & backend.
    #[must_use]
    pub fn is_env_ready(
        &self,
        driver: &DriverSpec,
        hardware: &HardwareProfile,
        model_dir: Option<&Path>,
        settings: &Settings,
    ) -> bool {
        if resolve_native_binary_for_driver(driver, model_dir, settings).is_some() {
            return true;
        }
        let venv_dir = settings.envs_dir().join(&driver.manifest.id);
        let python_exe = venv_python_path(&venv_dir);
        let expected_marker = env_provision_marker_value(&driver.manifest.version, hardware);
        python_exe.is_file()
            && fs::read_to_string(venv_dir.join(".provisioned"))
                .is_ok_and(|content| content.trim() == expected_marker)
    }

    /// Return native binary (skipping `uv venv`) or create/update the driver's isolated `uv` venv.
    pub async fn ensure_env(
        &self,
        driver: &DriverSpec,
        hardware: &HardwareProfile,
        model_dir: Option<&Path>,
        settings: &Settings,
    ) -> Result<PathBuf, AppError> {
        if let Some(native_bin) = resolve_native_binary_for_driver(driver, model_dir, settings) {
            return Ok(native_bin);
        }

        let lock = self.lock_for(&driver.manifest.id).await;
        let _guard = lock.lock().await;

        let venv_dir = settings.envs_dir().join(&driver.manifest.id);
        let python_exe = venv_python_path(&venv_dir);
        let marker = venv_dir.join(".provisioned");
        let expected_marker = env_provision_marker_value(&driver.manifest.version, hardware);
        if python_exe.is_file()
            && fs::read_to_string(&marker)
                .is_ok_and(|content| content.trim() == expected_marker)
        {
            return Ok(python_exe);
        }

        if venv_dir.exists() {
            let _ = fs::remove_dir_all(&venv_dir);
        }

        let uv_bin = resolve_uv_binary()?;
        run_cmd(
            &uv_bin,
            &[
                "venv".to_string(),
                venv_dir.to_string_lossy().into_owned(),
                "--python".to_string(),
                driver.manifest.python.clone(),
                "--seed".to_string(),
            ],
        )
        .await?;

        let mut packages: Vec<String> = driver
            .manifest
            .dependencies
            .get("common")
            .cloned()
            .unwrap_or_default();
        for acc in &hardware.accelerators {
            if let Some(extra) = driver.manifest.dependencies.get(acc) {
                packages.extend(extra.iter().cloned());
                break;
            }
        }
        let packages = adapt_packages_for_hardware_with_git(packages, hardware, has_git_binary());

        let merged_overrides = merge_override_specs(&driver.root_dir.join("overrides.txt"), hardware);
        let overrides_path = if !merged_overrides.is_empty() {
            let path = venv_dir.join(".uv-overrides.txt");
            fs::write(&path, merged_overrides.join("\n"))?;
            Some(path)
        } else {
            None
        };

        let install_args = build_uv_pip_install_args(
            &python_exe,
            driver,
            hardware,
            settings,
            &packages,
            true,
            overrides_path.as_deref(),
        );
        if let Err(err) = run_cmd(&uv_bin, &install_args).await {
            let msg_low = err.to_string().to_ascii_lowercase();
            let should_fallback_index = !is_legacy_cuda_gpu(hardware)
                && (msg_low.contains("--torch-backend")
                    || msg_low.contains("unsatisfiable")
                    || msg_low.contains("no solution found"));
            if should_fallback_index {
                let fallback_args = build_uv_pip_install_args(
                    &python_exe,
                    driver,
                    hardware,
                    settings,
                    &packages,
                    false,
                    overrides_path.as_deref(),
                );
                run_cmd(&uv_bin, &fallback_args).await?;
            } else {
                return Err(err);
            }
        }
        fs::write(&marker, &expected_marker)?;
        Ok(python_exe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(os: &str, arch: &str) -> HardwareProfile {
        HardwareProfile {
            os: os.to_string(),
            arch: arch.to_string(),
            accelerators: vec!["cpu".to_string()],
            preferred_device: "cpu".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 8 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        }
    }

    #[test]
    fn adapt_packages_for_hardware_pins_macos_intel_torch_and_numpy() {
        let pkgs = vec!["torch".into(), "torchaudio".into(), "soundfile".into()];
        let intel = adapt_packages_for_hardware(pkgs.clone(), &hw("darwin", "x86_64"));
        assert_eq!(
            intel,
            vec!["torch==2.2.2", "torchaudio==2.2.2", "soundfile", "numpy<2"]
        );

        let arm = adapt_packages_for_hardware(pkgs.clone(), &hw("darwin", "arm64"));
        assert_eq!(arm, pkgs);

        let win = adapt_packages_for_hardware(pkgs.clone(), &hw("windows", "x86_64"));
        assert_eq!(win, pkgs);
    }

    #[test]
    fn env_provision_marker_value_scopes_cuda_and_rocm_without_churning_macos() {
        let mut win_cuda = hw("windows", "x86_64");
        win_cuda.accelerators = vec!["cuda".into(), "cpu".into()];
        assert_eq!(env_provision_marker_value("1.0.0", &win_cuda), "1.0.0|cuda-v2");

        let mut linux_rocm = hw("linux", "x86_64");
        linux_rocm.accelerators = vec!["rocm".into(), "cpu".into()];
        assert_eq!(env_provision_marker_value("1.0.0", &linux_rocm), "1.0.0|rocm-v2");

        let mut mac_mps = hw("darwin", "arm64");
        mac_mps.accelerators = vec!["mps".into(), "cpu".into()];
        assert_eq!(env_provision_marker_value("1.0.0", &mac_mps), "1.0.0");

        let win_cpu = hw("windows", "x86_64");
        assert_eq!(env_provision_marker_value("1.0.0", &win_cpu), "1.0.0");
    }

    #[test]
    fn build_uv_pip_install_args_uses_torch_backend_auto_and_cu128_fallback_on_windows_cuda() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Settings::for_dirs(dir.path().join("data"), dir.path().join("hf"));
        let driver = DriverSpec {
            manifest: AdapterManifest {
                id: "demo".into(),
                name: "Demo".into(),
                version: "1.0.0".into(),
                task: "tts".into(),
                runtime: "python".into(),
                native_binary: None,
                python: "3.12".into(),
                capabilities: DriverCapabilities::default(),
                hardware: BTreeMap::new(),
                dependencies: BTreeMap::new(),
                hf_match: BTreeMap::new(),
            },
            root_dir: dir.path().to_path_buf(),
            adapter_path: None,
            is_builtin: true,
        };
        let mut win_cuda = hw("windows", "x86_64");
        win_cuda.accelerators = vec!["cuda".into(), "cpu".into()];
        let pkgs = vec!["torch".to_string(), "soundfile".to_string()];

        let modern = build_uv_pip_install_args(
            Path::new("python.exe"),
            &driver,
            &win_cuda,
            &cfg,
            &pkgs,
            true,
            None,
        );
        assert!(modern.windows(2).any(|w| w == ["--torch-backend", "auto"]));
        assert!(!modern.iter().any(|a| a.contains("cu124")));

        let legacy = build_uv_pip_install_args(
            Path::new("python.exe"),
            &driver,
            &win_cuda,
            &cfg,
            &pkgs,
            false,
            None,
        );
        assert!(legacy.iter().any(|a| a == "https://download.pytorch.org/whl/cu128"));
        assert!(legacy.iter().any(|a| a == "https://download.pytorch.org/whl/cu126"));
        assert!(legacy.iter().any(|a| a == "https://download.pytorch.org/whl/cu124"));
        assert!(legacy.windows(2).any(|w| w == ["--index-strategy", "unsafe-best-match"]));

        let mut pascal = win_cuda.clone();
        pascal.cuda_compute_cap = Some((6, 1));
        assert_eq!(env_provision_marker_value("1.0.0", &pascal), "1.0.0|cuda-sm6");
        let ov_path = dir.path().join(".uv-overrides.txt");
        let pascal_args = build_uv_pip_install_args(
            Path::new("python.exe"),
            &driver,
            &pascal,
            &cfg,
            &pkgs,
            true,
            Some(&ov_path),
        );
        assert!(!pascal_args.iter().any(|a| a == "--torch-backend"));
        assert!(pascal_args.iter().any(|a| a == "https://download.pytorch.org/whl/cu124"));
        assert!(
            pascal_args
                .windows(2)
                .any(|w| w == ["--overrides", ov_path.to_string_lossy().as_ref()])
        );
        let pascal_pkgs = adapt_packages_for_hardware(
            vec!["torch".into(), "torchaudio".into(), "soundfile".into()],
            &pascal,
        );
        assert_eq!(
            pascal_pkgs,
            vec!["torch>=2.4,<2.7", "torchaudio>=2.4,<2.7", "soundfile"]
        );
    }

    #[test]
    fn merge_override_specs_relaxes_driver_pins_and_prefers_hardware_constraints() {
        let dir = tempfile::tempdir().unwrap();
        let driver_overrides = dir.path().join("overrides.txt");
        fs::write(
            &driver_overrides,
            "# comment\ntorch>=2.4\ntorchaudio>=2.4\ntorchvision>=0.19\n",
        )
        .unwrap();

        let mut win_cuda = hw("windows", "x86_64");
        win_cuda.accelerators = vec!["cuda".into(), "cpu".into()];
        assert_eq!(
            merge_override_specs(&driver_overrides, &win_cuda),
            vec!["torch>=2.4", "torchaudio>=2.4", "torchvision>=0.19"]
        );

        let mut pascal = win_cuda;
        pascal.cuda_compute_cap = Some((6, 1));
        assert_eq!(
            merge_override_specs(&driver_overrides, &pascal),
            vec![
                "torch>=2.4,<2.7",
                "torchaudio>=2.4,<2.7",
                "torchvision>=0.19,<0.22",
            ]
        );
    }

    #[test]
    fn rewrites_github_git_deps_to_archive_zip_when_git_missing() {
        assert_eq!(
            rewrite_github_git_dep_to_archive("git+https://github.com/ACE-Music/ACE-Step-1.5.git"),
            "https://github.com/ACE-Music/ACE-Step-1.5/archive/HEAD.zip"
        );
        assert_eq!(
            rewrite_github_git_dep_to_archive("libra-tts @ git+https://github.com/ekambrar100/Libra-TTS.git"),
            "libra-tts @ https://github.com/ekambrar100/Libra-TTS/archive/HEAD.zip"
        );
        assert_eq!(
            rewrite_github_git_dep_to_archive("git+https://github.com/org/repo.git@v1.2.3#subdirectory=pkg"),
            "https://github.com/org/repo/archive/v1.2.3.zip#subdirectory=pkg"
        );
        assert_eq!(
            rewrite_github_git_dep_to_archive("soundfile>=0.12"),
            "soundfile>=0.12"
        );

        let pkgs = vec![
            "git+https://github.com/nari-labs/dia.git".to_string(),
            "soundfile".to_string(),
        ];
        assert_eq!(
            adapt_packages_for_hardware_with_git(pkgs, &hw("windows", "x86_64"), false),
            vec!["https://github.com/nari-labs/dia/archive/HEAD.zip", "soundfile"]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_cmd_reports_long_multibyte_stderr() {
        let script = format!("printf '%s' '{}' >&2; exit 1", "─".repeat(400));
        let err = run_cmd(Path::new("/bin/sh"), &["-c".to_string(), script])
            .await
            .unwrap_err();
        assert!(err.to_string().contains('─'));
    }
}
