// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Local model format detection, native worker binary lookup, and sanitized subprocess env.

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::config::Settings;

const GGML_MAGIC_HEADERS: &[[u8; 4]] = &[*b"lmgg", *b"ggml", *b"ggjt", *b"ggmf", *b"ggla"];
const MAX_SCAN_DEPTH: usize = 3;

const SAFE_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "WINDIR",
    "CUDA_PATH",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMDATA",
    "TMPDIR",
    "TEMP",
    "TMP",
    "VOICE_STUDIO_UV_BIN",
    "VOICE_STUDIO_FFMPEG_BIN",
    "VOICE_STUDIO_FFPROBE_BIN",
    "VOICE_STUDIO_SDK_DIR",
    "VOICE_STUDIO_RUNTIMES_DIR",
    "VOICE_STUDIO_NATIVE_WORKERS_DIR",
    "ORT_DYLIB_PATH",
    "ESPEAK_NG_DYLIB_PATH",
    "ESPEAK_NG_DATA_PATH",
    "SEA_G2P_DYLIB_PATH",
    "SEA_G2P_DICT_PATH",
    "MOSS_CODEC_DIR",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "ZEROTTS_VOICES_HOME",
];

/// Detected weight format inside a local model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Onnx,
    Gguf,
    GgmlWhisper,
    TinyAsr,
    CTranslate2,
    PyTorch,
    Unknown,
}

fn has_ggml_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0_u8; 4];
    file.read_exact(&mut header).is_ok() && GGML_MAGIC_HEADERS.contains(&header)
}

fn is_audiocpp_gguf(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = [0_u8; 1024];
    let n = file.read(&mut buf).unwrap_or(0);
    n >= 4 && &buf[..4] == b"GGUF" && buf[..n].windows(8).any(|w| w == b"audiocpp")
}

fn collect_files_bounded(root: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if root.is_file() {
        out.push(root.to_path_buf());
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth < MAX_SCAN_DEPTH {
                collect_files_bounded(&path, depth + 1, out);
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// Inspect file extensions and magic bytes inside `model_dir` to identify its runtime format.
#[must_use]
pub fn detect_local_model_format(model_dir: &Path) -> ModelFormat {
    if !model_dir.exists() {
        return ModelFormat::Unknown;
    }
    let mut files = Vec::new();
    collect_files_bounded(model_dir, 0, &mut files);
    if files.is_empty() {
        return ModelFormat::Unknown;
    }

    let mut has_model_bin = false;
    let mut has_ct2_vocab = false;
    let mut has_onnx = false;
    let mut has_pytorch = false;

    for path in &files {
        let lower_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        if lower_name.ends_with(".tzf") || lower_name.ends_with(".tzf.gz") {
            return ModelFormat::TinyAsr;
        }
        if ext == "gguf" && !is_audiocpp_gguf(path) {
            return ModelFormat::Gguf;
        }
        if lower_name == "model.bin" {
            has_model_bin = true;
        }
        if lower_name == "vocabulary.json" || lower_name == "vocabulary.txt" {
            has_ct2_vocab = true;
        }
        if ext == "onnx" {
            has_onnx = true;
        }
        if matches!(ext.as_str(), "safetensors" | "pt" | "pth" | "ckpt" | "bin") {
            has_pytorch = true;
        }
    }

    if has_model_bin && has_ct2_vocab {
        return ModelFormat::CTranslate2;
    }
    for path in &files {
        let lower_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if lower_name.ends_with(".bin") && (lower_name.starts_with("ggml-") || has_ggml_magic(path))
        {
            return ModelFormat::GgmlWhisper;
        }
    }
    if has_onnx {
        return ModelFormat::Onnx;
    }
    if has_pytorch {
        return ModelFormat::PyTorch;
    }
    ModelFormat::Unknown
}

/// Return `true` when `model_dir` contains VieNeu-TTS v3 Turbo ONNX graphs.
#[must_use]
pub fn is_vieneu_v3_onnx_dir(model_dir: &Path) -> bool {
    [
        "onnx_update/vieneu_prefill.onnx",
        "onnx_int8/vieneu_prefill.onnx",
        "onnx/vieneu_prefill.onnx",
        "vieneu_prefill.onnx",
    ]
    .iter()
    .any(|rel| model_dir.join(rel).is_file())
}

/// Return `true` when `model_dir` holds only the q8 GGUF build of VieNeu-TTS v3 Turbo.
#[must_use]
pub fn is_vieneu_v3_q8_dir(model_dir: &Path) -> bool {
    model_dir.join("gguf/vieneu-v3-turbo-q8_0.gguf").is_file() && !is_vieneu_v3_onnx_dir(model_dir)
}

/// Shared libraries and data files a native worker needs before it can load a model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeRuntimeNeeds {
    pub ort: bool,
    pub espeak: bool,
    pub sea_g2p: bool,
    pub moss: bool,
}

impl NativeRuntimeNeeds {
    /// Work out what `binary` needs to run the model in `model_dir`.
    #[must_use]
    pub fn resolve(binary: &Path, driver_id: &str, repo_id: &str, model_dir: &Path) -> Self {
        let name = binary.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let is_named = |needle: &str| {
            driver_id.to_ascii_lowercase().contains(needle)
                || repo_id.to_ascii_lowercase().contains(needle)
        };
        match name.strip_suffix(".exe").unwrap_or(name) {
            // ONNX Runtime is only for voice cloning; the codec is inside the GGUF file.
            "vs-worker-vieneu" => Self { ort: true, sea_g2p: true, ..Self::default() },
            "vs-worker-onnx" if is_vieneu_v3_onnx_dir(model_dir) => {
                Self { ort: true, sea_g2p: true, moss: true, ..Self::default() }
            }
            "vs-worker-onnx" => Self {
                ort: true,
                espeak: is_named("kokoro") || is_named("vieneu"),
                ..Self::default()
            },
            "vs-worker-gguf" => Self { ort: true, espeak: true, ..Self::default() },
            _ => Self::default(),
        }
    }
}

fn sea_g2p_platform_lib_names() -> &'static [&'static str] {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        &["libsea_g2p_rs.dylib", "libsea_g2p_rs-macos-aarch64.dylib"]
    }
    #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
    {
        &["libsea_g2p_rs.dylib"]
    }
    #[cfg(target_os = "windows")]
    {
        &["sea_g2p_rs.dll", "sea_g2p_rs-windows-x86_64.dll"]
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        &["libsea_g2p_rs.so", "libsea_g2p_rs-linux-x86_64.so"]
    }
}

/// Locate dynamic `libsea_g2p_rs` shared library and `sea_g2p.bin` dictionary.
#[must_use]
pub fn resolve_sea_g2p_runtime(settings: &Settings) -> (Option<PathBuf>, Option<PathBuf>) {
    let runtime_dir = settings.runtimes_dir().join("sea-g2p");
    let lib = env::var("SEA_G2P_DYLIB_PATH")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| p.is_file())
        .or_else(|| {
            sea_g2p_platform_lib_names()
                .iter()
                .map(|n| runtime_dir.join(n))
                .find(|p| p.is_file())
        });
    let dict = env::var("SEA_G2P_DICT_PATH")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = runtime_dir.join("sea_g2p.bin");
            p.is_file().then_some(p)
        });
    (lib, dict)
}

fn is_valid_moss_codec_dir(dir: &Path) -> bool {
    dir.join("moss_audio_tokenizer_decode_shared.data").is_file()
        && (dir.join("moss_audio_tokenizer_decode_step.onnx").is_file()
            || dir.join("moss_audio_tokenizer_decode_full.onnx").is_file())
}

/// Locate a complete `MOSS-Audio-Tokenizer-Nano-ONNX` codec directory (env, runtimes, or `HF_HOME`).
#[must_use]
pub fn resolve_moss_codec_dir(settings: &Settings) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("MOSS_CODEC_DIR") {
        let p = PathBuf::from(explicit.trim());
        if is_valid_moss_codec_dir(&p) {
            return Some(p);
        }
    }
    let runtime_cand = settings.runtimes_dir().join("moss-codec");
    if is_valid_moss_codec_dir(&runtime_cand) {
        return Some(runtime_cand);
    }
    let snaps = settings
        .hf_home
        .join("hub")
        .join("models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX")
        .join("snapshots");
    if let Ok(entries) = fs::read_dir(snaps) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        dirs.reverse();
        for dir in dirs {
            if is_valid_moss_codec_dir(&dir) {
                return Some(dir);
            }
        }
    }
    None
}

/// Return `true` if `fmt` can be executed natively by `binary_name`.
#[must_use]
pub fn is_format_compatible_with_native_binary(binary_name: &str, fmt: ModelFormat) -> bool {
    let name = Path::new(binary_name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(binary_name);
    let stem = name.strip_suffix(".exe").unwrap_or(name);
    match stem {
        "vs-worker-onnx" => fmt == ModelFormat::Onnx,
        "vs-worker-whisper" => fmt == ModelFormat::GgmlWhisper,
        "vs-worker-gguf" => fmt == ModelFormat::Gguf,
        "vs-worker-tinyasr" => fmt == ModelFormat::TinyAsr,
        // Its GGUF is an audiocpp bundle, which format detection skips. What it sees is the
        // ONNX speaker encoder that is installed next to it.
        "vs-worker-vieneu" => fmt == ModelFormat::Onnx,
        _ => matches!(
            fmt,
            ModelFormat::Onnx
                | ModelFormat::Gguf
                | ModelFormat::GgmlWhisper
                | ModelFormat::TinyAsr
        ),
    }
}

/// Cargo output folders searched when running from a source checkout.
const WORKER_TARGET_DIRS: [&str; 2] =
    ["packages/native-worker/target", "packages/vieneu-worker/target"];

fn exe_filename(stem: &str) -> String {
    if cfg!(windows) && !stem.to_ascii_lowercase().ends_with(".exe") {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

/// Locate a compiled native worker binary from env override, configured dir, bundled sibling,
/// `runtimes/bin`, or dev workspace target directories.
#[must_use]
pub fn resolve_native_binary(binary_name: &str, settings: &Settings) -> Option<PathBuf> {
    let raw_name = Path::new(binary_name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(binary_name);
    let stem = raw_name.strip_suffix(".exe").unwrap_or(raw_name);
    let env_key = format!(
        "VOICE_STUDIO_NATIVE_WORKER_BIN_{}",
        stem.to_ascii_uppercase().replace('-', "_")
    );
    if let Ok(explicit) = env::var(&env_key) {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }

    let exe = exe_filename(stem);
    if let Some(dir) = &settings.native_workers_dir {
        let cand = dir.join(&exe);
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Ok(cur_exe) = env::current_exe()
        && let Some(parent) = cur_exe.parent()
    {
        let sibling = parent.join(&exe);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let runtime_cand = settings.runtimes_dir().join("bin").join(&exe);
    if runtime_cand.is_file() {
        return Some(runtime_cand);
    }
    for ancestor in settings.drivers_dir.ancestors().take(4) {
        for profile in ["release", "debug"] {
            for target in WORKER_TARGET_DIRS {
                let cand = ancestor.join(target).join(profile).join(&exe);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    for profile in ["release", "debug"] {
        for target in WORKER_TARGET_DIRS {
            let repo_cand = PathBuf::from(target).join(profile).join(&exe);
            if repo_cand.is_file() {
                return Some(repo_cand);
            }
        }
    }
    None
}

pub(crate) fn is_macho_dsym(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut hdr = [0_u8; 16];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    let magic = [hdr[0], hdr[1], hdr[2], hdr[3]];
    let ft = [hdr[12], hdr[13], hdr[14], hdr[15]];
    match magic {
        [0xcf, 0xfa, 0xed, 0xfe] | [0xce, 0xfa, 0xed, 0xfe] => u32::from_le_bytes(ft) == 10,
        [0xfe, 0xed, 0xfa, 0xcf] | [0xfe, 0xed, 0xfa, 0xce] => u32::from_be_bytes(ft) == 10,
        _ => false,
    }
}

fn is_ort_lib_file(path: &Path) -> bool {
    let low = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if low.ends_with(".dylib") && is_macho_dsym(path) {
        return false;
    }
    low.contains("onnxruntime")
        && !low.contains("providers")
        && (low.ends_with(".dylib") || low.ends_with(".dll") || low.contains(".so"))
}

fn parse_ort_semver(path: &Path) -> (u32, u32, u32) {
    let low = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let Some(idx) = low.find("onnxruntime") else {
        return (0, 0, 0);
    };
    let tail = &low[idx + "onnxruntime".len()..];
    let nums: Vec<u32> = tail
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .take(3)
        .filter_map(|s| s.parse::<u32>().ok())
        .collect();
    (
        nums.first().copied().unwrap_or(0),
        nums.get(1).copied().unwrap_or(0),
        nums.get(2).copied().unwrap_or(0),
    )
}

fn pick_best_ort_lib(mut files: Vec<PathBuf>) -> Option<PathBuf> {
    files.retain(|p| is_ort_lib_file(p));
    files.sort_by(|a, b| {
        parse_ort_semver(b)
            .cmp(&parse_ort_semver(a))
            .then_with(|| a.cmp(b))
    });
    files.into_iter().next()
}

/// Locate dynamic ONNX Runtime shared library from `ORT_DYLIB_PATH`, `runtimes/onnxruntime`,
/// or next to the current executable.
#[must_use]
pub fn resolve_ort_dylib(settings: &Settings) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let ort_dir = settings.runtimes_dir().join("onnxruntime");
    if ort_dir.is_dir() {
        let mut files = Vec::new();
        collect_files_bounded(&ort_dir, 0, &mut files);
        if let Some(found) = pick_best_ort_lib(files) {
            return Some(found);
        }
    }
    if let Ok(cur_exe) = env::current_exe()
        && let Some(parent) = cur_exe.parent()
    {
        let mut files = Vec::new();
        collect_files_bounded(parent, 0, &mut files);
        if let Some(found) = pick_best_ort_lib(files) {
            return Some(found);
        }
    }
    None
}

fn is_espeak_lib_file(path: &Path) -> bool {
    let low = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if low.ends_with(".a") || low.ends_with(".lib") || low.ends_with(".py") {
        return false;
    }
    if low.ends_with(".dylib") && is_macho_dsym(path) {
        return false;
    }
    (low.starts_with("libespeak-ng") || low.starts_with("espeak-ng"))
        && (low.ends_with(".dylib") || low.ends_with(".dll") || low.contains(".so"))
}

fn standard_os_espeak_paths() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &[
            "/opt/homebrew/lib/libespeak-ng.dylib",
            "/usr/local/lib/libespeak-ng.dylib",
        ]
    }
    #[cfg(target_os = "windows")]
    {
        &[
            r"C:\Program Files\eSpeak NG\libespeak-ng.dll",
            r"C:\Program Files\eSpeak NG\espeak-ng.dll",
        ]
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        &[
            "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
            "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1",
            "/usr/lib/libespeak-ng.so.1",
            "/usr/lib64/libespeak-ng.so.1",
        ]
    }
}

fn normalize_espeak_data_parent(raw: &Path) -> Option<PathBuf> {
    if raw.join("espeak-ng-data").join("phontab").is_file() {
        return Some(raw.to_path_buf());
    }
    let is_data_leaf = raw
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("espeak-ng-data"));
    if is_data_leaf && raw.join("phontab").is_file() {
        return raw.parent().map(Path::to_path_buf);
    }
    None
}

fn is_valid_espeak_data_parent(dir: &Path) -> bool {
    dir.join("espeak-ng-data").join("phontab").is_file()
}

/// Locate dynamic `libespeak-ng` shared library and optional `espeak-ng-data` parent dir.
#[must_use]
pub fn resolve_espeak_ng_dylib(settings: &Settings) -> (Option<PathBuf>, Option<PathBuf>) {
    let mut data_dir = ["ESPEAK_NG_DATA_PATH", "ESPEAK_DATA_PATH"]
        .iter()
        .find_map(|key| {
            env::var(key)
                .ok()
                .and_then(|s| normalize_espeak_data_parent(Path::new(s.trim())))
        });

    if let Ok(explicit_lib) = env::var("ESPEAK_NG_DYLIB_PATH") {
        let p = PathBuf::from(explicit_lib.trim());
        if p.is_file() {
            if data_dir.is_none()
                && let Some(parent) = p.parent()
                && is_valid_espeak_data_parent(parent)
            {
                data_dir = Some(parent.to_path_buf());
            }
            if !cfg!(windows) || data_dir.is_some() {
                return (Some(p), data_dir);
            }
        }
    }

    let espeak_dir = settings.runtimes_dir().join("espeak-ng");
    let lib_names: &[&str] = if cfg!(target_os = "macos") {
        &["libespeak-ng.dylib", "libespeak-ng.1.dylib"]
    } else if cfg!(windows) {
        &["espeak-ng.dll", "libespeak-ng.dll"]
    } else {
        &["libespeak-ng.so.1", "libespeak-ng.so"]
    };

    if espeak_dir.is_dir() && is_valid_espeak_data_parent(&espeak_dir) {
        if data_dir.is_none() {
            data_dir = Some(espeak_dir.clone());
        }
        for name in lib_names {
            let cand = espeak_dir.join(name);
            if cand.is_file() {
                return (Some(cand), data_dir);
            }
        }
        let mut files = Vec::new();
        collect_files_bounded(&espeak_dir, 0, &mut files);
        let mut candidates: Vec<PathBuf> =
            files.into_iter().filter(|p| is_espeak_lib_file(p)).collect();
        candidates.sort_by(|a, b| {
            let a_name = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let b_name = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let a_pref = !a_name.to_ascii_lowercase().starts_with("libespeak-ng");
            let b_pref = !b_name.to_ascii_lowercase().starts_with("libespeak-ng");
            a_pref
                .cmp(&b_pref)
                .then_with(|| a_name.len().cmp(&b_name.len()))
                .then_with(|| a.cmp(b))
        });
        if let Some(found) = candidates.into_iter().next() {
            return (Some(found), data_dir);
        }
    }

    for sys_path in standard_os_espeak_paths() {
        let p = Path::new(sys_path);
        if p.is_file() {
            let sys_data = data_dir.clone().or_else(|| {
                p.parent()
                    .filter(|parent| is_valid_espeak_data_parent(parent))
                    .map(Path::to_path_buf)
            });
            if !cfg!(windows) || sys_data.is_some() {
                return (Some(p.to_path_buf()), sys_data);
            }
        }
    }
    (None, data_dir)
}

fn materialize_bin_shim(src: &Path, dst: &Path) -> std::io::Result<()> {
    if let Ok(existing_meta) = fs::symlink_metadata(dst) {
        if existing_meta.file_type().is_symlink() {
            if fs::read_link(dst).is_ok_and(|target| target == src) {
                return Ok(());
            }
            let _ = fs::remove_file(dst);
        } else if let Ok(src_meta) = fs::metadata(src)
            && existing_meta.is_file()
            && existing_meta.len() == src_meta.len()
        {
            return Ok(());
        } else {
            let _ = fs::remove_file(dst);
        }
    }
    if fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    if std::os::unix::fs::symlink(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(dst) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(dst, perms);
        }
    }
    Ok(())
}

fn ensure_ffmpeg_path_shims_from(
    settings: &Settings,
    ffmpeg_bin: Option<&str>,
    ffprobe_bin: Option<&str>,
) -> Option<PathBuf> {
    let ff_src = ffmpeg_bin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())?;

    let (ff_name, fp_name) = if cfg!(windows) {
        ("ffmpeg.exe", "ffprobe.exe")
    } else {
        ("ffmpeg", "ffprobe")
    };

    let already_standard = ff_src
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| {
            if cfg!(windows) {
                n.eq_ignore_ascii_case(ff_name)
            } else {
                n == ff_name
            }
        });
    if already_standard {
        return ff_src.parent().map(Path::to_path_buf);
    }

    let bin_dir = settings.runtimes_dir().join("bin");
    fs::create_dir_all(&bin_dir).ok()?;
    materialize_bin_shim(&ff_src, &bin_dir.join(ff_name)).ok()?;

    if let Some(fp_src) = ffprobe_bin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
    {
        let _ = materialize_bin_shim(&fp_src, &bin_dir.join(fp_name));
    }
    Some(bin_dir)
}

fn prepend_path_dir(env_map: &mut HashMap<String, String>, dir: &Path) {
    let mut paths = vec![dir.to_path_buf()];
    if let Some(existing) = env_map.get("PATH").filter(|v| !v.is_empty()) {
        for p in env::split_paths(existing) {
            if p != dir {
                paths.push(p);
            }
        }
    }
    if let Ok(joined) = env::join_paths(paths) {
        env_map.insert("PATH".to_string(), joined.to_string_lossy().into_owned());
    }
}

/// Stream-hash `path` with SHA-256 and compare in constant time.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> bool {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.is_empty() {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return false,
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    bool::from(hex.as_bytes().ct_eq(expected.as_bytes()))
}

/// Build minimal allowlisted environment for isolated worker subprocesses.
#[must_use]
pub fn build_sanitized_env(settings: &Settings) -> HashMap<String, String> {
    let mut env_map = HashMap::new();
    for &key in SAFE_ENV_KEYS {
        if let Ok(val) = env::var(key) {
            env_map.insert(key.to_string(), val);
        }
    }
    env_map.insert(
        "HF_HOME".to_string(),
        settings.hf_home.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "VOICE_STUDIO_DATA_DIR".to_string(),
        settings.data_dir.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "VOICE_STUDIO_RUNTIMES_DIR".to_string(),
        settings.runtimes_dir().to_string_lossy().into_owned(),
    );
    let sdk_src = settings.sdk_dir.join("src");
    if sdk_src.is_dir() {
        let mut paths = vec![sdk_src];
        if let Some(existing) = env::var_os("PYTHONPATH").filter(|v| !v.is_empty()) {
            paths.extend(env::split_paths(&existing));
        }
        if let Ok(joined) = env::join_paths(paths) {
            env_map.insert(
                "PYTHONPATH".to_string(),
                joined.to_string_lossy().into_owned(),
            );
        }
    }
    if let Some(ort) = resolve_ort_dylib(settings) {
        env_map.insert(
            "ORT_DYLIB_PATH".to_string(),
            ort.to_string_lossy().into_owned(),
        );
    }
    let (espeak_lib, espeak_data) = resolve_espeak_ng_dylib(settings);
    if let Some(lib) = espeak_lib {
        env_map.insert(
            "ESPEAK_NG_DYLIB_PATH".to_string(),
            lib.to_string_lossy().into_owned(),
        );
    }
    if let Some(data) = espeak_data {
        let data_str = data.to_string_lossy().into_owned();
        env_map.insert("ESPEAK_NG_DATA_PATH".to_string(), data_str.clone());
        env_map.insert("ESPEAK_DATA_PATH".to_string(), data_str);
    }
    let ffmpeg_env = env_map.get("VOICE_STUDIO_FFMPEG_BIN").cloned();
    let ffprobe_env = env_map.get("VOICE_STUDIO_FFPROBE_BIN").cloned();
    if let Some(shim_dir) = ensure_ffmpeg_path_shims_from(
        settings,
        ffmpeg_env.as_deref(),
        ffprobe_env.as_deref(),
    ) {
        prepend_path_dir(&mut env_map, &shim_dir);
    }
    let (sea_lib, sea_dict) = resolve_sea_g2p_runtime(settings);
    if let Some(lib) = sea_lib {
        env_map.insert(
            "SEA_G2P_DYLIB_PATH".to_string(),
            lib.to_string_lossy().into_owned(),
        );
    }
    if let Some(dict) = sea_dict {
        env_map.insert(
            "SEA_G2P_DICT_PATH".to_string(),
            dict.to_string_lossy().into_owned(),
        );
    }
    if let Some(moss_dir) = resolve_moss_codec_dir(settings) {
        env_map.insert(
            "MOSS_CODEC_DIR".to_string(),
            moss_dir.to_string_lossy().into_owned(),
        );
    }
    env_map.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    env_map.insert("PYTHONUTF8".to_string(), "1".to_string());
    env_map.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
    if cfg!(windows) || cfg!(target_os = "macos") {
        env_map.insert("USE_HUB_KERNELS".to_string(), "0".to_string());
    }
    env_map.insert("TOKENIZERS_PARALLELISM".to_string(), "false".to_string());
    env_map.insert("OMP_NUM_THREADS".to_string(), "4".to_string());

    if cfg!(target_os = "macos") {
        env_map.insert("PYTORCH_MPS_HIGH_WATERMARK_RATIO".to_string(), "0.7".to_string());
        env_map.insert("PYTORCH_MPS_LOW_WATERMARK_RATIO".to_string(), "0.35".to_string());
    } else if cfg!(target_os = "linux") {
        env_map.insert(
            "PYTORCH_CUDA_ALLOC_CONF".to_string(),
            "expandable_segments:True,max_split_size_mb:128".to_string(),
        );
    } else if cfg!(windows) {
        env_map.insert(
            "PYTORCH_CUDA_ALLOC_CONF".to_string(),
            "max_split_size_mb:128".to_string(),
        );
    }
    env_map
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn resolve_ort_dylib_ignores_providers_and_picks_highest_version() {
        let root = env::temp_dir().join(format!("vs_rt_ort_{}", Uuid::new_v4().simple()));
        let cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let ort_dir = cfg.runtimes_dir().join("onnxruntime");
        fs::create_dir_all(&ort_dir).unwrap();

        let providers = ort_dir.join("libonnxruntime_providers_shared.dylib");
        let old_lib = ort_dir.join("libonnxruntime.1.22.0.dylib");
        let new_lib = ort_dir.join("libonnxruntime.1.24.4.dylib");
        fs::write(&providers, b"prov").unwrap();
        fs::write(&old_lib, b"old").unwrap();
        fs::write(&new_lib, b"new").unwrap();

        assert_eq!(resolve_ort_dylib(&cfg), Some(new_lib));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_espeak_ng_dylib_finds_versioned_shared_libs() {
        let root = env::temp_dir().join(format!("vs_rt_espeak_{}", Uuid::new_v4().simple()));
        let cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let espeak_dir = cfg.runtimes_dir().join("espeak-ng");
        fs::create_dir_all(espeak_dir.join("espeak-ng-data")).unwrap();
        fs::write(espeak_dir.join("espeak-ng-data").join("phontab"), b"tab").unwrap();

        let versioned = espeak_dir.join("libespeak-ng.1.52.0.1.dylib");
        fs::write(&versioned, b"espeak").unwrap();
        fs::write(espeak_dir.join("libespeak-ng.a"), b"static").unwrap();

        let (lib, data) = resolve_espeak_ng_dylib(&cfg);
        assert_eq!(lib, Some(versioned));
        assert_eq!(data, Some(espeak_dir));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_espeak_ng_dylib_rejects_managed_dir_missing_phontab() {
        let root = env::temp_dir().join(format!("vs_rt_espeak_nopht_{}", Uuid::new_v4().simple()));
        let cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let espeak_dir = cfg.runtimes_dir().join("espeak-ng");
        fs::create_dir_all(espeak_dir.join("espeak-ng-data")).unwrap();
        let lib_file = espeak_dir.join(if cfg!(windows) {
            "espeak-ng.dll"
        } else {
            "libespeak-ng.dylib"
        });
        fs::write(&lib_file, b"espeak").unwrap();

        let (lib, data) = resolve_espeak_ng_dylib(&cfg);
        assert_ne!(lib.as_deref(), Some(lib_file.as_path()));
        assert_ne!(data.as_deref(), Some(espeak_dir.as_path()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_sanitized_env_exposes_bundled_ffmpeg_shim_on_path() {
        let root = env::temp_dir().join(format!("vs_rt_ffmpeg_{}", Uuid::new_v4().simple()));
        let cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let src_dir = root.join("bundle");
        fs::create_dir_all(&src_dir).unwrap();
        let fake_ffmpeg = src_dir.join(if cfg!(windows) {
            "voice-studio-ffmpeg.exe"
        } else {
            "voice-studio-ffmpeg"
        });
        fs::write(&fake_ffmpeg, b"fake-ffmpeg-bin").unwrap();

        let shim_dir = ensure_ffmpeg_path_shims_from(
            &cfg,
            Some(&fake_ffmpeg.to_string_lossy()),
            None,
        )
        .expect("shim dir should be created");
        let shim_bin = shim_dir.join(if cfg!(windows) {
            "ffmpeg.exe"
        } else {
            "ffmpeg"
        });
        assert!(shim_bin.is_file());

        let mut env_map = HashMap::new();
        env_map.insert("PATH".to_string(), "/usr/bin".to_string());
        prepend_path_dir(&mut env_map, &shim_dir);
        let first_entry = env::split_paths(env_map.get("PATH").unwrap())
            .next()
            .unwrap();
        assert_eq!(first_entry, shim_dir);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn is_macho_dsym_and_resolve_ort_skips_dsym_files() {
        let root = env::temp_dir().join(format!("vs_rt_dsym_{}", Uuid::new_v4().simple()));
        let cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let ort_dir = cfg.runtimes_dir().join("onnxruntime");
        fs::create_dir_all(&ort_dir).unwrap();

        let dsym_hdr: [u8; 16] = [
            0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0,
        ];
        let dylib_hdr: [u8; 16] = [
            0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0,
        ];
        let newer_dsym = ort_dir.join("libonnxruntime.1.32.0.dylib");
        fs::write(&newer_dsym, dsym_hdr).unwrap();
        assert!(is_macho_dsym(&newer_dsym));
        assert_eq!(resolve_ort_dylib(&cfg), None);

        let real_dylib = ort_dir.join("libonnxruntime.1.31.0.dylib");
        fs::write(&real_dylib, dylib_hdr).unwrap();
        assert!(!is_macho_dsym(&real_dylib));
        assert_eq!(resolve_ort_dylib(&cfg), Some(real_dylib));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_sanitized_env_prepends_sdk_src_to_pythonpath() {
        let root = env::temp_dir().join(format!("vs_rt_sdk_{}", Uuid::new_v4().simple()));
        let mut cfg = Settings::for_dirs(root.join("data"), root.join("hf"));
        let sdk_src = root.join("sdk").join("src");
        fs::create_dir_all(&sdk_src).unwrap();
        cfg.sdk_dir = root.join("sdk");

        let env_map = build_sanitized_env(&cfg);
        assert_eq!(env_map.get("PYTHONUTF8").map(String::as_str), Some("1"));
        assert_eq!(
            env_map.get("PYTHONIOENCODING").map(String::as_str),
            Some("utf-8")
        );
        #[cfg(any(windows, target_os = "macos"))]
        assert_eq!(env_map.get("USE_HUB_KERNELS").map(String::as_str), Some("0"));
        let pythonpath = env_map.get("PYTHONPATH").expect("PYTHONPATH should be set");
        let first_entry = env::split_paths(pythonpath).next().unwrap();
        assert_eq!(first_entry, sdk_src);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn detect_local_model_format_ignores_audiocpp_gguf_bundles() {
        let root = env::temp_dir().join(format!("vs_rt_audiocpp_{}", Uuid::new_v4().simple()));
        let v3_dir = root.join("v3_turbo");
        fs::create_dir_all(v3_dir.join("gguf")).unwrap();
        fs::create_dir_all(v3_dir.join("onnx")).unwrap();
        fs::write(
            v3_dir.join("gguf").join("vieneu-v3-turbo-q8_0.gguf"),
            b"GGUF\x03\x00\x00\x00general.architecture\x00audiocpp",
        )
        .unwrap();
        fs::write(v3_dir.join("onnx").join("vieneu_prefill.onnx"), b"onnx").unwrap();

        let fmt = detect_local_model_format(&v3_dir);
        assert_eq!(fmt, ModelFormat::Onnx);
        assert!(!is_format_compatible_with_native_binary("vs-worker-gguf", fmt));

        assert!(!is_vieneu_v3_q8_dir(&v3_dir));

        let q8_dir = root.join("v3_turbo_q8");
        fs::create_dir_all(q8_dir.join("gguf")).unwrap();
        fs::copy(
            v3_dir.join("gguf").join("vieneu-v3-turbo-q8_0.gguf"),
            q8_dir.join("gguf").join("vieneu-v3-turbo-q8_0.gguf"),
        )
        .unwrap();
        fs::write(q8_dir.join("speaker_encoder.onnx"), b"onnx").unwrap();
        assert!(is_vieneu_v3_q8_dir(&q8_dir));
        assert!(is_format_compatible_with_native_binary(
            "vs-worker-vieneu",
            detect_local_model_format(&q8_dir)
        ));

        let needs = |bin: &str, dir: &Path| {
            NativeRuntimeNeeds::resolve(Path::new(bin), "vieneu-tts", "pnnbao-ump/VieNeu-TTS", dir)
        };
        let ort = NativeRuntimeNeeds { ort: true, ..NativeRuntimeNeeds::default() };
        assert_eq!(
            needs("vs-worker-vieneu", &q8_dir),
            NativeRuntimeNeeds { sea_g2p: true, ..ort }
        );
        assert_eq!(
            needs("vs-worker-onnx.exe", &v3_dir),
            NativeRuntimeNeeds { sea_g2p: true, moss: true, ..ort }
        );
        assert_eq!(
            needs("vs-worker-gguf", &q8_dir),
            NativeRuntimeNeeds { espeak: true, ..ort }
        );
        assert_eq!(needs("vs-worker-whisper", &q8_dir), NativeRuntimeNeeds::default());

        let llama_dir = root.join("llama_gguf");
        fs::create_dir_all(&llama_dir).unwrap();
        fs::write(
            llama_dir.join("model.gguf"),
            b"GGUF\x03\x00\x00\x00general.architecture\x00qwen2",
        )
        .unwrap();
        let llama_fmt = detect_local_model_format(&llama_dir);
        assert_eq!(llama_fmt, ModelFormat::Gguf);
        assert!(is_format_compatible_with_native_binary(
            "vs-worker-gguf",
            llama_fmt
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn detect_local_model_format_identifies_tinyasr_over_silero_onnx() {
        let root = env::temp_dir().join(format!("vs_rt_tinyasr_{}", Uuid::new_v4().simple()));
        let models_dir = root.join("models");
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(models_dir.join("vi.tzf.gz"), b"tzf").unwrap();
        fs::write(models_dir.join("silero_vad.onnx"), b"onnx").unwrap();

        let fmt = detect_local_model_format(&root);
        assert_eq!(fmt, ModelFormat::TinyAsr);
        assert!(is_format_compatible_with_native_binary("vs-worker-tinyasr", fmt));
        assert!(!is_format_compatible_with_native_binary("vs-worker-onnx", fmt));

        let _ = fs::remove_dir_all(&root);
    }
}
