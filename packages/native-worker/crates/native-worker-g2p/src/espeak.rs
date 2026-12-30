//! Dynamic `libespeak-ng` FFI wrapper loaded at runtime via `libloading`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use libloading::Library;
use thiserror::Error;

const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 0x02;
const ESPEAK_INITIALIZE_DONT_EXIT: c_int = 0x8000;
const ESPEAK_CHARS_UTF8: c_int = 1;
const ESPEAK_PHONEMES_IPA: c_int = 0x02;
const EE_OK: c_int = 0;

#[repr(C)]
struct EspeakVoice {
    name: *const c_char,
    languages: *const c_char,
    identifier: *const c_char,
    gender: u8,
    age: u8,
    variant: u8,
    xx1: u8,
    score: c_int,
    spare: *mut c_void,
}

type EspeakInitFn = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type EspeakSetVoiceFn = unsafe extern "C" fn(*const c_char) -> c_int;
type EspeakSetVoiceByPropsFn = unsafe extern "C" fn(*const EspeakVoice) -> c_int;
type EspeakTextToPhonemesFn = unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

/// Errors returned by G2P phonemization.
#[derive(Debug, Error)]
pub enum G2pError {
    /// No compatible `libespeak-ng` shared library could be located or loaded.
    #[error("libespeak-ng not available: {0}")]
    LibraryNotFound(String),

    /// `espeak_Initialize` returned a negative sample rate / error code.
    #[error("espeak_Initialize failed with code {0}")]
    InitFailed(i32),

    /// Selecting the requested voice failed.
    #[error("espeak voice '{0}' could not be selected")]
    VoiceFailed(String),

    /// Input string could not be converted to a C string.
    #[error("invalid G2P input: {0}")]
    InvalidInput(String),
}

struct EspeakRuntime {
    // Keep the shared library loaded for the lifetime of the function pointers below.
    _lib: Library,
    set_voice: EspeakSetVoiceFn,
    set_voice_by_props: Option<EspeakSetVoiceByPropsFn>,
    text_to_phonemes: EspeakTextToPhonemesFn,
}

// SAFETY: `EspeakRuntime` is always stored inside a `Mutex`, ensuring exclusive
// serialized access to `libespeak-ng`'s global mutable state across threads.
unsafe impl Send for EspeakRuntime {}

static ESPEAK_RUNTIME: OnceLock<Result<Mutex<EspeakRuntime>, String>> = OnceLock::new();

fn platform_lib_names() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["libespeak-ng.dylib", "libespeak-ng.1.dylib"]
    }
    #[cfg(target_os = "windows")]
    {
        &["espeak-ng.dll", "libespeak-ng.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        &["libespeak-ng.so.1", "libespeak-ng.so"]
    }
}

fn standard_os_paths() -> &'static [&'static str] {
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

/// Ordered candidate paths/sonames searched when dynamically loading `libespeak-ng`.
#[must_use]
pub fn resolve_espeak_candidates() -> Vec<String> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("ESPEAK_NG_DYLIB_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_file() {
            candidates.push(trimmed.to_string());
        }
    }

    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let espeak_dir = PathBuf::from(runtimes_dir.trim()).join("espeak-ng");
        if espeak_dir.is_dir() {
            for name in platform_lib_names() {
                let p = espeak_dir.join(name);
                if p.is_file() {
                    candidates.push(p.to_string_lossy().into_owned());
                }
            }
        }
    }

    for path in standard_os_paths() {
        if Path::new(path).is_file() {
            candidates.push((*path).to_string());
        }
    }

    for soname in platform_lib_names() {
        candidates.push((*soname).to_string());
    }
    candidates
}

/// Normalize an `espeak-ng` data path to the parent directory expected by `espeak_Initialize`.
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

fn resolve_data_path(loaded_lib_path: &str) -> Option<CString> {
    for key in ["ESPEAK_NG_DATA_PATH", "ESPEAK_DATA_PATH"] {
        if let Ok(explicit) = std::env::var(key) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty()
                && let Some(parent) = normalize_espeak_data_parent(Path::new(trimmed))
            {
                return CString::new(parent.to_string_lossy().as_bytes()).ok();
            }
        }
    }
    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let espeak_dir = PathBuf::from(runtimes_dir.trim()).join("espeak-ng");
        if let Some(parent) = normalize_espeak_data_parent(&espeak_dir) {
            return CString::new(parent.to_string_lossy().as_bytes()).ok();
        }
    }
    if let Some(lib_parent) = Path::new(loaded_lib_path).parent()
        && let Some(parent) = normalize_espeak_data_parent(lib_parent)
    {
        return CString::new(parent.to_string_lossy().as_bytes()).ok();
    }
    None
}

/// Build an ordered, deduplicated list of eSpeak-NG voice/language identifiers to try.
#[must_use]
pub fn voice_candidates(voice: &str) -> Vec<String> {
    let trimmed = voice.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut push_unique = |cand: &str| {
        if !cand.is_empty() && !out.iter().any(|existing: &String| existing == cand) {
            out.push(cand.to_string());
        }
    };

    push_unique(trimmed);
    let lower = trimmed.to_ascii_lowercase();
    let aliases: &[&str] = match lower.as_str() {
        "en-gb" => &["gmw/en", "en", "en-gb-x-rp", "en-us"],
        "en-us" => &["gmw/en-US", "en"],
        "pt-br" => &["roa/pt-br", "pt"],
        "fr-fr" => &["roa/fr", "fr"],
        "es" | "es-es" => &["roa/es", "es"],
        "it" | "it-it" => &["roa/it", "it"],
        "ja" | "ja-jp" => &["jpx/ja", "ja"],
        "zh" | "cmn" | "zh-cn" => &["cmn", "zh", "sit/cmn"],
        "hi" | "hi-in" => &["inc/hi", "hi"],
        "vi" | "vi-vn" => &["aav/vi", "vi", "vi-vn-x-south"],
        _ => &[],
    };
    for alias in aliases {
        push_unique(alias);
    }
    if let Some((base, _)) = lower.split_once('-') {
        push_unique(base);
    }
    out
}

fn init_espeak() -> Result<Mutex<EspeakRuntime>, String> {
    let candidates = resolve_espeak_candidates();
    let mut last_err = String::from("no candidate found");
    let mut loaded_lib: Option<(String, Library)> = None;

    for candidate in &candidates {
        // SAFETY: Loading a dynamic library executes OS loader initialization routines
        // for `libespeak-ng`; only allowlisted env/runtime/OS paths or standard sonames are tried.
        match unsafe { Library::new(candidate) } {
            Ok(lib) => {
                loaded_lib = Some((candidate.clone(), lib));
                break;
            }
            Err(err) => {
                last_err = format!("{candidate}: {err}");
            }
        }
    }

    let (loaded_path, lib) = loaded_lib.ok_or(last_err)?;

    let (init_fn, set_voice, set_voice_by_props, text_to_phonemes) = {
        // SAFETY: Symbol names and C function signatures match `<espeak-ng/speak_lib.h>`.
        // All pointers remain valid because `_lib` is moved into `EspeakRuntime` and never unloaded.
        unsafe {
            let init = *lib
                .get::<EspeakInitFn>(b"espeak_Initialize\0")
                .map_err(|e| format!("missing espeak_Initialize: {e}"))?;
            let set_v = *lib
                .get::<EspeakSetVoiceFn>(b"espeak_SetVoiceByName\0")
                .map_err(|e| format!("missing espeak_SetVoiceByName: {e}"))?;
            let set_v_props = lib
                .get::<EspeakSetVoiceByPropsFn>(b"espeak_SetVoiceByProperties\0")
                .ok()
                .map(|sym| *sym);
            let t2p = *lib
                .get::<EspeakTextToPhonemesFn>(b"espeak_TextToPhonemes\0")
                .map_err(|e| format!("missing espeak_TextToPhonemes: {e}"))?;
            (init, set_v, set_v_props, t2p)
        }
    };

    let data_cstr = resolve_data_path(&loaded_path);
    let data_ptr = data_cstr
        .as_ref()
        .map_or(std::ptr::null(), |s| s.as_ptr());

    // SAFETY: `data_ptr` is either NULL or points to a valid NUL-terminated UTF-8 path for the call.
    // `AUDIO_OUTPUT_SYNCHRONOUS | ESPEAK_INITIALIZE_DONT_EXIT` avoids opening audio hardware or exiting the process.
    let rc = unsafe { init_fn(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_ptr, ESPEAK_INITIALIZE_DONT_EXIT) };
    if rc < 0 {
        return Err(format!("espeak_Initialize returned {rc}"));
    }

    Ok(Mutex::new(EspeakRuntime {
        _lib: lib,
        set_voice,
        set_voice_by_props,
        text_to_phonemes,
    }))
}

fn get_runtime() -> Result<&'static Mutex<EspeakRuntime>, G2pError> {
    let entry = ESPEAK_RUNTIME.get_or_init(init_espeak);
    match entry {
        Ok(mutex) => Ok(mutex),
        Err(msg) => {
            if let Some(code_str) = msg.strip_prefix("espeak_Initialize returned ")
                && let Ok(code) = code_str.parse::<i32>()
            {
                return Err(G2pError::InitFailed(code));
            }
            Err(G2pError::LibraryNotFound(msg.clone()))
        }
    }
}

/// Return `true` if `libespeak-ng` can be loaded and initialized in this environment.
#[must_use]
pub fn is_espeak_available() -> bool {
    get_runtime().is_ok()
}

/// Convert UTF-8 `text` into IPA phonemes using `libespeak-ng` and the given `voice` (e.g. `"en-us"`, `"vi"`).
pub fn text_to_ipa(text: &str, voice: &str) -> Result<String, G2pError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }

    let candidates = voice_candidates(voice);
    if candidates.is_empty() {
        return Err(G2pError::InvalidInput("voice name is empty".into()));
    }
    let c_text = CString::new(trimmed.replace('\0', " "))
        .map_err(|_| G2pError::InvalidInput("text contains NUL byte".into()))?;

    let runtime_mutex = get_runtime()?;
    let guard = runtime_mutex
        .lock()
        .map_err(|_| G2pError::LibraryNotFound("espeak runtime mutex poisoned".into()))?;

    let mut selected = false;
    for cand in &candidates {
        let Ok(c_voice) = CString::new(cand.as_str()) else {
            return Err(G2pError::InvalidInput("voice name contains NUL byte".into()));
        };
        // SAFETY: `guard` holds exclusive access to `libespeak-ng` global state, and
        // `c_voice` is a valid NUL-terminated string.
        let name_rc = unsafe { (guard.set_voice)(c_voice.as_ptr()) };
        if name_rc == EE_OK {
            selected = true;
            break;
        }
        if let Some(set_by_props) = guard.set_voice_by_props {
            let spec = EspeakVoice {
                name: std::ptr::null(),
                languages: c_voice.as_ptr(),
                identifier: std::ptr::null(),
                gender: 0,
                age: 0,
                variant: 0,
                xx1: 0,
                score: 0,
                spare: std::ptr::null_mut(),
            };
            // SAFETY: `spec` is valid for the duration of the call and `c_voice` is NUL-terminated.
            let prop_rc = unsafe { set_by_props(&spec) };
            if prop_rc == EE_OK {
                selected = true;
                break;
            }
        }
    }
    if !selected {
        return Err(G2pError::VoiceFailed(voice.to_string()));
    }

    let mut text_ptr = c_text.as_ptr().cast::<c_void>();
    let mut output = String::with_capacity(trimmed.len() * 2);
    let max_iters = trimmed.len().saturating_add(64);

    for _ in 0..max_iters {
        if text_ptr.is_null() {
            break;
        }
        // SAFETY: `text_ptr` points inside the NUL-terminated `c_text` buffer; `libespeak-ng`
        // advances it to the next clause or sets it to NULL when finished.
        let ch = unsafe { *text_ptr.cast::<c_char>() };
        if ch == 0 {
            break;
        }
        let prev_ptr = text_ptr;
        // SAFETY: `guard` serializes access; `c_text` stays alive across the entire loop.
        let ph_ptr = unsafe { (guard.text_to_phonemes)(&mut text_ptr, ESPEAK_CHARS_UTF8, ESPEAK_PHONEMES_IPA) };
        if !ph_ptr.is_null() {
            // SAFETY: `ph_ptr` returned by `espeak_TextToPhonemes` points to an internal static
            // NUL-terminated buffer valid until the next call while holding `guard`.
            let clause = unsafe { CStr::from_ptr(ph_ptr) }.to_string_lossy();
            let clause_trimmed = clause.trim();
            if !clause_trimmed.is_empty() {
                if !output.is_empty() {
                    output.push(' ');
                }
                output.push_str(clause_trimmed);
            }
        }
        if text_ptr == prev_ptr {
            break;
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_candidates_include_en_gb_aliases_and_fallbacks() {
        let cands = voice_candidates("en-gb");
        assert!(cands.contains(&"en-gb".to_string()));
        assert!(cands.contains(&"gmw/en".to_string()));
        assert!(cands.contains(&"en".to_string()));
        assert!(cands.contains(&"en-gb-x-rp".to_string()));
        assert!(cands.contains(&"en-us".to_string()));
        assert_eq!(cands[0], "en-gb");
    }

    #[test]
    fn normalize_espeak_data_parent_accepts_parent_and_leaf_data_dirs() {
        let root = std::env::temp_dir().join(format!(
            "vs_espeak_norm_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("espeak-ng-data");
        std::fs::create_dir_all(&data_dir).unwrap();
        assert_eq!(normalize_espeak_data_parent(&root), None);
        assert_eq!(normalize_espeak_data_parent(&data_dir), None);

        std::fs::write(data_dir.join("phontab"), b"tab").unwrap();
        assert_eq!(normalize_espeak_data_parent(&root), Some(root.clone()));
        assert_eq!(normalize_espeak_data_parent(&data_dir), Some(root.clone()));
        let _ = std::fs::remove_dir_all(&root);
    }
}
