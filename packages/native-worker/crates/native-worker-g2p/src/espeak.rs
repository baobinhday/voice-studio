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

type EspeakInitFn = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type EspeakSetVoiceFn = unsafe extern "C" fn(*const c_char) -> c_int;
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

fn resolve_data_path() -> Option<CString> {
    if let Ok(explicit) = std::env::var("ESPEAK_NG_DATA_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_dir() {
            return CString::new(trimmed).ok();
        }
    }
    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let espeak_dir = PathBuf::from(runtimes_dir.trim()).join("espeak-ng");
        if espeak_dir.join("espeak-ng-data").is_dir() {
            return CString::new(espeak_dir.to_string_lossy().as_bytes()).ok();
        }
    }
    None
}

fn init_espeak() -> Result<Mutex<EspeakRuntime>, String> {
    let candidates = resolve_espeak_candidates();
    let mut last_err = String::from("no candidate found");
    let mut loaded_lib: Option<Library> = None;

    for candidate in &candidates {
        // SAFETY: Loading a dynamic library executes OS loader initialization routines
        // for `libespeak-ng`; only allowlisted env/runtime/OS paths or standard sonames are tried.
        match unsafe { Library::new(candidate) } {
            Ok(lib) => {
                loaded_lib = Some(lib);
                break;
            }
            Err(err) => {
                last_err = format!("{candidate}: {err}");
            }
        }
    }

    let lib = loaded_lib.ok_or(last_err)?;

    let (init_fn, set_voice, text_to_phonemes) = {
        // SAFETY: Symbol names and C function signatures match `<espeak-ng/speak_lib.h>`.
        // All pointers remain valid because `_lib` is moved into `EspeakRuntime` and never unloaded.
        unsafe {
            let init = *lib
                .get::<EspeakInitFn>(b"espeak_Initialize\0")
                .map_err(|e| format!("missing espeak_Initialize: {e}"))?;
            let set_v = *lib
                .get::<EspeakSetVoiceFn>(b"espeak_SetVoiceByName\0")
                .map_err(|e| format!("missing espeak_SetVoiceByName: {e}"))?;
            let t2p = *lib
                .get::<EspeakTextToPhonemesFn>(b"espeak_TextToPhonemes\0")
                .map_err(|e| format!("missing espeak_TextToPhonemes: {e}"))?;
            (init, set_v, t2p)
        }
    };

    let data_cstr = resolve_data_path();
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

    let c_voice = CString::new(voice.trim())
        .map_err(|_| G2pError::InvalidInput("voice name contains NUL byte".into()))?;
    let c_text = CString::new(trimmed.replace('\0', " "))
        .map_err(|_| G2pError::InvalidInput("text contains NUL byte".into()))?;

    let runtime_mutex = get_runtime()?;
    let guard = runtime_mutex
        .lock()
        .map_err(|_| G2pError::LibraryNotFound("espeak runtime mutex poisoned".into()))?;

    // SAFETY: `guard` holds exclusive access to `libespeak-ng` global state, and
    // `c_voice` is a valid NUL-terminated string.
    let voice_rc = unsafe { (guard.set_voice)(c_voice.as_ptr()) };
    if voice_rc != EE_OK {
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
