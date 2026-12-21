//! Dynamic `libsea_g2p_rs` C ABI wrapper loaded at runtime via `libloading`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;

use crate::espeak::G2pError;

type AbiVersionFn = unsafe extern "C" fn() -> c_int;
type OpenFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type PhonemizeFn = unsafe extern "C" fn(*const c_void, *const c_char, c_int) -> *mut c_char;
type NormalizeFn = unsafe extern "C" fn(*const c_void, *const c_char, c_int) -> *mut c_char;
type StringFreeFn = unsafe extern "C" fn(*mut c_char);
type LastErrorFn = unsafe extern "C" fn() -> *const c_char;

const EXPECTED_ABI_VERSION: c_int = 1;
const ATTACHING_PUNCT: &[char] = &[
    '.', ',', '!', '?', ';', ':', '…', ')', ']', '}', '"', '\'', '’', '”',
];

fn platform_lib_names() -> &'static [&'static str] {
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

/// Ordered candidate paths for `libsea_g2p_rs`.
#[must_use]
pub fn resolve_sea_g2p_lib_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("SEA_G2P_DYLIB_PATH") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let dir = PathBuf::from(runtimes_dir.trim()).join("sea-g2p");
        for name in platform_lib_names() {
            let p = dir.join(name);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    candidates
}

/// Ordered candidate paths for `sea_g2p.bin`.
#[must_use]
pub fn resolve_sea_g2p_dict_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("SEA_G2P_DICT_PATH") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let p = PathBuf::from(runtimes_dir.trim())
            .join("sea-g2p")
            .join("sea_g2p.bin");
        if p.is_file() {
            candidates.push(p);
        }
    }
    candidates
}

/// Loaded `sea-g2p` runtime handle backed by dynamic `libsea_g2p_rs`.
pub struct SeaG2pRuntime {
    // Keep the shared library loaded while the handle and function pointers are live.
    _lib: Library,
    handle: *mut c_void,
    close_fn: CloseFn,
    phonemize_fn: PhonemizeFn,
    normalize_fn: NormalizeFn,
    string_free_fn: StringFreeFn,
    last_error_fn: LastErrorFn,
}

// SAFETY: `SeaG2p` in `sea-g2p-rs` is read-only after construction and `SeaG2pRuntime`
// owns its unique heap handle exclusively; calls are serialized via `&self` inside the
// single-threaded worker loop.
unsafe impl Send for SeaG2pRuntime {}

impl Drop for SeaG2pRuntime {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `handle` was allocated by `sea_g2p_open` from `_lib` and is freed once.
            unsafe { (self.close_fn)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl SeaG2pRuntime {
    /// Load `libsea_g2p_rs` and open `sea_g2p.bin` from configured environment paths.
    pub fn open() -> Result<Self, G2pError> {
        let lib_candidates = resolve_sea_g2p_lib_candidates();
        let dict_path = resolve_sea_g2p_dict_candidates()
            .into_iter()
            .next()
            .ok_or_else(|| {
                G2pError::LibraryNotFound(
                    "sea_g2p.bin not found (set SEA_G2P_DICT_PATH or VOICE_STUDIO_RUNTIMES_DIR)"
                        .into(),
                )
            })?;

        let mut last_err = String::from("no libsea_g2p_rs candidate found");
        for lib_path in lib_candidates {
            match Self::open_from(&lib_path, &dict_path) {
                Ok(rt) => return Ok(rt),
                Err(err) => last_err = err.to_string(),
            }
        }
        Err(G2pError::LibraryNotFound(last_err))
    }

    /// Load `libsea_g2p_rs` from an explicit library path and dictionary file.
    pub fn open_from(lib_path: &Path, dict_path: &Path) -> Result<Self, G2pError> {
        let dict_c = CString::new(dict_path.to_string_lossy().as_bytes())
            .map_err(|_| G2pError::InvalidInput("sea_g2p.bin path contains NUL".into()))?;

        // SAFETY: We dynamically load the official `sea-g2p-rs` C ABI shared library and verify
        // its ABI version equals `1` before calling handle/string functions.
        unsafe {
            let lib = Library::new(lib_path).map_err(|e| {
                G2pError::LibraryNotFound(format!("dlopen {} failed: {e}", lib_path.display()))
            })?;

            let abi_version: AbiVersionFn = *lib
                .get::<AbiVersionFn>(b"sea_g2p_abi_version\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_abi_version: {e}")))?;
            let ver = abi_version();
            if ver != EXPECTED_ABI_VERSION {
                return Err(G2pError::LibraryNotFound(format!(
                    "unsupported sea_g2p ABI version {ver}, expected {EXPECTED_ABI_VERSION}"
                )));
            }

            let open_fn: OpenFn = *lib
                .get::<OpenFn>(b"sea_g2p_open\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_open: {e}")))?;
            let close_fn: CloseFn = *lib
                .get::<CloseFn>(b"sea_g2p_close\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_close: {e}")))?;
            let phonemize_fn: PhonemizeFn = *lib
                .get::<PhonemizeFn>(b"sea_g2p_phonemize\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_phonemize: {e}")))?;
            let normalize_fn: NormalizeFn = *lib
                .get::<NormalizeFn>(b"sea_g2p_normalize\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_normalize: {e}")))?;
            let string_free_fn: StringFreeFn = *lib
                .get::<StringFreeFn>(b"sea_g2p_string_free\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_string_free: {e}")))?;
            let last_error_fn: LastErrorFn = *lib
                .get::<LastErrorFn>(b"sea_g2p_last_error\0")
                .map_err(|e| G2pError::LibraryNotFound(format!("missing sea_g2p_last_error: {e}")))?;

            let handle = open_fn(dict_c.as_ptr());
            if handle.is_null() {
                let detail = read_last_error(last_error_fn);
                return Err(G2pError::LibraryNotFound(format!(
                    "sea_g2p_open({}) failed: {detail}",
                    dict_path.display()
                )));
            }

            Ok(Self {
                _lib: lib,
                handle,
                close_fn,
                phonemize_fn,
                normalize_fn,
                string_free_fn,
                last_error_fn,
            })
        }
    }

    /// Normalize and phonemize Vietnamese/English text via `sea-g2p`.
    pub fn phonemize(&self, text: &str, punc_norm: bool) -> Result<String, G2pError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let cleaned = trimmed.replace('\0', " ");
        let input_c = CString::new(cleaned)
            .map_err(|_| G2pError::InvalidInput("input contains unexpected NUL byte".into()))?;

        // SAFETY: `self.handle` is live, `input_c` is NUL-terminated UTF-8, and the returned
        // pointer is owned by us and released via `self.string_free_fn`.
        unsafe {
            let ptr = (self.phonemize_fn)(self.handle, input_c.as_ptr(), c_int::from(punc_norm));
            if ptr.is_null() {
                return Err(G2pError::InvalidInput(read_last_error(self.last_error_fn)));
            }
            let out = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            (self.string_free_fn)(ptr);
            Ok(out)
        }
    }

    /// Normalize Vietnamese/English text without phonemizing.
    pub fn normalize(&self, text: &str, punc_norm: bool) -> Result<String, G2pError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let cleaned = trimmed.replace('\0', " ");
        let input_c = CString::new(cleaned)
            .map_err(|_| G2pError::InvalidInput("input contains unexpected NUL byte".into()))?;

        // SAFETY: `self.handle` is live, `input_c` is NUL-terminated UTF-8, and the returned
        // pointer is owned by us and released via `self.string_free_fn`.
        unsafe {
            let ptr = (self.normalize_fn)(self.handle, input_c.as_ptr(), c_int::from(punc_norm));
            if ptr.is_null() {
                return Err(G2pError::InvalidInput(read_last_error(self.last_error_fn)));
            }
            let out = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            (self.string_free_fn)(ptr);
            Ok(out)
        }
    }

    /// Phonemize text while preserving inline VieNeu-TTS v3 Turbo emotion tags (`<|emotion_k|>`).
    pub fn phonemize_with_emotions(&self, text: &str) -> Result<String, G2pError> {
        let spans = split_emotion_spans(text);
        let mut out = String::new();
        let mut prev_was_emotion = false;

        for span in spans {
            match span {
                EmotionSpan::Emotion(token) => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&token);
                    prev_was_emotion = true;
                }
                EmotionSpan::Text(segment) => {
                    let trimmed = segment.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    // Preserve leading attaching punctuation right after `<|emotion_k|>` without space.
                    let leading_punct_end = trimmed
                        .char_indices()
                        .take_while(|(_, ch)| ATTACHING_PUNCT.contains(ch))
                        .map(|(idx, ch)| idx + ch.len_utf8())
                        .last()
                        .unwrap_or(0);
                    if prev_was_emotion && leading_punct_end > 0 {
                        out.push_str(&trimmed[..leading_punct_end]);
                        let rest = trimmed[leading_punct_end..].trim();
                        if !rest.is_empty() {
                            let ph = self.phonemize(rest, true)?;
                            if !ph.is_empty() {
                                out.push(' ');
                                out.push_str(&ph);
                            }
                            prev_was_emotion = false;
                        }
                        continue;
                    }
                    let ph = self.phonemize(trimmed, true)?;
                    if ph.is_empty() {
                        continue;
                    }
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&ph);
                    prev_was_emotion = false;
                }
            }
        }
        Ok(out.trim().to_string())
    }
}

unsafe fn read_last_error(last_error_fn: LastErrorFn) -> String {
    // SAFETY: `last_error_fn` returns either NULL or a borrowed thread-local NUL-terminated string.
    unsafe {
        let ptr = last_error_fn();
        if ptr.is_null() {
            "unknown sea-g2p error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

/// Span yielded by [`split_emotion_spans`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmotionSpan {
    Text(String),
    Emotion(String),
}

/// Map a bracketed cue (`[cười]`, `[sigh]`, ...) or explicit `<|emotion_k|>` token.
#[must_use]
pub fn map_emotion_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with("<|emotion_") && trimmed.ends_with("|>") {
        let digits = &trimmed["<|emotion_".len()..trimmed.len() - 2];
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            return Some(trimmed.to_string());
        }
        return None;
    }
    if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
        return None;
    }
    let inner = trimmed[1..trimmed.len() - 1].trim().to_lowercase();
    let k = match inner.as_str() {
        "chuckle" | "cười" | "cuoi" => 1,
        "sigh" | "thở dài" | "tho dai" => 2,
        "clear throat" | "hắng giọng" | "hang giong" => 3,
        _ => return None,
    };
    Some(format!("<|emotion_{k}|>"))
}

/// Split text on recognized `[cue]` or `<|emotion_k|>` spans, keeping unrecognized brackets as text.
#[must_use]
pub fn split_emotion_spans(text: &str) -> Vec<EmotionSpan> {
    let mut spans = Vec::new();
    let mut cur_text = String::new();
    let mut cursor = 0;

    while cursor < text.len() {
        let rest = &text[cursor..];
        let next_bracket = rest.find('[');
        let next_special = rest.find("<|emotion_");

        let (rel_start, is_special) = match (next_bracket, next_special) {
            (Some(a), Some(b)) if b < a => (b, true),
            (Some(a), _) => (a, false),
            (None, Some(b)) => (b, true),
            (None, None) => {
                cur_text.push_str(rest);
                break;
            }
        };

        cur_text.push_str(&rest[..rel_start]);
        let after = &rest[rel_start..];
        let close_opt = if is_special {
            after.find("|>").map(|i| i + 2)
        } else {
            after.find(']').map(|i| i + 1)
        };

        let Some(end_rel) = close_opt else {
            cur_text.push_str(after);
            break;
        };

        let token = &after[..end_rel];
        if let Some(mapped) = map_emotion_tag(token) {
            if !cur_text.trim().is_empty() {
                spans.push(EmotionSpan::Text(std::mem::take(&mut cur_text)));
            } else {
                cur_text.clear();
            }
            spans.push(EmotionSpan::Emotion(mapped));
        } else {
            cur_text.push_str(token);
        }
        cursor += rel_start + end_rel;
    }

    if !cur_text.trim().is_empty() {
        spans.push(EmotionSpan::Text(cur_text));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_emotion_tags_and_preserves_unknown_brackets() {
        assert_eq!(map_emotion_tag("[cười]").as_deref(), Some("<|emotion_1|>"));
        assert_eq!(map_emotion_tag("[Chuckle]").as_deref(), Some("<|emotion_1|>"));
        assert_eq!(map_emotion_tag("[thở dài]").as_deref(), Some("<|emotion_2|>"));
        assert_eq!(map_emotion_tag("[SIGH]").as_deref(), Some("<|emotion_2|>"));
        assert_eq!(
            map_emotion_tag("[hắng giọng]").as_deref(),
            Some("<|emotion_3|>")
        );
        assert_eq!(
            map_emotion_tag("[clear throat]").as_deref(),
            Some("<|emotion_3|>")
        );
        assert_eq!(
            map_emotion_tag("<|emotion_2|>").as_deref(),
            Some("<|emotion_2|>")
        );
        assert_eq!(map_emotion_tag("[unknown]"), None);
    }

    #[test]
    fn splits_emotion_spans_cleanly() {
        let spans = split_emotion_spans("Xin chào [cười], tôi là [demo] <|emotion_3|>.");
        assert_eq!(
            spans,
            vec![
                EmotionSpan::Text("Xin chào ".into()),
                EmotionSpan::Emotion("<|emotion_1|>".into()),
                EmotionSpan::Text(", tôi là [demo] ".into()),
                EmotionSpan::Emotion("<|emotion_3|>".into()),
                EmotionSpan::Text(".".into()),
            ]
        );
    }
}
