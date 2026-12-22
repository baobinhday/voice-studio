//! Shared G2P utilities for native Rust TTS workers:
//! dynamic `libespeak-ng` FFI, pure-Rust Vietnamese text normalization, and Kokoro IPA vocab.

pub mod espeak;
pub mod kokoro_vocab;
pub mod sea_g2p;
pub mod vi_normalizer;

pub use espeak::{G2pError, is_espeak_available, text_to_ipa};
pub use kokoro_vocab::{
    espeak_ipa_to_kokoro, ipa_to_kokoro_ids, kokoro_default_vocab, split_text_chunks,
};
pub use sea_g2p::SeaG2pRuntime;
pub use vi_normalizer::normalize_vietnamese_text;
