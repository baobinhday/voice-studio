//! Kokoro-82M v1.0 IPA vocabulary mapping and sentence chunking helpers.

use std::collections::HashMap;

/// Exact default Kokoro-82M v1.0 IPA symbol-to-ID map from `hexgrad/Kokoro-82M/config.json`.
#[must_use]
pub fn kokoro_default_vocab() -> HashMap<String, i64> {
    let entries: &[(&str, i64)] = &[
        (";", 1),
        (":", 2),
        (",", 3),
        (".", 4),
        ("!", 5),
        ("?", 6),
        ("—", 9),
        ("…", 10),
        ("\"", 11),
        ("(", 12),
        (")", 13),
        ("“", 14),
        ("”", 15),
        (" ", 16),
        ("\u{0303}", 17),
        ("ʣ", 18),
        ("ʥ", 19),
        ("ʦ", 20),
        ("ʨ", 21),
        ("ᵝ", 22),
        ("\u{AB67}", 23),
        ("A", 24),
        ("I", 25),
        ("O", 31),
        ("Q", 33),
        ("S", 35),
        ("T", 36),
        ("W", 39),
        ("Y", 41),
        ("ᵊ", 42),
        ("a", 43),
        ("b", 44),
        ("c", 45),
        ("d", 46),
        ("e", 47),
        ("f", 48),
        ("h", 50),
        ("i", 51),
        ("j", 52),
        ("k", 53),
        ("l", 54),
        ("m", 55),
        ("n", 56),
        ("o", 57),
        ("p", 58),
        ("q", 59),
        ("r", 60),
        ("s", 61),
        ("t", 62),
        ("u", 63),
        ("v", 64),
        ("w", 65),
        ("x", 66),
        ("y", 67),
        ("z", 68),
        ("ɑ", 69),
        ("ɐ", 70),
        ("ɒ", 71),
        ("æ", 72),
        ("β", 75),
        ("ɔ", 76),
        ("ɕ", 77),
        ("ç", 78),
        ("ɖ", 80),
        ("ð", 81),
        ("ʤ", 82),
        ("ə", 83),
        ("ɚ", 85),
        ("ɛ", 86),
        ("ɜ", 87),
        ("ɟ", 90),
        ("ɡ", 92),
        ("ɥ", 99),
        ("ɨ", 101),
        ("ɪ", 102),
        ("ʝ", 103),
        ("ɯ", 110),
        ("ɰ", 111),
        ("ŋ", 112),
        ("ɳ", 113),
        ("ɲ", 114),
        ("ɴ", 115),
        ("ø", 116),
        ("ɸ", 118),
        ("θ", 119),
        ("œ", 120),
        ("ɹ", 123),
        ("ɾ", 125),
        ("ɻ", 126),
        ("ʁ", 128),
        ("ɽ", 129),
        ("ʂ", 130),
        ("ʃ", 131),
        ("ʈ", 132),
        ("ʧ", 133),
        ("ʊ", 135),
        ("ʋ", 136),
        ("ʌ", 138),
        ("ɣ", 139),
        ("ɤ", 140),
        ("χ", 142),
        ("ʎ", 143),
        ("ʒ", 147),
        ("ʔ", 148),
        ("ˈ", 156),
        ("ˌ", 157),
        ("ː", 158),
        ("ʰ", 162),
        ("ʲ", 164),
        ("↓", 169),
        ("→", 171),
        ("↗", 172),
        ("↘", 173),
        ("ᵻ", 177),
    ];
    entries
        .iter()
        .map(|&(sym, id)| (sym.to_string(), id))
        .collect()
}

/// Map IPA characters to Kokoro token IDs, skipping unknown symbols and clamping to `max_tokens`.
#[must_use]
pub fn ipa_to_kokoro_ids(ipa: &str, vocab: &HashMap<String, i64>, max_tokens: usize) -> Vec<i64> {
    let mut ids = Vec::with_capacity(ipa.len().min(max_tokens));
    let mut buf = [0_u8; 4];
    for ch in ipa.chars() {
        if ids.len() >= max_tokens {
            break;
        }
        let key = ch.encode_utf8(&mut buf);
        if let Some(&id) = vocab.get(key) {
            ids.push(id);
        }
    }
    ids
}

fn push_long_clause(clause: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut current = String::new();
    for word in clause.split_whitespace() {
        if current.is_empty() {
            current.push_str(word);
        } else if current.chars().count() + 1 + word.chars().count() <= max_chars {
            current.push(' ');
            current.push_str(word);
        } else {
            out.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
}

/// Split input text into sentence-aligned chunks no longer than `max_chars` characters.
#[must_use]
pub fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(16);
    let mut sentences = Vec::new();
    let mut buf = String::new();

    for ch in trimmed.chars() {
        buf.push(ch);
        if matches!(ch, '.' | '!' | '?' | ';' | '\n') {
            let s = buf.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            buf.clear();
        }
    }
    let tail = buf.trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    for sentence in sentences {
        let s_len = sentence.chars().count();
        if s_len > limit {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            push_long_clause(&sentence, limit, &mut chunks);
            continue;
        }
        if current.is_empty() {
            current = sentence;
        } else if current.chars().count() + 1 + s_len <= limit {
            current.push(' ');
            current.push_str(&sentence);
        } else {
            chunks.push(std::mem::take(&mut current));
            current = sentence;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_lookup_and_max_token_clamping() {
        let vocab = kokoro_default_vocab();
        assert_eq!(vocab.len(), 114);
        let ids = ipa_to_kokoro_ids("həˈloʊ #", &vocab, 4);
        assert_eq!(ids, vec![50, 83, 156, 54]);

        let full = ipa_to_kokoro_ids("həˈloʊ #!", &vocab, 510);
        assert_eq!(full, vec![50, 83, 156, 54, 57, 135, 16, 5]);
    }

    #[test]
    fn split_text_chunks_respects_boundaries_and_limit() {
        let text = "Hello world. This is a second sentence! And a third one?";
        let chunks = split_text_chunks(text, 35);
        assert_eq!(
            chunks,
            vec!["Hello world.", "This is a second sentence!", "And a third one?"]
        );

        let long_clause = "word ".repeat(20);
        let split_long = split_text_chunks(&long_clause, 25);
        assert!(split_long.len() >= 4);
        assert!(split_long.iter().all(|c| c.chars().count() <= 25));
    }
}
