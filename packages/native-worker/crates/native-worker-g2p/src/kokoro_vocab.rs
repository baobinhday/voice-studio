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

/// Normalize raw `libespeak-ng` IPA phonemes into Kokoro/Paradee's Misaki-style token alphabet.
#[must_use]
pub fn espeak_ipa_to_kokoro(ipa: &str, espeak_voice: &str) -> String {
    let cleaned = ipa.replace(['^', '\u{0361}'], "");
    let voice_lower = espeak_voice.trim().to_ascii_lowercase();

    if voice_lower.starts_with("en") {
        let is_british = voice_lower == "en-gb";
        let mut out = cleaned;
        for (old, new) in [
            ("ʔˌn\u{0329}", "ʔn"),
            ("ʔn\u{0329}", "ʔn"),
            ("aɪ", "I"),
            ("aʊ", "W"),
            ("dʒ", "ʤ"),
            ("eɪ", "A"),
            ("tʃ", "ʧ"),
            ("ɔɪ", "Y"),
            ("ʲo", "jo"),
            ("ʲə", "jə"),
            ("ʲ", ""),
            ("ɚ", "əɹ"),
            ("r", "ɹ"),
            ("x", "k"),
            ("ç", "k"),
            ("ɐ", "ə"),
            ("ɬ", "l"),
            ("\u{0303}", ""),
        ] {
            out = out.replace(old, new);
        }

        // Convert syllabic consonant diacritic (`c` + U+0329) to `ᵊ` + `c`.
        let chars: Vec<char> = out.chars().collect();
        let mut syllabic = String::with_capacity(out.len());
        let mut i = 0;
        while i < chars.len() {
            let ch = chars[i];
            if ch == '\u{0329}' {
                i += 1;
                continue;
            }
            if !ch.is_whitespace() && chars.get(i + 1) == Some(&'\u{0329}') {
                syllabic.push('ᵊ');
                syllabic.push(ch);
                i += 2;
                continue;
            }
            syllabic.push(ch);
            i += 1;
        }
        out = syllabic;

        if is_british {
            for (old, new) in [("eə", "ɛː"), ("iə", "ɪə"), ("əʊ", "Q")] {
                out = out.replace(old, new);
            }
        } else {
            for (old, new) in [
                ("oʊ", "O"),
                ("ɜːɹ", "ɜɹ"),
                ("ɜː", "ɜɹ"),
                ("ɪə", "iə"),
                ("ː", ""),
            ] {
                out = out.replace(old, new);
            }
        }

        for (old, new) in [("o", "ɔ"), ("ɾ", "T"), ("ʔ", "t")] {
            out = out.replace(old, new);
        }
        out
    } else {
        let mut out = cleaned.replace('-', "");
        for (old, new) in [
            ("aɪ", "I"),
            ("aʊ", "W"),
            ("dz", "ʣ"),
            ("dʒ", "ʤ"),
            ("eɪ", "A"),
            ("oʊ", "O"),
            ("əʊ", "Q"),
            ("ss", "S"),
            ("ts", "ʦ"),
            ("tʃ", "ʧ"),
            ("ɔɪ", "Y"),
        ] {
            out = out.replace(old, new);
        }
        out
    }
}

const MIN_ORPHAN_WORDS: usize = 4;
const MIN_ORPHAN_CHARS: usize = 24;

const COMMON_ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie", "tp", "ts", "ths",
    "pgs", "gs", "bs", "ks", "cn", "q", "p", "tx", "tt", "ubnd", "tnhh", "cp", "vv", "vd", "tr",
    "ch",
];

const CONJUNCTIONS: &[&str] = &[
    "nhưng",
    "tuy",
    "nên",
    "vì",
    "bởi",
    "rồi",
    "hoặc",
    "còn",
    "khi",
    "nếu",
    "để",
    "mà",
    "và",
    "hay",
    "song",
    "nhằm",
    "trước",
    "sau",
    "trong",
    "theo",
    "but",
    "however",
    "although",
    "because",
    "while",
    "whereas",
    "which",
    "that",
    "and",
    "or",
    "so",
    "then",
    "when",
    "if",
    "since",
    "before",
    "after",
    "unless",
    "until",
];

fn is_closing_quote_or_bracket(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | '”' | '’' | ')' | ']' | '»' | '」' | '』' | '】'
    )
}

fn is_abbreviation_before_dot(buf_before_dot: &str, has_following_word: bool) -> bool {
    let trimmed = buf_before_dot.trim_end();
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '“' | '‘' | '/'))
        .next()
        .unwrap_or("");
    if last_token.is_empty() {
        return false;
    }
    if has_following_word {
        let mut chars = last_token.chars();
        if let (Some(only), None) = (chars.next(), chars.next())
            && only.is_alphabetic()
            && only.is_uppercase()
        {
            return true;
        }
    }
    let lower = last_token.to_lowercase();
    if lower.contains('.')
        && lower
            .split('.')
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphabetic()) && seg.chars().count() <= 4)
    {
        return true;
    }
    COMMON_ABBREVIATIONS.contains(&lower.as_str())
}

fn is_conjunction_word(raw_word: &str) -> bool {
    let cleaned = raw_word
        .trim_start_matches(|c: char| matches!(c, '"' | '\'' | '(' | '[' | '“' | '‘'))
        .trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '"' | '\'' | ')' | ']' | '”' | '’'))
        .to_lowercase();
    !cleaned.is_empty() && CONJUNCTIONS.contains(&cleaned.as_str())
}

fn is_orphan_split(left: &str, right: &str, total_words: usize) -> bool {
    if total_words < MIN_ORPHAN_WORDS * 2 {
        return false;
    }
    let left_words = left.split_whitespace().count();
    let right_words = right.split_whitespace().count();
    let left_chars = left.chars().count();
    let right_chars = right.chars().count();
    (left_words < MIN_ORPHAN_WORDS && left_chars < MIN_ORPHAN_CHARS)
        || (right_words < MIN_ORPHAN_WORDS && right_chars < MIN_ORPHAN_CHARS)
}

fn pick_closest(candidates: &[(usize, usize)], ideal: usize) -> Option<(usize, usize)> {
    candidates
        .iter()
        .copied()
        .min_by_key(|&(_, left_chars)| left_chars.abs_diff(ideal))
}

fn push_long_clause(clause: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut rem = clause.trim();
    while rem.chars().count() > max_chars {
        let rem_len = rem.chars().count();
        let parts = rem_len.div_ceil(max_chars).max(2);
        let ideal = rem_len / parts;
        let total_words = rem.split_whitespace().count();
        let min_tail_chars = MIN_ORPHAN_CHARS.min(max_chars / 4);
        let max_left = max_chars.min(rem_len.saturating_sub(min_tail_chars)).max(1);
        let min_left = (ideal / 2).max(min_tail_chars).min(max_left);

        let mut tier1 = Vec::new();
        let mut tier2 = Vec::new();
        let mut tier3 = Vec::new();
        let mut tier4 = Vec::new();
        let mut fallback_ws = Vec::new();

        let mut iter = rem.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            let after_byte = idx + ch.len_utf8();
            let next_char = iter.peek().map(|&(_, nc)| nc);

            if matches!(ch, '；' | '：')
                || (matches!(ch, ';' | ':' | '—' | '–')
                    && next_char.is_some_and(|nc| nc.is_whitespace()))
            {
                let left = rem[..after_byte].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty()
                    && !right.is_empty()
                    && left_chars >= min_left
                    && left_chars <= max_left
                    && !is_orphan_split(left, right, total_words)
                {
                    tier1.push((after_byte, left_chars));
                }
            }

            if matches!(ch, '，' | '、')
                || (matches!(ch, ',' | ')') && next_char.is_some_and(|nc| nc.is_whitespace()))
            {
                let left = rem[..after_byte].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty()
                    && !right.is_empty()
                    && left_chars >= min_left
                    && left_chars <= max_left
                    && !is_orphan_split(left, right, total_words)
                {
                    tier2.push((after_byte, left_chars));
                }
            }

            if ch.is_whitespace() && next_char.is_some_and(|nc| !nc.is_whitespace()) {
                let left = rem[..idx].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty() && !right.is_empty() && left_chars <= max_chars {
                    fallback_ws.push((after_byte, left_chars));
                    if left_chars >= min_left
                        && left_chars <= max_left
                        && !is_orphan_split(left, right, total_words)
                    {
                        let next_word = right.split_whitespace().next().unwrap_or("");
                        if is_conjunction_word(next_word) {
                            tier3.push((after_byte, left_chars));
                        }
                        tier4.push((after_byte, left_chars));
                    }
                }
            }
        }

        let chosen = pick_closest(&tier1, ideal)
            .or_else(|| pick_closest(&tier2, ideal))
            .or_else(|| pick_closest(&tier3, ideal))
            .or_else(|| pick_closest(&tier4, ideal))
            .or_else(|| pick_closest(&fallback_ws, ideal));

        if let Some((split_byte, _)) = chosen {
            let left = rem[..split_byte].trim();
            let right = rem[split_byte..].trim();
            if !left.is_empty() && !right.is_empty() {
                out.push(left.to_string());
                rem = right;
                continue;
            }
        }

        let cut_chars = ideal.min(max_chars).max(1);
        let cut_byte = rem
            .char_indices()
            .nth(cut_chars)
            .map_or(rem.len(), |(b, _)| b);
        if cut_byte == 0 || cut_byte >= rem.len() {
            break;
        }
        let left = rem[..cut_byte].trim();
        let right = rem[cut_byte..].trim();
        if left.is_empty() || right.is_empty() {
            break;
        }
        out.push(left.to_string());
        rem = right;
    }
    if !rem.is_empty() {
        out.push(rem.to_string());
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
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\n' {
            let s = buf.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            buf.clear();
            continue;
        }

        if matches!(ch, '。' | '！' | '？') {
            buf.push(ch);
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let s = buf.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            buf.clear();
            continue;
        }

        if ch == '.' && chars.peek() == Some(&'.') {
            buf.push(ch);
            while chars.peek() == Some(&'.') {
                buf.push(chars.next().unwrap());
            }
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let at_eof = chars.peek().is_none();
            let upper_after_ws = if chars.peek().is_some_and(|next| next.is_whitespace()) {
                let mut la = chars.clone();
                while la.peek().is_some_and(|c| c.is_whitespace()) {
                    la.next();
                }
                la.peek().is_some_and(|c| c.is_uppercase())
            } else {
                false
            };
            if at_eof || upper_after_ws {
                let s = buf.trim();
                if !s.is_empty() {
                    sentences.push(s.to_string());
                }
                buf.clear();
            }
            continue;
        }

        if matches!(ch, '.' | '!' | '?' | '…') {
            let is_dot = ch == '.';
            if is_dot
                && buf.chars().next_back().is_some_and(|prev| prev.is_ascii_digit())
                && chars.peek().is_some_and(|next| next.is_ascii_digit())
            {
                buf.push(ch);
                continue;
            }
            let before_punct = if is_dot { buf.clone() } else { String::new() };
            buf.push(ch);
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let at_eof = chars.peek().is_none();
            let followed_by_ws = chars.peek().is_some_and(|next| next.is_whitespace());
            if at_eof || followed_by_ws {
                if is_dot && is_abbreviation_before_dot(&before_punct, followed_by_ws) {
                    continue;
                }
                let s = buf.trim();
                if !s.is_empty() {
                    sentences.push(s.to_string());
                }
                buf.clear();
            }
            continue;
        }

        buf.push(ch);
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

    #[test]
    fn split_text_chunks_protects_abbreviations_and_balances_long_sentences() {
        let abbr = "Theo TS. Nguyễn Văn A. tại TP. HCM, tỷ lệ đạt 7.5% rồi.";
        assert_eq!(split_text_chunks(abbr, 80), vec![abbr]);

        let long_sent = "Hôm nay trời rất đẹp ở Hà Nội, chúng ta cùng nhau đi dạo quanh hồ Gươm yên bình, trò chuyện vui vẻ suốt buổi sáng rồi ghé quán cà phê quen thuộc để nghỉ ngơi.";
        let chunks = split_text_chunks(long_sent, 100);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].ends_with(','));
        assert!(chunks[0].split_whitespace().count() >= 4);
        assert!(chunks[1].split_whitespace().count() >= 4);
        assert!(chunks.iter().all(|c| c.chars().count() <= 100));
    }

    #[test]
    fn espeak_ipa_to_kokoro_maps_english_and_multilingual_diphthongs() {
        assert_eq!(espeak_ipa_to_kokoro("hɛloʊ", "en-us"), "hɛlO");
        assert_eq!(espeak_ipa_to_kokoro("haɪ", "en-us"), "hI");
        assert_eq!(espeak_ipa_to_kokoro("tʃaɪld", "en-us"), "ʧIld");
        assert_eq!(espeak_ipa_to_kokoro("dʒɔɪ", "en-us"), "ʤY");
        assert_eq!(espeak_ipa_to_kokoro("na\u{0361}ʊ", "en-us"), "nW");
        assert_eq!(espeak_ipa_to_kokoro("bɜːɹd", "en-us"), "bɜɹd");
        assert_eq!(espeak_ipa_to_kokoro("ɡəʊ", "en-gb"), "ɡQ");
        assert_eq!(espeak_ipa_to_kokoro("keə", "en-gb"), "kɛː");
        assert_eq!(espeak_ipa_to_kokoro("bʌtn\u{0329}", "en-us"), "bʌtᵊn");
        assert_eq!(espeak_ipa_to_kokoro("ʔˌn\u{0329}", "en-us"), "tn");
        assert_eq!(espeak_ipa_to_kokoro("bɔ̃ʒuʁ", "fr-fr"), "bɔ̃ʒuʁ");
        assert_eq!(espeak_ipa_to_kokoro("tʃa-o", "es"), "ʧao");
        assert_eq!(espeak_ipa_to_kokoro("nəməsteː", "hi"), "nəməsteː");
    }
}
