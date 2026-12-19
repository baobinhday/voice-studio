//! Pure-Rust Vietnamese text normalization (NFC, abbreviations, dates, times, currency, numbers).

use unicode_normalization::UnicodeNormalization;

const DIGITS: [&str; 10] = [
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín",
];

fn read_three_digits(n: u64, force_hundreds: bool) -> String {
    let hundreds = n / 100;
    let tens = (n % 100) / 10;
    let ones = n % 10;
    let mut parts = Vec::with_capacity(5);

    if hundreds > 0 || force_hundreds {
        parts.push(DIGITS[hundreds as usize]);
        parts.push("trăm");
    }

    match tens {
        0 => {
            if ones > 0 {
                if hundreds > 0 || force_hundreds {
                    parts.push("lẻ");
                }
                parts.push(DIGITS[ones as usize]);
            }
        }
        1 => {
            parts.push("mười");
            if ones == 5 {
                parts.push("lăm");
            } else if ones > 0 {
                parts.push(DIGITS[ones as usize]);
            }
        }
        t => {
            parts.push(DIGITS[t as usize]);
            parts.push("mươi");
            match ones {
                0 => {}
                1 => parts.push("mốt"),
                4 => parts.push("tư"),
                5 => parts.push("lăm"),
                u => parts.push(DIGITS[u as usize]),
            }
        }
    }

    parts.join(" ")
}

/// Convert a non-negative integer (`0..=999_999_999_999`) to natural Vietnamese words.
#[must_use]
pub fn number_to_vietnamese(n: u64) -> String {
    if n == 0 {
        return "không".to_string();
    }
    if n > 999_999_999_999 {
        return n
            .to_string()
            .bytes()
            .map(|b| DIGITS[(b - b'0') as usize])
            .collect::<Vec<_>>()
            .join(" ");
    }

    let scales: [(u64, &str); 4] = [
        (1_000_000_000, "tỷ"),
        (1_000_000, "triệu"),
        (1_000, "nghìn"),
        (1, ""),
    ];

    let mut remaining = n;
    let mut started = false;
    let mut out = Vec::new();

    for (divisor, label) in scales {
        let group = remaining / divisor;
        remaining %= divisor;
        if group == 0 {
            continue;
        }
        let words = read_three_digits(group, started);
        out.push(words);
        if !label.is_empty() {
            out.push(label.to_string());
        }
        started = true;
    }

    out.join(" ")
}

fn read_decimal_str(raw: &str) -> String {
    let cleaned = raw.replace('.', "");
    let Some((int_part, frac_part)) = cleaned.split_once(',') else {
        return cleaned
            .parse::<u64>()
            .map_or_else(|_| raw.to_string(), number_to_vietnamese);
    };

    let int_words = int_part
        .parse::<u64>()
        .map_or_else(|_| int_part.to_string(), number_to_vietnamese);
    let frac_words = if frac_part.starts_with('0') && frac_part.len() > 1 {
        frac_part
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| DIGITS[(b - b'0') as usize])
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        frac_part
            .parse::<u64>()
            .map_or_else(|_| frac_part.to_string(), number_to_vietnamese)
    };
    format!("{int_words} phẩy {frac_words}")
}

fn expand_abbreviations(text: &str) -> String {
    let rules = [
        ("PGS.", "phó giáo sư "),
        ("ThS.", "thạc sĩ "),
        ("TP.", "thành phố "),
        ("GS.", "giáo sư "),
        ("TS.", "tiến sĩ "),
        ("BS.", "bác sĩ "),
    ];
    let mut out = text.to_string();
    for (abbr, expanded) in rules {
        out = out.replace(abbr, expanded);
    }
    out
}

fn try_parse_date(token: &str) -> Option<String> {
    let parts: Vec<&str> = token.split('/').collect();
    if parts.len() != 3 || !parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    let day = parts[0].parse::<u64>().ok()?;
    let month = parts[1].parse::<u64>().ok()?;
    let year = parts[2].parse::<u64>().ok()?;
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) || !(1000..=9999).contains(&year) {
        return None;
    }
    Some(format!(
        "ngày {} tháng {} năm {}",
        number_to_vietnamese(day),
        number_to_vietnamese(month),
        number_to_vietnamese(year),
    ))
}

fn try_parse_time(token: &str) -> Option<String> {
    let (h_str, m_str) = token.split_once(':')?;
    if h_str.is_empty()
        || m_str.is_empty()
        || m_str.len() > 2
        || !h_str.bytes().all(|b| b.is_ascii_digit())
        || !m_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let hour = h_str.parse::<u64>().ok()?;
    let minute = m_str.parse::<u64>().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }
    if minute == 0 {
        Some(format!("{} giờ", number_to_vietnamese(hour)))
    } else {
        Some(format!(
            "{} giờ {} phút",
            number_to_vietnamese(hour),
            number_to_vietnamese(minute)
        ))
    }
}

fn is_numeric_body(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
        && s.bytes().any(|b| b.is_ascii_digit())
}

fn strip_edge_punctuation(token: &str) -> (&str, &str, &str) {
    let start = token
        .char_indices()
        .find(|&(_, ch)| !matches!(ch, '(' | '[' | '"' | '“' | '\''))
        .map_or(token.len(), |(i, _)| i);
    let end = token
        .char_indices()
        .rev()
        .find(|&(_, ch)| !matches!(ch, ',' | '.' | ';' | '!' | '?' | ')' | ']' | '"' | '”' | '\''))
        .map_or(start, |(i, ch)| i + ch.len_utf8());
    let end = end.max(start);
    (&token[..start], &token[start..end], &token[end..])
}

fn normalize_token(token: &str) -> String {
    let (prefix, core, suffix) = strip_edge_punctuation(token);
    if core.is_empty() {
        return token.to_string();
    }

    if let Some(date_words) = try_parse_date(core) {
        return format!("{prefix}{date_words}{suffix}");
    }
    if let Some(time_words) = try_parse_time(core) {
        return format!("{prefix}{time_words}{suffix}");
    }

    let lower = core.to_lowercase();
    if let Some(num) = core.strip_suffix('%')
        && is_numeric_body(num)
    {
        return format!("{prefix}{} phần trăm{suffix}", read_decimal_str(num));
    }
    if let Some(num) = core.strip_prefix('$')
        && is_numeric_body(num)
    {
        return format!("{prefix}{} đô la{suffix}", read_decimal_str(num));
    }
    for cur_suffix in ["vnđ", "vnd", "đ"] {
        if let Some(stripped_len) = lower.len().checked_sub(cur_suffix.len())
            && lower.ends_with(cur_suffix)
            && core.is_char_boundary(stripped_len)
        {
            let num = &core[..stripped_len];
            if is_numeric_body(num) {
                return format!("{prefix}{} đồng{suffix}", read_decimal_str(num));
            }
        }
    }
    if is_numeric_body(core) {
        // Treat thousands-separated integers like `50.000` and decimals like `12,5` uniformly.
        let looks_thousands = core.contains('.') && !core.contains(',') && {
            let groups: Vec<&str> = core.split('.').collect();
            groups.len() >= 2 && groups[1..].iter().all(|g| g.len() == 3)
        };
        if looks_thousands || core.contains(',') {
            return format!("{prefix}{}{suffix}", read_decimal_str(core));
        }
        if let Ok(int_val) = core.parse::<u64>() {
            return format!("{prefix}{}{suffix}", number_to_vietnamese(int_val));
        }
        if let Some((a, b)) = core.split_once('.')
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit())
        {
            let as_comma = format!("{a},{b}");
            return format!("{prefix}{}{suffix}", read_decimal_str(&as_comma));
        }
    }

    token.to_string()
}

/// Normalize Vietnamese text (NFC, abbreviations, dates, times, currency, percentages, numbers).
#[must_use]
pub fn normalize_vietnamese_text(input: &str) -> String {
    let nfc: String = input.nfc().collect();
    let expanded = expand_abbreviations(&nfc);
    let normalized_tokens: Vec<String> = expanded
        .split_whitespace()
        .map(normalize_token)
        .collect();

    // Handle standalone currency markers following a number (e.g. "50.000 VNĐ" -> "năm mươi nghìn đồng").
    let mut merged = Vec::with_capacity(normalized_tokens.len());
    for tok in normalized_tokens {
        let lower = tok.trim_end_matches([',', '.', ';', '!', '?']).to_lowercase();
        if matches!(lower.as_str(), "vnđ" | "vnd" | "đ") {
            let trailing = &tok[tok.trim_end_matches([',', '.', ';', '!', '?']).len()..];
            merged.push(format!("đồng{trailing}"));
        } else {
            merged.push(tok);
        }
    }

    merged.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_numbers_with_vietnamese_rules() {
        assert_eq!(number_to_vietnamese(0), "không");
        assert_eq!(number_to_vietnamese(15), "mười lăm");
        assert_eq!(number_to_vietnamese(21), "hai mươi mốt");
        assert_eq!(number_to_vietnamese(105), "một trăm lẻ năm");
        assert_eq!(number_to_vietnamese(2026), "hai nghìn không trăm hai mươi sáu");
        assert_eq!(
            number_to_vietnamese(1_250_000),
            "một triệu hai trăm năm mươi nghìn"
        );
    }

    #[test]
    fn normalizes_dates_times_percentages_currency_and_abbreviations() {
        let out = normalize_vietnamese_text(
            "TP. Hà Nội ngày 19/12/2026 lúc 08:30 giảm 12,5% giá 50.000 VNĐ và $10.",
        );
        assert!(out.contains("thành phố Hà Nội"), "got: {out}");
        assert!(
            out.contains("ngày mười chín tháng mười hai năm hai nghìn không trăm hai mươi sáu"),
            "got: {out}"
        );
        assert!(out.contains("tám giờ ba mươi phút"), "got: {out}");
        assert!(out.contains("mười hai phẩy năm phần trăm"), "got: {out}");
        assert!(out.contains("năm mươi nghìn đồng"), "got: {out}");
        assert!(out.contains("mười đô la."), "got: {out}");
        assert_eq!(
            normalize_vietnamese_text("Giá 50000đ"),
            "Giá năm mươi nghìn đồng"
        );
    }
}
