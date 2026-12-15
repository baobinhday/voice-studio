export interface LanguageOption {
  code: string;
  name: string;
  label: string;
}

const ISO_639_1_CODES = [
  "aa", "ab", "ae", "af", "ak", "am", "an", "ar", "as", "av", "ay", "az",
  "ba", "be", "bg", "bi", "bm", "bn", "bo", "br", "bs",
  "ca", "ce", "ch", "co", "cr", "cs", "cu", "cv", "cy",
  "da", "de", "dv", "dz",
  "ee", "el", "en", "eo", "es", "et", "eu",
  "fa", "ff", "fi", "fj", "fo", "fr", "fy",
  "ga", "gd", "gl", "gn", "gu", "gv",
  "ha", "he", "hi", "ho", "hr", "ht", "hu", "hy", "hz",
  "ia", "id", "ie", "ig", "ii", "ik", "io", "is", "it", "iu",
  "ja", "jv",
  "ka", "kg", "ki", "kj", "kk", "kl", "km", "kn", "ko", "kr", "ks", "ku", "kv", "kw", "ky",
  "la", "lb", "lg", "li", "ln", "lo", "lt", "lu", "lv",
  "mg", "mh", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my",
  "na", "nb", "nd", "ne", "ng", "nl", "nn", "no", "nr", "nv", "ny",
  "oc", "oj", "om", "or", "os",
  "pa", "pi", "pl", "ps", "pt",
  "qu",
  "rm", "rn", "ro", "ru", "rw",
  "sa", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw",
  "ta", "te", "tg", "th", "ti", "tk", "tl", "tn", "to", "tr", "ts", "tt", "tw", "ty",
  "ug", "uk", "ur", "uz",
  "ve", "vi", "vo",
  "wa", "wo",
  "xh",
  "yi", "yo",
  "za", "zh", "zu",
] as const;

const POPULAR_CODES = [
  "en",
  "vi",
  "zh",
  "ja",
  "ko",
  "fr",
  "de",
  "es",
  "pt",
  "it",
  "ru",
  "ar",
  "hi",
  "th",
  "id",
  "ms",
  "tr",
  "nl",
  "pl",
  "uk",
] as const;

function buildWorldLanguages(): readonly LanguageOption[] {
  let display: Intl.DisplayNames | null = null;
  try {
    display = new Intl.DisplayNames(["en"], { type: "language" });
  } catch {
    display = null;
  }

  const byCode = new Map<string, LanguageOption>();
  for (const code of ISO_639_1_CODES) {
    let name = code.toUpperCase();
    if (display) {
      try {
        name = display.of(code) || name;
      } catch {
        // fallback to uppercase code
      }
    }
    byCode.set(code, {
      code,
      name,
      label: `${name} (${code.toUpperCase()})`,
    });
  }

  const popularSet = new Set<string>(POPULAR_CODES);
  const popular: LanguageOption[] = [];
  for (const code of POPULAR_CODES) {
    const item = byCode.get(code);
    if (item) popular.push(item);
  }

  const others = Array.from(byCode.values())
    .filter((item) => !popularSet.has(item.code))
    .sort((a, b) => a.name.localeCompare(b.name, "en"));

  return [...popular, ...others];
}

export const WORLD_LANGUAGES: readonly LanguageOption[] = buildWorldLanguages();

const LABEL_MAP = new Map<string, string>(
  WORLD_LANGUAGES.map((item) => [item.code, item.label]),
);

export function getLanguageLabel(code: string): string {
  const norm = code.trim().toLowerCase();
  return LABEL_MAP.get(norm) ?? code.toUpperCase();
}
