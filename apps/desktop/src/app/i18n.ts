// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { create } from "zustand";

import { type DictKey, enDict, type LocaleDict } from "./locales/en";
import { esDict } from "./locales/es";
import { frDict } from "./locales/fr";
import { jaDict } from "./locales/ja";
import { koDict } from "./locales/ko";
import { viDict } from "./locales/vi";
import { zhDict } from "./locales/zh";

export type Locale = "en" | "vi" | "zh" | "ja" | "ko" | "es" | "fr";
export type { DictKey, LocaleDict };

interface LocaleOption {
  id: Locale;
  label: string;
  shortCode: string;
}

const LOCALE_OPTIONS: LocaleOption[] = [
  { id: "en", label: "English", shortCode: "EN" },
  { id: "vi", label: "Tiếng Việt", shortCode: "VI" },
  { id: "zh", label: "中文 (简体)", shortCode: "中文" },
  { id: "ja", label: "日本語", shortCode: "日本語" },
  { id: "ko", label: "한국어", shortCode: "한국어" },
  { id: "es", label: "Español", shortCode: "ES" },
  { id: "fr", label: "Français", shortCode: "FR" },
];

/** The web app ships English and Vietnamese only; the build drops the other dictionaries. */
export const DICT: Partial<Record<Locale, LocaleDict>> & { en: LocaleDict } =
  import.meta.env.VITE_WEB_APP === "true"
    ? { en: enDict, vi: viDict }
    : {
        en: enDict,
        vi: viDict,
        zh: zhDict,
        ja: jaDict,
        ko: koDict,
        es: esDict,
        fr: frDict,
      };

export const SUPPORTED_LOCALES: ReadonlyArray<LocaleOption> = LOCALE_OPTIONS.filter(
  (item) => item.id in DICT,
);

const LOCALE_STORAGE_KEY = "voice-studio-locale";
const VALID_LOCALE_IDS = new Set<string>(SUPPORTED_LOCALES.map((item) => item.id));

function readInitialLocale(): Locale {
  if (typeof window === "undefined") return "en";
  try {
    const saved = localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved && VALID_LOCALE_IDS.has(saved)) return saved as Locale;
  } catch {
    // ignore storage errors
  }
  return "en";
}

interface I18nState {
  locale: Locale;
  setLocale: (locale: Locale) => void;
}

export const useI18nStore = create<I18nState>((set) => ({
  locale: readInitialLocale(),
  setLocale: (locale) => {
    try {
      localStorage.setItem(LOCALE_STORAGE_KEY, locale);
    } catch {
      // ignore storage errors
    }
    set({ locale });
  },
}));

export function translate(key: DictKey): string {
  const locale = useI18nStore.getState().locale;
  return DICT[locale]?.[key] ?? DICT.en[key];
}

export function useT() {
  const locale = useI18nStore((s) => s.locale);
  return {
    locale,
    setLocale: useI18nStore((s) => s.setLocale),
    t: (key: DictKey) => DICT[locale]?.[key] ?? DICT.en[key],
  };
}
