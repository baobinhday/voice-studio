// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import type { DictKey } from "../../app/i18n";
import {
  AGE_OPTIONS,
  GENDER_OPTIONS,
  parseVoiceAttributeTags,
  STYLE_OPTIONS,
  TIMBRE_OPTIONS,
} from "../../features/voices/voiceAttributes";
import type { InstalledModel, ModelPresetVoice, VoiceProfile } from "../../lib/api";

export type VoiceOptionKind = "default" | "preset" | "cloned" | "designed";

export interface UnifiedVoiceOption {
  /** Select value sent to API: "" (or "__inherit__"), "preset:<id>", or "<voice_id>" */
  value: string;
  kind: VoiceOptionKind;
  rawId: string;
  displayName: string;
  initials: string;
  gender: string;
  age: string;
  accent: string;
  timbre: string;
  style: string;
  language: string;
  description: string;
  previewUrl: string | null;
  previewCached: boolean;
  isDefaultPreset: boolean;
  favorite: boolean;
  isCustomized: boolean;
  pitchSemitones: number;
  warmthDb: number;
  brightnessDb: number;
}

const GENDER_LABEL_LOOKUP: Record<string, DictKey> = Object.fromEntries(
  GENDER_OPTIONS.map((o) => [o.value, o.labelKey]),
);
const AGE_LABEL_LOOKUP: Record<string, DictKey> = Object.fromEntries(
  AGE_OPTIONS.map((o) => [o.value, o.labelKey]),
);
const TIMBRE_LABEL_LOOKUP: Record<string, DictKey> = Object.fromEntries(
  TIMBRE_OPTIONS.map((o) => [o.value, o.labelKey]),
);
const STYLE_LABEL_LOOKUP: Record<string, DictKey> = Object.fromEntries(
  STYLE_OPTIONS.map((o) => [o.value, o.labelKey]),
);

export const ACCENT_OPTIONS: ReadonlyArray<{ value: string; labelKey: DictKey }> = [
  { value: "north", labelKey: "voiceAccentNorth" },
  { value: "central", labelKey: "voiceAccentCentral" },
  { value: "south", labelKey: "voiceAccentSouth" },
  { value: "us", labelKey: "voiceAccentUs" },
  { value: "uk", labelKey: "voiceAccentUk" },
];

const ACCENT_LABEL_LOOKUP: Record<string, DictKey> = Object.fromEntries(
  ACCENT_OPTIONS.map((o) => [o.value, o.labelKey]),
);

const MALE_GRADIENTS = [
  "from-indigo-500 to-blue-600",
  "from-sky-500 to-indigo-600",
  "from-cyan-600 to-blue-700",
  "from-blue-500 to-teal-600",
] as const;

const FEMALE_GRADIENTS = [
  "from-rose-500 to-pink-600",
  "from-fuchsia-500 to-rose-600",
  "from-pink-500 to-violet-600",
  "from-purple-500 to-rose-500",
] as const;

const NEUTRAL_GRADIENTS = [
  "from-slate-500 to-indigo-600",
  "from-violet-500 to-indigo-600",
  "from-teal-500 to-emerald-600",
] as const;

function hashSeed(input: string): number {
  let hash = 0;
  for (let i = 0; i < input.length; i += 1) {
    hash = (hash * 31 + input.charCodeAt(i)) >>> 0;
  }
  return hash;
}

export function computeVoiceInitials(name: string): string {
  const cleaned = name
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .trim();
  if (!cleaned) return "V";
  const parts = cleaned.split(/\s+/).filter(Boolean);
  if (parts.length === 1) {
    return Array.from(parts[0]).slice(0, 2).join("").toUpperCase();
  }
  const first = Array.from(parts[0])[0] ?? "";
  const last = Array.from(parts[parts.length - 1])[0] ?? "";
  return `${first}${last}`.toUpperCase() || "V";
}

export function getVoiceAvatarGradient(
  seed: string,
  gender: string,
  kind: VoiceOptionKind,
): string {
  if (kind === "default") return "from-slate-500 to-indigo-600";
  const idx = hashSeed(seed);
  if (gender === "female") {
    return FEMALE_GRADIENTS[idx % FEMALE_GRADIENTS.length];
  }
  if (gender === "male") {
    return MALE_GRADIENTS[idx % MALE_GRADIENTS.length];
  }
  return NEUTRAL_GRADIENTS[idx % NEUTRAL_GRADIENTS.length];
}

export function getGenderLabelKey(gender: string): DictKey | null {
  return GENDER_LABEL_LOOKUP[gender] ?? null;
}

export function getAgeLabelKey(age: string): DictKey | null {
  return AGE_LABEL_LOOKUP[age] ?? null;
}

export function getAccentLabelKey(accent: string): DictKey | null {
  return ACCENT_LABEL_LOOKUP[accent] ?? null;
}

export function getStyleLabelKey(style: string): DictKey | null {
  return STYLE_LABEL_LOOKUP[style] ?? null;
}

export function getTimbreLabelKey(timbre: string): DictKey | null {
  return TIMBRE_LABEL_LOOKUP[timbre] ?? null;
}

export function toUnifiedPresetVoice(pv: ModelPresetVoice): UnifiedVoiceOption {
  const displayName = pv.name.trim() || pv.id;
  return {
    value: `preset:${pv.id}`,
    kind: "preset",
    rawId: pv.id,
    displayName,
    initials: computeVoiceInitials(displayName),
    gender: pv.gender || "",
    age: pv.age || "",
    accent: pv.accent || "",
    timbre: "",
    style: pv.style || "",
    language: (pv.language || "").toUpperCase(),
    description: pv.description && pv.description !== displayName ? pv.description : "",
    previewUrl: pv.preview_audio_url ?? null,
    previewCached: Boolean(pv.preview_cached),
    isDefaultPreset: Boolean(pv.is_default),
    favorite: Boolean(pv.favorite),
    isCustomized: Boolean(pv.is_customized),
    pitchSemitones: pv.pitch_semitones ?? 0,
    warmthDb: pv.warmth_db ?? 0,
    brightnessDb: pv.brightness_db ?? 0,
  };
}

export function toUnifiedSavedVoice(v: VoiceProfile): UnifiedVoiceOption {
  const parsed = parseVoiceAttributeTags(v.tags);
  let gender = "";
  let age = "";
  let timbre = "";
  let style = "";
  for (const { tag } of parsed) {
    if (tag.startsWith("gender:")) gender = tag.slice(7);
    else if (tag.startsWith("age:")) age = tag.slice(4);
    else if (tag.startsWith("timbre:")) timbre = tag.slice(7);
    else if (tag.startsWith("style:")) style = tag.slice(6);
  }
  const isDesigned =
    Boolean(v.design_prompt) || (v.tags ?? []).some((tag) => tag.trim() === "designed");
  const isFavorite = (v.tags ?? []).some((tag) => tag.trim() === "favorite");
  const firstSampleUrl = v.samples?.[0]?.audio_url ?? null;
  const displayName = v.name.trim() || v.id;

  return {
    value: v.id,
    kind: isDesigned ? "designed" : "cloned",
    rawId: v.id,
    displayName,
    initials: computeVoiceInitials(displayName),
    gender,
    age,
    accent: "",
    timbre,
    style,
    language: (v.language || "").toUpperCase(),
    description: v.description?.trim() || "",
    previewUrl: firstSampleUrl,
    previewCached: Boolean(firstSampleUrl),
    isDefaultPreset: false,
    favorite: isFavorite,
    isCustomized: false,
    pitchSemitones: v.pitch_semitones ?? 0,
    warmthDb: v.warmth_db ?? 0,
    brightnessDb: v.brightness_db ?? 0,
  };
}

/** Saved voice to start with on a model that cannot speak without one. */
export function pickReferenceVoiceId(
  voices: VoiceProfile[],
  model: InstalledModel | null | undefined,
): string {
  return (voices.find((v) => v.id === model?.default_voice) ?? voices[0])?.id ?? "";
}

export function buildDefaultVoiceOption(label: string): UnifiedVoiceOption {
  return {
    value: "",
    kind: "default",
    rawId: "__default__",
    displayName: label,
    initials: "DF",
    gender: "",
    age: "",
    accent: "",
    timbre: "",
    style: "",
    language: "",
    description: "",
    previewUrl: null,
    previewCached: false,
    isDefaultPreset: true,
    favorite: false,
    isCustomized: false,
    pitchSemitones: 0,
    warmthDb: 0,
    brightnessDb: 0,
  };
}
