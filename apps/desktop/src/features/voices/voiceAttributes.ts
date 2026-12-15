import type { DictKey } from "../../app/i18n";

export type GenderAttr = "male" | "female";
export type AgeAttr = "child" | "teen" | "young" | "adult" | "mature" | "senior";
export type TimbreAttr = "warm" | "clear" | "deep" | "bright" | "soft";
export type StyleAttr =
  | "story"
  | "conversational"
  | "news"
  | "promo"
  | "documentary"
  | "podcast"
  | "educational"
  | "dramatic"
  | "playful"
  | "calm";

export interface VoiceAttributeSelection {
  gender?: GenderAttr;
  age?: AgeAttr;
  timbre?: TimbreAttr;
  style?: StyleAttr;
}

export interface VoiceAttributeOption<T extends string> {
  value: T;
  labelKey: DictKey;
}

export const GENDER_OPTIONS: readonly VoiceAttributeOption<GenderAttr>[] = [
  { value: "male", labelKey: "designGenderMale" },
  { value: "female", labelKey: "designGenderFemale" },
];

export const AGE_OPTIONS: readonly VoiceAttributeOption<AgeAttr>[] = [
  { value: "child", labelKey: "designAgeChild" },
  { value: "teen", labelKey: "designAgeTeen" },
  { value: "young", labelKey: "designAgeYoung" },
  { value: "adult", labelKey: "designAgeAdult" },
  { value: "mature", labelKey: "designAgeMature" },
  { value: "senior", labelKey: "designAgeSenior" },
];

export const TIMBRE_OPTIONS: readonly VoiceAttributeOption<TimbreAttr>[] = [
  { value: "warm", labelKey: "designTimbreWarm" },
  { value: "clear", labelKey: "designTimbreClear" },
  { value: "deep", labelKey: "designTimbreDeep" },
  { value: "bright", labelKey: "designTimbreBright" },
  { value: "soft", labelKey: "designTimbreSoft" },
];

export const STYLE_OPTIONS: readonly VoiceAttributeOption<StyleAttr>[] = [
  { value: "story", labelKey: "designStyleStory" },
  { value: "conversational", labelKey: "designStyleConversational" },
  { value: "news", labelKey: "designStyleNews" },
  { value: "promo", labelKey: "designStylePromo" },
  { value: "documentary", labelKey: "designStyleDocumentary" },
  { value: "podcast", labelKey: "designStylePodcast" },
  { value: "educational", labelKey: "designStyleEducational" },
  { value: "dramatic", labelKey: "designStyleDramatic" },
  { value: "playful", labelKey: "designStylePlayful" },
  { value: "calm", labelKey: "designStyleCalm" },
];

const TAG_LABEL_LOOKUP: Record<string, DictKey> = {
  ...Object.fromEntries(GENDER_OPTIONS.map((o) => [`gender:${o.value}`, o.labelKey])),
  ...Object.fromEntries(AGE_OPTIONS.map((o) => [`age:${o.value}`, o.labelKey])),
  ...Object.fromEntries(TIMBRE_OPTIONS.map((o) => [`timbre:${o.value}`, o.labelKey])),
  ...Object.fromEntries(STYLE_OPTIONS.map((o) => [`style:${o.value}`, o.labelKey])),
};

export function buildVoiceAttributeTags(attrs: VoiceAttributeSelection): string[] {
  const tags: string[] = [];
  if (attrs.gender) tags.push(`gender:${attrs.gender}`);
  if (attrs.age) tags.push(`age:${attrs.age}`);
  if (attrs.timbre) tags.push(`timbre:${attrs.timbre}`);
  if (attrs.style) tags.push(`style:${attrs.style}`);
  return tags;
}

export function parseVoiceAttributeTags(
  tags: string[] | undefined,
): Array<{ tag: string; labelKey: DictKey }> {
  if (!tags || tags.length === 0) return [];
  const seen = new Set<string>();
  const resolved: Array<{ tag: string; labelKey: DictKey }> = [];
  for (const raw of tags) {
    const tag = raw.trim();
    if (!tag || seen.has(tag)) continue;
    const labelKey = TAG_LABEL_LOOKUP[tag];
    if (!labelKey) continue;
    seen.add(tag);
    resolved.push({ tag, labelKey });
  }
  return resolved;
}
