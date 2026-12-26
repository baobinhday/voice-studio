import type { Locale } from "../../app/i18n";

export function capLabelKey(cap: string) {
  switch (cap) {
    case "voice_cloning":
      return "capCloning" as const;
    case "preset_voices":
      return "capPresetVoices" as const;
    case "voice_design":
      return "capVoiceDesign" as const;
    case "fast":
      return "capFast" as const;
    case "emotions":
      return "capEmotions" as const;
    case "vocals":
      return "capVocals" as const;
    case "instrumental":
      return "capInstrumental" as const;
    case "music_cover":
      return "capMusicCover" as const;
    case "music_repaint":
      return "capMusicRepaint" as const;
    case "stem_2":
      return "capStem2" as const;
    case "stem_4":
      return "capStem4" as const;
    case "pitch_shift":
      return "capPitchShift" as const;
    default:
      return null;
  }
}

export function taskLabelKey(task: string) {
  switch (task) {
    case "stt":
      return "modelsTaskStt" as const;
    case "music":
    case "music_suite":
      return "modelsTaskMusic" as const;
    case "stem":
      return "modelsTaskStem" as const;
    case "svc":
      return "modelsTaskSvc" as const;
    default:
      return "modelsTaskTts" as const;
  }
}

export function formatCatalogLang(tag: string, locale: Locale): string {
  if (locale !== "vi") return tag;
  if (tag === "Multilingual") return "Đa ngôn ngữ";
  if (tag === "VI (Community)") return "VI (Cộng đồng)";
  if (tag.endsWith(" languages")) {
    return `${tag.slice(0, -" languages".length)} ngôn ngữ`;
  }
  return tag;
}
