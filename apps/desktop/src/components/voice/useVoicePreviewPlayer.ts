import { toast } from "@heroui/react";
import { create } from "zustand";

import { translate } from "../../app/i18n";
import { getEngineBaseUrl, previewModelPresetVoice } from "../../lib/api";
import type { UnifiedVoiceOption } from "./voiceProfileUtils";

interface VoicePreviewStoreState {
  playingKey: string | null;
  loadingKey: string | null;
  cachedUrls: Record<string, string>;
  stopPreview: () => void;
  togglePreview: (params: {
    option: UnifiedVoiceOption;
    modelId: string;
    onCached?: () => void;
  }) => Promise<void>;
}

let sharedAudioEl: HTMLAudioElement | null = null;
let activePlaySeq = 0;

function ensureAudioElement(): HTMLAudioElement | null {
  if (typeof window === "undefined") return null;
  if (!sharedAudioEl) {
    sharedAudioEl = new Audio();
    sharedAudioEl.addEventListener("ended", () => {
      useVoicePreviewStore.setState({ playingKey: null });
    });
    sharedAudioEl.addEventListener("error", () => {
      const { playingKey, cachedUrls } = useVoicePreviewStore.getState();
      if (playingKey && cachedUrls[playingKey]) {
        const next = { ...cachedUrls };
        delete next[playingKey];
        useVoicePreviewStore.setState({ playingKey: null, cachedUrls: next });
        return;
      }
      useVoicePreviewStore.setState({ playingKey: null });
    });
  }
  return sharedAudioEl;
}

export function buildVoicePreviewKey(modelId: string, option: UnifiedVoiceOption): string {
  if (option.kind === "cloned" || option.kind === "designed") {
    return `saved:${option.rawId}`;
  }
  return `model:${modelId || "none"}:${option.kind === "default" ? "__default__" : option.rawId}`;
}

export const useVoicePreviewStore = create<VoicePreviewStoreState>((set, get) => ({
  playingKey: null,
  loadingKey: null,
  cachedUrls: {},

  stopPreview: () => {
    activePlaySeq += 1;
    if (sharedAudioEl) {
      sharedAudioEl.pause();
      sharedAudioEl.currentTime = 0;
    }
    set({ playingKey: null, loadingKey: null });
  },

  togglePreview: async ({ option, modelId, onCached }) => {
    const key = buildVoicePreviewKey(modelId, option);
    const audio = ensureAudioElement();
    const { playingKey, loadingKey, cachedUrls } = get();

    if (playingKey === key && audio && !audio.paused) {
      audio.pause();
      audio.currentTime = 0;
      set({ playingKey: null });
      return;
    }

    if (loadingKey === key) return;

    if (audio && !audio.paused) {
      audio.pause();
      audio.currentTime = 0;
    }

    const seq = ++activePlaySeq;

    try {
      const baseUrl = await getEngineBaseUrl();
      let audioPath = option.previewUrl || cachedUrls[key] || null;

      if (!audioPath) {
        if (option.kind === "cloned" || option.kind === "designed") {
          toast.warning(translate("toastErrorTitle"), {
            description: translate("voicePickerPreviewNoSample"),
            timeout: 5000,
          });
          return;
        }
        if (!modelId) {
          toast.warning(translate("toastErrorTitle"), {
            description: translate("noTtsModels"),
            timeout: 5000,
          });
          return;
        }

        set({ playingKey: null, loadingKey: key });
        const res = await previewModelPresetVoice(modelId, {
          voice_id: option.kind === "default" ? "__default__" : option.rawId,
          language: option.language ? option.language.toLowerCase() : null,
        });
        audioPath = res.audio_url;
        set((state) => ({
          loadingKey: state.loadingKey === key ? null : state.loadingKey,
          cachedUrls: { ...state.cachedUrls, [key]: audioPath! },
        }));
        onCached?.();
      } else {
        set({ loadingKey: null });
      }

      if (seq !== activePlaySeq) return;
      if (!audio) return;

      const resolvedUrl = audioPath.startsWith("http") ? audioPath : `${baseUrl}${audioPath}`;
      audio.src = resolvedUrl;
      set({ playingKey: key, loadingKey: null });
      await audio.play();
    } catch (err) {
      if (seq === activePlaySeq) {
        set((state) => {
          const next = { ...state.cachedUrls };
          delete next[key];
          return { playingKey: null, loadingKey: null, cachedUrls: next };
        });
      }
      toast.danger(translate("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  },
}));
