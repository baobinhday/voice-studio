// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { create } from "zustand";

export type NavTab =
  | "studio"
  | "stt"
  | "dubbing"
  | "dialogue"
  | "audiobook"
  | "music"
  | "voices"
  | "timeline"
  | "models"
  | "integrations"
  | "settings";
export type IntegrationsSubTab = "api" | "mcp";

export interface PendingTimelineAsset {
  label: string;
  audio_path: string;
  audio_url: string;
  duration_sec: number;
}

interface NavState {
  activeTab: NavTab;
  integrationsTab: IntegrationsSubTab;
  selectedTtsModelId: string;
  pendingStudioVoiceId: string | null;
  pendingOpenCloneCreator: boolean;
  pendingOpenVoiceDesign: boolean;
  pendingSrtText: string | null;
  pendingTimelineAsset: PendingTimelineAsset | null;
  setActiveTab: (tab: NavTab) => void;
  openIntegrationsTab: (sub: IntegrationsSubTab) => void;
  setSelectedTtsModelId: (modelId: string) => void;
  useVoiceInStudio: (voiceId: string, modelId?: string | null) => void;
  consumeStudioVoiceId: () => string | null;
  openVoiceCloneCreator: () => void;
  consumeOpenCloneCreator: () => boolean;
  openVoiceDesign: () => void;
  consumeOpenVoiceDesign: () => boolean;
  sendSrtToDubbing: (srt: string) => void;
  consumePendingSrt: () => string | null;
  sendAudioToTimeline: (asset: PendingTimelineAsset) => void;
  consumePendingTimelineAsset: () => PendingTimelineAsset | null;
}

export const useNavStore = create<NavState>((set, get) => ({
  activeTab: "studio",
  integrationsTab: "api",
  selectedTtsModelId: "",
  pendingStudioVoiceId: null,
  pendingOpenCloneCreator: false,
  pendingOpenVoiceDesign: false,
  pendingSrtText: null,
  pendingTimelineAsset: null,
  setActiveTab: (activeTab) => set({ activeTab }),
  openIntegrationsTab: (integrationsTab) =>
    set({ activeTab: "integrations", integrationsTab }),
  setSelectedTtsModelId: (selectedTtsModelId) => set({ selectedTtsModelId }),
  useVoiceInStudio: (voiceId, modelId) =>
    set((state) => ({
      activeTab: "studio",
      pendingStudioVoiceId: voiceId,
      selectedTtsModelId: modelId ? modelId : state.selectedTtsModelId,
    })),
  consumeStudioVoiceId: () => {
    const id = get().pendingStudioVoiceId;
    if (id !== null) set({ pendingStudioVoiceId: null });
    return id;
  },
  openVoiceCloneCreator: () =>
    set({ activeTab: "voices", pendingOpenCloneCreator: true }),
  consumeOpenCloneCreator: () => {
    const open = get().pendingOpenCloneCreator;
    if (open) set({ pendingOpenCloneCreator: false });
    return open;
  },
  openVoiceDesign: () => set({ activeTab: "voices", pendingOpenVoiceDesign: true }),
  consumeOpenVoiceDesign: () => {
    const open = get().pendingOpenVoiceDesign;
    if (open) set({ pendingOpenVoiceDesign: false });
    return open;
  },
  sendSrtToDubbing: (srt) =>
    set({ activeTab: "dubbing", pendingSrtText: srt }),
  consumePendingSrt: () => {
    const srt = get().pendingSrtText;
    if (srt !== null) set({ pendingSrtText: null });
    return srt;
  },
  sendAudioToTimeline: (asset) =>
    set({ activeTab: "timeline", pendingTimelineAsset: asset }),
  consumePendingTimelineAsset: () => {
    const asset = get().pendingTimelineAsset;
    if (asset !== null) set({ pendingTimelineAsset: null });
    return asset;
  },
}));
