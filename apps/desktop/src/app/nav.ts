import { create } from "zustand";

export type NavTab =
  | "studio"
  | "stt"
  | "dubbing"
  | "dialogue"
  | "audiobook"
  | "voices"
  | "timeline"
  | "models"
  | "integrations"
  | "settings";
export type IntegrationsSubTab = "api" | "mcp";

interface NavState {
  activeTab: NavTab;
  integrationsTab: IntegrationsSubTab;
  selectedTtsModelId: string;
  pendingStudioVoiceId: string | null;
  pendingOpenCloneCreator: boolean;
  pendingSrtText: string | null;
  setActiveTab: (tab: NavTab) => void;
  openIntegrationsTab: (sub: IntegrationsSubTab) => void;
  setSelectedTtsModelId: (modelId: string) => void;
  useVoiceInStudio: (voiceId: string) => void;
  consumeStudioVoiceId: () => string | null;
  openVoiceCloneCreator: () => void;
  consumeOpenCloneCreator: () => boolean;
  sendSrtToDubbing: (srt: string) => void;
  consumePendingSrt: () => string | null;
}

export const useNavStore = create<NavState>((set, get) => ({
  activeTab: "studio",
  integrationsTab: "api",
  selectedTtsModelId: "",
  pendingStudioVoiceId: null,
  pendingOpenCloneCreator: false,
  pendingSrtText: null,
  setActiveTab: (activeTab) => set({ activeTab }),
  openIntegrationsTab: (integrationsTab) =>
    set({ activeTab: "integrations", integrationsTab }),
  setSelectedTtsModelId: (selectedTtsModelId) => set({ selectedTtsModelId }),
  useVoiceInStudio: (voiceId) =>
    set({ activeTab: "studio", pendingStudioVoiceId: voiceId }),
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
  sendSrtToDubbing: (srt) =>
    set({ activeTab: "dubbing", pendingSrtText: srt }),
  consumePendingSrt: () => {
    const srt = get().pendingSrtText;
    if (srt !== null) set({ pendingSrtText: null });
    return srt;
  },
}));
