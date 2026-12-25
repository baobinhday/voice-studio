import { create } from "zustand";

import type { DubQueueItem } from "./DubQueuePanel";

type Updater<T> = T | ((prev: T) => T);

interface DubbingStoreState {
  queueItems: DubQueueItem[];
  activeItemId: string;
  expandedItemId: string | null;
  isQueueRunning: boolean;
  activeRunningItemId: string | null;
  queueCancelRequested: boolean;
  dismissedRecentJobIds: string[];
  setQueueItems: (next: Updater<DubQueueItem[]>) => void;
  updateQueueItem: (itemId: string, updater: (prev: DubQueueItem) => DubQueueItem) => void;
  setActiveItemId: (id: string) => void;
  setExpandedItemId: (next: Updater<string | null>) => void;
  setIsQueueRunning: (running: boolean) => void;
  setActiveRunningItemId: (id: string | null) => void;
  setQueueCancelRequested: (cancelled: boolean) => void;
  dismissRecentJob: (jobId: string) => void;
}

export const useDubbingStore = create<DubbingStoreState>((set) => ({
  queueItems: [],
  activeItemId: "",
  expandedItemId: null,
  isQueueRunning: false,
  activeRunningItemId: null,
  queueCancelRequested: false,
  dismissedRecentJobIds: [],
  setQueueItems: (next) =>
    set((s) => ({
      queueItems: typeof next === "function" ? next(s.queueItems) : next,
    })),
  updateQueueItem: (itemId, updater) =>
    set((s) => ({
      queueItems: s.queueItems.map((item) => (item.id === itemId ? updater(item) : item)),
    })),
  setActiveItemId: (activeItemId) => set({ activeItemId }),
  setExpandedItemId: (next) =>
    set((s) => ({
      expandedItemId: typeof next === "function" ? next(s.expandedItemId) : next,
    })),
  setIsQueueRunning: (isQueueRunning) => set({ isQueueRunning }),
  setActiveRunningItemId: (activeRunningItemId) => set({ activeRunningItemId }),
  setQueueCancelRequested: (queueCancelRequested) => set({ queueCancelRequested }),
  dismissRecentJob: (jobId) =>
    set((s) =>
      s.dismissedRecentJobIds.includes(jobId)
        ? s
        : { dismissedRecentJobIds: [...s.dismissedRecentJobIds, jobId] },
    ),
}));

export function getDubbingQueueItems(): DubQueueItem[] {
  return useDubbingStore.getState().queueItems;
}
