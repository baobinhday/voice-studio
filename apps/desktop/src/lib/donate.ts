import { create } from "zustand";

interface DonateModalState {
  isOpen: boolean;
  open: () => void;
  close: () => void;
}

export const useDonateModalStore = create<DonateModalState>((set) => ({
  isOpen: false,
  open: () => set({ isOpen: true }),
  close: () => set({ isOpen: false }),
}));

export function openDonateModal(): void {
  useDonateModalStore.getState().open();
}
