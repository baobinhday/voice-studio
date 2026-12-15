import { useEffect } from "react";
import { create } from "zustand";

export type ThemeMode = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

const STORAGE_KEY = "voice-studio-theme";

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined") return "light";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function resolveTheme(mode: ThemeMode): ResolvedTheme {
  return mode === "system" ? getSystemTheme() : mode;
}

function readStoredMode(): ThemeMode {
  if (typeof window === "undefined") return "system";
  const raw = localStorage.getItem(STORAGE_KEY);
  return raw === "light" || raw === "dark" || raw === "system" ? raw : "system";
}

function applyThemeToDom(resolved: ResolvedTheme): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.classList.remove("light", "dark");
  root.classList.add(resolved);
  root.setAttribute("data-theme", resolved);
}

interface ThemeState {
  mode: ThemeMode;
  resolved: ResolvedTheme;
  setMode: (mode: ThemeMode) => void;
  syncFromSystem: () => void;
}

const initialMode = readStoredMode();

export const useThemeStore = create<ThemeState>((set, get) => ({
  mode: initialMode,
  resolved: resolveTheme(initialMode),
  setMode: (mode) => {
    try {
      localStorage.setItem(STORAGE_KEY, mode);
    } catch {
      // ignore storage failure
    }
    const resolved = resolveTheme(mode);
    applyThemeToDom(resolved);
    set({ mode, resolved });
  },
  syncFromSystem: () => {
    const { mode } = get();
    if (mode !== "system") return;
    const resolved = getSystemTheme();
    applyThemeToDom(resolved);
    set({ resolved });
  },
}));

/** Keep the document theme class synchronized with OS color-scheme changes. */
export function useThemeSync(): void {
  const mode = useThemeStore((s) => s.mode);
  const syncFromSystem = useThemeStore((s) => s.syncFromSystem);

  useEffect(() => {
    applyThemeToDom(resolveTheme(mode));
    if (typeof window === "undefined") return;
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = () => syncFromSystem();
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, [mode, syncFromSystem]);
}
