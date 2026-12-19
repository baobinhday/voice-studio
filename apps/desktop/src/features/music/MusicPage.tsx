import { type CSSProperties, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";

import { BundleInstallModal } from "../../components/BundleInstallModal";
import {
  type InstalledModel,
  type VoiceProfile,
  apiFetch,
  fetchHfBundles,
  fetchMusicTracks,
} from "../../lib/api";
import { type ComposerTab, MusicComposerPanel } from "./MusicComposerPanel";
import { MusicLibraryPanel } from "./MusicLibraryPanel";

const COMPOSER_WIDTH_STORAGE_KEY = "vs_music_composer_width";
const DEFAULT_COMPOSER_WIDTH = 440;
const MIN_COMPOSER_WIDTH = 360;
const MAX_COMPOSER_WIDTH = 600;

function clampComposerWidth(width: number): number {
  return Math.min(MAX_COMPOSER_WIDTH, Math.max(MIN_COMPOSER_WIDTH, Math.round(width)));
}

function readSavedComposerWidth(): number {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      const raw = window.localStorage.getItem(COMPOSER_WIDTH_STORAGE_KEY);
      if (raw) {
        const parsed = Number.parseInt(raw, 10);
        if (Number.isFinite(parsed)) {
          return clampComposerWidth(parsed);
        }
      }
    }
  } catch {
    // Ignore storage access failures in restricted environments.
  }
  return DEFAULT_COMPOSER_WIDTH;
}

export function MusicPage() {
  const [composerTab, setComposerTab] = useState<ComposerTab>("create");
  const [composerWidth, setComposerWidth] = useState<number>(readSavedComposerWidth);
  const [isResizing, setIsResizing] = useState(false);
  const [selectedMusicModelId, setSelectedMusicModelId] = useState("");
  const [coverSourceTrackId, setCoverSourceTrackId] = useState("");
  const [swapSourceTrackId, setSwapSourceTrackId] = useState("");
  const [bundleModal, setBundleModal] = useState<{ featureId: string; title?: string } | null>(null);
  const resizeCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(COMPOSER_WIDTH_STORAGE_KEY, String(composerWidth));
      }
    } catch {
      // Ignore storage access failures in restricted environments.
    }
  }, [composerWidth]);

  useEffect(() => {
    return () => {
      resizeCleanupRef.current?.();
    };
  }, []);

  const handleResizePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    resizeCleanupRef.current?.();

    const startX = e.clientX;
    const startWidth = composerWidth;
    setIsResizing(true);
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const onMove = (ev: PointerEvent) => {
      setComposerWidth(clampComposerWidth(startWidth + (ev.clientX - startX)));
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onEnd);
      window.removeEventListener("pointercancel", onEnd);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      setIsResizing(false);
      resizeCleanupRef.current = null;
    };

    const onEnd = () => {
      cleanup();
    };

    resizeCleanupRef.current = cleanup;
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onEnd);
    window.addEventListener("pointercancel", onEnd);
  };

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  const bundlesQuery = useQuery({
    queryKey: ["hf-bundles"],
    queryFn: fetchHfBundles,
  });

  const tracksQuery = useQuery({
    queryKey: ["music-tracks"],
    queryFn: fetchMusicTracks,
  });

  const voicesQuery = useQuery({
    queryKey: ["voices", "cloned"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices?type=cloned"),
  });

  const models = modelsQuery.data?.models ?? [];
  const musicModels = models.filter((m) => m.task_type === "music");
  const stemModels = models.filter((m) => m.task_type === "stem");
  const svcModels = models.filter((m) => m.task_type === "svc");
  const tracks = tracksQuery.data?.tracks ?? [];
  const savedVoices = voicesQuery.data?.voices ?? [];
  const bundles = bundlesQuery.data?.bundles ?? {};

  useEffect(() => {
    if (!selectedMusicModelId && musicModels.length > 0) {
      const loaded = musicModels.find((m) => m.loaded);
      setSelectedMusicModelId(loaded?.id ?? musicModels[0].id);
    }
  }, [musicModels, selectedMusicModelId]);

  useEffect(() => {
    if (tracks.length > 0) {
      if (!coverSourceTrackId) setCoverSourceTrackId(tracks[0].id);
      if (!swapSourceTrackId) setSwapSourceTrackId(tracks[0].id);
    }
  }, [coverSourceTrackId, swapSourceTrackId, tracks]);

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div
        className="flex min-h-full flex-col lg:flex-row"
        style={{ "--music-composer-w": `${composerWidth}px` } as CSSProperties}
      >
        <MusicComposerPanel
          activeTab={composerTab}
          onTabChange={setComposerTab}
          musicModels={musicModels}
          stemModels={stemModels}
          svcModels={svcModels}
          selectedMusicModelId={selectedMusicModelId}
          onSelectMusicModelId={setSelectedMusicModelId}
          tracks={tracks}
          savedVoices={savedVoices}
          coverSourceTrackId={coverSourceTrackId}
          onChangeCoverSourceTrackId={setCoverSourceTrackId}
          swapSourceTrackId={swapSourceTrackId}
          onChangeSwapSourceTrackId={setSwapSourceTrackId}
          bundles={bundles}
          onRequestBundleInstall={(featureId, title) => setBundleModal({ featureId, title })}
        />

        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize composer panel"
          aria-valuenow={composerWidth}
          aria-valuemin={MIN_COMPOSER_WIDTH}
          aria-valuemax={MAX_COMPOSER_WIDTH}
          tabIndex={0}
          onPointerDown={handleResizePointerDown}
          onDoubleClick={() => setComposerWidth(DEFAULT_COMPOSER_WIDTH)}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") {
              e.preventDefault();
              setComposerWidth((w) => clampComposerWidth(w - 16));
            } else if (e.key === "ArrowRight") {
              e.preventDefault();
              setComposerWidth((w) => clampComposerWidth(w + 16));
            } else if (e.key === "Home") {
              e.preventDefault();
              setComposerWidth(MIN_COMPOSER_WIDTH);
            } else if (e.key === "End") {
              e.preventDefault();
              setComposerWidth(MAX_COMPOSER_WIDTH);
            }
          }}
          className="group z-10 -ml-[3px] hidden w-1.5 shrink-0 cursor-col-resize select-none items-center justify-center focus:outline-none lg:flex"
        >
          <span
            className={`h-full w-0.5 transition-colors ${
              isResizing
                ? "bg-accent"
                : "bg-transparent group-hover:bg-accent/60 group-focus-visible:bg-accent"
            }`}
          />
        </div>

        <MusicLibraryPanel
          tracks={tracks}
          isLoading={tracksQuery.isLoading}
          musicModels={musicModels}
          stemModels={stemModels}
          bundles={bundles}
          onSelectForCover={(trackId) => {
            setCoverSourceTrackId(trackId);
            setComposerTab("cover");
          }}
          onSelectForVoiceSwap={(trackId) => {
            setSwapSourceTrackId(trackId);
            setComposerTab("voice_swap");
          }}
          onRequestBundleInstall={(featureId, title) => setBundleModal({ featureId, title })}
        />

        <BundleInstallModal
          isOpen={bundleModal !== null}
          onClose={() => setBundleModal(null)}
          featureId={bundleModal?.featureId ?? null}
          title={bundleModal?.title}
          bundleReadiness={bundles}
        />
      </div>
    </div>
  );
}
