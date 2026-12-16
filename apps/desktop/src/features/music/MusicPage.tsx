import { useEffect, useState } from "react";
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

export function MusicPage() {
  const [composerTab, setComposerTab] = useState<ComposerTab>("create");
  const [selectedMusicModelId, setSelectedMusicModelId] = useState("");
  const [coverSourceTrackId, setCoverSourceTrackId] = useState("");
  const [swapSourceTrackId, setSwapSourceTrackId] = useState("");
  const [bundleModal, setBundleModal] = useState<{ featureId: string; title?: string } | null>(null);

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
    queryKey: ["voices"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices"),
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
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden lg:flex-row">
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
  );
}
