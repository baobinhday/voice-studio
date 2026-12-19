import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Chip,
  Dropdown,
  Input,
  Label,
  ListBox,
  Select,
  Separator,
  Spinner,
  TextArea,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  Archive,
  Check,
  Copy,
  Disc3,
  Download,
  FileAudio,
  FileText,
  MoreVertical,
  Music2,
  Package,
  Paintbrush,
  Repeat,
  Scissors,
  Search,
  Sliders,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { AudioWaveformTrimmer } from "../../components/AudioWaveformTrimmer";
import {
  MemoryGuardBanner,
  MemoryGuardConfirmModal,
} from "../../components/MemoryGuardAlert";
import {
  type FeatureBundleReadiness,
  type InstalledModel,
  MissingModelsError,
  type MusicTrackItem,
  type SystemStatus,
  apiFetch,
  deleteMusicTrack,
  downloadEngineFile,
  exportMusicTrack,
  packMusicStemsZip,
  repaintMusicTrack,
  separateMusicStems,
  useEngineUrlStore,
} from "../../lib/api";
import { type MemoryRiskAssessment, assessMemoryRisk } from "../../lib/memoryGuard";

interface MusicLibraryPanelProps {
  tracks: MusicTrackItem[];
  isLoading: boolean;
  musicModels: InstalledModel[];
  stemModels: InstalledModel[];
  bundles: Record<string, FeatureBundleReadiness>;
  onSelectForCover: (trackId: string) => void;
  onSelectForVoiceSwap: (trackId: string) => void;
  onRequestBundleInstall: (featureId: string, title?: string) => void;
}

const COVER_PALETTES = [
  ["#4f46e5", "#0ea5e9"],
  ["#7c3aed", "#ec4899"],
  ["#059669", "#14b8a6"],
  ["#ea580c", "#f59e0b"],
  ["#2563eb", "#9333ea"],
] as const;

function hashPalette(seedText: string) {
  let hash = 0;
  for (let i = 0; i < seedText.length; i++) {
    hash = (hash * 31 + seedText.charCodeAt(i)) >>> 0;
  }
  return COVER_PALETTES[hash % COVER_PALETTES.length];
}

function formatDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function MusicLibraryPanel({
  tracks,
  isLoading,
  musicModels,
  stemModels,
  bundles,
  onSelectForCover,
  onSelectForVoiceSwap,
  onRequestBundleInstall,
}: MusicLibraryPanelProps) {
  const { t } = useT();
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const queryClient = useQueryClient();
  const sendAudioToTimeline = useNavStore((s) => s.sendAudioToTimeline);
  const standaloneStemInputRef = useRef<HTMLInputElement | null>(null);

  const [search, setSearch] = useState("");
  const [modeFilter, setModeFilter] = useState<"all" | MusicTrackItem["mode"]>("all");
  const [openLyricsIds, setOpenLyricsIds] = useState<Record<string, boolean>>({});
  const [openStemsIds, setOpenStemsIds] = useState<Record<string, boolean>>({});
  const [repaintTrackId, setRepaintTrackId] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const copyResetTimerRef = useRef<number | null>(null);
  const [pendingAction, setPendingAction] = useState<{
    assessment: MemoryRiskAssessment;
    actionLabel: string;
    run: () => void;
  } | null>(null);

  useEffect(() => {
    return () => {
      if (copyResetTimerRef.current !== null) {
        window.clearTimeout(copyResetTimerRef.current);
      }
    };
  }, []);

  const handleCopyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      if (copyResetTimerRef.current !== null) {
        window.clearTimeout(copyResetTimerRef.current);
      }
      copyResetTimerRef.current = window.setTimeout(() => {
        setCopiedKey(null);
        copyResetTimerRef.current = null;
      }, 1500);
      toast.success(t("toastCopied"));
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 5000,
  });

  const stemAssessment = useMemo(
    () =>
      assessMemoryRisk({
        systemStatus: statusQuery.data,
        model: stemModels[0] ?? null,
        taskType: "stem",
        isMusicPipeline: true,
      }),
    [statusQuery.data, stemModels],
  );

  const runWithMemoryGuard = (
    assessment: MemoryRiskAssessment,
    actionLabel: string,
    run: () => void,
  ) => {
    if (assessment.level === "critical") {
      setPendingAction({ assessment, actionLabel, run });
      return;
    }
    run();
  };

  const filteredTracks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return tracks.filter((tr) => {
      if (modeFilter !== "all" && tr.mode !== modeFilter) return false;
      if (!q) return true;
      return (
        tr.title.toLowerCase().includes(q) ||
        tr.style_tags.toLowerCase().includes(q) ||
        tr.lyrics.toLowerCase().includes(q)
      );
    });
  }, [modeFilter, search, tracks]);

  const anyMusicReady = musicModels.length > 0 || Boolean(bundles.music_core?.ready);
  const stemsReady = stemModels.length > 0 || Boolean(bundles.music_stems?.ready);

  const handleMusicError = (err: unknown) => {
    if (err instanceof MissingModelsError) {
      onRequestBundleInstall(err.featureId);
      return;
    }
    toast.danger(t("toastErrorTitle"), {
      description: err instanceof Error ? err.message : String(err),
      timeout: 6000,
    });
  };

  const deleteMut = useMutation({
    mutationFn: (id: string) => deleteMusicTrack(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      toast.success(t("musicTrackDeletedToast"));
    },
    onError: handleMusicError,
  });

  const exportMut = useMutation({
    mutationFn: async ({
      track,
      format,
    }: {
      track: MusicTrackItem;
      format: "wav" | "mp3" | "flac";
    }) => {
      const res = await exportMusicTrack(track.id, format);
      await downloadEngineFile(`${baseUrl}${res.audio_url}`, `${track.title}.${format}`);
    },
    onError: handleMusicError,
  });

  const stemsMut = useMutation({
    mutationFn: (vars: { trackId?: string; file?: File; stems: 2 | 4 }) =>
      separateMusicStems({
        track_id: vars.trackId ?? null,
        file: vars.file ?? null,
        stems: vars.stems,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      setOpenStemsIds((prev) => ({ ...prev, [res.track.id]: true }));
      toast.success(t("musicStemsDoneToast"), { description: res.track.title });
    },
    onError: handleMusicError,
  });

  const zipStemsMut = useMutation({
    mutationFn: async (track: MusicTrackItem) => {
      const res = await packMusicStemsZip(track.id);
      await downloadEngineFile(`${baseUrl}${res.zip_url}`, res.filename);
    },
    onError: handleMusicError,
  });

  const handleTrackAction = (track: MusicTrackItem, actionKey: string) => {
    const isRepaintOpen = repaintTrackId === track.id;
    const stemsOpen = Boolean(openStemsIds[track.id]);
    switch (actionKey) {
      case "repaint":
        if (!anyMusicReady && !bundles.music_repaint?.ready) {
          onRequestBundleInstall("music_repaint", t("musicRepaintBtn"));
          return;
        }
        setRepaintTrackId(isRepaintOpen ? null : track.id);
        break;
      case "cover":
        onSelectForCover(track.id);
        break;
      case "voice_swap":
        onSelectForVoiceSwap(track.id);
        break;
      case "stems":
        setOpenStemsIds((prev) => ({ ...prev, [track.id]: !stemsOpen }));
        break;
      case "export_mp3":
        exportMut.mutate({ track, format: "mp3" });
        break;
      case "send_timeline":
        sendAudioToTimeline({
          label: track.title,
          audio_path: track.audio_path,
          audio_url: track.audio_url,
          duration_sec: track.duration_sec,
        });
        break;
      case "delete":
        deleteMut.mutate(track.id);
        break;
      default:
        break;
    }
  };

  return (
    <section className="min-w-0 flex-1 p-6">
      <div className="mx-auto max-w-4xl space-y-5">
        {/* Top Onboarding / Music Pro Readiness Banner when incomplete */}
        {!anyMusicReady && (
          <Card className="border border-accent/25 bg-accent-soft/25">
            <Card.Content className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-accent" />
                  <h2 className="text-sm font-semibold text-foreground">{t("musicWelcomeTitle")}</h2>
                </div>
                <p className="text-xs leading-relaxed text-muted">{t("musicWelcomeBody")}</p>
              </div>
              <div className="flex flex-wrap shrink-0 items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  onPress={() => onRequestBundleInstall("music_core", t("musicInstallCoreBtn"))}
                >
                  <Download className="h-3.5 w-3.5" />
                  {t("musicInstallCoreBtn")}
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  onPress={() => onRequestBundleInstall("music_pro_all", t("musicInstallProBtn"))}
                >
                  <Package className="h-3.5 w-3.5" />
                  {t("musicInstallProBtn")}
                </Button>
              </div>
            </Card.Content>
          </Card>
        )}

        {/* Unified Card Surface: Filter Bar + Track Library */}
        <Card>
          <Card.Header className="flex flex-row flex-wrap items-center justify-between gap-2.5 border-b border-separator pb-4">
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <div className="relative min-w-[180px] max-w-xs flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                <Input
                  fullWidth
                  aria-label={t("musicSearchPlaceholder")}
                  variant="secondary"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder={t("musicSearchPlaceholder")}
                  className="pl-8"
                />
              </div>

              <Select
                variant="secondary"
                aria-label={t("allTasks")}
                value={modeFilter}
                onChange={(val) =>
                  setModeFilter((val ? String(val) : "all") as "all" | MusicTrackItem["mode"])
                }
                className="w-40 shrink-0"
              >
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    {[
                      { id: "all", label: t("allTasks") },
                      { id: "create", label: t("musicTabCreate") },
                      { id: "cover", label: t("musicTabCover") },
                      { id: "repaint", label: t("musicRepaintBtn") },
                      { id: "voice_swap", label: t("musicTabVoiceSwap") },
                      { id: "stems", label: t("musicStemsBtn") },
                    ].map((opt) => (
                      <ListBox.Item key={opt.id} id={opt.id} textValue={opt.label}>
                        {opt.label}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    ))}
                  </ListBox>
                </Select.Popover>
              </Select>
            </div>

            <div className="shrink-0">
              <input
                ref={standaloneStemInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  if (!stemsReady) {
                    onRequestBundleInstall("music_stems", t("musicStemsMissingTitle"));
                    return;
                  }
                  runWithMemoryGuard(stemAssessment, t("musicSeparateUploadBtn"), () =>
                    stemsMut.mutate({ file, stems: 2 }),
                  );
                }}
              />
              <Button
                variant="secondary"
                isPending={stemsMut.isPending}
                onPress={() => {
                  if (!stemsReady) {
                    onRequestBundleInstall("music_stems", t("musicStemsMissingTitle"));
                    return;
                  }
                  standaloneStemInputRef.current?.click();
                }}
                className="shrink-0"
              >
                <Scissors className="h-3.5 w-3.5" />
                {t("musicSeparateUploadBtn")}
              </Button>
            </div>
          </Card.Header>

          <Card.Content className="pt-4">
            {isLoading ? (
              <div className="flex items-center justify-center py-12">
                <Spinner />
              </div>
            ) : filteredTracks.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-2.5 py-12 text-center">
                <Music2 className="h-8 w-8 text-muted" />
                <p className="text-sm font-medium text-foreground">{t("musicLibraryEmptyTitle")}</p>
                <p className="max-w-md text-xs text-muted">{t("musicLibraryEmptyBody")}</p>
              </div>
            ) : (
              <div className="space-y-3">
                {filteredTracks.map((track) => {
                  const [c1, c2] = hashPalette(String(track.seed ?? track.id));
                  const stemEntries = Object.values(track.stems ?? {}).filter(
                    (s) => s.available && s.audio_url,
                  );
                  const lyricsOpen = Boolean(openLyricsIds[track.id]);
                  const stemsOpen = Boolean(openStemsIds[track.id]);
                  const isRepaintOpen = repaintTrackId === track.id;
                  const hasDetails = Boolean(track.lyrics || track.style_tags);

                  return (
                    <div
                      key={track.id}
                      className="space-y-3 rounded-xl border border-separator bg-surface-secondary/20 p-4 transition-[border-color,background-color] hover:border-accent/55 hover:bg-surface-secondary/45 focus-within:border-accent/65"
                    >
                      {/* Header: Cover Art + Title + Clean Meta + Lyrics Icon + Actions Dropdown */}
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex min-w-0 flex-1 items-start gap-3">
                          <div
                            className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl text-white shadow-xs"
                            style={{ background: `linear-gradient(135deg, ${c1}, ${c2})` }}
                            aria-hidden="true"
                          >
                            <Music2 className="h-5 w-5" />
                          </div>

                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <h3 className="truncate text-sm font-semibold text-foreground">
                                {track.title}
                              </h3>
                              <Chip size="sm" variant="soft" color="accent">
                                {track.mode === "voice_swap"
                                  ? t("musicTabVoiceSwap")
                                  : track.mode === "cover"
                                    ? t("musicTabCover")
                                    : track.mode === "repaint"
                                      ? t("musicRepaintBtn")
                                      : track.mode === "stems"
                                        ? t("musicStemsBtn")
                                        : t("musicTabCreate")}
                              </Chip>
                              {track.instrumental && (
                                <Chip size="sm" variant="soft" color="default">
                                  {t("musicInstrumentalToggle")}
                                </Chip>
                              )}
                            </div>

                            <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
                              <span className="font-mono tabular-nums">
                                {formatDuration(track.duration_sec)}
                              </span>
                              {track.bpm && (
                                <>
                                  <span>·</span>
                                  <span>{track.bpm} BPM</span>
                                </>
                              )}
                              {track.musical_key && (
                                <>
                                  <span>·</span>
                                  <span>{track.musical_key}</span>
                                </>
                              )}
                            </div>
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          {hasDetails && (
                            <Tooltip delay={150}>
                              <Button
                                isIconOnly
                                size="sm"
                                variant={lyricsOpen ? "tertiary" : "ghost"}
                                aria-label={t("musicLyricsAndStyleBtn")}
                                onPress={() =>
                                  setOpenLyricsIds((prev) => ({
                                    ...prev,
                                    [track.id]: !lyricsOpen,
                                  }))
                                }
                                className={
                                  lyricsOpen ? "text-accent" : "text-muted hover:text-foreground"
                                }
                              >
                                <FileText className="h-4 w-4" />
                              </Button>
                              <Tooltip.Content>{t("musicLyricsAndStyleBtn")}</Tooltip.Content>
                            </Tooltip>
                          )}

                          <Dropdown>
                            <Button
                              isIconOnly
                              size="sm"
                              variant="ghost"
                              aria-label={t("musicTrackActionsMenu")}
                              className="text-muted hover:text-foreground"
                            >
                              <MoreVertical className="h-4 w-4" />
                            </Button>
                            <Dropdown.Popover placement="bottom end" className="min-w-[208px]">
                              <Dropdown.Menu
                                aria-label={t("musicTrackActionsMenu")}
                                onAction={(key) => handleTrackAction(track, String(key))}
                              >
                                <Dropdown.Item id="repaint" textValue={t("musicRepaintBtn")}>
                                  <Paintbrush className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("musicRepaintBtn")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item id="cover" textValue={t("musicTabCover")}>
                                  <Repeat className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("musicTabCover")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item id="voice_swap" textValue={t("musicTabVoiceSwap")}>
                                  <Disc3 className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("musicTabVoiceSwap")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item
                                  id="stems"
                                  textValue={`${t("musicStemsBtn")}${stemEntries.length > 0 ? ` (${stemEntries.length})` : ""}`}
                                >
                                  <Scissors className="h-3.5 w-3.5 shrink-0" />
                                  <Label>
                                    {t("musicStemsBtn")}
                                    {stemEntries.length > 0 ? ` (${stemEntries.length})` : ""}
                                  </Label>
                                </Dropdown.Item>
                                <Dropdown.Item id="export_mp3" textValue={t("musicExportMp3Btn")}>
                                  <FileAudio className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("musicExportMp3Btn")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item
                                  id="send_timeline"
                                  textValue={t("musicSendToTimelineBtn")}
                                >
                                  <Sliders className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("musicSendToTimelineBtn")}</Label>
                                </Dropdown.Item>
                                <Separator />
                                <Dropdown.Item
                                  id="delete"
                                  variant="danger"
                                  textValue={t("deleteBtn")}
                                >
                                  <Trash2 className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("deleteBtn")}</Label>
                                </Dropdown.Item>
                              </Dropdown.Menu>
                            </Dropdown.Popover>
                          </Dropdown>
                        </div>
                      </div>

                      {/* Built-in Player */}
                      <AudioPlayerBar
                        src={`${baseUrl}${track.audio_url}`}
                        downloadName={`${track.title}.wav`}
                      />

                      {/* Collapsible Separated Style & Lyrics Boxes */}
                      {lyricsOpen && hasDetails && (
                        <div className="space-y-2.5">
                          {track.style_tags && (
                            <div className="space-y-2 rounded-xl border border-separator bg-surface p-3">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">
                                  {t("musicStyleTagsLabel")}
                                </span>
                                <Button
                                  size="sm"
                                  variant="ghost"
                                  onPress={() =>
                                    void handleCopyText(`${track.id}:style`, track.style_tags)
                                  }
                                  className="h-7 gap-1 px-2 text-xs text-muted hover:text-foreground"
                                >
                                  {copiedKey === `${track.id}:style` ? (
                                    <>
                                      <Check className="h-3.5 w-3.5 text-success" />
                                      <span>{t("copiedBtn")}</span>
                                    </>
                                  ) : (
                                    <>
                                      <Copy className="h-3.5 w-3.5" />
                                      <span>{t("copyBtn")}</span>
                                    </>
                                  )}
                                </Button>
                              </div>
                              <p className="text-xs leading-relaxed text-foreground">
                                {track.style_tags}
                              </p>
                            </div>
                          )}
                          {track.lyrics && (
                            <div className="space-y-2 rounded-xl border border-separator bg-surface p-3">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">
                                  {t("musicLyricsLabel")}
                                </span>
                                <Button
                                  size="sm"
                                  variant="ghost"
                                  onPress={() =>
                                    void handleCopyText(`${track.id}:lyrics`, track.lyrics)
                                  }
                                  className="h-7 gap-1 px-2 text-xs text-muted hover:text-foreground"
                                >
                                  {copiedKey === `${track.id}:lyrics` ? (
                                    <>
                                      <Check className="h-3.5 w-3.5 text-success" />
                                      <span>{t("copiedBtn")}</span>
                                    </>
                                  ) : (
                                    <>
                                      <Copy className="h-3.5 w-3.5" />
                                      <span>{t("copyBtn")}</span>
                                    </>
                                  )}
                                </Button>
                              </div>
                              <pre className="max-h-56 overflow-y-auto font-sans text-xs leading-relaxed whitespace-pre-wrap text-foreground">
                                {track.lyrics}
                              </pre>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Inline Section Repaint Waveform Editor */}
                      {isRepaintOpen && (
                        <InlineRepaintPanel
                          track={track}
                          baseUrl={baseUrl}
                          musicModels={musicModels}
                          bundles={bundles}
                          systemStatus={statusQuery.data}
                          onClose={() => setRepaintTrackId(null)}
                          onRequestBundleInstall={onRequestBundleInstall}
                          onRequestConfirm={(assessment, actionLabel, run) =>
                            setPendingAction({ assessment, actionLabel, run })
                          }
                        />
                      )}

                      {/* Inline Stems Extractor & Players */}
                      {stemsOpen && (
                        <div className="space-y-3 rounded-xl border border-separator bg-surface-secondary/50 p-3.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-foreground">
                              {t("musicStemsSectionTitle")}
                            </span>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <Button
                                size="sm"
                                variant="secondary"
                                isPending={stemsMut.isPending}
                                onPress={() => {
                                  if (!stemsReady) {
                                    onRequestBundleInstall(
                                      "music_stems",
                                      t("musicStemsMissingTitle"),
                                    );
                                    return;
                                  }
                                  runWithMemoryGuard(
                                    stemAssessment,
                                    t("musicSplit2StemsBtn"),
                                    () => stemsMut.mutate({ trackId: track.id, stems: 2 }),
                                  );
                                }}
                              >
                                {t("musicSplit2StemsBtn")}
                              </Button>
                              <Button
                                size="sm"
                                variant="secondary"
                                isPending={stemsMut.isPending}
                                onPress={() => {
                                  if (!stemsReady) {
                                    onRequestBundleInstall(
                                      "music_stems",
                                      t("musicStemsMissingTitle"),
                                    );
                                    return;
                                  }
                                  runWithMemoryGuard(
                                    stemAssessment,
                                    t("musicSplit4StemsBtn"),
                                    () => stemsMut.mutate({ trackId: track.id, stems: 4 }),
                                  );
                                }}
                              >
                                {t("musicSplit4StemsBtn")}
                              </Button>
                              {stemEntries.length > 0 && (
                                <Button
                                  size="sm"
                                  variant="primary"
                                  isPending={zipStemsMut.isPending}
                                  onPress={() => zipStemsMut.mutate(track)}
                                >
                                  <Archive className="h-3.5 w-3.5" />
                                  {t("musicDownloadStemsZipBtn")}
                                </Button>
                              )}
                              <Button
                                isIconOnly
                                size="sm"
                                variant="ghost"
                                aria-label={t("close")}
                                onPress={() =>
                                  setOpenStemsIds((prev) => ({ ...prev, [track.id]: false }))
                                }
                              >
                                <X className="h-3.5 w-3.5" />
                              </Button>
                            </div>
                          </div>

                          {stemEntries.length === 0 ? (
                            <p className="text-xs text-muted">{t("musicStemsEmptyHint")}</p>
                          ) : (
                            <div className="grid gap-2.5 sm:grid-cols-2">
                              {stemEntries.map((stem) => (
                                <div
                                  key={stem.name}
                                  className="space-y-1.5 rounded-xl border border-separator bg-surface p-2.5"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="text-xs font-medium capitalize text-foreground">
                                      {stem.name}
                                    </span>
                                    <Button
                                      size="sm"
                                      variant="ghost"
                                      aria-label={t("downloadAudio")}
                                      onPress={() =>
                                        downloadEngineFile(
                                          `${baseUrl}${stem.audio_url}`,
                                          `${track.title}-${stem.name}.wav`,
                                        )
                                      }
                                    >
                                      <Download className="h-3.5 w-3.5" />
                                    </Button>
                                  </div>
                                  <AudioPlayerBar
                                    src={`${baseUrl}${stem.audio_url}`}
                                    downloadName={`${track.title}-${stem.name}.wav`}
                                  />
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </Card.Content>
        </Card>
      </div>

      <MemoryGuardConfirmModal
        isOpen={pendingAction !== null}
        assessment={pendingAction?.assessment ?? null}
        actionLabel={pendingAction?.actionLabel ?? t("memGuardContinueBtn")}
        onCancel={() => setPendingAction(null)}
        onConfirm={() => {
          const run = pendingAction?.run;
          setPendingAction(null);
          run?.();
        }}
      />
    </section>
  );
}

function InlineRepaintPanel({
  track,
  baseUrl,
  musicModels,
  bundles,
  systemStatus,
  onClose,
  onRequestBundleInstall,
  onRequestConfirm,
}: {
  track: MusicTrackItem;
  baseUrl: string;
  musicModels: InstalledModel[];
  bundles: Record<string, FeatureBundleReadiness>;
  systemStatus: SystemStatus | undefined;
  onClose: () => void;
  onRequestBundleInstall: (featureId: string, title?: string) => void;
  onRequestConfirm: (assessment: MemoryRiskAssessment, actionLabel: string, run: () => void) => void;
}) {
  const { t } = useT();
  const queryClient = useQueryClient();
  const [blob, setBlob] = useState<Blob | null>(null);
  const [dur, setDur] = useState(Math.max(track.duration_sec || 30, 5));
  const [startSec, setStartSec] = useState(0);
  const [endSec, setEndSec] = useState(Math.min(15, Math.max(track.duration_sec || 30, 5)));
  const [lyrics, setLyrics] = useState(track.lyrics || "");
  const [styleTags, setStyleTags] = useState(track.style_tags || "");

  const audioSrc = `${baseUrl}${track.audio_url}`;

  useEffect(() => {
    let cancelled = false;
    fetch(audioSrc)
      .then((res) => (res.ok ? res.blob() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((b) => {
        if (!cancelled) setBlob(b);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [audioSrc]);

  const repaintReady =
    Boolean(bundles.music_repaint?.ready) ||
    musicModels.some((m) => (m.capabilities ?? []).includes("music_repaint"));

  const repaintModel =
    musicModels.find((m) => (m.capabilities ?? []).includes("music_repaint")) ?? musicModels[0] ?? null;
  const repaintAssessment = useMemo(
    () =>
      assessMemoryRisk({
        systemStatus,
        model: repaintModel,
        taskType: "music",
        isMusicPipeline: true,
      }),
    [repaintModel, systemStatus],
  );

  const repaintMut = useMutation({
    mutationFn: () =>
      repaintMusicTrack({
        track_id: track.id,
        repaint_start_sec: startSec,
        repaint_end_sec: endSec,
        style_tags: styleTags,
        lyrics,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      toast.success(t("musicRepaintDoneToast"), { description: res.track.title });
      onClose();
    },
    onError: (err: unknown) => {
      if (err instanceof MissingModelsError) {
        onRequestBundleInstall(err.featureId);
        return;
      }
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    },
  });

  if (!repaintReady) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-warning/40 bg-warning-soft/30 p-3.5 text-xs">
        <span>{t("musicRepaintMissingBody")}</span>
        <Button
          size="sm"
          variant="primary"
          onPress={() => onRequestBundleInstall("music_repaint", t("musicRepaintBtn"))}
        >
          <Download className="h-3.5 w-3.5" />
          {t("musicInstallRequiredBtn")}
        </Button>
      </div>
    );
  }

  return (
    <div className="space-y-3 rounded-xl border border-accent/35 bg-surface-secondary/50 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-foreground">{t("musicRepaintSectionTitle")}</span>
        <Button size="sm" variant="ghost" onPress={onClose}>
          {t("close")}
        </Button>
      </div>

      {blob ? (
        <AudioWaveformTrimmer
          blob={blob}
          src={audioSrc}
          durationSec={dur}
          startSec={startSec}
          endSec={endSec}
          maxSpanSec={Math.max(dur, 1)}
          onChange={(s, e) => {
            setStartSec(s);
            setEndSec(e);
          }}
          onDurationResolved={(resolved) => {
            setDur(resolved);
            setEndSec((prev) => Math.min(resolved, Math.max(prev, 2)));
          }}
        />
      ) : (
        <div className="flex items-center gap-2 py-4 text-xs text-muted">
          <Spinner size="sm" />
          <span>{t("cloneWaveformDecoding")}</span>
        </div>
      )}

      <div className="space-y-4">
        <div className="flex flex-col gap-2">
          <Label htmlFor={`repaint-style-${track.id}`}>{t("musicStyleTagsLabel")}</Label>
          <Input
            id={`repaint-style-${track.id}`}
            fullWidth
            variant="secondary"
            aria-label={t("musicStyleTagsLabel")}
            value={styleTags}
            onChange={(e) => setStyleTags(e.target.value)}
          />
        </div>
        {!track.instrumental && (
          <div className="flex flex-col gap-2">
            <Label htmlFor={`repaint-lyrics-${track.id}`}>{t("musicLyricsLabel")}</Label>
            <TextArea
              id={`repaint-lyrics-${track.id}`}
              fullWidth
              variant="secondary"
              rows={3}
              aria-label={t("musicLyricsLabel")}
              value={lyrics}
              onChange={(e) => setLyrics(e.target.value)}
            />
          </div>
        )}
      </div>

      <MemoryGuardBanner assessment={repaintAssessment} compact />

      <div className="flex justify-end gap-2">
        <Button size="sm" variant="secondary" onPress={onClose}>
          {t("installModalCancelBtn")}
        </Button>
        <Button
          size="sm"
          variant="primary"
          isDisabled={repaintMut.isPending || endSec <= startSec}
          isPending={repaintMut.isPending}
          onPress={() => {
            if (repaintAssessment.level === "critical") {
              onRequestConfirm(repaintAssessment, t("musicRepaintApplyBtn"), () =>
                repaintMut.mutate(),
              );
              return;
            }
            repaintMut.mutate();
          }}
        >
          <Paintbrush className="h-3.5 w-3.5" />
          {t("musicRepaintApplyBtn")}
        </Button>
      </div>
    </div>
  );
}
