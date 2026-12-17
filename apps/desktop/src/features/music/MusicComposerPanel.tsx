import { useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Chip,
  Input,
  Label,
  ListBox,
  Select,
  Slider,
  Switch,
  Tabs,
  TextArea,
  toast,
} from "@heroui/react";
import {
  Disc3,
  Download,
  FileAudio,
  Info,
  Music2,
  Repeat,
  Sparkles,
  Upload,
} from "lucide-react";

import { useT } from "../../app/i18n";
import {
  MemoryGuardBanner,
  MemoryGuardConfirmModal,
} from "../../components/MemoryGuardAlert";
import { VoiceProfilePicker } from "../../components/voice/VoiceProfilePicker";
import {
  type FeatureBundleReadiness,
  type InstalledModel,
  MissingModelsError,
  type MusicTrackItem,
  type MusicVocalStyle,
  type SystemStatus,
  type VoiceProfile,
  apiFetch,
  coverMusicTrack,
  formatBytes,
  generateMusicTrack,
  swapMusicVoice,
} from "../../lib/api";
import { GIB, type MemoryRiskAssessment, assessMemoryRisk } from "../../lib/memoryGuard";
import {
  DURATION_PRESETS,
  computeMaxMusicDurationSec,
  estimateLyricsDurationSec,
  formatDurationClock,
  formatDurationPresetLabel,
  formatDurationShort,
} from "../../lib/musicDuration";

const GENRE_CHIPS = [
  "V-Pop",
  "Acoustic Ballad",
  "Lo-fi Chill",
  "Indie Folk",
  "Cinematic Orchestral",
  "EDM Pop",
  "Melodic Rap",
] as const;

const LYRIC_TAGS = ["[Intro]", "[Verse]", "[Chorus]", "[Bridge]", "[Outro]"] as const;

const DUET_LYRIC_TAGS = [
  "[Verse - Male]",
  "[Verse - Female]",
  "[Chorus - Duet]",
  "[Bridge - Duet]",
] as const;

const VOCAL_STYLE_OPTIONS: ReadonlyArray<{ id: MusicVocalStyle; labelKey: string }> = [
  { id: "auto", labelKey: "musicVocalStyleAuto" },
  { id: "male", labelKey: "musicVocalStyleMale" },
  { id: "female", labelKey: "musicVocalStyleFemale" },
  { id: "duet", labelKey: "musicVocalStyleDuet" },
  { id: "choir", labelKey: "musicVocalStyleChoir" },
];

export type ComposerTab = "create" | "cover" | "voice_swap";

interface MusicComposerPanelProps {
  activeTab: ComposerTab;
  onTabChange: (tab: ComposerTab) => void;
  musicModels: InstalledModel[];
  stemModels: InstalledModel[];
  svcModels: InstalledModel[];
  selectedMusicModelId: string;
  onSelectMusicModelId: (id: string) => void;
  tracks: MusicTrackItem[];
  savedVoices: VoiceProfile[];
  coverSourceTrackId: string;
  onChangeCoverSourceTrackId: (id: string) => void;
  swapSourceTrackId: string;
  onChangeSwapSourceTrackId: (id: string) => void;
  bundles: Record<string, FeatureBundleReadiness>;
  onRequestBundleInstall: (featureId: string, title?: string) => void;
}

export function MusicComposerPanel({
  activeTab,
  onTabChange,
  musicModels,
  stemModels,
  svcModels,
  selectedMusicModelId,
  onSelectMusicModelId,
  tracks,
  savedVoices,
  coverSourceTrackId,
  onChangeCoverSourceTrackId,
  swapSourceTrackId,
  onChangeSwapSourceTrackId,
  bundles,
  onRequestBundleInstall,
}: MusicComposerPanelProps) {
  const { locale, t } = useT();
  const queryClient = useQueryClient();

  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 5000,
  });

  const [pendingAction, setPendingAction] = useState<{
    assessment: MemoryRiskAssessment;
    actionLabel: string;
    run: () => void;
  } | null>(null);

  // Create state
  const [customMode, setCustomMode] = useState(false);
  const [instrumental, setInstrumental] = useState(false);
  const [useLmPlanner, setUseLmPlanner] = useState(false);
  const [customLmOverride, setCustomLmOverride] = useState<boolean | null>(null);
  const [prompt, setPrompt] = useState("");
  const [styleTags, setStyleTags] = useState("");
  const [lyrics, setLyrics] = useState("");
  const [title, setTitle] = useState("");
  const [durationChoice, setDurationChoice] = useState<"auto" | number>("auto");
  const [language, setLanguage] = useState("vi");
  const [vocalStyle, setVocalStyle] = useState<MusicVocalStyle>("auto");
  const [bpm, setBpm] = useState("");
  const [musicalKey, setMusicalKey] = useState("");
  const [seedInput, setSeedInput] = useState("");

  // Cover state
  const coverFileInputRef = useRef<HTMLInputElement | null>(null);
  const [coverFile, setCoverFile] = useState<File | null>(null);
  const [coverStyleTags, setCoverStyleTags] = useState("");
  const [coverLyrics, setCoverLyrics] = useState("");
  const [coverStrength, setCoverStrength] = useState(0.65);
  const [coverInstrumental, setCoverInstrumental] = useState(false);
  const [coverVocalStyle, setCoverVocalStyle] = useState<MusicVocalStyle>("auto");

  // Voice Swap state
  const swapFileInputRef = useRef<HTMLInputElement | null>(null);
  const [swapFile, setSwapFile] = useState<File | null>(null);
  const [swapVoiceId, setSwapVoiceId] = useState(() => savedVoices[0]?.id ?? "");
  const [pitchShift, setPitchShift] = useState(0);
  const [vocalGainDb, setVocalGainDb] = useState(0);
  const [beatGainDb, setBeatGainDb] = useState(0);

  const selectedMusicModel =
    musicModels.find((m) => m.id === selectedMusicModelId) ?? musicModels[0] ?? null;
  const musicCaps = useMemo(
    () => new Set(selectedMusicModel?.capabilities ?? []),
    [selectedMusicModel],
  );
  const supportsVocals = musicModels.length === 0 || musicCaps.size === 0 || musicCaps.has("vocals");
  const effectiveInstrumental = instrumental || !supportsVocals;

  const coreReady = Boolean(bundles.music_core?.ready) || musicModels.length > 0;
  const coverReady =
    Boolean(bundles.music_cover?.ready) ||
    musicModels.some((m) => (m.capabilities ?? []).includes("music_cover"));
  const voiceSwapReady =
    Boolean(bundles.music_voice_swap?.ready) || (stemModels.length > 0 && svcModels.length > 0);

  const systemStatus = statusQuery.data;
  const parsedBpmVal = bpm.trim() ? Number.parseInt(bpm.trim(), 10) : null;
  const safeBpm = parsedBpmVal && Number.isFinite(parsedBpmVal) ? parsedBpmVal : null;
  const maxDurationSec = useMemo(
    () => computeMaxMusicDurationSec(systemStatus, selectedMusicModel),
    [selectedMusicModel, systemStatus],
  );
  const autoEstimate = useMemo(
    () =>
      estimateLyricsDurationSec({
        lyrics: customMode && !effectiveInstrumental ? lyrics : "",
        bpm: safeBpm,
        instrumental: effectiveInstrumental,
        maxSec: maxDurationSec,
      }),
    [customMode, effectiveInstrumental, lyrics, maxDurationSec, safeBpm],
  );
  const effectiveDurationChoice: "auto" | number =
    durationChoice === "auto" ? "auto" : Math.min(durationChoice, maxDurationSec);
  const resolvedDurationSec =
    effectiveDurationChoice === "auto" ? autoEstimate.seconds : effectiveDurationChoice;
  const availableDurationPresets = useMemo(
    () => DURATION_PRESETS.filter((sec) => sec <= maxDurationSec),
    [maxDurationSec],
  );
  const totalRamBytes =
    systemStatus?.hardware?.total_ram_bytes ?? systemStatus?.memory?.total_bytes ?? 0;
  const autoDurationLabel = t("musicDurationAutoOption").replace(
    "{duration}",
    formatDurationClock(autoEstimate.seconds),
  );
  const selectedDurationLabel =
    effectiveDurationChoice === "auto"
      ? autoDurationLabel
      : formatDurationPresetLabel(effectiveDurationChoice);

  const willUseSimpleLm = !customMode && !effectiveInstrumental && useLmPlanner;
  const effectiveCustomLm =
    !effectiveInstrumental && (customLmOverride ?? resolvedDurationSec > 60);
  const willUseCustomLm = customMode && effectiveCustomLm;
  const createExtraBytes =
    (willUseSimpleLm ? 0.8 * GIB : willUseCustomLm ? 0.5 * GIB : 0) +
    (resolvedDurationSec >= 300
      ? 2.2 * GIB
      : resolvedDurationSec >= 240
        ? 1.8 * GIB
        : resolvedDurationSec >= 180
          ? 1.3 * GIB
          : resolvedDurationSec >= 120
            ? 0.7 * GIB
            : 0);

  const createAssessment = useMemo(
    () =>
      assessMemoryRisk({
        systemStatus,
        model: selectedMusicModel,
        taskType: "music",
        extraRamBytes: createExtraBytes,
        isMusicPipeline: true,
      }),
    [createExtraBytes, selectedMusicModel, systemStatus],
  );

  const coverAssessment = useMemo(
    () =>
      assessMemoryRisk({
        systemStatus,
        model: selectedMusicModel,
        taskType: "music",
        extraRamBytes: 0.6 * GIB,
        isMusicPipeline: true,
      }),
    [selectedMusicModel, systemStatus],
  );

  const voiceSwapAssessment = useMemo(
    () =>
      assessMemoryRisk({
        systemStatus,
        model: svcModels[0] ?? stemModels[0] ?? null,
        taskType: "svc",
        extraRamBytes: 1.0 * GIB,
        isMusicPipeline: true,
      }),
    [stemModels, svcModels, systemStatus],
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

  const handleApiError = (err: unknown) => {
    if (err instanceof MissingModelsError) {
      onRequestBundleInstall(err.featureId);
      return;
    }
    toast.danger(t("toastErrorTitle"), {
      description: err instanceof Error ? err.message : String(err),
      timeout: 6000,
    });
  };

  const generateMut = useMutation({
    mutationFn: () => {
      const parsedBpm = bpm.trim() ? Number.parseInt(bpm.trim(), 10) : null;
      const parsedSeed = seedInput.trim() ? Number.parseInt(seedInput.trim(), 10) : null;
      return generateMusicTrack({
        model_id: selectedMusicModel?.id ?? null,
        title: title.trim() || null,
        prompt: customMode ? "" : prompt.trim(),
        lyrics: customMode && !effectiveInstrumental ? lyrics.trim() : "",
        style_tags: customMode ? styleTags.trim() : prompt.trim(),
        instrumental: effectiveInstrumental,
        language: effectiveInstrumental ? null : language || null,
        bpm: parsedBpm && Number.isFinite(parsedBpm) ? parsedBpm : null,
        musical_key: musicalKey.trim() || null,
        duration_sec: effectiveDurationChoice === "auto" ? null : effectiveDurationChoice,
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
        use_lm_planner: customMode ? effectiveCustomLm : !effectiveInstrumental && useLmPlanner,
        vocal_style: effectiveInstrumental || vocalStyle === "auto" ? null : vocalStyle,
      });
    },
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      toast.success(t("musicGeneratedToast"), { description: res.track.title });
    },
    onError: handleApiError,
  });

  const coverMut = useMutation({
    mutationFn: () =>
      coverMusicTrack({
        source_track_id: coverFile ? null : coverSourceTrackId || null,
        file: coverFile,
        model_id: selectedMusicModel?.id ?? null,
        style_tags: coverStyleTags.trim(),
        lyrics: coverInstrumental ? "" : coverLyrics.trim(),
        cover_strength: coverStrength,
        instrumental: coverInstrumental,
        language: coverInstrumental ? null : language || null,
        vocal_style: coverInstrumental || coverVocalStyle === "auto" ? null : coverVocalStyle,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      setCoverFile(null);
      toast.success(t("musicCoverDoneToast"), { description: res.track.title });
    },
    onError: handleApiError,
  });

  const voiceSwapMut = useMutation({
    mutationFn: () =>
      swapMusicVoice({
        voice_id: swapVoiceId,
        source_track_id: swapFile ? null : swapSourceTrackId || null,
        file: swapFile,
        pitch_shift: pitchShift,
        vocal_gain_db: vocalGainDb,
        instrumental_gain_db: beatGainDb,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["music-tracks"] });
      setSwapFile(null);
      toast.success(t("musicVoiceSwapDoneToast"), { description: res.track.title });
    },
    onError: handleApiError,
  });

  const appendChip = (chip: string, target: "create" | "cover") => {
    if (target === "create") {
      if (customMode) {
        setStyleTags((prev) => (prev.trim() ? `${prev.trim()}, ${chip}` : chip));
      } else {
        setPrompt((prev) => (prev.trim() ? `${prev.trim()}, ${chip}` : chip));
      }
      return;
    }
    setCoverStyleTags((prev) => (prev.trim() ? `${prev.trim()}, ${chip}` : chip));
  };

  const insertLyricTag = (tag: string, target: "create" | "cover" = "create") => {
    const updater = (prev: string) => (prev.trim() ? `${prev.trimEnd()}\n\n${tag}\n` : `${tag}\n`);
    if (target === "cover") {
      setCoverLyrics(updater);
      return;
    }
    setLyrics(updater);
  };

  return (
    <aside className="flex min-h-0 w-full shrink-0 flex-col border-b border-separator bg-surface lg:w-[var(--music-composer-w,440px)] lg:border-r lg:border-b-0">
      <div className="border-b border-separator px-5 py-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex size-8 items-center justify-center rounded-xl bg-accent-soft text-accent-soft-foreground">
              <Music2 className="h-4 w-4" />
            </span>
            <div>
              <h1 className="text-base font-semibold text-foreground">{t("musicTitle")}</h1>
              <p className="text-xs text-muted">{t("musicSubtitle")}</p>
            </div>
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-5 space-y-5">
        <Tabs
          selectedKey={activeTab}
          onSelectionChange={(k) => onTabChange(String(k) as ComposerTab)}
        >
          <Tabs.ListContainer>
            <Tabs.List aria-label={t("musicTitle")} className="w-full">
              <Tabs.Tab id="create" className="flex-1 min-w-0">
                <span className="truncate">{t("musicTabCreate")}</span>
                <Tabs.Indicator />
              </Tabs.Tab>
              <Tabs.Tab id="cover" className="flex-1 min-w-0">
                <span className="truncate">{t("musicTabCover")}</span>
                <Tabs.Indicator />
              </Tabs.Tab>
              <Tabs.Tab id="voice_swap" className="flex-1 min-w-0">
                <span className="truncate">{t("musicTabVoiceSwap")}</span>
                <Tabs.Indicator />
              </Tabs.Tab>
            </Tabs.List>
          </Tabs.ListContainer>

          {/* TAB 1: CREATE */}
          <Tabs.Panel id="create" className="pt-5 space-y-5">
            {!coreReady ? (
              <MissingFeatureCard
                title={t("musicCoreMissingTitle")}
                body={t("musicCoreMissingBody")}
                missingBytes={bundles.music_core?.total_missing_bytes ?? 0}
                onInstall={() => onRequestBundleInstall("music_core", t("musicCoreMissingTitle"))}
              />
            ) : (
              <>
                {musicModels.length > 0 && (
                  <Select
                    fullWidth
                    variant="secondary"
                    aria-label={t("musicModelLabel")}
                    value={selectedMusicModel?.id ?? null}
                    onChange={(val) => {
                      if (val) onSelectMusicModelId(String(val));
                    }}
                  >
                    <Label>{t("musicModelLabel")}</Label>
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        {musicModels.map((m) => (
                          <ListBox.Item
                            key={m.id}
                            id={m.id}
                            textValue={m.hf_repo_id.split("/").pop() || m.hf_repo_id}
                          >
                            {m.hf_repo_id.split("/").pop() || m.hf_repo_id}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                        ))}
                      </ListBox>
                    </Select.Popover>
                  </Select>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-separator bg-surface-secondary/50 px-3.5 py-3">
                  <Switch isSelected={customMode} onChange={setCustomMode}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      <Label>{t("musicCustomModeToggle")}</Label>
                    </Switch.Content>
                  </Switch>

                  <Switch
                    isSelected={effectiveInstrumental}
                    isDisabled={!supportsVocals}
                    onChange={setInstrumental}
                  >
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      <Label>{t("musicInstrumentalToggle")}</Label>
                    </Switch.Content>
                  </Switch>
                </div>

                {!supportsVocals && (
                  <p className="text-xs text-warning">{t("musicInstrumentalOnlyHint")}</p>
                )}

                {!customMode ? (
                  <div className="space-y-4">
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="music-prompt">{t("musicPromptLabel")}</Label>
                      <TextArea
                        id="music-prompt"
                        fullWidth
                        variant="secondary"
                        rows={4}
                        aria-label={t("musicPromptLabel")}
                        placeholder={t("musicPromptPlaceholder")}
                        value={prompt}
                        onChange={(e) => setPrompt(e.target.value)}
                      />
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {GENRE_CHIPS.map((chip) => (
                        <button
                          key={chip}
                          type="button"
                          onClick={() => appendChip(chip, "create")}
                          className="rounded-md border border-separator bg-surface-secondary/60 px-2.5 py-1 text-xs text-muted transition-colors hover:border-accent/60 hover:bg-surface-secondary hover:text-foreground"
                        >
                          + {chip}
                        </button>
                      ))}
                    </div>
                    {!effectiveInstrumental && (
                      <div className="space-y-2 rounded-2xl border border-separator bg-surface-secondary/50 p-3.5">
                        <Switch isSelected={useLmPlanner} onChange={setUseLmPlanner}>
                          <Switch.Content>
                            <Switch.Control>
                              <Switch.Thumb />
                            </Switch.Control>
                            <Label>{t("musicAiLyricsToggle")}</Label>
                          </Switch.Content>
                        </Switch>
                        <p className="text-xs leading-relaxed text-muted">
                          {t("musicAiLyricsHint")}
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="music-song-title">{t("musicSongTitleLabel")}</Label>
                      <Input
                        id="music-song-title"
                        fullWidth
                        variant="secondary"
                        aria-label={t("musicSongTitleLabel")}
                        placeholder={t("musicSongTitlePlaceholder")}
                        value={title}
                        onChange={(e) => setTitle(e.target.value)}
                      />
                    </div>

                    <div className="flex flex-col gap-2">
                      <Label htmlFor="music-style-tags">{t("musicStyleTagsLabel")}</Label>
                      <TextArea
                        id="music-style-tags"
                        fullWidth
                        variant="secondary"
                        rows={2}
                        aria-label={t("musicStyleTagsLabel")}
                        placeholder={t("musicStyleTagsPlaceholder")}
                        value={styleTags}
                        onChange={(e) => setStyleTags(e.target.value)}
                      />
                      <div className="flex flex-wrap gap-1.5">
                        {GENRE_CHIPS.map((chip) => (
                          <button
                            key={chip}
                            type="button"
                            onClick={() => appendChip(chip, "create")}
                            className="rounded-md border border-separator bg-surface-secondary/60 px-2.5 py-1 text-xs text-muted transition-colors hover:border-accent/60 hover:bg-surface-secondary hover:text-foreground"
                          >
                            + {chip}
                          </button>
                        ))}
                      </div>
                    </div>

                    {!effectiveInstrumental && (
                      <div className="flex flex-col gap-2">
                        <Label htmlFor="music-lyrics">{t("musicLyricsLabel")}</Label>
                        <div className="flex flex-wrap gap-1.5">
                          {LYRIC_TAGS.map((tag) => (
                            <button
                              key={tag}
                              type="button"
                              onClick={() => insertLyricTag(tag, "create")}
                              className="rounded-md border border-separator bg-surface-secondary/60 px-2 py-0.5 font-mono text-[11px] text-muted transition-colors hover:border-accent/60 hover:bg-surface-secondary hover:text-foreground"
                            >
                              {tag}
                            </button>
                          ))}
                          {vocalStyle === "duet" && (
                            <DuetLyricTagButtons onInsert={(tag) => insertLyricTag(tag, "create")} />
                          )}
                        </div>
                        <TextArea
                          id="music-lyrics"
                          fullWidth
                          variant="secondary"
                          rows={6}
                          aria-label={t("musicLyricsLabel")}
                          placeholder={t("musicLyricsPlaceholder")}
                          value={lyrics}
                          onChange={(e) => setLyrics(e.target.value)}
                        />
                        <div className="space-y-2 rounded-2xl border border-separator bg-surface-secondary/50 p-3.5">
                          <Switch
                            isSelected={effectiveCustomLm}
                            onChange={(val) => setCustomLmOverride(val)}
                          >
                            <Switch.Content>
                              <Switch.Control>
                                <Switch.Thumb />
                              </Switch.Control>
                              <Label>{t("musicLyricAlignToggle")}</Label>
                            </Switch.Content>
                          </Switch>
                          <p className="text-xs leading-relaxed text-muted">
                            {t("musicLyricAlignHint")}
                          </p>
                        </div>
                      </div>
                    )}

                    <div className="grid grid-cols-3 gap-3">
                      <div className="flex flex-col gap-2">
                        <Label htmlFor="music-bpm">BPM</Label>
                        <Input
                          id="music-bpm"
                          fullWidth
                          variant="secondary"
                          aria-label="BPM"
                          placeholder="120"
                          value={bpm}
                          onChange={(e) => setBpm(e.target.value)}
                        />
                      </div>
                      <div className="flex flex-col gap-2">
                        <Label htmlFor="music-key">{t("musicKeyLabel")}</Label>
                        <Input
                          id="music-key"
                          fullWidth
                          variant="secondary"
                          aria-label={t("musicKeyLabel")}
                          placeholder="C major"
                          value={musicalKey}
                          onChange={(e) => setMusicalKey(e.target.value)}
                        />
                      </div>
                      <div className="flex flex-col gap-2">
                        <Label htmlFor="music-seed">Seed</Label>
                        <Input
                          id="music-seed"
                          fullWidth
                          variant="secondary"
                          aria-label="Seed"
                          placeholder="Auto"
                          value={seedInput}
                          onChange={(e) => setSeedInput(e.target.value)}
                        />
                      </div>
                    </div>
                  </div>
                )}

                <div className="space-y-2.5 border-t border-separator pt-4">
                  <div className="grid items-start grid-cols-2 gap-3">
                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("musicDurationLabel")}
                      value={String(effectiveDurationChoice)}
                      onChange={(val) =>
                        setDurationChoice(val === "auto" || !val ? "auto" : Number(val))
                      }
                    >
                      <Label>{t("musicDurationLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value>{() => selectedDurationLabel}</Select.Value>
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="auto" textValue={autoDurationLabel}>
                            {autoDurationLabel}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                          {availableDurationPresets.map((sec) => {
                            const label = formatDurationPresetLabel(sec);
                            return (
                              <ListBox.Item key={sec} id={String(sec)} textValue={label}>
                                {label}
                                <ListBox.ItemIndicator />
                              </ListBox.Item>
                            );
                          })}
                        </ListBox>
                      </Select.Popover>
                    </Select>

                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("musicVocalLangLabel")}
                      isDisabled={effectiveInstrumental}
                      value={language}
                      onChange={(val) => {
                        if (val) setLanguage(String(val));
                      }}
                    >
                      <Label>{t("musicVocalLangLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          {[
                            { id: "vi", label: "Tiếng Việt" },
                            { id: "en", label: "English" },
                            { id: "zh", label: "中文" },
                            { id: "ja", label: "日本語" },
                            { id: "ko", label: "한국어" },
                            { id: "unknown", label: "Auto" },
                          ].map((l) => (
                            <ListBox.Item key={l.id} id={l.id} textValue={l.label}>
                              {l.label}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>
                  </div>

                  {totalRamBytes > 0 && (
                    <p className="text-xs text-muted">
                      {t("musicDurationCapHint")
                        .replace("{max}", formatDurationShort(maxDurationSec))
                        .replace("{ram}", formatBytes(totalRamBytes))}
                    </p>
                  )}

                  {effectiveDurationChoice === "auto" && autoEstimate.wasCapped && (
                    <p className="text-xs text-warning">
                      {t("musicDurationAutoCappedHint")
                        .replace("{est}", formatDurationClock(autoEstimate.rawSeconds))
                        .replace("{max}", formatDurationShort(maxDurationSec))}
                    </p>
                  )}

                  <VocalStyleSelect
                    value={vocalStyle}
                    isDisabled={effectiveInstrumental}
                    onChange={setVocalStyle}
                  />
                </div>

                <MemoryGuardBanner assessment={createAssessment} compact />

                <Button
                  fullWidth
                  variant="primary"
                  isDisabled={
                    generateMut.isPending ||
                    (!customMode ? !prompt.trim() : !styleTags.trim() && !lyrics.trim())
                  }
                  isPending={generateMut.isPending}
                  onPress={() =>
                    runWithMemoryGuard(createAssessment, t("musicGenerateBtn"), () =>
                      generateMut.mutate(),
                    )
                  }
                >
                  <Sparkles className="h-4 w-4" />
                  {generateMut.isPending ? t("musicGeneratingBtn") : t("musicGenerateBtn")}
                </Button>
              </>
            )}
          </Tabs.Panel>

          {/* TAB 2: COVER / REMIX */}
          <Tabs.Panel id="cover" className="pt-5 space-y-5">
            {!coverReady ? (
              <MissingFeatureCard
                title={t("musicCoverMissingTitle")}
                body={t("musicCoverMissingBody")}
                missingBytes={bundles.music_cover?.total_missing_bytes ?? 0}
                onInstall={() => onRequestBundleInstall("music_cover", t("musicCoverMissingTitle"))}
              />
            ) : (
              <>
                <SourceAudioSelector
                  tracks={tracks}
                  selectedTrackId={coverSourceTrackId}
                  onSelectTrackId={(id) => {
                    onChangeCoverSourceTrackId(id);
                    if (id) setCoverFile(null);
                  }}
                  uploadedFile={coverFile}
                  onSelectFile={(f) => {
                    setCoverFile(f);
                    if (f) onChangeCoverSourceTrackId("");
                  }}
                  fileInputRef={coverFileInputRef}
                />

                <div className="flex flex-col gap-2">
                  <Label htmlFor="music-cover-style">{t("musicNewStyleLabel")}</Label>
                  <TextArea
                    id="music-cover-style"
                    fullWidth
                    variant="secondary"
                    rows={3}
                    aria-label={t("musicNewStyleLabel")}
                    placeholder={t("musicStyleTagsPlaceholder")}
                    value={coverStyleTags}
                    onChange={(e) => setCoverStyleTags(e.target.value)}
                  />
                  <div className="flex flex-wrap gap-1.5">
                    {GENRE_CHIPS.map((chip) => (
                      <button
                        key={chip}
                        type="button"
                        onClick={() => appendChip(chip, "cover")}
                        className="rounded-md border border-separator bg-surface-secondary/60 px-2.5 py-1 text-xs text-muted transition-colors hover:border-accent/60 hover:bg-surface-secondary hover:text-foreground"
                      >
                        + {chip}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-4 border-t border-separator pt-4">
                  <Slider
                    minValue={0.1}
                    maxValue={1.0}
                    step={0.05}
                    value={coverStrength}
                    onChange={(v) => setCoverStrength(Array.isArray(v) ? v[0] : v)}
                  >
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <Label>{t("musicCoverStrengthLabel")}</Label>
                      <Slider.Output className="font-mono text-xs tabular-nums text-muted">
                        {() => `${Math.round(coverStrength * 100)}%`}
                      </Slider.Output>
                    </div>
                    <Slider.Track>
                      <Slider.Fill />
                      <Slider.Thumb />
                    </Slider.Track>
                  </Slider>

                  <Switch isSelected={coverInstrumental} onChange={setCoverInstrumental}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      <Label>{t("musicInstrumentalToggle")}</Label>
                    </Switch.Content>
                  </Switch>

                  <VocalStyleSelect
                    value={coverVocalStyle}
                    isDisabled={coverInstrumental}
                    onChange={setCoverVocalStyle}
                  />

                  {!coverInstrumental && (
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="music-cover-lyrics">{t("musicCoverLyricsOptional")}</Label>
                      {coverVocalStyle === "duet" && (
                        <div className="flex flex-wrap gap-1.5">
                          <DuetLyricTagButtons onInsert={(tag) => insertLyricTag(tag, "cover")} />
                        </div>
                      )}
                      <TextArea
                        id="music-cover-lyrics"
                        fullWidth
                        variant="secondary"
                        rows={3}
                        aria-label={t("musicCoverLyricsOptional")}
                        placeholder={t("musicLyricsPlaceholder")}
                        value={coverLyrics}
                        onChange={(e) => setCoverLyrics(e.target.value)}
                      />
                    </div>
                  )}
                </div>

                <MemoryGuardBanner assessment={coverAssessment} compact />

                <Button
                  fullWidth
                  variant="primary"
                  isDisabled={
                    coverMut.isPending ||
                    !coverStyleTags.trim() ||
                    (!coverFile && !coverSourceTrackId)
                  }
                  isPending={coverMut.isPending}
                  onPress={() =>
                    runWithMemoryGuard(coverAssessment, t("musicCoverBtn"), () => coverMut.mutate())
                  }
                >
                  <Repeat className="h-4 w-4" />
                  {coverMut.isPending ? t("musicGeneratingBtn") : t("musicCoverBtn")}
                </Button>
              </>
            )}
          </Tabs.Panel>

          {/* TAB 3: SINGING VOICE SWAP */}
          <Tabs.Panel id="voice_swap" className="pt-5 space-y-5">
            {!voiceSwapReady ? (
              <MissingFeatureCard
                title={t("musicSwapMissingTitle")}
                body={t("musicSwapMissingBody")}
                missingBytes={bundles.music_voice_swap?.total_missing_bytes ?? 0}
                onInstall={() =>
                  onRequestBundleInstall(
                    "music_voice_swap",
                    locale === "vi"
                      ? bundles.music_voice_swap?.name_vi
                      : bundles.music_voice_swap?.name_en,
                  )
                }
              />
            ) : (
              <>
                <SourceAudioSelector
                  tracks={tracks}
                  selectedTrackId={swapSourceTrackId}
                  onSelectTrackId={(id) => {
                    onChangeSwapSourceTrackId(id);
                    if (id) setSwapFile(null);
                  }}
                  uploadedFile={swapFile}
                  onSelectFile={(f) => {
                    setSwapFile(f);
                    if (f) onChangeSwapSourceTrackId("");
                  }}
                  fileInputRef={swapFileInputRef}
                />

                <VoiceProfilePicker
                  label={t("musicTargetVoiceLabel")}
                  value={swapVoiceId}
                  onChange={setSwapVoiceId}
                  defaultOptionValue=""
                  defaultOptionLabel={t("musicSelectSavedVoicePlaceholder")}
                  modelId={svcModels[0]?.id ?? ""}
                  presetVoices={[]}
                  savedVoices={savedVoices}
                />

                {savedVoices.length === 0 && (
                  <Alert status="warning">
                    <Alert.Indicator />
                    <Alert.Content>
                      <Alert.Description className="text-xs">
                        {t("musicNeedSavedVoiceHint")}
                      </Alert.Description>
                    </Alert.Content>
                  </Alert>
                )}

                <div className="space-y-4 border-t border-separator pt-4">
                  <Slider
                    minValue={-12}
                    maxValue={12}
                    step={1}
                    value={pitchShift}
                    onChange={(v) => setPitchShift(Array.isArray(v) ? v[0] : v)}
                  >
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <Label>{t("musicPitchShiftLabel")}</Label>
                      <Slider.Output className="font-mono text-xs tabular-nums text-muted">
                        {() => `${pitchShift > 0 ? `+${pitchShift}` : pitchShift} st`}
                      </Slider.Output>
                    </div>
                    <Slider.Track>
                      <Slider.Fill />
                      <Slider.Thumb />
                    </Slider.Track>
                  </Slider>

                  <div className="grid grid-cols-2 gap-3">
                    <Slider
                      minValue={-12}
                      maxValue={12}
                      step={0.5}
                      value={vocalGainDb}
                      onChange={(v) => setVocalGainDb(Array.isArray(v) ? v[0] : v)}
                    >
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <Label>{t("musicVocalGainLabel")}</Label>
                        <Slider.Output className="font-mono text-xs tabular-nums text-muted">
                          {() => `${vocalGainDb > 0 ? `+${vocalGainDb}` : vocalGainDb} dB`}
                        </Slider.Output>
                      </div>
                      <Slider.Track>
                        <Slider.Fill />
                        <Slider.Thumb />
                      </Slider.Track>
                    </Slider>

                    <Slider
                      minValue={-12}
                      maxValue={12}
                      step={0.5}
                      value={beatGainDb}
                      onChange={(v) => setBeatGainDb(Array.isArray(v) ? v[0] : v)}
                    >
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <Label>{t("musicBeatGainLabel")}</Label>
                        <Slider.Output className="font-mono text-xs tabular-nums text-muted">
                          {() => `${beatGainDb > 0 ? `+${beatGainDb}` : beatGainDb} dB`}
                        </Slider.Output>
                      </div>
                      <Slider.Track>
                        <Slider.Fill />
                        <Slider.Thumb />
                      </Slider.Track>
                    </Slider>
                  </div>
                </div>

                <div className="flex items-start gap-2 rounded-2xl border border-separator bg-surface-secondary/50 p-3.5 text-xs text-muted">
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
                  <span>{t("musicVoiceSwapTip")}</span>
                </div>

                <MemoryGuardBanner assessment={voiceSwapAssessment} compact />

                <Button
                  fullWidth
                  variant="primary"
                  isDisabled={
                    voiceSwapMut.isPending || !swapVoiceId || (!swapFile && !swapSourceTrackId)
                  }
                  isPending={voiceSwapMut.isPending}
                  onPress={() =>
                    runWithMemoryGuard(voiceSwapAssessment, t("musicVoiceSwapBtn"), () =>
                      voiceSwapMut.mutate(),
                    )
                  }
                >
                  <Disc3 className="h-4 w-4" />
                  {voiceSwapMut.isPending ? t("musicSwappingBtn") : t("musicVoiceSwapBtn")}
                </Button>
              </>
            )}
          </Tabs.Panel>
        </Tabs>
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
    </aside>
  );
}

function VocalStyleSelect({
  value,
  isDisabled,
  onChange,
}: {
  value: MusicVocalStyle;
  isDisabled: boolean;
  onChange: (next: MusicVocalStyle) => void;
}) {
  const { t } = useT();
  return (
    <Select
      fullWidth
      variant="secondary"
      aria-label={t("musicVocalStyleLabel")}
      isDisabled={isDisabled}
      value={value}
      onChange={(val) => {
        if (val) onChange(String(val) as MusicVocalStyle);
      }}
    >
      <Label>{t("musicVocalStyleLabel")}</Label>
      <Select.Trigger>
        <Select.Value />
        <Select.Indicator />
      </Select.Trigger>
      <Select.Popover>
        <ListBox>
          {VOCAL_STYLE_OPTIONS.map((opt) => {
            const label = t(opt.labelKey as never);
            return (
              <ListBox.Item key={opt.id} id={opt.id} textValue={label}>
                {label}
                <ListBox.ItemIndicator />
              </ListBox.Item>
            );
          })}
        </ListBox>
      </Select.Popover>
    </Select>
  );
}

function DuetLyricTagButtons({ onInsert }: { onInsert: (tag: string) => void }) {
  return (
    <>
      {DUET_LYRIC_TAGS.map((tag) => (
        <button
          key={tag}
          type="button"
          onClick={() => onInsert(tag)}
          className="rounded-md border border-accent/35 bg-accent-soft/40 px-2 py-0.5 font-mono text-[11px] text-accent-soft-foreground transition-colors hover:border-accent"
        >
          {tag}
        </button>
      ))}
    </>
  );
}

function MissingFeatureCard({
  title,
  body,
  missingBytes,
  onInstall,
}: {
  title: string;
  body: string;
  missingBytes: number;
  onInstall: () => void;
}) {
  const { t } = useT();
  return (
    <div className="space-y-3 rounded-2xl border border-separator bg-surface-secondary/50 p-4">
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-foreground">{title}</h3>
          {missingBytes > 0 && (
            <Chip size="sm" variant="soft" color="warning">
              ~{formatBytes(missingBytes)}
            </Chip>
          )}
        </div>
        <p className="text-xs leading-relaxed text-muted">{body}</p>
      </div>
      <Button fullWidth size="sm" variant="primary" onPress={onInstall}>
        <Download className="h-3.5 w-3.5" />
        {t("musicInstallRequiredBtn")}
      </Button>
    </div>
  );
}

function SourceAudioSelector({
  tracks,
  selectedTrackId,
  onSelectTrackId,
  uploadedFile,
  onSelectFile,
  fileInputRef,
}: {
  tracks: MusicTrackItem[];
  selectedTrackId: string;
  onSelectTrackId: (id: string) => void;
  uploadedFile: File | null;
  onSelectFile: (file: File | null) => void;
  fileInputRef: React.RefObject<HTMLInputElement | null>;
}) {
  const { t } = useT();
  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-separator bg-surface-secondary/50 p-3.5">
      <Select
        fullWidth
        variant="secondary"
        aria-label={t("musicSourceTrackLabel")}
        placeholder={t("musicSourceTrackPlaceholder")}
        isDisabled={tracks.length === 0}
        value={uploadedFile ? null : selectedTrackId || null}
        onChange={(val) => onSelectTrackId(val ? String(val) : "")}
      >
        <Label>{t("musicSourceTrackLabel")}</Label>
        <Select.Trigger>
          <Select.Value />
          <Select.Indicator />
        </Select.Trigger>
        <Select.Popover>
          <ListBox>
            {tracks.map((tr) => (
              <ListBox.Item key={tr.id} id={tr.id} textValue={tr.title}>
                {tr.title}
                <ListBox.ItemIndicator />
              </ListBox.Item>
            ))}
          </ListBox>
        </Select.Popover>
      </Select>

      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*"
        className="hidden"
        onChange={(e) => onSelectFile(e.target.files?.[0] ?? null)}
      />

      <div className="flex items-center justify-between gap-2">
        <Button
          size="sm"
          variant="secondary"
          fullWidth
          onPress={() => fileInputRef.current?.click()}
        >
          <Upload className="h-3.5 w-3.5" />
          {uploadedFile ? uploadedFile.name : t("musicUploadSourceAudio")}
        </Button>
        {uploadedFile && (
          <Button size="sm" variant="ghost" onPress={() => onSelectFile(null)}>
            <FileAudio className="h-3.5 w-3.5" />
            {t("clearText")}
          </Button>
        )}
      </div>
    </div>
  );
}
