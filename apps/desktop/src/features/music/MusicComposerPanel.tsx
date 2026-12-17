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
  type SystemStatus,
  type VoiceProfile,
  apiFetch,
  coverMusicTrack,
  formatBytes,
  generateMusicTrack,
  swapMusicVoice,
} from "../../lib/api";
import { GIB, type MemoryRiskAssessment, assessMemoryRisk } from "../../lib/memoryGuard";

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

const DURATION_OPTIONS = [
  { value: 30, label: "30s" },
  { value: 60, label: "1m" },
  { value: 120, label: "2m" },
  { value: 180, label: "3m" },
] as const;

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
  const [prompt, setPrompt] = useState("");
  const [styleTags, setStyleTags] = useState("");
  const [lyrics, setLyrics] = useState("");
  const [title, setTitle] = useState("");
  const [durationSec, setDurationSec] = useState<number>(60);
  const [language, setLanguage] = useState("vi");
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
  const willUseLm = !customMode && !effectiveInstrumental && useLmPlanner;
  const createExtraBytes =
    (willUseLm ? 3.5 * GIB : 0) + (durationSec >= 180 ? 1.5 * GIB : durationSec >= 120 ? 0.8 * GIB : 0);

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
        duration_sec: durationSec,
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
        use_lm_planner: !customMode && !effectiveInstrumental && useLmPlanner,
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

  const insertLyricTag = (tag: string) => {
    setLyrics((prev) => (prev.trim() ? `${prev.trimEnd()}\n\n${tag}\n` : `${tag}\n`));
  };

  return (
    <aside className="flex min-h-0 w-full shrink-0 flex-col border-b border-separator bg-surface-secondary/35 lg:w-[var(--music-composer-w,440px)] lg:border-r lg:border-b-0">
      <div className="border-b border-separator px-4 py-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="inline-flex size-8 items-center justify-center rounded-xl bg-accent-soft text-accent-soft-foreground">
              <Music2 className="h-4 w-4" />
            </span>
            <div>
              <h1 className="text-sm font-semibold text-foreground">{t("musicTitle")}</h1>
              <p className="text-[11px] text-muted">{t("musicSubtitle")}</p>
            </div>
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-4 space-y-4">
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
          <Tabs.Panel id="create" className="pt-4 space-y-4">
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
                  <div className="space-y-1.5">
                    <Label className="text-xs font-medium">{t("musicModelLabel")}</Label>
                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("musicModelLabel")}
                      value={selectedMusicModel?.id ?? null}
                      onChange={(val) => {
                        if (val) onSelectMusicModelId(String(val));
                      }}
                    >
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
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-separator bg-surface px-3 py-2.5">
                  <Switch isSelected={customMode} onChange={setCustomMode}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      <Label className="text-xs font-medium">{t("musicCustomModeToggle")}</Label>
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
                      <Label className="text-xs font-medium">{t("musicInstrumentalToggle")}</Label>
                    </Switch.Content>
                  </Switch>
                </div>

                {!supportsVocals && (
                  <p className="text-[11px] text-warning">{t("musicInstrumentalOnlyHint")}</p>
                )}

                {!customMode ? (
                  <div className="space-y-2">
                    <Label className="text-xs font-medium">{t("musicPromptLabel")}</Label>
                    <TextArea
                      fullWidth
                      variant="secondary"
                      rows={4}
                      aria-label={t("musicPromptLabel")}
                      placeholder={t("musicPromptPlaceholder")}
                      value={prompt}
                      onChange={(e) => setPrompt(e.target.value)}
                    />
                    <div className="flex flex-wrap gap-1.5">
                      {GENRE_CHIPS.map((chip) => (
                        <button
                          key={chip}
                          type="button"
                          onClick={() => appendChip(chip, "create")}
                          className="rounded-md border border-separator bg-surface px-2 py-0.5 text-[11px] text-muted transition-colors hover:border-accent/60 hover:text-foreground"
                        >
                          + {chip}
                        </button>
                      ))}
                    </div>
                    {!effectiveInstrumental && (
                      <div className="space-y-1 rounded-xl border border-separator bg-surface px-3 py-2">
                        <Switch isSelected={useLmPlanner} onChange={setUseLmPlanner}>
                          <Switch.Content>
                            <Switch.Control>
                              <Switch.Thumb />
                            </Switch.Control>
                            <Label className="text-xs font-medium">{t("musicAiLyricsToggle")}</Label>
                          </Switch.Content>
                        </Switch>
                        <p className="text-[11px] leading-relaxed text-muted">
                          {t("musicAiLyricsHint")}
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="space-y-1.5">
                      <Label className="text-xs font-medium">{t("musicSongTitleLabel")}</Label>
                      <Input
                        fullWidth
                        variant="secondary"
                        aria-label={t("musicSongTitleLabel")}
                        placeholder={t("musicSongTitlePlaceholder")}
                        value={title}
                        onChange={(e) => setTitle(e.target.value)}
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label className="text-xs font-medium">{t("musicStyleTagsLabel")}</Label>
                      <TextArea
                        fullWidth
                        variant="secondary"
                        rows={2}
                        aria-label={t("musicStyleTagsLabel")}
                        placeholder={t("musicStyleTagsPlaceholder")}
                        value={styleTags}
                        onChange={(e) => setStyleTags(e.target.value)}
                      />
                      <div className="flex flex-wrap gap-1">
                        {GENRE_CHIPS.map((chip) => (
                          <button
                            key={chip}
                            type="button"
                            onClick={() => appendChip(chip, "create")}
                            className="rounded-md border border-separator bg-surface px-2 py-0.5 text-[11px] text-muted transition-colors hover:border-accent/60 hover:text-foreground"
                          >
                            + {chip}
                          </button>
                        ))}
                      </div>
                    </div>

                    {!effectiveInstrumental && (
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <Label className="text-xs font-medium">{t("musicLyricsLabel")}</Label>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {LYRIC_TAGS.map((tag) => (
                            <button
                              key={tag}
                              type="button"
                              onClick={() => insertLyricTag(tag)}
                              className="rounded-md border border-separator bg-surface px-1.5 py-0.5 font-mono text-[10px] text-muted transition-colors hover:border-accent/60 hover:text-foreground"
                            >
                              {tag}
                            </button>
                          ))}
                        </div>
                        <TextArea
                          fullWidth
                          variant="secondary"
                          rows={6}
                          aria-label={t("musicLyricsLabel")}
                          placeholder={t("musicLyricsPlaceholder")}
                          value={lyrics}
                          onChange={(e) => setLyrics(e.target.value)}
                        />
                      </div>
                    )}

                    <div className="grid grid-cols-3 gap-2">
                      <div className="space-y-1">
                        <Label className="text-[11px] text-muted">BPM</Label>
                        <Input
                          fullWidth
                          variant="secondary"
                          aria-label="BPM"
                          placeholder="120"
                          value={bpm}
                          onChange={(e) => setBpm(e.target.value)}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label className="text-[11px] text-muted">{t("musicKeyLabel")}</Label>
                        <Input
                          fullWidth
                          variant="secondary"
                          aria-label={t("musicKeyLabel")}
                          placeholder="C major"
                          value={musicalKey}
                          onChange={(e) => setMusicalKey(e.target.value)}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label className="text-[11px] text-muted">Seed</Label>
                        <Input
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

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="space-y-1">
                    <Label className="text-xs font-medium">{t("musicDurationLabel")}</Label>
                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("musicDurationLabel")}
                      value={String(durationSec)}
                      onChange={(val) => {
                        if (val) setDurationSec(Number(val));
                      }}
                    >
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          {DURATION_OPTIONS.map((opt) => (
                            <ListBox.Item key={opt.value} id={String(opt.value)} textValue={opt.label}>
                              {opt.label}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>
                  </div>

                  <div className="space-y-1">
                    <Label className="text-xs font-medium">{t("musicVocalLangLabel")}</Label>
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
          <Tabs.Panel id="cover" className="pt-4 space-y-4">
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

                <div className="space-y-1.5">
                  <Label className="text-xs font-medium">{t("musicNewStyleLabel")}</Label>
                  <TextArea
                    fullWidth
                    variant="secondary"
                    rows={3}
                    aria-label={t("musicNewStyleLabel")}
                    placeholder={t("musicStyleTagsPlaceholder")}
                    value={coverStyleTags}
                    onChange={(e) => setCoverStyleTags(e.target.value)}
                  />
                  <div className="flex flex-wrap gap-1">
                    {GENRE_CHIPS.map((chip) => (
                      <button
                        key={chip}
                        type="button"
                        onClick={() => appendChip(chip, "cover")}
                        className="rounded-md border border-separator bg-surface px-2 py-0.5 text-[11px] text-muted transition-colors hover:border-accent/60 hover:text-foreground"
                      >
                        + {chip}
                      </button>
                    ))}
                  </div>
                </div>

                <Slider
                  minValue={0.1}
                  maxValue={1.0}
                  step={0.05}
                  value={coverStrength}
                  onChange={(v) => setCoverStrength(Array.isArray(v) ? v[0] : v)}
                >
                  <div className="flex items-center justify-between text-xs">
                    <Label>{t("musicCoverStrengthLabel")}</Label>
                    <Slider.Output className="font-mono tabular-nums text-muted">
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
                    <Label className="text-xs font-medium">{t("musicInstrumentalToggle")}</Label>
                  </Switch.Content>
                </Switch>

                {!coverInstrumental && (
                  <div className="space-y-1.5">
                    <Label className="text-xs font-medium">{t("musicCoverLyricsOptional")}</Label>
                    <TextArea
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
          <Tabs.Panel id="voice_swap" className="pt-4 space-y-4">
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

                <Slider
                  minValue={-12}
                  maxValue={12}
                  step={1}
                  value={pitchShift}
                  onChange={(v) => setPitchShift(Array.isArray(v) ? v[0] : v)}
                >
                  <div className="flex items-center justify-between text-xs">
                    <Label>{t("musicPitchShiftLabel")}</Label>
                    <Slider.Output className="font-mono tabular-nums text-muted">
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
                    <div className="flex items-center justify-between text-[11px]">
                      <Label>{t("musicVocalGainLabel")}</Label>
                      <Slider.Output className="font-mono tabular-nums text-muted">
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
                    <div className="flex items-center justify-between text-[11px]">
                      <Label>{t("musicBeatGainLabel")}</Label>
                      <Slider.Output className="font-mono tabular-nums text-muted">
                        {() => `${beatGainDb > 0 ? `+${beatGainDb}` : beatGainDb} dB`}
                      </Slider.Output>
                    </div>
                    <Slider.Track>
                      <Slider.Fill />
                      <Slider.Thumb />
                    </Slider.Track>
                  </Slider>
                </div>

                <div className="flex items-start gap-2 rounded-xl border border-separator bg-surface px-3 py-2 text-[11px] text-muted">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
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
    <div className="space-y-3 rounded-2xl border border-separator bg-surface p-4">
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-foreground">{title}</h3>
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
    <div className="space-y-2 rounded-xl border border-separator bg-surface p-3">
      <Label className="text-xs font-medium">{t("musicSourceTrackLabel")}</Label>
      <Select
        fullWidth
        variant="secondary"
        aria-label={t("musicSourceTrackLabel")}
        placeholder={t("musicSourceTrackPlaceholder")}
        isDisabled={tracks.length === 0}
        value={uploadedFile ? null : selectedTrackId || null}
        onChange={(val) => onSelectTrackId(val ? String(val) : "")}
      >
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
