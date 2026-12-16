import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Chip,
  Description,
  Header,
  Input,
  Label,
  ListBox,
  Select,
  Separator,
  Slider,
  Spinner,
  Switch,
  Tabs,
  TextArea,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  AudioLines,
  Download,
  Eraser,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";

import { type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { LanguagePicker } from "../../components/LanguagePicker";
import {
  apiFetch,
  downloadEngineFile,
  type DriverSummary,
  type GenerationItem,
  type InstalledModel,
  type ModelVoicesResponse,
  useEngineUrlStore,
  useTtsProgressStore,
  type VoiceProfile,
} from "../../lib/api";

const EXPRESSION_TAGS = [
  { key: "tagPauseShort", tag: "[pause 0.5s]", kind: "pause" as const, aliases: [] as readonly string[] },
  { key: "tagPauseLong", tag: "[pause 1.0s]", kind: "pause" as const, aliases: [] as readonly string[] },
  {
    key: "tagLaugh",
    tag: "[laugh]",
    kind: "emotion" as const,
    aliases: ["[laugh]", "[laughter]", "[chuckle]", "(laughing)", "[cười]"],
  },
  {
    key: "tagSigh",
    tag: "[sigh]",
    kind: "emotion" as const,
    aliases: ["[sigh]", "[thở dài]"],
  },
  {
    key: "tagClearThroat",
    tag: "[clear throat]",
    kind: "emotion" as const,
    aliases: ["[clear throat]", "[cough]", "[hắng giọng]"],
  },
] as const;

const EMOTION_PRESETS = [
  { id: "neutral", key: "emotionNeutral" },
  { id: "happy", key: "emotionHappy" },
  { id: "warm", key: "emotionWarm" },
  { id: "serious", key: "emotionSerious" },
  { id: "story", key: "emotionStory" },
  { id: "energetic", key: "emotionEnergetic" },
] as const;

const STUDIO_SAMPLES: Record<Locale, string> = {
  en: "Hello! [pause 0.5s] Welcome to Voice Studio, your private local voice workstation.",
  vi: "Xin chào! [pause 0.5s] Đây là Voice Studio, nơi bạn có thể tạo giọng đọc tự nhiên ngay trên máy tính.",
  zh: "你好！[pause 0.5s] 欢迎使用 Voice Studio，在本地即可生成自然流畅的语音。",
  ja: "こんにちは！[pause 0.5s] Voice Studio へようこそ。ローカル環境で自然な音声を生成できます。",
  ko: "안녕하세요! [pause 0.5s] 내 컴퓨터에서 자연스러운 음성을 만드는 Voice Studio입니다.",
  es: "¡Hola! [pause 0.5s] Bienvenido a Voice Studio, tu estación local y privada de voz.",
  fr: "Bonjour ! [pause 0.5s] Bienvenue dans Voice Studio, votre station vocale locale et privée.",
};

interface PreviewClip {
  src: string;
  title: string;
  subtitle: string;
  autoPlay: boolean;
  filename?: string;
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

export function StudioPage() {
  const { locale, t } = useT();
  const setActiveTab = useNavStore((s) => s.setActiveTab);
  const pendingStudioVoiceId = useNavStore((s) => s.pendingStudioVoiceId);
  const consumeStudioVoiceId = useNavStore((s) => s.consumeStudioVoiceId);
  const openVoiceCloneCreator = useNavStore((s) => s.openVoiceCloneCreator);
  const queryClient = useQueryClient();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const [rightTab, setRightTab] = useState<"settings" | "history">("settings");
  const selectedModelId = useNavStore((s) => s.selectedTtsModelId);
  const setSelectedModelId = useNavStore((s) => s.setSelectedTtsModelId);
  const [selectedVoiceId, setSelectedVoiceId] = useState("");
  const [text, setText] = useState(() => STUDIO_SAMPLES[locale]);

  useEffect(() => {
    const sampleValues = new Set(Object.values(STUDIO_SAMPLES));
    setText((prev) => (sampleValues.has(prev) || !prev.trim() ? STUDIO_SAMPLES[locale] : prev));
  }, [locale]);
  const [speed, setSpeed] = useState(1.0);
  const [sentencePause, setSentencePause] = useState(0.0);
  const [newlinePause, setNewlinePause] = useState(0.0);
  const [emotion, setEmotion] = useState<string>("neutral");
  const [speechLang, setSpeechLang] = useState<string>("auto");
  const [stylePrompt, setStylePrompt] = useState("");
  const [voiceLock, setVoiceLock] = useState(true);

  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const ttsProgress = useTtsProgressStore((s) => s.active);
  const [preview, setPreview] = useState<PreviewClip | null>(null);

  useEffect(() => {
    if (pendingStudioVoiceId) {
      const targetId = consumeStudioVoiceId();
      if (targetId) {
        setSelectedVoiceId(targetId);
        setRightTab("settings");
      }
    }
  }, [pendingStudioVoiceId, consumeStudioVoiceId]);

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  const driversQuery = useQuery({
    queryKey: ["drivers"],
    queryFn: () => apiFetch<{ drivers: DriverSummary[] }>("/api/v1/drivers"),
    staleTime: 60_000,
  });

  const voicesQuery = useQuery({
    queryKey: ["voices"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices"),
  });

  const historyQuery = useQuery({
    queryKey: ["generations"],
    queryFn: () => apiFetch<{ generations: GenerationItem[] }>("/api/v1/generations"),
  });

  const ttsModels = (modelsQuery.data?.models ?? []).filter((m) => m.task_type === "tts");
  const activeModel =
    ttsModels.find((m) => m.id === selectedModelId) ??
    ttsModels.find((m) => m.loaded) ??
    ttsModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";
  const activeDriver =
    (driversQuery.data?.drivers ?? []).find((d) => d.id === activeModel?.driver_id) ?? null;
  const supportedEmotionSet = new Set(
    (activeDriver?.capabilities?.emotions ?? []).map((e) => e.trim().toLowerCase()),
  );

  const modelVoicesQuery = useQuery({
    queryKey: ["model-voices", activeModelId],
    queryFn: () => apiFetch<ModelVoicesResponse>(`/api/v1/models/${activeModelId}/voices`),
    enabled: Boolean(activeModelId),
  });

  const presetVoices = modelVoicesQuery.data?.voices ?? [];
  const voices = voicesQuery.data?.voices ?? [];

  useEffect(() => {
    if (!selectedVoiceId.startsWith("preset:")) return;
    const rawId = selectedVoiceId.slice("preset:".length);
    if (modelVoicesQuery.isSuccess && !presetVoices.some((pv) => pv.id === rawId)) {
      setSelectedVoiceId("");
    }
  }, [activeModelId, modelVoicesQuery.isSuccess, presetVoices, selectedVoiceId]);

  const activePreset = selectedVoiceId.startsWith("preset:")
    ? presetVoices.find((pv) => `preset:${pv.id}` === selectedVoiceId) ?? null
    : null;
  const activeVoice = voices.find((v) => v.id === selectedVoiceId) ?? null;
  const activeVoiceLabel =
    activePreset?.name ?? activeVoice?.name ?? t("defaultVoiceOption");
  const historyItems = historyQuery.data?.generations ?? [];

  const generateMutation = useMutation({
    mutationFn: async () => {
      const extraParams: Record<string, string | number | boolean> = {};
      if (emotion !== "neutral") extraParams.emotion = emotion;
      if (stylePrompt.trim()) extraParams.voice_design_prompt = stylePrompt.trim();
      if (sentencePause > 0) extraParams.sentence_pause_sec = sentencePause;
      if (newlinePause > 0) extraParams.newline_pause_sec = newlinePause;
      extraParams.lock_default_voice = voiceLock;

      const res = await apiFetch<{ audio_url: string; duration_sec: number; filename?: string }>(
        "/api/v1/tts/generate",
        {
          method: "POST",
          body: JSON.stringify({
            model_id: activeModelId,
            voice_id: selectedVoiceId || null,
            text,
            speed,
            language: speechLang === "auto" ? null : speechLang,
            extra_params: extraParams,
          }),
        },
      );
      return res;
    },
    onSuccess: (res) => {
      setPreview({
        src: `${baseUrl}${res.audio_url}`,
        title: text.trim().slice(0, 64) || t("studioReadyTitle"),
        subtitle: `${activeVoiceLabel} · ${res.duration_sec.toFixed(1)}s`,
        autoPlay: true,
        filename: res.filename,
      });
      queryClient.invalidateQueries({ queryKey: ["generations"] });
    },
    onError: (err: Error) => {
      if (err.message.toLowerCase().includes("cancelled")) {
        toast(t("toastTtsCancelled"));
      } else {
        toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
      }
    },
    onSettled: () => {
      useTtsProgressStore.getState().clear();
    },
  });

  const cancelGenerateMutation = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const deleteGenMutation = useMutation({
    mutationFn: (id: string) => apiFetch(`/api/v1/generations/${id}`, { method: "DELETE" }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["generations"] }),
  });

  const insertTag = (tag: string) => {
    const el = textareaRef.current;
    if (!el) {
      setText((prev) => (prev.endsWith(" ") || prev.length === 0 ? `${prev}${tag} ` : `${prev} ${tag} `));
      return;
    }
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const before = text.slice(0, start);
    const after = text.slice(end);
    const prefix = before.length > 0 && !before.endsWith(" ") && !before.endsWith("\n") ? " " : "";
    const suffix = after.length > 0 && !after.startsWith(" ") && !after.startsWith("\n") ? " " : " ";
    const nextText = `${before}${prefix}${tag}${suffix}${after}`;
    setText(nextText);
    const nextCursor = before.length + prefix.length + tag.length + suffix.length;
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(nextCursor, nextCursor);
    });
  };

  const resetSettings = () => {
    setSelectedVoiceId("");
    setSpeed(1.0);
    setSentencePause(0.0);
    setNewlinePause(0.0);
    setEmotion("neutral");
    setSpeechLang("auto");
    setStylePrompt("");
    setVoiceLock(true);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
      {/* Center Pane: Text Composer + Docked Audio Player */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Quick Insert Toolbar */}
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-xs font-medium text-muted">{t("quickTags")}:</span>
            {EXPRESSION_TAGS.map((item) => {
              const isSupported =
                item.kind === "pause" ||
                !activeModel ||
                !activeDriver ||
                item.aliases.some((a) => supportedEmotionSet.has(a));
              if (isSupported) {
                return (
                  <Button
                    key={item.tag}
                    size="sm"
                    variant="secondary"
                    onPress={() => insertTag(item.tag)}
                    className="h-7 px-2.5 text-xs"
                  >
                    {t(item.key)}
                  </Button>
                );
              }
              return (
                <Tooltip key={item.tag} delay={150}>
                  <Tooltip.Trigger className="inline-flex cursor-not-allowed">
                    <Button
                      size="sm"
                      variant="secondary"
                      isDisabled
                      className="pointer-events-none h-7 px-2.5 text-xs opacity-50"
                    >
                      {t(item.key)}
                    </Button>
                  </Tooltip.Trigger>
                  <Tooltip.Content placement="bottom">
                    {t("tagUnsupportedByModel").replace("{model}", shortRepoName(activeModel.hf_repo_id))}
                  </Tooltip.Content>
                </Tooltip>
              );
            })}
          </div>
          {text.length > 0 && (
            <Button size="sm" variant="ghost" onPress={() => setText("")}>
              <Eraser className="h-3.5 w-3.5" />
              {t("clearText")}
            </Button>
          )}
        </div>

        {/* Spacious Text Editor Area */}
        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 py-5">
          {ttsModels.length === 0 && modelsQuery.isSuccess && (
            <Alert status="warning">
              <Alert.Indicator />
              <Alert.Content>
                <Alert.Title>{t("noTtsBannerTitle")}</Alert.Title>
                <Alert.Description>{t("noTtsBannerBody")}</Alert.Description>
              </Alert.Content>
              <Button size="sm" variant="primary" onPress={() => setActiveTab("models")}>
                {t("goToModelsBtn")}
              </Button>
            </Alert>
          )}

          <div className="studio-editor-shell flex min-h-[240px] flex-1 flex-col rounded-2xl border border-separator bg-surface p-5 shadow-xs">
            <TextArea
              ref={textareaRef}
              aria-label={t("studioTitle")}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={t("textPlaceholder")}
              variant="secondary"
              className="studio-editor-textarea min-h-[180px] flex-1 resize-none border-0 bg-transparent p-0 text-[15px] leading-relaxed shadow-none focus-visible:ring-0"
            />

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-separator pt-3.5">
              <Chip size="sm" variant="soft" color="default">
                {text.length} {t("charCountSuffix")}
              </Chip>

              <div className="flex items-center gap-3">
                {generateMutation.isPending && ttsProgress?.jobId && (
                  <Button
                    size="sm"
                    variant="danger-soft"
                    isPending={cancelGenerateMutation.isPending}
                    onPress={() => cancelGenerateMutation.mutate(ttsProgress.jobId)}
                  >
                    <Square className="h-3.5 w-3.5" />
                    {t("cancelGenerateBtn")}
                  </Button>
                )}
                <Button
                  variant="primary"
                  isDisabled={!activeModelId || !text.trim()}
                  isPending={generateMutation.isPending}
                  onPress={() => generateMutation.mutate()}
                >
                  {({ isPending }) => {
                    const generatingLabel = ttsProgress?.recycling
                      ? t("recyclingMemoryHint")
                      : ttsProgress?.totalChunks && ttsProgress.totalChunks > 1
                        ? t("generatingChunks")
                            .replace("{chunk}", String(ttsProgress.chunk ?? 0))
                            .replace("{total}", String(ttsProgress.totalChunks))
                        : t("generating");
                    return (
                      <>
                        {isPending ? (
                          <Spinner color="current" size="sm" />
                        ) : (
                          <Sparkles className="h-4 w-4" />
                        )}
                        {isPending ? generatingLabel : t("generateBtn")}
                      </>
                    );
                  }}
                </Button>
              </div>
            </div>
          </div>
        </div>

        {/* Docked Playback Strip */}
        <div className="shrink-0 border-t border-separator bg-surface px-6 py-3.5">
          {preview ? (
            <AudioPlayerBar
              variant="docked"
              src={preview.src}
              title={preview.title}
              subtitle={preview.subtitle}
              autoPlay={preview.autoPlay}
              downloadName={preview.filename}
            />
          ) : (
            <div className="flex items-center gap-2.5 py-1.5 text-xs text-muted">
              <AudioLines className="h-4 w-4 shrink-0" />
              <span>{t("studioEmptyPreview")}</span>
            </div>
          )}
        </div>
      </section>

      {/* Right Pane: Settings & History Tabs */}
      <aside className="flex w-full shrink-0 flex-col border-t border-separator bg-surface/50 lg:w-[360px] lg:border-t-0 lg:border-l">
        <Tabs
          selectedKey={rightTab}
          onSelectionChange={(k) => setRightTab(String(k) as "settings" | "history")}
          className="flex min-h-0 flex-1 flex-col"
        >
          <div className="shrink-0 border-b border-separator px-4 py-2.5">
            <Tabs.ListContainer>
              <Tabs.List aria-label={t("studioTitle")} className="w-full">
                <Tabs.Tab id="settings" className="flex-1">
                  {t("tabSettings")}
                  <Tabs.Indicator />
                </Tabs.Tab>
                <Tabs.Tab id="history" className="flex-1">
                  {t("tabHistory")} ({historyItems.length})
                  <Tabs.Indicator />
                </Tabs.Tab>
              </Tabs.List>
            </Tabs.ListContainer>
          </div>

          {/* Tab 1: Voice & Synthesis Controls */}
          <Tabs.Panel id="settings" className="min-h-0 flex-1 overflow-y-auto p-5">
            <div className="space-y-5">
              {/* Group 1: Model, Voice & Language */}
              <div className="space-y-4">
                {/* TTS Model Picker */}
                <Select
                  fullWidth
                  variant="secondary"
                  placeholder={t("noTtsModels")}
                  isDisabled={ttsModels.length === 0}
                  value={activeModelId || null}
                  onChange={(val) => {
                    if (val) setSelectedModelId(String(val));
                  }}
                >
                  <Label>{t("selectModel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {ttsModels.map((m) => (
                        <ListBox.Item key={m.id} id={m.id} textValue={shortRepoName(m.hf_repo_id)}>
                          <div className="flex flex-col">
                            <span className="text-sm font-medium">{shortRepoName(m.hf_repo_id)}</span>
                            <Description className="text-[11px]">{m.hf_repo_id}</Description>
                          </div>
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                {/* Voice Profile Picker */}
                <div className="flex flex-col gap-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Label>{t("selectVoice")}</Label>
                      {modelVoicesQuery.isFetching && (
                        <span className="inline-flex items-center gap-1 text-[11px] text-muted">
                          <Spinner size="sm" className="h-3 w-3" />
                          {t("loadingModelVoices")}
                        </span>
                      )}
                    </div>
                    <Button
                      size="sm"
                      variant="ghost"
                      onPress={openVoiceCloneCreator}
                      className="h-6 px-2 text-[11px] font-medium text-accent"
                    >
                      {t("cloneQuickLinkBtn")}
                    </Button>
                  </div>
                  <Select
                    fullWidth
                    aria-label={t("selectVoice")}
                    variant="secondary"
                    value={selectedVoiceId || "__default__"}
                    onChange={(val) => setSelectedVoiceId(val === "__default__" || !val ? "" : String(val))}
                  >
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        <ListBox.Item id="__default__" textValue={t("defaultVoiceOption")}>
                          {t("defaultVoiceOption")}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                        {presetVoices.length > 0 ? <Separator /> : null}
                        {presetVoices.length > 0 ? (
                          <ListBox.Section>
                            <Header>{t("modelVoicesSection")}</Header>
                            {presetVoices.map((pv) => (
                              <ListBox.Item
                                key={`preset:${pv.id}`}
                                id={`preset:${pv.id}`}
                                textValue={pv.name}
                              >
                                <div className="flex flex-col">
                                  <span className="text-sm font-medium">{pv.name}</span>
                                  {pv.description && pv.description !== pv.name ? (
                                    <Description className="text-[11px]">{pv.description}</Description>
                                  ) : null}
                                </div>
                                <ListBox.ItemIndicator />
                              </ListBox.Item>
                            ))}
                          </ListBox.Section>
                        ) : null}
                        {voices.length > 0 ? <Separator /> : null}
                        {voices.length > 0 ? (
                          <ListBox.Section>
                            <Header>{t("savedVoicesSection")}</Header>
                            {voices.map((v) => (
                              <ListBox.Item key={v.id} id={v.id} textValue={v.name}>
                                <div className="flex items-center justify-between gap-2">
                                  <span>{v.name}</span>
                                  <span className="text-[11px] uppercase text-muted">{v.language}</span>
                                </div>
                                <ListBox.ItemIndicator />
                              </ListBox.Item>
                            ))}
                          </ListBox.Section>
                        ) : null}
                      </ListBox>
                    </Select.Popover>
                  </Select>
                </div>

                {/* Spoken Language */}
                <div className="flex flex-col gap-1.5">
                  <LanguagePicker
                    label={t("speechLangLabel")}
                    value={speechLang}
                    onChange={setSpeechLang}
                    includeAuto
                  />
                  <p className="text-[11px] leading-relaxed text-muted">
                    {t("speechLangHint")}
                  </p>
                </div>
              </div>

              {/* Group 2: Pacing */}
              <div className="space-y-4 border-t border-separator pt-5">
                {/* Speed Slider */}
                <Slider
                  className="slider-compact w-full"
                  minValue={0.5}
                  maxValue={2.0}
                  step={0.05}
                  value={speed}
                  onChange={(val) => setSpeed(Array.isArray(val) ? val[0] : val)}
                >
                  <Label>{t("speedLabel")}</Label>
                  <Slider.Output className="font-mono text-sm font-medium tabular-nums text-accent">
                    {() => `${speed.toFixed(2)}x`}
                  </Slider.Output>
                  <Slider.Track>
                    <Slider.Fill />
                    <Slider.Thumb />
                  </Slider.Track>
                </Slider>

                {/* Sentence Pause Slider */}
                <Slider
                  className="slider-compact w-full"
                  minValue={0}
                  maxValue={2}
                  step={0.05}
                  value={sentencePause}
                  onChange={(val) => setSentencePause(Array.isArray(val) ? val[0] : val)}
                >
                  <Label>{t("sentencePauseLabel")}</Label>
                  <Slider.Output
                    className={`font-mono text-sm font-medium tabular-nums ${
                      sentencePause === 0 ? "text-muted" : "text-accent"
                    }`}
                  >
                    {() => (sentencePause === 0 ? t("pauseAutoValue") : `${sentencePause.toFixed(2)}s`)}
                  </Slider.Output>
                  <Slider.Track>
                    <Slider.Fill />
                    <Slider.Thumb />
                  </Slider.Track>
                </Slider>

                {/* Line Break Pause Slider */}
                <Slider
                  className="slider-compact w-full"
                  minValue={0}
                  maxValue={3}
                  step={0.1}
                  value={newlinePause}
                  onChange={(val) => setNewlinePause(Array.isArray(val) ? val[0] : val)}
                >
                  <Label>{t("newlinePauseLabel")}</Label>
                  <Slider.Output
                    className={`font-mono text-sm font-medium tabular-nums ${
                      newlinePause === 0 ? "text-muted" : "text-accent"
                    }`}
                  >
                    {() => (newlinePause === 0 ? t("pauseAutoValue") : `${newlinePause.toFixed(2)}s`)}
                  </Slider.Output>
                  <Slider.Track>
                    <Slider.Fill />
                    <Slider.Thumb />
                  </Slider.Track>
                </Slider>
              </div>

              {/* Group 3: Expression & Voice Consistency */}
              <div className="space-y-4 border-t border-separator pt-5">
                {/* Emotion / Delivery Chips */}
                <div className="flex flex-col gap-2">
                  <Label>{t("emotionLabel")}</Label>
                  <div className="flex flex-wrap gap-1.5">
                    {EMOTION_PRESETS.map((preset) => {
                      const active = emotion === preset.id;
                      return (
                        <Button
                          key={preset.id}
                          size="sm"
                          variant={active ? "primary" : "secondary"}
                          onPress={() => setEmotion(preset.id)}
                          className="h-7 px-3 text-xs"
                        >
                          {t(preset.key)}
                        </Button>
                      );
                    })}
                  </div>
                </div>

                {/* Voice Style Description */}
                <div className="flex flex-col gap-2">
                  <Label htmlFor="studio-style-prompt">{t("voiceDesignLabel")}</Label>
                  <Input
                    id="studio-style-prompt"
                    fullWidth
                    variant="secondary"
                    value={stylePrompt}
                    onChange={(e) => setStylePrompt(e.target.value)}
                    placeholder={t("voiceDesignPlaceholder")}
                  />
                </div>

                {/* Voice Consistency Lock */}
                <div className="flex flex-col gap-1.5">
                  <Switch isSelected={voiceLock} onChange={setVoiceLock}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      {t("voiceLockLabel")}
                    </Switch.Content>
                  </Switch>
                  <p className="text-[11px] leading-relaxed text-muted">
                    {t("voiceLockHint")}
                  </p>
                </div>
              </div>

              {/* Bottom Action */}
              <div className="border-t border-separator pt-4">
                <Button size="sm" variant="tertiary" fullWidth onPress={resetSettings}>
                  <RotateCcw className="h-3.5 w-3.5" />
                  {t("resetDefaults")}
                </Button>
              </div>
            </div>
          </Tabs.Panel>

          {/* Tab 2: Recent History */}
          <Tabs.Panel id="history" className="min-h-0 flex-1 overflow-y-auto p-4">
            {historyItems.length > 0 ? (
              <div className="space-y-2.5">
                {historyItems.map((item) => {
                  const fullSrc = `${baseUrl}${item.audio_url}`;
                  const isCurrent = preview?.src === fullSrc;
                  const displayText = item.text_input.replace(/\s+/g, " ").trim();
                  const cardText =
                    displayText.length > 240 ? `${displayText.slice(0, 240)}…` : displayText;
                  const previewTitle = displayText.slice(0, 120);
                  return (
                    <div
                      key={item.id}
                      className={`rounded-xl border p-3 transition-colors ${
                        isCurrent
                          ? "border-accent/50 bg-accent/5"
                          : "border-separator bg-surface hover:bg-surface-secondary/60"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          setPreview({
                            src: fullSrc,
                            title: previewTitle,
                            subtitle: `${item.duration_sec.toFixed(1)}s`,
                            autoPlay: true,
                            filename: item.filename,
                          })
                        }
                        className="block w-full overflow-hidden text-left"
                      >
                        <p className="line-clamp-2 max-h-8 overflow-hidden break-words text-xs leading-4 font-medium text-foreground">
                          {cardText}
                        </p>
                      </button>

                      <div className="mt-2.5 flex items-center justify-between gap-2">
                        <span className="text-[11px] tabular-nums text-muted">
                          {item.duration_sec.toFixed(1)}s ·{" "}
                          {new Date(item.created_at).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </span>

                        <div className="flex items-center gap-1">
                          <Button
                            isIconOnly
                            size="sm"
                            variant={isCurrent ? "primary" : "secondary"}
                            aria-label={t("play")}
                            onPress={() =>
                              setPreview({
                                src: fullSrc,
                                title: previewTitle,
                                subtitle: `${item.duration_sec.toFixed(1)}s`,
                                autoPlay: true,
                                filename: item.filename,
                              })
                            }
                            className="h-7 w-7 rounded-full"
                          >
                            <Play className="h-3 w-3" />
                          </Button>
                          <Button
                            isIconOnly
                            size="sm"
                            variant="ghost"
                            aria-label={t("downloadAudio")}
                            onPress={() =>
                              downloadEngineFile(fullSrc, item.filename).catch((err) => {
                                const message = err instanceof Error ? err.message : String(err);
                                toast.danger(t("toastErrorTitle"), {
                                  description: message,
                                  timeout: 6000,
                                });
                              })
                            }
                            className="h-7 w-7 text-muted hover:bg-surface-tertiary hover:text-foreground"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </Button>
                          <Button
                            isIconOnly
                            size="sm"
                            variant="ghost"
                            aria-label={t("deleteBtn")}
                            onPress={() => deleteGenMutation.mutate(item.id)}
                            className="h-7 w-7 text-danger"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="py-12 text-center text-xs text-muted">{t("noHistory")}</div>
            )}
          </Tabs.Panel>
        </Tabs>
      </aside>
    </div>
  );
}
