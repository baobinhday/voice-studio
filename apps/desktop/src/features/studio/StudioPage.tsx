// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Chip,
  Description,
  Input,
  Label,
  ListBox,
  Popover,
  Select,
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
  ChevronDown,
  Download,
  Eraser,
  Info,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";

import { type DictKey, type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { LanguagePicker } from "../../components/LanguagePicker";
import { VoiceProfilePicker } from "../../components/voice/VoiceProfilePicker";
import { pickReferenceVoiceId } from "../../components/voice/voiceProfileUtils";
import {
  apiFetch,
  downloadEngineFile,
  type GenerationItem,
  type InstalledModel,
  type ModelVoicesResponse,
  sortInstalledModels,
  useEngineUrlStore,
  useModelLoadStore,
  useTtsProgressStore,
  type VoiceProfile,
} from "../../lib/api";

const PAUSE_TAGS = [
  { key: "tagPauseShort", tag: "[pause 0.5s]" },
  { key: "tagPauseLong", tag: "[pause 1.0s]" },
] as const;

const TAG_LABEL_KEY_MAP: Record<string, DictKey> = {
  "[laugh]": "tagLaugh",
  "[chuckle]": "tagChuckle",
  "[gasp]": "tagGasp",
  "[cough]": "tagCough",
  "[sigh]": "tagSigh",
  "[groan]": "tagGroan",
  "[sniff]": "tagSniff",
  "[shush]": "tagShush",
  "[clear throat]": "tagClearThroat",
  "[angry]": "tagDeliveryAngry",
  "[crying]": "tagDeliveryCrying",
  "[dramatic]": "tagDeliveryDramatic",
  "[fear]": "tagDeliveryFear",
  "[happy]": "tagDeliveryHappy",
  "[narration]": "tagDeliveryNarration",
  "[sarcastic]": "tagDeliverySarcastic",
  "[surprised]": "tagDeliverySurprised",
  "[whispering]": "tagDeliveryWhispering",
  "[advertisement]": "tagDeliveryAdvertisement",
};

function formatTagLabel(tag: string, t: (k: DictKey) => string): string {
  const key = TAG_LABEL_KEY_MAP[tag];
  if (key) return t(key);
  return tag.replace(/^\[|\]$/g, "");
}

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
  const optimisticLoadModelIdRef = useRef<string | null>(null);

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

  const voicesQuery = useQuery({
    queryKey: ["voices", "cloned"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices?type=cloned"),
  });

  const historyQuery = useQuery({
    queryKey: ["generations"],
    queryFn: () => apiFetch<{ generations: GenerationItem[] }>("/api/v1/generations"),
  });

  const ttsModels = sortInstalledModels(
    (modelsQuery.data?.models ?? []).filter((m) => m.task_type === "tts"),
  );
  const activeModel =
    ttsModels.find((m) => m.id === selectedModelId) ??
    ttsModels.find((m) => m.loaded) ??
    ttsModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";
  const activeModelLoad = useModelLoadStore((s) =>
    activeModelId ? s.active[activeModelId] : undefined,
  );
  const supportedSounds = activeModel?.supported_tags?.sounds ?? [];
  const supportedDelivery = activeModel?.supported_tags?.delivery ?? [];

  const modelVoicesQuery = useQuery({
    queryKey: ["model-voices", activeModelId],
    queryFn: () => apiFetch<ModelVoicesResponse>(`/api/v1/models/${activeModelId}/voices`),
    enabled: Boolean(activeModelId),
  });

  const presetVoices = modelVoicesQuery.data?.voices ?? [];
  const voices = voicesQuery.data?.voices ?? [];
  const requiresReferenceVoice =
    Boolean(activeModel?.requires_reference_audio) && presetVoices.length === 0;

  useEffect(() => {
    if (!selectedVoiceId.startsWith("preset:")) return;
    const rawId = selectedVoiceId.slice("preset:".length);
    if (modelVoicesQuery.isSuccess && !presetVoices.some((pv) => pv.id === rawId)) {
      setSelectedVoiceId("");
    }
  }, [activeModelId, modelVoicesQuery.isSuccess, presetVoices, selectedVoiceId]);

  useEffect(() => {
    if (!requiresReferenceVoice || modelVoicesQuery.isFetching || voicesQuery.isFetching) return;
    const hasValidClone = voices.some((v) => v.id === selectedVoiceId);
    if (hasValidClone) return;
    if (voices.length > 0) {
      setSelectedVoiceId(pickReferenceVoiceId(voices, activeModel));
    } else if (selectedVoiceId !== "") {
      setSelectedVoiceId("");
    }
  }, [
    activeModel?.default_voice,
    modelVoicesQuery.isFetching,
    requiresReferenceVoice,
    selectedVoiceId,
    voices,
    voicesQuery.isFetching,
  ]);

  const activePreset = selectedVoiceId.startsWith("preset:")
    ? presetVoices.find((pv) => `preset:${pv.id}` === selectedVoiceId) ?? null
    : null;
  const activeVoice = voices.find((v) => v.id === selectedVoiceId) ?? null;
  const tagSyntax = activeModel?.supported_tags?.syntax ?? "";
  const isOmniVoiceModel = Boolean(
    activeModel &&
      (activeModel.driver_id === "omnivoice" ||
        (activeModel.driver_id === "mlx-audio" && /omnivoice/i.test(activeModel.hf_repo_id))),
  );
  const isVoxCpmModel = Boolean(
    activeModel &&
      (activeModel.driver_id === "voxcpm" ||
        (activeModel.driver_id === "mlx-audio" && /voxcpm/i.test(activeModel.hf_repo_id))),
  );
  const isQwen3Model = Boolean(
    activeModel &&
      (activeModel.driver_id === "qwen3-tts" || /qwen3-tts/i.test(activeModel.hf_repo_id)),
  );
  const isClonedVoiceSelected = Boolean(activeVoice);
  const supportsEmotionPresets =
    (tagSyntax === "instruct" || tagSyntax === "angle_and_instruct") &&
    !(isQwen3Model && isClonedVoiceSelected);
  const supportsStylePrompt =
    supportsEmotionPresets || isVoxCpmModel || (isOmniVoiceModel && !isClonedVoiceSelected);
  const showExpressionGroup =
    supportsEmotionPresets || supportsStylePrompt || !requiresReferenceVoice;
  const activeVoiceLabel =
    activePreset?.name ??
    activeVoice?.name ??
    (requiresReferenceVoice ? t("selectClonedVoicePlaceholder") : t("defaultVoiceOption"));
  const historyItems = historyQuery.data?.generations ?? [];

  const generateMutation = useMutation({
    onMutate: () => {
      if (activeModel && !activeModel.loaded) {
        optimisticLoadModelIdRef.current = activeModel.id;
        useModelLoadStore.getState().setLoading(activeModel.id, {
          jobId: "pending",
          modelId: activeModel.id,
          repoId: activeModel.hf_repo_id,
          stage: "loading",
        });
      } else {
        optimisticLoadModelIdRef.current = null;
      }
    },
    mutationFn: async () => {
      const extraParams: Record<string, string | number | boolean> = {};
      if (supportsEmotionPresets && emotion !== "neutral") extraParams.emotion = emotion;
      if (supportsStylePrompt && stylePrompt.trim()) {
        extraParams.voice_design_prompt = stylePrompt.trim();
      }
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
      const optId = optimisticLoadModelIdRef.current;
      optimisticLoadModelIdRef.current = null;
      if (optId && useModelLoadStore.getState().active[optId]?.jobId === "pending") {
        useModelLoadStore.getState().clearLoading(optId);
      }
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
    <div className="flex min-h-0 flex-1 flex-col max-lg:overflow-y-auto lg:flex-row">
      {/* Center Pane: Text Composer + Docked Audio Player */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col max-lg:flex-none">
        {/* Quick Insert Toolbar */}
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2 lg:h-14 lg:flex-nowrap lg:py-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-xs font-medium text-muted">{t("quickTags")}:</span>
            {PAUSE_TAGS.map((item) => (
              <Button
                key={item.tag}
                size="sm"
                variant="secondary"
                onPress={() => insertTag(item.tag)}
                className="h-7 px-2.5 text-xs"
              >
                {t(item.key)}
              </Button>
            ))}

            {supportedSounds.length > 0 && supportedSounds.length <= 3 ? (
              supportedSounds.map((tag) => (
                <Tooltip key={tag} delay={200}>
                  <Tooltip.Trigger>
                    <Button
                      size="sm"
                      variant="secondary"
                      onPress={() => insertTag(tag)}
                      className="h-7 px-2.5 text-xs"
                    >
                      {formatTagLabel(tag, t)}
                    </Button>
                  </Tooltip.Trigger>
                  <Tooltip.Content placement="bottom" className="font-mono text-[11px]">
                    {tag}
                  </Tooltip.Content>
                </Tooltip>
              ))
            ) : supportedSounds.length > 3 ? (
              <Popover>
                <Popover.Trigger className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-lg bg-surface-secondary px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-surface-secondary/80">
                  <span>
                    {t("tagGroupSounds")} ({supportedSounds.length})
                  </span>
                  <ChevronDown className="h-3 w-3 text-muted" />
                </Popover.Trigger>
                <Popover.Content placement="bottom start" offset={6} className="w-[300px] max-w-[calc(100vw-2rem)]">
                  <Popover.Dialog className="space-y-2 p-3">
                    <Popover.Heading className="text-xs font-semibold text-muted">
                      {t("tagGroupSounds")}
                    </Popover.Heading>
                    <div className="flex flex-wrap gap-1.5">
                      {supportedSounds.map((tag) => (
                        <Tooltip key={tag} delay={200}>
                          <Tooltip.Trigger>
                            <Button
                              size="sm"
                              variant="secondary"
                              onPress={() => insertTag(tag)}
                              className="h-7 px-2.5 text-xs"
                            >
                              {formatTagLabel(tag, t)}
                            </Button>
                          </Tooltip.Trigger>
                          <Tooltip.Content placement="bottom" className="font-mono text-[11px]">
                            {tag}
                          </Tooltip.Content>
                        </Tooltip>
                      ))}
                    </div>
                  </Popover.Dialog>
                </Popover.Content>
              </Popover>
            ) : null}

            {supportedDelivery.length > 0 && (
              <Popover>
                <Popover.Trigger className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-lg bg-surface-secondary px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-surface-secondary/80">
                  <span>
                    {t("tagGroupDelivery")} ({supportedDelivery.length})
                  </span>
                  <ChevronDown className="h-3 w-3 text-muted" />
                </Popover.Trigger>
                <Popover.Content placement="bottom start" offset={6} className="w-[320px] max-w-[calc(100vw-2rem)]">
                  <Popover.Dialog className="space-y-2 p-3">
                    <Popover.Heading className="text-xs font-semibold text-muted">
                      {t("tagGroupDelivery")}
                    </Popover.Heading>
                    <div className="flex flex-wrap gap-1.5">
                      {supportedDelivery.map((tag) => (
                        <Tooltip key={tag} delay={200}>
                          <Tooltip.Trigger>
                            <Button
                              size="sm"
                              variant="secondary"
                              onPress={() => insertTag(tag)}
                              className="h-7 px-2.5 text-xs"
                            >
                              {formatTagLabel(tag, t)}
                            </Button>
                          </Tooltip.Trigger>
                          <Tooltip.Content placement="bottom" className="font-mono text-[11px]">
                            {tag}
                          </Tooltip.Content>
                        </Tooltip>
                      ))}
                    </div>
                  </Popover.Dialog>
                </Popover.Content>
              </Popover>
            )}

            {activeModel && supportedSounds.length === 0 && supportedDelivery.length === 0 && (
              <Tooltip delay={150}>
                <Tooltip.Trigger className="inline-flex h-7 items-center gap-1 rounded-lg px-2 text-xs text-muted hover:text-foreground">
                  <Info className="h-3.5 w-3.5" />
                </Tooltip.Trigger>
                <Tooltip.Content placement="bottom">
                  {t("tagPauseOnlyHint")}
                </Tooltip.Content>
              </Tooltip>
            )}
          </div>
          {text.length > 0 && (
            <Button size="sm" variant="ghost" onPress={() => setText("")} className="h-7 shrink-0 px-2.5 text-xs">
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

          <div className="studio-editor-shell flex min-h-[240px] flex-1 flex-col rounded-2xl bg-surface p-5">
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
                  isDisabled={!activeModelId || !text.trim() || (requiresReferenceVoice && !activeVoice)}
                  isPending={generateMutation.isPending}
                  onPress={() => generateMutation.mutate()}
                >
                  {({ isPending }) => {
                    const isProvisioningModel =
                      activeModelLoad?.stage === "provisioning" ||
                      ttsProgress?.stage === "provisioning";
                    const isLoadingModel =
                      Boolean(activeModelLoad) || ttsProgress?.stage === "loading";
                    const generatingLabel = isProvisioningModel
                      ? t("modelsProvisioningEnv")
                      : isLoadingModel
                        ? t("modelsLoadingWeights")
                        : ttsProgress?.recycling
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
          <div className="flex h-14 shrink-0 items-center border-b border-separator px-4">
            <Tabs.ListContainer className="w-full">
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
                            <div className="flex items-center gap-1.5">
                              <span className="text-sm font-medium">{shortRepoName(m.hf_repo_id)}</span>
                              {m.native_supported && (
                                <Chip size="sm" variant="soft" color="success" className="h-4 px-1.5 text-[10px]">
                                  {t("modelsNativeBadge")}
                                </Chip>
                              )}
                            </div>
                            <Description className="text-[11px]">{m.hf_repo_id}</Description>
                          </div>
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                {/* Voice Profile Picker */}
                <VoiceProfilePicker
                  variant="card"
                  label={t("selectVoice")}
                  headerAction={
                    <Button
                      size="sm"
                      variant="ghost"
                      onPress={openVoiceCloneCreator}
                      className="h-6 px-2 text-[11px] font-medium text-accent"
                    >
                      {t("cloneQuickLinkBtn")}
                    </Button>
                  }
                  value={selectedVoiceId}
                  onChange={setSelectedVoiceId}
                  allowDefaultOption={!requiresReferenceVoice}
                  modelId={activeModelId}
                  presetVoices={presetVoices}
                  savedVoices={voices}
                  isLoadingVoices={modelVoicesQuery.isFetching}
                />
                {requiresReferenceVoice && !activeVoice && (
                  <div className="space-y-2 rounded-xl border border-warning/40 bg-warning/10 p-3">
                    <p className="text-[11px] leading-relaxed text-foreground">
                      {t("voiceCloneRequiredHint")}
                    </p>
                    <Button
                      size="sm"
                      variant="secondary"
                      fullWidth
                      onPress={openVoiceCloneCreator}
                    >
                      {t("addVoiceBtn")}
                    </Button>
                  </div>
                )}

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
              {showExpressionGroup && (
                <div className="space-y-4 border-t border-separator pt-5">
                  {/* Emotion / Delivery Chips */}
                  {supportsEmotionPresets && (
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
                  )}

                  {/* Voice Style Description */}
                  {supportsStylePrompt && (
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="studio-style-prompt">{t("voiceDesignLabel")}</Label>
                      <Input
                        id="studio-style-prompt"
                        fullWidth
                        variant="secondary"
                        value={stylePrompt}
                        onChange={(e) => setStylePrompt(e.target.value)}
                        placeholder={
                          isOmniVoiceModel
                            ? t("voiceDesignPlaceholderOmni")
                            : t("voiceDesignPlaceholder")
                        }
                      />
                      {isOmniVoiceModel && (
                        <p className="text-[11px] leading-relaxed text-muted">
                          {t("voiceDesignHintOmni")}
                        </p>
                      )}
                    </div>
                  )}

                  {/* Voice Consistency Lock */}
                  {!requiresReferenceVoice && (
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
                  )}
                </div>
              )}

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
