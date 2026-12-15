import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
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
  TextArea,
  toast,
} from "@heroui/react";
import {
  ArrowDown,
  ArrowUp,
  Check,
  MessageSquare,
  Pause,
  Play,
  Plus,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";

import { type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import {
  apiFetch,
  type DialogueLineInput,
  type InstalledModel,
  type ModelVoicesResponse,
  type ProductionJobProgress,
  useEngineUrlStore,
  useProductionProgressStore,
  type VoiceProfile,
} from "../../lib/api";

const DIALOGUE_SAMPLES: Record<Locale, DialogueLineInput[]> = {
  vi: [
    {
      speaker: "Người dẫn",
      text: "Xin chào các bạn! Hôm nay chúng ta có chủ đề gì?",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "Khách mời",
      text: "Chúng ta sẽ trải nghiệm tạo hội thoại ngay trên máy tính.",
      voice_id: null,
      speed: 1.0,
    },
  ],
  en: [
    {
      speaker: "Host",
      text: "Hello everyone! What topic are we exploring today?",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "Guest",
      text: "We are testing multi-speaker dialogue synthesis right on this computer.",
      voice_id: null,
      speed: 1.0,
    },
  ],
  zh: [
    {
      speaker: "主持人",
      text: "大家好！今天我们来聊什么话题？",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "嘉宾",
      text: "我们正在本地电脑上体验多人对话语音合成。",
      voice_id: null,
      speed: 1.0,
    },
  ],
  ja: [
    {
      speaker: "ホスト",
      text: "皆さんこんにちは！今日はどんなテーマをお話ししましょうか？",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "ゲスト",
      text: "このパソコン上でローカルのマルチスピーカー対話合成を試しています。",
      voice_id: null,
      speed: 1.0,
    },
  ],
  ko: [
    {
      speaker: "진행자",
      text: "안녕하세요 여러분! 오늘은 어떤 주제로 이야기해 볼까요?",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "게스트",
      text: "내 컴퓨터에서 바로 다중 화자 대화 음성 합성을 테스트해 보고 있습니다.",
      voice_id: null,
      speed: 1.0,
    },
  ],
  es: [
    {
      speaker: "Presentador",
      text: "¡Hola a todos! ¿Qué tema exploraremos hoy?",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "Invitado",
      text: "Estamos probando síntesis de diálogo con múltiples voces en este equipo.",
      voice_id: null,
      speed: 1.0,
    },
  ],
  fr: [
    {
      speaker: "Animateur",
      text: "Bonjour à tous ! Quel sujet explorons-nous aujourd'hui ?",
      voice_id: null,
      speed: 1.0,
    },
    {
      speaker: "Invité",
      text: "Nous testons la synthèse de dialogue multi-locuteurs directement sur cet ordinateur.",
      voice_id: null,
      speed: 1.0,
    },
  ],
};

function matchesSampleLines(
  current: DialogueLineInput[],
  sample: DialogueLineInput[],
): boolean {
  return (
    current.length === sample.length &&
    current.every((line, idx) => line.speaker === sample[idx].speaker && line.text === sample[idx].text)
  );
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

export function DialoguePage() {
  const { locale, t } = useT();
  const selectedModelId = useNavStore((s) => s.selectedTtsModelId);
  const setSelectedModelId = useNavStore((s) => s.setSelectedTtsModelId);
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const dialogueProgress = useProductionProgressStore((s) => s.active.dialogue_render);

  const [lines, setLines] = useState<DialogueLineInput[]>(() =>
    DIALOGUE_SAMPLES[locale].map((item) => ({ ...item })),
  );
  const [defaultVoiceId, setDefaultVoiceId] = useState("");
  const [pauseBetweenSec, setPauseBetweenSec] = useState(0.35);
  const [normalizeLufs, setNormalizeLufs] = useState(true);
  const [outputFormat, setOutputFormat] = useState<"wav" | "mp3" | "flac">("wav");
  const [dialogueResult, setDialogueResult] = useState<{
    audio_url: string;
    duration_sec: number;
  } | null>(null);
  const [previewingLineIdx, setPreviewingLineIdx] = useState<number | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    const target = DIALOGUE_SAMPLES[locale];
    setLines((prev) =>
      Object.values(DIALOGUE_SAMPLES).some((sample) => matchesSampleLines(prev, sample))
        ? target.map((item, idx) => ({
            ...item,
            voice_id: prev[idx]?.voice_id ?? item.voice_id,
            speed: prev[idx]?.speed ?? item.speed,
          }))
        : prev,
    );
  }, [locale]);

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });
  const voicesQuery = useQuery({
    queryKey: ["voices"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices"),
  });

  const ttsModels = (modelsQuery.data?.models ?? []).filter((m) => m.task_type === "tts");
  const activeModel =
    ttsModels.find((m) => m.id === selectedModelId) ??
    ttsModels.find((m) => m.loaded) ??
    ttsModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";

  const modelVoicesQuery = useQuery({
    queryKey: ["model-voices", activeModelId],
    queryFn: () => apiFetch<ModelVoicesResponse>(`/api/v1/models/${activeModelId}/voices`),
    enabled: Boolean(activeModelId),
  });
  const presetVoices = modelVoicesQuery.data?.voices ?? [];
  const voices = voicesQuery.data?.voices ?? [];

  useEffect(() => {
    if (!defaultVoiceId.startsWith("preset:")) return;
    const rawId = defaultVoiceId.slice("preset:".length);
    if (modelVoicesQuery.isSuccess && !presetVoices.some((pv) => pv.id === rawId)) {
      setDefaultVoiceId("");
    }
  }, [activeModelId, defaultVoiceId, modelVoicesQuery.isSuccess, presetVoices]);

  const cancelJobMut = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const previewLineMut = useMutation({
    mutationFn: async ({ idx, line }: { idx: number; line: DialogueLineInput }) => {
      if (!activeModelId) throw new Error(t("noTtsModels"));
      setPreviewingLineIdx(idx);
      return apiFetch<{ audio_url: string }>("/api/v1/tts/generate", {
        method: "POST",
        body: JSON.stringify({
          model_id: activeModelId,
          voice_id: line.voice_id || defaultVoiceId || null,
          text: line.text.trim(),
          speed: line.speed ?? 1.0,
        }),
      });
    },
    onSuccess: (res) => {
      const audio = previewAudioRef.current;
      if (audio) {
        audio.src = `${baseUrl}${res.audio_url}`;
        audio.play().catch(() => {});
      }
    },
    onError: (err: Error) => {
      setPreviewingLineIdx(null);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const dialogueMut = useMutation({
    mutationFn: () => {
      const activeLines = lines
        .filter((l) => l.text.trim().length > 0)
        .map((l) => ({ ...l, voice_id: l.voice_id || defaultVoiceId || null }));
      return apiFetch<{ audio_url: string; duration_sec: number }>("/api/v1/tts/dialogue", {
        method: "POST",
        body: JSON.stringify({
          lines: activeLines,
          default_model_id: activeModelId || null,
          pause_between_sec: pauseBetweenSec,
          normalize_lufs: normalizeLufs ? -16.0 : null,
          output_format: outputFormat,
        }),
      });
    },
    onSuccess: (res) => {
      setDialogueResult(res);
      toast.success(t("toastExportReady"));
    },
    onError: (err: Error) => {
      if (err.message.toLowerCase().includes("cancelled")) {
        toast(t("toastProdCancelled"));
      } else {
        toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
      }
    },
    onSettled: () => {
      useProductionProgressStore.getState().clearJob("dialogue_render");
    },
  });

  const moveLine = (fromIdx: number, delta: -1 | 1) => {
    const toIdx = fromIdx + delta;
    if (toIdx < 0 || toIdx >= lines.length) return;
    const next = [...lines];
    const [moved] = next.splice(fromIdx, 1);
    next.splice(toIdx, 0, moved);
    setLines(next);
  };

  const formatPendingLabel = (prog?: ProductionJobProgress) => {
    if (prog?.stage === "finalizing") return t("prodFinalizing");
    if (prog?.totalChunks && prog.totalChunks > 0) {
      return t("prodProcessingChunks")
        .replace("{chunk}", String(prog.chunk ?? 0))
        .replace("{total}", String(prog.totalChunks));
    }
    return t("generating");
  };

  const totalChars = lines.reduce((acc, item) => acc + item.text.trim().length, 0);
  const hasRenderableLines = lines.some((l) => l.text.trim().length > 0);

  const defaultVoiceName = (() => {
    if (!defaultVoiceId) return null;
    if (defaultVoiceId.startsWith("preset:")) {
      const rawId = defaultVoiceId.slice("preset:".length);
      return presetVoices.find((pv) => pv.id === rawId)?.name ?? null;
    }
    return voices.find((v) => v.id === defaultVoiceId)?.name ?? null;
  })();

  const inheritVoiceLabel = defaultVoiceName
    ? t("abChapterVoiceInheritNamed").replace("{voice}", defaultVoiceName)
    : t("abChapterVoiceInherit");

  const customVoiceLineCount = lines.filter((l) => Boolean(l.voice_id)).length;

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
      <audio
        ref={previewAudioRef}
        onEnded={() => setPreviewingLineIdx(null)}
        onPause={() => setPreviewingLineIdx(null)}
        className="hidden"
      />

      {/* Left Pane: Dialogue Script Workbench + Output Player */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2">
          <Button
            variant="secondary"
            onPress={() =>
              setLines([
                ...lines,
                {
                  speaker: `${t("speakerPlaceholder")} ${lines.length + 1}`,
                  text: "",
                  voice_id: null,
                  speed: 1.0,
                },
              ])
            }
          >
            <Plus className="h-4 w-4" />
            {t("addLineBtn")}
          </Button>

          <div className="flex items-center gap-2 text-xs text-muted tabular-nums">
            <Chip size="sm" variant="soft" color="default">
              {t("dialogueTurnsCount").replace("{count}", String(lines.length))}
            </Chip>
            <span>
              {totalChars} {t("charCountSuffix")}
            </span>
          </div>
        </div>

        <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-6 py-4">
          {lines.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-separator p-8 text-center text-sm text-muted">
              <MessageSquare className="mb-2 h-8 w-8 opacity-40" />
              <p className="max-w-sm">{t("dialogueEmptyHint")}</p>
            </div>
          ) : (
            lines.map((line, idx) => {
              const isPlayingThis = previewingLineIdx === idx;
              return (
                <div
                  key={idx}
                  className="space-y-2.5 rounded-xl border border-separator bg-surface p-3.5"
                >
                  <div className="grid grid-cols-1 items-center gap-2 md:grid-cols-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <Chip size="sm" variant="soft" color="accent" className="shrink-0 font-mono">
                        #{idx + 1}
                      </Chip>

                      <Input
                        fullWidth
                        variant="primary"
                        aria-label={t("speakerPlaceholder")}
                        placeholder={t("speakerPlaceholder")}
                        value={line.speaker}
                        onChange={(e) => {
                          const next = [...lines];
                          next[idx] = { ...line, speaker: e.target.value };
                          setLines(next);
                        }}
                        className="min-w-0 flex-1"
                      />
                    </div>

                    <div className="flex min-w-0 items-center gap-2">
                      <Select
                        className="min-w-0 flex-1"
                      variant="primary"
                      aria-label={t("selectVoice")}
                      value={line.voice_id ?? "__default__"}
                      onChange={(val) => {
                        const next = [...lines];
                        next[idx] = {
                          ...line,
                          voice_id: val === "__default__" || !val ? null : String(val),
                        };
                        setLines(next);
                      }}
                    >
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="__default__" textValue={inheritVoiceLabel}>
                            {inheritVoiceLabel}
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
                                  {pv.name}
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
                                  {v.name}
                                  <ListBox.ItemIndicator />
                                </ListBox.Item>
                              ))}
                            </ListBox.Section>
                          ) : null}
                        </ListBox>
                      </Select.Popover>
                    </Select>

                      <div className="flex shrink-0 items-center gap-1">
                      <Button
                        isIconOnly
                        variant="secondary"
                        aria-label={t("dialoguePreviewLine")}
                        isDisabled={!activeModelId || !line.text.trim()}
                        isPending={previewLineMut.isPending && isPlayingThis}
                        onPress={() => {
                          if (
                            isPlayingThis &&
                            previewAudioRef.current &&
                            !previewAudioRef.current.paused
                          ) {
                            previewAudioRef.current.pause();
                            setPreviewingLineIdx(null);
                            return;
                          }
                          previewLineMut.mutate({ idx, line });
                        }}
                      >
                        {isPlayingThis && !previewLineMut.isPending ? (
                          <Pause className="h-4 w-4" />
                        ) : (
                          <Play className="h-4 w-4" />
                        )}
                      </Button>
                      <Button
                        isIconOnly
                        variant="ghost"
                        aria-label={t("abMoveUp")}
                        isDisabled={idx === 0}
                        onPress={() => moveLine(idx, -1)}
                        className="text-muted"
                      >
                        <ArrowUp className="h-4 w-4" />
                      </Button>
                      <Button
                        isIconOnly
                        variant="ghost"
                        aria-label={t("abMoveDown")}
                        isDisabled={idx === lines.length - 1}
                        onPress={() => moveLine(idx, 1)}
                        className="text-muted"
                      >
                        <ArrowDown className="h-4 w-4" />
                      </Button>
                      <Button
                        isIconOnly
                        variant="ghost"
                        aria-label={t("deleteBtn")}
                        onPress={() => setLines(lines.filter((_, i) => i !== idx))}
                        className="text-danger"
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                    </div>
                  </div>

                  <TextArea
                    rows={2}
                    fullWidth
                    variant="primary"
                    aria-label={t("linePlaceholder")}
                    placeholder={t("linePlaceholder")}
                    value={line.text}
                    onChange={(e) => {
                      const next = [...lines];
                      next[idx] = { ...line, text: e.target.value };
                      setLines(next);
                    }}
                  />
                  <div className="flex justify-end text-[11px] text-muted tabular-nums">
                    {line.text.trim().length} {t("charCountSuffix")}
                  </div>
                </div>
              );
            })
          )}
        </div>

        {dialogueResult && (
          <div className="shrink-0 border-t border-separator bg-surface/70 px-6 py-3">
            <AudioPlayerBar
              variant="docked"
              src={`${baseUrl}${dialogueResult.audio_url}`}
              title={t("navDialogue")}
              subtitle={`${dialogueResult.duration_sec.toFixed(1)}s`}
              downloadName={`dialogue.${outputFormat}`}
            />
          </div>
        )}
      </section>

      {/* Right Pane: Dialogue Configuration & Export */}
      <aside className="flex w-full shrink-0 flex-col border-t border-separator bg-surface/50 lg:w-[360px] lg:border-t-0 lg:border-l">
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="space-y-5">
            <div>
              <h1 className="text-base font-semibold tracking-tight">{t("dialogueTitle")}</h1>
              <p className="mt-1 text-xs leading-relaxed text-muted">{t("dialogueSubtitle")}</p>
            </div>

            {/* Group 1: Model */}
            <div className="space-y-4 border-t border-separator pt-4">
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

              <Select
                fullWidth
                variant="secondary"
                value={defaultVoiceId || "__default__"}
                onChange={(val) =>
                  setDefaultVoiceId(val === "__default__" || !val ? "" : String(val))
                }
              >
                <Label>{t("selectVoice")}</Label>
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
                            {pv.name}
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
                            {v.name}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                        ))}
                      </ListBox.Section>
                    ) : null}
                  </ListBox>
                </Select.Popover>
              </Select>

              {lines.length > 0 &&
                (customVoiceLineCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setLines((prev) => prev.map((l) => ({ ...l, voice_id: null })));
                      toast.success(
                        t("dialogueAppliedVoiceAllToast").replace("{count}", String(lines.length)),
                      );
                    }}
                  >
                    {t("dialogueApplyVoiceAllBtn").replace(
                      "{count}",
                      String(customVoiceLineCount),
                    )}
                  </Button>
                ) : (
                  <div className="flex items-center gap-1.5 text-[11px] text-muted">
                    <Check className="h-3.5 w-3.5 shrink-0 text-success" />
                    <span>
                      {t("dialogueAllLinesFollowDefault").replace("{count}", String(lines.length))}
                    </span>
                  </div>
                ))}
            </div>

            {/* Group 2: Pacing */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Slider
                className="slider-compact w-full"
                minValue={0}
                maxValue={3}
                step={0.05}
                value={pauseBetweenSec}
                onChange={(val) => setPauseBetweenSec(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("dialoguePauseBetweenLabel")}</Label>
                <Slider.Output className="font-mono text-sm font-medium tabular-nums text-accent">
                  {() => `${pauseBetweenSec.toFixed(2)}s`}
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>
            </div>

            {/* Group 3: Output Format & Normalization */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Select
                fullWidth
                variant="secondary"
                value={outputFormat}
                onChange={(val) => setOutputFormat((val as "wav" | "mp3" | "flac") || "wav")}
              >
                <Label>{t("formatLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id="wav" textValue="WAV">
                      WAV
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="mp3" textValue="MP3">
                      MP3
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="flac" textValue="FLAC">
                      FLAC
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                  </ListBox>
                </Select.Popover>
              </Select>

              <Switch isSelected={normalizeLufs} onChange={setNormalizeLufs}>
                <Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                  {t("lufsLabel")}
                </Switch.Content>
              </Switch>
            </div>
          </div>
        </div>

        {/* Sticky Export Footer */}
        <div className="shrink-0 space-y-2.5 border-t border-separator bg-surface p-4">
          {dialogueMut.isPending && dialogueProgress && (
            <div className="space-y-1">
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-tertiary">
                <div
                  className="h-full rounded-full bg-accent transition-all duration-300"
                  style={{
                    width: `${Math.max(4, Math.min(100, Math.round(dialogueProgress.progress * 100)))}%`,
                  }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-muted tabular-nums">
                <span>{formatPendingLabel(dialogueProgress)}</span>
                <span>{Math.round(dialogueProgress.progress * 100)}%</span>
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            {dialogueMut.isPending && dialogueProgress?.jobId && (
              <Button
                variant="danger-soft"
                isPending={cancelJobMut.isPending}
                onPress={() => cancelJobMut.mutate(dialogueProgress.jobId)}
              >
                <Square className="h-3.5 w-3.5" />
                {t("cancelGenerateBtn")}
              </Button>
            )}
            <Button
              variant="primary"
              fullWidth
              isDisabled={!activeModelId || !hasRenderableLines}
              isPending={dialogueMut.isPending}
              onPress={() => dialogueMut.mutate()}
            >
              {({ isPending }) => (
                <>
                  {isPending ? (
                    <Spinner color="current" size="sm" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  {isPending ? formatPendingLabel(dialogueProgress) : t("renderDialogueBtn")}
                </>
              )}
            </Button>
          </div>
        </div>
      </aside>
    </div>
  );
}
