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
  BookOpen,
  Check,
  Download,
  ImagePlus,
  Pause,
  Play,
  Plus,
  Sparkles,
  Square,
  Trash2,
  Upload,
  X,
} from "lucide-react";

import { type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import {
  apiFetch,
  type AudiobookChapterInput,
  downloadEngineFile,
  importAudiobookFile,
  type InstalledModel,
  type ModelVoicesResponse,
  type ProductionJobProgress,
  useEngineUrlStore,
  useProductionProgressStore,
  type VoiceProfile,
} from "../../lib/api";

interface AudiobookSampleSet {
  bookTitle: string;
  chapters: AudiobookChapterInput[];
  chapterPrefix: string;
}

const AUDIOBOOK_SAMPLES: Record<Locale, AudiobookSampleSet> = {
  vi: {
    bookTitle: "Sách nói mẫu Voice Studio",
    chapters: [
      {
        title: "Chương 1: Mở đầu",
        text: "Ngày xửa ngày xưa trong một phòng thu nhỏ yên tĩnh.",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "Chương 2: Tiếp nối",
        text: "Mọi giọng đọc đều được tổng hợp tự nhiên ngay tại chỗ.",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "Chương",
  },
  en: {
    bookTitle: "Voice Studio Demo Book",
    chapters: [
      {
        title: "Chapter 1: Introduction",
        text: "Once upon a time in a quiet little voice studio.",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "Chapter 2: Continuation",
        text: "Every voice is synthesized naturally right on your machine.",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "Chapter",
  },
  zh: {
    bookTitle: "Voice Studio 有声书示例",
    chapters: [
      {
        title: "第 1 章：序章",
        text: "从前，在一个安静而精致的小小声音工坊里。",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "第 2 章：启程",
        text: "每一段声音都在本地设备上自然流畅地合成。",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "章",
  },
  ja: {
    bookTitle: "Voice Studio サンプル書籍",
    chapters: [
      {
        title: "第1章：はじまり",
        text: "昔々、静かで落ち着いた小さなボイススタジオがありました。",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "第2章：つづき",
        text: "すべての音声はお使いのパソコン上で自然に合成されます。",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "チャプター",
  },
  ko: {
    bookTitle: "Voice Studio 샘플 오디오북",
    chapters: [
      {
        title: "1장: 프롤로그",
        text: "옛날 옛적 조용하고 아늑한 작은 보이스 스튜디오가 있었습니다.",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "2장: 이어지는 이야기",
        text: "모든 목소리는 내 컴퓨터에서 자연스럽게 합성됩니다.",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "챕터",
  },
  es: {
    bookTitle: "Libro de muestra Voice Studio",
    chapters: [
      {
        title: "Capítulo 1: Introducción",
        text: "Érase una vez un pequeño y tranquilo estudio de voz.",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "Capítulo 2: Continuación",
        text: "Cada voz se sintetiza de forma natural directamente en tu equipo.",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "Capítulo",
  },
  fr: {
    bookTitle: "Livre audio démo Voice Studio",
    chapters: [
      {
        title: "Chapitre 1 : Introduction",
        text: "Il était une fois un petit studio vocal calme et chaleureux.",
        voice_id: null,
        speed: 1.0,
      },
      {
        title: "Chapitre 2 : Suite",
        text: "Chaque voix est synthétisée naturellement directement sur votre machine.",
        voice_id: null,
        speed: 1.0,
      },
    ],
    chapterPrefix: "Chapitre",
  },
};

function matchesSampleChapters(
  current: AudiobookChapterInput[],
  sample: AudiobookChapterInput[],
): boolean {
  return (
    current.length === sample.length &&
    current.every((chap, idx) => chap.title === sample[idx].title && chap.text === sample[idx].text)
  );
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

export function AudiobookPage() {
  const { locale, t } = useT();
  const selectedModelId = useNavStore((s) => s.selectedTtsModelId);
  const setSelectedModelId = useNavStore((s) => s.setSelectedTtsModelId);
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const bookProgress = useProductionProgressStore((s) => s.active.audiobook_m4b);

  const initialSample = AUDIOBOOK_SAMPLES[locale];
  const [bookTitle, setBookTitle] = useState(initialSample.bookTitle);
  const [bookAuthor, setBookAuthor] = useState("Voice Studio");
  const [bookVoiceId, setBookVoiceId] = useState("");
  const [bookFormat, setBookFormat] = useState<"m4b" | "mp3">("m4b");
  const [bookSpeed, setBookSpeed] = useState(1.0);
  const [bookSentencePause, setBookSentencePause] = useState(0.3);
  const [bookNewlinePause, setBookNewlinePause] = useState(0.6);
  const [bookChapterPause, setBookChapterPause] = useState(1.5);
  const [speakChapterTitle, setSpeakChapterTitle] = useState(true);
  const [normalizeLufs, setNormalizeLufs] = useState(true);
  const [coverDataUrl, setCoverDataUrl] = useState<string | null>(null);
  const [previewingChapterIdx, setPreviewingChapterIdx] = useState<number | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const [chapters, setChapters] = useState<AudiobookChapterInput[]>(() =>
    initialSample.chapters.map((item) => ({ ...item })),
  );
  const [bookResult, setBookResult] = useState<{
    audio_url: string;
    filename: string;
    format?: string;
    duration_sec: number;
    chapters: Array<{ index: number; title: string; start_sec: number; end_sec: number }>;
  } | null>(null);

  useEffect(() => {
    const target = AUDIOBOOK_SAMPLES[locale];
    setBookTitle((prev) =>
      Object.values(AUDIOBOOK_SAMPLES).some((s) => s.bookTitle === prev) ? target.bookTitle : prev,
    );
    setChapters((prev) =>
      Object.values(AUDIOBOOK_SAMPLES).some((s) => matchesSampleChapters(prev, s.chapters))
        ? target.chapters.map((item, idx) => ({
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
    if (!bookVoiceId.startsWith("preset:")) return;
    const rawId = bookVoiceId.slice("preset:".length);
    if (modelVoicesQuery.isSuccess && !presetVoices.some((pv) => pv.id === rawId)) {
      setBookVoiceId("");
    }
  }, [activeModelId, bookVoiceId, modelVoicesQuery.isSuccess, presetVoices]);

  const cancelJobMut = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const importBookMut = useMutation({
    mutationFn: (file: File) => importAudiobookFile(file),
    onSuccess: (res) => {
      if (res.title) setBookTitle(res.title);
      if (res.author) setBookAuthor(res.author);
      setChapters(
        res.chapters.map((c) => ({
          title: c.title,
          text: c.text,
          voice_id: null,
          speed: null,
        })),
      );
      setBookResult(null);
      toast.success(
        t("abImportedToast").replace("{count}", String(res.chapters_count)),
      );
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 8000 });
    },
  });

  const previewChapterMut = useMutation({
    mutationFn: async ({ idx, chap }: { idx: number; chap: AudiobookChapterInput }) => {
      if (!activeModelId) throw new Error(t("noTtsModels"));
      setPreviewingChapterIdx(idx);
      const snippet = chap.text.trim().slice(0, 220);
      return apiFetch<{ audio_url: string }>("/api/v1/tts/generate", {
        method: "POST",
        body: JSON.stringify({
          model_id: activeModelId,
          voice_id: chap.voice_id || bookVoiceId || null,
          text: snippet,
          speed: chap.speed ?? bookSpeed,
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
      setPreviewingChapterIdx(null);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const audiobookMut = useMutation({
    mutationFn: () => {
      const activeChapters = chapters.filter((c) => c.text.trim().length > 0);
      return apiFetch<{
        audio_url: string;
        filename: string;
        format?: string;
        duration_sec: number;
        chapters: Array<{ index: number; title: string; start_sec: number; end_sec: number }>;
      }>("/api/v1/audiobook/export", {
        method: "POST",
        body: JSON.stringify({
          title: bookTitle.trim() || "Audiobook",
          author: bookAuthor.trim() || "Voice Studio",
          chapters: activeChapters,
          default_model_id: activeModelId || null,
          default_voice_id: bookVoiceId || null,
          normalize_lufs: normalizeLufs ? -16.0 : null,
          default_speed: bookSpeed,
          sentence_pause_sec: bookSentencePause,
          newline_pause_sec: bookNewlinePause,
          chapter_pause_sec: bookChapterPause,
          speak_chapter_title: speakChapterTitle,
          output_format: bookFormat,
          cover_image_base64: coverDataUrl,
        }),
      });
    },
    onSuccess: (res) => {
      setBookResult(res);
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
      useProductionProgressStore.getState().clearJob("audiobook_m4b");
    },
  });

  const handleCoverSelected = (file: File) => {
    if (file.size > 5 * 1024 * 1024) {
      toast.warning(t("toastErrorTitle"), { description: t("abCoverTooLarge"), timeout: 5000 });
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setCoverDataUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  const moveChapter = (fromIdx: number, delta: -1 | 1) => {
    const toIdx = fromIdx + delta;
    if (toIdx < 0 || toIdx >= chapters.length) return;
    const next = [...chapters];
    const [moved] = next.splice(fromIdx, 1);
    next.splice(toIdx, 0, moved);
    setChapters(next);
  };

  const formatPendingLabel = (prog?: ProductionJobProgress) => {
    if (prog?.stage === "finalizing") return t("prodFinalizing");
    if (prog?.totalChunks && prog.totalChunks > 0) {
      const base = t("prodProcessingChunks")
        .replace("{chunk}", String(prog.chunk ?? 0))
        .replace("{total}", String(prog.totalChunks));
      if (prog.subTotal && prog.subTotal > 1) {
        return `${base.replace("...", "")} · ${prog.subChunk ?? 0}/${prog.subTotal}...`;
      }
      return base;
    }
    return t("generating");
  };

  const totalBookChars = chapters.reduce((acc, ch) => acc + ch.text.trim().length, 0);
  const estBookMinutes = Math.max(1, Math.round(totalBookChars / Math.max(1, 900 * bookSpeed)));
  const hasExportableChapters = chapters.some((c) => c.text.trim().length > 0);

  const defaultVoiceName = (() => {
    if (!bookVoiceId) return null;
    if (bookVoiceId.startsWith("preset:")) {
      const rawId = bookVoiceId.slice("preset:".length);
      return presetVoices.find((pv) => pv.id === rawId)?.name ?? null;
    }
    return voices.find((v) => v.id === bookVoiceId)?.name ?? null;
  })();

  const inheritVoiceLabel = defaultVoiceName
    ? t("abChapterVoiceInheritNamed").replace("{voice}", defaultVoiceName)
    : t("abChapterVoiceInherit");

  const customVoiceChapterCount = chapters.filter((c) => Boolean(c.voice_id)).length;

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
      <audio
        ref={previewAudioRef}
        onEnded={() => setPreviewingChapterIdx(null)}
        onPause={() => setPreviewingChapterIdx(null)}
        className="hidden"
      />

      {/* Left Pane: Book Importer + Chapter Workbench + Docked Output Player */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-[var(--radius-field)] border border-separator bg-surface-secondary px-4 text-sm font-medium text-foreground transition-colors hover:bg-surface-tertiary">
              {importBookMut.isPending ? (
                <Spinner color="current" size="sm" />
              ) : (
                <Upload className="h-4 w-4" />
              )}
              <span>
                {importBookMut.isPending ? t("abImportingBook") : t("abImportBookBtn")}
              </span>
              <input
                type="file"
                accept=".epub,.txt,.md,.markdown,text/plain,application/epub+zip"
                className="hidden"
                disabled={importBookMut.isPending}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) importBookMut.mutate(file);
                  e.target.value = "";
                }}
              />
            </label>

            <Button
              variant="secondary"
              onPress={() =>
                setChapters([
                  ...chapters,
                  {
                    title: `${AUDIOBOOK_SAMPLES[locale].chapterPrefix} ${chapters.length + 1}`,
                    text: "",
                    voice_id: null,
                    speed: null,
                  },
                ])
              }
            >
              <Plus className="h-4 w-4" />
              {t("addChapterBtn")}
            </Button>
          </div>

          <Chip size="sm" variant="soft" color="default">
            {t("abEstDuration")
              .replace("{mins}", String(estBookMinutes))
              .replace("{count}", String(chapters.length))}
          </Chip>
        </div>

        <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-6 py-4">
          {chapters.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-separator p-8 text-center text-sm text-muted">
              <BookOpen className="mb-2 h-8 w-8 opacity-40" />
              <p className="max-w-sm">{t("abEmptyHint")}</p>
            </div>
          ) : (
            chapters.map((chap, idx) => {
              const isPlayingThis = previewingChapterIdx === idx;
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
                        value={chap.title}
                        onChange={(e) => {
                          const next = [...chapters];
                          next[idx] = { ...chap, title: e.target.value };
                          setChapters(next);
                        }}
                        className="min-w-0 flex-1"
                      />
                    </div>

                    <div className="flex min-w-0 items-center gap-2">
                      <Select
                        className="min-w-0 flex-1"
                      variant="primary"
                      aria-label={t("selectVoice")}
                      value={chap.voice_id ?? "__inherit__"}
                      onChange={(val) => {
                        const next = [...chapters];
                        next[idx] = {
                          ...chap,
                          voice_id: val === "__inherit__" || !val ? null : String(val),
                        };
                        setChapters(next);
                      }}
                    >
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item
                            id="__inherit__"
                            textValue={inheritVoiceLabel}
                          >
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
                        aria-label={t("abPreviewChapter")}
                        isDisabled={!activeModelId || !chap.text.trim()}
                        isPending={previewChapterMut.isPending && isPlayingThis}
                        onPress={() => {
                          if (
                            isPlayingThis &&
                            previewAudioRef.current &&
                            !previewAudioRef.current.paused
                          ) {
                            previewAudioRef.current.pause();
                            setPreviewingChapterIdx(null);
                            return;
                          }
                          previewChapterMut.mutate({ idx, chap });
                        }}
                      >
                        {isPlayingThis && !previewChapterMut.isPending ? (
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
                        onPress={() => moveChapter(idx, -1)}
                        className="text-muted"
                      >
                        <ArrowUp className="h-4 w-4" />
                      </Button>
                      <Button
                        isIconOnly
                        variant="ghost"
                        aria-label={t("abMoveDown")}
                        isDisabled={idx === chapters.length - 1}
                        onPress={() => moveChapter(idx, 1)}
                        className="text-muted"
                      >
                        <ArrowDown className="h-4 w-4" />
                      </Button>
                      <Button
                        isIconOnly
                        variant="ghost"
                        aria-label={t("deleteBtn")}
                        onPress={() => setChapters(chapters.filter((_, i) => i !== idx))}
                        className="text-danger"
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                    </div>
                  </div>

                  <TextArea
                    rows={4}
                    fullWidth
                    variant="primary"
                    value={chap.text}
                    onChange={(e) => {
                      const next = [...chapters];
                      next[idx] = { ...chap, text: e.target.value };
                      setChapters(next);
                    }}
                  />
                  <div className="flex justify-end text-[11px] text-muted tabular-nums">
                    {chap.text.trim().length} {t("charCountSuffix")}
                  </div>
                </div>
              );
            })
          )}
        </div>

        {bookResult && (
          <div className="shrink-0 space-y-2.5 border-t border-separator bg-surface/70 px-6 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex max-h-16 flex-wrap gap-1.5 overflow-y-auto">
                {bookResult.chapters.map((c) => (
                  <Chip key={c.index} size="sm" variant="soft" color="default">
                    {c.index}. {c.title} ({c.start_sec}s–{c.end_sec}s)
                  </Chip>
                ))}
              </div>
              <Button
                variant="primary"
                onPress={() =>
                  downloadEngineFile(
                    `${baseUrl}${bookResult.audio_url}`,
                    bookResult.filename,
                  ).catch((err) => {
                    const message = err instanceof Error ? err.message : String(err);
                    toast.danger(t("toastErrorTitle"), {
                      description: message,
                      timeout: 6000,
                    });
                  })
                }
              >
                <Download className="h-4 w-4" />
                {bookResult.format === "mp3" ? ".MP3" : ".M4B"}
              </Button>
            </div>
            <AudioPlayerBar
              variant="docked"
              src={`${baseUrl}${bookResult.audio_url}`}
              title={bookTitle || bookResult.filename}
              subtitle={`${bookResult.filename} · ${bookResult.duration_sec.toFixed(1)}s`}
              downloadName={bookResult.filename}
            />
          </div>
        )}
      </section>

      {/* Right Pane: Audiobook Metadata, Pacing & Export */}
      <aside className="flex w-full shrink-0 flex-col border-t border-separator bg-surface/50 lg:w-[360px] lg:border-t-0 lg:border-l">
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="space-y-5">
            <div>
              <h1 className="text-base font-semibold tracking-tight">{t("audiobookTitle")}</h1>
              <p className="mt-1 text-xs leading-relaxed text-muted">{t("audiobookSubtitle")}</p>
            </div>

            {/* Group 1: Cover Art + Title & Author */}
            <div className="flex items-start gap-3 border-t border-separator pt-4">
              <div className="relative shrink-0">
                <label className="flex h-20 w-20 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border border-dashed border-separator bg-surface-secondary/60 text-center transition-colors hover:border-accent/60">
                  {coverDataUrl ? (
                    <img
                      src={coverDataUrl}
                      alt={t("abCoverLabel")}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <>
                      <ImagePlus className="h-4 w-4 text-muted" />
                      <span className="mt-1 px-1 text-[10px] font-medium text-muted">
                        {t("abCoverLabel")}
                      </span>
                    </>
                  )}
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) handleCoverSelected(file);
                    }}
                  />
                </label>
                {coverDataUrl ? (
                  <Button
                    isIconOnly
                    size="sm"
                    variant="secondary"
                    aria-label={t("abCoverRemove")}
                    onPress={() => setCoverDataUrl(null)}
                    className="absolute -top-2 -right-2 h-6 w-6 min-w-6 rounded-full shadow-xs"
                  >
                    <X className="h-3 w-3" />
                  </Button>
                ) : null}
              </div>

              <div className="min-w-0 flex-1 space-y-2">
                <Input
                  fullWidth
                  variant="secondary"
                  aria-label={t("bookTitlePlaceholder")}
                  placeholder={t("bookTitlePlaceholder")}
                  value={bookTitle}
                  onChange={(e) => setBookTitle(e.target.value)}
                />
                <Input
                  fullWidth
                  variant="secondary"
                  aria-label={t("bookAuthorPlaceholder")}
                  placeholder={t("bookAuthorPlaceholder")}
                  value={bookAuthor}
                  onChange={(e) => setBookAuthor(e.target.value)}
                />
              </div>
            </div>

            {/* Group 2: Model & Default Voice */}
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
                value={bookVoiceId || "__default__"}
                onChange={(val) =>
                  setBookVoiceId(val === "__default__" || !val ? "" : String(val))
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

              {chapters.length > 0 &&
                (customVoiceChapterCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setChapters((prev) => prev.map((c) => ({ ...c, voice_id: null })));
                      toast.success(
                        t("abAppliedVoiceAllToast").replace("{count}", String(chapters.length)),
                      );
                    }}
                  >
                    {t("abApplyVoiceAllBtn").replace(
                      "{count}",
                      String(customVoiceChapterCount),
                    )}
                  </Button>
                ) : (
                  <div className="flex items-center gap-1.5 text-[11px] text-muted">
                    <Check className="h-3.5 w-3.5 shrink-0 text-success" />
                    <span>
                      {t("abAllChaptersFollowDefault").replace(
                        "{count}",
                        String(chapters.length),
                      )}
                    </span>
                  </div>
                ))}
            </div>

            {/* Group 3: Narration Pacing & Chapter Title Reading */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Slider
                className="slider-compact w-full"
                minValue={0.7}
                maxValue={1.5}
                step={0.05}
                value={bookSpeed}
                onChange={(val) => setBookSpeed(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("speedLabel")}</Label>
                <Slider.Output className="font-mono text-sm font-medium tabular-nums text-accent">
                  {() => `${bookSpeed.toFixed(2)}x`}
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>

              <Slider
                className="slider-compact w-full"
                minValue={0}
                maxValue={1.5}
                step={0.05}
                value={bookSentencePause}
                onChange={(val) => setBookSentencePause(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("sentencePauseLabel")}</Label>
                <Slider.Output
                  className={`font-mono text-sm font-medium tabular-nums ${
                    bookSentencePause === 0 ? "text-muted" : "text-accent"
                  }`}
                >
                  {() =>
                    bookSentencePause === 0
                      ? t("pauseAutoValue")
                      : `${bookSentencePause.toFixed(2)}s`
                  }
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>

              <Slider
                className="slider-compact w-full"
                minValue={0}
                maxValue={2.5}
                step={0.1}
                value={bookNewlinePause}
                onChange={(val) => setBookNewlinePause(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("newlinePauseLabel")}</Label>
                <Slider.Output
                  className={`font-mono text-sm font-medium tabular-nums ${
                    bookNewlinePause === 0 ? "text-muted" : "text-accent"
                  }`}
                >
                  {() =>
                    bookNewlinePause === 0
                      ? t("pauseAutoValue")
                      : `${bookNewlinePause.toFixed(1)}s`
                  }
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>

              <Slider
                className="slider-compact w-full"
                minValue={0}
                maxValue={4.0}
                step={0.25}
                value={bookChapterPause}
                onChange={(val) => setBookChapterPause(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("abChapterPauseLabel")}</Label>
                <Slider.Output
                  className={`font-mono text-sm font-medium tabular-nums ${
                    bookChapterPause === 0 ? "text-muted" : "text-accent"
                  }`}
                >
                  {() => `${bookChapterPause.toFixed(2)}s`}
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>

              <Switch isSelected={speakChapterTitle} onChange={setSpeakChapterTitle}>
                <Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                  {t("abSpeakTitleLabel")}
                </Switch.Content>
              </Switch>
            </div>

            {/* Group 4: Output Format & Normalization */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Select
                fullWidth
                variant="secondary"
                value={bookFormat}
                onChange={(val) => setBookFormat((val as "m4b" | "mp3") || "m4b")}
              >
                <Label>{t("abOutputFormatLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id="m4b" textValue={t("abFormatM4b")}>
                      {t("abFormatM4b")}
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="mp3" textValue={t("abFormatMp3")}>
                      {t("abFormatMp3")}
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
          {audiobookMut.isPending && bookProgress && (
            <div className="space-y-1">
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-tertiary">
                <div
                  className="h-full rounded-full bg-accent transition-all duration-300"
                  style={{
                    width: `${Math.max(4, Math.min(100, Math.round(bookProgress.progress * 100)))}%`,
                  }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-muted tabular-nums">
                <span>{formatPendingLabel(bookProgress)}</span>
                <span>{Math.round(bookProgress.progress * 100)}%</span>
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            {audiobookMut.isPending && bookProgress?.jobId && (
              <Button
                variant="danger-soft"
                isPending={cancelJobMut.isPending}
                onPress={() => cancelJobMut.mutate(bookProgress.jobId)}
              >
                <Square className="h-3.5 w-3.5" />
                {t("cancelGenerateBtn")}
              </Button>
            )}
            <Button
              variant="primary"
              fullWidth
              isDisabled={!activeModelId || !hasExportableChapters}
              isPending={audiobookMut.isPending}
              onPress={() => audiobookMut.mutate()}
            >
              {({ isPending }) => (
                <>
                  {isPending ? (
                    <Spinner color="current" size="sm" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  {isPending
                    ? formatPendingLabel(bookProgress)
                    : bookFormat === "mp3"
                      ? t("abExportMp3Btn")
                      : t("exportM4bBtn")}
                </>
              )}
            </Button>
          </div>
        </div>
      </aside>
    </div>
  );
}
