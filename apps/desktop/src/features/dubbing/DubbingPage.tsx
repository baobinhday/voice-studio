import { useEffect, useMemo, useRef, useState } from "react";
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
  Captions,
  Check,
  Download,
  Film,
  Pause,
  Play,
  Plus,
  Search,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Video,
  X,
} from "lucide-react";

import { type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import {
  apiFetch,
  downloadEngineFile,
  type DubTimingReportItem,
  formatBytes,
  type InstalledModel,
  isTauriRuntime,
  type ModelVoicesResponse,
  type SrtEntryItem,
  tauriInvoke,
  transcribeLocalMediaPath,
  useEngineUrlStore,
  useProductionProgressStore,
  useSttProgressStore,
  type VoiceProfile,
} from "../../lib/api";

const CUE_PAGE_SIZE = 100;

interface LocalVideoFile {
  path: string;
  name: string;
  size: number;
}

interface DubbingResult {
  audio_url: string;
  video_url?: string | null;
  is_video?: boolean;
  filename?: string;
  duration_sec: number;
  timing_report: DubTimingReportItem[];
}

const SAMPLE_CUES: Record<Locale, { raw: string; entries: SrtEntryItem[] }> = {
  vi: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Xin chào các bạn đến với Voice Studio Pro Max.

2
00:00:03,000 --> 00:00:06,200
Tính năng lồng tiếng tự động khớp chuẩn từng mốc thời gian video.`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Xin chào các bạn đến với Voice Studio Pro Max.",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "Tính năng lồng tiếng tự động khớp chuẩn từng mốc thời gian video.",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  en: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Welcome to Voice Studio Pro Max.

2
00:00:03,000 --> 00:00:06,200
Automatic video and subtitle dubbing synced cleanly to timestamps.`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Welcome to Voice Studio Pro Max.",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "Automatic video and subtitle dubbing synced cleanly to timestamps.",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  zh: {
    raw: `1
00:00:00,000 --> 00:00:02,500
欢迎使用 Voice Studio Pro Max。

2
00:00:03,000 --> 00:00:06,200
自动视频与字幕配音，精准对齐每一段时间戳。`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "欢迎使用 Voice Studio Pro Max。",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "自动视频与字幕配音，精准对齐每一段时间戳。",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  ja: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Voice Studio Pro Max へようこそ。

2
00:00:03,000 --> 00:00:06,200
タイムスタンプにぴったり同期する自動動画・字幕吹き替え。`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Voice Studio Pro Max へようこそ。",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "タイムスタンプにぴったり同期する自動動画・字幕吹き替え。",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  ko: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Voice Studio Pro Max에 오신 것을 환영합니다.

2
00:00:03,000 --> 00:00:06,200
타임스탬프에 맞춰 깔끔하게 동기화되는 자동 영상 및 자막 더빙입니다.`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Voice Studio Pro Max에 오신 것을 환영합니다.",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "타임스탬프에 맞춰 깔끔하게 동기화되는 자동 영상 및 자막 더빙입니다.",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  es: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Bienvenido a Voice Studio Pro Max.

2
00:00:03,000 --> 00:00:06,200
Doblaje automático de vídeo y subtítulos perfectamente sincronizado.`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Bienvenido a Voice Studio Pro Max.",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "Doblaje automático de vídeo y subtítulos perfectamente sincronizado.",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
  fr: {
    raw: `1
00:00:00,000 --> 00:00:02,500
Bienvenue dans Voice Studio Pro Max.

2
00:00:03,000 --> 00:00:06,200
Doublage automatique vidéo et sous-titres synchronisé aux repères temporels.`,
    entries: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.5,
        text: "Bienvenue dans Voice Studio Pro Max.",
        voice_id: null,
        speed: 1.0,
      },
      {
        index: 2,
        start_sec: 3.0,
        end_sec: 6.2,
        text: "Doublage automatique vidéo et sous-titres synchronisé aux repères temporels.",
        voice_id: null,
        speed: 1.0,
      },
    ],
  },
};

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

function formatCueTimestamp(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  const rem = (sec % 60).toFixed(1).padStart(4, "0");
  if (hrs > 0) return `${hrs}:${mins.toString().padStart(2, "0")}:${rem}`;
  return `${mins}:${rem}`;
}

export function DubbingPage() {
  const { locale, t } = useT();
  const pendingSrtText = useNavStore((s) => s.pendingSrtText);
  const consumePendingSrt = useNavStore((s) => s.consumePendingSrt);
  const selectedModelId = useNavStore((s) => s.selectedTtsModelId);
  const setSelectedModelId = useNavStore((s) => s.setSelectedTtsModelId);
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const dubProgress = useProductionProgressStore((s) => s.active.srt_dubbing);
  const sttProgress = useSttProgressStore((s) => s.active);

  const [viewMode, setViewMode] = useState<"cues" | "raw">("cues");
  const [rawSrtText, setRawSrtText] = useState(() => SAMPLE_CUES[locale].raw);
  const [cues, setCues] = useState<SrtEntryItem[]>(() =>
    SAMPLE_CUES[locale].entries.map((item) => ({ ...item })),
  );
  const [searchQuery, setSearchQuery] = useState("");
  const [timingFilter, setTimingFilter] = useState<"all" | "spedUp" | "drifted">("all");
  const [visibleCount, setVisibleCount] = useState(CUE_PAGE_SIZE);

  const [selectedVideo, setSelectedVideo] = useState<LocalVideoFile | null>(null);
  const [defaultVoiceId, setDefaultVoiceId] = useState("");
  const [timeStretch, setTimeStretch] = useState(true);
  const [maxSpeedup, setMaxSpeedup] = useState(1.35);
  const [outputFormat, setOutputFormat] = useState<"wav" | "mp3" | "flac" | "mp4">("wav");
  const [originalAudioMode, setOriginalAudioMode] = useState<"mute" | "duck">("duck");
  const [originalVolume, setOriginalVolume] = useState(0.2);
  const [normalizeLufs, setNormalizeLufs] = useState(true);

  const [dubResult, setDubResult] = useState<DubbingResult | null>(null);
  const [previewingCueIndex, setPreviewingCueIndex] = useState<number | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });
  const voicesQuery = useQuery({
    queryKey: ["voices"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices"),
  });

  const allModels = modelsQuery.data?.models ?? [];
  const ttsModels = allModels.filter((m) => m.task_type === "tts");
  const sttModels = allModels.filter((m) => m.task_type === "stt");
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

  useEffect(() => {
    const target = SAMPLE_CUES[locale];
    const isUntouchedRaw = Object.values(SAMPLE_CUES).some((sample) => sample.raw === rawSrtText);
    if (isUntouchedRaw) {
      setRawSrtText(target.raw);
      setCues(target.entries.map((item) => ({ ...item })));
    }
  }, [locale, rawSrtText]);

  const parseSrtTextIntoCues = async (textToParse: string, showToast: boolean) => {
    const res = await apiFetch<{ entries: SrtEntryItem[] }>("/api/v1/dubbing/srt/parse", {
      method: "POST",
      body: JSON.stringify({ srt_text: textToParse }),
    });
    setCues(res.entries);
    setVisibleCount(CUE_PAGE_SIZE);
    setViewMode("cues");
    if (showToast) toast.success(t("toastSrtParsed"));
  };

  useEffect(() => {
    if (!pendingSrtText) return;
    const consumed = consumePendingSrt();
    if (!consumed) return;
    setRawSrtText(consumed);
    setDubResult(null);
    parseSrtTextIntoCues(consumed, false).catch(() => {});
  }, [consumePendingSrt, pendingSrtText]);

  const parseSrtMut = useMutation({
    mutationFn: () => parseSrtTextIntoCues(rawSrtText, true),
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const extractSrtMut = useMutation({
    mutationFn: async () => {
      if (!selectedVideo) throw new Error("No video selected");
      if (sttModels.length === 0) {
        throw new Error(t("dubNoSttModelToast"));
      }
      const res = await transcribeLocalMediaPath(selectedVideo.path, {
        modelId: sttModels[0].id,
        task: "transcribe",
      });
      return res;
    },
    onSuccess: async (res) => {
      if (res.srt) {
        setRawSrtText(res.srt);
        await parseSrtTextIntoCues(res.srt, false);
      }
      toast.success(t("toastTranscribeDone"));
    },
    onError: (err: Error) => {
      if (err.message.toLowerCase().includes("cancelled")) {
        toast(t("toastSttCancelled"));
      } else {
        toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
      }
    },
    onSettled: () => {
      useSttProgressStore.getState().clear();
    },
  });

  const dubMut = useMutation({
    mutationFn: () => {
      const activeCues = cues.filter((c) => c.text.trim().length > 0);
      return apiFetch<DubbingResult>("/api/v1/dubbing/srt", {
        method: "POST",
        body: JSON.stringify({
          srt_text: viewMode === "raw" || activeCues.length === 0 ? rawSrtText : null,
          entries: viewMode === "cues" && activeCues.length > 0 ? activeCues : null,
          default_model_id: activeModelId || null,
          default_voice_id: defaultVoiceId || null,
          time_stretch: timeStretch,
          max_speedup: maxSpeedup,
          normalize_lufs: normalizeLufs ? -16.0 : null,
          output_format: outputFormat,
          video_path: selectedVideo?.path ?? null,
          original_audio_mode: originalAudioMode,
          original_volume: originalVolume,
        }),
      });
    },
    onSuccess: (res) => {
      setDubResult(res);
      setTimingFilter("all");
      toast.success(t("toastExportReady"));
    },
    onError: (err: Error) => {
      const lower = err.message.toLowerCase();
      if (lower.includes("cancelled")) {
        toast(t("toastProdCancelled"));
      } else {
        const staleEngineHint =
          isTauriRuntime() &&
          (lower.includes("output_format") || lower.includes("'wav', 'mp3', 'flac'"))
            ? locale === "vi"
              ? " (Engine nền đang chạy bản cũ — hãy mở Cài đặt cuối Sidebar và bấm Khởi động lại Engine)"
              : " (Background Engine needs a restart — open Settings at bottom of Sidebar and click Restart Engine)"
            : "";
        toast.danger(t("toastErrorTitle"), {
          description: `${err.message}${staleEngineHint}`,
          timeout: 8000,
        });
      }
    },
    onSettled: () => {
      useProductionProgressStore.getState().clearJob("srt_dubbing");
    },
  });

  const cancelJobMut = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const previewCueMut = useMutation({
    mutationFn: async (cue: SrtEntryItem) => {
      if (!activeModelId) throw new Error(t("noTtsModels"));
      setPreviewingCueIndex(cue.index);
      return apiFetch<{ audio_url: string }>("/api/v1/tts/generate", {
        method: "POST",
        body: JSON.stringify({
          model_id: activeModelId,
          voice_id: cue.voice_id || defaultVoiceId || null,
          text: cue.text,
          speed: cue.speed ?? 1.0,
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
      setPreviewingCueIndex(null);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handlePickVideo = async () => {
    if (!isTauriRuntime()) {
      toast.warning(t("toastErrorTitle"), { description: t("dubWebVideoHint"), timeout: 5000 });
      return;
    }
    try {
      const picked = await tauriInvoke<LocalVideoFile | null>("pick_media_file", {
        mediaKind: "video",
      });
      if (picked) {
        setSelectedVideo(picked);
        setOutputFormat("mp4");
        setDubResult(null);
      }
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const timingMap = useMemo(() => {
    const map = new Map<number, DubTimingReportItem>();
    for (const item of dubResult?.timing_report ?? []) {
      map.set(item.index, item);
    }
    return map;
  }, [dubResult]);

  const timingSummary = useMemo(() => {
    let onTime = 0;
    let spedUp = 0;
    let drifted = 0;
    for (const item of dubResult?.timing_report ?? []) {
      if (item.drift_sec > 0.1) drifted += 1;
      else onTime += 1;
      if (item.tempo > 1.02) spedUp += 1;
    }
    return { onTime, spedUp, drifted };
  }, [dubResult]);

  const filteredCues = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return cues.filter((cue) => {
      if (q && !cue.text.toLowerCase().includes(q)) return false;
      const report = timingMap.get(cue.index);
      if (timingFilter === "spedUp") return Boolean(report && report.tempo > 1.02);
      if (timingFilter === "drifted") return Boolean(report && report.drift_sec > 0.1);
      return true;
    });
  }, [cues, searchQuery, timingFilter, timingMap]);

  const displayedCues = filteredCues.slice(0, visibleCount);
  const hasMoreCues = filteredCues.length > visibleCount;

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
    : t("dubCueVoiceInherit");

  const customVoiceCueCount = cues.filter((c) => Boolean(c.voice_id)).length;

  const dubPendingLabel = (() => {
    if (dubProgress?.stage === "finalizing") return t("prodFinalizing");
    if (dubProgress?.totalChunks && dubProgress.totalChunks > 0) {
      return t("prodProcessingChunks")
        .replace("{chunk}", String(dubProgress.chunk ?? 0))
        .replace("{total}", String(dubProgress.totalChunks));
    }
    return t("generating");
  })();

  const extractPendingLabel = (() => {
    if (sttProgress?.totalChunks && sttProgress.totalChunks > 1) {
      return t("sttTranscribingChunks")
        .replace("{chunk}", String(sttProgress.chunk ?? 0))
        .replace("{total}", String(sttProgress.totalChunks));
    }
    return t("dubExtractingSrt");
  })();

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
      <audio
        ref={previewAudioRef}
        onEnded={() => setPreviewingCueIndex(null)}
        onPause={() => setPreviewingCueIndex(null)}
        className="hidden"
      />

      {/* Left Pane: Source Video + Subtitle Cue Workbench + Output Player */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Top Action Bar */}
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-[var(--radius-field)] border border-separator bg-surface-secondary px-4 text-sm font-medium text-foreground transition-colors hover:bg-surface-tertiary">
              <Upload className="h-4 w-4" />
              <span>{t("uploadSrtBtn")}</span>
              <input
                type="file"
                accept=".srt,text/plain"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    const txt = await file.text();
                    setRawSrtText(txt);
                    setDubResult(null);
                    parseSrtTextIntoCues(txt, true).catch(() => {});
                  }
                }}
              />
            </label>

            <Button variant="secondary" onPress={handlePickVideo}>
              <Video className="h-4 w-4" />
              {selectedVideo ? t("dubReplaceVideoBtn") : t("dubPickVideoBtn")}
            </Button>

            {selectedVideo && (
              <Button
                variant="secondary"
                isPending={extractSrtMut.isPending}
                onPress={() => extractSrtMut.mutate()}
              >
                {extractSrtMut.isPending ? (
                  <Spinner color="current" size="sm" />
                ) : (
                  <Captions className="h-4 w-4" />
                )}
                {extractSrtMut.isPending ? extractPendingLabel : t("dubExtractSrtBtn")}
              </Button>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <Button
              variant={viewMode === "cues" ? "primary" : "secondary"}
              onPress={() => setViewMode("cues")}
            >
              {t("dubCueListBtn")} ({cues.length})
            </Button>
            <Button
              variant={viewMode === "raw" ? "primary" : "secondary"}
              onPress={() => setViewMode("raw")}
            >
              {t("dubRawSrtBtn")}
            </Button>
          </div>
        </div>

        {/* Workspace Scroll Content */}
        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 py-4">
          {selectedVideo && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-separator bg-surface-secondary/50 px-3.5 py-2.5 text-xs">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <Film className="h-4 w-4 shrink-0 text-accent" />
                <span className="truncate font-medium text-foreground">{selectedVideo.name}</span>
                <Chip size="sm" variant="soft" color="default">
                  {formatBytes(selectedVideo.size)}
                </Chip>
                <Chip size="sm" variant="soft" color="accent">
                  {t("sttDirectLocalBadge")}
                </Chip>
              </div>
              <Button
                isIconOnly
                variant="ghost"
                aria-label={t("dubRemoveVideoBtn")}
                onPress={() => {
                  setSelectedVideo(null);
                  if (outputFormat === "mp4") setOutputFormat("wav");
                }}
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          )}

          {viewMode === "raw" ? (
            <div className="flex flex-1 flex-col gap-3">
              <TextArea
                rows={12}
                fullWidth
                variant="secondary"
                aria-label="SRT subtitle text"
                value={rawSrtText}
                onChange={(e) => setRawSrtText(e.target.value)}
                className="flex-1 font-mono text-xs leading-relaxed"
              />
              <div className="flex justify-end">
                <Button
                  variant="secondary"
                  isPending={parseSrtMut.isPending}
                  onPress={() => parseSrtMut.mutate()}
                >
                  {t("parseSrtBtn")}
                </Button>
              </div>
            </div>
          ) : (
            <div className="space-y-3">
              {/* Search + Timing Filters + Add Cue */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="relative min-w-52 flex-1">
                  <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-muted" />
                  <Input
                    fullWidth
                    variant="secondary"
                    aria-label={t("dubSearchCuesPlaceholder")}
                    placeholder={t("dubSearchCuesPlaceholder")}
                    value={searchQuery}
                    onChange={(e) => {
                      setSearchQuery(e.target.value);
                      setVisibleCount(CUE_PAGE_SIZE);
                    }}
                    className="pl-9"
                  />
                </div>

                {timingMap.size > 0 && (
                  <div className="flex items-center gap-1">
                    {(
                      [
                        { id: "all", label: t("dubFilterAll") },
                        { id: "spedUp", label: `${t("dubFilterSpedUp")} (${timingSummary.spedUp})` },
                        { id: "drifted", label: `${t("dubFilterDrifted")} (${timingSummary.drifted})` },
                      ] as const
                    ).map((f) => (
                      <Button
                        key={f.id}
                        variant={timingFilter === f.id ? "primary" : "secondary"}
                        onPress={() => {
                          setTimingFilter(f.id);
                          setVisibleCount(CUE_PAGE_SIZE);
                        }}
                      >
                        {f.label}
                      </Button>
                    ))}
                  </div>
                )}

                <Button
                  variant="secondary"
                  onPress={() => {
                    const lastEnd = cues.length > 0 ? cues[cues.length - 1].end_sec : 0;
                    const nextIdx = cues.length > 0 ? cues[cues.length - 1].index + 1 : 1;
                    setCues([
                      ...cues,
                      {
                        index: nextIdx,
                        start_sec: Number((lastEnd + 0.3).toFixed(2)),
                        end_sec: Number((lastEnd + 2.8).toFixed(2)),
                        text: "",
                        voice_id: null,
                        speed: 1.0,
                      },
                    ]);
                  }}
                >
                  <Plus className="h-4 w-4" />
                  {t("dubAddCueBtn")}
                </Button>
              </div>

              {cues.length === 0 ? (
                <div className="rounded-xl border border-dashed border-separator py-12 text-center text-xs text-muted">
                  {t("dubEmptyCues")}
                </div>
              ) : (
                <div className="space-y-2">
                  {displayedCues.map((entry) => {
                    const cuePos = cues.findIndex((c) => c.index === entry.index);
                    const report = timingMap.get(entry.index);
                    const isPlayingThis = previewingCueIndex === entry.index;
                    return (
                      <div
                        key={entry.index}
                        className="space-y-2 rounded-xl border border-separator bg-surface p-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono tabular-nums text-muted">
                            <span className="font-semibold text-foreground">#{entry.index}</span>
                            <span>
                              {formatCueTimestamp(entry.start_sec)} →{" "}
                              {formatCueTimestamp(entry.end_sec)}
                            </span>
                            <span>({(entry.end_sec - entry.start_sec).toFixed(1)}s)</span>
                            {report && report.tempo > 1.02 && (
                              <Chip size="sm" variant="soft" color="warning">
                                {report.tempo}x
                              </Chip>
                            )}
                            {report && report.drift_sec > 0.1 && (
                              <Chip size="sm" variant="soft" color="danger">
                                +{report.drift_sec}s
                              </Chip>
                            )}
                          </div>

                          <div className="flex items-center gap-1.5">
                            <Select
                              className="w-48"
                              variant="secondary"
                              aria-label={t("selectVoice")}
                              value={entry.voice_id ?? "__inherit__"}
                              onChange={(val) => {
                                if (cuePos === -1) return;
                                const next = [...cues];
                                next[cuePos] = {
                                  ...entry,
                                  voice_id: val === "__inherit__" || !val ? null : String(val),
                                };
                                setCues(next);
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

                            <Button
                              isIconOnly
                              variant="secondary"
                              aria-label={t("dubPreviewCue")}
                              isDisabled={!activeModelId || !entry.text.trim()}
                              isPending={previewCueMut.isPending && isPlayingThis}
                              onPress={() => {
                                if (isPlayingThis && previewAudioRef.current && !previewAudioRef.current.paused) {
                                  previewAudioRef.current.pause();
                                  setPreviewingCueIndex(null);
                                  return;
                                }
                                previewCueMut.mutate(entry);
                              }}
                            >
                              {isPlayingThis && !previewCueMut.isPending ? (
                                <Pause className="h-4 w-4" />
                              ) : (
                                <Play className="h-4 w-4" />
                              )}
                            </Button>

                            <Button
                              isIconOnly
                              variant="ghost"
                              aria-label={t("deleteBtn")}
                              onPress={() =>
                                setCues(cues.filter((c) => c.index !== entry.index))
                              }
                              className="text-danger"
                            >
                              <Trash2 className="h-4 w-4" />
                            </Button>
                          </div>
                        </div>

                        <Input
                          fullWidth
                          variant="secondary"
                          value={entry.text}
                          onChange={(e) => {
                            if (cuePos === -1) return;
                            const next = [...cues];
                            next[cuePos] = { ...entry, text: e.target.value };
                            setCues(next);
                          }}
                        />
                      </div>
                    );
                  })}

                  {hasMoreCues && (
                    <Button
                      variant="secondary"
                      fullWidth
                      onPress={() =>
                        setVisibleCount((prev) =>
                          Math.min(prev + CUE_PAGE_SIZE, filteredCues.length),
                        )
                      }
                    >
                      {t("sttShowMoreSegments")
                        .replace(
                          "{step}",
                          String(Math.min(CUE_PAGE_SIZE, filteredCues.length - visibleCount)),
                        )
                        .replace("{shown}", String(displayedCues.length))
                        .replace("{total}", String(filteredCues.length))}
                    </Button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Docked Output Strip */}
        {dubResult && (
          <div className="shrink-0 space-y-2.5 border-t border-separator bg-surface px-6 py-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <Chip size="sm" variant="soft" color="success">
                  {t("dubSummaryOnTime").replace("{count}", String(timingSummary.onTime))}
                </Chip>
                {timingSummary.spedUp > 0 && (
                  <Chip size="sm" variant="soft" color="warning">
                    {t("dubSummarySpedUp").replace("{count}", String(timingSummary.spedUp))}
                  </Chip>
                )}
                {timingSummary.drifted > 0 && (
                  <Chip size="sm" variant="soft" color="danger">
                    {t("dubSummaryDrifted").replace("{count}", String(timingSummary.drifted))}
                  </Chip>
                )}
              </div>

              {dubResult.is_video && (
                <Button
                  variant="primary"
                  onPress={() =>
                    downloadEngineFile(
                      `${baseUrl}${dubResult.video_url || dubResult.audio_url}`,
                      dubResult.filename || "dubbed.mp4",
                    ).catch((err) => {
                      toast.danger(t("toastErrorTitle"), {
                        description: err instanceof Error ? err.message : String(err),
                        timeout: 6000,
                      });
                    })
                  }
                >
                  <Download className="h-4 w-4" />
                  {t("dubDownloadVideoBtn")}
                </Button>
              )}
            </div>

            {dubResult.is_video ? (
              <video
                controls
                src={`${baseUrl}${dubResult.video_url || dubResult.audio_url}`}
                className="max-h-52 w-full rounded-xl bg-black"
              />
            ) : (
              <AudioPlayerBar
                variant="docked"
                src={`${baseUrl}${dubResult.audio_url}`}
                title={t("navDubbing")}
                subtitle={`${dubResult.duration_sec.toFixed(1)}s`}
                downloadName={dubResult.filename}
              />
            )}
          </div>
        )}
      </section>

      {/* Right Pane: Dubbing Configuration & Export */}
      <aside className="flex w-full shrink-0 flex-col border-t border-separator bg-surface/50 lg:w-[360px] lg:border-t-0 lg:border-l">
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="space-y-5">
            <div>
              <h1 className="text-base font-semibold tracking-tight">{t("dubTitle")}</h1>
              <p className="mt-1 text-xs leading-relaxed text-muted">{t("dubSubtitle")}</p>
            </div>

            {/* Group 1: Model & Default Voice */}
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

              {cues.length > 0 &&
                (customVoiceCueCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setCues((prev) => prev.map((c) => ({ ...c, voice_id: null })));
                      toast.success(
                        t("dubAppliedVoiceAllToast").replace("{count}", String(cues.length)),
                      );
                    }}
                  >
                    {t("dubApplyVoiceAllBtn").replace("{count}", String(customVoiceCueCount))}
                  </Button>
                ) : (
                  <div className="flex items-center gap-1.5 text-[11px] text-muted">
                    <Check className="h-3.5 w-3.5 shrink-0 text-success" />
                    <span>
                      {t("dubAllCuesFollowDefault").replace("{count}", String(cues.length))}
                    </span>
                  </div>
                ))}
            </div>

            {/* Group 2: Timing Sync */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Switch isSelected={timeStretch} onChange={setTimeStretch}>
                <Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                  {t("timeStretchLabel")}
                </Switch.Content>
              </Switch>

              <Slider
                className="slider-compact w-full"
                minValue={1.05}
                maxValue={1.8}
                step={0.05}
                isDisabled={!timeStretch}
                value={maxSpeedup}
                onChange={(val) => setMaxSpeedup(Array.isArray(val) ? val[0] : val)}
              >
                <Label>{t("dubMaxSpeedupLabel")}</Label>
                <Slider.Output className="font-mono text-sm font-medium tabular-nums text-accent">
                  {() => `${maxSpeedup.toFixed(2)}x`}
                </Slider.Output>
                <Slider.Track>
                  <Slider.Fill />
                  <Slider.Thumb />
                </Slider.Track>
              </Slider>
            </div>

            {/* Group 3: Output Format & Original Video Audio */}
            <div className="space-y-4 border-t border-separator pt-4">
              <Select
                fullWidth
                variant="secondary"
                value={outputFormat}
                onChange={(val) =>
                  setOutputFormat((val as "wav" | "mp3" | "flac" | "mp4") || "wav")
                }
              >
                <Label>{t("formatLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    {selectedVideo ? (
                      <ListBox.Item id="mp4" textValue={t("dubFormatMp4")}>
                        {t("dubFormatMp4")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    ) : null}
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

              {selectedVideo && outputFormat === "mp4" && (
                <>
                  <Select
                    fullWidth
                    variant="secondary"
                    value={originalAudioMode}
                    onChange={(val) => setOriginalAudioMode((val as "mute" | "duck") || "mute")}
                  >
                    <Label>{t("dubOrigAudioLabel")}</Label>
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        <ListBox.Item id="duck" textValue={t("dubOrigDuck")}>
                          {t("dubOrigDuck")}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                        <ListBox.Item id="mute" textValue={t("dubOrigMute")}>
                          {t("dubOrigMute")}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      </ListBox>
                    </Select.Popover>
                  </Select>

                  {originalAudioMode === "duck" && (
                    <Slider
                      className="slider-compact w-full"
                      minValue={0.05}
                      maxValue={0.5}
                      step={0.05}
                      value={originalVolume}
                      onChange={(val) => setOriginalVolume(Array.isArray(val) ? val[0] : val)}
                    >
                      <Label>{t("dubBgVolumeLabel")}</Label>
                      <Slider.Output className="font-mono text-sm font-medium tabular-nums text-accent">
                        {() => `${Math.round(originalVolume * 100)}%`}
                      </Slider.Output>
                      <Slider.Track>
                        <Slider.Fill />
                        <Slider.Thumb />
                      </Slider.Track>
                    </Slider>
                  )}
                </>
              )}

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
          {dubMut.isPending && dubProgress && (
            <div className="space-y-1">
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-tertiary">
                <div
                  className="h-full rounded-full bg-accent transition-all duration-300"
                  style={{
                    width: `${Math.max(4, Math.min(100, Math.round(dubProgress.progress * 100)))}%`,
                  }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-muted tabular-nums">
                <span>{dubPendingLabel}</span>
                <span>{Math.round(dubProgress.progress * 100)}%</span>
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            {dubMut.isPending && dubProgress?.jobId && (
              <Button
                variant="danger-soft"
                isPending={cancelJobMut.isPending}
                onPress={() => cancelJobMut.mutate(dubProgress.jobId)}
              >
                <Square className="h-3.5 w-3.5" />
                {t("cancelGenerateBtn")}
              </Button>
            )}
            <Button
              variant="primary"
              fullWidth
              isDisabled={!activeModelId || cues.length === 0}
              isPending={dubMut.isPending}
              onPress={() => dubMut.mutate()}
            >
              {({ isPending }) => (
                <>
                  {isPending ? (
                    <Spinner color="current" size="sm" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  {isPending
                    ? dubPendingLabel
                    : outputFormat === "mp4"
                      ? t("dubExportVideoBtn")
                      : t("dubExportAudioBtn")}
                </>
              )}
            </Button>
          </div>
        </div>
      </aside>
    </div>
  );
}
