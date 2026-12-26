// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useRef, useState } from "react";
import { useMutation, useQueries, useQuery } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Chip,
  Description,
  Input,
  Label,
  ListBox,
  Select,
  Slider,
  Spinner,
  Switch,
  TextArea,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  Archive,
  Captions,
  Check,
  Download,
  Film,
  Pause,
  Play,
  Plus,
  RotateCcw,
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
import { VoiceProfilePicker } from "../../components/voice/VoiceProfilePicker";
import { pickReferenceVoiceId } from "../../components/voice/voiceProfileUtils";
import {
  apiFetch,
  bundleDubbingZip,
  downloadEngineFile,
  DUB_VIDEO_EXTENSIONS,
  dubVideoProblem,
  type DubTimingReportItem,
  type EngineJobItem,
  formatBytes,
  type InstalledModel,
  listEngineJobs,
  sortInstalledModels,
  isTauriRuntime,
  type ModelPresetVoice,
  type ModelVoicesResponse,
  patchDubbingCues,
  saveEngineFilesToFolder,
  saveEngineZipToFolder,
  setLocalDubbingRunnerActive,
  type SrtEntryItem,
  tauriInvoke,
  transcribeLocalMediaPath,
  transcribeUploadedVideo,
  uploadDubVideo,
  useEngineUrlStore,
  useProductionProgressStore,
  useSttProgressStore,
  type VoiceProfile,
} from "../../lib/api";
import {
  type DubbingResult,
  type DubQueueItem,
  DubQueuePanel,
  type LocalVideoFile,
} from "./DubQueuePanel";
import { getDubbingQueueItems, useDubbingStore } from "./dubbingStore";

const CUE_PAGE_SIZE = 100;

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

let queueIdSeq = 0;
function nextQueueId(): string {
  queueIdSeq += 1;
  return `srt_${Date.now()}_${queueIdSeq}`;
}

function createSampleQueueItem(locale: Locale): DubQueueItem {
  return {
    id: nextQueueId(),
    name: "sample.srt",
    rawSrtText: SAMPLE_CUES[locale].raw,
    cues: SAMPLE_CUES[locale].entries.map((item) => ({ ...item })),
    video: null,
    modelId: null,
    voiceId: null,
    status: "idle",
    error: null,
    result: null,
    isSample: true,
  };
}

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

function outputStemFromItem(item: DubQueueItem): string | null {
  if (item.isSample) return null;
  const stem = item.name.replace(/\.srt$/i, "").trim();
  return stem || null;
}

interface VideoUploadState {
  itemId: string;
  file: File;
  progress: number;
  error: string | null;
  canRetry: boolean;
}

export function DubbingPage() {
  const { locale, t } = useT();
  const pendingSrtText = useNavStore((s) => s.pendingSrtText);
  const consumePendingSrt = useNavStore((s) => s.consumePendingSrt);
  const selectedModelId = useNavStore((s) => s.selectedTtsModelId);
  const setSelectedModelId = useNavStore((s) => s.setSelectedTtsModelId);
  const openVoiceCloneCreator = useNavStore((s) => s.openVoiceCloneCreator);
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const dubProgress = useProductionProgressStore((s) => s.active.srt_dubbing);
  const sttProgress = useSttProgressStore((s) => s.active);

  const queueItems = useDubbingStore((s) => s.queueItems);
  const activeItemId = useDubbingStore((s) => s.activeItemId);
  const expandedItemId = useDubbingStore((s) => s.expandedItemId);
  const isQueueRunning = useDubbingStore((s) => s.isQueueRunning);
  const activeRunningItemId = useDubbingStore((s) => s.activeRunningItemId);
  const dismissedRecentJobIds = useDubbingStore((s) => s.dismissedRecentJobIds);
  const setQueueItems = useDubbingStore((s) => s.setQueueItems);
  const updateQueueItem = useDubbingStore((s) => s.updateQueueItem);
  const setActiveItemId = useDubbingStore((s) => s.setActiveItemId);
  const setExpandedItemId = useDubbingStore((s) => s.setExpandedItemId);
  const setIsQueueRunning = useDubbingStore((s) => s.setIsQueueRunning);
  const setActiveRunningItemId = useDubbingStore((s) => s.setActiveRunningItemId);
  const setQueueCancelRequested = useDubbingStore((s) => s.setQueueCancelRequested);
  const dismissRecentJob = useDubbingStore((s) => s.dismissRecentJob);

  useEffect(() => {
    if (useDubbingStore.getState().queueItems.length === 0) {
      const sample = createSampleQueueItem(locale);
      setQueueItems([sample]);
      setActiveItemId(sample.id);
    }
  }, [locale, setActiveItemId, setQueueItems]);

  const engineJobsQuery = useQuery({
    queryKey: ["engine-jobs"],
    queryFn: listEngineJobs,
    refetchInterval: dubProgress ? 5000 : false,
  });

  const prevDubActiveRef = useRef(false);
  useEffect(() => {
    const isNowActive = Boolean(dubProgress);
    if (prevDubActiveRef.current && !isNowActive) {
      void engineJobsQuery.refetch();
    }
    prevDubActiveRef.current = isNowActive;
  }, [dubProgress, engineJobsQuery]);

  const [viewMode, setViewMode] = useState<"cues" | "raw">("cues");
  const [searchQuery, setSearchQuery] = useState("");
  const [timingFilter, setTimingFilter] = useState<"all" | "failed" | "spedUp" | "drifted">("all");
  const [visibleCount, setVisibleCount] = useState(CUE_PAGE_SIZE);
  const [isDraggingSrt, setIsDraggingSrt] = useState(false);
  const [patchingState, setPatchingState] = useState<{
    itemId: string;
    indices: Set<number>;
  } | null>(null);

  const [defaultVoiceId, setDefaultVoiceId] = useState("");
  const [timeStretch, setTimeStretch] = useState(true);
  const [maxSpeedup, setMaxSpeedup] = useState(1.35);
  const [outputFormat, setOutputFormat] = useState<"wav" | "mp3" | "flac" | "mp4">("wav");
  const [originalAudioMode, setOriginalAudioMode] = useState<"mute" | "duck">("duck");
  const [originalVolume, setOriginalVolume] = useState(0.2);
  const [normalizeLufs, setNormalizeLufs] = useState(true);

  // Browser only: the desktop app reads the video straight from disk.
  const [videoUpload, setVideoUpload] = useState<VideoUploadState | null>(null);
  const isUploadingVideo = Boolean(videoUpload && !videoUpload.error);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const videoUploadAbortRef = useRef<AbortController | null>(null);
  useEffect(() => () => videoUploadAbortRef.current?.abort(), []);

  const [previewingCueIndex, setPreviewingCueIndex] = useState<number | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const activeItem =
    queueItems.find((item) => item.id === activeItemId) ?? queueItems[0];
  const resolvedActiveId = activeItem?.id ?? "";
  const rawSrtText = activeItem?.rawSrtText ?? "";
  const cues = activeItem?.cues ?? [];
  const selectedVideo = activeItem?.video ?? null;

  const setActiveCues = (updater: SrtEntryItem[] | ((prev: SrtEntryItem[]) => SrtEntryItem[])) => {
    if (!resolvedActiveId) return;
    updateQueueItem(resolvedActiveId, (item) => ({
      ...item,
      cues: typeof updater === "function" ? updater(item.cues) : updater,
    }));
  };

  const setActiveRawSrt = (nextRaw: string) => {
    if (!resolvedActiveId) return;
    updateQueueItem(resolvedActiveId, (item) => ({
      ...item,
      rawSrtText: nextRaw,
    }));
  };

  const setActiveVideo = (nextVideo: LocalVideoFile | null) => {
    if (!resolvedActiveId) return;
    updateQueueItem(resolvedActiveId, (item) => ({
      ...item,
      video: nextVideo,
      result: nextVideo === item.video ? item.result : null,
    }));
  };

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });
  const voicesQuery = useQuery({
    queryKey: ["voices", "cloned"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices?type=cloned"),
  });

  const allModels = modelsQuery.data?.models ?? [];
  const ttsModels = sortInstalledModels(allModels.filter((m) => m.task_type === "tts"));
  const sttModels = sortInstalledModels(allModels.filter((m) => m.task_type === "stt"));
  const activeModel =
    ttsModels.find((m) => m.id === selectedModelId) ??
    ttsModels.find((m) => m.loaded) ??
    ttsModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";

  const neededModelIds = Array.from(
    new Set(
      [activeModelId, ...queueItems.map((item) => item.modelId)].filter(
        (id): id is string => Boolean(id),
      ),
    ),
  );
  const modelVoiceQueries = useQueries({
    queries: neededModelIds.map((mId) => ({
      queryKey: ["model-voices", mId],
      queryFn: () => apiFetch<ModelVoicesResponse>(`/api/v1/models/${mId}/voices`),
    })),
  });
  const presetVoicesByModel: Record<string, ModelPresetVoice[]> = {};
  const loadedModelVoiceSet = new Set<string>();
  neededModelIds.forEach((mId, idx) => {
    const q = modelVoiceQueries[idx];
    if (q?.data?.voices) presetVoicesByModel[mId] = q.data.voices;
    if (q?.isSuccess) loadedModelVoiceSet.add(mId);
  });
  const loadedVoiceSignature = neededModelIds
    .map((mId, idx) => `${mId}:${modelVoiceQueries[idx]?.isSuccess ? modelVoiceQueries[idx]?.dataUpdatedAt : 0}`)
    .join("|");
  const activeVoicesIdx = neededModelIds.indexOf(activeModelId);
  const isLoadingActiveVoices =
    activeVoicesIdx >= 0 ? Boolean(modelVoiceQueries[activeVoicesIdx]?.isFetching) : false;
  const presetVoices = presetVoicesByModel[activeModelId] ?? [];
  const voices = voicesQuery.data?.voices ?? [];

  const doesModelRequireReference = (modelId: string): boolean => {
    if (!modelId) return false;
    const model = ttsModels.find((m) => m.id === modelId);
    const presets = presetVoicesByModel[modelId] ?? [];
    return Boolean(model?.requires_reference_audio) && presets.length === 0;
  };
  const requiresReferenceVoice = doesModelRequireReference(activeModelId);
  const hasValidDefaultVoice =
    !requiresReferenceVoice || voices.some((v) => v.id === defaultVoiceId);
  const isCueVoiceValid = (item: DubQueueItem, cueVoiceId: string | null | undefined): boolean => {
    const effModelId = item.modelId || activeModelId;
    if (!doesModelRequireReference(effModelId)) return true;
    const inherited =
      !item.modelId || item.modelId === activeModelId
        ? defaultVoiceId
        : defaultVoiceId.startsWith("preset:")
          ? ""
          : defaultVoiceId;
    const effVoice = cueVoiceId || item.voiceId || inherited;
    return Boolean(effVoice && voices.some((v) => v.id === effVoice));
  };
  const isItemMissingRequiredVoice = (item: DubQueueItem): boolean =>
    item.cues.some((c) => c.text.trim() && !isCueVoiceValid(item, c.voice_id));
  const hasMissingRequiredVoice = queueItems.some((item) => isItemMissingRequiredVoice(item));

  useEffect(() => {
    const activePresets = presetVoicesByModel[activeModelId];
    if (activeModelId && loadedModelVoiceSet.has(activeModelId) && defaultVoiceId.startsWith("preset:")) {
      const validActiveIds = new Set((activePresets ?? []).map((pv) => pv.id));
      if (!validActiveIds.has(defaultVoiceId.slice("preset:".length))) {
        setDefaultVoiceId("");
      }
    }
    setQueueItems((prev) => {
      let changed = false;
      const next = prev.map((item) => {
        const effModelId = item.modelId || activeModelId;
        if (!effModelId || !loadedModelVoiceSet.has(effModelId)) return item;
        const validIds = new Set((presetVoicesByModel[effModelId] ?? []).map((pv) => pv.id));
        const isStale = (val: string | null | undefined) =>
          Boolean(val && val.startsWith("preset:") && !validIds.has(val.slice("preset:".length)));
        const itemStale = isStale(item.voiceId);
        const cuesHaveStale = item.cues.some((c) => isStale(c.voice_id));
        if (!itemStale && !cuesHaveStale) return item;
        changed = true;
        return {
          ...item,
          voiceId: itemStale ? null : item.voiceId,
          cues: cuesHaveStale
            ? item.cues.map((c) => (isStale(c.voice_id) ? { ...c, voice_id: null } : c))
            : item.cues,
        };
      });
      return changed ? next : prev;
    });
  }, [activeModelId, defaultVoiceId, loadedVoiceSignature]);

  useEffect(() => {
    if (voicesQuery.isFetching) return;
    if (activeModelId && loadedModelVoiceSet.has(activeModelId) && requiresReferenceVoice) {
      if (!voices.some((v) => v.id === defaultVoiceId)) {
        const fallback = pickReferenceVoiceId(voices, activeModel);
        if (defaultVoiceId !== fallback) {
          setDefaultVoiceId(fallback);
        }
      }
    }
    setQueueItems((prev) => {
      let changed = false;
      const next = prev.map((item) => {
        const effModelId = item.modelId || activeModelId;
        if (!effModelId || !loadedModelVoiceSet.has(effModelId)) return item;
        if (!doesModelRequireReference(effModelId)) return item;
        const inherited =
          !item.modelId || item.modelId === activeModelId
            ? defaultVoiceId
            : defaultVoiceId.startsWith("preset:")
              ? ""
              : defaultVoiceId;
        const effItemVoice = item.voiceId || inherited;
        if (effItemVoice && voices.some((v) => v.id === effItemVoice)) return item;
        if (voices.length > 0) {
          const fallback = pickReferenceVoiceId(
            voices,
            ttsModels.find((m) => m.id === effModelId),
          );
          if (item.voiceId === fallback) return item;
          changed = true;
          return { ...item, voiceId: fallback };
        }
        if (item.voiceId && item.voiceId.startsWith("preset:")) {
          changed = true;
          return { ...item, voiceId: null };
        }
        return item;
      });
      return changed ? next : prev;
    });
  }, [
    activeModelId,
    defaultVoiceId,
    loadedVoiceSignature,
    requiresReferenceVoice,
    voices,
    voicesQuery.isFetching,
  ]);

  useEffect(() => {
    const target = SAMPLE_CUES[locale];
    setQueueItems((prev) =>
      prev.map((item) => {
        if (!item.isSample) return item;
        const isUntouchedRaw = Object.values(SAMPLE_CUES).some(
          (sample) => sample.raw === item.rawSrtText,
        );
        if (!isUntouchedRaw) return item;
        return {
          ...item,
          rawSrtText: target.raw,
          cues: target.entries.map((entry) => ({ ...entry })),
        };
      }),
    );
  }, [locale]);

  const parseSrtEntries = async (textToParse: string): Promise<SrtEntryItem[]> => {
    const res = await apiFetch<{ entries: SrtEntryItem[] }>("/api/v1/dubbing/srt/parse", {
      method: "POST",
      body: JSON.stringify({ srt_text: textToParse }),
    });
    return res.entries;
  };

  const parseSrtTextIntoItem = async (
    itemId: string,
    textToParse: string,
    showToast: boolean,
  ) => {
    const entries = await parseSrtEntries(textToParse);
    updateQueueItem(itemId, (item) => ({
      ...item,
      cues: entries,
      result: null,
      status: item.status === "done" ? "idle" : item.status,
      error: null,
    }));
    setVisibleCount(CUE_PAGE_SIZE);
    setViewMode("cues");
    if (showToast) toast.success(t("toastSrtParsed"));
  };

  useEffect(() => {
    if (!pendingSrtText) return;
    const consumed = consumePendingSrt();
    if (!consumed) return;
    const targetId = nextQueueId();
    parseSrtEntries(consumed)
      .then((entries) => {
        const nextItem: DubQueueItem = {
          id: targetId,
          name: "transcript.srt",
          rawSrtText: consumed,
          cues: entries,
          video: null,
          modelId: null,
          voiceId: null,
          status: "idle",
          error: null,
          result: null,
        };
        setQueueItems((prev) => {
          const onlySample = prev.length === 1 && Boolean(prev[0].isSample);
          return onlySample ? [nextItem] : [...prev, nextItem];
        });
        setActiveItemId(targetId);
        setExpandedItemId(targetId);
        setViewMode("cues");
        setVisibleCount(CUE_PAGE_SIZE);
      })
      .catch(() => {});
  }, [consumePendingSrt, pendingSrtText]);

  const handleImportSrtFiles = async (fileList: FileList | File[]) => {
    const sorted = Array.from(fileList)
      .filter((file) => /\.(srt|txt)$/i.test(file.name) || file.type === "text/plain")
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));

    if (sorted.length === 0) return;

    try {
      const parsedItems = await Promise.all(
        sorted.map(async (file): Promise<DubQueueItem> => {
          const text = await file.text();
          const entries = await parseSrtEntries(text);
          return {
            id: nextQueueId(),
            name: file.name,
            rawSrtText: text,
            cues: entries,
            video: null,
            modelId: null,
            voiceId: null,
            status: entries.length > 0 ? "idle" : "error",
            error: entries.length > 0 ? null : t("dubEmptyCues"),
            result: null,
          };
        }),
      );

      const firstId = parsedItems[0].id;
      setQueueItems((prev) => {
        const onlyUntouchedSample =
          prev.length === 1 &&
          Boolean(prev[0].isSample) &&
          prev[0].status === "idle" &&
          prev[0].result === null;
        return onlyUntouchedSample ? parsedItems : [...prev, ...parsedItems];
      });
      setActiveItemId(firstId);
      setExpandedItemId(firstId);
      setVisibleCount(CUE_PAGE_SIZE);
      setTimingFilter("all");
      setViewMode("cues");

      toast.success(
        parsedItems.length === 1
          ? t("toastSrtParsed")
          : t("dubQueueAddedToast").replace("{count}", String(parsedItems.length)),
      );
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const parseSrtMut = useMutation({
    mutationFn: () => {
      if (!resolvedActiveId) return Promise.resolve();
      return parseSrtTextIntoItem(resolvedActiveId, rawSrtText, true);
    },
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
      const opts = { modelId: sttModels[0].id, task: "transcribe" as const };
      if (selectedVideo.uploadId) return transcribeUploadedVideo(selectedVideo.uploadId, opts);
      if (selectedVideo.path) return transcribeLocalMediaPath(selectedVideo.path, opts);
      throw new Error("No video selected");
    },
    onSuccess: async (res) => {
      if (res.srt && resolvedActiveId) {
        setActiveRawSrt(res.srt);
        await parseSrtTextIntoItem(resolvedActiveId, res.srt, false);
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

  const cancelJobMut = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const synthesizeDubItem = async (item: DubQueueItem): Promise<DubbingResult> => {
    const activeCues = item.cues.filter((c) => c.text.trim().length > 0);
    const effectiveFormat =
      outputFormat === "mp4" && !item.video ? "wav" : outputFormat;
    return apiFetch<DubbingResult>("/api/v1/dubbing/srt", {
      method: "POST",
      body: JSON.stringify({
        srt_text:
          item.id === resolvedActiveId && viewMode === "raw"
            ? item.rawSrtText
            : activeCues.length === 0
              ? item.rawSrtText
              : null,
        entries:
          (item.id !== resolvedActiveId || viewMode === "cues") && activeCues.length > 0
            ? activeCues
            : null,
        default_model_id: getEffectiveModelId(item) || null,
        default_voice_id: item.voiceId || getItemInheritedVoiceId(item) || null,
        time_stretch: timeStretch,
        max_speedup: maxSpeedup,
        normalize_lufs: normalizeLufs ? -16.0 : null,
        output_format: effectiveFormat,
        video_path: item.video?.path ?? null,
        video_upload_id: item.video?.uploadId ?? null,
        original_audio_mode: originalAudioMode,
        original_volume: originalVolume,
        output_stem: outputStemFromItem(item),
      }),
    });
  };

  const runQueueItems = async (targetIds: string[]) => {
    if (isQueueRunning || targetIds.length === 0 || !activeModelId) return;

    const targetSet = new Set(targetIds);
    setQueueCancelRequested(false);
    setIsQueueRunning(true);
    setLocalDubbingRunnerActive(true);
    setQueueItems((prev) =>
      prev.map((item) =>
        targetSet.has(item.id)
          ? { ...item, status: "queued", error: null }
          : item,
      ),
    );

    let doneCount = 0;
    let errCount = 0;
    let wasCancelled = false;

    for (const itemId of targetIds) {
      if (useDubbingStore.getState().queueCancelRequested) {
        wasCancelled = true;
        break;
      }

      const currentItem = getDubbingQueueItems().find((item) => item.id === itemId);
      if (!currentItem) continue;

      setActiveRunningItemId(itemId);
      updateQueueItem(itemId, (item) => ({
        ...item,
        status: "running",
        error: null,
      }));

      try {
        const res = await synthesizeDubItem(currentItem);
        updateQueueItem(itemId, (item) => ({
          ...item,
          status: "done",
          error: null,
          result: res,
        }));
        doneCount += 1;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const lower = msg.toLowerCase();
        if (useDubbingStore.getState().queueCancelRequested || lower.includes("cancelled")) {
          wasCancelled = true;
          updateQueueItem(itemId, (item) => ({
            ...item,
            status: item.result ? "done" : "idle",
            error: null,
          }));
          break;
        }

        const staleEngineHint =
          isTauriRuntime() &&
          (lower.includes("output_format") || lower.includes("'wav', 'mp3', 'flac'"))
            ? ` (${t("abEngineRestartHint")})`
            : "";
        updateQueueItem(itemId, (item) => ({
          ...item,
          status: "error",
          error: `${msg}${staleEngineHint}`,
        }));
        errCount += 1;
      } finally {
        useProductionProgressStore.getState().clearJob("srt_dubbing");
      }
    }

    if (wasCancelled) {
      setQueueItems((prev) =>
        prev.map((item) =>
          item.status === "queued" || item.status === "running"
            ? { ...item, status: item.result ? "done" : "idle", error: null }
            : item,
        ),
      );
      toast(t("toastProdCancelled"));
    } else if (targetIds.length === 1 && getDubbingQueueItems().length === 1) {
      if (doneCount === 1) {
        const finished = getDubbingQueueItems().find((item) => item.id === targetIds[0]);
        const failedCount = finished?.result?.failed_cues?.length ?? 0;
        if (failedCount > 0) {
          setTimingFilter("failed");
          toast.warning(
            t("dubFinishedWithFailedCuesToast").replace("{count}", String(failedCount)),
            { timeout: 8000 },
          );
        } else {
          setTimingFilter("all");
          toast.success(t("toastExportReady"));
        }
      } else {
        const failed = getDubbingQueueItems().find((item) => item.id === targetIds[0]);
        if (failed?.error) {
          toast.danger(t("toastErrorTitle"), { description: failed.error, timeout: 8000 });
        }
      }
    } else if (errCount > 0) {
      toast.warning(
        t("dubQueueFinishedWithErrorsToast")
          .replace("{done}", String(doneCount))
          .replace("{errors}", String(errCount)),
        { timeout: 8000 },
      );
    } else if (doneCount > 0) {
      toast.success(
        t("dubQueueFinishedToast").replace("{done}", String(doneCount)),
      );
    }

    setLocalDubbingRunnerActive(false);
    setActiveRunningItemId(null);
    setIsQueueRunning(false);
    setQueueCancelRequested(false);
  };

  const patchCuesForItem = async (item: DubQueueItem, targetCues: SrtEntryItem[]) => {
    const sessionId = item.result?.session_id;
    if (!sessionId || isQueueRunning || patchingState || targetCues.length === 0) return;

    setPatchingState({
      itemId: item.id,
      indices: new Set(targetCues.map((c) => c.index)),
    });
    setLocalDubbingRunnerActive(true);
    try {
      const modelId = getEffectiveModelId(item) || null;
      const inheritedVoice = item.voiceId || getItemInheritedVoiceId(item) || null;
      const res = await patchDubbingCues({
        session_id: sessionId,
        cues: targetCues.map((c) => ({
          index: c.index,
          text: c.text,
          voice_id: c.voice_id || inheritedVoice,
          model_id: modelId,
          speed: c.speed,
        })),
      });
      updateQueueItem(item.id, (prev) => {
        if (!prev.result) return prev;
        return {
          ...prev,
          result: {
            ...prev.result,
            session_id: res.session_id,
            revision: res.revision,
            audio_url: res.audio_url,
            video_url: res.video_url,
            duration_sec: res.duration_sec,
            timing_report: res.timing_report,
            failed_cues: res.failed_cues,
          },
        };
      });
      const patchedCount = res.patched_indices.length;
      const stillFailedCount = res.still_failed_cues.length;
      if (stillFailedCount === 0) {
        if ((res.failed_cues?.length ?? 0) === 0 && timingFilter === "failed") {
          setTimingFilter("all");
        }
        toast.success(
          t("dubPatchSuccessToast").replace("{count}", String(patchedCount)),
        );
      } else if (patchedCount > 0) {
        toast.warning(
          t("dubPatchPartialToast")
            .replace("{patched}", String(patchedCount))
            .replace("{failed}", String(stillFailedCount)),
          { timeout: 8000 },
        );
      } else {
        const firstErr = res.still_failed_cues[0]?.error || t("toastErrorTitle");
        toast.danger(t("toastErrorTitle"), { description: firstErr, timeout: 8000 });
      }
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 8000,
      });
    } finally {
      useProductionProgressStore.getState().clearJob("srt_dubbing");
      setLocalDubbingRunnerActive(false);
      setPatchingState(null);
    }
  };

  const handleCancelActiveRun = () => {
    setQueueCancelRequested(true);
    if (dubProgress?.jobId) {
      cancelJobMut.mutate(dubProgress.jobId);
    }
  };

  const handlePrimaryExport = () => {
    if (queueItems.length > 1) {
      const pendingOrFailed = queueItems
        .filter((item) => item.status !== "done")
        .map((item) => item.id);
      const targets =
        pendingOrFailed.length > 0
          ? pendingOrFailed
          : queueItems.map((item) => item.id);
      void runQueueItems(targets);
      return;
    }
    if (resolvedActiveId) {
      void runQueueItems([resolvedActiveId]);
    }
  };

  const downloadAllZipMut = useMutation({
    mutationFn: async () => {
      const doneItems = queueItems.filter(
        (item): item is DubQueueItem & { result: DubbingResult } =>
          item.status === "done" && Boolean(item.result?.filename),
      );
      if (doneItems.length === 0) throw new Error("No finished files to export");
      const allHavePackages = doneItems.every((item) => Boolean(item.result.package_zip_filename));
      const bundled = allHavePackages
        ? await bundleDubbingZip({
            packages: doneItems.map((item) => ({
              package_zip_filename: item.result.package_zip_filename!,
              folder_name:
                item.result.folder_name ||
                item.name.replace(/\.srt$/i, "").trim() ||
                "dubbed",
            })),
          })
        : await bundleDubbingZip({
            files: doneItems.map((item) => ({
              output_filename: item.result.filename!,
              archive_name: item.result.download_filename || item.result.filename!,
            })),
          });
      await downloadEngineFile(`${baseUrl}${bundled.zip_url}`, bundled.filename);
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const saveAllFolderMut = useMutation({
    mutationFn: async () => {
      const doneItems = queueItems.filter(
        (item): item is DubQueueItem & { result: DubbingResult } =>
          item.status === "done" && Boolean(item.result?.audio_url),
      );
      if (doneItems.length === 0) throw new Error("No finished files to export");
      const allHavePackages = doneItems.every((item) => Boolean(item.result.package_zip_filename));
      let res: { saved: boolean; folder: string | null; count: number };
      if (allHavePackages) {
        const bundled = await bundleDubbingZip({
          packages: doneItems.map((item) => ({
            package_zip_filename: item.result.package_zip_filename!,
            folder_name:
              item.result.folder_name ||
              item.name.replace(/\.srt$/i, "").trim() ||
              "dubbed",
          })),
        });
        res = await saveEngineZipToFolder(`${baseUrl}${bundled.zip_url}`);
      } else {
        res = await saveEngineFilesToFolder(
          doneItems.map((item) => ({
            url: `${baseUrl}${item.result.video_url || item.result.audio_url}`,
            filename: item.result.download_filename || item.result.filename || "dubbed.wav",
          })),
        );
      }
      if (res.saved && res.folder) {
        toast.success(t("dubQueueSavedFolderToast").replace("{count}", String(doneItems.length)), {
          description: res.folder,
        });
        tauriInvoke("open_folder", { path: res.folder }).catch(() => {});
      }
      return res;
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const previewCueMut = useMutation({
    mutationFn: async ({
      cue,
      modelId,
      voiceId,
    }: {
      cue: SrtEntryItem;
      modelId: string;
      voiceId: string | null;
    }) => {
      if (!modelId) throw new Error(t("noTtsModels"));
      setPreviewingCueIndex(cue.index);
      return apiFetch<{ audio_url: string }>("/api/v1/tts/generate", {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          voice_id: voiceId,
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

  const handleUploadVideo = async (itemId: string, file: File) => {
    const problem = dubVideoProblem(file);
    if (problem) {
      setVideoUpload({ itemId, file, progress: 0, error: problem, canRetry: false });
      return;
    }
    const controller = new AbortController();
    videoUploadAbortRef.current = controller;
    setVideoUpload({ itemId, file, progress: 0, error: null, canRetry: true });
    try {
      const uploaded = await uploadDubVideo(file, {
        signal: controller.signal,
        onProgress: (progress) => setVideoUpload((prev) => prev && { ...prev, progress }),
      });
      setVideoUpload(null);
      if (!getDubbingQueueItems().some((item) => item.id === itemId)) return;
      updateQueueItem(itemId, (item) => ({
        ...item,
        video: { uploadId: uploaded.video_upload_id, name: uploaded.name, size: uploaded.size },
        result: null,
      }));
      setOutputFormat("mp4");
    } catch (err) {
      if (controller.signal.aborted) {
        setVideoUpload(null);
        return;
      }
      const error = err instanceof Error ? err.message : String(err);
      setVideoUpload((prev) => prev && { ...prev, error });
    }
  };

  const handlePickVideo = async () => {
    if (!isTauriRuntime()) {
      videoInputRef.current?.click();
      return;
    }
    try {
      const picked = await tauriInvoke<LocalVideoFile | null>("pick_media_file", {
        mediaKind: "video",
      });
      if (picked) {
        setActiveVideo(picked);
        setOutputFormat("mp4");
      }
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

function summarizeTimingReport(reportList?: DubTimingReportItem[]) {
  const byIndex = new Map<number, DubTimingReportItem>();
  let onTime = 0;
  let spedUp = 0;
  let drifted = 0;
  for (const rep of reportList ?? []) {
    byIndex.set(rep.index, rep);
    if (rep.drift_sec > 0.1) drifted += 1;
    else onTime += 1;
    if (rep.tempo > 1.02) spedUp += 1;
  }
  return { byIndex, onTime, spedUp, drifted };
}

  const getEffectiveModelId = (item: DubQueueItem): string => item.modelId || activeModelId;

  const getItemPresetVoices = (item: DubQueueItem): ModelPresetVoice[] =>
    presetVoicesByModel[getEffectiveModelId(item)] ?? [];

  const getItemInheritedVoiceId = (item: DubQueueItem): string => {
    if (!item.modelId || item.modelId === activeModelId) return defaultVoiceId;
    return defaultVoiceId.startsWith("preset:") ? "" : defaultVoiceId;
  };

  const resolveVoiceDisplayName = (
    voiceVal: string | null,
    modelPresets: ModelPresetVoice[] = presetVoices,
  ): string | null => {
    if (!voiceVal) return null;
    if (voiceVal.startsWith("preset:")) {
      const rawId = voiceVal.slice("preset:".length);
      return modelPresets.find((pv) => pv.id === rawId)?.name ?? null;
    }
    return voices.find((v) => v.id === voiceVal)?.name ?? null;
  };

  const inheritModelLabel = activeModel
    ? t("dubModelInheritNamed").replace("{model}", shortRepoName(activeModel.hf_repo_id))
    : t("dubModelInherit");

  const getItemInheritVoiceLabel = (item: DubQueueItem): string => {
    const inheritedName = resolveVoiceDisplayName(
      getItemInheritedVoiceId(item),
      getItemPresetVoices(item),
    );
    return inheritedName
      ? t("abChapterVoiceInheritNamed").replace("{voice}", inheritedName)
      : t("dubCueVoiceInherit");
  };

  const getCueInheritVoiceLabel = (item: DubQueueItem): string => {
    const inheritedName = resolveVoiceDisplayName(
      item.voiceId || getItemInheritedVoiceId(item),
      getItemPresetVoices(item),
    );
    return inheritedName
      ? t("abChapterVoiceInheritNamed").replace("{voice}", inheritedName)
      : t("dubCueVoiceInherit");
  };

  const handleChangeItemModel = (itemId: string, nextModelId: string | null) => {
    updateQueueItem(itemId, (prev) => {
      const prevEffective = prev.modelId || activeModelId;
      const nextEffective = nextModelId || activeModelId;
      if (prevEffective === nextEffective) {
        return { ...prev, modelId: nextModelId };
      }
      return {
        ...prev,
        modelId: nextModelId,
        voiceId: prev.voiceId?.startsWith("preset:") ? null : prev.voiceId,
        cues: prev.cues.map((c) =>
          c.voice_id?.startsWith("preset:") ? { ...c, voice_id: null } : c,
        ),
      };
    });
  };

  const customModelFileCount = queueItems.filter((item) => Boolean(item.modelId)).length;
  const customVoiceCueCount = cues.filter((c) => Boolean(c.voice_id)).length;
  const customVoiceFileCount = queueItems.filter(
    (item) => Boolean(item.voiceId) || item.cues.some((c) => Boolean(c.voice_id)),
  ).length;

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

  const pendingQueueCount = queueItems.filter((item) => item.status !== "done").length;
  const primaryButtonLabel = (() => {
    if (queueItems.length > 1) {
      const runCount = pendingQueueCount > 0 ? pendingQueueCount : queueItems.length;
      return t("dubQueueRunBtn").replace("{count}", String(runCount));
    }
    return outputFormat === "mp4" ? t("dubExportVideoBtn") : t("dubExportAudioBtn");
  })();

  const hasRunnableContent =
    queueItems.length > 1
      ? queueItems.some((item) => item.cues.length > 0 || item.rawSrtText.trim().length > 0)
      : cues.length > 0 || rawSrtText.trim().length > 0;

  const renderItemOutput = (item: DubQueueItem) => {
    const res = item.result;
    if (!res) return null;

    const { onTime: itemOnTime, spedUp: itemSpedUp, drifted: itemDrifted } =
      summarizeTimingReport(res.timing_report);

    return (
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <Chip size="sm" variant="soft" color="success">
              {t("dubSummaryOnTime").replace("{count}", String(itemOnTime))}
            </Chip>
            {itemSpedUp > 0 && (
              <Chip size="sm" variant="soft" color="warning">
                {t("dubSummarySpedUp").replace("{count}", String(itemSpedUp))}
              </Chip>
            )}
            {itemDrifted > 0 && (
              <Chip size="sm" variant="soft" color="danger">
                {t("dubSummaryDrifted").replace("{count}", String(itemDrifted))}
              </Chip>
            )}
            {(res.failed_cues?.length ?? 0) > 0 && (
              <button
                type="button"
                onClick={() => {
                  setTimingFilter("failed");
                  setVisibleCount(CUE_PAGE_SIZE);
                }}
                className="cursor-pointer"
              >
                <Chip size="sm" variant="soft" color="danger">
                  {t("dubSummarySkippedFailed").replace(
                    "{count}",
                    String(res.failed_cues?.length ?? 0),
                  )}
                </Chip>
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {res.package_zip_url && (
              <Button
                variant="secondary"
                size="sm"
                onPress={() =>
                  downloadEngineFile(
                    `${baseUrl}${res.package_zip_url}`,
                    res.package_download_filename ||
                      `${res.folder_name || "dubbed"}.zip`,
                  ).catch((err) => {
                    toast.danger(t("toastErrorTitle"), {
                      description: err instanceof Error ? err.message : String(err),
                      timeout: 6000,
                    });
                  })
                }
              >
                <Archive className="h-3.5 w-3.5" />
                {t("dubDownloadPackageZipBtn")}
              </Button>
            )}

            {res.is_video && (
              <Button
                variant="primary"
                size="sm"
                onPress={() =>
                  downloadEngineFile(
                    `${baseUrl}${res.video_url || res.audio_url}`,
                    res.download_filename || res.filename || "dubbed.mp4",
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
        </div>

        {res.is_video ? (
          <video
            controls
            src={`${baseUrl}${res.video_url || res.audio_url}`}
            className="max-h-52 w-full rounded-xl bg-black"
          />
        ) : (
          <AudioPlayerBar
            variant="docked"
            src={`${baseUrl}${res.audio_url}`}
            title={!item.isSample ? item.name : t("navDubbing")}
            subtitle={`${res.duration_sec.toFixed(1)}s`}
            downloadName={res.download_filename || res.filename}
          />
        )}
      </div>
    );
  };

  const renderItemWorkbench = (item: DubQueueItem, boundedScroll: boolean) => {
    const { byIndex: itemTimingMap, spedUp: itemSpedUp, drifted: itemDrifted } =
      summarizeTimingReport(item.result?.timing_report);
    const failedCueMap = new Map<number, string>(
      (item.result?.failed_cues ?? []).map((f) => [f.index, f.error]),
    );
    const failedCuesList = item.cues.filter((c) => failedCueMap.has(c.index));
    const hasSession = Boolean(item.result?.session_id);
    const isPatchingThisItem = patchingState?.itemId === item.id;
    const isPatchingBatch =
      isPatchingThisItem && (patchingState?.indices.size ?? 0) > 1;
    const q = searchQuery.trim().toLowerCase();
    const itemFilteredCues = item.cues.filter((cue) => {
      if (q && !cue.text.toLowerCase().includes(q)) return false;
      if (timingFilter === "failed") return failedCueMap.has(cue.index);
      const rep = itemTimingMap.get(cue.index);
      if (timingFilter === "spedUp") return Boolean(rep && rep.tempo > 1.02);
      if (timingFilter === "drifted") return Boolean(rep && rep.drift_sec > 0.1);
      return true;
    });
    const itemDisplayedCues = itemFilteredCues.slice(0, visibleCount);
    const itemHasMoreCues = itemFilteredCues.length > visibleCount;

    return (
      <div className="space-y-3">
        {item.video && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-separator bg-surface-secondary/50 px-3.5 py-2.5 text-xs">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <Film className="h-4 w-4 shrink-0 text-accent" />
              <span className="truncate font-medium text-foreground">{item.video.name}</span>
              <Chip size="sm" variant="soft" color="default">
                {formatBytes(item.video.size)}
              </Chip>
              {item.video.path && (
                <Chip size="sm" variant="soft" color="accent">
                  {t("sttDirectLocalBadge")}
                </Chip>
              )}
            </div>
            <Button
              isIconOnly
              variant="ghost"
              aria-label={t("dubRemoveVideoBtn")}
              onPress={() => {
                updateQueueItem(item.id, (prev) => ({
                  ...prev,
                  video: null,
                  result: null,
                }));
                if (outputFormat === "mp4") setOutputFormat("wav");
              }}
            >
              <X className="h-4 w-4" />
            </Button>
          </div>
        )}

        {viewMode === "raw" ? (
          <div className="flex flex-col gap-3">
            <TextArea
              rows={boundedScroll ? 8 : 12}
              fullWidth
              variant="secondary"
              aria-label="SRT subtitle text"
              value={item.rawSrtText}
              onChange={(e) =>
                updateQueueItem(item.id, (prev) => ({
                  ...prev,
                  rawSrtText: e.target.value,
                }))
              }
              className="flex-1 font-mono text-xs leading-relaxed"
            />
            <div className="flex justify-end">
              <Button
                variant="secondary"
                isPending={parseSrtMut.isPending}
                onPress={() => parseSrtTextIntoItem(item.id, item.rawSrtText, true)}
              >
                {t("parseSrtBtn")}
              </Button>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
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

              {(itemTimingMap.size > 0 || failedCueMap.size > 0) && (
                <div className="flex flex-wrap items-center gap-1">
                  <Button
                    variant={timingFilter === "all" ? "primary" : "secondary"}
                    onPress={() => {
                      setTimingFilter("all");
                      setVisibleCount(CUE_PAGE_SIZE);
                    }}
                  >
                    {t("dubFilterAll")}
                  </Button>
                  {failedCueMap.size > 0 && (
                    <Button
                      variant={timingFilter === "failed" ? "danger" : "danger-soft"}
                      onPress={() => {
                        setTimingFilter("failed");
                        setVisibleCount(CUE_PAGE_SIZE);
                      }}
                    >
                      {`${t("dubFilterFailed")} (${failedCueMap.size})`}
                    </Button>
                  )}
                  <Button
                    variant={timingFilter === "spedUp" ? "primary" : "secondary"}
                    onPress={() => {
                      setTimingFilter("spedUp");
                      setVisibleCount(CUE_PAGE_SIZE);
                    }}
                  >
                    {`${t("dubFilterSpedUp")} (${itemSpedUp})`}
                  </Button>
                  <Button
                    variant={timingFilter === "drifted" ? "primary" : "secondary"}
                    onPress={() => {
                      setTimingFilter("drifted");
                      setVisibleCount(CUE_PAGE_SIZE);
                    }}
                  >
                    {`${t("dubFilterDrifted")} (${itemDrifted})`}
                  </Button>
                  {failedCuesList.length > 0 && hasSession && (
                    <Button
                      variant="danger"
                      isPending={isPatchingBatch}
                      isDisabled={isQueueRunning || Boolean(patchingState)}
                      onPress={() => void patchCuesForItem(item, failedCuesList)}
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      {t("dubRetryAllFailedBtn").replace(
                        "{count}",
                        String(failedCuesList.length),
                      )}
                    </Button>
                  )}
                </div>
              )}

              <Button
                variant="secondary"
                onPress={() => {
                  const lastEnd = item.cues.length > 0 ? item.cues[item.cues.length - 1].end_sec : 0;
                  const nextIdx = item.cues.length > 0 ? item.cues[item.cues.length - 1].index + 1 : 1;
                  updateQueueItem(item.id, (prev) => ({
                    ...prev,
                    cues: [
                      ...prev.cues,
                      {
                        index: nextIdx,
                        start_sec: Number((lastEnd + 0.3).toFixed(2)),
                        end_sec: Number((lastEnd + 2.8).toFixed(2)),
                        text: "",
                        voice_id: null,
                        speed: 1.0,
                      },
                    ],
                  }));
                }}
              >
                <Plus className="h-4 w-4" />
                {t("dubAddCueBtn")}
              </Button>
            </div>

            {item.cues.length === 0 ? (
              <div className="rounded-xl border border-dashed border-separator py-10 text-center text-xs text-muted">
                {t("dubEmptyCues")}
              </div>
            ) : (
              <div
                className={
                  boundedScroll ? "max-h-[44vh] space-y-2 overflow-y-auto pr-1" : "space-y-2"
                }
              >
                {itemDisplayedCues.map((entry) => {
                  const cuePos = item.cues.findIndex((c) => c.index === entry.index);
                  const report = itemTimingMap.get(entry.index);
                  const failedError = failedCueMap.get(entry.index);
                  const isPlayingThis = previewingCueIndex === entry.index;
                  const isPatchingThisCue =
                    isPatchingThisItem && Boolean(patchingState?.indices.has(entry.index));
                  return (
                    <div
                      key={entry.index}
                      className={`space-y-2 rounded-xl border p-3 ${
                        failedError
                          ? "border-danger/60 bg-danger/5"
                          : "border-separator bg-surface"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono tabular-nums text-muted">
                          <span className="font-semibold text-foreground">#{entry.index}</span>
                          <span>
                            {formatCueTimestamp(entry.start_sec)} →{" "}
                            {formatCueTimestamp(entry.end_sec)}
                          </span>
                          <span>({(entry.end_sec - entry.start_sec).toFixed(1)}s)</span>
                          {failedError && (
                            <Chip size="sm" variant="soft" color="danger">
                              {t("dubCueFailedBadge")}
                            </Chip>
                          )}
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
                          <VoiceProfilePicker
                            variant="compact"
                            surface="secondary"
                            className="w-48 max-md:w-40"
                            label={t("selectVoice")}
                            value={entry.voice_id ?? "__inherit__"}
                            defaultOptionValue="__inherit__"
                            defaultOptionLabel={getCueInheritVoiceLabel(item)}
                            inheritedVoiceValue={item.voiceId || getItemInheritedVoiceId(item)}
                            onChange={(val) => {
                              if (cuePos === -1) return;
                              updateQueueItem(item.id, (prev) => {
                                const next = [...prev.cues];
                                next[cuePos] = {
                                  ...entry,
                                  voice_id: val === "__inherit__" || !val ? null : val,
                                };
                                return { ...prev, cues: next };
                              });
                            }}
                            allowDefaultOption={
                              !doesModelRequireReference(getEffectiveModelId(item)) ||
                              voices.some(
                                (v) => v.id === (item.voiceId || getItemInheritedVoiceId(item)),
                              )
                            }
                            modelId={getEffectiveModelId(item)}
                            presetVoices={getItemPresetVoices(item)}
                            savedVoices={voices}
                          />

                          <Button
                            isIconOnly
                            variant="secondary"
                            aria-label={t("dubPreviewCue")}
                            isDisabled={
                              !getEffectiveModelId(item) ||
                              !entry.text.trim() ||
                              !isCueVoiceValid(item, entry.voice_id)
                            }
                            isPending={previewCueMut.isPending && isPlayingThis}
                            onPress={() => {
                              if (isPlayingThis && previewAudioRef.current && !previewAudioRef.current.paused) {
                                previewAudioRef.current.pause();
                                setPreviewingCueIndex(null);
                                return;
                              }
                              previewCueMut.mutate({
                                cue: entry,
                                modelId: getEffectiveModelId(item),
                                voiceId:
                                  entry.voice_id ||
                                  item.voiceId ||
                                  getItemInheritedVoiceId(item) ||
                                  null,
                              });
                            }}
                          >
                            {isPlayingThis && !previewCueMut.isPending ? (
                              <Pause className="h-4 w-4" />
                            ) : (
                              <Play className="h-4 w-4" />
                            )}
                          </Button>

                          {hasSession &&
                            (failedError ? (
                              <Button
                                size="sm"
                                variant="danger-soft"
                                isPending={isPatchingThisCue}
                                isDisabled={
                                  isQueueRunning || Boolean(patchingState) || !entry.text.trim()
                                }
                                onPress={() => void patchCuesForItem(item, [entry])}
                              >
                                <RotateCcw className="h-3.5 w-3.5" />
                                {t("dubRetryCueBtn")}
                              </Button>
                            ) : (
                              <Tooltip delay={200}>
                                <Button
                                  isIconOnly
                                  variant="secondary"
                                  aria-label={t("dubRepatchCueTooltip")}
                                  isPending={isPatchingThisCue}
                                  isDisabled={
                                    isQueueRunning || Boolean(patchingState) || !entry.text.trim()
                                  }
                                  onPress={() => void patchCuesForItem(item, [entry])}
                                >
                                  <RotateCcw className="h-4 w-4" />
                                </Button>
                                <Tooltip.Content>{t("dubRepatchCueTooltip")}</Tooltip.Content>
                              </Tooltip>
                            ))}

                          <Button
                            isIconOnly
                            variant="ghost"
                            aria-label={t("deleteBtn")}
                            onPress={() =>
                              updateQueueItem(item.id, (prev) => ({
                                ...prev,
                                cues: prev.cues.filter((c) => c.index !== entry.index),
                              }))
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
                          updateQueueItem(item.id, (prev) => {
                            const next = [...prev.cues];
                            next[cuePos] = { ...entry, text: e.target.value };
                            return { ...prev, cues: next };
                          });
                        }}
                      />
                      {failedError && (
                        <p className="text-[11px] leading-snug text-danger">{failedError}</p>
                      )}
                    </div>
                  );
                })}

                {itemHasMoreCues && (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() =>
                      setVisibleCount((prev) =>
                        Math.min(prev + CUE_PAGE_SIZE, itemFilteredCues.length),
                      )
                    }
                  >
                    {t("sttShowMoreSegments")
                      .replace(
                        "{step}",
                        String(Math.min(CUE_PAGE_SIZE, itemFilteredCues.length - visibleCount)),
                      )
                      .replace("{shown}", String(itemDisplayedCues.length))
                      .replace("{total}", String(itemFilteredCues.length))}
                  </Button>
                )}
              </div>
            )}
          </div>
        )}

        {boundedScroll && item.result && (
          <div className="rounded-xl border border-separator bg-surface p-3">
            {renderItemOutput(item)}
          </div>
        )}
      </div>
    );
  };

  const activeRunningItem = queueItems.find((item) => item.id === activeRunningItemId);

  return (
    <div className="flex min-h-0 flex-1 flex-col max-lg:overflow-y-auto lg:flex-row">
      <audio
        ref={previewAudioRef}
        onEnded={() => setPreviewingCueIndex(null)}
        onPause={() => setPreviewingCueIndex(null)}
        className="hidden"
      />

      {/* Left Pane: Multi-SRT Queue + Video + Cue Workbench + Output Player */}
      <section
        onDragOver={(e) => {
          if (e.dataTransfer.types.includes("Files")) {
            e.preventDefault();
            setIsDraggingSrt(true);
          }
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setIsDraggingSrt(false);
          }
        }}
        onDrop={(e) => {
          e.preventDefault();
          setIsDraggingSrt(false);
          if (e.dataTransfer.files?.length) {
            void handleImportSrtFiles(e.dataTransfer.files);
          }
        }}
        className={`flex min-h-0 min-w-0 flex-1 flex-col max-lg:flex-none transition-colors ${
          isDraggingSrt ? "bg-accent/5 ring-2 ring-inset ring-accent/40" : ""
        }`}
      >
        {/* Top Action Bar */}
        <div className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-separator px-6 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-[var(--radius-field)] border border-separator bg-surface-secondary px-4 text-sm font-medium text-foreground transition-colors hover:bg-surface-tertiary">
              <Upload className="h-4 w-4" />
              <span>{t("uploadSrtBtn")}</span>
              <input
                type="file"
                multiple
                accept=".srt,text/plain"
                className="hidden"
                onChange={(e) => {
                  const files = e.target.files;
                  if (files && files.length > 0) {
                    void handleImportSrtFiles(files);
                  }
                  e.target.value = "";
                }}
              />
            </label>

            <input
              ref={videoInputRef}
              type="file"
              accept={DUB_VIDEO_EXTENSIONS.map((ext) => `.${ext}`).join(",")}
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file && resolvedActiveId) void handleUploadVideo(resolvedActiveId, file);
                e.target.value = "";
              }}
            />
            <Button variant="secondary" isDisabled={isUploadingVideo} onPress={handlePickVideo}>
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
          {videoUpload && !videoUpload.error && (
            <div className="space-y-1.5 rounded-xl border border-separator bg-surface-secondary/50 px-3.5 py-2.5">
              <div className="flex items-center justify-between gap-3 text-xs">
                <span className="min-w-0 truncate font-medium text-foreground">
                  {t("dubUploadingVideo").replace("{name}", () => videoUpload.file.name)}
                </span>
                <span className="shrink-0 text-muted tabular-nums">
                  {formatBytes(videoUpload.file.size * videoUpload.progress)} /{" "}
                  {formatBytes(videoUpload.file.size)} · {Math.round(videoUpload.progress * 100)}%
                </span>
              </div>
              <div className="flex items-center gap-3">
                <div
                  role="progressbar"
                  aria-label={t("dubUploadingVideo").replace("{name}", () => videoUpload.file.name)}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(videoUpload.progress * 100)}
                  className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-tertiary"
                >
                  <div
                    className="h-full rounded-full bg-accent transition-[width] duration-200"
                    style={{ width: `${Math.max(2, videoUpload.progress * 100)}%` }}
                  />
                </div>
                <Button
                  size="sm"
                  variant="danger-soft"
                  onPress={() => videoUploadAbortRef.current?.abort()}
                >
                  <Square className="h-3.5 w-3.5" />
                  {t("cancelBtn")}
                </Button>
              </div>
            </div>
          )}
          {videoUpload?.error && (
            <Alert status="danger">
              <Alert.Indicator />
              <Alert.Content>
                <Alert.Title className="break-all">{videoUpload.file.name}</Alert.Title>
                <Alert.Description>{videoUpload.error}</Alert.Description>
              </Alert.Content>
              <div className="flex shrink-0 gap-1.5">
                {videoUpload.canRetry && (
                  <Button
                    size="sm"
                    variant="secondary"
                    onPress={() => void handleUploadVideo(videoUpload.itemId, videoUpload.file)}
                  >
                    {t("toastRetryBtn")}
                  </Button>
                )}
                <Button
                  isIconOnly
                  size="sm"
                  variant="ghost"
                  aria-label={t("cancelBtn")}
                  onPress={() => setVideoUpload(null)}
                >
                  <X className="h-4 w-4" />
                </Button>
              </div>
            </Alert>
          )}
          {Boolean(dubProgress) && !isQueueRunning && (
            <div className="rounded-xl border border-accent/40 bg-accent/5 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <Spinner size="sm" color="accent" />
                  <div>
                    <div className="text-sm font-medium text-foreground">
                      {t("dubBgRunningTitle")}
                      {dubProgress?.outputStem ? ` · ${dubProgress.outputStem}` : ""}
                    </div>
                    <div className="text-xs text-muted">{t("dubBgRunningHint")}</div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Chip size="sm" variant="soft" color="accent">
                    {dubPendingLabel} · {Math.round((dubProgress?.progress ?? 0) * 100)}%
                  </Chip>
                  <Button
                    size="sm"
                    variant="danger-soft"
                    isPending={cancelJobMut.isPending}
                    onPress={handleCancelActiveRun}
                  >
                    <Square className="h-3.5 w-3.5" />
                    {t("cancelBtn")}
                  </Button>
                </div>
              </div>
              <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-surface-secondary">
                <div
                  className="h-full rounded-full bg-accent transition-[width] duration-200"
                  style={{
                    width: `${Math.min(100, Math.max(2, Math.round((dubProgress?.progress ?? 0) * 100)))}%`,
                  }}
                />
              </div>
            </div>
          )}

          {(() => {
            const knownUrls = new Set(
              queueItems.map((it) => it.result?.audio_url).filter(Boolean),
            );
            const recoveredJobs = (engineJobsQuery.data ?? []).filter(
              (job): job is EngineJobItem & { result: DubbingResult } =>
                job.job_type === "srt_dubbing" &&
                job.status === "completed" &&
                Boolean(job.result?.audio_url) &&
                !knownUrls.has(String(job.result?.audio_url)) &&
                !dismissedRecentJobIds.includes(job.id),
            );
            if (recoveredJobs.length === 0) return null;
            return (
              <div className="space-y-2.5 rounded-xl border border-border bg-surface p-3.5">
                <div>
                  <div className="text-sm font-medium text-foreground">
                    {t("dubRecentOutputsTitle")}
                  </div>
                  <div className="text-xs text-muted">{t("dubRecentOutputsHint")}</div>
                </div>
                <div className="space-y-2.5">
                  {recoveredJobs.map((job) => {
                    const res = job.result;
                    const displayName =
                      res.download_filename ||
                      res.filename ||
                      job.meta?.output_stem ||
                      "dubbed";
                    return (
                      <div
                        key={job.id}
                        className="space-y-2 rounded-lg border border-border bg-surface-secondary p-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-medium text-foreground">
                              {displayName}
                            </span>
                            {typeof res.duration_sec === "number" && (
                              <Chip size="sm" variant="soft" color="default">
                                {res.duration_sec.toFixed(1)}s
                              </Chip>
                            )}
                            {typeof res.cues_count === "number" && (
                              <Chip size="sm" variant="soft" color="success">
                                {res.cues_count} cues
                              </Chip>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5">
                            <Button
                              size="sm"
                              variant="primary"
                              onPress={() =>
                                downloadEngineFile(
                                  `${baseUrl}${res.video_url || res.audio_url}`,
                                  displayName,
                                ).catch((err) => {
                                  toast.danger(t("toastErrorTitle"), {
                                    description:
                                      err instanceof Error ? err.message : String(err),
                                    timeout: 6000,
                                  });
                                })
                              }
                            >
                              <Download className="h-3.5 w-3.5" />
                              {res.is_video
                                ? t("dubDownloadVideoBtn")
                                : t("downloadAudio")}
                            </Button>
                            <Button
                              isIconOnly
                              size="sm"
                              variant="ghost"
                              aria-label={t("cancelBtn")}
                              onPress={() => dismissRecentJob(job.id)}
                            >
                              <X className="h-3.5 w-3.5" />
                            </Button>
                          </div>
                        </div>
                        {res.is_video ? (
                          <video
                            controls
                            src={`${baseUrl}${res.video_url || res.audio_url}`}
                            className="max-h-52 w-full rounded-lg bg-black"
                          />
                        ) : (
                          <AudioPlayerBar
                            variant="docked"
                            src={`${baseUrl}${res.audio_url}`}
                            title={displayName}
                            subtitle={
                              typeof res.duration_sec === "number"
                                ? `${res.duration_sec.toFixed(1)}s`
                                : undefined
                            }
                            downloadName={displayName}
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })()}

          {queueItems.length > 1 ? (
            <DubQueuePanel
              items={queueItems}
              expandedItemId={expandedItemId}
              isQueueRunning={isQueueRunning}
              activeRunningItemId={activeRunningItemId}
              dubProgress={dubProgress}
              isBundlingZip={downloadAllZipMut.isPending}
              isSavingFolder={saveAllFolderMut.isPending}
              ttsModels={ttsModels}
              defaultModelId={activeModelId}
              inheritModelLabel={inheritModelLabel}
              savedVoices={voices}
              getItemPresetVoices={getItemPresetVoices}
              getItemInheritedVoiceId={getItemInheritedVoiceId}
              getItemInheritVoiceLabel={getItemInheritVoiceLabel}
              allowItemInheritVoice={(item) =>
                !doesModelRequireReference(getEffectiveModelId(item)) ||
                voices.some((v) => v.id === getItemInheritedVoiceId(item))
              }
              isItemMissingVoice={isItemMissingRequiredVoice}
              onChangeItemModel={handleChangeItemModel}
              onChangeItemVoice={(itemId, voiceId) =>
                updateQueueItem(itemId, (item) => ({ ...item, voiceId }))
              }
              onToggleExpand={(id) => {
                setExpandedItemId((prev) => (prev === id ? null : id));
                if (resolvedActiveId !== id) {
                  setActiveItemId(id);
                  setTimingFilter("all");
                  setVisibleCount(CUE_PAGE_SIZE);
                }
              }}
              renderExpandedContent={(item) => renderItemWorkbench(item, true)}
              onDownloadItem={(item) => {
                const res = item.result;
                if (!res) return;
                const url = res.package_zip_url
                  ? `${baseUrl}${res.package_zip_url}`
                  : `${baseUrl}${res.video_url || res.audio_url}`;
                const name = res.package_zip_url
                  ? res.package_download_filename || `${res.folder_name || "dubbed"}.zip`
                  : res.download_filename || res.filename || "dubbed.wav";
                downloadEngineFile(url, name).catch((err) => {
                  toast.danger(t("toastErrorTitle"), {
                    description: err instanceof Error ? err.message : String(err),
                    timeout: 6000,
                  });
                });
              }}
              onRetryItem={(itemId) => void runQueueItems([itemId])}
              onRemoveItem={(itemId) => {
                setQueueItems((prev) => {
                  const next = prev.filter((item) => item.id !== itemId);
                  if (next.length === 0) {
                    const fresh = createSampleQueueItem(locale);
                    setActiveItemId(fresh.id);
                    setExpandedItemId(null);
                    return [fresh];
                  }
                  if (itemId === resolvedActiveId) {
                    setActiveItemId(next[0].id);
                  }
                  setExpandedItemId((curr) => (curr === itemId ? next[0].id : curr));
                  return next;
                });
              }}
              onDownloadAllZip={() => downloadAllZipMut.mutate()}
              onSaveAllToFolder={() => saveAllFolderMut.mutate()}
              onClearQueue={() => {
                const fresh = createSampleQueueItem(locale);
                setQueueItems([fresh]);
                setActiveItemId(fresh.id);
                setExpandedItemId(null);
                setTimingFilter("all");
              }}
            />
          ) : (
            activeItem && renderItemWorkbench(activeItem, false)
          )}
        </div>

        {/* Docked Output Strip (Single-file mode; multi-file renders output inside each expanded card) */}
        {queueItems.length === 1 && activeItem?.result && (
          <div className="shrink-0 border-t border-separator bg-surface px-6 py-3.5">
            {renderItemOutput(activeItem)}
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

              {queueItems.length > 1 &&
                (customModelFileCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setQueueItems((prev) =>
                        prev.map((item) => {
                          if (!item.modelId) return item;
                          const changedModel = item.modelId !== activeModelId;
                          return {
                            ...item,
                            modelId: null,
                            voiceId:
                              changedModel && item.voiceId?.startsWith("preset:")
                                ? null
                                : item.voiceId,
                            cues: changedModel
                              ? item.cues.map((c) =>
                                  c.voice_id?.startsWith("preset:")
                                    ? { ...c, voice_id: null }
                                    : c,
                                )
                              : item.cues,
                          };
                        }),
                      );
                      toast.success(
                        t("dubAppliedModelAllFilesToast").replace(
                          "{count}",
                          String(queueItems.length),
                        ),
                      );
                    }}
                  >
                    {t("dubApplyModelAllFilesBtn").replace(
                      "{count}",
                      String(customModelFileCount),
                    )}
                  </Button>
                ) : (
                  <div className="flex items-center gap-1.5 text-[11px] text-muted">
                    <Check className="h-3.5 w-3.5 shrink-0 text-success" />
                    <span>
                      {t("dubAllFilesFollowDefaultModel").replace(
                        "{count}",
                        String(queueItems.length),
                      )}
                    </span>
                  </div>
                ))}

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
                value={defaultVoiceId}
                onChange={setDefaultVoiceId}
                allowDefaultOption={!requiresReferenceVoice}
                modelId={activeModelId}
                presetVoices={presetVoices}
                savedVoices={voices}
                isLoadingVoices={isLoadingActiveVoices}
              />
              {((requiresReferenceVoice && !hasValidDefaultVoice) || hasMissingRequiredVoice) && (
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

              {queueItems.length > 1 ? (
                customVoiceFileCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setQueueItems((prev) =>
                        prev.map((item) => ({
                          ...item,
                          voiceId: null,
                          cues: item.cues.map((c) => ({ ...c, voice_id: null })),
                        })),
                      );
                      toast.success(
                        t("dubAppliedVoiceAllFilesToast").replace(
                          "{count}",
                          String(queueItems.length),
                        ),
                      );
                    }}
                  >
                    {t("dubApplyVoiceAllFilesBtn").replace(
                      "{count}",
                      String(customVoiceFileCount),
                    )}
                  </Button>
                ) : (
                  <div className="flex items-center gap-1.5 text-[11px] text-muted">
                    <Check className="h-3.5 w-3.5 shrink-0 text-success" />
                    <span>
                      {t("dubAllFilesFollowDefault").replace("{count}", String(queueItems.length))}
                    </span>
                  </div>
                )
              ) : (
                cues.length > 0 &&
                (customVoiceCueCount > 0 ? (
                  <Button
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setActiveCues((prev) => prev.map((c) => ({ ...c, voice_id: null })));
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
                ))
              )}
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

              {timeStretch && (
                <Slider
                  className="slider-compact w-full"
                  minValue={1.0}
                  maxValue={2.0}
                  step={0.05}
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
              )}
            </div>

            {/* Group 3: Format, Audio Ducking & Loudness */}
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
          {isQueueRunning && dubProgress && (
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
                <span>
                  {queueItems.length > 1 && activeRunningItem
                    ? `${activeRunningItem.name} · ${dubPendingLabel}`
                    : dubPendingLabel}
                </span>
                <span>{Math.round(dubProgress.progress * 100)}%</span>
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            {isQueueRunning && (
              <Button
                variant="danger-soft"
                isPending={cancelJobMut.isPending}
                onPress={handleCancelActiveRun}
              >
                <Square className="h-3.5 w-3.5" />
                {t("cancelGenerateBtn")}
              </Button>
            )}
            <Button
              variant="primary"
              fullWidth
              isDisabled={
                !activeModelId || !hasRunnableContent || hasMissingRequiredVoice || isUploadingVideo
              }
              isPending={isQueueRunning}
              onPress={handlePrimaryExport}
            >
              {({ isPending }) => (
                <>
                  {isPending ? (
                    <Spinner color="current" size="sm" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  {isPending ? dubPendingLabel : primaryButtonLabel}
                </>
              )}
            </Button>
          </div>
        </div>
      </aside>
    </div>
  );
}
