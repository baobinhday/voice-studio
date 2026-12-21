import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Checkbox,
  Chip,
  Dropdown,
  Input,
  Label,
  ListBox,
  Select,
  Separator,
  Spinner,
  Switch,
  Tabs,
  TextArea,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  ArrowRight,
  Check,
  Copy,
  Mic,
  MoreVertical,
  Pause,
  Pencil,
  Play,
  Plus,
  Radio,
  Save,
  Search,
  Sparkles,
  Square,
  Star,
  Trash2,
  Upload,
  X,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { AudioWaveformTrimmer } from "../../components/AudioWaveformTrimmer";
import { LanguagePicker } from "../../components/LanguagePicker";
import {
  buildVoicePreviewKey,
  useVoicePreviewStore,
} from "../../components/voice/useVoicePreviewPlayer";
import { VoiceAvatar } from "../../components/voice/VoiceAvatar";
import { VoicePresetEditModal } from "../../components/voice/VoicePresetEditModal";
import {
  formatVoiceToneBadge,
  isSameVoiceTone,
  isVoiceToneNeutral,
  NEUTRAL_VOICE_TONE,
  VoiceToneControls,
  type VoiceToneValues,
} from "../../components/voice/VoiceToneControls";
import {
  getAccentLabelKey,
  getAgeLabelKey,
  getGenderLabelKey,
  getStyleLabelKey,
  toUnifiedPresetVoice,
  toUnifiedSavedVoice,
  type UnifiedVoiceOption,
} from "../../components/voice/voiceProfileUtils";
import {
  apiFetch,
  deleteVoiceSample,
  type DriverSummary,
  type InstalledModel,
  isTauriRuntime,
  previewModelPresetVoice,
  previewVoiceClone,
  tauriInvoke,
  updateVoiceProfileMeta,
  updateVoiceSampleTranscript,
  uploadVoiceSample,
  useEngineUrlStore,
  type VoiceProfile,
  type VoiceSample,
} from "../../lib/api";
import {
  AGE_OPTIONS,
  type AgeAttr,
  buildVoiceAttributeTags,
  GENDER_OPTIONS,
  type GenderAttr,
  parseVoiceAttributeTags,
  STYLE_OPTIONS,
  type StyleAttr,
  TIMBRE_OPTIONS,
  type TimbreAttr,
} from "./voiceAttributes";
import { VoiceDesignPanel } from "./VoiceDesignPanel";

interface StagedClip {
  blob: Blob;
  filename: string;
  objectUrl: string;
  durationSec: number;
}

function formatTimer(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = Math.floor(sec % 60);
  return `${mins}:${rem.toString().padStart(2, "0")}`;
}

function probeMediaDuration(url: string): Promise<number> {
  return new Promise((resolve) => {
    const media = document.createElement("video");
    media.preload = "metadata";
    media.src = url;
    media.onloadedmetadata = () => {
      const dur = Number.isFinite(media.duration) ? media.duration : 0;
      resolve(dur > 0 ? Number(dur.toFixed(1)) : 0);
    };
    media.onerror = () => resolve(0);
  });
}

function SampleRow({
  voiceId,
  sample,
  baseUrl,
  onChanged,
  onError,
}: {
  voiceId: string;
  sample: VoiceSample;
  baseUrl: string;
  onChanged: () => void;
  onError: (msg: string) => void;
}) {
  const { t } = useT();
  const [draftTranscript, setDraftTranscript] = useState(sample.transcript);
  const [savedFlash, setSavedFlash] = useState(false);

  useEffect(() => {
    setDraftTranscript(sample.transcript);
  }, [sample.transcript]);

  const saveTranscriptMut = useMutation({
    mutationFn: () => updateVoiceSampleTranscript(voiceId, sample.id, draftTranscript),
    onSuccess: () => {
      setSavedFlash(true);
      setTimeout(() => setSavedFlash(false), 1500);
      onChanged();
    },
    onError: (err: Error) => onError(err.message),
  });

  const transcribeMut = useMutation({
    mutationFn: () =>
      apiFetch(`/api/v1/voices/${voiceId}/auto-transcribe`, {
        method: "POST",
        body: JSON.stringify({ sample_id: sample.id }),
      }),
    onSuccess: onChanged,
    onError: (err: Error) => onError(err.message),
  });

  const deleteSampleMut = useMutation({
    mutationFn: () => deleteVoiceSample(voiceId, sample.id),
    onSuccess: onChanged,
    onError: (err: Error) => onError(err.message),
  });

  const isDirty = draftTranscript.trim() !== sample.transcript.trim();

  return (
    <div className="space-y-2.5 rounded-xl border border-separator bg-surface p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate font-medium text-foreground">{sample.filename}</span>
          <Chip size="sm" variant="soft" color="default">
            {sample.duration_sec.toFixed(1)}s
          </Chip>
        </div>
        <div className="flex items-center gap-1.5">
          <Button
            size="sm"
            variant="tertiary"
            isPending={transcribeMut.isPending}
            onPress={() => transcribeMut.mutate()}
          >
            <Sparkles className="h-3 w-3" />
            {t("autoTranscribeBtn")}
          </Button>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={t("deleteBtn")}
            isPending={deleteSampleMut.isPending}
            onPress={() => deleteSampleMut.mutate()}
            className="h-7 w-7 text-danger"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      <AudioPlayerBar
        variant="compact"
        src={`${baseUrl}${sample.audio_url}`}
        downloadName={sample.filename}
      />

      <div className="flex items-center gap-2">
        <Input
          aria-label={t("cloneTranscriptLabel")}
          variant="primary"
          value={draftTranscript}
          onChange={(e) => setDraftTranscript(e.target.value)}
          placeholder={t("transcriptPlaceholderInline")}
          className="flex-1 text-xs"
        />
        {(isDirty || savedFlash) && (
          <Button
            size="sm"
            variant={savedFlash ? "secondary" : "primary"}
            isPending={saveTranscriptMut.isPending}
            onPress={() => saveTranscriptMut.mutate()}
          >
            {savedFlash ? <Check className="h-3.5 w-3.5 text-success" /> : <Save className="h-3.5 w-3.5" />}
            {savedFlash ? t("saved") : t("saveTranscriptBtn")}
          </Button>
        )}
      </div>
    </div>
  );
}

export function VoicesPage() {
  const { locale, t } = useT();
  const queryClient = useQueryClient();
  const useVoiceInStudio = useNavStore((s) => s.useVoiceInStudio);
  const pendingOpenCloneCreator = useNavStore((s) => s.pendingOpenCloneCreator);
  const consumeOpenCloneCreator = useNavStore((s) => s.consumeOpenCloneCreator);

  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const [voicesTab, setVoicesTab] = useState<"library" | "design">("library");
  const [creatorOpen, setCreatorOpen] = useState(false);
  const [sourceTab, setSourceTab] = useState<"file" | "mic" | "system">("file");

  // 1-step Clone Creator state
  const [name, setName] = useState("");
  const [language, setLanguage] = useState<string>(() => locale);
  const [description, setDescription] = useState("");
  const [cloneGender, setCloneGender] = useState<GenderAttr | "">("");
  const [cloneAge, setCloneAge] = useState<AgeAttr | "">("");
  const [cloneTimbre, setCloneTimbre] = useState<TimbreAttr | "">("");
  const [cloneStyle, setCloneStyle] = useState<StyleAttr | "">("");
  const [stagedClip, setStagedClip] = useState<StagedClip | null>(null);
  const [trimStart, setTrimStart] = useState(0);
  const [trimEnd, setTrimEnd] = useState(0);
  const [cleanAudio, setCleanAudio] = useState(true);
  const [transcript, setTranscript] = useState("");
  const [autoTranscribe, setAutoTranscribe] = useState(true);
  const [cloneConsent, setCloneConsent] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  // Mic & loopback recording meters (used both in creator and quick card capture)
  const [micTargetVoiceId, setMicTargetVoiceId] = useState<string | null>(null); // "__creator__" or voiceId
  const [loopbackTargetVoiceId, setLoopbackTargetVoiceId] = useState<string | null>(null);
  const [recordElapsedSec, setRecordElapsedSec] = useState(0);
  const [micLevel, setMicLevel] = useState(0);

  // Inline Clone Test Preview per voice card
  const [previewVoiceId, setPreviewVoiceId] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState("");
  const [previewModelId, setPreviewModelId] = useState("");
  const [previewTone, setPreviewTone] = useState<VoiceToneValues>(NEUTRAL_VOICE_TONE);
  const [previewResult, setPreviewResult] = useState<{
    voiceId: string;
    src: string;
    filename: string;
    durationSec: number;
  } | null>(null);

  const [libraryTypeFilter, setLibraryTypeFilter] = useState<"all" | "cloned" | "preset">("all");
  const [libraryModelFilter, setLibraryModelFilter] = useState<string>("all");
  const [librarySearch, setLibrarySearch] = useState("");
  const [editingPreset, setEditingPreset] = useState<{
    modelId: string;
    option: UnifiedVoiceOption;
  } | null>(null);
  const [cloningPresetId, setCloningPresetId] = useState<string | null>(null);
  const creatorCardRef = useRef<HTMLDivElement | null>(null);

  const playingKey = useVoicePreviewStore((s) => s.playingKey);
  const loadingKey = useVoicePreviewStore((s) => s.loadingKey);
  const togglePreview = useVoicePreviewStore((s) => s.togglePreview);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const cardUploadInputRef = useRef<HTMLInputElement | null>(null);
  const uploadTargetVoiceIdRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      audioCtxRef.current?.close().catch(() => {});
    };
  }, []);

  useEffect(() => {
    if (pendingOpenCloneCreator && consumeOpenCloneCreator()) {
      setVoicesTab("library");
      setCreatorOpen(true);
    }
  }, [pendingOpenCloneCreator, consumeOpenCloneCreator]);

  useEffect(() => {
    return () => {
      if (stagedClip?.objectUrl) URL.revokeObjectURL(stagedClip.objectUrl);
    };
  }, [stagedClip?.objectUrl]);

  const voicesQuery = useQuery({
    queryKey: ["voices"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices"),
  });

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  const driversQuery = useQuery({
    queryKey: ["drivers"],
    queryFn: () => apiFetch<{ drivers: DriverSummary[] }>("/api/v1/drivers"),
    staleTime: 60_000,
  });

  const voices = voicesQuery.data?.voices ?? [];
  const ttsModels = (modelsQuery.data?.models ?? []).filter((m) => m.task_type === "tts");
  const drivers = driversQuery.data?.drivers ?? [];
  const activePreviewModelId = previewModelId || ttsModels[0]?.id || "";
  const clonedCount = voices.filter((v) => v.type !== "preset").length;
  const presetCount = voices.filter((v) => v.type === "preset").length;
  const filteredVoices = voices.filter((v) => {
    const isPreset = v.type === "preset";
    if (libraryTypeFilter === "cloned" && isPreset) return false;
    if (libraryTypeFilter === "preset" && !isPreset) return false;
    if (libraryModelFilter !== "all") {
      if (!isPreset || v.source_model_id !== libraryModelFilter) return false;
    }
    const q = librarySearch.trim().toLowerCase();
    if (!q) return true;
    const hay = [
      v.name,
      v.preset_voice_id ?? "",
      v.description,
      v.language,
      v.hf_repo_id ?? "",
      v.gender ?? "",
      v.accent ?? "",
      v.style ?? "",
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  // Auto-open Clone Creator on first visit when no voices exist yet
  useEffect(() => {
    if (voicesQuery.isSuccess && voices.length === 0) {
      setCreatorOpen(true);
    }
  }, [voicesQuery.isSuccess, voices.length]);

  const stageClipFromBlob = async (blob: Blob, filename: string) => {
    const objectUrl = URL.createObjectURL(blob);
    const dur = await probeMediaDuration(objectUrl);
    setStagedClip({ blob, filename, objectUrl, durationSec: dur });
    setTrimStart(0);
    setTrimEnd(dur > 15 ? 10 : dur);
  };

  const stopMicMeter = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    audioCtxRef.current?.close().catch(() => {});
    audioCtxRef.current = null;
    setMicLevel(0);
    setRecordElapsedSec(0);
  };

  const createCloneMut = useMutation({
    mutationFn: async () => {
      const created = await apiFetch<VoiceProfile>("/api/v1/voices", {
        method: "POST",
        body: JSON.stringify({
          name: name.trim(),
          language,
          description: description.trim(),
          tags: buildVoiceAttributeTags({
            gender: cloneGender || undefined,
            age: cloneAge || undefined,
            timbre: cloneTimbre || undefined,
            style: cloneStyle || undefined,
          }),
        }),
      });
      if (stagedClip) {
        const safeEnd = Math.min(trimEnd, trimStart + 15);
        const hasValidTrim =
          Number.isFinite(trimStart) &&
          Number.isFinite(safeEnd) &&
          safeEnd > trimStart &&
          (trimStart > 0.05 || safeEnd < stagedClip.durationSec - 0.15);
        await uploadVoiceSample(
          created.id,
          stagedClip.blob,
          stagedClip.filename,
          transcript,
          autoTranscribe && !transcript.trim(),
          {
            trimStartSec: hasValidTrim ? trimStart : undefined,
            trimEndSec: hasValidTrim ? safeEnd : undefined,
            cleanAudio,
          },
        );
      }
      return created;
    },
    onSuccess: (created) => {
      setName("");
      setDescription("");
      setCloneGender("");
      setCloneAge("");
      setCloneTimbre("");
      setCloneStyle("");
      setStagedClip(null);
      setTranscript("");
      setCloneConsent(false);
      setCreatorOpen(false);
      setPreviewVoiceId(created.id);
      setPreviewTone({
        pitchSemitones: created.pitch_semitones ?? 0,
        warmthDb: created.warmth_db ?? 0,
        brightnessDb: created.brightness_db ?? 0,
      });
      if (!previewText.trim()) setPreviewText(t("clonePreviewPlaceholder"));
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("toastVoiceCreated"), { description: created.name });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const toggleFavoriteMut = useMutation({
    mutationFn: ({ id, favorite }: { id: string; favorite: boolean }) =>
      updateVoiceProfileMeta(id, { favorite }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      queryClient.invalidateQueries({ queryKey: ["model-voices"] });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => apiFetch(`/api/v1/voices/${id}`, { method: "DELETE" }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("toastVoiceDeleted"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const previewMut = useMutation({
    mutationFn: async (voiceId: string) => {
      const textToSpeak = previewText.trim() || t("clonePreviewPlaceholder");
      const res = await previewVoiceClone(voiceId, {
        text: textToSpeak,
        model_id: activePreviewModelId || null,
        pitch_semitones: previewTone.pitchSemitones,
        warmth_db: previewTone.warmthDb,
        brightness_db: previewTone.brightnessDb,
      });
      return { voiceId, ...res };
    },
    onSuccess: (res) => {
      setPreviewResult({
        voiceId: res.voiceId,
        src: `${baseUrl}${res.audio_url}`,
        filename: res.filename,
        durationSec: res.duration_sec,
      });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const saveToneMut = useMutation({
    mutationFn: ({ voiceId, tone }: { voiceId: string; tone: VoiceToneValues }) =>
      updateVoiceProfileMeta(voiceId, {
        pitch_semitones: tone.pitchSemitones,
        warmth_db: tone.warmthDb,
        brightness_db: tone.brightnessDb,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("voiceToneSavedToast"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const toggleMicRecording = async (target: string) => {
    if (micTargetVoiceId === target && recorderRef.current) {
      recorderRef.current.stop();
      setMicTargetVoiceId(null);
      stopMicMeter();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        stopMicMeter();
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        if (target === "__creator__") {
          await stageClipFromBlob(blob, "mic_clone_sample.webm");
        } else {
          try {
            await uploadVoiceSample(target, blob, "mic_sample.webm", "", false);
            queryClient.invalidateQueries({ queryKey: ["voices"] });
            toast.success(t("toastSampleAdded"));
          } catch (err) {
            toast.danger(t("toastErrorTitle"), {
              description: err instanceof Error ? err.message : "Mic upload failed",
              timeout: 6000,
            });
          }
        }
      };

      // Live volume meter via Web Audio AnalyserNode
      try {
        const audioCtx = new AudioContext();
        audioCtxRef.current = audioCtx;
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);
        const buf = new Uint8Array(analyser.frequencyBinCount);
        const tick = () => {
          analyser.getByteTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i += 1) {
            peak = Math.max(peak, Math.abs((buf[i] - 128) / 128));
          }
          setMicLevel(Math.min(100, Math.round(peak * 180)));
          rafRef.current = requestAnimationFrame(tick);
        };
        rafRef.current = requestAnimationFrame(tick);
      } catch {
        // Ignore visualizer failure if Web Audio restricted
      }

      const startTime = Date.now();
      setRecordElapsedSec(0);
      timerRef.current = window.setInterval(() => {
        setRecordElapsedSec((Date.now() - startTime) / 1000);
      }, 250);

      recorderRef.current = recorder;
      recorder.start();
      setMicTargetVoiceId(target);
    } catch (err) {
      stopMicMeter();
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Microphone access denied",
        timeout: 6000,
      });
    }
  };

  const toggleLoopbackRecording = async (target: string) => {
    if (!isTauriRuntime()) {
      toast.warning(t("toastErrorTitle"), {
        description: "System audio capture requires the desktop app.",
        timeout: 5000,
      });
      return;
    }
    try {
      if (loopbackTargetVoiceId === target) {
        const captured = await tauriInvoke<{ wav_bytes: number[] }>("stop_audio_capture");
        setLoopbackTargetVoiceId(null);
        stopMicMeter();
        const blob = new Blob([new Uint8Array(captured.wav_bytes)], { type: "audio/wav" });
        if (target === "__creator__") {
          await stageClipFromBlob(blob, "system_loopback.wav");
        } else {
          await uploadVoiceSample(target, blob, "system_loopback.wav", "", false);
          queryClient.invalidateQueries({ queryKey: ["voices"] });
          toast.success(t("toastSampleAdded"));
        }
      } else {
        await tauriInvoke("start_audio_capture", { mode: "system_loopback" });
        const startTime = Date.now();
        setRecordElapsedSec(0);
        timerRef.current = window.setInterval(() => {
          setRecordElapsedSec((Date.now() - startTime) / 1000);
        }, 250);
        setLoopbackTargetVoiceId(target);
      }
    } catch (err) {
      setLoopbackTargetVoiceId(null);
      stopMicMeter();
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "System audio capture failed",
        timeout: 6000,
      });
    }
  };

  const handleCardFileUpload = async (voiceId: string, file: File | undefined) => {
    if (!file) return;
    try {
      await uploadVoiceSample(voiceId, file, file.name, "", false, { cleanAudio: true });
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("toastSampleAdded"));
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Upload failed",
        timeout: 6000,
      });
    }
  };

  const handleClonePresetVoice = async (
    voice: VoiceProfile,
    ownerModelId: string,
    rawPresetId: string,
  ) => {
    if (!ownerModelId || !rawPresetId || cloningPresetId) return;
    setCloningPresetId(voice.id);
    try {
      const preview = await previewModelPresetVoice(ownerModelId, {
        voice_id: rawPresetId,
        language: voice.language || null,
      });
      const res = await fetch(`${baseUrl}${preview.audio_url}`);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const safeSlug = (voice.name || rawPresetId)
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "") || "preset-voice";
      await stageClipFromBlob(blob, `${safeSlug}.wav`);

      const rawGender = (voice.gender || "").toLowerCase();
      const mappedGender: GenderAttr | "" =
        rawGender === "male" || rawGender === "female" ? rawGender : "";

      const rawAge = (voice.age || "").toLowerCase();
      const mappedAge: AgeAttr | "" =
        rawAge === "child"
          ? "child"
          : rawAge === "teen" || rawAge === "teenager"
            ? "teen"
            : rawAge === "young" || rawAge === "young adult"
              ? "young"
              : rawAge === "adult"
                ? "adult"
                : rawAge === "mature" || rawAge === "middle-aged"
                  ? "mature"
                  : rawAge === "senior" || rawAge === "elderly"
                    ? "senior"
                    : "";

      const rawStyle = (voice.style || "").toLowerCase();
      const mappedStyle: StyleAttr | "" = STYLE_OPTIONS.some((o) => o.value === rawStyle)
        ? (rawStyle as StyleAttr)
        : "";

      setName(`${voice.name} (Clone)`);
      setLanguage(voice.language || locale);
      setDescription(voice.description || "");
      setCloneGender(mappedGender);
      setCloneAge(mappedAge);
      setCloneTimbre("");
      setCloneStyle(mappedStyle);
      const sampleText = (preview.sample_text || "").trim();
      setTranscript(sampleText);
      setAutoTranscribe(!sampleText);
      setSourceTab("file");
      setVoicesTab("library");
      setCreatorOpen(true);
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      requestAnimationFrame(() => {
        creatorCardRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      toast.success(t("toastPresetClonedReady"), { description: voice.name });
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Failed to clone preset voice",
        timeout: 6000,
      });
    } finally {
      setCloningPresetId(null);
    }
  };

  const renderQualityChip = (dur: number) => {
    if (dur <= 0) return null;
    if (dur < 3) {
      return (
        <Chip size="sm" variant="soft" color="warning">
          {t("cloneQualityTooShort")}
        </Chip>
      );
    }
    if (dur <= 15) {
      return (
        <Chip size="sm" variant="soft" color="success">
          {t("cloneQualityOptimal")}
        </Chip>
      );
    }
    return (
      <Chip size="sm" variant="soft" color="default">
        {t("cloneQualityLong")}
      </Chip>
    );
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">{t("voicesTitle")}</h1>
          <p className="mt-1 text-sm text-muted">{t("voicesSubtitle")}</p>
        </div>

        {voicesTab === "library" && (
          <Button
            variant={creatorOpen ? "secondary" : "primary"}
            onPress={() => setCreatorOpen((prev) => !prev)}
          >
            <Plus className="h-4 w-4" />
            {t("addVoiceBtn")}
          </Button>
        )}
      </div>

      <Tabs
        selectedKey={voicesTab}
        onSelectionChange={(k) => setVoicesTab(String(k) as "library" | "design")}
      >
        <Tabs.ListContainer>
          <Tabs.List aria-label={t("voicesTitle")}>
            <Tabs.Tab id="library">
              <span className="inline-flex items-center gap-1.5">
                <Mic className="h-4 w-4" />
                {t("voicesTabLibrary")} ({voices.length})
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
            <Tabs.Tab id="design">
              <span className="inline-flex items-center gap-1.5">
                <Sparkles className="h-4 w-4" />
                {t("voicesTabDesign")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
          </Tabs.List>
        </Tabs.ListContainer>

        <Tabs.Panel id="library" className="space-y-6 pt-5">
      {/* 1-Step Voice Clone Creator */}
      {creatorOpen && (
        <div ref={creatorCardRef}>
        <Card>
          <Card.Header className="flex-row items-center justify-between gap-3">
            <Card.Title>{t("addVoiceBtn")}</Card.Title>
            {voices.length > 0 && (
              <Button
                isIconOnly
                size="sm"
                variant="ghost"
                aria-label={t("close")}
                onPress={() => setCreatorOpen(false)}
              >
                <X className="h-4 w-4" />
              </Button>
            )}
          </Card.Header>

          <Card.Content>
            <form
              className="space-y-5"
              onSubmit={(e) => {
                e.preventDefault();
                if (name.trim() && cloneConsent) createCloneMut.mutate();
              }}
            >
              {/* 3-Source Audio Staging Tabs */}
              <Tabs
                selectedKey={sourceTab}
                onSelectionChange={(k) => setSourceTab(String(k) as "file" | "mic" | "system")}
              >
                <Tabs.ListContainer>
                  <Tabs.List aria-label={t("addVoiceBtn")}>
                    <Tabs.Tab id="file">
                      <span className="inline-flex items-center gap-1.5">
                        <Upload className="h-3.5 w-3.5" />
                        {t("cloneSourceFile")}
                      </span>
                      <Tabs.Indicator />
                    </Tabs.Tab>
                    <Tabs.Tab id="mic">
                      <span className="inline-flex items-center gap-1.5">
                        <Mic className="h-3.5 w-3.5" />
                        {t("cloneSourceMic")}
                      </span>
                      <Tabs.Indicator />
                    </Tabs.Tab>
                    <Tabs.Tab id="system">
                      <span className="inline-flex items-center gap-1.5">
                        <Radio className="h-3.5 w-3.5" />
                        {t("cloneSourceSystem")}
                      </span>
                      <Tabs.Indicator />
                    </Tabs.Tab>
                  </Tabs.List>
                </Tabs.ListContainer>

                {/* Tab 1: Drag-and-Drop Audio/Video */}
                <Tabs.Panel id="file" className="pt-3">
                  <label
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={async (e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) await stageClipFromBlob(file, file.name);
                    }}
                    className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-7 text-center transition-colors ${
                      isDragging
                        ? "border-accent bg-accent/10"
                        : "border-separator bg-surface-secondary/50 hover:border-accent/50"
                    }`}
                  >
                    <Upload className="h-6 w-6 text-accent" />
                    <span className="mt-2 text-sm font-medium text-foreground">
                      {t("cloneDropTitle")}
                    </span>
                    <span className="mt-1 text-xs text-muted">{t("cloneDropHint")}</span>
                    <input
                      type="file"
                      accept="audio/*,video/*,.wav,.mp3,.m4a,.flac,.ogg,.mp4,.mov,.mkv,.webm"
                      className="hidden"
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        if (file) await stageClipFromBlob(file, file.name);
                      }}
                    />
                  </label>
                </Tabs.Panel>

                {/* Tab 2: Live Microphone Recording */}
                <Tabs.Panel id="mic" className="pt-3">
                  <div className="flex flex-col items-center justify-center gap-3.5 rounded-2xl border border-separator bg-surface-secondary/50 px-6 py-6 text-center">
                    <div className="max-w-lg text-xs leading-relaxed text-muted">
                      <span className="font-medium text-foreground">{t("cloneMicScriptLabel")} </span>
                      <span>“{t("cloneMicScriptSample")}”</span>
                    </div>

                    <Button
                      variant={micTargetVoiceId === "__creator__" ? "danger" : "primary"}
                      size="sm"
                      onPress={() => toggleMicRecording("__creator__")}
                    >
                      {micTargetVoiceId === "__creator__" ? (
                        <>
                          <Square className="h-3.5 w-3.5" />
                          {t("stopRecordBtn")} ({formatTimer(recordElapsedSec)})
                        </>
                      ) : (
                        <>
                          <Mic className="h-3.5 w-3.5" />
                          {t("cloneStartMicBtn")}
                        </>
                      )}
                    </Button>

                    {micTargetVoiceId === "__creator__" && (
                      <div className="flex w-full max-w-xs items-center gap-2">
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-surface-tertiary">
                          <div
                            className="h-full bg-accent transition-[width] duration-75"
                            style={{ width: `${Math.max(4, micLevel)}%` }}
                          />
                        </div>
                        <span className="shrink-0 text-xs font-medium text-danger">
                          {t("cloneRecordingLabel")}
                        </span>
                      </div>
                    )}
                  </div>
                </Tabs.Panel>

                {/* Tab 3: System Audio Loopback */}
                <Tabs.Panel id="system" className="pt-3">
                  <div className="flex items-center justify-between gap-3 rounded-2xl border border-separator bg-surface-secondary/50 p-4">
                    <div className="text-xs text-muted">{t("loopbackRecordBtn")}</div>
                    <Button
                      size="sm"
                      variant={loopbackTargetVoiceId === "__creator__" ? "danger" : "secondary"}
                      onPress={() => toggleLoopbackRecording("__creator__")}
                    >
                      {loopbackTargetVoiceId === "__creator__" ? (
                        <>
                          <Square className="h-3.5 w-3.5" />
                          {t("stopLoopbackBtn")} ({formatTimer(recordElapsedSec)})
                        </>
                      ) : (
                        <>
                          <Radio className="h-3.5 w-3.5" />
                          {t("loopbackRecordBtn")}
                        </>
                      )}
                    </Button>
                  </div>
                </Tabs.Panel>
              </Tabs>

              {/* Staged Audio Preview, Trim & Clean */}
              {stagedClip && (
                <div className="space-y-4 rounded-2xl border border-separator bg-surface-secondary/40 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-foreground">
                        {stagedClip.filename}
                      </span>
                      {stagedClip.durationSec > 0 && (
                        <Chip size="sm" variant="soft" color="default">
                          {stagedClip.durationSec.toFixed(1)}s
                        </Chip>
                      )}
                      {renderQualityChip(Math.max(0, trimEnd - trimStart))}
                    </div>
                    <Button
                      size="sm"
                      variant="ghost"
                      onPress={() => setStagedClip(null)}
                      className="h-7 text-xs text-muted"
                    >
                      <X className="h-3.5 w-3.5" />
                      {t("deleteBtn")}
                    </Button>
                  </div>

                  <AudioWaveformTrimmer
                    blob={stagedClip.blob}
                    src={stagedClip.objectUrl}
                    durationSec={stagedClip.durationSec}
                    startSec={trimStart}
                    endSec={trimEnd}
                    maxSpanSec={15}
                    onChange={(nextStart, nextEnd) => {
                      setTrimStart(nextStart);
                      setTrimEnd(nextEnd);
                    }}
                    onDurationResolved={(resolvedDur) => {
                      if (stagedClip.durationSec <= 0 && resolvedDur > 0) {
                        setStagedClip((prev) =>
                          prev ? { ...prev, durationSec: resolvedDur } : prev,
                        );
                        setTrimStart(0);
                        setTrimEnd(resolvedDur > 15 ? 10 : resolvedDur);
                      }
                    }}
                  />

                  <Switch isSelected={cleanAudio} onChange={setCleanAudio}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      {t("cloneCleanAudioLabel")}
                    </Switch.Content>
                  </Switch>

                  <div className="flex flex-col gap-2 border-t border-separator pt-3">
                    <div className="space-y-0.5">
                      <Label htmlFor="clone-transcript">{t("cloneTranscriptLabel")}</Label>
                      <p className="text-xs text-muted">{t("cloneTranscriptHint")}</p>
                    </div>
                    <TextArea
                      id="clone-transcript"
                      rows={2}
                      fullWidth
                      variant="primary"
                      value={transcript}
                      onChange={(e) => setTranscript(e.target.value)}
                      placeholder={t("cloneTranscriptPlaceholder")}
                    />
                    {!transcript.trim() && (
                      <Switch isSelected={autoTranscribe} onChange={setAutoTranscribe}>
                        <Switch.Content>
                          <Switch.Control>
                            <Switch.Thumb />
                          </Switch.Control>
                          {t("cloneAutoTranscribeSwitch")}
                        </Switch.Content>
                      </Switch>
                    )}
                  </div>
                </div>
              )}

              {/* Profile Identity & Attributes */}
              <div className="space-y-4 border-t border-separator pt-4">
                <div className="grid items-start gap-4 sm:grid-cols-3">
                  <div className="flex flex-col gap-2 sm:col-span-2">
                    <Label htmlFor="voice-name">{t("voiceNameLabel")}</Label>
                    <Input
                      id="voice-name"
                      fullWidth
                      variant="secondary"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder={t("voiceNamePlaceholder")}
                    />
                  </div>

                  <LanguagePicker
                    label={t("voiceLangLabel")}
                    value={language}
                    onChange={setLanguage}
                  />
                </div>

                <div className="space-y-2">
                  <Label>{t("designAttributesLabel")}</Label>
                  <div className="grid items-start gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("designGenderLabel")}
                      value={cloneGender || "__none__"}
                      onChange={(val) =>
                        setCloneGender(val === "__none__" || !val ? "" : (String(val) as GenderAttr))
                      }
                    >
                      <Label>{t("designGenderLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="__none__" textValue={t("voiceAttrUnspecified")}>
                            {t("voiceAttrUnspecified")}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                          {GENDER_OPTIONS.map((opt) => (
                            <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                              {t(opt.labelKey)}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>

                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("designAgeLabel")}
                      value={cloneAge || "__none__"}
                      onChange={(val) =>
                        setCloneAge(val === "__none__" || !val ? "" : (String(val) as AgeAttr))
                      }
                    >
                      <Label>{t("designAgeLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="__none__" textValue={t("voiceAttrUnspecified")}>
                            {t("voiceAttrUnspecified")}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                          {AGE_OPTIONS.map((opt) => (
                            <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                              {t(opt.labelKey)}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>

                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("designTimbreLabel")}
                      value={cloneTimbre || "__none__"}
                      onChange={(val) =>
                        setCloneTimbre(val === "__none__" || !val ? "" : (String(val) as TimbreAttr))
                      }
                    >
                      <Label>{t("designTimbreLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="__none__" textValue={t("voiceAttrUnspecified")}>
                            {t("voiceAttrUnspecified")}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                          {TIMBRE_OPTIONS.map((opt) => (
                            <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                              {t(opt.labelKey)}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>

                    <Select
                      fullWidth
                      variant="secondary"
                      aria-label={t("designStyleLabel")}
                      value={cloneStyle || "__none__"}
                      onChange={(val) =>
                        setCloneStyle(val === "__none__" || !val ? "" : (String(val) as StyleAttr))
                      }
                    >
                      <Label>{t("designStyleLabel")}</Label>
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          <ListBox.Item id="__none__" textValue={t("voiceAttrUnspecified")}>
                            {t("voiceAttrUnspecified")}
                            <ListBox.ItemIndicator />
                          </ListBox.Item>
                          {STYLE_OPTIONS.map((opt) => (
                            <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                              {t(opt.labelKey)}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          ))}
                        </ListBox>
                      </Select.Popover>
                    </Select>
                  </div>
                </div>

                <div className="flex flex-col gap-2">
                  <Label htmlFor="voice-desc">{t("voiceDescLabel")}</Label>
                  <Input
                    id="voice-desc"
                    fullWidth
                    variant="secondary"
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder={t("voiceDescPlaceholder")}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-separator bg-surface-secondary/40 px-3.5 py-3">
                <Checkbox isSelected={cloneConsent} onChange={setCloneConsent} className="items-start">
                  <Checkbox.Content className="items-start gap-2.5">
                    <Checkbox.Control className="mt-0.5 shrink-0">
                      <Checkbox.Indicator />
                    </Checkbox.Control>
                    <span className="text-xs leading-relaxed text-foreground/90">
                      {t("cloneConsentLabel")}
                    </span>
                  </Checkbox.Content>
                </Checkbox>
              </div>

              <div className="flex justify-end gap-2">
                {voices.length > 0 && (
                  <Button variant="ghost" onPress={() => setCreatorOpen(false)}>
                    {t("close")}
                  </Button>
                )}
                <Button
                  type="submit"
                  variant="primary"
                  isDisabled={!name.trim() || !cloneConsent}
                  isPending={createCloneMut.isPending}
                >
                  {({ isPending }) => (
                    <>
                      {isPending ? <Spinner color="current" size="sm" /> : <Sparkles className="h-4 w-4" />}
                      {isPending ? t("creatingClone") : t("createVoiceBtn")}
                    </>
                  )}
                </Button>
              </div>
            </form>
          </Card.Content>
        </Card>
        </div>
      )}

      {/* Unified Card Surface: Filter Bar + Voice Library */}
      {(voices.length > 0 || !creatorOpen) && (
        <Card>
          <input
            ref={cardUploadInputRef}
            type="file"
            accept="audio/*,video/*"
            className="hidden"
            onChange={(e) => {
              const targetId = uploadTargetVoiceIdRef.current;
              const file = e.target.files?.[0];
              e.target.value = "";
              uploadTargetVoiceIdRef.current = null;
              if (targetId && file) {
                void handleCardFileUpload(targetId, file);
              }
            }}
          />

          {voices.length > 0 && (
            <Card.Header className="flex flex-row flex-wrap items-center justify-between gap-2.5 border-b border-separator pb-4">
              <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                <div className="relative min-w-[180px] max-w-xs flex-1">
                  <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  <Input
                    fullWidth
                    variant="secondary"
                    value={librarySearch}
                    onChange={(e) => setLibrarySearch(e.target.value)}
                    placeholder={t("voicesSearchPlaceholder")}
                    className="pl-8"
                  />
                </div>

                {libraryTypeFilter !== "cloned" && ttsModels.length > 0 && (
                  <Select
                    className="w-52 shrink-0"
                    variant="secondary"
                    aria-label={t("selectModel")}
                    value={libraryModelFilter}
                    onChange={(val) => setLibraryModelFilter(val ? String(val) : "all")}
                  >
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        <ListBox.Item id="all" textValue={t("voicesFilterModelAll")}>
                          {t("voicesFilterModelAll")}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                        {ttsModels.map((m) => {
                          const label = m.hf_repo_id.split("/").pop() || m.hf_repo_id;
                          return (
                            <ListBox.Item key={m.id} id={m.id} textValue={label}>
                              {label}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          );
                        })}
                      </ListBox>
                    </Select.Popover>
                  </Select>
                )}
              </div>

              <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                {(
                  [
                    { id: "all", label: `${t("voicesFilterAll")} (${voices.length})` },
                    { id: "cloned", label: `${t("voicesFilterCloned")} (${clonedCount})` },
                    { id: "preset", label: `${t("voicesFilterPreset")} (${presetCount})` },
                  ] as const
                ).map((opt) => (
                  <Button
                    key={opt.id}
                    size="sm"
                    variant={libraryTypeFilter === opt.id ? "primary" : "secondary"}
                    onPress={() => {
                      setLibraryTypeFilter(opt.id);
                      if (opt.id === "cloned") setLibraryModelFilter("all");
                    }}
                  >
                    {opt.label}
                  </Button>
                ))}
              </div>
            </Card.Header>
          )}

          <Card.Content className={voices.length > 0 ? "pt-4" : "py-10 text-center text-sm text-muted"}>
            {filteredVoices.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-2 py-8 text-center text-sm text-muted">
                {voices.length === 0 ? t("noVoices") : t("voicesNoMatches")}
              </div>
            ) : (
              <div className="grid gap-3 lg:grid-cols-2">
                {filteredVoices.map((voice) => {
                  if (voice.type === "preset") {
                    const ownerModelId = voice.source_model_id || voice.model_id || "";
                    const rawPresetId = voice.preset_voice_id || voice.id;
                    const presetOption = toUnifiedPresetVoice({
                      id: rawPresetId,
                      name: voice.name,
                      description: voice.description,
                      language: voice.language,
                      gender: voice.gender,
                      age: voice.age,
                      accent: voice.accent,
                      style: voice.style,
                      is_default: Boolean(voice.is_default),
                      preview_audio_url: voice.preview_audio_url ?? null,
                      preview_cached: Boolean(voice.preview_cached),
                      favorite: Boolean(voice.favorite),
                      is_customized: Boolean(voice.is_customized),
                      pitch_semitones: voice.pitch_semitones ?? 0,
                      warmth_db: voice.warmth_db ?? 0,
                      brightness_db: voice.brightness_db ?? 0,
                    });
                    const presetTone: VoiceToneValues = {
                      pitchSemitones: voice.pitch_semitones ?? 0,
                      warmthDb: voice.warmth_db ?? 0,
                      brightnessDb: voice.brightness_db ?? 0,
                    };
                    const presetToneBadge = formatVoiceToneBadge(presetTone);
                    const previewKey = buildVoicePreviewKey(ownerModelId, presetOption);
                    const isPlaying = playingKey === previewKey;
                    const isLoadingPreview = loadingKey === previewKey;
                    const modelLabel = voice.hf_repo_id?.split("/").pop() || voice.hf_repo_id || "";
                    const presetBadges: string[] = [];
                    const gKey = getGenderLabelKey(voice.gender || "");
                    if (gKey) presetBadges.push(t(gKey));
                    const aKey = getAgeLabelKey(voice.age || "");
                    if (aKey) presetBadges.push(t(aKey));
                    const acKey = getAccentLabelKey(voice.accent || "");
                    if (acKey) presetBadges.push(t(acKey));
                    const sKey = getStyleLabelKey(voice.style || "");
                    if (sKey) presetBadges.push(t(sKey));

                    return (
                      <div
                        key={voice.id}
                        className="flex flex-col justify-between gap-3 rounded-xl border border-separator bg-surface-secondary/20 p-4 transition-[border-color,background-color] hover:border-accent/55 hover:bg-surface-secondary/45 focus-within:border-accent/65"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex min-w-0 flex-1 items-start gap-3">
                            <VoiceAvatar
                              name={voice.name}
                              initials={presetOption.initials}
                              gender={voice.gender || ""}
                              kind="preset"
                              size="md"
                              isPlaying={isPlaying}
                            />
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <h3 className="truncate text-sm font-semibold text-foreground">
                                  {voice.name}
                                </h3>
                                {voice.favorite && (
                                  <Star
                                    className="h-3.5 w-3.5 shrink-0 fill-amber-500 text-amber-500"
                                    aria-label={t("voicePickerFavoritesFilter")}
                                  />
                                )}
                                <Chip size="sm" variant="soft" color="default" className="uppercase">
                                  {voice.language}
                                </Chip>
                                <Chip size="sm" variant="soft" color="accent">
                                  {t("voiceBadgePreset")}
                                </Chip>
                                {modelLabel && (
                                  <Chip size="sm" variant="soft" color="default">
                                    {modelLabel}
                                  </Chip>
                                )}
                                {!isVoiceToneNeutral(presetTone) && (
                                  <Chip size="sm" variant="soft" color="warning">
                                    {presetToneBadge ?? t("voiceToneTunedBadge")}
                                  </Chip>
                                )}
                              </div>
                              {voice.description && (
                                <p className="mt-1 text-xs leading-relaxed text-muted">
                                  {voice.description}
                                </p>
                              )}
                              {presetBadges.length > 0 && (
                                <div className="mt-2 flex flex-wrap items-center gap-1.5">
                                  {presetBadges.map((label) => (
                                    <Chip key={label} size="sm" variant="soft" color="default">
                                      {label}
                                    </Chip>
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>

                          <div className="flex shrink-0 items-center gap-1">
                            {ownerModelId && (
                              <Tooltip delay={150}>
                                <Button
                                  isIconOnly
                                  size="sm"
                                  variant={isPlaying ? "primary" : "secondary"}
                                  isPending={isLoadingPreview}
                                  aria-label={t("clonePreviewBtn")}
                                  className="rounded-full"
                                  onPress={() =>
                                    togglePreview({
                                      option: presetOption,
                                      modelId: ownerModelId,
                                      onCached: () =>
                                        queryClient.invalidateQueries({ queryKey: ["voices"] }),
                                    })
                                  }
                                >
                                  {isLoadingPreview ? (
                                    <Spinner color="current" size="sm" />
                                  ) : isPlaying ? (
                                    <Pause className="h-3.5 w-3.5" />
                                  ) : (
                                    <Play className="h-3.5 w-3.5 translate-x-[0.5px]" />
                                  )}
                                </Button>
                                <Tooltip.Content>{t("clonePreviewBtn")}</Tooltip.Content>
                              </Tooltip>
                            )}

                            <Dropdown>
                              <Button
                                isIconOnly
                                size="sm"
                                variant="ghost"
                                aria-label={voice.name}
                                className="text-muted hover:text-foreground"
                                isDisabled={cloningPresetId === voice.id}
                              >
                                {cloningPresetId === voice.id ? (
                                  <Spinner color="current" size="sm" />
                                ) : (
                                  <MoreVertical className="h-4 w-4" />
                                )}
                              </Button>
                              <Dropdown.Popover placement="bottom end" className="min-w-[216px]">
                                <Dropdown.Menu
                                  aria-label={voice.name}
                                  onAction={(key) => {
                                    switch (String(key)) {
                                      case "use_studio":
                                        useVoiceInStudio(
                                          `preset:${rawPresetId}`,
                                          ownerModelId || null,
                                        );
                                        break;
                                      case "clone_voice":
                                        if (ownerModelId) {
                                          void handleClonePresetVoice(
                                            voice,
                                            ownerModelId,
                                            rawPresetId,
                                          );
                                        }
                                        break;
                                      case "favorite":
                                        toggleFavoriteMut.mutate({
                                          id: voice.id,
                                          favorite: !voice.favorite,
                                        });
                                        break;
                                      case "edit":
                                        if (ownerModelId) {
                                          setEditingPreset({
                                            modelId: ownerModelId,
                                            option: presetOption,
                                          });
                                        }
                                        break;
                                      default:
                                        break;
                                    }
                                  }}
                                >
                                  <Dropdown.Item id="use_studio" textValue={t("useInStudioBtn")}>
                                    <ArrowRight className="h-3.5 w-3.5 shrink-0" />
                                    <Label>{t("useInStudioBtn")}</Label>
                                  </Dropdown.Item>
                                  {ownerModelId && (
                                    <Dropdown.Item
                                      id="clone_voice"
                                      textValue={t("clonePresetVoiceBtn")}
                                      isDisabled={cloningPresetId === voice.id}
                                    >
                                      <Copy className="h-3.5 w-3.5 shrink-0" />
                                      <Label>
                                        {cloningPresetId === voice.id
                                          ? t("clonePresetPreparing")
                                          : t("clonePresetVoiceBtn")}
                                      </Label>
                                    </Dropdown.Item>
                                  )}
                                  <Dropdown.Item
                                    id="favorite"
                                    textValue={
                                      voice.favorite
                                        ? t("voiceFavoriteRemove")
                                        : t("voiceFavoriteAdd")
                                    }
                                  >
                                    <Star
                                      className={`h-3.5 w-3.5 shrink-0 ${
                                        voice.favorite ? "fill-amber-500 text-amber-500" : ""
                                      }`}
                                    />
                                    <Label>
                                      {voice.favorite
                                        ? t("voiceFavoriteRemove")
                                        : t("voiceFavoriteAdd")}
                                    </Label>
                                  </Dropdown.Item>
                                  {ownerModelId && (
                                    <Dropdown.Item id="edit" textValue={t("voiceEditBtn")}>
                                      <Pencil className="h-3.5 w-3.5 shrink-0" />
                                      <Label>{t("voiceEditBtn")}</Label>
                                    </Dropdown.Item>
                                  )}
                                </Dropdown.Menu>
                              </Dropdown.Popover>
                            </Dropdown>
                          </div>
                        </div>
                      </div>
                    );
                  }

                  const isPreviewOpen = previewVoiceId === voice.id;
                  const hasActiveSample =
                    voice.samples.length > 0 || Boolean(voice.design_prompt);
                  const isDesignedVoice =
                    Boolean(voice.tags?.includes("designed")) || Boolean(voice.design_prompt);
                  const savedOption = toUnifiedSavedVoice(voice);
                  const savedTone: VoiceToneValues = {
                    pitchSemitones: voice.pitch_semitones ?? 0,
                    warmthDb: voice.warmth_db ?? 0,
                    brightnessDb: voice.brightness_db ?? 0,
                  };
                  const savedToneBadge = formatVoiceToneBadge(savedTone);
                  const attrChips = parseVoiceAttributeTags(voice.tags);
                  const isRecordingThis = micTargetVoiceId === voice.id;

                  return (
                    <div
                      key={voice.id}
                      className="flex flex-col justify-between gap-3 rounded-xl border border-separator bg-surface-secondary/20 p-4 transition-[border-color,background-color] hover:border-accent/55 hover:bg-surface-secondary/45 focus-within:border-accent/65"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex min-w-0 flex-1 items-start gap-3">
                          <VoiceAvatar
                            name={voice.name}
                            initials={savedOption.initials}
                            gender={savedOption.gender}
                            kind={savedOption.kind}
                            size="md"
                            isPlaying={isPreviewOpen}
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <h3 className="truncate text-sm font-semibold text-foreground">
                                {voice.name}
                              </h3>
                              {voice.favorite && (
                                <Star
                                  className="h-3.5 w-3.5 shrink-0 fill-amber-500 text-amber-500"
                                  aria-label={t("voicePickerFavoritesFilter")}
                                />
                              )}
                              <Chip size="sm" variant="soft" color="default" className="uppercase">
                                {voice.language}
                              </Chip>
                              <Chip
                                size="sm"
                                variant="soft"
                                color={isDesignedVoice ? "accent" : "default"}
                              >
                                {isDesignedVoice ? t("voiceBadgeDesign") : t("voiceBadgeClone")}
                              </Chip>
                              {!isVoiceToneNeutral(savedTone) && (
                                <Chip size="sm" variant="soft" color="warning">
                                  {savedToneBadge ?? t("voiceToneTunedBadge")}
                                </Chip>
                              )}
                            </div>
                            {voice.description && (
                              <p className="mt-1 text-xs leading-relaxed text-muted">
                                {voice.description}
                              </p>
                            )}
                            {attrChips.length > 0 && (
                              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                                {attrChips.map((item) => (
                                  <Chip key={item.tag} size="sm" variant="soft" color="default">
                                    {t(item.labelKey)}
                                  </Chip>
                                ))}
                              </div>
                            )}
                            {voice.design_prompt && (
                              <p className="mt-1 text-xs italic text-accent">
                                {voice.design_prompt}
                              </p>
                            )}
                            {isRecordingThis && (
                              <div className="mt-2">
                                <Button
                                  size="sm"
                                  variant="danger"
                                  onPress={() => toggleMicRecording(voice.id)}
                                >
                                  <Square className="h-3 w-3" />
                                  {t("stopRecordBtn")} ({formatTimer(recordElapsedSec)})
                                </Button>
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-1">
                          {hasActiveSample && (
                            <Tooltip delay={150}>
                              <Button
                                isIconOnly
                                size="sm"
                                variant={isPreviewOpen ? "primary" : "secondary"}
                                aria-label={t("clonePreviewBtn")}
                                className="rounded-full"
                                onPress={() => {
                                  if (isPreviewOpen) {
                                    setPreviewVoiceId(null);
                                  } else {
                                    setPreviewVoiceId(voice.id);
                                    setPreviewTone(savedTone);
                                    if (!previewText.trim()) {
                                      setPreviewText(t("clonePreviewPlaceholder"));
                                    }
                                  }
                                }}
                              >
                                <Play className="h-3.5 w-3.5 translate-x-[0.5px]" />
                              </Button>
                              <Tooltip.Content>{t("clonePreviewBtn")}</Tooltip.Content>
                            </Tooltip>
                          )}

                          <Dropdown>
                            <Button
                              isIconOnly
                              size="sm"
                              variant="ghost"
                              aria-label={voice.name}
                              className="text-muted hover:text-foreground"
                            >
                              <MoreVertical className="h-4 w-4" />
                            </Button>
                            <Dropdown.Popover placement="bottom end" className="min-w-[216px]">
                              <Dropdown.Menu
                                aria-label={voice.name}
                                onAction={(key) => {
                                  switch (String(key)) {
                                    case "use_studio":
                                      useVoiceInStudio(voice.id);
                                      break;
                                    case "favorite":
                                      toggleFavoriteMut.mutate({
                                        id: voice.id,
                                        favorite: !voice.favorite,
                                      });
                                      break;
                                    case "edit":
                                      setEditingPreset({
                                        modelId: "",
                                        option: savedOption,
                                      });
                                      break;
                                    case "add_sample":
                                      uploadTargetVoiceIdRef.current = voice.id;
                                      cardUploadInputRef.current?.click();
                                      break;
                                    case "record_mic":
                                      void toggleMicRecording(voice.id);
                                      break;
                                    case "delete":
                                      deleteMutation.mutate(voice.id);
                                      break;
                                    default:
                                      break;
                                  }
                                }}
                              >
                                <Dropdown.Item id="use_studio" textValue={t("useInStudioBtn")}>
                                  <ArrowRight className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("useInStudioBtn")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item
                                  id="favorite"
                                  textValue={
                                    voice.favorite
                                      ? t("voiceFavoriteRemove")
                                      : t("voiceFavoriteAdd")
                                  }
                                >
                                  <Star
                                    className={`h-3.5 w-3.5 shrink-0 ${
                                      voice.favorite ? "fill-amber-500 text-amber-500" : ""
                                    }`}
                                  />
                                  <Label>
                                    {voice.favorite
                                      ? t("voiceFavoriteRemove")
                                      : t("voiceFavoriteAdd")}
                                  </Label>
                                </Dropdown.Item>
                                <Dropdown.Item id="edit" textValue={t("voiceEditBtn")}>
                                  <Pencil className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("voiceEditBtn")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item id="add_sample" textValue={t("addSampleBtn")}>
                                  <Upload className="h-3.5 w-3.5 shrink-0" />
                                  <Label>{t("addSampleBtn")}</Label>
                                </Dropdown.Item>
                                <Dropdown.Item
                                  id="record_mic"
                                  textValue={
                                    isRecordingThis ? t("stopRecordBtn") : t("recordMicBtn")
                                  }
                                >
                                  {isRecordingThis ? (
                                    <Square className="h-3.5 w-3.5 shrink-0 text-danger" />
                                  ) : (
                                    <Mic className="h-3.5 w-3.5 shrink-0" />
                                  )}
                                  <Label>
                                    {isRecordingThis ? t("stopRecordBtn") : t("recordMicBtn")}
                                  </Label>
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

                      {/* Inline Clone Test Drawer */}
                      {isPreviewOpen && (
                        <div className="space-y-3 rounded-xl border border-accent/30 bg-surface p-3.5 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-foreground">
                              {t("clonePreviewSectionTitle")}
                            </span>
                            <div className="flex items-center gap-1.5">
                              {ttsModels.length > 0 && (
                                <Select
                                  className="w-44"
                                  variant="primary"
                                  aria-label={t("selectModel")}
                                  value={activePreviewModelId || null}
                                  onChange={(val) => {
                                    if (val) setPreviewModelId(String(val));
                                  }}
                                >
                                  <Select.Trigger>
                                    <Select.Value />
                                    <Select.Indicator />
                                  </Select.Trigger>
                                  <Select.Popover>
                                    <ListBox>
                                      {ttsModels.map((m) => (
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
                              <Button
                                isIconOnly
                                size="sm"
                                variant="ghost"
                                aria-label={t("close")}
                                onPress={() => setPreviewVoiceId(null)}
                                className="h-7 w-7 text-muted hover:text-foreground"
                              >
                                <X className="h-3.5 w-3.5" />
                              </Button>
                            </div>
                          </div>

                          <div className="flex items-center gap-2">
                            <Input
                              fullWidth
                              variant="primary"
                              value={previewText}
                              onChange={(e) => setPreviewText(e.target.value)}
                              placeholder={t("clonePreviewPlaceholder")}
                            />
                            <Button
                              variant="primary"
                              className="shrink-0"
                              isDisabled={!activePreviewModelId}
                              isPending={previewMut.isPending}
                              onPress={() => previewMut.mutate(voice.id)}
                            >
                              {previewMut.isPending ? t("clonePreviewGenerating") : t("play")}
                            </Button>
                          </div>

                          <VoiceToneControls
                            compact
                            value={previewTone}
                            onChange={setPreviewTone}
                            disabled={previewMut.isPending || saveToneMut.isPending}
                          />

                          {!isSameVoiceTone(previewTone, savedTone) && (
                            <div className="flex justify-end">
                              <Button
                                size="sm"
                                variant="secondary"
                                isPending={saveToneMut.isPending}
                                onPress={() =>
                                  saveToneMut.mutate({ voiceId: voice.id, tone: previewTone })
                                }
                              >
                                {t("voiceToneSaveBtn")}
                              </Button>
                            </div>
                          )}

                          {previewResult && previewResult.voiceId === voice.id && (
                            <AudioPlayerBar
                              variant="docked"
                              src={previewResult.src}
                              subtitle={`${voice.name} · ${previewResult.durationSec.toFixed(1)}s`}
                              autoPlay
                              downloadName={previewResult.filename}
                            />
                          )}
                        </div>
                      )}

                      {voice.samples.length > 0 && (
                        <div className="space-y-2.5 border-t border-separator pt-3">
                          {voice.samples.map((sample) => (
                            <SampleRow
                              key={sample.id}
                              voiceId={voice.id}
                              sample={sample}
                              baseUrl={baseUrl}
                              onChanged={() =>
                                queryClient.invalidateQueries({ queryKey: ["voices"] })
                              }
                              onError={(msg) =>
                                toast.danger(t("toastErrorTitle"), {
                                  description: msg,
                                  timeout: 6000,
                                })
                              }
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </Card.Content>
        </Card>
      )}
        </Tabs.Panel>

        <Tabs.Panel id="design" className="pt-5">
          <VoiceDesignPanel
            models={ttsModels}
            drivers={drivers}
            onSaved={() => {
              setVoicesTab("library");
              setCreatorOpen(false);
            }}
          />
        </Tabs.Panel>
      </Tabs>

      <VoicePresetEditModal
        modelId={editingPreset?.modelId ?? ""}
        voice={editingPreset?.option ?? null}
        onClose={() => setEditingPreset(null)}
      />
    </div>
  );
}
