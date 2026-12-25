// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Card,
  Chip,
  Input,
  Label,
  ListBox,
  Select,
  Spinner,
  Switch,
  Tabs,
  TextArea,
  toast,
} from "@heroui/react";
import {
  ArrowRight,
  Captions,
  Copy,
  Download,
  FileText,
  Keyboard,
  Mic,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  X,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { LanguagePicker } from "../../components/LanguagePicker";
import { MicUnavailableAlert } from "../../components/MicUnavailableAlert";
import {
  apiFetch,
  formatBytes,
  type InstalledModel,
  sortInstalledModels,
  isTauriRuntime,
  saveTextExport,
  type SttTranscribeResult,
  tauriInvoke,
  transcribeAudioFile,
  transcribeLocalMediaPath,
  useSttProgressStore,
} from "../../lib/api";
import { useMicRecorder } from "../../lib/useMicRecorder";
import { canRecordMic, copyText } from "../../lib/webCompat";

const INLINE_PREVIEW_MAX_BYTES = 150 * 1024 * 1024;
const SEGMENTS_PAGE_SIZE = 200;

interface LocalPickedMedia {
  path: string;
  name: string;
  size: number;
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

function formatSegTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  const rem = (sec % 60).toFixed(1).padStart(4, "0");
  if (hrs > 0) {
    return `${hrs}:${mins.toString().padStart(2, "0")}:${rem}`;
  }
  return `${mins}:${rem}`;
}

function formatDurationHms(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const total = Math.floor(sec);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) {
    return `${hrs}:${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
  }
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function SpeechToTextPage() {
  const { t } = useT();
  const setActiveTab = useNavStore((s) => s.setActiveTab);
  const sendSrtToDubbing = useNavStore((s) => s.sendSrtToDubbing);

  const [subTab, setSubTab] = useState<"transcribe" | "dictation">("transcribe");

  // File / Video -> Text & Subtitles state
  const [selectedModelId, setSelectedModelId] = useState("");
  const [fileLang, setFileLang] = useState("auto");
  const [taskMode, setTaskMode] = useState<"transcribe" | "translate">("transcribe");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedLocalFile, setSelectedLocalFile] = useState<LocalPickedMedia | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [resultView, setResultView] = useState<"text" | "subtitles">("text");
  const [visibleCount, setVisibleCount] = useState(SEGMENTS_PAGE_SIZE);
  const [result, setResult] = useState<SttTranscribeResult | null>(null);
  const sttProgress = useSttProgressStore((s) => s.active);
  const mic = useMicRecorder();

  // Global Dictation state
  const [hotkey, setHotkey] = useState("CommandOrControl+Shift+Space");
  const [autoPaste, setAutoPaste] = useState(true);
  const [dictLang, setDictLang] = useState("en");
  const [dictModelId, setDictModelId] = useState("");
  const [dictStatus, setDictStatus] = useState("idle");
  const [lastText, setLastText] = useState("");

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  const sttModels = sortInstalledModels(
    (modelsQuery.data?.models ?? []).filter((m) => m.task_type === "stt"),
  );
  const activeModel =
    sttModels.find((m) => m.id === selectedModelId) ??
    sttModels.find((m) => m.loaded) ??
    sttModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";

  useEffect(() => {
    if (!selectedFile || selectedFile.size > INLINE_PREVIEW_MAX_BYTES) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    tauriInvoke<{
      status: string;
      last_text: string;
      config: { hotkey: string; auto_paste: boolean; language: string; stt_model_id: string | null };
    }>("get_dictation_state")
      .then((res) => {
        setDictStatus(res.status);
        setLastText(res.last_text);
        setHotkey(res.config.hotkey);
        setAutoPaste(res.config.auto_paste);
        setDictLang(res.config.language);
        setDictModelId(res.config.stt_model_id ?? "");
      })
      .catch(() => {});
  }, []);

  const transcribeMut = useMutation({
    mutationFn: (recording: File | null) => {
      const opts = {
        modelId: activeModelId || undefined,
        language: fileLang,
        task: taskMode,
      };
      if (recording) {
        return transcribeAudioFile(recording, opts);
      }
      if (selectedLocalFile) {
        return transcribeLocalMediaPath(selectedLocalFile.path, opts);
      }
      if (selectedFile) {
        return transcribeAudioFile(selectedFile, opts);
      }
      throw new Error("No audio or video file selected");
    },
    onSuccess: (res) => {
      setVisibleCount(SEGMENTS_PAGE_SIZE);
      setResult(res);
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

  // The recorder keeps the callback from when it started, so read the latest options through a ref.
  const transcribeRecordingRef = useRef<(file: File) => void>(() => {});
  transcribeRecordingRef.current = (file) => {
    setSelectedLocalFile(null);
    setSelectedFile(file);
    setVisibleCount(SEGMENTS_PAGE_SIZE);
    setResult(null);
    if (activeModelId) transcribeMut.mutate(file);
  };

  const toggleRecording = async () => {
    if (mic.isRecording) {
      mic.stop();
      return;
    }
    try {
      await mic.start("recording", (file) => transcribeRecordingRef.current(file));
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const cancelTranscribeMut = useMutation({
    mutationFn: (jobId: string) => apiFetch(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  });

  const handleChooseMediaClick = async (e: React.MouseEvent<HTMLLabelElement>) => {
    if (!isTauriRuntime()) return;
    e.preventDefault();
    try {
      const picked = await tauriInvoke<LocalPickedMedia | null>("pick_media_file");
      if (picked) {
        setSelectedLocalFile(picked);
        setSelectedFile(null);
        setVisibleCount(SEGMENTS_PAGE_SIZE);
        setResult(null);
      }
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const saveDictationConfig = async () => {
    if (!isTauriRuntime()) {
      toast.warning(t("toastErrorTitle"), {
        description: "Shortcut setup requires running inside the desktop app.",
        timeout: 5000,
      });
      return;
    }
    try {
      await tauriInvoke("update_dictation_config", {
        hotkey,
        autoPaste,
        language: dictLang,
        sttModelId: dictModelId || null,
      });
      toast.success(t("toastSettingsSaved"), { description: hotkey });
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Failed to save dictation config",
        timeout: 6000,
      });
    }
  };

  const toggleDictationNow = async () => {
    if (!isTauriRuntime()) {
      toast.warning(t("toastErrorTitle"), {
        description: "Voice dictation requires running inside the desktop app.",
        timeout: 5000,
      });
      return;
    }
    try {
      const res = await tauriInvoke<{ status: string; last_text: string }>("toggle_dictation_cmd");
      setDictStatus(res.status);
      setLastText(res.last_text);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Dictation error",
        timeout: 6000,
      });
    }
  };

  const openPermission = async (kind: string) => {
    if (!isTauriRuntime()) return;
    await tauriInvoke("open_permission_settings", { kind }).catch(() => {});
  };

  const activeMediaName = selectedLocalFile?.name ?? selectedFile?.name ?? "";
  const activeMediaSize = selectedLocalFile?.size ?? selectedFile?.size ?? 0;
  const hasMediaSelected = Boolean(selectedLocalFile || selectedFile);
  const baseFilename = activeMediaName ? activeMediaName.replace(/\.[^.]+$/, "") : "transcript";

  const sttBtnLabel = (() => {
    if (sttProgress?.recycling) return t("recyclingMemoryHint");
    if (sttProgress?.stage === "extracting") return t("sttStageExtracting");
    if (sttProgress?.stage === "analyzing") return t("sttStageAnalyzing");
    if (sttProgress?.totalChunks && sttProgress.totalChunks > 1) {
      return t("sttTranscribingChunks")
        .replace("{chunk}", String(sttProgress.chunk ?? 0))
        .replace("{total}", String(sttProgress.totalChunks));
    }
    return t("sttTranscribing");
  })();

  const displayedSegments = result ? result.segments.slice(0, visibleCount) : [];
  const hasMoreSegments = Boolean(result && result.segments.length > visibleCount);
  const srtPreviewText = result
    ? result.segments.length > SEGMENTS_PAGE_SIZE
      ? result.srt.split("\n\n").slice(0, visibleCount).join("\n\n")
      : result.srt
    : "";

  const copyResultText = async () => {
    if (!result) return;
    const content = resultView === "subtitles" ? result.srt || result.text : result.text;
    await copyText(content);
    toast.success(t("toastCopied"));
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{t("sttTitle")}</h1>
        <p className="mt-1 text-sm text-muted">{t(isTauriRuntime() ? "sttSubtitle" : "sttSubtitleWeb")}</p>
      </div>

      {sttModels.length === 0 && modelsQuery.isSuccess && (
        <Alert status="warning">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Title>{t("sttNoModelTitle")}</Alert.Title>
            <Alert.Description>{t("sttNoModelBody")}</Alert.Description>
          </Alert.Content>
          <Button size="sm" variant="primary" onPress={() => setActiveTab("models")}>
            {t("goToModelsBtn")}
          </Button>
        </Alert>
      )}

      <Tabs
        selectedKey={subTab}
        onSelectionChange={(k) => setSubTab(String(k) as "transcribe" | "dictation")}
      >
        {isTauriRuntime() && (
          <Tabs.ListContainer>
            <Tabs.List aria-label={t("sttTitle")}>
              <Tabs.Tab id="transcribe">
                <span className="inline-flex items-center gap-1.5">
                  <Captions className="h-3.5 w-3.5" />
                  {t("sttTabFile")}
                </span>
                <Tabs.Indicator />
              </Tabs.Tab>
              <Tabs.Tab id="dictation">
                <span className="inline-flex items-center gap-1.5">
                  <Keyboard className="h-3.5 w-3.5" />
                  {t("sttTabDictation")}
                </span>
                <Tabs.Indicator />
              </Tabs.Tab>
            </Tabs.List>
          </Tabs.ListContainer>
        )}

        {/* Tab 1: Audio / Video -> Text & SRT */}
        <Tabs.Panel id="transcribe" className="space-y-5 pt-5">
          <Card>
            <Card.Content className="space-y-5">
              <div className="grid items-start gap-4 sm:grid-cols-3">
                <Select
                  fullWidth
                  variant="secondary"
                  placeholder={t("sttNoModelTitle")}
                  isDisabled={sttModels.length === 0}
                  value={activeModelId || null}
                  onChange={(val) => {
                    if (val) setSelectedModelId(String(val));
                  }}
                >
                  <Label>{t("sttModelLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {sttModels.map((m) => (
                        <ListBox.Item key={m.id} id={m.id} textValue={shortRepoName(m.hf_repo_id)}>
                          <div className="flex items-center gap-1.5">
                            <span>{shortRepoName(m.hf_repo_id)}</span>
                            {m.native_supported && (
                              <Chip size="sm" variant="soft" color="success" className="h-4 px-1.5 text-[10px]">
                                {t("modelsNativeBadge")}
                              </Chip>
                            )}
                          </div>
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                <LanguagePicker
                  label={t("voiceLangLabel")}
                  value={fileLang}
                  onChange={setFileLang}
                  includeAuto
                />

                <Select
                  fullWidth
                  variant="secondary"
                  value={taskMode}
                  onChange={(val) => setTaskMode((val as "transcribe" | "translate") || "transcribe")}
                >
                  <Label>{t("sttModeLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      <ListBox.Item id="transcribe" textValue={t("sttModeTranscribe")}>
                        {t("sttModeTranscribe")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                      <ListBox.Item id="translate" textValue={t("sttModeTranslate")}>
                        {t("sttModeTranslate")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    </ListBox>
                  </Select.Popover>
                </Select>
              </div>

              <label
                onClick={handleChooseMediaClick}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) {
                    setSelectedLocalFile(null);
                    setSelectedFile(file);
                    setVisibleCount(SEGMENTS_PAGE_SIZE);
                    setResult(null);
                  }
                }}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-7 text-center transition-colors ${
                  isDragging
                    ? "border-accent bg-accent/10"
                    : "border-separator bg-surface-secondary/50 hover:border-accent/50"
                }`}
              >
                <Upload className="h-6 w-6 text-accent" />
                <span className="mt-2 text-sm font-medium text-foreground">
                  {t("sttDropTitle")}
                </span>
                <span className="mt-1 text-xs text-muted">{t("sttDropHint")}</span>
                <input
                  type="file"
                  accept="audio/*,video/*,.wav,.mp3,.m4a,.flac,.ogg,.opus,.aac,.mp4,.mov,.mkv,.webm,.avi,.m4v,.ts"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      setSelectedLocalFile(null);
                      setSelectedFile(file);
                      setVisibleCount(SEGMENTS_PAGE_SIZE);
                      setResult(null);
                    }
                  }}
                />
              </label>

              {!isTauriRuntime() && (
                <div className="space-y-3">
                  <MicUnavailableAlert />
                  <div className="flex flex-wrap items-center gap-3">
                    <Button
                      variant={mic.isRecording ? "danger" : "secondary"}
                      isDisabled={!canRecordMic() || transcribeMut.isPending}
                      onPress={toggleRecording}
                    >
                      {mic.isRecording ? (
                        <Square className="h-3.5 w-3.5" />
                      ) : (
                        <Mic className="h-4 w-4" />
                      )}
                      {mic.isRecording
                        ? `${t("stopRecordBtn")} (${formatDurationHms(mic.elapsedSec)})`
                        : t("recordMicBtn")}
                    </Button>
                    {mic.isRecording ? (
                      <div className="flex min-w-40 flex-1 items-center gap-2" role="status">
                        <div className="h-2 max-w-xs flex-1 overflow-hidden rounded-full bg-surface-tertiary">
                          <div
                            className="h-full bg-accent transition-[width] duration-75"
                            style={{ width: `${Math.max(4, mic.level)}%` }}
                          />
                        </div>
                        <span className="shrink-0 text-xs font-medium text-danger">
                          {t("cloneRecordingLabel")}
                        </span>
                      </div>
                    ) : (
                      <p className="min-w-40 flex-1 text-xs text-muted">{t("sttRecordHint")}</p>
                    )}
                  </div>
                </div>
              )}

              {hasMediaSelected && (
                <div className="space-y-3 rounded-xl border border-separator bg-surface-secondary/50 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-medium text-foreground">
                        {activeMediaName}
                      </span>
                      <Chip size="sm" variant="soft" color="default">
                        {formatBytes(activeMediaSize)}
                      </Chip>
                      {selectedLocalFile && (
                        <Chip size="sm" variant="soft" color="accent">
                          {t("sttDirectLocalBadge")}
                        </Chip>
                      )}
                    </div>
                    <Button
                      isIconOnly
                      size="sm"
                      variant="ghost"
                      aria-label={t("deleteBtn")}
                      onPress={() => {
                        setSelectedFile(null);
                        setSelectedLocalFile(null);
                        setVisibleCount(SEGMENTS_PAGE_SIZE);
                        setResult(null);
                      }}
                    >
                      <X className="h-4 w-4" />
                    </Button>
                  </div>

                  {previewUrl ? (
                    <AudioPlayerBar variant="compact" src={previewUrl} title={activeMediaName} />
                  ) : (
                    !selectedLocalFile &&
                    selectedFile &&
                    selectedFile.size > INLINE_PREVIEW_MAX_BYTES && (
                      <p className="text-xs text-muted">{t("sttLargeFileNoPreview")}</p>
                    )
                  )}

                  {transcribeMut.isPending && sttProgress && (
                    <div className="space-y-1.5">
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-tertiary">
                        <div
                          className="h-full rounded-full bg-accent transition-all duration-300"
                          style={{
                            width: `${Math.max(3, Math.min(100, Math.round(sttProgress.progress * 100)))}%`,
                          }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-[11px] text-muted tabular-nums">
                        <span>{sttBtnLabel}</span>
                        <span>
                          {sttProgress.totalSec && sttProgress.totalSec > 0
                            ? `${formatDurationHms(sttProgress.processedSec ?? 0)} / ${formatDurationHms(sttProgress.totalSec)} · `
                            : ""}
                          {Math.round(sttProgress.progress * 100)}%
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-end gap-2">
                    {transcribeMut.isPending && sttProgress?.jobId && (
                      <Button
                        size="sm"
                        variant="danger-soft"
                        isPending={cancelTranscribeMut.isPending}
                        onPress={() => cancelTranscribeMut.mutate(sttProgress.jobId)}
                      >
                        <Square className="h-3.5 w-3.5" />
                        {t("cancelGenerateBtn")}
                      </Button>
                    )}
                    <Button
                      variant="primary"
                      isDisabled={!activeModelId || !hasMediaSelected}
                      isPending={transcribeMut.isPending}
                      onPress={() => transcribeMut.mutate(null)}
                    >
                      {({ isPending }) => (
                        <>
                          {isPending ? (
                            <Spinner color="current" size="sm" />
                          ) : (
                            <Sparkles className="h-4 w-4" />
                          )}
                          {isPending ? sttBtnLabel : t("sttTranscribeBtn")}
                        </>
                      )}
                    </Button>
                  </div>
                </div>
              )}
            </Card.Content>
          </Card>

          {result && (
            <Card>
              <Card.Header className="flex-row flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <Card.Title>{t("sttResultTitle")}</Card.Title>
                  {result.language && (
                    <Chip size="sm" variant="soft" color="accent" className="uppercase">
                      {result.language}
                    </Chip>
                  )}
                  <Chip size="sm" variant="soft" color="default">
                    {t("sttSegmentsCount").replace("{count}", String(result.segments.length))}
                  </Chip>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    size="sm"
                    variant={resultView === "text" ? "primary" : "secondary"}
                    onPress={() => setResultView("text")}
                  >
                    <FileText className="h-3.5 w-3.5" />
                    {t("sttViewText")}
                  </Button>
                  <Button
                    size="sm"
                    variant={resultView === "subtitles" ? "primary" : "secondary"}
                    onPress={() => setResultView("subtitles")}
                  >
                    <Captions className="h-3.5 w-3.5" />
                    {t("sttViewSubtitles")}
                  </Button>
                </div>
              </Card.Header>

              <Card.Content className="space-y-4">
                {resultView === "text" ? (
                  <TextArea
                    rows={8}
                    fullWidth
                    readOnly
                    aria-label={t("sttViewText")}
                    variant="secondary"
                    value={result.text}
                    className="leading-relaxed"
                  />
                ) : (
                  <div className="space-y-3">
                    {result.segments.length > 0 && (
                      <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                        {displayedSegments.map((seg, idx) => (
                          <div
                            key={`${seg.start}-${idx}`}
                            className="flex items-start gap-3 rounded-lg border border-separator bg-surface-secondary/50 px-3 py-2 text-xs"
                          >
                            <span className="shrink-0 font-mono tabular-nums text-accent">
                              {formatSegTime(seg.start)} → {formatSegTime(seg.end)}
                            </span>
                            <span className="text-sm leading-relaxed text-foreground">
                              {seg.text}
                            </span>
                          </div>
                        ))}
                        {hasMoreSegments && (
                          <div className="pt-1">
                            <Button
                              size="sm"
                              variant="secondary"
                              fullWidth
                              onPress={() =>
                                setVisibleCount((prev) =>
                                  Math.min(prev + SEGMENTS_PAGE_SIZE, result.segments.length),
                                )
                              }
                            >
                              {t("sttShowMoreSegments")
                                .replace(
                                  "{step}",
                                  String(
                                    Math.min(
                                      SEGMENTS_PAGE_SIZE,
                                      result.segments.length - visibleCount,
                                    ),
                                  ),
                                )
                                .replace("{shown}", String(displayedSegments.length))
                                .replace("{total}", String(result.segments.length))}
                            </Button>
                          </div>
                        )}
                      </div>
                    )}

                    {result.segments.length > SEGMENTS_PAGE_SIZE && (
                      <p className="text-[11px] text-muted">
                        {t("sttSrtPreviewTruncated")
                          .replace("{shown}", String(displayedSegments.length))
                          .replace("{total}", String(result.segments.length))}
                      </p>
                    )}

                    <TextArea
                      rows={6}
                      fullWidth
                      readOnly
                      aria-label="SRT preview"
                      variant="secondary"
                      value={srtPreviewText}
                      className="font-mono text-xs"
                    />
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-separator pt-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Button size="sm" variant="secondary" onPress={copyResultText}>
                      <Copy className="h-3.5 w-3.5" />
                      {t("copyBtn")}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      onPress={() =>
                        saveTextExport(
                          `${baseFilename}.txt`,
                          result.text,
                          "text/plain;charset=utf-8",
                        ).catch((err) => {
                          toast.danger(t("toastErrorTitle"), {
                            description: err instanceof Error ? err.message : String(err),
                            timeout: 6000,
                          });
                        })
                      }
                    >
                      <Download className="h-3.5 w-3.5" />
                      {t("sttDownloadTxt")}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      isDisabled={!result.srt}
                      onPress={() =>
                        saveTextExport(
                          `${baseFilename}.srt`,
                          result.srt,
                          "application/x-subrip;charset=utf-8",
                        ).catch((err) => {
                          toast.danger(t("toastErrorTitle"), {
                            description: err instanceof Error ? err.message : String(err),
                            timeout: 6000,
                          });
                        })
                      }
                    >
                      <Download className="h-3.5 w-3.5" />
                      {t("sttDownloadSrt")}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      isDisabled={!result.vtt}
                      onPress={() =>
                        saveTextExport(
                          `${baseFilename}.vtt`,
                          result.vtt,
                          "text/vtt;charset=utf-8",
                        ).catch((err) => {
                          toast.danger(t("toastErrorTitle"), {
                            description: err instanceof Error ? err.message : String(err),
                            timeout: 6000,
                          });
                        })
                      }
                    >
                      <Download className="h-3.5 w-3.5" />
                      {t("sttDownloadVtt")}
                    </Button>
                  </div>

                  {result.srt && (
                    <Button
                      size="sm"
                      variant="primary"
                      onPress={() => sendSrtToDubbing(result.srt)}
                    >
                      {t("sttSendToDubbing")}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Button>
                  )}
                </div>
              </Card.Content>
            </Card>
          )}
        </Tabs.Panel>

        {/* Tab 2: Global Voice Dictation (desktop only) */}
        <Tabs.Panel id="dictation" className="pt-5">
          <Card>
            <Card.Header className="flex-row items-start justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <Keyboard className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("dictationTitle")}</Card.Title>
                  <Card.Description>{t("dictationSubtitle")}</Card.Description>
                </div>
              </div>
              <Chip size="sm" variant="soft" color="default" className="uppercase">
                {dictStatus}
              </Chip>
            </Card.Header>

            <Card.Content className="space-y-5">
              <div className="grid items-start gap-4 sm:grid-cols-3">
                <div className="flex flex-col gap-2">
                  <Label htmlFor="dictation-hotkey">{t("hotkeyLabel")}</Label>
                  <Input
                    id="dictation-hotkey"
                    fullWidth
                    variant="secondary"
                    value={hotkey}
                    onChange={(e) => setHotkey(e.target.value)}
                  />
                </div>

                <Select
                  fullWidth
                  variant="secondary"
                  value={dictModelId || "__first__"}
                  onChange={(val) =>
                    setDictModelId(val === "__first__" || !val ? "" : String(val))
                  }
                >
                  <Label>{t("sttModelLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      <ListBox.Item id="__first__" textValue={t("firstSttOption")}>
                        {t("firstSttOption")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                      {sttModels.map((m) => (
                        <ListBox.Item key={m.id} id={m.id} textValue={shortRepoName(m.hf_repo_id)}>
                          <div className="flex items-center gap-1.5">
                            <span>{shortRepoName(m.hf_repo_id)}</span>
                            {m.native_supported && (
                              <Chip size="sm" variant="soft" color="success" className="h-4 px-1.5 text-[10px]">
                                {t("modelsNativeBadge")}
                              </Chip>
                            )}
                          </div>
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                <LanguagePicker
                  label={t("voiceLangLabel")}
                  value={dictLang}
                  onChange={setDictLang}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <Switch isSelected={autoPaste} onChange={setAutoPaste}>
                  <Switch.Content>
                    <Switch.Control>
                      <Switch.Thumb />
                    </Switch.Control>
                    {t("autoPasteLabel")}
                  </Switch.Content>
                </Switch>

                <div className="flex flex-wrap gap-2">
                  <Button variant="secondary" onPress={saveDictationConfig}>
                    {t("saveDictationBtn")}
                  </Button>
                  <Button variant="primary" onPress={toggleDictationNow}>
                    {t("testDictationBtn")}
                  </Button>
                </div>
              </div>

              {lastText && (
                <div className="rounded-xl bg-surface-secondary p-3 text-xs text-foreground">
                  {lastText}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2 border-t border-separator pt-4 text-xs">
                <span className="inline-flex items-center gap-1.5 text-muted">
                  <ShieldCheck className="h-4 w-4 text-accent" />
                  {t("permissionsTitle")}:
                </span>
                <Button size="sm" variant="secondary" onPress={() => openPermission("microphone")}>
                  {t("permMic")}
                </Button>
                <Button size="sm" variant="secondary" onPress={() => openPermission("accessibility")}>
                  {t("permAccessibility")}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onPress={() => openPermission("screen_recording")}
                >
                  {t("permScreenAudio")}
                </Button>
              </div>
            </Card.Content>
          </Card>
        </Tabs.Panel>
      </Tabs>
    </div>
  );
}
