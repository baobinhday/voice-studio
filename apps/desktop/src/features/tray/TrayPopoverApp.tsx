import { useEffect, useState } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { Button, Chip, Skeleton } from "@heroui/react";
import {
  Activity,
  Check,
  Copy,
  Cpu,
  FolderOpen,
  HardDrive,
  MemoryStick,
  Mic,
  MicOff,
  Power,
  RotateCw,
  SquareArrowOutUpRight,
  Trash2,
  X,
} from "lucide-react";

import { type Locale, SUPPORTED_LOCALES, useI18nStore, useT } from "../../app/i18n";
import { useThemeStore, useThemeSync } from "../../app/theme";
import {
  apiFetch,
  formatBytes,
  getDesktopSidecarStatus,
  isTauriRuntime,
  refreshEngineBaseUrl,
  restartDesktopEngine,
  type SystemStatus,
  tauriInvoke,
  useEngineUrlStore,
} from "../../lib/api";

interface StorageStatsSnapshot {
  hf_home?: { path: string; bytes: number; files: number; exists: boolean };
  outputs?: { path: string; bytes: number; files: number; exists: boolean };
  total_bytes?: number;
  disk?: { free_bytes?: number; available_bytes?: number; total_bytes?: number } | null;
}

interface DictationSnapshot {
  status: string;
  last_text: string;
  config: {
    hotkey: string;
    auto_paste: boolean;
    language: string;
    stt_model_id: string | null;
  };
}

const VALID_LOCALES = new Set<string>(SUPPORTED_LOCALES.map((item) => item.id));

const trayQueryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: true,
    },
  },
});

function formatDurationCompact(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  if (safe < 60) return `${safe}s`;
  const mins = Math.floor(safe / 60);
  if (mins < 60) return `${mins}m ${safe % 60}s`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m`;
}

function formatIdleShort(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  if (safe < 60) return `${safe}s`;
  return `${Math.floor(safe / 60)}m`;
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

function formatHotkeyBadge(hotkey: string): string {
  const isMac = navigator.userAgent.includes("Mac");
  return hotkey
    .replace("CommandOrControl", isMac ? "⌘" : "Ctrl")
    .replace("Control", "Ctrl")
    .replace("Shift", isMac ? "⇧" : "Shift")
    .replace("Alt", isMac ? "⌥" : "Alt")
    .replace(/\+/g, isMac ? "" : "+");
}

function syncPrefsFromStorage() {
  try {
    const savedLocale = localStorage.getItem("voice-studio-locale");
    if (savedLocale && VALID_LOCALES.has(savedLocale)) {
      useI18nStore.getState().setLocale(savedLocale as Locale);
    }
    const savedTheme = localStorage.getItem("voice-studio-theme");
    if (savedTheme === "light" || savedTheme === "dark" || savedTheme === "system") {
      useThemeStore.getState().setMode(savedTheme);
    }
  } catch {
    // ignore storage read errors
  }
}

function MeterBar({ percent, tone = "accent" }: { percent: number; tone?: "accent" | "warning" | "danger" }) {
  const clamped = Math.max(0, Math.min(100, percent));
  const fillClass =
    tone === "danger"
      ? "bg-danger"
      : tone === "warning"
        ? "bg-warning"
        : "bg-accent";
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-tertiary">
      <div
        className={`h-full rounded-full transition-all duration-300 ${fillClass}`}
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
}

function TrayPopoverContent() {
  useThemeSync();
  const { t } = useT();
  const queryClient = useQueryClient();
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const [dictation, setDictation] = useState<DictationSnapshot | null>(null);
  const [dictationLoaded, setDictationLoaded] = useState(!isTauriRuntime());
  const [copiedKey, setCopiedKey] = useState<"rest" | "mcp" | null>(null);

  useEffect(() => {
    void refreshEngineBaseUrl();
    syncPrefsFromStorage();

    const onFocus = () => syncPrefsFromStorage();
    const onStorage = () => syncPrefsFromStorage();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isTauriRuntime()) {
        void tauriInvoke("hide_tray_popover_cmd");
      }
    };
    window.addEventListener("focus", onFocus);
    window.addEventListener("storage", onStorage);
    window.addEventListener("keydown", onKeyDown);

    let unlistenState: (() => void) | undefined;
    let unlistenResult: (() => void) | undefined;
    if (isTauriRuntime()) {
      void tauriInvoke<DictationSnapshot>("get_dictation_state")
        .then(setDictation)
        .catch(() => {})
        .finally(() => setDictationLoaded(true));
      void import("@tauri-apps/api/event").then(async ({ listen }) => {
        unlistenState = await listen<DictationSnapshot>("dictation://state", (evt) => {
          setDictation(evt.payload);
          setDictationLoaded(true);
        });
        unlistenResult = await listen<DictationSnapshot>("dictation://result", (evt) => {
          setDictation(evt.payload);
          setDictationLoaded(true);
        });
      });
    }

    return () => {
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener("keydown", onKeyDown);
      unlistenState?.();
      unlistenResult?.();
    };
  }, []);

  const sidecarQuery = useQuery({
    queryKey: ["tray-sidecar-status"],
    queryFn: getDesktopSidecarStatus,
    refetchInterval: 3000,
    enabled: isTauriRuntime(),
  });

  const statusQuery = useQuery({
    queryKey: ["tray-system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 3000,
  });

  const storageQuery = useQuery({
    queryKey: ["tray-system-storage"],
    queryFn: () => apiFetch<StorageStatsSnapshot>("/api/v1/system/storage?scope=tray"),
    refetchInterval: 30000,
    staleTime: 20000,
  });

  const restartMut = useMutation({
    mutationFn: () => restartDesktopEngine(),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["tray-sidecar-status"] });
      void queryClient.invalidateQueries({ queryKey: ["tray-system-status"] });
    },
  });

  const unloadOneMut = useMutation({
    mutationFn: (modelId: string) =>
      apiFetch(`/api/v1/models/${encodeURIComponent(modelId)}/unload`, { method: "POST" }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["tray-system-status"] });
    },
  });

  const unloadAllMut = useMutation({
    mutationFn: () => apiFetch("/api/v1/models/unload-all", { method: "POST" }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["tray-system-status"] });
    },
  });

  const toggleDictationMut = useMutation({
    mutationFn: () => tauriInvoke<DictationSnapshot>("toggle_dictation_cmd"),
    onSuccess: (snap) => setDictation(snap),
  });

  const sys = statusQuery.data;
  const sidecar = sidecarQuery.data;
  const storage = storageQuery.data;

  const isStatusLoading = statusQuery.isPending && !statusQuery.isError;
  const isStorageLoading = storageQuery.isPending && !storageQuery.isError;
  const isOnline = Boolean(sys && !statusQuery.isError);
  const isError =
    sidecar?.phase === "error" || (statusQuery.isError && !restartMut.isPending && sidecar?.phase !== "starting");
  const isHeaderLoading = isStatusLoading && !isError && !sidecar;
  const statusLabel = isOnline
    ? t("statusOnline")
    : isError
      ? t("statusError")
      : sidecar?.phase === "provisioning"
        ? t("statusProvisioning")
        : t("statusOffline");
  const statusDotClass = isOnline
    ? "bg-success"
    : isError
      ? "bg-danger"
      : "bg-warning animate-pulse";

  const cpuPercent = Math.round(sys?.cpu?.percent ?? 0);
  const ramPercent = Math.round(sys?.memory?.percent ?? 0);
  const ramTone: "accent" | "warning" | "danger" =
    ramPercent >= 90 ? "danger" : ramPercent >= 75 ? "warning" : "accent";
  const engineRss = sys?.memory?.app_rss_bytes ?? 0;
  const preferredDevice = (sys?.hardware?.preferred_device ?? "cpu").toUpperCase();
  const slots = sys ? Object.entries(sys.pool.slots) : [];
  const activeJobs =
    sys?.jobs.filter((j) => j.status === "running" || j.status === "queued") ?? [];
  const stats = sys?.stats;

  const restUrl = `${baseUrl}/v1`;
  const mcpUrl = `${baseUrl}/mcp`;
  const freeDiskBytes =
    storage?.disk?.available_bytes ?? storage?.disk?.free_bytes ?? null;

  const copyEndpoint = async (key: "rest" | "mcp", url: string) => {
    try {
      await navigator.clipboard.writeText(url);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((prev) => (prev === key ? null : prev));
      }, 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleOpenOutputs = async () => {
    const outPath = storage?.outputs?.path;
    if (!outPath || !isTauriRuntime()) return;
    try {
      await tauriInvoke("open_folder", { path: outPath });
    } catch {
      // ignore folder open errors
    }
  };

  const dictStatus = dictation?.status ?? "idle";
  const isRecording = dictStatus === "recording";
  const isTranscribing = dictStatus === "transcribing";

  return (
    <div className="flex h-screen w-full flex-col overflow-hidden rounded-xl border border-black/10 bg-background text-foreground select-none dark:border-white/12">
      {/* Header */}
      <header className="flex shrink-0 items-center justify-between gap-2 border-b border-separator bg-surface px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          {isHeaderLoading ? (
            <Skeleton className="h-2.5 w-2.5 shrink-0 rounded-full" />
          ) : (
            <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${statusDotClass}`} />
          )}
          <div className="min-w-0">
            <div className="truncate text-xs font-semibold leading-tight tracking-tight">
              {t("appTitle")}
            </div>
            {isHeaderLoading ? (
              <Skeleton className="mt-0.5 h-3 w-16 rounded" />
            ) : (
              <div className="flex items-center gap-1.5 text-[10px] text-muted">
                <span>{statusLabel}</span>
                {sys?.config?.lan_mode && (
                  <span className="rounded bg-accent/15 px-1 py-0 text-[9px] font-semibold text-accent">
                    LAN
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        <Button
          isIconOnly
          size="sm"
          variant="ghost"
          aria-label={t("restartEngine")}
          isPending={restartMut.isPending}
          isDisabled={!isTauriRuntime()}
          onPress={() => restartMut.mutate()}
        >
          <RotateCw className="h-3.5 w-3.5" />
        </Button>
      </header>

      {/* Scrollable Body */}
      <main className="min-h-0 flex-1 space-y-2 overflow-y-auto px-2.5 py-2.5">
        {/* 1. Resources */}
        <section className="rounded-lg border border-separator bg-surface p-2.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold">
              <Cpu className="h-3.5 w-3.5 text-accent" />
              {t("traySectionResources")}
            </span>
            {isStatusLoading ? (
              <Skeleton className="h-4 w-10 rounded-full" />
            ) : (
              <Chip size="sm" variant="soft" className="h-4 px-1.5 text-[10px] font-mono">
                {preferredDevice}
              </Chip>
            )}
          </div>

          <div className="space-y-2">
            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-muted">CPU</span>
                {isStatusLoading ? (
                  <Skeleton className="h-3 w-8 rounded" />
                ) : (
                  <span className="font-mono tabular-nums">{cpuPercent}%</span>
                )}
              </div>
              {isStatusLoading ? (
                <Skeleton className="h-1.5 w-full rounded-full" />
              ) : (
                <MeterBar percent={cpuPercent} />
              )}
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-muted">{t("memoryLabel")}</span>
                {isStatusLoading ? (
                  <Skeleton className="h-3 w-24 rounded" />
                ) : (
                  <span className="font-mono tabular-nums">
                    {sys
                      ? `${formatBytes(sys.memory.used_bytes)} / ${formatBytes(sys.memory.total_bytes)} (${ramPercent}%)`
                      : "—"}
                  </span>
                )}
              </div>
              {isStatusLoading ? (
                <Skeleton className="h-1.5 w-full rounded-full" />
              ) : (
                <MeterBar percent={ramPercent} tone={ramTone} />
              )}
            </div>
          </div>

          <div className="mt-2 flex items-center justify-between border-t border-separator pt-1.5 text-[10px] text-muted">
            <span className="flex items-center gap-1">
              {t("trayEngineRamLabel")}:{" "}
              {isStatusLoading ? (
                <Skeleton className="h-3 w-12 rounded" />
              ) : (
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {engineRss > 0 ? formatBytes(engineRss) : "—"}
                </strong>
              )}
            </span>
            <span className="flex items-center gap-1 font-mono tabular-nums">
              {t("trayIdleLabel")}:{" "}
              {isStatusLoading ? (
                <Skeleton className="h-3 w-9 rounded" />
              ) : (
                <span>{sys?.pool.idle_unload_sec ?? 300}s</span>
              )}
            </span>
          </div>
        </section>

        {/* 2. Loaded Models */}
        <section className="rounded-lg border border-separator bg-surface p-2.5">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold">
              <MemoryStick className="h-3.5 w-3.5 text-accent" />
              {t("traySectionModels")}
              {!isStatusLoading ? ` (${slots.length})` : ""}
            </span>
            {slots.length > 0 && (
              <Button
                size="sm"
                variant="secondary"
                className="h-5 px-2 text-[10px]"
                isPending={unloadAllMut.isPending}
                onPress={() => unloadAllMut.mutate()}
              >
                <Trash2 className="h-3 w-3" />
                {t("unloadAll")}
              </Button>
            )}
          </div>

          {isStatusLoading ? (
            <div className="flex items-center justify-between gap-2 rounded-md border border-separator bg-surface-secondary px-2 py-1.5">
              <div className="min-w-0 flex-1 space-y-1">
                <Skeleton className="h-3 w-2/3 rounded" />
                <Skeleton className="h-2.5 w-1/3 rounded" />
              </div>
              <Skeleton className="h-5 w-5 shrink-0 rounded" />
            </div>
          ) : slots.length === 0 ? (
            <p className="py-1 text-[11px] text-muted">{t("trayNoModelsLoaded")}</p>
          ) : (
            <div className="space-y-1.5">
              {slots.map(([slotKey, slot]) => (
                <div
                  key={slotKey}
                  className="flex items-center justify-between gap-2 rounded-md border border-separator bg-surface-secondary px-2 py-1.5"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[11px] font-medium" title={slot.hf_repo_id}>
                      {shortRepoName(slot.hf_repo_id)}
                    </div>
                    <div className="flex items-center gap-1.5 text-[10px] text-muted">
                      <span className="uppercase">{slot.task_type}</span>
                      <span>·</span>
                      <span className="font-mono tabular-nums">
                        {formatIdleShort(slot.idle_sec)}
                      </span>
                    </div>
                  </div>
                  <Button
                    isIconOnly
                    size="sm"
                    variant="ghost"
                    className="h-6 w-6 min-w-6"
                    aria-label={`Unload ${slot.hf_repo_id}`}
                    isPending={
                      unloadOneMut.isPending && unloadOneMut.variables === slot.model_id
                    }
                    onPress={() => unloadOneMut.mutate(slot.model_id)}
                  >
                    <X className="h-3 w-3" />
                  </Button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 3. Queue & Activity Stats */}
        <section className="rounded-lg border border-separator bg-surface p-2.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold">
              <Activity className="h-3.5 w-3.5 text-accent" />
              {t("traySectionStats")}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <div className="rounded-md bg-surface-secondary px-2 py-1.5 text-center">
              {isStatusLoading ? (
                <Skeleton className="mx-auto my-0.5 h-4 w-8 rounded" />
              ) : (
                <div className="text-sm font-semibold leading-tight tabular-nums">
                  {stats?.installed_models_count ?? "—"}
                </div>
              )}
              <div className="truncate text-[10px] text-muted">{t("trayStatModels")}</div>
            </div>
            <div className="rounded-md bg-surface-secondary px-2 py-1.5 text-center">
              {isStatusLoading ? (
                <Skeleton className="mx-auto my-0.5 h-4 w-8 rounded" />
              ) : (
                <div className="text-sm font-semibold leading-tight tabular-nums">
                  {stats?.total_generations ?? "—"}
                </div>
              )}
              <div className="truncate text-[10px] text-muted">
                {stats && stats.total_audio_seconds > 0
                  ? formatDurationCompact(stats.total_audio_seconds)
                  : t("trayStatGenerations")}
              </div>
            </div>
            <div className="rounded-md bg-surface-secondary px-2 py-1.5 text-center">
              {isStatusLoading ? (
                <Skeleton className="mx-auto my-0.5 h-4 w-8 rounded" />
              ) : (
                <div className="text-sm font-semibold leading-tight tabular-nums">
                  {activeJobs.length}
                </div>
              )}
              <div className="truncate text-[10px] text-muted">{t("trayStatJobs")}</div>
            </div>
          </div>

          {activeJobs.length > 0 && (
            <div className="mt-2 space-y-1.5 border-t border-separator pt-2">
              {activeJobs.slice(0, 3).map((job) => (
                <div key={job.id} className="space-y-1">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="truncate font-medium">
                      {job.job_type}
                      {job.meta?.repo_id ? ` · ${shortRepoName(job.meta.repo_id)}` : ""}
                    </span>
                    <span className="font-mono text-muted tabular-nums">
                      {Math.round(job.progress * 100)}%
                    </span>
                  </div>
                  <MeterBar percent={job.progress * 100} />
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 4. Storage Snapshot */}
        <section className="rounded-lg border border-separator bg-surface p-2.5">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold">
              <HardDrive className="h-3.5 w-3.5 text-accent" />
              {t("traySectionStorage")}
            </span>
            <Button
              size="sm"
              variant="ghost"
              className="h-5 px-1.5 text-[10px]"
              isDisabled={!storage?.outputs?.path || !isTauriRuntime()}
              onPress={() => void handleOpenOutputs()}
            >
              <FolderOpen className="h-3 w-3" />
              {t("trayOpenOutputs")}
            </Button>
          </div>

          <div className="grid grid-cols-3 gap-1.5 text-[10px]">
            <div className="rounded-md bg-surface-secondary px-2 py-1">
              <div className="truncate text-muted">{t("trayStorageModelsLabel")}</div>
              {isStorageLoading ? (
                <Skeleton className="mt-1 h-3.5 w-12 rounded" />
              ) : (
                <div className="font-mono text-[11px] font-medium text-foreground tabular-nums">
                  {storage?.hf_home ? formatBytes(storage.hf_home.bytes) : "—"}
                </div>
              )}
            </div>
            <div className="rounded-md bg-surface-secondary px-2 py-1">
              <div className="truncate text-muted">{t("trayStorageOutputsLabel")}</div>
              {isStorageLoading ? (
                <Skeleton className="mt-1 h-3.5 w-12 rounded" />
              ) : (
                <div className="font-mono text-[11px] font-medium text-foreground tabular-nums">
                  {storage?.outputs ? formatBytes(storage.outputs.bytes) : "—"}
                </div>
              )}
            </div>
            <div className="rounded-md bg-surface-secondary px-2 py-1">
              <div className="truncate text-muted">{t("trayDiskFreeLabel")}</div>
              {isStorageLoading ? (
                <Skeleton className="mt-1 h-3.5 w-12 rounded" />
              ) : (
                <div className="font-mono text-[11px] font-medium text-foreground tabular-nums">
                  {freeDiskBytes !== null ? formatBytes(freeDiskBytes) : "—"}
                </div>
              )}
            </div>
          </div>
        </section>

        {/* 5. Quick Controls & Endpoints */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-1.5">
              {isRecording ? (
                <Mic className="h-3.5 w-3.5 shrink-0 text-danger animate-pulse" />
              ) : (
                <MicOff className="h-3.5 w-3.5 shrink-0 text-muted" />
              )}
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold">
                  <span>{t("trayDictationLabel")}</span>
                  {dictation?.config?.hotkey && (
                    <span className="rounded bg-surface-secondary px-1 font-mono text-[9px] font-normal text-muted">
                      {formatHotkeyBadge(dictation.config.hotkey)}
                    </span>
                  )}
                </div>
                {!dictationLoaded ? (
                  <Skeleton className="mt-0.5 h-3 w-16 rounded" />
                ) : (
                  <div className="text-[10px] text-muted">
                    {isRecording
                      ? t("trayDictationRecording")
                      : isTranscribing
                        ? t("trayDictationTranscribing")
                        : t("trayDictationIdle")}
                  </div>
                )}
              </div>
            </div>

            <Button
              size="sm"
              variant={isRecording ? "danger" : "secondary"}
              className="h-6 px-2.5 text-[10px]"
              isDisabled={!isTauriRuntime() || isTranscribing}
              isPending={toggleDictationMut.isPending}
              onPress={() => toggleDictationMut.mutate()}
            >
              {isRecording ? t("trayDictationStop") : t("trayDictationStart")}
            </Button>
          </div>

          <div className="space-y-1 border-t border-separator pt-2">
            <div className="flex items-center justify-between gap-1.5 rounded-md bg-surface-secondary px-2 py-1">
              <div className="min-w-0">
                <span className="mr-1.5 text-[9px] font-semibold uppercase text-muted">
                  REST
                </span>
                <span className="truncate font-mono text-[10px]">{restUrl}</span>
              </div>
              <button
                type="button"
                aria-label="Copy REST API URL"
                onClick={() => void copyEndpoint("rest", restUrl)}
                className="shrink-0 rounded p-1 text-muted hover:bg-surface-tertiary hover:text-foreground"
              >
                {copiedKey === "rest" ? (
                  <Check className="h-3 w-3 text-success" />
                ) : (
                  <Copy className="h-3 w-3" />
                )}
              </button>
            </div>

            <div className="flex items-center justify-between gap-1.5 rounded-md bg-surface-secondary px-2 py-1">
              <div className="min-w-0">
                <span className="mr-1.5 text-[9px] font-semibold uppercase text-muted">
                  MCP
                </span>
                <span className="truncate font-mono text-[10px]">{mcpUrl}</span>
              </div>
              <button
                type="button"
                aria-label="Copy MCP URL"
                onClick={() => void copyEndpoint("mcp", mcpUrl)}
                className="shrink-0 rounded p-1 text-muted hover:bg-surface-tertiary hover:text-foreground"
              >
                {copiedKey === "mcp" ? (
                  <Check className="h-3 w-3 text-success" />
                ) : (
                  <Copy className="h-3 w-3" />
                )}
              </button>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="flex shrink-0 items-center justify-between gap-2 border-t border-separator bg-surface px-2.5 py-2">
        <Button
          size="sm"
          variant="primary"
          className="flex-1"
          onPress={() => {
            if (isTauriRuntime()) {
              void tauriInvoke("open_main_window");
            }
          }}
        >
          <SquareArrowOutUpRight className="h-3.5 w-3.5" />
          {t("trayOpenStudio")}
        </Button>

        <Button
          size="sm"
          variant="danger-soft"
          onPress={() => {
            if (isTauriRuntime()) {
              void tauriInvoke("quit_app");
            }
          }}
        >
          <Power className="h-3.5 w-3.5" />
          {t("trayQuit")}
        </Button>
      </footer>
    </div>
  );
}

export function TrayPopoverApp() {
  return (
    <QueryClientProvider client={trayQueryClient}>
      <TrayPopoverContent />
    </QueryClientProvider>
  );
}

export default TrayPopoverApp;
