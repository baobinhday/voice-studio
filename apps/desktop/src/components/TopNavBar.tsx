import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button, Chip, Dropdown, Label, Popover, ProgressBar, Spinner, Tooltip, toast } from "@heroui/react";
import {
  Activity,
  AudioLines,
  Box,
  Bug,
  Check,
  ChevronDown,
  Cpu,
  Download,
  Info,
  MemoryStick,
  Mic,
  Moon,
  Music2,
  Pause,
  Play,
  Plus,
  Scissors,
  Sparkles,
  Sun,
  X,
} from "lucide-react";

import { type Locale, SUPPORTED_LOCALES, translate, useT } from "../app/i18n";
import { useNavStore } from "../app/nav";
import { useThemeStore } from "../app/theme";
import { AboutModal } from "./AboutModal";
import { LocaleFlag } from "./LocaleFlag";
import {
  clearStartupClientErrors,
  recordClientError,
  reportIssueToGitHub,
  useDiagnosticsStore,
} from "../lib/bugReport";
import {
  apiFetch,
  cancelHfDownload,
  formatBytes,
  getDesktopSidecarStatus,
  type InstalledModel,
  isTauriRuntime,
  openExternalUrl,
  pauseHfDownload,
  restartDesktopEngine,
  resumeHfDownload,
  type SystemStatus,
  useDownloadStore,
  useModelLoadStore,
  useProductionProgressStore,
} from "../lib/api";
import { checkLatestRelease } from "../lib/updateCheck";

const TELEGRAM_SUPPORT_URL = "https://t.me/+cnKrptqQetg1NTY1";

function TelegramIcon({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      className={className}
      aria-hidden="true"
    >
      <path d="M11.944 0A12 12 0 0 0 0 12a12 12 0 0 0 12 12 12 12 0 0 0 12-12A12 12 0 0 0 12 0a12 12 0 0 0-.056 0zm4.962 7.224c.1-.002.321.023.465.14a.506.506 0 0 1 .171.325c.016.093.036.306.02.472-.18 1.898-.962 6.502-1.36 8.627-.168.9-.499 1.201-.82 1.23-.696.065-1.225-.46-1.9-.902-1.056-.693-1.653-1.124-2.678-1.8-1.185-.78-.417-1.21.258-1.91.177-.184 3.247-2.977 3.307-3.23.007-.032.014-.15-.056-.212s-.174-.041-.249-.024c-.106.024-1.793 1.14-5.061 3.345-.48.33-.913.49-1.302.48-.428-.008-1.252-.241-1.865-.44-.752-.245-1.349-.374-1.297-.789.027-.216.325-.437.893-.663 3.498-1.524 5.83-2.529 6.998-3.014 3.332-1.386 4.025-1.627 4.476-1.635z" />
    </svg>
  );
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

function accelBadgeLabel(accelerators?: string[]): string {
  const accels = new Set((accelerators ?? []).map((a) => a.toLowerCase()));
  if (accels.has("mlx")) return "MLX";
  if (accels.has("cuda")) return "CUDA";
  if (accels.has("rocm")) return "ROCm";
  return "CPU";
}

function ramBarColor(percent: number): string {
  if (percent >= 85) return "bg-rose-500";
  if (percent >= 70) return "bg-amber-500";
  return "bg-emerald-500";
}

function isEffectiveDark(mode: "system" | "light" | "dark"): boolean {
  if (mode === "dark") return true;
  if (mode === "light") return false;
  if (typeof document !== "undefined") {
    return document.documentElement.classList.contains("dark");
  }
  return false;
}

export function TopNavBar() {
  const { locale, setLocale, t } = useT();
  const { setActiveTab, setSelectedTtsModelId } = useNavStore();
  const { mode: themeMode, setMode: setThemeMode } = useThemeStore();
  const activeDownloads = useDownloadStore((s) => s.active);
  const activeModelLoads = useModelLoadStore((s) => s.active);
  const activeProdJobs = useProductionProgressStore((s) => s.active);
  const hasUnreportedError = useDiagnosticsStore((s) => s.unreportedError);
  const queryClient = useQueryClient();

  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [downloadsOpen, setDownloadsOpen] = useState(false);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [switchingId, setSwitchingId] = useState<string | null>(null);
  const [downloadBusyRepo, setDownloadBusyRepo] = useState<string | null>(null);
  const notifiedUpdateRef = useRef<string | null>(null);
  const seenSidecarErrRef = useRef<string | null>(null);
  const seenFailedJobIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let cancelled = false;
    let unlistenFn: (() => void) | undefined;

    import("@tauri-apps/api/event")
      .then(({ listen }) =>
        listen("open-about", () => {
          setAboutOpen(true);
        }),
      )
      .then((unlisten) => {
        if (cancelled) {
          unlisten();
        } else {
          unlistenFn = unlisten;
        }
      })
      .catch(() => {});

    return () => {
      cancelled = true;
      if (unlistenFn) unlistenFn();
    };
  }, []);

  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 5000,
    retry: 2,
  });

  const sidecarQuery = useQuery({
    queryKey: ["sidecar-status"],
    queryFn: getDesktopSidecarStatus,
    enabled: isTauriRuntime() && !statusQuery.isSuccess,
    refetchInterval: 1500,
    retry: false,
  });

  const restartMutation = useMutation({
    mutationFn: restartDesktopEngine,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["sidecar-status"] });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
    enabled: !isTauriRuntime() || statusQuery.isSuccess,
  });

  useEffect(() => {
    if (statusQuery.isSuccess) {
      clearStartupClientErrors();
    }
  }, [statusQuery.isSuccess]);

  const updateQuery = useQuery({
    queryKey: ["app-latest-release"],
    queryFn: checkLatestRelease,
    staleTime: Number.POSITIVE_INFINITY,
    retry: false,
    refetchOnWindowFocus: false,
  });

  useEffect(() => {
    const update = updateQuery.data;
    if (!update || notifiedUpdateRef.current === update.version) return;
    notifiedUpdateRef.current = update.version;
    const toastId = toast.info(
      translate("aboutUpdateAvailable").replace("{version}", update.version),
      {
        timeout: 12000,
        description: (
          <button
            type="button"
            onClick={() => {
              setAboutOpen(true);
              toast.close(toastId);
            }}
            className="text-left underline decoration-accent/50 underline-offset-2 hover:text-accent"
          >
            {translate("aboutUpdateToastDesc")}
          </button>
        ),
        actionProps: {
          children: translate("aboutUpdateToastAction"),
          variant: "primary",
          onPress: () => {
            setAboutOpen(true);
            toast.close(toastId);
          },
        },
      },
    );
  }, [updateQuery.data]);

  const switchModelMutation = useMutation({
    mutationFn: (model: InstalledModel) => {
      setSwitchingId(model.id);
      return apiFetch<{ loaded?: boolean; status?: string }>(
        `/api/v1/models/${model.id}/load?async=true`,
        { method: "POST" },
      );
    },
    onMutate: (model) => {
      useModelLoadStore.getState().setLoading(model.id, {
        jobId: "pending",
        modelId: model.id,
        repoId: model.hf_repo_id,
        stage: "loading",
      });
    },
    onSuccess: (data, model) => {
      if (model.task_type === "tts") {
        setSelectedTtsModelId(model.id);
      }
      if (data?.loaded) {
        useModelLoadStore.getState().clearLoading(model.id);
        queryClient.invalidateQueries({ queryKey: ["models"] });
        queryClient.invalidateQueries({ queryKey: ["system-status"] });
        queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
        setModelMenuOpen(false);
        toast.success(t("toastModelLoaded"), {
          description: shortRepoName(model.hf_repo_id),
        });
      } else {
        setModelMenuOpen(false);
      }
    },
    onError: (err: Error, model) => {
      useModelLoadStore.getState().clearLoading(model.id);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
    onSettled: () => setSwitchingId(null),
  });

  const unloadAll = useMutation({
    mutationFn: () => apiFetch("/api/v1/models/unload-all", { method: "POST" }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      toast.success(t("toastModelsCleared"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const sys = statusQuery.data;

  useEffect(() => {
    const sidecar = sidecarQuery.data;
    if (sidecar?.phase === "error" || sidecar?.last_error) {
      const msg = (sidecar.last_error || "Sidecar failed to start").trim();
      if (msg && seenSidecarErrRef.current !== msg) {
        seenSidecarErrRef.current = msg;
        recordClientError({
          source: "api",
          title: "Engine startup error",
          message: msg,
        });
      }
    }
  }, [sidecarQuery.data]);

  useEffect(() => {
    const newestFailed = sys?.jobs.find((j) => j.status === "failed");
    if (newestFailed && seenFailedJobIdRef.current !== newestFailed.id) {
      seenFailedJobIdRef.current = newestFailed.id;
      recordClientError({
        source: "api",
        title: `Job failed (${newestFailed.job_type})`,
        message: newestFailed.error_message || "Background job failed",
      });
    }
  }, [sys?.jobs]);
  const models = modelsQuery.data?.models ?? [];
  const ttsModels = models.filter((m) => m.task_type === "tts");
  const sttModels = models.filter((m) => m.task_type === "stt");
  const musicModels = models.filter((m) => m.task_type === "music");
  const stemModels = models.filter((m) => m.task_type === "stem");
  const svcModels = models.filter((m) => m.task_type === "svc");
  const loadedTts = ttsModels.find((m) => m.loaded) ?? null;
  const loadedStt = sttModels.find((m) => m.loaded) ?? null;
  const loadedMusic = musicModels.find((m) => m.loaded) ?? null;
  const loadedStem = stemModels.find((m) => m.loaded) ?? null;
  const loadedSvc = svcModels.find((m) => m.loaded) ?? null;
  const loadedSlots = sys ? Object.values(sys.pool.slots) : [];

  const primaryActive = loadedTts ?? loadedStt ?? loadedMusic ?? loadedStem ?? loadedSvc;
  const extraSlotCount = Math.max(0, loadedSlots.length - (primaryActive ? 1 : 0));

  const activeLoadItem = Object.values(activeModelLoads)[0];
  const isModelLoading = switchModelMutation.isPending || Boolean(activeLoadItem);
  const downloadsList = Object.values(activeDownloads);
  const activeInstallJobs =
    sys?.jobs.filter(
      (j) => j.job_type === "hf_install" && (j.status === "running" || j.status === "queued"),
    ) ?? [];
  const activeNonDownloadJobs =
    sys?.jobs.filter(
      (j) => j.job_type !== "hf_install" && (j.status === "running" || j.status === "queued"),
    ) ?? [];
  const nonDownloadJobsCount = activeNonDownloadJobs.length;
  const totalActiveWorkers = activeNonDownloadJobs.reduce((sum, job) => {
    const liveProd = Object.values(activeProdJobs).find((p) => p?.jobId === job.id);
    const workers = liveProd?.workersUsed ?? job.meta?.workers_used ?? 1;
    return sum + Math.max(1, workers);
  }, 0);

  useEffect(() => {
    if (!sys || downloadsList.length === 0) return;
    const activeInstallRepos = new Set<string>();
    for (const j of activeInstallJobs) {
      if (j.meta?.repo_id) {
        activeInstallRepos.add(j.meta.repo_id.toLowerCase());
      }
      for (const id of j.meta?.repo_ids ?? []) {
        activeInstallRepos.add(id.toLowerCase());
      }
    }
    useDownloadStore.getState().pruneStale(activeInstallRepos, activeInstallJobs.length > 0);
  }, [activeInstallJobs, downloadsList.length, sys]);

  const ramPercent = Math.round(sys?.memory.percent ?? 0);
  const cpuPercent = Math.round(sys?.cpu?.percent ?? 0);
  const darkNow = isEffectiveDark(themeMode);
  const sidecar = sidecarQuery.data;
  const isSidecarError = !statusQuery.isSuccess && sidecar?.phase === "error";
  const statusLabel = statusQuery.isSuccess
    ? t("statusOnline")
    : sidecar?.phase === "provisioning"
      ? t("statusProvisioning")
      : t("statusOffline");

  const handleModelClick = (model: InstalledModel) => {
    if (model.loaded) {
      if (model.task_type === "tts") {
        setSelectedTtsModelId(model.id);
      }
      setModelMenuOpen(false);
      return;
    }
    switchModelMutation.mutate(model);
  };

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-separator bg-surface/90 px-4 backdrop-blur-sm">
      {/* Left Cluster: Engine Status + Active Model Switcher + Activity Pill */}
      <div className="flex min-w-0 items-center gap-2.5">
        {isSidecarError ? (
          <Popover>
            <Popover.Trigger
              aria-label={t("statusError")}
              className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-lg border border-separator bg-surface-secondary/70 px-2.5 text-xs transition-colors hover:bg-surface-secondary"
            >
              <span className="h-2 w-2 rounded-full bg-rose-500" />
              <span className="font-medium text-foreground">{t("statusError")}</span>
            </Popover.Trigger>
            <Popover.Content placement="bottom start" offset={8} className="w-[400px] max-w-[calc(100vw-2rem)]">
              <Popover.Dialog className="space-y-3 p-3.5">
                <Popover.Heading className="text-sm font-semibold text-rose-500">
                  {t("statusError")}
                </Popover.Heading>
                {sidecar?.last_error && (
                  <pre className="max-h-36 overflow-auto rounded-lg border border-separator bg-surface-secondary p-2 font-mono text-[11px] whitespace-pre-wrap break-words text-foreground">
                    {sidecar.last_error}
                  </pre>
                )}
                <Button
                  size="sm"
                  variant="secondary"
                  fullWidth
                  isPending={restartMutation.isPending}
                  onPress={() => restartMutation.mutate()}
                >
                  {t("restartEngine")}
                </Button>
              </Popover.Dialog>
            </Popover.Content>
          </Popover>
        ) : (
          <div
            className="hidden h-8 items-center gap-1.5 rounded-lg border border-separator bg-surface-secondary/70 px-2.5 text-xs md:inline-flex"
            title={statusLabel}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                statusQuery.isSuccess ? "bg-emerald-500" : "bg-amber-400 animate-pulse"
              }`}
            />
            <span className="font-medium text-foreground">{statusLabel}</span>
            {sys && (
              <>
                <span className="text-muted">·</span>
                <span className="text-muted">{accelBadgeLabel(sys.hardware.accelerators)}</span>
              </>
            )}
          </div>
        )}

        {/* Clickable Active Model Switcher */}
        <Popover isOpen={modelMenuOpen} onOpenChange={setModelMenuOpen}>
          <Popover.Trigger
            aria-label={t("navBarModelSwitcherTitle")}
            className="flex h-8 max-w-[260px] cursor-pointer items-center gap-2 rounded-lg border border-separator bg-surface-secondary/70 px-2.5 text-xs transition-colors hover:bg-surface-secondary"
          >
            {isModelLoading ? (
              <Spinner size="sm" />
            ) : (
              <Box
                className={`h-3.5 w-3.5 shrink-0 ${
                  primaryActive ? "text-emerald-500" : "text-muted"
                }`}
              />
            )}
            <span className="truncate font-medium text-foreground">
              {activeLoadItem
                ? activeLoadItem.stage === "provisioning"
                  ? t("modelsProvisioningEnv")
                  : t("modelsLoadingWeights")
                : primaryActive
                  ? shortRepoName(primaryActive.hf_repo_id)
                  : t("navBarNoActiveModel")}
            </span>
            {extraSlotCount > 0 && (
              <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold text-accent-soft-foreground">
                +{extraSlotCount}
              </span>
            )}
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-muted" />
          </Popover.Trigger>

          <Popover.Content placement="bottom start" offset={8} className="w-[400px] max-w-[calc(100vw-2rem)]">
            <Popover.Dialog className="space-y-3 p-3.5">
              <div className="flex items-center justify-between gap-2">
                <Popover.Heading className="text-sm font-semibold">
                  {t("navBarModelSwitcherTitle")}
                </Popover.Heading>
                <Chip size="sm" variant="soft" color={loadedSlots.length > 0 ? "success" : "default"}>
                  {loadedSlots.length} {t("loaded")}
                </Chip>
              </div>

              {models.length === 0 ? (
                <p className="py-2 text-xs text-muted">{t("navBarNoInstalledModels")}</p>
              ) : (
                <div className="max-h-72 space-y-3 overflow-y-auto pr-0.5">
                  {ttsModels.length > 0 && (
                    <ModelSwitcherSection
                      title={t("navBarTtsGroup")}
                      icon={<AudioLines className="h-3.5 w-3.5 text-accent" />}
                      models={ttsModels}
                      switchingId={switchingId}
                      activeLoads={activeModelLoads}
                      loadedLabel={t("loaded")}
                      switchingLabel={t("navBarSwitching")}
                      provisioningLabel={t("modelsProvisioningEnv")}
                      loadingLabel={t("modelsLoadingWeights")}
                      onSelect={handleModelClick}
                    />
                  )}

                  {sttModels.length > 0 && (
                    <ModelSwitcherSection
                      title={t("navBarSttGroup")}
                      icon={<Mic className="h-3.5 w-3.5 text-accent" />}
                      models={sttModels}
                      switchingId={switchingId}
                      activeLoads={activeModelLoads}
                      loadedLabel={t("loaded")}
                      switchingLabel={t("navBarSwitching")}
                      provisioningLabel={t("modelsProvisioningEnv")}
                      loadingLabel={t("modelsLoadingWeights")}
                      onSelect={handleModelClick}
                    />
                  )}

                  {musicModels.length > 0 && (
                    <ModelSwitcherSection
                      title={t("modelsTaskMusic")}
                      icon={<Music2 className="h-3.5 w-3.5 text-accent" />}
                      models={musicModels}
                      switchingId={switchingId}
                      activeLoads={activeModelLoads}
                      loadedLabel={t("loaded")}
                      switchingLabel={t("navBarSwitching")}
                      provisioningLabel={t("modelsProvisioningEnv")}
                      loadingLabel={t("modelsLoadingWeights")}
                      onSelect={handleModelClick}
                    />
                  )}

                  {stemModels.length > 0 && (
                    <ModelSwitcherSection
                      title={t("modelsTaskStem")}
                      icon={<Scissors className="h-3.5 w-3.5 text-accent" />}
                      models={stemModels}
                      switchingId={switchingId}
                      activeLoads={activeModelLoads}
                      loadedLabel={t("loaded")}
                      switchingLabel={t("navBarSwitching")}
                      provisioningLabel={t("modelsProvisioningEnv")}
                      loadingLabel={t("modelsLoadingWeights")}
                      onSelect={handleModelClick}
                    />
                  )}

                  {svcModels.length > 0 && (
                    <ModelSwitcherSection
                      title={t("modelsTaskSvc")}
                      icon={<Sparkles className="h-3.5 w-3.5 text-accent" />}
                      models={svcModels}
                      switchingId={switchingId}
                      activeLoads={activeModelLoads}
                      loadedLabel={t("loaded")}
                      switchingLabel={t("navBarSwitching")}
                      provisioningLabel={t("modelsProvisioningEnv")}
                      loadingLabel={t("modelsLoadingWeights")}
                      onSelect={handleModelClick}
                    />
                  )}
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-separator pt-2.5">
                {loadedSlots.length > 0 ? (
                  <Button
                    size="sm"
                    variant="danger-soft"
                    isPending={unloadAll.isPending}
                    onPress={() => unloadAll.mutate()}
                  >
                    <MemoryStick className="h-3.5 w-3.5" />
                    {t("unloadAll")}
                  </Button>
                ) : (
                  <span />
                )}
                <Button
                  size="sm"
                  variant="secondary"
                  onPress={() => {
                    setModelMenuOpen(false);
                    setActiveTab("models");
                  }}
                >
                  <Plus className="h-3.5 w-3.5" />
                  {t("navBarBrowseModels")}
                </Button>
              </div>
            </Popover.Dialog>
          </Popover.Content>
        </Popover>

        {/* Active Downloads Popover & Background Tasks Chip */}
        {downloadsList.length > 0 && (() => {
          const primary = downloadsList[0];
          const hasRunning = downloadsList.some((d) => d.status !== "paused");
          const allPaused = !hasRunning;
          return (
            <Popover isOpen={downloadsOpen} onOpenChange={setDownloadsOpen}>
              <Popover.Trigger
                aria-label={t("navBarDownloadsTitle")}
                className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-lg bg-surface-secondary px-2.5 text-xs font-medium transition-colors hover:bg-surface-secondary/80 ${allPaused ? "text-amber-500" : "text-accent"}`}
              >
                {primary.status === "paused" ? (
                  <Pause className="h-3.5 w-3.5" />
                ) : (
                  <Download className={`h-3.5 w-3.5 ${hasRunning ? "animate-pulse" : ""}`} />
                )}
                <span className="max-w-28 truncate">
                  {primary.bundle_total && primary.bundle_total > 1
                    ? `(${primary.bundle_step ?? 1}/${primary.bundle_total}) ${shortRepoName(primary.repo_id)}`
                    : shortRepoName(primary.repo_id)}
                </span>
                <span className="tabular-nums font-semibold">
                  {primary.status === "provisioning"
                    ? t("modelsProvisioningEnv")
                    : primary.status === "finalizing"
                      ? t("modelsFinalizing")
                      : primary.status === "paused"
                        ? t("modelsPaused")
                        : `${Math.round(primary.progress * 100)}%`}
                </span>
                {downloadsList.length > 1 && (
                  <span className="rounded bg-background/60 px-1 font-mono text-[10px] text-foreground">
                    +{downloadsList.length - 1}
                  </span>
                )}
              </Popover.Trigger>
              <Popover.Content placement="bottom start" offset={8} className="w-[380px] max-w-[calc(100vw-2rem)]">
                <Popover.Dialog className="space-y-3 p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <Popover.Heading className="text-sm font-semibold">
                      {t("navBarDownloadsTitle")}
                    </Popover.Heading>
                    <Chip size="sm" variant="soft" color={allPaused ? "warning" : "accent"}>
                      {downloadsList.length}
                    </Chip>
                  </div>

                  <div className="max-h-72 space-y-2.5 overflow-y-auto pr-0.5">
                    {downloadsList.map((dl) => {
                      const pct = Math.round(dl.progress * 100);
                      const isPaused = dl.status === "paused";
                      const canControl = dl.status === "downloading" || isPaused;
                      const busy = downloadBusyRepo === dl.repo_id;
                      const dlLabel =
                        dl.bundle_total && dl.bundle_total > 1
                          ? `(${dl.bundle_step ?? 1}/${dl.bundle_total}) ${shortRepoName(dl.repo_id)}`
                          : shortRepoName(dl.repo_id);
                      const sizeLine =
                        dl.total_bytes && dl.total_bytes > 0
                          ? `${formatBytes(dl.downloaded_bytes ?? 0)} / ${formatBytes(dl.total_bytes)}${
                              dl.speed_bytes_per_sec && dl.speed_bytes_per_sec > 0 && !isPaused
                                ? ` · ${formatBytes(dl.speed_bytes_per_sec)}/s`
                                : ""
                            }`
                          : "";
                      return (
                        <div
                          key={dl.repo_id}
                          className="space-y-1.5 rounded-xl border border-separator/70 bg-surface-secondary/40 p-2.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="min-w-0">
                              <p className="truncate text-xs font-semibold text-foreground">
                                {dlLabel}
                              </p>
                              <p className="font-mono text-[11px] tabular-nums text-muted">
                                {isPaused
                                  ? `${t("modelsPaused")} · ${pct}%`
                                  : dl.status === "provisioning"
                                    ? t("modelsProvisioningEnv")
                                    : dl.status === "finalizing"
                                      ? t("modelsFinalizing")
                                      : `${pct}%`}
                                {sizeLine ? ` · ${sizeLine}` : ""}
                              </p>
                            </div>
                            {canControl && (
                              <div className="flex shrink-0 items-center gap-1">
                                <Tooltip delay={300}>
                                  <Button
                                    isIconOnly
                                    size="sm"
                                    variant="secondary"
                                    isDisabled={busy}
                                    aria-label={isPaused ? t("modelsResumeBtn") : t("modelsPauseBtn")}
                                    onPress={async () => {
                                      setDownloadBusyRepo(dl.repo_id);
                                      try {
                                        if (isPaused) {
                                          await resumeHfDownload(dl.repo_id);
                                        } else {
                                          await pauseHfDownload(dl.repo_id);
                                        }
                                      } catch (err) {
                                        toast.danger(t("toastErrorTitle"), {
                                          description: (err as Error)?.message || "Download action failed",
                                        });
                                      } finally {
                                        setDownloadBusyRepo(null);
                                      }
                                    }}
                                    className="h-7 w-7 min-w-7"
                                  >
                                    {isPaused ? (
                                      <Play className="h-3.5 w-3.5" />
                                    ) : (
                                      <Pause className="h-3.5 w-3.5" />
                                    )}
                                  </Button>
                                  <Tooltip.Content>
                                    {isPaused ? t("modelsResumeBtn") : t("modelsPauseBtn")}
                                  </Tooltip.Content>
                                </Tooltip>
                                <Tooltip delay={300}>
                                  <Button
                                    isIconOnly
                                    size="sm"
                                    variant="danger-soft"
                                    isDisabled={busy}
                                    aria-label={t("modelsCancelDownloadBtn")}
                                    onPress={async () => {
                                      setDownloadBusyRepo(dl.repo_id);
                                      try {
                                        await cancelHfDownload(dl.repo_id);
                                      } catch (err) {
                                        toast.danger(t("toastErrorTitle"), {
                                          description: (err as Error)?.message || "Cancel failed",
                                        });
                                      } finally {
                                        setDownloadBusyRepo(null);
                                      }
                                    }}
                                    className="h-7 w-7 min-w-7"
                                  >
                                    <X className="h-3.5 w-3.5" />
                                  </Button>
                                  <Tooltip.Content>{t("modelsCancelDownloadBtn")}</Tooltip.Content>
                                </Tooltip>
                              </div>
                            )}
                          </div>
                          <ProgressBar
                            aria-label={dl.repo_id}
                            value={pct}
                            color={isPaused ? "warning" : "accent"}
                            size="sm"
                          >
                            <ProgressBar.Track>
                              <ProgressBar.Fill />
                            </ProgressBar.Track>
                          </ProgressBar>
                        </div>
                      );
                    })}
                  </div>

                  <Button
                    size="sm"
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      setDownloadsOpen(false);
                      setActiveTab("models");
                    }}
                  >
                    {t("navBarOpenModelsBtn")}
                  </Button>
                </Popover.Dialog>
              </Popover.Content>
            </Popover>
          );
        })()}
        {nonDownloadJobsCount > 0 && (
          <Chip size="sm" variant="soft" color="accent" className="h-7 gap-1.5">
            <Activity className="h-3.5 w-3.5 animate-pulse" />
            <span>
              {totalActiveWorkers > nonDownloadJobsCount
                ? t("navBarTasksRunningWorkers")
                    .replace("{count}", String(nonDownloadJobsCount))
                    .replace("{workers}", String(totalActiveWorkers))
                : t("navBarTasksRunning").replace("{count}", String(nonDownloadJobsCount))}
            </span>
          </Chip>
        )}
      </div>

      {/* Right Cluster: RAM & CPU Telemetry Popover + Language & Theme Toggles */}
      <div className="flex shrink-0 items-center gap-2">
        <Popover isOpen={metricsOpen} onOpenChange={setMetricsOpen}>
          <Popover.Trigger
            aria-label={t("navBarRamCpuTitle")}
            className="flex h-8 cursor-pointer items-center gap-2 rounded-lg border border-separator bg-surface-secondary/70 px-2.5 text-xs transition-colors hover:bg-surface-secondary"
          >
            <span className="font-medium text-foreground tabular-nums">
              RAM {sys ? `${ramPercent}%` : "—"}
            </span>
            {sys && (
              <span className="hidden h-1.5 w-7 overflow-hidden rounded-full bg-separator sm:inline-block">
                <span
                  className={`block h-full rounded-full transition-all ${ramBarColor(ramPercent)}`}
                  style={{ width: `${Math.min(100, Math.max(4, ramPercent))}%` }}
                />
              </span>
            )}
            <span className="hidden text-muted sm:inline">·</span>
            <span className="hidden items-center gap-1 text-muted tabular-nums sm:inline-flex">
              <Cpu className="h-3 w-3" />
              {sys ? `${cpuPercent}%` : "—"}
            </span>
          </Popover.Trigger>

          <Popover.Content placement="bottom end" offset={8} className="w-72">
            <Popover.Dialog className="space-y-3 p-3.5">
              <Popover.Heading className="text-sm font-semibold">
                {t("navBarRamCpuTitle")}
              </Popover.Heading>

              {sys && (
                <div className="space-y-2.5 rounded-xl bg-surface-secondary p-3 text-xs">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-muted">{t("navBarSystemRam")}</span>
                      <span className="font-medium tabular-nums">
                        {formatBytes(sys.memory.used_bytes)} / {formatBytes(sys.memory.total_bytes)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-separator">
                      <div
                        className={`h-full rounded-full transition-all ${ramBarColor(ramPercent)}`}
                        style={{ width: `${Math.min(100, Math.max(4, ramPercent))}%` }}
                      />
                    </div>
                  </div>

                  {typeof sys.memory.app_rss_bytes === "number" && (
                    <div className="flex items-center justify-between">
                      <span className="text-muted">{t("navBarAppRam")}</span>
                      <span className="font-medium tabular-nums">
                        {formatBytes(sys.memory.app_rss_bytes)}
                      </span>
                    </div>
                  )}

                  {sys.hardware.vram_bytes ? (
                    <div className="flex items-center justify-between">
                      <span className="text-muted">{t("navBarGpuVram")}</span>
                      <span className="font-medium tabular-nums">
                        {formatBytes(sys.hardware.vram_bytes)}
                      </span>
                    </div>
                  ) : null}

                  <div className="flex items-center justify-between">
                    <span className="text-muted">{t("navBarCpuUsage")}</span>
                    <span className="font-medium tabular-nums">{cpuPercent}%</span>
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-muted">{t("navBarSlotMode")}</span>
                    <span className="font-medium uppercase">{sys.pool.slot_mode}</span>
                  </div>
                </div>
              )}

              {loadedSlots.length > 0 ? (
                <Button
                  size="sm"
                  variant="danger-soft"
                  fullWidth
                  isPending={unloadAll.isPending}
                  onPress={() => unloadAll.mutate()}
                >
                  <MemoryStick className="h-3.5 w-3.5" />
                  {t("unloadAll")} ({loadedSlots.length})
                </Button>
              ) : (
                <p className="text-center text-[11px] text-muted">{t("navBarNoLoadedMemory")}</p>
              )}
            </Popover.Dialog>
          </Popover.Content>
        </Popover>

        {/* Quick Language Switcher (Flag Icon + 7-Language Dropdown Menu) */}
        <Dropdown>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={t("navBarToggleLang")}
            className="h-8 w-8 rounded-lg border border-separator bg-surface-secondary/70 transition-colors hover:bg-surface-secondary"
          >
            <LocaleFlag locale={locale} />
          </Button>
          <Dropdown.Popover placement="bottom end" className="min-w-[196px]">
            <Dropdown.Menu
              aria-label={t("navBarToggleLang")}
              disallowEmptySelection
              selectionMode="single"
              selectedKeys={new Set([locale])}
              onSelectionChange={(keys) => {
                if (keys !== "all") {
                  const picked = Array.from(keys)[0];
                  if (picked) setLocale(String(picked) as Locale);
                }
              }}
            >
              {SUPPORTED_LOCALES.map((item) => (
                <Dropdown.Item key={item.id} id={item.id} textValue={item.label}>
                  <LocaleFlag locale={item.id} />
                  <Label>{item.label}</Label>
                  <Dropdown.ItemIndicator />
                </Dropdown.Item>
              ))}
            </Dropdown.Menu>
          </Dropdown.Popover>
        </Dropdown>

        {/* Quick Light / Dark Theme Toggle */}
        <Tooltip delay={150}>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={t("navBarToggleTheme")}
            onPress={() => setThemeMode(darkNow ? "light" : "dark")}
            className="h-8 w-8 rounded-lg border border-separator bg-surface-secondary/70 text-foreground transition-colors hover:bg-surface-secondary"
          >
            {darkNow ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Tooltip.Content>{t("navBarToggleTheme")}</Tooltip.Content>
        </Tooltip>

        {/* Conditional Report Bug to GitHub (shown only when an unreported error occurs) */}
        {hasUnreportedError && (
          <Tooltip delay={150}>
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              aria-label={t("navBarReportBug")}
              onPress={() => {
                void reportIssueToGitHub();
              }}
              className="relative h-8 w-8 rounded-lg border border-danger/45 bg-danger/10 text-danger transition-colors hover:bg-danger/15"
            >
              <Bug className="h-4 w-4" />
              <span aria-hidden="true" className="absolute right-1.5 top-1.5 flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-danger opacity-75" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-danger ring-2 ring-surface" />
              </span>
            </Button>
            <Tooltip.Content>{t("navBarReportBug")}</Tooltip.Content>
          </Tooltip>
        )}

        {/* Telegram Support Group Link */}
        <Tooltip delay={150}>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={t("navBarTelegram")}
            onPress={() => {
              openExternalUrl(TELEGRAM_SUPPORT_URL).catch((err) => {
                toast.danger(t("toastErrorTitle"), {
                  description: err instanceof Error ? err.message : String(err),
                  timeout: 6000,
                });
              });
            }}
            className="h-8 w-8 rounded-lg border border-separator bg-surface-secondary/70 text-foreground transition-colors hover:bg-surface-secondary"
          >
            <TelegramIcon className="h-4 w-4" />
          </Button>
          <Tooltip.Content>{t("navBarTelegram")}</Tooltip.Content>
        </Tooltip>

        {/* About Modal Trigger */}
        <Tooltip delay={150}>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={t("navBarAbout")}
            onPress={() => setAboutOpen(true)}
            className={`relative h-8 w-8 rounded-lg border transition-colors ${
              updateQuery.data
                ? "navbar-update-btn border-accent/50 bg-accent/10 text-accent hover:bg-accent/15"
                : "border-separator bg-surface-secondary/70 text-foreground hover:bg-surface-secondary"
            }`}
          >
            <Info className="h-4 w-4" />
            {updateQuery.data && (
              <span aria-hidden="true" className="absolute right-1.5 top-1.5 flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent opacity-75" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-accent ring-2 ring-surface" />
              </span>
            )}
          </Button>
          <Tooltip.Content>
            {updateQuery.data
              ? t("aboutUpdateAvailable").replace("{version}", updateQuery.data.version)
              : t("navBarAbout")}
          </Tooltip.Content>
        </Tooltip>
      </div>

      <AboutModal
        isOpen={aboutOpen}
        onOpenChange={setAboutOpen}
        initialUpdate={updateQuery.data ?? null}
      />
    </header>
  );
}

function ModelSwitcherSection({
  title,
  icon,
  models,
  switchingId,
  activeLoads,
  loadedLabel,
  switchingLabel,
  provisioningLabel,
  loadingLabel,
  onSelect,
}: {
  title: string;
  icon: React.ReactNode;
  models: InstalledModel[];
  switchingId: string | null;
  activeLoads: Record<string, { stage: "provisioning" | "loading" }>;
  loadedLabel: string;
  switchingLabel: string;
  provisioningLabel: string;
  loadingLabel: string;
  onSelect: (model: InstalledModel) => void;
}) {
  const anyLoading = switchingId !== null || Object.keys(activeLoads).length > 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-muted">
        {icon}
        <span>{title}</span>
      </div>
      <div className="space-y-1">
        {models.map((m) => {
          const activeLoad = activeLoads[m.id];
          const isSwitching = switchingId === m.id || Boolean(activeLoad);
          const stageLabel = activeLoad
            ? activeLoad.stage === "provisioning"
              ? provisioningLabel
              : loadingLabel
            : switchingLabel;
          return (
            <button
              key={m.id}
              type="button"
              disabled={anyLoading}
              onClick={() => onSelect(m)}
              className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left text-xs transition-colors ${
                m.loaded
                  ? "bg-emerald-500/10 text-foreground"
                  : "hover:bg-surface-secondary text-foreground"
              }`}
            >
              <div className="min-w-0">
                <div className="truncate font-medium">{shortRepoName(m.hf_repo_id)}</div>
                <div className="truncate text-[11px] text-muted">
                  {m.driver_id} · {formatBytes(m.size_bytes)}
                </div>
              </div>
              <div className="shrink-0">
                {isSwitching ? (
                  <span className="inline-flex items-center gap-1 text-[11px] text-accent">
                    <Spinner size="sm" />
                    {stageLabel}
                  </span>
                ) : m.loaded ? (
                  <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                    <Check className="h-3.5 w-3.5" />
                    {loadedLabel}
                  </span>
                ) : null}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
