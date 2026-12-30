// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { type ReactNode, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button, Chip, Popover, toast, Tooltip } from "@heroui/react";
import {
  AudioWaveform,
  BookOpen,
  Box,
  Captions,
  Film,
  Gauge,
  Leaf,
  LogOut,
  MemoryStick,
  MessageSquare,
  Mic,
  Music2,
  PanelLeftClose,
  PanelLeftOpen,
  Plug,
  RotateCw,
  Settings as SettingsIcon,
  Sliders,
  Zap,
} from "lucide-react";

import {
  apiFetch,
  formatBytes,
  isTauriRuntime,
  type PerformanceMode,
  restartDesktopEngine,
  type SystemStatus,
  useDownloadStore,
  useEngineEvents,
  useProductionProgressStore,
  useSttProgressStore,
  useTtsProgressStore,
} from "../lib/api";
import { signOut, useSessionStore } from "../lib/session";
import { useDubbingStore } from "../features/dubbing/dubbingStore";
import { useT } from "./i18n";
import { TopNavBar } from "../components/TopNavBar";
import { type NavTab, useNavStore } from "./nav";

const SIDEBAR_STORAGE_KEY = "voice-studio-sidebar-collapsed";

/** Below Tailwind's `md` the expanded sidebar floats over the page (browser only). */
function isNarrowScreen(): boolean {
  return window.innerWidth < 768;
}

function readInitialCollapsed(): boolean {
  if (typeof window === "undefined") return false;
  if (isNarrowScreen()) return true;
  return localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
}

interface AppShellProps {
  children: ReactNode;
}

export function AppShell({ children }: AppShellProps) {
  useEngineEvents();
  const { t } = useT();
  const { activeTab, setActiveTab } = useNavStore();
  const activeDownloads = useDownloadStore((s) => s.active);
  const ttsActive = useTtsProgressStore((s) => Boolean(s.active));
  const sttActive = useSttProgressStore((s) => Boolean(s.active));
  const prodActiveMap = useProductionProgressStore((s) => s.active);
  const prodActive = Object.keys(prodActiveMap).length > 0;
  const dubQueueRunning = useDubbingStore((s) => s.isQueueRunning);
  const queryClient = useQueryClient();

  const signedIn = useSessionStore((s) => s.status === "signedIn");
  const signOutMutation = useMutation({
    mutationFn: signOut,
    onError: () => toast.danger(t("signOutFailed")),
  });

  const [collapsed, setCollapsed] = useState(readInitialCollapsed);
  const [systemOpen, setSystemOpen] = useState(false);
  const [optimisticPerfMode, setOptimisticPerfMode] = useState<PerformanceMode | null>(null);
  const perfReqSeqRef = useRef(0);

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? "1" : "0");
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const openTab = (tab: NavTab) => {
    setActiveTab(tab);
    if (isNarrowScreen()) setCollapsed(true);
  };

  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 5000,
    retry: 2,
  });

  const unloadAll = useMutation({
    mutationFn: () => apiFetch("/api/v1/models/unload-all", { method: "POST" }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
    },
  });

  const restartBackend = useMutation({
    mutationFn: () => restartDesktopEngine(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["settings"] });
    },
  });

  const setPerfModeMut = useMutation({
    mutationFn: ({ mode }: { mode: PerformanceMode; seq: number }) =>
      apiFetch("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({ performance_mode: mode }),
      }),
    onSuccess: (_data, { mode, seq }) => {
      const prevStatus = queryClient.getQueryData<SystemStatus>(["system-status"]);
      if (prevStatus?.config) {
        queryClient.setQueryData<SystemStatus>(["system-status"], {
          ...prevStatus,
          config: { ...prevStatus.config, performance_mode: mode },
        });
      }
      queryClient.setQueryData<Record<string, unknown>>(["settings"], (prev) =>
        prev ? { ...prev, performance_mode: mode } : prev,
      );
      if (perfReqSeqRef.current === seq) {
        setOptimisticPerfMode(null);
        queryClient.invalidateQueries({ queryKey: ["settings"] });
        queryClient.invalidateQueries({ queryKey: ["system-status"] });
      }
    },
    onError: (err: Error, { seq }) => {
      if (perfReqSeqRef.current === seq) {
        setOptimisticPerfMode(null);
      }
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleSelectPerfMode = (mode: PerformanceMode) => {
    if (mode === perfMode) return;
    const seq = perfReqSeqRef.current + 1;
    perfReqSeqRef.current = seq;
    setOptimisticPerfMode(mode);
    const prev = queryClient.getQueryData<SystemStatus>(["system-status"]);
    if (prev?.config) {
      queryClient.setQueryData<SystemStatus>(["system-status"], {
        ...prev,
        config: { ...prev.config, performance_mode: mode },
      });
    }
    setPerfModeMut.mutate({ mode, seq });
  };

  const sys = statusQuery.data;
  const slots = sys ? Object.values(sys.pool.slots) : [];
  const activeJobsCount =
    sys?.jobs.filter((j) => j.status === "running" || j.status === "queued").length ?? 0;
  const activeInstallJobsCount =
    sys?.jobs.filter(
      (j) => j.job_type === "hf_install" && (j.status === "running" || j.status === "queued"),
    ).length ?? 0;
  const hasModelActivity = Object.keys(activeDownloads).length > 0 || activeInstallJobsCount > 0;
  const isBrandActive =
    hasModelActivity || activeJobsCount > 0 || ttsActive || sttActive || prodActive;

  const primaryGroup: Array<{ id: NavTab; label: string; icon: typeof AudioWaveform; badge?: boolean }> = [
    { id: "studio", label: t("navStudio"), icon: AudioWaveform, badge: ttsActive },
    { id: "stt", label: t("navStt"), icon: Captions, badge: sttActive },
    {
      id: "dubbing",
      label: t("navDubbing"),
      icon: Film,
      badge: Boolean(prodActiveMap.srt_dubbing) || dubQueueRunning,
    },
    {
      id: "dialogue",
      label: t("navDialogue"),
      icon: MessageSquare,
      badge: Boolean(prodActiveMap.dialogue_render),
    },
    {
      id: "audiobook",
      label: t("navAudiobook"),
      icon: BookOpen,
      badge: Boolean(prodActiveMap.audiobook_m4b),
    },
    {
      id: "music",
      label: t("navMusic"),
      icon: Music2,
      badge: Object.keys(prodActiveMap).some((k) => k.startsWith("music_")),
    },
    { id: "voices", label: t("navVoices"), icon: Mic },
    { id: "timeline", label: t("navTimeline"), icon: Sliders },
  ];

  const manageGroup: Array<{ id: NavTab; label: string; icon: typeof Box; badge?: boolean }> = [
    { id: "models", label: t("navModels"), icon: Box, badge: hasModelActivity },
    { id: "integrations", label: t("navIntegrations"), icon: Plug },
  ];

  const renderNavItem = (item: { id: NavTab; label: string; icon: typeof AudioWaveform; badge?: boolean }) => {
    const Icon = item.icon;
    const active = activeTab === item.id;

    const iconNode = (
      <span className="relative flex h-5 w-5 shrink-0 items-center justify-center">
        <Icon className="h-[18px] w-[18px]" strokeWidth={1.85} />
        {item.badge && (
          <span
            className="absolute -top-0.5 -left-0.5 h-2 w-2 rounded-full bg-[var(--sidebar-dot)] ring-2 ring-[var(--sidebar-bg)]"
            aria-hidden="true"
          />
        )}
      </span>
    );

    const itemClasses = `group relative flex h-10 w-full items-center rounded-lg transition-colors duration-150 ${
      collapsed ? "justify-center px-0" : "gap-3 px-3"
    } ${
      active
        ? "bg-[var(--sidebar-active-bg)] text-[var(--sidebar-active-fg)] font-medium"
        : "text-[var(--sidebar-fg)] hover:bg-[var(--sidebar-hover-bg)]"
    }`;

    if (!collapsed) {
      return (
        <button
          key={item.id}
          type="button"
          onClick={() => openTab(item.id)}
          aria-current={active ? "page" : undefined}
          aria-label={item.label}
          className={itemClasses}
        >
          {iconNode}
          <span className="truncate text-[13.5px]">{item.label}</span>
        </button>
      );
    }

    return (
      <Tooltip key={item.id} delay={120}>
        <Button
          variant="ghost"
          onPress={() => openTab(item.id)}
          aria-current={active ? "page" : undefined}
          aria-label={item.label}
          className={itemClasses}
        >
          {iconNode}
        </Button>
        <Tooltip.Content placement="right">{item.label}</Tooltip.Content>
      </Tooltip>
    );
  };

  const perfMode: PerformanceMode =
    optimisticPerfMode ?? sys?.config?.performance_mode ?? "balanced";
  const perfOptions: Array<{
    mode: PerformanceMode;
    label: string;
    hint: string;
    icon: typeof Gauge;
  }> = [
    { mode: "eco", label: t("perfModeEco"), hint: t("perfModeEcoHint"), icon: Leaf },
    { mode: "balanced", label: t("perfModeBalanced"), hint: t("perfModeBalancedHint"), icon: Gauge },
    { mode: "max", label: t("perfModeMax"), hint: t("perfModeMaxHint"), icon: Zap },
  ];
  const activePerfOption = perfOptions.find((o) => o.mode === perfMode) ?? perfOptions[1];

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-background text-foreground">
      {/* Reference-inspired Collapsible Sidebar */}
      <aside
        className={`flex shrink-0 flex-col border-r border-[var(--sidebar-border)] bg-[var(--sidebar-bg)] text-[var(--sidebar-fg)] transition-[width] duration-200 ease-out ${
          collapsed
            ? "w-[68px]"
            : "w-[236px] max-md:absolute max-md:inset-y-0 max-md:left-0 max-md:z-40 max-md:shadow-lg"
        }`}
      >
        {/* Top Brand Row + Divider */}
        <div
          className={`flex h-14 shrink-0 items-center border-b border-[var(--sidebar-border)] ${
            collapsed ? "justify-center px-2" : "justify-between px-3.5"
          }`}
        >
          <button
            type="button"
            onClick={collapsed ? toggleCollapsed : undefined}
            data-active={isBrandActive ? "true" : undefined}
            className="brand-prism-lockup flex min-w-0 items-center gap-2.5 text-left"
            aria-label={t("appTitle")}
          >
            <svg
              viewBox="0 0 1024 1024"
              fill="none"
              aria-hidden="true"
              className="brand-prism-icon h-[38px] w-[38px] shrink-0 drop-shadow-xs"
            >
              <path
                d="M444.5,92.9 Q512,54 579.5,92.9 L838.5,242.1 Q906,281 906,359 L906,665 Q906,743 838.5,781.9 L579.5,931.1 Q512,970 444.5,931.1 L185.5,781.9 Q118,743 118,665 L118,359 Q118,281 185.5,242.1 Z"
                fill="var(--accent)"
              />
              <g fill="var(--accent-foreground)">
                <rect x="200" y="399" width="67" height="196" rx="33.5" />
                <rect x="339" y="297" width="67" height="402" rx="33.5" />
                <rect x="478" y="218" width="68" height="584" rx="34" />
                <rect x="617" y="294" width="67" height="436" rx="33.5" />
                <rect x="756" y="399" width="67" height="196" rx="33.5" />
                <path d="M402,400 L406,400 A36,26 0 0 0 478,400 L482,400 L482,500 L478,500 A36,26 0 0 0 406,500 L402,500 Z" />
                <path d="M542,514 L546,514 A35.5,26 0 0 0 617,514 L621,514 L621,614 L617,614 A35.5,26 0 0 0 546,614 L542,614 Z" />
                <path d="M680,447 L684,447 A36,26 0 0 0 756,447 L760,447 L760,547 L756,547 A36,26 0 0 0 684,547 L680,547 Z" />
              </g>
            </svg>
            {!collapsed && (
              <span
                title={t("appTitle")}
                className="flex min-w-0 flex-col items-start gap-0.5 leading-none"
              >
                <span className="brand-prism-text truncate text-[14px] font-bold tracking-tight">
                  Voice Studio
                </span>
                <span className="brand-prism-badge inline-flex items-center rounded px-1.5 py-[2px] text-[9px] font-bold uppercase tracking-[0.13em]">
                  Pro Max
                </span>
              </span>
            )}
          </button>

          {!collapsed && (
            <Tooltip delay={150}>
              <Button
                isIconOnly
                size="sm"
                variant="ghost"
                onPress={toggleCollapsed}
                aria-label={t("collapseSidebar")}
                className="h-7 w-7 shrink-0 rounded-md text-[var(--sidebar-muted)] hover:bg-[var(--sidebar-hover-bg)] hover:text-[var(--sidebar-active-fg)]"
              >
                <PanelLeftClose className="h-4 w-4" />
              </Button>
              <Tooltip.Content placement="right">{t("collapseSidebar")}</Tooltip.Content>
            </Tooltip>
          )}
        </div>

        {/* Navigation Groups */}
        <nav className="flex flex-1 flex-col overflow-y-auto px-2.5 py-3" aria-label="Primary navigation">
          <div className="space-y-1">{primaryGroup.map(renderNavItem)}</div>

          <div className="my-3 border-t border-[var(--sidebar-border)]" />

          <div className="space-y-1">{manageGroup.map(renderNavItem)}</div>

          {collapsed && (
            <div className="mt-auto pt-3 flex justify-center">
              <Tooltip delay={150}>
                <Button
                  isIconOnly
                  size="sm"
                  variant="ghost"
                  onPress={toggleCollapsed}
                  aria-label={t("expandSidebar")}
                  className="h-9 w-9 rounded-lg text-[var(--sidebar-muted)] hover:bg-[var(--sidebar-hover-bg)] hover:text-[var(--sidebar-active-fg)]"
                >
                  <PanelLeftOpen className="h-4 w-4" />
                </Button>
                <Tooltip.Content placement="right">{t("expandSidebar")}</Tooltip.Content>
              </Tooltip>
            </div>
          )}
        </nav>

        {/* Bottom Shaded Settings Strip (mirrors reference footer bar) */}
        <div className="shrink-0 border-t border-[var(--sidebar-border)] bg-[var(--sidebar-footer-bg)] p-2">
          <Popover isOpen={systemOpen} onOpenChange={setSystemOpen}>
            <Popover.Trigger
              aria-label={t("navSettings")}
              className={`flex h-10 w-full cursor-pointer items-center rounded-lg text-[13.5px] font-medium transition-colors ${
                collapsed ? "justify-center px-0" : "gap-3 px-2.5"
              } ${
                activeTab === "settings"
                  ? "bg-[var(--sidebar-active-bg)] text-[var(--sidebar-active-fg)]"
                  : "text-[var(--sidebar-fg)] hover:bg-[var(--sidebar-hover-bg)]"
              }`}
            >
              <span className="flex h-5 w-5 shrink-0 items-center justify-center">
                <SettingsIcon className="h-[18px] w-[18px]" strokeWidth={1.8} />
              </span>
              {!collapsed && <span className="truncate">{t("navSettings")}</span>}
            </Popover.Trigger>

            <Popover.Content placement="top start" offset={10} className="w-72">
              <Popover.Dialog className="space-y-4 p-4">
                <div className="flex items-center justify-between gap-2">
                  <Popover.Heading className="text-sm font-semibold">{t("navSettings")}</Popover.Heading>
                  <Chip
                    size="sm"
                    variant="soft"
                    color={statusQuery.isSuccess ? "success" : "warning"}
                  >
                    {statusQuery.isSuccess ? t("statusOnline") : t("statusOffline")}
                  </Chip>
                </div>

                {sys && (
                  <div className="space-y-2 rounded-xl bg-surface-secondary p-3 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-muted">{t("memoryLabel")}</span>
                      <span className="font-medium tabular-nums">
                        {formatBytes(sys.memory.used_bytes)} / {formatBytes(sys.memory.total_bytes)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-muted">{t("activeTasksLabel")}</span>
                      <span className="font-medium tabular-nums">{activeJobsCount}</span>
                    </div>
                    {slots.length > 0 && (
                      <Button
                        size="sm"
                        variant="danger-soft"
                        fullWidth
                        isPending={unloadAll.isPending}
                        onPress={() => unloadAll.mutate()}
                        className="mt-1"
                      >
                        <MemoryStick className="h-3.5 w-3.5" />
                        {t("unloadAll")} ({slots.length})
                      </Button>
                    )}
                  </div>
                )}

                {isTauriRuntime() && (
                  <Button
                    size="sm"
                    variant="secondary"
                    fullWidth
                    isPending={restartBackend.isPending}
                    onPress={() => restartBackend.mutate()}
                  >
                    <RotateCw className="h-3.5 w-3.5" />
                    {restartBackend.isPending ? t("restartingEngine") : t("restartEngine")}
                  </Button>
                )}

                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-muted">{t("perfModeLabel")}</div>
                  <div className="grid grid-cols-3 gap-1 rounded-xl bg-surface-secondary p-1">
                    {perfOptions.map((opt) => {
                      const PerfIcon = opt.icon;
                      const selected = perfMode === opt.mode;
                      return (
                        <button
                          key={opt.mode}
                          type="button"
                          aria-pressed={selected}
                          onClick={() => handleSelectPerfMode(opt.mode)}
                          className={`flex items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-xs font-medium transition-colors ${
                            selected
                              ? "bg-surface text-foreground shadow-xs"
                              : "text-muted hover:text-foreground"
                          }`}
                        >
                          <PerfIcon className="h-3.5 w-3.5 shrink-0" />
                          <span className="truncate">{opt.label}</span>
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[11px] leading-relaxed text-muted">{activePerfOption.hint}</p>
                </div>

                <Button
                  size="sm"
                  variant="secondary"
                  fullWidth
                  onPress={() => {
                    setSystemOpen(false);
                    openTab("settings");
                  }}
                >
                  {t("openSystemSettings")}
                </Button>

                {signedIn && (
                  <Button
                    size="sm"
                    variant="danger-soft"
                    fullWidth
                    isPending={signOutMutation.isPending}
                    onPress={() => signOutMutation.mutate()}
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    {t("signOut")}
                  </Button>
                )}
              </Popover.Dialog>
            </Popover.Content>
          </Popover>
        </div>
      </aside>

      {/* Main Content Workspace */}
      <main className="flex min-w-0 flex-1 flex-col overflow-hidden bg-background">
        <TopNavBar />
        {children}
      </main>
    </div>
  );
}
