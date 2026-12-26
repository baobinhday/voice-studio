// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Checkbox,
  Chip,
  Input,
  Label,
  ListBox,
  Select,
  Switch,
  Tabs,
  toast,
} from "@heroui/react";
import {
  AppWindow,
  Cpu,
  FolderOpen,
  FolderSearch,
  Gauge,
  HardDrive,
  Languages,
  Leaf,
  Monitor,
  Moon,
  RefreshCw,
  RotateCw,
  Save,
  ShieldCheck,
  Sliders,
  Sun,
  Trash2,
  Zap,
} from "lucide-react";

import { type Locale, SUPPORTED_LOCALES, useT } from "../../app/i18n";
import { type ThemeMode, useThemeStore } from "../../app/theme";
import { LocaleFlag } from "../../components/LocaleFlag";
import {
  apiFetch,
  type DesktopPrefs,
  formatBytes,
  getDesktopPrefs,
  isTauriRuntime,
  type PerformanceMode,
  pickFolder,
  relocateDataDir,
  restartDesktopEngine,
  type SystemStatus,
  tauriInvoke,
  updateDesktopPrefs,
  useEngineUrlStore,
} from "../../lib/api";

interface EngineSettingsSnapshot {
  hf_home: string;
  data_dir: string;
  idle_unload_sec: number;
  slot_mode: "dual" | "single";
  performance_mode?: PerformanceMode;
  hf_token_configured: boolean;
  port?: number;
  configured_port?: number;
  server_mode?: boolean;
  /** Missing on engines without speech streaming. */
  tts_streaming?: boolean;
}

interface DirStatsItem {
  path: string;
  bytes: number;
  files: number;
  exists: boolean;
}

interface StorageStatsResponse {
  hf_home: DirStatsItem;
  envs: DirStatsItem;
  uv_cache?: DirStatsItem;
  runtimes?: DirStatsItem;
  outputs: DirStatsItem;
  voices: DirStatsItem;
  data_dir: DirStatsItem;
  total_bytes: number;
  ffmpeg_available: boolean;
  disk?: { mount_point: string; available_bytes: number; total_bytes: number } | null;
  data_disk?: { mount_point: string; available_bytes: number; total_bytes: number } | null;
}

interface SettingsUpdateResponse extends EngineSettingsSnapshot {
  migration?: {
    migrated_bytes: number;
    migrated_files: number;
    freed_bytes: number;
    discovered_models: number;
  };
}

type SettingsTab = "general" | "storage" | "system";

export function SettingsPage() {
  const { locale, setLocale, t } = useT();
  const { mode: themeMode, setMode: setThemeMode } = useThemeStore();
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const queryClient = useQueryClient();

  const [tab, setTab] = useState<SettingsTab>("general");
  const [hfHome, setHfHome] = useState("");
  const [dataDir, setDataDir] = useState("");
  const [migrateHfHome, setMigrateHfHome] = useState(true);
  const [migrateDataDir, setMigrateDataDir] = useState(true);
  const [hfToken, setHfToken] = useState("");
  const [idleUnloadSec, setIdleUnloadSec] = useState(300);
  const [slotMode, setSlotMode] = useState<"dual" | "single">("dual");
  const [performanceMode, setPerformanceMode] = useState<PerformanceMode>("balanced");
  const [portInput, setPortInput] = useState("6868");
  const [confirmClearOutputs, setConfirmClearOutputs] = useState(false);

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: () => apiFetch<EngineSettingsSnapshot>("/api/v1/settings"),
  });
  const storageQuery = useQuery({
    queryKey: ["system-storage"],
    queryFn: () => apiFetch<StorageStatsResponse>("/api/v1/system/storage"),
  });
  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
  });
  const desktopPrefsQuery = useQuery({
    queryKey: ["desktop-prefs"],
    queryFn: getDesktopPrefs,
    enabled: isTauriRuntime(),
  });

  const updateDesktopPrefsMut = useMutation({
    mutationFn: (next: DesktopPrefs) => updateDesktopPrefs(next),
    onSuccess: (saved) => {
      queryClient.setQueryData(["desktop-prefs"], saved);
      toast.success(t("toastSettingsSaved"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleToggleDesktopPref = (key: keyof DesktopPrefs, value: boolean) => {
    const current: DesktopPrefs = desktopPrefsQuery.data ?? {
      close_to_tray: true,
      start_minimized: false,
      launch_at_login: false,
    };
    updateDesktopPrefsMut.mutate({ ...current, [key]: value });
  };

  const saved = settingsQuery.data;
  const savedHfHome = saved?.hf_home;
  const savedDataDir = saved?.data_dir;
  const savedIdleUnloadSec = saved?.idle_unload_sec;
  const savedSlotMode = saved?.slot_mode;
  const savedPerformanceMode = saved?.performance_mode;
  const savedPort = saved?.configured_port ?? saved?.port;

  // Depends on single fields so the streaming switch does not reset unsaved edits.
  useEffect(() => {
    if (savedHfHome !== undefined) setHfHome(savedHfHome);
    if (savedDataDir !== undefined) setDataDir(savedDataDir);
    if (savedIdleUnloadSec !== undefined) setIdleUnloadSec(savedIdleUnloadSec);
    if (savedSlotMode !== undefined) setSlotMode(savedSlotMode);
    if (savedPerformanceMode !== undefined) setPerformanceMode(savedPerformanceMode);
    if (typeof savedPort === "number" && savedPort >= 1024) setPortInput(String(savedPort));
  }, [
    savedHfHome,
    savedDataDir,
    savedIdleUnloadSec,
    savedSlotMode,
    savedPerformanceMode,
    savedPort,
  ]);

  const serverMode = settingsQuery.data?.server_mode ?? false;
  const currentConfiguredPort =
    settingsQuery.data?.configured_port ?? settingsQuery.data?.port ?? 6868;

  const saveGeneralMut = useMutation({
    mutationFn: async () => {
      const trimmedPort = portInput.trim();
      const parsedPort = Number(trimmedPort);
      // In server mode the port is not editable and the engine rejects it.
      const portChanged = !serverMode && parsedPort !== currentConfiguredPort;
      if (
        !serverMode &&
        (!trimmedPort || !Number.isInteger(parsedPort) || parsedPort < 1024 || parsedPort > 65535)
      ) {
        throw new Error(t("portInvalidToast"));
      }
      await apiFetch<EngineSettingsSnapshot>("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({
          idle_unload_sec: Number.isFinite(idleUnloadSec) ? idleUnloadSec : 300,
          slot_mode: slotMode,
          performance_mode: performanceMode,
          ...(portChanged ? { port: parsedPort } : {}),
        }),
      });
      if (portChanged && isTauriRuntime()) {
        await restartDesktopEngine();
      }
      return { portChanged };
    },
    onSuccess: ({ portChanged }) => {
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      toast.success(
        portChanged
          ? isTauriRuntime()
            ? t("portUpdatedToast")
            : t("portSavedRestartHint")
          : t("toastSettingsSaved"),
      );
    },
    onError: (err: Error) => {
      setPortInput(String(currentConfiguredPort));
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const ttsStreamingMut = useMutation({
    mutationFn: (enabled: boolean) =>
      apiFetch<EngineSettingsSnapshot>("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({ tts_streaming: enabled }),
      }),
    onSuccess: (updated) => {
      queryClient.setQueryData<EngineSettingsSnapshot>(["settings"], (old) =>
        old ? { ...old, tts_streaming: updated.tts_streaming } : updated,
      );
      toast.success(t("toastSettingsSaved"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const hfHomeChanged =
    Boolean(settingsQuery.data?.hf_home) &&
    hfHome.trim().length > 0 &&
    hfHome.trim() !== settingsQuery.data?.hf_home;
  const dataDirChanged =
    isTauriRuntime() &&
    Boolean(settingsQuery.data?.data_dir) &&
    dataDir.trim().length > 0 &&
    dataDir.trim() !== settingsQuery.data?.data_dir;

  const saveStorageMut = useMutation({
    mutationFn: async () => {
      let movedBytes = 0;
      let freedBytes = 0;
      let migrated = false;

      if (hfHomeChanged || hfToken.trim().length > 0 || !settingsQuery.data) {
        const res = await apiFetch<SettingsUpdateResponse>("/api/v1/settings", {
          method: "PATCH",
          body: JSON.stringify({
            ...(serverMode
              ? {}
              : {
                  hf_home: hfHome.trim() || null,
                  migrate_hf_home: hfHomeChanged ? migrateHfHome : false,
                }),
            hf_token: hfToken.trim() ? hfToken.trim() : null,
          }),
        });
        if (res.migration && hfHomeChanged && migrateHfHome) {
          migrated = true;
          movedBytes += res.migration.migrated_bytes;
          freedBytes += res.migration.freed_bytes;
        }
      }

      if (dataDirChanged) {
        const res = await relocateDataDir(dataDir.trim(), migrateDataDir);
        if (migrateDataDir) {
          migrated = true;
          movedBytes += res.moved_bytes;
          freedBytes += res.freed_bytes;
        }
      }

      return { migrated, movedBytes, freedBytes };
    },
    onSuccess: ({ migrated, movedBytes, freedBytes }) => {
      setHfToken("");
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      queryClient.invalidateQueries({ queryKey: ["system-storage"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
      queryClient.invalidateQueries({ queryKey: ["generations"] });
      if (migrated) {
        toast.success(t("toastStorageMigrated"), {
          description: `${formatBytes(movedBytes)} → ${formatBytes(freedBytes)}`,
        });
      } else {
        toast.success(t("toastSettingsSaved"));
      }
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleBrowseFolder = async (setter: (path: string) => void) => {
    try {
      const chosen = await pickFolder();
      if (chosen) {
        setter(chosen);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      toast.danger(t("toastErrorTitle"), { description: message, timeout: 5000 });
    }
  };

  const clearTokenMut = useMutation({
    mutationFn: () =>
      apiFetch<EngineSettingsSnapshot>("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({ clear_hf_token: true }),
      }),
    onSuccess: () => {
      setHfToken("");
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      toast.success(t("toastHfTokenCleared"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const clearOutputsMut = useMutation({
    mutationFn: () =>
      apiFetch<{ deleted_files: number; freed_bytes: number }>("/api/v1/system/clear-outputs", {
        method: "POST",
      }),
    onSuccess: (res) => {
      setConfirmClearOutputs(false);
      queryClient.invalidateQueries({ queryKey: ["system-storage"] });
      queryClient.invalidateQueries({ queryKey: ["generations"] });
      toast.success(t("toastOutputsCleared"), {
        description: `${res.deleted_files} (${formatBytes(res.freed_bytes)})`,
      });
    },
    onError: (err: Error) => {
      setConfirmClearOutputs(false);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const unloadAllMut = useMutation({
    mutationFn: () => apiFetch("/api/v1/models/unload-all", { method: "POST" }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
      toast.success(t("toastModelsCleared"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const restartEngineMut = useMutation({
    mutationFn: () => restartDesktopEngine(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      toast.success(t("portUpdatedToast"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleOpenFolder = async (folderPath?: string) => {
    if (!folderPath) return;
    try {
      await tauriInvoke("open_folder", { path: folderPath });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      toast.danger(t("toastErrorTitle"), { description: message, timeout: 5000 });
    }
  };

  const handleOpenPermission = async (kind: string) => {
    try {
      await tauriInvoke("open_permission_settings", { kind });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      toast.danger(t("toastErrorTitle"), { description: message, timeout: 5000 });
    }
  };

  const themeOptions: Array<{ mode: ThemeMode; label: string; icon: typeof Sun }> = [
    { mode: "system", label: t("themeSystem"), icon: Monitor },
    { mode: "light", label: t("themeLight"), icon: Sun },
    { mode: "dark", label: t("themeDark"), icon: Moon },
  ];

  const storage = storageQuery.data;
  const sys = statusQuery.data;
  const loadedSlotsCount = sys ? Object.keys(sys.pool.slots).length : 0;
  const isMacOs = sys?.hardware.os === "darwin" || navigator.userAgent.includes("Mac");

  const storageTiles: Array<{
    id: "hf_home" | "envs" | "uv_cache" | "runtimes" | "outputs" | "voices";
    label: string;
    item?: DirStatsItem;
  }> = [
    { id: "hf_home", label: t("storageModelsLabel"), item: storage?.hf_home },
    { id: "envs", label: t("storageEnvsLabel"), item: storage?.envs },
    { id: "uv_cache", label: t("storageUvCacheLabel"), item: storage?.uv_cache },
    { id: "runtimes", label: t("storageRuntimesLabel"), item: storage?.runtimes },
    { id: "outputs", label: t("storageOutputsLabel"), item: storage?.outputs },
    { id: "voices", label: t("storageVoicesLabel"), item: storage?.voices },
  ];

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{t("settingsPageTitle")}</h1>
        <p className="mt-1 text-sm text-muted">{t("settingsPageSubtitle")}</p>
      </div>

      <Tabs
        selectedKey={tab}
        onSelectionChange={(k) => setTab(String(k) as SettingsTab)}
      >
        <Tabs.ListContainer>
          <Tabs.List aria-label={t("settingsPageTitle")}>
            <Tabs.Tab id="general">
              <span className="flex items-center gap-1.5">
                <Sliders className="h-4 w-4" />
                {t("settingsTabGeneral")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
            <Tabs.Tab id="storage">
              <span className="flex items-center gap-1.5">
                <HardDrive className="h-4 w-4" />
                {t("settingsTabStorage")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
            <Tabs.Tab id="system">
              <span className="flex items-center gap-1.5">
                <Cpu className="h-4 w-4" />
                {t("settingsTabSystem")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
          </Tabs.List>
        </Tabs.ListContainer>

        {/* Tab 1: General (Appearance, Language, Memory & Port) */}
        <Tabs.Panel id="general" className="space-y-5 pt-5">
          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <Languages className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("appearanceCardTitle")}</Card.Title>
                <Card.Description>{t("appearanceCardSubtitle")}</Card.Description>
              </div>
            </Card.Header>

            <Card.Content className="grid items-start gap-5 sm:grid-cols-2">
              <div className="flex flex-col gap-2">
                <Label>{t("themeLabel")}</Label>
                <div className="grid grid-cols-3 gap-1 rounded-lg border border-border bg-surface-secondary p-1">
                  {themeOptions.map((opt) => {
                    const Icon = opt.icon;
                    const selected = themeMode === opt.mode;
                    return (
                      <button
                        key={opt.mode}
                        type="button"
                        onClick={() => setThemeMode(opt.mode)}
                        className={`flex items-center justify-center gap-1.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors ${
                          selected
                            ? "bg-surface text-foreground shadow-xs"
                            : "text-muted hover:text-foreground"
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        <span>{opt.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <Select
                fullWidth
                variant="secondary"
                value={locale}
                onChange={(val) => {
                  if (val) setLocale(String(val) as Locale);
                }}
              >
                <Label>{t("languageLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    {SUPPORTED_LOCALES.map((opt) => (
                      <ListBox.Item key={opt.id} id={opt.id} textValue={opt.label}>
                        <div className="flex items-center gap-2">
                          <LocaleFlag locale={opt.id} />
                          <span>{opt.label}</span>
                        </div>
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    ))}
                  </ListBox>
                </Select.Popover>
              </Select>
            </Card.Content>
          </Card>

          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <Sliders className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t(serverMode ? "slotModeLabel" : "engineMemoryCardTitle")}</Card.Title>
                {!serverMode && (
                  <Card.Description>{t("engineMemoryCardSubtitle")}</Card.Description>
                )}
              </div>
            </Card.Header>

            <Card.Content className="space-y-5">
              <div className="grid items-start gap-4 sm:grid-cols-2">
                <Select
                  fullWidth
                  variant="secondary"
                  value={slotMode}
                  onChange={(val) => setSlotMode((val as "dual" | "single") || "dual")}
                >
                  <Label>{t("slotModeLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      <ListBox.Item id="dual" textValue={t("slotModeDual")}>
                        {t("slotModeDual")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                      <ListBox.Item id="single" textValue={t("slotModeSingle")}>
                        {t("slotModeSingle")}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    </ListBox>
                  </Select.Popover>
                </Select>

                <div className="flex flex-col gap-2">
                  <Label htmlFor="settings-idle-unload">{t("idleUnloadLabel")}</Label>
                  <Input
                    id="settings-idle-unload"
                    fullWidth
                    variant="secondary"
                    type="number"
                    min={0}
                    max={86400}
                    value={String(idleUnloadSec)}
                    onChange={(e) => setIdleUnloadSec(Number(e.target.value))}
                  />
                </div>

                <div className="flex flex-col gap-2">
                  <Label>{t("perfModeLabel")}</Label>
                  <div className="grid grid-cols-3 gap-1 rounded-lg border border-border bg-surface-secondary p-1">
                    {(
                      [
                        { mode: "eco", label: t("perfModeEco"), hint: t("perfModeEcoHint"), icon: Leaf },
                        { mode: "balanced", label: t("perfModeBalanced"), hint: t("perfModeBalancedHint"), icon: Gauge },
                        { mode: "max", label: t("perfModeMax"), hint: t("perfModeMaxHint"), icon: Zap },
                      ] as const
                    ).map((opt) => {
                      const PerfIcon = opt.icon;
                      const selected = performanceMode === opt.mode;
                      return (
                        <button
                          key={opt.mode}
                          type="button"
                          onClick={() => setPerformanceMode(opt.mode)}
                          className={`flex items-center justify-center gap-1.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors ${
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
                  <p className="text-xs text-muted">
                    {performanceMode === "eco"
                      ? t("perfModeEcoHint")
                      : performanceMode === "max"
                        ? t("perfModeMaxHint")
                        : t("perfModeBalancedHint")}
                  </p>
                </div>

                {!serverMode && (
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="settings-custom-port">{t("customPortLabel")}</Label>
                    <Input
                      id="settings-custom-port"
                      fullWidth
                      variant="secondary"
                      type="number"
                      min={1024}
                      max={65535}
                      value={portInput}
                      onChange={(e) => setPortInput(e.target.value)}
                      className="font-mono tabular-nums"
                    />
                    <p className="text-xs text-muted">{t("customPortHint")}</p>
                  </div>
                )}
              </div>

              <div className="flex justify-end border-t border-separator pt-4">
                <Button
                  variant="primary"
                  isPending={saveGeneralMut.isPending}
                  onPress={() => saveGeneralMut.mutate()}
                >
                  <Save className="h-4 w-4" />
                  {t("saveSettingsBtn")}
                </Button>
              </div>
            </Card.Content>
          </Card>

          {settingsQuery.data?.tts_streaming !== undefined && (
            <Card>
              <Card.Content>
                <div className="flex items-center justify-between gap-4">
                  <div className="min-w-0 space-y-1">
                    <p id="tts-streaming-label" className="text-sm font-medium">
                      {t("ttsStreamingLabel")}
                    </p>
                    <p id="tts-streaming-desc" className="text-xs text-muted">
                      {t("ttsStreamingDesc")}
                    </p>
                  </div>
                  <Switch
                    aria-labelledby="tts-streaming-label"
                    aria-describedby="tts-streaming-desc"
                    isSelected={settingsQuery.data.tts_streaming}
                    isDisabled={ttsStreamingMut.isPending}
                    onChange={(checked) => ttsStreamingMut.mutate(checked)}
                  >
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                    </Switch.Content>
                  </Switch>
                </div>
              </Card.Content>
            </Card>
          )}

          {isTauriRuntime() && (
            <Card>
              <Card.Header className="flex-row items-start gap-2.5">
                <AppWindow className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("desktopCardTitle")}</Card.Title>
                  <Card.Description>{t("desktopCardSubtitle")}</Card.Description>
                </div>
              </Card.Header>

              <Card.Content className="space-y-4">
                <Switch
                  isSelected={desktopPrefsQuery.data?.close_to_tray ?? true}
                  isDisabled={updateDesktopPrefsMut.isPending}
                  onChange={(checked) => handleToggleDesktopPref("close_to_tray", checked)}
                  className="flex w-full items-start justify-between gap-4"
                >
                  <Switch.Content className="min-w-0">
                    <Label>{t("desktopCloseToTrayLabel")}</Label>
                    <p className="text-xs text-muted">{t("desktopCloseToTrayDesc")}</p>
                  </Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                </Switch>

                <div className="border-t border-separator pt-4">
                  <Switch
                    isSelected={desktopPrefsQuery.data?.start_minimized ?? false}
                    isDisabled={updateDesktopPrefsMut.isPending}
                    onChange={(checked) => handleToggleDesktopPref("start_minimized", checked)}
                    className="flex w-full items-start justify-between gap-4"
                  >
                    <Switch.Content className="min-w-0">
                      <Label>{t("desktopStartMinimizedLabel")}</Label>
                      <p className="text-xs text-muted">{t("desktopStartMinimizedDesc")}</p>
                    </Switch.Content>
                    <Switch.Control>
                      <Switch.Thumb />
                    </Switch.Control>
                  </Switch>
                </div>

                <div className="border-t border-separator pt-4">
                  <Switch
                    isSelected={desktopPrefsQuery.data?.launch_at_login ?? false}
                    isDisabled={updateDesktopPrefsMut.isPending}
                    onChange={(checked) => handleToggleDesktopPref("launch_at_login", checked)}
                    className="flex w-full items-start justify-between gap-4"
                  >
                    <Switch.Content className="min-w-0">
                      <Label>{t("desktopLaunchAtLoginLabel")}</Label>
                      <p className="text-xs text-muted">{t("desktopLaunchAtLoginDesc")}</p>
                    </Switch.Content>
                    <Switch.Control>
                      <Switch.Thumb />
                    </Switch.Control>
                  </Switch>
                </div>
              </Card.Content>
            </Card>
          )}
        </Tabs.Panel>

        {/* Tab 2: Storage (Disk Usage, Cleanup, HF_HOME & Token) */}
        <Tabs.Panel id="storage" className="space-y-5 pt-5">
          <Card>
            <Card.Header className="flex-row flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <HardDrive className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("diskUsageCardTitle")}</Card.Title>
                  <Card.Description>{t("diskUsageCardSubtitle")}</Card.Description>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {storage && (
                  <Chip size="sm" variant="soft" color="accent">
                    {formatBytes(storage.total_bytes)}
                  </Chip>
                )}
                <Button
                  size="sm"
                  variant="secondary"
                  isPending={storageQuery.isFetching}
                  onPress={() => storageQuery.refetch()}
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  {t("refreshStorageBtn")}
                </Button>
              </div>
            </Card.Header>

            <Card.Content className="grid gap-3 sm:grid-cols-2">
              {storageTiles.map((tile) => {
                const countText = t("storageFilesCount").replace(
                  "{count}",
                  String(tile.item?.files ?? 0),
                );
                const hasOutputs = tile.id === "outputs" && (tile.item?.files ?? 0) > 0;

                return (
                  <div
                    key={tile.id}
                    className="flex flex-col justify-between gap-3 rounded-lg border border-border bg-surface-secondary p-3.5"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-medium text-foreground">{tile.label}</span>
                        <span className="font-mono text-sm font-semibold tabular-nums text-foreground">
                          {formatBytes(tile.item?.bytes ?? 0)}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2 text-xs text-muted">
                        <code className="truncate font-mono">{tile.item?.path ?? "—"}</code>
                        <span className="shrink-0">{countText}</span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-end gap-2">
                      {tile.id === "outputs" &&
                        (confirmClearOutputs ? (
                          <>
                            <Button
                              size="sm"
                              variant="secondary"
                              onPress={() => setConfirmClearOutputs(false)}
                            >
                              {t("cancelBtn")}
                            </Button>
                            <Button
                              size="sm"
                              variant="danger-soft"
                              isPending={clearOutputsMut.isPending}
                              onPress={() => clearOutputsMut.mutate()}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              {t("clearOutputsConfirmBtn")}
                            </Button>
                          </>
                        ) : (
                          <Button
                            size="sm"
                            variant="danger-soft"
                            isDisabled={!hasOutputs}
                            onPress={() => setConfirmClearOutputs(true)}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            {t("clearOutputsBtn")}
                          </Button>
                        ))}

                      {isTauriRuntime() && (
                        <Button
                          size="sm"
                          variant="secondary"
                          isDisabled={!tile.item?.exists}
                          onPress={() => handleOpenFolder(tile.item?.path)}
                        >
                          <FolderOpen className="h-3.5 w-3.5" />
                          {t("openFolderBtn")}
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })}
            </Card.Content>
          </Card>

          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <FolderOpen className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("modelFolderCardTitle")}</Card.Title>
                {!serverMode && (
                  <Card.Description>{t("modelFolderCardSubtitle")}</Card.Description>
                )}
              </div>
            </Card.Header>

            <Card.Content className="space-y-4">
              <div className="flex flex-col gap-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Label htmlFor="settings-hf-home">{t("hfHomeLabel")}</Label>
                  {storage?.disk && (
                    <Chip size="sm" variant="soft" color="default">
                      {t("storageDiskFreeChip")
                        .replace("{free}", formatBytes(storage.disk.available_bytes))
                        .replace("{mount}", storage.disk.mount_point)}
                    </Chip>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Input
                    id="settings-hf-home"
                    variant="secondary"
                    value={hfHome}
                    disabled={serverMode}
                    onChange={(e) => setHfHome(e.target.value)}
                    className="min-w-[240px] flex-1"
                  />
                  {isTauriRuntime() && (
                    <Button
                      variant="secondary"
                      onPress={() => handleBrowseFolder(setHfHome)}
                    >
                      <FolderSearch className="h-4 w-4" />
                      {t("browseFolderBtn")}
                    </Button>
                  )}
                  {isTauriRuntime() && (
                    <Button
                      variant="secondary"
                      isDisabled={!hfHome.trim()}
                      onPress={() => handleOpenFolder(hfHome)}
                    >
                      <FolderOpen className="h-4 w-4" />
                      {t("openFolderBtn")}
                    </Button>
                  )}
                </div>
                {serverMode && <p className="text-xs text-muted">{t("serverManagedHint")}</p>}
                {hfHomeChanged && (
                  <div className="rounded-lg border border-border bg-surface-secondary px-3 py-2.5">
                    <Checkbox isSelected={migrateHfHome} onChange={setMigrateHfHome}>
                      <Checkbox.Content>
                        <Checkbox.Control>
                          <Checkbox.Indicator />
                        </Checkbox.Control>
                        <div className="space-y-0.5">
                          <div className="text-sm font-medium text-foreground">
                            {t("migrateHfHomeLabel")}
                          </div>
                          <div className="text-xs text-muted">{t("migrateHfHomeHint")}</div>
                        </div>
                      </Checkbox.Content>
                    </Checkbox>
                  </div>
                )}
              </div>

              {isTauriRuntime() && (
                <div className="flex flex-col gap-2 border-t border-separator pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Label htmlFor="settings-data-dir">{t("dataDirLabel")}</Label>
                    {storage?.data_disk && (
                      <Chip size="sm" variant="soft" color="default">
                        {t("storageDiskFreeChip")
                          .replace("{free}", formatBytes(storage.data_disk.available_bytes))
                          .replace("{mount}", storage.data_disk.mount_point)}
                      </Chip>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Input
                      id="settings-data-dir"
                      variant="secondary"
                      value={dataDir}
                      onChange={(e) => setDataDir(e.target.value)}
                      className="min-w-[240px] flex-1"
                    />
                    <Button
                      variant="secondary"
                      onPress={() => handleBrowseFolder(setDataDir)}
                    >
                      <FolderSearch className="h-4 w-4" />
                      {t("browseFolderBtn")}
                    </Button>
                    <Button
                      variant="secondary"
                      isDisabled={!dataDir.trim()}
                      onPress={() => handleOpenFolder(dataDir)}
                    >
                      <FolderOpen className="h-4 w-4" />
                      {t("openFolderBtn")}
                    </Button>
                  </div>
                  <p className="text-xs text-muted">{t("dataDirHint")}</p>
                  {dataDirChanged && (
                    <div className="rounded-lg border border-border bg-surface-secondary px-3 py-2.5">
                      <Checkbox isSelected={migrateDataDir} onChange={setMigrateDataDir}>
                        <Checkbox.Content>
                          <Checkbox.Control>
                            <Checkbox.Indicator />
                          </Checkbox.Control>
                          <div className="space-y-0.5">
                            <div className="text-sm font-medium text-foreground">
                              {t("migrateDataDirLabel")}
                            </div>
                            <div className="text-xs text-muted">{t("migrateDataDirHint")}</div>
                          </div>
                        </Checkbox.Content>
                      </Checkbox>
                    </div>
                  )}
                </div>
              )}

              <div className="flex flex-col gap-2 border-t border-separator pt-4">
                <Label htmlFor="settings-hf-token">
                  {t("hfTokenLabel")}{" "}
                  {settingsQuery.data?.hf_token_configured ? `(${t("hfTokenConfigured")})` : ""}
                </Label>
                <div className="flex flex-wrap items-center gap-2">
                  <Input
                    id="settings-hf-token"
                    variant="secondary"
                    type="password"
                    value={hfToken}
                    onChange={(e) => setHfToken(e.target.value)}
                    placeholder="hf_..."
                    className="min-w-[240px] flex-1"
                  />
                  {settingsQuery.data?.hf_token_configured && (
                    <Button
                      variant="danger-soft"
                      isPending={clearTokenMut.isPending}
                      onPress={() => clearTokenMut.mutate()}
                    >
                      <Trash2 className="h-4 w-4" />
                      {t("clearHfTokenBtn")}
                    </Button>
                  )}
                </div>
              </div>

              <div className="flex justify-end border-t border-separator pt-4">
                <Button
                  variant="primary"
                  isPending={saveStorageMut.isPending}
                  onPress={() => saveStorageMut.mutate()}
                >
                  <Save className="h-4 w-4" />
                  {saveStorageMut.isPending &&
                  ((hfHomeChanged && migrateHfHome) || (dataDirChanged && migrateDataDir))
                    ? t("storageMigratingBtn")
                    : t("saveSettingsBtn")}
                </Button>
              </div>
            </Card.Content>
          </Card>
        </Tabs.Panel>

        {/* Tab 3: System Diagnostics, Engine Actions & macOS Permissions */}
        <Tabs.Panel id="system" className="space-y-5 pt-5">
          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <Cpu className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("diagnosticsCardTitle")}</Card.Title>
                <Card.Description>{t("diagnosticsCardSubtitle")}</Card.Description>
              </div>
            </Card.Header>

            <Card.Content className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="text-xs text-muted">{t("diagOsLabel")}</div>
                <div className="mt-0.5 text-sm font-medium text-foreground">
                  {sys ? `${sys.hardware.os} (${sys.hardware.arch})` : "—"}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="text-xs text-muted">{t("diagAcceleratorLabel")}</div>
                <div className="mt-0.5 text-sm font-medium text-foreground">
                  {sys
                    ? `${sys.hardware.preferred_device.toUpperCase()} · ${sys.hardware.accelerators.join(", ") || "cpu"}`
                    : "—"}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="text-xs text-muted">{t("navBarSystemRam")}</div>
                <div className="mt-0.5 font-mono text-sm font-medium tabular-nums text-foreground">
                  {sys
                    ? `${formatBytes(sys.memory.used_bytes)} / ${formatBytes(sys.memory.total_bytes)}`
                    : "—"}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="text-xs text-muted">{t("navBarAppRam")}</div>
                <div className="mt-0.5 font-mono text-sm font-medium tabular-nums text-foreground">
                  {sys?.memory.app_rss_bytes ? formatBytes(sys.memory.app_rss_bytes) : "—"}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div>
                  <div className="text-xs text-muted">{t("diagFfmpegLabel")}</div>
                  <div className="mt-0.5 text-sm font-medium text-foreground">
                    {storage?.ffmpeg_available ? t("diagFfmpegReady") : t("diagFfmpegMissing")}
                  </div>
                </div>
                <Chip
                  size="sm"
                  variant="soft"
                  color={storage?.ffmpeg_available ? "success" : "warning"}
                >
                  {storage?.ffmpeg_available ? t("diagFfmpegReady") : t("diagFfmpegMissing")}
                </Chip>
              </div>

              <div className="rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="text-xs text-muted">{t("diagEngineUrlLabel")}</div>
                <code className="mt-0.5 block truncate font-mono text-sm font-medium text-foreground">
                  {baseUrl}
                </code>
              </div>

              <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5 sm:col-span-2">
                <div className="min-w-0">
                  <div className="text-xs text-muted">{t("diagDataDirLabel")}</div>
                  <code className="mt-0.5 block truncate font-mono text-xs font-medium text-foreground">
                    {settingsQuery.data?.data_dir ?? storage?.data_dir.path ?? "—"}
                  </code>
                </div>
                {isTauriRuntime() && (
                  <Button
                    size="sm"
                    variant="secondary"
                    onPress={() =>
                      handleOpenFolder(settingsQuery.data?.data_dir ?? storage?.data_dir.path)
                    }
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                    {t("openFolderBtn")}
                  </Button>
                )}
              </div>
            </Card.Content>
          </Card>

          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <RotateCw className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("engineActionsCardTitle")}</Card.Title>
                <Card.Description>{t("engineActionsCardSubtitle")}</Card.Description>
              </div>
            </Card.Header>

            <Card.Content className="flex-row flex-wrap gap-3">
              <Button
                variant="danger-soft"
                isDisabled={loadedSlotsCount === 0}
                isPending={unloadAllMut.isPending}
                onPress={() => unloadAllMut.mutate()}
              >
                <Trash2 className="h-4 w-4" />
                {t("unloadAll")} ({loadedSlotsCount})
              </Button>

              {isTauriRuntime() && (
                <Button
                  variant="secondary"
                  isPending={restartEngineMut.isPending}
                  onPress={() => restartEngineMut.mutate()}
                >
                  <RotateCw className="h-4 w-4" />
                  {restartEngineMut.isPending ? t("restartingEngine") : t("restartEngine")}
                </Button>
              )}
            </Card.Content>
          </Card>

          {isMacOs && isTauriRuntime() && (
            <Card>
              <Card.Header className="flex-row items-start gap-2.5">
                <ShieldCheck className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("permissionsTitle")}</Card.Title>
                  <Card.Description>{t("permissionsCardSubtitle")}</Card.Description>
                </div>
              </Card.Header>

              <Card.Content className="flex-row flex-wrap gap-2.5">
                <Button variant="secondary" onPress={() => handleOpenPermission("microphone")}>
                  {t("permMic")}
                </Button>
                <Button variant="secondary" onPress={() => handleOpenPermission("accessibility")}>
                  {t("permAccessibility")}
                </Button>
                <Button
                  variant="secondary"
                  onPress={() => handleOpenPermission("screen_recording")}
                >
                  {t("permScreenAudio")}
                </Button>
              </Card.Content>
            </Card>
          )}
        </Tabs.Panel>
      </Tabs>
    </div>
  );
}
