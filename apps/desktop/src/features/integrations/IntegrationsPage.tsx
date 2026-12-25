// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Accordion,
  Alert,
  Button,
  Card,
  Chip,
  Input,
  Label,
  Switch,
  Tabs,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  Activity,
  BookOpen,
  Box,
  Check,
  Code2,
  Copy,
  ExternalLink,
  Eye,
  EyeOff,
  Film,
  KeyRound,
  Mic,
  Play,
  Plug,
  Radio,
  Sparkles,
  Terminal,
  Trash2,
  Volume2,
  Wifi,
  Wrench,
  X,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { type IntegrationsSubTab, useNavStore } from "../../app/nav";
import {
  apiFetch,
  type InstalledModel,
  isTauriRuntime,
  restartDesktopEngine,
  useEngineUrlStore,
} from "../../lib/api";
import {
  API_GROUPS,
  type ApiGroupDoc,
  buildEndpointSnippet,
  buildMcpInstallSnippet,
  type CodeLang,
  type DocContext,
  MCP_TOOLS_REFERENCE,
  type McpInstallTarget,
} from "./apiDocsData";
import { ApiTryPanel } from "./ApiTryPanel";
import { copyText } from "../../lib/webCompat";

interface EngineSettingsNetwork {
  lan_mode: boolean;
  active_api_keys_count: number;
  port?: number;
  configured_port?: number;
  bind_host?: string;
  lan_ip?: string | null;
  lan_url?: string | null;
  server_mode?: boolean;
}

interface ApiKeyItem {
  id: string;
  name: string;
  key_prefix: string;
  secret_key?: string | null;
  created_at: string;
}

const CODE_LANG_OPTIONS: Array<{ id: CodeLang; label: string }> = [
  { id: "javascript", label: "JavaScript" },
  { id: "python", label: "Python" },
  { id: "curl", label: "cURL" },
  { id: "rust", label: "Rust" },
];

const GROUP_ICONS: Record<ApiGroupDoc["id"], typeof Volume2> = {
  tts: Volume2,
  stt: Mic,
  voices: Radio,
  models: Box,
  production: Film,
  system: Activity,
};

function CopyInlineButton({ text, label }: { text: string; label?: string }) {
  const { t } = useT();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await copyText(text);
    setCopied(true);
    toast.success(t("toastCopied"));
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <Button size="sm" variant="secondary" onPress={handleCopy}>
      {copied ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
      {label ?? (copied ? t("copiedBtn") : t("copyBtn"))}
    </Button>
  );
}

function CopyCodeCard({
  title,
  subtitle,
  code,
}: {
  title: string;
  subtitle?: string;
  code: string;
}) {
  return (
    <Card>
      <Card.Header className="flex-row items-center justify-between gap-2">
        <div>
          <Card.Title className="text-sm">{title}</Card.Title>
          {subtitle && <Card.Description className="text-xs">{subtitle}</Card.Description>}
        </div>
        <CopyInlineButton text={code} />
      </Card.Header>
      <Card.Content>
        <pre className="overflow-x-auto rounded-lg bg-surface-secondary p-3.5 font-mono text-xs leading-relaxed text-foreground">
          <code>{code}</code>
        </pre>
      </Card.Content>
    </Card>
  );
}

export function IntegrationsPage() {
  const { locale, t } = useT();
  const queryClient = useQueryClient();
  const subTab = useNavStore((s) => s.integrationsTab);
  const openIntegrationsTab = useNavStore((s) => s.openIntegrationsTab);

  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const [portInput, setPortInput] = useState("6868");
  const [newKeyName, setNewKeyName] = useState("");
  const [revealedNewKey, setRevealedNewKey] = useState<string | null>(null);
  const [visibleKeyIds, setVisibleKeyIds] = useState<Record<string, boolean>>({});
  const [copiedKeyId, setCopiedKeyId] = useState<string | null>(null);
  const [codeLang, setCodeLang] = useState<CodeLang>("javascript");
  const [mcpInstallTarget, setMcpInstallTarget] = useState<McpInstallTarget>("prompt");
  const [openTryIds, setOpenTryIds] = useState<Record<string, boolean>>({});
  const [tryAccessKey, setTryAccessKey] = useState("");

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: () => apiFetch<EngineSettingsNetwork>("/api/v1/settings"),
  });
  const apiKeysQuery = useQuery({
    queryKey: ["api-keys"],
    queryFn: () => apiFetch<{ api_keys: ApiKeyItem[] }>("/api/v1/api-keys"),
  });
  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  useEffect(() => {
    const p = settingsQuery.data?.configured_port ?? settingsQuery.data?.port;
    if (typeof p === "number" && p >= 1024) {
      setPortInput(String(p));
    }
  }, [settingsQuery.data?.configured_port, settingsQuery.data?.port]);

  const serverMode = settingsQuery.data?.server_mode ?? false;
  const lanMode = settingsQuery.data?.lan_mode ?? false;
  const lanUrl = settingsQuery.data?.lan_url ?? null;
  const apiKeys = apiKeysQuery.data?.api_keys ?? [];

  const updatePortMut = useMutation({
    mutationFn: async (nextPort: number) => {
      const updated = await apiFetch<EngineSettingsNetwork>("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({ port: nextPort }),
      });
      if (isTauriRuntime()) {
        await restartDesktopEngine();
      }
      return updated;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      toast.success(isTauriRuntime() ? t("portUpdatedToast") : t("portSavedRestartHint"));
    },
    onError: (err: Error) => {
      const p = settingsQuery.data?.configured_port ?? settingsQuery.data?.port ?? 6868;
      setPortInput(String(p));
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleApplyPort = () => {
    const trimmed = portInput.trim();
    const num = Number(trimmed);
    if (!trimmed || !Number.isInteger(num) || num < 1024 || num > 65535) {
      toast.danger(t("portInvalidToast"));
      return;
    }
    updatePortMut.mutate(num);
  };

  const toggleLanMut = useMutation({
    mutationFn: async (next: boolean) => {
      const updated = await apiFetch<EngineSettingsNetwork>("/api/v1/settings", {
        method: "PATCH",
        body: JSON.stringify({ lan_mode: next }),
      });
      if (isTauriRuntime()) {
        await restartDesktopEngine();
      }
      return updated;
    },
    onSuccess: (updated) => {
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      toast.success(updated.lan_mode ? t("lanEnabledToast") : t("lanDisabledToast"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleToggleLan = (next: boolean) => {
    if (next && apiKeys.length === 0) {
      toast.danger(t("lanKeyRequiredToast"));
      return;
    }
    toggleLanMut.mutate(next);
  };

  const createKeyMut = useMutation({
    mutationFn: () =>
      apiFetch<{ api_key: string }>("/api/v1/api-keys", {
        method: "POST",
        body: JSON.stringify({ name: newKeyName.trim() }),
      }),
    onSuccess: (res) => {
      setNewKeyName("");
      setRevealedNewKey(res.api_key);
      setTryAccessKey(res.api_key);
      queryClient.invalidateQueries({ queryKey: ["api-keys"] });
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      toast.success(t("toastKeyCreated"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const revokeKeyMut = useMutation({
    mutationFn: async (id: string) => {
      const res = await apiFetch<{ revoked: boolean; lan_auto_disabled?: boolean }>(
        `/api/v1/api-keys/${id}`,
        { method: "DELETE" },
      );
      if (res.lan_auto_disabled && isTauriRuntime()) {
        await restartDesktopEngine();
      }
      return res;
    },
    onSuccess: () => {
      setRevealedNewKey(null);
      queryClient.invalidateQueries({ queryKey: ["api-keys"] });
      queryClient.invalidateQueries({ queryKey: ["settings"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      toast.success(t("toastKeyRevoked"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const handleCopyListKey = async (item: ApiKeyItem) => {
    if (!item.secret_key) return;
    await copyText(item.secret_key);
    setCopiedKeyId(item.id);
    toast.success(t("toastCopied"));
    setTimeout(() => setCopiedKeyId((cur) => (cur === item.id ? null : cur)), 1600);
  };

  const toggleMaskKey = (id: string) => {
    setVisibleKeyIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const installedModels = modelsQuery.data?.models ?? [];
  const defaultTtsModel =
    installedModels.find((m) => m.task_type === "tts")?.hf_repo_id ?? "pnnbao-ump/VieNeu-TTS";
  const defaultSttModel =
    installedModels.find((m) => m.task_type === "stt")?.hf_repo_id ??
    "mlx-community/whisper-large-v3-turbo";

  // Server mode never returns stored secrets, so fall back to the key that was just created.
  const bearerToken =
    apiKeys.find((k) => Boolean(k.secret_key))?.secret_key ??
    revealedNewKey ??
    (serverMode ? "YOUR_ACCESS_KEY" : null);
  const canTryApi = !isTauriRuntime();
  const activeBaseUrl = !serverMode && lanMode && lanUrl ? lanUrl : baseUrl;
  const docCtx: DocContext = {
    baseUrl: activeBaseUrl,
    apiKey: bearerToken ?? (lanMode ? "YOUR_ACCESS_KEY" : "local-voice-studio"),
    includeAuthHeader: lanMode || Boolean(bearerToken),
    ttsModel: defaultTtsModel,
    sttModel: defaultSttModel,
  };

  const mcpHttpServer: Record<string, unknown> = {
    type: "streamable-http",
    url: `${activeBaseUrl}/mcp`,
    ...(lanMode && bearerToken
      ? { headers: { Authorization: `Bearer ${bearerToken}` } }
      : {}),
  };

  const mcpHttpConfig = JSON.stringify(
    {
      mcpServers: {
        "voice-studio": mcpHttpServer,
      },
    },
    null,
    2,
  );

  const mcpStdioConfig = JSON.stringify(
    {
      mcpServers: {
        "voice-studio": {
          command: "voice-studio-mcp",
          args: [],
          env: {
            VOICE_STUDIO_URL: baseUrl,
          },
        },
      },
    },
    null,
    2,
  );

  const normalizedTab: IntegrationsSubTab = subTab === "mcp" ? "mcp" : "api";
  const mcpInstallSnippet = buildMcpInstallSnippet(mcpInstallTarget, {
    mcpUrl: `${activeBaseUrl}/mcp`,
    bearerToken,
    lanMode,
    locale,
  });

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{t("integrationsTitle")}</h1>
        {!serverMode && (
          <p className="mt-1 text-sm text-muted">{t("integrationsSubtitle")}</p>
        )}
      </div>

      <Tabs
        selectedKey={normalizedTab}
        onSelectionChange={(k) => openIntegrationsTab(String(k) as IntegrationsSubTab)}
      >
        <Tabs.ListContainer>
          <Tabs.List aria-label={t("integrationsTitle")}>
            <Tabs.Tab id="api">
              <span className="flex items-center gap-1.5">
                <Code2 className="h-4 w-4" />
                {t("tabApi")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
            <Tabs.Tab id="mcp">
              <span className="flex items-center gap-1.5">
                <Plug className="h-4 w-4" />
                {t("tabMcp")}
              </span>
              <Tabs.Indicator />
            </Tabs.Tab>
          </Tabs.List>
        </Tabs.ListContainer>

        {/* Tab 1: API Endpoint, Wi-Fi Access, API Keys & Full Reference */}
        <Tabs.Panel id="api" className="space-y-5 pt-5">
          {/* Endpoint & Local Wi-Fi Card */}
          <Card>
            <Card.Header className="flex-row flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <Wifi className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>
                    {t(serverMode ? "serverEndpointTitle" : "apiEndpointCardTitle")}
                  </Card.Title>
                  <Card.Description>
                    OpenAI Base: <code className="font-mono">{activeBaseUrl}/v1</code>
                  </Card.Description>
                </div>
              </div>

              {!serverMode && (
                <div className="flex flex-wrap items-center gap-2">
                  <Chip size="sm" variant="soft" color={lanMode ? "success" : "default"}>
                    {lanMode ? t("lanStatusActive") : t("lanStatusLocalOnly")}
                  </Chip>
                  <a
                    href={`${baseUrl}/docs`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-surface-secondary"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    {t("openSwaggerBtn")}
                  </a>
                </div>
              )}
            </Card.Header>

            <Card.Content className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                  <div className="min-w-0">
                    <div className="text-xs text-muted">
                      {t(serverMode ? "serverUrlLabel" : "localUrlLabel")}
                    </div>
                    <code className="block truncate font-mono text-xs font-medium text-foreground">
                      {baseUrl}
                    </code>
                  </div>
                  <CopyInlineButton text={baseUrl} />
                </div>

                {lanUrl && (
                  <div
                    className={`flex items-center justify-between gap-2 rounded-lg border px-3.5 py-2.5 ${
                      lanMode
                        ? "border-success/40 bg-success/5"
                        : "border-border bg-surface-secondary opacity-70"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="text-xs text-muted">{t("lanUrlLabel")}</div>
                      <code className="block truncate font-mono text-xs font-medium text-foreground">
                        {lanUrl}
                      </code>
                    </div>
                    <CopyInlineButton text={lanUrl} />
                  </div>
                )}
              </div>

              {!serverMode && (
                <>
                  <form
                    className="flex flex-wrap items-end justify-between gap-3 border-t border-separator pt-4"
                    onSubmit={(e) => {
                      e.preventDefault();
                      handleApplyPort();
                    }}
                  >
                    <div className="flex min-w-[220px] flex-1 flex-col gap-2">
                      <Label htmlFor="api-custom-port">{t("customPortLabel")}</Label>
                      <div className="flex items-center gap-2">
                        <Input
                          id="api-custom-port"
                          variant="secondary"
                          type="number"
                          min={1024}
                          max={65535}
                          value={portInput}
                          onChange={(e) => setPortInput(e.target.value)}
                          className="w-36 font-mono tabular-nums"
                        />
                        <Button
                          type="submit"
                          size="sm"
                          variant="secondary"
                          isPending={updatePortMut.isPending}
                          isDisabled={
                            portInput.trim() ===
                            String(settingsQuery.data?.configured_port ?? settingsQuery.data?.port ?? 6868)
                          }
                        >
                          {t("applyPortBtn")}
                        </Button>
                      </div>
                      <p className="text-xs text-muted">{t("customPortHint")}</p>
                    </div>
                  </form>

                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-separator pt-4">
                    <Switch
                      isSelected={lanMode}
                      isDisabled={toggleLanMut.isPending}
                      onChange={handleToggleLan}
                    >
                      <Switch.Content>
                        <Switch.Control>
                          <Switch.Thumb />
                        </Switch.Control>
                        <span className="text-sm">{t("lanModeLabel")}</span>
                      </Switch.Content>
                    </Switch>

                    {toggleLanMut.isPending && (
                      <span className="text-xs text-muted">{t("lanApplyingRestart")}</span>
                    )}
                  </div>
                </>
              )}
            </Card.Content>
          </Card>

          {/* API Keys Management Card */}
          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <KeyRound className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("apiKeysTitle")}</Card.Title>
                <Card.Description>{t("apiKeysDesc")}</Card.Description>
              </div>
            </Card.Header>

            <Card.Content className="space-y-4">
              <form
                className="flex gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (newKeyName.trim()) createKeyMut.mutate();
                }}
              >
                <Input
                  aria-label={t("createKeyPlaceholder")}
                  variant="secondary"
                  value={newKeyName}
                  onChange={(e) => setNewKeyName(e.target.value)}
                  placeholder={t("createKeyPlaceholder")}
                  className="flex-1"
                />
                <Button
                  type="submit"
                  variant="primary"
                  isDisabled={!newKeyName.trim()}
                  isPending={createKeyMut.isPending}
                >
                  {t("createKeyBtn")}
                </Button>
              </form>

              {revealedNewKey && (
                <Alert status="success">
                  <Alert.Indicator />
                  <Alert.Content className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <Alert.Title>{t("revealedKeyTitle")}</Alert.Title>
                      <Alert.Description>
                        <code className="break-all font-mono text-xs">{revealedNewKey}</code>
                        {serverMode && <p className="mt-1">{t("revealedKeyOnceHint")}</p>}
                      </Alert.Description>
                    </div>
                    <CopyInlineButton text={revealedNewKey} />
                  </Alert.Content>
                </Alert>
              )}

              {apiKeys.length === 0 ? (
                <p className="text-sm text-muted">{t(serverMode ? "noApiKeysServerHint" : "noApiKeysHint")}</p>
              ) : (
                <div className="space-y-2">
                  {apiKeys.map((k) => {
                    const hasSecret = Boolean(k.secret_key);
                    const isVisible = Boolean(visibleKeyIds[k.id]);
                    const displayValue =
                      hasSecret && isVisible
                        ? k.secret_key
                        : `${k.key_prefix}••••••••••••••••`;

                    return (
                      <div
                        key={k.id}
                        className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5"
                      >
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-medium text-foreground">{k.name}</span>
                            {!hasSecret && !serverMode && (
                              <Chip size="sm" variant="soft" color="warning">
                                {t("apiKeyLegacyHint")}
                              </Chip>
                            )}
                          </div>
                          <code className="block truncate font-mono text-xs text-muted">
                            {displayValue}
                          </code>
                        </div>

                        <div className="flex items-center gap-1.5">
                          {hasSecret && (
                            <Tooltip delay={150}>
                              <Button
                                isIconOnly
                                size="sm"
                                variant="secondary"
                                aria-label={
                                  isVisible ? t("apiKeyHideTooltip") : t("apiKeyRevealTooltip")
                                }
                                onPress={() => toggleMaskKey(k.id)}
                              >
                                {isVisible ? (
                                  <EyeOff className="h-3.5 w-3.5" />
                                ) : (
                                  <Eye className="h-3.5 w-3.5" />
                                )}
                              </Button>
                              <Tooltip.Content>
                                {isVisible ? t("apiKeyHideTooltip") : t("apiKeyRevealTooltip")}
                              </Tooltip.Content>
                            </Tooltip>
                          )}

                          {(hasSecret || !serverMode) && (
                            <Button
                              size="sm"
                              variant="secondary"
                              isDisabled={!hasSecret}
                              onPress={() => handleCopyListKey(k)}
                            >
                              {copiedKeyId === k.id ? (
                                <Check className="h-3.5 w-3.5 text-success" />
                              ) : (
                                <Copy className="h-3.5 w-3.5" />
                              )}
                              {copiedKeyId === k.id ? t("copiedBtn") : t("copyBtn")}
                            </Button>
                          )}

                          <Button
                            size="sm"
                            variant="danger-soft"
                            isPending={revokeKeyMut.isPending}
                            onPress={() => revokeKeyMut.mutate(k.id)}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            {t("revokeKeyBtn")}
                          </Button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </Card.Content>
          </Card>

          {/* Interactive API Reference & Multi-Language Code Examples */}
          <Card>
            <Card.Header className="flex-row flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <BookOpen className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("apiDocsTitle")}</Card.Title>
                  <Card.Description>{t("apiDocsSubtitle")}</Card.Description>
                </div>
              </div>

              <div
                className="inline-flex rounded-lg border border-border bg-surface-secondary p-0.5"
                role="group"
                aria-label={t("codeLangLabel")}
              >
                {CODE_LANG_OPTIONS.map((opt) => {
                  const active = codeLang === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setCodeLang(opt.id)}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? "bg-surface text-foreground shadow-xs"
                          : "text-muted hover:text-foreground"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </Card.Header>

            <Card.Content>
              <Accordion allowsMultipleExpanded defaultExpandedKeys={["tts"]}>
                {API_GROUPS.map((group) => {
                  const GroupIcon = GROUP_ICONS[group.id];
                  return (
                    <Accordion.Item key={group.id} id={group.id}>
                      <Accordion.Heading>
                        <Accordion.Trigger className="flex w-full items-center justify-between py-3 text-left">
                          <div className="flex items-center gap-2.5">
                            <GroupIcon className="h-4 w-4 text-accent" />
                            <div>
                              <div className="text-sm font-semibold text-foreground">
                                {t(group.titleKey)}
                              </div>
                              <div className="text-xs font-normal text-muted">
                                {locale === "vi" ? group.descVi : group.descEn}
                              </div>
                            </div>
                          </div>
                          <div className="flex items-center gap-2">
                            <Chip size="sm" variant="soft" color="default">
                              {group.endpoints.length}
                            </Chip>
                            <Accordion.Indicator />
                          </div>
                        </Accordion.Trigger>
                      </Accordion.Heading>

                      <Accordion.Panel>
                        <Accordion.Body className="space-y-4 pb-4 pt-1">
                          {group.endpoints.map((ep) => {
                            const snippet = buildEndpointSnippet(ep, codeLang, docCtx);
                            return (
                              <div
                                key={ep.id}
                                className="space-y-3 rounded-lg border border-border bg-surface p-4"
                              >
                                <div className="flex flex-wrap items-start justify-between gap-2">
                                  <div className="space-y-1">
                                    <div className="flex flex-wrap items-center gap-2">
                                      <Chip
                                        size="sm"
                                        variant="soft"
                                        color={ep.method === "GET" ? "success" : "accent"}
                                      >
                                        {ep.method}
                                      </Chip>
                                      <code className="font-mono text-xs font-semibold text-foreground">
                                        {ep.path}
                                      </code>
                                      {ep.openaiSupported && (
                                        <Chip size="sm" variant="soft" color="default">
                                          OpenAI SDK
                                        </Chip>
                                      )}
                                    </div>
                                    <div className="text-sm font-medium text-foreground">
                                      {locale === "vi" ? ep.titleVi : ep.titleEn}
                                    </div>
                                    <p className="text-xs text-muted">
                                      {locale === "vi" ? ep.descVi : ep.descEn}
                                    </p>
                                  </div>
                                  <div className="flex items-center gap-1.5">
                                    {canTryApi && (
                                      <Button
                                        size="sm"
                                        variant={openTryIds[ep.id] ? "secondary" : "primary"}
                                        // The panel fills in the installed model when it opens.
                                        isDisabled={modelsQuery.isPending}
                                        aria-expanded={Boolean(openTryIds[ep.id])}
                                        onPress={() =>
                                          setOpenTryIds((prev) => ({
                                            ...prev,
                                            [ep.id]: !prev[ep.id],
                                          }))
                                        }
                                      >
                                        {openTryIds[ep.id] ? (
                                          <X className="h-3.5 w-3.5" />
                                        ) : (
                                          <Play className="h-3.5 w-3.5" />
                                        )}
                                        {t(openTryIds[ep.id] ? "apiTryCloseBtn" : "apiTryBtn")}
                                      </Button>
                                    )}
                                    <CopyInlineButton text={snippet} />
                                  </div>
                                </div>

                                {openTryIds[ep.id] && (
                                  <ApiTryPanel
                                    endpoint={ep}
                                    ctx={docCtx}
                                    serverMode={serverMode}
                                    accessKey={tryAccessKey}
                                    onAccessKeyChange={setTryAccessKey}
                                  />
                                )}

                                {ep.params && ep.params.length > 0 && (
                                  <div className="rounded-md bg-surface-secondary px-3 py-2">
                                    <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted">
                                      {t("paramsLabel")}
                                    </div>
                                    <div className="grid gap-1 sm:grid-cols-2">
                                      {ep.params.map((p) => (
                                        <div key={p.name} className="text-xs">
                                          <code className="font-mono font-medium text-foreground">
                                            {p.name}
                                          </code>{" "}
                                          <span className="text-muted">
                                            ({p.type}
                                            {p.required ? "*" : ""})
                                          </span>
                                          : {locale === "vi" ? p.descVi : p.descEn}
                                        </div>
                                      ))}
                                    </div>
                                  </div>
                                )}

                                <pre className="overflow-x-auto rounded-lg bg-surface-secondary p-3.5 font-mono text-xs leading-relaxed text-foreground">
                                  <code>{snippet}</code>
                                </pre>
                              </div>
                            );
                          })}
                        </Accordion.Body>
                      </Accordion.Panel>
                    </Accordion.Item>
                  );
                })}
              </Accordion>
            </Card.Content>
          </Card>
        </Tabs.Panel>

        {/* Tab 2: MCP Connection Config & Tools Reference */}
        <Tabs.Panel id="mcp" className="space-y-5 pt-5">
          <Card>
            <Card.Header className="flex-row flex-wrap items-center justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <Sparkles className="mt-0.5 h-5 w-5 text-accent" />
                <div>
                  <Card.Title>{t("mcpAiInstallTitle")}</Card.Title>
                  <Card.Description>{t("mcpAiInstallSubtitle")}</Card.Description>
                </div>
              </div>
              <CopyInlineButton text={mcpInstallSnippet} />
            </Card.Header>

            <Card.Content className="space-y-3">
              <div
                className="inline-flex flex-wrap rounded-lg border border-border bg-surface-secondary p-0.5"
                role="group"
                aria-label={t("mcpAiInstallTitle")}
              >
                {(
                  [
                    { id: "prompt", label: t("mcpInstallTabPrompt") },
                    { id: "claude", label: t("mcpInstallTabClaude") },
                    { id: "codex", label: t("mcpInstallTabCodex") },
                    { id: "gemini", label: t("mcpInstallTabGemini") },
                  ] as const
                ).map((opt) => {
                  const active = mcpInstallTarget === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setMcpInstallTarget(opt.id)}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? "bg-surface text-foreground shadow-xs"
                          : "text-muted hover:text-foreground"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>

              <p className="text-xs text-muted">
                {mcpInstallTarget === "prompt" ? t("mcpAiPromptHint") : t("mcpCliHint")}
              </p>

              <pre
                className={`rounded-lg bg-surface-secondary p-3.5 font-mono text-xs leading-relaxed text-foreground ${
                  mcpInstallTarget === "prompt" ? "whitespace-pre-wrap" : "overflow-x-auto"
                }`}
              >
                <code>{mcpInstallSnippet}</code>
              </pre>
            </Card.Content>
          </Card>

          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <Terminal className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("mcpSetupTitle")}</Card.Title>
                <Card.Description>{t("mcpSetupSubtitle")}</Card.Description>
              </div>
            </Card.Header>
            <Card.Content className="grid gap-3 sm:grid-cols-2">
              <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                <div className="min-w-0">
                  <div className="text-xs text-muted">Streamable HTTP</div>
                  <code className="block truncate font-mono text-xs font-medium text-foreground">
                    {activeBaseUrl}/mcp
                  </code>
                </div>
                <CopyInlineButton text={`${activeBaseUrl}/mcp`} />
              </div>

              {/* The stdio bridge cannot send an access key, which a server always requires. */}
              {!serverMode && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-surface-secondary px-3.5 py-2.5">
                  <div className="min-w-0">
                    <div className="text-xs text-muted">stdio Bridge CLI</div>
                    <code className="block truncate font-mono text-xs font-medium text-foreground">
                      voice-studio-mcp
                    </code>
                  </div>
                  <CopyInlineButton text="voice-studio-mcp" />
                </div>
              )}
            </Card.Content>
          </Card>

          <CopyCodeCard title={t("mcpHttpTitle")} code={mcpHttpConfig} />
          {!serverMode && <CopyCodeCard title={t("mcpStdioTitle")} code={mcpStdioConfig} />}

          <Card>
            <Card.Header className="flex-row items-start gap-2.5">
              <Wrench className="mt-0.5 h-5 w-5 text-accent" />
              <div>
                <Card.Title>{t("mcpToolsTitle")}</Card.Title>
                {!serverMode && <Card.Description>{t("mcpToolsSubtitle")}</Card.Description>}
              </div>
            </Card.Header>
            <Card.Content className="grid gap-3 sm:grid-cols-2">
              {MCP_TOOLS_REFERENCE.map((tool) => (
                <div
                  key={tool.name}
                  className="space-y-1 rounded-lg border border-border bg-surface-secondary p-3"
                >
                  <div className="font-mono text-xs font-semibold text-foreground">
                    {tool.name}
                    <span className="font-normal text-muted">{tool.params}</span>
                  </div>
                  <p className="text-xs text-muted">
                    {locale === "vi" ? tool.descVi : tool.descEn}
                  </p>
                </div>
              ))}
            </Card.Content>
          </Card>
        </Tabs.Panel>
      </Tabs>
    </div>
  );
}
