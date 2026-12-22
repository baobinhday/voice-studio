import { toast } from "@heroui/react";
import { create } from "zustand";

import { translate } from "../app/i18n";
import { getEngineBaseUrl, isTauriRuntime, openExternalUrl } from "./api";
import { APP_VERSION } from "./updateCheck";

const GITHUB_ISSUES_NEW_URL = "https://github.com/nasa8x/voice-studio/issues/new";
const MAX_CLIENT_ERRORS = 15;
const DIAGNOSTICS_FETCH_TIMEOUT_MS = 2500;

export type ErrorCategory =
  | "model_load"
  | "tts_synthesis"
  | "stt_transcribe"
  | "music_generation"
  | "hf_download"
  | "sidecar_startup"
  | "ui_crash"
  | "api_error"
  | "unknown";

export interface RecentClientError {
  timestamp: string;
  source: "api" | "toast" | "window" | "rejection" | "react";
  category: ErrorCategory;
  title: string;
  message: string;
  endpoint?: string;
  status?: number;
  stack?: string;
}

interface DiagnosticsState {
  errors: RecentClientError[];
  lastError: RecentClientError | null;
  unreportedError: boolean;
  pushError: (entry: RecentClientError) => void;
  clearStartupErrors: () => void;
  markReported: () => void;
  clear: () => void;
}

export const useDiagnosticsStore = create<DiagnosticsState>((set) => ({
  errors: [],
  lastError: null,
  unreportedError: false,
  pushError: (entry) =>
    set((state) => {
      const prev = state.errors[state.errors.length - 1];
      if (
        prev &&
        prev.message === entry.message &&
        prev.endpoint === entry.endpoint &&
        prev.source === entry.source
      ) {
        return state;
      }
      if (entry.source === "toast" && prev && prev.source === "api") {
        const prevTs = Date.parse(prev.timestamp);
        const curTs = Date.parse(entry.timestamp);
        const withinWindow = Number.isFinite(prevTs) && Number.isFinite(curTs) && curTs - prevTs <= 3000;
        if (
          withinWindow &&
          (entry.message === prev.message || entry.message.includes(prev.message))
        ) {
          return state;
        }
      }
      const next = [...state.errors, entry].slice(-MAX_CLIENT_ERRORS);
      return { errors: next, lastError: entry, unreportedError: true };
    }),
  clearStartupErrors: () =>
    set((state) => {
      const remaining = state.errors.filter((e) => e.category !== "sidecar_startup");
      if (remaining.length === state.errors.length) {
        return state;
      }
      return {
        errors: remaining,
        lastError: remaining[remaining.length - 1] ?? null,
        unreportedError: remaining.length > 0 ? state.unreportedError : false,
      };
    }),
  markReported: () => set({ unreportedError: false }),
  clear: () => set({ errors: [], lastError: null, unreportedError: false }),
}));

export function clearStartupClientErrors(): void {
  useDiagnosticsStore.getState().clearStartupErrors();
}

export interface BackendDiagnostics {
  app_version?: string;
  os_info?: {
    name?: string;
    os_version?: string;
    long_os_version?: string;
    kernel_version?: string;
    cpu_arch?: string;
  };
  hardware?: {
    os?: string;
    arch?: string;
    accelerators?: string[];
    preferred_device?: string;
    total_ram_bytes?: number;
    available_ram_bytes?: number;
    vram_bytes?: number | null;
    recommended_slot_mode?: string;
  };
  memory?: {
    total_bytes?: number;
    available_bytes?: number;
    used_bytes?: number;
    percent?: number;
    app_rss_bytes?: number;
  };
  runtimes?: Record<string, boolean>;
  pool?: {
    slot_mode?: string;
    slots?: Record<
      string,
      { model_id?: string; hf_repo_id?: string; driver_id?: string; task_type?: string }
    >;
  };
  installed_models?: Array<{
    hf_repo_id?: string;
    driver_id?: string;
    task_type?: string;
    revision_sha?: string;
    size_bytes?: number;
  }>;
  failed_jobs?: Array<{
    id?: string;
    job_type?: string;
    error_message?: string | null;
    meta?: unknown;
  }>;
  engine_log_tail?: string;
}

interface DesktopDiagnostics {
  app_version?: string;
  os?: string;
  arch?: string;
  os_version?: string;
  sidecar_phase?: string;
  sidecar_last_error?: string | null;
  engine_log_tail?: string;
}

export interface ReportTriggerOptions {
  title?: string;
  message?: string;
  stack?: string;
  endpoint?: string;
  status?: number;
  source?: RecentClientError["source"];
}

export function sanitizeDiagnosticText(raw: string): string {
  return raw
    .replace(/^[ \t]*authorization\s*:.*$/gim, "Authorization: [REDACTED]")
    .replace(/\/Users\/[^/\s"'(),;]+\//g, "~/")
    .replace(/\/home\/[^/\s"'(),;]+\//g, "~/")
    .replace(/[A-Za-z]:([\\/])[Uu]sers\1[^\\/\s"'(),;]+\1/g, "%USERPROFILE%$1")
    .replace(/\bhf_[A-Za-z0-9]{10,}\b/g, "[REDACTED_HF_TOKEN]")
    .replace(/\b(Bearer\s+)[^\s"',;]{4,}/gi, "$1[REDACTED]");
}

export function classifyErrorCategory(
  message: string,
  endpoint?: string,
  source?: RecentClientError["source"],
): { category: ErrorCategory; labels: string[] } {
  const low = `${message} ${endpoint ?? ""}`.toLowerCase();
  if (source === "react") {
    return { category: "ui_crash", labels: ["bug", "ui"] };
  }
  if (
    low.includes("/hf/install") ||
    low.includes("/hf/update") ||
    low.includes("download") ||
    low.includes("huggingface")
  ) {
    return { category: "hf_download", labels: ["bug", "download"] };
  }
  if (
    low.includes("worker rpc error (load)") ||
    low.includes("/load") ||
    low.includes("out of memory") ||
    low.includes("mps backend") ||
    low.includes("cuda out of memory") ||
    low.includes("dlopen")
  ) {
    return { category: "model_load", labels: ["bug", "model-load"] };
  }
  if (low.includes("generate_music") || low.includes("/music")) {
    return { category: "music_generation", labels: ["bug", "music"] };
  }
  if (low.includes("transcribe") || low.includes("/stt")) {
    return { category: "stt_transcribe", labels: ["bug", "stt"] };
  }
  if (low.includes("synthesize") || low.includes("/tts") || low.includes("/voices")) {
    return { category: "tts_synthesis", labels: ["bug", "tts"] };
  }
  if (
    low.includes("failed to fetch") ||
    low.includes("networkerror") ||
    low.includes("sidecar") ||
    low.includes("engine") ||
    low.includes("econnrefused")
  ) {
    return { category: "sidecar_startup", labels: ["bug", "startup"] };
  }
  if (source === "api") {
    return { category: "api_error", labels: ["bug"] };
  }
  return { category: "unknown", labels: ["bug"] };
}

export function recordClientError(input: {
  source: RecentClientError["source"];
  title?: string;
  message: string;
  endpoint?: string;
  status?: number;
  stack?: string;
}): void {
  const cleanMsg = sanitizeDiagnosticText((input.message || "Unknown error").slice(0, 1200));
  const cleanStack = input.stack ? sanitizeDiagnosticText(input.stack.slice(0, 2000)) : undefined;
  const { category } = classifyErrorCategory(cleanMsg, input.endpoint, input.source);
  useDiagnosticsStore.getState().pushError({
    timestamp: new Date().toISOString(),
    source: input.source,
    category,
    title: sanitizeDiagnosticText((input.title || "").slice(0, 120)),
    message: cleanMsg,
    endpoint: input.endpoint,
    status: input.status,
    stack: cleanStack,
  });
}

function fmtGb(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "N/A";
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

function fmtMb(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "N/A";
  return `${Math.round(bytes / 1024 ** 2)} MB`;
}

function isWindowsHost(backend?: BackendDiagnostics | null, desktop?: DesktopDiagnostics | null): boolean {
  const os = (backend?.hardware?.os || desktop?.os || "").toLowerCase();
  if (os) return os.includes("win");
  return typeof navigator !== "undefined" && /windows/i.test(navigator.userAgent);
}

function shortOneLine(text: string, maxLen: number): string {
  const one = text.replace(/\s+/g, " ").trim();
  if (one.length <= maxLen) return one;
  return `${one.slice(0, Math.max(1, maxLen - 1))}…`;
}

async function fetchBackendDiagnostics(): Promise<BackendDiagnostics | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), DIAGNOSTICS_FETCH_TIMEOUT_MS);
  try {
    const baseUrl = await getEngineBaseUrl();
    const res = await fetch(`${baseUrl}/api/v1/system/diagnostics`, {
      signal: controller.signal,
    });
    if (!res.ok) return null;
    return (await res.json()) as BackendDiagnostics;
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}

async function fetchDesktopDiagnostics(): Promise<DesktopDiagnostics | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<DesktopDiagnostics>("collect_desktop_diagnostics");
  } catch {
    return null;
  }
}

export function buildGitHubIssuePayload(params: {
  backend: BackendDiagnostics | null;
  desktop: DesktopDiagnostics | null;
  trigger?: ReportTriggerOptions;
  recentErrors: RecentClientError[];
}): { title: string; fullBody: string; url: string; truncatedForUrl: boolean } {
  const { backend, desktop, trigger, recentErrors } = params;
  const appVer = backend?.app_version || desktop?.app_version || APP_VERSION;
  const osName =
    backend?.os_info?.long_os_version ||
    desktop?.os_version ||
    [backend?.os_info?.name || desktop?.os || "unknown-os", backend?.os_info?.os_version || ""]
      .filter(Boolean)
      .join(" ");
  const arch = backend?.hardware?.arch || desktop?.arch || backend?.os_info?.cpu_arch || "unknown";
  const osShort = `${backend?.hardware?.os || desktop?.os || "os"}-${arch}`;

  const primaryErrorMsg = sanitizeDiagnosticText(
    trigger?.message ||
      desktop?.sidecar_last_error ||
      backend?.failed_jobs?.[0]?.error_message ||
      recentErrors[recentErrors.length - 1]?.message ||
      "User reported an issue",
  );
  const latestErr = recentErrors[recentErrors.length - 1];
  const effectiveEndpoint = trigger?.endpoint || latestErr?.endpoint;
  const effectiveStatus = trigger?.status ?? latestErr?.status;
  const { category, labels } = classifyErrorCategory(
    primaryErrorMsg,
    effectiveEndpoint,
    trigger?.source || latestErr?.source,
  );
  const title = `[Bug][v${appVer}][${osShort}] ${shortOneLine(primaryErrorMsg, 72)}`;

  const ramLine = backend?.memory
    ? `${fmtGb(backend.memory.total_bytes)} total / ${fmtGb(backend.memory.available_bytes)} free (${Math.round(backend.memory.percent ?? 0)}% used, app RSS ${fmtMb(backend.memory.app_rss_bytes)})`
    : "Unavailable (backend offline)";
  const vramLine = backend?.hardware?.vram_bytes ? fmtGb(backend.hardware.vram_bytes) : "N/A";
  const accels = backend?.hardware?.accelerators?.join(", ") || "N/A";
  const runtimes = backend?.runtimes
    ? Object.entries(backend.runtimes)
        .map(([k, v]) => `${k}=${v ? "ok" : "missing"}`)
        .join(", ")
    : "Unavailable";
  const loadedSlots = backend?.pool?.slots
    ? Object.entries(backend.pool.slots)
        .map(([slot, info]) => `${slot}: ${info.hf_repo_id} (${info.driver_id})`)
        .join("; ") || "none"
    : "none";
  const installedList = (backend?.installed_models ?? [])
    .slice(0, 12)
    .map((m) => `- \`${m.hf_repo_id}\` (${m.driver_id}, ${m.task_type}, rev \`${(m.revision_sha || "").slice(0, 8)}\`)`)
    .join("\n");
  const failedJobsMd = (backend?.failed_jobs ?? [])
    .slice(0, 5)
    .map((j) => `- **${j.job_type}** (\`${j.id}\`): ${shortOneLine(j.error_message || "unknown", 280)}`)
    .join("\n");
  const clientErrsMd = recentErrors
    .slice(-5)
    .reverse()
    .map(
      (e) =>
        `- \`${e.timestamp}\` [${e.source}/${e.category}]${e.endpoint ? ` \`${e.endpoint}\`` : ""}${e.status ? ` (HTTP ${e.status})` : ""}: ${shortOneLine(e.message, 260)}`,
    )
    .join("\n");

  const stackText = trigger?.stack
    ? sanitizeDiagnosticText(trigger.stack.slice(0, 1800))
    : recentErrors.find((e) => e.stack)?.stack || "";
  const logTail = sanitizeDiagnosticText(
    backend?.engine_log_tail || desktop?.engine_log_tail || "",
  ).slice(-3500);

  const compactJson = {
    app_version: appVer,
    category,
    os: osName,
    arch,
    accelerators: backend?.hardware?.accelerators ?? [],
    preferred_device: backend?.hardware?.preferred_device ?? null,
    sidecar_phase: desktop?.sidecar_phase ?? null,
    runtimes: backend?.runtimes ?? null,
    loaded_slots: loadedSlots,
    error: shortOneLine(primaryErrorMsg, 300),
    endpoint: effectiveEndpoint ?? null,
    status: effectiveStatus ?? null,
  };

  const fullBodyParts = [
    "### Error Summary",
    `- **Category:** \`${category}\``,
    `- **Message:** ${primaryErrorMsg}`,
    effectiveEndpoint ? `- **Endpoint:** \`${effectiveEndpoint}\`${effectiveStatus ? ` (HTTP ${effectiveStatus})` : ""}` : "",
    desktop?.sidecar_last_error ? `- **Sidecar Last Error:** ${desktop.sidecar_last_error}` : "",
    "",
    "### Environment",
    "| Field | Value |",
    "| :--- | :--- |",
    `| App Version | \`${appVer}\` |`,
    `| OS | ${osName} (\`${arch}\`) |`,
    `| Kernel | \`${backend?.os_info?.kernel_version || "N/A"}\` |`,
    `| Accelerators | \`${accels}\` (preferred: \`${backend?.hardware?.preferred_device || "N/A"}\`) |`,
    `| RAM | ${ramLine} |`,
    `| VRAM | ${vramLine} |`,
    `| Runtimes | \`${runtimes}\` |`,
    `| Sidecar Phase | \`${desktop?.sidecar_phase || (backend ? "running" : "offline")}\` |`,
    `| Loaded Slots | ${loadedSlots} |`,
    "",
    "### Installed Models",
    installedList || "_None or backend offline_",
    "",
    failedJobsMd ? `### Recent Failed Jobs\n${failedJobsMd}\n` : "",
    clientErrsMd ? `### Recent Client Errors\n${clientErrsMd}\n` : "",
    stackText ? `### Stack Trace\n\`\`\`\n${stackText}\n\`\`\`\n` : "",
    logTail ? `### Engine Log Tail (Sanitized)\n\`\`\`log\n${logTail}\n\`\`\`\n` : "",
    "<details><summary>Structured JSON (for AI triage)</summary>",
    "",
    "```json",
    JSON.stringify(compactJson, null, 2),
    "```",
    "</details>",
    "",
    "### What were you doing when this happened?",
    "_(Optional: briefly describe the steps to reproduce)_",
  ].filter((line) => line !== "");

  const fullBody = fullBodyParts.join("\n");
  const isWin = isWindowsHost(backend, desktop);
  const maxUrlLen = isWin ? 1900 : 6500;
  const labelParam = labels.map((l) => encodeURIComponent(l)).join(",");

  const buildUrl = (bodyText: string) =>
    `${GITHUB_ISSUES_NEW_URL}?labels=${labelParam}&title=${encodeURIComponent(title)}&body=${encodeURIComponent(bodyText)}`;

  let url = buildUrl(fullBody);
  let truncatedForUrl = false;
  if (url.length > maxUrlLen) {
    truncatedForUrl = true;
    const notice =
      "\n\n> _(Full logs & details were copied to your clipboard — press Ctrl/Cmd+V here to attach them.)_";
    const compactBody = [
      `### Error (${category})`,
      shortOneLine(primaryErrorMsg, isWin ? 260 : 700),
      effectiveEndpoint
        ? `Endpoint: \`${effectiveEndpoint}\`${effectiveStatus ? ` (HTTP ${effectiveStatus})` : ""}`
        : null,
      "",
      "### Environment",
      `- App: \`v${appVer}\` | OS: ${osName} (\`${arch}\`)`,
      `- Device: \`${accels}\` | RAM: ${ramLine}`,
      `- Runtimes: \`${runtimes}\` | Sidecar: \`${desktop?.sidecar_phase || (backend ? "running" : "offline")}\``,
      `- Loaded: ${loadedSlots}`,
      notice,
    ]
      .filter((line): line is string => line !== null)
      .join("\n");
    url = buildUrl(compactBody);
    if (url.length > maxUrlLen) {
      const tinyBody = `App v${appVer} | ${osName} (${arch})\nError: ${shortOneLine(primaryErrorMsg, 220)}${notice}`;
      url = buildUrl(tinyBody);
    }
  }

  return { title, fullBody, url, truncatedForUrl };
}

let rawToastDanger: typeof toast.danger | null = null;
let reportingInstalled = false;

export async function reportIssueToGitHub(trigger?: ReportTriggerOptions): Promise<void> {
  const [backend, desktop] = await Promise.all([
    fetchBackendDiagnostics(),
    fetchDesktopDiagnostics(),
  ]);
  const recentErrors = useDiagnosticsStore.getState().errors;
  const { fullBody, url, truncatedForUrl } = buildGitHubIssuePayload({
    backend,
    desktop,
    trigger,
    recentErrors,
  });

  let copied = false;
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(fullBody);
      copied = true;
    } catch {
      copied = false;
    }
  }

  try {
    await openExternalUrl(url);
    useDiagnosticsStore.getState().markReported();
    toast.success(
      truncatedForUrl && copied
        ? translate("reportIssueOpenedCopiedToast")
        : translate("reportIssueOpenedToast"),
      { timeout: 6000 },
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error("[voice-studio] failed to open GitHub issue URL:", err);
    if (rawToastDanger) {
      rawToastDanger(translate("toastErrorTitle"), { description: msg, timeout: 6000 });
    }
  }
}

export function installGlobalErrorReporting(): void {
  if (reportingInstalled || typeof window === "undefined") return;
  reportingInstalled = true;

  // Intercept toast.danger to record client errors and attach a 1-click "Report" button.
  try {
    const originalDanger = toast.danger.bind(toast);
    rawToastDanger = originalDanger;
    const wrappedDanger: typeof toast.danger = (title, options) => {
      const titleStr = typeof title === "string" ? title : "Error";
      const descStr =
        typeof options?.description === "string" ? options.description : "";
      const combined = descStr ? `${titleStr}: ${descStr}` : titleStr;
      recordClientError({
        source: "toast",
        title: titleStr,
        message: descStr || titleStr,
      });

      const nextOptions = options?.actionProps
        ? options
        : {
            ...options,
            timeout: Math.max(options?.timeout ?? 8000, 8000),
            actionProps: {
              children: translate("reportIssueShort"),
              variant: "danger-soft" as const,
              onPress: () => {
                void reportIssueToGitHub({
                  source: "toast",
                  title: titleStr,
                  message: descStr || combined,
                });
              },
            },
          };
      return originalDanger(title, nextOptions);
    };
    (toast as { danger: typeof toast.danger }).danger = wrappedDanger;
  } catch {
    // Ignore if toast object is frozen in the runtime environment.
  }

  window.addEventListener("error", (event) => {
    const msg = event.error instanceof Error ? event.error.message : event.message;
    const stack = event.error instanceof Error ? event.error.stack : undefined;
    if (!msg) return;
    recordClientError({
      source: "window",
      title: "Unhandled Error",
      message: msg,
      stack,
    });
  });

  window.addEventListener("unhandledrejection", (event) => {
    const reason = event.reason;
    const msg =
      reason instanceof Error
        ? reason.message
        : typeof reason === "string"
          ? reason
          : String(reason ?? "Unhandled promise rejection");
    const stack = reason instanceof Error ? reason.stack : undefined;
    recordClientError({
      source: "rejection",
      title: "Unhandled Rejection",
      message: msg,
      stack,
    });
  });
}
