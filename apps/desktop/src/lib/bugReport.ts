// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { toast } from "@heroui/react";
import { create } from "zustand";

import { translate } from "../app/i18n";
import { getEngineBaseUrl, isTauriRuntime, openExternalUrl } from "./api";
import { APP_VERSION } from "./updateCheck";
import { copyText } from "./webCompat";

const GITHUB_ISSUES_NEW_URL = "https://github.com/nasa8x/voice-studio/issues/new";
export const TELEGRAM_SUPPORT_URL = "https://t.me/+cnKrptqQetg1NTY1";
const MAX_CLIENT_ERRORS = 15;
const DIAGNOSTICS_FETCH_TIMEOUT_MS = 2500;

export interface BugReportPayload {
  title: string;
  fullBody: string;
  labels: string[];
  url: string;
  fallbackUrl: string;
  truncatedForUrl: boolean;
  isWindows: boolean;
}

interface BugReportModalState {
  isOpen: boolean;
  loading: boolean;
  payload: BugReportPayload | null;
  requestSeq: number;
  open: (trigger?: ReportTriggerOptions) => void;
  close: () => void;
}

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
    low.includes("/hf/inspect") ||
    low.includes("hf api") ||
    low.includes("429 too many requests") ||
    low.includes("download") ||
    low.includes("huggingface")
  ) {
    return { category: "hf_download", labels: ["bug", "download"] };
  }
  if (
    low.includes("worker rpc error (load)") ||
    low.includes("during 'load'") ||
    low.includes("worker exited") ||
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
}): BugReportPayload {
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
  const sidecarPhase = desktop?.sidecar_phase || (backend ? "running" : "offline");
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

  const formatInstalledModels = (limit: number) =>
    (backend?.installed_models ?? [])
      .slice(0, limit)
      .map(
        (m) =>
          `- \`${m.hf_repo_id}\` (${m.driver_id}, ${m.task_type}, rev \`${(m.revision_sha || "").slice(0, 8)}\`)`,
      )
      .join("\n");
  const formatFailedJobs = (limit: number) =>
    (backend?.failed_jobs ?? [])
      .slice(0, limit)
      .map((j) => `- **${j.job_type}** (\`${j.id}\`): ${shortOneLine(j.error_message || "unknown", 280)}`)
      .join("\n");
  const formatClientErrs = (limit: number) =>
    recentErrors
      .slice(-limit)
      .reverse()
      .map(
        (e) =>
          `- \`${e.timestamp}\` [${e.source}/${e.category}]${e.endpoint ? ` \`${e.endpoint}\`` : ""}${e.status ? ` (HTTP ${e.status})` : ""}: ${shortOneLine(e.message, 260)}`,
      )
      .join("\n");

  const fullStackText = trigger?.stack
    ? sanitizeDiagnosticText(trigger.stack.slice(0, 1800))
    : recentErrors.find((e) => e.stack)?.stack || "";
  const fullLogTail = sanitizeDiagnosticText(
    backend?.engine_log_tail || desktop?.engine_log_tail || "",
  ).slice(-3500);

  const notice =
    "\n\n> _(Full logs & details were copied to your clipboard — press Ctrl/Cmd+V here to attach them.)_";

  const buildStructuredBody = (opts: {
    modelLimit: number;
    jobLimit: number;
    clientErrLimit: number;
    stackLen: number;
    logLen: number;
    includeNotice: boolean;
  }): string => {
    const installedList = formatInstalledModels(opts.modelLimit);
    const failedJobsMd = formatFailedJobs(opts.jobLimit);
    const clientErrsMd = formatClientErrs(opts.clientErrLimit);
    const stackSnippet = opts.stackLen > 0 ? fullStackText.slice(0, opts.stackLen) : "";
    const logSnippet = opts.logLen > 0 ? fullLogTail.slice(-opts.logLen) : "";

    const parts = [
      "### Error Summary",
      `- **Category:** \`${category}\``,
      `- **Message:** ${primaryErrorMsg}`,
      effectiveEndpoint
        ? `- **Endpoint:** \`${effectiveEndpoint}\`${effectiveStatus ? ` (HTTP ${effectiveStatus})` : ""}`
        : "",
      desktop?.sidecar_last_error ? `- **Sidecar Last Error:** ${desktop.sidecar_last_error}` : "",
      "",
      "### Environment",
      `- **App:** \`v${appVer}\` | **OS:** ${osName} (\`${arch}\`) | **Kernel:** \`${backend?.os_info?.kernel_version || "N/A"}\``,
      `- **Device:** \`${accels}\` (preferred: \`${backend?.hardware?.preferred_device || "N/A"}\`) | **VRAM:** ${vramLine}`,
      `- **RAM:** ${ramLine}`,
      `- **Runtimes:** \`${runtimes}\` | **Sidecar:** \`${sidecarPhase}\``,
      `- **Loaded:** ${loadedSlots}`,
      "",
      "### Installed Models",
      installedList || "_None or backend offline_",
      "",
      failedJobsMd ? `### Recent Failed Jobs\n${failedJobsMd}\n` : "",
      clientErrsMd ? `### Recent Client Errors\n${clientErrsMd}\n` : "",
      stackSnippet ? `### Stack Trace\n\`\`\`\n${stackSnippet}\n\`\`\`\n` : "",
      logSnippet ? `### Engine Log Tail (Sanitized)\n\`\`\`log\n${logSnippet}\n\`\`\`\n` : "",
      "### What were you doing when this happened?",
      "_(Optional: briefly describe the steps to reproduce)_",
    ].filter((line) => line !== "");

    return parts.join("\n") + (opts.includeNotice ? notice : "");
  };

  const fullBody = buildStructuredBody({
    modelLimit: 12,
    jobLimit: 5,
    clientErrLimit: 5,
    stackLen: fullStackText.length,
    logLen: fullLogTail.length,
    includeNotice: false,
  });

  const isWin = isWindowsHost(backend, desktop);
  const maxUrlLen = isWin ? 5800 : 6500;
  const fallbackMaxLen = 1900;
  const labelParam = labels.map((l) => encodeURIComponent(l)).join(",");

  const buildUrl = (bodyText: string) =>
    `${GITHUB_ISSUES_NEW_URL}?labels=${labelParam}&title=${encodeURIComponent(title)}&body=${encodeURIComponent(bodyText)}`;

  const modelBasenames = (backend?.installed_models ?? [])
    .slice(0, 4)
    .map((m) => (m.hf_repo_id || "").split("/").pop() || m.hf_repo_id)
    .filter(Boolean)
    .join(", ");
  const latestFailedJob = backend?.failed_jobs?.[0];
  const latestFailedText =
    latestFailedJob?.error_message &&
    shortOneLine(latestFailedJob.error_message, 120) !== shortOneLine(primaryErrorMsg, 120)
      ? `${latestFailedJob.job_type}: ${shortOneLine(latestFailedJob.error_message, 120)}`
      : null;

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
    `- Runtimes: \`${runtimes}\` | Sidecar: \`${sidecarPhase}\``,
    `- Loaded: ${loadedSlots}`,
    modelBasenames ? `- Models: ${modelBasenames}` : null,
    latestFailedText ? `- Failed: ${latestFailedText}` : null,
    notice,
  ]
    .filter((line): line is string => line !== null)
    .join("\n");

  let fallbackUrl = buildUrl(compactBody);
  if (fallbackUrl.length > fallbackMaxLen) {
    const tinyModels = modelBasenames ? ` | Models: ${modelBasenames}` : "";
    const tinyBody = `App v${appVer} | ${osName} (${arch})${tinyModels}\nError: ${shortOneLine(primaryErrorMsg, 220)}${notice}`;
    fallbackUrl = buildUrl(tinyBody);
  }

  let url = buildUrl(fullBody);
  let truncatedForUrl = false;
  if (url.length > maxUrlLen) {
    truncatedForUrl = true;
    const candidates: Array<{ stackLen: number; logLen: number }> = [
      { stackLen: 900, logLen: 1800 },
      { stackLen: 900, logLen: 1000 },
      { stackLen: 900, logLen: 500 },
      { stackLen: 900, logLen: 0 },
      { stackLen: 400, logLen: 0 },
      { stackLen: 0, logLen: 0 },
    ];
    let fitted: string | null = null;
    for (const c of candidates) {
      const candidateBody = buildStructuredBody({
        modelLimit: 8,
        jobLimit: 3,
        clientErrLimit: 3,
        stackLen: Math.min(c.stackLen, fullStackText.length),
        logLen: Math.min(c.logLen, fullLogTail.length),
        includeNotice: true,
      });
      const candidateUrl = buildUrl(candidateBody);
      if (candidateUrl.length <= maxUrlLen) {
        fitted = candidateUrl;
        break;
      }
    }
    url = fitted ?? fallbackUrl;
  }

  return { title, fullBody, labels, url, fallbackUrl, truncatedForUrl, isWindows: isWin };
}

export function buildGitHubUrlsForEditedBody(
  payload: BugReportPayload,
  editedBody: string,
): { url: string; fallbackUrl: string; truncatedForUrl: boolean } {
  if (editedBody === payload.fullBody) {
    return {
      url: payload.url,
      fallbackUrl: payload.fallbackUrl,
      truncatedForUrl: payload.truncatedForUrl,
    };
  }
  const maxUrlLen = payload.isWindows ? 5800 : 6500;
  const labelParam = payload.labels.map((l) => encodeURIComponent(l)).join(",");
  const buildUrl = (bodyText: string) =>
    `${GITHUB_ISSUES_NEW_URL}?labels=${labelParam}&title=${encodeURIComponent(payload.title)}&body=${encodeURIComponent(bodyText)}`;
  const notice =
    "\n\n> _(Full logs & details were copied to your clipboard — press Ctrl/Cmd+V here to attach them.)_";

  const fullUrl = buildUrl(editedBody);
  if (fullUrl.length <= maxUrlLen) {
    return { url: fullUrl, fallbackUrl: payload.fallbackUrl, truncatedForUrl: false };
  }

  let lo = 0;
  let hi = editedBody.length;
  let best = payload.fallbackUrl;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const candidate = buildUrl(editedBody.slice(0, mid) + notice);
    if (candidate.length <= maxUrlLen) {
      best = candidate;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return { url: best, fallbackUrl: payload.fallbackUrl, truncatedForUrl: true };
}

export async function collectBugReportPayload(
  trigger?: ReportTriggerOptions,
): Promise<BugReportPayload> {
  const [backend, desktop] = await Promise.all([
    fetchBackendDiagnostics(),
    fetchDesktopDiagnostics(),
  ]);
  const recentErrors = useDiagnosticsStore.getState().errors;
  return buildGitHubIssuePayload({
    backend,
    desktop,
    trigger,
    recentErrors,
  });
}

export const useBugReportModalStore = create<BugReportModalState>((set, get) => ({
  isOpen: false,
  loading: false,
  payload: null,
  requestSeq: 0,
  open: (trigger) => {
    const nextSeq = get().requestSeq + 1;
    set({ isOpen: true, loading: true, payload: null, requestSeq: nextSeq });
    void collectBugReportPayload(trigger)
      .then((payload) => {
        if (get().requestSeq === nextSeq) {
          set({ loading: false, payload });
        }
      })
      .catch((err) => {
        if (get().requestSeq !== nextSeq) return;
        const msg = err instanceof Error ? err.message : String(err);
        const fallbackPayload = buildGitHubIssuePayload({
          backend: null,
          desktop: null,
          trigger: trigger ?? { message: msg },
          recentErrors: useDiagnosticsStore.getState().errors,
        });
        set({ loading: false, payload: fallbackPayload });
      });
  },
  close: () => set({ isOpen: false, loading: false }),
}));

export function openBugReportModal(trigger?: ReportTriggerOptions): void {
  useBugReportModalStore.getState().open(trigger);
}

let rawToastDanger: typeof toast.danger | null = null;
let reportingInstalled = false;

export async function submitBugReportToGitHub(
  payload: BugReportPayload,
  editedBody?: string,
): Promise<void> {
  const finalBody = editedBody ?? payload.fullBody;
  const { url, fallbackUrl, truncatedForUrl } = buildGitHubUrlsForEditedBody(payload, finalBody);

  let copied = false;
  try {
    await copyText(finalBody);
    copied = true;
  } catch {
    copied = false;
  }

  try {
    let usedFallback = false;
    try {
      await openExternalUrl(url);
    } catch (openErr) {
      if (fallbackUrl !== url) {
        await openExternalUrl(fallbackUrl);
        usedFallback = true;
      } else {
        throw openErr;
      }
    }
    useDiagnosticsStore.getState().markReported();
    toast.success(
      (truncatedForUrl || usedFallback) && copied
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

export async function reportIssueToGitHub(trigger?: ReportTriggerOptions): Promise<void> {
  openBugReportModal(trigger);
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
                openBugReportModal({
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
