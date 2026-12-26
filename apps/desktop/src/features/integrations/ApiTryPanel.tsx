// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useRef, useState } from "react";
import { Alert, Button, Chip, Input, Label, TextArea, toast } from "@heroui/react";
import { Download, Send, Square } from "lucide-react";

import { type DictKey, useT } from "../../app/i18n";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { downloadEngineFile, formatBytes, getEngineBaseUrl } from "../../lib/api";
import { type ApiEndpointDoc, type DocContext, fillPath } from "./apiDocsData";

/** Large JSON answers and endless event streams would freeze the page if shown whole. */
const MAX_SHOWN_CHARS = 100_000;
const ENGINE_FILE = /^\/api\/v1\/(outputs|voices\/samples)\//;
const AUDIO_FILE = /\.(wav|mp3|m4a|m4b|flac|ogg|opus|aac)$/i;

interface TryResult {
  status: number;
  statusText: string;
  ms: number;
  bytes: number;
  text?: string;
  truncated?: boolean;
  blob?: { url: string; type: string };
  /** Engine files named at the top level of a JSON answer. */
  files: string[];
}

interface FieldDoc {
  name: string;
  hint: string;
  required: boolean;
}

function pathNames(path: string): string[] {
  return Array.from(path.matchAll(/\{(\w+)\}/g), (m) => m[1]);
}

function readJsonAnswer(raw: string, baseUrl: string): { text: string; files: string[] } {
  try {
    const data: unknown = JSON.parse(raw);
    const values = data && typeof data === "object" ? Object.values(data) : [];
    const files = values.filter(
      (v): v is string => typeof v === "string" && ENGINE_FILE.test(v),
    );
    return {
      text: JSON.stringify(data, null, 2),
      files: [...new Set(files)].map((path) => `${baseUrl}${path}`),
    };
  } catch {
    return { text: raw, files: [] };
  }
}

/** Web app only: the desktop shell cannot save the binary answers this panel downloads. */
export function ApiTryPanel({
  endpoint,
  ctx,
  serverMode,
  accessKey,
  onAccessKeyChange,
}: {
  endpoint: ApiEndpointDoc;
  ctx: DocContext;
  serverMode: boolean;
  accessKey: string;
  onAccessKeyChange: (key: string) => void;
}) {
  const { locale, t } = useT();
  const inPath = pathNames(endpoint.path);
  const example = endpoint.multipart?.(ctx);

  const [values, setValues] = useState<Record<string, string>>(() => ({
    ...endpoint.pathValues,
    ...Object.fromEntries(example?.fields ?? []),
  }));
  const [body, setBody] = useState(() =>
    endpoint.json ? JSON.stringify(endpoint.json(ctx), null, 2) : "",
  );
  const [file, setFile] = useState<File | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TryResult | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const blobUrl = result?.blob?.url;
  useEffect(() => {
    if (!blobUrl) return;
    return () => URL.revokeObjectURL(blobUrl);
  }, [blobUrl]);

  // JSON endpoints edit their parameters in the body, so only the path ones get an input.
  const fieldNames = new Set(inPath);
  if (!endpoint.json) {
    for (const p of endpoint.params ?? []) if (p.type !== "file") fieldNames.add(p.name);
    for (const [name] of example?.fields ?? []) fieldNames.add(name);
  }
  const fields: FieldDoc[] = Array.from(fieldNames, (name) => {
    const doc = endpoint.params?.find((p) => p.name === name);
    return {
      name,
      hint: (locale === "vi" ? doc?.descVi : doc?.descEn) ?? "",
      required: inPath.includes(name) || Boolean(doc?.required),
    };
  });

  // The web server signs /api/v1 requests with the browser session, but /v1 only takes a key.
  const keyRequired = serverMode && endpoint.path.startsWith("/v1/");

  const buildRequest = (): { path: string; init: RequestInit } | DictKey => {
    if (keyRequired && !accessKey.trim()) return "apiTryKeyRequired";
    if (fields.some((f) => f.required && !values[f.name]?.trim())) return "apiTryFieldRequired";
    if (example && !file) return "apiTryFileRequired";

    const headers: Record<string, string> = {};
    if (serverMode && accessKey.trim()) headers.Authorization = `Bearer ${accessKey.trim()}`;

    const path = fillPath(endpoint.path, (name) => encodeURIComponent(values[name].trim()));
    const filled = fields
      .filter((f) => !inPath.includes(f.name) && values[f.name]?.trim())
      .map((f): [string, string] => [f.name, values[f.name].trim()]);

    if (example && file) {
      const form = new FormData();
      form.append("file", file, file.name);
      for (const [name, value] of filled) form.append(name, value);
      return { path, init: { method: endpoint.method, headers, body: form } };
    }
    if (endpoint.json) {
      try {
        JSON.parse(body);
      } catch {
        return "apiTryInvalidJson";
      }
      headers["Content-Type"] = "application/json";
      return { path, init: { method: endpoint.method, headers, body } };
    }
    const query = new URLSearchParams(filled).toString();
    return {
      path: query ? `${path}?${query}` : path,
      init: { method: endpoint.method, headers },
    };
  };

  const send = async () => {
    const request = buildRequest();
    if (typeof request === "string") {
      setError(t(request));
      return;
    }
    const abort = new AbortController();
    abortRef.current = abort;
    setError(null);
    setResult(null);
    setRunning(true);
    const startedAt = performance.now();
    try {
      const baseUrl = await getEngineBaseUrl();
      const res = await fetch(`${baseUrl}${request.path}`, {
        ...request.init,
        signal: abort.signal,
      });
      const type = res.headers.get("Content-Type") ?? "";
      const answer = (bytes: number) => ({
        status: res.status,
        statusText: res.statusText,
        ms: performance.now() - startedAt,
        bytes,
        files: [] as string[],
      });

      if (type.includes("text/event-stream") && res.body) {
        const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
        let text = "";
        let received = 0;
        setResult({ ...answer(0), text });
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          received += value.length;
          text = (text + value).slice(-MAX_SHOWN_CHARS);
          setResult({ ...answer(received), text, truncated: received > text.length });
        }
        return;
      }

      const blob = await res.blob();
      if (abort.signal.aborted) return;
      if (type.includes("json") || type.startsWith("text/")) {
        const raw = await blob.text();
        const { text, files } = type.includes("json")
          ? readJsonAnswer(raw, baseUrl)
          : { text: raw, files: [] };
        setResult({
          ...answer(blob.size),
          text: text.slice(0, MAX_SHOWN_CHARS),
          truncated: text.length > MAX_SHOWN_CHARS,
          files,
        });
        return;
      }
      setResult({ ...answer(blob.size), blob: { url: URL.createObjectURL(blob), type } });
    } catch (err) {
      if (!abort.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (abortRef.current === abort) setRunning(false);
    }
  };

  const download = async (url: string, filename?: string) => {
    try {
      await downloadEngineFile(url, filename);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const downloadName = () => {
    const chosen = /"response_format"\s*:\s*"(\w+)"/.exec(body)?.[1];
    const stem = endpoint.binaryOut?.replace(/\.\w+$/, "") ?? "response";
    return `${stem}.${chosen ?? "mp3"}`;
  };

  return (
    <form
      className="space-y-3 rounded-lg border border-accent/40 bg-surface p-3.5"
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
    >
      <p className="text-xs text-muted">{t("apiTryHint")}</p>

      {serverMode && !endpoint.noAuth && (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor={`try-${endpoint.id}-key`} className="text-xs">
            {t("apiTryKeyLabel")}
            {keyRequired && " *"}
          </Label>
          <Input
            id={`try-${endpoint.id}-key`}
            variant="secondary"
            type="password"
            autoComplete="off"
            value={accessKey}
            onChange={(e) => onAccessKeyChange(e.target.value)}
            className="font-mono text-xs"
          />
        </div>
      )}

      {example && (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor={`try-${endpoint.id}-file`} className="font-mono text-xs">
            file *
          </Label>
          <input
            id={`try-${endpoint.id}-file`}
            type="file"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="text-xs text-muted file:mr-3 file:rounded-md file:border file:border-solid file:border-border file:bg-surface-secondary file:px-2.5 file:py-1.5 file:text-xs file:font-medium file:text-foreground"
          />
        </div>
      )}

      {fields.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2">
          {fields.map((f) => (
            <div key={f.name} className="flex min-w-0 flex-col gap-1.5">
              <Label htmlFor={`try-${endpoint.id}-${f.name}`} className="font-mono text-xs">
                {f.name}
                {f.required && " *"}
              </Label>
              <Input
                id={`try-${endpoint.id}-${f.name}`}
                variant="secondary"
                value={values[f.name] ?? ""}
                placeholder={f.hint}
                onChange={(e) => {
                  const { value } = e.target;
                  setValues((prev) => ({ ...prev, [f.name]: value }));
                }}
                className="text-xs"
              />
            </div>
          ))}
        </div>
      )}

      {endpoint.json && (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor={`try-${endpoint.id}-body`} className="text-xs">
            {t("apiTryBodyLabel")}
          </Label>
          <TextArea
            id={`try-${endpoint.id}-body`}
            fullWidth
            variant="secondary"
            spellCheck={false}
            rows={Math.min(14, body.split("\n").length + 1)}
            value={body}
            onChange={(e) => setBody(e.target.value)}
            className="font-mono text-xs leading-relaxed"
          />
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" size="sm" variant="primary" isPending={running}>
          <Send className="h-3.5 w-3.5" />
          {running ? t("apiTryRunning") : t("apiTrySendBtn")}
        </Button>
        {running && (
          <Button size="sm" variant="secondary" onPress={() => abortRef.current?.abort()}>
            <Square className="h-3.5 w-3.5" />
            {t("apiTryStopBtn")}
          </Button>
        )}
      </div>

      {error && (
        <Alert status="danger">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Description className="break-words">{error}</Alert.Description>
          </Alert.Content>
        </Alert>
      )}

      {result && (
        <div className="space-y-2.5 border-t border-separator pt-3" aria-live="polite">
          <div className="flex flex-wrap items-center gap-2 text-xs tabular-nums text-muted">
            <Chip size="sm" variant="soft" color={result.status < 400 ? "success" : "danger"}>
              {result.status} {result.statusText}
            </Chip>
            <span>{(result.ms / 1000).toFixed(2)}s</span>
            <span>{formatBytes(result.bytes)}</span>
            {result.blob && <span className="font-mono">{result.blob.type}</span>}
          </div>

          {result.blob?.type.startsWith("audio/") && (
            <audio controls src={result.blob.url} className="w-full" />
          )}
          {result.blob && (
            <Button
              size="sm"
              variant="secondary"
              onPress={() => result.blob && download(result.blob.url, downloadName())}
            >
              <Download className="h-3.5 w-3.5" />
              {t("apiTryDownloadBtn")}
            </Button>
          )}

          {result.files.map((url) =>
            AUDIO_FILE.test(url) ? (
              <AudioPlayerBar key={url} src={url} />
            ) : (
              <Button key={url} size="sm" variant="secondary" onPress={() => download(url)}>
                <Download className="h-3.5 w-3.5" />
                <span className="truncate">{decodeURIComponent(url.split("/").pop() ?? url)}</span>
              </Button>
            ),
          )}

          {result.text !== undefined && (
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-surface-secondary p-3.5 font-mono text-xs leading-relaxed text-foreground">
              <code>{result.text}</code>
            </pre>
          )}
          {result.truncated && <p className="text-xs text-muted">{t("apiTryTruncated")}</p>}
        </div>
      )}
    </form>
  );
}
