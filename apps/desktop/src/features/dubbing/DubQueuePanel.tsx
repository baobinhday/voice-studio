import { Button, Chip, Spinner } from "@heroui/react";
import { Archive, Download, FileText, FolderDown, RotateCcw, Trash2 } from "lucide-react";

import { useT } from "../../app/i18n";
import {
  type DubTimingReportItem,
  isTauriRuntime,
  type ProductionJobProgress,
  type SrtEntryItem,
} from "../../lib/api";

export interface LocalVideoFile {
  path: string;
  name: string;
  size: number;
}

export interface DubbingResult {
  audio_url: string;
  video_url?: string | null;
  is_video?: boolean;
  filename?: string;
  download_filename?: string;
  duration_sec: number;
  timing_report: DubTimingReportItem[];
}

export type DubQueueStatus = "idle" | "queued" | "running" | "done" | "error";

export interface DubQueueItem {
  id: string;
  name: string;
  rawSrtText: string;
  cues: SrtEntryItem[];
  video: LocalVideoFile | null;
  status: DubQueueStatus;
  error: string | null;
  result: DubbingResult | null;
  isSample?: boolean;
}

interface DubQueuePanelProps {
  items: DubQueueItem[];
  activeItemId: string;
  isQueueRunning: boolean;
  activeRunningItemId: string | null;
  dubProgress?: ProductionJobProgress;
  isBundlingZip: boolean;
  isSavingFolder: boolean;
  onSelectItem: (id: string) => void;
  onDownloadItem: (item: DubQueueItem) => void;
  onRetryItem: (itemId: string) => void;
  onRemoveItem: (itemId: string) => void;
  onDownloadAllZip: () => void;
  onSaveAllToFolder: () => void;
  onClearQueue: () => void;
}

function formatDurationShort(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0s";
  const mins = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  if (mins > 0) return `${mins}m ${rem}s`;
  return `${sec.toFixed(1)}s`;
}

export function DubQueuePanel({
  items,
  activeItemId,
  isQueueRunning,
  activeRunningItemId,
  dubProgress,
  isBundlingZip,
  isSavingFolder,
  onSelectItem,
  onDownloadItem,
  onRetryItem,
  onRemoveItem,
  onDownloadAllZip,
  onSaveAllToFolder,
  onClearQueue,
}: DubQueuePanelProps) {
  const { t } = useT();

  const doneCount = items.filter((item) => item.status === "done" && item.result).length;
  const errorCount = items.filter((item) => item.status === "error").length;

  return (
    <div className="rounded-xl border border-separator bg-surface-secondary/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-separator px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-foreground">
            {t("dubQueueTitle")} ({doneCount}/{items.length})
          </span>
          {errorCount > 0 && (
            <Chip size="sm" variant="soft" color="danger">
              {errorCount} {t("dubQueueStatusError")}
            </Chip>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {doneCount > 0 && (
            <>
              <Button
                size="sm"
                variant="secondary"
                isPending={isBundlingZip}
                onPress={onDownloadAllZip}
              >
                {isBundlingZip ? (
                  <Spinner color="current" size="sm" />
                ) : (
                  <Archive className="h-3.5 w-3.5" />
                )}
                {t("dubQueueDownloadZipBtn").replace("{count}", String(doneCount))}
              </Button>

              {isTauriRuntime() && (
                <Button
                  size="sm"
                  variant="primary"
                  isPending={isSavingFolder}
                  onPress={onSaveAllToFolder}
                >
                  {isSavingFolder ? (
                    <Spinner color="current" size="sm" />
                  ) : (
                    <FolderDown className="h-3.5 w-3.5" />
                  )}
                  {t("dubQueueSaveFolderBtn").replace("{count}", String(doneCount))}
                </Button>
              )}
            </>
          )}

          <Button
            size="sm"
            variant="ghost"
            isDisabled={isQueueRunning}
            onPress={onClearQueue}
            className="text-muted hover:text-danger"
          >
            <Trash2 className="h-3.5 w-3.5" />
            {t("dubQueueClearBtn")}
          </Button>
        </div>
      </div>

      <div className="max-h-56 divide-y divide-separator overflow-y-auto p-1.5">
        {items.map((item, idx) => {
          const isActive = item.id === activeItemId;
          const isRunning = item.status === "running";
          const isQueued = item.status === "queued";
          const isDone = item.status === "done" && Boolean(item.result);
          const isError = item.status === "error";

          const runningDetail =
            isRunning &&
            activeRunningItemId === item.id &&
            dubProgress?.totalChunks &&
            dubProgress.totalChunks > 0
              ? `${dubProgress.chunk ?? 0}/${dubProgress.totalChunks}`
              : null;

          return (
            <div
              key={item.id}
              className={`flex items-center gap-2 rounded-lg px-2.5 py-2 transition-colors ${
                isActive ? "bg-accent/10" : "hover:bg-surface-secondary"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectItem(item.id)}
                className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 text-left outline-none"
              >
                <span className="w-5 shrink-0 font-mono text-[11px] font-semibold text-muted tabular-nums">
                  #{idx + 1}
                </span>
                <FileText
                  className={`h-4 w-4 shrink-0 ${isActive ? "text-accent" : "text-muted"}`}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span
                      className={`truncate text-xs ${
                        isActive ? "font-semibold text-accent" : "font-medium text-foreground"
                      }`}
                    >
                      {item.name}
                    </span>
                    <span className="shrink-0 text-[11px] text-muted tabular-nums">
                      ({item.cues.length})
                    </span>
                  </div>
                  {isError && item.error && (
                    <p className="truncate text-[11px] text-danger">{item.error}</p>
                  )}
                </div>
              </button>

              <div className="flex shrink-0 items-center gap-1.5">
                {isRunning ? (
                  <Chip size="sm" variant="soft" color="accent">
                    <span className="inline-flex items-center gap-1">
                      <Spinner size="sm" className="h-3 w-3" />
                      {runningDetail
                        ? `${t("dubQueueStatusRunning")} ${runningDetail}`
                        : t("dubQueueStatusRunning")}
                    </span>
                  </Chip>
                ) : isQueued ? (
                  <Chip size="sm" variant="soft" color="default">
                    {t("dubQueueStatusQueued")}
                  </Chip>
                ) : isDone && item.result ? (
                  <Chip size="sm" variant="soft" color="success">
                    {t("dubQueueStatusDone")} · {formatDurationShort(item.result.duration_sec)}
                  </Chip>
                ) : isError ? (
                  <Chip size="sm" variant="soft" color="danger">
                    {t("dubQueueStatusError")}
                  </Chip>
                ) : (
                  <Chip size="sm" variant="soft" color="default">
                    {t("dubQueueStatusIdle")}
                  </Chip>
                )}

                {isDone && (
                  <Button
                    isIconOnly
                    size="sm"
                    variant="ghost"
                    aria-label={t("downloadAudio")}
                    onPress={() => onDownloadItem(item)}
                    className="h-7 w-7 min-w-7 text-accent"
                  >
                    <Download className="h-3.5 w-3.5" />
                  </Button>
                )}

                {(isDone || isError) && (
                  <Button
                    isIconOnly
                    size="sm"
                    variant="ghost"
                    aria-label={t("dubQueueRetryBtn")}
                    isDisabled={isQueueRunning}
                    onPress={() => onRetryItem(item.id)}
                    className="h-7 w-7 min-w-7 text-muted hover:text-foreground"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                  </Button>
                )}

                <Button
                  isIconOnly
                  size="sm"
                  variant="ghost"
                  aria-label={t("deleteBtn")}
                  isDisabled={isRunning}
                  onPress={() => onRemoveItem(item.id)}
                  className="h-7 w-7 min-w-7 text-muted hover:text-danger"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
