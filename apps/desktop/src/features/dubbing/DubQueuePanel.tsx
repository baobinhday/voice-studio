// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { type ReactNode } from "react";
import { Button, Chip, ListBox, Select, Spinner } from "@heroui/react";
import {
  Archive,
  ChevronRight,
  Download,
  FileText,
  Film,
  FolderDown,
  RotateCcw,
  Trash2,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { VoiceProfilePicker } from "../../components/voice/VoiceProfilePicker";
import {
  type DubTimingReportItem,
  type InstalledModel,
  isTauriRuntime,
  type ModelPresetVoice,
  type ProductionJobProgress,
  type SrtEntryItem,
  type VoiceProfile,
} from "../../lib/api";

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

/** Source video: a local `path` picked in the desktop app, or an `uploadId` from the browser. */
export interface LocalVideoFile {
  path?: string;
  uploadId?: string;
  name: string;
  size: number;
}

export interface DubbingResult {
  session_id?: string;
  revision?: number;
  audio_url: string;
  video_url?: string | null;
  is_video?: boolean;
  filename?: string;
  download_filename?: string;
  folder_name?: string;
  package_zip_filename?: string;
  package_zip_url?: string;
  package_download_filename?: string;
  cues_count?: number;
  duration_sec: number;
  timing_report: DubTimingReportItem[];
  skipped_cues_count?: number;
  failed_cues?: Array<{ index: number; error: string }>;
}

export type DubQueueStatus = "idle" | "queued" | "running" | "done" | "error";

export interface DubQueueItem {
  id: string;
  name: string;
  rawSrtText: string;
  cues: SrtEntryItem[];
  video: LocalVideoFile | null;
  modelId: string | null;
  voiceId: string | null;
  status: DubQueueStatus;
  error: string | null;
  result: DubbingResult | null;
  isSample?: boolean;
}

interface DubQueuePanelProps {
  items: DubQueueItem[];
  expandedItemId: string | null;
  isQueueRunning: boolean;
  activeRunningItemId: string | null;
  dubProgress?: ProductionJobProgress;
  isBundlingZip: boolean;
  isSavingFolder: boolean;
  ttsModels: InstalledModel[];
  defaultModelId: string;
  inheritModelLabel: string;
  savedVoices: VoiceProfile[];
  getItemPresetVoices: (item: DubQueueItem) => ModelPresetVoice[];
  getItemInheritedVoiceId: (item: DubQueueItem) => string;
  getItemInheritVoiceLabel: (item: DubQueueItem) => string;
  allowItemInheritVoice?: (item: DubQueueItem) => boolean;
  isItemMissingVoice?: (item: DubQueueItem) => boolean;
  onChangeItemModel: (itemId: string, modelId: string | null) => void;
  onChangeItemVoice: (itemId: string, voiceId: string | null) => void;
  onToggleExpand: (id: string) => void;
  renderExpandedContent: (item: DubQueueItem) => ReactNode;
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
  expandedItemId,
  isQueueRunning,
  activeRunningItemId,
  dubProgress,
  isBundlingZip,
  isSavingFolder,
  ttsModels,
  defaultModelId,
  inheritModelLabel,
  savedVoices,
  getItemPresetVoices,
  getItemInheritedVoiceId,
  getItemInheritVoiceLabel,
  allowItemInheritVoice,
  isItemMissingVoice,
  onChangeItemModel,
  onChangeItemVoice,
  onToggleExpand,
  renderExpandedContent,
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
    <div className="space-y-3">
      {/* Queue Summary & Batch Export Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-separator bg-surface-secondary/50 px-3.5 py-2.5">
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

      {/* Single-Open Accordion SRT Cards */}
      <div className="space-y-2.5">
        {items.map((item, idx) => {
          const isExpanded = item.id === expandedItemId;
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
              className={`overflow-hidden rounded-xl border transition-colors ${
                isExpanded
                  ? "border-accent/55 bg-surface shadow-xs"
                  : "border-separator bg-surface hover:border-field-border-hover"
              }`}
            >
              <div
                className={`flex flex-wrap items-center gap-2 px-3 py-2.5 ${
                  isExpanded ? "bg-accent/[0.04]" : ""
                }`}
              >
                <button
                  type="button"
                  aria-expanded={isExpanded}
                  onClick={() => onToggleExpand(item.id)}
                  className="flex min-w-48 flex-1 cursor-pointer items-center gap-2 text-left outline-none"
                >
                  <ChevronRight
                    className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
                      isExpanded ? "rotate-90 text-accent" : ""
                    }`}
                  />
                  <Chip
                    size="sm"
                    variant="soft"
                    color={isExpanded ? "accent" : "default"}
                    className="shrink-0 font-mono"
                  >
                    #{idx + 1}
                  </Chip>
                  <FileText
                    className={`h-4 w-4 shrink-0 ${isExpanded ? "text-accent" : "text-muted"}`}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`truncate text-sm ${
                          isExpanded ? "font-semibold text-accent" : "font-medium text-foreground"
                        }`}
                      >
                        {item.name}
                      </span>
                      <span className="shrink-0 text-xs text-muted tabular-nums">
                        ({item.cues.length})
                      </span>
                      {item.video && (
                        <Chip size="sm" variant="soft" color="accent">
                          <span className="inline-flex items-center gap-1">
                            <Film className="h-3 w-3" />
                            {item.video.name}
                          </span>
                        </Chip>
                      )}
                    </div>
                    {isError && item.error && (
                      <p className="truncate text-[11px] text-danger">{item.error}</p>
                    )}
                  </div>
                </button>

                <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                  <Select
                    className="w-40"
                    variant="secondary"
                    aria-label={t("selectModel")}
                    isDisabled={ttsModels.length === 0}
                    value={item.modelId ?? "__inherit__"}
                    onChange={(val) =>
                      onChangeItemModel(item.id, val === "__inherit__" || !val ? null : String(val))
                    }
                  >
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        <ListBox.Item id="__inherit__" textValue={inheritModelLabel}>
                          {inheritModelLabel}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                        {ttsModels.map((m) => {
                          const shortName = shortRepoName(m.hf_repo_id);
                          return (
                            <ListBox.Item key={m.id} id={m.id} textValue={shortName}>
                              <div className="flex items-center gap-1.5">
                                <span>{shortName}</span>
                                {m.native_supported && (
                                  <Chip size="sm" variant="soft" color="success" className="h-4 px-1.5 text-[10px]">
                                    {t("modelsNativeBadge")}
                                  </Chip>
                                )}
                              </div>
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          );
                        })}
                      </ListBox>
                    </Select.Popover>
                  </Select>

                  <VoiceProfilePicker
                    variant="compact"
                    surface="secondary"
                    className="w-44"
                    label={t("selectVoice")}
                    value={item.voiceId ?? "__inherit__"}
                    defaultOptionValue="__inherit__"
                    defaultOptionLabel={getItemInheritVoiceLabel(item)}
                    inheritedVoiceValue={getItemInheritedVoiceId(item)}
                    allowDefaultOption={allowItemInheritVoice ? allowItemInheritVoice(item) : true}
                    onChange={(val) =>
                      onChangeItemVoice(item.id, val === "__inherit__" || !val ? null : val)
                    }
                    modelId={item.modelId || defaultModelId}
                    presetVoices={getItemPresetVoices(item)}
                    savedVoices={savedVoices}
                  />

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
                      aria-label={t("dubDownloadPackageZipBtn")}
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
                      isDisabled={isQueueRunning || Boolean(isItemMissingVoice?.(item))}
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

              {isExpanded && (
                <div className="space-y-3 border-t border-separator bg-surface-secondary/25 p-3.5">
                  {renderExpandedContent(item)}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
