// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Autocomplete,
  Button,
  Card,
  Checkbox,
  Chip,
  Disclosure,
  Input,
  Label,
  ListBox,
  Modal,
  ProgressBar,
  SearchField,
  Select,
  Spinner,
  Tabs,
  Tooltip,
  toast,
} from "@heroui/react";
import {
  ArrowLeft,
  ArrowUpCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  Globe,
  HardDrive,
  LayoutGrid,
  List,
  Lock,
  Pause,
  Play,
  Plug,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  X,
  Zap,
} from "lucide-react";

import { type Locale, useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { BundleInstallModal } from "../../components/BundleInstallModal";
import { CopyableId } from "../../components/CopyableId";
import {
  MemoryGuardConfirmModal,
  formatMemoryGuardDescription,
} from "../../components/MemoryGuardAlert";
import {
  apiFetch,
  formatBytes,
  openExternalUrl,
  type AdapterInfo,
  type CatalogModelItem,
  type CatalogTaskFilter,
  type CompatibilityReasonCode,
  type CompatibilityTier,
  type DownloadProgressItem,
  type HardwareSummary,
  type HFInspectResult,
  type HFSearchItem,
  type InstalledModel,
  type ModelTaskType,
  type ModelUpdateItem,
  type SystemStatus,
  cancelHfDownload,
  fetchHfBundles,
  fetchModelUpdates,
  pauseHfDownload,
  rescanLocalHfCache,
  resumeHfDownload,
  updateInstalledModel,
  useDownloadStore,
  useModelLoadStore,
  useServerMode,
} from "../../lib/api";
import { type MemoryRiskAssessment, assessMemoryRisk } from "../../lib/memoryGuard";
import {
  type DiskSpaceAssessment,
  assessDiskSpace,
  formatDiskGuardMessage,
} from "../../lib/diskGuard";
import { InstalledModelDetail } from "./InstalledModelDetail";
import { capLabelKey, formatCatalogLang, taskLabelKey } from "./modelLabels";

/** Model details and per-model default voices are part of the web app only. */
const HAS_MODEL_DETAILS = import.meta.env.VITE_WEB_APP === "true";

interface CatalogResponse {
  hardware: HardwareSummary;
  items: CatalogModelItem[];
}

interface SearchResponse {
  items: HFSearchItem[];
  filtered_out_count: number;
  hardware?: HardwareSummary;
}

interface ModalTarget {
  repoId: string;
  displayName?: string;
  description?: string;
}

const DIRECT_REPO_REGEX =
  /^(?:https?:\/\/huggingface\.co\/[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+(?:\/.*)?|[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)$/i;

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

function formatDownloadMetrics(dl: DownloadProgressItem): string {
  const parts: string[] = [];
  const done = dl.downloaded_bytes ?? 0;
  const total = dl.total_bytes ?? 0;
  if (total > 0) {
    parts.push(`${formatBytes(done)} / ${formatBytes(total)}`);
  } else if (done > 0) {
    parts.push(formatBytes(done));
  }
  const speed = dl.speed_bytes_per_sec ?? 0;
  if (speed > 0) {
    parts.push(`${formatBytes(speed)}/s`);
  }
  return parts.join(" · ");
}

function repoOwner(repoId: string): string {
  const parts = repoId.split("/");
  return parts.length > 1 ? parts[0] : repoId;
}

function formatCompactCount(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return String(count);
}

function compatChipColor(tier: CompatibilityTier): "success" | "warning" | "danger" | "default" {
  if (tier === "optimal" || tier === "compatible") return "success";
  if (tier === "heavy") return "warning";
  return "danger";
}

function compatLabelKey(tier: CompatibilityTier) {
  switch (tier) {
    case "optimal":
      return "compatOptimal" as const;
    case "compatible":
      return "compatCompatible" as const;
    case "heavy":
      return "compatHeavy" as const;
    default:
      return "compatIncompatible" as const;
  }
}

function compatReasonKey(code: CompatibilityReasonCode) {
  switch (code) {
    case "mlx_apple_silicon":
      return "compatReasonMlx" as const;
    case "gpu_accelerated":
      return "compatReasonGpu" as const;
    case "gguf_fast_cpu":
      return "compatReasonCpuFast" as const;
    case "heavy_ram":
      return "compatReasonHeavyRam" as const;
    case "requires_apple_silicon":
      return "compatReasonRequiresMac" as const;
    case "requires_cuda_gpu":
      return "compatReasonRequiresCuda" as const;
    case "unsupported_os":
      return "compatReasonUnsupportedOs" as const;
    case "non_audio_task":
      return "compatReasonNonAudio" as const;
    case "unsupported_format":
      return "compatReasonUnsupportedFormat" as const;
    default:
      return null;
  }
}

type CatalogSortOption = "recommended" | "native" | "emotions" | "downloads" | "usage" | "ram";

function tierSortRank(tier: string): number {
  if (tier === "optimal") return 0;
  if (tier === "compatible") return 1;
  if (tier === "heavy") return 2;
  return 3;
}

type CatalogLanguageFilter = string;

interface LanguageOption {
  id: string;
  label: string;
  search: string;
}

const CATALOG_LANGUAGE_OPTIONS: ReadonlyArray<LanguageOption> = [
  { id: "VI", label: "Tiếng Việt (VI)", search: "vietnamese tieng viet vi" },
  { id: "EN", label: "English (EN)", search: "english tieng anh en" },
  { id: "ZH", label: "中文 (ZH)", search: "chinese mandarin tieng trung zh" },
  { id: "JA", label: "日本語 (JA)", search: "japanese tieng nhat ja" },
  { id: "KO", label: "한국어 (KO)", search: "korean tieng han ko" },
  { id: "ES", label: "Español (ES)", search: "spanish tieng tay ban nha es" },
  { id: "FR", label: "Français (FR)", search: "french tieng phap fr" },
  { id: "DE", label: "Deutsch (DE)", search: "german tieng duc de" },
  { id: "IT", label: "Italiano (IT)", search: "italian tieng y it" },
  { id: "PT", label: "Português (PT)", search: "portuguese tieng bo dao nha pt" },
  { id: "RU", label: "Русский (RU)", search: "russian tieng nga ru" },
  { id: "AR", label: "العربية (AR)", search: "arabic tieng a rap ar" },
  { id: "HI", label: "हिन्दी (HI)", search: "hindi tieng an do hi" },
  { id: "TH", label: "ไทย (TH)", search: "thai tieng thai th" },
  { id: "ID", label: "Bahasa Indonesia (ID)", search: "indonesian tieng indonesia id" },
  { id: "NL", label: "Nederlands (NL)", search: "dutch tieng ha lan nl" },
  { id: "PL", label: "Polski (PL)", search: "polish tieng ba lan pl" },
  { id: "TR", label: "Türkçe (TR)", search: "turkish tieng tho nhi ky tr" },
  { id: "SV", label: "Svenska (SV)", search: "swedish tieng thuy dien sv" },
  { id: "UK", label: "Українська (UK)", search: "ukrainian tieng ukraina uk" },
  { id: "MS", label: "Bahasa Melayu (MS)", search: "malay tieng ma lai ms" },
  { id: "CS", label: "Čeština (CS)", search: "czech tieng sec cs" },
  { id: "EL", label: "Ελληνικά (EL)", search: "greek tieng hy lap el" },
  { id: "HE", label: "עברית (HE)", search: "hebrew tieng do thai he" },
  { id: "TL", label: "Tagalog (TL)", search: "tagalog filipino tieng philippines tl" },
  { id: "YUE", label: "廣東話 (YUE)", search: "cantonese quang dong yue" },
  { id: "KM", label: "ភាសាខ្មែរ (KM)", search: "khmer cambodian tieng campuchia km" },
  { id: "LO", label: "ພາສາລາວ (LO)", search: "lao tieng lao lo" },
  { id: "MY", label: "မြန်မာ (MY)", search: "burmese myanmar tieng mien dien my" },
  { id: "BN", label: "বাংলা (BN)", search: "bengali tieng bengal bn" },
  { id: "TA", label: "தமிழ் (TA)", search: "tamil tieng tamil ta" },
  { id: "UR", label: "اردو (UR)", search: "urdu tieng urdu ur" },
  { id: "FA", label: "فارسی (FA)", search: "persian farsi tieng ba tu fa" },
  { id: "FI", label: "Suomi (FI)", search: "finnish tieng phan lan fi" },
  { id: "DA", label: "Dansk (DA)", search: "danish tieng dan mach da" },
  { id: "NO", label: "Norsk (NO)", search: "norwegian tieng na uy no" },
  { id: "RO", label: "Română (RO)", search: "romanian tieng rumani ro" },
  { id: "HU", label: "Magyar (HU)", search: "hungarian tieng hungary hu" },
  { id: "BG", label: "Български (BG)", search: "bulgarian tieng bulgaria bg" },
  { id: "HR", label: "Hrvatski (HR)", search: "croatian tieng croatia hr" },
  { id: "SK", label: "Slovenčina (SK)", search: "slovak tieng slovakia sk" },
];

const VOX30_LANGS = new Set([
  "AR", "CS", "DA", "DE", "EL", "EN", "ES", "FA", "FI", "FR",
  "HE", "HI", "HR", "HU", "ID", "IT", "JA", "KO", "MS", "NL",
  "NO", "PL", "PT", "RO", "RU", "SK", "SV", "TH", "TR", "UK",
  "VI", "ZH",
]);

const XTTS17_LANGS = new Set([
  "AR", "CS", "DE", "EN", "ES", "FR", "HI", "HU", "IT", "JA",
  "KO", "NL", "PL", "PT", "RU", "TR", "ZH",
]);

const SUPERTONIC31_LANGS = new Set([
  "AR", "BG", "CS", "DA", "DE", "EL", "EN", "ES", "ET", "FI",
  "FR", "HI", "HR", "HU", "ID", "IT", "JA", "KO", "LT", "LV",
  "NL", "PL", "PT", "RO", "RU", "SK", "SL", "SV", "TR", "UK", "VI",
]);

const AUDIO8_23_LANGS = new Set([
  "AR", "DE", "EN", "ES", "FI", "FR", "HI", "ID", "IT", "JA",
  "KO", "MS", "NL", "NO", "PL", "PT", "RU", "SV", "TH", "TR",
  "VI", "YUE", "ZH",
]);

function normalizeSearchText(input: string): string {
  return input
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[đĐ]/g, "d")
    .toLowerCase()
    .trim();
}

type ModelsViewMode = "grid" | "list";
const VIEW_MODE_STORAGE_KEY = "vs_models_view_mode";

function readSavedViewMode(): ModelsViewMode {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return window.localStorage.getItem(VIEW_MODE_STORAGE_KEY) === "list" ? "list" : "grid";
    }
  } catch {
    // Ignore storage access failures in restricted environments.
  }
  return "grid";
}

function GitHubIcon({ className = "h-3.5 w-3.5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      className={className}
      aria-hidden="true"
    >
      <path d="M12 .5C5.37.5 0 5.87 0 12.5c0 5.31 3.44 9.8 8.21 11.39.6.11.82-.26.82-.58v-2.04c-3.34.73-4.04-1.61-4.04-1.61-.55-1.39-1.33-1.76-1.33-1.76-1.09-.74.08-.73.08-.73 1.2.09 1.84 1.24 1.84 1.24 1.07 1.83 2.81 1.3 3.49 1 .11-.78.42-1.3.76-1.6-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.12-.3-.54-1.52.12-3.18 0 0 1.01-.32 3.3 1.23a11.5 11.5 0 0 1 6.01 0c2.29-1.55 3.3-1.23 3.3-1.23.66 1.66.24 2.88.12 3.18.77.84 1.24 1.91 1.24 3.22 0 4.61-2.81 5.63-5.48 5.92.43.37.81 1.1.81 2.22v3.29c0 .32.22.7.82.58C20.57 22.3 24 17.81 24 12.5 24 5.87 18.63.5 12 .5Z" />
    </svg>
  );
}

function HuggingFaceIcon({ className = "h-3.5 w-3.5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="9.5" />
      <path d="M8.5 10.2v.6M15.5 10.2v.6" strokeWidth="2.1" />
      <path d="M8.5 14.3a4.3 4.3 0 0 0 7 0" />
    </svg>
  );
}

/** Models whose files live in another repository, see `hf_source_repo` in the engine. */
const HF_SOURCE_REPOS: Record<string, string> = {
  "pnnbao-ump/VieNeu-TTS-v3-Turbo-q8-gguf": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
};

function ModelExternalLinks({
  repoId,
  githubUrl,
}: {
  repoId: string;
  githubUrl?: string | null;
}) {
  const { t } = useT();
  const hfUrl = `https://huggingface.co/${HF_SOURCE_REPOS[repoId] ?? repoId}`;

  const handleOpen = (url: string) => {
    openExternalUrl(url).catch((err) => {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    });
  };

  return (
    <div className="inline-flex shrink-0 items-center gap-1">
      <Tooltip delay={150}>
        <button
          type="button"
          aria-label={t("modelsOpenHuggingFace")}
          onClick={(e) => {
            e.stopPropagation();
            handleOpen(hfUrl);
          }}
          className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-transparent text-muted transition-colors hover:border-separator hover:bg-surface-secondary hover:text-foreground"
        >
          <HuggingFaceIcon className="h-3.5 w-3.5" />
        </button>
        <Tooltip.Content placement="top">
          <p>
            {t("modelsOpenHuggingFace")} · <span className="font-mono text-[11px]">{repoId}</span>
          </p>
        </Tooltip.Content>
      </Tooltip>

      {githubUrl && (
        <Tooltip delay={150}>
          <button
            type="button"
            aria-label={t("modelsOpenGitHub")}
            onClick={(e) => {
              e.stopPropagation();
              handleOpen(githubUrl);
            }}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-transparent text-muted transition-colors hover:border-separator hover:bg-surface-secondary hover:text-foreground"
          >
            <GitHubIcon className="h-3.5 w-3.5" />
          </button>
          <Tooltip.Content placement="top">
            <p>{t("modelsOpenGitHub")}</p>
          </Tooltip.Content>
        </Tooltip>
      )}
    </div>
  );
}

function matchesCatalogLanguage(languages: string[], filter: CatalogLanguageFilter): boolean {
  if (filter === "all") return true;
  const target = filter.toUpperCase();
  if (target === "INSTRUMENTAL") {
    return languages.some((raw) => raw.trim().toUpperCase() === "INSTRUMENTAL");
  }
  if (target === "MULTILINGUAL") {
    return languages.some((raw) => {
      const upper = raw.trim().toUpperCase();
      return upper === "MULTILINGUAL" || upper.includes("LANGUAGES");
    });
  }
  return languages.some((raw) => {
    const upper = raw.trim().toUpperCase();
    return (
      upper === target ||
      upper.startsWith(`${target} (`) ||
      upper === "MULTILINGUAL" ||
      upper.includes("600+ LANGUAGES") ||
      upper.includes("80+ LANGUAGES") ||
      upper.includes("50+ LANGUAGES") ||
      (upper.includes("31 LANGUAGES") && SUPERTONIC31_LANGS.has(target)) ||
      (upper.includes("30 LANGUAGES") && VOX30_LANGS.has(target)) ||
      (upper.includes("23 LANGUAGES") && AUDIO8_23_LANGS.has(target)) ||
      (upper.includes("18 LANGUAGES") && (XTTS17_LANGS.has(target) || target === "VI")) ||
      (upper.includes("17 LANGUAGES") && XTTS17_LANGS.has(target))
    );
  });
}

type ModelFilterOption = "all" | CatalogTaskFilter;

function matchesTaskFilter(taskType: string, filter: ModelFilterOption): boolean {
  if (filter === "all") return true;
  if (filter === "music_suite") {
    return taskType === "music" || taskType === "stem" || taskType === "svc";
  }
  return taskType === filter;
}

interface CatalogFamilySection {
  id: string;
  label: string | null;
  items: CatalogModelItem[];
}

function searchWords(text: string): string[] {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
}

/** Match when every word of the query appears in the model's name, id, or family. */
function matchesCatalogSearch(item: CatalogModelItem, query: string): boolean {
  const words = searchWords(query);
  const haystack = searchWords(
    [item.name, item.repo_id, item.model_family_label ?? "", ...(item.aliases ?? [])].join(" "),
  ).join(" ");
  return words.length > 0 && words.every((word) => haystack.includes(word));
}

function groupCatalogByFamily(
  items: CatalogModelItem[],
  otherLabel: string,
): CatalogFamilySection[] {
  const buckets = new Map<string, { label: string; items: CatalogModelItem[] }>();
  for (const item of items) {
    const familyId = item.model_family || item.recommended_driver || item.repo_id;
    const label = item.model_family_label || item.name;
    const existing = buckets.get(familyId);
    if (existing) {
      existing.items.push(item);
    } else {
      buckets.set(familyId, { label, items: [item] });
    }
  }
  const multiGroups: CatalogFamilySection[] = [];
  const standaloneItems: CatalogModelItem[] = [];
  for (const [id, bucket] of buckets.entries()) {
    if (bucket.items.length >= 2) {
      multiGroups.push({ id, label: bucket.label, items: bucket.items });
    } else {
      standaloneItems.push(bucket.items[0]);
    }
  }
  if (multiGroups.length === 0) {
    return [{ id: "__flat__", label: null, items: standaloneItems }];
  }
  return [
    ...multiGroups,
    ...(standaloneItems.length > 0
      ? [{ id: "__standalone__", label: otherLabel, items: standaloneItems }]
      : []),
  ];
}

interface AdapterFamilyGroup {
  id: string;
  label: string;
  items: AdapterInfo[];
}

function resolveAdapterFamily(ad: AdapterInfo): {
  id: string;
  label: string;
  variantLabel: string;
} {
  switch (ad.id) {
    case "chatterbox":
      return { id: "chatterbox", label: "ResembleAI Chatterbox", variantLabel: "Standard / Turbo" };
    case "chatterbox-onnx":
      return { id: "chatterbox", label: "ResembleAI Chatterbox", variantLabel: "Turbo (ONNX)" };
    case "chatterbox-flash":
      return { id: "chatterbox", label: "ResembleAI Chatterbox", variantLabel: "Flash" };
    case "moss-tts":
      return { id: "moss-tts", label: "OpenMOSS MOSS-TTS", variantLabel: "Local v1.5" };
    case "moss-tts-nano":
      return { id: "moss-tts", label: "OpenMOSS MOSS-TTS", variantLabel: "Nano (100M)" };
    case "vibevoice-tts":
      return { id: "vibevoice", label: "Microsoft VibeVoice", variantLabel: "Realtime 0.5B" };
    case "vibevoice-asr":
      return { id: "vibevoice", label: "Microsoft VibeVoice", variantLabel: "ASR 7B" };
    case "dia":
      return { id: "dia", label: "Nari Labs Dia", variantLabel: "Dia 1.6B" };
    case "dia2":
      return { id: "dia", label: "Nari Labs Dia", variantLabel: "Dia2" };
    default:
      return { id: ad.id, label: ad.name, variantLabel: ad.name };
  }
}

function groupAdaptersByFamily(items: AdapterInfo[]): AdapterFamilyGroup[] {
  const buckets = new Map<string, AdapterFamilyGroup>();
  for (const ad of items) {
    const family = resolveAdapterFamily(ad);
    const existing = buckets.get(family.id);
    if (existing) {
      existing.items.push(ad);
    } else {
      buckets.set(family.id, { id: family.id, label: family.label, items: [ad] });
    }
  }
  const multi: AdapterFamilyGroup[] = [];
  const single: AdapterFamilyGroup[] = [];
  for (const group of buckets.values()) {
    if (group.items.length >= 2) {
      group.items.sort((a, b) => {
        const compatDiff = Number(!(a.compatible ?? true)) - Number(!(b.compatible ?? true));
        if (compatDiff !== 0) return compatDiff;
        const readyDiff = Number(!a.env_ready) - Number(!b.env_ready);
        if (readyDiff !== 0) return readyDiff;
        return a.id.localeCompare(b.id);
      });
      multi.push(group);
    } else {
      single.push(group);
    }
  }
  return [...multi, ...single];
}

function formatCompactLanguages(languages: string[], locale: Locale, max = 3): string {
  const formatted = languages.slice(0, max).map((lang) => formatCatalogLang(lang, locale));
  const extra = languages.length - formatted.length;
  return extra > 0 ? `${formatted.join(", ")} +${extra}` : formatted.join(", ");
}

function NativeBadge() {
  const { t } = useT();
  return (
    <Tooltip delay={150}>
      <Chip size="sm" variant="soft" color="success" className="shrink-0 gap-1">
        <Zap className="h-3 w-3" />
        {t("modelsNativeBadge")}
      </Chip>
      <Tooltip.Content placement="top">
        <p>{t("modelsNativeTooltip")}</p>
      </Tooltip.Content>
    </Tooltip>
  );
}

function GatedTokenBadge({ gatedRepoId }: { gatedRepoId?: string | null }) {
  const { t } = useT();
  return (
    <Tooltip delay={150}>
      <Chip size="sm" variant="soft" color="warning" className="shrink-0 gap-1">
        <Lock className="h-3 w-3" />
        {t("catalogHfTokenBadge")}
      </Chip>
      <Tooltip.Content placement="top">
        <p>
          {t("installModalGatedMissingTokenDesc").replace(
            "{repo}",
            gatedRepoId || "Hugging Face",
          )}
        </p>
      </Tooltip.Content>
    </Tooltip>
  );
}

function CompatDot({
  tier,
  reasonCode,
}: {
  tier: CompatibilityTier;
  reasonCode?: CompatibilityReasonCode;
}) {
  const { t } = useT();
  const reasonKey = reasonCode ? compatReasonKey(reasonCode) : null;
  const dotClass =
    tier === "optimal" || tier === "compatible"
      ? "bg-success"
      : tier === "heavy"
        ? "bg-warning"
        : "bg-danger";
  const label = reasonKey
    ? `${t(compatLabelKey(tier))} — ${t(reasonKey)}`
    : t(compatLabelKey(tier));
  return (
    <Tooltip delay={150}>
      <span
        tabIndex={0}
        aria-label={label}
        className={`inline-block size-2 shrink-0 rounded-full ${dotClass}`}
      />
      <Tooltip.Content placement="top">
        <p>{label}</p>
      </Tooltip.Content>
    </Tooltip>
  );
}

function CapabilityPills({
  capabilities,
  requiresTasks,
  maxVisible = 3,
}: {
  capabilities: string[];
  requiresTasks?: string[];
  maxVisible?: number;
}) {
  const { t } = useT();
  const labels: string[] = [];
  for (const cap of capabilities) {
    const key = capLabelKey(cap);
    if (key) labels.push(t(key));
  }
  const hasRequires = Boolean(requiresTasks && requiresTasks.length > 0);
  const capSlots = hasRequires ? Math.max(1, maxVisible - 1) : maxVisible;
  const visible = labels.slice(0, capSlots);
  const overflow = labels.slice(capSlots);

  if (visible.length === 0 && !hasRequires) {
    return null;
  }

  return (
    <>
      {visible.map((label) => (
        <span
          key={label}
          className="inline-flex items-center rounded-md bg-surface-secondary/80 px-2 py-0.5 text-[11px] font-medium text-foreground/80"
        >
          {label}
        </span>
      ))}
      {hasRequires && requiresTasks && (
        <span className="inline-flex items-center rounded-md bg-warning/15 px-2 py-0.5 text-[11px] font-medium text-warning">
          {t("modelsRequiresLabel")}: {requiresTasks.map((rt) => t(taskLabelKey(rt))).join(", ")}
        </span>
      )}
      {overflow.length > 0 && (
        <Tooltip delay={150}>
          <span className="inline-flex cursor-default items-center rounded-md bg-surface-secondary/80 px-1.5 py-0.5 text-[11px] font-medium text-muted">
            +{overflow.length}
          </span>
          <Tooltip.Content placement="top">
            <p>{overflow.join(" · ")}</p>
          </Tooltip.Content>
        </Tooltip>
      )}
    </>
  );
}

export function ModelHubPage() {
  const { locale, t } = useT();
  const queryClient = useQueryClient();
  const activeDownloads = useDownloadStore((s) => s.active);
  const activeModelLoads = useModelLoadStore((s) => s.active);

  const [activeTab, setActiveTab] = useState<"discover" | "installed" | "runtime">("discover");
  const [taskFilter, setTaskFilter] = useState<ModelFilterOption>("all");
  const [downloadBusyRepo, setDownloadBusyRepo] = useState<string | null>(null);
  const [langFilter, setLangFilter] = useState<CatalogLanguageFilter>("all");
  const [sortBy, setSortBy] = useState<CatalogSortOption>("recommended");
  const [viewMode, setViewMode] = useState<ModelsViewMode>(readSavedViewMode);
  const [bundlePromptRepos, setBundlePromptRepos] = useState<{
    repoIds: string[];
    title: string;
  } | null>(null);
  const [detailModelId, setDetailModelId] = useState<string | null>(null);
  const [deleteConfirmModel, setDeleteConfirmModel] = useState<InstalledModel | null>(null);

  useEffect(() => {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, viewMode);
      }
    } catch {
      // Ignore storage access failures in restricted environments.
    }
  }, [viewMode]);
  const [searchInput, setSearchInput] = useState("");
  const [submittedSearch, setSubmittedSearch] = useState<string | null>(null);

  const [modalTarget, setModalTarget] = useState<ModalTarget | null>(null);
  const [inspected, setInspected] = useState<HFInspectResult | null>(null);
  const [driverChoice, setDriverChoice] = useState("");
  const [remoteApproved, setRemoteApproved] = useState(false);
  const [diskRiskApproved, setDiskRiskApproved] = useState(false);
  const [gatedApproved, setGatedApproved] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [activatingId, setActivatingId] = useState<string | null>(null);
  const [pendingLoadConfirm, setPendingLoadConfirm] = useState<{
    modelId: string;
    assessment: MemoryRiskAssessment;
  } | null>(null);
  const [pendingDiskUpdateConfirm, setPendingDiskUpdateConfirm] = useState<{
    items: Array<{ model_id: string; repo_id: string; total_bytes?: number }>;
    assessment: DiskSpaceAssessment;
  } | null>(null);
  const [updateDiskRiskApproved, setUpdateDiskRiskApproved] = useState(false);
  const serverMode = useServerMode();
  const [adapterSourceDir, setAdapterSourceDir] = useState("");
  const [adapterApproved, setAdapterApproved] = useState(false);

  const statusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: () => apiFetch<SystemStatus>("/api/v1/system/status"),
    refetchInterval: 5000,
  });

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
  });

  const installedCountForUpdates = modelsQuery.data?.models.length ?? 0;
  const updatesQuery = useQuery({
    queryKey: ["hf-updates"],
    queryFn: () => fetchModelUpdates(false),
    enabled: installedCountForUpdates > 0,
    staleTime: 6 * 60 * 60 * 1000,
    retry: false,
  });

  const bundlesQuery = useQuery({
    queryKey: ["hf-bundles"],
    queryFn: fetchHfBundles,
  });

  const catalogQuery = useQuery({
    queryKey: ["hf-catalog"],
    queryFn: () => apiFetch<CatalogResponse>("/api/v1/hf/catalog?smooth_only=false"),
  });

  const searchQuery = useQuery({
    queryKey: ["hf-search", submittedSearch, taskFilter],
    enabled: submittedSearch !== null,
    queryFn: () => {
      const params = new URLSearchParams({
        q: submittedSearch ?? "",
        limit: "15",
        compatible_only: "true",
        smooth_only: "false",
      });
      if (taskFilter !== "all") {
        params.set("task", taskFilter);
      }
      return apiFetch<SearchResponse>(`/api/v1/hf/search?${params.toString()}`);
    },
  });

  useEffect(() => {
    if (searchQuery.isError && searchQuery.error) {
      toast.danger(t("toastSearchFailed"), {
        description: (searchQuery.error as Error)?.message || "Search failed",
        timeout: 6000,
      });
    }
  }, [searchQuery.error, searchQuery.isError, t]);

  const adaptersQuery = useQuery({
    queryKey: ["adapters"],
    queryFn: () => apiFetch<{ adapters: AdapterInfo[] }>("/api/v1/adapters"),
  });

  const inspectMutation = useMutation({
    mutationFn: (repoId: string) =>
      apiFetch<HFInspectResult>("/api/v1/hf/inspect", {
        method: "POST",
        body: JSON.stringify({ repo_id: repoId }),
      }),
    onSuccess: (res) => {
      setInspected(res);
      setDriverChoice(res.recommended_driver);
      setRemoteApproved(false);
      setDiskRiskApproved(false);
      setGatedApproved(false);
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
      closeInstallModal();
    },
  });

  const installMutation = useMutation({
    mutationFn: () => {
      if (!inspected) throw new Error("No model selected");
      return apiFetch<{ job_id: string }>("/api/v1/hf/install", {
        method: "POST",
        body: JSON.stringify({
          repo_id: inspected.repo_id,
          driver_override: driverChoice || null,
          trust_remote_code_approved: remoteApproved,
        }),
      });
    },
    onMutate: () => {
      const startedRepo = inspected?.repo_id;
      if (startedRepo) {
        useDownloadStore.getState().setProgress(startedRepo, "queued", 0, {
          downloaded_bytes: 0,
          total_bytes: inspected?.estimated_disk_bytes ?? 0,
          speed_bytes_per_sec: 0,
        });
      }
      return { startedRepo };
    },
    onSuccess: (_data, _vars, ctx) => {
      const startedRepo = ctx?.startedRepo;
      closeInstallModal();
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      toast.success(t("toastInstallStarted"), {
        description: startedRepo ? shortRepoName(startedRepo) : undefined,
      });
    },
    onError: (err: Error, _vars, ctx) => {
      if (ctx?.startedRepo) {
        useDownloadStore.getState().clearProgress(ctx.startedRepo);
      }
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const loadModel = useMutation({
    mutationFn: (id: string) => {
      setActivatingId(id);
      return apiFetch<{ loaded?: boolean; status?: string; job_id?: string }>(
        `/api/v1/models/${id}/load?async=true`,
        { method: "POST" },
      );
    },
    onMutate: (id) => {
      const match = modelsQuery.data?.models.find((m) => m.id === id);
      useModelLoadStore.getState().setLoading(id, {
        jobId: "pending",
        modelId: id,
        repoId: match?.hf_repo_id ?? "",
        stage: "loading",
      });
    },
    onSuccess: (data, id) => {
      if (data?.loaded) {
        useModelLoadStore.getState().clearLoading(id);
        queryClient.invalidateQueries({ queryKey: ["models"] });
        queryClient.invalidateQueries({ queryKey: ["voices"] });
        queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
        queryClient.invalidateQueries({ queryKey: ["system-status"] });
        toast.success(t("toastModelLoaded"));
      }
    },
    onError: (err: Error, id) => {
      useModelLoadStore.getState().clearLoading(id);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
    onSettled: () => setActivatingId(null),
  });

  const unloadModel = useMutation({
    mutationFn: (id: string) => {
      setActivatingId(id);
      return apiFetch(`/api/v1/models/${id}/unload`, { method: "POST" });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      toast.success(t("toastModelUnloaded"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
    onSettled: () => setActivatingId(null),
  });

  const rescanCacheMut = useMutation({
    mutationFn: () => rescanLocalHfCache(),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      const found = res.count ?? 0;
      const pruned = res.pruned_count ?? 0;
      const repaired = res.repaired_count ?? 0;
      const skipped = res.skipped_count ?? 0;

      if (found > 0 || pruned > 0 || repaired > 0) {
        const primary =
          found > 0
            ? t("toastRescanFound").replace("{count}", String(found))
            : pruned > 0
              ? t("toastRescanCleaned").replace("{count}", String(pruned))
              : t("toastRescanRepaired").replace("{count}", String(repaired));
        const extra: string[] = [];
        if (found > 0 && pruned > 0) {
          extra.push(t("toastRescanCleaned").replace("{count}", String(pruned)));
        }
        if ((found > 0 || pruned > 0) && repaired > 0) {
          extra.push(t("toastRescanRepaired").replace("{count}", String(repaired)));
        }
        if (skipped > 0) {
          extra.push(t("toastRescanSkipped").replace("{count}", String(skipped)));
        }
        toast.success(primary, extra.length > 0 ? { description: extra.join(" · ") } : undefined);
      } else {
        toast(
          t("toastRescanNone"),
          skipped > 0
            ? { description: t("toastRescanSkipped").replace("{count}", String(skipped)) }
            : undefined,
        );
      }
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const deleteModel = useMutation({
    mutationFn: (id: string) =>
      apiFetch<{
        deleted: boolean;
        id: string;
        deleted_files?: boolean;
        freed_bytes?: number;
        deleted_venv?: boolean;
        skipped_external_path?: boolean;
        failed_paths?: string[];
        skipped_paths?: string[];
      }>(`/api/v1/models/${id}`, { method: "DELETE" }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["hf-search"] });
      queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
      queryClient.invalidateQueries({ queryKey: ["hf-updates"] });
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      setDeleteConfirmModel(null);
      if ((res?.failed_paths?.length ?? 0) > 0) {
        toast.warning(t("toastModelDeletedDiskWarnTitle"), {
          description: t("toastModelDeletedFailedPaths").replace(
            "{paths}",
            res.failed_paths!.join(", "),
          ),
          timeout: 8000,
        });
      } else if (res?.skipped_external_path) {
        toast.warning(t("toastModelDeletedDiskWarnTitle"), {
          description: t("toastModelDeletedExternalPath").replace(
            "{paths}",
            (res.skipped_paths ?? []).join(", "),
          ),
          timeout: 8000,
        });
      } else if (res?.freed_bytes && res.freed_bytes > 0) {
        toast.success(t("toastModelDeletedFreed").replace("{size}", formatBytes(res.freed_bytes)));
      } else {
        toast.success(t("toastModelDeleted"));
      }
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const checkUpdatesMut = useMutation({
    mutationFn: () => fetchModelUpdates(true),
    onSuccess: (res) => {
      queryClient.setQueryData(["hf-updates"], res);
      if (res.updates_available > 0) {
        toast.success(
          t("modelsUpdatesFoundToast").replace("{count}", String(res.updates_available)),
        );
      } else {
        toast(t("modelsUpdatesUpToDateToast"));
      }
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const updateModelMut = useMutation({
    mutationFn: (payload: { model_id: string; repo_id: string; total_bytes?: number }) =>
      updateInstalledModel({ model_id: payload.model_id }),
    onMutate: (payload) => {
      useDownloadStore.getState().setProgress(payload.repo_id, "queued", 0, {
        downloaded_bytes: 0,
        total_bytes: payload.total_bytes ?? 0,
        speed_bytes_per_sec: 0,
      });
    },
    onSuccess: (res, payload) => {
      if (res.status === "up_to_date") {
        useDownloadStore.getState().clearProgress(payload.repo_id);
        queryClient.invalidateQueries({ queryKey: ["hf-updates"] });
        toast(t("modelsUpdatesUpToDateToast"));
        return;
      }
      toast.success(t("modelsUpdateStartedToast"), {
        description: shortRepoName(payload.repo_id),
      });
    },
    onError: (err: Error, payload) => {
      useDownloadStore.getState().clearProgress(payload.repo_id);
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const importAdapterMutation = useMutation({
    mutationFn: () =>
      apiFetch("/api/v1/adapters/import", {
        method: "POST",
        body: JSON.stringify({
          source_dir: adapterSourceDir.trim(),
          approved: adapterApproved,
        }),
      }),
    onSuccess: () => {
      setAdapterSourceDir("");
      setAdapterApproved(false);
      queryClient.invalidateQueries({ queryKey: ["adapters"] });
      toast.success(t("toastAdapterImported"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const deleteAdapterMutation = useMutation({
    mutationFn: (id: string) => apiFetch(`/api/v1/adapters/${id}`, { method: "DELETE" }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["adapters"] });
      toast.success(t("toastAdapterDeleted"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  function handleCatalogInstall(item: CatalogModelItem, description: string) {
    const installedTasks = new Set(installedModels.map((m) => m.task_type));
    const missingDepTasks = (item.requires_tasks ?? []).filter(
      (reqTask) => !installedTasks.has(reqTask as ModelTaskType),
    );
    if (missingDepTasks.length > 0) {
      const planRepos: string[] = [];
      for (const reqTask of missingDepTasks) {
        const depCand = catalogItems.find((c) => c.task_type === reqTask);
        if (depCand) planRepos.push(depCand.repo_id);
      }
      planRepos.push(item.repo_id);
      setBundlePromptRepos({ repoIds: planRepos, title: item.name });
      return;
    }
    openInstallModal({
      repoId: item.repo_id,
      displayName: item.name,
      description,
    });
  }

  function handleRequestDeleteModel(m: InstalledModel) {
    setDeleteConfirmModel(m);
  }

  function requestLoadModel(
    model: InstalledModel,
    estimatedRamBytesOverride?: number,
  ) {
    const assessment = assessMemoryRisk({
      systemStatus: statusQuery.data,
      model,
      estimatedRamBytes: estimatedRamBytesOverride ?? model.estimated_ram_bytes,
      isMusicPipeline:
        model.task_type === "music" || model.task_type === "stem" || model.task_type === "svc",
    });
    if (assessment.level === "critical") {
      setPendingLoadConfirm({ modelId: model.id, assessment });
      return;
    }
    if (assessment.level === "warning") {
      toast.warning(t("memGuardWarnTitle"), {
        description: formatMemoryGuardDescription(assessment, t),
        timeout: 6500,
      });
    }
    loadModel.mutate(model.id);
  }

  function openInstallModal(target: ModalTarget) {
    setModalTarget(target);
    setInspected(null);
    setDriverChoice("");
    setRemoteApproved(false);
    setDiskRiskApproved(false);
    setGatedApproved(false);
    setAdvancedOpen(false);
    inspectMutation.mutate(target.repoId);
  }

  function closeInstallModal() {
    setModalTarget(null);
    setInspected(null);
    setRemoteApproved(false);
    setDiskRiskApproved(false);
    setGatedApproved(false);
    setAdvancedOpen(false);
  }

  const trimmedInput = searchInput.trim();
  const isDirectRepo = DIRECT_REPO_REGEX.test(trimmedInput);

  function handleSearchSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!trimmedInput) {
      setSubmittedSearch(null);
      return;
    }
    if (isDirectRepo) {
      openInstallModal({ repoId: trimmedInput });
      return;
    }
    setActiveTab("discover");
    setSubmittedSearch(trimmedInput);
  }

  const installedModels = [...(modelsQuery.data?.models ?? [])].sort((a, b) => {
    const loadDiff = (a.loaded ? 0 : 1) - (b.loaded ? 0 : 1);
    if (loadDiff !== 0) return loadDiff;
    return (a.native_supported ? 0 : 1) - (b.native_supported ? 0 : 1);
  });
  const adaptersList = adaptersQuery.data?.adapters ?? [];
  const detailModel = installedModels.find((m) => m.id === detailModelId);
  const activeCount = installedModels.filter((m) => m.loaded).length;
  const downloads = Object.values(activeDownloads);
  const hardware = catalogQuery.data?.hardware ?? searchQuery.data?.hardware;
  const catalogItems = catalogQuery.data?.items ?? [];
  const installedByRepo = new Map(installedModels.map((m) => [m.hf_repo_id.toLowerCase(), m]));
  const installedById = new Map(installedModels.map((m) => [m.id, m]));
  const filteredCatalogItems = [...catalogItems]
    .filter(
      (item) =>
        matchesTaskFilter(item.task_type, taskFilter) &&
        // The language filter is hidden while search results are shown.
        (submittedSearch === null
          ? matchesCatalogLanguage(item.languages, langFilter)
          : matchesCatalogSearch(item, submittedSearch)) &&
        (sortBy !== "native" || Boolean(item.native_supported)) &&
        (sortBy !== "emotions" ||
          Boolean(item.supports_emotions || item.capabilities.includes("emotions"))),
    )
    .sort((a, b) => {
      const dlA = a.downloads ?? 0;
      const dlB = b.downloads ?? 0;
      const useA = a.usage_count ?? 0;
      const useB = b.usage_count ?? 0;
      const instA = findInstalledModel(a.repo_id, a.aliases, a.installed_model_id) || a.installed ? 0 : 1;
      const instB = findInstalledModel(b.repo_id, b.aliases, b.installed_model_id) || b.installed ? 0 : 1;
      const natA = a.native_supported ? 0 : 1;
      const natB = b.native_supported ? 0 : 1;
      const featA = a.featured ? 0 : 1;
      const featB = b.featured ? 0 : 1;
      const tierA = tierSortRank(a.compatibility.tier);
      const tierB = tierSortRank(b.compatibility.tier);
      const ramA = a.estimated_ram_bytes;
      const ramB = b.estimated_ram_bytes;
      if (sortBy === "downloads") {
        return dlB - dlA || featA - featB || tierA - tierB || ramA - ramB;
      }
      if (sortBy === "usage") {
        return useB - useA || instA - instB || dlB - dlA || tierA - tierB;
      }
      if (sortBy === "ram") {
        return ramA - ramB || tierA - tierB || dlB - dlA;
      }
      return natA - natB || featA - featB || tierA - tierB || dlB - dlA || ramA - ramB;
    });
  const catalogByRepo = new Map<string, CatalogModelItem>();
  for (const item of catalogItems) {
    catalogByRepo.set(item.repo_id.toLowerCase(), item);
    for (const alias of item.aliases ?? []) {
      catalogByRepo.set(alias.toLowerCase(), item);
    }
  }
  const shownCatalogItems = new Set(filteredCatalogItems);
  const searchItems = (searchQuery.data?.items ?? []).filter(
    (item) =>
      !shownCatalogItems.has(catalogByRepo.get(item.repo_id.toLowerCase())!) &&
      (sortBy !== "native" || Boolean(item.native_supported)) &&
      (sortBy !== "emotions" ||
        Boolean(
          item.supports_emotions ||
            catalogByRepo.get(item.repo_id.toLowerCase())?.supports_emotions,
        )),
  );
  const groupedCatalogSections = groupCatalogByFamily(
    filteredCatalogItems,
    t("modelsStandaloneGroupTitle"),
  );
  const downloadsByRepoLower = new Map(
    Object.entries(activeDownloads).map(([key, item]) => [key.toLowerCase(), item]),
  );
  const updatesByModelId = new Map<string, ModelUpdateItem>(
    (updatesQuery.data?.items ?? []).map((item) => [item.model_id, item]),
  );
  const updatableItems = (updatesQuery.data?.items ?? []).filter((item) => item.has_update);
  const updatesAvailableCount = updatableItems.length;

  function requestUpdateModels(
    items: Array<{ model_id: string; repo_id: string; total_bytes?: number }>,
  ) {
    if (items.length === 0) return;
    const totalBytes = items.reduce((sum, item) => sum + Math.max(0, item.total_bytes ?? 0), 0);
    const assessment = assessDiskSpace(updatesQuery.data?.disk_space, totalBytes, 0);
    if (assessment?.level === "danger") {
      setUpdateDiskRiskApproved(false);
      setPendingDiskUpdateConfirm({ items, assessment });
      return;
    }
    if (assessment?.level === "warning") {
      toast.warning(t("diskGuardWarnTitle"), {
        description: formatDiskGuardMessage(t("diskGuardWarnBody"), assessment, formatBytes),
        timeout: 6500,
      });
    }
    for (const item of items) {
      updateModelMut.mutate(item);
    }
  }

  function handleUpdateAll() {
    let skippedForApproval = 0;
    const queued: Array<{ model_id: string; repo_id: string; total_bytes?: number }> = [];
    for (const item of updatableItems) {
      if (item.requires_new_trust_approval) {
        skippedForApproval += 1;
        continue;
      }
      if (findDownloadState(item.repo_id)) continue;
      queued.push({
        model_id: item.model_id,
        repo_id: item.repo_id,
        total_bytes: item.delta_download_bytes,
      });
    }
    if (skippedForApproval > 0) {
      toast.warning(
        t("modelsUpdateApprovalNeededToast").replace("{count}", String(skippedForApproval)),
      );
    }
    requestUpdateModels(queued);
  }

  function findInstalledModel(
    repoId: string,
    aliases?: string[],
    installedModelId?: string | null,
  ): InstalledModel | undefined {
    const direct = installedByRepo.get(repoId.toLowerCase());
    if (direct) return direct;
    for (const alias of aliases ?? []) {
      const alt = installedByRepo.get(alias.toLowerCase());
      if (alt) return alt;
    }
    return installedModelId ? installedById.get(installedModelId) : undefined;
  }

  function findDownloadState(repoId: string, aliases?: string[]): DownloadProgressItem | undefined {
    const direct = activeDownloads[repoId] ?? downloadsByRepoLower.get(repoId.toLowerCase());
    if (direct) return direct;
    for (const alias of aliases ?? []) {
      const alt = downloadsByRepoLower.get(alias.toLowerCase());
      if (alt) return alt;
    }
    return undefined;
  }

  async function handlePauseDownload(repoId: string) {
    setDownloadBusyRepo(repoId);
    try {
      await pauseHfDownload(repoId);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), { description: (err as Error)?.message || "Pause failed" });
    } finally {
      setDownloadBusyRepo(null);
    }
  }

  async function handleResumeDownload(repoId: string) {
    setDownloadBusyRepo(repoId);
    try {
      await resumeHfDownload(repoId);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), { description: (err as Error)?.message || "Resume failed" });
    } finally {
      setDownloadBusyRepo(null);
    }
  }

  async function handleCancelDownload(repoId: string) {
    setDownloadBusyRepo(repoId);
    try {
      await cancelHfDownload(repoId);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), { description: (err as Error)?.message || "Cancel failed" });
    } finally {
      setDownloadBusyRepo(null);
    }
  }

  function renderCatalogGridCard(item: CatalogModelItem) {
    const installedMatch = findInstalledModel(
      item.repo_id,
      item.aliases,
      item.installed_model_id,
    );
    const dl = findDownloadState(item.repo_id, item.aliases);
    const dlRepo = dl?.repo_id ?? item.repo_id;
    const description = locale === "vi" ? item.summary_vi : item.summary_en;
    const showWarnTier =
      item.compatibility.tier === "heavy" ||
      item.compatibility.tier === "incompatible";
    return (
      <div
        key={item.repo_id}
        className="model-card flex h-full flex-col justify-between gap-3 rounded-xl bg-surface-secondary/20 p-4 transition-[border-color,background-color,box-shadow] hover:bg-surface-secondary/45 focus-within:border-accent/65"
      >
        <div className="space-y-2.5">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <Tooltip delay={250}>
                  <h3 className="truncate text-sm font-semibold text-foreground">
                    {item.name}
                  </h3>
                  <Tooltip.Content placement="top">
                    <p className="font-mono text-[11px]">{item.repo_id}</p>
                  </Tooltip.Content>
                </Tooltip>
                {item.featured && (
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-accent" />
                )}
              </div>
              <p className="mt-0.5 truncate text-[11px] text-muted">
                {t(taskLabelKey(item.task_type))} ·{" "}
                {formatCompactLanguages(item.languages, locale)}
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              {item.native_supported && <NativeBadge />}
              {item.requires_hf_token && <GatedTokenBadge gatedRepoId={item.gated_repo_id} />}
              {showWarnTier && (
                <Chip
                  size="sm"
                  variant="soft"
                  color={compatChipColor(item.compatibility.tier)}
                  className="shrink-0"
                >
                  {t(compatLabelKey(item.compatibility.tier))}
                </Chip>
              )}
            </div>
          </div>

          <p className="line-clamp-2 min-h-[2.3rem] text-xs leading-relaxed text-muted">
            {description}
          </p>

          <div className="flex min-h-[1.5rem] flex-wrap items-center gap-1.5">
            <CapabilityPills
              capabilities={item.capabilities}
              requiresTasks={item.requires_tasks}
              maxVisible={4}
            />
          </div>

          <div className="flex items-center justify-between gap-2 pt-1 text-[11px] text-muted">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 tabular-nums">
              <CompatDot
                tier={item.compatibility.tier}
                reasonCode={item.compatibility.reason_code}
              />
              <span>RAM ~{formatBytes(item.estimated_ram_bytes)}</span>
              <span>·</span>
              <span className="inline-flex items-center gap-0.5">
                <HardDrive className="h-3 w-3" />~
                {formatBytes(item.estimated_disk_bytes)}
              </span>
              {(item.downloads ?? 0) > 0 && (
                <>
                  <span>·</span>
                  <span className="inline-flex items-center gap-0.5">
                    <Download className="h-3 w-3" />
                    {formatCompactCount(item.downloads ?? 0)}
                  </span>
                </>
              )}
              {(item.usage_count ?? 0) > 0 && (
                <>
                  <span>·</span>
                  <span className="font-medium text-accent">
                    {item.usage_count} {t("modelsUsageCountSuffix")}
                  </span>
                </>
              )}
            </div>
            <ModelExternalLinks
              repoId={item.repo_id}
              githubUrl={item.github_url}
            />
          </div>
        </div>

        <ModelCardFooter
          installedRecord={installedMatch}
          isLoaded={Boolean(installedMatch?.loaded || item.loaded)}
          downloadState={dl}
          downloadBusy={downloadBusyRepo === dlRepo}
          activating={activatingId === installedMatch?.id}
          loadingStage={installedMatch ? activeModelLoads[installedMatch.id]?.stage : undefined}
          onInstall={() => handleCatalogInstall(item, description)}
          onLoad={() =>
            installedMatch &&
            requestLoadModel(installedMatch, item.estimated_ram_bytes)
          }
          onUnload={() => installedMatch && unloadModel.mutate(installedMatch.id)}
          onPause={() => void handlePauseDownload(dlRepo)}
          onResume={() => void handleResumeDownload(dlRepo)}
          onCancel={() => void handleCancelDownload(dlRepo)}
        />
      </div>
    );
  }

  function renderCatalogListRow(item: CatalogModelItem) {
    const installedMatch = findInstalledModel(
      item.repo_id,
      item.aliases,
      item.installed_model_id,
    );
    const dl = findDownloadState(item.repo_id, item.aliases);
    const dlRepo = dl?.repo_id ?? item.repo_id;
    const description = locale === "vi" ? item.summary_vi : item.summary_en;
    const reasonKey = compatReasonKey(item.compatibility.reason_code);
    const showWarnTier =
      item.compatibility.tier === "heavy" ||
      item.compatibility.tier === "incompatible";
    return (
      <div
        key={item.repo_id}
        className="model-card flex flex-col gap-3 rounded-xl bg-surface-secondary/20 p-4 transition-[border-color,background-color,box-shadow] hover:bg-surface-secondary/45 focus-within:border-accent/65 md:flex-row md:items-center md:justify-between"
      >
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5">
              <h3 className="text-sm font-semibold text-foreground">
                {item.name}
              </h3>
              {item.featured && (
                <Sparkles className="h-3.5 w-3.5 shrink-0 text-accent" />
              )}
            </div>
            {item.native_supported && <NativeBadge />}
            {item.requires_hf_token && <GatedTokenBadge gatedRepoId={item.gated_repo_id} />}
            {showWarnTier && (
              <Chip
                size="sm"
                variant="soft"
                color={compatChipColor(item.compatibility.tier)}
                className="shrink-0"
              >
                {t(compatLabelKey(item.compatibility.tier))}
              </Chip>
            )}
            <ModelExternalLinks
              repoId={item.repo_id}
              githubUrl={item.github_url}
            />
          </div>

          <p className="truncate text-[11px] text-muted">
            {t(taskLabelKey(item.task_type))} ·{" "}
            {formatCompactLanguages(item.languages, locale, 5)} ·{" "}
            <span className="font-mono">{item.repo_id}</span>
          </p>

          <p className="text-xs leading-relaxed text-muted">{description}</p>

          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 pt-0.5 text-[11px] text-muted tabular-nums">
            <CapabilityPills
              capabilities={item.capabilities}
              requiresTasks={item.requires_tasks}
              maxVisible={5}
            />
            <span className="inline-flex items-center gap-1.5">
              <CompatDot
                tier={item.compatibility.tier}
                reasonCode={item.compatibility.reason_code}
              />
              <span>RAM ~{formatBytes(item.estimated_ram_bytes)}</span>
            </span>
            <span>·</span>
            <span className="inline-flex items-center gap-0.5">
              <HardDrive className="h-3 w-3" />~
              {formatBytes(item.estimated_disk_bytes)}
            </span>
            {(item.downloads ?? 0) > 0 && (
              <>
                <span>·</span>
                <span className="inline-flex items-center gap-0.5">
                  <Download className="h-3 w-3" />
                  {formatCompactCount(item.downloads ?? 0)}
                </span>
              </>
            )}
            {(item.usage_count ?? 0) > 0 && (
              <>
                <span>·</span>
                <span className="font-medium text-accent">
                  {item.usage_count} {t("modelsUsageCountSuffix")}
                </span>
              </>
            )}
            {reasonKey && (
              <>
                <span>·</span>
                <span>{t(reasonKey)}</span>
              </>
            )}
          </div>
        </div>

        <div className="w-full shrink-0 md:w-44">
          <ModelCardFooter
            layout="list"
            installedRecord={installedMatch}
            isLoaded={Boolean(installedMatch?.loaded || item.loaded)}
            downloadState={dl}
            downloadBusy={downloadBusyRepo === dlRepo}
            activating={activatingId === installedMatch?.id}
            loadingStage={installedMatch ? activeModelLoads[installedMatch.id]?.stage : undefined}
            onInstall={() => handleCatalogInstall(item, description)}
            onLoad={() =>
              installedMatch &&
              requestLoadModel(installedMatch, item.estimated_ram_bytes)
            }
            onUnload={() =>
              installedMatch && unloadModel.mutate(installedMatch.id)
            }
            onPause={() => void handlePauseDownload(dlRepo)}
            onResume={() => void handleResumeDownload(dlRepo)}
            onCancel={() => void handleCancelDownload(dlRepo)}
          />
        </div>
      </div>
    );
  }

  const selectedDriverVenvBytes = inspected
    ? (inspected.driver_venv_bytes_map?.[driverChoice] ??
      inspected.disk_space?.estimated_venv_bytes ??
      0)
    : 0;
  const installDiskAssessment = inspected?.disk_space
    ? assessDiskSpace(
        inspected.disk_space,
        inspected.estimated_disk_bytes,
        selectedDriverVenvBytes,
        inspected.disk_space.safety_buffer_bytes,
        inspected.disk_space.low_warn_bytes,
      )
    : null;
  const installBlockedBySecurity =
    Boolean(inspected?.security.requires_trust_remote_code) && !remoteApproved;
  const installBlockedByCompat = inspected?.compatibility?.tier === "incompatible";
  const installBlockedByDisk =
    installDiskAssessment?.level === "danger" && !diskRiskApproved;
  const installBlockedByGated = Boolean(
    inspected?.gated_requirement &&
      !inspected.gated_requirement.token_configured &&
      !gatedApproved,
  );

  function renderInstalledModelActions(m: InstalledModel) {
    const catalogMatch = catalogByRepo.get(m.hf_repo_id.toLowerCase());
    const displayName = catalogMatch?.name ?? shortRepoName(m.hf_repo_id);
    const updateInfo = updatesByModelId.get(m.id);
    const hasUpdate = Boolean(updateInfo?.has_update);
    const isUpdatingRepo = Boolean(findDownloadState(m.hf_repo_id, catalogMatch?.aliases));
    return (
      <div className="flex flex-wrap items-center gap-2">
        {hasUpdate && updateInfo && !isUpdatingRepo && (
          <Button
            size="sm"
            variant="secondary"
            isPending={
              updateModelMut.isPending &&
              updateModelMut.variables?.model_id === m.id
            }
            onPress={() => {
              if (updateInfo.requires_new_trust_approval) {
                openInstallModal({
                  repoId: m.hf_repo_id,
                  displayName,
                });
              } else {
                requestUpdateModels([
                  {
                    model_id: m.id,
                    repo_id: m.hf_repo_id,
                    total_bytes: updateInfo.delta_download_bytes,
                  },
                ]);
              }
            }}
          >
            <ArrowUpCircle className="h-3.5 w-3.5" />
            {t("modelsUpdateBtn")}
          </Button>
        )}
        {m.loaded ? (
          <Button
            size="sm"
            variant="secondary"
            isPending={activatingId === m.id}
            onPress={() => unloadModel.mutate(m.id)}
          >
            <Square className="h-3.5 w-3.5" />
            {t("unloadModel")}
          </Button>
        ) : (
          <Button
            size="sm"
            variant="primary"
            isPending={activatingId === m.id || Boolean(activeModelLoads[m.id])}
            onPress={() => requestLoadModel(m, catalogMatch?.estimated_ram_bytes)}
          >
            {!activeModelLoads[m.id] && <Play className="h-3.5 w-3.5" />}
            {activeModelLoads[m.id]?.stage === "provisioning"
              ? t("modelsProvisioningEnv")
              : activeModelLoads[m.id]
                ? t("modelsLoadingWeights")
                : t("loadModel")}
          </Button>
        )}
        <Button
          isIconOnly
          size="sm"
          variant="ghost"
          aria-label={t("deleteBtn")}
          onPress={() => handleRequestDeleteModel(m)}
          className="text-danger"
        >
          <Trash2 className="h-4 w-4" />
        </Button>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl pb-6">
      <Card>
        {/* Page Header, Counters & Hardware Profile Strip */}
        <Card.Header className="space-y-4 border-b border-separator pb-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h1 className="text-xl font-semibold tracking-tight">{t("modelsTitle")}</h1>
              <p className="mt-1 text-sm text-muted">{t("modelsSubtitle")}</p>
            </div>
            <div className="flex items-center gap-2 text-xs text-muted">
              <Chip size="sm" variant="soft" color="default">
                {installedModels.length} {t("modelsInstalledCount")}
              </Chip>
              {activeCount > 0 && (
                <Chip size="sm" variant="soft" color="success">
                  {activeCount} {t("modelsActiveCount")}
                </Chip>
              )}
            </div>
          </div>

          {hardware && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-separator bg-surface-secondary/40 px-4 py-3">
              <div className="flex flex-wrap items-center gap-2.5 text-sm">
                <span className="inline-flex size-8 items-center justify-center rounded-xl bg-accent-soft text-accent-soft-foreground">
                  <Cpu className="h-4 w-4" />
                </span>
                <div>
                  <div className="flex flex-wrap items-center gap-2 font-medium text-foreground">
                    <span>
                      {hardware.device_label} ({hardware.os_label})
                    </span>
                    <span className="text-muted">·</span>
                    <span>{formatBytes(hardware.total_ram_bytes)} RAM</span>
                    {hardware.vram_bytes ? (
                      <>
                        <span className="text-muted">·</span>
                        <span>{formatBytes(hardware.vram_bytes)} VRAM</span>
                      </>
                    ) : null}
                  </div>
                  <p className="text-xs text-muted">{t("modelsHwCompatibleHint")}</p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {hardware.recommended_backends.map((backend) => (
                  <Chip key={backend} size="sm" variant="soft" color="accent">
                    {backend}
                  </Chip>
                ))}
              </div>
            </div>
          )}
        </Card.Header>

        <Card.Content className="pt-4">
          {/* Main 3-Tab Navigation: Discover, Installed & Runtime */}
          <Tabs
            selectedKey={activeTab}
            onSelectionChange={(k) => setActiveTab(String(k) as "discover" | "installed" | "runtime")}
          >
            <Tabs.ListContainer>
              <Tabs.List aria-label={t("modelsTitle")}>
                <Tabs.Tab id="discover">
                  {t("modelsTabDiscover")}
                  <Tabs.Indicator />
                </Tabs.Tab>
                <Tabs.Tab id="installed">
                  <span className="inline-flex items-center gap-1.5">
                    <span>
                      {t("modelsTabInstalled")} ({installedModels.length})
                    </span>
                    {updatesAvailableCount > 0 && (
                      <Chip size="sm" variant="soft" color="accent" className="h-4 min-w-4 px-1 text-[10px]">
                        +{updatesAvailableCount}
                      </Chip>
                    )}
                  </span>
                  <Tabs.Indicator />
                </Tabs.Tab>
                <Tabs.Tab id="runtime">
                  {t("modelsTabRuntime")} ({adaptersList.length})
                  <Tabs.Indicator />
                </Tabs.Tab>
              </Tabs.List>
            </Tabs.ListContainer>

            {/* Discover Tab */}
            <Tabs.Panel id="discover" className="space-y-4 pt-4">
              {/* Search, Task & Language Filters + Smooth Toggle & View Switch */}
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="flex min-w-0 flex-1 flex-wrap max-md:basis-full items-center gap-2">
                  <form
                    onSubmit={handleSearchSubmit}
                    className="flex min-w-[220px] max-w-md flex-1 items-center gap-1.5"
                  >
                    <div className="relative min-w-0 flex-1">
                      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      <Input
                        fullWidth
                        aria-label={t("modelsSearchOrPastePlaceholder")}
                        variant="secondary"
                        value={searchInput}
                        onChange={(e) => {
                          const val = e.target.value;
                          setSearchInput(val);
                          if (!val.trim() && submittedSearch !== null) {
                            setSubmittedSearch(null);
                          }
                        }}
                        placeholder={t("modelsSearchOrPastePlaceholder")}
                        className={searchInput ? "pl-8 pr-8" : "pl-8"}
                      />
                      {searchInput && (
                        <button
                          type="button"
                          aria-label={t("clearText")}
                          onClick={() => {
                            setSearchInput("");
                            setSubmittedSearch(null);
                          }}
                          className="absolute right-2 top-1/2 -translate-y-1/2 rounded-md p-1 text-muted hover:text-foreground"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                    {trimmedInput &&
                      (isDirectRepo ? (
                        <Button
                          type="submit"
                          size="sm"
                          variant="primary"
                          isPending={inspectMutation.isPending}
                          className="shrink-0"
                        >
                          <Download className="h-3.5 w-3.5" />
                          {t("modelsCheckAndInstallBtn")}
                        </Button>
                      ) : (
                        <Tooltip delay={150}>
                          <Button
                            isIconOnly
                            type="submit"
                            size="sm"
                            variant="primary"
                            aria-label={t("modelsSearchBtn")}
                            isPending={searchQuery.isFetching}
                            className="shrink-0"
                          >
                            <Search className="h-3.5 w-3.5" />
                          </Button>
                          <Tooltip.Content placement="top">
                            <p>{t("modelsSearchBtn")}</p>
                          </Tooltip.Content>
                        </Tooltip>
                      ))}
                  </form>

                  <Select
                    variant="secondary"
                    aria-label={t("allTasks")}
                    value={taskFilter}
                    onChange={(val) =>
                      setTaskFilter((val ? String(val) : "all") as ModelFilterOption)
                    }
                    className="w-44 shrink-0"
                  >
                    <Select.Trigger>
                      <Select.Value />
                      <Select.Indicator />
                    </Select.Trigger>
                    <Select.Popover>
                      <ListBox>
                        {(["all", "tts", "stt", "music_suite"] as const).map((key) => {
                          const label = key === "all" ? t("allTasks") : t(taskLabelKey(key));
                          return (
                            <ListBox.Item key={key} id={key} textValue={label}>
                              {label}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                          );
                        })}
                      </ListBox>
                    </Select.Popover>
                  </Select>

                  {submittedSearch === null && (
                    <Autocomplete
                      variant="secondary"
                      aria-label={t("modelsLangFilterLabel")}
                      value={langFilter}
                      onChange={(val) => setLangFilter(val ? String(val) : "all")}
                      className="w-52 shrink-0"
                    >
                      <Autocomplete.Trigger className="w-full min-w-0">
                        <Autocomplete.Value className="min-w-0 truncate whitespace-nowrap" />
                        <Autocomplete.Indicator />
                      </Autocomplete.Trigger>
                      <Autocomplete.Popover className="w-64 min-w-64 max-w-72">
                        <Autocomplete.Filter
                          filter={(textValue, inputValue) => {
                            const q = normalizeSearchText(inputValue);
                            if (!q) return true;
                            return normalizeSearchText(textValue).includes(q);
                          }}
                        >
                          <SearchField autoFocus>
                            <SearchField.Group>
                              <SearchField.SearchIcon />
                              <SearchField.Input placeholder={t("modelsLangSearchPlaceholder")} />
                              <SearchField.ClearButton />
                            </SearchField.Group>
                          </SearchField>
                          <ListBox className="max-h-64 overflow-y-auto">
                            <ListBox.Item
                              id="all"
                              textValue={`${t("modelsAllLanguages")} all tat ca`}
                            >
                              {t("modelsAllLanguages")}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                            <ListBox.Item
                              id="MULTILINGUAL"
                              textValue={`${t("modelsLangMultilingual")} multilingual da ngon ngu multi`}
                            >
                              {t("modelsLangMultilingual")}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                            <ListBox.Item
                              id="INSTRUMENTAL"
                              textValue={`${t("modelsLangInstrumental")} instrumental khong loi nhac nen`}
                            >
                              {t("modelsLangInstrumental")}
                              <ListBox.ItemIndicator />
                            </ListBox.Item>
                            {CATALOG_LANGUAGE_OPTIONS.map((opt) => (
                              <ListBox.Item
                                key={opt.id}
                                id={opt.id}
                                textValue={`${opt.label} ${opt.search}`}
                              >
                                {opt.label}
                                <ListBox.ItemIndicator />
                              </ListBox.Item>
                            ))}
                          </ListBox>
                        </Autocomplete.Filter>
                      </Autocomplete.Popover>
                    </Autocomplete>
                  )}

                  {submittedSearch === null && (
                    <Select
                      variant="secondary"
                      aria-label={t("modelsSortLabel")}
                      value={sortBy}
                      onChange={(val) =>
                        setSortBy((val ? String(val) : "recommended") as CatalogSortOption)
                      }
                      className="w-44 shrink-0"
                    >
                      <Select.Trigger>
                        <Select.Value />
                        <Select.Indicator />
                      </Select.Trigger>
                      <Select.Popover>
                        <ListBox>
                          {(
                            [
                              ["recommended", "modelsSortRecommended"],
                              ["native", "modelsNativeOnlyToggle"],
                              ["emotions", "modelsEmotionsOnlyFilter"],
                              ["downloads", "modelsSortDownloads"],
                              ["usage", "modelsSortUsage"],
                              ["ram", "modelsSortRam"],
                            ] as const
                          ).map(([id, key]) => {
                            const label = t(key);
                            return (
                              <ListBox.Item key={id} id={id} textValue={label}>
                                {label}
                                <ListBox.ItemIndicator />
                              </ListBox.Item>
                            );
                          })}
                        </ListBox>
                      </Select.Popover>
                    </Select>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <div className="inline-flex items-center gap-0.5 rounded-lg border border-separator bg-surface-secondary/70 p-0.5">
                <Tooltip delay={150}>
                  <Button
                    isIconOnly
                    size="sm"
                    variant={viewMode === "grid" ? "primary" : "ghost"}
                    aria-label={t("modelsViewGrid")}
                    onPress={() => setViewMode("grid")}
                    className="h-7 w-7 min-w-7"
                  >
                    <LayoutGrid className="h-3.5 w-3.5" />
                  </Button>
                  <Tooltip.Content placement="top">
                    <p>{t("modelsViewGrid")}</p>
                  </Tooltip.Content>
                </Tooltip>
                <Tooltip delay={150}>
                  <Button
                    isIconOnly
                    size="sm"
                    variant={viewMode === "list" ? "primary" : "ghost"}
                    aria-label={t("modelsViewList")}
                    onPress={() => setViewMode("list")}
                    className="h-7 w-7 min-w-7"
                  >
                    <List className="h-3.5 w-3.5" />
                  </Button>
                  <Tooltip.Content placement="top">
                    <p>{t("modelsViewList")}</p>
                  </Tooltip.Content>
                </Tooltip>
              </div>
            </div>
          </div>

          {submittedSearch !== null ? (
            /* HF Search Results Section */
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-surface-secondary/60 px-3.5 py-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-2 text-muted">
                  <span className="font-medium text-foreground">
                    {t("modelsSearchResultsFor")} &ldquo;{submittedSearch}&rdquo;
                  </span>
                  {searchQuery.data && searchQuery.data.filtered_out_count > 0 && (
                    <>
                      <span>·</span>
                      <span>
                        {t("modelsHiddenIncompatibleCount").replace(
                          "{count}",
                          String(searchQuery.data.filtered_out_count),
                        )}
                      </span>
                    </>
                  )}
                </div>
                <Button
                  size="sm"
                  variant="ghost"
                  onPress={() => {
                    setSubmittedSearch(null);
                    setSearchInput("");
                  }}
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  {t("modelsBackToPopular")}
                </Button>
              </div>

              {filteredCatalogItems.length > 0 && (
                <section className="space-y-3">
                  <h2 className="text-sm font-semibold text-foreground">{t("curatedPresets")}</h2>
                  {viewMode === "grid" ? (
                    <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
                      {filteredCatalogItems.map(renderCatalogGridCard)}
                    </div>
                  ) : (
                    <div className="flex flex-col gap-3">
                      {filteredCatalogItems.map(renderCatalogListRow)}
                    </div>
                  )}
                </section>
              )}

              {filteredCatalogItems.length > 0 && searchItems.length > 0 && (
                <h2 className="text-sm font-semibold text-foreground">Hugging Face</h2>
              )}

              {searchQuery.isLoading ? (
                <div className="flex items-center justify-center py-12">
                  <Spinner />
                </div>
              ) : searchQuery.isError ? (
                <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-separator bg-surface-secondary/20 px-4 py-10 text-center">
                  <Search className="h-6 w-6 text-danger" />
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-foreground">
                      {t("toastSearchFailed")}
                    </p>
                    <p className="text-xs text-muted">
                      {(searchQuery.error as Error)?.message || "Search failed"}
                    </p>
                  </div>
                  <Button size="sm" variant="secondary" onPress={() => searchQuery.refetch()}>
                    {t("toastRetryBtn")}
                  </Button>
                </div>
              ) : searchItems.length === 0 ? (
                filteredCatalogItems.length > 0 ? null : (
                <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-separator bg-surface-secondary/20 px-4 py-10 text-center">
                  <Search className="h-6 w-6 text-muted" />
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-foreground">
                      {t("modelsEmptySearchTitle")}
                    </p>
                    <p className="text-xs text-muted">{t("modelsEmptySearchHint")}</p>
                  </div>
                  {sortBy === "native" && (
                    <Button size="sm" variant="secondary" onPress={() => setSortBy("recommended")}>
                      {t("modelsResetFiltersBtn")}
                    </Button>
                  )}
                </div>
                )
              ) : viewMode === "grid" ? (
                <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
                  {searchItems.map((item) => {
                    const catalogMatch = catalogByRepo.get(item.repo_id.toLowerCase());
                    const installedMatch = findInstalledModel(
                      item.repo_id,
                      catalogMatch?.aliases,
                      item.installed_model_id,
                    );
                    const dl = findDownloadState(item.repo_id, catalogMatch?.aliases);
                    const dlRepo = dl?.repo_id ?? item.repo_id;
                    const compat = item.compatibility ?? undefined;
                    const showWarnTier =
                      compat && (compat.tier === "heavy" || compat.tier === "incompatible");
                    const displayName = catalogMatch?.name ?? shortRepoName(item.repo_id);
                    const taskBadge = t(taskLabelKey(item.task_type ?? "tts"));
                    return (
                      <div
                        key={item.repo_id}
                        className="model-card flex h-full flex-col justify-between gap-3 rounded-xl bg-surface-secondary/20 p-4 transition-[border-color,background-color,box-shadow] hover:bg-surface-secondary/45 focus-within:border-accent/65"
                      >
                        <div className="space-y-2.5">
                          <div className="flex items-start justify-between gap-2">
                            <div className="min-w-0 flex-1">
                              <Tooltip delay={250}>
                                <h3 className="truncate text-sm font-semibold text-foreground">
                                  {displayName}
                                </h3>
                                <Tooltip.Content placement="top">
                                  <p className="font-mono text-[11px]">{item.repo_id}</p>
                                </Tooltip.Content>
                              </Tooltip>
                              <p className="mt-0.5 truncate text-[11px] text-muted">
                                {taskBadge} · {repoOwner(item.repo_id)}
                              </p>
                            </div>
                            <div className="flex shrink-0 items-center gap-1">
                              {item.native_supported && <NativeBadge />}
                              {showWarnTier && compat && (
                                <Chip
                                  size="sm"
                                  variant="soft"
                                  color={compatChipColor(compat.tier)}
                                  className="shrink-0"
                                >
                                  {t(compatLabelKey(compat.tier))}
                                </Chip>
                              )}
                            </div>
                          </div>

                          {compat && compatReasonKey(compat.reason_code) && (
                            <p className="line-clamp-2 min-h-[2.3rem] text-xs leading-relaxed text-muted">
                              {t(compatReasonKey(compat.reason_code)!)}
                            </p>
                          )}

                          <div className="flex items-center justify-between gap-2 pt-1 text-[11px] text-muted">
                            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 tabular-nums">
                              {compat && (
                                <CompatDot tier={compat.tier} reasonCode={compat.reason_code} />
                              )}
                              {item.estimated_ram_bytes ? (
                                <span>RAM ~{formatBytes(item.estimated_ram_bytes)}</span>
                              ) : null}
                              {item.estimated_ram_bytes ? <span>·</span> : null}
                              <span className="inline-flex items-center gap-0.5">
                                <Download className="h-3 w-3" />
                                {formatCompactCount(item.downloads)}
                              </span>
                            </div>
                            <ModelExternalLinks
                              repoId={item.repo_id}
                              githubUrl={catalogMatch?.github_url}
                            />
                          </div>
                        </div>

                        <ModelCardFooter
                          installedRecord={installedMatch}
                          isLoaded={Boolean(installedMatch?.loaded || item.loaded)}
                          downloadState={dl}
                          downloadBusy={downloadBusyRepo === dlRepo}
                          activating={activatingId === installedMatch?.id}
                          loadingStage={installedMatch ? activeModelLoads[installedMatch.id]?.stage : undefined}
                          onInstall={() => openInstallModal({ repoId: item.repo_id })}
                          onLoad={() =>
                            installedMatch &&
                            requestLoadModel(
                              installedMatch,
                              item.estimated_ram_bytes ?? catalogMatch?.estimated_ram_bytes,
                            )
                          }
                          onUnload={() => installedMatch && unloadModel.mutate(installedMatch.id)}
                          onPause={() => void handlePauseDownload(dlRepo)}
                          onResume={() => void handleResumeDownload(dlRepo)}
                          onCancel={() => void handleCancelDownload(dlRepo)}
                        />
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="flex flex-col gap-3">
                  {searchItems.map((item) => {
                    const catalogMatch = catalogByRepo.get(item.repo_id.toLowerCase());
                    const installedMatch = findInstalledModel(
                      item.repo_id,
                      catalogMatch?.aliases,
                      item.installed_model_id,
                    );
                    const dl = findDownloadState(item.repo_id, catalogMatch?.aliases);
                    const dlRepo = dl?.repo_id ?? item.repo_id;
                    const compat = item.compatibility ?? undefined;
                    const showWarnTier =
                      compat && (compat.tier === "heavy" || compat.tier === "incompatible");
                    const displayName = catalogMatch?.name ?? shortRepoName(item.repo_id);
                    const taskBadge = t(taskLabelKey(item.task_type ?? "tts"));
                    return (
                      <div
                        key={item.repo_id}
                        className="model-card flex flex-col gap-3 rounded-xl bg-surface-secondary/20 p-4 transition-[border-color,background-color,box-shadow] hover:bg-surface-secondary/45 focus-within:border-accent/65 md:flex-row md:items-center md:justify-between"
                      >
                        <div className="min-w-0 flex-1 space-y-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <h3 className="text-sm font-semibold text-foreground">{displayName}</h3>
                            {item.native_supported && <NativeBadge />}
                            {showWarnTier && compat && (
                              <Chip
                                size="sm"
                                variant="soft"
                                color={compatChipColor(compat.tier)}
                                className="shrink-0"
                              >
                                {t(compatLabelKey(compat.tier))}
                              </Chip>
                            )}
                            <ModelExternalLinks
                              repoId={item.repo_id}
                              githubUrl={catalogMatch?.github_url}
                            />
                          </div>

                          <p className="truncate text-[11px] text-muted">
                            {taskBadge} · {item.recommended_driver} ·{" "}
                            <span className="font-mono">{item.repo_id}</span>
                          </p>

                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] text-muted tabular-nums">
                            {compat && (
                              <CompatDot tier={compat.tier} reasonCode={compat.reason_code} />
                            )}
                            {item.estimated_ram_bytes ? (
                              <span>RAM ~{formatBytes(item.estimated_ram_bytes)}</span>
                            ) : null}
                            {item.estimated_ram_bytes ? <span>·</span> : null}
                            <span className="inline-flex items-center gap-0.5">
                              <Download className="h-3 w-3" />
                              {formatCompactCount(item.downloads)}
                            </span>
                            {compat && compatReasonKey(compat.reason_code) && (
                              <>
                                <span>·</span>
                                <span>{t(compatReasonKey(compat.reason_code)!)}</span>
                              </>
                            )}
                          </div>
                        </div>

                        <div className="w-full shrink-0 md:w-44">
                          <ModelCardFooter
                            layout="list"
                            installedRecord={installedMatch}
                            isLoaded={Boolean(installedMatch?.loaded || item.loaded)}
                            downloadState={dl}
                            downloadBusy={downloadBusyRepo === dlRepo}
                            activating={activatingId === installedMatch?.id}
                            loadingStage={installedMatch ? activeModelLoads[installedMatch.id]?.stage : undefined}
                            onInstall={() => openInstallModal({ repoId: item.repo_id })}
                            onLoad={() =>
                              installedMatch &&
                              requestLoadModel(
                                installedMatch,
                                item.estimated_ram_bytes ?? catalogMatch?.estimated_ram_bytes,
                              )
                            }
                            onUnload={() =>
                              installedMatch && unloadModel.mutate(installedMatch.id)
                            }
                            onPause={() => void handlePauseDownload(dlRepo)}
                            onResume={() => void handleResumeDownload(dlRepo)}
                            onCancel={() => void handleCancelDownload(dlRepo)}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            /* Curated Popular Catalog Grid */
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-foreground">
                  {t("modelsPopularSectionTitle")}
                </h2>
                <span className="text-xs text-muted">{filteredCatalogItems.length}</span>
              </div>

              {catalogQuery.isLoading ? (
                <div className="flex items-center justify-center py-12">
                  <Spinner />
                </div>
              ) : filteredCatalogItems.length === 0 ? (
                <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-separator bg-surface-secondary/20 px-4 py-10 text-center">
                  <Globe className="h-6 w-6 text-muted" />
                  <p className="text-sm font-medium text-foreground">
                    {t("modelsCatalogEmptyTitle")}
                  </p>
                  <Button
                    size="sm"
                    variant="secondary"
                    onPress={() => {
                      setLangFilter("all");
                      setTaskFilter("all");
                      setSortBy("recommended");
                    }}
                  >
                    {t("modelsResetFiltersBtn")}
                  </Button>
                </div>
              ) : (
                <div className="space-y-6">
                  {groupedCatalogSections.map((section) => (
                    <section key={section.id} className="space-y-3">
                      {section.label && (
                        <div className="flex items-center gap-2 border-b border-separator/70 pb-1.5">
                          <h3 className="text-xs font-semibold uppercase tracking-wide text-foreground/85">
                            {section.label}
                          </h3>
                          <Chip
                            size="sm"
                            variant="soft"
                            color="default"
                            className="h-5 min-w-5 px-1.5 text-[10px]"
                          >
                            {section.items.length}
                          </Chip>
                        </div>
                      )}
                      {viewMode === "grid" ? (
                        <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
                          {section.items.map(renderCatalogGridCard)}
                        </div>
                      ) : (
                        <div className="flex flex-col gap-3">
                          {section.items.map(renderCatalogListRow)}
                        </div>
                      )}
                    </section>
                  ))}
                </div>
              )}
            </div>
          )}
        </Tabs.Panel>

        {/* Installed Tab */}
        <Tabs.Panel id="installed" className="space-y-5 pt-4">
          {downloads.length > 0 && (
            <div className="space-y-3 rounded-xl border border-separator bg-surface-secondary/25 p-4">
              <h2 className="text-sm font-semibold text-foreground">{t("modelsDownloading")}</h2>
              <div className="space-y-3">
                {downloads.map((dl) => {
                  const pct = Math.round(dl.progress * 100);
                  const metrics = formatDownloadMetrics(dl);
                  const isPaused = dl.status === "paused";
                  const canControl = dl.status === "downloading" || isPaused;
                  const busy = downloadBusyRepo === dl.repo_id;
                  return (
                    <div key={dl.repo_id} className="space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-foreground">
                          {shortRepoName(dl.repo_id)}
                          {dl.status === "provisioning"
                            ? ` · ${t("modelsProvisioningEnv")}`
                            : dl.status === "finalizing"
                              ? ` · ${t("modelsFinalizing")}`
                              : isPaused
                                ? ` · ${t("modelsPaused")}`
                                : ""}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono tabular-nums text-muted">
                            {pct}%{metrics ? ` · ${metrics}` : ""}
                          </span>
                          {canControl && (
                            <div className="flex items-center gap-1">
                              <Tooltip delay={300}>
                                <Button
                                  isIconOnly
                                  size="sm"
                                  variant="secondary"
                                  isDisabled={busy}
                                  aria-label={isPaused ? t("modelsResumeBtn") : t("modelsPauseBtn")}
                                  onPress={() =>
                                    void (isPaused
                                      ? handleResumeDownload(dl.repo_id)
                                      : handlePauseDownload(dl.repo_id))
                                  }
                                  className="h-6 w-6 min-w-6"
                                >
                                  {isPaused ? (
                                    <Play className="h-3 w-3" />
                                  ) : (
                                    <Pause className="h-3 w-3" />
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
                                  onPress={() => void handleCancelDownload(dl.repo_id)}
                                  className="h-6 w-6 min-w-6"
                                >
                                  <X className="h-3 w-3" />
                                </Button>
                                <Tooltip.Content>{t("modelsCancelDownloadBtn")}</Tooltip.Content>
                              </Tooltip>
                            </div>
                          )}
                        </div>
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
            </div>
          )}

          {HAS_MODEL_DETAILS && detailModel ? (
            <InstalledModelDetail
              key={detailModel.id}
              model={detailModel}
              catalogItem={catalogByRepo.get(detailModel.hf_repo_id.toLowerCase())}
              actions={renderInstalledModelActions(detailModel)}
              onBack={() => setDetailModelId(null)}
            />
          ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-foreground">{t("installedModels")}</h2>
              <div className="flex flex-wrap items-center gap-2">
                {updatesAvailableCount >= 2 && (
                  <Button
                    size="sm"
                    variant="primary"
                    isPending={updateModelMut.isPending}
                    onPress={handleUpdateAll}
                  >
                    <ArrowUpCircle className="h-3.5 w-3.5" />
                    {t("modelsUpdateAllBtn")} ({updatesAvailableCount})
                  </Button>
                )}
                <Button
                  size="sm"
                  variant="secondary"
                  isDisabled={installedModels.length === 0}
                  isPending={checkUpdatesMut.isPending}
                  onPress={() => checkUpdatesMut.mutate()}
                >
                  <ArrowUpCircle className="h-3.5 w-3.5" />
                  {t("modelsCheckUpdatesBtn")}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  isPending={rescanCacheMut.isPending}
                  onPress={() => rescanCacheMut.mutate()}
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  {t("modelsRescanCacheBtn")}
                </Button>
              </div>
            </div>
            {installedModels.length > 0 ? (
              <div className="space-y-2.5">
                {installedModels.map((m) => {
                  const catalogMatch = catalogByRepo.get(m.hf_repo_id.toLowerCase());
                  const displayName = catalogMatch?.name ?? shortRepoName(m.hf_repo_id);
                  const updateInfo = updatesByModelId.get(m.id);
                  const hasUpdate = Boolean(updateInfo?.has_update);
                  return (
                    <div
                      key={m.id}
                      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-separator bg-surface-secondary/20 px-3 py-3 transition-[border-color,background-color] sm:px-4 hover:border-accent/55 hover:bg-surface-secondary/45 focus-within:border-accent/65"
                    >
                      <div className="min-w-0 flex-1 basis-64 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2">
                          {HAS_MODEL_DETAILS ? (
                            <button
                              type="button"
                              aria-label={t("modelDetailOpen").replace("{name}", displayName)}
                              onClick={() => setDetailModelId(m.id)}
                              className="inline-flex min-w-0 cursor-pointer items-center gap-1 text-sm font-semibold text-foreground hover:text-accent"
                            >
                              <span className="truncate">{displayName}</span>
                              <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                            </button>
                          ) : (
                            <span className="truncate text-sm font-semibold text-foreground">
                              {displayName}
                            </span>
                          )}
                          {m.native_supported && <NativeBadge />}
                          {m.loaded && (
                            <Chip size="sm" variant="soft" color="success">
                              {t("loaded")}
                            </Chip>
                          )}
                          {hasUpdate && updateInfo && (
                            <Chip size="sm" variant="soft" color="accent">
                              {t("modelsUpdateAvailableBadge")}
                              {updateInfo.delta_download_bytes > 0
                                ? ` · ~${formatBytes(updateInfo.delta_download_bytes)}`
                                : ""}
                            </Chip>
                          )}
                          {((m.dependents?.models?.length ?? 0) > 0 ||
                            (m.dependents?.features?.length ?? 0) > 0) && (
                            <Chip size="sm" variant="soft" color="warning">
                              {t("modelsUsedByLabel")}:{" "}
                              {[
                                ...(m.dependents?.features ?? []).map((fid) => {
                                  const b = bundlesQuery.data?.bundles[fid];
                                  return b ? (locale === "vi" ? b.name_vi : b.name_en) : fid;
                                }),
                                ...(m.dependents?.models ?? []).map((rid) => shortRepoName(rid)),
                              ].join(", ")}
                            </Chip>
                          )}
                          <ModelExternalLinks
                            repoId={m.hf_repo_id}
                            githubUrl={catalogMatch?.github_url}
                          />
                        </div>
                        <div className="text-[11px] wrap-anywhere text-muted tabular-nums">
                          {t(taskLabelKey(m.task_type))} · {m.driver_id} ·{" "}
                          {formatBytes(m.size_bytes)} ·{" "}
                          <span className="font-mono">{m.hf_repo_id}</span>
                        </div>
                        {HAS_MODEL_DETAILS && <CopyableId label={t("modelDetailAppId")} value={m.id} />}
                      </div>

                      {renderInstalledModelActions(m)}
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="py-4 text-sm text-muted">{t("noModels")}</p>
            )}
          </div>
          )}
        </Tabs.Panel>

        {/* Runtime Engines Tab */}
        <Tabs.Panel id="runtime" className="space-y-4 pt-4">
          <div className="flex items-start gap-2.5">
            <Plug className="mt-0.5 h-5 w-5 shrink-0 text-accent" />
            <div>
              <h2 className="text-sm font-semibold text-foreground">{t("adaptersTitle")}</h2>
              <p className="mt-0.5 text-xs text-muted">{t("adaptersSubtitle")}</p>
            </div>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {groupAdaptersByFamily(adaptersList).map((group) => {
              if (group.items.length >= 2) {
                const compatCount = group.items.filter((ad) => ad.compatible ?? true).length;
                const readyCount = group.items.filter(
                  (ad) => (ad.compatible ?? true) && ad.env_ready,
                ).length;
                const summaryColor =
                  compatCount === 0 ? "warning" : readyCount > 0 ? "success" : "default";
                const summaryLabel =
                  compatCount === 0
                    ? t("adapterStatusOtherOs")
                    : readyCount > 0
                      ? `${readyCount}/${compatCount}`
                      : t("adapterStatusAuto");

                return (
                  <div
                    key={group.id}
                    className={`space-y-2 rounded-xl border border-separator bg-surface-secondary/25 p-3 text-xs ${
                      compatCount === 0 ? "opacity-60" : ""
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-semibold text-foreground">{group.label}</span>
                      <Chip size="sm" variant="soft" color={summaryColor} className="shrink-0">
                        {summaryLabel}
                      </Chip>
                    </div>
                    <div className="divide-y divide-separator/60">
                      {group.items.map((ad) => {
                        const isCompatible = ad.compatible ?? true;
                        const statusColor = !isCompatible
                          ? "warning"
                          : ad.env_ready
                            ? "success"
                            : "default";
                        const statusLabel = !isCompatible
                          ? t("adapterStatusOtherOs")
                          : ad.env_ready
                            ? t("adapterStatusReady")
                            : t("adapterStatusAuto");
                        const taskLabel = ad.task === "both" ? "TTS · STT" : ad.task.toUpperCase();
                        const accels = ad.supported_accelerators ?? [];
                        const { variantLabel } = resolveAdapterFamily(ad);

                        return (
                          <div
                            key={ad.id}
                            className={`flex items-center justify-between gap-2 py-1.5 first:pt-0 last:pb-0 ${
                              !isCompatible ? "opacity-60" : ""
                            }`}
                          >
                            <div className="min-w-0">
                              <div className="truncate font-medium text-foreground">
                                {variantLabel}
                              </div>
                              <div className="flex flex-wrap items-center gap-1 text-[11px] text-muted">
                                <span>{taskLabel}</span>
                                {isCompatible && accels.length > 0 && (
                                  <>
                                    <span>·</span>
                                    <span className="font-mono uppercase text-foreground/80">
                                      {accels.join("/")}
                                    </span>
                                  </>
                                )}
                              </div>
                            </div>
                            <div className="flex shrink-0 items-center gap-1">
                              <Chip size="sm" variant="soft" color={statusColor}>
                                {statusLabel}
                              </Chip>
                              {!ad.is_builtin && (
                                <Button
                                  isIconOnly
                                  size="sm"
                                  variant="ghost"
                                  aria-label={t("deleteBtn")}
                                  onPress={() => deleteAdapterMutation.mutate(ad.id)}
                                  className="text-danger"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </Button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              }

              const ad = group.items[0];
              const isCompatible = ad.compatible ?? true;
              const statusColor = !isCompatible
                ? "warning"
                : ad.env_ready
                  ? "success"
                  : "default";
              const statusLabel = !isCompatible
                ? t("adapterStatusOtherOs")
                : ad.env_ready
                  ? t("adapterStatusReady")
                  : t("adapterStatusAuto");
              const taskLabel = ad.task === "both" ? "TTS · STT" : ad.task.toUpperCase();
              const accels = ad.supported_accelerators ?? [];

              return (
                <div
                  key={ad.id}
                  className={`flex items-start justify-between gap-2 rounded-xl border border-separator bg-surface-secondary/25 px-3 py-2.5 text-xs ${
                    !isCompatible ? "opacity-60" : ""
                  }`}
                >
                  <div className="min-w-0 space-y-1">
                    <div className="truncate font-medium text-foreground">{ad.name}</div>
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
                      <span>{taskLabel}</span>
                      <span>·</span>
                      <span>
                        {ad.is_builtin ? t("adapterBuiltinBadge") : t("adapterCustomBadge")}
                      </span>
                      {isCompatible && accels.length > 0 && (
                        <>
                          <span>·</span>
                          <span className="font-mono uppercase text-foreground/80">
                            {accels.join("/")}
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-1">
                    <Chip size="sm" variant="soft" color={statusColor}>
                      {statusLabel}
                    </Chip>
                    {!ad.is_builtin && (
                      <Button
                        isIconOnly
                        size="sm"
                        variant="ghost"
                        aria-label={t("deleteBtn")}
                        onPress={() => deleteAdapterMutation.mutate(ad.id)}
                        className="text-danger"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Imports read a folder on the engine host, which server users cannot reach. */}
          {!serverMode && (
            <div className="space-y-3 border-t border-separator pt-4">
              <p className="text-xs font-medium text-muted">
                {t("adapterCustomSectionTitle")}
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <Input
                  fullWidth
                  variant="secondary"
                  aria-label={t("adapterPathPlaceholder")}
                  value={adapterSourceDir}
                  onChange={(e) => setAdapterSourceDir(e.target.value)}
                  placeholder={t("adapterPathPlaceholder")}
                  className="min-w-56 flex-1"
                />
                <Button
                  variant="primary"
                  isDisabled={!adapterSourceDir.trim() || !adapterApproved}
                  isPending={importAdapterMutation.isPending}
                  onPress={() => importAdapterMutation.mutate()}
                >
                  {t("adapterImportBtn")}
                </Button>
              </div>
              <Checkbox isSelected={adapterApproved} onChange={setAdapterApproved}>
                <Checkbox.Content>
                  <Checkbox.Control>
                    <Checkbox.Indicator />
                  </Checkbox.Control>
                  {t("adapterApprove")}
                </Checkbox.Content>
              </Checkbox>
            </div>
          )}
        </Tabs.Panel>
      </Tabs>
        </Card.Content>
      </Card>

      {/* Click-to-Confirm Install Modal */}
      <Modal.Backdrop
        variant="blur"
        isOpen={modalTarget !== null}
        onOpenChange={(open) => {
          if (!open) closeInstallModal();
        }}
      >
        <Modal.Container placement="center" size="md">
          <Modal.Dialog className="sm:max-w-lg">
            <Modal.CloseTrigger />
            <Modal.Header>
              <Modal.Icon className="bg-accent-soft text-accent-soft-foreground">
                <Download className="size-5" />
              </Modal.Icon>
              <Modal.Heading>{t("installModalTitle")}</Modal.Heading>
              {modalTarget && (
                <p className="mt-0.5 truncate text-xs text-muted">{modalTarget.repoId}</p>
              )}
            </Modal.Header>

            <Modal.Body className="space-y-4">
              {inspectMutation.isPending && (
                <div className="flex flex-col items-center justify-center gap-3 py-8 text-center">
                  <Spinner />
                  <p className="text-xs text-muted">{t("installModalChecking")}</p>
                </div>
              )}

              {inspected && !inspectMutation.isPending && (
                <>
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-foreground">
                        {modalTarget?.displayName || shortRepoName(inspected.repo_id)}
                      </span>
                      <Chip size="sm" variant="soft" color="default">
                        {t(taskLabelKey(inspected.task_type))}
                      </Chip>
                    </div>
                    {modalTarget?.description && (
                      <p className="text-xs text-muted">{modalTarget.description}</p>
                    )}
                  </div>

                  {/* Size, RAM & Compatibility Summary Grid */}
                  <div className="grid grid-cols-3 gap-2.5">
                    <div className="rounded-xl border border-separator bg-surface-secondary/50 p-3">
                      <div className="text-[11px] text-muted">{t("installModalDiskLabel")}</div>
                      <div className="mt-1 text-sm font-semibold text-foreground">
                        {formatBytes(inspected.estimated_disk_bytes)}
                      </div>
                      {(selectedDriverVenvBytes > 0 || installDiskAssessment) && (
                        <div className="mt-0.5 space-y-0.5 text-[10px] text-muted tabular-nums">
                          {selectedDriverVenvBytes > 0 && (
                            <div>
                              {t("diskGuardVenvShort").replace(
                                "{size}",
                                formatBytes(selectedDriverVenvBytes),
                              )}
                            </div>
                          )}
                          {installDiskAssessment && (
                            <div>
                              {t("diskGuardAvailableLabel")}:{" "}
                              {formatBytes(installDiskAssessment.available_bytes)}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl border border-separator bg-surface-secondary/50 p-3">
                      <div className="text-[11px] text-muted">{t("installModalRamLabel")}</div>
                      <div className="mt-1 text-sm font-semibold text-foreground">
                        ~{formatBytes(inspected.estimated_ram_bytes)}
                      </div>
                      {hardware && (
                        <div className="mt-0.5 text-[10px] text-muted">
                          {t("installModalHostRam")}: {formatBytes(hardware.total_ram_bytes)}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl border border-separator bg-surface-secondary/50 p-3">
                      <div className="text-[11px] text-muted">{t("installModalFitLabel")}</div>
                      <div className="mt-1">
                        {inspected.compatibility ? (
                          <Chip
                            size="sm"
                            variant="soft"
                            color={compatChipColor(inspected.compatibility.tier)}
                          >
                            {t(compatLabelKey(inspected.compatibility.tier))}
                          </Chip>
                        ) : (
                          <span className="text-xs font-medium text-foreground">—</span>
                        )}
                      </div>
                    </div>
                  </div>

                  {inspected.compatibility?.tier === "heavy" && (
                    <Alert status="warning">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Description>{t("installModalHeavyWarning")}</Alert.Description>
                      </Alert.Content>
                    </Alert>
                  )}

                  {inspected.compatibility?.tier === "incompatible" && (
                    <Alert status="danger">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Description>
                          {compatReasonKey(inspected.compatibility.reason_code)
                            ? t(compatReasonKey(inspected.compatibility.reason_code)!)
                            : t("compatIncompatible")}
                        </Alert.Description>
                      </Alert.Content>
                    </Alert>
                  )}

                  {installDiskAssessment?.level === "danger" && (
                    <Alert status="danger">
                      <Alert.Indicator />
                      <Alert.Content className="space-y-2">
                        <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                          <HardDrive className="h-4 w-4" />
                          {t("diskGuardDangerTitle")}
                        </Alert.Title>
                        <Alert.Description className="text-xs">
                          {formatDiskGuardMessage(
                            t("diskGuardDangerBody"),
                            installDiskAssessment,
                            formatBytes,
                          )}
                        </Alert.Description>
                        <Checkbox isSelected={diskRiskApproved} onChange={setDiskRiskApproved}>
                          <Checkbox.Content className="text-xs">
                            <Checkbox.Control>
                              <Checkbox.Indicator />
                            </Checkbox.Control>
                            {t("diskGuardAckCheckbox")}
                          </Checkbox.Content>
                        </Checkbox>
                      </Alert.Content>
                    </Alert>
                  )}

                  {installDiskAssessment?.level === "warning" && (
                    <Alert status="warning">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                          <HardDrive className="h-4 w-4" />
                          {t("diskGuardWarnTitle")}
                        </Alert.Title>
                        <Alert.Description className="text-xs">
                          {formatDiskGuardMessage(
                            t("diskGuardWarnBody"),
                            installDiskAssessment,
                            formatBytes,
                          )}
                        </Alert.Description>
                      </Alert.Content>
                    </Alert>
                  )}

                  {/* Gated Hugging Face Repository Warning */}
                  {inspected.gated_requirement && (
                    <Alert
                      status={inspected.gated_requirement.token_configured ? "warning" : "danger"}
                    >
                      <Alert.Indicator />
                      <Alert.Content className="space-y-2">
                        <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                          <Lock className="h-4 w-4" />
                          {t("installModalGatedTitle")}
                        </Alert.Title>
                        <Alert.Description className="text-xs">
                          {(inspected.gated_requirement.token_configured
                            ? t("installModalGatedTokenReadyDesc")
                            : t("installModalGatedMissingTokenDesc")
                          ).replace("{repo}", inspected.gated_requirement.gated_repo_id)}{" "}
                          <button
                            type="button"
                            className="underline underline-offset-2 hover:text-foreground"
                            onClick={() =>
                              void openExternalUrl(inspected.gated_requirement!.gated_repo_url)
                            }
                          >
                            {inspected.gated_requirement.gated_repo_id}
                          </button>
                        </Alert.Description>
                        {!inspected.gated_requirement.token_configured && (
                          <div className="space-y-2 pt-0.5">
                            <div className="flex flex-wrap items-center gap-2">
                              {inspected.gated_requirement.recommended_ungated_repo_id && (
                                <Button
                                  size="sm"
                                  variant="primary"
                                  onPress={() =>
                                    openInstallModal({
                                      repoId:
                                        inspected.gated_requirement!.recommended_ungated_repo_id!,
                                    })
                                  }
                                >
                                  {t("installModalGatedSwitchUngated").replace(
                                    "{name}",
                                    shortRepoName(
                                      inspected.gated_requirement.recommended_ungated_repo_id,
                                    ),
                                  )}
                                </Button>
                              )}
                              <Button
                                size="sm"
                                variant="secondary"
                                onPress={() => {
                                  closeInstallModal();
                                  useNavStore.getState().setActiveTab("settings");
                                }}
                              >
                                {t("installModalGatedOpenSettings")}
                              </Button>
                            </div>
                            <Checkbox isSelected={gatedApproved} onChange={setGatedApproved}>
                              <Checkbox.Content>
                                <Checkbox.Control>
                                  <Checkbox.Indicator />
                                </Checkbox.Control>
                                {t("installModalGatedAck")}
                              </Checkbox.Content>
                            </Checkbox>
                          </div>
                        )}
                      </Alert.Content>
                    </Alert>
                  )}

                  {/* Security Assessment */}
                  {inspected.security.requires_trust_remote_code ? (
                    <Alert status="danger">
                      <Alert.Indicator />
                      <Alert.Content className="space-y-2">
                        <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                          <ShieldAlert className="h-4 w-4" />
                          {t("hfRemoteCodeBadge")}
                        </Alert.Title>
                        <Alert.Description className="text-xs">
                          {t("hfRemoteCodeWarning")}
                          {inspected.security.python_files.length > 0 && (
                            <span className="mt-1 block font-mono text-[11px] opacity-80">
                              {inspected.security.python_files.slice(0, 4).join(", ")}
                            </span>
                          )}
                        </Alert.Description>
                        <Checkbox isSelected={remoteApproved} onChange={setRemoteApproved}>
                          <Checkbox.Content>
                            <Checkbox.Control>
                              <Checkbox.Indicator />
                            </Checkbox.Control>
                            {t("hfApproveRemoteCode")}
                          </Checkbox.Content>
                        </Checkbox>
                      </Alert.Content>
                    </Alert>
                  ) : inspected.security.badge === "pickle_warning" ? (
                    <Alert status="warning">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Title className="text-xs font-semibold">
                          {t("hfPickleBadge")}
                        </Alert.Title>
                        <Alert.Description className="text-xs">
                          {t("installModalPickleDesc")}
                        </Alert.Description>
                      </Alert.Content>
                    </Alert>
                  ) : (
                    <div className="flex items-center gap-2.5 rounded-xl border border-separator bg-surface-secondary/40 px-3.5 py-2.5 text-xs">
                      <ShieldCheck className="h-4 w-4 shrink-0 text-success" />
                      <div>
                        <span className="font-medium text-foreground">{t("hfSafeBadge")}</span>
                        <span className="mx-1.5 text-muted">·</span>
                        <span className="text-muted">{t("installModalSafeDesc")}</span>
                      </div>
                    </div>
                  )}

                  {/* Collapsible Advanced Engine Driver Selector */}
                  <Disclosure isExpanded={advancedOpen} onExpandedChange={setAdvancedOpen}>
                    <Disclosure.Heading>
                      <Button
                        slot="trigger"
                        variant="ghost"
                        size="sm"
                        className="px-0 text-xs text-muted"
                      >
                        <span>{t("advancedOptions")}</span>
                        <ChevronDown
                          className={`h-3.5 w-3.5 transition-transform ${advancedOpen ? "rotate-180" : ""}`}
                        />
                      </Button>
                    </Disclosure.Heading>
                    <Disclosure.Content>
                      <Disclosure.Body className="pt-2">
                        <div className="flex flex-col gap-2">
                          <Label>{t("installModalDriverLabel")}</Label>
                          <Select
                            fullWidth
                            variant="secondary"
                            aria-label={t("installModalDriverLabel")}
                            value={driverChoice || null}
                            onChange={(val) => {
                              setDriverChoice(val ? String(val) : "");
                              setDiskRiskApproved(false);
                            }}
                          >
                            <Select.Trigger>
                              <Select.Value />
                              <Select.Indicator />
                            </Select.Trigger>
                            <Select.Popover>
                              <ListBox>
                                {inspected.supported_drivers.map((drv) => (
                                  <ListBox.Item key={drv} id={drv} textValue={drv}>
                                    {drv}
                                    <ListBox.ItemIndicator />
                                  </ListBox.Item>
                                ))}
                              </ListBox>
                            </Select.Popover>
                          </Select>
                        </div>
                      </Disclosure.Body>
                    </Disclosure.Content>
                  </Disclosure>
                </>
              )}
            </Modal.Body>

            <Modal.Footer>
              <Button slot="close" variant="secondary">
                {t("installModalCancelBtn")}
              </Button>
              <Button
                variant="primary"
                isDisabled={
                  !inspected ||
                  inspectMutation.isPending ||
                  installBlockedBySecurity ||
                  installBlockedByCompat ||
                  installBlockedByDisk ||
                  installBlockedByGated
                }
                isPending={installMutation.isPending}
                onPress={() => installMutation.mutate()}
              >
                <Download className="h-4 w-4" />
                {t("installModalConfirmBtn")}
              </Button>
            </Modal.Footer>
          </Modal.Dialog>
        </Modal.Container>
      </Modal.Backdrop>

      {/* Dependency-Aware Bundle Install Modal */}
      <BundleInstallModal
        isOpen={bundlePromptRepos !== null}
        onClose={() => setBundlePromptRepos(null)}
        repoIds={bundlePromptRepos?.repoIds ?? null}
        title={bundlePromptRepos?.title}
        bundleReadiness={bundlesQuery.data?.bundles}
        bundleDiskSpace={bundlesQuery.data?.disk_space}
      />

      {/* Model Delete Confirmation Modal */}
      <Modal.Backdrop
        variant="blur"
        isOpen={deleteConfirmModel !== null}
        onOpenChange={(open) => {
          if (!open) setDeleteConfirmModel(null);
        }}
      >
        <Modal.Container placement="center" size="sm">
          <Modal.Dialog className="sm:max-w-md">
            <Modal.CloseTrigger />
            {(() => {
              const depFeatures = deleteConfirmModel?.dependents?.features ?? [];
              const depModels = deleteConfirmModel?.dependents?.models ?? [];
              const hasDependents = depFeatures.length > 0 || depModels.length > 0;
              const sameDriverCount = deleteConfirmModel
                ? installedModels.filter((x) => x.driver_id === deleteConfirmModel.driver_id).length
                : 0;
              const willCleanVenv = Boolean(
                deleteConfirmModel &&
                  deleteConfirmModel.runtime !== "native" &&
                  sameDriverCount <= 1,
              );
              return (
                <>
                  <Modal.Header>
                    <Modal.Icon
                      className={
                        hasDependents
                          ? "bg-warning-soft text-warning"
                          : "bg-danger-soft text-danger"
                      }
                    >
                      {hasDependents ? (
                        <ShieldAlert className="size-5" />
                      ) : (
                        <Trash2 className="size-5" />
                      )}
                    </Modal.Icon>
                    <Modal.Heading>
                      {hasDependents
                        ? t("modelsDeleteWarnTitle")
                        : t("modelsDeleteConfirmTitle")}
                    </Modal.Heading>
                    {deleteConfirmModel && (
                      <p className="mt-0.5 text-xs text-muted">
                        {shortRepoName(deleteConfirmModel.hf_repo_id)}
                      </p>
                    )}
                  </Modal.Header>
                  <Modal.Body className="space-y-3 text-xs">
                    {deleteConfirmModel && (
                      <p className="leading-relaxed text-muted">
                        {deleteConfirmModel.size_bytes > 0
                          ? t("modelsDeleteConfirmBody").replace(
                              "{size}",
                              formatBytes(deleteConfirmModel.size_bytes),
                            )
                          : t("modelsDeleteConfirmBodyNoSize")}
                      </p>
                    )}
                    {willCleanVenv && deleteConfirmModel && (
                      <p className="rounded-lg border border-separator bg-surface-secondary/50 px-3 py-2 leading-relaxed text-muted">
                        {t("modelsDeleteVenvNote").replace(
                          "{driver}",
                          deleteConfirmModel.driver_id,
                        )}
                      </p>
                    )}
                    {hasDependents && (
                      <>
                        <p className="leading-relaxed text-muted">{t("modelsDeleteWarnBody")}</p>
                        <div className="space-y-1 rounded-xl border border-separator bg-surface-secondary/50 p-3">
                          {depFeatures.map((fid) => {
                            const b = bundlesQuery.data?.bundles[fid];
                            return (
                              <div key={fid} className="font-medium text-foreground">
                                • {b ? (locale === "vi" ? b.name_vi : b.name_en) : fid}
                              </div>
                            );
                          })}
                          {depModels.map((rid) => (
                            <div key={rid} className="font-medium text-foreground">
                              • {shortRepoName(rid)}
                            </div>
                          ))}
                        </div>
                      </>
                    )}
                  </Modal.Body>
                  <Modal.Footer>
                    <Button slot="close" variant="secondary">
                      {t("installModalCancelBtn")}
                    </Button>
                    <Button
                      variant="danger"
                      isPending={deleteModel.isPending}
                      onPress={() => {
                        if (deleteConfirmModel) deleteModel.mutate(deleteConfirmModel.id);
                      }}
                    >
                      <Trash2 className="h-4 w-4" />
                      {hasDependents
                        ? t("modelsDeleteWarnConfirm")
                        : t("modelsDeleteConfirmBtn")}
                    </Button>
                  </Modal.Footer>
                </>
              );
            })()}
          </Modal.Dialog>
        </Modal.Container>
      </Modal.Backdrop>
      <MemoryGuardConfirmModal
        isOpen={pendingLoadConfirm !== null}
        assessment={pendingLoadConfirm?.assessment ?? null}
        actionLabel={t("loadModel")}
        onCancel={() => setPendingLoadConfirm(null)}
        onConfirm={() => {
          const id = pendingLoadConfirm?.modelId;
          setPendingLoadConfirm(null);
          if (id) loadModel.mutate(id);
        }}
      />
      <Modal.Backdrop
        variant="blur"
        isOpen={pendingDiskUpdateConfirm !== null}
        onOpenChange={(open) => {
          if (!open) {
            setPendingDiskUpdateConfirm(null);
            setUpdateDiskRiskApproved(false);
          }
        }}
      >
        <Modal.Container placement="center" size="sm">
          <Modal.Dialog className="sm:max-w-md">
            <Modal.CloseTrigger />
            <Modal.Header>
              <Modal.Icon className="bg-danger-soft text-danger">
                <HardDrive className="size-5" />
              </Modal.Icon>
              <Modal.Heading>{t("diskGuardUpdateConfirmTitle")}</Modal.Heading>
              {pendingDiskUpdateConfirm && (
                <p className="mt-0.5 text-xs text-muted">
                  {pendingDiskUpdateConfirm.items
                    .map((item) => shortRepoName(item.repo_id))
                    .join(", ")}
                </p>
              )}
            </Modal.Header>
            <Modal.Body className="space-y-3 text-xs">
              {pendingDiskUpdateConfirm && (
                <Alert status="danger">
                  <Alert.Indicator />
                  <Alert.Content className="space-y-2">
                    <Alert.Title className="text-xs font-semibold">
                      {t("diskGuardDangerTitle")}
                    </Alert.Title>
                    <Alert.Description className="text-xs">
                      {formatDiskGuardMessage(
                        t("diskGuardDangerBody"),
                        pendingDiskUpdateConfirm.assessment,
                        formatBytes,
                      )}
                    </Alert.Description>
                    <Checkbox
                      isSelected={updateDiskRiskApproved}
                      onChange={setUpdateDiskRiskApproved}
                    >
                      <Checkbox.Content className="text-xs">
                        <Checkbox.Control>
                          <Checkbox.Indicator />
                        </Checkbox.Control>
                        {t("diskGuardAckCheckbox")}
                      </Checkbox.Content>
                    </Checkbox>
                  </Alert.Content>
                </Alert>
              )}
            </Modal.Body>
            <Modal.Footer>
              <Button slot="close" variant="secondary">
                {t("installModalCancelBtn")}
              </Button>
              <Button
                variant="danger"
                isDisabled={!updateDiskRiskApproved}
                onPress={() => {
                  const items = pendingDiskUpdateConfirm?.items ?? [];
                  setPendingDiskUpdateConfirm(null);
                  setUpdateDiskRiskApproved(false);
                  for (const item of items) {
                    updateModelMut.mutate(item);
                  }
                }}
              >
                <ArrowUpCircle className="h-4 w-4" />
                {t("diskGuardUpdateConfirmBtn")}
              </Button>
            </Modal.Footer>
          </Modal.Dialog>
        </Modal.Container>
      </Modal.Backdrop>
    </div>
  );
}

function ModelCardFooter({
  layout = "grid",
  installedRecord,
  isLoaded,
  downloadState,
  downloadBusy = false,
  activating,
  loadingStage,
  onInstall,
  onLoad,
  onUnload,
  onPause,
  onResume,
  onCancel,
}: {
  layout?: "grid" | "list";
  installedRecord?: InstalledModel;
  isLoaded: boolean;
  downloadState?: DownloadProgressItem;
  downloadBusy?: boolean;
  activating: boolean;
  loadingStage?: "provisioning" | "loading";
  onInstall: () => void;
  onLoad: () => void;
  onUnload: () => void;
  onPause?: () => void;
  onResume?: () => void;
  onCancel?: () => void;
}) {
  const { t } = useT();
  const isList = layout === "list";

  if (downloadState) {
    const pct = Math.round(downloadState.progress * 100);
    const metrics = formatDownloadMetrics(downloadState);
    const isPaused = downloadState.status === "paused";
    const canControl = downloadState.status === "downloading" || isPaused;
    return (
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <Label className={`text-xs ${isPaused ? "text-amber-500" : ""}`}>
            {downloadState.status === "provisioning"
              ? t("modelsProvisioningEnv")
              : downloadState.status === "finalizing"
                ? t("modelsFinalizing")
                : isPaused
                  ? t("modelsPaused")
                  : t("modelsDownloading")}
          </Label>
          <div className="flex items-center gap-1">
            <span className="font-mono font-medium tabular-nums text-foreground">{pct}%</span>
            {canControl && (onPause || onResume || onCancel) && (
              <>
                {(isPaused ? onResume : onPause) && (
                  <Tooltip delay={300}>
                    <Button
                      isIconOnly
                      size="sm"
                      variant="secondary"
                      isDisabled={downloadBusy}
                      aria-label={isPaused ? t("modelsResumeBtn") : t("modelsPauseBtn")}
                      onPress={isPaused ? onResume : onPause}
                      className="h-6 w-6 min-w-6"
                    >
                      {isPaused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
                    </Button>
                    <Tooltip.Content>
                      {isPaused ? t("modelsResumeBtn") : t("modelsPauseBtn")}
                    </Tooltip.Content>
                  </Tooltip>
                )}
                {onCancel && (
                  <Tooltip delay={300}>
                    <Button
                      isIconOnly
                      size="sm"
                      variant="danger-soft"
                      isDisabled={downloadBusy}
                      aria-label={t("modelsCancelDownloadBtn")}
                      onPress={onCancel}
                      className="h-6 w-6 min-w-6"
                    >
                      <X className="h-3 w-3" />
                    </Button>
                    <Tooltip.Content>{t("modelsCancelDownloadBtn")}</Tooltip.Content>
                  </Tooltip>
                )}
              </>
            )}
          </div>
        </div>
        <ProgressBar
          aria-label={downloadState.repo_id}
          value={pct}
          color={isPaused ? "warning" : "accent"}
          size="sm"
        >
          <ProgressBar.Track>
            <ProgressBar.Fill />
          </ProgressBar.Track>
        </ProgressBar>
        {metrics && (
          <p className="text-right font-mono text-[11px] tabular-nums text-muted">{metrics}</p>
        )}
      </div>
    );
  }

  if (installedRecord) {
    const isLoadingNow = activating || Boolean(loadingStage);
    const loadLabel =
      loadingStage === "provisioning"
        ? t("modelsProvisioningEnv")
        : loadingStage === "loading"
          ? t("modelsLoadingWeights")
          : t("loadModel");
    return (
      <div
        className={
          isList
            ? "flex flex-row items-center justify-between gap-2 md:flex-col md:items-end md:gap-2"
            : "flex items-center justify-between gap-2 border-t border-separator/60 pt-2.5"
        }
      >
        <span className="inline-flex items-center gap-1 text-xs font-medium text-success">
          <CheckCircle2 className="h-3.5 w-3.5" />
          {t("modelsInstalledBadge")}
        </span>
        {isLoaded ? (
          <Button size="sm" variant="secondary" isPending={activating} onPress={onUnload}>
            <Square className="h-3 w-3" />
            {t("unloadModel")}
          </Button>
        ) : (
          <Button size="sm" variant="secondary" isPending={isLoadingNow} onPress={onLoad}>
            {!isLoadingNow && <Play className="h-3 w-3" />}
            {loadLabel}
          </Button>
        )}
      </div>
    );
  }

  return (
    <div
      className={
        isList
          ? "flex items-center justify-end"
          : "flex items-center justify-end border-t border-separator/60 pt-2.5"
      }
    >
      <Button size="sm" variant="primary" onPress={onInstall}>
        <Download className="h-3.5 w-3.5" />
        {t("modelsInstallBtn")}
      </Button>
    </div>
  );
}
