// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "@heroui/react";
import { create } from "zustand";

import { translate } from "../app/i18n";
import { clearStartupClientErrors, recordClientError } from "./bugReport";
import { refreshSession } from "./session";
import type {
  BundleDiskSpaceInfo,
  DiskSpaceAssessment,
  DiskSpaceSnapshot,
} from "./diskGuard";

/** The web build is served from the same origin as the engine API; desktop talks to a local port. */
export const DEFAULT_ENGINE_URL =
  import.meta.env.VITE_WEB_APP === "true"
    ? window.location.origin
    : "http://127.0.0.1:6868";

export interface HardwareProfile {
  os: string;
  arch: string;
  accelerators: string[];
  preferred_device: string;
  preferred_drivers: string[];
  total_ram_bytes: number;
  available_ram_bytes: number;
  vram_bytes: number | null;
  recommended_slot_mode: "dual" | "single";
}

export type PerformanceMode = "eco" | "balanced" | "max";

export interface SystemStatus {
  status: string;
  hardware: HardwareProfile;
  memory: {
    total_bytes: number;
    available_bytes: number;
    used_bytes: number;
    percent: number;
    app_rss_bytes?: number;
  };
  cpu?: {
    percent: number;
  };
  stats?: {
    installed_models_count: number;
    total_generations: number;
    total_audio_seconds: number;
    total_music_tracks: number;
    total_voices: number;
    stt_jobs_completed: number;
  };
  config?: {
    hf_home: string;
    data_dir: string;
    lan_mode: boolean;
    idle_unload_sec: number;
    performance_mode?: PerformanceMode;
  };
  pool: {
    slot_mode: "dual" | "single";
    idle_unload_sec: number;
    slots: Record<
      string,
      {
        model_id: string;
        hf_repo_id: string;
        task_type: string;
        driver_id: string;
        idle_sec: number;
      }
    >;
  };
  jobs: Array<{
    id: string;
    job_type: string;
    priority: number;
    status: string;
    progress: number;
    error_message: string | null;
    meta?: {
      repo_id?: string;
      repo_ids?: string[];
      workers_used?: number;
    };
  }>;
}

export type CompatibilityTier = "optimal" | "compatible" | "heavy" | "incompatible";

export type CompatibilityReasonCode =
  | "mlx_apple_silicon"
  | "gpu_accelerated"
  | "gguf_fast_cpu"
  | "compatible_device"
  | "heavy_ram"
  | "requires_apple_silicon"
  | "requires_cuda_gpu"
  | "unsupported_os"
  | "non_audio_task"
  | "unsupported_format";

export interface ModelCompatibility {
  tier: CompatibilityTier;
  compatible: boolean;
  smooth: boolean;
  reason_code: CompatibilityReasonCode;
  estimated_ram_bytes: number;
  device_budget_bytes: number;
}

export interface HardwareSummary {
  os: string;
  arch: string;
  os_label: string;
  device_label: string;
  accelerators: string[];
  recommended_backends: string[];
  total_ram_bytes: number;
  available_ram_bytes: number;
  vram_bytes: number | null;
}

export type ModelTaskType = "tts" | "stt" | "music" | "stem" | "svc";
export type CatalogTaskFilter = ModelTaskType | "music_suite";

export interface CatalogModelItem {
  repo_id: string;
  aliases?: string[];
  name: string;
  task_type: ModelTaskType;
  summary_vi: string;
  summary_en: string;
  languages: string[];
  capabilities: string[];
  requires_tasks?: string[];
  recommended_driver: string;
  estimated_disk_bytes: number;
  estimated_ram_bytes: number;
  featured: boolean;
  native_supported?: boolean;
  native_runtime?: "onnx" | "gguf" | "whisper" | "tinyasr" | null;
  requires_hf_token?: boolean;
  gated_repo_id?: string | null;
  recommended_ungated_repo_id?: string | null;
  github_url?: string | null;
  compatibility: ModelCompatibility;
  installed: boolean;
  installed_model_id: string | null;
  loaded: boolean;
  downloads?: number;
  likes?: number;
  usage_count?: number;
  supports_emotions?: boolean;
  model_family?: string;
  model_family_label?: string;
}

export interface BundleCandidateItem {
  repo_id: string;
  name: string;
  estimated_disk_bytes: number;
  estimated_ram_bytes: number;
  capabilities: string[];
  tier: CompatibilityTier;
  recommended_driver?: string;
  native_supported?: boolean;
}

export interface BundleMissingRequirement {
  task: ModelTaskType;
  required_capabilities: string[];
  default_repo_id: string | null;
  candidates: BundleCandidateItem[];
}

export interface FeatureBundleReadiness {
  id: string;
  name_en: string;
  name_vi: string;
  ready: boolean;
  missing_requirements: BundleMissingRequirement[];
  total_missing_bytes: number;
}

export interface BundlesResponse {
  hardware: HardwareSummary;
  bundles: Record<string, FeatureBundleReadiness>;
  disk_space?: BundleDiskSpaceInfo | null;
}

export interface MusicStemEntry {
  name: string;
  filename: string;
  available: boolean;
  audio_url: string | null;
}

export interface MusicTrackItem {
  id: string;
  title: string;
  mode: "create" | "cover" | "repaint" | "stems" | "voice_swap";
  parent_track_id: string | null;
  model_id: string | null;
  voice_id: string | null;
  prompt: string;
  lyrics: string;
  style_tags: string;
  instrumental: boolean;
  language: string | null;
  bpm: number | null;
  musical_key: string | null;
  duration_sec: number;
  sample_rate: number;
  seed: number | null;
  filename: string;
  audio_url: string;
  audio_path: string;
  stems: Record<string, MusicStemEntry>;
  created_at: string;
}

export interface HFInspectResult {
  repo_id: string;
  revision_sha: string;
  pipeline_tag: string | null;
  task_type: ModelTaskType | "unknown";
  recommended_driver: string;
  supported_drivers: string[];
  estimated_disk_bytes: number;
  estimated_ram_bytes: number;
  files_count: number;
  security: {
    badge: "verified_safe" | "requires_remote_code" | "pickle_warning";
    requires_trust_remote_code: boolean;
    has_pickle_weights: boolean;
    python_files: string[];
    summary: string;
  };
  compatibility?: ModelCompatibility;
  disk_space?: DiskSpaceAssessment | null;
  gated_requirement?: {
    gated_repo_id: string;
    gated_repo_url: string;
    token_configured: boolean;
    recommended_ungated_repo_id?: string | null;
  } | null;
  driver_venv_bytes_map?: Record<string, number>;
  tags: string[];
}

export interface SupportedExpressionTags {
  sounds: string[];
  delivery: string[];
  pause: string | null;
  syntax?: string;
}

export interface InstalledModel {
  id: string;
  hf_repo_id: string;
  revision_sha: string;
  task_type: ModelTaskType;
  driver_id: string;
  local_path: string;
  size_bytes: number;
  trust_remote_code_approved: boolean;
  status: string;
  loaded: boolean;
  runtime?: "native" | "python" | null;
  native_supported?: boolean;
  native_runtime?: "onnx" | "gguf" | "whisper" | "tinyasr" | null;
  estimated_ram_bytes?: number;
  capabilities?: string[];
  requires_reference_audio?: boolean;
  supported_tags?: SupportedExpressionTags;
  requires_tasks?: string[];
  dependents?: {
    models: string[];
    features: string[];
  };
  /** Voice for requests without one: `preset:<id>`, a saved voice ID, or null for the built-in. */
  default_voice?: string | null;
  metadata?: { tags?: string[] };
  created_at?: string;
}

export interface DriverSummary {
  id: string;
  name: string;
  version: string;
  task: ModelTaskType | "both";
  is_builtin: boolean;
  capabilities: {
    voice_cloning?: boolean;
    voice_design?: boolean;
    streaming?: boolean;
    requires_reference_audio?: boolean;
    emotions?: string[];
  };
}

export interface VoiceExpressionSupport {
  supports_emotion_tone: boolean;
  emotion_presets: string[];
  supports_style_prompt: boolean;
  style_prompt_mode: "freeform" | "structured_omnivoice" | "structured_libra" | "none";
  structured_style_hint?: string | null;
}

export interface VoiceCompatibleModel {
  id: string;
  hf_repo_id: string;
  driver_id: string;
  loaded: boolean;
  supported_tags: SupportedExpressionTags;
  expression_support: VoiceExpressionSupport;
}

export interface ModelPresetVoice {
  id: string;
  profile_id?: string;
  name: string;
  description: string;
  language?: string;
  gender?: string;
  age?: string;
  accent?: string;
  style?: string;
  is_default?: boolean;
  preview_audio_url?: string | null;
  preview_cached?: boolean;
  favorite?: boolean;
  is_customized?: boolean;
  pitch_semitones?: number;
  warmth_db?: number;
  brightness_db?: number;
  supported_tags?: SupportedExpressionTags;
  expression_support?: VoiceExpressionSupport;
}

export interface ModelVoiceMetaPatchPayload {
  voice_id: string;
  name?: string;
  gender?: string;
  age?: string;
  accent?: string;
  style?: string;
  language?: string;
  description?: string;
  favorite?: boolean;
  pitch_semitones?: number;
  warmth_db?: number;
  brightness_db?: number;
  reset_meta?: boolean;
}

export interface ModelVoicePreviewResponse {
  audio_url: string;
  cached: boolean;
  duration_sec: number;
  sample_text?: string | null;
}

export function previewModelPresetVoice(
  modelId: string,
  payload: { voice_id?: string; language?: string | null },
): Promise<ModelVoicePreviewResponse> {
  return requestJsonWithRestartHint<ModelVoicePreviewResponse>(
    `/api/v1/models/${modelId}/voices/preview`,
    "POST",
    {
      voice_id: payload.voice_id || "__default__",
      language: payload.language || null,
    },
  );
}

export function updateModelPresetVoiceMeta(
  modelId: string,
  payload: ModelVoiceMetaPatchPayload,
): Promise<{ voice: ModelPresetVoice }> {
  return requestJsonWithRestartHint<{ voice: ModelPresetVoice }>(
    `/api/v1/models/${modelId}/voices/meta`,
    "PATCH",
    payload,
  );
}

export function setModelDefaultVoice(
  modelId: string,
  voiceId: string | null,
): Promise<{ model_id: string; default_voice: string | null }> {
  return apiFetch(`/api/v1/models/${modelId}/default-voice`, {
    method: "PUT",
    body: JSON.stringify({ voice_id: voiceId }),
  });
}

export function updateVoiceProfileMeta(
  voiceId: string,
  payload: {
    name?: string;
    gender?: string;
    age?: string;
    accent?: string;
    style?: string;
    language?: string;
    description?: string;
    favorite?: boolean;
    pitch_semitones?: number;
    warmth_db?: number;
    brightness_db?: number;
    reset_meta?: boolean;
  },
): Promise<VoiceProfile> {
  return apiFetch<VoiceProfile>(`/api/v1/voices/${voiceId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function updateSavedVoiceTags(
  voiceId: string,
  tags: string[],
): Promise<VoiceProfile> {
  return apiFetch<VoiceProfile>(`/api/v1/voices/${voiceId}`, {
    method: "PATCH",
    body: JSON.stringify({ tags }),
  });
}

export interface ModelVoicesResponse {
  model_id: string;
  hf_repo_id: string;
  driver_id: string;
  source: string;
  voices: ModelPresetVoice[];
}

export interface HFSearchItem {
  repo_id: string;
  pipeline_tag: string | null;
  task_type?: ModelTaskType | "unknown";
  recommended_driver?: string;
  estimated_ram_bytes?: number;
  downloads: number;
  likes: number;
  tags: string[];
  compatibility?: ModelCompatibility | null;
  installed?: boolean;
  installed_model_id?: string | null;
  loaded?: boolean;
  native_supported?: boolean;
  native_runtime?: "onnx" | "gguf" | "whisper" | "tinyasr" | null;
  supports_emotions?: boolean;
}

export function sortInstalledModels(models: InstalledModel[]): InstalledModel[] {
  return [...models].sort((a, b) => {
    const natA = a.native_supported ? 0 : 1;
    const natB = b.native_supported ? 0 : 1;
    return natA - natB;
  });
}

export interface VoiceSample {
  id: string;
  voice_id: string;
  filename: string;
  audio_url: string;
  transcript: string;
  duration_sec: number;
}

export interface VoiceProfile {
  id: string;
  type?: "cloned" | "preset";
  name: string;
  language: string;
  description: string;
  default_model_id: string | null;
  source_model_id?: string | null;
  model_id?: string | null;
  preset_voice_id?: string | null;
  scoped_id?: string | null;
  hf_repo_id?: string | null;
  driver_id?: string | null;
  design_prompt: string | null;
  tags: string[];
  gender?: string;
  age?: string;
  accent?: string;
  style?: string;
  favorite?: boolean;
  is_default?: boolean;
  is_customized?: boolean;
  pitch_semitones?: number;
  warmth_db?: number;
  brightness_db?: number;
  preview_audio_url?: string | null;
  preview_cached?: boolean;
  effective_model_id?: string | null;
  effective_hf_repo_id?: string | null;
  supported_tags?: SupportedExpressionTags;
  expression_support?: VoiceExpressionSupport;
  compatible_models?: VoiceCompatibleModel[];
  created_at: string;
  samples: VoiceSample[];
}

export interface GenerationItem {
  id: string;
  model_id: string | null;
  voice_id: string | null;
  text_input: string;
  filename: string;
  audio_url: string;
  sample_rate: number;
  duration_sec: number;
  created_at: string;
}

export interface AdapterInfo {
  id: string;
  name: string;
  version: string;
  task: string;
  is_builtin: boolean;
  capabilities: {
    voice_cloning: boolean;
    voice_design: boolean;
    streaming: boolean;
    emotions: string[];
  };
  path: string;
  env_ready?: boolean;
  compatible?: boolean;
  supported_accelerators?: string[];
}

export interface DialogueLineInput {
  speaker: string;
  text: string;
  voice_id: string | null;
  speed: number;
}

export interface SrtEntryItem {
  index: number;
  start_sec: number;
  end_sec: number;
  text: string;
  voice_id?: string | null;
  speed?: number;
}

export interface SttSegment {
  start: number;
  end: number;
  text: string;
}

export interface SttTranscribeResult {
  job_id: string;
  text: string;
  language: string | null;
  segments: SttSegment[];
  srt: string;
  vtt: string;
  duration_sec?: number;
  chunks_count?: number;
}

export interface DubTimingReportItem {
  index: number;
  target_start: number;
  target_end: number;
  actual_start: number;
  actual_duration: number;
  tempo: number;
  drift_sec: number;
}

export interface AudiobookChapterInput {
  title: string;
  text: string;
  voice_id: string | null;
  speed?: number | null;
}

export interface TimelineClip {
  id: string;
  generation_id: string | null;
  label: string;
  audio_path: string;
  audio_url: string;
  start_sec: number;
  offset_sec: number;
  duration_sec: number;
  fade_in_sec: number;
  fade_out_sec: number;
  gain_db: number;
}

export interface TimelineTrack {
  id: string;
  name: string;
  track_type: "voice" | "bgm" | "sfx";
  order_index: number;
  gain_db: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  clips: TimelineClip[];
}

export interface TimelineProject {
  id: string;
  name: string;
  project_type: string;
  created_at: string;
  updated_at: string;
  tracks: TimelineTrack[];
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function tauriInvoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

/** True when the engine runs as a shared server that owns its own network and storage settings. */
export function useServerMode(): boolean {
  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: () => apiFetch<{ server_mode?: boolean }>("/api/v1/settings"),
  });
  return settingsQuery.data?.server_mode ?? false;
}

export async function openExternalUrl(url: string): Promise<void> {
  if (isTauriRuntime()) {
    await tauriInvoke("open_external_url", { url });
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

export async function uploadProjectAudio(
  projectId: string,
  file: Blob,
  filename: string,
): Promise<{ filename: string; label: string; audio_path: string; audio_url: string; duration_sec: number }> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  form.append("file", file, filename);
  const res = await fetch(`${baseUrl}/api/v1/projects/${projectId}/upload-audio`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(`Upload failed: HTTP ${res.status}`);
  }
  return (await res.json()) as {
    filename: string;
    label: string;
    audio_path: string;
    audio_url: string;
    duration_sec: number;
  };
}

export interface DownloadProgressItem {
  repo_id: string;
  status: string;
  progress: number;
  downloaded_bytes?: number;
  total_bytes?: number;
  speed_bytes_per_sec?: number;
  files_done?: number;
  files_total?: number;
  bundle_id?: string;
  bundle_name?: string;
  bundle_step?: number;
  bundle_total?: number;
  updated_at?: number;
}

interface DownloadProgressState {
  active: Record<string, DownloadProgressItem>;
  setProgress: (
    repoId: string,
    status: string,
    progress: number,
    meta?: Partial<Omit<DownloadProgressItem, "repo_id" | "status" | "progress">>,
  ) => void;
  hydrateDownloads: (items: DownloadProgressItem[]) => void;
  clearProgress: (repoId: string) => void;
  pruneStale: (
    activeInstallRepos: Set<string>,
    hasAnyActiveInstallJob: boolean,
    graceMs?: number,
  ) => void;
}

export const useDownloadStore = create<DownloadProgressState>((set) => ({
  active: {},
  setProgress: (repoId, status, progress, meta) =>
    set((s) => {
      const prev = s.active[repoId];
      return {
        active: {
          ...s.active,
          [repoId]: {
            ...prev,
            ...meta,
            repo_id: repoId,
            status,
            progress,
            updated_at: Date.now(),
          },
        },
      };
    }),
  hydrateDownloads: (items) =>
    set((s) => {
      const next: Record<string, DownloadProgressItem> = { ...s.active };
      for (const item of items) {
        if (!item?.repo_id) continue;
        next[item.repo_id] = {
          ...next[item.repo_id],
          ...item,
          updated_at: Date.now(),
        };
      }
      return { active: next };
    }),
  clearProgress: (repoId) =>
    set((s) => {
      const targetLower = repoId.toLowerCase();
      let changed = false;
      const next: Record<string, DownloadProgressItem> = {};
      for (const [key, item] of Object.entries(s.active)) {
        if (key === repoId || key.toLowerCase() === targetLower) {
          changed = true;
          continue;
        }
        next[key] = item;
      }
      return changed ? { active: next } : s;
    }),
  pruneStale: (activeInstallRepos, hasAnyActiveInstallJob, graceMs = 3000) =>
    set((s) => {
      const now = Date.now();
      let changed = false;
      const next: Record<string, DownloadProgressItem> = {};
      for (const [key, item] of Object.entries(s.active)) {
        if (item.status === "paused") {
          next[key] = item;
          continue;
        }
        const ageMs = now - (item.updated_at ?? 0);
        const repoMissing =
          !hasAnyActiveInstallJob ||
          (activeInstallRepos.size > 0 && !activeInstallRepos.has(key.toLowerCase()));
        if (repoMissing && ageMs >= graceMs) {
          changed = true;
          continue;
        }
        next[key] = item;
      }
      return changed ? { active: next } : s;
    }),
}));

export interface ModelLoadProgressItem {
  jobId: string;
  modelId: string;
  repoId: string;
  stage: "provisioning" | "loading";
}

interface ModelLoadState {
  active: Record<string, ModelLoadProgressItem>;
  setLoading: (modelId: string, item: ModelLoadProgressItem) => void;
  clearLoading: (modelId: string) => void;
}

export const useModelLoadStore = create<ModelLoadState>((set) => ({
  active: {},
  setLoading: (modelId, item) =>
    set((s) => ({
      active: {
        ...s.active,
        [modelId]: item,
      },
    })),
  clearLoading: (modelId) =>
    set((s) => {
      if (!s.active[modelId]) return s;
      const next = { ...s.active };
      delete next[modelId];
      return { active: next };
    }),
}));

export interface TtsJobProgress {
  jobId: string;
  status: string;
  progress: number;
  stage?: string;
  chunk?: number;
  totalChunks?: number;
  recycling?: boolean;
}

interface TtsProgressState {
  active: TtsJobProgress | null;
  setActive: (item: TtsJobProgress) => void;
  clear: () => void;
}

export const useTtsProgressStore = create<TtsProgressState>((set) => ({
  active: null,
  setActive: (active) => set({ active }),
  clear: () => set({ active: null }),
}));

export interface SttJobProgress {
  jobId: string;
  status: string;
  progress: number;
  stage?: string;
  chunk?: number;
  totalChunks?: number;
  processedSec?: number;
  totalSec?: number;
  recycling?: boolean;
}

interface SttProgressState {
  active: SttJobProgress | null;
  setActive: (item: SttJobProgress) => void;
  clear: () => void;
}

export const useSttProgressStore = create<SttProgressState>((set) => ({
  active: null,
  setActive: (active) => set({ active }),
  clear: () => set({ active: null }),
}));

export type ProductionJobType =
  | "dialogue_render"
  | "srt_dubbing"
  | "batch_tts"
  | "audiobook_m4b"
  | "music_generate"
  | "music_cover"
  | "music_repaint"
  | "music_stems"
  | "music_voice_swap";

const PRODUCTION_JOB_TYPES = new Set<ProductionJobType>([
  "dialogue_render",
  "srt_dubbing",
  "batch_tts",
  "audiobook_m4b",
  "music_generate",
  "music_cover",
  "music_repaint",
  "music_stems",
  "music_voice_swap",
]);

const MUSIC_JOB_TYPES = new Set<ProductionJobType>([
  "music_generate",
  "music_cover",
  "music_repaint",
  "music_stems",
  "music_voice_swap",
]);

function musicJobTitleKey(jobType: ProductionJobType) {
  switch (jobType) {
    case "music_cover":
      return "musicStageTitleCover" as const;
    case "music_repaint":
      return "musicStageTitleRepaint" as const;
    case "music_stems":
      return "musicStageTitleStems" as const;
    case "music_voice_swap":
      return "musicStageTitleVoiceSwap" as const;
    default:
      return "musicStageTitleCreate" as const;
  }
}

function musicStageDescKey(stage: string) {
  switch (stage) {
    case "provisioning_env":
      return "musicStageProvisioning" as const;
    case "preparing_audio":
      return "musicStagePreparingAudio" as const;
    case "loading_model":
      return "musicStageLoadingModel" as const;
    case "generating_audio":
      return "musicStageGenerating" as const;
    case "repainting":
      return "musicStageRepainting" as const;
    case "separating_stems":
      return "musicStageSeparatingStems" as const;
    case "converting_vocal":
      return "musicStageConvertingVocal" as const;
    case "mixing":
      return "musicStageMixing" as const;
    case "saving":
      return "musicStageSaving" as const;
    default:
      return "musicStageStarting" as const;
  }
}

export interface ProductionJobProgress {
  jobId: string;
  jobType: ProductionJobType;
  status: string;
  progress: number;
  chunk?: number;
  totalChunks?: number;
  subChunk?: number;
  subTotal?: number;
  stage?: string;
  outputStem?: string;
  format?: string;
  workersUsed?: number;
}

export interface EngineJobItem {
  id: string;
  job_type: string;
  priority: number;
  status: string;
  progress: number;
  error_message: string | null;
  result?: Record<string, unknown>;
  meta?: {
    model_id?: string;
    repo_id?: string;
    chunk?: number;
    total_chunks?: number;
    sub_chunk?: number;
    sub_total?: number;
    processed_sec?: number;
    total_sec?: number;
    recycling?: boolean;
    stage?: string;
    output_stem?: string;
    format?: string;
    cues_count?: number;
    workers_used?: number;
  };
  created_at: string;
}

export async function listEngineJobs(): Promise<EngineJobItem[]> {
  const res = await apiFetch<{ jobs: EngineJobItem[] }>("/api/v1/jobs");
  return res.jobs ?? [];
}

interface ProductionProgressState {
  active: Partial<Record<ProductionJobType, ProductionJobProgress>>;
  setJob: (item: ProductionJobProgress) => void;
  clearJob: (jobType: ProductionJobType) => void;
}

export const useProductionProgressStore = create<ProductionProgressState>((set) => ({
  active: {},
  setJob: (item) =>
    set((s) => ({
      active: {
        ...s.active,
        [item.jobType]: item,
      },
    })),
  clearJob: (jobType) =>
    set((s) => {
      if (!s.active[jobType]) return s;
      const next = { ...s.active };
      delete next[jobType];
      return { active: next };
    }),
}));

interface EngineUrlState {
  baseUrl: string;
  setBaseUrl: (url: string) => void;
}

export const useEngineUrlStore = create<EngineUrlState>((set) => ({
  baseUrl: DEFAULT_ENGINE_URL,
  setBaseUrl: (baseUrl) => set({ baseUrl }),
}));

export async function refreshEngineBaseUrl(): Promise<string> {
  if (isTauriRuntime()) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const url = await invoke<string>("get_backend_url");
      if (url && url !== useEngineUrlStore.getState().baseUrl) {
        useEngineUrlStore.getState().setBaseUrl(url);
      }
      return url || useEngineUrlStore.getState().baseUrl;
    } catch {
      return useEngineUrlStore.getState().baseUrl;
    }
  }
  return useEngineUrlStore.getState().baseUrl;
}

export async function getEngineBaseUrl(): Promise<string> {
  return refreshEngineBaseUrl();
}

export interface SidecarStatus {
  url: string;
  running: boolean;
  healthy: boolean;
  phase: string;
  last_error: string | null;
}

export async function getDesktopSidecarStatus(): Promise<SidecarStatus | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<SidecarStatus>("get_sidecar_status");
  } catch {
    return null;
  }
}

export interface DesktopPrefs {
  close_to_tray: boolean;
  start_minimized: boolean;
  launch_at_login: boolean;
  custom_data_dir?: string | null;
}

export interface RelocateDataDirResult {
  data_dir: string;
  moved_bytes: number;
  freed_bytes: number;
  url: string;
}

export async function pickFolder(): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  return tauriInvoke<string | null>("pick_folder");
}

export async function relocateDataDir(
  newDataDir: string,
  migrateData: boolean,
): Promise<RelocateDataDirResult> {
  const result = await tauriInvoke<RelocateDataDirResult>("relocate_data_dir", {
    newDataDir,
    migrateData,
  });
  if (result?.url) {
    useEngineUrlStore.getState().setBaseUrl(result.url);
  }
  return result;
}

export async function getDesktopPrefs(): Promise<DesktopPrefs> {
  return tauriInvoke<DesktopPrefs>("get_desktop_prefs");
}

export async function updateDesktopPrefs(prefs: DesktopPrefs): Promise<DesktopPrefs> {
  return tauriInvoke<DesktopPrefs>("update_desktop_prefs", { prefs });
}

export async function restartDesktopEngine(): Promise<string> {
  if (!isTauriRuntime()) return useEngineUrlStore.getState().baseUrl;
  const status = await tauriInvoke<{ url: string }>("restart_backend");
  if (status?.url) {
    useEngineUrlStore.getState().setBaseUrl(status.url);
    return status.url;
  }
  return refreshEngineBaseUrl();
}

function formatApiErrorDetail(raw: unknown, fallback: string): string {
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    return trimmed || fallback;
  }
  if (Array.isArray(raw)) {
    const parts = raw
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const entry = item as { loc?: unknown[]; msg?: unknown };
          const msg = typeof entry.msg === "string" ? entry.msg : JSON.stringify(item);
          if (Array.isArray(entry.loc) && entry.loc.length > 0) {
            const locLabel = entry.loc
              .filter((seg) => seg !== "body")
              .map((seg) => String(seg))
              .join(".");
            return locLabel ? `${locLabel}: ${msg}` : msg;
          }
          return msg;
        }
        return String(item);
      })
      .filter(Boolean);
    return parts.length > 0 ? parts.join("; ") : fallback;
  }
  if (raw && typeof raw === "object") {
    try {
      return JSON.stringify(raw);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

export class MissingModelsError extends Error {
  featureId: string;
  missingRequirements: BundleMissingRequirement[];
  totalMissingBytes: number;

  constructor(
    message: string,
    featureId: string,
    missingRequirements: BundleMissingRequirement[],
    totalMissingBytes: number,
  ) {
    super(message);
    this.name = "MissingModelsError";
    this.featureId = featureId;
    this.missingRequirements = missingRequirements;
    this.totalMissingBytes = totalMissingBytes;
  }
}

async function parseErrorAndThrow(res: Response, endpoint?: string): Promise<never> {
  let detail = `HTTP ${res.status}`;
  try {
    const errBody = (await res.json()) as { detail?: unknown };
    if (
      res.status === 424 &&
      errBody.detail &&
      typeof errBody.detail === "object" &&
      !Array.isArray(errBody.detail)
    ) {
      const obj = errBody.detail as {
        code?: string;
        message?: string;
        feature_id?: string;
        missing_requirements?: BundleMissingRequirement[];
        total_missing_bytes?: number;
      };
      if (obj.code === "missing_models") {
        throw new MissingModelsError(
          obj.message || "Required AI models are not installed yet",
          obj.feature_id || "",
          obj.missing_requirements || [],
          obj.total_missing_bytes || 0,
        );
      }
    }
    if (errBody.detail !== undefined) {
      detail = formatApiErrorDetail(errBody.detail, detail);
    }
  } catch (err) {
    if (err instanceof MissingModelsError) throw err;
  }
  if (res.status === 401) {
    void refreshSession();
  } else if (!isUserCancelledError(res.status, detail)) {
    recordClientError({
      source: "api",
      title: `HTTP ${res.status}`,
      message: detail,
      endpoint,
      status: res.status,
    });
  }
  throw new Error(detail);
}

function isUserCancelledError(status: number, message: string): boolean {
  const low = message.trim().toLowerCase();
  return (
    status === 499 ||
    low === "cancelled" ||
    low.includes("generation cancelled") ||
    low.includes("transcription cancelled")
  );
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isSidecarBooting(status: SidecarStatus | null): boolean {
  return (
    status?.phase === "starting" ||
    status?.phase === "provisioning" ||
    status?.phase === "idle"
  );
}

function normalizeRequestHeaders(headers?: HeadersInit): Record<string, string> {
  const out: Record<string, string> = { "Content-Type": "application/json" };
  if (!headers) return out;
  if (headers instanceof Headers) {
    headers.forEach((v, k) => {
      out[k] = v;
    });
  } else if (Array.isArray(headers)) {
    for (const [k, v] of headers) {
      out[k] = v;
    }
  } else {
    Object.assign(out, headers);
  }
  return out;
}

function canUseNativeEngineHttp(init?: RequestInit): boolean {
  return (
    isTauriRuntime() &&
    !init?.signal &&
    (init?.body === undefined || init?.body === null || typeof init.body === "string")
  );
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const isHealthProbe = path === "/api/v1/system/status" || path === "/health";
  let baseUrl = await getEngineBaseUrl();
  let res: Response | undefined;
  let lastErr: unknown;
  let portSwitched = false;

  for (let attempt = 0; attempt < 4; attempt += 1) {
    try {
      if (canUseNativeEngineHttp(init)) {
        const { invoke } = await import("@tauri-apps/api/core");
        const nativeRes = await invoke<{ status: number; body: string }>("engine_http_request", {
          method: (init?.method ?? "GET").toUpperCase(),
          path,
          body: typeof init?.body === "string" ? init.body : null,
          headers: normalizeRequestHeaders(init?.headers),
        });
        const nullBody =
          nativeRes.status === 204 || nativeRes.status === 205 || nativeRes.status === 304;
        res = new Response(nullBody ? null : nativeRes.body, {
          status: nativeRes.status,
          headers: { "Content-Type": "application/json" },
        });
      } else {
        res = await fetch(`${baseUrl}${path}`, {
          ...init,
          headers: {
            "Content-Type": "application/json",
            ...(init?.headers ?? {}),
          },
        });
      }
      break;
    } catch (err) {
      const errObj = err instanceof Error ? err : new Error(String(err));
      lastErr = errObj;
      const nextBaseUrl = await refreshEngineBaseUrl();
      if (nextBaseUrl && nextBaseUrl !== baseUrl && !portSwitched) {
        portSwitched = true;
        baseUrl = nextBaseUrl;
        continue;
      }
      baseUrl = nextBaseUrl || baseUrl;

      const sidecar = isTauriRuntime() ? await getDesktopSidecarStatus() : null;
      if (isSidecarBooting(sidecar)) {
        if (attempt < 3) {
          await sleepMs((attempt + 1) * 400);
          continue;
        }
        throw errObj;
      }

      if (!isHealthProbe) {
        recordClientError({
          source: "api",
          title: "Network Error",
          message: errObj.message,
          endpoint: path,
        });
      }
      throw errObj;
    }
  }

  if (!res) {
    throw lastErr instanceof Error ? lastErr : new Error("Failed to fetch");
  }
  clearStartupClientErrors();
  if (!res.ok) {
    await parseErrorAndThrow(res, path);
  }
  return (await res.json()) as T;
}

export function fetchHfBundles(): Promise<BundlesResponse> {
  return apiFetch<BundlesResponse>("/api/v1/hf/bundles");
}

export function installHfBundle(payload: {
  bundle_id?: string | null;
  repo_ids?: string[];
  overrides?: Record<string, string>;
  include_dependencies?: boolean;
  trust_remote_code_approved?: boolean;
}): Promise<{
  job_id: string | null;
  status: string;
  plan: Array<{ repo_id: string; name: string; task_type: string; estimated_disk_bytes: number }>;
  already_satisfied?: boolean;
}> {
  return apiFetch("/api/v1/hf/install-bundle", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchHfDownloads(): Promise<{ downloads: DownloadProgressItem[] }> {
  return apiFetch<{ downloads: DownloadProgressItem[] }>("/api/v1/hf/downloads");
}

export function pauseHfDownload(
  repoId: string,
): Promise<{ status: string; download: DownloadProgressItem }> {
  return apiFetch("/api/v1/hf/downloads/pause", {
    method: "POST",
    body: JSON.stringify({ repo_id: repoId }),
  });
}

export function resumeHfDownload(
  repoId: string,
): Promise<{ job_id: string; status: string; repo_id: string }> {
  return apiFetch("/api/v1/hf/downloads/resume", {
    method: "POST",
    body: JSON.stringify({ repo_id: repoId }),
  });
}

export function cancelHfDownload(
  repoId: string,
): Promise<{ repo_id: string; status: string; removed_files: number }> {
  return apiFetch("/api/v1/hf/downloads/cancel", {
    method: "POST",
    body: JSON.stringify({ repo_id: repoId }),
  });
}

export function rescanLocalHfCache(): Promise<{
  discovered: Array<{ id: string; hf_repo_id: string }>;
  count: number;
  repaired?: Array<{ id: string; hf_repo_id: string }>;
  repaired_count?: number;
  pruned?: Array<{ id: string; hf_repo_id: string; reason: string }>;
  pruned_count?: number;
  skipped?: Array<{ repo_id: string; reason: string }>;
  skipped_count?: number;
}> {
  return apiFetch("/api/v1/hf/rescan", { method: "POST" });
}

export interface ModelUpdateItem {
  model_id: string;
  repo_id: string;
  current_sha: string;
  latest_sha: string | null;
  has_update: boolean;
  changed_files_count: number;
  delta_download_bytes: number;
  requires_new_trust_approval: boolean;
  last_modified: string | null;
  error: string | null;
}

export interface ModelUpdatesResponse {
  checked_at: string;
  updates_available: number;
  cached?: boolean;
  disk_space?: DiskSpaceSnapshot | null;
  items: ModelUpdateItem[];
}

export function fetchModelUpdates(force = false): Promise<ModelUpdatesResponse> {
  return apiFetch<ModelUpdatesResponse>(`/api/v1/hf/updates?force=${force ? "true" : "false"}`);
}

export function updateInstalledModel(payload: {
  model_id: string;
  trust_remote_code_approved?: boolean;
}): Promise<{ status: string; job_id?: string; model_id: string; repo_id?: string }> {
  return apiFetch("/api/v1/hf/update", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchMusicTracks(): Promise<{ tracks: MusicTrackItem[] }> {
  return apiFetch<{ tracks: MusicTrackItem[] }>("/api/v1/music/tracks");
}

export type MusicVocalStyle = "auto" | "male" | "female" | "duet" | "choir";

export function generateMusicTrack(payload: {
  model_id?: string | null;
  title?: string | null;
  prompt?: string;
  lyrics?: string;
  style_tags?: string;
  instrumental?: boolean;
  language?: string | null;
  bpm?: number | null;
  musical_key?: string | null;
  duration_sec?: number | null;
  seed?: number | null;
  use_lm_planner?: boolean;
  vocal_style?: MusicVocalStyle | null;
}): Promise<{ job_id: string; track: MusicTrackItem }> {
  return apiFetch("/api/v1/music/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function coverMusicTrack(payload: {
  source_track_id?: string | null;
  file?: File | null;
  model_id?: string | null;
  title?: string | null;
  style_tags: string;
  lyrics?: string;
  cover_strength?: number;
  instrumental?: boolean;
  language?: string | null;
  seed?: number | null;
  vocal_style?: MusicVocalStyle | null;
}): Promise<{ job_id: string; track: MusicTrackItem }> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  if (payload.source_track_id) form.append("source_track_id", payload.source_track_id);
  if (payload.model_id) form.append("model_id", payload.model_id);
  if (payload.title) form.append("title", payload.title);
  form.append("style_tags", payload.style_tags);
  if (payload.lyrics) form.append("lyrics", payload.lyrics);
  if (payload.cover_strength !== undefined) {
    form.append("cover_strength", String(payload.cover_strength));
  }
  form.append("instrumental", String(Boolean(payload.instrumental)));
  if (payload.language) form.append("language", payload.language);
  if (payload.seed !== null && payload.seed !== undefined) form.append("seed", String(payload.seed));
  if (payload.vocal_style && payload.vocal_style !== "auto") {
    form.append("vocal_style", payload.vocal_style);
  }
  if (payload.file) form.append("file", payload.file, payload.file.name);

  const res = await fetch(`${baseUrl}/api/v1/music/cover`, { method: "POST", body: form });
  if (!res.ok) await parseErrorAndThrow(res);
  return (await res.json()) as { job_id: string; track: MusicTrackItem };
}

export function repaintMusicTrack(payload: {
  track_id: string;
  model_id?: string | null;
  repaint_start_sec: number;
  repaint_end_sec: number;
  style_tags?: string;
  lyrics?: string;
  title?: string | null;
  seed?: number | null;
}): Promise<{ job_id: string; track: MusicTrackItem }> {
  return apiFetch("/api/v1/music/repaint", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function separateMusicStems(payload: {
  track_id?: string | null;
  file?: File | null;
  stems?: 2 | 4;
  model_id?: string | null;
}): Promise<{ job_id: string; track: MusicTrackItem }> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  if (payload.track_id) form.append("track_id", payload.track_id);
  form.append("stems", String(payload.stems ?? 2));
  if (payload.model_id) form.append("model_id", payload.model_id);
  if (payload.file) form.append("file", payload.file, payload.file.name);

  const res = await fetch(`${baseUrl}/api/v1/music/stems`, { method: "POST", body: form });
  if (!res.ok) await parseErrorAndThrow(res);
  return (await res.json()) as { job_id: string; track: MusicTrackItem };
}

export async function swapMusicVoice(payload: {
  voice_id: string;
  source_track_id?: string | null;
  file?: File | null;
  pitch_shift?: number;
  diffusion_steps?: number;
  vocal_gain_db?: number;
  instrumental_gain_db?: number;
  svc_model_id?: string | null;
  stem_model_id?: string | null;
  title?: string | null;
}): Promise<{ job_id: string; track: MusicTrackItem }> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  form.append("voice_id", payload.voice_id);
  if (payload.source_track_id) form.append("source_track_id", payload.source_track_id);
  if (payload.pitch_shift !== undefined) form.append("pitch_shift", String(payload.pitch_shift));
  if (payload.diffusion_steps !== undefined) {
    form.append("diffusion_steps", String(payload.diffusion_steps));
  }
  if (payload.vocal_gain_db !== undefined) form.append("vocal_gain_db", String(payload.vocal_gain_db));
  if (payload.instrumental_gain_db !== undefined) {
    form.append("instrumental_gain_db", String(payload.instrumental_gain_db));
  }
  if (payload.svc_model_id) form.append("svc_model_id", payload.svc_model_id);
  if (payload.stem_model_id) form.append("stem_model_id", payload.stem_model_id);
  if (payload.title) form.append("title", payload.title);
  if (payload.file) form.append("file", payload.file, payload.file.name);

  const res = await fetch(`${baseUrl}/api/v1/music/voice-swap`, { method: "POST", body: form });
  if (!res.ok) await parseErrorAndThrow(res);
  return (await res.json()) as { job_id: string; track: MusicTrackItem };
}

export function exportMusicTrack(
  trackId: string,
  outputFormat: "wav" | "mp3" | "flac",
): Promise<{ filename: string; audio_url: string; output_format: string }> {
  return apiFetch(`/api/v1/music/tracks/${trackId}/export`, {
    method: "POST",
    body: JSON.stringify({ output_format: outputFormat }),
  });
}

export function packMusicStemsZip(
  trackId: string,
): Promise<{ filename: string; zip_url: string; count: number }> {
  return apiFetch(`/api/v1/music/tracks/${trackId}/stems-zip`, { method: "POST" });
}

export function deleteMusicTrack(trackId: string): Promise<{ deleted: boolean; id: string }> {
  return apiFetch(`/api/v1/music/tracks/${trackId}`, { method: "DELETE" });
}

export interface VoiceSampleUploadOptions {
  trimStartSec?: number;
  trimEndSec?: number;
  cleanAudio?: boolean;
}

export async function uploadVoiceSample(
  voiceId: string,
  file: Blob,
  filename: string,
  transcript = "",
  autoTranscribe = false,
  options?: VoiceSampleUploadOptions,
): Promise<VoiceSample> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  form.append("file", file, filename);
  form.append("transcript", transcript);
  form.append("auto_transcribe", String(autoTranscribe));
  if (options?.trimStartSec !== undefined && options.trimStartSec > 0) {
    form.append("trim_start_sec", String(options.trimStartSec));
  }
  if (options?.trimEndSec !== undefined && options.trimEndSec > 0) {
    form.append("trim_end_sec", String(options.trimEndSec));
  }
  if (options?.cleanAudio !== undefined) {
    form.append("clean_audio", String(options.cleanAudio));
  }

  let res: Response;
  const endpoint = `/api/v1/voices/${voiceId}/samples`;
  try {
    res = await fetch(`${baseUrl}${endpoint}`, {
      method: "POST",
      body: form,
    });
  } catch (err) {
    const errObj = err instanceof Error ? err : new Error(String(err));
    recordClientError({
      source: "api",
      title: "Network Error",
      message: errObj.message,
      endpoint,
    });
    throw errObj;
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: unknown };
      if (errBody.detail !== undefined) {
        detail = formatApiErrorDetail(errBody.detail, detail);
      }
    } catch {
      // ignore
    }
    recordClientError({
      source: "api",
      title: `HTTP ${res.status}`,
      message: detail,
      endpoint,
      status: res.status,
    });
    throw new Error(detail);
  }
  return (await res.json()) as VoiceSample;
}

export function updateVoiceSampleTranscript(
  voiceId: string,
  sampleId: string,
  transcript: string,
): Promise<VoiceSample> {
  return apiFetch<VoiceSample>(`/api/v1/voices/${voiceId}/samples/${sampleId}`, {
    method: "PATCH",
    body: JSON.stringify({ transcript }),
  });
}

export function deleteVoiceSample(
  voiceId: string,
  sampleId: string,
): Promise<{ deleted: boolean; id: string }> {
  return apiFetch<{ deleted: boolean; id: string }>(
    `/api/v1/voices/${voiceId}/samples/${sampleId}`,
    { method: "DELETE" },
  );
}

export function previewVoiceClone(
  voiceId: string,
  payload: {
    text: string;
    model_id?: string | null;
    speed?: number;
    pitch_semitones?: number;
    warmth_db?: number;
    brightness_db?: number;
  },
): Promise<{ audio_url: string; duration_sec: number; filename: string }> {
  return apiFetch<{ audio_url: string; duration_sec: number; filename: string }>(
    `/api/v1/voices/${voiceId}/preview`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export interface VoiceDesignPreviewResponse {
  preview_id: string;
  audio_url: string;
  duration_sec: number;
  sample_rate: number;
  model_id: string;
  design_prompt: string;
  preview_text: string;
}

async function requestJsonWithRestartHint<T>(
  path: string,
  method: "POST" | "PATCH",
  body: unknown,
): Promise<T> {
  try {
    return await apiFetch<T>(path, {
      method,
      body: JSON.stringify(body),
    });
  } catch (err) {
    if (err instanceof Error && (err.message === "HTTP 404" || err.message === "Not Found")) {
      throw new Error(translate("abEngineRestartHint"));
    }
    throw err;
  }
}

export function previewVoiceDesign(payload: {
  model_id: string;
  design_prompt: string;
  preview_text: string;
  language: string;
  speed?: number;
}): Promise<VoiceDesignPreviewResponse> {
  return requestJsonWithRestartHint<VoiceDesignPreviewResponse>(
    "/api/v1/voices/design/preview",
    "POST",
    payload,
  );
}

export function saveDesignedVoice(payload: {
  name: string;
  preview_id: string;
  design_prompt: string;
  preview_text: string;
  language: string;
  description?: string;
  default_model_id?: string | null;
  clean_audio?: boolean;
  tags?: string[];
}): Promise<VoiceProfile> {
  return requestJsonWithRestartHint<VoiceProfile>("/api/v1/voices/design/save", "POST", payload);
}

interface TranscribeOptions {
  modelId?: string;
  language?: string;
  task?: "transcribe" | "translate";
}

export function transcribeAudioFile(
  file: File,
  opts?: TranscribeOptions,
): Promise<SttTranscribeResult> {
  const form = new FormData();
  form.append("file", file, file.name);
  return postTranscribeForm(form, opts);
}

/** Transcribe a video already sent with `uploadDubVideo`. */
export function transcribeUploadedVideo(
  uploadId: string,
  opts?: TranscribeOptions,
): Promise<SttTranscribeResult> {
  const form = new FormData();
  form.append("video_upload_id", uploadId);
  return postTranscribeForm(form, opts);
}

async function postTranscribeForm(
  form: FormData,
  opts?: TranscribeOptions,
): Promise<SttTranscribeResult> {
  const baseUrl = await getEngineBaseUrl();
  if (opts?.modelId) form.append("model_id", opts.modelId);
  if (opts?.language && opts.language !== "auto") form.append("language", opts.language);
  if (opts?.task) form.append("task", opts.task);

  const res = await fetch(`${baseUrl}/api/v1/stt/transcribe`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: unknown };
      if (errBody.detail !== undefined) {
        detail = formatApiErrorDetail(errBody.detail, detail);
      }
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as SttTranscribeResult;
}

export function transcribeLocalMediaPath(
  filePath: string,
  opts?: TranscribeOptions,
): Promise<SttTranscribeResult> {
  return apiFetch<SttTranscribeResult>("/api/v1/stt/transcribe-path", {
    method: "POST",
    body: JSON.stringify({
      file_path: filePath,
      model_id: opts?.modelId ?? null,
      language: opts?.language && opts.language !== "auto" ? opts.language : null,
      task: opts?.task ?? "transcribe",
    }),
  });
}

/** Limits enforced by the engine; checked here first so a bad file fails before uploading. */
export const DUB_VIDEO_EXTENSIONS = ["mp4", "mov", "mkv", "webm", "avi", "m4v", "ts"];
export const DUB_VIDEO_MAX_BYTES = 2 * 1024 * 1024 * 1024;

export interface UploadedVideo {
  video_upload_id: string;
  name: string;
  size: number;
}

function dubVideoTooLargeMessage(): string {
  return translate("dubVideoTooLarge").replace("{max}", formatBytes(DUB_VIDEO_MAX_BYTES));
}

/** Explain why the engine would refuse this file, or return null when it can be uploaded. */
export function dubVideoProblem(file: File): string | null {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  if (!DUB_VIDEO_EXTENSIONS.includes(ext)) {
    const formats = DUB_VIDEO_EXTENSIONS.map((item) => item.toUpperCase()).join(", ");
    return translate("dubVideoBadType").replace("{formats}", formats);
  }
  return file.size > DUB_VIDEO_MAX_BYTES ? dubVideoTooLargeMessage() : null;
}

/** Upload a source video for dubbing. Uses XHR because fetch cannot report upload progress. */
export async function uploadDubVideo(
  file: File,
  opts: { signal: AbortSignal; onProgress: (fraction: number) => void },
): Promise<UploadedVideo> {
  const baseUrl = await getEngineBaseUrl();
  opts.signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    opts.signal.addEventListener("abort", abort, { once: true });
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) opts.onProgress(ev.loaded / ev.total);
    };
    xhr.onload = () => {
      if (xhr.status === 413) return reject(new Error(dubVideoTooLargeMessage()));
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        // A proxy may answer with HTML; fall back to the status code below.
      }
      if (xhr.status === 200 && body) return resolve(body as UploadedVideo);
      const fallback = `HTTP ${xhr.status}`;
      reject(new Error(formatApiErrorDetail((body as { detail?: unknown })?.detail, fallback)));
    };
    xhr.onerror = () => reject(new Error(translate("dubVideoUploadFailed")));
    xhr.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    xhr.onloadend = () => opts.signal.removeEventListener("abort", abort);
    xhr.open("POST", `${baseUrl}/api/v1/dubbing/video`);
    const form = new FormData();
    form.append("file", file, file.name);
    xhr.send(form);
  });
}

export async function importAudiobookFile(file: File): Promise<{
  title: string;
  author: string;
  chapters: Array<{ title: string; text: string }>;
  chapters_count: number;
}> {
  const baseUrl = await getEngineBaseUrl();
  const form = new FormData();
  form.append("file", file, file.name);
  const res = await fetch(`${baseUrl}/api/v1/audiobook/import`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    if (res.status === 404) {
      throw new Error(translate("abEngineRestartHint"));
    }
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: unknown };
      if (errBody.detail !== undefined) {
        detail = formatApiErrorDetail(errBody.detail, detail);
      }
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as {
    title: string;
    author: string;
    chapters: Array<{ title: string; text: string }>;
    chapters_count: number;
  };
}

export async function saveTextExport(
  filename: string,
  content: string,
  mimeType: string,
): Promise<void> {
  if (isTauriRuntime()) {
    const res = await tauriInvoke<{ saved: boolean; path: string | null }>("save_text_file", {
      content,
      filename,
    });
    if (res.saved) {
      toast.success(translate("toastFileSaved"), {
        description: res.path ?? filename,
      });
    }
    return;
  }

  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function downloadEngineFile(url: string, filename?: string): Promise<void> {
  let resolvedName = filename?.trim() || "";
  if (!resolvedName) {
    try {
      const lastSeg = new URL(url).pathname.split("/").pop();
      if (lastSeg) resolvedName = decodeURIComponent(lastSeg);
    } catch {
      // ignore invalid URL parse
    }
  }
  if (!resolvedName) resolvedName = "voice-studio-audio.wav";

  if (isTauriRuntime()) {
    const res = await tauriInvoke<{ saved: boolean; path: string | null }>("save_file_from_url", {
      url,
      filename: resolvedName,
    });
    if (res.saved) {
      toast.success(translate("toastFileSaved"), {
        description: res.path ?? resolvedName,
      });
    }
    return;
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = resolvedName;
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  }
}

export interface DubbingPatchCueInput {
  index: number;
  text: string;
  voice_id?: string | null;
  model_id?: string | null;
  speed?: number;
}

export interface DubbingPatchResponse {
  session_id: string;
  revision: number;
  filename: string;
  download_filename: string;
  folder_name: string;
  audio_url: string;
  video_url?: string | null;
  is_video: boolean;
  duration_sec: number;
  cues_count: number;
  format: string;
  timing_report: DubTimingReportItem[];
  skipped_cues_count?: number;
  failed_cues: Array<{ index: number; error: string }>;
  patched_indices: number[];
  still_failed_cues: Array<{ index: number; error: string }>;
}

export function patchDubbingCues(payload: {
  session_id: string;
  cues: DubbingPatchCueInput[];
}): Promise<DubbingPatchResponse> {
  return apiFetch<DubbingPatchResponse>("/api/v1/dubbing/srt/patch", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function bundleDubbingZip(payload: {
  files?: Array<{ output_filename: string; archive_name: string }>;
  packages?: Array<{ package_zip_filename: string; folder_name: string }>;
}): Promise<{ filename: string; zip_url: string; count: number }> {
  return requestJsonWithRestartHint<{ filename: string; zip_url: string; count: number }>(
    "/api/v1/dubbing/bundle-zip",
    "POST",
    payload,
  );
}

export async function saveEngineZipToFolder(
  url: string,
): Promise<{ saved: boolean; folder: string | null; count: number }> {
  if (!isTauriRuntime()) {
    throw new Error("Folder export is only available in the desktop app");
  }
  return tauriInvoke<{ saved: boolean; folder: string | null; count: number }>(
    "save_zip_to_folder",
    { url },
  );
}

export async function saveEngineFilesToFolder(
  items: Array<{ url: string; filename: string }>,
): Promise<{ saved: boolean; folder: string | null; count: number }> {
  if (!isTauriRuntime()) {
    throw new Error("Folder export is only available in the desktop app");
  }
  return tauriInvoke<{ saved: boolean; folder: string | null; count: number }>(
    "save_files_to_folder",
    { items },
  );
}

export function useEngineEvents() {
  const queryClient = useQueryClient();
  const setProgress = useDownloadStore((s) => s.setProgress);
  const clearProgress = useDownloadStore((s) => s.clearProgress);
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);

  useEffect(() => {
    refreshEngineBaseUrl();
  }, []);

  useEffect(() => {
    void fetchHfDownloads()
      .then((res) => {
        if (res.downloads?.length) {
          useDownloadStore.getState().hydrateDownloads(res.downloads);
        }
      })
      .catch(() => {});

    void listEngineJobs()
      .then((jobs) => {
        for (const job of jobs) {
          if (job.status !== "running" && job.status !== "queued") continue;
          if (job.job_type === "tts_generate") {
            useTtsProgressStore.getState().setActive({
              jobId: job.id,
              status: job.status,
              progress: job.progress,
              stage: job.meta?.stage,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              recycling: Boolean(job.meta?.recycling),
            });
          } else if (job.job_type === "stt_transcribe") {
            useSttProgressStore.getState().setActive({
              jobId: job.id,
              status: job.status,
              progress: job.progress,
              stage: job.meta?.stage,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              processedSec: job.meta?.processed_sec,
              totalSec: job.meta?.total_sec,
              recycling: Boolean(job.meta?.recycling),
            });
          } else if (PRODUCTION_JOB_TYPES.has(job.job_type as ProductionJobType)) {
            useProductionProgressStore.getState().setJob({
              jobId: job.id,
              jobType: job.job_type as ProductionJobType,
              status: job.status,
              progress: job.progress,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              subChunk: job.meta?.sub_chunk,
              subTotal: job.meta?.sub_total,
              stage: job.meta?.stage,
              outputStem: job.meta?.output_stem,
              format: job.meta?.format,
              workersUsed: job.meta?.workers_used,
            });
          }
        }
      })
      .catch(() => {});

    const es = new EventSource(`${baseUrl}/api/v1/events`);
    const musicToasts = new Map<string, { toastId: string; stage: string }>();
    const runtimeToasts = new Map<string, string>();

    es.addEventListener("pool.status", () => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
    });

    es.addEventListener("model.loading", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent<string>).data) as {
          data: {
            model_id?: string;
            repo_id?: string;
            stage?: string;
            loading?: boolean;
          };
        };
        const data = parsed.data;
        const modelId = data?.model_id;
        if (!modelId) return;
        if (data.loading) {
          useModelLoadStore.getState().setLoading(modelId, {
            jobId: "pool",
            modelId,
            repoId: data.repo_id || "",
            stage: data.stage === "provisioning" ? "provisioning" : "loading",
          });
        } else if (data.loading === false) {
          useModelLoadStore.getState().clearLoading(modelId);
        }
      } catch {
        // ignore malformed model.loading payloads
      }
    });

    es.addEventListener("job.status", (ev) => {
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      try {
        const parsed = JSON.parse((ev as MessageEvent<string>).data) as {
          data: {
            id: string;
            job_type: string;
            status: string;
            progress: number;
            error_message?: string | null;
            meta?: {
              model_id?: string;
              repo_id?: string;
              chunk?: number;
              total_chunks?: number;
              sub_chunk?: number;
              sub_total?: number;
              processed_sec?: number;
              total_sec?: number;
              recycling?: boolean;
              stage?: string;
              output_stem?: string;
              format?: string;
              workers_used?: number;
            };
          };
        };
        const job = parsed.data;
        if (job?.job_type === "tts_generate") {
          const modelId = job.meta?.model_id;
          const stage = job.meta?.stage;
          if (job.status === "running" || job.status === "queued") {
            useTtsProgressStore.getState().setActive({
              jobId: job.id,
              status: job.status,
              progress: job.progress,
              stage,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              recycling: Boolean(job.meta?.recycling),
            });
            if (modelId && (stage === "loading" || stage === "provisioning")) {
              useModelLoadStore.getState().setLoading(modelId, {
                jobId: job.id,
                modelId,
                repoId: job.meta?.repo_id || "",
                stage,
              });
            } else if (
              modelId &&
              (useModelLoadStore.getState().active[modelId]?.jobId === job.id ||
                useModelLoadStore.getState().active[modelId]?.jobId === "pending")
            ) {
              useModelLoadStore.getState().clearLoading(modelId);
            }
          } else {
            useTtsProgressStore.getState().clear();
            if (
              modelId &&
              (useModelLoadStore.getState().active[modelId]?.jobId === job.id ||
                useModelLoadStore.getState().active[modelId]?.jobId === "pending")
            ) {
              useModelLoadStore.getState().clearLoading(modelId);
            }
          }
        } else if (job?.job_type === "stt_transcribe") {
          const modelId = job.meta?.model_id;
          const stage = job.meta?.stage;
          if (job.status === "running" || job.status === "queued") {
            useSttProgressStore.getState().setActive({
              jobId: job.id,
              status: job.status,
              progress: job.progress,
              stage,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              processedSec: job.meta?.processed_sec,
              totalSec: job.meta?.total_sec,
              recycling: Boolean(job.meta?.recycling),
            });
            if (modelId && (stage === "loading" || stage === "provisioning")) {
              useModelLoadStore.getState().setLoading(modelId, {
                jobId: job.id,
                modelId,
                repoId: job.meta?.repo_id || "",
                stage,
              });
            } else if (
              modelId &&
              (useModelLoadStore.getState().active[modelId]?.jobId === job.id ||
                useModelLoadStore.getState().active[modelId]?.jobId === "pending")
            ) {
              useModelLoadStore.getState().clearLoading(modelId);
            }
          } else {
            useSttProgressStore.getState().clear();
            if (
              modelId &&
              (useModelLoadStore.getState().active[modelId]?.jobId === job.id ||
                useModelLoadStore.getState().active[modelId]?.jobId === "pending")
            ) {
              useModelLoadStore.getState().clearLoading(modelId);
            }
          }
        } else if (job?.job_type === "hf_install") {
          if (job.status !== "running" && job.status !== "queued") {
            if (job.status !== "cancelled" && job.meta?.repo_id) {
              clearProgress(job.meta.repo_id);
            }
            queryClient.invalidateQueries({ queryKey: ["models"] });
            queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
            queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
          }
        } else if (job?.job_type === "model_load") {
          const modelId = job.meta?.model_id;
          if (modelId) {
            const repoId = job.meta?.repo_id || "";
            const shortName = repoId.split("/").pop() || repoId || modelId;
            if (job.status === "running" || job.status === "queued") {
              useModelLoadStore.getState().setLoading(modelId, {
                jobId: job.id,
                modelId,
                repoId,
                stage: job.meta?.stage === "provisioning" ? "provisioning" : "loading",
              });
            } else {
              useModelLoadStore.getState().clearLoading(modelId);
              queryClient.invalidateQueries({ queryKey: ["models"] });
              queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
              queryClient.invalidateQueries({ queryKey: ["system-status"] });
              queryClient.invalidateQueries({ queryKey: ["adapters"] });
              if (job.status === "completed") {
                toast.success(translate("toastModelLoaded"), { description: shortName });
              } else if (job.status === "failed") {
                toast.danger(translate("toastErrorTitle"), {
                  description: job.error_message || "Model activation failed",
                  timeout: 8000,
                });
              }
            }
          }
        } else if (job && PRODUCTION_JOB_TYPES.has(job.job_type as ProductionJobType)) {
          const prodType = job.job_type as ProductionJobType;
          const isRunning = job.status === "running" || job.status === "queued";
          if (isRunning) {
            useProductionProgressStore.getState().setJob({
              jobId: job.id,
              jobType: prodType,
              status: job.status,
              progress: job.progress,
              chunk: job.meta?.chunk,
              totalChunks: job.meta?.total_chunks,
              subChunk: job.meta?.sub_chunk,
              subTotal: job.meta?.sub_total,
              stage: job.meta?.stage,
              outputStem: job.meta?.output_stem,
              format: job.meta?.format,
              workersUsed: job.meta?.workers_used,
            });
          } else {
            const wasTracked = Boolean(useProductionProgressStore.getState().active[prodType]);
            useProductionProgressStore.getState().clearJob(prodType);
            queryClient.invalidateQueries({ queryKey: ["engine-jobs"] });
            if (prodType === "srt_dubbing" && job.status === "completed" && wasTracked) {
              if (!isLocalDubbingRunnerActive()) {
                toast.success(translate("toastExportReady"), {
                  description: job.meta?.output_stem || undefined,
                });
              }
            }
          }

          if (MUSIC_JOB_TYPES.has(prodType)) {
            if (isRunning) {
              const stageKey = job.meta?.stage ?? "";
              const title = translate(musicJobTitleKey(prodType));
              const description = translate(musicStageDescKey(stageKey));
              const existing = musicToasts.get(job.id);
              if (!existing) {
                const toastId = toast(title, {
                  description,
                  isLoading: true,
                  timeout: 0,
                  variant: "accent",
                });
                musicToasts.set(job.id, { toastId, stage: stageKey });
              } else if (existing.stage !== stageKey) {
                toast.update(existing.toastId, title, {
                  description,
                  isLoading: true,
                  timeout: 0,
                  variant: "accent",
                });
                existing.stage = stageKey;
              }
            } else {
              const existing = musicToasts.get(job.id);
              if (existing) {
                toast.close(existing.toastId);
                musicToasts.delete(job.id);
              }
            }
          }
        }
      } catch {
        // ignore malformed job.status payloads
      }
    });

    es.addEventListener("download.progress", (ev) => {
      const parsed = JSON.parse((ev as MessageEvent<string>).data) as {
        data: {
          repo_id: string;
          status: string;
          progress: number;
          error?: string;
          downloaded_bytes?: number;
          total_bytes?: number;
          speed_bytes_per_sec?: number;
          files_done?: number;
          files_total?: number;
          bundle_id?: string;
          bundle_name?: string;
          bundle_step?: number;
          bundle_total?: number;
        };
      };
      const {
        repo_id,
        status,
        progress,
        error,
        downloaded_bytes,
        total_bytes,
        speed_bytes_per_sec,
        files_done,
        files_total,
        bundle_id,
        bundle_name,
        bundle_step,
        bundle_total,
      } = parsed.data;
      const shortName = repo_id.split("/").pop() || repo_id;
      if (status === "completed") {
        clearProgress(repo_id);
        queryClient.invalidateQueries({ queryKey: ["models"] });
        queryClient.invalidateQueries({ queryKey: ["voices"] });
        queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
        queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
        queryClient.invalidateQueries({ queryKey: ["hf-updates"] });
        toast.success(translate("toastDownloadCompleted"), { description: shortName });
      } else if (status === "failed") {
        clearProgress(repo_id);
        toast.danger(translate("toastDownloadFailed"), {
          description: `${shortName}: ${error || "Download failed"}`,
          timeout: 6000,
        });
      } else if (status === "cancelled") {
        clearProgress(repo_id);
        queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
        queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
        toast(translate("toastDownloadCancelled"), { description: shortName });
      } else {
        const prevStatus = useDownloadStore.getState().active[repo_id]?.status;
        setProgress(repo_id, status, progress, {
          downloaded_bytes,
          total_bytes,
          speed_bytes_per_sec,
          files_done,
          files_total,
          bundle_id,
          bundle_name,
          bundle_step,
          bundle_total,
        });
        if (status === "paused" && prevStatus !== "paused") {
          toast(translate("toastDownloadPaused"), { description: shortName });
        }
      }
    });

    es.addEventListener("runtime.progress", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent<string>).data) as {
          data: {
            runtime: string;
            label?: string;
            status: string;
            progress?: number;
            downloaded_bytes?: number;
            total_bytes?: number | null;
            error?: string | null;
          };
        };
        const { runtime, status, progress = 0, downloaded_bytes = 0, total_bytes, error } =
          parsed.data;
        const label = parsed.data.label || runtime;
        const existingId = runtimeToasts.get(runtime);

        if (status === "downloading") {
          const pct = Math.min(99, Math.max(0, Math.round(progress * 100)));
          const sizeText =
            total_bytes && total_bytes > 0
              ? `${pct}% (${formatBytes(downloaded_bytes)} / ${formatBytes(total_bytes)})`
              : formatBytes(downloaded_bytes);
          const title = translate("toastRuntimeDownloading");
          const description = `${label} · ${sizeText}`;
          if (!existingId) {
            const toastId = toast(title, {
              description,
              isLoading: true,
              timeout: 0,
              variant: "accent",
            });
            runtimeToasts.set(runtime, toastId);
          } else {
            toast.update(existingId, title, {
              description,
              isLoading: true,
              timeout: 0,
              variant: "accent",
            });
          }
        } else if (status === "extracting") {
          const title = translate("toastRuntimeDownloading");
          const description = `${label} · ${translate("toastRuntimeExtracting")}`;
          if (!existingId) {
            const toastId = toast(title, {
              description,
              isLoading: true,
              timeout: 0,
              variant: "accent",
            });
            runtimeToasts.set(runtime, toastId);
          } else {
            toast.update(existingId, title, {
              description,
              isLoading: true,
              timeout: 0,
              variant: "accent",
            });
          }
        } else if (status === "completed" || status === "ready") {
          if (existingId) {
            toast.close(existingId);
            runtimeToasts.delete(runtime);
          }
          toast.success(translate("toastRuntimeReady"), { description: label });
        } else if (status === "failed") {
          if (existingId) {
            toast.close(existingId);
            runtimeToasts.delete(runtime);
          }
          if (error) {
            toast.warning(label, { description: error, timeout: 6000 });
          }
        }
      } catch {
        // ignore malformed runtime.progress payloads
      }
    });

    return () => {
      for (const entry of musicToasts.values()) {
        toast.close(entry.toastId);
      }
      musicToasts.clear();
      for (const toastId of runtimeToasts.values()) {
        toast.close(toastId);
      }
      runtimeToasts.clear();
      es.close();
    };
  }, [baseUrl, clearProgress, queryClient, setProgress]);
}

let _localDubbingRunnerActive = false;
export function setLocalDubbingRunnerActive(active: boolean): void {
  _localDubbingRunnerActive = active;
}
export function isLocalDubbingRunnerActive(): boolean {
  return _localDubbingRunnerActive;
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx >= 2 ? 1 : 0)} ${units[idx]}`;
}
