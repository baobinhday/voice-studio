import type { InstalledModel, ModelTaskType, SystemStatus } from "./api";

export const GIB = 1024 ** 3;

export type MemoryRiskLevel = "ok" | "warning" | "critical";

export type MemoryRiskReason =
  | "insufficient_total_ram"
  | "low_available_ram"
  | "high_ram_pressure"
  | "low_vram_offload"
  | "cpu_only_slow";

export interface MemoryRiskAssessment {
  level: MemoryRiskLevel;
  reasons: MemoryRiskReason[];
  requiredBytes: number;
  baseRequiredBytes: number;
  availableBytes: number;
  totalRamBytes: number;
  ramPercent: number;
  vramBytes: number | null;
  hasDiscreteVramWarning: boolean;
  willAutoUnloadCount: number;
  willAutoUnloadNames: string[];
  modelLoaded: boolean;
}

const DEFAULT_TASK_RAM_BYTES: Record<ModelTaskType, number> = {
  music: 6.0 * GIB,
  svc: 4.2 * GIB,
  stem: 2.0 * GIB,
  tts: 2.5 * GIB,
  stt: 2.5 * GIB,
};

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

export function assessMemoryRisk({
  systemStatus,
  model,
  estimatedRamBytes,
  taskType,
  extraRamBytes = 0,
  isMusicPipeline = false,
}: {
  systemStatus: SystemStatus | undefined;
  model?: Pick<
    InstalledModel,
    "id" | "hf_repo_id" | "task_type" | "size_bytes" | "loaded" | "estimated_ram_bytes"
  > | null;
  estimatedRamBytes?: number;
  taskType?: ModelTaskType;
  extraRamBytes?: number;
  isMusicPipeline?: boolean;
}): MemoryRiskAssessment {
  const resolvedTask: ModelTaskType = model?.task_type ?? taskType ?? "music";
  const baseRequiredBytes =
    (estimatedRamBytes && estimatedRamBytes > 0 ? estimatedRamBytes : undefined) ??
    (model?.estimated_ram_bytes && model.estimated_ram_bytes > 0
      ? model.estimated_ram_bytes
      : undefined) ??
    (model?.size_bytes && model.size_bytes > 0
      ? Math.round(model.size_bytes * 1.4)
      : undefined) ??
    DEFAULT_TASK_RAM_BYTES[resolvedTask];

  const modelLoaded = Boolean(model?.loaded);
  const safeExtra = Math.max(0, extraRamBytes);
  const requiredBytes = modelLoaded
    ? Math.max(Math.round(1.2 * GIB), safeExtra)
    : baseRequiredBytes + safeExtra;

  if (!systemStatus) {
    return {
      level: "ok",
      reasons: [],
      requiredBytes,
      baseRequiredBytes,
      availableBytes: 0,
      totalRamBytes: 0,
      ramPercent: 0,
      vramBytes: null,
      hasDiscreteVramWarning: false,
      willAutoUnloadCount: 0,
      willAutoUnloadNames: [],
      modelLoaded,
    };
  }

  const availableBytes = systemStatus.memory?.available_bytes ?? 0;
  const totalRamBytes =
    systemStatus.memory?.total_bytes ?? systemStatus.hardware?.total_ram_bytes ?? 0;
  const ramPercent = systemStatus.memory?.percent ?? 0;
  const vramBytes = systemStatus.hardware?.vram_bytes ?? null;
  const accels = new Set((systemStatus.hardware?.accelerators ?? []).map((a) => a.toLowerCase()));
  const hasMlx = accels.has("mlx");
  const hasDiscreteGpu = !hasMlx && (accels.has("cuda") || accels.has("rocm"));
  const hasAnyGpu = hasMlx || accels.has("cuda") || accels.has("rocm") || accels.has("mps");

  const slots = Object.values(systemStatus.pool?.slots ?? {});
  const otherLoadedSlots = slots.filter((slot) => !model || slot.model_id !== model.id);
  const tightForOthers =
    isMusicPipeline ||
    resolvedTask === "music" ||
    ((resolvedTask === "stem" || resolvedTask === "svc") &&
      (ramPercent >= 80 || availableBytes < Math.max(requiredBytes + 2 * GIB, 8 * GIB))) ||
    availableBytes < requiredBytes + GIB;
  const willAutoUnloadNames = tightForOthers
    ? otherLoadedSlots.map((slot) => shortRepoName(slot.hf_repo_id))
    : [];

  const reasons: MemoryRiskReason[] = [];
  let level: MemoryRiskLevel = "ok";

  const pushReason = (reason: MemoryRiskReason) => {
    if (!reasons.includes(reason)) reasons.push(reason);
  };

  if (totalRamBytes > 0 && totalRamBytes < baseRequiredBytes) {
    level = "critical";
    pushReason("insufficient_total_ram");
  }

  if (modelLoaded) {
    if (availableBytes < Math.max(1.2 * GIB, safeExtra * 0.8) || ramPercent >= 92) {
      level = "critical";
      pushReason(ramPercent >= 92 ? "high_ram_pressure" : "low_available_ram");
    } else if (
      (safeExtra > 0 && availableBytes < Math.max(1.8 * GIB, safeExtra * 1.15)) ||
      ramPercent >= 82
    ) {
      if (level !== "critical") level = "warning";
      pushReason(ramPercent >= 82 ? "high_ram_pressure" : "low_available_ram");
    }
  } else {
    if (availableBytes < requiredBytes * 0.72 || availableBytes < 1.5 * GIB) {
      level = "critical";
      pushReason("low_available_ram");
    } else if (availableBytes < requiredBytes * 1.15) {
      if (level !== "critical") level = "warning";
      pushReason("low_available_ram");
    }

    if (ramPercent >= 88) {
      level = "critical";
      pushReason("high_ram_pressure");
    } else if (ramPercent >= 78) {
      if (level !== "critical") level = "warning";
      pushReason("high_ram_pressure");
    }
  }

  const hasDiscreteVramWarning = Boolean(
    hasDiscreteGpu && vramBytes != null && vramBytes > 0 && vramBytes < baseRequiredBytes,
  );
  if (hasDiscreteVramWarning) {
    if (level === "ok") level = "warning";
    pushReason("low_vram_offload");
  }

  if (!hasAnyGpu && (resolvedTask === "music" || resolvedTask === "svc")) {
    if (level === "ok") level = "warning";
    pushReason("cpu_only_slow");
  }

  return {
    level,
    reasons,
    requiredBytes,
    baseRequiredBytes,
    availableBytes,
    totalRamBytes,
    ramPercent,
    vramBytes,
    hasDiscreteVramWarning,
    willAutoUnloadCount: willAutoUnloadNames.length,
    willAutoUnloadNames,
    modelLoaded,
  };
}
