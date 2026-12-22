export const DISK_SAFETY_BUFFER_BYTES = 2 * 1024 * 1024 * 1024;
export const DISK_LOW_REMAINING_WARN_BYTES = 5 * 1024 * 1024 * 1024;
export const ESTIMATED_PYTHON_VENV_BYTES = 2 * 1024 * 1024 * 1024;

export type DiskGuardLevel = "ok" | "warning" | "danger";

export interface DiskSpaceSnapshot {
  mount_point: string;
  available_bytes: number;
  total_bytes: number;
}

export interface BundleDiskSpaceInfo extends DiskSpaceSnapshot {
  safety_buffer_bytes?: number;
  low_warn_bytes?: number;
  estimated_venv_bytes?: number;
  unprovisioned_python_drivers?: string[];
}

export interface DiskSpaceAssessment {
  level: DiskGuardLevel;
  mount_point: string;
  available_bytes: number;
  total_bytes: number;
  download_bytes: number;
  estimated_venv_bytes: number;
  required_bytes: number;
  safety_buffer_bytes: number;
  low_warn_bytes: number;
  remaining_after_bytes: number;
}

export function assessDiskSpace(
  snapshot: DiskSpaceSnapshot | null | undefined,
  downloadBytes: number,
  estimatedVenvBytes = 0,
  safetyBufferBytes = DISK_SAFETY_BUFFER_BYTES,
  lowWarnBytes = DISK_LOW_REMAINING_WARN_BYTES,
): DiskSpaceAssessment | null {
  if (!snapshot || !Number.isFinite(snapshot.available_bytes) || snapshot.total_bytes <= 0) {
    return null;
  }
  const safeDownload = Math.max(0, downloadBytes);
  const safeVenv = Math.max(0, estimatedVenvBytes);
  const required = safeDownload + safeVenv;
  const remainingAfter = snapshot.available_bytes - required;
  const level: DiskGuardLevel =
    snapshot.available_bytes < required + safetyBufferBytes
      ? "danger"
      : remainingAfter < lowWarnBytes
        ? "warning"
        : "ok";
  return {
    level,
    mount_point: snapshot.mount_point,
    available_bytes: snapshot.available_bytes,
    total_bytes: snapshot.total_bytes,
    download_bytes: safeDownload,
    estimated_venv_bytes: safeVenv,
    required_bytes: required,
    safety_buffer_bytes: safetyBufferBytes,
    low_warn_bytes: lowWarnBytes,
    remaining_after_bytes: remainingAfter,
  };
}

export function formatDiskGuardMessage(
  template: string,
  assessment: DiskSpaceAssessment,
  fmt: (bytes: number) => string,
): string {
  const remaining =
    assessment.remaining_after_bytes < 0
      ? `-${fmt(Math.abs(assessment.remaining_after_bytes))}`
      : fmt(assessment.remaining_after_bytes);
  return template
    .replace("{required}", fmt(assessment.required_bytes))
    .replace("{available}", fmt(assessment.available_bytes))
    .replace("{buffer}", fmt(assessment.safety_buffer_bytes))
    .replace("{remaining}", remaining);
}
