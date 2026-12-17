import type { InstalledModel, SystemStatus } from "./api";
import { GIB } from "./memoryGuard";

export const DURATION_PRESETS = [30, 60, 120, 180, 240, 300, 360] as const;

const LONG_SECTION_TAGS = ["intro", "outro", "instrumental", "solo", "interlude"] as const;
const SHORT_SECTION_TAGS = ["verse", "chorus", "bridge", "pre-chorus", "hook"] as const;
const CJK_REGEX = /[\u4e00-\u9fff\u3040-\u30ff]/g;

/** Compute hardware- and model-aware maximum music duration (seconds), mirroring backend policy. */
export function computeMaxMusicDurationSec(
  systemStatus: SystemStatus | undefined,
  model: InstalledModel | null,
): number {
  const totalRamBytes =
    systemStatus?.hardware?.total_ram_bytes ?? systemStatus?.memory?.total_bytes ?? 0;
  const totalRamGib = totalRamBytes > 0 ? totalRamBytes / GIB : 0;
  const vramBytes = systemStatus?.hardware?.vram_bytes ?? 0;
  const vramGib = vramBytes > 0 ? vramBytes / GIB : 0;
  const osName = (systemStatus?.hardware?.os ?? "").toLowerCase();
  const hasDiscreteVram = vramGib > 0 && osName !== "darwin";

  let hwCap = 240;
  if (totalRamGib > 0) {
    if (
      totalRamGib <= 16.5 ||
      (hasDiscreteVram && vramGib <= 8.5 && totalRamGib <= 24.5)
    ) {
      hwCap = 180;
    } else if (totalRamGib <= 28.0 || (hasDiscreteVram && vramGib <= 16.5)) {
      hwCap = 240;
    } else {
      hwCap = 360;
    }
  }

  const driverId = (model?.driver_id ?? "").trim().toLowerCase();
  if (driverId === "transformers") {
    return Math.min(hwCap, 30);
  }
  if (driverId === "heartmula") {
    return Math.min(hwCap, 240);
  }
  return hwCap;
}

/** Estimate natural song duration (seconds) from lyrics, section tags, and BPM. */
export function estimateLyricsDurationSec(opts: {
  lyrics: string;
  bpm?: number | null;
  instrumental?: boolean;
  maxSec: number;
  minSec?: number;
}): { seconds: number; rawSeconds: number; wasCapped: boolean } {
  const maxSec = Math.max(10, opts.maxSec);
  const floorSec = Math.min(opts.minSec ?? 30, maxSec);
  const defaultSec = Math.max(floorSec, Math.min(60, maxSec));

  if (opts.instrumental || !opts.lyrics.trim()) {
    return { seconds: defaultSec, rawSeconds: defaultSec, wasCapped: false };
  }

  let tagSec = 0;
  let hasIntroOrOutro = false;
  const tagMatches = opts.lyrics.toLowerCase().matchAll(/\[([^\]]+)\]/g);
  for (const match of tagMatches) {
    const rawTag = match[1] ?? "";
    if (LONG_SECTION_TAGS.some((tok) => rawTag.includes(tok))) {
      tagSec += 10.0;
      if (rawTag.includes("intro") || rawTag.includes("outro")) {
        hasIntroOrOutro = true;
      }
    } else if (SHORT_SECTION_TAGS.some((tok) => rawTag.includes(tok))) {
      tagSec += 3.0;
    }
  }

  let lyricLinesCount = 0;
  let totalUnits = 0;
  for (const rawLine of opts.lyrics.split(/\r?\n/)) {
    const cleaned = rawLine.replace(/\[[^\]]*\]/g, " ").trim();
    if (!cleaned) continue;
    lyricLinesCount += 1;
    const cjkMatches = cleaned.match(CJK_REGEX);
    const nonCjk = cleaned.replace(CJK_REGEX, " ");
    const words = nonCjk.split(/\s+/).filter(Boolean);
    totalUnits += (cjkMatches ? cjkMatches.length : 0) + words.length;
  }

  if (lyricLinesCount === 0) {
    return { seconds: defaultSec, rawSeconds: defaultSec, wasCapped: false };
  }

  const effectiveBpm = opts.bpm && opts.bpm > 0 ? Math.max(50, Math.min(200, Math.round(opts.bpm))) : 100;
  const wordsPerSec = Math.max(0.9, Math.min(2.6, 1.35 * (effectiveBpm / 100.0)));
  const vocalSec = Math.max(
    totalUnits / wordsPerSec,
    lyricLinesCount * (4.0 * (100.0 / effectiveBpm)),
  );
  const cushionSec = hasIntroOrOutro ? 0.0 : 10.0;
  const rawSeconds = tagSec + vocalSec + cushionSec;
  const rounded = Math.ceil(rawSeconds / 5.0) * 5.0;
  const clamped = Math.max(floorSec, Math.min(maxSec, rounded));

  return {
    seconds: clamped,
    rawSeconds: Math.round(rawSeconds),
    wasCapped: rounded > maxSec,
  };
}

export function formatDurationClock(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  const mins = Math.floor(safe / 60);
  const rem = safe % 60;
  return `${mins}:${rem.toString().padStart(2, "0")}`;
}

export function formatDurationShort(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  if (safe < 60) return `${safe}s`;
  const mins = Math.floor(safe / 60);
  const rem = safe % 60;
  return rem === 0 ? `${mins}m` : `${mins}m ${rem}s`;
}

export function formatDurationPresetLabel(sec: number): string {
  return sec < 60 ? `${sec}s` : `${Math.round(sec / 60)}m`;
}
