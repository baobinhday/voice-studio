// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import pkg from "../../package.json";

export const APP_VERSION: string = pkg.version;
/** Releases offer desktop installers; the web app is updated with its Docker image. */
export const HAS_UPDATE_CHECK = import.meta.env.VITE_WEB_APP !== "true";
export const GITHUB_RELEASES_API_URL =
  "https://api.github.com/repos/nasa8x/voice-studio/releases/latest";
export const GITHUB_RELEASES_PAGE_URL =
  "https://github.com/nasa8x/voice-studio/releases";

export interface AvailableReleaseUpdate {
  version: string;
  url: string;
}

export function isNewerVersion(latestTag: string, currentVersion: string): boolean {
  const parse = (raw: string): number[] =>
    raw
      .trim()
      .replace(/^[vV]/, "")
      .split("-")[0]
      .split(".")
      .map((part) => Number.parseInt(part, 10) || 0);

  const latest = parse(latestTag);
  const current = parse(currentVersion);
  const maxLen = Math.max(latest.length, current.length);
  for (let i = 0; i < maxLen; i += 1) {
    const a = latest[i] ?? 0;
    const b = current[i] ?? 0;
    if (a > b) return true;
    if (a < b) return false;
  }
  return false;
}

/** Silently check GitHub Releases for a newer version; returns null if current or unreachable. */
export async function checkLatestRelease(): Promise<AvailableReleaseUpdate | null> {
  try {
    const res = await fetch(GITHUB_RELEASES_API_URL, {
      headers: { Accept: "application/vnd.github+json" },
    });
    if (!res.ok) {
      return null;
    }
    const data = (await res.json()) as { tag_name?: string; html_url?: string };
    const latestTag = data.tag_name?.trim() || "";
    if (!latestTag || !isNewerVersion(latestTag, APP_VERSION)) {
      return null;
    }
    return {
      version: latestTag,
      url: data.html_url?.trim() || GITHUB_RELEASES_PAGE_URL,
    };
  } catch {
    return null;
  }
}
