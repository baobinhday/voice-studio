import { create } from "zustand";

const WEB_APP = import.meta.env.VITE_WEB_APP === "true";

/** `open` means this server has no sign-in: the desktop app, or the web app without its nginx. */
export type SessionStatus = "checking" | "open" | "signedIn" | "signedOut" | "unreachable";

export type SignInResult = "ok" | "wrong" | "tooMany" | "failed";

export const useSessionStore = create<{ status: SessionStatus }>(() => ({
  status: WEB_APP ? "checking" : "open",
}));

async function readSession(): Promise<SessionStatus> {
  const res = await fetch("/auth/session", { cache: "no-store" });
  if (!res.ok) return "unreachable";
  // The Vite dev server answers unknown paths with the HTML page.
  if (!res.headers.get("Content-Type")?.includes("application/json")) return "open";
  const body = (await res.json()) as { signed_in: boolean };
  return body.signed_in ? "signedIn" : "signedOut";
}

/** Ask the server whether this browser is signed in. Also called after an API call returns 401. */
export async function refreshSession(): Promise<void> {
  if (!WEB_APP) return;
  const status = await readSession().catch(() => "unreachable" as const);
  // A short network failure must not close the workspace someone is working in.
  if (status === "unreachable" && useSessionStore.getState().status === "signedIn") return;
  useSessionStore.setState({ status });
}

export async function signIn(username: string, password: string): Promise<SignInResult> {
  try {
    const res = await fetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    if (res.ok) {
      useSessionStore.setState({ status: "signedIn" });
      return "ok";
    }
    if (res.status === 401) return "wrong";
    return res.status === 429 ? "tooMany" : "failed";
  } catch {
    return "failed";
  }
}

export async function signOut(): Promise<void> {
  const res = await fetch("/auth/logout", { method: "POST" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  // Reload so nothing from this session stays in memory.
  window.location.reload();
}
