#!/usr/bin/env node
// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
/**
 * Cross-platform Rust target/ disk optimizer across all Cargo workspaces.
 * Modes:
 *   --mode=dev     Keep active incremental caches while pruning stale hashed deps/build/incremental.
 *   --mode=release Remove release intermediates (deps, build, incremental, .fingerprint) while keeping bundles & final binaries.
 *   --mode=slim    Remove all debug/ profiles and release intermediates while keeping final release binaries & bundles.
 *   --mode=full    Remove selected target/ and legacy nested target/ directories completely.
 *
 * Options:
 *   --only=root,studio-engine,native-worker,vieneu-worker  Limit optimization to specific Cargo workspaces.
 *
 * Optionally wrap a command:
 *   node scripts/optimize-target.mjs --mode=dev -- npx tauri dev
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(__filename), "..");
const WORKSPACE_TARGETS = {
  root: path.join(REPO_ROOT, "target"),
  "studio-engine": path.join(REPO_ROOT, "packages/studio-engine/target"),
  "native-worker": path.join(REPO_ROOT, "packages/native-worker/target"),
  "vieneu-worker": path.join(REPO_ROOT, "packages/vieneu-worker/target"),
};
const LEGACY_TARGETS = [
  path.join(REPO_ROOT, "apps/desktop/src-tauri/target"),
  path.join(REPO_ROOT, "packages/mcp-bridge/target"),
];

const HASHED_NAME_RE = /^(.+)-([0-9a-f]{16})(?:\..+)?$/;

function getSizeBytes(targetPath) {
  if (!fs.existsSync(targetPath)) return 0;
  let total = 0;
  const stack = [targetPath];
  while (stack.length > 0) {
    const current = stack.pop();
    let stat;
    try {
      stat = fs.lstatSync(current);
    } catch {
      continue;
    }
    if (stat.isSymbolicLink()) continue;
    if (stat.isFile()) {
      total += stat.size;
    } else if (stat.isDirectory()) {
      let entries = [];
      try {
        entries = fs.readdirSync(current);
      } catch {
        continue;
      }
      for (const name of entries) {
        stack.push(path.join(current, name));
      }
    }
  }
  return total;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(1)} ${units[idx]}`;
}

function removePathSafe(p) {
  try {
    fs.rmSync(p, { recursive: true, force: true });
  } catch {
    // ignore permission/in-use errors
  }
}

function pruneStaleHashedDirs(parentDir, keepCount = 1) {
  if (!fs.existsSync(parentDir)) return;
  const groups = new Map();
  for (const entry of fs.readdirSync(parentDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const match = entry.name.match(HASHED_NAME_RE);
    if (!match) continue;
    const prefix = match[1];
    const fullPath = path.join(parentDir, entry.name);
    let mtimeMs = 0;
    try {
      mtimeMs = fs.statSync(fullPath).mtimeMs;
    } catch {
      continue;
    }
    if (!groups.has(prefix)) groups.set(prefix, []);
    groups.get(prefix).push({ fullPath, mtimeMs });
  }

  for (const list of groups.values()) {
    list.sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (let i = keepCount; i < list.length; i += 1) {
      removePathSafe(list[i].fullPath);
    }
  }
}

function pruneIncrementalSessions(incrementalDir) {
  pruneStaleHashedDirs(incrementalDir, 1);
  if (!fs.existsSync(incrementalDir)) return;
  for (const crateDir of fs.readdirSync(incrementalDir, { withFileTypes: true })) {
    if (!crateDir.isDirectory()) continue;
    const cratePath = path.join(incrementalDir, crateDir.name);
    const sessions = [];
    for (const item of fs.readdirSync(cratePath, { withFileTypes: true })) {
      if (!item.isDirectory() || !item.name.startsWith("s-")) continue;
      const fullPath = path.join(cratePath, item.name);
      try {
        sessions.push({ fullPath, mtimeMs: fs.statSync(fullPath).mtimeMs });
      } catch {
        // ignore
      }
    }
    sessions.sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (let i = 1; i < sessions.length; i += 1) {
      removePathSafe(sessions[i].fullPath);
    }
  }
}

function pruneStaleHashedFiles(depsDir, keepHashes = 2) {
  if (!fs.existsSync(depsDir)) return;
  const groups = new Map();
  for (const entry of fs.readdirSync(depsDir, { withFileTypes: true })) {
    const isDsymDir = entry.isDirectory() && entry.name.endsWith(".dSYM");
    if (!entry.isFile() && !isDsymDir) continue;
    const match = entry.name.match(HASHED_NAME_RE);
    if (!match) continue;
    const prefix = match[1];
    const hash = match[2];
    const fullPath = path.join(depsDir, entry.name);
    let mtimeMs = 0;
    try {
      mtimeMs = fs.statSync(fullPath).mtimeMs;
    } catch {
      continue;
    }
    if (!groups.has(prefix)) groups.set(prefix, new Map());
    const buckets = groups.get(prefix);
    if (!buckets.has(hash)) buckets.set(hash, { newestMtimeMs: mtimeMs, paths: [] });
    const bucket = buckets.get(hash);
    if (mtimeMs > bucket.newestMtimeMs) bucket.newestMtimeMs = mtimeMs;
    bucket.paths.push(fullPath);
  }

  for (const buckets of groups.values()) {
    const sorted = [...buckets.values()].sort((a, b) => b.newestMtimeMs - a.newestMtimeMs);
    for (let i = keepHashes; i < sorted.length; i += 1) {
      for (const p of sorted[i].paths) {
        removePathSafe(p);
      }
    }
  }
}

function findProfileDirs(rootTarget, profileName) {
  const dirs = [];
  const direct = path.join(rootTarget, profileName);
  if (fs.existsSync(direct)) dirs.push(direct);

  if (fs.existsSync(rootTarget)) {
    for (const entry of fs.readdirSync(rootTarget, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      if (entry.name === "debug" || entry.name === "release" || entry.name === "tmp") continue;
      const nested = path.join(rootTarget, entry.name, profileName);
      if (fs.existsSync(nested)) dirs.push(nested);
    }
  }
  return dirs;
}

function optimizeDev(rootTarget) {
  for (const debugDir of findProfileDirs(rootTarget, "debug")) {
    for (const entry of fs.readdirSync(debugDir, { withFileTypes: true })) {
      if (entry.isFile() && /\.(a|dylib)$/i.test(entry.name)) {
        removePathSafe(path.join(debugDir, entry.name));
      }
    }
    pruneIncrementalSessions(path.join(debugDir, "incremental"));
    pruneStaleHashedFiles(path.join(debugDir, "deps"), 2);
    pruneStaleHashedDirs(path.join(debugDir, "build"), 2);
  }
}

function optimizeRelease(rootTarget) {
  const intermediateDirs = ["deps", "build", "incremental", ".fingerprint", "examples"];
  for (const releaseDir of findProfileDirs(rootTarget, "release")) {
    for (const sub of intermediateDirs) {
      removePathSafe(path.join(releaseDir, sub));
    }
    for (const entry of fs.readdirSync(releaseDir, { withFileTypes: true })) {
      if (entry.isFile() && /\.(d|rlib|a)$/i.test(entry.name)) {
        removePathSafe(path.join(releaseDir, entry.name));
      }
    }
  }
}

function optimizeSlim(rootTarget) {
  for (const debugDir of findProfileDirs(rootTarget, "debug")) {
    removePathSafe(debugDir);
  }
  optimizeRelease(rootTarget);
}

function runOptimize(mode, onlyTargets) {
  const selectedNames =
    onlyTargets && onlyTargets.length > 0 ? onlyTargets : Object.keys(WORKSPACE_TARGETS);
  const selectedPaths = selectedNames.map((name) => WORKSPACE_TARGETS[name]);

  const beforeBytes =
    selectedPaths.reduce((sum, p) => sum + getSizeBytes(p), 0) +
    LEGACY_TARGETS.reduce((sum, p) => sum + getSizeBytes(p), 0);

  for (const legacy of LEGACY_TARGETS) {
    removePathSafe(legacy);
  }

  for (const targetDir of selectedPaths) {
    if (!fs.existsSync(targetDir)) continue;
    if (mode === "full") {
      removePathSafe(targetDir);
    } else if (mode === "slim") {
      optimizeSlim(targetDir);
    } else if (mode === "release") {
      optimizeRelease(targetDir);
    } else {
      optimizeDev(targetDir);
    }
  }

  const afterBytes = selectedPaths.reduce((sum, p) => sum + getSizeBytes(p), 0);
  const freedBytes = Math.max(0, beforeBytes - afterBytes);
  console.log(
    `[target-opt] mode=${mode} targets=${selectedNames.join(",")} | before: ${formatBytes(beforeBytes)} -> after: ${formatBytes(afterBytes)} (freed ${formatBytes(freedBytes)})`,
  );
}

function parseCli(argv) {
  const sepIndex = argv.indexOf("--");
  const optArgs = sepIndex === -1 ? argv : argv.slice(0, sepIndex);
  const cmdArgs = sepIndex === -1 ? [] : argv.slice(sepIndex + 1);

  let mode = "dev";
  let only = null;
  for (const arg of optArgs) {
    if (arg.startsWith("--mode=")) {
      const val = arg.slice("--mode=".length);
      if (val === "dev" || val === "release" || val === "slim" || val === "full") {
        mode = val;
      } else {
        console.error(`Unsupported mode: ${val}. Expected dev, release, slim, or full.`);
        process.exit(2);
      }
    } else if (arg.startsWith("--only=")) {
      const raw = arg.slice("--only=".length);
      const list = raw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      for (const name of list) {
        if (!Object.hasOwn(WORKSPACE_TARGETS, name)) {
          console.error(
            `Unknown target '${name}'. Expected one of: ${Object.keys(WORKSPACE_TARGETS).join(", ")}.`,
          );
          process.exit(2);
        }
      }
      only = list;
    }
  }
  return { mode, only, cmdArgs };
}

const { mode, only, cmdArgs } = parseCli(process.argv.slice(2));

if (cmdArgs.length === 0) {
  runOptimize(mode, only);
} else {
  const [cmd, ...rest] = cmdArgs;
  const child = spawn(cmd, rest, {
    stdio: "inherit",
    shell: process.platform === "win32",
  });

  const forwardSignal = (sig) => {
    if (!child.killed) child.kill(sig);
  };
  process.on("SIGINT", () => forwardSignal("SIGINT"));
  process.on("SIGTERM", () => forwardSignal("SIGTERM"));

  child.on("exit", (code, signal) => {
    runOptimize(mode, only);
    if (signal) {
      process.exit(1);
    }
    process.exit(code ?? 0);
  });
}
