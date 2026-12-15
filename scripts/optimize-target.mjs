#!/usr/bin/env node
/**
 * Cross-platform Rust target/ disk optimizer.
 * Modes:
 *   --mode=dev     Keep active incremental caches while pruning stale hashed deps/build/incremental.
 *   --mode=release Remove release intermediates (deps, build, incremental, .fingerprint) while keeping bundles & final binaries.
 *   --mode=full    Remove target/ and legacy nested target/ directories completely.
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
const ROOT_TARGET = path.join(REPO_ROOT, "target");
const LEGACY_TARGETS = [
  path.join(REPO_ROOT, "apps/desktop/src-tauri/target"),
  path.join(REPO_ROOT, "packages/mcp-bridge/target"),
];

const HASHED_NAME_RE = /^(.+)-([0-9a-f]{16})(\.[^.]+)?$/;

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
  pruneStaleHashedDirs(incrementalDir, 2);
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

function pruneStaleHashedFiles(depsDir, keepCount = 3) {
  if (!fs.existsSync(depsDir)) return;
  const groups = new Map();
  for (const entry of fs.readdirSync(depsDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const match = entry.name.match(HASHED_NAME_RE);
    if (!match) continue;
    const key = `${match[1]}${match[3] ?? ""}`;
    const fullPath = path.join(depsDir, entry.name);
    let mtimeMs = 0;
    try {
      mtimeMs = fs.statSync(fullPath).mtimeMs;
    } catch {
      continue;
    }
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({ fullPath, mtimeMs });
  }

  for (const list of groups.values()) {
    list.sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (let i = keepCount; i < list.length; i += 1) {
      removePathSafe(list[i].fullPath);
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
    pruneStaleHashedFiles(path.join(debugDir, "deps"), 6);
    pruneStaleHashedDirs(path.join(debugDir, "build"), 6);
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

function runOptimize(mode) {
  const beforeBytes =
    getSizeBytes(ROOT_TARGET) +
    LEGACY_TARGETS.reduce((sum, p) => sum + getSizeBytes(p), 0);

  for (const legacy of LEGACY_TARGETS) {
    removePathSafe(legacy);
  }

  if (mode === "full") {
    removePathSafe(ROOT_TARGET);
  } else if (mode === "release") {
    optimizeRelease(ROOT_TARGET);
  } else {
    optimizeDev(ROOT_TARGET);
  }

  const afterBytes = getSizeBytes(ROOT_TARGET);
  const freedBytes = Math.max(0, beforeBytes - afterBytes);
  console.log(
    `[target-opt] mode=${mode} | freed ${formatBytes(freedBytes)} | target size: ${formatBytes(afterBytes)}`,
  );
}

function parseCli(argv) {
  const sepIndex = argv.indexOf("--");
  const optArgs = sepIndex === -1 ? argv : argv.slice(0, sepIndex);
  const cmdArgs = sepIndex === -1 ? [] : argv.slice(sepIndex + 1);

  let mode = "dev";
  for (const arg of optArgs) {
    if (arg.startsWith("--mode=")) {
      const val = arg.slice("--mode=".length);
      if (val === "dev" || val === "release" || val === "full") {
        mode = val;
      } else {
        console.error(`Unsupported mode: ${val}. Expected dev, release, or full.`);
        process.exit(2);
      }
    }
  }
  return { mode, cmdArgs };
}

const { mode, cmdArgs } = parseCli(process.argv.slice(2));

if (cmdArgs.length === 0) {
  runOptimize(mode);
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
    runOptimize(mode);
    if (signal) {
      process.exit(1);
    }
    process.exit(code ?? 0);
  });
}
