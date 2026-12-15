#!/usr/bin/env node
/**
 * Local release builder wrapper:
 *   1. Stages bundled engine, adapter-sdk, uv, ffmpeg, ffprobe, and mcp-bridge via prepare-bundle.mjs
 *   2. Runs `tauri build --config src-tauri/tauri.bundle.conf.json --target <triple> --bundles <list>`
 *   3. Optimizes Rust release intermediates via optimize-target.mjs
 */

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(__filename), "..");
const DESKTOP_DIR = path.join(REPO_ROOT, "apps/desktop");

function detectHostTriple() {
  if (process.platform === "darwin") {
    return process.arch === "arm64" ? "aarch64-apple-darwin" : "x86_64-apple-darwin";
  }
  if (process.platform === "win32") {
    return "x86_64-pc-windows-msvc";
  }
  if (process.platform === "linux") {
    return "x86_64-unknown-linux-gnu";
  }
  throw new Error(`Unsupported host platform: ${process.platform} (${process.arch})`);
}

function defaultBundlesForTarget(target) {
  if (target.includes("apple-darwin")) return "dmg";
  if (target.includes("windows")) return "nsis";
  return "appimage,deb";
}

function parseArgs(argv) {
  let target = detectHostTriple();
  let bundles = null;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--target" && argv[i + 1]) {
      target = argv[i + 1];
      i += 1;
    } else if (arg.startsWith("--target=")) {
      target = arg.slice("--target=".length);
    } else if (arg === "--bundles" && argv[i + 1]) {
      bundles = argv[i + 1];
      i += 1;
    } else if (arg.startsWith("--bundles=")) {
      bundles = arg.slice("--bundles=".length);
    }
  }
  return {
    target,
    bundles: bundles ?? defaultBundlesForTarget(target),
  };
}

function runOrThrow(cmd, args, cwd = REPO_ROOT) {
  const res = spawnSync(cmd, args, {
    cwd,
    stdio: "inherit",
    shell: process.platform === "win32",
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }
}

const { target, bundles } = parseArgs(process.argv.slice(2));
console.log(`[build-release] Building target=${target} bundles=${bundles}`);

runOrThrow("node", ["scripts/prepare-bundle.mjs", "--target", target], REPO_ROOT);
runOrThrow(
  "npx",
  [
    "tauri",
    "build",
    "--config",
    "src-tauri/tauri.bundle.conf.json",
    "--target",
    target,
    "--bundles",
    bundles,
  ],
  DESKTOP_DIR,
);
const bundleList = bundles
  .split(",")
  .map((item) => item.trim().toLowerCase())
  .filter(Boolean);
if (process.platform === "darwin" && (bundleList.includes("dmg") || bundleList.includes("all"))) {
  runOrThrow("node", ["scripts/inject-macos-dmg.mjs", "--target", target], REPO_ROOT);
}
runOrThrow("node", ["scripts/optimize-target.mjs", "--mode=release"], REPO_ROOT);
