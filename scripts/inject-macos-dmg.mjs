#!/usr/bin/env node
/**
 * macOS DMG post-processor and Tauri CLI wrapper that injects `install.txt`
 * into the root of generated `.dmg` disk images while preserving `.app`,
 * the `Applications` symlink, `.VolumeIcon.icns`, and `.DS_Store`.
 *
 * Modes:
 *   1. Wrapper: `node scripts/inject-macos-dmg.mjs --wrap-tauri <tauriArgs...>`
 *   2. Direct:  `node scripts/inject-macos-dmg.mjs [--target <triple>] [--debug] [--dmg <path>] [--install-file <path>]`
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(__filename), "..");
const DESKTOP_DIR = path.join(REPO_ROOT, "apps/desktop");
const TAURI_CLI_JS = path.join(DESKTOP_DIR, "node_modules/@tauri-apps/cli/tauri.js");
const DEFAULT_INSTALL_TXT = path.join(DESKTOP_DIR, "src-tauri/install.txt");

/** Sleep synchronously without busy-waiting. */
function sleepMs(ms) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/** Run `hdiutil` and throw a descriptive error on non-zero exit. */
function runHdiutil(args, allowFailure = false) {
  const res = spawnSync("hdiutil", args, { encoding: "utf-8" });
  if (res.error) throw res.error;
  if (res.status !== 0 && !allowFailure) {
    const details = [res.stdout, res.stderr].filter(Boolean).join("\n").trim();
    throw new Error(`hdiutil ${args.join(" ")} failed (${res.status}): ${details}`);
  }
  return res;
}

/** Detach a mounted DMG volume, retrying so Spotlight indexing does not cause flakes. */
function detachWithRetry(mountPoint) {
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    const args = attempt === 3 ? ["detach", mountPoint, "-force"] : ["detach", mountPoint];
    const res = runHdiutil(args, true);
    if (res.status === 0) return;
    if (attempt < 3) {
      sleepMs(1000);
    } else {
      const details = [res.stdout, res.stderr].filter(Boolean).join("\n").trim();
      throw new Error(`Failed to detach ${mountPoint}: ${details}`);
    }
  }
}

/** Inject `installFile` into the root of a single `.dmg` archive via UDZO <-> UDRW. */
function injectIntoDmg(dmgPath, installFile) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "vs-dmg-"));
  const rwDmg = path.join(tmpDir, "rw.dmg");
  const outDmg = path.join(tmpDir, "out.dmg");
  const mntDir = path.join(tmpDir, "mnt");

  try {
    runHdiutil(["convert", dmgPath, "-format", "UDRW", "-o", rwDmg]);

    // Give read-write image small headroom so tightly-sized DMGs do not hit ENOSPC.
    const sizeMb = Math.ceil(fs.statSync(rwDmg).size / (1024 * 1024)) + 10;
    const resizeRes = runHdiutil(["resize", "-size", `${sizeMb}m`, rwDmg], true);
    if (resizeRes.status !== 0) {
      const msg = [resizeRes.stdout, resizeRes.stderr].filter(Boolean).join(" ").trim();
      console.warn(`[inject-macos-dmg] Warning: hdiutil resize skipped (${msg})`);
    }

    fs.mkdirSync(mntDir, { recursive: true });
    runHdiutil(["attach", rwDmg, "-mountpoint", mntDir, "-nobrowse", "-noautoopen", "-readwrite"]);

    let mounted = true;
    try {
      fs.copyFileSync(installFile, path.join(mntDir, "install.txt"));
    } finally {
      if (mounted) {
        detachWithRetry(mntDir);
        mounted = false;
      }
    }

    runHdiutil([
      "convert",
      rwDmg,
      "-format",
      "UDZO",
      "-imagekey",
      "zlib-level=9",
      "-ov",
      "-o",
      outDmg,
    ]);

    // Copy rather than rename to avoid EXDEV when os.tmpdir() and workspace live on different volumes.
    fs.copyFileSync(outDmg, dmgPath);
    console.log(`[inject-macos-dmg] Injected install.txt into ${dmgPath}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

/** Resolve the Cargo bundle DMG directory for the given target and build profile. */
function resolveDmgDir(target, debug) {
  const targetBase = process.env.CARGO_TARGET_DIR
    ? path.resolve(process.env.CARGO_TARGET_DIR)
    : path.join(REPO_ROOT, "target");
  const profile = debug ? "debug" : "release";
  return target
    ? path.join(targetBase, target, profile, "bundle/dmg")
    : path.join(targetBase, profile, "bundle/dmg");
}

/** Collect built `.dmg` files inside `dmgDir`, skipping temporary `rw.*.dmg` artifacts. */
function collectDmgs(dmgDir) {
  if (!fs.existsSync(dmgDir)) return [];
  return fs
    .readdirSync(dmgDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".dmg") && !entry.name.startsWith("rw."))
    .map((entry) => path.join(dmgDir, entry.name))
    .sort();
}

/** Inject `installFile` into either an explicit `--dmg` or all built DMGs in the bundle dir. */
function injectAllDmgs({ target = null, debug = false, dmgPath = null, installFile = DEFAULT_INSTALL_TXT }) {
  if (process.platform !== "darwin") {
    console.log("[inject-macos-dmg] Skipping on non-macOS platform");
    return;
  }

  const resolvedInstallFile = path.resolve(installFile);
  if (!fs.existsSync(resolvedInstallFile)) {
    throw new Error(`Install instructions file not found: ${resolvedInstallFile}`);
  }

  let dmgs;
  if (dmgPath) {
    const resolvedDmg = path.resolve(dmgPath);
    if (!fs.existsSync(resolvedDmg)) {
      throw new Error(`DMG file not found: ${resolvedDmg}`);
    }
    dmgs = [resolvedDmg];
  } else {
    const dmgDir = resolveDmgDir(target, debug);
    dmgs = collectDmgs(dmgDir);
    if (dmgs.length === 0) {
      throw new Error(`No .dmg files found in ${dmgDir}`);
    }
  }

  for (const file of dmgs) {
    injectIntoDmg(file, resolvedInstallFile);
  }
}

/** Extract `--target`, `--debug`, and `--bundles` flags from `tauri build` arguments. */
function parseTauriBuildFlags(args) {
  let target = null;
  let debug = false;
  let bundles = null;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if ((arg === "--target" || arg === "-t") && args[i + 1]) {
      target = args[i + 1];
      i += 1;
    } else if (arg.startsWith("--target=")) {
      target = arg.slice("--target=".length);
    } else if (arg.startsWith("-t=")) {
      target = arg.slice("-t=".length);
    } else if (arg === "--debug" || arg === "-d") {
      debug = true;
    } else if ((arg === "--bundles" || arg === "-b") && args[i + 1]) {
      bundles = args[i + 1];
      i += 1;
    } else if (arg.startsWith("--bundles=")) {
      bundles = arg.slice("--bundles=".length);
    } else if (arg.startsWith("-b=")) {
      bundles = arg.slice("-b=".length);
    }
  }

  return { target, debug, bundles };
}

/** Parse CLI arguments for direct invocation mode. */
function parseDirectArgs(args) {
  const opts = {
    target: null,
    debug: false,
    dmgPath: null,
    installFile: DEFAULT_INSTALL_TXT,
  };

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === "--target" && args[i + 1]) {
      opts.target = args[i + 1];
      i += 1;
    } else if (arg.startsWith("--target=")) {
      opts.target = arg.slice("--target=".length);
    } else if (arg === "--debug") {
      opts.debug = true;
    } else if (arg === "--dmg" && args[i + 1]) {
      opts.dmgPath = args[i + 1];
      i += 1;
    } else if (arg.startsWith("--dmg=")) {
      opts.dmgPath = arg.slice("--dmg=".length);
    } else if (arg === "--install-file" && args[i + 1]) {
      opts.installFile = args[i + 1];
      i += 1;
    } else if (arg.startsWith("--install-file=")) {
      opts.installFile = arg.slice("--install-file=".length);
    }
  }

  return opts;
}

/** Execute wrapped Tauri CLI command and post-process `.dmg` bundles on macOS. */
function runWrappedTauri(tauriArgs) {
  if (!fs.existsSync(TAURI_CLI_JS)) {
    throw new Error(`Tauri CLI entry not found: ${TAURI_CLI_JS}`);
  }

  const res = spawnSync(process.execPath, [TAURI_CLI_JS, ...tauriArgs], {
    cwd: process.cwd(),
    stdio: "inherit",
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }

  if (tauriArgs[0] !== "build" || process.platform !== "darwin") {
    return;
  }

  const { target, debug, bundles } = parseTauriBuildFlags(tauriArgs.slice(1));
  if (bundles) {
    const list = bundles
      .split(",")
      .map((item) => item.trim().toLowerCase())
      .filter(Boolean);
    if (!list.includes("dmg") && !list.includes("all")) {
      console.log(`[inject-macos-dmg] Skipping DMG injection (--bundles=${bundles})`);
      return;
    }
  }

  injectAllDmgs({ target, debug, installFile: DEFAULT_INSTALL_TXT });
}

function main() {
  const argv = process.argv.slice(2);
  if (argv[0] === "--wrap-tauri") {
    runWrappedTauri(argv.slice(1));
    return;
  }
  injectAllDmgs(parseDirectArgs(argv));
}

main();
