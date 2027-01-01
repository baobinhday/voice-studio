#!/usr/bin/env node
// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
/**
 * Cross-platform Tauri bundle staging script.
 * Stages:
 *   - apps/desktop/src-tauri/resources/engine (+ requirements-engine.txt)
 *   - apps/desktop/src-tauri/resources/adapter-sdk
 *   - apps/desktop/src-tauri/binaries/voice-studio-mcp-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/voice-studio-engine-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/voice-studio-uv-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/voice-studio-ffmpeg-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/voice-studio-ffprobe-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/vs-worker-onnx-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/vs-worker-whisper-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/vs-worker-gguf-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/vs-worker-tinyasr-<triple>[.exe]
 *   - apps/desktop/src-tauri/binaries/vs-worker-vieneu-<triple>[.exe]
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(__filename), "..");
const TAURI_DIR = path.join(REPO_ROOT, "apps/desktop/src-tauri");
const BINARIES_DIR = path.join(TAURI_DIR, "binaries");
const RESOURCES_DIR = path.join(TAURI_DIR, "resources");
const CACHE_ROOT = path.join(REPO_ROOT, ".cache/bundle-bins");
const NATIVE_WORKERS = {
  "native-worker": [
    "vs-worker-onnx",
    "vs-worker-whisper",
    "vs-worker-gguf",
    "vs-worker-tinyasr",
  ],
  "vieneu-worker": ["vs-worker-vieneu"],
};
const NATIVE_WORKER_BINS = Object.values(NATIVE_WORKERS).flat();

const SUPPORTED_TARGETS = new Set([
  "aarch64-apple-darwin",
  "x86_64-apple-darwin",
  "x86_64-pc-windows-msvc",
  "x86_64-unknown-linux-gnu",
]);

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

function parseArgs(argv) {
  const opts = {
    target: detectHostTriple(),
    skipMcpBuild: false,
    skipStudioEngine: false,
    skipNativeWorkers: false,
    skipOptimize: false,
    uvBin: null,
    ffmpegBin: null,
    ffprobeBin: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--target" && argv[i + 1]) {
      opts.target = argv[i + 1];
      i += 1;
    } else if (arg.startsWith("--target=")) {
      opts.target = arg.slice("--target=".length);
    } else if (arg === "--skip-mcp-build") {
      opts.skipMcpBuild = true;
    } else if (arg === "--skip-studio-engine") {
      opts.skipStudioEngine = true;
    } else if (arg === "--skip-native-workers") {
      opts.skipNativeWorkers = true;
    } else if (arg === "--skip-optimize") {
      opts.skipOptimize = true;
    } else if (arg === "--uv-bin" && argv[i + 1]) {
      opts.uvBin = argv[i + 1];
      i += 1;
    } else if (arg === "--ffmpeg-bin" && argv[i + 1]) {
      opts.ffmpegBin = argv[i + 1];
      i += 1;
    } else if (arg === "--ffprobe-bin" && argv[i + 1]) {
      opts.ffprobeBin = argv[i + 1];
      i += 1;
    }
  }
  if (!SUPPORTED_TARGETS.has(opts.target)) {
    throw new Error(
      `Unsupported target '${opts.target}'. Expected one of: ${[...SUPPORTED_TARGETS].join(", ")}`,
    );
  }
  return opts;
}

function runOrThrow(cmd, args, cwd = REPO_ROOT, extraEnv = null) {
  const res = spawnSync(cmd, args, {
    cwd,
    stdio: "inherit",
    ...(extraEnv ? { env: { ...process.env, ...extraEnv } } : {}),
  });
  if (res.error) {
    throw res.error;
  }
  if (res.status !== 0) {
    throw new Error(`Command failed (${res.status}): ${cmd} ${args.join(" ")}`);
  }
}

function copyFilteredDir(srcDir, dstDir, excludedNames) {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (excludedNames.has(entry.name)) continue;
    if (entry.name.endsWith(".pyc") || entry.name.endsWith(".pyo")) continue;
    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);
    if (entry.isSymbolicLink()) continue;
    if (entry.isDirectory()) {
      copyFilteredDir(srcPath, dstPath, excludedNames);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

/** Extract the `[project].dependencies` TOML array slice using quote/comment-aware bracket depth. */
function sliceDependenciesArray(text, pyprojectPath) {
  const startMatch = text.match(/^dependencies\s*=\s*\[/m);
  if (!startMatch || startMatch.index === undefined) {
    throw new Error(`Failed to locate [project].dependencies array in ${pyprojectPath}`);
  }
  const arrayStart = startMatch.index + startMatch[0].length;
  let quote = null;
  let escaped = false;

  for (let i = arrayStart; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === "#") {
      const nl = text.indexOf("\n", i);
      if (nl === -1) break;
      i = nl;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "]") {
      return text.slice(arrayStart, i);
    }
  }
  throw new Error(`Unterminated [project].dependencies array in ${pyprojectPath}`);
}

/** Extract runtime pip requirements from `services/engine/pyproject.toml`, excluding local SDK. */
export function extractEngineDependencies(pyprojectPath) {
  const text = fs.readFileSync(pyprojectPath, "utf-8");
  const rawSlice = sliceDependenciesArray(text, pyprojectPath);
  const deps = [];
  for (const itemMatch of rawSlice.matchAll(/"([^"]+)"|'([^']+)'/g)) {
    const dep = (itemMatch[1] ?? itemMatch[2] ?? "").trim();
    if (!dep || dep.toLowerCase().startsWith("voice-studio-sdk")) continue;
    deps.push(dep);
  }
  if (deps.length === 0) {
    throw new Error("No engine dependencies extracted from pyproject.toml");
  }

  const pkgNames = new Set(
    deps.map((dep) => dep.split(/[[\]<>=~!;\s]/, 1)[0].toLowerCase()),
  );
  for (const required of ["fastapi", "uvicorn", "sqlalchemy"]) {
    if (!pkgNames.has(required)) {
      throw new Error(
        `Missing critical engine dependency '${required}' in extracted requirements from ${pyprojectPath}`,
      );
    }
  }
  return `${deps.join("\n")}\n`;
}

function stagePythonSources() {
  const engineSrc = path.join(REPO_ROOT, "services/engine");
  const engineDst = path.join(RESOURCES_DIR, "engine");
  const sdkSrc = path.join(REPO_ROOT, "packages/adapter-sdk");
  const sdkDst = path.join(RESOURCES_DIR, "adapter-sdk");

  fs.rmSync(engineDst, { recursive: true, force: true });
  fs.rmSync(sdkDst, { recursive: true, force: true });

  copyFilteredDir(
    engineSrc,
    engineDst,
    new Set([".venv", "__pycache__", "tests", ".pytest_cache", ".ruff_cache", ".DS_Store"]),
  );
  copyFilteredDir(
    sdkSrc,
    sdkDst,
    new Set(["__pycache__", "examples", ".pytest_cache", ".ruff_cache", ".DS_Store"]),
  );

  const reqs = extractEngineDependencies(path.join(engineSrc, "pyproject.toml"));
  fs.writeFileSync(path.join(engineDst, "requirements-engine.txt"), reqs, "utf-8");
  console.log(`[prepare-bundle] Staged engine & adapter-sdk into ${RESOURCES_DIR}`);
}

async function downloadFile(url, dstPath) {
  fs.mkdirSync(path.dirname(dstPath), { recursive: true });
  const tmpPath = `${dstPath}.part`;
  console.log(`[prepare-bundle] Downloading ${url}`);
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok || !res.body) {
    throw new Error(`Download failed (${res.status}) for ${url}`);
  }
  await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmpPath));
  fs.renameSync(tmpPath, dstPath);
}

/** Extract a `.zip`, `.tar.gz`, or `.tar.xz` archive into a clean directory. */
export function extractArchive(archivePath, extractDir) {
  fs.rmSync(extractDir, { recursive: true, force: true });
  fs.mkdirSync(extractDir, { recursive: true });

  if (archivePath.endsWith(".zip")) {
    if (process.platform === "win32") {
      // Prefer Windows' built-in BSD tar.exe; fallback to .NET's 2-arg ZipFile to avoid PowerShell 5.1/7 Expand-Archive overload clashes.
      const tarRes = spawnSync("tar", ["-xf", archivePath, "-C", extractDir], {
        stdio: "inherit",
      });
      if (!tarRes.error && tarRes.status === 0) {
        return;
      }
      fs.rmSync(extractDir, { recursive: true, force: true });
      fs.mkdirSync(extractDir, { recursive: true });
      const escapedArchive = archivePath.replace(/'/g, "''");
      const escapedDest = extractDir.replace(/'/g, "''");
      runOrThrow("powershell", [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory('${escapedArchive}', '${escapedDest}')`,
      ]);
      return;
    }

    const unzipCheck = spawnSync("unzip", ["-v"], { stdio: "ignore" });
    if (unzipCheck.status === 0) {
      runOrThrow("unzip", ["-q", "-o", archivePath, "-d", extractDir]);
    } else {
      runOrThrow("tar", ["-xf", archivePath, "-C", extractDir]);
    }
    return;
  }

  runOrThrow("tar", ["-xf", archivePath, "-C", extractDir]);
}

function findFileRecursive(rootDir, filename) {
  const stack = [rootDir];
  while (stack.length > 0) {
    const cur = stack.pop();
    for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
      const full = path.join(cur, entry.name);
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.isFile() && entry.name.toLowerCase() === filename.toLowerCase()) {
        return full;
      }
    }
  }
  return null;
}

function installBinary(srcPath, baseName, target) {
  const isWin = target.includes("windows");
  const ext = isWin ? ".exe" : "";
  const dstPath = path.join(BINARIES_DIR, `${baseName}-${target}${ext}`);
  fs.mkdirSync(BINARIES_DIR, { recursive: true });
  fs.copyFileSync(srcPath, dstPath);
  if (!isWin) {
    fs.chmodSync(dstPath, 0o755);
  }
  return dstPath;
}

async function ensureCachedExtract(cacheDir, url, archiveName) {
  const archivePath = path.join(cacheDir, archiveName);
  const extractDir = path.join(cacheDir, `${archiveName}.extracted`);
  if (!fs.existsSync(archivePath)) {
    await downloadFile(url, archivePath);
  }
  if (!fs.existsSync(extractDir)) {
    const tmpDir = `${extractDir}.tmp`;
    try {
      extractArchive(archivePath, tmpDir);
      fs.rmSync(extractDir, { recursive: true, force: true });
      fs.renameSync(tmpDir, extractDir);
    } catch (err) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
      throw err;
    }
  }
  return extractDir;
}

async function stageUv(opts) {
  const isWin = opts.target.includes("windows");
  const binName = isWin ? "uv.exe" : "uv";
  if (opts.uvBin) {
    installBinary(opts.uvBin, "voice-studio-uv", opts.target);
    return;
  }

  const ext = isWin ? "zip" : "tar.gz";
  const defaultUrl = `https://github.com/astral-sh/uv/releases/latest/download/uv-${opts.target}.${ext}`;
  const url = process.env.VOICE_STUDIO_UV_URL || defaultUrl;
  const cacheDir = path.join(CACHE_ROOT, opts.target, "uv");
  const extractDir = await ensureCachedExtract(cacheDir, url, `uv-${opts.target}.${ext}`);
  const found = findFileRecursive(extractDir, binName);
  if (!found) {
    throw new Error(`Could not locate ${binName} inside ${extractDir}`);
  }
  installBinary(found, "voice-studio-uv", opts.target);
}

async function stageFfmpegAndFfprobe(opts) {
  const isWin = opts.target.includes("windows");
  const ffmpegName = isWin ? "ffmpeg.exe" : "ffmpeg";
  const ffprobeName = isWin ? "ffprobe.exe" : "ffprobe";

  if (opts.ffmpegBin && opts.ffprobeBin) {
    installBinary(opts.ffmpegBin, "voice-studio-ffmpeg", opts.target);
    installBinary(opts.ffprobeBin, "voice-studio-ffprobe", opts.target);
    return;
  }

  const cacheDir = path.join(CACHE_ROOT, opts.target, "ffmpeg");
  if (opts.target === "x86_64-pc-windows-msvc") {
    const url =
      process.env.VOICE_STUDIO_FFMPEG_URL ||
      "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip";
    const extractDir = await ensureCachedExtract(cacheDir, url, "ffmpeg-win64.zip");
    const ff = findFileRecursive(extractDir, ffmpegName);
    const fp = findFileRecursive(extractDir, ffprobeName);
    if (!ff || !fp) throw new Error("Missing ffmpeg.exe or ffprobe.exe in Windows archive");
    installBinary(ff, "voice-studio-ffmpeg", opts.target);
    installBinary(fp, "voice-studio-ffprobe", opts.target);
    return;
  }

  if (opts.target === "x86_64-unknown-linux-gnu") {
    const url =
      process.env.VOICE_STUDIO_FFMPEG_URL ||
      "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-lgpl.tar.xz";
    const extractDir = await ensureCachedExtract(cacheDir, url, "ffmpeg-linux64.tar.xz");
    const ff = findFileRecursive(extractDir, ffmpegName);
    const fp = findFileRecursive(extractDir, ffprobeName);
    if (!ff || !fp) throw new Error("Missing ffmpeg or ffprobe in Linux archive");
    installBinary(ff, "voice-studio-ffmpeg", opts.target);
    installBinary(fp, "voice-studio-ffprobe", opts.target);
    return;
  }

  const macArch = opts.target === "aarch64-apple-darwin" ? "arm64" : "amd64";
  const ffmpegUrl =
    process.env.VOICE_STUDIO_FFMPEG_URL ||
    `https://ffmpeg.martin-riedl.de/redirect/latest/macos/${macArch}/release/ffmpeg.zip`;
  const ffprobeUrl =
    process.env.VOICE_STUDIO_FFPROBE_URL ||
    `https://ffmpeg.martin-riedl.de/redirect/latest/macos/${macArch}/release/ffprobe.zip`;

  const ffDir = await ensureCachedExtract(cacheDir, ffmpegUrl, `ffmpeg-${macArch}.zip`);
  const fpDir = await ensureCachedExtract(cacheDir, ffprobeUrl, `ffprobe-${macArch}.zip`);
  const ff = findFileRecursive(ffDir, "ffmpeg");
  const fp = findFileRecursive(fpDir, "ffprobe");
  if (!ff || !fp) throw new Error(`Missing macOS ${macArch} ffmpeg or ffprobe binary`);
  installBinary(ff, "voice-studio-ffmpeg", opts.target);
  installBinary(fp, "voice-studio-ffprobe", opts.target);
}

function stageMcpBridge(opts) {
  const isWin = opts.target.includes("windows");
  const ext = isWin ? ".exe" : "";
  if (!opts.skipMcpBuild) {
    console.log(`[prepare-bundle] Building voice-studio-mcp for ${opts.target}`);
    runOrThrow("cargo", [
      "build",
      "--release",
      "--target",
      opts.target,
      "--manifest-path",
      "packages/mcp-bridge/Cargo.toml",
    ]);
  }
  const builtPath = path.join(
    REPO_ROOT,
    "target",
    opts.target,
    "release",
    `voice-studio-mcp${ext}`,
  );
  if (!fs.existsSync(builtPath)) {
    throw new Error(`Missing built MCP bridge binary at ${builtPath}`);
  }
  installBinary(builtPath, "voice-studio-mcp", opts.target);
}

function stageStudioEngine(opts) {
  if (opts.skipStudioEngine) {
    console.log("[prepare-bundle] Skipping studio-engine build (--skip-studio-engine)");
    return;
  }
  const isWin = opts.target.includes("windows");
  const ext = isWin ? ".exe" : "";
  console.log(`[prepare-bundle] Building voice-studio-engine for ${opts.target}`);
  runOrThrow("cargo", [
    "build",
    "--release",
    "--target",
    opts.target,
    "--manifest-path",
    "packages/studio-engine/Cargo.toml",
  ]);
  const builtPath = path.join(
    REPO_ROOT,
    "packages/studio-engine/target",
    opts.target,
    "release",
    `voice-studio-engine${ext}`,
  );
  if (!fs.existsSync(builtPath)) {
    throw new Error(`Missing built studio-engine binary at ${builtPath}`);
  }
  installBinary(builtPath, "voice-studio-engine", opts.target);
}

function stageNativeWorkers(opts) {
  if (opts.skipNativeWorkers) {
    console.log("[prepare-bundle] Skipping native worker build (--skip-native-workers)");
    return;
  }
  const isWin = opts.target.includes("windows");
  const ext = isWin ? ".exe" : "";
  console.log(`[prepare-bundle] Building native workers for ${opts.target}`);
  const nativeEnv = opts.target.startsWith("x86_64-")
    ? {
        GGML_NATIVE: "OFF",
        GGML_SSE42: "ON",
        GGML_AVX: "ON",
        GGML_AVX2: "ON",
        GGML_FMA: "ON",
        GGML_F16C: "ON",
        GGML_BMI2: "ON",
        GGML_AVX_VNNI: "OFF",
        GGML_AVX512: "OFF",
        GGML_AVX512_VBMI: "OFF",
        GGML_AVX512_VNNI: "OFF",
        GGML_AVX512_BF16: "OFF",
      }
    : null;
  for (const [pkg, binNames] of Object.entries(NATIVE_WORKERS)) {
    runOrThrow(
      "cargo",
      [
        "build",
        "--release",
        "--target",
        opts.target,
        "--manifest-path",
        `packages/${pkg}/Cargo.toml`,
      ],
      REPO_ROOT,
      nativeEnv,
    );
    for (const binName of binNames) {
      const builtPath = path.join(
        REPO_ROOT,
        "packages",
        pkg,
        "target",
        opts.target,
        "release",
        `${binName}${ext}`,
      );
      if (!fs.existsSync(builtPath)) {
        throw new Error(`Missing built native worker binary at ${builtPath}`);
      }
      installBinary(builtPath, binName, opts.target);
    }
  }
}

function verifyStagedOutputs(target, opts) {
  const isWin = target.includes("windows");
  const ext = isWin ? ".exe" : "";
  const requiredFiles = [
    path.join(RESOURCES_DIR, "engine/app/main.py"),
    path.join(RESOURCES_DIR, "engine/requirements-engine.txt"),
    path.join(RESOURCES_DIR, "adapter-sdk/pyproject.toml"),
    path.join(BINARIES_DIR, `voice-studio-uv-${target}${ext}`),
    path.join(BINARIES_DIR, `voice-studio-ffmpeg-${target}${ext}`),
    path.join(BINARIES_DIR, `voice-studio-ffprobe-${target}${ext}`),
    path.join(BINARIES_DIR, `voice-studio-mcp-${target}${ext}`),
  ];
  if (!opts?.skipStudioEngine) {
    requiredFiles.push(path.join(BINARIES_DIR, `voice-studio-engine-${target}${ext}`));
  }
  if (!opts?.skipNativeWorkers) {
    for (const binName of NATIVE_WORKER_BINS) {
      requiredFiles.push(path.join(BINARIES_DIR, `${binName}-${target}${ext}`));
    }
  }
  for (const filePath of requiredFiles) {
    if (!fs.existsSync(filePath) || fs.statSync(filePath).size === 0) {
      throw new Error(`Staged bundle verification failed: missing or empty ${filePath}`);
    }
  }
  console.log(`[prepare-bundle] Verified all staged assets for ${target}`);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  console.log(`[prepare-bundle] Target: ${opts.target}`);
  stagePythonSources();
  stageMcpBridge(opts);
  stageStudioEngine(opts);
  stageNativeWorkers(opts);
  await stageUv(opts);
  await stageFfmpegAndFfprobe(opts);
  verifyStagedOutputs(opts.target, opts);
  if (!opts.skipOptimize) {
    runOrThrow(
      process.execPath,
      [
        path.join(REPO_ROOT, "scripts/optimize-target.mjs"),
        "--mode=release",
        "--only=studio-engine,native-worker,vieneu-worker",
      ],
      REPO_ROOT,
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main().catch((err) => {
    console.error(`[prepare-bundle] ERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}
