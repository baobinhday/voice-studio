//! Host hardware detection and live memory/CPU telemetry matching Python `app/core/hardware.py`.

use std::collections::{HashMap, HashSet};
use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::{MemoryRefreshKind, Pid, ProcessRefreshKind, RefreshKind, System};

const SIXTEEN_GIB: u64 = 16 * 1024 * 1024 * 1024;

/// Detected hardware capabilities and recommended slot routing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub accelerators: Vec<String>,
    pub preferred_device: String,
    pub preferred_drivers: Vec<String>,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub vram_bytes: Option<u64>,
    pub recommended_slot_mode: String,
}

/// Live system memory snapshot.
#[derive(Debug, Clone, Copy)]
pub struct MemorySnapshot {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub percent: f64,
}

fn detect_nvidia_vram_bytes() -> Option<u64> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let max_mib = text
        .lines()
        .filter_map(|line| line.split_whitespace().next()?.parse::<u64>().ok())
        .max()?;
    Some(max_mib * 1024 * 1024)
}

fn has_rocm() -> bool {
    Command::new("rocminfo")
        .output()
        .is_ok_and(|out| out.status.success())
}

/// Read current host memory snapshot using `sysinfo`.
#[must_use]
pub fn memory_snapshot() -> MemorySnapshot {
    let mut sys = System::new();
    sys.refresh_memory_specifics(MemoryRefreshKind::everything());
    let total = sys.total_memory();
    let available = sys.available_memory();
    let used = total.saturating_sub(available);
    let percent = if total > 0 {
        ((used as f64 / total as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    MemorySnapshot {
        total_bytes: total,
        available_bytes: available,
        used_bytes: used,
        percent,
    }
}

/// Detect OS, architecture, accelerators, memory, and recommended Dual/Single slot mode.
#[must_use]
pub fn detect_hardware() -> HardwareProfile {
    let os_name = match std::env::consts::OS {
        "macos" => "darwin",
        other => other,
    }
    .to_string();
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    }
    .to_string();
    let mem = memory_snapshot();

    let mut accelerators = vec!["cpu".to_string()];
    let mut preferred_device = "cpu".to_string();
    let mut preferred_drivers = vec!["onnx-gguf".to_string(), "transformers".to_string()];
    let mut vram_bytes: Option<u64> = None;

    let effective_memory = if os_name == "darwin" && arch == "arm64" {
        accelerators = vec!["mlx".into(), "mps".into(), "cpu".into()];
        preferred_device = "mps".into();
        preferred_drivers = vec!["mlx-audio".into(), "transformers".into(), "onnx-gguf".into()];
        mem.total_bytes
    } else if os_name == "darwin" && (arch == "x86_64" || arch == "amd64") {
        preferred_drivers = vec![
            "onnx-gguf".into(),
            "faster-whisper".into(),
            "vieneu-tts".into(),
            "zerotts".into(),
            "transformers".into(),
        ];
        mem.total_bytes
    } else {
        vram_bytes = detect_nvidia_vram_bytes();
        if let Some(vram) = vram_bytes {
            accelerators = vec!["cuda".into(), "cpu".into()];
            preferred_device = "cuda".into();
            preferred_drivers = vec!["transformers".into(), "onnx-gguf".into()];
            vram
        } else if os_name == "linux" && has_rocm() {
            accelerators = vec!["rocm".into(), "cpu".into()];
            preferred_device = "cuda".into();
            preferred_drivers = vec!["transformers".into(), "onnx-gguf".into()];
            mem.total_bytes
        } else {
            mem.total_bytes
        }
    };

    let recommended_slot_mode = if effective_memory >= SIXTEEN_GIB {
        "dual"
    } else {
        "single"
    }
    .to_string();

    HardwareProfile {
        os: os_name,
        arch,
        accelerators,
        preferred_device,
        preferred_drivers,
        total_ram_bytes: mem.total_bytes,
        available_ram_bytes: mem.available_bytes,
        vram_bytes,
        recommended_slot_mode,
    }
}

/// Return current resident set size (bytes) of a single process ID, or 0 if unavailable.
#[must_use]
pub fn process_rss_bytes(pid: u32) -> u64 {
    let target = Pid::from_u32(pid);
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[target]),
        true,
        ProcessRefreshKind::nothing().with_memory(),
    );
    sys.process(target).map_or(0, |p| p.memory())
}

/// Return total resident memory (bytes) of the engine process plus all descendant child processes.
#[must_use]
pub fn app_rss_bytes() -> u64 {
    let self_pid = Pid::from_u32(std::process::id());
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing().with_memory()),
    );
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::nothing().with_memory(),
    );

    let mut children_map: HashMap<Pid, Vec<Pid>> = HashMap::new();
    for (&pid, proc_info) in sys.processes() {
        if let Some(parent) = proc_info.parent() {
            children_map.entry(parent).or_default().push(pid);
        }
    }

    let mut visited = HashSet::new();
    let mut stack = vec![self_pid];
    let mut total = 0_u64;
    while let Some(pid) = stack.pop() {
        if !visited.insert(pid) {
            continue;
        }
        if let Some(proc_info) = sys.process(pid) {
            total = total.saturating_add(proc_info.memory());
        }
        if let Some(kids) = children_map.get(&pid) {
            stack.extend(kids.iter().copied());
        }
    }
    total
}

/// Check whether a host OS PID currently exists.
#[must_use]
pub fn pid_exists(pid: u32) -> bool {
    let target = Pid::from_u32(pid);
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[target]),
        true,
        ProcessRefreshKind::nothing(),
    );
    sys.process(target).is_some()
}
