//! Host hardware detection and live memory/CPU telemetry matching Python `app/core/hardware.py`.

use std::collections::{HashMap, HashSet};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, Pid, ProcessRefreshKind, RefreshKind, System};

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

#[cfg(target_os = "macos")]
fn macos_memory_snapshot() -> Option<MemorySnapshot> {
    static MACH_HOST_PORT: OnceLock<libc::mach_port_t> = OnceLock::new();
    // SAFETY: `mach_host_self()` has no preconditions and returns a valid host send right;
    // caching it in a `OnceLock` prevents leaking send rights across repeated polls.
    #[allow(deprecated)]
    let host = *MACH_HOST_PORT.get_or_init(|| unsafe { libc::mach_host_self() });

    let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
    let mut total_bytes = 0_u64;
    let mut total_len = std::mem::size_of::<u64>();
    // SAFETY: `mib` points to a valid 2-element sysctl selector, and `total_bytes`/`total_len`
    // describe a valid writable `u64` output buffer.
    let sysctl_rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            2,
            (&raw mut total_bytes).cast(),
            &raw mut total_len,
            std::ptr::null_mut(),
            0,
        )
    };
    if sysctl_rc != 0 || total_bytes == 0 {
        return None;
    }

    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the system page size or -1.
    let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size_raw <= 0 {
        return None;
    }
    let page_size = page_size_raw as u64;

    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `vm_statistics64` is a plain-old-data C struct; zero-initialization is valid.
    let mut stat: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    // SAFETY: `host` is a valid Mach host port, `stat` is a properly sized writable buffer,
    // and `count` matches `HOST_VM_INFO64_COUNT` as required by `<mach/mach_host.h>`.
    let mach_rc = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut stat).cast(),
            &raw mut count,
        )
    };
    if mach_rc != libc::KERN_SUCCESS {
        return None;
    }

    // Match macOS Activity Monitor: Memory Used = App (internal - purgeable) + Wired + Compressed.
    let app_pages = u64::from(stat.internal_page_count).saturating_sub(u64::from(stat.purgeable_count));
    let wired_pages = u64::from(stat.wire_count);
    let compressed_pages = u64::from(stat.compressor_page_count);
    let used_bytes = app_pages
        .saturating_add(wired_pages)
        .saturating_add(compressed_pages)
        .saturating_mul(page_size)
        .min(total_bytes);
    let available_bytes = total_bytes.saturating_sub(used_bytes);
    let percent = ((used_bytes as f64 / total_bytes as f64) * 1000.0).round() / 10.0;

    Some(MemorySnapshot {
        total_bytes,
        available_bytes,
        used_bytes,
        percent,
    })
}

/// Read current host memory snapshot (Activity Monitor formula on macOS, `sysinfo` elsewhere).
#[must_use]
pub fn memory_snapshot() -> MemorySnapshot {
    #[cfg(target_os = "macos")]
    if let Some(snap) = macos_memory_snapshot() {
        return snap;
    }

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

/// Sample host global CPU usage percentage using a persistent `sysinfo::System` delta tracker.
#[must_use]
pub fn cpu_usage_percent() -> f64 {
    static CPU_SAMPLER: OnceLock<Mutex<System>> = OnceLock::new();
    let mutex = CPU_SAMPLER.get_or_init(|| {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing().with_cpu(CpuRefreshKind::nothing().with_cpu_usage()),
        );
        sys.refresh_cpu_usage();
        Mutex::new(sys)
    });
    let Ok(mut sys) = mutex.lock() else {
        return 0.0;
    };
    sys.refresh_cpu_usage();
    (f64::from(sys.global_cpu_usage()) * 10.0).round() / 10.0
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
            "supertonic".into(),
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

/// Operating system version metadata for diagnostics and bug reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsVersionInfo {
    pub name: String,
    pub os_version: String,
    pub long_os_version: String,
    pub kernel_version: String,
    pub cpu_arch: String,
}

/// Detect and cache host OS name, version, kernel version, and CPU architecture.
#[must_use]
pub fn detect_os_version_info() -> OsVersionInfo {
    static CACHE: OnceLock<OsVersionInfo> = OnceLock::new();
    CACHE
        .get_or_init(|| OsVersionInfo {
            name: System::name().unwrap_or_else(|| std::env::consts::OS.to_string()),
            os_version: System::os_version().unwrap_or_default(),
            long_os_version: System::long_os_version().unwrap_or_default(),
            kernel_version: System::kernel_version().unwrap_or_default(),
            cpu_arch: System::cpu_arch(),
        })
        .clone()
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

#[cfg(test)]
mod tests {
    use super::{cpu_usage_percent, memory_snapshot};

    #[test]
    fn memory_snapshot_reports_sane_host_ram() {
        let snap = memory_snapshot();
        assert!(snap.total_bytes > 0);
        assert!(snap.used_bytes <= snap.total_bytes);
        assert_eq!(snap.available_bytes, snap.total_bytes - snap.used_bytes);
        #[cfg(target_os = "macos")]
        if snap.total_bytes > 1024 * 1024 * 1024 {
            assert!(snap.available_bytes > 0, "macOS available_bytes clamped to 0: {snap:?}");
            assert!(snap.percent < 100.0, "macOS RAM percent reported 100%: {snap:?}");
        }
    }

    #[test]
    fn cpu_usage_percent_returns_bounded_value() {
        let _ = cpu_usage_percent();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let pct = cpu_usage_percent();
        assert!((0.0..=100.0).contains(&pct), "unexpected CPU percent: {pct}");
    }
}
