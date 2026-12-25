//! Host hardware detection and live memory/CPU telemetry matching Python `app/core/hardware.py`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, Pid, ProcessRefreshKind, RefreshKind, System};

const SIXTEEN_GIB: u64 = 16 * 1024 * 1024 * 1024;
/// Minimum OS disk headroom reserved after a model download/update completes (2 GiB).
pub const DISK_SAFETY_BUFFER_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Remaining free disk threshold below which a non-blocking warning is surfaced (5 GiB).
pub const DISK_LOW_REMAINING_WARN_BYTES: u64 = 5 * 1024 * 1024 * 1024;
/// Estimated disk footprint for provisioning a fresh non-native Python driver venv (2 GiB).
pub const ESTIMATED_PYTHON_VENV_BYTES: u64 = 2 * 1024 * 1024 * 1024;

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
    #[serde(default)]
    pub cuda_compute_cap: Option<(u32, u32)>,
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

/// Free/total disk capacity snapshot for the filesystem backing a target path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskSpaceSnapshot {
    pub mount_point: String,
    pub available_bytes: u64,
    pub total_bytes: u64,
}

/// Pre-download disk headroom assessment returned by inspect endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskSpaceAssessment {
    pub level: String,
    pub mount_point: String,
    pub available_bytes: u64,
    pub total_bytes: u64,
    pub download_bytes: u64,
    pub estimated_venv_bytes: u64,
    pub required_bytes: u64,
    pub safety_buffer_bytes: u64,
    pub low_warn_bytes: u64,
    pub remaining_after_bytes: i64,
}

/// Return disk free/total space for the volume backing `target` (or its nearest existing ancestor).
#[must_use]
pub fn disk_space_for_path(target: &Path) -> Option<DiskSpaceSnapshot> {
    let mut probe = target;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let resolved = crate::config::strip_windows_verbatim_prefix(
        std::fs::canonicalize(probe).unwrap_or_else(|_| probe.to_path_buf()),
    );
    let disks = Disks::new_with_refreshed_list();

    let mut best: Option<(usize, &sysinfo::Disk)> = None;
    for disk in &disks {
        let mount = disk.mount_point();
        let matched = if cfg!(windows) {
            let res_lc = resolved.to_string_lossy().to_ascii_lowercase();
            let mnt_lc = mount.to_string_lossy().to_ascii_lowercase();
            !mnt_lc.is_empty() && res_lc.starts_with(&mnt_lc)
        } else {
            resolved.starts_with(mount)
        };
        if !matched {
            continue;
        }
        let mount_len = mount.as_os_str().len();
        if best.is_none_or(|(best_len, _)| mount_len > best_len) {
            best = Some((mount_len, disk));
        }
    }

    let (_, disk) = best?;
    Some(DiskSpaceSnapshot {
        mount_point: disk.mount_point().to_string_lossy().into_owned(),
        available_bytes: disk.available_space(),
        total_bytes: disk.total_space(),
    })
}

/// Assess whether `snapshot` provides enough disk space for `download_bytes + estimated_venv_bytes`.
#[must_use]
pub fn assess_disk_space(
    snapshot: &DiskSpaceSnapshot,
    download_bytes: u64,
    estimated_venv_bytes: u64,
) -> DiskSpaceAssessment {
    let required_bytes = download_bytes.saturating_add(estimated_venv_bytes);
    let remaining_after_bytes = (snapshot.available_bytes as i128 - required_bytes as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let level = if snapshot.available_bytes < required_bytes.saturating_add(DISK_SAFETY_BUFFER_BYTES) {
        "danger"
    } else if snapshot.available_bytes.saturating_sub(required_bytes) < DISK_LOW_REMAINING_WARN_BYTES {
        "warning"
    } else {
        "ok"
    };
    DiskSpaceAssessment {
        level: level.to_string(),
        mount_point: snapshot.mount_point.clone(),
        available_bytes: snapshot.available_bytes,
        total_bytes: snapshot.total_bytes,
        download_bytes,
        estimated_venv_bytes,
        required_bytes,
        safety_buffer_bytes: DISK_SAFETY_BUFFER_BYTES,
        low_warn_bytes: DISK_LOW_REMAINING_WARN_BYTES,
        remaining_after_bytes,
    }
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

fn parse_compute_cap_output(output: &str) -> Option<(u32, u32)> {
    output.lines().filter_map(|line| {
        let trimmed = line.trim();
        let (maj, min) = trimmed.split_once('.')?;
        Some((maj.trim().parse::<u32>().ok()?, min.trim().parse::<u32>().ok()?))
    }).min()
}

fn detect_nvidia_compute_cap() -> Option<(u32, u32)> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_compute_cap_output(&String::from_utf8_lossy(&output.stdout))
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
    let mut cuda_compute_cap: Option<(u32, u32)> = None;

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
            cuda_compute_cap = detect_nvidia_compute_cap();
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
        cuda_compute_cap,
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
    use super::{
        DISK_LOW_REMAINING_WARN_BYTES, DISK_SAFETY_BUFFER_BYTES, DiskSpaceSnapshot,
        assess_disk_space, cpu_usage_percent, disk_space_for_path, memory_snapshot,
    };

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

    #[test]
    fn disk_space_for_temp_dir_reports_total_space() {
        let snap = disk_space_for_path(&std::env::temp_dir())
            .expect("temp dir should resolve to a mounted disk");
        assert!(snap.total_bytes > 0);
        assert!(snap.available_bytes <= snap.total_bytes);
        assert!(!snap.mount_point.is_empty());
    }

    #[test]
    fn assess_disk_space_classifies_ok_warning_and_danger() {
        let gib = 1024 * 1024 * 1024;
        let base = DiskSpaceSnapshot {
            mount_point: "/".to_string(),
            available_bytes: 10 * gib,
            total_bytes: 100 * gib,
        };

        let ok = assess_disk_space(&base, 3 * gib, 0);
        assert_eq!(ok.level, "ok");
        assert_eq!(ok.remaining_after_bytes, (7 * gib) as i64);

        let warn = assess_disk_space(&base, 4 * gib, 2 * gib);
        assert_eq!(warn.level, "warning");
        assert_eq!(warn.required_bytes, 6 * gib);
        assert_eq!(warn.remaining_after_bytes, (4 * gib) as i64);
        assert_eq!(warn.low_warn_bytes, DISK_LOW_REMAINING_WARN_BYTES);

        let danger = assess_disk_space(&base, 7 * gib, 2 * gib);
        assert_eq!(danger.level, "danger");
        assert_eq!(danger.safety_buffer_bytes, DISK_SAFETY_BUFFER_BYTES);

        let overflow = assess_disk_space(&base, 11 * gib, 0);
        assert_eq!(overflow.level, "danger");
        assert_eq!(overflow.remaining_after_bytes, -(gib as i64));
    }

    #[test]
    fn parse_compute_cap_output_parses_single_and_multi_gpu() {
        assert_eq!(super::parse_compute_cap_output("6.1\n"), Some((6, 1)));
        assert_eq!(super::parse_compute_cap_output("8.9\n6.1\n"), Some((6, 1)));
        assert_eq!(super::parse_compute_cap_output("N/A\n"), None);
        assert_eq!(super::parse_compute_cap_output(""), None);
    }
}
