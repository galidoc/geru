//! # Live OS Kernel Process Telemetry Subsystem
//!
//! ## Theoretical Foundations & Virtual Memory Measurement
//! In modern virtual memory architectures (x86-64 / ARM64), measuring the physical DRAM consumption
//! of an out-of-core streaming runtime requires querying the operating system kernel directly.
//! 
//! Standard programming language runtimes (such as Rust's standard allocator or C `malloc`) only
//! report virtual memory heap commitments, completely obscuring physical memory dynamics:
//! - **Virtual Size (VIRT / PagefileUsage):** The total virtual address space reserved by the process.
//!   For memory-mapped files (`mmap`), VIRT immediately balloons to the full file size (e.g. 8.04 GB)
//!   even when zero physical DRAM bytes have been allocated.
//! - **Working Set (WS / Resident Set Size - RSS):** The exact subset of virtual memory pages currently
//!   resident in physical DRAM hardware frames, mapped into the CPU's MMU page tables.
//! 
//! ## External Process Telemetry via Windows NT PSAPI
//! Self-reporting telemetry introduces observer bias: when a process evaluates its own memory while
//! executing dense matrix multiplication, allocator locks and thread-local state pollute the sample.
//! 
//! To guarantee 100% untampered, peer-reviewable measurement:
//! 1. The **Supervisor Process** launches the compute engine as an isolated child worker (`--worker`).
//! 2. At every layer boundary and on a 50ms timer, the Supervisor invokes the Windows NT Kernel:
//!    ```text
//!    OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, child_pid)
//!        -> GetProcessMemoryInfo() -> PROCESS_MEMORY_COUNTERS
//!    ```
//! 3. The kernel returns exact physical WorkingSetSize bytes from outside the child's address space.

pub struct ProcessMemoryTracker;

/// Detailed snapshot of an operating system process's physical and virtual memory footprint.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct MemorySnapshot {
    /// Exact physical working set in bytes.
    pub working_set_bytes: u64,
    /// Physical RAM currently resident in hardware DRAM frames (Working Set / RSS).
    pub working_set_mb: f64,
    /// Peak physical RAM reached by the process during its lifetime.
    pub peak_working_set_mb: f64,
    /// Private committed memory backed by the OS paging file (excludes read-only file mappings).
    pub private_commit_mb: f64,
}

/// Returns a detailed memory snapshot for the current calling process.
pub fn get_self_memory_snapshot() -> MemorySnapshot {
    ProcessMemoryTracker::get_pid_memory_snapshot(std::process::id()).unwrap_or_default()
}

impl ProcessMemoryTracker {
    /// Formats a UNIX epoch timestamp in seconds as a UTC folder name (`run_YYYYMMDD_HHMMSS`).
    fn format_utc_run_timestamp(unix_secs: u64) -> String {
        let secs_of_day = unix_secs % 86_400;
        let hour = secs_of_day / 3600;
        let minute = (secs_of_day % 3600) / 60;
        let second = secs_of_day % 60;

        // Civil-from-days conversion (days since 1970-01-01 UTC).
        let z = (unix_secs / 86_400) as i64 + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = y + if m <= 2 { 1 } else { 0 };
        format!(
            "run_{:04}{:02}{:02}_{:02}{:02}{:02}",
            year, m, d, hour, minute, second
        )
    }

    /// Generates a UTC timestamp string for benchmark logging folders (e.g., `run_20261022_041530`).
    pub fn get_timestamp_string() -> String {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self::format_utc_run_timestamp(secs)
    }

    /// Returns the physical Working Set (Resident Set Size) of the current calling process in MB.
    pub fn get_working_set_mb() -> f64 {
        Self::get_pid_working_set_mb(std::process::id())
    }

    /// Queries the OS kernel for the exact physical Working Set (RSS) in MB of an external process by PID.
    pub fn get_pid_working_set_mb(pid: u32) -> f64 {
        Self::get_pid_memory_snapshot(pid)
            .map(|s| s.working_set_mb)
            .unwrap_or(0.0)
    }

    /// Queries the OS kernel for a detailed memory snapshot (Working Set, Peak, Private Commit)
    /// of an external process using low-level kernel APIs.
    ///
    /// # Platform Mechanics:
    /// - **Windows:** Uses PSAPI `GetProcessMemoryInfo` with `PROCESS_QUERY_INFORMATION | PROCESS_VM_READ`.
    /// - **Linux:** Parses `/proc/{pid}/statm` multiplying resident pages by 4KB.
    pub fn get_pid_memory_snapshot(pid: u32) -> Option<MemorySnapshot> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ};
            use windows_sys::Win32::Foundation::CloseHandle;

            // SAFETY: Win32 API against parameters (PID/handle) established this call; results are copied out before the OS handle/snapshot is released.
            unsafe {
                // One-shot callers may open/close per call, but repeated
                // samplers should use `get_pid_memory_snapshot_with_handle` instead.
                let handle = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid);
                if !handle.is_null() {
                    let snap = Self::get_pid_memory_snapshot_with_handle(handle);
                    CloseHandle(handle);
                    snap
                } else {
                    None
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            // Prefer /proc/{pid}/status which exposes both VmRSS (current RSS)
            // and VmHWM (hardware high-water mark = true OS kernel Peak RSS).
            let status_path = format!("/proc/{}/status", pid);
            if let Ok(status) = std::fs::read_to_string(&status_path) {
                let mut vm_rss_kb: Option<u64> = None;
                let mut vm_hwm_kb: Option<u64> = None;
                let mut vm_data_kb: Option<u64> = None;
                for line in status.lines() {
                    if let Some(rest) = line.strip_prefix("VmRSS:") {
                        vm_rss_kb = rest
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse::<u64>().ok());
                    } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                        vm_hwm_kb = rest
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse::<u64>().ok());
                    } else if let Some(rest) = line.strip_prefix("VmData:") {
                        vm_data_kb = rest
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse::<u64>().ok());
                    }
                }
                if let Some(rss_kb) = vm_rss_kb {
                    let hwm_kb = vm_hwm_kb.unwrap_or(rss_kb).max(rss_kb);
                    let data_kb = vm_data_kb.unwrap_or(rss_kb);
                    let ws_mb = rss_kb as f64 / 1024.0;
                    let peak_mb = hwm_kb as f64 / 1024.0;
                    let commit_mb = data_kb as f64 / 1024.0;
                    return Some(MemorySnapshot {
                        working_set_bytes: rss_kb * 1024,
                        working_set_mb: ws_mb,
                        peak_working_set_mb: peak_mb,
                        private_commit_mb: commit_mb,
                    });
                }
            }

            // Fallback to /proc/{pid}/statm using the kernel's actual page size.
            let statm_path = format!("/proc/{}/statm", pid);
            if let Ok(statm) = std::fs::read_to_string(&statm_path) {
                let parts: Vec<&str> = statm.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(resident_pages) = parts[1].parse::<u64>() {
                        static PAGE_SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                        let page_size = *PAGE_SIZE.get_or_init(|| {
                            // SAFETY: sysconf(_SC_PAGESIZE) is a thread-safe POSIX query.
                            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                            if ps > 0 { ps as u64 } else { 4096 }
                        });
                        let ws_bytes = resident_pages.saturating_mul(page_size);
                        let ws = ws_bytes as f64 / (1024.0 * 1024.0);
                        return Some(MemorySnapshot {
                            working_set_bytes: ws_bytes,
                            working_set_mb: ws,
                            peak_working_set_mb: ws,
                            private_commit_mb: ws,
                        });
                    }
                }
            }
            None
        }

        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let _ = pid;
            // SAFETY: `ru` is plain old data zeroed before passing to POSIX `getrusage`.
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: `RUSAGE_SELF` writes to our stack `rusage` struct.
            if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 && ru.ru_maxrss > 0 {
                // macOS reports ru_maxrss in bytes; BSD/other Unixes report KiB.
                #[cfg(target_vendor = "apple")]
                let ws_bytes = ru.ru_maxrss as u64;
                #[cfg(not(target_vendor = "apple"))]
                let ws_bytes = (ru.ru_maxrss as u64).saturating_mul(1024);
                let ws = ws_bytes as f64 / (1024.0 * 1024.0);
                return Some(MemorySnapshot {
                    working_set_bytes: ws_bytes,
                    working_set_mb: ws,
                    peak_working_set_mb: ws,
                    private_commit_mb: ws,
                });
            }
            None
        }

        #[cfg(not(any(windows, unix)))]
        {
            let _ = pid;
            None
        }
    }

    /// Queries a detailed memory snapshot through an already-opened process handle,
    /// so high-frequency samplers do not pay `OpenProcess` /
    /// `CloseHandle` kernel transitions on every sample.
    ///
    /// The caller owns the handle and is responsible for closing it.
    ///
    /// # Safety
    /// `handle` must be a valid, open process handle with
    /// `PROCESS_QUERY_INFORMATION | PROCESS_VM_READ` access, and must not be closed
    /// concurrently from another thread while this function executes.
    #[cfg(windows)]
    pub unsafe fn get_pid_memory_snapshot_with_handle(
        handle: windows_sys::Win32::Foundation::HANDLE,
    ) -> Option<MemorySnapshot> {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use std::mem::size_of;

        // SAFETY: Win32 API against parameters (PID/handle) established this call; results are copied out before the OS handle/snapshot is released.
        unsafe {
            if handle.is_null() {
                return None;
            }
            let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            pmc.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            if GetProcessMemoryInfo(handle, &mut pmc, pmc.cb) != 0 {
                let to_mb = 1.0 / (1024.0 * 1024.0);
                Some(MemorySnapshot {
                    working_set_bytes: pmc.WorkingSetSize as u64,
                    working_set_mb: pmc.WorkingSetSize as f64 * to_mb,
                    peak_working_set_mb: pmc.PeakWorkingSetSize as f64 * to_mb,
                    private_commit_mb: pmc.PagefileUsage as f64 * to_mb,
                })
            } else {
                None
            }
        }
    }
}

/// Instantaneous process CPU utilization sample computed between two 100 Hz (10 ms) ticks.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct CpuSample {
    /// Effective number of active logical cores consumed over the interval (`delta_cpu_secs / delta_wall_secs`).
    pub active_cores: f64,
    /// CPU utilization percentage normalized to the process's allocated thread count (`active_cores / num_threads * 100.0`).
    pub cpu_util_pct: f64,
    /// System-wide CPU utilization percentage (`active_cores / total_logical_cpus * 100.0`).
    pub system_cpu_pct: f64,
}

/// High-frequency (100 Hz) process CPU utilization tracker.
///
/// - **Windows:** Uses `GetProcessTimes` (100-ns `FILETIME` kernel + user intervals) on the open process handle.
/// - **Linux/Unix:** Reads `/proc/{pid}/stat` fields 14 (`utime`) and 15 (`stime`) divided by `_SC_CLK_TCK`.
pub struct ProcessCpuTracker {
    #[cfg(windows)]
    process_handle: windows_sys::Win32::Foundation::HANDLE,
    #[allow(dead_code)]
    pid: u32,
    num_threads: usize,
    total_logical_cpus: usize,
    prev_wall: Option<std::time::Instant>,
    prev_cpu_secs: Option<f64>,
    last_sample: CpuSample,
}

impl ProcessCpuTracker {
    /// Creates a new tracker on Windows using an already-opened process handle.
    #[cfg(windows)]
    pub fn with_handle(
        process_handle: windows_sys::Win32::Foundation::HANDLE,
        pid: u32,
        num_threads: usize,
    ) -> Self {
        let total_logical_cpus = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(8)
            .max(1);
        let eff_threads = if num_threads == 0 {
            total_logical_cpus
        } else {
            num_threads.max(1)
        };
        let mut tracker = Self {
            process_handle,
            pid,
            num_threads: eff_threads,
            total_logical_cpus,
            prev_wall: None,
            prev_cpu_secs: None,
            last_sample: CpuSample::default(),
        };
        let _ = tracker.sample();
        tracker
    }

    /// Creates a new tracker by PID (used on Linux/Unix and non-Windows platforms).
    #[cfg(not(windows))]
    pub fn new(pid: u32, num_threads: usize) -> Self {
        let total_logical_cpus = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(8)
            .max(1);
        let eff_threads = if num_threads == 0 {
            total_logical_cpus
        } else {
            num_threads.max(1)
        };
        let mut tracker = Self {
            pid,
            num_threads: eff_threads,
            total_logical_cpus,
            prev_wall: None,
            prev_cpu_secs: None,
            last_sample: CpuSample::default(),
        };
        let _ = tracker.sample();
        tracker
    }

    fn read_cpu_secs(&self) -> Option<f64> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::Threading::GetProcessTimes;
            if self.process_handle.is_null() {
                return None;
            }
            // SAFETY: `self.process_handle` is a valid process handle owned by the profiler thread.
            unsafe {
                let mut creation: FILETIME = std::mem::zeroed();
                let mut exit: FILETIME = std::mem::zeroed();
                let mut kernel: FILETIME = std::mem::zeroed();
                let mut user: FILETIME = std::mem::zeroed();
                if GetProcessTimes(
                    self.process_handle,
                    &mut creation,
                    &mut exit,
                    &mut kernel,
                    &mut user,
                ) != 0
                {
                    let k_100ns =
                        ((kernel.dwHighDateTime as u64) << 32) | (kernel.dwLowDateTime as u64);
                    let u_100ns =
                        ((user.dwHighDateTime as u64) << 32) | (user.dwLowDateTime as u64);
                    Some((k_100ns.saturating_add(u_100ns)) as f64 * 1e-7)
                } else {
                    None
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            let stat_path = format!("/proc/{}/stat", self.pid);
            let content = std::fs::read_to_string(&stat_path).ok()?;
            // Field 2 `(comm)` may contain spaces or parentheses; skip past the last ')'.
            let close_paren = content.rfind(')')?;
            let after_comm = content.get(close_paren + 1..)?.trim_start();
            let mut fields = after_comm.split_whitespace();
            // After `(comm)`, field 3 (`state`) is index 0, so field 14 (`utime`) is index 11
            // and field 15 (`stime`) is index 12.
            let utime_ticks: u64 = fields.nth(11)?.parse().ok()?;
            let stime_ticks: u64 = fields.next()?.parse().ok()?;
            static CLK_TCK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
            let clk_tck = *CLK_TCK.get_or_init(|| {
                // SAFETY: sysconf(_SC_CLK_TCK) is a thread-safe POSIX query.
                let v = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
                if v > 0 { v as f64 } else { 100.0 }
            });
            Some((utime_ticks.saturating_add(stime_ticks)) as f64 / clk_tck)
        }

        #[cfg(all(unix, not(target_os = "linux")))]
        {
            // SAFETY: `ru` is plain old data zeroed before passing to POSIX `getrusage`.
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: `RUSAGE_SELF` writes to our stack `rusage` struct.
            if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 {
                let user_s = ru.ru_utime.tv_sec as f64 + (ru.ru_utime.tv_usec as f64) * 1e-6;
                let sys_s = ru.ru_stime.tv_sec as f64 + (ru.ru_stime.tv_usec as f64) * 1e-6;
                return Some(user_s + sys_s);
            }
            None
        }

        #[cfg(not(any(windows, unix)))]
        {
            None
        }
    }

    /// Samples the process's cumulative CPU time and computes utilization over the elapsed wall-clock interval.
    ///
    /// Because OS process CPU counters (`GetProcessTimes` on Windows, `utime+stime` jiffies on Linux)
    /// update on hardware scheduler ticks (10-15.625 ms), if a 10 ms poll lands before the next OS
    /// scheduler tick (`delta_cpu == 0` while `delta_wall < 25 ms`), the anchor `(prev_wall, prev_cpu_secs)`
    /// is retained until the counter advances so `delta_cpu / delta_wall` is computed over the exact
    /// matching wall window without 64 Hz/100 Hz beat aliasing.
    pub fn sample(&mut self) -> Option<CpuSample> {
        let now = std::time::Instant::now();
        let cpu_secs = self.read_cpu_secs()?;
        if let (Some(prev_wall), Some(prev_cpu)) = (self.prev_wall, self.prev_cpu_secs) {
            let delta_wall = now.duration_since(prev_wall).as_secs_f64();
            let delta_cpu = (cpu_secs - prev_cpu).max(0.0);
            if delta_cpu == 0.0 && delta_wall < 0.025 {
                return Some(self.last_sample);
            }
            if delta_wall >= 1e-4 {
                let max_cores = self.total_logical_cpus as f64;
                let active_cores = (delta_cpu / delta_wall).clamp(0.0, max_cores);
                let cpu_util_pct = ((active_cores / self.num_threads.max(1) as f64) * 100.0)
                    .clamp(0.0, 100.0);
                let system_cpu_pct =
                    ((active_cores / max_cores.max(1.0)) * 100.0).clamp(0.0, 100.0);
                let sample = CpuSample {
                    active_cores,
                    cpu_util_pct,
                    system_cpu_pct,
                };
                self.prev_wall = Some(now);
                self.prev_cpu_secs = Some(cpu_secs);
                self.last_sample = sample;
                return Some(sample);
            }
        }
        self.prev_wall = Some(now);
        self.prev_cpu_secs = Some(cpu_secs);
        Some(self.last_sample)
    }
}

/// Pins the current calling thread (such as the 100 Hz `AsyncProfiler` background sampler)
/// to the **last logical processor (`total_logical_cpus - 1`)** so it never preempts or
/// interferes with benchmark worker threads pinned to cores `0..threads-1`.
///
/// Returns the logical processor index pinned to on success.
pub fn pin_current_thread_to_last_core() -> Option<usize> {
    let total_logical = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    if total_logical <= 1 {
        return None;
    }

    #[cfg(windows)]
    // SAFETY: Affinity mask is constrained to bits already enabled in `process_mask`, keeping `SetThreadAffinityMask` valid for the current thread.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
        };
        let mut process_mask: usize = 0;
        let mut system_mask: usize = 0;
        if GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) == 0
            || process_mask == 0
        {
            return None;
        }
        // Pick the highest allowed bit in `process_mask` (typically `total_logical - 1`).
        let highest_bit = (usize::BITS as usize - 1) - (process_mask.leading_zeros() as usize);
        let mask = 1usize.checked_shl(highest_bit as u32)?;
        if SetThreadAffinityMask(GetCurrentThread(), mask) != 0 {
            return Some(highest_bit);
        }
        None
    }

    #[cfg(target_os = "linux")]
    // SAFETY: `cpu_set_t` is zero-initialized plain C memory and `target_cpu` is selected strictly from bits present in `pthread_getaffinity_np`.
    unsafe {
        let mut allowed: libc::cpu_set_t = std::mem::zeroed();
        if libc::pthread_getaffinity_np(
            libc::pthread_self(),
            std::mem::size_of::<libc::cpu_set_t>(),
            &mut allowed,
        ) != 0
        {
            return None;
        }
        let mut last_allowed: Option<usize> = None;
        for cpu in 0..(libc::CPU_SETSIZE as usize) {
            if libc::CPU_ISSET(cpu, &allowed) {
                last_allowed = Some(cpu);
            }
        }
        let target_cpu = last_allowed?;
        let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut cpuset);
        libc::CPU_SET(target_cpu, &mut cpuset);
        if libc::pthread_setaffinity_np(
            libc::pthread_self(),
            std::mem::size_of::<libc::cpu_set_t>(),
            &mut cpuset,
        ) == 0
        {
            Some(target_cpu)
        } else {
            None
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Dynamically detects the host CPU model brand string (using x86_64 CPUID leaves
/// `0x80000002..=0x80000004`, `/proc/cpuinfo` on Linux, and logical thread count).
pub fn detect_cpu_brand_string() -> String {
    let logical = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `CPUID` leaves `0x80000000..=0x80000004` are unprivileged and universally supported on x86_64.
        #[allow(unused_unsafe)]
        let brand = unsafe {
            let max_ext = core::arch::x86_64::__cpuid(0x80000000).eax;
            if max_ext >= 0x80000004 {
                let mut bytes = [0u8; 48];
                for (i, leaf) in (0x80000002u32..=0x80000004u32).enumerate() {
                    let r = core::arch::x86_64::__cpuid(leaf);
                    let offset = i * 16;
                    bytes[offset..offset + 4].copy_from_slice(&r.eax.to_le_bytes());
                    bytes[offset + 4..offset + 8].copy_from_slice(&r.ebx.to_le_bytes());
                    bytes[offset + 8..offset + 12].copy_from_slice(&r.ecx.to_le_bytes());
                    bytes[offset + 12..offset + 16].copy_from_slice(&r.edx.to_le_bytes());
                }
                let s = String::from_utf8_lossy(&bytes)
                    .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                    .to_string();
                if !s.is_empty() {
                    Some(s)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(b) = brand {
            return format!("{} ({} Logical Threads)", b, logical);
        }
    }

    #[cfg(target_os = "linux")]
    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim() == "model name" || k.trim() == "Processor" {
                    let name = v.trim();
                    if !name.is_empty() {
                        return format!("{} ({} Logical Threads)", name, logical);
                    }
                }
            }
        }
    }

    format!("Host CPU ({} Logical Threads)", logical)
}

/// Reads the current CPU hardware Time Stamp Counter (RDTSC).
///
/// On x86_64 architectures, executes the single-cycle hardware `_rdtsc` intrinsic with zero OS traps.
/// On non-x86_64 architectures, falls back to a high-resolution monotonic timer.
///
/// NOTE: `_rdtsc` is *non-serializing* and therefore only suitable for
/// coarse-scale (multi-millisecond) sampling. Stage-boundary timers must use
/// [`rdtsc_start`] / [`rdtsc_end`] instead.
#[inline(always)]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_rdtsc` reads the x86_64 timestamp counter without touching memory.
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

/// Serializing stage-timer START read of the TSC.
///
/// `_rdtsc()` is non-serializing: the CPU's out-of-order window (e.g. Zen 4's 320-entry
/// ROB) can reorder surrounding memory operations across the counter read by roughly
/// ±150-400 cycles, smearing stage boundaries. `_mm_lfence(); _rdtsc()` drains the
/// load/store buffer before the counter is read, so the timestamp is a true stage
/// boundary. Non-x86_64 targets fall back to plain [`rdtsc`].
#[inline(always)]
pub fn rdtsc_start() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_lfence` and `_rdtsc` are baseline x86_64 instructions that do not dereference memory.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        rdtsc()
    }
}

/// Serializing stage-timer END read of the TSC.
///
/// `rdtscp` waits for all prior instructions to retire before reading the counter (the
/// executing core is reported through `aux`); the trailing `_mm_lfence` prevents
/// subsequent instructions from being hoisted above the read. Non-x86_64 targets fall
/// back to plain [`rdtsc`].
#[inline(always)]
pub fn rdtsc_end() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `__rdtscp` writes the processor auxiliary ID to stack-local `aux` and `_mm_lfence` orders subsequent loads.
    unsafe {
        let mut aux: u32 = 0;
        let t = core::arch::x86_64::__rdtscp(&mut aux);
        core::arch::x86_64::_mm_lfence();
        t
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        rdtsc()
    }
}

// Telemetry & Watchdog Overhead Gate

const MODE_TELEMETRY: u8 = 0b01;
const MODE_WATCHDOG: u8 = 0b10;

/// Combined bitmask gate for deep-profiling (`MODE_TELEMETRY`) and deadlock-watchdog
/// breadcrumbs (`MODE_WATCHDOG`).
///
/// In production (`embed` / `embed_tokens` / `embed_batch`) and during timed benchmark
/// repetitions without an active watchdog, this byte is `0`, keeping worker loops 100%
/// free of `rdtsc` serialization and counter traffic.
static TELEMETRY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Returns whether deep-profiling cycle collection is currently enabled (single relaxed load).
#[inline(always)]
pub fn is_telemetry_enabled() -> bool {
    (TELEMETRY_MODE.load(Ordering::Relaxed) & MODE_TELEMETRY) != 0
}

/// Enables/disables per-task profiling overhead collection in the thread pool.
#[inline]
pub fn set_telemetry_enabled(enabled: bool) {
    if enabled {
        TELEMETRY_MODE.fetch_or(MODE_TELEMETRY, Ordering::Relaxed);
    } else {
        TELEMETRY_MODE.fetch_and(!MODE_TELEMETRY, Ordering::Relaxed);
    }
}

/// Returns whether the spin-barrier deadlock watchdog is currently armed.
#[inline(always)]
pub fn is_watchdog_enabled() -> bool {
    (TELEMETRY_MODE.load(Ordering::Relaxed) & MODE_WATCHDOG) != 0
}

/// Enables/disables lightweight worker stage/task breadcrumbs for deadlock diagnostics.
#[inline]
pub fn set_watchdog_enabled(enabled: bool) {
    if enabled {
        TELEMETRY_MODE.fetch_or(MODE_WATCHDOG, Ordering::Relaxed);
    } else {
        TELEMETRY_MODE.fetch_and(!MODE_WATCHDOG, Ordering::Relaxed);
    }
}

/// Returns true if either deep telemetry OR deadlock-watchdog breadcrumbs are active.
/// Single relaxed `u8` load (`== 0` in production).
#[inline(always)]
pub fn is_breadcrumbs_enabled() -> bool {
    TELEMETRY_MODE.load(Ordering::Relaxed) != 0
}

/// Stage IDs recorded in lock-free breadcrumbs when telemetry or watchdog is active.
pub mod stage_ids {
    pub const IDLE: u8 = 0;
    pub const EMBED_GATHER: u8 = 1;
    pub const PREFETCH: u8 = 2;
    pub const ATTN_NORM: u8 = 3;
    pub const QKV: u8 = 4;
    pub const ROPE: u8 = 5;
    pub const GQA_ATTENTION: u8 = 6;
    pub const ATTN_OUT: u8 = 7;
    pub const RESIDUAL_NORM: u8 = 8;
    pub const SWIGLU_FFN: u8 = 9;
    pub const EVICT: u8 = 10;
    pub const POOLING_OUTPUT_NORM: u8 = 11;

    #[inline]
    pub fn name(id: u8) -> &'static str {
        match id {
            IDLE => "idle",
            EMBED_GATHER => "embed_gather",
            PREFETCH => "prefetch",
            ATTN_NORM => "attn_norm",
            QKV => "qkv",
            ROPE => "rope",
            GQA_ATTENTION => "gqa_attention",
            ATTN_OUT => "attn_out",
            RESIDUAL_NORM => "residual_add_pre_ffn_norm",
            SWIGLU_FFN => "swiglu_ffn",
            EVICT => "evict",
            POOLING_OUTPUT_NORM => "pooling_output_norm",
            _ => "unknown",
        }
    }
}

/// Worker execution state recorded in lock-free breadcrumbs.
pub mod worker_state {
    pub const PARKED: u8 = 0;
    pub const SPINNING: u8 = 1;
    pub const COMPUTING: u8 = 2;
    pub const BARRIER_WAIT: u8 = 3;

    #[inline]
    pub fn name(state: u8) -> &'static str {
        match state {
            PARKED => "PARKED",
            SPINNING => "SPINNING",
            COMPUTING => "COMPUTING",
            BARRIER_WAIT => "BARRIER_WAIT",
            _ => "UNKNOWN",
        }
    }
}

static CURRENT_PASS_LAYER: AtomicUsize = AtomicUsize::new(0);
static CURRENT_PASS_STAGE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Records the active transformer `(layer, stage_id)` in relaxed global atomics.
#[inline(always)]
pub fn record_stage_breadcrumb(layer: usize, stage_id: u8) {
    CURRENT_PASS_LAYER.store(layer, Ordering::Relaxed);
    CURRENT_PASS_STAGE.store(stage_id, Ordering::Relaxed);
}

/// Resets the global pass `(layer, stage_id)` breadcrumb back to idle.
#[inline]
pub fn reset_stage_breadcrumb() {
    CURRENT_PASS_LAYER.store(0, Ordering::Relaxed);
    CURRENT_PASS_STAGE.store(stage_ids::IDLE, Ordering::Relaxed);
}

/// Reads the current `(layer, stage_id, stage_name)` breadcrumb.
#[inline]
pub fn current_stage_breadcrumb() -> (usize, u8, &'static str) {
    let layer = CURRENT_PASS_LAYER.load(Ordering::Relaxed);
    let stage = CURRENT_PASS_STAGE.load(Ordering::Relaxed);
    (layer, stage, stage_ids::name(stage))
}

// Host Power Source & Dynamic Effective Core Clock Telemetry

/// Snapshot of host AC/DC power state (detects battery throttling & OS power saver).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PowerStatusSnapshot {
    /// `Some(true)` = AC mains online, `Some(false)` = running on DC battery, `None` = unknown.
    pub ac_online: Option<bool>,
    /// Remaining battery charge percentage (`0..=100`), or `None` if desktop / unknown.
    pub battery_percent: Option<u8>,
    /// `true` when Windows Battery Saver / Energy Saver is actively throttling the CPU.
    pub battery_saver: bool,
}

impl PowerStatusSnapshot {
    /// Returns `true` when the host is demonstrably running on DC battery power.
    #[inline]
    pub fn is_on_battery(&self) -> bool {
        self.ac_online == Some(false)
    }

    /// Formats a concise human-readable label for console banners and Markdown reports.
    pub fn summary_label(&self) -> String {
        let src = match self.ac_online {
            Some(true) => "AC Mains",
            Some(false) => "DC Battery",
            None => "Unknown Power Source",
        };
        let pct = match self.battery_percent {
            Some(p) => format!(" ({}%)", p),
            None => String::new(),
        };
        let saver = if self.battery_saver {
            " [Battery Saver ON]"
        } else {
            ""
        };
        format!("{}{}{}", src, pct, saver)
    }
}

/// Queries the OS kernel directly (< 1 us, zero subprocesses) for AC/DC power status.
pub fn query_power_status() -> PowerStatusSnapshot {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Win32SystemPowerStatus {
            ac_line_status: u8,
            battery_flag: u8,
            battery_life_percent: u8,
            system_status_flag: u8,
            battery_life_time: u32,
            battery_full_life_time: u32,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetSystemPowerStatus(lp_system_power_status: *mut Win32SystemPowerStatus) -> i32;
        }

        // SAFETY: `Win32SystemPowerStatus` matches the documented Win32 `SYSTEM_POWER_STATUS`
        // C layout and is zero-initialized on the stack before `GetSystemPowerStatus` writes it.
        unsafe {
            let mut st: Win32SystemPowerStatus = std::mem::zeroed();
            if GetSystemPowerStatus(&mut st) != 0 {
                let ac_online = match st.ac_line_status {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
                // battery_flag == 128 means no system battery; 255 means unknown.
                let battery_percent = if st.battery_flag != 128 && st.battery_life_percent <= 100 {
                    Some(st.battery_life_percent)
                } else {
                    None
                };
                return PowerStatusSnapshot {
                    ac_online,
                    battery_percent,
                    battery_saver: st.system_status_flag == 1,
                };
            }
        }
        PowerStatusSnapshot::default()
    }

    #[cfg(target_os = "linux")]
    {
        let mut ac_online: Option<bool> = None;
        let mut battery_percent: Option<u8> = None;
        if let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") {
            for entry in entries.flatten() {
                let p = entry.path();
                let kind = std::fs::read_to_string(p.join("type"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if kind == "mains" || kind == "usb" {
                    if let Ok(s) = std::fs::read_to_string(p.join("online")) {
                        match s.trim() {
                            "1" => ac_online = Some(true),
                            "0" if ac_online != Some(true) => ac_online = Some(false),
                            _ => {}
                        }
                    }
                } else if kind == "battery" {
                    if let Ok(s) = std::fs::read_to_string(p.join("capacity")) {
                        if let Ok(pct) = s.trim().parse::<u8>() {
                            battery_percent = Some(pct.min(100));
                        }
                    }
                }
            }
        }
        PowerStatusSnapshot {
            ac_online,
            battery_percent,
            battery_saver: false,
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        PowerStatusSnapshot::default()
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn sample_serial_alu_core_mhz_once(tsc_freq_ghz: f64, loop_iters: u64) -> u64 {
    let mut acc: u64 = 0;
    let one: u64 = 1;
    let iters: u64 = loop_iters.max(256);
    let total_adds = iters * 16;

    let t0 = rdtsc_start();
    // SAFETY: Pure register-only serial integer dependency chain (`nomem, nostack`);
    // each `add` depends on the prior `add` result, taking exactly 1.0 core-clock cycle
    // per instruction (16 core cycles per loop iteration) on AMD Zen and Intel Core CPUs.
    unsafe {
        core::arch::asm!(
            "2:",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "add {acc}, {one}",
            "sub {iters}, 1",
            "jnz 2b",
            acc = inout(reg) acc,
            one = in(reg) one,
            iters = inout(reg) iters => _,
            options(nomem, nostack),
        );
    }
    let t1 = rdtsc_end();
    std::hint::black_box(acc);

    let delta_tsc = t1.saturating_sub(t0);
    if delta_tsc == 0 {
        return (tsc_freq_ghz.max(0.5) * 1000.0).round() as u64;
    }
    let tsc_mhz = tsc_freq_ghz.max(0.5) * 1000.0;
    let est_mhz = (tsc_mhz * (total_adds as f64 / delta_tsc as f64)).round() as u64;
    est_mhz.clamp(400, 8000)
}

/// Measures the instantaneous dynamic physical CPU core clock (in MHz) on an ALREADY-WARM
/// core in ~90 microseconds without waking/boosting a cold core or spawning OS processes.
///
/// Uses the maximum of 3 back-to-back 131,072-cycle (~30 us) dependent ALU chains against
/// invariant `RDTSC`: because an OS interrupt can only inflate `delta_tsc` (never shrink it),
/// taking `.max()` filters context-switch jitter deterministically.
pub fn measure_instant_core_clock_mhz(tsc_freq_ghz: f64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut best = 0u64;
        for _ in 0..3 {
            let mhz = sample_serial_alu_core_mhz_once(tsc_freq_ghz, 8_192);
            if mhz > best {
                best = mhz;
            }
        }
        best
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (tsc_freq_ghz.max(0.5) * 1000.0).round() as u64
    }
}

/// Wakes the current core out of C-state / idle P-state (~0.7 ms warm-up) and measures its
/// true dynamic effective core clock in MHz (e.g. `4520 MHz` on AC Turbo vs `2580 MHz` on
/// thermally/battery throttled DC, replacing Windows' static `3301 MHz` `CurrentClockSpeed`).
pub fn measure_effective_core_clock_mhz(tsc_freq_ghz: f64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // ~0.7-1.0 ms warm-up spin to transition core out of idle frequency state.
        let _ = sample_serial_alu_core_mhz_once(tsc_freq_ghz, 163_840);
        let mut best = 0u64;
        for _ in 0..5 {
            let mhz = sample_serial_alu_core_mhz_once(tsc_freq_ghz, 16_384);
            if mhz > best {
                best = mhz;
            }
        }
        best
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (tsc_freq_ghz.max(0.5) * 1000.0).round() as u64
    }
}

/// Converts a hardware cycle count to microseconds based on the nominal CPU frequency in GHz.
///
/// If `nominal_freq_ghz <= 0.0`, defaults to 3.0 GHz.
///
/// # Invariant TSC vs. turbo boost
/// On modern x86_64 CPUs the TSC ticks at the **invariant reference frequency** (e.g.
/// 3.294 GHz on a Ryzen 7 8840HS whose cores turbo to 4.2-5.1 GHz), NOT at the dynamic
/// core clock. RDTSC cycle counts are therefore wall-clock-equivalent only when
/// converted with the invariant TSC frequency -- which is exactly what
/// [`estimate_cpu_freq_ghz`] measures. Never convert cycles with the turbo boost
/// clock: that under-reports durations by the ~1.3x turbo ratio. Conversely, derived
/// IPC / cycles-per-FLOP metrics compare against the *dynamic* core clock, not the TSC
/// rate; the two must never be mixed.
#[inline(always)]
pub fn cycles_to_us(cycles: u64, nominal_freq_ghz: f64) -> f64 {
    let freq = if nominal_freq_ghz > 0.0 { nominal_freq_ghz } else { 3.0 };
    (cycles as f64) / (freq * 1000.0)
}

/// Estimates the invariant TSC frequency in GHz by counting RDTSC ticks over a
/// precisely calibrated ~10 ms monotonic wall-clock window.
///
/// The previous implementation slept via `thread::sleep(Duration::from_millis(10))`,
/// which on Windows is quantized to the 15.625 ms scheduler tick (and may wake
/// arbitrarily late), inflating the measured window by up to ~56% and deflating the
/// frequency estimate by the same factor. This version busy-waits against a monotonic
/// deadline instead:
/// - **Windows:** `QueryPerformanceCounter` (exposed by `std::time::Instant`, which
///   the standard library implements directly on QPC),
/// - **Unix:** `clock_gettime(CLOCK_MONOTONIC)` (likewise via `std::time::Instant`),
///
/// so the calibration window is exact up to single timer-read overhead (~tens of ns
/// against a 10 ms window). The returned value is the **invariant TSC reference
/// rate**, not the turbo boost clock; see [`cycles_to_us`] for how it must be used.
pub fn estimate_cpu_freq_ghz() -> f64 {
    const CALIBRATION_WINDOW: std::time::Duration = std::time::Duration::from_millis(10);
    let deadline = std::time::Instant::now() + CALIBRATION_WINDOW;

    let start_c = rdtsc_start();
    while std::time::Instant::now() < deadline {
        std::hint::spin_loop();
    }
    let end_c = rdtsc_end();

    let elapsed_sec = CALIBRATION_WINDOW.as_secs_f64();
    let cycles = end_c.saturating_sub(start_c) as f64;
    let ghz = (cycles / elapsed_sec) / 1e9;
    if (0.5..=8.0).contains(&ghz) {
        ghz
    } else {
        3.5
    }
}

/// Formats an unsigned integer with comma thousands separators (e.g., `12,450,100`).
pub fn format_cycles_with_commas(mut n: u64) -> String {
    if n == 0 {
        return "0".to_string();
    }
    let mut s = String::new();
    let mut count = 0;
    while n > 0 {
        if count > 0 && count % 3 == 0 {
            s.push(',');
        }
        s.push((b'0' + (n % 10) as u8) as char);
        n /= 10;
        count += 1;
    }
    s.chars().rev().collect()
}

/// Hardware cycle attribution profile across all stages of a transformer layer execution.
///
/// Provides zero-cost stage telemetry using CPU hardware Time Stamp Counter (RDTSC)
/// to accurately measure weight streaming prefetch, LayerNorm, GEMV projections,
/// attention kernels, SwiGLU FFN, and memory unmapping.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LayerCycleProfile {
    /// Cycles spent streaming / prefetching layer weights into host or GPU buffer.
    pub prefetch_cycles: u64,
    /// Cycles spent in pre-attention RMSNorm or LayerNorm kernel.
    pub attn_norm_cycles: u64,
    /// Cycles spent in Query, Key, Value matrix projection GEMVs.
    pub qkv_cycles: u64,
    /// Cycles spent applying Rotary Positional Embedding (RoPE).
    pub rope_cycles: u64,
    /// Cycles spent in Grouped Query Attention (GQA) online softmax and value aggregation.
    pub gqa_cycles: u64,
    /// Cycles spent in Attention Output (Wo) matrix projection.
    pub attn_out_cycles: u64,
    /// Cycles spent in SwiGLU Feed-Forward Network (Gate, Up, SiLU, Down).
    pub ffn_cycles: u64,
    /// Cycles spent in the residual add + pre-FFN RMSNorm
    /// (isolated from `ffn_cycles` so norm work is attributed separately from FFN GEMMs).
    pub residual_norm_cycles: u64,
    /// Cycles spent in the post-FFN residual add.
    /// When the post-FFN residual add is fused into the `ffn_down` GEMM epilogue,
    /// this field reads 0 while the accumulation rides inside `ffn_cycles` (stage 7).
    pub ffn_residual_cycles: u64,
    /// Cycles spent evicting or unmapping layer weights.
    pub evict_cycles: u64,
    /// Total elapsed hardware cycles across the entire layer lifecycle.
    pub total_cycles: u64,
}

impl LayerCycleProfile {
    /// Returns the sum of all measured stage cycles.
    #[inline]
    pub fn sum_profiled_cycles(&self) -> u64 {
        self.prefetch_cycles
            + self.attn_norm_cycles
            + self.qkv_cycles
            + self.rope_cycles
            + self.gqa_cycles
            + self.attn_out_cycles
            + self.ffn_cycles
            + self.residual_norm_cycles
            + self.ffn_residual_cycles
            + self.evict_cycles
    }

    /// Returns unprofiled framework overhead cycles if total_cycles exceeds stage sums.
    #[inline]
    pub fn unprofiled_cycles(&self) -> u64 {
        self.total_cycles.saturating_sub(self.sum_profiled_cycles())
    }

    /// Computes the percentage of total execution time spent in a given stage.
    #[inline]
    pub fn percentage(&self, stage_cycles: u64) -> f64 {
        let denom = if self.total_cycles > 0 {
            self.total_cycles as f64
        } else {
            self.sum_profiled_cycles().max(1) as f64
        };
        (stage_cycles as f64 / denom) * 100.0
    }

    /// Converts a stage cycle count to microseconds using the nominal CPU frequency.
    #[inline]
    pub fn stage_us(&self, stage_cycles: u64, nominal_freq_ghz: f64) -> f64 {
        cycles_to_us(stage_cycles, nominal_freq_ghz)
    }

    /// Converts the total layer cycle count to microseconds using the nominal CPU frequency.
    #[inline]
    pub fn total_us(&self, nominal_freq_ghz: f64) -> f64 {
        cycles_to_us(self.total_cycles, nominal_freq_ghz)
    }

    /// Formats the stage attribution breakdown as a cleanly aligned text table.
    pub fn format_table(&self, nominal_freq_ghz: f64) -> String {
        let freq = if nominal_freq_ghz > 0.0 { nominal_freq_ghz } else { 3.0 };
        let mut out = String::new();
        let total = if self.total_cycles > 0 { self.total_cycles } else { self.sum_profiled_cycles() };
        let total_us = cycles_to_us(total, freq);
        let unprofiled = self.unprofiled_cycles();

        out.push_str("+--------------------------------------+---------------+---------------+----------+\n");
        out.push_str("| Transformer Layer Pipeline Stage     | HW Cycles     | Duration (us) | Share    |\n");
        out.push_str("+--------------------------------------+---------------+---------------+----------+\n");

        let stages = [
            ("1. Weight Prefetch / Streaming", self.prefetch_cycles),
            ("2. Pre-Attention RMSNorm", self.attn_norm_cycles),
            ("3. QKV Projections", self.qkv_cycles),
            ("4. RoPE Positional Embedding", self.rope_cycles),
            ("5. GQA Online Attention", self.gqa_cycles),
            ("6. Attention Output (Wo)", self.attn_out_cycles),
            ("7. SwiGLU Feed-Forward (FFN)", self.ffn_cycles),
            ("8. Weight Evict / Ring Advance", self.evict_cycles),
            // Stage slots 9-10 appended after 1-8 to preserve existing stage numbering
            // while isolating residual and norm work from stage 7. Because the post-FFN
            // residual add is fused into the W_down GEMM epilogue (`matmul_row_tiled_q8_1_residual_accum`),
            // stage 10 reports ~0 cycles on fused model paths rather than hiding residual work.
            ("9. Residual Add + Pre-FFN RMSNorm", self.residual_norm_cycles),
            ("10. Post-FFN Residual (fused into 7)", self.ffn_residual_cycles),
        ];

        for (name, cycles) in stages {
            let us = cycles_to_us(cycles, freq);
            let pct = if total > 0 { (cycles as f64 / total as f64) * 100.0 } else { 0.0 };
            out.push_str(&format!(
                "| {:<36} | {:>13} | {:>13.2} | {:>7.2}% |\n",
                name, format_cycles_with_commas(cycles), us, pct
            ));
        }

        if unprofiled > 0 && self.total_cycles > self.sum_profiled_cycles() {
            let us = cycles_to_us(unprofiled, freq);
            let pct = (unprofiled as f64 / total as f64) * 100.0;
            out.push_str(&format!(
                "| {:<36} | {:>13} | {:>13.2} | {:>7.2}% |\n",
                "11. Framework Overhead / Gap", format_cycles_with_commas(unprofiled), us, pct
            ));
        }

        out.push_str("+--------------------------------------+---------------+---------------+----------+\n");
        out.push_str(&format!(
            "| {:<36} | {:>13} | {:>13.2} | {:>7.2}% |\n",
            "Total Layer Execution", format_cycles_with_commas(total), total_us, 100.0
        ));
        out.push_str("+--------------------------------------+---------------+---------------+----------+\n");
        out.push_str(&format!("  * Nominal CPU Frequency: {:.2} GHz\n", freq));

        out
    }

    /// Prints the stage attribution breakdown table to stdout.
    pub fn print_table(&self, nominal_freq_ghz: f64) {
        print!("{}", self.format_table(nominal_freq_ghz));
    }

    /// Aggregates multiple layer profiles by summing all stage cycles.
    pub fn aggregate(profiles: &[LayerCycleProfile]) -> LayerCycleProfile {
        let mut agg = LayerCycleProfile::default();
        for p in profiles {
            agg.prefetch_cycles += p.prefetch_cycles;
            agg.attn_norm_cycles += p.attn_norm_cycles;
            agg.qkv_cycles += p.qkv_cycles;
            agg.rope_cycles += p.rope_cycles;
            agg.gqa_cycles += p.gqa_cycles;
            agg.attn_out_cycles += p.attn_out_cycles;
            agg.ffn_cycles += p.ffn_cycles;
            agg.residual_norm_cycles += p.residual_norm_cycles;
            agg.ffn_residual_cycles += p.ffn_residual_cycles;
            agg.evict_cycles += p.evict_cycles;
            agg.total_cycles += p.total_cycles;
        }
        agg
    }

    /// Computes the arithmetic average of multiple layer profiles.
    pub fn average(profiles: &[LayerCycleProfile]) -> LayerCycleProfile {
        if profiles.is_empty() {
            return LayerCycleProfile::default();
        }
        let agg = Self::aggregate(profiles);
        let n = profiles.len() as u64;
        LayerCycleProfile {
            prefetch_cycles: agg.prefetch_cycles / n,
            attn_norm_cycles: agg.attn_norm_cycles / n,
            qkv_cycles: agg.qkv_cycles / n,
            rope_cycles: agg.rope_cycles / n,
            gqa_cycles: agg.gqa_cycles / n,
            attn_out_cycles: agg.attn_out_cycles / n,
            ffn_cycles: agg.ffn_cycles / n,
            residual_norm_cycles: agg.residual_norm_cycles / n,
            ffn_residual_cycles: agg.ffn_residual_cycles / n,
            evict_cycles: agg.evict_cycles / n,
            total_cycles: agg.total_cycles / n,
        }
    }

    /// Formats a multi-layer summary table across all analyzed layers.
    pub fn format_summary_table(profiles: &[LayerCycleProfile], nominal_freq_ghz: f64) -> String {
        let avg = Self::average(profiles);
        let mut s = format!("=== GERU Layer Cycle Profile ({} Layers Analyzed) ===\n", profiles.len());
        s.push_str(&avg.format_table(nominal_freq_ghz));
        s
    }
}

// Deep Profiler, Disjoint Memory Auditor, and Thread Pool Hardware Telemetry

#[allow(unused_imports)]
use std::collections::BTreeMap;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Cache-line aligned (64-byte) hardware telemetry counters + deadlock breadcrumbs per worker thread.
/// Guaranteed to occupy a single distinct 64-byte L1D cache line (48 B counters + 8 B breadcrumbs + 8 B pad),
/// preventing cross-core cache invalidation or false sharing.
#[repr(C, align(64))]
pub struct WorkerThreadTelemetry {
    pub active_compute_cycles: AtomicU64,
    pub spin_wait_cycles: AtomicU64,
    pub park_wait_cycles: AtomicU64,
    pub barrier_skew_cycles: AtomicU64,
    pub tasks_claimed: AtomicUsize,
    pub batches_participated: AtomicUsize,
    /// Current worker state (`worker_state::PARKED|SPINNING|COMPUTING|BARRIER_WAIT`).
    pub current_state: AtomicU8,
    /// Last transformer stage ID (`stage_ids::*`) observed by this worker.
    pub last_stage_id: AtomicU8,
    /// Last transformer layer index observed by this worker.
    pub last_layer_idx: AtomicU16,
    /// Last batch task index claimed by this worker.
    pub last_task_idx: AtomicU32,
}

impl Default for WorkerThreadTelemetry {
    fn default() -> Self {
        Self {
            active_compute_cycles: AtomicU64::new(0),
            spin_wait_cycles: AtomicU64::new(0),
            park_wait_cycles: AtomicU64::new(0),
            barrier_skew_cycles: AtomicU64::new(0),
            tasks_claimed: AtomicUsize::new(0),
            batches_participated: AtomicUsize::new(0),
            current_state: AtomicU8::new(worker_state::PARKED),
            last_stage_id: AtomicU8::new(stage_ids::IDLE),
            last_layer_idx: AtomicU16::new(0),
            last_task_idx: AtomicU32::new(0),
        }
    }
}

impl WorkerThreadTelemetry {
    pub fn reset(&self) {
        self.active_compute_cycles.store(0, Ordering::Relaxed);
        self.spin_wait_cycles.store(0, Ordering::Relaxed);
        self.park_wait_cycles.store(0, Ordering::Relaxed);
        self.barrier_skew_cycles.store(0, Ordering::Relaxed);
        self.tasks_claimed.store(0, Ordering::Relaxed);
        self.batches_participated.store(0, Ordering::Relaxed);
        self.last_stage_id.store(stage_ids::IDLE, Ordering::Relaxed);
        self.last_layer_idx.store(0, Ordering::Relaxed);
        self.last_task_idx.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn record_task_claim(&self, task_idx: usize) {
        let (layer, stage, _) = current_stage_breadcrumb();
        self.current_state.store(worker_state::COMPUTING, Ordering::Relaxed);
        self.last_stage_id.store(stage, Ordering::Relaxed);
        self.last_layer_idx.store((layer.min(u16::MAX as usize)) as u16, Ordering::Relaxed);
        self.last_task_idx.store((task_idx.min(u32::MAX as usize)) as u32, Ordering::Relaxed);
    }

    pub fn snapshot(&self, thread_id: usize, nominal_freq_ghz: f64) -> WorkerTelemetrySnapshot {
        let compute = self.active_compute_cycles.load(Ordering::Relaxed);
        let spin = self.spin_wait_cycles.load(Ordering::Relaxed);
        let park = self.park_wait_cycles.load(Ordering::Relaxed);
        let skew = self.barrier_skew_cycles.load(Ordering::Relaxed);
        let tasks = self.tasks_claimed.load(Ordering::Relaxed);
        let batches = self.batches_participated.load(Ordering::Relaxed);

        let freq_hz = nominal_freq_ghz.max(0.1) * 1e9;
        let compute_ms = (compute as f64 / freq_hz) * 1e3;
        let spin_ms = (spin as f64 / freq_hz) * 1e3;
        let park_ms = (park as f64 / freq_hz) * 1e3;
        let skew_ms = (skew as f64 / freq_hz) * 1e3;

        let total_c = compute + spin + park + skew;
        let compute_ratio_pct = if total_c > 0 {
            (compute as f64 / total_c as f64) * 100.0
        } else {
            0.0
        };

        WorkerTelemetrySnapshot {
            thread_id,
            active_compute_cycles: compute,
            spin_wait_cycles: spin,
            park_wait_cycles: park,
            barrier_skew_cycles: skew,
            tasks_claimed: tasks,
            batches_participated: batches,
            active_compute_ms: compute_ms,
            spin_wait_ms: spin_ms,
            park_wait_ms: park_ms,
            barrier_skew_ms: skew_ms,
            compute_ratio_pct,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct WorkerTelemetrySnapshot {
    pub thread_id: usize,
    pub active_compute_cycles: u64,
    pub spin_wait_cycles: u64,
    pub park_wait_cycles: u64,
    pub barrier_skew_cycles: u64,
    pub tasks_claimed: usize,
    pub batches_participated: usize,
    pub active_compute_ms: f64,
    pub spin_wait_ms: f64,
    pub park_wait_ms: f64,
    pub barrier_skew_ms: f64,
    pub compute_ratio_pct: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TensorTouchRecord {
    pub tensor_name: String,
    pub stage: String,
    pub bytes_touched: usize,
    pub access_count: usize,
    pub is_write: bool,
}

#[derive(Default)]
pub struct TensorTouchTracker {
    records: Mutex<Vec<TensorTouchRecord>>,
}

impl TensorTouchTracker {
    pub fn new() -> Self {
        Self {
            records: Mutex::new(Vec::new()),
        }
    }

    pub fn record_touch(&self, tensor_name: &str, stage: &str, bytes: usize, is_write: bool) {
        if let Ok(mut g) = self.records.lock() {
            if let Some(r) = g.iter_mut().find(|r| r.tensor_name == tensor_name && r.stage == stage && r.is_write == is_write) {
                r.bytes_touched += bytes;
                r.access_count += 1;
            } else {
                g.push(TensorTouchRecord {
                    tensor_name: tensor_name.to_string(),
                    stage: stage.to_string(),
                    bytes_touched: bytes,
                    access_count: 1,
                    is_write,
                });
            }
        }
    }

    pub fn reset(&self) {
        if let Ok(mut g) = self.records.lock() {
            g.clear();
        }
    }

    pub fn generate_report(&self) -> TensorAuditReport {
        // Poison-tolerant read: a poisoned mutex must not abort the host process.
        let g = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let records = g.clone();
        let mut total_read_bytes = 0;
        let mut total_write_bytes = 0;
        for r in &records {
            if r.is_write {
                total_write_bytes += r.bytes_touched;
            } else {
                total_read_bytes += r.bytes_touched;
            }
        }
        TensorAuditReport {
            records,
            total_read_bytes,
            total_write_bytes,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TensorAuditReport {
    pub records: Vec<TensorTouchRecord>,
    pub total_read_bytes: usize,
    pub total_write_bytes: usize,
}

impl TensorAuditReport {
    pub fn format_table(&self) -> String {
        let mut out = String::from("+--------------------------------+-----------------+------------+-------------+----------+\n");
        out.push_str("| Tensor Name                    | Stage           | Access Mode| Bytes (MiB) | Accesses |\n");
        out.push_str("+--------------------------------+-----------------+------------+-------------+----------+\n");
        for r in &self.records {
            let mib = r.bytes_touched as f64 / (1024.0 * 1024.0);
            let mode = if r.is_write { "WRITE" } else { "READ" };
            out.push_str(&format!(
                "| {:<30} | {:<15} | {:<10} | {:>11.2} | {:>8} |\n",
                r.tensor_name, r.stage, mode, mib, r.access_count
            ));
        }
        out.push_str("+--------------------------------+-----------------+------------+-------------+----------+\n");
        out.push_str(&format!(
            "Total Read: {:.2} MiB | Total Write: {:.2} MiB\n",
            self.total_read_bytes as f64 / (1024.0 * 1024.0),
            self.total_write_bytes as f64 / (1024.0 * 1024.0)
        ));
        out
    }
}

#[derive(Debug, Clone)]
pub struct MemoryRange {
    pub name: String,
    pub start: usize,
    pub len: usize,
}

#[derive(Default)]
pub struct DisjointMemoryAuditor {
    ranges: Vec<MemoryRange>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DisjointAuditResult {
    pub verified_ranges: usize,
    pub total_span_bytes: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemoryOverlapError {
    pub range_a: String,
    pub range_b: String,
    pub overlap_start: usize,
    pub overlap_len: usize,
}

impl std::fmt::Display for MemoryOverlapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Memory Overlap Detected: '{}' and '{}' overlap at 0x{:X} for {} bytes",
            self.range_a, self.range_b, self.overlap_start, self.overlap_len
        )
    }
}

impl std::error::Error for MemoryOverlapError {}

impl DisjointMemoryAuditor {
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    pub fn register_range(&mut self, name: &str, ptr: *const u8, len: usize) {
        self.ranges.push(MemoryRange {
            name: name.to_string(),
            start: ptr as usize,
            len,
        });
    }

    pub fn verify_disjoint(&self) -> Result<DisjointAuditResult, MemoryOverlapError> {
        let mut sorted = self.ranges.clone();
        sorted.sort_by_key(|r| r.start);

        for i in 0..sorted.len().saturating_sub(1) {
            let a = &sorted[i];
            let b = &sorted[i + 1];
            let a_end = a.start.saturating_add(a.len);
            if a_end > b.start && a.len > 0 && b.len > 0 {
                let overlap_len = a_end - b.start;
                return Err(MemoryOverlapError {
                    range_a: a.name.clone(),
                    range_b: b.name.clone(),
                    overlap_start: b.start,
                    overlap_len,
                });
            }
        }

        let total_span = if let (Some(first), Some(last)) = (sorted.first(), sorted.last()) {
            last.start.saturating_add(last.len).saturating_sub(first.start)
        } else {
            0
        };

        Ok(DisjointAuditResult {
            verified_ranges: sorted.len(),
            total_span_bytes: total_span,
        })
    }
}

/// Severity level for automated hardware/thread-pool bottleneck diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Critical,
}

/// Automated microarchitectural / thread-pool diagnostic finding.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BottleneckDiagnostic {
    pub severity: DiagnosticSeverity,
    pub category: String,
    pub message: String,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct DeepProfileReport {
    pub thread_snapshots: Vec<WorkerTelemetrySnapshot>,
    pub nominal_freq_ghz: f64,
    pub total_active_compute_cycles: u64,
    pub total_spin_wait_cycles: u64,
    pub total_park_wait_cycles: u64,
    pub total_barrier_skew_cycles: u64,
    pub total_tasks: usize,
    pub effective_threads: f64,
    pub pool_efficiency_pct: f64,
    pub barrier_skew_pct: f64,
    pub tensor_audit: Option<TensorAuditReport>,
    pub disjoint_audit: Option<DisjointAuditResult>,
    /// Set when the disjoint-memory verification detected an overlap
    /// between two registered buffers; `disjoint_audit` is `None` in that case.
    pub disjoint_overlap: Option<MemoryOverlapError>,
}

impl DeepProfileReport {
    /// Automatically scrutinizes the deep profile + live clock/power telemetry to distinguish:
    /// - AC vs. DC battery / OS power-saver throttling,
    /// - Thermal / P-state core clock drops vs. nominal TSC,
    /// - Inactive or starved worker threads (`tasks_claimed == 0`),
    /// - Spin-barrier straggler imbalance (`barrier_skew_pct`),
    /// - Disjoint memory buffer aliasing bugs.
    pub fn diagnose(
        &self,
        requested_threads: usize,
        pre_clock_mhz: u64,
        post_clock_mhz: u64,
        power: Option<&PowerStatusSnapshot>,
    ) -> Vec<BottleneckDiagnostic> {
        let mut findings = Vec::new();

        if let Some(ref err) = self.disjoint_overlap {
            findings.push(BottleneckDiagnostic {
                severity: DiagnosticSeverity::Critical,
                category: "memory_aliasing".to_string(),
                message: err.to_string(),
            });
        }

        if let Some(p) = power {
            if p.is_on_battery() {
                findings.push(BottleneckDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    category: "power_source".to_string(),
                    message: format!(
                        "Host is running on {}: package TDP/boost caps reduce raw tok/s; rely on FLOP/core-cycle for code comparisons.",
                        p.summary_label()
                    ),
                });
            } else if p.battery_saver {
                findings.push(BottleneckDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    category: "battery_saver".to_string(),
                    message: "OS Battery Saver is active despite AC power; CPU turbo boost may be suppressed.".to_string(),
                });
            }
        }

        let eff_clock = if post_clock_mhz > 0 { post_clock_mhz } else { pre_clock_mhz };
        let tsc_mhz = (self.nominal_freq_ghz * 1000.0).max(1.0);
        if eff_clock > 0 && self.nominal_freq_ghz > 0.0 {
            let ratio = eff_clock as f64 / tsc_mhz;
            if ratio < 0.92 {
                findings.push(BottleneckDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    category: "clock_throttling".to_string(),
                    message: format!(
                        "CPU core clock throttled below base TSC: {} MHz ({:.2}x vs {:.0} MHz invariant TSC). Lower raw tok/s is clock-driven.",
                        eff_clock, ratio, tsc_mhz
                    ),
                });
            } else if pre_clock_mhz > 0 && post_clock_mhz > 0 && pre_clock_mhz > post_clock_mhz + 220 {
                let drop_pct = ((pre_clock_mhz - post_clock_mhz) as f64 / pre_clock_mhz as f64) * 100.0;
                if drop_pct >= 5.0 {
                    findings.push(BottleneckDiagnostic {
                        severity: DiagnosticSeverity::Warning,
                        category: "thermal_clock_droop".to_string(),
                        message: format!(
                            "Mid-pass thermal/TDP clock droop detected: {} MHz -> {} MHz (-{:.1}%).",
                            pre_clock_mhz, post_clock_mhz, drop_pct
                        ),
                    });
                }
            }
        }

        let check_threads = requested_threads.min(self.thread_snapshots.len());
        if check_threads > 1 && self.total_tasks >= check_threads {
            let inactive: Vec<usize> = self.thread_snapshots[..check_threads]
                .iter()
                .filter(|t| t.tasks_claimed == 0 && t.batches_participated == 0 && t.thread_id > 0)
                .map(|t| t.thread_id)
                .collect();
            if !inactive.is_empty() {
                findings.push(BottleneckDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    category: "inactive_threads".to_string(),
                    message: format!(
                        "{} requested worker thread(s) claimed 0 tasks (TIDs: {:?}) across {} dispatched tasks.",
                        inactive.len(),
                        inactive,
                        self.total_tasks
                    ),
                });
            }
        }

        let active_participants: Vec<&WorkerTelemetrySnapshot> = self
            .thread_snapshots
            .iter()
            .filter(|t| t.thread_id == 0 || t.batches_participated > 0)
            .collect();
        if active_participants.len() > 1 && self.barrier_skew_pct > 15.0 {
            let slowest = active_participants
                .iter()
                .max_by(|a, b| a.active_compute_ms.partial_cmp(&b.active_compute_ms).unwrap_or(std::cmp::Ordering::Equal));
            let fastest = active_participants
                .iter()
                .min_by(|a, b| a.active_compute_ms.partial_cmp(&b.active_compute_ms).unwrap_or(std::cmp::Ordering::Equal));
            if let (Some(slow), Some(fast)) = (slowest, fastest) {
                findings.push(BottleneckDiagnostic {
                    severity: DiagnosticSeverity::Warning,
                    category: "barrier_straggler_skew".to_string(),
                    message: format!(
                        "Elevated spin-barrier skew ({:.1}% of pool cycles): straggler TID {} ({:.2} ms active) vs fastest TID {} ({:.2} ms active).",
                        self.barrier_skew_pct,
                        slow.thread_id,
                        slow.active_compute_ms,
                        fast.thread_id,
                        fast.active_compute_ms
                    ),
                });
            }
        }

        if check_threads > 1 && self.pool_efficiency_pct > 0.0 && self.pool_efficiency_pct < 70.0 {
            findings.push(BottleneckDiagnostic {
                severity: DiagnosticSeverity::Warning,
                category: "low_pool_efficiency".to_string(),
                message: format!(
                    "Parallel pool efficiency is {:.1}% (effective threads {:.2} / {}); task granularity or serial overhead is limiting scaling.",
                    self.pool_efficiency_pct, self.effective_threads, requested_threads
                ),
            });
        }

        if findings.is_empty() {
            findings.push(BottleneckDiagnostic {
                severity: DiagnosticSeverity::Info,
                category: "healthy".to_string(),
                message: format!(
                    "Thread pool & memory layout healthy: {:.1}% pool efficiency, {:.2}% barrier skew, {:.2}/{} effective threads, 0 memory overlaps.",
                    self.pool_efficiency_pct,
                    self.barrier_skew_pct,
                    self.effective_threads,
                    requested_threads.max(1)
                ),
            });
        }

        findings
    }
    pub fn format_ascii(&self) -> String {
        let mut out = String::new();
        out.push_str("\n========================================================================================================\n");
        out.push_str("                    GERu HARDWARE DEEP PROFILER & THREAD POOL TELEMETRY REPORT\n");
        out.push_str("========================================================================================================\n");
        out.push_str(&format!(
            "Nominal Clock: {:.3} GHz | Threads Monitored: {} | Total Tasks Executed: {}\n",
            self.nominal_freq_ghz,
            self.thread_snapshots.len(),
            self.total_tasks
        ));
        out.push_str(&format!(
            "Effective Core Utilization: {:.2} Threads | Pool Efficiency: {:.1}% | Barrier Skew: {:.2}%\n",
            self.effective_threads,
            self.pool_efficiency_pct,
            self.barrier_skew_pct
        ));
        out.push_str("--------------------------------------------------------------------------------------------------------\n");
        out.push_str("| TID | Active Compute (ms) | Spin Wait (ms) | Park Wait (ms) | Barrier Skew (ms) | Tasks | Compute % |\n");
        out.push_str("--------------------------------------------------------------------------------------------------------\n");

        for t in &self.thread_snapshots {
            out.push_str(&format!(
                "| {:>3} | {:>19.2} | {:>14.2} | {:>14.2} | {:>17.2} | {:>5} | {:>8.1}% |\n",
                t.thread_id,
                t.active_compute_ms,
                t.spin_wait_ms,
                t.park_wait_ms,
                t.barrier_skew_ms,
                t.tasks_claimed,
                t.compute_ratio_pct,
            ));
        }
        out.push_str("--------------------------------------------------------------------------------------------------------\n");

        // Totals aggregate only threads that participated in the profiled
        // pass; note this when idle pool workers are listed above with pure park time.
        if self
            .thread_snapshots
            .iter()
            .any(|t| t.thread_id != 0 && t.batches_participated == 0)
        {
            out.push_str("  * Totals aggregate only threads that participated in the profiled pass;\n");
            out.push_str("    idle pool workers (batches_participated = 0) are excluded.\n");
        }

        let freq_hz = self.nominal_freq_ghz.max(0.1) * 1e9;
        let tot_compute_ms = (self.total_active_compute_cycles as f64 / freq_hz) * 1e3;
        let tot_spin_ms = (self.total_spin_wait_cycles as f64 / freq_hz) * 1e3;
        let tot_park_ms = (self.total_park_wait_cycles as f64 / freq_hz) * 1e3;
        let tot_skew_ms = (self.total_barrier_skew_cycles as f64 / freq_hz) * 1e3;

        out.push_str(&format!(
            "| TOT | {:>19.2} | {:>14.2} | {:>14.2} | {:>17.2} | {:>5} | {:>8.1}% |\n",
            tot_compute_ms,
            tot_spin_ms,
            tot_park_ms,
            tot_skew_ms,
            self.total_tasks,
            self.pool_efficiency_pct
        ));
        out.push_str("========================================================================================================\n");

        if let Some(ref audit) = self.tensor_audit {
            out.push_str("\n--- Tensor Touch & Bandwidth Audit ---\n");
            out.push_str(&audit.format_table());
        }

        if let Some(ref disjoint) = self.disjoint_audit {
            out.push_str("\n--- Disjoint Memory Safety Verification ---\n");
            out.push_str(&format!(
                "Verified {} disjoint memory ranges with total address span of {:.2} MiB. No alias overlaps detected.\n",
                disjoint.verified_ranges,
                disjoint.total_span_bytes as f64 / (1024.0 * 1024.0)
            ));
        }

        if let Some(ref err) = self.disjoint_overlap {
            out.push_str("\n--- DISJOINT MEMORY SAFETY VERIFICATION FAILED ---\n");
            out.push_str(&format!("{}\n", err));
        }

        out
    }
}

/// Queries the OS for currently available physical host RAM in bytes.
///
/// Used by 3-tier `AutoHybrid` residency planning so Tier 2 pinned host RAM
/// allocations respect OS availability and preserve a minimum free RAM floor.
pub(crate) fn query_available_physical_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: `MEMORYSTATUSEX` is a plain C struct initialized via `dwLength` before `GlobalMemoryStatusEx`.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `status.dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ullAvailPhys > 0 {
            return Some(status.ullAvailPhys);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let kb_str = rest.split_whitespace().next()?;
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return Some(kb.saturating_mul(1024));
                    }
                }
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

#[cfg(windows)]
mod win_vram {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    const PDH_FMT_LARGE: u32 = 0x0000_0400;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;
    const PDH_CSTATUS_VALID_DATA: u32 = 0;
    const PDH_CSTATUS_NEW_DATA: u32 = 1;

    type PfnPdhOpenQueryW = unsafe extern "system" fn(*const u16, usize, *mut *mut c_void) -> u32;
    type PfnPdhAddEnglishCounterW =
        unsafe extern "system" fn(*mut c_void, *const u16, usize, *mut *mut c_void) -> u32;
    type PfnPdhCollectQueryData = unsafe extern "system" fn(*mut c_void) -> u32;
    type PfnPdhGetFormattedCounterArrayW =
        unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut u32, *mut u8) -> u32;
    type PfnPdhCloseQuery = unsafe extern "system" fn(*mut c_void) -> u32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PdhFmtCountervalue {
        c_status: u32,
        large_value: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PdhFmtCountervalueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCountervalue,
    }

    struct PdhApi {
        open_query: PfnPdhOpenQueryW,
        add_english_counter: PfnPdhAddEnglishCounterW,
        collect_query_data: PfnPdhCollectQueryData,
        get_formatted_array: PfnPdhGetFormattedCounterArrayW,
        close_query: PfnPdhCloseQuery,
    }

    fn load_pdh_api() -> Option<&'static PdhApi> {
        static PDH_API: OnceLock<Option<PdhApi>> = OnceLock::new();
        PDH_API
            // SAFETY: `pdh.dll` is loaded from System32 once and symbol names match Win32 PDH `extern "system"` ABIs.
            .get_or_init(|| unsafe {
                use windows_sys::Win32::Foundation::FreeLibrary;
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                let h = crate::fs_util::load_windows_system32_dll("pdh.dll")?;
                let api = (|| {
                    let p_open = GetProcAddress(h, c"PdhOpenQueryW".as_ptr().cast::<u8>())?;
                    let p_add = GetProcAddress(h, c"PdhAddEnglishCounterW".as_ptr().cast::<u8>())?;
                    let p_col = GetProcAddress(h, c"PdhCollectQueryData".as_ptr().cast::<u8>())?;
                    let p_arr = GetProcAddress(h, c"PdhGetFormattedCounterArrayW".as_ptr().cast::<u8>())?;
                    let p_close = GetProcAddress(h, c"PdhCloseQuery".as_ptr().cast::<u8>())?;
                    Some(PdhApi {
                        open_query: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnPdhOpenQueryW>(p_open),
                        add_english_counter: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnPdhAddEnglishCounterW>(p_add),
                        collect_query_data: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnPdhCollectQueryData>(p_col),
                        get_formatted_array: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnPdhGetFormattedCounterArrayW>(p_arr),
                        close_query: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnPdhCloseQuery>(p_close),
                    })
                })();
                if api.is_none() {
                    let _ = FreeLibrary(h);
                }
                api
            })
            .as_ref()
    }

    pub(super) struct PdhVramState {
        api: &'static PdhApi,
        query: *mut c_void,
        counter: *mut c_void,
        prefix_utf16: Vec<u16>,
        aligned_buf: Vec<u64>,
    }

    impl PdhVramState {
        pub(super) fn open(pid: u32) -> Option<Self> {
            let api = load_pdh_api()?;
            let mut query: *mut c_void = std::ptr::null_mut();
            // SAFETY: `open_query` receives valid stack out-pointer `&mut query`.
            let rc_open = unsafe { (api.open_query)(std::ptr::null(), 0, &mut query) };
            if rc_open != 0 || query.is_null() {
                return None;
            }
            let counter_path: Vec<u16> = "\\GPU Process Memory(*)\\Dedicated Usage\0"
                .encode_utf16()
                .collect();
            let mut counter: *mut c_void = std::ptr::null_mut();
            // SAFETY: `query` is open, `counter_path` is NUL-terminated UTF-16, and `&mut counter` is valid stack storage.
            let rc_add =
                unsafe { (api.add_english_counter)(query, counter_path.as_ptr(), 0, &mut counter) };
            if rc_add != 0 || counter.is_null() {
                // SAFETY: Close valid `query` handle on counter creation failure.
                unsafe {
                    let _ = (api.close_query)(query);
                }
                return None;
            }
            let prefix_utf16: Vec<u16> = format!("pid_{}_", pid).encode_utf16().collect();
            Some(Self {
                api,
                query,
                counter,
                prefix_utf16,
                aligned_buf: Vec::new(),
            })
        }

        pub(super) fn sample_bytes(&mut self) -> Option<u64> {
            // SAFETY: `self.query` is a valid open PDH query handle owned by `self`.
            let rc_col = unsafe { (self.api.collect_query_data)(self.query) };
            if rc_col != 0 {
                return None;
            }
            let mut buf_size = 0u32;
            let mut item_count = 0u32;
            // SAFETY: Size-query call (`null` output buffer) populates `buf_size` and `item_count`.
            let rc1 = unsafe {
                (self.api.get_formatted_array)(
                    self.counter,
                    PDH_FMT_LARGE,
                    &mut buf_size,
                    &mut item_count,
                    std::ptr::null_mut(),
                )
            };
            if item_count == 0 || buf_size == 0 {
                return (rc1 == 0).then_some(0);
            }
            if rc1 != PDH_MORE_DATA && rc1 != 0 {
                return None;
            }

            let mut actual_buf_size = 0u32;
            let mut actual_count = 0u32;
            let mut ok = false;
            for _ in 0..4 {
                let target_bytes = (buf_size as usize)
                    .saturating_add((buf_size as usize) / 4)
                    .max(buf_size as usize);
                let words_needed = target_bytes.div_ceil(8).max(1);
                if self.aligned_buf.len() < words_needed {
                    self.aligned_buf.resize(words_needed, 0);
                }
                actual_buf_size = (self.aligned_buf.len() * 8) as u32;
                actual_count = 0u32;
                // SAFETY: `self.aligned_buf` is 8-byte aligned and sized for `actual_buf_size` bytes.
                let rc2 = unsafe {
                    (self.api.get_formatted_array)(
                        self.counter,
                        PDH_FMT_LARGE,
                        &mut actual_buf_size,
                        &mut actual_count,
                        self.aligned_buf.as_mut_ptr() as *mut u8,
                    )
                };
                if rc2 == 0 {
                    ok = true;
                    break;
                }
                if rc2 != PDH_MORE_DATA {
                    return None;
                }
                buf_size = actual_buf_size.max(buf_size.saturating_mul(2));
            }
            if !ok {
                return None;
            }

            let item_bytes = std::mem::size_of::<PdhFmtCountervalueItemW>();
            let max_items = (actual_buf_size as usize) / item_bytes;
            let count = (actual_count as usize).min(max_items);
            // SAFETY: `self.aligned_buf` holds at least `count` initialized `PdhFmtCountervalueItemW` entries written by PDH, 8-byte aligned.
            let items = unsafe {
                std::slice::from_raw_parts(
                    self.aligned_buf.as_ptr() as *const PdhFmtCountervalueItemW,
                    count,
                )
            };

            let mut sum = 0u64;
            for item in items {
                if item.sz_name.is_null() {
                    continue;
                }
                if utf16_starts_with_ascii_ignore_case(item.sz_name, &self.prefix_utf16) {
                    let st = item.fmt_value.c_status;
                    if (st == PDH_CSTATUS_VALID_DATA || st == PDH_CSTATUS_NEW_DATA)
                        && item.fmt_value.large_value > 0
                    {
                        sum = sum.saturating_add(item.fmt_value.large_value as u64);
                    }
                }
            }
            Some(sum)
        }
    }

    impl Drop for PdhVramState {
        fn drop(&mut self) {
            if !self.query.is_null() {
                // SAFETY: `self.query` is non-null and closed at most once in `Drop`.
                unsafe {
                    let _ = (self.api.close_query)(self.query);
                }
                self.query = std::ptr::null_mut();
            }
        }
    }

    #[inline]
    fn utf16_starts_with_ascii_ignore_case(ptr: *const u16, lower_prefix: &[u16]) -> bool {
        for (i, &expected) in lower_prefix.iter().enumerate() {
            // SAFETY: caller verifies `ptr` is a valid NUL-terminated UTF-16 PDH string; loop stops at first NUL (`c == 0 != expected`).
            let c = unsafe { *ptr.add(i) };
            let lc = if (b'A' as u16..=b'Z' as u16).contains(&c) {
                c + 32
            } else {
                c
            };
            if lc != expected {
                return false;
            }
        }
        true
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) struct D3dkmtVramState {
        query_fn: PfnD3dkmtQueryStatistics,
        h_proc: windows_sys::Win32::Foundation::HANDLE,
        owns_handle: bool,
        ded_segments: Vec<(u32, i32, u32)>,
        q_buf: Vec<u64>,
    }

    #[cfg(target_arch = "x86_64")]
    type PfnD3dkmtEnumAdapters2 = unsafe extern "system" fn(*mut D3dkmtEnumAdapters2) -> i32;
    #[cfg(target_arch = "x86_64")]
    type PfnD3dkmtCloseAdapter = unsafe extern "system" fn(*const u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type PfnD3dkmtQueryStatistics = unsafe extern "system" fn(*mut u8) -> i32;

    #[cfg(target_arch = "x86_64")]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3dkmtLuid {
        low_part: u32,
        high_part: i32,
    }

    #[cfg(target_arch = "x86_64")]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3dkmtAdapterInfo {
        h_adapter: u32,
        adapter_luid: D3dkmtLuid,
        num_of_sources: u32,
        b_present_move_regions_preferred: i32,
    }

    #[cfg(target_arch = "x86_64")]
    #[repr(C)]
    struct D3dkmtEnumAdapters2 {
        num_adapters: u32,
        p_adapters: *mut D3dkmtAdapterInfo,
    }

    #[cfg(target_arch = "x86_64")]
    struct D3dkmtApi {
        enum_adapters2: PfnD3dkmtEnumAdapters2,
        close_adapter: Option<PfnD3dkmtCloseAdapter>,
        query_statistics: PfnD3dkmtQueryStatistics,
    }

    #[cfg(target_arch = "x86_64")]
    fn load_d3dkmt_api() -> Option<&'static D3dkmtApi> {
        static D3DKMT_API: OnceLock<Option<D3dkmtApi>> = OnceLock::new();
        D3DKMT_API
            // SAFETY: `gdi32.dll` is loaded from System32 once and D3DKMT entrypoints match WDK `extern "system"` ABIs.
            .get_or_init(|| unsafe {
                use windows_sys::Win32::Foundation::FreeLibrary;
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                let h = crate::fs_util::load_windows_system32_dll("gdi32.dll")?;
                let api = (|| {
                    let p_enum = GetProcAddress(h, c"D3DKMTEnumAdapters2".as_ptr().cast::<u8>())?;
                    let p_close = GetProcAddress(h, c"D3DKMTCloseAdapter".as_ptr().cast::<u8>());
                    let p_query = GetProcAddress(h, c"D3DKMTQueryStatistics".as_ptr().cast::<u8>())?;
                    Some(D3dkmtApi {
                        enum_adapters2: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnD3dkmtEnumAdapters2>(p_enum),
                        close_adapter: p_close.map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnD3dkmtCloseAdapter>(f)),
                        query_statistics: std::mem::transmute::<unsafe extern "system" fn() -> isize, PfnD3dkmtQueryStatistics>(p_query),
                    })
                })();
                if api.is_none() {
                    let _ = FreeLibrary(h);
                }
                api
            })
            .as_ref()
    }

    #[cfg(target_arch = "x86_64")]
    impl D3dkmtVramState {
        pub(super) fn open(pid: u32, target_luid: Option<(u32, i32)>) -> Option<Self> {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcess};
            const PROCESS_QUERY_INFORMATION: u32 = 0x0400;
            let api = load_d3dkmt_api()?;
            let (h_proc, owns_handle) = if pid == std::process::id() {
                // SAFETY: `GetCurrentProcess` returns a pseudo-handle requiring no cleanup.
                (unsafe { GetCurrentProcess() }, false)
            } else {
                // SAFETY: Opens `pid` with `PROCESS_QUERY_INFORMATION` (required by D3DKMTQueryStatistics
                // PROCESS_SEGMENT for external PIDs) and closes it on cleanup/drop.
                let h = unsafe { OpenProcess(PROCESS_QUERY_INFORMATION, 0, pid) };
                if h.is_null() {
                    return None;
                }
                (h, true)
            };

            let mut enum_arg = D3dkmtEnumAdapters2 {
                num_adapters: 0,
                p_adapters: std::ptr::null_mut(),
            };
            // SAFETY: Null `p_adapters` queries adapter count via `&mut enum_arg`.
            let st1 = unsafe { (api.enum_adapters2)(&mut enum_arg) };
            if st1 != 0 || enum_arg.num_adapters == 0 {
                if owns_handle {
                    // SAFETY: Close `OpenProcess` handle on early return.
                    unsafe {
                        windows_sys::Win32::Foundation::CloseHandle(h_proc);
                    }
                }
                return None;
            }
            let mut adapters =
                vec![D3dkmtAdapterInfo::default(); enum_arg.num_adapters as usize];
            enum_arg.p_adapters = adapters.as_mut_ptr();
            // SAFETY: `adapters` holds `enum_arg.num_adapters` initialized `D3dkmtAdapterInfo` entries.
            let st2 = unsafe { (api.enum_adapters2)(&mut enum_arg) };
            if st2 != 0 {
                if owns_handle {
                    // SAFETY: Close `OpenProcess` handle on early return.
                    unsafe {
                        windows_sys::Win32::Foundation::CloseHandle(h_proc);
                    }
                }
                return None;
            }
            let count = (enum_arg.num_adapters as usize).min(adapters.len());
            let mut q_buf = vec![0u64; 512]; // 4096 bytes
            let mut ded_segments = Vec::new();
            for info in &adapters[..count] {
                let luid = info.adapter_luid;
                if let Some(close_fn) = api.close_adapter {
                    if info.h_adapter != 0 {
                        let h_adp = info.h_adapter;
                        // SAFETY: `h_adp` is a valid non-zero D3DKMT adapter handle returned by `enum_adapters2`.
                        unsafe {
                            let _ = close_fn(&h_adp);
                        }
                    }
                }
                if let Some((tl_low, tl_high)) = target_luid {
                    if luid.low_part != tl_low || luid.high_part != tl_high {
                        continue;
                    }
                }
                // SAFETY: `q_buf` is 512 `u64`s (4096 initialized bytes), reinterpretable as `[u8; 4096]`.
                let bytes = unsafe { std::slice::from_raw_parts_mut(q_buf.as_mut_ptr() as *mut u8, 4096) };
                bytes.fill(0);
                write_u32(bytes, 0, 0); // Type = ADAPTER
                write_u32(bytes, 4, luid.low_part);
                write_u32(bytes, 8, luid.high_part as u32);
                // SAFETY: `bytes` holds a 4096-byte zero-padded `D3DKMT_QUERYSTATISTICS` buffer.
                if unsafe { (api.query_statistics)(bytes.as_mut_ptr()) } != 0 {
                    continue;
                }
                let nb_seg = read_u32(bytes, 24);
                for seg_id in 0..nb_seg {
                    bytes.fill(0);
                    write_u32(bytes, 0, 3); // Type = SEGMENT
                    write_u32(bytes, 4, luid.low_part);
                    write_u32(bytes, 8, luid.high_part as u32);
                    write_u32(bytes, 800, seg_id);
                    // SAFETY: `bytes` holds a 4096-byte zero-padded `D3DKMT_QUERYSTATISTICS` buffer.
                    if unsafe { (api.query_statistics)(bytes.as_mut_ptr()) } == 0 {
                        let commit_limit = read_u64(bytes, 24);
                        let aperture = read_u32(bytes, 64);
                        let seg_props = read_u64(bytes, 128);
                        if aperture == 0
                            && commit_limit > 0
                            && commit_limit != u64::MAX
                            && (seg_props & 3) == 0
                        {
                            ded_segments.push((luid.low_part, luid.high_part, seg_id));
                        }
                    }
                }
            }
            if ded_segments.is_empty() {
                if owns_handle {
                    // SAFETY: Close `OpenProcess` handle when no dedicated VRAM segments are found.
                    unsafe {
                        windows_sys::Win32::Foundation::CloseHandle(h_proc);
                    }
                }
                return None;
            }
            Some(Self {
                query_fn: api.query_statistics,
                h_proc,
                owns_handle,
                ded_segments,
                q_buf,
            })
        }

        pub(super) fn sample_bytes(&mut self) -> Option<u64> {
            const STATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
            let mut total = 0u64;
            let mut any_ok = false;
            let h_val = self.h_proc as usize as u64;
            // SAFETY: `self.q_buf` holds `512` initialized `u64` words (4096 bytes), writable as `[u8; 4096]`.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(self.q_buf.as_mut_ptr() as *mut u8, 4096) };
            for &(luid_low, luid_high, seg_id) in &self.ded_segments {
                bytes.fill(0);
                write_u32(bytes, 0, 4); // Type = PROCESS_SEGMENT
                write_u32(bytes, 4, luid_low);
                write_u32(bytes, 8, luid_high as u32);
                write_u64(bytes, 16, h_val);
                write_u32(bytes, 800, seg_id);
                // SAFETY: `bytes` holds a 4096-byte zero-padded `D3DKMT_QUERYSTATISTICS` buffer; `self.h_proc` is open.
                let st = unsafe { (self.query_fn)(bytes.as_mut_ptr()) };
                if st == 0 {
                    any_ok = true;
                    total = total.saturating_add(read_u64(bytes, 24));
                } else if st == STATUS_INVALID_PARAMETER && !self.owns_handle {
                    // Current process may have no WDDM allocations on an adapter yet (e.g. pre-ctx init).
                    any_ok = true;
                }
            }
            any_ok.then_some(total)
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl Drop for D3dkmtVramState {
        fn drop(&mut self) {
            if self.owns_handle && !self.h_proc.is_null() {
                // SAFETY: `self.h_proc` was opened via `OpenProcess` and is closed once on `Drop`.
                unsafe {
                    windows_sys::Win32::Foundation::CloseHandle(self.h_proc);
                }
                self.h_proc = std::ptr::null_mut();
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_ne_bytes());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn read_u32(buf: &[u8], off: usize) -> u32 {
        let mut a = [0u8; 4];
        a.copy_from_slice(&buf[off..off + 4]);
        u32::from_ne_bytes(a)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn read_u64(buf: &[u8], off: usize) -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&buf[off..off + 8]);
        u64::from_ne_bytes(a)
    }
}

#[cfg(windows)]
enum WindowsVramBackend {
    Pdh(win_vram::PdhVramState),
    #[cfg(target_arch = "x86_64")]
    D3dkmt(win_vram::D3dkmtVramState),
    Unavailable,
}

/// High-frequency per-process dedicated GPU VRAM tracker.
///
/// - **Windows:** On `x86_64`, queries `D3DKMTQueryStatistics` (`PROCESS_SEGMENT` dedicated
///   segments, sub-millisecond init) first with PDH (`\GPU Process Memory(*)\Dedicated Usage`)
///   fallback; other Windows architectures use PDH directly.
/// - **Linux:** Queries NVML running process lists first, falling back to `/proc/{pid}/fdinfo`.
pub struct ProcessVramTracker {
    pid: u32,
    #[cfg(windows)]
    win: WindowsVramBackend,
}

// SAFETY: `ProcessVramTracker` owns its OS/PDH handles exclusively and requires `&mut self` to sample.
unsafe impl Send for ProcessVramTracker {}

impl ProcessVramTracker {
    /// Opens a per-process dedicated VRAM tracker targeting `pid`.
    pub fn open_for_pid(pid: u32) -> Self {
        Self::open_for_pid_and_luid(pid, None)
    }

    /// Opens a per-process dedicated VRAM tracker targeting `pid` with optional Windows adapter LUID filtering.
    pub fn open_for_pid_and_luid(pid: u32, target_luid: Option<(u32, i32)>) -> Self {
        #[cfg(windows)]
        {
            #[cfg(target_arch = "x86_64")]
            let win = if let Some(d3d) = win_vram::D3dkmtVramState::open(pid, target_luid) {
                WindowsVramBackend::D3dkmt(d3d)
            } else if let Some(pdh) = win_vram::PdhVramState::open(pid) {
                WindowsVramBackend::Pdh(pdh)
            } else {
                WindowsVramBackend::Unavailable
            };
            #[cfg(not(target_arch = "x86_64"))]
            let win = {
                let _ = target_luid;
                if let Some(pdh) = win_vram::PdhVramState::open(pid) {
                    WindowsVramBackend::Pdh(pdh)
                } else {
                    WindowsVramBackend::Unavailable
                }
            };
            Self { pid, win }
        }
        #[cfg(not(windows))]
        {
            let _ = target_luid;
            Self { pid }
        }
    }

    /// Opens a per-process dedicated VRAM tracker for the current process.
    pub fn for_self() -> Self {
        Self::open_for_pid(std::process::id())
    }

    /// Opens a per-process dedicated VRAM tracker for the current process filtered to `target_luid` when available.
    pub fn for_self_luid(target_luid: Option<(u32, i32)>) -> Self {
        Self::open_for_pid_and_luid(std::process::id(), target_luid)
    }

    /// Samples the tracked process's current dedicated GPU VRAM usage in bytes without NVML.
    pub fn sample_bytes(&mut self) -> Option<u64> {
        self.sample_bytes_with_nvml(None)
    }

    /// Samples the tracked process's current dedicated GPU VRAM usage in bytes, optionally
    /// consulting `nvml` on platforms where NVML supports per-PID reporting (Linux).
    pub fn sample_bytes_with_nvml(&mut self, nvml: Option<&crate::gpu::NvmlMonitor>) -> Option<u64> {
        #[cfg(windows)]
        {
            let _ = nvml;
            match self.win {
                #[cfg(target_arch = "x86_64")]
                WindowsVramBackend::D3dkmt(ref mut d3d) => {
                    if let Some(b) = d3d.sample_bytes() {
                        return Some(b);
                    }
                    if let Some(mut pdh) = win_vram::PdhVramState::open(self.pid) {
                        let b = pdh.sample_bytes();
                        self.win = WindowsVramBackend::Pdh(pdh);
                        return b;
                    }
                    None
                }
                WindowsVramBackend::Pdh(ref mut pdh) => pdh.sample_bytes(),
                WindowsVramBackend::Unavailable => None,
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(bytes) = nvml.and_then(|n| n.query_pid_vram_bytes(self.pid)) {
                return Some(bytes);
            }
            sample_linux_proc_fdinfo_vram_bytes(self.pid)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (self.pid, nvml);
            None
        }
    }

    /// One-shot convenience query of the current process's dedicated GPU VRAM usage in bytes.
    pub fn query_self_vram_bytes_with_nvml(nvml: Option<&crate::gpu::NvmlMonitor>) -> Option<u64> {
        let mut tracker = Self::for_self();
        tracker.sample_bytes_with_nvml(nvml)
    }
}

#[cfg(target_os = "linux")]
fn parse_drm_fdinfo_vram_entry(content: &str) -> Option<(Option<String>, Option<u64>, u64)> {
    fn parse_drm_size_bytes(rest: &str) -> Option<u64> {
        let mut parts = rest.split_whitespace();
        let val = parts.next()?.parse::<u64>().ok()?;
        let mult: u64 = match parts.next().unwrap_or("") {
            "KiB" | "KB" => 1024,
            "MiB" | "MB" => 1024 * 1024,
            "GiB" | "GB" => 1024 * 1024 * 1024,
            _ => 1,
        };
        Some(val.saturating_mul(mult))
    }

    let mut drm_pdev: Option<String> = None;
    let mut client_id: Option<u64> = None;
    let mut vram_resident: Option<u64> = None;
    let mut vram_resident0: Option<u64> = None;
    let mut vram_legacy: Option<u64> = None;
    let mut local0: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("drm-pdev:") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                drm_pdev = Some(trimmed.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("drm-client-id:") {
            client_id = rest.trim().parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("drm-resident-vram:") {
            vram_resident = parse_drm_size_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("drm-resident-vram0:") {
            vram_resident0 = parse_drm_size_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("drm-memory-vram:") {
            vram_legacy = parse_drm_size_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("drm-memory-local0:") {
            local0 = parse_drm_size_bytes(rest);
        }
    }
    let bytes = vram_resident.or(vram_resident0).or(local0).or(vram_legacy)?;
    Some((drm_pdev, client_id, bytes))
}

#[cfg(target_os = "linux")]
fn sample_linux_proc_fdinfo_vram_bytes(pid: u32) -> Option<u64> {
    let dir = std::fs::read_dir(format!("/proc/{}/fdinfo", pid)).ok()?;
    let mut seen_clients: Vec<(Option<String>, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    let mut saw_drm_vram = false;
    for entry in dir.flatten() {
        let Ok(content) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        if let Some((drm_pdev, client_id, b)) = parse_drm_fdinfo_vram_entry(&content) {
            saw_drm_vram = true;
            if let Some(cid) = client_id {
                let key = (drm_pdev, cid);
                if seen_clients.contains(&key) {
                    continue;
                }
                seen_clients.push(key);
            }
            total_bytes = total_bytes.saturating_add(b);
        }
    }
    saw_drm_vram.then_some(total_bytes)
}

#[cfg(test)]
mod host_ram_tests {
    use super::{query_available_physical_ram_bytes, ProcessVramTracker};

    #[test]
    fn available_physical_ram_query_returns_sane_value() {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let avail = query_available_physical_ram_bytes()
                .expect("expected available physical RAM on Windows/Linux");
            assert!(
                avail >= 64 * 1024 * 1024,
                "unexpectedly small available RAM reported: {} bytes",
                avail
            );
        }
    }

    #[test]
    fn process_vram_tracker_samples_safely_without_panicking() {
        let mut self_tracker = ProcessVramTracker::for_self();
        let self_sample = self_tracker.sample_bytes();
        #[cfg(windows)]
        assert!(
            self_sample.is_some(),
            "expected Windows ProcessVramTracker self sample to succeed"
        );
        let _ = self_sample;

        let mut bogus_tracker = ProcessVramTracker::open_for_pid(u32::MAX - 1);
        let bogus_sample = bogus_tracker.sample_bytes();
        if let Some(bytes) = bogus_sample {
            assert_eq!(bytes, 0);
        }
    }

    #[test]
    fn process_vram_tracker_self_open_is_fast_on_win_x64() {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let t0 = std::time::Instant::now();
            let mut tracker = ProcessVramTracker::for_self();
            let sample = tracker.sample_bytes();
            let elapsed = t0.elapsed();
            assert!(
                sample.is_some(),
                "expected Windows x86_64 D3DKMT tracker to sample self VRAM"
            );
            assert!(
                elapsed < std::time::Duration::from_millis(100),
                "expected sub-100ms cold ProcessVramTracker init+sample, got {:?}",
                elapsed
            );
        }
    }

    #[test]
    fn utc_run_timestamp_formats_epoch_and_leap_days() {
        use super::ProcessMemoryTracker;
        assert_eq!(
            ProcessMemoryTracker::format_utc_run_timestamp(0),
            "run_19700101_000000"
        );
        // 2000-02-29 23:59:59 UTC (11016 days * 86400 + 86399)
        assert_eq!(
            ProcessMemoryTracker::format_utc_run_timestamp(11_016 * 86_400 + 86_399),
            "run_20000229_235959"
        );
        // 2024-02-29 01:02:03 UTC (19782 days * 86400 + 3723)
        assert_eq!(
            ProcessMemoryTracker::format_utc_run_timestamp(19_782 * 86_400 + 3_723),
            "run_20240229_010203"
        );
        // 2026-12-06 08:30:45 UTC (20793 days * 86400 + 30645)
        assert_eq!(
            ProcessMemoryTracker::format_utc_run_timestamp(20_793 * 86_400 + 30_645),
            "run_20261206_083045"
        );
        let live = ProcessMemoryTracker::get_timestamp_string();
        assert!(live.starts_with("run_") && live.len() == 19, "got {live}");
        assert_eq!(live.as_bytes()[12], b'_');
    }
}
