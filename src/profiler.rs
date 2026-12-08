//! # Independent Asynchronous 100 Hz Process Telemetry Profiler & Plot Script Generator
//!
//! ## Observer Bias & Core Contention Elimination
//! Polling process memory or CPU utilization from within compute threads introduces pipeline
//! stalls and allocator interference. To guarantee 100% observer-isolated measurement:
//! 1. Spawns a dedicated background OS thread pinned to the **last logical processor
//!    (`total_logical_cpus - 1`)** (`pin_current_thread_to_last_core`), leaving cores
//!    `0..threads-1` exclusively to the benchmark worker threads.
//! 2. Samples both **Physical RAM (`working_set_mb` + OS hardware high-water mark
//!    `PeakWorkingSetSize` / `VmHWM`)** and **Process CPU Utilization % (`GetProcessTimes` /
//!    `/proc/{pid}/stat`)** at **100 Hz (`10 ms` interval)**.
//! 3. Buffers all samples in a pre-allocated in-memory `Vec<TelemetrySample>`
//!    (`Vec::with_capacity(60_000)`) with **zero disk I/O during the timed run**.
//! 4. Writes the CSV (`elapsed_ms,ram_mib,peak_ram_mib,cpu_util_pct,active_cores`) and an
//!    optional standalone Python plotting script (`generate_python_script`) only **after**
//!    the child process completes.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Sender};
use std::thread::{spawn, JoinHandle};
use std::time::{Duration, Instant};

use crate::telemetry::{
    pin_current_thread_to_last_core, ProcessCpuTracker, ProcessMemoryTracker,
};
pub use crate::telemetry::{
    cycles_to_us, estimate_cpu_freq_ghz, format_cycles_with_commas, rdtsc, rdtsc_end,
    rdtsc_start, LayerCycleProfile,
};

/// Default sampling interval in milliseconds: 10 ms (100 Hz).
pub const DEFAULT_PROFILER_INTERVAL_MS: u64 = 10;

/// Pre-allocated sample capacity for a 10-minute run at 100 Hz (60,000 samples < 2.4 MB).
pub const PREALLOCATED_SAMPLE_CAPACITY: usize = 60_000;

/// Single 100 Hz telemetry sample recorded in memory during child process execution.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct TelemetrySample {
    /// Elapsed milliseconds since profiler start.
    pub elapsed_ms: u64,
    /// Instantaneous resident physical RAM (Working Set / VmRSS) in MiB.
    pub ram_mib: f64,
    /// OS kernel hardware-tracked peak physical RAM (`PeakWorkingSetSize` / `VmHWM`) in MiB.
    pub peak_ram_mib: f64,
    /// Instantaneous CPU utilization percentage normalized to allocated worker threads.
    pub cpu_util_pct: f64,
    /// Instantaneous active logical cores consumed by the target process.
    pub active_cores: f64,
}

/// Rich statistical summary returned when `AsyncProfiler` stops.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ProfilerSummary {
    /// Hardware-tracked peak physical RAM (`max(snap.peak_working_set_mb, max_sampled_ws)`) in MiB.
    pub peak_ram_mib: f64,
    /// Mean resident physical RAM (MiB) across the sampled window.
    pub mean_ram_mib: f64,
    /// Mean CPU utilization (%) across the allocated worker threads.
    pub mean_cpu_util_pct: f64,
    /// Peak CPU utilization (%) across the allocated worker threads.
    pub peak_cpu_util_pct: f64,
    /// Mean active logical cores across the sampled window.
    pub mean_active_cores: f64,
    /// Peak active logical cores across the sampled window.
    pub peak_active_cores: f64,
    /// Total 100 Hz samples recorded.
    pub samples_count: usize,
    /// Full in-memory 100 Hz time series.
    pub samples: Vec<TelemetrySample>,
}

impl ProfilerSummary {
    /// Computes aggregated statistics from a slice of `TelemetrySample` and the hardware peak RAM.
    pub fn from_samples(samples: Vec<TelemetrySample>, hw_peak_ram_mib: f64) -> Self {
        let mut max_sampled_ws = 0.0f64;
        let mut sum_ram = 0.0f64;
        for s in &samples {
            if s.ram_mib > max_sampled_ws {
                max_sampled_ws = s.ram_mib;
            }
            if s.peak_ram_mib > max_sampled_ws {
                max_sampled_ws = s.peak_ram_mib;
            }
            sum_ram += s.ram_mib;
        }
        let peak_ram_mib = hw_peak_ram_mib.max(max_sampled_ws);
        let mean_ram_mib = if !samples.is_empty() {
            sum_ram / samples.len() as f64
        } else {
            peak_ram_mib
        };

        // For CPU metrics, prefer active compute ticks (`cpu_util_pct > 0.0`) if present,
        // so process startup/teardown idle ticks at the boundaries don't artificially dilute
        // short sub-50ms runs.
        let active_cpu: Vec<&TelemetrySample> = samples
            .iter()
            .filter(|s| s.cpu_util_pct > 0.5)
            .collect();
        let cpu_slice: Vec<&TelemetrySample> = if !active_cpu.is_empty() {
            active_cpu
        } else {
            samples.iter().collect()
        };

        let mut sum_cpu = 0.0f64;
        let mut peak_cpu = 0.0f64;
        let mut sum_cores = 0.0f64;
        let mut peak_cores = 0.0f64;
        for s in &cpu_slice {
            sum_cpu += s.cpu_util_pct;
            if s.cpu_util_pct > peak_cpu {
                peak_cpu = s.cpu_util_pct;
            }
            sum_cores += s.active_cores;
            if s.active_cores > peak_cores {
                peak_cores = s.active_cores;
            }
        }
        let denom = cpu_slice.len().max(1) as f64;
        Self {
            peak_ram_mib,
            mean_ram_mib,
            mean_cpu_util_pct: if cpu_slice.is_empty() { 0.0 } else { sum_cpu / denom },
            peak_cpu_util_pct: peak_cpu,
            mean_active_cores: if cpu_slice.is_empty() { 0.0 } else { sum_cores / denom },
            peak_active_cores: peak_cores,
            samples_count: samples.len(),
            samples,
        }
    }

    /// Computes CPU utilization and steady-state RAM statistics restricted to the
    /// `[timed_start_ms, timed_end_ms]` execution window, while preserving the true
    /// hardware `peak_ram_mib` across the process lifetime.
    pub fn windowed(&self, timed_start_ms: u64, timed_end_ms: u64) -> Self {
        if self.samples.is_empty() || timed_end_ms <= timed_start_ms {
            return self.clone();
        }
        let in_window: Vec<TelemetrySample> = self
            .samples
            .iter()
            .copied()
            .filter(|s| s.elapsed_ms >= timed_start_ms && s.elapsed_ms <= timed_end_ms.saturating_add(15))
            .collect();
        if in_window.is_empty() {
            return self.clone();
        }
        let mut sub = Self::from_samples(in_window, self.peak_ram_mib);
        // Preserve full sample list and total count while reporting windowed CPU/RAM means.
        sub.samples_count = self.samples_count;
        sub.samples = self.samples.clone();
        sub
    }
}

pub struct AsyncProfiler {
    stop_tx: Option<Sender<()>>,
    join_handle: Option<JoinHandle<ProfilerSummary>>,
}

impl AsyncProfiler {
    /// Launches an independent 100 Hz (default 10 ms) sampling profiler thread tracking `target_pid`.
    pub fn start(target_pid: u32, csv_path: PathBuf, interval_ms: u64) -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(8);
        Self::start_with_threads(target_pid, csv_path, interval_ms, default_threads)
    }

    /// Launches an independent 100 Hz (default 10 ms) sampling profiler thread tracking `target_pid`,
    /// normalizing `cpu_util_pct` against `num_threads` allocated worker threads.
    pub fn start_with_threads(
        target_pid: u32,
        csv_path: PathBuf,
        interval_ms: u64,
        num_threads: usize,
    ) -> Self {
        let interval_ms = if interval_ms == 0 {
            DEFAULT_PROFILER_INTERVAL_MS
        } else {
            interval_ms
        };
        let (tx, rx) = channel();
        let handle = spawn(move || {
            // Pin the profiler thread to the last logical processor (`LP_last`) so 100 Hz
            // sampling never preempts benchmark worker threads on cores `0..threads-1`.
            let _ = pin_current_thread_to_last_core();

            // Open the child process handle once for the entire sampling session.
            #[cfg(windows)]
            let process_handle = {
                use windows_sys::Win32::System::Threading::{
                    OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ,
                };
                // SAFETY: Win32 process handle opened for read-only telemetry; closed before thread exit.
                unsafe { OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, target_pid) }
            };
            #[cfg(windows)]
            if process_handle.is_null() {
                return ProfilerSummary::default();
            }

            #[cfg(windows)]
            let mut cpu_tracker =
                ProcessCpuTracker::with_handle(process_handle, target_pid, num_threads);
            #[cfg(not(windows))]
            let mut cpu_tracker = ProcessCpuTracker::new(target_pid, num_threads);

            // Pre-allocate in-memory sample buffer -- zero disk I/O during the timed run!
            let mut samples: Vec<TelemetrySample> =
                Vec::with_capacity(PREALLOCATED_SAMPLE_CAPACITY);
            let mut hw_peak_ram_mib = 0.0f64;

            let start = Instant::now();
            let sleep_dur = Duration::from_millis(interval_ms);

            loop {
                if !matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)) {
                    break;
                }

                let elapsed_ms = start.elapsed().as_millis() as u64;
                #[cfg(windows)]
                // SAFETY: `process_handle` is valid and owned by this thread until after loop exit.
                let snap = unsafe {
                    ProcessMemoryTracker::get_pid_memory_snapshot_with_handle(process_handle)
                };
                #[cfg(not(windows))]
                let snap = ProcessMemoryTracker::get_pid_memory_snapshot(target_pid);

                let cpu_sample = cpu_tracker.sample().unwrap_or_default();

                if let Some(snap) = snap {
                    if snap.working_set_mb > 0.0 || snap.peak_working_set_mb > 0.0 {
                        let sample_peak = snap.peak_working_set_mb.max(snap.working_set_mb);
                        if sample_peak > hw_peak_ram_mib {
                            hw_peak_ram_mib = sample_peak;
                        }
                        samples.push(TelemetrySample {
                            elapsed_ms,
                            ram_mib: snap.working_set_mb,
                            peak_ram_mib: hw_peak_ram_mib,
                            cpu_util_pct: cpu_sample.cpu_util_pct,
                            active_cores: cpu_sample.active_cores,
                        });
                    }
                }

                std::thread::sleep(sleep_dur);
            }

            // Capture one final snapshot before closing the handle so even short (<10ms)
            // worker runs record their hardware PeakWorkingSetSize / VmHWM and cumulative CPU time.
            {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                #[cfg(windows)]
                // SAFETY: `process_handle` is still valid prior to CloseHandle below.
                let final_snap = unsafe {
                    ProcessMemoryTracker::get_pid_memory_snapshot_with_handle(process_handle)
                };
                #[cfg(not(windows))]
                let final_snap = ProcessMemoryTracker::get_pid_memory_snapshot(target_pid);
                let final_cpu = cpu_tracker.sample().unwrap_or_default();
                if let Some(snap) = final_snap {
                    if snap.working_set_mb > 0.0 || snap.peak_working_set_mb > 0.0 {
                        let sample_peak = snap.peak_working_set_mb.max(snap.working_set_mb);
                        if sample_peak > hw_peak_ram_mib {
                            hw_peak_ram_mib = sample_peak;
                        }
                        if samples.is_empty() || final_cpu.cpu_util_pct > 0.0 {
                            samples.push(TelemetrySample {
                                elapsed_ms,
                                ram_mib: if snap.working_set_mb > 0.0 {
                                    snap.working_set_mb
                                } else {
                                    hw_peak_ram_mib
                                },
                                peak_ram_mib: hw_peak_ram_mib,
                                cpu_util_pct: final_cpu.cpu_util_pct,
                                active_cores: final_cpu.active_cores,
                            });
                        }
                    }
                }
            }

            #[cfg(windows)]
            // SAFETY: closes the process handle opened at thread start.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(process_handle);
            }

            // Write CSV to disk ONLY after the timed run has finished.
            if !csv_path.as_os_str().is_empty() {
                if let Ok(f) = File::create(&csv_path) {
                    let mut writer = BufWriter::new(f);
                    let _ = writeln!(
                        writer,
                        "elapsed_ms,ram_mib,peak_ram_mib,cpu_util_pct,active_cores"
                    );
                    for s in &samples {
                        let _ = writeln!(
                            writer,
                            "{},{:.2},{:.2},{:.2},{:.2}",
                            s.elapsed_ms,
                            s.ram_mib,
                            s.peak_ram_mib,
                            s.cpu_util_pct,
                            s.active_cores
                        );
                    }
                    let _ = writer.flush();
                }
            }

            ProfilerSummary::from_samples(samples, hw_peak_ram_mib)
        });

        Self {
            stop_tx: Some(tx),
            join_handle: Some(handle),
        }
    }

    /// Convenience helper to launch a 100 Hz sampler writing to default `llamacpp_ram_timeseries.csv`.
    pub fn start_sampling(target_pid: u32, interval_ms: u64) -> Self {
        Self::start(
            target_pid,
            PathBuf::from("llamacpp_ram_timeseries.csv"),
            interval_ms,
        )
    }

    fn stop_internal(&mut self) -> ProfilerSummary {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            handle.join().unwrap_or_default()
        } else {
            ProfilerSummary::default()
        }
    }

    /// Stops the profiler thread, flushes the buffered CSV to disk, and returns `(peak_ram_mib, samples_count)`.
    pub fn stop(mut self) -> (f64, usize) {
        let summary = self.stop_internal();
        (summary.peak_ram_mib, summary.samples_count)
    }

    /// Stops the profiler thread, flushes the buffered CSV to disk, and returns the full [`ProfilerSummary`].
    pub fn stop_with_summary(mut self) -> ProfilerSummary {
        self.stop_internal()
    }
}

impl Drop for AsyncProfiler {
    fn drop(&mut self) {
        if self.stop_tx.is_some() {
            let _ = self.stop_internal();
        }
    }
}

fn py_string_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Generates a standalone Python matplotlib script inside the log directory.
pub fn generate_python_script(
    output_script_path: &Path,
    geru_csv_name: &str,
    baseline_csv_name: &str,
    model_name: &str,
) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(output_script_path)?);
    let safe_model_name = py_string_escape(model_name);
    let safe_geru_csv = py_string_escape(geru_csv_name);
    let safe_base_csv = py_string_escape(baseline_csv_name);
    write!(
        file,
        r#"# Auto-generated publication-quality 100 Hz telemetry plotter
import os
try:
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError:
    print("Please install pandas and matplotlib: pip install pandas matplotlib")
    exit(1)

model_title = "{}"
dir_path = os.path.dirname(os.path.abspath(__file__))

geru_path = os.path.join(dir_path, "{}")
base_path = os.path.join(dir_path, "{}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), dpi=300, sharex=True)

if os.path.exists(base_path):
    df_base = pd.read_csv(base_path)
    t_base = df_base['elapsed_ms'] / 1000.0
    ax1.plot(t_base, df_base['ram_mib'], label='Baseline Live RAM (MiB)', color='#ef4444', linewidth=2.0)
    ax2.plot(t_base, df_base['cpu_util_pct'], label='Baseline CPU Util (%)', color='#ef4444', linewidth=1.8)

if os.path.exists(geru_path):
    df_geru = pd.read_csv(geru_path)
    t_geru = df_geru['elapsed_ms'] / 1000.0
    ax1.plot(t_geru, df_geru['ram_mib'], label='GERu Live RAM (MiB)', color='#22c55e', linewidth=2.2)
    ax2.plot(t_geru, df_geru['cpu_util_pct'], label='GERu CPU Util (%)', color='#38bdf8', linewidth=2.2)

ax1.set_title(f'100 Hz Physical RAM & CPU Utilization Telemetry\nModel: {{model_title}}', fontsize=12, fontweight='bold')
ax1.set_ylabel('Resident RAM (MiB)', fontsize=10)
ax1.legend(loc='upper right', frameon=True)

ax2.set_xlabel('Elapsed Time (seconds)', fontsize=10)
ax2.set_ylabel('CPU Utilization (%)', fontsize=10)
ax2.legend(loc='upper right', frameon=True)

plt.tight_layout()
out_png = os.path.join(dir_path, "telemetry_comparison.png")
plt.savefig(out_png)
print(f"Saved plot to: {{out_png}}")
"#,
        safe_model_name, safe_geru_csv, safe_base_csv
    )?;
    file.flush()?;
    Ok(())
}

/// Reads a `geru` / `baseline` telemetry CSV (`elapsed_ms,ram_mib,peak_ram_mib,cpu_util_pct,active_cores`).
pub fn read_csv_telemetry(path: &Path) -> Vec<TelemetrySample> {
    let mut samples = Vec::new();
    let Ok(file) = File::open(path) else {
        return samples;
    };
    let reader = BufReader::new(file);
    for (idx, line_res) in reader.lines().enumerate() {
        let Ok(line) = line_res else { continue };
        if idx == 0 {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 5 {
            let elapsed_ms = parts[0].trim().parse::<u64>().unwrap_or(0);
            let ram_mib = parts[1].trim().parse::<f64>().unwrap_or(0.0);
            let peak_ram_mib = parts[2].trim().parse::<f64>().unwrap_or(ram_mib);
            let cpu_util_pct = parts[3].trim().parse::<f64>().unwrap_or(0.0);
            let active_cores = parts[4].trim().parse::<f64>().unwrap_or(0.0);
            samples.push(TelemetrySample {
                elapsed_ms,
                ram_mib,
                peak_ram_mib,
                cpu_util_pct,
                active_cores,
            });
        }
    }
    samples
}
