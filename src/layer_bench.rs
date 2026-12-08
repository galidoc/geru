//! Multi-profile empirical memory-ceiling sweep (`--bench-memory`).
//!
//! Performs one full-auto probe open to inspect per-layer byte sizes and fixed
//! overhead, converts model-scaled layer targets (or explicit MiB/`auto` budgets)
//! into real `--max-ram-mb` (CPU) or `--max-vram-mb` (GPU) ceilings, spawns isolated
//! `--memory-bench-worker` processes monitored by 100 Hz `AsyncProfiler`, and
//! reports both the latency-vs-memory curve and 5 actionable operating profiles.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::budget::{
    budget_mb_for_target_cpu_layers, budget_mb_for_target_gpu_layers, estimate_cpu_fixed_ram_bytes,
    probe_free_ram, LayerMassTable,
};
use crate::engine::{DevicePreference, EngineConfig, GeruEngine};
use crate::geru_env::{format_memory_budget_label, parse_memory_budget_mb_arg};
use crate::memory::{DEFAULT_STREAM_SLOTS, MAX_STREAM_SLOTS};
use crate::profiler::AsyncProfiler;
use crate::telemetry::get_self_memory_snapshot;

const MEMORY_BENCH_RESULT_PREFIX: &str = "MEMORY_BENCH_RESULT:";
const SAFETY_FREE_RAM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Configuration for an isolated `--bench-memory` empirical sweep.
#[derive(Debug, Clone)]
pub struct MemoryBenchConfig {
    pub model_path: PathBuf,
    /// Explicit MiB ceilings (`None` = `auto`), or `None` to auto-generate a model-scaled sweep.
    pub candidate_budgets_mb: Option<Vec<Option<u64>>>,
    /// Optional Host RAM ceiling in MiB forwarded on GPU sweeps (`None` = `auto`).
    pub max_ram_mb: Option<u64>,
    /// Optional GPU VRAM ceiling in MiB (`None` = `auto`).
    pub max_vram_mb: Option<u64>,
    pub allow_shared_vram: bool,
    /// Async ring-buffer lookahead slot count (`2..=MAX_STREAM_SLOTS`).
    pub stream_slots: usize,
    pub tokens: usize,
    pub threads: usize,
    pub warmup: usize,
    pub reps: usize,
    /// Inter-candidate thermal cooldown duration in milliseconds.
    pub cooldown_ms: u64,
    /// Compute device preference (`Auto`, `Gpu`, `Cuda`, `Vulkan`, or `Cpu`).
    pub device: DevicePreference,
    pub gpu_device: Option<String>,
    pub strict_cuda: bool,
    pub fast_per_row: bool,
    pub fast_per_row_smooth_wdown: bool,
    pub no_fast_per_row: bool,
}

impl Default for MemoryBenchConfig {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| {
                let n = n.get();
                if n >= 8 { n / 2 } else { n }
            })
            .unwrap_or(4);
        Self {
            model_path: PathBuf::new(),
            candidate_budgets_mb: None,
            max_ram_mb: None,
            max_vram_mb: None,
            allow_shared_vram: false,
            stream_slots: DEFAULT_STREAM_SLOTS,
            tokens: 512,
            threads: default_threads,
            warmup: 1,
            reps: 5,
            cooldown_ms: 1000,
            device: DevicePreference::Auto,
            gpu_device: None,
            strict_cuda: false,
            fast_per_row: false,
            fast_per_row_smooth_wdown: false,
            no_fast_per_row: false,
        }
    }
}

/// Measured result (or safety/viability skip note) for a single memory-ceiling candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBenchEntry {
    pub flag_name: String,
    pub budget_mb: Option<u64>,
    pub budget_label: String,
    pub mode_label: String,
    pub is_full_resident: bool,
    pub solved_pinned_layers: usize,
    pub solved_stream_slots: usize,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub tok_per_s: f64,
    pub peak_ram_mib: f64,
    pub self_peak_ram_mib: f64,
    #[serde(default)]
    pub peak_vram_mib: f64,
    #[serde(default)]
    pub allocated_vram_mib: f64,
    pub mem_vs_full_mib: Option<f64>,
    pub mem_pct_of_full: Option<f64>,
    pub overhead_vs_full_pct: Option<f64>,
    pub est_resident_mib: f64,
    pub skipped_reason: Option<String>,
}

/// Actionable profile synthesized from the empirical memory sweep curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileRecommendation {
    pub profile: String,
    pub flag_name: String,
    pub budget_mb: Option<u64>,
    pub budget_label: String,
    pub mode_label: String,
    pub solved_pinned_layers: usize,
    pub solved_stream_slots: usize,
    pub is_full_resident: bool,
    pub peak_ram_mib: f64,
    #[serde(default)]
    pub peak_vram_mib: f64,
    #[serde(default)]
    pub allocated_vram_mib: f64,
    pub mean_ms: f64,
    #[serde(default)]
    pub std_ms: f64,
    pub tok_per_s: f64,
    pub overhead_vs_full_pct: Option<f64>,
    pub mem_saved_vs_full_mib: Option<f64>,
    pub rationale: String,
}

/// Full empirical report returned by [`run_memory_bench_sweep`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBenchReport {
    pub model_path: String,
    pub model_size_mib: f64,
    pub num_layers: usize,
    pub is_gpu: bool,
    pub budget_flag: String,
    pub free_ram_mib: f64,
    pub tokens: usize,
    pub threads: usize,
    pub stream_slots: usize,
    pub warmup: usize,
    pub reps: usize,
    pub entries: Vec<MemoryBenchEntry>,
    pub profiles: Vec<ProfileRecommendation>,
}

/// Parses a comma-separated list of memory budgets (`"auto"` or positive integer MiB values),
/// such as `"512,1024,2048,auto"`, into deduplicated `Option<u64>` entries (`None` = `auto`).
pub fn parse_budgets_mb_list_arg(raw: &str) -> Result<Vec<Option<u64>>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_memory_budget_mb_arg(trimmed, "--bench-memory")?;
        if !out.contains(&val) {
            out.push(val);
        }
    }
    if out.is_empty() {
        return Err("memory budget list cannot be empty".to_string());
    }
    Ok(out)
}

/// Formats a `Option<u64>` budget as a CLI flag argument (`"auto"` or `"<mb>"`).
#[inline]
pub fn format_budget_cli_arg(budget_mb: Option<u64>) -> String {
    match budget_mb {
        Some(mb) => mb.to_string(),
        None => "auto".to_string(),
    }
}

/// Generates anchor target layer counts scaled to the model depth, used internally to synthesize
/// concrete MiB budgets via [`budget_mb_for_target_cpu_layers`] / [`budget_mb_for_target_gpu_layers`].
pub fn build_anchor_layer_targets(num_layers: usize) -> Vec<usize> {
    if num_layers == 0 {
        return Vec::new();
    }
    const DEFAULT_ANCHORS: &[usize] = &[1, 2, 4, 6, 8, 12, 16, 24, 32, 48];
    DEFAULT_ANCHORS
        .iter()
        .copied()
        .filter(|&w| w < num_layers)
        .collect()
}

/// Generates candidate MiB ceilings (`Some(mb)` plus trailing `None` for `"auto"`) from measured
/// per-layer byte sizes and fixed overhead.
pub fn build_candidate_budgets_mb(
    num_layers: usize,
    layer_bytes: &[u64],
    fixed_or_non_layer_bytes: u64,
    stream_slots: usize,
    is_gpu: bool,
    allow_interleaved: bool,
    explicit: Option<&[Option<u64>]>,
) -> Vec<Option<u64>> {
    if let Some(custom) = explicit {
        if !custom.is_empty() {
            let mut out = Vec::with_capacity(custom.len());
            for &b in custom {
                if !out.contains(&b) {
                    out.push(b);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    let mut out: Vec<Option<u64>> = Vec::new();
    for target in build_anchor_layer_targets(num_layers) {
        let mb = if is_gpu {
            budget_mb_for_target_gpu_layers(
                layer_bytes,
                fixed_or_non_layer_bytes,
                target,
                stream_slots,
                allow_interleaved,
            )
        } else {
            budget_mb_for_target_cpu_layers(
                layer_bytes,
                fixed_or_non_layer_bytes,
                target,
                stream_slots,
            )
        };
        let cand = Some(mb);
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    if !out.contains(&None) {
        out.push(None);
    }
    out
}

/// Human-readable description of a solved residency plan.
pub fn describe_residency_mode(
    is_full_resident: bool,
    pinned_layers: usize,
    stream_slots: usize,
    num_layers: usize,
    is_gpu: bool,
    pinned_ram_layers: usize,
    nvme_stream_layers: usize,
) -> String {
    if is_full_resident {
        return if is_gpu {
            format!("Full VRAM ({}L)", num_layers)
        } else {
            format!("Full RAM ({}L)", num_layers)
        };
    }
    if stream_slots <= 1 {
        return format!("SingleSlot ({}P+1 sync)", pinned_layers);
    }
    if is_gpu && pinned_ram_layers > 0 {
        return format!(
            "Hybrid ({}V+{}R+{}NVMe, {}S)",
            pinned_layers, pinned_ram_layers, nvme_stream_layers, stream_slots
        );
    }
    format!("RingBuffer ({} pinned + {} async)", pinned_layers, stream_slots)
}

#[derive(Debug, Clone)]
struct WorkerLinePayload {
    budget_mb: Option<u64>,
    is_full_resident: bool,
    pinned_layers: usize,
    stream_slots: usize,
    pinned_ram_layers: usize,
    nvme_stream_layers: usize,
    mean_ms: f64,
    std_ms: f64,
    min_ms: f64,
    max_ms: f64,
    tok_per_s: f64,
    self_peak_ram_mib: f64,
    peak_vram_mib: f64,
    allocated_vram_mib: f64,
    timed_start_ms: u64,
    timed_end_ms: u64,
}

fn format_worker_payload(p: &WorkerLinePayload) -> String {
    format!(
        "{}budget_mb={};is_full={};pinned={};slots={};pinned_ram={};nvme={};mean_ms={:.6};std_ms={:.6};min_ms={:.6};max_ms={:.6};tok_per_s={:.6};self_peak_ram_mib={:.6};peak_vram_mib={:.6};allocated_vram_mib={:.6};timed_start_ms={};timed_end_ms={}",
        MEMORY_BENCH_RESULT_PREFIX,
        format_budget_cli_arg(p.budget_mb),
        if p.is_full_resident { 1 } else { 0 },
        p.pinned_layers,
        p.stream_slots,
        p.pinned_ram_layers,
        p.nvme_stream_layers,
        p.mean_ms,
        p.std_ms,
        p.min_ms,
        p.max_ms,
        p.tok_per_s,
        p.self_peak_ram_mib,
        p.peak_vram_mib,
        p.allocated_vram_mib,
        p.timed_start_ms,
        p.timed_end_ms,
    )
}

fn parse_worker_payload(stdout: &str) -> Result<WorkerLinePayload, String> {
    let line = stdout
        .lines()
        .rev()
        .find_map(|l| l.trim().strip_prefix(MEMORY_BENCH_RESULT_PREFIX))
        .ok_or_else(|| "missing MEMORY_BENCH_RESULT line in worker stdout".to_string())?;

    let mut budget_mb: Option<Option<u64>> = None;
    let mut is_full_resident = false;
    let mut pinned_layers = 0usize;
    let mut stream_slots = 0usize;
    let mut pinned_ram_layers = 0usize;
    let mut nvme_stream_layers = 0usize;
    let mut mean_ms = None;
    let mut std_ms = None;
    let mut min_ms = None;
    let mut max_ms = None;
    let mut tok_per_s = None;
    let mut self_peak_ram_mib = None;
    let mut peak_vram_mib = 0.0f64;
    let mut allocated_vram_mib = 0.0f64;
    let mut timed_start_ms = None;
    let mut timed_end_ms = None;

    for pair in line.split(';') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        let val = v.trim();
        match k.trim() {
            "budget_mb" => {
                budget_mb = Some(parse_memory_budget_mb_arg(val, "budget_mb")?);
            }
            "is_full" => is_full_resident = val == "1" || val.eq_ignore_ascii_case("true"),
            "pinned" => pinned_layers = val.parse::<usize>().unwrap_or(0),
            "slots" => stream_slots = val.parse::<usize>().unwrap_or(0),
            "pinned_ram" => pinned_ram_layers = val.parse::<usize>().unwrap_or(0),
            "nvme" => nvme_stream_layers = val.parse::<usize>().unwrap_or(0),
            "mean_ms" => mean_ms = val.parse::<f64>().ok(),
            "std_ms" => std_ms = val.parse::<f64>().ok(),
            "min_ms" => min_ms = val.parse::<f64>().ok(),
            "max_ms" => max_ms = val.parse::<f64>().ok(),
            "tok_per_s" => tok_per_s = val.parse::<f64>().ok(),
            "self_peak_ram_mib" => self_peak_ram_mib = val.parse::<f64>().ok(),
            "peak_vram_mib" => peak_vram_mib = val.parse::<f64>().unwrap_or(0.0),
            "allocated_vram_mib" => allocated_vram_mib = val.parse::<f64>().unwrap_or(0.0),
            "timed_start_ms" => timed_start_ms = val.parse::<u64>().ok(),
            "timed_end_ms" => timed_end_ms = val.parse::<u64>().ok(),
            _ => {}
        }
    }

    Ok(WorkerLinePayload {
        budget_mb: budget_mb.ok_or("missing budget_mb in worker output")?,
        is_full_resident,
        pinned_layers,
        stream_slots,
        pinned_ram_layers,
        nvme_stream_layers,
        mean_ms: mean_ms.ok_or("missing mean_ms in worker output")?,
        std_ms: std_ms.ok_or("missing std_ms in worker output")?,
        min_ms: min_ms.ok_or("missing min_ms in worker output")?,
        max_ms: max_ms.ok_or("missing max_ms in worker output")?,
        tok_per_s: tok_per_s.ok_or("missing tok_per_s in worker output")?,
        self_peak_ram_mib: self_peak_ram_mib.ok_or("missing self_peak_ram_mib in worker output")?,
        peak_vram_mib,
        allocated_vram_mib,
        timed_start_ms: timed_start_ms.ok_or("missing timed_start_ms in worker output")?,
        timed_end_ms: timed_end_ms.ok_or("missing timed_end_ms in worker output")?,
    })
}

fn spawn_and_measure_worker(
    exe: &Path,
    config: &MemoryBenchConfig,
    is_gpu: bool,
    budget_mb: Option<u64>,
) -> Result<(WorkerLinePayload, f64), String> {
    let slots = config.stream_slots.clamp(2, MAX_STREAM_SLOTS);
    let tag = format_budget_cli_arg(budget_mb);

    let mut cmd = Command::new(exe);
    cmd.env_remove("GERU_MAX_RAM_MB")
        .env_remove("GERU_MAX_VRAM_MB")
        .env_remove("GERU_STREAM_SLOTS")
        .arg("--memory-bench-worker")
        .arg("--model")
        .arg(&config.model_path)
        .arg("--stream-slots")
        .arg(slots.to_string())
        .arg("--tokens")
        .arg(config.tokens.to_string())
        .arg("--threads")
        .arg(config.threads.to_string())
        .arg("--warmup")
        .arg(config.warmup.to_string())
        .arg("--reps")
        .arg(config.reps.to_string())
        .arg("--device")
        .arg(config.device.as_str());

    if is_gpu {
        cmd.arg("--max-vram-mb").arg(&tag);
        if let Some(ram_mb) = config.max_ram_mb {
            cmd.arg("--max-ram-mb").arg(ram_mb.to_string());
        }
    } else {
        cmd.arg("--max-ram-mb").arg(&tag);
    }
    if config.allow_shared_vram {
        cmd.arg("--allow-shared-vram");
    }
    if let Some(ref gd) = config.gpu_device {
        cmd.arg("--gpu-device").arg(gd);
    }
    if config.strict_cuda {
        cmd.arg("--strict-cuda");
    }
    if config.fast_per_row {
        cmd.arg("--fast-per-row");
    }
    if config.fast_per_row_smooth_wdown {
        cmd.arg("--fast-per-row-smooth-wdown");
    }
    if config.no_fast_per_row {
        cmd.arg("--no-fast-per-row");
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let child = cmd.spawn().map_err(|e| {
        format!(
            "failed to spawn memory-bench worker for {}={}: {}",
            if is_gpu { "--max-vram-mb" } else { "--max-ram-mb" },
            tag,
            e
        )
    })?;
    let profiler = AsyncProfiler::start_with_threads(
        child.id(),
        std::path::PathBuf::new(),
        10,
        config.threads,
    );
    let output = child.wait_with_output().map_err(|e| {
        format!(
            "failed waiting on memory-bench worker ({}={}): {}",
            if is_gpu { "--max-vram-mb" } else { "--max-ram-mb" },
            tag,
            e
        )
    });
    let summary = profiler.stop_with_summary();

    let output = output?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!(
            "worker ({}={}) exited with {:?}: {}",
            if is_gpu { "--max-vram-mb" } else { "--max-ram-mb" },
            tag,
            output.status.code(),
            stderr.trim()
        ));
    }

    let payload = parse_worker_payload(&stdout)?;
    let windowed = summary.windowed(payload.timed_start_ms, payload.timed_end_ms);
    let prof_peak_mib = if windowed.samples_count > 0 {
        windowed.peak_ram_mib.max(summary.peak_ram_mib)
    } else {
        summary.peak_ram_mib
    };
    let peak_ram_mib = prof_peak_mib.max(payload.self_peak_ram_mib);
    Ok((payload, peak_ram_mib))
}

struct ProbeTopology {
    num_layers: usize,
    is_gpu: bool,
    layer_bytes: Vec<u64>,
    fixed_or_non_layer_bytes: u64,
    allow_interleaved: bool,
    full_resident_est_bytes: u64,
}

fn probe_model_topology(config: &MemoryBenchConfig, slots: usize) -> Result<ProbeTopology, String> {
    let probe_cfg = EngineConfig {
        num_threads: config.threads,
        max_vram_mb: None,
        max_ram_mb: None,
        allow_shared_vram: config.allow_shared_vram,
        stream_slots: Some(slots),
        device: config.device,
        gpu_device: config.gpu_device.clone(),
        strict_cuda: config.strict_cuda,
        fast_per_row: config.fast_per_row,
        fast_per_row_smooth_wdown: config.fast_per_row_smooth_wdown,
        no_fast_per_row: config.no_fast_per_row,
        ..Default::default()
    };
    let mut engine = GeruEngine::open(&config.model_path, probe_cfg)
        .map_err(|e| format!("probe open failed: {}", e))?;
    let num_layers = engine.model.layers.len();

    if let Some(gpu_stats) = engine.gpu_memory_stats() {
        let gpu = engine.gpu.as_ref().expect("gpu present with gpu_memory_stats");
        let layer_bytes = gpu.layer_aligned_bytes();
        let allow_interleaved = gpu.allow_interleaved();
        let non_layer = gpu_stats.non_layer_vram_bytes;
        let total_layer: u64 = layer_bytes.iter().copied().sum();
        Ok(ProbeTopology {
            num_layers,
            is_gpu: true,
            layer_bytes,
            fixed_or_non_layer_bytes: non_layer,
            allow_interleaved,
            full_resident_est_bytes: non_layer.saturating_add(total_layer),
        })
    } else {
        let layer_bytes: Vec<u64> = engine
            .model
            .layers
            .iter()
            .map(|l| {
                engine
                    .requant_cache
                    .as_ref()
                    .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                    .unwrap_or(l.total_bytes as u64)
            })
            .collect();
        let plan = engine.cpu_residency_plan().cloned();
        let fixed_overhead = plan.as_ref().map(|p| p.fixed_overhead_bytes).unwrap_or_else(|| {
            let table = LayerMassTable::build(&engine.model.layers);
            estimate_cpu_fixed_ram_bytes(32 * 1024 * 1024, 4 * 1024 * 1024, table.model_bytes.min(16 * 1024 * 1024))
        });
        let full_resident_est_bytes = plan
            .as_ref()
            .map(|p| p.full_resident_bytes)
            .unwrap_or_else(|| fixed_overhead.saturating_add(layer_bytes.iter().sum::<u64>()));
        Ok(ProbeTopology {
            num_layers,
            is_gpu: false,
            layer_bytes,
            fixed_or_non_layer_bytes: fixed_overhead,
            allow_interleaved: false,
            full_resident_est_bytes,
        })
    }
}

/// Runs the isolated calibration sweep across hardware-safe `--max-ram-mb` / `--max-vram-mb`
/// ceilings and produces a multi-profile report.
pub fn run_memory_bench_sweep(config: &MemoryBenchConfig) -> Result<MemoryBenchReport, String> {
    let rel_model = crate::fs_util::display_repo_relative(&config.model_path);
    if !config.model_path.exists() {
        return Err(format!("model file does not exist: {}", rel_model));
    }
    let slots = config.stream_slots.clamp(2, MAX_STREAM_SLOTS);
    let file_size_bytes = std::fs::metadata(&config.model_path)
        .map_err(|e| format!("stat {} failed: {}", rel_model, e))?
        .len();

    let topo = probe_model_topology(config, slots)?;
    let num_layers = topo.num_layers;
    let is_gpu = topo.is_gpu;
    let budget_flag = if is_gpu { "--max-vram-mb" } else { "--max-ram-mb" };

    let free_ram_bytes = probe_free_ram();
    let free_ram_mib = free_ram_bytes as f64 / (1024.0 * 1024.0);
    let candidates = build_candidate_budgets_mb(
        num_layers,
        &topo.layer_bytes,
        topo.fixed_or_non_layer_bytes,
        slots,
        is_gpu,
        topo.allow_interleaved,
        config.candidate_budgets_mb.as_deref(),
    );
    let exe = std::env::current_exe()
        .map_err(|e| format!("unable to locate current executable: {}", e))?;

    println!(
        "\n=========================================================================================="
    );
    println!("   GERu HARDWARE MEMORY-CEILING CALIBRATION (--bench-memory)");
    println!("   Model         : {}", rel_model);
    println!(
        "   Architecture  : {} layers | Model Size: {:.1} MiB | Target: {} | Free RAM: {:.1} MiB",
        num_layers,
        file_size_bytes as f64 / (1024.0 * 1024.0),
        if is_gpu { "GPU VRAM" } else { "CPU Host RAM" },
        free_ram_mib
    );
    println!(
        "   Workload      : tokens={} | threads={} | stream_slots={} | warmup={} | reps={} | cooldown={}ms",
        config.tokens, config.threads, slots, config.warmup, config.reps, config.cooldown_ms
    );
    println!(
        "   Candidates    : [{}]",
        candidates
            .iter()
            .map(|&b| format_memory_budget_label(b))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "=========================================================================================="
    );

    let mut entries = Vec::with_capacity(candidates.len());
    for (idx, &budget_mb) in candidates.iter().enumerate() {
        let label = format_memory_budget_label(budget_mb);
        let est_bytes = match budget_mb {
            Some(mb) => mb.saturating_mul(1024 * 1024),
            None => topo.full_resident_est_bytes,
        };
        let est_mib = est_bytes as f64 / (1024.0 * 1024.0);

        if !is_gpu
            && free_ram_bytes > 0
            && budget_mb.is_some()
            && est_bytes.saturating_add(SAFETY_FREE_RAM_HEADROOM_BYTES) > free_ram_bytes
        {
            let msg = format!(
                "budget {:.0} MiB + 512 MiB headroom > free {:.0} MiB",
                est_mib, free_ram_mib
            );
            println!(
                "  [{}/{}] {}={} -> SKIPPED ({})",
                idx + 1,
                candidates.len(),
                budget_flag,
                format_budget_cli_arg(budget_mb),
                msg
            );
            entries.push(MemoryBenchEntry {
                flag_name: budget_flag.to_string(),
                budget_mb,
                budget_label: label,
                mode_label: "Skipped (Host RAM)".to_string(),
                is_full_resident: false,
                solved_pinned_layers: 0,
                solved_stream_slots: 0,
                mean_ms: 0.0,
                std_ms: 0.0,
                min_ms: 0.0,
                max_ms: 0.0,
                tok_per_s: 0.0,
                peak_ram_mib: 0.0,
                self_peak_ram_mib: 0.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: est_mib,
                skipped_reason: Some(msg),
            });
            continue;
        }

        print!(
            "  [{}/{}] {}={:<8} ... ",
            idx + 1,
            candidates.len(),
            budget_flag,
            format_budget_cli_arg(budget_mb),
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());

        match spawn_and_measure_worker(&exe, config, is_gpu, budget_mb) {
            Ok((payload, peak_ram_mib)) => {
                let mode_label = describe_residency_mode(
                    payload.is_full_resident,
                    payload.pinned_layers,
                    payload.stream_slots,
                    num_layers,
                    is_gpu,
                    payload.pinned_ram_layers,
                    payload.nvme_stream_layers,
                );
                if payload.peak_vram_mib > 0.0 || payload.allocated_vram_mib > 0.0 {
                    println!(
                        "[{}] {:.2} ± {:.2} ms | {:.1} tok/s | Peak RAM {:.1} MiB | Peak VRAM {:.1} MiB (Alloc {:.1} MiB)",
                        mode_label,
                        payload.mean_ms,
                        payload.std_ms,
                        payload.tok_per_s,
                        peak_ram_mib,
                        payload.peak_vram_mib,
                        payload.allocated_vram_mib
                    );
                } else {
                    println!(
                        "[{}] {:.2} ± {:.2} ms | {:.1} tok/s | Peak RAM {:.1} MiB",
                        mode_label, payload.mean_ms, payload.std_ms, payload.tok_per_s, peak_ram_mib
                    );
                }
                entries.push(MemoryBenchEntry {
                    flag_name: budget_flag.to_string(),
                    budget_mb,
                    budget_label: label,
                    mode_label,
                    is_full_resident: payload.is_full_resident,
                    solved_pinned_layers: payload.pinned_layers,
                    solved_stream_slots: payload.stream_slots,
                    mean_ms: payload.mean_ms,
                    std_ms: payload.std_ms,
                    min_ms: payload.min_ms,
                    max_ms: payload.max_ms,
                    tok_per_s: payload.tok_per_s,
                    peak_ram_mib,
                    self_peak_ram_mib: payload.self_peak_ram_mib,
                    peak_vram_mib: payload.peak_vram_mib,
                    allocated_vram_mib: payload.allocated_vram_mib,
                    mem_vs_full_mib: None,
                    mem_pct_of_full: None,
                    overhead_vs_full_pct: None,
                    est_resident_mib: est_mib,
                    skipped_reason: None,
                });
            }
            Err(err) => {
                println!("SKIPPED ({})", err);
                entries.push(MemoryBenchEntry {
                    flag_name: budget_flag.to_string(),
                    budget_mb,
                    budget_label: label,
                    mode_label: "Rejected".to_string(),
                    is_full_resident: false,
                    solved_pinned_layers: 0,
                    solved_stream_slots: 0,
                    mean_ms: 0.0,
                    std_ms: 0.0,
                    min_ms: 0.0,
                    max_ms: 0.0,
                    tok_per_s: 0.0,
                    peak_ram_mib: 0.0,
                    self_peak_ram_mib: 0.0,
                    peak_vram_mib: 0.0,
                    allocated_vram_mib: 0.0,
                    mem_vs_full_mib: None,
                    mem_pct_of_full: None,
                    overhead_vs_full_pct: None,
                    est_resident_mib: est_mib,
                    skipped_reason: Some(err),
                });
            }
        }

        if idx + 1 < candidates.len() && config.cooldown_ms > 0 {
            std::thread::sleep(Duration::from_millis(config.cooldown_ms));
        }
    }

    finalize_memory_bench_analysis(&mut entries);
    let profiles = build_profile_recommendations(&entries, slots);

    Ok(MemoryBenchReport {
        model_path: rel_model,
        model_size_mib: file_size_bytes as f64 / (1024.0 * 1024.0),
        num_layers,
        is_gpu,
        budget_flag: budget_flag.to_string(),
        free_ram_mib,
        tokens: config.tokens,
        threads: config.threads,
        stream_slots: slots,
        warmup: config.warmup,
        reps: config.reps,
        entries,
        profiles,
    })
}

fn entry_primary_mem_mib(e: &MemoryBenchEntry, is_gpu: bool) -> f64 {
    if is_gpu {
        if e.allocated_vram_mib > 0.0 {
            e.allocated_vram_mib
        } else {
            e.peak_vram_mib
        }
    } else {
        e.peak_ram_mib
    }
}

fn find_baseline_index(entries: &[MemoryBenchEntry]) -> Option<usize> {
    if let Some(pos) = entries
        .iter()
        .position(|e| e.skipped_reason.is_none() && e.is_full_resident && e.budget_mb.is_none())
    {
        return Some(pos);
    }
    if let Some(pos) = entries
        .iter()
        .position(|e| e.skipped_reason.is_none() && e.is_full_resident)
    {
        return Some(pos);
    }
    if let Some(pos) = entries
        .iter()
        .position(|e| e.skipped_reason.is_none() && e.budget_mb.is_none())
    {
        return Some(pos);
    }
    entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.skipped_reason.is_none())
        .max_by_key(|(_, e)| e.budget_mb.unwrap_or(u64::MAX))
        .map(|(idx, _)| idx)
}

pub fn finalize_memory_bench_analysis(entries: &mut [MemoryBenchEntry]) {
    let Some(base_idx) = find_baseline_index(entries) else {
        return;
    };
    let is_gpu = entries
        .iter()
        .any(|e| e.skipped_reason.is_none() && (e.allocated_vram_mib > 0.0 || e.peak_vram_mib > 0.0));
    let base_ms = entries[base_idx].mean_ms.max(1e-9);
    let base_mem = entry_primary_mem_mib(&entries[base_idx], is_gpu).max(1e-9);

    for e in entries.iter_mut() {
        if e.skipped_reason.is_some() {
            continue;
        }
        let m = entry_primary_mem_mib(e, is_gpu);
        e.mem_vs_full_mib = Some(m - base_mem);
        e.mem_pct_of_full = Some((m / base_mem) * 100.0);
        e.overhead_vs_full_pct = Some(((e.mean_ms - base_ms) / base_ms) * 100.0);
    }
}

/// Derives 5 operating profile recommendations (`Minimum RAM`/`Minimum VRAM Floor`,
/// `Async Low-RAM`/`Async Low-VRAM`, `Balanced Sweet-Spot <=5%`, `Near-Peak <=1.5%`,
/// and `Maximum Speed`) from measured sweep entries.
pub fn build_profile_recommendations(
    entries: &[MemoryBenchEntry],
    stream_slots: usize,
) -> Vec<ProfileRecommendation> {
    let valid: Vec<&MemoryBenchEntry> = entries
        .iter()
        .filter(|e| e.skipped_reason.is_none() && e.mean_ms > 0.0)
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }

    let is_gpu = valid
        .iter()
        .any(|e| e.allocated_vram_mib > 0.0 || e.peak_vram_mib > 0.0);

    let base = find_baseline_index(entries)
        .map(|i| &entries[i])
        .unwrap_or(valid[0]);
    let base_ms = base.mean_ms.max(1e-9);
    let base_mem = entry_primary_mem_mib(base, is_gpu);

    let make_rec = |profile: &str, e: &MemoryBenchEntry, rationale: String| ProfileRecommendation {
        profile: profile.to_string(),
        flag_name: e.flag_name.clone(),
        budget_mb: e.budget_mb,
        budget_label: e.budget_label.clone(),
        mode_label: e.mode_label.clone(),
        solved_pinned_layers: e.solved_pinned_layers,
        solved_stream_slots: e.solved_stream_slots,
        is_full_resident: e.is_full_resident,
        peak_ram_mib: e.peak_ram_mib,
        peak_vram_mib: e.peak_vram_mib,
        allocated_vram_mib: e.allocated_vram_mib,
        mean_ms: e.mean_ms,
        std_ms: e.std_ms,
        tok_per_s: e.tok_per_s,
        overhead_vs_full_pct: e.overhead_vs_full_pct,
        mem_saved_vs_full_mib: Some((base_mem - entry_primary_mem_mib(e, is_gpu)).max(0.0)),
        rationale,
    };

    let mut profiles = Vec::with_capacity(5);

    // 1. Minimum RAM/VRAM Floor: lowest primary working memory (VRAM on GPU, host RAM on CPU).
    if let Some(min_mem) = valid.iter().copied().min_by(|a, b| {
        entry_primary_mem_mib(a, is_gpu)
            .total_cmp(&entry_primary_mem_mib(b, is_gpu))
            .then_with(|| a.mean_ms.total_cmp(&b.mean_ms))
    }) {
        let (title, rationale) = if is_gpu {
            (
                "Minimum VRAM Floor",
                "Lowest observed engine VRAM footprint across tested --max-vram-mb ceilings.",
            )
        } else {
            (
                "Minimum RAM Floor",
                "Lowest observed physical working set across tested --max-ram-mb ceilings.",
            )
        };
        profiles.push(make_rec(title, min_mem, rationale.to_string()));
    }

    // 2. Async Low-RAM/VRAM: smallest RingBuffered configuration (not full-resident, >=2 async slots).
    let slots = stream_slots.clamp(2, MAX_STREAM_SLOTS);
    let async_low = valid
        .iter()
        .copied()
        .filter(|e| !e.is_full_resident && e.solved_stream_slots >= slots)
        .min_by(|a, b| entry_primary_mem_mib(a, is_gpu).total_cmp(&entry_primary_mem_mib(b, is_gpu)))
        .or_else(|| {
            valid
                .iter()
                .copied()
                .filter(|e| !e.is_full_resident && e.solved_stream_slots >= 2)
                .min_by(|a, b| {
                    entry_primary_mem_mib(a, is_gpu).total_cmp(&entry_primary_mem_mib(b, is_gpu))
                })
        });
    if let Some(alow) = async_low {
        profiles.push(make_rec(
            if is_gpu { "Async Low-VRAM" } else { "Async Low-RAM" },
            alow,
            format!(
                "Smallest memory ceiling engaging non-blocking {}-slot ring-buffer lookahead.",
                alow.solved_stream_slots
            ),
        ));
    }

    // 3. Balanced Sweet-Spot (<= 5% latency overhead vs full-resident baseline).
    let streaming_only: Vec<&MemoryBenchEntry> = valid
        .iter()
        .copied()
        .filter(|e| !e.is_full_resident)
        .collect();
    if let Some(bal) = streaming_only
        .iter()
        .copied()
        .filter(|e| e.mean_ms <= base_ms * 1.05)
        .min_by(|a, b| {
            entry_primary_mem_mib(a, is_gpu)
                .total_cmp(&entry_primary_mem_mib(b, is_gpu))
                .then_with(|| a.mean_ms.total_cmp(&b.mean_ms))
        })
    {
        profiles.push(make_rec(
            "Balanced Sweet-Spot (<=5%)",
            bal,
            if is_gpu {
                "Best GPU VRAM reduction while keeping latency within 5% of full-resident speed."
            } else {
                "Best RAM reduction while keeping latency within ~5% of full in-RAM ceiling."
            }
            .to_string(),
        ));
    }

    // 4. Near-Peak Performance (<= 1.5% latency overhead vs full-resident baseline).
    if let Some(near_peak) = streaming_only
        .iter()
        .copied()
        .filter(|e| e.mean_ms <= base_ms * 1.015)
        .min_by(|a, b| {
            entry_primary_mem_mib(a, is_gpu)
                .total_cmp(&entry_primary_mem_mib(b, is_gpu))
                .then_with(|| a.mean_ms.total_cmp(&b.mean_ms))
        })
    {
        profiles.push(make_rec(
            "Near-Peak Performance (<=1.5%)",
            near_peak,
            "Within 1.5% of peak throughput with bounded working-set eviction.".to_string(),
        ));
    }

    // 5. Maximum Speed: lowest mean latency overall.
    if let Some(max_spd) = valid
        .iter()
        .copied()
        .min_by(|a, b| a.mean_ms.total_cmp(&b.mean_ms))
    {
        profiles.push(make_rec(
            "Maximum Speed",
            max_spd,
            if is_gpu {
                "Fastest measured configuration (full GPU VRAM layer residency)."
            } else {
                "Fastest measured configuration (full in-RAM residency)."
            }
            .to_string(),
        ));
    }

    profiles
}

/// Executes an isolated child calibration pass (`--memory-bench-worker`).
pub fn run_memory_bench_worker(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut max_ram_mb: Option<u64> = None;
    let mut max_vram_mb: Option<u64> = None;
    let mut allow_shared_vram = false;
    let mut stream_slots: usize = DEFAULT_STREAM_SLOTS;
    let mut tokens: usize = 512;
    let mut threads: usize = 8;
    let mut warmup: usize = 1;
    let mut reps: usize = 5;
    let mut device = DevicePreference::Auto;
    let mut gpu_device: Option<String> = None;
    let mut strict_cuda = false;
    let mut fast_per_row = false;
    let mut fast_per_row_smooth_wdown = false;
    let mut no_fast_per_row = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--max-ram-mb" if i + 1 < args.len() => {
                max_ram_mb = parse_memory_budget_mb_arg(&args[i + 1], "--max-ram-mb")?;
                i += 1;
            }
            "--max-vram-mb" if i + 1 < args.len() => {
                max_vram_mb = parse_memory_budget_mb_arg(&args[i + 1], "--max-vram-mb")?;
                i += 1;
            }
            "--allow-shared-vram" => {
                allow_shared_vram = true;
            }
            "--stream-slots" if i + 1 < args.len() => {
                stream_slots = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --stream-slots '{}'", args[i + 1]))?
                    .clamp(2, MAX_STREAM_SLOTS);
                i += 1;
            }
            "--tokens" | "-p" if i + 1 < args.len() => {
                tokens = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --tokens '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--threads" | "-t" if i + 1 < args.len() => {
                threads = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--warmup" if i + 1 < args.len() => {
                warmup = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup '{}'", args[i + 1]))?;
                i += 1;
            }
            "--reps" | "-r" if i + 1 < args.len() => {
                reps = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --reps '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--device" if i + 1 < args.len() => {
                device = DevicePreference::parse(&args[i + 1])?;
                i += 1;
            }
            "--gpu-device" if i + 1 < args.len() => {
                crate::types::GpuDeviceSelector::parse(&args[i + 1])?;
                gpu_device = Some(args[i + 1].clone());
                i += 1;
            }
            "--strict-cuda" => {
                strict_cuda = true;
            }
            "--fast-per-row" => {
                fast_per_row = true;
            }
            "--fast-per-row-smooth-wdown" => {
                fast_per_row = true;
                fast_per_row_smooth_wdown = true;
            }
            "--no-fast-per-row" => {
                no_fast_per_row = true;
            }
            _ => {}
        }
        i += 1;
    }

    if no_fast_per_row && (fast_per_row || fast_per_row_smooth_wdown) {
        return Err(
            "Flag conflict: --no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown."
                .to_string(),
        );
    }

    let model_path = model_path.ok_or("--memory-bench-worker requires --model <path>")?;
    let worker_start = Instant::now();

    let cfg = EngineConfig {
        num_threads: threads,
        max_vram_mb,
        max_ram_mb,
        allow_shared_vram,
        stream_slots: Some(stream_slots),
        device,
        gpu_device,
        strict_cuda,
        fast_per_row,
        fast_per_row_smooth_wdown,
        no_fast_per_row,
        ..Default::default()
    };
    let mut engine = GeruEngine::open(&model_path, cfg)
        .map_err(|e| format!("GeruEngine::open failed: {}", e))?;

    let vocab_len = engine.tokenizer.id_to_token.len().max(1000);
    let token_ids: Vec<u32> = (0..tokens)
        .map(|idx| ((idx * 17 + 101) % vocab_len) as u32)
        .collect();

    for _ in 0..warmup {
        let (emb, _) = engine
            .embed_tokens(&token_ids, false)
            .map_err(|e| format!("warmup embed_tokens failed: {:?}", e))?;
        if !emb.fp32.iter().all(|v| v.is_finite()) {
            return Err("non-finite warmup embedding".to_string());
        }
    }

    let timed_start_ms = worker_start.elapsed().as_millis() as u64;
    let mut latencies_ms = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        let (emb, _, _) = engine
            .embed_tokens_with_profile(&token_ids, false)
            .map_err(|e| format!("timed embed_tokens failed: {:?}", e))?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !emb.fp32.iter().all(|v| v.is_finite()) {
            return Err("non-finite timed embedding".to_string());
        }
        latencies_ms.push(dt_ms);
    }
    let timed_end_ms = worker_start.elapsed().as_millis() as u64;

    let n = latencies_ms.len().max(1) as f64;
    let mean_ms = latencies_ms.iter().sum::<f64>() / n;
    let var_ms = if latencies_ms.len() > 1 {
        latencies_ms
            .iter()
            .map(|x| {
                let d = x - mean_ms;
                d * d
            })
            .sum::<f64>()
            / ((latencies_ms.len() - 1) as f64)
    } else {
        0.0
    };
    let std_ms = var_ms.sqrt();
    let min_ms = latencies_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = latencies_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let tok_per_s = if mean_ms > 0.0 {
        (tokens as f64) / (mean_ms / 1000.0)
    } else {
        0.0
    };
    let snap = get_self_memory_snapshot();
    let self_peak_ram_mib = snap.peak_working_set_mb.max(snap.working_set_mb);
    let gpu_mem = engine.gpu_memory_stats();
    let peak_vram_mib = gpu_mem.as_ref().map_or(0.0, |m| m.peak_vram_mib);
    let allocated_vram_mib = gpu_mem
        .as_ref()
        .map_or(0.0, |m| m.allocated_vram_bytes as f64 / (1024.0 * 1024.0));

    let (
        budget_mb,
        is_full_resident,
        pinned_layers,
        solved_slots,
        pinned_ram_layers,
        nvme_stream_layers,
    ) = if let Some(ref gm) = gpu_mem {
        (
            max_vram_mb,
            gm.is_resident,
            gm.pinned_layer_count,
            gm.stream_slot_count,
            gm.pinned_ram_layer_count,
            gm.nvme_stream_layer_count,
        )
    } else if let Some(plan) = engine.cpu_residency_plan() {
        (
            max_ram_mb,
            plan.is_full_resident,
            plan.pinned_layers,
            plan.stream_slots,
            0,
            0,
        )
    } else {
        (max_ram_mb, true, engine.model.layers.len(), 0, 0, 0)
    };

    let line = format_worker_payload(&WorkerLinePayload {
        budget_mb,
        is_full_resident,
        pinned_layers,
        stream_slots: solved_slots,
        pinned_ram_layers,
        nvme_stream_layers,
        mean_ms,
        std_ms,
        min_ms,
        max_ms,
        tok_per_s,
        self_peak_ram_mib,
        peak_vram_mib,
        allocated_vram_mib,
        timed_start_ms,
        timed_end_ms,
    });
    println!("{}", line);
    Ok(())
}

/// Formats the empirical `--bench-memory` sweep as an ASCII terminal table + 5-profile summary.
pub fn format_console_report(report: &MemoryBenchReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "\n=========================================================================================="
    );
    let _ = writeln!(s, "   MEMORY RESIDENCY SWEEP SPECTRUM (--bench-memory)");
    let _ = writeln!(
        s,
        "   Model: {} ({} layers, {:.1} MiB) | flag={}, tok={}, threads={}, stream_slots={}",
        geru_format::sanitize_for_terminal(&report.model_path),
        report.num_layers,
        report.model_size_mib,
        report.budget_flag,
        report.tokens,
        report.threads,
        report.stream_slots
    );
    let _ = writeln!(
        s,
        "------------------------------------------------------------------------------------------"
    );
    let _ = writeln!(
        s,
        "  {:<10} | {:<31} | {:>15} | {:>9} | {:>10} | {:>10} | {:>10} | {:>11} | {:>9}",
        "Budget", "Solved Residency", "Mean +/- SD", "tok/s", "Peak RAM", "Peak VRAM", "Alloc VRAM", "Mem vs Full", "Speed Δ"
    );
    let _ = writeln!(
        s,
        "  {:-<10}-+-{:-<31}-+-{:-<15}-+-{:-<9}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<11}-+-{:-<9}",
        "", "", "", "", "", "", "", "", ""
    );

    for e in &report.entries {
        if let Some(ref reason) = e.skipped_reason {
            let _ = writeln!(
                s,
                "  {:<10} | {:<31} | SKIPPED: {}",
                e.budget_label,
                e.mode_label,
                geru_format::sanitize_for_terminal(reason)
            );
            continue;
        }
        let lat_str = format!("{:.2} +/- {:.2}ms", e.mean_ms, e.std_ms);
        let ram_str = format!("{:.1} MiB", e.peak_ram_mib);
        let pvram_str = if e.peak_vram_mib > 0.0 {
            format!("{:.1} MiB", e.peak_vram_mib)
        } else {
            "-".to_string()
        };
        let avram_str = if e.allocated_vram_mib > 0.0 {
            format!("{:.1} MiB", e.allocated_vram_mib)
        } else {
            "-".to_string()
        };
        let mem_delta_str = match (e.mem_vs_full_mib, e.mem_pct_of_full) {
            (Some(d), Some(_)) => {
                if d.abs() < 0.05 {
                    "baseline".to_string()
                } else {
                    format!("{:+.1} MiB", d)
                }
            }
            _ => "-".to_string(),
        };
        let spd_delta_str = match e.overhead_vs_full_pct {
            Some(pct) => {
                if pct.abs() < 0.05 {
                    "baseline".to_string()
                } else {
                    format!("{:+.1}%", pct)
                }
            }
            None => "-".to_string(),
        };
        let _ = writeln!(
            s,
            "  {:<10} | {:<31} | {:>15} | {:>9.1} | {:>10} | {:>10} | {:>10} | {:>11} | {:>9}",
            e.budget_label, e.mode_label, lat_str, e.tok_per_s, ram_str, pvram_str, avram_str, mem_delta_str, spd_delta_str
        );
    }

    if !report.profiles.is_empty() {
        let _ = writeln!(
            s,
            "\n------------------------------------------------------------------------------------------"
        );
        let _ = writeln!(s, "   OPERATING PROFILE RECOMMENDATIONS");
        let _ = writeln!(
            s,
            "------------------------------------------------------------------------------------------"
        );
        let is_gpu_rec = report
            .profiles
            .iter()
            .any(|p| p.allocated_vram_mib > 0.0 || p.peak_vram_mib > 0.0);
        for p in &report.profiles {
            let ov = p
                .overhead_vs_full_pct
                .map(|v| format!("{:+.1}%", v))
                .unwrap_or_else(|| "-".to_string());
            let saved = p
                .mem_saved_vs_full_mib
                .map(|v| {
                    if is_gpu_rec {
                        format!("{:.1} MiB VRAM saved", v)
                    } else {
                        format!("{:.1} MiB saved", v)
                    }
                })
                .unwrap_or_else(|| "-".to_string());
            let vram_note = if p.peak_vram_mib > 0.0 || p.allocated_vram_mib > 0.0 {
                format!(", VRAM {:.1}/{:.1} MiB", p.peak_vram_mib, p.allocated_vram_mib)
            } else {
                String::new()
            };
            let _ = writeln!(
                s,
                "  * {:<30} => {} {} ({:.1} MiB RAM{}, {:.2} +/- {:.2} ms, {:.1} tok/s, {}, {})",
                p.profile,
                p.flag_name,
                format_budget_cli_arg(p.budget_mb),
                p.peak_ram_mib,
                vram_note,
                p.mean_ms,
                p.std_ms,
                p.tok_per_s,
                ov,
                saved
            );
            let _ = writeln!(s, "      {}", p.rationale);
        }
    }
    let _ = writeln!(
        s,
        "==========================================================================================\n"
    );
    s
}

/// Formats the empirical `--bench-memory` sweep as a standalone Markdown report.
pub fn format_markdown_report(report: &MemoryBenchReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# GERu Empirical Memory-Ceiling Calibration (`--bench-memory`)\n");
    let rel_model = crate::fs_util::display_repo_relative(Path::new(&report.model_path));
    let _ = writeln!(md, "- **Model:** `{}`", rel_model);
    let _ = writeln!(
        md,
        "- **Model Size / Layers:** {:.1} MiB / {} layers",
        report.model_size_mib, report.num_layers
    );
    let _ = writeln!(
        md,
        "- **Sweep Dimension:** `{}` ({})",
        report.budget_flag,
        if report.is_gpu { "GPU VRAM" } else { "CPU Host RAM" }
    );
    let _ = writeln!(md, "- **Host Free RAM at Open:** {:.1} MiB", report.free_ram_mib);
    let _ = writeln!(
        md,
        "- **Workload:** `tokens={}`, `threads={}`, `stream_slots={}`, `warmup={}`, `reps={}`\n",
        report.tokens, report.threads, report.stream_slots, report.warmup, report.reps
    );

    let _ = writeln!(md, "## Full Spectrum Curve\n");
    let _ = writeln!(
        md,
        "| `{}` | Solved Residency | Mean ± SD (ms) | Throughput (tok/s) | Peak RAM (MiB) | Peak VRAM (MiB) | Alloc VRAM (MiB) | Mem vs Full | Latency Overhead |",
        report.budget_flag
    );
    let _ = writeln!(
        md,
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    );
    for e in &report.entries {
        if let Some(ref reason) = e.skipped_reason {
            let _ = writeln!(
                md,
                "| `{}` | {} | _skipped_ ({}) | - | - | - | - | - | - |",
                e.budget_label, e.mode_label, reason
            );
            continue;
        }
        let mem_vs = match (e.mem_vs_full_mib, e.mem_pct_of_full) {
            (Some(d), Some(p)) if d.abs() >= 0.05 => format!("{:+.1} MiB ({:.0}%)", d, p),
            (Some(_), _) => "baseline".to_string(),
            _ => "-".to_string(),
        };
        let ov = match e.overhead_vs_full_pct {
            Some(v) if v.abs() >= 0.05 => format!("{:+.1}%", v),
            Some(_) => "baseline".to_string(),
            None => "-".to_string(),
        };
        let pvram = if e.peak_vram_mib > 0.0 {
            format!("{:.1}", e.peak_vram_mib)
        } else {
            "-".to_string()
        };
        let avram = if e.allocated_vram_mib > 0.0 {
            format!("{:.1}", e.allocated_vram_mib)
        } else {
            "-".to_string()
        };
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.2} ± {:.2} | {:.1} | {:.1} | {} | {} | {} | {} |",
            e.budget_label,
            e.mode_label,
            e.mean_ms,
            e.std_ms,
            e.tok_per_s,
            e.peak_ram_mib,
            pvram,
            avram,
            mem_vs,
            ov
        );
    }

    if !report.profiles.is_empty() {
        let is_gpu_rec = report
            .profiles
            .iter()
            .any(|p| p.allocated_vram_mib > 0.0 || p.peak_vram_mib > 0.0);
        let saved_hdr = if is_gpu_rec {
            "VRAM Saved vs Full"
        } else {
            "RAM Saved vs Full"
        };
        let _ = writeln!(md, "\n## Operating Profile Recommendations\n");
        let _ = writeln!(
            md,
            "| Profile | Recommended Flag | Solved Residency | Peak RAM (MiB) | Peak VRAM (MiB) | Alloc VRAM (MiB) | {} | Latency Mean ± SD (ms) | Throughput (tok/s) | Latency vs Full |",
            saved_hdr
        );
        let _ = writeln!(md, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|");
        for p in &report.profiles {
            let ov = p
                .overhead_vs_full_pct
                .map(|v| format!("{:+.1}%", v))
                .unwrap_or_else(|| "-".to_string());
            let saved = p
                .mem_saved_vs_full_mib
                .map(|v| format!("{:.1} MiB", v))
                .unwrap_or_else(|| "-".to_string());
            let pvram = if p.peak_vram_mib > 0.0 {
                format!("{:.1}", p.peak_vram_mib)
            } else {
                "-".to_string()
            };
            let avram = if p.allocated_vram_mib > 0.0 {
                format!("{:.1}", p.allocated_vram_mib)
            } else {
                "-".to_string()
            };
            let _ = writeln!(
                md,
                "| {} | `{} {}` | {} | {:.1} | {} | {} | {} | {:.2} ± {:.2} | {:.1} | {} |",
                p.profile,
                p.flag_name,
                format_budget_cli_arg(p.budget_mb),
                p.mode_label,
                p.peak_ram_mib,
                pvram,
                avram,
                saved,
                p.mean_ms,
                p.std_ms,
                p.tok_per_s,
                ov
            );
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1024 * 1024;

    #[test]
    fn parse_and_build_candidate_budgets() {
        assert_eq!(
            parse_budgets_mb_list_arg("512, 1024, auto, 512, 2048").unwrap(),
            vec![Some(512), Some(1024), None, Some(2048)]
        );
        assert!(parse_budgets_mb_list_arg("0,512").is_err());
        assert!(parse_budgets_mb_list_arg("").is_err());

        let layer_bytes = vec![100 * MB; 24];
        let cands = build_candidate_budgets_mb(24, &layer_bytes, 128 * MB, 2, false, false, None);
        // Anchors for 24L: [1, 2, 4, 6, 8, 12, 16] => 228, 328, 528, 728, 928, 1328, 1728 MiB + None ("auto")
        assert_eq!(
            cands,
            vec![
                Some(228),
                Some(328),
                Some(528),
                Some(728),
                Some(928),
                Some(1328),
                Some(1728),
                None,
            ]
        );
    }

    #[test]
    fn residency_mode_labels_reflect_solved_topology() {
        assert_eq!(
            describe_residency_mode(true, 24, 0, 24, false, 0, 0),
            "Full RAM (24L)"
        );
        assert_eq!(
            describe_residency_mode(true, 24, 0, 24, true, 0, 0),
            "Full VRAM (24L)"
        );
        assert_eq!(
            describe_residency_mode(false, 0, 1, 24, false, 0, 0),
            "SingleSlot (0P+1 sync)"
        );
        assert_eq!(
            describe_residency_mode(false, 6, 2, 24, false, 0, 0),
            "RingBuffer (6 pinned + 2 async)"
        );
        assert_eq!(
            describe_residency_mode(false, 10, 2, 24, true, 8, 6),
            "Hybrid (10V+8R+6NVMe, 2S)"
        );
    }

    #[test]
    fn worker_payload_round_trip() {
        let p = WorkerLinePayload {
            budget_mb: Some(1024),
            is_full_resident: false,
            pinned_layers: 6,
            stream_slots: 2,
            pinned_ram_layers: 4,
            nvme_stream_layers: 14,
            mean_ms: 42.25,
            std_ms: 0.75,
            min_ms: 41.5,
            max_ms: 43.0,
            tok_per_s: 12118.3,
            self_peak_ram_mib: 612.4,
            peak_vram_mib: 1620.0,
            allocated_vram_mib: 510.2,
            timed_start_ms: 210,
            timed_end_ms: 390,
        };
        let encoded = format_worker_payload(&p);
        let parsed = parse_worker_payload(&format!("noise\n{}\n", encoded)).unwrap();
        assert_eq!(parsed.budget_mb, Some(1024));
        assert!(!parsed.is_full_resident);
        assert_eq!(parsed.pinned_layers, 6);
        assert_eq!(parsed.stream_slots, 2);
        assert_eq!(parsed.pinned_ram_layers, 4);
        assert_eq!(parsed.nvme_stream_layers, 14);
        assert!((parsed.mean_ms - 42.25).abs() < 1e-6);
        assert!((parsed.peak_vram_mib - 1620.0).abs() < 1e-6);
        assert!((parsed.allocated_vram_mib - 510.2).abs() < 1e-6);
        assert_eq!(parsed.timed_start_ms, 210);
        assert_eq!(parsed.timed_end_ms, 390);
    }

    #[test]
    fn profile_recommendations_select_expected_tiers() {
        let mut entries = vec![
            MemoryBenchEntry {
                flag_name: "--max-ram-mb".to_string(),
                budget_mb: Some(256),
                budget_label: "256 MiB".to_string(),
                mode_label: describe_residency_mode(false, 0, 1, 24, false, 0, 0),
                is_full_resident: false,
                solved_pinned_layers: 0,
                solved_stream_slots: 1,
                mean_ms: 80.0,
                std_ms: 1.0,
                min_ms: 79.0,
                max_ms: 81.0,
                tok_per_s: 6400.0,
                peak_ram_mib: 310.0,
                self_peak_ram_mib: 310.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 256.0,
                skipped_reason: None,
            },
            MemoryBenchEntry {
                flag_name: "--max-ram-mb".to_string(),
                budget_mb: Some(384),
                budget_label: "384 MiB".to_string(),
                mode_label: describe_residency_mode(false, 0, 2, 24, false, 0, 0),
                is_full_resident: false,
                solved_pinned_layers: 0,
                solved_stream_slots: 2,
                mean_ms: 56.0,
                std_ms: 0.5,
                min_ms: 55.5,
                max_ms: 56.5,
                tok_per_s: 9140.0,
                peak_ram_mib: 350.0,
                self_peak_ram_mib: 350.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 384.0,
                skipped_reason: None,
            },
            MemoryBenchEntry {
                flag_name: "--max-ram-mb".to_string(),
                budget_mb: Some(512),
                budget_label: "512 MiB".to_string(),
                mode_label: describe_residency_mode(false, 6, 2, 24, false, 0, 0),
                is_full_resident: false,
                solved_pinned_layers: 6,
                solved_stream_slots: 2,
                mean_ms: 51.8,
                std_ms: 0.3,
                min_ms: 51.5,
                max_ms: 52.1,
                tok_per_s: 9884.0,
                peak_ram_mib: 490.0,
                self_peak_ram_mib: 490.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 512.0,
                skipped_reason: None,
            },
            MemoryBenchEntry {
                flag_name: "--max-ram-mb".to_string(),
                budget_mb: Some(768),
                budget_label: "768 MiB".to_string(),
                mode_label: describe_residency_mode(false, 14, 2, 24, false, 0, 0),
                is_full_resident: false,
                solved_pinned_layers: 14,
                solved_stream_slots: 2,
                mean_ms: 50.4,
                std_ms: 0.2,
                min_ms: 50.2,
                max_ms: 50.6,
                tok_per_s: 10158.0,
                peak_ram_mib: 680.0,
                self_peak_ram_mib: 680.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 768.0,
                skipped_reason: None,
            },
            MemoryBenchEntry {
                flag_name: "--max-ram-mb".to_string(),
                budget_mb: None,
                budget_label: "auto".to_string(),
                mode_label: describe_residency_mode(true, 24, 0, 24, false, 0, 0),
                is_full_resident: true,
                solved_pinned_layers: 24,
                solved_stream_slots: 0,
                mean_ms: 50.0,
                std_ms: 0.2,
                min_ms: 49.8,
                max_ms: 50.2,
                tok_per_s: 10240.0,
                peak_ram_mib: 880.0,
                self_peak_ram_mib: 880.0,
                peak_vram_mib: 0.0,
                allocated_vram_mib: 0.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 860.0,
                skipped_reason: None,
            },
        ];
        finalize_memory_bench_analysis(&mut entries);
        let profiles = build_profile_recommendations(&entries, 2);
        assert_eq!(profiles.len(), 5);
        assert_eq!(profiles[0].budget_mb, Some(256));
        assert_eq!(profiles[1].budget_mb, Some(384));
        assert_eq!(profiles[2].budget_mb, Some(512));
        assert_eq!(profiles[3].budget_mb, Some(768));
        assert_eq!(profiles[4].budget_mb, None);
    }

    #[test]
    fn gpu_vram_scoring_rejects_slow_balanced_sweet_spot() {
        let mut entries = vec![
            MemoryBenchEntry {
                flag_name: "--max-vram-mb".to_string(),
                budget_mb: Some(2048),
                budget_label: "2048 MiB".to_string(),
                mode_label: describe_residency_mode(false, 14, 2, 36, true, 0, 22),
                is_full_resident: false,
                solved_pinned_layers: 14,
                solved_stream_slots: 2,
                mean_ms: 704.83,
                std_ms: 5.0,
                min_ms: 699.0,
                max_ms: 710.0,
                tok_per_s: 726.4,
                peak_ram_mib: 515.0,
                self_peak_ram_mib: 515.0,
                peak_vram_mib: 3100.0,
                allocated_vram_mib: 1850.0,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 2048.0,
                skipped_reason: None,
            },
            MemoryBenchEntry {
                flag_name: "--max-vram-mb".to_string(),
                budget_mb: None,
                budget_label: "auto".to_string(),
                mode_label: describe_residency_mode(true, 36, 0, 36, true, 0, 0),
                is_full_resident: true,
                solved_pinned_layers: 36,
                solved_stream_slots: 0,
                mean_ms: 104.78,
                std_ms: 0.4,
                min_ms: 104.2,
                max_ms: 105.3,
                tok_per_s: 4886.4,
                peak_ram_mib: 221.0,
                self_peak_ram_mib: 221.0,
                peak_vram_mib: 4500.0,
                allocated_vram_mib: 3642.2,
                mem_vs_full_mib: None,
                mem_pct_of_full: None,
                overhead_vs_full_pct: None,
                est_resident_mib: 3600.0,
                skipped_reason: None,
            },
        ];
        finalize_memory_bench_analysis(&mut entries);
        let profiles = build_profile_recommendations(&entries, 2);
        let min_vram = profiles
            .iter()
            .find(|p| p.profile == "Minimum VRAM Floor")
            .expect("GPU run must emit Minimum VRAM Floor recommendation");
        assert_eq!(min_vram.budget_mb, Some(2048));
        assert!(min_vram.mem_saved_vs_full_mib.unwrap() > 1700.0);
        assert!(
            !profiles
                .iter()
                .any(|p| p.profile.contains("Balanced Sweet-Spot") && p.budget_mb == Some(2048)),
            "+572% streaming latency must never be labeled Balanced Sweet-Spot: {:?}",
            profiles
        );
    }
}
