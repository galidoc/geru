//! # GERu Local Benchmark & 100 Hz Hardware Profiler (`geru-benchmark`)
//!
//! Local benchmark, profiler, and ablation harness controlled via `--mode`:
//! - **`--mode smoke`:** Fast 1-rep Smoke & Sanity gate (GERu only, `warmup=0, reps=1`,
//!   verifies model load, Cold TTFE, finite output, L2 norm = 1.0 +/- 1e-3).
//! - **`--mode profile`:** Single-Runtime Deep Profiler (GERu only, `warmup=1, reps=5`,
//!   100 Hz CPU/RAM telemetry + CSV + 11-stage RDTSC breakdown + pool load balance).
//! - **`--mode ablation --study <kernels|format|streaming|all>`:** Controlled factor-attribution
//!   waterfall isolating kernel microarchitecture (`Q8_0 -> Rowq8 -> Blockq8 -> BF16 GQA -> N=1`),
//!   container format (`.geru` vs `Q8_0.gguf` runtime pack), and streaming policy.
//! - **`--mode compare` (default):** Multi-Runtime Head-to-Head Comparison (`--runtimes geru,llamacpp`,
//!   cross-runtime numerical cosine parity, Cold-Start TTFE + warm `-r N` steady state,
//!   100 Hz CPU/RAM telemetry, and Markdown/JSON reports).
//! - **`--mode cold`:** True Cold-Start TTFE Benchmark (`N = 5` fresh isolated process spawns
//!   per cell with per-spawn OS file-cache eviction via `--evict-os-cache` default).

#![deny(unsafe_op_in_unsafe_fn)]

use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::gpu::profiler::{GpuDetailedProfile, GpuRooflineSpec};
use geru_rt::gpu::vk_sys::NvmlTelemetrySnapshot;
use geru_rt::profiler::{AsyncProfiler, ProfilerSummary};
use geru_rt::telemetry::{
    cycles_to_us, detect_cpu_brand_string, estimate_cpu_freq_ghz, format_cycles_with_commas,
    get_self_memory_snapshot, measure_effective_core_clock_mhz, measure_instant_core_clock_mhz,
    query_power_status, BottleneckDiagnostic, DeepProfileReport, DiagnosticSeverity,
    LayerCycleProfile, PowerStatusSnapshot, ProcessMemoryTracker,
};

#[path = "benchmark/deck.rs"]
mod deck;
#[path = "benchmark/detreport.rs"]
mod detreport;
#[path = "benchmark/protocol.rs"]
mod protocol;
#[path = "benchmark/batchmatrix.rs"]
mod batchmatrix;

use detreport::{
    CellIntegrityStamp, CellStats, HeadlineRow, ReconciliationSample, StageFlopsSnapshot,
};

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub(crate) fn default_model_path() -> PathBuf {
    geru_rt::fs_util::resolve_default_geru_model()
}

pub(crate) fn default_llamacpp_dir() -> PathBuf {
    geru_rt::fs_util::resolve_llamacpp_dir()
        .unwrap_or_else(|| PathBuf::from("benchmarks").join("runtimes").join("llama-cpp"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchmarkMode {
    Smoke,
    Profile,
    Ablation,
    Compare,
    Cold,
}

impl BenchmarkMode {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "smoke" => Some(Self::Smoke),
            "profile" => Some(Self::Profile),
            "ablation" => Some(Self::Ablation),
            "compare" => Some(Self::Compare),
            "cold" => Some(Self::Cold),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Profile => "profile",
            Self::Ablation => "ablation",
            Self::Compare => "compare",
            Self::Cold => "cold",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Smoke => "smoke: Smoke & Sanity Gate (GERu only, 1 rep, Cold TTFE + L2 norm)",
            Self::Profile => {
                "profile: Deep Microarchitectural Profiler (GERu only, 11-stage RDTSC + Pool Balance)"
            }
            Self::Ablation => {
                "ablation: Factor Attribution Study (Isolated Kernels / Format / Streaming Waterfall)"
            }
            Self::Compare => {
                "compare: Multi-Runtime Head-to-Head (GERu vs llama.cpp, Cosine Parity + TTFE + 100 Hz)"
            }
            Self::Cold => {
                "cold: True Cold-Start TTFE Benchmark (5 Fresh Spawns + OS File-Cache Eviction)"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AblationStudy {
    Kernels,
    Format,
    Streaming,
    All,
}

impl AblationStudy {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "kernels" => Some(Self::Kernels),
            "format" => Some(Self::Format),
            "streaming" => Some(Self::Streaming),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Kernels => "kernels",
            Self::Format => "format",
            Self::Streaming => "streaming",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaCppBackend {
    Auto,
    Cuda,
    Vulkan,
    Cpu,
}

impl LlamaCppBackend {
    /// Parses CLI `--llamacpp-backend` (`auto`, `cuda`, `vulkan`, `cpu`, case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "vulkan" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Invalid --llamacpp-backend '{}'; expected auto|cuda|vulkan|cpu",
                other
            )),
        }
    }

    /// Canonical lowercase name for CLI diagnostics and banners.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryProfile {
    pub max_vram_mb: Option<u64>,
    pub max_ram_mb: Option<u64>,
}

impl MemoryProfile {
    pub fn slug(&self) -> String {
        match (self.max_vram_mb, self.max_ram_mb) {
            (None, None) => "auto".to_string(),
            (Some(v), None) => format!("vram{}m", v),
            (None, Some(r)) => format!("ram{}m", r),
            (Some(v), Some(r)) => format!("vram{}m_ram{}m", v, r),
        }
    }

    pub fn display_label(&self) -> String {
        format!(
            "vram={}, ram={}",
            geru_rt::geru_env::format_memory_budget_label(self.max_vram_mb),
            geru_rt::geru_env::format_memory_budget_label(self.max_ram_mb),
        )
    }
}

fn parse_memory_budget_list_arg(raw: &str, flag_name: &str) -> Result<Vec<Option<u64>>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = geru_rt::geru_env::parse_memory_budget_mb_arg(trimmed, flag_name)?;
        if !out.contains(&val) {
            out.push(val);
        }
    }
    if out.is_empty() {
        return Err(format!("{flag_name} list cannot be empty"));
    }
    Ok(out)
}

fn build_memory_profiles(
    vrams: Option<Vec<Option<u64>>>,
    rams: Option<Vec<Option<u64>>>,
) -> Vec<MemoryProfile> {
    let v_list = vrams.unwrap_or_else(|| vec![geru_rt::geru_env::max_vram_mb()]);
    let r_list = rams.unwrap_or_else(|| vec![geru_rt::geru_env::max_ram_mb()]);
    if v_list.len() == r_list.len() {
        v_list
            .into_iter()
            .zip(r_list)
            .map(|(max_vram_mb, max_ram_mb)| MemoryProfile {
                max_vram_mb,
                max_ram_mb,
            })
            .collect()
    } else if v_list.len() == 1 {
        let v = v_list[0];
        r_list
            .into_iter()
            .map(|max_ram_mb| MemoryProfile {
                max_vram_mb: v,
                max_ram_mb,
            })
            .collect()
    } else if r_list.len() == 1 {
        let r = r_list[0];
        v_list
            .into_iter()
            .map(|max_vram_mb| MemoryProfile {
                max_vram_mb,
                max_ram_mb: r,
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(v_list.len() * r_list.len());
        for &max_vram_mb in &v_list {
            for &max_ram_mb in &r_list {
                out.push(MemoryProfile {
                    max_vram_mb,
                    max_ram_mb,
                });
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub mode: BenchmarkMode,
    pub study: Option<AblationStudy>,
    pub stage_profile: bool,
    pub no_telemetry: bool,
    pub evict_os_cache: bool,
    pub model_path: PathBuf,
    pub llama_model_path: PathBuf,
    pub llamacpp_dir: PathBuf,
    pub llamacpp_backend: LlamaCppBackend,
    pub output_dir: PathBuf,
    pub token_lengths: Vec<usize>,
    pub batch_docs: usize,
    pub thread_counts: Vec<usize>,
    pub memory_profiles: Vec<MemoryProfile>,
    pub stream_slots: usize,
    pub allow_shared_vram: bool,
    pub runtimes: Vec<String>,
    pub warmup: usize,
    pub repetitions: usize,
    pub warmup_settle_ms: u64,
    pub min_window_ms: u64,
    pub fixed_reps: bool,
    pub cooldown_secs: u64,
    pub timeout_secs: u64,
    pub cpu_name: String,
    pub cpu_freq_ghz: f64,
    pub deterministic: bool,
    pub device: DevicePreference,
    pub gpu_device: Option<String>,
    pub strict_cuda: bool,
    pub fast_per_row: bool,
    pub fast_per_row_smooth_wdown: bool,
    pub no_fast_per_row: bool,
    pub verbose: bool,
    pub quant_track: String,
    pub gpu_v1: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SingleRunResult {
    pub engine: String,
    #[serde(default)]
    pub max_vram_mb: Option<u64>,
    #[serde(default)]
    pub max_ram_mb: Option<u64>,
    pub rep: usize,
    pub tokens: usize,
    pub actual_tokens: usize,
    pub threads: usize,
    pub latency_ms: f64,
    #[serde(default)]
    pub cold_open_ms: f64,
    #[serde(default)]
    pub first_embed_ms: f64,
    #[serde(default)]
    pub ttfe_ms: f64,
    pub throughput_tok_s: f64,
    pub gflops_per_sec: f64,
    pub effective_bw_gb_s: f64,
    pub cpu_util_pct: f64,
    pub peak_working_set_mib: f64,
    #[serde(default)]
    pub peak_vram_mib: f64,
    #[serde(default)]
    pub allocated_vram_mib: f64,
    pub clock_mhz: u64,
    pub stage_profiles: Option<Vec<StageMetric>>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StageMetric {
    pub stage_name: String,
    pub hw_cycles: u64,
    pub duration_us: f64,
    pub percentage: f64,
    #[serde(default)]
    pub stage_flops: u64,
    #[serde(default)]
    pub gflops_per_sec: f64,
    #[serde(default)]
    pub flops_per_core_cycle: f64,
    #[serde(default)]
    pub compute_roofline_pct: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AggregatedResult {
    pub engine: String,
    #[serde(default)]
    pub max_vram_mb: Option<u64>,
    #[serde(default)]
    pub max_ram_mb: Option<u64>,
    pub tokens: usize,
    pub actual_tokens: usize,
    pub threads: usize,
    pub repetitions: usize,
    pub warmup: usize,
    pub cold_open_ms: f64,
    #[serde(default)]
    pub cold_open_std_ms: f64,
    pub warmup_ms: f64,
    #[serde(default)]
    pub first_embed_ms: f64,
    #[serde(default)]
    pub first_embed_std_ms: f64,
    #[serde(default)]
    pub ttfe_ms: f64,
    #[serde(default)]
    pub ttfe_std_ms: f64,
    #[serde(default)]
    pub os_cache_evicted: bool,
    #[serde(default)]
    pub artifact_size_mib: f64,
    #[serde(default)]
    pub study_group: Option<String>,
    pub latency_p50_ms: f64,
    pub latency_min_ms: f64,
    pub latency_max_ms: f64,
    pub latency_mean_ms: f64,
    pub latency_std_ms: f64,
    pub cv_pct: f64,
    pub throughput_tok_s: f64,
    pub gflops_per_sec: f64,
    pub effective_bw_gb_s: f64,
    #[serde(default)]
    pub flops_per_core_cycle: f64,
    pub mean_cpu_util_pct: f64,
    pub peak_cpu_util_pct: f64,
    pub peak_working_set_mib: f64,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub gpu_device: Option<String>,
    #[serde(default)]
    pub sm_count: u32,
    #[serde(default)]
    pub peak_vram_mib: f64,
    #[serde(default)]
    pub allocated_vram_mib: f64,
    #[serde(default)]
    pub nvml_telemetry: Option<NvmlTelemetrySnapshot>,
    #[serde(default)]
    pub private_commit_mib: f64,
    pub clock_mhz: u64,
    #[serde(default)]
    pub pre_clock_mhz: u64,
    #[serde(default)]
    pub post_clock_mhz: u64,
    pub sanity_finite: bool,
    pub sanity_l2_norm: f32,
    pub sanity_self_consistent: bool,
    pub csv_path: Option<String>,
    pub stage_breakdown: Option<Vec<StageMetric>>,
    #[serde(default)]
    pub deep_profile: Option<DeepProfileReport>,
    #[serde(default)]
    pub gpu_detailed_profile: Option<GpuDetailedProfile>,
    #[serde(default)]
    pub diagnostics: Vec<BottleneckDiagnostic>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CosineSimilarityVerification {
    pub prompt: String,
    pub token_count: usize,
    pub embedding_dim: usize,
    pub cosine_similarity: f64,
    pub euclidean_distance: f64,
    pub geru_first_8: Vec<f32>,
    pub llamacpp_first_8: Vec<f32>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SpeedupComparisonRow {
    pub tokens: usize,
    pub threads: usize,
    pub metric_kind: String,
    pub baseline_engine: String,
    pub candidate_engine: String,
    pub reps: usize,
    pub baseline_mean_ms: f64,
    pub baseline_std_ms: f64,
    pub candidate_mean_ms: f64,
    pub candidate_std_ms: f64,
    pub speedup_ratio: f64,
    pub speedup_std: f64,
    pub speedup_se: f64,
    #[serde(default)]
    pub clock_norm_speedup_ratio: Option<f64>,
    pub baseline_peak_ram_mib: f64,
    pub candidate_peak_ram_mib: f64,
    pub ram_reduction_pct: f64,
    pub ram_ratio: f64,
    #[serde(default)]
    pub baseline_peak_vram_mib: f64,
    #[serde(default)]
    pub candidate_peak_vram_mib: f64,
    #[serde(default)]
    pub candidate_alloc_vram_mib: f64,
    #[serde(default)]
    pub vram_reduction_pct: f64,
    #[serde(default)]
    pub vram_ratio: f64,
}

fn default_quant_track() -> String {
    "8bit".to_string()
}

fn default_geru_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FullBenchmarkReport {
    pub timestamp: String,
    #[serde(default = "default_geru_version")]
    pub geru_version: String,
    pub mode: String,
    #[serde(default)]
    pub study: Option<String>,
    #[serde(default = "default_quant_track")]
    pub quant_track: String,
    #[serde(default)]
    pub gpu_v1: bool,
    #[serde(default)]
    pub evict_os_cache: bool,
    pub benchmark_mode: String,
    pub cpu_name: String,
    pub cpu_freq_ghz: f64,
    #[serde(default)]
    pub startup_core_clock_mhz: u64,
    #[serde(default)]
    pub power_status: PowerStatusSnapshot,
    pub model_path: String,
    #[serde(default)]
    pub llama_model_path: Option<String>,
    pub model_size_mib: f64,
    pub total_layers: usize,
    pub embedding_dim: usize,
    pub verification: Option<CosineSimilarityVerification>,
    pub matrix_results: Vec<AggregatedResult>,
    #[serde(default)]
    pub speedup_comparisons: Vec<SpeedupComparisonRow>,
    pub raw_runs: Vec<SingleRunResult>,
}

/// Output of one cell execution from a `RuntimeRunner`.
pub struct CellRunOutput {
    pub runs: Vec<SingleRunResult>,
    pub aggregated: AggregatedResult,
    pub engine_flops: StageFlopsSnapshot,
    pub profiler_summary: ProfilerSummary,
}

/// Pluggable runtime interface for multi-runtime benchmarking and ablation studies.
pub trait RuntimeRunner {
    /// Short CLI identifier (`"geru"`, `"llamacpp"`).
    fn id(&self) -> &str;
    /// Unique filesystem-safe slug for per-cell telemetry CSV outputs.
    fn slug(&self) -> String;
    /// Display name in tables (`"GERu (vram=auto, ram=auto)"`, `"K1: Q8_0 + FP32 Attn"`, `"llama.cpp"`).
    fn display_name(&self) -> String;
    /// Optional ablation study group (`"kernels"`, `"format"`, `"streaming"`).
    fn study_group(&self) -> Option<&str> {
        None
    }
    /// Optional VRAM ceiling in MiB (`None` = `auto`).
    fn max_vram_mb(&self) -> Option<u64> {
        None
    }
    /// Optional Host RAM ceiling in MiB (`None` = `auto`).
    fn max_ram_mb(&self) -> Option<u64> {
        None
    }
    /// Target model path executed by this runner.
    fn target_model_path(&self, config: &BenchConfig) -> PathBuf;
    /// Executes one `(tokens, threads)` cell across `config.warmup` + `config.repetitions` passes
    /// under 100 Hz CPU + Peak RAM supervision.
    fn run_cell(
        &self,
        config: &BenchConfig,
        tokens: usize,
        threads: usize,
        deck_flops: u64,
        base_inventory: &geru_rt::gguf::GgufModel,
        llama_inventory: Option<&geru_rt::gguf::GgufModel>,
    ) -> Result<CellRunOutput, Box<dyn std::error::Error>>;
}

pub struct GeruRunner {
    pub slug_str: String,
    pub label: Option<String>,
    pub study_group_name: Option<String>,
    pub model_override: Option<PathBuf>,
    pub max_vram_mb: Option<u64>,
    pub max_ram_mb: Option<u64>,
    pub stream_slots: usize,
    pub force_full_final_layer: bool,
    pub worker_envs: Vec<(String, String)>,
}

impl GeruRunner {
    pub fn new(profile: MemoryProfile, stream_slots: usize) -> Self {
        Self {
            slug_str: format!("geru_{}", profile.slug()),
            label: None,
            study_group_name: None,
            model_override: None,
            max_vram_mb: profile.max_vram_mb,
            max_ram_mb: profile.max_ram_mb,
            stream_slots,
            force_full_final_layer: false,
            worker_envs: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ablation(
        slug: impl Into<String>,
        label: impl Into<String>,
        study_group: &str,
        model_override: Option<PathBuf>,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots: usize,
        force_full_final_layer: bool,
        worker_envs: Vec<(String, String)>,
    ) -> Self {
        Self {
            slug_str: slug.into(),
            label: Some(label.into()),
            study_group_name: Some(study_group.to_string()),
            model_override,
            max_vram_mb,
            max_ram_mb,
            stream_slots,
            force_full_final_layer,
            worker_envs,
        }
    }

    fn effective_rowq8(&self) -> bool {
        for (k, v) in &self.worker_envs {
            if k == "GERU_ROWQ8" {
                return v.trim() != "0";
            }
        }
        geru_rt::geru_env::rowq8_enabled()
    }
}

impl RuntimeRunner for GeruRunner {
    fn id(&self) -> &str {
        "geru"
    }

    fn slug(&self) -> String {
        self.slug_str.clone()
    }

    fn display_name(&self) -> String {
        if let Some(ref l) = self.label {
            return l.clone();
        }
        format!(
            "GERu (vram={}, ram={})",
            geru_rt::geru_env::format_memory_budget_label(self.max_vram_mb),
            geru_rt::geru_env::format_memory_budget_label(self.max_ram_mb),
        )
    }

    fn study_group(&self) -> Option<&str> {
        self.study_group_name.as_deref()
    }

    fn max_vram_mb(&self) -> Option<u64> {
        self.max_vram_mb
    }

    fn max_ram_mb(&self) -> Option<u64> {
        self.max_ram_mb
    }

    fn target_model_path(&self, config: &BenchConfig) -> PathBuf {
        self.model_override
            .clone()
            .unwrap_or_else(|| config.model_path.clone())
    }

    fn run_cell(
        &self,
        config: &BenchConfig,
        tokens: usize,
        threads: usize,
        deck_flops: u64,
        base_inventory: &geru_rt::gguf::GgufModel,
        _llama_inventory: Option<&geru_rt::gguf::GgufModel>,
    ) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
        let model_path = self.target_model_path(config);
        let rowq8_on = self.effective_rowq8();
        let active_bytes_per_pass = if let Some(ref ov) = self.model_override {
            if ov != &config.model_path {
                let inv = geru_rt::gguf::GgufModel::load(ov).map_err(|e| {
                    format!(
                        "ablation inventory load failed for {}: {e}",
                        geru_rt::fs_util::display_repo_relative(ov)
                    )
                })?;
                compute_effective_bytes_per_pass(&inv, tokens, true, rowq8_on)
            } else {
                compute_effective_bytes_per_pass(base_inventory, tokens, true, rowq8_on)
            }
        } else {
            compute_effective_bytes_per_pass(base_inventory, tokens, true, rowq8_on)
        };
        if config.mode == BenchmarkMode::Cold || (config.evict_os_cache && config.warmup == 0) {
            run_geru_cell_cold_spawns(
                config,
                self,
                &model_path,
                tokens,
                threads,
                deck_flops,
                active_bytes_per_pass,
            )
        } else {
            run_geru_cell_multi_rep(
                config,
                self,
                &model_path,
                tokens,
                threads,
                deck_flops,
                active_bytes_per_pass,
            )
        }
    }
}

pub struct LlamaCppRunner {
    pub slug_str: String,
    pub label: Option<String>,
    pub study_group_name: Option<String>,
    pub model_override: Option<PathBuf>,
}

impl Default for LlamaCppRunner {
    fn default() -> Self {
        Self {
            slug_str: "llamacpp".to_string(),
            label: None,
            study_group_name: None,
            model_override: None,
        }
    }
}

impl LlamaCppRunner {
    pub fn ablation(
        slug: impl Into<String>,
        label: impl Into<String>,
        study_group: &str,
        model_override: Option<PathBuf>,
    ) -> Self {
        Self {
            slug_str: slug.into(),
            label: Some(label.into()),
            study_group_name: Some(study_group.to_string()),
            model_override,
        }
    }
}

impl RuntimeRunner for LlamaCppRunner {
    fn id(&self) -> &str {
        "llamacpp"
    }

    fn slug(&self) -> String {
        self.slug_str.clone()
    }

    fn display_name(&self) -> String {
        self.label
            .clone()
            .unwrap_or_else(|| "llama.cpp".to_string())
    }

    fn study_group(&self) -> Option<&str> {
        self.study_group_name.as_deref()
    }

    fn target_model_path(&self, config: &BenchConfig) -> PathBuf {
        self.model_override
            .clone()
            .unwrap_or_else(|| config.llama_model_path.clone())
    }

    fn run_cell(
        &self,
        config: &BenchConfig,
        tokens: usize,
        threads: usize,
        deck_flops: u64,
        base_inventory: &geru_rt::gguf::GgufModel,
        llama_inventory: Option<&geru_rt::gguf::GgufModel>,
    ) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
        let model_path = self.target_model_path(config);
        let active_bytes_per_pass = if let Some(ref ov) = self.model_override {
            if ov != &config.llama_model_path {
                let inv = geru_rt::gguf::GgufModel::load(ov).map_err(|e| {
                    format!(
                        "llama.cpp inventory load failed for {}: {e}",
                        geru_rt::fs_util::display_repo_relative(ov)
                    )
                })?;
                compute_effective_bytes_per_pass(&inv, tokens, false, false)
            } else {
                compute_effective_bytes_per_pass(
                    llama_inventory.unwrap_or(base_inventory),
                    tokens,
                    false,
                    false,
                )
            }
        } else {
            compute_effective_bytes_per_pass(
                llama_inventory.unwrap_or(base_inventory),
                tokens,
                false,
                false,
            )
        };
        if config.mode == BenchmarkMode::Cold || (config.evict_os_cache && config.warmup == 0) {
            run_llamacpp_cell_cold_spawns(
                config,
                self,
                &model_path,
                tokens,
                threads,
                deck_flops,
                active_bytes_per_pass,
            )
        } else if config.batch_docs > 1 {
            run_llamacpp_batch_server_multi_rep(
                config,
                self,
                &model_path,
                tokens,
                threads,
                deck_flops,
                active_bytes_per_pass,
                base_inventory,
            )
        } else {
            run_llamacpp_cell_multi_rep(
                config,
                self,
                &model_path,
                tokens,
                threads,
                deck_flops,
                active_bytes_per_pass,
            )
        }
    }
}

fn model_base_stem(model_path: &Path) -> (PathBuf, String) {
    let parent = model_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let fname = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let lower = fname.to_ascii_lowercase();
    let mut stem = if lower.ends_with(".geru") {
        fname[..fname.len() - ".geru".len()].to_string()
    } else if lower.ends_with(".gguf") {
        fname[..fname.len() - ".gguf".len()].to_string()
    } else {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    };
    for suffix in [
        "-q8_0", ".q8_0", "-bf16", ".bf16", "-f16", ".f16", "-fp16", ".fp16",
    ] {
        if stem.to_ascii_lowercase().ends_with(suffix) {
            stem.truncate(stem.len() - suffix.len());
            break;
        }
    }
    (parent, stem)
}

fn find_sibling_geru(model_path: &Path) -> Option<PathBuf> {
    let fname_lower = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname_lower.ends_with(".geru") && model_path.is_file() {
        return Some(model_path.to_path_buf());
    }
    let (parent, base) = model_base_stem(model_path);
    let cand = parent.join(format!("{}.geru", base));
    cand.is_file().then_some(cand)
}

fn find_sibling_q8_gguf(model_path: &Path) -> Option<PathBuf> {
    let (parent, base) = model_base_stem(model_path);
    for suffix in ["-q8_0.gguf", ".q8_0.gguf", "-Q8_0.gguf", ".Q8_0.gguf"] {
        let cand = parent.join(format!("{}{}", base, suffix));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn llama_bench_bin_name() -> &'static str {
    if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    }
}

fn llama_server_bin_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Resolves the `.gguf` file path for external `llama.cpp` baselines when `--model` points
/// to a standalone `.geru` container (`GeruEngine` itself loads `--model` directly!).
/// Prioritizes 8-bit `Q8_0` siblings (`*-q8_0.gguf`) for apples-to-apples 8-bit VNNI comparison.
pub fn resolve_llamacpp_gguf_for(
    model_path: &Path,
    explicit_llama_model: Option<&Path>,
) -> Result<PathBuf, String> {
    geru_rt::fs_util::resolve_llamacpp_gguf_for(model_path, explicit_llama_model)
}

/// Computes the effective bytes streamed from DRAM per forward pass for `(model, tokens)`.
fn compute_effective_bytes_per_pass(
    model: &geru_rt::gguf::GgufModel,
    tokens: usize,
    is_geru: bool,
    rowq8_on: bool,
) -> u64 {
    let mut bytes = 0u64;
    let d_model = model.hyperparams.embedding_length.max(64);
    let kv_dim = model.hyperparams.head_count_kv.max(1) * model.hyperparams.head_dim.max(16);
    let rowq8_active = is_geru && rowq8_on && tokens >= 8;

    if let Some(ref embd) = model.global_tensors.token_embd {
        let row_bytes = embd.ggml_type.byte_size_for_elements(d_model) as u64;
        bytes += (tokens as u64) * row_bytes;
    }

    for layer in &model.layers {
        let twin_desc = layer
            .other_tensors
            .iter()
            .find(|(k, _)| k.ends_with("ffn_gate_up.weight"))
            .map(|(_, v)| v.clone());
        for (is_rowq8_slot, desc_opt) in [
            (true, &layer.attn_q),
            (true, &layer.attn_k),
            (true, &layer.attn_v),
            (true, &layer.attn_output),
            (false, &layer.ffn_gate),
            (false, &layer.ffn_up),
            (false, &twin_desc),
            (true, &layer.ffn_down),
        ] {
            let Some(desc) = desc_opt else {
                continue;
            };
            let is_f16_or_bf16 = matches!(
                desc.ggml_type,
                geru_rt::types::GgmlType::F16 | geru_rt::types::GgmlType::BF16
            );
            let is_q8_0 = desc.ggml_type == geru_rt::types::GgmlType::Q8_0;
            let in_dim = desc.dims.first().copied().unwrap_or(0);
            let out_dim = desc.dims.get(1).copied().unwrap_or(0);
            let panel_geom_ok =
                desc.n_dims == 2 && in_dim > 0 && out_dim > 0 && in_dim % 32 == 0 && out_dim % 4 == 0;

            if rowq8_active
                && is_rowq8_slot
                && panel_geom_ok
                && ((is_f16_or_bf16 && desc.byte_len >= (1 << 20)) || is_q8_0)
            {
                // Rowq8 compact panel: 32 B per 32-elem block + 4 B per-row f32 scale
                let panel_bytes = (in_dim / 32) * out_dim * 32 + out_dim * 4;
                bytes += panel_bytes;
            } else if is_geru && is_f16_or_bf16 && desc.byte_len >= (1 << 20) && desc.n_dims == 2 {
                let elems = desc.byte_len / 2;
                let q8_bytes = (elems.div_ceil(32)) * 34;
                bytes += q8_bytes;
            } else {
                bytes += desc.byte_len;
            }
        }
        // KV write + attention KV read (FP16/BF16 2 bytes per element)
        let kv_pass_bytes = (tokens as u64) * (kv_dim as u64) * 2 * 2;
        bytes += kv_pass_bytes;
    }
    bytes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--batch-matrix") {
        return batchmatrix::run_batch_matrix_parent(&args);
    }

    if args.iter().any(|a| a == "--worker") {
        return run_worker_mode(&args);
    }

    if args.iter().any(|a| a == "--memory-bench-worker") {
        return geru_rt::layer_bench::run_memory_bench_worker(&args).map_err(|e| e.into());
    }

    if args.iter().any(|a| a == "--batch-worker") {
        return batchmatrix::run_batch_worker(&args);
    }

    let mut mode_arg: Option<BenchmarkMode> = None;
    let mut study_arg: Option<AblationStudy> = None;
    let mut max_vram_mb_list_arg: Option<Vec<Option<u64>>> = None;
    let mut max_ram_mb_list_arg: Option<Vec<Option<u64>>> = None;
    let mut allow_shared_vram = false;
    let mut stream_slots_arg: Option<usize> = None;
    let mut bench_memory = false;
    let mut bench_memory_budgets: Option<Vec<Option<u64>>> = None;
    let mut model_path_override: Option<PathBuf> = None;
    let mut llama_model_override: Option<PathBuf> = None;
    let mut llamacpp_dir_override: Option<PathBuf> = None;
    let mut llamacpp_backend = LlamaCppBackend::Auto;
    let mut reps_override: Option<usize> = None;
    let mut warmup_override: Option<usize> = None;
    let mut cooldown_override: Option<u64> = None;
    let mut timeout_override: Option<u64> = None;
    let mut tokens_override: Option<Vec<usize>> = None;
    let mut batch_docs: usize = 1;
    let mut threads_override: Option<Vec<usize>> = None;
    let mut runtimes_override: Option<Vec<String>> = None;
    let mut stage_profile_flag = false;
    let mut no_telemetry_flag = false;
    let mut evict_os_cache_override: Option<bool> = None;
    let mut deterministic = false;
    let mut similarity_only = false;
    let mut device = DevicePreference::Auto;
    let mut device_override = false;
    let mut gpu_device: Option<String> = None;
    let mut strict_cuda = false;
    let mut fast_per_row = false;
    let mut fast_per_row_smooth_wdown = false;
    let mut no_fast_per_row = false;
    let mut verbose = false;
    let mut quant_track = "8bit".to_string();
    let mut gpu_v1_flag = false;
    let mut prompts_jsonl_path: Option<PathBuf> = None;
    let mut warmup_settle_ms_override: Option<u64> = None;
    let mut min_window_ms_override: Option<u64> = None;
    let mut fixed_reps = false;
    let mut ready_sentinel = false;
    let mut out_f32_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: cargo run --release --bin geru-benchmark -- [OPTIONS]");
                println!("Options:");
                println!("  --mode <mode>              Benchmark mode: smoke, profile, ablation, compare, cold (default: compare)");
                println!("  --device <auto|gpu|cuda|vulkan|cpu> Compute backend preference (default: auto; gpu/cuda prefer GPU + -ngl 99)");
                println!("  --gpu-device <index|uuid>  Target GPU ordinal or 16-byte UUID across CUDA/Vulkan/NVML");
                println!("  --strict-cuda              Fail loudly if CUDA is unavailable instead of Vulkan/CPU fallback");
                println!("  --fast-per-row             Opt-in pure-s32 All-Row (GpuTcI8Row + H_128, online gamma_ffn, Group128 W_down activations) repack/execution");
                println!("                             (in-RAM on-load repack for .gguf; existing Group128 .geru keeps twin FFN;");
                println!("                             keep default Group128 when maximum cosine fidelity is required)");
                println!("  --fast-per-row-smooth-wdown Opt-in weight-only SmoothQuant W_down + F16/amax SwiGLU-to-row_m128 bridge (implies --fast-per-row;");
                println!("                             in-RAM on-load repack for .gguf; slightly lower cosine margin [e.g. ~0.9985 on Qwen3-4B])");
                println!("  --no-fast-per-row          Opt out of unified_fast_row; mutually exclusive with --fast-per-row*");
                println!("  --verbose                  Emit single-line [GERU-GPU] residency banner to stderr");
                println!("  --study <study>            Ablation study: kernels, format, streaming, all (implies --mode ablation)");
                println!("  --model, -m <path>         Target .geru or .gguf model (default: auto-resolved)");
                println!("  --llama-model <path.gguf>  Explicit llama.cpp GGUF reference (auto-discovers sibling *-q8_0.gguf");
                println!("                             first for fair 8-bit vs 8-bit VNNI, falling back to *-bf16/*-f16.gguf)");
                println!("  --quant-track <8bit|4bit>  Quantization comparison track (default: 8bit vs Q8_0; 4bit requires");
                println!("                             explicit strict-parity 4-bit .geru & --llama-model *-q4_k_m.gguf)");
                println!("  --max-vram-mb <list>       Comma-separated GPU VRAM ceilings in MiB or 'auto' (default: auto)");
                println!("  --max-ram-mb <list>        Comma-separated Host RAM ceilings in MiB or 'auto' (default: auto)");
                println!("  --allow-shared-vram        Allow full GPU residency to spill into shared host memory");
                println!("  --stream-slots <N>         Async ring-buffer lookahead slots 2..=8 when streaming (default: 2)");
                println!("  --bench-memory [list]      Sweep MiB memory budgets on this device and recommend profiles");
                println!("  --tokens, -p <list>        Comma-separated token lengths (smoke: 32; profile/ablation/compare/cold: 32,512)");
                println!("  --batch-docs <B>           Pack B documents totaling --tokens (default: 1; >1 uses llama-server multi-doc)");
                println!("  --threads, -t <list>       Comma-separated thread counts (default: 8)");
                println!("  --warmup <N>               Untimed warmup passes per cell (0 triggers Cold-Start TTFE on rep 1)");
                println!("  --reps, -r <N>             Timed repetitions per cell (default: smoke=1; profile/ablation/compare/cold=5)");
                println!("  --cold-reps <N>            Alias for --reps in --mode cold");
                println!("  --evict-os-cache           Purge target model from OS page/standby cache before each cold spawn");
                println!("  --no-evict-os-cache        Keep OS page cache warm across fresh process spawns (process-cold)");
                println!("  --runtimes <list>          Comma-separated runtimes: geru,llamacpp");
                println!("  --cooldown <secs>          Inter-cell cooldown seconds");
                println!("  --timeout-secs <secs>      Per-cell subprocess watchdog timeout (default: 300)");
                println!("  --llamacpp-dir <dir>       Directory containing llama-bench / llama-server");
                println!("  --llamacpp-backend <auto|cuda|vulkan|cpu> Select llama.cpp backend runtime (default: auto)");
                println!("  --stage-profile            Run untimed post-window 11-stage RDTSC + pool load-balance pass");
                println!("  --no-telemetry             Disable external 100 Hz AsyncProfiler CSV sampling");
                println!("  --similarity-only          Run Step 1 cross-runtime cosine similarity gate only");
                println!("  --deterministic            Enable protocol boost-window & WorkDeck audit appendix");
                println!("  --gpu-v1                   Use lean GPU Benchmark v1 defaults & NVML/VRAM headline attribution");
                println!("  --batch-matrix             Run ragged batch-economics matrix leg");
                println!("  --prompts-jsonl <path>     Run fair e2e-text timed mode over unique JSONL prompts");
                println!("  --warmup-settle-ms <ms>    Two-phase warmup settle window in ms (default: 200 when warmup >= 2, else 0)");
                println!("  --min-window-ms <ms>       Adaptive measured window floor in ms (default: 250 when warmup >= 2, else 0)");
                println!("  --fixed-reps               Disable adaptive rep scaling and run exact --reps");
                println!("  --ready-sentinel           Print FIRST_VECTOR_JSON and FIRST_VECTOR_READY after first measured embedding");
                println!("  --out-f32 <path>           Write raw little-endian f32 bytes of first measured embedding");
                return Ok(());
            }
            "--mode" if i + 1 < args.len() => {
                match BenchmarkMode::parse(&args[i + 1]) {
                    Some(m) => mode_arg = Some(m),
                    None => {
                        eprintln!(
                            "[ERROR] Invalid --mode '{}'; expected one of: smoke, profile, ablation, compare, cold",
                            args[i + 1]
                        );
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--study" if i + 1 < args.len() => {
                match AblationStudy::parse(&args[i + 1]) {
                    Some(s) => study_arg = Some(s),
                    None => {
                        eprintln!(
                            "[ERROR] Invalid --study '{}'; expected one of: kernels, format, streaming, all",
                            args[i + 1]
                        );
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--max-vram-mb" if i + 1 < args.len() => {
                match parse_memory_budget_list_arg(&args[i + 1], "--max-vram-mb") {
                    Ok(parsed) => max_vram_mb_list_arg = Some(parsed),
                    Err(e) => {
                        eprintln!("[ERROR] Invalid --max-vram-mb value: {}", e);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--max-ram-mb" if i + 1 < args.len() => {
                match parse_memory_budget_list_arg(&args[i + 1], "--max-ram-mb") {
                    Ok(parsed) => max_ram_mb_list_arg = Some(parsed),
                    Err(e) => {
                        eprintln!("[ERROR] Invalid --max-ram-mb value: {}", e);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--allow-shared-vram" => {
                allow_shared_vram = true;
            }
            "--stream-slots" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => stream_slots_arg = Some(v),
                    _ => {
                        eprintln!("[ERROR] Invalid --stream-slots value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--bench-memory" => {
                bench_memory = true;
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(parsed) = geru_rt::layer_bench::parse_budgets_mb_list_arg(&args[i + 1]) {
                        bench_memory_budgets = Some(parsed);
                        i += 1;
                    }
                }
            }
            "--repetitions" | "--reps" | "--cold-reps" | "-r" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => reps_override = Some(v),
                    _ => {
                        eprintln!("[ERROR] Invalid --reps value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--warmup" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) => warmup_override = Some(v),
                    Err(_) => {
                        eprintln!("[ERROR] Invalid --warmup value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--evict-os-cache" => {
                evict_os_cache_override = Some(true);
            }
            "--no-evict-os-cache" => {
                evict_os_cache_override = Some(false);
            }
            "--cooldown" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => cooldown_override = Some(v),
                    Err(_) => {
                        eprintln!("[ERROR] Invalid --cooldown value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--timeout-secs" | "--timeout" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => timeout_override = Some(v),
                    Err(_) => {
                        eprintln!("[ERROR] Invalid --timeout-secs value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--stage-profile" => {
                stage_profile_flag = true;
            }
            "--no-telemetry" => {
                no_telemetry_flag = true;
            }
            "--deterministic" => {
                deterministic = true;
            }
            "--similarity-only" => {
                similarity_only = true;
            }
            "--model" | "-m" if i + 1 < args.len() => {
                model_path_override = Some(PathBuf::from(args[i + 1].clone()));
                i += 1;
            }
            "--llama-model" if i + 1 < args.len() => {
                llama_model_override = Some(PathBuf::from(args[i + 1].clone()));
                i += 1;
            }
            "--llamacpp-dir" if i + 1 < args.len() => {
                llamacpp_dir_override = Some(PathBuf::from(args[i + 1].clone()));
                i += 1;
            }
            "--llamacpp-backend" if i + 1 < args.len() => {
                match LlamaCppBackend::parse(&args[i + 1]) {
                    Ok(b) => llamacpp_backend = b,
                    Err(e) => {
                        eprintln!("[ERROR] {}", e);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--device" if i + 1 < args.len() => {
                match DevicePreference::parse(&args[i + 1]) {
                    Ok(d) => {
                        device = d;
                        device_override = true;
                    }
                    Err(e) => {
                        eprintln!("[ERROR] {}", e);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--gpu-v1" => {
                gpu_v1_flag = true;
            }
            "--gpu-device" if i + 1 < args.len() => {
                if let Err(e) = geru_rt::types::GpuDeviceSelector::parse(&args[i + 1]) {
                    eprintln!("[ERROR] {}", e);
                    std::process::exit(1);
                }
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
            "--verbose" => {
                verbose = true;
                std::env::set_var("GERU_GPU_VERBOSE", "1");
            }
            "--quant-track" if i + 1 < args.len() => {
                let qt = args[i + 1].trim().to_ascii_lowercase();
                if qt != "8bit" && qt != "4bit" {
                    eprintln!("[ERROR] Invalid --quant-track '{}'; expected '8bit' or '4bit'", args[i + 1]);
                    std::process::exit(1);
                }
                quant_track = qt;
                i += 1;
            }
            "--tokens" | "-p" if i + 1 < args.len() => {
                let mut parsed = Vec::new();
                for part in args[i + 1].split(',') {
                    match part.trim().parse::<usize>() {
                        Ok(v) if v > 0 => parsed.push(v),
                        _ => {
                            eprintln!("[ERROR] Invalid --tokens list value '{}'", args[i + 1]);
                            std::process::exit(1);
                        }
                    }
                }
                tokens_override = Some(parsed);
                i += 1;
            }
            "--batch-docs" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => batch_docs = v,
                    _ => {
                        eprintln!("[ERROR] Invalid --batch-docs value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--threads" | "-t" if i + 1 < args.len() => {
                let mut parsed = Vec::new();
                for part in args[i + 1].split(',') {
                    match part.trim().parse::<usize>() {
                        Ok(v) if v > 0 => parsed.push(v),
                        _ => {
                            eprintln!("[ERROR] Invalid --threads list value '{}'", args[i + 1]);
                            std::process::exit(1);
                        }
                    }
                }
                threads_override = Some(parsed);
                i += 1;
            }
            "--runtimes" if i + 1 < args.len() => {
                let parsed: Vec<String> = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !parsed.is_empty() {
                    runtimes_override = Some(parsed);
                }
                i += 1;
            }
            "--prompts-jsonl" if i + 1 < args.len() => {
                prompts_jsonl_path = Some(PathBuf::from(args[i + 1].clone()));
                i += 1;
            }
            "--warmup-settle-ms" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => warmup_settle_ms_override = Some(v),
                    Err(_) => {
                        eprintln!("[ERROR] Invalid --warmup-settle-ms value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--min-window-ms" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => min_window_ms_override = Some(v),
                    Err(_) => {
                        eprintln!("[ERROR] Invalid --min-window-ms value '{}'", args[i + 1]);
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            "--fixed-reps" => {
                fixed_reps = true;
            }
            "--ready-sentinel" => {
                ready_sentinel = true;
            }
            "--out-f32" if i + 1 < args.len() => {
                out_f32_path = Some(PathBuf::from(args[i + 1].clone()));
                i += 1;
            }
            other => {
                eprintln!("[ERROR] Unknown argument '{}' (run with --help for usage)", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if no_fast_per_row && (fast_per_row || fast_per_row_smooth_wdown) {
        eprintln!(
            "[ERROR] Flag conflict: --no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown."
        );
        std::process::exit(3);
    }

    if let (Some(m), Some(_)) = (mode_arg, study_arg) {
        if m != BenchmarkMode::Ablation {
            eprintln!("[ERROR] '--study' is only valid with '--mode ablation'");
            std::process::exit(1);
        }
    }
    let mode = match (mode_arg, study_arg) {
        (Some(m), _) => m,
        (None, Some(_)) => BenchmarkMode::Ablation,
        (None, None) => BenchmarkMode::Compare,
    };
    let study = if mode == BenchmarkMode::Ablation {
        Some(study_arg.unwrap_or(AblationStudy::All))
    } else {
        None
    };

    // Handle `--bench-memory` hardware residency calibration early before compare/ablation setup.
    if bench_memory {
        let model_path = model_path_override.clone().unwrap_or_else(default_model_path);
        if !model_path.exists() {
            eprintln!(
                "[ERROR] Model file not found at: {}",
                geru_rt::fs_util::display_repo_relative(&model_path)
            );
            std::process::exit(1);
        }
        let default_cfg = geru_rt::layer_bench::MemoryBenchConfig::default();
        let mb_cfg = geru_rt::layer_bench::MemoryBenchConfig {
            model_path,
            candidate_budgets_mb: bench_memory_budgets,
            max_ram_mb: max_ram_mb_list_arg.as_ref().and_then(|v| v.first().copied()).flatten(),
            max_vram_mb: max_vram_mb_list_arg.as_ref().and_then(|v| v.first().copied()).flatten(),
            allow_shared_vram,
            stream_slots: stream_slots_arg
                .or_else(geru_rt::geru_env::stream_slots)
                .unwrap_or(default_cfg.stream_slots),
            tokens: tokens_override
                .as_ref()
                .and_then(|v| v.first().copied())
                .unwrap_or(default_cfg.tokens),
            threads: threads_override
                .as_ref()
                .and_then(|v| v.first().copied())
                .unwrap_or(8),
            warmup: warmup_override.unwrap_or(default_cfg.warmup),
            reps: reps_override.unwrap_or(default_cfg.reps),
            cooldown_ms: cooldown_override
                .map(|s| s.saturating_mul(1000))
                .unwrap_or(default_cfg.cooldown_ms),
            device,
            gpu_device: gpu_device.clone(),
            strict_cuda,
            fast_per_row,
            fast_per_row_smooth_wdown,
            no_fast_per_row,
        };
        let report = geru_rt::layer_bench::run_memory_bench_sweep(&mb_cfg)?;
        println!("{}", geru_rt::layer_bench::format_console_report(&report));

        let logs_root = geru_rt::fs_util::resolve_logs_dir();
        std::fs::create_dir_all(&logs_root)?;
        let ts = ProcessMemoryTracker::get_timestamp_string();
        let md_path = logs_root.join(format!("memory_bench_{}.md", ts));
        let json_path = logs_root.join(format!("memory_bench_{}.json", ts));
        std::fs::write(&md_path, geru_rt::layer_bench::format_markdown_report(&report))?;
        std::fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
        println!("Memory calibration artifacts written:");
        println!(
            "  - Markdown : {}",
            geru_rt::fs_util::display_repo_relative(&md_path)
        );
        println!(
            "  - JSON     : {}",
            geru_rt::fs_util::display_repo_relative(&json_path)
        );
        return Ok(());
    }

    let stream_slots = stream_slots_arg
        .or_else(geru_rt::geru_env::stream_slots)
        .unwrap_or(geru_rt::memory::DEFAULT_STREAM_SLOTS)
        .clamp(2, geru_rt::memory::MAX_STREAM_SLOTS);

    let memory_profiles = build_memory_profiles(max_vram_mb_list_arg, max_ram_mb_list_arg);

    if gpu_v1_flag && !device_override {
        device = DevicePreference::Gpu;
    }

    // Mode-specific defaults (overridable by explicit CLI flags)
    let (default_warmup, default_reps, default_tokens, default_threads, default_runtimes, default_cooldown, default_stage_profile) =
        match mode {
            BenchmarkMode::Smoke => (
                0usize,
                1usize,
                vec![32usize],
                vec![8usize],
                vec!["geru".to_string()],
                0u64,
                false,
            ),
            BenchmarkMode::Profile => (
                1usize,
                5usize,
                vec![32usize, 512usize],
                vec![8usize],
                vec!["geru".to_string()],
                2u64,
                true,
            ),
            BenchmarkMode::Ablation => (
                1usize,
                5usize,
                vec![32usize, 512usize],
                vec![8usize],
                vec!["geru".to_string()],
                3u64,
                false,
            ),
            BenchmarkMode::Compare if gpu_v1_flag => (
                2usize,
                7usize,
                vec![32usize, 512usize],
                vec![8usize],
                vec!["geru".to_string(), "llamacpp".to_string()],
                5u64,
                false,
            ),
            BenchmarkMode::Compare => (
                1usize,
                5usize,
                vec![32usize, 512usize],
                vec![8usize],
                vec!["geru".to_string(), "llamacpp".to_string()],
                3u64,
                false,
            ),
            BenchmarkMode::Cold if gpu_v1_flag => (
                0usize,
                3usize,
                vec![32usize],
                vec![8usize],
                vec!["geru".to_string(), "llamacpp".to_string()],
                3u64,
                false,
            ),
            BenchmarkMode::Cold => (
                0usize,
                5usize,
                vec![32usize, 512usize],
                vec![8usize],
                vec!["geru".to_string(), "llamacpp".to_string()],
                3u64,
                false,
            ),
        };

    let warmup = warmup_override.unwrap_or(default_warmup);
    let repetitions = reps_override.unwrap_or(default_reps).max(1);
    let default_tokens = if batch_docs > 1 && default_tokens == vec![32usize, 512usize] {
        vec![512usize]
    } else {
        default_tokens
    };
    let token_lengths = tokens_override.unwrap_or(default_tokens);
    let thread_counts = threads_override.unwrap_or(default_threads);
    let runtimes = runtimes_override.unwrap_or(default_runtimes);
    let cooldown_secs = cooldown_override.unwrap_or(default_cooldown);
    let stage_profile = default_stage_profile || stage_profile_flag || deterministic;
    let evict_os_cache = evict_os_cache_override.unwrap_or(mode == BenchmarkMode::Cold);
    let timeout_secs = timeout_override
        .or_else(|| {
            std::env::var("GERU_BENCH_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        })
        .unwrap_or(300);

    let explicit_model_override = model_path_override.is_some();
    let model_path = model_path_override.unwrap_or_else(default_model_path);
    if !model_path.exists() {
        eprintln!(
            "[ERROR] Model file not found at: {}",
            geru_rt::fs_util::display_repo_relative(&model_path)
        );
        std::process::exit(1);
    }

    if let Some(ref prompts_path) = prompts_jsonl_path {
        let profile = *memory_profiles.first().unwrap_or(&MemoryProfile {
            max_vram_mb: None,
            max_ram_mb: None,
        });
        let threads = thread_counts.first().copied().unwrap_or(8).max(1);
        let warmup_settle_ms =
            warmup_settle_ms_override.unwrap_or(if warmup >= 2 { 200 } else { 0 });
        let min_window_ms = if fixed_reps {
            0
        } else {
            min_window_ms_override.unwrap_or(if warmup >= 2 { 250 } else { 0 })
        };
        return run_prompts_jsonl_mode(PromptsJsonlConfig {
            prompts_path: prompts_path.clone(),
            model_path: model_path.clone(),
            threads,
            max_vram_mb: profile.max_vram_mb,
            max_ram_mb: profile.max_ram_mb,
            allow_shared_vram,
            stream_slots,
            device,
            gpu_device: gpu_device.clone(),
            strict_cuda,
            fast_per_row,
            fast_per_row_smooth_wdown,
            no_fast_per_row,
            warmup,
            reps: repetitions,
            warmup_settle_ms,
            min_window_ms,
            fixed_reps,
            ready_sentinel,
            out_f32_path: out_f32_path.clone(),
            timeout_secs,
        });
    }

    let needs_llamacpp = runtimes.iter().any(|r| r == "llamacpp" || r == "llama.cpp");
    let llamacpp_dir = llamacpp_dir_override.unwrap_or_else(|| {
        let selector = gpu_device
            .as_deref()
            .and_then(|s| geru_rt::types::GpuDeviceSelector::parse(s).ok())
            .unwrap_or_default();
        let effective_device = if device == DevicePreference::Auto {
            geru_rt::geru_env::device_preference().unwrap_or(DevicePreference::Auto)
        } else {
            device
        };
        let backend_ovr = geru_rt::geru_env::gpu_backend_override();
        match llamacpp_backend {
            LlamaCppBackend::Cpu => default_llamacpp_dir(),
            LlamaCppBackend::Cuda => match geru_rt::fs_util::resolve_llamacpp_cuda_dir() {
                Some(dir) => dir,
                None if needs_llamacpp => {
                    eprintln!(
                        "[ERROR] benchmarks/runtimes/llama-cpp-cuda not found; run pixi run setup / provision_llamacpp.py or pass --llamacpp-dir"
                    );
                    std::process::exit(1);
                }
                None => default_llamacpp_dir(),
            },
            LlamaCppBackend::Vulkan => match geru_rt::fs_util::resolve_llamacpp_vulkan_dir() {
                Some(dir) => dir,
                None if needs_llamacpp => {
                    eprintln!(
                        "[ERROR] benchmarks/runtimes/llama-cpp-vulkan not found; run pixi run setup / provision_llamacpp.py or pass --llamacpp-dir"
                    );
                    std::process::exit(1);
                }
                None => default_llamacpp_dir(),
            },
            LlamaCppBackend::Auto => match effective_device {
                DevicePreference::Cpu => default_llamacpp_dir(),
                DevicePreference::Vulkan => geru_rt::fs_util::resolve_llamacpp_vulkan_dir()
                    .unwrap_or_else(default_llamacpp_dir),
                DevicePreference::Cuda => geru_rt::fs_util::resolve_llamacpp_cuda_dir()
                    .or_else(geru_rt::fs_util::resolve_llamacpp_vulkan_dir)
                    .unwrap_or_else(default_llamacpp_dir),
                DevicePreference::Gpu => {
                    if !matches!(backend_ovr.as_deref(), Some("vulkan"))
                        && geru_rt::gpu::cuda_backend::CudaContext::probe_available(&selector)
                    {
                        geru_rt::fs_util::resolve_llamacpp_cuda_dir()
                            .or_else(geru_rt::fs_util::resolve_llamacpp_vulkan_dir)
                            .unwrap_or_else(default_llamacpp_dir)
                    } else {
                        geru_rt::fs_util::resolve_llamacpp_vulkan_dir()
                            .unwrap_or_else(default_llamacpp_dir)
                    }
                }
                DevicePreference::Auto => {
                    if matches!(backend_ovr.as_deref(), Some("vulkan")) {
                        geru_rt::fs_util::resolve_llamacpp_vulkan_dir()
                            .unwrap_or_else(default_llamacpp_dir)
                    } else if geru_rt::gpu::cuda_backend::CudaContext::probe_available(&selector) {
                        geru_rt::fs_util::resolve_llamacpp_cuda_dir()
                            .or_else(geru_rt::fs_util::resolve_llamacpp_vulkan_dir)
                            .unwrap_or_else(default_llamacpp_dir)
                    } else if geru_rt::gpu::VulkanContext::probe_available(&selector) {
                        geru_rt::fs_util::resolve_llamacpp_vulkan_dir()
                            .unwrap_or_else(default_llamacpp_dir)
                    } else {
                        default_llamacpp_dir()
                    }
                }
            },
        }
    });
    if quant_track == "4bit" && (!explicit_model_override || (needs_llamacpp && llama_model_override.is_none())) {
        eprintln!(
            "[ERROR] --quant-track 4bit requires explicit 4-bit --model (<name>-q4.geru) and --llama-model (<name>-q4_k_m.gguf); production GERu ships strict-parity W8A8 (`--quant-track 8bit`) because 4-bit failed unmodified >=0.9985 gates."
        );
        std::process::exit(1);
    }
    let llama_model_path = if needs_llamacpp || similarity_only || llama_model_override.is_some() {
        match resolve_llamacpp_gguf_for(&model_path, llama_model_override.as_deref()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[ERROR] {}", e);
                std::process::exit(1);
            }
        }
    } else {
        model_path.clone()
    };
    if needs_llamacpp {
        let req_bin = if batch_docs > 1 {
            llama_server_bin_name()
        } else {
            llama_bench_bin_name()
        };
        let req_exe = llamacpp_dir.join(req_bin);
        if !req_exe.exists() {
            eprintln!(
                "[ERROR] {} not found at: {}",
                req_bin,
                geru_rt::fs_util::display_repo_relative(&req_exe)
            );
            std::process::exit(1);
        }
    }

    let timestamp = ProcessMemoryTracker::get_timestamp_string();
    let logs_root = geru_rt::fs_util::resolve_logs_dir();
    let output_dir = logs_root.join(format!("geru_bench_{}", timestamp));
    std::fs::create_dir_all(&output_dir)?;

    let cpu_name = detect_cpu_brand_string();
    let cpu_freq_ghz = estimate_cpu_freq_ghz();
    let startup_core_clock_mhz = measure_effective_core_clock_mhz(cpu_freq_ghz);
    let power_status = query_power_status();
    let file_size_mib = std::fs::metadata(&model_path)?.len() as f64 / (1024.0 * 1024.0);

    let inventory = geru_rt::gguf::GgufModel::load(&model_path)
        .map_err(|e| format!("report inventory load failed: {e}"))?;
    let llama_inventory = if (needs_llamacpp || similarity_only) && llama_model_path != model_path {
        Some(
            geru_rt::gguf::GgufModel::load(&llama_model_path)
                .map_err(|e| format!("llama.cpp reference inventory load failed: {e}"))?,
        )
    } else {
        None
    };
    let report_layers = inventory.hyperparams.block_count;
    let report_dim = inventory.hyperparams.embedding_length;

    println!("\n==========================================================================================");
    println!("   GERU EMPIRICAL BENCHMARK & 100 Hz HARDWARE EFFICIENCY PROFILER");
    println!("   Mode          : {}", mode.label());
    if let Some(st) = study {
        println!("   Study         : --study {}", st.as_str());
    }
    println!(
        "   CPU Hardware  : {} @ {:.3} GHz TSC (Live Core: {} MHz)",
        cpu_name, cpu_freq_ghz, startup_core_clock_mhz
    );
    println!("   Power Source  : {}", power_status.summary_label());
    println!(
        "   Target Model  : {} ({:.2} MiB, {} layers, d_model={})",
        geru_rt::fs_util::display_repo_relative(Path::new(&model_path)),
        file_size_mib,
        report_layers,
        report_dim
    );
    if needs_llamacpp || similarity_only || llama_model_override.is_some() {
        let llama_size_mib = std::fs::metadata(&llama_model_path)
            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        println!(
            "   llama.cpp Ref : {} ({:.2} MiB)",
            geru_rt::fs_util::display_repo_relative(Path::new(&llama_model_path)),
            llama_size_mib
        );
    }
    if needs_llamacpp {
        println!(
            "   llama.cpp Dir : {} (backend={})",
            geru_rt::fs_util::display_repo_relative(&llamacpp_dir),
            llamacpp_backend.as_str()
        );
    }
    println!(
        "   Memory Budget : [{}] (stream_slots={}, allow_shared_vram={})",
        memory_profiles
            .iter()
            .map(|p| p.display_label())
            .collect::<Vec<_>>()
            .join("; "),
        stream_slots,
        allow_shared_vram
    );
    println!("   Device Pref   : {}", device);
    println!("   Quant Track   : {}", quant_track);
    if gpu_v1_flag {
        println!("   GPU Bench v1  : ENABLED (Peak RAM, Alloc VRAM, Peak VRAM, IsoClk; NVML Mem/Power/Throttle)");
    }
    println!("   Runtimes      : {:?}", runtimes);
    if mode == BenchmarkMode::Cold || evict_os_cache {
        println!(
            "   OS Cache Evict: {}",
            if evict_os_cache {
                "ENABLED per cold spawn (unbuffered OS purge)"
            } else {
                "DISABLED (--no-evict-os-cache; warm page cache control)"
            }
        );
    }
    println!(
        "   Schedule      : warmup = {}, reps = {}, tokens = {:?}, batch_docs = {}, threads = {:?}, stage_profile = {}, telemetry = {}, cooldown = {}s, timeout = {}s",
        warmup,
        repetitions,
        token_lengths,
        batch_docs,
        thread_counts,
        stage_profile,
        !no_telemetry_flag,
        cooldown_secs,
        timeout_secs
    );
    println!(
        "   Output Dir    : {}",
        geru_rt::fs_util::display_repo_relative(Path::new(&output_dir))
    );
    println!("==========================================================================================");
    if power_status.is_on_battery() || power_status.battery_saver {
        println!(
            "   [POWER WARNING] Host is on {}: CPU TDP/boost throttling active!",
            power_status.summary_label()
        );
        println!("                   Do NOT compare raw tok/s against AC baselines; inspect FLOP/cyc/core.");
        println!("==========================================================================================");
    }
    if repetitions < 5
        && matches!(
            mode,
            BenchmarkMode::Compare | BenchmarkMode::Cold | BenchmarkMode::Ablation
        )
        && !(gpu_v1_flag && mode == BenchmarkMode::Cold && repetitions >= 3)
    {
        println!(
            "   [STATISTICAL WARNING] reps = {} < 5; Mean ± SD estimates may be noisy. Use --reps >= 5 for publication numbers.",
            repetitions
        );
        println!("==========================================================================================");
    }
    println!();

    let config = BenchConfig {
        mode,
        study,
        stage_profile,
        no_telemetry: no_telemetry_flag,
        evict_os_cache,
        model_path: model_path.clone(),
        llama_model_path: llama_model_path.clone(),
        llamacpp_dir,
        llamacpp_backend,
        output_dir: output_dir.clone(),
        token_lengths: token_lengths.clone(),
        batch_docs,
        thread_counts: thread_counts.clone(),
        memory_profiles: memory_profiles.clone(),
        stream_slots,
        allow_shared_vram,
        runtimes: runtimes.clone(),
        warmup,
        repetitions,
        warmup_settle_ms: warmup_settle_ms_override.unwrap_or(0),
        min_window_ms: if fixed_reps {
            0
        } else {
            min_window_ms_override.unwrap_or(0)
        },
        fixed_reps,
        cooldown_secs,
        timeout_secs,
        cpu_name: cpu_name.clone(),
        cpu_freq_ghz,
        deterministic,
        device,
        gpu_device: gpu_device.clone(),
        strict_cuda,
        fast_per_row,
        fast_per_row_smooth_wdown,
        no_fast_per_row,
        verbose,
        quant_track: quant_track.clone(),
        gpu_v1: gpu_v1_flag,
    };

    // Build analytic work decks for every token length (used for GFLOP/s and Effective BW GB/s).
    let mut decks: Vec<(usize, deck::WorkDeck)> = Vec::new();
    for &tokens in &config.token_lengths {
        let d = deck::build_deck(&inventory, tokens)
            .map_err(|e| format!("deck build failed: {e}"))?;
        if config.deterministic || config.mode != BenchmarkMode::Smoke {
            println!(
                "  [WorkDeck p={:<4}] {:.3} GFLOP/pass | {} layers | last-token N=1 fold: {}",
                tokens,
                d.total_flops as f64 / 1e9,
                d.n_layers,
                d.final_layer_n1
            );
        }
        decks.push((tokens, d));
    }
    if config.deterministic || config.mode != BenchmarkMode::Smoke {
        println!();
    }

    let mut protocol_narrative = String::new();
    let mut observed_envs: Vec<(String, String)> = Vec::new();
    let mut integrity_stamps: Vec<CellIntegrityStamp> = Vec::new();
    let mut reconciliation: Vec<ReconciliationSample> = Vec::new();
    let mut protocol_elevated = false;

    if config.deterministic {
        let elevated = protocol::is_elevated().unwrap_or(false);
        protocol_elevated = elevated;
        let power_plan = protocol::active_power_plan().unwrap_or_else(|| "UNDETERMINED".to_string());
        let thermal = protocol::query_thermal();
        let thermal_policy = protocol::thermal_policy_raw();
        for (var, default_desc) in [
            ("GERU_WARM_AHEAD", "default ON (unset => budget-capped reader active)"),
            ("GERU_ROWQ8", "default ON (unset => per-row Q8 requant kernel gate open)"),
            ("GERU_STREAM", "default ON (unset => streaming policy gate open)"),
            ("GERU_MAX_VRAM_MB", "default auto (unset => auto-sized VRAM residency)"),
            ("GERU_MAX_RAM_MB", "default auto (unset => auto-sized Host RAM residency)"),
            ("GERU_STREAM_SLOTS", "default 2 (unset => 2-slot async ring buffer)"),
        ] {
            let val = std::env::var(var).unwrap_or_else(|_| default_desc.to_string());
            observed_envs.push((var.to_string(), val));
        }
        protocol_narrative.push_str(&format!(
            "- Shell elevation at launch: {}. Power plan: `{}`. Thermal-zone snapshot: {}.\n",
            if elevated { "elevated" } else { "NOT elevated (detection-only)" },
            power_plan,
            if thermal.zones_c.is_empty() { "not exposed" } else { "captured" }
        ));
        if let Some(t) = thermal_policy {
            let head: Vec<&str> = t.lines().take(24).collect();
            protocol_narrative.push_str(&format!(
                "\n```text\n{}\n```\n",
                head.join("\n")
            ));
        }
    }

    // Step 1: Cross-Runtime Numerical Cosine Parity Verification
    // Skipped in `--mode cold` (unless `--similarity-only`) so `llama-server` / `GeruEngine` do not pre-warm OS page caches before cold spawns.
    let verification = if (needs_llamacpp && config.mode != BenchmarkMode::Cold) || similarity_only {
        println!("------------------------------------------------------------------------------------------");
        println!(" STEP 1: NUMERICAL COSINE SIMILARITY & MATHEMATICAL ACCURACY VERIFICATION");
        println!("------------------------------------------------------------------------------------------");
        let v = run_cosine_similarity_verification(
            &config,
            *memory_profiles.first().unwrap_or(&MemoryProfile {
                max_vram_mb: None,
                max_ram_mb: None,
            }),
        )?;
        println!(
            "  Cosine Similarity   : {:.8} (Threshold >= 0.9900)",
            v.cosine_similarity
        );
        println!("  Euclidean Distance  : {:.8}", v.euclidean_distance);
        println!("  GERu First 8        : {:?}", v.geru_first_8);
        println!("  llama.cpp First 8   : {:?}", v.llamacpp_first_8);
        if v.cosine_similarity >= 0.990 {
            println!("  [PASS] Cross-runtime mathematical equivalence verified!\n");
        } else {
            println!("  [WARN] Cosine similarity below 0.9900 threshold.\n");
        }
        if similarity_only {
            println!("[similarity-only] stopping after parity gate by request");
            return Ok(());
        }
        cooldown(config.cooldown_secs);
        Some(v)
    } else {
        None
    };

    // Assemble RuntimeRunner instances according to `--mode` & `--study`
    let runners: Vec<Box<dyn RuntimeRunner>> = if config.mode == BenchmarkMode::Ablation {
        build_ablation_runners(&config, config.study.unwrap_or(AblationStudy::All), &inventory)
    } else {
        let mut r: Vec<Box<dyn RuntimeRunner>> = Vec::new();
        for rt in &config.runtimes {
            match rt.as_str() {
                "llamacpp" | "llama.cpp" => {
                    r.push(Box::new(LlamaCppRunner::default()));
                }
                "geru" => {
                    for &profile in &config.memory_profiles {
                        r.push(Box::new(GeruRunner::new(profile, config.stream_slots)));
                    }
                }
                other => {
                    eprintln!(
                        "[WARN] Unknown runtime '{}' ignored (supported: geru, llamacpp)",
                        other
                    );
                }
            }
        }
        r
    };
    if runners.is_empty() {
        return Err("No valid benchmark runners assembled for the selected mode/study.".into());
    }

    let (boost_guard, boost_note, _boost_before) = if config.deterministic {
        let (guard, note, before) = protocol::BoostModeGuard::engage();
        println!("[PROTOCOL] {}", note);
        (guard, note, before)
    } else {
        (None, String::new(), protocol::BoostModeSetting::default())
    };
    let protocol_pinned = boost_guard.is_some();

    let total_cells = config.token_lengths.len() * config.thread_counts.len() * runners.len();
    let mut current_cell = 0usize;

    let mut all_raw_runs: Vec<SingleRunResult> = Vec::new();
    let mut all_agg_results: Vec<AggregatedResult> = Vec::new();

    for &tokens in &config.token_lengths {
        let deck_flops = decks
            .iter()
            .find(|(t, _)| *t == tokens)
            .map_or(0, |(_, d)| d.total_flops);

        for &threads in &config.thread_counts {
            for runner in &runners {
                current_cell += 1;
                let is_geru = runner.id() == "geru";

                if config.deterministic {
                    let stamp_clock = protocol::snapshot_cpu_clock();
                    let observed = protocol::describe_boost_now();
                    integrity_stamps.push(CellIntegrityStamp {
                        engine: runner.display_name(),
                        tokens,
                        threads,
                        boost_state: boost_stamp_text(&observed, protocol_pinned),
                        clock: stamp_clock,
                    });
                }

                println!(
                    "[{}/{}] Running {}: tokens = {}, threads = {}, warmup = {}, reps = {}...",
                    current_cell,
                    total_cells,
                    runner.display_name(),
                    tokens,
                    threads,
                    config.warmup,
                    config.repetitions
                );

                let cell_out = runner.run_cell(
                    &config,
                    tokens,
                    threads,
                    deck_flops,
                    &inventory,
                    llama_inventory.as_ref(),
                )?;

                if is_geru && config.deterministic {
                    log_deck_reconciliation(&decks, tokens, threads, &cell_out.engine_flops);
                    reconciliation.push(ReconciliationSample {
                        tokens,
                        threads,
                        deck_total_flops: deck_flops,
                        engine_stage_flops: cell_out.engine_flops.clone(),
                    });
                }

                let mut agg = cell_out.aggregated;
                if let Some(ref csv_s) = agg.csv_path {
                    agg.csv_path =
                        Some(geru_rt::fs_util::display_repo_relative(Path::new(csv_s)));
                }

                if config.mode == BenchmarkMode::Cold {
                    println!(
                        "  -> {:<18} [t={:<2}, p={:<4}] ColdOpen={:>7.2}±{:<5.2}ms | 1st={:>7.2}±{:<5.2}ms | TTFE={:>7.2}±{:<5.2}ms | Evict={} | Peak RAM {:>7.2} MiB | {} MHz",
                        agg.engine,
                        agg.threads,
                        agg.tokens,
                        agg.cold_open_ms,
                        agg.cold_open_std_ms,
                        agg.first_embed_ms,
                        agg.first_embed_std_ms,
                        agg.ttfe_ms,
                        agg.ttfe_std_ms,
                        if agg.os_cache_evicted { "ON" } else { "OFF" },
                        agg.peak_working_set_mib,
                        agg.clock_mhz
                    );
                } else {
                    let vram_note = if agg.peak_vram_mib > 0.0 {
                        format!(" | VRAM {:>7.2} MiB [{}]", agg.peak_vram_mib, agg.backend)
                    } else if !agg.backend.is_empty() {
                        format!(" [{}]", agg.backend)
                    } else {
                        String::new()
                    };
                    println!(
                        "  -> {:<18} [t={:<2}, p={:<4}] TTFE={:>7.2}ms | Mean={:>7.2}±{:<5.2}ms (Min={:.2}, p50={:.2}, Max={:.2}, CV={:.2}%) | {:>7.2} tok/s | {:>6.2} GFLOP/s | BW {:>5.2} GB/s | CPU {:>5.1}% (pk {:>5.1}%) | Peak RAM {:>7.2} MiB{} | {} MHz",
                        agg.engine,
                        agg.threads,
                        agg.tokens,
                        agg.ttfe_ms,
                        agg.latency_mean_ms,
                        agg.latency_std_ms,
                        agg.latency_min_ms,
                        agg.latency_p50_ms,
                        agg.latency_max_ms,
                        agg.cv_pct,
                        agg.throughput_tok_s,
                        agg.gflops_per_sec,
                        agg.effective_bw_gb_s,
                        agg.mean_cpu_util_pct,
                        agg.peak_cpu_util_pct,
                        agg.peak_working_set_mib,
                        vram_note,
                        agg.clock_mhz
                    );
                }

                all_raw_runs.extend(cell_out.runs);
                all_agg_results.push(agg);

                if current_cell < total_cells {
                    cooldown(config.cooldown_secs);
                }
            }
        }
    }

    drop(boost_guard);

    let speedup_comparisons = build_speedup_comparisons(&all_agg_results, config.mode);

    // Print Console Summary Tables
    println!();
    match config.mode {
        BenchmarkMode::Smoke => print_smoke_sanity_table(&all_agg_results),
        BenchmarkMode::Ablation => {
            print_llama_bench_table(&all_agg_results);
            print_ablation_summary(&all_agg_results);
        }
        BenchmarkMode::Cold => {
            print_cold_bench_table(&all_agg_results);
            print_speedup_summary_table(&speedup_comparisons);
        }
        BenchmarkMode::Compare => {
            print_llama_bench_table(&all_agg_results);
            print_speedup_summary_table(&speedup_comparisons);
        }
        BenchmarkMode::Profile => {
            print_llama_bench_table(&all_agg_results);
            for agg in &all_agg_results {
                if let Some(ref gp) = agg.gpu_detailed_profile {
                    println!("{}", gp.format_ascii());
                }
                if agg.private_commit_mib > 0.0 {
                    println!(
                        "  [Profiler-Only Virtual Memory Audit] {} ({}t): Private Commit = {:.2} MiB | Peak Physical Working Set = {:.2} MiB",
                        agg.engine, agg.tokens, agg.private_commit_mib, agg.peak_working_set_mib
                    );
                }
            }
        }
    }
    if config.mode != BenchmarkMode::Profile && config.stage_profile {
        for agg in &all_agg_results {
            if let Some(ref gp) = agg.gpu_detailed_profile {
                println!("{}", gp.format_ascii());
            }
            if agg.private_commit_mib > 0.0 {
                println!(
                    "  [Profiler-Only Virtual Memory Audit] {} ({}t): Private Commit = {:.2} MiB | Peak Physical Working Set = {:.2} MiB",
                    agg.engine, agg.tokens, agg.private_commit_mib, agg.peak_working_set_mib
                );
            }
        }
    }

    // Write JSON + Markdown Reports
    let budget_labels: Vec<String> = config
        .memory_profiles
        .iter()
        .map(|p| p.display_label())
        .collect();
    let benchmark_mode_str = format!(
        "mode={} (study={:?}, gpu_v1={}, budgets={:?}, stream_slots={}, runtimes={:?})",
        config.mode.as_str(),
        config.study.map(|s| s.as_str()),
        config.gpu_v1,
        budget_labels,
        config.stream_slots,
        config.runtimes
    );
    let report = FullBenchmarkReport {
        timestamp: timestamp.clone(),
        geru_version: env!("CARGO_PKG_VERSION").to_string(),
        mode: config.mode.as_str().to_string(),
        study: config.study.map(|s| s.as_str().to_string()),
        quant_track: config.quant_track.clone(),
        gpu_v1: config.gpu_v1,
        evict_os_cache: config.evict_os_cache,
        benchmark_mode: benchmark_mode_str,
        cpu_name: config.cpu_name.clone(),
        cpu_freq_ghz: config.cpu_freq_ghz,
        startup_core_clock_mhz,
        power_status,
        model_path: geru_rt::fs_util::display_repo_relative(&config.model_path),
        llama_model_path: if needs_llamacpp || similarity_only || llama_model_override.is_some() {
            Some(geru_rt::fs_util::display_repo_relative(&config.llama_model_path))
        } else {
            None
        },
        model_size_mib: file_size_mib,
        total_layers: report_layers,
        embedding_dim: report_dim,
        verification: verification.clone(),
        matrix_results: all_agg_results.clone(),
        speedup_comparisons,
        raw_runs: all_raw_runs.clone(),
    };

    let json_path = output_dir.join("geru_benchmark_report.json");
    std::fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;

    let mut md_content = generate_markdown_report(&report);
    if config.deterministic {
        let llama_cells: Vec<AggregatedResult> = all_agg_results
            .iter()
            .filter(|r| r.engine.contains("llama"))
            .cloned()
            .collect();
        let geru_cells: Vec<AggregatedResult> = all_agg_results
            .iter()
            .filter(|r| r.engine.contains("GERu") || r.engine.contains("geru"))
            .cloned()
            .collect();
        md_content.push_str(&generate_deterministic_appendix(
            &config,
            &decks,
            &report.matrix_results,
            &[&llama_cells[..], &geru_cells[..]],
            &protocol_narrative,
            &integrity_stamps,
            &observed_envs,
            &reconciliation,
            &boost_note,
            protocol_elevated,
        ));
    }
    let md_path = output_dir.join("geru_benchmark_report.md");
    std::fs::write(&md_path, &md_content)?;

    println!(
        "Artifacts written to {}:",
        geru_rt::fs_util::display_repo_relative(Path::new(&output_dir))
    );
    println!(
        "  - JSON Report : {}",
        geru_rt::fs_util::display_repo_relative(Path::new(&json_path))
    );
    println!(
        "  - MD Report   : {}",
        geru_rt::fs_util::display_repo_relative(Path::new(&md_path))
    );
    for agg in &all_agg_results {
        if let Some(ref csv) = agg.csv_path {
            println!("  - 100 Hz CSV  : {}", csv);
        }
    }
    println!();

    Ok(())
}

fn build_ablation_runners(
    config: &BenchConfig,
    study: AblationStudy,
    inventory: &geru_rt::gguf::GgufModel,
) -> Vec<Box<dyn RuntimeRunner>> {
    let mut out: Vec<Box<dyn RuntimeRunner>> = Vec::new();
    let geru_path = find_sibling_geru(&config.model_path);
    let q8_gguf = find_sibling_q8_gguf(&config.model_path);
    let include_kernels = matches!(study, AblationStudy::Kernels | AblationStudy::All);
    let include_format = matches!(study, AblationStudy::Format | AblationStudy::All);
    let include_streaming = matches!(study, AblationStudy::Streaming | AblationStudy::All);

    if include_kernels {
        if let Some(ref q8) = q8_gguf {
            out.push(Box::new(GeruRunner::ablation(
                "abl_k1_q8_0_base",
                "K1: Q8_0 + FP32 Attn + Full Final",
                "kernels",
                Some(q8.clone()),
                None,
                None,
                config.stream_slots,
                true,
                vec![
                    ("GERU_ROWQ8".into(), "0".into()),
                    ("GERU_BF16_ATTN".into(), "0".into()),
                    ("GERU_F16_REQUANT".into(), "0".into()),
                ],
            )));
            out.push(Box::new(GeruRunner::ablation(
                "abl_k2_rowq8",
                "K2: + Rowq8 128B VNNI Panels",
                "kernels",
                Some(q8.clone()),
                None,
                None,
                config.stream_slots,
                true,
                vec![
                    ("GERU_ROWQ8".into(), "1".into()),
                    ("GERU_BF16_ATTN".into(), "0".into()),
                    ("GERU_F16_REQUANT".into(), "0".into()),
                ],
            )));
        } else {
            println!(
                "[INFO] Kernels ablation: sibling *-q8_0.gguf not found near '{}'; skipping Q8_0 baseline arms K1..K2.",
                geru_rt::fs_util::display_repo_relative(&config.model_path)
            );
        }

        let target_geru = geru_path.clone().unwrap_or_else(|| config.model_path.clone());
        out.push(Box::new(GeruRunner::ablation(
            "abl_k3_blockq8_bf16_embd",
            "K3: + Blockq8 SwiGLU & BF16 Embd (.geru)",
            "kernels",
            Some(target_geru.clone()),
            None,
            None,
            config.stream_slots,
            true,
            vec![
                ("GERU_ROWQ8".into(), "1".into()),
                ("GERU_BF16_ATTN".into(), "0".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_k4_bf16_gqa",
            "K4: + BF16 Direct GQA Attention",
            "kernels",
            Some(target_geru.clone()),
            None,
            None,
            config.stream_slots,
            true,
            vec![
                ("GERU_ROWQ8".into(), "1".into()),
                ("GERU_BF16_ATTN".into(), "1".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_k5_final_n1_slice",
            "K5: + Final-Layer N=1 Slicing (Full)",
            "kernels",
            Some(target_geru),
            None,
            None,
            config.stream_slots,
            false,
            vec![
                ("GERU_ROWQ8".into(), "1".into()),
                ("GERU_BF16_ATTN".into(), "1".into()),
            ],
        )));
    }

    if include_format {
        let target_geru = geru_path.unwrap_or_else(|| config.model_path.clone());
        if let Some(ref q8) = q8_gguf {
            let bench_exe = config.llamacpp_dir.join(llama_bench_bin_name());
            if bench_exe.is_file() {
                out.push(Box::new(LlamaCppRunner::ablation(
                    "abl_f1_llamacpp_q8_0",
                    "F1: llama.cpp Q8_0.gguf",
                    "format",
                    Some(q8.clone()),
                )));
            }
            out.push(Box::new(GeruRunner::ablation(
                "abl_f2_q8_runtime_pack",
                "F2: GERu on Q8_0.gguf (Runtime Pack)",
                "format",
                Some(q8.clone()),
                None,
                None,
                config.stream_slots,
                false,
                vec![
                    ("GERU_ROWQ8".into(), "1".into()),
                    ("GERU_F16_REQUANT".into(), "0".into()),
                ],
            )));
        }
        out.push(Box::new(GeruRunner::ablation(
            "abl_f3_standalone_geru",
            "F3: Standalone .geru (v0.1)",
            "format",
            Some(target_geru),
            None,
            None,
            config.stream_slots,
            false,
            vec![],
        )));
    }

    if include_streaming {
        let layer_bytes: Vec<u64> = inventory
            .layers
            .iter()
            .map(|l| (l.total_bytes as u64).max(4096))
            .collect();
        let token_embd_bytes = inventory
            .global_tensors
            .token_embd
            .as_ref()
            .map_or(0, |t| t.byte_len);
        let fixed_est = geru_rt::estimate_cpu_fixed_ram_bytes(
            32 * 1024 * 1024,
            2 * 1024 * 1024,
            token_embd_bytes,
        );
        let s2_ram_mb = geru_rt::budget_mb_for_target_cpu_layers(&layer_bytes, fixed_est, 1, 2);
        let cap_layers = 8.min(layer_bytes.len().max(1));
        let cap_ram_mb = config
            .memory_profiles
            .iter()
            .find_map(|p| p.max_ram_mb)
            .unwrap_or_else(|| {
                geru_rt::budget_mb_for_target_cpu_layers(&layer_bytes, fixed_est, cap_layers, 2)
            });
        let cap_ram_mb_s4 = config
            .memory_profiles
            .iter()
            .find_map(|p| p.max_ram_mb)
            .unwrap_or_else(|| {
                geru_rt::budget_mb_for_target_cpu_layers(&layer_bytes, fixed_est, cap_layers, 4)
            });

        out.push(Box::new(GeruRunner::ablation(
            "abl_s1_ram_auto",
            "S1: Unbounded In-RAM (ram=auto)",
            "streaming",
            None,
            None,
            None,
            2,
            false,
            vec![
                ("GERU_STREAM".into(), "1".into()),
                ("GERU_WARM_AHEAD".into(), "1".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_s2_single_slot_sync",
            format!("S2: Single-Slot Min-RAM Sync (ram={} MiB, stream=0)", s2_ram_mb),
            "streaming",
            None,
            None,
            Some(s2_ram_mb),
            2,
            false,
            vec![
                ("GERU_STREAM".into(), "0".into()),
                ("GERU_WARM_AHEAD".into(), "0".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_s3_sync_ring",
            format!("S3: Bounded Sync Ring (ram={} MiB, stream=0)", cap_ram_mb),
            "streaming",
            None,
            None,
            Some(cap_ram_mb),
            2,
            false,
            vec![
                ("GERU_STREAM".into(), "0".into()),
                ("GERU_WARM_AHEAD".into(), "0".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_s4_async_no_warm",
            format!("S4: Async S=2 Ring (ram={} MiB, warm_ahead=0)", cap_ram_mb),
            "streaming",
            None,
            None,
            Some(cap_ram_mb),
            2,
            false,
            vec![
                ("GERU_STREAM".into(), "1".into()),
                ("GERU_WARM_AHEAD".into(), "0".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_s5_async_s2_default",
            format!("S5: Async S=2 + Warm-Ahead (ram={} MiB, Default)", cap_ram_mb),
            "streaming",
            None,
            None,
            Some(cap_ram_mb),
            2,
            false,
            vec![
                ("GERU_STREAM".into(), "1".into()),
                ("GERU_WARM_AHEAD".into(), "1".into()),
            ],
        )));
        out.push(Box::new(GeruRunner::ablation(
            "abl_s6_async_s4",
            format!("S6: Async S=4 + Warm-Ahead (ram={} MiB, slots=4)", cap_ram_mb_s4),
            "streaming",
            None,
            None,
            Some(cap_ram_mb_s4),
            4,
            false,
            vec![
                ("GERU_STREAM".into(), "1".into()),
                ("GERU_WARM_AHEAD".into(), "1".into()),
            ],
        )));
    }

    out
}

fn cooldown(secs: u64) {
    if secs > 0 {
        std::thread::sleep(Duration::from_secs(secs));
    }
}

fn fmt_vram_opt(mib: f64) -> String {
    if mib > 0.0 {
        format!("{:>6.1} MiB", mib)
    } else {
        "-".to_string()
    }
}

fn is_gpu_backend_name(backend: &str) -> bool {
    let lb = backend.trim().to_ascii_lowercase();
    lb == "cuda" || lb.contains("vulkan") || lb == "gpu"
}

fn format_nvml_telemetry_line(nvml: &NvmlTelemetrySnapshot) -> String {
    let sm_str = nvml
        .sm_clock_mhz
        .map(|m| format!("{m} MHz"))
        .unwrap_or_else(|| "N/A".to_string());
    let mem_str = nvml
        .mem_clock_mhz
        .map(|m| format!("{m} MHz"))
        .unwrap_or_else(|| "N/A".to_string());
    let pwr_str = nvml
        .power_mw
        .map(|mw| format!("{:.2} W", mw as f64 / 1000.0))
        .unwrap_or_else(|| "N/A".to_string());
    let thr_str = if nvml.throttle_labels.is_empty() {
        nvml.throttle_reasons
            .map(|r| format!("0x{r:x}"))
            .unwrap_or_else(|| "N/A".to_string())
    } else {
        nvml.throttle_labels.join(",")
    };
    format!(
        "SM Clock={} | Mem Clock={} | Power={} | Throttle={}",
        sm_str, mem_str, pwr_str, thr_str
    )
}

fn print_nvml_telemetry_footer(results: &[AggregatedResult]) {
    let gpu_rows: Vec<&AggregatedResult> = results
        .iter()
        .filter(|r| r.nvml_telemetry.is_some())
        .collect();
    if gpu_rows.is_empty() {
        return;
    }
    println!(" NVML GPU Telemetry (Active / Post-Window):");
    for r in gpu_rows {
        if let Some(ref nvml) = r.nvml_telemetry {
            println!(
                "  - {:<24} [p={:<4}] {}",
                r.engine,
                r.tokens,
                format_nvml_telemetry_line(nvml)
            );
        }
    }
    println!();
}

fn print_smoke_sanity_table(results: &[AggregatedResult]) {
    println!("=========================================================================================================================================================");
    println!(" SMOKE & SANITY GATE SUMMARY (--mode smoke)");
    println!("=========================================================================================================================================================");
    println!(
        "| {:<20} | {:>5} | {:>3} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>10} | {:>10} | {:>6} | {:>9} |",
        "Engine", "Tok", "Thd", "Open (ms)", "1st (ms)", "TTFE (ms)", "tok/s", "GFLOP/s", "Peak RAM", "Peak VRAM", "Alloc VRAM", "Finite", "L2 Norm"
    );
    println!("|----------------------|-------|-----|-----------|-----------|-----------|-----------|-----------|------------|------------|------------|--------|-----------|");
    for r in results {
        let l2_ok = (r.sanity_l2_norm - 1.0).abs() <= 1e-3;
        println!(
            "| {:<20} | {:>5} | {:>3} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>7.2} MiB | {:>10} | {:>10} | {:>6} | {:.5} {} |",
            r.engine,
            r.tokens,
            r.threads,
            r.cold_open_ms,
            r.first_embed_ms,
            r.ttfe_ms,
            r.throughput_tok_s,
            r.gflops_per_sec,
            r.peak_working_set_mib,
            fmt_vram_opt(r.peak_vram_mib),
            fmt_vram_opt(r.allocated_vram_mib),
            if r.sanity_finite { "PASS" } else { "FAIL" },
            r.sanity_l2_norm,
            if l2_ok { "✓" } else { "!" }
        );
    }
    println!("=========================================================================================================================================================\n");
}

fn print_llama_bench_table(results: &[AggregatedResult]) {
    println!("==========================================================================================================================================================================================");
    println!(" LLAMA-BENCH-GRADE EMPIRICAL BENCHMARK & 100 Hz TELEMETRY SUMMARY");
    println!("==========================================================================================================================================================================================");
    println!(
        "| {:<28} | {:<7} | {:>4} | {:>3} | {:>4} | {:>9} | {:>15} | {:>8} | {:>6} | {:>9} | {:>8} | {:>8} | {:>12} | {:>10} | {:>10} | {:>10} | {:>7} |",
        "Engine / Arm", "Backend", "Tok", "Thd", "Reps", "TTFE (ms)", "Mean ± σ (ms)", "p50", "CV%", "tok/s", "GFLOP/s", "BW GB/s", "CPU % (pk)", "Peak RAM", "Peak VRAM", "Alloc VRAM", "Clock"
    );
    println!("|------------------------------|---------|------|-----|------|-----------|-----------------|----------|--------|-----------|----------|----------|--------------|------------|------------|------------|---------|");
    for r in results {
        let mean_std = format!("{:.2} ± {:.2}", r.latency_mean_ms, r.latency_std_ms);
        let cpu_str = format!("{:.1}% ({:.0}%)", r.mean_cpu_util_pct, r.peak_cpu_util_pct);
        let backend_str = if r.backend.is_empty() { "-" } else { r.backend.as_str() };
        let vram_str = fmt_vram_opt(r.peak_vram_mib);
        let alloc_vram_str = fmt_vram_opt(r.allocated_vram_mib);
        println!(
            "| {:<28} | {:<7} | {:>4} | {:>3} | {:>4} | {:>9.2} | {:>15} | {:>8.2} | {:>5.2}% | {:>9.2} | {:>8.2} | {:>8.2} | {:>12} | {:>7.2} MiB | {:>10} | {:>10} | {:>4}MHz |",
            r.engine,
            backend_str,
            r.tokens,
            r.threads,
            r.repetitions,
            r.ttfe_ms,
            mean_std,
            r.latency_p50_ms,
            r.cv_pct,
            r.throughput_tok_s,
            r.gflops_per_sec,
            r.effective_bw_gb_s,
            cpu_str,
            r.peak_working_set_mib,
            vram_str,
            alloc_vram_str,
            r.clock_mhz
        );
    }
    println!("==========================================================================================================================================================================================\n");
    print_nvml_telemetry_footer(results);
}

fn collect_ablation_groups<'a>(
    results: &'a [AggregatedResult],
) -> Vec<(String, usize, usize, Vec<&'a AggregatedResult>)> {
    let mut keys: Vec<(String, usize, usize)> = Vec::new();
    for r in results {
        let Some(ref g) = r.study_group else {
            continue;
        };
        let key = (g.clone(), r.tokens, r.threads);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys.into_iter()
        .map(|(g, tok, thd)| {
            let rows: Vec<&'a AggregatedResult> = results
                .iter()
                .filter(|r| r.study_group.as_deref() == Some(g.as_str()) && r.tokens == tok && r.threads == thd)
                .collect();
            (g, tok, thd, rows)
        })
        .collect()
}

fn compute_mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    if vals.len() < 2 {
        return (mean, 0.0);
    }
    let var = vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.max(0.0).sqrt())
}

fn propagate_ratio_std(
    base_mean: f64,
    base_std: f64,
    cand_mean: f64,
    cand_std: f64,
) -> (f64, f64) {
    if base_mean <= 0.0 || cand_mean <= 0.0 {
        return (0.0, 0.0);
    }
    let ratio = base_mean / cand_mean;
    let rel_b = base_std / base_mean;
    let rel_c = cand_std / cand_mean;
    let std = ratio * (rel_b * rel_b + rel_c * rel_c).sqrt();
    (ratio, std)
}

fn propagate_ratio_se(
    base_mean: f64,
    base_std: f64,
    n_base: usize,
    cand_mean: f64,
    cand_std: f64,
    n_cand: usize,
) -> f64 {
    if base_mean <= 0.0 || cand_mean <= 0.0 || n_base == 0 || n_cand == 0 {
        return 0.0;
    }
    let ratio = base_mean / cand_mean;
    let rel_se_b2 = (base_std / base_mean).powi(2) / (n_base as f64);
    let rel_se_c2 = (cand_std / cand_mean).powi(2) / (n_cand as f64);
    ratio * (rel_se_b2 + rel_se_c2).sqrt()
}

fn build_speedup_comparisons(
    results: &[AggregatedResult],
    mode: BenchmarkMode,
) -> Vec<SpeedupComparisonRow> {
    let mut keys: Vec<(usize, usize)> = Vec::new();
    for r in results {
        let k = (r.tokens, r.threads);
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let use_cold = mode == BenchmarkMode::Cold;
    let metric_kind = if use_cold { "cold_ttfe_ms" } else { "warm_mean_ms" };
    let mut rows = Vec::new();
    for (tokens, threads) in keys {
        let Some(base) = results
            .iter()
            .find(|r| r.tokens == tokens && r.threads == threads && r.engine.contains("llama"))
        else {
            continue;
        };
        for cand in results
            .iter()
            .filter(|r| r.tokens == tokens && r.threads == threads && !r.engine.contains("llama"))
        {
            let (b_mean, b_std) = if use_cold {
                (base.ttfe_ms, base.ttfe_std_ms)
            } else {
                (base.latency_mean_ms, base.latency_std_ms)
            };
            let (c_mean, c_std) = if use_cold {
                (cand.ttfe_ms, cand.ttfe_std_ms)
            } else {
                (cand.latency_mean_ms, cand.latency_std_ms)
            };
            if b_mean <= 0.0 || c_mean <= 0.0 {
                continue;
            }
            let (ratio, ratio_std) = propagate_ratio_std(b_mean, b_std, c_mean, c_std);
            let ratio_se = propagate_ratio_se(
                b_mean,
                b_std,
                base.repetitions.max(1),
                c_mean,
                c_std,
                cand.repetitions.max(1),
            );
            let same_clock_domain =
                is_gpu_backend_name(&base.backend) == is_gpu_backend_name(&cand.backend);
            let clock_norm = if !use_cold
                && same_clock_domain
                && base.clock_mhz > 0
                && cand.clock_mhz > 0
                && c_mean > 0.0
            {
                Some((b_mean * base.clock_mhz as f64) / (c_mean * cand.clock_mhz as f64))
            } else {
                None
            };
            let ram_reduction_pct = if base.peak_working_set_mib > 0.0 {
                ((base.peak_working_set_mib - cand.peak_working_set_mib)
                    / base.peak_working_set_mib)
                    * 100.0
            } else {
                0.0
            };
            let ram_ratio = if cand.peak_working_set_mib > 0.0 {
                base.peak_working_set_mib / cand.peak_working_set_mib
            } else {
                0.0
            };
            let vram_reduction_pct = if base.peak_vram_mib > 0.0 && cand.peak_vram_mib > 0.0 {
                ((base.peak_vram_mib - cand.peak_vram_mib) / base.peak_vram_mib) * 100.0
            } else {
                0.0
            };
            let vram_ratio = if base.peak_vram_mib > 0.0 && cand.peak_vram_mib > 0.0 {
                base.peak_vram_mib / cand.peak_vram_mib
            } else {
                0.0
            };
            rows.push(SpeedupComparisonRow {
                tokens,
                threads,
                metric_kind: metric_kind.to_string(),
                baseline_engine: base.engine.clone(),
                candidate_engine: cand.engine.clone(),
                reps: base.repetitions.min(cand.repetitions),
                baseline_mean_ms: b_mean,
                baseline_std_ms: b_std,
                candidate_mean_ms: c_mean,
                candidate_std_ms: c_std,
                speedup_ratio: ratio,
                speedup_std: ratio_std,
                speedup_se: ratio_se,
                clock_norm_speedup_ratio: clock_norm,
                baseline_peak_ram_mib: base.peak_working_set_mib,
                candidate_peak_ram_mib: cand.peak_working_set_mib,
                ram_reduction_pct,
                ram_ratio,
                baseline_peak_vram_mib: base.peak_vram_mib,
                candidate_peak_vram_mib: cand.peak_vram_mib,
                candidate_alloc_vram_mib: cand.allocated_vram_mib,
                vram_reduction_pct,
                vram_ratio,
            });
        }
    }
    rows
}

fn print_cold_bench_table(results: &[AggregatedResult]) {
    println!("===================================================================================================================================================================================");
    println!(" TRUE COLD-START TTFE BENCHMARK SUMMARY (--mode cold; fresh isolated process spawns)");
    println!("===================================================================================================================================================================================");
    println!(
        "| {:<28} | {:>4} | {:>3} | {:>4} | {:>5} | {:>17} | {:>17} | {:>17} | {:>10} | {:>10} | {:>10} | {:>7} |",
        "Engine / Arm", "Tok", "Thd", "Reps", "Evict", "Cold Open ± σ", "1st Embed ± σ", "TTFE ± σ (ms)", "Peak RAM", "Peak VRAM", "Alloc VRAM", "Clock"
    );
    println!("|------------------------------|------|-----|------|-------|-------------------|-------------------|-------------------|------------|------------|------------|---------|");
    for r in results {
        let open_s = format!("{:.2} ± {:.2}", r.cold_open_ms, r.cold_open_std_ms);
        let first_s = format!("{:.2} ± {:.2}", r.first_embed_ms, r.first_embed_std_ms);
        let ttfe_s = format!("{:.2} ± {:.2}", r.ttfe_ms, r.ttfe_std_ms);
        println!(
            "| {:<28} | {:>4} | {:>3} | {:>4} | {:>5} | {:>17} | {:>17} | {:>17} | {:>7.2} MiB | {:>10} | {:>10} | {:>4}MHz |",
            r.engine,
            r.tokens,
            r.threads,
            r.repetitions,
            if r.os_cache_evicted { "YES" } else { "NO" },
            open_s,
            first_s,
            ttfe_s,
            r.peak_working_set_mib,
            fmt_vram_opt(r.peak_vram_mib),
            fmt_vram_opt(r.allocated_vram_mib),
            r.clock_mhz
        );
    }
    println!("===================================================================================================================================================================================\n");
    print_nvml_telemetry_footer(results);
}

fn print_speedup_summary_table(rows: &[SpeedupComparisonRow]) {
    if rows.is_empty() {
        return;
    }
    println!("=============================================================================================================================================================================================");
    println!(" SPEEDUP & MEMORY ATTRIBUTION SUMMARY (PROPAGATED MEAN ± SD & SE)");
    println!("=============================================================================================================================================================================================");
    println!(
        "| {:<12} | {:>4} | {:>3} | {:<20} | {:>17} | {:>17} | {:>19} | {:>7} | {:>14} | {:>23} | {:>10} |",
        "Metric", "Tok", "Thd", "Candidate", "Baseline ± σ", "Candidate ± σ", "Speedup ± σ (SE)", "IsoClk", "RAM Save", "VRAM Base / Cand MiB", "Cand Alloc"
    );
    println!("|--------------|------|-----|----------------------|-------------------|-------------------|---------------------|---------|----------------|-------------------------|------------|");
    for r in rows {
        let b_str = format!("{:.2} ± {:.2}", r.baseline_mean_ms, r.baseline_std_ms);
        let c_str = format!("{:.2} ± {:.2}", r.candidate_mean_ms, r.candidate_std_ms);
        let sp_str = format!("{:.2}x ± {:.2} ({:.2})", r.speedup_ratio, r.speedup_std, r.speedup_se);
        let clk_str = r
            .clock_norm_speedup_ratio
            .map_or_else(|| "-".to_string(), |v| format!("{:.2}x", v));
        let ram_str = format!("{:.1}% ({:.2}x)", r.ram_reduction_pct, r.ram_ratio);
        let vram_pair = if r.baseline_peak_vram_mib > 0.0 || r.candidate_peak_vram_mib > 0.0 {
            format!(
                "{:.1} / {:.1} ({:+.1}%)",
                r.baseline_peak_vram_mib, r.candidate_peak_vram_mib, r.vram_reduction_pct
            )
        } else {
            "-".to_string()
        };
        let alloc_str = fmt_vram_opt(r.candidate_alloc_vram_mib);
        println!(
            "| {:<12} | {:>4} | {:>3} | {:<20} | {:>17} | {:>17} | {:>19} | {:>7} | {:>14} | {:>23} | {:>10} |",
            r.metric_kind,
            r.tokens,
            r.threads,
            r.candidate_engine,
            b_str,
            c_str,
            sp_str,
            clk_str,
            ram_str,
            vram_pair,
            alloc_str
        );
    }
    println!("=============================================================================================================================================================================================\n");
}

fn print_ablation_summary(results: &[AggregatedResult]) {
    let groups = collect_ablation_groups(results);
    if groups.is_empty() {
        return;
    }
    println!("==============================================================================================================================================================================");
    println!(" ABLATION WATERFALL & FACTOR ATTRIBUTION");
    println!("==============================================================================================================================================================================");
    for (study, tokens, threads, rows) in groups {
        println!(
            "  Study: '{}' (tokens = {}, threads = {})",
            study, tokens, threads
        );
        println!(
            "  | {:<44} | {:>9} | {:>9} | {:>15} | {:>14} | {:>14} | {:>10} | {:>10} | {:>10} |",
            "Arm", "Disk(MiB)", "TTFE(ms)", "Warm Mean ± σ", "vs Prev (± σ)", "vs Base (± σ)", "Peak RAM", "Peak VRAM", "Alloc VRAM"
        );
        println!("  |----------------------------------------------|-----------|-----------|-----------------|----------------|----------------|------------|------------|------------|");
        let base_ms = rows.first().map_or(0.0, |r| r.latency_mean_ms);
        let base_std = rows.first().map_or(0.0, |r| r.latency_std_ms);
        let mut prev_ms = base_ms;
        let mut prev_std = base_std;
        for (idx, r) in rows.iter().enumerate() {
            let step_ratio = if idx == 0 || r.latency_mean_ms <= 0.0 {
                "-".to_string()
            } else {
                let (ratio, sd) =
                    propagate_ratio_std(prev_ms, prev_std, r.latency_mean_ms, r.latency_std_ms);
                format!("{:.2}x ± {:.2}", ratio, sd)
            };
            let cum_ratio = if idx == 0 || r.latency_mean_ms <= 0.0 {
                "1.00x".to_string()
            } else {
                let (ratio, sd) =
                    propagate_ratio_std(base_ms, base_std, r.latency_mean_ms, r.latency_std_ms);
                format!("{:.2}x ± {:.2}", ratio, sd)
            };
            let mean_std = format!("{:.2} ± {:.2}", r.latency_mean_ms, r.latency_std_ms);
            println!(
                "  | {:<44} | {:>9.2} | {:>9.2} | {:>15} | {:>14} | {:>14} | {:>7.2} MiB | {:>10} | {:>10} |",
                r.engine,
                r.artifact_size_mib,
                r.ttfe_ms,
                mean_std,
                step_ratio,
                cum_ratio,
                r.peak_working_set_mib,
                fmt_vram_opt(r.peak_vram_mib),
                fmt_vram_opt(r.allocated_vram_mib)
            );
            prev_ms = r.latency_mean_ms;
            prev_std = r.latency_std_ms;
        }
        println!();
    }
    println!("==============================================================================================================================================================================\n");
}

fn dir_has_cuda_backend(dir: &Path) -> bool {
    dir.join("ggml-cuda.dll").is_file()
        || dir.join("libggml-cuda.so").is_file()
        || dir.to_string_lossy().to_ascii_lowercase().contains("cuda")
}

fn dir_has_vulkan_backend(dir: &Path) -> bool {
    dir.join("ggml-vulkan.dll").is_file()
        || dir.join("libggml-vulkan.so").is_file()
        || dir.to_string_lossy().to_ascii_lowercase().contains("vulkan")
}

fn dir_has_gpu_backend(dir: &Path) -> bool {
    dir_has_cuda_backend(dir) || dir_has_vulkan_backend(dir)
}

fn llamacpp_uses_gpu(config: &BenchConfig) -> bool {
    match config.llamacpp_backend {
        LlamaCppBackend::Cpu => false,
        LlamaCppBackend::Cuda | LlamaCppBackend::Vulkan => true,
        LlamaCppBackend::Auto => {
            if config.device == DevicePreference::Cpu {
                false
            } else if matches!(
                config.device,
                DevicePreference::Gpu | DevicePreference::Cuda | DevicePreference::Vulkan
            ) {
                true
            } else {
                dir_has_gpu_backend(&config.llamacpp_dir)
            }
        }
    }
}

fn detect_llamacpp_backend_label(config: &BenchConfig) -> &'static str {
    if !llamacpp_uses_gpu(config) {
        return "CPU";
    }
    match config.llamacpp_backend {
        LlamaCppBackend::Cuda => "CUDA",
        LlamaCppBackend::Vulkan => "Vulkan",
        LlamaCppBackend::Cpu => "CPU",
        LlamaCppBackend::Auto => {
            let has_cuda = dir_has_cuda_backend(&config.llamacpp_dir);
            let has_vulkan = dir_has_vulkan_backend(&config.llamacpp_dir);
            match (has_cuda, has_vulkan) {
                (true, false) => "CUDA",
                (false, true) => "Vulkan",
                (true, true) => match config.device {
                    DevicePreference::Vulkan => "Vulkan",
                    _ => "CUDA",
                },
                (false, false) => match config.device {
                    DevicePreference::Cuda => "CUDA",
                    DevicePreference::Vulkan => "Vulkan",
                    _ => "GPU",
                },
            }
        }
    }
}

fn load_tokenizer_for_bench(
    _model_path: &Path,
    inv: &geru_rt::gguf::GgufModel,
) -> Result<geru_rt::tokenizer::GgufTokenizer, Box<dyn std::error::Error>> {
    Ok(geru_rt::tokenizer::GgufTokenizer::from_metadata(&inv.metadata)?)
}

fn build_packed_batch_corpus(
    tok: &geru_rt::tokenizer::GgufTokenizer,
    total_tokens: usize,
    batch_docs: usize,
) -> (Vec<String>, Vec<Vec<u32>>) {
    const PREFIX: &str =
        "Instruct: Retrieve semantically relevant local technical passages.\nQuery: ";
    const WORDS: &[&str] = &[
        " vector", " matrix", " storage", " kernel", " memory", " tensor", " layer", " cache",
        " stream", " batch", " buffer", " thread", " graph", " index", " search", " local",
        " model", " query", " token", " stage", " block", " frame", " scale", " quant",
        " norm", " head", " span", " rank", " cuda", " vulkan", " flash", " shader",
    ];
    const FALLBACK: &[&str] = &[" a", " b", " c", " 0", " 1", ".", " x", " y"];

    let b_docs = batch_docs.max(1);
    let eff_total = total_tokens.max(b_docs);
    let base = eff_total / b_docs;
    let rem = eff_total % b_docs;
    let prefix_len = tok.encode(PREFIX, true).len();

    let mut texts = Vec::with_capacity(b_docs);
    let mut seqs = Vec::with_capacity(b_docs);
    for b in 0..b_docs {
        let target = base + usize::from(b < rem);
        let mut s = if target >= prefix_len + 2 {
            PREFIX.to_string()
        } else {
            String::new()
        };
        let mut cur_ids = tok.encode(&s, true);
        if cur_ids.len() > target {
            s.clear();
            cur_ids = tok.encode(&s, true);
        }
        let max_steps = target * 4 + 32;
        for step in 0..max_steps {
            if cur_ids.len() >= target {
                break;
            }
            let start = (b * 7 + step * 5) % WORDS.len();
            let mut progressed = false;
            for off in 0..WORDS.len() {
                let w = WORDS[(start + off) % WORDS.len()];
                let cand = if s.is_empty() {
                    w.trim_start().to_string()
                } else {
                    format!("{}{}", s, w)
                };
                let cand_ids = tok.encode(&cand, true);
                if cand_ids.len() > cur_ids.len() && cand_ids.len() <= target {
                    s = cand;
                    cur_ids = cand_ids;
                    progressed = true;
                    break;
                }
            }
            if !progressed {
                for &fb in FALLBACK {
                    let cand = if s.is_empty() {
                        fb.trim_start().to_string()
                    } else {
                        format!("{}{}", s, fb)
                    };
                    let cand_ids = tok.encode(&cand, true);
                    if cand_ids.len() > cur_ids.len() && cand_ids.len() <= target {
                        s = cand;
                        cur_ids = cand_ids;
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        texts.push(s);
        seqs.push(cur_ids);
    }
    (texts, seqs)
}

fn http_read_response(
    stream: &mut std::net::TcpStream,
) -> Result<(u16, bool, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::{BufRead, BufReader, Read};
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    if n == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "HTTP EOF reading status line",
        )
        .into());
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut conn_close = false;
    loop {
        let mut hdr = String::new();
        let m = reader.read_line(&mut hdr)?;
        if m == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_ascii_lowercase();
            if kl == "content-length" {
                content_length = vl.parse::<usize>().ok();
            } else if kl == "transfer-encoding" && vl.contains("chunked") {
                chunked = true;
            } else if kl == "connection" && vl.contains("close") {
                conn_close = true;
            }
        }
    }

    let body = if chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line)? == 0 {
                break;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_hex, 16)?;
            if sz == 0 {
                loop {
                    let mut tr = String::new();
                    if reader.read_line(&mut tr)? == 0 || tr == "\r\n" || tr == "\n" {
                        break;
                    }
                }
                break;
            }
            let mut chunk = vec![0u8; sz];
            reader.read_exact(&mut chunk)?;
            out.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        out
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        conn_close = true;
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        buf
    };
    Ok((status, conn_close, body))
}

fn http_post_json_keepalive(
    stream_slot: &mut Option<std::net::TcpStream>,
    port: u16,
    path: &str,
    body: &[u8],
) -> Result<(u16, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::Write;
    let req_hdr = format!(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        path,
        port,
        body.len()
    );
    for attempt in 0..2 {
        if stream_slot.is_none() {
            let s = std::net::TcpStream::connect(("127.0.0.1", port))?;
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(Some(Duration::from_secs(120)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(30)));
            *stream_slot = Some(s);
        }
        let res = {
            let s = stream_slot.as_mut().unwrap();
            s.write_all(req_hdr.as_bytes())
                .and_then(|_| s.write_all(body))
                .and_then(|_| s.flush())
                .map_err(Box::<dyn std::error::Error>::from)
                .and_then(|_| http_read_response(s))
        };
        match res {
            Ok((status, conn_close, resp_body)) => {
                if conn_close {
                    *stream_slot = None;
                }
                return Ok((status, resp_body));
            }
            Err(e) => {
                *stream_slot = None;
                if attempt == 0 {
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err("HTTP keep-alive POST failed after reconnect".into())
}

fn measure_loopback_http_health_rtt_ms(
    stream_slot: &mut Option<std::net::TcpStream>,
    port: u16,
    iters: usize,
) -> f64 {
    use std::io::Write;
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: keep-alive\r\n\r\n",
        port
    );
    let mut sum_ms = 0.0f64;
    let mut ok_n = 0usize;
    for _ in 0..iters.max(1) {
        if stream_slot.is_none() {
            let Ok(s) = std::net::TcpStream::connect(("127.0.0.1", port)) else {
                continue;
            };
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
            *stream_slot = Some(s);
        }
        let t0 = Instant::now();
        let res = {
            let s = stream_slot.as_mut().unwrap();
            s.write_all(req.as_bytes())
                .and_then(|_| s.flush())
                .map_err(Box::<dyn std::error::Error>::from)
                .and_then(|_| http_read_response(s))
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok((st, conn_close, _)) = res {
            if conn_close {
                *stream_slot = None;
            }
            if st == 200 {
                sum_ms += dt_ms;
                ok_n += 1;
            }
        } else {
            *stream_slot = None;
        }
    }
    if ok_n > 0 { sum_ms / ok_n as f64 } else { 0.0 }
}

#[cfg(windows)]
fn current_process_affinity_mask_u64() -> Option<u64> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let mut process_mask: usize = 0;
    let mut system_mask: usize = 0;
    // SAFETY: valid process handle and stack-local output pointers.
    let ok = unsafe {
        GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask)
    };
    if ok != 0 && process_mask != 0 {
        Some(process_mask as u64)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn current_process_affinity_mask_u64() -> Option<u64> {
    None
}

/// Builds a hex `--cpu-mask` matching GERu's physical-core-first affinity plan (`pin_lp`).
fn compute_llamacpp_cpu_mask_hex(
    threads: usize,
    physical_cores: usize,
    logical_threads: usize,
    allowed_mask: Option<u64>,
) -> Option<String> {
    if threads == 0 || logical_threads == 0 {
        return None;
    }
    let capped_logical = logical_threads.min(256);
    let phys = physical_cores.clamp(1, capped_logical);
    let smt_stride = if capped_logical >= 4 && capped_logical > phys && capped_logical % phys == 0 {
        capped_logical / phys
    } else {
        1
    };

    let mut ordered_lps = Vec::with_capacity(capped_logical);
    if smt_stride > 1 {
        for sib in 0..smt_stride {
            for core_idx in 0..phys {
                ordered_lps.push((core_idx * smt_stride + sib) % capped_logical);
            }
        }
    } else {
        ordered_lps.extend(0..capped_logical);
    }

    if let Some(mask) = allowed_mask {
        if capped_logical <= 64 {
            ordered_lps.retain(|&lp| lp < 64 && (mask & (1u64 << lp)) != 0);
        }
    }

    let pick_count = threads.min(ordered_lps.len());
    if pick_count == 0 {
        return None;
    }

    let mut words = [0u64; 4];
    for &lp in ordered_lps.iter().take(pick_count) {
        words[lp / 64] |= 1u64 << (lp % 64);
    }

    let top = (0..4).rev().find(|&i| words[i] != 0)?;
    let mut hex = format!("0x{:x}", words[top]);
    for w in words[..top].iter().rev() {
        hex.push_str(&format!("{:016x}", w));
    }
    Some(hex)
}

fn append_llamacpp_cpu_affinity_args(cmd: &mut Command, threads: usize) {
    let logical = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(threads.max(1));
    let (_, physical) = geru_rt::doctor::detect_cpu_topology(logical);
    let allowed = current_process_affinity_mask_u64();
    if let Some(mask_hex) = compute_llamacpp_cpu_mask_hex(threads, physical, logical, allowed) {
        cmd.arg("-C").arg(mask_hex).arg("--cpu-strict").arg("1");
    }
}

fn median_second_half_clock_mhz(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let tail = &samples[samples.len() / 2..];
    let mut sorted: Vec<u64> = tail.iter().copied().filter(|&m| m > 0).collect();
    if sorted.is_empty() {
        return 0;
    }
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn configure_llamacpp_server_cmd(
    cmd: &mut Command,
    config: &BenchConfig,
    model_path: &Path,
    port: u16,
    threads: usize,
    batch_docs: usize,
    batch_tokens: usize,
) {
    cmd.arg("-m")
        .arg(model_path)
        .arg("--embedding")
        .arg("--port")
        .arg(port.to_string())
        .arg("-t")
        .arg(threads.to_string())
        .arg("-fa")
        .arg("on");
    if batch_docs > 1 {
        let total_ctx = (batch_tokens * 2).max(2048);
        let ubatch = batch_tokens.max(512);
        cmd.arg("-c")
            .arg(total_ctx.to_string())
            .arg("-b")
            .arg(ubatch.to_string())
            .arg("-ub")
            .arg(ubatch.to_string())
            .arg("-np")
            .arg(batch_docs.to_string())
            .arg("-cb")
            .arg("-kvu");
    }
    if llamacpp_uses_gpu(config) {
        cmd.arg("-ngl").arg("99");
    } else {
        if config.device == DevicePreference::Cpu
            || config.llamacpp_backend == LlamaCppBackend::Cpu
        {
            cmd.arg("-ngl").arg("0");
        }
        append_llamacpp_cpu_affinity_args(cmd, threads);
    }
}

fn wait_for_server_ready_port(port: u16, timeout: Duration) -> bool {
    use std::io::{Read, Write};
    let start = Instant::now();
    while start.elapsed() < timeout {
        if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                port
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut resp = String::new();
                let _ = s.read_to_string(&mut resp);
                if resp.contains("\"ok\"")
                    || resp.contains("\"status\":\"ok\"")
                    || resp.contains("\"ready\"")
                {
                    return true;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

fn run_cosine_similarity_verification(
    config: &BenchConfig,
    profile: MemoryProfile,
) -> Result<CosineSimilarityVerification, Box<dyn std::error::Error>> {
    let test_prompt = "Galidoc is a modern local-first multimodal information retrieval platform powered by AI embeddings and vector search.";

    let engine_cfg = EngineConfig {
        num_threads: 8,
        max_vram_mb: profile.max_vram_mb,
        max_ram_mb: profile.max_ram_mb,
        allow_shared_vram: config.allow_shared_vram,
        stream_slots: Some(config.stream_slots),
        mrl_dim: None,
        device: config.device,
        gpu_device: config.gpu_device.clone(),
        strict_cuda: config.strict_cuda,
        fast_per_row: config.fast_per_row,
        fast_per_row_smooth_wdown: config.fast_per_row_smooth_wdown,
        no_fast_per_row: config.no_fast_per_row,
        ..Default::default()
    };
    let mut engine = match GeruEngine::open(&config.model_path, engine_cfg) {
        Ok(e) => e,
        Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
            eprintln!("[ERROR] {}", msg);
            std::process::exit(3);
        }
        Err(e) => return Err(e.into()),
    };

    let batch_docs = config.batch_docs.max(1);
    let batch_tokens = config.token_lengths.last().copied().unwrap_or(512);
    let (batch_texts, batch_seqs) = if batch_docs > 1 {
        build_packed_batch_corpus(&engine.tokenizer, batch_tokens, batch_docs)
    } else {
        (Vec::new(), Vec::new())
    };
    let batch_refs: Vec<&str> = batch_texts.iter().map(|s| s.as_str()).collect();

    let server_exe = config.llamacpp_dir.join(llama_server_bin_name());
    println!("  Spawning {} on http://127.0.0.1:8989...", llama_server_bin_name());
    let mut server_cmd = Command::new(&server_exe);
    configure_llamacpp_server_cmd(
        &mut server_cmd,
        config,
        &config.llama_model_path,
        8989,
        4,
        batch_docs,
        batch_tokens,
    );
    let server_child = server_cmd
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    struct ChildGuard(Option<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
    let server_child = ChildGuard(Some(server_child));

    let server_ready = wait_for_server_ready_port(8989, Duration::from_secs(120));
    if !server_ready {
        return Err("Timed out waiting for llama-server to initialize".into());
    }

    let req_body = if batch_docs > 1 {
        serde_json::json!({ "input": batch_texts })
    } else {
        serde_json::json!({ "input": test_prompt })
    };
    let req_bytes = serde_json::to_vec(&req_body)?;
    let mut http_conn = None;
    let (status, resp_bytes) =
        http_post_json_keepalive(&mut http_conn, 8989, "/v1/embeddings", &req_bytes)?;
    drop(http_conn);
    drop(server_child);

    if status != 200 {
        return Err(format!(
            "llama-server /v1/embeddings returned HTTP {}: {}",
            status,
            String::from_utf8_lossy(&resp_bytes)
        )
        .into());
    }

    let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes)?;
    if batch_docs > 1 {
        let data_arr = resp_json["data"]
            .as_array()
            .ok_or("Invalid llama-server batch embedding response")?;
        if data_arr.len() != batch_docs {
            return Err(format!(
                "llama-server returned {} embeddings for batch_docs={}",
                data_arr.len(),
                batch_docs
            )
            .into());
        }
        let (geru_embs, _) = engine.embed_batch(&batch_refs)?;
        let mut cos_sum = 0.0f64;
        let mut euc_sum = 0.0f64;
        let mut min_cos = f64::INFINITY;
        let mut first_u8 = Vec::new();
        let mut first_v8 = Vec::new();
        let mut dim = 0usize;
        for b in 0..batch_docs {
            let llama_emb: Vec<f32> = data_arr[b]["embedding"]
                .as_array()
                .ok_or("Invalid llama-server embedding item")?
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect();
            let geru_emb = &geru_embs[b].fp32;
            dim = geru_emb.len().min(llama_emb.len());
            let u = &geru_emb[..dim];
            let v = &llama_emb[..dim];
            let dot: f32 = u.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            let norm_u: f32 = u.iter().map(|&a| a * a).sum::<f32>().sqrt();
            let norm_v: f32 = v.iter().map(|&b| b * b).sum::<f32>().sqrt();
            let c = (dot / (norm_u * norm_v).max(1e-12)) as f64;
            let e = u
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt() as f64;
            cos_sum += c;
            euc_sum += e;
            min_cos = min_cos.min(c);
            if b == 0 {
                first_u8 = u.iter().take(8).copied().collect();
                first_v8 = v.iter().take(8).copied().collect();
            }
        }
        let n_b = batch_docs as f64;
        let total_batch_toks: usize = batch_seqs.iter().map(|s| s.len()).sum();
        println!(
            "  Packed batch B={} ({} tokens): min_cos = {:.8}, mean_cos = {:.8}",
            batch_docs,
            total_batch_toks,
            min_cos,
            cos_sum / n_b
        );
        return Ok(CosineSimilarityVerification {
            prompt: format!("<packed B={} docs, {} tokens>", batch_docs, total_batch_toks),
            token_count: total_batch_toks,
            embedding_dim: dim,
            cosine_similarity: min_cos,
            euclidean_distance: euc_sum / n_b,
            geru_first_8: first_u8,
            llamacpp_first_8: first_v8,
        });
    }

    let llama_emb: Vec<f32> = resp_json["data"][0]["embedding"]
        .as_array()
        .ok_or("Invalid llama-server embedding format")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();

    let (geru_res, _) = engine.embed(test_prompt)?;
    let geru_emb = geru_res.fp32;

    let dim = geru_emb.len().min(llama_emb.len());
    let u = &geru_emb[..dim];
    let v = &llama_emb[..dim];

    let dot: f32 = u.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
    let norm_u: f32 = u.iter().map(|&a| a * a).sum::<f32>().sqrt();
    let norm_v: f32 = v.iter().map(|&b| b * b).sum::<f32>().sqrt();
    let cos_sim = (dot / (norm_u * norm_v).max(1e-12)) as f64;
    let euc_dist = u
        .iter()
        .zip(v.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt() as f64;

    let geru_first_8: Vec<f32> = u.iter().take(8).copied().collect();
    let llamacpp_first_8: Vec<f32> = v.iter().take(8).copied().collect();

    Ok(CosineSimilarityVerification {
        prompt: test_prompt.to_string(),
        token_count: engine.tokenizer.encode(test_prompt, true).len(),
        embedding_dim: dim,
        cosine_similarity: cos_sim,
        euclidean_distance: euc_dist,
        geru_first_8,
        llamacpp_first_8,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_llamacpp_batch_server_multi_rep(
    config: &BenchConfig,
    runner: &LlamaCppRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    deck_flops: u64,
    active_bytes_per_pass: u64,
    base_inventory: &geru_rt::gguf::GgufModel,
) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
    let batch_docs = config.batch_docs.max(1);
    let engine_name = format!("{} (server B={})", runner.display_name(), batch_docs);
    let csv_path = config.output_dir.join(format!(
        "{}_b{}_telemetry_p{}_t{}.csv",
        runner.slug(),
        batch_docs,
        tokens,
        threads
    ));
    let artifact_size_mib = std::fs::metadata(target_model)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let tok = load_tokenizer_for_bench(&config.model_path, base_inventory)?;
    let (doc_texts, doc_seqs) = build_packed_batch_corpus(&tok, tokens, batch_docs);
    let actual_tokens: usize = doc_seqs.iter().map(|s| s.len()).sum();
    let req_bytes = serde_json::to_vec(&serde_json::json!({ "input": doc_texts }))?;

    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    drop(listener);

    let use_gpu = llamacpp_uses_gpu(config);
    let server_exe = config.llamacpp_dir.join(llama_server_bin_name());
    let ubatch = actual_tokens.max(512);
    let (cpu_pre_clock_mhz, _) = protocol::sample_clock_and_thermal(config.cpu_freq_ghz);
    let nvml = if use_gpu {
        geru_rt::gpu::nvml_monitor_for_selector(config.gpu_device.as_deref(), None)
    } else {
        None
    };
    let spawn_start = Instant::now();

    let mut server_cmd = Command::new(&server_exe);
    configure_llamacpp_server_cmd(
        &mut server_cmd,
        config,
        target_model,
        port,
        threads,
        batch_docs,
        actual_tokens,
    );
    server_cmd
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let server_child = server_cmd.spawn()?;
    let child_pid = server_child.id();

    struct ChildGuard(Option<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
    let _server_guard = ChildGuard(Some(server_child));
    let profiler = (!config.no_telemetry)
        .then(|| AsyncProfiler::start_with_threads(child_pid, csv_path.to_path_buf(), 10, threads));
    let mut proc_vram = use_gpu.then(|| geru_rt::telemetry::ProcessVramTracker::open_for_pid(child_pid));
    let baseline_board_vram_bytes = nvml
        .as_ref()
        .and_then(|n| n.query_vram_bytes())
        .map(|(_, u, _)| u)
        .unwrap_or(0);
    let mut saw_proc_vram = false;
    let mut peak_proc_vram_bytes = 0u64;
    let mut peak_board_delta_bytes = 0u64;
    let mut sample_server_vram = |proc_vram: &mut Option<geru_rt::telemetry::ProcessVramTracker>,
                                  nvml: Option<&geru_rt::gpu::NvmlMonitor>| {
        if let Some(ref mut vt) = proc_vram {
            if let Some(u) = vt.sample_bytes_with_nvml(nvml) {
                saw_proc_vram = true;
                peak_proc_vram_bytes = peak_proc_vram_bytes.max(u);
                return;
            }
        }
        if !saw_proc_vram {
            if let Some((_, u, _)) = nvml.and_then(|n| n.query_vram_bytes()) {
                peak_board_delta_bytes =
                    peak_board_delta_bytes.max(u.saturating_sub(baseline_board_vram_bytes));
            }
        }
    };
    sample_server_vram(&mut proc_vram, nvml.as_ref());

    if !wait_for_server_ready_port(port, Duration::from_secs(config.timeout_secs.max(30))) {
        return Err("Timed out waiting for llama-server batch worker to initialize".into());
    }
    let cold_open_ms = spawn_start.elapsed().as_secs_f64() * 1000.0;
    sample_server_vram(&mut proc_vram, nvml.as_ref());

    let mut http_conn = None;
    let mut first_warmup_ms = 0.0f64;
    let mut last_resp_bytes = Vec::new();
    let warmup_start = Instant::now();
    for w_idx in 0..config.warmup {
        let w0 = Instant::now();
        let (st, resp_bytes) =
            http_post_json_keepalive(&mut http_conn, port, "/v1/embeddings", &req_bytes)?;
        if st != 200 {
            return Err(format!(
                "llama-server warmup HTTP {}: {}",
                st,
                String::from_utf8_lossy(&resp_bytes)
            )
            .into());
        }
        if w_idx == 0 {
            first_warmup_ms = w0.elapsed().as_secs_f64() * 1000.0;
        }
        sample_server_vram(&mut proc_vram, nvml.as_ref());
        last_resp_bytes = resp_bytes;
    }
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;
    let loopback_http_rtt_ms = measure_loopback_http_health_rtt_ms(&mut http_conn, port, 5);
    let json_serde_t0 = Instant::now();
    let _ = serde_json::to_vec(&serde_json::json!({ "input": doc_texts }))?;
    if !last_resp_bytes.is_empty() {
        let _: serde_json::Value = serde_json::from_slice(&last_resp_bytes)?;
    }
    let json_serde_ms = json_serde_t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  -> llama-server batch flags: -fa on -cb -kvu -np {} -b {} -ub {} | loopback HTTP RTT ~{:.3}ms + client JSON serde ~{:.3}ms (wall-clock includes HTTP I/O)",
        batch_docs, ubatch, ubatch, loopback_http_rtt_ms, json_serde_ms
    );

    let pre_clock_mhz = if use_gpu {
        nvml.as_ref()
            .and_then(|n| n.query_sm_clock_mhz())
            .map(u64::from)
            .unwrap_or(cpu_pre_clock_mhz)
    } else {
        cpu_pre_clock_mhz
    };
    let mut peak_sm_clock_mhz = pre_clock_mhz;
    let mut cpu_rep_clocks_mhz: Vec<u64> = Vec::with_capacity(config.repetitions);
    let mut last_nvml_snap: Option<NvmlTelemetrySnapshot> = None;
    let mut rep_latencies_ms = Vec::with_capacity(config.repetitions);
    for _rep in 0..config.repetitions {
        let t0 = Instant::now();
        let (st, resp_bytes) =
            http_post_json_keepalive(&mut http_conn, port, "/v1/embeddings", &req_bytes)?;
        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if st != 200 {
            return Err(format!(
                "llama-server timed HTTP {}: {}",
                st,
                String::from_utf8_lossy(&resp_bytes)
            )
            .into());
        }
        let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes)?;
        let data_len = resp_json["data"].as_array().map_or(0, |a| a.len());
        if data_len != batch_docs {
            return Err(format!(
                "llama-server returned {} embeddings for B={}",
                data_len, batch_docs
            )
            .into());
        }
        rep_latencies_ms.push(lat_ms);
        sample_server_vram(&mut proc_vram, nvml.as_ref());
        if !use_gpu {
            cpu_rep_clocks_mhz.push(measure_instant_core_clock_mhz(config.cpu_freq_ghz));
        }
        if let Some(ref n) = nvml {
            if let Some(clk) = n.query_sm_clock_mhz() {
                peak_sm_clock_mhz = peak_sm_clock_mhz.max(u64::from(clk));
            }
            last_nvml_snap = Some(n.query_telemetry_snapshot());
        }
    }
    drop(http_conn);
    let post_clock_mhz = if use_gpu && peak_sm_clock_mhz > 0 {
        peak_sm_clock_mhz
    } else {
        let sampled_cpu_mhz = median_second_half_clock_mhz(&cpu_rep_clocks_mhz);
        if sampled_cpu_mhz > 0 {
            sampled_cpu_mhz
        } else {
            measure_instant_core_clock_mhz(config.cpu_freq_ghz)
        }
    };
    let summary = profiler.map(|p| p.stop_with_summary()).unwrap_or_default();
    let clock_mhz = if post_clock_mhz > 0 { post_clock_mhz } else { pre_clock_mhz };
    let first_embed_ms = if config.warmup > 0 {
        first_warmup_ms
    } else {
        rep_latencies_ms.first().copied().unwrap_or(0.0)
    };
    let ttfe_ms = cold_open_ms + first_embed_ms;
    let peak_vram_bytes = if saw_proc_vram {
        peak_proc_vram_bytes
    } else {
        peak_board_delta_bytes
    };
    let peak_vram_mib = peak_vram_bytes as f64 / (1024.0 * 1024.0);
    let backend = detect_llamacpp_backend_label(config).to_string();

    let mut runs = Vec::with_capacity(rep_latencies_ms.len());
    for (idx, &lat_ms) in rep_latencies_ms.iter().enumerate() {
        let secs = (lat_ms / 1000.0).max(1e-9);
        let tok_s = actual_tokens as f64 / secs;
        let gflops_s = (deck_flops as f64 / 1e9) / secs;
        let bw_gb_s = (active_bytes_per_pass as f64 / 1e9) / secs;
        runs.push(SingleRunResult {
            engine: engine_name.clone(),
            max_vram_mb: None,
            max_ram_mb: None,
            rep: idx + 1,
            tokens,
            actual_tokens,
            threads,
            latency_ms: lat_ms,
            cold_open_ms: if idx == 0 { cold_open_ms } else { 0.0 },
            first_embed_ms: if idx == 0 { first_embed_ms } else { 0.0 },
            ttfe_ms: if idx == 0 { ttfe_ms } else { 0.0 },
            throughput_tok_s: tok_s,
            gflops_per_sec: gflops_s,
            effective_bw_gb_s: bw_gb_s,
            cpu_util_pct: summary.mean_cpu_util_pct,
            peak_working_set_mib: summary.peak_ram_mib,
            peak_vram_mib,
            allocated_vram_mib: 0.0,
            clock_mhz,
            stage_profiles: None,
        });
    }

    let aggregated = aggregate_cell_runs(
        &engine_name,
        None,
        None,
        tokens,
        threads,
        config.warmup,
        cold_open_ms,
        warmup_ms,
        first_embed_ms,
        ttfe_ms,
        false,
        false,
        artifact_size_mib,
        runner.study_group().map(|s| s.to_string()),
        &runs,
        &summary,
        deck_flops,
        active_bytes_per_pass,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        true,
        1.0,
        true,
        (!config.no_telemetry).then(|| csv_path.to_string_lossy().to_string()),
        None,
        None,
        None,
        Vec::new(),
        &backend,
        None,
        CellExtraTelemetry {
            nvml_telemetry: last_nvml_snap,
            ..Default::default()
        },
    );

    Ok(CellRunOutput {
        runs,
        aggregated,
        engine_flops: StageFlopsSnapshot::default(),
        profiler_summary: summary,
    })
}

/// Waits for a spawned child process with piped stdout/stderr up to `timeout` (or indefinitely
/// if `timeout.is_zero()`), killing the child cleanly on timeout so hung runs never block forever.
#[allow(dead_code)]
fn wait_child_with_timeout(
    child: std::process::Child,
    timeout: Duration,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    let (out, _, _) = wait_child_with_timeout_and_vram(child, timeout, false)?;
    Ok(out)
}

fn wait_child_with_timeout_and_gpu_telemetry(
    mut child: std::process::Child,
    timeout: Duration,
    sample_vram: bool,
    gpu_device: Option<&str>,
    cpu_clock_freq_ghz: Option<f64>,
) -> Result<(std::process::Output, f64, u64, Option<NvmlTelemetrySnapshot>), Box<dyn std::error::Error>> {
    use std::io::Read;

    let child_pid = child.id();
    let nvml = if sample_vram {
        geru_rt::gpu::nvml_monitor_for_selector(gpu_device, None)
    } else {
        None
    };
    let mut proc_vram =
        sample_vram.then(|| geru_rt::telemetry::ProcessVramTracker::open_for_pid(child_pid));
    let baseline_board_vram_bytes = nvml
        .as_ref()
        .and_then(|n| n.query_vram_bytes())
        .map(|(_, u, _)| u)
        .unwrap_or(0);
    let mut saw_proc_vram = false;
    let mut peak_proc_vram_bytes = 0u64;
    let mut peak_board_delta_bytes = 0u64;
    let mut peak_sm_clock_mhz = 0u64;
    let mut in_flight_cpu_clocks_mhz: Vec<u64> = Vec::new();
    let mut last_nvml_snap: Option<NvmlTelemetrySnapshot> = None;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut out) = stdout_pipe {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut err) = stderr_pipe {
            let _ = err.read_to_end(&mut buf);
        }
        buf
    });

    let start = Instant::now();
    let mut poll_iter = 0u64;
    let status = loop {
        // Keep 10 ms try_wait responsiveness while throttling NVML/VRAM/CPU clock polling to 20 Hz (50 ms)
        // and full NVML telemetry snapshots to 5 Hz (200 ms).
        let sample_fast = poll_iter == 0 || poll_iter % 5 == 0;
        if sample_fast {
            if let Some(ref mut vt) = proc_vram {
                if let Some(used) = vt.sample_bytes_with_nvml(nvml.as_ref()) {
                    saw_proc_vram = true;
                    if used > peak_proc_vram_bytes {
                        peak_proc_vram_bytes = used;
                    }
                }
            }
            if poll_iter > 0 {
                if let Some(cpu_ghz) = cpu_clock_freq_ghz {
                    in_flight_cpu_clocks_mhz.push(measure_instant_core_clock_mhz(cpu_ghz));
                }
            }
        }
        if let Some(ref n) = nvml {
            if sample_fast {
                if !saw_proc_vram {
                    if let Some((_, used, _)) = n.query_vram_bytes() {
                        let delta = used.saturating_sub(baseline_board_vram_bytes);
                        if delta > peak_board_delta_bytes {
                            peak_board_delta_bytes = delta;
                        }
                    }
                }
                if let Some(clk) = n.query_sm_clock_mhz() {
                    peak_sm_clock_mhz = peak_sm_clock_mhz.max(u64::from(clk));
                }
            }
            if poll_iter > 0 && poll_iter % 20 == 0 {
                last_nvml_snap = Some(n.query_telemetry_snapshot());
            }
        }
        poll_iter = poll_iter.wrapping_add(1);
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if !timeout.is_zero() && start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let stderr_bytes = err_handle.join().unwrap_or_default();
            let _ = out_handle.join();
            let err_tail = String::from_utf8_lossy(&stderr_bytes);
            return Err(format!(
                "benchmark child process timed out after {}s.\nCaptured stderr:\n{}",
                timeout.as_secs(),
                err_tail
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    if last_nvml_snap.is_none() {
        last_nvml_snap = nvml.as_ref().map(|n| n.query_telemetry_snapshot());
    }
    if peak_sm_clock_mhz == 0 {
        peak_sm_clock_mhz = last_nvml_snap
            .as_ref()
            .and_then(|s| s.sm_clock_mhz)
            .map(u64::from)
            .unwrap_or(0);
    }

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    let peak_vram_bytes = if saw_proc_vram {
        peak_proc_vram_bytes
    } else {
        peak_board_delta_bytes
    };
    let peak_vram_mib = peak_vram_bytes as f64 / (1024.0 * 1024.0);
    let clock_mhz = if sample_vram {
        peak_sm_clock_mhz
    } else {
        median_second_half_clock_mhz(&in_flight_cpu_clocks_mhz)
    };
    Ok((
        std::process::Output {
            status,
            stdout,
            stderr,
        },
        peak_vram_mib,
        clock_mhz,
        last_nvml_snap,
    ))
}

#[allow(dead_code)]
fn wait_child_with_timeout_and_vram(
    child: std::process::Child,
    timeout: Duration,
    sample_vram: bool,
) -> Result<(std::process::Output, f64, u64), Box<dyn std::error::Error>> {
    let (out, vram, clk, _) =
        wait_child_with_timeout_and_gpu_telemetry(child, timeout, sample_vram, None, None)?;
    Ok((out, vram, clk))
}

#[cfg(windows)]
fn windows_purge_standby_list() -> bool {
    use core::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, FreeLibrary, GetLastError, HANDLE, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[repr(C)]
    struct WinLuid {
        low_part: u32,
        high_part: i32,
    }
    #[repr(C)]
    struct WinLuidAndAttributes {
        luid: WinLuid,
        attributes: u32,
    }
    #[repr(C)]
    struct WinTokenPrivileges {
        privilege_count: u32,
        privileges: [WinLuidAndAttributes; 1],
    }

    struct System32Dll(HMODULE);
    impl Drop for System32Dll {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `LoadLibraryExW` and has not been freed yet.
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }

    struct OwnedHandle(HANDLE);
    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an open Win32 process token handle from `OpenProcessToken`.
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    fn load_sys32(name_utf16_nul: &[u16]) -> Option<System32Dll> {
        // SAFETY: `name_utf16_nul` is NUL-terminated UTF-16 and `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts search to System32.
        let h = unsafe { LoadLibraryExW(name_utf16_nul.as_ptr(), core::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if h.is_null() {
            None
        } else {
            Some(System32Dll(h))
        }
    }

    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const TOKEN_QUERY: u32 = 0x0008;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
    const SYSTEM_MEMORY_LIST_INFORMATION: i32 = 80;
    const MEMORY_PURGE_STANDBY_LIST: i32 = 4;

    let advapi_name: [u16; 13] = [
        b'a' as u16, b'd' as u16, b'v' as u16, b'a' as u16, b'p' as u16, b'i' as u16,
        b'3' as u16, b'2' as u16, b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
    ];
    let ntdll_name: [u16; 10] = [
        b'n' as u16, b't' as u16, b'd' as u16, b'l' as u16, b'l' as u16,
        b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
    ];
    let Some(advapi) = load_sys32(&advapi_name) else {
        return false;
    };
    let Some(ntdll) = load_sys32(&ntdll_name) else {
        return false;
    };

    type PfnOpenProcessToken = unsafe extern "system" fn(HANDLE, u32, *mut HANDLE) -> i32;
    type PfnLookupPrivilegeValueA = unsafe extern "system" fn(*const u8, *const u8, *mut WinLuid) -> i32;
    type PfnAdjustTokenPrivileges =
        unsafe extern "system" fn(HANDLE, i32, *const WinTokenPrivileges, u32, *mut c_void, *mut u32) -> i32;
    type PfnNtSetSystemInformation = unsafe extern "system" fn(i32, *const c_void, u32) -> i32;

    // SAFETY: Each `GetProcAddress` target is a standard Windows API symbol in System32 `advapi32.dll` or `ntdll.dll`.
    unsafe {
        let Some(p_open_tok) = GetProcAddress(advapi.0, c"OpenProcessToken".as_ptr().cast::<u8>()) else {
            return false;
        };
        let Some(p_lookup) = GetProcAddress(advapi.0, c"LookupPrivilegeValueA".as_ptr().cast::<u8>()) else {
            return false;
        };
        let Some(p_adjust) = GetProcAddress(advapi.0, c"AdjustTokenPrivileges".as_ptr().cast::<u8>()) else {
            return false;
        };
        let Some(p_nt_set) = GetProcAddress(ntdll.0, c"NtSetSystemInformation".as_ptr().cast::<u8>()) else {
            return false;
        };

        let open_token: PfnOpenProcessToken = core::mem::transmute(p_open_tok);
        let lookup_priv: PfnLookupPrivilegeValueA = core::mem::transmute(p_lookup);
        let adjust_priv: PfnAdjustTokenPrivileges = core::mem::transmute(p_adjust);
        let nt_set_sys_info: PfnNtSetSystemInformation = core::mem::transmute(p_nt_set);

        let mut raw_tok: HANDLE = core::ptr::null_mut();
        if open_token(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut raw_tok) == 0 {
            return false;
        }
        let token = OwnedHandle(raw_tok);

        let mut luid = WinLuid {
            low_part: 0,
            high_part: 0,
        };
        if lookup_priv(
            core::ptr::null(),
            c"SeProfileSingleProcessPrivilege".as_ptr().cast::<u8>(),
            &mut luid,
        ) == 0
        {
            return false;
        }

        let tp = WinTokenPrivileges {
            privilege_count: 1,
            privileges: [WinLuidAndAttributes {
                luid,
                attributes: SE_PRIVILEGE_ENABLED,
            }],
        };
        if adjust_priv(
            token.0,
            0,
            &tp,
            core::mem::size_of::<WinTokenPrivileges>() as u32,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ) == 0
        {
            return false;
        }
        if GetLastError() == ERROR_NOT_ALL_ASSIGNED {
            return false;
        }

        let purge_cmd = MEMORY_PURGE_STANDBY_LIST;
        let status = nt_set_sys_info(
            SYSTEM_MEMORY_LIST_INFORMATION,
            &purge_cmd as *const i32 as *const c_void,
            core::mem::size_of::<i32>() as u32,
        );
        status == 0
    }
}

#[cfg(windows)]
fn evict_file_from_os_cache(path: &Path) -> Result<bool, String> {
    if !path.is_file() {
        return Err("target path is not a regular file".to_string());
    }
    // Windows has no unprivileged per-file page-cache eviction API; only report evicted when
    // an elevated standby-list purge succeeds, never from FILE_FLAG_NO_BUFFERING handle opens.
    Ok(windows_purge_standby_list())
}

#[cfg(unix)]
fn evict_file_from_os_cache(path: &Path) -> Result<bool, String> {
    use std::os::unix::io::AsRawFd;
    if !path.is_file() {
        return Err("target path is not a regular file".to_string());
    }
    let f = std::fs::File::open(path).map_err(|e| format!("open failed: {e}"))?;
    // SAFETY: `f` holds a valid file descriptor across the call; offset=0, len=0 advises dropping all pages.
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    if rc == 0 {
        Ok(true)
    } else {
        Err(format!("posix_fadvise(POSIX_FADV_DONTNEED) failed with errno {rc}"))
    }
}

#[cfg(not(any(windows, unix)))]
fn evict_file_from_os_cache(_path: &Path) -> Result<bool, String> {
    Ok(false)
}

fn merge_cold_profiler_summaries(summaries: &[ProfilerSummary]) -> ProfilerSummary {
    if summaries.is_empty() {
        return ProfilerSummary::default();
    }
    let count = summaries.len() as f64;
    let peak_ram_mib = summaries
        .iter()
        .map(|s| s.peak_ram_mib)
        .fold(0.0f64, f64::max);
    let mean_ram_mib = summaries.iter().map(|s| s.mean_ram_mib).sum::<f64>() / count;
    let mean_cpu_util_pct = summaries.iter().map(|s| s.mean_cpu_util_pct).sum::<f64>() / count;
    let peak_cpu_util_pct = summaries
        .iter()
        .map(|s| s.peak_cpu_util_pct)
        .fold(0.0f64, f64::max);
    let mean_active_cores = summaries.iter().map(|s| s.mean_active_cores).sum::<f64>() / count;
    let peak_active_cores = summaries
        .iter()
        .map(|s| s.peak_active_cores)
        .fold(0.0f64, f64::max);
    let samples_count = summaries.iter().map(|s| s.samples_count).sum();
    let samples = summaries
        .iter()
        .rev()
        .find(|s| !s.samples.is_empty())
        .map(|s| s.samples.clone())
        .unwrap_or_default();
    ProfilerSummary {
        peak_ram_mib,
        mean_ram_mib,
        mean_cpu_util_pct,
        peak_cpu_util_pct,
        mean_active_cores,
        peak_active_cores,
        samples_count,
        samples,
    }
}

struct LlamaBenchInvocation {
    rep_latencies_ms: Vec<f64>,
    wall_ms: f64,
    post_clock_mhz: u64,
    summary: ProfilerSummary,
    backend: String,
    gpu_device: Option<String>,
    peak_vram_mib: f64,
    nvml_telemetry: Option<NvmlTelemetrySnapshot>,
}

fn configure_llamacpp_bench_cmd(
    cmd: &mut Command,
    config: &BenchConfig,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    warmup_arg: usize,
    reps_arg: usize,
) {
    cmd.arg("-m")
        .arg(target_model)
        .arg("-embd")
        .arg("1")
        .arg("-fa")
        .arg("on")
        .arg("-p")
        .arg(tokens.to_string())
        .arg("-n")
        .arg("0")
        .arg("-t")
        .arg(threads.to_string())
        .arg("-r")
        .arg(reps_arg.to_string())
        .arg("-o")
        .arg("json");
    if llamacpp_uses_gpu(config) {
        cmd.arg("-ngl").arg("99");
    } else {
        if config.device == DevicePreference::Cpu
            || config.llamacpp_backend == LlamaCppBackend::Cpu
        {
            cmd.arg("-ngl").arg("0");
        }
        append_llamacpp_cpu_affinity_args(cmd, threads);
    }
    if warmup_arg == 0 {
        cmd.arg("--no-warmup");
    }
}

fn execute_llamacpp_bench_once(
    config: &BenchConfig,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    warmup_arg: usize,
    reps_arg: usize,
    csv_path: &Path,
) -> Result<LlamaBenchInvocation, Box<dyn std::error::Error>> {
    let bench_exe = config.llamacpp_dir.join(llama_bench_bin_name());
    let use_gpu = llamacpp_uses_gpu(config);
    let mut cmd = Command::new(&bench_exe);
    configure_llamacpp_bench_cmd(
        &mut cmd,
        config,
        target_model,
        tokens,
        threads,
        warmup_arg,
        reps_arg,
    );
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let spawn_start = Instant::now();
    let child = cmd.spawn()?;
    let child_pid = child.id();
    let profiler = (!config.no_telemetry)
        .then(|| AsyncProfiler::start_with_threads(child_pid, csv_path.to_path_buf(), 10, threads));

    let (output, sampled_vram_mib, sampled_clock_mhz, nvml_telemetry) =
        wait_child_with_timeout_and_gpu_telemetry(
            child,
            Duration::from_secs(config.timeout_secs),
            use_gpu,
            config.gpu_device.as_deref(),
            (!use_gpu).then_some(config.cpu_freq_ghz),
        )?;
    let wall_ms = spawn_start.elapsed().as_secs_f64() * 1000.0;
    let post_clock_mhz = if use_gpu && sampled_clock_mhz > 0 {
        sampled_clock_mhz
    } else if sampled_clock_mhz > 0 {
        sampled_clock_mhz
    } else {
        measure_instant_core_clock_mhz(config.cpu_freq_ghz)
    };
    let summary = profiler.map(|p| p.stop_with_summary()).unwrap_or_default();

    if !output.status.success() {
        let err_str = String::from_utf8_lossy(&output.stderr);
        return Err(format!("llama-bench failed: {}", err_str).into());
    }

    let out_str = String::from_utf8_lossy(&output.stdout);
    let json_val: serde_json::Value = serde_json::from_str(&out_str)?;
    let run_obj = &json_val[0];
    let backend = run_obj["backends"]
        .as_str()
        .map(|s| s.to_string())
        .unwrap_or_else(|| detect_llamacpp_backend_label(config).to_string());
    let gpu_device = run_obj["gpu_info"]
        .as_str()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut rep_latencies_ms: Vec<f64> = Vec::new();
    if let Some(samples_arr) = run_obj["samples_ns"].as_array() {
        for v in samples_arr {
            if let Some(ns) = v.as_f64() {
                rep_latencies_ms.push(ns / 1_000_000.0);
            }
        }
    }
    if rep_latencies_ms.is_empty() {
        let avg_ms = run_obj["avg_ns"].as_f64().unwrap_or(0.0) / 1_000_000.0;
        for _ in 0..reps_arg.max(1) {
            rep_latencies_ms.push(avg_ms);
        }
    }

    Ok(LlamaBenchInvocation {
        rep_latencies_ms,
        wall_ms,
        post_clock_mhz,
        summary,
        backend,
        gpu_device,
        peak_vram_mib: sampled_vram_mib,
        nvml_telemetry,
    })
}

fn compute_cold_spawn_timings(wall_ms: f64, first_ms: f64) -> (f64, f64) {
    let open_ms = (wall_ms - first_ms).max(0.0);
    let ttfe_ms = open_ms + first_ms;
    (open_ms, ttfe_ms)
}

/// Executes `N` fresh isolated `llama-bench --no-warmup -r 1` spawns with optional per-spawn OS file-cache eviction.
fn run_llamacpp_cell_cold_spawns(
    config: &BenchConfig,
    runner: &LlamaCppRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    deck_flops: u64,
    active_bytes_per_pass: u64,
) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
    let engine_name = runner.display_name();
    let total_reps = config.repetitions.max(1);
    let csv_path = config
        .output_dir
        .join(format!("{}_cold_telemetry_p{}_t{}.csv", runner.slug(), tokens, threads));
    let artifact_size_mib = std::fs::metadata(target_model)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let (cpu_pre_clock_mhz, _) = protocol::sample_clock_and_thermal(config.cpu_freq_ghz);
    let pre_clock_mhz = if llamacpp_uses_gpu(config) {
        geru_rt::gpu::nvml_monitor_for_selector(config.gpu_device.as_deref(), None)
            .and_then(|n| n.query_sm_clock_mhz())
            .map(u64::from)
            .unwrap_or(cpu_pre_clock_mhz)
    } else {
        cpu_pre_clock_mhz
    };

    let mut runs = Vec::with_capacity(total_reps);
    let mut summaries = Vec::with_capacity(total_reps);
    let mut post_clock_mhz = pre_clock_mhz;
    let mut all_evicted = config.evict_os_cache;
    let mut last_backend = "CPU".to_string();
    let mut last_gpu_device: Option<String> = None;
    let mut last_nvml_snap: Option<NvmlTelemetrySnapshot> = None;

    for rep_idx in 0..total_reps {
        if rep_idx > 0 {
            cooldown(config.cooldown_secs);
        }
        if config.evict_os_cache {
            match evict_file_from_os_cache(target_model) {
                Ok(true) => {}
                Ok(false) => all_evicted = false,
                Err(e) => {
                    all_evicted = false;
                    eprintln!(
                        "  [WARN] OS file-cache eviction skipped for {}: {}",
                        geru_rt::fs_util::display_repo_relative(target_model),
                        e
                    );
                }
            }
        }
        let inv = execute_llamacpp_bench_once(config, target_model, tokens, threads, 0, 1, &csv_path)?;
        last_backend = inv.backend.clone();
        if inv.gpu_device.is_some() {
            last_gpu_device = inv.gpu_device.clone();
        }
        if inv.post_clock_mhz > 0 {
            post_clock_mhz = inv.post_clock_mhz;
        }
        if inv.nvml_telemetry.is_some() {
            last_nvml_snap = inv.nvml_telemetry.clone();
        }
        let clock_mhz = if inv.post_clock_mhz > 0 {
            inv.post_clock_mhz
        } else {
            pre_clock_mhz
        };
        let first_ms = inv.rep_latencies_ms.first().copied().unwrap_or(inv.wall_ms);
        let (open_ms, ttfe_ms) = compute_cold_spawn_timings(inv.wall_ms, first_ms);
        let secs = (first_ms / 1000.0).max(1e-9);
        runs.push(SingleRunResult {
            engine: engine_name.clone(),
            max_vram_mb: None,
            max_ram_mb: None,
            rep: rep_idx + 1,
            tokens,
            actual_tokens: tokens,
            threads,
            latency_ms: first_ms,
            cold_open_ms: open_ms,
            first_embed_ms: first_ms,
            ttfe_ms,
            throughput_tok_s: tokens as f64 / secs,
            gflops_per_sec: (deck_flops as f64 / 1e9) / secs,
            effective_bw_gb_s: (active_bytes_per_pass as f64 / 1e9) / secs,
            cpu_util_pct: inv.summary.mean_cpu_util_pct,
            peak_working_set_mib: inv.summary.peak_ram_mib,
            peak_vram_mib: inv.peak_vram_mib,
            allocated_vram_mib: 0.0,
            clock_mhz,
            stage_profiles: None,
        });
        summaries.push(inv.summary);
    }

    let summary = merge_cold_profiler_summaries(&summaries);
    let clock_mhz = if post_clock_mhz > 0 {
        post_clock_mhz
    } else {
        pre_clock_mhz
    };
    let aggregated = aggregate_cell_runs(
        &engine_name,
        None,
        None,
        tokens,
        threads,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        true,
        all_evicted,
        artifact_size_mib,
        runner.study_group().map(|s| s.to_string()),
        &runs,
        &summary,
        deck_flops,
        active_bytes_per_pass,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        true,
        1.0,
        true,
        (!config.no_telemetry).then(|| csv_path.to_string_lossy().to_string()),
        None,
        None,
        None,
        Vec::new(),
        &last_backend,
        last_gpu_device,
        CellExtraTelemetry {
            nvml_telemetry: last_nvml_snap,
            ..Default::default()
        },
    );

    Ok(CellRunOutput {
        runs,
        aggregated,
        engine_flops: StageFlopsSnapshot::default(),
        profiler_summary: summary,
    })
}

/// Executes `llama-bench -r <reps>` in a single process invocation under 100 Hz CPU + Peak RAM supervision.
fn run_llamacpp_cell_multi_rep(
    config: &BenchConfig,
    runner: &LlamaCppRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    deck_flops: u64,
    active_bytes_per_pass: u64,
) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
    let engine_name = runner.display_name();
    let csv_path = config
        .output_dir
        .join(format!("{}_telemetry_p{}_t{}.csv", runner.slug(), tokens, threads));
    let artifact_size_mib = std::fs::metadata(target_model)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let (cpu_pre_clock_mhz, _) = protocol::sample_clock_and_thermal(config.cpu_freq_ghz);
    let pre_clock_mhz = if llamacpp_uses_gpu(config) {
        geru_rt::gpu::nvml_monitor_for_selector(config.gpu_device.as_deref(), None)
            .and_then(|n| n.query_sm_clock_mhz())
            .map(u64::from)
            .unwrap_or(cpu_pre_clock_mhz)
    } else {
        cpu_pre_clock_mhz
    };

    let inv = execute_llamacpp_bench_once(
        config,
        target_model,
        tokens,
        threads,
        config.warmup,
        config.repetitions,
        &csv_path,
    )?;
    let post_clock_mhz = inv.post_clock_mhz;
    let clock_mhz = if post_clock_mhz > 0 { post_clock_mhz } else { pre_clock_mhz };
    let summary = inv.summary;

    let sum_samples_ms: f64 = inv.rep_latencies_ms.iter().sum();
    let (cold_open_ms, warmup_ms, first_embed_ms, ttfe_ms) = if config.warmup == 0 {
        let first_ms = inv.rep_latencies_ms.first().copied().unwrap_or(0.0);
        let open_ms = (inv.wall_ms - sum_samples_ms).max(0.0);
        (open_ms, 0.0, first_ms, open_ms + first_ms)
    } else {
        // `llama-bench` performs 1 internal warmup pass prior to R timed samples in-process.
        let cold_total_ms = (inv.wall_ms - sum_samples_ms).max(0.0);
        let est_first_ms = inv.rep_latencies_ms.first().copied().unwrap_or(0.0).min(cold_total_ms);
        let open_ms = (cold_total_ms - est_first_ms).max(0.0);
        (open_ms, est_first_ms, est_first_ms, cold_total_ms)
    };

    let mut runs = Vec::with_capacity(inv.rep_latencies_ms.len());
    for (idx, &lat_ms) in inv.rep_latencies_ms.iter().enumerate() {
        let secs = (lat_ms / 1000.0).max(1e-9);
        let tok_s = tokens as f64 / secs;
        let gflops_s = (deck_flops as f64 / 1e9) / secs;
        let bw_gb_s = (active_bytes_per_pass as f64 / 1e9) / secs;
        runs.push(SingleRunResult {
            engine: engine_name.clone(),
            max_vram_mb: None,
            max_ram_mb: None,
            rep: idx + 1,
            tokens,
            actual_tokens: tokens,
            threads,
            latency_ms: lat_ms,
            cold_open_ms: if idx == 0 { cold_open_ms } else { 0.0 },
            first_embed_ms: if idx == 0 { first_embed_ms } else { 0.0 },
            ttfe_ms: if idx == 0 { ttfe_ms } else { 0.0 },
            throughput_tok_s: tok_s,
            gflops_per_sec: gflops_s,
            effective_bw_gb_s: bw_gb_s,
            cpu_util_pct: summary.mean_cpu_util_pct,
            peak_working_set_mib: summary.peak_ram_mib,
            peak_vram_mib: inv.peak_vram_mib,
            allocated_vram_mib: 0.0,
            clock_mhz,
            stage_profiles: None,
        });
    }

    let aggregated = aggregate_cell_runs(
        &engine_name,
        None,
        None,
        tokens,
        threads,
        config.warmup,
        cold_open_ms,
        warmup_ms,
        first_embed_ms,
        ttfe_ms,
        false,
        false,
        artifact_size_mib,
        runner.study_group().map(|s| s.to_string()),
        &runs,
        &summary,
        deck_flops,
        active_bytes_per_pass,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        true,
        1.0,
        true,
        (!config.no_telemetry).then(|| csv_path.to_string_lossy().to_string()),
        None,
        None,
        None,
        Vec::new(),
        &inv.backend,
        inv.gpu_device,
        CellExtraTelemetry {
            nvml_telemetry: inv.nvml_telemetry,
            ..Default::default()
        },
    );

    Ok(CellRunOutput {
        runs,
        aggregated,
        engine_flops: StageFlopsSnapshot::default(),
        profiler_summary: summary,
    })
}

struct GeruWorkerInvocation {
    metrics: WorkerOutputPayload,
    summary: ProfilerSummary,
    peak_ram_mib: f64,
    pre_clock_mhz: u64,
    post_clock_mhz: u64,
    wall_ms: f64,
}

fn execute_geru_worker_once(
    config: &BenchConfig,
    runner: &GeruRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    warmup_arg: usize,
    reps_arg: usize,
    csv_path: &Path,
) -> Result<GeruWorkerInvocation, Box<dyn std::error::Error>> {
    let max_vram_mb = runner.max_vram_mb;
    let max_ram_mb = runner.max_ram_mb;
    let stream_slots = runner.stream_slots;
    let current_exe = std::env::current_exe()?;
    let (fallback_clock_mhz, _) = protocol::sample_clock_and_thermal(config.cpu_freq_ghz);

    let mut cmd = Command::new(&current_exe);
    cmd.env_remove("GERU_MAX_VRAM_MB")
        .env_remove("GERU_MAX_RAM_MB")
        .env_remove("GERU_STREAM_SLOTS");
    if config.mode == BenchmarkMode::Ablation {
        for key in [
            "GERU_ROWQ8",
            "GERU_BF16_ATTN",
            "GERU_STREAM",
            "GERU_WARM_AHEAD",
            "GERU_F16_REQUANT",
        ] {
            cmd.env_remove(key);
        }
    }
    for (k, v) in &runner.worker_envs {
        cmd.env(k, v);
    }

    cmd.arg("--worker")
        .arg("--model")
        .arg(target_model)
        .arg("--tokens")
        .arg(tokens.to_string())
        .arg("--threads")
        .arg(threads.to_string())
        .arg("--max-vram-mb")
        .arg(max_vram_mb.map_or_else(|| "auto".to_string(), |v| v.to_string()))
        .arg("--max-ram-mb")
        .arg(max_ram_mb.map_or_else(|| "auto".to_string(), |r| r.to_string()))
        .arg("--stream-slots")
        .arg(stream_slots.to_string())
        .arg("--warmup")
        .arg(warmup_arg.to_string())
        .arg("--reps")
        .arg(reps_arg.to_string())
        .arg("--warmup-settle-ms")
        .arg(config.warmup_settle_ms.to_string())
        .arg("--min-window-ms")
        .arg(config.min_window_ms.to_string())
        .arg("--timeout-secs")
        .arg(config.timeout_secs.to_string())
        .arg("--device")
        .arg(config.device.as_str())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if config.fixed_reps {
        cmd.arg("--fixed-reps");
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
    if config.verbose {
        cmd.arg("--verbose");
    }
    if config.batch_docs > 1 {
        cmd.arg("--batch-docs").arg(config.batch_docs.to_string());
    }
    if runner.force_full_final_layer {
        cmd.arg("--force-full-final-layer");
    }
    if config.stage_profile {
        cmd.arg("--stage-profile");
    }
    if config.mode == BenchmarkMode::Profile || geru_rt::geru_env::gpu_shader_clock() {
        cmd.arg("--shader-clock");
    }

    let spawn_start = Instant::now();
    let child = cmd.spawn()?;
    let child_pid = child.id();
    let profiler = (!config.no_telemetry)
        .then(|| AsyncProfiler::start_with_threads(child_pid, csv_path.to_path_buf(), 10, threads));

    let parent_timeout = if config.timeout_secs > 0 {
        Duration::from_secs(config.timeout_secs.saturating_add(5))
    } else {
        Duration::ZERO
    };
    let sample_child_vram = config.device != DevicePreference::Cpu;
    let (output, parent_sampled_vram_mib, parent_peak_sm_clock_mhz, parent_last_nvml_snap) =
        wait_child_with_timeout_and_gpu_telemetry(
            child,
            parent_timeout,
            sample_child_vram,
            config.gpu_device.as_deref(),
            None,
        )?;
    let wall_ms = spawn_start.elapsed().as_secs_f64() * 1000.0;
    let raw_summary = profiler.map(|p| p.stop_with_summary()).unwrap_or_default();

    if !output.status.success() {
        let err_str = String::from_utf8_lossy(&output.stderr);
        return Err(format!("geru worker failed: {}", err_str).into());
    }
    if config.verbose && !output.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
    }

    let out_str = String::from_utf8_lossy(&output.stdout);
    let mut worker_metrics = parse_worker_json_line(&out_str)?;
    let is_gpu_metrics = !worker_metrics.backend.eq_ignore_ascii_case("cpu");
    if is_gpu_metrics {
        worker_metrics.peak_vram_mib = worker_metrics.peak_vram_mib.max(parent_sampled_vram_mib);
        if worker_metrics.nvml_telemetry.is_none() {
            worker_metrics.nvml_telemetry = parent_last_nvml_snap;
        }
    }

    let pre_clock_mhz = if worker_metrics.pre_clock_mhz > 0 {
        worker_metrics.pre_clock_mhz
    } else {
        fallback_clock_mhz
    };
    let post_clock_mhz = if is_gpu_metrics {
        if worker_metrics.post_clock_mhz >= 800 {
            worker_metrics.post_clock_mhz
        } else if parent_peak_sm_clock_mhz > 0 {
            parent_peak_sm_clock_mhz.max(worker_metrics.post_clock_mhz)
        } else if worker_metrics.post_clock_mhz > 0 {
            worker_metrics.post_clock_mhz
        } else {
            pre_clock_mhz
        }
    } else if worker_metrics.post_clock_mhz > 0 {
        worker_metrics.post_clock_mhz
    } else {
        pre_clock_mhz
    };

    let windowed_summary = if !config.no_telemetry {
        raw_summary.windowed(
            worker_metrics.timed_window_start_ms,
            worker_metrics.timed_window_end_ms,
        )
    } else {
        raw_summary
    };
    let peak_ram_mib = windowed_summary
        .peak_ram_mib
        .max(worker_metrics.worker_self_peak_ram_mib);
    let mut final_summary = windowed_summary;
    final_summary.peak_ram_mib = peak_ram_mib;

    Ok(GeruWorkerInvocation {
        metrics: worker_metrics,
        summary: final_summary,
        peak_ram_mib,
        pre_clock_mhz,
        post_clock_mhz,
        wall_ms,
    })
}

/// Spawns `N` fresh isolated GERu worker processes (`--worker --warmup 0 --reps 1`) with optional per-spawn OS file-cache eviction.
fn run_geru_cell_cold_spawns(
    config: &BenchConfig,
    runner: &GeruRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    deck_flops: u64,
    active_bytes_per_pass: u64,
) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
    let max_vram_mb = runner.max_vram_mb;
    let max_ram_mb = runner.max_ram_mb;
    let engine_name = runner.display_name();
    let total_reps = config.repetitions.max(1);
    let csv_path = config.output_dir.join(format!(
        "{}_cold_telemetry_p{}_t{}.csv",
        runner.slug(),
        tokens,
        threads
    ));
    let artifact_size_mib = std::fs::metadata(target_model)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);

    let mut runs = Vec::with_capacity(total_reps);
    let mut summaries = Vec::with_capacity(total_reps);
    let mut all_evicted = config.evict_os_cache;
    let mut pre_clock_mhz = 0u64;
    let mut post_clock_mhz = 0u64;
    let mut eff_flops = deck_flops;
    let mut last_engine_flops = StageFlopsSnapshot::default();
    let mut sanity_finite = true;
    let mut sanity_l2_norm = 1.0f32;
    let mut sanity_self_consistent = true;
    let mut last_stage_breakdown = None;
    let mut last_deep_profile = None;
    let mut last_gpu_detailed_profile = None;
    let mut last_diagnostics = Vec::new();
    let mut last_backend = "CPU".to_string();
    let mut last_gpu_device: Option<String> = None;
    let mut last_sm_count = 0u32;
    let mut last_nvml_snap: Option<NvmlTelemetrySnapshot> = None;
    let mut last_private_commit_mib = 0.0f64;

    for rep_idx in 0..total_reps {
        if rep_idx > 0 {
            cooldown(config.cooldown_secs);
        }
        if config.evict_os_cache {
            match evict_file_from_os_cache(target_model) {
                Ok(true) => {}
                Ok(false) => all_evicted = false,
                Err(e) => {
                    all_evicted = false;
                    eprintln!(
                        "  [WARN] OS file-cache eviction skipped for {}: {}",
                        geru_rt::fs_util::display_repo_relative(target_model),
                        e
                    );
                }
            }
        }
        let inv = execute_geru_worker_once(
            config,
            runner,
            target_model,
            tokens,
            threads,
            0,
            1,
            &csv_path,
        )?;
        let m = inv.metrics;
        if pre_clock_mhz == 0 {
            pre_clock_mhz = inv.pre_clock_mhz;
        }
        post_clock_mhz = inv.post_clock_mhz;
        if m.engine_flops.total() > 0 {
            eff_flops = m.engine_flops.total();
        }
        last_engine_flops = m.engine_flops;
        sanity_finite &= m.sanity_finite;
        sanity_l2_norm = m.sanity_l2_norm;
        sanity_self_consistent &= m.sanity_self_consistent;
        if !m.stage_metrics.is_empty() {
            last_stage_breakdown = Some(m.stage_metrics.clone());
        }
        if m.deep_profile.is_some() {
            last_deep_profile = m.deep_profile;
        }
        if m.gpu_detailed_profile.is_some() {
            last_gpu_detailed_profile = m.gpu_detailed_profile;
        }
        if !m.diagnostics.is_empty() {
            last_diagnostics = m.diagnostics;
        }
        if !m.backend.is_empty() {
            last_backend = m.backend;
        }
        if m.gpu_device.is_some() {
            last_gpu_device = m.gpu_device;
        }
        if m.sm_count > 0 {
            last_sm_count = m.sm_count;
        }
        if m.nvml_telemetry.is_some() {
            last_nvml_snap = m.nvml_telemetry;
        }
        last_private_commit_mib = last_private_commit_mib.max(m.private_commit_mib);

        let first_ms = if m.first_embed_ms > 0.0 {
            m.first_embed_ms
        } else {
            m.rep_latencies_ms.first().copied().unwrap_or(m.latency_ms)
        };
        let (open_ms, ttfe_ms) = compute_cold_spawn_timings(inv.wall_ms, first_ms);
        let secs = (first_ms / 1000.0).max(1e-9);
        runs.push(SingleRunResult {
            engine: engine_name.clone(),
            max_vram_mb,
            max_ram_mb,
            rep: rep_idx + 1,
            tokens,
            actual_tokens: m.actual_tokens,
            threads,
            latency_ms: first_ms,
            cold_open_ms: open_ms,
            first_embed_ms: first_ms,
            ttfe_ms,
            throughput_tok_s: (m.actual_tokens as f64) / secs,
            gflops_per_sec: (eff_flops as f64 / 1e9) / secs,
            effective_bw_gb_s: (active_bytes_per_pass as f64 / 1e9) / secs,
            cpu_util_pct: inv.summary.mean_cpu_util_pct,
            peak_working_set_mib: inv.peak_ram_mib,
            peak_vram_mib: m.peak_vram_mib,
            allocated_vram_mib: m.allocated_vram_mib,
            clock_mhz: inv.post_clock_mhz,
            stage_profiles: (!m.stage_metrics.is_empty()).then_some(m.stage_metrics),
        });
        summaries.push(inv.summary);
    }

    let final_summary = merge_cold_profiler_summaries(&summaries);
    let clock_mhz = post_clock_mhz;
    let aggregated = aggregate_cell_runs(
        &engine_name,
        max_vram_mb,
        max_ram_mb,
        tokens,
        threads,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        true,
        all_evicted,
        artifact_size_mib,
        runner.study_group().map(|s| s.to_string()),
        &runs,
        &final_summary,
        eff_flops,
        active_bytes_per_pass,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        sanity_finite,
        sanity_l2_norm,
        sanity_self_consistent,
        (!config.no_telemetry).then(|| csv_path.to_string_lossy().to_string()),
        last_stage_breakdown,
        last_deep_profile,
        last_gpu_detailed_profile,
        last_diagnostics,
        &last_backend,
        last_gpu_device,
        CellExtraTelemetry {
            sm_count: last_sm_count,
            nvml_telemetry: last_nvml_snap,
            private_commit_mib: last_private_commit_mib,
        },
    );

    Ok(CellRunOutput {
        runs,
        aggregated,
        engine_flops: last_engine_flops,
        profiler_summary: final_summary,
    })
}

/// Spawns ONE in-process multi-repetition GERu worker (`--worker --warmup W --reps R --max-vram-mb V --max-ram-mb M`)
/// under 100 Hz CPU + Peak RAM supervision, filtering CPU % across `[TIMED_WINDOW_START_MS, TIMED_WINDOW_END_MS]`.
fn run_geru_cell_multi_rep(
    config: &BenchConfig,
    runner: &GeruRunner,
    target_model: &Path,
    tokens: usize,
    threads: usize,
    deck_flops: u64,
    active_bytes_per_pass: u64,
) -> Result<CellRunOutput, Box<dyn std::error::Error>> {
    let max_vram_mb = runner.max_vram_mb;
    let max_ram_mb = runner.max_ram_mb;
    let engine_name = if config.batch_docs > 1 {
        format!("{} (B={})", runner.display_name(), config.batch_docs)
    } else {
        runner.display_name()
    };
    let csv_path = config.output_dir.join(format!(
        "{}_telemetry_p{}_t{}.csv",
        runner.slug(),
        tokens,
        threads
    ));
    let artifact_size_mib = std::fs::metadata(target_model)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);

    let inv = execute_geru_worker_once(
        config,
        runner,
        target_model,
        tokens,
        threads,
        config.warmup,
        config.repetitions,
        &csv_path,
    )?;
    let worker_metrics = inv.metrics;
    let pre_clock_mhz = inv.pre_clock_mhz;
    let post_clock_mhz = inv.post_clock_mhz;
    let clock_mhz = post_clock_mhz;
    let peak_ram_mib = inv.peak_ram_mib;
    let final_summary = inv.summary;

    let eff_flops = if worker_metrics.engine_flops.total() > 0 {
        worker_metrics.engine_flops.total()
    } else {
        deck_flops
    };

    let rep_latencies = if !worker_metrics.rep_latencies_ms.is_empty() {
        worker_metrics.rep_latencies_ms.clone()
    } else {
        vec![worker_metrics.latency_ms]
    };

    let mut runs = Vec::with_capacity(rep_latencies.len());
    for (idx, &lat_ms) in rep_latencies.iter().enumerate() {
        let secs = (lat_ms / 1000.0).max(1e-9);
        let tok_s = (worker_metrics.actual_tokens as f64) / secs;
        let gflops_s = (eff_flops as f64 / 1e9) / secs;
        let bw_gb_s = (active_bytes_per_pass as f64 / 1e9) / secs;
        runs.push(SingleRunResult {
            engine: engine_name.clone(),
            max_vram_mb,
            max_ram_mb,
            rep: idx + 1,
            tokens,
            actual_tokens: worker_metrics.actual_tokens,
            threads,
            latency_ms: lat_ms,
            cold_open_ms: if idx == 0 { worker_metrics.cold_open_ms } else { 0.0 },
            first_embed_ms: if idx == 0 { worker_metrics.first_embed_ms } else { 0.0 },
            ttfe_ms: if idx == 0 { worker_metrics.ttfe_ms } else { 0.0 },
            throughput_tok_s: tok_s,
            gflops_per_sec: gflops_s,
            effective_bw_gb_s: bw_gb_s,
            cpu_util_pct: final_summary.mean_cpu_util_pct,
            peak_working_set_mib: peak_ram_mib,
            peak_vram_mib: worker_metrics.peak_vram_mib,
            allocated_vram_mib: worker_metrics.allocated_vram_mib,
            clock_mhz,
            stage_profiles: if idx + 1 == rep_latencies.len() && !worker_metrics.stage_metrics.is_empty() {
                Some(worker_metrics.stage_metrics.clone())
            } else {
                None
            },
        });
    }

    let stage_breakdown = if worker_metrics.stage_metrics.is_empty() {
        None
    } else {
        Some(worker_metrics.stage_metrics)
    };

    let aggregated = aggregate_cell_runs(
        &engine_name,
        max_vram_mb,
        max_ram_mb,
        tokens,
        threads,
        config.warmup,
        worker_metrics.cold_open_ms,
        worker_metrics.warmup_ms,
        worker_metrics.first_embed_ms,
        worker_metrics.ttfe_ms,
        false,
        false,
        artifact_size_mib,
        runner.study_group().map(|s| s.to_string()),
        &runs,
        &final_summary,
        eff_flops,
        active_bytes_per_pass,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        worker_metrics.sanity_finite,
        worker_metrics.sanity_l2_norm,
        worker_metrics.sanity_self_consistent,
        (!config.no_telemetry).then(|| csv_path.to_string_lossy().to_string()),
        stage_breakdown,
        worker_metrics.deep_profile,
        worker_metrics.gpu_detailed_profile,
        worker_metrics.diagnostics,
        &worker_metrics.backend,
        worker_metrics.gpu_device,
        CellExtraTelemetry {
            sm_count: worker_metrics.sm_count,
            nvml_telemetry: worker_metrics.nvml_telemetry,
            private_commit_mib: worker_metrics.private_commit_mib,
        },
    );

    Ok(CellRunOutput {
        runs,
        aggregated,
        engine_flops: worker_metrics.engine_flops,
        profiler_summary: final_summary,
    })
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct WorkerOutputPayload {
    actual_tokens: usize,
    #[serde(default)]
    max_vram_mb: Option<u64>,
    #[serde(default)]
    max_ram_mb: Option<u64>,
    warmup: usize,
    reps: usize,
    cold_open_ms: f64,
    ram_after_open_mib: f64,
    warmup_ms: f64,
    #[serde(default)]
    first_embed_ms: f64,
    #[serde(default)]
    ttfe_ms: f64,
    timed_window_start_ms: u64,
    timed_window_end_ms: u64,
    rep_latencies_ms: Vec<f64>,
    latency_ms: f64,
    throughput_tok_s: f64,
    worker_self_peak_ram_mib: f64,
    sanity_finite: bool,
    sanity_l2_norm: f32,
    sanity_self_consistent: bool,
    #[serde(default)]
    pre_clock_mhz: u64,
    #[serde(default)]
    post_clock_mhz: u64,
    #[serde(default)]
    power_status: PowerStatusSnapshot,
    #[serde(default)]
    stage_metrics: Vec<StageMetric>,
    #[serde(default)]
    engine_flops: StageFlopsSnapshot,
    #[serde(default)]
    deep_profile: Option<DeepProfileReport>,
    #[serde(default)]
    gpu_detailed_profile: Option<GpuDetailedProfile>,
    #[serde(default)]
    diagnostics: Vec<BottleneckDiagnostic>,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    gpu_device: Option<String>,
    #[serde(default)]
    sm_count: u32,
    #[serde(default)]
    peak_vram_mib: f64,
    #[serde(default)]
    allocated_vram_mib: f64,
    #[serde(default)]
    nvml_telemetry: Option<NvmlTelemetrySnapshot>,
    #[serde(default)]
    private_commit_mib: f64,
}

fn parse_worker_json_line(stdout: &str) -> Result<WorkerOutputPayload, Box<dyn std::error::Error>> {
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("WORKER_JSON:") {
            let payload: WorkerOutputPayload = serde_json::from_str(rest.trim())?;
            return Ok(payload);
        }
    }
    Err("Missing WORKER_JSON prefix in worker output".into())
}

#[derive(Debug, Clone, Default)]
struct CellExtraTelemetry {
    sm_count: u32,
    nvml_telemetry: Option<NvmlTelemetrySnapshot>,
    private_commit_mib: f64,
}

#[allow(clippy::too_many_arguments)]
fn aggregate_cell_runs(
    engine: &str,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    tokens: usize,
    threads: usize,
    warmup: usize,
    cold_open_ms: f64,
    warmup_ms: f64,
    first_embed_ms: f64,
    ttfe_ms: f64,
    is_cold_spawns: bool,
    os_cache_evicted: bool,
    artifact_size_mib: f64,
    study_group: Option<String>,
    runs: &[SingleRunResult],
    profiler_summary: &ProfilerSummary,
    total_flops: u64,
    active_bytes_per_pass: u64,
    clock_mhz: u64,
    pre_clock_mhz: u64,
    post_clock_mhz: u64,
    sanity_finite: bool,
    sanity_l2_norm: f32,
    sanity_self_consistent: bool,
    csv_path: Option<String>,
    stage_breakdown: Option<Vec<StageMetric>>,
    deep_profile: Option<DeepProfileReport>,
    gpu_detailed_profile: Option<GpuDetailedProfile>,
    diagnostics: Vec<BottleneckDiagnostic>,
    backend: &str,
    gpu_device: Option<String>,
    extras: CellExtraTelemetry,
) -> AggregatedResult {
    let mut latencies: Vec<f64> = runs.iter().map(|r| r.latency_ms).collect();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let min = *latencies.first().unwrap_or(&0.0);
    let max = *latencies.last().unwrap_or(&0.0);
    let p50 = compute_median_sorted(&latencies);
    let (mean, std) = compute_mean_std(&latencies);
    let cv_pct = detreport::cv_from_std_dev(std, mean);

    let (eff_cold_open_ms, cold_open_std_ms, eff_first_embed_ms, first_embed_std_ms, eff_ttfe_ms, ttfe_std_ms) =
        if is_cold_spawns {
            let opens: Vec<f64> = runs.iter().map(|r| r.cold_open_ms).collect();
            let firsts: Vec<f64> = runs.iter().map(|r| r.first_embed_ms).collect();
            let ttfes: Vec<f64> = runs.iter().map(|r| r.ttfe_ms).collect();
            let (om, os) = compute_mean_std(&opens);
            let (fm, fs) = compute_mean_std(&firsts);
            let (tm, ts) = compute_mean_std(&ttfes);
            (om, os, fm, fs, tm, ts)
        } else {
            (cold_open_ms, 0.0, first_embed_ms, 0.0, ttfe_ms, 0.0)
        };

    let actual_tokens = runs.first().map_or(tokens, |r| r.actual_tokens);
    let mean_secs = (mean / 1000.0).max(1e-9);
    let throughput = if mean > 0.0 {
        (actual_tokens as f64) / mean_secs
    } else {
        0.0
    };
    let gflops_per_sec = if mean > 0.0 {
        (total_flops as f64 / 1e9) / mean_secs
    } else {
        0.0
    };
    let effective_bw_gb_s = if mean > 0.0 {
        (active_bytes_per_pass as f64 / 1e9) / mean_secs
    } else {
        0.0
    };
    let is_gpu = is_gpu_backend_name(backend);
    let eff_sm_count = if extras.sm_count > 0 {
        extras.sm_count
    } else {
        gpu_detailed_profile
            .as_ref()
            .and_then(|gp| gp.roofline.as_ref().map(|rf| rf.sm_count))
            .unwrap_or(0)
    };
    let core_hz = (clock_mhz.max(1) as f64) * 1e6;
    let flops_per_core_cycle = if mean > 0.0 && clock_mhz > 0 {
        if is_gpu {
            if eff_sm_count > 0 {
                (total_flops as f64) / (mean_secs * core_hz * (eff_sm_count as f64))
            } else {
                0.0
            }
        } else {
            (total_flops as f64) / (mean_secs * core_hz * (threads.max(1) as f64))
        }
    } else {
        0.0
    };

    let peak_ws = profiler_summary.peak_ram_mib.max(
        runs.iter()
            .map(|r| r.peak_working_set_mib)
            .fold(0.0f64, f64::max),
    );
    let peak_vram_mib = runs
        .iter()
        .map(|r| r.peak_vram_mib)
        .fold(0.0f64, f64::max);
    let allocated_vram_mib = runs
        .iter()
        .map(|r| r.allocated_vram_mib)
        .fold(0.0f64, f64::max);

    AggregatedResult {
        engine: engine.to_string(),
        max_vram_mb,
        max_ram_mb,
        tokens,
        actual_tokens,
        threads,
        repetitions: runs.len(),
        warmup,
        cold_open_ms: eff_cold_open_ms,
        cold_open_std_ms,
        warmup_ms,
        first_embed_ms: eff_first_embed_ms,
        first_embed_std_ms,
        ttfe_ms: eff_ttfe_ms,
        ttfe_std_ms,
        os_cache_evicted,
        artifact_size_mib,
        study_group,
        latency_p50_ms: p50,
        latency_min_ms: min,
        latency_max_ms: max,
        latency_mean_ms: mean,
        latency_std_ms: std,
        cv_pct,
        throughput_tok_s: throughput,
        gflops_per_sec,
        effective_bw_gb_s,
        flops_per_core_cycle,
        mean_cpu_util_pct: profiler_summary.mean_cpu_util_pct,
        peak_cpu_util_pct: profiler_summary.peak_cpu_util_pct,
        peak_working_set_mib: peak_ws,
        backend: backend.to_string(),
        gpu_device,
        sm_count: eff_sm_count,
        peak_vram_mib,
        allocated_vram_mib,
        nvml_telemetry: extras.nvml_telemetry.or_else(|| {
            gpu_detailed_profile
                .as_ref()
                .and_then(|gp| gp.nvml_telemetry.clone())
        }),
        private_commit_mib: extras.private_commit_mib,
        clock_mhz,
        pre_clock_mhz,
        post_clock_mhz,
        sanity_finite,
        sanity_l2_norm,
        sanity_self_consistent,
        csv_path,
        stage_breakdown,
        deep_profile,
        gpu_detailed_profile,
        diagnostics,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuStageKind {
    NonFlop,
    Int8Imma,
    Int8Dp4a,
    Fp16Hmma,
    Fp32Simt,
}

fn is_general_gemm_pipeline(name: &str, category: &str) -> bool {
    category != "utility"
        && !name.contains("flash_attn")
        && !name.contains("qkv")
        && !name.contains("swiglu")
        && !name.contains("gate_up")
}

fn pick_gemm_kind(coopmat: u64, dp4a: u64, fallback: u64) -> Option<GpuStageKind> {
    if coopmat > 0 && coopmat >= dp4a && coopmat >= fallback {
        Some(GpuStageKind::Int8Imma)
    } else if dp4a > 0 && dp4a >= fallback {
        Some(GpuStageKind::Int8Dp4a)
    } else if fallback > 0 {
        Some(GpuStageKind::Fp32Simt)
    } else {
        None
    }
}

fn resolve_gpu_stage_kinds(
    gpu_prof: Option<&GpuDetailedProfile>,
    roofline: Option<&GpuRooflineSpec>,
) -> (GpuStageKind, GpuStageKind, GpuStageKind, GpuStageKind) {
    let fallback_non_tc = || {
        if roofline.is_some_and(|r| r.cc_major > 0 && r.cc_major < 7) {
            let gemm_k = if roofline.is_some_and(|r| r.cc_major == 6 && r.cc_minor == 1) {
                GpuStageKind::Int8Dp4a
            } else {
                GpuStageKind::Fp32Simt
            };
            (gemm_k, GpuStageKind::Fp32Simt, gemm_k, gemm_k)
        } else {
            (
                GpuStageKind::Int8Imma,
                GpuStageKind::Fp16Hmma,
                GpuStageKind::Int8Imma,
                GpuStageKind::Int8Imma,
            )
        }
    };
    let Some(gp) = gpu_prof else {
        return fallback_non_tc();
    };
    let dt = &gp.dispatch_telemetry;
    if dt.total_dispatches == 0 {
        return fallback_non_tc();
    }

    let mut gen_coop = 0u64;
    let mut gen_dp4a = 0u64;
    let mut gen_fb = 0u64;
    let mut qkv_coop = 0u64;
    let mut qkv_dp4a = 0u64;
    let mut qkv_fb = 0u64;
    let mut swiglu_coop = 0u64;
    let mut swiglu_dp4a = 0u64;
    let mut swiglu_fb = 0u64;
    let mut fa_coop = 0u64;
    let mut fa_fb = 0u64;

    for p in &dt.per_pipeline {
        let name = p.pipeline_name.as_str();
        let cat = p.category.as_str();
        let n = p.dispatches;
        if name.contains("flash_attn") && !name.contains("reduce") {
            match cat {
                "coopmat" => fa_coop += n,
                "fallback" => fa_fb += n,
                _ => {}
            }
        } else if name.contains("qkv") && !name.contains("qkv_prep") {
            match cat {
                "coopmat" => qkv_coop += n,
                "dp4a" => qkv_dp4a += n,
                "fallback" => qkv_fb += n,
                _ => {}
            }
        } else if (name.contains("swiglu") || name.contains("gate_up")) && !name.contains("reduce") {
            match cat {
                "coopmat" => swiglu_coop += n,
                "dp4a" => swiglu_dp4a += n,
                "fallback" => swiglu_fb += n,
                _ => {}
            }
        } else if is_general_gemm_pipeline(name, cat) {
            match cat {
                "coopmat" => gen_coop += n,
                "dp4a" => gen_dp4a += n,
                "fallback" => gen_fb += n,
                _ => {}
            }
        }
    }

    let overall_gemm = pick_gemm_kind(
        dt.coopmat_dispatches.saturating_sub(fa_coop),
        dt.dp4a_dispatches,
        dt.fallback_dispatches.saturating_sub(fa_fb),
    )
    .unwrap_or(GpuStageKind::Int8Imma);
    let attn_out_kind = pick_gemm_kind(gen_coop, gen_dp4a, gen_fb).unwrap_or(overall_gemm);
    let qkv_kind = pick_gemm_kind(qkv_coop, qkv_dp4a, qkv_fb).unwrap_or(attn_out_kind);
    // Gate+Up accounts for ~2/3 of FFN FLOPs and Down (general GEMM) ~1/3.
    let swiglu_kind = pick_gemm_kind(
        swiglu_coop.saturating_mul(2) + gen_coop,
        swiglu_dp4a.saturating_mul(2) + gen_dp4a,
        swiglu_fb.saturating_mul(2) + gen_fb,
    )
    .unwrap_or(attn_out_kind);
    let gqa_kind = if fa_coop > 0 && fa_coop >= fa_fb {
        GpuStageKind::Fp16Hmma
    } else if fa_fb > 0 {
        GpuStageKind::Fp32Simt
    } else {
        GpuStageKind::Fp16Hmma
    };

    (qkv_kind, gqa_kind, attn_out_kind, swiglu_kind)
}

fn non_overlapped_external_io_us(gp: &GpuDetailedProfile) -> f64 {
    let dma_nvme_us = gp.boundary.host_dma_total_us + gp.boundary.nvme_wait_total_us;
    if dma_nvme_us <= 0.0 {
        return 0.0;
    }
    if let Some(ref gd) = gp.graph_vs_ungraphed {
        let wall_us = gd.ungraphed_profiled_pass_ms * 1000.0;
        (wall_us - gp.total_gpu_pass_us).max(0.0).min(dma_nvme_us)
    } else {
        (dma_nvme_us - gp.total_layer_compute_us).max(0.0)
    }
}

fn compute_gpu_stage_metrics(
    agg: &LayerCycleProfile,
    engine_flops: &geru_rt::engine::FlopCounter,
    gpu_prof: Option<&GpuDetailedProfile>,
    roofline: Option<&GpuRooflineSpec>,
    gpu_clock_mhz: f64,
    cpu_freq_ghz: f64,
) -> Vec<StageMetric> {
    let pre_attn_norm_flops = engine_flops.rmsnorm_flops * 4 / 9;
    let res_ffn_norm_flops = engine_flops
        .rmsnorm_flops
        .saturating_sub(pre_attn_norm_flops);
    let (qkv_kind, gqa_kind, attn_out_kind, ffn_kind) = resolve_gpu_stage_kinds(gpu_prof, roofline);

    let stage_defs: [(&str, &str, u64, u64, GpuStageKind); 11] = [
        ("1. prefetch", "prefetch", agg.prefetch_cycles, 0, GpuStageKind::NonFlop),
        (
            "2. attn_norm",
            "attn_norm",
            agg.attn_norm_cycles,
            pre_attn_norm_flops,
            GpuStageKind::Fp32Simt,
        ),
        ("3. qkv", "qkv", agg.qkv_cycles, engine_flops.qkv_flops, qkv_kind),
        ("4. rope", "rope", agg.rope_cycles, engine_flops.rope_flops, GpuStageKind::Fp32Simt),
        (
            "5. gqa_attention",
            "gqa_attention",
            agg.gqa_cycles,
            engine_flops.gqa_flops,
            gqa_kind,
        ),
        (
            "6. attn_out",
            "attn_out",
            agg.attn_out_cycles,
            engine_flops.attn_out_flops,
            attn_out_kind,
        ),
        ("7. swiglu_ffn", "swiglu_ffn", agg.ffn_cycles, engine_flops.ffn_flops, ffn_kind),
        ("8. evict", "evict", agg.evict_cycles, 0, GpuStageKind::NonFlop),
        (
            "9. residual_add_pre_ffn_norm",
            "residual_add_pre_ffn_norm",
            agg.residual_norm_cycles,
            res_ffn_norm_flops,
            GpuStageKind::Fp32Simt,
        ),
        (
            "10. post_ffn_residual_add",
            "ffn_residual",
            agg.ffn_residual_cycles,
            0,
            GpuStageKind::NonFlop,
        ),
        (
            "11. framework_overhead_gap",
            "",
            agg.unprofiled_cycles(),
            0,
            GpuStageKind::NonFlop,
        ),
    ];

    let has_sub = gpu_prof.is_some_and(|gp| !gp.sub_stages.is_empty());
    let io_wait_us = gpu_prof.filter(|_| has_sub).map_or(0.0, non_overlapped_external_io_us);
    let mut stage_us_list = Vec::with_capacity(stage_defs.len());
    let mut covered_us = 0.0f64;
    for &(name, parent_key, cyc, _, _) in &stage_defs {
        let us = if name == "11. framework_overhead_gap" {
            if let Some(gp) = gpu_prof.filter(|_| has_sub) {
                ((gp.total_layer_compute_us + io_wait_us) - covered_us).max(0.0)
            } else {
                cycles_to_us(cyc, cpu_freq_ghz)
            }
        } else if let Some(gp) = gpu_prof.filter(|_| has_sub) {
            let sub_sum: f64 = gp
                .sub_stages
                .iter()
                .filter(|s| s.parent_stage == parent_key)
                .map(|s| s.duration_us)
                .sum();
            let extra = if parent_key == "prefetch" { io_wait_us } else { 0.0 };
            let v = sub_sum + extra;
            covered_us += v;
            v
        } else {
            cycles_to_us(cyc, cpu_freq_ghz)
        };
        stage_us_list.push(us);
    }

    let total_us = stage_us_list.iter().sum::<f64>().max(1e-9);
    let sm_clk_mhz = roofline
        .map(|r| r.sm_clock_mhz)
        .filter(|&m| m > 0.0)
        .unwrap_or(gpu_clock_mhz)
        .max(1.0);
    let sm_hz = sm_clk_mhz * 1e6;
    let sm_count = roofline.map(|r| r.sm_count).unwrap_or(0);

    let mut out = Vec::with_capacity(stage_defs.len());
    for ((name, _, _, st_flops, kind), us) in stage_defs.into_iter().zip(stage_us_list) {
        let secs = (us * 1e-6).max(1e-12);
        let pct = (us / total_us) * 100.0;
        // GPU SM cycles elapsed during this stage (`us * MHz == cycles`).
        let sm_cycles = (us * sm_clk_mhz).round() as u64;
        let gflops_s = if st_flops > 0 && us > 0.0 {
            (st_flops as f64 / 1e9) / secs
        } else {
            0.0
        };
        let ops_per_sm_cyc = if st_flops > 0 && us > 0.0 && sm_count > 0 {
            (st_flops as f64) / (secs * sm_hz * (sm_count as f64))
        } else {
            0.0
        };
        let peak_ops_per_sm = match (roofline, kind) {
            (Some(rf), GpuStageKind::Int8Imma) => rf.int8_ops_per_sm_clk,
            (Some(rf), GpuStageKind::Int8Dp4a) => {
                if rf.cc_major == 6 && rf.cc_minor == 1 {
                    rf.int8_ops_per_sm_clk
                } else {
                    512.0
                }
            }
            (Some(rf), GpuStageKind::Fp16Hmma) => rf.fp16_ops_per_sm_clk,
            (Some(rf), GpuStageKind::Fp32Simt) => rf.fp32_ops_per_sm_clk,
            _ => 0.0,
        };
        let roofline_pct = if peak_ops_per_sm > 0.0 && ops_per_sm_cyc > 0.0 {
            (ops_per_sm_cyc / peak_ops_per_sm) * 100.0
        } else {
            0.0
        };
        out.push(StageMetric {
            stage_name: name.to_string(),
            hw_cycles: sm_cycles,
            duration_us: us,
            percentage: pct,
            stage_flops: st_flops,
            gflops_per_sec: gflops_s,
            flops_per_core_cycle: ops_per_sm_cyc,
            compute_roofline_pct: roofline_pct,
        });
    }
    out
}

/// Executed when subprocess is invoked with `--worker`
fn run_worker_mode(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let worker_start = Instant::now();
    let mut model_path = default_model_path();
    let mut tokens = 32usize;
    let mut batch_docs = 1usize;
    let mut threads = 8usize;
    let mut max_vram_mb_arg: Option<u64> = None;
    let mut max_ram_mb_arg: Option<u64> = None;
    let mut allow_shared_vram_arg = false;
    let mut stream_slots_arg: Option<usize> = None;
    let mut warmup = 1usize;
    let mut reps = 1usize;
    let mut warmup_settle_ms = 0u64;
    let mut min_window_ms = 0u64;
    let mut fixed_reps = false;
    let mut timeout_secs = 300u64;
    let mut force_full_final_layer = false;
    let mut stage_profile = false;
    let mut shader_clock = geru_rt::geru_env::gpu_shader_clock();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--tokens" if i + 1 < args.len() => {
                tokens = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --tokens '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--batch-docs" if i + 1 < args.len() => {
                batch_docs = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --batch-docs '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--max-vram-mb" if i + 1 < args.len() => {
                max_vram_mb_arg = geru_rt::geru_env::parse_memory_budget_mb_arg(
                    &args[i + 1],
                    "--max-vram-mb",
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                i += 1;
            }
            "--max-ram-mb" if i + 1 < args.len() => {
                max_ram_mb_arg = geru_rt::geru_env::parse_memory_budget_mb_arg(
                    &args[i + 1],
                    "--max-ram-mb",
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                i += 1;
            }
            "--allow-shared-vram" => {
                allow_shared_vram_arg = true;
            }
            "--stream-slots" if i + 1 < args.len() => {
                stream_slots_arg = Some(
                    args[i + 1]
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --stream-slots '{}'", args[i + 1]))?,
                );
                i += 1;
            }
            "--warmup" if i + 1 < args.len() => {
                warmup = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup '{}'", args[i + 1]))?;
                i += 1;
            }
            "--reps" | "--repetitions" if i + 1 < args.len() => {
                reps = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --reps '{}'", args[i + 1]))?
                    .max(1);
                i += 1;
            }
            "--warmup-settle-ms" if i + 1 < args.len() => {
                warmup_settle_ms = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --warmup-settle-ms '{}'", args[i + 1]))?;
                i += 1;
            }
            "--min-window-ms" if i + 1 < args.len() => {
                min_window_ms = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --min-window-ms '{}'", args[i + 1]))?;
                i += 1;
            }
            "--fixed-reps" => {
                fixed_reps = true;
            }
            "--timeout-secs" | "--timeout" if i + 1 < args.len() => {
                timeout_secs = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --timeout-secs '{}'", args[i + 1]))?;
                i += 1;
            }
            "--force-full-final-layer" => {
                force_full_final_layer = true;
            }
            "--stage-profile" => {
                stage_profile = true;
            }
            "--shader-clock" => {
                shader_clock = true;
            }
            "--device" if i + 1 < args.len() => {
                if let Ok(d) = DevicePreference::parse(&args[i + 1]) {
                    std::env::set_var("GERU_DEVICE", d.as_str());
                }
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let _watchdog_guard = if timeout_secs > 0 {
        Some(geru_rt::kernels::DeadlockWatchdog::arm_process_abort(
            Duration::from_secs(timeout_secs),
        ))
    } else {
        None
    };

    let resolved_slots = stream_slots_arg
        .or_else(geru_rt::geru_env::stream_slots)
        .unwrap_or(geru_rt::memory::DEFAULT_STREAM_SLOTS)
        .clamp(2, geru_rt::memory::MAX_STREAM_SLOTS);

    let mut device = DevicePreference::Auto;
    let mut gpu_device_arg: Option<String> = None;
    let mut strict_cuda_arg = false;
    let mut fast_per_row_arg = false;
    let mut fast_per_row_smooth_wdown_arg = false;
    let mut no_fast_per_row_arg = false;
    for wi in 0..args.len() {
        match args[wi].as_str() {
            "--device" => {
                if let Some(v) = args.get(wi + 1) {
                    if let Ok(d) = DevicePreference::parse(v) {
                        device = d;
                    }
                }
            }
            "--gpu-device" => {
                if let Some(v) = args.get(wi + 1) {
                    gpu_device_arg = Some(v.clone());
                }
            }
            "--strict-cuda" => {
                strict_cuda_arg = true;
            }
            "--fast-per-row" => {
                fast_per_row_arg = true;
            }
            "--fast-per-row-smooth-wdown" => {
                fast_per_row_arg = true;
                fast_per_row_smooth_wdown_arg = true;
            }
            "--no-fast-per-row" => {
                no_fast_per_row_arg = true;
            }
            "--verbose" => {
                std::env::set_var("GERU_GPU_VERBOSE", "1");
            }
            _ => {}
        }
    }

    if no_fast_per_row_arg && (fast_per_row_arg || fast_per_row_smooth_wdown_arg) {
        eprintln!(
            "[ERROR] Flag conflict: --no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown."
        );
        std::process::exit(3);
    }

    let config = EngineConfig {
        num_threads: threads,
        max_vram_mb: max_vram_mb_arg,
        max_ram_mb: max_ram_mb_arg,
        allow_shared_vram: allow_shared_vram_arg,
        stream_slots: Some(resolved_slots),
        mrl_dim: None,
        device,
        gpu_device: gpu_device_arg.clone(),
        strict_cuda: strict_cuda_arg,
        fast_per_row: fast_per_row_arg,
        fast_per_row_smooth_wdown: fast_per_row_smooth_wdown_arg,
        no_fast_per_row: no_fast_per_row_arg,
        ..Default::default()
    };

    // Phase 1 (open): Open engine and record cold_open_ms + ram_after_open_mib
    let open_start = Instant::now();
    let mut engine = match GeruEngine::open(&model_path, config) {
        Ok(e) => e,
        Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
            eprintln!("[ERROR] {}", msg);
            std::process::exit(3);
        }
        Err(e) => return Err(e.into()),
    };
    let cold_open_ms = open_start.elapsed().as_secs_f64() * 1000.0;
    let ram_after_open_mib = get_self_memory_snapshot().working_set_mb;
    let cpu_freq_ghz = estimate_cpu_freq_ghz();
    let power_status = query_power_status();

    // Synthesize deterministic token sequence (B=1) or packed multi-doc batch (B>1)
    let (token_ids, batch_doc_texts, batch_doc_seqs, actual_tokens) = if batch_docs > 1 {
        let (texts, seqs) = build_packed_batch_corpus(&engine.tokenizer, tokens, batch_docs);
        let total_seq_toks: usize = seqs.iter().map(|s| s.len()).sum();
        if total_seq_toks != tokens {
            return Err(format!(
                "packed batch token alignment violation: advertised {} total tokens across {} docs but encoded {} tokens",
                tokens, batch_docs, total_seq_toks
            )
            .into());
        }
        (Vec::new(), texts, seqs, total_seq_toks)
    } else {
        let vocab_len = engine.tokenizer.id_to_token.len().max(1000);
        let token_ids: Vec<u32> = (0..tokens)
            .map(|idx| ((idx * 17 + 101) % vocab_len) as u32)
            .collect();
        if token_ids.len() != tokens {
            return Err(format!(
                "token alignment violation: advertised {} but synthesized {} tokens",
                tokens,
                token_ids.len()
            )
            .into());
        }
        (token_ids, Vec::new(), Vec::new(), tokens)
    };
    let batch_doc_refs: Vec<&str> = batch_doc_texts.iter().map(|s| s.as_str()).collect();
    let _ = &batch_doc_seqs;

    // Phase 2 (warmup): Run W untimed warmup passes (capturing the 1st pass latency for TTFE)
    let mut first_warmup_ms = 0.0f64;
    let mut settle_median_ms = 0.0f64;
    let warmup_start = Instant::now();
    if warmup == 1 {
        let w0 = Instant::now();
        if batch_docs > 1 {
            let _ = engine.embed_batch(&batch_doc_refs)?;
        } else {
            let _ = engine.embed_tokens(&token_ids, force_full_final_layer)?;
        }
        let lat = w0.elapsed().as_secs_f64() * 1000.0;
        first_warmup_ms = lat;
        settle_median_ms = lat;
    } else if warmup >= 2 {
        let w0 = Instant::now();
        if batch_docs > 1 {
            let _ = engine.embed_batch(&batch_doc_refs)?;
        } else {
            let _ = engine.embed_tokens(&token_ids, force_full_final_layer)?;
        }
        let first_lat = w0.elapsed().as_secs_f64() * 1000.0;
        first_warmup_ms = first_lat;

        let settle_start = Instant::now();
        let settle_dur = Duration::from_millis(warmup_settle_ms);
        let mut extra_calls = 0usize;
        let mut settle_lats: Vec<f64> = Vec::new();
        while extra_calls < warmup - 1
            || (warmup_settle_ms > 0 && settle_start.elapsed() < settle_dur && extra_calls < 199)
        {
            let t0 = Instant::now();
            if batch_docs > 1 {
                let _ = engine.embed_batch(&batch_doc_refs)?;
            } else {
                let _ = engine.embed_tokens(&token_ids, force_full_final_layer)?;
            }
            settle_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            extra_calls += 1;
        }
        if !settle_lats.is_empty() {
            settle_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            settle_median_ms = compute_median_sorted(&settle_lats);
        } else {
            settle_median_ms = first_lat;
        }
    }
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;
    let n_measured = compute_adaptive_n_measured(
        reps,
        warmup,
        min_window_ms,
        fixed_reps,
        settle_median_ms,
    );

    // Sample pre-window core clock right before entering the timed loop (outside timed window).
    let is_gpu_backend = matches!(engine.active_backend(), "CUDA" | "Vulkan");
    let active_uuid = engine.gpu_device_info().and_then(|d| d.device_uuid);
    let worker_nvml = if is_gpu_backend {
        geru_rt::gpu::nvml_monitor_for_selector(gpu_device_arg.as_deref(), active_uuid)
    } else {
        None
    };
    let cpu_pre_clock_mhz = if warmup > 0 {
        measure_instant_core_clock_mhz(cpu_freq_ghz)
    } else {
        measure_effective_core_clock_mhz(cpu_freq_ghz)
    };
    let pre_clock_mhz = if is_gpu_backend {
        worker_nvml
            .as_ref()
            .and_then(|n| n.query_sm_clock_mhz())
            .map(u64::from)
            .unwrap_or(cpu_pre_clock_mhz)
    } else {
        cpu_pre_clock_mhz
    };

    // Phase 3 (timed): Record TIMED_WINDOW_START_MS, run R back-to-back timed passes, record TIMED_WINDOW_END_MS
    let timed_window_start_ms = worker_start.elapsed().as_millis() as u64;
    println!("TIMED_WINDOW_START_MS:{}", timed_window_start_ms);

    let mut rep_latencies_ms = Vec::with_capacity(n_measured);
    let mut first_embedding_batch: Option<Vec<Vec<f32>>> = None;
    let mut sanity_finite = true;
    let mut sanity_l2_norm = 0.0f32;
    let mut sanity_self_consistent = true;
    let mut last_engine_flops = geru_rt::engine::FlopCounter::default();
    let mut gpu_post_clock_mhz = 0u64;
    let mut gpu_post_nvml: Option<NvmlTelemetrySnapshot> = None;

    for rep_idx in 1..=n_measured {
        let start = Instant::now();
        let (batch_embs, engine_flops) = if batch_docs > 1 {
            engine.embed_batch(&batch_doc_refs)?
        } else {
            let (emb, f) = engine.embed_tokens(&token_ids, force_full_final_layer)?;
            (vec![emb], f)
        };
        let elapsed = start.elapsed();
        let lat_ms = elapsed.as_secs_f64() * 1000.0;
        rep_latencies_ms.push(lat_ms);

        println!(
            "REP_LATENCY_MS:{}:{:.4}:{}",
            rep_idx,
            lat_ms,
            engine_flops.total_flops()
        );

        let mut vecs = Vec::with_capacity(batch_embs.len());
        let mut l2_sum = 0.0f32;
        for emb in batch_embs {
            if !emb.fp32.iter().all(|v| v.is_finite()) {
                sanity_finite = false;
            }
            let l2: f32 = emb.fp32.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if (l2 - 1.0).abs() > 1e-3 {
                sanity_l2_norm = l2;
            }
            l2_sum += l2;
            vecs.push(emb.fp32);
        }
        if (sanity_l2_norm - 1.0).abs() <= 1e-3 || sanity_l2_norm == 0.0 {
            sanity_l2_norm = l2_sum / (vecs.len().max(1) as f32);
        }
        if let Some(ref first) = first_embedding_batch {
            if first != &vecs {
                sanity_self_consistent = false;
            }
        } else {
            first_embedding_batch = Some(vecs);
        }

        last_engine_flops = engine_flops;
    }

    if is_gpu_backend {
        if let Some(ref nv) = worker_nvml {
            let snap = nv.query_telemetry_snapshot();
            if let Some(clk) = snap.sm_clock_mhz {
                gpu_post_clock_mhz = u64::from(clk);
            }
            gpu_post_nvml = Some(snap);
        }
    }

    let timed_window_end_ms = worker_start.elapsed().as_millis() as u64;
    println!("TIMED_WINDOW_END_MS:{}", timed_window_end_ms);

    let first_embed_ms = if warmup > 0 {
        first_warmup_ms
    } else {
        rep_latencies_ms.first().copied().unwrap_or(0.0)
    };
    let ttfe_ms = cold_open_ms + first_embed_ms;

    // Sample post-window core clock (~90 us) before cores cool down from the timed loop.
    let cpu_post_clock_mhz = measure_instant_core_clock_mhz(cpu_freq_ghz);
    let post_clock_mhz = if is_gpu_backend && gpu_post_clock_mhz > 0 {
        gpu_post_clock_mhz
    } else if is_gpu_backend {
        worker_nvml
            .as_ref()
            .and_then(|n| n.query_sm_clock_mhz())
            .map(u64::from)
            .unwrap_or(cpu_post_clock_mhz)
    } else {
        cpu_post_clock_mhz
    };

    let self_snap = get_self_memory_snapshot();
    let worker_self_peak_ram_mib = self_snap.peak_working_set_mb.max(self_snap.working_set_mb);

    if !sanity_finite {
        return Err("Sanity check failed: embedding contains NaN or Inf".into());
    }
    if (sanity_l2_norm - 1.0).abs() > 1e-3 {
        return Err(format!(
            "Sanity check failed: embedding L2 norm {:.6} outside 1.0 ± 1e-3",
            sanity_l2_norm
        )
        .into());
    }
    if !sanity_self_consistent {
        return Err("Sanity check failed: non-deterministic embedding across repetitions".into());
    }

    // Optional untimed stage-attribution & pool balance pass outside `[timed_window_start_ms, timed_window_end_ms]`
    // (`--mode profile`, `--stage-profile`, or `--deterministic`) so `rep_latencies_ms` stays 100% unpolluted.
    let mut stage_metrics = Vec::new();
    let (deep_profile, gpu_detailed_profile, diagnostics) = if stage_profile && reps >= 1 && batch_docs == 1 {
        engine.reset_deep_profiler();
        let (profiles, mut gpu_prof) = if is_gpu_backend {
            // Pass 1: clean unclocked pass so sub-stages, graph-vs-ungraphed delta, and roofline are unpolluted.
            engine.set_gpu_shader_clock(false);
            let (_, _, base_profiles) =
                engine.embed_tokens_with_profile(&token_ids, force_full_final_layer)?;
            let mut base_gp = engine.gpu_detailed_profile().cloned();
            if shader_clock {
                // Pass 2: %clock64 stall counters + `_clk` module ISA stats, merged onto Pass 1's clean profile.
                engine.set_gpu_shader_clock(true);
                let _ = engine.embed_tokens_with_profile(&token_ids, force_full_final_layer)?;
                engine.set_gpu_shader_clock(false);
                if let (Some(ref mut gp), Some(clk_gp)) =
                    (base_gp.as_mut(), engine.gpu_detailed_profile())
                {
                    gp.shader_clock_breakdown = clk_gp.shader_clock_breakdown.clone();
                    gp.shader_clock_note = clk_gp.shader_clock_note.clone();
                    if !clk_gp.clk_isa_stats.is_empty() {
                        gp.merge_clk_isa_stats(clk_gp.clk_isa_stats.clone());
                    }
                }
            }
            (base_profiles, base_gp)
        } else {
            if shader_clock {
                engine.set_gpu_shader_clock(true);
            }
            let (_, _, profiles) =
                engine.embed_tokens_with_profile(&token_ids, force_full_final_layer)?;
            if shader_clock {
                engine.set_gpu_shader_clock(false);
            }
            (profiles, engine.gpu_detailed_profile().cloned())
        };
        if let Some(ref mut gp) = gpu_prof {
            if gp.nvml_telemetry.is_none() {
                gp.nvml_telemetry = gpu_post_nvml.clone();
            }
            eprintln!("{}", gp.format_ascii());
        }
        if self_snap.private_commit_mb > 0.0 {
            eprintln!(
                "Profiler-Only Host Virtual Commit: Private Commit = {:.2} MiB | Peak Working Set = {:.2} MiB",
                self_snap.private_commit_mb, worker_self_peak_ram_mib
            );
        }
        let deep_report = engine.generate_deep_profile_report(cpu_freq_ghz);
        let has_cpu_pool_activity = !is_gpu_backend
            || deep_report.total_tasks > 0
            || deep_report.total_active_compute_cycles > 0
            || deep_report.disjoint_overlap.is_some();
        let (deep_report_opt, diags) = if has_cpu_pool_activity {
            let diags =
                deep_report.diagnose(threads, cpu_pre_clock_mhz, cpu_post_clock_mhz, Some(&power_status));
            eprintln!("{}", deep_report.format_ascii());
            (Some(deep_report), diags)
        } else {
            (None, Vec::new())
        };

        let agg = LayerCycleProfile::aggregate(&profiles);
        if is_gpu_backend {
            let dev_info = engine.gpu_device_info();
            let eff_gpu_clock_mhz = gpu_prof
                .as_ref()
                .and_then(|gp| gp.roofline.as_ref().map(|rf| rf.sm_clock_mhz))
                .filter(|&m| m > 0.0)
                .or_else(|| (post_clock_mhz > 0).then_some(post_clock_mhz as f64))
                .or_else(|| dev_info.and_then(|d| (d.sm_clock_khz > 0).then_some(d.sm_clock_khz as f64 / 1000.0)))
                .unwrap_or(1500.0);
            let fallback_rf = gpu_prof
                .as_ref()
                .and_then(|gp| gp.roofline.clone())
                .or_else(|| {
                    dev_info.and_then(|d| {
                        GpuRooflineSpec::from_hw(
                            d.cc_major,
                            d.cc_minor,
                            d.sm_count,
                            eff_gpu_clock_mhz,
                            d.mem_clock_khz,
                            d.mem_bus_width_bits,
                            Some(&d.name),
                        )
                    })
                });
            stage_metrics = compute_gpu_stage_metrics(
                &agg,
                &last_engine_flops,
                gpu_prof.as_ref(),
                fallback_rf.as_ref(),
                eff_gpu_clock_mhz,
                cpu_freq_ghz,
            );
        } else {
            let total_profiled_cycles = agg.total_cycles.max(agg.sum_profiled_cycles()).max(1);
            let pre_attn_norm_flops = last_engine_flops.rmsnorm_flops * 4 / 9;
            let res_ffn_norm_flops = last_engine_flops
                .rmsnorm_flops
                .saturating_sub(pre_attn_norm_flops);

            // (stage_name, hw_cycles, stage_flops, peak_ops_per_core_cycle)
            // Zen 4 / AVX-512 theoretical per-core roofline:
            // - INT8 VNNI (`vpdpbusd` 2 ports x 16 int32 dot4 = 64 MACs = 128 ops/cycle/core)
            // - FP32 FMA (`vfmadd231ps` 2 ports x 16 fp32 = 32 FLOPs/cycle/core)
            let stage_defs: [(&str, u64, u64, f64); 11] = [
                ("1. prefetch", agg.prefetch_cycles, 0, 0.0),
                ("2. attn_norm", agg.attn_norm_cycles, pre_attn_norm_flops, 32.0),
                ("3. qkv", agg.qkv_cycles, last_engine_flops.qkv_flops, 128.0),
                ("4. rope", agg.rope_cycles, last_engine_flops.rope_flops, 32.0),
                ("5. gqa_attention", agg.gqa_cycles, last_engine_flops.gqa_flops, 32.0),
                ("6. attn_out", agg.attn_out_cycles, last_engine_flops.attn_out_flops, 128.0),
                ("7. swiglu_ffn", agg.ffn_cycles, last_engine_flops.ffn_flops, 128.0),
                ("8. evict", agg.evict_cycles, 0, 0.0),
                ("9. residual_add_pre_ffn_norm", agg.residual_norm_cycles, res_ffn_norm_flops, 32.0),
                ("10. post_ffn_residual_add", agg.ffn_residual_cycles, 0, 0.0),
                ("11. framework_overhead_gap", agg.unprofiled_cycles(), 0, 0.0),
            ];

            let eff_core_hz = (cpu_post_clock_mhz.max(cpu_pre_clock_mhz).max(1) as f64) * 1e6;
            let eff_threads = threads.max(1) as f64;
            for (name, cycles, st_flops, peak_per_cyc) in stage_defs {
                let us = cycles_to_us(cycles, cpu_freq_ghz);
                let secs = (us * 1e-6).max(1e-12);
                let pct = (cycles as f64 / total_profiled_cycles as f64) * 100.0;
                let gflops_s = if st_flops > 0 && cycles > 0 {
                    (st_flops as f64 / 1e9) / secs
                } else {
                    0.0
                };
                let flops_per_cyc = if st_flops > 0 && cycles > 0 {
                    (st_flops as f64) / (secs * eff_core_hz * eff_threads)
                } else {
                    0.0
                };
                let roofline_pct = if peak_per_cyc > 0.0 && flops_per_cyc > 0.0 {
                    ((flops_per_cyc / peak_per_cyc) * 100.0).min(100.0)
                } else {
                    0.0
                };
                stage_metrics.push(StageMetric {
                    stage_name: name.to_string(),
                    hw_cycles: cycles,
                    duration_us: us,
                    percentage: pct,
                    stage_flops: st_flops,
                    gflops_per_sec: gflops_s,
                    flops_per_core_cycle: flops_per_cyc,
                    compute_roofline_pct: roofline_pct,
                });
            }
        }
        (deep_report_opt, gpu_prof, diags)
    } else {
        (None, None, Vec::new())
    };

    let mean_latency_ms =
        rep_latencies_ms.iter().sum::<f64>() / (rep_latencies_ms.len().max(1) as f64);
    let throughput = (actual_tokens as f64 / (mean_latency_ms / 1000.0).max(1e-9)).max(0.0);
    let backend = engine.active_backend().to_string();
    let gpu_dev_info = engine.gpu_device_info();
    let gpu_device = gpu_dev_info.map(|d| d.name.clone());
    let sm_count = gpu_dev_info
        .map(|d| d.sm_count)
        .filter(|&c| c > 0)
        .or_else(|| {
            gpu_detailed_profile
                .as_ref()
                .and_then(|gp| gp.roofline.as_ref().map(|rf| rf.sm_count))
        })
        .unwrap_or(0);
    let nvml_telemetry = gpu_post_nvml.or_else(|| {
        gpu_detailed_profile
            .as_ref()
            .and_then(|gp| gp.nvml_telemetry.clone())
    });
    let gpu_mem_stats = engine.gpu_memory_stats();
    let peak_vram_mib = gpu_mem_stats.as_ref().map_or(0.0, |s| s.peak_vram_mib);
    let allocated_vram_mib = gpu_mem_stats
        .as_ref()
        .map_or(0.0, |s| s.allocated_vram_bytes as f64 / (1024.0 * 1024.0));

    let payload = WorkerOutputPayload {
        actual_tokens,
        max_vram_mb: max_vram_mb_arg,
        max_ram_mb: max_ram_mb_arg,
        warmup,
        reps: n_measured,
        cold_open_ms,
        ram_after_open_mib,
        warmup_ms,
        first_embed_ms,
        ttfe_ms,
        timed_window_start_ms,
        timed_window_end_ms,
        rep_latencies_ms,
        latency_ms: mean_latency_ms,
        throughput_tok_s: throughput,
        worker_self_peak_ram_mib,
        sanity_finite,
        sanity_l2_norm,
        sanity_self_consistent,
        pre_clock_mhz,
        post_clock_mhz,
        power_status,
        stage_metrics,
        engine_flops: StageFlopsSnapshot {
            rmsnorm_flops: last_engine_flops.rmsnorm_flops,
            qkv_flops: last_engine_flops.qkv_flops,
            rope_flops: last_engine_flops.rope_flops,
            gqa_flops: last_engine_flops.gqa_flops,
            attn_out_flops: last_engine_flops.attn_out_flops,
            ffn_flops: last_engine_flops.ffn_flops,
            output_norm_flops: last_engine_flops.output_norm_flops,
        },
        deep_profile,
        gpu_detailed_profile,
        diagnostics,
        backend,
        gpu_device,
        sm_count,
        peak_vram_mib,
        allocated_vram_mib,
        nvml_telemetry,
        private_commit_mib: self_snap.private_commit_mb,
    };

    println!("WORKER_JSON:{}", serde_json::to_string(&payload)?);
    std::io::stdout().flush()?;

    Ok(())
}

struct PromptsJsonlConfig {
    prompts_path: PathBuf,
    model_path: PathBuf,
    threads: usize,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    allow_shared_vram: bool,
    stream_slots: usize,
    device: DevicePreference,
    gpu_device: Option<String>,
    strict_cuda: bool,
    fast_per_row: bool,
    fast_per_row_smooth_wdown: bool,
    no_fast_per_row: bool,
    warmup: usize,
    reps: usize,
    warmup_settle_ms: u64,
    min_window_ms: u64,
    fixed_reps: bool,
    ready_sentinel: bool,
    out_f32_path: Option<PathBuf>,
    timeout_secs: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
struct PromptsJsonlOutput {
    n_measured: usize,
    warmup_calls: usize,
    mean_ms: f64,
    std_ms: Option<f64>,
    p50_ms: f64,
    min_ms: f64,
    max_ms: f64,
    cv_pct: f64,
    cold_open_ms: f64,
    first_embed_ms: f64,
    ttfe_ms: f64,
    peak_ram_mib: f64,
    peak_vram_mib: f64,
    allocated_vram_mib: f64,
    memory_mode: String,
    backend: String,
    gpu_device: Option<String>,
    first_vector_norm: f32,
    non_finite_count: usize,
    samples_ms: Vec<f64>,
}

fn parse_prompts_jsonl_str(raw: &str) -> Result<Vec<String>, String> {
    let stripped = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut prompts = Vec::new();
    for (line_idx, line) in stripped.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON on line {}: {}", line_idx + 1, e))?;
        match val {
            serde_json::Value::String(s) => prompts.push(s),
            serde_json::Value::Object(mut obj) => {
                let text = obj
                    .remove("text")
                    .and_then(|v| match v {
                        serde_json::Value::String(s) => Some(s),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        format!(
                            "JSON object on line {} missing string field \"text\"",
                            line_idx + 1
                        )
                    })?;
                prompts.push(text);
            }
            _ => {
                return Err(format!(
                    "line {} must be a JSON string or {{\"text\": \"...\"}} object",
                    line_idx + 1
                ));
            }
        }
    }
    if prompts.is_empty() {
        return Err("prompts JSONL contains no non-empty prompt lines".to_string());
    }
    Ok(prompts)
}

fn compute_adaptive_n_measured(
    reps: usize,
    warmup: usize,
    min_window_ms: u64,
    fixed_reps: bool,
    warmup_lat_ms: f64,
) -> usize {
    let base = reps.max(1);
    if min_window_ms > 0 && warmup >= 2 && !fixed_reps && warmup_lat_ms > 0.0 {
        let target = ((min_window_ms as f64) / warmup_lat_ms)
            .ceil()
            .clamp(1.0, 200.0) as usize;
        base.max(target)
    } else {
        base
    }
}

fn compute_median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn compute_e2e_stats(samples_ms: &[f64]) -> (f64, Option<f64>, f64, f64, f64, f64) {
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min_ms = *sorted.first().unwrap_or(&0.0);
    let max_ms = *sorted.last().unwrap_or(&0.0);
    let n = sorted.len();
    let p50_ms = compute_median_sorted(&sorted);
    let (mean_ms, std_val) = compute_mean_std(samples_ms);
    let std_ms = if n >= 2 { Some(std_val) } else { None };
    let cv_pct = match std_ms {
        Some(s) if mean_ms > 0.0 => (s / mean_ms) * 100.0,
        _ => 0.0,
    };
    (mean_ms, std_ms, p50_ms, min_ms, max_ms, cv_pct)
}

fn run_prompts_jsonl_mode(cfg: PromptsJsonlConfig) -> Result<(), Box<dyn std::error::Error>> {
    let _watchdog_guard = if cfg.timeout_secs > 0 {
        Some(geru_rt::kernels::DeadlockWatchdog::arm_process_abort(
            Duration::from_secs(cfg.timeout_secs),
        ))
    } else {
        None
    };

    let raw_jsonl = std::fs::read_to_string(&cfg.prompts_path).map_err(|e| {
        format!(
            "failed to read prompts JSONL {}: {}",
            cfg.prompts_path.display(),
            e
        )
    })?;
    let prompts = parse_prompts_jsonl_str(&raw_jsonl)
        .map_err(|e| format!("{}: {}", cfg.prompts_path.display(), e))?;
    let min_required = cfg.reps.max(1);
    if prompts.len() < min_required {
        return Err(format!(
            "insufficient unique prompts in {}: need at least {} for --reps {}, found {}",
            cfg.prompts_path.display(),
            min_required,
            cfg.reps,
            prompts.len()
        )
        .into());
    }

    let engine_cfg = EngineConfig {
        num_threads: cfg.threads,
        max_vram_mb: cfg.max_vram_mb,
        max_ram_mb: cfg.max_ram_mb,
        allow_shared_vram: cfg.allow_shared_vram,
        stream_slots: Some(cfg.stream_slots),
        mrl_dim: None,
        device: cfg.device,
        gpu_device: cfg.gpu_device.clone(),
        strict_cuda: cfg.strict_cuda,
        fast_per_row: cfg.fast_per_row,
        fast_per_row_smooth_wdown: cfg.fast_per_row_smooth_wdown,
        no_fast_per_row: cfg.no_fast_per_row,
        ..Default::default()
    };

    let open_start = Instant::now();
    let mut engine = match GeruEngine::open(&cfg.model_path, engine_cfg) {
        Ok(e) => e,
        Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
            eprintln!("[ERROR] {}", msg);
            std::process::exit(3);
        }
        Err(e) => return Err(e.into()),
    };
    let cold_open_ms = open_start.elapsed().as_secs_f64() * 1000.0;

    let mut first_warmup_ms: Option<f64> = None;
    let mut warmup_lat_ms = 0.0f64;
    let warmup_calls = if cfg.warmup == 0 {
        0
    } else if cfg.warmup == 1 {
        let w0 = Instant::now();
        let _ = engine.embed(&prompts[0])?;
        let lat = w0.elapsed().as_secs_f64() * 1000.0;
        first_warmup_ms = Some(lat);
        warmup_lat_ms = lat;
        1
    } else {
        let w0 = Instant::now();
        let _ = engine.embed(&prompts[0])?;
        let first_lat = w0.elapsed().as_secs_f64() * 1000.0;
        first_warmup_ms = Some(first_lat);

        let settle_start = Instant::now();
        let settle_dur = Duration::from_millis(cfg.warmup_settle_ms);
        let mut extra_calls = 0usize;
        let mut settle_lats: Vec<f64> = Vec::new();
        while extra_calls < cfg.warmup - 1
            || (settle_start.elapsed() < settle_dur && extra_calls < 199)
        {
            let prompt_idx = (1 + extra_calls) % prompts.len();
            let t0 = Instant::now();
            let _ = engine.embed(&prompts[prompt_idx])?;
            settle_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            extra_calls += 1;
        }
        warmup_lat_ms = if settle_lats.is_empty() {
            first_lat
        } else {
            settle_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            compute_median_sorted(&settle_lats)
        };
        1 + extra_calls
    };

    let n_measured = compute_adaptive_n_measured(
        cfg.reps,
        cfg.warmup,
        cfg.min_window_ms,
        cfg.fixed_reps,
        warmup_lat_ms,
    );
    if prompts.len() < n_measured {
        return Err(format!(
            "insufficient unique prompts in {}: need {} for measured run (warmup_lat_ms={:.3}, min_window_ms={}), found {}; pass --fixed-reps or add more prompts",
            cfg.prompts_path.display(),
            n_measured,
            warmup_lat_ms,
            cfg.min_window_ms,
            prompts.len()
        )
        .into());
    }

    let mut samples_ms = Vec::with_capacity(n_measured);
    let mut non_finite_count = 0usize;
    let mut first_vector_norm = 0.0f32;

    println!("MEASURED_WINDOW_START");
    std::io::stdout().flush()?;

    for k in 0..n_measured {
        let prompt = &prompts[(warmup_calls + k) % prompts.len()];
        let t0 = Instant::now();
        let (emb, _) = engine.embed(prompt)?;
        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples_ms.push(lat_ms);

        let call_non_finite = emb.fp32.iter().filter(|v| !v.is_finite()).count();
        non_finite_count += call_non_finite;

        if k == 0 {
            if emb.fp32.is_empty() {
                return Err("First measured embedding is empty".into());
            }
            if call_non_finite > 0 {
                return Err(format!(
                    "First measured embedding contains {} non-finite element(s)",
                    call_non_finite
                )
                .into());
            }
            let l2_norm = emb.fp32.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if !l2_norm.is_finite() || (l2_norm - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "First measured embedding L2 norm {:.6} outside 1.0 +/- 1e-3",
                    l2_norm
                )
                .into());
            }
            first_vector_norm = l2_norm;

            if cfg.ready_sentinel {
                let serialized = serde_json::to_string(&emb.fp32)?;
                println!("FIRST_VECTOR_JSON:{}", serialized);
                println!("FIRST_VECTOR_READY");
                std::io::stdout().flush()?;
            }

            if let Some(ref out_path) = cfg.out_f32_path {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                let mut f = std::fs::File::create(out_path)?;
                let mut bytes = Vec::with_capacity(emb.fp32.len() * 4);
                for &val in &emb.fp32 {
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
                f.write_all(&bytes)?;
                f.flush()?;
                f.sync_all()?;
            }
        }
    }

    println!("MEASURED_WINDOW_END");
    std::io::stdout().flush()?;

    let first_embed_ms = first_warmup_ms.unwrap_or_else(|| samples_ms.first().copied().unwrap_or(0.0));
    let ttfe_ms = cold_open_ms + first_embed_ms;

    let is_gpu_backend = matches!(engine.active_backend(), "CUDA" | "Vulkan");
    let gpu_dev_info = engine.gpu_device_info().cloned();
    let active_uuid = gpu_dev_info.as_ref().and_then(|d| d.device_uuid);
    let adapter_luid = gpu_dev_info.as_ref().and_then(|d| d.adapter_luid);
    let gpu_mem_stats = engine.gpu_memory_stats();
    let allocated_vram_mib = gpu_mem_stats
        .as_ref()
        .map_or(0.0, |s| s.allocated_vram_bytes as f64 / (1024.0 * 1024.0));
    let mut peak_vram_mib = gpu_mem_stats.as_ref().map_or(0.0, |s| s.peak_vram_mib);
    if is_gpu_backend {
        let nvml =
            geru_rt::gpu::nvml_monitor_for_selector(cfg.gpu_device.as_deref(), active_uuid);
        let mut proc_vram = geru_rt::telemetry::ProcessVramTracker::for_self_luid(adapter_luid);
        if let Some(used_bytes) = proc_vram.sample_bytes_with_nvml(nvml.as_ref()) {
            let sampled_mib = used_bytes as f64 / (1024.0 * 1024.0);
            peak_vram_mib = peak_vram_mib.max(sampled_mib);
        }
    }

    let memory_mode = if let Some(ref s) = gpu_mem_stats {
        if s.is_resident {
            "RESIDENT".to_string()
        } else {
            "STREAMING".to_string()
        }
    } else if let Some(plan) = engine.cpu_residency_plan() {
        if plan.is_full_resident {
            "RESIDENT".to_string()
        } else {
            "STREAMING".to_string()
        }
    } else {
        "RESIDENT".to_string()
    };

    let self_snap = get_self_memory_snapshot();
    let peak_ram_mib = self_snap.peak_working_set_mb.max(self_snap.working_set_mb);
    let backend = engine.active_backend().to_string();
    let gpu_device = gpu_dev_info.map(|d| d.name);

    let (mean_ms, std_ms, p50_ms, min_ms, max_ms, cv_pct) = compute_e2e_stats(&samples_ms);
    let payload = PromptsJsonlOutput {
        n_measured,
        warmup_calls,
        mean_ms,
        std_ms,
        p50_ms,
        min_ms,
        max_ms,
        cv_pct,
        cold_open_ms,
        first_embed_ms,
        ttfe_ms,
        peak_ram_mib,
        peak_vram_mib,
        allocated_vram_mib,
        memory_mode,
        backend,
        gpu_device,
        first_vector_norm,
        non_finite_count,
        samples_ms,
    };

    println!("GERU_E2E_JSON:{}", serde_json::to_string(&payload)?);
    std::io::stdout().flush()?;

    // Keep the engine alive until both FIRST_VECTOR_READY and GERU_E2E_JSON have been flushed.
    drop(engine);

    Ok(())
}

fn fmt_mean_sd_reps(mean: f64, sd: f64, reps: usize) -> String {
    if reps < 2 {
        format!("{:.2} ± N/A", mean)
    } else {
        format!("{:.2} ± {:.2}", mean, sd)
    }
}

fn host_cpu_roofline_label() -> &'static str {
    let tier = geru_rt::doctor::detect_cpu_isa_tier();
    if tier.contains("AVX-512") {
        "AVX-512 Roofline (%)"
    } else if tier.contains("AVX2") {
        "AVX2 Roofline (%)"
    } else if tier.contains("NEON") {
        "NEON Roofline (%)"
    } else {
        "CPU Roofline (%)"
    }
}

fn generate_markdown_report(report: &FullBenchmarkReport) -> String {
    let mut md = String::new();

    let model_name = Path::new(report.model_path.as_str())
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "target model".to_string());

    md.push_str(&format!(
        "# Local Developer Benchmark & Profiler Report: {}\n\n",
        model_name
    ));
    md.push_str(&format!("**Timestamp:** `{}`  \n", report.timestamp));
    md.push_str(&format!("**GERu Version:** `{}`  \n", report.geru_version));
    md.push_str(&format!(
        "**Mode:** `{}` (`{}`)  \n",
        report.mode, report.benchmark_mode
    ));
    if report.gpu_v1 {
        md.push_str("**Protocol:** `GPU Benchmark v1` (Headline: `Peak Host RAM`, `Engine Alloc VRAM`, `Process Peak VRAM`, `IsoClk`; `Private Commit` profiler-only)  \n");
    }
    if report.mode == "cold" || report.evict_os_cache {
        md.push_str(&format!(
            "**OS Page-Cache Regime:** `{}`  \n",
            if report.evict_os_cache {
                "Evicted per cold spawn (unbuffered purge)"
            } else {
                "Warm OS cache control (--no-evict-os-cache)"
            }
        ));
    }
    if let Some(ref st) = report.study {
        md.push_str(&format!("**Ablation Study:** `{}`  \n", st));
    }
    md.push_str(&format!("**Quantization Track:** `{}`  \n", report.quant_track));
    md.push_str(&format!(
        "**Hardware:** `{}` @ `{:.3} GHz` Invariant TSC (Startup Core Clock: `{} MHz`)  \n",
        report.cpu_name, report.cpu_freq_ghz, report.startup_core_clock_mhz
    ));
    md.push_str(&format!(
        "**Power Source:** `{}`  \n",
        report.power_status.summary_label()
    ));
    md.push_str(&format!(
        "**Target Model:** `{}` ({:.2} MiB / {:.2} GiB, {} Layers, Dim {})  \n",
        report.model_path,
        report.model_size_mib,
        report.model_size_mib / 1024.0,
        report.total_layers,
        report.embedding_dim
    ));
    if let Some(ref lmp) = report.llama_model_path {
        md.push_str(&format!("**llama.cpp Reference GGUF:** `{}`  \n", lmp));
    }
    md.push('\n');

    if report.power_status.is_on_battery() || report.power_status.battery_saver {
        md.push_str(&format!(
            "> [!WARNING]\n> **Power Throttling Active (`{}`):** Raw `tok/s` and `GFLOP/s` reflect reduced CPU boost/TDP clocks. Compare **`FLOP/cyc/core`** for clock-invariant microarchitectural verification.\n\n",
            report.power_status.summary_label()
        ));
    }

    md.push_str("## 1. Executive Summary & Verification\n\n");
    if let Some(ref v) = report.verification {
        md.push_str(&format!(
            "- **Cross-Runtime Cosine Similarity (vs. `llama.cpp`):** `{:.8}`\n",
            v.cosine_similarity
        ));
        md.push_str(&format!(
            "- **Euclidean L2 Distance:** `{:.8}`\n",
            v.euclidean_distance
        ));
    }
    let all_cells_aligned = report
        .matrix_results
        .iter()
        .all(|r| r.actual_tokens == r.tokens);
    let all_sanity_ok = report
        .matrix_results
        .iter()
        .all(|r| r.sanity_finite && r.sanity_self_consistent && (r.sanity_l2_norm - 1.0).abs() <= 1e-3);
    md.push_str(&format!(
        "- **Token Alignment:** `{}`\n",
        if all_cells_aligned { "matched" } else { "mismatch" }
    ));
    md.push_str(&format!(
        "- **Embedding Sanity (Finite, L2 Norm = 1.0 +/- 1e-3, Deterministic):** `{}`\n\n",
        if all_sanity_ok { "ok" } else { "failed" }
    ));

    if report.mode == "cold" {
        md.push_str("## 2. True Cold-Start TTFE Matrix & OS Cache Purge Metrics\n\n");
        md.push_str("| Tokens | Threads | Engine | Spawns | Cache Evicted | Cold Open ± σ (ms) | First Embed ± σ (ms) | TTFE ± σ (ms) | Peak RAM (MiB) | Peak VRAM (MiB) | Alloc VRAM (MiB) | Core Clock (MHz) |\n");
        md.push_str("|:---:|:---:|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for r in &report.matrix_results {
            let clock_cell = if r.pre_clock_mhz > 0 && r.post_clock_mhz > 0 && r.pre_clock_mhz != r.post_clock_mhz {
                format!("{}→{}", r.pre_clock_mhz, r.post_clock_mhz)
            } else {
                format!("{}", r.clock_mhz)
            };
            let pvram_cell = if r.peak_vram_mib > 0.0 { format!("{:.2}", r.peak_vram_mib) } else { "-".to_string() };
            let avram_cell = if r.allocated_vram_mib > 0.0 { format!("{:.2}", r.allocated_vram_mib) } else { "-".to_string() };
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {} | {} | {} |\n",
                r.tokens,
                r.threads,
                r.engine,
                r.repetitions,
                if r.os_cache_evicted { "YES" } else { "NO" },
                fmt_mean_sd_reps(r.cold_open_ms, r.cold_open_std_ms, r.repetitions),
                fmt_mean_sd_reps(r.first_embed_ms, r.first_embed_std_ms, r.repetitions),
                fmt_mean_sd_reps(r.ttfe_ms, r.ttfe_std_ms, r.repetitions),
                r.peak_working_set_mib,
                pvram_cell,
                avram_cell,
                clock_cell
            ));
        }
        md.push('\n');
    } else {
        let has_gpu_column = report
            .matrix_results
            .iter()
            .any(|r| is_gpu_backend_name(&r.backend));
        let eff_cyc_header = if has_gpu_column {
            "Ops/cyc/SM"
        } else {
            "FLOP/cyc/core"
        };
        md.push_str("## 2. Benchmark Matrix & 100 Hz Hardware Efficiency Metrics\n\n");
        md.push_str(&format!(
            "| Tokens | Threads | Engine | Backend | Reps | Cold Open (ms) | TTFE (ms) | Mean ± σ (ms) | Min (ms) | p50 (ms) | Max (ms) | CV (%) | Throughput (tok/s) | GFLOP/s | {} | Effective BW (GB/s) | CPU Util (%) | Peak CPU (%) | Peak RAM (MiB) | Peak VRAM (MiB) | Alloc VRAM (MiB) | Core Clock (MHz) |\n",
            eff_cyc_header
        ));
        md.push_str("|:---:|:---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        for r in &report.matrix_results {
            let clock_cell = if r.pre_clock_mhz > 0 && r.post_clock_mhz > 0 && r.pre_clock_mhz != r.post_clock_mhz {
                format!("{}→{}", r.pre_clock_mhz, r.post_clock_mhz)
            } else {
                format!("{}", r.clock_mhz)
            };
            let backend_cell = if let Some(ref gpu) = r.gpu_device {
                format!("{} ({})", r.backend, gpu)
            } else if !r.backend.is_empty() {
                r.backend.clone()
            } else {
                "-".to_string()
            };
            let vram_cell = if r.peak_vram_mib > 0.0 {
                format!("{:.2}", r.peak_vram_mib)
            } else {
                "-".to_string()
            };
            let avram_cell = if r.allocated_vram_mib > 0.0 {
                format!("{:.2}", r.allocated_vram_mib)
            } else {
                "-".to_string()
            };
            let cv_cell = if r.repetitions < 2 {
                "N/A".to_string()
            } else {
                format!("{:.2}%", r.cv_pct)
            };
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {:.2} | {:.2} | {} | {:.2} | {:.2} | {:.2} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1}% | {:.1}% | {:.2} | {} | {} | {} |\n",
                r.tokens,
                r.threads,
                r.engine,
                backend_cell,
                r.repetitions,
                r.cold_open_ms,
                r.ttfe_ms,
                fmt_mean_sd_reps(r.latency_mean_ms, r.latency_std_ms, r.repetitions),
                r.latency_min_ms,
                r.latency_p50_ms,
                r.latency_max_ms,
                cv_cell,
                r.throughput_tok_s,
                r.gflops_per_sec,
                r.flops_per_core_cycle,
                r.effective_bw_gb_s,
                r.mean_cpu_util_pct,
                r.peak_cpu_util_pct,
                r.peak_working_set_mib,
                vram_cell,
                avram_cell,
                clock_cell
            ));
        }
        md.push('\n');
    }

    let nvml_rows: Vec<&AggregatedResult> = report
        .matrix_results
        .iter()
        .filter(|r| r.nvml_telemetry.is_some())
        .collect();
    if !nvml_rows.is_empty() {
        md.push_str("### NVML Live Hardware Telemetry (Active / Post-Window)\n\n");
        for r in nvml_rows {
            if let Some(ref nvml) = r.nvml_telemetry {
                md.push_str(&format!(
                    "- **{} (`{}t`):** `{}`\n",
                    r.engine,
                    r.tokens,
                    format_nvml_telemetry_line(nvml)
                ));
            }
        }
        md.push('\n');
    }

    if !report.speedup_comparisons.is_empty() {
        md.push_str("## Speedup & Memory Attribution Summary (Mean ± SD)\n\n");
        md.push_str("| Metric | Tokens | Threads | Reps | Baseline Engine | Candidate Engine | Baseline ± σ (ms) | Candidate ± σ (ms) | Speedup ± σ (±SE) | Iso-Clock Speedup | RAM Reduction (%) | RAM Ratio | Baseline Peak VRAM (MiB) | Candidate Peak VRAM (MiB) | Candidate Alloc VRAM (MiB) | VRAM Reduction (%) |\n");
        md.push_str("|:---|:---:|:---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for row in &report.speedup_comparisons {
            let iso_str = row
                .clock_norm_speedup_ratio
                .map_or_else(|| "-".to_string(), |v| format!("{:.2}×", v));
            let bv = if row.baseline_peak_vram_mib > 0.0 { format!("{:.2}", row.baseline_peak_vram_mib) } else { "-".to_string() };
            let cv = if row.candidate_peak_vram_mib > 0.0 { format!("{:.2}", row.candidate_peak_vram_mib) } else { "-".to_string() };
            let ca = if row.candidate_alloc_vram_mib > 0.0 { format!("{:.2}", row.candidate_alloc_vram_mib) } else { "-".to_string() };
            let vr = if row.baseline_peak_vram_mib > 0.0 && row.candidate_peak_vram_mib > 0.0 {
                format!("{:+.1}% ({:.2}×)", row.vram_reduction_pct, row.vram_ratio)
            } else {
                "-".to_string()
            };
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {:.2} ± {:.2} | {:.2} ± {:.2} | {:.2}× ± {:.2} (±{:.2}) | {} | {:.1}% | {:.2}× | {} | {} | {} | {} |\n",
                row.metric_kind,
                row.tokens,
                row.threads,
                row.reps,
                row.baseline_engine,
                row.candidate_engine,
                row.baseline_mean_ms,
                row.baseline_std_ms,
                row.candidate_mean_ms,
                row.candidate_std_ms,
                row.speedup_ratio,
                row.speedup_std,
                row.speedup_se,
                iso_str,
                row.ram_reduction_pct,
                row.ram_ratio,
                bv,
                cv,
                ca,
                vr
            ));
        }
        md.push('\n');
    }

    let ablation_groups = collect_ablation_groups(&report.matrix_results);
    if !ablation_groups.is_empty() {
        md.push_str("## Ablation Study Waterfall & Factor Attribution\n\n");
        for (study, tokens, threads, rows) in ablation_groups {
            md.push_str(&format!(
                "### Study `{}` ({} Tokens, {} Thread(s))\n\n",
                study, tokens, threads
            ));
            md.push_str("| Arm | Disk (MiB) | Cold Open (ms) | TTFE (ms) | Warm Mean ± σ (ms) | Step Speedup ± σ (vs Prev) | Cumulative Speedup ± σ (vs Base) | Peak RAM (MiB) | Peak VRAM (MiB) | Alloc VRAM (MiB) |\n");
            md.push_str("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
            let base_ms = rows.first().map_or(0.0, |r| r.latency_mean_ms);
            let base_std = rows.first().map_or(0.0, |r| r.latency_std_ms);
            let mut prev_ms = base_ms;
            let mut prev_std = base_std;
            for (idx, r) in rows.iter().enumerate() {
                let step_ratio = if idx == 0 || r.latency_mean_ms <= 0.0 {
                    "-".to_string()
                } else {
                    let (ratio, sd) = propagate_ratio_std(
                        prev_ms,
                        prev_std,
                        r.latency_mean_ms,
                        r.latency_std_ms,
                    );
                    format!("{:.2}× ± {:.2}", ratio, sd)
                };
                let cum_ratio = if idx == 0 || r.latency_mean_ms <= 0.0 {
                    "1.00×".to_string()
                } else {
                    let (ratio, sd) = propagate_ratio_std(
                        base_ms,
                        base_std,
                        r.latency_mean_ms,
                        r.latency_std_ms,
                    );
                    format!("{:.2}× ± {:.2}", ratio, sd)
                };
                let pv = if r.peak_vram_mib > 0.0 { format!("{:.2}", r.peak_vram_mib) } else { "-".to_string() };
                let av = if r.allocated_vram_mib > 0.0 { format!("{:.2}", r.allocated_vram_mib) } else { "-".to_string() };
                md.push_str(&format!(
                    "| {} | {:.2} | {:.2} | {:.2} | {:.2} ± {:.2} | {} | {} | {:.2} | {} | {} |\n",
                    r.engine,
                    r.artifact_size_mib,
                    r.cold_open_ms,
                    r.ttfe_ms,
                    r.latency_mean_ms,
                    r.latency_std_ms,
                    step_ratio,
                    cum_ratio,
                    r.peak_working_set_mib,
                    pv,
                    av
                ));
                prev_ms = r.latency_mean_ms;
                prev_std = r.latency_std_ms;
            }
            md.push('\n');
        }
    }

    let has_stages = report
        .matrix_results
        .iter()
        .any(|r| r.stage_breakdown.as_ref().is_some_and(|s| !s.is_empty()));
    if has_stages {
        let all_gpu_stages = report
            .matrix_results
            .iter()
            .filter(|r| !r.engine.contains("llama") && r.stage_breakdown.as_ref().is_some_and(|s| !s.is_empty()))
            .all(|r| is_gpu_backend_name(&r.backend));
        let any_gpu_stages = report
            .matrix_results
            .iter()
            .filter(|r| !r.engine.contains("llama") && r.stage_breakdown.as_ref().is_some_and(|s| !s.is_empty()))
            .any(|r| is_gpu_backend_name(&r.backend));
        let sec3_title = if all_gpu_stages {
            "Microarchitectural GPU & Roofline Breakdown"
        } else if any_gpu_stages {
            "Microarchitectural Hardware & Roofline Breakdown"
        } else {
            "Microarchitectural RDTSC & Roofline Breakdown"
        };
        md.push_str(&format!(
            "## 3. {} (GERu, {} Layers Aggregated)\n\n",
            sec3_title, report.total_layers
        ));
        for r in &report.matrix_results {
            if !r.engine.contains("llama") {
                if let Some(ref stages) = r.stage_breakdown {
                    if stages.is_empty() {
                        continue;
                    }
                    let is_gpu_row = is_gpu_backend_name(&r.backend);
                    if is_gpu_row {
                        let sm_str = if r.sm_count > 0 {
                            format!(", {} SMs", r.sm_count)
                        } else {
                            String::new()
                        };
                        let stage_rf = r
                            .gpu_detailed_profile
                            .as_ref()
                            .and_then(|gp| gp.roofline.as_ref());
                        let stage_sm_clock_mhz = stage_rf
                            .map(|rf| rf.sm_clock_mhz.round() as u64)
                            .filter(|&m| m > 0)
                            .unwrap_or(r.clock_mhz);
                        md.push_str(&format!(
                            "### Pipeline Stage Attribution: {} ({} Tokens, {}, SM Clock `{} MHz`{})\n\n",
                            r.engine, r.tokens, r.backend, stage_sm_clock_mhz, sm_str
                        ));
                        if let Some(rf) = stage_rf {
                            md.push_str(&format!(
                                "- **Roofline Peaks (`SM {}.{} x {} SMs @ {:.0} MHz`):** `INT8 = {:.2} TOPS` | `FP16 = {:.2} TFLOP/s` | `FP32 = {:.2} TFLOP/s` | `GDDR6 BW = {:.1} GB/s`\n\n",
                                rf.cc_major,
                                rf.cc_minor,
                                rf.sm_count,
                                rf.sm_clock_mhz,
                                rf.peak_int8_tops,
                                rf.peak_fp16_tflops,
                                rf.peak_fp32_tflops,
                                rf.peak_mem_bw_gb_s
                            ));
                        }
                        md.push_str("| Transformer Stage | GPU SM Cycles | Latency (ms) | Share (%) | Stage GFLOP/s | Ops/cyc/SM | GPU Roofline (%) |\n");
                    } else {
                        md.push_str(&format!(
                            "### Pipeline Stage Attribution: {} ({} Tokens, {} Thread(s), Core Clock `{} MHz`)\n\n",
                            r.engine, r.tokens, r.threads, r.clock_mhz
                        ));
                        md.push_str(&format!(
                            "| Transformer Stage | RDTSC Cycles | Latency (ms) | Share (%) | Stage GFLOP/s | FLOP/cyc/core | {} |\n",
                            host_cpu_roofline_label()
                        ));
                    }
                    md.push_str("|:---|---:|---:|---:|---:|---:|---:|\n");
                    for s in stages {
                        let gflops_str = if s.stage_flops > 0 { format!("{:.2}", s.gflops_per_sec) } else { "-".to_string() };
                        let fpc_str = if s.stage_flops > 0 && s.flops_per_core_cycle > 0.0 {
                            format!("{:.2}", s.flops_per_core_cycle)
                        } else {
                            "-".to_string()
                        };
                        let roof_str = if s.compute_roofline_pct > 0.0 { format!("{:.1}%", s.compute_roofline_pct) } else { "-".to_string() };
                        md.push_str(&format!(
                            "| {} | {} | {:.3} | {:.2}% | {} | {} | {} |\n",
                            s.stage_name,
                            format_cycles_with_commas(s.hw_cycles),
                            s.duration_us / 1000.0,
                            s.percentage,
                            gflops_str,
                            fpc_str,
                            roof_str
                        ));
                    }
                    md.push('\n');
                }
            }
        }
    }

    let has_deep = report.matrix_results.iter().any(|r| {
        r.deep_profile.as_ref().is_some_and(|dp| {
            !is_gpu_backend_name(&r.backend)
                || dp.total_tasks > 0
                || dp.total_active_compute_cycles > 0
                || dp.disjoint_overlap.is_some()
        })
    });
    if has_deep {
        md.push_str("## 4. Thread-Pool Load Balance, Barrier Skew & Automated Bottleneck Diagnostics\n\n");
        for r in &report.matrix_results {
            let Some(ref dp) = r.deep_profile else {
                continue;
            };
            if is_gpu_backend_name(&r.backend)
                && dp.total_tasks == 0
                && dp.total_active_compute_cycles == 0
                && dp.disjoint_overlap.is_none()
            {
                continue;
            }
            md.push_str(&format!(
                "### Deep Thread Telemetry: {} ({} Tokens, {} Thread(s))\n\n",
                r.engine, r.tokens, r.threads
            ));
            md.push_str(&format!(
                "- **Pool Efficiency:** `{:.1}%` | **Effective Active Threads:** `{:.2} / {}` | **Barrier Skew:** `{:.2}%` | **Total Tasks:** `{}`\n",
                dp.pool_efficiency_pct, dp.effective_threads, r.threads, dp.barrier_skew_pct, dp.total_tasks
            ));
            if let Some(ref dj) = dp.disjoint_audit {
                md.push_str(&format!(
                    "- **Disjoint Memory Safety Check:** `ok` ({} live arena/mmap buffers disjoint across `{:.2} MiB` address span)\n",
                    dj.verified_ranges,
                    dj.total_span_bytes as f64 / (1024.0 * 1024.0)
                ));
            } else if let Some(ref err) = dp.disjoint_overlap {
                md.push_str(&format!("- **Disjoint Memory Safety Check:** `overlap detected` (`{}`)\n", err));
            }
            for diag in &r.diagnostics {
                let badge = match diag.severity {
                    DiagnosticSeverity::Info => "INFO",
                    DiagnosticSeverity::Warning => "WARN",
                    DiagnosticSeverity::Critical => "CRITICAL",
                };
                md.push_str(&format!(
                    "- **[{}] (`{}`):** {}\n",
                    badge, diag.category, diag.message
                ));
            }
            md.push('\n');

            md.push_str("| TID | Role / Participation | Active Compute (ms) | Spin Wait (ms) | Park Wait (ms) | Barrier Skew (ms) | Tasks Claimed | Compute (%) |\n");
            md.push_str("|---:|:---|---:|---:|---:|---:|---:|---:|\n");
            let show_limit = r.threads.max(1).min(dp.thread_snapshots.len());
            for t in &dp.thread_snapshots[..show_limit] {
                let role = if t.thread_id == 0 {
                    "Caller + Worker 0"
                } else if t.batches_participated > 0 {
                    "Active Worker"
                } else {
                    "Idle / Unneeded"
                };
                md.push_str(&format!(
                    "| {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {:.1}% |\n",
                    t.thread_id,
                    role,
                    t.active_compute_ms,
                    t.spin_wait_ms,
                    t.park_wait_ms,
                    t.barrier_skew_ms,
                    t.tasks_claimed,
                    t.compute_ratio_pct
                ));
            }
            md.push('\n');
        }
    }

    let has_gpu_deep = report
        .matrix_results
        .iter()
        .any(|r| r.gpu_detailed_profile.is_some());
    if has_gpu_deep {
        md.push_str("## 5. GPU Deep Sub-Stage Profiler, Boundary Timings & Hardware ISA Introspection\n\n");
        for r in &report.matrix_results {
            if let Some(ref gp) = r.gpu_detailed_profile {
                md.push_str(&gp.format_markdown(&r.engine));
                if r.private_commit_mib > 0.0 {
                    md.push_str(&format!(
                        "- **Profiler-Only Host Virtual Commit ({}t):** `Private Commit = {:.2} MiB` (`Peak Working Set = {:.2} MiB`)\n\n",
                        r.tokens, r.private_commit_mib, r.peak_working_set_mib
                    ));
                }
            }
        }
    }

    md
}

// Deterministic mode helpers (`--deterministic`)

fn boost_stamp_text(observed: &str, pinned: bool) -> String {
    format!(
        "{} [{}]",
        observed,
        if pinned { "pinned window" } else { "detection-only" }
    )
}

fn log_deck_reconciliation(
    decks: &[(usize, deck::WorkDeck)],
    tokens: usize,
    threads: usize,
    engine_flops: &StageFlopsSnapshot,
) {
    let Some((_, d)) = decks.iter().find(|(t, _)| *t == tokens) else {
        return;
    };
    let engine_total = engine_flops.total();
    let delta = engine_total as i128 - d.total_flops as i128;
    println!(
        "  [DECK] p{}×t{} reconciliation: analytic deck = {} ops | GERu live FlopCounter = {} ops | Δ = {}",
        tokens, threads, d.total_flops, engine_total, delta
    );
}

fn cell_stats_from_agg(agg: &AggregatedResult, decks: &[(usize, deck::WorkDeck)]) -> CellStats {
    let flops_per_sec = decks
        .iter()
        .find(|(t, _)| *t == agg.tokens)
        .map_or(0.0, |(_, d)| detreport::flops_per_sec(d.total_flops, agg.latency_p50_ms));
    CellStats {
        engine: agg.engine.clone(),
        tokens: agg.tokens,
        threads: agg.threads,
        reps: agg.repetitions,
        p50_ms: agg.latency_p50_ms,
        min_ms: agg.latency_min_ms,
        max_ms: agg.latency_max_ms,
        mean_ms: agg.latency_mean_ms,
        std_ms: agg.latency_std_ms,
        cv_pct: agg.cv_pct,
        drift_alarm: agg.cv_pct > deck::DRIFT_CV_ALARM_PCT,
        flops_per_sec,
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_deterministic_appendix(
    config: &BenchConfig,
    decks: &[(usize, deck::WorkDeck)],
    matrix: &[AggregatedResult],
    agg_groups: &[&[AggregatedResult]],
    protocol_narrative: &str,
    integrity_stamps: &[CellIntegrityStamp],
    observed_envs: &[(String, String)],
    reconciliation: &[ReconciliationSample],
    boost_note: &str,
    protocol_elevated: bool,
) -> String {
    let mut appendix = String::new();
    let budget_labels: Vec<String> = config
        .memory_profiles
        .iter()
        .map(|p| p.display_label())
        .collect();
    let mode_label = format!(
        "mode={} (budgets={:?}, stream_slots={})",
        config.mode.as_str(),
        budget_labels,
        config.stream_slots
    );
    appendix.push_str(&detreport::render_legend(
        &mode_label,
        protocol_elevated,
        boost_note,
    ));
    for leg in ["llama.cpp", "GERu"] {
        appendix.push_str(&detreport::render_deck_section(leg, decks));
    }
    appendix.push_str(&detreport::render_reconciliation_section(decks, reconciliation));

    let variance_rows: Vec<CellStats> = matrix
        .iter()
        .map(|agg| cell_stats_from_agg(agg, decks))
        .collect();
    appendix.push_str(&detreport::render_variance_section(&variance_rows));

    let mut headline_rows: Vec<HeadlineRow> = Vec::new();
    let llama_group = agg_groups
        .first()
        .copied()
        .filter(|l| l.iter().any(|a| a.engine.contains("llama")));
    for geru_group in agg_groups.iter().skip(1) {
        for g in geru_group.iter() {
            let Some(deck_pair) = decks.iter().find(|(t, _)| *t == g.tokens) else {
                continue;
            };
            let d = &deck_pair.1;
            let Some(llama_cell) = llama_group
                .and_then(|g0| g0.iter().find(|a| a.tokens == g.tokens && a.threads == g.threads))
            else {
                continue;
            };
            headline_rows.push(HeadlineRow {
                tokens: g.tokens,
                threads: g.threads,
                geru_engine_label: match (g.max_vram_mb, g.max_ram_mb) {
                    (None, None) => "GERu Auto-Budget (vram=auto, ram=auto)",
                    (Some(_), _) | (_, Some(_)) => "GERu Bounded-Memory",
                },
                llama_flops_per_sec: detreport::flops_per_sec(d.total_flops, llama_cell.latency_p50_ms),
                geru_flops_per_sec: detreport::flops_per_sec(d.total_flops, g.latency_p50_ms),
            });
        }
    }
    if !headline_rows.is_empty() {
        appendix.push_str(&detreport::render_headline_section(&headline_rows));
    }
    appendix.push_str(&detreport::render_integrity_section(
        protocol_narrative,
        integrity_stamps,
        observed_envs,
    ));
    appendix
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_agg(
        engine: &str,
        tokens: usize,
        threads: usize,
        reps: usize,
        mean_ms: f64,
        std_ms: f64,
        ttfe_ms: f64,
        ttfe_std_ms: f64,
        peak_ram_mib: f64,
        clock_mhz: u64,
    ) -> AggregatedResult {
        AggregatedResult {
            engine: engine.to_string(),
            max_vram_mb: None,
            max_ram_mb: None,
            tokens,
            actual_tokens: tokens,
            threads,
            repetitions: reps,
            warmup: if reps == 5 { 1 } else { 0 },
            cold_open_ms: ttfe_ms * 0.4,
            cold_open_std_ms: ttfe_std_ms * 0.4,
            warmup_ms: 0.0,
            first_embed_ms: ttfe_ms * 0.6,
            first_embed_std_ms: ttfe_std_ms * 0.6,
            ttfe_ms,
            ttfe_std_ms,
            os_cache_evicted: true,
            artifact_size_mib: 600.0,
            study_group: None,
            latency_p50_ms: mean_ms,
            latency_min_ms: mean_ms - std_ms,
            latency_max_ms: mean_ms + std_ms,
            latency_mean_ms: mean_ms,
            latency_std_ms: std_ms,
            cv_pct: if mean_ms > 0.0 {
                (std_ms / mean_ms) * 100.0
            } else {
                0.0
            },
            throughput_tok_s: 0.0,
            gflops_per_sec: 0.0,
            effective_bw_gb_s: 0.0,
            flops_per_core_cycle: 0.0,
            mean_cpu_util_pct: 80.0,
            peak_cpu_util_pct: 95.0,
            peak_working_set_mib: peak_ram_mib,
            backend: "CPU".to_string(),
            gpu_device: None,
            sm_count: 0,
            peak_vram_mib: 0.0,
            allocated_vram_mib: 0.0,
            nvml_telemetry: None,
            private_commit_mib: 0.0,
            clock_mhz,
            pre_clock_mhz: clock_mhz,
            post_clock_mhz: clock_mhz,
            sanity_finite: true,
            sanity_l2_norm: 1.0,
            sanity_self_consistent: true,
            csv_path: None,
            stage_breakdown: None,
            deep_profile: None,
            gpu_detailed_profile: None,
            diagnostics: Vec::new(),
        }
    }

    #[test]
    fn compute_mean_std_sample_ddof1() {
        assert_eq!(compute_mean_std(&[]), (0.0, 0.0));
        assert_eq!(compute_mean_std(&[42.5]), (42.5, 0.0));
        let (mean, std) = compute_mean_std(&[10.0, 12.0, 14.0, 16.0, 18.0]);
        assert!((mean - 14.0).abs() < 1e-12);
        // sum((x - 14)^2) = 16 + 4 + 0 + 4 + 16 = 40; 40 / 4 = 10 -> sqrt(10)
        assert!((std - 10.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn delta_method_speedup_propagation_matches_analytic() {
        let (ratio, std) = propagate_ratio_std(100.0, 3.0, 50.0, 2.0);
        assert!((ratio - 2.0).abs() < 1e-12);
        let expected_std = 2.0 * (0.03_f64.powi(2) + 0.04_f64.powi(2)).sqrt(); // 2.0 * 0.05 = 0.1
        assert!((std - expected_std).abs() < 1e-12);

        let se = propagate_ratio_se(100.0, 3.0, 5, 50.0, 2.0, 5);
        assert!((se - expected_std / 5.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(propagate_ratio_std(10.0, 1.0, 0.0, 1.0), (0.0, 0.0));
        assert_eq!(propagate_ratio_se(10.0, 1.0, 0, 5.0, 0.5, 5), 0.0);
    }

    #[test]
    fn build_speedup_comparisons_compare_and_cold_modes() {
        let base = mock_agg("llama.cpp (llama-bench)", 512, 8, 5, 120.0, 2.4, 900.0, 18.0, 900.0, 4200);
        let cand = mock_agg("GERu (vram=auto, ram=auto)", 512, 8, 5, 60.0, 1.2, 300.0, 9.0, 675.0, 4200);
        let warm_rows = build_speedup_comparisons(&[base.clone(), cand.clone()], BenchmarkMode::Compare);
        assert_eq!(warm_rows.len(), 1);
        assert_eq!(warm_rows[0].metric_kind, "warm_mean_ms");
        assert!((warm_rows[0].speedup_ratio - 2.0).abs() < 1e-12);
        assert!((warm_rows[0].ram_reduction_pct - 25.0).abs() < 1e-12);
        assert!((warm_rows[0].clock_norm_speedup_ratio.unwrap() - 2.0).abs() < 1e-12);

        let cold_rows = build_speedup_comparisons(&[base, cand], BenchmarkMode::Cold);
        assert_eq!(cold_rows.len(), 1);
        assert_eq!(cold_rows[0].metric_kind, "cold_ttfe_ms");
        assert!((cold_rows[0].speedup_ratio - 3.0).abs() < 1e-12);
        assert!(cold_rows[0].clock_norm_speedup_ratio.is_none());
    }

    #[test]
    fn speedup_comparison_and_vram_formatting_attribution() {
        let mut base = mock_agg("llama.cpp (llama-server)", 512, 8, 5, 100.0, 2.0, 500.0, 10.0, 4000.0, 4200);
        base.peak_vram_mib = 5000.0;
        let mut cand = mock_agg("GERu (vram=auto, ram=auto)", 512, 8, 5, 50.0, 1.0, 300.0, 5.0, 240.0, 4200);
        cand.peak_vram_mib = 4000.0;
        cand.allocated_vram_mib = 3600.0;

        let rows = build_speedup_comparisons(&[base, cand], BenchmarkMode::Compare);
        assert_eq!(rows.len(), 1);
        assert!((rows[0].baseline_peak_vram_mib - 5000.0).abs() < 1e-12);
        assert!((rows[0].candidate_peak_vram_mib - 4000.0).abs() < 1e-12);
        assert!((rows[0].candidate_alloc_vram_mib - 3600.0).abs() < 1e-12);
        assert!((rows[0].vram_reduction_pct - 20.0).abs() < 1e-12);
        assert!((rows[0].vram_ratio - 1.25).abs() < 1e-12);
        assert_eq!(fmt_vram_opt(0.0), "-");
        assert!(fmt_vram_opt(3600.0).contains("3600.0 MiB"));
    }

    #[test]
    fn gpu_stage_metrics_uses_gpu_sm_roofline_and_not_avx512() {
        let mut gp = GpuDetailedProfile {
            device_name: "NVIDIA GeForce RTX 2070 SUPER".to_string(),
            num_layers: 36,
            seq_len: 512,
            total_gpu_pass_us: 100_000.0,
            total_gpu_pass_ms: 100.0,
            total_layer_compute_us: 99_500.0,
            ..Default::default()
        };
        gp.sub_stages = vec![
            geru_rt::gpu::profiler::GpuSubStageMetric {
                name: "13. ffn_gate_up_swiglu".to_string(),
                parent_stage: "swiglu_ffn".to_string(),
                duration_us: 60_000.0,
                duration_ms: 60.0,
                share_pct: 60.0,
            },
            geru_rt::gpu::profiler::GpuSubStageMetric {
                name: "7. gqa_attention".to_string(),
                parent_stage: "gqa_attention".to_string(),
                duration_us: 20_000.0,
                duration_ms: 20.0,
                share_pct: 20.0,
            },
            geru_rt::gpu::profiler::GpuSubStageMetric {
                name: "2. attn_norm".to_string(),
                parent_stage: "attn_norm".to_string(),
                duration_us: 10_000.0,
                duration_ms: 10.0,
                share_pct: 10.0,
            },
        ];
        // SM 7.5 x 40 SMs @ 1770 MHz -> Peak INT8 = 144.9984 TOPS (2048 dense ops/clk/SM)
        let rf75 = GpuRooflineSpec::from_hw(7, 5, 40, 1770.0, 7_000_000, 256, Some("NVIDIA GeForce RTX 2070 SUPER")).unwrap();
        assert!((rf75.peak_mem_bw_gb_s - 448.0).abs() < 1e-6);
        assert!((rf75.peak_int8_tops - (40.0 * 1770e6 * 2048.0 / 1e12)).abs() < 1e-6);

        let flops = geru_rt::engine::FlopCounter {
            ffn_flops: 1_800_000_000_000, // 1.8 TFLOP / 0.06s = 30 TOPS
            gqa_flops: 200_000_000_000,  // 0.2 TFLOP / 0.02s = 10 TFLOP/s
            rmsnorm_flops: 9_000_000_000,
            ..Default::default()
        };
        let stages = compute_gpu_stage_metrics(
            &LayerCycleProfile::default(),
            &flops,
            Some(&gp),
            Some(&rf75),
            1770.0,
            3.8,
        );
        let ffn = stages.iter().find(|s| s.stage_name == "7. swiglu_ffn").unwrap();
        assert!((ffn.gflops_per_sec - 30_000.0).abs() < 1e-3);
        let expected_ops_sm = 30_000e9 / (1770e6 * 40.0);
        assert!((ffn.flops_per_core_cycle - expected_ops_sm).abs() < 1e-6);
        let expected_roof_75 = (expected_ops_sm / 2048.0) * 100.0;
        assert!((ffn.compute_roofline_pct - expected_roof_75).abs() < 1e-6);
        assert_eq!(ffn.hw_cycles, (60_000.0 * 1770.0_f64).round() as u64);

        // SM 8.0 has 4096 INT8 ops/clk/SM -> exact half roofline % at equal SM/clock
        let rf80 = GpuRooflineSpec::from_hw(8, 0, 40, 1770.0, 7_000_000, 256, Some("NVIDIA A100")).unwrap();
        let stages_80 = compute_gpu_stage_metrics(
            &LayerCycleProfile::default(),
            &flops,
            Some(&gp),
            Some(&rf80),
            1770.0,
            3.8,
        );
        let ffn_80 = stages_80.iter().find(|s| s.stage_name == "7. swiglu_ffn").unwrap();
        assert!((ffn_80.compute_roofline_pct * 2.0 - ffn.compute_roofline_pct).abs() < 1e-6);

        // aggregate_cell_runs on CUDA uses sm_count * sm_clock, never CPU threads
        let agg = aggregate_cell_runs(
            "GERu CUDA",
            None,
            None,
            512,
            8,
            2,
            10.0,
            20.0,
            5.0,
            15.0,
            false,
            false,
            100.0,
            None,
            &[SingleRunResult {
                engine: "GERu CUDA".to_string(),
                max_vram_mb: None,
                max_ram_mb: None,
                rep: 1,
                tokens: 512,
                actual_tokens: 512,
                threads: 8,
                latency_ms: 100.0,
                cold_open_ms: 10.0,
                first_embed_ms: 5.0,
                ttfe_ms: 15.0,
                throughput_tok_s: 5120.0,
                gflops_per_sec: 1000.0,
                effective_bw_gb_s: 50.0,
                cpu_util_pct: 5.0,
                peak_working_set_mib: 220.0,
                peak_vram_mib: 1200.0,
                allocated_vram_mib: 477.0,
                clock_mhz: 1770,
                stage_profiles: None,
            }],
            &ProfilerSummary::default(),
            100_000_000_000,
            5_000_000_000,
            1770,
            1770,
            1770,
            true,
            1.0,
            true,
            None,
            Some(stages),
            None,
            Some(gp),
            Vec::new(),
            "CUDA",
            Some("RTX 2070 SUPER".to_string()),
            CellExtraTelemetry {
                sm_count: 40,
                nvml_telemetry: Some(NvmlTelemetrySnapshot {
                    sm_clock_mhz: Some(1770),
                    mem_clock_mhz: Some(7000),
                    power_mw: Some(145_000),
                    throttle_reasons: Some(0),
                    throttle_labels: vec!["None".to_string()],
                }),
                private_commit_mib: 987.65,
            },
        );
        let expected_cell_ops_sm = 100e9 / (0.1 * 1770e6 * 40.0);
        assert!((agg.flops_per_core_cycle - expected_cell_ops_sm).abs() < 1e-6);

        let gpu_report = FullBenchmarkReport {
            timestamp: "20261119".to_string(),
            geru_version: env!("CARGO_PKG_VERSION").to_string(),
            mode: "profile".to_string(),
            study: None,
            quant_track: "8bit".to_string(),
            gpu_v1: true,
            evict_os_cache: false,
            benchmark_mode: "profile".to_string(),
            cpu_name: "TestCPU".to_string(),
            cpu_freq_ghz: 3.8,
            startup_core_clock_mhz: 3800,
            power_status: PowerStatusSnapshot::default(),
            model_path: "model.geru".to_string(),
            llama_model_path: None,
            model_size_mib: 500.0,
            total_layers: 36,
            embedding_dim: 1024,
            verification: None,
            matrix_results: vec![agg],
            speedup_comparisons: Vec::new(),
            raw_runs: Vec::new(),
        };
        let gpu_md = generate_markdown_report(&gpu_report);
        assert!(gpu_md.contains("| Ops/cyc/SM |"));
        assert!(gpu_md.contains("| Transformer Stage | GPU SM Cycles | Latency (ms) | Share (%) | Stage GFLOP/s | Ops/cyc/SM | GPU Roofline (%) |"));
        assert!(!gpu_md.contains("AVX-512 Roofline (%)"));
        assert!(gpu_md.contains("NVML Live Hardware Telemetry"));
        assert!(gpu_md.contains("Mem Clock=7000 MHz"));
        assert!(gpu_md.contains("Power=145.00 W"));
        assert!(gpu_md.contains("Private Commit = 987.65 MiB"));
        // Verify Private Commit appears only under Section 5, not Section 2 headline table
        let sec2_body = gpu_md.split("## 3.").next().unwrap();
        assert!(!sec2_body.contains("987.65"));
        assert!(!sec2_body.contains("FLOP/cyc/core"));

        // CPU report must preserve AVX-512 Roofline (%) & Section 2 FLOP/cyc/core headers unchanged
        let mut cpu_agg = mock_agg("GERu CPU", 32, 8, 5, 10.0, 0.2, 5.0, 2.0, 250.0, 3800);
        cpu_agg.stage_breakdown = Some(vec![StageMetric {
            stage_name: "3. qkv".to_string(),
            hw_cycles: 1_000_000,
            duration_us: 250.0,
            percentage: 40.0,
            stage_flops: 1_000_000_000,
            gflops_per_sec: 4.0,
            flops_per_core_cycle: 10.0,
            compute_roofline_pct: 7.8,
        }]);
        let cpu_report = FullBenchmarkReport {
            matrix_results: vec![cpu_agg],
            gpu_v1: false,
            ..gpu_report
        };
        let cpu_md = generate_markdown_report(&cpu_report);
        assert!(cpu_md.contains("| FLOP/cyc/core |"));
        let expected_cpu_hdr = format!(
            "| Transformer Stage | RDTSC Cycles | Latency (ms) | Share (%) | Stage GFLOP/s | FLOP/cyc/core | {} |",
            host_cpu_roofline_label()
        );
        assert!(cpu_md.contains(&expected_cpu_hdr));
        assert!(!cpu_md.contains("GPU Roofline (%)"));
        assert!(!cpu_md.contains("| Ops/cyc/SM |"));
        assert!(!cpu_md.contains('\u{2014}'));
        assert!(!cpu_md.contains('\u{2013}'));
    }

    #[test]
    fn isoclk_guards_cross_domain_and_stage_metrics_handles_overlap_and_precision() {
        // 1. CPU vs GPU must produce None (`"--"`) for IsoClk; GPU vs GPU preserves IsoClk.
        let cpu_base = mock_agg("llama.cpp (CPU)", 32, 8, 5, 20.0, 0.2, 50.0, 1.0, 500.0, 4200);
        let mut gpu_cand = mock_agg("GERu CUDA", 32, 8, 5, 2.0, 0.1, 100.0, 2.0, 220.0, 1900);
        gpu_cand.backend = "CUDA".to_string();
        let cross_rows = build_speedup_comparisons(&[cpu_base, gpu_cand.clone()], BenchmarkMode::Compare);
        assert_eq!(cross_rows.len(), 1);
        assert!(cross_rows[0].clock_norm_speedup_ratio.is_none());

        let mut gpu_base = mock_agg("llama.cpp (Vulkan)", 32, 8, 5, 4.0, 0.1, 120.0, 2.0, 250.0, 1900);
        gpu_base.backend = "Vulkan".to_string();
        let same_rows = build_speedup_comparisons(&[gpu_base, gpu_cand], BenchmarkMode::Compare);
        assert!((same_rows[0].clock_norm_speedup_ratio.unwrap() - 2.0).abs() < 1e-6);

        // 2. Async overlapped DMA/NVMe wait must NOT inflate total_us or deflate compute shares.
        let mut gp_ov = GpuDetailedProfile {
            device_name: "RTX 2060 SUPER (CUDA)".to_string(),
            num_layers: 36,
            seq_len: 512,
            total_gpu_pass_us: 100_000.0,
            total_gpu_pass_ms: 100.0,
            total_layer_compute_us: 100_000.0,
            boundary: geru_rt::gpu::profiler::GpuBoundaryMetrics {
                host_dma_total_us: 45_000.0,
                nvme_wait_total_us: 10_000.0,
                ..Default::default()
            },
            sub_stages: vec![
                geru_rt::gpu::profiler::GpuSubStageMetric {
                    name: "1. prefetch".to_string(),
                    parent_stage: "prefetch".to_string(),
                    duration_us: 1_000.0,
                    duration_ms: 1.0,
                    share_pct: 1.0,
                },
                geru_rt::gpu::profiler::GpuSubStageMetric {
                    name: "7. gqa_attention".to_string(),
                    parent_stage: "gqa_attention".to_string(),
                    duration_us: 19_000.0,
                    duration_ms: 19.0,
                    share_pct: 19.0,
                },
                geru_rt::gpu::profiler::GpuSubStageMetric {
                    name: "13. ffn_gate_up_swiglu".to_string(),
                    parent_stage: "swiglu_ffn".to_string(),
                    duration_us: 80_000.0,
                    duration_ms: 80.0,
                    share_pct: 80.0,
                },
            ],
            ..Default::default()
        };
        // Also verify small-M DP4A + scalar FlashAttention precision tagging (`512` DP4A peak & FP32 SIMT GQA peak).
        gp_ov.dispatch_telemetry.record_dispatch(
            "gemv_gate_up_swiglu_i8_dp4a_v4",
            geru_rt::gpu::profiler::DispatchCategory::Dp4a,
            100,
            100,
        );
        gp_ov.dispatch_telemetry.record_dispatch(
            "flash_attn_gqa",
            geru_rt::gpu::profiler::DispatchCategory::Fallback,
            32,
            32,
        );
        let rf75 = GpuRooflineSpec::from_hw(7, 5, 34, 1650.0, 7_000_000, 256, Some("RTX 2060 SUPER")).unwrap();
        let flops = geru_rt::engine::FlopCounter {
            ffn_flops: 800_000_000_000,
            gqa_flops: 19_000_000_000,
            ..Default::default()
        };
        let stages = compute_gpu_stage_metrics(
            &LayerCycleProfile::default(),
            &flops,
            Some(&gp_ov),
            Some(&rf75),
            1650.0,
            3.8,
        );
        let sw = stages.iter().find(|s| s.stage_name == "7. swiglu_ffn").unwrap();
        assert!((sw.percentage - 80.0).abs() < 1e-6, "share must stay 80%, got {}", sw.percentage);
        let gqa = stages.iter().find(|s| s.stage_name == "5. gqa_attention").unwrap();
        // DP4A FFN uses 512 INT8 ops/clk/SM; scalar GQA uses 128 FP32 ops/clk/SM.
        let exp_sw_roof = ((800e9 / 0.08) / (1650e6 * 34.0) / 512.0) * 100.0;
        let exp_gqa_roof = ((19e9 / 0.019) / (1650e6 * 34.0) / 128.0) * 100.0;
        assert!((sw.compute_roofline_pct - exp_sw_roof).abs() < 1e-4);
        assert!((gqa.compute_roofline_pct - exp_gqa_roof).abs() < 1e-4);

        // 3. `aggregate_cell_runs` uses `actual_tokens` for throughput & Section 3 SM clock matches roofline,
        //    while empty GPU deep_profile skips Section 4 CPU thread-pool table.
        let agg = aggregate_cell_runs(
            "GERu CUDA",
            None,
            None,
            500,
            8,
            1,
            10.0,
            10.0,
            5.0,
            15.0,
            false,
            false,
            100.0,
            None,
            &[SingleRunResult {
                engine: "GERu CUDA".to_string(),
                max_vram_mb: None,
                max_ram_mb: None,
                rep: 1,
                tokens: 500,
                actual_tokens: 512,
                threads: 8,
                latency_ms: 100.0,
                cold_open_ms: 10.0,
                first_embed_ms: 5.0,
                ttfe_ms: 15.0,
                throughput_tok_s: 5120.0,
                gflops_per_sec: 1000.0,
                effective_bw_gb_s: 50.0,
                cpu_util_pct: 1.0,
                peak_working_set_mib: 220.0,
                peak_vram_mib: 1200.0,
                allocated_vram_mib: 477.0,
                clock_mhz: 1470,
                stage_profiles: None,
            }],
            &ProfilerSummary::default(),
            100_000_000_000,
            5_000_000_000,
            1470,
            1470,
            1470,
            true,
            1.0,
            true,
            None,
            Some(stages),
            Some(DeepProfileReport::default()),
            Some({
                let mut g = gp_ov;
                g.roofline = Some(rf75);
                g
            }),
            Vec::new(),
            "CUDA",
            Some("RTX 2060 SUPER".to_string()),
            CellExtraTelemetry { sm_count: 34, ..Default::default() },
        );
        assert!((agg.throughput_tok_s - 5120.0).abs() < 1e-6);
        let rep = FullBenchmarkReport {
            timestamp: "20261120".to_string(),
            geru_version: env!("CARGO_PKG_VERSION").to_string(),
            mode: "profile".to_string(),
            study: None,
            quant_track: "8bit".to_string(),
            gpu_v1: true,
            evict_os_cache: false,
            benchmark_mode: "profile".to_string(),
            cpu_name: "TestCPU".to_string(),
            cpu_freq_ghz: 3.8,
            startup_core_clock_mhz: 3800,
            power_status: PowerStatusSnapshot::default(),
            model_path: "m.geru".to_string(),
            llama_model_path: None,
            model_size_mib: 500.0,
            total_layers: 36,
            embedding_dim: 1024,
            verification: None,
            matrix_results: vec![agg],
            speedup_comparisons: Vec::new(),
            raw_runs: Vec::new(),
        };
        let md = generate_markdown_report(&rep);
        assert!(md.contains("SM Clock `1650 MHz`"));
        assert!(!md.contains("## 4. Thread-Pool Load Balance"));
    }

    fn mock_bench_config(
        device: DevicePreference,
        llamacpp_backend: LlamaCppBackend,
        llamacpp_dir: PathBuf,
    ) -> BenchConfig {
        BenchConfig {
            mode: BenchmarkMode::Compare,
            study: None,
            stage_profile: false,
            no_telemetry: true,
            evict_os_cache: false,
            model_path: PathBuf::from("model.geru"),
            llama_model_path: PathBuf::from("model-q8_0.gguf"),
            llamacpp_dir,
            llamacpp_backend,
            output_dir: PathBuf::from("logs"),
            token_lengths: vec![32],
            batch_docs: 1,
            thread_counts: vec![8],
            memory_profiles: vec![MemoryProfile {
                max_vram_mb: None,
                max_ram_mb: None,
            }],
            stream_slots: 2,
            allow_shared_vram: false,
            runtimes: vec!["geru".to_string(), "llamacpp".to_string()],
            warmup: 1,
            repetitions: 1,
            warmup_settle_ms: 0,
            min_window_ms: 0,
            fixed_reps: true,
            cooldown_secs: 0,
            timeout_secs: 60,
            cpu_name: "TestCPU".to_string(),
            cpu_freq_ghz: 3.8,
            deterministic: false,
            device,
            gpu_device: None,
            strict_cuda: false,
            fast_per_row: false,
            fast_per_row_smooth_wdown: false,
            no_fast_per_row: false,
            verbose: false,
            quant_track: "8bit".to_string(),
            gpu_v1: true,
        }
    }

    #[test]
    fn llamacpp_backend_parse_and_gpu_detection() {
        assert_eq!(LlamaCppBackend::parse("auto").unwrap(), LlamaCppBackend::Auto);
        assert_eq!(LlamaCppBackend::parse(" CUDA ").unwrap(), LlamaCppBackend::Cuda);
        assert_eq!(LlamaCppBackend::parse("Vulkan").unwrap(), LlamaCppBackend::Vulkan);
        assert_eq!(LlamaCppBackend::parse("cPu").unwrap(), LlamaCppBackend::Cpu);
        assert!(LlamaCppBackend::parse("metal").is_err());

        assert_eq!(LlamaCppBackend::Auto.as_str(), "auto");
        assert_eq!(LlamaCppBackend::Cuda.as_str(), "cuda");
        assert_eq!(LlamaCppBackend::Vulkan.as_str(), "vulkan");
        assert_eq!(LlamaCppBackend::Cpu.as_str(), "cpu");

        let uniq = format!(
            "geru_bench_backend_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(uniq);
        let cuda_dll_dir = root.join("rt_a");
        let vk_dll_dir = root.join("rt_b");
        let plain_dir = root.join("rt_plain");
        std::fs::create_dir_all(&cuda_dll_dir).unwrap();
        std::fs::create_dir_all(&vk_dll_dir).unwrap();
        std::fs::create_dir_all(&plain_dir).unwrap();
        std::fs::write(cuda_dll_dir.join("ggml-cuda.dll"), b"").unwrap();
        std::fs::write(vk_dll_dir.join("ggml-vulkan.dll"), b"").unwrap();

        // Explicit CPU overrides device preference and path contents.
        let cpu_ovr = mock_bench_config(
            DevicePreference::Cuda,
            LlamaCppBackend::Cpu,
            cuda_dll_dir.clone(),
        );
        assert!(!llamacpp_uses_gpu(&cpu_ovr));
        assert_eq!(detect_llamacpp_backend_label(&cpu_ovr), "CPU");

        // Explicit CUDA / Vulkan always use GPU and report exact label.
        let cuda_ovr = mock_bench_config(
            DevicePreference::Cpu,
            LlamaCppBackend::Cuda,
            plain_dir.clone(),
        );
        assert!(llamacpp_uses_gpu(&cuda_ovr));
        assert_eq!(detect_llamacpp_backend_label(&cuda_ovr), "CUDA");

        let vk_ovr = mock_bench_config(
            DevicePreference::Cuda,
            LlamaCppBackend::Vulkan,
            plain_dir.clone(),
        );
        assert!(llamacpp_uses_gpu(&vk_ovr));
        assert_eq!(detect_llamacpp_backend_label(&vk_ovr), "Vulkan");

        // Auto backend respects DevicePreference::Cpu -> CPU, Auto + DLLs -> CUDA/Vulkan, Auto + plain -> CPU.
        let auto_cpu = mock_bench_config(
            DevicePreference::Cpu,
            LlamaCppBackend::Auto,
            cuda_dll_dir.clone(),
        );
        assert!(!llamacpp_uses_gpu(&auto_cpu));
        assert_eq!(detect_llamacpp_backend_label(&auto_cpu), "CPU");

        let auto_plain = mock_bench_config(
            DevicePreference::Auto,
            LlamaCppBackend::Auto,
            plain_dir.clone(),
        );
        assert!(!llamacpp_uses_gpu(&auto_plain));
        assert_eq!(detect_llamacpp_backend_label(&auto_plain), "CPU");

        let auto_cuda_dll = mock_bench_config(
            DevicePreference::Auto,
            LlamaCppBackend::Auto,
            cuda_dll_dir.clone(),
        );
        assert!(llamacpp_uses_gpu(&auto_cuda_dll));
        assert_eq!(detect_llamacpp_backend_label(&auto_cuda_dll), "CUDA");

        let auto_vk_dll = mock_bench_config(
            DevicePreference::Gpu,
            LlamaCppBackend::Auto,
            vk_dll_dir.clone(),
        );
        assert!(llamacpp_uses_gpu(&auto_vk_dll));
        assert_eq!(detect_llamacpp_backend_label(&auto_vk_dll), "Vulkan");

        let auto_gpu_plain = mock_bench_config(
            DevicePreference::Gpu,
            LlamaCppBackend::Auto,
            plain_dir.clone(),
        );
        assert!(llamacpp_uses_gpu(&auto_gpu_plain));
        assert_eq!(detect_llamacpp_backend_label(&auto_gpu_plain), "GPU");

        // Path-name fallback also works when DLL isn't present in a mock path.
        let auto_path_cuda = mock_bench_config(
            DevicePreference::Auto,
            LlamaCppBackend::Auto,
            PathBuf::from("benchmarks/runtimes/llama-cpp-cuda"),
        );
        assert!(llamacpp_uses_gpu(&auto_path_cuda));
        assert_eq!(detect_llamacpp_backend_label(&auto_path_cuda), "CUDA");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn llamacpp_bench_and_server_cmds_explicitly_enable_flash_attn() {
        let has_fa_on = |cmd: &Command| -> bool {
            let args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            args.windows(2).any(|w| w[0] == "-fa" && w[1] == "on")
        };

        let model = Path::new("benchmarks/models/Qwen3-Embedding-4B-q8_0.gguf");
        for (dev, bk) in [
            (DevicePreference::Cuda, LlamaCppBackend::Cuda),
            (DevicePreference::Vulkan, LlamaCppBackend::Vulkan),
            (DevicePreference::Cpu, LlamaCppBackend::Cpu),
        ] {
            let cfg = mock_bench_config(dev, bk, PathBuf::from("benchmarks/runtimes/llama-cpp-cuda"));
            let mut bench_cmd = Command::new("llama-bench");
            configure_llamacpp_bench_cmd(&mut bench_cmd, &cfg, model, 512, 8, 2, 7);
            assert!(has_fa_on(&bench_cmd), "missing `-fa on` for llama-bench ({:?})", bk);

            let mut srv_cmd = Command::new("llama-server");
            configure_llamacpp_server_cmd(&mut srv_cmd, &cfg, model, 8989, 8, 1, 512);
            assert!(has_fa_on(&srv_cmd), "missing `-fa on` for llama-server ({:?})", bk);
        }
    }

    #[test]
    fn llamacpp_cpu_affinity_mask_matches_physical_core_topology() {
        assert_eq!(compute_llamacpp_cpu_mask_hex(1, 8, 16, None).as_deref(), Some("0x1"));
        assert_eq!(compute_llamacpp_cpu_mask_hex(4, 8, 16, None).as_deref(), Some("0x55"));
        assert_eq!(compute_llamacpp_cpu_mask_hex(8, 8, 16, None).as_deref(), Some("0x5555"));
        assert_eq!(compute_llamacpp_cpu_mask_hex(16, 8, 16, None).as_deref(), Some("0xffff"));
        assert_eq!(compute_llamacpp_cpu_mask_hex(8, 12, 12, None).as_deref(), Some("0xff"));
        assert_eq!(compute_llamacpp_cpu_mask_hex(12, 12, 12, None).as_deref(), Some("0xfff"));
        assert_eq!(
            compute_llamacpp_cpu_mask_hex(32, 64, 128, None).as_deref(),
            Some("0x5555555555555555")
        );
        assert_eq!(compute_llamacpp_cpu_mask_hex(0, 8, 16, None), None);
    }

    #[test]
    fn llamacpp_cmds_pin_physical_cores_on_cpu_only() {
        let has_strict_pin = |cmd: &Command| -> bool {
            let args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            let has_c = args.windows(2).any(|w| w[0] == "-C" && w[1].starts_with("0x"));
            let has_strict = args.windows(2).any(|w| w[0] == "--cpu-strict" && w[1] == "1");
            has_c && has_strict
        };
        let model = Path::new("benchmarks/models/harrier-oss-v1-0.6b-q8_0.gguf");

        let cpu_cfg = mock_bench_config(
            DevicePreference::Cpu,
            LlamaCppBackend::Cpu,
            PathBuf::from("benchmarks/runtimes/llama-cpp"),
        );
        let mut cpu_bench = Command::new("llama-bench");
        configure_llamacpp_bench_cmd(&mut cpu_bench, &cpu_cfg, model, 32, 8, 1, 5);
        assert!(has_strict_pin(&cpu_bench), "CPU llama-bench must pass -C <mask> --cpu-strict 1");
        let mut cpu_srv = Command::new("llama-server");
        configure_llamacpp_server_cmd(&mut cpu_srv, &cpu_cfg, model, 8989, 8, 1, 32);
        assert!(has_strict_pin(&cpu_srv), "CPU llama-server must pass -C <mask> --cpu-strict 1");

        let gpu_cfg = mock_bench_config(
            DevicePreference::Cuda,
            LlamaCppBackend::Cuda,
            PathBuf::from("benchmarks/runtimes/llama-cpp-cuda"),
        );
        let mut gpu_bench = Command::new("llama-bench");
        configure_llamacpp_bench_cmd(&mut gpu_bench, &gpu_cfg, model, 512, 8, 1, 5);
        assert!(!has_strict_pin(&gpu_bench), "GPU llama-bench must not pass CPU-strict mask");
        let mut gpu_srv = Command::new("llama-server");
        configure_llamacpp_server_cmd(&mut gpu_srv, &gpu_cfg, model, 8989, 8, 1, 512);
        assert!(!has_strict_pin(&gpu_srv), "GPU llama-server must not pass CPU-strict mask");
    }

    #[test]
    fn prompts_jsonl_parses_strings_and_text_objects() {
        let raw = "\u{feff}\"first prompt\"\n\n  {\"text\": \"second prompt\", \"id\": 2}  \n\"third\"\n";
        let parsed = parse_prompts_jsonl_str(raw).unwrap();
        assert_eq!(parsed, vec!["first prompt", "second prompt", "third"]);

        assert!(parse_prompts_jsonl_str("   \n\n").is_err());
        assert!(parse_prompts_jsonl_str("{\"body\": \"missing text\"}").is_err());
        assert!(parse_prompts_jsonl_str("123").is_err());
    }

    #[test]
    fn adaptive_n_measured_and_e2e_stats_behave_as_specified() {
        assert_eq!(compute_adaptive_n_measured(5, 2, 250, false, 10.0), 25);
        assert_eq!(compute_adaptive_n_measured(5, 2, 250, false, 0.5), 200);
        assert_eq!(compute_adaptive_n_measured(250, 2, 250, false, 1.0), 250);
        assert_eq!(compute_adaptive_n_measured(5, 2, 250, true, 1.0), 5);
        assert_eq!(compute_adaptive_n_measured(5, 1, 250, false, 1.0), 5);
        assert_eq!(compute_adaptive_n_measured(5, 2, 0, false, 1.0), 5);

        let (mean1, std1, p50_1, min1, max1, cv1) = compute_e2e_stats(&[12.5]);
        assert!((mean1 - 12.5).abs() < 1e-12);
        assert!(std1.is_none());
        assert!((p50_1 - 12.5).abs() < 1e-12);
        assert!((min1 - 12.5).abs() < 1e-12);
        assert!((max1 - 12.5).abs() < 1e-12);
        assert_eq!(cv1, 0.0);

        let (mean4, std4, p50_4, min4, max4, cv4) = compute_e2e_stats(&[40.0, 10.0, 30.0, 20.0]);
        assert!((mean4 - 25.0).abs() < 1e-12);
        assert!((p50_4 - 25.0).abs() < 1e-12);
        assert!((min4 - 10.0).abs() < 1e-12);
        assert!((max4 - 40.0).abs() < 1e-12);
        let expected_std = (500.0_f64 / 3.0).sqrt();
        assert!((std4.unwrap() - expected_std).abs() < 1e-12);
        assert!((cv4 - (expected_std / 25.0) * 100.0).abs() < 1e-12);
    }

    #[test]
    fn aggregate_cell_runs_median_handles_even_and_odd_n() {
        let make_run = |lat: f64| SingleRunResult {
            engine: "GERu".to_string(),
            max_vram_mb: None,
            max_ram_mb: None,
            rep: 1,
            tokens: 32,
            actual_tokens: 32,
            threads: 8,
            latency_ms: lat,
            cold_open_ms: 0.0,
            first_embed_ms: 0.0,
            ttfe_ms: 0.0,
            throughput_tok_s: 0.0,
            gflops_per_sec: 0.0,
            effective_bw_gb_s: 0.0,
            cpu_util_pct: 0.0,
            peak_working_set_mib: 0.0,
            peak_vram_mib: 0.0,
            allocated_vram_mib: 0.0,
            clock_mhz: 0,
            stage_profiles: None,
        };
        let agg_for = |lats: &[f64]| {
            let runs: Vec<SingleRunResult> = lats.iter().map(|&l| make_run(l)).collect();
            aggregate_cell_runs(
                "GERu",
                None,
                None,
                32,
                8,
                1,
                0.0,
                0.0,
                0.0,
                0.0,
                false,
                false,
                0.0,
                None,
                &runs,
                &ProfilerSummary::default(),
                0,
                0,
                0,
                0,
                0,
                true,
                1.0,
                true,
                None,
                None,
                None,
                None,
                Vec::new(),
                "CPU",
                None,
                CellExtraTelemetry::default(),
            )
        };

        assert_eq!(agg_for(&[]).latency_p50_ms, 0.0);
        assert!((agg_for(&[10.0, 20.0]).latency_p50_ms - 15.0).abs() < 1e-12);
        assert!((agg_for(&[40.0, 10.0, 30.0, 20.0]).latency_p50_ms - 25.0).abs() < 1e-12);
        assert!((agg_for(&[50.0, 10.0, 30.0, 20.0, 40.0]).latency_p50_ms - 30.0).abs() < 1e-12);
    }

    #[test]
    fn cold_spawn_timings_match_outer_wall_boundary_and_cache_eviction_rejects_missing_file() {
        let (open_ms, ttfe_ms) = compute_cold_spawn_timings(125.0, 15.0);
        assert!((open_ms - 110.0).abs() < 1e-12);
        assert!((ttfe_ms - 125.0).abs() < 1e-12);

        let (clamped_open, clamped_ttfe) = compute_cold_spawn_timings(10.0, 15.0);
        assert_eq!(clamped_open, 0.0);
        assert!((clamped_ttfe - 15.0).abs() < 1e-12);

        let uniq = format!(
            "geru_bench_evict_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let missing = std::env::temp_dir().join(format!("{}_missing.geru", uniq));
        assert!(evict_file_from_os_cache(&missing).is_err());

        let tmp_file = std::env::temp_dir().join(format!("{}.tmp", uniq));
        std::fs::write(&tmp_file, b"geru-test").unwrap();
        let res = evict_file_from_os_cache(&tmp_file);
        assert!(res.is_ok(), "unexpected error: {:?}", res);
        let _ = std::fs::remove_file(&tmp_file);
    }
}
