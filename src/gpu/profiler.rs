//! Gated GPU hardware timestamp profiler (`VkQueryPool`), dispatch telemetry, and VRAM telemetry.

use std::ptr;

use crate::telemetry::LayerCycleProfile;

use super::pipelines::PipelineIsaStats;
use super::vk_sys::*;

/// Number of hardware timestamp sub-stage intervals recorded per transformer layer.
pub const SUB_STAGES_PER_LAYER: usize = 18;

/// Stages tracked per layer via `VkQueryPool` timestamps when telemetry is enabled.
/// 18 per-layer sub-stage intervals (`0..18`) + 1 layer-end marker (`18`).
pub const QUERIES_PER_LAYER: u32 = 19;

/// Pass-level boundary timestamps `[num_layers * 19 .. +4]` bracketing external
/// `h2d_upload` (`0..1`), `pool_norm_l2` (`layer_end..2`), and `d2h_readback` (`2..3`).
pub const PASS_BOUNDARY_QUERIES: u32 = 4;

/// Canonical `(sub_stage_name, parent_stage_name)` pairs for the 18 per-layer GPU intervals.
pub const GPU_SUB_STAGE_DEFS: [(&str, &str); SUB_STAGES_PER_LAYER] = [
    ("1. prefetch", "prefetch"),
    ("2. attn_norm", "attn_norm"),
    ("3. qkv_kv_or_fused", "qkv"),
    ("4. qkv_q_sliced", "qkv"),
    ("5. qknorm_rope_q", "rope"),
    ("6. qknorm_rope_kv", "rope"),
    ("7. gqa_attention", "gqa_attention"),
    ("8. attn_out_quant", "attn_out"),
    ("9. attn_out_gemm", "attn_out"),
    ("10. attn_post_norm", "attn_out"),
    ("11. attn_residual_add", "residual_add_pre_ffn_norm"),
    ("12. pre_ffn_norm", "residual_add_pre_ffn_norm"),
    ("13. ffn_gate_up_swiglu", "swiglu_ffn"),
    ("14. ffn_mid_quant", "swiglu_ffn"),
    ("15. ffn_down_gemm", "swiglu_ffn"),
    ("16. ffn_post_norm", "ffn_residual"),
    ("17. ffn_residual_add", "ffn_residual"),
    ("18. evict", "evict"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchCategory {
    CoopMat,
    Dp4a,
    Fallback,
    Utility,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PipelineDispatchCount {
    pub pipeline_name: String,
    pub category: String,
    pub dispatches: u64,
    pub launched_workgroups: u64,
    pub active_workgroups: u64,
    pub dead_or_padded_workgroups: u64,
}

/// Runtime GPU compute dispatch and workgroup utilization counters (recorded ONLY when profiling is enabled).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuDispatchTelemetry {
    pub total_dispatches: u64,
    pub per_pipeline: Vec<PipelineDispatchCount>,
    pub launched_workgroups: u64,
    pub active_workgroups: u64,
    pub dead_or_padded_workgroups: u64,
    pub coopmat_dispatches: u64,
    pub dp4a_dispatches: u64,
    pub fallback_dispatches: u64,
}

impl GpuDispatchTelemetry {
    #[inline]
    pub fn record_dispatch(
        &mut self,
        pipeline_name: &str,
        category: DispatchCategory,
        launched_workgroups: u64,
        active_workgroups: u64,
    ) {
        let active = active_workgroups.min(launched_workgroups);
        let dead = launched_workgroups.saturating_sub(active);
        self.total_dispatches += 1;
        self.launched_workgroups += launched_workgroups;
        self.active_workgroups += active;
        self.dead_or_padded_workgroups += dead;
        match category {
            DispatchCategory::CoopMat => self.coopmat_dispatches += 1,
            DispatchCategory::Dp4a => self.dp4a_dispatches += 1,
            DispatchCategory::Fallback => self.fallback_dispatches += 1,
            DispatchCategory::Utility => {}
        }
        let cat_str = match category {
            DispatchCategory::CoopMat => "coopmat",
            DispatchCategory::Dp4a => "dp4a",
            DispatchCategory::Fallback => "fallback",
            DispatchCategory::Utility => "utility",
        };
        if let Some(entry) = self
            .per_pipeline
            .iter_mut()
            .find(|e| e.pipeline_name == pipeline_name)
        {
            entry.dispatches += 1;
            entry.launched_workgroups += launched_workgroups;
            entry.active_workgroups += active;
            entry.dead_or_padded_workgroups += dead;
        } else {
            self.per_pipeline.push(PipelineDispatchCount {
                pipeline_name: pipeline_name.to_string(),
                category: cat_str.to_string(),
                dispatches: 1,
                launched_workgroups,
                active_workgroups: active,
                dead_or_padded_workgroups: dead,
            });
        }
    }

    pub fn pipeline(&self, name: &str) -> Option<&PipelineDispatchCount> {
        self.per_pipeline.iter().find(|e| e.pipeline_name == name)
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuSubStageMetric {
    pub name: String,
    pub parent_stage: String,
    pub duration_us: f64,
    pub duration_ms: f64,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuBoundaryMetrics {
    pub h2d_upload_us: f64,
    pub pool_norm_l2_us: f64,
    pub d2h_readback_us: f64,
    pub host_dma_total_us: f64,
    #[serde(default)]
    pub nvme_wait_total_us: f64,
}

/// Architecture peak arithmetic throughput rates per SM per clock cycle.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuArchPeakRates {
    pub int8_ops_per_sm_clk: f64,
    pub fp16_ops_per_sm_clk: f64,
    pub fp32_ops_per_sm_clk: f64,
}

fn is_turing_datacenter_or_pro(device_name: Option<&str>) -> bool {
    let Some(name) = device_name else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.contains("titan rtx") || lower.contains("quadro rtx") {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "t4")
}

fn is_turing_gtx16xx(device_name: Option<&str>) -> bool {
    let Some(name) = device_name else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.contains("gtx 16")
        || lower.contains("tu116")
        || lower.contains("tu117")
}

fn is_ampere_ada_workstation_or_datacenter(device_name: Option<&str>) -> bool {
    let Some(name) = device_name else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.contains("rtx a") {
        return true;
    }
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.contains(&"rtx") && tokens.contains(&"ada") {
        return true;
    }
    tokens.iter().any(|&tok| {
        tok.starts_with("a10")
            || tok.starts_with("a16")
            || tok.starts_with("a40")
            || tok.starts_with("l4")
            || tok == "a2"
            || tok == "l2"
            || tok == "l20"
    })
}

/// Returns architecture-calibrated dense peak ops/cycle/SM (`1 MAC = 2 ops`) for NVIDIA
/// Tensor Core & SIMT pipelines:
/// - `SM < 7.0`: Pascal GP100 (`6.0`: `128 INT8 / 256 FP16 / 128 FP32`), Pascal GP10x (`6.1`: `1024 INT8 DP4A / 4 FP16 / 256 FP32`), GP10B (`6.2`: `256 INT8 / 512 FP16 / 256 FP32`), Maxwell/Kepler (`< 6.0`).
/// - `SM 7.0` (Volta): `1024` FP16 HMMA ops/clk/SM, `128` FP32 FMA ops/clk/SM (no native IMMA; DP4A SIMT fallback `512`).
/// - `SM 7.5` (Turing): `2048` INT8 IMMA ops/clk/SM, `512` FP16-F32-acc HMMA ops/clk/SM consumer (`1024` for `Tesla T4`), `128` FP32 FMA ops/clk/SM.
/// - `SM 8.0` (Ampere GA100/A30): `4096` INT8 IMMA, `2048` FP16 HMMA, `128` FP32 FMA.
/// - `SM 8.6 / 8.7 / 8.9` (Ampere GA10x / Orin / Ada): `2048` INT8 IMMA, `512` FP16 consumer (`1024` workstation/datacenter/Orin: `RTX A`, `A10`, `A16`, `A40`, `L4`, `L40`, `Orin`), `256` FP32 FMA.
/// - `SM 9.0` (Hopper): `8192` INT8 IMMA, `4096` FP16 HMMA, `256` FP32 FMA.
/// - `SM 10.0..11.x` (Blackwell datacenter B100/B200): `16384` INT8 IMMA, `8192` FP16 HMMA, `256` FP32 FMA.
/// - `SM >= 12.0` (Consumer Blackwell RTX 50xx): `2048` INT8 IMMA, `512` FP16 HMMA, `256` FP32 FMA.
pub fn gpu_arch_peak_rates(
    cc_major: u32,
    cc_minor: u32,
    device_name: Option<&str>,
) -> Option<GpuArchPeakRates> {
    if cc_major == 0 {
        return None;
    }
    let rates = if cc_major < 6 {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 256.0,
            fp16_ops_per_sm_clk: 4.0,
            fp32_ops_per_sm_clk: if cc_major <= 3 { 384.0 } else { 256.0 },
        }
    } else if cc_major == 6 {
        if cc_minor == 0 {
            GpuArchPeakRates {
                int8_ops_per_sm_clk: 128.0,
                fp16_ops_per_sm_clk: 256.0,
                fp32_ops_per_sm_clk: 128.0,
            }
        } else if cc_minor == 1 {
            GpuArchPeakRates {
                int8_ops_per_sm_clk: 1024.0,
                fp16_ops_per_sm_clk: 4.0,
                fp32_ops_per_sm_clk: 256.0,
            }
        } else {
            GpuArchPeakRates {
                int8_ops_per_sm_clk: 256.0,
                fp16_ops_per_sm_clk: 512.0,
                fp32_ops_per_sm_clk: 256.0,
            }
        }
    } else if cc_major == 7 && cc_minor < 5 {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 512.0,
            fp16_ops_per_sm_clk: 1024.0,
            fp32_ops_per_sm_clk: 128.0,
        }
    } else if cc_major == 7 {
        if is_turing_gtx16xx(device_name) {
            // TU116/TU117 GTX 16xx lacks Tensor Cores: SIMT DP4A (512 INT8) & 2x FP16 (256 FP16)
            GpuArchPeakRates {
                int8_ops_per_sm_clk: 512.0,
                fp16_ops_per_sm_clk: 256.0,
                fp32_ops_per_sm_clk: 128.0,
            }
        } else {
            let fp16_ops = if is_turing_datacenter_or_pro(device_name) {
                1024.0
            } else {
                512.0
            };
            GpuArchPeakRates {
                int8_ops_per_sm_clk: 2048.0,
                fp16_ops_per_sm_clk: fp16_ops,
                fp32_ops_per_sm_clk: 128.0,
            }
        }
    } else if cc_major == 8 && cc_minor == 0 {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 4096.0,
            fp16_ops_per_sm_clk: 2048.0,
            fp32_ops_per_sm_clk: 128.0,
        }
    } else if cc_major == 8 {
        let fp16_ops = if cc_minor == 7 || is_ampere_ada_workstation_or_datacenter(device_name) {
            1024.0
        } else {
            512.0
        };
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 2048.0,
            fp16_ops_per_sm_clk: fp16_ops,
            fp32_ops_per_sm_clk: 256.0,
        }
    } else if cc_major == 9 {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 8192.0,
            fp16_ops_per_sm_clk: 4096.0,
            fp32_ops_per_sm_clk: 256.0,
        }
    } else if cc_major == 10 || cc_major == 11 {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 16384.0,
            fp16_ops_per_sm_clk: 8192.0,
            fp32_ops_per_sm_clk: 256.0,
        }
    } else {
        GpuArchPeakRates {
            int8_ops_per_sm_clk: 2048.0,
            fp16_ops_per_sm_clk: 512.0,
            fp32_ops_per_sm_clk: 256.0,
        }
    };
    Some(rates)
}

/// Hardware-derived GPU compute & memory bandwidth rooflines.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuRooflineSpec {
    pub cc_major: u32,
    pub cc_minor: u32,
    pub sm_count: u32,
    /// SM frequency in MHz used to compute peak TOPS/TFLOP/s.
    pub sm_clock_mhz: f64,
    /// Memory clock rate in kHz from `CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE`.
    pub mem_clock_khz: u32,
    /// Global memory bus width in bits from `CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH`.
    pub mem_bus_width_bits: u32,
    pub peak_int8_tops: f64,
    pub peak_fp16_tflops: f64,
    pub peak_fp32_tflops: f64,
    pub peak_mem_bw_gb_s: f64,
    pub int8_ops_per_sm_clk: f64,
    pub fp16_ops_per_sm_clk: f64,
    pub fp32_ops_per_sm_clk: f64,
}

impl GpuRooflineSpec {
    /// Computes GPU compute TOPS/TFLOP/s (`SM * clock_hz * ops_per_sm_clk`) and DDR/GDDR6
    /// memory bandwidth (`mem_clock_khz * 1e3 * 2 * (bus_width_bits / 8) / 1e9`).
    pub fn from_hw(
        cc_major: u32,
        cc_minor: u32,
        sm_count: u32,
        sm_clock_mhz: f64,
        mem_clock_khz: u32,
        mem_bus_width_bits: u32,
        device_name: Option<&str>,
    ) -> Option<Self> {
        let rates = gpu_arch_peak_rates(cc_major, cc_minor, device_name)?;
        if sm_count == 0 || sm_clock_mhz <= 0.0 {
            return None;
        }
        let sm_hz = sm_clock_mhz * 1e6;
        let sms = sm_count as f64;
        let peak_int8_tops = (sms * sm_hz * rates.int8_ops_per_sm_clk) / 1e12;
        let peak_fp16_tflops = (sms * sm_hz * rates.fp16_ops_per_sm_clk) / 1e12;
        let peak_fp32_tflops = (sms * sm_hz * rates.fp32_ops_per_sm_clk) / 1e12;
        let peak_mem_bw_gb_s = if mem_clock_khz > 0 && mem_bus_width_bits > 0 {
            (mem_clock_khz as f64) * 1_000.0 * 2.0 * ((mem_bus_width_bits as f64) / 8.0) / 1e9
        } else {
            0.0
        };
        Some(Self {
            cc_major,
            cc_minor,
            sm_count,
            sm_clock_mhz,
            mem_clock_khz,
            mem_bus_width_bits,
            peak_int8_tops,
            peak_fp16_tflops,
            peak_fp32_tflops,
            peak_mem_bw_gb_s,
            int8_ops_per_sm_clk: rates.int8_ops_per_sm_clk,
            fp16_ops_per_sm_clk: rates.fp16_ops_per_sm_clk,
            fp32_ops_per_sm_clk: rates.fp32_ops_per_sm_clk,
        })
    }

    pub fn mem_bw_label(&self) -> &'static str {
        if self.mem_bus_width_bits >= 1024
            || (self.cc_major == 7 && self.cc_minor == 0)
            || (self.cc_major == 8 && self.cc_minor == 0)
            || matches!(self.cc_major, 9 | 10 | 11)
        {
            "HBM"
        } else if self.cc_major >= 12 {
            "GDDR7"
        } else if self.cc_major == 8 && self.cc_minor == 7 {
            "LPDDR"
        } else if self.cc_major == 8
            && (self.cc_minor == 6 || self.cc_minor == 9)
            && self.mem_clock_khz >= 9_000_000
        {
            "GDDR6X"
        } else {
            "GDDR6"
        }
    }
}

fn format_isa_extra_notes(s: &PipelineIsaStats, include_internal_reprs: bool) -> String {
    let mut note_parts: Vec<String> = Vec::new();
    if let Some(occ) = s.occupancy_pct {
        note_parts.push(format!("occ={:.1}%", occ));
    }
    for st in &s.raw_statistics {
        let ln = st.name.to_ascii_lowercase();
        let is_dup_shared =
            ln.contains("shared") && !ln.contains("carveout") && !ln.contains("dynamic");
        if !ln.contains("vgpr")
            && !ln.contains("register")
            && !is_dup_shared
            && !ln.contains("spill")
            && !ln.contains("local memory")
            && !ln.contains("stack")
            && !ln.contains("instruction")
            && !ln.contains("binary size")
        {
            note_parts.push(format!("{}={}", st.name, st.value));
        }
    }
    if include_internal_reprs {
        for r in &s.internal_reprs {
            if !r.preview.is_empty() {
                note_parts.push(format!("[{}: {}]", r.name, r.preview));
            } else {
                note_parts.push(format!("[{}: {}B]", r.name, r.data_size));
            }
        }
    }
    note_parts.join("; ")
}

/// Whole-pass wall-time comparison between `cuGraphLaunch` and ungraphed profiled replay.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuGraphPassDelta {
    pub seq_len: usize,
    pub graphed_pass_ms: f64,
    pub ungraphed_profiled_pass_ms: f64,
    pub ungraphed_vs_graphed_delta_ms: f64,
    pub ungraphed_vs_graphed_overhead_pct: f64,
    #[serde(default)]
    pub graphed_sm_clock_mhz: Option<u32>,
    #[serde(default)]
    pub ungraphed_sm_clock_mhz: Option<u32>,
    #[serde(default)]
    pub iso_clock_delta_ms: Option<f64>,
    #[serde(default)]
    pub iso_clock_overhead_pct: Option<f64>,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuClockKernelBreakdown {
    pub kernel_family: String,
    pub gmem_wait_cycles: u64,
    pub smem_rw_cycles: u64,
    pub dequant_alu_cycles: u64,
    pub mma_math_cycles: u64,
    pub barrier_epilogue_cycles: u64,
    pub total_cycles: u64,
    pub gmem_wait_pct: f64,
    pub smem_rw_pct: f64,
    pub dequant_alu_pct: f64,
    pub mma_math_pct: f64,
    pub barrier_epilogue_pct: f64,
}

impl GpuClockKernelBreakdown {
    pub fn from_counts(kernel_family: &str, c: [u64; 5]) -> Self {
        let total = c.iter().copied().fold(0u64, u64::saturating_add);
        let denom = (total.max(1)) as f64;
        Self {
            kernel_family: kernel_family.to_string(),
            gmem_wait_cycles: c[0],
            smem_rw_cycles: c[1],
            dequant_alu_cycles: c[2],
            mma_math_cycles: c[3],
            barrier_epilogue_cycles: c[4],
            total_cycles: total,
            gmem_wait_pct: (c[0] as f64 / denom) * 100.0,
            smem_rw_pct: (c[1] as f64 / denom) * 100.0,
            dequant_alu_pct: (c[2] as f64 / denom) * 100.0,
            mma_math_pct: (c[3] as f64 / denom) * 100.0,
            barrier_epilogue_pct: (c[4] as f64 / denom) * 100.0,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuClockBreakdown {
    pub total_gmem_wait_cycles: u64,
    pub total_smem_rw_cycles: u64,
    pub total_dequant_alu_cycles: u64,
    pub total_mma_math_cycles: u64,
    pub total_barrier_epilogue_cycles: u64,
    pub total_cycles: u64,
    pub gmem_wait_pct: f64,
    pub smem_rw_pct: f64,
    pub dequant_alu_pct: f64,
    pub mma_math_pct: f64,
    pub barrier_epilogue_pct: f64,
    pub per_kernel: Vec<GpuClockKernelBreakdown>,
}

impl GpuClockBreakdown {
    pub fn from_raw_families(raw: &[(&str, [u64; 5])]) -> Self {
        let mut sums = [0u64; 5];
        let mut per_kernel = Vec::with_capacity(raw.len());
        for (name, c) in raw {
            for i in 0..5 {
                sums[i] = sums[i].saturating_add(c[i]);
            }
            per_kernel.push(GpuClockKernelBreakdown::from_counts(name, *c));
        }
        let total = sums.iter().copied().fold(0u64, u64::saturating_add);
        let denom = (total.max(1)) as f64;
        Self {
            total_gmem_wait_cycles: sums[0],
            total_smem_rw_cycles: sums[1],
            total_dequant_alu_cycles: sums[2],
            total_mma_math_cycles: sums[3],
            total_barrier_epilogue_cycles: sums[4],
            total_cycles: total,
            gmem_wait_pct: (sums[0] as f64 / denom) * 100.0,
            smem_rw_pct: (sums[1] as f64 / denom) * 100.0,
            dequant_alu_pct: (sums[2] as f64 / denom) * 100.0,
            mma_math_pct: (sums[3] as f64 / denom) * 100.0,
            barrier_epilogue_pct: (sums[4] as f64 / denom) * 100.0,
            per_kernel,
        }
    }
}

/// Complete GPU deep sub-stage breakdown, pass boundary timings, dispatch counters,
/// `VK_KHR_shader_clock` intra-kernel cycles, and ISA metadata.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GpuDetailedProfile {
    pub device_name: String,
    pub num_layers: usize,
    pub seq_len: usize,
    pub timestamp_period_ns: f32,
    pub total_gpu_pass_us: f64,
    pub total_gpu_pass_ms: f64,
    pub total_layer_compute_us: f64,
    pub sub_stages: Vec<GpuSubStageMetric>,
    pub final_layer_sub_stages: Vec<GpuSubStageMetric>,
    pub boundary: GpuBoundaryMetrics,
    pub dispatch_telemetry: GpuDispatchTelemetry,
    pub isa_stats: Vec<PipelineIsaStats>,
    pub isa_inspection_note: Option<String>,
    #[serde(default)]
    pub clk_isa_stats: Vec<PipelineIsaStats>,
    #[serde(default)]
    pub shader_clock_breakdown: Option<GpuClockBreakdown>,
    #[serde(default)]
    pub shader_clock_note: Option<String>,
    #[serde(default)]
    pub allocated_vram_mib: f64,
    #[serde(default)]
    pub resident_layers_vram_mib: f64,
    #[serde(default)]
    pub scratch_vram_mib: f64,
    #[serde(default)]
    pub peak_vram_mib: f64,
    #[serde(default)]
    pub total_vram_mib: f64,
    #[serde(default)]
    pub roofline: Option<GpuRooflineSpec>,
    #[serde(default)]
    pub graph_vs_ungraphed: Option<GpuGraphPassDelta>,
    #[serde(default)]
    pub nvml_telemetry: Option<NvmlTelemetrySnapshot>,
}

impl GpuDetailedProfile {
    pub fn sub_stage(&self, name_substr: &str) -> Option<&GpuSubStageMetric> {
        self.sub_stages.iter().find(|s| s.name.contains(name_substr))
    }

    /// Merges `_clk` instrumented ISA stats onto `self.isa_stats` by `pipeline_name` and stores the full `_clk` list.
    pub fn merge_clk_isa_stats(&mut self, clk_stats: Vec<PipelineIsaStats>) {
        for prod in &mut self.isa_stats {
            if let Some(clk) = clk_stats
                .iter()
                .find(|c| c.pipeline_name == prod.pipeline_name)
            {
                prod.clk_vgpr_count = clk.vgpr_count;
                prod.clk_occupancy_pct = clk.occupancy_pct;
                prod.clk_local_spill_bytes = clk.local_spill_bytes;
            }
        }
        self.clk_isa_stats = clk_stats;
    }

    fn format_clk_attribution_summary(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        let mut compared_count = 0usize;
        for s in &self.isa_stats {
            if let (Some(cr), Some(co)) = (s.clk_vgpr_count, s.clk_occupancy_pct) {
                compared_count += 1;
                let pr = s.vgpr_count.map(|v| format!("{v}R")).unwrap_or_else(|| "?".to_string());
                let po = s.occupancy_pct.map(|v| format!("{v:.1}%")).unwrap_or_else(|| "?".to_string());
                let spill_note = s
                    .clk_local_spill_bytes
                    .filter(|&b| b > 0)
                    .map(|b| format!(", spill={b}B"))
                    .unwrap_or_default();
                let changed = s.vgpr_count != Some(cr)
                    || s.occupancy_pct.is_some_and(|v| (v - co).abs() > 0.05)
                    || s.clk_local_spill_bytes.unwrap_or(0) > 0;
                if changed {
                    parts.push(format!(
                        "{}: prod({}/{}) -> _clk({}R/{:.1}%{})",
                        s.pipeline_name, pr, po, cr, co, spill_note
                    ));
                }
            }
        }
        if parts.is_empty() {
            if compared_count > 0 {
                return Some(format!(
                    "all {} _clk kernels match prod regs/occupancy (0 deltas)",
                    compared_count
                ));
            }
            if !self.clk_isa_stats.is_empty() {
                for c in &self.clk_isa_stats {
                    if let (Some(cr), Some(co)) = (c.vgpr_count, c.occupancy_pct) {
                        parts.push(format!("{}: _clk({}R/{:.1}%)", c.pipeline_name, cr, co));
                    }
                }
            }
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" | "))
        }
    }

    pub fn format_ascii(&self) -> String {
        let mut out = String::new();
        out.push_str("\n========================================================================================================\n");
        out.push_str("                   GERu GPU DEEP SUB-STAGE PROFILER & HARDWARE ISA REPORT\n");
        out.push_str("========================================================================================================\n");
        out.push_str(&format!(
            "Device: {} | Layers: {} | SeqLen: {} | Tick Period: {:.3} ns\n",
            geru_format::sanitize_for_terminal(&self.device_name),
            self.num_layers,
            self.seq_len,
            self.timestamp_period_ns
        ));
        out.push_str(&format!(
            "Total GPU Pass: {:.3} ms ({:.1} us) | Layer Compute: {:.3} ms | H2D: {:.1} us | PoolNormL2: {:.1} us | D2H: {:.1} us\n",
            self.total_gpu_pass_ms,
            self.total_gpu_pass_us,
            self.total_layer_compute_us / 1000.0,
            self.boundary.h2d_upload_us,
            self.boundary.pool_norm_l2_us,
            self.boundary.d2h_readback_us,
        ));
        if self.boundary.host_dma_total_us > 0.0 || self.boundary.nvme_wait_total_us > 0.0 {
            out.push_str(&format!(
                "Host Streaming Telemetry: PCIe H2D DMA = {:.2} ms ({:.1} us) | NVMe Wait = {:.2} ms ({:.1} us)\n",
                self.boundary.host_dma_total_us / 1000.0,
                self.boundary.host_dma_total_us,
                self.boundary.nvme_wait_total_us / 1000.0,
                self.boundary.nvme_wait_total_us
            ));
        }
        if let Some(ref rf) = self.roofline {
            out.push_str(&format!(
                "GPU Hardware Roofline: SM {}.{} x {} SMs @ {:.0} MHz | Peak INT8={:.2} TOPS | FP16={:.2} TFLOP/s | FP32={:.2} TFLOP/s | {} BW={:.1} GB/s ({} MHz x {}-bit)\n",
                rf.cc_major,
                rf.cc_minor,
                rf.sm_count,
                rf.sm_clock_mhz,
                rf.peak_int8_tops,
                rf.peak_fp16_tflops,
                rf.peak_fp32_tflops,
                rf.mem_bw_label(),
                rf.peak_mem_bw_gb_s,
                rf.mem_clock_khz / 1000,
                rf.mem_bus_width_bits,
            ));
        }
        if let Some(ref nvml) = self.nvml_telemetry {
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
                "N/A".to_string()
            } else {
                nvml.throttle_labels.join(",")
            };
            out.push_str(&format!(
                "NVML Hardware Telemetry: SM Clock={} | Mem Clock={} | Power={} | Throttle={}\n",
                sm_str, mem_str, pwr_str, thr_str
            ));
        }
        if let Some(ref gd) = self.graph_vs_ungraphed {
            let g_clk = gd
                .graphed_sm_clock_mhz
                .map(|m| format!(" @ {} MHz", m))
                .unwrap_or_default();
            let ug_clk = gd
                .ungraphed_sm_clock_mhz
                .map(|m| format!(" @ {} MHz", m))
                .unwrap_or_default();
            let iso_str = match (
                gd.iso_clock_delta_ms,
                gd.iso_clock_overhead_pct,
                gd.graphed_sm_clock_mhz,
                gd.ungraphed_sm_clock_mhz,
            ) {
                (Some(ims), Some(ipct), Some(gc), Some(ugc)) if gc != ugc => {
                    format!(" | IsoClk Delta={:+.3} ms ({:+.2}% @ {} MHz)", ims, ipct, gc)
                }
                _ => String::new(),
            };
            out.push_str(&format!(
                "Graph vs Ungraphed Delta ({}t): cuGraphLaunch={:.3} ms{} | Ungraphed Profiled={:.3} ms{} | Delta={:+.3} ms ({:+.2}%){}\n",
                gd.seq_len,
                gd.graphed_pass_ms,
                g_clk,
                gd.ungraphed_profiled_pass_ms,
                ug_clk,
                gd.ungraphed_vs_graphed_delta_ms,
                gd.ungraphed_vs_graphed_overhead_pct,
                iso_str
            ));
        }
        if self.allocated_vram_mib > 0.0 || self.peak_vram_mib > 0.0 {
            out.push_str(&format!(
                "VRAM Usage: Engine Alloc {:.2} MiB (Layers {:.2} + Scratch/Meta {:.2}) | Process Peak {:.2} / {:.2} MiB\n",
                self.allocated_vram_mib,
                self.resident_layers_vram_mib,
                self.scratch_vram_mib,
                self.peak_vram_mib,
                self.total_vram_mib
            ));
        }
        out.push_str("--------------------------------------------------------------------------------------------------------\n");
        out.push_str("| Sub-Stage (Aggregated)         | Parent Bucket             | Duration (us) | Duration (ms) |   Share |\n");
        out.push_str("--------------------------------------------------------------------------------------------------------\n");
        for s in &self.sub_stages {
            out.push_str(&format!(
                "| {:<30} | {:<25} | {:>13.2} | {:>13.4} | {:>6.2}% |\n",
                s.name, s.parent_stage, s.duration_us, s.duration_ms, s.share_pct
            ));
        }
        let denom = self.total_gpu_pass_us.max(1e-9);
        for (bname, us) in [
            ("ext. h2d_upload", self.boundary.h2d_upload_us),
            ("ext. pool_norm_l2", self.boundary.pool_norm_l2_us),
            ("ext. d2h_readback", self.boundary.d2h_readback_us),
        ] {
            out.push_str(&format!(
                "| {:<30} | {:<25} | {:>13.2} | {:>13.4} | {:>6.2}% |\n",
                bname,
                "pass_boundary",
                us,
                us / 1000.0,
                (us / denom) * 100.0
            ));
        }
        out.push_str("--------------------------------------------------------------------------------------------------------\n");

        if !self.final_layer_sub_stages.is_empty() {
            out.push_str(&format!(
                "\n--- Final Layer (L-{}) Sub-Stage Split (Final-Layer N=1 Slicing) ---\n",
                1
            ));
            out.push_str("| Sub-Stage (Layer L-1)          | Duration (us) | Duration (ms) |   Share |\n");
            out.push_str("-------------------------------------------------------------------------\n");
            for s in &self.final_layer_sub_stages {
                if s.duration_us > 0.0
                    || s.name.contains("qkv_")
                    || s.name.contains("qknorm_")
                    || s.name.contains("ffn_")
                    || s.name.contains("attn_out_")
                {
                    out.push_str(&format!(
                        "| {:<30} | {:>13.2} | {:>13.4} | {:>6.2}% |\n",
                        s.name, s.duration_us, s.duration_ms, s.share_pct
                    ));
                }
            }
            out.push_str("-------------------------------------------------------------------------\n");
        }

        let dt = &self.dispatch_telemetry;
        let dead_pct = if dt.launched_workgroups > 0 {
            (dt.dead_or_padded_workgroups as f64 / dt.launched_workgroups as f64) * 100.0
        } else {
            0.0
        };
        out.push_str("\n--- GPU Dispatch & Workgroup Utilization Telemetry ---\n");
        out.push_str(&format!(
            "Total Dispatches: {} (CoopMat: {}, DP4A: {}, Fallback: {}) | Workgroups: Launched={}, Active={}, Dead/Padded={} ({:.2}%)\n",
            dt.total_dispatches,
            dt.coopmat_dispatches,
            dt.dp4a_dispatches,
            dt.fallback_dispatches,
            dt.launched_workgroups,
            dt.active_workgroups,
            dt.dead_or_padded_workgroups,
            dead_pct
        ));
        if !dt.per_pipeline.is_empty() {
            out.push_str("| Pipeline                           | Category | Dispatches | Launched WGs | Active WGs | Dead/Padded WGs |\n");
            out.push_str("-------------------------------------------------------------------------------------------------------------\n");
            for p in &dt.per_pipeline {
                out.push_str(&format!(
                    "| {:<34} | {:<8} | {:>10} | {:>12} | {:>10} | {:>15} |\n",
                    p.pipeline_name,
                    p.category,
                    p.dispatches,
                    p.launched_workgroups,
                    p.active_workgroups,
                    p.dead_or_padded_workgroups
                ));
            }
            out.push_str("-------------------------------------------------------------------------------------------------------------\n");
        }

        if let Some(ref clk) = self.shader_clock_breakdown {
            out.push_str("\n--- Intra-Kernel %clock / Shader Clock Breakdown (5-Bucket Attribution) ---\n");
            if let Some(ref note) = self.shader_clock_note {
                out.push_str(&format!("Note: {}\n", note));
            }
            if let Some(attr) = self.format_clk_attribution_summary() {
                out.push_str(&format!("_clk ISA Attribution: {}\n", attr));
            }
            out.push_str(&format!(
                "Aggregate 5-Bucket Shares (Total = {} cycles): gmem_wait={:.2}% | smem_rw={:.2}% | dequant_alu={:.2}% | mma_math={:.2}% | barrier_epilogue={:.2}%\n",
                clk.total_cycles,
                clk.gmem_wait_pct,
                clk.smem_rw_pct,
                clk.dequant_alu_pct,
                clk.mma_math_pct,
                clk.barrier_epilogue_pct
            ));
            out.push_str("| Kernel Family               |  gmem_wait |    smem_rw | dequant_alu |   mma_math | barrier_epilogue |   Total Cycles |\n");
            out.push_str("-----------------------------------------------------------------------------------------------------------------------\n");
            for k in &clk.per_kernel {
                out.push_str(&format!(
                    "| {:<27} | {:>9.2}% | {:>9.2}% | {:>10.2}% | {:>9.2}% | {:>15.2}% | {:>14} |\n",
                    k.kernel_family,
                    k.gmem_wait_pct,
                    k.smem_rw_pct,
                    k.dequant_alu_pct,
                    k.mma_math_pct,
                    k.barrier_epilogue_pct,
                    k.total_cycles
                ));
            }
            out.push_str(&format!(
                "| {:<27} | {:>9.2}% | {:>9.2}% | {:>10.2}% | {:>9.2}% | {:>15.2}% | {:>14} |\n",
                "TOTAL (INSTRUMENTED)",
                clk.gmem_wait_pct,
                clk.smem_rw_pct,
                clk.dequant_alu_pct,
                clk.mma_math_pct,
                clk.barrier_epilogue_pct,
                clk.total_cycles
            ));
            out.push_str("-----------------------------------------------------------------------------------------------------------------------\n");
        } else if let Some(ref note) = self.shader_clock_note {
            out.push_str("\n--- Intra-Kernel %clock / Shader Clock Breakdown ---\n");
            out.push_str(&format!("Note: {}\n", note));
        }

        out.push_str("\n--- Hardware ISA Introspection (VK_KHR_pipeline_executable_properties / CUDA Driver API; Prod vs _clk) ---\n");
        if let Some(ref note) = self.isa_inspection_note {
            out.push_str(&format!("Note: {}\n", note));
        }
        if !self.isa_stats.is_empty() {
            out.push_str("| Pipeline                           | SG | VGPRs | _clk Regs/Occ | SMEM (B) | Spill/Local (B) | Insts/Bin | Notes / Stats |\n");
            out.push_str("----------------------------------------------------------------------------------------------------------------------------------\n");
            for s in &self.isa_stats {
                let vgpr = s
                    .vgpr_count
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let clk_col = match (s.clk_vgpr_count, s.clk_occupancy_pct) {
                    (Some(r), Some(o)) => {
                        let sp = s
                            .clk_local_spill_bytes
                            .filter(|&b| b > 0)
                            .map(|b| format!(" !{b}B"))
                            .unwrap_or_default();
                        format!("{r}R/{o:.0}%{sp}")
                    }
                    (Some(r), None) => format!("{r}R"),
                    _ => "-".to_string(),
                };
                let smem = s
                    .shared_mem_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let spill = s
                    .local_spill_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let inst_bin = match (s.instruction_count, s.binary_size_bytes) {
                    (Some(i), Some(b)) => format!("{}/{}B", i, b),
                    (Some(i), None) => i.to_string(),
                    (None, Some(b)) => format!("{}B", b),
                    (None, None) => "-".to_string(),
                };
                let notes_joined: String =
                    format_isa_extra_notes(s, true).chars().take(180).collect();
                out.push_str(&format!(
                    "| {:<34} | {:>2} | {:>5} | {:>13} | {:>8} | {:>15} | {:>9} | {} |\n",
                    s.pipeline_name,
                    s.subgroup_size,
                    vgpr,
                    clk_col,
                    smem,
                    spill,
                    inst_bin,
                    notes_joined
                ));
            }
            out.push_str("----------------------------------------------------------------------------------------------------------------------------------\n");
        }
        out
    }

    pub fn format_markdown(&self, engine_label: &str) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "### GPU Deep Sub-Stage & Hardware ISA Profile: {} ({} Tokens, {} Layers)\n\n",
            engine_label, self.seq_len, self.num_layers
        ));
        md.push_str(&format!(
            "- **Device:** `{}` | **Tick Period:** `{:.3} ns` | **Total GPU Pass:** `{:.3} ms` | **Layer Compute:** `{:.3} ms`\n",
            geru_format::sanitize_for_terminal(&self.device_name),
            self.timestamp_period_ns,
            self.total_gpu_pass_ms,
            self.total_layer_compute_us / 1000.0
        ));
        md.push_str(&format!(
            "- **External Pass Boundaries:** `h2d_upload = {:.2} us` | `pool_norm_l2 = {:.2} us` | `d2h_readback = {:.2} us`",
            self.boundary.h2d_upload_us,
            self.boundary.pool_norm_l2_us,
            self.boundary.d2h_readback_us
        ));
        if self.boundary.host_dma_total_us > 0.0 || self.boundary.nvme_wait_total_us > 0.0 {
            md.push_str(&format!(
                " | `pcie_dma = {:.2} ms` | `nvme_wait = {:.2} ms`",
                self.boundary.host_dma_total_us / 1000.0,
                self.boundary.nvme_wait_total_us / 1000.0
            ));
        }
        md.push('\n');
        if let Some(ref rf) = self.roofline {
            md.push_str(&format!(
                "- **GPU Hardware Roofline:** `SM {}.{} x {} SMs @ {:.0} MHz` | `INT8 Peak = {:.2} TOPS` | `FP16 Peak = {:.2} TFLOP/s` | `FP32 Peak = {:.2} TFLOP/s` | `{} Peak BW = {:.1} GB/s ({} MHz x {}-bit)`\n",
                rf.cc_major,
                rf.cc_minor,
                rf.sm_count,
                rf.sm_clock_mhz,
                rf.peak_int8_tops,
                rf.peak_fp16_tflops,
                rf.peak_fp32_tflops,
                rf.mem_bw_label(),
                rf.peak_mem_bw_gb_s,
                rf.mem_clock_khz / 1000,
                rf.mem_bus_width_bits,
            ));
        }
        if let Some(ref nvml) = self.nvml_telemetry {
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
                "N/A".to_string()
            } else {
                nvml.throttle_labels.join(",")
            };
            md.push_str(&format!(
                "- **NVML Telemetry:** `SM = {}` | `Mem = {}` | `Power = {}` | `Throttle = {}`\n",
                sm_str, mem_str, pwr_str, thr_str
            ));
        }
        if let Some(ref gd) = self.graph_vs_ungraphed {
            let g_clk = gd
                .graphed_sm_clock_mhz
                .map(|m| format!(" @ {} MHz", m))
                .unwrap_or_default();
            let ug_clk = gd
                .ungraphed_sm_clock_mhz
                .map(|m| format!(" @ {} MHz", m))
                .unwrap_or_default();
            let iso_str = match (
                gd.iso_clock_delta_ms,
                gd.iso_clock_overhead_pct,
                gd.graphed_sm_clock_mhz,
                gd.ungraphed_sm_clock_mhz,
            ) {
                (Some(ims), Some(ipct), Some(gc), Some(ugc)) if gc != ugc => {
                    format!(", `IsoClk = {:+.3} ms` / `{:+.2}% @ {} MHz`", ims, ipct, gc)
                }
                _ => String::new(),
            };
            md.push_str(&format!(
                "- **Graph vs Ungraphed Delta (`{}t`):** `cuGraphLaunch = {:.3} ms{}` vs `Ungraphed Profiled = {:.3} ms{}` (`{:+.3} ms` / `{:+.2}%`{})\n",
                gd.seq_len,
                gd.graphed_pass_ms,
                g_clk,
                gd.ungraphed_profiled_pass_ms,
                ug_clk,
                gd.ungraphed_vs_graphed_delta_ms,
                gd.ungraphed_vs_graphed_overhead_pct,
                iso_str
            ));
        }
        if self.allocated_vram_mib > 0.0 || self.peak_vram_mib > 0.0 {
            md.push_str(&format!(
                "- **VRAM Usage:** Engine Alloc `{:.2} MiB` (`Layers {:.2}` + `Scratch/Meta {:.2}`) | Process Peak `{:.2} / {:.2} MiB`\n",
                self.allocated_vram_mib,
                self.resident_layers_vram_mib,
                self.scratch_vram_mib,
                self.peak_vram_mib,
                self.total_vram_mib
            ));
        }
        md.push('\n');

        md.push_str("| GPU Sub-Stage | Parent Bucket | Duration (us) | Duration (ms) | Share (%) |\n");
        md.push_str("|:---|:---|---:|---:|---:|\n");
        for s in &self.sub_stages {
            md.push_str(&format!(
                "| `{}` | `{}` | {:.2} | {:.4} | {:.2}% |\n",
                s.name, s.parent_stage, s.duration_us, s.duration_ms, s.share_pct
            ));
        }
        let denom = self.total_gpu_pass_us.max(1e-9);
        for (bname, us) in [
            ("ext. h2d_upload", self.boundary.h2d_upload_us),
            ("ext. pool_norm_l2", self.boundary.pool_norm_l2_us),
            ("ext. d2h_readback", self.boundary.d2h_readback_us),
        ] {
            md.push_str(&format!(
                "| `{}` | `pass_boundary` | {:.2} | {:.4} | {:.2}% |\n",
                bname,
                us,
                us / 1000.0,
                (us / denom) * 100.0
            ));
        }
        md.push('\n');

        let dt = &self.dispatch_telemetry;
        md.push_str(&format!(
            "- **Dispatch Counters:** `total = {}` (`coopmat = {}`, `dp4a = {}`, `fallback = {}`) | **Workgroups:** `launched = {}`, `active = {}`, `dead_or_padded = {}`\n\n",
            dt.total_dispatches,
            dt.coopmat_dispatches,
            dt.dp4a_dispatches,
            dt.fallback_dispatches,
            dt.launched_workgroups,
            dt.active_workgroups,
            dt.dead_or_padded_workgroups
        ));
        if !dt.per_pipeline.is_empty() {
            md.push_str("| Pipeline | Category | Dispatches | Launched WGs | Active WGs | Dead/Padded WGs |\n");
            md.push_str("|:---|:---|---:|---:|---:|---:|\n");
            for p in &dt.per_pipeline {
                md.push_str(&format!(
                    "| `{}` | `{}` | {} | {} | {} | {} |\n",
                    p.pipeline_name,
                    p.category,
                    p.dispatches,
                    p.launched_workgroups,
                    p.active_workgroups,
                    p.dead_or_padded_workgroups
                ));
            }
            md.push('\n');
        }

        if let Some(ref clk) = self.shader_clock_breakdown {
            md.push_str("#### Intra-Kernel `%clock` / Shader Clock Cycle Breakdown\n\n");
            if let Some(ref note) = self.shader_clock_note {
                md.push_str(&format!("- **Clock Telemetry:** {}\n", note));
            }
            if let Some(attr) = self.format_clk_attribution_summary() {
                md.push_str(&format!("- **`_clk` ISA Attribution:** `{}`\n", attr));
            }
            md.push_str(&format!(
                "- **Aggregate 5-Bucket Shares (`total = {}` cycles):** `gmem_wait = {:.2}%` | `smem_rw = {:.2}%` | `dequant_alu = {:.2}%` | `mma_math = {:.2}%` | `barrier_epilogue = {:.2}%`\n\n",
                clk.total_cycles,
                clk.gmem_wait_pct,
                clk.smem_rw_pct,
                clk.dequant_alu_pct,
                clk.mma_math_pct,
                clk.barrier_epilogue_pct
            ));
            md.push_str("| Kernel Family | `gmem_wait` (%) | `smem_rw` (%) | `dequant_alu` (%) | `mma_math` (%) | `barrier_epilogue` (%) | Total Cycles |\n");
            md.push_str("|:---|---:|---:|---:|---:|---:|---:|\n");
            for k in &clk.per_kernel {
                md.push_str(&format!(
                    "| `{}` | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {} |\n",
                    k.kernel_family,
                    k.gmem_wait_pct,
                    k.smem_rw_pct,
                    k.dequant_alu_pct,
                    k.mma_math_pct,
                    k.barrier_epilogue_pct,
                    k.total_cycles
                ));
            }
            md.push_str(&format!(
                "| **TOTAL** | **{:.2}%** | **{:.2}%** | **{:.2}%** | **{:.2}%** | **{:.2}%** | **{}** |\n\n",
                clk.gmem_wait_pct,
                clk.smem_rw_pct,
                clk.dequant_alu_pct,
                clk.mma_math_pct,
                clk.barrier_epilogue_pct,
                clk.total_cycles
            ));
        } else if let Some(ref note) = self.shader_clock_note {
            md.push_str(&format!("- **Clock Telemetry:** {}\n\n", note));
        }

        if let Some(ref note) = self.isa_inspection_note {
            md.push_str(&format!("- **ISA Inspection:** {}\n\n", note));
        }
        if !self.isa_stats.is_empty() {
            md.push_str("| Pipeline | Subgroup | VGPRs | `_clk` Regs/Occ | Shared Mem (B) | Spill/Local (B) | Inst / Binary | Raw Driver Stats / Notes |\n");
            md.push_str("|:---|---:|---:|---:|---:|---:|---:|:---|\n");
            for s in &self.isa_stats {
                let vgpr = s
                    .vgpr_count
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let clk_col = match (s.clk_vgpr_count, s.clk_occupancy_pct) {
                    (Some(r), Some(o)) => {
                        let sp = s
                            .clk_local_spill_bytes
                            .filter(|&b| b > 0)
                            .map(|b| format!(" !{b}B"))
                            .unwrap_or_default();
                        format!("{r}R / {o:.1}%{sp}")
                    }
                    (Some(r), None) => format!("{r}R"),
                    _ => "-".to_string(),
                };
                let smem = s
                    .shared_mem_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let spill = s
                    .local_spill_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let inst_bin = match (s.instruction_count, s.binary_size_bytes) {
                    (Some(i), Some(b)) => format!("{} / {} B", i, b),
                    (Some(i), None) => i.to_string(),
                    (None, Some(b)) => format!("{} B", b),
                    (None, None) => "-".to_string(),
                };
                let extra = format_isa_extra_notes(s, false);
                md.push_str(&format!(
                    "| `{}` | {} | {} | {} | {} | {} | {} | {} |\n",
                    s.pipeline_name,
                    s.subgroup_size,
                    vgpr,
                    clk_col,
                    smem,
                    spill,
                    inst_bin,
                    if extra.is_empty() { "-" } else { extra.as_str() }
                ));
            }
            md.push('\n');
        }
        md
    }
}

#[inline]
pub fn timestamp_delta_ticks(t0: u64, t1: u64, valid_bits: u32) -> u64 {
    if valid_bits == 0 {
        0
    } else if valid_bits >= 64 {
        t1.wrapping_sub(t0)
    } else {
        let mask = (1u64 << valid_bits) - 1;
        t1.wrapping_sub(t0) & mask
    }
}

pub struct GpuQueryProfiler {
    pub pool: VkQueryPool,
    pub max_layers: usize,
    pub query_capacity: u32,
    pub timestamp_period_ns: f32,
    pub timestamp_valid_bits: u32,
    host_buf: Vec<u64>,
}

// SAFETY: `VkQueryPool` is synchronized via command buffer fence completion before readback.
unsafe impl Send for GpuQueryProfiler {}
// SAFETY: Query pool readback requires exclusive/synchronized command-buffer fence completion.
unsafe impl Sync for GpuQueryProfiler {}

impl GpuQueryProfiler {
    /// Allocates a Vulkan timestamp query pool sized for `num_layers` assuming 64-bit counters.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `VkDevice` compatible with `fns`.
    pub unsafe fn new(
        device: VkDevice,
        fns: &DeviceFns,
        num_layers: usize,
        timestamp_period_ns: f32,
    ) -> Result<Self, String> {
        // SAFETY: `device` and `fns` are valid per caller contract.
        unsafe { Self::new_with_valid_bits(device, fns, num_layers, timestamp_period_ns, 64) }
    }

    /// Allocates a Vulkan timestamp query pool with explicit queue-family `timestamp_valid_bits` masking.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `VkDevice` compatible with `fns`.
    pub unsafe fn new_with_valid_bits(
        device: VkDevice,
        fns: &DeviceFns,
        num_layers: usize,
        timestamp_period_ns: f32,
        timestamp_valid_bits: u32,
    ) -> Result<Self, String> {
        let query_capacity = ((num_layers.max(1) as u32) * QUERIES_PER_LAYER)
            .saturating_add(PASS_BOUNDARY_QUERIES)
            .saturating_add(12);
        let ci = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_TIMESTAMP,
            queryCount: query_capacity,
            pipelineStatistics: 0,
        };
        let mut pool: VkQueryPool = ptr::null_mut();
        // SAFETY: `device`, `fns`, `&ci`, and `&mut pool` are valid for `vkCreateQueryPool`.
        unsafe {
            vk_check(
                (fns.create_query_pool)(device, &ci, ptr::null(), &mut pool),
                "vkCreateQueryPool",
            )?;
        }
        Ok(Self {
            pool,
            max_layers: num_layers,
            query_capacity,
            timestamp_period_ns: if timestamp_period_ns > 0.0 {
                timestamp_period_ns
            } else {
                1.0
            },
            timestamp_valid_bits,
            host_buf: vec![0u64; query_capacity as usize],
        })
    }

    /// Destroys the owned `VkQueryPool`.
    ///
    /// # Safety
    ///
    /// `device` must match `self.pool`, `fns` must be valid, and no pending GPU command buffers may reference `self.pool`.
    pub unsafe fn destroy(&mut self, device: VkDevice, fns: &DeviceFns) {
        if !self.pool.is_null() {
            // SAFETY: Caller guarantees `device` matches `self.pool` and all commands referencing it have completed.
            unsafe {
                (fns.destroy_query_pool)(device, self.pool, ptr::null());
            }
            self.pool = ptr::null_mut();
        }
    }

    /// Resets `[0..count.min(self.query_capacity))` timestamp queries on `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording primary command buffer belonging to the same device as `self.pool` and `fns`.
    #[inline]
    pub unsafe fn cmd_reset(&self, cmd: VkCommandBuffer, fns: &DeviceFns, count: u32) {
        // SAFETY: `cmd` is recording on the owning device and query count is clamped to `self.query_capacity`.
        unsafe {
            (fns.cmd_reset_query_pool)(cmd, self.pool, 0, count.min(self.query_capacity));
        }
    }

    /// Records a timestamp write into `query_idx` if within pool capacity.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer on the same device as `self.pool` and `fns`.
    #[inline]
    pub unsafe fn cmd_stamp(
        &self,
        cmd: VkCommandBuffer,
        fns: &DeviceFns,
        stage: VkFlags,
        query_idx: u32,
    ) {
        if query_idx < self.query_capacity {
            // SAFETY: `cmd` is recording on the owning device and `query_idx < self.query_capacity`.
            unsafe {
                (fns.cmd_write_timestamp)(cmd, stage, self.pool, query_idx);
            }
        }
    }

    /// Reads back all per-layer (`19` queries/layer = 18 sub-stage intervals + 1 layer-end marker)
    /// and pass-boundary (`PASS_BOUNDARY_QUERIES = 4`) GPU timestamps, rolling the 18 sub-stages
    /// losslessly into `Vec<LayerCycleProfile>` and populating a full `GpuDetailedProfile`.
    ///
    /// # Safety
    ///
    /// `device` and `fns` must match `self.pool`, and the recorded timestamp queries must have been submitted or completed.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn collect_per_layer_and_detailed(
        &mut self,
        device: VkDevice,
        fns: &DeviceFns,
        device_name: &str,
        num_layers: usize,
        seq_len: usize,
        tsc_ghz: f64,
        dma_ns_per_layer: &[f64],
        dispatch_telemetry: GpuDispatchTelemetry,
        isa_stats: Vec<PipelineIsaStats>,
        isa_inspection_note: Option<String>,
        shader_clock_breakdown: Option<GpuClockBreakdown>,
        shader_clock_note: Option<String>,
    ) -> (Vec<LayerCycleProfile>, GpuDetailedProfile) {
        let count = num_layers.min(self.max_layers);
        let boundary_base = (count as u32) * QUERIES_PER_LAYER;
        let used = (boundary_base + PASS_BOUNDARY_QUERIES).min(self.query_capacity);
        let empty_result = || {
            (
                vec![LayerCycleProfile::default(); num_layers],
                GpuDetailedProfile {
                    device_name: device_name.to_string(),
                    num_layers: count,
                    seq_len,
                    timestamp_period_ns: self.timestamp_period_ns,
                    dispatch_telemetry: dispatch_telemetry.clone(),
                    isa_stats: isa_stats.clone(),
                    isa_inspection_note: isa_inspection_note.clone(),
                    shader_clock_breakdown: shader_clock_breakdown.clone(),
                    shader_clock_note: shader_clock_note.clone(),
                    ..Default::default()
                },
            )
        };
        if used == 0 || self.pool.is_null() {
            return empty_result();
        }
        // SAFETY: `used <= self.query_capacity == self.host_buf.len()`, so `host_buf` fits `used` 64-bit timestamps.
        let res = unsafe {
            (fns.get_query_pool_results)(
                device,
                self.pool,
                0,
                used,
                (used as usize) * 8,
                self.host_buf.as_mut_ptr() as *mut _,
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if res != VK_SUCCESS {
            return empty_result();
        }

        let period = f64::from(self.timestamp_period_ns);
        let vb = self.timestamp_valid_bits;
        let mut sub_ns_per_layer = Vec::with_capacity(count);
        let mut layer_gpu_ns_vec = Vec::with_capacity(count);
        for l in 0..count {
            let b = l * (QUERIES_PER_LAYER as usize);
            let mut sub_ns = [0.0f64; SUB_STAGES_PER_LAYER];
            for i in 0..SUB_STAGES_PER_LAYER {
                let t0 = self.host_buf[b + i];
                let t1 = self.host_buf[b + i + 1];
                sub_ns[i] = (timestamp_delta_ticks(t0, t1, vb) as f64) * period;
            }
            sub_ns_per_layer.push(sub_ns);
            let layer_start = self.host_buf[b];
            let layer_end = self.host_buf[b + SUB_STAGES_PER_LAYER];
            layer_gpu_ns_vec
                .push((timestamp_delta_ticks(layer_start, layer_end, vb) as f64) * period);
        }

        let bb = boundary_base as usize;
        let (h2d_ns, pool_ns, d2h_ns) = if bb + (PASS_BOUNDARY_QUERIES as usize) <= (used as usize)
        {
            let t_h2d_0 = self.host_buf[bb];
            let t_h2d_1 = self.host_buf[bb + 1];
            let t_pool_end = self.host_buf[bb + 2];
            let t_d2h_end = self.host_buf[bb + 3];
            let pool_start = if count > 0 {
                self.host_buf[(count - 1) * (QUERIES_PER_LAYER as usize) + SUB_STAGES_PER_LAYER]
            } else {
                t_h2d_1
            };
            (
                (timestamp_delta_ticks(t_h2d_0, t_h2d_1, vb) as f64) * period,
                (timestamp_delta_ticks(pool_start, t_pool_end, vb) as f64) * period,
                (timestamp_delta_ticks(t_pool_end, t_d2h_end, vb) as f64) * period,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let (built_layers, mut detailed) = build_detailed_profile_from_ns(
            device_name,
            self.timestamp_period_ns,
            num_layers,
            seq_len,
            tsc_ghz,
            &sub_ns_per_layer,
            &layer_gpu_ns_vec,
            dma_ns_per_layer,
            &[],
            h2d_ns,
            pool_ns,
            d2h_ns,
            dispatch_telemetry,
            isa_stats,
            isa_inspection_note,
            shader_clock_breakdown,
            shader_clock_note,
        );
        detailed.num_layers = count;
        (built_layers, detailed)
    }
}

/// Builds per-layer `LayerCycleProfile`s and a full `GpuDetailedProfile` from raw
/// nanosecond intervals (`SUB_STAGES_PER_LAYER = 18` per layer + pass-boundary spans).
/// Shared between the Vulkan `VkQueryPool` profiler and the CUDA `cuEventElapsedTime` profiler.
#[allow(clippy::too_many_arguments)]
pub fn build_detailed_profile_from_ns(
    device_name: &str,
    timestamp_period_ns: f32,
    num_layers: usize,
    seq_len: usize,
    tsc_ghz: f64,
    sub_ns_per_layer: &[[f64; SUB_STAGES_PER_LAYER]],
    layer_gpu_ns: &[f64],
    dma_ns_per_layer: &[f64],
    nvme_wait_ns_per_layer: &[f64],
    h2d_ns: f64,
    pool_ns: f64,
    d2h_ns: f64,
    dispatch_telemetry: GpuDispatchTelemetry,
    isa_stats: Vec<PipelineIsaStats>,
    isa_inspection_note: Option<String>,
    shader_clock_breakdown: Option<GpuClockBreakdown>,
    shader_clock_note: Option<String>,
) -> (Vec<LayerCycleProfile>, GpuDetailedProfile) {
    let mut out = vec![LayerCycleProfile::default(); num_layers];
    let count = num_layers.min(sub_ns_per_layer.len());
    let mut detailed = GpuDetailedProfile {
        device_name: device_name.to_string(),
        num_layers: count,
        seq_len,
        timestamp_period_ns,
        dispatch_telemetry,
        isa_stats,
        isa_inspection_note,
        shader_clock_breakdown,
        shader_clock_note,
        ..Default::default()
    };
    let ns_to_tsc = tsc_ghz.max(0.1);
    let mut agg_sub_ns = [0.0f64; SUB_STAGES_PER_LAYER];
    let mut final_layer_sub_ns = [0.0f64; SUB_STAGES_PER_LAYER];
    let mut total_layer_gpu_ns = 0.0f64;
    let mut final_layer_gpu_ns = 0.0f64;

    for l in 0..count {
        let sub_ns = sub_ns_per_layer[l];
        let mut sub_cyc = [0u64; SUB_STAGES_PER_LAYER];
        for i in 0..SUB_STAGES_PER_LAYER {
            agg_sub_ns[i] += sub_ns[i];
            sub_cyc[i] = (sub_ns[i] * ns_to_tsc).round() as u64;
        }
        if l + 1 == count {
            final_layer_sub_ns = sub_ns;
        }
        let dma_cyc = dma_ns_per_layer
            .get(l)
            .map(|&ns| (ns * ns_to_tsc).round() as u64)
            .unwrap_or(0);
        let nvme_cyc = nvme_wait_ns_per_layer
            .get(l)
            .map(|&ns| (ns * ns_to_tsc).round() as u64)
            .unwrap_or(0);
        let l_ns = layer_gpu_ns
            .get(l)
            .copied()
            .unwrap_or_else(|| sub_ns.iter().sum());
        total_layer_gpu_ns += l_ns;
        if l + 1 == count {
            final_layer_gpu_ns = l_ns;
        }
        out[l] = LayerCycleProfile {
            prefetch_cycles: dma_cyc + nvme_cyc + sub_cyc[0],
            attn_norm_cycles: sub_cyc[1],
            qkv_cycles: sub_cyc[2] + sub_cyc[3],
            rope_cycles: sub_cyc[4] + sub_cyc[5],
            gqa_cycles: sub_cyc[6],
            attn_out_cycles: sub_cyc[7] + sub_cyc[8] + sub_cyc[9],
            residual_norm_cycles: sub_cyc[10] + sub_cyc[11],
            ffn_cycles: sub_cyc[12] + sub_cyc[13] + sub_cyc[14],
            ffn_residual_cycles: sub_cyc[15] + sub_cyc[16],
            evict_cycles: sub_cyc[17],
            total_cycles: dma_cyc + nvme_cyc + (l_ns * ns_to_tsc).round() as u64,
        };
    }

    let host_dma_total_ns: f64 = dma_ns_per_layer.iter().sum();
    let nvme_wait_total_ns: f64 = nvme_wait_ns_per_layer.iter().sum();
    let h2d_us = h2d_ns / 1000.0;
    let pool_us = pool_ns / 1000.0;
    let d2h_us = d2h_ns / 1000.0;
    let total_layer_us = total_layer_gpu_ns / 1000.0;
    let total_pass_us = total_layer_us + h2d_us + pool_us + d2h_us;
    let pass_denom = total_pass_us.max(1e-9);
    let final_denom = (final_layer_gpu_ns / 1000.0).max(1e-9);

    detailed.total_gpu_pass_us = total_pass_us;
    detailed.total_gpu_pass_ms = total_pass_us / 1000.0;
    detailed.total_layer_compute_us = total_layer_us;
    detailed.boundary = GpuBoundaryMetrics {
        h2d_upload_us: h2d_us,
        pool_norm_l2_us: pool_us,
        d2h_readback_us: d2h_us,
        host_dma_total_us: host_dma_total_ns / 1000.0,
        nvme_wait_total_us: nvme_wait_total_ns / 1000.0,
    };
    detailed.sub_stages = (0..SUB_STAGES_PER_LAYER)
        .map(|i| {
            let (name, parent) = GPU_SUB_STAGE_DEFS[i];
            let us = agg_sub_ns[i] / 1000.0;
            GpuSubStageMetric {
                name: name.to_string(),
                parent_stage: parent.to_string(),
                duration_us: us,
                duration_ms: us / 1000.0,
                share_pct: (us / pass_denom) * 100.0,
            }
        })
        .collect();
    if count > 0 {
        detailed.final_layer_sub_stages = (0..SUB_STAGES_PER_LAYER)
            .map(|i| {
                let (name, parent) = GPU_SUB_STAGE_DEFS[i];
                let us = final_layer_sub_ns[i] / 1000.0;
                GpuSubStageMetric {
                    name: name.to_string(),
                    parent_stage: parent.to_string(),
                    duration_us: us,
                    duration_ms: us / 1000.0,
                    share_pct: (us / final_denom) * 100.0,
                }
            })
            .collect();
    }
    (out, detailed)
}

/// Queries live device-local VRAM `(total_bytes, used_bytes, budget_free_bytes)` via NVML (if loaded)
/// and `VK_EXT_memory_budget` (`vkGetPhysicalDeviceMemoryProperties2`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn query_vram_usage(
    inst_fns: &InstanceFns,
    pdev: VkPhysicalDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    has_mem_budget_ext: bool,
    nvml: Option<&NvmlMonitor>,
) -> (u64, u64, u64) {
    let mut budget = VkPhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mp2 = VkPhysicalDeviceMemoryProperties2 {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        pNext: if has_mem_budget_ext {
            (&mut budget as *mut VkPhysicalDeviceMemoryBudgetPropertiesEXT) as *mut _
        } else {
            ptr::null_mut()
        },
        memoryProperties: VkPhysicalDeviceMemoryProperties::default(),
    };
    // SAFETY: valid Vulkan instance + physical device + sType chain.
    unsafe {
        (inst_fns.get_physical_device_memory_properties2)(pdev, &mut mp2);
    }

    let mut total_local = 0u64;
    let mut vk_used = 0u64;
    let mut vk_budget = 0u64;
    for i in 0..(mem_props.memoryHeapCount as usize).min(16) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
            // Pick primary large DEVICE_LOCAL heap (> 512 MiB) rather than 214 MiB BAR heap
            if mem_props.memoryHeaps[i].size > total_local {
                total_local = mem_props.memoryHeaps[i].size;
                if has_mem_budget_ext {
                    vk_used = budget.heapUsage[i];
                    vk_budget = budget.heapBudget[i];
                }
            }
        }
    }

    if let Some(nv) = nvml {
        if let Some((nv_total, nv_used, nv_free)) = nv.query_vram_bytes() {
            return (nv_total, nv_used.max(vk_used), nv_free);
        }
    }
    let free = vk_budget.saturating_sub(vk_used);
    (total_local, vk_used, free)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::pipelines::{PipelineInternalReprSummary, PipelineIsaStatistic};

    #[test]
    fn gpu_arch_peak_rates_covers_turing_through_blackwell_and_skus() {
        assert!(gpu_arch_peak_rates(0, 0, None).is_none());

        // Pascal 6.0 (GP100) vs 6.1 (GP102/104/106)
        let p100 = gpu_arch_peak_rates(6, 0, Some("Tesla P100-PCIE-16GB")).unwrap();
        assert_eq!((p100.int8_ops_per_sm_clk, p100.fp16_ops_per_sm_clk, p100.fp32_ops_per_sm_clk), (128.0, 256.0, 128.0));
        let p40 = gpu_arch_peak_rates(6, 1, Some("NVIDIA GeForce GTX 1080 Ti")).unwrap();
        assert_eq!((p40.int8_ops_per_sm_clk, p40.fp16_ops_per_sm_clk, p40.fp32_ops_per_sm_clk), (1024.0, 4.0, 256.0));

        // SM 7.5: consumer (RTX 2060 SUPER) vs Tesla T4
        let rtx2060s = gpu_arch_peak_rates(7, 5, Some("NVIDIA GeForce RTX 2060 SUPER")).unwrap();
        assert_eq!((rtx2060s.int8_ops_per_sm_clk, rtx2060s.fp16_ops_per_sm_clk, rtx2060s.fp32_ops_per_sm_clk), (2048.0, 512.0, 128.0));
        let t4 = gpu_arch_peak_rates(7, 5, Some("Tesla T4")).unwrap();
        assert_eq!((t4.int8_ops_per_sm_clk, t4.fp16_ops_per_sm_clk, t4.fp32_ops_per_sm_clk), (2048.0, 1024.0, 128.0));

        // SM 8.0 (A100)
        let a100 = gpu_arch_peak_rates(8, 0, Some("NVIDIA A100-SXM4-80GB")).unwrap();
        assert_eq!((a100.int8_ops_per_sm_clk, a100.fp16_ops_per_sm_clk, a100.fp32_ops_per_sm_clk), (4096.0, 2048.0, 128.0));

        // SM 8.6: consumer (RTX 3090) vs datacenter/workstation (A40, RTX A6000, A10, A16)
        let rtx3090 = gpu_arch_peak_rates(8, 6, Some("NVIDIA GeForce RTX 3090")).unwrap();
        assert_eq!((rtx3090.int8_ops_per_sm_clk, rtx3090.fp16_ops_per_sm_clk, rtx3090.fp32_ops_per_sm_clk), (2048.0, 512.0, 256.0));
        for dc in ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA A10G", "NVIDIA A16"] {
            let r = gpu_arch_peak_rates(8, 6, Some(dc)).unwrap();
            assert_eq!((r.int8_ops_per_sm_clk, r.fp16_ops_per_sm_clk, r.fp32_ops_per_sm_clk), (2048.0, 1024.0, 256.0), "SKU={dc}");
        }

        // SM 8.7 (Orin)
        let orin = gpu_arch_peak_rates(8, 7, Some("NVIDIA Jetson AGX Orin")).unwrap();
        assert_eq!((orin.int8_ops_per_sm_clk, orin.fp16_ops_per_sm_clk, orin.fp32_ops_per_sm_clk), (2048.0, 1024.0, 256.0));

        // SM 8.9: consumer (RTX 4090) vs datacenter (L4, L40S)
        let rtx4090 = gpu_arch_peak_rates(8, 9, Some("NVIDIA GeForce RTX 4090")).unwrap();
        assert_eq!((rtx4090.int8_ops_per_sm_clk, rtx4090.fp16_ops_per_sm_clk, rtx4090.fp32_ops_per_sm_clk), (2048.0, 512.0, 256.0));
        for dc in ["NVIDIA L4", "NVIDIA L40", "NVIDIA L40S"] {
            let r = gpu_arch_peak_rates(8, 9, Some(dc)).unwrap();
            assert_eq!((r.int8_ops_per_sm_clk, r.fp16_ops_per_sm_clk, r.fp32_ops_per_sm_clk), (2048.0, 1024.0, 256.0), "SKU={dc}");
        }

        // SM 9.0 (Hopper H100)
        let h100 = gpu_arch_peak_rates(9, 0, Some("NVIDIA H100 SXM5 80GB")).unwrap();
        assert_eq!((h100.int8_ops_per_sm_clk, h100.fp16_ops_per_sm_clk, h100.fp32_ops_per_sm_clk), (8192.0, 4096.0, 256.0));

        // SM 10.0..11.x (Blackwell datacenter B100/B200)
        let b200 = gpu_arch_peak_rates(10, 0, Some("NVIDIA B200")).unwrap();
        assert_eq!((b200.int8_ops_per_sm_clk, b200.fp16_ops_per_sm_clk, b200.fp32_ops_per_sm_clk), (16384.0, 8192.0, 256.0));
        let sm11 = gpu_arch_peak_rates(11, 0, None).unwrap();
        assert_eq!((sm11.int8_ops_per_sm_clk, sm11.fp16_ops_per_sm_clk, sm11.fp32_ops_per_sm_clk), (16384.0, 8192.0, 256.0));

        // SM >= 12.0 (Consumer Blackwell RTX 5090)
        let rtx5090 = gpu_arch_peak_rates(12, 0, Some("NVIDIA GeForce RTX 5090")).unwrap();
        assert_eq!((rtx5090.int8_ops_per_sm_clk, rtx5090.fp16_ops_per_sm_clk, rtx5090.fp32_ops_per_sm_clk), (2048.0, 512.0, 256.0));
    }

    #[test]
    fn graph_vs_ungraphed_delta_renders_clocks_and_isoclk() {
        let gp = GpuDetailedProfile {
            device_name: "NVIDIA GeForce RTX 2060 SUPER".to_string(),
            num_layers: 36,
            seq_len: 32,
            graph_vs_ungraphed: Some(GpuGraphPassDelta {
                seq_len: 32,
                graphed_pass_ms: 1.90,
                ungraphed_profiled_pass_ms: 1.80,
                ungraphed_vs_graphed_delta_ms: -0.10,
                ungraphed_vs_graphed_overhead_pct: -5.26,
                graphed_sm_clock_mhz: Some(1470),
                ungraphed_sm_clock_mhz: Some(1920),
                iso_clock_delta_ms: Some(0.451),
                iso_clock_overhead_pct: Some(23.74),
            }),
            ..Default::default()
        };
        let ascii = gp.format_ascii();
        let md = gp.format_markdown("Harrier CUDA");
        assert!(ascii.contains("cuGraphLaunch=1.900 ms @ 1470 MHz"));
        assert!(ascii.contains("Ungraphed Profiled=1.800 ms @ 1920 MHz"));
        assert!(ascii.contains("IsoClk Delta=+0.451 ms (+23.74% @ 1470 MHz)"));
        assert!(md.contains("`cuGraphLaunch = 1.900 ms @ 1470 MHz`"));
        assert!(md.contains("`Ungraphed Profiled = 1.800 ms @ 1920 MHz`"));
        assert!(md.contains("`IsoClk = +0.451 ms` / `+23.74% @ 1470 MHz`"));
    }

    #[test]
    fn sku_rates_mem_bw_label_timestamp_wrap_and_clock_headers() {
        let titan = gpu_arch_peak_rates(7, 5, Some("NVIDIA TITAN RTX")).unwrap();
        assert_eq!((titan.int8_ops_per_sm_clk, titan.fp16_ops_per_sm_clk), (2048.0, 1024.0));
        let quadro = gpu_arch_peak_rates(7, 5, Some("Quadro RTX 6000")).unwrap();
        assert_eq!((quadro.int8_ops_per_sm_clk, quadro.fp16_ops_per_sm_clk), (2048.0, 1024.0));
        let gtx = gpu_arch_peak_rates(7, 5, Some("NVIDIA GeForce GTX 1660")).unwrap();
        assert_eq!((gtx.int8_ops_per_sm_clk, gtx.fp16_ops_per_sm_clk), (512.0, 256.0));
        let tu116 = gpu_arch_peak_rates(7, 5, Some("TU116")).unwrap();
        assert_eq!((tu116.int8_ops_per_sm_clk, tu116.fp16_ops_per_sm_clk), (512.0, 256.0));
        let orin_no_name = gpu_arch_peak_rates(8, 7, None).unwrap();
        assert_eq!((orin_no_name.int8_ops_per_sm_clk, orin_no_name.fp16_ops_per_sm_clk), (2048.0, 1024.0));

        assert_eq!(
            GpuRooflineSpec::from_hw(8, 0, 108, 1410.0, 1_215_000, 5120, Some("A100"))
                .unwrap()
                .mem_bw_label(),
            "HBM"
        );
        assert_eq!(
            GpuRooflineSpec::from_hw(12, 0, 170, 2400.0, 14_000_000, 512, Some("RTX 5090"))
                .unwrap()
                .mem_bw_label(),
            "GDDR7"
        );
        assert_eq!(
            GpuRooflineSpec::from_hw(8, 7, 16, 1300.0, 3_200_000, 256, None)
                .unwrap()
                .mem_bw_label(),
            "LPDDR"
        );
        assert_eq!(
            GpuRooflineSpec::from_hw(8, 6, 82, 1695.0, 9_501_000, 384, Some("RTX 3090"))
                .unwrap()
                .mem_bw_label(),
            "GDDR6X"
        );
        assert_eq!(
            GpuRooflineSpec::from_hw(7, 5, 34, 1650.0, 7_000_000, 256, Some("RTX 2060 SUPER"))
                .unwrap()
                .mem_bw_label(),
            "GDDR6"
        );

        assert_eq!(timestamp_delta_ticks(10, 25, 0), 0);
        assert_eq!(timestamp_delta_ticks(u64::MAX - 9, 5, 64), 15);
        assert_eq!(timestamp_delta_ticks((1u64 << 36) - 10, 15, 36), 25);

        let gp = GpuDetailedProfile {
            device_name: "NVIDIA RTX".to_string(),
            num_layers: 1,
            seq_len: 16,
            roofline: GpuRooflineSpec::from_hw(8, 6, 82, 1695.0, 9_501_000, 384, Some("RTX 3090")),
            shader_clock_breakdown: Some(GpuClockBreakdown::from_raw_families(&[(
                "gemm_qkv_imma",
                [10, 20, 30, 40, 50],
            )])),
            isa_stats: vec![PipelineIsaStats {
                pipeline_name: "gemm_qkv".to_string(),
                vgpr_count: Some(48),
                occupancy_pct: Some(50.0),
                raw_statistics: vec![
                    PipelineIsaStatistic {
                        name: "Binary Size".to_string(),
                        description: "".to_string(),
                        value: "1024".to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "Barriers".to_string(),
                        description: "".to_string(),
                        value: "2".to_string(),
                    },
                ],
                internal_reprs: vec![PipelineInternalReprSummary {
                    name: "PTX".to_string(),
                    description: "".to_string(),
                    is_text: true,
                    data_size: 42,
                    preview: "mov".to_string(),
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let ascii = gp.format_ascii();
        let md = gp.format_markdown("Probe");
        assert!(ascii.contains("%clock"));
        assert!(!ascii.contains("%clock64"));
        assert!(md.contains("%clock"));
        assert!(!md.contains("%clock64"));
        assert!(ascii.contains("GDDR6X BW="));
        assert!(md.contains("GDDR6X Peak BW"));
        assert!(ascii.contains("Barriers=2"));
        assert!(md.contains("Barriers=2"));
        assert!(!ascii.contains("Binary Size=1024"));
        assert!(!md.contains("Binary Size=1024"));
        assert!(ascii.contains("[PTX: mov]"));
        assert!(!md.contains("[PTX: mov]"));
    }
}
