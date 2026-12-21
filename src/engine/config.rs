// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Engine configuration, telemetry counters, pinned norm layout, and GeruEngine state.

use std::path::Path;
use crate::attention::AttentionMask;
use crate::attention::RopeTable;
use crate::error::GeruError;
use crate::gguf::GgufModel;
use crate::memory::LayerWeightGuard;
use crate::memory::MemoryMappedModel;
use crate::scratchpad::EphemeralKvScratchpad;
use crate::scratchpad::VocabEmbedder;
use crate::tokenizer::GgufTokenizer;
use crate::types::DevicePreference;
use crate::types::GgmlType;
use crate::types::TensorDesc;

use super::encoder::{PinnedEncoderGlobals};

#[inline]
pub(super) fn rowq8_enabled() -> bool {
    crate::geru_env::rowq8_enabled()
}

/// Carves three disjoint sub-slices `(v_hm_f32, k_hm_bf16, q_bf16)` out of dead `normed`
/// arena storage without allocating or resizing (`0` extra Peak RAM).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn split_normed_for_hm_bf16<'a>(
    normed: &'a mut [f32],
    q_rows: usize,
    kv_len: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Option<(&'a mut [f32], &'a mut [u16], &'a mut [u16])> {
    let layout = crate::attention::hm_bf16_normed_layout(q_rows, kv_len, q_dim, kv_dim)?;
    if normed.len() < layout.total_f32 {
        return None;
    }
    let (v_hm_f32, rest) = normed[..layout.total_f32].split_at_mut(layout.v_f32_len);
    let (k_f32_buf, q_f32_buf) = rest.split_at_mut(layout.k_f32_len);
    // SAFETY: `f32` is 4-byte aligned (>= `u16` 2-byte alignment) and initialized,
    // and `k_f32_buf` / `q_f32_buf` are disjoint exclusive borrows of `normed` with `len * 2 >= *_u16_len`.
    // Reusing dead F32 arena space as BF16 avoids extra heap allocations on the attention prefill path.
    let k_hm_bf16 = unsafe {
        std::slice::from_raw_parts_mut(k_f32_buf.as_mut_ptr() as *mut u16, layout.k_u16_len)
    };
    // SAFETY: Disjoint from `k_hm_bf16` and `v_hm_f32`; `q_f32_buf` has 4-byte alignment and `>= q_u16_len` u16 capacity.
    let q_bf16 = unsafe {
        std::slice::from_raw_parts_mut(q_f32_buf.as_mut_ptr() as *mut u16, layout.q_u16_len)
    };
    Some((v_hm_f32, k_hm_bf16, q_bf16))
}

/// Carves two disjoint sub-slices `(v_hm_f32, k_hm_f32)` out of dead `normed`
/// arena storage without allocating or resizing (`0` extra Peak RAM).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn split_normed_for_hm_f32<'a>(
    normed: &'a mut [f32],
    kv_len: usize,
    kv_dim: usize,
) -> Option<(&'a mut [f32], &'a mut [f32])> {
    let half = crate::attention::kv_hm_stride_toks(kv_len).checked_mul(kv_dim)?;
    let total = half.checked_mul(2)?;
    if normed.len() < total {
        return None;
    }
    let (v_hm_f32, k_hm_f32) = normed[..total].split_at_mut(half);
    Some((v_hm_f32, k_hm_f32))
}

/// Carves two disjoint sub-slices `(v_hm_f32, k_hm_f16)` out of dead `normed`
/// arena storage without allocating or resizing (`0` extra Peak RAM).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn split_normed_for_hm_f16<'a>(
    normed: &'a mut [f32],
    kv_len: usize,
    kv_dim: usize,
) -> Option<(&'a mut [f32], &'a mut [u16])> {
    let v_f32_len = crate::attention::kv_hm_stride_toks(kv_len).checked_mul(kv_dim)?;
    let k_f32_len = v_f32_len.div_ceil(2);
    let total = v_f32_len.checked_add(k_f32_len)?;
    if normed.len() < total {
        return None;
    }
    let (v_hm_f32, k_f32_buf) = normed[..total].split_at_mut(v_f32_len);
    // SAFETY: `f32` is 4-byte aligned (>= `u16` 2-byte alignment), `k_f32_buf` is disjoint from `v_hm_f32`,
    // and `k_f32_buf.len() * 2 >= v_f32_len` gives exact exclusive `u16` capacity for `k_hm_f16`.
    let k_hm_f16 = unsafe {
        std::slice::from_raw_parts_mut(k_f32_buf.as_mut_ptr() as *mut u16, v_f32_len)
    };
    Some((v_hm_f32, k_hm_f16))
}

/// Returns the packed tetrad-panel rowq8 view of `desc` (serving it zero-copy
/// from `RequantCache` when `<model>.geru` is engaged, or building it once on
/// first touch into the engine instance's `rowq8_cache` for native Q8_0 GGUFs),
/// or `None` when the lane is disabled or dims are ineligible.
#[allow(clippy::too_many_arguments)]
pub(super) fn rowq8_for(
    guard: &LayerWeightGuard,
    desc: &TensorDesc,
    in_dim: usize,
    out_dim: usize,
    num_threads: usize,
) -> Result<Option<std::sync::Arc<crate::kernels::Rowq8PairWeights>>, GeruError> {
    if in_dim % 32 != 0 || out_dim % 4 != 0 {
        return Ok(None);
    }
    if let Some(cache) = guard.requant() {
        if rowq8_enabled() || cache.is_standalone() {
            if let Some(rq) = cache.lookup_rowq8(desc.abs_file_offset) {
                if rq.in_dim == in_dim && rq.out_dim == out_dim {
                    return Ok(Some(std::sync::Arc::clone(rq)));
                }
            }
            if cache.is_standalone() && cache.has_gpu_tc_rowq8_spec(desc.abs_file_offset) {
                let key = (
                    desc.abs_file_offset,
                    desc.byte_len,
                    in_dim as u64,
                    out_dim as u64,
                );
                if let Some(rq) = guard.model().rowq8_get(guard.layer_idx, &key) {
                    if rq.in_dim == in_dim && rq.out_dim == out_dim {
                        return Ok(Some(rq));
                    }
                }
                if let Some(rq) = cache.repack_gpu_tc_rowq8_for_cpu(desc.abs_file_offset)? {
                    if rq.in_dim == in_dim && rq.out_dim == out_dim {
                        guard.model().rowq8_insert(
                            guard.layer_idx,
                            guard.layer_offset(),
                            guard.layer_bytes(),
                            guard.requant_span(),
                            key,
                            std::sync::Arc::clone(&rq),
                        );
                        return Ok(Some(rq));
                    }
                }
            }
            if cache.is_standalone()
                && (cache.lookup_blockq8(desc.abs_file_offset).is_some()
                    || cache.has_gpu_tc_blockq8_spec(desc.abs_file_offset)
                    || cache.lookup_unified(desc.abs_file_offset).is_some())
            {
                return Ok(None);
            }
        }
    }
    if !rowq8_enabled() || desc.ggml_type != GgmlType::Q8_0 {
        return Ok(None);
    }
    let key = (
        desc.abs_file_offset,
        desc.byte_len,
        in_dim as u64,
        out_dim as u64,
    );
    if let Some(rq) = guard.model().rowq8_get(guard.layer_idx, &key) {
        return Ok(Some(rq));
    }
    if guard.model().layers() > 0 {
        return Ok(None);
    }
    let bytes = guard.tensor_slice(desc)?;
    let rq = crate::kernels::requant_q8_0_to_rowq8_panel(
        bytes,
        in_dim,
        out_dim,
        &desc.name,
        num_threads,
    )?;
    let rq = std::sync::Arc::new(rq);
    guard.model().rowq8_insert(
        guard.layer_idx,
        guard.layer_offset(),
        guard.layer_bytes(),
        guard.requant_span(),
        key,
        std::sync::Arc::clone(&rq),
    );
    Ok(Some(rq))
}

/// Returns the packed pre-biased block-scaled tetrad-panel `Blockq8` view of `desc`
/// (`ffn_gate` / `ffn_up` served zero-copy from `<model>.geru` `RequantCache`, or lazily repacked
/// into bounded `blockq8_tensors` per layer under bounded `--max-ram-mb` CPU residency),
/// or `None` when the lane is disabled, dims are ineligible, or the model has no `.geru` view.
#[inline]
pub(super) fn blockq8_for(
    guard: &LayerWeightGuard,
    desc: &TensorDesc,
    in_dim: usize,
    out_dim: usize,
) -> Option<std::sync::Arc<crate::kernels::Blockq8PanelWeights>> {
    if in_dim % 32 != 0 || out_dim % 4 != 0 {
        return None;
    }
    let cache = guard.requant()?;
    if !rowq8_enabled() && !cache.is_standalone() {
        return None;
    }
    if let Some(bq) = cache.lookup_blockq8(desc.abs_file_offset) {
        if bq.in_dim == in_dim && bq.out_dim == out_dim {
            return Some(std::sync::Arc::clone(bq));
        }
    }
    if cache.is_standalone() && cache.has_gpu_tc_blockq8_spec(desc.abs_file_offset) {
        let key = (desc.abs_file_offset, in_dim as u64, out_dim as u64, 0u64);
        if let Some(bq) = guard.model().blockq8_get(guard.layer_idx, &key) {
            return Some(bq);
        }
        if let Ok(Some((primary, partner_opt))) =
            cache.repack_gpu_tc_blockq8_for_cpu(desc.abs_file_offset)
        {
            let mut to_insert = Vec::with_capacity(2);
            if primary.in_dim == in_dim && primary.out_dim == out_dim {
                to_insert.push((key, std::sync::Arc::clone(&primary)));
            }
            if let Some((p_off, p_bq)) = partner_opt {
                let p_key = (p_off, p_bq.in_dim as u64, p_bq.out_dim as u64, 0u64);
                to_insert.push((p_key, p_bq));
            }
            if !to_insert.is_empty() {
                guard.model().blockq8_insert(
                    guard.layer_idx,
                    guard.layer_offset(),
                    guard.layer_bytes(),
                    guard.requant_span(),
                    &to_insert,
                );
            }
            if primary.in_dim == in_dim && primary.out_dim == out_dim {
                return Some(primary);
            }
        }
    }
    None
}

/// Returns the zero-copy `UnifiedI8RowWeights` view of `desc` (`UnifiedI8Row` `10` or `UnifiedI8RowG128Aux` `11`),
/// or `None` when not a standalone `.geru` unified tensor or dims don't match.
#[inline]
pub(super) fn unified_for(
    guard: &LayerWeightGuard,
    desc: &TensorDesc,
    in_dim: usize,
    out_dim: usize,
) -> Option<std::sync::Arc<crate::kernels::UnifiedI8RowWeights>> {
    if in_dim % 32 != 0 || out_dim % 16 != 0 {
        return None;
    }
    let cache = guard.requant()?;
    let uw = cache.lookup_unified(desc.abs_file_offset)?;
    if uw.in_dim == in_dim && uw.out_dim == out_dim {
        Some(std::sync::Arc::clone(uw))
    } else {
        None
    }
}

/// Execution configuration for `GeruEngine`.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Number of worker threads for parallel GEMV / GEMM.
    pub num_threads: usize,
    /// Target Matryoshka dimension truncation (e.g. 256, 512, 1024, 2560).
    pub mrl_dim: Option<usize>,
    /// F16 requant auto-dispatch override (`None` = consult `GERU_F16_REQUANT`,
    /// default on for F16 models). `Some(false)` keeps the native
    /// convert-based F16 path; `Some(true)` forces the requant attempt.
    pub f16_requant: Option<bool>,
    /// Attention mask controlling token visibility (defaults to `Causal`).
    pub attention_mask: AttentionMask,
    /// Optional process-total GPU VRAM ceiling in MiB (`None` = `auto`, overrides `GERU_MAX_VRAM_MB`).
    pub max_vram_mb: Option<u64>,
    /// Ring-buffer lookahead slot count (`2..=MAX_STREAM_SLOTS`) when streaming layers.
    /// `None` uses `GERU_STREAM_SLOTS` or [`crate::memory::DEFAULT_STREAM_SLOTS`].
    pub stream_slots: Option<usize>,
    /// Optional host System RAM ceiling in MiB (`None` = `auto`, overrides `GERU_MAX_RAM_MB`):
    /// total CPU working-set cap on CPU, or fixed host overhead + Tier-2 pinned RAM pool on GPU.
    pub max_ram_mb: Option<u64>,
    /// Compute device preference (`Auto` = GPU with CPU fallback, `Gpu`, `Cuda`, or `Cpu`).
    pub device: DevicePreference,
    /// Explicitly permits full GPU residency to exceed dedicated VRAM into shared host memory.
    pub allow_shared_vram: bool,
    /// Optional GPU device selector (`"<index>"` or `"GPU-..."` / 32-hex UUID / prefix).
    pub gpu_device: Option<String>,
    /// If true, CUDA initialization or capability errors fail loudly instead of falling back to Vulkan or CPU.
    pub strict_cuda: bool,
    /// Opt-in pure-`.s32` All-Row (`GpuTcI8Row` + `H_128`, online `gamma_ffn`) repack/execution mode.
    pub fast_per_row: bool,
    /// Opt-in weight-only SmoothQuant `W_down` + F16/`amax` SwiGLU-to-`row_m128` bridge
    /// (`--fast-per-row-smooth-wdown` / `GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN=1`). Active only when
    /// `fast_per_row` is also active.
    pub fast_per_row_smooth_wdown: bool,
    /// Explicit opt-out of `--fast-per-row` / `"unified_fast_row"` mode (`--no-fast-per-row`).
    /// Mutually exclusive with `fast_per_row` and `fast_per_row_smooth_wdown`, and incompatible
    /// with `.geru` containers carrying `geru.layout == "unified_fast_row"`.
    pub no_fast_per_row: bool,
}

impl EngineConfig {
    /// Resolves optional process-total VRAM ceiling in MiB (`None` = `auto`).
    #[inline]
    pub fn effective_max_vram_mb(&self) -> Option<u64> {
        self.max_vram_mb.or_else(crate::geru_env::max_vram_mb)
    }

    /// Resolves optional Host RAM ceiling in MiB (`None` = `auto`).
    #[inline]
    pub fn effective_max_ram_mb(&self) -> Option<u64> {
        self.max_ram_mb.or_else(crate::geru_env::max_ram_mb)
    }

    /// Resolves the active ring-buffer lookahead slot count (`[2, MAX_STREAM_SLOTS]`).
    #[inline]
    pub fn effective_stream_slots(&self) -> usize {
        self.stream_slots
            .or_else(crate::geru_env::stream_slots)
            .unwrap_or(crate::memory::DEFAULT_STREAM_SLOTS)
            .clamp(2, crate::memory::MAX_STREAM_SLOTS)
    }

    /// Resolves the active compute device preference (`config.device` or `GERU_DEVICE`).
    #[inline]
    pub fn effective_device(&self) -> DevicePreference {
        if self.device != DevicePreference::Auto {
            self.device
        } else {
            crate::geru_env::device_preference().unwrap_or(DevicePreference::Auto)
        }
    }

    /// Returns whether full residency may exceed physical dedicated GPU VRAM into shared host memory.
    #[inline]
    pub fn effective_allow_shared_vram(&self) -> bool {
        self.allow_shared_vram || crate::geru_env::allow_shared_vram()
    }

    /// Resolves typed GPU device selector from `config.gpu_device` or `GERU_GPU_DEVICE`.
    pub fn effective_gpu_device(&self) -> Result<crate::types::GpuDeviceSelector, String> {
        let raw = self
            .gpu_device
            .clone()
            .or_else(crate::geru_env::gpu_device_spec);
        match raw.as_deref() {
            Some(s) => crate::types::GpuDeviceSelector::parse(s),
            None => Ok(crate::types::GpuDeviceSelector::Auto),
        }
    }

    /// Returns whether `--strict-cuda` / `GERU_STRICT_CUDA=1` (or explicit `DevicePreference::Cuda`) is active.
    #[inline]
    pub fn effective_strict_cuda(&self) -> bool {
        self.strict_cuda
            || crate::geru_env::strict_cuda()
            || matches!(self.effective_device(), DevicePreference::Cuda)
    }

    /// Returns whether `--fast-per-row` / `GERU_GPU_FAST_PER_ROW=1|true` is active.
    #[inline]
    pub fn effective_fast_per_row(&self) -> bool {
        !self.no_fast_per_row && (self.fast_per_row || crate::geru_env::gpu_fast_per_row())
    }

    /// Returns whether opt-in SmoothQuant `W_down` (`--fast-per-row-smooth-wdown` /
    /// `GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN=1|true`) is active. Requires `effective_fast_per_row()`.
    #[inline]
    pub fn effective_smooth_wdown(&self) -> bool {
        self.effective_fast_per_row()
            && (self.fast_per_row_smooth_wdown || crate::geru_env::gpu_fast_per_row_smooth_wdown())
    }

    /// Resolves and validates `mrl_dim` against `d_model`, rejecting `0` or values `> d_model`.
    #[inline]
    pub fn resolve_mrl_dim(mrl_dim: Option<usize>, d_model: usize) -> Result<usize, GeruError> {
        match mrl_dim {
            None => Ok(d_model),
            Some(0) => Err(GeruError::InvalidConfig(
                "--mrl-dim must be a positive integer (got 0)".to_string(),
            )),
            Some(d) if d > d_model => Err(GeruError::InvalidConfig(format!(
                "--mrl-dim ({d}) exceeds model embedding dimension d_model ({d_model})"
            ))),
            Some(d) => Ok(d),
        }
    }

    /// Validates mutually exclusive flags and memory ceiling invariants.
    pub fn validate_flags(&self) -> Result<(), GeruError> {
        if self.no_fast_per_row && (self.fast_per_row || self.fast_per_row_smooth_wdown) {
            return Err(GeruError::InvalidConfig(
                "--no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown"
                    .to_string(),
            ));
        }
        if self.max_vram_mb == Some(0) {
            return Err(GeruError::InvalidConfig(
                "--max-vram-mb must be a positive integer MiB value or 'auto' (got 0)".to_string(),
            ));
        }
        if self.max_ram_mb == Some(0) {
            return Err(GeruError::InvalidConfig(
                "--max-ram-mb must be a positive integer MiB value or 'auto' (got 0)".to_string(),
            ));
        }
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "--mrl-dim must be a positive integer (got 0)".to_string(),
            ));
        }
        if self.effective_device() == DevicePreference::Cpu
            && self.effective_max_vram_mb().is_some()
        {
            return Err(GeruError::InvalidConfig(
                "--max-vram-mb cannot be combined with --device cpu (GPU is disabled; use --max-ram-mb instead)"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            // The pool accepts SMT-logical workers, so `available_parallelism()`
            // would silently double default threads on SMT hosts (8T -> 16T).
            // Keep the default engine thread budget on the physical core count
            // and let SMT stay an explicit choice (e.g. `--threads 16`).
            num_threads: std::thread::available_parallelism()
                .map(|n| {
                    let n = n.get();
                    if n >= 8 { n / 2 } else { n }
                })
                .unwrap_or(4),
            mrl_dim: None,
            f16_requant: None,
            attention_mask: AttentionMask::Causal,
            max_vram_mb: None,
            stream_slots: None,
            max_ram_mb: None,
            device: DevicePreference::Auto,
            allow_shared_vram: false,
            gpu_device: None,
            strict_cuda: false,
            fast_per_row: false,
            fast_per_row_smooth_wdown: false,
            no_fast_per_row: false,
        }
    }
}

/// Hardware FLOP counter tracking real executed floating point operations across all layers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlopCounter {
    /// Floating point operations executed in RMSNorm kernels.
    pub rmsnorm_flops: u64,
    /// Operations in Query, Key, and Value linear projections.
    pub qkv_flops: u64,
    /// Operations in per-head QK-Norm and RoPE rotations.
    pub rope_flops: u64,
    /// Operations in Multi-Head Grouped-Query Attention dot products and softmax.
    pub gqa_flops: u64,
    /// Operations in Attention Output linear projection.
    pub attn_out_flops: u64,
    /// Operations in SwiGLU FFN (Gate, Up, SiLU, and Down projections).
    pub ffn_flops: u64,
    /// Operations in final Output Norm.
    pub output_norm_flops: u64,
}

impl FlopCounter {
    /// Sums all individual operator FLOP counters to obtain total executed FLOPs.
    pub fn total_flops(&self) -> u64 {
        self.rmsnorm_flops
            + self.qkv_flops
            + self.rope_flops
            + self.gqa_flops
            + self.attn_out_flops
            + self.ffn_flops
            + self.output_norm_flops
    }
}

/// Pre-pinned 1D layer normalization gammas and QKV bias vectors.
///
/// Pre-extracted and dequantized directly from memory-mapped storage during engine initialization,
/// eliminating all dynamic heap allocations for layer norms and biases during inference.
#[derive(Debug, Clone, Default)]
pub struct PinnedLayerNorms {
    pub attn_norm: Vec<f32>,
    pub attn_norm_bias: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn_norm_bias: Option<Vec<f32>>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub attn_q_bias: Option<Vec<f32>>,
    pub attn_k_bias: Option<Vec<f32>>,
    pub attn_v_bias: Option<Vec<f32>>,
    pub attn_output_bias: Option<Vec<f32>>,
    pub ffn_up_bias: Option<Vec<f32>>,
    pub ffn_down_bias: Option<Vec<f32>>,
    /// Gemma sandwich-norm gammas (already `(1 + w)`-folded when
    /// the arch requests it). Empty vecs = tensor absent (all other archs).
    pub attn_post_norm: Vec<f32>,
    pub attn_post_norm_bias: Option<Vec<f32>>,
    pub ffn_post_norm: Vec<f32>,
    pub ffn_post_norm_bias: Option<Vec<f32>>,
}

/// Standalone, out-of-core GGUF Transformer forward execution engine.
pub struct GeruEngine {
    pub model: GgufModel,
    pub mmap: MemoryMappedModel,
    pub tokenizer: GgufTokenizer,
    pub vocab_embedder: VocabEmbedder,
    pub rope_table: RopeTable,
    pub scratchpad: EphemeralKvScratchpad,
    pub config: EngineConfig,
    /// Pre-paired two-token Q8_1 activation scratch for the true
    /// 512-bit ZMM VNNI ukernel (`gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw`).
    /// Sized lazily to `active_rows / 2 * (d_model/32 + d_ffn/32)` aligned pairs
    /// the first time a pair-eligible pass runs (whole 8-token sequences on an
    /// avx512f+vnni+bw+vl CPU); stays empty otherwise.
    pub q8_1_pair_scratch: Vec<crate::kernels::BlockQ8_1Pair>,
    /// Lazy CPU activation scratch for zero-copy `UnifiedI8Row` / `UnifiedI8RowG128Aux` containers
    /// (`0 B` until used on CPU unified containers).
    pub unified_scratch: crate::kernels::UnifiedActScratch,
    /// Working buffer for Attention Output projection (`[max_seq_len * d_model]`).
    pub attn_proj: Vec<f32>,
    pub pinned_norms: Vec<PinnedLayerNorms>,
    pub pinned_output_norm: Vec<f32>,
    pub pinned_output_norm_bias: Option<Vec<f32>>,
    pub pinned_token_embd_norm: Vec<f32>,
    pub pinned_token_embd_norm_bias: Option<Vec<f32>>,
    pub pinned_position_embd: Vec<f32>,
    pub position_embd_rows: usize,
    pub pinned_token_types: Vec<f32>,
    pub token_types_rows: usize,
    /// Tensor touch tracker: records which scratchpad/weight
    /// buffers are touched by each pipeline stage during profiled runs. Only
    /// written while the telemetry gate is open; read by
    /// `generate_deep_profile_report`.
    pub tensor_tracker: crate::telemetry::TensorTouchTracker,
    /// Budget-capped warm-ahead reader for the OS page cache
    /// (default-ON, `GERU_WARM_AHEAD=0` to disable). Lives for the engine,
    /// numerics-neutral and strictly read-only; see `warm_ahead`. The handle's
    /// `Drop` cancels + joins the reader (bounded by one ~6 MiB chunk),
    /// guaranteeing deterministic teardown.
    pub warm_ahead: Option<crate::warm_ahead::WarmAheadHandle>,
    /// Solved deterministic CPU layer residency plan (`None` when GPU executes).
    pub cpu_residency: Option<crate::budget::CpuResidencyPlan>,
    /// Initial/high-water CPU KV scratchpad bytes already reserved in `cpu_residency.estimated_peak_ram_bytes`.
    pub cpu_scratch_reserved_bytes: u64,
    /// F16/BF16 requant auto-dispatch cache. `None` = the
    /// model keeps its parsed formats (Q8_0 native, or F16 when the gate is
    /// closed via `GERU_F16_REQUANT=0`/`EngineConfig::f16_requant`).
    pub requant_cache: Option<std::sync::Arc<crate::requant::RequantCache>>,
    /// Whether the open-time quant-class scan engaged the requant dispatch
    /// (raw F16 pages then stay inert for the lifetime of the engine).
    pub requant_engaged: bool,
    /// Optional bare-metal Vulkan GPU runtime (active under `DevicePreference::Gpu`
    /// or `DevicePreference::Auto` when a compatible Vulkan 1.3+ GPU is present).
    pub gpu: Option<crate::gpu::GpuEngine>,
    /// Offline GPU transform metadata (pre-projection gamma folding and block H_128 rotation).
    pub gpu_transform: geru_format::GpuTransformSpec,
}

impl GeruEngine {
    /// Returns the model's effective embedding dimension upper bound for MRL slicing.
    ///
    /// Keeps `embedding_length` authoritative even when the CPU scratchpad pads
    /// `scratchpad.d_model` up to 64 floats for SIMD buffer alignment.
    #[inline]
    pub fn effective_embedding_length(&self) -> usize {
        let emb_len = self.model.hyperparams.embedding_length;
        if emb_len > 0 {
            emb_len.min(self.scratchpad.d_model)
        } else {
            self.scratchpad.d_model
        }
    }
}

/// Validates a `.geru` container's mandatory `geru.layout` KV entry against `--no-fast-per-row`.
/// - Missing `geru.layout` -> rejected immediately (`Err(InvalidConfig)`) with `geru-pack convert` guidance.
/// - Unknown / non-string `geru.layout` -> rejected immediately (`Err(InvalidConfig)`).
/// - `"unified_fast_row"` / `"gpu_fast_row*"` + `no_fast_per_row == true` -> rejected cleanly with `geru-pack convert` guidance.
pub fn validate_container_layout_compat(
    layout_val: Option<&geru_format::GeruKvValue>,
    no_fast_per_row: bool,
    model_path: &Path,
) -> Result<String, GeruError> {
    let layout = crate::doctor::validate_geru_layout_tag(layout_val)
        .map_err(GeruError::InvalidConfig)?;
    if no_fast_per_row && layout != geru_format::LAYOUT_GROUP128_STRICT {
        return Err(GeruError::InvalidConfig(format!(
            "Container '{}' uses `geru.layout = \"{}\"` which is incompatible with --no-fast-per-row. \
             Convert from source checkpoint instead: geru-pack convert <src> --no-fast-per-row -o <out.geru>",
            geru_format::sanitize_for_terminal(&crate::diagnostics::redact_path_to_basename(&model_path.to_string_lossy())),
            layout
        )));
    }
    Ok(layout)
}

pub(super) fn compute_cpu_layer_bytes(
    layers: &[crate::gguf::LayerBlock],
    requant_cache: Option<&crate::requant::RequantCache>,
) -> Vec<u64> {
    layers
        .iter()
        .map(|l| {
            requant_cache
                .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                .unwrap_or(l.total_bytes as u64)
        })
        .collect()
}

pub(super) fn enc_globals_f32_elems(enc: &PinnedEncoderGlobals) -> usize {
    enc.output_norm_bias.as_ref().map_or(0, Vec::len)
        + enc.token_embd_norm.len()
        + enc.token_embd_norm_bias.as_ref().map_or(0, Vec::len)
        + enc.position_embd.len()
        + enc.token_types.len()
}

pub(super) fn estimate_pinned_norms_ram_bytes(
    pinned_norms: &[PinnedLayerNorms],
    pinned_output_norm: &[f32],
    extra_f32_elems: usize,
) -> u64 {
    let layer_elems: usize = pinned_norms
        .iter()
        .map(|pn| {
            pn.attn_norm.len()
                + pn.attn_norm_bias.as_ref().map_or(0, Vec::len)
                + pn.ffn_norm.len()
                + pn.ffn_norm_bias.as_ref().map_or(0, Vec::len)
                + pn.attn_q_norm.as_ref().map_or(0, Vec::len)
                + pn.attn_k_norm.as_ref().map_or(0, Vec::len)
                + pn.attn_q_bias.as_ref().map_or(0, Vec::len)
                + pn.attn_k_bias.as_ref().map_or(0, Vec::len)
                + pn.attn_v_bias.as_ref().map_or(0, Vec::len)
                + pn.attn_output_bias.as_ref().map_or(0, Vec::len)
                + pn.ffn_up_bias.as_ref().map_or(0, Vec::len)
                + pn.ffn_down_bias.as_ref().map_or(0, Vec::len)
                + pn.attn_post_norm.len()
                + pn.attn_post_norm_bias.as_ref().map_or(0, Vec::len)
                + pn.ffn_post_norm.len()
                + pn.ffn_post_norm_bias.as_ref().map_or(0, Vec::len)
        })
        .sum();
    ((layer_elems
        .saturating_add(pinned_output_norm.len())
        .saturating_add(extra_f32_elems)) as u64)
        .saturating_mul(4)
}
