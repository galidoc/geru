// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CudaGpuEngine struct definition, L2 access planning, tile heuristics, and engine initialization.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use geru_format::{GeruContainerView, StorageEncoding};

use crate::attention::RopeTable;
use crate::engine::PinnedLayerNorms;
use crate::gguf::{GgufModel, PoolingType};
use crate::memory::MemoryMappedModel;
use crate::types::{GgmlType, GpuDeviceSelector, TensorDesc};

use crate::gpu::cuda_sys::*;
use crate::gpu::memory::{
    align_up_u64, GpuWeightKind, LayerMatrixSpec, LayerNormBdas, LayerPlanGpu, MetaVramLayout,
    ScratchLayoutFlags, ScratchVramLayout, VRAM_SUBALLOC_ALIGN,
};
use crate::gpu::nvme_dma::{
    align_up_usize, NvmeAsyncSlot, NvmeDirectReader, NvmeSlotsDrainGuard, NVME_SECTOR_BYTES,
};
use crate::gpu::profiler::GpuDetailedProfile;
use crate::gpu::ptx_kernels::CudaArchProfile;
use crate::gpu::{
    active_engine_vram_bytes, extract_1d_f32_from_mmap, plan_gpu_layer_residency,
    storage_to_gpu_kind, update_active_engine_vram_bytes, ActiveVramReservation,
    DEFAULT_SCRATCH_CAP_TOKENS,
};

use super::buffers::{
    CudaCachedGraph, CudaDeviceBuf, CudaGraphKey, CudaLaunchError, CudaPinnedHostBuf,
    CudaProfileEvents, CudaStreamingRing, CudaStreamsCleanup, CudaVramPrefixCache,
    PinnedOverflowSlab, PinnedOverflowSlot,
};
use super::context::CudaContext;
use super::functions::{CUDA_GRAPH_CACHE_CAP, CUDA_MAPPED_OUT_BYTES, CUDA_UPLOAD_CHUNK_BYTES};
use super::staging::{
    extract_f32_tensor_from_mmap, identity_rope_table, stage_layer_into_host_ptr,
};
use super::CUDA_CAUSAL_CHUNK_TOKENS;

pub struct CudaGpuEngine {
    pub ctx: Arc<CudaContext>,
    pub d_model: usize,
    pub d_ffn: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub num_layers: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_neox: bool,
    pub ffn_glu_tanh: bool,
    pub pooling_type: PoolingType,
    pub context_length: usize,
    pub mrl_dim: Option<usize>,
    pub has_output_norm: bool,
    pub has_q_norm: bool,
    pub has_k_norm: bool,
    pub use_layer_norm: bool,
    pub post_norm: bool,
    pub has_position_embd: bool,
    pub default_causal_attention: bool,
    pub is_non_gated_ffn: bool,
    pub has_token_embd_norm: bool,
    pub has_token_types: bool,
    pub fold_attn_gamma: bool,
    pub fold_ffn_gamma: bool,
    pub fwht_qkv: bool,
    pub fwht_wo: bool,
    pub fwht_gate_up: bool,
    pub fwht_wdown: bool,
    pub fwht_qkv_2pass: bool,
    pub fwht_wo_2pass: bool,
    pub fwht_gate_up_2pass: bool,
    pub fwht_wdown_2pass: bool,
    pub fast_per_row: bool,
    pub smooth_wdown: bool,
    pub all_weights_i8_row: bool,
    pub(super) onload_repack_plans: Option<Vec<super::repack::GpuOnloadLayerPlan>>,
    pub(super) onload_ffn_norms: Vec<Vec<f32>>,
    pub(super) onload_threads: usize,

    pub(super) meta_buf: CudaDeviceBuf,
    pub(super) meta: MetaVramLayout,
    pub(super) rope_buf: CudaDeviceBuf,
    pub(super) cos_table_ptr: CUdeviceptr,
    pub(super) sin_table_ptr: CUdeviceptr,
    pub(super) rope_max_seq: usize,
    pub(super) layers_buf: CudaDeviceBuf,
    pub(super) layer_plans: Vec<LayerPlanGpu>,
    pub(super) layer_is_pinned: Vec<bool>,
    pub(super) overflow_layer_indices: Vec<usize>,
    pub(super) layer_stream_idx: Vec<Option<usize>>,
    pub(super) is_resident: bool,
    pub(super) pinned_layers: usize,
    pub(super) stream_slots: usize,
    pub(super) pinned_ram_layers: usize,
    pub(super) nvme_stream_layers: usize,
    pub(super) pinned_overflow_layers: Vec<PinnedOverflowSlot>,
    pub(super) nvme_reader: Option<NvmeDirectReader>,
    pub(super) nvme_slots: Vec<NvmeAsyncSlot>,
    pub(super) nvme_in_flight: Vec<bool>,
    pub(super) transfer_ring: Option<CudaStreamingRing>,
    pub(super) resident_layers_vram_bytes: u64,
    pub(super) vocab_vram_buf: Option<CudaDeviceBuf>,
    pub(super) vocab_rows: usize,
    pub(super) l2_pin_configured: bool,
    pub(super) max_vram_mb: Option<u64>,
    pub(super) non_layer_vram_bytes: u64,
    pub(super) accounted_vram_bytes: u64,
    pub(super) vram_prefix_cache: Option<CudaVramPrefixCache>,
    pub(super) next_prefix_cache_id: u64,

    pub(super) scratch_buf: CudaDeviceBuf,
    pub(super) scratch: ScratchVramLayout,
    pub(super) scratch_flags: ScratchLayoutFlags,
    pub(super) splitk_partial_buf: CudaDeviceBuf,
    pub(super) io_in_pinned: CudaPinnedHostBuf,
    pub(super) io_out_pinned: CudaPinnedHostBuf,
    pub(super) mapped_out_pinned: Option<CudaPinnedHostBuf>,
    pub(super) io_cap_tokens: usize,
    pub(super) io_cap_transient_tokens: usize,
    pub(super) io_cap_kv_stride: usize,
    pub(super) io_cap_attn_weights: bool,
    pub(super) stream_compute: CUstream,
    pub(super) stream_dma: CUstream,
    pub(super) graph_cache: VecDeque<(CudaGraphKey, CudaCachedGraph)>,
    pub(super) graph_cache_hits: u64,
    pub(super) graph_cache_captures: u64,
    pub(super) last_pass_per_layer_syncs: usize,
    pub(super) prof_events: CudaProfileEvents,
    pub(super) dma_prof_events: CudaProfileEvents,
    pub(super) last_graphed_pass_us: Option<(usize, f64, Option<u32>)>,
    pub(super) force_shader_clock: bool,
    pub(super) clock_prof_buf: Option<CudaDeviceBuf>,

    pub(super) last_detailed_profile: Option<GpuDetailedProfile>,
    pub(super) vram_tracker: crate::telemetry::ProcessVramTracker,
    pub(super) baseline_board_vram_bytes: u64,
    pub(super) peak_vram_bytes: u64,
    pub(super) total_vram_bytes: u64,
    pub(super) vram_peak_dirty: bool,
    pub(super) dma_bytes_transferred: u64,
    pub(super) vocab_strict_touched_bytes: usize,
    pub(super) vocab_strict_min_off: usize,
    pub(super) vocab_strict_max_off: usize,
    pub(super) host_kv_scratch: Vec<f32>,
    pub(super) host_aux_u32: Vec<u32>,
    pub(super) host_token_ids_u32: Vec<u32>,
    pub(super) host_inputs_f32: Vec<f32>,
    pub(super) host_dma_ns_scratch: Vec<f64>,
    pub(super) host_nvme_ns_scratch: Vec<f64>,
    pub(super) host_q_positions: Vec<u32>,
    pub(super) host_doc_spans: Vec<u32>,
    pub(super) host_pool_indices: Vec<u32>,
    pub(super) host_target_indices: Vec<u32>,
    pub(super) host_q_slice_positions: Vec<u32>,
    pub(super) last_launch_err: std::cell::Cell<Option<CudaLaunchError>>,
    pub(super) last_aux_err: std::cell::RefCell<Option<String>>,
}

// SAFETY: `CudaGpuEngine` owns its CUDA streams, graphs, device buffers, and pinned host buffers synchronously under `&mut self`.
unsafe impl Send for CudaGpuEngine {}

impl Drop for CudaGpuEngine {
    fn drop(&mut self) {
        self.ctx.bind_for_teardown();
        {
            let api = &self.ctx.api;
            // Synchronize both compute and DMA streams before resetting L2 access policies, cancelling NVMe I/O, or freeing graphs/buffers.
            // SAFETY: `self.stream_compute` and `self.stream_dma` remain valid until explicitly destroyed below.
            unsafe {
                let _ = (api.cu_stream_synchronize)(self.stream_compute);
                let _ = (api.cu_stream_synchronize)(self.stream_dma);
            }
            if self.l2_pin_configured {
                let zero_win = CUaccessPolicyWindow::default();
                if !self.stream_compute.is_null() {
                    let _ = api.stream_set_access_policy_window(self.stream_compute, zero_win);
                }
                if !self.stream_dma.is_null() {
                    let _ = api.stream_set_access_policy_window(self.stream_dma, zero_win);
                }
                self.l2_pin_configured = false;
            }
        }
        // Cancel and drain all pending async NVMe OVERLAPPED I/O BEFORE releasing any pinned/host buffers.
        if let Some(ref nr) = self.nvme_reader {
            nr.cancel_and_drain_slots(&mut self.nvme_slots, Some(&mut self.nvme_in_flight));
        }
        self.nvme_slots.clear();
        self.nvme_in_flight.clear();
        self.nvme_reader = None;

        self.clear_graph_cache();
        let api = &self.ctx.api;
        if let Some(ref mut pfx) = self.vram_prefix_cache {
            pfx.buf.destroy(api);
        }
        self.vram_prefix_cache = None;
        self.prof_events.destroy(api);
        self.dma_prof_events.destroy(api);
        if let Some(ref mut ring) = self.transfer_ring {
            ring.destroy(api);
        }
        self.pinned_overflow_layers.clear();
        // SAFETY: Both streams were synchronized at the top of `drop`; null guards protect partial state.
        unsafe {
            if !self.stream_dma.is_null() {
                let _ = (api.cu_stream_destroy)(self.stream_dma);
                self.stream_dma = ptr::null_mut();
            }
            if !self.stream_compute.is_null() {
                let _ = (api.cu_stream_destroy)(self.stream_compute);
                self.stream_compute = ptr::null_mut();
            }
        }
        self.io_in_pinned.destroy(api);
        self.io_out_pinned.destroy(api);
        if let Some(ref mut mop) = self.mapped_out_pinned {
            mop.destroy(api);
        }
        if let Some(ref mut cbuf) = self.clock_prof_buf {
            cbuf.destroy(api);
        }
        if let Some(ref mut vbuf) = self.vocab_vram_buf {
            vbuf.destroy(api);
        }
        self.splitk_partial_buf.destroy(api);
        self.scratch_buf.destroy(api);
        self.layers_buf.destroy(api);
        self.rope_buf.destroy(api);
        self.meta_buf.destroy(api);
        update_active_engine_vram_bytes(&mut self.accounted_vram_bytes, 0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaL2AccessPlan {
    pub supported: bool,
    pub reserve_bytes: usize,
    pub compute_win_bytes: usize,
    pub dma_stream_win_bytes: usize,
}

/// Computes dynamic persisting L2 carveout and access-window sizes from `arch`, removing
/// the legacy 32 MiB clamp so large-L2 GPUs (40-96 MiB) can pin hot activations, prefix KV,
/// and lookup tables while streaming cold layer weight transfers.
pub fn plan_l2_access_policy(
    arch: &CudaArchProfile,
    scratch_hot_bytes: usize,
    prefix_kv_bytes: usize,
    meta_bytes: usize,
    rope_bytes: usize,
    layers_bytes: usize,
) -> CudaL2AccessPlan {
    if !arch.is_ampere_plus() || arch.max_persisting_l2 <= 0 {
        return CudaL2AccessPlan {
            supported: false,
            reserve_bytes: 0,
            compute_win_bytes: 0,
            dma_stream_win_bytes: 0,
        };
    }
    let max_persist = arch.max_persisting_l2.max(0) as usize;
    let max_win = if arch.max_access_window_bytes > 0 {
        max_persist.min(arch.max_access_window_bytes as usize)
    } else {
        max_persist
    };
    let hot_working = scratch_hot_bytes
        .saturating_add(prefix_kv_bytes)
        .saturating_add(meta_bytes)
        .saturating_add(rope_bytes);
    if hot_working == 0 || max_persist == 0 {
        return CudaL2AccessPlan {
            supported: false,
            reserve_bytes: 0,
            compute_win_bytes: 0,
            dma_stream_win_bytes: 0,
        };
    }
    let reserve_bytes = max_persist.min(hot_working.max(1024 * 1024));
    let compute_win_bytes = scratch_hot_bytes.min(max_win);
    let dma_stream_win_bytes = if arch.max_access_window_bytes > 0 {
        layers_bytes.min(arch.max_access_window_bytes as usize)
    } else {
        layers_bytes
    };
    CudaL2AccessPlan {
        supported: true,
        reserve_bytes,
        compute_win_bytes,
        dma_stream_win_bytes,
    }
}

/// Computes dynamic Split-K / Stream-K partial accumulation buffer capacity from `arch.l2_cache_bytes`
/// and `arch.sm_count`, preserving the compact <=24 MiB ceiling on 4 MiB Turing L2 while scaling up
/// to 64 MiB on high-SM / large-L2 GPUs.
pub fn splitk_partial_buf_bytes_for_arch(arch: &CudaArchProfile, splitk_max_elems: usize) -> u64 {
    let base = (64usize * splitk_max_elems * 4 * 4) as u64;
    let l2 = arch.l2_cache_bytes.max(0) as u64;
    if l2 <= 8 * 1024 * 1024 || arch.sm_count < 64 {
        base.clamp(2 * 1024 * 1024, 24 * 1024 * 1024)
    } else {
        let sm_scaled = (arch.sm_count.max(64) as u64) * (splitk_max_elems as u64) * 16;
        let l2_cap = l2.clamp(24 * 1024 * 1024, 64 * 1024 * 1024);
        base.max(sm_scaled).clamp(24 * 1024 * 1024, l2_cap)
    }
}

/// Selects the higher-wave `128x64` GEMM tile over `128x128` when `wgs_128` under-subscribes `sm_count`
/// on small-L2 (`< 16 MiB`) GPUs; large-L2 (`>= 16 MiB`) keeps `128x128` for higher reuse.
pub fn prefer_m128n64_tile(arch: &CudaArchProfile, m: usize, n_dim: u32, is_row: bool) -> bool {
    if m < 128 || n_dim < 128 || !n_dim.is_multiple_of(64) {
        return false;
    }
    let sm_count = arch.sm_count.max(1) as u32;
    let wgs_128 = n_dim.div_ceil(128).saturating_mul((m as u32).div_ceil(128));
    let small_l2 = arch.l2_cache_bytes < 16 * 1024 * 1024;
    if is_row {
        arch.is_ampere_plus() && small_l2 && wgs_128 <= sm_count
    } else if arch.is_ampere_plus() {
        small_l2 && wgs_128 < sm_count.saturating_mul(3)
    } else {
        true
    }
}

/// Selects `64x128` (2 CTAs/SM, 256 threads, 40 KiB SMEM) over `128x128` (1 CTA/SM, 512 threads,
/// 72 KiB SMEM) on SM 8.0+ when `64 <= m < 128` (eliminates dead M-rows) or when `128x128`
/// under-subscribes `sm_count` / suffers a <=50% half-wave tail on small-L2 (`< 16 MiB`) GPUs.
pub fn prefer_swiglu_m64n128_tile(arch: &CudaArchProfile, m: usize, n_dim: u32) -> bool {
    if !arch.is_ampere_plus() || m < 64 || n_dim <= 64 {
        return false;
    }
    if m < 128 {
        return true;
    }
    if arch.l2_cache_bytes >= 16 * 1024 * 1024 {
        return false;
    }
    let sm_count = arch.sm_count.max(1) as u32;
    let wgs_128 = n_dim.div_ceil(128).saturating_mul((m as u32).div_ceil(128));
    let rem = wgs_128 % sm_count;
    wgs_128 < sm_count || (rem > 0 && rem <= sm_count / 2)
}

/// Computes L2-aware Split-K depth so deeper `4..8` Split-K only activates when
/// `split_k * m * n * 4 <= 0.50 * l2_cache_bytes` on high-SM/large-L2 GPUs while preserving
/// proven `SM 7.5` `32t` Split-K behavior.
#[allow(clippy::too_many_arguments)]
pub fn choose_split_k_for_arch(
    arch: &CudaArchProfile,
    splitk_partial_bytes: u64,
    base_wgs: u32,
    m: usize,
    n_total_elems: usize,
    k_dim: u32,
    fuses_next_norm: bool,
    min_k_required: u32,
) -> u32 {
    if m <= 4 || k_dim < min_k_required || n_total_elems == 0 || base_wgs == 0 {
        return 1;
    }
    let sm_count = arch.sm_count.max(1) as u32;
    let high_sm_large_l2 = arch.sm_count >= 64 && arch.l2_cache_bytes >= 16 * 1024 * 1024;
    let allow_m_gt64 = high_sm_large_l2 || (arch.sm_count >= 64 && base_wgs < sm_count);
    if m > 64 && !allow_m_gt64 {
        return 1;
    }
    let n_super = k_dim >> 7;
    let max_k_slices = (k_dim >> 9).max(1);
    if max_k_slices < 2 || n_super < 2 {
        return 1;
    }
    let slice_bytes = (m as u64).saturating_mul(n_total_elems as u64).saturating_mul(4u64);
    if slice_bytes == 0 || slice_bytes * 2 > splitk_partial_bytes {
        return 1;
    }
    let max_budget = (splitk_partial_bytes / slice_bytes) as u32;
    let l2_budget = if m > 64 && !high_sm_large_l2 {
        ((arch.l2_cache_bytes.max(0) as u64) * 2) / 3
    } else {
        (arch.l2_cache_bytes.max(0) as u64) / 2
    };
    let l2_k_cap = if l2_budget > 0 {
        (l2_budget / slice_bytes).max(1) as u32
    } else {
        8
    };
    if m > 64 {
        let cap = n_super
            .min(max_k_slices)
            .min(max_budget)
            .min(l2_k_cap)
            .min(4);
        if cap < 2 {
            return 1;
        }
        if !fuses_next_norm
            && (base_wgs >= sm_count
                || (high_sm_large_l2 && slice_bytes.saturating_mul(2) > l2_budget / 2))
        {
            return 1;
        }
        if !high_sm_large_l2 {
            let two_cta_cap = sm_count.saturating_mul(2);
            return (2..=cap)
                .rev()
                .find(|&sk| base_wgs.saturating_mul(sk) <= two_cta_cap)
                .unwrap_or(1);
        }
        let wave_eff_permille = |wgs: u32| -> u32 {
            let waves = wgs.div_ceil(sm_count);
            (wgs.saturating_mul(1000)) / waves.saturating_mul(sm_count)
        };
        let base_eff = wave_eff_permille(base_wgs);
        if base_wgs >= sm_count.saturating_mul(2) && base_eff >= 800 {
            return 1;
        }
        if base_wgs >= sm_count && base_eff == 1000 && !fuses_next_norm {
            return 1;
        }
        let mut best_sk = 1u32;
        let mut best_eff = base_eff;
        for sk in 2..=cap {
            let wgs = base_wgs.saturating_mul(sk);
            let eff = wave_eff_permille(wgs);
            let better = if eff > best_eff {
                true
            } else if eff == best_eff && fuses_next_norm && best_sk == 1 {
                true
            } else {
                eff == best_eff
                    && eff == 1000
                    && fuses_next_norm
                    && base_wgs.saturating_mul(best_sk) < sm_count.saturating_mul(2)
                    && wgs <= sm_count.saturating_mul(2)
            };
            if better {
                best_eff = eff;
                best_sk = sk;
            }
        }
        if best_sk > 1 && !fuses_next_norm && best_eff < base_eff.saturating_add(150) {
            return 1;
        }
        return best_sk;
    }
    let high_sm_ampere_32t = arch.is_ampere_plus()
        && arch.sm_count >= 64
        && fuses_next_norm
        && k_dim >= 4096
        && m <= 32;
    let target_wgs = if high_sm_ampere_32t {
        sm_count.saturating_mul(4)
    } else {
        sm_count.saturating_mul(2)
    };
    if base_wgs >= target_wgs {
        return 1;
    }
    let cap_tier = if high_sm_ampere_32t {
        4
    } else if high_sm_large_l2 && base_wgs.saturating_mul(4) >= sm_count {
        4
    } else if fuses_next_norm
        && k_dim >= 4096
        && m <= 32
        && base_wgs < sm_count.saturating_mul(3)
        && !high_sm_large_l2
    {
        2
    } else {
        8
    };
    let cap = n_super
        .min(max_k_slices)
        .min(max_budget)
        .min(l2_k_cap)
        .min(cap_tier);
    if cap < 2 {
        return 1;
    }
    let need = target_wgs.div_ceil(base_wgs.max(1));
    let mut sk = if need <= 2 {
        2u32
    } else if need <= 4 {
        4u32
    } else {
        8u32
    };
    while sk > cap {
        sk >>= 1;
    }
    sk.max(1)
}


impl CudaGpuEngine {
    /// Checks whether this model + optional `.geru` container supports native CUDA Tensor Core
    /// execution (either prepacked `GpuTcI8*` `.geru` or eligible for on-load `GpuTcI8*` repack).
    pub fn supports_model(
        model: &GgufModel,
        standalone_view: Option<&GeruContainerView<'_>>,
    ) -> bool {
        super::repack::supports_onload_gpu_tc_i8(model, standalone_view)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        model: &GgufModel,
        mmap: &MemoryMappedModel,
        model_path: Option<&Path>,
        standalone_view: Option<&GeruContainerView<'_>>,
        pinned_layer_norms: &[PinnedLayerNorms],
        pinned_output_norm: &[f32],
        rope_table: &RopeTable,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        allow_shared_vram: bool,
    ) -> Result<Self, String> {
        Self::try_new_with_options(
            model,
            mmap,
            model_path,
            standalone_view,
            pinned_layer_norms,
            pinned_output_norm,
            rope_table,
            max_vram_mb,
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            allow_shared_vram,
            &GpuDeviceSelector::Auto,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_options(
        model: &GgufModel,
        mmap: &MemoryMappedModel,
        model_path: Option<&Path>,
        standalone_view: Option<&GeruContainerView<'_>>,
        pinned_layer_norms: &[PinnedLayerNorms],
        pinned_output_norm: &[f32],
        rope_table: &RopeTable,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        allow_shared_vram: bool,
        gpu_device: &GpuDeviceSelector,
        num_threads: usize,
    ) -> Result<Self, String> {
        Self::try_new_with_options_ex(
            model,
            mmap,
            model_path,
            standalone_view,
            pinned_layer_norms,
            pinned_output_norm,
            rope_table,
            max_vram_mb,
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            allow_shared_vram,
            gpu_device,
            num_threads,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_options_ex(
        model: &GgufModel,
        mmap: &MemoryMappedModel,
        model_path: Option<&Path>,
        standalone_view: Option<&GeruContainerView<'_>>,
        pinned_layer_norms: &[PinnedLayerNorms],
        pinned_output_norm: &[f32],
        rope_table: &RopeTable,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        allow_shared_vram: bool,
        gpu_device: &GpuDeviceSelector,
        num_threads: usize,
        fast_per_row: bool,
        fast_per_row_smooth_wdown: bool,
    ) -> Result<Self, String> {
        crate::engine::EngineConfig::resolve_mrl_dim(mrl_dim, model.hyperparams.embedding_length)
            .map_err(|e| e.to_string())?;
        if !Self::supports_model(model, standalone_view) {
            return Err(
                "Model encoding, weight layout, or dimensions not covered by CUDA PTX v2 Tensor Core backend"
                    .to_string(),
            );
        }

        let hp = &model.hyperparams;
        let d_model = hp.embedding_length;
        let d_ffn = hp.feed_forward_length;
        let n_heads = hp.head_count;
        let n_kv_heads = hp.head_count_kv;
        let head_dim = hp.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let num_layers = model.layers.len();
        let eps = if hp.rms_norm_eps > 0.0 {
            hp.rms_norm_eps
        } else {
            1e-6
        };
        let onload_threads = if num_threads > 0 {
            num_threads
        } else {
            std::thread::available_parallelism()
                .map_or(4, |n| n.get().min(16))
                .max(1)
        };
        let onload_plan = super::repack::plan_onload_gpu_repack_with_options_ex(
            model,
            standalone_view,
            fast_per_row,
            true,
            fast_per_row_smooth_wdown,
        )?;
        let fast_per_row = onload_plan.fast_per_row;
        let smooth_wdown = if onload_plan.needs_repack {
            onload_plan.smooth_wdown
        } else if onload_plan.unified_layout {
            false
        } else {
            standalone_view
                .and_then(|v| v.kv().get(geru_format::keys::GPU_SMOOTH_WDOWN))
                .and_then(geru_format::GeruKvValue::as_bool)
                .unwrap_or(false)
        };
        let gpu_xform = onload_plan.gpu_xform.clone();
        let fold_attn_gamma = gpu_xform.has_gamma_folded_role("attn");
        let fold_ffn_gamma = gpu_xform.has_gamma_folded_role("ffn");
        let fwht_qkv = gpu_xform.has_hadamard_role("qkv");
        let fwht_wo = gpu_xform.has_hadamard_role("wo");
        let fwht_gate_up = gpu_xform.has_hadamard_role("gate_up");
        let fwht_wdown = gpu_xform.has_hadamard_role("wdown");
        let fwht_qkv_2pass = gpu_xform.has_hadamard_2pass_role("qkv");
        let fwht_wo_2pass = gpu_xform.has_hadamard_2pass_role("wo");
        let fwht_gate_up_2pass = gpu_xform.has_hadamard_2pass_role("gate_up");
        let fwht_wdown_2pass = gpu_xform.has_hadamard_2pass_role("wdown");
        if fwht_qkv && d_model % 128 != 0 {
            return Err(format!(
                "Hadamard role 'qkv' requires d_model % 128 == 0, got {}",
                d_model
            ));
        }
        if fwht_wo && head_dim % 128 != 0 {
            return Err(format!(
                "Hadamard role 'wo' requires head_dim % 128 == 0, got {}",
                head_dim
            ));
        }
        if fwht_gate_up && d_model % 128 != 0 {
            return Err(format!(
                "Hadamard role 'gate_up' requires d_model % 128 == 0, got {}",
                d_model
            ));
        }
        if fwht_wdown && d_ffn % 128 != 0 {
            return Err(format!(
                "Hadamard role 'wdown' requires d_ffn % 128 == 0, got {}",
                d_ffn
            ));
        }
        if fwht_qkv_2pass {
            if !fwht_qkv {
                return Err(
                    "2-pass Hadamard role 'qkv' requires 1-pass 'qkv' to also be enabled"
                        .to_string(),
                );
            }
            if hp.use_layer_norm {
                return Err(
                    "2-pass Hadamard role 'qkv' is unsupported with LayerNorm".to_string(),
                );
            }
            if !(256..=4096).contains(&d_model) || d_model % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard role 'qkv' requires 256 <= d_model <= 4096 and d_model % 128 == 0, got {}",
                    d_model
                ));
            }
        }
        if fwht_wo_2pass {
            if !fwht_wo {
                return Err(
                    "2-pass Hadamard role 'wo' requires 1-pass 'wo' to also be enabled"
                        .to_string(),
                );
            }
            if head_dim % 128 != 0 || !(256..=4096).contains(&q_dim) || q_dim % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard role 'wo' requires head_dim % 128 == 0 and 256 <= q_dim <= 4096 (q_dim % 128 == 0), got head_dim={} q_dim={}",
                    head_dim, q_dim
                ));
            }
        }
        if fwht_gate_up_2pass {
            if !fwht_gate_up {
                return Err(
                    "2-pass Hadamard role 'gate_up' requires 1-pass 'gate_up' to also be enabled"
                        .to_string(),
                );
            }
            if hp.use_layer_norm {
                return Err(
                    "2-pass Hadamard role 'gate_up' is unsupported with LayerNorm".to_string(),
                );
            }
            if !(256..=4096).contains(&d_model) || d_model % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard role 'gate_up' requires 256 <= d_model <= 4096 and d_model % 128 == 0, got {}",
                    d_model
                ));
            }
        }

        let is_non_gated_ffn = model.layers.iter().any(|l| {
            let has_twin = l
                .other_tensors
                .values()
                .any(|d| d.name.ends_with(".ffn_gate_up.weight") || d.name.ends_with("ffn_gate_up.weight"));
            !has_twin && l.ffn_gate.is_none()
        });
        if fwht_wdown_2pass {
            if !fwht_wdown {
                return Err(
                    "2-pass Hadamard role 'wdown' requires 1-pass 'wdown' to also be enabled"
                        .to_string(),
                );
            }
            if is_non_gated_ffn {
                return Err(
                    "2-pass Hadamard role 'wdown' requires a gated FFN".to_string(),
                );
            }
            if !(256..=16384).contains(&d_ffn) || d_ffn % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard role 'wdown' requires 256 <= d_ffn <= 16384 and d_ffn % 128 == 0, got {}",
                    d_ffn
                ));
            }
        }
        let use_layer_norm = hp.use_layer_norm;
        let post_norm = hp.post_norm;
        let has_position_embd =
            hp.has_position_embd || model.global_tensors.position_embd.is_some();

        let ctx = CudaContext::for_selector(gpu_device)?;
        ctx.make_current()?;
        let api = &ctx.api;

        let mut stream_compute: CUstream = ptr::null_mut();
        let mut stream_dma: CUstream = ptr::null_mut();
        ctx.check_driver_rc(
            // SAFETY: Context is current and `stream_compute` receives a new non-blocking stream handle.
            unsafe { (api.cu_stream_create)(&mut stream_compute, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(compute)",
        )?;
        let mut streams_guard = CudaStreamsCleanup {
            api,
            stream_compute,
            stream_dma,
            armed: true,
        };
        ctx.check_driver_rc(
            // SAFETY: Context is current and `stream_dma` receives a new non-blocking stream handle.
            unsafe { (api.cu_stream_create)(&mut stream_dma, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(dma)",
        )?;
        streams_guard.stream_dma = stream_dma;

        // 1. Plan 2D layer spans (zero-copy `.geru` `GpuTcI8*`/`UnifiedI8Row*` OR on-load repack from `.gguf`/CPU-`.geru`).
        let enc_by_name: HashMap<&str, StorageEncoding> = standalone_view
            .map(|v| {
                v.tensors()
                    .iter()
                    .map(|e| (e.name.as_str(), e.encoding))
                    .collect()
            })
            .unwrap_or_default();
        let srel_by_name: HashMap<&str, u64> = standalone_view
            .map(|v| {
                v.tensors()
                    .iter()
                    .map(|e| (e.name.as_str(), e.scales_rel_offset))
                    .collect()
            })
            .unwrap_or_default();
        let mmap_bytes = mmap.data();
        let (mut layer_plans, max_layer_bytes) = if onload_plan.needs_repack {
            let plans: Vec<LayerPlanGpu> =
                onload_plan.layers.iter().map(|lp| lp.gpu_plan.clone()).collect();
            (plans, onload_plan.max_layer_bytes)
        } else if num_layers == 0 {
            (Vec::new(), 0u64)
        } else {
            let view = standalone_view
                .ok_or_else(|| "Prepacked CUDA path requires standalone .geru view".to_string())?;
            let mut plans = Vec::with_capacity(num_layers);
            let mut max_bytes = 0u64;
            for (l_idx, layer) in model.layers.iter().enumerate() {
                let (lr_start, lr_end) = view
                    .layer_byte_range(l_idx as u32)
                    .ok_or_else(|| format!("Missing layers_region byte span for layer {}", l_idx))?;
                let layer_region_abs = view.header().layers_region_offset + lr_start;
                let layer_region_end_abs = view.header().layers_region_offset + lr_end;

                let twin_desc_opt = layer
                    .other_tensors
                    .values()
                    .find(|d| {
                        d.name.ends_with(".ffn_gate_up.weight")
                            || d.name.ends_with("ffn_gate_up.weight")
                    })
                    .cloned();
                let mut min_2d_abs = u64::MAX;
                let mut max_2d_abs_end = 0u64;
                for d in [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &layer.attn_output,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    &layer.ffn_down,
                ]
                .into_iter()
                .flatten()
                .chain(twin_desc_opt.iter())
                {
                    min_2d_abs = min_2d_abs.min(d.abs_file_offset);
                    max_2d_abs_end = max_2d_abs_end.max(d.abs_file_offset.saturating_add(d.byte_len));
                }
                let (base_2d_abs, end_2d_abs) = if min_2d_abs < max_2d_abs_end {
                    let down = (min_2d_abs & !4095u64).max(layer_region_abs);
                    let up = align_up_u64(max_2d_abs_end, 4096).min(layer_region_end_abs);
                    (down, up.max(down))
                } else {
                    (layer_region_abs, layer_region_end_abs)
                };

                let has_unified_tensor = [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &layer.attn_output,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    &layer.ffn_down,
                ]
                .into_iter()
                .flatten()
                .chain(twin_desc_opt.iter())
                .any(|d| {
                    enc_by_name.get(d.name.as_str()).is_some_and(|e| {
                        matches!(
                            e,
                            StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux
                        )
                    })
                });

                if has_unified_tensor {
                    let mut cur_off = 0u64;
                    let mut map_desc = |opt: &Option<TensorDesc>,
                                        expected_in: usize,
                                        expected_out: usize|
                     -> Result<LayerMatrixSpec, String> {
                        let Some(d) = opt.as_ref() else {
                            return Ok(LayerMatrixSpec::default());
                        };
                        let safe_name = || geru_format::sanitize_for_terminal(&d.name);
                        let enc = enc_by_name
                            .get(d.name.as_str())
                            .copied()
                            .ok_or_else(|| format!("Missing encoding for '{}'", safe_name()))?;
                        let kind = storage_to_gpu_kind(enc).ok_or_else(|| {
                            format!("Unsupported GPU encoding {:?} on '{}'", enc, safe_name())
                        })?;
                        if d.abs_file_offset < base_2d_abs
                            || d.abs_file_offset
                                .checked_add(d.byte_len)
                                .is_none_or(|e| e > end_2d_abs)
                        {
                            return Err(format!("Tensor '{}' outside 2D layer {} span", safe_name(), l_idx));
                        }
                        let gpu_len = match enc {
                            StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux => {
                                let srel = srel_by_name
                                    .get(d.name.as_str())
                                    .copied()
                                    .ok_or_else(|| {
                                        format!("Missing scales_rel_offset for '{}'", safe_name())
                                    })?;
                                if srel == 0 || srel > d.byte_len {
                                    return Err(format!(
                                        "Invalid unified GPU slice {} B for '{}' (payload {} B)",
                                        srel, safe_name(), d.byte_len
                                    ));
                                }
                                srel
                            }
                            _ => d.byte_len,
                        };
                        cur_off = align_up_u64(cur_off, VRAM_SUBALLOC_ALIGN);
                        let rel_off = cur_off;
                        cur_off += gpu_len;
                        Ok(LayerMatrixSpec {
                            kind,
                            rel_offset_in_layer: rel_off,
                            byte_len: gpu_len,
                            in_dim: expected_in as u32,
                            out_dim: expected_out as u32,
                            src_file_offset: d.abs_file_offset,
                        })
                    };

                    let q = map_desc(&layer.attn_q, d_model, q_dim)?;
                    let k = map_desc(&layer.attn_k, d_model, kv_dim)?;
                    let v = map_desc(&layer.attn_v, d_model, kv_dim)?;
                    let o = map_desc(&layer.attn_output, q_dim, d_model)?;
                    let gate = map_desc(&layer.ffn_gate, d_model, d_ffn)?;
                    let up = map_desc(&layer.ffn_up, d_model, d_ffn)?;
                    let down = map_desc(&layer.ffn_down, d_ffn, d_model)?;
                    let gate_up_twin = if twin_desc_opt.is_some() {
                        Some(map_desc(&twin_desc_opt, d_model, d_ffn * 2)?)
                    } else {
                        None
                    };
                    let span_len = align_up_u64(cur_off, 4096);
                    max_bytes = max_bytes.max(span_len);
                    plans.push(LayerPlanGpu {
                        layer_idx: l_idx,
                        layers_region_start: 0,
                        byte_len: span_len,
                        pinned_vram_offset: None,
                        contiguous_from_layers_region: false,
                        q,
                        k,
                        v,
                        o,
                        gate,
                        up,
                        down,
                        gate_up_twin,
                        needs_f32_ffn_act: true,
                        needs_q8_ffn_act: false,
                    });
                } else {
                    let span_len = end_2d_abs - base_2d_abs;

                    let map_desc = |opt: &Option<TensorDesc>,
                                    expected_in: usize,
                                    expected_out: usize|
                     -> Result<LayerMatrixSpec, String> {
                        let Some(d) = opt.as_ref() else {
                            return Ok(LayerMatrixSpec::default());
                        };
                        let safe_name = || geru_format::sanitize_for_terminal(&d.name);
                        let enc = enc_by_name
                            .get(d.name.as_str())
                            .copied()
                            .ok_or_else(|| format!("Missing encoding for '{}'", safe_name()))?;
                        let kind = storage_to_gpu_kind(enc).ok_or_else(|| {
                            format!("Unsupported GPU encoding {:?} on '{}'", enc, safe_name())
                        })?;
                        if d.abs_file_offset < base_2d_abs
                            || d.abs_file_offset
                                .checked_add(d.byte_len)
                                .is_none_or(|e| e > end_2d_abs)
                        {
                            return Err(format!("Tensor '{}' outside 2D layer {} span", safe_name(), l_idx));
                        }
                        Ok(LayerMatrixSpec {
                            kind,
                            rel_offset_in_layer: d.abs_file_offset - base_2d_abs,
                            byte_len: d.byte_len,
                            in_dim: expected_in as u32,
                            out_dim: expected_out as u32,
                            src_file_offset: d.abs_file_offset,
                        })
                    };

                    let q = map_desc(&layer.attn_q, d_model, q_dim)?;
                    let k = map_desc(&layer.attn_k, d_model, kv_dim)?;
                    let v = map_desc(&layer.attn_v, d_model, kv_dim)?;
                    let o = map_desc(&layer.attn_output, q_dim, d_model)?;
                    let gate = map_desc(&layer.ffn_gate, d_model, d_ffn)?;
                    let up = map_desc(&layer.ffn_up, d_model, d_ffn)?;
                    let down = map_desc(&layer.ffn_down, d_ffn, d_model)?;
                    let gate_up_twin = if twin_desc_opt.is_some() {
                        Some(map_desc(&twin_desc_opt, d_model, d_ffn * 2)?)
                    } else {
                        None
                    };

                    max_bytes = max_bytes.max(span_len);
                    plans.push(LayerPlanGpu {
                        layer_idx: l_idx,
                        layers_region_start: base_2d_abs,
                        byte_len: span_len,
                        pinned_vram_offset: None,
                        contiguous_from_layers_region: true,
                        q,
                        k,
                        v,
                        o,
                        gate,
                        up,
                        down,
                        gate_up_twin,
                        needs_f32_ffn_act: true,
                        needs_q8_ffn_act: false,
                    });
                }
            }
            (plans, max_bytes)
        };

        // 2. Pack `meta_buf` & `rope_buf`
        let mut meta_bytes = Vec::<u8>::with_capacity(2 * 1024 * 1024);
        let push_f32_slice = |buf: &mut Vec<u8>, s: &[f32]| -> u64 {
            let aligned = align_up_u64(buf.len() as u64, VRAM_SUBALLOC_ALIGN) as usize;
            buf.resize(aligned, 0);
            let off = buf.len() as u64;
            for &x in s {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            off
        };
        let out_norm_off = if !pinned_output_norm.is_empty() {
            push_f32_slice(&mut meta_bytes, pinned_output_norm)
        } else {
            u64::MAX
        };
        let out_norm_bias_off =
            extract_1d_f32_from_mmap(mmap_bytes, &model.global_tensors.output_norm_bias, d_model)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
        let tok_embd_norm_off =
            extract_1d_f32_from_mmap(mmap_bytes, &model.global_tensors.token_embd_norm, d_model)
                .map(|mut v| {
                    if hp.norm_plus_one {
                        for x in &mut v {
                            *x += 1.0;
                        }
                    }
                    push_f32_slice(&mut meta_bytes, &v)
                })
                .unwrap_or(u64::MAX);
        let tok_embd_norm_bias_off = extract_1d_f32_from_mmap(
            mmap_bytes,
            &model.global_tensors.token_embd_norm_bias,
            d_model,
        )
        .map(|v| push_f32_slice(&mut meta_bytes, &v))
        .unwrap_or(u64::MAX);

        let (pos_embd_off, pos_embd_rows) = if let Some(ref pd) = model.global_tensors.position_embd {
            if pd.dims.len() == 2 && pd.dims[0] as usize == d_model && pd.dims[1] > 0 {
                let rows = pd.dims[1] as usize;
                if let Some(vals) = extract_f32_tensor_from_mmap(
                    mmap_bytes,
                    &model.global_tensors.position_embd,
                    rows * d_model,
                )? {
                    (push_f32_slice(&mut meta_bytes, &vals), rows as u32)
                } else {
                    (u64::MAX, 0)
                }
            } else {
                (u64::MAX, 0)
            }
        } else {
            (u64::MAX, 0)
        };
        let (tt_embd_off, tt_embd_rows) = if let Some(ref td) = model.global_tensors.token_types {
            if td.dims.len() == 2 && td.dims[0] as usize == d_model && td.dims[1] > 0 {
                let rows = td.dims[1] as usize;
                if let Some(vals) = extract_f32_tensor_from_mmap(
                    mmap_bytes,
                    &model.global_tensors.token_types,
                    rows * d_model,
                )? {
                    (push_f32_slice(&mut meta_bytes, &vals), rows as u32)
                } else {
                    (u64::MAX, 0)
                }
            } else {
                (u64::MAX, 0)
            }
        } else {
            (u64::MAX, 0)
        };

        let init_rope_seq = rope_table.max_seq_len.max(hp.context_length.min(4096)).max(64);
        let eff_rope;
        let rope_ref = if has_position_embd {
            eff_rope = identity_rope_table(init_rope_seq, head_dim);
            &eff_rope
        } else if init_rope_seq > rope_table.max_seq_len {
            eff_rope = RopeTable::new_with_neox(init_rope_seq, head_dim, rope_table.rope_theta, hp.rope_neox);
            &eff_rope
        } else {
            rope_table
        };
        let mut rope_bytes = Vec::<u8>::with_capacity((rope_ref.cos_table.len() + rope_ref.sin_table.len()) * 4 + 512);
        let rope_cos_off = push_f32_slice(&mut rope_bytes, &rope_ref.cos_table);
        let rope_sin_off = push_f32_slice(&mut rope_bytes, &rope_ref.sin_table);

        let mut layer_norm_offs = Vec::with_capacity(num_layers);
        for (l_idx, layer) in model.layers.iter().enumerate() {
            let pn = &pinned_layer_norms[l_idx];
            let attn_norm = push_f32_slice(&mut meta_bytes, &pn.attn_norm);
            let attn_norm_bias =
                extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_norm_bias, d_model)
                    .map(|v| push_f32_slice(&mut meta_bytes, &v))
                    .unwrap_or(u64::MAX);
            let ffn_norm = push_f32_slice(&mut meta_bytes, &pn.ffn_norm);
            let ffn_norm_bias =
                extract_1d_f32_from_mmap(mmap_bytes, &layer.ffn_norm_bias, d_model)
                    .map(|v| push_f32_slice(&mut meta_bytes, &v))
                    .unwrap_or(u64::MAX);
            let attn_q_norm = pn.attn_q_norm.as_ref().map(|g| push_f32_slice(&mut meta_bytes, g)).unwrap_or(u64::MAX);
            let attn_k_norm = pn.attn_k_norm.as_ref().map(|g| push_f32_slice(&mut meta_bytes, g)).unwrap_or(u64::MAX);
            let attn_post_norm = if !pn.attn_post_norm.is_empty() {
                push_f32_slice(&mut meta_bytes, &pn.attn_post_norm)
            } else {
                u64::MAX
            };
            let attn_post_norm_bias =
                extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_post_norm_bias, d_model)
                    .map(|v| push_f32_slice(&mut meta_bytes, &v))
                    .unwrap_or(u64::MAX);
            let ffn_post_norm = if !pn.ffn_post_norm.is_empty() {
                push_f32_slice(&mut meta_bytes, &pn.ffn_post_norm)
            } else {
                u64::MAX
            };
            let ffn_post_norm_bias =
                extract_1d_f32_from_mmap(mmap_bytes, &layer.ffn_post_norm_bias, d_model)
                    .map(|v| push_f32_slice(&mut meta_bytes, &v))
                    .unwrap_or(u64::MAX);
            let q_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_q_bias, q_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let k_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_k_bias, kv_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let v_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_v_bias, kv_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let o_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_output_bias, d_model)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let ffn_up_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.ffn_up_bias, d_ffn)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let ffn_down_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.ffn_down_bias, d_model)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            layer_norm_offs.push((
                attn_norm,
                attn_norm_bias,
                ffn_norm,
                ffn_norm_bias,
                attn_q_norm,
                attn_k_norm,
                attn_post_norm,
                attn_post_norm_bias,
                ffn_post_norm,
                ffn_post_norm_bias,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                ffn_up_bias,
                ffn_down_bias,
            ));
        }

        // 3. Allocate fixed VRAM & I/O slabs FIRST so `plan_gpu_layer_residency` measures exact free VRAM.
        let (_, baseline_board_vram_bytes, _) = ctx.query_vram_usage();
        let mut meta_buf = CudaDeviceBuf::alloc(&ctx, meta_bytes.len().max(256) as u64)?;
        if let Err(e) = ctx.check_driver_rc(
            // SAFETY: `meta_buf` covers `meta_bytes.len()` bytes; synchronized before `meta_bytes` drops.
            unsafe {
                (api.cu_memcpy_htod_async)(
                    meta_buf.ptr,
                    meta_bytes.as_ptr() as *const c_void,
                    meta_bytes.len(),
                    stream_compute,
                )
            },
            "cuMemcpyHtoDAsync(meta)",
        ) {
            meta_buf.destroy(api);
            return Err(e);
        }
        let mut rope_buf = match CudaDeviceBuf::alloc(&ctx, rope_bytes.len().max(256) as u64) {
            Ok(b) => b,
            Err(e) => {
                // SAFETY: Drain in-flight `meta_buf` H2D copy before freeing `meta_buf`.
                unsafe {
                    let _ = (api.cu_stream_synchronize)(stream_compute);
                }
                meta_buf.destroy(api);
                return Err(e);
            }
        };
        if let Err(e) = ctx.check_driver_rc(
            // SAFETY: `rope_buf` covers `rope_bytes.len()` bytes; `stream_compute` syncs before freeing/returning.
            unsafe {
                (api.cu_memcpy_htod_async)(
                    rope_buf.ptr,
                    rope_bytes.as_ptr() as *const c_void,
                    rope_bytes.len(),
                    stream_compute,
                )
            },
            "cuMemcpyHtoDAsync(rope)",
        ) {
            // SAFETY: Synchronize `stream_compute` so async H2D finishes before destroying buffers.
            unsafe {
                let _ = (api.cu_stream_synchronize)(stream_compute);
            }
            rope_buf.destroy(api);
            meta_buf.destroy(api);
            return Err(e);
        }
        if let Err(e) = ctx.check_driver_rc(
            // SAFETY: Synchronize `stream_compute` so `meta_bytes`/`rope_bytes` uploads complete before drop.
            unsafe { (api.cu_stream_synchronize)(stream_compute) },
            "cuStreamSynchronize(meta_rope_init)",
        ) {
            rope_buf.destroy(api);
            meta_buf.destroy(api);
            return Err(e);
        }

        // Build `MetaVramLayout` device pointers
        let base_meta = meta_buf.ptr;
        let ptr_or_zero = |off: u64| if off == u64::MAX { 0 } else { base_meta + off };
        let meta = MetaVramLayout {
            output_norm_bda: ptr_or_zero(out_norm_off),
            output_norm_bias_bda: ptr_or_zero(out_norm_bias_off),
            token_embd_norm_bda: ptr_or_zero(tok_embd_norm_off),
            token_embd_norm_bias_bda: ptr_or_zero(tok_embd_norm_bias_off),
            position_embd_bda: ptr_or_zero(pos_embd_off),
            position_embd_rows: pos_embd_rows as usize,
            token_types_bda: ptr_or_zero(tt_embd_off),
            token_types_rows: tt_embd_rows as usize,
            layers: layer_norm_offs
                .into_iter()
                .map(|t| LayerNormBdas {
                    attn_norm: base_meta + t.0,
                    attn_norm_bias: ptr_or_zero(t.1),
                    ffn_norm: base_meta + t.2,
                    ffn_norm_bias: ptr_or_zero(t.3),
                    attn_q_norm: ptr_or_zero(t.4),
                    attn_k_norm: ptr_or_zero(t.5),
                    attn_post_norm: ptr_or_zero(t.6),
                    attn_post_norm_bias: ptr_or_zero(t.7),
                    ffn_post_norm: ptr_or_zero(t.8),
                    ffn_post_norm_bias: ptr_or_zero(t.9),
                    q_bias: ptr_or_zero(t.10),
                    k_bias: ptr_or_zero(t.11),
                    v_bias: ptr_or_zero(t.12),
                    o_bias: ptr_or_zero(t.13),
                    ffn_up_bias: ptr_or_zero(t.14),
                    ffn_down_bias: ptr_or_zero(t.15),
                })
                .collect(),
        };

        let has_output_norm = !pinned_output_norm.is_empty();
        let f32_input = use_layer_norm
            || post_norm
            || has_position_embd
            || meta.token_embd_norm_bda != 0
            || meta.token_types_bda != 0;
        let base_flags = Self::default_cuda_scratch_flags(
            head_dim,
            is_non_gated_ffn,
            use_layer_norm && has_output_norm,
        );
        let init_cap = DEFAULT_SCRATCH_CAP_TOKENS.min(hp.context_length.max(256));
        let init_transient = init_cap.min(CUDA_CAUSAL_CHUNK_TOKENS);
        let scratch_layout = ScratchVramLayout::build_with_flags(
            0,
            init_cap,
            init_cap,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
            base_flags,
        );
        let mut scratch_buf = match CudaDeviceBuf::alloc(&ctx, scratch_layout.total_bytes) {
            Ok(b) => b,
            Err(e) => {
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };
        let scratch = ScratchVramLayout::build_with_flags(
            scratch_buf.ptr,
            init_cap,
            init_cap,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
            base_flags,
        );
        let splitk_max_elems = (q_dim + 2 * kv_dim).max(2 * d_ffn).max(d_model).max(1024);
        let splitk_bytes = splitk_partial_buf_bytes_for_arch(&ctx.arch_profile, splitk_max_elems);
        let mut splitk_partial_buf = match CudaDeviceBuf::alloc(&ctx, splitk_bytes) {
            Ok(b) => b,
            Err(e) => {
                scratch_buf.destroy(api);
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };

        let (io_in_bytes, io_out_bytes) = Self::io_bytes_for_cap(
            init_cap,
            init_transient,
            init_cap,
            d_model,
            n_heads,
            false,
            f32_input,
        );
        let mut io_in_pinned = match CudaPinnedHostBuf::alloc(
            &ctx,
            io_in_bytes,
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED,
        ) {
            Ok(b) => b,
            Err(e) => {
                splitk_partial_buf.destroy(api);
                scratch_buf.destroy(api);
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };
        let mut io_out_pinned = match CudaPinnedHostBuf::alloc(&ctx, io_out_bytes, CU_MEMHOSTALLOC_PORTABLE) {
            Ok(b) => b,
            Err(e) => {
                io_in_pinned.destroy(api);
                splitk_partial_buf.destroy(api);
                scratch_buf.destroy(api);
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };

        // 4. Residency plan (`max_vram_mb` Tier 1 + `max_ram_mb` Tier 2 + NVMe Tier 3)
        // Reserve target 512t-chunked scratch + KV headroom BEFORE pinning layers so long documents
        // cannot trigger late VRAM OOM during streaming growth.
        let reserve_tokens = hp
            .context_length
            .min(if max_vram_mb.is_some_and(|m| m <= 4096) {
                4096
            } else {
                8192
            })
            .max(init_cap);
        let reserve_scratch_layout = ScratchVramLayout::build_with_flags(
            0,
            reserve_tokens,
            reserve_tokens,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
            base_flags,
        );
        let extra_scratch_reserve = reserve_scratch_layout
            .total_bytes
            .saturating_sub(scratch_buf.bytes);
        let (tot_v_pre, _, free_vram_pre) = ctx.query_vram_usage();
        let avail_phys_ram = crate::telemetry::query_available_physical_ram_bytes();
        let other_engines_vram = if max_vram_mb.is_some() {
            active_engine_vram_bytes()
        } else {
            0
        };
        let non_layer_vram = ctx.driver_ctx_vram_bytes
            .saturating_add(other_engines_vram)
            .saturating_add(meta_buf.bytes)
            .saturating_add(rope_buf.bytes)
            .saturating_add(reserve_scratch_layout.total_bytes)
            .saturating_add(splitk_partial_buf.bytes);
        let fixed_host_ram_bytes = crate::budget::GPU_HOST_BASE_OVERHEAD_BYTES
            .saturating_add(io_in_pinned.bytes as u64)
            .saturating_add(io_out_pinned.bytes as u64);
        let (mut residency, layers_vram_size, ring_vram_offset) = match plan_gpu_layer_residency(
            max_vram_mb,
            max_ram_mb,
            fixed_host_ram_bytes,
            num_layers,
            &mut layer_plans,
            max_layer_bytes,
            stream_slots_cfg,
            non_layer_vram,
            extra_scratch_reserve,
            free_vram_pre,
            tot_v_pre,
            avail_phys_ram,
            allow_shared_vram,
            true,
        ) {
            Ok(r) => r,
            Err(e) => {
                io_out_pinned.destroy(api);
                io_in_pinned.destroy(api);
                splitk_partial_buf.destroy(api);
                scratch_buf.destroy(api);
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };
        let is_resident = residency.is_resident;
        let pinned_layers = residency.pinned_layers;
        let stream_slots = residency.stream_slots;
        let slot_stride = align_up_u64(max_layer_bytes.max(4096), 4096);

        let mut layers_buf = match CudaDeviceBuf::alloc(&ctx, layers_vram_size) {
            Ok(b) => b,
            Err(e) => {
                io_out_pinned.destroy(api);
                io_in_pinned.destroy(api);
                splitk_partial_buf.destroy(api);
                scratch_buf.destroy(api);
                rope_buf.destroy(api);
                meta_buf.destroy(api);
                return Err(e);
            }
        };
        let mut vram_res = ActiveVramReservation::default();
        vram_res.update(
            meta_buf.bytes + rope_buf.bytes + layers_buf.bytes + scratch_buf.bytes + splitk_partial_buf.bytes,
        );

        let can_coalesce_pinned_nvme = pinned_layers > 0
            && (0..num_layers)
                .filter(|&i| residency.layer_is_pinned[i])
                .all(|i| layer_plans[i].contiguous_from_layers_region);

        let te_opt = model.global_tensors.token_embd.as_ref();
        let want_vocab_vram = is_resident
            && max_vram_mb.is_none()
            && crate::geru_env::gpu_vocab_vram_enabled()
            && hp.embed_scale == 1.0
            && te_opt.is_some_and(|te| te.ggml_type == GgmlType::BF16);

        let mut nvme_reader = if pinned_layers > 0 || !is_resident || want_vocab_vram {
            model_path.and_then(|p| NvmeDirectReader::open(p).ok())
        } else {
            None
        };

        // 5. Allocate Tier 2 contiguous pinned Host RAM slab (cascades cleanly to Tier 3 NVMe on OOM or budget limit).
        let mut pinned_overflow_layers: Vec<PinnedOverflowSlot> = Vec::new();
        let overflow_indices = &residency.overflow_layer_indices;
        let planned_ram_layers = residency.pinned_ram_layers.min(overflow_indices.len());
        if planned_ram_layers > 0 && !overflow_indices.is_empty() {
            let mut slot_caps: Vec<usize> = Vec::with_capacity(planned_ram_layers);
            for &l_idx in &overflow_indices[..planned_ram_layers] {
                let plan = &layer_plans[l_idx];
                let len = plan.byte_len as usize;
                let cap = if plan.contiguous_from_layers_region {
                    NvmeDirectReader::checked_required_staging_bytes(plan.layers_region_start, len)?
                } else {
                    len
                };
                slot_caps.push(align_up_usize(cap, NVME_SECTOR_BYTES));
            }
            let mut try_count = planned_ram_layers;
            while try_count > 0 {
                let total_slab_bytes: usize = slot_caps[..try_count].iter().sum();
                if let Ok(slab_buf) =
                    CudaPinnedHostBuf::alloc(&ctx, total_slab_bytes, CU_MEMHOSTALLOC_PORTABLE)
                {
                    let slab = Arc::new(PinnedOverflowSlab {
                        buf: slab_buf,
                        ctx: Arc::clone(&ctx),
                    });
                    pinned_overflow_layers.reserve(try_count);
                    let mut off = 0usize;
                    for &cap in &slot_caps[..try_count] {
                        pinned_overflow_layers.push(PinnedOverflowSlot {
                            // SAFETY: `off + cap <= slab.buf.bytes` by `slot_caps[..try_count]` prefix sum.
                            ptr: unsafe { slab.buf.ptr.add(off) },
                            bytes: cap,
                            _slab: Arc::clone(&slab),
                        });
                        off += cap;
                    }
                    break;
                }
                let drop_n = (try_count / 4).max(1);
                try_count = try_count.saturating_sub(drop_n);
            }
        }
        let ram_count = pinned_overflow_layers.len();
        let mut layer_to_tier2_slot: Vec<Option<usize>> = vec![None; num_layers];
        for (ram_i, &ov_l) in overflow_indices[..ram_count].iter().enumerate() {
            layer_to_tier2_slot[ov_l] = Some(ram_i);
        }

        // 6. Single-pass sequential NVMe upload (Tier-1 VRAM chunks + Tier-2 contiguous pinned slab)
        // with fallback for repack / non-contiguous / mmap paths.
        let use_unified_nvme = nvme_reader.is_some()
            && !onload_plan.needs_repack
            && (pinned_layers == 0 || can_coalesce_pinned_nvme)
            && overflow_indices[..ram_count]
                .iter()
                .all(|&i| layer_plans[i].contiguous_from_layers_region);

        let upload_res: Result<(), String> = (|| {
            if use_unified_nvme {
                enum OpenUploadTask {
                    VramChunk {
                        file_off: u64,
                        len: usize,
                        vram_dst: u64,
                    },
                    Tier2Layer {
                        file_off: u64,
                        len: usize,
                        tier2_slot: usize,
                    },
                }

                let mut tasks: Vec<OpenUploadTask> = Vec::new();
                let mut l = 0usize;
                let mut max_vram_chunk = 0usize;
                while l < num_layers {
                    if residency.layer_is_pinned[l] {
                        let first = &layer_plans[l];
                        let s0 = first.layers_region_start;
                        let vram_off0 = first.pinned_vram_offset.unwrap_or(0);
                        let mut end_l = l + 1;
                        while end_l < num_layers && residency.layer_is_pinned[end_l] {
                            let prev = &layer_plans[end_l - 1];
                            let cur = &layer_plans[end_l];
                            if prev.layers_region_start + prev.byte_len == cur.layers_region_start
                                && prev.pinned_vram_offset.unwrap_or(0) + prev.byte_len
                                    == cur.pinned_vram_offset.unwrap_or(0)
                            {
                                end_l += 1;
                            } else {
                                break;
                            }
                        }
                        let last = &layer_plans[end_l - 1];
                        let total_bytes = (last.layers_region_start + last.byte_len - s0) as usize;
                        let mut off = 0usize;
                        while off < total_bytes {
                            let len = (total_bytes - off).min(CUDA_UPLOAD_CHUNK_BYTES);
                            max_vram_chunk = max_vram_chunk.max(len);
                            tasks.push(OpenUploadTask::VramChunk {
                                file_off: s0 + off as u64,
                                len,
                                vram_dst: layers_buf.ptr + vram_off0 + off as u64,
                            });
                            off += len;
                        }
                        l = end_l;
                    } else if let Some(t2) = layer_to_tier2_slot[l] {
                        let plan = &layer_plans[l];
                        tasks.push(OpenUploadTask::Tier2Layer {
                            file_off: plan.layers_region_start,
                            len: plan.byte_len as usize,
                            tier2_slot: t2,
                        });
                        l += 1;
                    } else {
                        l += 1;
                    }
                }

                if !tasks.is_empty() {
                    let nr = nvme_reader.as_mut().unwrap();
                    let n_slots = if tasks.len() > 1 { 2 } else { 1 };
                    let mut nv_slots = Vec::with_capacity(n_slots);
                    let mut bufs: Vec<CudaPinnedHostBuf> = Vec::new();
                    let mut dma_evs: Vec<CUevent> = Vec::new();
                    let buf_bytes = if max_vram_chunk > 0 {
                        align_up_usize(max_vram_chunk + 2 * NVME_SECTOR_BYTES, NVME_SECTOR_BYTES)
                    } else {
                        0
                    };
                    let mut init_err = None;
                    for _ in 0..n_slots {
                        match NvmeAsyncSlot::new() {
                            Ok(sl) => nv_slots.push(sl),
                            Err(e) => {
                                init_err = Some(e);
                                break;
                            }
                        }
                        if max_vram_chunk > 0 {
                            let mut b = match CudaPinnedHostBuf::alloc(
                                &ctx,
                                buf_bytes,
                                CU_MEMHOSTALLOC_PORTABLE,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    init_err = Some(e);
                                    break;
                                }
                            };
                            let mut ev: CUevent = ptr::null_mut();
                            if let Err(e) = ctx.check_driver_rc(
                                // SAFETY: Context is active and `ev` receives a new non-timed event handle.
                                unsafe {
                                    (api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING)
                                },
                                "cuEventCreate(nvme_unified)",
                            ) {
                                b.destroy(api);
                                init_err = Some(e);
                                break;
                            }
                            bufs.push(b);
                            dma_evs.push(ev);
                        }
                    }
                    if let Some(e) = init_err {
                        // SAFETY: Newly created `dma_evs` have never been recorded on any stream.
                        unsafe {
                            for ev in dma_evs {
                                let _ = (api.cu_event_destroy)(ev);
                            }
                        }
                        for mut b in bufs {
                            b.destroy(api);
                        }
                        return Err(e);
                    }

                    let mut slot_pending_h2d = vec![false; n_slots];
                    let submit_task = |nr: &mut NvmeDirectReader,
                                       nv_slots: &mut [NvmeAsyncSlot],
                                       slot_pending_h2d: &mut [bool],
                                       task_idx: usize,
                                       slot: usize|
                     -> Result<(), String> {
                        match tasks[task_idx] {
                            OpenUploadTask::VramChunk { file_off, len, .. } => {
                                if slot_pending_h2d[slot] {
                                    ctx.check_driver_rc(
                                        // SAFETY: `dma_evs[slot]` was recorded on `stream_dma`; wait before overwriting `bufs[slot]`.
                                        unsafe { (api.cu_event_synchronize)(dma_evs[slot]) },
                                        "cuEventSynchronize(nvme_unified)",
                                    )?;
                                    slot_pending_h2d[slot] = false;
                                }
                                // SAFETY: Prior H2D on `bufs[slot]` completed above and `bufs[slot]` stays pinned until wait/drain.
                                unsafe {
                                    nr.start_read_raw_async(
                                        file_off,
                                        len,
                                        bufs[slot].ptr,
                                        bufs[slot].bytes,
                                        &mut nv_slots[slot],
                                    )
                                }
                            }
                            OpenUploadTask::Tier2Layer {
                                file_off,
                                len,
                                tier2_slot,
                            // SAFETY: `pinned_overflow_layers[tier2_slot]` is uniquely assigned to this task and stays live for the engine.
                            } => unsafe {
                                nr.start_read_raw_async(
                                    file_off,
                                    len,
                                    pinned_overflow_layers[tier2_slot].ptr,
                                    pinned_overflow_layers[tier2_slot].bytes,
                                    &mut nv_slots[slot],
                                )
                            },
                        }
                    };

                    let mut nv_guard = NvmeSlotsDrainGuard::new(nr, nv_slots);
                    let mut run_res: Result<(), String> = Ok(());
                    let pre_n = n_slots.min(tasks.len());
                    for k in 0..pre_n {
                        let (nr_mut, slots_mut) = nv_guard.parts();
                        if let Err(e) = submit_task(
                            nr_mut,
                            slots_mut,
                            &mut slot_pending_h2d,
                            k,
                            k,
                        ) {
                            run_res = Err(e);
                            break;
                        }
                    }
                    if run_res.is_ok() {
                        for k in 0..tasks.len() {
                            let s = k % n_slots;
                            let (pad, got) = {
                                let (nr_mut, slots_mut) = nv_guard.parts();
                                match nr_mut.wait_read_async(&mut slots_mut[s]) {
                                    Ok(v) => v,
                                    Err(e) => {
                                        run_res = Err(e);
                                        break;
                                    }
                                }
                            };
                            match tasks[k] {
                                OpenUploadTask::VramChunk { vram_dst, .. } => {
                                    if let Err(e) = ctx.check_driver_rc(
                                        // SAFETY: `bufs[s]` completed NVMe read and `pad + got <= bufs[s].bytes`; `vram_dst` covers `got` bytes.
                                        unsafe {
                                            (api.cu_memcpy_htod_async)(
                                                vram_dst,
                                                bufs[s].ptr.add(pad) as *const c_void,
                                                got,
                                                stream_dma,
                                            )
                                        },
                                        "cuMemcpyHtoDAsync(nvme_unified)",
                                    ) {
                                        run_res = Err(e);
                                        break;
                                    }
                                    if let Err(e) = ctx.check_driver_rc(
                                        // SAFETY: `dma_evs[s]` and `stream_dma` are live handles in the active context.
                                        unsafe { (api.cu_event_record)(dma_evs[s], stream_dma) },
                                        "cuEventRecord(nvme_unified)",
                                    ) {
                                        run_res = Err(e);
                                        break;
                                    }
                                    slot_pending_h2d[s] = true;
                                }
                                OpenUploadTask::Tier2Layer { tier2_slot, .. } => {
                                    if pad > 0 && got > 0 {
                                        // SAFETY: Source and destination overlap inside `pinned_overflow_layers[tier2_slot]`; `ptr::copy` handles overlap.
                                        unsafe {
                                            ptr::copy(
                                                pinned_overflow_layers[tier2_slot].ptr.add(pad),
                                                pinned_overflow_layers[tier2_slot].ptr,
                                                got,
                                            );
                                        }
                                    }
                                }
                            }
                            let next_k = k + n_slots;
                            if next_k < tasks.len() {
                                let (nr_mut, slots_mut) = nv_guard.parts();
                                if let Err(e) = submit_task(
                                    nr_mut,
                                    slots_mut,
                                    &mut slot_pending_h2d,
                                    next_k,
                                    s,
                                ) {
                                    run_res = Err(e);
                                    break;
                                }
                            }
                        }
                    }
                    let sync_dma = ctx.check_driver_rc(
                        // SAFETY: Drain all H2D copies on `stream_dma` before destroying `dma_evs` and `bufs`.
                        unsafe { (api.cu_stream_synchronize)(stream_dma) },
                        "cuStreamSynchronize(nvme_unified_dma)",
                    );
                    drop(nv_guard);
                    // SAFETY: `stream_dma` was synchronized above so events and buffers are idle.
                    unsafe {
                        for ev in dma_evs {
                            let _ = (api.cu_event_destroy)(ev);
                        }
                    }
                    for mut b in bufs {
                        b.destroy(api);
                    }
                    run_res?;
                    sync_dma?;
                }
                ctx.check_driver_rc(
                    // SAFETY: Synchronize `stream_compute` so async `meta`/`rope` uploads are visible before return.
                    unsafe { (api.cu_stream_synchronize)(stream_compute) },
                    "cuStreamSynchronize(meta_rope)",
                )?;
                return Ok(());
            }

            let onload_slice = onload_plan
                .needs_repack
                .then_some(onload_plan.layers.as_slice());
            let ffn_norms_tmp: Vec<Vec<f32>> = if onload_plan.needs_repack && fold_ffn_gamma {
                (0..num_layers)
                    .map(|i| pinned_layer_norms[i].ffn_norm.clone())
                    .collect()
            } else {
                Vec::new()
            };

            if pinned_layers > 0 {
                // Fallback / on-load repack path: evict mmap after each layer!
                let max_pinned = (0..num_layers)
                    .filter(|&i| residency.layer_is_pinned[i])
                    .map(|i| layer_plans[i].byte_len)
                    .max()
                    .unwrap_or(4096) as usize;
                let mut stg = CudaPinnedHostBuf::alloc(&ctx, max_pinned, CU_MEMHOSTALLOC_PORTABLE)?;
                let mut loop_res = Ok(());
                for l_idx in 0..num_layers {
                    if !residency.layer_is_pinned[l_idx] {
                        continue;
                    }
                    let plan = &layer_plans[l_idx];
                    let dst_ptr = layers_buf.ptr + plan.pinned_vram_offset.unwrap_or(0);
                    let len = plan.byte_len as usize;
                    // SAFETY: `stg.ptr` covers `max_layer_bytes >= len` writable pinned bytes.
                    if let Err(e) = unsafe {
                        stage_layer_into_host_ptr(
                            onload_slice,
                            &ffn_norms_tmp,
                            onload_threads,
                            l_idx,
                            stg.ptr,
                            plan,
                            mmap,
                        )
                    } {
                        loop_res = Err(e);
                        break;
                    }
                    if let Err(e) = ctx.check_driver_rc(
                        // SAFETY: `stg.ptr` holds `len` staged bytes and `dst_ptr` is within `layers_buf`; synchronized right below.
                        unsafe {
                            (api.cu_memcpy_htod_async)(
                                dst_ptr,
                                stg.ptr as *const c_void,
                                len,
                                stream_compute,
                            )
                        },
                        "cuMemcpyHtoDAsync(pinned_layer)",
                    ) {
                        loop_res = Err(e);
                        break;
                    }
                    if let Err(e) = ctx.check_driver_rc(
                        // SAFETY: Wait for `stg` upload before overwriting `stg` on the next layer or freeing it.
                        unsafe { (api.cu_stream_synchronize)(stream_compute) },
                        "cuStreamSynchronize(pinned_layer)",
                    ) {
                        loop_res = Err(e);
                        break;
                    }
                }
                stg.destroy(api);
                loop_res?;
            } else {
                ctx.check_driver_rc(
                    // SAFETY: Ensure `meta_buf`/`rope_buf` async H2D copies complete before returning.
                    unsafe { (api.cu_stream_synchronize)(stream_compute) },
                    "cuStreamSynchronize(init)",
                )?;
            }

            if ram_count > 0 {
                if let Some(ref mut nr) = nvme_reader {
                    let pipe_n = ram_count.min(2);
                    let mut p_slots = Vec::with_capacity(pipe_n);
                    for _ in 0..pipe_n {
                        p_slots.push(NvmeAsyncSlot::new()?);
                    }
                    let mut nv_guard = NvmeSlotsDrainGuard::new(nr, p_slots);
                    let ov_pipe_res: Result<(), String> = (|| {
                        let mut submitted = vec![false; ram_count];
                        for i in 0..pipe_n {
                            let plan = &layer_plans[overflow_indices[i]];
                            if plan.contiguous_from_layers_region {
                                let (nr_mut, slots_mut) = nv_guard.parts();
                                // SAFETY: `pinned_overflow_layers[i]` stays live and unaliased until `wait_read_async` / `NvmeSlotsDrainGuard`.
                                unsafe {
                                    nr_mut.start_read_raw_async(
                                        plan.layers_region_start,
                                        plan.byte_len as usize,
                                        pinned_overflow_layers[i].ptr,
                                        pinned_overflow_layers[i].bytes,
                                        &mut slots_mut[i],
                                    )?;
                                }
                                submitted[i] = true;
                            }
                        }
                        for i in 0..ram_count {
                            let l_idx = overflow_indices[i];
                            let plan = &layer_plans[l_idx];
                            if submitted[i] {
                                let s_idx = i % pipe_n;
                                let (pad, got) = {
                                    let (nr_mut, slots_mut) = nv_guard.parts();
                                    nr_mut.wait_read_async(&mut slots_mut[s_idx])?
                                };
                                if pad > 0 && got > 0 {
                                    // SAFETY: `pad + got <= bytes` inside `pinned_overflow_layers[i]`; `ptr::copy` supports overlap.
                                    unsafe {
                                        ptr::copy(
                                            pinned_overflow_layers[i].ptr.add(pad),
                                            pinned_overflow_layers[i].ptr,
                                            got,
                                        );
                                    }
                                }
                                let next_i = i + pipe_n;
                                if next_i < ram_count {
                                    let np = &layer_plans[overflow_indices[next_i]];
                                    if np.contiguous_from_layers_region {
                                        let (nr_mut, slots_mut) = nv_guard.parts();
                                        // SAFETY: `pinned_overflow_layers[next_i]` is unaliased and `slots_mut[s_idx]` just finished above.
                                        unsafe {
                                            nr_mut.start_read_raw_async(
                                                np.layers_region_start,
                                                np.byte_len as usize,
                                                pinned_overflow_layers[next_i].ptr,
                                                pinned_overflow_layers[next_i].bytes,
                                                &mut slots_mut[s_idx],
                                            )?;
                                        }
                                        submitted[next_i] = true;
                                    }
                                }
                            } else {
                                // SAFETY: `pinned_overflow_layers[i]` covers `plan.byte_len` bytes.
                                unsafe {
                                    stage_layer_into_host_ptr(
                                        onload_slice,
                                        &ffn_norms_tmp,
                                        onload_threads,
                                        l_idx,
                                        pinned_overflow_layers[i].ptr,
                                        plan,
                                        mmap,
                                    )?;
                                }
                            }
                        }
                        Ok(())
                    })();
                    drop(nv_guard);
                    ov_pipe_res?;
                } else {
                    for i in 0..ram_count {
                        let l_idx = overflow_indices[i];
                        let plan = &layer_plans[l_idx];
                        // SAFETY: `pinned_overflow_layers[i]` covers `plan.byte_len` writable bytes.
                        unsafe {
                            stage_layer_into_host_ptr(
                                onload_slice,
                                &ffn_norms_tmp,
                                onload_threads,
                                l_idx,
                                pinned_overflow_layers[i].ptr,
                                plan,
                                mmap,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = upload_res {
            pinned_overflow_layers.clear();
            layers_buf.destroy(api);
            io_out_pinned.destroy(api);
            io_in_pinned.destroy(api);
            splitk_partial_buf.destroy(api);
            scratch_buf.destroy(api);
            rope_buf.destroy(api);
            meta_buf.destroy(api);
            return Err(e);
        }
        residency.pinned_ram_layers = pinned_overflow_layers.len();
        residency.nvme_stream_layers = if is_resident {
            0
        } else {
            residency
                .overflow_layer_indices
                .len()
                .saturating_sub(residency.pinned_ram_layers)
        };
        residency.cache_overflow_in_pinned_ram = residency.pinned_ram_layers > 0;

        // 6b. Optional VRAM-resident `token_embd.weight` (LayerBudget::All + BF16 + embed_scale == 1.0 + >= 512 MiB headroom + reserved scratch).
        let mut vocab_vram_buf: Option<CudaDeviceBuf> = None;
        let mut vocab_rows: usize = 0;
        if want_vocab_vram {
            if let Some(te) = te_opt {
                let v_rows = te.dims.get(1).copied().unwrap_or(0) as usize;
                let expected_bytes = (v_rows as u64).saturating_mul((d_model as u64) * 2);
                let enc_ok = enc_by_name
                    .get(te.name.as_str())
                    .copied()
                    .map_or(true, |enc| enc == StorageEncoding::BF16);
                if enc_ok
                    && v_rows > 0
                    && te.byte_len == expected_bytes
                    && te.byte_len > 0
                    && te.abs_file_offset.saturating_add(te.byte_len) <= mmap_bytes.len() as u64
                {
                    let (_, _, free_vram_post) = ctx.query_vram_usage();
                    const VOCAB_VRAM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
                    if free_vram_post
                        >= te
                            .byte_len
                            .saturating_add(VOCAB_VRAM_HEADROOM_BYTES)
                            .saturating_add(extra_scratch_reserve)
                    {
                        if let Ok(mut vbuf) = CudaDeviceBuf::alloc(&ctx, te.byte_len) {
                            if Self::upload_file_span_chunked(
                                &ctx,
                                nvme_reader.as_mut(),
                                mmap,
                                te.abs_file_offset,
                                te.byte_len as usize,
                                vbuf.ptr,
                                stream_dma,
                            )
                            .is_ok()
                            {
                                vram_res.update(
                                    meta_buf.bytes
                                        + rope_buf.bytes
                                        + layers_buf.bytes
                                        + scratch_buf.bytes
                                        + splitk_partial_buf.bytes
                                        + vbuf.bytes,
                                );
                                vocab_rows = v_rows;
                                vocab_vram_buf = Some(vbuf);
                            } else {
                                vbuf.destroy(api);
                            }
                        }
                    }
                }
            }
        }

        let tier3_indices = &residency.overflow_layer_indices[pinned_overflow_layers.len()..];
        if residency.nvme_stream_layers == 0
            || tier3_indices
                .iter()
                .all(|&i| !layer_plans[i].contiguous_from_layers_region)
        {
            nvme_reader = None;
        }
        let host_slots_count =
            if !is_resident && stream_slots > 0 && residency.nvme_stream_layers > 0 {
                if model_path.is_some() {
                    stream_slots.max(2) + 1
                } else {
                    stream_slots.max(2)
                }
            } else {
                0
            };
        let mut transfer_ring = if !is_resident && stream_slots > 0 {
            match CudaStreamingRing::new(
                &ctx,
                stream_slots,
                host_slots_count,
                slot_stride,
                ring_vram_offset,
            ) {
                Ok(r) => Some(r),
                Err(e) => {
                    if let Some(ref mut vbuf) = vocab_vram_buf {
                        vbuf.destroy(api);
                    }
                    pinned_overflow_layers.clear();
                    layers_buf.destroy(api);
                    io_out_pinned.destroy(api);
                    io_in_pinned.destroy(api);
                    splitk_partial_buf.destroy(api);
                    scratch_buf.destroy(api);
                    rope_buf.destroy(api);
                    meta_buf.destroy(api);
                    return Err(e);
                }
            }
        } else {
            None
        };
        let mut nvme_slots = Vec::new();
        let mut nvme_in_flight = Vec::new();
        if nvme_reader.is_some() && host_slots_count > 0 {
            nvme_slots.reserve(host_slots_count);
            nvme_in_flight.resize(host_slots_count, false);
            for _ in 0..host_slots_count {
                match NvmeAsyncSlot::new() {
                    Ok(sl) => nvme_slots.push(sl),
                    Err(e) => {
                        if let Some(ref mut vbuf) = vocab_vram_buf {
                            vbuf.destroy(api);
                        }
                        pinned_overflow_layers.clear();
                        if let Some(ref mut r) = transfer_ring {
                            r.destroy(api);
                        }
                        layers_buf.destroy(api);
                        io_out_pinned.destroy(api);
                        io_in_pinned.destroy(api);
                        splitk_partial_buf.destroy(api);
                        scratch_buf.destroy(api);
                        rope_buf.destroy(api);
                        meta_buf.destroy(api);
                        return Err(e);
                    }
                }
            }
        }

        let has_q_norm = meta.layers.first().is_some_and(|l| l.attn_q_norm != 0);
        let has_k_norm = meta.layers.first().is_some_and(|l| l.attn_k_norm != 0);
        let (tot_v, _, _) = ctx.query_vram_usage();

        let cos_table_ptr = rope_buf.ptr + rope_cos_off;
        let sin_table_ptr = rope_buf.ptr + rope_sin_off;
        let resident_layers_vram_bytes = layers_buf.bytes;

        let mapped_out_pinned = if ctx.can_map_host {
            CudaPinnedHostBuf::alloc_mapped(&ctx, CUDA_MAPPED_OUT_BYTES).ok()
        } else {
            None
        };

        streams_guard.armed = false;
        drop(streams_guard);

        let keep_onload_for_tier3 =
            onload_plan.needs_repack && !is_resident && residency.nvme_stream_layers > 0;
        let onload_ffn_norms = if keep_onload_for_tier3 && fold_ffn_gamma {
            (0..num_layers)
                .map(|j| pinned_layer_norms[j].ffn_norm.clone())
                .collect()
        } else {
            Vec::new()
        };
        let onload_repack_plans = if keep_onload_for_tier3 {
            Some(onload_plan.layers)
        } else {
            None
        };

        let layer_stream_idx = residency.build_layer_stream_indices();

        let vram_tracker =
            crate::telemetry::ProcessVramTracker::for_self_luid(ctx.device_info.adapter_luid);
        let all_weights_i8_row = !layer_plans.is_empty()
            && layer_plans.iter().all(|lp| {
                let is_row_or_none = |m: &LayerMatrixSpec| {
                    m.kind == GpuWeightKind::None || m.kind == GpuWeightKind::GpuTcI8Row
                };
                lp.gate_up_twin.is_none()
                    && is_row_or_none(&lp.q)
                    && is_row_or_none(&lp.k)
                    && is_row_or_none(&lp.v)
                    && is_row_or_none(&lp.o)
                    && is_row_or_none(&lp.gate)
                    && is_row_or_none(&lp.up)
                    && is_row_or_none(&lp.down)
            });

        let mut eng = Self {
            ctx,
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            num_layers,
            eps,
            rope_theta: rope_ref.rope_theta,
            rope_neox: hp.rope_neox,
            ffn_glu_tanh: hp.ffn_glu_tanh,
            pooling_type: hp.pooling_type,
            context_length: hp.context_length,
            mrl_dim,
            has_output_norm,
            has_q_norm,
            has_k_norm,
            use_layer_norm,
            post_norm,
            has_position_embd,
            default_causal_attention: hp.default_causal_attention,
            is_non_gated_ffn,
            has_token_embd_norm: meta.token_embd_norm_bda != 0,
            has_token_types: meta.token_types_bda != 0,
            fold_attn_gamma,
            fold_ffn_gamma,
            fwht_qkv,
            fwht_wo,
            fwht_gate_up,
            fwht_wdown,
            fwht_qkv_2pass,
            fwht_wo_2pass,
            fwht_gate_up_2pass,
            fwht_wdown_2pass,
            fast_per_row,
            smooth_wdown,
            all_weights_i8_row,
            onload_repack_plans,
            onload_ffn_norms,
            onload_threads,
            meta_buf,
            meta,
            rope_buf,
            cos_table_ptr,
            sin_table_ptr,
            rope_max_seq: rope_ref.max_seq_len,
            layers_buf,
            layer_plans,
            layer_is_pinned: residency.layer_is_pinned,
            overflow_layer_indices: residency.overflow_layer_indices,
            layer_stream_idx,
            is_resident,
            pinned_layers,
            stream_slots,
            pinned_ram_layers: residency.pinned_ram_layers,
            nvme_stream_layers: residency.nvme_stream_layers,
            pinned_overflow_layers,
            nvme_reader,
            nvme_slots,
            nvme_in_flight,
            transfer_ring,
            resident_layers_vram_bytes,
            vocab_vram_buf,
            vocab_rows,
            l2_pin_configured: false,
            max_vram_mb,
            non_layer_vram_bytes: non_layer_vram,
            accounted_vram_bytes: vram_res.take(),
            vram_prefix_cache: None,
            next_prefix_cache_id: 1,
            scratch_buf,
            scratch,
            scratch_flags: base_flags,
            splitk_partial_buf,
            io_in_pinned,
            io_out_pinned,
            mapped_out_pinned,
            io_cap_tokens: init_cap,
            io_cap_transient_tokens: init_transient,
            io_cap_kv_stride: init_cap,
            io_cap_attn_weights: false,
            stream_compute,
            stream_dma,
            graph_cache: VecDeque::with_capacity(CUDA_GRAPH_CACHE_CAP),
            graph_cache_hits: 0,
            graph_cache_captures: 0,
            last_pass_per_layer_syncs: 0,
            prof_events: CudaProfileEvents { events: Vec::new() },
            dma_prof_events: CudaProfileEvents { events: Vec::new() },
            last_graphed_pass_us: None,
            force_shader_clock: false,
            clock_prof_buf: None,
            last_detailed_profile: None,
            vram_tracker,
            baseline_board_vram_bytes,
            peak_vram_bytes: 0,
            total_vram_bytes: tot_v,
            vram_peak_dirty: false,
            dma_bytes_transferred: 0,
            vocab_strict_touched_bytes: 0,
            vocab_strict_min_off: usize::MAX,
            vocab_strict_max_off: 0,
            host_kv_scratch: Vec::new(),
            host_aux_u32: Vec::new(),
            host_token_ids_u32: Vec::new(),
            host_inputs_f32: Vec::new(),
            host_dma_ns_scratch: Vec::new(),
            host_nvme_ns_scratch: Vec::new(),
            host_q_positions: Vec::new(),
            host_doc_spans: Vec::new(),
            host_pool_indices: Vec::new(),
            host_target_indices: Vec::new(),
            host_q_slice_positions: Vec::new(),
            last_launch_err: std::cell::Cell::new(None),
            last_aux_err: std::cell::RefCell::new(None),
        };
        eng.configure_l2_pinning();
        eng.sample_peak_vram();
        Ok(eng)
    }
}
