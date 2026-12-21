// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Bare-metal GPU runtime dispatching between CUDA Driver API (PTX) and Vulkan 1.3/1.4 compute.

pub mod cuda_backend;
pub mod cuda_sys;
mod discovery;
pub mod memory;
pub mod nvme_dma;
pub mod pipelines;
pub mod profiler;
pub mod ptx_kernels;
pub mod repack;
pub mod vk_sys;
mod vulkan_backend;
mod vulkan_context;
mod vulkan_forward;
mod vulkan_pass;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use geru_format::GeruContainerView;

use crate::attention::{AttentionMask, RopeTable};
use crate::cache::PinnedPrefixKvCache;
use crate::embedding::MultiResEmbedding;
use crate::engine::{FlopCounter, PinnedLayerNorms};
use crate::error::GeruError;
use crate::gguf::GgufModel;
use crate::memory::MemoryMappedModel;
use crate::requant::RequantCache;
use crate::rerank::RerankResult;
use crate::scratchpad::VocabEmbedder;
use crate::telemetry::LayerCycleProfile;
use crate::tokenizer::GgufTokenizer;
use crate::types::TensorDesc;

use self::memory::{align_up_u64, GpuWeightKind, LayerPlanGpu, StreamingTransferRing};
pub use self::discovery::nvml_monitor_for_selector;
#[allow(unused_imports)]
pub(crate) use self::discovery::{
    is_gpu_budget_error, plan_gpu_layer_residency, strip_gpu_budget_tag, GPU_BUDGET_ERR_TAG,
};
pub use self::pipelines::PipelineIsaStats;
pub use self::profiler::{
    query_vram_usage, DispatchCategory, GpuBoundaryMetrics, GpuClockBreakdown,
    GpuClockKernelBreakdown, GpuDetailedProfile, GpuDispatchTelemetry, GpuQueryProfiler,
    GpuSubStageMetric, PASS_BOUNDARY_QUERIES, PipelineDispatchCount, QUERIES_PER_LAYER,
    SUB_STAGES_PER_LAYER,
};
pub use self::vk_sys::NvmlMonitor;
use self::vk_sys::*;
pub use self::vulkan_backend::VulkanGpuEngine;
#[allow(unused_imports)]
pub(crate) use self::vulkan_backend::{extract_1d_f32_from_mmap, storage_to_gpu_kind};
pub use self::vulkan_context::VulkanContext;
pub(crate) use self::vulkan_context::{
    has_required_vulkan_subgroup_ops, is_supported_vulkan_subgroup_size,
};
#[allow(unused_imports)]
pub(crate) use self::vulkan_forward::imma_act_flags_for_k;

#[cfg(test)]
#[allow(unused_imports)]
use self::discovery::{plan_nvml_target_resolution, NvmlTargetResolution};
#[cfg(test)]
#[allow(unused_imports)]
use self::memory::LayerMatrixSpec;
#[cfg(test)]
#[allow(unused_imports)]
use self::vulkan_backend::validate_vulkan_matrix_desc;
#[cfg(test)]
#[allow(unused_imports)]
use crate::types::GgmlType;

const DEFAULT_SCRATCH_CAP_TOKENS: usize = 1024;
const UPLOAD_STAGING_CHUNK_BYTES: u64 = 32 * 1024 * 1024;

static ACTIVE_ENGINE_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn active_engine_vram_bytes() -> u64 {
    ACTIVE_ENGINE_VRAM_BYTES.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn update_active_engine_vram_bytes(accounted: &mut u64, new_bytes: u64) {
    let old = *accounted;
    if new_bytes == old {
        return;
    }
    if new_bytes > old {
        ACTIVE_ENGINE_VRAM_BYTES.fetch_add(new_bytes - old, Ordering::Relaxed);
    } else {
        let delta = old - new_bytes;
        loop {
            let cur = ACTIVE_ENGINE_VRAM_BYTES.load(Ordering::Relaxed);
            let next = cur.saturating_sub(delta);
            if ACTIVE_ENGINE_VRAM_BYTES
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
    }
    *accounted = new_bytes;
}

/// RAII reservation helper ensuring process-wide `ACTIVE_ENGINE_VRAM_BYTES`
/// never leaks across early `?` / `Err` returns during GPU engine creation.
#[derive(Default)]
pub(crate) struct ActiveVramReservation {
    accounted: u64,
}

impl ActiveVramReservation {
    #[inline]
    pub(crate) fn update(&mut self, new_bytes: u64) {
        update_active_engine_vram_bytes(&mut self.accounted, new_bytes);
    }

    #[inline]
    pub(crate) fn take(mut self) -> u64 {
        let b = self.accounted;
        self.accounted = 0;
        b
    }
}

impl Drop for ActiveVramReservation {
    fn drop(&mut self) {
        if self.accounted > 0 {
            update_active_engine_vram_bytes(&mut self.accounted, 0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub api_version: u32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub has_dp4a: bool,
    pub has_coopmat: bool,
    pub has_coopmat_f16_16x16x16: bool,
    pub has_coopmat_i8_16x16x32: bool,
    pub int8_imma_supported: bool,
    pub has_vulkan_memory_model: bool,
    pub has_16bit_storage: bool,
    pub has_bda: bool,
    pub has_pipeline_executable_properties: bool,
    pub has_mem_budget_ext: bool,
    pub has_shader_clock: bool,
    pub has_shader_buffer_int64_atomics: bool,
    pub subgroup_size: u32,
    pub max_shared_mem_bytes: u32,
    pub compute_qf: u32,
    pub transfer_qf: u32,
    pub sm_count: u32,
    pub cc_major: u32,
    pub cc_minor: u32,
    pub sm_clock_khz: u32,
    pub mem_clock_khz: u32,
    pub mem_bus_width_bits: u32,
    pub device_uuid: Option<[u8; 16]>,
    pub adapter_luid: Option<(u32, i32)>,
}

#[derive(Debug, Clone, Default)]
pub struct GpuMemoryStats {
    pub resident_layers_vram_bytes: u64,
    pub allocated_vram_bytes: u64,
    pub meta_vram_bytes: u64,
    pub scratch_vram_bytes: u64,
    pub staging_host_bytes: u64,
    pub peak_vram_mib: f64,
    pub total_vram_mib: f64,
    pub pinned_layer_count: usize,
    pub stream_slot_count: usize,
    pub is_resident: bool,
    pub dma_bytes_transferred: u64,
    pub pinned_ram_layer_count: usize,
    pub nvme_stream_layer_count: usize,
    pub pinned_ram_cache_bytes: u64,
    pub non_layer_vram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuResidencyPlan {
    pub is_resident: bool,
    pub pinned_layers: usize,
    pub stream_slots: usize,
    pub cache_overflow_in_pinned_ram: bool,
    pub pinned_ram_layers: usize,
    pub nvme_stream_layers: usize,
    /// Per-layer residency flag (`true` = Tier-1 VRAM pinned; `false` = streamed via ring).
    pub layer_is_pinned: Vec<bool>,
    /// Execution-ordered layer indices (`0..num_layers`) for streamed layers (`!layer_is_pinned[l]`).
    /// Entries `0..pinned_ram_layers` reside in Tier-2 pinned Host RAM (`pinned_overflow_layers`),
    /// and entries `pinned_ram_layers..` stream from Tier-3 NVMe/mmap.
    pub overflow_layer_indices: Vec<usize>,
}

impl GpuResidencyPlan {
    /// Maps each layer index `0..num_layers` to `Some(stream_idx)` when streamed or `None` when pinned.
    pub fn build_layer_stream_indices(&self) -> Vec<Option<usize>> {
        let mut map = vec![None; self.layer_is_pinned.len()];
        for (stream_idx, &l_idx) in self.overflow_layer_indices.iter().enumerate() {
            if let Some(slot) = map.get_mut(l_idx) {
                *slot = Some(stream_idx);
            }
        }
        map
    }
}

/// Builds a per-layer Tier-1 VRAM pinning bitmap and execution-ordered overflow list.
///
/// When `allow_interleaved` is `true` and `0 < pinned_count < num_layers`, keeps a leading
/// contiguous pinned run (`4` or `6` layers when capacity permits) so `stream_dma` pre-upload
/// overlaps with initial compute, then distributes streamed layers evenly across remaining depth
/// so compute layers hide PCIe H2D transfer latency and end on a streamed layer (zero trailing tail).
pub(crate) fn build_layer_residency_schedule(
    num_layers: usize,
    pinned_count: usize,
    allow_interleaved: bool,
) -> (Vec<bool>, Vec<usize>) {
    if num_layers == 0 {
        return (Vec::new(), Vec::new());
    }
    let pinned_clamped = pinned_count.min(num_layers);
    if pinned_clamped == 0 {
        return (vec![false; num_layers], (0..num_layers).collect());
    }
    if pinned_clamped == num_layers {
        return (vec![true; num_layers], Vec::new());
    }
    if !allow_interleaved {
        let mut pinned = vec![false; num_layers];
        pinned[..pinned_clamped].fill(true);
        return (pinned, (pinned_clamped..num_layers).collect());
    }

    let overflow_count = num_layers - pinned_clamped;
    let mut pinned = vec![true; num_layers];
    let mut overflow = Vec::with_capacity(overflow_count);
    if overflow_count == 1 {
        let idx = num_layers - 1;
        pinned[idx] = false;
        overflow.push(idx);
    } else {
        let lead = if pinned_clamped <= 4 {
            pinned_clamped
        } else if pinned_clamped >= 6 && (pinned_clamped - 6) >= 3 * (overflow_count - 1) {
            6
        } else {
            4
        };
        let rem_span = num_layers - lead;
        for k in 0..overflow_count {
            let idx = lead + (k * (rem_span - 1)) / (overflow_count - 1);
            pinned[idx] = false;
            overflow.push(idx);
        }
    }
    (pinned, overflow)
}


/// Unified GPU execution engine dispatching bare-metal CUDA Driver API + PTX (`CUDA`)
/// for GPU-tiled `.geru` containers on NVIDIA GPUs and falling back to bare-metal `Vulkan` for
/// GGUF, CPU-only `.geru` containers, AMD/Intel GPUs, or explicit `GERU_GPU_BACKEND=vulkan`.
pub enum GpuEngine {
    Vulkan(Box<VulkanGpuEngine>),
    Cuda(Box<cuda_backend::CudaGpuEngine>),
}

/// Stages a streamed layer (`l_idx >= pinned`) into Vulkan `StreamingTransferRing[slot]` from:
/// 1) `pinned_overflow_layers` (locked Host RAM overflow cache, 0 disk I/O),
/// 2) overlapped `NvmeDirectReader` + `nvme_host_slots` (1-hop unbuffered NVMe DMA), or
/// 3) `mmap` fallback with immediate chunk PTE eviction.
#[allow(clippy::too_many_arguments)]
fn vk_prepare_stream_layer_staging(
    dev: VkDevice,
    fns: &DeviceFns,
    ring: &mut StreamingTransferRing,
    slot: usize,
    l_idx: usize,
    pinned: usize,
    slots: usize,
    layer_plans: &[LayerPlanGpu],
    pinned_overflow_layers: &[nvme_dma::AlignedHostBuf],
    nvme_reader: &mut Option<nvme_dma::NvmeDirectReader>,
    nvme_host_slots: &mut [nvme_dma::AlignedHostBuf],
    nvme_slots: &mut [nvme_dma::NvmeAsyncSlot],
    nvme_in_flight: &mut [bool],
    mmap: &MemoryMappedModel,
    requant_cache: Option<&RequantCache>,
    measure_dma: bool,
    kick_next_nvme: bool,
) -> Result<(), String> {
    let overflow_idx = l_idx.saturating_sub(pinned);
    if overflow_idx < pinned_overflow_layers.len() {
        let len = layer_plans[l_idx].byte_len as usize;
        let src = pinned_overflow_layers[overflow_idx].as_slice(len);
        // SAFETY: `ring` owns `staging_buf` and synchronizes against prior `xfer_sem` completion.
        return unsafe {
            ring.prepare_layer_staging_bytes(dev, fns, slot, l_idx, src, measure_dma)
        };
    }

    if let Some(ref mut nr) = nvme_reader {
        let plan = &layer_plans[l_idx];
        if plan.contiguous_from_layers_region && slot < nvme_host_slots.len() {
            if !nvme_in_flight[slot] {
                // SAFETY: `nvme_host_slots[slot]` and `nvme_slots[slot]` are owned by `self` and awaited right below or drained on drop.
                unsafe {
                    nr.start_read_async(
                        plan.layers_region_start,
                        plan.byte_len as usize,
                        &mut nvme_host_slots[slot],
                        &mut nvme_slots[slot],
                    )?;
                }
                nvme_in_flight[slot] = true;
            }
            let (pad, got) = nr.wait_read_async(&mut nvme_slots[slot])?;
            nvme_in_flight[slot] = false;
            let src = &nvme_host_slots[slot].as_slice(pad + got)[pad..pad + got];
            // SAFETY: Copies `got` payload bytes into `ring.staging_buf[slot]` after waiting `xfer_sem`.
            unsafe {
                ring.prepare_layer_staging_bytes(dev, fns, slot, l_idx, src, measure_dma)?;
            }
            if kick_next_nvme {
                let next_l = l_idx + slots;
                if next_l < layer_plans.len() && layer_plans[next_l].contiguous_from_layers_region {
                    let np = &layer_plans[next_l];
                    // SAFETY: `nvme_host_slots[slot]` and `nvme_slots[slot]` remain owned by `self` and are drained in `Drop` or next wait.
                    unsafe {
                        nr.start_read_async(
                            np.layers_region_start,
                            np.byte_len as usize,
                            &mut nvme_host_slots[slot],
                            &mut nvme_slots[slot],
                        )?;
                    }
                    nvme_in_flight[slot] = true;
                }
            }
            return Ok(());
        }
    }

    // SAFETY: Fallback mmap copy into `ring.staging_buf[slot]`, immediately evicting touched PTEs.
    unsafe {
        ring.prepare_layer_staging(
            dev,
            fns,
            slot,
            &layer_plans[l_idx],
            mmap,
            requant_cache,
            measure_dma,
        )?;
    }
    crate::gpu::memory::evict_layer_plan_mmap(&layer_plans[l_idx], mmap, requant_cache);
    Ok(())
}

pub(super) fn format_startup_residency_banner(
    backend: &str,
    info: &GpuDeviceInfo,
    mode: &str,
    pinned_layers: usize,
    pinned_ram_layers: usize,
    nvme_stream_layers: usize,
    num_layers: usize,
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
    scratch_vram_bytes: u64,
    vram_used_bytes: u64,
    cu_graph: Option<bool>,
) -> String {
    let mib = 1024.0 * 1024.0;
    let uuid_short = info
        .device_uuid
        .as_ref()
        .map(crate::types::format_gpu_uuid_short)
        .unwrap_or_else(|| "none".to_string());
    let mut tier_parts = vec![format!("{}vram", pinned_layers)];
    if pinned_ram_layers > 0 {
        tier_parts.push(format!("{}ram", pinned_ram_layers));
    }
    if nvme_stream_layers > 0 {
        tier_parts.push(format!("{}nvme", nvme_stream_layers));
    }
    let cu_graph_str = match cu_graph {
        Some(true) => "cuGraph=on",
        Some(false) => "cuGraph=off",
        None => "cuGraph=n/a",
    };
    format!(
        "[GERU-GPU] backend={} device=\"{}\" uuid={} mode={} layers={}/{}({}) weights={:.1}MiB kv={:.1}MiB scratch={:.1}MiB vram={:.0}/{:.0}MiB {}",
        backend,
        geru_format::sanitize_for_terminal(info.name.trim()),
        uuid_short,
        mode,
        pinned_layers,
        num_layers,
        tier_parts.join("+"),
        weights_vram_bytes as f64 / mib,
        kv_vram_bytes as f64 / mib,
        scratch_vram_bytes as f64 / mib,
        vram_used_bytes as f64 / mib,
        info.total_vram_bytes as f64 / mib,
        cu_graph_str,
    )
}

impl GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        model: &GgufModel,
        mmap: &MemoryMappedModel,
        model_path: Option<&Path>,
        standalone_view: Option<&GeruContainerView<'_>>,
        pinned_layer_norms: &[PinnedLayerNorms],
        pinned_output_norm: &[f32],
        rope_table: &RopeTable,
        requant_cache: Option<&RequantCache>,
        max_vram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
    ) -> Result<Self, String> {
        Self::try_new_for_device(
            model,
            mmap,
            model_path,
            standalone_view,
            pinned_layer_norms,
            pinned_output_norm,
            rope_table,
            requant_cache,
            max_vram_mb,
            None,
            stream_slots_cfg,
            mrl_dim,
            crate::types::DevicePreference::Auto,
            crate::geru_env::allow_shared_vram(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_for_device(
        model: &GgufModel,
        mmap: &MemoryMappedModel,
        model_path: Option<&Path>,
        standalone_view: Option<&GeruContainerView<'_>>,
        pinned_layer_norms: &[PinnedLayerNorms],
        pinned_output_norm: &[f32],
        rope_table: &RopeTable,
        requant_cache: Option<&RequantCache>,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        device_pref: crate::types::DevicePreference,
        allow_shared_vram: bool,
    ) -> Result<Self, String> {
        let gpu_dev = crate::geru_env::gpu_device_spec()
            .as_deref()
            .map(crate::types::GpuDeviceSelector::parse)
            .transpose()?
            .unwrap_or(crate::types::GpuDeviceSelector::Auto);
        let strict_cuda = crate::geru_env::strict_cuda()
            || matches!(device_pref, crate::types::DevicePreference::Cuda);
        Self::try_new_with_options(
            model,
            mmap,
            model_path,
            standalone_view,
            pinned_layer_norms,
            pinned_output_norm,
            rope_table,
            requant_cache,
            max_vram_mb,
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            device_pref,
            allow_shared_vram,
            &gpu_dev,
            strict_cuda,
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
        requant_cache: Option<&RequantCache>,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        device_pref: crate::types::DevicePreference,
        allow_shared_vram: bool,
        gpu_device: &crate::types::GpuDeviceSelector,
        strict_cuda: bool,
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
            requant_cache,
            max_vram_mb,
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            device_pref,
            allow_shared_vram,
            gpu_device,
            strict_cuda,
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
        requant_cache: Option<&RequantCache>,
        max_vram_mb: Option<u64>,
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        device_pref: crate::types::DevicePreference,
        allow_shared_vram: bool,
        gpu_device: &crate::types::GpuDeviceSelector,
        strict_cuda: bool,
        num_threads: usize,
        fast_per_row: bool,
        fast_per_row_smooth_wdown: bool,
    ) -> Result<Self, String> {
        crate::engine::EngineConfig::resolve_mrl_dim(mrl_dim, model.hyperparams.embedding_length)
            .map_err(|e| e.to_string())?;
        let backend_ovr = crate::geru_env::gpu_backend_override();
        let effective_strict_cuda = strict_cuda
            || crate::geru_env::strict_cuda()
            || matches!(device_pref, crate::types::DevicePreference::Cuda);

        let emit_banner = |engine: Self| -> Self {
            if crate::geru_env::gpu_verbose() {
                eprintln!("{}", engine.format_residency_banner());
            }
            engine
        };

        if matches!(device_pref, crate::types::DevicePreference::Vulkan) {
            if effective_strict_cuda {
                return Err(
                    "DevicePreference::Vulkan conflicts with --strict-cuda / GERU_STRICT_CUDA=1"
                        .to_string(),
                );
            }
            if matches!(backend_ovr.as_deref(), Some("cuda")) {
                return Err(
                    "DevicePreference::Vulkan conflicts with GERU_GPU_BACKEND=cuda".to_string(),
                );
            }
            return VulkanGpuEngine::try_new_for_device_ex(
                model,
                mmap,
                model_path,
                standalone_view,
                pinned_layer_norms,
                pinned_output_norm,
                rope_table,
                requant_cache,
                max_vram_mb,
                max_ram_mb,
                stream_slots_cfg,
                mrl_dim,
                allow_shared_vram,
                gpu_device,
                fast_per_row,
            )
            .map(|v| emit_banner(Self::Vulkan(Box::new(v))));
        }

        if effective_strict_cuda {
            if matches!(backend_ovr.as_deref(), Some("vulkan")) {
                return Err(
                    "--strict-cuda / DevicePreference::Cuda conflicts with GERU_GPU_BACKEND=vulkan"
                        .to_string(),
                );
            }
            if !matches!(backend_ovr.as_deref(), None | Some("auto") | Some("cuda")) {
                return Err(format!(
                    "Invalid GERU_GPU_BACKEND='{}' (expected 'cuda', 'vulkan', or 'auto')",
                    backend_ovr.as_deref().unwrap_or("")
                ));
            }
            if !crate::geru_env::gpu_imma_enabled() {
                return Err(
                    "CUDA Tensor Core execution disabled by GERU_GPU_IMMA=0 under --strict-cuda"
                        .to_string(),
                );
            }
            return cuda_backend::CudaGpuEngine::try_new_with_options_ex(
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
                fast_per_row,
                fast_per_row_smooth_wdown,
            )
            .map(|c| emit_banner(Self::Cuda(Box::new(c))));
        }

        match backend_ovr.as_deref() {
            Some("vulkan") => {
                return VulkanGpuEngine::try_new_for_device_ex(
                    model,
                    mmap,
                    model_path,
                    standalone_view,
                    pinned_layer_norms,
                    pinned_output_norm,
                    rope_table,
                    requant_cache,
                    max_vram_mb,
                    max_ram_mb,
                    stream_slots_cfg,
                    mrl_dim,
                    allow_shared_vram,
                    gpu_device,
                    fast_per_row,
                )
                .map(|v| emit_banner(Self::Vulkan(Box::new(v))));
            }
            Some("cuda") => {
                return cuda_backend::CudaGpuEngine::try_new_with_options_ex(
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
                    fast_per_row,
                    fast_per_row_smooth_wdown,
                )
                .map(|c| emit_banner(Self::Cuda(Box::new(c))));
            }
            Some("auto") | None => {}
            Some(other) => {
                return Err(format!(
                    "Invalid GERU_GPU_BACKEND='{}' (expected 'cuda', 'vulkan', or 'auto')",
                    other
                ));
            }
        }

        if crate::geru_env::gpu_imma_enabled()
            && cuda_backend::CudaGpuEngine::supports_model(model, standalone_view)
        {
            match cuda_backend::CudaGpuEngine::try_new_with_options_ex(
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
                fast_per_row,
                fast_per_row_smooth_wdown,
            ) {
                Ok(c) => return Ok(emit_banner(Self::Cuda(Box::new(c)))),
                Err(e) => {
                    if is_gpu_budget_error(&e) {
                        return Err(e);
                    }
                    if crate::geru_env::gpu_verbose() {
                        eprintln!("[GERU-GPU] CUDA unavailable ({}), falling back to Vulkan", e);
                    }
                }
            }
        }

        VulkanGpuEngine::try_new_for_device_ex(
            model,
            mmap,
            model_path,
            standalone_view,
            pinned_layer_norms,
            pinned_output_norm,
            rope_table,
            requant_cache,
            max_vram_mb,
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            allow_shared_vram,
            gpu_device,
            fast_per_row,
        )
        .map(|v| emit_banner(Self::Vulkan(Box::new(v))))
    }

    /// Probes whether any GPU backend (`CUDA` or `Vulkan`) is available and
    /// supports `model` for the resolved device preference and selector,
    /// without allocating VRAM or creating weight buffers.
    pub fn is_available_for(
        model: &GgufModel,
        standalone_view: Option<&GeruContainerView<'_>>,
        device_pref: crate::types::DevicePreference,
        gpu_device: &crate::types::GpuDeviceSelector,
        strict_cuda: bool,
    ) -> bool {
        if matches!(device_pref, crate::types::DevicePreference::Cpu) {
            return false;
        }
        let backend_ovr = crate::geru_env::gpu_backend_override();
        let effective_strict_cuda = strict_cuda
            || crate::geru_env::strict_cuda()
            || matches!(device_pref, crate::types::DevicePreference::Cuda);

        let cuda_ready = || -> bool {
            crate::geru_env::gpu_imma_enabled()
                && cuda_backend::CudaGpuEngine::supports_model(model, standalone_view)
                && cuda_backend::CudaContext::probe_available(gpu_device)
        };
        let vulkan_ready = || -> bool {
            VulkanGpuEngine::supports_model(model) && VulkanContext::probe_available(gpu_device)
        };

        if matches!(device_pref, crate::types::DevicePreference::Vulkan) {
            if effective_strict_cuda || matches!(backend_ovr.as_deref(), Some("cuda")) {
                return false;
            }
            return vulkan_ready();
        }

        if effective_strict_cuda {
            if !matches!(backend_ovr.as_deref(), None | Some("auto") | Some("cuda")) {
                return false;
            }
            return cuda_ready();
        }

        match backend_ovr.as_deref() {
            Some("vulkan") => vulkan_ready(),
            Some("cuda") => cuda_ready(),
            Some("auto") | None => cuda_ready() || vulkan_ready(),
            Some(_) => false,
        }
    }

    pub fn format_residency_banner(&self) -> String {
        match self {
            Self::Cuda(c) => c.format_residency_banner(),
            Self::Vulkan(v) => v.format_residency_banner(),
        }
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        match self {
            Self::Cuda(c) => c.d_model,
            Self::Vulkan(v) => v.d_model,
        }
    }

    #[inline]
    pub fn set_mrl_dim(&mut self, mrl_dim: Option<usize>) -> Result<(), GeruError> {
        crate::engine::EngineConfig::resolve_mrl_dim(mrl_dim, self.d_model())?;
        match self {
            Self::Cuda(c) => c.set_mrl_dim(mrl_dim),
            Self::Vulkan(v) => {
                v.mrl_dim = mrl_dim;
                Ok(())
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn cuda_mut(&mut self) -> Option<&mut cuda_backend::CudaGpuEngine> {
        match self {
            Self::Cuda(c) => Some(c),
            Self::Vulkan(_) => None,
        }
    }

    #[inline]
    pub fn cuda_smooth_wdown(&self) -> Option<bool> {
        match self {
            Self::Cuda(c) => Some(c.smooth_wdown),
            Self::Vulkan(_) => None,
        }
    }

    #[inline]
    pub fn down_weight_kinds(&self) -> Vec<GpuWeightKind> {
        match self {
            Self::Cuda(c) => c.layer_plans().iter().map(|lp| lp.down.kind).collect(),
            Self::Vulkan(v) => v.layer_plans.iter().map(|lp| lp.down.kind).collect(),
        }
    }

    #[inline]
    pub fn layer_aligned_bytes(&self) -> Vec<u64> {
        match self {
            Self::Cuda(c) => c
                .layer_plans()
                .iter()
                .map(|lp| align_up_u64(lp.byte_len, 4096))
                .collect(),
            Self::Vulkan(v) => v
                .layer_plans
                .iter()
                .map(|lp| align_up_u64(lp.byte_len, 4096))
                .collect(),
        }
    }

    #[inline]
    pub fn allow_interleaved(&self) -> bool {
        matches!(self, Self::Cuda(_))
    }

    #[inline]
    pub fn active_backend_name(&self) -> &'static str {
        match self {
            Self::Cuda(_) => "CUDA",
            Self::Vulkan(_) => "Vulkan",
        }
    }

    #[inline]
    pub fn inspect_pipeline_isa(&self) -> Result<&[PipelineIsaStats], String> {
        match self {
            Self::Cuda(c) => Ok(c.ctx.isa_stats()),
            Self::Vulkan(v) => v.ctx.inspect_pipeline_isa(),
        }
    }

    #[inline]
    pub fn set_shader_clock(&mut self, enabled: bool) {
        match self {
            Self::Cuda(c) => c.set_shader_clock(enabled),
            Self::Vulkan(v) => v.set_shader_clock(enabled),
        }
    }

    #[inline]
    pub fn device_info(&self) -> &GpuDeviceInfo {
        match self {
            Self::Cuda(c) => c.device_info(),
            Self::Vulkan(v) => v.device_info(),
        }
    }

    #[inline]
    pub fn last_detailed_profile(&self) -> Option<&GpuDetailedProfile> {
        match self {
            Self::Cuda(c) => c.last_detailed_profile(),
            Self::Vulkan(v) => v.last_detailed_profile(),
        }
    }

    #[inline]
    pub fn memory_stats(&mut self) -> GpuMemoryStats {
        match self {
            Self::Cuda(c) => c.memory_stats(),
            Self::Vulkan(v) => v.memory_stats(),
        }
    }

    #[inline]
    pub fn has_bar1_input_buffer(&self) -> bool {
        match self {
            Self::Cuda(_) => false,
            Self::Vulkan(v) => v.has_bar1_input_buffer(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_tokens_with_profile(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        self.embed_tokens_with_profile_and_segments(
            token_ids,
            None,
            vocab_embedder,
            mmap,
            layers_meta,
            requant_cache,
            attention_mask,
            force_full_final_layer,
            collect_profile,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_tokens_with_profile_and_segments(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        match self {
            Self::Cuda(c) => c.embed_tokens_with_profile_and_segments(
                token_ids,
                token_type_ids,
                vocab_embedder,
                mmap,
                attention_mask,
                force_full_final_layer,
                collect_profile,
            ),
            Self::Vulkan(v) => {
                if token_type_ids.is_some() {
                    return Err(GeruError::Custom(
                        "Vulkan backend does not support encoder token_type_ids".to_string(),
                    ));
                }
                v.embed_tokens_with_profile(
                    token_ids,
                    vocab_embedder,
                    mmap,
                    layers_meta,
                    requant_cache,
                    attention_mask,
                    force_full_final_layer,
                    collect_profile,
                )
            }
        }
    }

    pub fn embed_batch_fused(
        &mut self,
        seqs: &[Vec<u32>],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        match self {
            Self::Cuda(c) => c.embed_batch_fused(seqs, vocab_embedder, mmap, attention_mask),
            Self::Vulkan(v) => v.embed_batch_fused(
                seqs,
                vocab_embedder,
                mmap,
                layers_meta,
                requant_cache,
                attention_mask,
            ),
        }
    }

    pub fn build_prefix_cache(
        &mut self,
        prefix_text: &str,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<PinnedPrefixKvCache, GeruError> {
        match self {
            Self::Cuda(c) => c.build_prefix_cache(prefix_text, token_ids, vocab_embedder, mmap),
            Self::Vulkan(v) => v.build_prefix_cache(
                prefix_text,
                token_ids,
                vocab_embedder,
                mmap,
                layers_meta,
                requant_cache,
            ),
        }
    }

    pub fn embed_with_prefix_cache(
        &mut self,
        cache: &PinnedPrefixKvCache,
        suffix_tokens: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        match self {
            Self::Cuda(c) => c.embed_with_prefix_cache(cache, suffix_tokens, vocab_embedder, mmap),
            Self::Vulkan(v) => v.embed_with_prefix_cache(
                cache,
                suffix_tokens,
                vocab_embedder,
                mmap,
                layers_meta,
                requant_cache,
            ),
        }
    }

    pub fn embed_late_chunks(
        &mut self,
        chunks: &[&str],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        match self {
            Self::Cuda(c) => c.embed_late_chunks(chunks, tokenizer, vocab_embedder, mmap),
            Self::Vulkan(v) => v.embed_late_chunks(
                chunks,
                tokenizer,
                vocab_embedder,
                mmap,
                layers_meta,
                requant_cache,
            ),
        }
    }

    pub fn rerank_tokenized(
        &mut self,
        candidates: &[(usize, Vec<u32>, std::ops::Range<usize>)],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        output_desc_opt: &Option<TensorDesc>,
    ) -> Result<(Vec<RerankResult>, FlopCounter), GeruError> {
        match self {
            Self::Cuda(c) => {
                c.rerank_tokenized(candidates, tokenizer, vocab_embedder, mmap, output_desc_opt)
            }
            Self::Vulkan(v) => v.rerank_tokenized(
                candidates,
                tokenizer,
                vocab_embedder,
                mmap,
                layers_meta,
                requant_cache,
                output_desc_opt,
            ),
        }
    }
}


#[cfg(test)]
mod tests;
