// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! VulkanGpuEngine struct, model loading, weight staging, memory accounting, and synchronization barriers.

use std::collections::HashMap;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use geru_format::{GeruContainerView, StorageEncoding};

use crate::attention::RopeTable;
use crate::engine::PinnedLayerNorms;
use crate::error::GeruError;
use crate::gguf::{GgufModel, PoolingType};
use crate::memory::MemoryMappedModel;
use crate::quant::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use crate::requant::RequantCache;
use crate::scratchpad::VocabEmbedder;
use crate::types::{GgmlType, TensorDesc};

use super::discovery::plan_gpu_layer_residency;
use super::memory::{
    align_up_u64, evict_unpinned_mmap_range, hint_mmap_sequential, parallel_copy_nonoverlapping,
    prefetch_mmap_range, GpuBuffer, GpuWeightKind, LayerMatrixSpec, LayerNormBdas, LayerPlanGpu,
    MetaVramLayout, ScratchVramLayout, StreamingTransferRing, VRAM_SUBALLOC_ALIGN,
};
use super::nvme_dma;
use super::profiler::{query_vram_usage, GpuDetailedProfile, GpuQueryProfiler};
use super::vk_sys::*;
use super::vulkan_context::VulkanContext;
use super::{
    active_engine_vram_bytes, format_startup_residency_banner, update_active_engine_vram_bytes,
    ActiveVramReservation, GpuDeviceInfo, GpuMemoryStats, DEFAULT_SCRATCH_CAP_TOKENS,
    UPLOAD_STAGING_CHUNK_BYTES,
};

pub(crate) fn extract_1d_f32_from_mmap(mmap: &[u8], desc: &Option<TensorDesc>, len: usize) -> Option<Vec<f32>> {
    let d = desc.as_ref()?;
    let start = usize::try_from(d.abs_file_offset).ok()?;
    let end = start.checked_add(usize::try_from(d.byte_len).ok()?)?;
    if end > mmap.len() {
        return None;
    }
    let slice = &mmap[start..end];
    let mut out = vec![0.0f32; len];
    match d.ggml_type {
        GgmlType::F32 => {
            for (i, ch) in slice.chunks_exact(4).take(len).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, ch) in slice.chunks_exact(2).take(len).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::BF16 => {
            for (i, ch) in slice.chunks_exact(2).take(len).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        _ => return None,
    }
    Some(out)
}

#[inline]
pub(crate) fn storage_to_gpu_kind(enc: StorageEncoding) -> Option<GpuWeightKind> {
    match enc {
        StorageEncoding::Rowq8TetradU8F32 => Some(GpuWeightKind::Rowq8),
        StorageEncoding::Blockq8TetradU8F16 => Some(GpuWeightKind::Blockq8),
        StorageEncoding::GpuTcI8Row
        | StorageEncoding::UnifiedI8Row
        | StorageEncoding::UnifiedI8RowG128Aux => Some(GpuWeightKind::GpuTcI8Row),
        StorageEncoding::GpuTcI8Group128 => Some(GpuWeightKind::GpuTcI8Group128),
        StorageEncoding::Q8_0 => Some(GpuWeightKind::Q8_0),
        StorageEncoding::F32 => Some(GpuWeightKind::F32),
        StorageEncoding::F16 => Some(GpuWeightKind::F16),
        StorageEncoding::BF16 => Some(GpuWeightKind::BF16),
    }
}

#[inline]
pub(super) fn ggml_to_gpu_kind(ty: GgmlType) -> Option<GpuWeightKind> {
    match ty {
        GgmlType::Q8_0 => Some(GpuWeightKind::Q8_0),
        GgmlType::F32 => Some(GpuWeightKind::F32),
        GgmlType::F16 => Some(GpuWeightKind::F16),
        GgmlType::BF16 => Some(GpuWeightKind::BF16),
        _ => None,
    }
}

pub(super) fn validate_vulkan_matrix_desc(
    d: &TensorDesc,
    kind: GpuWeightKind,
    expected_in: usize,
    expected_out: usize,
    actual_bytes: u64,
) -> Result<(u32, u32), String> {
    let safe_name = geru_format::sanitize_for_terminal(&d.name);
    if d.dims.len() != 2
        || d.dims[0] != expected_in as u64
        || d.dims[1] != expected_out as u64
    {
        return Err(format!(
            "Tensor '{}' geometry mismatch: expected 2D [{}, {}], got {:?}",
            safe_name, expected_in, expected_out, d.dims
        ));
    }
    let in_u32 = u32::try_from(expected_in)
        .map_err(|_| format!("Tensor '{}' in_dim {} exceeds u32", safe_name, expected_in))?;
    let out_u32 = u32::try_from(expected_out)
        .map_err(|_| format!("Tensor '{}' out_dim {} exceeds u32", safe_name, expected_out))?;
    if expected_in == 0 || expected_out == 0 {
        return Err(format!(
            "Tensor '{}' has zero dimension [{}, {}]",
            safe_name, expected_in, expected_out
        ));
    }
    let in64 = expected_in as u64;
    let out64 = expected_out as u64;
    let min_bytes: u64 = match kind {
        GpuWeightKind::None => return Err(format!("Tensor '{}' has GpuWeightKind::None", safe_name)),
        GpuWeightKind::Rowq8 => {
            if expected_in % 32 != 0 || expected_out % 4 != 0 {
                return Err(format!(
                    "Tensor '{}' Rowq8 requires in_dim%32==0 and out_dim%4==0 (got [{}, {}])",
                    safe_name, expected_in, expected_out
                ));
            }
            let panel = out64
                .checked_mul(in64)
                .ok_or_else(|| format!("Tensor '{}' Rowq8 panel overflow", safe_name))?;
            let scales = out64
                .checked_mul(4)
                .ok_or_else(|| format!("Tensor '{}' Rowq8 scales overflow", safe_name))?;
            panel
                .checked_add(scales)
                .ok_or_else(|| format!("Tensor '{}' Rowq8 total overflow", safe_name))?
        }
        GpuWeightKind::Blockq8 => {
            if expected_in % 32 != 0 || expected_out % 4 != 0 {
                return Err(format!(
                    "Tensor '{}' Blockq8 requires in_dim%32==0 and out_dim%4==0 (got [{}, {}])",
                    safe_name, expected_in, expected_out
                ));
            }
            let n_blocks = in64 / 32;
            let panel = out64
                .checked_mul(in64)
                .ok_or_else(|| format!("Tensor '{}' Blockq8 panel overflow", safe_name))?;
            let scales = out64
                .checked_mul(n_blocks)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("Tensor '{}' Blockq8 scales overflow", safe_name))?;
            panel
                .checked_add(scales)
                .ok_or_else(|| format!("Tensor '{}' Blockq8 total overflow", safe_name))?
        }
        GpuWeightKind::GpuTcI8Row => {
            if expected_in % 32 != 0 || expected_out % 16 != 0 {
                return Err(format!(
                    "Tensor '{}' GpuTcI8Row requires in_dim%32==0 and out_dim%16==0 (got [{}, {}])",
                    safe_name, expected_in, expected_out
                ));
            }
            let n_tiles = out64 / 16;
            let stride = in64
                .checked_mul(16)
                .and_then(|v| v.checked_add(64))
                .ok_or_else(|| format!("Tensor '{}' GpuTcI8Row stride overflow", safe_name))?;
            n_tiles
                .checked_mul(stride)
                .ok_or_else(|| format!("Tensor '{}' GpuTcI8Row total overflow", safe_name))?
        }
        GpuWeightKind::GpuTcI8Group128 => {
            if expected_in % 128 != 0 || expected_out % 16 != 0 {
                return Err(format!(
                    "Tensor '{}' GpuTcI8Group128 requires in_dim%128==0 and out_dim%16==0 (got [{}, {}])",
                    safe_name, expected_in, expected_out
                ));
            }
            let n_tiles = out64 / 16;
            let k_groups = in64 / 128;
            n_tiles
                .checked_mul(k_groups)
                .and_then(|v| v.checked_mul(2080))
                .ok_or_else(|| format!("Tensor '{}' GpuTcI8Group128 total overflow", safe_name))?
        }
        GpuWeightKind::Q8_0 => {
            if expected_in % 32 != 0 {
                return Err(format!(
                    "Tensor '{}' Q8_0 requires in_dim%32==0 (got [{}, {}])",
                    safe_name, expected_in, expected_out
                ));
            }
            let n_blocks = in64 / 32;
            out64
                .checked_mul(n_blocks)
                .and_then(|v| v.checked_mul(34))
                .ok_or_else(|| format!("Tensor '{}' Q8_0 total overflow", safe_name))?
        }
        GpuWeightKind::F32 => out64
            .checked_mul(in64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| format!("Tensor '{}' F32 total overflow", safe_name))?,
        GpuWeightKind::F16 | GpuWeightKind::BF16 => out64
            .checked_mul(in64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| format!("Tensor '{}' 16-bit total overflow", safe_name))?,
    };
    if actual_bytes < min_bytes {
        return Err(format!(
            "Tensor '{}' byte length {} < required {} for {:?} [{}, {}]",
            safe_name, actual_bytes, min_bytes, kind, expected_in, expected_out
        ));
    }
    Ok((in_u32, out_u32))
}

pub(super) fn try_allocate_bar1_input_buf(ctx: &VulkanContext, size_bytes: u64) -> Option<GpuBuffer> {
    // SAFETY: Probes mapped BAR1 (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`); cleanly falls
    // back to `None` (`io_buf` BDA) if the GPU lacks BAR1 or its aperture is full.
    unsafe {
        GpuBuffer::allocate(
            ctx.device,
            &ctx.fns,
            &ctx.mem_props,
            size_bytes.max(256 * 1024),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
            &[ctx.compute_qf],
            true,
            true,
        )
        .ok()
    }
}

pub struct VulkanGpuEngine {
    pub ctx: Arc<VulkanContext>,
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
    pub fold_attn_gamma: bool,
    pub fold_ffn_gamma: bool,
    pub fwht_qkv: bool,
    pub fwht_wo: bool,
    pub fwht_gate_up: bool,
    pub fwht_wdown: bool,
    pub fwht_qkv_2pass: bool,
    pub fwht_wo_2pass: bool,
    pub fwht_gate_up_2pass: bool,
    pub fast_per_row: bool,
    pub all_weights_i8_row: bool,

    pub(super) meta_buf: GpuBuffer,
    pub(super) meta: MetaVramLayout,
    pub(super) rope_buf: GpuBuffer,
    pub(super) cos_table_bda: u64,
    pub(super) sin_table_bda: u64,
    pub(super) rope_max_seq: usize,
    pub(super) layers_buf: GpuBuffer,
    pub(super) layer_plans: Vec<LayerPlanGpu>,
    pub(super) is_resident: bool,
    pub(super) pinned_layers: usize,
    pub(super) stream_slots: usize,
    pub(super) pinned_ram_layers: usize,
    pub(super) nvme_stream_layers: usize,
    pub(super) pinned_overflow_layers: Vec<nvme_dma::AlignedHostBuf>,
    pub(super) nvme_reader: Option<nvme_dma::NvmeDirectReader>,
    pub(super) nvme_slots: Vec<nvme_dma::NvmeAsyncSlot>,
    pub(super) nvme_host_slots: Vec<nvme_dma::AlignedHostBuf>,
    pub(super) nvme_in_flight: Vec<bool>,
    pub(super) transfer_ring: Option<StreamingTransferRing>,
    pub(super) resident_layers_vram_bytes: u64,

    pub(super) scratch_buf: GpuBuffer,
    pub(super) scratch: ScratchVramLayout,
    pub(super) io_buf: GpuBuffer,
    pub(super) input_bar1_buf: Option<GpuBuffer>,
    pub(super) clock_prof_buf: Option<GpuBuffer>,

    pub(super) compute_pool: VkCommandPool,
    pub(super) compute_cmd: VkCommandBuffer,
    pub(super) compute_fence: VkFence,
    pub(super) profiler: Option<GpuQueryProfiler>,
    pub(super) force_shader_clock: bool,
    pub(super) last_detailed_profile: Option<GpuDetailedProfile>,
    pub(super) vram_tracker: crate::telemetry::ProcessVramTracker,
    pub(super) baseline_board_vram_bytes: u64,
    pub(super) peak_vram_bytes: u64,
    pub(super) total_vram_bytes: u64,
    pub(super) vram_peak_dirty: bool,
    pub(super) max_vram_mb: Option<u64>,
    pub(super) non_layer_vram_bytes: u64,
    pub(super) accounted_vram_bytes: u64,
    pub(super) host_inputs_f32: Vec<f32>,
    pub(super) host_inputs_bf16: Vec<u16>,
    pub(super) vocab_strict_touched_bytes: usize,
    pub(super) vocab_strict_min_off: usize,
    pub(super) vocab_strict_max_off: usize,
    pub(super) host_kv_scratch: Vec<f32>,
    pub(super) host_aux_u32: Vec<u32>,
}

// SAFETY: `VulkanGpuEngine` owns its command buffers, VRAM buffers, and host scratch synchronously under `&mut self` (just like `GeruEngine`).
unsafe impl Send for VulkanGpuEngine {}

impl Drop for VulkanGpuEngine {
    fn drop(&mut self) {
        // SAFETY: Wait for device idle and cancel/drain all pending async NVMe reads BEFORE
        // dropping `nvme_host_slots` / `pinned_overflow_layers` or releasing Vulkan buffers and pools.
        unsafe {
            let fns = &self.ctx.fns;
            let dev = self.ctx.device;
            let _ = self.ctx.device_wait_idle();

            if let Some(ref nr) = self.nvme_reader {
                nr.cancel_and_drain_slots(&mut self.nvme_slots, Some(&mut self.nvme_in_flight));
            }
            self.nvme_slots.clear();
            self.nvme_in_flight.clear();
            self.nvme_reader = None;
            self.nvme_host_slots.clear();
            self.pinned_overflow_layers.clear();

            if let Some(ref mut prof) = self.profiler {
                prof.destroy(dev, fns);
            }
            if let Some(ref mut ring) = self.transfer_ring {
                ring.destroy(dev, fns);
            }
            if !self.compute_fence.is_null() {
                (fns.destroy_fence)(dev, self.compute_fence, ptr::null());
                self.compute_fence = ptr::null_mut();
            }
            if !self.compute_pool.is_null() {
                (fns.destroy_command_pool)(dev, self.compute_pool, ptr::null());
                self.compute_pool = ptr::null_mut();
            }
            if let Some(ref mut b) = self.clock_prof_buf {
                b.destroy(dev, fns);
            }
            if let Some(ref mut b) = self.input_bar1_buf {
                b.destroy(dev, fns);
            }
            self.io_buf.destroy(dev, fns);
            self.scratch_buf.destroy(dev, fns);
            self.layers_buf.destroy(dev, fns);
            self.rope_buf.destroy(dev, fns);
            self.meta_buf.destroy(dev, fns);
        }
        update_active_engine_vram_bytes(&mut self.accounted_vram_bytes, 0);
    }
}

pub(super) struct VkTryNewGuard<'a> {
    pub(super) ctx: &'a VulkanContext,
    pub(super) compute_pool: VkCommandPool,
    pub(super) compute_fence: VkFence,
    pub(super) meta_buf: Option<GpuBuffer>,
    pub(super) rope_buf: Option<GpuBuffer>,
    pub(super) scratch_buf: Option<GpuBuffer>,
    pub(super) io_buf: Option<GpuBuffer>,
    pub(super) layers_buf: Option<GpuBuffer>,
    pub(super) transfer_ring: Option<StreamingTransferRing>,
    pub(super) profiler: Option<GpuQueryProfiler>,
    pub(super) input_bar1_buf: Option<GpuBuffer>,
}

impl Drop for VkTryNewGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: Cleanup runs only on failed init before the engine takes ownership; no GPU submissions remain active.
        unsafe {
            if self.compute_pool.is_null()
                && self.compute_fence.is_null()
                && self.meta_buf.is_none()
                && self.rope_buf.is_none()
                && self.scratch_buf.is_none()
                && self.io_buf.is_none()
                && self.layers_buf.is_none()
                && self.transfer_ring.is_none()
                && self.profiler.is_none()
                && self.input_bar1_buf.is_none()
            {
                return;
            }
            let dev = self.ctx.device;
            let fns = &self.ctx.fns;
            let _ = self.ctx.device_wait_idle();
            if let Some(mut prof) = self.profiler.take() {
                prof.destroy(dev, fns);
            }
            if let Some(mut ring) = self.transfer_ring.take() {
                ring.destroy(dev, fns);
            }
            if !self.compute_fence.is_null() {
                (fns.destroy_fence)(dev, self.compute_fence, ptr::null());
                self.compute_fence = ptr::null_mut();
            }
            if !self.compute_pool.is_null() {
                (fns.destroy_command_pool)(dev, self.compute_pool, ptr::null());
                self.compute_pool = ptr::null_mut();
            }
            for b in [
                &mut self.input_bar1_buf,
                &mut self.io_buf,
                &mut self.scratch_buf,
                &mut self.layers_buf,
                &mut self.rope_buf,
                &mut self.meta_buf,
            ] {
                if let Some(mut buf) = b.take() {
                    buf.destroy(dev, fns);
                }
            }
        }
    }
}

impl VulkanGpuEngine {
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
        max_ram_mb: Option<u64>,
        stream_slots_cfg: usize,
        mrl_dim: Option<usize>,
        allow_shared_vram: bool,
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
            max_ram_mb,
            stream_slots_cfg,
            mrl_dim,
            allow_shared_vram,
            &crate::types::GpuDeviceSelector::Auto,
        )
    }

    pub(super) fn check_model_support(model: &GgufModel) -> Result<(), String> {
        let hp = &model.hyperparams;
        let has_non_gated_ffn = model
            .layers
            .iter()
            .any(|l| l.ffn_gate.is_none() && l.tensor_names.iter().all(|n| !n.contains("ffn_gate")));
        if hp.use_layer_norm || hp.post_norm || hp.has_position_embd || has_non_gated_ffn {
            return Err(
                "Encoder architecture (LayerNorm / post-norm / learned position embeddings / non-gated GeLU) requires CUDA backend; Vulkan encoder path is not supported"
                    .to_string(),
            );
        }
        if hp.head_dim == 0 || hp.head_dim > 512 || hp.head_dim % 2 != 0 {
            return Err(format!("Unsupported head_dim {} for Vulkan GPU backend", hp.head_dim));
        }
        if hp.embedding_length > 8192 {
            return Err(format!(
                "Unsupported embedding_length {} (> 8192) for Vulkan GPU backend",
                hp.embedding_length
            ));
        }
        Ok(())
    }

    pub fn supports_model(model: &GgufModel) -> bool {
        Self::check_model_support(model).is_ok()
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
        allow_shared_vram: bool,
        gpu_device: &crate::types::GpuDeviceSelector,
    ) -> Result<Self, String> {
        Self::try_new_for_device_ex(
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
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_for_device_ex(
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
        allow_shared_vram: bool,
        gpu_device: &crate::types::GpuDeviceSelector,
        fast_per_row: bool,
    ) -> Result<Self, String> {
        crate::engine::EngineConfig::resolve_mrl_dim(mrl_dim, model.hyperparams.embedding_length)
            .map_err(|e| e.to_string())?;
        Self::check_model_support(model)?;
        let hp = &model.hyperparams;

        let ctx = VulkanContext::for_selector(gpu_device)?;
        let dev = ctx.device;
        let fns = &ctx.fns;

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
        let xform_spec = standalone_view
            .map(|v| geru_format::GpuTransformSpec::from_kv_map(v.kv()))
            .transpose()
            .map_err(|e| format!("Invalid GPU transform metadata: {}", e))?
            .unwrap_or_default();
        let is_unified_layout = standalone_view
            .and_then(|v| v.kv().get(geru_format::keys::GERU_LAYOUT))
            .and_then(geru_format::GeruKvValue::as_str)
            == Some(geru_format::LAYOUT_UNIFIED_FAST_ROW);
        let existing_fast_row = standalone_view
            .and_then(|v| v.kv().get(geru_format::keys::GPU_FAST_PER_ROW))
            .and_then(geru_format::GeruKvValue::as_bool)
            .unwrap_or(false);
        let fast_per_row = fast_per_row || is_unified_layout || existing_fast_row;
        let fold_attn_gamma = xform_spec.has_gamma_folded_role("attn");
        let fold_ffn_gamma = xform_spec.has_gamma_folded_role("ffn");
        if xform_spec.has_hadamard_2pass_role("wdown") {
            return Err("Vulkan backend does not yet support 2-pass Hadamard on 'wdown'; use CUDA".to_string());
        }
        let fwht_qkv = xform_spec.has_hadamard_role("qkv");
        let fwht_wo = xform_spec.has_hadamard_role("wo");
        let fwht_gate_up = xform_spec.has_hadamard_role("gate_up");
        let fwht_wdown = xform_spec.has_hadamard_role("wdown");
        let fwht_qkv_2pass = xform_spec.has_hadamard_2pass_role("qkv");
        let fwht_wo_2pass = xform_spec.has_hadamard_2pass_role("wo");
        let fwht_gate_up_2pass = xform_spec.has_hadamard_2pass_role("gate_up");
        if (fwht_qkv
            || fwht_wo
            || fwht_gate_up
            || fwht_wdown
            || fwht_qkv_2pass
            || fwht_wo_2pass
            || fwht_gate_up_2pass)
            && !ctx.guaranteed_subgroup_32
        {
            return Err(format!(
                "Hadamard-128 (FWHT) on Vulkan requires guaranteed subgroup_size == 32 (got subgroup_size={}, subgroup_size_control_pinned={})",
                ctx.device_info.subgroup_size,
                ctx.pin_subgroup_32
            ));
        }
        if (fwht_qkv_2pass || fwht_wo_2pass || fwht_gate_up_2pass)
            && ctx.pipelines.rmsnorm_quant_q8_1_h2p.is_null()
        {
            return Err(format!(
                "2-pass Hadamard-128 on Vulkan requires subgroup_size == 32 and >= {} B compute shared memory (got subgroup_size={}, max_shared_mem={} B)",
                super::pipelines::RMSNORM_H2P_SHARED_MEM_BYTES,
                ctx.device_info.subgroup_size,
                ctx.device_info.max_shared_mem_bytes,
            ));
        }
        if fwht_qkv_2pass {
            if !fwht_qkv {
                return Err(
                    "2-pass Hadamard on 'qkv' requires 1-pass 'qkv' to also be enabled"
                        .to_string(),
                );
            }
            if hp.use_layer_norm {
                return Err("2-pass Hadamard on 'qkv' is unsupported with LayerNorm".to_string());
            }
            if !(256..=4096).contains(&d_model) || d_model % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard on QKV on Vulkan requires 256 <= d_model <= 4096 and d_model % 128 == 0 (got {})",
                    d_model
                ));
            }
        }
        if fwht_wo_2pass {
            if !fwht_wo {
                return Err(
                    "2-pass Hadamard on 'wo' requires 1-pass 'wo' to also be enabled".to_string(),
                );
            }
            if head_dim % 128 != 0 || !(256..=4096).contains(&q_dim) || q_dim % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard on W_o on Vulkan requires head_dim % 128 == 0 and 256 <= q_dim <= 4096 and q_dim % 128 == 0 (got head_dim={}, q_dim={})",
                    head_dim, q_dim
                ));
            }
        }
        if fwht_gate_up_2pass {
            if !fwht_gate_up {
                return Err(
                    "2-pass Hadamard on 'gate_up' requires 1-pass 'gate_up' to also be enabled"
                        .to_string(),
                );
            }
            if hp.use_layer_norm {
                return Err(
                    "2-pass Hadamard on 'gate_up' is unsupported with LayerNorm".to_string(),
                );
            }
            if !(256..=4096).contains(&d_model) || d_model % 128 != 0 {
                return Err(format!(
                    "2-pass Hadamard on GateUp on Vulkan requires 256 <= d_model <= 4096 and d_model % 128 == 0 (got {})",
                    d_model
                ));
            }
        }
        if (fwht_qkv || fwht_gate_up) && d_model % 128 != 0 {
            return Err(format!(
                "Hadamard-128 on QKV/GateUp requires d_model % 128 == 0 (got {})",
                d_model
            ));
        }
        if fwht_wo && (head_dim % 128 != 0 || q_dim % 128 != 0) {
            return Err(format!(
                "Hadamard-128 on W_o requires head_dim % 128 == 0 (got {})",
                head_dim
            ));
        }
        if fwht_wdown && d_ffn % 128 != 0 {
            return Err(format!(
                "Hadamard-128 on W_down requires d_ffn % 128 == 0 (got {})",
                d_ffn
            ));
        }

        // 1. Build per-layer weight matrix layouts (zero-copy `.geru` `layers_region` OR packed GGUF).
        let enc_by_name: Option<HashMap<&str, StorageEncoding>> = standalone_view.map(|v| {
            v.tensors()
                .iter()
                .map(|e| (e.name.as_str(), e.encoding))
                .collect()
        });
        let srel_by_name: Option<HashMap<&str, u64>> = standalone_view.map(|v| {
            v.tensors()
                .iter()
                .map(|e| (e.name.as_str(), e.scales_rel_offset))
                .collect()
        });

        let mmap_bytes = mmap.data();
        let mut layer_plans: Vec<LayerPlanGpu> = Vec::with_capacity(num_layers);
        let mut max_layer_bytes = 0u64;

        for (l_idx, layer) in model.layers.iter().enumerate() {
            if let Some(view) = standalone_view {
                let (lr_start, lr_end) = view
                    .layer_byte_range(l_idx as u32)
                    .ok_or_else(|| format!("Missing layers_region byte span for layer {}", l_idx))?;
                let layer_region_abs = view.header().layers_region_offset + lr_start;
                let layer_region_end_abs = view.header().layers_region_offset + lr_end;

                // Trim leading 1D norms/biases (if any) from `layers_buf` / DMA
                // so only the quantized 2D weight matrices (including `ffn_gate_up.weight` twins) are spanned.
                let twin_desc_opt = layer
                    .other_tensors
                    .values()
                    .find(|d| d.name.ends_with(".ffn_gate_up.weight") || d.name.ends_with("ffn_gate_up.weight"))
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
                    enc_by_name
                        .as_ref()
                        .and_then(|m| m.get(d.name.as_str()).copied())
                        .is_some_and(|e| {
                            matches!(
                                e,
                                StorageEncoding::UnifiedI8Row
                                    | StorageEncoding::UnifiedI8RowG128Aux
                            )
                        })
                });

                if has_unified_tensor {
                    let mut cur_off = 0u64;
                    let mut map_desc = |opt: &Option<TensorDesc>, expected_in: usize, expected_out: usize| -> Result<LayerMatrixSpec, String> {
                        let Some(d) = opt.as_ref() else {
                            return Ok(LayerMatrixSpec::default());
                        };
                        let safe_name = || geru_format::sanitize_for_terminal(&d.name);
                        let enc = enc_by_name
                            .as_ref()
                            .and_then(|m| m.get(d.name.as_str()).copied())
                            .ok_or_else(|| format!("Missing encoding for '{}'", safe_name()))?;
                        let kind = storage_to_gpu_kind(enc).ok_or_else(|| {
                            format!("Unsupported GPU storage encoding {:?} on '{}'", enc, safe_name())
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
                                    .as_ref()
                                    .and_then(|m| m.get(d.name.as_str()).copied())
                                    .ok_or_else(|| format!("Missing scales_rel_offset for '{}'", safe_name()))?;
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
                        let (in_dim, out_dim) = validate_vulkan_matrix_desc(
                            d,
                            kind,
                            expected_in,
                            expected_out,
                            gpu_len,
                        )?;
                        cur_off = align_up_u64(cur_off, VRAM_SUBALLOC_ALIGN);
                        let rel_off = cur_off;
                        cur_off = cur_off
                            .checked_add(gpu_len)
                            .ok_or_else(|| format!("Layer {} unified VRAM offset overflow", l_idx))?;
                        Ok(LayerMatrixSpec {
                            kind,
                            rel_offset_in_layer: rel_off,
                            byte_len: gpu_len,
                            in_dim,
                            out_dim,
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

                    let needs_f32_ffn = !down.kind.needs_q8_1_act() && down.kind != GpuWeightKind::None;
                    let needs_q8_ffn = down.kind.needs_q8_1_act();
                    let span_len = align_up_u64(cur_off, 4096);

                    max_layer_bytes = max_layer_bytes.max(span_len);
                    layer_plans.push(LayerPlanGpu {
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
                        needs_f32_ffn_act: needs_f32_ffn,
                        needs_q8_ffn_act: needs_q8_ffn,
                    });
                } else {
                    let span_len = end_2d_abs.checked_sub(base_2d_abs).ok_or_else(|| {
                        format!("Layer {} 2D span underflow ({} < {})", l_idx, end_2d_abs, base_2d_abs)
                    })?;

                    let map_desc = |opt: &Option<TensorDesc>, expected_in: usize, expected_out: usize| -> Result<LayerMatrixSpec, String> {
                        let Some(d) = opt.as_ref() else {
                            return Ok(LayerMatrixSpec::default());
                        };
                        let safe_name = || geru_format::sanitize_for_terminal(&d.name);
                        let enc = enc_by_name
                            .as_ref()
                            .and_then(|m| m.get(d.name.as_str()).copied())
                            .ok_or_else(|| format!("Missing encoding for '{}'", safe_name()))?;
                        let kind = storage_to_gpu_kind(enc).ok_or_else(|| {
                            format!("Unsupported GPU storage encoding {:?} on '{}'", enc, safe_name())
                        })?;
                        if d.abs_file_offset < base_2d_abs
                            || d.abs_file_offset
                                .checked_add(d.byte_len)
                                .is_none_or(|e| e > end_2d_abs)
                        {
                            return Err(format!("Tensor '{}' outside 2D layer {} span", safe_name(), l_idx));
                        }
                        let (in_dim, out_dim) = validate_vulkan_matrix_desc(
                            d,
                            kind,
                            expected_in,
                            expected_out,
                            d.byte_len,
                        )?;
                        Ok(LayerMatrixSpec {
                            kind,
                            rel_offset_in_layer: d.abs_file_offset - base_2d_abs,
                            byte_len: d.byte_len,
                            in_dim,
                            out_dim,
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

                    let needs_f32_ffn = !down.kind.needs_q8_1_act() && down.kind != GpuWeightKind::None;
                    let needs_q8_ffn = down.kind.needs_q8_1_act();

                    max_layer_bytes = max_layer_bytes.max(span_len);
                    layer_plans.push(LayerPlanGpu {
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
                        needs_f32_ffn_act: needs_f32_ffn,
                        needs_q8_ffn_act: needs_q8_ffn,
                    });
                }
            } else {
                let mut cur_off = 0u64;
                let mut pack_desc = |opt: &Option<TensorDesc>, expected_in: usize, expected_out: usize| -> Result<LayerMatrixSpec, String> {
                    let Some(d) = opt.as_ref() else {
                        return Ok(LayerMatrixSpec::default());
                    };
                    let (kind, req_bytes, in_dim, out_dim) = if let Some(rq_bytes) =
                        requant_cache.and_then(|rq| rq.lookup(d.abs_file_offset))
                    {
                        let rq = requant_cache.unwrap();
                        let kind = if rq.lookup_blockq8(d.abs_file_offset).is_some() {
                            GpuWeightKind::Blockq8
                        } else if rq.lookup_rowq8(d.abs_file_offset).is_some() {
                            GpuWeightKind::Rowq8
                        } else {
                            GpuWeightKind::Q8_0
                        };
                        let actual = rq_bytes.len() as u64;
                        let (in_d, out_d) = validate_vulkan_matrix_desc(
                            d,
                            kind,
                            expected_in,
                            expected_out,
                            actual,
                        )?;
                        (kind, actual, in_d, out_d)
                    } else {
                        let safe_name = || geru_format::sanitize_for_terminal(&d.name);
                        let kind = ggml_to_gpu_kind(d.ggml_type).ok_or_else(|| {
                            format!(
                                "Unsupported GGUF type {:?} on '{}' for Vulkan GPU backend",
                                d.ggml_type, safe_name()
                            )
                        })?;
                        let row_bytes = d
                            .ggml_type
                            .checked_byte_size_for_elements(expected_in)
                            .ok_or_else(|| format!("GGUF tensor '{}' row_bytes overflow", safe_name()))?
                            as u64;
                        let req_bytes = (expected_out as u64)
                            .checked_mul(row_bytes)
                            .ok_or_else(|| format!("GGUF tensor '{}' size overflow", safe_name()))?;
                        let (in_d, out_d) = validate_vulkan_matrix_desc(
                            d,
                            kind,
                            expected_in,
                            expected_out,
                            d.byte_len,
                        )?;
                        if d.byte_len < req_bytes
                            || d.abs_file_offset
                                .checked_add(req_bytes)
                                .is_none_or(|e| e > mmap_bytes.len() as u64)
                        {
                            return Err(format!("GGUF tensor '{}' out of bounds", safe_name()));
                        }
                        (kind, req_bytes, in_d, out_d)
                    };
                    let rel = cur_off;
                    cur_off = align_up_u64(cur_off + req_bytes, VRAM_SUBALLOC_ALIGN);
                    Ok(LayerMatrixSpec {
                        kind,
                        rel_offset_in_layer: rel,
                        byte_len: req_bytes,
                        in_dim,
                        out_dim,
                        src_file_offset: d.abs_file_offset,
                    })
                };

                let q = pack_desc(&layer.attn_q, d_model, q_dim)?;
                let k = pack_desc(&layer.attn_k, d_model, kv_dim)?;
                let v = pack_desc(&layer.attn_v, d_model, kv_dim)?;
                let o = pack_desc(&layer.attn_output, q_dim, d_model)?;
                let gate = pack_desc(&layer.ffn_gate, d_model, d_ffn)?;
                let up = pack_desc(&layer.ffn_up, d_model, d_ffn)?;
                let down = pack_desc(&layer.ffn_down, d_ffn, d_model)?;
                let span_len = align_up_u64(cur_off, 4096);

                let needs_f32_ffn = !down.kind.needs_q8_1_act() && down.kind != GpuWeightKind::None;
                let needs_q8_ffn = down.kind.needs_q8_1_act();

                max_layer_bytes = max_layer_bytes.max(span_len);
                layer_plans.push(LayerPlanGpu {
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
                    gate_up_twin: None,
                    needs_f32_ffn_act: needs_f32_ffn,
                    needs_q8_ffn_act: needs_q8_ffn,
                });
            }
        }
        if standalone_view.is_none() && fast_per_row {
            eprintln!(
                "[GERU-VULKAN] Note: --fast-per-row on raw GGUF keeps native GGUF weights on Vulkan (use `geru-pack convert <src.gguf> -o <out.geru>` to create a unified_fast_row .geru container)."
            );
        }
        let has_i8_g128_weights = layer_plans.iter().any(|p| {
            p.matrices_all()
                .any(|m| m.kind == GpuWeightKind::GpuTcI8Group128)
        });
        if has_i8_g128_weights && !ctx.guaranteed_subgroup_32 {
            return Err(format!(
                "i8_g128 weights on Vulkan require guaranteed subgroup_size == 32 (got {})",
                ctx.device_info.subgroup_size
            ));
        }
        if fwht_qkv || fwht_wo || fwht_gate_up || fwht_qkv_2pass || fwht_wo_2pass || fwht_gate_up_2pass
        {
            let is_float_weight = |k: GpuWeightKind| {
                matches!(k, GpuWeightKind::F32 | GpuWeightKind::F16 | GpuWeightKind::BF16)
            };
            let is_tetrad_coopmat_only =
                |k: GpuWeightKind| matches!(k, GpuWeightKind::Rowq8 | GpuWeightKind::Blockq8);
            let imma_hw_enabled = ctx.device_info.int8_imma_supported
                && crate::geru_env::gpu_imma_enabled()
                && ctx.guaranteed_subgroup_32
                && !ctx.pipelines.gemm_i8_imma_m32.is_null()
                && !ctx.pipelines.gemm_i8_imma_m64.is_null();
            let mat_eligible_imma = |m: &LayerMatrixSpec| Self::mat_can_imma_with_flag(m, imma_hw_enabled);
            for plan in &layer_plans {
                if fwht_qkv || fwht_qkv_2pass {
                    if is_float_weight(plan.q.kind)
                        || is_float_weight(plan.k.kind)
                        || is_float_weight(plan.v.kind)
                    {
                        return Err(format!(
                            "Vulkan Hadamard on 'qkv' (layer {}) does not support F32/F16/BF16 weights; pack quantized weights instead",
                            plan.layer_idx
                        ));
                    }
                    let any_imma_panel = plan.q.kind.is_imma_panel()
                        || plan.k.kind.is_imma_panel()
                        || plan.v.kind.is_imma_panel();
                    let any_coop_tetrad = is_tetrad_coopmat_only(plan.q.kind)
                        || is_tetrad_coopmat_only(plan.k.kind)
                        || is_tetrad_coopmat_only(plan.v.kind);
                    let any_imma_exec = mat_eligible_imma(&plan.q)
                        || mat_eligible_imma(&plan.k)
                        || mat_eligible_imma(&plan.v);
                    let any_non_imma_exec = !mat_eligible_imma(&plan.q)
                        || !mat_eligible_imma(&plan.k)
                        || !mat_eligible_imma(&plan.v);
                    if (any_imma_panel && any_coop_tetrad) || (any_imma_exec && any_non_imma_exec) {
                        return Err(format!(
                            "Vulkan Hadamard on 'qkv' (layer {}) cannot mix IMMA and CoopMat/DP4A execution across Q/K/V",
                            plan.layer_idx
                        ));
                    }
                }
                if (fwht_wo || fwht_wo_2pass) && is_float_weight(plan.o.kind) {
                    return Err(format!(
                        "Vulkan Hadamard on 'wo' (layer {}) does not support F32/F16/BF16 weights; pack quantized weights instead",
                        plan.layer_idx
                    ));
                }
                if fwht_gate_up || fwht_gate_up_2pass {
                    if is_float_weight(plan.gate.kind)
                        || is_float_weight(plan.up.kind)
                        || plan.gate_up_twin.as_ref().is_some_and(|t| is_float_weight(t.kind))
                    {
                        return Err(format!(
                            "Vulkan Hadamard on 'gate_up' (layer {}) does not support F32/F16/BF16 weights; pack quantized weights instead",
                            plan.layer_idx
                        ));
                    }
                    if plan.gate_up_twin.is_none() && plan.gate.kind != GpuWeightKind::None {
                        let any_imma_exec =
                            mat_eligible_imma(&plan.gate) || mat_eligible_imma(&plan.up);
                        let any_non_imma_exec =
                            !mat_eligible_imma(&plan.gate) || !mat_eligible_imma(&plan.up);
                        if ((plan.gate.kind.is_imma_panel() || plan.up.kind.is_imma_panel())
                            && (is_tetrad_coopmat_only(plan.gate.kind)
                                || is_tetrad_coopmat_only(plan.up.kind)))
                            || (any_imma_exec && any_non_imma_exec)
                        {
                            return Err(format!(
                                "Vulkan Hadamard on 'gate_up' (layer {}) cannot mix IMMA and CoopMat/DP4A execution across Gate/Up",
                                plan.layer_idx
                            ));
                        }
                    }
                }
            }
        }

        // 2. Pack `meta_vram_buf` (output norm, RoPE tables, per-layer 1D norms + optional QKV biases).
        let mut meta_bytes: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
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

        let init_rope_seq = rope_table.max_seq_len.max(hp.context_length.min(4096)).max(64);
        let eff_rope;
        let rope_ref = if init_rope_seq > rope_table.max_seq_len {
            eff_rope = RopeTable::new_with_neox(init_rope_seq, head_dim, rope_table.rope_theta, hp.rope_neox);
            &eff_rope
        } else {
            rope_table
        };
        let mut rope_bytes: Vec<u8> = Vec::with_capacity((rope_ref.cos_table.len() + rope_ref.sin_table.len()) * 4 + 512);
        let rope_cos_off = push_f32_slice(&mut rope_bytes, &rope_ref.cos_table);
        let rope_sin_off = push_f32_slice(&mut rope_bytes, &rope_ref.sin_table);

        let mut layer_norm_offs = Vec::with_capacity(num_layers);
        for (l_idx, layer) in model.layers.iter().enumerate() {
            let pn = &pinned_layer_norms[l_idx];
            let attn_norm = push_f32_slice(&mut meta_bytes, &pn.attn_norm);
            let ffn_norm = push_f32_slice(&mut meta_bytes, &pn.ffn_norm);
            let attn_q_norm = pn
                .attn_q_norm
                .as_ref()
                .map(|g| push_f32_slice(&mut meta_bytes, g))
                .unwrap_or(u64::MAX);
            let attn_k_norm = pn
                .attn_k_norm
                .as_ref()
                .map(|g| push_f32_slice(&mut meta_bytes, g))
                .unwrap_or(u64::MAX);
            let attn_post_norm = if !pn.attn_post_norm.is_empty() {
                push_f32_slice(&mut meta_bytes, &pn.attn_post_norm)
            } else {
                u64::MAX
            };
            let ffn_post_norm = if !pn.ffn_post_norm.is_empty() {
                push_f32_slice(&mut meta_bytes, &pn.ffn_post_norm)
            } else {
                u64::MAX
            };
            let q_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_q_bias, q_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let k_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_k_bias, kv_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            let v_bias = extract_1d_f32_from_mmap(mmap_bytes, &layer.attn_v_bias, kv_dim)
                .map(|v| push_f32_slice(&mut meta_bytes, &v))
                .unwrap_or(u64::MAX);
            layer_norm_offs.push((
                attn_norm,
                ffn_norm,
                attn_q_norm,
                attn_k_norm,
                attn_post_norm,
                ffn_post_norm,
                q_bias,
                k_bias,
                v_bias,
            ));
        }

        // 3. Create compute command pool, command buffer, and fence first; layer residency is
        // resolved after allocating fixed VRAM slabs (`meta_buf`, `rope_buf`, `scratch_buf`, `io_buf`).
        let pool_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: ctx.compute_qf,
        };
        let mut compute_pool: VkCommandPool = ptr::null_mut();
        // SAFETY: valid device & compute queue family.
        unsafe {
            vk_check(
                (fns.create_command_pool)(dev, &pool_ci, ptr::null(), &mut compute_pool),
                "vkCreateCommandPool(compute)",
            )?;
        }
        let cmd_ai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: compute_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut compute_cmd: VkCommandBuffer = ptr::null_mut();
        let fence_ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut compute_fence: VkFence = ptr::null_mut();
        // SAFETY: `dev`, `fns`, and `compute_pool` are valid; `compute_pool` is destroyed if allocation or fence creation fails.
        unsafe {
            if let Err(e) = vk_check(
                (fns.allocate_command_buffers)(dev, &cmd_ai, &mut compute_cmd),
                "vkAllocateCommandBuffers(compute)",
            ) {
                (fns.destroy_command_pool)(dev, compute_pool, ptr::null());
                return Err(e);
            }
            if let Err(e) = vk_check(
                (fns.create_fence)(dev, &fence_ci, ptr::null(), &mut compute_fence),
                "vkCreateFence(compute)",
            ) {
                (fns.destroy_command_pool)(dev, compute_pool, ptr::null());
                return Err(e);
            }
        }

        // 5. Allocate VRAM slabs (`meta_buf`, `layers_buf`, `scratch_buf`) and `io_buf`.
        let (_, baseline_board_vram_bytes, _) = query_vram_usage(
            &ctx.inst_fns,
            ctx.pdev,
            &ctx.mem_props,
            ctx.device_info.has_mem_budget_ext,
            ctx.nvml.as_ref(),
        );
        let mut guard = VkTryNewGuard {
            ctx: &ctx,
            compute_pool,
            compute_fence,
            meta_buf: None,
            rope_buf: None,
            scratch_buf: None,
            io_buf: None,
            layers_buf: None,
            transfer_ring: None,
            profiler: None,
            input_bar1_buf: None,
        };

        // SAFETY: `dev`, `fns`, and `ctx.mem_props` are valid initialized Vulkan handles.
        guard.meta_buf = Some(unsafe {
            GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                meta_bytes.len() as u64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                0,
                &[ctx.compute_qf],
                true,
                false,
            )
        }?);

        let base_meta = guard.meta_buf.as_ref().unwrap().device_address;
        let resolve_meta_bda = |off: u64| -> u64 {
            if off == u64::MAX {
                0
            } else {
                base_meta + off
            }
        };
        let meta = MetaVramLayout {
            output_norm_bda: resolve_meta_bda(out_norm_off),
            layers: layer_norm_offs
                .into_iter()
                .map(|(an, fn_, qn, kn, apn, fpn, qb, kb, vb)| LayerNormBdas {
                    attn_norm: base_meta + an,
                    ffn_norm: base_meta + fn_,
                    attn_q_norm: resolve_meta_bda(qn),
                    attn_k_norm: resolve_meta_bda(kn),
                    attn_post_norm: resolve_meta_bda(apn),
                    ffn_post_norm: resolve_meta_bda(fpn),
                    q_bias: resolve_meta_bda(qb),
                    k_bias: resolve_meta_bda(kb),
                    v_bias: resolve_meta_bda(vb),
                    o_bias: 0,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

        // SAFETY: `dev`, `fns`, and `ctx.mem_props` are valid initialized Vulkan handles.
        guard.rope_buf = Some(unsafe {
            GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                rope_bytes.len() as u64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                0,
                &[ctx.compute_qf],
                true,
                false,
            )
        }?);
        let rope_bda = guard.rope_buf.as_ref().unwrap().device_address;
        let cos_table_bda = rope_bda + rope_cos_off;
        let sin_table_bda = rope_bda + rope_sin_off;

        let default_cap = if d_model >= 2048 {
            512usize
        } else {
            DEFAULT_SCRATCH_CAP_TOKENS
        };
        let initial_cap = hp.context_length.min(default_cap).max(64);
        let init_scratch_layout = ScratchVramLayout::build(
            0,
            initial_cap,
            initial_cap,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
        );
        // SAFETY: `dev`, `fns`, and `ctx.mem_props` are valid initialized Vulkan handles.
        guard.scratch_buf = Some(unsafe {
            GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                init_scratch_layout.total_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                0,
                &[ctx.compute_qf],
                true,
                false,
            )
        }?);
        let scratch = ScratchVramLayout::build(
            guard.scratch_buf.as_ref().unwrap().device_address,
            initial_cap,
            initial_cap,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
        );

        let initial_io_bytes = (initial_cap * (d_model + kv_dim * 2) * 4 + n_heads * initial_cap * 4 + 256 * 1024)
            .max(8 * 1024 * 1024) as u64;
        // SAFETY: `dev`, `fns`, and `ctx.mem_props` are valid initialized Vulkan handles.
        guard.io_buf = Some(unsafe {
            GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                initial_io_bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                &[ctx.compute_qf],
                true,
                true,
            )
        }?);

        // 5. Resolve Resident vs Bounded Streaming vs Auto-Hybrid VRAM+PinnedRAM partition.
        guard.input_bar1_buf = try_allocate_bar1_input_buf(&ctx, (initial_cap * d_model * 2) as u64);
        let reserve_tokens = hp
            .context_length
            .min(if max_vram_mb.is_some_and(|m| m <= 4096) {
                4096
            } else {
                8192
            })
            .max(initial_cap);
        let reserve_scratch_layout = ScratchVramLayout::build(
            0,
            reserve_tokens,
            reserve_tokens,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
        );
        let extra_scratch_reserve = reserve_scratch_layout
            .total_bytes
            .saturating_sub(guard.scratch_buf.as_ref().unwrap().size);
        let (total_vram_pre, used_vram_pre, budget_free_pre) = query_vram_usage(
            &ctx.inst_fns,
            ctx.pdev,
            &ctx.mem_props,
            ctx.device_info.has_mem_budget_ext,
            ctx.nvml.as_ref(),
        );
        let free_vram_pre = if budget_free_pre > 0 {
            budget_free_pre
        } else {
            total_vram_pre.saturating_sub(used_vram_pre)
        };
        let avail_phys_ram = crate::telemetry::query_available_physical_ram_bytes();
        let other_engines_vram = if max_vram_mb.is_some() {
            active_engine_vram_bytes()
        } else {
            0
        };
        let non_layer_vram = ctx.driver_ctx_vram_bytes
            .saturating_add(other_engines_vram)
            .saturating_add(guard.meta_buf.as_ref().unwrap().size)
            .saturating_add(guard.rope_buf.as_ref().unwrap().size)
            .saturating_add(reserve_scratch_layout.total_bytes)
            .saturating_add(guard.input_bar1_buf.as_ref().map_or(0, |b| b.size));
        let fixed_host_ram_bytes = crate::budget::GPU_HOST_BASE_OVERHEAD_BYTES
            .saturating_add(guard.io_buf.as_ref().map_or(0, |b| b.size))
            .saturating_add((initial_cap * d_model * 2) as u64);
        let (mut residency, layers_vram_size, ring_vram_offset) = plan_gpu_layer_residency(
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
            total_vram_pre,
            avail_phys_ram,
            allow_shared_vram,
            // Vulkan ring streaming runs contiguous `0..pinned` before its contiguous `pinned..N`
            // ring loop (`record_layer_forward`), so interleaved non-contiguous overflow is disabled intentionally.
            false,
        )?;
        let is_resident = residency.is_resident;
        let pinned_layers = residency.pinned_layers;
        let stream_slots = residency.stream_slots;

        // SAFETY: `dev`, `fns`, and `ctx.mem_props` are valid initialized Vulkan handles.
        guard.layers_buf = Some(unsafe {
            GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                layers_vram_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                0,
                &ctx.shared_qfs,
                true,
                false,
            )
        }?);
        let mut vram_res = ActiveVramReservation::default();
        vram_res.update(
            guard.meta_buf.as_ref().map_or(0, |b| b.size)
                + guard.rope_buf.as_ref().map_or(0, |b| b.size)
                + guard.layers_buf.as_ref().map_or(0, |b| b.size)
                + guard.scratch_buf.as_ref().map_or(0, |b| b.size)
                + guard.input_bar1_buf.as_ref().map_or(0, |b| b.size),
        );

        let mut nvme_reader = if is_resident
            && !(pinned_layers > 0
                && requant_cache.is_none()
                && layer_plans[0..pinned_layers]
                    .iter()
                    .all(|p| p.contiguous_from_layers_region))
        {
            None
        } else {
            model_path.and_then(|p| nvme_dma::NvmeDirectReader::open(p).ok())
        };

        // 6. Upload `meta_bytes`, `rope_bytes` + pinned layers (`0..pinned_layers`) via a double-buffered
        // staging ring (`2 x 32 MiB`), freeing the temporary staging buffer immediately so idle host RAM stays minimal.
        // SAFETY: All destination buffers and `compute_cmd` belong to `ctx`, and all transfers synchronize before `up_staging` is destroyed.
        unsafe {
            let meta_vk_buf = guard.meta_buf.as_ref().unwrap().buffer;
            let rope_vk_buf = guard.rope_buf.as_ref().unwrap().buffer;
            let layers_vk_buf = guard.layers_buf.as_ref().unwrap().buffer;
            let chunk_cap = (meta_bytes.len().max(rope_bytes.len()) as u64)
                .max(UPLOAD_STAGING_CHUNK_BYTES)
                .min(32 * 1024 * 1024);
            let mut up_staging = GpuBuffer::allocate(
                dev,
                fns,
                &ctx.mem_props,
                chunk_cap * 2,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                &[ctx.compute_qf],
                false,
                true,
            )?;

            let up_pool_ci = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: ctx.compute_qf,
            };
            let mut up_pool: VkCommandPool = ptr::null_mut();
            if let Err(e) = vk_check(
                (fns.create_command_pool)(dev, &up_pool_ci, ptr::null(), &mut up_pool),
                "vkCreateCommandPool(upload)",
            ) {
                up_staging.destroy(dev, fns);
                return Err(e);
            }
            let up_cmd_ai = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: ptr::null(),
                commandPool: up_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 2,
            };
            let mut up_cmds = [ptr::null_mut(); 2];
            if let Err(e) = vk_check(
                (fns.allocate_command_buffers)(dev, &up_cmd_ai, up_cmds.as_mut_ptr()),
                "vkAllocateCommandBuffers(upload)",
            ) {
                (fns.destroy_command_pool)(dev, up_pool, ptr::null());
                up_staging.destroy(dev, fns);
                return Err(e);
            }
            let mut up_fences = [ptr::null_mut(); 2];
            let up_f_ci = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
            };
            for fi in 0..2 {
                if let Err(e) = vk_check(
                    (fns.create_fence)(dev, &up_f_ci, ptr::null(), &mut up_fences[fi]),
                    "vkCreateFence(upload)",
                ) {
                    for df in up_fences {
                        if !df.is_null() {
                            (fns.destroy_fence)(dev, df, ptr::null());
                        }
                    }
                    (fns.destroy_command_pool)(dev, up_pool, ptr::null());
                    up_staging.destroy(dev, fns);
                    return Err(e);
                }
            }

            let mut up_pending = [false; 2];
            let mut up_slot = 0usize;

            let destroy_up_sync = |pending: &mut [bool; 2], fences: [VkFence; 2], pool: VkCommandPool| {
                let mut need_idle = false;
                for s in 0..2 {
                    if pending[s] {
                        let wr = (fns.wait_for_fences)(dev, 1, &fences[s], VK_TRUE, 30_000_000_000);
                        if wr != VK_SUCCESS {
                            need_idle = true;
                            break;
                        }
                        let _ = (fns.reset_fences)(dev, 1, &fences[s]);
                        pending[s] = false;
                    }
                }
                if need_idle {
                    let _ = ctx.device_wait_idle();
                    pending.fill(false);
                }
                for f in fences {
                    if !f.is_null() {
                        (fns.destroy_fence)(dev, f, ptr::null());
                    }
                }
                if !pool.is_null() {
                    (fns.destroy_command_pool)(dev, pool, ptr::null());
                }
            };

            let submit_chunk = |slot: usize,
                                dst_buf: VkBuffer,
                                dst_off: u64,
                                len: u64,
                                pending: &mut [bool; 2]|
             -> Result<(), String> {
                let c = up_cmds[slot];
                let f = up_fences[slot];
                let src_off = (slot as u64) * chunk_cap;
                vk_check((fns.reset_command_buffer)(c, 0), "vkResetCommandBuffer(upload)")?;
                let bi = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                vk_check((fns.begin_command_buffer)(c, &bi), "vkBeginCommandBuffer(upload)")?;
                let reg = VkBufferCopy {
                    srcOffset: src_off,
                    dstOffset: dst_off,
                    size: len,
                };
                (fns.cmd_copy_buffer)(c, up_staging.buffer, dst_buf, 1, &reg);
                vk_check((fns.end_command_buffer)(c), "vkEndCommandBuffer(upload)")?;
                let si = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 0,
                    pWaitSemaphores: ptr::null(),
                    pWaitDstStageMask: ptr::null(),
                    commandBufferCount: 1,
                    pCommandBuffers: &c,
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };
                vk_check(ctx.submit_compute_queue(1, &si, f), "vkQueueSubmit(upload)")?;
                pending[slot] = true;
                Ok(())
            };

            let wait_slot = |slot: usize, pending: &mut [bool; 2]| -> Result<(), String> {
                if pending[slot] {
                    vk_check(
                        (fns.wait_for_fences)(dev, 1, &up_fences[slot], VK_TRUE, 30_000_000_000),
                        "vkWaitForFences(upload)",
                    )?;
                    vk_check((fns.reset_fences)(dev, 1, &up_fences[slot]), "vkResetFences(upload)")?;
                    pending[slot] = false;
                }
                Ok(())
            };

            // Probe chunk-0 mmap bandwidth: warm OS page cache copies >6.4 GB/s (< 5 ms for 32 MiB)
            // and scales via parallel_copy_nonoverlapping; cold NVMe page-ins avoid 8-thread page-fault
            // thrashing via sequential copy + PrefetchVirtualMemory lookahead.
            let mut warm_os_cache: Option<bool> = None;
            let copy_bytes_db = |src_data: &[u8],
                                 dst_buf: VkBuffer,
                                 mut dst_off: u64,
                                 evict_abs_off: Option<usize>,
                                 pending: &mut [bool; 2],
                                 slot_cur: &mut usize,
                                 warm_cache: &mut Option<bool>|
             -> Result<(), String> {
                let c_cap = chunk_cap as usize;
                let use_sequential_cold = evict_abs_off.is_some() && *warm_cache == Some(false);
                if let Some(base_abs) = evict_abs_off {
                    if *warm_cache != Some(true) {
                        hint_mmap_sequential(mmap, base_abs, src_data.len());
                    }
                    if use_sequential_cold {
                        let first_n = src_data.len().min(c_cap);
                        prefetch_mmap_range(mmap, base_abs, first_n);
                    }
                }
                let mut pos = 0usize;
                while pos < src_data.len() {
                    let n = (src_data.len() - pos).min(c_cap);
                    let next_pos = pos + n;
                    let is_cold = evict_abs_off.is_some() && *warm_cache == Some(false);
                    if let Some(base_abs) = evict_abs_off {
                        if is_cold && next_pos < src_data.len() {
                            let next_n = (src_data.len() - next_pos).min(c_cap);
                            prefetch_mmap_range(mmap, base_abs + next_pos, next_n);
                        }
                    }
                    let s = *slot_cur;
                    wait_slot(s, pending)?;
                    let dst_ptr = up_staging.mapped_ptr.add(s * c_cap);
                    if evict_abs_off.is_some() && warm_cache.is_none() && n >= 4 * 1024 * 1024 {
                        let t0 = std::time::Instant::now();
                        parallel_copy_nonoverlapping(dst_ptr, src_data.as_ptr().add(pos), n);
                        let elapsed_ns = t0.elapsed().as_nanos() as u64;
                        // 32 MiB in < ~8 ms (> 4.0 GB/s) => already resident in OS standby/cache.
                        let thresh_ns = (n as u64) / 4;
                        *warm_cache = Some(elapsed_ns <= thresh_ns.max(1_000_000));
                    } else if is_cold {
                        ptr::copy_nonoverlapping(src_data.as_ptr().add(pos), dst_ptr, n);
                    } else {
                        parallel_copy_nonoverlapping(dst_ptr, src_data.as_ptr().add(pos), n);
                    }
                    submit_chunk(s, dst_buf, dst_off, n as u64, pending)?;
                    if let Some(base_abs) = evict_abs_off {
                        evict_unpinned_mmap_range(mmap, base_abs + pos, n);
                    }
                    *slot_cur = 1 - s;
                    pos = next_pos;
                    dst_off += n as u64;
                }
                Ok(())
            };

            // Upload meta_bytes & rope_bytes
            if let Err(e) = copy_bytes_db(&meta_bytes, meta_vk_buf, 0, None, &mut up_pending, &mut up_slot, &mut warm_os_cache)
                .and_then(|_| copy_bytes_db(&rope_bytes, rope_vk_buf, 0, None, &mut up_pending, &mut up_slot, &mut warm_os_cache))
            {
                destroy_up_sync(&mut up_pending, up_fences, up_pool);
                up_staging.destroy(dev, fns);
                return Err(e);
            }

            // Upload pinned layers (`0..pinned_layers`) with on-the-fly scale validation + chunked PTE eviction
            let mut upload_err: Option<String> = None;
            let all_contiguous_pinned = pinned_layers > 0
                && requant_cache.is_none()
                && layer_plans[..pinned_layers]
                    .iter()
                    .all(|p| p.contiguous_from_layers_region)
                && (0..pinned_layers.saturating_sub(1)).all(|i| {
                    let cur = &layer_plans[i];
                    let next = &layer_plans[i + 1];
                    cur.layers_region_start + cur.byte_len == next.layers_region_start
                        && cur.pinned_vram_offset.unwrap_or(0) + cur.byte_len
                            == next.pinned_vram_offset.unwrap_or(0)
                });
            if all_contiguous_pinned {
                let first = &layer_plans[0];
                let last = &layer_plans[pinned_layers - 1];
                let s0 = first.layers_region_start as usize;
                let total_bytes = (last.layers_region_start + last.byte_len - first.layers_region_start) as usize;
                let vram_off0 = first.pinned_vram_offset.unwrap_or(0);
                let mut uploaded_nvme = false;
                if let Some(ref mut nr) = nvme_reader {
                    if total_bytes > 0 {
                        let c_cap = chunk_cap as usize;
                        let first_cap = nvme_dma::NvmeDirectReader::checked_required_staging_bytes(
                            s0 as u64,
                            total_bytes.min(c_cap),
                        )?
                        .max(c_cap + nvme_dma::NVME_SECTOR_BYTES);
                        let num_chunks = (total_bytes + c_cap - 1) / c_cap;
                        let need_slots = if num_chunks > 1 { 2 } else { 1 };
                        let mut nv_bufs = Vec::with_capacity(need_slots);
                        let mut nv_slots = Vec::with_capacity(need_slots);
                        let mut nv_ok = true;
                        for _ in 0..need_slots {
                            match (
                                nvme_dma::AlignedHostBuf::alloc(first_cap),
                                nvme_dma::NvmeAsyncSlot::new(),
                            ) {
                                (Ok(b), Ok(sl)) => {
                                    nv_bufs.push(b);
                                    nv_slots.push(sl);
                                }
                                _ => {
                                    nv_ok = false;
                                    break;
                                }
                            }
                        }
                        if nv_ok {
                            uploaded_nvme = true;
                            let mut nv_guard = nvme_dma::NvmeSlotsDrainGuard::new(nr, nv_slots);
                            let mut c_res: Result<(), String> = Ok(());
                            let first_len = total_bytes.min(c_cap);
                            let first_res = {
                                let (nr_mut, slots_mut) = nv_guard.parts();
                                // SAFETY: `nv_bufs[0]` and `nv_slots` are pinned for this scope and drained by `nv_guard` on exit/drop.
                                nr_mut.start_read_async(
                                    s0 as u64,
                                    first_len,
                                    &mut nv_bufs[0],
                                    &mut slots_mut[0],
                                )
                            };
                            if let Err(e) = first_res {
                                c_res = Err(e);
                            } else {
                                for c in 0..num_chunks {
                                    let b_idx = c % need_slots;
                                    let (pad, got) = {
                                        let (nr_mut, slots_mut) = nv_guard.parts();
                                        match nr_mut.wait_read_async(&mut slots_mut[b_idx]) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                c_res = Err(e);
                                                break;
                                            }
                                        }
                                    };
                                    if c + 1 < num_chunks {
                                        let next_b = (c + 1) % need_slots;
                                        let next_off = (c + 1) * c_cap;
                                        let next_len = (total_bytes - next_off).min(c_cap);
                                        let (nr_mut, slots_mut) = nv_guard.parts();
                                        // SAFETY: `nv_bufs[next_b]` and `slots_mut[next_b]` remain pinned and drained by `nv_guard`.
                                        if let Err(e) = nr_mut.start_read_async(
                                            (s0 + next_off) as u64,
                                            next_len,
                                            &mut nv_bufs[next_b],
                                            &mut slots_mut[next_b],
                                        ) {
                                            c_res = Err(e);
                                            break;
                                        }
                                    }
                                    if let Err(e) = wait_slot(up_slot, &mut up_pending) {
                                        c_res = Err(e);
                                        break;
                                    }
                                    let dst_off_in_buf = (up_slot as u64) * chunk_cap;
                                    let dst_ptr = up_staging.mapped_ptr.add(dst_off_in_buf as usize);
                                    let src_ptr = nv_bufs[b_idx].as_ptr().add(pad);
                                    crate::gpu::memory::parallel_copy_nonoverlapping(dst_ptr, src_ptr, got);
                                    if let Err(e) = submit_chunk(
                                        up_slot,
                                        layers_vk_buf,
                                        vram_off0 + (c * c_cap) as u64,
                                        got as u64,
                                        &mut up_pending,
                                    ) {
                                        c_res = Err(e);
                                        break;
                                    }
                                    up_slot = 1 - up_slot;
                                }
                            }
                            drop(nv_guard);
                            if let Err(e) = c_res {
                                upload_err = Some(e);
                            }
                        }
                    }
                }
                if !uploaded_nvme {
                    if let Err(e) = copy_bytes_db(
                        &mmap_bytes[s0..s0 + total_bytes],
                        layers_vk_buf,
                        vram_off0,
                        Some(s0),
                        &mut up_pending,
                        &mut up_slot,
                        &mut warm_os_cache,
                    ) {
                        upload_err = Some(e);
                    }
                }
            } else {
                for l_idx in 0..pinned_layers {
                    if let Some(rq) = requant_cache {
                        if let Err(e) = rq.validate_layer_scales_once(&model.layers[l_idx]) {
                            upload_err = Some(e.to_string());
                            break;
                        }
                    }
                    let plan = &layer_plans[l_idx];
                    let vram_off = plan.pinned_vram_offset.unwrap_or(0);
                    if plan.contiguous_from_layers_region {
                        let s0 = plan.layers_region_start as usize;
                        let s1 = s0 + plan.byte_len as usize;
                        if let Err(e) = copy_bytes_db(
                            &mmap_bytes[s0..s1],
                            layers_vk_buf,
                            vram_off,
                            Some(s0),
                            &mut up_pending,
                            &mut up_slot,
                            &mut warm_os_cache,
                        ) {
                            upload_err = Some(e);
                            break;
                        }
                    } else {
                        for matrix in plan.matrices_all() {
                            if matrix.byte_len == 0 || matrix.kind == GpuWeightKind::None {
                                continue;
                            }
                            let (src_slice, evict_off): (&[u8], Option<usize>) = if let Some(rq_bytes) =
                                requant_cache.and_then(|rq| rq.lookup(matrix.src_file_offset))
                            {
                                (&rq_bytes[..matrix.byte_len as usize], None)
                            } else {
                                let s0 = matrix.src_file_offset as usize;
                                let s1 = s0 + matrix.byte_len as usize;
                                (&mmap_bytes[s0..s1], Some(s0))
                            };
                            if let Err(e) = copy_bytes_db(
                                src_slice,
                                layers_vk_buf,
                                vram_off + matrix.rel_offset_in_layer,
                                evict_off,
                                &mut up_pending,
                                &mut up_slot,
                                &mut warm_os_cache,
                            ) {
                                upload_err = Some(e);
                                break;
                            }
                        }
                        if upload_err.is_some() {
                            break;
                        }
                    }
                }
            }
            for s in 0..2 {
                if let Err(e) = wait_slot(s, &mut up_pending) {
                    if upload_err.is_none() {
                        upload_err = Some(e);
                    }
                }
            }
            destroy_up_sync(&mut up_pending, up_fences, up_pool);
            up_staging.destroy(dev, fns);
            if let Some(e) = upload_err {
                return Err(e);
            }
            if is_resident {
                if let Some(rq) = requant_cache {
                    rq.mark_all_scales_validated();
                }
            }
        }

        // 7. Create streaming transfer ring when bounded VRAM streaming is active (`!is_resident`).
        guard.transfer_ring = if !is_resident && stream_slots > 0 {
            // SAFETY: `dev`, `fns`, `ctx.mem_props`, and queue family indices belong to `ctx`.
            Some(unsafe {
                StreamingTransferRing::new(
                    dev,
                    fns,
                    &ctx.mem_props,
                    ctx.compute_qf,
                    ctx.transfer_qf,
                    &ctx.shared_qfs,
                    stream_slots,
                    max_layer_bytes,
                    ring_vram_offset,
                    num_layers,
                )
            }?)
        } else {
            None
        };

        let mut pinned_overflow_layers = Vec::new();
        let target_ram_layers = residency.pinned_ram_layers.min(num_layers.saturating_sub(pinned_layers));
        if target_ram_layers > 0 && pinned_layers < num_layers {
            pinned_overflow_layers.reserve(target_ram_layers);
            for l_idx in pinned_layers..(pinned_layers + target_ram_layers) {
                if let Some(rq) = requant_cache {
                    rq.validate_layer_scales_once(&model.layers[l_idx])
                        .map_err(|e| e.to_string())?;
                }
                let plan = &layer_plans[l_idx];
                let len = plan.byte_len as usize;
                let alloc_cap = if plan.contiguous_from_layers_region {
                    nvme_dma::NvmeDirectReader::checked_required_staging_bytes(
                        plan.layers_region_start,
                        len,
                    )?
                } else {
                    nvme_dma::align_up_usize(len, nvme_dma::NVME_SECTOR_BYTES)
                };
                let mut buf = match nvme_dma::AlignedHostBuf::alloc(alloc_cap) {
                    Ok(b) => b,
                    Err(_) => {
                        // Drop remaining Tier 2 layers gracefully to Tier 3 NVMe streaming.
                        break;
                    }
                };
                if plan.contiguous_from_layers_region {
                    if let Some(ref mut nr) = nvme_reader {
                        let sl = match nvme_dma::NvmeAsyncSlot::new() {
                            Ok(s) => s,
                            Err(_) => break,
                        };
                        let mut sl_guard = nvme_dma::NvmeSlotsDrainGuard::new(nr, vec![sl]);
                        let read_res = {
                            let (nr_mut, slots_mut) = sl_guard.parts();
                            // SAFETY: `buf` outlives `sl_guard` and `wait_read_async` / `sl_guard` drains before reuse or drop.
                            unsafe {
                                nr_mut.start_read_async(
                                    plan.layers_region_start,
                                    len,
                                    &mut buf,
                                    &mut slots_mut[0],
                                )
                            }
                            .and_then(|()| nr_mut.wait_read_async(&mut slots_mut[0]))
                        };
                        drop(sl_guard);
                        let (pad, got) = read_res?;
                        if pad > 0 && got > 0 {
                            // SAFETY: Shift unaligned payload head down to offset 0 inside owned `buf`.
                            unsafe {
                                ptr::copy(buf.as_ptr().add(pad), buf.as_mut_ptr(), got);
                            }
                        }
                    } else {
                        let s0 = plan.layers_region_start as usize;
                        // SAFETY: `buf` owns `>= len` writable bytes; `mmap_bytes[s0..s0+len]` validated in plan construction.
                        unsafe {
                            crate::gpu::memory::copy_mmap_span_to_staging_and_evict(
                                buf.as_mut_ptr(),
                                mmap,
                                s0,
                                len,
                            )?;
                        }
                    }
                } else {
                    let dst = buf.as_mut_slice(len);
                    for matrix in plan.matrices_all() {
                        if matrix.byte_len == 0 || matrix.kind == GpuWeightKind::None {
                            continue;
                        }
                        let dst_offset = matrix.rel_offset_in_layer as usize;
                        let mlen = matrix.byte_len as usize;
                        if let Some(rq_bytes) = requant_cache.and_then(|rq| rq.lookup(matrix.src_file_offset)) {
                            dst[dst_offset..dst_offset + mlen].copy_from_slice(&rq_bytes[..mlen]);
                        } else {
                            let s0 = matrix.src_file_offset as usize;
                            dst[dst_offset..dst_offset + mlen]
                                .copy_from_slice(&mmap_bytes[s0..s0 + mlen]);
                        }
                    }
                    crate::gpu::memory::evict_layer_plan_mmap(plan, mmap, requant_cache);
                }
                let _ = buf.try_lock();
                pinned_overflow_layers.push(buf);
            }
        }
        residency.pinned_ram_layers = pinned_overflow_layers.len();
        residency.nvme_stream_layers = if is_resident {
            0
        } else {
            num_layers.saturating_sub(pinned_layers + residency.pinned_ram_layers)
        };
        residency.cache_overflow_in_pinned_ram = residency.pinned_ram_layers > 0;

        let nvme_start_idx = pinned_layers + pinned_overflow_layers.len();
        if residency.nvme_stream_layers == 0 || (nvme_start_idx..num_layers).all(|i| !layer_plans[i].contiguous_from_layers_region) {
            nvme_reader = None;
        }
        let mut nvme_slots = Vec::new();
        let mut nvme_host_slots = Vec::new();
        let mut nvme_in_flight = Vec::new();
        if nvme_reader.is_some() && !is_resident && stream_slots > 0 && nvme_start_idx < num_layers {
            let host_cap = nvme_dma::align_up_usize(
                (max_layer_bytes as usize) + nvme_dma::NVME_SECTOR_BYTES,
                nvme_dma::NVME_SECTOR_BYTES,
            );
            nvme_slots.reserve(stream_slots);
            nvme_host_slots.reserve(stream_slots);
            nvme_in_flight.resize(stream_slots, false);
            for _ in 0..stream_slots {
                nvme_slots.push(nvme_dma::NvmeAsyncSlot::new()?);
                nvme_host_slots.push(nvme_dma::AlignedHostBuf::alloc(host_cap)?);
            }
        }

        guard.profiler = if crate::telemetry::is_telemetry_enabled() {
            // SAFETY: `dev` and `fns` are valid handles belonging to `ctx`.
            Some(unsafe {
                GpuQueryProfiler::new_with_valid_bits(
                    dev,
                    fns,
                    num_layers,
                    ctx.timestamp_period_ns,
                    ctx.timestamp_valid_bits,
                )
            }?)
        } else {
            None
        };

        let (total_vram_bytes, _, _) = query_vram_usage(
            &ctx.inst_fns,
            ctx.pdev,
            &ctx.mem_props,
            ctx.device_info.has_mem_budget_ext,
            ctx.nvml.as_ref(),
        );

        let has_q_norm = meta.layers.first().is_some_and(|l| l.attn_q_norm != 0);
        let has_k_norm = meta.layers.first().is_some_and(|l| l.attn_k_norm != 0);

        let meta_buf = guard.meta_buf.take().unwrap();
        let rope_buf = guard.rope_buf.take().unwrap();
        let layers_buf = guard.layers_buf.take().unwrap();
        let scratch_buf = guard.scratch_buf.take().unwrap();
        let io_buf = guard.io_buf.take().unwrap();
        let transfer_ring = guard.transfer_ring.take();
        let profiler = guard.profiler.take();
        let input_bar1_buf = guard.input_bar1_buf.take();
        guard.compute_pool = ptr::null_mut();
        guard.compute_fence = ptr::null_mut();
        drop(guard);

        let resident_layers_vram_bytes = layers_buf.size;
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
        let vram_tracker =
            crate::telemetry::ProcessVramTracker::for_self_luid(ctx.device_info.adapter_luid);
        let mut engine = Self {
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
            has_output_norm: !pinned_output_norm.is_empty(),
            has_q_norm,
            has_k_norm,
            fold_attn_gamma,
            fold_ffn_gamma,
            fwht_qkv,
            fwht_wo,
            fwht_gate_up,
            fwht_wdown,
            fwht_qkv_2pass,
            fwht_wo_2pass,
            fwht_gate_up_2pass,
            fast_per_row,
            all_weights_i8_row,
            meta_buf,
            meta,
            rope_buf,
            cos_table_bda,
            sin_table_bda,
            rope_max_seq: rope_ref.max_seq_len,
            layers_buf,
            layer_plans,
            is_resident,
            pinned_layers,
            stream_slots,
            pinned_ram_layers: residency.pinned_ram_layers,
            nvme_stream_layers: residency.nvme_stream_layers,
            pinned_overflow_layers,
            nvme_reader,
            nvme_slots,
            nvme_host_slots,
            nvme_in_flight,
            transfer_ring,
            resident_layers_vram_bytes,
            scratch_buf,
            scratch,
            io_buf,
            input_bar1_buf,
            clock_prof_buf: None,
            compute_pool,
            compute_cmd,
            compute_fence,
            profiler,
            force_shader_clock: false,
            last_detailed_profile: None,
            vram_tracker,
            baseline_board_vram_bytes,
            peak_vram_bytes: 0,
            total_vram_bytes,
            vram_peak_dirty: false,
            max_vram_mb,
            non_layer_vram_bytes: non_layer_vram,
            accounted_vram_bytes: vram_res.take(),
            host_inputs_f32: Vec::new(),
            host_inputs_bf16: Vec::with_capacity(initial_cap * d_model),
            vocab_strict_touched_bytes: 0,
            vocab_strict_min_off: usize::MAX,
            vocab_strict_max_off: 0,
            host_kv_scratch: Vec::new(),
            host_aux_u32: Vec::new(),
        };
        engine.sample_peak_vram();
        Ok(engine)
    }

    #[inline]
    pub fn set_shader_clock(&mut self, enabled: bool) {
        self.force_shader_clock = enabled;
    }

    #[inline]
    pub fn has_bar1_input_buffer(&self) -> bool {
        self.input_bar1_buf.is_some()
    }

    pub(super) fn stage_tokens_bf16(
        &mut self,
        token_ids: &[u32],
        elem_offset: usize,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        let count = token_ids.len();
        let needed = elem_offset + count * self.d_model;
        if self.host_inputs_bf16.len() < needed {
            self.host_inputs_bf16.resize(needed, 0);
        }
        if vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled
        {
            let raw_weights = mmap.global_tensor_slice(&vocab_embedder.token_embd)?;
            let row_bytes = self.d_model * 2;
            let num_rows = vocab_embedder.token_embd.dims.get(1).copied().unwrap_or(0) as usize;
            let track_strict = vocab_embedder.trim_cold_pages;

            for (p, &token_id) in token_ids.iter().enumerate() {
                let row_id = token_id as usize;
                if num_rows > 0 && row_id >= num_rows {
                    return Err(GeruError::TokenOutOfVocabulary {
                        token_id,
                        vocab_size: num_rows as u64,
                    });
                }
                let row_off = row_id.checked_mul(row_bytes).ok_or_else(|| {
                    GeruError::InvalidTensorBounds {
                        name: format!("row_{}", row_id),
                        offset: u64::MAX,
                        size: row_bytes as u64,
                        file_size: raw_weights.len() as u64,
                    }
                })?;
                let row_end = row_off.saturating_add(row_bytes);
                let row_slice = raw_weights.get(row_off..row_end).ok_or_else(|| {
                    GeruError::InvalidTensorBounds {
                        name: format!("row_{}", row_id),
                        offset: row_off as u64,
                        size: row_bytes as u64,
                        file_size: raw_weights.len() as u64,
                    }
                })?;
                // SAFETY: `host_inputs_bf16` has length >= `elem_offset + (p + 1) * d_model`; `row_slice` is `d_model * 2` bytes.
                unsafe {
                    let dst = self.host_inputs_bf16.as_mut_ptr().add(elem_offset + p * self.d_model)
                        as *mut u8;
                    ptr::copy_nonoverlapping(row_slice.as_ptr(), dst, row_bytes);
                }
                if track_strict {
                    let abs_off = (vocab_embedder.token_embd.abs_file_offset as usize)
                        .saturating_add(row_off);
                    self.vocab_strict_min_off = self.vocab_strict_min_off.min(abs_off);
                    self.vocab_strict_max_off =
                        self.vocab_strict_max_off.max(abs_off.saturating_add(row_bytes));
                    self.vocab_strict_touched_bytes =
                        self.vocab_strict_touched_bytes.saturating_add(row_bytes);
                }
            }
            if track_strict
                && self.vocab_strict_touched_bytes >= 8 * 1024 * 1024
                && self.vocab_strict_max_off > self.vocab_strict_min_off
            {
                mmap.trim_mapped_file_span(
                    self.vocab_strict_min_off,
                    self.vocab_strict_max_off - self.vocab_strict_min_off,
                );
                self.vocab_strict_touched_bytes = 0;
                self.vocab_strict_min_off = usize::MAX;
                self.vocab_strict_max_off = 0;
            }
            return Ok(());
        }

        let elems = count * self.d_model;
        if self.host_inputs_f32.len() < elems {
            self.host_inputs_f32.resize(elems, 0.0);
        }
        vocab_embedder.gather_embeddings(token_ids, mmap, &mut self.host_inputs_f32[..elems], self.d_model)?;
        for (i, &v) in self.host_inputs_f32[..elems].iter().enumerate() {
            self.host_inputs_bf16[elem_offset + i] = f32_to_bf16(v);
        }
        Ok(())
    }

    #[inline]
    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.device_info
    }

    pub fn format_residency_banner(&self) -> String {
        let (_total, used, _free) = query_vram_usage(
            &self.ctx.inst_fns,
            self.ctx.pdev,
            &self.ctx.mem_props,
            self.ctx.device_info.has_mem_budget_ext,
            self.ctx.nvml.as_ref(),
        );
        let mode = if self.ctx.device_info.int8_imma_supported {
            "Vulkan-Int8IMMA"
        } else if self.ctx.device_info.has_coopmat {
            "Vulkan-CoopMatF16"
        } else {
            "Vulkan-DP4A"
        };
        let scratch_bytes = self.scratch_buf.size + self.io_buf.size;
        format_startup_residency_banner(
            "Vulkan",
            &self.ctx.device_info,
            mode,
            self.pinned_layers,
            self.pinned_ram_layers,
            self.nvme_stream_layers,
            self.num_layers,
            self.layers_buf.size + self.meta_buf.size + self.rope_buf.size,
            0,
            scratch_bytes,
            used,
            None,
        )
    }

    #[inline]
    pub fn last_detailed_profile(&self) -> Option<&GpuDetailedProfile> {
        self.last_detailed_profile.as_ref()
    }

    #[inline]
    pub(super) fn sync_accounted_vram(&mut self) {
        let alloc = self.current_allocated_vram_bytes();
        update_active_engine_vram_bytes(&mut self.accounted_vram_bytes, alloc);
    }

    pub(super) fn check_vram_growth_budget(&self, new_self_peak_vram: u64, what: &str) -> Result<(), GeruError> {
        if let Some(cap_mb) = self.max_vram_mb {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let other_engines_vram =
                active_engine_vram_bytes().saturating_sub(self.accounted_vram_bytes);
            let projected = other_engines_vram
                .saturating_add(new_self_peak_vram)
                .saturating_add(self.ctx.driver_ctx_vram_bytes);
            if projected > cap_bytes {
                let mib = 1024.0 * 1024.0;
                return Err(GeruError::Custom(format!(
                    "[GERU-VULKAN] Runtime {} growth would require {:.1} MiB total VRAM (self={:.1} MiB + other_engines={:.1} MiB + ctx={:.1} MiB), exceeding --max-vram-mb {} MiB",
                    what,
                    projected as f64 / mib,
                    new_self_peak_vram as f64 / mib,
                    other_engines_vram as f64 / mib,
                    self.ctx.driver_ctx_vram_bytes as f64 / mib,
                    cap_mb,
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn current_allocated_vram_bytes(&self) -> u64 {
        self.meta_buf.size
            + self.rope_buf.size
            + self.layers_buf.size
            + self.scratch_buf.size
            + self.input_bar1_buf.as_ref().map_or(0, |b| b.size)
            + self.clock_prof_buf.as_ref().map_or(0, |b| b.size)
    }

    pub fn sample_peak_vram(&mut self) {
        self.vram_peak_dirty = false;
        let (total, board_used, _) = query_vram_usage(
            &self.ctx.inst_fns,
            self.ctx.pdev,
            &self.ctx.mem_props,
            self.ctx.device_info.has_mem_budget_ext,
            self.ctx.nvml.as_ref(),
        );
        if total > 0 {
            self.total_vram_bytes = total;
        }
        let alloc = self.current_allocated_vram_bytes();
        let proc_used = self
            .vram_tracker
            .sample_bytes_with_nvml(self.ctx.nvml.as_ref())
            .unwrap_or_else(|| board_used.saturating_sub(self.baseline_board_vram_bytes))
            .max(alloc);
        if proc_used > self.peak_vram_bytes {
            self.peak_vram_bytes = proc_used;
        }
    }

    pub fn memory_stats(&mut self) -> GpuMemoryStats {
        self.sample_peak_vram();
        let overflow_cache_bytes: u64 = self
            .pinned_overflow_layers
            .iter()
            .map(|b| b.capacity() as u64)
            .sum();
        let nvme_staging_bytes: u64 = self
            .nvme_host_slots
            .iter()
            .map(|b| b.capacity() as u64)
            .sum();
        let staging_host_bytes = self.io_buf.size
            + self
                .transfer_ring
                .as_ref()
                .map(|r| r.staging_buf.size)
                .unwrap_or(0)
            + overflow_cache_bytes
            + nvme_staging_bytes;
        let dma_bytes = self
            .transfer_ring
            .as_ref()
            .map(|r| r.total_dma_bytes)
            .unwrap_or(self.resident_layers_vram_bytes);
        let allocated_vram_bytes = self.current_allocated_vram_bytes();
        GpuMemoryStats {
            resident_layers_vram_bytes: self.layers_buf.size,
            allocated_vram_bytes,
            meta_vram_bytes: self.meta_buf.size + self.rope_buf.size,
            scratch_vram_bytes: self.scratch_buf.size,
            staging_host_bytes,
            peak_vram_mib: self.peak_vram_bytes as f64 / (1024.0 * 1024.0),
            total_vram_mib: self.total_vram_bytes as f64 / (1024.0 * 1024.0),
            pinned_layer_count: self.pinned_layers,
            stream_slot_count: self.stream_slots,
            is_resident: self.is_resident,
            dma_bytes_transferred: dma_bytes,
            pinned_ram_layer_count: self.pinned_ram_layers,
            nvme_stream_layer_count: self.nvme_stream_layers,
            pinned_ram_cache_bytes: overflow_cache_bytes,
            non_layer_vram_bytes: self.non_layer_vram_bytes,
        }
    }

    pub(super) fn ensure_scratch_and_io_capacity(
        &mut self,
        req_tokens: usize,
        req_kv_stride: usize,
    ) -> Result<(), GeruError> {
        if req_kv_stride > self.rope_max_seq {
            let new_rope_seq = req_kv_stride.next_power_of_two().max(self.rope_max_seq * 2);
            let new_rope =
                RopeTable::new_with_neox(new_rope_seq, self.head_dim, self.rope_theta, self.rope_neox);
            let mut rope_bytes: Vec<u8> =
                Vec::with_capacity((new_rope.cos_table.len() + new_rope.sin_table.len()) * 4 + 512);
            let push_f32 = |buf: &mut Vec<u8>, s: &[f32]| -> u64 {
                while buf.len() % 256 != 0 {
                    buf.push(0);
                }
                let off = buf.len() as u64;
                // SAFETY: `s` is a live `&[f32]` slice, so reading `s.len() * 4` initialized bytes is always valid.
                let bytes = unsafe {
                    std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
                };
                buf.extend_from_slice(bytes);
                off
            };
            let cos_off = push_f32(&mut rope_bytes, &new_rope.cos_table);
            let sin_off = push_f32(&mut rope_bytes, &new_rope.sin_table);

            let projected_rope = self
                .current_allocated_vram_bytes()
                .saturating_sub(self.rope_buf.size)
                .saturating_add(rope_bytes.len() as u64);
            self.check_vram_growth_budget(projected_rope, "RoPE table")?;

            let dev = self.ctx.device;
            let fns = &self.ctx.fns;
            // SAFETY: Wait for device idle before uploading the replacement RoPE buffer and freeing the old one.
            unsafe {
                let _ = self.ctx.device_wait_idle();
                let new_rope_buf = GpuBuffer::allocate(
                    dev,
                    fns,
                    &self.ctx.mem_props,
                    rope_bytes.len() as u64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                        | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    0,
                    &[self.ctx.compute_qf],
                    true,
                    false,
                )
                .map_err(GeruError::Custom)?;
                self.vram_peak_dirty = true;
                let mut stage = match GpuBuffer::allocate(
                    dev,
                    fns,
                    &self.ctx.mem_props,
                    rope_bytes.len() as u64,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    0,
                    &[self.ctx.compute_qf],
                    false,
                    true,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        let mut nb = new_rope_buf;
                        nb.destroy(dev, fns);
                        return Err(GeruError::Custom(e));
                    }
                };
                ptr::copy_nonoverlapping(rope_bytes.as_ptr(), stage.mapped_ptr, rope_bytes.len());

                let upload_res = (|| -> Result<(), String> {
                    vk_check((fns.reset_command_buffer)(self.compute_cmd, 0), "vkReset(rope)")?;
                    let bi = VkCommandBufferBeginInfo {
                        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                        pNext: ptr::null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        pInheritanceInfo: ptr::null(),
                    };
                    vk_check((fns.begin_command_buffer)(self.compute_cmd, &bi), "vkBegin(rope)")?;
                    let reg = VkBufferCopy {
                        srcOffset: 0,
                        dstOffset: 0,
                        size: rope_bytes.len() as u64,
                    };
                    (fns.cmd_copy_buffer)(self.compute_cmd, stage.buffer, new_rope_buf.buffer, 1, &reg);
                    vk_check((fns.end_command_buffer)(self.compute_cmd), "vkEnd(rope)")?;
                    let si = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreCount: 0,
                        pWaitSemaphores: ptr::null(),
                        pWaitDstStageMask: ptr::null(),
                        commandBufferCount: 1,
                        pCommandBuffers: &self.compute_cmd,
                        signalSemaphoreCount: 0,
                        pSignalSemaphores: ptr::null(),
                    };
                    vk_check(self.ctx.submit_compute_queue(1, &si, self.compute_fence), "vkQueueSubmit(rope)")?;
                    vk_check((fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 10_000_000_000), "vkWait(rope)")?;
                    vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFence(rope)")?;
                    Ok(())
                })();
                if let Err(e) = upload_res {
                    let _ = self.ctx.device_wait_idle();
                    let _ = (fns.reset_fences)(dev, 1, &self.compute_fence);
                    stage.destroy(dev, fns);
                    let mut nb = new_rope_buf;
                    nb.destroy(dev, fns);
                    return Err(GeruError::Custom(e));
                }
                stage.destroy(dev, fns);

                self.rope_buf.destroy(dev, fns);
                self.cos_table_bda = new_rope_buf.device_address + cos_off;
                self.sin_table_bda = new_rope_buf.device_address + sin_off;
                self.rope_buf = new_rope_buf;
                self.rope_max_seq = new_rope_seq;
                self.sync_accounted_vram();
            }
        }

        if req_tokens > self.scratch.capacity_tokens || req_kv_stride > self.scratch.capacity_kv_stride {
            let new_tok = req_tokens.max(self.scratch.capacity_tokens).next_power_of_two();
            let new_kv = req_kv_stride
                .max(new_tok)
                .max(self.scratch.capacity_kv_stride)
                .next_power_of_two();
            let layout_probe = ScratchVramLayout::build(
                0,
                new_tok,
                new_kv,
                self.d_model,
                self.d_ffn,
                self.n_heads,
                self.head_dim,
                self.n_kv_heads,
            );
            let projected_scratch = self
                .current_allocated_vram_bytes()
                .saturating_sub(self.scratch_buf.size)
                .saturating_add(layout_probe.total_bytes);
            self.check_vram_growth_budget(projected_scratch, "scratch")?;
            // SAFETY: `self.ctx.device` and `fns` are valid initialized Vulkan handles.
            let new_scratch_buf = unsafe {
                GpuBuffer::allocate(
                    self.ctx.device,
                    &self.ctx.fns,
                    &self.ctx.mem_props,
                    layout_probe.total_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                        | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    0,
                    &[self.ctx.compute_qf],
                    true,
                    false,
                )
            }
            .map_err(GeruError::Custom)?;
            self.vram_peak_dirty = true;
            // SAFETY: Idle the device so no commands still read or write `self.scratch_buf` before freeing it.
            unsafe {
                let _ = self.ctx.device_wait_idle();
                self.scratch_buf.destroy(self.ctx.device, &self.ctx.fns);
            }
            self.scratch_buf = new_scratch_buf;
            self.scratch = ScratchVramLayout::build(
                self.scratch_buf.device_address,
                new_tok,
                new_kv,
                self.d_model,
                self.d_ffn,
                self.n_heads,
                self.head_dim,
                self.n_kv_heads,
            );
            self.sync_accounted_vram();
        }

        let io_x = (req_tokens as u64)
            .checked_mul(self.d_model as u64)
            .and_then(|v| v.checked_mul(8));
        let io_kv = (req_kv_stride as u64)
            .checked_mul(self.kv_dim as u64)
            .and_then(|v| v.checked_mul(16));
        let io_w = (self.n_heads as u64)
            .checked_mul(req_kv_stride as u64)
            .and_then(|v| v.checked_mul(4));
        let io_aux = (req_tokens as u64).checked_mul(32);
        let needed_io = io_x
            .and_then(|a| io_kv.and_then(|b| a.checked_add(b)))
            .and_then(|a| io_w.and_then(|b| a.checked_add(b)))
            .and_then(|a| io_aux.and_then(|b| a.checked_add(b)))
            .and_then(|a| a.checked_add(256 * 1024))
            .ok_or_else(|| GeruError::InvalidConfig("Vulkan staging IO buffer size overflow".to_string()))?;
        if needed_io > self.io_buf.size {
            let new_io = needed_io
                .checked_next_power_of_two()
                .ok_or_else(|| GeruError::InvalidConfig("Vulkan staging IO buffer pow2 overflow".to_string()))?;
            // SAFETY: `self.ctx.device` and `fns` are valid initialized Vulkan handles.
            let new_io_buf = unsafe {
                GpuBuffer::allocate(
                    self.ctx.device,
                    &self.ctx.fns,
                    &self.ctx.mem_props,
                    new_io,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                        | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    &[self.ctx.compute_qf],
                    true,
                    true,
                )
            }
            .map_err(GeruError::Custom)?;
            self.vram_peak_dirty = true;
            // SAFETY: Idle the device so no transfers or kernels reference `self.io_buf` before freeing it.
            unsafe {
                let _ = self.ctx.device_wait_idle();
                self.io_buf.destroy(self.ctx.device, &self.ctx.fns);
            }
            self.io_buf = new_io_buf;
        }
        let needed_bf16 = (req_tokens as u64)
            .checked_mul(self.d_model as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| GeruError::InvalidConfig("Vulkan BF16 input buffer size overflow".to_string()))?;
        if let Some(ref bar1) = self.input_bar1_buf {
            if needed_bf16 > bar1.size {
                let new_bar1 = needed_bf16
                    .checked_next_power_of_two()
                    .ok_or_else(|| GeruError::InvalidConfig("Vulkan BAR1 input buffer pow2 overflow".to_string()))?;
                let projected_bar1 = self
                    .current_allocated_vram_bytes()
                    .saturating_sub(bar1.size)
                    .saturating_add(new_bar1);
                if self.check_vram_growth_budget(projected_bar1, "BAR1 input").is_err() {
                    // SAFETY: Wait for device idle before freeing the BAR1 input buffer.
                    unsafe {
                        let _ = self.ctx.device_wait_idle();
                    }
                    if let Some(mut old) = self.input_bar1_buf.take() {
                        // SAFETY: Device is idle and `old` belongs to `self.ctx.device`.
                        unsafe {
                            old.destroy(self.ctx.device, &self.ctx.fns);
                        }
                    }
                    self.sync_accounted_vram();
                } else {
                    // SAFETY: Wait for device idle before replacing the BAR1 input buffer.
                    unsafe {
                        let _ = self.ctx.device_wait_idle();
                    }
                    if let Some(mut old) = self.input_bar1_buf.take() {
                        // SAFETY: Device is idle and `old` belongs to `self.ctx.device`.
                        unsafe {
                            old.destroy(self.ctx.device, &self.ctx.fns);
                        }
                    }
                    self.input_bar1_buf = try_allocate_bar1_input_buf(&self.ctx, new_bar1);
                    if self.input_bar1_buf.is_some() {
                        self.vram_peak_dirty = true;
                    }
                    self.sync_accounted_vram();
                }
            }
        }
        Ok(())
    }

    /// Records a compute-to-compute memory barrier (`SHADER_WRITE -> SHADER_READ | SHADER_WRITE`).
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer belonging to `self.ctx.device`.
    #[inline]
    pub(super) unsafe fn cmd_barrier_compute_only(&self, cmd: VkCommandBuffer) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: `cmd` is recording on `self.ctx.device` and `&mb` is valid for this call.
        unsafe {
            (self.ctx.fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Records a transfer/compute-to-compute memory barrier before subsequent compute stages read uploaded data.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer belonging to `self.ctx.device`.
    #[inline]
    pub(super) unsafe fn cmd_barrier_transfer_to_compute(&self, cmd: VkCommandBuffer) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: `cmd` is recording on `self.ctx.device` and `&mb` is valid for this call.
        unsafe {
            (self.ctx.fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Records a transfer-to-host memory barrier so device-to-host copies become visible before fence wait returns.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer belonging to `self.ctx.device`.
    #[inline]
    pub(super) unsafe fn cmd_barrier_transfer_to_host(&self, cmd: VkCommandBuffer) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
        };
        // SAFETY: `cmd` is recording on `self.ctx.device` and `&mb` is valid for this call.
        unsafe {
            (self.ctx.fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    #[inline]
    pub(super) fn can_use_coopmat(&self, m: usize) -> bool {
        self.ctx.device_info.has_coopmat
            && self.ctx.guaranteed_subgroup_32
            && m >= 8
            && !self.ctx.pipelines.gemm_tetrad_coopmat_m32.is_null()
            && !self.ctx.pipelines.gemm_tetrad_coopmat_m64.is_null()
    }

    #[inline]
    pub(super) fn can_use_imma(&self, m: usize) -> bool {
        self.ctx.device_info.int8_imma_supported
            && crate::geru_env::gpu_imma_enabled()
            && self.ctx.guaranteed_subgroup_32
            && m >= 8
            && !self.ctx.pipelines.gemm_i8_imma_m32.is_null()
            && !self.ctx.pipelines.gemm_i8_imma_m64.is_null()
    }

    #[inline]
    pub(super) fn mat_can_imma_with_flag(mat: &LayerMatrixSpec, can_imma: bool) -> bool {
        can_imma
            && mat.kind.is_imma_panel()
            && mat.in_dim % 32 == 0
            && mat.out_dim % 16 == 0
            && (mat.kind != GpuWeightKind::GpuTcI8Group128 || mat.in_dim % 128 == 0)
    }

    #[inline]
    pub(super) fn mat_can_imma(&self, mat: &LayerMatrixSpec, m: usize) -> bool {
        Self::mat_can_imma_with_flag(mat, self.can_use_imma(m))
    }
}

