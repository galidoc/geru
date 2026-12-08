// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! GPU residency budget planner, CUDA device UUID probing, and NVML monitor selection.

use super::cuda_sys;
use super::memory::{align_up_u64, LayerPlanGpu};
use super::vk_sys;
use super::{build_layer_residency_schedule, GpuResidencyPlan};

pub(crate) const GPU_BUDGET_ERR_TAG: &str = "[GERU-GPU-BUDGET] ";

#[inline]
pub(crate) fn is_gpu_budget_error(msg: &str) -> bool {
    msg.starts_with(GPU_BUDGET_ERR_TAG)
}

#[inline]
pub(crate) fn strip_gpu_budget_tag(msg: &str) -> &str {
    msg.strip_prefix(GPU_BUDGET_ERR_TAG).unwrap_or(msg)
}

/// Computes unified VRAM + pinned Host RAM + NVMe 3-tier residency partitioning
/// (`VRAM -> Bounded Pinned Host RAM -> Streamed NVMe Tail`) for both CUDA and Vulkan
/// solely from `max_vram_mb` (Tier 1) and `max_ram_mb` (Host RAM = fixed overhead + Tier 2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_gpu_layer_residency(
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    fixed_host_ram_bytes: u64,
    num_layers: usize,
    layer_plans: &mut [LayerPlanGpu],
    max_layer_bytes: u64,
    stream_slots_cfg: usize,
    non_layer_vram_bytes: u64,
    extra_scratch_reserve: u64,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    avail_phys_ram_bytes: Option<u64>,
    allow_shared_vram: bool,
    allow_interleaved: bool,
) -> Result<(GpuResidencyPlan, u64, u64), String> {
    const MIB: u64 = 1024 * 1024;
    const MIN_FREE_OS_RAM_BYTES: u64 = 4096 * 1024 * 1024;
    let mib_f = MIB as f64;

    // 1. Always enforce explicit `--max-ram-mb` fixed Host RAM floor (even when 100% VRAM resident).
    if let Some(ram_mb) = max_ram_mb {
        if ram_mb == 0 {
            return Err(format!(
                "{GPU_BUDGET_ERR_TAG}--max-ram-mb must be a positive integer MiB value or 'auto' (got 0)"
            ));
        }
        let ram_cap_bytes = ram_mb.saturating_mul(MIB);
        if ram_cap_bytes < fixed_host_ram_bytes {
            return Err(format!(
                "{GPU_BUDGET_ERR_TAG}--max-ram-mb {} MiB is below the minimum {:.1} MiB fixed Host RAM required for GPU runtime, tokenizer, and staging buffers.",
                ram_mb,
                fixed_host_ram_bytes as f64 / mib_f,
            ));
        }
    }

    let is_resident;
    let mut stream_slots = 0usize;
    let pinned_layers;
    let mut pinned_ram_layers = 0usize;
    let mut nvme_stream_layers = 0usize;
    let mut cache_overflow_in_pinned_ram = false;

    if num_layers == 0 {
        if let Some(cap_mb) = max_vram_mb {
            if cap_mb == 0 {
                return Err(format!(
                    "{GPU_BUDGET_ERR_TAG}--max-vram-mb must be a positive integer MiB value or 'auto' (got 0)"
                ));
            }
            let cap_bytes = cap_mb.saturating_mul(MIB);
            if cap_bytes < non_layer_vram_bytes {
                return Err(format!(
                    "{GPU_BUDGET_ERR_TAG}--max-vram-mb {} MiB is below the minimum {:.1} MiB non-layer/reserved VRAM required.",
                    cap_mb,
                    non_layer_vram_bytes as f64 / mib_f,
                ));
            }
        }
        is_resident = true;
        pinned_layers = 0;
    } else {
        let total_aligned: u64 = layer_plans
            .iter()
            .map(|p| align_up_u64(p.byte_len, 4096))
            .sum();
        let slot_stride = align_up_u64(max_layer_bytes.max(4096), 4096);
        let wddm_headroom =
            (total_vram_bytes.saturating_mul(15) / 100).max(512 * 1024 * 1024);

        if let Some(cap_mb) = max_vram_mb {
            if cap_mb == 0 {
                return Err(format!(
                    "{GPU_BUDGET_ERR_TAG}--max-vram-mb must be a positive integer MiB value or 'auto' (got 0)"
                ));
            }
            let cap_bytes = cap_mb.saturating_mul(MIB);
            let graph_reserve = (cap_bytes / 64)
                .clamp(16 * MIB, 32 * MIB)
                .min(cap_bytes / 8);
            let min_req = non_layer_vram_bytes
                .saturating_add(slot_stride)
                .saturating_add(graph_reserve);
            let min_async = if num_layers <= 1 {
                min_req
            } else {
                non_layer_vram_bytes
                    .saturating_add(slot_stride.saturating_mul(2))
                    .saturating_add(graph_reserve)
            };
            let full_req = non_layer_vram_bytes
                .saturating_add(total_aligned)
                .saturating_add(graph_reserve);
            if cap_bytes < min_req {
                return Err(format!(
                    "{GPU_BUDGET_ERR_TAG}--max-vram-mb {} MiB is below the minimum viable GPU VRAM:\n  \
                     Minimum viable (1 sync slot)  : {:.1} MiB ({:.1} MiB non-layer/reserved + {:.1} MiB graph reserve + {:.1} MiB largest layer)\n  \
                     Recommended async (2 slots)   : {:.1} MiB\n  \
                     Full resident (peak speed)    : {:.1} MiB (all {} layers)",
                    cap_mb,
                    min_req as f64 / mib_f,
                    non_layer_vram_bytes as f64 / mib_f,
                    graph_reserve as f64 / mib_f,
                    slot_stride as f64 / mib_f,
                    min_async as f64 / mib_f,
                    full_req as f64 / mib_f,
                    num_layers,
                ));
            }
            if !allow_shared_vram && total_vram_bytes > 0 && cap_bytes > total_vram_bytes {
                return Err(format!(
                    "{GPU_BUDGET_ERR_TAG}--max-vram-mb {} MiB exceeds dedicated GPU VRAM ({:.1} MiB). Lower --max-vram-mb or set GERU_ALLOW_SHARED_VRAM=1 (or pass --allow-shared-vram in benchmark tools).",
                    cap_mb,
                    total_vram_bytes as f64 / mib_f,
                ));
            }
        }

        let avail_for_layers = if let Some(cap_mb) = max_vram_mb {
            let cap_bytes = cap_mb.saturating_mul(MIB);
            let headroom = (cap_bytes / 16)
                .clamp(16 * MIB, 192 * MIB)
                .min(cap_bytes / 4);
            let cap_avail = cap_bytes
                .saturating_sub(non_layer_vram_bytes)
                .saturating_sub(headroom);
            let hw_avail = if allow_shared_vram {
                cap_avail
            } else if free_vram_bytes > 0 {
                free_vram_bytes
                    .saturating_sub(extra_scratch_reserve)
                    .saturating_sub(64 * MIB)
            } else if total_vram_bytes > 0 {
                total_vram_bytes
                    .saturating_sub(non_layer_vram_bytes)
                    .saturating_sub(wddm_headroom)
            } else {
                cap_avail
            };
            cap_avail.min(hw_avail)
        } else if allow_shared_vram {
            total_aligned
        } else if free_vram_bytes > 0 {
            let free_headroom = (total_vram_bytes.saturating_mul(15) / 100)
                .max(256 * MIB)
                .min(free_vram_bytes / 2);
            free_vram_bytes
                .saturating_sub(extra_scratch_reserve)
                .saturating_sub(free_headroom)
        } else if total_vram_bytes > 0 {
            total_vram_bytes
                .saturating_sub(non_layer_vram_bytes)
                .saturating_sub(wddm_headroom)
        } else {
            // Driver failed both free & total VRAM queries: fail safe instead of assuming `total_aligned`.
            0
        };

        let verified_layers_ceiling = if let Some(cap_mb) = max_vram_mb {
            let cap_bytes = cap_mb.saturating_mul(MIB);
            let graph_reserve = (cap_bytes / 64)
                .clamp(16 * MIB, 32 * MIB)
                .min(cap_bytes / 8);
            let cap_max = cap_bytes
                .saturating_sub(non_layer_vram_bytes)
                .saturating_sub(graph_reserve);
            let hw_max = if allow_shared_vram {
                cap_max
            } else if free_vram_bytes > 0 {
                free_vram_bytes
                    .saturating_sub(extra_scratch_reserve)
                    .saturating_sub(64 * MIB)
            } else if total_vram_bytes > 0 {
                total_vram_bytes
                    .saturating_sub(non_layer_vram_bytes)
                    .saturating_sub(wddm_headroom)
            } else {
                cap_max
            };
            if !allow_shared_vram && hw_max < slot_stride {
                return Err(format!(
                    "[GERU-GPU] Available free GPU VRAM ({:.1} MiB free / {:.1} MiB total) cannot fit 1 streaming layer slot ({:.1} MiB) plus reserves ({:.1} MiB). Free VRAM or set GERU_ALLOW_SHARED_VRAM=1 (or pass --allow-shared-vram in benchmark tools).",
                    free_vram_bytes as f64 / mib_f,
                    total_vram_bytes as f64 / mib_f,
                    slot_stride as f64 / mib_f,
                    extra_scratch_reserve as f64 / mib_f,
                ));
            }
            cap_max.min(hw_max)
        } else if allow_shared_vram {
            total_aligned
        } else if free_vram_bytes > 0 {
            let slot_headroom = (total_vram_bytes.saturating_mul(8) / 100)
                .max(128 * MIB)
                .min(free_vram_bytes / 2);
            free_vram_bytes
                .saturating_sub(extra_scratch_reserve)
                .saturating_sub(slot_headroom)
        } else {
            avail_for_layers
        }
        .max(avail_for_layers);

        if max_vram_mb.is_none() && !allow_shared_vram && verified_layers_ceiling < slot_stride {
            return Err(format!(
                "[GERU-GPU] Available free GPU VRAM ({:.1} MiB free / {:.1} MiB total) cannot fit 1 streaming layer slot ({:.1} MiB). Free VRAM or set GERU_ALLOW_SHARED_VRAM=1 (or pass --allow-shared-vram in benchmark tools).",
                free_vram_bytes as f64 / mib_f,
                total_vram_bytes as f64 / mib_f,
                slot_stride as f64 / mib_f,
            ));
        }

        if total_aligned <= verified_layers_ceiling {
            is_resident = true;
            pinned_layers = num_layers;
        } else {
            let mut chosen_slots = stream_slots_cfg.clamp(2, 8).min(num_layers);
            while chosen_slots > 1
                && (chosen_slots as u64).saturating_mul(slot_stride) > verified_layers_ceiling
            {
                chosen_slots -= 1;
            }
            let ring_bytes = (chosen_slots as u64).saturating_mul(slot_stride);

            // Pinned-first slack reclamation: allocate verified VRAM slack strictly within
            // `verified_layers_ceiling` to additional Tier-1 VRAM pinned layers FIRST,
            // leaving `stream_slots` for the streaming ring.
            let verified_avail_pinned = verified_layers_ceiling.saturating_sub(ring_bytes);
            let mut used = 0u64;
            let mut fit_k = 0usize;
            while fit_k < num_layers {
                let next_bytes = align_up_u64(layer_plans[fit_k].byte_len, 4096);
                if used.saturating_add(next_bytes) <= verified_avail_pinned {
                    used = used.saturating_add(next_bytes);
                    fit_k += 1;
                } else {
                    break;
                }
            }

            if fit_k == num_layers {
                is_resident = true;
                pinned_layers = num_layers;
            } else {
                is_resident = false;
                let pinned_bytes_for = |k: usize| -> (u64, Vec<usize>) {
                    let (sp, so) =
                        build_layer_residency_schedule(num_layers, k, allow_interleaved);
                    let sum_b = (0..num_layers)
                        .filter(|&l| sp[l])
                        .map(|l| align_up_u64(layer_plans[l].byte_len, 4096))
                        .sum();
                    (sum_b, so)
                };
                let (mut pinned_vram_used, mut sched_overflow) = pinned_bytes_for(fit_k);
                while fit_k > 0 && pinned_vram_used > verified_avail_pinned {
                    fit_k -= 1;
                    let (sum_b, so) = pinned_bytes_for(fit_k);
                    pinned_vram_used = sum_b;
                    sched_overflow = so;
                }
                let _ = pinned_vram_used;
                while fit_k + 1 < num_layers {
                    let (next_b, next_so) = pinned_bytes_for(fit_k + 1);
                    if next_b <= verified_avail_pinned {
                        fit_k += 1;
                        sched_overflow = next_so;
                    } else {
                        break;
                    }
                }
                pinned_layers = fit_k;
                let overflow_layers = num_layers.saturating_sub(pinned_layers);
                stream_slots = chosen_slots.min(overflow_layers.max(1));

                if stream_slots == 1 {
                    eprintln!(
                        "[WARN] GPU VRAM ceiling only fits 1 synchronous layer slot ({:.1} MiB slot). Raise --max-vram-mb by >= {:.1} MiB for async 2-slot streaming.",
                        slot_stride as f64 / mib_f,
                        slot_stride as f64 / mib_f,
                    );
                }

                // Tier 2: Bounded pinned Host RAM (`max_ram_mb - fixed_host_ram_bytes`,
                // capped by OS safe headroom). Remainder cascades deterministically to Tier 3 NVMe.
                let os_cap_bytes = avail_phys_ram_bytes.map(|avail| {
                    avail
                        .saturating_sub(MIN_FREE_OS_RAM_BYTES)
                        .min(avail / 2)
                });
                let user_cap_bytes = max_ram_mb.map(|cap_mb| {
                    cap_mb
                        .saturating_mul(MIB)
                        .saturating_sub(fixed_host_ram_bytes)
                });
                let host_cap_bytes = match (user_cap_bytes, os_cap_bytes) {
                    (Some(u), Some(o)) => u.min(o),
                    (Some(u), None) => u,
                    (None, Some(o)) => o,
                    (None, None) => u64::MAX,
                };
                let mut used_host = 0u64;
                let mut ram_fit = 0usize;
                for &l_idx in &sched_overflow {
                    let next_bytes = align_up_u64(layer_plans[l_idx].byte_len, 4096);
                    if used_host.saturating_add(next_bytes) <= host_cap_bytes {
                        used_host = used_host.saturating_add(next_bytes);
                        ram_fit += 1;
                    } else {
                        break;
                    }
                }
                pinned_ram_layers = ram_fit;
                nvme_stream_layers = overflow_layers.saturating_sub(ram_fit);
                cache_overflow_in_pinned_ram = pinned_ram_layers > 0;
            }
        }
    }

    let (layer_is_pinned, overflow_layer_indices) =
        build_layer_residency_schedule(num_layers, pinned_layers, allow_interleaved);

    let mut layers_vram_size = 0u64;
    for l_idx in 0..num_layers {
        if layer_is_pinned[l_idx] {
            layer_plans[l_idx].pinned_vram_offset = Some(layers_vram_size);
            layers_vram_size += align_up_u64(layer_plans[l_idx].byte_len, 4096);
        } else {
            layer_plans[l_idx].pinned_vram_offset = None;
        }
    }
    let ring_vram_offset = layers_vram_size;
    let slot_stride = align_up_u64(max_layer_bytes.max(4096), 4096);
    if !is_resident && stream_slots > 0 {
        layers_vram_size += (stream_slots as u64) * slot_stride;
    }
    layers_vram_size = layers_vram_size.max(4096);

    Ok((
        GpuResidencyPlan {
            is_resident,
            pinned_layers,
            stream_slots,
            cache_overflow_in_pinned_ram,
            pinned_ram_layers,
            nvme_stream_layers,
            layer_is_pinned,
            overflow_layer_indices,
        },
        layers_vram_size,
        ring_vram_offset,
    ))
}

pub(super) fn probe_cuda_device_uuid_by_ordinal(ordinal: usize) -> Option<[u8; 16]> {
    let api = cuda_sys::CudaApi::load().ok()?;
    // SAFETY: Read-only CUDA device enumeration/UUID query without creating a CUcontext.
    if unsafe { (api.cu_init)(0) } != 0 {
        return None;
    }
    let mut count = 0i32;
    // SAFETY: `cu_init(0)` succeeded above; `count` points to valid stack storage.
    if unsafe { (api.cu_device_get_count)(&mut count) } != 0 || ordinal >= count.max(0) as usize {
        return None;
    }
    let mut dev: cuda_sys::CUdevice = 0;
    // SAFETY: `0 <= ordinal < count`; `dev` points to valid stack storage.
    if unsafe { (api.cu_device_get)(&mut dev, ordinal as i32) } != 0 {
        return None;
    }
    api.device_uuid(dev)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum NvmlTargetResolution {
    VisibleCudaOrdinal(usize),
    ExactUuid([u8; 16]),
    UuidPrefix(String),
    FallbackDefaultDeviceZero,
    MaskedOut,
}

pub(super) fn plan_nvml_target_resolution(
    parsed: &crate::types::GpuDeviceSelector,
    vis: Option<&[String]>,
) -> NvmlTargetResolution {
    if let Some(entries) = vis {
        if entries.is_empty() {
            return NvmlTargetResolution::MaskedOut;
        }
        match parsed {
            crate::types::GpuDeviceSelector::Auto => {
                match crate::types::GpuDeviceSelector::parse(&entries[0]) {
                    Ok(crate::types::GpuDeviceSelector::Uuid(u)) => {
                        NvmlTargetResolution::ExactUuid(u)
                    }
                    Ok(crate::types::GpuDeviceSelector::UuidPrefix(pfx)) => {
                        NvmlTargetResolution::UuidPrefix(pfx)
                    }
                    _ => NvmlTargetResolution::VisibleCudaOrdinal(0),
                }
            }
            crate::types::GpuDeviceSelector::Ordinal(ord) => {
                let Some(entry) = entries.get(*ord) else {
                    return NvmlTargetResolution::MaskedOut;
                };
                match crate::types::GpuDeviceSelector::parse(entry) {
                    Ok(crate::types::GpuDeviceSelector::Uuid(u)) => {
                        NvmlTargetResolution::ExactUuid(u)
                    }
                    Ok(crate::types::GpuDeviceSelector::UuidPrefix(pfx)) => {
                        NvmlTargetResolution::UuidPrefix(pfx)
                    }
                    _ => NvmlTargetResolution::VisibleCudaOrdinal(*ord),
                }
            }
            crate::types::GpuDeviceSelector::Uuid(u) => NvmlTargetResolution::ExactUuid(*u),
            crate::types::GpuDeviceSelector::UuidPrefix(pfx) => {
                NvmlTargetResolution::UuidPrefix(pfx.clone())
            }
        }
    } else {
        match parsed {
            crate::types::GpuDeviceSelector::Auto => {
                NvmlTargetResolution::FallbackDefaultDeviceZero
            }
            crate::types::GpuDeviceSelector::Ordinal(ord) => {
                NvmlTargetResolution::VisibleCudaOrdinal(*ord)
            }
            crate::types::GpuDeviceSelector::Uuid(u) => NvmlTargetResolution::ExactUuid(*u),
            crate::types::GpuDeviceSelector::UuidPrefix(pfx) => {
                NvmlTargetResolution::UuidPrefix(pfx.clone())
            }
        }
    }
}

/// Resolves a UUID-matched NVML monitor handle for an explicit `selector` string (or
/// `GERU_GPU_DEVICE` / `CUDA_VISIBLE_DEVICES`), preferring `active_uuid` when an engine
/// has already bound a concrete GPU adapter.
pub fn nvml_monitor_for_selector(
    selector: Option<&str>,
    active_uuid: Option<[u8; 16]>,
) -> Option<vk_sys::NvmlMonitor> {
    if let Some(uuid) = active_uuid {
        if let Some(nv) = vk_sys::NvmlMonitor::try_load_for_uuid(Some(&uuid)) {
            return Some(nv);
        }
    }
    let parsed = match selector {
        Some(s) => crate::types::GpuDeviceSelector::parse(s).ok()?,
        None => crate::geru_env::gpu_device_spec()
            .as_deref()
            .and_then(|s| crate::types::GpuDeviceSelector::parse(s).ok())
            .unwrap_or(crate::types::GpuDeviceSelector::Auto),
    };
    let resolve_cuda_prefix = |pfx: &str| -> Option<[u8; 16]> {
        let api = cuda_sys::CudaApi::load().ok()?;
        // SAFETY: Idempotent driver init with flag 0 before read-only device enumeration.
        if unsafe { (api.cu_init)(0) } != 0 {
            return None;
        }
        let mut count = 0i32;
        // SAFETY: `cu_init` succeeded; `count` points to valid initialized stack storage.
        if unsafe { (api.cu_device_get_count)(&mut count) } != 0 {
            return None;
        }
        let matcher = crate::types::GpuDeviceSelector::UuidPrefix(pfx.to_string());
        for ord in 0..count.max(0) as usize {
            if let Some(u) = probe_cuda_device_uuid_by_ordinal(ord) {
                if matcher.matches_uuid(&u) {
                    return Some(u);
                }
            }
        }
        None
    };
    let vis = crate::geru_env::parse_cuda_visible_devices();
    match plan_nvml_target_resolution(&parsed, vis.as_deref()) {
        NvmlTargetResolution::MaskedOut => None,
        NvmlTargetResolution::ExactUuid(u) => vk_sys::NvmlMonitor::try_load_for_uuid(Some(&u)),
        NvmlTargetResolution::UuidPrefix(pfx) => {
            let uuid = resolve_cuda_prefix(&pfx)?;
            vk_sys::NvmlMonitor::try_load_for_uuid(Some(&uuid))
        }
        NvmlTargetResolution::VisibleCudaOrdinal(ord) => {
            if let Some(uuid) = probe_cuda_device_uuid_by_ordinal(ord) {
                vk_sys::NvmlMonitor::try_load_for_uuid(Some(&uuid))
            } else if vis.is_none() && ord == 0 {
                vk_sys::NvmlMonitor::try_load_for_uuid(None)
            } else {
                None
            }
        }
        NvmlTargetResolution::FallbackDefaultDeviceZero => {
            let uuid = probe_cuda_device_uuid_by_ordinal(0);
            vk_sys::NvmlMonitor::try_load_for_uuid(uuid.as_ref())
        }
    }
}

pub(super) fn probe_nvidia_cuda_hw_specs(target_uuid: Option<[u8; 16]>) -> (u32, u32, u32, u32, u32, u32) {
    let Ok(api) = cuda_sys::CudaApi::load() else {
        return (0, 0, 0, 0, 0, 0);
    };
    // SAFETY: Read-only CUDA device attribute queries without creating a CUcontext.
    if unsafe { (api.cu_init)(0) } != 0 {
        return (0, 0, 0, 0, 0, 0);
    }
    let mut count = 0i32;
    // SAFETY: `cu_init(0)` succeeded above; `count` is valid stack storage.
    if unsafe { (api.cu_device_get_count)(&mut count) } != 0 || count <= 0 {
        return (0, 0, 0, 0, 0, 0);
    }
    let mut matched_dev: Option<cuda_sys::CUdevice> = None;
    for idx in 0..count {
        let mut dev: cuda_sys::CUdevice = 0;
        // SAFETY: `0 <= idx < count`; `dev` is valid stack storage.
        if unsafe { (api.cu_device_get)(&mut dev, idx) } != 0 {
            continue;
        }
        if let Some(u) = target_uuid {
            if api.device_uuid(dev) == Some(u) {
                matched_dev = Some(dev);
                break;
            }
        } else {
            matched_dev = Some(dev);
            break;
        }
    }
    let Some(dev) = matched_dev else {
        return (0, 0, 0, 0, 0, 0);
    };
    let attr = |a: i32| -> u32 { api.device_attribute(dev, a).unwrap_or(0).max(0) as u32 };
    (
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_CLOCK_RATE),
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE),
        attr(cuda_sys::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH),
    )
}

