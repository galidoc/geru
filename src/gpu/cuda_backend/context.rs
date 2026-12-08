// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CUDA context lifecycle, device selection, PTX JIT compilation, and ISA telemetry.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::gpu::cuda_sys::*;
use crate::gpu::pipelines::{PipelineIsaStatistic, PipelineIsaStats};
use crate::gpu::ptx_kernels::{
    compile_ptx, compile_ptx_aux, compile_ptx_core, ptx_arch_target_for_cc, ptx_target_for_arch,
    CudaArchProfile,
};
use crate::gpu::{GpuDeviceInfo, NvmlMonitor};
use crate::types::GpuDeviceSelector;

use super::functions::{
    CudaAuxFunctions, CudaClockFunctions, CudaCoreFunctions, CudaFunctions,
    CUDA_TOTAL_KERNEL_COUNT, CUDA_WARP_SIZE,
};

pub struct CudaContext {
    pub api: CudaApi,
    pub ordinal: i32,
    pub device: CUdevice,
    pub cu_ctx: CUcontext,
    pub module: CUmodule,
    pub fns: CudaCoreFunctions,
    pub aux_module: OnceLock<Result<CudaAuxFunctions, String>>,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub max_smem_optin: i32,
    pub max_threads_sm: i32,
    pub max_regs_sm: i32,
    pub max_smem_sm: i32,
    pub max_blocks_sm: i32,
    pub l2_cache_bytes: i32,
    pub max_persisting_l2: i32,
    pub max_access_window_bytes: i32,
    pub driver_version: i32,
    pub arch_profile: CudaArchProfile,
    pub clock_khz: i32,
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
    pub can_map_host: bool,
    pub device_info: GpuDeviceInfo,
    pub(super) isa_stats_cache: OnceLock<Vec<PipelineIsaStats>>,
    pub jit_info_log: String,
    pub nvml: Option<NvmlMonitor>,
    pub driver_ctx_vram_bytes: u64,
    pub clock_module: OnceLock<Result<CudaClockFunctions, String>>,
    pub(super) poisoned: AtomicBool,
    pub(super) vram_dirty: AtomicBool,
}

// SAFETY: CUDA Driver API handles are valid across host threads once `cuCtxSetCurrent` binds `cu_ctx`.
unsafe impl Send for CudaContext {}
// SAFETY: Concurrent access is synchronized by the CUDA driver context/module invariants.
unsafe impl Sync for CudaContext {}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: Bind context before unloading modules/destroying context; null guards skip already-freed handles.
        unsafe {
            let _ = (self.api.cu_ctx_set_current)(self.cu_ctx);
            if let Some(Ok(cm)) = self.clock_module.get() {
                if !cm.module.is_null() {
                    let _ = (self.api.cu_module_unload)(cm.module);
                }
            }
            if let Some(Ok(am)) = self.aux_module.get() {
                if !am.module.is_null() {
                    let _ = (self.api.cu_module_unload)(am.module);
                }
            }
            if !self.module.is_null() {
                let _ = (self.api.cu_module_unload)(self.module);
                self.module = ptr::null_mut();
            }
            if !self.cu_ctx.is_null() {
                let _ = (self.api.cu_ctx_destroy)(self.cu_ctx);
                self.cu_ctx = ptr::null_mut();
            }
        }
    }
}

pub(super) static CUDA_CONTEXT_REGISTRY: Mutex<Option<HashMap<i32, Arc<CudaContext>>>> = Mutex::new(None);

/// Returns `true` when the CUDA device supports Turing+ INT8 Tensor Core (`imma.8816`)
/// instructions. Rejects `< SM 7.5` as well as known non-Tensor-Core Turing `TU116`/`TU117`
/// SKUs at `SM 7.5` (`GTX 16xx`, `MX450`/`MX550`, and `T400`-`T2000` workstation SKUs,
/// while preserving Tensor-Core-equipped `Tesla T4` / `NVIDIA T4` `TU104` GPUs).
pub fn cuda_device_supports_imma(cc_major: i32, cc_minor: i32, dev_name: &str) -> bool {
    if (cc_major, cc_minor) < (7, 5) {
        return false;
    }
    if (cc_major, cc_minor) > (7, 5) {
        return true;
    }
    let upper = dev_name.to_ascii_uppercase();
    if upper.contains("GTX 16") || upper.contains("MX450") || upper.contains("MX550") {
        return false;
    }
    let has_non_tc_t_sku = upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "T400" | "T500" | "T550" | "T600" | "T1000" | "T1200" | "T2000"
            )
        });
    !has_non_tc_t_sku
}

impl CudaContext {
    pub fn global() -> Result<Arc<CudaContext>, String> {
        let sel = crate::geru_env::gpu_device_spec()
            .as_deref()
            .map(GpuDeviceSelector::parse)
            .transpose()?
            .unwrap_or(GpuDeviceSelector::Auto);
        Self::for_selector(&sel)
    }

    pub fn probe_available(selector: &GpuDeviceSelector) -> bool {
        let Ok(api) = CudaApi::load() else {
            return false;
        };
        // SAFETY: `cuInit(0)` is idempotent in the CUDA Driver API.
        if api.check(unsafe { (api.cu_init)(0) }, "cuInit").is_err() {
            return false;
        }
        let Ok(ordinal) = Self::resolve_device_ordinal(&api, selector) else {
            return false;
        };
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is stack-allocated and `ordinal` was resolved by `resolve_device_ordinal`.
        if unsafe { (api.cu_device_get)(&mut dev, ordinal) } != CUDA_SUCCESS {
            return false;
        }
        let Ok(cc_major) = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        else {
            return false;
        };
        let Ok(cc_minor) = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        else {
            return false;
        };
        let mut name_buf = [0u8; 256];
        // SAFETY: `name_buf` provides 256 writable bytes matching the passed buffer length.
        let dev_name = if unsafe {
            (api.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut _,
                name_buf.len() as i32,
                dev,
            )
        } == CUDA_SUCCESS
        {
            let bytes = CStr::from_bytes_until_nul(&name_buf)
                .map(CStr::to_bytes)
                .unwrap_or(&name_buf);
            String::from_utf8_lossy(bytes).trim().to_string()
        } else {
            String::new()
        };
        cuda_device_supports_imma(cc_major, cc_minor, &dev_name)
    }

    pub fn for_selector(selector: &GpuDeviceSelector) -> Result<Arc<CudaContext>, String> {
        let api = CudaApi::load()?;
        // SAFETY: `cuInit(0)` initializes the CUDA driver if not already initialized.
        api.check(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let ordinal = Self::resolve_device_ordinal(&api, selector)?;
        {
            let guard = CUDA_CONTEXT_REGISTRY
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ctx) = guard.as_ref().and_then(|m| m.get(&ordinal)) {
                if !ctx.is_poisoned() {
                    return Ok(Arc::clone(ctx));
                }
            }
        }

        let created = Arc::new(Self::create_new_on_ordinal(api, ordinal)?);
        let mut guard = CUDA_CONTEXT_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        if let Some(existing) = map.get(&ordinal) {
            if !existing.is_poisoned() {
                return Ok(Arc::clone(existing));
            }
        }
        map.insert(ordinal, Arc::clone(&created));
        Ok(created)
    }

    /// Returns summed `driver_ctx_vram_bytes` across live cached CUDA contexts without initializing any context.
    pub fn cached_driver_ctx_vram_bytes() -> u64 {
        let guard = CUDA_CONTEXT_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|m| {
                m.values()
                    .filter(|c| !c.is_poisoned())
                    .map(|c| c.driver_ctx_vram_bytes)
                    .sum()
            })
            .unwrap_or(0)
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn mark_vram_dirty(&self) {
        self.vram_dirty.store(true, Ordering::Release);
    }

    #[inline]
    pub(super) fn take_vram_dirty(&self) -> bool {
        self.vram_dirty.swap(false, Ordering::AcqRel)
    }

    pub(super) fn evict_ordinal_ctx(ordinal: i32, cu_ctx: CUcontext) {
        let mut guard = CUDA_CONTEXT_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut() {
            let matches = map.get(&ordinal).is_some_and(|c| c.cu_ctx == cu_ctx);
            if matches {
                map.remove(&ordinal);
            }
        }
    }

    /// Checks a CUDA Driver API return code, evicts this `CudaContext` from the recoverable registry
    /// when a sticky/fatal or WDDM TDR fault occurs (`700/702/709/719/214/...`), and attaches
    /// actionable WDDM TDR diagnostics.
    #[inline]
    pub fn check_driver_rc(&self, rc: CUresult, op: &str) -> Result<(), String> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        if self.api.is_fatal_driver_error(rc) {
            self.poisoned.store(true, Ordering::Release);
            Self::evict_ordinal_ctx(self.ordinal, self.cu_ctx);
        }
        Err(self.api.format_error_with_tdr_hint(rc, op))
    }

    /// Test helper to deterministically simulate a fatal/TDR CUDA Driver API return code without
    /// actually hanging the GPU. Triggers normal poisoning + registry eviction + TDR messaging.
    pub fn simulate_driver_status_for_test(&self, rc: CUresult, op: &str) -> Result<(), String> {
        self.check_driver_rc(rc, op)
    }

    #[inline]
    pub fn make_current(&self) -> Result<(), String> {
        if self.is_poisoned() {
            Self::evict_ordinal_ctx(self.ordinal, self.cu_ctx);
            return Err(format!(
                "CUDA context on device {} was poisoned by a prior driver/TDR fault; reopen to recover",
                self.ordinal
            ));
        }
        // SAFETY: `self.cu_ctx` is a live primary/user CUDA context until `CudaContext::drop`.
        let rc = unsafe { (self.api.cu_ctx_set_current)(self.cu_ctx) };
        self.check_driver_rc(rc, "cuCtxSetCurrent")
    }

    /// Bind this CUDA context strictly for destructor/cache teardown even if `poisoned` is set
    /// after a WDDM TDR or fatal driver fault (mirrors `CudaContext::drop` and ignores errors).
    #[inline]
    pub(crate) fn bind_for_teardown(&self) {
        // SAFETY: Context remains valid until `CudaContext::drop`, regardless of poison state.
        let _ = unsafe { (self.api.cu_ctx_set_current)(self.cu_ctx) };
    }

    /// Resolve visible CUDA driver ordinals `0..dev_count` respecting `CUDA_VISIBLE_DEVICES`.
    /// Note that `nvcuda.dll` / `libcuda.so` already filters and remaps numeric `CUDA_VISIBLE_DEVICES`
    /// entries before `cuDeviceGetCount()` returns, so numeric specs map to `(0..dev_count)` in order.
    pub(super) fn resolve_visible_ordinals_with_uuids(
        dev_count: i32,
        vis_entries: Option<&[String]>,
        mut get_uuid: impl FnMut(i32) -> Option<[u8; 16]>,
    ) -> Result<Vec<i32>, String> {
        if dev_count <= 0 {
            return Err("No CUDA-capable NVIDIA device found".to_string());
        }
        let Some(vis_entries) = vis_entries else {
            return Ok((0..dev_count).collect());
        };
        if vis_entries.is_empty() {
            return Err("No CUDA devices visible under CUDA_VISIBLE_DEVICES".to_string());
        }
        if vis_entries
            .iter()
            .all(|entry| entry.parse::<i32>().is_ok_and(|ord| ord >= 0))
        {
            // Driver runtime already filtered & remapped numeric CUDA_VISIBLE_DEVICES into 0..dev_count.
            return Ok((0..dev_count).collect());
        }
        let mut all_valid = Vec::with_capacity(vis_entries.len());
        for entry in vis_entries {
            if let Ok(ord) = entry.parse::<i32>() {
                if ord >= 0 && ord < dev_count && !all_valid.contains(&ord) {
                    all_valid.push(ord);
                }
            } else {
                let mut matched = None;
                let parsed_uuid = crate::types::parse_gpu_uuid_bytes(entry);
                let norm_pref = entry
                    .strip_prefix("GPU-")
                    .or_else(|| entry.strip_prefix("gpu-"))
                    .unwrap_or(entry)
                    .replace('-', "")
                    .to_ascii_lowercase();
                for d_idx in 0..dev_count {
                    if let Some(u) = get_uuid(d_idx) {
                        if let Some(tu) = parsed_uuid {
                            if u == tu {
                                matched = Some(d_idx);
                                break;
                            }
                        } else if !norm_pref.is_empty() {
                            let hex: String = u.iter().map(|b| format!("{:02x}", b)).collect();
                            if hex.starts_with(&norm_pref) {
                                matched = Some(d_idx);
                                break;
                            }
                        }
                    }
                }
                if let Some(m) = matched {
                    if !all_valid.contains(&m) {
                        all_valid.push(m);
                    }
                }
            }
        }
        if !all_valid.is_empty() {
            return Ok(all_valid);
        }
        Err("No visible CUDA devices matched CUDA_VISIBLE_DEVICES".to_string())
    }

    pub(super) fn enumerate_visible_ordinals(api: &CudaApi, dev_count: i32) -> Result<Vec<i32>, String> {
        let vis_entries = crate::geru_env::parse_cuda_visible_devices();
        Self::resolve_visible_ordinals_with_uuids(dev_count, vis_entries.as_deref(), |d_idx| {
            let mut dev: CUdevice = 0;
            // SAFETY: `dev` is stack-allocated and `d_idx` is in `0..dev_count`.
            if unsafe { (api.cu_device_get)(&mut dev, d_idx) } == CUDA_SUCCESS {
                api.device_uuid(dev)
            } else {
                None
            }
        })
    }

    pub(super) fn resolve_device_ordinal(api: &CudaApi, selector: &GpuDeviceSelector) -> Result<i32, String> {
        let mut dev_count = 0i32;
        api.check(
            // SAFETY: Driver is initialized and `dev_count` is writable stack storage.
            unsafe { (api.cu_device_get_count)(&mut dev_count) },
            "cuDeviceGetCount",
        )?;
        let visible = Self::enumerate_visible_ordinals(api, dev_count)?;
        match selector {
            GpuDeviceSelector::Auto => Ok(visible[0]),
            GpuDeviceSelector::Ordinal(idx) => visible.get(*idx).copied().ok_or_else(|| {
                format!(
                    "Requested CUDA GPU ordinal {} out of range ({} visible CUDA device(s))",
                    idx,
                    visible.len()
                )
            }),
            GpuDeviceSelector::Uuid(_) | GpuDeviceSelector::UuidPrefix(_) => {
                let mut avail = Vec::with_capacity(visible.len());
                for &ord in &visible {
                    let mut dev: CUdevice = 0;
                    // SAFETY: `ord` is a visible device ordinal and `dev` is writable.
                    if unsafe { (api.cu_device_get)(&mut dev, ord) } == CUDA_SUCCESS {
                        if let Some(uuid) = api.device_uuid(dev) {
                            if selector.matches_uuid(&uuid) {
                                return Ok(ord);
                            }
                            avail.push(format!("ord={}", ord));
                        } else {
                            avail.push(format!("ord={} (uuid unavailable)", ord));
                        }
                    }
                }
                Err(format!(
                    "Requested GPU UUID did not match any visible CUDA device (available: {})",
                    avail.join(", ")
                ))
            }
        }
    }

    pub(super) fn create_new_on_ordinal(api: CudaApi, ordinal: i32) -> Result<Self, String> {
        let mut dev: CUdevice = 0;
        // SAFETY: `ordinal` was validated against visible device count and `dev` is stack-allocated.
        api.check(unsafe { (api.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let device_uuid = api.device_uuid(dev);
        let adapter_luid: Option<(u32, i32)> = {
            #[cfg(windows)]
            {
                api.cu_device_get_luid.and_then(|get_luid| {
                    let mut raw_luid = [0i8; 8];
                    let mut node_mask = 0u32;
                    // SAFETY: `raw_luid` is an 8-byte stack buffer matching CUDA's LUID out-param size.
                    let rc = unsafe { get_luid(raw_luid.as_mut_ptr(), &mut node_mask, dev) };
                    if rc == CUDA_SUCCESS {
                        let b: [u8; 8] = raw_luid.map(|c| c as u8);
                        Some((
                            u32::from_le_bytes(b[0..4].try_into().unwrap()),
                            i32::from_le_bytes(b[4..8].try_into().unwrap()),
                        ))
                    } else {
                        None
                    }
                })
            }
            #[cfg(not(windows))]
            {
                None
            }
        };

        let mut name_buf = [0u8; 256];
        api.check(
            // SAFETY: `name_buf` provides 256 writable bytes matching the length argument.
            unsafe {
                (api.cu_device_get_name)(
                    name_buf.as_mut_ptr() as *mut _,
                    name_buf.len() as i32,
                    dev,
                )
            },
            "cuDeviceGetName",
        )?;
        let dev_name = {
            let bytes = CStr::from_bytes_until_nul(&name_buf)
                .map(CStr::to_bytes)
                .unwrap_or(&name_buf);
            String::from_utf8_lossy(bytes).trim().to_string()
        };

        let cc_major = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let cc_minor = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        if !cuda_device_supports_imma(cc_major, cc_minor, &dev_name) {
            if (cc_major, cc_minor) < (7, 5) {
                return Err(format!(
                    "CUDA device {} compute capability {}.{} < 7.5 (Turing IMMA required)",
                    dev_name, cc_major, cc_minor
                ));
            }
            return Err(format!(
                "CUDA device {} (SM {}.{}) is a non-Tensor-Core GPU lacking IMMA support (use --device vulkan or --device cpu)",
                dev_name, cc_major, cc_minor
            ));
        }

        let sm_count = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_smem_optin = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap_or(65536);
        let max_threads_sm = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
            .unwrap_or(1024)
            .max(512);
        let max_regs_sm = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
            .unwrap_or(65536)
            .max(32768);
        let max_smem_sm = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
            .unwrap_or(65536)
            .max(49152);
        let max_blocks_sm = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)
            .unwrap_or(16)
            .max(1);
        let l2_cache_bytes = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(0)
            .max(0);
        let max_persisting_l2 = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
            .unwrap_or(0)
            .max(0);
        let max_access_window_bytes = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)
            .unwrap_or(0)
            .max(0);
        let clock_khz = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_CLOCK_RATE)
            .unwrap_or(0);
        let mem_clock_khz = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
            .unwrap_or(0);
        let mem_bus_width_bits = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
            .unwrap_or(0);
        let can_map_host = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)
            .unwrap_or(0)
            != 0;

        let mut total_bytes = 0usize;
        api.check(
            // SAFETY: `dev` is a valid device and `total_bytes` is writable stack storage.
            unsafe { (api.cu_device_total_mem)(&mut total_bytes, dev) },
            "cuDeviceTotalMem_v2",
        )?;

        let mut drv_ver = 0i32;
        // SAFETY: `drv_ver` is writable stack storage for the driver version query.
        let _ = unsafe { (api.cu_driver_get_version)(&mut drv_ver) };

        let arch_profile = CudaArchProfile {
            cc_major,
            cc_minor,
            sm_count,
            l2_cache_bytes,
            max_smem_optin,
            max_smem_sm,
            max_regs_sm,
            max_threads_sm,
            max_persisting_l2,
            max_access_window_bytes,
            driver_version: drv_ver,
        };

        let nvml = NvmlMonitor::try_load_for_uuid(device_uuid.as_ref());
        let mut ctx_vram_tracker = crate::telemetry::ProcessVramTracker::for_self_luid(adapter_luid);
        let pre_ctx_proc_vram = ctx_vram_tracker.sample_bytes_with_nvml(nvml.as_ref());

        let mut cu_ctx: CUcontext = ptr::null_mut();
        let ctx_flags = CU_CTX_SCHED_AUTO | if can_map_host { CU_CTX_MAP_HOST } else { 0 };
        api.check(
            // SAFETY: `dev` is valid and `cu_ctx` is writable stack storage; destroyed on any subsequent init failure.
            unsafe { (api.cu_ctx_create)(&mut cu_ctx, ctx_flags, dev) },
            "cuCtxCreate_v2",
        )?;

        let want_isa_log = crate::geru_env::gpu_profile_isa();
        let ptx = compile_ptx_core(&arch_profile);
        let (module, jit_info_log) = match Self::load_ptx_fast_or_ex(&api, &ptx, want_isa_log) {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: `cu_ctx` was just created above and must be cleaned up on early error.
                unsafe {
                    let _ = (api.cu_ctx_destroy)(cu_ctx);
                }
                return Err(format!("CUDA PTX JIT compilation failed: {}", e));
            }
        };

        let mut free_vram = 0usize;
        let mut total_vram_ctx = total_bytes;
        // SAFETY: Active `cu_ctx` is current and out-pointers are stack-allocated.
        let _ = unsafe { (api.cu_mem_get_info)(&mut free_vram, &mut total_vram_ctx) };

        let core_specs = CudaCoreFunctions::specs_for_arch(&arch_profile);
        let core_handles = match Self::load_kernel_specs(&api, module, &arch_profile, &core_specs) {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: Unload `module` before destroying `cu_ctx` on error exit.
                unsafe {
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_ctx_destroy)(cu_ctx);
                }
                return Err(e);
            }
        };
        let fns = CudaCoreFunctions::from_handles(&arch_profile, &core_handles);

        let post_ctx_proc_vram = ctx_vram_tracker.sample_bytes_with_nvml(nvml.as_ref());
        const DEFAULT_CUDA_CTX_OVERHEAD_BYTES: u64 = 96 * 1024 * 1024;
        const MIN_CUDA_CTX_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;
        const MAX_CUDA_CTX_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
        let driver_ctx_vram_bytes = match (pre_ctx_proc_vram, post_ctx_proc_vram) {
            (Some(pre), Some(post)) if post > pre => (post - pre)
                .clamp(MIN_CUDA_CTX_OVERHEAD_BYTES, MAX_CUDA_CTX_OVERHEAD_BYTES),
            (None, Some(post)) if post > 0 => {
                post.clamp(MIN_CUDA_CTX_OVERHEAD_BYTES, MAX_CUDA_CTX_OVERHEAD_BYTES)
            }
            _ => DEFAULT_CUDA_CTX_OVERHEAD_BYTES,
        };

        let (tot_v, free_v) = if let Some(ref nv) = nvml {
            nv.query_vram_bytes()
                .map(|(t, _, f)| (t, f))
                .unwrap_or((total_vram_ctx as u64, free_vram as u64))
        } else {
            (total_vram_ctx as u64, free_vram as u64)
        };

        let device_info = GpuDeviceInfo {
            name: dev_name.clone(),
            vendor_id: 0x10DE,
            device_id: ((cc_major as u32) << 8) | (cc_minor as u32),
            driver_version: drv_ver.max(0) as u32,
            api_version: drv_ver.max(0) as u32,
            total_vram_bytes: tot_v,
            free_vram_bytes: free_v,
            has_dp4a: true,
            has_coopmat: true,
            has_coopmat_f16_16x16x16: true,
            has_coopmat_i8_16x16x32: true,
            int8_imma_supported: true,
            has_vulkan_memory_model: true,
            has_16bit_storage: true,
            has_bda: true,
            has_pipeline_executable_properties: true,
            has_mem_budget_ext: false,
            has_shader_clock: true,
            has_shader_buffer_int64_atomics: true,
            subgroup_size: CUDA_WARP_SIZE,
            max_shared_mem_bytes: max_smem_optin.max(49152) as u32,
            compute_qf: 0,
            transfer_qf: 1,
            sm_count: sm_count.max(0) as u32,
            cc_major: cc_major.max(0) as u32,
            cc_minor: cc_minor.max(0) as u32,
            sm_clock_khz: clock_khz.max(0) as u32,
            mem_clock_khz: mem_clock_khz.max(0) as u32,
            mem_bus_width_bits: mem_bus_width_bits.max(0) as u32,
            device_uuid,
            adapter_luid,
        };

        let ctx_out = Self {
            api,
            ordinal,
            device: dev,
            cu_ctx,
            module,
            fns,
            aux_module: OnceLock::new(),
            cc_major,
            cc_minor,
            sm_count,
            max_smem_optin,
            max_threads_sm,
            max_regs_sm,
            max_smem_sm,
            max_blocks_sm,
            l2_cache_bytes,
            max_persisting_l2,
            max_access_window_bytes,
            driver_version: drv_ver,
            arch_profile,
            clock_khz,
            mem_clock_khz,
            mem_bus_width_bits,
            can_map_host,
            device_info,
            isa_stats_cache: OnceLock::new(),
            jit_info_log,
            nvml,
            driver_ctx_vram_bytes,
            clock_module: OnceLock::new(),
            poisoned: AtomicBool::new(false),
            vram_dirty: AtomicBool::new(false),
        };

        if want_isa_log {
            let stats = ctx_out.isa_stats();
            let ptx_tgt = ptx_target_for_arch(&ctx_out.arch_profile).1;
            let (_arch_tgt, mma_tier) = ptx_arch_target_for_cc(cc_major, cc_minor);
            eprintln!(
                "[GERU-CUDA] PTX ISA & Hardware Occupancy ({}, SM {}.{} [{} / {}], {} SMs, max_threads/SM={}, max_regs/SM={}, max_smem/SM={}B):",
                dev_name, cc_major, cc_minor, ptx_tgt, mma_tier, sm_count, max_threads_sm, max_regs_sm, max_smem_sm
            );
            for st in stats {
                let note = st.driver_notes.first().map(|s| s.as_str()).unwrap_or("");
                eprintln!(
                    "  - {:<34} | regs={:<3} | spill={:<2}B | smem={:<6}B | occ={:>5.1}% | {}",
                    st.pipeline_name,
                    st.vgpr_count.unwrap_or(0),
                    st.local_spill_bytes.unwrap_or(0),
                    st.shared_mem_bytes.unwrap_or(0),
                    st.occupancy_pct.unwrap_or(0.0),
                    note,
                );
            }
        }

        Ok(ctx_out)
    }

    pub(super) fn load_ptx_fast_or_ex(
        api: &CudaApi,
        ptx_nul: &[u8],
        need_info_log: bool,
    ) -> Result<(CUmodule, String), String> {
        if !need_info_log {
            if let Ok(module) = api.load_ptx_module_raw(ptx_nul) {
                return Ok((module, String::new()));
            }
        }
        let (module, jit_info_log, jit_err_log) = api.load_ptx_module(ptx_nul)?;
        if !jit_err_log.is_empty() {
            // SAFETY: `module` was loaded above and must be unloaded before returning JIT errors.
            unsafe {
                let _ = (api.cu_module_unload)(module);
            }
            return Err(format!("CUDA PTX JIT reported errors: {}", jit_err_log));
        }
        Ok((module, jit_info_log))
    }

    pub(super) fn load_kernel_specs(
        api: &CudaApi,
        module: CUmodule,
        arch: &CudaArchProfile,
        specs: &[(&'static str, u32, usize)],
    ) -> Result<Vec<CUfunction>, String> {
        let max_smem_optin = arch.max_smem_optin;
        let mut handles = Vec::with_capacity(specs.len());
        for &(name, block_threads, dyn_smem_bytes) in specs {
            let cname = CString::new(name).map_err(|_| "NUL in kernel name".to_string())?;
            let mut func: CUfunction = ptr::null_mut();
            api.check(
                // SAFETY: `module` is live in the current context and `cname` is NUL-terminated.
                unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
                name,
            )?;
            let local_spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            if local_spill > 0 {
                if cfg!(test) || crate::geru_env::gpu_strict_spill() {
                    return Err(format!(
                        "CUDA PTX kernel '{}' spilled {} bytes to local memory",
                        name, local_spill
                    ));
                }
                eprintln!(
                    "[GERU-CUDA] WARN: kernel '{}' spilled {} bytes to local memory on SM {}.{} (driver {}); continuing (set GERU_STRICT_SPILL=1 to fail fast)",
                    name, local_spill, arch.cc_major, arch.cc_minor, arch.driver_version
                );
            }
            let max_thr_chk = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
                .unwrap_or(1024);
            if max_thr_chk > 0 && max_thr_chk < block_threads as i32 {
                let num_regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap_or(-1);
                return Err(format!(
                    "CUDA PTX kernel '{}' MAX_THREADS_PER_BLOCK={} < launch block_threads={} (NUM_REGS={})",
                    name, max_thr_chk, block_threads, num_regs
                ));
            }
            let static_smem_bytes = api.func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
            if dyn_smem_bytes > 0 {
                let avail_optin = (max_smem_optin - static_smem_bytes.max(0)).max(0);
                let optin_target = avail_optin.max(dyn_smem_bytes as i32);
                api.func_set_attribute(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    optin_target,
                )?;
                let _ = api.func_set_attribute(
                    func,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
                );
            } else if static_smem_bytes >= 16384 {
                let _ = api.func_set_attribute(
                    func,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
                );
            }
            handles.push(func);
        }
        Ok(handles)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_isa_stats_for_specs(
        api: &CudaApi,
        arch: &CudaArchProfile,
        max_blocks_sm: i32,
        clock_khz: i32,
        jit_info_log: &str,
        specs: &[(&'static str, u32, usize)],
        handles: &[CUfunction],
        stats_out: &mut Vec<PipelineIsaStats>,
    ) {
        let cc_major = arch.cc_major;
        let cc_minor = arch.cc_minor;
        let sm_count = arch.sm_count;
        let max_threads_sm = arch.max_threads_sm;
        let max_regs_sm = arch.max_regs_sm;
        let max_smem_sm = arch.max_smem_sm;

        for (&(name, block_threads, dyn_smem_bytes), &func) in specs.iter().zip(handles.iter()) {
            let local_spill = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
                .unwrap_or(0);
            let static_smem_bytes = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
                .unwrap_or(0);
            let shared_bytes = static_smem_bytes.max(0) + dyn_smem_bytes as i32;
            let num_regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap_or(0);
            let max_thr_blk = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
                .unwrap_or(1024);
            let ptx_ver = api.func_attribute(func, CU_FUNC_ATTRIBUTE_PTX_VERSION).unwrap_or(75);
            let bin_ver = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_BINARY_VERSION)
                .unwrap_or(cc_major * 10 + cc_minor);
            let carveout = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT)
                .unwrap_or(-1);
            let max_dyn_smem = api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
                .unwrap_or(0);
            let active_blocks_drv = api
                .occupancy_max_active_blocks_per_sm(func, block_threads, dyn_smem_bytes)
                .unwrap_or(0);

            let cta_thr = block_threads as i32;
            let regs_per_cta = (num_regs.max(1) * cta_thr).max(1);
            let ctas_by_regs = max_regs_sm / regs_per_cta;
            let ctas_by_smem = if shared_bytes > 0 {
                max_smem_sm / shared_bytes
            } else {
                max_blocks_sm
            };
            let ctas_by_thr = max_threads_sm / cta_thr.max(32);
            let est_ctas = ctas_by_regs
                .min(ctas_by_smem)
                .min(ctas_by_thr)
                .min(max_blocks_sm)
                .max(0);
            let active_blocks_per_sm = if active_blocks_drv > 0 {
                active_blocks_drv
            } else {
                est_ctas
            };
            let occ_pct = ((active_blocks_per_sm * cta_thr) as f64
                / (max_threads_sm as f64)
                * 100.0)
                .clamp(0.0, 100.0);

            let note = if jit_info_log.is_empty() {
                format!(
                    "{} CTAs/SM ({} thr/CTA), {:.1}% SM occ ({} SMs), carveout={}, max_dyn_smem={}",
                    active_blocks_per_sm,
                    block_threads,
                    occ_pct,
                    sm_count,
                    carveout,
                    max_dyn_smem
                )
            } else {
                format!(
                    "{} CTAs/SM ({} thr/CTA), {:.1}% SM occ, carveout={} | {}",
                    active_blocks_per_sm, block_threads, occ_pct, carveout, jit_info_log
                )
            };

            stats_out.push(PipelineIsaStats {
                pipeline_name: name.to_string(),
                executable_name: format!("{}_sm{}{}", name, cc_major, cc_minor),
                executable_description: format!(
                    "CUDA Driver JIT PTX ({} threads/CTA, SM {}.{}, clock={} MHz)",
                    block_threads,
                    cc_major,
                    cc_minor,
                    clock_khz / 1000
                ),
                subgroup_size: CUDA_WARP_SIZE,
                vgpr_count: Some(num_regs as u64),
                sgpr_count: None,
                shared_mem_bytes: Some(shared_bytes as u64),
                local_spill_bytes: Some(local_spill as u64),
                instruction_count: None,
                binary_size_bytes: None,
                occupancy_pct: Some(occ_pct),
                clk_vgpr_count: None,
                clk_occupancy_pct: None,
                clk_local_spill_bytes: None,
                raw_statistics: vec![
                    PipelineIsaStatistic {
                        name: "NUM_REGS".to_string(),
                        description: "Hardware registers per thread (cuFuncGetAttribute)".to_string(),
                        value: num_regs.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "LOCAL_SIZE_BYTES".to_string(),
                        description: "Per-thread local memory spill bytes".to_string(),
                        value: local_spill.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "SHARED_SIZE_BYTES".to_string(),
                        description: "Static shared memory per CTA".to_string(),
                        value: shared_bytes.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "ACTIVE_BLOCKS_PER_SM".to_string(),
                        description: "cuOccupancyMaxActiveBlocksPerMultiprocessor active CTAs/SM".to_string(),
                        value: active_blocks_per_sm.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "THREADS_PER_CTA".to_string(),
                        description: "Launch threads per CTA".to_string(),
                        value: block_threads.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "PREFERRED_SHARED_MEMORY_CARVEOUT".to_string(),
                        description: "Preferred SMEM carveout attribute (%)".to_string(),
                        value: carveout.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "MAX_DYNAMIC_SHARED_SIZE_BYTES".to_string(),
                        description: "Max dynamic shared memory per block attribute".to_string(),
                        value: max_dyn_smem.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "MAX_THREADS_PER_BLOCK".to_string(),
                        description: "Maximum block threads allowed by register limit".to_string(),
                        value: max_thr_blk.to_string(),
                    },
                    PipelineIsaStatistic {
                        name: "PTX_BINARY_VERSION".to_string(),
                        description: "Compiled PTX / SASS SM version".to_string(),
                        value: format!("ptx{} -> sm_{}", ptx_ver, bin_ver),
                    },
                ],
                internal_reprs: Vec::new(),
                driver_notes: vec![note],
            });
        }
    }

    pub fn aux_fns(&self) -> Result<&CudaAuxFunctions, String> {
        let res = self.aux_module.get_or_init(|| {
            self.make_current()?;
            let want_isa_log = crate::geru_env::gpu_profile_isa();
            let ptx = compile_ptx_aux(&self.arch_profile);
            let (module, jit_info_log) = Self::load_ptx_fast_or_ex(&self.api, &ptx, want_isa_log)?;
            let aux_specs = CudaAuxFunctions::specs_for_arch(&self.arch_profile);
            let handles = match Self::load_kernel_specs(&self.api, module, &self.arch_profile, &aux_specs) {
                Ok(h) => h,
                Err(e) => {
                    // SAFETY: Unload `module` on kernel-resolution error before returning.
                    unsafe {
                        let _ = (self.api.cu_module_unload)(module);
                    }
                    return Err(e);
                }
            };
            self.mark_vram_dirty();
            Ok(CudaAuxFunctions::from_handles(&self.arch_profile, module, jit_info_log, &handles))
        });
        res.as_ref().map_err(|e| e.clone())
    }

    pub fn flash_attn_gqa_tc_d128_fn(&self) -> Result<CUfunction, String> {
        if let Some(f) = self.fns.flash_attn_gqa_tc_d128 {
            return Ok(f);
        }
        self.aux_fns()?
            .flash_attn_gqa_tc_d128
            .ok_or_else(|| "flash_attn_gqa_tc_d128 missing from Aux module".to_string())
    }

    pub fn gemm_gate_up_swiglu_i8_tc_row_m32n32_fn(&self) -> Result<CUfunction, String> {
        if let Some(f) = self.fns.gemm_gate_up_swiglu_i8_tc_row_m32n32 {
            return Ok(f);
        }
        self.aux_fns()?
            .gemm_gate_up_swiglu_i8_tc_row_m32n32
            .ok_or_else(|| "gemm_gate_up_swiglu_i8_tc_row_m32n32 missing from Aux module".to_string())
    }

    pub fn isa_stats(&self) -> &[PipelineIsaStats] {
        self.isa_stats_cache.get_or_init(|| {
            let _ = self.make_current();
            let mut stats = Vec::with_capacity(CUDA_TOTAL_KERNEL_COUNT);
            let core_specs = CudaCoreFunctions::specs_for_arch(&self.arch_profile);
            let core_handles = self.fns.as_handles();
            Self::append_isa_stats_for_specs(
                &self.api,
                &self.arch_profile,
                self.max_blocks_sm,
                self.clock_khz,
                &self.jit_info_log,
                &core_specs,
                &core_handles,
                &mut stats,
            );
            if let Ok(aux) = self.aux_fns() {
                let aux_specs = CudaAuxFunctions::specs_for_arch(&self.arch_profile);
                let aux_handles = aux.as_handles_for_arch();
                Self::append_isa_stats_for_specs(
                    &self.api,
                    &self.arch_profile,
                    self.max_blocks_sm,
                    self.clock_khz,
                    &aux.jit_info_log,
                    &aux_specs,
                    &aux_handles,
                    &mut stats,
                );
            }
            stats
        })
    }

    pub fn clock_fns(&self) -> Result<&CudaClockFunctions, String> {
        let res = self.clock_module.get_or_init(|| {
            self.make_current()?;
            let ptx = compile_ptx(&self.arch_profile, true);
            let (module, jit_info) =
                Self::load_ptx_fast_or_ex(&self.api, &ptx, crate::geru_env::gpu_profile_isa())?;
            let core_specs = CudaCoreFunctions::specs_for_arch(&self.arch_profile);
            let aux_specs = CudaAuxFunctions::specs_for_arch(&self.arch_profile);
            let core_handles =
                match Self::load_kernel_specs(&self.api, module, &self.arch_profile, &core_specs) {
                    Ok(h) => h,
                    Err(e) => {
                        // SAFETY: Unload clock `module` if core kernel lookup fails.
                        unsafe {
                            let _ = (self.api.cu_module_unload)(module);
                        }
                        return Err(e);
                    }
                };
            let aux_handles =
                match Self::load_kernel_specs(&self.api, module, &self.arch_profile, &aux_specs) {
                    Ok(h) => h,
                    Err(e) => {
                        // SAFETY: Unload clock `module` if aux kernel lookup fails.
                        unsafe {
                            let _ = (self.api.cu_module_unload)(module);
                        }
                        return Err(e);
                    }
                };
            let mut clk_isa_stats = Vec::with_capacity(CUDA_TOTAL_KERNEL_COUNT);
            Self::append_isa_stats_for_specs(
                &self.api,
                &self.arch_profile,
                self.max_blocks_sm,
                self.clock_khz,
                &jit_info,
                &core_specs,
                &core_handles,
                &mut clk_isa_stats,
            );
            Self::append_isa_stats_for_specs(
                &self.api,
                &self.arch_profile,
                self.max_blocks_sm,
                self.clock_khz,
                &jit_info,
                &aux_specs,
                &aux_handles,
                &mut clk_isa_stats,
            );
            self.mark_vram_dirty();
            Ok(CudaClockFunctions {
                module,
                fns: CudaFunctions::from_core_and_aux(&self.arch_profile, &core_handles, &aux_handles),
                isa_stats: clk_isa_stats,
            })
        });
        res.as_ref().map_err(|e| e.clone())
    }

    pub fn query_vram_usage(&self) -> (u64, u64, u64) {
        if let Some(ref nv) = self.nvml {
            if let Some(res) = nv.query_vram_bytes() {
                return res;
            }
        }
        let mut free_b = 0usize;
        let mut total_b = self.device_info.total_vram_bytes as usize;
        // SAFETY: Active context is valid and out-pointers are writable stack slots.
        let _ = unsafe { (self.api.cu_mem_get_info)(&mut free_b, &mut total_b) };
        let t = total_b as u64;
        let f = free_b as u64;
        (t, t.saturating_sub(f), f)
    }
}

