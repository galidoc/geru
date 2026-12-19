// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Vulkan instance/device selection, compute and transfer queue management, and pipeline setup.

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use super::discovery::{probe_cuda_device_uuid_by_ordinal, probe_nvidia_cuda_hw_specs};
use super::pipelines::{ClockComputePipelines, ComputePipelines, PipelineIsaStats};
use super::profiler::query_vram_usage;
use super::vk_sys::*;
use super::GpuDeviceInfo;

/// Returns `true` when a Vulkan physical device's native subgroup size is supported
/// by GERu's compute shaders (power-of-two in `8..=128`: covers Intel Xe/Arc 8/16/32,
/// ARM Mali Valhall 16, NVIDIA/RDNA 32, AMD GCN/CDNA/RDNA 64, and Adreno 64/128;
/// 8-lane minimum matches `gemv_tetrad_dp4a` 8-way butterfly reductions).
#[inline]
pub(crate) fn is_supported_vulkan_subgroup_size(subgroup_size: u32) -> bool {
    (8..=128).contains(&subgroup_size) && subgroup_size.is_power_of_two()
}

/// Returns `true` when compute shaders have the required Vulkan subgroup stage and
/// operations (`BASIC`, `ARITHMETIC`, and `SHUFFLE` in `VK_SHADER_STAGE_COMPUTE_BIT`).
#[inline]
pub(crate) fn has_required_vulkan_subgroup_ops(
    supported_stages: VkFlags,
    supported_ops: VkFlags,
) -> bool {
    let required_ops = VK_SUBGROUP_FEATURE_BASIC_BIT
        | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
        | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    (supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
        && (supported_ops & required_ops) == required_ops
}

/// Returns `true` when compute shaders support pinning `requiredSubgroupSize = 32`
/// via Vulkan 1.3 `subgroupSizeControl` across workgroups up to 256 invocations.
#[inline]
pub(crate) fn supports_required_vulkan_subgroup_size_32(
    subgroup_size_control: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    max_compute_workgroup_subgroups: u32,
    required_stages: VkFlags,
) -> bool {
    subgroup_size_control
        && (required_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
        && min_subgroup_size > 0
        && min_subgroup_size <= 32
        && max_subgroup_size >= 32
        && max_compute_workgroup_subgroups >= 8
}

/// Returns `true` when compute pipelines are guaranteed to execute with `gl_SubgroupSize == 32`
/// (either explicitly pinned via `subgroupSizeControl` or fixed-width `[32..=32]` hardware).
#[inline]
pub(crate) fn has_guaranteed_vulkan_subgroup_32(
    subgroup_size: u32,
    pin_subgroup_32: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
) -> bool {
    pin_subgroup_32
        || (subgroup_size == 32 && min_subgroup_size == 32 && max_subgroup_size == 32)
}

pub struct VulkanContext {
    pub(super) _lib: VulkanLib,
    pub instance: VkInstance,
    pub inst_fns: InstanceFns,
    pub pdev: VkPhysicalDevice,
    pub device: VkDevice,
    pub fns: DeviceFns,
    pub compute_queue: Arc<Mutex<VkQueue>>,
    pub transfer_queue: Arc<Mutex<VkQueue>>,
    pub compute_qf: u32,
    pub transfer_qf: u32,
    pub shared_qfs: Vec<u32>,
    pub mem_props: VkPhysicalDeviceMemoryProperties,
    pub device_info: GpuDeviceInfo,
    pub timestamp_period_ns: f32,
    pub timestamp_valid_bits: u32,
    pub pipelines: ComputePipelines,
    pub(crate) pin_subgroup_32: bool,
    pub(crate) require_full_subgroups: bool,
    pub(crate) guaranteed_subgroup_32: bool,
    pub nvml: Option<NvmlMonitor>,
    pub driver_ctx_vram_bytes: u64,
    pub(super) isa_stats_cache: OnceLock<Result<Vec<PipelineIsaStats>, String>>,
    pub(super) clock_pipelines: OnceLock<Result<ClockComputePipelines, String>>,
}

// SAFETY: `VulkanContext` wraps thread-safe global Vulkan/NVML handles and serializes
// `VkQueue` submissions via `Arc<Mutex<VkQueue>>` (sharing one `Arc` when `compute_qf == transfer_qf`).
unsafe impl Send for VulkanContext {}
// SAFETY: Queue submissions and mutable state are internally synchronized via `Mutex`/`OnceLock`.
unsafe impl Sync for VulkanContext {}

impl VulkanContext {
    /// Submits command buffers to `compute_queue` while holding its `Mutex` strictly across `vkQueueSubmit`.
    ///
    /// # Safety
    /// Caller must supply valid Vulkan `VkSubmitInfo` and `VkFence` handles compatible with `self.device`.
    #[inline]
    pub unsafe fn submit_compute_queue(
        &self,
        submit_count: u32,
        submits: *const VkSubmitInfo,
        fence: VkFence,
    ) -> VkResult {
        let q = self
            .compute_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: `compute_queue` mutex enforces Vulkan host-sync rules; `submits` and `fence` are valid per caller contract.
        unsafe { (self.fns.queue_submit)(*q, submit_count, submits, fence) }
    }

    /// Waits for all queues on `self.device` to become idle while locking `compute_queue`
    /// and (if distinct) `transfer_queue` in canonical order so concurrent `Arc<VulkanContext>`
    /// submissions obey Vulkan host-synchronization rules.
    ///
    /// # Safety
    /// `self.device` must be a valid initialized Vulkan device handle.
    #[inline]
    pub unsafe fn device_wait_idle(&self) -> VkResult {
        let _cq = self
            .compute_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _tq = if !Arc::ptr_eq(&self.compute_queue, &self.transfer_queue) {
            Some(
                self.transfer_queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            )
        } else {
            None
        };
        // SAFETY: All device queues are locked in canonical order and `self.device` is valid per caller contract.
        unsafe { (self.fns.device_wait_idle)(self.device) }
    }
}

pub(super) static VULKAN_CTX_REGISTRY: Mutex<Option<HashMap<String, Arc<VulkanContext>>>> = Mutex::new(None);

pub(super) fn vulkan_selector_cache_key(selector: &crate::types::GpuDeviceSelector) -> String {
    match selector {
        crate::types::GpuDeviceSelector::Auto => {
            if crate::geru_env::parse_cuda_visible_devices().is_some() {
                if let Some(u) = probe_cuda_device_uuid_by_ordinal(0) {
                    return format!("auto-uuid:{}", crate::types::format_gpu_uuid(&u));
                }
            }
            "auto".to_string()
        }
        crate::types::GpuDeviceSelector::Ordinal(i) => format!("ord:{}", i),
        crate::types::GpuDeviceSelector::Uuid(u) => {
            format!("uuid:{}", crate::types::format_gpu_uuid(u))
        }
        crate::types::GpuDeviceSelector::UuidPrefix(p) => format!("pref:{}", p),
    }
}

pub(super) struct VulkanCandidate {
    pub(super) pdev: VkPhysicalDevice,
    pub(super) score: i32,
    pub(super) info: GpuDeviceInfo,
    pub(super) timestamp_period_ns: f32,
    pub(super) timestamp_valid_bits: u32,
    pub(super) mem_props: VkPhysicalDeviceMemoryProperties,
    pub(super) has_mem_budget_ext: bool,
    pub(super) supports_pipe_exec_props: bool,
    pub(super) has_shader_clock_ext: bool,
    pub(super) supports_shader_clock: bool,
    pub(super) supports_buffer_int64_atomics: bool,
    pub(super) supports_subgroup_ext_types: bool,
    pub(super) supports_full_subgroups: bool,
    pub(super) supports_synchronization2: bool,
    pub(super) supports_required_subgroup_32: bool,
    pub(super) min_subgroup_size: u32,
    pub(super) max_subgroup_size: u32,
}

impl VulkanContext {
    pub fn global() -> Result<Arc<VulkanContext>, String> {
        let sel = crate::geru_env::gpu_device_spec()
            .as_deref()
            .map(crate::types::GpuDeviceSelector::parse)
            .transpose()?
            .unwrap_or(crate::types::GpuDeviceSelector::Auto);
        Self::for_selector(&sel)
    }

    pub fn probe_available(selector: &crate::types::GpuDeviceSelector) -> bool {
        let key = vulkan_selector_cache_key(selector);
        {
            let guard = VULKAN_CTX_REGISTRY
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(map) = guard.as_ref() {
                if map.contains_key(&key) {
                    return true;
                }
                if map.values().any(|ctx| {
                    ctx.device_info
                        .device_uuid
                        .is_some_and(|u| selector.matches_uuid(&u))
                }) {
                    return true;
                }
            }
        }
        // SAFETY: Probe instance is temporary, never executes GPU work, and is destroyed before `_lib` drops.
        unsafe {
            let Ok((_lib, instance, inst_fns)) = Self::create_probe_instance() else {
                return false;
            };
            let ok = Self::select_candidate(&inst_fns, instance, selector).is_ok();
            (inst_fns.destroy_instance)(instance, ptr::null());
            ok
        }
    }

    pub fn for_selector(selector: &crate::types::GpuDeviceSelector) -> Result<Arc<VulkanContext>, String> {
        let key = vulkan_selector_cache_key(selector);
        {
            let guard = VULKAN_CTX_REGISTRY
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(map) = guard.as_ref() {
                if let Some(ctx) = map.get(&key) {
                    return Ok(Arc::clone(ctx));
                }
                for ctx in map.values() {
                    if let Some(uuid) = ctx.device_info.device_uuid {
                        if selector.matches_uuid(&uuid) {
                            return Ok(Arc::clone(ctx));
                        }
                    }
                }
            }
        }

        let created = Arc::new(Self::create_for_selector(selector)?);
        let mut guard = VULKAN_CTX_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        let ctx = Arc::clone(map.entry(key).or_insert_with(|| Arc::clone(&created)));
        Ok(ctx)
    }

    /// Returns summed `driver_ctx_vram_bytes` across unique cached Vulkan contexts without initializing any context.
    pub fn cached_driver_ctx_vram_bytes() -> u64 {
        let guard = VULKAN_CTX_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_ref() else {
            return 0;
        };
        let mut seen: Vec<*const VulkanContext> = Vec::new();
        let mut sum = 0u64;
        for ctx in map.values() {
            let ptr = Arc::as_ptr(ctx);
            if !seen.contains(&ptr) {
                seen.push(ptr);
                sum = sum.saturating_add(ctx.driver_ctx_vram_bytes);
            }
        }
        sum
    }

    /// Runs on-demand `VK_KHR_pipeline_executable_properties` inspection using temporary
    /// capture-flagged pipelines (never touching runtime pipelines) and caches the result.
    pub fn inspect_pipeline_isa(&self) -> Result<&[PipelineIsaStats], String> {
        let res = self.isa_stats_cache.get_or_init(|| {
            if !self.device_info.has_pipeline_executable_properties {
                return Err(
                    "VK_KHR_pipeline_executable_properties not supported by physical device/driver"
                        .to_string(),
                );
            }
            // SAFETY: Valid live device, device functions, and pipeline layout.
            unsafe {
                self.pipelines.inspect_executable_isa(
                    self.device,
                    &self.fns,
                    self.device_info.has_coopmat,
                    self.device_info.int8_imma_supported,
                    !self.pipelines.rmsnorm_quant_q8_1_h2p.is_null(),
                    self.pin_subgroup_32,
                    self.require_full_subgroups,
                )
            }
        });
        match res {
            Ok(v) => Ok(v.as_slice()),
            Err(e) => Err(e.clone()),
        }
    }

    /// Lazily compiles and caches the opt-in `VK_KHR_shader_clock` instrumented CoopMat pipelines.
    /// Normal inference passes never call this and pay zero shader/dispatch overhead.
    pub fn clock_pipelines(&self) -> Result<&ClockComputePipelines, String> {
        let res = self.clock_pipelines.get_or_init(|| {
            if !self.device_info.has_coopmat || !self.guaranteed_subgroup_32 {
                return Err(
                    "CoopMat not active on GPU (requires guaranteed subgroupSize=32); VK_KHR_shader_clock targets CoopMat kernels".to_string(),
                );
            }
            if !self.device_info.has_shader_clock {
                return Err(
                    "VK_KHR_shader_clock (shaderSubgroupClock) not supported by GPU/driver".to_string(),
                );
            }
            if !self.device_info.has_shader_buffer_int64_atomics {
                return Err(
                    "Vulkan 1.2 shaderBufferInt64Atomics not supported by GPU/driver".to_string(),
                );
            }
            // SAFETY: Valid live device, device functions, and base pipeline layout/cache.
            unsafe {
                ClockComputePipelines::new(
                    self.device,
                    &self.fns,
                    &self.pipelines,
                    self.device_info.has_coopmat && self.device_info.int8_imma_supported,
                    self.pin_subgroup_32,
                    self.require_full_subgroups,
                )
            }
        });
        match res {
            Ok(p) => Ok(p),
            Err(e) => Err(e.clone()),
        }
    }

    /// Loads the Vulkan loader and creates a minimal headless probe `VkInstance`.
    ///
    /// # Safety
    ///
    /// The caller must destroy the returned `VkInstance` via `InstanceFns::destroy_instance` before dropping `VulkanLib`.
    pub(super) unsafe fn create_probe_instance() -> Result<(VulkanLib, VkInstance, InstanceFns), String> {
        // SAFETY: Zero-extension `VkInstanceCreateInfo` uses valid stack structs and static C literals; instance is destroyed on error.
        unsafe {
            let lib = VulkanLib::load()?;
            let create_instance: PfnVkCreateInstance =
                lib.load_inst_fn(ptr::null_mut(), b"vkCreateInstance\0")?;

            let app_name = b"GERu\0";
            let app_info = VkApplicationInfo {
                sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                pNext: ptr::null(),
                pApplicationName: app_name.as_ptr() as *const c_char,
                applicationVersion: 1,
                pEngineName: app_name.as_ptr() as *const c_char,
                engineVersion: 1,
                apiVersion: VK_API_VERSION_1_3,
            };
            // Explicitly pass zero layers and zero instance extensions so implicit overlay/validation
            // layers are never requested and stdout/stderr remain clean.
            let inst_ci = VkInstanceCreateInfo {
                sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                pApplicationInfo: &app_info,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: ptr::null(),
            };
            let mut instance: VkInstance = ptr::null_mut();
            vk_check(create_instance(&inst_ci, ptr::null(), &mut instance), "vkCreateInstance")?;

            let inst_fns = match InstanceFns::load(&lib, instance) {
                Ok(fns) => fns,
                Err(e) => {
                    if let Ok(destroy) =
                        lib.load_inst_fn::<PfnVkDestroyInstance>(instance, b"vkDestroyInstance\0")
                    {
                        destroy(instance, ptr::null());
                    }
                    return Err(e);
                }
            };
            Ok((lib, instance, inst_fns))
        }
    }

    /// Enumerates physical devices on `instance` and scores candidates matching `selector`.
    ///
    /// # Safety
    ///
    /// `instance` and `inst_fns` must be valid, matching handles returned from instance creation.
    pub(super) unsafe fn select_candidate(
        inst_fns: &InstanceFns,
        instance: VkInstance,
        selector: &crate::types::GpuDeviceSelector,
    ) -> Result<VulkanCandidate, String> {
        // SAFETY: `inst_fns` and `instance` are valid per caller contract; query buffers match Vulkan out-parameter sizes.
        unsafe {
        let mut dev_count = 0u32;
        vk_check(
            (inst_fns.enumerate_physical_devices)(instance, &mut dev_count, ptr::null_mut()),
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if dev_count == 0 {
            return Err("No Vulkan physical devices found".to_string());
        }
        let mut pdevs = vec![ptr::null_mut(); dev_count as usize];
        let enum_res =
            (inst_fns.enumerate_physical_devices)(instance, &mut dev_count, pdevs.as_mut_ptr());
        if enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE {
            vk_check(enum_res, "vkEnumeratePhysicalDevices(list)")?;
        }
        let valid_devs = (dev_count as usize).min(pdevs.len());

        let mut candidates: Vec<VulkanCandidate> = Vec::new();
        let mut skipped_subgroup: Vec<(String, u32)> = Vec::new();
        let mut skipped_subgroup_ops: Vec<(String, VkFlags, VkFlags)> = Vec::new();

        for &pdev in &pdevs[..valid_devs] {
            if pdev.is_null() {
                continue;
            }
            let mut v11_props = VkPhysicalDeviceVulkan11Properties::default();
            let mut props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: (&mut v11_props as *mut VkPhysicalDeviceVulkan11Properties) as *mut _,
                properties: VkPhysicalDevicePropertiesRaw::default(),
            };
            (inst_fns.get_physical_device_properties2)(pdev, &mut props2);

            if props2.properties.apiVersion < VK_API_VERSION_1_3 {
                continue;
            }
            if !is_supported_vulkan_subgroup_size(v11_props.subgroupSize) {
                let safe_name =
                    geru_format::sanitize_for_terminal(&props2.properties.device_name_string());
                eprintln!(
                    "[GERU-GPU] Skipping Vulkan device '{}' (unsupported subgroupSize={}, expected power-of-two in 8..=128)",
                    safe_name,
                    v11_props.subgroupSize
                );
                skipped_subgroup.push((safe_name, v11_props.subgroupSize));
                continue;
            }
            if !has_required_vulkan_subgroup_ops(
                v11_props.subgroupSupportedStages,
                v11_props.subgroupSupportedOperations,
            ) {
                let safe_name =
                    geru_format::sanitize_for_terminal(&props2.properties.device_name_string());
                eprintln!(
                    "[GERU-GPU] Skipping Vulkan device '{}' (missing required compute subgroup BASIC|ARITHMETIC|SHUFFLE support: stages=0x{:x}, ops=0x{:x})",
                    safe_name,
                    v11_props.subgroupSupportedStages,
                    v11_props.subgroupSupportedOperations
                );
                skipped_subgroup_ops.push((
                    safe_name,
                    v11_props.subgroupSupportedStages,
                    v11_props.subgroupSupportedOperations,
                ));
                continue;
            }

            let mut ssc_props = VkPhysicalDeviceSubgroupSizeControlProperties::default();
            let mut ssc_props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: (&mut ssc_props as *mut VkPhysicalDeviceSubgroupSizeControlProperties)
                    as *mut _,
                properties: VkPhysicalDevicePropertiesRaw::default(),
            };
            (inst_fns.get_physical_device_properties2)(pdev, &mut ssc_props2);

            // Query VkPhysicalDeviceIDProperties separately per Vulkan spec (V11Properties and
            // IDProperties cannot share one pNext chain).
            let mut id_props = VkPhysicalDeviceIDProperties::default();
            let mut id_props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: (&mut id_props as *mut VkPhysicalDeviceIDProperties) as *mut _,
                properties: VkPhysicalDevicePropertiesRaw::default(),
            };
            (inst_fns.get_physical_device_properties2)(pdev, &mut id_props2);
            let raw_uuid = if id_props.deviceUUID != [0u8; 16] {
                id_props.deviceUUID
            } else {
                v11_props.deviceUUID
            };
            let device_uuid = if raw_uuid != [0u8; 16] {
                Some(raw_uuid)
            } else {
                None
            };
            let adapter_luid = if id_props.deviceLUIDValid != 0 {
                let b = id_props.deviceLUID;
                Some((
                    u32::from_le_bytes(b[0..4].try_into().unwrap()),
                    i32::from_le_bytes(b[4..8].try_into().unwrap()),
                ))
            } else {
                None
            };

            // Enumerate device extensions
            let mut ext_count = 0u32;
            let _ = (inst_fns.enumerate_device_extension_properties)(
                pdev,
                ptr::null(),
                &mut ext_count,
                ptr::null_mut(),
            );
            let mut exts = vec![VkExtensionProperties::default(); ext_count as usize];
            let valid_exts = if ext_count > 0 {
                let ext_res = (inst_fns.enumerate_device_extension_properties)(
                    pdev,
                    ptr::null(),
                    &mut ext_count,
                    exts.as_mut_ptr(),
                );
                if ext_res == VK_SUCCESS || ext_res == VK_INCOMPLETE {
                    (ext_count as usize).min(exts.len())
                } else {
                    0
                }
            } else {
                0
            };
            let has_ext = |target: &str| -> bool {
                exts[..valid_exts].iter().any(|e| {
                    let bytes = std::slice::from_raw_parts(
                        e.extensionName.as_ptr() as *const u8,
                        e.extensionName.len(),
                    );
                    CStr::from_bytes_until_nul(bytes)
                        .ok()
                        .and_then(|cs| cs.to_str().ok())
                        .is_some_and(|s| s == target)
                })
            };
            let has_coopmat_ext = has_ext("VK_KHR_cooperative_matrix");
            let has_mem_budget_ext = has_ext("VK_EXT_memory_budget");
            let has_pipe_exec_ext = has_ext("VK_KHR_pipeline_executable_properties");
            let has_shader_clock_ext = has_ext("VK_KHR_shader_clock");

            // Query features (Vulkan 1.1 + 1.2 + 1.3 + optional KHR extensions)
            let mut clock_feat = VkPhysicalDeviceShaderClockFeaturesKHR::default();
            let mut pipe_exec_feat =
                VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
            let mut coop_feat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut v13_feat = VkPhysicalDeviceVulkan13Features::default();
            let mut v12_feat = VkPhysicalDeviceVulkan12Features::default();
            let mut v11_feat = VkPhysicalDeviceVulkan11Features {
                pNext: (&mut v12_feat as *mut VkPhysicalDeviceVulkan12Features) as *mut _,
                ..Default::default()
            };
            v12_feat.pNext = (&mut v13_feat as *mut VkPhysicalDeviceVulkan13Features) as *mut _;
            let mut v13_next: *mut std::ffi::c_void = ptr::null_mut();
            if has_shader_clock_ext {
                clock_feat.pNext = v13_next;
                v13_next = (&mut clock_feat
                    as *mut VkPhysicalDeviceShaderClockFeaturesKHR)
                    as *mut _;
            }
            if has_pipe_exec_ext {
                pipe_exec_feat.pNext = v13_next;
                v13_next = (&mut pipe_exec_feat
                    as *mut VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR)
                    as *mut _;
            }
            if has_coopmat_ext {
                coop_feat.pNext = v13_next;
                v13_next =
                    (&mut coop_feat as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                        as *mut _;
            }
            v13_feat.pNext = v13_next;
            let mut feat2 = VkPhysicalDeviceFeatures2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                pNext: (&mut v11_feat as *mut VkPhysicalDeviceVulkan11Features) as *mut _,
                features: VkPhysicalDeviceFeatures::default(),
            };
            (inst_fns.get_physical_device_features2)(pdev, &mut feat2);

            let required_ok = feat2.features.shader_int64()
                && feat2.features.shader_int16()
                && v12_feat.shaderInt8 != 0
                && v12_feat.shaderFloat16 != 0
                && v12_feat.scalarBlockLayout != 0
                && v12_feat.storageBuffer8BitAccess != 0
                && v12_feat.timelineSemaphore != 0
                && v12_feat.bufferDeviceAddress != 0
                && v13_feat.shaderIntegerDotProduct != 0;
            if !required_ok {
                continue;
            }

            let has_vulkan_memory_model =
                v12_feat.vulkanMemoryModel != 0 && v12_feat.vulkanMemoryModelDeviceScope != 0;
            let has_16bit_storage = v11_feat.storageBuffer16BitAccess != 0;
            let supports_coopmat_feature =
                has_coopmat_ext && coop_feat.cooperativeMatrix != 0 && has_vulkan_memory_model;
            let supports_pipe_exec_props =
                has_pipe_exec_ext && pipe_exec_feat.pipelineExecutableInfo != 0;
            let supports_shader_clock =
                has_shader_clock_ext && clock_feat.shaderSubgroupClock != 0;
            let supports_buffer_int64_atomics = v12_feat.shaderBufferInt64Atomics != 0;

            let mut has_coopmat_f16_16x16x16 = false;
            let mut has_coopmat_i8_16x16x32 = false;
            if supports_coopmat_feature {
                if let Some(get_cm_props) =
                    inst_fns.get_physical_device_cooperative_matrix_properties_khr
                {
                    let mut cm_count = 0u32;
                    let rc = get_cm_props(pdev, &mut cm_count, ptr::null_mut());
                    if (rc == VK_SUCCESS || rc == VK_INCOMPLETE) && cm_count > 0 {
                        let mut cm_props =
                            vec![VkCooperativeMatrixPropertiesKHR::default(); cm_count as usize];
                        let cm_res = get_cm_props(pdev, &mut cm_count, cm_props.as_mut_ptr());
                        if cm_res == VK_SUCCESS || cm_res == VK_INCOMPLETE
                        {
                            for p in &cm_props[..(cm_count as usize).min(cm_props.len())] {
                                if crate::geru_env::gpu_profile_isa() {
                                    eprintln!(
                                        "[GERU-GPU] CoopMat shape: {}x{}x{} A={} B={} C={} R={} scope={} sat={}",
                                        p.MSize,
                                        p.NSize,
                                        p.KSize,
                                        p.AType,
                                        p.BType,
                                        p.CType,
                                        p.ResultType,
                                        p.scope,
                                        p.saturatingAccumulation
                                    );
                                }
                                if p.scope == VK_SCOPE_SUBGROUP_KHR
                                    && p.MSize == 16
                                    && p.NSize == 16
                                {
                                    if p.KSize == 16
                                        && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                        && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                        && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
                                        && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                                    {
                                        has_coopmat_f16_16x16x16 = true;
                                    }
                                    if p.KSize == 32
                                        && p.AType == VK_COMPONENT_TYPE_SINT8_KHR
                                        && p.BType == VK_COMPONENT_TYPE_SINT8_KHR
                                        && p.CType == VK_COMPONENT_TYPE_SINT32_KHR
                                        && p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR
                                    {
                                        has_coopmat_i8_16x16x32 = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Select compute and transfer queue families
            let mut qf_count = 0u32;
            (inst_fns.get_physical_device_queue_family_properties)(
                pdev,
                &mut qf_count,
                ptr::null_mut(),
            );
            let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
            if qf_count > 0 {
                (inst_fns.get_physical_device_queue_family_properties)(
                    pdev,
                    &mut qf_count,
                    qfs.as_mut_ptr(),
                );
            }
            let valid_qfs = (qf_count as usize).min(qfs.len());
            let qfs = &qfs[..valid_qfs];

            // Prefer dedicated compute (COMPUTE without GRAPHICS), fallback to any COMPUTE
            let compute_qf = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    q.queueCount > 0
                        && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0
                        && (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0
                })
                .or_else(|| {
                    qfs.iter()
                        .enumerate()
                        .find(|(_, q)| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
                })
                .map(|(i, _)| i as u32);

            let Some(cqf) = compute_qf else {
                continue;
            };

            // Prefer dedicated PCIe DMA transfer queue (TRANSFER without COMPUTE|GRAPHICS)
            let transfer_qf = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    q.queueCount > 0
                        && (q.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0
                        && (q.queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == 0
                })
                .map(|(i, _)| i as u32)
                .unwrap_or(cqf);

            let mut mp2 = VkPhysicalDeviceMemoryProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                pNext: ptr::null_mut(),
                memoryProperties: VkPhysicalDeviceMemoryProperties::default(),
            };
            (inst_fns.get_physical_device_memory_properties2)(pdev, &mut mp2);

            let (total_vram, used_vram, budget_free) =
                query_vram_usage(inst_fns, pdev, &mp2.memoryProperties, has_mem_budget_ext, None);
            let free_vram = if budget_free > 0 {
                budget_free
            } else {
                total_vram.saturating_sub(used_vram)
            };

            let dev_type = props2.properties.deviceType;
            let type_score = match dev_type {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 10_000,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 1_000,
                _ => 100,
            };
            let vram_gib = (total_vram / (1024 * 1024 * 1024)) as i32;
            let score = type_score + vram_gib;

            let (
                sm_count,
                cc_major,
                cc_minor,
                sm_clock_khz,
                mem_clock_khz,
                mem_bus_width_bits,
            ) = if props2.properties.vendorID == 0x10DE {
                probe_nvidia_cuda_hw_specs(device_uuid)
            } else {
                (0, 0, 0, 0, 0, 0)
            };

            let supports_required_subgroup_32 = supports_required_vulkan_subgroup_size_32(
                v13_feat.subgroupSizeControl != 0,
                ssc_props.minSubgroupSize,
                ssc_props.maxSubgroupSize,
                ssc_props.maxComputeWorkgroupSubgroups,
                ssc_props.requiredSubgroupSizeStages,
            );
            let coopmat_usable = supports_coopmat_feature
                && has_coopmat_f16_16x16x16
                && has_guaranteed_vulkan_subgroup_32(
                    v11_props.subgroupSize,
                    v11_props.subgroupSize == 32 && supports_required_subgroup_32,
                    ssc_props.minSubgroupSize,
                    ssc_props.maxSubgroupSize,
                );
            let info = GpuDeviceInfo {
                name: props2.properties.device_name_string(),
                vendor_id: props2.properties.vendorID,
                device_id: props2.properties.deviceID,
                driver_version: props2.properties.driverVersion,
                api_version: props2.properties.apiVersion,
                total_vram_bytes: total_vram,
                free_vram_bytes: free_vram,
                has_dp4a: v13_feat.shaderIntegerDotProduct != 0,
                has_coopmat: coopmat_usable,
                has_coopmat_f16_16x16x16,
                has_coopmat_i8_16x16x32,
                int8_imma_supported: coopmat_usable && has_coopmat_i8_16x16x32,
                has_vulkan_memory_model,
                has_16bit_storage,
                has_bda: v12_feat.bufferDeviceAddress != 0,
                has_pipeline_executable_properties: supports_pipe_exec_props,
                has_mem_budget_ext,
                has_shader_clock: supports_shader_clock,
                has_shader_buffer_int64_atomics: supports_buffer_int64_atomics,
                subgroup_size: v11_props.subgroupSize,
                max_shared_mem_bytes: props2.properties.max_compute_shared_memory_size(),
                compute_qf: cqf,
                transfer_qf,
                sm_count,
                cc_major,
                cc_minor,
                sm_clock_khz,
                mem_clock_khz,
                mem_bus_width_bits,
                device_uuid,
                adapter_luid,
            };

            candidates.push(VulkanCandidate {
                pdev,
                score,
                info,
                timestamp_period_ns: props2.properties.timestamp_period_ns(),
                timestamp_valid_bits: qfs.get(cqf as usize).map_or(64, |q| q.timestampValidBits),
                mem_props: mp2.memoryProperties,
                has_mem_budget_ext,
                supports_pipe_exec_props,
                has_shader_clock_ext,
                supports_shader_clock,
                supports_buffer_int64_atomics,
                supports_subgroup_ext_types: v12_feat.shaderSubgroupExtendedTypes != 0,
                supports_full_subgroups: v13_feat.computeFullSubgroups != 0,
                supports_synchronization2: v13_feat.synchronization2 != 0,
                supports_required_subgroup_32,
                min_subgroup_size: ssc_props.minSubgroupSize,
                max_subgroup_size: ssc_props.maxSubgroupSize,
            });
        }

        if candidates.is_empty() {
            let mut msg = "No Vulkan 1.3+ GPU with DP4A (shaderIntegerDotProduct), bufferDeviceAddress, float16, int8, int64, and timelineSemaphore found".to_string();
            if !skipped_subgroup.is_empty() {
                let skipped_desc: Vec<String> = skipped_subgroup
                    .iter()
                    .map(|(n, sz)| format!("'{}' (subgroupSize={})", n, sz))
                    .collect();
                msg.push_str(&format!(
                    "; skipped devices with unsupported subgroupSize (expected power-of-two in 8..=128): {}",
                    skipped_desc.join(", ")
                ));
            }
            if !skipped_subgroup_ops.is_empty() {
                let skipped_desc: Vec<String> = skipped_subgroup_ops
                    .iter()
                    .map(|(n, st, op)| format!("'{}' (stages=0x{:x}, ops=0x{:x})", n, st, op))
                    .collect();
                msg.push_str(&format!(
                    "; skipped devices missing compute subgroup BASIC|ARITHMETIC|SHUFFLE: {}",
                    skipped_desc.join(", ")
                ));
            }
            return Err(msg);
        }
        candidates.sort_by_key(|c| std::cmp::Reverse(c.score));

        let chosen_idx = match selector {
            crate::types::GpuDeviceSelector::Auto => {
                let cuda_vis_uuid = if crate::geru_env::parse_cuda_visible_devices().is_some() {
                    probe_cuda_device_uuid_by_ordinal(0)
                } else {
                    None
                };
                cuda_vis_uuid
                    .and_then(|u| {
                        candidates
                            .iter()
                            .position(|c| c.info.device_uuid == Some(u))
                    })
                    .unwrap_or(0)
            }
            crate::types::GpuDeviceSelector::Ordinal(idx) => {
                let cuda_uuid_match = probe_cuda_device_uuid_by_ordinal(*idx).and_then(|u| {
                    candidates
                        .iter()
                        .position(|c| c.info.device_uuid == Some(u))
                });
                if let Some(pos) = cuda_uuid_match {
                    pos
                } else if *idx < candidates.len() {
                    *idx
                } else {
                    return Err(format!(
                        "Requested Vulkan GPU ordinal {} out of range ({} Vulkan 1.3+ candidate(s) available)",
                        idx,
                        candidates.len()
                    ));
                }
            }
            crate::types::GpuDeviceSelector::Uuid(_)
            | crate::types::GpuDeviceSelector::UuidPrefix(_) => {
                if let Some(pos) = candidates.iter().position(|c| {
                    c.info
                        .device_uuid
                        .is_some_and(|u| selector.matches_uuid(&u))
                }) {
                    pos
                } else {
                    let avail: Vec<String> = candidates
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            format!(
                                "#{} : '{}'",
                                i,
                                geru_format::sanitize_for_terminal(&c.info.name)
                            )
                        })
                        .collect();
                    return Err(format!(
                        "Requested GPU UUID selector did not match any Vulkan device (available: {})",
                        avail.join(", ")
                    ));
                }
            }
        };
        Ok(candidates.swap_remove(chosen_idx))
        }
    }

    pub(super) fn create_for_selector(selector: &crate::types::GpuDeviceSelector) -> Result<Self, String> {
        // SAFETY: Dynamic OS library lookup + strictly core Vulkan 1.3 instance/device creation.
        unsafe {
            let (lib, instance, inst_fns) = Self::create_probe_instance()?;
            let cand = match Self::select_candidate(&inst_fns, instance, selector) {
                Ok(c) => c,
                Err(e) => {
                    (inst_fns.destroy_instance)(instance, ptr::null());
                    return Err(e);
                }
            };

            let prio = [1.0f32];
            let mut q_infos = vec![VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: cand.info.compute_qf,
                queueCount: 1,
                pQueuePriorities: prio.as_ptr(),
            }];
            let mut shared_qfs = vec![cand.info.compute_qf];
            if cand.info.transfer_qf != cand.info.compute_qf {
                q_infos.push(VkDeviceQueueCreateInfo {
                    sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    queueFamilyIndex: cand.info.transfer_qf,
                    queueCount: 1,
                    pQueuePriorities: prio.as_ptr(),
                });
                shared_qfs.push(cand.info.transfer_qf);
            }

            let mut en_core = VkPhysicalDeviceFeatures::default();
            en_core.set_shader_int64(true);
            en_core.set_shader_int16(true);

            let enable_coopmat = cand.info.has_coopmat;
            let enable_imma = enable_coopmat && cand.info.int8_imma_supported;

            let mut en_coop = VkPhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            if enable_coopmat {
                en_coop.cooperativeMatrix = VK_TRUE;
            }

            let mut en_pipe_exec =
                VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
            if cand.supports_pipe_exec_props {
                en_pipe_exec.pipelineExecutableInfo = VK_TRUE;
            }

            let mut en_clock = VkPhysicalDeviceShaderClockFeaturesKHR::default();
            let enable_shader_clock = cand.has_shader_clock_ext && cand.supports_shader_clock;
            if enable_shader_clock {
                en_clock.shaderSubgroupClock = VK_TRUE;
            }

            let pin_subgroup_32 =
                cand.info.subgroup_size == 32 && cand.supports_required_subgroup_32;
            let require_full_subgroups = pin_subgroup_32 && cand.supports_full_subgroups;
            let guaranteed_subgroup_32 = has_guaranteed_vulkan_subgroup_32(
                cand.info.subgroup_size,
                pin_subgroup_32,
                cand.min_subgroup_size,
                cand.max_subgroup_size,
            );

            let mut en_v13 = VkPhysicalDeviceVulkan13Features {
                shaderIntegerDotProduct: VK_TRUE,
                ..Default::default()
            };
            if cand.supports_synchronization2 {
                en_v13.synchronization2 = VK_TRUE;
            }
            if pin_subgroup_32 {
                en_v13.subgroupSizeControl = VK_TRUE;
            }
            if require_full_subgroups {
                en_v13.computeFullSubgroups = VK_TRUE;
            }
            let mut en_v13_next: *mut std::ffi::c_void = ptr::null_mut();
            if enable_shader_clock {
                en_clock.pNext = en_v13_next;
                en_v13_next =
                    (&mut en_clock as *mut VkPhysicalDeviceShaderClockFeaturesKHR) as *mut _;
            }
            if cand.supports_pipe_exec_props {
                en_pipe_exec.pNext = en_v13_next;
                en_v13_next = (&mut en_pipe_exec
                    as *mut VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR)
                    as *mut _;
            }
            if enable_coopmat {
                en_coop.pNext = en_v13_next;
                en_v13_next =
                    (&mut en_coop as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR) as *mut _;
            }
            en_v13.pNext = en_v13_next;

            let mut en_v12 = VkPhysicalDeviceVulkan12Features {
                pNext: (&mut en_v13 as *mut VkPhysicalDeviceVulkan13Features) as *mut _,
                storageBuffer8BitAccess: VK_TRUE,
                shaderFloat16: VK_TRUE,
                shaderInt8: VK_TRUE,
                scalarBlockLayout: VK_TRUE,
                timelineSemaphore: VK_TRUE,
                bufferDeviceAddress: VK_TRUE,
                ..Default::default()
            };
            if cand.supports_buffer_int64_atomics {
                en_v12.shaderBufferInt64Atomics = VK_TRUE;
            }
            if cand.supports_subgroup_ext_types {
                en_v12.shaderSubgroupExtendedTypes = VK_TRUE;
            }
            if enable_coopmat {
                en_v12.vulkanMemoryModel = VK_TRUE;
                en_v12.vulkanMemoryModelDeviceScope = VK_TRUE;
            }

            let mut en_v11 = VkPhysicalDeviceVulkan11Features {
                pNext: (&mut en_v12 as *mut VkPhysicalDeviceVulkan12Features) as *mut _,
                ..Default::default()
            };
            if cand.info.has_16bit_storage {
                en_v11.storageBuffer16BitAccess = VK_TRUE;
            }

            let ext_mem_budget = b"VK_EXT_memory_budget\0";
            let ext_coopmat = b"VK_KHR_cooperative_matrix\0";
            let ext_pipe_exec = b"VK_KHR_pipeline_executable_properties\0";
            let ext_shader_clock = b"VK_KHR_shader_clock\0";
            let mut dev_exts: Vec<*const c_char> = Vec::new();
            if cand.has_mem_budget_ext {
                dev_exts.push(ext_mem_budget.as_ptr() as *const c_char);
            }
            if enable_coopmat {
                dev_exts.push(ext_coopmat.as_ptr() as *const c_char);
            }
            if cand.supports_pipe_exec_props {
                dev_exts.push(ext_pipe_exec.as_ptr() as *const c_char);
            }
            if enable_shader_clock {
                dev_exts.push(ext_shader_clock.as_ptr() as *const c_char);
            }

            let dev_ci = VkDeviceCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: (&en_v11 as *const VkPhysicalDeviceVulkan11Features) as *const _,
                flags: 0,
                queueCreateInfoCount: q_infos.len() as u32,
                pQueueCreateInfos: q_infos.as_ptr(),
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: dev_exts.len() as u32,
                ppEnabledExtensionNames: if dev_exts.is_empty() {
                    ptr::null()
                } else {
                    dev_exts.as_ptr()
                },
                pEnabledFeatures: &en_core,
            };

            let nvml = NvmlMonitor::try_load_for_uuid(cand.info.device_uuid.as_ref());
            let mut ctx_vram_tracker =
                crate::telemetry::ProcessVramTracker::for_self_luid(cand.info.adapter_luid);
            let pre_ctx_proc_vram = ctx_vram_tracker.sample_bytes_with_nvml(nvml.as_ref());

            let mut device: VkDevice = ptr::null_mut();
            if let Err(e) = vk_check(
                (inst_fns.create_device)(cand.pdev, &dev_ci, ptr::null(), &mut device),
                "vkCreateDevice",
            ) {
                (inst_fns.destroy_instance)(instance, ptr::null());
                return Err(e);
            }

            let fns = match DeviceFns::load(inst_fns.get_device_proc_addr, device) {
                Ok(f) => f,
                Err(e) => {
                    let sym = (inst_fns.get_device_proc_addr)(
                        device,
                        c"vkDestroyDevice".as_ptr(),
                    );
                    if !sym.is_null() {
                        let destroy_device: PfnVkDestroyDevice = std::mem::transmute_copy(&sym);
                        destroy_device(device, ptr::null());
                    }
                    (inst_fns.destroy_instance)(instance, ptr::null());
                    return Err(e);
                }
            };

            let mut compute_queue_raw: VkQueue = ptr::null_mut();
            (fns.get_device_queue)(device, cand.info.compute_qf, 0, &mut compute_queue_raw);
            let compute_queue = Arc::new(Mutex::new(compute_queue_raw));
            let transfer_queue = if cand.info.transfer_qf == cand.info.compute_qf {
                Arc::clone(&compute_queue)
            } else {
                let mut transfer_queue_raw: VkQueue = ptr::null_mut();
                (fns.get_device_queue)(device, cand.info.transfer_qf, 0, &mut transfer_queue_raw);
                Arc::new(Mutex::new(transfer_queue_raw))
            };

            let enable_h2p = guaranteed_subgroup_32
                && cand.info.max_shared_mem_bytes >= super::pipelines::RMSNORM_H2P_SHARED_MEM_BYTES;
            let pipelines = match ComputePipelines::new(
                device,
                &fns,
                enable_coopmat,
                enable_imma,
                enable_h2p,
                pin_subgroup_32,
                require_full_subgroups,
            ) {
                Ok(p) => p,
                Err(e) => {
                    (fns.destroy_device)(device, ptr::null());
                    (inst_fns.destroy_instance)(instance, ptr::null());
                    return Err(e);
                }
            };

            let post_ctx_proc_vram = ctx_vram_tracker.sample_bytes_with_nvml(nvml.as_ref());
            const DEFAULT_VK_CTX_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;
            const MIN_VK_CTX_OVERHEAD_BYTES: u64 = 48 * 1024 * 1024;
            const MAX_VK_CTX_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
            let driver_ctx_vram_bytes = match (pre_ctx_proc_vram, post_ctx_proc_vram) {
                (Some(pre), Some(post)) if post > pre => (post - pre)
                    .clamp(MIN_VK_CTX_OVERHEAD_BYTES, MAX_VK_CTX_OVERHEAD_BYTES),
                (None, Some(post)) if post > 0 => {
                    post.clamp(MIN_VK_CTX_OVERHEAD_BYTES, MAX_VK_CTX_OVERHEAD_BYTES)
                }
                _ => DEFAULT_VK_CTX_OVERHEAD_BYTES,
            };

            let ctx = Self {
                _lib: lib,
                instance,
                inst_fns,
                pdev: cand.pdev,
                device,
                fns,
                compute_queue,
                transfer_queue,
                compute_qf: cand.info.compute_qf,
                transfer_qf: cand.info.transfer_qf,
                shared_qfs,
                mem_props: cand.mem_props,
                device_info: cand.info,
                timestamp_period_ns: cand.timestamp_period_ns,
                timestamp_valid_bits: cand.timestamp_valid_bits,
                pipelines,
                pin_subgroup_32,
                require_full_subgroups,
                guaranteed_subgroup_32,
                nvml,
                driver_ctx_vram_bytes,
                isa_stats_cache: OnceLock::new(),
                clock_pipelines: OnceLock::new(),
            };
            if crate::geru_env::gpu_profile_isa() {
                match ctx.inspect_pipeline_isa() {
                    Ok(stats) => {
                        if crate::geru_env::gpu_verbose() {
                            eprintln!(
                                "[GERU-GPU] VK_KHR_pipeline_executable_properties inspected {} pipeline executables",
                                stats.len()
                            );
                        }
                    }
                    Err(e) => {
                        if crate::geru_env::gpu_verbose() {
                            eprintln!("[GERU-GPU] ISA inspection unavailable: {}", e);
                        }
                    }
                }
            }
            Ok(ctx)
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // SAFETY: `VulkanContext` exclusively owns `device`, `pipelines`, optional `clock_pipelines`,
        // and `instance`; `_lib` remains alive until all fields drop after `Drop::drop` returns.
        unsafe {
            if !self.device.is_null() {
                let _ = self.device_wait_idle();
                if let Some(Ok(cp)) = self.clock_pipelines.get_mut() {
                    cp.destroy(self.device, &self.fns);
                }
                self.pipelines.destroy(self.device, &self.fns);
                (self.fns.destroy_device)(self.device, ptr::null());
                self.device = ptr::null_mut();
            }
            if !self.instance.is_null() {
                (self.inst_fns.destroy_instance)(self.instance, ptr::null());
                self.instance = ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::vk_sys::{
        VK_SHADER_STAGE_COMPUTE_BIT, VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
        VK_SUBGROUP_FEATURE_BASIC_BIT, VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
    };
    use super::{
        has_guaranteed_vulkan_subgroup_32, has_required_vulkan_subgroup_ops,
        is_supported_vulkan_subgroup_size, supports_required_vulkan_subgroup_size_32,
    };

    #[test]
    fn test_supported_vulkan_subgroup_sizes() {
        for valid in [8u32, 16, 32, 64, 128] {
            assert!(
                is_supported_vulkan_subgroup_size(valid),
                "expected subgroupSize={valid} to be supported"
            );
        }
        for invalid in [0u32, 1, 2, 4, 12, 24, 48, 96, 256] {
            assert!(
                !is_supported_vulkan_subgroup_size(invalid),
                "expected subgroupSize={invalid} to be rejected"
            );
        }
    }

    #[test]
    fn test_required_vulkan_subgroup_ops() {
        let all_ops = VK_SUBGROUP_FEATURE_BASIC_BIT
            | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        assert!(has_required_vulkan_subgroup_ops(
            VK_SHADER_STAGE_COMPUTE_BIT,
            all_ops
        ));
        assert!(!has_required_vulkan_subgroup_ops(0, all_ops));
        for missing in [
            VK_SUBGROUP_FEATURE_BASIC_BIT,
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
        ] {
            assert!(!has_required_vulkan_subgroup_ops(
                VK_SHADER_STAGE_COMPUTE_BIT,
                all_ops & !missing
            ));
        }
    }

    #[test]
    fn test_subgroup_32_control_gates() {
        assert!(supports_required_vulkan_subgroup_size_32(
            true,
            16,
            64,
            8,
            VK_SHADER_STAGE_COMPUTE_BIT
        ));
        assert!(!supports_required_vulkan_subgroup_size_32(
            false,
            32,
            32,
            8,
            VK_SHADER_STAGE_COMPUTE_BIT
        ));
        assert!(!supports_required_vulkan_subgroup_size_32(
            true,
            16,
            64,
            7,
            VK_SHADER_STAGE_COMPUTE_BIT
        ));
        assert!(!supports_required_vulkan_subgroup_size_32(
            true,
            16,
            64,
            8,
            0
        ));
        assert!(!supports_required_vulkan_subgroup_size_32(
            true,
            64,
            64,
            8,
            VK_SHADER_STAGE_COMPUTE_BIT
        ));
        assert!(has_guaranteed_vulkan_subgroup_32(32, true, 16, 64));
        assert!(has_guaranteed_vulkan_subgroup_32(32, false, 32, 32));
        assert!(!has_guaranteed_vulkan_subgroup_32(32, false, 16, 32));
        assert!(!has_guaranteed_vulkan_subgroup_32(64, false, 32, 64));
    }
}

