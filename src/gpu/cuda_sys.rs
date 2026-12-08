//! Zero-dependency raw C-ABI CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) loader.
//!
//! Dynamically resolves `_v2` 64-bit Driver API symbols at runtime without any compile-time
//! CUDA Toolkit SDK headers or libraries. Fails gracefully when `nvcuda.dll` / `libcuda.so.1`
//! is absent or no CUDA devices are available so callers can fall back cleanly to Vulkan/CPU.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUlinkState = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
pub const CUDA_ERROR_ECC_UNCORRECTABLE: CUresult = 214;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: CUresult = 700;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: CUresult = 702;
pub const CUDA_ERROR_ILLEGAL_INSTRUCTION: CUresult = 715;
pub const CUDA_ERROR_MISALIGNED_ADDRESS: CUresult = 716;
pub const CUDA_ERROR_INVALID_ADDRESS_SPACE: CUresult = 717;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub const CUDA_ERROR_CONTEXT_IS_DESTROYED: CUresult = 709;
pub const CUDA_ERROR_DEVICE_UNAVAILABLE: CUresult = 46;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

// Context creation flags
pub const CU_CTX_SCHED_AUTO: u32 = 0x00;
pub const CU_CTX_MAP_HOST: u32 = 0x08;

// Host pinned memory flags
pub const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 0x04;

// Stream & Event flags
pub const CU_STREAM_NON_BLOCKING: u32 = 0x1;
pub const CU_EVENT_DEFAULT: u32 = 0x0;
pub const CU_EVENT_DISABLE_TIMING: u32 = 0x2;

// Stream capture modes
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

// Device attributes (`CUdevice_attribute`)
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: i32 = 19;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: i32 = 39;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: i32 = 82;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: i32 = 106;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: i32 = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: i32 = 109;

// Context limits (`CUlimit`)
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: i32 = 0x06;

// Stream / launch attributes (`CUstreamAttrID` / `CUlaunchAttributeID`)
pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: i32 = 1;

// L2 cache access properties (`CUaccessProperty`)
pub const CU_ACCESS_PROPERTY_NORMAL: i32 = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: i32 = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: i32 = 2;

// Linker input types (`CUjitInputType`)
pub const CU_JIT_INPUT_PTX: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUaccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: i32,
    pub miss_prop: i32,
}

impl Default for CUaccessPolicyWindow {
    fn default() -> Self {
        Self {
            base_ptr: ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union CUstreamAttrValue {
    pub access_policy_window: CUaccessPolicyWindow,
    pub pad: [u64; 8],
}

// Function attributes (`CUfunction_attribute`)
pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: i32 = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: i32 = 4;
pub const CU_FUNC_ATTRIBUTE_PTX_VERSION: i32 = 5;
pub const CU_FUNC_ATTRIBUTE_BINARY_VERSION: i32 = 6;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;

// Shared memory carveout presets (`CUshared_carveout`)
pub const CU_SHAREDMEM_CARVEOUT_MAX_SHARED: i32 = 100;

// JIT options (`CUjit_option`)
pub const CU_JIT_INFO_LOG_BUFFER: i32 = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: i32 = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: i32 = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;
pub const CU_JIT_OPTIMIZATION_LEVEL: i32 = 7;
pub const CU_JIT_TARGET: i32 = 9;
pub const CU_JIT_LOG_VERBOSE: i32 = 12;

pub type PfnCuInit = unsafe extern "system" fn(flags: u32) -> CUresult;
pub type PfnCuDriverGetVersion = unsafe extern "system" fn(driver_version: *mut i32) -> CUresult;
pub type PfnCuGetErrorName =
    unsafe extern "system" fn(error: CUresult, p_str: *mut *const c_char) -> CUresult;
pub type PfnCuGetErrorString =
    unsafe extern "system" fn(error: CUresult, p_str: *mut *const c_char) -> CUresult;

pub type PfnCuDeviceGetCount = unsafe extern "system" fn(count: *mut i32) -> CUresult;
pub type PfnCuDeviceGet =
    unsafe extern "system" fn(device: *mut CUdevice, ordinal: i32) -> CUresult;
pub type PfnCuDeviceGetName =
    unsafe extern "system" fn(name: *mut c_char, len: i32, dev: CUdevice) -> CUresult;
pub type PfnCuDeviceGetUuid =
    unsafe extern "system" fn(uuid: *mut CUuuid, dev: CUdevice) -> CUresult;
pub type PfnCuDeviceGetLuid =
    unsafe extern "system" fn(luid: *mut c_char, device_node_mask: *mut u32, dev: CUdevice) -> CUresult;
pub type PfnCuDeviceGetAttribute =
    unsafe extern "system" fn(pi: *mut i32, attrib: i32, dev: CUdevice) -> CUresult;
pub type PfnCuDeviceTotalMemV2 =
    unsafe extern "system" fn(bytes: *mut usize, dev: CUdevice) -> CUresult;

pub type PfnCuCtxCreateV2 =
    unsafe extern "system" fn(pctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult;
pub type PfnCuCtxDestroyV2 = unsafe extern "system" fn(ctx: CUcontext) -> CUresult;
pub type PfnCuCtxSetCurrent = unsafe extern "system" fn(ctx: CUcontext) -> CUresult;

pub type PfnCuMemGetInfoV2 =
    unsafe extern "system" fn(free: *mut usize, total: *mut usize) -> CUresult;
pub type PfnCuMemAllocV2 =
    unsafe extern "system" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
pub type PfnCuMemFreeV2 = unsafe extern "system" fn(dptr: CUdeviceptr) -> CUresult;
pub type PfnCuMemHostAlloc =
    unsafe extern "system" fn(pp: *mut *mut c_void, bytesize: usize, flags: u32) -> CUresult;
pub type PfnCuMemFreeHost = unsafe extern "system" fn(p: *mut c_void) -> CUresult;
pub type PfnCuMemHostGetDevicePointerV2 =
    unsafe extern "system" fn(pdptr: *mut CUdeviceptr, p: *mut c_void, flags: u32) -> CUresult;

pub type PfnCuMemcpyHtoDAsyncV2 = unsafe extern "system" fn(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
    h_stream: CUstream,
) -> CUresult;
pub type PfnCuMemcpyDtoHAsyncV2 = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
    h_stream: CUstream,
) -> CUresult;
pub type PfnCuMemcpyDtoDAsyncV2 = unsafe extern "system" fn(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
    h_stream: CUstream,
) -> CUresult;
pub type PfnCuMemsetD32Async = unsafe extern "system" fn(
    dst_device: CUdeviceptr,
    ui: u32,
    n: usize,
    h_stream: CUstream,
) -> CUresult;
pub type PfnCuMemsetD8Async = unsafe extern "system" fn(
    dst_device: CUdeviceptr,
    uc: u8,
    n: usize,
    h_stream: CUstream,
) -> CUresult;

pub type PfnCuStreamCreate =
    unsafe extern "system" fn(ph_stream: *mut CUstream, flags: u32) -> CUresult;
pub type PfnCuStreamDestroyV2 = unsafe extern "system" fn(h_stream: CUstream) -> CUresult;
pub type PfnCuStreamSynchronize = unsafe extern "system" fn(h_stream: CUstream) -> CUresult;
pub type PfnCuStreamQuery = unsafe extern "system" fn(h_stream: CUstream) -> CUresult;
pub type PfnCuStreamWaitEvent =
    unsafe extern "system" fn(h_stream: CUstream, h_event: CUevent, flags: u32) -> CUresult;

pub type PfnCuModuleLoadData =
    unsafe extern "system" fn(module: *mut CUmodule, image: *const c_void) -> CUresult;
pub type PfnCuModuleLoadDataEx = unsafe extern "system" fn(
    module: *mut CUmodule,
    image: *const c_void,
    num_options: u32,
    options: *mut i32,
    option_values: *mut *mut c_void,
) -> CUresult;
pub type PfnCuModuleUnload = unsafe extern "system" fn(hmod: CUmodule) -> CUresult;
pub type PfnCuModuleGetFunction = unsafe extern "system" fn(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult;
pub type PfnCuFuncGetAttribute =
    unsafe extern "system" fn(pi: *mut i32, attrib: i32, hfunc: CUfunction) -> CUresult;
pub type PfnCuFuncSetAttribute =
    unsafe extern "system" fn(hfunc: CUfunction, attrib: i32, value: i32) -> CUresult;
pub type PfnCuOccupancyMaxActiveBlocksPerMultiprocessor = unsafe extern "system" fn(
    num_blocks: *mut i32,
    func: CUfunction,
    block_size: i32,
    dynamic_smem_size: usize,
) -> CUresult;
pub type PfnCuLaunchKernel = unsafe extern "system" fn(
    f: CUfunction,
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    h_stream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult;

pub type PfnCuEventCreate =
    unsafe extern "system" fn(ph_event: *mut CUevent, flags: u32) -> CUresult;
pub type PfnCuEventDestroyV2 = unsafe extern "system" fn(h_event: CUevent) -> CUresult;
pub type PfnCuEventRecord =
    unsafe extern "system" fn(h_event: CUevent, h_stream: CUstream) -> CUresult;
pub type PfnCuEventSynchronize = unsafe extern "system" fn(h_event: CUevent) -> CUresult;
pub type PfnCuEventElapsedTime =
    unsafe extern "system" fn(p_ms: *mut f32, h_start: CUevent, h_end: CUevent) -> CUresult;

pub type PfnCuStreamBeginCaptureV2 =
    unsafe extern "system" fn(h_stream: CUstream, mode: i32) -> CUresult;
pub type PfnCuStreamEndCapture =
    unsafe extern "system" fn(h_stream: CUstream, ph_graph: *mut CUgraph) -> CUresult;
pub type PfnCuGraphInstantiateWithFlags = unsafe extern "system" fn(
    ph_graph_exec: *mut CUgraphExec,
    h_graph: CUgraph,
    flags: u64,
) -> CUresult;
pub type PfnCuGraphInstantiateV2 = unsafe extern "system" fn(
    ph_graph_exec: *mut CUgraphExec,
    h_graph: CUgraph,
    ph_error_node: *mut CUgraphNode,
    log_buffer: *mut c_char,
    buffer_size: usize,
) -> CUresult;
pub type PfnCuGraphLaunch =
    unsafe extern "system" fn(h_graph_exec: CUgraphExec, h_stream: CUstream) -> CUresult;
pub type PfnCuGraphExecDestroy = unsafe extern "system" fn(h_graph_exec: CUgraphExec) -> CUresult;
pub type PfnCuGraphDestroy = unsafe extern "system" fn(h_graph: CUgraph) -> CUresult;

pub type PfnCuCtxSetLimit = unsafe extern "system" fn(limit: i32, value: usize) -> CUresult;
pub type PfnCuStreamSetAttribute = unsafe extern "system" fn(
    h_stream: CUstream,
    attr: i32,
    value: *const CUstreamAttrValue,
) -> CUresult;
pub type PfnCuLinkCreateV2 = unsafe extern "system" fn(
    num_options: u32,
    options: *mut i32,
    option_values: *mut *mut c_void,
    state_out: *mut CUlinkState,
) -> CUresult;
pub type PfnCuLinkAddDataV2 = unsafe extern "system" fn(
    state: CUlinkState,
    input_type: i32,
    data: *const c_void,
    size: usize,
    name: *const c_char,
    num_options: u32,
    options: *mut i32,
    option_values: *mut *mut c_void,
) -> CUresult;
pub type PfnCuLinkComplete = unsafe extern "system" fn(
    state: CUlinkState,
    cubin_out: *mut *mut c_void,
    size_out: *mut usize,
) -> CUresult;
pub type PfnCuLinkDestroy = unsafe extern "system" fn(state: CUlinkState) -> CUresult;

pub struct CudaLib {
    #[cfg(windows)]
    handle: windows_sys::Win32::Foundation::HMODULE,
    #[cfg(unix)]
    handle: *mut c_void,
}

// SAFETY: Dynamic library handle is immutable until Drop and used solely for symbol lookup / cleanup.
unsafe impl Send for CudaLib {}
// SAFETY: Win32/dlopen library handle lookup is read-only and thread-safe while `CudaLib` stays alive.
unsafe impl Sync for CudaLib {}

impl Drop for CudaLib {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: `self.handle` was obtained from `LoadLibraryW` via `load_windows_system32_dll`.
        unsafe {
            if !self.handle.is_null() {
                windows_sys::Win32::Foundation::FreeLibrary(self.handle);
                self.handle = ptr::null_mut();
            }
        }
        #[cfg(unix)]
        // SAFETY: `self.handle` was returned by `dlopen` and has not been closed yet.
        unsafe {
            if !self.handle.is_null() {
                libc::dlclose(self.handle);
                self.handle = ptr::null_mut();
            }
        }
    }
}

impl CudaLib {
    pub fn load() -> Result<Self, String> {
        #[cfg(windows)]
        {
            let h = crate::fs_util::load_windows_system32_dll("nvcuda.dll")
                .ok_or_else(|| "nvcuda.dll not found in System32 (NVIDIA CUDA driver unavailable)".to_string())?;
            Ok(Self { handle: h })
        }
        #[cfg(unix)]
        // SAFETY: NUL-terminated literal path; RTLD_LAZY | RTLD_LOCAL isolates driver symbols.
        unsafe {
            let h = libc::dlopen(
                b"libcuda.so.1\0".as_ptr() as *const c_char,
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if !h.is_null() {
                return Ok(Self { handle: h });
            }
            Err("libcuda.so.1 not found (NVIDIA CUDA driver unavailable)".to_string())
        }
        #[cfg(not(any(windows, unix)))]
        {
            Err("CUDA Driver API unsupported on this operating system".to_string())
        }
    }

    /// # Safety
    /// `name` must be a NUL-terminated ASCII symbol name; `self.handle` must remain live.
    unsafe fn raw_sym(&self, name: &'static [u8]) -> Option<*mut c_void> {
        #[cfg(windows)]
        // SAFETY: `self.handle` is a valid loaded `nvcuda.dll` handle and `name` is NUL-terminated.
        unsafe {
            use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
            GetProcAddress(self.handle, name.as_ptr()).map(|f| f as *mut c_void)
        }
        #[cfg(unix)]
        // SAFETY: `self.handle` is a valid loaded `libcuda.so.1` handle and `name` is NUL-terminated.
        unsafe {
            let p = libc::dlsym(self.handle, name.as_ptr() as *const c_char);
            if p.is_null() {
                None
            } else {
                Some(p)
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = name;
            None
        }
    }
}

macro_rules! load_req {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated literal naming a CUDA Driver API export.
        let p = unsafe { $lib.raw_sym($name) }.ok_or_else(|| {
            format!(
                "Missing required CUDA Driver API symbol '{}'",
                CStr::from_bytes_with_nul($name)
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            )
        })?;
        // SAFETY: `p` was returned by GetProcAddress/dlsym for `$name`, matching ABI signature `$ty`.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

macro_rules! load_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is NUL-terminated and `$ty` matches the optional CUDA Driver API export.
        unsafe { $lib.raw_sym($name) }.map(|p| unsafe { std::mem::transmute::<*mut c_void, $ty>(p) })
    }};
}

pub struct CudaApi {
    _lib: CudaLib,
    pub cu_init: PfnCuInit,
    pub cu_driver_get_version: PfnCuDriverGetVersion,
    pub cu_get_error_name: Option<PfnCuGetErrorName>,
    pub cu_get_error_string: Option<PfnCuGetErrorString>,
    pub cu_device_get_count: PfnCuDeviceGetCount,
    pub cu_device_get: PfnCuDeviceGet,
    pub cu_device_get_name: PfnCuDeviceGetName,
    pub cu_device_get_uuid: Option<PfnCuDeviceGetUuid>,
    pub cu_device_get_uuid_v2: Option<PfnCuDeviceGetUuid>,
    pub cu_device_get_luid: Option<PfnCuDeviceGetLuid>,
    pub cu_device_get_attribute: PfnCuDeviceGetAttribute,
    pub cu_device_total_mem: PfnCuDeviceTotalMemV2,
    pub cu_ctx_create: PfnCuCtxCreateV2,
    pub cu_ctx_destroy: PfnCuCtxDestroyV2,
    pub cu_ctx_set_current: PfnCuCtxSetCurrent,
    pub cu_mem_get_info: PfnCuMemGetInfoV2,
    pub cu_mem_alloc: PfnCuMemAllocV2,
    pub cu_mem_free: PfnCuMemFreeV2,
    pub cu_mem_host_alloc: PfnCuMemHostAlloc,
    pub cu_mem_free_host: PfnCuMemFreeHost,
    pub cu_mem_host_get_device_pointer: PfnCuMemHostGetDevicePointerV2,
    pub cu_memcpy_htod_async: PfnCuMemcpyHtoDAsyncV2,
    pub cu_memcpy_dtoh_async: PfnCuMemcpyDtoHAsyncV2,
    pub cu_memcpy_dtod_async: PfnCuMemcpyDtoDAsyncV2,
    pub cu_memset_d32_async: PfnCuMemsetD32Async,
    pub cu_memset_d8_async: PfnCuMemsetD8Async,
    pub cu_stream_create: PfnCuStreamCreate,
    pub cu_stream_destroy: PfnCuStreamDestroyV2,
    pub cu_stream_synchronize: PfnCuStreamSynchronize,
    pub cu_stream_query: Option<PfnCuStreamQuery>,
    pub cu_stream_wait_event: PfnCuStreamWaitEvent,
    pub cu_module_load_data: PfnCuModuleLoadData,
    pub cu_module_load_data_ex: PfnCuModuleLoadDataEx,
    pub cu_module_unload: PfnCuModuleUnload,
    pub cu_module_get_function: PfnCuModuleGetFunction,
    pub cu_func_get_attribute: PfnCuFuncGetAttribute,
    pub cu_func_set_attribute: PfnCuFuncSetAttribute,
    pub cu_occupancy_max_active_blocks_per_multiprocessor:
        Option<PfnCuOccupancyMaxActiveBlocksPerMultiprocessor>,
    pub cu_launch_kernel: PfnCuLaunchKernel,
    pub cu_event_create: PfnCuEventCreate,
    pub cu_event_destroy: PfnCuEventDestroyV2,
    pub cu_event_record: PfnCuEventRecord,
    pub cu_event_synchronize: PfnCuEventSynchronize,
    pub cu_event_elapsed_time: PfnCuEventElapsedTime,
    pub cu_stream_begin_capture: PfnCuStreamBeginCaptureV2,
    pub cu_stream_end_capture: PfnCuStreamEndCapture,
    pub cu_graph_instantiate_with_flags: Option<PfnCuGraphInstantiateWithFlags>,
    pub cu_graph_instantiate_v2: Option<PfnCuGraphInstantiateV2>,
    pub cu_graph_launch: PfnCuGraphLaunch,
    pub cu_graph_exec_destroy: PfnCuGraphExecDestroy,
    pub cu_graph_destroy: PfnCuGraphDestroy,
    pub cu_ctx_set_limit: Option<PfnCuCtxSetLimit>,
    pub cu_stream_set_attribute: Option<PfnCuStreamSetAttribute>,
    pub cu_link_create: Option<PfnCuLinkCreateV2>,
    pub cu_link_add_data: Option<PfnCuLinkAddDataV2>,
    pub cu_link_complete: Option<PfnCuLinkComplete>,
    pub cu_link_destroy: Option<PfnCuLinkDestroy>,
}

// SAFETY: CUDA Driver API entrypoints are process-global thread-safe functions once loaded.
unsafe impl Send for CudaApi {}
// SAFETY: CUDA Driver API entrypoints are process-global thread-safe functions once loaded.
unsafe impl Sync for CudaApi {}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let lib = CudaLib::load()?;
        let api = Self {
            cu_init: load_req!(lib, b"cuInit\0", PfnCuInit),
            cu_driver_get_version: load_req!(lib, b"cuDriverGetVersion\0", PfnCuDriverGetVersion),
            cu_get_error_name: load_opt!(lib, b"cuGetErrorName\0", PfnCuGetErrorName),
            cu_get_error_string: load_opt!(lib, b"cuGetErrorString\0", PfnCuGetErrorString),
            cu_device_get_count: load_req!(lib, b"cuDeviceGetCount\0", PfnCuDeviceGetCount),
            cu_device_get: load_req!(lib, b"cuDeviceGet\0", PfnCuDeviceGet),
            cu_device_get_name: load_req!(lib, b"cuDeviceGetName\0", PfnCuDeviceGetName),
            cu_device_get_uuid: load_opt!(lib, b"cuDeviceGetUuid\0", PfnCuDeviceGetUuid),
            cu_device_get_uuid_v2: load_opt!(lib, b"cuDeviceGetUuid_v2\0", PfnCuDeviceGetUuid),
            cu_device_get_luid: load_opt!(lib, b"cuDeviceGetLuid\0", PfnCuDeviceGetLuid),
            cu_device_get_attribute: load_req!(lib, b"cuDeviceGetAttribute\0", PfnCuDeviceGetAttribute),
            cu_device_total_mem: load_req!(lib, b"cuDeviceTotalMem_v2\0", PfnCuDeviceTotalMemV2),
            cu_ctx_create: load_req!(lib, b"cuCtxCreate_v2\0", PfnCuCtxCreateV2),
            cu_ctx_destroy: load_req!(lib, b"cuCtxDestroy_v2\0", PfnCuCtxDestroyV2),
            cu_ctx_set_current: load_req!(lib, b"cuCtxSetCurrent\0", PfnCuCtxSetCurrent),
            cu_mem_get_info: load_req!(lib, b"cuMemGetInfo_v2\0", PfnCuMemGetInfoV2),
            cu_mem_alloc: load_req!(lib, b"cuMemAlloc_v2\0", PfnCuMemAllocV2),
            cu_mem_free: load_req!(lib, b"cuMemFree_v2\0", PfnCuMemFreeV2),
            cu_mem_host_alloc: load_req!(lib, b"cuMemHostAlloc\0", PfnCuMemHostAlloc),
            cu_mem_free_host: load_req!(lib, b"cuMemFreeHost\0", PfnCuMemFreeHost),
            cu_mem_host_get_device_pointer: load_req!(
                lib,
                b"cuMemHostGetDevicePointer_v2\0",
                PfnCuMemHostGetDevicePointerV2
            ),
            cu_memcpy_htod_async: load_req!(lib, b"cuMemcpyHtoDAsync_v2\0", PfnCuMemcpyHtoDAsyncV2),
            cu_memcpy_dtoh_async: load_req!(lib, b"cuMemcpyDtoHAsync_v2\0", PfnCuMemcpyDtoHAsyncV2),
            cu_memcpy_dtod_async: load_req!(lib, b"cuMemcpyDtoDAsync_v2\0", PfnCuMemcpyDtoDAsyncV2),
            cu_memset_d32_async: load_req!(lib, b"cuMemsetD32Async\0", PfnCuMemsetD32Async),
            cu_memset_d8_async: load_req!(lib, b"cuMemsetD8Async\0", PfnCuMemsetD8Async),
            cu_stream_create: load_req!(lib, b"cuStreamCreate\0", PfnCuStreamCreate),
            cu_stream_destroy: load_req!(lib, b"cuStreamDestroy_v2\0", PfnCuStreamDestroyV2),
            cu_stream_synchronize: load_req!(lib, b"cuStreamSynchronize\0", PfnCuStreamSynchronize),
            cu_stream_query: load_opt!(lib, b"cuStreamQuery\0", PfnCuStreamQuery),
            cu_stream_wait_event: load_req!(lib, b"cuStreamWaitEvent\0", PfnCuStreamWaitEvent),
            cu_module_load_data: load_req!(lib, b"cuModuleLoadData\0", PfnCuModuleLoadData),
            cu_module_load_data_ex: load_req!(lib, b"cuModuleLoadDataEx\0", PfnCuModuleLoadDataEx),
            cu_module_unload: load_req!(lib, b"cuModuleUnload\0", PfnCuModuleUnload),
            cu_module_get_function: load_req!(lib, b"cuModuleGetFunction\0", PfnCuModuleGetFunction),
            cu_func_get_attribute: load_req!(lib, b"cuFuncGetAttribute\0", PfnCuFuncGetAttribute),
            cu_func_set_attribute: load_req!(lib, b"cuFuncSetAttribute\0", PfnCuFuncSetAttribute),
            cu_occupancy_max_active_blocks_per_multiprocessor: load_opt!(
                lib,
                b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0",
                PfnCuOccupancyMaxActiveBlocksPerMultiprocessor
            ),
            cu_launch_kernel: load_req!(lib, b"cuLaunchKernel\0", PfnCuLaunchKernel),
            cu_event_create: load_req!(lib, b"cuEventCreate\0", PfnCuEventCreate),
            cu_event_destroy: load_req!(lib, b"cuEventDestroy_v2\0", PfnCuEventDestroyV2),
            cu_event_record: load_req!(lib, b"cuEventRecord\0", PfnCuEventRecord),
            cu_event_synchronize: load_req!(lib, b"cuEventSynchronize\0", PfnCuEventSynchronize),
            cu_event_elapsed_time: load_req!(lib, b"cuEventElapsedTime\0", PfnCuEventElapsedTime),
            cu_stream_begin_capture: load_req!(
                lib,
                b"cuStreamBeginCapture_v2\0",
                PfnCuStreamBeginCaptureV2
            ),
            cu_stream_end_capture: load_req!(lib, b"cuStreamEndCapture\0", PfnCuStreamEndCapture),
            cu_graph_instantiate_with_flags: load_opt!(
                lib,
                b"cuGraphInstantiateWithFlags\0",
                PfnCuGraphInstantiateWithFlags
            ),
            cu_graph_instantiate_v2: load_opt!(
                lib,
                b"cuGraphInstantiate_v2\0",
                PfnCuGraphInstantiateV2
            ),
            cu_graph_launch: load_req!(lib, b"cuGraphLaunch\0", PfnCuGraphLaunch),
            cu_graph_exec_destroy: load_req!(lib, b"cuGraphExecDestroy\0", PfnCuGraphExecDestroy),
            cu_graph_destroy: load_req!(lib, b"cuGraphDestroy\0", PfnCuGraphDestroy),
            cu_ctx_set_limit: load_opt!(lib, b"cuCtxSetLimit\0", PfnCuCtxSetLimit),
            cu_stream_set_attribute: load_opt!(
                lib,
                b"cuStreamSetAttribute\0",
                PfnCuStreamSetAttribute
            ),
            cu_link_create: load_opt!(lib, b"cuLinkCreate_v2\0", PfnCuLinkCreateV2),
            cu_link_add_data: load_opt!(lib, b"cuLinkAddData_v2\0", PfnCuLinkAddDataV2),
            cu_link_complete: load_opt!(lib, b"cuLinkComplete\0", PfnCuLinkComplete),
            cu_link_destroy: load_opt!(lib, b"cuLinkDestroy\0", PfnCuLinkDestroy),
            _lib: lib,
        };
        if api.cu_graph_instantiate_with_flags.is_none() && api.cu_graph_instantiate_v2.is_none() {
            return Err("Missing both cuGraphInstantiateWithFlags and cuGraphInstantiate_v2".to_string());
        }
        Ok(api)
    }

    /// Returns raw CUDA Driver error name (e.g. `CUDA_ERROR_LAUNCH_TIMEOUT`) when available.
    pub fn error_name(&self, rc: CUresult) -> Option<String> {
        let f = self.cu_get_error_name?;
        let mut p: *const c_char = ptr::null();
        // SAFETY: CUDA static constant error name pointer.
        unsafe {
            if f(rc, &mut p) == CUDA_SUCCESS && !p.is_null() {
                return Some(CStr::from_ptr(p).to_string_lossy().into_owned());
            }
        }
        None
    }

    /// Returns `true` when `rc` indicates a Windows WDDM TDR launch timeout or device reset.
    pub fn is_tdr_timeout_error(&self, rc: CUresult) -> bool {
        if rc == CUDA_ERROR_LAUNCH_TIMEOUT {
            return true;
        }
        self.error_name(rc).is_some_and(|n| {
            n.contains("LAUNCH_TIMEOUT") || n.contains("DEVICE_LOST")
        })
    }

    /// Returns `true` for sticky/fatal CUDA driver faults where the primary/active context
    /// is poisoned and must be evicted so subsequent calls can create a clean context.
    pub fn is_fatal_driver_error(&self, rc: CUresult) -> bool {
        if matches!(
            rc,
            CUDA_ERROR_INVALID_CONTEXT
                | CUDA_ERROR_ECC_UNCORRECTABLE
                | CUDA_ERROR_ILLEGAL_ADDRESS
                | CUDA_ERROR_LAUNCH_TIMEOUT
                | CUDA_ERROR_CONTEXT_IS_DESTROYED
                | CUDA_ERROR_ILLEGAL_INSTRUCTION
                | CUDA_ERROR_MISALIGNED_ADDRESS
                | CUDA_ERROR_INVALID_ADDRESS_SPACE
                | CUDA_ERROR_LAUNCH_FAILED
                | CUDA_ERROR_DEVICE_UNAVAILABLE
        ) {
            return true;
        }
        self.error_name(rc).is_some_and(|n| {
            n.contains("LAUNCH_TIMEOUT")
                || n.contains("DEVICE_LOST")
                || n.contains("ILLEGAL_ADDRESS")
                || n.contains("ILLEGAL_INSTRUCTION")
                || n.contains("MISALIGNED_ADDRESS")
                || n.contains("INVALID_ADDRESS_SPACE")
                || n.contains("HARDWARE_STACK_ERROR")
                || n.contains("ECC_UNCORRECTABLE")
                || n.contains("LAUNCH_FAILED")
                || n.contains("CONTEXT_IS_DESTROYED")
                || n.contains("INVALID_CONTEXT")
                || n.contains("DEVICE_UNAVAILABLE")
        })
    }

    /// Queries the 16-byte hardware UUID for CUDA device `dev` (`cuDeviceGetUuid_v2` -> `cuDeviceGetUuid`).
    pub fn device_uuid(&self, dev: CUdevice) -> Option<[u8; 16]> {
        let mut uuid = CUuuid::default();
        if let Some(f) = self.cu_device_get_uuid_v2 {
            // SAFETY: valid CUdevice + writable CUuuid out struct.
            if unsafe { f(&mut uuid, dev) } == CUDA_SUCCESS
                && uuid.bytes.iter().any(|&b| b != 0)
            {
                return Some(uuid.bytes);
            }
        }
        if let Some(f) = self.cu_device_get_uuid {
            uuid = CUuuid::default();
            // SAFETY: valid CUdevice + writable CUuuid out struct.
            if unsafe { f(&mut uuid, dev) } == CUDA_SUCCESS
                && uuid.bytes.iter().any(|&b| b != 0)
            {
                return Some(uuid.bytes);
            }
        }
        None
    }

    pub fn format_error(&self, rc: CUresult, op: &str) -> String {
        let mut name_s = String::new();
        let mut desc_s = String::new();
        if let Some(f) = self.cu_get_error_name {
            let mut p: *const c_char = ptr::null();
            // SAFETY: `cuGetErrorName` sets `p` to a static NUL-terminated CUDA error string when returning `CUDA_SUCCESS`.
            unsafe {
                if f(rc, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    name_s = CStr::from_ptr(p).to_string_lossy().into_owned();
                }
            }
        }
        if let Some(f) = self.cu_get_error_string {
            let mut p: *const c_char = ptr::null();
            // SAFETY: `cuGetErrorString` sets `p` to a static NUL-terminated description when returning `CUDA_SUCCESS`.
            unsafe {
                if f(rc, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    desc_s = CStr::from_ptr(p).to_string_lossy().into_owned();
                }
            }
        }
        if name_s.is_empty() && desc_s.is_empty() {
            format!("{} failed with CUresult={}", op, rc)
        } else if desc_s.is_empty() {
            format!("{} failed with {} ({})", op, name_s, rc)
        } else {
            format!("{} failed with {} ({}): {}", op, name_s, rc, desc_s)
        }
    }

    /// Formats CUDA error with actionable Windows WDDM TDR guidance when applicable.
    pub fn format_error_with_tdr_hint(&self, rc: CUresult, op: &str) -> String {
        let base = self.format_error(rc, op);
        if self.is_tdr_timeout_error(rc) {
            format!(
                "{} [Windows WDDM TDR timeout / GPU reset detected; poisoned CUDA context evicted cleanly so the next inference attempt can recover — consider smaller token batches, `--max-vram-mb <MiB>`, or higher Windows TdrDelay]",
                base
            )
        } else if self.is_fatal_driver_error(rc) {
            format!(
                "{} [Fatal CUDA driver fault; poisoned context evicted from registry for clean recovery]",
                base
            )
        } else {
            base
        }
    }

    #[inline]
    pub fn check(&self, rc: CUresult, op: &str) -> Result<(), String> {
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(self.format_error(rc, op))
        }
    }

    pub fn device_attribute(&self, dev: CUdevice, attrib: i32) -> Result<i32, String> {
        let mut val = 0i32;
        // SAFETY: `dev` is a valid CUDA device handle and `val` is writable stack storage.
        let rc = unsafe { (self.cu_device_get_attribute)(&mut val, attrib, dev) };
        self.check(rc, "cuDeviceGetAttribute")?;
        Ok(val)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn func_attribute(&self, func: CUfunction, attrib: i32) -> Result<i32, String> {
        let mut val = 0i32;
        // SAFETY: `func` is a valid kernel handle from a live module and `val` is stack-allocated.
        let rc = unsafe { (self.cu_func_get_attribute)(&mut val, attrib, func) };
        self.check(rc, "cuFuncGetAttribute")?;
        Ok(val)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn func_set_attribute(&self, func: CUfunction, attrib: i32, val: i32) -> Result<(), String> {
        // SAFETY: `func` is a valid loaded `CUfunction` in the current context.
        let rc = unsafe { (self.cu_func_set_attribute)(func, attrib, val) };
        self.check(rc, "cuFuncSetAttribute")
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn occupancy_max_active_blocks_per_sm(
        &self,
        func: CUfunction,
        block_threads: u32,
        dynamic_smem_bytes: usize,
    ) -> Result<i32, String> {
        let Some(f) = self.cu_occupancy_max_active_blocks_per_multiprocessor else {
            return Err("cuOccupancyMaxActiveBlocksPerMultiprocessor not found in driver".to_string());
        };
        let mut blocks = 0i32;
        // SAFETY: `blocks` is writable and `func` is a valid kernel handle in the active context.
        let rc = unsafe { f(&mut blocks, func, block_threads as i32, dynamic_smem_bytes) };
        self.check(rc, "cuOccupancyMaxActiveBlocksPerMultiprocessor")?;
        Ok(blocks)
    }

    pub fn load_ptx_module(&self, ptx_nul: &[u8]) -> Result<(CUmodule, String, String), String> {
        if !ptx_nul.ends_with(&[0]) {
            return Err("PTX source passed to load_ptx_module must be NUL-terminated".to_string());
        }
        const LOG_CAP: usize = 8192;
        let mut info_buf = vec![0u8; LOG_CAP];
        let mut err_buf = vec![0u8; LOG_CAP];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL,
        ];
        let mut values: [*mut c_void; 5] = [
            info_buf.as_mut_ptr() as *mut c_void,
            LOG_CAP as *mut c_void,
            err_buf.as_mut_ptr() as *mut c_void,
            LOG_CAP as *mut c_void,
            4usize as *mut c_void,
        ];
        let mut module: CUmodule = ptr::null_mut();
        // SAFETY: `ptx_nul` was verified NUL-terminated above; `options`/`values` have equal length.
        let rc = unsafe {
            (self.cu_module_load_data_ex)(
                &mut module,
                ptx_nul.as_ptr() as *const c_void,
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        let extract_log = |buf: &[u8]| -> String {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).trim().to_string()
        };
        let info_log = extract_log(&info_buf);
        let err_log = extract_log(&err_buf);
        if rc != CUDA_SUCCESS {
            return Err(format!(
                "{}; jit_error_log=\"{}\" jit_info_log=\"{}\"",
                self.format_error(rc, "cuModuleLoadDataEx"),
                err_log,
                info_log
            ));
        }
        if module.is_null() {
            return Err(format!(
                "cuModuleLoadDataEx returned null module; jit_error_log=\"{}\" jit_info_log=\"{}\"",
                err_log, info_log
            ));
        }
        Ok((module, info_log, err_log))
    }

    /// Loads NUL-terminated PTX via `cuModuleLoadData` (0 JIT options), allowing NVIDIA's native
    /// ComputeCache fast-path when enabled by the driver.
    pub fn load_ptx_module_raw(&self, ptx_nul: &[u8]) -> Result<CUmodule, String> {
        if !ptx_nul.ends_with(&[0]) {
            return Err("PTX source passed to load_ptx_module_raw must be NUL-terminated".to_string());
        }
        let mut module: CUmodule = ptr::null_mut();
        // SAFETY: `ptx_nul` was verified NUL-terminated above and `module` is writable stack storage.
        let rc = unsafe {
            (self.cu_module_load_data)(&mut module, ptx_nul.as_ptr() as *const c_void)
        };
        self.check(rc, "cuModuleLoadData")?;
        if module.is_null() {
            return Err("cuModuleLoadData returned null module".to_string());
        }
        Ok(module)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn graph_instantiate(&self, graph: CUgraph) -> Result<CUgraphExec, String> {
        let mut exec: CUgraphExec = ptr::null_mut();
        if let Some(f) = self.cu_graph_instantiate_with_flags {
            // SAFETY: `graph` is a valid captured `CUgraph` and `exec` is writable stack storage.
            let rc = unsafe { f(&mut exec, graph, 0) };
            self.check(rc, "cuGraphInstantiateWithFlags")?;
            return Ok(exec);
        }
        if let Some(f) = self.cu_graph_instantiate_v2 {
            // SAFETY: `graph` is valid and optional error/log pointers are null.
            let rc = unsafe { f(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) };
            self.check(rc, "cuGraphInstantiate_v2")?;
            return Ok(exec);
        }
        Err("No cuGraphInstantiate symbol available".to_string())
    }

    pub fn ctx_set_limit(&self, limit: i32, value: usize) -> Result<(), String> {
        let Some(f) = self.cu_ctx_set_limit else {
            return Err("cuCtxSetLimit not available in CUDA driver".to_string());
        };
        // SAFETY: Active context is bound by the caller; `limit` is a valid `CUlimit`.
        let rc = unsafe { f(limit, value) };
        self.check(rc, "cuCtxSetLimit")
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn stream_set_access_policy_window(
        &self,
        stream: CUstream,
        window: CUaccessPolicyWindow,
    ) -> Result<(), String> {
        let Some(f) = self.cu_stream_set_attribute else {
            return Err("cuStreamSetAttribute not available in CUDA driver".to_string());
        };
        let mut val = CUstreamAttrValue { pad: [0; 8] };
        val.access_policy_window = window;
        // SAFETY: `stream` is a live `CUstream` and `val.access_policy_window` matches the attribute tag.
        let rc = unsafe { f(stream, CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) };
        self.check(rc, "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)")
    }

    /// Cross-SM PTX syntax and linker validation via `cuLink*`.
    ///
    /// Note: CUDA Driver `cuLinkAddData_v2(CU_JIT_INPUT_PTX)` compiles PTX under relocatable
    /// (`-rdc`) ABI rather than whole-program optimization, causing register inflation and
    /// stack allocation (e.g., 192 B stack on `flash_attn_gqa_tc_d256` on driver 610.47).
    /// Whole-program `cuModuleLoadData` / `cuModuleLoadDataEx` is authoritative for live
    /// `LOCAL_SIZE_BYTES == 0` and register-count gates.
    pub fn validate_ptx_for_target(
        &self,
        ptx_nul: &[u8],
        jit_target_sm: usize,
    ) -> Result<(usize, String), String> {
        let (Some(create), Some(add_data), Some(complete), Some(destroy)) = (
            self.cu_link_create,
            self.cu_link_add_data,
            self.cu_link_complete,
            self.cu_link_destroy,
        ) else {
            return Err("cuLink* JIT linker APIs not available in CUDA driver".to_string());
        };
        let ptx_len = ptx_nul
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(ptx_nul.len());
        const LOG_CAP: usize = 65536;
        let mut info_buf = vec![0u8; LOG_CAP];
        let mut err_buf = vec![0u8; LOG_CAP];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_LOG_VERBOSE,
            CU_JIT_TARGET,
        ];
        let mut values: [*mut c_void; 6] = [
            info_buf.as_mut_ptr() as *mut c_void,
            LOG_CAP as *mut c_void,
            err_buf.as_mut_ptr() as *mut c_void,
            LOG_CAP as *mut c_void,
            1usize as *mut c_void,
            jit_target_sm as *mut c_void,
        ];
        let mut link: CUlinkState = ptr::null_mut();
        // SAFETY: `options` and `values` arrays match length and stay valid for the call.
        let rc1 = unsafe {
            create(
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
                &mut link,
            )
        };
        self.check(rc1, "cuLinkCreate_v2")?;
        let extract_log = |buf: &[u8]| -> String {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).trim().to_string()
        };
        // SAFETY: `link` is valid, `ptx_nul` covers `ptx_len` bytes, and the name literal is NUL-terminated.
        let rc2 = unsafe {
            add_data(
                link,
                CU_JIT_INPUT_PTX,
                ptx_nul.as_ptr() as *const c_void,
                ptx_len,
                b"geru_kernels.ptx\0".as_ptr() as *const c_char,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        let mut cubin_ptr: *mut c_void = ptr::null_mut();
        let mut cubin_bytes: usize = 0;
        let rc3 = if rc2 == CUDA_SUCCESS {
            // SAFETY: `link` received valid PTX input and out-pointers are writable stack slots.
            unsafe { complete(link, &mut cubin_ptr, &mut cubin_bytes) }
        } else {
            rc2
        };
        // SAFETY: Always destroy `link` created above before returning.
        unsafe {
            let _ = destroy(link);
        }
        let info_log = extract_log(&info_buf);
        let err_log = extract_log(&err_buf);
        if rc2 != CUDA_SUCCESS {
            return Err(format!(
                "{}; jit_error_log=\"{}\"",
                self.format_error(rc2, "cuLinkAddData_v2"),
                err_log
            ));
        }
        if rc3 != CUDA_SUCCESS {
            return Err(format!(
                "{}; jit_error_log=\"{}\"",
                self.format_error(rc3, "cuLinkComplete"),
                err_log
            ));
        }
        if !err_log.is_empty() {
            return Err(format!("cuLinkComplete reported errors/warnings: {}", err_log));
        }
        Ok((cubin_bytes, info_log))
    }
}
