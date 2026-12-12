//! # C-ABI FFI Layer for GERu
//!
//! Provides a safe, panic-free C-compatible foreign function interface (FFI)
//! for multi-language integration (Python ctypes, Node.js N-API / FFI, C++, Go, C#):
//! - All public entry points wrap logic in `std::panic::catch_unwind`.
//! - Strict null-pointer and buffer bounds validation.
//! - Well-defined error codes and telemetry helpers.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

use crate::engine::{DevicePreference, EngineConfig, GeruEngine};

// Standard C-ABI Error Codes

/// Operation completed successfully.
pub const GERU_SUCCESS: i32 = 0;
/// One or more required pointer arguments were null.
pub const GERU_ERR_NULL_PTR: i32 = -1;
/// Text, path, or string parsing error.
pub const GERU_ERR_PARSE_ERROR: i32 = -2;
/// Runtime engine or numerical execution failure.
pub const GERU_ERR_ENGINE_ERROR: i32 = -3;
/// Input arguments were null, unaligned, or out of valid bounds.
pub const GERU_ERR_INVALID_INPUT: i32 = -4;

/// C-compatible error code enumeration.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GeruErrorCode {
    Success = 0,
    NullPtr = -1,
    ParseError = -2,
    EngineError = -3,
    InvalidInput = -4,
}

static VERSION_C_STR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static BACKEND_CPU_C_STR: &[u8] = b"CPU\0";
static BACKEND_CUDA_C_STR: &[u8] = b"CUDA\0";
static BACKEND_VULKAN_C_STR: &[u8] = b"Vulkan\0";
static MSG_SUCCESS: &[u8] = b"Success\0";
static MSG_NULL_PTR: &[u8] = b"Null pointer argument\0";
static MSG_PARSE_ERROR: &[u8] = b"Parse or format error\0";
static MSG_ENGINE_ERROR: &[u8] = b"Engine runtime error\0";
static MSG_INVALID_INPUT: &[u8] = b"Invalid input argument or bounds\0";
static MSG_UNKNOWN: &[u8] = b"Unknown error code\0";

static EMPTY_C_STR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

#[inline]
fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    if let Ok(c_str) = CString::new(sanitized) {
        let _ = LAST_ERROR.try_with(|slot| *slot.borrow_mut() = c_str);
    }
}

#[inline]
fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if !slot.borrow().as_bytes().is_empty() {
            *slot.borrow_mut() = CString::default();
        }
    });
}

// Compile-time guarantee that `GeruEngine` remains `Send` behind `GeruEngineHandle`'s Mutex.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<GeruEngine>();
};

// Version and Diagnostics

/// Returns the library version string (null-terminated UTF-8).
#[no_mangle]
pub extern "C" fn geru_version() -> *const c_char {
    VERSION_C_STR.as_ptr() as *const c_char
}

/// Returns a human-readable description for a GERu error code.
#[no_mangle]
pub extern "C" fn geru_error_message(code: i32) -> *const c_char {
    match code {
        GERU_SUCCESS => MSG_SUCCESS.as_ptr() as *const c_char,
        GERU_ERR_NULL_PTR => MSG_NULL_PTR.as_ptr() as *const c_char,
        GERU_ERR_PARSE_ERROR => MSG_PARSE_ERROR.as_ptr() as *const c_char,
        GERU_ERR_ENGINE_ERROR => MSG_ENGINE_ERROR.as_ptr() as *const c_char,
        GERU_ERR_INVALID_INPUT => MSG_INVALID_INPUT.as_ptr() as *const c_char,
        _ => MSG_UNKNOWN.as_ptr() as *const c_char,
    }
}

/// Returns the most recent detailed error message recorded on the calling thread
/// (null-terminated UTF-8 string; empty string `""` if no error occurred on this thread).
///
/// Backed by thread-local storage (`LAST_ERROR`) to eliminate cross-thread data races
/// and pointer invalidation; valid until the next GERu FFI call on the same thread.
#[no_mangle]
pub extern "C" fn geru_last_error_message() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| slot.borrow().as_ptr())
        .unwrap_or(EMPTY_C_STR.as_ptr() as *const c_char)
}

// Similarity & Scoring Kernels

/// Computes calibrated binary relevance probability P(relevant | q, d) = exp(z_yes) / (exp(z_yes) + exp(z_no)) in (0.0, 1.0).
///
/// Panic-free and numerically stable across all inputs.
#[no_mangle]
pub extern "C" fn geru_compute_rerank_score(z_yes: f32, z_no: f32) -> f32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::rerank::compute_rerank_probability(z_yes, z_no)
    }));
    result.unwrap_or(0.5)
}

/// Computes cosine similarity between two unit float vectors across the C boundary.
///
/// Returns 0.0 if any pointer is null, unaligned, or `len == 0` or exceeds `isize::MAX`.
#[no_mangle]
pub extern "C" fn geru_cosine_similarity(a: *const f32, b: *const f32, len: usize) -> f32 {
    let max_len = isize::MAX as usize / std::mem::size_of::<f32>();
    if a.is_null()
        || b.is_null()
        || len == 0
        || len > max_len
        || (a as usize) % std::mem::align_of::<f32>() != 0
        || (b as usize) % std::mem::align_of::<f32>() != 0
    {
        return 0.0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `a` for `len` elements.
        let slice_a = unsafe { std::slice::from_raw_parts(a, len) };
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `b` for `len` elements.
        let slice_b = unsafe { std::slice::from_raw_parts(b, len) };
        crate::embedding::cosine_similarity_f32(slice_a, slice_b)
    }));
    result.unwrap_or(0.0)
}

/// Computes normalized Hamming similarity between two 1-bit packed binary vectors:
/// `similarity = 1.0 - (2.0 * distance / dim)`.
///
/// Returns 0.0 if any pointer is null, unaligned, or `dim == 0` or overflows bounds.
#[no_mangle]
pub extern "C" fn geru_hamming_similarity(a: *const u64, b: *const u64, dim: usize) -> f32 {
    let max_words = isize::MAX as usize / std::mem::size_of::<u64>();
    if a.is_null()
        || b.is_null()
        || dim == 0
        || (a as usize) % std::mem::align_of::<u64>() != 0
        || (b as usize) % std::mem::align_of::<u64>() != 0
    {
        return 0.0;
    }
    let num_words = dim.div_ceil(64);
    if num_words > max_words {
        return 0.0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `a` for `num_words` elements.
        let slice_a = unsafe { std::slice::from_raw_parts(a, num_words) };
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `b` for `num_words` elements.
        let slice_b = unsafe { std::slice::from_raw_parts(b, num_words) };
        crate::embedding::hamming_similarity_binary(slice_a, slice_b, dim)
    }));
    result.unwrap_or(0.0)
}

/// Computes raw Hamming distance between two 1-bit packed binary vectors using hardware POPCNT.
///
/// Returns 0 if any pointer is null, unaligned, or `dim == 0` or overflows bounds.
#[no_mangle]
pub extern "C" fn geru_hamming_distance(a: *const u64, b: *const u64, dim: usize) -> u32 {
    let max_words = isize::MAX as usize / std::mem::size_of::<u64>();
    if a.is_null()
        || b.is_null()
        || dim == 0
        || (a as usize) % std::mem::align_of::<u64>() != 0
        || (b as usize) % std::mem::align_of::<u64>() != 0
    {
        return 0;
    }
    let num_words = dim.div_ceil(64);
    if num_words > max_words {
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `a` for `num_words` elements (64-bit Hamming words).
        let slice_a = unsafe { std::slice::from_raw_parts(a, num_words) };
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `b` for `num_words` elements (64-bit Hamming words).
        let slice_b = unsafe { std::slice::from_raw_parts(b, num_words) };
        crate::embedding::hamming_distance_binary(slice_a, slice_b, dim)
    }));
    result.unwrap_or(0)
}

/// Computes INT8 dot product similarity multiplied by scale factors.
///
/// Returns 0.0 if any pointer is null, unaligned, `len == 0`, or lengths overflow.
#[no_mangle]
pub extern "C" fn geru_dot_similarity_int8(
    a: *const i8,
    a_scale: f32,
    b: *const i8,
    b_scale: f32,
    len: usize,
) -> f32 {
    let max_len = isize::MAX as usize / std::mem::size_of::<i8>();
    if a.is_null()
        || b.is_null()
        || len == 0
        || len > max_len
        || (a as usize) % std::mem::align_of::<i8>() != 0
        || (b as usize) % std::mem::align_of::<i8>() != 0
        || !a_scale.is_finite()
        || !b_scale.is_finite()
    {
        return 0.0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `a` for `len` elements (`i8` dot product).
        let slice_a = unsafe { std::slice::from_raw_parts(a, len) };
        // SAFETY: C ABI boundary: caller provides valid, aligned pointer `b` for `len` elements (`i8` dot product).
        let slice_b = unsafe { std::slice::from_raw_parts(b, len) };
        crate::embedding::dot_similarity_int8(slice_a, a_scale, slice_b, b_scale)
    }));
    result.unwrap_or(0.0)
}

// Engine Lifecycle & Inference Functions

/// Opaque wrapper struct holding an instantiated thread-safe `GeruEngine` instance.
pub struct GeruEngineHandle {
    pub engine: Mutex<GeruEngine>,
}

/// Device preference constants for [`GeruOpenOptions::device_preference`].
pub const GERU_DEVICE_AUTO: i32 = 0;
pub const GERU_DEVICE_CPU: i32 = 1;
pub const GERU_DEVICE_GPU: i32 = 2;
pub const GERU_DEVICE_CUDA: i32 = 3;
pub const GERU_DEVICE_VULKAN: i32 = 4;

/// Extended engine open options for [`geru_engine_open`].
///
/// Foreign callers should obtain defaults via [`geru_open_options_default`] before modifying fields.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GeruOpenOptions {
    /// Must equal `size_of::<GeruOpenOptions>()` for forward ABI validation.
    pub struct_size: usize,
    /// Host RAM ceiling in MiB (`0` means `auto` / `None` in C `GeruOpenOptions`, whereas CLI
    /// `--max-ram-mb 0` rejects `0`; positive values enforce a strict MiB ceiling on CPU
    /// working set or GPU host overhead + Tier-2 pinned RAM).
    pub max_ram_mb: u64,
    /// Process-total GPU VRAM ceiling in MiB (`0` means `auto` / `None` in C `GeruOpenOptions`,
    /// whereas CLI `--max-vram-mb 0` rejects `0`; positive values enforce `Some(max_vram_mb)`).
    pub max_vram_mb: u64,
    /// Worker thread count (`0` keeps the runtime default physical-core count).
    pub num_threads: usize,
    /// Optional GPU streaming ring lookahead slots (`0` leaves default; otherwise clamped to `2..=8`).
    pub stream_slots: usize,
    /// Device preference (`GERU_DEVICE_AUTO`, `_CPU`, `_GPU`, `_CUDA`, `_VULKAN`).
    pub device_preference: i32,
    /// Non-zero fails loudly if CUDA is unavailable instead of falling back to Vulkan/CPU.
    pub strict_cuda: i32,
    /// Non-zero permits full GPU residency to exceed dedicated VRAM into shared host memory (`0` = `false`).
    pub allow_shared_vram: i32,
    /// Non-zero forces pure-s32 All-Row (`GpuTcI8Row` + `H_128`) repack/execution.
    pub fast_per_row: i32,
    /// Non-zero enables opt-in SmoothQuant `W_down` + F16/`amax` SwiGLU-to-`row_m128` bridge
    /// (implies `fast_per_row = true`).
    pub fast_per_row_smooth_wdown: i32,
    /// Optional NUL-terminated GPU device selector (`"0"`, `"1"`, or UUID); NULL leaves automatic.
    pub gpu_device: *const c_char,
}

/// GPU memory and layer-residency snapshot exposed via [`geru_engine_get_gpu_memory_stats`].
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct GeruGpuMemoryStats {
    pub resident_layers_vram_bytes: u64,
    pub allocated_vram_bytes: u64,
    pub peak_vram_mib: f64,
    pub total_vram_mib: f64,
    pub pinned_layer_count: usize,
    pub pinned_ram_layer_count: usize,
    pub nvme_stream_layer_count: usize,
    pub stream_slot_count: usize,
    pub is_resident: i32,
}

/// Returns default [`GeruOpenOptions`] initialized for safe cross-FFI use.
#[no_mangle]
pub extern "C" fn geru_open_options_default() -> GeruOpenOptions {
    GeruOpenOptions {
        struct_size: std::mem::size_of::<GeruOpenOptions>(),
        max_ram_mb: 0,
        max_vram_mb: 0,
        num_threads: 0,
        stream_slots: 0,
        device_preference: GERU_DEVICE_AUTO,
        strict_cuda: 0,
        allow_shared_vram: 0,
        fast_per_row: 0,
        fast_per_row_smooth_wdown: 0,
        gpu_device: std::ptr::null(),
    }
}

#[inline]
fn geru_error_from_err(err: &crate::error::GeruError) -> i32 {
    match err {
        crate::error::GeruError::InvalidConfig(_) => GERU_ERR_INVALID_INPUT,
        _ => GERU_ERR_ENGINE_ERROR,
    }
}

fn open_engine_with_config(
    model_path: *const c_char,
    out_handle: *mut *mut c_void,
    fn_name: &str,
    config: EngineConfig,
) -> i32 {
    // SAFETY: C ABI boundary: caller owns a NUL-terminated string valid for the call duration.
    let c_str = unsafe { CStr::from_ptr(model_path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(format!("{fn_name}: invalid UTF-8 model_path: {e}"));
            return GERU_ERR_PARSE_ERROR;
        }
    };
    match GeruEngine::open(path_str, config) {
        Ok(engine) => {
            let handle = Box::into_raw(Box::new(GeruEngineHandle {
                engine: Mutex::new(engine),
            }));
            // SAFETY: Caller provides writable `out_handle` pointer.
            unsafe {
                std::ptr::write_unaligned(out_handle, handle as *mut c_void);
            }
            clear_last_error();
            GERU_SUCCESS
        }
        Err(e) => {
            set_last_error(format!("{fn_name} failed: {e}"));
            geru_error_from_err(&e)
        }
    }
}

fn validate_struct_size(options: *const GeruOpenOptions) -> Result<GeruOpenOptions, (i32, String)> {
    // SAFETY: Caller guarantees readable `struct_size` prefix and valid struct matching that size.
    let struct_size = unsafe { std::ptr::read_unaligned(options as *const usize) };
    if struct_size != std::mem::size_of::<GeruOpenOptions>() {
        return Err((
            GERU_ERR_INVALID_INPUT,
            format!(
                "geru_engine_open: invalid struct_size {} (expected {})",
                struct_size,
                std::mem::size_of::<GeruOpenOptions>(),
            ),
        ));
    }
    // SAFETY: Size verified to cover full `GeruOpenOptions`.
    Ok(unsafe { std::ptr::read_unaligned(options) })
}

fn resolve_open_options_to_config(options: *const GeruOpenOptions) -> Result<EngineConfig, (i32, String)> {
    let opts = validate_struct_size(options)?;
    let device = match opts.device_preference {
        GERU_DEVICE_AUTO => DevicePreference::Auto,
        GERU_DEVICE_CPU => DevicePreference::Cpu,
        GERU_DEVICE_GPU => DevicePreference::Gpu,
        GERU_DEVICE_CUDA => DevicePreference::Cuda,
        GERU_DEVICE_VULKAN => DevicePreference::Vulkan,
        other => {
            return Err((
                GERU_ERR_INVALID_INPUT,
                format!("geru_engine_open: invalid device_preference {other}"),
            ));
        }
    };
    let mut config = EngineConfig::default();
    if opts.num_threads > 0 {
        config.num_threads = opts.num_threads;
    }
    config.max_ram_mb = (opts.max_ram_mb > 0).then_some(opts.max_ram_mb);
    config.device = device;
    config.max_vram_mb = (opts.max_vram_mb > 0).then_some(opts.max_vram_mb);
    if opts.stream_slots > 0 {
        config.stream_slots = Some(opts.stream_slots);
    }
    if opts.strict_cuda != 0 {
        config.strict_cuda = true;
    }
    if opts.allow_shared_vram != 0 {
        config.allow_shared_vram = true;
    }
    if opts.fast_per_row != 0 {
        config.fast_per_row = true;
    }
    if opts.fast_per_row_smooth_wdown != 0 {
        config.fast_per_row = true;
        config.fast_per_row_smooth_wdown = true;
    }
    if !opts.gpu_device.is_null() {
        // SAFETY: Non-null NUL-terminated selector provided by foreign caller for the call duration.
        let sel_str = match unsafe { CStr::from_ptr(opts.gpu_device) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                return Err((
                    GERU_ERR_INVALID_INPUT,
                    format!("geru_engine_open: invalid UTF-8 gpu_device: {e}"),
                ));
            }
        };
        if !sel_str.trim().is_empty() {
            if let Err(e) = crate::types::GpuDeviceSelector::parse(sel_str) {
                return Err((
                    GERU_ERR_INVALID_INPUT,
                    format!(
                        "geru_engine_open: invalid gpu_device '{}': {e}",
                        geru_format::sanitize_for_terminal(sel_str)
                    ),
                ));
            }
            config.gpu_device = Some(sel_str.to_string());
        }
    }
    Ok(config)
}

/// Opens an unmodified GGUF or `.geru` model from disk and returns an opaque engine handle pointer.
///
/// Pass `options = NULL` for [`EngineConfig::default()`], or a pointer to a [`GeruOpenOptions`]
/// struct initialized via [`geru_open_options_default`].
#[no_mangle]
pub extern "C" fn geru_engine_open(
    model_path: *const c_char,
    options: *const GeruOpenOptions,
    out_handle: *mut *mut c_void,
) -> i32 {
    if model_path.is_null() || out_handle.is_null() {
        set_last_error("geru_engine_open: null pointer argument");
        return GERU_ERR_NULL_PTR;
    }
    if (out_handle as usize) % std::mem::align_of::<*mut c_void>() != 0 {
        set_last_error("geru_engine_open: unaligned out_handle pointer");
        return GERU_ERR_INVALID_INPUT;
    }
    if !options.is_null() && (options as usize) % std::mem::align_of::<GeruOpenOptions>() != 0 {
        set_last_error("geru_engine_open: unaligned options pointer");
        return GERU_ERR_INVALID_INPUT;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let config = if options.is_null() {
            EngineConfig::default()
        } else {
            match resolve_open_options_to_config(options) {
                Ok(cfg) => cfg,
                Err((code, msg)) => {
                    set_last_error(msg);
                    return code;
                }
            }
        };
        open_engine_with_config(model_path, out_handle, "geru_engine_open", config)
    }));
    result.unwrap_or_else(|_| {
        set_last_error("geru_engine_open: caught panic across FFI boundary");
        GERU_ERR_ENGINE_ERROR
    })
}

/// Returns the static NUL-terminated backend label (`"CPU"`, `"CUDA"`, or `"Vulkan"`), or null on error.
#[no_mangle]
pub extern "C" fn geru_engine_active_backend(handle: *mut c_void) -> *const c_char {
    if handle.is_null() || (handle as usize) % std::mem::align_of::<GeruEngineHandle>() != 0 {
        return std::ptr::null();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Valid opaque handle from `geru_engine_open`.
        let engine_handle = unsafe { &*(handle as *const GeruEngineHandle) };
        let Ok(engine) = engine_handle.engine.lock() else {
            return std::ptr::null();
        };
        match engine.active_backend() {
            "CUDA" => BACKEND_CUDA_C_STR.as_ptr() as *const c_char,
            "Vulkan" => BACKEND_VULKAN_C_STR.as_ptr() as *const c_char,
            _ => BACKEND_CPU_C_STR.as_ptr() as *const c_char,
        }
    }));
    result.unwrap_or(std::ptr::null())
}

/// Queries GPU VRAM and layer residency statistics on an active GPU engine handle.
#[no_mangle]
pub extern "C" fn geru_engine_get_gpu_memory_stats(
    handle: *mut c_void,
    out_stats: *mut GeruGpuMemoryStats,
) -> i32 {
    if handle.is_null() || out_stats.is_null() {
        set_last_error("geru_engine_get_gpu_memory_stats: null pointer argument");
        return GERU_ERR_NULL_PTR;
    }
    if (handle as usize) % std::mem::align_of::<GeruEngineHandle>() != 0 {
        set_last_error("geru_engine_get_gpu_memory_stats: unaligned handle pointer");
        return GERU_ERR_INVALID_INPUT;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Valid opaque handle from `geru_engine_open`.
        let engine_handle = unsafe { &*(handle as *const GeruEngineHandle) };
        let mut engine = match engine_handle.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                set_last_error("geru_engine_get_gpu_memory_stats: engine mutex poisoned");
                return GERU_ERR_ENGINE_ERROR;
            }
        };
        let Some(ms) = engine.gpu_memory_stats() else {
            set_last_error("geru_engine_get_gpu_memory_stats: engine is running on CPU");
            return GERU_ERR_INVALID_INPUT;
        };
        let out = GeruGpuMemoryStats {
            resident_layers_vram_bytes: ms.resident_layers_vram_bytes,
            allocated_vram_bytes: ms.allocated_vram_bytes,
            peak_vram_mib: ms.peak_vram_mib,
            total_vram_mib: ms.total_vram_mib,
            pinned_layer_count: ms.pinned_layer_count,
            pinned_ram_layer_count: ms.pinned_ram_layer_count,
            nvme_stream_layer_count: ms.nvme_stream_layer_count,
            stream_slot_count: ms.stream_slot_count,
            is_resident: i32::from(ms.is_resident),
        };
        // SAFETY: Caller guarantees writable `out_stats` buffer.
        unsafe {
            std::ptr::write_unaligned(out_stats, out);
        }
        clear_last_error();
        GERU_SUCCESS
    }));
    result.unwrap_or_else(|_| {
        set_last_error("geru_engine_get_gpu_memory_stats: caught panic across FFI boundary");
        GERU_ERR_ENGINE_ERROR
    })
}

/// Encodes input text into a dense float vector, copying up to `max_out_len` elements into `out_fp32`
/// and reporting the actual written dimension in `*out_written_len`.
#[no_mangle]
pub extern "C" fn geru_engine_embed(
    handle: *mut c_void,
    text: *const c_char,
    mrl_dim: usize,
    out_fp32: *mut f32,
    max_out_len: usize,
    out_written_len: *mut usize,
) -> i32 {
    if handle.is_null() || text.is_null() || out_fp32.is_null() || out_written_len.is_null() {
        set_last_error("geru_engine_embed: null pointer argument");
        return GERU_ERR_NULL_PTR;
    }
    let max_len = isize::MAX as usize / std::mem::size_of::<f32>();
    if (out_fp32 as usize) % std::mem::align_of::<f32>() != 0
        || (out_written_len as usize) % std::mem::align_of::<usize>() != 0
        || (handle as usize) % std::mem::align_of::<GeruEngineHandle>() != 0
        || max_out_len > max_len
    {
        set_last_error("geru_engine_embed: unaligned pointer or max_out_len out of bounds");
        return GERU_ERR_INVALID_INPUT;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: C ABI boundary: the foreign caller owns a NUL-terminated string valid for the call duration.
        let c_str = unsafe { CStr::from_ptr(text) };
        let text_str = match c_str.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("geru_engine_embed: invalid UTF-8 text: {e}"));
                return GERU_ERR_PARSE_ERROR;
            }
        };

        // SAFETY: opaque handle came from the library itself (same constructor created it); cast back to the engine reference for the call duration, all mutation behind the handle's Mutex.
        let engine_handle = unsafe { &*(handle as *const GeruEngineHandle) };
        let mut engine = match engine_handle.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                set_last_error("geru_engine_embed: engine mutex poisoned");
                return GeruErrorCode::EngineError as i32;
            }
        };

        let original_mrl = engine.config.mrl_dim;
        if mrl_dim > 0 {
            engine.config.mrl_dim = Some(mrl_dim);
        }

        let embed_res = engine.embed(text_str);
        engine.config.mrl_dim = original_mrl;

        match embed_res {
            Ok((emb, _flops)) => {
                if max_out_len < emb.fp32.len() {
                    set_last_error(format!(
                        "geru_engine_embed: max_out_len ({}) < embedding length ({})",
                        max_out_len,
                        emb.fp32.len()
                    ));
                    return GERU_ERR_INVALID_INPUT;
                }
                let copy_len = emb.fp32.len();
                // SAFETY: FFI boundary contract documented on the exported C function (pointer validity + NUL termination + handle lifetime guaranteed by the foreign caller).
                unsafe {
                    std::ptr::copy_nonoverlapping(emb.fp32.as_ptr(), out_fp32, copy_len);
                    std::ptr::write_unaligned(out_written_len, copy_len);
                }
                clear_last_error();
                GERU_SUCCESS
            }
            Err(e) => {
                set_last_error(format!("geru_engine_embed failed: {e}"));
                geru_error_from_err(&e)
            }
        }
    }));
    result.unwrap_or_else(|_| {
        set_last_error("geru_engine_embed: caught panic across FFI boundary");
        GERU_ERR_ENGINE_ERROR
    })
}

/// Evaluates cross-encoder relevance for a query and document pair, writing the calibrated probability in `*out_score`.
#[no_mangle]
pub extern "C" fn geru_engine_rerank(
    handle: *mut c_void,
    instruct: *const c_char,
    query: *const c_char,
    doc: *const c_char,
    out_score: *mut f32,
) -> i32 {
    if handle.is_null() || query.is_null() || doc.is_null() || out_score.is_null() {
        set_last_error("geru_engine_rerank: null pointer argument");
        return GERU_ERR_NULL_PTR;
    }
    if (out_score as usize) % std::mem::align_of::<f32>() != 0
        || (handle as usize) % std::mem::align_of::<GeruEngineHandle>() != 0
    {
        set_last_error("geru_engine_rerank: unaligned pointer argument");
        return GERU_ERR_INVALID_INPUT;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let instruct_str = if instruct.is_null() {
            ""
        } else {
            // SAFETY: C ABI boundary: the foreign caller owns a NUL-terminated string valid for the call duration.
            match unsafe { CStr::from_ptr(instruct) }.to_str() {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(format!("geru_engine_rerank: invalid UTF-8 instruct: {e}"));
                    return GERU_ERR_PARSE_ERROR;
                }
            }
        };
        // SAFETY: C ABI boundary: the foreign caller owns a NUL-terminated string valid for the call duration.
        let query_str = match unsafe { CStr::from_ptr(query) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("geru_engine_rerank: invalid UTF-8 query: {e}"));
                return GERU_ERR_PARSE_ERROR;
            }
        };
        // SAFETY: C ABI boundary: `doc` points to a NUL-terminated C string valid for the call duration.
        let doc_str = match unsafe { CStr::from_ptr(doc) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("geru_engine_rerank: invalid UTF-8 doc: {e}"));
                return GERU_ERR_PARSE_ERROR;
            }
        };

        // SAFETY: opaque handle came from the library itself (same constructor created it); cast back to the engine reference for the call duration, all mutation behind the handle's Mutex.
        let engine_handle = unsafe { &*(handle as *const GeruEngineHandle) };
        let mut engine = match engine_handle.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                set_last_error("geru_engine_rerank: engine mutex poisoned");
                return GeruErrorCode::EngineError as i32;
            }
        };

        match engine.rerank_single(instruct_str, query_str, doc_str) {
            Ok(score) => {
                // SAFETY: FFI boundary contract documented on the exported C function (pointer validity + NUL termination + handle lifetime guaranteed by the foreign caller).
                unsafe {
                    std::ptr::write_unaligned(out_score, score);
                }
                clear_last_error();
                GERU_SUCCESS
            }
            Err(e) => {
                set_last_error(format!("geru_engine_rerank failed: {e}"));
                geru_error_from_err(&e)
            }
        }
    }));
    result.unwrap_or_else(|_| {
        set_last_error("geru_engine_rerank: caught panic across FFI boundary");
        GERU_ERR_ENGINE_ERROR
    })
}

/// Frees an engine handle allocated by `geru_engine_open`.
#[no_mangle]
pub extern "C" fn geru_engine_free(handle: *mut c_void) {
    if !handle.is_null() {
        if (handle as usize) % std::mem::align_of::<GeruEngineHandle>() != 0 {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: FFI boundary contract documented on the exported C function (pointer validity + NUL termination + handle lifetime guaranteed by the foreign caller).
            unsafe {
                let _ = Box::from_raw(handle as *mut GeruEngineHandle);
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_open_options_keep_auto_memory_budgets() {
        let opts = geru_open_options_default();
        assert_eq!(opts.max_ram_mb, 0);
        assert_eq!(opts.max_vram_mb, 0);
        assert_eq!(opts.allow_shared_vram, 0);
        assert_eq!(opts.fast_per_row_smooth_wdown, 0);
        let cfg_default = resolve_open_options_to_config(&opts).unwrap();
        assert_eq!(cfg_default.max_ram_mb, None);
        assert_eq!(cfg_default.max_vram_mb, None);
        assert!(!cfg_default.allow_shared_vram);

        let mut capped_opts = opts;
        capped_opts.max_ram_mb = 512;
        capped_opts.num_threads = 2;
        let cfg_capped = resolve_open_options_to_config(&capped_opts).unwrap();
        assert_eq!(cfg_capped.max_ram_mb, Some(512));
        assert_eq!(cfg_capped.num_threads, 2);
    }

    #[test]
    fn open_options_validation_and_field_mapping() {
        let opts = geru_open_options_default();
        assert_eq!(opts.struct_size, std::mem::size_of::<GeruOpenOptions>());
        assert_eq!(opts.max_ram_mb, 0);
        assert_eq!(opts.max_vram_mb, 0);
        assert_eq!(opts.strict_cuda, 0);
        assert_eq!(opts.allow_shared_vram, 0);
        assert_eq!(opts.fast_per_row, 0);
        assert_eq!(opts.fast_per_row_smooth_wdown, 0);
        assert!(opts.gpu_device.is_null());

        let dummy_model = std::ffi::CString::new("nonexistent_c_api_probe.geru").unwrap();
        let mut out_handle: *mut c_void = std::ptr::null_mut();

        // Invalid struct_size (including any smaller legacy size) -> GERU_ERR_INVALID_INPUT
        let mut bad_size_opts = opts;
        bad_size_opts.struct_size = 4;
        assert_eq!(
            geru_engine_open(dummy_model.as_ptr(), &bad_size_opts, &mut out_handle),
            GERU_ERR_INVALID_INPUT
        );

        // Unaligned options pointer -> GERU_ERR_INVALID_INPUT
        if std::mem::align_of::<GeruOpenOptions>() > 1 {
            let unaligned_ptr = ((&opts as *const GeruOpenOptions) as usize + 1) as *const GeruOpenOptions;
            assert_eq!(
                geru_engine_open(dummy_model.as_ptr(), unaligned_ptr, &mut out_handle),
                GERU_ERR_INVALID_INPUT
            );
        }

        // Invalid gpu_device UTF-8 -> GERU_ERR_INVALID_INPUT
        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let mut bad_utf8_opts = opts;
        bad_utf8_opts.gpu_device = bad_utf8.as_ptr() as *const c_char;
        assert_eq!(
            geru_engine_open(dummy_model.as_ptr(), &bad_utf8_opts, &mut out_handle),
            GERU_ERR_INVALID_INPUT
        );

        // Invalid gpu_device selector string -> GERU_ERR_INVALID_INPUT
        let bad_sel = std::ffi::CString::new("gpu-not-a-valid-selector").unwrap();
        let mut bad_sel_opts = opts;
        bad_sel_opts.gpu_device = bad_sel.as_ptr();
        assert_eq!(
            geru_engine_open(dummy_model.as_ptr(), &bad_sel_opts, &mut out_handle),
            GERU_ERR_INVALID_INPUT
        );

        // Clean options with memory ceilings + allow_shared_vram map directly into EngineConfig.
        let mut custom_opts = opts;
        custom_opts.device_preference = GERU_DEVICE_GPU;
        custom_opts.max_ram_mb = 2048;
        custom_opts.max_vram_mb = 1024;
        custom_opts.allow_shared_vram = 1;
        custom_opts.num_threads = 4;
        custom_opts.stream_slots = 3;
        let custom_cfg = resolve_open_options_to_config(&custom_opts).unwrap();
        assert_eq!(custom_cfg.device, DevicePreference::Gpu);
        assert_eq!(custom_cfg.max_ram_mb, Some(2048));
        assert_eq!(custom_cfg.max_vram_mb, Some(1024));
        assert!(custom_cfg.allow_shared_vram);
        assert_eq!(custom_cfg.num_threads, 4);
        assert_eq!(custom_cfg.stream_slots, Some(3));

        // Zero max_ram_mb / max_vram_mb / allow_shared_vram resolve to auto (None) / false.
        let default_cfg = resolve_open_options_to_config(&opts).unwrap();
        assert_eq!(default_cfg.max_ram_mb, None);
        assert_eq!(default_cfg.max_vram_mb, None);
        assert!(!default_cfg.allow_shared_vram);

        // fast_per_row=1 with fast_per_row_smooth_wdown=0 preserves fast_per_row without enabling smooth_wdown.
        let mut fpr_opts = opts;
        fpr_opts.fast_per_row = 1;
        let fpr_cfg = resolve_open_options_to_config(&fpr_opts).unwrap();
        assert!(fpr_cfg.fast_per_row);
        assert!(!fpr_cfg.fast_per_row_smooth_wdown);

        // fast_per_row_smooth_wdown=1 sets both fast_per_row and fast_per_row_smooth_wdown.
        let mut smooth_opts = opts;
        smooth_opts.fast_per_row_smooth_wdown = 1;
        let smooth_cfg = resolve_open_options_to_config(&smooth_opts).unwrap();
        assert!(smooth_cfg.fast_per_row);
        assert!(smooth_cfg.fast_per_row_smooth_wdown);

        // GeruError::InvalidConfig maps to GERU_ERR_INVALID_INPUT; other errors map to GERU_ERR_ENGINE_ERROR.
        assert_eq!(
            geru_error_from_err(&crate::error::GeruError::InvalidConfig("bad budget".into())),
            GERU_ERR_INVALID_INPUT
        );
        assert_eq!(
            geru_error_from_err(&crate::error::GeruError::Custom("runtime error".into())),
            GERU_ERR_ENGINE_ERROR
        );
    }
}
