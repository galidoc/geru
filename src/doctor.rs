// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Hardware, ISA, OS memory, GPU driver/API, benchmark-tooling, and `.geru` container
//! pre-flight diagnostics (`geru --doctor`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_char, c_void, CStr};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use geru_format::{
    GeneralMetadataSpec, GeruContainerView, GeruKvValue, GpuModalitySpec, HEADER_MAGIC,
    LAYOUT_GPU_FAST_ROW, LAYOUT_GPU_FAST_ROW_SMOOTH, LAYOUT_GROUP128_STRICT,
    LAYOUT_UNIFIED_FAST_ROW,
};
use serde::Serialize;

use crate::fs_util::{display_repo_relative, exclusive_read_open};
use crate::gguf::GgufModel;
use crate::gpu::cuda_backend::CudaContext;
use crate::gpu::cuda_sys::{
    CUdeviceptr, CUstream, CudaApi, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
};
use crate::gpu::memory::GpuBuffer;
use crate::gpu::pipelines::FallbackGemmPc;
use crate::gpu::ptx_kernels::{gemm_tc_dyn_smem_bytes_for_profile, GEMM_I8_TC_M64_CFG};
use crate::gpu::vk_sys::{
    vk_check, PfnVkCreateInstance, VkApplicationInfo, VkCommandBuffer, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo, VkExtensionProperties,
    VkFence, VkFenceCreateInfo, VkInstance, VkInstanceCreateInfo, VkMemoryBarrier,
    VkPhysicalDevice, VkPhysicalDeviceCooperativeMatrixFeaturesKHR, VkPhysicalDeviceFeatures,
    VkPhysicalDeviceFeatures2, VkPhysicalDeviceIDProperties, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceMemoryProperties2, VkPhysicalDeviceProperties2, VkPhysicalDevicePropertiesRaw,
    VkPhysicalDeviceVulkan11Properties, VkPhysicalDeviceVulkan12Features,
    VkPhysicalDeviceVulkan13Features, VkSubmitInfo, VulkanLib, InstanceFns,
    VK_ACCESS_HOST_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_API_VERSION_1_3,
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS,
    VK_TRUE,
};
use crate::gpu::{query_vram_usage, VulkanContext};
use crate::kernels::{
    has_avx2, has_avx512bf16, has_avx512bw, has_avx512dq, has_avx512f, has_avx512vl,
    has_avx512vnni, has_avx512vnni_vl, has_avxvnni, has_f16c, has_fma, matmul_row_tiled,
};
use crate::memory::MemoryMappedModel;
use crate::quant::f32_to_f16;
use crate::requant::{
    gpu_tc_i8_group128_payload_len_checked, q8_0_payload_len_checked,
    requant_f16_tensor_into, requant_f32_tensor_to_gpu_tc_i8_group128_into,
};
use crate::telemetry::detect_cpu_brand_string;
use crate::types::{DevicePreference, GgmlType, GpuDeviceSelector};

pub const EXIT_SUPPORTED: i32 = 0;
pub const EXIT_WARNING: i32 = 2;
pub const EXIT_UNSUPPORTED: i32 = 3;
const MIN_RECOMMENDED_VULKAN_VRAM_MIB: f64 = 1024.0;

#[derive(Debug, Clone, Default)]
pub struct DoctorOptions {
    pub self_test: bool,
    pub json: bool,
    pub device: DevicePreference,
    pub model_path: Option<PathBuf>,
}

fn vulkan_effective_vram_mib(g: &VulkanGpuDeviceInfo) -> f64 {
    if g.free_vram_mib > 0.0 {
        g.free_vram_mib
    } else {
        g.dedicated_vram_mib
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OsProbeReport {
    pub os_name: String,
    pub os_version: String,
    pub os_build: String,
    pub arch: String,
    pub runtime_env: String,
    pub is_virtualized: bool,
    pub virtualization_detail: Option<String>,
    pub build_profile: String,
    pub gpu_driver_mode: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CpuProbeReport {
    pub brand: String,
    pub sockets: usize,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx_vnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
    pub avx512bf16: bool,
    pub avx512vnni_vl: bool,
    pub isa_tier: String,
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryProbeReport {
    pub total_phys_gib: f64,
    pub avail_phys_gib: f64,
    pub total_commit_gib: f64,
    pub avail_commit_gib: f64,
    pub commit_headroom_gib: f64,
    pub memlock_limit: String,
    pub memlock_ok: bool,
    pub low_ram_warning: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CudaGpuDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub sm_version: String,
    pub sm_supported: bool,
    pub sm_count: i32,
    pub l2_cache_mib: f64,
    pub total_vram_mib: f64,
    pub free_vram_mib: f64,
    pub driver_model: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VulkanGpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vendor_id: u32,
    pub api_version: String,
    pub subgroup_size: u32,
    pub has_coopmat: bool,
    pub has_mem_budget_ext: bool,
    pub dedicated_vram_mib: f64,
    pub free_vram_mib: f64,
    pub ready: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuProbeReport {
    pub cuda_loader_present: bool,
    pub cuda_driver_api_version: Option<i32>,
    pub cuda_driver_api_supported: bool,
    pub nvml_loader_present: bool,
    pub nvml_driver_version: Option<String>,
    pub cuda_gpus: Vec<CudaGpuDeviceInfo>,
    pub vulkan_loader_present: bool,
    pub vulkan_gpus: Vec<VulkanGpuDeviceInfo>,
    pub apple_metal_status: String,
    pub amd_rocm_status: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelfTestResult {
    pub backend: String,
    pub ran: bool,
    pub passed: bool,
    pub max_abs_delta: Option<f64>,
    pub elapsed_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelfTestReport {
    pub requested: bool,
    pub passed: bool,
    pub results: Vec<SelfTestResult>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelCheckReport {
    pub requested: bool,
    pub path: Option<String>,
    pub format: Option<String>,
    pub valid: bool,
    pub error: Option<String>,
    pub model_name: Option<String>,
    pub geru_layout: Option<String>,
    pub layout_status: String,
    pub upgrade_hint: Option<String>,
    pub support_status: String,
    pub file_size_mib: f64,
    pub est_layers_vram_mib: Option<f64>,
    pub fit_recommendation: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendedConfigReport {
    pub recommended_device: String,
    pub smt_enabled: bool,
    pub threads_per_core: usize,
    pub cpu_max_worker_cap: usize,
    pub recommended_cpu_threads: usize,
    pub recommended_profile_threads: usize,
    pub recommended_memory_budget: String,
    pub smt_guidance: String,
    pub profiler_headroom_note: String,
    pub suggested_run_cmd: String,
    pub suggested_bench_cmd: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub status: String,
    pub exit_code: i32,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub build: crate::diagnostics::BuildInfo,
    pub os: OsProbeReport,
    pub cpu: CpuProbeReport,
    pub memory: MemoryProbeReport,
    pub gpu: GpuProbeReport,
    pub self_test: SelfTestReport,
    pub model: ModelCheckReport,
    pub recommended_config: RecommendedConfigReport,
    pub fingerprint: Vec<String>,
}

pub fn run_doctor(opts: &DoctorOptions) -> i32 {
    let report = collect_doctor_report(opts);
    if opts.json {
        print_doctor_json(&report);
    } else {
        print_doctor_human(&report);
    }
    report.exit_code
}

pub fn collect_doctor_report(opts: &DoctorOptions) -> DoctorReport {
    let mut warnings = Vec::new();
    let mut errors = Vec::new();

    let cpu = probe_cpu();
    if !cpu.supported {
        errors.push(format!(
            "Unsupported CPU ISA on {}: requires AVX2 + FMA (found AVX2={}, FMA={})",
            std::env::consts::ARCH,
            cpu.avx2,
            cpu.fma
        ));
    }

    let gpu = probe_gpus();
    let gpu_driver_mode = gpu
        .cuda_gpus
        .first()
        .map(|g| g.driver_model.clone())
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "N/A".to_string()
            } else {
                "Linux Native".to_string()
            }
        });

    let os = probe_os(gpu_driver_mode);
    if os.build_profile != "release" {
        warnings.push("GERu binary was built in debug profile; rebuild with --release for production throughput.".to_string());
    }
    if os.is_virtualized {
        let hint = os
            .virtualization_detail
            .as_deref()
            .unwrap_or("virtualized environment");
        warnings.push(format!(
            "Virtualized/guest environment detected ({}); host timings and direct PCIe telemetry may be throttled.",
            hint
        ));
    }

    let memory = probe_memory();
    if memory.low_ram_warning {
        warnings.push(format!(
            "Low available host physical RAM ({:.2} GiB free); GERu will stream within `--max-ram-mb auto` (or pass `--max-ram-mb <MiB>` to enforce a strict ceiling).",
            memory.avail_phys_gib
        ));
    }

    if gpu.cuda_loader_present {
        if let Some(ver) = gpu.cuda_driver_api_version {
            if !gpu.cuda_driver_api_supported {
                warnings.push(format!(
                    "CUDA Driver API version {} < 11050 (11.5); update NVIDIA driver for full PTX support.",
                    ver
                ));
            }
        }
    }

    let self_test = if opts.self_test {
        run_self_tests(&cpu, &gpu, opts.device)
    } else {
        SelfTestReport {
            requested: false,
            passed: true,
            results: Vec::new(),
        }
    };
    if opts.self_test && !self_test.passed {
        let cpu_st_passed = self_test
            .results
            .iter()
            .any(|r| r.ran && r.passed && r.backend.to_ascii_lowercase().contains("cpu"));
        let best_vk_vram = gpu
            .vulkan_gpus
            .iter()
            .filter(|g| g.ready)
            .map(vulkan_effective_vram_mib)
            .fold(0.0f64, f64::max);
        for r in self_test.results.iter().filter(|r| r.ran && !r.passed) {
            if opts.device == DevicePreference::Auto
                && cpu_st_passed
                && r.backend.to_ascii_lowercase().contains("vulkan")
                && best_vk_vram < MIN_RECOMMENDED_VULKAN_VRAM_MIB
            {
                warnings.push(format!(
                    "Optional low-VRAM Vulkan iGPU ({:.0} MiB) self-test failed on {} ({}); falling back to CPU.",
                    best_vk_vram, r.backend, r.detail
                ));
            } else {
                errors.push(format!("Self-test failed on {}: {}", r.backend, r.detail));
            }
        }
    }

    let model = if let Some(ref path) = opts.model_path {
        check_model_file(path, &memory, &gpu)
    } else {
        ModelCheckReport {
            requested: false,
            path: None,
            format: None,
            valid: true,
            error: None,
            model_name: None,
            geru_layout: None,
            layout_status: "not_requested".to_string(),
            upgrade_hint: None,
            support_status: "not_requested".to_string(),
            file_size_mib: 0.0,
            est_layers_vram_mib: None,
            fit_recommendation: None,
        }
    };

    if opts.model_path.is_some() {
        if !model.valid {
            errors.push(
                model
                    .error
                    .clone()
                    .unwrap_or_else(|| "Model container validation failed".to_string()),
            );
        } else {
            if model.layout_status == "missing" {
                warnings.push(format!(
                    "Container lacks `{}` metadata; {}",
                    geru_format::keys::GERU_LAYOUT,
                    model
                        .upgrade_hint
                        .as_deref()
                        .unwrap_or("re-pack with `geru-pack convert`")
                ));
            }
            if model.support_status == "Experimental" {
                warnings.push(format!(
                    "Model '{}' is outside the validated pre-release model list (harrier-oss-v1-0.6b, Qwen3-Embedding-4B, Qwen3-Embedding-8B) -> Experimental.",
                    model.model_name.as_deref().unwrap_or("unknown")
                ));
            }
            if let Some(ref rec) = model.fit_recommendation {
                if rec.contains("Warning:") {
                    warnings.push(rec.clone());
                }
            }
        }
    }

    let (status, exit_code) = if !errors.is_empty() {
        ("UNSUPPORTED / INCOMPATIBLE".to_string(), EXIT_UNSUPPORTED)
    } else if !warnings.is_empty() {
        ("FALLBACK / WARNING".to_string(), EXIT_WARNING)
    } else {
        ("SUPPORTED".to_string(), EXIT_SUPPORTED)
    };

    let build = crate::diagnostics::build_info();
    let recommended_config =
        compute_recommended_config_for_device(&os, &cpu, &memory, &gpu, &self_test, opts.device);
    let fingerprint = build_fingerprint(&status, &build, &os, &cpu, &memory, &gpu, &model, &self_test);

    DoctorReport {
        status,
        exit_code,
        warnings,
        errors,
        build,
        os,
        cpu,
        memory,
        gpu,
        self_test,
        model,
        recommended_config,
        fingerprint,
    }
}

fn build_fingerprint(
    status: &str,
    build: &crate::diagnostics::BuildInfo,
    os: &OsProbeReport,
    cpu: &CpuProbeReport,
    memory: &MemoryProbeReport,
    gpu: &GpuProbeReport,
    model: &ModelCheckReport,
    self_test: &SelfTestReport,
) -> Vec<String> {
    let l1 = format!(
        "GERu Doctor Verdict : {} | v{} ({}) | Profile={} | Arch={} | Env={}",
        status,
        geru_format::sanitize_for_terminal(&build.version),
        geru_format::sanitize_for_terminal(&build.git_sha),
        os.build_profile,
        os.arch,
        os.runtime_env
    );
    let l2 = format!(
        "OS & Driver         : {} {} (build {}) | GPU Mode={}",
        geru_format::sanitize_for_terminal(&os.os_name),
        geru_format::sanitize_for_terminal(&os.os_version),
        geru_format::sanitize_for_terminal(&os.os_build),
        geru_format::sanitize_for_terminal(&os.gpu_driver_mode)
    );
    let l3 = format!(
        "CPU & RAM           : {} ({}S/{}C/{}T, {}) | RAM {:.1}/{:.1} GiB free",
        geru_format::sanitize_for_terminal(&cpu.brand),
        cpu.sockets,
        cpu.physical_cores,
        cpu.logical_threads,
        geru_format::sanitize_for_terminal(&cpu.isa_tier),
        memory.avail_phys_gib,
        memory.total_phys_gib
    );
    let cuda_summary = if let Some(g) = gpu.cuda_gpus.first() {
        format!(
            "CUDA x{} ({} {}, {} MiB)",
            gpu.cuda_gpus.len(),
            geru_format::sanitize_for_terminal(&g.name),
            geru_format::sanitize_for_terminal(&g.sm_version),
            g.total_vram_mib.round() as u64
        )
    } else {
        "CUDA=none".to_string()
    };
    let vk_summary = if let Some(v) = gpu.vulkan_gpus.first() {
        format!(
            "Vulkan x{} ({}, API {}, sg={})",
            gpu.vulkan_gpus.len(),
            geru_format::sanitize_for_terminal(&v.name),
            geru_format::sanitize_for_terminal(&v.api_version),
            v.subgroup_size
        )
    } else {
        "Vulkan=none".to_string()
    };
    let l4 = format!(
        "GPUs                : {} | {} | NVML={}",
        cuda_summary,
        vk_summary,
        geru_format::sanitize_for_terminal(gpu.nvml_driver_version.as_deref().unwrap_or("none"))
    );
    let st_label = if !self_test.requested {
        "not-run".to_string()
    } else if self_test.passed {
        format!("PASS ({})", self_test.results.len())
    } else {
        "FAIL".to_string()
    };
    let model_label = if !model.requested {
        "none".to_string()
    } else {
        format!(
            "{} [layout={}, {}]",
            geru_format::sanitize_for_terminal(model.model_name.as_deref().unwrap_or("unknown")),
            geru_format::sanitize_for_terminal(model.geru_layout.as_deref().unwrap_or("missing")),
            geru_format::sanitize_for_terminal(&model.support_status)
        )
    };
    let l5 = format!(
        "Checks              : SelfTest={} | Model={}",
        st_label, model_label
    );
    vec![l1, l2, l3, l4, l5]
}

fn probe_os(gpu_driver_mode: String) -> OsProbeReport {
    let arch = std::env::consts::ARCH.to_string();
    let build_profile = if cfg!(debug_assertions) {
        "debug".to_string()
    } else {
        "release".to_string()
    };

    #[cfg(windows)]
    {
        let (os_name, os_version, os_build) = windows_os_version();
        let (is_virt, virt_detail) = detect_windows_guest_vm();
        let runtime_env = if is_virt {
            "vm".to_string()
        } else {
            "bare-metal".to_string()
        };
        OsProbeReport {
            os_name,
            os_version,
            os_build,
            arch,
            runtime_env,
            is_virtualized: is_virt,
            virtualization_detail: virt_detail,
            build_profile,
            gpu_driver_mode,
        }
    }

    #[cfg(not(windows))]
    {
        let proc_ver = std::fs::read_to_string("/proc/version").unwrap_or_default();
        let os_release = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
        let os_name = parse_os_release_field(&os_release, "PRETTY_NAME")
            .or_else(|| parse_os_release_field(&os_release, "NAME"))
            .unwrap_or_else(|| std::env::consts::OS.to_string());
        let os_version = parse_os_release_field(&os_release, "VERSION_ID")
            .unwrap_or_else(|| "unknown".to_string());
        let os_build = proc_ver
            .split_whitespace()
            .nth(2)
            .unwrap_or("unknown")
            .to_string();

        let lower_ver = proc_ver.to_ascii_lowercase();
        let cgroup = std::fs::read_to_string("/proc/1/cgroup")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let is_wsl = lower_ver.contains("microsoft")
            || lower_ver.contains("wsl")
            || std::env::var_os("WSL_DISTRO_NAME").is_some();
        let is_container = Path::new("/.dockerenv").exists()
            || Path::new("/run/.containerenv").exists()
            || cgroup.contains("docker")
            || cgroup.contains("kubepods")
            || cgroup.contains("containerd");

        let (runtime_env, is_virt, virt_detail) = if is_wsl && is_container {
            (
                "wsl2-container".to_string(),
                true,
                Some("WSL2 + container runtime".to_string()),
            )
        } else if is_wsl {
            ("wsl2".to_string(), true, Some("WSL2 (/proc/version)".to_string()))
        } else if is_container {
            (
                "container".to_string(),
                true,
                Some("Container (/.dockerenv or cgroup)".to_string()),
            )
        } else {
            ("bare-metal".to_string(), false, None)
        };

        OsProbeReport {
            os_name,
            os_version,
            os_build,
            arch,
            runtime_env,
            is_virtualized: is_virt,
            virtualization_detail: virt_detail,
            build_profile,
            gpu_driver_mode,
        }
    }
}

#[cfg(not(windows))]
fn parse_os_release_field(content: &str, key: &str) -> Option<String> {
    let prefix = format!("{}=", key);
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(&prefix) {
            return Some(rest.trim().trim_matches('"').to_string());
        }
    }
    None
}

#[cfg(windows)]
fn windows_os_version() -> (String, String, String) {
    #[repr(C)]
    struct OsVersionInfoW {
        dw_os_version_info_size: u32,
        dw_major_version: u32,
        dw_minor_version: u32,
        dw_build_number: u32,
        dw_platform_id: u32,
        sz_csd_version: [u16; 128],
    }
    type PfnRtlGetVersion = unsafe extern "system" fn(*mut OsVersionInfoW) -> i32;

    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    let ntdll_w: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: `ntdll.dll` is permanently loaded in every Win32 process; `RtlGetVersion` takes a sized `OSVERSIONINFOW`.
    unsafe {
        let h = GetModuleHandleW(ntdll_w.as_ptr());
        if !h.is_null() {
            if let Some(proc_fn) = GetProcAddress(h, c"RtlGetVersion".as_ptr().cast::<u8>()) {
                let rtl_get_version: PfnRtlGetVersion = std::mem::transmute(proc_fn);
                let mut info: OsVersionInfoW = std::mem::zeroed();
                info.dw_os_version_info_size = std::mem::size_of::<OsVersionInfoW>() as u32;
                if rtl_get_version(&mut info) == 0 {
                    let name = if info.dw_major_version == 10 && info.dw_build_number >= 22000 {
                        "Windows 11"
                    } else if info.dw_major_version == 10 {
                        "Windows 10"
                    } else {
                        "Windows"
                    };
                    return (
                        name.to_string(),
                        format!("{}.{}", info.dw_major_version, info.dw_minor_version),
                        info.dw_build_number.to_string(),
                    );
                }
            }
        }
    }
    ("Windows".to_string(), "unknown".to_string(), "unknown".to_string())
}

#[cfg(windows)]
fn detect_windows_guest_vm() -> (bool, Option<String>) {
    // Windows 11 with Core Isolation / WSL2 enabled sets CPUID leaf 1 ECX[31] (`hypervisor`)
    // with leaf 0x40000000 vendor `"Microsoft Hv"` on the root partition. Flag ONLY explicit
    // non-Microsoft guest hypervisors so bare-metal Windows hosts cleanly pass with exit 0.
    #[cfg(target_arch = "x86_64")]
    {
        let l1 = std::arch::x86_64::__cpuid(1);
        if (l1.ecx & (1u32 << 31)) != 0 {
            let hv = std::arch::x86_64::__cpuid(0x4000_0000);
            let mut vendor = [0u8; 12];
            vendor[0..4].copy_from_slice(&hv.ebx.to_le_bytes());
            vendor[4..8].copy_from_slice(&hv.ecx.to_le_bytes());
            vendor[8..12].copy_from_slice(&hv.edx.to_le_bytes());
            let vstr = String::from_utf8_lossy(&vendor);
            let trimmed = vstr.trim_end_matches('\0').trim();
            if matches!(
                trimmed,
                "KVMKVMKVM" | "VMwareVMware" | "VBoxVBoxVBox" | "XenVMMXenVMM" | "TCGTCGTCGTCG"
            ) {
                return (true, Some(format!("CPUID hypervisor '{}'", trimmed)));
            }
        }
    }
    (false, None)
}

/// Returns the detected CPU ISA tier label for the host without full topology probing.
pub fn detect_cpu_isa_tier() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = has_avx2();
        let fma = has_fma();
        let f16c = has_f16c();
        let avx512f = has_avx512f();
        let avx512bw = has_avx512bw();
        let avx512dq = has_avx512dq();
        let avx512vnni_vl = has_avx512vnni_vl();
        if avx512vnni_vl && avx512f && avx512bw && avx512dq {
            "AVX-512 Primary".to_string()
        } else if avx2 && fma && f16c {
            "AVX2+FMA Supported".to_string()
        } else if avx2 && fma {
            "AVX2+FMA Supported (no F16C)".to_string()
        } else {
            "Unsupported".to_string()
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if std::env::consts::ARCH == "aarch64" {
            "AArch64 NEON Supported".to_string()
        } else {
            format!("{} Supported", std::env::consts::ARCH)
        }
    }
}

fn probe_cpu() -> CpuProbeReport {
    let brand = detect_cpu_brand_string();
    let logical_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let (sockets, physical_cores) = detect_cpu_topology(logical_threads);
    let physical_cores = physical_cores.max(1).min(logical_threads);

    let avx2 = has_avx2();
    let fma = has_fma();
    let f16c = has_f16c();
    let avx_vnni = has_avxvnni();
    let avx512f = has_avx512f();
    let avx512bw = has_avx512bw();
    let avx512dq = has_avx512dq();
    let avx512vl = has_avx512vl();
    let avx512vnni = has_avx512vnni();
    let avx512bf16 = has_avx512bf16();
    let avx512vnni_vl = has_avx512vnni_vl();

    let isa_tier = detect_cpu_isa_tier();
    #[cfg(target_arch = "x86_64")]
    let supported = isa_tier != "Unsupported";
    #[cfg(not(target_arch = "x86_64"))]
    let supported = true;

    CpuProbeReport {
        brand,
        sockets,
        physical_cores,
        logical_threads,
        avx2,
        fma,
        f16c,
        avx_vnni,
        avx512f,
        avx512bw,
        avx512dq,
        avx512vl,
        avx512vnni,
        avx512bf16,
        avx512vnni_vl,
        isa_tier,
        supported,
    }
}

pub fn detect_cpu_topology(logical_fallback: usize) -> (usize, usize) {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformationEx(
                relationship_type: u32,
                buffer: *mut u8,
                returned_length: *mut u32,
            ) -> i32;
        }
        const RELATION_PROCESSOR_CORE: u32 = 0;
        const RELATION_PROCESSOR_PACKAGE: u32 = 3;
        const RELATION_ALL: u32 = 0xffff;

        let mut len: u32 = 0;
        // SAFETY: First call queries required buffer byte length with null pointer.
        unsafe {
            let _ = GetLogicalProcessorInformationEx(RELATION_ALL, ptr::null_mut(), &mut len);
        }
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            // SAFETY: Buffer has exact byte capacity returned above.
            let ok = unsafe {
                GetLogicalProcessorInformationEx(RELATION_ALL, buf.as_mut_ptr(), &mut len)
            };
            if ok != 0 {
                let mut off = 0usize;
                let total = (len as usize).min(buf.len());
                let mut cores = 0usize;
                let mut sockets = 0usize;
                while off + 8 <= total {
                    let rel = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                    let sz = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
                    if sz < 8 || off + sz > total {
                        break;
                    }
                    if rel == RELATION_PROCESSOR_CORE {
                        cores += 1;
                    } else if rel == RELATION_PROCESSOR_PACKAGE {
                        sockets += 1;
                    }
                    off += sz;
                }
                if cores > 0 {
                    return (sockets.max(1), cores);
                }
            }
        }
        (1, (logical_fallback / 2).max(1))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut sockets = std::collections::BTreeSet::new();
            let mut cores = std::collections::BTreeSet::new();
            let mut cur_phys = String::from("0");
            let mut cur_core = None::<String>;
            for line in cpuinfo.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    if let Some(cid) = cur_core.take() {
                        sockets.insert(cur_phys.clone());
                        cores.insert((cur_phys.clone(), cid));
                    }
                    cur_phys = String::from("0");
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim();
                    let val = v.trim().to_string();
                    if key == "physical id" {
                        cur_phys = val;
                    } else if key == "core id" {
                        cur_core = Some(val);
                    }
                }
            }
            if let Some(cid) = cur_core.take() {
                sockets.insert(cur_phys.clone());
                cores.insert((cur_phys, cid));
            }
            if !cores.is_empty() {
                return (sockets.len().max(1), cores.len());
            }
        }
        (1, (logical_fallback / 2).max(1))
    }

    #[cfg(target_os = "macos")]
    {
        (1, (logical_fallback / 2).max(1))
    }
}

fn probe_memory() -> MemoryProbeReport {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualLock, VirtualUnlock, MEM_COMMIT, MEM_RELEASE,
            MEM_RESERVE, PAGE_READWRITE,
        };
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        // SAFETY: `MEMORYSTATUSEX` is a plain C struct initialized with `dwLength` before `GlobalMemoryStatusEx`.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: Initialized `dwLength` as required by Win32 `GlobalMemoryStatusEx`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };

        let (total_phys, avail_phys, total_commit, avail_commit) = if ok != 0 {
            (
                status.ullTotalPhys,
                status.ullAvailPhys,
                status.ullTotalPageFile,
                status.ullAvailPageFile,
            )
        } else {
            (0, 0, 0, 0)
        };

        // Smoke-check a dedicated 4 KiB page for `VirtualLock` capability without perturbing heap/stack.
        // SAFETY: Allocates, locks, unlocks, and immediately frees one private 4 KiB R/W page.
        let (memlock_ok, memlock_limit) = unsafe {
            let page = VirtualAlloc(ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if page.is_null() {
                (false, "VirtualAlloc failed".to_string())
            } else {
                let locked = VirtualLock(page, 4096) != 0;
                if locked {
                    let _ = VirtualUnlock(page, 4096);
                }
                let _ = VirtualFree(page, 0, MEM_RELEASE);
                if locked {
                    (true, "Available (working-set dynamic quota)".to_string())
                } else {
                    (false, "Restricted (working-set quota limit)".to_string())
                }
            }
        };

        let total_phys_gib = total_phys as f64 / GIB;
        let avail_phys_gib = avail_phys as f64 / GIB;
        let total_commit_gib = total_commit as f64 / GIB;
        let avail_commit_gib = avail_commit as f64 / GIB;
        let commit_headroom_gib = avail_commit_gib;
        let low_ram_warning = avail_phys > 0 && avail_phys < 512 * 1024 * 1024;

        MemoryProbeReport {
            total_phys_gib,
            avail_phys_gib,
            total_commit_gib,
            avail_commit_gib,
            commit_headroom_gib,
            memlock_limit,
            memlock_ok,
            low_ram_warning,
        }
    }

    #[cfg(not(windows))]
    {
        let content = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let parse_kib = |key: &str| -> Option<u64> {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix(key) {
                    let num = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())?;
                    return Some(num * 1024);
                }
            }
            None
        };
        let total_phys = parse_kib("MemTotal:").unwrap_or(0);
        let avail_phys = parse_kib("MemAvailable:")
            .or_else(|| parse_kib("MemFree:"))
            .unwrap_or(0);
        let commit_limit = parse_kib("CommitLimit:").unwrap_or(total_phys);
        let committed_as = parse_kib("Committed_AS:").unwrap_or(0);
        let avail_commit = commit_limit.saturating_sub(committed_as);

        let (memlock_ok, memlock_limit) = {
            #[cfg(unix)]
            {
                let mut rl = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                // SAFETY: Valid `rlimit` out-pointer for `RLIMIT_MEMLOCK`.
                let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
                if rc == 0 {
                    if rl.rlim_cur == libc::RLIM_INFINITY {
                        (true, "unlimited".to_string())
                    } else if rl.rlim_cur >= 64 * 1024 * 1024 {
                        (
                            true,
                            format!("{:.1} MiB", rl.rlim_cur as f64 / (1024.0 * 1024.0)),
                        )
                    } else {
                        (
                            false,
                            format!("{} KiB (soft limit; optional for GERu)", rl.rlim_cur / 1024),
                        )
                    }
                } else {
                    (false, "unknown".to_string())
                }
            }
            #[cfg(not(unix))]
            {
                (false, "unknown".to_string())
            }
        };

        let low_ram_warning = avail_phys > 0 && avail_phys < 512 * 1024 * 1024;
        MemoryProbeReport {
            total_phys_gib: total_phys as f64 / GIB,
            avail_phys_gib: avail_phys as f64 / GIB,
            total_commit_gib: commit_limit as f64 / GIB,
            avail_commit_gib: avail_commit as f64 / GIB,
            commit_headroom_gib: avail_commit as f64 / GIB,
            memlock_limit,
            memlock_ok,
            low_ram_warning,
        }
    }
}

struct NvmlMetaProbe {
    driver_version: Option<String>,
    uuid_to_driver_model: Vec<([u8; 16], String)>,
}

fn probe_nvml_metadata() -> Option<NvmlMetaProbe> {
    type PfnNvmlInitV2 = unsafe extern "C" fn() -> i32;
    type PfnNvmlShutdown = unsafe extern "C" fn() -> i32;
    type PfnNvmlSystemGetDriverVersion = unsafe extern "C" fn(*mut c_char, u32) -> i32;
    type PfnNvmlDeviceGetCountV2 = unsafe extern "C" fn(*mut u32) -> i32;
    type PfnNvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type PfnNvmlDeviceGetUuid = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
    #[cfg(windows)]
    type PfnNvmlDeviceGetDriverModel =
        unsafe extern "C" fn(*mut c_void, *mut u32, *mut u32) -> i32;

    struct NvmlProbeGuard {
        handle: *mut c_void,
        shutdown: Option<PfnNvmlShutdown>,
    }
    impl Drop for NvmlProbeGuard {
        fn drop(&mut self) {
            if let Some(shut) = self.shutdown {
                // SAFETY: `nvmlInit_v2` succeeded earlier on this handle.
                unsafe {
                    let _ = shut();
                }
            }
            if !self.handle.is_null() {
                #[cfg(windows)]
                // SAFETY: `self.handle` is a valid `LoadLibrary` module handle freed once in `Drop`.
                unsafe {
                    use windows_sys::Win32::Foundation::FreeLibrary;
                    let _ = FreeLibrary(self.handle);
                }
                #[cfg(unix)]
                // SAFETY: `self.handle` is a valid `dlopen` handle closed once in `Drop`.
                unsafe {
                    libc::dlclose(self.handle);
                }
            }
        }
    }

    #[cfg(windows)]
    // SAFETY: `nvml.dll` is loaded from System32 once and NVML C symbols match their typedefs; `guard` frees/shuts down on exit.
    unsafe {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        let h = crate::fs_util::load_windows_system32_dll("nvml.dll")?;
        let mut guard = NvmlProbeGuard {
            handle: h,
            shutdown: None,
        };
        let init: PfnNvmlInitV2 =
            std::mem::transmute(GetProcAddress(h, c"nvmlInit_v2".as_ptr().cast::<u8>())?);
        if init() != 0 {
            return None;
        }
        guard.shutdown =
            GetProcAddress(h, c"nvmlShutdown".as_ptr().cast::<u8>()).map(|f| std::mem::transmute(f));
        let drv_ver =
            GetProcAddress(h, c"nvmlSystemGetDriverVersion".as_ptr().cast::<u8>()).and_then(|f| {
                let fn_drv: PfnNvmlSystemGetDriverVersion = std::mem::transmute(f);
                let mut buf = [0 as c_char; 96];
                if fn_drv(buf.as_mut_ptr(), buf.len() as u32) == 0 {
                    buf[buf.len() - 1] = 0;
                    Some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().trim().to_string())
                } else {
                    None
                }
            });
        let mut models = Vec::new();
        if let (Some(f_cnt), Some(f_hdl), Some(f_uuid), Some(f_dm)) = (
            GetProcAddress(h, c"nvmlDeviceGetCount_v2".as_ptr().cast::<u8>()),
            GetProcAddress(h, c"nvmlDeviceGetHandleByIndex_v2".as_ptr().cast::<u8>()),
            GetProcAddress(h, c"nvmlDeviceGetUUID".as_ptr().cast::<u8>()),
            GetProcAddress(h, c"nvmlDeviceGetDriverModel".as_ptr().cast::<u8>()),
        ) {
            let get_cnt: PfnNvmlDeviceGetCountV2 = std::mem::transmute(f_cnt);
            let get_hdl: PfnNvmlDeviceGetHandleByIndexV2 = std::mem::transmute(f_hdl);
            let get_uuid: PfnNvmlDeviceGetUuid = std::mem::transmute(f_uuid);
            let get_dm: PfnNvmlDeviceGetDriverModel = std::mem::transmute(f_dm);
            let mut cnt = 0u32;
            if get_cnt(&mut cnt) == 0 {
                for idx in 0..cnt {
                    let mut dev = ptr::null_mut();
                    if get_hdl(idx, &mut dev) == 0 && !dev.is_null() {
                        let mut ubuf = [0 as c_char; 96];
                        if get_uuid(dev, ubuf.as_mut_ptr(), ubuf.len() as u32) == 0 {
                            ubuf[ubuf.len() - 1] = 0;
                            let s = CStr::from_ptr(ubuf.as_ptr()).to_string_lossy();
                            if let Ok(GpuDeviceSelector::Uuid(u)) =
                                GpuDeviceSelector::parse(s.trim())
                            {
                                let mut cur = 0u32;
                                let mut pend = 0u32;
                                let label = if get_dm(dev, &mut cur, &mut pend) == 0 {
                                    match cur {
                                        0 => "WDDM".to_string(),
                                        1 => "TCC".to_string(),
                                        _ => format!("Model({})", cur),
                                    }
                                } else {
                                    "WDDM".to_string()
                                };
                                models.push((u, label));
                            }
                        }
                    }
                }
            }
        }
        Some(NvmlMetaProbe {
            driver_version: drv_ver,
            uuid_to_driver_model: models,
        })
    }

    #[cfg(unix)]
    // SAFETY: `libnvidia-ml.so.1` is opened with `RTLD_LOCAL` and NUL-terminated NVML symbol names; `guard` ensures `dlclose`/shutdown.
    unsafe {
        let h = libc::dlopen(
            b"libnvidia-ml.so.1\0".as_ptr() as *const c_char,
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        );
        if h.is_null() {
            return None;
        }
        let mut guard = NvmlProbeGuard {
            handle: h,
            shutdown: None,
        };
        let p_init = libc::dlsym(h, b"nvmlInit_v2\0".as_ptr() as *const c_char);
        if p_init.is_null() {
            return None;
        }
        let init: PfnNvmlInitV2 = std::mem::transmute(p_init);
        if init() != 0 {
            return None;
        }
        let p_shut = libc::dlsym(h, b"nvmlShutdown\0".as_ptr() as *const c_char);
        if !p_shut.is_null() {
            guard.shutdown = Some(std::mem::transmute(p_shut));
        }
        let p_drv = libc::dlsym(h, b"nvmlSystemGetDriverVersion\0".as_ptr() as *const c_char);
        let drv_ver = if !p_drv.is_null() {
            let fn_drv: PfnNvmlSystemGetDriverVersion = std::mem::transmute(p_drv);
            let mut buf = [0 as c_char; 96];
            if fn_drv(buf.as_mut_ptr(), buf.len() as u32) == 0 {
                buf[buf.len() - 1] = 0;
                Some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().trim().to_string())
            } else {
                None
            }
        } else {
            None
        };
        let _ = (
            libc::dlsym(h, b"nvmlDeviceGetCount_v2\0".as_ptr() as *const c_char)
                as *const PfnNvmlDeviceGetCountV2,
            libc::dlsym(h, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr() as *const c_char)
                as *const PfnNvmlDeviceGetHandleByIndexV2,
            libc::dlsym(h, b"nvmlDeviceGetUUID\0".as_ptr() as *const c_char)
                as *const PfnNvmlDeviceGetUuid,
        );
        Some(NvmlMetaProbe {
            driver_version: drv_ver,
            uuid_to_driver_model: Vec::new(),
        })
    }
}

fn probe_gpus() -> GpuProbeReport {
    let nvml_meta = probe_nvml_metadata();
    let nvml_loader_present = nvml_meta.is_some();
    let nvml_driver_version = nvml_meta.as_ref().and_then(|m| m.driver_version.clone());

    let (cuda_loader_present, cuda_driver_api_version, cuda_gpus) = probe_cuda_gpus(nvml_meta.as_ref());
    let cuda_driver_api_supported = cuda_driver_api_version.is_some_and(|v| v >= 11050);

    let (vulkan_loader_present, vulkan_gpus) = probe_vulkan_gpus();

    GpuProbeReport {
        cuda_loader_present,
        cuda_driver_api_version,
        cuda_driver_api_supported,
        nvml_loader_present,
        nvml_driver_version,
        cuda_gpus,
        vulkan_loader_present,
        vulkan_gpus,
        apple_metal_status: "Not Implemented Yet".to_string(),
        amd_rocm_status: "Not Implemented Yet".to_string(),
    }
}

fn probe_cuda_gpus(nvml_meta: Option<&NvmlMetaProbe>) -> (bool, Option<i32>, Vec<CudaGpuDeviceInfo>) {
    let Ok(api) = CudaApi::load() else {
        return (false, None, Vec::new());
    };
    let mut drv_ver = 0i32;
    // SAFETY: `CudaApi::load` verified `cuDriverGetVersion` & `cuInit` function pointers.
    unsafe {
        if (api.cu_init)(0) != CUDA_SUCCESS {
            let _ = (api.cu_driver_get_version)(&mut drv_ver);
            return (true, (drv_ver > 0).then_some(drv_ver), Vec::new());
        }
        let _ = (api.cu_driver_get_version)(&mut drv_ver);
    }

    let mut count = 0i32;
    // SAFETY: `cuInit` succeeded above; querying device count & read-only properties.
    if unsafe { (api.cu_device_get_count)(&mut count) } != CUDA_SUCCESS || count <= 0 {
        return (true, (drv_ver > 0).then_some(drv_ver), Vec::new());
    }

    let mut out = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let mut dev = 0i32;
        // SAFETY: `cu_init` succeeded and `0 <= ordinal < count`; `dev` is valid stack storage.
        if unsafe { (api.cu_device_get)(&mut dev, ordinal) } != CUDA_SUCCESS {
            continue;
        }
        let mut name_buf = [0u8; 256];
        // SAFETY: `dev` is a valid CUDA device and `name_buf` is writable for `name_buf.len()` bytes.
        let name = if unsafe {
            (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as i32, dev)
        } == CUDA_SUCCESS
        {
            name_buf[name_buf.len() - 1] = 0;
            // SAFETY: Last byte is forced to NUL, guaranteeing a valid C string in `name_buf`.
            unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            format!("CUDA Device {}", ordinal)
        };

        let raw_uuid = api.device_uuid(dev);

        let cc_major = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let cc_minor = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        let sm_count = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(0);
        let l2_bytes = api
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(0)
            .max(0);
        let mut total_bytes = 0usize;
        // SAFETY: `dev` is a valid CUDA device and `total_bytes` is valid stack storage.
        let _ = unsafe { (api.cu_device_total_mem)(&mut total_bytes, dev) };
        let free_bytes = raw_uuid
            .and_then(|u| crate::gpu::vk_sys::NvmlMonitor::try_load_for_uuid(Some(&u)))
            .and_then(|nv| nv.query_vram_bytes())
            .map(|(_, _, free)| free)
            .unwrap_or(total_bytes as u64);

        let driver_model = raw_uuid
            .and_then(|u| {
                nvml_meta.and_then(|m| {
                    m.uuid_to_driver_model
                        .iter()
                        .find(|(mu, _)| *mu == u)
                        .map(|(_, dm)| dm.clone())
                })
            })
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    "WDDM".to_string()
                } else {
                    "Linux Native".to_string()
                }
            });

        let sm_supported =
            crate::gpu::cuda_backend::cuda_device_supports_imma(cc_major, cc_minor, &name);
        out.push(CudaGpuDeviceInfo {
            ordinal,
            name,
            sm_version: format!("sm_{}{}", cc_major, cc_minor),
            sm_supported,
            sm_count,
            l2_cache_mib: l2_bytes as f64 / (1024.0 * 1024.0),
            total_vram_mib: total_bytes as f64 / (1024.0 * 1024.0),
            free_vram_mib: free_bytes as f64 / (1024.0 * 1024.0),
            driver_model,
        });
    }

    (true, (drv_ver > 0).then_some(drv_ver), out)
}

fn vendor_label(vendor_id: u32) -> String {
    match vendor_id {
        0x10DE => "NVIDIA".to_string(),
        0x1002 => "AMD".to_string(),
        0x8086 => "Intel".to_string(),
        0x106B => "Apple".to_string(),
        other => format!("{:#06x}", other),
    }
}

fn probe_vulkan_gpus() -> (bool, Vec<VulkanGpuDeviceInfo>) {
    let Ok(lib) = VulkanLib::load() else {
        return (false, Vec::new());
    };
    // SAFETY: Core zero-layer Vulkan 1.3 instance creation & immediate teardown.
    unsafe {
        let Ok(create_inst) =
            lib.load_inst_fn::<PfnVkCreateInstance>(ptr::null_mut(), b"vkCreateInstance\0")
        else {
            return (true, Vec::new());
        };
        let app_name = b"GERuDoctor\0";
        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr() as *const c_char,
            applicationVersion: 1,
            pEngineName: app_name.as_ptr() as *const c_char,
            engineVersion: 1,
            apiVersion: VK_API_VERSION_1_3,
        };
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
        if create_inst(&inst_ci, ptr::null(), &mut instance) != VK_SUCCESS || instance.is_null() {
            return (true, Vec::new());
        }
        let Ok(inst_fns) = InstanceFns::load(&lib, instance) else {
            if let Ok(destroy) = lib.load_inst_fn::<crate::gpu::vk_sys::PfnVkDestroyInstance>(
                instance,
                b"vkDestroyInstance\0",
            ) {
                destroy(instance, ptr::null());
            }
            return (true, Vec::new());
        };

        let mut dev_count = 0u32;
        if (inst_fns.enumerate_physical_devices)(instance, &mut dev_count, ptr::null_mut())
            != VK_SUCCESS
            || dev_count == 0
        {
            (inst_fns.destroy_instance)(instance, ptr::null());
            return (true, Vec::new());
        }
        const VK_INCOMPLETE_CODE: i32 = 1;
        let mut pdevs: Vec<VkPhysicalDevice> = vec![ptr::null_mut(); dev_count as usize];
        let enum_res =
            (inst_fns.enumerate_physical_devices)(instance, &mut dev_count, pdevs.as_mut_ptr());
        if enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE_CODE {
            (inst_fns.destroy_instance)(instance, ptr::null());
            return (true, Vec::new());
        }
        let valid_devs = (dev_count as usize).min(pdevs.len());

        let mut gpus = Vec::with_capacity(valid_devs);
        for (idx, &pdev) in pdevs[..valid_devs].iter().enumerate() {
            if pdev.is_null() {
                continue;
            }
            let mut v11_props = VkPhysicalDeviceVulkan11Properties::default();
            let mut props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: (&mut v11_props as *mut VkPhysicalDeviceVulkan11Properties) as *mut c_void,
                properties: VkPhysicalDevicePropertiesRaw::default(),
            };
            (inst_fns.get_physical_device_properties2)(pdev, &mut props2);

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
                if ext_res == VK_SUCCESS || ext_res == VK_INCOMPLETE_CODE {
                    (ext_count as usize).min(exts.len())
                } else {
                    0
                }
            } else {
                0
            };
            let has_ext = |name: &str| -> bool {
                exts[..valid_exts].iter().any(|e| {
                    let bytes = std::slice::from_raw_parts(
                        e.extensionName.as_ptr() as *const u8,
                        e.extensionName.len(),
                    );
                    CStr::from_bytes_until_nul(bytes)
                        .ok()
                        .and_then(|cs| cs.to_str().ok())
                        .is_some_and(|s| s == name)
                })
            };
            let has_coopmat_ext = has_ext("VK_KHR_cooperative_matrix");
            let has_mem_budget_ext = has_ext("VK_EXT_memory_budget");

            let mut coop_feat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut v13_feat = VkPhysicalDeviceVulkan13Features::default();
            let mut v12_feat = VkPhysicalDeviceVulkan12Features {
                pNext: (&mut v13_feat as *mut VkPhysicalDeviceVulkan13Features) as *mut c_void,
                ..Default::default()
            };
            if has_coopmat_ext {
                v13_feat.pNext = (&mut coop_feat
                    as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                    as *mut c_void;
            }
            let mut feat2 = VkPhysicalDeviceFeatures2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                pNext: (&mut v12_feat as *mut VkPhysicalDeviceVulkan12Features) as *mut c_void,
                features: VkPhysicalDeviceFeatures::default(),
            };
            (inst_fns.get_physical_device_features2)(pdev, &mut feat2);

            let has_coopmat = has_coopmat_ext
                && coop_feat.cooperativeMatrix != 0
                && v12_feat.vulkanMemoryModel != 0
                && v12_feat.vulkanMemoryModelDeviceScope != 0;

            let ready = props2.properties.apiVersion >= VK_API_VERSION_1_3
                && crate::gpu::is_supported_vulkan_subgroup_size(v11_props.subgroupSize)
                && crate::gpu::has_required_vulkan_subgroup_ops(
                    v11_props.subgroupSupportedStages,
                    v11_props.subgroupSupportedOperations,
                )
                && feat2.features.shader_int64()
                && feat2.features.shader_int16()
                && v12_feat.shaderInt8 != 0
                && v12_feat.shaderFloat16 != 0
                && v12_feat.scalarBlockLayout != 0
                && v12_feat.storageBuffer8BitAccess != 0
                && v12_feat.timelineSemaphore != 0
                && v12_feat.bufferDeviceAddress != 0
                && v13_feat.shaderIntegerDotProduct != 0;

            let mut mp2 = VkPhysicalDeviceMemoryProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                pNext: ptr::null_mut(),
                memoryProperties: VkPhysicalDeviceMemoryProperties::default(),
            };
            (inst_fns.get_physical_device_memory_properties2)(pdev, &mut mp2);

            let (total_vram, used_vram, budget_free) =
                query_vram_usage(&inst_fns, pdev, &mp2.memoryProperties, has_mem_budget_ext, None);
            let free_vram = if budget_free > 0 {
                budget_free
            } else {
                total_vram.saturating_sub(used_vram)
            };

            let api_v = props2.properties.apiVersion;
            let ver_str = format!(
                "{}.{}.{}",
                (api_v >> 22) & 0x7f,
                (api_v >> 12) & 0x3ff,
                api_v & 0xfff
            );

            gpus.push(VulkanGpuDeviceInfo {
                index: idx,
                name: props2.properties.device_name_string(),
                vendor: vendor_label(props2.properties.vendorID),
                vendor_id: props2.properties.vendorID,
                api_version: ver_str,
                subgroup_size: v11_props.subgroupSize,
                has_coopmat,
                has_mem_budget_ext,
                dedicated_vram_mib: total_vram as f64 / (1024.0 * 1024.0),
                free_vram_mib: free_vram as f64 / (1024.0 * 1024.0),
                ready,
            });
        }

        // Keep `VkPhysicalDeviceIDProperties` linked in imports/warnings cleanly unused-free.
        let _ = VkPhysicalDeviceIDProperties::default();
        (inst_fns.destroy_instance)(instance, ptr::null());
        (true, gpus)
    }
}

fn synthetic_128x128_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    const N: usize = 128;
    const SCALE: f32 = 1.0 / 256.0; // Exact power of 2 in both f32 and f16
    let mut x = vec![0.0f32; N * N];
    let mut w = vec![0.0f32; N * N];

    for row in 0..N {
        for col in 0..N {
            // Pin one sentinel +/-127 element per 32-element Q8_0/Q8_1 block AND per 128-element
            // group so every block/group scale is exact `127 * SCALE / 127 = 1/256` in both F16 and
            // F32 while still exercising near-full-scale +/-127 products against saturation.
            let qx: i32 = if col % 32 == 0 {
                127
            } else {
                (((row * 19 + col * 37) % 121) as i32) - 60
            };
            let qw: i32 = if col % 32 == 0 {
                if (row + col) % 64 == 0 { 127 } else { -127 }
            } else {
                (((row * 29 + col * 13) % 121) as i32) - 60
            };
            x[row * N + col] = (qx as f32) * SCALE;
            w[row * N + col] = (qw as f32) * SCALE;
        }
    }

    let mut ref_out = vec![0.0f32; N * N];
    for m in 0..N {
        for n in 0..N {
            let mut sum = 0.0f64;
            for k in 0..N {
                sum += (x[m * N + k] as f64) * (w[n * N + k] as f64);
            }
            ref_out[m * N + n] = sum as f32;
        }
    }
    (x, w, ref_out)
}

fn run_self_tests(cpu: &CpuProbeReport, gpu: &GpuProbeReport, device: DevicePreference) -> SelfTestReport {
    let (x, w, ref_out) = synthetic_128x128_inputs();
    let mut results = Vec::new();
    let mut all_ok = true;

    let cpu_res = self_test_cpu(&cpu.isa_tier, &x, &w, &ref_out);
    if cpu_res.ran && !cpu_res.passed {
        all_ok = false;
    }
    results.push(cpu_res);

    if !matches!(device, DevicePreference::Cpu | DevicePreference::Vulkan)
        && gpu.cuda_gpus.iter().any(|g| g.sm_supported)
    {
        let cuda_res = self_test_cuda(&x, &w, &ref_out);
        if cuda_res.ran && !cuda_res.passed {
            all_ok = false;
        }
        results.push(cuda_res);
    }

    if !matches!(device, DevicePreference::Cpu | DevicePreference::Cuda)
        && gpu.vulkan_gpus.iter().any(|g| g.ready)
    {
        let vk_res = self_test_vulkan(&x, &w, &ref_out);
        if vk_res.ran && !vk_res.passed {
            all_ok = false;
        }
        results.push(vk_res);
    }

    SelfTestReport {
        requested: true,
        passed: all_ok,
        results,
    }
}

fn max_abs_delta(got: &[f32], expected: &[f32]) -> Result<f64, String> {
    if got.len() != expected.len() {
        return Err(format!("output len {} != expected {}", got.len(), expected.len()));
    }
    let mut max_d = 0.0f64;
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        if !g.is_finite() {
            return Err(format!("non-finite output at {}: {}", idx, g));
        }
        let d = (g as f64 - e as f64).abs();
        if d > max_d {
            max_d = d;
        }
    }
    Ok(max_d)
}

fn self_test_cpu(isa_tier: &str, x: &[f32], w: &[f32], ref_out: &[f32]) -> SelfTestResult {
    const N: usize = 128;
    let t0 = Instant::now();
    let mut w_f16 = Vec::with_capacity(N * N * 2);
    for &v in w {
        w_f16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    let q8_len = q8_0_payload_len_checked(N, N).unwrap_or(0);
    let mut w_q8 = vec![0u8; q8_len];
    if let Err(e) = requant_f16_tensor_into(&w_f16, N, N, 1, &mut w_q8) {
        return SelfTestResult {
            backend: format!("CPU ({})", isa_tier),
            ran: true,
            passed: false,
            max_abs_delta: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!("Q8_0 pack failed: {}", e),
        };
    }

    let mut got = vec![0.0f32; N * N];
    if let Err(e) = matmul_row_tiled(&w_q8, GgmlType::Q8_0, N, N, x, &mut got, 1) {
        return SelfTestResult {
            backend: format!("CPU ({})", isa_tier),
            ran: true,
            passed: false,
            max_abs_delta: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!("CPU matmul_row_tiled failed: {}", e),
        };
    }

    match max_abs_delta(&got, ref_out) {
        Ok(d) => {
            let passed = d < 1e-3;
            SelfTestResult {
                backend: format!("CPU ({})", isa_tier),
                ran: true,
                passed,
                max_abs_delta: Some(d),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: format!("128x128 Q8_0xF32 max|delta|={:.3e}", d),
            }
        }
        Err(err) => SelfTestResult {
            backend: format!("CPU ({})", isa_tier),
            ran: true,
            passed: false,
            max_abs_delta: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: err,
        },
    }
}

fn self_test_cuda(x: &[f32], w: &[f32], ref_out: &[f32]) -> SelfTestResult {
    const N: usize = 128;
    let t0 = Instant::now();
    let res = (|| -> Result<f64, String> {
        let ctx = CudaContext::for_selector(&GpuDeviceSelector::Auto)?;
        ctx.make_current()?;
        let _aux = ctx.aux_fns()?;

        let w_len = gpu_tc_i8_group128_payload_len_checked(N, N)
            .ok_or_else(|| "group128 payload len overflow".to_string())?;
        let mut w_packed = vec![0u8; w_len];
        // SAFETY: `w` is an initialized `f32` slice whose `w.len() * 4` bytes are valid to read as `[u8]`.
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w.as_ptr() as *const u8, std::mem::size_of_val(w))
        };
        requant_f32_tensor_to_gpu_tc_i8_group128_into(w_bytes, N, N, 1, &mut w_packed)
            .map_err(|e| e.to_string())?;

        // Build i8_g128 activation buffer: [M*K i8] followed at align_up(M*K, 256) by M * (K/128) f32 scales.
        let scale_off = (N * N + 255) & !255;
        let x_bytes_len = scale_off + N * std::mem::size_of::<f32>();
        let mut x_packed = vec![0u8; x_bytes_len];
        for row in 0..N {
            let mut amax = 0.0f32;
            for col in 0..N {
                amax = amax.max(x[row * N + col].abs());
            }
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            for col in 0..N {
                let q = (x[row * N + col] * id).round().clamp(-127.0, 127.0) as i8;
                x_packed[row * N + col] = q as u8;
            }
            let sc_off = scale_off + row * 4;
            x_packed[sc_off..sc_off + 4].copy_from_slice(&d.to_le_bytes());
        }

        let api = &ctx.api;
        let out_bytes = N * N * std::mem::size_of::<f32>();
        let mut w_dev: CUdeviceptr = 0;
        let mut x_dev: CUdeviceptr = 0;
        let mut out_dev: CUdeviceptr = 0;
        let mut stream: CUstream = ptr::null_mut();

        let alloc_res: Result<Vec<f32>, String> = (|| {
            // SAFETY: Current CUDA context is active and `w_dev` is valid out-storage for device allocation.
            ctx.check_driver_rc(unsafe { (api.cu_mem_alloc)(&mut w_dev, w_packed.len()) }, "cuMemAlloc(w)")?;
            // SAFETY: Current CUDA context is active and `x_dev` is valid out-storage for device allocation.
            ctx.check_driver_rc(unsafe { (api.cu_mem_alloc)(&mut x_dev, x_packed.len()) }, "cuMemAlloc(x)")?;
            // SAFETY: Current CUDA context is active and `out_dev` is valid out-storage for device allocation.
            ctx.check_driver_rc(unsafe { (api.cu_mem_alloc)(&mut out_dev, out_bytes) }, "cuMemAlloc(out)")?;
            // SAFETY: Current CUDA context is active and `stream` is valid out-storage for stream creation.
            ctx.check_driver_rc(unsafe { (api.cu_stream_create)(&mut stream, 0) }, "cuStreamCreate")?;

            ctx.check_driver_rc(
                // SAFETY: `w_dev` was allocated with `w_packed.len()` bytes; host buffer lives past `cu_stream_synchronize`.
                unsafe {
                    (api.cu_memcpy_htod_async)(w_dev, w_packed.as_ptr() as *const c_void, w_packed.len(), stream)
                },
                "cuMemcpyHtoDAsync(w)",
            )?;
            ctx.check_driver_rc(
                // SAFETY: `x_dev` was allocated with `x_packed.len()` bytes; host buffer lives past `cu_stream_synchronize`.
                unsafe {
                    (api.cu_memcpy_htod_async)(x_dev, x_packed.as_ptr() as *const c_void, x_packed.len(), stream)
                },
                "cuMemcpyHtoDAsync(x)",
            )?;

            let dyn_smem = gemm_tc_dyn_smem_bytes_for_profile(
                &GEMM_I8_TC_M64_CFG,
                &ctx.arch_profile,
                false,
            );
            let mut p = (w_dev, x_dev, 0u64, out_dev, N as u32, N as u32, N as u32, 16u32);
            let mut prm: [*mut c_void; 8] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
            ];
            let gx = (N as u32).div_ceil(GEMM_I8_TC_M64_CFG.bn);
            let gy = (N as u32).div_ceil(GEMM_I8_TC_M64_CFG.bm);
            ctx.check_driver_rc(
                // SAFETY: Kernel module/function `ctx.fns.gemm_i8_tc_m64` is loaded on `ctx`, `prm` pointers match its 8 parameters, and `w_dev`/`x_dev`/`out_dev` are sized for `N x N`.
                unsafe {
                    (api.cu_launch_kernel)(
                        ctx.fns.gemm_i8_tc_m64,
                        gx,
                        gy,
                        1,
                        GEMM_I8_TC_M64_CFG.threads(),
                        1,
                        1,
                        dyn_smem,
                        stream,
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(gemm_i8_tc_m64)",
            )?;

            let mut host_out = vec![0.0f32; N * N];
            ctx.check_driver_rc(
                // SAFETY: `host_out` and `out_dev` both hold `out_bytes` (`N * N * 4`) bytes; synchronized immediately below.
                unsafe {
                    (api.cu_memcpy_dtoh_async)(
                        host_out.as_mut_ptr() as *mut c_void,
                        out_dev,
                        out_bytes,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync(out)",
            )?;
            // SAFETY: `stream` is valid on the active CUDA context.
            ctx.check_driver_rc(unsafe { (api.cu_stream_synchronize)(stream) }, "cuStreamSynchronize")?;
            Ok(host_out)
        })();

        // Always free device allocations and stream cleanly.
        // SAFETY: Any non-null stream and device allocations belong to `ctx`; `stream` synchronized or failed before cleanup.
        unsafe {
            if !stream.is_null() {
                let _ = (api.cu_stream_destroy)(stream);
            }
            if out_dev != 0 {
                let _ = (api.cu_mem_free)(out_dev);
            }
            if x_dev != 0 {
                let _ = (api.cu_mem_free)(x_dev);
            }
            if w_dev != 0 {
                let _ = (api.cu_mem_free)(w_dev);
            }
        }

        let got = alloc_res?;
        max_abs_delta(&got, ref_out)
    })();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(d) => SelfTestResult {
            backend: "CUDA PTX (IMMA Group128)".to_string(),
            ran: true,
            passed: d < 1e-3,
            max_abs_delta: Some(d),
            elapsed_ms,
            detail: format!(
                "128x128 gemm_i8_tc_m64 max|delta|={:.3e} (Core+Aux PTX verified)",
                d
            ),
        },
        Err(e) => SelfTestResult {
            backend: "CUDA PTX (IMMA Group128)".to_string(),
            ran: true,
            passed: false,
            max_abs_delta: None,
            elapsed_ms,
            detail: e,
        },
    }
}

fn self_test_vulkan(x: &[f32], w: &[f32], ref_out: &[f32]) -> SelfTestResult {
    const N: usize = 128;
    let t0 = Instant::now();
    let res = (|| -> Result<f64, String> {
        let ctx = VulkanContext::for_selector(&GpuDeviceSelector::Auto)?;
        let dev = ctx.device;
        let fns = &ctx.fns;

        let mat_bytes = (N * N * std::mem::size_of::<f32>()) as u64;
        let mem_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        let qfs = [ctx.compute_qf];

        // SAFETY: Allocates 3 temporary host-visible BDA buffers and runs a single 128x128 dispatch.
        unsafe {
            let mut w_buf = GpuBuffer::allocate(dev, fns, &ctx.mem_props, mat_bytes, usage, mem_flags, 0, &qfs, true, true)?;
            let mut x_buf = match GpuBuffer::allocate(dev, fns, &ctx.mem_props, mat_bytes, usage, mem_flags, 0, &qfs, true, true) {
                Ok(b) => b,
                Err(e) => {
                    w_buf.destroy(dev, fns);
                    return Err(e);
                }
            };
            let mut out_buf = match GpuBuffer::allocate(dev, fns, &ctx.mem_props, mat_bytes, usage, mem_flags, 0, &qfs, true, true) {
                Ok(b) => b,
                Err(e) => {
                    x_buf.destroy(dev, fns);
                    w_buf.destroy(dev, fns);
                    return Err(e);
                }
            };

            std::ptr::copy_nonoverlapping(w.as_ptr() as *const u8, w_buf.mapped_ptr, mat_bytes as usize);
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.mapped_ptr, mat_bytes as usize);
            std::ptr::write_bytes(out_buf.mapped_ptr, 0, mat_bytes as usize);

            let pool_ci = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: ctx.compute_qf,
            };
            let mut pool: VkCommandPool = ptr::null_mut();
            let mut fence: VkFence = ptr::null_mut();
            let mut submitted = false;
            let exec_res: Result<Vec<f32>, String> = (|| {
                vk_check((fns.create_command_pool)(dev, &pool_ci, ptr::null(), &mut pool), "vkCreateCommandPool")?;
                let cmd_ai = VkCommandBufferAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    commandPool: pool,
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    commandBufferCount: 1,
                };
                let mut cmd: VkCommandBuffer = ptr::null_mut();
                vk_check((fns.allocate_command_buffers)(dev, &cmd_ai, &mut cmd), "vkAllocateCommandBuffers")?;
                let fence_ci = VkFenceCreateInfo {
                    sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                };
                vk_check((fns.create_fence)(dev, &fence_ci, ptr::null(), &mut fence), "vkCreateFence")?;

                let bi = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBeginCommandBuffer")?;
                let pc = FallbackGemmPc {
                    w_ptr: w_buf.device_address,
                    x_f32_ptr: x_buf.device_address,
                    x_q8_ptr: 0,
                    bias_ptr: 0,
                    out_ptr: out_buf.device_address,
                    m: N as u32,
                    n: N as u32,
                    k: N as u32,
                    type_id: 0,
                    flags: 0,
                    _pad: 0,
                };
                (fns.cmd_bind_pipeline)(cmd, crate::gpu::vk_sys::VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipelines.gguf_fallback_gemm);
                (fns.cmd_push_constants)(
                    cmd,
                    ctx.pipelines.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<FallbackGemmPc>() as u32,
                    (&pc as *const FallbackGemmPc) as *const c_void,
                );
                let gx = (N as u32).div_ceil(64);
                let gy = (N as u32).div_ceil(64);
                (fns.cmd_dispatch)(cmd, gx, gy, 1);

                let mb = VkMemoryBarrier {
                    sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    pNext: ptr::null(),
                    srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask: VK_ACCESS_HOST_READ_BIT,
                };
                (fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &mb,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
                vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer")?;

                let si = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 0,
                    pWaitSemaphores: ptr::null(),
                    pWaitDstStageMask: ptr::null(),
                    commandBufferCount: 1,
                    pCommandBuffers: &cmd,
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };
                vk_check(ctx.submit_compute_queue(1, &si, fence), "vkQueueSubmit")?;
                submitted = true;
                vk_check((fns.wait_for_fences)(dev, 1, &fence, VK_TRUE, 5_000_000_000), "vkWaitForFences")?;

                let mut got = vec![0.0f32; N * N];
                std::ptr::copy_nonoverlapping(out_buf.mapped_ptr, got.as_mut_ptr() as *mut u8, mat_bytes as usize);
                Ok(got)
            })();

            if exec_res.is_err() && submitted {
                let _ = ctx.device_wait_idle();
            }

            if !fence.is_null() {
                (fns.destroy_fence)(dev, fence, ptr::null());
            }
            if !pool.is_null() {
                (fns.destroy_command_pool)(dev, pool, ptr::null());
            }
            out_buf.destroy(dev, fns);
            x_buf.destroy(dev, fns);
            w_buf.destroy(dev, fns);

            let got = exec_res?;
            max_abs_delta(&got, ref_out)
        }
    })();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(d) => SelfTestResult {
            backend: "Vulkan (Compute GEMM)".to_string(),
            ran: true,
            passed: d < 1e-3,
            max_abs_delta: Some(d),
            elapsed_ms,
            detail: format!("128x128 gguf_fallback_gemm(F32) max|delta|={:.3e}", d),
        },
        Err(e) => SelfTestResult {
            backend: "Vulkan (Compute GEMM)".to_string(),
            ran: true,
            passed: false,
            max_abs_delta: None,
            elapsed_ms,
            detail: e,
        },
    }
}

/// Validates mandatory `geru.layout` container tag value.
/// Returns `Ok(layout)` for known layouts (`"unified_fast_row"`, `"group128_strict"`,
/// `"gpu_fast_row"`, `"gpu_fast_row_smooth"`), or `Err(msg)` when missing or unrecognized.
pub fn validate_geru_layout_tag(val: Option<&GeruKvValue>) -> Result<String, String> {
    match val {
        None => Err(
            ".geru container is missing required `geru.layout` metadata. Re-pack from source: geru-pack convert <src> -o <out.geru>"
                .to_string(),
        ),
        Some(GeruKvValue::String(s)) => {
            if s == LAYOUT_UNIFIED_FAST_ROW
                || s == LAYOUT_GROUP128_STRICT
                || s == LAYOUT_GPU_FAST_ROW
                || s == LAYOUT_GPU_FAST_ROW_SMOOTH
            {
                Ok(s.clone())
            } else {
                Err(format!(
                    "Unrecognized `{}` value '{}'; expected '{}' or '{}' (or '{}' / '{}')",
                    geru_format::keys::GERU_LAYOUT,
                    geru_format::sanitize_for_terminal(s),
                    LAYOUT_UNIFIED_FAST_ROW,
                    LAYOUT_GROUP128_STRICT,
                    LAYOUT_GPU_FAST_ROW,
                    LAYOUT_GPU_FAST_ROW_SMOOTH
                ))
            }
        }
        Some(other) => Err(format!(
            "Invalid `{}` KV type {:?}; expected string '{}' or '{}'",
            geru_format::keys::GERU_LAYOUT,
            other,
            LAYOUT_UNIFIED_FAST_ROW,
            LAYOUT_GROUP128_STRICT
        )),
    }
}

fn is_validated_model(model_name: Option<&str>, path: &Path) -> bool {
    let candidates = [
        model_name.unwrap_or(""),
        path.file_stem().and_then(|s| s.to_str()).unwrap_or(""),
    ];
    candidates.iter().any(|cand| {
        let lower = cand.to_ascii_lowercase();
        lower.contains("harrier-oss-v1-0.6b")
            || lower.contains("qwen3-embedding-4b")
            || lower.contains("qwen3-embedding-8b")
    })
}

fn check_model_file(path: &Path, memory: &MemoryProbeReport, gpu: &GpuProbeReport) -> ModelCheckReport {
    let raw_disp = display_repo_relative(path);
    let path_disp = if Path::new(&raw_disp).is_absolute()
        || raw_disp.starts_with('/')
        || raw_disp.starts_with('\\')
        || (raw_disp.len() >= 3
            && raw_disp.as_bytes()[0].is_ascii_alphabetic()
            && raw_disp.as_bytes()[1] == b':'
            && matches!(raw_disp.as_bytes()[2], b'/' | b'\\'))
        || raw_disp.contains("..")
    {
        crate::diagnostics::redact_path_to_basename(&raw_disp)
    } else {
        raw_disp
    };
    let raw_path_str = path.to_string_lossy();
    let file = match exclusive_read_open(path) {
        Ok(f) => f,
        Err(e) => {
            let safe_err = crate::diagnostics::redact_error_paths(&e.to_string(), &[&raw_path_str]);
            return ModelCheckReport {
                requested: true,
                path: Some(path_disp.clone()),
                format: None,
                valid: false,
                error: Some(format!("Failed to open '{}': {}", path_disp, safe_err)),
                model_name: None,
                geru_layout: None,
                layout_status: "open_failed".to_string(),
                upgrade_hint: None,
                support_status: "Unknown".to_string(),
                file_size_mib: 0.0,
                est_layers_vram_mib: None,
                fit_recommendation: None,
            };
        }
    };

    let file_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let file_size_mib = file_bytes as f64 / (1024.0 * 1024.0);

    let mmap = match MemoryMappedModel::from_file(&file) {
        Ok(m) => m,
        Err(e) => {
            let safe_err = crate::diagnostics::redact_error_paths(&e.to_string(), &[&raw_path_str]);
            return ModelCheckReport {
                requested: true,
                path: Some(path_disp.clone()),
                format: None,
                valid: false,
                error: Some(format!("Failed to mmap '{}': {}", path_disp, safe_err)),
                model_name: None,
                geru_layout: None,
                layout_status: "mmap_failed".to_string(),
                upgrade_hint: None,
                support_status: "Unknown".to_string(),
                file_size_mib,
                est_layers_vram_mib: None,
                fit_recommendation: None,
            };
        }
    };

    if mmap.data().get(0..8) == Some(&HEADER_MAGIC) {
        let view = match GeruContainerView::parse_and_validate(mmap.data()) {
            Ok(v) => v,
            Err(e) => {
                return ModelCheckReport {
                    requested: true,
                    path: Some(path_disp),
                    format: Some(".geru v0.1".to_string()),
                    valid: false,
                    error: Some(format!("Corrupt .geru container (CRC32C/SHA-256/TOC failed): {}", e)),
                    model_name: None,
                    geru_layout: None,
                    layout_status: "corrupt".to_string(),
                    upgrade_hint: None,
                    support_status: "Unknown".to_string(),
                    file_size_mib,
                    est_layers_vram_mib: None,
                    fit_recommendation: None,
                };
            }
        };

        let gen_name = GeneralMetadataSpec::from_kv_map(view.kv())
            .ok()
            .map(|g| g.name);
        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv()).ok().flatten();
        let est_layers_vram_mib = gpu_spec
            .as_ref()
            .map(|g| g.layers_vram_bytes as f64 / (1024.0 * 1024.0))
            .or_else(|| Some((view.header.layers_region_byte_len as f64) / (1024.0 * 1024.0)));

        let raw_layout = view.kv().get(geru_format::keys::GERU_LAYOUT);
        let layout_res = validate_geru_layout_tag(raw_layout);
        let (geru_layout, layout_status, upgrade_hint, layout_err) = match layout_res {
            Ok(layout) => (Some(layout), "valid".to_string(), None, None),
            Err(err) if raw_layout.is_none() => (
                None,
                "missing".to_string(),
                Some(format!(
                    "Re-pack with: geru-pack convert <source_hf_or_gguf> -o {}",
                    path_disp
                )),
                Some(err),
            ),
            Err(err) => (None, "invalid".to_string(), None, Some(err)),
        };

        let verified = is_validated_model(gen_name.as_deref(), path);
        let support_status = if verified {
            "Verified".to_string()
        } else {
            "Experimental".to_string()
        };

        let fit_recommendation = compute_fit_recommendation(file_size_mib, est_layers_vram_mib, memory, gpu);
        if let Some(err) = layout_err {
            return ModelCheckReport {
                requested: true,
                path: Some(path_disp),
                format: Some(".geru v0.1".to_string()),
                valid: false,
                error: Some(err),
                model_name: gen_name,
                geru_layout,
                layout_status,
                upgrade_hint,
                support_status,
                file_size_mib,
                est_layers_vram_mib,
                fit_recommendation,
            };
        }

        return ModelCheckReport {
            requested: true,
            path: Some(path_disp),
            format: Some(format!(
                ".geru v{}.{}",
                view.header.version_major, view.header.version_minor
            )),
            valid: true,
            error: None,
            model_name: gen_name,
            geru_layout,
            layout_status,
            upgrade_hint,
            support_status,
            file_size_mib,
            est_layers_vram_mib,
            fit_recommendation,
        };
    }

    // Fallback check for GGUF v2/v3
    if mmap.data().get(0..4) == Some(b"GGUF") {
        match GgufModel::parse(&file) {
            Ok(info) => {
                let model_name = Some(info.hyperparams.architecture.clone());
                let verified = is_validated_model(model_name.as_deref(), path);
                let fit_recommendation =
                    compute_fit_recommendation(file_size_mib, Some(file_size_mib), memory, gpu);
                ModelCheckReport {
                    requested: true,
                    path: Some(path_disp.clone()),
                    format: Some("GGUF".to_string()),
                    valid: true,
                    error: None,
                    model_name,
                    geru_layout: None,
                    layout_status: "gguf_source".to_string(),
                    upgrade_hint: Some(format!(
                        "Optional standalone compile: geru-pack convert {} -o <model>.geru",
                        path_disp
                    )),
                    support_status: if verified {
                        "Verified".to_string()
                    } else {
                        "Experimental".to_string()
                    },
                    file_size_mib,
                    est_layers_vram_mib: Some(file_size_mib),
                    fit_recommendation,
                }
            }
            Err(e) => ModelCheckReport {
                requested: true,
                path: Some(path_disp),
                format: Some("GGUF".to_string()),
                valid: false,
                error: Some(format!("Corrupt GGUF container: {}", e)),
                model_name: None,
                geru_layout: None,
                layout_status: "corrupt".to_string(),
                upgrade_hint: None,
                support_status: "Unknown".to_string(),
                file_size_mib,
                est_layers_vram_mib: None,
                fit_recommendation: None,
            },
        }
    } else {
        ModelCheckReport {
            requested: true,
            path: Some(path_disp),
            format: None,
            valid: false,
            error: Some("Unrecognized container magic (expected .geru or GGUF)".to_string()),
            model_name: None,
            geru_layout: None,
            layout_status: "invalid".to_string(),
            upgrade_hint: None,
            support_status: "Unknown".to_string(),
            file_size_mib,
            est_layers_vram_mib: None,
            fit_recommendation: None,
        }
    }
}

fn compute_fit_recommendation(
    file_size_mib: f64,
    est_layers_vram_mib: Option<f64>,
    memory: &MemoryProbeReport,
    gpu: &GpuProbeReport,
) -> Option<String> {
    let best_free_vram = gpu
        .cuda_gpus
        .iter()
        .filter(|g| g.sm_supported)
        .map(|g| g.free_vram_mib)
        .chain(
            gpu.vulkan_gpus
                .iter()
                .filter(|g| g.ready)
                .map(|g| g.free_vram_mib),
        )
        .fold(0.0f64, f64::max);

    let est_vram = est_layers_vram_mib.unwrap_or(file_size_mib);
    let avail_ram_mib = memory.avail_phys_gib * 1024.0;
    if best_free_vram > 0.0 {
        // Reserve ~350 MiB for GPU runtime context + KV/activation scratch.
        if est_vram + 350.0 <= best_free_vram {
            Some(format!(
                "Fits resident GPU VRAM (--max-vram-mb auto; est {:.1} MiB vs {:.1} MiB free VRAM)",
                est_vram, best_free_vram
            ))
        } else {
            let cap_mib = (best_free_vram - 256.0).max(512.0).round() as u64;
            Some(format!(
                "Tight GPU VRAM ({:.1} MiB needed vs {:.1} MiB free); use `--max-vram-mb auto` or `--max-vram-mb {}` (add `--max-ram-mb <MiB>` to bound Tier-2 Host RAM)",
                est_vram, best_free_vram, cap_mib
            ))
        }
    } else if file_size_mib + 512.0 <= avail_ram_mib {
        Some(format!(
            "Fits host CPU RAM (--max-ram-mb auto; {:.1} MiB vs {:.1} MiB free RAM)",
            file_size_mib, avail_ram_mib
        ))
    } else {
        let ram_cap_mib = (avail_ram_mib * 0.70).clamp(512.0, 2048.0).round() as u64;
        Some(format!(
            "Warning: tight host RAM ({:.1} MiB file vs {:.1} MiB free RAM); use `--max-ram-mb auto` or `--max-ram-mb {}` for bounded streaming",
            file_size_mib, avail_ram_mib, ram_cap_mib
        ))
    }
}

#[cfg(test)]
fn compute_recommended_config(
    os: &OsProbeReport,
    cpu: &CpuProbeReport,
    memory: &MemoryProbeReport,
    gpu: &GpuProbeReport,
    self_test: &SelfTestReport,
) -> RecommendedConfigReport {
    compute_recommended_config_for_device(os, cpu, memory, gpu, self_test, DevicePreference::Auto)
}

fn compute_recommended_config_for_device(
    os: &OsProbeReport,
    cpu: &CpuProbeReport,
    memory: &MemoryProbeReport,
    gpu: &GpuProbeReport,
    self_test: &SelfTestReport,
    device: DevicePreference,
) -> RecommendedConfigReport {
    let cpu_max_worker_cap = crate::kernels::MAX_STACK_TASKS;
    let phys = cpu.physical_cores.max(1);
    let logical = cpu.logical_threads.max(phys);
    let smt_enabled = logical > phys;
    let threads_per_core = (logical / phys).max(1);
    let recommended_cpu_threads = phys.min(cpu_max_worker_cap);

    let recommended_profile_threads = if smt_enabled || phys > cpu_max_worker_cap {
        recommended_cpu_threads
    } else if recommended_cpu_threads >= 8 {
        recommended_cpu_threads - 2
    } else if recommended_cpu_threads >= 4 {
        recommended_cpu_threads - 1
    } else {
        recommended_cpu_threads
    };

    let cuda_self_test_failed = self_test.requested
        && self_test
            .results
            .iter()
            .any(|r| r.ran && !r.passed && r.backend.to_ascii_lowercase().contains("cuda"));
    let vulkan_self_test_failed = self_test.requested
        && self_test
            .results
            .iter()
            .any(|r| r.ran && !r.passed && r.backend.to_ascii_lowercase().contains("vulkan"));

    let best_cuda_free = gpu
        .cuda_gpus
        .iter()
        .filter(|g| g.sm_supported)
        .map(|g| g.free_vram_mib)
        .fold(0.0f64, f64::max);
    let best_vk_free = gpu
        .vulkan_gpus
        .iter()
        .filter(|g| g.ready)
        .map(vulkan_effective_vram_mib)
        .fold(0.0f64, f64::max);

    let recommended_device = match device {
        DevicePreference::Cpu => "cpu".to_string(),
        DevicePreference::Vulkan => {
            if !vulkan_self_test_failed && best_vk_free >= MIN_RECOMMENDED_VULKAN_VRAM_MIB {
                "vulkan".to_string()
            } else {
                "cpu".to_string()
            }
        }
        DevicePreference::Cuda => {
            if !cuda_self_test_failed && gpu.cuda_gpus.iter().any(|g| g.sm_supported) {
                "cuda".to_string()
            } else {
                "cpu".to_string()
            }
        }
        DevicePreference::Auto | DevicePreference::Gpu => {
            if !cuda_self_test_failed && gpu.cuda_gpus.iter().any(|g| g.sm_supported) {
                "cuda".to_string()
            } else if !vulkan_self_test_failed && best_vk_free >= MIN_RECOMMENDED_VULKAN_VRAM_MIB {
                "vulkan".to_string()
            } else {
                "cpu".to_string()
            }
        }
    };

    let recommended_memory_budget = match recommended_device.as_str() {
        "cuda" => {
            if best_cuda_free >= 4200.0 {
                "--max-vram-mb auto".to_string()
            } else {
                let cap_mib = (best_cuda_free - 256.0).max(512.0).round() as u64;
                format!("--max-vram-mb {}", cap_mib)
            }
        }
        "vulkan" => {
            if best_vk_free >= 4200.0 {
                "--max-vram-mb auto".to_string()
            } else {
                let cap_mib = (best_vk_free - 256.0).max(512.0).round() as u64;
                format!("--max-vram-mb {}", cap_mib)
            }
        }
        _ => {
            if memory.avail_phys_gib >= 5.0 {
                "--max-ram-mb auto".to_string()
            } else {
                let ram_cap = ((memory.avail_phys_gib * 1024.0) * 0.70)
                    .clamp(512.0, 2048.0)
                    .round() as u64;
                format!("--max-ram-mb {}", ram_cap)
            }
        }
    };

    let smt_guidance = if smt_enabled {
        if phys > cpu_max_worker_cap {
            format!(
                "{} threads/core ({}C/{}T, SMT enabled) — use --threads {} (capped at GERu worker limit {}); avoid --threads {} because SMT siblings share AVX-512/AVX2 execution pipes and L1D/L2 cache",
                threads_per_core, phys, logical, recommended_cpu_threads, cpu_max_worker_cap, logical
            )
        } else {
            format!(
                "{} threads/core ({}C/{}T, SMT enabled) — use --threads {} (physical cores); avoid --threads {} because SMT siblings share AVX-512/AVX2 execution pipes and L1D/L2 cache",
                threads_per_core, phys, logical, recommended_cpu_threads, logical
            )
        }
    } else if phys > cpu_max_worker_cap {
        format!(
            "1 thread/core ({}C/{}T, no SMT) — capped at GERu worker limit --threads {}",
            phys, logical, cpu_max_worker_cap
        )
    } else {
        format!(
            "1 thread/core ({}C/{}T, no SMT) — each worker gets dedicated SIMD pipes and L1D/L2 cache",
            phys, logical
        )
    };

    let steal_note = if os.is_virtualized || !os.os_name.to_ascii_lowercase().contains("windows") {
        " (verify avg_steal_pct < 1.0% on shared/Linux hosts)"
    } else {
        ""
    };
    let profiler_headroom_note = if recommended_profile_threads < recommended_cpu_threads {
        let free_cores = phys.saturating_sub(recommended_profile_threads);
        format!(
            "Use --threads {} for peak compare throughput; use --threads {} for lowest-jitter --mode profile (leaves {} core(s) free for OS & 100 Hz telemetry){}",
            recommended_cpu_threads, recommended_profile_threads, free_cores, steal_note
        )
    } else {
        let free_logical = logical.saturating_sub(recommended_cpu_threads);
        format!(
            "Using --threads {} leaves {} logical thread(s) free for OS & 100 Hz telemetry{}",
            recommended_cpu_threads, free_logical, steal_note
        )
    };

    let (suggested_run_cmd, suggested_bench_cmd) = match recommended_device.as_str() {
        "cuda" => (
            format!(
                "geru --model <model.geru> --device cuda {} --threads {}",
                recommended_memory_budget, recommended_cpu_threads
            ),
            format!(
                "geru-benchmark --mode compare --device cuda --strict-cuda --gpu-v1 --threads {} --tokens 32,512 --warmup 2 --reps 7 --cooldown 5",
                recommended_cpu_threads
            ),
        ),
        "vulkan" => (
            format!(
                "geru --model <model.geru> --device vulkan {} --threads {}",
                recommended_memory_budget, recommended_cpu_threads
            ),
            format!(
                "geru-benchmark --mode compare --device vulkan --threads {} --tokens 32,512 --warmup 2 --reps 7 --cooldown 5",
                recommended_cpu_threads
            ),
        ),
        _ => (
            format!(
                "geru --model <model.geru> --device cpu {} --threads {}",
                recommended_memory_budget, recommended_cpu_threads
            ),
            format!(
                "geru-benchmark --mode compare --device cpu --runtimes geru,llamacpp --llamacpp-backend cpu {} --threads {} --tokens 32,512 --warmup 2 --reps 7 --cooldown 5",
                recommended_memory_budget, recommended_cpu_threads
            ),
        ),
    };

    RecommendedConfigReport {
        recommended_device,
        smt_enabled,
        threads_per_core,
        cpu_max_worker_cap,
        recommended_cpu_threads,
        recommended_profile_threads,
        recommended_memory_budget,
        smt_guidance,
        profiler_headroom_note,
        suggested_run_cmd,
        suggested_bench_cmd,
    }
}

pub fn format_doctor_human(report: &DoctorReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "\n================== GERu Host & Runtime Doctor ==================");
    let _ = writeln!(
        out,
        "Overall Verdict : {} (exit code {})",
        report.status, report.exit_code
    );

    let _ = writeln!(out, "\n[1. OS & Runtime Build]");
    let _ = writeln!(
        out,
        "  Build         : v{} ({}) [target={}, profile={}]",
        geru_format::sanitize_for_terminal(&report.build.version),
        geru_format::sanitize_for_terminal(&report.build.git_sha),
        geru_format::sanitize_for_terminal(&report.build.target),
        geru_format::sanitize_for_terminal(&report.build.profile)
    );
    let _ = writeln!(
        out,
        "  OS            : {} {} (build {}) [{}]",
        geru_format::sanitize_for_terminal(&report.os.os_name),
        geru_format::sanitize_for_terminal(&report.os.os_version),
        geru_format::sanitize_for_terminal(&report.os.os_build),
        geru_format::sanitize_for_terminal(&report.os.arch)
    );
    let _ = writeln!(
        out,
        "  Environment   : {} | Build Profile: {} | GPU Driver Mode: {}",
        geru_format::sanitize_for_terminal(&report.os.runtime_env),
        geru_format::sanitize_for_terminal(&report.os.build_profile),
        geru_format::sanitize_for_terminal(&report.os.gpu_driver_mode)
    );

    let _ = writeln!(out, "\n[2. CPU Topology & ISA Dependencies]");
    let _ = writeln!(
        out,
        "  CPU           : {} ({} socket(s), {} physical cores, {} logical threads)",
        geru_format::sanitize_for_terminal(&report.cpu.brand),
        report.cpu.sockets,
        report.cpu.physical_cores,
        report.cpu.logical_threads
    );
    let _ = writeln!(
        out,
        "  ISA Tier      : {} (AVX2={}, FMA={}, F16C={}, AVX-VNNI={})",
        report.cpu.isa_tier,
        report.cpu.avx2,
        report.cpu.fma,
        report.cpu.f16c,
        report.cpu.avx_vnni
    );
    if report.cpu.avx512f {
        let _ = writeln!(
            out,
            "  AVX-512       : F={} BW={} DQ={} VL={} VNNI={} BF16={} (pair VNNI+VL={})",
            report.cpu.avx512f,
            report.cpu.avx512bw,
            report.cpu.avx512dq,
            report.cpu.avx512vl,
            report.cpu.avx512vnni,
            report.cpu.avx512bf16,
            report.cpu.avx512vnni_vl
        );
    } else {
        let _ = writeln!(out, "  AVX-512       : Not detected");
    }

    let _ = writeln!(out, "\n[3. Host Physical Memory]");
    let _ = writeln!(
        out,
        "  Physical RAM  : {:.2} GiB total | {:.2} GiB available",
        report.memory.total_phys_gib, report.memory.avail_phys_gib
    );
    let _ = writeln!(
        out,
        "  Commit Limit  : {:.2} GiB total | {:.2} GiB headroom",
        report.memory.total_commit_gib, report.memory.commit_headroom_gib
    );
    let _ = writeln!(
        out,
        "  Page Locking  : VirtualLock/mlock = {}",
        report.memory.memlock_limit
    );

    let _ = writeln!(out, "\n[4. GPU Enumeration & Library Dependencies]");
    if report.gpu.cuda_loader_present {
        let _ = writeln!(
            out,
            "  CUDA Loader   : Detected (Driver API={}, >=11050={}) | NVML={} (Driver={})",
            report
                .gpu
                .cuda_driver_api_version
                .map(|v| v.to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            report.gpu.cuda_driver_api_supported,
            report.gpu.nvml_loader_present,
            report
                .gpu
                .nvml_driver_version
                .as_deref()
                .map(geru_format::sanitize_for_terminal)
                .unwrap_or_else(|| "Not detected".to_string())
        );
        if report.gpu.cuda_gpus.is_empty() {
            let _ = writeln!(out, "  CUDA GPUs     : 0 visible CUDA devices");
        } else {
            for g in &report.gpu.cuda_gpus {
                let _ = writeln!(
                    out,
                    "    CUDA #{}     : {} | {} (sm_75+={}) | {} SMs | L2 {:.1} MiB | VRAM {:.0}/{:.0} MiB free | {}",
                    g.ordinal,
                    geru_format::sanitize_for_terminal(&g.name),
                    geru_format::sanitize_for_terminal(&g.sm_version),
                    g.sm_supported,
                    g.sm_count,
                    g.l2_cache_mib,
                    g.free_vram_mib,
                    g.total_vram_mib,
                    geru_format::sanitize_for_terminal(&g.driver_model)
                );
            }
        }
    } else {
        let _ = writeln!(out, "  CUDA          : Not detected");
    }

    if report.gpu.vulkan_loader_present {
        if report.gpu.vulkan_gpus.is_empty() {
            let _ = writeln!(out, "  Vulkan        : Loader present, 0 Vulkan 1.3+ devices");
        } else {
            let _ = writeln!(
                out,
                "  Vulkan Loader : Detected ({} physical device(s))",
                report.gpu.vulkan_gpus.len()
            );
            for v in &report.gpu.vulkan_gpus {
                let _ = writeln!(
                    out,
                    "    Vulkan #{}   : {} [{}] | API {} | subgroup={} | CoopMat={} | MemBudget={} | VRAM {:.0}/{:.0} MiB free | Ready={}",
                    v.index,
                    geru_format::sanitize_for_terminal(&v.name),
                    geru_format::sanitize_for_terminal(&v.vendor),
                    geru_format::sanitize_for_terminal(&v.api_version),
                    v.subgroup_size,
                    v.has_coopmat,
                    v.has_mem_budget_ext,
                    v.free_vram_mib,
                    v.dedicated_vram_mib,
                    v.ready
                );
            }
        }
    } else {
        let _ = writeln!(out, "  Vulkan        : Not detected");
    }
    let _ = writeln!(out, "  Apple Metal   : {}", geru_format::sanitize_for_terminal(&report.gpu.apple_metal_status));
    let _ = writeln!(out, "  AMD ROCm      : {}", geru_format::sanitize_for_terminal(&report.gpu.amd_rocm_status));

    let _ = writeln!(out, "\n[5. Synthetic Kernel --self-test]");
    if report.self_test.requested {
        for r in &report.self_test.results {
            let _ = writeln!(
                out,
                "  {:<26}: {} ({:.2} ms) — {}",
                geru_format::sanitize_for_terminal(&r.backend),
                if r.passed { "PASS" } else { "FAIL" },
                r.elapsed_ms,
                geru_format::sanitize_for_terminal(&r.detail)
            );
        }
    } else {
        let _ = writeln!(out, "  Skipped (pass --self-test to run 128x128 micro-kernel parity)");
    }

    let _ = writeln!(out, "\n[6. Model & Layout Check (--model)]");
    if report.model.requested {
        let _ = writeln!(
            out,
            "  Path          : {} ({})",
            geru_format::sanitize_for_terminal(report.model.path.as_deref().unwrap_or("?")),
            geru_format::sanitize_for_terminal(report.model.format.as_deref().unwrap_or("unknown"))
        );
        let _ = writeln!(
            out,
            "  Validation    : {} | Model={} | Support={}",
            if report.model.valid { "VALID" } else { "INVALID" },
            geru_format::sanitize_for_terminal(report.model.model_name.as_deref().unwrap_or("unknown")),
            geru_format::sanitize_for_terminal(&report.model.support_status)
        );
        let _ = writeln!(
            out,
            "  geru.layout   : {} ({})",
            geru_format::sanitize_for_terminal(report.model.geru_layout.as_deref().unwrap_or("missing")),
            geru_format::sanitize_for_terminal(&report.model.layout_status)
        );
        if let Some(ref hint) = report.model.upgrade_hint {
            let _ = writeln!(out, "  Upgrade Hint  : {}", geru_format::sanitize_for_terminal(hint));
        }
        if let Some(ref fit) = report.model.fit_recommendation {
            let _ = writeln!(out, "  Memory Fit    : {}", geru_format::sanitize_for_terminal(fit));
        }
        if let Some(ref err) = report.model.error {
            let _ = writeln!(out, "  Error         : {}", geru_format::sanitize_for_terminal(err));
        }
    } else {
        let _ = writeln!(out, "  Skipped (pass --model <path> to validate container & memory fit)");
    }

    let rec = &report.recommended_config;
    let _ = writeln!(out, "\n[7. Recommended Runtime & Benchmark Configuration]");
    let _ = writeln!(
        out,
        "  Device        : {} | Memory Budget: {}",
        geru_format::sanitize_for_terminal(&rec.recommended_device),
        geru_format::sanitize_for_terminal(&rec.recommended_memory_budget)
    );
    let _ = writeln!(
        out,
        "  CPU Threads   : --threads {} (Compare/Run) | --threads {} (Low-Jitter Profile) [Worker Cap={}]",
        rec.recommended_cpu_threads, rec.recommended_profile_threads, rec.cpu_max_worker_cap
    );
    let _ = writeln!(out, "  SMT Topology  : {}", geru_format::sanitize_for_terminal(&rec.smt_guidance));
    let _ = writeln!(out, "  Profiler Note : {}", geru_format::sanitize_for_terminal(&rec.profiler_headroom_note));
    let _ = writeln!(out, "  Suggested Run : {}", geru_format::sanitize_for_terminal(&rec.suggested_run_cmd));
    let _ = writeln!(out, "  Suggested Bench: {}", geru_format::sanitize_for_terminal(&rec.suggested_bench_cmd));

    if !report.warnings.is_empty() {
        let _ = writeln!(out, "\n[Warnings]");
        for w in &report.warnings {
            let _ = writeln!(out, "  - {}", geru_format::sanitize_for_terminal(w));
        }
    }
    if !report.errors.is_empty() {
        let _ = writeln!(out, "\n[Errors]");
        for e in &report.errors {
            let _ = writeln!(out, "  - {}", geru_format::sanitize_for_terminal(e));
        }
    }

    let _ = writeln!(out, "\n--- Issue Report Fingerprint (copy-paste 5 lines) ---");
    for line in &report.fingerprint {
        let _ = writeln!(out, "{}", geru_format::sanitize_for_terminal(line));
    }
    let _ = writeln!(out, "==================================================================");
    out
}

pub fn print_doctor_human(report: &DoctorReport) {
    print!("{}", format_doctor_human(report));
}

pub fn format_doctor_json(report: &DoctorReport) -> String {
    #[cfg(feature = "cli-tools")]
    {
        serde_json::to_string_pretty(report).unwrap_or_else(|_| manual_doctor_json(report))
    }
    #[cfg(not(feature = "cli-tools"))]
    {
        manual_doctor_json(report)
    }
}

pub fn print_doctor_json(report: &DoctorReport) {
    println!("{}", format_doctor_json(report));
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_esc(v),
        None => "null".to_string(),
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.6}", x),
        _ => "null".to_string(),
    }
}

fn json_f64(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{:.*}", decimals, v)
    } else {
        "null".to_string()
    }
}

fn json_str_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| json_esc(s)).collect();
    format!("[{}]", parts.join(", "))
}

fn manual_doctor_json(r: &DoctorReport) -> String {
    let cuda_gpus_json: Vec<String> = r
        .gpu
        .cuda_gpus
        .iter()
        .map(|g| {
            format!(
                "{{\"ordinal\": {}, \"name\": {}, \"sm_version\": {}, \"sm_supported\": {}, \"sm_count\": {}, \"l2_cache_mib\": {}, \"total_vram_mib\": {}, \"free_vram_mib\": {}, \"driver_model\": {}}}",
                g.ordinal,
                json_esc(&g.name),
                json_esc(&g.sm_version),
                g.sm_supported,
                g.sm_count,
                json_f64(g.l2_cache_mib, 3),
                json_f64(g.total_vram_mib, 2),
                json_f64(g.free_vram_mib, 2),
                json_esc(&g.driver_model)
            )
        })
        .collect();

    let vk_gpus_json: Vec<String> = r
        .gpu
        .vulkan_gpus
        .iter()
        .map(|v| {
            format!(
                "{{\"index\": {}, \"name\": {}, \"vendor\": {}, \"vendor_id\": {}, \"api_version\": {}, \"subgroup_size\": {}, \"has_coopmat\": {}, \"has_mem_budget_ext\": {}, \"dedicated_vram_mib\": {}, \"free_vram_mib\": {}, \"ready\": {}}}",
                v.index,
                json_esc(&v.name),
                json_esc(&v.vendor),
                v.vendor_id,
                json_esc(&v.api_version),
                v.subgroup_size,
                v.has_coopmat,
                v.has_mem_budget_ext,
                json_f64(v.dedicated_vram_mib, 2),
                json_f64(v.free_vram_mib, 2),
                v.ready
            )
        })
        .collect();

    let self_test_json: Vec<String> = r
        .self_test
        .results
        .iter()
        .map(|st| {
            format!(
                "{{\"backend\": {}, \"ran\": {}, \"passed\": {}, \"max_abs_delta\": {}, \"elapsed_ms\": {}, \"detail\": {}}}",
                json_esc(&st.backend),
                st.ran,
                st.passed,
                json_opt_f64(st.max_abs_delta),
                json_f64(st.elapsed_ms, 3),
                json_esc(&st.detail)
            )
        })
        .collect();

    format!(
        "{{\n  \"status\": {},\n  \"exit_code\": {},\n  \"warnings\": {},\n  \"errors\": {},\n  \"build\": {{\"version\": {}, \"git_sha\": {}, \"target\": {}, \"profile\": {}}},\n  \"os\": {{\"os_name\": {}, \"os_version\": {}, \"os_build\": {}, \"arch\": {}, \"runtime_env\": {}, \"is_virtualized\": {}, \"virtualization_detail\": {}, \"build_profile\": {}, \"gpu_driver_mode\": {}}},\n  \"cpu\": {{\"brand\": {}, \"sockets\": {}, \"physical_cores\": {}, \"logical_threads\": {}, \"avx2\": {}, \"fma\": {}, \"f16c\": {}, \"avx_vnni\": {}, \"avx512f\": {}, \"avx512bw\": {}, \"avx512dq\": {}, \"avx512vl\": {}, \"avx512vnni\": {}, \"avx512bf16\": {}, \"avx512vnni_vl\": {}, \"isa_tier\": {}, \"supported\": {}}},\n  \"memory\": {{\"total_phys_gib\": {}, \"avail_phys_gib\": {}, \"total_commit_gib\": {}, \"avail_commit_gib\": {}, \"commit_headroom_gib\": {}, \"memlock_limit\": {}, \"memlock_ok\": {}, \"low_ram_warning\": {}}},\n  \"gpu\": {{\"cuda_loader_present\": {}, \"cuda_driver_api_version\": {}, \"cuda_driver_api_supported\": {}, \"nvml_loader_present\": {}, \"nvml_driver_version\": {}, \"cuda_gpus\": [{}], \"vulkan_loader_present\": {}, \"vulkan_gpus\": [{}], \"apple_metal_status\": {}, \"amd_rocm_status\": {}}},\n  \"self_test\": {{\"requested\": {}, \"passed\": {}, \"results\": [{}]}},\n  \"model\": {{\"requested\": {}, \"path\": {}, \"format\": {}, \"valid\": {}, \"error\": {}, \"model_name\": {}, \"geru_layout\": {}, \"layout_status\": {}, \"upgrade_hint\": {}, \"support_status\": {}, \"file_size_mib\": {}, \"est_layers_vram_mib\": {}, \"fit_recommendation\": {}}},\n  \"recommended_config\": {{\"recommended_device\": {}, \"smt_enabled\": {}, \"threads_per_core\": {}, \"cpu_max_worker_cap\": {}, \"recommended_cpu_threads\": {}, \"recommended_profile_threads\": {}, \"recommended_memory_budget\": {}, \"smt_guidance\": {}, \"profiler_headroom_note\": {}, \"suggested_run_cmd\": {}, \"suggested_bench_cmd\": {}}},\n  \"fingerprint\": {}\n}}",
        json_esc(&r.status),
        r.exit_code,
        json_str_list(&r.warnings),
        json_str_list(&r.errors),
        json_esc(&r.build.version),
        json_esc(&r.build.git_sha),
        json_esc(&r.build.target),
        json_esc(&r.build.profile),
        json_esc(&r.os.os_name),
        json_esc(&r.os.os_version),
        json_esc(&r.os.os_build),
        json_esc(&r.os.arch),
        json_esc(&r.os.runtime_env),
        r.os.is_virtualized,
        json_opt_str(r.os.virtualization_detail.as_deref()),
        json_esc(&r.os.build_profile),
        json_esc(&r.os.gpu_driver_mode),
        json_esc(&r.cpu.brand),
        r.cpu.sockets,
        r.cpu.physical_cores,
        r.cpu.logical_threads,
        r.cpu.avx2,
        r.cpu.fma,
        r.cpu.f16c,
        r.cpu.avx_vnni,
        r.cpu.avx512f,
        r.cpu.avx512bw,
        r.cpu.avx512dq,
        r.cpu.avx512vl,
        r.cpu.avx512vnni,
        r.cpu.avx512bf16,
        r.cpu.avx512vnni_vl,
        json_esc(&r.cpu.isa_tier),
        r.cpu.supported,
        json_f64(r.memory.total_phys_gib, 3),
        json_f64(r.memory.avail_phys_gib, 3),
        json_f64(r.memory.total_commit_gib, 3),
        json_f64(r.memory.avail_commit_gib, 3),
        json_f64(r.memory.commit_headroom_gib, 3),
        json_esc(&r.memory.memlock_limit),
        r.memory.memlock_ok,
        r.memory.low_ram_warning,
        r.gpu.cuda_loader_present,
        r.gpu.cuda_driver_api_version.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string()),
        r.gpu.cuda_driver_api_supported,
        r.gpu.nvml_loader_present,
        json_opt_str(r.gpu.nvml_driver_version.as_deref()),
        cuda_gpus_json.join(", "),
        r.gpu.vulkan_loader_present,
        vk_gpus_json.join(", "),
        json_esc(&r.gpu.apple_metal_status),
        json_esc(&r.gpu.amd_rocm_status),
        r.self_test.requested,
        r.self_test.passed,
        self_test_json.join(", "),
        r.model.requested,
        json_opt_str(r.model.path.as_deref()),
        json_opt_str(r.model.format.as_deref()),
        r.model.valid,
        json_opt_str(r.model.error.as_deref()),
        json_opt_str(r.model.model_name.as_deref()),
        json_opt_str(r.model.geru_layout.as_deref()),
        json_esc(&r.model.layout_status),
        json_opt_str(r.model.upgrade_hint.as_deref()),
        json_esc(&r.model.support_status),
        json_f64(r.model.file_size_mib, 2),
        json_opt_f64(r.model.est_layers_vram_mib),
        json_opt_str(r.model.fit_recommendation.as_deref()),
        json_esc(&r.recommended_config.recommended_device),
        r.recommended_config.smt_enabled,
        r.recommended_config.threads_per_core,
        r.recommended_config.cpu_max_worker_cap,
        r.recommended_config.recommended_cpu_threads,
        r.recommended_config.recommended_profile_threads,
        json_esc(&r.recommended_config.recommended_memory_budget),
        json_esc(&r.recommended_config.smt_guidance),
        json_esc(&r.recommended_config.profiler_headroom_note),
        json_esc(&r.recommended_config.suggested_run_cmd),
        json_esc(&r.recommended_config.suggested_bench_cmd),
        json_str_list(&r.fingerprint),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_geru_layout_tag_accepts_known_and_rejects_unknown() {
        let missing_err = validate_geru_layout_tag(None).unwrap_err();
        assert!(
            missing_err.contains("geru-pack convert"),
            "missing layout error should mention geru-pack convert: {missing_err}"
        );
        assert_eq!(
            validate_geru_layout_tag(Some(&GeruKvValue::String(
                LAYOUT_UNIFIED_FAST_ROW.to_string()
            )))
            .unwrap()
            .as_str(),
            "unified_fast_row"
        );
        assert_eq!(
            validate_geru_layout_tag(Some(&GeruKvValue::String(
                LAYOUT_GROUP128_STRICT.to_string()
            )))
            .unwrap()
            .as_str(),
            "group128_strict"
        );
        assert_eq!(
            validate_geru_layout_tag(Some(&GeruKvValue::String(
                LAYOUT_GPU_FAST_ROW.to_string()
            )))
            .unwrap()
            .as_str(),
            "gpu_fast_row"
        );
        assert_eq!(
            validate_geru_layout_tag(Some(&GeruKvValue::String(
                LAYOUT_GPU_FAST_ROW_SMOOTH.to_string()
            )))
            .unwrap()
            .as_str(),
            "gpu_fast_row_smooth"
        );
        assert!(validate_geru_layout_tag(Some(&GeruKvValue::String(
            "invalid_layout_v99".to_string()
        )))
        .is_err());
        assert!(validate_geru_layout_tag(Some(&GeruKvValue::Bool(true))).is_err());
    }

    #[test]
    fn doctor_json_formatter_emits_valid_json_both_paths() {
        let rep = collect_doctor_report(&DoctorOptions {
            self_test: false,
            json: true,
            device: DevicePreference::Auto,
            model_path: None,
        });
        assert_eq!(rep.fingerprint.len(), 5);
        assert_eq!(rep.gpu.apple_metal_status, "Not Implemented Yet");
        assert_eq!(rep.gpu.amd_rocm_status, "Not Implemented Yet");

        let manual = manual_doctor_json(&rep);
        let parsed: serde_json::Value =
            serde_json::from_str(&manual).expect("manual_doctor_json must produce valid JSON");
        assert_eq!(parsed["exit_code"], rep.exit_code);
        assert_eq!(parsed["gpu"]["apple_metal_status"], "Not Implemented Yet");
        assert_eq!(parsed["gpu"]["amd_rocm_status"], "Not Implemented Yet");
        assert_eq!(
            parsed["recommended_config"]["recommended_cpu_threads"],
            rep.recommended_config.recommended_cpu_threads
        );

        let primary = format_doctor_json(&rep);
        let parsed2: serde_json::Value =
            serde_json::from_str(&primary).expect("format_doctor_json must produce valid JSON");
        assert_eq!(parsed2["fingerprint"].as_array().unwrap().len(), 5);
        assert_eq!(
            parsed2["recommended_config"]["recommended_cpu_threads"],
            rep.recommended_config.recommended_cpu_threads
        );
    }

    #[test]
    fn recommended_config_handles_smt_laptop_vs_1t_server_and_caps() {
        let base_os = |os_name: &str, virt: bool| OsProbeReport {
            os_name: os_name.to_string(),
            os_version: "1.0".to_string(),
            os_build: "1".to_string(),
            arch: "x86_64".to_string(),
            runtime_env: if virt { "vm" } else { "bare-metal" }.to_string(),
            is_virtualized: virt,
            virtualization_detail: None,
            build_profile: "release".to_string(),
            gpu_driver_mode: "N/A".to_string(),
        };
        let base_cpu = |phys: usize, logical: usize| CpuProbeReport {
            brand: "Test Zen 4".to_string(),
            sockets: 1,
            physical_cores: phys,
            logical_threads: logical,
            avx2: true,
            fma: true,
            f16c: true,
            avx_vnni: false,
            avx512f: true,
            avx512bw: true,
            avx512dq: true,
            avx512vl: true,
            avx512vnni: true,
            avx512bf16: true,
            avx512vnni_vl: true,
            isa_tier: "AVX-512 Primary".to_string(),
            supported: true,
        };
        let mem = |avail_gib: f64| MemoryProbeReport {
            total_phys_gib: 16.0,
            avail_phys_gib: avail_gib,
            total_commit_gib: 16.0,
            avail_commit_gib: avail_gib,
            commit_headroom_gib: avail_gib,
            memlock_limit: "unlimited".to_string(),
            memlock_ok: true,
            low_ram_warning: false,
        };
        let no_gpu = GpuProbeReport {
            cuda_loader_present: false,
            cuda_driver_api_version: None,
            cuda_driver_api_supported: false,
            nvml_loader_present: false,
            nvml_driver_version: None,
            cuda_gpus: Vec::new(),
            vulkan_loader_present: false,
            vulkan_gpus: Vec::new(),
            apple_metal_status: "Not Implemented Yet".to_string(),
            amd_rocm_status: "Not Implemented Yet".to_string(),
        };

        let no_self_test = SelfTestReport {
            requested: false,
            passed: true,
            results: Vec::new(),
        };

        // 1) 8C/16T SMT laptop (e.g. Ryzen 7 8840HS): recommend 8T, warn away from 16T.
        let r_laptop = compute_recommended_config(
            &base_os("Windows 11", false),
            &base_cpu(8, 16),
            &mem(10.0),
            &no_gpu,
            &no_self_test,
        );
        assert_eq!(r_laptop.recommended_device, "cpu");
        assert!(r_laptop.smt_enabled);
        assert_eq!(r_laptop.threads_per_core, 2);
        assert_eq!(r_laptop.recommended_cpu_threads, 8);
        assert_eq!(r_laptop.recommended_profile_threads, 8);
        assert_eq!(r_laptop.recommended_memory_budget, "--max-ram-mb auto");
        assert!(r_laptop.smt_guidance.contains("avoid --threads 16"));

        // 2) 16C/16T 1T/core Linux VPS: recommend 16T compare and 14T profile, mention steal check.
        let r_vps16 = compute_recommended_config(
            &base_os("Ubuntu 24.04", true),
            &base_cpu(16, 16),
            &mem(20.0),
            &no_gpu,
            &no_self_test,
        );
        assert!(!r_vps16.smt_enabled);
        assert_eq!(r_vps16.threads_per_core, 1);
        assert_eq!(r_vps16.recommended_cpu_threads, 16);
        assert_eq!(r_vps16.recommended_profile_threads, 14);
        assert!(r_vps16.profiler_headroom_note.contains("avg_steal_pct"));

        // 3) 64C/128T server: capped at MAX_STACK_TASKS (32).
        let r_big = compute_recommended_config(
            &base_os("Ubuntu 24.04", false),
            &base_cpu(64, 128),
            &mem(128.0),
            &no_gpu,
            &no_self_test,
        );
        assert_eq!(r_big.cpu_max_worker_cap, crate::kernels::MAX_STACK_TASKS);
        assert_eq!(r_big.recommended_cpu_threads, crate::kernels::MAX_STACK_TASKS);
        assert_eq!(r_big.recommended_profile_threads, crate::kernels::MAX_STACK_TASKS);

        // 4) Low-RAM CPU host (< 5.0 GiB free): recommend concrete --max-ram-mb ceiling.
        let r_lowram = compute_recommended_config(
            &base_os("Ubuntu 24.04", false),
            &base_cpu(8, 8),
            &mem(3.2),
            &no_gpu,
            &no_self_test,
        );
        assert!(r_lowram.recommended_memory_budget.starts_with("--max-ram-mb "));
        assert_ne!(r_lowram.recommended_memory_budget, "--max-ram-mb auto");
        assert_eq!(r_lowram.recommended_profile_threads, 6);

        // 5) CUDA GPU host: recommend cuda device and --max-vram-mb auto when ample VRAM.
        let cuda_gpu = GpuProbeReport {
            cuda_gpus: vec![CudaGpuDeviceInfo {
                ordinal: 0,
                name: "RTX Test".to_string(),
                sm_version: "sm_89".to_string(),
                sm_supported: true,
                sm_count: 64,
                l2_cache_mib: 32.0,
                total_vram_mib: 8192.0,
                free_vram_mib: 6000.0,
                driver_model: "WDDM".to_string(),
            }],
            ..no_gpu.clone()
        };
        let r_cuda = compute_recommended_config(
            &base_os("Windows 11", false),
            &base_cpu(8, 16),
            &mem(10.0),
            &cuda_gpu,
            &no_self_test,
        );
        assert_eq!(r_cuda.recommended_device, "cuda");
        assert_eq!(r_cuda.recommended_memory_budget, "--max-vram-mb auto");
        assert!(!r_cuda.suggested_run_cmd.contains("--strict-cuda"));
        assert!(r_cuda.suggested_bench_cmd.contains("--strict-cuda --gpu-v1"));

        // 6) Ready 256 MiB Vulkan iGPU: fall back to CPU even without --self-test.
        let vk_igpu = GpuProbeReport {
            vulkan_loader_present: true,
            vulkan_gpus: vec![VulkanGpuDeviceInfo {
                index: 0,
                name: "AMD Radeon 780M Graphics".to_string(),
                vendor: "AMD".to_string(),
                vendor_id: 0x1002,
                api_version: "1.3.287".to_string(),
                subgroup_size: 64,
                has_coopmat: true,
                has_mem_budget_ext: true,
                dedicated_vram_mib: 256.0,
                free_vram_mib: 243.0,
                ready: true,
            }],
            ..no_gpu.clone()
        };
        let r_igpu = compute_recommended_config(
            &base_os("Windows 11", false),
            &base_cpu(8, 16),
            &mem(10.0),
            &vk_igpu,
            &no_self_test,
        );
        assert_eq!(r_igpu.recommended_device, "cpu");
        assert_eq!(r_igpu.recommended_memory_budget, "--max-ram-mb auto");
        assert_eq!(r_igpu.recommended_cpu_threads, 8);

        // 7) Discrete 8 GiB Vulkan GPU with no self-test failure: recommend vulkan.
        let vk_dgpu = GpuProbeReport {
            vulkan_loader_present: true,
            vulkan_gpus: vec![VulkanGpuDeviceInfo {
                index: 0,
                name: "Discrete Vulkan GPU".to_string(),
                vendor: "AMD".to_string(),
                vendor_id: 0x1002,
                api_version: "1.3.287".to_string(),
                subgroup_size: 64,
                has_coopmat: true,
                has_mem_budget_ext: true,
                dedicated_vram_mib: 8192.0,
                free_vram_mib: 6000.0,
                ready: true,
            }],
            ..no_gpu
        };
        let r_dgpu = compute_recommended_config(
            &base_os("Windows 11", false),
            &base_cpu(8, 16),
            &mem(10.0),
            &vk_dgpu,
            &no_self_test,
        );
        assert_eq!(r_dgpu.recommended_device, "vulkan");
        assert_eq!(r_dgpu.recommended_memory_budget, "--max-vram-mb auto");

        // 8) Discrete 8 GiB Vulkan GPU whose self-test failed: fall back to CPU.
        let vk_failed = SelfTestReport {
            requested: true,
            passed: false,
            results: vec![SelfTestResult {
                backend: "Vulkan (Compute GEMM)".to_string(),
                ran: true,
                passed: false,
                elapsed_ms: 1.0,
                max_abs_delta: None,
                detail: "VkResult -13".to_string(),
            }],
        };
        let r_dgpu_fail = compute_recommended_config(
            &base_os("Windows 11", false),
            &base_cpu(8, 16),
            &mem(10.0),
            &vk_dgpu,
            &vk_failed,
        );
        assert_eq!(r_dgpu_fail.recommended_device, "cpu");
    }

    #[test]
    fn doctor_self_test_respects_device_cpu() {
        let rep = collect_doctor_report(&DoctorOptions {
            self_test: true,
            device: DevicePreference::Cpu,
            ..Default::default()
        });
        assert!(rep.self_test.requested);
        assert_eq!(rep.self_test.results.len(), 1);
        assert!(rep.self_test.results[0].backend.starts_with("CPU"));
        assert!(rep.self_test.passed);
        assert!(rep.errors.is_empty(), "unexpected doctor errors: {:?}", rep.errors);
        assert_eq!(rep.recommended_config.recommended_device, "cpu");
        assert_eq!(
            rep.exit_code,
            if rep.os.build_profile == "release" && rep.warnings.is_empty() {
                EXIT_SUPPORTED
            } else {
                EXIT_WARNING
            }
        );
    }

    #[test]
    fn doctor_self_test_cpu_passes_within_tolerance() {
        let (x, w, ref_out) = synthetic_128x128_inputs();
        let cpu_res = self_test_cpu("unit-test", &x, &w, &ref_out);
        assert!(
            cpu_res.passed && cpu_res.max_abs_delta.unwrap_or(1.0) < 1e-3,
            "self_test_cpu failed: {:?}",
            cpu_res
        );
    }

    #[test]
    fn doctor_validated_model_list_includes_qwen3_8b() {
        let dummy = Path::new("model.geru");
        assert!(is_validated_model(Some("harrier-oss-v1-0.6b"), dummy));
        assert!(is_validated_model(Some("Qwen3-Embedding-4B"), dummy));
        assert!(is_validated_model(Some("Qwen3-Embedding-8B"), dummy));
        assert!(is_validated_model(
            None,
            Path::new("benchmarks/models/Qwen3-Embedding-8B.geru")
        ));
        assert!(!is_validated_model(
            Some("unknown-model"),
            Path::new("unknown-model.geru")
        ));
    }
}
