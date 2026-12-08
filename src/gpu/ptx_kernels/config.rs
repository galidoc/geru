// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Tile configuration constants, architecture profiles, and shared-memory sizing for PTX kernels.

#[derive(Debug, Clone, Copy)]
pub struct GemmTileConfig {
    pub name: &'static str,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub warps_m: u32,
    pub warps_n: u32,
    pub double_buffer: bool,
}

impl GemmTileConfig {
    #[inline]
    pub const fn threads(&self) -> u32 {
        self.warps_m * self.warps_n * 32
    }
}

pub const GEMM_I8_TC_M32_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_m32",
    bm: 32,
    bn: 32,
    bk: 64,
    warps_m: 2,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_I8_TC_M32N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_m32n64",
    bm: 32,
    bn: 64,
    bk: 64,
    warps_m: 2,
    warps_n: 2,
    double_buffer: true,
};

pub const CUDA_QKNORM_ROPE_THREADS: u32 = 256;
pub const CUDA_QKV_PREP_THREADS: u32 = 128;
pub const CUDA_VOCAB_GATHER_THREADS: u32 = 256;
pub const CUDA_PREFIX_SPLICE_THREADS: u32 = 128;

#[inline]
pub const fn flash_attn_tc_dyn_smem_bytes(head_dim: u32) -> u32 {
    if head_dim >= 256 {
        // 4 warps * 16 rows * head_dim * 2B (Q in SMEM = 32 KiB) + 1-stage K+V (16 KiB) = 48 KiB
        4 * 16 * head_dim * 2 + 2 * 16 * head_dim * 2
    } else {
        // 2 stages (double-buffered) * 2 (K + V) * 16 rows * head_dim * 2B (f16)
        // d=128 -> 16384 B (Ampere+ async cp.async double buffer); d=64 -> 8192 B
        2 * 2 * 16 * head_dim * 2
    }
}

#[inline]
pub const fn flash_attn_tc_dyn_smem_bytes_for_cc(head_dim: u32, cc_major: i32) -> u32 {
    if head_dim >= 256 && cc_major >= 8 {
        // SM 8.0+: 32 KiB Q + 2-stage 32 KiB K+V = 64 KiB opt-in SMEM (`cp.async.wait_group 1`)
        4 * 16 * head_dim * 2 + 2 * 2 * 16 * head_dim * 2
    } else {
        // Keep 2-stage K+V ping-pong buffer (16 KiB d=128, 8 KiB d=64) across all CCs,
        // and 1-stage K+V + SMEM Q (48 KiB d=256) on SM 7.5 so d=256 fits 64 KiB carveout with 0 spills.
        flash_attn_tc_dyn_smem_bytes(head_dim)
    }
}

pub const GEMM_I8_TC_M64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_m64",
    bm: 64,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_QKV_I8_TC_M32_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_qkv_i8_tc_m32",
    bm: 32,
    bn: 32,
    bk: 64,
    warps_m: 2,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_QKV_I8_TC_M32N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_qkv_i8_tc_m32n64",
    bm: 32,
    bn: 64,
    bk: 64,
    warps_m: 2,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_QKV_I8_TC_M64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_qkv_i8_tc_m64",
    bm: 64,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_I8_TC_M16_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_m16",
    bm: 16,
    bn: 32,
    bk: 64,
    warps_m: 1,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_QKV_I8_TC_M16_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_qkv_i8_tc_m16",
    bm: 16,
    bn: 32,
    bk: 64,
    warps_m: 1,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_M16_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_m16",
    bm: 16,
    bn: 128,
    bk: 32,
    warps_m: 1,
    warps_n: 8,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_M64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_m64",
    bm: 64,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 8,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_m64n64",
    bm: 64,
    bn: 64,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_m32n64",
    bm: 32,
    bn: 64,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_m64_sk",
    bm: 64,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 8,
    double_buffer: true,
};

pub const GEMM_I8_TC_ROW_M128_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_row_m128",
    bm: 128,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_I8_TC_ROW_M128N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_row_m128n64",
    bm: 128,
    bn: 64,
    bk: 64,
    warps_m: 4,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_I8_TC_G128_M128_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_g128_m128",
    bm: 128,
    bn: 128,
    bk: 64,
    warps_m: 4,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_I8_TC_G128_M128N64_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_i8_tc_g128_m128n64",
    bm: 128,
    bn: 64,
    bk: 64,
    warps_m: 4,
    warps_n: 2,
    double_buffer: true,
};

pub const GEMM_QKV_I8_TC_ROW_M128_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_qkv_i8_tc_row_m128",
    bm: 128,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_row_m128",
    bm: 128,
    bn: 128,
    bk: 64,
    warps_m: 4,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_row_m64n128",
    bm: 64,
    bn: 128,
    bk: 64,
    warps_m: 2,
    warps_n: 4,
    double_buffer: true,
};

pub const GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG: GemmTileConfig = GemmTileConfig {
    name: "gemm_gate_up_swiglu_i8_tc_row_m32n32",
    bm: 32,
    bn: 32,
    bk: 64,
    warps_m: 2,
    warps_n: 2,
    double_buffer: true,
};


/// Hardware capabilities and cache topology for a CUDA target GPU, captured once
/// during `CudaContext` initialization (or synthesized in unit tests) and threaded
/// into PTX generation, dynamic SMEM allocation, L2 persisting policies, and Split-K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaArchProfile {
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub l2_cache_bytes: i32,
    pub max_smem_optin: i32,
    pub max_smem_sm: i32,
    pub max_regs_sm: i32,
    pub max_threads_sm: i32,
    pub max_persisting_l2: i32,
    pub max_access_window_bytes: i32,
    pub driver_version: i32,
}

impl Default for CudaArchProfile {
    fn default() -> Self {
        Self::for_cc(7, 5)
    }
}

impl CudaArchProfile {
    /// Returns representative hardware defaults for a given CUDA compute capability.
    pub const fn for_cc(cc_major: i32, cc_minor: i32) -> Self {
        if cc_major >= 12 {
            Self {
                cc_major,
                cc_minor,
                sm_count: 170,
                l2_cache_bytes: 96 * 1024 * 1024,
                max_smem_optin: 100 * 1024,
                max_smem_sm: 100 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 1536,
                max_persisting_l2: 64 * 1024 * 1024,
                max_access_window_bytes: 128 * 1024 * 1024,
                driver_version: 12080,
            }
        } else if cc_major >= 9 {
            Self {
                cc_major,
                cc_minor,
                sm_count: 132,
                l2_cache_bytes: 50 * 1024 * 1024,
                max_smem_optin: 228 * 1024,
                max_smem_sm: 228 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 2048,
                max_persisting_l2: 40 * 1024 * 1024,
                max_access_window_bytes: 128 * 1024 * 1024,
                driver_version: 12000,
            }
        } else if cc_major == 8 && cc_minor >= 9 {
            Self {
                cc_major,
                cc_minor,
                sm_count: 128,
                l2_cache_bytes: 48 * 1024 * 1024,
                max_smem_optin: 100 * 1024,
                max_smem_sm: 100 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 1536,
                max_persisting_l2: 40 * 1024 * 1024,
                max_access_window_bytes: 128 * 1024 * 1024,
                driver_version: 12000,
            }
        } else if cc_major == 8 && cc_minor >= 6 {
            Self {
                cc_major,
                cc_minor,
                sm_count: 68,
                l2_cache_bytes: 6 * 1024 * 1024,
                max_smem_optin: 100 * 1024,
                max_smem_sm: 100 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 1536,
                max_persisting_l2: 4 * 1024 * 1024,
                max_access_window_bytes: 64 * 1024 * 1024,
                driver_version: 12000,
            }
        } else if cc_major >= 8 {
            Self {
                cc_major,
                cc_minor,
                sm_count: 108,
                l2_cache_bytes: 40 * 1024 * 1024,
                max_smem_optin: 164 * 1024,
                max_smem_sm: 164 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 2048,
                max_persisting_l2: 30 * 1024 * 1024,
                max_access_window_bytes: 128 * 1024 * 1024,
                driver_version: 12000,
            }
        } else {
            Self {
                cc_major,
                cc_minor,
                sm_count: 34,
                l2_cache_bytes: 4 * 1024 * 1024,
                max_smem_optin: 64 * 1024,
                max_smem_sm: 64 * 1024,
                max_regs_sm: 65536,
                max_threads_sm: 1024,
                max_persisting_l2: 0,
                max_access_window_bytes: 0,
                driver_version: 12000,
            }
        }
    }

    #[inline]
    pub const fn is_ampere_plus(&self) -> bool {
        (self.cc_major > 8 || (self.cc_major == 8 && self.cc_minor >= 0))
            && (self.driver_version == 0 || self.driver_version >= 11050)
    }
}

/// Resolves PTX `.version` and `.target` for `arch`, gating `sm_89`/`sm_120` behind
/// CUDA driver support and falling back cleanly to `sm_80` / `.version 7.5` on older drivers
/// (and `sm_75` on pre-11.5 drivers).
pub fn ptx_target_for_arch(arch: &CudaArchProfile) -> (&'static str, &'static str) {
    let drv = arch.driver_version;
    if drv > 0 && drv < 11050 {
        return if drv < 11000 {
            ("7.0", "sm_75")
        } else {
            ("7.5", "sm_75")
        };
    }
    let (cc_tgt, _) = ptx_arch_target_for_cc(arch.cc_major, arch.cc_minor);
    if cc_tgt == "sm_120" {
        if drv >= 12080 {
            ("8.7", "sm_120")
        } else if drv >= 12000 {
            ("8.0", "sm_89")
        } else if drv >= 11080 {
            ("7.8", "sm_89")
        } else {
            ("7.5", "sm_80")
        }
    } else if cc_tgt == "sm_89" {
        if drv >= 12000 {
            ("8.0", "sm_89")
        } else if drv >= 11080 {
            ("7.8", "sm_89")
        } else {
            ("7.5", "sm_80")
        }
    } else if cc_tgt == "sm_80" {
        ("7.5", "sm_80")
    } else {
        ("7.5", "sm_75")
    }
}

/// Computes the L2-driven CTA grid swizzle `grp_cap` at PTX JIT time so the
/// active co-resident weight + activation working set fits within ~70% of L2,
/// preserving `(32, 16, 8)` on 4 MiB Turing L2 and scaling up on 40-72 MiB GPUs.
pub fn compute_swizzle_grp_cap(
    arch: &CudaArchProfile,
    bm: u32,
    bn: u32,
    is_swiglu: bool,
) -> u32 {
    let base_cap: u32 = if bm <= 16 {
        32
    } else if bm <= 32 {
        16
    } else {
        8
    };
    let max_cap: u32 = if bm <= 16 {
        64
    } else if bm <= 32 {
        48
    } else {
        32
    };
    let l2 = arch.l2_cache_bytes.max(0) as u64;
    if l2 <= 8 * 1024 * 1024 {
        return base_cap;
    }
    const K_TYP: u64 = 4096;
    let w_factor: u64 = if is_swiglu { 2 } else { 1 };
    let l2_budget = (l2 * 7) / 10;
    let wave_n = ((arch.sm_count.max(1) as u64) / 8).clamp(4, 16);
    let weight_ws = wave_n * (bn as u64) * w_factor * K_TYP;
    let act_per_m = (bm as u64).max(16) * K_TYP;
    let rem = l2_budget.saturating_sub(weight_ws);
    let raw = (rem / act_per_m).max(1) as u32;
    let snapped = if raw >= 4 { (raw / 4) * 4 } else { raw };
    snapped.clamp(base_cap, max_cap)
}

/// Returns the number of SMEM pipeline stages for a Tensor-Core GEMM/SwiGLU tile config
/// on `arch` (2 on SM 7.5 or `< 96 KiB` opt-in SMEM; 3-4 `cp.async` stages on `SM 8.0+` `>= 96 KiB`).
pub fn gemm_tc_stages_for_profile(
    cfg: &GemmTileConfig,
    arch: &CudaArchProfile,
    is_swiglu: bool,
) -> u32 {
    if !cfg.double_buffer {
        return 1;
    }
    if !arch.is_ampere_plus() || arch.max_smem_optin < 96 * 1024 {
        return 2;
    }
    if is_swiglu && cfg.name == GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG.name && arch.max_smem_optin < 128 * 1024 {
        // Keep 2 stages (40 KiB static SMEM) on 96-100 KiB SM 8.6/8.9/12.0 GPUs so 2 CTAs/SM fit.
        return 2;
    }
    let stage_bytes = cfg.bm * cfg.bk + (if is_swiglu { 2 } else { 1 }) * cfg.bn * cfg.bk;
    let optin_limit = (arch.max_smem_optin.max(0) as u32).saturating_sub(1024);
    if arch.max_smem_optin >= 128 * 1024 {
        if 4 * stage_bytes <= optin_limit {
            4
        } else if 3 * stage_bytes <= optin_limit {
            3
        } else {
            2
        }
    } else if 4 * stage_bytes <= 49152 {
        4
    } else if 3 * stage_bytes <= optin_limit {
        3
    } else {
        2
    }
}

/// Returns total shared memory bytes required by a GEMM/SwiGLU kernel under `arch`.
pub fn gemm_tc_smem_bytes_for_profile(
    cfg: &GemmTileConfig,
    arch: &CudaArchProfile,
    is_swiglu: bool,
) -> u32 {
    let stages = gemm_tc_stages_for_profile(cfg, arch, is_swiglu);
    let swiglu_ep_min = if is_swiglu {
        let (ep_rows, ep_stride) = if (cfg.bm == 128 || cfg.name == GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG.name) && cfg.bn == 128 && cfg.bk >= 64 {
            (64, cfg.bn * 4 + 32)
        } else {
            (cfg.bm.min(32), cfg.bn * 4)
        };
        (ep_rows * ep_stride).max(cfg.bm * cfg.warps_n * 4)
    } else {
        0
    };
    let a_bytes = (stages * cfg.bm * cfg.bk).max(if is_swiglu {
        cfg.bm * cfg.warps_n * 4
    } else {
        0
    });
    let b_bytes = stages * cfg.bn * cfg.bk * (if is_swiglu { 2 } else { 1 });
    (a_bytes + b_bytes).max(swiglu_ep_min)
}

/// Returns the dynamic shared memory bytes (`smem_dyn[]`) to configure/pass when launching
/// a GEMM/SwiGLU kernel under `arch` (0 when static `.shared smem[<=48 KiB]` suffices).
pub fn gemm_tc_dyn_smem_bytes_for_profile(
    cfg: &GemmTileConfig,
    arch: &CudaArchProfile,
    is_swiglu: bool,
) -> u32 {
    let total = gemm_tc_smem_bytes_for_profile(cfg, arch, is_swiglu);
    if total > 49152 {
        total
    } else {
        0
    }
}

/// Returns the K+V SMEM pipeline depth (1-4 stages) for TC FlashAttention under `arch`.
pub fn flash_attn_tc_stages_for_profile(head_dim: u32, arch: &CudaArchProfile) -> u32 {
    if !arch.is_ampere_plus() {
        return if head_dim == 256 { 1 } else { 2 };
    }
    let kv_stage_bytes = 16 * head_dim * 2 * 2;
    let q_smem_bytes = if head_dim == 256 { 4 * 16 * head_dim * 2 } else { 0 };
    let optin = arch.max_smem_optin.max(0) as u32;
    if arch.max_smem_optin < 96 * 1024 {
        if q_smem_bytes + 2 * kv_stage_bytes + 1024 > optin {
            return 1;
        }
        return 2;
    }
    if arch.max_smem_optin >= 128 * 1024 && q_smem_bytes + 4 * kv_stage_bytes <= optin {
        4
    } else if head_dim <= 128 {
        4
    } else if q_smem_bytes + 3 * kv_stage_bytes <= optin {
        3
    } else if q_smem_bytes + 2 * kv_stage_bytes + 1024 > optin {
        1
    } else {
        2
    }
}

/// Returns dynamic SMEM bytes (`smem_dyn[]`) for `flash_attn_gqa_tc` under `arch`.
pub fn flash_attn_tc_dyn_smem_bytes_for_profile(head_dim: u32, arch: &CudaArchProfile) -> u32 {
    let q_smem_bytes = if head_dim == 256 {
        4 * 16 * head_dim * 2
    } else {
        0
    };
    let kv_stage_bytes = 16 * head_dim * 2 * 2;
    let stages = flash_attn_tc_stages_for_profile(head_dim, arch);
    q_smem_bytes + stages * kv_stage_bytes
}


/// Returns `(ptx_target, quant_mma_tier)` for a given CUDA `(cc_major, cc_minor)`.
#[inline]
pub fn ptx_arch_target_for_cc(cc_major: i32, cc_minor: i32) -> (&'static str, &'static str) {
    if cc_major >= 12 {
        ("sm_120", "NVFP4 mxf4nvf4.block_scale + FP8 + IMMA")
    } else if cc_major > 8 || (cc_major == 8 && cc_minor >= 9) {
        ("sm_89", "FP8 e4m3 (m16n8k32) + INT4 (m16n8k64) + IMMA")
    } else if cc_major >= 8 {
        ("sm_80", "INT4 (m16n8k64) + IMMA (m16n8k32.s8)")
    } else {
        ("sm_75", "INT4 (m8n8k32.s4) + IMMA (m8n8k16.s8)")
    }
}
