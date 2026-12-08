// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Runtime CPU feature detection and horizontal SIMD reduction helpers.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

// CPU Feature Detection

#[inline]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("avx2") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("fma") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("f16c") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

static AVX512_ENV_DISABLED: OnceLock<bool> = OnceLock::new();

/// Internal testing toggle: returns `true` when `GERU_DISABLE_AVX512=1` is set
/// (cached once per process; unset = `false`, zero runtime overhead).
#[inline]
pub fn avx512_env_disabled() -> bool {
    *AVX512_ENV_DISABLED.get_or_init(|| {
        std::env::var("GERU_DISABLE_AVX512")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

#[inline]
pub fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    { !avx512_env_disabled() && is_x86_feature_detected!("avx512f") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_avx512vl() -> bool {
    #[cfg(target_arch = "x86_64")]
    { !avx512_env_disabled() && is_x86_feature_detected!("avx512vl") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_avx512bw() -> bool {
    #[cfg(target_arch = "x86_64")]
    { !avx512_env_disabled() && is_x86_feature_detected!("avx512bw") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_avx512dq() -> bool {
    #[cfg(target_arch = "x86_64")]
    { !avx512_env_disabled() && is_x86_feature_detected!("avx512dq") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_avx512bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !avx512_env_disabled()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bf16")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn has_avx512vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !avx512_env_disabled()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Strict AVX-512 VNNI gate: only true on CPUs where the *entire* target_feature set of the
/// AVX-512 VNNI kernels (`avx512f,avx512vnni,avx512bw,avx512vl`) is present.
///
/// Intel 12th-15th Gen desktop/laptop CPUs support VEX-encoded `avxvnni` but NOT `avx512vl`;
/// executing AVX-512VL-enabled code there emits EVEX ymm16-31 instructions and raises an
/// illegal-instruction fault. Such CPUs must instead take the VEX-encoded
/// `avxvnni` dispatch path below.
#[inline]
pub fn has_avx512vnni_vl() -> bool {
    has_avx512vnni()
}

#[inline]
pub fn has_avxvnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("avxvnni") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// "Any VNNI capability" helper: true on AVX-512 VNNI CPUs (AMD Zen 4/5, Intel Xeon/Icelake+)
/// as well as AVX-VNNI-only Intel 12th-15th Gen consumer CPUs.
///
/// Dispatchers must still discriminate with [`has_avx512vnni_vl()`] before entering any kernel
/// compiled with `avx512f/avx512vnni/avx512bw/avx512vl`; AVX-VNNI-only CPUs route to the
/// VEX-encoded `avxvnni,avx2` variants and never execute code with unimplemented features.
#[inline]
pub fn has_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    { has_avx512vnni_vl() || has_avxvnni() }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Selects which compiled VNNI microkernel variant a GEMV/GEMM caller may execute.
///
/// Must be obtained from the feature-detection helpers, never constructed ad hoc:
/// - [`VnniPath::Avx512`] requires `has_avx512vnni_vl()` (avx512f+vnni+bw+vl all present),
/// - [`VnniPath::Vex`] requires `has_avxvnni()` (VEX-encoded AVX-VNNI, Intel 12th-15th Gen),
/// - [`VnniPath::None`] otherwise (plain AVX2 / scalar kernels).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VnniPath {
    /// AVX-512 VNNI+VL CPU: kernels compiled with `avx512f,avx512vnni,avx512bw,avx512vl`.
    Avx512,
    /// AVX-VNNI-only CPU (no AVX-512VL): VEX-encoded kernels compiled with `avxvnni,avx2`.
    Vex,
    /// No VNNI support: AVX2 or scalar kernels.
    None,
}

/// Detects the fastest safe VNNI dispatch level for the current CPU.
pub fn detect_vnni_path() -> VnniPath {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vnni_vl() {
            VnniPath::Avx512
        } else if has_avxvnni() && has_avx2() {
            VnniPath::Vex
        } else {
            VnniPath::None
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        VnniPath::None
    }
}

// TRUE 512-bit ZMM VNNI microkernel (MR = 4, NR = 8)

/// Runtime dispatch gate for the paired 512-bit ZMM path (strict CPUID gating:
/// never route a CPU to a kernel that needs a feature it lacks).
#[inline]
pub fn pair_q8_1_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512vnni_vl() && has_fma() && has_f16c()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Full pair-dispatch eligibility for one matmul call: one-or-more whole
/// 8-token groups (odd / sub-8-token sequences are zero-padded to the next
/// 8-token group -- see `quantize_matrix_q8_1_pairs_padded` -- so real-world
/// odd-sized feeds reach the ZMM ukernel at its full-group cost), whole
/// 32-float K-blocks, and weight row tiles that are multiples of 4.
#[inline]
pub fn pair_q8_1_dispatch_eligible(seq_len: usize, in_dim: usize, out_dim: usize) -> bool {
    seq_len >= 8
        && in_dim >= 32
        && in_dim % 32 == 0
        && out_dim % 4 == 0
        && pair_q8_1_supported()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
// SAFETY: intrinsic helper. Uses baseline AVX-512F `vextractf64x4` instead of AVX-512DQ
// `_mm512_extractf32x8_ps` so callers without `avx512dq` inline a single 1-cycle register move
// rather than spilling 16 ZMM accumulators across outline calls.
pub(super) unsafe fn extract_f32x8_hi(v: __m512) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
// SAFETY: intrinsic helper. Extracts low and high 256-bit halves and horizontally sums each.
pub(super) unsafe fn hsum512_pair_f32(v: __m512) -> (f32, f32) { unsafe {
    let lo = _mm512_castps512_ps256(v);
    let hi = extract_f32x8_hi(v);
    (hsum256_ps(lo), hsum256_ps(hi))
}}

/// Sums the 8 lanes of an AVX2 `__m256` vector into a scalar `f32`.
///
/// # Safety
///
/// Caller guarantees `avx` / `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: __m256) -> f32 {
    // SAFETY: Caller guarantees AVX/AVX2 intrinsics are available on the current CPU.
    unsafe {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let total = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(total)
}}
