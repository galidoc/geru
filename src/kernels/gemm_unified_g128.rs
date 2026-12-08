// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unified group-128 INT8 microkernels across AVX-512 VNNI, AVX2, AVX-VNNI, and scalar.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::gemm_q8_4t::{pf_hint_to_mode};
use super::gemm_unified_row::{UnifiedG128PairBlock};
#[cfg(target_arch = "x86_64")]
use super::gemm_unified_row::{hsum256_epi32, hsum_4r_i32_avx2, hsum_4r_pair_i32_avx512, unified_i8_4r_2t_avx2_i32_block, unified_i8_4r_3t_avx2_i32_block};

// UnifiedI8RowG128Aux (11, W_down) microkernels.

#[cfg(target_arch = "x86_64")]
macro_rules! unified_i8_g128_4r_8t_vnni512_body {
    (
        $tetrad_body_ptr:expr,
        $gs0:expr, $gs1:expr, $gs2:expr, $gs3:expr,
        $xp0:expr, $xp1:expr, $xp2:expr, $xp3:expr,
        $n_groups:expr, $group_offset:expr, $pf_mode:expr, $pf_xp:expr,
        $cp0:ident, $cp1:ident, $cp2:ident, $cp3:ident
    ) => {{
        for g in 0..$n_groups {
            let g_abs = $group_offset + g;
            let b_base = g_abs * 4;
            let grp_ptr = $tetrad_body_ptr.add(b_base * 512);

            if $pf_mode != 0 {
                let pf = grp_ptr.wrapping_add(4 * 512) as *const i8;
                if $pf_mode == 2 {
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
                }
            }

            if $pf_xp {
                let xp_off = (g + 2) * std::mem::size_of::<UnifiedG128PairBlock>();
                _mm_prefetch(($xp0.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp1.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp2.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp3.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
            }

            let bp0 = $xp0.get_unchecked(g);
            let bp1 = $xp1.get_unchecked(g);
            let bp2 = $xp2.get_unchecked(g);
            let bp3 = $xp3.get_unchecked(g);

            let mut a00 = _mm512_setzero_si512();
            let mut a01 = _mm512_setzero_si512();
            let mut a02 = _mm512_setzero_si512();
            let mut a03 = _mm512_setzero_si512();
            let mut a10 = _mm512_setzero_si512();
            let mut a11 = _mm512_setzero_si512();
            let mut a12 = _mm512_setzero_si512();
            let mut a13 = _mm512_setzero_si512();
            let mut a20 = _mm512_setzero_si512();
            let mut a21 = _mm512_setzero_si512();
            let mut a22 = _mm512_setzero_si512();
            let mut a23 = _mm512_setzero_si512();
            let mut a30 = _mm512_setzero_si512();
            let mut a31 = _mm512_setzero_si512();
            let mut a32 = _mm512_setzero_si512();
            let mut a33 = _mm512_setzero_si512();

            for sub in 0..4usize {
                let s_ptr = grp_ptr.add(sub * 512);
                let x0 = _mm512_load_si512(bp0.u_pair[sub].as_ptr() as *const __m512i);
                let x1 = _mm512_load_si512(bp1.u_pair[sub].as_ptr() as *const __m512i);
                let x2 = _mm512_load_si512(bp2.u_pair[sub].as_ptr() as *const __m512i);
                let x3 = _mm512_load_si512(bp3.u_pair[sub].as_ptr() as *const __m512i);

                let w0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr as *const __m256i));
                a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                a01 = _mm512_dpbusd_epi32(a01, x1, w0);
                a02 = _mm512_dpbusd_epi32(a02, x2, w0);
                a03 = _mm512_dpbusd_epi32(a03, x3, w0);

                let w1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(32) as *const __m256i));
                a10 = _mm512_dpbusd_epi32(a10, x0, w1);
                a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                a12 = _mm512_dpbusd_epi32(a12, x2, w1);
                a13 = _mm512_dpbusd_epi32(a13, x3, w1);

                let w2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(64) as *const __m256i));
                a20 = _mm512_dpbusd_epi32(a20, x0, w2);
                a21 = _mm512_dpbusd_epi32(a21, x1, w2);
                a22 = _mm512_dpbusd_epi32(a22, x2, w2);
                a23 = _mm512_dpbusd_epi32(a23, x3, w2);

                let w3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(96) as *const __m256i));
                a30 = _mm512_dpbusd_epi32(a30, x0, w3);
                a31 = _mm512_dpbusd_epi32(a31, x1, w3);
                a32 = _mm512_dpbusd_epi32(a32, x2, w3);
                a33 = _mm512_dpbusd_epi32(a33, x3, w3);
            }

            let gs_4 = _mm_set_epi32(
                *$gs3.get_unchecked(g_abs) as i32,
                *$gs2.get_unchecked(g_abs) as i32,
                *$gs1.get_unchecked(g_abs) as i32,
                *$gs0.get_unchecked(g_abs) as i32,
            );
            let b_4r_pair = _mm256_broadcastsi128_si256(_mm_slli_epi32(gs_4, 7));

            // Reduce each 4r x 2t group sum to exact i32 before subtracting 128 * gs
            // so zero-point cancellation stays exact in integer arithmetic.
            let s0 = hsum_4r_pair_i32_avx512(a00, a10, a20, a30);
            let dx0 = _mm256_loadu_ps(bp0.dx_pair.as_ptr().add(4));
            $cp0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, b_4r_pair)), dx0, $cp0);

            let s1 = hsum_4r_pair_i32_avx512(a01, a11, a21, a31);
            let dx1 = _mm256_loadu_ps(bp1.dx_pair.as_ptr().add(4));
            $cp1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, b_4r_pair)), dx1, $cp1);

            let s2 = hsum_4r_pair_i32_avx512(a02, a12, a22, a32);
            let dx2 = _mm256_loadu_ps(bp2.dx_pair.as_ptr().add(4));
            $cp2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s2, b_4r_pair)), dx2, $cp2);

            let s3 = hsum_4r_pair_i32_avx512(a03, a13, a23, a33);
            let dx3 = _mm256_loadu_ps(bp3.dx_pair.as_ptr().add(4));
            $cp3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s3, b_4r_pair)), dx3, $cp3);
        }
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! unified_i8_g128_4r_6t_vnni512_body {
    (
        $tetrad_body_ptr:expr,
        $gs0:expr, $gs1:expr, $gs2:expr, $gs3:expr,
        $xp0:expr, $xp1:expr, $xp2:expr,
        $n_groups:expr, $group_offset:expr, $pf_mode:expr, $pf_xp:expr,
        $cp0:ident, $cp1:ident, $cp2:ident
    ) => {{
        for g in 0..$n_groups {
            let g_abs = $group_offset + g;
            let b_base = g_abs * 4;
            let grp_ptr = $tetrad_body_ptr.add(b_base * 512);

            if $pf_mode != 0 {
                let pf = grp_ptr.wrapping_add(4 * 512) as *const i8;
                if $pf_mode == 2 {
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
                }
            }

            if $pf_xp {
                let xp_off = (g + 2) * std::mem::size_of::<UnifiedG128PairBlock>();
                _mm_prefetch(($xp0.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp1.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp2.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
            }

            let bp0 = $xp0.get_unchecked(g);
            let bp1 = $xp1.get_unchecked(g);
            let bp2 = $xp2.get_unchecked(g);

            let mut a00 = _mm512_setzero_si512();
            let mut a01 = _mm512_setzero_si512();
            let mut a02 = _mm512_setzero_si512();
            let mut a10 = _mm512_setzero_si512();
            let mut a11 = _mm512_setzero_si512();
            let mut a12 = _mm512_setzero_si512();
            let mut a20 = _mm512_setzero_si512();
            let mut a21 = _mm512_setzero_si512();
            let mut a22 = _mm512_setzero_si512();
            let mut a30 = _mm512_setzero_si512();
            let mut a31 = _mm512_setzero_si512();
            let mut a32 = _mm512_setzero_si512();

            for sub in 0..4usize {
                let s_ptr = grp_ptr.add(sub * 512);
                let x0 = _mm512_load_si512(bp0.u_pair[sub].as_ptr() as *const __m512i);
                let x1 = _mm512_load_si512(bp1.u_pair[sub].as_ptr() as *const __m512i);
                let x2 = _mm512_load_si512(bp2.u_pair[sub].as_ptr() as *const __m512i);

                let w0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr as *const __m256i));
                a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                a01 = _mm512_dpbusd_epi32(a01, x1, w0);
                a02 = _mm512_dpbusd_epi32(a02, x2, w0);

                let w1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(32) as *const __m256i));
                a10 = _mm512_dpbusd_epi32(a10, x0, w1);
                a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                a12 = _mm512_dpbusd_epi32(a12, x2, w1);

                let w2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(64) as *const __m256i));
                a20 = _mm512_dpbusd_epi32(a20, x0, w2);
                a21 = _mm512_dpbusd_epi32(a21, x1, w2);
                a22 = _mm512_dpbusd_epi32(a22, x2, w2);

                let w3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(s_ptr.add(96) as *const __m256i));
                a30 = _mm512_dpbusd_epi32(a30, x0, w3);
                a31 = _mm512_dpbusd_epi32(a31, x1, w3);
                a32 = _mm512_dpbusd_epi32(a32, x2, w3);
            }

            let gs_4 = _mm_set_epi32(
                *$gs3.get_unchecked(g_abs) as i32,
                *$gs2.get_unchecked(g_abs) as i32,
                *$gs1.get_unchecked(g_abs) as i32,
                *$gs0.get_unchecked(g_abs) as i32,
            );
            let b_4r_pair = _mm256_broadcastsi128_si256(_mm_slli_epi32(gs_4, 7));

            let s0 = hsum_4r_pair_i32_avx512(a00, a10, a20, a30);
            let dx0 = _mm256_loadu_ps(bp0.dx_pair.as_ptr().add(4));
            $cp0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0, b_4r_pair)), dx0, $cp0);

            let s1 = hsum_4r_pair_i32_avx512(a01, a11, a21, a31);
            let dx1 = _mm256_loadu_ps(bp1.dx_pair.as_ptr().add(4));
            $cp1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1, b_4r_pair)), dx1, $cp1);

            let s2 = hsum_4r_pair_i32_avx512(a02, a12, a22, a32);
            let dx2 = _mm256_loadu_ps(bp2.dx_pair.as_ptr().add(4));
            $cp2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s2, b_4r_pair)), dx2, $cp2);
        }
    }};
}

/// AVX-512 VNNI 4r x 8t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`):
/// horizontally reduces each 128-element group in `i32` before subtracting `128 * group_sum[r, g]`
/// and accumulating into `4` YMM `f32` pair accumulators (`<= 25 ZMMs`, `0` spills).
///
/// # Safety
/// `tetrad_body_ptr` must cover `n_groups * 2048` bytes; `gs0..gs3` cover `n_groups`; `xp0..xp3` cover `n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[inline(never)]
unsafe fn gemm_ukernel_unified_i8_g128_4r_8t_vnni512_impl<const PF_MODE: u8>(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    xp3: &[UnifiedG128PairBlock],
    n_groups: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_g128_4r_8t_vnni512` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (mut cp0, mut cp1, mut cp2, mut cp3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        unified_i8_g128_4r_8t_vnni512_body!(
            tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, n_groups, 0, PF_MODE, true,
            cp0, cp1, cp2, cp3
        );
        let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
        let dw_pair = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(dw_128), dw_128);
        let mut out = [[0.0f32; 8]; 4];
        for (p, cp) in [cp0, cp1, cp2, cp3].into_iter().enumerate() {
            let mut vals = [0.0f32; 8];
            _mm256_storeu_ps(vals.as_mut_ptr(), _mm256_mul_ps(cp, dw_pair));
            for r in 0..4usize {
                out[r][p * 2] = vals[r];
                out[r][p * 2 + 1] = vals[r + 4];
            }
        }
        out
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support. `tetrad_body_ptr` must cover `n_groups * 2048` readable
/// bytes, `gs0..gs3` and `xp0..xp3` must each have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_8t_vnni512(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    xp3: &[UnifiedG128PairBlock],
    n_groups: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `gs0..gs3`, `xp0..xp3` bounds and AVX-512 availability.
    unsafe {
        match pf_hint_to_mode(pf_hint) {
            1 => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_impl::<1>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, n_groups),
            2 => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_impl::<2>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, n_groups),
            _ => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_impl::<0>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, n_groups),
        }
    }
}

/// KC-sliced AVX-512 VNNI 4r x 8t microkernel for wide-K `UnifiedI8RowG128Aux` (`11`, e.g. `Qwen3-4B` `W_down`):
/// accumulates `4` YMM `f32` accumulators (`acc_ptr[0..32]`), matching [`gemm_ukernel_unified_i8_g128_4r_8t_vnni512`] (`0` ULP drift, `0` ZMM spills).
///
/// # Safety
/// `acc_ptr` must cover `32` writable `f32`s; `gs0..gs3` cover `group_offset + n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[inline(never)]
pub(super) unsafe fn gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    tetrad_body_ptr: *const u8,
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    xp3: &[UnifiedG128PairBlock],
    acc_ptr: *mut f32,
    n_groups: usize,
    group_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (mut cp0, mut cp1, mut cp2, mut cp3) = if init_zero {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            (
                _mm256_loadu_ps(acc_ptr),
                _mm256_loadu_ps(acc_ptr.add(8)),
                _mm256_loadu_ps(acc_ptr.add(16)),
                _mm256_loadu_ps(acc_ptr.add(24)),
            )
        };
        unified_i8_g128_4r_8t_vnni512_body!(
            tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, n_groups, group_offset, PF_MODE, PF_XP,
            cp0, cp1, cp2, cp3
        );
        _mm256_storeu_ps(acc_ptr, cp0);
        _mm256_storeu_ps(acc_ptr.add(8), cp1);
        _mm256_storeu_ps(acc_ptr.add(16), cp2);
        _mm256_storeu_ps(acc_ptr.add(24), cp3);
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support. `tetrad_body_ptr` must cover `(group_offset + n_groups) * 2048`
/// readable bytes, `gs0..gs3` and `xp0..xp3` must have length `>= group_offset + n_groups`, and `acc_ptr` must cover `32` writable `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice(
    tetrad_body_ptr: *const u8,
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    xp3: &[UnifiedG128PairBlock],
    acc_ptr: *mut f32,
    n_groups: usize,
    group_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `gs0..gs3`, `xp0..xp3`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
        match (pf_hint_to_mode(pf_hint), pf_xp) {
            (1, false) => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<1, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
            (1, true)  => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<1, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
            (2, false) => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<2, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
            (2, true)  => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<2, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
            (_, false) => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<0, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
            (_, true)  => gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<0, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, xp3, acc_ptr, n_groups, group_offset, init_zero),
        }
    }
}

/// Finalizes the `4` YMM `f32` pair accumulators (`acc_ptr[0..32]`) produced by
/// [`gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice`].
///
/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support, and `acc_ptr` must be valid for `32` `f32` reads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn finalize_unified_i8_g128_4r_8t_acc_avx512(
    acc_ptr: *const f32,
    row_scales_4: [f32; 4],
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees `acc_ptr` covers `32` readable `f32` elements and AVX-512 intrinsics are enabled.
    unsafe {
        let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
        let dw_pair = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(dw_128), dw_128);
        let mut out = [[0.0f32; 8]; 4];
        for p in 0..4usize {
            let mut vals = [0.0f32; 8];
            let cp = _mm256_loadu_ps(acc_ptr.add(p * 8));
            _mm256_storeu_ps(vals.as_mut_ptr(), _mm256_mul_ps(cp, dw_pair));
            for r in 0..4usize {
                out[r][p * 2] = vals[r];
                out[r][p * 2 + 1] = vals[r + 4];
            }
        }
        out
    }
}

/// AVX-512 VNNI 4r x 6t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`):
/// shares `x0..x2` across all `4` rows and reduces in `i32` (`3 YMM + 12 ZMM + 3 X + 1 W = 19/32` registers, `0` spills).
///
/// # Safety
/// `tetrad_body_ptr` must cover `n_groups * 2048` bytes; `gs0..gs3` and `xp0..xp2` cover `n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn gemm_ukernel_unified_i8_g128_4r_6t_vnni512_impl<const PF_MODE: u8>(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    n_groups: usize,
) -> [[f32; 6]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_g128_4r_6t_vnni512` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (mut cp0, mut cp1, mut cp2) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        unified_i8_g128_4r_6t_vnni512_body!(
            tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, n_groups, 0, PF_MODE, true,
            cp0, cp1, cp2
        );
        let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
        let dw_pair = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(dw_128), dw_128);
        let mut out = [[0.0f32; 6]; 4];
        for (p, cp) in [cp0, cp1, cp2].into_iter().enumerate() {
            let mut vals = [0.0f32; 8];
            _mm256_storeu_ps(vals.as_mut_ptr(), _mm256_mul_ps(cp, dw_pair));
            for r in 0..4usize {
                out[r][p * 2] = vals[r];
                out[r][p * 2 + 1] = vals[r + 4];
            }
        }
        out
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support. `tetrad_body_ptr` must cover `n_groups * 2048` readable
/// bytes, and `gs0..gs3` and `xp0..xp2` must each have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_6t_vnni512(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    n_groups: usize,
    pf_hint: i32,
) -> [[f32; 6]; 4] {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `gs0..gs3`, `xp0..xp2` bounds and AVX-512 availability.
    unsafe {
        match pf_hint_to_mode(pf_hint) {
            1 => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_impl::<1>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, n_groups),
            2 => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_impl::<2>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, n_groups),
            _ => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_impl::<0>(tetrad_body_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp0, xp1, xp2, n_groups),
        }
    }
}

/// KC-sliced AVX-512 VNNI 4r x 6t microkernel for wide-K `UnifiedI8RowG128Aux` (`11`, `W_down`):
/// accumulates `3` YMM `f32` pair accumulators into `acc_ptr[0..24]` (`0` ULP drift vs [`gemm_ukernel_unified_i8_g128_4r_6t_vnni512`]).
///
/// # Safety
/// `acc_ptr` must cover `24` writable `f32`s; `gs0..gs3` cover `group_offset + n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) unsafe fn gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    tetrad_body_ptr: *const u8,
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    acc_ptr: *mut f32,
    n_groups: usize,
    group_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (mut cp0, mut cp1, mut cp2) = if init_zero {
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps())
        } else {
            (
                _mm256_loadu_ps(acc_ptr),
                _mm256_loadu_ps(acc_ptr.add(8)),
                _mm256_loadu_ps(acc_ptr.add(16)),
            )
        };
        unified_i8_g128_4r_6t_vnni512_body!(
            tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, n_groups, group_offset, PF_MODE, PF_XP,
            cp0, cp1, cp2
        );
        _mm256_storeu_ps(acc_ptr, cp0);
        _mm256_storeu_ps(acc_ptr.add(8), cp1);
        _mm256_storeu_ps(acc_ptr.add(16), cp2);
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support. `tetrad_body_ptr` must cover `(group_offset + n_groups) * 2048`
/// readable bytes, `gs0..gs3` and `xp0..xp2` must have length `>= group_offset + n_groups`, and `acc_ptr` must cover `24` writable `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice(
    tetrad_body_ptr: *const u8,
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    xp0: &[UnifiedG128PairBlock],
    xp1: &[UnifiedG128PairBlock],
    xp2: &[UnifiedG128PairBlock],
    acc_ptr: *mut f32,
    n_groups: usize,
    group_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `gs0..gs3`, `xp0..xp2`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
        match (pf_hint_to_mode(pf_hint), pf_xp) {
            (1, false) => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<1, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
            (1, true)  => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<1, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
            (2, false) => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<2, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
            (2, true)  => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<2, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
            (_, false) => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<0, false>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
            (_, true)  => gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<0, true>(tetrad_body_ptr, gs0, gs1, gs2, gs3, xp0, xp1, xp2, acc_ptr, n_groups, group_offset, init_zero),
        }
    }
}

/// Finalizes the `3` YMM `f32` pair accumulators (`acc_ptr[0..24]`) produced by
/// [`gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice`].
///
/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support, and `acc_ptr` must be valid for `24` `f32` reads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn finalize_unified_i8_g128_4r_6t_acc_avx512(
    acc_ptr: *const f32,
    row_scales_4: [f32; 4],
) -> [[f32; 6]; 4] {
    // SAFETY: Caller guarantees `acc_ptr` covers `24` readable `f32` elements and AVX-512 intrinsics are enabled.
    unsafe {
        let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
        let dw_pair = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(dw_128), dw_128);
        let mut out = [[0.0f32; 6]; 4];
        for p in 0..3usize {
            let mut vals = [0.0f32; 8];
            let cp = _mm256_loadu_ps(acc_ptr.add(p * 8));
            _mm256_storeu_ps(vals.as_mut_ptr(), _mm256_mul_ps(cp, dw_pair));
            for r in 0..4usize {
                out[r][p * 2] = vals[r];
                out[r][p * 2 + 1] = vals[r + 4];
            }
        }
        out
    }
}

/// AVX-512 VNNI 4r x 1t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`) on `seq_len < 8` / `N=1` (`0` ZMM spills).
///
/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA support. `tetrad_body_ptr` must cover `n_groups * 2048` readable
/// bytes, `x_u8` must cover `n_groups * 128` elements, and `gs0..gs3` and `dx_groups` must have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn vec_dot_unified_i8_g128_4r_1t_vnni512(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    x_u8: &[u8],
    dx_groups: &[f32],
    n_groups: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512 intrinsics and `n_groups` bounds on `tetrad_body_ptr`, `gs0..gs3`, `x_u8`, and `dx_groups`.
    unsafe {
        let mut c = _mm_setzero_ps();
        let v_zero = _mm512_setzero_si512();
        let x_ptr = x_u8.as_ptr();

        for g in 0..n_groups {
            let mut acc01 = v_zero;
            let mut acc23 = v_zero;
            let b_base = g * 4;
            for sub in 0..4usize {
                let b = b_base + sub;
                let x_512 = _mm512_broadcast_i64x4(_mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i));
                let p_blk = tetrad_body_ptr.add(b * 512);
                acc01 = _mm512_dpbusd_epi32(acc01, x_512, _mm512_loadu_si512(p_blk as *const __m512i));
                acc23 = _mm512_dpbusd_epi32(acc23, x_512, _mm512_loadu_si512(p_blk.add(64) as *const __m512i));
            }
            // Reduce each row's 8 i32 lanes and subtract the u8 zero-point bias in exact i32
            // before scaling by dx so large positive/negative terms cancel without FP32 loss or overflow.
            let sums_i32 = hsum_4r_i32_avx2(
                _mm512_castsi512_si256(acc01),
                _mm512_extracti64x4_epi64::<1>(acc01),
                _mm512_castsi512_si256(acc23),
                _mm512_extracti64x4_epi64::<1>(acc23),
            );
            let v_gs = _mm_set_epi32(
                *gs3.get_unchecked(g) as i32,
                *gs2.get_unchecked(g) as i32,
                *gs1.get_unchecked(g) as i32,
                *gs0.get_unchecked(g) as i32,
            );
            let unbiased = _mm_sub_epi32(sums_i32, _mm_slli_epi32(v_gs, 7));
            let v_dx = _mm_set1_ps(*dx_groups.get_unchecked(g));
            c = _mm_add_ps(c, _mm_mul_ps(_mm_cvtepi32_ps(unbiased), v_dx));
        }

        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), _mm_mul_ps(c, _mm_loadu_ps(row_scales_4.as_ptr())));
        out
    }
}

/// Saturation-proof AVX2 4r x 3t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`):
/// `0` YMM stack spills inside the 4-block group K-loop and bit-exact 4-row group reduction.
///
/// # Safety
///
/// Requires AVX2 support. `tetrad_body_ptr` must cover `n_groups * 2048` readable bytes,
/// `x0_q..x2_q` must cover `n_groups * 128` elements, and `dx0_groups..dx2_groups` must have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_3t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x0_q: &[u8],
    x1_q: &[u8],
    x2_q: &[u8],
    dx0_groups: &[f32],
    dx1_groups: &[f32],
    dx2_groups: &[f32],
    n_groups: usize,
) -> [[f32; 3]; 4] {
    if n_groups == 0 {
        return [[0.0f32; 3]; 4];
    }
    debug_assert!(
        x0_q.len() >= n_groups * 128
            && x1_q.len() >= n_groups * 128
            && x2_q.len() >= n_groups * 128
            && dx0_groups.len() >= n_groups
            && dx1_groups.len() >= n_groups
            && dx2_groups.len() >= n_groups
    );
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let p0 = x0_q.as_ptr();
    let p1 = x1_q.as_ptr();
    let p2 = x2_q.as_ptr();

    for g in 0..n_groups {
        // SAFETY: `g < n_groups`, so `tetrad_body_ptr + g * 2048` and `p* + g * 128` cover 4 quantized blocks, and `dx*_groups` have length `>= n_groups`.
        let (c, dx0, dx1, dx2) = unsafe {
            (
                unified_i8_4r_3t_avx2_i32_block(
                    tetrad_body_ptr.add(g * 2048),
                    p0.add(g * 128),
                    p1.add(g * 128),
                    p2.add(g * 128),
                    4,
                ),
                *dx0_groups.get_unchecked(g),
                *dx1_groups.get_unchecked(g),
                *dx2_groups.get_unchecked(g),
            )
        };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s2 = unsafe { hsum_4r_i32_avx2(c[0][2], c[1][2], c[2][2], c[3][2]) };
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_set1_ps(dx0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(dx1)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_cvtepi32_ps(s2), _mm_set1_ps(dx2)));
    }
    // SAFETY: `row_scales_4` is a `[f32; 4]` (16 readable bytes).
    let v_sw = unsafe { _mm_loadu_ps(row_scales_4.as_ptr()) };
    let mut o0 = [0.0f32; 4];
    let mut o1 = [0.0f32; 4];
    let mut o2 = [0.0f32; 4];
    // SAFETY: `o0`, `o1`, and `o2` are `[f32; 4]` arrays (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), _mm_mul_ps(acc0, v_sw));
        _mm_storeu_ps(o1.as_mut_ptr(), _mm_mul_ps(acc1, v_sw));
        _mm_storeu_ps(o2.as_mut_ptr(), _mm_mul_ps(acc2, v_sw));
    }
    [
        [o0[0], o1[0], o2[0]],
        [o0[1], o1[1], o2[1]],
        [o0[2], o1[2], o2[2]],
        [o0[3], o1[3], o2[3]],
    ]
}

/// Saturation-proof AVX2 4r x 2t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`) (`0` YMM spills).
///
/// # Safety
///
/// Requires AVX2 support. `tetrad_body_ptr` must cover `n_groups * 2048` readable bytes,
/// `x0_q`/`x1_q` must cover `n_groups * 128` elements, and `dx0_groups`/`dx1_groups` must have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_2t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x0_q: &[u8],
    x1_q: &[u8],
    dx0_groups: &[f32],
    dx1_groups: &[f32],
    n_groups: usize,
) -> [[f32; 2]; 4] {
    if n_groups == 0 {
        return [[0.0f32; 2]; 4];
    }
    debug_assert!(
        x0_q.len() >= n_groups * 128
            && x1_q.len() >= n_groups * 128
            && dx0_groups.len() >= n_groups
            && dx1_groups.len() >= n_groups
    );
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let p0 = x0_q.as_ptr();
    let p1 = x1_q.as_ptr();

    for g in 0..n_groups {
        // SAFETY: Caller guarantees `tetrad_body_ptr` covers `n_groups * 2048` bytes, `x*_q` cover `n_groups * 128` elements, `dx*_groups.len() >= n_groups`, and AVX2 is enabled.
        let (c, dx0, dx1) = unsafe {
            (
                unified_i8_4r_2t_avx2_i32_block(
                    tetrad_body_ptr.add(g * 2048),
                    p0.add(g * 128),
                    p1.add(g * 128),
                    4,
                ),
                *dx0_groups.get_unchecked(g),
                *dx1_groups.get_unchecked(g),
            )
        };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_set1_ps(dx0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(dx1)));
    }
    // SAFETY: `row_scales_4` is a `[f32; 4]` (16 readable bytes).
    let v_sw = unsafe { _mm_loadu_ps(row_scales_4.as_ptr()) };
    let mut o0 = [0.0f32; 4];
    let mut o1 = [0.0f32; 4];
    // SAFETY: `o0` and `o1` are `[f32; 4]` arrays (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), _mm_mul_ps(acc0, v_sw));
        _mm_storeu_ps(o1.as_mut_ptr(), _mm_mul_ps(acc1, v_sw));
    }
    [
        [o0[0], o1[0]],
        [o0[1], o1[1]],
        [o0[2], o1[2]],
        [o0[3], o1[3]],
    ]
}

/// Saturation-proof AVX2 4r x 1t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`).
///
/// # Safety
///
/// Requires AVX2 support. `tetrad_body_ptr` must cover `n_groups * 2048` readable bytes,
/// `x_q` must cover `n_groups * 128` elements, and `dx_groups.len() >= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn vec_dot_unified_i8_g128_4r_1t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x_q: &[u8],
    dx_groups: &[f32],
    n_groups: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2 and `n_groups` bounds on `tetrad_body_ptr`, `x_q`, and `dx_groups`.
    unsafe {
        let mut out = [0.0f32; 4];
        let ones_i16 = _mm256_set1_epi16(1);
        let px = x_q.as_ptr();

        for g in 0..n_groups {
            let dx = *dx_groups.get_unchecked(g);
            let b_base = g * 4;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            for sub in 0..4usize {
                let b = b_base + sub;
                let x = _mm256_loadu_si256(px.add(b * 32) as *const __m256i);
                let blk = tetrad_body_ptr.add(b * 512);
                let w0 = _mm256_loadu_si256(blk as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)), ones_i16));
                let w1 = _mm256_loadu_si256(blk.add(32) as *const __m256i);
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)), ones_i16));
                let w2 = _mm256_loadu_si256(blk.add(64) as *const __m256i);
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x, w2)), ones_i16));
                let w3 = _mm256_loadu_si256(blk.add(96) as *const __m256i);
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x, w3)), ones_i16));
            }
            out[0] += (hsum256_epi32(acc0) as f32) * dx;
            out[1] += (hsum256_epi32(acc1) as f32) * dx;
            out[2] += (hsum256_epi32(acc2) as f32) * dx;
            out[3] += (hsum256_epi32(acc3) as f32) * dx;
        }
        [
            out[0] * row_scales_4[0],
            out[1] * row_scales_4[1],
            out[2] * row_scales_4[2],
            out[3] * row_scales_4[3],
        ]
    }
}

/// Optional VEX-encoded AVX-VNNI 4r x 2t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`).
///
/// # Safety
///
/// Requires AVX2 + AVX-VNNI support. `tetrad_body_ptr` must cover `n_groups * 2048` readable bytes,
/// `x0_u8`/`x1_u8` must cover `n_groups * 128` elements, and `gs0..gs3`, `dx0_groups`, `dx1_groups`
/// must each have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn gemm_ukernel_unified_i8_g128_4r_2t_avxvnni(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    x0_u8: &[u8],
    x1_u8: &[u8],
    dx0_groups: &[f32],
    dx1_groups: &[f32],
    n_groups: usize,
) -> [[f32; 2]; 4] {
    // SAFETY: Caller guarantees AVX2 + AVX-VNNI and `n_groups` bounds on `tetrad_body_ptr`, `gs0..gs3`, `x*_u8`, and `dx*_groups`.
    unsafe {
        let mut out = [[0.0f32; 2]; 4];
        let gs_rows = [gs0, gs1, gs2, gs3];
        let p0 = x0_u8.as_ptr();
        let p1 = x1_u8.as_ptr();
        for g in 0..n_groups {
            let dx0 = *dx0_groups.get_unchecked(g);
            let dx1 = *dx1_groups.get_unchecked(g);
            let b_base = g * 4;
            for r in 0..4usize {
                let r_off = r * 32;
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                for sub in 0..4usize {
                    let b = b_base + sub;
                    let w = _mm256_loadu_si256(tetrad_body_ptr.add(b * 512 + r_off) as *const __m256i);
                    acc0 = _mm256_dpbusd_epi32(acc0, _mm256_loadu_si256(p0.add(b * 32) as *const __m256i), w);
                    acc1 = _mm256_dpbusd_epi32(acc1, _mm256_loadu_si256(p1.add(b * 32) as *const __m256i), w);
                }
                let bias = (*gs_rows[r].get_unchecked(g) as i32) * 128;
                out[r][0] += ((hsum256_epi32(acc0) - bias) as f32) * dx0;
                out[r][1] += ((hsum256_epi32(acc1) - bias) as f32) * dx1;
            }
        }
        for r in 0..4 {
            out[r][0] *= row_scales_4[r];
            out[r][1] *= row_scales_4[r];
        }
        out
    }
}

/// Optional VEX-encoded AVX-VNNI 4r x 1t microkernel for `UnifiedI8RowG128Aux` (`11`, `W_down`).
///
/// # Safety
///
/// Requires AVX2 + AVX-VNNI support. `tetrad_body_ptr` must cover `n_groups * 2048` readable bytes,
/// `x_u8` must cover `n_groups * 128` elements, and `gs0..gs3` and `dx_groups` must have length `>= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_unified_i8_g128_4r_1t_avxvnni(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    x_u8: &[u8],
    dx_groups: &[f32],
    n_groups: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2 + AVX-VNNI and `n_groups` bounds on `tetrad_body_ptr`, `gs0..gs3`, `x_u8`, and `dx_groups`.
    unsafe {
        let mut out = [0.0f32; 4];
        let px = x_u8.as_ptr();
        for g in 0..n_groups {
            let dx = *dx_groups.get_unchecked(g);
            let b_base = g * 4;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();
            for sub in 0..4usize {
                let b = b_base + sub;
                let x = _mm256_loadu_si256(px.add(b * 32) as *const __m256i);
                let blk = tetrad_body_ptr.add(b * 512);
                acc0 = _mm256_dpbusd_epi32(acc0, x, _mm256_loadu_si256(blk as *const __m256i));
                acc1 = _mm256_dpbusd_epi32(acc1, x, _mm256_loadu_si256(blk.add(32) as *const __m256i));
                acc2 = _mm256_dpbusd_epi32(acc2, x, _mm256_loadu_si256(blk.add(64) as *const __m256i));
                acc3 = _mm256_dpbusd_epi32(acc3, x, _mm256_loadu_si256(blk.add(96) as *const __m256i));
            }
            out[0] += ((hsum256_epi32(acc0) - (*gs0.get_unchecked(g) as i32) * 128) as f32) * dx;
            out[1] += ((hsum256_epi32(acc1) - (*gs1.get_unchecked(g) as i32) * 128) as f32) * dx;
            out[2] += ((hsum256_epi32(acc2) - (*gs2.get_unchecked(g) as i32) * 128) as f32) * dx;
            out[3] += ((hsum256_epi32(acc3) - (*gs3.get_unchecked(g) as i32) * 128) as f32) * dx;
        }
        [
            out[0] * row_scales_4[0],
            out[1] * row_scales_4[1],
            out[2] * row_scales_4[2],
            out[3] * row_scales_4[3],
        ]
    }
}

/// Shared scalar 4r x 1t fallback for `UnifiedI8RowG128Aux` (`11`).
///
/// # Safety
/// Caller must ensure `tetrad_body_ptr` is valid for reads of `n_groups * 4 * 512` bytes,
/// `x_q.len() >= n_groups * 128`, `dx_groups.len() >= n_groups`, and `gs0..gs3` each have length `>= n_groups`.
#[inline]
pub unsafe fn vec_dot_unified_i8_g128_4r_1t_scalar(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    gs0: &[i16],
    gs1: &[i16],
    gs2: &[i16],
    gs3: &[i16],
    x_q: &[u8],
    dx_groups: &[f32],
    n_groups: usize,
    x_is_u8_biased: bool,
) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    let gs_rows = [gs0, gs1, gs2, gs3];
    let bias_mult = if x_is_u8_biased { 128i32 } else { 0i32 };
    for g in 0..n_groups {
        let dx = dx_groups[g];
        let mut s = [0i32; 4];
        for sub in 0..4usize {
            let b = g * 4 + sub;
            // SAFETY: caller ensures `tetrad_body_ptr` covers `(g * 4 + 4) * 512` bytes.
            let blk = unsafe { std::slice::from_raw_parts(tetrad_body_ptr.add(b * 512), 128) };
            let x_blk = &x_q[b * 32..(b + 1) * 32];
            for r in 0..4usize {
                let w_row = &blk[r * 32..(r + 1) * 32];
                let mut acc = 0i32;
                if x_is_u8_biased {
                    for k in 0..32 {
                        acc += (x_blk[k] as i32) * (w_row[k] as i8 as i32);
                    }
                } else {
                    for k in 0..32 {
                        acc += (x_blk[k] as i8 as i32) * (w_row[k] as i8 as i32);
                    }
                }
                s[r] += acc;
            }
        }
        for r in 0..4usize {
            out[r] += ((s[r] - bias_mult * (gs_rows[r][g] as i32)) as f32) * dx;
        }
    }
    [
        out[0] * row_scales_4[0],
        out[1] * row_scales_4[1],
        out[2] * row_scales_4[2],
        out[3] * row_scales_4[3],
    ]
}
