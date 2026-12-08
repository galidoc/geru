// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unified per-row INT8 microkernels across AVX-512 VNNI, AVX2, AVX-VNNI, and scalar.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::gemm_q8_4t::{pf_hint_to_mode};
use super::isa::{VnniPath, detect_vnni_path, has_avx512vnni_vl, has_fma};

// Compact Unified Activation Containers & Scratch

/// Compact 64-byte (`1` cacheline) paired activation block for `UnifiedI8Row` (`10`).
/// Stores `u8 = q_i8 ^ 0x80` (`q_i8 + 128`) for token pair `(2p, 2p+1)`; per-row `f32`
/// scales live separately in `UnifiedActScratch::row_scales`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct UnifiedU8PairBlock {
    pub u_pair: [u8; 64],
}

impl Default for UnifiedU8PairBlock {
    #[inline]
    fn default() -> Self {
        Self { u_pair: [0x80u8; 64] }
    }
}

/// Compact 320-byte (`5` cachelines) paired activation block for `UnifiedI8RowG128Aux` (`11`, `W_down`).
/// Covers 128 elements (4 sub-blocks x 32) for token pair `(2p, 2p+1)`, storing `u8 = q_i8 ^ 0x80`
/// plus broadcast `[d_{2p,g}; 8, d_{2p+1,g}; 8]` scales (`37.5%` smaller than `4 x BlockQ8_1Pair`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct UnifiedG128PairBlock {
    pub u_pair: [[u8; 64]; 4],
    pub dx_pair: [f32; 16],
}

impl Default for UnifiedG128PairBlock {
    #[inline]
    fn default() -> Self {
        Self {
            u_pair: [[0x80u8; 64]; 4],
            dx_pair: [0.0f32; 16],
        }
    }
}

/// Reusable CPU activation scratch for zero-copy `UnifiedI8Row` / `UnifiedI8RowG128Aux` execution.
/// Remains empty (`0 B`) until used by a unified container on CPU.
#[derive(Debug, Default)]
pub struct UnifiedActScratch {
    pub u8_pairs: Vec<UnifiedU8PairBlock>,
    pub row_scales: Vec<f32>,
    pub q_bytes: Vec<u8>,
    pub g128_pairs: Vec<UnifiedG128PairBlock>,
    pub g128_q_bytes: Vec<u8>,
    pub g128_scales: Vec<f32>,
    pub active_seq_len: usize,
    pub active_in_dim: usize,
    pub active_is_pair: bool,
    pub active_g128_rows: usize,
    pub active_g128_dim: usize,
    pub active_g128_is_pair: bool,
}

impl UnifiedActScratch {
    #[inline]
    pub fn ensure_row_pairs(&mut self, seq_len: usize, in_dim: usize) -> usize {
        let padded_len = seq_len.div_ceil(8) * 8;
        let needed_pairs = (padded_len / 2) * (in_dim / 32);
        if self.u8_pairs.len() < needed_pairs {
            self.u8_pairs.resize(needed_pairs, UnifiedU8PairBlock::default());
        }
        if self.row_scales.len() < padded_len {
            self.row_scales.resize(padded_len, 0.0f32);
        }
        self.active_seq_len = seq_len;
        self.active_in_dim = in_dim;
        self.active_is_pair = true;
        padded_len
    }

    #[inline]
    pub fn ensure_row_tokens(&mut self, seq_len: usize, in_dim: usize) {
        let needed_q = seq_len * in_dim;
        if self.q_bytes.len() < needed_q {
            self.q_bytes.resize(needed_q, 0u8);
        }
        if self.row_scales.len() < seq_len {
            self.row_scales.resize(seq_len, 0.0f32);
        }
        self.active_seq_len = seq_len;
        self.active_in_dim = in_dim;
        self.active_is_pair = false;
    }

    #[inline]
    pub fn ensure_g128_pairs(&mut self, n_rows: usize, d_ffn: usize) -> usize {
        let padded_len = n_rows.div_ceil(8) * 8;
        let needed_pairs = (padded_len / 2) * (d_ffn / 128);
        if self.g128_pairs.len() < needed_pairs {
            self.g128_pairs.resize(needed_pairs, UnifiedG128PairBlock::default());
        }
        self.active_g128_rows = n_rows;
        self.active_g128_dim = d_ffn;
        self.active_g128_is_pair = true;
        padded_len
    }

    #[inline]
    pub fn ensure_g128_tokens(&mut self, n_rows: usize, d_ffn: usize) {
        let needed_q = n_rows * d_ffn;
        let needed_s = n_rows * (d_ffn / 128);
        if self.g128_q_bytes.len() < needed_q {
            self.g128_q_bytes.resize(needed_q, 0u8);
        }
        if self.g128_scales.len() < needed_s {
            self.g128_scales.resize(needed_s, 0.0f32);
        }
        self.active_g128_rows = n_rows;
        self.active_g128_dim = d_ffn;
        self.active_g128_is_pair = false;
    }

    /// Extracts token `tok_idx` from the currently populated row-activation state into `dst_q[..in_dim]`,
    /// returning `(scale, is_u8_biased)`. Zero re-normalization / re-FWHT / re-quantization!
    #[inline]
    pub fn extract_row_token_into(&self, tok_idx: usize, dst_q: &mut [u8]) -> (f32, bool) {
        let in_dim = self.active_in_dim;
        debug_assert!(tok_idx < self.active_seq_len && dst_q.len() >= in_dim);
        if self.active_is_pair {
            let n_blocks = in_dim / 32;
            let pair_idx = tok_idx / 2;
            let half_off = (tok_idx % 2) * 32;
            let base = pair_idx * n_blocks;
            for b in 0..n_blocks {
                let src = &self.u8_pairs[base + b].u_pair[half_off..half_off + 32];
                dst_q[b * 32..(b + 1) * 32].copy_from_slice(src);
            }
            (self.row_scales[tok_idx], true)
        } else {
            let src = &self.q_bytes[tok_idx * in_dim..(tok_idx + 1) * in_dim];
            dst_q[..in_dim].copy_from_slice(src);
            (self.row_scales[tok_idx], unified_vnni_u8_mode())
        }
    }

    /// Gathers a subset of tokens (`indices`) from the currently populated row-activation state
    /// into token-major buffers (`dst_q`, `dst_scales`), returning `is_u8_biased`.
    pub fn gather_row_tokens(&self, indices: &[usize], dst_q: &mut [u8], dst_scales: &mut [f32]) -> bool {
        let in_dim = self.active_in_dim;
        if self.active_is_pair {
            let n_blocks = in_dim / 32;
            for (m, &tok_idx) in indices.iter().enumerate() {
                let pair_idx = tok_idx / 2;
                let half_off = (tok_idx % 2) * 32;
                let base = pair_idx * n_blocks;
                let dst = &mut dst_q[m * in_dim..(m + 1) * in_dim];
                for b in 0..n_blocks {
                    dst[b * 32..(b + 1) * 32]
                        .copy_from_slice(&self.u8_pairs[base + b].u_pair[half_off..half_off + 32]);
                }
                dst_scales[m] = self.row_scales[tok_idx];
            }
            true
        } else {
            for (m, &tok_idx) in indices.iter().enumerate() {
                dst_q[m * in_dim..(m + 1) * in_dim]
                    .copy_from_slice(&self.q_bytes[tok_idx * in_dim..(tok_idx + 1) * in_dim]);
                dst_scales[m] = self.row_scales[tok_idx];
            }
            unified_vnni_u8_mode()
        }
    }
}

#[inline]
pub fn unified_pair_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512vnni_vl() && has_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn unified_vnni_u8_mode() -> bool {
    detect_vnni_path() != VnniPath::None
}

// UnifiedI8Row (10) & UnifiedI8RowG128Aux (11) Microkernels

/// Horizontal sum of 8 signed `i32` lanes in an AVX2 `__m256i` vector.
///
/// # Safety
///
/// Caller guarantees `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    // SAFETY: Caller guarantees `avx2` support for SIMD vector horizontal reduction intrinsics.
    unsafe {
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
        _mm_cvtsi128_si32(sum32)
    }
}

/// Horizontally reduces four `i32x8` row accumulators into one `i32x4` lane vector (AVX2).
///
/// # Safety
///
/// Caller guarantees `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum_4r_i32_avx2(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
    let a01 = _mm256_hadd_epi32(v0, v1);
    let a23 = _mm256_hadd_epi32(v2, v3);
    let a0123 = _mm256_hadd_epi32(a01, a23);
    _mm_add_epi32(_mm256_castsi256_si128(a0123), _mm256_extracti128_si256::<1>(a0123))
}

/// Horizontally sums the low and high 256-bit halves of an `i32x16` `__m512i` pair accumulator.
///
/// # Safety
///
/// Caller guarantees `avx512f` and `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn hsum512_pair_i32(v: __m512i) -> (i32, i32) {
    // SAFETY: Caller guarantees `avx512f` and `avx2` CPU support.
    unsafe {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64::<1>(v);
        (hsum256_epi32(lo), hsum256_epi32(hi))
    }
}

/// Horizontally reduces four 16-lane pair accumulators `[c0..c3]` into packed 2-token x 4-row `i32` sums.
///
/// # Safety
///
/// Caller guarantees `avx512f`, `avx512bw`, and `avx512vl` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
pub(super) unsafe fn hsum_4r_pair_i32_avx512(
    c0: __m512i,
    c1: __m512i,
    c2: __m512i,
    c3: __m512i,
) -> __m256i {
    let s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(c0, c1), _mm512_unpackhi_epi32(c0, c1));
    let s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(c2, c3), _mm512_unpackhi_epi32(c2, c3));
    let sum128 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
    let sw = _mm512_shuffle_i32x4::<0xB1>(sum128, sum128);
    let red = _mm512_add_epi32(sum128, sw);
    let ev = _mm512_castsi512_si128(red);
    let od = _mm512_extracti32x4_epi32::<2>(red);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ev), od)
}

/// Subtracts zero-point biases `b128_256` from packed `i32` sums `s8` and scales to `f32` outputs.
///
/// # Safety
///
/// Caller guarantees `avx512f`, `avx512vl`, and `fma` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[inline]
unsafe fn dequant_4r_pair_i32_to_f32_avx512(
    s8: __m256i,
    b128_256: __m256i,
    dw_256: __m256,
    dx_ev: f32,
    dx_od: f32,
) -> __m256 {
    let diff = _mm256_sub_epi32(s8, b128_256);
    let df = _mm256_cvtepi32_ps(diff);
    let dx_pair = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_set1_ps(dx_ev)), _mm_set1_ps(dx_od));
    _mm256_mul_ps(df, _mm256_mul_ps(dw_256, dx_pair))
}

/// AVX-512 VNNI 4r x 8t microkernel for `UnifiedI8Row` (`10`): pure integer `16 x __m512i`
/// accumulators (`0` float ops in K loop, `0` ZMM spills), subtracting `128 * row_sum` once at K-end.
///
/// # Safety
/// `tetrad_body_ptr` must cover `n_blocks * 512` bytes from the start of this 4-row tetrad inside a
/// 16-row tile (`tile_body + sub_t * 128`); `xp0..xp3` must cover `n_blocks` blocks; host must support
/// `avx512f,avx512vnni,avx512bw,avx512vl,fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[inline(never)]
unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_impl<const PF_MODE: u8>(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    dx8: &[f32; 8],
    n_blocks: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_row_4r_8t_vnni512` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let mut c00 = _mm512_setzero_si512();
        let mut c01 = _mm512_setzero_si512();
        let mut c02 = _mm512_setzero_si512();
        let mut c03 = _mm512_setzero_si512();

        let mut c10 = _mm512_setzero_si512();
        let mut c11 = _mm512_setzero_si512();
        let mut c12 = _mm512_setzero_si512();
        let mut c13 = _mm512_setzero_si512();

        let mut c20 = _mm512_setzero_si512();
        let mut c21 = _mm512_setzero_si512();
        let mut c22 = _mm512_setzero_si512();
        let mut c23 = _mm512_setzero_si512();

        let mut c30 = _mm512_setzero_si512();
        let mut c31 = _mm512_setzero_si512();
        let mut c32 = _mm512_setzero_si512();
        let mut c33 = _mm512_setzero_si512();

        for b in 0..n_blocks {
            let blk_ptr = tetrad_body_ptr.add(b * 512);
            if PF_MODE != 0 {
                let pf = blk_ptr.wrapping_add(4 * 512) as *const i8;
                if PF_MODE == 2 {
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
                }
            }

            let x0 = _mm512_load_si512(xp0.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512(xp1.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512(xp2.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x3 = _mm512_load_si512(xp3.get_unchecked(b).u_pair.as_ptr() as *const __m512i);

            let w0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr as *const __m256i));
            c00 = _mm512_dpbusd_epi32(c00, x0, w0);
            c01 = _mm512_dpbusd_epi32(c01, x1, w0);
            c02 = _mm512_dpbusd_epi32(c02, x2, w0);
            c03 = _mm512_dpbusd_epi32(c03, x3, w0);

            let w1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(32) as *const __m256i));
            c10 = _mm512_dpbusd_epi32(c10, x0, w1);
            c11 = _mm512_dpbusd_epi32(c11, x1, w1);
            c12 = _mm512_dpbusd_epi32(c12, x2, w1);
            c13 = _mm512_dpbusd_epi32(c13, x3, w1);

            let w2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(64) as *const __m256i));
            c20 = _mm512_dpbusd_epi32(c20, x0, w2);
            c21 = _mm512_dpbusd_epi32(c21, x1, w2);
            c22 = _mm512_dpbusd_epi32(c22, x2, w2);
            c23 = _mm512_dpbusd_epi32(c23, x3, w2);

            let w3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(96) as *const __m256i));
            c30 = _mm512_dpbusd_epi32(c30, x0, w3);
            c31 = _mm512_dpbusd_epi32(c31, x1, w3);
            c32 = _mm512_dpbusd_epi32(c32, x2, w3);
            c33 = _mm512_dpbusd_epi32(c33, x3, w3);
        }

        if row_sums_4.iter().all(|&s| s.unsigned_abs() <= 4_194_304) {
            let b128_128 = _mm_slli_epi32::<7>(_mm_loadu_si128(row_sums_4.as_ptr() as *const __m128i));
            let b128_256 = _mm256_broadcastsi128_si256(b128_128);
            let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
            let dw_256 = _mm256_set_m128(dw_128, dw_128);
            let f01 = dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c00, c10, c20, c30), b128_256, dw_256, dx8[0], dx8[1]);
            let f23 = dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c01, c11, c21, c31), b128_256, dw_256, dx8[2], dx8[3]);
            let f45 = dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c02, c12, c22, c32), b128_256, dw_256, dx8[4], dx8[5]);
            let f67 = dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c03, c13, c23, c33), b128_256, dw_256, dx8[6], dx8[7]);
            let mut cols = [0.0f32; 32];
            let cols_ptr = cols.as_mut_ptr();
            _mm256_storeu_ps(cols_ptr, f01);
            _mm256_storeu_ps(cols_ptr.add(8), f23);
            _mm256_storeu_ps(cols_ptr.add(16), f45);
            _mm256_storeu_ps(cols_ptr.add(24), f67);
            let mut out = [[0.0f32; 8]; 4];
            for r in 0..4usize {
                for t in 0..8usize {
                    out[r][t] = cols[t * 4 + r];
                }
            }
            return out;
        }

        let mut out = [[0.0f32; 8]; 4];
        macro_rules! finish_row {
            ($r:expr, $ca:expr, $cb:expr, $cc:expr, $cd:expr) => {{
                let (s0, s1) = hsum512_pair_i32($ca);
                let (s2, s3) = hsum512_pair_i32($cb);
                let (s4, s5) = hsum512_pair_i32($cc);
                let (s6, s7) = hsum512_pair_i32($cd);
                let b128 = 128i64 * (row_sums_4[$r] as i64);
                let dw = row_scales_4[$r];
                out[$r][0] = ((s0 as i64 - b128) as f32) * (dw * dx8[0]);
                out[$r][1] = ((s1 as i64 - b128) as f32) * (dw * dx8[1]);
                out[$r][2] = ((s2 as i64 - b128) as f32) * (dw * dx8[2]);
                out[$r][3] = ((s3 as i64 - b128) as f32) * (dw * dx8[3]);
                out[$r][4] = ((s4 as i64 - b128) as f32) * (dw * dx8[4]);
                out[$r][5] = ((s5 as i64 - b128) as f32) * (dw * dx8[5]);
                out[$r][6] = ((s6 as i64 - b128) as f32) * (dw * dx8[6]);
                out[$r][7] = ((s7 as i64 - b128) as f32) * (dw * dx8[7]);
            }};
        }
        finish_row!(0, c00, c01, c02, c03);
        finish_row!(1, c10, c11, c12, c13);
        finish_row!(2, c20, c21, c22, c23);
        finish_row!(3, c30, c31, c32, c33);
        out
    }
}

/// Dispatches prefetch strategy for the 4r x 8t `UnifiedI8Row` AVX-512 VNNI microkernel.
///
/// # Safety
///
/// Caller guarantees `tetrad_body_ptr` covers `n_blocks * 512` bytes, `xp0..xp3` cover `n_blocks` blocks, and AVX-512F/VNNI/BW/VL/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    dx8: &[f32; 8],
    n_blocks: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `xp0..xp3` bounds and AVX-512 availability.
    unsafe {
        match pf_hint_to_mode(pf_hint) {
            1 => gemm_ukernel_unified_i8_row_4r_8t_vnni512_impl::<1>(tetrad_body_ptr, row_scales_4, row_sums_4, xp0, xp1, xp2, xp3, dx8, n_blocks),
            2 => gemm_ukernel_unified_i8_row_4r_8t_vnni512_impl::<2>(tetrad_body_ptr, row_scales_4, row_sums_4, xp0, xp1, xp2, xp3, dx8, n_blocks),
            _ => gemm_ukernel_unified_i8_row_4r_8t_vnni512_impl::<0>(tetrad_body_ptr, row_scales_4, row_sums_4, xp0, xp1, xp2, xp3, dx8, n_blocks),
        }
    }
}

/// Scalar fallback for direct-store `UnifiedI8Row` when `n_blocks` or `row_sums_4` could overflow 32-bit zero-point math.
///
/// # Safety
///
/// Caller guarantees `tetrad_body_ptr` covers `n_blocks * 512` bytes, `xp0..xp3` cover `n_blocks`, and `out_ptr` covers `valid_toks.min(8) * out_dim` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[cold]
#[inline(never)]
unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_fallback(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    biases_4: [f32; 4],
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    dx8: &[f32; 8],
    n_blocks: usize,
    pf_hint: i32,
    out_ptr: *mut f32,
    out_dim: usize,
    valid_toks: usize,
) {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `xp0..xp3`, `out_ptr` bounds and AVX-512 availability.
    unsafe {
        let res = gemm_ukernel_unified_i8_row_4r_8t_vnni512(
            tetrad_body_ptr, row_scales_4, row_sums_4, xp0, xp1, xp2, xp3, dx8, n_blocks, pf_hint,
        );
        for t in 0..valid_toks.min(8) {
            let dst = out_ptr.add(t * out_dim);
            for r in 0..4 {
                *dst.add(r) = res[r][t] + biases_4[r];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! store_4r_pair_tail {
    ($base:expr, $stride:expr, $valid_toks:expr, $f01:expr, $f23:expr, $f45:expr, $f67:expr) => {{
        let b = $base;
        let s = $stride;
        let n = $valid_toks;
        if n > 0 { _mm_storeu_ps(b.add(0 * s), _mm256_castps256_ps128($f01)); }
        if n > 1 { _mm_storeu_ps(b.add(1 * s), _mm256_extractf128_ps::<1>($f01)); }
        if n > 2 { _mm_storeu_ps(b.add(2 * s), _mm256_castps256_ps128($f23)); }
        if n > 3 { _mm_storeu_ps(b.add(3 * s), _mm256_extractf128_ps::<1>($f23)); }
        if n > 4 { _mm_storeu_ps(b.add(4 * s), _mm256_castps256_ps128($f45)); }
        if n > 5 { _mm_storeu_ps(b.add(5 * s), _mm256_extractf128_ps::<1>($f45)); }
        if n > 6 { _mm_storeu_ps(b.add(6 * s), _mm256_castps256_ps128($f67)); }
        if n > 7 { _mm_storeu_ps(b.add(7 * s), _mm256_extractf128_ps::<1>($f67)); }
    }};
}

/// Direct-storing variant of [`gemm_ukernel_unified_i8_row_4r_8t_vnni512`] that reduces all 4 rows
/// in SIMD and writes `[r0..r3]` contiguously per token without `[r][t]` transpose (`0` ZMM spills).
///
/// # Safety
///
/// Matches `gemm_ukernel_unified_i8_row_4r_8t_vnni512_store` bounds and requires AVX-512F/VNNI/BW/VL + FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_impl<const PF_MODE: u8>(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    biases_4: [f32; 4],
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    dx8: &[f32; 8],
    n_blocks: usize,
    out_ptr: *mut f32,
    out_dim: usize,
    valid_toks: usize,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_row_4r_8t_vnni512_store` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let mut c00 = _mm512_setzero_si512();
        let mut c01 = _mm512_setzero_si512();
        let mut c02 = _mm512_setzero_si512();
        let mut c03 = _mm512_setzero_si512();

        let mut c10 = _mm512_setzero_si512();
        let mut c11 = _mm512_setzero_si512();
        let mut c12 = _mm512_setzero_si512();
        let mut c13 = _mm512_setzero_si512();

        let mut c20 = _mm512_setzero_si512();
        let mut c21 = _mm512_setzero_si512();
        let mut c22 = _mm512_setzero_si512();
        let mut c23 = _mm512_setzero_si512();

        let mut c30 = _mm512_setzero_si512();
        let mut c31 = _mm512_setzero_si512();
        let mut c32 = _mm512_setzero_si512();
        let mut c33 = _mm512_setzero_si512();

        for b in 0..n_blocks {
            let blk_ptr = tetrad_body_ptr.add(b * 512);
            if PF_MODE != 0 {
                let pf = blk_ptr.wrapping_add(4 * 512) as *const i8;
                if PF_MODE == 2 {
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
                }
            }

            let x0 = _mm512_load_si512(xp0.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512(xp1.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512(xp2.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x3 = _mm512_load_si512(xp3.get_unchecked(b).u_pair.as_ptr() as *const __m512i);

            let w0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr as *const __m256i));
            c00 = _mm512_dpbusd_epi32(c00, x0, w0);
            c01 = _mm512_dpbusd_epi32(c01, x1, w0);
            c02 = _mm512_dpbusd_epi32(c02, x2, w0);
            c03 = _mm512_dpbusd_epi32(c03, x3, w0);

            let w1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(32) as *const __m256i));
            c10 = _mm512_dpbusd_epi32(c10, x0, w1);
            c11 = _mm512_dpbusd_epi32(c11, x1, w1);
            c12 = _mm512_dpbusd_epi32(c12, x2, w1);
            c13 = _mm512_dpbusd_epi32(c13, x3, w1);

            let w2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(64) as *const __m256i));
            c20 = _mm512_dpbusd_epi32(c20, x0, w2);
            c21 = _mm512_dpbusd_epi32(c21, x1, w2);
            c22 = _mm512_dpbusd_epi32(c22, x2, w2);
            c23 = _mm512_dpbusd_epi32(c23, x3, w2);

            let w3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(96) as *const __m256i));
            c30 = _mm512_dpbusd_epi32(c30, x0, w3);
            c31 = _mm512_dpbusd_epi32(c31, x1, w3);
            c32 = _mm512_dpbusd_epi32(c32, x2, w3);
            c33 = _mm512_dpbusd_epi32(c33, x3, w3);
        }

        let b128_128 = _mm_slli_epi32::<7>(_mm_loadu_si128(row_sums_4.as_ptr() as *const __m128i));
        let b128_256 = _mm256_broadcastsi128_si256(b128_128);
        let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
        let dw_256 = _mm256_set_m128(dw_128, dw_128);
        let bias_128 = _mm_loadu_ps(biases_4.as_ptr());
        let bias_256 = _mm256_set_m128(bias_128, bias_128);

        let f01 = _mm256_add_ps(
            dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c00, c10, c20, c30), b128_256, dw_256, dx8[0], dx8[1]),
            bias_256,
        );
        let f23 = _mm256_add_ps(
            dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c01, c11, c21, c31), b128_256, dw_256, dx8[2], dx8[3]),
            bias_256,
        );
        let f45 = _mm256_add_ps(
            dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c02, c12, c22, c32), b128_256, dw_256, dx8[4], dx8[5]),
            bias_256,
        );
        let f67 = _mm256_add_ps(
            dequant_4r_pair_i32_to_f32_avx512(hsum_4r_pair_i32_avx512(c03, c13, c23, c33), b128_256, dw_256, dx8[6], dx8[7]),
            bias_256,
        );

        if valid_toks >= 8 {
            _mm_storeu_ps(out_ptr, _mm256_castps256_ps128(f01));
            _mm_storeu_ps(out_ptr.add(1 * out_dim), _mm256_extractf128_ps::<1>(f01));
            _mm_storeu_ps(out_ptr.add(2 * out_dim), _mm256_castps256_ps128(f23));
            _mm_storeu_ps(out_ptr.add(3 * out_dim), _mm256_extractf128_ps::<1>(f23));
            _mm_storeu_ps(out_ptr.add(4 * out_dim), _mm256_castps256_ps128(f45));
            _mm_storeu_ps(out_ptr.add(5 * out_dim), _mm256_extractf128_ps::<1>(f45));
            _mm_storeu_ps(out_ptr.add(6 * out_dim), _mm256_castps256_ps128(f67));
            _mm_storeu_ps(out_ptr.add(7 * out_dim), _mm256_extractf128_ps::<1>(f67));
        } else {
            store_4r_pair_tail!(out_ptr, out_dim, valid_toks, f01, f23, f45, f67);
        }
    }
}

/// Direct-storing 4r x 8t `UnifiedI8Row` AVX-512 VNNI microkernel with runtime prefetch selection.
///
/// # Safety
///
/// Caller guarantees `tetrad_body_ptr` covers `n_blocks * 512` bytes, `xp0..xp3` cover `n_blocks` blocks, `out_ptr` covers `valid_toks.min(8) * out_dim`, and AVX-512F/VNNI/BW/VL/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub(super) unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_store(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    biases_4: [f32; 4],
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    dx8: &[f32; 8],
    n_blocks: usize,
    pf_hint: i32,
    out_ptr: *mut f32,
    out_dim: usize,
    valid_toks: usize,
) {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `xp0..xp3`, `out_ptr` bounds and AVX-512 availability.
    unsafe {
        if n_blocks > 4096 || row_sums_4.iter().any(|&s| s.unsigned_abs() > 4_194_304) {
            gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_fallback(
                tetrad_body_ptr, row_scales_4, row_sums_4, biases_4,
                xp0, xp1, xp2, xp3, dx8, n_blocks, pf_hint, out_ptr, out_dim, valid_toks,
            );
            return;
        }
        match pf_hint_to_mode(pf_hint) {
            1 => gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_impl::<1>(tetrad_body_ptr, row_scales_4, row_sums_4, biases_4, xp0, xp1, xp2, xp3, dx8, n_blocks, out_ptr, out_dim, valid_toks),
            2 => gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_impl::<2>(tetrad_body_ptr, row_scales_4, row_sums_4, biases_4, xp0, xp1, xp2, xp3, dx8, n_blocks, out_ptr, out_dim, valid_toks),
            _ => gemm_ukernel_unified_i8_row_4r_8t_vnni512_store_impl::<0>(tetrad_body_ptr, row_scales_4, row_sums_4, biases_4, xp0, xp1, xp2, xp3, dx8, n_blocks, out_ptr, out_dim, valid_toks),
        }
    }
}

/// KC-sliced AVX-512 VNNI 4r x 8t microkernel for `UnifiedI8Row` (`10`): accumulates exact `i32`
/// partial sums into `acc_ptr[0..256]` (`0` ULP drift, `0` ZMM spills).
///
/// # Safety
/// `tetrad_body_ptr` must cover `(block_offset + n_blocks) * 512` bytes; `xp0..xp3` cover `n_blocks`;
/// `acc_ptr` must cover `256` writable `i32`s (`4`- or `64`-byte aligned).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[inline(never)]
pub(super) unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    tetrad_body_ptr: *const u8,
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    acc_ptr: *mut i32,
    n_blocks: usize,
    block_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice` contract; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (
            mut c00, mut c01, mut c02, mut c03,
            mut c10, mut c11, mut c12, mut c13,
            mut c20, mut c21, mut c22, mut c23,
            mut c30, mut c31, mut c32, mut c33,
        ) = if init_zero {
            (
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
            )
        } else {
            (
                _mm512_loadu_si512(acc_ptr as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(16) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(32) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(48) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(64) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(80) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(96) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(112) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(128) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(144) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(160) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(176) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(192) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(208) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(224) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(240) as *const __m512i),
            )
        };

        for b in 0..n_blocks {
            let blk_ptr = tetrad_body_ptr.add((block_offset + b) * 512);
            if PF_MODE != 0 {
                let pf = blk_ptr.wrapping_add(4 * 512) as *const i8;
                if PF_MODE == 2 {
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
                }
            }
            if PF_XP {
                let xp_off = (b + 4) * std::mem::size_of::<UnifiedU8PairBlock>();
                _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
            }

            let x0 = _mm512_load_si512(xp0.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512(xp1.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512(xp2.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x3 = _mm512_load_si512(xp3.get_unchecked(b).u_pair.as_ptr() as *const __m512i);

            let w0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr as *const __m256i));
            c00 = _mm512_dpbusd_epi32(c00, x0, w0);
            c01 = _mm512_dpbusd_epi32(c01, x1, w0);
            c02 = _mm512_dpbusd_epi32(c02, x2, w0);
            c03 = _mm512_dpbusd_epi32(c03, x3, w0);

            let w1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(32) as *const __m256i));
            c10 = _mm512_dpbusd_epi32(c10, x0, w1);
            c11 = _mm512_dpbusd_epi32(c11, x1, w1);
            c12 = _mm512_dpbusd_epi32(c12, x2, w1);
            c13 = _mm512_dpbusd_epi32(c13, x3, w1);

            let w2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(64) as *const __m256i));
            c20 = _mm512_dpbusd_epi32(c20, x0, w2);
            c21 = _mm512_dpbusd_epi32(c21, x1, w2);
            c22 = _mm512_dpbusd_epi32(c22, x2, w2);
            c23 = _mm512_dpbusd_epi32(c23, x3, w2);

            let w3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk_ptr.add(96) as *const __m256i));
            c30 = _mm512_dpbusd_epi32(c30, x0, w3);
            c31 = _mm512_dpbusd_epi32(c31, x1, w3);
            c32 = _mm512_dpbusd_epi32(c32, x2, w3);
            c33 = _mm512_dpbusd_epi32(c33, x3, w3);
        }

        _mm512_storeu_si512(acc_ptr as *mut __m512i, c00);
        _mm512_storeu_si512(acc_ptr.add(16) as *mut __m512i, c01);
        _mm512_storeu_si512(acc_ptr.add(32) as *mut __m512i, c02);
        _mm512_storeu_si512(acc_ptr.add(48) as *mut __m512i, c03);
        _mm512_storeu_si512(acc_ptr.add(64) as *mut __m512i, c10);
        _mm512_storeu_si512(acc_ptr.add(80) as *mut __m512i, c11);
        _mm512_storeu_si512(acc_ptr.add(96) as *mut __m512i, c12);
        _mm512_storeu_si512(acc_ptr.add(112) as *mut __m512i, c13);
        _mm512_storeu_si512(acc_ptr.add(128) as *mut __m512i, c20);
        _mm512_storeu_si512(acc_ptr.add(144) as *mut __m512i, c21);
        _mm512_storeu_si512(acc_ptr.add(160) as *mut __m512i, c22);
        _mm512_storeu_si512(acc_ptr.add(176) as *mut __m512i, c23);
        _mm512_storeu_si512(acc_ptr.add(192) as *mut __m512i, c30);
        _mm512_storeu_si512(acc_ptr.add(208) as *mut __m512i, c31);
        _mm512_storeu_si512(acc_ptr.add(224) as *mut __m512i, c32);
        _mm512_storeu_si512(acc_ptr.add(240) as *mut __m512i, c33);
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA; `tetrad_body_ptr` must cover `(block_offset + n_blocks) * 512` bytes,
/// `xp0..xp3` must cover `block_offset + n_blocks`, and `acc_ptr` must cover 256 writable `i32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice(
    tetrad_body_ptr: *const u8,
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    xp3: &[UnifiedU8PairBlock],
    acc_ptr: *mut i32,
    n_blocks: usize,
    block_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `tetrad_body_ptr`, `xp0..xp3`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
        match (pf_hint_to_mode(pf_hint), pf_xp) {
            (1, false) => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<1, false>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
            (1, true)  => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<1, true>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
            (2, false) => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<2, false>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
            (2, true)  => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<2, true>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
            (_, false) => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<0, false>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
            (_, true)  => gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<0, true>(tetrad_body_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        }
    }
}

/// Finalizes the 16 ZMM `i32` accumulators (`acc_ptr[0..256]`) produced by
/// [`gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice`].
///
/// # Safety
///
/// Caller guarantees AVX-512F/VNNI/BW/VL/FMA and `acc_ptr` readable for `256` `i32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn finalize_unified_i8_row_4r_8t_acc_avx512(
    acc_ptr: *const i32,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    dx8: &[f32; 8],
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees `acc_ptr` covers `256` `i32`s and AVX-512F/VNNI/BW/VL/FMA support.
    unsafe {
        if row_sums_4.iter().all(|&s| s.unsigned_abs() <= 4_194_304) {
            let b128_128 = _mm_slli_epi32::<7>(_mm_loadu_si128(row_sums_4.as_ptr() as *const __m128i));
            let b128_256 = _mm256_broadcastsi128_si256(b128_128);
            let dw_128 = _mm_loadu_ps(row_scales_4.as_ptr());
            let dw_256 = _mm256_set_m128(dw_128, dw_128);
            let mut cols = [0.0f32; 32];
            let cols_ptr = cols.as_mut_ptr();
            for p in 0..4usize {
                let off = p * 16;
                let s = hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(64 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(128 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(192 + off) as *const __m512i),
                );
                let f = dequant_4r_pair_i32_to_f32_avx512(s, b128_256, dw_256, dx8[p * 2], dx8[p * 2 + 1]);
                _mm256_storeu_ps(cols_ptr.add(p * 8), f);
            }
            let mut out = [[0.0f32; 8]; 4];
            for r in 0..4usize {
                for t in 0..8usize {
                    out[r][t] = cols[t * 4 + r];
                }
            }
            return out;
        }
        let mut out = [[0.0f32; 8]; 4];
        for r in 0..4usize {
            let base = r * 64;
            let (s0, s1) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(base) as *const __m512i));
            let (s2, s3) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(base + 16) as *const __m512i));
            let (s4, s5) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(base + 32) as *const __m512i));
            let (s6, s7) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(base + 48) as *const __m512i));
            let b128 = 128i64 * (row_sums_4[r] as i64);
            let dw = row_scales_4[r];
            out[r][0] = ((s0 as i64 - b128) as f32) * (dw * dx8[0]);
            out[r][1] = ((s1 as i64 - b128) as f32) * (dw * dx8[1]);
            out[r][2] = ((s2 as i64 - b128) as f32) * (dw * dx8[2]);
            out[r][3] = ((s3 as i64 - b128) as f32) * (dw * dx8[3]);
            out[r][4] = ((s4 as i64 - b128) as f32) * (dw * dx8[4]);
            out[r][5] = ((s5 as i64 - b128) as f32) * (dw * dx8[5]);
            out[r][6] = ((s6 as i64 - b128) as f32) * (dw * dx8[6]);
            out[r][7] = ((s7 as i64 - b128) as f32) * (dw * dx8[7]);
        }
        out
    }
}

/// Scalar fallback for finalizing a 4-row `UnifiedI8Row` accumulator when `sm` exceeds 32-bit shift range.
///
/// # Safety
///
/// Caller guarantees `acc_ptr` covers `256` `i32`s, `chunk_ptr` covers `n_toks * chunk_stride + r_off + 4` floats, and AVX-512F/VNNI/BW/VL/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[cold]
#[inline(never)]
unsafe fn finalize_unified_i8_row_4r_8t_to_chunk_fallback(
    acc_ptr: *const i32,
    sc: [f32; 4],
    sm: [i32; 4],
    dx8: &[f32; 8],
    chunk_ptr: *mut f32,
    chunk_stride: usize,
    r_off: usize,
    n_toks: usize,
) {
    // SAFETY: `acc_ptr` covers `256` `i32`s and `chunk_ptr` covers `n_toks * chunk_stride` per caller contract.
    unsafe {
        let res = finalize_unified_i8_row_4r_8t_acc_avx512(acc_ptr, sc, sm, dx8);
        for t in 0..n_toks {
            let dst = chunk_ptr.add(t * chunk_stride + r_off);
            for r in 0..4usize {
                *dst.add(r) = res[r][t];
            }
        }
    }
}

/// Vectorized 4-row finalizer for `4r x 8t` K-slice accumulators (`acc_ptr[0..1024]`, 4 tetrads)
/// writing `[r0..r15]` contiguously per token into `chunk_ptr + t * 128 + r_in_128`.
///
/// # Safety
///
/// Caller guarantees `acc_base` covers `4 * acc_stride` elements, `chunk_ptr` covers `valid_toks.min(8) * chunk_stride + 16` floats, and AVX-512F/VNNI/BW/VL/FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub(super) unsafe fn finalize_unified_i8_row_4r_8t_to_chunk_avx512(
    acc_base: *const i32,
    acc_stride: usize,
    row_scales: &[[f32; 4]; 4],
    row_sums: &[[i32; 4]; 4],
    dx8: &[f32; 8],
    chunk_ptr: *mut f32,
    chunk_stride: usize,
    valid_toks: usize,
) {
    // SAFETY: `acc_base` and `chunk_ptr` cover 4 tetrads and `n_toks <= 8` rows per caller contract.
    unsafe {
        let n_toks = valid_toks.min(8);
        for sub_t in 0..4usize {
            let acc_ptr = acc_base.add(sub_t * acc_stride);
            let sc = row_scales[sub_t];
            let sm = row_sums[sub_t];
            let r_off = sub_t * 4;
            if sm.iter().any(|&s| s.unsigned_abs() > 4_194_304) {
                finalize_unified_i8_row_4r_8t_to_chunk_fallback(
                    acc_ptr, sc, sm, dx8, chunk_ptr, chunk_stride, r_off, n_toks,
                );
                continue;
            }
            let b128_128 = _mm_slli_epi32::<7>(_mm_loadu_si128(sm.as_ptr() as *const __m128i));
            let b128_256 = _mm256_broadcastsi128_si256(b128_128);
            let dw_128 = _mm_loadu_ps(sc.as_ptr());
            let dw_256 = _mm256_set_m128(dw_128, dw_128);
            let f01 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(0) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(64) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(128) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(192) as *const __m512i),
                ),
                b128_256, dw_256, dx8[0], dx8[1],
            );
            let f23 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(16) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(80) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(144) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(208) as *const __m512i),
                ),
                b128_256, dw_256, dx8[2], dx8[3],
            );
            let f45 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(32) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(96) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(160) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(224) as *const __m512i),
                ),
                b128_256, dw_256, dx8[4], dx8[5],
            );
            let f67 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(48) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(112) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(176) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(240) as *const __m512i),
                ),
                b128_256, dw_256, dx8[6], dx8[7],
            );
            let dst_base = chunk_ptr.add(r_off);
            if n_toks >= 8 {
                _mm_storeu_ps(dst_base, _mm256_castps256_ps128(f01));
                _mm_storeu_ps(dst_base.add(1 * chunk_stride), _mm256_extractf128_ps::<1>(f01));
                _mm_storeu_ps(dst_base.add(2 * chunk_stride), _mm256_castps256_ps128(f23));
                _mm_storeu_ps(dst_base.add(3 * chunk_stride), _mm256_extractf128_ps::<1>(f23));
                _mm_storeu_ps(dst_base.add(4 * chunk_stride), _mm256_castps256_ps128(f45));
                _mm_storeu_ps(dst_base.add(5 * chunk_stride), _mm256_extractf128_ps::<1>(f45));
                _mm_storeu_ps(dst_base.add(6 * chunk_stride), _mm256_castps256_ps128(f67));
                _mm_storeu_ps(dst_base.add(7 * chunk_stride), _mm256_extractf128_ps::<1>(f67));
            } else {
                store_4r_pair_tail!(dst_base, chunk_stride, n_toks, f01, f23, f45, f67);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! unified_i8_row_gateup_4r_6t_vnni512_body {
    (
        $gate_tetrad_ptr:expr,
        $up_tetrad_ptr:expr,
        $xp0:expr, $xp1:expr, $xp2:expr,
        $n_blocks:expr, $block_offset:expr, $pf_mode:expr, $pf_xp:expr,
        $g00:ident, $g01:ident, $g02:ident,
        $g10:ident, $g11:ident, $g12:ident,
        $g20:ident, $g21:ident, $g22:ident,
        $g30:ident, $g31:ident, $g32:ident,
        $u00:ident, $u01:ident, $u02:ident,
        $u10:ident, $u11:ident, $u12:ident,
        $u20:ident, $u21:ident, $u22:ident,
        $u30:ident, $u31:ident, $u32:ident
    ) => {{
        for b in 0..$n_blocks {
            let off = ($block_offset + b) * 512;
            let g_ptr = $gate_tetrad_ptr.add(off);
            let u_ptr = $up_tetrad_ptr.add(off);
            if $pf_mode != 0 {
                let pfg = g_ptr.wrapping_add(4 * 512) as *const i8;
                let pfu = u_ptr.wrapping_add(4 * 512) as *const i8;
                if $pf_mode == 2 {
                    _mm_prefetch(pfg, _MM_HINT_NTA);
                    _mm_prefetch(pfg.wrapping_add(64), _MM_HINT_NTA);
                    _mm_prefetch(pfu, _MM_HINT_NTA);
                    _mm_prefetch(pfu.wrapping_add(64), _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pfg, _MM_HINT_T0);
                    _mm_prefetch(pfg.wrapping_add(64), _MM_HINT_T0);
                    _mm_prefetch(pfu, _MM_HINT_T0);
                    _mm_prefetch(pfu.wrapping_add(64), _MM_HINT_T0);
                }
            }
            if $pf_xp {
                let xp_off = (b + 4) * std::mem::size_of::<UnifiedU8PairBlock>();
                _mm_prefetch(($xp0.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp1.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(($xp2.as_ptr() as *const u8).wrapping_add(xp_off) as *const i8, _MM_HINT_T0);
            }

            let x0 = _mm512_load_si512($xp0.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512($xp1.get_unchecked(b).u_pair.as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512($xp2.get_unchecked(b).u_pair.as_ptr() as *const __m512i);

            let wg0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(g_ptr as *const __m256i));
            $g00 = _mm512_dpbusd_epi32($g00, x0, wg0);
            $g01 = _mm512_dpbusd_epi32($g01, x1, wg0);
            $g02 = _mm512_dpbusd_epi32($g02, x2, wg0);

            let wg1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(g_ptr.add(32) as *const __m256i));
            $g10 = _mm512_dpbusd_epi32($g10, x0, wg1);
            $g11 = _mm512_dpbusd_epi32($g11, x1, wg1);
            $g12 = _mm512_dpbusd_epi32($g12, x2, wg1);

            let wg2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(g_ptr.add(64) as *const __m256i));
            $g20 = _mm512_dpbusd_epi32($g20, x0, wg2);
            $g21 = _mm512_dpbusd_epi32($g21, x1, wg2);
            $g22 = _mm512_dpbusd_epi32($g22, x2, wg2);

            let wg3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(g_ptr.add(96) as *const __m256i));
            $g30 = _mm512_dpbusd_epi32($g30, x0, wg3);
            $g31 = _mm512_dpbusd_epi32($g31, x1, wg3);
            $g32 = _mm512_dpbusd_epi32($g32, x2, wg3);

            let wu0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(u_ptr as *const __m256i));
            $u00 = _mm512_dpbusd_epi32($u00, x0, wu0);
            $u01 = _mm512_dpbusd_epi32($u01, x1, wu0);
            $u02 = _mm512_dpbusd_epi32($u02, x2, wu0);

            let wu1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(u_ptr.add(32) as *const __m256i));
            $u10 = _mm512_dpbusd_epi32($u10, x0, wu1);
            $u11 = _mm512_dpbusd_epi32($u11, x1, wu1);
            $u12 = _mm512_dpbusd_epi32($u12, x2, wu1);

            let wu2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(u_ptr.add(64) as *const __m256i));
            $u20 = _mm512_dpbusd_epi32($u20, x0, wu2);
            $u21 = _mm512_dpbusd_epi32($u21, x1, wu2);
            $u22 = _mm512_dpbusd_epi32($u22, x2, wu2);

            let wu3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(u_ptr.add(96) as *const __m256i));
            $u30 = _mm512_dpbusd_epi32($u30, x0, wu3);
            $u31 = _mm512_dpbusd_epi32($u31, x1, wu3);
            $u32 = _mm512_dpbusd_epi32($u32, x2, wu3);
        }
    }};
}

/// Fused Gate+Up dual-weight AVX-512 VNNI `(4r_gate + 4r_up) x 6t` microkernel for `UnifiedI8Row` (`10`):
/// shares `xp0..xp2` loads across both `W_gate` and `W_up` (`12 + 12 + 3 + 1 = 28/32` ZMMs, `0` spills).
///
/// # Safety
/// `gate_tetrad_ptr` and `up_tetrad_ptr` must cover `(block_offset + n_blocks) * 512` bytes;
/// `xp0..xp2` cover `n_blocks`; `acc_ptr` must cover `384` writable `i32`s (`192` gate + `192` up).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) unsafe fn gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    gate_tetrad_ptr: *const u8,
    up_tetrad_ptr: *const u8,
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    acc_ptr: *mut i32,
    n_blocks: usize,
    block_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice` bounds; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
        let (
            mut g00, mut g01, mut g02,
            mut g10, mut g11, mut g12,
            mut g20, mut g21, mut g22,
            mut g30, mut g31, mut g32,
            mut u00, mut u01, mut u02,
            mut u10, mut u11, mut u12,
            mut u20, mut u21, mut u22,
            mut u30, mut u31, mut u32,
        ) = if init_zero {
            (
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
            )
        } else {
            (
                _mm512_loadu_si512(acc_ptr as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(16) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(32) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(48) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(64) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(80) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(96) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(112) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(128) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(144) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(160) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(176) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(192) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(208) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(224) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(240) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(256) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(272) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(288) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(304) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(320) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(336) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(352) as *const __m512i),
                _mm512_loadu_si512(acc_ptr.add(368) as *const __m512i),
            )
        };

        unified_i8_row_gateup_4r_6t_vnni512_body!(
            gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, n_blocks, block_offset, PF_MODE, PF_XP,
            g00, g01, g02, g10, g11, g12, g20, g21, g22, g30, g31, g32,
            u00, u01, u02, u10, u11, u12, u20, u21, u22, u30, u31, u32
        );

        _mm512_storeu_si512(acc_ptr as *mut __m512i, g00);
        _mm512_storeu_si512(acc_ptr.add(16) as *mut __m512i, g01);
        _mm512_storeu_si512(acc_ptr.add(32) as *mut __m512i, g02);
        _mm512_storeu_si512(acc_ptr.add(48) as *mut __m512i, g10);
        _mm512_storeu_si512(acc_ptr.add(64) as *mut __m512i, g11);
        _mm512_storeu_si512(acc_ptr.add(80) as *mut __m512i, g12);
        _mm512_storeu_si512(acc_ptr.add(96) as *mut __m512i, g20);
        _mm512_storeu_si512(acc_ptr.add(112) as *mut __m512i, g21);
        _mm512_storeu_si512(acc_ptr.add(128) as *mut __m512i, g22);
        _mm512_storeu_si512(acc_ptr.add(144) as *mut __m512i, g30);
        _mm512_storeu_si512(acc_ptr.add(160) as *mut __m512i, g31);
        _mm512_storeu_si512(acc_ptr.add(176) as *mut __m512i, g32);
        _mm512_storeu_si512(acc_ptr.add(192) as *mut __m512i, u00);
        _mm512_storeu_si512(acc_ptr.add(208) as *mut __m512i, u01);
        _mm512_storeu_si512(acc_ptr.add(224) as *mut __m512i, u02);
        _mm512_storeu_si512(acc_ptr.add(240) as *mut __m512i, u10);
        _mm512_storeu_si512(acc_ptr.add(256) as *mut __m512i, u11);
        _mm512_storeu_si512(acc_ptr.add(272) as *mut __m512i, u12);
        _mm512_storeu_si512(acc_ptr.add(288) as *mut __m512i, u20);
        _mm512_storeu_si512(acc_ptr.add(304) as *mut __m512i, u21);
        _mm512_storeu_si512(acc_ptr.add(320) as *mut __m512i, u22);
        _mm512_storeu_si512(acc_ptr.add(336) as *mut __m512i, u30);
        _mm512_storeu_si512(acc_ptr.add(352) as *mut __m512i, u31);
        _mm512_storeu_si512(acc_ptr.add(368) as *mut __m512i, u32);
    }
}

/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA; `gate_tetrad_ptr`/`up_tetrad_ptr` must cover `(block_offset + n_blocks) * 512` bytes,
/// `xp0..xp2` must cover `block_offset + n_blocks`, and `acc_ptr` must cover 384 writable `i32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice(
    gate_tetrad_ptr: *const u8,
    up_tetrad_ptr: *const u8,
    xp0: &[UnifiedU8PairBlock],
    xp1: &[UnifiedU8PairBlock],
    xp2: &[UnifiedU8PairBlock],
    acc_ptr: *mut i32,
    n_blocks: usize,
    block_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `gate_tetrad_ptr`, `up_tetrad_ptr`, `xp0..xp2`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
        match (pf_hint_to_mode(pf_hint), pf_xp) {
            (1, false) => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<1, false>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
            (1, true)  => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<1, true>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
            (2, false) => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<2, false>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
            (2, true)  => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<2, true>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
            (_, false) => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<0, false>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
            (_, true)  => gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<0, true>(gate_tetrad_ptr, up_tetrad_ptr, xp0, xp1, xp2, acc_ptr, n_blocks, block_offset, init_zero),
        }
    }
}

/// Finalizes the 24 ZMM `i32` accumulators (`acc_ptr[0..384]`) produced by
/// [`gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice`].
///
/// # Safety
///
/// Requires AVX-512F/VNNI/BW/VL + FMA, and `acc_ptr` must cover 384 readable `i32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
pub unsafe fn finalize_unified_i8_row_gateup_4r_6t_acc_avx512(
    acc_ptr: *const i32,
    gate_scales_4: [f32; 4],
    gate_sums_4: [i32; 4],
    up_scales_4: [f32; 4],
    up_sums_4: [i32; 4],
    dx6: &[f32; 6],
) -> ([[f32; 6]; 4], [[f32; 6]; 4]) {
    // SAFETY: Caller guarantees `acc_ptr` covers 384 readable `i32` elements and AVX-512 intrinsics are enabled.
    unsafe {
        if gate_sums_4.iter().all(|&s| s.unsigned_abs() <= 4_194_304)
            && up_sums_4.iter().all(|&s| s.unsigned_abs() <= 4_194_304)
        {
            let gb128 = _mm256_broadcastsi128_si256(_mm_slli_epi32::<7>(_mm_loadu_si128(gate_sums_4.as_ptr() as *const __m128i)));
            let gdw_128 = _mm_loadu_ps(gate_scales_4.as_ptr());
            let gdw = _mm256_set_m128(gdw_128, gdw_128);
            let ub128 = _mm256_broadcastsi128_si256(_mm_slli_epi32::<7>(_mm_loadu_si128(up_sums_4.as_ptr() as *const __m128i)));
            let udw_128 = _mm_loadu_ps(up_scales_4.as_ptr());
            let udw = _mm256_set_m128(udw_128, udw_128);
            let mut g_cols = [0.0f32; 24];
            let mut u_cols = [0.0f32; 24];
            let g_cols_ptr = g_cols.as_mut_ptr();
            let u_cols_ptr = u_cols.as_mut_ptr();
            for p in 0..3usize {
                let off = p * 16;
                let gs = hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(48 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(96 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(144 + off) as *const __m512i),
                );
                let gf = dequant_4r_pair_i32_to_f32_avx512(gs, gb128, gdw, dx6[p * 2], dx6[p * 2 + 1]);
                _mm256_storeu_ps(g_cols_ptr.add(p * 8), gf);

                let us = hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(192 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(240 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(288 + off) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(336 + off) as *const __m512i),
                );
                let uf = dequant_4r_pair_i32_to_f32_avx512(us, ub128, udw, dx6[p * 2], dx6[p * 2 + 1]);
                _mm256_storeu_ps(u_cols_ptr.add(p * 8), uf);
            }
            let g_out: [[f32; 6]; 4] = std::array::from_fn(|r| std::array::from_fn(|t| g_cols[t * 4 + r]));
            let u_out: [[f32; 6]; 4] = std::array::from_fn(|r| std::array::from_fn(|t| u_cols[t * 4 + r]));
            return (g_out, u_out);
        }
        let g_out: [[f32; 6]; 4] = std::array::from_fn(|r| {
            let gb = r * 48;
            let (gs0, gs1) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(gb) as *const __m512i));
            let (gs2, gs3) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(gb + 16) as *const __m512i));
            let (gs4, gs5) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(gb + 32) as *const __m512i));
            let b128g = 128i64 * (gate_sums_4[r] as i64);
            let dwg = gate_scales_4[r];
            [
                ((gs0 as i64 - b128g) as f32) * (dwg * dx6[0]),
                ((gs1 as i64 - b128g) as f32) * (dwg * dx6[1]),
                ((gs2 as i64 - b128g) as f32) * (dwg * dx6[2]),
                ((gs3 as i64 - b128g) as f32) * (dwg * dx6[3]),
                ((gs4 as i64 - b128g) as f32) * (dwg * dx6[4]),
                ((gs5 as i64 - b128g) as f32) * (dwg * dx6[5]),
            ]
        });
        let u_out: [[f32; 6]; 4] = std::array::from_fn(|r| {
            let ub = 192 + r * 48;
            let (us0, us1) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(ub) as *const __m512i));
            let (us2, us3) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(ub + 16) as *const __m512i));
            let (us4, us5) = hsum512_pair_i32(_mm512_loadu_si512(acc_ptr.add(ub + 32) as *const __m512i));
            let b128u = 128i64 * (up_sums_4[r] as i64);
            let dwu = up_scales_4[r];
            [
                ((us0 as i64 - b128u) as f32) * (dwu * dx6[0]),
                ((us1 as i64 - b128u) as f32) * (dwu * dx6[1]),
                ((us2 as i64 - b128u) as f32) * (dwu * dx6[2]),
                ((us3 as i64 - b128u) as f32) * (dwu * dx6[3]),
                ((us4 as i64 - b128u) as f32) * (dwu * dx6[4]),
                ((us5 as i64 - b128u) as f32) * (dwu * dx6[5]),
            ]
        });
        (g_out, u_out)
    }
}

/// Scalar fallback for finalizing fused Gate+Up `4r x 6t` accumulators on wide K sums.
///
/// # Safety
///
/// Caller guarantees `acc_ptr` covers `384` `i32`s and `gate_chunk_ptr`/`up_chunk_ptr` cover `n_toks * chunk_stride + r_off + 4` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn finalize_unified_i8_row_gateup_4r_6t_to_chunks_fallback(
    acc_ptr: *const i32,
    g_sc: [f32; 4],
    g_sm: [i32; 4],
    u_sc: [f32; 4],
    u_sm: [i32; 4],
    dx6: &[f32; 6],
    gate_chunk_ptr: *mut f32,
    up_chunk_ptr: *mut f32,
    chunk_stride: usize,
    r_off: usize,
    n_toks: usize,
) {
    // SAFETY: Caller guarantees `acc_ptr` and destination chunk pointers are in bounds and AVX-512F/VNNI/BW/VL/FMA.
    unsafe {
        let (g_res, u_res) = finalize_unified_i8_row_gateup_4r_6t_acc_avx512(
            acc_ptr, g_sc, g_sm, u_sc, u_sm, dx6,
        );
        for t in 0..n_toks {
            let g_dst = gate_chunk_ptr.add(t * chunk_stride + r_off);
            let u_dst = up_chunk_ptr.add(t * chunk_stride + r_off);
            for r in 0..4usize {
                *g_dst.add(r) = g_res[r][t];
                *u_dst.add(r) = u_res[r][t];
            }
        }
    }
}

/// Vectorized 4-row finalizer for fused Gate+Up `4r x 6t` accumulators (`4` tetrads) writing
/// `[r0..r15]` contiguously per token directly into `gate_chunk` and `up_chunk` with zero transpose.
///
/// # Safety
///
/// Caller guarantees `acc_base` covers `4 * acc_stride` `i32`s and `gate_chunk_ptr`/`up_chunk_ptr` cover `valid_toks.min(6) * chunk_stride + 16` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finalize_unified_i8_row_gateup_4r_6t_to_chunks_avx512(
    acc_base: *const i32,
    acc_stride: usize,
    gate_scales: &[[f32; 4]; 4],
    gate_sums: &[[i32; 4]; 4],
    up_scales: &[[f32; 4]; 4],
    up_sums: &[[i32; 4]; 4],
    dx6: &[f32; 6],
    gate_chunk_ptr: *mut f32,
    up_chunk_ptr: *mut f32,
    chunk_stride: usize,
    valid_toks: usize,
) {
    // SAFETY: Caller guarantees `acc_base`, `gate_chunk_ptr`, and `up_chunk_ptr` cover 4 tetrads and `n_toks <= 6`.
    unsafe {
        let n_toks = valid_toks.min(6);
        for sub_t in 0..4usize {
            let acc_ptr = acc_base.add(sub_t * acc_stride);
            let g_sc = gate_scales[sub_t];
            let g_sm = gate_sums[sub_t];
            let u_sc = up_scales[sub_t];
            let u_sm = up_sums[sub_t];
            let r_off = sub_t * 4;
            if g_sm.iter().any(|&s| s.unsigned_abs() > 4_194_304)
                || u_sm.iter().any(|&s| s.unsigned_abs() > 4_194_304)
            {
                finalize_unified_i8_row_gateup_4r_6t_to_chunks_fallback(
                    acc_ptr, g_sc, g_sm, u_sc, u_sm, dx6,
                    gate_chunk_ptr, up_chunk_ptr, chunk_stride, r_off, n_toks,
                );
                continue;
            }
            let gb128 = _mm256_broadcastsi128_si256(_mm_slli_epi32::<7>(_mm_loadu_si128(g_sm.as_ptr() as *const __m128i)));
            let gdw_128 = _mm_loadu_ps(g_sc.as_ptr());
            let gdw = _mm256_set_m128(gdw_128, gdw_128);
            let ub128 = _mm256_broadcastsi128_si256(_mm_slli_epi32::<7>(_mm_loadu_si128(u_sm.as_ptr() as *const __m128i)));
            let udw_128 = _mm_loadu_ps(u_sc.as_ptr());
            let udw = _mm256_set_m128(udw_128, udw_128);

            let gf01 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(0) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(48) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(96) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(144) as *const __m512i),
                ),
                gb128, gdw, dx6[0], dx6[1],
            );
            let gf23 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(16) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(64) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(112) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(160) as *const __m512i),
                ),
                gb128, gdw, dx6[2], dx6[3],
            );
            let gf45 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(32) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(80) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(128) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(176) as *const __m512i),
                ),
                gb128, gdw, dx6[4], dx6[5],
            );

            let uf01 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(192) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(240) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(288) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(336) as *const __m512i),
                ),
                ub128, udw, dx6[0], dx6[1],
            );
            let uf23 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(208) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(256) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(304) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(352) as *const __m512i),
                ),
                ub128, udw, dx6[2], dx6[3],
            );
            let uf45 = dequant_4r_pair_i32_to_f32_avx512(
                hsum_4r_pair_i32_avx512(
                    _mm512_loadu_si512(acc_ptr.add(224) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(272) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(320) as *const __m512i),
                    _mm512_loadu_si512(acc_ptr.add(368) as *const __m512i),
                ),
                ub128, udw, dx6[4], dx6[5],
            );

            let g_base = gate_chunk_ptr.add(r_off);
            let u_base = up_chunk_ptr.add(r_off);
            if n_toks >= 6 {
                _mm_storeu_ps(g_base, _mm256_castps256_ps128(gf01));
                _mm_storeu_ps(g_base.add(1 * chunk_stride), _mm256_extractf128_ps::<1>(gf01));
                _mm_storeu_ps(g_base.add(2 * chunk_stride), _mm256_castps256_ps128(gf23));
                _mm_storeu_ps(g_base.add(3 * chunk_stride), _mm256_extractf128_ps::<1>(gf23));
                _mm_storeu_ps(g_base.add(4 * chunk_stride), _mm256_castps256_ps128(gf45));
                _mm_storeu_ps(g_base.add(5 * chunk_stride), _mm256_extractf128_ps::<1>(gf45));

                _mm_storeu_ps(u_base, _mm256_castps256_ps128(uf01));
                _mm_storeu_ps(u_base.add(1 * chunk_stride), _mm256_extractf128_ps::<1>(uf01));
                _mm_storeu_ps(u_base.add(2 * chunk_stride), _mm256_castps256_ps128(uf23));
                _mm_storeu_ps(u_base.add(3 * chunk_stride), _mm256_extractf128_ps::<1>(uf23));
                _mm_storeu_ps(u_base.add(4 * chunk_stride), _mm256_castps256_ps128(uf45));
                _mm_storeu_ps(u_base.add(5 * chunk_stride), _mm256_extractf128_ps::<1>(uf45));
            } else {
                let z = _mm256_setzero_ps();
                store_4r_pair_tail!(g_base, chunk_stride, n_toks, gf01, gf23, gf45, z);
                store_4r_pair_tail!(u_base, chunk_stride, n_toks, uf01, uf23, uf45, z);
            }
        }
    }
}

/// AVX-512 VNNI 4r x 1t microkernel for `UnifiedI8Row` (`10`) on `seq_len < 8` / `N=1` (`0` ZMM spills).
///
/// # Safety
/// Requires AVX-512F/VNNI/BW/VL; `tetrad_body_ptr` must cover `n_blocks * 512` readable bytes and `x_u8.len() >= n_blocks * 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl")]
pub unsafe fn vec_dot_unified_i8_row_4r_1t_vnni512(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    x_u8: &[u8],
    dx: f32,
    n_blocks: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512 intrinsics and `n_blocks` bounds on `tetrad_body_ptr` and `x_u8`.
    unsafe {
        let mut acc01 = _mm512_setzero_si512();
        let mut acc23 = _mm512_setzero_si512();
        let x_ptr = x_u8.as_ptr();

        for b in 0..n_blocks {
            let x_256 = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
            let x_512 = _mm512_broadcast_i64x4(x_256);
            let blk = tetrad_body_ptr.add(b * 512);
            let w01 = _mm512_loadu_si512(blk as *const __m512i);
            let w23 = _mm512_loadu_si512(blk.add(64) as *const __m512i);
            acc01 = _mm512_dpbusd_epi32(acc01, x_512, w01);
            acc23 = _mm512_dpbusd_epi32(acc23, x_512, w23);
        }

        let (s0, s1) = hsum512_pair_i32(acc01);
        let (s2, s3) = hsum512_pair_i32(acc23);
        [
            ((s0 as i64 - 128i64 * row_sums_4[0] as i64) as f32) * (row_scales_4[0] * dx),
            ((s1 as i64 - 128i64 * row_sums_4[1] as i64) as f32) * (row_scales_4[1] * dx),
            ((s2 as i64 - 128i64 * row_sums_4[2] as i64) as f32) * (row_scales_4[2] * dx),
            ((s3 as i64 - 128i64 * row_sums_4[3] as i64) as f32) * (row_scales_4[3] * dx),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Align32I16([i16; 16]);

#[cfg(target_arch = "x86_64")]
static AVX2_ONES_I16: Align32I16 = Align32I16([1i16; 16]);

/// Pure-`vpmaddwd` ping-pong AVX2 4r x 3t integer block accumulator (`16/16` YMMs, `0` spills,
/// overlapping `p0`/`p1` sign/multiply chains and early `p2` load). Caller MUST ensure `n_blocks > 0`.
///
/// # Safety
///
/// Caller guarantees AVX2, `n_blocks > 0`, `tetrad_body_ptr` readable for `n_blocks * 512` bytes, and `p0..p2` readable for `n_blocks * 32` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn unified_i8_4r_3t_avx2_i32_block(
    tetrad_body_ptr: *const u8,
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    n_blocks: usize,
) -> [[__m256i; 3]; 4] {
    let blk = tetrad_body_ptr;
    let ones = AVX2_ONES_I16.0.as_ptr();
    let cnt = n_blocks;
    let off = 0usize;

    let c00: __m256i;
    let c01: __m256i;
    let c02: __m256i;
    let c10: __m256i;
    let c11: __m256i;
    let c12: __m256i;
    let c20: __m256i;
    let c21: __m256i;
    let c22: __m256i;
    let c30: __m256i;
    let c31: __m256i;
    let c32: __m256i;

    // SAFETY: Caller guarantees `cnt > 0`, `avx2`, `blk` spans `cnt * 512` bytes, `p0..p2` span `cnt * 32` bytes, and all YMM clobbers are declared.
    unsafe {
        std::arch::asm!(
            "vpxor ymm0, ymm0, ymm0",
            "vpxor ymm1, ymm1, ymm1",
            "vpxor ymm2, ymm2, ymm2",
            "vpxor ymm3, ymm3, ymm3",
            "vpxor ymm4, ymm4, ymm4",
            "vpxor ymm5, ymm5, ymm5",
            "vpxor ymm6, ymm6, ymm6",
            "vpxor ymm7, ymm7, ymm7",
            "vpxor ymm8, ymm8, ymm8",
            "vpxor ymm9, ymm9, ymm9",
            "vpxor ymm10, ymm10, ymm10",
            "vpxor ymm11, ymm11, ymm11",
            "vmovdqa ymm12, ymmword ptr [{ones}]",
            ".p2align 4",
            "2:",
            // Row 0
            "vmovdqu ymm13, ymmword ptr [{blk}]",
            "vpabsb ymm14, ymm13",
            "vmovdqu ymm15, ymmword ptr [{p0} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm0, ymm0, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p1} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm1, ymm1, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p2} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm2, ymm2, ymm15",
            // Row 1
            "vmovdqu ymm13, ymmword ptr [{blk} + 32]",
            "vpabsb ymm14, ymm13",
            "vmovdqu ymm15, ymmword ptr [{p0} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm3, ymm3, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p1} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm4, ymm4, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p2} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm5, ymm5, ymm15",
            // Row 2
            "vmovdqu ymm13, ymmword ptr [{blk} + 64]",
            "vpabsb ymm14, ymm13",
            "vmovdqu ymm15, ymmword ptr [{p0} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm6, ymm6, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p1} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm7, ymm7, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p2} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm8, ymm8, ymm15",
            // Row 3
            "vmovdqu ymm13, ymmword ptr [{blk} + 96]",
            "vpabsb ymm14, ymm13",
            "vmovdqu ymm15, ymmword ptr [{p0} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm9, ymm9, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p1} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm10, ymm10, ymm15",
            "vmovdqu ymm15, ymmword ptr [{p2} + {off}]",
            "vpsignb ymm15, ymm15, ymm13",
            "vpmaddubsw ymm15, ymm14, ymm15",
            "vpmaddwd ymm15, ymm15, ymm12",
            "vpaddd ymm11, ymm11, ymm15",
            // Advance
            "add {off}, 32",
            "add {blk}, 512",
            "dec {cnt}",
            "jnz 2b",
            blk = inout(reg) blk => _,
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            p2 = in(reg) p2,
            ones = in(reg) ones,
            cnt = inout(reg) cnt => _,
            off = inout(reg) off => _,
            out("ymm0") c00,
            out("ymm1") c01,
            out("ymm2") c02,
            out("ymm3") c10,
            out("ymm4") c11,
            out("ymm5") c12,
            out("ymm6") c20,
            out("ymm7") c21,
            out("ymm8") c22,
            out("ymm9") c30,
            out("ymm10") c31,
            out("ymm11") c32,
            out("ymm12") _,
            out("ymm13") _,
            out("ymm14") _,
            out("ymm15") _,
            options(nostack, readonly),
        );
    }

    [[c00, c01, c02], [c10, c11, c12], [c20, c21, c22], [c30, c31, c32]]
}

/// Pure-`vpmaddwd` 0-spill AVX2 4r x 2t integer block accumulator (`15/16` YMMs, `0` spills).
/// Caller MUST ensure `n_blocks > 0`.
///
/// # Safety
///
/// Requires AVX2 support. `tetrad_body_ptr`, `p0`, and `p1` must be valid for reads across
/// `n_blocks` 32-element quantized blocks (`n_blocks > 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn unified_i8_4r_2t_avx2_i32_block(
    tetrad_body_ptr: *const u8,
    p0: *const u8,
    p1: *const u8,
    n_blocks: usize,
) -> [[__m256i; 2]; 4] {
    let blk = tetrad_body_ptr;
    let ones = AVX2_ONES_I16.0.as_ptr();
    let cnt = n_blocks;
    let off = 0usize;

    let c00: __m256i;
    let c01: __m256i;
    let c10: __m256i;
    let c11: __m256i;
    let c20: __m256i;
    let c21: __m256i;
    let c30: __m256i;
    let c31: __m256i;

    // SAFETY: Caller guarantees AVX2, `n_blocks > 0`, and readable spans at `blk`, `p0`, `p1`; `ones` is static 32-byte aligned.
    unsafe {
        std::arch::asm!(
            "vpxor ymm0, ymm0, ymm0",
            "vpxor ymm1, ymm1, ymm1",
            "vpxor ymm2, ymm2, ymm2",
            "vpxor ymm3, ymm3, ymm3",
            "vpxor ymm4, ymm4, ymm4",
            "vpxor ymm5, ymm5, ymm5",
            "vpxor ymm6, ymm6, ymm6",
            "vpxor ymm7, ymm7, ymm7",
            "vmovdqa ymm8, ymmword ptr [{ones}]",
            ".p2align 4",
            "2:",
            "vmovdqu ymm9, ymmword ptr [{p0} + {off}]",
            "vmovdqu ymm10, ymmword ptr [{p1} + {off}]",
            // Row 0
            "vmovdqu ymm11, ymmword ptr [{blk}]",
            "vpabsb ymm12, ymm11",
            "vpsignb ymm13, ymm9, ymm11",
            "vpsignb ymm14, ymm10, ymm11",
            "vpmaddubsw ymm13, ymm12, ymm13",
            "vpmaddubsw ymm14, ymm12, ymm14",
            "vpmaddwd ymm13, ymm13, ymm8",
            "vpmaddwd ymm14, ymm14, ymm8",
            "vpaddd ymm0, ymm0, ymm13",
            "vpaddd ymm1, ymm1, ymm14",
            // Row 1
            "vmovdqu ymm11, ymmword ptr [{blk} + 32]",
            "vpabsb ymm12, ymm11",
            "vpsignb ymm13, ymm9, ymm11",
            "vpsignb ymm14, ymm10, ymm11",
            "vpmaddubsw ymm13, ymm12, ymm13",
            "vpmaddubsw ymm14, ymm12, ymm14",
            "vpmaddwd ymm13, ymm13, ymm8",
            "vpmaddwd ymm14, ymm14, ymm8",
            "vpaddd ymm2, ymm2, ymm13",
            "vpaddd ymm3, ymm3, ymm14",
            // Row 2
            "vmovdqu ymm11, ymmword ptr [{blk} + 64]",
            "vpabsb ymm12, ymm11",
            "vpsignb ymm13, ymm9, ymm11",
            "vpsignb ymm14, ymm10, ymm11",
            "vpmaddubsw ymm13, ymm12, ymm13",
            "vpmaddubsw ymm14, ymm12, ymm14",
            "vpmaddwd ymm13, ymm13, ymm8",
            "vpmaddwd ymm14, ymm14, ymm8",
            "vpaddd ymm4, ymm4, ymm13",
            "vpaddd ymm5, ymm5, ymm14",
            // Row 3
            "vmovdqu ymm11, ymmword ptr [{blk} + 96]",
            "vpabsb ymm12, ymm11",
            "vpsignb ymm13, ymm9, ymm11",
            "vpsignb ymm14, ymm10, ymm11",
            "vpmaddubsw ymm13, ymm12, ymm13",
            "vpmaddubsw ymm14, ymm12, ymm14",
            "vpmaddwd ymm13, ymm13, ymm8",
            "vpmaddwd ymm14, ymm14, ymm8",
            "vpaddd ymm6, ymm6, ymm13",
            "vpaddd ymm7, ymm7, ymm14",
            // Advance
            "add {off}, 32",
            "add {blk}, 512",
            "dec {cnt}",
            "jnz 2b",
            blk = inout(reg) blk => _,
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            ones = in(reg) ones,
            cnt = inout(reg) cnt => _,
            off = inout(reg) off => _,
            out("ymm0") c00,
            out("ymm1") c01,
            out("ymm2") c10,
            out("ymm3") c11,
            out("ymm4") c20,
            out("ymm5") c21,
            out("ymm6") c30,
            out("ymm7") c31,
            out("ymm8") _,
            out("ymm9") _,
            out("ymm10") _,
            out("ymm11") _,
            out("ymm12") _,
            out("ymm13") _,
            out("ymm14") _,
            options(nostack, readonly),
        );
    }

    [[c00, c01], [c10, c11], [c20, c21], [c30, c31]]
}

/// Saturation-proof AVX2 4r x 3t microkernel for `UnifiedI8Row` (`10`): `x0_q, x1_q, x2_q` hold signed `i8` (`[-127..127]`),
/// using 12 pinned YMM accumulators + ping-pong `vpmaddwd` (`0` YMM stack spills in K-loop).
///
/// # Safety
/// `x0_q`, `x1_q`, `x2_q` must store signed `i8` (in `[-127..127]`) as `u8`; `tetrad_body_ptr` must cover `n_blocks * 512` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn gemm_ukernel_unified_i8_row_4r_3t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x0_q: &[u8],
    x1_q: &[u8],
    x2_q: &[u8],
    dx0: f32,
    dx1: f32,
    dx2: f32,
    n_blocks: usize,
) -> [[f32; 3]; 4] {
    if n_blocks == 0 {
        return [[0.0f32; 3]; 4];
    }
    debug_assert!(x0_q.len() >= n_blocks * 32 && x1_q.len() >= n_blocks * 32 && x2_q.len() >= n_blocks * 32);
    // SAFETY: Caller guarantees valid `tetrad_body_ptr`, `x*_q` cover `n_blocks * 32` bytes (`n_blocks > 0`), and AVX2 is enabled.
    let c = unsafe {
        unified_i8_4r_3t_avx2_i32_block(
            tetrad_body_ptr,
            x0_q.as_ptr(),
            x1_q.as_ptr(),
            x2_q.as_ptr(),
            n_blocks,
        )
    };
    // SAFETY: `row_scales_4` is a `[f32; 4]` (16 readable bytes).
    let v_sw = unsafe { _mm_loadu_ps(row_scales_4.as_ptr()) };
    // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
    let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
    // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
    let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
    // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
    let s2 = unsafe { hsum_4r_i32_avx2(c[0][2], c[1][2], c[2][2], c[3][2]) };
    let f0 = _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_mul_ps(v_sw, _mm_set1_ps(dx0)));
    let f1 = _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_mul_ps(v_sw, _mm_set1_ps(dx1)));
    let f2 = _mm_mul_ps(_mm_cvtepi32_ps(s2), _mm_mul_ps(v_sw, _mm_set1_ps(dx2)));
    let mut o0 = [0.0f32; 4];
    let mut o1 = [0.0f32; 4];
    let mut o2 = [0.0f32; 4];
    // SAFETY: `o0`, `o1`, and `o2` are `[f32; 4]` arrays (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), f0);
        _mm_storeu_ps(o1.as_mut_ptr(), f1);
        _mm_storeu_ps(o2.as_mut_ptr(), f2);
    }
    [
        [o0[0], o1[0], o2[0]],
        [o0[1], o1[1], o2[1]],
        [o0[2], o1[2], o2[2]],
        [o0[3], o1[3], o2[3]],
    ]
}

/// Saturation-proof AVX2 4r x 2t microkernel for `UnifiedI8Row` (`10`): `x0_q, x1_q` hold signed `i8` (`[-127..127]`),
/// `vpmaddubsw` (`|prod| <= 32,512 <= 32,767`, exact!), and `vpmaddwd` (`15/16` YMMs, `0` spills).
///
/// # Safety
/// `x0_q`, `x1_q` must store signed `i8` (in `[-127..127]`) as `u8`; `tetrad_body_ptr` must cover `n_blocks * 512` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn gemm_ukernel_unified_i8_row_4r_2t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x0_q: &[u8],
    x1_q: &[u8],
    dx0: f32,
    dx1: f32,
    n_blocks: usize,
) -> [[f32; 2]; 4] {
    if n_blocks == 0 {
        return [[0.0f32; 2]; 4];
    }
    debug_assert!(x0_q.len() >= n_blocks * 32 && x1_q.len() >= n_blocks * 32);
    // SAFETY: Caller guarantees valid `tetrad_body_ptr`, `x*_q` cover `n_blocks * 32` bytes (`n_blocks > 0`), and AVX2 is enabled.
    let c = unsafe {
        unified_i8_4r_2t_avx2_i32_block(
            tetrad_body_ptr,
            x0_q.as_ptr(),
            x1_q.as_ptr(),
            n_blocks,
        )
    };
    // SAFETY: `row_scales_4` is a `[f32; 4]` (16 readable bytes).
    let v_sw = unsafe { _mm_loadu_ps(row_scales_4.as_ptr()) };
    // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
    let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
    // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
    let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
    let f0 = _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_mul_ps(v_sw, _mm_set1_ps(dx0)));
    let f1 = _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_mul_ps(v_sw, _mm_set1_ps(dx1)));
    let mut o0 = [0.0f32; 4];
    let mut o1 = [0.0f32; 4];
    // SAFETY: `o0` and `o1` are `[f32; 4]` arrays (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), f0);
        _mm_storeu_ps(o1.as_mut_ptr(), f1);
    }
    [
        [o0[0], o1[0]],
        [o0[1], o1[1]],
        [o0[2], o1[2]],
        [o0[3], o1[3]],
    ]
}

/// Saturation-proof AVX2 4r x 1t microkernel for `UnifiedI8Row` (`10`).
///
/// # Safety
///
/// Requires AVX2 support. `tetrad_body_ptr` must cover `n_blocks * 512` readable bytes and `x_q`
/// must cover `n_blocks * 32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn vec_dot_unified_i8_row_4r_1t_avx2(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    x_q: &[u8],
    dx: f32,
    n_blocks: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2 and valid readable bounds on `tetrad_body_ptr` and `x_q` across `n_blocks`.
    unsafe {
        let mut c0 = _mm256_setzero_si256();
        let mut c1 = _mm256_setzero_si256();
        let mut c2 = _mm256_setzero_si256();
        let mut c3 = _mm256_setzero_si256();
        let ones_i16 = _mm256_set1_epi16(1);
        let px = x_q.as_ptr();

        for b in 0..n_blocks {
            let blk = tetrad_body_ptr.add(b * 512);
            let x = _mm256_loadu_si256(px.add(b * 32) as *const __m256i);

            let w0 = _mm256_loadu_si256(blk as *const __m256i);
            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)), ones_i16));

            let w1 = _mm256_loadu_si256(blk.add(32) as *const __m256i);
            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)), ones_i16));

            let w2 = _mm256_loadu_si256(blk.add(64) as *const __m256i);
            c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x, w2)), ones_i16));

            let w3 = _mm256_loadu_si256(blk.add(96) as *const __m256i);
            c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x, w3)), ones_i16));
        }

        [
            (hsum256_epi32(c0) as f32) * (row_scales_4[0] * dx),
            (hsum256_epi32(c1) as f32) * (row_scales_4[1] * dx),
            (hsum256_epi32(c2) as f32) * (row_scales_4[2] * dx),
            (hsum256_epi32(c3) as f32) * (row_scales_4[3] * dx),
        ]
    }
}

/// Optional VEX-encoded AVX-VNNI 4r x 2t microkernel for `UnifiedI8Row` (`10`) (`x_u8 = q ^ 0x80`).
///
/// # Safety
///
/// Requires AVX2 + AVX-VNNI support. `tetrad_body_ptr` must cover `n_blocks * 512` readable bytes
/// and `x0_u8`/`x1_u8` must cover `n_blocks * 32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn gemm_ukernel_unified_i8_row_4r_2t_avxvnni(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    x0_u8: &[u8],
    x1_u8: &[u8],
    dx0: f32,
    dx1: f32,
    n_blocks: usize,
) -> [[f32; 2]; 4] {
    // SAFETY: Caller guarantees AVX2 + AVX-VNNI and valid readable spans on `tetrad_body_ptr`, `x0_u8`, and `x1_u8` for `n_blocks`.
    unsafe {
        let mut c00 = _mm256_setzero_si256();
        let mut c01 = _mm256_setzero_si256();
        let mut c10 = _mm256_setzero_si256();
        let mut c11 = _mm256_setzero_si256();
        let mut c20 = _mm256_setzero_si256();
        let mut c21 = _mm256_setzero_si256();
        let mut c30 = _mm256_setzero_si256();
        let mut c31 = _mm256_setzero_si256();
        let p0 = x0_u8.as_ptr();
        let p1 = x1_u8.as_ptr();

        for b in 0..n_blocks {
            let blk = tetrad_body_ptr.add(b * 512);
            let x0 = _mm256_loadu_si256(p0.add(b * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(p1.add(b * 32) as *const __m256i);

            let w0 = _mm256_loadu_si256(blk as *const __m256i);
            c00 = _mm256_dpbusd_epi32(c00, x0, w0);
            c01 = _mm256_dpbusd_epi32(c01, x1, w0);

            let w1 = _mm256_loadu_si256(blk.add(32) as *const __m256i);
            c10 = _mm256_dpbusd_epi32(c10, x0, w1);
            c11 = _mm256_dpbusd_epi32(c11, x1, w1);

            let w2 = _mm256_loadu_si256(blk.add(64) as *const __m256i);
            c20 = _mm256_dpbusd_epi32(c20, x0, w2);
            c21 = _mm256_dpbusd_epi32(c21, x1, w2);

            let w3 = _mm256_loadu_si256(blk.add(96) as *const __m256i);
            c30 = _mm256_dpbusd_epi32(c30, x0, w3);
            c31 = _mm256_dpbusd_epi32(c31, x1, w3);
        }

        let mut out = [[0.0f32; 2]; 4];
        let pairs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
        for r in 0..4 {
            let b128 = 128i64 * (row_sums_4[r] as i64);
            let dw = row_scales_4[r];
            out[r][0] = ((hsum256_epi32(pairs[r].0) as i64 - b128) as f32) * (dw * dx0);
            out[r][1] = ((hsum256_epi32(pairs[r].1) as i64 - b128) as f32) * (dw * dx1);
        }
        out
    }
}

/// Optional VEX-encoded AVX-VNNI 4r x 1t microkernel for `UnifiedI8Row` (`10`) (`x_u8 = q ^ 0x80`).
///
/// # Safety
///
/// Requires AVX2 + AVX-VNNI support. `tetrad_body_ptr` must cover `n_blocks * 512` readable bytes
/// and `x_u8` must cover `n_blocks * 32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_unified_i8_row_4r_1t_avxvnni(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    x_u8: &[u8],
    dx: f32,
    n_blocks: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2 + AVX-VNNI and readable bounds on `tetrad_body_ptr` and `x_u8` across `n_blocks`.
    unsafe {
        let mut c0 = _mm256_setzero_si256();
        let mut c1 = _mm256_setzero_si256();
        let mut c2 = _mm256_setzero_si256();
        let mut c3 = _mm256_setzero_si256();
        let px = x_u8.as_ptr();
        for b in 0..n_blocks {
            let blk = tetrad_body_ptr.add(b * 512);
            let x = _mm256_loadu_si256(px.add(b * 32) as *const __m256i);
            c0 = _mm256_dpbusd_epi32(c0, x, _mm256_loadu_si256(blk as *const __m256i));
            c1 = _mm256_dpbusd_epi32(c1, x, _mm256_loadu_si256(blk.add(32) as *const __m256i));
            c2 = _mm256_dpbusd_epi32(c2, x, _mm256_loadu_si256(blk.add(64) as *const __m256i));
            c3 = _mm256_dpbusd_epi32(c3, x, _mm256_loadu_si256(blk.add(96) as *const __m256i));
        }
        [
            ((hsum256_epi32(c0) as i64 - 128i64 * row_sums_4[0] as i64) as f32) * (row_scales_4[0] * dx),
            ((hsum256_epi32(c1) as i64 - 128i64 * row_sums_4[1] as i64) as f32) * (row_scales_4[1] * dx),
            ((hsum256_epi32(c2) as i64 - 128i64 * row_sums_4[2] as i64) as f32) * (row_scales_4[2] * dx),
            ((hsum256_epi32(c3) as i64 - 128i64 * row_sums_4[3] as i64) as f32) * (row_scales_4[3] * dx),
        ]
    }
}

/// Shared scalar 4r x 1t fallback for `UnifiedI8Row` (`10`) (supports both `u8 ^ 0x80` and signed `i8`).
///
/// # Safety
/// Caller must ensure `tetrad_body_ptr` is valid for reads of at least `n_blocks * 512` bytes
/// (specifically `(n_blocks - 1) * 512 + 128` bytes when `n_blocks > 0`) and `x_q.len() >= n_blocks * 32`.
#[inline]
pub unsafe fn vec_dot_unified_i8_row_4r_1t_scalar(
    tetrad_body_ptr: *const u8,
    row_scales_4: [f32; 4],
    row_sums_4: [i32; 4],
    x_q: &[u8],
    dx: f32,
    n_blocks: usize,
    x_is_u8_biased: bool,
) -> [f32; 4] {
    let mut s = [0i64; 4];
    for b in 0..n_blocks {
        // SAFETY: caller ensures `tetrad_body_ptr` covers `n_blocks * 512` bytes.
        let blk = unsafe { std::slice::from_raw_parts(tetrad_body_ptr.add(b * 512), 128) };
        let x_blk = &x_q[b * 32..(b + 1) * 32];
        for r in 0..4 {
            let w_row = &blk[r * 32..(r + 1) * 32];
            let mut acc = 0i64;
            if x_is_u8_biased {
                for k in 0..32 {
                    acc += (x_blk[k] as i64) * (w_row[k] as i8 as i64);
                }
            } else {
                for k in 0..32 {
                    acc += (x_blk[k] as i8 as i64) * (w_row[k] as i8 as i64);
                }
            }
            s[r] += acc;
        }
    }
    let bias = if x_is_u8_biased { 128i64 } else { 0i64 };
    [
        ((s[0] - bias * row_sums_4[0] as i64) as f32) * (row_scales_4[0] * dx),
        ((s[1] - bias * row_sums_4[1] as i64) as f32) * (row_scales_4[1] * dx),
        ((s[2] - bias * row_sums_4[2] as i64) as f32) * (row_scales_4[2] * dx),
        ((s[3] - bias * row_sums_4[3] as i64) as f32) * (row_scales_4[3] * dx),
    ]
}
