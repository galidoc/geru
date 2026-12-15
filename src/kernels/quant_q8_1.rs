// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Q8_1 activation block types and SIMD quantization kernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use crate::error::GeruError;

use super::fused_norm::{MAX_STACK_TASKS, TOKEN_PARALLEL_MIN_ROWS};
#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_avx512bw, has_avx512f, has_avx512vl, has_avx512vnni_vl, has_fma};
use super::thread_pool::{global_thread_pool};

#[cfg(all(doc, target_arch = "x86_64"))]
use super::gemm_q8_avx512::gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw;

/// Quantized 32-element Q8_1 block for dynamic activation quantization.
///
/// Compact 40-byte layout (replacing 32 bytes of per-lane `neg_corr:[i32;8]`).
/// The XOR-bias correction is stored as the single scalar `s = sum(qs)` and
/// applied once by every dot-product consumer. This is mathematically exact
/// because the correction is linear across lanes: the consumers compute
/// `_mm256_dpbusd_epi32(zero, w_qs ^ 0x80, x_qs)` whose lanes accumulate
/// `sum_k (w_k + 128) * x_k = sum_k w_k * x_k + 128 * s`, so subtracting
/// `128 * s * d_w * d_x` once per (row, token, block) reproduces the exact
/// integer-exact value before float conversion.
///
/// Layout choice: `align(8)` yields a 40-byte stride (`size_of == 40`): the
/// 32-byte `qs` loads are unaligned regardless, `d` lands on an 8-byte boundary
/// and the 4-byte `d`/`s` fields can never split a cache line. 40 bytes also
/// cuts the Q8_1 activation working set 2.4x versus 96-byte blocks
/// (ffn_down 512-token activations shrink from 10.62 MB to 4.42 MB).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ8_1 {
    pub qs: [i8; 32],
    pub d: f32,
    /// Sum of the 32 quantized integers: `s = sum(qs)`; feeds the `-128 * s`
    /// XOR-bias correction applied once inside the dot-product consumers.
    pub s: i32,
}

impl Default for BlockQ8_1 {
    #[inline(always)]
    fn default() -> Self {
        Self {
            qs: [0; 32],
            d: 0.0,
            s: 0,
        }
    }
}

impl BlockQ8_1 {
    #[inline(always)]
    pub fn new(d: f32, qs: [i8; 32]) -> Self {
        let s: i32 = qs.iter().map(|&v| v as i32).sum();
        Self { qs, d, s }
    }
}

/// Dynamically quantizes a row of FP32 activations into 32-element `BlockQ8_1` blocks.
pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) {
    assert!(out.len() >= x.len().div_ceil(32), "Output buffer too small for Q8_1 blocks");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_fma() && x.len() >= 32 {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            unsafe { quantize_row_q8_1_avx2(x, out) };
            return;
        }
    }
    quantize_row_q8_1_scalar(x, out);
}

/// Dynamically quantizes a row of FP32 activations into 32-element `BlockQ8_1` blocks (AVX2+FMA).
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available and `out.len() >= x.len() / 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_row_q8_1_avx2(x: &[f32], out: &mut [BlockQ8_1]) { unsafe {
    let cols = x.len();
    let n_blocks = cols / 32;
    let sign_mask = _mm256_set1_ps(-0.0);

    for b in 0..n_blocks {
        // Shared 40-byte block core (identical to the pair quantizer below).
        let (q01, q23, d) = q8_1_quantize_block_avx2(x.as_ptr().add(b * 32), sign_mask);

        let out_block = out.get_unchecked_mut(b);
        out_block.d = d;
        let dst_ptr = out_block.qs.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(dst_ptr, q01);
        _mm_storeu_si128(dst_ptr.add(1), q23);

        // Store the scalar block sum `s = sum(qs)` instead of a 32-byte per-lane
        // neg_corr vector. sum16 lanes hold the per-4-element sums (signed),
        // sum32 lanes hold per-8-element sums; horizontally reduce the 8 lanes
        // of sum32 to the single scalar s.
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_i16 = _mm256_set1_epi16(1);
        let qs_vec = _mm256_set_m128i(q23, q01);
        let sum16 = _mm256_maddubs_epi16(ones_u8, qs_vec);
        let sum32 = _mm256_madd_epi16(sum16, ones_i16);
        let mut s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum32),
            _mm256_extracti128_si256(sum32, 1),
        );
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x0E));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x01));
        out_block.s = _mm_cvtsi128_si32(s128);
    }

    let rem = cols % 32;
    if rem > 0 {
        let chunk = &x[n_blocks * 32..cols];
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for i in 0..rem {
            let v = (chunk[i] * id).round();
            qs[i] = v.clamp(-128.0, 127.0) as i8;
        }
        out[n_blocks] = BlockQ8_1::new(d, qs);
    }
}}

/// Fallback scalar implementation of dynamic Q8_1 activation quantization.
pub fn quantize_row_q8_1_scalar(x: &[f32], out: &mut [BlockQ8_1]) {
    let cols = x.len();
    let n_blocks = cols / 32;
    assert!(out.len() >= cols.div_ceil(32), "Output buffer too small for Q8_1 blocks");

    for b in 0..n_blocks {
        let chunk = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for i in 0..32 {
            let v = (chunk[i] * id).round();
            qs[i] = v.clamp(-128.0, 127.0) as i8;
        }
        out[b] = BlockQ8_1::new(d, qs);
    }

    let rem = cols % 32;
    if rem > 0 {
        let chunk = &x[n_blocks * 32..cols];
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for i in 0..rem {
            let v = (chunk[i] * id).round();
            qs[i] = v.clamp(-128.0, 127.0) as i8;
        }
        out[n_blocks] = BlockQ8_1::new(d, qs);
    }
}

// Pre-paired two-token Q8_1 activations for the true 512-bit
// ZMM VNNI microkernel (MR = 4, NR = 8)

/// Pre-paired two-token Q8_1 activation block feeding
/// [`gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw`] (MR = 4 weight rows x NR = 8
/// tokens = 4 activation pair-rows).
///
/// Structure per `(token pair 2j/2j+1, K-block b)`:
/// * `qs_pair[0..32]`  -- token 2j's 32 quantized ints for block b,
/// * `qs_pair[32..64]` -- token 2j+1's 32 quantized ints for block b,
/// * `dx_pair[0..8]`   -- token 2j: lane 0 = `d` (block scale), lane 1 =
///   `s` (exact f32 block sum of those 32 quantized ints for zero-point
///   hoisting; `|s| <= 4064` so f32 holds it exactly), lanes 2..7 =
///   `d` copies,
/// * `dx_pair[8..16]`  -- token 2j+1: lane 8 = `d`, lane 9 = `s`, lanes
///   10..15 = `d` copies.
///
/// Compact 128-byte pair layout adapted to the 40-byte `BlockQ8_1`:
///
/// 1. **No per-lane `nc_pair: [i32; 16]` field.** Instead of storing a
///    64-byte neg-correlation initial accumulator (`nc[j] = -128 * sum(quad_j)`),
///    it is recomputed inside the microkernel from `qs_pair` with ONE extra
///    `dpbusd` + one `vpsubd` per pair per K-block (`dpbusd(zero, 0x80_bytes,
///    x)` yields `128 * quadsum` lanes, i.e. `a = 128` as the UNSIGNED operand,
///    `b = x` as the SIGNED operand), keeping the pair struct at 128 bytes
///    (64 B/token per block vs 40 B for token-major `BlockQ8_1`).
///
/// 2. **`dx_pair` kept inside the pair body** (not split into a separate
///    per-pair array): the per-token block scale `d` changes with every
///    K-block, so `dx_pair` must be indexed per `(pair, block)` anyway and
///    co-locating it means the kernel issues exactly ONE aligned `_mm512_load_ps`
///    per pair per block.
///
///    **Zero-point hoist lanes 1 / 9:** each pair's `dx_pair[1]` / `dx_pair[9]`
///    carries `s = sum(qs)` of that token's 32 quantized ints (exact f32,
///    `|s| <= 4064`), so the ROWQ8 ukernel can hoist the u8+128 zero-point
///    bias out of its main loop and subtract `128 * sum_b (s_b * d_b)` ONCE
///    in the epilogue (identical across all 4 weight rows). The quantizers
///    emit these lanes; the legacy pair ukernel (which still cancels the
///    bias per block) re-selects the true `d` with a fixed `vpermps` lane
///    selector on `dx_pair[0]` / `dx_pair[8]`.
///
/// Integer provenance is fully linear and identical to the token-major path:
/// the dpbusd lanes hold `sum(w*u8)x + 128*quadsum(x)` and the negated
/// `128*quadsum` initial accumulator cancels the bias, so each 256-bit half of
/// `dpbusd(nc, w_b + 0x80, qs_half)` consumes ONLY its own token's 32 ints and
/// reduces to the true `sum_k w_k * x_k` of that token's block -- i.e. the
/// `-128 * s_token` XOR-bias correction IS applied per pair-half, per block,
/// exactly like the `4r_4t` kernel's `-128 * bx.s`; linearity
/// (`sum(a+b) = sum(a) + sum(b)`) is what makes the per-quads pre-add/subtract
/// equal to a single whole-block `-128 * s` subtraction.
///
/// `align(64)` + 128-byte stride: both fields sit on 64-byte boundaries so the
/// kernel's `_mm512_load_si512` / `_mm512_load_ps` are single-benign aligned
/// whole-line loads (no split cache lines anywhere in an array of these).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ8_1Pair {
    pub qs_pair: [i8; 64],
    pub dx_pair: [f32; 16],
}

impl Default for BlockQ8_1Pair {
    #[inline(always)]
    fn default() -> Self {
        Self {
            qs_pair: [0; 64],
            dx_pair: [0.0; 16],
        }
    }
}

const _: () = assert!(std::mem::size_of::<BlockQ8_1Pair>() == 128);

const _: () = assert!(std::mem::align_of::<BlockQ8_1Pair>() == 64);

/// Quantizes ONE K-block chunk (up to 32 f32s per row) of two adjacent token
/// rows into a single [`BlockQ8_1Pair`]: row A -> `qs_pair[0..32]` +
/// `dx_pair[0..8]` (its `d` broadcast), row B -> `qs_pair[32..64]` +
/// `dx_pair[8..16]`. Dispatches the AVX2/FMA block core when both chunks are
/// full 32-float blocks, scalar otherwise (chunk lens < 32 are zero-padded like
/// [`quantize_row_q8_1_scalar`]).
///
/// The per-block `amax/127` scale + round-to-nearest-even core is bit-identical
/// to [`quantize_row_q8_1`]; the memory arrangement differs and the exact f32
/// block sum `s = sum(qs)` is emitted into `dx_pair[1]` / `dx_pair[9]`
/// (zero-point hoist contract -- see the struct doc).
///
/// Per-buffer layout: `s_layout` selects the `dx_pair` lane contract.
/// `true` (rowq8-consumer buffers) keeps the s-hoist lane write;
/// `false` (legacy pair-ukernel consumers) produces the plain
/// layout -- all eight lanes of each half hold the block scale `d` -- which
/// restores the legacy kernel's zero-cost full-vector dx multiplier. The
/// callers of a given buffer must agree with its ukernel: `s_layout` == the
/// `rowq8: Some(..)`-ness of the pair GEMM that consumes it.
/// Computes the 8 precomputed zero-point correction floats `corr_a0..corr_b3`
/// for an 8-token group from its 4 activation pairs `xp0..xp3`.
/// Each token's correction is `128.0 * sum_b (d_b * s_b)` where `s_b = sum(qs_b)`.
#[inline]
pub fn compute_pair_corr_8t(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    let use_avx512vnni = has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512vnni = false;
    compute_pair_corr_8t_with_isa(xp0, xp1, xp2, xp3, use_avx512vnni)
}

/// Variant of [`compute_pair_corr_8t`] with caller-hoisted AVX-512 VNNI capability flag.
#[inline]
pub fn compute_pair_corr_8t_with_isa(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    use_avx512vnni: bool,
) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512vnni {
            // SAFETY: Caller verified `has_avx512vnni_vl()`; slices indexed up to `xp0.len().min(...)`.
            return unsafe { compute_pair_corr_8t_avx512vnni(xp0, xp1, xp2, xp3) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512vnni;
    let mut corr = [0.0f32; 8];
    let n_blocks = xp0.len().min(xp1.len()).min(xp2.len()).min(xp3.len());
    for b in 0..n_blocks {
        let pairs = [
            (&xp0[b], 0),
            (&xp1[b], 2),
            (&xp2[b], 4),
            (&xp3[b], 6),
        ];
        for (&blk, tok_idx) in pairs {
            let da = blk.dx_pair[0];
            let mut sa = 0i32;
            for &q in &blk.qs_pair[0..32] {
                sa += q as i32;
            }
            corr[tok_idx] += 128.0 * da * (sa as f32);

            let db = blk.dx_pair[8];
            let mut sb = 0i32;
            for &q in &blk.qs_pair[32..64] {
                sb += q as i32;
            }
            corr[tok_idx + 1] += 128.0 * db * (sb as f32);
        }
    }
    corr
}

/// Computes `128.0 * d_x * sum(q)` correction terms for 4 `BlockQ8_1Pair` rows (8 tokens) using AVX-512 VNNI.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VNNI/BW/VL; `xp0..xp3` have equal non-zero block counts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl")]
unsafe fn compute_pair_corr_8t_avx512vnni(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
) -> [f32; 8] {
    // SAFETY: `b < n_blocks == xp*.len().min()` guarantees in-bounds `get_unchecked(b)`.
    unsafe {
    let n_blocks = xp0.len().min(xp1.len()).min(xp2.len()).min(xp3.len());
    let v_zero = _mm512_setzero_si512();
    let v_ones = _mm512_set1_epi8(1);
    let v_128 = _mm_set1_ps(128.0);
    let mut corr0123 = _mm_setzero_ps();
    let mut corr4567 = _mm_setzero_ps();

    for b in 0..n_blocks {
        let b0 = xp0.get_unchecked(b);
        let q0 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b0.qs_pair.as_ptr() as *const __m512i));
        let b1 = xp1.get_unchecked(b);
        let q1 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b1.qs_pair.as_ptr() as *const __m512i));

        let p01 = _mm256_hadd_epi32(_mm512_castsi512_si256(q0), _mm512_extracti64x4_epi64::<1>(q0));
        let p23 = _mm256_hadd_epi32(_mm512_castsi512_si256(q1), _mm512_extracti64x4_epi64::<1>(q1));
        let p0123 = _mm256_hadd_epi32(p01, p23);
        let s0123 = _mm_add_epi32(_mm256_castsi256_si128(p0123), _mm256_extracti128_si256::<1>(p0123));
        let dx01 = _mm_castsi128_ps(_mm_unpacklo_epi64(
            _mm_loadl_epi64(b0.dx_pair.as_ptr().add(7) as *const __m128i),
            _mm_loadl_epi64(b1.dx_pair.as_ptr().add(7) as *const __m128i),
        ));
        corr0123 = _mm_add_ps(corr0123, _mm_mul_ps(_mm_mul_ps(v_128, dx01), _mm_cvtepi32_ps(s0123)));

        let b2 = xp2.get_unchecked(b);
        let q2 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b2.qs_pair.as_ptr() as *const __m512i));
        let b3 = xp3.get_unchecked(b);
        let q3 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b3.qs_pair.as_ptr() as *const __m512i));

        let p45 = _mm256_hadd_epi32(_mm512_castsi512_si256(q2), _mm512_extracti64x4_epi64::<1>(q2));
        let p67 = _mm256_hadd_epi32(_mm512_castsi512_si256(q3), _mm512_extracti64x4_epi64::<1>(q3));
        let p4567 = _mm256_hadd_epi32(p45, p67);
        let s4567 = _mm_add_epi32(_mm256_castsi256_si128(p4567), _mm256_extracti128_si256::<1>(p4567));
        let dx23 = _mm_castsi128_ps(_mm_unpacklo_epi64(
            _mm_loadl_epi64(b2.dx_pair.as_ptr().add(7) as *const __m128i),
            _mm_loadl_epi64(b3.dx_pair.as_ptr().add(7) as *const __m128i),
        ));
        corr4567 = _mm_add_ps(corr4567, _mm_mul_ps(_mm_mul_ps(v_128, dx23), _mm_cvtepi32_ps(s4567)));
    }
    let mut corr = [0.0f32; 8];
    _mm_storeu_ps(corr.as_mut_ptr(), corr0123);
    _mm_storeu_ps(corr.as_mut_ptr().add(4), corr4567);
    corr
}}

/// Pre-computes per-block activation zero-point corrections (`128.0 * dx * sum(x_q)`) for an
/// 8-token group (`xp0..xp3`), writing `n_blocks * 8` floats `[cx0..cx7]` at `out[b * 8..b * 8 + 8]`
/// (`Blockq8` panel hoist).
#[inline]
pub fn compute_block_corr_8t(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx512vnni = has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512vnni = false;
    compute_block_corr_8t_with_isa(xp0, xp1, xp2, xp3, out, use_avx512vnni);
}

/// Variant of [`compute_block_corr_8t`] with caller-hoisted AVX-512 VNNI capability flag.
#[inline]
pub fn compute_block_corr_8t_with_isa(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    out: &mut [f32],
    use_avx512vnni: bool,
) {
    let n_blocks = xp0.len().min(xp1.len()).min(xp2.len()).min(xp3.len());
    let needed = n_blocks
        .checked_mul(8)
        .expect("compute_block_corr_8t output length overflow");
    assert!(
        out.len() >= needed,
        "compute_block_corr_8t: out.len() {} < needed {}",
        out.len(),
        needed
    );
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512vnni {
            // SAFETY: Caller verified `has_avx512vnni_vl()`; slice bounds checked.
            unsafe { compute_block_corr_8t_avx512vnni(xp0, xp1, xp2, xp3, out, n_blocks) };
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512vnni;
    for b in 0..n_blocks {
        let base = b * 8;
        for (pair_idx, blk) in [&xp0[b], &xp1[b], &xp2[b], &xp3[b]].into_iter().enumerate() {
            let mut sa = 0i32;
            for &q in &blk.qs_pair[0..32] {
                sa += q as i32;
            }
            let mut sb = 0i32;
            for &q in &blk.qs_pair[32..64] {
                sb += q as i32;
            }
            out[base + pair_idx * 2] = 128.0 * blk.dx_pair[0] * (sa as f32);
            out[base + pair_idx * 2 + 1] = 128.0 * blk.dx_pair[8] * (sb as f32);
        }
    }
}

/// Computes per-K-block `128.0 * d_x * sum(q)` correction scalars for 4 `BlockQ8_1Pair` streams into `out`.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VNNI/BW/VL, `xp0..xp3.len() >= n_blocks`, and `out.len() >= n_blocks * 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl")]
unsafe fn compute_block_corr_8t_avx512vnni(
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    out: &mut [f32],
    n_blocks: usize,
) {
    // SAFETY: Caller guarantees `xp0..xp3` hold at least `n_blocks` and `out` holds `n_blocks * 8` floats.
    unsafe {
    let v_zero = _mm512_setzero_si512();
    let v_ones = _mm512_set1_epi8(1);
    let v_128 = _mm_set1_ps(128.0);
    let out_ptr = out.as_mut_ptr();

    for b in 0..n_blocks {
        let dst = out_ptr.add(b * 8);

        let b0 = xp0.get_unchecked(b);
        let q0 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b0.qs_pair.as_ptr() as *const __m512i));
        let b1 = xp1.get_unchecked(b);
        let q1 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b1.qs_pair.as_ptr() as *const __m512i));

        let p01 = _mm256_hadd_epi32(_mm512_castsi512_si256(q0), _mm512_extracti64x4_epi64(q0, 1));
        let p23 = _mm256_hadd_epi32(_mm512_castsi512_si256(q1), _mm512_extracti64x4_epi64(q1, 1));
        let p0123 = _mm256_hadd_epi32(p01, p23);
        let s0123 = _mm_add_epi32(_mm256_castsi256_si128(p0123), _mm256_extracti128_si256(p0123, 1));
        // `dx_pair[7]` == `dx_pair[0]` (token A scale) and `dx_pair[8]` (token B scale) are adjacent in memory.
        let dx01 = _mm_castsi128_ps(_mm_unpacklo_epi64(
            _mm_loadl_epi64(b0.dx_pair.as_ptr().add(7) as *const __m128i),
            _mm_loadl_epi64(b1.dx_pair.as_ptr().add(7) as *const __m128i),
        ));
        _mm_storeu_ps(dst, _mm_mul_ps(_mm_mul_ps(v_128, dx01), _mm_cvtepi32_ps(s0123)));

        let b2 = xp2.get_unchecked(b);
        let q2 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b2.qs_pair.as_ptr() as *const __m512i));
        let b3 = xp3.get_unchecked(b);
        let q3 = _mm512_dpbusd_epi32(v_zero, v_ones, _mm512_load_si512(b3.qs_pair.as_ptr() as *const __m512i));

        let p45 = _mm256_hadd_epi32(_mm512_castsi512_si256(q2), _mm512_extracti64x4_epi64(q2, 1));
        let p67 = _mm256_hadd_epi32(_mm512_castsi512_si256(q3), _mm512_extracti64x4_epi64(q3, 1));
        let p4567 = _mm256_hadd_epi32(p45, p67);
        let s4567 = _mm_add_epi32(_mm256_castsi256_si128(p4567), _mm256_extracti128_si256(p4567, 1));
        let dx23 = _mm_castsi128_ps(_mm_unpacklo_epi64(
            _mm_loadl_epi64(b2.dx_pair.as_ptr().add(7) as *const __m128i),
            _mm_loadl_epi64(b3.dx_pair.as_ptr().add(7) as *const __m128i),
        ));
        _mm_storeu_ps(dst.add(4), _mm_mul_ps(_mm_mul_ps(v_128, dx23), _mm_cvtepi32_ps(s4567)));
    }
}}

pub fn quantize_pair_block_q8_1(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) -> (f32, f32) {
    let n = x0.len();
    assert!(n == x1.len(), "pair quantize: chunk lengths differ ({} vs {})", n, x1.len());
    assert!(n <= 32, "pair quantize: chunk longer than one K-block ({n})");
    if n == 0 {
        return (0.0, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n == 32 && has_avx512f() && has_avx512vl() && has_avx512bw() {
            // SAFETY: Dispatch verified AVX-512F/VL/BW and `n == 32 == x0.len() == x1.len()`.
            return unsafe { quantize_pair_block_q8_1_avx512(x0, x1, out) };
        }
        if n == 32 && has_avx2() && has_fma() {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            return unsafe { quantize_pair_block_q8_1_avx2(x0, x1, out) };
        }
    }
    quantize_pair_block_q8_1_scalar(x0, x1, out)
}

#[inline]
pub fn quantize_pair_block_q8_1_no_corr(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) {
    let n = x0.len();
    assert!(n == x1.len(), "pair quantize: chunk lengths differ ({} vs {})", n, x1.len());
    assert!(n <= 32, "pair quantize: chunk longer than one K-block ({n})");
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n == 32 && has_avx512f() && has_avx512vl() && has_avx512bw() {
            // SAFETY: AVX-512F/VL/BW checked above and `x0.len() == x1.len() == 32`.
            unsafe { quantize_pair_block_q8_1_no_corr_avx512(x0, x1, out) };
            return;
        }
        if n == 32 && has_avx2() && has_fma() {
            // SAFETY: AVX2+FMA checked above and `x0.len() == x1.len() == 32`.
            unsafe { quantize_pair_block_q8_1_no_corr_avx2(x0, x1, out) };
            return;
        }
    }
    let _ = quantize_pair_block_q8_1_scalar(x0, x1, out);
}

/// Horizontal maximum of all 16 lanes of `v`.
///
/// # Safety
///
/// Caller guarantees `avx512f` and `avx2` support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn hmax512_ps_avx512f(v: __m512) -> f32 {
    // SAFETY: Caller guarantees AVX-512F/AVX2 support for all vector intrinsics.
    unsafe {
    let lo256 = _mm512_castps512_ps256(v);
    let hi256 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v)));
    let m256 = _mm256_max_ps(lo256, hi256);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps::<1>(m256));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
    _mm_cvtss_f32(m32)
}}

/// Horizontal sum of two `__m512i` `i32x16` accumulators into a scalar `i32`.
///
/// # Safety
///
/// Caller guarantees `avx512f` and `avx2` support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum512_pair_epi32_avx512f(a: __m512i, b: __m512i) -> i32 {
    // SAFETY: Caller guarantees AVX-512F/AVX2 support for all vector intrinsics.
    unsafe {
    let sum512 = _mm512_add_epi32(a, b);
    let sum256 = _mm256_add_epi32(
        _mm512_castsi512_si256(sum512),
        _mm512_extracti64x4_epi64::<1>(sum512),
    );
    let sum128 = _mm_add_epi32(
        _mm256_castsi256_si128(sum256),
        _mm256_extracti128_si256::<1>(sum256),
    );
    let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
    let sum32 = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
    _mm_cvtsi128_si32(sum32)
}}

/// Quantizes a pair of 32-element ZMM register vectors into `BlockQ8_1Pair` and optional correlation terms.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_pair_vecs_q8_1_avx512<const NEED_CORR: bool>(
    vx0_0: __m512,
    vx0_1: __m512,
    vx1_0: __m512,
    vx1_1: __m512,
    out: &mut BlockQ8_1Pair,
) -> (f32, f32) {
    // SAFETY: Upheld by caller (`avx512f,avx512vl,avx512bw` enabled and `out` is valid mutable storage).
    unsafe {
    let max_v0 = _mm512_max_ps(_mm512_abs_ps(vx0_0), _mm512_abs_ps(vx0_1));
    let amax0 = hmax512_ps_avx512f(max_v0);
    let max_v1 = _mm512_max_ps(_mm512_abs_ps(vx1_0), _mm512_abs_ps(vx1_1));
    let amax1 = hmax512_ps_avx512f(max_v1);

    let d0 = amax0 / 127.0;
    let d1 = amax1 / 127.0;
    let id0 = if amax0 == 0.0 { 0.0 } else { 127.0 / amax0 };
    let id1 = if amax1 == 0.0 { 0.0 } else { 127.0 / amax1 };

    let id0_vec = _mm512_set1_ps(id0);
    let id1_vec = _mm512_set1_ps(id1);

    let q0_0_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(vx0_0, id0_vec));
    let q0_1_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(vx0_1, id0_vec));
    let q1_0_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(vx1_0, id1_vec));
    let q1_1_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(vx1_1, id1_vec));

    let q0_0_i8 = _mm512_cvtepi32_epi8(q0_0_i32);
    let q0_1_i8 = _mm512_cvtepi32_epi8(q0_1_i32);
    let q1_0_i8 = _mm512_cvtepi32_epi8(q1_0_i32);
    let q1_1_i8 = _mm512_cvtepi32_epi8(q1_1_i32);

    let dst = out.qs_pair.as_mut_ptr() as *mut __m128i;
    _mm_storeu_si128(dst, q0_0_i8);
    _mm_storeu_si128(dst.add(1), q0_1_i8);
    _mm_storeu_si128(dst.add(2), q1_0_i8);
    _mm_storeu_si128(dst.add(3), q1_1_i8);

    _mm512_store_ps(
        out.dx_pair.as_mut_ptr(),
        _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d0), _mm512_set1_ps(d1)),
    );

    if NEED_CORR {
        let s0 = hsum512_pair_epi32_avx512f(q0_0_i32, q0_1_i32) as f32;
        let s1 = hsum512_pair_epi32_avx512f(q1_0_i32, q1_1_i32) as f32;
        (128.0 * d0 * s0, 128.0 * d1 * s1)
    } else {
        (0.0, 0.0)
    }
}}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller MUST have `avx512f,avx512vl,avx512bw` enabled and `x0_ptr`/`x1_ptr` cover 32 floats.
unsafe fn quantize_pair_block_q8_1_avx512_inline<const NEED_CORR: bool>(
    x0_ptr: *const f32,
    x1_ptr: *const f32,
    out: &mut BlockQ8_1Pair,
) -> (f32, f32) {
    // SAFETY: Caller guarantees 32-float validity and AVX-512F/VL/BW availability.
    unsafe {
        quantize_pair_vecs_q8_1_avx512::<NEED_CORR>(
            _mm512_loadu_ps(x0_ptr),
            _mm512_loadu_ps(x0_ptr.add(16)),
            _mm512_loadu_ps(x1_ptr),
            _mm512_loadu_ps(x1_ptr.add(16)),
            out,
        )
    }
}

/// Quantizes a 32-element pair (`x0`, `x1`) into `out` and returns `(sum0, sum1)` (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VL, and AVX-512BW target features are enabled, and both
/// `x0` and `x1` have at least 32 elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
pub unsafe fn quantize_pair_block_q8_1_avx512(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) -> (f32, f32) {
    // SAFETY: Caller guarantees `x0.len() >= 32` and `x1.len() >= 32` and AVX-512F/VL/BW.
    unsafe { quantize_pair_block_q8_1_avx512_inline::<true>(x0.as_ptr(), x1.as_ptr(), out) }
}

/// Quantizes a 32-element pair (`x0`, `x1`) into `out` without computing correlation sums (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW and `x0.len() >= 32 && x1.len() >= 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
unsafe fn quantize_pair_block_q8_1_no_corr_avx512(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) {
    // SAFETY: Caller guarantees `x0.len() >= 32` and `x1.len() >= 32` and AVX-512F/VL/BW.
    unsafe {
        let _ = quantize_pair_block_q8_1_avx512_inline::<false>(x0.as_ptr(), x1.as_ptr(), out);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller MUST have `avx2,fma` enabled and `x0_ptr`/`x1_ptr` cover 32 floats.
unsafe fn quantize_pair_block_q8_1_avx2_inline<const NEED_CORR: bool>(
    x0_ptr: *const f32,
    x1_ptr: *const f32,
    out: &mut BlockQ8_1Pair,
) -> (f32, f32) {
    // SAFETY: Caller guarantees 32-float validity and AVX2+FMA availability.
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let (q01_a, q23_a, d0) = q8_1_quantize_block_avx2_inline(x0_ptr, sign_mask);
        let (q01_b, q23_b, d1) = q8_1_quantize_block_avx2_inline(x1_ptr, sign_mask);

        let dst = out.qs_pair.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(dst, q01_a);
        _mm_storeu_si128(dst.add(1), q23_a);
        _mm_storeu_si128(dst.add(2), q01_b);
        _mm_storeu_si128(dst.add(3), q23_b);

        let dx_ptr = out.dx_pair.as_mut_ptr();
        _mm256_storeu_ps(dx_ptr, _mm256_set1_ps(d0));
        _mm256_storeu_ps(dx_ptr.add(8), _mm256_set1_ps(d1));

        if !NEED_CORR {
            return (0.0, 0.0);
        }

        let ones16 = _mm256_set1_epi16(1);
        let wa = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(q01_a), ones16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(q23_a), ones16),
        );
        let s4a = _mm_add_epi32(_mm256_castsi256_si128(wa), _mm256_extracti128_si256(wa, 1));
        let s2a = _mm_add_epi32(s4a, _mm_shuffle_epi32(s4a, 0x4E));
        let s0 = _mm_cvtsi128_si32(_mm_add_epi32(s2a, _mm_shuffle_epi32(s2a, 0xB1))) as f32;

        let wb = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(q01_b), ones16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(q23_b), ones16),
        );
        let s4b = _mm_add_epi32(_mm256_castsi256_si128(wb), _mm256_extracti128_si256(wb, 1));
        let s2b = _mm_add_epi32(s4b, _mm_shuffle_epi32(s4b, 0x4E));
        let s1 = _mm_cvtsi128_si32(_mm_add_epi32(s2b, _mm_shuffle_epi32(s2b, 0xB1))) as f32;

        (128.0 * d0 * s0, 128.0 * d1 * s1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: quantizer. Input slice is exactly 32 floats per block (checked by the enclosing safe wrapper); writes exactly one 40-byte/48-byte BlockQ8_1(-Pair) record into caller storage; AVX2 pinned by dispatch chain above.
unsafe fn quantize_pair_block_q8_1_avx2(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) -> (f32, f32) {
    // SAFETY: Caller guarantees `x0.len() >= 32` and `x1.len() >= 32` and AVX2+FMA.
    unsafe { quantize_pair_block_q8_1_avx2_inline::<true>(x0.as_ptr(), x1.as_ptr(), out) }
}

/// Quantizes a 32-element pair (`x0`, `x1`) into `out` without computing correlation sums (AVX2).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA and `x0.len() >= 32 && x1.len() >= 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_pair_block_q8_1_no_corr_avx2(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) {
    // SAFETY: Caller guarantees `x0.len() >= 32` and `x1.len() >= 32` and AVX2+FMA.
    unsafe {
        let _ = quantize_pair_block_q8_1_avx2_inline::<false>(x0.as_ptr(), x1.as_ptr(), out);
    }
}

/// Quantizes a range `[p_start..p_end)` of row pairs from `x_base` into `BlockQ8_1Pair` tiles (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW and valid disjoint `x_base`/`out_base`/optional `corr_ptr` buffers sized for `p_end`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
unsafe fn quantize_pairs_chunk_avx512<const NEED_CORR: bool>(
    x_base: *const f32,
    cols: usize,
    n_blocks_per_row: usize,
    out_base: *mut BlockQ8_1Pair,
    mut corr_ptr: Option<*mut f32>,
    p_start: usize,
    p_end: usize,
) {
    // SAFETY: Caller guarantees `x_base`, `out_base`, optional `corr_ptr` cover `p_start..p_end` with `cols = n_blocks_per_row * 32` and AVX-512F/VL/BW.
    unsafe {
        for p in p_start..p_end {
            let r_lo = 2 * p;
            let x0_ptr = x_base.add(r_lo * cols);
            let x1_ptr = x_base.add((r_lo + 1) * cols);
            let row_out = out_base.add(p * n_blocks_per_row);
            let mut corr0 = 0.0f32;
            let mut corr1 = 0.0f32;
            for b in 0..n_blocks_per_row {
                let (c0, c1) = quantize_pair_block_q8_1_avx512_inline::<NEED_CORR>(
                    x0_ptr.add(b * 32),
                    x1_ptr.add(b * 32),
                    &mut *row_out.add(b),
                );
                if NEED_CORR {
                    corr0 += c0;
                    corr1 += c1;
                }
            }
            if NEED_CORR {
                if let Some(cp) = corr_ptr.as_mut() {
                    *(*cp).add(r_lo) = corr0;
                    *(*cp).add(r_lo + 1) = corr1;
                }
            }
        }
    }
}

/// Quantizes a range `[p_start..p_end)` of row pairs from `x_base` into `BlockQ8_1Pair` tiles (AVX2).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA and valid disjoint `x_base`/`out_base`/optional `corr_ptr` buffers sized for `p_end`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_pairs_chunk_avx2<const NEED_CORR: bool>(
    x_base: *const f32,
    cols: usize,
    n_blocks_per_row: usize,
    out_base: *mut BlockQ8_1Pair,
    mut corr_ptr: Option<*mut f32>,
    p_start: usize,
    p_end: usize,
) {
    // SAFETY: Caller guarantees `x_base`, `out_base`, optional `corr_ptr` cover `p_start..p_end` with `cols = n_blocks_per_row * 32` and AVX2+FMA.
    unsafe {
        for p in p_start..p_end {
            let r_lo = 2 * p;
            let x0_ptr = x_base.add(r_lo * cols);
            let x1_ptr = x_base.add((r_lo + 1) * cols);
            let row_out = out_base.add(p * n_blocks_per_row);
            let mut corr0 = 0.0f32;
            let mut corr1 = 0.0f32;
            for b in 0..n_blocks_per_row {
                let (c0, c1) = quantize_pair_block_q8_1_avx2_inline::<NEED_CORR>(
                    x0_ptr.add(b * 32),
                    x1_ptr.add(b * 32),
                    &mut *row_out.add(b),
                );
                if NEED_CORR {
                    corr0 += c0;
                    corr1 += c1;
                }
            }
            if NEED_CORR {
                if let Some(cp) = corr_ptr.as_mut() {
                    *(*cp).add(r_lo) = corr0;
                    *(*cp).add(r_lo + 1) = corr1;
                }
            }
        }
    }
}

/// Quantizes `n_blocks_per_row` blocks for a single row pair (`x0_ptr`, `x1_ptr`) into `out_row` (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW, `x0_ptr`/`x1_ptr` cover `n_blocks_per_row * 32` floats, `out_row` covers `n_blocks_per_row` blocks, and `bc_pair_ptr` is valid when `HAS_BCORR`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
pub(super) unsafe fn quantize_pair_row_blocks_avx512<const COMPUTE_CORR: bool, const ACCUM_CORR: bool, const HAS_BCORR: bool>(
    x0_ptr: *const f32,
    x1_ptr: *const f32,
    out_row: *mut BlockQ8_1Pair,
    bc_pair_ptr: *mut f32,
    n_blocks_per_row: usize,
) -> (f32, f32) {
    // SAFETY: Caller guarantees `x0_ptr`/`x1_ptr` cover `n_blocks_per_row * 32` floats, `out_row` covers `n_blocks_per_row` blocks, `bc_pair_ptr` valid if `HAS_BCORR`, and AVX-512F/VL/BW.
    unsafe {
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        for b in 0..n_blocks_per_row {
            let (c0, c1) = quantize_pair_block_q8_1_avx512_inline::<COMPUTE_CORR>(
                x0_ptr.add(b * 32),
                x1_ptr.add(b * 32),
                &mut *out_row.add(b),
            );
            if HAS_BCORR {
                let bc_dst = bc_pair_ptr.add(b * 8);
                *bc_dst = c0;
                *bc_dst.add(1) = c1;
            }
            if ACCUM_CORR {
                corr0 += c0;
                corr1 += c1;
            }
        }
        (corr0, corr1)
    }
}

/// Quantizes `n_blocks_per_row` blocks for a single row pair (`x0_ptr`, `x1_ptr`) into `out_row` (AVX2).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `x0_ptr`/`x1_ptr` cover `n_blocks_per_row * 32` floats, `out_row` covers `n_blocks_per_row` blocks, and `bc_pair_ptr` is valid when `HAS_BCORR`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_pair_row_blocks_avx2<const COMPUTE_CORR: bool, const ACCUM_CORR: bool, const HAS_BCORR: bool>(
    x0_ptr: *const f32,
    x1_ptr: *const f32,
    out_row: *mut BlockQ8_1Pair,
    bc_pair_ptr: *mut f32,
    n_blocks_per_row: usize,
) -> (f32, f32) {
    // SAFETY: Caller guarantees `x0_ptr`/`x1_ptr` cover `n_blocks_per_row * 32` floats, `out_row` covers `n_blocks_per_row` blocks, `bc_pair_ptr` valid if `HAS_BCORR`, and AVX2+FMA.
    unsafe {
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        for b in 0..n_blocks_per_row {
            let (c0, c1) = quantize_pair_block_q8_1_avx2_inline::<COMPUTE_CORR>(
                x0_ptr.add(b * 32),
                x1_ptr.add(b * 32),
                &mut *out_row.add(b),
            );
            if HAS_BCORR {
                let bc_dst = bc_pair_ptr.add(b * 8);
                *bc_dst = c0;
                *bc_dst.add(1) = c1;
            }
            if ACCUM_CORR {
                corr0 += c0;
                corr1 += c1;
            }
        }
        (corr0, corr1)
    }
}

/// Scalar pair chunk quantization -- identical math to
/// [`quantize_row_q8_1_scalar`] (`d = amax / 127`, round-half-even), zero-padded
/// past `chunk_len`.
pub fn quantize_pair_block_q8_1_scalar(x0: &[f32], x1: &[f32], out: &mut BlockQ8_1Pair) -> (f32, f32) {
    let mut qs = [0i8; 32];
    let mut corr_a = 0.0f32;
    let mut corr_b = 0.0f32;
    for (is_row_a, chunk) in [(true, x0), (false, x1)] {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut isum = 0i32;
        for i in 0..chunk.len() {
            let v = (chunk[i] * id).round();
            qs[i] = v.clamp(-128.0, 127.0) as i8;
            isum += qs[i] as i32;
        }
        if is_row_a {
            out.dx_pair[0..8].copy_from_slice(&[d; 8]);
            out.qs_pair[0..32].copy_from_slice(&qs);
            corr_a = 128.0 * d * (isum as f32);
        } else {
            out.dx_pair[8..16].copy_from_slice(&[d; 8]);
            out.qs_pair[32..64].copy_from_slice(&qs);
            corr_b = 128.0 * d * (isum as f32);
        }
        qs.fill(0);
    }
    (corr_a, corr_b)
}

/// Quantizes `[rows, cols]` FP32 activations into `rows / 2` pair rows of
/// `(cols / 32)` aligned [`BlockQ8_1Pair`]s (token pair 2j/2j+1 per pair row,
/// K-block-inner). Requires an even row count -- dispatch conditions that hold
/// only for whole 8-token groups, so degenerate callers keep the token-major
/// [`quantize_matrix_q8_1`] path.
pub fn quantize_matrix_q8_1_pairs(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1Pair],
    num_threads: usize,
) -> Result<(), GeruError> {
    if cols == 0 || cols % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "quantize_matrix_q8_1_pairs requires non-zero cols % 32 == 0 (got cols={cols})"
        )));
    }
    let rows = x.len() / cols;
    if rows % 2 != 0 {
        return Err(GeruError::Custom(format!(
            "quantize_matrix_q8_1_pairs requires an even row count (got rows={rows})"
        )));
    }
    let n_blocks_per_row = cols / 32;
    let pairs = rows / 2;
    let needed = pairs
        .checked_mul(n_blocks_per_row)
        .ok_or_else(|| GeruError::Custom("quantize_matrix_q8_1_pairs buffer size overflow".into()))?;
    if out.len() < needed {
        return Err(GeruError::Custom(format!(
            "quantize_matrix_q8_1_pairs: pair buffer too small (have {}, need {needed})",
            out.len()
        )));
    }

    if pairs <= 1 {
        quantize_pairs_range(x, cols, out, 0..pairs);
        return Ok(());
    }

    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let chunk_pairs = pairs.div_ceil(num_threads);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let out_base = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let x_base = x.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f() && has_avx512vl() && has_avx512bw();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma();

    // Threads own whole pairs (rows 2p / 2p+1 quantized together), so every
    // pair row is single-writer before the barrier (same protocol as
    // `quantize_matrix_q8_1`).
    for t in 0..num_threads {
        let p_start = t * chunk_pairs;
        let p_end = (p_start + chunk_pairs).min(pairs);
        if p_start >= pairs {
            break;
        }
        tasks[task_count] = Some(move || {
            let po = out_base as *mut BlockQ8_1Pair;
            #[cfg(target_arch = "x86_64")]
            {
                let xb = x_base as *const f32;
                if use_avx512 {
                    // SAFETY: AVX-512F/VL/BW checked outside worker loop; `p_start..p_end` disjoint and within validated `x`/`out` bounds.
                    unsafe {
                        quantize_pairs_chunk_avx512::<false>(xb, cols, n_blocks_per_row, po, None, p_start, p_end);
                    }
                    return;
                }
                if use_avx2 {
                    // SAFETY: AVX2+FMA checked outside worker loop; `p_start..p_end` disjoint and within validated `x`/`out` bounds.
                    unsafe {
                        quantize_pairs_chunk_avx2::<false>(xb, cols, n_blocks_per_row, po, None, p_start, p_end);
                    }
                    return;
                }
            }
            for p in p_start..p_end {
                let r_lo = 2 * p;
                let x0_base = r_lo * cols;
                let x1_base = (r_lo + 1) * cols;
                for b in 0..n_blocks_per_row {
                    // SAFETY: `p_start..p_end` owns disjoint `out` blocks.
                    let row_out = unsafe { &mut *po.add(p * n_blocks_per_row + b) };
                    let _ = quantize_pair_block_q8_1_scalar(
                        &x[x0_base + b * 32..x0_base + b * 32 + 32],
                        &x[x1_base + b * 32..x1_base + b * 32 + 32],
                        row_out,
                    );
                }
            }
        });
        task_count += 1;
    }

    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])
}

/// Zero-padded pair quantizer for arbitrary (odd / non-8-multiple) token
/// counts: quantizes `rows` real activation
/// rows into pair rows exactly like [`quantize_matrix_q8_1_pairs`], then
/// zero-fills the remaining pair rows up to
/// `padded_rows = rows.div_ceil(8) * 8` so the MR=4/NR=8 ZMM ukernel can run
/// every feed -- including odd-sized real-world ones -- at its full-group cost.
///
/// The returned `padded_rows` is the token count the buffer covers; callers
/// pass it as the GEMM `seq_len` and keep their REAL row count for output
/// sizing (the pair tile skips stores for `token >= real_len`).
///
/// Exactness argument: pairs are independent (each pair row carries both
/// tokens' own scales), a padded pair row is all-zero in `qs` and `dx`, and
/// `dpbusd(zero, 0x80, zero) = 0` -- so the ukernel's scale-chain produces
/// exact `+0.0` contributions for padded tokens, never read downstream.
pub fn quantize_matrix_q8_1_pairs_padded(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1Pair],
    num_threads: usize,
) -> Result<usize, GeruError> {
    quantize_matrix_q8_1_pairs_padded_with_corr(x, cols, out, None, num_threads)
}

/// Fused pair quantization + optional per-token zero-point correction (`128.0 * dx * sum(x_q)`)
/// using dynamic work-stealing down to `TOKEN_PARALLEL_MIN_ROWS`.
pub fn quantize_matrix_q8_1_pairs_padded_with_corr(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1Pair],
    mut corr_out: Option<&mut [f32]>,
    num_threads: usize,
) -> Result<usize, GeruError> {
    if cols == 0 || cols % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "quantize_matrix_q8_1_pairs_padded requires non-zero cols % 32 == 0 (got cols={cols})"
        )));
    }
    let rows = x.len() / cols;
    let padded_rows = rows.div_ceil(8).checked_mul(8).ok_or_else(|| {
        GeruError::Custom("quantize_matrix_q8_1_pairs_padded row count overflow".into())
    })?;
    let n_blocks_per_row = cols / 32;
    let padded_pairs = padded_rows / 2;
    let needed = padded_pairs
        .checked_mul(n_blocks_per_row)
        .ok_or_else(|| GeruError::Custom("quantize_matrix_q8_1_pairs_padded size overflow".into()))?;
    if out.len() < needed {
        return Err(GeruError::Custom(format!(
            "quantize_matrix_q8_1_pairs_padded: pair buffer too small (have {}, need {needed})",
            out.len()
        )));
    }
    if let Some(ref c) = corr_out {
        if c.len() < padded_rows {
            return Err(GeruError::Custom(format!(
                "quantize_matrix_q8_1_pairs_padded_with_corr: corr buffer too small (have {}, need {padded_rows})",
                c.len()
            )));
        }
    }

    // 1. Full real pairs (both tokens exist) -- dynamic work-stealing down to
    //    `TOKEN_PARALLEL_MIN_ROWS` so `32t` (`full_pairs == 16`) scales across all workers.
    let full_pairs = rows / 2;
    if full_pairs > 0 {
        let workers = if num_threads <= 1 || rows < TOKEN_PARALLEL_MIN_ROWS {
            1
        } else {
            global_thread_pool()
                .effective_worker_count(num_threads)
                .min(MAX_STACK_TASKS)
                .min(full_pairs)
        };
        let chunk_isa = PairQuantChunkIsa::detect();
        if workers <= 1 {
            quantize_pairs_range_with_corr_isa(
                x,
                cols,
                out,
                corr_out.as_deref_mut(),
                0..full_pairs,
                chunk_isa,
            );
        } else {
            let pairs_chunk = if full_pairs >= 64 {
                8
            } else if full_pairs >= 16 {
                2
            } else {
                1
            };
            let next_pair = AtomicUsize::new(0);
            let out_base = out.as_mut_ptr() as usize;
            let (corr_base, has_corr) = match corr_out.as_mut() {
                Some(c) => (c.as_mut_ptr() as usize, true),
                None => (0usize, false),
            };
            let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
            for slot in tasks.iter_mut().take(workers) {
                let next_pair_ref = &next_pair;
                *slot = Some(move || {
                    let po = out_base as *mut BlockQ8_1Pair;
                    let co = corr_base as *mut f32;
                    loop {
                        let p_start = next_pair_ref.fetch_add(pairs_chunk, Ordering::Relaxed);
                        if p_start >= full_pairs {
                            break;
                        }
                        let p_end = (p_start + pairs_chunk).min(full_pairs);
                        let count = p_end - p_start;
                        let x_sub = &x[p_start * 2 * cols..p_end * 2 * cols];
                        // SAFETY: disjoint pair ranges `[p_start..p_end)` per atomic fetch_add.
                        unsafe {
                            let pair_slice = std::slice::from_raw_parts_mut(
                                po.add(p_start * n_blocks_per_row),
                                count * n_blocks_per_row,
                            );
                            let corr_slice = if has_corr {
                                Some(std::slice::from_raw_parts_mut(co.add(p_start * 2), count * 2))
                            } else {
                                None
                            };
                            quantize_pairs_range_with_corr_isa(
                                x_sub,
                                cols,
                                pair_slice,
                                corr_slice,
                                0..count,
                                chunk_isa,
                            );
                        }
                    }
                });
            }
            global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
        }
    }

    // 2. Partial pair (odd real rows): token (rows-1) is real, token `rows`
    //    is a zero row. The zero token quantizes to `qs = 0, d = 0` -- an
    //    exact identity block.
    if rows % 2 == 1 {
        let zeros = [0.0f32; 32];
        let r0 = (rows - 1) * cols;
        if let Some(ref mut c) = corr_out {
            let mut corr0 = 0.0f32;
            for b in 0..n_blocks_per_row {
                let (c0, _) = quantize_pair_block_q8_1(
                    &x[r0 + b * 32..r0 + b * 32 + 32],
                    &zeros,
                    &mut out[full_pairs * n_blocks_per_row + b],
                );
                corr0 += c0;
            }
            c[rows - 1] = corr0;
        } else {
            for b in 0..n_blocks_per_row {
                quantize_pair_block_q8_1_no_corr(
                    &x[r0 + b * 32..r0 + b * 32 + 32],
                    &zeros,
                    &mut out[full_pairs * n_blocks_per_row + b],
                );
            }
        }
    }

    // 3. Zero-fill the padding pairs (rows -> padded_rows).
    let real_pair_blocks = (rows + 1) / 2 * n_blocks_per_row;
    for blk in &mut out[real_pair_blocks..needed] {
        *blk = BlockQ8_1Pair::default();
    }
    if let Some(ref mut c) = corr_out {
        c[rows..padded_rows].fill(0.0);
    }

    Ok(padded_rows)
}

/// Worker body of [`quantize_matrix_q8_1_pairs`]: quantizes pair rows
/// `[pair_lo..pair_hi)` -- the row slices stay 32-multiple-aligned because
/// `cols % 32 == 0`.
fn quantize_pairs_range(x: &[f32], cols: usize, out: &mut [BlockQ8_1Pair], pair_range: std::ops::Range<usize>) {
    quantize_pairs_range_with_corr(x, cols, out, None, pair_range);
}

#[derive(Clone, Copy)]
enum PairQuantChunkIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

impl PairQuantChunkIsa {
    #[inline]
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512f() && has_avx512vl() && has_avx512bw() {
                Self::Avx512
            } else if has_avx2() && has_fma() {
                Self::Avx2
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::Scalar
        }
    }
}

fn quantize_pairs_range_with_corr(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1Pair],
    corr_out: Option<&mut [f32]>,
    pair_range: std::ops::Range<usize>,
) {
    quantize_pairs_range_with_corr_isa(x, cols, out, corr_out, pair_range, PairQuantChunkIsa::detect());
}

fn quantize_pairs_range_with_corr_isa(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1Pair],
    mut corr_out: Option<&mut [f32]>,
    pair_range: std::ops::Range<usize>,
    isa: PairQuantChunkIsa,
) {
    let n_blocks_per_row = cols / 32;
    let chunk = n_blocks_per_row;
    let p_start = pair_range.start;
    let p_end = pair_range.end;
    if p_start >= p_end {
        return;
    }
    assert!(x.len() >= p_end * 2 * cols);
    assert!(out.len() >= p_end * chunk);
    #[cfg(target_arch = "x86_64")]
    match isa {
        PairQuantChunkIsa::Avx512 => {
            if let Some(ref mut corr) = corr_out {
                assert!(corr.len() >= p_end * 2);
                // SAFETY: Bounds asserted above; AVX-512F/VL/BW checked by `PairQuantChunkIsa::detect`.
                unsafe {
                    quantize_pairs_chunk_avx512::<true>(
                        x.as_ptr(), cols, n_blocks_per_row, out.as_mut_ptr(),
                        Some(corr.as_mut_ptr()), p_start, p_end,
                    );
                }
            } else {
                // SAFETY: Bounds asserted above; AVX-512F/VL/BW checked by `PairQuantChunkIsa::detect`.
                unsafe {
                    quantize_pairs_chunk_avx512::<false>(
                        x.as_ptr(), cols, n_blocks_per_row, out.as_mut_ptr(),
                        None, p_start, p_end,
                    );
                }
            }
            return;
        }
        PairQuantChunkIsa::Avx2 => {
            if let Some(ref mut corr) = corr_out {
                assert!(corr.len() >= p_end * 2);
                // SAFETY: Bounds asserted above; AVX2+FMA checked by `PairQuantChunkIsa::detect`.
                unsafe {
                    quantize_pairs_chunk_avx2::<true>(
                        x.as_ptr(), cols, n_blocks_per_row, out.as_mut_ptr(),
                        Some(corr.as_mut_ptr()), p_start, p_end,
                    );
                }
            } else {
                // SAFETY: Bounds asserted above; AVX2+FMA checked by `PairQuantChunkIsa::detect`.
                unsafe {
                    quantize_pairs_chunk_avx2::<false>(
                        x.as_ptr(), cols, n_blocks_per_row, out.as_mut_ptr(),
                        None, p_start, p_end,
                    );
                }
            }
            return;
        }
        PairQuantChunkIsa::Scalar => {}
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;
    if let Some(ref mut corr) = corr_out {
        for p in pair_range {
            let r_lo = 2 * p;
            let x0 = &x[r_lo * cols..(r_lo + 1) * cols];
            let x1 = &x[(r_lo + 1) * cols..(r_lo + 2) * cols];
            let mut corr0 = 0.0f32;
            let mut corr1 = 0.0f32;
            for b in 0..n_blocks_per_row {
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &x0[b * 32..b * 32 + 32],
                    &x1[b * 32..b * 32 + 32],
                    &mut out[p * chunk + b],
                );
                corr0 += c0;
                corr1 += c1;
            }
            corr[r_lo] = corr0;
            corr[r_lo + 1] = corr1;
        }
    } else {
        for p in pair_range {
            let r_lo = 2 * p;
            let x0 = &x[r_lo * cols..(r_lo + 1) * cols];
            let x1 = &x[(r_lo + 1) * cols..(r_lo + 2) * cols];
            for b in 0..n_blocks_per_row {
                let _ = quantize_pair_block_q8_1_scalar(
                    &x0[b * 32..b * 32 + 32],
                    &x1[b * 32..b * 32 + 32],
                    &mut out[p * chunk + b],
                );
            }
        }
    }
}

/// Shared per-32-float Q8_1 block quantization core (AVX2 sequence).
///
/// Returns `(q01, q23, d)` -- the two 16-byte i8 pack-halves and the block
/// scale -- using the EXACT instruction sequence of `quantize_row_q8_1_avx2` so
/// the pair quantizer is bit-identical to the token-major quantizer. The
/// block-sum `s` epilogue stays with the callers that need it.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller MUST have `avx2,fma` enabled and `p` must cover 32 readable floats.
unsafe fn q8_1_quantize_block_avx2_inline(p: *const f32, sign_mask: __m256) -> (__m128i, __m128i, f32) { unsafe {
    let v0 = _mm256_loadu_ps(p);
    let v1 = _mm256_loadu_ps(p.add(8));
    let v2 = _mm256_loadu_ps(p.add(16));
    let v3 = _mm256_loadu_ps(p.add(24));

    let a0 = _mm256_andnot_ps(sign_mask, v0);
    let a1 = _mm256_andnot_ps(sign_mask, v1);
    let a2 = _mm256_andnot_ps(sign_mask, v2);
    let a3 = _mm256_andnot_ps(sign_mask, v3);

    let max01 = _mm256_max_ps(a0, a1);
    let max23 = _mm256_max_ps(a2, a3);
    let max_all = _mm256_max_ps(max01, max23);

    let lo = _mm256_castps256_ps128(max_all);
    let hi = _mm256_extractf128_ps(max_all, 1);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_shuffle_ps(m64, m64, 1);
    let amax = _mm_cvtss_f32(_mm_max_ss(m64, shuf2));

    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let vid = _mm256_set1_ps(id);

    let r0 = _mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r1 = _mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r2 = _mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r3 = _mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    let i0 = _mm256_cvtps_epi32(r0);
    let i1 = _mm256_cvtps_epi32(r1);
    let i2 = _mm256_cvtps_epi32(r2);
    let i3 = _mm256_cvtps_epi32(r3);

    let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

    let q01 = _mm_packs_epi16(p0, p1);
    let q23 = _mm_packs_epi16(p2, p3);
    (q01, q23, d)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available and p points to at least 32 readable f32 elements.
unsafe fn q8_1_quantize_block_avx2(p: *const f32, sign_mask: __m256) -> (__m128i, __m128i, f32) {
    // SAFETY: Caller guarantees `p` covers 32 floats and AVX2+FMA enabled.
    unsafe { q8_1_quantize_block_avx2_inline(p, sign_mask) }
}

pub fn quantize_matrix_q8_1(
    x: &[f32],
    cols: usize,
    out: &mut [BlockQ8_1],
    num_threads: usize,
) -> Result<(), GeruError> {
    if cols == 0 {
        return Err(GeruError::Custom(
            "quantize_matrix_q8_1: cols must be non-zero".to_string(),
        ));
    }
    let rows = x.len() / cols;
    let n_blocks_per_row = cols.div_ceil(32);
    let needed_out = rows
        .checked_mul(n_blocks_per_row)
        .ok_or_else(|| GeruError::Custom("quantize_matrix_q8_1: output size overflow".to_string()))?;
    if out.len() < needed_out {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed_out as u64],
            actual: vec![out.len() as u64],
            context: "quantize_matrix_q8_1 out buffer too small".to_string(),
        });
    }
    if rows <= 1 {
        for r in 0..rows {
            let row_x = &x[r * cols..(r + 1) * cols];
            let row_out = &mut out[r * n_blocks_per_row..(r + 1) * n_blocks_per_row];
            quantize_row_q8_1(row_x, row_out);
        }
        return Ok(());
    }

    // There is deliberately NO separate num_threads == 1 fast path anymore. With
    // one requested worker the partitioner below creates a single chunk and
    // `execute_batch_scoped` executes it inline on the caller thread -- the
    // exact same blocked iteration as the multi-threaded path (the caller is
    // intentionally never pinned). The old divergent serial loop was
    // implicated in the 6.89x 1-thread vs 4-thread `qkv` anomaly.

    // Partition into exactly as many chunks as the pool can concurrently execute --
    // never fewer than one, never more than pool.size() (avoids tail wave imbalance on
    // machines where num_threads > pool workers).
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);

    let chunk_size = rows.div_ceil(num_threads);
    // Stack-backed task array (was `Vec::with_capacity(num_threads)`,
    // one heap allocation per call site, 2+ uses per layer per pass).
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let out_ptr = out.as_mut_ptr() as usize;

    for t in 0..num_threads {
        let r_start = t * chunk_size;
        let r_end = (r_start + chunk_size).min(rows);
        if r_start >= rows {
            break;
        }
        tasks[task_count] = Some(move || {
            let ptr = out_ptr as *mut BlockQ8_1;
            for r in r_start..r_end {
                let row_x = &x[r * cols..(r + 1) * cols];
                // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                let row_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        ptr.add(r * n_blocks_per_row),
                        n_blocks_per_row,
                    )
                };
                quantize_row_q8_1(row_x, row_out);
            }
        });
        task_count += 1;
    }

    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])
}
