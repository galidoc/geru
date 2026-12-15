// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Eight-token AVX-512 VNNI ZMM microkernels for Q8_0, RowQ8, and BlockQ8.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::quant::f16_to_f32;

#[cfg(target_arch = "x86_64")]
use super::gemm_q8_4t::{pf_hint_to_mode};
#[cfg(target_arch = "x86_64")]
use super::isa::{hsum512_pair_f32};
use super::quant_blocks::{BLOCKQ8_SCALES_STEP_BYTES, ROWQ8_PANEL_LANE_STEP_BYTES};
use super::quant_q8_1::{BlockQ8_1Pair};

/// TRUE 512-bit ZMM VNNI microkernel: MR = 4 weight rows x NR = 8 activation
/// tokens = 4 pre-paired [`BlockQ8_1Pair`] activation rows (see the pair struct
/// docs for the compact 128-byte layout).
///
/// Per K-block per 8-token group this cuts the vector-instruction count
/// versus two consecutive `4r_4t_vnni_raw` calls by:
/// * 50% of L1D weight loads: each of the 4 weight rows is fetched from L1D
///   once per block as `_mm512_broadcast_i64x4(_mm256_loadu_si256(...))`
///   (the load is strictly the 32-byte `qs` of THIS block, never an
///   out-of-bounds 64-byte load crossing the 34-byte BlockQ8_0 stride;
///   `vbroadcasti64x4` performs the 256->512 duplication inside the Load-Unit
///   writeback path on Zen 4 -- ZERO port-5 shuffle uops and NO
///   `_mm512_inserti64x4` stitching),
/// * the 4 f16 row scales are packed into one XMM,
///   `_mm_cvtph_ps`'d once and split with `_mm_permute_ps` +
///   `_mm512_broadcastss_ps` (register-only, no spills),
/// * 16 `dpbusd` lanes serve 8 tokens with 4 rows using ONE aligned 512-bit
///   `qs_pair` load + ONE aligned `dx_pair` load per pair row, with the
///   `-128 * s` XOR-bias correction applied per pair-half per block via the
///   recomputed neg-corr initial accumulator (linearity proof in the struct
///   doc),
/// * one `cvtepi32_ps` + one `vfmadd231ps` F32 accumulation ZMM per
///   (row, pair) -- 16 F32 ZMM accumulators total.
///
/// The `4r_4t` kernel reduces each token's whole-block i32 dot in XMM and
/// converts once; this kernel keeps lane-exact per-quad i32 dots and converts
/// per lane -- same exact data, one extra f32 multiply rounding per quad-lane,
/// i.e. results agree within a few ULPs of the `4r_4t` kernel
/// (verified bitwise-identical on most inputs; the equivalence test reports
/// the measured max deviation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
// SAFETY: GEMV ukernel. Same contract as `gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw`.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_impl<const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid raw weight pointers for `cols` Q8_0 elements.
    unsafe {
    let n_blocks = cols / 32;

    // 16 F32 ZMM accumulators: c[r][k] = (dot(row r, pair k) accumulated over
    // ALL K-blocks + 128 * sigma-correction), lanes 0..7 = token 2(pair base+k),
    // lanes 8..15 = token 2(pair base+k) + 1.
    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();

    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let v_zero = _mm512_setzero_si512();
    // Two byte constants: 0x80 XORs the raw i8 weight bytes into an UNSIGNED
    // view (w_u8 = w_i8 + 128) for dpbusd's `a` (unsigned) operand; the NEGATIVE
    // of that post-add correction is derived per pair from the activations with
    // the same 0x80 pattern (dpbusd(zero, 0x80, x) = 128 * sum(quad of x)).
    let v80 = _mm512_set1_epi8(0x80u8 as i8);

    for b in 0..n_blocks {
        let b_offset = b * 34;

        if PF_MODE == 1 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_MODE == 2 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }

        // Pair-activation stream prefetch: 4 K-blocks ahead (4 * 128 B) on each
        // of the 4 pair-row slices (same streaming role the 4r_4t body's
        // token-activation prefetch plays).
        _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        // Pack the 4 rows' F16 scales into ONE XMM and keep it in registers for
        // the whole block (no stack spill).
        let s0 = (w0_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s1 = (w1_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s2 = (w2_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s3 = (w3_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let packed = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48);
        let dw_xmm = _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64));

        let dw0 = _mm512_broadcastss_ps(dw_xmm);
        let dw1 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0x55));
        let dw2 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xAA));
        let dw3 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xFF));

        // Load-port 256->512 weight broadcast (vbroadcasti64x4 zmm, m256):
        // both 256-bit halves of the ZMM hold the SAME K-block's 32 weight
        // bytes -- one weight scale broadcast per row, ONE xor per row.
        let w0_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w1_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w2_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w3_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w3_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );

        {
            let bp0 = xp0.get_unchecked(b);
            let bp1 = xp1.get_unchecked(b);
            let bp2 = xp2.get_unchecked(b);
            let bp3 = xp3.get_unchecked(b);

            // ONE benign aligned 512-bit load per field per pair (0 shuffles, 0 split lines).
            let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
            let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
            let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
            let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

            let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
            let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
            let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
            let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

            // Recomputed neg-corr initial accumulators:
            // dpbusd(zero, 0x80_bytes_unsigned, x_signed) = 128 * per-quad x
            // sums; negating yields `nc_pair = -128 * quadsum`
            // lanes. Each nc serves ALL FOUR weight rows of this block, so the
            // two extra ALU ops amortize over 4 dpbusd quads. dpbusd saturates
            // only at i32 overflow; |quadsum * 128| <= 4 * 128 * 127 * 128 < 2^24,
            // |dot| <= 65024 per lane -- no saturation is reachable.
            let nc0 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x0_qs));
            let nc1 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x1_qs));
            let nc2 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x2_qs));
            let nc3 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x3_qs));

            // Row 0 (tokens = pair 0..3, lanes 0..7 / 8..15 per pair):
            c00 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w0_u8, x0_qs)),
                _mm512_mul_ps(dw0, dx0),
                c00,
            );
            c01 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w0_u8, x1_qs)),
                _mm512_mul_ps(dw0, dx1),
                c01,
            );
            c02 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w0_u8, x2_qs)),
                _mm512_mul_ps(dw0, dx2),
                c02,
            );
            c03 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w0_u8, x3_qs)),
                _mm512_mul_ps(dw0, dx3),
                c03,
            );

            // Row 1
            c10 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w1_u8, x0_qs)),
                _mm512_mul_ps(dw1, dx0),
                c10,
            );
            c11 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w1_u8, x1_qs)),
                _mm512_mul_ps(dw1, dx1),
                c11,
            );
            c12 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w1_u8, x2_qs)),
                _mm512_mul_ps(dw1, dx2),
                c12,
            );
            c13 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w1_u8, x3_qs)),
                _mm512_mul_ps(dw1, dx3),
                c13,
            );

            // Row 2
            c20 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w2_u8, x0_qs)),
                _mm512_mul_ps(dw2, dx0),
                c20,
            );
            c21 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w2_u8, x1_qs)),
                _mm512_mul_ps(dw2, dx1),
                c21,
            );
            c22 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w2_u8, x2_qs)),
                _mm512_mul_ps(dw2, dx2),
                c22,
            );
            c23 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w2_u8, x3_qs)),
                _mm512_mul_ps(dw2, dx3),
                c23,
            );

            // Row 3
            c30 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w3_u8, x0_qs)),
                _mm512_mul_ps(dw3, dx0),
                c30,
            );
            c31 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w3_u8, x1_qs)),
                _mm512_mul_ps(dw3, dx1),
                c31,
            );
            c32 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w3_u8, x2_qs)),
                _mm512_mul_ps(dw3, dx2),
                c32,
            );
            c33 = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w3_u8, x3_qs)),
                _mm512_mul_ps(dw3, dx3),
                c33,
            );
        }
    }

    // Final horizontal reduction: per accumulator the lower 256-bit half is
    // token 2(pair base + k) and the upper half token 2(pair base + k) + 1 --
    // each half's dpbusd chain consumed exactly that token's 32 ints per block
    // (its own `nc` half), so each half IS one token's full corrected value.
    // hsum512_pair_f32 never crosses the halves; the -128 * s corrections of BOTH
    // halves were folded lane-wise into the accumulators (see struct doc).
    let (r00, r01) = hsum512_pair_f32(c00);
    let (r02, r03) = hsum512_pair_f32(c01);
    let (r04, r05) = hsum512_pair_f32(c02);
    let (r06, r07) = hsum512_pair_f32(c03);

    let (r10, r11) = hsum512_pair_f32(c10);
    let (r12, r13) = hsum512_pair_f32(c11);
    let (r14, r15) = hsum512_pair_f32(c12);
    let (r16, r17) = hsum512_pair_f32(c13);

    let (r20, r21) = hsum512_pair_f32(c20);
    let (r22, r23) = hsum512_pair_f32(c21);
    let (r24, r25) = hsum512_pair_f32(c22);
    let (r26, r27) = hsum512_pair_f32(c23);

    let (r30, r31) = hsum512_pair_f32(c30);
    let (r32, r33) = hsum512_pair_f32(c31);
    let (r34, r35) = hsum512_pair_f32(c32);
    let (r36, r37) = hsum512_pair_f32(c33);

    [
        [r00, r01, r02, r03, r04, r05, r06, r07],
        [r10, r11, r12, r13, r14, r15, r16, r17],
        [r20, r21, r22, r23, r24, r25, r26, r27],
        [r30, r31, r32, r33, r34, r35, r36, r37],
    ]
}}

/// AVX-512 VNNI 4-row x 8-token `Q8_0` x `BlockQ8_1Pair` microkernel (`s`-layout).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `w0_ptr..w3_ptr` each point to valid `Q8_0` row bytes covering `cols` elements,
/// and `xp0..xp3` each contain at least `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Upheld by `gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw` safety contract.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_impl::<1>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
        2 => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_impl::<2>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
        _ => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_impl::<0>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
// SAFETY: GEMV ukernel. Same contract as `gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast`.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast_impl<const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Upheld by `gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast` safety contract.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();

    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let v_zero = _mm512_setzero_si512();
    let v80 = _mm512_set1_epi8(0x80u8 as i8);

    for b in 0..n_blocks {
        let b_offset = b * 34;

        if PF_MODE == 1 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_MODE == 2 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }

        _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        let s0 = (w0_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s1 = (w1_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s2 = (w2_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let s3 = (w3_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let packed = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48);
        let dw_xmm = _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64));

        let dw0 = _mm512_broadcastss_ps(dw_xmm);
        let dw1 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0x55));
        let dw2 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xAA));
        let dw3 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xFF));

        let w0_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w1_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w2_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );
        let w3_u8 = _mm512_xor_si512(
            _mm512_broadcast_i64x4(_mm256_loadu_si256(w3_ptr.add(b_offset + 2) as *const __m256i)),
            v80,
        );

        {
            let bp0 = xp0.get_unchecked(b);
            let bp1 = xp1.get_unchecked(b);
            let bp2 = xp2.get_unchecked(b);
            let bp3 = xp3.get_unchecked(b);

            let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
            let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
            let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
            let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

            let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
            let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
            let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
            let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

            let nc0 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x0_qs));
            let nc1 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x1_qs));
            let nc2 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x2_qs));
            let nc3 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x3_qs));

            c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w0_u8, x0_qs)), _mm512_mul_ps(dw0, dx0), c00);
            c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w0_u8, x1_qs)), _mm512_mul_ps(dw0, dx1), c01);
            c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w0_u8, x2_qs)), _mm512_mul_ps(dw0, dx2), c02);
            c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w0_u8, x3_qs)), _mm512_mul_ps(dw0, dx3), c03);

            c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w1_u8, x0_qs)), _mm512_mul_ps(dw1, dx0), c10);
            c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w1_u8, x1_qs)), _mm512_mul_ps(dw1, dx1), c11);
            c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w1_u8, x2_qs)), _mm512_mul_ps(dw1, dx2), c12);
            c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w1_u8, x3_qs)), _mm512_mul_ps(dw1, dx3), c13);

            c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w2_u8, x0_qs)), _mm512_mul_ps(dw2, dx0), c20);
            c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w2_u8, x1_qs)), _mm512_mul_ps(dw2, dx1), c21);
            c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w2_u8, x2_qs)), _mm512_mul_ps(dw2, dx2), c22);
            c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w2_u8, x3_qs)), _mm512_mul_ps(dw2, dx3), c23);

            c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, w3_u8, x0_qs)), _mm512_mul_ps(dw3, dx0), c30);
            c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, w3_u8, x1_qs)), _mm512_mul_ps(dw3, dx1), c31);
            c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc2, w3_u8, x2_qs)), _mm512_mul_ps(dw3, dx2), c32);
            c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc3, w3_u8, x3_qs)), _mm512_mul_ps(dw3, dx3), c33);
        }
    }

    let (r00, r01) = hsum512_pair_f32(c00);
    let (r02, r03) = hsum512_pair_f32(c01);
    let (r04, r05) = hsum512_pair_f32(c02);
    let (r06, r07) = hsum512_pair_f32(c03);

    let (r10, r11) = hsum512_pair_f32(c10);
    let (r12, r13) = hsum512_pair_f32(c11);
    let (r14, r15) = hsum512_pair_f32(c12);
    let (r16, r17) = hsum512_pair_f32(c13);

    let (r20, r21) = hsum512_pair_f32(c20);
    let (r22, r23) = hsum512_pair_f32(c21);
    let (r24, r25) = hsum512_pair_f32(c22);
    let (r26, r27) = hsum512_pair_f32(c23);

    let (r30, r31) = hsum512_pair_f32(c30);
    let (r32, r33) = hsum512_pair_f32(c31);
    let (r34, r35) = hsum512_pair_f32(c32);
    let (r36, r37) = hsum512_pair_f32(c33);

    [
        [r00, r01, r02, r03, r04, r05, r06, r07],
        [r10, r11, r12, r13, r14, r15, r16, r17],
        [r20, r21, r22, r23, r24, r25, r26, r27],
        [r30, r31, r32, r33, r34, r35, r36, r37],
    ]
}}

/// Broadcast-layout twin of [`gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw`]
/// for pair buffers quantized with `s_layout == false` (all 16 `dx_pair` lanes
/// are plain `d` broadcasts). The legacy
/// ukernel's per-block fma multiplier is the zero-cost full-vector dx
/// load -- `_mm512_permutexvar_ps` lane re-selection bought
/// nothing in the legacy path (~4 uops/block) -- while the
/// s-hoist variant above keeps serving s-layout buffers (rowq8/rowq4 lanes and
/// the fused-SwiGLU writer). Callers must pair the variant with the buffer's
/// quantized layout (see `compute_gemm_tile_pairs`' legacy dispatch arm).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `w0_ptr..w3_ptr` each point to valid `Q8_0` row bytes covering `cols` elements,
/// and `xp0..xp3` each contain at least `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid raw weight pointers for `cols` Q8_0 elements.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast_impl::<1>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
        2 => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast_impl::<2>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
        _ => gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast_impl::<0>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, xp0, xp1, xp2, xp3, cols),
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: GEMM ukernel pass helper. Same contract as `gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast`.
unsafe fn gateup_4r_8t_pass_vnni512_raw_bcast<const PF_G: u8, const PF_U: u8>(
    wg0_ptr: *const u8,
    wg1_ptr: *const u8,
    wg2_ptr: *const u8,
    wg3_ptr: *const u8,
    wu0_ptr: *const u8,
    wu1_ptr: *const u8,
    wu2_ptr: *const u8,
    wu3_ptr: *const u8,
    xpa: &[BlockQ8_1Pair],
    xpb: &[BlockQ8_1Pair],
    n_blocks: usize,
    out_g: &mut [[f32; 8]; 4],
    out_u: &mut [[f32; 8]; 4],
    col_off: usize,
) {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid gate/up raw weight pointers for `n_blocks * 32` Q8_0 elements.
    unsafe {
    let v_zero = _mm512_setzero_si512();
    let v80 = _mm512_set1_epi8(0x80u8 as i8);

    let mut cg00 = _mm512_setzero_ps();
    let mut cg01 = _mm512_setzero_ps();
    let mut cg10 = _mm512_setzero_ps();
    let mut cg11 = _mm512_setzero_ps();
    let mut cg20 = _mm512_setzero_ps();
    let mut cg21 = _mm512_setzero_ps();
    let mut cg30 = _mm512_setzero_ps();
    let mut cg31 = _mm512_setzero_ps();

    let mut cu00 = _mm512_setzero_ps();
    let mut cu01 = _mm512_setzero_ps();
    let mut cu10 = _mm512_setzero_ps();
    let mut cu11 = _mm512_setzero_ps();
    let mut cu20 = _mm512_setzero_ps();
    let mut cu21 = _mm512_setzero_ps();
    let mut cu30 = _mm512_setzero_ps();
    let mut cu31 = _mm512_setzero_ps();

    for b in 0..n_blocks {
        let b_offset = b * 34;

        if PF_G == 1 {
            for &wp in &[wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_G == 2 {
            for &wp in &[wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }
        if PF_U == 1 {
            for &wp in &[wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_U == 2 {
            for &wp in &[wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }

        _mm_prefetch((xpa.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xpb.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        let bp0 = xpa.get_unchecked(b);
        let bp1 = xpb.get_unchecked(b);

        let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
        let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
        let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
        let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());

        let nc0 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x0_qs));
        let nc1 = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x1_qs));

        {
            let sg0 = (wg0_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let sg1 = (wg1_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let sg2 = (wg2_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let sg3 = (wg3_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let packed_g = sg0 | (sg1 << 16) | (sg2 << 32) | (sg3 << 48);
            let dwg_xmm = _mm_cvtph_ps(_mm_cvtsi64_si128(packed_g as i64));

            let dwg0 = _mm512_broadcastss_ps(dwg_xmm);
            let dwg1 = _mm512_broadcastss_ps(_mm_permute_ps(dwg_xmm, 0x55));
            let dwg2 = _mm512_broadcastss_ps(_mm_permute_ps(dwg_xmm, 0xAA));
            let dwg3 = _mm512_broadcastss_ps(_mm_permute_ps(dwg_xmm, 0xFF));

            let wg0_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wg0_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wg1_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wg1_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wg2_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wg2_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wg3_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wg3_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );

            cg00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wg0_u8, x0_qs)), _mm512_mul_ps(dwg0, dx0), cg00);
            cg01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wg0_u8, x1_qs)), _mm512_mul_ps(dwg0, dx1), cg01);
            cg10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wg1_u8, x0_qs)), _mm512_mul_ps(dwg1, dx0), cg10);
            cg11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wg1_u8, x1_qs)), _mm512_mul_ps(dwg1, dx1), cg11);
            cg20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wg2_u8, x0_qs)), _mm512_mul_ps(dwg2, dx0), cg20);
            cg21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wg2_u8, x1_qs)), _mm512_mul_ps(dwg2, dx1), cg21);
            cg30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wg3_u8, x0_qs)), _mm512_mul_ps(dwg3, dx0), cg30);
            cg31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wg3_u8, x1_qs)), _mm512_mul_ps(dwg3, dx1), cg31);
        }

        {
            let su0 = (wu0_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let su1 = (wu1_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let su2 = (wu2_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let su3 = (wu3_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
            let packed_u = su0 | (su1 << 16) | (su2 << 32) | (su3 << 48);
            let dwu_xmm = _mm_cvtph_ps(_mm_cvtsi64_si128(packed_u as i64));

            let dwu0 = _mm512_broadcastss_ps(dwu_xmm);
            let dwu1 = _mm512_broadcastss_ps(_mm_permute_ps(dwu_xmm, 0x55));
            let dwu2 = _mm512_broadcastss_ps(_mm_permute_ps(dwu_xmm, 0xAA));
            let dwu3 = _mm512_broadcastss_ps(_mm_permute_ps(dwu_xmm, 0xFF));

            let wu0_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wu0_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wu1_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wu1_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wu2_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wu2_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );
            let wu3_u8 = _mm512_xor_si512(
                _mm512_broadcast_i64x4(_mm256_loadu_si256(wu3_ptr.add(b_offset + 2) as *const __m256i)),
                v80,
            );

            cu00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wu0_u8, x0_qs)), _mm512_mul_ps(dwu0, dx0), cu00);
            cu01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wu0_u8, x1_qs)), _mm512_mul_ps(dwu0, dx1), cu01);
            cu10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wu1_u8, x0_qs)), _mm512_mul_ps(dwu1, dx0), cu10);
            cu11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wu1_u8, x1_qs)), _mm512_mul_ps(dwu1, dx1), cu11);
            cu20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wu2_u8, x0_qs)), _mm512_mul_ps(dwu2, dx0), cu20);
            cu21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wu2_u8, x1_qs)), _mm512_mul_ps(dwu2, dx1), cu21);
            cu30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc0, wu3_u8, x0_qs)), _mm512_mul_ps(dwu3, dx0), cu30);
            cu31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nc1, wu3_u8, x1_qs)), _mm512_mul_ps(dwu3, dx1), cu31);
        }
    }

    let (rg00, rg01) = hsum512_pair_f32(cg00);
    let (rg02, rg03) = hsum512_pair_f32(cg01);
    let (rg10, rg11) = hsum512_pair_f32(cg10);
    let (rg12, rg13) = hsum512_pair_f32(cg11);
    let (rg20, rg21) = hsum512_pair_f32(cg20);
    let (rg22, rg23) = hsum512_pair_f32(cg21);
    let (rg30, rg31) = hsum512_pair_f32(cg30);
    let (rg32, rg33) = hsum512_pair_f32(cg31);

    let (ru00, ru01) = hsum512_pair_f32(cu00);
    let (ru02, ru03) = hsum512_pair_f32(cu01);
    let (ru10, ru11) = hsum512_pair_f32(cu10);
    let (ru12, ru13) = hsum512_pair_f32(cu11);
    let (ru20, ru21) = hsum512_pair_f32(cu20);
    let (ru22, ru23) = hsum512_pair_f32(cu21);
    let (ru30, ru31) = hsum512_pair_f32(cu30);
    let (ru32, ru33) = hsum512_pair_f32(cu31);

    out_g[0][col_off..col_off + 4].copy_from_slice(&[rg00, rg01, rg02, rg03]);
    out_g[1][col_off..col_off + 4].copy_from_slice(&[rg10, rg11, rg12, rg13]);
    out_g[2][col_off..col_off + 4].copy_from_slice(&[rg20, rg21, rg22, rg23]);
    out_g[3][col_off..col_off + 4].copy_from_slice(&[rg30, rg31, rg32, rg33]);

    out_u[0][col_off..col_off + 4].copy_from_slice(&[ru00, ru01, ru02, ru03]);
    out_u[1][col_off..col_off + 4].copy_from_slice(&[ru10, ru11, ru12, ru13]);
    out_u[2][col_off..col_off + 4].copy_from_slice(&[ru20, ru21, ru22, ru23]);
    out_u[3][col_off..col_off + 4].copy_from_slice(&[ru30, ru31, ru32, ru33]);
}}

/// Fused `W_gate` + `W_up` 4-row x 8-token AVX-512 VNNI ukernel
/// for broadcast-layout `BlockQ8_1Pair` activations.
///
/// Evaluates 4 rows of `W_gate` and 4 rows of `W_up` across 8 tokens (`xp0..xp3`)
/// in two register-fit passes (`xp0..xp1` then `xp2..xp3`), each holding 16 ZMM
/// accumulators (`8` gate + `8` up) so zero ZMM registers spill to the stack.
///
/// Compared to calling [`gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast`] twice:
/// - Cuts activation loads (`x_qs` and `dx`) by **50%** (`xp0..xp3` loaded once total).
/// - Cuts zero-point `nc` VNNI instructions (`_mm512_dpbusd_epi32(v_zero, v80, x_qs)`
///   + `_mm512_sub_epi32`) by **50%** (`nc0..nc3` computed once total).
/// - Keeps all 4 rows of `W_gate` (10.6 KB) + 4 rows of `W_up` (10.6 KB) = 21.2 KB
///   resident in the 32 KB Zen 4 L1D cache across Pass A and Pass B, while avoiding
///   a second 320 KB `x_pairs_chunk` pass across `groups_per_chunk`.
/// - Executes the exact same instruction sequence in the exact same `b = 0..n_blocks`
///   order per `(row, pair)` accumulator, guaranteeing **100% bit-for-bit identical**
///   floating-point outputs.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `wg0_ptr..wg3_ptr` and `wu0_ptr..wu3_ptr` each point to valid `Q8_0` row bytes
/// covering `cols` elements, and `xp0..xp3` each contain at least `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast(
    wg0_ptr: *const u8,
    wg1_ptr: *const u8,
    wg2_ptr: *const u8,
    wg3_ptr: *const u8,
    wu0_ptr: *const u8,
    wu1_ptr: *const u8,
    wu2_ptr: *const u8,
    wu3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
    pf_hint_gate: i32,
    pf_hint_up: i32,
) -> ([[f32; 8]; 4], [[f32; 8]; 4]) {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid gate/up raw weight pointers for `cols` Q8_0 elements.
    unsafe {
    let n_blocks = cols / 32;
    let mut out_g = [[0.0f32; 8]; 4];
    let mut out_u = [[0.0f32; 8]; 4];

    match (pf_hint_to_mode(pf_hint_gate), pf_hint_to_mode(pf_hint_up)) {
        (1, 1) => gateup_4r_8t_pass_vnni512_raw_bcast::<1, 1>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (2, 2) => gateup_4r_8t_pass_vnni512_raw_bcast::<2, 2>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (1, 0) => gateup_4r_8t_pass_vnni512_raw_bcast::<1, 0>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (0, 1) => gateup_4r_8t_pass_vnni512_raw_bcast::<0, 1>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (2, 0) => gateup_4r_8t_pass_vnni512_raw_bcast::<2, 0>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (0, 2) => gateup_4r_8t_pass_vnni512_raw_bcast::<0, 2>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (1, 2) => gateup_4r_8t_pass_vnni512_raw_bcast::<1, 2>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        (2, 1) => gateup_4r_8t_pass_vnni512_raw_bcast::<2, 1>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
        _ => gateup_4r_8t_pass_vnni512_raw_bcast::<0, 0>(wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0),
    }
    // wg0..wg3 and wu0..wu3 are already warm in 32 KB L1D from pass 0.
    gateup_4r_8t_pass_vnni512_raw_bcast::<0, 0>(
        wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr, xp2, xp3, n_blocks, &mut out_g, &mut out_u, 4,
    );

    (out_g, out_u)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Same contract as `gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast`, with pre-dispatched `(PF_G, PF_U)`.
pub(super) unsafe fn gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast_mode<const PF_G: u8, const PF_U: u8>(
    wg0_ptr: *const u8,
    wg1_ptr: *const u8,
    wg2_ptr: *const u8,
    wg3_ptr: *const u8,
    wu0_ptr: *const u8,
    wu1_ptr: *const u8,
    wu2_ptr: *const u8,
    wu3_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cols: usize,
) -> ([[f32; 8]; 4], [[f32; 8]; 4]) {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid gate/up raw weight pointers for `cols` Q8_0 elements.
    unsafe {
    let n_blocks = cols / 32;
    let mut out_g = [[0.0f32; 8]; 4];
    let mut out_u = [[0.0f32; 8]; 4];
    gateup_4r_8t_pass_vnni512_raw_bcast::<PF_G, PF_U>(
        wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr,
        xp0, xp1, n_blocks, &mut out_g, &mut out_u, 0,
    );
    gateup_4r_8t_pass_vnni512_raw_bcast::<0, 0>(
        wg0_ptr, wg1_ptr, wg2_ptr, wg3_ptr, wu0_ptr, wu1_ptr, wu2_ptr, wu3_ptr,
        xp2, xp3, n_blocks, &mut out_g, &mut out_u, 4,
    );
    (out_g, out_u)
}}

/// compute tile for weight-row remainders (`out_dim % 4 != 0`, unreachable in
/// the production geometries which gate on `out_dim % 4 == 0`). Same math as
/// `vec_dot_q8_0_q8_1_scalar` into f32 (hence tolerance, not bitwise, vs the
/// vector kernels).
pub(super) fn vec_dot_q8_0_q8_1_pair_scalar_row(
    w_row: &[u8],
    x_pair: &[BlockQ8_1Pair],
    cols: usize,
    tok: usize, // 0 -> token 2j (lower half), 1 -> token 2j+1 (upper half)
) -> f32 {
    let n_blocks = cols / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let b_bytes = &w_row[b * 34..(b + 1) * 34];
        let d_w = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let blk = &x_pair[b];
        let d_x = blk.dx_pair[tok * 8];
        let (qs_lo, qs_hi) = (0, 32);
        let mut sum = 0i64;
        for k in 0..32 {
            let w = w_row[b * 34 + 2 + k] as i8;
            let x = if tok == 0 { blk.qs_pair[qs_lo + k] } else { blk.qs_pair[qs_hi + k] };
            sum += (w as i32 as i64) * (x as i32 as i64);
        }
        acc += (sum as f32) * d_w * d_x;
    }
    acc
}

/// Scalar pair-row dot over ROWQ8 bytes (row remainders of the rowq8 pair
/// driver; unreachable in the production `out_dim % 4 == 0` geometries).
/// Same math as `vec_dot_q8_0_q8_1_pair_scalar_row`: the integer dot is exact
/// (i64), the fp path multiplies the row requant scale `dr` ONCE per block
/// meta-product.
pub(super) fn vec_dot_q8_0_rowq8_pair_scalar_row(
    w_row: &[u8],
    dr: f32,
    x_pair: &[BlockQ8_1Pair],
    cols: usize,
    tok: usize,
) -> f32 {
    let n_blocks = cols / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &x_pair[b];
        let d_x = blk.dx_pair[tok * 8];
        let (qs_lo, qs_hi) = (0, 32);
        let mut sum = 0i64;
        for k in 0..32 {
            // u8+128 byte -> q' = byte - 128 (the exact requant integer).
            let w = w_row[b * 34 + 2 + k] as u32 as i32 - 128;
            let x = if tok == 0 { blk.qs_pair[qs_lo + k] } else { blk.qs_pair[qs_hi + k] };
            sum += (w as i64) * (x as i32 as i64);
        }
        acc += (sum as f32) * dr * d_x;
    }
    acc
}

/// ROWQ8 variant of the pair ukernel: same geometry (MR = 4 rows x NR = 8
/// tokens). The weight bytes arrive ALREADY in the u8+128 view the legacy path
/// produced per block with one `xor`, and the per-row requant scale `dr` is
/// row-constant.
///
/// **Zero-point hoist**: the per-block u8+128 bias
/// cancellation (`nc = -128 * quadsum`: 4x `vdpbusd` + 4x `vpsubd` per 4-row
/// tile per K-block) is GONE from the main loop. The raw `dpbusd(zero,
/// w_u8, x)` lanes hold `(w*x + 128*Sx_partial)`; the K-accumulated fp value
/// per accumulator half is
///   `true_dot + 128 * sum_b (s_b * d_b)`
/// where `s_b = sum(qs)` rides in `dx_pair[1]` / `dx_pair[9]` and `d_b =
/// dx_pair[0] / [8]`. The per-pair correction is accumulated ONCE per call in
/// a weight-load-free scalar preamble and subtracted in the epilogue BEFORE
/// the row requant scale (identical across all 4 rows -- that is the hoist
/// win). Exactness of the bias arithmetic: `dpbusd` lane values stay
/// `|.| <= 4*255*128 = 130_560 < 2^24`, so `cvtepi32_ps` is exact and the
/// algebra is fully linear; the K-span correction cancels in fp32, which
/// differs from the legacy per-block integer cancellation ONLY by fp32
/// reassociation (few ULPs; guarded by the cosine parity test).
///
/// Per K-block per 4-row tile the op economy drops to
/// `16 dpbusd + 4 vpermps + 16 cvt + 16 fma` (fp chain 48 -> 32 ops/block,
/// int chain 20 -> 16), and the per-block f16 weight-scale scatter
/// (`_mm_cvtph_ps` + permutes) is hoisted out of the loop entirely.
///
/// # Relation to the legacy kernel
/// Integer lane values are bit-identical to the legacy pair kernel run on
/// requantized-to-u8+128 bytes (u8+128 byte == XOR 0x80 view of the requant
/// q'). The fp accumulators differ only by reassociation (per-block `dw_b * dx`
/// -> per-K `dx`, row scale once at the end), i.e. results match the
/// legacy kernel ON REQUANTIZED DATA within a few ULPs, and match the ORIGINAL
/// Q8_0 data within the requant error bound (dr/2 elementwise -- asserted in
/// the committed accuracy tests).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
// SAFETY: GEMV ukernel. Same contract as `gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw`.
unsafe fn gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_impl<const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    row_scales: &[f32],
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    corr: &[f32; 8],
    cols: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw` safety contract.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();

    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let v_zero = _mm512_setzero_si512();
for b in 0..n_blocks {
        let b_offset = b * 34;

        if PF_MODE == 1 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_MODE == 2 {
            for &wp in &[w0_ptr, w1_ptr, w2_ptr, w3_ptr] {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }

        _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        // Weight load in the u8+128 view the bytes already hold: NO xor, NO
        // per-block f16 scale scatter.
        let w0_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i));
        let w1_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i));
        let w2_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i));
        let w3_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(w3_ptr.add(b_offset + 2) as *const __m256i));

        {
            let bp0 = xp0.get_unchecked(b);
            let bp1 = xp1.get_unchecked(b);
            let bp2 = xp2.get_unchecked(b);
            let bp3 = xp3.get_unchecked(b);

            let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
            let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
            let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
            let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

            let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
            let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
            let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
            let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

            // Raw u8+128 accumulate (zero-point bias kept, hoisted to the
            // epilogue): dpbusd(zero, w_u8, x) = w*x + 128*Sx_partial lanes.
            c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x0_qs)), dx0, c00);
            c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x1_qs)), dx1, c01);
            c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x2_qs)), dx2, c02);
            c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x3_qs)), dx3, c03);

            c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x0_qs)), dx0, c10);
            c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x1_qs)), dx1, c11);
            c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x2_qs)), dx2, c12);
            c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x3_qs)), dx3, c13);

            c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x0_qs)), dx0, c20);
            c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x1_qs)), dx1, c21);
            c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x2_qs)), dx2, c22);
            c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x3_qs)), dx3, c23);

            c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x0_qs)), dx0, c30);
            c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x1_qs)), dx1, c31);
            c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x2_qs)), dx2, c32);
            c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x3_qs)), dx3, c33);
        }
    }

    let (r00, r01) = hsum512_pair_f32(c00);
    let (r02, r03) = hsum512_pair_f32(c01);
    let (r04, r05) = hsum512_pair_f32(c02);
    let (r06, r07) = hsum512_pair_f32(c03);

    let (r10, r11) = hsum512_pair_f32(c10);
    let (r12, r13) = hsum512_pair_f32(c11);
    let (r14, r15) = hsum512_pair_f32(c12);
    let (r16, r17) = hsum512_pair_f32(c13);

    let (r20, r21) = hsum512_pair_f32(c20);
    let (r22, r23) = hsum512_pair_f32(c21);
    let (r24, r25) = hsum512_pair_f32(c22);
    let (r26, r27) = hsum512_pair_f32(c23);

    let (r30, r31) = hsum512_pair_f32(c30);
    let (r32, r33) = hsum512_pair_f32(c31);
    let (r34, r35) = hsum512_pair_f32(c32);
    let (r36, r37) = hsum512_pair_f32(c33);

    [
        [(r00 - corr[0]) * row_scales[0], (r01 - corr[1]) * row_scales[0], (r02 - corr[2]) * row_scales[0], (r03 - corr[3]) * row_scales[0], (r04 - corr[4]) * row_scales[0], (r05 - corr[5]) * row_scales[0], (r06 - corr[6]) * row_scales[0], (r07 - corr[7]) * row_scales[0]],
        [(r10 - corr[0]) * row_scales[1], (r11 - corr[1]) * row_scales[1], (r12 - corr[2]) * row_scales[1], (r13 - corr[3]) * row_scales[1], (r14 - corr[4]) * row_scales[1], (r15 - corr[5]) * row_scales[1], (r16 - corr[6]) * row_scales[1], (r17 - corr[7]) * row_scales[1]],
        [(r20 - corr[0]) * row_scales[2], (r21 - corr[1]) * row_scales[2], (r22 - corr[2]) * row_scales[2], (r23 - corr[3]) * row_scales[2], (r24 - corr[4]) * row_scales[2], (r25 - corr[5]) * row_scales[2], (r26 - corr[6]) * row_scales[2], (r27 - corr[7]) * row_scales[2]],
        [(r30 - corr[0]) * row_scales[3], (r31 - corr[1]) * row_scales[3], (r32 - corr[2]) * row_scales[3], (r33 - corr[3]) * row_scales[3], (r34 - corr[4]) * row_scales[3], (r35 - corr[5]) * row_scales[3], (r36 - corr[6]) * row_scales[3], (r37 - corr[7]) * row_scales[3]],
    ]
}}

/// AVX-512 VNNI 4-row x 8-token `Rowq8` raw-pointer microkernel.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `w0_ptr..w3_ptr` each point to valid `cols` bytes of `Rowq8` weights, `row_scales`
/// has at least 4 elements, and `xp0..xp3` each contain at least `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    row_scales: &[f32],
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    corr: &[f32; 8],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C, valid raw Q8_0 row pointers, and `row_scales.len() >= 4`.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_impl::<1>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols),
        2 => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_impl::<2>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols),
        _ => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_impl::<0>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols),
    }
}}

/// Panel variant of the U8128 rowq8 microkernel:
/// identical math to [`gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw`], but the
/// four weight-record streams are gathered from ONE per-tetrad contiguous
/// panel region (see `Rowq8PairWeights::tetrad_panel`) instead of four
/// row-strided pointers. Per block step the four lane loads read
/// `panel[b*128 + lane*32]` -- the four lanes of block `b` lie within
/// 128 consecutive bytes (two 64-byte cache lines), so the record reads walk one sequential
/// cache-line run per block instead of four strided rows (the data-side
/// counterpart of activation-pair locality). The load shape is
/// unchanged (`_mm512_broadcast_i64x4(_mm256_loadu_si256)` over the same 32
/// q bytes per lane), and every loaded byte is a verbatim relocation of the
/// row-major record, so the result is BIT-IDENTICAL to the 4-pointer
/// kernel (committed parity test asserts equal bit patterns).
///
/// `panel_ptr` must point at THIS tetrad's `n_blocks * 128`-byte region
/// (`Rowq8PairWeights::row 4t..4t+4`); `row_scales` stays
/// `[4 rows]` of the tetrad; `block_offset` = whole-block K-slice start
/// (0 for the single-call path; the KBLOCK path passes `k_off / 34`).
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C, `panel_ptr` readable for `(block_offset + cols/32) * 128` bytes, and `row_scales.len() >= 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
unsafe fn gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel_impl<const PF_MODE: u8>(
    panel_ptr: *const u8,
    row_scales: &[f32],
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    corr: &[f32; 8],
    cols: usize,
    block_offset: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel` contract; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();

    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let v_zero = _mm512_setzero_si512();
    // Single-block K-loop matching `gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw`'s 29-ZMM schedule
    // (16 accumulators + 1 v_zero + 4 w + 4 x + 4 dx <= 32 ZMMs): prevents LLVM's pre-RA scheduler
    // from hoisting next-block loads across current-block FMAs and spilling ZMM accumulators,
    // while preserving 100% bit-identical per-accumulator FMA order (b = 0..n_blocks).
    for b in 0..n_blocks {
        let panel_block = panel_ptr.wrapping_add((b + block_offset) * ROWQ8_PANEL_LANE_STEP_BYTES);

        if PF_MODE != 0 {
            let pf = panel_block.wrapping_add(4 * ROWQ8_PANEL_LANE_STEP_BYTES) as *const i8;
            if PF_MODE == 2 {
                _mm_prefetch(pf, _MM_HINT_NTA);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
            } else {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
            }
        }

        _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        let w0_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block as *const __m256i));
        let w1_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(32) as *const __m256i));
        let w2_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(64) as *const __m256i));
        let w3_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(96) as *const __m256i));

        let bp0 = xp0.get_unchecked(b);
        let bp1 = xp1.get_unchecked(b);
        let bp2 = xp2.get_unchecked(b);
        let bp3 = xp3.get_unchecked(b);

        let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
        let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
        let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
        let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

        let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
        let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
        let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
        let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

        c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x0_qs)), dx0, c00);
        c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x1_qs)), dx1, c01);
        c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x2_qs)), dx2, c02);
        c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x3_qs)), dx3, c03);

        c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x0_qs)), dx0, c10);
        c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x1_qs)), dx1, c11);
        c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x2_qs)), dx2, c12);
        c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x3_qs)), dx3, c13);

        c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x0_qs)), dx0, c20);
        c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x1_qs)), dx1, c21);
        c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x2_qs)), dx2, c22);
        c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x3_qs)), dx3, c23);

        c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x0_qs)), dx0, c30);
        c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x1_qs)), dx1, c31);
        c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x2_qs)), dx2, c32);
        c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x3_qs)), dx3, c33);
    }

    let (r00, r01) = hsum512_pair_f32(c00);
    let (r02, r03) = hsum512_pair_f32(c01);
    let (r04, r05) = hsum512_pair_f32(c02);
    let (r06, r07) = hsum512_pair_f32(c03);

    let (r10, r11) = hsum512_pair_f32(c10);
    let (r12, r13) = hsum512_pair_f32(c11);
    let (r14, r15) = hsum512_pair_f32(c12);
    let (r16, r17) = hsum512_pair_f32(c13);

    let (r20, r21) = hsum512_pair_f32(c20);
    let (r22, r23) = hsum512_pair_f32(c21);
    let (r24, r25) = hsum512_pair_f32(c22);
    let (r26, r27) = hsum512_pair_f32(c23);

    let (r30, r31) = hsum512_pair_f32(c30);
    let (r32, r33) = hsum512_pair_f32(c31);
    let (r34, r35) = hsum512_pair_f32(c32);
    let (r36, r37) = hsum512_pair_f32(c33);

    [
        [(r00 - corr[0]) * row_scales[0], (r01 - corr[1]) * row_scales[0], (r02 - corr[2]) * row_scales[0], (r03 - corr[3]) * row_scales[0], (r04 - corr[4]) * row_scales[0], (r05 - corr[5]) * row_scales[0], (r06 - corr[6]) * row_scales[0], (r07 - corr[7]) * row_scales[0]],
        [(r10 - corr[0]) * row_scales[1], (r11 - corr[1]) * row_scales[1], (r12 - corr[2]) * row_scales[1], (r13 - corr[3]) * row_scales[1], (r14 - corr[4]) * row_scales[1], (r15 - corr[5]) * row_scales[1], (r16 - corr[6]) * row_scales[1], (r17 - corr[7]) * row_scales[1]],
        [(r20 - corr[0]) * row_scales[2], (r21 - corr[1]) * row_scales[2], (r22 - corr[2]) * row_scales[2], (r23 - corr[3]) * row_scales[2], (r24 - corr[4]) * row_scales[2], (r25 - corr[5]) * row_scales[2], (r26 - corr[6]) * row_scales[2], (r27 - corr[7]) * row_scales[2]],
        [(r30 - corr[0]) * row_scales[3], (r31 - corr[1]) * row_scales[3], (r32 - corr[2]) * row_scales[3], (r33 - corr[3]) * row_scales[3], (r34 - corr[4]) * row_scales[3], (r35 - corr[5]) * row_scales[3], (r36 - corr[6]) * row_scales[3], (r37 - corr[7]) * row_scales[3]],
    ]
}}

/// AVX-512 VNNI 4-row x 8-token `Rowq8` packed tetrad-panel microkernel.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `panel_ptr` covers `(cols / 32 + block_offset) * 128` bytes of the packed
/// tetrad panel, `row_scales` has at least 4 elements, and `xp0..xp3` each contain at least
/// `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel(
    panel_ptr: *const u8,
    row_scales: &[f32],
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    corr: &[f32; 8],
    cols: usize,
    block_offset: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees `panel_ptr`, `row_scales`, `xp0..xp3`, `corr` bounds and AVX-512 availability.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel_impl::<1>(panel_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols, block_offset),
        2 => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel_impl::<2>(panel_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols, block_offset),
        _ => gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel_impl::<0>(panel_ptr, row_scales, xp0, xp1, xp2, xp3, corr, cols, block_offset),
    }
}}

/// Pre-biased (`qs + 128` `u8`) 4-row x 8-token AVX-512 VNNI `Blockq8`
/// panel microkernel with exact per-32-element `f16` block scales and pre-computed per-block
/// activation zero-point sums (`block_corr_x[b * 8 .. b * 8 + 8] = 128.0 * dx * sum(x_q)`).
///
/// Eliminates all runtime `vpxord 0x80` sign-biasing, unaligned 8-row `u16` scale gathers,
/// cacheline-split 34-byte strided loads, and runtime `nc` (`vpdpbusd + vpsubd`) zero-point ops,
/// while preserving 100% exact per-block `Q8_0` `f16` scales (`0` ZMM stack spills).
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid `panel_ptr`/`scales_ptr`/`xp0..xp3`/`block_corr_x` spans for `(block_offset + cols/32)` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn gemm_ukernel_blockq8_4r_8t_vnni512_panel_impl<const PF_MODE: u8>(
    panel_ptr: *const u8,
    scales_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    block_corr_x: &[f32],
    cols: usize,
    block_offset: usize,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `gemm_ukernel_blockq8_4r_8t_vnni512_panel` contract; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm512_setzero_ps();
    let mut c01 = _mm512_setzero_ps();
    let mut c02 = _mm512_setzero_ps();
    let mut c03 = _mm512_setzero_ps();

    let mut c10 = _mm512_setzero_ps();
    let mut c11 = _mm512_setzero_ps();
    let mut c12 = _mm512_setzero_ps();
    let mut c13 = _mm512_setzero_ps();

    let mut c20 = _mm512_setzero_ps();
    let mut c21 = _mm512_setzero_ps();
    let mut c22 = _mm512_setzero_ps();
    let mut c23 = _mm512_setzero_ps();

    let mut c30 = _mm512_setzero_ps();
    let mut c31 = _mm512_setzero_ps();
    let mut c32 = _mm512_setzero_ps();
    let mut c33 = _mm512_setzero_ps();

    let mut corr01 = _mm512_setzero_ps();
    let mut corr23 = _mm512_setzero_ps();
    let v_zero = _mm512_setzero_si512();
    let cx_ptr = block_corr_x.as_ptr();

    for b in 0..n_blocks {
        let blk_idx = b + block_offset;
        let panel_block = panel_ptr.wrapping_add(blk_idx * ROWQ8_PANEL_LANE_STEP_BYTES);
        let scale_block = scales_ptr.wrapping_add(blk_idx * BLOCKQ8_SCALES_STEP_BYTES);

        if PF_MODE != 0 {
            let pf = panel_block.wrapping_add(4 * ROWQ8_PANEL_LANE_STEP_BYTES) as *const i8;
            if PF_MODE == 2 {
                _mm_prefetch(pf, _MM_HINT_NTA);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
            } else {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
            }
        }

        _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);
        _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1Pair>()) as *const i8, _MM_HINT_T0);

        let dw_xmm = _mm_cvtph_ps(_mm_loadl_epi64(scale_block as *const __m128i));
        let dw0 = _mm512_broadcastss_ps(dw_xmm);
        let dw1 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0x55));
        let dw2 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xAA));
        let dw3 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xFF));

        {
            let vcx_512 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(
                _mm256_loadu_si256(cx_ptr.add(b * 8) as *const __m256i),
            ));
            corr01 = _mm512_fmadd_ps(vcx_512, _mm512_mask_blend_ps(0xFF00, dw0, dw1), corr01);
            corr23 = _mm512_fmadd_ps(vcx_512, _mm512_mask_blend_ps(0xFF00, dw2, dw3), corr23);
        }

        let bp0 = xp0.get_unchecked(b);
        let bp1 = xp1.get_unchecked(b);
        let bp2 = xp2.get_unchecked(b);
        let bp3 = xp3.get_unchecked(b);

        let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
        let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
        let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
        let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

        let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
        let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
        let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
        let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

        {
            let w0_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block as *const __m256i));
            c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x0_qs)), _mm512_mul_ps(dw0, dx0), c00);
            c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x1_qs)), _mm512_mul_ps(dw0, dx1), c01);
            c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x2_qs)), _mm512_mul_ps(dw0, dx2), c02);
            c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x3_qs)), _mm512_mul_ps(dw0, dx3), c03);
        }
        {
            let w1_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(32) as *const __m256i));
            c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x0_qs)), _mm512_mul_ps(dw1, dx0), c10);
            c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x1_qs)), _mm512_mul_ps(dw1, dx1), c11);
            c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x2_qs)), _mm512_mul_ps(dw1, dx2), c12);
            c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x3_qs)), _mm512_mul_ps(dw1, dx3), c13);
        }
        {
            let w2_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(64) as *const __m256i));
            c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x0_qs)), _mm512_mul_ps(dw2, dx0), c20);
            c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x1_qs)), _mm512_mul_ps(dw2, dx1), c21);
            c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x2_qs)), _mm512_mul_ps(dw2, dx2), c22);
            c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x3_qs)), _mm512_mul_ps(dw2, dx3), c23);
        }
        {
            let w3_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(96) as *const __m256i));
            c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x0_qs)), _mm512_mul_ps(dw3, dx0), c30);
            c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x1_qs)), _mm512_mul_ps(dw3, dx1), c31);
            c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x2_qs)), _mm512_mul_ps(dw3, dx2), c32);
            c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x3_qs)), _mm512_mul_ps(dw3, dx3), c33);
        }
    }

    let mut corr_r01 = [0.0f32; 16];
    let mut corr_r23 = [0.0f32; 16];
    _mm512_storeu_ps(corr_r01.as_mut_ptr(), corr01);
    _mm512_storeu_ps(corr_r23.as_mut_ptr(), corr23);

    let (r00, r01) = hsum512_pair_f32(c00);
    let (r02, r03) = hsum512_pair_f32(c01);
    let (r04, r05) = hsum512_pair_f32(c02);
    let (r06, r07) = hsum512_pair_f32(c03);

    let (r10, r11) = hsum512_pair_f32(c10);
    let (r12, r13) = hsum512_pair_f32(c11);
    let (r14, r15) = hsum512_pair_f32(c12);
    let (r16, r17) = hsum512_pair_f32(c13);

    let (r20, r21) = hsum512_pair_f32(c20);
    let (r22, r23) = hsum512_pair_f32(c21);
    let (r24, r25) = hsum512_pair_f32(c22);
    let (r26, r27) = hsum512_pair_f32(c23);

    let (r30, r31) = hsum512_pair_f32(c30);
    let (r32, r33) = hsum512_pair_f32(c31);
    let (r34, r35) = hsum512_pair_f32(c32);
    let (r36, r37) = hsum512_pair_f32(c33);

    [
        [
            r00 - corr_r01[0], r01 - corr_r01[1], r02 - corr_r01[2], r03 - corr_r01[3],
            r04 - corr_r01[4], r05 - corr_r01[5], r06 - corr_r01[6], r07 - corr_r01[7],
        ],
        [
            r10 - corr_r01[8], r11 - corr_r01[9], r12 - corr_r01[10], r13 - corr_r01[11],
            r14 - corr_r01[12], r15 - corr_r01[13], r16 - corr_r01[14], r17 - corr_r01[15],
        ],
        [
            r20 - corr_r23[0], r21 - corr_r23[1], r22 - corr_r23[2], r23 - corr_r23[3],
            r24 - corr_r23[4], r25 - corr_r23[5], r26 - corr_r23[6], r27 - corr_r23[7],
        ],
        [
            r30 - corr_r23[8], r31 - corr_r23[9], r32 - corr_r23[10], r33 - corr_r23[11],
            r34 - corr_r23[12], r35 - corr_r23[13], r36 - corr_r23[14], r37 - corr_r23[15],
        ],
    ]
}}

/// AVX-512 VNNI 4-row x 8-token `Blockq8` packed tetrad-panel microkernel.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `panel_ptr` covers `(cols / 32 + block_offset) * 128` bytes, `scales_ptr`
/// covers `(cols / 32 + block_offset) * 8` bytes, `block_corr_x` covers `(cols / 32) * 8`
/// floats, and `xp0..xp3` each contain at least `cols / 32` `BlockQ8_1Pair` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_blockq8_4r_8t_vnni512_panel(
    panel_ptr: *const u8,
    scales_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    block_corr_x: &[f32],
    cols: usize,
    block_offset: usize,
    pf_hint: i32,
) -> [[f32; 8]; 4] {
    // SAFETY: Caller satisfies `panel_ptr`, `scales_ptr`, `xp0..xp3`, `block_corr_x` bounds and AVX-512 availability.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_blockq8_4r_8t_vnni512_panel_impl::<1>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, block_corr_x, cols, block_offset),
        2 => gemm_ukernel_blockq8_4r_8t_vnni512_panel_impl::<2>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, block_corr_x, cols, block_offset),
        _ => gemm_ukernel_blockq8_4r_8t_vnni512_panel_impl::<0>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, block_corr_x, cols, block_offset),
    }
}}

pub(super) const ZMM_ACC_ROWQ8_FLOATS: usize = 256;

 // 16 ZMM accumulators (c00..c33)
pub(super) const ROWQ8_WIDE_K_MC_SUB: usize = 8;

 // 8 tetrads = 32 output rows (8 KiB L1D acc)
const ROWQ8_WIDE_K_TLS_FLOATS: usize = ROWQ8_WIDE_K_MC_SUB * ZMM_ACC_ROWQ8_FLOATS;

#[repr(C, align(64))]
pub(super) struct Rowq8WideKAccBuf(pub(super) [std::mem::MaybeUninit<f32>; ROWQ8_WIDE_K_TLS_FLOATS]);

impl Rowq8WideKAccBuf {
    fn uninit_box() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `Rowq8WideKAccBuf` is `8,192 B` (`> 0`), 64B-aligned, and contains only `MaybeUninit<f32>`.
        unsafe {
            let ptr = std::alloc::alloc(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

thread_local! {
    pub(super) static ROWQ8_WIDE_K_ACC_TLS: std::cell::UnsafeCell<Box<Rowq8WideKAccBuf>> =
        std::cell::UnsafeCell::new(Rowq8WideKAccBuf::uninit_box());
}

/// Bit-identical ZMM-accumulator `KC`-slice `Rowq8` 4r x 8t AVX-512 VNNI panel microkernel.
///
/// Accumulates `n_blocks` 32-element K-blocks into 16 unreduced `__m512` `f32` accumulators
/// (`acc_ptr[0..256]`) in L1D so a `10-12 KiB` `xp0..xp3` activation slice stays 100% resident
/// in Zen 4's `32 KiB` L1D across `MC_SUB = 8` output tetrads (`32` rows) with `0` ULP drift
/// and `0` ZMM stack spills.
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C, `panel_ptr` readable for `n_blocks * 128` bytes from `block_offset`, and `acc_ptr` writable for `256` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    panel_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    acc_ptr: *mut f32,
    n_blocks: usize,
    block_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice` contract; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
    let (
        mut c00, mut c01, mut c02, mut c03,
        mut c10, mut c11, mut c12, mut c13,
        mut c20, mut c21, mut c22, mut c23,
        mut c30, mut c31, mut c32, mut c33,
    ) = if init_zero {
        (
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        )
    } else {
        (
            _mm512_loadu_ps(acc_ptr),
            _mm512_loadu_ps(acc_ptr.add(16)),
            _mm512_loadu_ps(acc_ptr.add(32)),
            _mm512_loadu_ps(acc_ptr.add(48)),
            _mm512_loadu_ps(acc_ptr.add(64)),
            _mm512_loadu_ps(acc_ptr.add(80)),
            _mm512_loadu_ps(acc_ptr.add(96)),
            _mm512_loadu_ps(acc_ptr.add(112)),
            _mm512_loadu_ps(acc_ptr.add(128)),
            _mm512_loadu_ps(acc_ptr.add(144)),
            _mm512_loadu_ps(acc_ptr.add(160)),
            _mm512_loadu_ps(acc_ptr.add(176)),
            _mm512_loadu_ps(acc_ptr.add(192)),
            _mm512_loadu_ps(acc_ptr.add(208)),
            _mm512_loadu_ps(acc_ptr.add(224)),
            _mm512_loadu_ps(acc_ptr.add(240)),
        )
    };

    let v_zero = _mm512_setzero_si512();
    for b in 0..n_blocks {
        let panel_block = panel_ptr.wrapping_add((b + block_offset) * ROWQ8_PANEL_LANE_STEP_BYTES);

        if PF_MODE != 0 {
            let pf = panel_block.wrapping_add(4 * ROWQ8_PANEL_LANE_STEP_BYTES) as *const i8;
            if PF_MODE == 2 {
                _mm_prefetch(pf, _MM_HINT_NTA);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
            } else {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
            }
        }

        if PF_XP {
            let xp_pf_off = (b + 4) * std::mem::size_of::<BlockQ8_1Pair>();
            _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
        }

        let w0_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block as *const __m256i));
        let w1_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(32) as *const __m256i));
        let w2_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(64) as *const __m256i));
        let w3_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(96) as *const __m256i));

        let bp0 = xp0.get_unchecked(b);
        let bp1 = xp1.get_unchecked(b);
        let bp2 = xp2.get_unchecked(b);
        let bp3 = xp3.get_unchecked(b);

        let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
        let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
        let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
        let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

        let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
        let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
        let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
        let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

        c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x0_qs)), dx0, c00);
        c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x1_qs)), dx1, c01);
        c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x2_qs)), dx2, c02);
        c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x3_qs)), dx3, c03);

        c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x0_qs)), dx0, c10);
        c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x1_qs)), dx1, c11);
        c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x2_qs)), dx2, c12);
        c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x3_qs)), dx3, c13);

        c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x0_qs)), dx0, c20);
        c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x1_qs)), dx1, c21);
        c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x2_qs)), dx2, c22);
        c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x3_qs)), dx3, c23);

        c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x0_qs)), dx0, c30);
        c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x1_qs)), dx1, c31);
        c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x2_qs)), dx2, c32);
        c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x3_qs)), dx3, c33);
    }

    _mm512_storeu_ps(acc_ptr, c00);
    _mm512_storeu_ps(acc_ptr.add(16), c01);
    _mm512_storeu_ps(acc_ptr.add(32), c02);
    _mm512_storeu_ps(acc_ptr.add(48), c03);
    _mm512_storeu_ps(acc_ptr.add(64), c10);
    _mm512_storeu_ps(acc_ptr.add(80), c11);
    _mm512_storeu_ps(acc_ptr.add(96), c12);
    _mm512_storeu_ps(acc_ptr.add(112), c13);
    _mm512_storeu_ps(acc_ptr.add(128), c20);
    _mm512_storeu_ps(acc_ptr.add(144), c21);
    _mm512_storeu_ps(acc_ptr.add(160), c22);
    _mm512_storeu_ps(acc_ptr.add(176), c23);
    _mm512_storeu_ps(acc_ptr.add(192), c30);
    _mm512_storeu_ps(acc_ptr.add(208), c31);
    _mm512_storeu_ps(acc_ptr.add(224), c32);
    _mm512_storeu_ps(acc_ptr.add(240), c33);
}}

/// Bit-identical ZMM-accumulator `KC`-slice `Rowq8` 4r x 8t AVX-512 VNNI panel microkernel.
///
/// Accumulates `n_blocks` 32-element K-blocks into 16 unreduced `__m512` `f32` accumulators
/// (`acc_ptr[0..256]`) in L1D so a `10-12 KiB` `xp0..xp3` activation slice stays 100% resident
/// in Zen 4's `32 KiB` L1D across `MC_SUB = 8` output tetrads (`32` rows) with `0` ULP drift
/// and `0` ZMM stack spills.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `panel_ptr` covers `(n_blocks + block_offset) * 128` bytes, `xp0..xp3` each
/// cover `n_blocks` `BlockQ8_1Pair` elements, and `acc_ptr` points to 256 writable `f32` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice(
    panel_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    acc_ptr: *mut f32,
    n_blocks: usize,
    block_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `panel_ptr`, `xp0..xp3`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
    match (pf_hint_to_mode(pf_hint), pf_xp) {
        (1, false) => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<1, false>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        (1, true)  => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<1, true>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        (2, false) => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<2, false>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        (2, true)  => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<2, true>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        (_, false) => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<0, false>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
        (_, true)  => gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice_impl::<0, true>(panel_ptr, xp0, xp1, xp2, xp3, acc_ptr, n_blocks, block_offset, init_zero),
    }
}}

/// Finalizes the 16 ZMM `f32` accumulators (`acc_ptr[0..256]`) produced by
/// [`gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice`] with the exact horizontal reduction,
/// zero-point subtraction, and per-row scale multiply of [`gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel`].
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C, `acc_ptr` valid for `256` floats, and `row_scales.len() >= 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn finalize_rowq8_4r_8t_acc_avx512(
    acc_ptr: *const f32,
    row_scales: &[f32],
    corr: &[f32; 8],
) -> [[f32; 8]; 4] {
    // SAFETY: `acc_ptr` covers `256` floats (16 ZMMs) and `row_scales` has >= 4 entries per caller contract.
    unsafe {
    let (r00, r01) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr));
    let (r02, r03) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(16)));
    let (r04, r05) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(32)));
    let (r06, r07) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(48)));

    let (r10, r11) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(64)));
    let (r12, r13) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(80)));
    let (r14, r15) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(96)));
    let (r16, r17) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(112)));

    let (r20, r21) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(128)));
    let (r22, r23) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(144)));
    let (r24, r25) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(160)));
    let (r26, r27) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(176)));

    let (r30, r31) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(192)));
    let (r32, r33) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(208)));
    let (r34, r35) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(224)));
    let (r36, r37) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(240)));

    [
        [(r00 - corr[0]) * row_scales[0], (r01 - corr[1]) * row_scales[0], (r02 - corr[2]) * row_scales[0], (r03 - corr[3]) * row_scales[0], (r04 - corr[4]) * row_scales[0], (r05 - corr[5]) * row_scales[0], (r06 - corr[6]) * row_scales[0], (r07 - corr[7]) * row_scales[0]],
        [(r10 - corr[0]) * row_scales[1], (r11 - corr[1]) * row_scales[1], (r12 - corr[2]) * row_scales[1], (r13 - corr[3]) * row_scales[1], (r14 - corr[4]) * row_scales[1], (r15 - corr[5]) * row_scales[1], (r16 - corr[6]) * row_scales[1], (r17 - corr[7]) * row_scales[1]],
        [(r20 - corr[0]) * row_scales[2], (r21 - corr[1]) * row_scales[2], (r22 - corr[2]) * row_scales[2], (r23 - corr[3]) * row_scales[2], (r24 - corr[4]) * row_scales[2], (r25 - corr[5]) * row_scales[2], (r26 - corr[6]) * row_scales[2], (r27 - corr[7]) * row_scales[2]],
        [(r30 - corr[0]) * row_scales[3], (r31 - corr[1]) * row_scales[3], (r32 - corr[2]) * row_scales[3], (r33 - corr[3]) * row_scales[3], (r34 - corr[4]) * row_scales[3], (r35 - corr[5]) * row_scales[3], (r36 - corr[6]) * row_scales[3], (r37 - corr[7]) * row_scales[3]],
    ]
}}

/// Bit-identical ZMM-accumulator `KC`-slice `Blockq8` 4r x 8t AVX-512 VNNI panel microkernel.
///
/// Accumulates `n_blocks` 32-element K-blocks into 18 unreduced `__m512` `f32` accumulators
/// (`acc_ptr[0..288]`: `c00..c33` + `corr01` + `corr23`) in L1D (`0` ULP drift, `0` ZMM spills).
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C, `panel_ptr`/`scales_ptr`/`cx_ptr` valid for `block_offset + n_blocks` blocks, and `acc_ptr` writable for `288` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl<const PF_MODE: u8, const PF_XP: bool>(
    panel_ptr: *const u8,
    scales_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cx_ptr: *const f32,
    acc_ptr: *mut f32,
    n_blocks: usize,
    block_offset: usize,
    init_zero: bool,
) {
    // SAFETY: Caller satisfies `gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice` contract; AVX-512 features enabled by `#[target_feature]`.
    unsafe {
    let (
        mut c00, mut c01, mut c02, mut c03,
        mut c10, mut c11, mut c12, mut c13,
        mut c20, mut c21, mut c22, mut c23,
        mut c30, mut c31, mut c32, mut c33,
        mut corr01, mut corr23,
    ) = if init_zero {
        (
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(),
        )
    } else {
        (
            _mm512_loadu_ps(acc_ptr),
            _mm512_loadu_ps(acc_ptr.add(16)),
            _mm512_loadu_ps(acc_ptr.add(32)),
            _mm512_loadu_ps(acc_ptr.add(48)),
            _mm512_loadu_ps(acc_ptr.add(64)),
            _mm512_loadu_ps(acc_ptr.add(80)),
            _mm512_loadu_ps(acc_ptr.add(96)),
            _mm512_loadu_ps(acc_ptr.add(112)),
            _mm512_loadu_ps(acc_ptr.add(128)),
            _mm512_loadu_ps(acc_ptr.add(144)),
            _mm512_loadu_ps(acc_ptr.add(160)),
            _mm512_loadu_ps(acc_ptr.add(176)),
            _mm512_loadu_ps(acc_ptr.add(192)),
            _mm512_loadu_ps(acc_ptr.add(208)),
            _mm512_loadu_ps(acc_ptr.add(224)),
            _mm512_loadu_ps(acc_ptr.add(240)),
            _mm512_loadu_ps(acc_ptr.add(256)),
            _mm512_loadu_ps(acc_ptr.add(272)),
        )
    };

    let v_zero = _mm512_setzero_si512();
    for b in 0..n_blocks {
        let blk_idx = b + block_offset;
        let panel_block = panel_ptr.wrapping_add(blk_idx * ROWQ8_PANEL_LANE_STEP_BYTES);
        let scale_block = scales_ptr.wrapping_add(blk_idx * BLOCKQ8_SCALES_STEP_BYTES);

        if PF_MODE != 0 {
            let pf = panel_block.wrapping_add(4 * ROWQ8_PANEL_LANE_STEP_BYTES) as *const i8;
            if PF_MODE == 2 {
                _mm_prefetch(pf, _MM_HINT_NTA);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_NTA);
            } else {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf.wrapping_add(64), _MM_HINT_T0);
            }
        }

        if PF_XP {
            let xp_pf_off = (b + 4) * std::mem::size_of::<BlockQ8_1Pair>();
            _mm_prefetch((xp0.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp1.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp2.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch((xp3.as_ptr() as *const u8).wrapping_add(xp_pf_off) as *const i8, _MM_HINT_T0);
        }

        let dw_xmm = _mm_cvtph_ps(_mm_loadl_epi64(scale_block as *const __m128i));
        let dw0 = _mm512_broadcastss_ps(dw_xmm);
        let dw1 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0x55));
        let dw2 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xAA));
        let dw3 = _mm512_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xFF));

        {
            let vcx_512 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(
                _mm256_loadu_si256(cx_ptr.add(b * 8) as *const __m256i),
            ));
            corr01 = _mm512_fmadd_ps(vcx_512, _mm512_mask_blend_ps(0xFF00, dw0, dw1), corr01);
            corr23 = _mm512_fmadd_ps(vcx_512, _mm512_mask_blend_ps(0xFF00, dw2, dw3), corr23);
        }

        let bp0 = xp0.get_unchecked(b);
        let bp1 = xp1.get_unchecked(b);
        let bp2 = xp2.get_unchecked(b);
        let bp3 = xp3.get_unchecked(b);

        let x0_qs = _mm512_load_si512(bp0.qs_pair.as_ptr() as *const __m512i);
        let x1_qs = _mm512_load_si512(bp1.qs_pair.as_ptr() as *const __m512i);
        let x2_qs = _mm512_load_si512(bp2.qs_pair.as_ptr() as *const __m512i);
        let x3_qs = _mm512_load_si512(bp3.qs_pair.as_ptr() as *const __m512i);

        let dx0 = _mm512_load_ps(bp0.dx_pair.as_ptr());
        let dx1 = _mm512_load_ps(bp1.dx_pair.as_ptr());
        let dx2 = _mm512_load_ps(bp2.dx_pair.as_ptr());
        let dx3 = _mm512_load_ps(bp3.dx_pair.as_ptr());

        {
            let w0_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block as *const __m256i));
            c00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x0_qs)), _mm512_mul_ps(dw0, dx0), c00);
            c01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x1_qs)), _mm512_mul_ps(dw0, dx1), c01);
            c02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x2_qs)), _mm512_mul_ps(dw0, dx2), c02);
            c03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w0_u8, x3_qs)), _mm512_mul_ps(dw0, dx3), c03);
        }
        {
            let w1_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(32) as *const __m256i));
            c10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x0_qs)), _mm512_mul_ps(dw1, dx0), c10);
            c11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x1_qs)), _mm512_mul_ps(dw1, dx1), c11);
            c12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x2_qs)), _mm512_mul_ps(dw1, dx2), c12);
            c13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w1_u8, x3_qs)), _mm512_mul_ps(dw1, dx3), c13);
        }
        {
            let w2_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(64) as *const __m256i));
            c20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x0_qs)), _mm512_mul_ps(dw2, dx0), c20);
            c21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x1_qs)), _mm512_mul_ps(dw2, dx1), c21);
            c22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x2_qs)), _mm512_mul_ps(dw2, dx2), c22);
            c23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w2_u8, x3_qs)), _mm512_mul_ps(dw2, dx3), c23);
        }
        {
            let w3_u8 = _mm512_broadcast_i64x4(_mm256_loadu_si256(panel_block.wrapping_add(96) as *const __m256i));
            c30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x0_qs)), _mm512_mul_ps(dw3, dx0), c30);
            c31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x1_qs)), _mm512_mul_ps(dw3, dx1), c31);
            c32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x2_qs)), _mm512_mul_ps(dw3, dx2), c32);
            c33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v_zero, w3_u8, x3_qs)), _mm512_mul_ps(dw3, dx3), c33);
        }
    }

    _mm512_storeu_ps(acc_ptr, c00);
    _mm512_storeu_ps(acc_ptr.add(16), c01);
    _mm512_storeu_ps(acc_ptr.add(32), c02);
    _mm512_storeu_ps(acc_ptr.add(48), c03);
    _mm512_storeu_ps(acc_ptr.add(64), c10);
    _mm512_storeu_ps(acc_ptr.add(80), c11);
    _mm512_storeu_ps(acc_ptr.add(96), c12);
    _mm512_storeu_ps(acc_ptr.add(112), c13);
    _mm512_storeu_ps(acc_ptr.add(128), c20);
    _mm512_storeu_ps(acc_ptr.add(144), c21);
    _mm512_storeu_ps(acc_ptr.add(160), c22);
    _mm512_storeu_ps(acc_ptr.add(176), c23);
    _mm512_storeu_ps(acc_ptr.add(192), c30);
    _mm512_storeu_ps(acc_ptr.add(208), c31);
    _mm512_storeu_ps(acc_ptr.add(224), c32);
    _mm512_storeu_ps(acc_ptr.add(240), c33);
    _mm512_storeu_ps(acc_ptr.add(256), corr01);
    _mm512_storeu_ps(acc_ptr.add(272), corr23);
}}

/// Bit-identical ZMM-accumulator `KC`-slice `Blockq8` 4r x 8t AVX-512 VNNI panel microkernel.
///
/// Accumulates `n_blocks` 32-element K-blocks into 18 unreduced `__m512` `f32` accumulators
/// (`acc_ptr[0..288]`: `c00..c33` + `corr01` + `corr23`) in L1D (`0` ULP drift, `0` ZMM spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `panel_ptr` covers `(n_blocks + block_offset) * 128` bytes, `scales_ptr`
/// covers `(n_blocks + block_offset) * 8` bytes, `xp0..xp3` each cover `n_blocks`
/// `BlockQ8_1Pair` elements, `cx_ptr` covers `n_blocks * 8` floats, and `acc_ptr` points to
/// 288 writable `f32` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice(
    panel_ptr: *const u8,
    scales_ptr: *const u8,
    xp0: &[BlockQ8_1Pair],
    xp1: &[BlockQ8_1Pair],
    xp2: &[BlockQ8_1Pair],
    xp3: &[BlockQ8_1Pair],
    cx_ptr: *const f32,
    acc_ptr: *mut f32,
    n_blocks: usize,
    block_offset: usize,
    pf_hint: i32,
    pf_xp: bool,
    init_zero: bool,
) {
    // SAFETY: Caller guarantees `panel_ptr`, `scales_ptr`, `xp0..xp3`, `cx_ptr`, `acc_ptr` bounds and AVX-512 availability.
    unsafe {
    match (pf_hint_to_mode(pf_hint), pf_xp) {
        (1, false) => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<1, false>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
        (1, true)  => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<1, true>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
        (2, false) => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<2, false>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
        (2, true)  => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<2, true>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
        (_, false) => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<0, false>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
        (_, true)  => gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice_impl::<0, true>(panel_ptr, scales_ptr, xp0, xp1, xp2, xp3, cx_ptr, acc_ptr, n_blocks, block_offset, init_zero),
    }
}}

/// Finalizes the 18 ZMM `f32` accumulators (`acc_ptr[0..288]`) produced by
/// [`gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice`] with the exact horizontal reduction
/// and per-block zero-point subtraction of [`gemm_ukernel_blockq8_4r_8t_vnni512_panel`].
///
/// # Safety
///
/// Caller guarantees AVX-512VNNI+VL+FMA+F16C and `acc_ptr` valid for `288` `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn finalize_blockq8_4r_8t_acc_avx512(acc_ptr: *const f32) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and `acc_ptr` readable for `288` floats.
    unsafe {
    let (r00, r01) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr));
    let (r02, r03) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(16)));
    let (r04, r05) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(32)));
    let (r06, r07) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(48)));

    let (r10, r11) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(64)));
    let (r12, r13) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(80)));
    let (r14, r15) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(96)));
    let (r16, r17) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(112)));

    let (r20, r21) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(128)));
    let (r22, r23) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(144)));
    let (r24, r25) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(160)));
    let (r26, r27) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(176)));

    let (r30, r31) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(192)));
    let (r32, r33) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(208)));
    let (r34, r35) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(224)));
    let (r36, r37) = hsum512_pair_f32(_mm512_loadu_ps(acc_ptr.add(240)));

    let c01 = std::slice::from_raw_parts(acc_ptr.add(256), 16);
    let c23 = std::slice::from_raw_parts(acc_ptr.add(272), 16);

    [
        [
            r00 - c01[0], r01 - c01[1], r02 - c01[2], r03 - c01[3],
            r04 - c01[4], r05 - c01[5], r06 - c01[6], r07 - c01[7],
        ],
        [
            r10 - c01[8], r11 - c01[9], r12 - c01[10], r13 - c01[11],
            r14 - c01[12], r15 - c01[13], r16 - c01[14], r17 - c01[15],
        ],
        [
            r20 - c23[0], r21 - c23[1], r22 - c23[2], r23 - c23[3],
            r24 - c23[4], r25 - c23[5], r26 - c23[6], r27 - c23[7],
        ],
        [
            r30 - c23[8], r31 - c23[9], r32 - c23[10], r33 - c23[11],
            r34 - c23[12], r35 - c23[13], r36 - c23[14], r37 - c23[15],
        ],
    ]
}}
