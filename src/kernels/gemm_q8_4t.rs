// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Four-token Q8_0 x Q8_1 dot-product and 3r/4r AVX2/VNNI microkernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::quant::f16_to_f32;

use super::isa::{VnniPath, has_avx2, has_avx512vnni_vl, has_avxvnni, has_f16c, has_fma};
#[cfg(target_arch = "x86_64")]
use super::isa::{hsum256_ps};
use super::quant_q8_1::{BlockQ8_1};

/// Computes high-throughput dot-product between `Q8_0` weights and `Q8_1` activations.
pub fn vec_dot_q8_0_q8_1(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 {
    let n_blocks = cols.div_ceil(32);
    let w_req = n_blocks.checked_mul(34).expect("vec_dot_q8_0_q8_1: cols overflow");
    assert!(
        w_bytes.len() >= w_req,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        w_req
    );
    assert!(
        x_blocks.len() >= n_blocks,
        "x_blocks length {} smaller than required {}",
        x_blocks.len(),
        n_blocks
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vnni_vl() && has_fma() && has_f16c() && cols >= 32 {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            return unsafe { vec_dot_q8_0_q8_1_vnni(w_bytes, x_blocks, cols) };
        }
        crate::simd_dispatch!(has_avxvnni() && has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_q8_1_vnni_vex(w_bytes, x_blocks, cols));
        crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_q8_1_avx2(w_bytes, x_blocks, cols));
    }
    vec_dot_q8_0_q8_1_scalar(w_bytes, x_blocks, cols)
}

#[cfg(target_arch = "x86_64")]
trait Dpbusd256 {
    /// # Safety
    /// Caller must satisfy the CPU feature requirement (`avx512vnni,avx512vl` or `avxvnni,avx2`) of the concrete `Dpbusd256` implementation.
    unsafe fn dpbusd(src: __m256i, a: __m256i, b: __m256i) -> __m256i;
}

#[cfg(target_arch = "x86_64")]
struct EvexVnni256;

#[cfg(target_arch = "x86_64")]
impl Dpbusd256 for EvexVnni256 {
    /// # Safety
    /// Caller guarantees `avx512vnni` and `avx512vl` support.
    #[target_feature(enable = "avx512vnni,avx512vl")]
    #[inline]
    unsafe fn dpbusd(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_dpbusd_epi32(src, a, b)
    }
}

#[cfg(target_arch = "x86_64")]
struct VexVnni256;

#[cfg(target_arch = "x86_64")]
impl Dpbusd256 for VexVnni256 {
    /// # Safety
    /// Caller guarantees `avxvnni` and `avx2` support.
    #[target_feature(enable = "avxvnni,avx2")]
    #[inline]
    unsafe fn dpbusd(mut src: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Explicit `{vex}` prefix guarantees VEX-encoded `vpdpbusd` on `avxvnni` CPUs
        // (Intel 12th-15th Gen without `avx512vl`) with 100% inline codegen and zero EVEX hazard.
        unsafe {
            core::arch::asm!(
                "{{vex}} vpdpbusd {acc:y}, {a:y}, {b:y}",
                acc = inout(ymm_reg) src,
                a = in(ymm_reg) a,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        src
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_vnni_body<D: Dpbusd256>(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 { unsafe {
    let n_blocks = cols / 32;
    let mut acc = _mm256_setzero_ps();
    // Scalar accumulator for the XOR-bias correction. Each dpbusd
    // lane carries dot_j + 128*s_j, so the horizontally reduced accumulator
    // carries +128 * d_scale * s per block; this is subtracted once at the end.
    let mut corr = 0.0f32;
    let v80 = _mm256_set1_epi8(0x80u8 as i8);

    let w_ptr = w_bytes.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let blk = x_blocks.get_unchecked(b);
        let d_x = blk.d;
        let d_scale = _mm256_set1_ps(d_w * d_x);

        let w_qs = _mm256_loadu_si256(w_ptr.add(b_offset + 2) as *const __m256i);
        let x_qs = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);

        let w_u8 = _mm256_xor_si256(w_qs, v80);

        let prod32 = D::dpbusd(_mm256_setzero_si256(), w_u8, x_qs);
        let f_prod = _mm256_cvtepi32_ps(prod32);
        acc = _mm256_fmadd_ps(f_prod, d_scale, acc);
        corr = f32::mul_add(d_w * d_x, (128 * blk.s) as f32, corr);
    }

    let mut total = hsum256_ps(acc) - corr;
    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let d_x = x_blocks.get_unchecked(n_blocks).d;
        let qs_w = w_ptr.add(b_offset + 2);
        let qs_x = &x_blocks.get_unchecked(n_blocks).qs;
        let mut sum_i = 0i32;
        for i in 0..rem {
            sum_i += (*qs_w.add(i) as i8 as i32) * (qs_x[i] as i32);
        }
        total += (d_w * d_x) * (sum_i as f32);
    }

    total
}}

/// 256-bit VNNI microkernel compiled against the full AVX-512 VNNI feature set
/// (EClass EVEX/ppdpbusd encodings). Only enterable when `has_avx512vnni_vl()` is true.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_vnni(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 { unsafe {
    vec_dot_q8_0_q8_1_vnni_body::<EvexVnni256>(w_bytes, x_blocks, cols)
}}

/// VEX-encoded AVX-VNNI alternate path for CPUs that have `avxvnni` but no `avx512vl`
/// (Intel 12th-15th Gen). Same kernel body, compiled to VEX `vpdpbusd` instructions only.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_vnni_vex(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 { unsafe {
    vec_dot_q8_0_q8_1_vnni_body::<VexVnni256>(w_bytes, x_blocks, cols)
}}

/// Expands 32 packed signed `i8` lanes into two 16-lane `i16` AVX2 vectors.
///
/// # Safety
///
/// Caller guarantees `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_i8x32_expand_i16(v: __m256i) -> (__m256i, __m256i) {
    let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v));
    let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
    (lo, hi)
}

/// Computes horizontal `i16` dot-product accumulation into `i32x8` lanes using `_mm256_madd_epi16`.
///
/// # Safety
///
/// Caller guarantees `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_dot_i16_pair_i32(
    a_lo: __m256i,
    a_hi: __m256i,
    b_lo: __m256i,
    b_hi: __m256i,
) -> __m256i {
    _mm256_add_epi32(_mm256_madd_epi16(a_lo, b_lo), _mm256_madd_epi16(a_hi, b_hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 { unsafe {
    let n_blocks = cols / 32;
    let mut acc = _mm256_setzero_ps();

    let w_ptr = w_bytes.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let blk = x_blocks.get_unchecked(b);
        let d_x = blk.d;
        let d_scale = _mm256_set1_ps(d_w * d_x);

        let w_qs = _mm256_loadu_si256(w_ptr.add(b_offset + 2) as *const __m256i);
        let x_qs = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);

        // Sign-extend i8 -> i16 before pmaddwd so full-range i8*i8 pairs never saturate i16
        // (maddubs_epi16 overflows when (w^0x80) * x exceeds i16 bounds).
        let (w_lo, w_hi) = avx2_i8x32_expand_i16(w_qs);
        let (x_lo, x_hi) = avx2_i8x32_expand_i16(x_qs);
        let prod32 = avx2_dot_i16_pair_i32(w_lo, w_hi, x_lo, x_hi);

        let f_prod = _mm256_cvtepi32_ps(prod32);
        acc = _mm256_fmadd_ps(f_prod, d_scale, acc);
    }

    let mut total = hsum256_ps(acc);
    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let d_x = x_blocks.get_unchecked(n_blocks).d;
        let qs_w = w_ptr.add(b_offset + 2);
        let qs_x = &x_blocks.get_unchecked(n_blocks).qs;
        let mut sum_i = 0i32;
        for i in 0..rem {
            sum_i += (*qs_w.add(i) as i8 as i32) * (qs_x[i] as i32);
        }
        total += (d_w * d_x) * (sum_i as f32);
    }

    total
}}

fn vec_dot_q8_0_q8_1_scalar(w_bytes: &[u8], x_blocks: &[BlockQ8_1], cols: usize) -> f32 {
    let n_blocks = cols / 32;
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_w = f16_to_f32(u16::from_le_bytes([w_bytes[b_offset], w_bytes[b_offset + 1]]));
        let d_x = x_blocks[b].d;
        let qs_w = &w_bytes[b_offset + 2..b_offset + 34];
        let qs_x = &x_blocks[b].qs;
        let mut sum_i = 0i32;
        for i in 0..32 {
            sum_i += (qs_w[i] as i8 as i32) * (qs_x[i] as i32);
        }
        total += (d_w * d_x) * (sum_i as f32);
    }
    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_w = f16_to_f32(u16::from_le_bytes([w_bytes[b_offset], w_bytes[b_offset + 1]]));
        let d_x = x_blocks[n_blocks].d;
        let qs_w = &w_bytes[b_offset + 2..b_offset + 2 + rem];
        let qs_x = &x_blocks[n_blocks].qs;
        let mut sum_i = 0i32;
        for i in 0..rem {
            sum_i += (qs_w[i] as i8 as i32) * (qs_x[i] as i32);
        }
        total += (d_w * d_x) * (sum_i as f32);
    }
    total
}

/// Computes simultaneous dot-products of 1 weight row (`Q8_0`) against 4 activation tokens (`BlockQ8_1`).
pub fn vec_dot_q8_0_q8_1_4tok(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    let n_blocks = cols.div_ceil(32);
    let w_req = n_blocks.checked_mul(34).expect("vec_dot_q8_0_q8_1_4tok: cols overflow");
    assert!(
        w_bytes.len() >= w_req,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        w_req
    );
    assert!(
        x0.len() >= n_blocks && x1.len() >= n_blocks && x2.len() >= n_blocks && x3.len() >= n_blocks,
        "Activation dimension mismatch for Q8_1 4tok dot"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vnni_vl() && has_fma() && has_f16c() && cols >= 32 {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            return unsafe { vec_dot_q8_0_q8_1_4tok_vnni(w_bytes, x0, x1, x2, x3, cols) };
        }
        crate::simd_dispatch!(has_avxvnni() && has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_q8_1_4tok_vnni_vex(w_bytes, x0, x1, x2, x3, cols));
        crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_q8_1_4tok_avx2(w_bytes, x0, x1, x2, x3, cols));
    }
    vec_dot_q8_0_q8_1_4tok_scalar(w_bytes, x0, x1, x2, x3, cols)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_4tok_vnni_body<D: Dpbusd256>(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees VNNI CPU features and matching Q8_0 / `BlockQ8_1` bounds for `cols`.
    unsafe {
    let n_blocks = cols / 32;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    // Per-token scalar XOR-bias correction accumulators (see
    // vec_dot_q8_0_q8_1_vnni_body for the exactness argument).
    let mut corr0 = 0.0f32;
    let mut corr1 = 0.0f32;
    let mut corr2 = 0.0f32;
    let mut corr3 = 0.0f32;
    let v80 = _mm256_set1_epi8(0x80u8 as i8);

    let w_ptr = w_bytes.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));

        let b0 = x0.get_unchecked(b);
        let b1 = x1.get_unchecked(b);
        let b2 = x2.get_unchecked(b);
        let b3 = x3.get_unchecked(b);

        let d_scale0 = _mm256_set1_ps(d_w * b0.d);
        let d_scale1 = _mm256_set1_ps(d_w * b1.d);
        let d_scale2 = _mm256_set1_ps(d_w * b2.d);
        let d_scale3 = _mm256_set1_ps(d_w * b3.d);

        let w_qs = _mm256_loadu_si256(w_ptr.add(b_offset + 2) as *const __m256i);
        let w_u8 = _mm256_xor_si256(w_qs, v80);

        let x0_qs = _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i);
        let x1_qs = _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i);
        let x2_qs = _mm256_loadu_si256(b2.qs.as_ptr() as *const __m256i);
        let x3_qs = _mm256_loadu_si256(b3.qs.as_ptr() as *const __m256i);

        let p0 = D::dpbusd(_mm256_setzero_si256(), w_u8, x0_qs);
        let p1 = D::dpbusd(_mm256_setzero_si256(), w_u8, x1_qs);
        let p2 = D::dpbusd(_mm256_setzero_si256(), w_u8, x2_qs);
        let p3 = D::dpbusd(_mm256_setzero_si256(), w_u8, x3_qs);

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), d_scale0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), d_scale1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), d_scale2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), d_scale3, acc3);

        corr0 = f32::mul_add(d_w * b0.d, (128 * b0.s) as f32, corr0);
        corr1 = f32::mul_add(d_w * b1.d, (128 * b1.s) as f32, corr1);
        corr2 = f32::mul_add(d_w * b2.d, (128 * b2.s) as f32, corr2);
        corr3 = f32::mul_add(d_w * b3.d, (128 * b3.s) as f32, corr3);
    }

    let mut tot0 = hsum256_ps(acc0) - corr0;
    let mut tot1 = hsum256_ps(acc1) - corr1;
    let mut tot2 = hsum256_ps(acc2) - corr2;
    let mut tot3 = hsum256_ps(acc3) - corr3;

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let qs_w = w_ptr.add(b_offset + 2);

        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;

        for i in 0..rem {
            let qw = *qs_w.add(i) as i8 as i32;
            s0 += qw * (x0.get_unchecked(n_blocks).qs[i] as i32);
            s1 += qw * (x1.get_unchecked(n_blocks).qs[i] as i32);
            s2 += qw * (x2.get_unchecked(n_blocks).qs[i] as i32);
            s3 += qw * (x3.get_unchecked(n_blocks).qs[i] as i32);
        }

        tot0 += (d_w * x0.get_unchecked(n_blocks).d) * (s0 as f32);
        tot1 += (d_w * x1.get_unchecked(n_blocks).d) * (s1 as f32);
        tot2 += (d_w * x2.get_unchecked(n_blocks).d) * (s2 as f32);
        tot3 += (d_w * x3.get_unchecked(n_blocks).d) * (s3 as f32);
    }

    [tot0, tot1, tot2, tot3]
}}

/// AVX-512 variant (enterable only when `has_avx512vnni_vl()` is true).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_4tok_vnni(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and matching `w_bytes`/`x0..x3` lengths.
    unsafe {
    vec_dot_q8_0_q8_1_4tok_vnni_body::<EvexVnni256>(w_bytes, x0, x1, x2, x3, cols)
}}

/// VEX-encoded AVX2+AVX-VNNI alternate path (Intel 12th-15th Gen CPUs without AVX-512VL).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_4tok_vnni_vex(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-VNNI+AVX2+FMA+F16C and matching `w_bytes`/`x0..x3` lengths.
    unsafe {
    vec_dot_q8_0_q8_1_4tok_vnni_body::<VexVnni256>(w_bytes, x0, x1, x2, x3, cols)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_q8_1_4tok_avx2(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching `w_bytes`/`x0..x3` lengths.
    unsafe {
    let n_blocks = cols / 32;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let w_ptr = w_bytes.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));

        let b0 = x0.get_unchecked(b);
        let b1 = x1.get_unchecked(b);
        let b2 = x2.get_unchecked(b);
        let b3 = x3.get_unchecked(b);

        let d_scale0 = _mm256_set1_ps(d_w * b0.d);
        let d_scale1 = _mm256_set1_ps(d_w * b1.d);
        let d_scale2 = _mm256_set1_ps(d_w * b2.d);
        let d_scale3 = _mm256_set1_ps(d_w * b3.d);

        let w_qs = _mm256_loadu_si256(w_ptr.add(b_offset + 2) as *const __m256i);
        let (w_lo, w_hi) = avx2_i8x32_expand_i16(w_qs);

        let (x0_lo, x0_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i));
        let (x1_lo, x1_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i));
        let (x2_lo, x2_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(b2.qs.as_ptr() as *const __m256i));
        let (x3_lo, x3_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(b3.qs.as_ptr() as *const __m256i));

        let p0 = avx2_dot_i16_pair_i32(w_lo, w_hi, x0_lo, x0_hi);
        let p1 = avx2_dot_i16_pair_i32(w_lo, w_hi, x1_lo, x1_hi);
        let p2 = avx2_dot_i16_pair_i32(w_lo, w_hi, x2_lo, x2_hi);
        let p3 = avx2_dot_i16_pair_i32(w_lo, w_hi, x3_lo, x3_hi);

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), d_scale0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), d_scale1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), d_scale2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), d_scale3, acc3);
    }

    let mut tot0 = hsum256_ps(acc0);
    let mut tot1 = hsum256_ps(acc1);
    let mut tot2 = hsum256_ps(acc2);
    let mut tot3 = hsum256_ps(acc3);

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_w_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_w_f16 as i32)));
        let qs_w = w_ptr.add(b_offset + 2);

        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;

        for i in 0..rem {
            let qw = *qs_w.add(i) as i8 as i32;
            s0 += qw * (x0.get_unchecked(n_blocks).qs[i] as i32);
            s1 += qw * (x1.get_unchecked(n_blocks).qs[i] as i32);
            s2 += qw * (x2.get_unchecked(n_blocks).qs[i] as i32);
            s3 += qw * (x3.get_unchecked(n_blocks).qs[i] as i32);
        }

        tot0 += (d_w * x0.get_unchecked(n_blocks).d) * (s0 as f32);
        tot1 += (d_w * x1.get_unchecked(n_blocks).d) * (s1 as f32);
        tot2 += (d_w * x2.get_unchecked(n_blocks).d) * (s2 as f32);
        tot3 += (d_w * x3.get_unchecked(n_blocks).d) * (s3 as f32);
    }

    [tot0, tot1, tot2, tot3]
}}

fn vec_dot_q8_0_q8_1_4tok_scalar(
    w_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [f32; 4] {
    [
        vec_dot_q8_0_q8_1_scalar(w_bytes, x0, cols),
        vec_dot_q8_0_q8_1_scalar(w_bytes, x1, cols),
        vec_dot_q8_0_q8_1_scalar(w_bytes, x2, cols),
        vec_dot_q8_0_q8_1_scalar(w_bytes, x3, cols),
    ]
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for Q8_0 weights against Q8_1 activations.
/// Uses AVX-512 VNNI `_mm256_dpbusd_epi32` (or AVX2 `vpmaddubsw`) to perform 384 integer MACs per block iteration.
pub fn gemm_ukernel_q8_0_q8_1_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    let n_blocks = cols.div_ceil(32);
    let w_req = n_blocks.checked_mul(34).expect("gemm_ukernel_q8_0_q8_1_3r_4t: cols overflow");
    assert!(
        w0_bytes.len() >= w_req
            && w1_bytes.len() >= w_req
            && w2_bytes.len() >= w_req,
        "w_bytes length smaller than required for Q8_0 ukernel"
    );
    assert!(
        x0.len() >= n_blocks && x1.len() >= n_blocks && x2.len() >= n_blocks && x3.len() >= n_blocks,
        "Activation dimension mismatch for Q8_1 ukernel"
    );
    #[cfg(target_arch = "x86_64")]
    {
        // On Zen 4, pure 256-bit VNNI (with AVX-512VL 32-register access) delivers peak dual-issue
        // throughput with zero cross-lane shuffle stalls. Route AVX-512 VNNI targets here.
crate::simd_dispatch!(has_avx512vnni_vl() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_3r_4t_vnni(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols));
        // AVX-VNNI-only CPUs (Intel 12th-15th Gen, no AVX-512VL) must take the VEX-encoded path
        // so they never execute code compiled with avx512 features (SIGILL hazard).
crate::simd_dispatch!(has_avxvnni() && has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_3r_4t_vnni_vex(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols));
crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols));
    }
    gemm_ukernel_q8_0_q8_1_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols)
}

/// AVX-512 VNNI 3-row x 4-token `Q8_0` x `Q8_1` GEMM microkernel.
///
/// # Safety
///
/// Caller ensures AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are available, and `w0_bytes..w2_bytes` and `x0..x3` cover at least `cols / 32` quantized
/// blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_q8_1_3r_4t_vnni512(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and matching Q8_0 / `BlockQ8_1` lengths.
    unsafe {
    gemm_ukernel_q8_0_q8_1_3r_4t_vnni(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols)
}}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller ensures the target CPU features required by D, FMA, and F16C are enabled, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_3r_4t_vnni_body<D: Dpbusd256>(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees `D`'s VNNI CPU features and matching Q8_0 / `BlockQ8_1` lengths.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    // Per-(row, token) scalar XOR-bias correction accumulators (the
    // dpbusd lanes carry dot_j + 128*s_j; subtract 128*s*d_r*dx_t once per block).
    let mut corr = [[0.0f32; 4]; 3];

    let v80 = _mm256_set1_epi8(0x80u8 as i8);

    let w0_ptr = w0_bytes.as_ptr();
    let w1_ptr = w1_bytes.as_ptr();
    let w2_ptr = w2_bytes.as_ptr();

    let n_pairs = n_blocks / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let b1 = b0 + 1;
        let b0_offset = b0 * 34;
        let b1_offset = b1 * 34;

        // Software prefetch weights 4 blocks ahead (136 bytes).
        // Use wrapping_add: on the final blocks of the final tensor row the
        // prefetch address can exceed the mmap allocation; `ptr::add` would form an
        // out-of-bounds pointer via getelementptr inbounds (LLVM UB). Prefetch is a hint,
        // so a wrapped pointer is harmless but must not claim in-bounds provenance.
        _mm_prefetch(w0_ptr.wrapping_add(b0_offset + 136) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w1_ptr.wrapping_add(b0_offset + 136) as *const i8, _MM_HINT_T0);
        _mm_prefetch(w2_ptr.wrapping_add(b0_offset + 136) as *const i8, _MM_HINT_T0);

        // Scales for block 0
        let d0_f16_0 = u16::from_le_bytes([*w0_ptr.add(b0_offset), *w0_ptr.add(b0_offset + 1)]);
        let d1_f16_0 = u16::from_le_bytes([*w1_ptr.add(b0_offset), *w1_ptr.add(b0_offset + 1)]);
        let d2_f16_0 = u16::from_le_bytes([*w2_ptr.add(b0_offset), *w2_ptr.add(b0_offset + 1)]);

        let d0_0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16_0 as i32)));
        let d1_0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16_0 as i32)));
        let d2_0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16_0 as i32)));

        let blk0_0 = x0.get_unchecked(b0);
        let blk1_0 = x1.get_unchecked(b0);
        let blk2_0 = x2.get_unchecked(b0);
        let blk3_0 = x3.get_unchecked(b0);

        let dx0_0 = blk0_0.d;
        let dx1_0 = blk1_0.d;
        let dx2_0 = blk2_0.d;
        let dx3_0 = blk3_0.d;

        // Weights & activations for block 0
        let w0_qs_0 = _mm256_loadu_si256(w0_ptr.add(b0_offset + 2) as *const __m256i);
        let w1_qs_0 = _mm256_loadu_si256(w1_ptr.add(b0_offset + 2) as *const __m256i);
        let w2_qs_0 = _mm256_loadu_si256(w2_ptr.add(b0_offset + 2) as *const __m256i);

        let w0_u8_0 = _mm256_xor_si256(w0_qs_0, v80);
        let w1_u8_0 = _mm256_xor_si256(w1_qs_0, v80);
        let w2_u8_0 = _mm256_xor_si256(w2_qs_0, v80);

        let x0_qs_0 = _mm256_loadu_si256(blk0_0.qs.as_ptr() as *const __m256i);
        let x1_qs_0 = _mm256_loadu_si256(blk1_0.qs.as_ptr() as *const __m256i);
        let x2_qs_0 = _mm256_loadu_si256(blk2_0.qs.as_ptr() as *const __m256i);
        let x3_qs_0 = _mm256_loadu_si256(blk3_0.qs.as_ptr() as *const __m256i);

        // VNNI for block 0 (zero sign instructions; zero-init accumulators -- the
        // +128*s XOR-bias term is corrected once per block via `corr`)
        let p00_0 = D::dpbusd(_mm256_setzero_si256(), w0_u8_0, x0_qs_0);
        let p01_0 = D::dpbusd(_mm256_setzero_si256(), w0_u8_0, x1_qs_0);
        let p02_0 = D::dpbusd(_mm256_setzero_si256(), w0_u8_0, x2_qs_0);
        let p03_0 = D::dpbusd(_mm256_setzero_si256(), w0_u8_0, x3_qs_0);

        let p10_0 = D::dpbusd(_mm256_setzero_si256(), w1_u8_0, x0_qs_0);
        let p11_0 = D::dpbusd(_mm256_setzero_si256(), w1_u8_0, x1_qs_0);
        let p12_0 = D::dpbusd(_mm256_setzero_si256(), w1_u8_0, x2_qs_0);
        let p13_0 = D::dpbusd(_mm256_setzero_si256(), w1_u8_0, x3_qs_0);

        let p20_0 = D::dpbusd(_mm256_setzero_si256(), w2_u8_0, x0_qs_0);
        let p21_0 = D::dpbusd(_mm256_setzero_si256(), w2_u8_0, x1_qs_0);
        let p22_0 = D::dpbusd(_mm256_setzero_si256(), w2_u8_0, x2_qs_0);
        let p23_0 = D::dpbusd(_mm256_setzero_si256(), w2_u8_0, x3_qs_0);

        // Scales for block 1
        let d0_f16_1 = u16::from_le_bytes([*w0_ptr.add(b1_offset), *w0_ptr.add(b1_offset + 1)]);
        let d1_f16_1 = u16::from_le_bytes([*w1_ptr.add(b1_offset), *w1_ptr.add(b1_offset + 1)]);
        let d2_f16_1 = u16::from_le_bytes([*w2_ptr.add(b1_offset), *w2_ptr.add(b1_offset + 1)]);

        let d0_1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16_1 as i32)));
        let d1_1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16_1 as i32)));
        let d2_1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16_1 as i32)));

        let blk0_1 = x0.get_unchecked(b1);
        let blk1_1 = x1.get_unchecked(b1);
        let blk2_1 = x2.get_unchecked(b1);
        let blk3_1 = x3.get_unchecked(b1);

        let dx0_1 = blk0_1.d;
        let dx1_1 = blk1_1.d;
        let dx2_1 = blk2_1.d;
        let dx3_1 = blk3_1.d;

        // Weights & activations for block 1
        let w0_qs_1 = _mm256_loadu_si256(w0_ptr.add(b1_offset + 2) as *const __m256i);
        let w1_qs_1 = _mm256_loadu_si256(w1_ptr.add(b1_offset + 2) as *const __m256i);
        let w2_qs_1 = _mm256_loadu_si256(w2_ptr.add(b1_offset + 2) as *const __m256i);

        let w0_u8_1 = _mm256_xor_si256(w0_qs_1, v80);
        let w1_u8_1 = _mm256_xor_si256(w1_qs_1, v80);
        let w2_u8_1 = _mm256_xor_si256(w2_qs_1, v80);

        let x0_qs_1 = _mm256_loadu_si256(blk0_1.qs.as_ptr() as *const __m256i);
        let x1_qs_1 = _mm256_loadu_si256(blk1_1.qs.as_ptr() as *const __m256i);
        let x2_qs_1 = _mm256_loadu_si256(blk2_1.qs.as_ptr() as *const __m256i);
        let x3_qs_1 = _mm256_loadu_si256(blk3_1.qs.as_ptr() as *const __m256i);

        // Software Pipelining: Alternate Integer VNNI (block 1, Port 0/1) with Float FMA (block 0, FP0/FP1)
        // Row 0 VNNI block 1
        let p00_1 = D::dpbusd(_mm256_setzero_si256(), w0_u8_1, x0_qs_1);
        let p01_1 = D::dpbusd(_mm256_setzero_si256(), w0_u8_1, x1_qs_1);
        let p02_1 = D::dpbusd(_mm256_setzero_si256(), w0_u8_1, x2_qs_1);
        let p03_1 = D::dpbusd(_mm256_setzero_si256(), w0_u8_1, x3_qs_1);

        // Row 0 FMA block 0
        c00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00_0), _mm256_set1_ps(d0_0 * dx0_0), c00);
        c01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01_0), _mm256_set1_ps(d0_0 * dx1_0), c01);
        c02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p02_0), _mm256_set1_ps(d0_0 * dx2_0), c02);
        c03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p03_0), _mm256_set1_ps(d0_0 * dx3_0), c03);

        // Row 1 VNNI block 1
        let p10_1 = D::dpbusd(_mm256_setzero_si256(), w1_u8_1, x0_qs_1);
        let p11_1 = D::dpbusd(_mm256_setzero_si256(), w1_u8_1, x1_qs_1);
        let p12_1 = D::dpbusd(_mm256_setzero_si256(), w1_u8_1, x2_qs_1);
        let p13_1 = D::dpbusd(_mm256_setzero_si256(), w1_u8_1, x3_qs_1);

        // Row 1 FMA block 0
        c10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10_0), _mm256_set1_ps(d1_0 * dx0_0), c10);
        c11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11_0), _mm256_set1_ps(d1_0 * dx1_0), c11);
        c12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p12_0), _mm256_set1_ps(d1_0 * dx2_0), c12);
        c13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p13_0), _mm256_set1_ps(d1_0 * dx3_0), c13);

        // Row 2 VNNI block 1
        let p20_1 = D::dpbusd(_mm256_setzero_si256(), w2_u8_1, x0_qs_1);
        let p21_1 = D::dpbusd(_mm256_setzero_si256(), w2_u8_1, x1_qs_1);
        let p22_1 = D::dpbusd(_mm256_setzero_si256(), w2_u8_1, x2_qs_1);
        let p23_1 = D::dpbusd(_mm256_setzero_si256(), w2_u8_1, x3_qs_1);

        // Row 2 FMA block 0
        c20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p20_0), _mm256_set1_ps(d2_0 * dx0_0), c20);
        c21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p21_0), _mm256_set1_ps(d2_0 * dx1_0), c21);
        c22 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p22_0), _mm256_set1_ps(d2_0 * dx2_0), c22);
        c23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p23_0), _mm256_set1_ps(d2_0 * dx3_0), c23);

        // XOR-bias corrections for block 0
        corr[0][0] = f32::mul_add(d0_0 * dx0_0, (128 * blk0_0.s) as f32, corr[0][0]);
        corr[0][1] = f32::mul_add(d0_0 * dx1_0, (128 * blk1_0.s) as f32, corr[0][1]);
        corr[0][2] = f32::mul_add(d0_0 * dx2_0, (128 * blk2_0.s) as f32, corr[0][2]);
        corr[0][3] = f32::mul_add(d0_0 * dx3_0, (128 * blk3_0.s) as f32, corr[0][3]);
        corr[1][0] = f32::mul_add(d1_0 * dx0_0, (128 * blk0_0.s) as f32, corr[1][0]);
        corr[1][1] = f32::mul_add(d1_0 * dx1_0, (128 * blk1_0.s) as f32, corr[1][1]);
        corr[1][2] = f32::mul_add(d1_0 * dx2_0, (128 * blk2_0.s) as f32, corr[1][2]);
        corr[1][3] = f32::mul_add(d1_0 * dx3_0, (128 * blk3_0.s) as f32, corr[1][3]);
        corr[2][0] = f32::mul_add(d2_0 * dx0_0, (128 * blk0_0.s) as f32, corr[2][0]);
        corr[2][1] = f32::mul_add(d2_0 * dx1_0, (128 * blk1_0.s) as f32, corr[2][1]);
        corr[2][2] = f32::mul_add(d2_0 * dx2_0, (128 * blk2_0.s) as f32, corr[2][2]);
        corr[2][3] = f32::mul_add(d2_0 * dx3_0, (128 * blk3_0.s) as f32, corr[2][3]);

        // FMAs for block 1
        c00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00_1), _mm256_set1_ps(d0_1 * dx0_1), c00);
        c01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01_1), _mm256_set1_ps(d0_1 * dx1_1), c01);
        c02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p02_1), _mm256_set1_ps(d0_1 * dx2_1), c02);
        c03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p03_1), _mm256_set1_ps(d0_1 * dx3_1), c03);

        c10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10_1), _mm256_set1_ps(d1_1 * dx0_1), c10);
        c11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11_1), _mm256_set1_ps(d1_1 * dx1_1), c11);
        c12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p12_1), _mm256_set1_ps(d1_1 * dx2_1), c12);
        c13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p13_1), _mm256_set1_ps(d1_1 * dx3_1), c13);

        c20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p20_1), _mm256_set1_ps(d2_1 * dx0_1), c20);
        c21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p21_1), _mm256_set1_ps(d2_1 * dx1_1), c21);
        c22 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p22_1), _mm256_set1_ps(d2_1 * dx2_1), c22);
        c23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p23_1), _mm256_set1_ps(d2_1 * dx3_1), c23);

        // XOR-bias corrections for block 1
        corr[0][0] = f32::mul_add(d0_1 * dx0_1, (128 * blk0_1.s) as f32, corr[0][0]);
        corr[0][1] = f32::mul_add(d0_1 * dx1_1, (128 * blk1_1.s) as f32, corr[0][1]);
        corr[0][2] = f32::mul_add(d0_1 * dx2_1, (128 * blk2_1.s) as f32, corr[0][2]);
        corr[0][3] = f32::mul_add(d0_1 * dx3_1, (128 * blk3_1.s) as f32, corr[0][3]);
        corr[1][0] = f32::mul_add(d1_1 * dx0_1, (128 * blk0_1.s) as f32, corr[1][0]);
        corr[1][1] = f32::mul_add(d1_1 * dx1_1, (128 * blk1_1.s) as f32, corr[1][1]);
        corr[1][2] = f32::mul_add(d1_1 * dx2_1, (128 * blk2_1.s) as f32, corr[1][2]);
        corr[1][3] = f32::mul_add(d1_1 * dx3_1, (128 * blk3_1.s) as f32, corr[1][3]);
        corr[2][0] = f32::mul_add(d2_1 * dx0_1, (128 * blk0_1.s) as f32, corr[2][0]);
        corr[2][1] = f32::mul_add(d2_1 * dx1_1, (128 * blk1_1.s) as f32, corr[2][1]);
        corr[2][2] = f32::mul_add(d2_1 * dx2_1, (128 * blk2_1.s) as f32, corr[2][2]);
        corr[2][3] = f32::mul_add(d2_1 * dx3_1, (128 * blk3_1.s) as f32, corr[2][3]);
    }

    // Remainder single block if n_blocks is odd
    if (n_blocks % 2) != 0 {
        let b = n_blocks - 1;
        let b_offset = b * 34;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let blk0 = x0.get_unchecked(b);
        let blk1 = x1.get_unchecked(b);
        let blk2 = x2.get_unchecked(b);
        let blk3 = x3.get_unchecked(b);

        let dx0 = blk0.d;
        let dx1 = blk1.d;
        let dx2 = blk2.d;
        let dx3 = blk3.d;

        let w0_qs = _mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i);
        let w1_qs = _mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i);
        let w2_qs = _mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i);

        let w0_u8 = _mm256_xor_si256(w0_qs, v80);
        let w1_u8 = _mm256_xor_si256(w1_qs, v80);
        let w2_u8 = _mm256_xor_si256(w2_qs, v80);

        let x0_qs = _mm256_loadu_si256(blk0.qs.as_ptr() as *const __m256i);
        let x1_qs = _mm256_loadu_si256(blk1.qs.as_ptr() as *const __m256i);
        let x2_qs = _mm256_loadu_si256(blk2.qs.as_ptr() as *const __m256i);
        let x3_qs = _mm256_loadu_si256(blk3.qs.as_ptr() as *const __m256i);

        let p00 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x0_qs);
        let p01 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x1_qs);
        let p02 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x2_qs);
        let p03 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x3_qs);

        c00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(d0 * dx0), c00);
        c01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(d0 * dx1), c01);
        c02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p02), _mm256_set1_ps(d0 * dx2), c02);
        c03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p03), _mm256_set1_ps(d0 * dx3), c03);

        let p10 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x0_qs);
        let p11 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x1_qs);
        let p12 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x2_qs);
        let p13 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x3_qs);

        c10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(d1 * dx0), c10);
        c11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(d1 * dx1), c11);
        c12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p12), _mm256_set1_ps(d1 * dx2), c12);
        c13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p13), _mm256_set1_ps(d1 * dx3), c13);

        let p20 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x0_qs);
        let p21 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x1_qs);
        let p22 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x2_qs);
        let p23 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x3_qs);

        c20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p20), _mm256_set1_ps(d2 * dx0), c20);
        c21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p21), _mm256_set1_ps(d2 * dx1), c21);
        c22 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p22), _mm256_set1_ps(d2 * dx2), c22);
        c23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p23), _mm256_set1_ps(d2 * dx3), c23);

        // XOR-bias correction for the odd remainder block
        corr[0][0] = f32::mul_add(d0 * dx0, (128 * blk0.s) as f32, corr[0][0]);
        corr[0][1] = f32::mul_add(d0 * dx1, (128 * blk1.s) as f32, corr[0][1]);
        corr[0][2] = f32::mul_add(d0 * dx2, (128 * blk2.s) as f32, corr[0][2]);
        corr[0][3] = f32::mul_add(d0 * dx3, (128 * blk3.s) as f32, corr[0][3]);
        corr[1][0] = f32::mul_add(d1 * dx0, (128 * blk0.s) as f32, corr[1][0]);
        corr[1][1] = f32::mul_add(d1 * dx1, (128 * blk1.s) as f32, corr[1][1]);
        corr[1][2] = f32::mul_add(d1 * dx2, (128 * blk2.s) as f32, corr[1][2]);
        corr[1][3] = f32::mul_add(d1 * dx3, (128 * blk3.s) as f32, corr[1][3]);
        corr[2][0] = f32::mul_add(d2 * dx0, (128 * blk0.s) as f32, corr[2][0]);
        corr[2][1] = f32::mul_add(d2 * dx1, (128 * blk1.s) as f32, corr[2][1]);
        corr[2][2] = f32::mul_add(d2 * dx2, (128 * blk2.s) as f32, corr[2][2]);
        corr[2][3] = f32::mul_add(d2 * dx3, (128 * blk3.s) as f32, corr[2][3]);
    }

    let mut out = [
        [hsum256_ps(c00) - corr[0][0], hsum256_ps(c01) - corr[0][1], hsum256_ps(c02) - corr[0][2], hsum256_ps(c03) - corr[0][3]],
        [hsum256_ps(c10) - corr[1][0], hsum256_ps(c11) - corr[1][1], hsum256_ps(c12) - corr[1][2], hsum256_ps(c13) - corr[1][3]],
        [hsum256_ps(c20) - corr[2][0], hsum256_ps(c21) - corr[2][1], hsum256_ps(c22) - corr[2][2], hsum256_ps(c23) - corr[2][3]],
    ];

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;

        let d0 = f16_to_f32(u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]));
        let d1 = f16_to_f32(u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]));
        let d2 = f16_to_f32(u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]));

        let qs0 = w0_ptr.add(b_offset + 2);
        let qs1 = w1_ptr.add(b_offset + 2);
        let qs2 = w2_ptr.add(b_offset + 2);

        let dx0 = x0.get_unchecked(n_blocks).d;
        let dx1 = x1.get_unchecked(n_blocks).d;
        let dx2 = x2.get_unchecked(n_blocks).d;
        let dx3 = x3.get_unchecked(n_blocks).d;

        for i in 0..rem {
            let qw0 = *qs0.add(i) as i8 as i32;
            let qw1 = *qs1.add(i) as i8 as i32;
            let qw2 = *qs2.add(i) as i8 as i32;

            let qx0 = x0.get_unchecked(n_blocks).qs[i] as i32;
            let qx1 = x1.get_unchecked(n_blocks).qs[i] as i32;
            let qx2 = x2.get_unchecked(n_blocks).qs[i] as i32;
            let qx3 = x3.get_unchecked(n_blocks).qs[i] as i32;

            out[0][0] += (d0 * dx0) * (qw0 * qx0) as f32;
            out[0][1] += (d0 * dx1) * (qw0 * qx1) as f32;
            out[0][2] += (d0 * dx2) * (qw0 * qx2) as f32;
            out[0][3] += (d0 * dx3) * (qw0 * qx3) as f32;

            out[1][0] += (d1 * dx0) * (qw1 * qx0) as f32;
            out[1][1] += (d1 * dx1) * (qw1 * qx1) as f32;
            out[1][2] += (d1 * dx2) * (qw1 * qx2) as f32;
            out[1][3] += (d1 * dx3) * (qw1 * qx3) as f32;

            out[2][0] += (d2 * dx0) * (qw2 * qx0) as f32;
            out[2][1] += (d2 * dx1) * (qw2 * qx1) as f32;
            out[2][2] += (d2 * dx2) * (qw2 * qx2) as f32;
            out[2][3] += (d2 * dx3) * (qw2 * qx3) as f32;
        }
    }

    out
}}

/// AVX-512 VNNI variant (enterable only when `has_avx512vnni_vl()` is true).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
// SAFETY: Caller ensures AVX-512F/VNNI/BW/VL, FMA, and F16C are available, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_3r_4t_vnni(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and matching Q8_0 / `BlockQ8_1` lengths.
    unsafe {
    gemm_ukernel_q8_0_q8_1_3r_4t_vnni_body::<EvexVnni256>(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols)
}}

/// VEX-encoded AVX2+AVX-VNNI alternate path (Intel 12th-15th Gen CPUs without AVX-512VL).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
// SAFETY: Caller ensures AVX-VNNI, AVX2, FMA, and F16C are available, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_3r_4t_vnni_vex(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX-VNNI+AVX2+FMA+F16C and matching Q8_0 / `BlockQ8_1` lengths.
    unsafe {
    gemm_ukernel_q8_0_q8_1_3r_4t_vnni_body::<VexVnni256>(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3, cols)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller ensures AVX2, FMA, and F16C are available, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching Q8_0 / `BlockQ8_1` lengths.
    unsafe {
    let n_blocks = cols / 32;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    // Sign-extend i8 -> i16 before pmaddwd so full-range i8*i8 pairs never saturate i16.
    let w0_ptr = w0_bytes.as_ptr();
    let w1_ptr = w1_bytes.as_ptr();
    let w2_ptr = w2_bytes.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let blk0 = x0.get_unchecked(b);
        let blk1 = x1.get_unchecked(b);
        let blk2 = x2.get_unchecked(b);
        let blk3 = x3.get_unchecked(b);

        let dx0 = blk0.d;
        let dx1 = blk1.d;
        let dx2 = blk2.d;
        let dx3 = blk3.d;

        let (w0_lo, w0_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i));
        let (w1_lo, w1_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i));
        let (w2_lo, w2_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i));

        let (x0_lo, x0_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(blk0.qs.as_ptr() as *const __m256i));
        let (x1_lo, x1_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(blk1.qs.as_ptr() as *const __m256i));
        let (x2_lo, x2_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(blk2.qs.as_ptr() as *const __m256i));
        let (x3_lo, x3_hi) = avx2_i8x32_expand_i16(_mm256_loadu_si256(blk3.qs.as_ptr() as *const __m256i));

        // Row 0 vs 4 tokens
        let p00 = avx2_dot_i16_pair_i32(w0_lo, w0_hi, x0_lo, x0_hi);
        let p01 = avx2_dot_i16_pair_i32(w0_lo, w0_hi, x1_lo, x1_hi);
        let p02 = avx2_dot_i16_pair_i32(w0_lo, w0_hi, x2_lo, x2_hi);
        let p03 = avx2_dot_i16_pair_i32(w0_lo, w0_hi, x3_lo, x3_hi);

        c00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(d0 * dx0), c00);
        c01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(d0 * dx1), c01);
        c02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p02), _mm256_set1_ps(d0 * dx2), c02);
        c03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p03), _mm256_set1_ps(d0 * dx3), c03);

        // Row 1 vs 4 tokens
        let p10 = avx2_dot_i16_pair_i32(w1_lo, w1_hi, x0_lo, x0_hi);
        let p11 = avx2_dot_i16_pair_i32(w1_lo, w1_hi, x1_lo, x1_hi);
        let p12 = avx2_dot_i16_pair_i32(w1_lo, w1_hi, x2_lo, x2_hi);
        let p13 = avx2_dot_i16_pair_i32(w1_lo, w1_hi, x3_lo, x3_hi);

        c10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(d1 * dx0), c10);
        c11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(d1 * dx1), c11);
        c12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p12), _mm256_set1_ps(d1 * dx2), c12);
        c13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p13), _mm256_set1_ps(d1 * dx3), c13);

        // Row 2 vs 4 tokens
        let p20 = avx2_dot_i16_pair_i32(w2_lo, w2_hi, x0_lo, x0_hi);
        let p21 = avx2_dot_i16_pair_i32(w2_lo, w2_hi, x1_lo, x1_hi);
        let p22 = avx2_dot_i16_pair_i32(w2_lo, w2_hi, x2_lo, x2_hi);
        let p23 = avx2_dot_i16_pair_i32(w2_lo, w2_hi, x3_lo, x3_hi);

        c20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p20), _mm256_set1_ps(d2 * dx0), c20);
        c21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p21), _mm256_set1_ps(d2 * dx1), c21);
        c22 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p22), _mm256_set1_ps(d2 * dx2), c22);
        c23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p23), _mm256_set1_ps(d2 * dx3), c23);
    }

    let mut out = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;

        let d0 = f16_to_f32(u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]));
        let d1 = f16_to_f32(u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]));
        let d2 = f16_to_f32(u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]));

        let qs0 = w0_ptr.add(b_offset + 2);
        let qs1 = w1_ptr.add(b_offset + 2);
        let qs2 = w2_ptr.add(b_offset + 2);

        let dx0 = x0.get_unchecked(n_blocks).d;
        let dx1 = x1.get_unchecked(n_blocks).d;
        let dx2 = x2.get_unchecked(n_blocks).d;
        let dx3 = x3.get_unchecked(n_blocks).d;

        for i in 0..rem {
            let qw0 = *qs0.add(i) as i8 as i32;
            let qw1 = *qs1.add(i) as i8 as i32;
            let qw2 = *qs2.add(i) as i8 as i32;

            let qx0 = x0.get_unchecked(n_blocks).qs[i] as i32;
            let qx1 = x1.get_unchecked(n_blocks).qs[i] as i32;
            let qx2 = x2.get_unchecked(n_blocks).qs[i] as i32;
            let qx3 = x3.get_unchecked(n_blocks).qs[i] as i32;

            out[0][0] += (d0 * dx0) * (qw0 * qx0) as f32;
            out[0][1] += (d0 * dx1) * (qw0 * qx1) as f32;
            out[0][2] += (d0 * dx2) * (qw0 * qx2) as f32;
            out[0][3] += (d0 * dx3) * (qw0 * qx3) as f32;

            out[1][0] += (d1 * dx0) * (qw1 * qx0) as f32;
            out[1][1] += (d1 * dx1) * (qw1 * qx1) as f32;
            out[1][2] += (d1 * dx2) * (qw1 * qx2) as f32;
            out[1][3] += (d1 * dx3) * (qw1 * qx3) as f32;

            out[2][0] += (d2 * dx0) * (qw2 * qx0) as f32;
            out[2][1] += (d2 * dx1) * (qw2 * qx1) as f32;
            out[2][2] += (d2 * dx2) * (qw2 * qx2) as f32;
            out[2][3] += (d2 * dx3) * (qw2 * qx3) as f32;
        }
    }

    out
}}

fn gemm_ukernel_q8_0_q8_1_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 3] {
    [
        vec_dot_q8_0_q8_1_4tok_scalar(w0_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok_scalar(w1_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok_scalar(w2_bytes, x0, x1, x2, x3, cols),
    ]
}

/// 2D Register-tiled micro-kernel (MR=4 rows, NR=4 tokens) for Q8_0 weights against Q8_1 activations.
/// Uses 16 YMM accumulators on Zen 4 with AVX-512 VNNI `_mm256_dpbusd_epi32`.
/// Delivers zero-register-spill execution, 25% fewer activation loads, and zero remainder rows for dims 2560, 6912, 1024.
pub fn gemm_ukernel_q8_0_q8_1_4r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    let n_blocks = cols.div_ceil(32);
    let w_req = n_blocks.checked_mul(34).expect("gemm_ukernel_q8_0_q8_1_4r_4t: cols overflow");
    assert!(
        w0_bytes.len() >= w_req
            && w1_bytes.len() >= w_req
            && w2_bytes.len() >= w_req
            && w3_bytes.len() >= w_req,
        "w_bytes length smaller than required for Q8_0 ukernel 4r_4t"
    );
    assert!(
        x0.len() >= n_blocks && x1.len() >= n_blocks && x2.len() >= n_blocks && x3.len() >= n_blocks,
        "Activation dimension mismatch for Q8_1 ukernel 4r_4t"
    );
    #[cfg(target_arch = "x86_64")]
    {
        // External (non-tile) callers of the safe wrapper keep the historical
        // always-T0 software prefetch (conditional prefetch tuning is applied by
        // compute_gemm_tile via gemm_ukernel_q8_0_q8_1_4r_4t_fast).
crate::simd_dispatch!(has_avx512vnni_vl() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_4r_4t_vnni(w0_bytes, w1_bytes, w2_bytes, w3_bytes, x0, x1, x2, x3, cols, _MM_HINT_T0));
crate::simd_dispatch!(has_avxvnni() && has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw(w0_bytes.as_ptr(), w1_bytes.as_ptr(), w2_bytes.as_ptr(), w3_bytes.as_ptr(), x0, x1, x2, x3, cols, _MM_HINT_T0));
crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_q8_1_4r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, w3_bytes, x0, x1, x2, x3, cols));
    }
    gemm_ukernel_q8_0_q8_1_4r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, w3_bytes, x0, x1, x2, x3, cols)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) const fn pf_hint_to_mode(pf_hint: i32) -> u8 {
    if pf_hint < 0 {
        0
    } else if pf_hint == _MM_HINT_NTA {
        2
    } else {
        1
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller ensures the target CPU features required by D, FMA, and F16C are enabled, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni_body<D: Dpbusd256, const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    // SAFETY: Caller guarantees `D`'s VNNI CPU features and valid raw Q8_0 weight pointers for `cols`.
    unsafe {
    let n_blocks = cols / 32;

    // Horizontal-first XMM accumulation. The previous scheme kept 16 YMM
    // f32 accumulators and, for EVERY 32-element K-block, spilled 4 packed
    // weight scales to a stack array, reloaded 16 scalars, and executed
    // 16x vcvtdq2ps + 16x vbroadcastss + 16x vfmadd231ps. Keeping `d_vec` in a
    // single XMM register avoids stack spills and, per token, horizontally reduces
    // the 4 weight rows' i32 dot products into ONE 4-lane XMM (lane r = row r)
    // via a 3-vphaddd pair tree, applies the -128*s XOR-bias correction (linear
    // across lanes, integer-exact) in the same XMM, converts once
    // (4x vcvtdq2ps per block instead of 16x) and FMAs with d_vec * dx_t into 4
    // XMM accumulators (4x vfmadd231ps per block instead of 16x). Cuts the
    // non-VNNI inner-loop instructions ~3x and drops per-block stack roundtrips.
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();

    let v80 = _mm256_set1_epi8(0x80u8 as i8);
    let w_ptrs = [w0_ptr, w1_ptr, w2_ptr, w3_ptr];

    for b in 0..n_blocks {
        let b_offset = b * 34;

        // Software prefetch weights 4 blocks ahead (136 bytes).
        // Use wrapping_add: on the final blocks of the final tensor row the
        // prefetch address can exceed the mmap allocation; `ptr::add` would form an
        // out-of-bounds pointer via getelementptr inbounds (LLVM UB). Prefetch is a hint,
        // so a wrapped pointer is harmless but must not claim in-bounds provenance.
        // Conditional WeightPrefetch: pf_hint selects the strategy --
        // -1 = None (the 4 weight rows are already L1D-resident from the previous
        // token block; issuing prefetcht0 here would be redundant), _MM_HINT_T0 =
        // TemporalL1 (first token block of a row block, or large-K re-streams),
        // _MM_HINT_NTA = NonTemporal (weights are read strictly once; bypass L2
        // so they do not displace hot activations -- single-query / sliced path).
        // (_mm_prefetch requires a constant strategy, so the three strategies are
        // separate arms; the branch is loop-invariant and perfectly predicted.)
        if PF_MODE == 1 {
            for &wp in &w_ptrs {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_T0);
            }
        } else if PF_MODE == 2 {
            for &wp in &w_ptrs {
                _mm_prefetch(wp.wrapping_add(b_offset + 136) as *const i8, _MM_HINT_NTA);
            }
        }

        // Activation stream prefetch: with the rb-outer/b-inner loop
        // order the 4 weight rows are the L1D-resident operand while the four
        // token stripes stream from L2 (~205 KB per NC chunk); prefetch each
        // token's K-blocks ~160 bytes (4 blocks) ahead so the raw L2 latency
        // cannot stall the first dpbusd iterations of the next block.
        _mm_prefetch(
            (x0.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1>()) as *const i8,
            _MM_HINT_T0,
        );
        _mm_prefetch(
            (x1.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1>()) as *const i8,
            _MM_HINT_T0,
        );
        _mm_prefetch(
            (x2.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1>()) as *const i8,
            _MM_HINT_T0,
        );
        _mm_prefetch(
            (x3.as_ptr() as *const u8).wrapping_add((b + 4) * std::mem::size_of::<BlockQ8_1>()) as *const i8,
            _MM_HINT_T0,
        );

        // Scales for this K-block: pack the 4 rows' F16 scales into one XMM and
        // keep it in a register for the whole block (no stack spill).
        let dw0 = (w0_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let dw1 = (w1_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let dw2 = (w2_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let dw3 = (w3_ptr.add(b_offset) as *const u16).read_unaligned() as u64;
        let packed = dw0 | (dw1 << 16) | (dw2 << 32) | (dw3 << 48);
        let d_vec = _mm_cvtph_ps(_mm_cvtsi64_si128(packed as i64));

        let bx0 = x0.get_unchecked(b);
        let bx1 = x1.get_unchecked(b);
        let bx2 = x2.get_unchecked(b);
        let bx3 = x3.get_unchecked(b);

        // 16 zero-initialized VNNI dot products: each lane carries
        // dot_j + 128*s_j; the horizontal reduction below folds the bias into a
        // single -128*s correction per token.
        let w0_u8 = _mm256_xor_si256(
            _mm256_loadu_si256(w0_ptr.add(b_offset + 2) as *const __m256i),
            v80,
        );
        let w1_u8 = _mm256_xor_si256(
            _mm256_loadu_si256(w1_ptr.add(b_offset + 2) as *const __m256i),
            v80,
        );
        let w2_u8 = _mm256_xor_si256(
            _mm256_loadu_si256(w2_ptr.add(b_offset + 2) as *const __m256i),
            v80,
        );
        let w3_u8 = _mm256_xor_si256(
            _mm256_loadu_si256(w3_ptr.add(b_offset + 2) as *const __m256i),
            v80,
        );

        let x0_qs = _mm256_loadu_si256(bx0.qs.as_ptr() as *const __m256i);
        let x1_qs = _mm256_loadu_si256(bx1.qs.as_ptr() as *const __m256i);
        let x2_qs = _mm256_loadu_si256(bx2.qs.as_ptr() as *const __m256i);
        let x3_qs = _mm256_loadu_si256(bx3.qs.as_ptr() as *const __m256i);

        let p00 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x0_qs);
        let p01 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x1_qs);
        let p02 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x2_qs);
        let p03 = D::dpbusd(_mm256_setzero_si256(), w0_u8, x3_qs);

        let p10 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x0_qs);
        let p11 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x1_qs);
        let p12 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x2_qs);
        let p13 = D::dpbusd(_mm256_setzero_si256(), w1_u8, x3_qs);

        let p20 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x0_qs);
        let p21 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x1_qs);
        let p22 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x2_qs);
        let p23 = D::dpbusd(_mm256_setzero_si256(), w2_u8, x3_qs);

        let p30 = D::dpbusd(_mm256_setzero_si256(), w3_u8, x0_qs);
        let p31 = D::dpbusd(_mm256_setzero_si256(), w3_u8, x1_qs);
        let p32 = D::dpbusd(_mm256_setzero_si256(), w3_u8, x2_qs);
        let p33 = D::dpbusd(_mm256_setzero_si256(), w3_u8, x3_qs);

        // Token 0: horizontal pair-tree reduction of rows 0..3.
        // hadd(hadd(p0,p1), hadd(p2,p3)) = [sum(p0 lo) | sum(p1 lo) | sum(p2 lo) | sum(p3 lo) //
        //                                    sum(p0 hi) | sum(p1 hi) | sum(p2 hi) | sum(p3 hi)]
        // adding the two 128-bit halves yields [sum(p0), sum(p1), sum(p2), sum(p3)] (lane r = row r).
        let q0 = _mm256_hadd_epi32(_mm256_hadd_epi32(p00, p10), _mm256_hadd_epi32(p20, p30));
        let it0 = _mm_sub_epi32(
            _mm_add_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1)),
            _mm_set1_epi32(128 * bx0.s),
        );
        acc0 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(it0),
            _mm_mul_ps(d_vec, _mm_set1_ps(bx0.d)),
            acc0,
        );

        // Token 1
        let q1 = _mm256_hadd_epi32(_mm256_hadd_epi32(p01, p11), _mm256_hadd_epi32(p21, p31));
        let it1 = _mm_sub_epi32(
            _mm_add_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1)),
            _mm_set1_epi32(128 * bx1.s),
        );
        acc1 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(it1),
            _mm_mul_ps(d_vec, _mm_set1_ps(bx1.d)),
            acc1,
        );

        // Token 2
        let q2 = _mm256_hadd_epi32(_mm256_hadd_epi32(p02, p12), _mm256_hadd_epi32(p22, p32));
        let it2 = _mm_sub_epi32(
            _mm_add_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1)),
            _mm_set1_epi32(128 * bx2.s),
        );
        acc2 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(it2),
            _mm_mul_ps(d_vec, _mm_set1_ps(bx2.d)),
            acc2,
        );

        // Token 3
        let q3 = _mm256_hadd_epi32(_mm256_hadd_epi32(p03, p13), _mm256_hadd_epi32(p23, p33));
        let it3 = _mm_sub_epi32(
            _mm_add_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1)),
            _mm_set1_epi32(128 * bx3.s),
        );
        acc3 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(it3),
            _mm_mul_ps(d_vec, _mm_set1_ps(bx3.d)),
            acc3,
        );
    }

    // Unpack the 4 XMM accumulators into the [[row][token]] result: acc_t's lane
    // r holds row r's dot for token t (four 16-byte stores once per call -- not a
    // per-block spill).
    let mut out = [[0.0f32; 4]; 4];
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc0);
    out[0][0] = tmp[0];
    out[1][0] = tmp[1];
    out[2][0] = tmp[2];
    out[3][0] = tmp[3];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc1);
    out[0][1] = tmp[0];
    out[1][1] = tmp[1];
    out[2][1] = tmp[2];
    out[3][1] = tmp[3];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc2);
    out[0][2] = tmp[0];
    out[1][2] = tmp[1];
    out[2][2] = tmp[2];
    out[3][2] = tmp[3];
    _mm_storeu_ps(tmp.as_mut_ptr(), acc3);
    out[0][3] = tmp[0];
    out[1][3] = tmp[1];
    out[2][3] = tmp[2];
    out[3][3] = tmp[3];

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;

        let d0 = f16_to_f32(u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]));
        let d1 = f16_to_f32(u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]));
        let d2 = f16_to_f32(u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]));
        let d3 = f16_to_f32(u16::from_le_bytes([*w3_ptr.add(b_offset), *w3_ptr.add(b_offset + 1)]));

        let qs0 = w0_ptr.add(b_offset + 2);
        let qs1 = w1_ptr.add(b_offset + 2);
        let qs2 = w2_ptr.add(b_offset + 2);
        let qs3 = w3_ptr.add(b_offset + 2);

        let dx0 = x0.get_unchecked(n_blocks).d;
        let dx1 = x1.get_unchecked(n_blocks).d;
        let dx2 = x2.get_unchecked(n_blocks).d;
        let dx3 = x3.get_unchecked(n_blocks).d;

        for i in 0..rem {
            let qw0 = *qs0.add(i) as i8 as i32;
            let qw1 = *qs1.add(i) as i8 as i32;
            let qw2 = *qs2.add(i) as i8 as i32;
            let qw3 = *qs3.add(i) as i8 as i32;

            let qx0 = x0.get_unchecked(n_blocks).qs[i] as i32;
            let qx1 = x1.get_unchecked(n_blocks).qs[i] as i32;
            let qx2 = x2.get_unchecked(n_blocks).qs[i] as i32;
            let qx3 = x3.get_unchecked(n_blocks).qs[i] as i32;

            out[0][0] += (d0 * dx0) * (qw0 * qx0) as f32;
            out[0][1] += (d0 * dx1) * (qw0 * qx1) as f32;
            out[0][2] += (d0 * dx2) * (qw0 * qx2) as f32;
            out[0][3] += (d0 * dx3) * (qw0 * qx3) as f32;

            out[1][0] += (d1 * dx0) * (qw1 * qx0) as f32;
            out[1][1] += (d1 * dx1) * (qw1 * qx1) as f32;
            out[1][2] += (d1 * dx2) * (qw1 * qx2) as f32;
            out[1][3] += (d1 * dx3) * (qw1 * qx3) as f32;

            out[2][0] += (d2 * dx0) * (qw2 * qx0) as f32;
            out[2][1] += (d2 * dx1) * (qw2 * qx1) as f32;
            out[2][2] += (d2 * dx2) * (qw2 * qx2) as f32;
            out[2][3] += (d2 * dx3) * (qw2 * qx3) as f32;

            out[3][0] += (d3 * dx0) * (qw3 * qx0) as f32;
            out[3][1] += (d3 * dx1) * (qw3 * qx1) as f32;
            out[3][2] += (d3 * dx2) * (qw3 * qx2) as f32;
            out[3][3] += (d3 * dx3) * (qw3 * qx3) as f32;
        }
    }

    out
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
#[inline(never)]
// SAFETY: GEMV ukernel. Same contract as `gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw`.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw_impl<const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    // SAFETY: Upheld by `gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw` safety contract.
    unsafe {
    gemm_ukernel_q8_0_q8_1_4r_4t_vnni_body::<EvexVnni256, PF_MODE>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols)
}}

/// AVX-512 VNNI raw-pointer microkernel (enterable only when `has_avx512vnni_vl()` is true).
///
/// `pf_hint` selects the conditional `WeightPrefetch` strategy inside the
/// kernel: `-1` = None, `_MM_HINT_T0` = TemporalL1, `_MM_HINT_NTA` = NonTemporal.
///
/// # Safety
///
/// Caller ensures AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are available, `w0_ptr..w3_ptr` each point to valid `Q8_0` row bytes covering `cols` elements,
/// and `x0..x3` each contain at least `cols / 32` `BlockQ8_1` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 4]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and valid raw Q8_0 pointers for `cols`.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw_impl::<1>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
        2 => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw_impl::<2>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
        _ => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw_impl::<0>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
#[inline(never)]
// SAFETY: GEMV ukernel. Same contract as `gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw`.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw_impl<const PF_MODE: u8>(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    // SAFETY: Upheld by `gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw` safety contract.
    unsafe {
    gemm_ukernel_q8_0_q8_1_4r_4t_vnni_body::<VexVnni256, PF_MODE>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols)
}}

/// VEX-encoded AVX2+AVX-VNNI raw-pointer microkernel for CPUs that support `avxvnni`
/// but NOT `avx512vl` (Intel 12th-15th Gen). VEX `vpdpbusd` only -- no EVEX/ZMM instructions.
///
/// # Safety
///
/// Caller ensures AVX-VNNI, AVX2, FMA, and F16C target features are available, `w0_ptr..w3_ptr`
/// each point to valid `Q8_0` row bytes covering `cols` elements, and `x0..x3` each contain at
/// least `cols / 32` `BlockQ8_1` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
pub unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 4]; 4] {
    // SAFETY: Caller guarantees AVX-VNNI+AVX2+FMA+F16C and valid raw Q8_0 pointers for `cols`.
    unsafe {
    match pf_hint_to_mode(pf_hint) {
        1 => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw_impl::<1>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
        2 => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw_impl::<2>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
        _ => gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw_impl::<0>(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols),
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx512vnni,fma,f16c")]
// SAFETY: Caller ensures AVX-512VL/VNNI, FMA, and F16C are available, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_vnni(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
    pf_hint: i32,
) -> [[f32; 4]; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+VL+FMA+F16C and matching Q8_0 / `BlockQ8_1` slice lengths.
    unsafe {
    gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw(
        w0_bytes.as_ptr(),
        w1_bytes.as_ptr(),
        w2_bytes.as_ptr(),
        w3_bytes.as_ptr(),
        x0,
        x1,
        x2,
        x3,
        cols,
        pf_hint,
    )
}}

/// Dispatches the 4-row x 4-token `Q8_0` x `Q8_1` microkernel across `vnni` paths.
///
/// # Safety
///
/// Caller ensures the CPU supports the target features corresponding to `vnni` (AVX-512 VNNI+VL
/// or AVX-VNNI+AVX2, plus FMA and F16C), `w0_ptr..w3_ptr` each point to valid `Q8_0` row bytes
/// covering `cols` elements, and `x0..x3` each contain at least `cols / 32` `BlockQ8_1` elements.
#[inline(always)]
pub unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_fast(
    w0_ptr: *const u8,
    w1_ptr: *const u8,
    w2_ptr: *const u8,
    w3_ptr: *const u8,
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
    vnni: VnniPath,
    pf_hint: i32,
) -> [[f32; 4]; 4] {
    // SAFETY: `vnni` matches detected CPU capabilities and raw weight pointers cover `cols` Q8_0 elements.
    unsafe {
    #[cfg(target_arch = "x86_64")]
    {
        // Each branch's kernel is compiled with a strict feature gate matching the runtime
        // detection that selects the branch -- no CPU ever runs code with missing features.
        match vnni {
            VnniPath::Avx512 => {
                return gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols, pf_hint);
            }
            VnniPath::Vex => {
                return gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw(w0_ptr, w1_ptr, w2_ptr, w3_ptr, x0, x1, x2, x3, cols, pf_hint);
            }
            VnniPath::None => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (vnni, pf_hint);
    }
    let row_bytes = cols.div_ceil(32) * 34;
    let w0 = std::slice::from_raw_parts(w0_ptr, row_bytes);
    let w1 = std::slice::from_raw_parts(w1_ptr, row_bytes);
    let w2 = std::slice::from_raw_parts(w2_ptr, row_bytes);
    let w3 = std::slice::from_raw_parts(w3_ptr, row_bytes);
    gemm_ukernel_q8_0_q8_1_4r_4t(w0, w1, w2, w3, x0, x1, x2, x3, cols)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller ensures AVX2, FMA, and F16C are available, Q8_0 weight rows and Q8_1 input blocks cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_q8_1_4r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    [
        vec_dot_q8_0_q8_1_4tok(w0_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok(w1_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok(w2_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok(w3_bytes, x0, x1, x2, x3, cols),
    ]
}

fn gemm_ukernel_q8_0_q8_1_4r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x0: &[BlockQ8_1],
    x1: &[BlockQ8_1],
    x2: &[BlockQ8_1],
    x3: &[BlockQ8_1],
    cols: usize,
) -> [[f32; 4]; 4] {
    [
        vec_dot_q8_0_q8_1_4tok_scalar(w0_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok_scalar(w1_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok_scalar(w2_bytes, x0, x1, x2, x3, cols),
        vec_dot_q8_0_q8_1_4tok_scalar(w3_bytes, x0, x1, x2, x3, cols),
    ]
}
