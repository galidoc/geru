//! # Multi-Resolution MRL Output Epilogue & SIMD Similarity Kernels
//!
//! Provides the `MultiResEmbedding` container and hardware SIMD similarity primitives:
//! - Multi-Resolution Matryoshka Representation Learning (MRL) dimension slicing & L2 normalization.
//! - Simultaneous multi-representation generation:
//!   - `FP32`: Standard 32-bit floating point dense vector.
//!   - `FP16`: IEEE-754 16-bit half precision (`2x` compression).
//!   - `INT8`: Symmetric scalar quantized `q_i = round(e_i / scale)` with scale (`4x` compression).
//!   - `1-Bit`: Bit-packed sign vector `bit_i = (e_i > 0)` into `u64` words (`32x` compression).
//! - Hardware-accelerated similarity scoring:
//!   - `cosine_similarity_f32`: AVX2/FMA vector dot product of unit vectors.
//!   - `dot_similarity_int8`: AVX2/scalar integer dot product multiplied by scale factor.
//!   - `hamming_similarity_binary`: Hardware POPCNT (`u64::count_ones`) based normalized Hamming similarity.

use crate::quant::f32_to_f16;

/// Multi-representation embedding container supporting Matryoshka dimension truncation,
/// half-precision storage, symmetric 8-bit quantization, and 1-bit binary sign packing.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiResEmbedding {
    /// L2-normalized float vector at requested MRL dimension `d_mrl`
    pub fp32: Vec<f32>,
    /// IEEE-754 half-precision representation (2x compression)
    pub fp16: Vec<u16>,
    /// Symmetric scalar quantized vector: q = round(e / scale) (4x compression)
    pub int8: Vec<i8>,
    /// Quantization scale: scale = max(|e|) / 127.0
    pub int8_scale: f32,
    /// 1-bit binary sign packed representation: bit_i = (e_i > 0.0) (32x compression for Hamming search)
    pub binary_u64: Vec<u64>,
    /// Embedding dimension (number of elements)
    pub dim: usize,
}

impl MultiResEmbedding {
    /// Constructs a multi-resolution embedding from a raw hidden vector,
    /// slicing to `d_mrl`, computing L2 normalization, and producing
    /// FP32, FP16, INT8, and 1-bit binary packed representations.
    pub fn from_raw_hidden(raw: &[f32], d_mrl: usize) -> Self {
        let dim = d_mrl.min(raw.len());
        if dim == 0 {
            return Self {
                fp32: Vec::new(),
                fp16: Vec::new(),
                int8: Vec::new(),
                int8_scale: 0.0,
                binary_u64: Vec::new(),
                dim: 0,
            };
        }

        let slice = &raw[..dim];

        // L2 norm: ||x||_2 = sqrt(sum(x_i^2) + 1e-12)
        let sum_sq: f32 = slice.iter().map(|&x| x * x).sum();
        let inv_norm = 1.0 / (sum_sq + 1e-12).sqrt();
        let fp32: Vec<f32> = slice.iter().map(|&x| x * inv_norm).collect();

        // Convert to FP16 via f32_to_f16
        let fp16: Vec<u16> = fp32.iter().map(|&x| f32_to_f16(x)).collect();

        // Symmetric scalar INT8 quantization: scale = max(|e|) / 127.0, q = round(e / scale)
        let max_abs = fp32.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let int8_scale = if max_abs > 0.0 {
            max_abs / 127.0
        } else {
            0.0
        };
        let inv_scale = if int8_scale > 0.0 { 1.0 / int8_scale } else { 0.0 };
        let int8: Vec<i8> = fp32
            .iter()
            .map(|&x| (x * inv_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();

        // 1-bit sign packing into u64 words (64 dims per word): bit_i = (e_i > 0.0)
        let num_u64 = dim.div_ceil(64);
        let mut binary_u64 = vec![0u64; num_u64];
        for (i, &val) in fp32.iter().enumerate() {
            if val > 0.0 {
                binary_u64[i / 64] |= 1u64 << (i % 64);
            }
        }

        Self {
            fp32,
            fp16,
            int8,
            int8_scale,
            binary_u64,
            dim,
        }
    }

    /// Constructs a multi-resolution embedding directly from an already L2-normalized float slice.
    pub fn from_normalized_slice(fp32_slice: &[f32]) -> Self {
        let dim = fp32_slice.len();
        if dim == 0 {
            return Self {
                fp32: Vec::new(),
                fp16: Vec::new(),
                int8: Vec::new(),
                int8_scale: 0.0,
                binary_u64: Vec::new(),
                dim: 0,
            };
        }

        let fp32 = fp32_slice.to_vec();
        let fp16: Vec<u16> = fp32.iter().map(|&x| f32_to_f16(x)).collect();

        let max_abs = fp32.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let int8_scale = if max_abs > 0.0 {
            max_abs / 127.0
        } else {
            0.0
        };
        let inv_scale = if int8_scale > 0.0 { 1.0 / int8_scale } else { 0.0 };
        let int8: Vec<i8> = fp32
            .iter()
            .map(|&x| (x * inv_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();

        let num_u64 = dim.div_ceil(64);
        let mut binary_u64 = vec![0u64; num_u64];
        for (i, &val) in fp32.iter().enumerate() {
            if val > 0.0 {
                binary_u64[i / 64] |= 1u64 << (i % 64);
            }
        }

        Self {
            fp32,
            fp16,
            int8,
            int8_scale,
            binary_u64,
            dim,
        }
    }

    /// Returns the L2 norm of the float representation: ||x||_2 = sqrt(sum(x_i^2)).
    #[inline]
    pub fn l2_norm(&self) -> f32 {
        self.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    /// Dequantizes INT8 values back to FP32 approximation.
    pub fn dequantize_int8(&self) -> Vec<f32> {
        self.int8.iter().map(|&q| (q as f32) * self.int8_scale).collect()
    }

    /// Dequantizes FP16 values back to FP32.
    pub fn dequantize_fp16(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.fp16.len()];
        crate::kernels::decode_f16_slice_to_f32(&self.fp16, &mut out);
        out
    }

    /// Truncates the embedding to a smaller Matryoshka dimension, re-normalizing and re-quantizing.
    pub fn truncate_mrl(&self, new_dim: usize) -> Self {
        Self::from_raw_hidden(&self.fp32, new_dim)
    }

    /// Computes cosine similarity with another embedding's FP32 vector.
    #[inline]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        cosine_similarity_f32(&self.fp32, &other.fp32)
    }

    /// Computes dot similarity with another embedding's INT8 representation.
    #[inline]
    pub fn int8_similarity(&self, other: &Self) -> f32 {
        dot_similarity_int8(&self.int8, self.int8_scale, &other.int8, other.int8_scale)
    }

    /// Computes Hamming similarity with another embedding's 1-bit binary representation.
    #[inline]
    pub fn hamming_similarity(&self, other: &Self) -> f32 {
        hamming_similarity_binary(&self.binary_u64, &other.binary_u64, self.dim.min(other.dim))
    }

    /// Computes raw Hamming distance with another embedding's 1-bit binary representation.
    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        hamming_distance_binary(&self.binary_u64, &other.binary_u64, self.dim.min(other.dim))
    }

    /// Returns the storage footprint in bytes of the FP32 representation (1x baseline).
    pub fn fp32_bytes(&self) -> usize {
        self.fp32.len() * std::mem::size_of::<f32>()
    }

    /// Returns the storage footprint in bytes of the FP16 representation (2x compression).
    pub fn fp16_bytes(&self) -> usize {
        self.fp16.len() * std::mem::size_of::<u16>()
    }

    /// Returns the storage footprint in bytes of the INT8 representation (4x compression).
    pub fn int8_bytes(&self) -> usize {
        self.int8.len() * std::mem::size_of::<i8>() + std::mem::size_of::<f32>()
    }

    /// Returns the storage footprint in bytes of the 1-bit binary representation (32x compression).
    pub fn binary_bytes(&self) -> usize {
        self.binary_u64.len() * std::mem::size_of::<u64>()
    }
}

// Hardware-Accelerated Similarity Functions

/// Computes cosine similarity between two unit float vectors `a` and `b`.
///
/// Because both input vectors are expected to be L2-normalized, this calculates the dot product
/// using AVX2+FMA SIMD vectorization when available, with a safe scalar fallback.
#[inline]
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    crate::kernels::vec_dot_f32(&a[..n], &b[..n])
}

/// Computes dot product similarity between two symmetric quantized INT8 vectors:
/// `similarity = sum(a_i * b_i) * (a_scale * b_scale)`.
///
/// Uses AVX2 SIMD vectorization with sign extension (`_mm256_cvtepi8_epi16`)
/// and multiply-add (`_mm256_madd_epi16`) when available, falling back to scalar.
pub fn dot_similarity_int8(a: &[i8], a_scale: f32, b: &[i8], b_scale: f32) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && n >= 16 {
            // Chunk in <=65_536-element slices so inner `i32` AVX2 accumulators cannot overflow,
            // while accumulating the full dot product cleanly in `i64`.
            const CHUNK: usize = 65_536;
            let mut int_dot: i64 = 0;
            let mut start = 0;
            while start < n {
                let end = (start + CHUNK).min(n);
                // SAFETY: `has_avx2()` checked above; sub-slices are valid and bounded by `CHUNK <= 65536`.
                int_dot += unsafe { vec_dot_i8_avx2(&a[start..end], &b[start..end]) } as i64;
                start = end;
            }
            return (int_dot as f64 * ((a_scale as f64) * (b_scale as f64))) as f32;
        }
    }
    let int_dot = vec_dot_i8_scalar_i64(&a[..n], &b[..n]);
    (int_dot as f64 * ((a_scale as f64) * (b_scale as f64))) as f32
}

/// Computes raw Hamming distance between two 1-bit packed binary vectors using hardware POPCNT (`u64::count_ones`).
///
/// Only evaluates the first `dim` valid dimensions, masking out any unused trailing bits in the last `u64` word.
#[inline]
fn hamming_distance_binary_u64(a: &[u64], b: &[u64], dim: usize) -> u64 {
    if dim == 0 {
        return 0;
    }
    let full_words = dim / 64;
    let rem_bits = dim % 64;
    let n_words = a.len().min(b.len());

    let mut dist: u64 = 0;
    let words_to_check = full_words.min(n_words);
    for i in 0..words_to_check {
        dist += u64::from((a[i] ^ b[i]).count_ones());
    }

    if rem_bits > 0 && n_words > full_words {
        let mask = (1u64 << rem_bits) - 1;
        dist += u64::from(((a[full_words] ^ b[full_words]) & mask).count_ones());
    }

    dist
}

pub fn hamming_distance_binary(a: &[u64], b: &[u64], dim: usize) -> u32 {
    u32::try_from(hamming_distance_binary_u64(a, b, dim)).unwrap_or(u32::MAX)
}

/// Computes normalized similarity between two 1-bit packed binary vectors:
/// `similarity = 1.0 - (2.0 * distance / dim)`.
///
/// Maps Hamming distance in `[0, dim]` to similarity in `[1.0, -1.0]`:
/// - Distance 0 (identical sign pattern) -> +1.0
/// - Distance dim/2 (orthogonal / uncorrelated) -> 0.0
/// - Distance dim (completely inverted) -> -1.0
pub fn hamming_similarity_binary(a: &[u64], b: &[u64], dim: usize) -> f32 {
    if dim == 0 {
        return 1.0;
    }
    let dist = hamming_distance_binary_u64(a, b, dim);
    (1.0 - (2.0 * (dist as f64)) / (dim as f64)) as f32
}

// Internal INT8 Dot-Product Kernels

/// Computes the INT8 dot product of `a` and `b` using AVX2 widening multiply-add.
///
/// # Safety
///
/// Requires x86_64 AVX2 (`has_avx2()`), and `a.len().min(b.len())` must be `<= 65536` so `i32` lane sums do not overflow.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    // SAFETY: Caller guarantees AVX2 support and slice bounds (`i + 32 <= n`, `i + 16 <= n`).
    unsafe {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut sum_acc0 = _mm256_setzero_si256();
    let mut sum_acc1 = _mm256_setzero_si256();
    let mut i = 0;

    // Process 32 elements per iteration (two 16-byte chunks)
    while i + 32 <= n {
        let a0 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
        let b0 = _mm_loadu_si128(b_ptr.add(i) as *const __m128i);
        let a16_0 = _mm256_cvtepi8_epi16(a0);
        let b16_0 = _mm256_cvtepi8_epi16(b0);
        let prod0 = _mm256_madd_epi16(a16_0, b16_0);
        sum_acc0 = _mm256_add_epi32(sum_acc0, prod0);

        let a1 = _mm_loadu_si128(a_ptr.add(i + 16) as *const __m128i);
        let b1 = _mm_loadu_si128(b_ptr.add(i + 16) as *const __m128i);
        let a16_1 = _mm256_cvtepi8_epi16(a1);
        let b16_1 = _mm256_cvtepi8_epi16(b1);
        let prod1 = _mm256_madd_epi16(a16_1, b16_1);
        sum_acc1 = _mm256_add_epi32(sum_acc1, prod1);

        i += 32;
    }

    // Process 16-element remainder
    while i + 16 <= n {
        let a0 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
        let b0 = _mm_loadu_si128(b_ptr.add(i) as *const __m128i);
        let a16_0 = _mm256_cvtepi8_epi16(a0);
        let b16_0 = _mm256_cvtepi8_epi16(b0);
        let prod0 = _mm256_madd_epi16(a16_0, b16_0);
        sum_acc0 = _mm256_add_epi32(sum_acc0, prod0);
        i += 16;
    }

    let acc = _mm256_add_epi32(sum_acc0, sum_acc1);
    let hi128 = _mm256_extracti128_si256(acc, 1);
    let lo128 = _mm256_castsi256_si128(acc);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let s64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    let mut total: i32 = _mm_cvtsi128_si32(s32);

    // Scalar cleanup for remaining elements
    while i < n {
        total += (*a_ptr.add(i) as i32) * (*b_ptr.add(i) as i32);
        i += 1;
    }

    total
}}

/// Pure scalar fallback for INT8 dot product (64-bit accumulator).
#[inline]
pub fn vec_dot_i8_scalar_i64(a: &[i8], b: &[i8]) -> i64 {
    let n = a.len().min(b.len());
    let mut sum: i64 = 0;
    for i in 0..n {
        sum += (a[i] as i64) * (b[i] as i64);
    }
    sum
}

/// Pure scalar fallback for INT8 dot product.
#[inline]
pub fn vec_dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut sum: i32 = 0;
    for i in 0..n {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}
