//! # Integration Tests for Multi-Resolution MRL Output & SIMD Similarity Kernels
//!
//! Validates:
//! 1. `MultiResEmbedding` L2 norm is exactly 1.000000 across dimensions (64, 128, 256, 512, 1024, 2560).
//! 2. `int8` quantization and reconstruction accuracy (cosine similarity > 0.999).
//! 3. `1-bit` binary sign packing and Hamming distance ranking alignment with float cosine similarity.
//! 4. 2x, 4x, and 32x compression footprints.
//! 5. AVX2 SIMD vs scalar equivalence for integer dot products.

use geru_rt::embedding::{
    cosine_similarity_f32, dot_similarity_int8, hamming_distance_binary,
    hamming_similarity_binary, vec_dot_i8_scalar, MultiResEmbedding,
};

/// Helper: generates a pseudo-random deterministic vector with rich frequency components.
fn generate_deterministic_vector(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = (i as f32) * 0.037 + seed;
            (t.sin() * 2.3) + ((t * 2.7).cos() * 1.5) + ((t * 0.13).sin() * 0.7)
        })
        .collect()
}

// 1. L2 Norm Invariance Across All Matryoshka Dimensions

#[test]
fn test_multires_embedding_l2_norm_across_dimensions() {
    let dimensions = [64, 128, 256, 512, 1024, 2560];
    let raw = generate_deterministic_vector(4096, 1.234);

    for &dim in &dimensions {
        let emb = MultiResEmbedding::from_raw_hidden(&raw, dim);

        assert_eq!(emb.dim, dim, "Dimension mismatch for dim {}", dim);
        assert_eq!(emb.fp32.len(), dim);
        assert_eq!(emb.fp16.len(), dim);
        assert_eq!(emb.int8.len(), dim);
        assert_eq!(emb.binary_u64.len(), dim.div_ceil(64));

        // Compute direct L2 norm: sqrt(sum(x_i^2))
        let norm_direct: f32 = emb.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let norm_method = emb.l2_norm();

        // Check exact 1.000000 tolerance
        assert!(
            (norm_direct - 1.0).abs() < 1e-6,
            "Direct L2 norm was {} for dim {}",
            norm_direct,
            dim
        );
        assert!(
            (norm_method - 1.0).abs() < 1e-6,
            "Method L2 norm was {} for dim {}",
            norm_method,
            dim
        );

        let formatted = format!("{:.6}", norm_direct);
        assert_eq!(
            formatted, "1.000000",
            "Formatted norm failed for dim {}",
            dim
        );

        // Self cosine similarity of normalized vector must be 1.000000
        let self_sim = cosine_similarity_f32(&emb.fp32, &emb.fp32);
        assert!(
            (self_sim - 1.0).abs() < 1e-6,
            "Self cosine similarity was {} for dim {}",
            self_sim,
            dim
        );
    }
}

// 2. INT8 Quantization and Reconstruction Accuracy (cosine_sim > 0.999)

#[test]
fn test_int8_quantization_and_reconstruction_accuracy() {
    let dimensions = [64, 128, 256, 512, 1024, 2560];

    for &dim in &dimensions {
        let raw = generate_deterministic_vector(dim, dim as f32 * 0.42);
        let emb = MultiResEmbedding::from_raw_hidden(&raw, dim);

        // Dequantize INT8 to reconstruct FP32 approximation
        let recon = emb.dequantize_int8();
        assert_eq!(recon.len(), dim);

        // Re-normalize the reconstructed vector to measure direction alignment
        let recon_emb = MultiResEmbedding::from_raw_hidden(&recon, dim);
        let cos_sim = emb.cosine_similarity(&recon_emb);

        assert!(
            cos_sim > 0.999,
            "Reconstruction cosine similarity for dim {} was {} (expected > 0.999)",
            dim,
            cos_sim
        );

        // Verify INT8 self dot similarity is extremely close to 1.0
        let int8_self_sim = emb.int8_similarity(&emb);
        assert!(
            (int8_self_sim - 1.0).abs() < 0.005,
            "INT8 self dot similarity for dim {} was {}",
            dim,
            int8_self_sim
        );

        // Verify pairwise similarity between two distinct vectors
        let raw2 = generate_deterministic_vector(dim, dim as f32 * 0.99);
        let emb2 = MultiResEmbedding::from_raw_hidden(&raw2, dim);

        let float_sim = emb.cosine_similarity(&emb2);
        let int8_sim = emb.int8_similarity(&emb2);

        assert!(
            (float_sim - int8_sim).abs() < 0.008,
            "INT8 similarity discrepancy at dim {}: fp32={}, int8={}",
            dim,
            float_sim,
            int8_sim
        );
    }
}

// 3. 1-Bit Binary Sign Packing & Hamming Ranking Alignment

#[test]
fn test_binary_sign_packing_exactness() {
    let dim = 512;
    let raw = generate_deterministic_vector(dim, 7.77);
    let emb = MultiResEmbedding::from_raw_hidden(&raw, dim);

    // Verify bit-by-bit sign fidelity
    for i in 0..dim {
        let word_idx = i / 64;
        let bit_idx = i % 64;
        let bit_val = (emb.binary_u64[word_idx] >> bit_idx) & 1;
        let expected = if emb.fp32[i] > 0.0 { 1 } else { 0 };
        assert_eq!(
            bit_val, expected,
            "Bit mismatch at index {}: got {}, expected {}",
            i, bit_val, expected
        );
    }

    // Identity check: Hamming distance with self must be 0, similarity must be 1.0
    assert_eq!(emb.hamming_distance(&emb), 0);
    assert_eq!(emb.hamming_similarity(&emb), 1.0);

    // Complete sign inversion check
    let neg_raw: Vec<f32> = raw.iter().map(|&x| -x).collect();
    let neg_emb = MultiResEmbedding::from_raw_hidden(&neg_raw, dim);

    assert_eq!(emb.hamming_distance(&neg_emb), dim as u32);
    assert!((emb.hamming_similarity(&neg_emb) - (-1.0)).abs() < 1e-6);
}

#[test]
fn test_hamming_ranking_alignment_with_cosine_similarity() {
    let dim = 1024;
    let query_raw = generate_deterministic_vector(dim, std::f32::consts::PI);
    let query = MultiResEmbedding::from_raw_hidden(&query_raw, dim);

    // Generate a set of 12 candidate documents with progressively increasing noise (decreasing similarity)
    let num_candidates = 12;
    let mut candidates = Vec::with_capacity(num_candidates);
    let noise_vector = generate_deterministic_vector(dim, 99.99);

    for k in 0..num_candidates {
        let alpha = (k as f32) * 0.35;
        let mut cand_raw = query_raw.clone();
        for i in 0..dim {
            cand_raw[i] += alpha * noise_vector[i];
        }
        let cand = MultiResEmbedding::from_raw_hidden(&cand_raw, dim);
        candidates.push(cand);
    }

    // Compute similarities & distances across all candidates
    let mut float_sims = Vec::new();
    let mut int8_sims = Vec::new();
    let mut hamming_sims = Vec::new();
    let mut hamming_dists = Vec::new();

    for cand in &candidates {
        float_sims.push(query.cosine_similarity(cand));
        int8_sims.push(query.int8_similarity(cand));
        hamming_sims.push(query.hamming_similarity(cand));
        hamming_dists.push(query.hamming_distance(cand));
    }

    // 1. Verify that float cosine similarities are monotonically strictly decreasing
    for i in 1..num_candidates {
        assert!(
            float_sims[i - 1] > float_sims[i],
            "Float similarity not strictly decreasing at {}: {} <= {}",
            i,
            float_sims[i - 1],
            float_sims[i]
        );
    }

    // 2. Verify that INT8 similarities track float similarities monotonically
    for i in 1..num_candidates {
        assert!(
            int8_sims[i - 1] > int8_sims[i],
            "INT8 similarity not strictly decreasing at {}: {} <= {}",
            i,
            int8_sims[i - 1],
            int8_sims[i]
        );
    }

    // 3. Verify that Hamming distances are monotonically non-decreasing
    for i in 1..num_candidates {
        assert!(
            hamming_dists[i - 1] <= hamming_dists[i],
            "Hamming distance inverted at {}: {} > {}",
            i,
            hamming_dists[i - 1],
            hamming_dists[i]
        );
    }

    // 4. Verify that Hamming similarities are monotonically non-increasing
    for i in 1..num_candidates {
        assert!(
            hamming_sims[i - 1] >= hamming_sims[i],
            "Hamming similarity inverted at {}: {} < {}",
            i,
            hamming_sims[i - 1],
            hamming_sims[i]
        );
    }

    // 5. Verify Top-1 candidate retrieval alignment:
    // The candidate with highest float cosine similarity (candidate 0)
    // MUST have the smallest Hamming distance and highest Hamming similarity.
    let min_dist_idx = hamming_dists
        .iter()
        .enumerate()
        .min_by_key(|&(_, &d)| d)
        .map(|(idx, _)| idx)
        .unwrap();
    assert_eq!(
        min_dist_idx, 0,
        "Top-1 Hamming search failed to match float cosine Top-1 candidate"
    );

    // 6. Compute Spearman rank correlation between float similarity and Hamming similarity
    // Both orderings should match with rank correlation > 0.98
    let rank_corr = compute_spearman_correlation(&float_sims, &hamming_sims);
    assert!(
        rank_corr > 0.98,
        "Spearman rank correlation was {} (expected > 0.98)",
        rank_corr
    );
}

/// Helper: computes Spearman rank correlation coefficient between two numeric slices.
fn compute_spearman_correlation(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    assert_eq!(n, b.len());
    let get_ranks = |arr: &[f32]| -> Vec<f32> {
        let mut indexed: Vec<(usize, f32)> = arr.iter().copied().enumerate().collect();
        indexed.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut ranks = vec![0.0f32; n];
        for (rank, &(idx, _)) in indexed.iter().enumerate() {
            ranks[idx] = (rank + 1) as f32;
        }
        ranks
    };

    let r_a = get_ranks(a);
    let r_b = get_ranks(b);

    let d_sq_sum: f32 = r_a
        .iter()
        .zip(r_b.iter())
        .map(|(&ra, &rb)| {
            let diff = ra - rb;
            diff * diff
        })
        .sum();

    1.0 - (6.0 * d_sq_sum) / ((n as f32) * ((n as f32) * (n as f32) - 1.0))
}

// 4. Multi-Representation Compression Footprints (FP32, FP16, INT8, 1-Bit)

#[test]
fn test_compression_footprints_and_ratios() {
    let dim = 2560; // Standard Qwen2 / Qwen3 MRL embedding dimension
    let raw = generate_deterministic_vector(dim, 0.55);
    let emb = MultiResEmbedding::from_raw_hidden(&raw, dim);

    let fp32_b = emb.fp32_bytes();
    let fp16_b = emb.fp16_bytes();
    let int8_b = emb.int8_bytes();
    let binary_b = emb.binary_bytes();

    // Baseline: 2560 * 4 = 10,240 bytes
    assert_eq!(fp32_b, 2560 * 4);
    assert_eq!(fp32_b, 10240);

    // FP16: 2560 * 2 = 5,120 bytes (exact 2x compression)
    assert_eq!(fp16_b, 2560 * 2);
    assert_eq!(fp16_b, 5120);
    assert_eq!(fp32_b / fp16_b, 2);

    // INT8: 2560 * 1 + 4 (scale) = 2,564 bytes (~4x compression)
    assert_eq!(int8_b, 2560 + 4);
    assert_eq!(int8_b, 2564);
    let int8_ratio = (fp32_b as f32) / (int8_b as f32);
    assert!(int8_ratio > 3.99 && int8_ratio < 4.01);

    // 1-Bit: 40 * 8 = 320 bytes (exact 32x compression)
    assert_eq!(binary_b, 40 * 8);
    assert_eq!(binary_b, 320);
    assert_eq!(fp32_b / binary_b, 32);
}

// 5. Matryoshka Representation Learning (MRL) Truncation

#[test]
fn test_mrl_subspace_truncation_pipeline() {
    let raw = generate_deterministic_vector(2560, 1.618);
    let emb_2560 = MultiResEmbedding::from_raw_hidden(&raw, 2560);

    let target_dims = [1024, 512, 256, 128, 64];

    for &sub_dim in &target_dims {
        let truncated = emb_2560.truncate_mrl(sub_dim);

        assert_eq!(truncated.dim, sub_dim);
        assert_eq!(truncated.fp32.len(), sub_dim);
        assert_eq!(truncated.fp16.len(), sub_dim);
        assert_eq!(truncated.int8.len(), sub_dim);
        assert_eq!(truncated.binary_u64.len(), sub_dim.div_ceil(64));

        // Every sub-vector must re-normalize to unit length 1.000000
        let norm = truncated.l2_norm();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "Truncated norm was {} for sub_dim {}",
            norm,
            sub_dim
        );

        // Direct construction from slice must match truncate_mrl
        let direct = MultiResEmbedding::from_raw_hidden(&raw, sub_dim);
        let cos_sim = truncated.cosine_similarity(&direct);
        assert!(
            (cos_sim - 1.0).abs() < 1e-6,
            "Truncate vs direct mismatch at sub_dim {}",
            sub_dim
        );
    }
}

// 6. AVX2 SIMD vs Scalar Equivalence for INT8 Dot Products

#[test]
fn test_avx2_vs_scalar_int8_dot_equivalence() {
    let test_sizes = [
        1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 512, 1024, 2560,
    ];

    for &len in &test_sizes {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        for i in 0..len {
            let val_a = ((i * 17 + 5) % 255) as i32 - 127;
            let val_b = ((i * 31 + 13) % 255) as i32 - 127;
            a.push(val_a as i8);
            b.push(val_b as i8);
        }

        let scalar_sum = vec_dot_i8_scalar(&a, &b);
        let a_scale = 0.0078125;
        let b_scale = 0.00390625;

        let sim = dot_similarity_int8(&a, a_scale, &b, b_scale);
        let expected = (scalar_sum as f32) * (a_scale * b_scale);

        assert!(
            (sim - expected).abs() < 1e-5,
            "SIMD vs scalar discrepancy at len {}: simd={}, scalar={}",
            len,
            sim,
            expected
        );
    }
}

// 7. Edge Cases: Zero, Single-Element, and Non-Aligned Lengths

#[test]
fn test_embedding_edge_cases() {
    // 1. Zero dimension
    let empty_emb = MultiResEmbedding::from_raw_hidden(&[], 0);
    assert_eq!(empty_emb.dim, 0);
    assert_eq!(empty_emb.fp32.len(), 0);
    assert_eq!(empty_emb.binary_u64.len(), 0);

    // 2. All zeros input vector
    let zero_raw = vec![0.0f32; 128];
    let zero_emb = MultiResEmbedding::from_raw_hidden(&zero_raw, 128);
    assert_eq!(zero_emb.dim, 128);
    assert_eq!(zero_emb.int8_scale, 0.0);
    for &q in &zero_emb.int8 {
        assert_eq!(q, 0);
    }
    for &w in &zero_emb.binary_u64 {
        assert_eq!(w, 0);
    }

    // 3. Non-multiple of 64 dimensions (e.g. 100)
    let raw_100 = generate_deterministic_vector(100, 4.2);
    let emb_100 = MultiResEmbedding::from_raw_hidden(&raw_100, 100);
    assert_eq!(emb_100.dim, 100);
    assert_eq!(emb_100.binary_u64.len(), 2); // ceil(100 / 64) = 2

    let self_hamming = emb_100.hamming_similarity(&emb_100);
    assert_eq!(self_hamming, 1.0);
    let self_dist = emb_100.hamming_distance(&emb_100);
    assert_eq!(self_dist, 0);

    // Direct standalone function calls
    let fn_dist = hamming_distance_binary(&emb_100.binary_u64, &emb_100.binary_u64, 100);
    assert_eq!(fn_dist, 0);
    let fn_sim = hamming_similarity_binary(&emb_100.binary_u64, &emb_100.binary_u64, 100);
    assert_eq!(fn_sim, 1.0);
}
