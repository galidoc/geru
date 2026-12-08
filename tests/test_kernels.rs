mod common;

use geru_rt::kernels::{
    fused_residual_add_rmsnorm,
    fused_rmsnorm, fused_swiglu_activation, fused_swiglu_activation_in_place, matmul_row_tiled, vec_dot, vec_dot_bf16, vec_dot_f16,
    vec_dot_f16_4tok, vec_dot_f32, vec_dot_f32_bytes, vec_dot_q8_0, vec_dot_q8_0_4tok, vec_dot_q4_0,
    vec_dot_q4_0_4tok, vec_dot_q4_k, vec_dot_q6_k,
    gemm_ukernel_f16_3r_4t, gemm_ukernel_bf16_3r_4t, gemm_ukernel_f32_3r_4t,
    gemm_ukernel_q8_0_3r_4t, gemm_ukernel_q4_0_3r_4t,
    gemm_ukernel_q8_0_q8_1_3r_4t, gemm_ukernel_q8_0_q8_1_4r_4t, vec_dot_q8_0_q8_1_4tok,
    BlockQ8_1, BlockQ8_1Pair, quantize_pair_block_q8_1, quantize_row_q8_1,
    quantize_row_q8_1_scalar, vec_dot_q8_0_q8_1,
    matmul_fused_swiglu_row_tiled,
    DisjointOutputBuffer, ThreadPool,
};
use geru_rt::quant::{f32_to_bf16, f32_to_f16};
use geru_rt::types::GgmlType;

#[test]
fn test_simd_dot_products_various_dimensions() {
    let dims = [128, 896, 1024, 1536, 2560, 4096];

    for &dim in &dims {
        // Use normalized range [0.01, 1.0] to prevent catastrophic cancellation
        let x: Vec<f32> = (0..dim).map(|i| ((i % 100) as f32 + 1.0) / 100.0).collect();
        let w_f32: Vec<f32> = (0..dim).map(|i| (((i * 7) % 100) as f32 + 1.0) / 100.0).collect();

        // 1. F32 dot product
        let dot_f32 = vec_dot_f32(&w_f32, &x);
        let ref_f32: f32 = w_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let rel_err_f32 = (dot_f32 - ref_f32).abs() / ref_f32;
        assert!(rel_err_f32 < 1e-4, "F32 mismatch at dim {}: got {}, ref {}, rel_err {}", dim, dot_f32, ref_f32, rel_err_f32);

        // 2. F16 dot product
        let mut w_f16_bytes = Vec::with_capacity(dim * 2);
        for &w in &w_f32 {
            w_f16_bytes.extend_from_slice(&f32_to_f16(w).to_le_bytes());
        }
        let dot_f16 = vec_dot_f16(&w_f16_bytes, &x);
        let rel_err_f16 = (dot_f16 - ref_f32).abs() / ref_f32;
        assert!(rel_err_f16 < 5e-3, "F16 mismatch at dim {}: got {}, ref {}, rel_err {}", dim, dot_f16, ref_f32, rel_err_f16);

        // 3. BF16 dot product
        let mut w_bf16_bytes = Vec::with_capacity(dim * 2);
        for &w in &w_f32 {
            w_bf16_bytes.extend_from_slice(&f32_to_bf16(w).to_le_bytes());
        }
        let dot_bf16 = vec_dot_bf16(&w_bf16_bytes, &x);
        let rel_err_bf16 = (dot_bf16 - ref_f32).abs() / ref_f32;
        assert!(rel_err_bf16 < 2e-2, "BF16 mismatch at dim {}: got {}, ref {}, rel_err {}", dim, dot_bf16, ref_f32, rel_err_bf16);

        // 4. Dispatcher test
        let dot_disp = vec_dot(&w_f16_bytes, GgmlType::F16, &x).unwrap();
        assert_eq!(dot_disp, dot_f16);

        // 5. Q8_0 dot product
        let mut w_q8_bytes = Vec::with_capacity((dim / 32) * 34);
        let mut ref_q8 = 0.0f32;
        for b in 0..(dim / 32) {
            let scale = 0.25f32;
            w_q8_bytes.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                let q_val = (((b * 32 + i) % 127) as i8) - 64;
                w_q8_bytes.push(q_val as u8);
                ref_q8 += scale * (q_val as f32) * x[b * 32 + i];
            }
        }
        let dot_q8 = vec_dot_q8_0(&w_q8_bytes, &x);
        let rel_err_q8 = (dot_q8 - ref_q8).abs() / ref_q8.abs().max(1e-6);
        assert!(rel_err_q8 < 1e-4, "Q8_0 mismatch at dim {}: got {}, ref {}", dim, dot_q8, ref_q8);

        // 6. Q4_0 dot product
        let mut w_q4_bytes = Vec::with_capacity((dim / 32) * 18);
        let mut ref_q4 = 0.0f32;
        for b in 0..(dim / 32) {
            let scale = 0.5f32;
            w_q4_bytes.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..16 {
                let v0 = ((b * 16 + i) % 16) as u8;
                let v1 = (((b * 16 + i) * 3 + 1) % 16) as u8;
                let packed = (v1 << 4) | (v0 & 0x0F);
                w_q4_bytes.push(packed);

                let x0 = (v0 as i8) - 8;
                let x1 = (v1 as i8) - 8;
                ref_q4 += scale * ((x0 as f32) * x[b * 32 + i] + (x1 as f32) * x[b * 32 + i + 16]);
            }
        }
        let dot_q4 = vec_dot_q4_0(&w_q4_bytes, &x);
        let rel_err_q4 = (dot_q4 - ref_q4).abs() / ref_q4.abs().max(1e-6);
        assert!(rel_err_q4 < 1e-4, "Q4_0 mismatch at dim {}: got {}, ref {}", dim, dot_q4, ref_q4);
    }
}

#[test]
fn test_matmul_row_tiled_1_vs_4_threads() {
    let in_dim = 128;
    let out_dim = 128; // >= 64 triggers multithreading
    let x: Vec<f32> = (0..in_dim).map(|i| (i as f32 * 0.02) - 1.0).collect();

    let mut w_f16_bytes = Vec::with_capacity(out_dim * in_dim * 2);
    for r in 0..out_dim {
        for c in 0..in_dim {
            let val = ((r * c) as f32 * 0.0001) - 0.5;
            w_f16_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
    }

    let mut out_1 = vec![0.0f32; out_dim];
    let mut out_4 = vec![0.0f32; out_dim];

    // Run 1 thread
    matmul_row_tiled(
        &w_f16_bytes,
        GgmlType::F16,
        in_dim,
        out_dim,
        &x,
        &mut out_1,
        1,
    )
    .unwrap();

    // Run 4 threads
    matmul_row_tiled(
        &w_f16_bytes,
        GgmlType::F16,
        in_dim,
        out_dim,
        &x,
        &mut out_4,
        4,
    )
    .unwrap();

    // Must be bit-for-bit identical
    for i in 0..out_dim {
        assert_eq!(out_1[i], out_4[i], "Thread mismatch at row {}", i);
    }
}

#[test]
fn test_fused_rmsnorm() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let gamma = [1.0, 1.0, 1.0, 1.0];
    let eps = 1e-6;
    let mut out = [0.0; 4];

    fused_rmsnorm(&x, &gamma, eps, &mut out);

    // sum(x^2) = 1 + 4 + 9 + 16 = 30. mean = 30 / 4 = 7.5. rms = 1 / sqrt(7.5) = 0.365148
    let exp_rms = 1.0 / (7.5f32 + 1e-6).sqrt();
    for i in 0..4 {
        assert!((out[i] - x[i] * exp_rms).abs() < 1e-5);
    }
}

#[test]
fn test_fused_residual_add_rmsnorm() {
    let mut h = vec![1.0, 2.0, 3.0, 4.0];
    let delta = vec![0.5, 0.5, 0.5, 0.5];
    let gamma = vec![1.0, 1.0, 1.0, 1.0];
    let eps = 1e-6;
    let mut normed = vec![0.0; 4];

    fused_residual_add_rmsnorm(&mut h, &delta, &gamma, eps, &mut normed);

    // h becomes [1.5, 2.5, 3.5, 4.5]
    assert_eq!(h, vec![1.5, 2.5, 3.5, 4.5]);

    // sum(h^2) = 2.25 + 6.25 + 12.25 + 20.25 = 41.0. mean = 41.0 / 4 = 10.25
    let exp_rms = 1.0 / (10.25f32 + 1e-6).sqrt();
    for i in 0..4 {
        assert!((normed[i] - h[i] * exp_rms).abs() < 1e-5);
    }
}

#[test]
fn test_fused_swiglu_activation() {
    let gate = [1.0f32, -1.0, 2.0];
    let up = [2.0f32, 3.0, 0.5];
    let mut out = [0.0; 3];

    fused_swiglu_activation(&gate, &up, &mut out);

    for i in 0..3 {
        let g = gate[i];
        let expected = (g / (1.0 + (-g).exp())) * up[i];
        assert!((out[i] - expected).abs() < 1e-5);
    }
}

#[test]
fn test_vec_dot_f16_4tok_equivalence() {
    let dims = [16, 32, 64, 128, 255, 256, 896];

    for &dim in &dims {
        let x0: Vec<f32> = (0..dim).map(|i| ((i * 3) % 100) as f32 * 0.01 + 0.1).collect();
        let x1: Vec<f32> = (0..dim).map(|i| ((i * 5) % 100) as f32 * 0.01 + 0.1).collect();
        let x2: Vec<f32> = (0..dim).map(|i| ((i * 7) % 100) as f32 * 0.01 + 0.1).collect();
        let x3: Vec<f32> = (0..dim).map(|i| ((i * 11) % 100) as f32 * 0.01 + 0.1).collect();

        let mut w_f16_bytes = Vec::with_capacity(dim * 2);
        for i in 0..dim {
            let val = ((i * 13) % 100) as f32 * 0.01 - 0.5;
            w_f16_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }

        let ref0 = vec_dot_f16(&w_f16_bytes, &x0);
        let ref1 = vec_dot_f16(&w_f16_bytes, &x1);
        let ref2 = vec_dot_f16(&w_f16_bytes, &x2);
        let ref3 = vec_dot_f16(&w_f16_bytes, &x3);

        let [y0, y1, y2, y3] = vec_dot_f16_4tok(&w_f16_bytes, &x0, &x1, &x2, &x3);

        assert!((y0 - ref0).abs() < 1e-4, "F16 4tok tok0 mismatch at dim {}", dim);
        assert!((y1 - ref1).abs() < 1e-4, "F16 4tok tok1 mismatch at dim {}", dim);
        assert!((y2 - ref2).abs() < 1e-4, "F16 4tok tok2 mismatch at dim {}", dim);
        assert!((y3 - ref3).abs() < 1e-4, "F16 4tok tok3 mismatch at dim {}", dim);
    }
}

#[test]
fn test_vec_dot_q8_0_4tok_equivalence() {
    let dims = [32, 64, 128, 256, 896];

    for &dim in &dims {
        let x0: Vec<f32> = (0..dim).map(|i| ((i * 3) % 100) as f32 * 0.01 + 0.1).collect();
        let x1: Vec<f32> = (0..dim).map(|i| ((i * 5) % 100) as f32 * 0.01 + 0.1).collect();
        let x2: Vec<f32> = (0..dim).map(|i| ((i * 7) % 100) as f32 * 0.01 + 0.1).collect();
        let x3: Vec<f32> = (0..dim).map(|i| ((i * 11) % 100) as f32 * 0.01 + 0.1).collect();

        let n_blocks = dim / 32;
        let mut w_q8_bytes = Vec::with_capacity(n_blocks * 34);
        for b in 0..n_blocks {
            let scale = 0.125f32;
            w_q8_bytes.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                let q_val = (((b * 32 + i) % 127) as i8) - 64;
                w_q8_bytes.push(q_val as u8);
            }
        }

        let ref0 = vec_dot_q8_0(&w_q8_bytes, &x0);
        let ref1 = vec_dot_q8_0(&w_q8_bytes, &x1);
        let ref2 = vec_dot_q8_0(&w_q8_bytes, &x2);
        let ref3 = vec_dot_q8_0(&w_q8_bytes, &x3);

        let [y0, y1, y2, y3] = vec_dot_q8_0_4tok(&w_q8_bytes, &x0, &x1, &x2, &x3);

        assert!((y0 - ref0).abs() < 1e-4, "Q8_0 4tok tok0 mismatch at dim {}", dim);
        assert!((y1 - ref1).abs() < 1e-4, "Q8_0 4tok tok1 mismatch at dim {}", dim);
        assert!((y2 - ref2).abs() < 1e-4, "Q8_0 4tok tok2 mismatch at dim {}", dim);
        assert!((y3 - ref3).abs() < 1e-4, "Q8_0 4tok tok3 mismatch at dim {}", dim);
    }
}

#[test]
fn test_matmul_row_tiled_multitoken_multithreaded() {
    let in_dim = 64;
    let out_dim = 128; // triggers multi-threading (>= 64)
    let seq_len = 7;   // 4-token block + 3 remainder tokens

    let x: Vec<f32> = (0..seq_len * in_dim)
        .map(|i| ((i * 17) % 100) as f32 * 0.01 - 0.5)
        .collect();

    // 1. F16 test
    let mut w_f16 = Vec::with_capacity(out_dim * in_dim * 2);
    for r in 0..out_dim {
        for c in 0..in_dim {
            let val = ((r * 19 + c * 7) % 100) as f32 * 0.01 - 0.5;
            w_f16.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
    }

    let mut out_single = vec![0.0f32; seq_len * out_dim];
    let mut out_multi = vec![0.0f32; seq_len * out_dim];

    matmul_row_tiled(&w_f16, GgmlType::F16, in_dim, out_dim, &x, &mut out_single, 1).unwrap();
    matmul_row_tiled(&w_f16, GgmlType::F16, in_dim, out_dim, &x, &mut out_multi, 4).unwrap();

    for i in 0..out_single.len() {
        let diff = (out_single[i] - out_multi[i]).abs();
        assert!(diff < 1e-5, "F16 multi-threaded mismatch at index {}: {} vs {}", i, out_single[i], out_multi[i]);
    }

    // 2. Q8_0 test
    let n_blocks = in_dim / 32;
    let mut w_q8 = Vec::with_capacity(out_dim * n_blocks * 34);
    for r in 0..out_dim {
        for b in 0..n_blocks {
            let scale = 0.25f32;
            w_q8.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                let q = (((r * 32 + b * 16 + i) % 127) as i8) - 64;
                w_q8.push(q as u8);
            }
        }
    }

    let mut out_q8_single = vec![0.0f32; seq_len * out_dim];
    let mut out_q8_multi = vec![0.0f32; seq_len * out_dim];

    matmul_row_tiled(&w_q8, GgmlType::Q8_0, in_dim, out_dim, &x, &mut out_q8_single, 1).unwrap();
    matmul_row_tiled(&w_q8, GgmlType::Q8_0, in_dim, out_dim, &x, &mut out_q8_multi, 4).unwrap();

    for i in 0..out_q8_single.len() {
        let diff = (out_q8_single[i] - out_q8_multi[i]).abs();
        assert!(diff < 1e-5, "Q8_0 multi-threaded mismatch at index {}: {} vs {}", i, out_q8_single[i], out_q8_multi[i]);
    }
}

#[test]
fn test_matmul_row_tiled_in_dim_zero() {
    let mut out = [0.0f32; 16];
    let res = matmul_row_tiled(&[], GgmlType::F32, 0, 16, &[], &mut out, 1);
    assert!(res.is_ok());

    let res_multi = matmul_row_tiled(&[], GgmlType::F32, 0, 16, &[], &mut out, 4);
    assert!(res_multi.is_ok());
}

#[test]
#[should_panic]
fn test_vec_dot_f16_undersized_panic() {
    let w = [0u8; 10];
    let x = [0.0f32; 6]; // requires 12 bytes
    vec_dot_f16(&w, &x);
}

#[test]
#[should_panic]
fn test_vec_dot_f32_undersized_panic() {
    let w = [0.0f32; 5];
    let x = [0.0f32; 6];
    vec_dot_f32(&w, &x);
}

#[test]
#[should_panic]
fn test_vec_dot_q8_0_undersized_panic() {
    let w = [0u8; 30];
    let x = [0.0f32; 32]; // requires 34 bytes
    vec_dot_q8_0(&w, &x);
}

#[test]
fn test_vec_dot_f32_bytes_unaligned() {
    let n = 67; // odd length
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1) - 2.0).collect();
    let w_floats: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05) + 0.5).collect();

    // Create a byte buffer with unaligned prefix (1 byte, 2 bytes, 3 bytes offset)
    for offset in [0, 1, 2, 3] {
        let mut buffer = vec![0u8; offset + n * 4 + 7];
        for i in 0..n {
            let bytes = w_floats[i].to_le_bytes();
            buffer[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&bytes);
        }

        let slice = &buffer[offset..offset + n * 4];
        let dot = vec_dot_f32_bytes(slice, &x);
        let ref_dot: f32 = w_floats.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        let diff = (dot - ref_dot).abs();
        assert!(diff < 1e-4, "Mismatch at offset {}: dot={}, ref={}", offset, dot, ref_dot);

        // Also test dispatcher
        let disp_dot = vec_dot(slice, GgmlType::F32, &x).unwrap();
        assert_eq!(disp_dot, dot);
    }
}

#[test]
fn test_vec_dot_q4_k_and_q6_k_partial_blocks() {
    let cols = 300; // 1 full block of 256 + 44 elements remainder
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.01) + 0.1).collect();

    // 2 blocks = 288 bytes for Q4_K
    let mut w_q4_k = vec![0u8; 2 * 144];
    w_q4_k[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes()); // d
    w_q4_k[2..4].copy_from_slice(&f32_to_f16(0.0).to_le_bytes());  // dmin
    w_q4_k[144..146].copy_from_slice(&f32_to_f16(0.5).to_le_bytes()); // d block 1
    w_q4_k[146..148].copy_from_slice(&f32_to_f16(0.0).to_le_bytes()); // dmin block 1

    let dot_q4_k = vec_dot_q4_k(&w_q4_k, &x);
    assert!(!dot_q4_k.is_nan());

    // 2 blocks = 420 bytes for Q6_K
    let mut w_q6_k = vec![0u8; 2 * 210];
    w_q6_k[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes()); // d block 0
    w_q6_k[418..420].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());  // d block 1

    let dot_q6_k = vec_dot_q6_k(&w_q6_k, &x);
    assert!(!dot_q6_k.is_nan());
}

#[test]
fn test_fused_swiglu_avx2_vs_scalar() {
    let n = 257; // Tests both AVX2 8-chunks and remainder
    let gate: Vec<f32> = (0..n).map(|i| ((i * 7) % 100) as f32 * 0.1 - 5.0).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i * 11) % 100) as f32 * 0.05 - 2.5).collect();

    let mut out_fused = vec![0.0f32; n];
    fused_swiglu_activation(&gate, &up, &mut out_fused);

    for i in 0..n {
        let g = gate[i];
        let ref_silu = g / (1.0 + (-g).exp());
        let ref_val = ref_silu * up[i];
        let diff = (out_fused[i] - ref_val).abs();
        assert!(
            diff < 1e-4,
            "SwiGLU mismatch at index {}: fused={}, ref={}, diff={}",
            i, out_fused[i], ref_val, diff
        );
    }
}

#[test]
fn test_fused_swiglu_activation_in_place_equivalence() {
    let n = 257;
    let gate: Vec<f32> = (0..n).map(|i| ((i * 7) % 100) as f32 * 0.1 - 5.0).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i * 11) % 100) as f32 * 0.05 - 2.5).collect();

    let mut out_out_of_place = vec![0.0f32; n];
    fused_swiglu_activation(&gate, &up, &mut out_out_of_place);

    let mut act_in_place = up.clone();
    fused_swiglu_activation_in_place(&gate, &mut act_in_place).unwrap();

    for i in 0..n {
        let diff = (act_in_place[i] - out_out_of_place[i]).abs();
        assert!(
            diff < 1e-6,
            "In-place SwiGLU mismatch at {}: in_place={}, out_of_place={}, diff={}",
            i, act_in_place[i], out_out_of_place[i], diff
        );
    }
}

#[test]
fn test_vec_dot_q8_0_and_q4_0_partial_blocks() {
    let test_dims = [35usize, 63, 101];

    for &cols in &test_dims {
        let n_blocks = cols.div_ceil(32);

        // 1. Q8_0 Partial Block Test
        let mut w_q8 = vec![0u8; n_blocks * 34];
        let mut ref_weights = vec![0.0f32; cols];

        for b in 0..n_blocks {
            let d_val = 0.5f32 + (b as f32) * 0.25;
            let d_f16 = f32_to_f16(d_val);
            w_q8[b * 34..b * 34 + 2].copy_from_slice(&d_f16.to_le_bytes());

            for i in 0..32 {
                let elem_idx = b * 32 + i;
                let q_val = ((i as i8) % 15) - 7;
                w_q8[b * 34 + 2 + i] = q_val as u8;
                if elem_idx < cols {
                    ref_weights[elem_idx] = (q_val as f32) * d_val;
                }
            }
        }

        let x0: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05) + 0.1).collect();
        let x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.02) + 0.3).collect();
        let x2: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.03) - 0.2).collect();
        let x3: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.04) + 0.5).collect();

        let dot_q8_0 = vec_dot_q8_0(&w_q8, &x0);
        let ref_q8_0: f32 = ref_weights.iter().zip(x0.iter()).map(|(w, x)| w * x).sum();
        assert!(
            (dot_q8_0 - ref_q8_0).abs() < 1e-3,
            "Q8_0 partial block mismatch at cols {}: got {}, ref {}",
            cols, dot_q8_0, ref_q8_0
        );

        let [y0, y1, y2, y3] = vec_dot_q8_0_4tok(&w_q8, &x0, &x1, &x2, &x3);
        let ref_y1: f32 = ref_weights.iter().zip(x1.iter()).map(|(w, x)| w * x).sum();
        let ref_y2: f32 = ref_weights.iter().zip(x2.iter()).map(|(w, x)| w * x).sum();
        let ref_y3: f32 = ref_weights.iter().zip(x3.iter()).map(|(w, x)| w * x).sum();
        assert!((y0 - ref_q8_0).abs() < 1e-3, "Q8_0 4tok y0 mismatch at cols {}", cols);
        assert!((y1 - ref_y1).abs() < 1e-3, "Q8_0 4tok y1 mismatch at cols {}", cols);
        assert!((y2 - ref_y2).abs() < 1e-3, "Q8_0 4tok y2 mismatch at cols {}", cols);
        assert!((y3 - ref_y3).abs() < 1e-3, "Q8_0 4tok y3 mismatch at cols {}", cols);

        // 2. Q4_0 Partial Block Test
        let mut w_q4 = vec![0u8; n_blocks * 18];
        let mut ref_weights_q4 = vec![0.0f32; cols];

        for b in 0..n_blocks {
            let d_val = 0.25f32 + (b as f32) * 0.125;
            let d_f16 = f32_to_f16(d_val);
            w_q4[b * 18..b * 18 + 2].copy_from_slice(&d_f16.to_le_bytes());

            for i in 0..16 {
                let lo_nib = (i % 16) as u8;
                let hi_nib = ((i + 3) % 16) as u8;
                w_q4[b * 18 + 2 + i] = lo_nib | (hi_nib << 4);

                let elem_lo = b * 32 + i;
                let elem_hi = b * 32 + i + 16;
                if elem_lo < cols {
                    ref_weights_q4[elem_lo] = ((lo_nib as i8 - 8) as f32) * d_val;
                }
                if elem_hi < cols {
                    ref_weights_q4[elem_hi] = ((hi_nib as i8 - 8) as f32) * d_val;
                }
            }
        }

        let dot_q4_0 = vec_dot_q4_0(&w_q4, &x0);
        let ref_q4_0: f32 = ref_weights_q4.iter().zip(x0.iter()).map(|(w, x)| w * x).sum();
        assert!(
            (dot_q4_0 - ref_q4_0).abs() < 1e-3,
            "Q4_0 partial block mismatch at cols {}: got {}, ref {}",
            cols, dot_q4_0, ref_q4_0
        );

        let [q4_y0, q4_y1, q4_y2, q4_y3] = vec_dot_q4_0_4tok(&w_q4, &x0, &x1, &x2, &x3);
        let ref_q4_y1: f32 = ref_weights_q4.iter().zip(x1.iter()).map(|(w, x)| w * x).sum();
        let ref_q4_y2: f32 = ref_weights_q4.iter().zip(x2.iter()).map(|(w, x)| w * x).sum();
        let ref_q4_y3: f32 = ref_weights_q4.iter().zip(x3.iter()).map(|(w, x)| w * x).sum();
        assert!((q4_y0 - ref_q4_0).abs() < 1e-3, "Q4_0 4tok y0 mismatch at cols {}", cols);
        assert!((q4_y1 - ref_q4_y1).abs() < 1e-3, "Q4_0 4tok y1 mismatch at cols {}", cols);
        assert!((q4_y2 - ref_q4_y2).abs() < 1e-3, "Q4_0 4tok y2 mismatch at cols {}", cols);
        assert!((q4_y3 - ref_q4_y3).abs() < 1e-3, "Q4_0 4tok y3 mismatch at cols {}", cols);
    }
}

#[test]
fn test_thread_pool_worker_panic_resilience() {
    let pool = ThreadPool::new(4);

    // Batch with worker panics: verify caller does not deadlock
    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    tasks.push(Box::new(|| {
        // Main task succeeds
    }));
    tasks.push(Box::new(|| {
        panic!("Simulated worker panic 1");
    }));
    tasks.push(Box::new(|| {
        panic!("Simulated worker panic 2");
    }));
    tasks.push(Box::new(|| {
        // Normal worker task
    }));

    // Worker/caller task panics must propagate as an Err (never Ok with
    // corrupted outputs), while the caller must not deadlock.
    let result = pool.execute_batch_scoped(tasks);
    assert!(
        result.is_err(),
        "task panics must be propagated as Err(GeruError) instead of Ok"
    );

    // Verify the thread pool workers survived and can execute subsequent tasks normally
    let executed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut subsequent = Vec::new();
    for _ in 0..4 {
        let exec = std::sync::Arc::clone(&executed);
        subsequent.push(move || {
            exec.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
    }

    pool.execute_batch_scoped(subsequent).expect("batch must execute without panicking tasks");
    assert_eq!(executed.load(std::sync::atomic::Ordering::SeqCst), 4);
}

#[test]
fn test_disjoint_output_buffer_write_at() {
    let mut buf = vec![0.0f32; 16];
    let disjoint = DisjointOutputBuffer {
        ptr: buf.as_mut_ptr(),
        len: buf.len(),
    };

    unsafe {
        disjoint.write(0, 1.23);
        disjoint.write_at(1, 4.56);
        disjoint.write_at(15, 7.89);
    }

    assert_eq!(buf[0], 1.23);
    assert_eq!(buf[1], 4.56);
    assert_eq!(buf[15], 7.89);
}

#[test]
fn test_gemm_ukernel_f16_bf16_f32_3r_4t() {
    let dims = [8, 16, 27, 32, 65, 128];

    for &dim in &dims {
        let x0: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.05).sin()).collect();
        let x1: Vec<f32> = (0..dim).map(|i| ((i + 1) as f32 * 0.05).cos()).collect();
        let x2: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.03 + 0.1).sin()).collect();
        let x3: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.04 - 0.2).cos()).collect();

        // 1. F16
        let mut w0_f16 = Vec::with_capacity(dim * 2);
        let mut w1_f16 = Vec::with_capacity(dim * 2);
        let mut w2_f16 = Vec::with_capacity(dim * 2);
        for i in 0..dim {
            w0_f16.extend_from_slice(&f32_to_f16((i as f32 * 0.07).cos()).to_le_bytes());
            w1_f16.extend_from_slice(&f32_to_f16(((i + 2) as f32 * 0.07).sin()).to_le_bytes());
            w2_f16.extend_from_slice(&f32_to_f16(((i + 5) as f32 * 0.07).cos()).to_le_bytes());
        }
        let res_f16 = gemm_ukernel_f16_3r_4t(&w0_f16, &w1_f16, &w2_f16, &x0, &x1, &x2, &x3);
        let ref_f16 = [
            [vec_dot_f16(&w0_f16, &x0), vec_dot_f16(&w0_f16, &x1), vec_dot_f16(&w0_f16, &x2), vec_dot_f16(&w0_f16, &x3)],
            [vec_dot_f16(&w1_f16, &x0), vec_dot_f16(&w1_f16, &x1), vec_dot_f16(&w1_f16, &x2), vec_dot_f16(&w1_f16, &x3)],
            [vec_dot_f16(&w2_f16, &x0), vec_dot_f16(&w2_f16, &x1), vec_dot_f16(&w2_f16, &x2), vec_dot_f16(&w2_f16, &x3)],
        ];
        for r in 0..3 {
            for t in 0..4 {
                let diff = (res_f16[r][t] - ref_f16[r][t]).abs();
                assert!(diff < 1e-4, "F16 ukernel mismatch at dim {}, row {}, tok {}: {} vs {}", dim, r, t, res_f16[r][t], ref_f16[r][t]);
            }
        }

        // 2. BF16
        let mut w0_bf16 = Vec::with_capacity(dim * 2);
        let mut w1_bf16 = Vec::with_capacity(dim * 2);
        let mut w2_bf16 = Vec::with_capacity(dim * 2);
        for i in 0..dim {
            w0_bf16.extend_from_slice(&f32_to_bf16((i as f32 * 0.07).cos()).to_le_bytes());
            w1_bf16.extend_from_slice(&f32_to_bf16(((i + 2) as f32 * 0.07).sin()).to_le_bytes());
            w2_bf16.extend_from_slice(&f32_to_bf16(((i + 5) as f32 * 0.07).cos()).to_le_bytes());
        }
        let res_bf16 = gemm_ukernel_bf16_3r_4t(&w0_bf16, &w1_bf16, &w2_bf16, &x0, &x1, &x2, &x3);
        let ref_bf16 = [
            [vec_dot_bf16(&w0_bf16, &x0), vec_dot_bf16(&w0_bf16, &x1), vec_dot_bf16(&w0_bf16, &x2), vec_dot_bf16(&w0_bf16, &x3)],
            [vec_dot_bf16(&w1_bf16, &x0), vec_dot_bf16(&w1_bf16, &x1), vec_dot_bf16(&w1_bf16, &x2), vec_dot_bf16(&w1_bf16, &x3)],
            [vec_dot_bf16(&w2_bf16, &x0), vec_dot_bf16(&w2_bf16, &x1), vec_dot_bf16(&w2_bf16, &x2), vec_dot_bf16(&w2_bf16, &x3)],
        ];
        for r in 0..3 {
            for t in 0..4 {
                let diff = (res_bf16[r][t] - ref_bf16[r][t]).abs();
                assert!(diff < 1e-4, "BF16 ukernel mismatch at dim {}, row {}, tok {}: {} vs {}", dim, r, t, res_bf16[r][t], ref_bf16[r][t]);
            }
        }

        // 3. F32
        let mut w0_f32 = Vec::with_capacity(dim * 4);
        let mut w1_f32 = Vec::with_capacity(dim * 4);
        let mut w2_f32 = Vec::with_capacity(dim * 4);
        for i in 0..dim {
            w0_f32.extend_from_slice(&((i as f32 * 0.07).cos()).to_le_bytes());
            w1_f32.extend_from_slice(&(((i + 2) as f32 * 0.07).sin()).to_le_bytes());
            w2_f32.extend_from_slice(&(((i + 5) as f32 * 0.07).cos()).to_le_bytes());
        }
        let res_f32 = gemm_ukernel_f32_3r_4t(&w0_f32, &w1_f32, &w2_f32, &x0, &x1, &x2, &x3);
        let ref_f32 = [
            [vec_dot_f32_bytes(&w0_f32, &x0), vec_dot_f32_bytes(&w0_f32, &x1), vec_dot_f32_bytes(&w0_f32, &x2), vec_dot_f32_bytes(&w0_f32, &x3)],
            [vec_dot_f32_bytes(&w1_f32, &x0), vec_dot_f32_bytes(&w1_f32, &x1), vec_dot_f32_bytes(&w1_f32, &x2), vec_dot_f32_bytes(&w1_f32, &x3)],
            [vec_dot_f32_bytes(&w2_f32, &x0), vec_dot_f32_bytes(&w2_f32, &x1), vec_dot_f32_bytes(&w2_f32, &x2), vec_dot_f32_bytes(&w2_f32, &x3)],
        ];
        for r in 0..3 {
            for t in 0..4 {
                let diff = (res_f32[r][t] - ref_f32[r][t]).abs();
                assert!(diff < 1e-4, "F32 ukernel mismatch at dim {}, row {}, tok {}: {} vs {}", dim, r, t, res_f32[r][t], ref_f32[r][t]);
            }
        }
    }
}

#[test]
fn test_gemm_ukernel_q8_0_and_q4_0_3r_4t() {
    let dims: [usize; 5] = [32, 48, 64, 75, 128];

    for &dim in &dims {
        let x0: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.03).sin()).collect();
        let x1: Vec<f32> = (0..dim).map(|i| ((i + 1) as f32 * 0.03).cos()).collect();
        let x2: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.02 + 0.1).sin()).collect();
        let x3: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.04 - 0.2).cos()).collect();

        // 1. Q8_0
        let n_blocks_q8 = dim.div_ceil(32);
        let mut w0_q8 = Vec::with_capacity(n_blocks_q8 * 34);
        let mut w1_q8 = Vec::with_capacity(n_blocks_q8 * 34);
        let mut w2_q8 = Vec::with_capacity(n_blocks_q8 * 34);
        for b in 0..n_blocks_q8 {
            w0_q8.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
            w1_q8.extend_from_slice(&f32_to_f16(0.50).to_le_bytes());
            w2_q8.extend_from_slice(&f32_to_f16(0.125).to_le_bytes());
            for i in 0..32 {
                w0_q8.push((((b * 32 + i) % 127) as i8 - 64) as u8);
                w1_q8.push(((((b + 1) * 32 + i) % 127) as i8 - 64) as u8);
                w2_q8.push(((((b + 2) * 32 + i) % 127) as i8 - 64) as u8);
            }
        }
        let res_q8 = gemm_ukernel_q8_0_3r_4t(&w0_q8, &w1_q8, &w2_q8, &x0, &x1, &x2, &x3);
        let ref_q8 = [
            [vec_dot_q8_0(&w0_q8, &x0), vec_dot_q8_0(&w0_q8, &x1), vec_dot_q8_0(&w0_q8, &x2), vec_dot_q8_0(&w0_q8, &x3)],
            [vec_dot_q8_0(&w1_q8, &x0), vec_dot_q8_0(&w1_q8, &x1), vec_dot_q8_0(&w1_q8, &x2), vec_dot_q8_0(&w1_q8, &x3)],
            [vec_dot_q8_0(&w2_q8, &x0), vec_dot_q8_0(&w2_q8, &x1), vec_dot_q8_0(&w2_q8, &x2), vec_dot_q8_0(&w2_q8, &x3)],
        ];
        for r in 0..3 {
            for t in 0..4 {
                let diff = (res_q8[r][t] - ref_q8[r][t]).abs();
                assert!(diff < 1e-4, "Q8_0 ukernel mismatch at dim {}, row {}, tok {}: {} vs {}", dim, r, t, res_q8[r][t], ref_q8[r][t]);
            }
        }

        // 2. Q4_0
        let n_blocks_q4 = dim.div_ceil(32);
        let mut w0_q4 = Vec::with_capacity(n_blocks_q4 * 18);
        let mut w1_q4 = Vec::with_capacity(n_blocks_q4 * 18);
        let mut w2_q4 = Vec::with_capacity(n_blocks_q4 * 18);
        for b in 0..n_blocks_q4 {
            w0_q4.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
            w1_q4.extend_from_slice(&f32_to_f16(0.50).to_le_bytes());
            w2_q4.extend_from_slice(&f32_to_f16(0.125).to_le_bytes());
            for i in 0..16 {
                let v0 = ((b * 16 + i) % 16) as u8;
                let v1 = (((b + 1) * 16 + i) % 16) as u8;
                let v2 = (((b + 2) * 16 + i) % 16) as u8;
                w0_q4.push(v0 | (v0 << 4));
                w1_q4.push(v1 | (v1 << 4));
                w2_q4.push(v2 | (v2 << 4));
            }
        }
        let res_q4 = gemm_ukernel_q4_0_3r_4t(&w0_q4, &w1_q4, &w2_q4, &x0, &x1, &x2, &x3);
        let ref_q4 = [
            [vec_dot_q4_0(&w0_q4, &x0), vec_dot_q4_0(&w0_q4, &x1), vec_dot_q4_0(&w0_q4, &x2), vec_dot_q4_0(&w0_q4, &x3)],
            [vec_dot_q4_0(&w1_q4, &x0), vec_dot_q4_0(&w1_q4, &x1), vec_dot_q4_0(&w1_q4, &x2), vec_dot_q4_0(&w1_q4, &x3)],
            [vec_dot_q4_0(&w2_q4, &x0), vec_dot_q4_0(&w2_q4, &x1), vec_dot_q4_0(&w2_q4, &x2), vec_dot_q4_0(&w2_q4, &x3)],
        ];
        for r in 0..3 {
            for t in 0..4 {
                let diff = (res_q4[r][t] - ref_q4[r][t]).abs();
                assert!(diff < 1e-4, "Q4_0 ukernel mismatch at dim {}, row {}, tok {}: {} vs {}", dim, r, t, res_q4[r][t], ref_q4[r][t]);
            }
        }
    }
}

#[test]
fn test_q8_1_quantization_and_dot() {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        println!("has_avx2: {}", is_x86_feature_detected!("avx2"));
        println!("has_avx512f: {}", is_x86_feature_detected!("avx512f"));
        println!("has_avx512vl: {}", is_x86_feature_detected!("avx512vl"));
        println!("has_avx512vnni: {}", is_x86_feature_detected!("avx512vnni"));
        println!("has_avxvnni: {}", is_x86_feature_detected!("avxvnni"));

        #[target_feature(enable = "avx512f,avx512vnni")]
        unsafe fn test_vnni512_call() {
            let zero = _mm512_setzero_si512();
            let ones_u8 = _mm512_set1_epi8(2);
            let ones_i8 = _mm512_set1_epi8(3);
            let res = _mm512_dpbusd_epi32(zero, ones_u8, ones_i8);
            let mut out = [0i32; 16];
            _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, res);
            println!("vnni512 result: {:?}", out);
        }

        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni") {
            unsafe { test_vnni512_call() };
        }
    }
    let dims: [usize; 5] = [32, 48, 64, 96, 128];

    for &dim in &dims {
        let x: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.05).sin()).collect();
        let n_blocks = dim.div_ceil(32);
        let mut x_q8_1 = vec![BlockQ8_1::default(); n_blocks];
        quantize_row_q8_1(&x, &mut x_q8_1);

        let mut w_bytes = Vec::with_capacity(n_blocks * 34);
        for b in 0..n_blocks {
            w_bytes.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
            for i in 0..32 {
                let q = (((b * 32 + i) % 127) as i8) - 64;
                w_bytes.push(q as u8);
            }
        }

        let dot_q8_0_q8_1 = vec_dot_q8_0_q8_1(&w_bytes, &x_q8_1, dim);
        let dot_q8_0_fp32 = vec_dot_q8_0(&w_bytes, &x);

        // Q8_1 dynamic quantization should have high correlation / close agreement
        let diff = (dot_q8_0_q8_1 - dot_q8_0_fp32).abs();
        let rel_err = diff / dot_q8_0_fp32.abs().max(1.0);
        assert!(rel_err < 0.05, "Q8_1 dot product rel_err {} too large at dim {}: {} vs {}", rel_err, dim, dot_q8_0_q8_1, dot_q8_0_fp32);
    }
}

#[test]
fn test_matmul_row_tiled_irregular_geometries() {
    let configs = [
        (65, 128, 7),
        (128, 65, 4),
        (33, 49, 3),
        (128, 128, 1),
    ];

    for (in_dim, out_dim, seq_len) in configs {
        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|i| (i as f32 * 0.02).sin())
            .collect();

        // 1. F16
        let mut w_f16 = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w_f16.extend_from_slice(&f32_to_f16(((r * 13 + c * 7) % 100) as f32 * 0.01 - 0.5).to_le_bytes());
            }
        }
        let mut out_f16_1 = vec![0.0f32; seq_len * out_dim];
        let mut out_f16_4 = vec![0.0f32; seq_len * out_dim];
        matmul_row_tiled(&w_f16, GgmlType::F16, in_dim, out_dim, &x, &mut out_f16_1, 1).unwrap();
        matmul_row_tiled(&w_f16, GgmlType::F16, in_dim, out_dim, &x, &mut out_f16_4, 4).unwrap();
        for i in 0..out_f16_1.len() {
            let diff = (out_f16_1[i] - out_f16_4[i]).abs();
            assert!(diff < 1e-4, "F16 thread mismatch at index {}: {} vs {}", i, out_f16_1[i], out_f16_4[i]);
        }

        // 2. F32
        let mut w_f32 = Vec::with_capacity(out_dim * in_dim * 4);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w_f32.extend_from_slice(&(((r * 13 + c * 7) % 100) as f32 * 0.01 - 0.5).to_le_bytes());
            }
        }
        let mut out_f32_1 = vec![0.0f32; seq_len * out_dim];
        let mut out_f32_4 = vec![0.0f32; seq_len * out_dim];
        matmul_row_tiled(&w_f32, GgmlType::F32, in_dim, out_dim, &x, &mut out_f32_1, 1).unwrap();
        matmul_row_tiled(&w_f32, GgmlType::F32, in_dim, out_dim, &x, &mut out_f32_4, 4).unwrap();
        for i in 0..out_f32_1.len() {
            let diff = (out_f32_1[i] - out_f32_4[i]).abs();
            assert!(diff < 1e-4, "F32 thread mismatch at index {}: {} vs {}", i, out_f32_1[i], out_f32_4[i]);
        }

        // 3. Q8_0 (Testing dynamic Q8_1 activation quantization + AVX-512 VNNI / AVX2 paths)
        let n_blocks = in_dim.div_ceil(32);
        let mut w_q8_0 = Vec::with_capacity(out_dim * n_blocks * 34);
        for r in 0..out_dim {
            for b in 0..n_blocks {
                w_q8_0.extend_from_slice(&f32_to_f16(0.125).to_le_bytes());
                for c in 0..32 {
                    let q = (((r * 11 + b * 32 + c) % 127) as i8) - 64;
                    w_q8_0.push(q as u8);
                }
            }
        }
        let mut out_q8_0_1 = vec![0.0f32; seq_len * out_dim];
        let mut out_q8_0_4 = vec![0.0f32; seq_len * out_dim];
        matmul_row_tiled(&w_q8_0, GgmlType::Q8_0, in_dim, out_dim, &x, &mut out_q8_0_1, 1).unwrap();
        matmul_row_tiled(&w_q8_0, GgmlType::Q8_0, in_dim, out_dim, &x, &mut out_q8_0_4, 4).unwrap();
        for i in 0..out_q8_0_1.len() {
            let diff = (out_q8_0_1[i] - out_q8_0_4[i]).abs();
            assert!(diff < 1e-4, "Q8_0 thread mismatch at index {}: {} vs {}", i, out_q8_0_1[i], out_q8_0_4[i]);
        }
    }
}

#[test]
fn test_vnni_and_avx2_q8_0_q8_1_equivalence() {
    let dim = 128;
    let n_blocks = dim / 32;

    let x0: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.05).sin()).collect();
    let x1: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.07).cos()).collect();
    let x2: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.03 + 1.0).sin()).collect();
    let x3: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.09 - 0.5).cos()).collect();

    let mut q0 = vec![BlockQ8_1::default(); n_blocks];
    let mut q1 = vec![BlockQ8_1::default(); n_blocks];
    let mut q2 = vec![BlockQ8_1::default(); n_blocks];
    let mut q3 = vec![BlockQ8_1::default(); n_blocks];

    quantize_row_q8_1(&x0, &mut q0);
    quantize_row_q8_1(&x1, &mut q1);
    quantize_row_q8_1(&x2, &mut q2);
    quantize_row_q8_1(&x3, &mut q3);

    let make_row = |seed: usize| {
        let mut row = Vec::with_capacity(n_blocks * 34);
        for b in 0..n_blocks {
            row.extend_from_slice(&f32_to_f16(0.0625 * ((seed + b) % 4 + 1) as f32).to_le_bytes());
            for i in 0..32 {
                let val = (((seed * 31 + b * 32 + i) % 125) as i8) - 62;
                row.push(val as u8);
            }
        }
        row
    };

    let w0 = make_row(1);
    let w1 = make_row(2);
    let w2 = make_row(3);

    // Test 1: vec_dot_q8_0_q8_1
    let dot0 = vec_dot_q8_0_q8_1(&w0, &q0, dim);
    assert!(!dot0.is_nan());

    // Test 2: vec_dot_q8_0_q8_1_4tok
    let dots_4tok = vec_dot_q8_0_q8_1_4tok(&w0, &q0, &q1, &q2, &q3, dim);
    assert!((dots_4tok[0] - dot0).abs() < 1e-4, "4tok[0] {} vs single dot {}", dots_4tok[0], dot0);

    // Test 3: gemm_ukernel_q8_0_q8_1_3r_4t
    let tile_res = gemm_ukernel_q8_0_q8_1_3r_4t(&w0, &w1, &w2, &q0, &q1, &q2, &q3, dim);
    for t in 0..4 {
        assert!((tile_res[0][t] - dots_4tok[t]).abs() < 1e-4, "Tile row 0 tok {} mismatch: {} vs {}", t, tile_res[0][t], dots_4tok[t]);
    }

    // Test 4: gemm_ukernel_q8_0_q8_1_4r_4t parity with MR=3 and scalar dots
    let w3 = make_row(4);
    let dots_4tok_w3 = vec_dot_q8_0_q8_1_4tok(&w3, &q0, &q1, &q2, &q3, dim);
    let tile_res_4r = gemm_ukernel_q8_0_q8_1_4r_4t(&w0, &w1, &w2, &w3, &q0, &q1, &q2, &q3, dim);
    for t in 0..4 {
        assert!((tile_res_4r[0][t] - dots_4tok[t]).abs() < 1e-4, "4r Tile row 0 tok {} mismatch: {} vs {}", t, tile_res_4r[0][t], dots_4tok[t]);
        assert!((tile_res_4r[0][t] - tile_res[0][t]).abs() < 1e-4, "4r vs 3r row 0 tok {} mismatch: {} vs {}", t, tile_res_4r[0][t], tile_res[0][t]);
        assert!((tile_res_4r[1][t] - tile_res[1][t]).abs() < 1e-4, "4r vs 3r row 1 tok {} mismatch: {} vs {}", t, tile_res_4r[1][t], tile_res[1][t]);
        assert!((tile_res_4r[2][t] - tile_res[2][t]).abs() < 1e-4, "4r vs 3r row 2 tok {} mismatch: {} vs {}", t, tile_res_4r[2][t], tile_res[2][t]);
        assert!((tile_res_4r[3][t] - dots_4tok_w3[t]).abs() < 1e-4, "4r Tile row 3 tok {} mismatch: {} vs {}", t, tile_res_4r[3][t], dots_4tok_w3[t]);
    }

    // Saturation regression check: full-range [-127..127] quantized weights &
    // activations exceed signed i16 bounds inside `maddubs_epi16` if biased by XOR 0x80.
    // Verify 1t, 4tok, 3r_4t, and 4r_4t match an exact integer reference without saturation.
    let make_extreme_row = |sign: i8| {
        let mut row = Vec::with_capacity(n_blocks * 34);
        for b in 0..n_blocks {
            row.extend_from_slice(&f32_to_f16(0.25 * (b + 1) as f32).to_le_bytes());
            for i in 0..32 {
                let q = if (i + b) % 2 == 0 { 127i8 * sign } else { -127i8 * sign };
                row.push(q as u8);
            }
        }
        row
    };
    let ew0 = make_extreme_row(1);
    let ew1 = make_extreme_row(-1);
    let ew2 = make_extreme_row(1);
    let ew3 = make_extreme_row(-1);
    let make_extreme_x = |sign: f32| -> (Vec<BlockQ8_1>, [f32; 4]) {
        let mut blks = vec![BlockQ8_1::default(); n_blocks];
        for b in 0..n_blocks {
            let mut qs = [0i8; 32];
            for i in 0..32 {
                qs[i] = if (i + b) % 2 == 0 {
                    (127.0 * sign) as i8
                } else {
                    (-127.0 * sign) as i8
                };
            }
            blks[b] = BlockQ8_1::new(0.5, qs);
        }
        // Reference dot against each extreme weight row
        let mut expected = [0.0f32; 4];
        for (r, w) in [&ew0, &ew1, &ew2, &ew3].iter().enumerate() {
            let mut s = 0.0f32;
            for b in 0..n_blocks {
                let dw = geru_rt::quant::f16_to_f32(u16::from_le_bytes([w[b * 34], w[b * 34 + 1]]));
                let mut acc = 0i32;
                for i in 0..32 {
                    acc += (w[b * 34 + 2 + i] as i8 as i32) * (blks[b].qs[i] as i32);
                }
                s += (dw * blks[b].d) * (acc as f32);
            }
            expected[r] = s;
        }
        (blks, expected)
    };
    let (ex0, ref0) = make_extreme_x(1.0);
    let (ex1, ref1) = make_extreme_x(-1.0);
    let (ex2, ref2) = make_extreme_x(1.0);
    let (ex3, ref3) = make_extreme_x(-1.0);
    let edot0 = vec_dot_q8_0_q8_1(&ew0, &ex0, dim);
    assert!((edot0 - ref0[0]).abs() < 1e-3, "1t extreme saturation check: {} vs {}", edot0, ref0[0]);
    let edot_4tok = vec_dot_q8_0_q8_1_4tok(&ew0, &ex0, &ex1, &ex2, &ex3, dim);
    for (t, r) in [ref0[0], ref1[0], ref2[0], ref3[0]].iter().enumerate() {
        assert!((edot_4tok[t] - r).abs() < 1e-3, "4tok extreme saturation check t={}: {} vs {}", t, edot_4tok[t], r);
    }
    let etile3 = gemm_ukernel_q8_0_q8_1_3r_4t(&ew0, &ew1, &ew2, &ex0, &ex1, &ex2, &ex3, dim);
    let etile4 = gemm_ukernel_q8_0_q8_1_4r_4t(&ew0, &ew1, &ew2, &ew3, &ex0, &ex1, &ex2, &ex3, dim);
    let refs = [ref0, ref1, ref2, ref3];
    for r in 0..4 {
        for t in 0..4 {
            assert!((etile4[r][t] - refs[t][r]).abs() < 1e-3, "4r_4t extreme saturation r={} t={}: {} vs {}", r, t, etile4[r][t], refs[t][r]);
            if r < 3 {
                assert!((etile3[r][t] - refs[t][r]).abs() < 1e-3, "3r_4t extreme saturation r={} t={}: {} vs {}", r, t, etile3[r][t], refs[t][r]);
            }
        }
    }
}

#[test]
fn test_thread_pool_spin_then_park_barrier() {
    let pool = ThreadPool::new(4);
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    // Stress test rapid batch execution with 1,000 batches
    for _ in 0..1000 {
        let mut tasks = Vec::with_capacity(4);
        for _ in 0..4 {
            let c = std::sync::Arc::clone(&counter);
            tasks.push(move || {
                c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
        }
        pool.execute_batch_scoped(tasks).expect("batch must execute without panicking tasks");
    }

    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 4000);
}

#[test]
fn test_quantize_row_q8_1_parity() {
    let test_dims: [usize; 8] = [32, 64, 128, 256, 896, 2560, 4096, 70];
    for &dim in &test_dims {
        let x: Vec<f32> = (0..dim)
            .map(|i| ((i as f32 * 0.13).sin() * 15.0) - ((i % 7) as f32))
            .collect();

        let n_blocks = dim.div_ceil(32);
        let mut out_simd = vec![BlockQ8_1::default(); n_blocks];
        let mut out_scalar = vec![BlockQ8_1::default(); n_blocks];

        quantize_row_q8_1(&x, &mut out_simd);
        quantize_row_q8_1_scalar(&x, &mut out_scalar);

        for b in 0..n_blocks {
            assert!(
                (out_simd[b].d - out_scalar[b].d).abs() < 1e-6,
                "Delta scale mismatch at block {}: SIMD {} vs scalar {}",
                b,
                out_simd[b].d,
                out_scalar[b].d
            );
            assert_eq!(
                out_simd[b].s,
                out_scalar[b].s,
                "block-sum s mismatch at dim {}, block {}: SIMD {} vs scalar {}",
                dim,
                b,
                out_simd[b].s,
                out_scalar[b].s
            );
            for i in 0..32 {
                let diff = (out_simd[b].qs[i] as i32 - out_scalar[b].qs[i] as i32).abs();
                assert!(
                    diff <= 1,
                    "Quantized value mismatch at dim {}, block {}, elem {}: SIMD {} vs scalar {}",
                    dim,
                    b,
                    i,
                    out_simd[b].qs[i],
                    out_scalar[b].qs[i]
                );
            }
        }
    }
}

// Two-stage register-fused SwiGLU (MC=32) -> BlockQ8_1 + fused
// W_down in-place residual

/// Builds this repo's compact 34-byte Q8_0 weight blocks: `d` as f16 LE at
/// offset 0, then 32 quantized bytes.
fn stepd_make_q8_0_weights(rows: usize, cols: usize) -> Vec<u8> {
    let n_blocks = cols / 32;
    let d16_le = 0x3C00u16.to_le_bytes(); // f16 of 1.0
    let mut out = Vec::with_capacity(rows * n_blocks * 34);
    let mut r = 0x9E3779B97F4A7C15u64;
    for _row in 0..rows {
        for _b in 0..n_blocks {
            out.extend_from_slice(&d16_le);
            let mut vals = [0i8; 32];
            for v in vals.iter_mut() {
                let x = ((r % 251) as i32) - 125;
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                *v = x as i8;
            }
            out.extend_from_slice(&vals.map(|v| v as u8));
        }
    }
    out
}

fn stepd_next_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state % 2_000_000) as f32 - 1_000_000.0) / 1_000_000.0
}

#[test]
fn test_fused_swiglu_q8_1_bitidentical_to_fp32_quantize_flow() {
    // The fused epilogue must produce the exact same BlockQ8_1 blocks as the
    // pre-fusion flow (FP32 staging buffer -> quantize_matrix_q8_1), so the
    // fused two-stage path never changes embedding numerics.
    let d_model = 64 * 32usize;
    let d_ffn = 216 * 32usize; // 6912 = 216 whole BlockQ8_1 tiles per token
    let seq = 96usize;
    let mut rng = 0x2545F4914F6CDD1Du64;
    let normed: Vec<f32> = (0..seq * d_model).map(|_| stepd_next_f32(&mut rng) * 0.5).collect();
    let gate_w = stepd_make_q8_0_weights(d_ffn, d_model);
    let up_w = stepd_make_q8_0_weights(d_ffn, d_model);

    // Reference (pre-fusion): FP32 SwiGLU flow, then quantize.
    let nb_model = d_model / 32;
    let nb_ffn = d_ffn / 32;
    let mut q_normed = vec![BlockQ8_1::default(); seq * nb_model];
    geru_rt::kernels::quantize_matrix_q8_1(&normed, d_model, &mut q_normed, 8).expect("normed quantize");
    let mut ffn_act = vec![0.0f32; seq * d_ffn];
    matmul_fused_swiglu_row_tiled(
        &gate_w, &up_w, GgmlType::Q8_0, d_model, d_ffn, seq, &normed, Some(&q_normed), None,
        &mut ffn_act, false, 8,
    )
    .expect("ref swiglu");
    let mut ref_q = vec![BlockQ8_1::default(); seq * nb_ffn];
    geru_rt::kernels::quantize_matrix_q8_1(&ffn_act, d_ffn, &mut ref_q, 8).expect("ref quantize");

    // Fused flow into a two-region scratch (region B right after region A).
    let mut q_scratch = vec![BlockQ8_1::default(); seq * (nb_model + nb_ffn)];
    geru_rt::kernels::quantize_matrix_q8_1(&normed, d_model, &mut q_scratch[..seq * nb_model], 8)
        .expect("region A quantize");
    let (a, b) = q_scratch.split_at_mut(seq * nb_model);
    geru_rt::kernels::matmul_fused_swiglu_q8_1_row_tiled(
        &gate_w, &up_w, GgmlType::Q8_0, d_model, d_ffn, seq, &normed, Some(&*a), None, b, None, 8,
        None, None, false,
    )
    .expect("fused swiglu");

    for p in 0..seq {
        for t in 0..nb_ffn {
            let idx = p * nb_ffn + t;
            let r = &ref_q[idx];
            let n = &b[idx];
            assert_eq!(r.d.to_bits(), n.d.to_bits(), "d bit-diff at tok={p} tile={t}");
            assert_eq!(r.s, n.s, "s bit-diff at tok={p} tile={t}");
            assert_eq!(r.qs, n.qs, "qs bit-diff at tok={p} tile={t}");
        }
    }
}

#[test]
fn test_fused_w_down_residual_accum_matches_write_then_add() {
    // The in-place residual epilogue must produce bit-identical hidden values
    // compared to (plain GEMM into a staging buffer, then +=), including under
    // 8-thread work stealing, and the scatter row-map variant must produce the
    // same scattered rows.
    let in_dim = 216 * 32usize; // d_ffn-like K = 6912
    let out_dim = 40 * 32usize; // 1280
    let seq = 40usize; // divisible by 4 to also exercise the 4-token fast path
    let d_model = out_dim;
    let mut rng = 0xDEADBEEFCAFEBABEu64;
    let mut q8_1_in = Vec::with_capacity(seq * (in_dim / 32));
    for _p in 0..seq {
        for _b in 0..(in_dim / 32) {
            let mut vals = [0f32; 32];
            for v in &mut vals {
                *v = stepd_next_f32(&mut rng) * 0.05;
            }
            let mut blk = vec![BlockQ8_1::default(); 1];
            quantize_row_q8_1(&vals, &mut blk);
            q8_1_in.push(blk[0]);
        }
    }
    let w = stepd_make_q8_0_weights(out_dim, in_dim);

    // Residual already present in hidden.
    let mut hidden_ref = vec![0.0f32; seq * d_model];
    for h in hidden_ref.iter_mut() {
        *h = stepd_next_f32(&mut rng) * 2.0;
    }
    let hidden_pre = hidden_ref.clone();

    // Reference: plain q8-1-only GEMM into a staging buffer, then float +=.
    let mut stage = vec![0f32; seq * d_model];
    geru_rt::kernels::matmul_row_tiled_q8_1_only(
        &w, GgmlType::Q8_0, in_dim, d_model, &q8_1_in, seq, &mut stage, "w_down_ref", 8,
    )
    .expect("ref gemm");
    for p in 0..seq {
        for i in 0..d_model {
            hidden_ref[p * d_model + i] += stage[p * d_model + i];
        }
    }

    // Fused: accumulate directly into hidden (identity rows, 8 threads).
    let mut hidden_fused = hidden_pre.clone();
    geru_rt::kernels::matmul_row_tiled_q8_1_residual_accum(
        &w, GgmlType::Q8_0, in_dim, d_model, &q8_1_in, seq, &mut hidden_fused, None,
        "w_down_fused", 8,
    )
    .expect("fused gemm");
    assert_eq!(hidden_ref, hidden_fused, "identity-row fused residual mismatch");

    // Scatter variant: activation row p -> destination row map[p]*2, others 0.
    let map: Vec<usize> = (0..seq).map(|p| p * 2).collect();
    let mut hidden_scatter = vec![0.0f32; seq * 2 * d_model];
    for p in 0..seq {
        let d = map[p] * d_model;
        for i in 0..d_model {
            hidden_scatter[d + i] = hidden_pre[p * d_model + i];
        }
    }
    geru_rt::kernels::matmul_row_tiled_q8_1_residual_accum(
        &w, GgmlType::Q8_0, in_dim, d_model, &q8_1_in, seq, &mut hidden_scatter, Some(&map[..]),
        "w_down_scatter", 8,
    )
    .expect("scatter gemm");
    for p in 0..seq {
        let d = map[p] * d_model;
        for i in 0..d_model {
            assert_eq!(
                hidden_ref[p * d_model + i],
                hidden_scatter[d + i],
                "scatter mismatch at activation row {p} col {i}"
            );
        }
    }
}

#[test]
fn test_fused_w_down_residual_accum_rejects_bad_row_maps() {
    let in_dim = 512usize;
    let out_dim = 256usize;
    let seq = 8usize;
    let w = stepd_make_q8_0_weights(out_dim, in_dim);
    let mut q8_1_in = Vec::with_capacity(seq * (in_dim / 32));
    for _p in 0..seq {
        for _b in 0..(in_dim / 32) {
            let mut blk = vec![BlockQ8_1::default(); 1];
            quantize_row_q8_1(&[0.0f32; 32], &mut blk);
            q8_1_in.push(blk[0]);
        }
    }
    let mut out = vec![0f32; seq * out_dim];
    // duplicate destinations must be rejected (rows must map disjointly)
    let dup = vec![0usize; seq];
    assert!(geru_rt::kernels::matmul_row_tiled_q8_1_residual_accum(
        &w, GgmlType::Q8_0, in_dim, out_dim, &q8_1_in, seq, &mut out, Some(&dup[..]),
        "w", 8,
    )
    .is_err(), "duplicate map destinations must be rejected");
    // out-of-range destination must be rejected
    let oob: Vec<usize> = (0..seq).map(|p| p + out_dim).collect();
    assert!(geru_rt::kernels::matmul_row_tiled_q8_1_residual_accum(
        &w, GgmlType::Q8_0, in_dim, out_dim, &q8_1_in, seq, &mut out, Some(&oob[..]),
        "w", 8,
    )
    .is_err(), "out-of-range map destinations must be rejected");
}

// 512-bit ZMM VNNI microkernel (MR = 4, NR = 8)

/// Q8_0 weight bytes with RANDOM per-block f16 scales (unlike
/// `stepd_make_q8_0_weights` whose `d` is always 1.0): exercises the packed
/// `_mm_cvtph_ps` XMM scale-splat path of the 512-bit kernel.
fn stepe_make_q8_0_weights_random_d(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
    let n_blocks = cols / 32;
    let mut out = Vec::with_capacity(rows * n_blocks * 34);
    for _row in 0..rows {
        for _b in 0..n_blocks {
            let d = stepd_next_f32(rng) * 0.2 + 0.05;
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            let mut vals = [0i8; 32];
            for v in vals.iter_mut() {
                let x = ((*rng % 251) as i32) - 125;
                *v = x as i8;
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
            }
            out.extend_from_slice(&vals.map(|v| v as u8));
        }
    }
    out
}

#[test]
fn test_blockq8_1_pair_layout_contract() {
    assert_eq!(std::mem::size_of::<BlockQ8_1Pair>(), 128, "pair struct must stay 128 bytes");
    assert_eq!(std::mem::align_of::<BlockQ8_1Pair>(), 64, "pair struct must be 64-byte aligned");
    let arr = [BlockQ8_1Pair::default(), BlockQ8_1Pair::default()];
    let base = arr.as_ptr() as usize;
    assert_eq!(base % 64, 0, "array base must be 64-byte aligned");
    for (i, p) in arr.iter().enumerate() {
        assert_eq!(p.qs_pair.len(), 64);
        assert_eq!(p.dx_pair.len(), 16);
        assert_eq!(
            (p as *const _ as usize - base),
            i * 128,
            "pair stride must be exactly 128 bytes"
        );
    }
}

#[test]
fn test_quantize_pair_block_matches_token_major() {
    // The pair chunk quantizer must be bit-identical to quantize_row_q8_1 per
    // token row (same amax/127 scale, same round-to-nearest-even core); only
    // the memory arrangement differs.
    let mut rng = 0xABCDEF9876543210u64;
    for &dim in &[32usize, 64, 256] {
        let rows: Vec<Vec<f32>> = (0..8)
            .map(|t| {
                (0..dim)
                    .map(|_| stepd_next_f32(&mut rng) * 3.0 * (1.0 + (t as f32) * 0.25))
                    .collect()
            })
            .collect();

        for j in 0..4usize {
            for b in 0..dim.div_ceil(32) {
                let x0 = &rows[2 * j][b * 32..(b + 1) * 32];
                let x1 = &rows[2 * j + 1][b * 32..(b + 1) * 32];
                let mut pair = BlockQ8_1Pair::default();
                quantize_pair_block_q8_1(x0, x1, &mut pair);

                let mut blk_a = vec![BlockQ8_1::default(); 1];
                let mut blk_b = vec![BlockQ8_1::default(); 1];
                quantize_row_q8_1(x0, &mut blk_a);
                quantize_row_q8_1(x1, &mut blk_b);
                let (ref_a, ref_b) = (&blk_a[0], &blk_b[0]);

                let mut got_a = [0i8; 32];
                let mut got_b = [0i8; 32];
                got_a.copy_from_slice(&pair.qs_pair[0..32]);
                got_b.copy_from_slice(&pair.qs_pair[32..64]);
                assert_eq!(got_a, ref_a.qs, "row-a qs bit-diff at dim={dim} j={j} b={b}");
                assert_eq!(got_b, ref_b.qs, "row-b qs bit-diff at dim={dim} j={j} b={b}");
                assert_eq!(
                    pair.dx_pair[0].to_bits(),
                    ref_a.d.to_bits(),
                    "row-a d mismatch"
                );
                assert_eq!(
                    pair.dx_pair[8].to_bits(),
                    ref_b.d.to_bits(),
                    "row-b d mismatch"
                );
                // dx_pair is pure broadcast across all 8 lanes (no s-lane in lane 1/9).
                for k in 0..8 {
                    assert_eq!(pair.dx_pair[0].to_bits(), pair.dx_pair[k].to_bits(), "d_a broadcast lane {k}");
                    assert_eq!(pair.dx_pair[8].to_bits(), pair.dx_pair[8 + k].to_bits(), "d_b broadcast lane {k}");
                }
            }
        }
    }
}

#[test]
fn test_quantize_pairs_default_layout_byte_identical() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_quantize_pairs_default_layout_byte_identical requires AVX-512 VNNI");
        return;
    }
    // With s_layout=false, quantize lanes match the plain broadcast layout:
    // every lane of each dx half equals that token's block scale d
    // (lanes 1..7 == lane 0, lanes 9..15 == lane 8), while the qs payload
    // stays bit-identical to the s-layout quantizer. Combined with the
    // broadcast ukernel, this preserves zero-cost multiplier semantics.
    let cols = 160usize; // 5 K-blocks
    let seq = 32usize;
    let mut rng = 0x5EED7B00u64;
    let x: Vec<f32> = (0..seq * cols).map(|_| stepd_next_f32(&mut rng) * 3.5).collect();
    let nb = cols / 32;
    let mut q_legacy = vec![BlockQ8_1Pair::default(); (seq / 2) * nb];
    let mut q_slayout = vec![BlockQ8_1Pair::default(); (seq / 2) * nb];
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&x, cols, &mut q_legacy, 4).expect("legacy quantize");
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&x, cols, &mut q_slayout, 4).expect("s-layout quantize");

    for (lg, s1) in q_legacy.iter().zip(q_slayout.iter()) {
        // qs payload bit-identical between both layouts.
        assert_eq!(lg.qs_pair, s1.qs_pair, "qs payload must not depend on s_layout");
        // Manual plain expectation: all-d broadcasts per half.
        for half in 0..16usize {
            let d = lg.dx_pair[half / 8 * 8];
            let v = lg.dx_pair[half];
            assert_eq!(d.to_bits(), v.to_bits(), "legacy dx lane {half} must equal its half's d");
            if half % 8 == 0 {
                // d itself matches the s-layout lane 0/8 scale.
                assert_eq!(d.to_bits(), s1.dx_pair[(half / 8) * 8].to_bits(), "d scale must match s-layout lane 0/8");
            }
        }
        // Cross-check the half's d scale vs the s-layout quantizer itself.
        for tok in 0..2usize {
            assert_eq!(
                lg.dx_pair[tok * 8].to_bits(),
                s1.dx_pair[tok * 8].to_bits(),
                "legacy d must bit-match the s-layout scale (tok {tok})"
            );
        }
    }
}

#[test]
fn test_bcast_ukernel_matches_vpermps_selector() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_bcast_ukernel_matches_vpermps_selector requires AVX-512 VNNI");
        return;
    }
    // On a legacy-layout buffer (all-d dx lanes) the restored
    // full-vector-multiplier variant (.._bcast) must produce BIT-IDENTICAL
    // results to the vpermps re-selection variant (the selector maps
    // lane 0/8 -> all lanes, i.e. the same d vector the broadcast load yields).
    let cols = 256usize;
    let out_dim = 4usize;
    let mut rng = 0xB000B5B0u64;
    let w = stepe_make_q8_0_weights_random_d(out_dim, cols, &mut rng);
    let x: Vec<f32> = (0..8 * cols).map(|_| stepd_next_f32(&mut rng) * 2.0).collect();
    let nb = cols / 32;
    let mut q_pairs = vec![BlockQ8_1Pair::default(); 4 * nb];
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&x, cols, &mut q_pairs, 2).expect("quantize");
    let rowb = nb * 34;
    let got_bcast = unsafe { geru_rt::kernels::gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast(
        w.as_ptr(),
        w.as_ptr().add(1 * rowb),
        w.as_ptr().add(2 * rowb),
        w.as_ptr().add(3 * rowb),
        &q_pairs[..nb],
        &q_pairs[1 * nb..2 * nb],
        &q_pairs[2 * nb..3 * nb],
        &q_pairs[3 * nb..4 * nb],
        cols, 0,
    ) };
    let got_sel = unsafe { geru_rt::kernels::gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw(
        w.as_ptr(),
        w.as_ptr().add(1 * rowb),
        w.as_ptr().add(2 * rowb),
        w.as_ptr().add(3 * rowb),
        &q_pairs[..nb],
        &q_pairs[1 * nb..2 * nb],
        &q_pairs[2 * nb..3 * nb],
        &q_pairs[3 * nb..4 * nb],
        cols, 0,
    ) };
    let mut bitwise = 0usize;
    for r in 0..4 {
        for t in 0..8 {
            if got_bcast[r][t].to_bits() == got_sel[r][t].to_bits() {
                bitwise += 1;
            }
            assert!(
                (got_bcast[r][t] - got_sel[r][t]).abs() <= f32::EPSILON * (1.0 + got_bcast[r][t].abs()),
                "bcast vs selector mismatch r{r} t{t}"
            );
        }
    }
    println!("bcast/selector parity: {bitwise}/32 bitwise-identical");
    assert_eq!(bitwise, 32, "bcast multiplier must be bit-identical on legacy-layout buffers");
}

#[test]
fn test_pair_zmm_ukernel_matches_4r_4t() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_pair_zmm_ukernel_matches_4r_4t requires AVX-512 VNNI");
        return;
    }
    let cols = 256usize; // 8 K-blocks
    let mut rng = 0x1DEADBEEF1234u64;
    let w = stepe_make_q8_0_weights_random_d(4, cols, &mut rng);
    let rows: Vec<Vec<f32>> = (0..16)
        .map(|_| (0..cols).map(|_| stepd_next_f32(&mut rng) * 2.5).collect())
        .collect();

    // Reference: the audited 4r_4t ukernel over the token-major quantization.
    let nb = cols / 32;
    let token_blocks: Vec<Vec<BlockQ8_1>> = rows
        .iter()
        .map(|x| {
            let mut blocks = vec![BlockQ8_1::default(); nb];
            quantize_row_q8_1(x, &mut blocks);
            blocks
        })
        .collect();
    let mut expect = [[0f32; 8]; 4];
    for tok_group in 0..2usize {
        let p0 = tok_group * 4;
        let w0 = &w[0..nb * 34];
        let w1 = &w[nb * 34..2 * nb * 34];
        let w2 = &w[2 * nb * 34..3 * nb * 34];
        let w3 = &w[3 * nb * 34..4 * nb * 34];
        let r = gemm_ukernel_q8_0_q8_1_4r_4t(
            w0, w1, w2, w3,
            &token_blocks[p0], &token_blocks[p0 + 1], &token_blocks[p0 + 2], &token_blocks[p0 + 3],
            cols,
        );
        for (row, sel) in r.iter().enumerate() {
            expect[row][p0..p0 + 4].copy_from_slice(sel);
        }
    }

    // Pair path: quantize token pairs and run ONE 4r_8t call per 8 tokens.
    let mut pairs: Vec<Vec<BlockQ8_1Pair>> = Vec::with_capacity(8);
    for p in 0..8usize {
        let mut row = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut pair = BlockQ8_1Pair::default();
            quantize_pair_block_q8_1(
                &rows[2 * p][b * 32..(b + 1) * 32],
                &rows[2 * p + 1][b * 32..(b + 1) * 32],
                &mut pair,
            );
            row.push(pair);
        }
        pairs.push(row);
    }
    let w0 = &w[0..nb * 34];
    let w1 = &w[nb * 34..2 * nb * 34];
    let w2 = &w[2 * nb * 34..3 * nb * 34];
    let w3 = &w[3 * nb * 34..4 * nb * 34];
    let got = unsafe { geru_rt::kernels::gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw(
        w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr(),
        &pairs[0], &pairs[1], &pairs[2], &pairs[3], cols, 0,
    ) };

    let mut bitwise = 0usize;
    let mut max_abs = 0.0f64;
    for r in 0..4 {
        for t in 0..8 {
            let e = expect[r][t];
            let g = got[r][t];
            if e.to_bits() == g.to_bits() {
                bitwise += 1;
            }
            max_abs = max_abs.max((e as f64 - g as f64).abs());
            assert!(
                (e - g).abs() <= 1e-4 * (1.0 + e.abs()),
                "pair ukernel vs 4r_4t: row {r} tok {t}: {e} vs {g} (max_abs so far {max_abs})"
            );
        }
    }
    println!("pair ukernel equivalence: {}/32 bitwise, max|diff| = {:.3e}", bitwise, max_abs);
    assert!(max_abs < 1e-3, "deviation too large");
}

#[test]
fn test_pair_matmul_entries_match_token_major() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_pair_matmul_entries_match_token_major requires AVX-512 VNNI");
        return;
    }
    let in_dim = 128usize;
    let out_dim = 64usize;
    let seq = 16usize;
    let mut rng = 0x7E5BA11u64;
    let w = stepe_make_q8_0_weights_random_d(out_dim, in_dim, &mut rng);
    let x: Vec<f32> = (0..seq * in_dim)
        .map(|_| stepd_next_f32(&mut rng) * 4.0)
        .collect();

    // Token-major reference: quantize_matrix_q8_1 + matmul_row_tiled_q8_1_only.
    let nb = in_dim / 32;
    let mut q_major = vec![BlockQ8_1::default(); seq * nb];
    geru_rt::kernels::quantize_matrix_q8_1(&x, in_dim, &mut q_major, 8).expect("quantize");
    let mut out_major = vec![0f32; seq * out_dim];
    geru_rt::kernels::matmul_row_tiled_q8_1_only(
        &w, GgmlType::Q8_0, in_dim, out_dim, &q_major, seq, &mut out_major, "w", 8,
    )
    .expect("major gemm");

    // Pair path (plain write semantics).
    let mut q_pairs = vec![BlockQ8_1Pair::default(); (seq / 2) * nb];
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&x, in_dim, &mut q_pairs, 8).expect("pair quantize");
    let mut out_pairs = vec![0f32; seq * out_dim];
    geru_rt::kernels::matmul_row_tiled_q8_1_pairs(
        &w, GgmlType::Q8_0, in_dim, out_dim, &q_pairs, seq, &mut out_pairs, None, "w", 8,
    )
    .expect("pair gemm");

    let mut max_abs = 0.0f64;
    for i in 0..out_major.len() {
        let e = out_major[i];
        let g = out_pairs[i];
        max_abs = max_abs.max((e as f64 - g as f64).abs());
        assert!(
            (e - g).abs() <= 1e-4 * (1.0 + e.abs()),
            "pair entry mismatch at {i}: {e} vs {g}"
        );
    }
    println!("plain pair entry: max|diff| = {max_abs:.3e}");

    // Residual-accum entry: same values += onto a preloaded buffer.
    let mut hidden_major = vec![3.0f32; seq * out_dim];
    for p in 0..seq {
        for i in 0..out_dim {
            hidden_major[p * out_dim + i] += out_major[p * out_dim + i];
        }
    }
    let mut hidden_pairs = vec![3.0f32; seq * out_dim];
    geru_rt::kernels::matmul_row_tiled_q8_1_pairs_residual_accum(
        &w, GgmlType::Q8_0, in_dim, out_dim, &q_pairs, seq, &mut hidden_pairs, None, "w", 8,
    )
    .expect("pair accum gemm");
    for i in 0..hidden_major.len() {
        let e = hidden_major[i];
        let g = hidden_pairs[i];
        assert!(
            (e - g).abs() <= 4e-4 * (1.0 + e.abs()),
            "pair residual-accum mismatch at {i}: {e} vs {g}"
        );
    }
}

#[test]
fn test_padded_pair_entries_match_token_major() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_padded_pair_entries_match_token_major requires AVX-512 VNNI");
        return;
    }
    // Zero-padded pair dispatch (kernel-exploration 2026-11-01): odd /
    // non-8-multiple sequences must match the token-major reference exactly
    // (within the pair path's documented f32 rounding envelope) on the REAL
    // rows, with the padded tail pair rows all-zero and never stored.
    let in_dim = 128usize;
    let out_dim = 64usize;
    let nb = in_dim / 32;
    for &seq in &[9usize, 11, 13, 17, 23, 37] {
        let mut rng = 0x7E5BA11u64 ^ seq as u64;
        let w = stepe_make_q8_0_weights_random_d(out_dim, in_dim, &mut rng);
        let x: Vec<f32> = (0..seq * in_dim)
            .map(|i| stepd_next_f32(&mut rng) * 4.0 * (1.0 - (i % 7) as f32 / 7.0))
            .collect();

        // Token-major reference (fp32 x quantized to BlockQ8_1, plain write).
        let mut q_major = vec![BlockQ8_1::default(); seq * nb];
        geru_rt::kernels::quantize_matrix_q8_1(&x, in_dim, &mut q_major, 8).expect("quantize");
        let mut out_major = vec![0f32; seq * out_dim];
        geru_rt::kernels::matmul_row_tiled_q8_1_only(
            &w, GgmlType::Q8_0, in_dim, out_dim, &q_major, seq, &mut out_major, "w", 8,
        )
        .expect("major gemm");

        // Zero-padded pair lane: quantize into pairs padded to ceiling8(seq).
        let padded_len = seq.div_ceil(8) * 8;
        let mut q_pairs = vec![BlockQ8_1Pair::default(); (padded_len / 2) * nb];
        let padded_rows = geru_rt::kernels::quantize_matrix_q8_1_pairs_padded(&x, in_dim, &mut q_pairs, 8)
            .expect("padded pair quantize");
        assert_eq!(padded_rows, padded_len, "padded row count");
        let mut out_pairs = vec![0f32; seq * out_dim];
        geru_rt::kernels::matmul_row_tiled_q8_1_pairs(
            &w, GgmlType::Q8_0, in_dim, out_dim, &q_pairs, seq, &mut out_pairs, None, "w", 8,
        )
        .expect("padded pair gemm");

        let mut max_abs = 0.0f64;
        for i in 0..out_major.len() {
            let e = out_major[i];
            let g = out_pairs[i];
            max_abs = max_abs.max((e as f64 - g as f64).abs());
            assert!(
                (e - g).abs() <= 4e-4 * (1.0 + e.abs()),
                "padded pair mismatch (seq={seq}) at {i}: {e} vs {g}"
            );
        }
        println!("seq={seq}: padded pair entry max|diff| = {max_abs:.3e}");
    }
}

#[test]
fn test_fused_swiglu_pair_quantizer_bitmatches_token_major_blocks() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_fused_swiglu_pair_quantizer_bitmatches_token_major_blocks requires AVX-512 VNNI");
        return;
    }
    // The fused PAIR quantizer must produce bit-identical qs/d compared to the
    // reference quantizer run on the SAME gate/up FP32 tile values (the two
    // fused stage-1 flows themselves differ only in the gate/up ukernel's
    // last-ulp f32 rounding, which is out of this test's scope -- see
    // test_pair_zmm_ukernel_matches_4r_4t).
    let d_model = 64 * 32usize;
    let d_ffn = 216 * 32usize;
    let seq = 16usize;
    let mut rng = 0x2545F4914F6CDD1Du64;
    let normed: Vec<f32> = (0..seq * d_model).map(|_| stepd_next_f32(&mut rng) * 0.5).collect();
    let gate_w = stepd_make_q8_0_weights(d_ffn, d_model);
    let up_w = stepd_make_q8_0_weights(d_ffn, d_model);
    let nb_model = d_model / 32;
    let nb_ffn = d_ffn / 32;

    // Reference (pair GEMMs -> FP32 ffn_act -> quantize_pair_block): exercises
    // exactly the same per-block quantization math the fused epilogue uses.
    let mut pair_scratch_a = vec![BlockQ8_1Pair::default(); (seq / 2) * nb_model];
    let mut ffn_act = vec![0.0f32; seq * d_ffn];
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&normed, d_model, &mut pair_scratch_a, 8)
        .expect("region A pair quantize");
    geru_rt::kernels::matmul_fused_swiglu_row_tiled(
        &gate_w, &up_w, GgmlType::Q8_0, d_model, d_ffn, seq, &normed, None, Some(&pair_scratch_a),
        &mut ffn_act, false, 8,
    )
    .expect("ref gate/up gemm");
    let mut ref_pairs = vec![BlockQ8_1Pair::default(); (seq / 2) * nb_ffn];
    for pair in 0..(seq / 2) {
        for t in 0..nb_ffn {
            // ffn_act already holds SiLU(gate) * up -- the staged reference
            // quantizes exactly those values per (token pair, tile).
            let mut x0 = [0f32; 32];
            let mut x1 = [0f32; 32];
            for c in 0..32 {
                x0[c] = ffn_act[(pair * 2) * d_ffn + t * 32 + c];
                x1[c] = ffn_act[(pair * 2 + 1) * d_ffn + t * 32 + c];
            }
            let blk = &mut ref_pairs[pair * nb_ffn + t];
            geru_rt::kernels::quantize_pair_block_q8_1(&x0, &x1, blk);
        }
    }

    // Fused pair flow.
    let mut pair_scratch = vec![BlockQ8_1Pair::default(); (seq / 2) * (nb_model + nb_ffn)];
    let region_a_len = (seq / 2) * nb_model;
    let (region_a, region_b) = pair_scratch.split_at_mut(region_a_len);
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&normed, d_model, region_a, 8)
        .expect("region A pair quantize");
    geru_rt::kernels::matmul_fused_swiglu_q8_1_row_tiled(
        &gate_w,
        &up_w,
        GgmlType::Q8_0,
        d_model,
        d_ffn,
        seq,
        &normed,
        None,
        Some(region_a),
        &mut [],
        Some(region_b),
        8,
        None,
        None,
        // Region B compared lane-1/9-wise against the s-layout reference
        // below -> run the fused pair epilogue in s_layout mode.
        true,
    )
    .expect("pair fused swiglu");

    // Gate/up values flowing into both quantizers derive from the SAME pair
    // GEMM ukernel in this test, so the quantized blocks must be bitwise
    // equal -- the fused path computes SiLU at MC=32 tiling while the
    // reference path stages the FP32 ffn_act: identical operands per (p, t)
    // either way, hence bit-exact quantized results.
    for p in 0..seq {
        let pair_row = (p / 2) * nb_ffn;
        for t in 0..nb_ffn {
            let pk = &region_b[pair_row + t];
            let rk = &ref_pairs[pair_row + t];
            assert_eq!(pk.qs_pair, rk.qs_pair, "qs diff tok={p} tile={t}");
            assert_eq!(
                pk.dx_pair[0].to_bits(),
                rk.dx_pair[0].to_bits(),
                "d diff tok={p} tile={t}"
            );
            // Pure broadcast scale across all 8 lanes
            for tok in 0..2usize {
                for k in 0..8 {
                    assert_eq!(
                        pk.dx_pair[tok * 8 + k].to_bits(),
                        rk.dx_pair[tok * 8 + k].to_bits(),
                        "pure broadcast diff tok={p} tile={t} tok_i={tok} k={k}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_rowq8_ukernel_hoist_matches_scalar_reference() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_rowq8_ukernel_hoist_matches_scalar_reference requires AVX-512 VNNI");
        return;
    }
    // Zero-point hoist: the rowq8 ukernel's main loop accumulates
    // the RAW u8+128 dpbusd value per block (`w*x + 128*Sx_partial`), and the
    // epilogue subtracts the K-accumulated correction `128 * sum_b (s_b * d_b)`
    // once per (row, pair half). The integer algebra is exact and the per-block
    // cvtepi32_ps is exact (`|w*x + 128*Sx| <= 130_560 < 2^24`); vs the old
    // per-block integer cancellation the result differs only by fp32
    // reassociation across the K-block span. Gates:
    //   1. per-element tolerance vs an f64 scalar reference (`<= 5e-4`
    //      relative, reassociation envelope -- NOT bit-identity anymore),
    //   2. cosine >= 0.99999 between the kernel outputs and the scalar
    //      reference over randomized inputs (harmonic guard).
    for &(out_dim, cols) in &[(4usize, 256usize), (4usize, 1152usize), (8usize, 4096usize)] {
        let nb = cols / 32;
        let mut rng = 0x11223344556677u64 ^ cols as u64;
        let w = stepe_make_q8_0_weights_random_d(out_dim, cols, &mut rng);
        let rq = geru_rt::kernels::requant_q8_0_to_rowq8(&w, cols, out_dim, "t.rowq8", 1)
            .expect("requant to rowq8 U8128");
        assert_eq!(rq.format, geru_rt::kernels::CanonicalFormat::U8128, "U8128 lane");
        assert_eq!(rq.bytes.len(), out_dim * nb * 34, "rowq8 footprint");
        let bytes = rq.bytes.as_slice();
        let rb = rq.row_bytes();

        // 8 tokens of activations, pair-quantized (both AVX2 and scalar
        // quantizer variants flow through the same lane-1/9 s contract).
        let rows: Vec<Vec<f32>> = (0..8)
            .map(|t| (0..cols).map(|_| stepd_next_f32(&mut rng) * 3.0 * (1.0 + t as f32 * 0.125)).collect())
            .collect();
        let mut pairs: Vec<Vec<BlockQ8_1Pair>> = Vec::with_capacity(4);
        for p in 0..4usize {
            let mut prow = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut pair = BlockQ8_1Pair::default();
                quantize_pair_block_q8_1(
                    &rows[2 * p][b * 32..(b + 1) * 32],
                    &rows[2 * p + 1][b * 32..(b + 1) * 32],
                    &mut pair,
                );
                prow.push(pair);
            }
            pairs.push(prow);
        }

        // Kernel: one 4r_8t ukernel call per 4 weight rows.
        let mut got_mat = vec![0f32; out_dim * 8];
        let corr = geru_rt::kernels::compute_pair_corr_8t(&pairs[0], &pairs[1], &pairs[2], &pairs[3]);
        for row0 in (0..out_dim).step_by(4) {
            // SAFETY: raw pointers into the rowq8 payload; the row slice stride
            // `rb` covers out_dim whole rows.
            let res = unsafe {
                geru_rt::kernels::gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw(
                    bytes.as_ptr().add(row0 * rb),
                    bytes.as_ptr().add((row0 + 1) * rb),
                    bytes.as_ptr().add((row0 + 2) * rb),
                    bytes.as_ptr().add((row0 + 3) * rb),
                    &rq.row_scales.as_slice()[row0..row0 + 4],
                    &pairs[0], &pairs[1], &pairs[2], &pairs[3],
                    &corr,
                    cols,
                    0,
                )
            };
            for r in 0..4 {
                got_mat[(row0 + r) * 8..(row0 + r) * 8 + 8].copy_from_slice(&res[r]);
            }
        }

        // Scalar reference: exact i64 integer dot per block, fp chain with the
        // per-block dx, row requant scale once (the pre-hoist reference math).
        let mut expect_mat = vec![0f32; out_dim * 8];
        for r in 0..out_dim {
            let dr = rq.row_dr(r) as f64;
            for t in 0..8 {
                let tok = t % 2;
                let prow = &pairs[t / 2];
                let mut acc = 0f64;
                for b in 0..nb {
                    let blk = &prow[b];
                    let d_x = blk.dx_pair[tok * 8] as f64;
                    let mut s = 0i64;
                    for k in 0..32 {
                        let wq = bytes[r * rb + b * 34 + 2 + k] as u32 as i64 - 128;
                        let x = if tok == 0 { blk.qs_pair[k] } else { blk.qs_pair[32 + k] } as i64;
                        s += wq * x;
                    }
                    acc += s as f64 * d_x;
                }
                expect_mat[r * 8 + t] = (acc * dr) as f32;
            }
        }

        // Gate 1: per-element tolerance (fp reassociation envelope).
        let mut max_rel = 0f64;
        for i in 0..got_mat.len() {
            let e = expect_mat[i] as f64;
            let g = got_mat[i] as f64;
            let rel = (g - e).abs() / (e.abs() + 1e-12);
            max_rel = max_rel.max(rel);
            assert!(
                (g - e).abs() <= 5e-4 * (1.0 + e.abs()),
                "rowq8 hoist vs scalar ref [{i}]: {e} vs {g} (rel {rel:.3e}) cols={cols}"
            );
        }

        // Gate 2: cosine parity (harmonic guard).
        let dot: f64 = got_mat.iter().zip(expect_mat.iter()).map(|(g, e)| *g as f64 * *e as f64).sum();
        let ng: f64 = got_mat.iter().map(|g| *g as f64 * *g as f64).sum();
        let ne: f64 = expect_mat.iter().map(|e| *e as f64 * *e as f64).sum();
        let cos = dot / (ng.sqrt() * ne.sqrt()).max(1e-30);
        assert!(cos >= 0.99999, "rowq8 hoist cosine too low: {cos:.9} (max_rel {max_rel:.3e}, cols={cols})");
        println!("rowq8 hoist parity cols={cols}: max_rel = {max_rel:.3e}, cosine = {cos:.9}");
    }
}

#[test]
fn test_rowq8_panel_ukernel_bit_identical_to_4pointer_ukernel() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_rowq8_panel_ukernel_bit_identical_to_4pointer_ukernel requires AVX-512 VNNI");
        return;
    }
    // Backward-parity contract: the tetrad-panel ukernel is a PURE
    // BYTE RELOCATION of the row-major U8128 payload -- every 34-byte record
    // (2-byte dead f16 d slot + 32 q bytes) is copied verbatim into the
    // panel, the load SHAPE stays
    // `_mm512_broadcast_i64x4(_mm256_loadu_si256)` over the same 32 q bytes,
    // and the fp chain / dx lane selector / corr epilogue are unchanged, so
    // each lane's registers hold the identical bytes from a different
    // address. GATE: bitwise-equal `[[f32; 8]; 4]` (compare exact bit
    // patterns, NOT a cosine), across random Q8_0 weights (f16 scale
    // variety), random activations (both AVX2-protocol and scalar pair
    // quantizers feed the same lane structure), and BOTH the single-call
    // (block_offset = 0) and K-sliced (block_offset > 0) invocation paths.
    for &(out_dim, cols) in &[
        (4usize, 32usize),
        (4usize, 256usize),
        (8usize, 1152usize),
        (16usize, 4096usize),
    ] {
        let nb = cols / 32;
        let mut rng = 0xA2A2A2A2BEEFu64 ^ (cols as u64) << 8 ^ out_dim as u64;
        // Random Q8_0 source (f16 block scales vary per block) -> rowq8 U8128.
        let w = stepe_make_q8_0_weights_random_d(out_dim, cols, &mut rng);
        let mut rq = geru_rt::kernels::requant_q8_0_to_rowq8(&w, cols, out_dim, "t.panel", 1)
            .expect("requant to rowq8 U8128");
        let bytes_holder = rq.bytes.clone();
        rq.pack_tetrad_panel(1)
            .expect("tetrad panel pack at weights-prep");
        let bytes = bytes_holder.as_slice();
        let panel = rq
            .tetrad_panel_bytes()
            .expect("panel must be packed for U8128");
        let rb = rq.row_bytes();

        // Panel layout contract: tetrad-interleaved verbatim records.
        // dst[(t * nb + b) * 128 + lane * 32 .. +32] == bytes[row 4t+lane, b (qs bytes)].
        let tetrads = out_dim / 4;
        for t in 0..tetrads {
            for b in 0..nb {
                for lane in 0..4 {
                    let dst = &panel[(t * nb + b) * geru_rt::kernels::ROWQ8_PANEL_LANE_STEP_BYTES + lane * geru_rt::kernels::ROWQ8_PANEL_REC_BYTES..(t * nb + b) * geru_rt::kernels::ROWQ8_PANEL_LANE_STEP_BYTES + (lane + 1) * geru_rt::kernels::ROWQ8_PANEL_REC_BYTES];
                    let src = &bytes[(t * 4 + lane) * rb + b * 34 + 2..(t * 4 + lane) * rb + b * 34 + 34];
                    assert_eq!(
                        dst, src,
                        "panel record mismatch tet={t} blk={b} lane={lane} cols={cols}"
                    );
                }
            }
        }

        // 8 tokens of activations, pair-quantized.
        let rows: Vec<Vec<f32>> = (0..8)
            .map(|t| {
                (0..cols).map(|_| stepd_next_f32(&mut rng) * 3.0 * (1.0 + t as f32 * 0.125)).collect()
            })
            .collect();
        let mut pairs: Vec<Vec<BlockQ8_1Pair>> = Vec::with_capacity(4);
        for p in 0..4usize {
            let mut prow = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut pair = BlockQ8_1Pair::default();
                quantize_pair_block_q8_1(
                    &rows[2 * p][b * 32..(b + 1) * 32],
                    &rows[2 * p + 1][b * 32..(b + 1) * 32],
                    &mut pair,
                );
                prow.push(pair);
            }
            pairs.push(prow);
        }
        let xp = [&pairs[0][..], &pairs[1][..], &pairs[2][..], &pairs[3][..]];

        // Per tetrad: run BOTH kernels and demand BITWISE-equal outputs.
        // K slice parameters: full-K single call AND a KBLOCK-style 2-slice
        // sweep (block_offset > 0 covers the sliced K addressing).
        let kc = (nb / 2).max(1);
        for t in 0..tetrads {
            let row0 = t * 4;
            let panel_tet = panel.as_ptr();

            // single call (block_offset = 0)
            let corr = geru_rt::kernels::compute_pair_corr_8t(xp[0], xp[1], xp[2], xp[3]);
            let res_raw = unsafe {
                geru_rt::kernels::gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw(
                    bytes.as_ptr().add(row0 * rb),
                    bytes.as_ptr().add((row0 + 1) * rb),
                    bytes.as_ptr().add((row0 + 2) * rb),
                    bytes.as_ptr().add((row0 + 3) * rb),
                    &rq.row_scales.as_slice()[row0..row0 + 4],
                    xp[0], xp[1], xp[2], xp[3],
                    &corr,
                    cols,
                    0,
                )
            };
            let res_panel = unsafe {
                geru_rt::kernels::gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel(
                    panel_tet.add(t * nb * geru_rt::kernels::ROWQ8_PANEL_LANE_STEP_BYTES),
                    &rq.row_scales.as_slice()[row0..row0 + 4],
                    xp[0], xp[1], xp[2], xp[3],
                    &corr,
                    cols,
                    0,
                    0,
                )
            };
            for r in 0..4 {
                for tci in 0..8 {
                    assert_eq!(
                        res_raw[r][tci].to_bits(),
                        res_panel[r][tci].to_bits(),
                        "single-call bit mismatch tet={t} row={r} tok={tci} cols={cols}"
                    );
                }
            }

            // K-sliced sweep (KBLOCK geometry): kc blocks per slice
            let mut acc_raw = [[0f32; 8]; 4];
            let mut acc_panel = [[0f32; 8]; 4];
            let mut kb = 0usize;
            while kb < nb {
                let kblk = kc.min(nb - kb);
                let k_off = kb * 34;
                let part_corr = geru_rt::kernels::compute_pair_corr_8t(
                    &pairs[0][kb..kb + kblk],
                    &pairs[1][kb..kb + kblk],
                    &pairs[2][kb..kb + kblk],
                    &pairs[3][kb..kb + kblk],
                );
                let part_raw = unsafe {
                    geru_rt::kernels::gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw(
                        bytes.as_ptr().add(row0 * rb + k_off),
                        bytes.as_ptr().add((row0 + 1) * rb + k_off),
                        bytes.as_ptr().add((row0 + 2) * rb + k_off),
                        bytes.as_ptr().add((row0 + 3) * rb + k_off),
                        &rq.row_scales.as_slice()[row0..row0 + 4],
                        &pairs[0][kb..kb + kblk],
                        &pairs[1][kb..kb + kblk],
                        &pairs[2][kb..kb + kblk],
                        &pairs[3][kb..kb + kblk],
                        &part_corr,
                        kblk * 32,
                        0,
                    )
                };
                let part_panel = unsafe {
                    geru_rt::kernels::gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel(
                        panel_tet.add(t * nb * geru_rt::kernels::ROWQ8_PANEL_LANE_STEP_BYTES),
                        &rq.row_scales.as_slice()[row0..row0 + 4],
                        &pairs[0][kb..kb + kblk],
                        &pairs[1][kb..kb + kblk],
                        &pairs[2][kb..kb + kblk],
                        &pairs[3][kb..kb + kblk],
                        &part_corr,
                        kblk * 32,
                        kb,
                        0,
                    )
                };
                for r in 0..4 {
                    for tci in 0..8 {
                        acc_raw[r][tci] += part_raw[r][tci];
                        acc_panel[r][tci] += part_panel[r][tci];
                    }
                }
                kb += kblk;
            }
            for r in 0..4 {
                for tci in 0..8 {
                    assert_eq!(
                        acc_raw[r][tci].to_bits(),
                        acc_panel[r][tci].to_bits(),
                        "K-sliced bit mismatch tet={t} row={r} tok={tci} cols={cols}"
                    );
                }
            }
        }
        println!("rowq8 panel bit-parity cols={cols}: OK (single-call + K-sliced)");
    }
}

// Diagnostic: quantifies the fp32 error of the cache-blocked pair path against
// (a) the single-call path on identical leading data and (b) an f64
// integer-exact oracle decoded straight from the q8 block payloads.
fn f16_bits_to_f64(h: u16) -> f64 {
    // IEEE half decode (no half crate in scope here).
    let exp = ((h >> 10) & 0x1F) as i64;
    let man = (h & 0x03FF) as i64;
    let val = if exp == 0 {
        (man as f64) * (2f64).powi(-24)
    } else if exp == 31 {
        f64::NAN
    } else {
        ((man as f64) / 1024.0 + 1.0) * (2f64).powi((exp - 15) as i32)
    };
    if h & 0x8000 != 0 { -val } else { val }
}

#[test]
fn test_pair_kernel_slice_sum_reassociation_floor_scratch() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_pair_kernel_slice_sum_reassociation_floor_scratch requires AVX-512 VNNI");
        return;
    }
    // One 4-row panel x 8-token group; K = 25 blocks -> the blocked
    // driver would slice KC=16 + tail 9 and sum the per-slice ukernel returns
    // into the accumulator tile. This validates that arithmetic DIRECTLY at
    // the ukernel level (the driver-level blocked branch itself is exercised
    // under GERU_KBLOCK=1): the slice-sum must sit at the same fp32
    // reassociation floor as the single whole-K call vs the f64 oracle -- the
    // scale/corr epilogues of the ukernels are linear in the K extent
    // (sum_k (a_k * dr) = dr * sum_k a_k).
    let out_dim = 4usize;
    let seq = 8usize;
    let nb = 25usize;
    let cols = nb * 32;
    let mut rng: u64 = 0xC0FFEE1234567u64;

    let w = stepe_make_q8_0_weights_random_d(out_dim, cols, &mut rng);
    let x: Vec<f32> = (0..seq * cols).map(|_| stepd_next_f32(&mut rng) * 2.5).collect();
    let mut q_pairs = vec![BlockQ8_1Pair::default(); (seq / 2) * nb];
    geru_rt::kernels::quantize_matrix_q8_1_pairs(&x, cols, &mut q_pairs, 1).expect("pair quantize");

    // Full-K reference through the public driver (default = single-call path).
    let mut o_full = vec![0f32; seq * out_dim];
    geru_rt::kernels::matmul_row_tiled_q8_1_pairs(
        &w, GgmlType::Q8_0, cols, out_dim, &q_pairs, seq, &mut o_full, None, "w", 1,
    )
    .expect("full-K gemm");

    // Ukernel-level slices: KC=16 then tail 9; weight row pointers offset by
    // kb * 34 exactly like the blocked driver's call_kernel! macro.
    let rowb = nb * 34;
    let mut res_sum = [[0f32; 8]; 4];
    for (kb, kblk) in [(0usize, 16usize), (16usize, 9usize)] {
        let r = unsafe { geru_rt::kernels::gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw(
            w.as_ptr().add(kb * 34),
            w.as_ptr().add(1 * rowb + kb * 34),
            w.as_ptr().add(2 * rowb + kb * 34),
            w.as_ptr().add(3 * rowb + kb * 34),
            &q_pairs[kb..kb + kblk],
            &q_pairs[1 * nb + kb..1 * nb + kb + kblk],
            &q_pairs[2 * nb + kb..2 * nb + kb + kblk],
            &q_pairs[3 * nb + kb..3 * nb + kb + kblk],
            kblk * 32, 0,
        ) };
        for rr in 0..4 {
            for t in 0..8 {
                res_sum[rr][t] += r[rr][t];
            }
        }
    }

    // f64 oracle decoded from the block payloads (weights + pair activations).
    let rowb_one = rowb;
    let mut rms_mag = 0f64;
    let mut rms_err_full = 0f64;
    let mut rms_err_slice = 0f64;
    let mut count = 0usize;
    for tok in 0..seq {
        let pr = tok / 2;
        let half = if tok % 2 == 0 { 0usize } else { 8usize };
        let xbase = if tok % 2 == 0 { 0usize } else { 32usize };
        for r in 0..out_dim {
            let mut acc = 0f64;
            for b in 0..nb {
                let sb = ((w[r * rowb_one + b * 34] as u64) as u16 as i64) as u64
                    | (((w[r * rowb_one + b * 34 + 1] as u64) as u16 as i64) as u64) << 8;
                let dw = f16_bits_to_f64(sb as u16);
                let px = &q_pairs[pr * nb + b];
                let mut isum = 0i64;
                for i in 0..32usize {
                    let wq = (w[r * rowb_one + b * 34 + 2 + i] as i8) as i64;
                    let xq = (px.qs_pair[xbase + i] as i8) as i64;
                    isum += wq * xq;
                }
                let dxb = px.dx_pair[half] as f64;
                acc += dw * dxb * (isum as f64);
            }
            let got_full = o_full[tok * out_dim + r] as f64;
            let got_slice = res_sum[r][tok] as f64; // token tok of group 0
            rms_mag += acc * acc;
            rms_err_full += (got_full - acc) * (got_full - acc);
            rms_err_slice += (got_slice - acc) * (got_slice - acc);
            count += 1;
            println!("tok {tok} row {r}: oracle {acc:.9e} full {got_full:.9e} slice-sum {got_slice:.9e}");
        }
    }
    rms_mag = (rms_mag / count as f64).sqrt();
    rms_err_full = (rms_err_full / count as f64).sqrt();
    rms_err_slice = (rms_err_slice / count as f64).sqrt();
    println!(
        "RMS mag {rms_mag:.6e} | full-K err {rms_err_full:.6e} ({:.3e} rel) | slice-sum err {rms_err_slice:.6e} ({:.3e} rel)",
        rms_err_full / rms_mag,
        rms_err_slice / rms_mag
    );
    assert!(rms_mag > 1.0, "sanity: oracle magnitudes nonzero");
    assert!(
        rms_err_full < rms_mag * 5e-7,
        "full-K path sanity broken (rms {rms_err_full} vs mag {rms_mag})"
    );
    assert!(
        rms_err_slice < rms_mag * 1e-6,
        "slice-sum error far above reassociation floor: indicates a blocker bug (rms {rms_err_slice} vs mag {rms_mag})"
    );
}

// Fused single-pass interleaved [gate|up] pair lane vs two-pass fused driver:
// exact Q8_1Pair bit-equality gate.

/// Byte-exact comparison of a produced Q8_1Pair region: qs bytes AND dx lanes
/// (including the 1/9 block-sum s values when the s_layout contract is armed).
fn assert_q8_1_pairs_bit_equal(a: &[BlockQ8_1Pair], b: &[BlockQ8_1Pair], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: pair count mismatch");
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        if pa.qs_pair != pb.qs_pair {
            let first = pa
                .qs_pair
                .iter()
                .zip(pb.qs_pair.iter())
                .position(|(x, y)| x != y)
                .unwrap_or(usize::MAX);
            panic!("{ctx}: pair {i} qs bytes differ (first lane {first})");
        }
        for (lane, (da, db)) in pa.dx_pair.iter().zip(pb.dx_pair.iter()).enumerate() {
            assert_eq!(
                da.to_bits(),
                db.to_bits(),
                "{ctx}: pair {i} dx lane {lane} differs ({} vs {})",
                da,
                db
            );
        }
    }
}

/// Driver wrapper running BOTH routings on the same inputs and asserting the
/// produced region-B Q8_1Pair buffers are bit-equal (fresh buffers each call).
fn run_fused_rmsnorm_pair_geometry(
    label: &str,
    out_dim: usize,
    in_dim: usize,
    seq_len: usize,
    gate_bytes: &[u8],
    up_bytes: &[u8],
    rowq8_gate: Option<&geru_rt::kernels::Rowq8PairWeights>,
    rowq8_up: Option<&geru_rt::kernels::Rowq8PairWeights>,
    s_down: bool,
    normed: &[f32],
    x_pairs: &[BlockQ8_1Pair],
    num_threads: usize,
) {
    let total_tiles = out_dim / 32;
    let needed_pairs = (seq_len / 2) * total_tiles;

    let mut single_out = vec![BlockQ8_1Pair::default(); needed_pairs];
    geru_rt::kernels::matmul_fused_swiglu_q8_1_row_tiled(
        gate_bytes,
        up_bytes,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        normed,
        None,
        Some(x_pairs),
        &mut [],
        Some(&mut single_out),
        num_threads,
        rowq8_gate,
        rowq8_up,
        s_down,
    )
    .expect("single-pass fused driver failed");

    let mut two_out = vec![BlockQ8_1Pair::default(); needed_pairs];
    geru_rt::kernels::test_matmul_fused_swiglu_q8_1_row_tiled_two_pass_pair_lane(
        gate_bytes,
        up_bytes,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        normed,
        None,
        Some(x_pairs),
        &mut [],
        Some(&mut two_out),
        num_threads,
        rowq8_gate,
        rowq8_up,
        s_down,
    )
    .expect("legacy two-pass fused driver failed");

    assert_q8_1_pairs_bit_equal(
        &single_out,
        &two_out,
        &format!(
            "{label}: d_ffn={out_dim} d_model={in_dim} seq={seq_len} t={num_threads} rowq8={})",
            rowq8_gate.is_some()
        ),
    );
    println!(
        "{label}: d_ffn={out_dim} d_model={in_dim} seq={seq_len} t={num_threads} rowq8={} s_down={s_down}: Q8_1Pair region bit-equal over {needed_pairs} pairs",
        rowq8_gate.is_some()
    );
}

/// Bit-identity gate: single-pass interleaved [gate|up] fused pair GEMM
/// must produce the EXACT byte stream (qs + dx incl. 1/9 s lanes) of the
/// legacy two-pass fused driver on random geometries, for both the canonical
/// Q8_0 arm (rowq8 None) and the U8128 rowq8 requant arm (s_layout region A),
/// single- and multi-threaded.
#[test]
fn test_gateup_single_pass_vs_two_pass_pair_region_bit_identical() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_gateup_single_pass_vs_two_pass_pair_region_bit_identical requires AVX-512 VNNI");
        return;
    }
    let geometries: [(usize, usize, usize); 6] = [
        (64, 256, 8),
        (96, 352, 16),      // last chunk < 64 tokens (seq % 64 == 16)
        (128, 512, 32),
        (192, 1024, 40),    // seq % 64 == 40 tail chunk
        (256, 512, 64),     // exact chunks_of_64
        (288, 768, 120),    // two chunks + 56-token tail; d_ffn rows > 32
    ];
    assert!(geometries.iter().all(|(o, i, s)| o % 32 == 0 && i % 32 == 0 && s % 8 == 0));

    for &(out_dim, in_dim, seq_len) in &geometries {
        let mut rng = 0xB1B1_CAFE_F00Du64 ^ ((out_dim as u64) << 32) ^ (in_dim as u64) ^ (seq_len as u64);

        // Random Q8_0 gate/up weights (varied f16 block scales) re-used by BOTH
        // the canonical arm and the requant arm.
        let gate_q8 = stepe_make_q8_0_weights_random_d(out_dim, in_dim, &mut rng);
        let up_q8 = stepe_make_q8_0_weights_random_d(out_dim, in_dim, &mut rng);

        // Random normed activations -> region-A pairs. Layout + s lanes must
        // match the GEMM arm: canonical arm quantizes with s_layout false,
        // rowq8 arm with s_layout true (1:1 Some-ness, engine contract).
        let normed: Vec<f32> = (0..seq_len * in_dim)
            .map(|_| stepd_next_f32(&mut rng) * (1.5 + stepd_next_f32(&mut rng).abs()))
            .collect();

        // canonical Q8_0 arm: rowq8 None, region-A all-d broadcast
        {
            let n_blocks_per_tok = in_dim / 32;
            let mut x_pairs = vec![BlockQ8_1Pair::default(); (seq_len / 2) * n_blocks_per_tok];
            geru_rt::kernels::quantize_matrix_q8_1_pairs_padded(
                &normed,
                in_dim,
                &mut x_pairs,
                1,
            )
            .expect("region-A quantize (canonical arm)");
            for &(s_down, threads) in &[(false, 1usize), (false, 4usize), (true, 1usize), (true, 4usize)] {
                run_fused_rmsnorm_pair_geometry(
                    "canonical",
                    out_dim,
                    in_dim,
                    seq_len,
                    &gate_q8,
                    &up_q8,
                    None,
                    None,
                    s_down,
                    &normed,
                    &x_pairs,
                    threads,
                );
            }
        }

        // rowq8 U8128 arm: gate/up requant views armed (turbo lane)
        {
            let rq_gate = geru_rt::kernels::requant_q8_0_to_rowq8(
                &gate_q8,
                in_dim,
                out_dim,
                "b1.gate",
                1,
            )
            .expect("requant gate -> rowq8 U8128");
            let rq_up = geru_rt::kernels::requant_q8_0_to_rowq8(
                &up_q8,
                in_dim,
                out_dim,
                "b1.up",
                1,
            )
            .expect("requant up -> rowq8 U8128");

            let n_blocks_per_tok = in_dim / 32;
            let mut x_pairs = vec![BlockQ8_1Pair::default(); (seq_len / 2) * n_blocks_per_tok];
            geru_rt::kernels::quantize_matrix_q8_1_pairs_padded(
                &normed,
                in_dim,
                &mut x_pairs,
                1,
            )
            .expect("region-A quantize (rowq8 arm)");
            // Turbo arm: w bytes ARE the requant payloads (provenance assert).
            let gate_bytes = rq_gate.bytes.as_slice();
            let up_bytes = rq_up.bytes.as_slice();
            for &(threads, s_down) in &[(1usize, true), (4usize, true)] {
                run_fused_rmsnorm_pair_geometry(
                    "rowq8-panel",
                    out_dim,
                    in_dim,
                    seq_len,
                    gate_bytes,
                    up_bytes,
                    Some(&rq_gate),
                    Some(&rq_up),
                    s_down,
                    &normed,
                    &x_pairs,
                    threads,
                );
            }
        }
    }
}

#[test]
fn test_pair_residual_accum_rejects_bad_dst_row_maps() {
    if !geru_rt::kernels::pair_q8_1_supported() {
        eprintln!("[SKIP] test_pair_residual_accum_rejects_bad_dst_row_maps requires AVX-512 VNNI");
        return;
    }
    let in_dim = 128usize;
    let out_dim = 64usize;
    let seq = 8usize;
    let nb = in_dim / 32;
    let w = stepd_make_q8_0_weights(out_dim, in_dim);
    let rq = geru_rt::kernels::requant_q8_0_to_rowq8_panel(&w, in_dim, out_dim, "w_rowq8", 1)
        .expect("requant to rowq8 panel");
    let x_pairs = vec![BlockQ8_1Pair::default(); (seq / 2) * nb];
    let mut out = vec![0.0f32; seq * out_dim];

    // 1. Duplicate destinations must return Err(GeruError::DimensionMismatch { .. })
    let dup = vec![0usize; seq];
    let err_pairs_dup = geru_rt::kernels::matmul_row_tiled_q8_1_pairs_residual_accum(
        &w,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        &x_pairs,
        seq,
        &mut out,
        Some(&dup),
        "w",
        4,
    );
    assert!(
        matches!(err_pairs_dup, Err(geru_rt::error::GeruError::DimensionMismatch { .. })),
        "expected DimensionMismatch for duplicate dst_row_map in pairs_residual_accum, got {err_pairs_dup:?}"
    );

    let err_rowq8_dup = geru_rt::kernels::matmul_row_tiled_q8_1_pairs_rowq8_residual_accum(
        rq.bytes.as_slice(),
        &rq,
        in_dim,
        out_dim,
        &x_pairs,
        seq,
        &mut out,
        None,
        Some(&dup),
        "w_rowq8",
        4,
    );
    assert!(
        matches!(err_rowq8_dup, Err(geru_rt::error::GeruError::DimensionMismatch { .. })),
        "expected DimensionMismatch for duplicate dst_row_map in pairs_rowq8_residual_accum, got {err_rowq8_dup:?}"
    );

    // 2. Out-of-bounds destinations must return Err(GeruError::DimensionMismatch { .. })
    let oob: Vec<usize> = (0..seq).map(|p| p + seq).collect();
    let err_pairs_oob = geru_rt::kernels::matmul_row_tiled_q8_1_pairs_residual_accum(
        &w,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        &x_pairs,
        seq,
        &mut out,
        Some(&oob),
        "w",
        4,
    );
    assert!(
        matches!(err_pairs_oob, Err(geru_rt::error::GeruError::DimensionMismatch { .. })),
        "expected DimensionMismatch for out-of-bounds dst_row_map in pairs_residual_accum, got {err_pairs_oob:?}"
    );

    let err_rowq8_oob = geru_rt::kernels::matmul_row_tiled_q8_1_pairs_rowq8_residual_accum(
        rq.bytes.as_slice(),
        &rq,
        in_dim,
        out_dim,
        &x_pairs,
        seq,
        &mut out,
        None,
        Some(&oob),
        "w_rowq8",
        4,
    );
    assert!(
        matches!(err_rowq8_oob, Err(geru_rt::error::GeruError::DimensionMismatch { .. })),
        "expected DimensionMismatch for out-of-bounds dst_row_map in pairs_rowq8_residual_accum, got {err_rowq8_oob:?}"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_fwht_128_avx512_avx2_scalar_parity() {
    let rows = 33usize;
    let cols = 256usize;
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.125)
        .collect();

    let mut ref_buf = src.clone();
    for blk_slice in ref_buf.chunks_exact_mut(128) {
        let mut blk = [0.0f64; 128];
        for (d, &s) in blk.iter_mut().zip(blk_slice.iter()) {
            *d = f64::from(s);
        }
        geru_rt::requant::fwht_128_f64_in_place(&mut blk);
        for (d, &s) in blk_slice.iter_mut().zip(blk.iter()) {
            *d = s as f32;
        }
    }

    if geru_rt::kernels::has_avx512f() {
        let mut avx512_buf = src.clone();
        for chunk in avx512_buf.chunks_exact_mut(128) {
            unsafe { geru_rt::kernels::fwht_128_block_avx512(chunk.as_mut_ptr()) };
        }
        let max_err = avx512_buf
            .iter()
            .zip(ref_buf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-5, "fwht_128 AVX-512 max_err={max_err}");
    }

    if geru_rt::kernels::has_avx2() {
        let mut avx2_buf = src.clone();
        for chunk in avx2_buf.chunks_exact_mut(128) {
            unsafe { geru_rt::kernels::fwht_128_block_avx2(chunk.as_mut_ptr()) };
        }
        let max_err = avx2_buf
            .iter()
            .zip(ref_buf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-5, "fwht_128 AVX2 max_err={max_err}");
    }

    let mut par_buf = src.clone();
    geru_rt::kernels::fwht_128_f32_rows_in_place_parallel(&mut par_buf, cols, 4);
    let par_err = par_buf
        .iter()
        .zip(ref_buf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(par_err <= 1e-5, "fwht_128 parallel max_err={par_err}");
}

#[cfg(target_arch = "x86_64")]
fn make_test_unified_weights(
    in_dim: usize,
    out_dim: usize,
    g128_aux: bool,
    adversarial: bool,
) -> (geru_rt::kernels::UnifiedI8RowWeights, Vec<f32>) {
    use geru_rt::kernels::{Rowq8TetradPanel, UnifiedAuxKind, UnifiedI8RowWeights};
    use std::sync::Arc;

    let n_tiles = out_dim / 16;
    let n_blocks = in_dim / 32;
    let tile_stride = 64 + 16 * in_dim;
    let panel_len = n_tiles * tile_stride;
    let mut panel = vec![0u8; panel_len];
    let mut f32_weights = vec![0.0f32; out_dim * in_dim];
    let mut aux = if g128_aux {
        vec![0u8; out_dim * (in_dim / 128) * 2]
    } else {
        vec![0u8; out_dim * 4]
    };

    for t in 0..n_tiles {
        let tile = &mut panel[t * tile_stride..(t + 1) * tile_stride];
        for r_in_tile in 0..16usize {
            let row = t * 16 + r_in_tile;
            let dw = 0.015f32 + ((row % 13) as f32) * 0.003;
            tile[r_in_tile * 4..(r_in_tile + 1) * 4].copy_from_slice(&dw.to_le_bytes());
            let mut row_sum = 0i32;
            let k_groups = in_dim / 128;
            let mut g_sums = vec![0i16; k_groups];
            for b in 0..n_blocks {
                let dst = &mut tile[64 + b * 512 + r_in_tile * 32..64 + b * 512 + (r_in_tile + 1) * 32];
                for e in 0..32usize {
                    let q: i8 = if adversarial {
                        if (row + b + e) % 2 == 0 { 127 } else { -127 }
                    } else {
                        let v = ((row * 31 + b * 17 + e * 13) % 255) as i32 - 127;
                        v as i8
                    };
                    dst[e] = q as u8;
                    row_sum += q as i32;
                    if g128_aux {
                        g_sums[b / 4] += q as i16;
                    }
                    f32_weights[row * in_dim + b * 32 + e] = (q as f32) * dw;
                }
            }
            if g128_aux {
                for g in 0..k_groups {
                    let off = (row * k_groups + g) * 2;
                    aux[off..off + 2].copy_from_slice(&g_sums[g].to_le_bytes());
                }
            } else {
                let off = row * 4;
                aux[off..off + 4].copy_from_slice(&row_sum.to_le_bytes());
            }
        }
    }

    (
        UnifiedI8RowWeights {
            in_dim,
            out_dim,
            aux_kind: if g128_aux {
                UnifiedAuxKind::Group128I16
            } else {
                UnifiedAuxKind::RowI32
            },
            panel: Rowq8TetradPanel::Ram(Arc::new(panel)),
            aux: Rowq8TetradPanel::Ram(Arc::new(aux)),
        },
        f32_weights,
    )
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_i8_row_microkernels_and_saturation_parity() {
    use geru_rt::kernels::{
        gemm_ukernel_unified_i8_row_4r_2t_avx2, gemm_ukernel_unified_i8_row_4r_8t_vnni512,
        vec_dot_unified_i8_row_4r_1t_avx2, vec_dot_unified_i8_row_4r_1t_scalar,
        vec_dot_unified_i8_row_4r_1t_vnni512, UnifiedU8PairBlock,
    };

    for &adversarial in &[false, true] {
        let in_dim = 256usize;
        let out_dim = 32usize;
        let n_blocks = in_dim / 32;
        let (uw, _) = make_test_unified_weights(in_dim, out_dim, false, adversarial);

        let mut x_i8 = vec![0u8; 8 * in_dim];
        let mut x_u8 = vec![0u8; 8 * in_dim];
        let mut dx8 = [0.0f32; 8];
        let mut xp = vec![UnifiedU8PairBlock::default(); 4 * n_blocks];
        for t in 0..8usize {
            dx8[t] = 0.02 + 0.003 * (t as f32);
            for b in 0..n_blocks {
                for e in 0..32usize {
                    let q: i8 = if adversarial {
                        if (t + b + e) % 3 == 0 { -127 } else { 127 }
                    } else {
                        (((t * 41 + b * 23 + e * 7) % 255) as i32 - 127) as i8
                    };
                    x_i8[t * in_dim + b * 32 + e] = q as u8;
                    x_u8[t * in_dim + b * 32 + e] = (q as u8) ^ 0x80;
                    xp[(t / 2) * n_blocks + b].u_pair[(t % 2) * 32 + e] = (q as u8) ^ 0x80;
                }
            }
        }

        let tile_body = unsafe { uw.tile_body_ptr(0) };
        let sc = uw.tile_row_scales_4(0, 0);
        let sm = uw.row_sums_4(0);

        let mut ref_4x8 = [[0.0f32; 8]; 4];
        for t in 0..8usize {
            let d = unsafe {
                vec_dot_unified_i8_row_4r_1t_scalar(
                    tile_body,
                    sc,
                    sm,
                    &x_i8[t * in_dim..(t + 1) * in_dim],
                    dx8[t],
                    n_blocks,
                    false,
                )
            };
            for r in 0..4usize {
                ref_4x8[r][t] = d[r];
            }
        }

        if geru_rt::kernels::has_avx512vnni_vl() && geru_rt::kernels::has_fma() {
            let got_512 = unsafe {
                gemm_ukernel_unified_i8_row_4r_8t_vnni512(
                    tile_body,
                    sc,
                    sm,
                    &xp[0..n_blocks],
                    &xp[n_blocks..2 * n_blocks],
                    &xp[2 * n_blocks..3 * n_blocks],
                    &xp[3 * n_blocks..4 * n_blocks],
                    &dx8,
                    n_blocks,
                    0,
                )
            };
            for r in 0..4usize {
                for t in 0..8usize {
                    let diff = (got_512[r][t] - ref_4x8[r][t]).abs();
                    assert!(
                        diff <= 1e-3,
                        "vnni512 4r*8t mismatch (adv={adversarial}, r={r}, t={t}): got={} ref={}",
                        got_512[r][t],
                        ref_4x8[r][t]
                    );
                }
            }
            for t in 0..8usize {
                let d1 = unsafe {
                    vec_dot_unified_i8_row_4r_1t_vnni512(
                        tile_body,
                        sc,
                        sm,
                        &x_u8[t * in_dim..(t + 1) * in_dim],
                        dx8[t],
                        n_blocks,
                    )
                };
                for r in 0..4usize {
                    assert_eq!(d1[r].to_bits(), got_512[r][t].to_bits());
                }
            }
        }

        if geru_rt::kernels::has_avx2() {
            for p in 0..4usize {
                let got_avx2 = unsafe {
                    gemm_ukernel_unified_i8_row_4r_2t_avx2(
                        tile_body,
                        sc,
                        &x_i8[(2 * p) * in_dim..(2 * p + 1) * in_dim],
                        &x_i8[(2 * p + 1) * in_dim..(2 * p + 2) * in_dim],
                        dx8[2 * p],
                        dx8[2 * p + 1],
                        n_blocks,
                    )
                };
                for r in 0..4usize {
                    for k in 0..2usize {
                        assert_eq!(
                            got_avx2[r][k].to_bits(),
                            ref_4x8[r][2 * p + k].to_bits(),
                            "AVX2 4r*2t saturation/bit mismatch (adv={adversarial})"
                        );
                    }
                }
            }
            let d1_avx2 = unsafe {
                vec_dot_unified_i8_row_4r_1t_avx2(tile_body, sc, &x_i8[..in_dim], dx8[0], n_blocks)
            };
            for r in 0..4usize {
                assert_eq!(d1_avx2[r].to_bits(), ref_4x8[r][0].to_bits());
            }
        }
    }

    // Odd seq_len dispatcher test (1, 3, 7, 9, 17, 33)
    let in_dim = 256usize;
    let out_dim = 32usize;
    let (uw, _) = make_test_unified_weights(in_dim, out_dim, false, false);
    for &seq_len in &[1usize, 3, 7, 9, 17, 33] {
        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.05)
            .collect();
        let mut scratch = geru_rt::kernels::UnifiedActScratch::default();
        let mut out = vec![0.0f32; seq_len * out_dim];
        geru_rt::kernels::matmul_unified_i8_from_f32(
            &uw,
            &x,
            seq_len,
            &mut scratch,
            &mut out,
            None,
            false,
            None,
            4,
        )
        .expect("odd seq_len matmul_unified_i8_from_f32");
        assert!(out.iter().all(|v| v.is_finite()), "non-finite output at seq_len={seq_len}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_i8_g128_microkernels_kslice_0ulp_and_wide_k() {
    use geru_rt::kernels::{
        finalize_unified_i8_g128_4r_8t_acc_avx512, gemm_ukernel_unified_i8_g128_4r_2t_avx2,
        gemm_ukernel_unified_i8_g128_4r_8t_vnni512,
        gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice, vec_dot_unified_i8_g128_4r_1t_avx2,
        vec_dot_unified_i8_g128_4r_1t_scalar, vec_dot_unified_i8_g128_4r_1t_vnni512,
        UnifiedG128PairBlock,
    };

    // Wide-K test: 76 groups = 9728 (Qwen3-4B W_down) + adversarial ±127
    for &(n_groups, adversarial) in &[(24usize, false), (76usize, false), (8usize, true)] {
        let in_dim = n_groups * 128;
        let out_dim = 16usize;
        let (uw, _) = make_test_unified_weights(in_dim, out_dim, true, adversarial);

        let mut x_i8 = vec![0u8; 8 * in_dim];
        let mut x_u8 = vec![0u8; 8 * in_dim];
        let mut dx = vec![0.0f32; 8 * n_groups];
        let mut xp = vec![UnifiedG128PairBlock::default(); 4 * n_groups];
        for t in 0..8usize {
            for g in 0..n_groups {
                let d = 0.015 + 0.002 * (((t + g) % 7) as f32);
                dx[t * n_groups + g] = d;
                let pair_blk = &mut xp[(t / 2) * n_groups + g];
                if t % 2 == 0 {
                    pair_blk.dx_pair[0..8].fill(d);
                } else {
                    pair_blk.dx_pair[8..16].fill(d);
                }
                for sub in 0..4usize {
                    for e in 0..32usize {
                        let q: i8 = if adversarial {
                            if (t + g + sub + e) % 2 == 0 { -127 } else { 127 }
                        } else {
                            (((t * 53 + g * 29 + sub * 11 + e * 7) % 255) as i32 - 127) as i8
                        };
                        let idx = t * in_dim + g * 128 + sub * 32 + e;
                        x_i8[idx] = q as u8;
                        x_u8[idx] = (q as u8) ^ 0x80;
                        pair_blk.u_pair[sub][(t % 2) * 32 + e] = (q as u8) ^ 0x80;
                    }
                }
            }
        }

        let tile_body = unsafe { uw.tile_body_ptr(0) };
        let sc = uw.tile_row_scales_4(0, 0);
        let gs = uw.group_sums_i16().expect("aligned gs");
        let (gs0, gs1, gs2, gs3) = (
            &gs[0..n_groups],
            &gs[n_groups..2 * n_groups],
            &gs[2 * n_groups..3 * n_groups],
            &gs[3 * n_groups..4 * n_groups],
        );

        let mut ref_4x8 = [[0.0f32; 8]; 4];
        for t in 0..8usize {
            let d = unsafe {
                vec_dot_unified_i8_g128_4r_1t_scalar(
                    tile_body,
                    sc,
                    gs0,
                    gs1,
                    gs2,
                    gs3,
                    &x_i8[t * in_dim..(t + 1) * in_dim],
                    &dx[t * n_groups..(t + 1) * n_groups],
                    n_groups,
                    false,
                )
            };
            for r in 0..4usize {
                ref_4x8[r][t] = d[r];
            }
        }

        if geru_rt::kernels::has_avx512vnni_vl() && geru_rt::kernels::has_fma() {
            let unblocked = unsafe {
                gemm_ukernel_unified_i8_g128_4r_8t_vnni512(
                    tile_body,
                    sc,
                    gs0,
                    gs1,
                    gs2,
                    gs3,
                    &xp[0..n_groups],
                    &xp[n_groups..2 * n_groups],
                    &xp[2 * n_groups..3 * n_groups],
                    &xp[3 * n_groups..4 * n_groups],
                    n_groups,
                    0,
                )
            };

            // Verify kslice == unblocked to 0 ULP (`to_bits()`)
            #[repr(C, align(64))]
            struct Aligned256([f32; 256]);
            let mut acc = Aligned256([0.0f32; 256]);
            let kc_groups = 8usize;
            let mut kb = 0usize;
            while kb < n_groups {
                let kc = kc_groups.min(n_groups - kb);
                unsafe {
                    gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice(
                        tile_body,
                        gs0,
                        gs1,
                        gs2,
                        gs3,
                        &xp[kb..kb + kc],
                        &xp[n_groups + kb..n_groups + kb + kc],
                        &xp[2 * n_groups + kb..2 * n_groups + kb + kc],
                        &xp[3 * n_groups + kb..3 * n_groups + kb + kc],
                        acc.0.as_mut_ptr(),
                        kc,
                        kb,
                        0,
                        true,
                        kb == 0,
                    );
                }
                kb += kc;
            }
            let ksliced = unsafe { finalize_unified_i8_g128_4r_8t_acc_avx512(acc.0.as_ptr(), sc) };
            for r in 0..4usize {
                for t in 0..8usize {
                    assert_eq!(
                        ksliced[r][t].to_bits(),
                        unblocked[r][t].to_bits(),
                        "g128 kslice 0-ULP mismatch at n_groups={n_groups} r={r} t={t}"
                    );
                    let diff = (unblocked[r][t] - ref_4x8[r][t]).abs();
                    assert!(
                        diff <= 1e-2,
                        "g128 vnni512 vs scalar mismatch (adv={adversarial}, n_groups={n_groups}): diff={diff}"
                    );
                }
            }
            for t in 0..8usize {
                let d1 = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_vnni512(
                        tile_body,
                        sc,
                        gs0,
                        gs1,
                        gs2,
                        gs3,
                        &x_u8[t * in_dim..(t + 1) * in_dim],
                        &dx[t * n_groups..(t + 1) * n_groups],
                        n_groups,
                    )
                };
                for r in 0..4usize {
                    let diff = (d1[r] - ref_4x8[r][t]).abs();
                    assert!(diff <= 1e-2);
                }
            }
        }

        if geru_rt::kernels::has_avx2() {
            for p in 0..4usize {
                let got_avx2 = unsafe {
                    gemm_ukernel_unified_i8_g128_4r_2t_avx2(
                        tile_body,
                        sc,
                        &x_i8[(2 * p) * in_dim..(2 * p + 1) * in_dim],
                        &x_i8[(2 * p + 1) * in_dim..(2 * p + 2) * in_dim],
                        &dx[(2 * p) * n_groups..(2 * p + 1) * n_groups],
                        &dx[(2 * p + 1) * n_groups..(2 * p + 2) * n_groups],
                        n_groups,
                    )
                };
                for r in 0..4usize {
                    for k in 0..2usize {
                        assert_eq!(
                            got_avx2[r][k].to_bits(),
                            ref_4x8[r][2 * p + k].to_bits(),
                            "g128 AVX2 4r*2t bit mismatch (adv={adversarial})"
                        );
                    }
                }
            }
            let d1_avx2 = unsafe {
                vec_dot_unified_i8_g128_4r_1t_avx2(
                    tile_body,
                    sc,
                    &x_i8[..in_dim],
                    &dx[..n_groups],
                    n_groups,
                )
            };
            for r in 0..4usize {
                assert_eq!(d1_avx2[r].to_bits(), ref_4x8[r][0].to_bits());
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_fused_producers_and_swiglu_wdown_parity() {
    let d_model = 128usize;
    let d_ffn = 256usize;
    let seq_len = 17usize; // odd seq_len > 8 exercising padding + multi-group
    let (w_gate, f_gate) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_up, f_up) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_down, f_down) = make_test_unified_weights(d_ffn, d_model, true, false);

    let mut hidden: Vec<f32> = (0..seq_len * d_model)
        .map(|i| (((i * 29 + 3) % 101) as f32 - 50.0) * 0.04)
        .collect();
    let delta: Vec<f32> = (0..seq_len * d_model)
        .map(|i| (((i * 17 + 7) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let gamma: Vec<f32> = (0..d_model).map(|i| 0.8 + 0.003 * (i as f32)).collect();
    let eps = 1e-6f32;

    // FP64 reference: residual add + RMSNorm + FWHT-128 + Gate/Up + SiLU + FWHT-128 + W_down + residual
    let mut ref_hidden: Vec<f64> = hidden.iter().zip(delta.iter()).map(|(&h, &d)| f64::from(h) + f64::from(d)).collect();
    for p in 0..seq_len {
        let h_row = &ref_hidden[p * d_model..(p + 1) * d_model];
        let ss: f64 = h_row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / ((ss / d_model as f64) + eps as f64).sqrt();
        let mut x_norm = vec![0.0f64; d_model];
        for i in 0..d_model {
            x_norm[i] = h_row[i] * inv_rms * f64::from(gamma[i]);
        }
        let blk: &mut [f64; 128] = (&mut x_norm[..128]).try_into().unwrap();
        geru_rt::requant::fwht_128_f64_in_place(blk);

        let mut act = vec![0.0f64; d_ffn];
        for r in 0..d_ffn {
            let mut g_val = 0.0f64;
            let mut u_val = 0.0f64;
            for k in 0..d_model {
                g_val += x_norm[k] * f64::from(f_gate[r * d_model + k]);
                u_val += x_norm[k] * f64::from(f_up[r * d_model + k]);
            }
            act[r] = (g_val / (1.0 + (-g_val).exp())) * u_val;
        }
        for chunk in act.chunks_exact_mut(128) {
            let b: &mut [f64; 128] = chunk.try_into().unwrap();
            geru_rt::requant::fwht_128_f64_in_place(b);
        }
        for r in 0..d_model {
            let mut d_val = 0.0f64;
            for k in 0..d_ffn {
                d_val += act[k] * f64::from(f_down[r * d_ffn + k]);
            }
            ref_hidden[p * d_model + r] += d_val;
        }
    }

    let mut scratch = geru_rt::kernels::UnifiedActScratch::default();
    geru_rt::kernels::fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
        &mut hidden,
        &delta,
        &gamma,
        eps,
        true,
        &mut scratch,
        seq_len,
        d_model,
        4,
    )
    .expect("fused res+norm+fwht+quant");
    geru_rt::kernels::matmul_fused_swiglu_fwht128_unified_g128(
        &w_gate,
        &w_up,
        &mut scratch,
        seq_len,
        true,
        4,
    )
    .expect("fused swiglu+fwht+g128");
    geru_rt::kernels::matmul_unified_i8_g128_residual_accum(
        &w_down,
        &scratch,
        seq_len,
        &mut hidden,
        None,
        true,
        None,
        4,
    )
    .expect("wdown g128 residual accum");

    let ref_f32: Vec<f32> = ref_hidden.iter().map(|&v| v as f32).collect();
    let rep = common::parity::compute_parity_report(&hidden, &ref_f32);
    assert!(rep.all_finite, "unified fused SwiGLU+FWHT+Wdown produced non-finite values");
    assert!(
        rep.cosine >= 0.9997 && rep.rel_l2 <= 0.06 && rep.max_abs <= 2.4e4,
        "unified fused SwiGLU+FWHT+Wdown parity failed: cos={} rel_l2={} max_abs={}",
        rep.cosine,
        rep.rel_l2,
        rep.max_abs
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_i8_wider_kblocked_microkernels_0ulp_and_edge_tokens() {
    use geru_rt::kernels::{
        finalize_unified_i8_g128_4r_6t_acc_avx512,
        finalize_unified_i8_row_4r_8t_acc_avx512, finalize_unified_i8_row_gateup_4r_6t_acc_avx512,
        gemm_ukernel_unified_i8_g128_4r_6t_vnni512,
        gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice,
        gemm_ukernel_unified_i8_g128_4r_8t_vnni512,
        gemm_ukernel_unified_i8_row_4r_8t_vnni512,
        gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice,
        gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice,
        vec_dot_unified_i8_g128_4r_1t_scalar, vec_dot_unified_i8_row_4r_1t_scalar,
        UnifiedG128PairBlock, UnifiedU8PairBlock,
    };

    #[repr(C, align(64))]
    struct AlignedI32([i32; 512]);
    #[repr(C, align(64))]
    struct AlignedF32([f32; 256]);

    // 1. UnifiedI8Row 4r*8t_kslice, gateup_4r*6t (unblocked & kslice) at K=2560 (80 blocks)
    if geru_rt::kernels::has_avx512vnni_vl() && geru_rt::kernels::has_fma() {
        let in_dim = 2560usize;
        let out_dim = 16usize;
        let n_blocks = in_dim / 32;
        let (w_a, _) = make_test_unified_weights(in_dim, out_dim, false, false);
        let (w_b, _) = make_test_unified_weights(in_dim, out_dim, false, true);

        let mut x_i8 = vec![0u8; 8 * in_dim];
        let mut dx8 = [0.0f32; 8];
        let mut xp = vec![UnifiedU8PairBlock::default(); 4 * n_blocks];
        for t in 0..8usize {
            dx8[t] = 0.017 + 0.002 * (t as f32);
            for b in 0..n_blocks {
                for e in 0..32usize {
                    let q = (((t * 37 + b * 19 + e * 11) % 255) as i32 - 127) as i8;
                    x_i8[t * in_dim + b * 32 + e] = q as u8;
                    xp[(t / 2) * n_blocks + b].u_pair[(t % 2) * 32 + e] = (q as u8) ^ 0x80;
                }
            }
        }

        let body_a = unsafe { w_a.tile_body_ptr(0) };
        let body_b = unsafe { w_b.tile_body_ptr(0) };
        let sc_a = w_a.tile_row_scales_4(0, 0);
        let sm_a = w_a.row_sums_4(0);
        let sc_b = w_b.tile_row_scales_4(0, 0);
        let sm_b = w_b.row_sums_4(0);

        let ref_a0 = unsafe {
            gemm_ukernel_unified_i8_row_4r_8t_vnni512(
                body_a,
                sc_a,
                sm_a,
                &xp[0..n_blocks],
                &xp[n_blocks..2 * n_blocks],
                &xp[2 * n_blocks..3 * n_blocks],
                &xp[3 * n_blocks..4 * n_blocks],
                &dx8,
                n_blocks,
                0,
            )
        };
        let ref_b0 = unsafe {
            gemm_ukernel_unified_i8_row_4r_8t_vnni512(
                body_b,
                sc_b,
                sm_b,
                &xp[0..n_blocks],
                &xp[n_blocks..2 * n_blocks],
                &xp[2 * n_blocks..3 * n_blocks],
                &xp[3 * n_blocks..4 * n_blocks],
                &dx8,
                n_blocks,
                0,
            )
        };

        // 4r*8t_kslice (KC=20) == 4r*8t to 0 ULP
        let mut acc = AlignedI32([0; 512]);
        let mut kb = 0usize;
        while kb < n_blocks {
            let kc = 20usize.min(n_blocks - kb);
            unsafe {
                gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice(
                    body_a,
                    &xp[kb..kb + kc],
                    &xp[n_blocks + kb..n_blocks + kb + kc],
                    &xp[2 * n_blocks + kb..2 * n_blocks + kb + kc],
                    &xp[3 * n_blocks + kb..3 * n_blocks + kb + kc],
                    acc.0.as_mut_ptr(),
                    kc,
                    kb,
                    0,
                    true,
                    kb == 0,
                );
            }
            kb += kc;
        }
        let got_8t_ks = unsafe { finalize_unified_i8_row_4r_8t_acc_avx512(acc.0.as_ptr(), sc_a, sm_a, &dx8) };
        for r in 0..4usize {
            for t in 0..8usize {
                assert_eq!(got_8t_ks[r][t].to_bits(), ref_a0[r][t].to_bits());
                let ds = unsafe {
                    vec_dot_unified_i8_row_4r_1t_scalar(
                        body_a,
                        sc_a,
                        sm_a,
                        &x_i8[t * in_dim..(t + 1) * in_dim],
                        dx8[t],
                        n_blocks,
                        false,
                    )
                };
                assert!((got_8t_ks[r][t] - ds[r]).abs() <= 1e-3);
            }
        }

        // gateup_4r*6t_kslice (KC=20) == separate gate & up 4r*8t to 0 ULP
        let dx6: [f32; 6] = dx8[0..6].try_into().unwrap();
        kb = 0;
        while kb < n_blocks {
            let kc = 20usize.min(n_blocks - kb);
            unsafe {
                gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice(
                    body_a,
                    body_b,
                    &xp[kb..kb + kc],
                    &xp[n_blocks + kb..n_blocks + kb + kc],
                    &xp[2 * n_blocks + kb..2 * n_blocks + kb + kc],
                    acc.0.as_mut_ptr(),
                    kc,
                    kb,
                    0,
                    true,
                    kb == 0,
                );
            }
            kb += kc;
        }
        let (got_g, got_u) = unsafe {
            finalize_unified_i8_row_gateup_4r_6t_acc_avx512(acc.0.as_ptr(), sc_a, sm_a, sc_b, sm_b, &dx6)
        };
        for r in 0..4usize {
            for t in 0..6usize {
                assert_eq!(got_g[r][t].to_bits(), ref_a0[r][t].to_bits(), "gateup gate 0-ULP mismatch");
                assert_eq!(got_u[r][t].to_bits(), ref_b0[r][t].to_bits(), "gateup up 0-ULP mismatch");
            }
        }
    }

    // 2. UnifiedI8RowG128Aux 4r*6t and 4r*6t_kslice at K=9728 (76 groups)
    if geru_rt::kernels::has_avx512vnni_vl() && geru_rt::kernels::has_fma() {
        let n_groups = 76usize;
        let in_dim = n_groups * 128;
        let (uw, _) = make_test_unified_weights(in_dim, 16, true, false);
        let mut x_i8 = vec![0u8; 8 * in_dim];
        let mut dx = vec![0.0f32; 8 * n_groups];
        let mut xp = vec![UnifiedG128PairBlock::default(); 4 * n_groups];
        for t in 0..8usize {
            for g in 0..n_groups {
                let d = 0.013 + 0.002 * (((t + g) % 9) as f32);
                dx[t * n_groups + g] = d;
                let pair_blk = &mut xp[(t / 2) * n_groups + g];
                if t % 2 == 0 {
                    pair_blk.dx_pair[0..8].fill(d);
                } else {
                    pair_blk.dx_pair[8..16].fill(d);
                }
                for sub in 0..4usize {
                    for e in 0..32usize {
                        let q = (((t * 47 + g * 31 + sub * 13 + e * 5) % 255) as i32 - 127) as i8;
                        x_i8[t * in_dim + g * 128 + sub * 32 + e] = q as u8;
                        pair_blk.u_pair[sub][(t % 2) * 32 + e] = (q as u8) ^ 0x80;
                    }
                }
            }
        }
        let tile_body = unsafe { uw.tile_body_ptr(0) };
        let sc = uw.tile_row_scales_4(0, 0);
        let gs = uw.group_sums_i16().expect("aligned gs");
        let (gs0, gs1, gs2, gs3) = (
            &gs[0..n_groups],
            &gs[n_groups..2 * n_groups],
            &gs[2 * n_groups..3 * n_groups],
            &gs[3 * n_groups..4 * n_groups],
        );
        let ref_8t = unsafe {
            gemm_ukernel_unified_i8_g128_4r_8t_vnni512(
                tile_body,
                sc,
                gs0,
                gs1,
                gs2,
                gs3,
                &xp[0..n_groups],
                &xp[n_groups..2 * n_groups],
                &xp[2 * n_groups..3 * n_groups],
                &xp[3 * n_groups..4 * n_groups],
                n_groups,
                0,
            )
        };
        let got_6t = unsafe {
            gemm_ukernel_unified_i8_g128_4r_6t_vnni512(
                tile_body,
                sc,
                gs0,
                gs1,
                gs2,
                gs3,
                &xp[0..n_groups],
                &xp[n_groups..2 * n_groups],
                &xp[2 * n_groups..3 * n_groups],
                n_groups,
                0,
            )
        };
        let mut acc_f = AlignedF32([0.0f32; 256]);
        let mut kb = 0usize;
        while kb < n_groups {
            let kc = 8usize.min(n_groups - kb);
            unsafe {
                gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice(
                    tile_body,
                    gs0,
                    gs1,
                    gs2,
                    gs3,
                    &xp[kb..kb + kc],
                    &xp[n_groups + kb..n_groups + kb + kc],
                    &xp[2 * n_groups + kb..2 * n_groups + kb + kc],
                    acc_f.0.as_mut_ptr(),
                    kc,
                    kb,
                    0,
                    true,
                    kb == 0,
                );
            }
            kb += kc;
        }
        let got_6t_ks = unsafe { finalize_unified_i8_g128_4r_6t_acc_avx512(acc_f.0.as_ptr(), sc) };
        for r in 0..4usize {
            for t in 0..6usize {
                assert_eq!(got_6t[r][t].to_bits(), ref_8t[r][t].to_bits(), "g128 4r*6t 0-ULP mismatch");
                assert_eq!(got_6t_ks[r][t].to_bits(), ref_8t[r][t].to_bits(), "g128 4r*6t kslice 0-ULP mismatch");
                let ds = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_scalar(
                        tile_body,
                        sc,
                        gs0,
                        gs1,
                        gs2,
                        gs3,
                        &x_i8[t * in_dim..(t + 1) * in_dim],
                        &dx[t * n_groups..(t + 1) * n_groups],
                        n_groups,
                        false,
                    )
                };
                assert!((got_6t[r][t] - ds[r]).abs() <= 1e-2);
            }
        }
    }

    // 3. Full dispatcher parity across edge token counts (1, 7, 8, 12, 13, 24, 31, 32, 64) & wide K (2560 -> 256)
    let d_model = 2560usize;
    let d_ffn = 256usize;
    let (w_gate, f_gate) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_up, f_up) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_down, f_down) = make_test_unified_weights(d_ffn, d_model, true, false);
    for &seq_len in &[1usize, 7, 8, 12, 13, 24, 31, 32, 64] {
        let x: Vec<f32> = (0..seq_len * d_model)
            .map(|i| (((i * 23 + 9) % 103) as f32 - 51.0) * 0.025)
            .collect();
        let mut scratch = geru_rt::kernels::UnifiedActScratch::default();
        let mut out_row = vec![0.0f32; seq_len * d_ffn];
        geru_rt::kernels::matmul_unified_i8_from_f32(
            &w_gate,
            &x,
            seq_len,
            &mut scratch,
            &mut out_row,
            None,
            false,
            None,
            8,
        )
        .expect("matmul_unified_i8_from_f32 ok");

        // Compare row GEMM against FP64 reference (cosine >= 0.9997 + all_finite + rel_l2 + max_abs)
        let mut ref_row_f32 = vec![0.0f32; seq_len * d_ffn];
        for p in 0..seq_len {
            let xr = &x[p * d_model..(p + 1) * d_model];
            for r in 0..d_ffn {
                let mut ref_v = 0.0f64;
                for k in 0..d_model {
                    ref_v += f64::from(xr[k]) * f64::from(f_gate[r * d_model + k]);
                }
                ref_row_f32[p * d_ffn + r] = ref_v as f32;
            }
        }
        let rep = common::parity::compute_parity_report(&out_row, &ref_row_f32);
        assert!(rep.all_finite, "row GEMM non-finite at seq_len={seq_len}");
        assert!(
            rep.cosine >= 0.9997 && rep.rel_l2 <= 0.01 && rep.max_abs <= 1.5,
            "row GEMM parity failed at seq_len={seq_len}: cos={} rel_l2={} max_abs={}",
            rep.cosine,
            rep.rel_l2,
            rep.max_abs
        );

        // Exercise fused SwiGLU + W_down path across all edge token counts
        geru_rt::kernels::fused_fwht128_quantize_unified_row(
            &x,
            false,
            &mut scratch,
            seq_len,
            d_model,
            8,
        )
        .expect("quantize ok");
        geru_rt::kernels::matmul_fused_swiglu_fwht128_unified_g128(
            &w_gate,
            &w_up,
            &mut scratch,
            seq_len,
            false,
            8,
        )
        .expect("swiglu ok");
        let mut out_down = vec![0.0f32; seq_len * d_model];
        geru_rt::kernels::matmul_unified_i8_g128_residual_accum(
            &w_down,
            &scratch,
            seq_len,
            &mut out_down,
            None,
            false,
            None,
            8,
        )
        .expect("wdown ok");
        assert!(out_down.iter().all(|v| v.is_finite()));
        let _ = (&f_up, &f_down);
    }
}

#[test]
fn test_fused_unified_row_norm_fwht_quantize_edge_cases() {
    use geru_rt::kernels::{
        fused_fwht128_quantize_unified_row,
        fused_residual_add_rmsnorm_fwht128_quantize_unified_row,
        fused_rmsnorm_fwht128_quantize_unified_row,
        unified_pair_supported,
        unified_vnni_u8_mode,
        UnifiedActScratch,
    };

    fn decode_unified_row(scratch: &UnifiedActScratch, r: usize, dim: usize) -> (Vec<f64>, f32) {
        let dx = scratch.row_scales[r];
        let mut out = vec![0.0f64; dim];
        if scratch.active_is_pair {
            let n_blocks = dim / 32;
            let pair_base = (r / 2) * n_blocks;
            let half = (r % 2) * 32;
            for b in 0..n_blocks {
                for j in 0..32 {
                    let u = scratch.u8_pairs[pair_base + b].u_pair[half + j];
                    let q = (u ^ 0x80) as i8;
                    out[b * 32 + j] = f64::from(q) * f64::from(dx);
                }
            }
        } else {
            let u8_bias = unified_vnni_u8_mode();
            for k in 0..dim {
                let raw = scratch.q_bytes[r * dim + k];
                let q = if u8_bias { (raw ^ 0x80) as i8 } else { raw as i8 };
                out[k] = f64::from(q) * f64::from(dx);
            }
        }
        (out, dx)
    }

    fn check_cos_and_err(got: &[f64], ref_v: &[f64], dx: f32, label: &str) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_err = 0.0f64;
        for (&g, &r) in got.iter().zip(ref_v.iter()) {
            dot += g * r;
            na += g * g;
            nb += r * r;
            max_err = max_err.max((g - r).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= 0.99985, "{label}: cos={cos} < 0.99985");
        assert!(
            max_err <= f64::from(dx) * 0.55 + 1e-4,
            "{label}: max_err={max_err}, dx={dx}"
        );
    }

    let eps = 1e-6f32;
    let expect_pair_supported = unified_pair_supported();

    for &(seq_len, dim) in &[
        (1usize, 128usize),
        (3, 256),
        (7, 1024),
        (8, 1024),
        (9, 1024),
        (17, 1024),
        (33, 1024),
        (17, 5120), // exercises TLS > 4096 fallback when apply_fwht=true
    ] {
        let gamma: Vec<f32> = (0..dim).map(|i| 0.75 + 0.0011 * ((i % 97) as f32)).collect();
        let mut hidden_orig = vec![0.0f32; seq_len * dim];
        let mut delta = vec![0.0f32; seq_len * dim];
        for r in 0..seq_len {
            // Make row 1 (when seq_len >= 3) and the last row when seq_len == 9 all-zero edge cases.
            let is_zero_row = (seq_len >= 3 && r == 1) || (seq_len == 9 && r == 8);
            if !is_zero_row {
                for k in 0..dim {
                    hidden_orig[r * dim + k] =
                        (((r * 41 + k * 19 + 7) % 131) as f32 - 65.0) * 0.021;
                    delta[r * dim + k] =
                        (((r * 29 + k * 13 + 3) % 109) as f32 - 54.0) * 0.017;
                }
            }
        }

        for &apply_fwht in &[false, true] {
            let mut scratch = UnifiedActScratch::default();

            // 1. fused_rmsnorm_fwht128_quantize_unified_row
            fused_rmsnorm_fwht128_quantize_unified_row(
                &hidden_orig,
                &gamma,
                eps,
                apply_fwht,
                &mut scratch,
                seq_len,
                dim,
                8,
            )
            .expect("rmsnorm unified row ok");
            assert_eq!(scratch.active_is_pair, seq_len >= 8 && expect_pair_supported);

            for r in 0..seq_len {
                let x_row = &hidden_orig[r * dim..(r + 1) * dim];
                let (got, dx) = decode_unified_row(&scratch, r, dim);
                if x_row.iter().all(|&v| v == 0.0) {
                    assert_eq!(dx, 0.0, "zero row dx must be 0");
                    assert!(got.iter().all(|&v| v == 0.0), "zero row must decode to 0");
                } else {
                    let ss: f64 = x_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let inv_rms = 1.0 / ((ss / dim as f64) + f64::from(eps)).sqrt();
                    let mut ref_v: Vec<f64> = (0..dim)
                        .map(|k| f64::from(x_row[k]) * inv_rms * f64::from(gamma[k]))
                        .collect();
                    if apply_fwht {
                        for chunk in ref_v.chunks_exact_mut(128) {
                            let blk: &mut [f64; 128] = chunk.try_into().unwrap();
                            geru_rt::requant::fwht_128_f64_in_place(blk);
                        }
                    }
                    check_cos_and_err(
                        &got,
                        &ref_v,
                        dx,
                        &format!("rmsnorm seq={seq_len} dim={dim} fwht={apply_fwht} r={r}"),
                    );
                }
            }

            if scratch.active_is_pair && seq_len % 2 == 1 {
                let n_blocks = dim / 32;
                let pair_base = (seq_len / 2) * n_blocks;
                for b in 0..n_blocks {
                    assert!(
                        scratch.u8_pairs[pair_base + b].u_pair[32..64]
                            .iter()
                            .all(|&u| u == 0x80),
                        "odd trailing pair half must be 0x80"
                    );
                }
            }

            // 2. fused_fwht128_quantize_unified_row
            fused_fwht128_quantize_unified_row(
                &hidden_orig,
                apply_fwht,
                &mut scratch,
                seq_len,
                dim,
                8,
            )
            .expect("fwht unified row ok");
            for r in 0..seq_len {
                let x_row = &hidden_orig[r * dim..(r + 1) * dim];
                let (got, dx) = decode_unified_row(&scratch, r, dim);
                if x_row.iter().all(|&v| v == 0.0) {
                    assert_eq!(dx, 0.0);
                    assert!(got.iter().all(|&v| v == 0.0));
                } else {
                    let mut ref_v: Vec<f64> = x_row.iter().map(|&v| f64::from(v)).collect();
                    if apply_fwht {
                        for chunk in ref_v.chunks_exact_mut(128) {
                            let blk: &mut [f64; 128] = chunk.try_into().unwrap();
                            geru_rt::requant::fwht_128_f64_in_place(blk);
                        }
                    }
                    check_cos_and_err(
                        &got,
                        &ref_v,
                        dx,
                        &format!("fwht seq={seq_len} dim={dim} fwht={apply_fwht} r={r}"),
                    );
                }
            }

            // 3. fused_residual_add_rmsnorm_fwht128_quantize_unified_row
            let mut hidden_mut = hidden_orig.clone();
            fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
                &mut hidden_mut,
                &delta,
                &gamma,
                eps,
                apply_fwht,
                &mut scratch,
                seq_len,
                dim,
                8,
            )
            .expect("res+rmsnorm unified row ok");

            for r in 0..seq_len {
                let h_row = &hidden_mut[r * dim..(r + 1) * dim];
                for k in 0..dim {
                    let expected_h = hidden_orig[r * dim + k] + delta[r * dim + k];
                    assert!(
                        (h_row[k] - expected_h).abs() <= 1e-6,
                        "residual add mismatch at seq={seq_len} r={r} k={k}"
                    );
                }
                let (got, dx) = decode_unified_row(&scratch, r, dim);
                if h_row.iter().all(|&v| v == 0.0) {
                    assert_eq!(dx, 0.0);
                    assert!(got.iter().all(|&v| v == 0.0));
                } else {
                    let ss: f64 = h_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let inv_rms = 1.0 / ((ss / dim as f64) + f64::from(eps)).sqrt();
                    let mut ref_v: Vec<f64> = (0..dim)
                        .map(|k| f64::from(h_row[k]) * inv_rms * f64::from(gamma[k]))
                        .collect();
                    if apply_fwht {
                        for chunk in ref_v.chunks_exact_mut(128) {
                            let blk: &mut [f64; 128] = chunk.try_into().unwrap();
                            geru_rt::requant::fwht_128_f64_in_place(blk);
                        }
                    }
                    check_cos_and_err(
                        &got,
                        &ref_v,
                        dx,
                        &format!("res_rmsnorm seq={seq_len} dim={dim} fwht={apply_fwht} r={r}"),
                    );
                }
            }
        }
    }

    // Subnormal / tiny magnitude edge case (must stay finite, no NaN/Inf).
    let dim = 128usize;
    let tiny_x = vec![1e-39f32; 8 * dim];
    let gamma = vec![1.0f32; dim];
    let mut scratch = UnifiedActScratch::default();
    fused_rmsnorm_fwht128_quantize_unified_row(
        &tiny_x,
        &gamma,
        0.0,
        false,
        &mut scratch,
        8,
        dim,
        4,
    )
    .expect("tiny subnormal row ok");
    assert!(scratch.row_scales[..8].iter().all(|s| s.is_finite()));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_i8_hybrid_4r_3t_2t_avx2_saturation_and_edge_counts() {
    use geru_rt::kernels::{
        gemm_ukernel_unified_i8_g128_4r_2t_avx2, gemm_ukernel_unified_i8_g128_4r_3t_avx2,
        gemm_ukernel_unified_i8_row_4r_2t_avx2, gemm_ukernel_unified_i8_row_4r_3t_avx2,
        vec_dot_unified_i8_g128_4r_1t_scalar, vec_dot_unified_i8_row_4r_1t_scalar,
    };

    if !geru_rt::kernels::has_avx2() {
        return;
    }

    let build_tetrad = |n_blocks: usize, max_sat: bool| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, [i32; 4], Vec<i16>) {
        let mut tetrad = vec![0u8; n_blocks * 512];
        let mut x0 = vec![0u8; n_blocks * 32];
        let mut x1 = vec![0u8; n_blocks * 32];
        let mut x2 = vec![0u8; n_blocks * 32];
        let mut row_sums = [0i32; 4];
        let n_groups = n_blocks.div_ceil(4);
        let mut group_sums = vec![0i16; 4 * n_groups];
        for b in 0..n_blocks {
            for e in 0..32usize {
                let qx0: i8 = if max_sat || (b + e) % 2 == 0 { 127 } else { -127 };
                let qx1: i8 = if max_sat || (b * 3 + e) % 2 == 0 { -127 } else { 127 };
                let qx2: i8 = if max_sat {
                    if e % 2 == 0 { 127 } else { -127 }
                } else {
                    ((((b * 29 + e * 17) % 255) as i32) - 127) as i8
                };
                x0[b * 32 + e] = qx0 as u8;
                x1[b * 32 + e] = qx1 as u8;
                x2[b * 32 + e] = qx2 as u8;
                for r in 0..4usize {
                    let qw: i8 = if max_sat {
                        if r % 2 == 0 { -128 } else { 127 }
                    } else if (r + b + e) % 5 == 0 {
                        -128
                    } else {
                        ((((r * 37 + b * 19 + e * 11) % 256) as i32) - 128) as i8
                    };
                    tetrad[b * 512 + r * 32 + e] = qw as u8;
                    row_sums[r] += qw as i32;
                    if n_groups > 0 {
                        group_sums[r * n_groups + b / 4] += qw as i16;
                    }
                }
            }
        }
        (tetrad, x0, x1, x2, row_sums, group_sums)
    };

    let sc = [0.013f32, 0.029, 0.041, 0.007];
    let (dx0, dx1, dx2) = (0.031f32, 0.057f32, 0.019f32);

    for &max_sat in &[true, false] {
        for &n_blocks in &[0usize, 1, 7, 128] {
            let (tetrad, x0, x1, x2, row_sums, _) = build_tetrad(n_blocks, max_sat);
            let got3 = unsafe {
                gemm_ukernel_unified_i8_row_4r_3t_avx2(
                    tetrad.as_ptr(), sc, &x0, &x1, &x2, dx0, dx1, dx2, n_blocks,
                )
            };
            let got2 = unsafe {
                gemm_ukernel_unified_i8_row_4r_2t_avx2(
                    tetrad.as_ptr(), sc, &x0, &x1, dx0, dx1, n_blocks,
                )
            };
            let refs = unsafe {
                [
                    vec_dot_unified_i8_row_4r_1t_scalar(tetrad.as_ptr(), sc, row_sums, &x0, dx0, n_blocks, false),
                    vec_dot_unified_i8_row_4r_1t_scalar(tetrad.as_ptr(), sc, row_sums, &x1, dx1, n_blocks, false),
                    vec_dot_unified_i8_row_4r_1t_scalar(tetrad.as_ptr(), sc, row_sums, &x2, dx2, n_blocks, false),
                ]
            };
            for r in 0..4usize {
                for t in 0..3usize {
                    assert_eq!(
                        got3[r][t].to_bits(),
                        refs[t][r].to_bits(),
                        "row 4r_3t mismatch (sat={max_sat}, n_blocks={n_blocks}, r={r}, t={t})"
                    );
                }
                for t in 0..2usize {
                    assert_eq!(
                        got2[r][t].to_bits(),
                        refs[t][r].to_bits(),
                        "row 4r_2t mismatch (sat={max_sat}, n_blocks={n_blocks}, r={r}, t={t})"
                    );
                }
            }
        }

        for &n_groups in &[0usize, 1, 5] {
            let n_blocks = n_groups * 4;
            let (tetrad, x0, x1, x2, _, gs_flat) = build_tetrad(n_blocks, max_sat);
            let dx0_g: Vec<f32> = (0..n_groups).map(|g| 0.02 + 0.007 * (g as f32)).collect();
            let dx1_g: Vec<f32> = (0..n_groups).map(|g| 0.05 - 0.004 * (g as f32)).collect();
            let dx2_g: Vec<f32> = (0..n_groups).map(|g| 0.03 + 0.005 * (g as f32)).collect();
            let got3 = unsafe {
                gemm_ukernel_unified_i8_g128_4r_3t_avx2(
                    tetrad.as_ptr(), sc, &x0, &x1, &x2, &dx0_g, &dx1_g, &dx2_g, n_groups,
                )
            };
            let got2 = unsafe {
                gemm_ukernel_unified_i8_g128_4r_2t_avx2(
                    tetrad.as_ptr(), sc, &x0, &x1, &dx0_g, &dx1_g, n_groups,
                )
            };
            let gs0 = &gs_flat[0..n_groups];
            let gs1 = &gs_flat[n_groups..2 * n_groups];
            let gs2 = &gs_flat[2 * n_groups..3 * n_groups];
            let gs3 = &gs_flat[3 * n_groups..4 * n_groups];
            let refs = unsafe {
                [
                    vec_dot_unified_i8_g128_4r_1t_scalar(tetrad.as_ptr(), sc, gs0, gs1, gs2, gs3, &x0, &dx0_g, n_groups, false),
                    vec_dot_unified_i8_g128_4r_1t_scalar(tetrad.as_ptr(), sc, gs0, gs1, gs2, gs3, &x1, &dx1_g, n_groups, false),
                    vec_dot_unified_i8_g128_4r_1t_scalar(tetrad.as_ptr(), sc, gs0, gs1, gs2, gs3, &x2, &dx2_g, n_groups, false),
                ]
            };
            for r in 0..4usize {
                for t in 0..3usize {
                    assert_eq!(
                        got3[r][t].to_bits(),
                        refs[t][r].to_bits(),
                        "g128 4r_3t mismatch (sat={max_sat}, n_groups={n_groups}, r={r}, t={t})"
                    );
                }
                for t in 0..2usize {
                    assert_eq!(
                        got2[r][t].to_bits(),
                        refs[t][r].to_bits(),
                        "g128 4r_2t mismatch (sat={max_sat}, n_groups={n_groups}, r={r}, t={t})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_scoped_slice_none_and_unified_i8_wave_scales() {
    use geru_rt::kernels::{
        matmul_unified_i8_row_slices, Rowq8TetradPanel, UnifiedAuxKind, UnifiedI8RowWeights,
        UnifiedU8PairBlock,
    };

    // 1. ThreadPool::execute_batch_scoped_slice must reject None slots on BOTH 1-slot and multi-slot paths
    let pool = ThreadPool::new(2);
    let mut single_none: [Option<fn()>; 1] = [None];
    assert!(pool.execute_batch_scoped_slice(&mut single_none).is_err());
    let mut multi_none: [Option<fn()>; 2] = [Some(|| {}), None];
    assert!(pool.execute_batch_scoped_slice(&mut multi_none).is_err());

    // 2. matmul_unified_i8_row_slices rejects non-8-aligned padded_len when x_pairs.is_some()
    let in_dim = 128usize;
    let out_dim = 16usize;
    let w = UnifiedI8RowWeights {
        in_dim,
        out_dim,
        aux_kind: UnifiedAuxKind::RowI32,
        panel: Rowq8TetradPanel::Ram(std::sync::Arc::new(vec![0u8; 64 + 16 * in_dim])),
        aux: Rowq8TetradPanel::Ram(std::sync::Arc::new(vec![0u8; out_dim * 4])),
    };
    let seq_len = 130usize;
    let padded_len = 136usize;
    let pairs = vec![UnifiedU8PairBlock::default(); (padded_len / 2) * (in_dim / 32)];
    let mut out = vec![0.0f32; seq_len * out_dim];

    let bad_pad_err = matmul_unified_i8_row_slices(
        &w,
        10,
        10, // not % 8 == 0
        Some(&pairs),
        &[],
        &[],
        true,
        &mut out,
        None,
        false,
        None,
        2,
    );
    assert!(bad_pad_err.is_err());

    // 3. Undersized x_scales / fallback buffers with x_pairs.is_some() must return Err (never panic)
    let short_scales_err = matmul_unified_i8_row_slices(
        &w,
        seq_len,
        padded_len,
        Some(&pairs),
        &[],
        &[],
        true,
        &mut out,
        None,
        false,
        None,
        2,
    );
    assert!(short_scales_err.is_err());

    // 4. Wave-split / multi-token call (padded_len >= 128) with valid buffers succeeds on all CPUs
    let x_q = vec![0u8; seq_len * in_dim];
    let x_scales = vec![0.0f32; padded_len];
    matmul_unified_i8_row_slices(
        &w,
        seq_len,
        padded_len,
        Some(&pairs),
        &x_q,
        &x_scales,
        true,
        &mut out,
        None,
        false,
        None,
        2,
    )
    .expect("wave-split pair matmul with padded x_scales must succeed");

    // 5. Fallback non-pair path with seq_len-sized scales must succeed
    matmul_unified_i8_row_slices(
        &w,
        seq_len,
        seq_len,
        None,
        &x_q,
        &x_scales[..seq_len],
        false,
        &mut out,
        None,
        false,
        None,
        2,
    )
    .expect("non-pair matmul with seq_len x_scales must succeed");
}

#[test]
fn test_scoped_pool_poison_drop_recovery_and_g128_odd_row_parity() {
    use geru_rt::kernels::{
        fused_glu_tanh_activation, fused_rmsnorm_batch, matmul_unified_i8_from_f32,
        matmul_unified_i8_row_slices, quantize_matrix_q8_1, residual_add_batch,
        CanonicalFormat, Rowq8Bytes, Rowq8PairWeights, Rowq8Scales, Rowq8TetradPanel,
        UnifiedActScratch, UnifiedAuxKind, UnifiedI8RowWeights,
    };

    // 1. ThreadPool::execute_batch_scoped must recover cleanly even when a task's panic payload
    // panics during Drop (on worker thread) and wait until all workers leave active state.
    struct PoisonDrop(bool);
    impl Drop for PoisonDrop {
        fn drop(&mut self) {
            if self.0 {
                panic!("drop-panic inside panic payload");
            }
        }
    }

    let pool = ThreadPool::new(3);
    let drop_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let tasks: Vec<_> = (0..4)
        .map(|idx| {
            let flag = drop_flag.clone();
            move || {
                if idx == 1 {
                    std::panic::panic_any(PoisonDrop(true));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        })
        .collect();
    let res = pool.execute_batch_scoped(tasks);
    assert!(res.is_err(), "panicking batch must return Err");
    // Pool must remain usable and deadlock-free after unwind + double-panic payload.
    let counter = std::sync::atomic::AtomicUsize::new(0);
    let follow_up: Vec<_> = (0..4)
        .map(|_| || {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })
        .collect();
    pool.execute_batch_scoped(follow_up)
        .expect("pool must remain healthy after unwind");
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 4);

    // 2. matmul_unified_i8_from_f32 with Group128I16 and odd n_rows (e.g. 9 >= 8 triggers pair path)
    // must match single-thread sequential scalar/non-pair execution without missing the odd tail row.
    let in_dim = 128usize;
    let out_dim = 16usize;
    let w_g128 = UnifiedI8RowWeights {
        in_dim,
        out_dim,
        aux_kind: UnifiedAuxKind::Group128I16,
        panel: Rowq8TetradPanel::Ram(std::sync::Arc::new(vec![0u8; 64 + 16 * in_dim])),
        aux: Rowq8TetradPanel::Ram(std::sync::Arc::new(vec![0u8; out_dim * (in_dim / 128) * 2])),
    };
    let n_rows = 9usize; // odd row count >= 8 exercises parallel_even_row_ranges + odd tail
    let x: Vec<f32> = (0..n_rows * in_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let mut scratch_par = UnifiedActScratch::default();
    let mut scratch_seq = UnifiedActScratch::default();
    let mut out_par = vec![0.0f32; n_rows * out_dim];
    let mut out_seq = vec![0.0f32; n_rows * out_dim];
    matmul_unified_i8_from_f32(&w_g128, &x, n_rows, &mut scratch_par, &mut out_par, None, false, None, 4)
        .expect("parallel g128 matmul with odd n_rows must succeed");
    matmul_unified_i8_from_f32(&w_g128, &x, n_rows, &mut scratch_seq, &mut out_seq, None, false, None, 1)
        .expect("single-thread g128 matmul with odd n_rows must succeed");
    assert_eq!(out_par, out_seq);

    // 3. Outer bounds/aux_kind/zero-column rejections across public safe entrypoints
    let mut q_blocks = Vec::new();
    assert!(quantize_matrix_q8_1(&[1.0f32], 0, &mut q_blocks, 1).is_err());

    let overflow_pw = Rowq8PairWeights {
        in_dim: 1usize << 60,
        out_dim: 16,
        bytes: Rowq8Bytes::from_ram(Vec::new()),
        row_scales: Rowq8Scales::from_owned(Vec::new()),
        format: CanonicalFormat::U8128,
        tetrad_panel: None,
    };
    assert!(overflow_pw.tetrad_panel_len().is_none());

    let mut short_pw = Rowq8PairWeights {
        in_dim: 32,
        out_dim: 4,
        bytes: Rowq8Bytes::from_ram(vec![0u8; 4]),
        row_scales: Rowq8Scales::from_owned(vec![1.0f32; 4]),
        format: CanonicalFormat::U8128,
        tetrad_panel: None,
    };
    assert!(short_pw.pack_tetrad_panel(1).is_err());

    let mut out_row = vec![0.0f32; out_dim];
    // Passing Group128I16 weights into Row-only matmul_unified_i8_row_slices must be rejected
    assert!(matmul_unified_i8_row_slices(
        &w_g128,
        1,
        1,
        None,
        &vec![0u8; in_dim],
        &[1.0f32],
        false,
        &mut out_row,
        None,
        false,
        None,
        1,
    )
    .is_err());

    let mut short_out = [1.0f32; 2];
    fused_glu_tanh_activation(&[0.5f32; 8], &[0.5f32; 8], &mut short_out);
    assert!(short_out.iter().all(|v| v.is_finite()));

    let mut rms_out = [0.0f32; 4];
    assert!(fused_rmsnorm_batch(&[1.0f32; 4], &[1.0f32; 2], 1e-5, &mut rms_out, 4, 1).is_err());
    let mut dst_res = [0.0f32; 4];
    assert!(residual_add_batch(&mut dst_res, &[1.0f32; 2], 4, 1).is_err());
}

#[test]
fn test_fused_swiglu_q8_1_pair_and_fwht2pass_bounds_rejections() {
    use geru_rt::kernels::{
        fused_fwht_quantize_unified_row, fused_residual_add_rmsnorm_and_quantize_pairs_batch,
        fused_residual_add_rmsnorm_fwht_quantize_unified_row,
        fused_rmsnorm_fwht_quantize_unified_row, matmul_fused_swiglu_q8_1_row_tiled,
        vec_dot, BlockQ8_1, BlockQ8_1Pair, UnifiedActScratch,
    };

    let in_dim = 64usize;
    let out_dim = 32usize;
    let seq_len = 2usize;
    let w_ok = vec![0u8; out_dim * GgmlType::Q8_0.byte_size_for_elements(in_dim)];
    let mut q_out = vec![BlockQ8_1::default(); seq_len * (out_dim / 32)];
    let mut p_out = vec![BlockQ8_1Pair::default(); (seq_len / 2) * (out_dim / 32)];
    let normed_ok = vec![0.0f32; seq_len * in_dim];
    let q_in_ok = vec![BlockQ8_1::default(); seq_len * (in_dim / 32)];
    let xp_ok = vec![BlockQ8_1Pair::default(); (seq_len / 2) * (in_dim / 32)];

    // 1. matmul_fused_swiglu_q8_1_row_tiled rejects undersized x_pair_in, q8_1_in, w_gate_bytes, normed, and bad in_dim
    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_ok,
        &w_ok,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        &normed_ok,
        None,
        Some(&xp_ok[..0]), // undersized x_pair_in
        &mut [],
        Some(&mut p_out),
        1,
        None,
        None,
        false,
    )
    .is_err());

    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_ok,
        &w_ok,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        &normed_ok,
        Some(&q_in_ok[..seq_len * (in_dim / 32) - 1]), // undersized q8_1_in
        None,
        &mut q_out,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());

    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_ok[..w_ok.len() - 1], // undersized w_gate_bytes
        &w_ok,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        &normed_ok,
        Some(&q_in_ok),
        None,
        &mut q_out,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());

    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_ok,
        &w_ok,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        seq_len,
        &normed_ok[..normed_ok.len() - 1], // undersized normed on FP/fallback path
        None,
        None,
        &mut q_out,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());

    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_ok,
        &w_ok,
        GgmlType::F32,
        48, // not % 32 == 0 when q8_1_in is Some
        out_dim,
        seq_len,
        &normed_ok,
        Some(&q_in_ok),
        None,
        &mut q_out,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());

    // 2. fused_residual_add_rmsnorm_and_quantize_pairs_batch rejects undersized delta and gamma
    let mut h = vec![1.0f32; 2 * 32];
    let delta_ok = vec![0.5f32; 2 * 32];
    let gamma_ok = vec![1.0f32; 32];
    let mut pairs_buf = vec![BlockQ8_1Pair::default(); 4]; // padded_rows=8 -> 4 pairs * 1 block
    assert!(fused_residual_add_rmsnorm_and_quantize_pairs_batch(
        &mut h,
        &delta_ok[..32], // undersized delta
        &gamma_ok,
        1e-5,
        None,
        &mut pairs_buf,
        None,
        32,
        1,
    )
    .is_err());
    assert!(fused_residual_add_rmsnorm_and_quantize_pairs_batch(
        &mut h,
        &delta_ok,
        &gamma_ok[..16], // undersized gamma
        1e-5,
        None,
        &mut pairs_buf,
        None,
        32,
        1,
    )
    .is_err());

    // 3. vec_dot undersized buffer returns Err cleanly
    assert!(vec_dot(&[0u8; 2], GgmlType::F32, &[1.0f32; 4]).is_err());

    // 4. fwht_2pass wrappers reject undersized slices & multiplication overflow cleanly
    let mut u_scratch = UnifiedActScratch::default();
    let mut h128 = vec![1.0f32; 128];
    let d128 = vec![0.5f32; 128];
    let g128 = vec![1.0f32; 128];
    assert!(fused_rmsnorm_fwht_quantize_unified_row(
        &h128[..64],
        &g128,
        1e-5,
        true,
        true,
        &mut u_scratch,
        1,
        128,
        1,
    )
    .is_err());
    assert!(fused_rmsnorm_fwht_quantize_unified_row(
        &h128,
        &g128,
        1e-5,
        true,
        true,
        &mut u_scratch,
        usize::MAX,
        128,
        1,
    )
    .is_err());
    assert!(fused_fwht_quantize_unified_row(
        &h128[..64],
        true,
        true,
        &mut u_scratch,
        1,
        128,
        1,
    )
    .is_err());
    assert!(fused_residual_add_rmsnorm_fwht_quantize_unified_row(
        &mut h128,
        &d128[..64],
        &g128,
        1e-5,
        true,
        true,
        &mut u_scratch,
        1,
        128,
        1,
    )
    .is_err());
}

#[test]
fn test_pair_fallback_and_pair_real_len_bounds_rejections() {
    use geru_rt::kernels::{
        matmul_fused_qkv, matmul_fused_swiglu_q8_1_row_tiled,
        matmul_fused_swiglu_q8_1_row_tiled_with_blockq8,
        matmul_fused_swiglu_q8_1_row_tiled_with_blockq8_ex, matmul_fused_swiglu_row_tiled,
        matmul_fused_swiglu_row_tiled_with_blockq8,
        test_matmul_fused_swiglu_q8_1_row_tiled_two_pass_pair_lane, BlockQ8_1, BlockQ8_1Pair,
    };

    let in_dim = 64usize;
    let out_dim = 32usize;
    let w_q8 = vec![0u8; out_dim * GgmlType::Q8_0.byte_size_for_elements(in_dim)];
    let w_f16 = vec![0u8; out_dim * GgmlType::F16.byte_size_for_elements(in_dim)];

    // 1. matmul_fused_qkv rejects pair_real_len when x_pairs is None
    let mut q_out = vec![0.0f32; 3 * out_dim];
    let mut k_out = vec![0.0f32; 3 * out_dim];
    let mut v_out = vec![0.0f32; 3 * out_dim];
    let x_ok = vec![0.0f32; 8 * in_dim];
    assert!(matmul_fused_qkv(
        &w_q8,
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        out_dim,
        8,
        &x_ok,
        None,
        None,
        &mut q_out,
        &mut k_out,
        &mut v_out,
        None,
        None,
        None,
        1,
        Some(3),
        None,
        None,
        None,
        None,
    )
    .is_err());

    // 2. matmul_fused_qkv rejects ineligible x_pairs=Some when fallback buffers are empty
    let xp_6 = vec![BlockQ8_1Pair::default(); (6 / 2) * (in_dim / 32)];
    let mut q6 = vec![0.0f32; 6 * out_dim];
    let mut k6 = vec![0.0f32; 6 * out_dim];
    let mut v6 = vec![0.0f32; 6 * out_dim];
    assert!(matmul_fused_qkv(
        &w_q8,
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut q6,
        &mut k6,
        &mut v6,
        None,
        None,
        None,
        1,
        None,
        None,
        None,
        None,
        None,
    )
    .is_err());

    // 3. matmul_fused_qkv with x_pairs=Some, pair_real_len=Some(3), seq_len=8, and F16 (forces token-major
    // fallback) clamps writes strictly to real_len=3 without overflowing 3-row outputs.
    let xp_8 = vec![BlockQ8_1Pair::default(); (8 / 2) * (in_dim / 32)];
    q_out.fill(99.0);
    k_out.fill(99.0);
    v_out.fill(99.0);
    matmul_fused_qkv(
        &w_f16,
        &w_f16,
        &w_f16,
        GgmlType::F16,
        in_dim,
        out_dim,
        out_dim,
        8,
        &x_ok[..3 * in_dim],
        None,
        Some(&xp_8),
        &mut q_out,
        &mut k_out,
        &mut v_out,
        None,
        None,
        None,
        1,
        Some(3),
        None,
        None,
        None,
        None,
    )
    .expect("clamped token-major fallback should succeed with real_len-sized outputs");
    assert!(q_out.iter().all(|&v| v == 0.0));
    assert!(k_out.iter().all(|&v| v == 0.0));
    assert!(v_out.iter().all(|&v| v == 0.0));

    // 4. All 6 fused SwiGLU wrappers reject ineligible x_pairs=Some (seq_len=6) when fallback normed/q8_1 are empty
    let mut act_6 = vec![0.0f32; 6 * out_dim];
    assert!(matmul_fused_swiglu_row_tiled(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut act_6,
        false,
        1,
    )
    .is_err());
    assert!(matmul_fused_swiglu_row_tiled_with_blockq8(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut act_6,
        false,
        1,
        None,
        None,
    )
    .is_err());

    let mut q_out_6 = vec![BlockQ8_1::default(); 6 * (out_dim / 32)];
    assert!(matmul_fused_swiglu_q8_1_row_tiled(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut q_out_6,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());
    assert!(matmul_fused_swiglu_q8_1_row_tiled_with_blockq8(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut q_out_6,
        None,
        1,
        None,
        None,
        None,
        None,
        None,
        false,
    )
    .is_err());
    assert!(matmul_fused_swiglu_q8_1_row_tiled_with_blockq8_ex(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut q_out_6,
        None,
        1,
        None,
        None,
        None,
        None,
        None,
        false,
        false,
    )
    .is_err());
    assert!(test_matmul_fused_swiglu_q8_1_row_tiled_two_pass_pair_lane(
        &w_q8,
        &w_q8,
        GgmlType::Q8_0,
        in_dim,
        out_dim,
        6,
        &[],
        None,
        Some(&xp_6),
        &mut q_out_6,
        None,
        1,
        None,
        None,
        false,
    )
    .is_err());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_fused_swiglu_p_chunk_17_18_and_row_padded_tail_bounds() {
    use geru_rt::kernels::{
        fused_residual_add_rmsnorm_fwht128_quantize_unified_row,
        matmul_fused_swiglu_fwht128_unified_g128, matmul_unified_i8_g128_residual_accum,
        matmul_unified_i8_row_slices, UnifiedActScratch, UnifiedU8PairBlock,
    };

    // 1. Fused SwiGLU+FWHT128+G128 across n_rows % 32 in {17, 18, 19} including multi-chunk (49, 50)
    let d_model = 128usize;
    let d_ffn = 256usize;
    let (w_gate, f_gate) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_up, f_up) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_down, f_down) = make_test_unified_weights(d_ffn, d_model, true, false);
    let gamma: Vec<f32> = (0..d_model).map(|i| 0.8 + 0.003 * (i as f32)).collect();
    let eps = 1e-6f32;

    for &seq_len in &[17usize, 18, 19, 49, 50] {
        for &threads in &[1usize, 4] {
            let mut hidden: Vec<f32> = (0..seq_len * d_model)
                .map(|i| (((i * 29 + 3) % 101) as f32 - 50.0) * 0.04)
                .collect();
            let delta: Vec<f32> = (0..seq_len * d_model)
                .map(|i| (((i * 17 + 7) % 89) as f32 - 44.0) * 0.03)
                .collect();

            let mut ref_hidden: Vec<f64> = hidden
                .iter()
                .zip(delta.iter())
                .map(|(&h, &d)| f64::from(h) + f64::from(d))
                .collect();
            for p in 0..seq_len {
                let h_row = &ref_hidden[p * d_model..(p + 1) * d_model];
                let ss: f64 = h_row.iter().map(|&v| v * v).sum();
                let inv_rms = 1.0 / ((ss / d_model as f64) + eps as f64).sqrt();
                let mut x_norm = vec![0.0f64; d_model];
                for i in 0..d_model {
                    x_norm[i] = h_row[i] * inv_rms * f64::from(gamma[i]);
                }
                let blk: &mut [f64; 128] = (&mut x_norm[..128]).try_into().unwrap();
                geru_rt::requant::fwht_128_f64_in_place(blk);

                let mut act = vec![0.0f64; d_ffn];
                for r in 0..d_ffn {
                    let mut g_val = 0.0f64;
                    let mut u_val = 0.0f64;
                    for k in 0..d_model {
                        g_val += x_norm[k] * f64::from(f_gate[r * d_model + k]);
                        u_val += x_norm[k] * f64::from(f_up[r * d_model + k]);
                    }
                    act[r] = (g_val / (1.0 + (-g_val).exp())) * u_val;
                }
                for chunk in act.chunks_exact_mut(128) {
                    let b: &mut [f64; 128] = chunk.try_into().unwrap();
                    geru_rt::requant::fwht_128_f64_in_place(b);
                }
                for r in 0..d_model {
                    let mut d_val = 0.0f64;
                    for k in 0..d_ffn {
                        d_val += act[k] * f64::from(f_down[r * d_ffn + k]);
                    }
                    ref_hidden[p * d_model + r] += d_val;
                }
            }

            let mut scratch = UnifiedActScratch::default();
            fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
                &mut hidden,
                &delta,
                &gamma,
                eps,
                true,
                &mut scratch,
                seq_len,
                d_model,
                threads,
            )
            .expect("fused res+norm+fwht+quant");
            matmul_fused_swiglu_fwht128_unified_g128(
                &w_gate,
                &w_up,
                &mut scratch,
                seq_len,
                true,
                threads,
            )
            .expect("fused swiglu+fwht+g128");
            matmul_unified_i8_g128_residual_accum(
                &w_down,
                &scratch,
                seq_len,
                &mut hidden,
                None,
                true,
                None,
                threads,
            )
            .expect("wdown g128 residual accum");

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&got, &exp) in hidden.iter().zip(ref_hidden.iter()) {
                let g = f64::from(got);
                dot += g * exp;
                na += g * g;
                nb += exp * exp;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(
                cos >= 0.9997,
                "seq_len={seq_len} threads={threads} unified fused SwiGLU+FWHT+Wdown cosine={cos} < 0.9997"
            );
        }
    }

    // 2. matmul_unified_i8_row_slices with padded_len = 16 >= seq_len + 8 (seq_len = 7)
    let in_dim = 128usize;
    let out_dim = 32usize;
    let seq_len = 7usize;
    let (w, _) = make_test_unified_weights(in_dim, out_dim, false, false);
    let n_blocks = in_dim / 32;

    let mut pairs_8 = vec![UnifiedU8PairBlock::default(); (8 / 2) * n_blocks];
    let mut scales_8 = vec![0.0f32; 8];
    let mut x_q = vec![0u8; seq_len * in_dim];
    for p in 0..seq_len {
        let dx = 0.02f32 + 0.005 * (p as f32);
        scales_8[p] = dx;
        for b in 0..n_blocks {
            let pair_idx = p / 2;
            let half = (p % 2) * 32;
            for e in 0..32usize {
                let q = (((p * 19 + b * 11 + e * 7) % 127) as i8).wrapping_sub(63);
                let u = (q as u8) ^ 0x80;
                pairs_8[pair_idx * n_blocks + b].u_pair[half + e] = u;
                x_q[p * in_dim + b * 32 + e] = q as u8;
            }
        }
    }

    let mut pairs_16 = vec![UnifiedU8PairBlock::default(); (16 / 2) * n_blocks];
    pairs_16[..pairs_8.len()].copy_from_slice(&pairs_8);
    let mut scales_16 = vec![0.0f32; 16];
    scales_16[..8].copy_from_slice(&scales_8);

    let mut out_ref = vec![0.0f32; seq_len * out_dim];
    let mut out_pad16 = vec![0.0f32; seq_len * out_dim];
    matmul_unified_i8_row_slices(
        &w,
        seq_len,
        8,
        Some(&pairs_8),
        &x_q,
        &scales_8,
        true,
        &mut out_ref,
        None,
        false,
        None,
        1,
    )
    .expect("padded_len=8 matmul");
    matmul_unified_i8_row_slices(
        &w,
        seq_len,
        16,
        Some(&pairs_16),
        &x_q,
        &scales_16,
        true,
        &mut out_pad16,
        None,
        false,
        None,
        1,
    )
    .expect("padded_len=16 matmul with seq_len=7 must not overflow out_slice");
    assert_eq!(out_ref, out_pad16);
}

#[test]
fn test_rmsnorm_and_unified_i8_g128_small_seq_parity() {
    use geru_rt::kernels::{
        matmul_unified_i8_g128_residual_accum, unified_vnni_u8_mode,
        vec_dot_unified_i8_g128_4r_1t_scalar, UnifiedActScratch,
    };

    // 1. fused_rmsnorm parity across scalar, AVX2, and AVX-512 tail boundaries
    let eps = 1e-6f32;
    for &len in &[1usize, 7, 8, 15, 16, 31, 32, 65] {
        let x: Vec<f32> = (0..len)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.125)
            .collect();
        let gamma: Vec<f32> = (0..len)
            .map(|i| 0.75 + ((i % 9) as f32) * 0.05)
            .collect();
        let mut out = vec![0.0f32; len];
        fused_rmsnorm(&x, &gamma, eps, &mut out);

        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let rms = 1.0f32 / ((sum_sq / (len as f32)) + eps).sqrt();
        for i in 0..len {
            let expected = x[i] * rms * gamma[i];
            let diff = (out[i] - expected).abs();
            assert!(
                diff < 1e-5,
                "fused_rmsnorm len={len} idx={i}: got={} expected={expected} diff={diff}",
                out[i]
            );
        }
    }

    // 2. UnifiedI8RowG128Aux small-seq_len dispatch parity (hits 1-token VNNI512/AVX-VNNI/AVX2 tail)
    let in_dim = 256usize;
    let out_dim = 32usize;
    let k_groups = in_dim / 128;
    let (w, f32_weights) = make_test_unified_weights(in_dim, out_dim, true, false);
    let u8_biased = unified_vnni_u8_mode();

    for &seq_len in &[1usize, 2, 3, 5, 7] {
        let mut scratch = UnifiedActScratch::default();
        scratch.ensure_g128_tokens(seq_len, in_dim);

        let mut x_f32 = vec![0.0f32; seq_len * in_dim];
        for p in 0..seq_len {
            for g in 0..k_groups {
                let dx = 0.015f32 + 0.004 * (p as f32) + 0.002 * (g as f32);
                scratch.g128_scales[p * k_groups + g] = dx;
                for k_in_g in 0..128usize {
                    let k = g * 128 + k_in_g;
                    let q = (((p * 23 + k * 13 + g * 7) % 127) as i8).wrapping_sub(63);
                    scratch.g128_q_bytes[p * in_dim + k] =
                        if u8_biased { (q as u8) ^ 0x80 } else { q as u8 };
                    x_f32[p * in_dim + k] = (q as f32) * dx;
                }
            }
        }

        // Scalar reference using the dequantized quantized inputs (exact integer math check)
        let mut ref_scalar = vec![0.0f32; seq_len * out_dim];
        let mut ref_f32 = vec![0.0f32; seq_len * out_dim];
        let aux_bytes = w.aux_bytes();
        for t in 0..(out_dim / 16) {
            for sub_t in 0..4usize {
                let r0 = t * 16 + sub_t * 4;
                let tile_body = unsafe { w.tile_body_ptr(t) };
                let tetrad_ptr = unsafe { tile_body.add(sub_t * 128) };
                let row_scales_4 = w.tile_row_scales_4(t, sub_t);
                let read_gs = |row: usize| -> Vec<i16> {
                    (0..k_groups)
                        .map(|g| {
                            let off = (row * k_groups + g) * 2;
                            i16::from_le_bytes([aux_bytes[off], aux_bytes[off + 1]])
                        })
                        .collect()
                };
                let gs0 = read_gs(r0);
                let gs1 = read_gs(r0 + 1);
                let gs2 = read_gs(r0 + 2);
                let gs3 = read_gs(r0 + 3);
                for p in 0..seq_len {
                    let xp = &scratch.g128_q_bytes[p * in_dim..(p + 1) * in_dim];
                    let dx = &scratch.g128_scales[p * k_groups..(p + 1) * k_groups];
                    let d = unsafe {
                        vec_dot_unified_i8_g128_4r_1t_scalar(
                            tetrad_ptr,
                            row_scales_4,
                            &gs0,
                            &gs1,
                            &gs2,
                            &gs3,
                            xp,
                            dx,
                            k_groups,
                            u8_biased,
                        )
                    };
                    for lane in 0..4usize {
                        ref_scalar[p * out_dim + r0 + lane] = d[lane];
                    }
                }
            }
        }
        for p in 0..seq_len {
            for r in 0..out_dim {
                let mut acc = 0.0f64;
                for k in 0..in_dim {
                    acc += f64::from(x_f32[p * in_dim + k]) * f64::from(f32_weights[r * in_dim + k]);
                }
                ref_f32[p * out_dim + r] = acc as f32;
            }
        }

        for &threads in &[1usize, 2] {
            let mut out = vec![0.0f32; seq_len * out_dim];
            matmul_unified_i8_g128_residual_accum(
                &w,
                &scratch,
                seq_len,
                &mut out,
                None,
                false,
                None,
                threads,
            )
            .expect("matmul_unified_i8_g128_residual_accum");
            for i in 0..out.len() {
                let diff_s = (out[i] - ref_scalar[i]).abs();
                let diff_f = (out[i] - ref_f32[i]).abs();
                assert!(
                    diff_s < 1e-4 && diff_f < 1e-3,
                    "seq_len={seq_len} threads={threads} idx={i}: got={} ref_scalar={} ref_f32={} diff_s={diff_s} diff_f={diff_f}",
                    out[i], ref_scalar[i], ref_f32[i]
                );
            }
        }
    }
}

#[test]
fn test_unified_i8_u8_biased_non_vnni_avx2_and_swiglu_parity() {
    use geru_rt::kernels::{
        fused_residual_add_rmsnorm_fwht128_quantize_unified_row,
        matmul_fused_swiglu_fwht128_unified_g128, matmul_unified_i8_g128_residual_accum,
        matmul_unified_i8_row_slices, vec_dot_unified_i8_g128_4r_1t_scalar,
        vec_dot_unified_i8_row_4r_1t_scalar, UnifiedActScratch,
    };

    // 1. Explicitly exercise `x_is_u8_biased = true` with token-major (`x_pairs = None`)
    //    inputs across `seq_len` hitting 2-token and 1-token loops in `eval_unified_i8_row_tile_impl`.
    //    On non-VNNI AVX2 CPUs (e.g., Zen 2), signed `gemm_ukernel_unified_i8_row_4r_2t_avx2`
    //    must NOT be dispatched when `x_is_u8_biased == true`.
    let in_dim = 256usize;
    let out_dim = 48usize;
    let n_blocks = in_dim / 32;
    let (w, _) = make_test_unified_weights(in_dim, out_dim, false, true);
    let bias: Vec<f32> = (0..out_dim).map(|r| ((r % 11) as f32 - 5.0) * 0.05).collect();

    for &seq_len in &[1usize, 2, 3, 5, 17] {
        let mut x_q_u8 = vec![0u8; seq_len * in_dim];
        let mut x_scales = vec![0.0f32; seq_len];
        for p in 0..seq_len {
            x_scales[p] = 0.02 + 0.003 * (p as f32);
            for k in 0..in_dim {
                let signed = (((p * 37 + k * 19 + 5) % 251) as i32 - 125) as i8;
                x_q_u8[p * in_dim + k] = (signed as u8) ^ 0x80;
            }
        }

        let mut ref_out = vec![0.0f32; seq_len * out_dim];
        for t in 0..(out_dim / 16) {
            let tile_body = unsafe { w.tile_body_ptr(t) };
            for sub_t in 0..4usize {
                let r0 = t * 16 + sub_t * 4;
                let tet = unsafe { tile_body.add(sub_t * 128) };
                let sc = w.tile_row_scales_4(t, sub_t);
                let sm = w.row_sums_4(r0);
                for p in 0..seq_len {
                    let xp = &x_q_u8[p * in_dim..(p + 1) * in_dim];
                    let d = unsafe {
                        vec_dot_unified_i8_row_4r_1t_scalar(
                            tet, sc, sm, xp, x_scales[p], n_blocks, true,
                        )
                    };
                    for r in 0..4usize {
                        ref_out[p * out_dim + r0 + r] = d[r] + bias[r0 + r];
                    }
                }
            }
        }

        for &threads in &[1usize, 4] {
            // Write mode
            let mut out = vec![0.0f32; seq_len * out_dim];
            matmul_unified_i8_row_slices(
                &w,
                seq_len,
                seq_len,
                None,
                &x_q_u8,
                &x_scales,
                true,
                &mut out,
                Some(&bias),
                false,
                None,
                threads,
            )
            .expect("matmul_unified_i8_row_slices u8_biased");
            for i in 0..out.len() {
                let diff = (out[i] - ref_out[i]).abs();
                assert!(
                    diff <= 1e-4,
                    "u8_biased row_slices seq={seq_len} threads={threads} idx={i}: got={} ref={} diff={diff}",
                    out[i], ref_out[i]
                );
            }

            // Scatter-accumulate mode
            let map: Vec<usize> = (0..seq_len).map(|p| p * 2 + 1).collect();
            let pre: Vec<f32> = (0..(seq_len * 2 + 1) * out_dim)
                .map(|i| ((i * 7 + 3) % 23) as f32 * 0.01)
                .collect();
            let mut out_acc = pre.clone();
            matmul_unified_i8_row_slices(
                &w,
                seq_len,
                seq_len,
                None,
                &x_q_u8,
                &x_scales,
                true,
                &mut out_acc,
                Some(&bias),
                true,
                Some(&map),
                threads,
            )
            .expect("matmul_unified_i8_row_slices u8_biased scatter");
            for p in 0..seq_len {
                let dst = map[p];
                for r in 0..out_dim {
                    let expected = pre[dst * out_dim + r] + ref_out[p * out_dim + r];
                    let got = out_acc[dst * out_dim + r];
                    assert!(
                        (got - expected).abs() <= 1e-4,
                        "u8_biased scatter seq={seq_len} p={p} r={r}: got={got} expected={expected}"
                    );
                }
            }
        }
    }

    // 2. Verify `matmul_fused_swiglu_fwht128_unified_g128` + `matmul_unified_i8_g128_residual_accum`
    //    across odd/2-token/3-token edge lengths against scalar reference.
    let d_model = 128usize;
    let d_ffn = 256usize;
    let (w_gate, f_gate) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_up, f_up) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_down, f_down) = make_test_unified_weights(d_ffn, d_model, true, false);
    let gamma: Vec<f32> = (0..d_model).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();

    for &n_rows in &[1usize, 2, 3, 5, 9, 17] {
        let pre_h: Vec<f32> = (0..n_rows * d_model)
            .map(|i| (((i * 13 + 7) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let delta: Vec<f32> = (0..n_rows * d_model)
            .map(|i| (((i * 19 + 11) % 53) as f32 - 26.0) * 0.025)
            .collect();

        let mut hidden = pre_h.clone();
        let mut scratch = UnifiedActScratch::default();
        fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
            &mut hidden,
            &delta,
            &gamma,
            1e-6,
            true,
            &mut scratch,
            n_rows,
            d_model,
            2,
        )
        .expect("fused_residual_add_rmsnorm_fwht128_quantize_unified_row");

        matmul_fused_swiglu_fwht128_unified_g128(
            &w_gate,
            &w_up,
            &mut scratch,
            n_rows,
            true,
            2,
        )
        .expect("matmul_fused_swiglu_fwht128_unified_g128");

        let mut out_actual = hidden.clone();
        matmul_unified_i8_g128_residual_accum(
            &w_down,
            &scratch,
            n_rows,
            &mut out_actual,
            None,
            true,
            None,
            2,
        )
        .expect("matmul_unified_i8_g128_residual_accum");

        let mut ref_hidden_f64 = Vec::with_capacity(n_rows * d_model);
        // Compare against FP32 dequantized reference + scalar FWHT-128 + scalar g128 dot
        for p in 0..n_rows {
            // Recompute exact normed+FWHT input in f32
            let mut h_row = vec![0.0f32; d_model];
            for c in 0..d_model {
                h_row[c] = pre_h[p * d_model + c] + delta[p * d_model + c];
            }
            let mut normed = vec![0.0f32; d_model];
            fused_rmsnorm(&h_row, &gamma, 1e-6, &mut normed);
            let mut blk_in = [0.0f64; 128];
            for c in 0..128 {
                blk_in[c] = f64::from(normed[c]);
            }
            geru_rt::requant::fwht_128_f64_in_place(&mut blk_in);
            let mut gate_f = vec![0.0f32; d_ffn];
            let mut up_f = vec![0.0f32; d_ffn];
            for r in 0..d_ffn {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..d_model {
                    sg += blk_in[c] * f64::from(f_gate[r * d_model + c]);
                    su += blk_in[c] * f64::from(f_up[r * d_model + c]);
                }
                gate_f[r] = sg as f32;
                up_f[r] = su as f32;
            }
            let mut act_f = vec![0.0f32; d_ffn];
            for g in 0..(d_ffn / 128) {
                let mut blk = [0.0f64; 128];
                for c in 0..128 {
                    let gv = gate_f[g * 128 + c];
                    let uv = up_f[g * 128 + c];
                    blk[c] = f64::from((gv / (1.0 + (-gv).exp())) * uv);
                }
                geru_rt::requant::fwht_128_f64_in_place(&mut blk);
                for c in 0..128 {
                    act_f[g * 128 + c] = blk[c] as f32;
                }
            }
            // Also verify against scalar g128 dot when token-major scratch is active
            if !scratch.g128_q_bytes.is_empty() && !scratch.active_is_pair {
                let k_groups = d_ffn / 128;
                let aux = w_down.aux_bytes();
                let u8_b = geru_rt::kernels::unified_vnni_u8_mode();
                let xp = &scratch.g128_q_bytes[p * d_ffn..(p + 1) * d_ffn];
                let dx = &scratch.g128_scales[p * k_groups..(p + 1) * k_groups];
                for t in 0..(d_model / 16) {
                    let tb = unsafe { w_down.tile_body_ptr(t) };
                    for sub_t in 0..4usize {
                        let r0 = t * 16 + sub_t * 4;
                        let tet = unsafe { tb.add(sub_t * 128) };
                        let sc = w_down.tile_row_scales_4(t, sub_t);
                        let rd = |row: usize| -> Vec<i16> {
                            (0..k_groups)
                                .map(|g| {
                                    let off = (row * k_groups + g) * 2;
                                    i16::from_le_bytes([aux[off], aux[off + 1]])
                                })
                                .collect()
                        };
                        let gs0 = rd(r0);
                        let gs1 = rd(r0 + 1);
                        let gs2 = rd(r0 + 2);
                        let gs3 = rd(r0 + 3);
                        let d_ref = unsafe {
                            vec_dot_unified_i8_g128_4r_1t_scalar(
                                tet, sc, &gs0, &gs1, &gs2, &gs3, xp, dx, k_groups, u8_b,
                            )
                        };
                        for r in 0..4usize {
                            let expected = h_row[r0 + r] + d_ref[r];
                            let got = out_actual[p * d_model + r0 + r];
                            assert!(
                                (got - expected).abs() <= 1e-4,
                                "swiglu+g128 scalar mismatch n_rows={n_rows} p={p} r={}: got={got} expected={expected}",
                                r0 + r
                            );
                        }
                    }
                }
            }
            for r in 0..d_model {
                let mut sd = 0.0f64;
                for c in 0..d_ffn {
                    sd += f64::from(act_f[c]) * f64::from(f_down[r * d_ffn + c]);
                }
                ref_hidden_f64.push(f64::from(h_row[r]) + sd);
            }
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&got, &exp) in out_actual.iter().zip(ref_hidden_f64.iter()) {
            let g = f64::from(got);
            dot += g * exp;
            na += g * g;
            nb += exp * exp;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(
            cos >= 0.9997,
            "swiglu+g128 cosine too low n_rows={n_rows}: cos={cos} < 0.9997"
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_unified_i8_seq_1_to_8_vnni512_no_scalar_fallback_parity() {
    use geru_rt::kernels::{
        fused_residual_add_rmsnorm_fwht128_quantize_unified_row,
        matmul_fused_swiglu_fwht128_unified_g128, matmul_unified_i8_g128_residual_accum,
        matmul_unified_i8_row_slices, unified_vnni_u8_mode,
        vec_dot_unified_i8_g128_4r_1t_scalar, vec_dot_unified_i8_row_4r_1t_scalar,
        UnifiedActScratch, UnifiedU8PairBlock,
    };

    // 1. `matmul_unified_i8_row_slices` across seq_len in 1..=8 (token-major and seq_len=8 pair)
    let in_dim = 256usize;
    let out_dim = 48usize;
    let n_blocks = in_dim / 32;
    let (w_row, f_row) = make_test_unified_weights(in_dim, out_dim, false, false);
    let bias: Vec<f32> = (0..out_dim).map(|r| ((r % 13) as f32 - 6.0) * 0.03).collect();

    for seq_len in 1..=8usize {
        let mut x_signed = vec![0u8; seq_len * in_dim];
        let mut x_u8 = vec![0u8; seq_len * in_dim];
        let mut x_scales = vec![0.0f32; seq_len];
        let mut x_f64 = vec![0.0f64; seq_len * in_dim];
        for p in 0..seq_len {
            let dx = 0.018 + 0.004 * (p as f32);
            x_scales[p] = dx;
            for k in 0..in_dim {
                let q = (((p * 41 + k * 23 + 9) % 247) as i32 - 123) as i8;
                x_signed[p * in_dim + k] = q as u8;
                x_u8[p * in_dim + k] = (q as u8) ^ 0x80;
                x_f64[p * in_dim + k] = f64::from(q) * f64::from(dx);
            }
        }

        let mut fp64_ref = vec![0.0f64; seq_len * out_dim];
        for p in 0..seq_len {
            for r in 0..out_dim {
                let mut acc = f64::from(bias[r]);
                for k in 0..in_dim {
                    acc += x_f64[p * in_dim + k] * f64::from(f_row[r * in_dim + k]);
                }
                fp64_ref[p * out_dim + r] = acc;
            }
        }

        for &u8_biased in &[false, true] {
            let x_q = if u8_biased { &x_u8 } else { &x_signed };
            let mut scalar_ref = vec![0.0f32; seq_len * out_dim];
            for t in 0..(out_dim / 16) {
                let tb = unsafe { w_row.tile_body_ptr(t) };
                for sub_t in 0..4usize {
                    let r0 = t * 16 + sub_t * 4;
                    let tet = unsafe { tb.add(sub_t * 128) };
                    let sc = w_row.tile_row_scales_4(t, sub_t);
                    let sm = w_row.row_sums_4(r0);
                    for p in 0..seq_len {
                        let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                        let d = unsafe {
                            vec_dot_unified_i8_row_4r_1t_scalar(
                                tet, sc, sm, xp, x_scales[p], n_blocks, u8_biased,
                            )
                        };
                        for r in 0..4usize {
                            scalar_ref[p * out_dim + r0 + r] = d[r] + bias[r0 + r];
                        }
                    }
                }
            }

            for &threads in &[1usize, 3] {
                let mut out = vec![0.0f32; seq_len * out_dim];
                matmul_unified_i8_row_slices(
                    &w_row,
                    seq_len,
                    seq_len,
                    None,
                    x_q,
                    &x_scales,
                    u8_biased,
                    &mut out,
                    Some(&bias),
                    false,
                    None,
                    threads,
                )
                .expect("matmul_unified_i8_row_slices");
                for i in 0..out.len() {
                    let diff_s = (out[i] - scalar_ref[i]).abs();
                    let diff_f = (f64::from(out[i]) - fp64_ref[i]).abs();
                    assert!(
                        diff_s <= 1e-4 && diff_f <= 2e-2,
                        "row_slices seq_len={seq_len} u8={u8_biased} threads={threads} idx={i}: got={} scalar={} fp64={} diff_s={diff_s} diff_f={diff_f}",
                        out[i], scalar_ref[i], fp64_ref[i]
                    );
                }
            }
        }

        if seq_len == 8 {
            let mut pairs = vec![UnifiedU8PairBlock::default(); (seq_len / 2) * n_blocks];
            for p in 0..seq_len {
                for b in 0..n_blocks {
                    let pair_idx = p / 2;
                    let half = (p % 2) * 32;
                    for e in 0..32usize {
                        pairs[pair_idx * n_blocks + b].u_pair[half + e] = x_u8[p * in_dim + b * 32 + e];
                    }
                }
            }
            let mut out_pair = vec![0.0f32; seq_len * out_dim];
            let mut out_tok = vec![0.0f32; seq_len * out_dim];
            matmul_unified_i8_row_slices(
                &w_row, seq_len, seq_len, Some(&pairs), &x_u8, &x_scales, true,
                &mut out_pair, Some(&bias), false, None, 2,
            )
            .expect("row_slices seq=8 pair");
            matmul_unified_i8_row_slices(
                &w_row, seq_len, seq_len, None, &x_u8, &x_scales, true,
                &mut out_tok, Some(&bias), false, None, 2,
            )
            .expect("row_slices seq=8 tok");
            for i in 0..out_pair.len() {
                assert!(
                    (out_pair[i] - out_tok[i]).abs() <= 1e-4,
                    "row_slices seq=8 pair vs tok mismatch idx={i}: pair={} tok={}",
                    out_pair[i], out_tok[i]
                );
            }
        }
    }

    // 2. `matmul_fused_swiglu_fwht128_unified_g128` + `matmul_unified_i8_g128_residual_accum`
    //    for every seq_len in 1..=8 against scalar and FP64 references.
    let d_model = 128usize;
    let d_ffn = 256usize;
    let k_groups = d_ffn / 128;
    let (w_gate, f_gate) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_up, f_up) = make_test_unified_weights(d_model, d_ffn, false, false);
    let (w_down, f_down) = make_test_unified_weights(d_ffn, d_model, true, false);
    let gamma: Vec<f32> = (0..d_model).map(|i| 0.85 + ((i % 9) as f32) * 0.04).collect();
    let eps = 1e-6f32;
    let u8_biased = unified_vnni_u8_mode();

    for seq_len in 1..=8usize {
        let pre_h: Vec<f32> = (0..seq_len * d_model)
            .map(|i| (((i * 23 + 7) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let delta: Vec<f32> = (0..seq_len * d_model)
            .map(|i| (((i * 19 + 11) % 53) as f32 - 26.0) * 0.025)
            .collect();

        let mut fp64_ref = Vec::with_capacity(seq_len * d_model);
        for p in 0..seq_len {
            let mut h_row = vec![0.0f64; d_model];
            for c in 0..d_model {
                h_row[c] = f64::from(pre_h[p * d_model + c]) + f64::from(delta[p * d_model + c]);
            }
            let ss: f64 = h_row.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0 / ((ss / d_model as f64) + f64::from(eps)).sqrt();
            let mut norm_blk = [0.0f64; 128];
            for c in 0..d_model {
                norm_blk[c] = h_row[c] * inv_rms * f64::from(gamma[c]);
            }
            geru_rt::requant::fwht_128_f64_in_place(&mut norm_blk);

            let mut act = vec![0.0f64; d_ffn];
            for r in 0..d_ffn {
                let mut gv = 0.0f64;
                let mut uv = 0.0f64;
                for c in 0..d_model {
                    gv += norm_blk[c] * f64::from(f_gate[r * d_model + c]);
                    uv += norm_blk[c] * f64::from(f_up[r * d_model + c]);
                }
                act[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for chunk in act.chunks_exact_mut(128) {
                let b: &mut [f64; 128] = chunk.try_into().unwrap();
                geru_rt::requant::fwht_128_f64_in_place(b);
            }
            for r in 0..d_model {
                let mut dv = 0.0f64;
                for c in 0..d_ffn {
                    dv += act[c] * f64::from(f_down[r * d_ffn + c]);
                }
                fp64_ref.push(h_row[r] + dv);
            }
        }

        for &threads in &[1usize, 2] {
            let mut hidden = pre_h.clone();
            let mut scratch = UnifiedActScratch::default();
            fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
                &mut hidden,
                &delta,
                &gamma,
                eps,
                true,
                &mut scratch,
                seq_len,
                d_model,
                threads,
            )
            .expect("fused_residual_add_rmsnorm_fwht128_quantize_unified_row");

            matmul_fused_swiglu_fwht128_unified_g128(
                &w_gate,
                &w_up,
                &mut scratch,
                seq_len,
                true,
                threads,
            )
            .expect("matmul_fused_swiglu_fwht128_unified_g128");

            let mut out_actual = hidden.clone();
            matmul_unified_i8_g128_residual_accum(
                &w_down,
                &scratch,
                seq_len,
                &mut out_actual,
                None,
                true,
                None,
                threads,
            )
            .expect("matmul_unified_i8_g128_residual_accum");

            if !scratch.active_g128_is_pair {
                let aux = w_down.aux_bytes();
                for p in 0..seq_len {
                    let xp = &scratch.g128_q_bytes[p * d_ffn..(p + 1) * d_ffn];
                    let dx = &scratch.g128_scales[p * k_groups..(p + 1) * k_groups];
                    for t in 0..(d_model / 16) {
                        let tb = unsafe { w_down.tile_body_ptr(t) };
                        for sub_t in 0..4usize {
                            let r0 = t * 16 + sub_t * 4;
                            let tet = unsafe { tb.add(sub_t * 128) };
                            let sc = w_down.tile_row_scales_4(t, sub_t);
                            let rd = |row: usize| -> Vec<i16> {
                                (0..k_groups)
                                    .map(|g| {
                                        let off = (row * k_groups + g) * 2;
                                        i16::from_le_bytes([aux[off], aux[off + 1]])
                                    })
                                    .collect()
                            };
                            let gs0 = rd(r0);
                            let gs1 = rd(r0 + 1);
                            let gs2 = rd(r0 + 2);
                            let gs3 = rd(r0 + 3);
                            let d_ref = unsafe {
                                vec_dot_unified_i8_g128_4r_1t_scalar(
                                    tet, sc, &gs0, &gs1, &gs2, &gs3, xp, dx, k_groups, u8_biased,
                                )
                            };
                            for r in 0..4usize {
                                let expected = hidden[p * d_model + r0 + r] + d_ref[r];
                                let got = out_actual[p * d_model + r0 + r];
                                assert!(
                                    (got - expected).abs() <= 1e-4,
                                    "g128 scalar mismatch seq_len={seq_len} threads={threads} p={p} r={}: got={got} expected={expected}",
                                    r0 + r
                                );
                            }
                        }
                    }
                }
            }

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&got, &exp) in out_actual.iter().zip(fp64_ref.iter()) {
                let g = f64::from(got);
                dot += g * exp;
                na += g * g;
                nb += exp * exp;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(
                cos >= 0.9997,
                "seq_len={seq_len} threads={threads} swiglu+g128 cosine={cos} < 0.9997"
            );
        }

        // Token-major direct g128 residual_accum check for seq_len in 1..=8 (including seq_len=8)
        let mut tok_scratch = UnifiedActScratch::default();
        tok_scratch.ensure_g128_tokens(seq_len, d_ffn);
        for p in 0..seq_len {
            for g in 0..k_groups {
                tok_scratch.g128_scales[p * k_groups + g] = 0.013 + 0.003 * (p as f32) + 0.001 * (g as f32);
                for k_in_g in 0..128usize {
                    let k = g * 128 + k_in_g;
                    let q = (((p * 31 + k * 17 + g * 5) % 243) as i32 - 121) as i8;
                    tok_scratch.g128_q_bytes[p * d_ffn + k] = if u8_biased { (q as u8) ^ 0x80 } else { q as u8 };
                }
            }
        }
        let mut out_tok = vec![0.0f32; seq_len * d_model];
        matmul_unified_i8_g128_residual_accum(
            &w_down,
            &tok_scratch,
            seq_len,
            &mut out_tok,
            None,
            false,
            None,
            2,
        )
        .expect("token-major g128 residual_accum");

        let aux = w_down.aux_bytes();
        for p in 0..seq_len {
            let xp = &tok_scratch.g128_q_bytes[p * d_ffn..(p + 1) * d_ffn];
            let dx = &tok_scratch.g128_scales[p * k_groups..(p + 1) * k_groups];
            for t in 0..(d_model / 16) {
                let tb = unsafe { w_down.tile_body_ptr(t) };
                for sub_t in 0..4usize {
                    let r0 = t * 16 + sub_t * 4;
                    let tet = unsafe { tb.add(sub_t * 128) };
                    let sc = w_down.tile_row_scales_4(t, sub_t);
                    let rd = |row: usize| -> Vec<i16> {
                        (0..k_groups)
                            .map(|g| {
                                let off = (row * k_groups + g) * 2;
                                i16::from_le_bytes([aux[off], aux[off + 1]])
                            })
                            .collect()
                    };
                    let gs0 = rd(r0);
                    let gs1 = rd(r0 + 1);
                    let gs2 = rd(r0 + 2);
                    let gs3 = rd(r0 + 3);
                    let d_ref = unsafe {
                        vec_dot_unified_i8_g128_4r_1t_scalar(
                            tet, sc, &gs0, &gs1, &gs2, &gs3, xp, dx, k_groups, u8_biased,
                        )
                    };
                    for r in 0..4usize {
                        assert!(
                            (out_tok[p * d_model + r0 + r] - d_ref[r]).abs() <= 1e-4,
                            "direct g128 tok mismatch seq_len={seq_len} p={p} r={}: got={} scalar={}",
                            r0 + r, out_tok[p * d_model + r0 + r], d_ref[r]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_matmul_unified_i8_from_f32_g128_simd_quant_parity() {
    use geru_rt::kernels::{
        matmul_unified_i8_from_f32, Rowq8TetradPanel, UnifiedActScratch, UnifiedAuxKind,
        UnifiedI8RowWeights,
    };
    use std::sync::Arc;

    let in_dim = 256usize;
    let out_dim = 32usize;
    let k_groups = in_dim / 128;
    let n_tiles = out_dim / 16;
    let n_blocks = in_dim / 32;
    let tile_stride = 64 + 16 * in_dim;

    let mut panel = vec![0u8; n_tiles * tile_stride];
    let mut aux = vec![0u8; out_dim * k_groups * 2];
    let mut w_q = vec![0i8; out_dim * in_dim];
    let mut w_scales = vec![0.0f32; out_dim];

    for t in 0..n_tiles {
        let tile = &mut panel[t * tile_stride..(t + 1) * tile_stride];
        for r_in_tile in 0..16usize {
            let row = t * 16 + r_in_tile;
            let dw = 0.012f32 + ((row % 11) as f32) * 0.0025;
            w_scales[row] = dw;
            tile[r_in_tile * 4..(r_in_tile + 1) * 4].copy_from_slice(&dw.to_le_bytes());
            let mut g_sums = vec![0i16; k_groups];
            for b in 0..n_blocks {
                let dst = &mut tile
                    [64 + b * 512 + r_in_tile * 32..64 + b * 512 + (r_in_tile + 1) * 32];
                for e in 0..32usize {
                    let v = ((row * 37 + b * 19 + e * 11) % 253) as i32 - 126;
                    let q = v as i8;
                    dst[e] = q as u8;
                    w_q[row * in_dim + b * 32 + e] = q;
                    g_sums[b / 4] += q as i16;
                }
            }
            for g in 0..k_groups {
                let off = (row * k_groups + g) * 2;
                aux[off..off + 2].copy_from_slice(&g_sums[g].to_le_bytes());
            }
        }
    }

    let w = UnifiedI8RowWeights {
        in_dim,
        out_dim,
        aux_kind: UnifiedAuxKind::Group128I16,
        panel: Rowq8TetradPanel::Ram(Arc::new(panel)),
        aux: Rowq8TetradPanel::Ram(Arc::new(aux)),
    };

    let bias: Vec<f32> = (0..out_dim).map(|o| ((o as f32) - 15.5) * 0.05).collect();

    let ref_matmul = |x: &[f32], n_rows: usize, bias_opt: Option<&[f32]>| -> Vec<f32> {
        let mut out = vec![0.0f32; n_rows * out_dim];
        for r in 0..n_rows {
            let mut x_q_row = vec![0i8; in_dim];
            let mut dx_groups = vec![0.0f64; k_groups];
            for g in 0..k_groups {
                let grp = &x[r * in_dim + g * 128..r * in_dim + (g + 1) * 128];
                let mut amax = 0.0f64;
                for &v in grp {
                    amax = amax.max(f64::from(v).abs());
                }
                if amax > 0.0 && amax.is_finite() {
                    let dx = amax / 127.0f64;
                    let inv_dx = 127.0f64 / amax;
                    dx_groups[g] = dx;
                    for j in 0..128 {
                        let q = (f64::from(grp[j]) * inv_dx).round_ties_even().clamp(-127.0, 127.0) as i8;
                        x_q_row[g * 128 + j] = q;
                    }
                }
            }
            for o in 0..out_dim {
                let mut acc = 0.0f64;
                let dw = f64::from(w_scales[o]);
                for g in 0..k_groups {
                    let mut isum = 0i32;
                    for j in 0..128 {
                        isum += (w_q[o * in_dim + g * 128 + j] as i32) * (x_q_row[g * 128 + j] as i32);
                    }
                    acc += (isum as f64) * dw * dx_groups[g];
                }
                if let Some(b) = bias_opt {
                    acc += f64::from(b[o]);
                }
                out[r * out_dim + o] = acc as f32;
            }
        }
        out
    };

    for &n_rows in &[1usize, 2, 7, 8, 9, 17] {
        let mut x = vec![0.0f32; n_rows * in_dim];
        for r in 0..n_rows {
            if r == 0 && n_rows > 1 {
                // Zero row
                continue;
            }
            let row_scale = if r == n_rows - 1 && n_rows >= 3 {
                1e-4f32
            } else if r == 1 {
                1e3f32
            } else {
                1.0f32
            };
            for g in 0..k_groups {
                let grp_scale = if g == 0 { row_scale } else { row_scale * 0.25 };
                for j in 0..128 {
                    let raw = (((r * 53 + g * 29 + j * 17) % 199) as f32 - 99.0) * 0.0137;
                    x[r * in_dim + g * 128 + j] = raw * grp_scale;
                }
            }
        }
        // Also ensure n_rows == 1 exercises non-zero + zero group mix
        if n_rows == 1 {
            for j in 0..128 {
                let raw = (((j * 23 + 7) % 197) as f32 - 98.0) * 0.0173;
                x[j] = raw;
            }
        }

        let expected_write = ref_matmul(&x, n_rows, Some(&bias));
        let mut out_1t = vec![123.0f32; n_rows * out_dim];
        let mut out_4t = vec![-456.0f32; n_rows * out_dim];
        let mut scratch_1t = UnifiedActScratch::default();
        let mut scratch_4t = UnifiedActScratch::default();

        matmul_unified_i8_from_f32(
            &w,
            &x,
            n_rows,
            &mut scratch_1t,
            &mut out_1t,
            Some(&bias),
            false,
            None,
            1,
        )
        .expect("1t g128 write matmul");
        matmul_unified_i8_from_f32(
            &w,
            &x,
            n_rows,
            &mut scratch_4t,
            &mut out_4t,
            Some(&bias),
            false,
            None,
            4,
        )
        .expect("4t g128 write matmul");

        for i in 0..n_rows * out_dim {
            let r = i / out_dim;
            let row_mag = expected_write[r * out_dim..(r + 1) * out_dim]
                .iter()
                .fold(1.0f32, |acc, v| acc.max(v.abs()));
            let diff_1_4 = (out_1t[i] - out_4t[i]).abs();
            assert!(
                diff_1_4 <= 1e-5 * row_mag,
                "1t vs 4t mismatch n_rows={n_rows} idx={i}: 1t={} 4t={}",
                out_1t[i],
                out_4t[i]
            );
            let diff_ref = (out_1t[i] - expected_write[i]).abs();
            assert!(
                diff_ref <= 5e-3 * row_mag,
                "ref mismatch n_rows={n_rows} idx={i}: got={} ref={} row_mag={row_mag}",
                out_1t[i],
                expected_write[i]
            );
        }

        // Scatter/accumulate mode (`accumulate = true`, `dst_row_map = Some(...)`)
        let total_dst_rows = n_rows * 2 + 1;
        let dst_map: Vec<usize> = (0..n_rows).map(|r| r * 2 + 1).collect();
        let init_dst: Vec<f32> = (0..total_dst_rows * out_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.25)
            .collect();
        let mut acc_1t = init_dst.clone();
        let mut acc_4t = init_dst.clone();

        matmul_unified_i8_from_f32(
            &w,
            &x,
            n_rows,
            &mut scratch_1t,
            &mut acc_1t,
            None,
            true,
            Some(&dst_map),
            1,
        )
        .expect("1t g128 scatter accum matmul");
        matmul_unified_i8_from_f32(
            &w,
            &x,
            n_rows,
            &mut scratch_4t,
            &mut acc_4t,
            None,
            true,
            Some(&dst_map),
            4,
        )
        .expect("4t g128 scatter accum matmul");

        let expected_no_bias = ref_matmul(&x, n_rows, None);
        for dst_r in 0..total_dst_rows {
            if let Some(src_r) = dst_map.iter().position(|&m| m == dst_r) {
                let row_mag = expected_no_bias[src_r * out_dim..(src_r + 1) * out_dim]
                    .iter()
                    .fold(1.0f32, |acc, v| acc.max(v.abs()));
                for o in 0..out_dim {
                    let idx = dst_r * out_dim + o;
                    let exp = init_dst[idx] + expected_no_bias[src_r * out_dim + o];
                    assert!(
                        (acc_1t[idx] - acc_4t[idx]).abs() <= 1e-5 * row_mag,
                        "scatter 1t vs 4t mismatch n_rows={n_rows} dst_r={dst_r} o={o}"
                    );
                    assert!(
                        (acc_1t[idx] - exp).abs() <= 5e-3 * row_mag,
                        "scatter ref mismatch n_rows={n_rows} dst_r={dst_r} o={o}: got={} exp={}",
                        acc_1t[idx],
                        exp
                    );
                }
            } else {
                for o in 0..out_dim {
                    let idx = dst_r * out_dim + o;
                    assert_eq!(acc_1t[idx], init_dst[idx]);
                    assert_eq!(acc_4t[idx], init_dst[idx]);
                }
            }
        }
    }

    // Extreme subnormal / huge fallback parity (triggers `!inv_dx.is_finite()` f64 fallback)
    let n_extreme = 9usize;
    let mut x_ext = vec![0.0f32; n_extreme * in_dim];
    for j in 0..in_dim {
        x_ext[j] = if j % 2 == 0 { 1e-40f32 } else { -0.5e-40f32 };
        x_ext[in_dim + j] = if j % 3 == 0 { 1e35f32 } else { -0.25e35f32 };
    }
    let exp_ext = ref_matmul(&x_ext, n_extreme, None);
    let mut out_ext_1t = vec![0.0f32; n_extreme * out_dim];
    let mut out_ext_4t = vec![0.0f32; n_extreme * out_dim];
    let mut sc1 = UnifiedActScratch::default();
    let mut sc4 = UnifiedActScratch::default();
    matmul_unified_i8_from_f32(&w, &x_ext, n_extreme, &mut sc1, &mut out_ext_1t, None, false, None, 1)
        .expect("extreme 1t");
    matmul_unified_i8_from_f32(&w, &x_ext, n_extreme, &mut sc4, &mut out_ext_4t, None, false, None, 4)
        .expect("extreme 4t");
    for i in 0..n_extreme * out_dim {
        assert_eq!(out_ext_1t[i], out_ext_4t[i], "extreme 1t vs 4t mismatch at {i}");
        let r = i / out_dim;
        let row_mag = exp_ext[r * out_dim..(r + 1) * out_dim]
            .iter()
            .fold(1e-35f32, |acc, v| acc.max(v.abs()));
        assert!(
            (out_ext_1t[i] - exp_ext[i]).abs() <= 1e-3 * row_mag,
            "extreme ref mismatch idx={i}: got={} exp={}",
            out_ext_1t[i],
            exp_ext[i]
        );
    }
}

#[test]
fn test_in_place_gelu_f32_simd_and_parallel_parity() {
    use geru_rt::kernels::{
        gelu_exact_f32, gelu_glu_tanh_exact, in_place_gelu_f32, in_place_gelu_f32_parallel,
    };

    let make_inputs = |n: usize| -> Vec<f32> {
        let mut xs = Vec::with_capacity(n);
        for i in 0..n {
            let v = match i {
                0 => 0.0f32,
                1 => -0.0f32,
                2 => -50.0f32,
                3 => 50.0f32,
                _ => {
                    let t = ((i * 73 + 19) % 1001) as f32 / 1000.0f32;
                    -50.0f32 + 100.0f32 * t
                }
            };
            xs.push(v);
        }
        xs
    };

    for &tanh_approx in &[true, false] {
        for len in 0..=35usize {
            let input = make_inputs(len);
            let mut got = input.clone();
            in_place_gelu_f32(&mut got, tanh_approx);
            let mut max_abs = 0.0f32;
            for (idx, (&x, &y)) in input.iter().zip(got.iter()).enumerate() {
                assert!(y.is_finite(), "non-finite output at len={len} idx={idx} x={x} y={y}");
                let exp = if tanh_approx {
                    gelu_glu_tanh_exact(x)
                } else {
                    gelu_exact_f32(x)
                };
                let err = (y - exp).abs();
                if err > max_abs {
                    max_abs = err;
                }
            }
            assert!(
                max_abs < 5e-6,
                "in_place_gelu_f32 parity failed len={len} tanh_approx={tanh_approx}: max_abs={max_abs}"
            );
        }

        let len = 40_000usize;
        let input = make_inputs(len);
        let mut got_1t = input.clone();
        let mut got_4t = input.clone();
        in_place_gelu_f32_parallel(&mut got_1t, tanh_approx, 1).expect("1t parallel gelu");
        in_place_gelu_f32_parallel(&mut got_4t, tanh_approx, 4).expect("4t parallel gelu");

        let mut max_abs = 0.0f32;
        for (idx, ((&x, &y1), &y4)) in input.iter().zip(got_1t.iter()).zip(got_4t.iter()).enumerate() {
            assert!(y1.is_finite() && y4.is_finite(), "non-finite at idx={idx}");
            assert_eq!(y1.to_bits(), y4.to_bits(), "1t vs 4t mismatch at idx={idx} tanh={tanh_approx}");
            let exp = if tanh_approx {
                gelu_glu_tanh_exact(x)
            } else {
                gelu_exact_f32(x)
            };
            let err = (y1 - exp).abs();
            if err > max_abs {
                max_abs = err;
            }
        }
        assert!(
            max_abs < 5e-6,
            "in_place_gelu_f32_parallel parity failed tanh_approx={tanh_approx}: max_abs={max_abs}"
        );
    }
}







