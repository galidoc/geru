// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unit tests for multi-head grouped-query attention and RoPE kernels.

use super::*;
#[cfg(target_arch = "x86_64")]
use super::dot_simd::{vec_dot_f32_2q_1k_avx512bf16, vec_dot_f32_4q_1k_avx512bf16, vec_dot_f32_8q_1k_avx512bf16};

#[test]
fn test_kv_layout_offsets() {
    let n_kv_heads = 4;
    let head_dim = 64;
    let max_seq_len = 128;

    let token_major = KvLayout::TokenMajor;
    let head_major = KvLayout::HeadMajor { max_seq_len };

    for kv_h in 0..n_kv_heads {
        for p in 0..10 {
            let off_tm = token_major.offset(p, kv_h, n_kv_heads, head_dim);
            let off_hm = head_major.offset(p, kv_h, n_kv_heads, head_dim);

            assert_eq!(off_tm, (p * n_kv_heads + kv_h) * head_dim);
            assert_eq!(off_hm, (kv_h * max_seq_len + p) * head_dim);
        }
    }
}

#[test]
fn test_kv_transpose_roundtrip() {
    let seq_len = 16;
    let n_kv_heads = 4;
    let head_dim = 32;
    let max_seq_len = 32;

    let total_tm = seq_len * n_kv_heads * head_dim;
    let total_hm = n_kv_heads * max_seq_len * head_dim;

    let mut src_tm = vec![0.0f32; total_tm];
    for i in 0..total_tm {
        src_tm[i] = (i as f32) * 0.01;
    }

    let mut dst_hm = vec![0.0f32; total_hm];
    transpose_token_major_to_head_major(
        &src_tm,
        &mut dst_hm,
        seq_len,
        n_kv_heads,
        head_dim,
        max_seq_len,
    );

    // Verify values at expected positions
    for kv_h in 0..n_kv_heads {
        for p in 0..seq_len {
            let hm_off = (kv_h * max_seq_len + p) * head_dim;
            let tm_off = (p * n_kv_heads + kv_h) * head_dim;
            assert_eq!(&dst_hm[hm_off..hm_off + head_dim], &src_tm[tm_off..tm_off + head_dim]);
        }
    }

    let mut recovered_tm = vec![0.0f32; total_tm];
    transpose_head_major_to_token_major(
        &dst_hm,
        &mut recovered_tm,
        seq_len,
        n_kv_heads,
        head_dim,
        max_seq_len,
    );

    assert_eq!(src_tm, recovered_tm);
}

#[test]
fn test_apply_post_attn_residual_and_ffn_norm() {
    let d_model = 64;
    let mut hidden = vec![1.0f32; d_model];
    let attn_proj = vec![0.5f32; d_model];
    let mut normed = vec![0.0f32; d_model];
    let attn_post_norm = vec![1.0f32; d_model];
    let ffn_norm = vec![1.0f32; d_model];
    let eps = 1e-6;

    // Gemma3 dual sandwich path (non-empty attn_post_norm)
    apply_post_attn_residual_and_ffn_norm(
        &mut hidden,
        &attn_proj,
        &mut normed,
        &attn_post_norm,
        &ffn_norm,
        eps,
        d_model,
        1,
    ).unwrap();

    assert!(normed.iter().all(|x| x.is_finite()));
    assert!(hidden.iter().all(|x| x.is_finite()));

    // Standard path (empty attn_post_norm)
    let mut hidden2 = vec![1.0f32; d_model];
    apply_post_attn_residual_and_ffn_norm(
        &mut hidden2,
        &attn_proj,
        &mut normed,
        &[],
        &ffn_norm,
        eps,
        d_model,
        1,
    ).unwrap();

    assert!(normed.iter().all(|x| x.is_finite()));
    assert!(hidden2.iter().all(|x| x.is_finite()));
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_gqa_avx512_br8_parity() {
    let _lock = ENV_LOCK.lock().unwrap();
    let seq_len = 4;
    let kv_len = 16;
    let n_heads = 16;
    let n_kv_heads = 2; // GQA ratio = 8, exercising actual_br = 8
    let head_dim = 64;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    // Deterministic pseudo-random initialization
    let mut q = vec![0.0f32; seq_len * q_dim];
    for (i, val) in q.iter_mut().enumerate() {
        *val = ((i * 17 + 3) % 100) as f32 / 100.0 - 0.5;
    }

    let mut k = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in k.iter_mut().enumerate() {
        *val = ((i * 23 + 7) % 100) as f32 / 100.0 - 0.5;
    }

    let mut v = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in v.iter_mut().enumerate() {
        *val = ((i * 31 + 11) % 100) as f32 / 100.0 - 0.5;
    }

    let mut out_tiled = vec![0.0f32; seq_len * q_dim];
    let mut out_ref = vec![0.0f32; seq_len * q_dim];

    // 1. Run tiled Flash-Attention path (record_last_layer_weights = false)
    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_tiled,
        false,
        1,
    ).unwrap();

    // 2. Run 3-pass exact reference path (record_last_layer_weights = true)
    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_ref,
        true,
        1,
    ).unwrap();

    let cos = cosine_similarity(&out_tiled, &out_ref);
    let delta = (1.0 - cos).abs();
    assert!(delta < 1e-6, "Parity check failed: delta = {}, cos = {}", delta, cos);
}

#[test]
fn test_head_major_vs_token_major_parity() {
    let _lock = ENV_LOCK.lock().unwrap();
    let seq_len = 4;
    let kv_len = 16;
    let max_seq_len = 32;
    let n_heads = 16;
    let n_kv_heads = 2; // GQA ratio = 8
    let head_dim = 64;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q = vec![0.0f32; seq_len * q_dim];
    for (i, val) in q.iter_mut().enumerate() {
        *val = ((i * 13 + 5) % 100) as f32 / 100.0 - 0.5;
    }

    let mut k_tm = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in k_tm.iter_mut().enumerate() {
        *val = ((i * 19 + 7) % 100) as f32 / 100.0 - 0.5;
    }

    let mut v_tm = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in v_tm.iter_mut().enumerate() {
        *val = ((i * 29 + 11) % 100) as f32 / 100.0 - 0.5;
    }

    // Transpose to head-major
    let mut k_hm = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
    let mut v_hm = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
    transpose_token_major_to_head_major(&k_tm, &mut k_hm, kv_len, n_kv_heads, head_dim, max_seq_len);
    transpose_token_major_to_head_major(&v_tm, &mut v_hm, kv_len, n_kv_heads, head_dim, max_seq_len);

    let mut out_tm = vec![0.0f32; seq_len * q_dim];
    let mut out_hm = vec![0.0f32; seq_len * q_dim];

    execute_gqa_attention_with_positions_layout(
        &q,
        &k_tm,
        &v_tm,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_tm,
        false,
        1,
        KvLayout::TokenMajor,
    ).unwrap();

    execute_gqa_attention_with_positions_layout(
        &q,
        &k_hm,
        &v_hm,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_hm,
        false,
        1,
        KvLayout::HeadMajor { max_seq_len },
    ).unwrap();

    let cos = cosine_similarity(&out_tm, &out_hm);
    let delta = (1.0 - cos).abs();
    assert!(delta < 1e-6, "HeadMajor vs TokenMajor parity failed: delta = {}, cos = {}", delta, cos);
}

#[test]
fn test_tier_b_bf16_attention_parity() {
    let _lock = ENV_LOCK.lock().unwrap();
    if !crate::kernels::has_avx512bf16() {
        eprintln!("[SKIP] AVX-512 BF16 not supported on this host CPU");
        return;
    }

    for &head_dim in &[64, 128] {
        let seq_len = 4;
        let kv_len = 16;
        let n_heads = 16;
        let n_kv_heads = 2; // GQA ratio = 8, exercising actual_br = 8

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut q = vec![0.0f32; seq_len * q_dim];
        for (i, val) in q.iter_mut().enumerate() {
            *val = ((i * 17 + 3) % 100) as f32 / 100.0 - 0.5;
        }

        let mut k = vec![0.0f32; kv_len * kv_dim];
        for (i, val) in k.iter_mut().enumerate() {
            *val = ((i * 23 + 7) % 100) as f32 / 100.0 - 0.5;
        }

        let mut v = vec![0.0f32; kv_len * kv_dim];
        for (i, val) in v.iter_mut().enumerate() {
            *val = ((i * 31 + 11) % 100) as f32 / 100.0 - 0.5;
        }

        let mut out_bf16 = vec![0.0f32; seq_len * q_dim];
        let mut out_ref = vec![0.0f32; seq_len * q_dim];

        execute_gqa_attention_with_positions(
            &q,
            &k,
            &v,
            seq_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &AttentionMask::Causal,
            None,
            &mut out_ref,
            true,
            1,
        ).unwrap();

        std::env::set_var("GERU_BF16_ATTN", "1");
        execute_gqa_attention_with_positions(
            &q,
            &k,
            &v,
            seq_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &AttentionMask::Causal,
            None,
            &mut out_bf16,
            false,
            1,
        ).unwrap();
        std::env::remove_var("GERU_BF16_ATTN");

        let cos = cosine_similarity(&out_bf16, &out_ref);
        println!("[BF16-ATTN] head_dim={} cosine parity: {:.6}", head_dim, cos);

        assert!(
            cos >= 0.9940,
            "Tier-B BF16 attention hard floor violation: cos = {:.6} (required >= 0.9940)",
            cos
        );
        assert!(
            cos >= 0.9970,
            "Tier-B BF16 attention target requirement violation: cos = {:.6} (target >= 0.9970)",
            cos
        );
    }
}

#[test]
fn test_tier_b_bf16_4q_attention_parity() {
    let _lock = ENV_LOCK.lock().unwrap();
    if !crate::kernels::has_avx512bf16() {
        eprintln!("[SKIP] AVX-512 BF16 not supported on this host CPU");
        return;
    }

    let head_dim = 128;
    let seq_len = 4;
    let kv_len = 16;
    let n_heads = 8;
    let n_kv_heads = 2; // GQA ratio = 4, exercising actual_br = 4

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q = vec![0.0f32; seq_len * q_dim];
    for (i, val) in q.iter_mut().enumerate() {
        *val = ((i * 13 + 5) % 100) as f32 / 100.0 - 0.5;
    }

    let mut k = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in k.iter_mut().enumerate() {
        *val = ((i * 19 + 7) % 100) as f32 / 100.0 - 0.5;
    }

    let mut v = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in v.iter_mut().enumerate() {
        *val = ((i * 29 + 11) % 100) as f32 / 100.0 - 0.5;
    }

    let mut out_bf16 = vec![0.0f32; seq_len * q_dim];
    let mut out_ref = vec![0.0f32; seq_len * q_dim];

    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_ref,
        true,
        1,
    ).unwrap();

    std::env::set_var("GERU_BF16_ATTN", "1");
    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_bf16,
        false,
        1,
    ).unwrap();
    std::env::remove_var("GERU_BF16_ATTN");

    let cos = cosine_similarity(&out_bf16, &out_ref);
    println!("[BF16-ATTN-4Q] cosine parity: {:.6}", cos);
    assert!(cos >= 0.9970, "Tier-B BF16 4Q attention target violated: cos = {:.6}", cos);
}

#[test]
fn test_vec_dot_bf16_direct_accuracy() {
    let _lock = ENV_LOCK.lock().unwrap();
    if !crate::kernels::has_avx512bf16() {
        eprintln!("[SKIP] AVX-512 BF16 not supported on this host CPU");
        return;
    }

    let head_dim = 128;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut q_bufs = vec![vec![0.0f32; head_dim]; 8];
    for (qi, q_buf) in q_bufs.iter_mut().enumerate() {
        for (i, val) in q_buf.iter_mut().enumerate() {
            *val = (((i * 17 + qi * 13 + 5) % 100) as f32 / 50.0) - 1.0;
        }
    }
    let q_ptrs: [*const f32; 8] = [
        q_bufs[0].as_ptr(), q_bufs[1].as_ptr(), q_bufs[2].as_ptr(), q_bufs[3].as_ptr(),
        q_bufs[4].as_ptr(), q_bufs[5].as_ptr(), q_bufs[6].as_ptr(), q_bufs[7].as_ptr(),
    ];

    let mut k = vec![0.0f32; head_dim];
    for (i, val) in k.iter_mut().enumerate() {
        *val = (((i * 23 + 7) % 100) as f32 / 50.0) - 1.0;
    }

    let bf16_dots_8 = unsafe {
        vec_dot_f32_8q_1k_avx512bf16(q_ptrs, k.as_ptr(), head_dim, scale)
    };

    let bf16_dots_4 = unsafe {
        vec_dot_f32_4q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k.as_ptr(), head_dim, scale)
    };

    let bf16_dots_2 = unsafe {
        vec_dot_f32_2q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], k.as_ptr(), head_dim, scale)
    };

    for qi in 0..8 {
        let ref_dot: f32 = q_bufs[qi].iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
        let bf16_dot = bf16_dots_8[qi];
        let rel_diff = (bf16_dot - ref_dot).abs() / ref_dot.abs().max(0.1);
        println!("[BF16-DOT-8Q] q{} ref={:.6} bf16={:.6} rel_diff={:.4}", qi, ref_dot, bf16_dot, rel_diff);
        assert!(rel_diff < 0.02, "BF16 dot product rel_diff exceeds tolerance: {}", rel_diff);

        if qi < 4 {
            let diff_4 = (bf16_dots_4[qi] - bf16_dots_8[qi]).abs();
            assert!(diff_4 < 1e-6, "4Q and 8Q BF16 dot product results must match: diff={}", diff_4);
        }
        if qi < 2 {
            let diff_2 = (bf16_dots_2[qi] - bf16_dots_8[qi]).abs();
            assert!(diff_2 < 1e-6, "2Q and 8Q BF16 dot product results must match: diff={}", diff_2);
        }
    }
}

#[test]
fn test_tier_b_bf16_2q_attention_parity() {
    let _lock = ENV_LOCK.lock().unwrap();
    if !crate::kernels::has_avx512bf16() {
        eprintln!("[SKIP] AVX-512 BF16 not supported on this host CPU");
        return;
    }

    let head_dim = 128;
    let seq_len = 4;
    let kv_len = 16;
    let n_heads = 4;
    let n_kv_heads = 2; // GQA ratio = 2, exercising actual_br = 2 (Harrier geometry)

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q = vec![0.0f32; seq_len * q_dim];
    for (i, val) in q.iter_mut().enumerate() {
        *val = ((i * 13 + 5) % 100) as f32 / 100.0 - 0.5;
    }

    let mut k = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in k.iter_mut().enumerate() {
        *val = ((i * 19 + 7) % 100) as f32 / 100.0 - 0.5;
    }

    let mut v = vec![0.0f32; kv_len * kv_dim];
    for (i, val) in v.iter_mut().enumerate() {
        *val = ((i * 29 + 11) % 100) as f32 / 100.0 - 0.5;
    }

    let mut out_bf16 = vec![0.0f32; seq_len * q_dim];
    let mut out_ref = vec![0.0f32; seq_len * q_dim];

    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_ref,
        true,
        1,
    ).unwrap();

    std::env::set_var("GERU_BF16_ATTN", "1");
    execute_gqa_attention_with_positions(
        &q,
        &k,
        &v,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        None,
        &mut out_bf16,
        false,
        1,
    ).unwrap();
    std::env::remove_var("GERU_BF16_ATTN");

    let cos = cosine_similarity(&out_bf16, &out_ref);
    println!("[BF16-ATTN-2Q] cosine parity: {:.6}", cos);
    assert!(cos >= 0.9970, "Tier-B BF16 2Q attention target violated: cos = {:.6}", cos);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_hm_f32_hd128_attention_and_rope_parity() {
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma()) {
        return;
    }

    let head_dim = 128usize;
    let eps = 1e-6f32;
    let rope = RopeTable::new(128, head_dim, DEFAULT_ROPE_THETA);

    let mut q_gamma = vec![0.0f32; head_dim];
    let mut k_gamma = vec![0.0f32; head_dim];
    for i in 0..head_dim {
        q_gamma[i] = 0.75 + 0.5 * ((i as f32) * 0.07).sin();
        k_gamma[i] = 0.85 + 0.4 * ((i as f32) * 0.11).cos();
    }

    // 1. Sweep boundary sequence lengths across Causal/Bidirectional and GQA ratios 1, 2, 4
    let lengths = [1usize, 2, 3, 4, 7, 17, 31, 32, 33, 64, 65];
    let gqa_ratios = [1usize, 2, 4];

    for &ratio in &gqa_ratios {
        let n_kv_heads = 2usize;
        let n_heads = n_kv_heads * ratio;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        for &seq_len in &lengths {
            let mut q_init = vec![0.0f32; seq_len * q_dim];
            let mut k_init = vec![0.0f32; seq_len * kv_dim];
            let mut v_init = vec![0.0f32; seq_len * kv_dim];
            for (i, v) in q_init.iter_mut().enumerate() {
                *v = (((i * 17 + 3) % 97) as f32 / 97.0) - 0.5;
            }
            for (i, v) in k_init.iter_mut().enumerate() {
                *v = (((i * 23 + 7) % 89) as f32 / 89.0) - 0.5;
            }
            for (i, v) in v_init.iter_mut().enumerate() {
                *v = (((i * 31 + 11) % 83) as f32 / 83.0) - 0.5;
            }

            let masks = [AttentionMask::Causal, AttentionMask::Bidirectional];
            for mask in &masks {
                let mut q_ref = q_init.clone();
                let mut k_ref = k_init.clone();
                rope.apply_qk_norm_and_rope_batch(
                    &mut q_ref,
                    &mut k_ref,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    Some(&q_gamma),
                    Some(&k_gamma),
                    eps,
                    1,
                )
                .unwrap();
                let mut out_ref = vec![0.0f32; seq_len * q_dim];
                execute_gqa_attention_with_positions(
                    &q_ref,
                    &k_ref,
                    &v_init,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    mask,
                    None,
                    &mut out_ref,
                    true,
                    1,
                )
                .unwrap();

                let mut q_hm = q_init.clone();
                let hm_half = kv_hm_stride_toks(seq_len) * kv_dim;
                let mut k_hm = vec![0.0f32; hm_half];
                let mut v_hm = vec![0.0f32; hm_half];
                rope.prepare_q_rope_and_pack_kv_head_major_f32(
                    &mut q_hm,
                    &k_init,
                    &v_init,
                    &mut k_hm,
                    &mut v_hm,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    Some(&q_gamma),
                    Some(&k_gamma),
                    eps,
                    0,
                    2,
                )
                .unwrap();

                let mut out_hm = vec![0.0f32; seq_len * q_dim];
                execute_gqa_attention_head_major_f32_hd128(
                    &q_hm,
                    &k_hm,
                    &v_hm,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    mask,
                    None,
                    &mut out_hm,
                    2,
                )
                .unwrap();

                let max_delta = out_hm
                    .iter()
                    .zip(out_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_delta <= 1e-5,
                    "HM-F32 parity failed (ratio={}, seq_len={}, mask={:?}): max_delta={}",
                    ratio,
                    seq_len,
                    mask,
                    max_delta
                );
            }
        }
    }

    // 2. Test custom q_positions + sliced Q path (seq_len < kv_len and multi-token q_positions)
    for &ratio in &[1usize, 2, 4] {
        let n_kv_heads = 2usize;
        let n_heads = n_kv_heads * ratio;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let kv_len = 65usize;

        let mut k_init = vec![0.0f32; kv_len * kv_dim];
        let mut v_init = vec![0.0f32; kv_len * kv_dim];
        for (i, v) in k_init.iter_mut().enumerate() {
            *v = (((i * 29 + 5) % 97) as f32 / 97.0) - 0.5;
        }
        for (i, v) in v_init.iter_mut().enumerate() {
            *v = (((i * 37 + 9) % 89) as f32 / 89.0) - 0.5;
        }

        // Case A: sliced 1-token query at position 64
        {
            let q_pos = [64usize];
            let mut q_init = vec![0.0f32; q_dim];
            for (i, v) in q_init.iter_mut().enumerate() {
                *v = (((i * 13 + 1) % 83) as f32 / 83.0) - 0.5;
            }

            let mut q_ref = q_init.clone();
            let mut k_ref = k_init.clone();
            rope.apply_k_norm_and_rope_batch(&mut k_ref, kv_len, n_kv_heads, head_dim, Some(&k_gamma), eps, 1)
                .unwrap();
            for h in 0..n_heads {
                let q_head = &mut q_ref[h * head_dim..(h + 1) * head_dim];
                crate::kernels::in_place_rms_norm(q_head, &q_gamma, eps);
                rope.apply_rope(q_head, q_pos[0], head_dim);
            }
            let mut out_ref = vec![0.0f32; q_dim];
            execute_gqa_attention_with_positions(
                &q_ref,
                &k_ref,
                &v_init,
                1,
                kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                &AttentionMask::Causal,
                Some(&q_pos),
                &mut out_ref,
                true,
                1,
            )
            .unwrap();

            let mut q_hm = q_init;
            let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
            let mut k_hm = vec![0.0f32; hm_half];
            let mut v_hm = vec![0.0f32; hm_half];
            rope.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
                &mut q_hm,
                &q_pos,
                &k_init,
                &v_init,
                &mut k_hm,
                &mut v_hm,
                kv_len,
                n_heads,
                n_kv_heads,
                Some(&q_gamma),
                Some(&k_gamma),
                eps,
                2,
            )
            .unwrap();

            let mut out_hm = vec![0.0f32; q_dim];
            execute_gqa_attention_head_major_f32_hd128(
                &q_hm,
                &k_hm,
                &v_hm,
                1,
                kv_len,
                n_heads,
                n_kv_heads,
                &AttentionMask::Causal,
                Some(&q_pos),
                &mut out_hm,
                2,
            )
            .unwrap();

            let max_delta = out_hm
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_delta <= 1e-5,
                "HM-F32 sliced q_pos parity failed (ratio={}): max_delta={}",
                ratio,
                max_delta
            );
        }

        // Case B: multi-token custom q_positions (including non-contiguous positions, no norm gamma)
        {
            let q_pos = [0usize, 15, 31, 32, 64];
            let seq_len = q_pos.len();
            let mut q_init = vec![0.0f32; seq_len * q_dim];
            for (i, v) in q_init.iter_mut().enumerate() {
                *v = (((i * 19 + 3) % 79) as f32 / 79.0) - 0.5;
            }

            let mut q_ref = q_init.clone();
            let mut k_ref = k_init.clone();
            rope.apply_k_norm_and_rope_batch(&mut k_ref, kv_len, n_kv_heads, head_dim, None, eps, 1)
                .unwrap();
            for (m, &pos) in q_pos.iter().enumerate() {
                for h in 0..n_heads {
                    let q_head = &mut q_ref[m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
                    rope.apply_rope(q_head, pos, head_dim);
                }
            }
            let mut out_ref = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_with_positions(
                &q_ref,
                &k_ref,
                &v_init,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                &AttentionMask::Causal,
                Some(&q_pos),
                &mut out_ref,
                true,
                1,
            )
            .unwrap();

            let mut q_hm = q_init;
            let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
            let mut k_hm = vec![0.0f32; hm_half];
            let mut v_hm = vec![0.0f32; hm_half];
            rope.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
                &mut q_hm,
                &q_pos,
                &k_init,
                &v_init,
                &mut k_hm,
                &mut v_hm,
                kv_len,
                n_heads,
                n_kv_heads,
                None,
                None,
                eps,
                2,
            )
            .unwrap();

            let mut out_hm = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_f32_hd128(
                &q_hm,
                &k_hm,
                &v_hm,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                &AttentionMask::Causal,
                Some(&q_pos),
                &mut out_hm,
                2,
            )
            .unwrap();

            let max_delta = out_hm
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_delta <= 1e-5,
                "HM-F32 multi-token custom q_positions parity failed (ratio={}): max_delta={}",
                ratio,
                max_delta
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_hm_f16_k_hd128_long_context_parity() {
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
        return;
    }

    let head_dim = 128usize;
    let eps = 1e-6f32;
    let rope = RopeTable::new(4096, head_dim, DEFAULT_ROPE_THETA);

    // Verify kv_len threshold gating (< 1024 stays on FP32 HM; >= 1024 engages F16-K HM).
    assert!(!hm_f16_k_hd128_supported(128, 128, true, 512, 4096, &AttentionMask::Causal));
    assert!(!hm_f16_k_hd128_supported(128, 128, true, 1023, 4096, &AttentionMask::Causal));
    assert!(hm_f16_k_hd128_supported(128, 128, true, 1024, 4096, &AttentionMask::Causal));
    assert!(hm_f16_k_hd128_supported(128, 128, true, 2048, 4096, &AttentionMask::Bidirectional));

    let mut q_gamma = vec![0.0f32; head_dim];
    let mut k_gamma = vec![0.0f32; head_dim];
    for i in 0..head_dim {
        q_gamma[i] = 0.75 + 0.5 * ((i as f32) * 0.07).sin();
        k_gamma[i] = 0.85 + 0.4 * ((i as f32) * 0.11).cos();
    }

    // Long-context seq_len = 2048 across Causal & Bidirectional and GQA ratios 4 & 8.
    let seq_len = 2048usize;
    for &ratio in &[4usize, 8usize] {
        let n_kv_heads = 2usize;
        let n_heads = n_kv_heads * ratio;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut q_init = vec![0.0f32; seq_len * q_dim];
        let mut k_init = vec![0.0f32; seq_len * kv_dim];
        let mut v_init = vec![0.0f32; seq_len * kv_dim];
        for (i, v) in q_init.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 97) as f32 / 97.0) - 0.5;
        }
        for (i, v) in k_init.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 89) as f32 / 89.0) - 0.5;
        }
        for (i, v) in v_init.iter_mut().enumerate() {
            *v = (((i * 31 + 11) % 83) as f32 / 83.0) - 0.5;
        }

        for mask in &[AttentionMask::Causal, AttentionMask::Bidirectional] {
            let hm_half = kv_hm_stride_toks(seq_len) * kv_dim;
            let mut q_f32 = q_init.clone();
            let mut k_hm_f32 = vec![0.0f32; hm_half];
            let mut v_hm_f32 = vec![0.0f32; hm_half];
            rope.prepare_q_rope_and_pack_kv_head_major_f32(
                &mut q_f32,
                &k_init,
                &v_init,
                &mut k_hm_f32,
                &mut v_hm_f32,
                seq_len,
                n_heads,
                n_kv_heads,
                Some(&q_gamma),
                Some(&k_gamma),
                eps,
                0,
                4,
            )
            .unwrap();
            let mut out_f32 = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_f32_hd128(
                &q_f32,
                &k_hm_f32,
                &v_hm_f32,
                seq_len,
                seq_len,
                n_heads,
                n_kv_heads,
                mask,
                None,
                &mut out_f32,
                4,
            )
            .unwrap();

            let mut q_f16 = q_init.clone();
            let mut k_hm_f16 = vec![0u16; hm_half];
            let mut v_hm_f16_path = vec![0.0f32; hm_half];
            rope.prepare_q_rope_and_pack_kv_head_major_f16_k(
                &mut q_f16,
                &k_init,
                &v_init,
                &mut k_hm_f16,
                &mut v_hm_f16_path,
                seq_len,
                n_heads,
                n_kv_heads,
                Some(&q_gamma),
                Some(&k_gamma),
                eps,
                0,
                4,
            )
            .unwrap();
            let mut out_f16 = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_f16_k_hd128(
                &q_f16,
                &k_hm_f16,
                &v_hm_f16_path,
                seq_len,
                seq_len,
                n_heads,
                n_kv_heads,
                mask,
                None,
                &mut out_f16,
                4,
            )
            .unwrap();

            let cos = cosine_similarity(&out_f16, &out_f32);
            let max_delta = out_f16
                .iter()
                .zip(out_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "[HM-F16-K] seq_len={} ratio={} mask={:?} cos={:.8} max_delta={:.3e}",
                seq_len, ratio, mask, cos, max_delta
            );
            assert!(
                cos >= 0.9999,
                "HM-F16-K 2048t cosine failed (ratio={}, mask={:?}): cos={}",
                ratio,
                mask,
                cos
            );
            assert!(
                max_delta <= 5e-3,
                "HM-F16-K 2048t max_delta failed (ratio={}, mask={:?}): max_delta={}",
                ratio,
                mask,
                max_delta
            );
        }
    }

    // Sliced N=1 final-layer query at kv_len = 1024 (GQA ratio = 2, Harrier geometry).
    {
        let kv_len = 1024usize;
        let n_kv_heads = 2usize;
        let n_heads = 4usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let q_pos = [kv_len - 1];

        let mut q_init = vec![0.0f32; q_dim];
        let mut k_init = vec![0.0f32; kv_len * kv_dim];
        let mut v_init = vec![0.0f32; kv_len * kv_dim];
        for (i, v) in q_init.iter_mut().enumerate() {
            *v = (((i * 13 + 1) % 83) as f32 / 83.0) - 0.5;
        }
        for (i, v) in k_init.iter_mut().enumerate() {
            *v = (((i * 29 + 5) % 97) as f32 / 97.0) - 0.5;
        }
        for (i, v) in v_init.iter_mut().enumerate() {
            *v = (((i * 37 + 9) % 89) as f32 / 89.0) - 0.5;
        }

        let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
        let mut q_f32 = q_init.clone();
        let mut k_hm_f32 = vec![0.0f32; hm_half];
        let mut v_hm_f32 = vec![0.0f32; hm_half];
        rope.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
            &mut q_f32,
            &q_pos,
            &k_init,
            &v_init,
            &mut k_hm_f32,
            &mut v_hm_f32,
            kv_len,
            n_heads,
            n_kv_heads,
            Some(&q_gamma),
            Some(&k_gamma),
            eps,
            2,
        )
        .unwrap();
        let mut out_f32 = vec![0.0f32; q_dim];
        execute_gqa_attention_head_major_f32_hd128(
            &q_f32,
            &k_hm_f32,
            &v_hm_f32,
            1,
            kv_len,
            n_heads,
            n_kv_heads,
            &AttentionMask::Causal,
            Some(&q_pos),
            &mut out_f32,
            2,
        )
        .unwrap();

        let mut q_f16 = q_init;
        let mut k_hm_f16 = vec![0u16; hm_half];
        let mut v_hm_f16_path = vec![0.0f32; hm_half];
        rope.prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
            &mut q_f16,
            &q_pos,
            &k_init,
            &v_init,
            &mut k_hm_f16,
            &mut v_hm_f16_path,
            kv_len,
            n_heads,
            n_kv_heads,
            Some(&q_gamma),
            Some(&k_gamma),
            eps,
            2,
        )
        .unwrap();
        let mut out_f16 = vec![0.0f32; q_dim];
        execute_gqa_attention_head_major_f16_k_hd128(
            &q_f16,
            &k_hm_f16,
            &v_hm_f16_path,
            1,
            kv_len,
            n_heads,
            n_kv_heads,
            &AttentionMask::Causal,
            Some(&q_pos),
            &mut out_f16,
            2,
        )
        .unwrap();

        let cos = cosine_similarity(&out_f16, &out_f32);
        let max_delta = out_f16
            .iter()
            .zip(out_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(cos >= 0.9999 && max_delta <= 5e-3, "HM-F16-K sliced parity failed: cos={} max_delta={}", cos, max_delta);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_hm_f32_and_f16_actual_br3_parity() {
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
        return;
    }

    let head_dim = 128usize;
    let eps = 1e-6f32;
    let rope = RopeTable::new(2048, head_dim, DEFAULT_ROPE_THETA);

    let mut q_gamma = vec![0.0f32; head_dim];
    let mut k_gamma = vec![0.0f32; head_dim];
    for i in 0..head_dim {
        q_gamma[i] = 0.8 + 0.3 * ((i as f32) * 0.05).sin();
        k_gamma[i] = 0.9 + 0.25 * ((i as f32) * 0.09).cos();
    }

    // Exercise BR_TIER == 2 with actual_br == 3:
    // - gqa_ratio == 1, seq_len == 3 (single incomplete tok_group=4 block)
    // - gqa_ratio == 3, seq_len == 5 (per-token GQA group of 3 heads)
    let hm_f32_cases = [
        (3usize, 3usize, 2usize, 2usize),
        (3usize, 67usize, 2usize, 2usize),
        (5usize, 67usize, 6usize, 2usize),
    ];

    for &(seq_len, kv_len, n_heads, n_kv_heads) in &hm_f32_cases {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let q_pos: Vec<usize> = if seq_len == kv_len {
            (0..seq_len).collect()
        } else {
            (0..seq_len).map(|i| kv_len - seq_len + i).collect()
        };
        let mut q_init = vec![0.0f32; seq_len * q_dim];
        let mut k_init = vec![0.0f32; kv_len * kv_dim];
        let mut v_init = vec![0.0f32; kv_len * kv_dim];
        for (i, v) in q_init.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 89) as f32 / 89.0) - 0.5;
        }
        for (i, v) in k_init.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 97) as f32 / 97.0) - 0.5;
        }
        for (i, v) in v_init.iter_mut().enumerate() {
            *v = (((i * 31 + 11) % 83) as f32 / 83.0) - 0.5;
        }

        for mask in &[AttentionMask::Causal, AttentionMask::Bidirectional] {
            let mut q_ref = q_init.clone();
            let mut k_ref = k_init.clone();
            for (m, &pos) in q_pos.iter().enumerate() {
                for h in 0..n_heads {
                    let q_head = &mut q_ref[m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
                    crate::kernels::in_place_rms_norm(q_head, &q_gamma, eps);
                    rope.apply_rope(q_head, pos, head_dim);
                }
            }
            rope.apply_k_norm_and_rope_batch(&mut k_ref, kv_len, n_kv_heads, head_dim, Some(&k_gamma), eps, 1)
                .unwrap();
            let mut out_ref = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_with_positions(
                &q_ref,
                &k_ref,
                &v_init,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                mask,
                Some(&q_pos),
                &mut out_ref,
                true,
                1,
            )
            .unwrap();

            let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
            let mut q_hm = q_init.clone();
            let mut k_hm = vec![0.0f32; hm_half];
            let mut v_hm = vec![0.0f32; hm_half];
            rope.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
                &mut q_hm,
                &q_pos,
                &k_init,
                &v_init,
                &mut k_hm,
                &mut v_hm,
                kv_len,
                n_heads,
                n_kv_heads,
                Some(&q_gamma),
                Some(&k_gamma),
                eps,
                2,
            )
            .unwrap();
            let mut out_hm = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_f32_hd128(
                &q_hm,
                &k_hm,
                &v_hm,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                mask,
                Some(&q_pos),
                &mut out_hm,
                2,
            )
            .unwrap();

            let max_delta = out_hm
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                out_hm.iter().all(|v| v.is_finite()) && max_delta <= 1e-5,
                "HM-F32 actual_br=3 parity failed (seq={}, kv={}, h={}, kvh={}, mask={:?}): max_delta={}",
                seq_len, kv_len, n_heads, n_kv_heads, mask, max_delta
            );
        }
    }

    let hm_f16_cases = [
        (3usize, 1027usize, 2usize, 2usize),
        (4usize, 1027usize, 6usize, 2usize),
    ];

    for &(seq_len, kv_len, n_heads, n_kv_heads) in &hm_f16_cases {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let mut q_init = vec![0.0f32; seq_len * q_dim];
        let mut k_init = vec![0.0f32; kv_len * kv_dim];
        let mut v_init = vec![0.0f32; kv_len * kv_dim];
        for (i, v) in q_init.iter_mut().enumerate() {
            *v = (((i * 19 + 5) % 89) as f32 / 89.0) - 0.5;
        }
        for (i, v) in k_init.iter_mut().enumerate() {
            *v = (((i * 29 + 3) % 97) as f32 / 97.0) - 0.5;
        }
        for (i, v) in v_init.iter_mut().enumerate() {
            *v = (((i * 37 + 1) % 83) as f32 / 83.0) - 0.5;
        }

        for mask in &[AttentionMask::Causal, AttentionMask::Bidirectional] {
            let mut q_ref = q_init.clone();
            let mut k_ref = k_init.clone();
            let q_pos: Vec<usize> = (0..seq_len).map(|i| kv_len - seq_len + i).collect();
            for (m, &pos) in q_pos.iter().enumerate() {
                for h in 0..n_heads {
                    let q_head = &mut q_ref[m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
                    crate::kernels::in_place_rms_norm(q_head, &q_gamma, eps);
                    rope.apply_rope(q_head, pos, head_dim);
                }
            }
            rope.apply_k_norm_and_rope_batch(&mut k_ref, kv_len, n_kv_heads, head_dim, Some(&k_gamma), eps, 1)
                .unwrap();
            let mut out_ref = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_with_positions(
                &q_ref,
                &k_ref,
                &v_init,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                mask,
                Some(&q_pos),
                &mut out_ref,
                true,
                1,
            )
            .unwrap();

            let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
            let mut q_hm = q_init.clone();
            let mut k_hm_f16 = vec![0u16; hm_half];
            let mut v_hm = vec![0.0f32; hm_half];
            rope.prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
                &mut q_hm,
                &q_pos,
                &k_init,
                &v_init,
                &mut k_hm_f16,
                &mut v_hm,
                kv_len,
                n_heads,
                n_kv_heads,
                Some(&q_gamma),
                Some(&k_gamma),
                eps,
                2,
            )
            .unwrap();
            let mut out_hm = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_f16_k_hd128(
                &q_hm,
                &k_hm_f16,
                &v_hm,
                seq_len,
                kv_len,
                n_heads,
                n_kv_heads,
                mask,
                Some(&q_pos),
                &mut out_hm,
                2,
            )
            .unwrap();

            let cos = cosine_similarity(&out_hm, &out_ref);
            let max_delta = out_hm
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                out_hm.iter().all(|v| v.is_finite()) && cos >= 0.9999 && max_delta <= 5e-3,
                "HM-F16 actual_br=3 parity failed (seq={}, kv={}, h={}, kvh={}, mask={:?}): cos={} max_delta={}",
                seq_len, kv_len, n_heads, n_kv_heads, mask, cos, max_delta
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_hm_f16_extreme_key_clamp_parity() {
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
        return;
    }

    let head_dim = 128usize;
    let kv_len = 1024usize;
    let q_len = 4usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = 1e-6f32;
    let rope = RopeTable::new(2048, head_dim, DEFAULT_ROPE_THETA);

    let mut q_init = vec![0.0f32; q_len * q_dim];
    let mut k_init = vec![0.0f32; kv_len * kv_dim];
    let mut v_init = vec![0.0f32; kv_len * kv_dim];
    for (i, v) in q_init.iter_mut().enumerate() {
        *v = (((i * 13 + 3) % 79) as f32 / 79.0) - 0.5;
    }
    for (i, v) in k_init.iter_mut().enumerate() {
        *v = (((i * 23 + 7) % 89) as f32 / 89.0) - 0.5;
    }
    for (i, v) in v_init.iter_mut().enumerate() {
        *v = (((i * 31 + 11) % 83) as f32 / 83.0) - 0.5;
    }

    // Inject extreme keys |K| = 100_000.0 that would overflow IEEE-754 F16 (max 65504.0).
    for kv_h in 0..n_kv_heads {
        for p in [0usize, 17, 511, 1023] {
            let base = (p * n_kv_heads + kv_h) * head_dim;
            k_init[base] = 100_000.0;
            k_init[base + 64] = -100_000.0;
            k_init[base + 1] = -100_000.0;
            k_init[base + 65] = 100_000.0;
        }
    }

    let q_pos: Vec<usize> = vec![0, 256, 512, 1023];
    let hm_half = kv_hm_stride_toks(kv_len) * kv_dim;
    let mut q_hm = q_init.clone();
    let mut k_hm_f16 = vec![0u16; hm_half];
    let mut v_hm = vec![0.0f32; hm_half];
    rope.prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
        &mut q_hm,
        &q_pos,
        &k_init,
        &v_init,
        &mut k_hm_f16,
        &mut v_hm,
        kv_len,
        n_heads,
        n_kv_heads,
        None,
        None,
        eps,
        2,
    )
    .unwrap();

    // Every packed F16 key must be finite (clamped to [-65504.0, 65504.0], never Inf/NaN).
    for kv_h in 0..n_kv_heads {
        let stride = kv_hm_stride_toks(kv_len);
        for p in 0..kv_len {
            let off = (kv_h * stride + p) * head_dim;
            for d in 0..head_dim {
                let decoded = crate::quant::f16_to_f32(k_hm_f16[off + d]);
                assert!(
                    decoded.is_finite() && decoded.abs() <= 65504.0,
                    "packed F16 key not clamped finite at kv_h={} p={} d={}: {}",
                    kv_h, p, d, decoded
                );
            }
        }
    }

    let mut out_hm = vec![0.0f32; q_len * q_dim];
    execute_gqa_attention_head_major_f16_k_hd128(
        &q_hm,
        &k_hm_f16,
        &v_hm,
        q_len,
        kv_len,
        n_heads,
        n_kv_heads,
        &AttentionMask::Causal,
        Some(&q_pos),
        &mut out_hm,
        2,
    )
    .unwrap();

    assert!(out_hm.iter().all(|v| v.is_finite()), "HM-F16 output contains non-finite values");
    assert!(out_hm.iter().any(|&v| v.abs() > 1e-6), "HM-F16 output unexpectedly all zero");

    // Compare against scalar reference using clamped+F16-quantized rotated keys.
    let mut q_ref = q_init;
    for (m, &pos) in q_pos.iter().enumerate() {
        for h in 0..n_heads {
            let q_head = &mut q_ref[m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
            rope.apply_rope(q_head, pos, head_dim);
        }
    }
    let mut k_ref = k_init;
    rope.apply_k_norm_and_rope_batch(&mut k_ref, kv_len, n_kv_heads, head_dim, None, eps, 1)
        .unwrap();
    for val in &mut k_ref {
        let clamped = val.clamp(-65504.0, 65504.0);
        *val = crate::quant::f16_to_f32(crate::quant::f32_to_f16(clamped));
    }
    let mut out_ref = vec![0.0f32; q_len * q_dim];
    execute_gqa_attention_with_positions(
        &q_ref,
        &k_ref,
        &v_init,
        q_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        Some(&q_pos),
        &mut out_ref,
        true,
        1,
    )
    .unwrap();

    let cos = cosine_similarity(&out_hm, &out_ref);
    let max_delta = out_hm
        .iter()
        .zip(out_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        cos >= 0.9999 && max_delta <= 1e-4,
        "HM-F16 extreme key clamp parity failed: cos={} max_delta={}",
        cos, max_delta
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_qkt_dot_4q_bc_hd128_f32_avx2_exact_f64_parity() {
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma()) {
        return;
    }

    let mut q = [[0.0f32; 128]; 4];
    let mut k = vec![0.0f32; 32 * 128];
    for r in 0..4 {
        for d in 0..128 {
            q[r][d] = (((r * 131 + d * 17 + 3) % 199) as f32 / 199.0 - 0.5) * 3.0;
        }
    }
    for j in 0..32 {
        for d in 0..128 {
            k[j * 128 + d] = (((j * 257 + d * 29 + 7) % 211) as f32 / 211.0 - 0.5) * 3.0;
        }
    }

    let scale = 1.0f32 / (128.0f32).sqrt();
    for block_len in 1..=32 {
        let mut out = [[f32::NAN; 32]; 4];
        // SAFETY: AVX2+FMA verified above; `q[0..4]` each hold 128 floats, `k` holds `block_len * 128` floats, and `out` has 4 `[f32; 32]` rows.
        unsafe {
            qkt_dot_4q_bc_hd128_f32_avx2(
                q[0].as_ptr(),
                q[1].as_ptr(),
                q[2].as_ptr(),
                q[3].as_ptr(),
                k.as_ptr(),
                block_len,
                scale,
                out.as_mut_ptr(),
            );
        }

        for r in 0..4 {
            for j in 0..block_len {
                let mut dot = 0.0f64;
                for d in 0..128 {
                    dot += (q[r][d] as f64) * (k[j * 128 + d] as f64);
                }
                let ref_val = dot * (scale as f64);
                let got = out[r][j];
                let diff = ((got as f64) - ref_val).abs();
                assert!(
                    got.is_finite() && diff <= 1e-5,
                    "qkt_dot_4q_bc_hd128_f32_avx2 parity failed at block_len={} r={} j={}: got={} ref={} diff={}",
                    block_len, r, j, got, ref_val, diff
                );
            }
        }
    }
}

