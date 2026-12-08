//! Unit tests for Layer-0 Pre-computed RoPE Tape and Multi-Head Grouped-Query Attention (GQA).

use geru_rt::attention::{
    apply_rope, compute_sink_debiased_weights, execute_gqa_attention, AttentionMask, RopeTable,
    DEFAULT_ROPE_THETA,
};

static BF16_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_rope_norm_preservation() {
    let head_dim = 128;
    let max_seq_len = 256;
    let rope = RopeTable::new(max_seq_len, head_dim, DEFAULT_ROPE_THETA);

    // Verify slices lengths
    assert_eq!(rope.cos_slice(0).len(), head_dim / 2);
    assert_eq!(rope.sin_slice(0).len(), head_dim / 2);

    let test_positions = [0, 1, 5, 17, 63, 128, 255, 300]; // 300 tests dynamic on-the-fly calculation

    for &pos in &test_positions {
        // Construct arbitrary vector
        let mut x: Vec<f32> = (0..head_dim)
            .map(|i| (i as f32 * 0.137).sin() * 2.5 - 0.73)
            .collect();

        let norm_before: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();

        rope.apply_rope(&mut x, pos, head_dim);

        let norm_after: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();

        let diff = (norm_before - norm_after).abs();
        assert!(
            diff < 1e-5,
            "RoPE must strictly preserve L2 norm! pos={}, before={}, after={}, diff={}",
            pos, norm_before, norm_after, diff
        );
    }

    // Also test standalone function helper
    let mut x_helper: Vec<f32> = (0..head_dim).map(|i| (i as f32) + 1.0).collect();
    let norm_before = x_helper.iter().map(|&v| v * v).sum::<f32>().sqrt();
    apply_rope(&rope, &mut x_helper, 10, head_dim);
    let norm_after = x_helper.iter().map(|&v| v * v).sum::<f32>().sqrt();
    assert!((norm_before - norm_after).abs() < 1e-5);
}

#[test]
fn test_rope_interleaved_norm_preservation() {
    let head_dim = 128;
    let max_seq_len = 256;
    let rope = RopeTable::new_with_neox(max_seq_len, head_dim, DEFAULT_ROPE_THETA, false);
    assert!(!rope.rope_neox);

    let test_positions = [0, 1, 5, 17, 63, 128, 255, 300];

    for &pos in &test_positions {
        let mut x: Vec<f32> = (0..head_dim)
            .map(|i| (i as f32 * 0.137).sin() * 2.5 - 0.73)
            .collect();

        let norm_before: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();
        rope.apply_rope(&mut x, pos, head_dim);
        let norm_after: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();

        let diff = (norm_before - norm_after).abs();
        assert!(
            diff < 1e-5,
            "Interleaved RoPE must preserve L2 norm! pos={}, diff={}",
            pos, diff
        );
    }
}

#[test]
fn test_gqa_head_mapping_4_to_1() {
    // 32 query heads, 8 KV heads -> 4:1 ratio
    // Head dim = 64
    let n_heads = 32;
    let n_kv_heads = 8;
    let head_dim = 64;
    let seq_len = 1;
    let kv_len = 1;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q_buf = vec![0.0f32; seq_len * q_dim];
    let mut k_cache = vec![0.0f32; kv_len * kv_dim];
    let mut v_cache = vec![0.0f32; kv_len * kv_dim];
    let mut out_attn = vec![0.0f32; seq_len * q_dim];

    // For each KV head kv_h in 0..8, put a unique signature value in V
    for kv_h in 0..n_kv_heads {
        let v_val = (kv_h as f32 + 1.0) * 100.0;
        let v_slice = &mut v_cache[kv_h * head_dim..(kv_h + 1) * head_dim];
        v_slice.fill(v_val);

        // K is unit vector on dimension 0
        k_cache[kv_h * head_dim] = 1.0;
    }

    // Every query head has unit vector on dimension 0
    for h in 0..n_heads {
        q_buf[h * head_dim] = 1.0;
    }

    let mask = AttentionMask::Causal;
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");
    let result = execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_attn,
        false,
    );

    assert!(result.is_ok());

    // Verify 4:1 mapping: query heads h in [kv_h * 4 .. kv_h * 4 + 4] must map to kv_h
    for h in 0..n_heads {
        let expected_kv_h = h / 4;
        let expected_val = (expected_kv_h as f32 + 1.0) * 100.0;
        let out_head = &out_attn[h * head_dim..(h + 1) * head_dim];

        for (d, &val) in out_head.iter().enumerate() {
            assert!(
                (val - expected_val).abs() < 1e-4,
                "Head {} mapped to wrong KV head! Got {}, expected {} at dim {}",
                h, val, expected_val, d
            );
        }
    }
    std::env::remove_var("GERU_BF16_ATTN");
}

#[test]
fn test_causal_masking_future_independence() {
    // 4 tokens, 4 query heads, 2 KV heads, head_dim = 32
    let seq_len = 4;
    let kv_len = 4;
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 32;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q_buf = vec![0.0f32; seq_len * q_dim];
    for (i, v) in q_buf.iter_mut().enumerate() {
        *v = ((i as f32) * 0.05).cos();
    }

    let mut k_cache_1 = vec![0.0f32; kv_len * kv_dim];
    let mut v_cache_1 = vec![0.0f32; kv_len * kv_dim];
    for (i, v) in k_cache_1.iter_mut().enumerate() {
        *v = ((i as f32) * 0.03).sin();
    }
    for (i, v) in v_cache_1.iter_mut().enumerate() {
        *v = ((i as f32) * 0.07).cos();
    }

    let mut out_attn_1 = vec![0.0f32; seq_len * q_dim];

    let mask = AttentionMask::Causal;
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");
    execute_gqa_attention(
        &q_buf,
        &k_cache_1,
        &v_cache_1,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_attn_1,
        false,
    )
    .expect("Pass 1 execution failed");

    // Pass 2: Clone K and V, but heavily modify future token at index 3
    let mut k_cache_2 = k_cache_1.clone();
    let mut v_cache_2 = v_cache_1.clone();

    // Corrupt token 3 completely
    let token_3_k_start = 3 * kv_dim;
    let token_3_v_start = 3 * kv_dim;
    for i in 0..kv_dim {
        k_cache_2[token_3_k_start + i] += 1000.0;
        v_cache_2[token_3_v_start + i] *= -50.0;
    }

    let mut out_attn_2 = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q_buf,
        &k_cache_2,
        &v_cache_2,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_attn_2,
        false,
    )
    .expect("Pass 2 execution failed");

    // Under Causal masking:
    // Past tokens 0, 1, 2 MUST be 100% IDENTICAL between Pass 1 and Pass 2
    for p in 0..3 {
        let start = p * q_dim;
        let end = start + q_dim;
        let slice_1 = &out_attn_1[start..end];
        let slice_2 = &out_attn_2[start..end];

        for i in 0..q_dim {
            assert_eq!(
                slice_1[i], slice_2[i],
                "Token {} attention output changed despite causal mask! pos={}, elem={}",
                p, i, slice_1[i]
            );
        }
    }

    // Future token 3 SHOULD differ between Pass 1 and Pass 2
    let token_3_start = 3 * q_dim;
    let token_3_end = token_3_start + q_dim;
    let diff_token_3: f32 = out_attn_1[token_3_start..token_3_end]
        .iter()
        .zip(&out_attn_2[token_3_start..token_3_end])
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff_token_3 > 1.0,
        "Token 3 should have changed due to altered K/V"
    );
    std::env::remove_var("GERU_BF16_ATTN");
}

#[test]
fn test_bidirectional_masking() {
    let seq_len = 3;
    let kv_len = 3;
    let n_heads = 2;
    let n_kv_heads = 2;
    let head_dim = 16;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q_buf = vec![1.0f32; seq_len * q_dim];
    let k_cache = vec![1.0f32; kv_len * kv_dim];
    let mut v_cache = vec![0.0f32; kv_len * kv_dim];

    // Put a distinct signal in token 2 (future from perspective of token 0)
    for i in 2 * kv_dim..3 * kv_dim {
        v_cache[i] = 10.0;
    }

    let mut out_causal = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        &mut out_causal,
        false,
    )
    .unwrap();

    let mut out_bidi = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Bidirectional,
        &mut out_bidi,
        false,
    )
    .unwrap();

    // In Causal, token 0 cannot see token 2 (which has V = 10.0, tokens 0 & 1 have V = 0.0), so out_causal is 0.0
    for &val in &out_causal[0..q_dim] {
        assert_eq!(val, 0.0);
    }

    // In Bidirectional, token 0 sees all tokens including token 2, so out_bidi is non-zero
    let bidi_sum_token_0: f32 = out_bidi[0..q_dim].iter().sum();
    assert!(
        bidi_sum_token_0 > 0.0,
        "Bidirectional attention must allow token 0 to attend to future tokens"
    );
}

#[test]
fn test_branched_causal_masking_late_chunking() {
    // Sequence of 6 tokens with virtual EOS boundary markers at positions 2 and 5
    let chunk_eos_positions = vec![2, 5];
    let mask = AttentionMask::BranchedCausal {
        chunk_eos_positions: chunk_eos_positions.clone(),
    };

    // Document token 1 attending to token 0: allowed
    assert!(mask.is_allowed(1, 0));
    // Document token 1 attending to token 2 (future virtual EOS): disallowed (causal)
    assert!(!mask.is_allowed(1, 2));

    // Document token 3 attending to token 2 (preceding virtual EOS): disallowed!
    // (Document tokens must ignore intermediate virtual EOS markers)
    assert!(!mask.is_allowed(3, 2));

    // Document token 3 attending to token 1 (preceding document token): allowed
    assert!(mask.is_allowed(3, 1));
    // Document token 3 attending to token 0: allowed
    assert!(mask.is_allowed(3, 0));

    // Virtual EOS at position 2 attending to document tokens 0, 1: allowed!
    // (Virtual EOS attends to all document tokens up to chunk boundary)
    assert!(mask.is_allowed(2, 0));
    assert!(mask.is_allowed(2, 1));
    assert!(mask.is_allowed(2, 2)); // self-attention allowed

    // Virtual EOS at position 5 attending to intermediate virtual EOS at 2: disallowed
    assert!(!mask.is_allowed(5, 2));

    // Virtual EOS at position 5 attending to document tokens 0, 1, 3, 4: allowed
    assert!(mask.is_allowed(5, 0));
    assert!(mask.is_allowed(5, 1));
    assert!(mask.is_allowed(5, 3));
    assert!(mask.is_allowed(5, 4));
    assert!(mask.is_allowed(5, 5)); // self
}

#[test]
fn test_sink_debiased_attention_weights() {
    let seq_len = 4;
    let kv_len = 4;
    let n_heads = 4;
    let n_kv_heads = 4;
    let head_dim = 32;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q_buf = vec![0.5f32; seq_len * q_dim];
    let k_cache = vec![0.5f32; kv_len * kv_dim];
    let v_cache = vec![0.5f32; kv_len * kv_dim];
    let mut out_attn = vec![0.0f32; seq_len * q_dim];

    let result = execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Causal,
        &mut out_attn,
        true, // record_last_layer_weights
    )
    .expect("Attention with weight recording failed");

    let debiased = result.expect("Expected debiased weights to be present");
    assert_eq!(debiased.len(), kv_len);

    // Position 0 (sink) must be zeroed out
    assert_eq!(debiased[0], 0.0);

    // Sum of remaining tokens must equal 1.0 within float precision
    let sum_tail: f32 = debiased[1..].iter().sum();
    assert!(
        (sum_tail - 1.0).abs() < 1e-5,
        "Debiased weights must normalize to 1.0, got {}",
        sum_tail
    );

    // Direct standalone helper test
    let raw = vec![0.70f32, 0.15f32, 0.15f32];
    let debiased_direct = compute_sink_debiased_weights(&raw);
    assert_eq!(debiased_direct[0], 0.0);
    assert!((debiased_direct[1] - 0.5).abs() < 1e-5);
    assert!((debiased_direct[2] - 0.5).abs() < 1e-5);
    assert!((debiased_direct.iter().sum::<f32>() - 1.0).abs() < 1e-5);
}

#[test]
fn test_dimension_validation_and_errors() {
    let mut out = vec![0.0f32; 64];

    // Mismatched head ratio (5 query heads, 2 KV heads)
    let err = execute_gqa_attention(
        &[0.0; 160],
        &[0.0; 64],
        &[0.0; 64],
        1,
        1,
        5,
        2,
        32,
        &AttentionMask::Causal,
        &mut out,
        false,
    );
    assert!(err.is_err());

    // Zero head dim
    let err_zero = execute_gqa_attention(
        &[0.0; 64],
        &[0.0; 64],
        &[0.0; 64],
        1,
        1,
        2,
        2,
        0,
        &AttentionMask::Causal,
        &mut out,
        false,
    );
    assert!(err_zero.is_err());

    // Odd head dim
    let err_odd = execute_gqa_attention(
        &[0.0; 66],
        &[0.0; 66],
        &[0.0; 66],
        1,
        1,
        2,
        2,
        33,
        &AttentionMask::Causal,
        &mut out,
        false,
    );
    assert!(err_odd.is_err());
    match err_odd {
        Err(geru_rt::error::GeruError::DimensionMismatch { expected, actual, .. }) => {
            assert_eq!(expected, vec![2]);
            assert_eq!(actual, vec![33]);
        }
        other => panic!("Expected DimensionMismatch, got {:?}", other),
    }

    // q_positions length less than seq_len
    let pos = [0usize];
    let err_pos = geru_rt::attention::execute_gqa_attention_with_positions(
        &[0.0; 128],
        &[0.0; 128],
        &[0.0; 128],
        2, // seq_len = 2, pos.len() = 1
        1,
        2,
        2,
        32,
        &AttentionMask::Causal,
        Some(&pos),
        &mut out,
        false,
        1,
    );
    assert!(err_pos.is_err());
    match err_pos {
        Err(geru_rt::error::GeruError::DimensionMismatch { expected, actual, .. }) => {
            assert_eq!(expected, vec![2]);
            assert_eq!(actual, vec![1]);
        }
        other => panic!("Expected DimensionMismatch, got {:?}", other),
    }
}

#[test]
fn test_online_softmax_equivalence() {
    let seq_len = 3;
    let kv_len = 5;
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 32;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q_buf: Vec<f32> = (0..seq_len * q_dim)
        .map(|i| ((i * 13) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 17) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let v_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 19) % 100) as f32 * 0.02 - 1.0)
        .collect();

    let mut out_online = vec![0.0f32; seq_len * q_dim];
    let mut out_recorded = vec![0.0f32; seq_len * q_dim];

    let mask = AttentionMask::Causal;
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_online,
        false,
    )
    .unwrap();

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_recorded,
        true,
    )
    .unwrap();

    for i in 0..out_online.len() {
        let diff = (out_online[i] - out_recorded[i]).abs();
        assert!(
            diff < 1e-5,
            "Online softmax mismatch at index {}: online={}, recorded={}, diff={}",
            i, out_online[i], out_recorded[i], diff
        );
    }
    std::env::remove_var("GERU_BF16_ATTN");
}

#[test]
fn test_online_softmax_multithreaded_equivalence() {
    // seq_len = 4, n_heads = 16 -> total_units = 64 (triggers multi-threaded path >= 32)
    let seq_len = 4;
    let kv_len = 8;
    let n_heads = 16;
    let n_kv_heads = 4;
    let head_dim = 64;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q_buf: Vec<f32> = (0..seq_len * q_dim)
        .map(|i| ((i * 13) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 17) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let v_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 19) % 100) as f32 * 0.02 - 1.0)
        .collect();

    let mut out_multi = vec![0.0f32; seq_len * q_dim];
    let mut out_ref = vec![0.0f32; seq_len * q_dim];

    let mask = AttentionMask::Causal;
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_multi,
        false, // multi-threaded online softmax
    )
    .unwrap();

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_ref,
        true, // reference 3-pass
    )
    .unwrap();

    for i in 0..out_multi.len() {
        let diff = (out_multi[i] - out_ref[i]).abs();
        assert!(
            diff < 1e-4,
            "Multi-threaded online softmax mismatch at index {}: multi={}, ref={}, diff={}",
            i, out_multi[i], out_ref[i], diff
        );
    }
    std::env::remove_var("GERU_BF16_ATTN");
}

#[test]
fn test_batch_exp_scores_accuracy() {
    use geru_rt::attention::batch_exp_scores;

    let n = 64;
    let max_val = 15.0f32;
    let mut scores = vec![0.0f32; n];
    for i in 0..n {
        scores[i] = max_val - (i as f32 * 1.2);
    }
    scores[10] = f32::NEG_INFINITY;
    scores[35] = f32::NEG_INFINITY;

    let mut out = vec![0.0f32; n];
    batch_exp_scores(&scores, max_val, &mut out);

    assert_eq!(out[10], 0.0);
    assert_eq!(out[35], 0.0);

    for i in 0..n {
        if scores[i] == f32::NEG_INFINITY {
            continue;
        }
        let expected = (scores[i] - max_val).exp();
        let diff = (out[i] - expected).abs();
        assert!(
            diff < 1e-5,
            "batch_exp_scores mismatch at {}: actual={}, expected={}, diff={}",
            i, out[i], expected, diff
        );
    }
}

#[test]
fn test_flash_attention_tiled_multiblock_equivalence() {
    // 8 query heads, 2 KV heads (4:1 GQA ratio -> Br=4), 128 keys (4 Bc=32 blocks)
    let seq_len = 8;
    let kv_len = 128;
    let n_heads = 8;
    let n_kv_heads = 2;
    let head_dim = 64;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q_buf: Vec<f32> = (0..seq_len * q_dim)
        .map(|i| ((i * 13) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 17) % 100) as f32 * 0.02 - 1.0)
        .collect();
    let v_cache: Vec<f32> = (0..kv_len * kv_dim)
        .map(|i| ((i * 19) % 100) as f32 * 0.02 - 1.0)
        .collect();

    let mut out_tiled = vec![0.0f32; seq_len * q_dim];
    let mut out_ref = vec![0.0f32; seq_len * q_dim];

    let mask = AttentionMask::Causal;
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_tiled,
        false, // Tiled FlashAttention-2
    )
    .unwrap();

    execute_gqa_attention(
        &q_buf,
        &k_cache,
        &v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_ref,
        true, // Ground truth 3-pass reference
    )
    .unwrap();

    for i in 0..out_tiled.len() {
        let diff = (out_tiled[i] - out_ref[i]).abs();
        assert!(
            diff < 1e-4,
            "Tiled FlashAttention multiblock mismatch at {}: tiled={}, ref={}, diff={}",
            i, out_tiled[i], out_ref[i], diff
        );
    }
    std::env::remove_var("GERU_BF16_ATTN");
}

#[test]
fn test_parallel_batch_rope_equivalence() {
    let seq_len = 16;
    let n_heads = 8;
    let n_kv_heads = 2;
    let head_dim = 64;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let rope = RopeTable::new(256, head_dim, DEFAULT_ROPE_THETA);

    let q_init: Vec<f32> = (0..seq_len * q_dim)
        .map(|i| ((i * 7) % 50) as f32 * 0.1 - 2.5)
        .collect();
    let k_init: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i * 11) % 50) as f32 * 0.1 - 2.5)
        .collect();

    let q_gamma: Vec<f32> = (0..head_dim).map(|i| 1.0 + (i as f32 * 0.01)).collect();
    let k_gamma: Vec<f32> = (0..head_dim).map(|i| 1.0 + (i as f32 * 0.015)).collect();

    // 1-thread reference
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
        1e-6,
        1,
    ).unwrap();

    // 4-thread parallel execution
    let mut q_multi4 = q_init.clone();
    let mut k_multi4 = k_init.clone();
    rope.apply_qk_norm_and_rope_batch(
        &mut q_multi4,
        &mut k_multi4,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        Some(&q_gamma),
        Some(&k_gamma),
        1e-6,
        4,
    ).unwrap();

    // Verify bit-exact or float-exact equivalence
    for i in 0..q_ref.len() {
        assert_eq!(q_ref[i], q_multi4[i], "Q mismatch between 1t and 4t at {}", i);
    }
    for i in 0..k_ref.len() {
        assert_eq!(k_ref[i], k_multi4[i], "K mismatch between 1t and 4t at {}", i);
    }
}

#[test]
fn test_gqa_attention_all_actual_br_ratios_equivalence() {
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seq_len = 40;
    let head_dim = 64;
    let n_kv_heads = 2;

    for &gqa_ratio in &[1usize, 3, 5, 6, 7] {
        let n_heads = n_kv_heads * gqa_ratio;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let q: Vec<f32> = (0..seq_len * q_dim)
            .map(|i| ((i * 19 + 7) % 103) as f32 * 0.015 - 0.75)
            .collect();
        let k: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 23 + 11) % 107) as f32 * 0.015 - 0.75)
            .collect();
        let v: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 29 + 13) % 109) as f32 * 0.015 - 0.75)
            .collect();

        // 1. Test FP32 AVX-512 path (GERU_BF16_ATTN=0) vs 3-pass reference
        std::env::set_var("GERU_BF16_ATTN", "0");
        let mut out_fp32_tiled = vec![0.0f32; seq_len * q_dim];
        execute_gqa_attention(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &AttentionMask::Causal,
            &mut out_fp32_tiled,
            false,
        )
        .unwrap();

        let mut out_ref = vec![0.0f32; seq_len * q_dim];
        execute_gqa_attention(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &AttentionMask::Causal,
            &mut out_ref,
            true,
        )
        .unwrap();

        for i in 0..out_ref.len() {
            let diff = (out_fp32_tiled[i] - out_ref[i]).abs();
            assert!(
                diff < 1e-4,
                "FP32 AVX-512 GQA mismatch for actual_br={gqa_ratio} at idx {i}: {} vs {} (diff={diff})",
                out_fp32_tiled[i],
                out_ref[i]
            );
        }

        // 2. Test BF16 AVX-512 path (GERU_BF16_ATTN=1) vs 3-pass reference
        std::env::set_var("GERU_BF16_ATTN", "1");
        let mut out_bf16_tiled = vec![0.0f32; seq_len * q_dim];
        execute_gqa_attention(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &AttentionMask::Causal,
            &mut out_bf16_tiled,
            false,
        )
        .unwrap();
        std::env::remove_var("GERU_BF16_ATTN");

        for i in 0..out_ref.len() {
            let diff = (out_bf16_tiled[i] - out_ref[i]).abs();
            assert!(
                diff < 5e-3,
                "BF16 AVX-512 GQA mismatch for actual_br={gqa_ratio} at idx {i}: {} vs {} (diff={diff})",
                out_bf16_tiled[i],
                out_ref[i]
            );
        }
    }
}

#[test]
fn test_rope_overflow_and_head_major_mask_guard() {
    assert!(RopeTable::try_new_with_neox(usize::MAX, 128, DEFAULT_ROPE_THETA, true).is_err());

    #[cfg(target_arch = "x86_64")]
    {
        use geru_rt::attention::execute_gqa_attention_head_major_bf16_hd128;
        let q = vec![0u16; 128];
        let k = vec![0u16; 128];
        let v = vec![0.0f32; 128];
        let mut out = vec![0.0f32; 128];
        let err = execute_gqa_attention_head_major_bf16_hd128(
            &q,
            &k,
            &v,
            1,
            1,
            1,
            1,
            &AttentionMask::BranchedCausal {
                chunk_eos_positions: vec![0],
            },
            None,
            &mut out,
            1,
        );
        assert!(err.is_err());
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_compute_online_softmax_alpha_8_avx2_edge_cases_and_stress() {
    if !(geru_rt::kernels::has_avx2() && geru_rt::kernels::has_fma()) {
        return;
    }

    fn scalar_ref_exact_exp(
        m_prev: &mut [f32; 8],
        m_block: &[f32; 8],
        d_running: &mut [f32; 8],
        alpha_out: &mut [f32; 8],
        actual_br: usize,
        use_fast_exp: bool,
    ) {
        for i in 0..actual_br {
            let mb = m_block[i];
            if mb == f32::NEG_INFINITY {
                alpha_out[i] = 1.0;
                continue;
            }
            let mp = m_prev[i];
            if mp == f32::NEG_INFINITY {
                m_prev[i] = mb;
                alpha_out[i] = 0.0;
            } else if mb > mp {
                let diff = mp - mb;
                let a = if diff <= -88.0 {
                    0.0
                } else if use_fast_exp {
                    // SAFETY: AVX2+FMA verified by caller.
                    unsafe {
                        let v = std::arch::x86_64::_mm256_set1_ps(diff);
                        let e = geru_rt::attention::_mm256_exp_ps_fast(v);
                        std::arch::x86_64::_mm_cvtss_f32(std::arch::x86_64::_mm256_castps256_ps128(e))
                    }
                } else {
                    diff.exp()
                };
                d_running[i] *= a;
                m_prev[i] = mb;
                alpha_out[i] = a;
            } else {
                alpha_out[i] = 1.0;
            }
        }
    }

    let edge_cases: [([f32; 8], [f32; 8], [f32; 8]); 5] = [
        // 1. Both NEG_INFINITY, prev NEG_INFINITY, block NEG_INFINITY, boundary -88.0 / -87.5 / -88.5
        (
            [f32::NEG_INFINITY, f32::NEG_INFINITY, 1.5, -88.0, -87.5, -88.5, 2.0, 3.0],
            [f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 4.25, 10.0, 10.0, 10.0, 5.5, 7.25],
        ),
        // 2. Exact equality and slight increases/decreases
        (
            [-10.0, -5.0, 0.0, 5.0, 10.0, -0.001, -88.0, -87.999],
            [-10.0, -5.0001, 0.0001, 4.9999, 10.5, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ),
        // 3. All NEG_INFINITY m_block
        (
            [1.0, -2.0, f32::NEG_INFINITY, 4.0, 5.0, -6.0, 7.0, 8.0],
            [f32::NEG_INFINITY; 8],
            [1.1, 2.2, 0.0, 4.4, 5.5, 6.6, 7.7, 8.8],
        ),
        // 4. All NEG_INFINITY m_prev (first tile)
        (
            [f32::NEG_INFINITY; 8],
            [-100.0, -1.0, 0.0, 1.0, 100.0, f32::NEG_INFINITY, -0.5, 3.25],
            [0.0; 8],
        ),
        // 5. Large negative diffs and small positive diffs
        (
            [-100.0, -50.0, -20.0, 0.0, 10.0, 20.0, -90.0, -1.0],
            [-12.0, 37.5, 68.0, 87.999, 98.0, 108.5, -2.5, 86.5],
            [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
        ),
    ];

    for actual_br in 1..=8 {
        for (case_idx, &(mp0, mb, dr0)) in edge_cases.iter().enumerate() {
            let mut mp_avx = mp0;
            let mut dr_avx = dr0;
            let mut alpha_avx = [-999.0f32; 8];

            let mut mp_ref = mp0;
            let mut dr_ref = dr0;
            let mut alpha_ref = [-999.0f32; 8];
            let mut mp_std = mp0;
            let mut dr_std = dr0;
            let mut alpha_std = [-999.0f32; 8];

            // SAFETY: AVX2+FMA checked above.
            unsafe {
                geru_rt::attention::compute_online_softmax_alpha_8_avx2(
                    &mut mp_avx,
                    &mb,
                    &mut dr_avx,
                    &mut alpha_avx,
                    actual_br,
                );
            }
            scalar_ref_exact_exp(&mut mp_ref, &mb, &mut dr_ref, &mut alpha_ref, actual_br, true);
            scalar_ref_exact_exp(&mut mp_std, &mb, &mut dr_std, &mut alpha_std, actual_br, false);

            for i in 0..8 {
                assert_eq!(
                    mp_avx[i].to_bits(),
                    mp_ref[i].to_bits(),
                    "m_prev mismatch case={case_idx} br={actual_br} lane={i}: {} vs {}",
                    mp_avx[i],
                    mp_ref[i]
                );
                assert!(
                    (alpha_avx[i] - alpha_ref[i]).abs() < 1e-6,
                    "alpha (fast_exp) mismatch case={case_idx} br={actual_br} lane={i}: {} vs {}",
                    alpha_avx[i],
                    alpha_ref[i]
                );
                assert!(
                    (alpha_avx[i] - alpha_std[i]).abs() < 1e-5,
                    "alpha (std exp) mismatch case={case_idx} br={actual_br} lane={i}: {} vs {}",
                    alpha_avx[i],
                    alpha_std[i]
                );
                assert!(
                    (dr_avx[i] - dr_ref[i]).abs() <= 1e-6 * dr_ref[i].abs().max(1.0),
                    "d_running mismatch case={case_idx} br={actual_br} lane={i}: {} vs {}",
                    dr_avx[i],
                    dr_ref[i]
                );
                if i >= actual_br {
                    assert_eq!(alpha_avx[i], -999.0, "inactive lane {i} mutated");
                }
            }
        }
    }

    // 6. Verify bit-exact signed-zero (+0.0 vs -0.0) and NaN safety against scalar reference.
    {
        let mut mp_avx = [0.0f32, -0.0f32, 1.0f32, f32::NAN, f32::NEG_INFINITY, 2.0f32, -1.0f32, 0.5f32];
        let mb = [-0.0f32, 0.0f32, f32::NAN, 1.0f32, f32::NAN, 3.0f32, -1.0f32, 0.5f32];
        let mut dr_avx = [1.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0];
        let mut alpha_avx = [-999.0f32; 8];

        let mut mp_ref = mp_avx;
        let mut dr_ref = dr_avx;
        let mut alpha_ref = alpha_avx;

        // SAFETY: AVX2+FMA checked above.
        unsafe {
            geru_rt::attention::compute_online_softmax_alpha_8_avx2(
                &mut mp_avx,
                &mb,
                &mut dr_avx,
                &mut alpha_avx,
                8,
            );
        }
        scalar_ref_exact_exp(&mut mp_ref, &mb, &mut dr_ref, &mut alpha_ref, 8, true);

        for i in 0..8 {
            assert_eq!(mp_avx[i].to_bits(), mp_ref[i].to_bits(), "NaN/zero m_prev bits mismatch lane={i}");
            assert_eq!(alpha_avx[i].to_bits(), alpha_ref[i].to_bits(), "NaN/zero alpha bits mismatch lane={i}");
            assert_eq!(dr_avx[i].to_bits(), dr_ref[i].to_bits(), "NaN/zero d_running bits mismatch lane={i}");
        }
    }

    // Randomized stress across 2,000 trials
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 32) as u32
    };

    for trial in 0..2000 {
        let actual_br = (next_u32() as usize % 8) + 1;
        let mut mp_avx = [0.0f32; 8];
        let mut mb = [0.0f32; 8];
        let mut dr_avx = [0.0f32; 8];
        for i in 0..8 {
            let r0 = next_u32() % 10;
            mp_avx[i] = if r0 == 0 {
                f32::NEG_INFINITY
            } else {
                ((next_u32() % 20000) as f32) * 0.01 - 100.0
            };
            let r1 = next_u32() % 10;
            mb[i] = if r1 == 0 {
                f32::NEG_INFINITY
            } else if r1 == 1 {
                mp_avx[i]
            } else {
                ((next_u32() % 20000) as f32) * 0.01 - 100.0
            };
            dr_avx[i] = if mp_avx[i] == f32::NEG_INFINITY {
                0.0
            } else {
                ((next_u32() % 1000) as f32) * 0.05 + 0.1
            };
        }
        let mp_init = mp_avx;
        let mut alpha_avx = [123.0f32; 8];
        let mut mp_ref = mp_avx;
        let mut dr_ref = dr_avx;
        let mut alpha_ref = [123.0f32; 8];
        let mut mp_std = mp_avx;
        let mut dr_std = dr_avx;
        let mut alpha_std = [123.0f32; 8];

        // SAFETY: AVX2+FMA checked above.
        unsafe {
            geru_rt::attention::compute_online_softmax_alpha_8_avx2(
                &mut mp_avx,
                &mb,
                &mut dr_avx,
                &mut alpha_avx,
                actual_br,
            );
        }
        scalar_ref_exact_exp(&mut mp_ref, &mb, &mut dr_ref, &mut alpha_ref, actual_br, true);
        scalar_ref_exact_exp(&mut mp_std, &mb, &mut dr_std, &mut alpha_std, actual_br, false);

        for i in 0..8 {
            assert_eq!(mp_avx[i].to_bits(), mp_ref[i].to_bits(), "trial={trial} lane={i}");
            assert!(
                (alpha_avx[i] - alpha_ref[i]).abs() < 1e-6,
                "trial={trial} br={actual_br} lane={i} mp0={} mb={} alpha_avx={} alpha_ref={}",
                mp_init[i],
                mb[i],
                alpha_avx[i],
                alpha_ref[i]
            );
            assert!(
                (alpha_avx[i] - alpha_std[i]).abs() < 1e-5,
                "trial={trial} br={actual_br} lane={i} mp0={} mb={} alpha_avx={} alpha_std={}",
                mp_init[i],
                mb[i],
                alpha_avx[i],
                alpha_std[i]
            );
            assert!(
                (dr_avx[i] - dr_ref[i]).abs() <= 1e-6 * dr_ref[i].abs().max(1.0),
                "trial={trial} br={actual_br} lane={i} dr_avx={} dr_ref={}",
                dr_avx[i],
                dr_ref[i]
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_hm_bf16_flash_attention_hd128_tiers_and_first_tile_peeling() {
    if !(geru_rt::kernels::has_avx512bf16()
        && geru_rt::kernels::has_avx512f()
        && geru_rt::kernels::has_avx512vl()
        && geru_rt::kernels::has_avx512bw()
        && geru_rt::kernels::has_avx512dq()
        && geru_rt::kernels::has_fma())
    {
        return;
    }

    use geru_rt::attention::{
        execute_gqa_attention_head_major_bf16_hd128, kv_hm_stride_toks,
        transpose_token_major_to_head_major,
    };

    fn f32_to_bf16_bits(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    let head_dim = 128usize;
    // Test BR_TIER 0 (gqa=1, 2), BR_TIER 1 (gqa=4), BR_TIER 2 (gqa=8), and short/multi-tile seq_len (16, 40, 80)
    for &(seq_len, n_heads, n_kv_heads, is_causal) in &[
        (16usize, 4usize, 4usize, true),
        (40usize, 8usize, 4usize, true),
        (40usize, 8usize, 2usize, true),
        (80usize, 16usize, 2usize, true),
        (80usize, 16usize, 2usize, false),
    ] {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let kv_stride = kv_hm_stride_toks(seq_len);

        let q_bf16: Vec<u16> = (0..seq_len * q_dim)
            .map(|i| f32_to_bf16_bits(((i * 17 + 3) % 97) as f32 * 0.02 - 0.95))
            .collect();
        let k_bf16_tm: Vec<u16> = (0..seq_len * kv_dim)
            .map(|i| f32_to_bf16_bits(((i * 23 + 5) % 101) as f32 * 0.02 - 0.95))
            .collect();
        let v_f32_tm: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i * 29 + 7) % 103) as f32 * 0.02 - 0.95)
            .collect();

        let q_f32: Vec<f32> = q_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let k_f32_tm: Vec<f32> = k_bf16_tm.iter().map(|&b| bf16_to_f32(b)).collect();

        let mut k_hm_bf16 = vec![0u16; n_kv_heads * kv_stride * head_dim];
        for kv_h in 0..n_kv_heads {
            for p in 0..seq_len {
                let src = p * kv_dim + kv_h * head_dim;
                let dst = (kv_h * kv_stride + p) * head_dim;
                k_hm_bf16[dst..dst + head_dim].copy_from_slice(&k_bf16_tm[src..src + head_dim]);
            }
        }
        let mut v_hm_f32 = vec![0.0f32; n_kv_heads * kv_stride * head_dim];
        transpose_token_major_to_head_major(
            &v_f32_tm,
            &mut v_hm_f32,
            seq_len,
            n_kv_heads,
            head_dim,
            kv_stride,
        );

        let mask = if is_causal {
            AttentionMask::Causal
        } else {
            AttentionMask::Bidirectional
        };

        let mut out_hm = vec![0.0f32; seq_len * q_dim];
        execute_gqa_attention_head_major_bf16_hd128(
            &q_bf16,
            &k_hm_bf16,
            &v_hm_f32,
            seq_len,
            seq_len,
            n_heads,
            n_kv_heads,
            &mask,
            None,
            &mut out_hm,
            2,
        )
        .unwrap();

        let mut out_ref = vec![0.0f32; seq_len * q_dim];
        execute_gqa_attention(
            &q_f32,
            &k_f32_tm,
            &v_f32_tm,
            seq_len,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &mask,
            &mut out_ref,
            true,
        )
        .unwrap();

        for i in 0..out_hm.len() {
            let diff = (out_hm[i] - out_ref[i]).abs();
            assert!(
                diff < 1e-4,
                "HM-BF16 hd128 mismatch (seq={seq_len} h={n_heads} kvh={n_kv_heads} causal={is_causal}) at {i}: {} vs {} (diff={diff})",
                out_hm[i],
                out_ref[i]
            );
        }
    }
}

#[test]
fn test_branched_causal_multiblock_tiled_equivalence() {
    let _env_guard = BF16_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("GERU_BF16_ATTN", "0");

    let seq_len = 80;
    let n_heads = 8;
    let n_kv_heads = 2;
    let head_dim = 64;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let q: Vec<f32> = (0..seq_len * q_dim)
        .map(|i| ((i * 11 + 3) % 89) as f32 * 0.02 - 0.88)
        .collect();
    let k: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i * 13 + 5) % 97) as f32 * 0.02 - 0.96)
        .collect();
    let v: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i * 17 + 7) % 101) as f32 * 0.02 - 1.0)
        .collect();

    // Place virtual EOS boundaries across multiple 32-token tiles, including tile edges 31, 32, 63, 64, 79
    let mask = AttentionMask::BranchedCausal {
        chunk_eos_positions: vec![0, 5, 31, 32, 47, 63, 64, 79],
    };

    let mut out_tiled = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q,
        &k,
        &v,
        seq_len,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_tiled,
        false,
    )
    .unwrap();

    let mut out_ref = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q,
        &k,
        &v,
        seq_len,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &mask,
        &mut out_ref,
        true,
    )
    .unwrap();

    std::env::remove_var("GERU_BF16_ATTN");

    for i in 0..out_ref.len() {
        let diff = (out_tiled[i] - out_ref[i]).abs();
        assert!(
            diff < 1e-4,
            "BranchedCausal multiblock mismatch at {i}: tiled={}, ref={}, diff={diff}",
            out_tiled[i],
            out_ref[i]
        );
    }
}

#[test]
fn test_online_softmax_all_neg_inf_interior_and_boundary() {
    // 1. Always validate online softmax / GQA attention with extreme opposing Q/K that
    //    produce `-inf` scores across a full 32-key interior tile (no NaNs, finite output).
    let seq_len = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut q_f32 = vec![0.0f32; seq_len * q_dim];
    let mut k_f32 = vec![0.0f32; seq_len * kv_dim];
    let v_f32: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i * 19 + 3) % 73) as f32 * 0.01 - 0.35)
        .collect();

    // First 32 keys (interior tile) produce `-inf` dot product for head 0 via 1e20 * (-1e20),
    // while keys 32..64 produce finite scores (`0.0`). Other heads stay finite throughout.
    for p in 0..seq_len {
        q_f32[p * q_dim] = 1.0e20;
        for h in 1..n_heads {
            for d in 0..head_dim {
                q_f32[p * q_dim + h * head_dim + d] = ((p + h + d) % 13) as f32 * 0.05;
            }
        }
        for kv in 0..n_kv_heads {
            if p < 32 {
                k_f32[p * kv_dim + kv * head_dim] = -1.0e20;
            } else {
                for d in 1..head_dim {
                    k_f32[p * kv_dim + kv * head_dim + d] = ((p + kv + d) % 11) as f32 * 0.03;
                }
            }
        }
    }

    let mut out_tiled = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q_f32,
        &k_f32,
        &v_f32,
        seq_len,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Bidirectional,
        &mut out_tiled,
        false,
    )
    .unwrap();
    let mut out_scalar = vec![0.0f32; seq_len * q_dim];
    execute_gqa_attention(
        &q_f32,
        &k_f32,
        &v_f32,
        seq_len,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        &AttentionMask::Bidirectional,
        &mut out_scalar,
        true,
    )
    .unwrap();
    for i in 0..out_tiled.len() {
        assert!(out_tiled[i].is_finite(), "non-finite tiled output at {i}: {}", out_tiled[i]);
        assert!(out_scalar[i].is_finite(), "non-finite scalar output at {i}: {}", out_scalar[i]);
        assert!(
            (out_tiled[i] - out_scalar[i]).abs() < 1e-4,
            "all-neg-inf interior GQA mismatch at {i}: {} vs {}",
            out_tiled[i],
            out_scalar[i]
        );
    }

    // 2. When AVX-512 is present, directly verify `online_softmax_update_br_bc32_avx512`
    //    and `execute_gqa_attention_head_major_bf16_hd128` on all-`-inf` tiles.
    #[cfg(target_arch = "x86_64")]
    if geru_rt::kernels::has_avx512f()
        && geru_rt::kernels::has_avx512vl()
        && geru_rt::kernels::has_avx512bw()
        && geru_rt::kernels::has_avx512dq()
        && geru_rt::kernels::has_fma()
    {
        let mut scores = [[f32::NEG_INFINITY; 32]; 8];
        for j in 0..32 {
            scores[1][j] = (j as f32) * 0.05 - 0.5;
            scores[3][j] = -1.0;
        }
        let valid_lens = [32usize; 8];
        let mut m_running = [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.5, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0];
        let mut d_running = [0.0f32, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut p_out = [[999.0f32; 32]; 8];
        let mut alpha_out = [0.0f32; 8];
        unsafe {
            geru_rt::attention::online_softmax_update_br_bc32_avx512(
                &scores,
                &valid_lens,
                4,
                &mut m_running,
                &mut d_running,
                &mut p_out,
                &mut alpha_out,
            );
        }
        // Row 0 & Row 2 had all -inf scores -> p_out zeroed, alpha_out == 1.0, no NaNs.
        assert_eq!(alpha_out[0], 1.0);
        assert_eq!(alpha_out[2], 1.0);
        assert_eq!(m_running[0], f32::NEG_INFINITY);
        assert_eq!(d_running[0], 0.0);
        assert_eq!(m_running[2], 0.5);
        assert_eq!(d_running[2], 2.5);
        assert!(p_out[0].iter().all(|&x| x == 0.0));
        assert!(p_out[2].iter().all(|&x| x == 0.0));
        assert!(p_out[1].iter().all(|&x| x.is_finite() && x > 0.0));

        if geru_rt::kernels::has_avx512bf16() {
            use geru_rt::attention::{
                execute_gqa_attention_head_major_bf16_hd128, kv_hm_stride_toks,
                transpose_token_major_to_head_major,
            };
            let q_bf16: Vec<u16> = q_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            let k_bf16_tm: Vec<u16> = k_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            let kv_stride = kv_hm_stride_toks(seq_len);
            let mut k_hm_bf16 = vec![0u16; n_kv_heads * kv_stride * head_dim];
            for kv_h in 0..n_kv_heads {
                for p in 0..seq_len {
                    let src = p * kv_dim + kv_h * head_dim;
                    let dst = (kv_h * kv_stride + p) * head_dim;
                    k_hm_bf16[dst..dst + head_dim].copy_from_slice(&k_bf16_tm[src..src + head_dim]);
                }
            }
            let mut v_hm_f32 = vec![0.0f32; n_kv_heads * kv_stride * head_dim];
            transpose_token_major_to_head_major(
                &v_f32, &mut v_hm_f32, seq_len, n_kv_heads, head_dim, kv_stride,
            );
            let mut out_hm = vec![0.0f32; seq_len * q_dim];
            execute_gqa_attention_head_major_bf16_hd128(
                &q_bf16,
                &k_hm_bf16,
                &v_hm_f32,
                seq_len,
                seq_len,
                n_heads,
                n_kv_heads,
                &AttentionMask::Bidirectional,
                None,
                &mut out_hm,
                2,
            )
            .unwrap();
            for i in 0..out_hm.len() {
                assert!(out_hm[i].is_finite(), "HM-BF16 all-neg-inf output non-finite at {i}");
                assert!(
                    (out_hm[i] - out_scalar[i]).abs() < 1e-3,
                    "HM-BF16 all-neg-inf mismatch at {i}: {} vs {}",
                    out_hm[i],
                    out_scalar[i]
                );
            }
        }
    }
}



