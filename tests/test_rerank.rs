//! # Integration Tests for Stage-2 Cross-Encoder Reranker & Token Attribution
//!
//! Validates:
//! 1. `compute_rerank_probability` numerical stability (equal logits = 0.5, large positive z_yes -> 1.0, large negative -> 0.0).
//! 2. `evaluate_candidate_logits` with synthetic weights (F32 & F16) and bounds checks.
//! 3. Token attribution pairing, sink-debiased score extraction, and strict sum normalization (`sum(alpha_t) = 1.0`).
//! 4. `RerankerScorer` integration and `RerankResult` metadata.

use geru_rt::error::GeruError;
use geru_rt::quant::f32_to_f16;
use geru_rt::rerank::{
    compute_rerank_probability, evaluate_candidate_logits, extract_document_attributions,
    pair_token_attributions, RerankResult, RerankerScorer,
};
use geru_rt::tokenizer::GgufTokenizer;
use geru_rt::types::GgmlType;

// 1. Numerical Stability of Calibrated Binary Rerank Probability

#[test]
fn test_compute_rerank_probability_numerical_stability() {
    // 1. Exactly equal logits must produce 0.5
    assert_eq!(compute_rerank_probability(0.0, 0.0), 0.5);
    assert_eq!(compute_rerank_probability(10.0, 10.0), 0.5);
    assert_eq!(compute_rerank_probability(-42.0, -42.0), 0.5);
    assert_eq!(compute_rerank_probability(1234.5, 1234.5), 0.5);
    assert_eq!(compute_rerank_probability(-9999.0, -9999.0), 0.5);

    // 2. Large positive z_yes must saturate to 1.0 without overflow
    let p_large_pos = compute_rerank_probability(500.0, 0.0);
    assert_eq!(p_large_pos, 1.0);
    assert_eq!(compute_rerank_probability(10000.0, -10000.0), 1.0);

    // 3. Large negative z_yes must saturate to 0.0 without underflow issues
    let p_large_neg = compute_rerank_probability(-500.0, 0.0);
    assert_eq!(p_large_neg, 0.0);
    assert_eq!(compute_rerank_probability(-10000.0, 10000.0), 0.0);

    // 4. Strict monotonicity across difference range
    let diffs = [-20.0, -10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0];
    let mut prev_p = -1.0f32;
    for &d in &diffs {
        let p = compute_rerank_probability(d, 0.0);
        assert!((0.0..=1.0).contains(&p), "Probability {} out of [0, 1]", p);
        assert!(
            p > prev_p,
            "Monotonicity failed at diff {}: p={}, prev={}",
            d,
            p,
            prev_p
        );
        prev_p = p;
    }

    // 5. Symmetry: P(z_yes, z_no) + P(z_no, z_yes) == 1.0
    for &z1 in &[-15.0, -3.2, 0.0, 4.5, 22.0] {
        for &z2 in &[-12.0, 0.0, 7.8, 19.5] {
            let p1 = compute_rerank_probability(z1, z2);
            let p2 = compute_rerank_probability(z2, z1);
            assert!(
                (p1 + p2 - 1.0).abs() < 1e-6,
                "Symmetry failed for ({}, {}): p1={}, p2={}, sum={}",
                z1,
                z2,
                p1,
                p2,
                p1 + p2
            );
        }
    }

    // 6. Safe handling of NaN and Infinities
    assert_eq!(compute_rerank_probability(f32::NAN, 1.0), 0.5);
    assert_eq!(compute_rerank_probability(1.0, f32::NAN), 0.5);
    assert_eq!(compute_rerank_probability(f32::INFINITY, 0.0), 1.0);
    assert_eq!(compute_rerank_probability(0.0, f32::INFINITY), 0.0);
    assert_eq!(compute_rerank_probability(f32::NEG_INFINITY, 0.0), 0.0);
    assert_eq!(compute_rerank_probability(f32::INFINITY, f32::INFINITY), 0.5);
}

// 2. Candidate Logit Evaluation with Synthetic Weights

#[test]
fn test_evaluate_candidate_logits_synthetic() {
    let d_model = 32;
    let vocab_size = 100;
    let yes_id = 42u32;
    let no_id = 84u32;

    // 1. Test with F32 weights
    let mut weights_f32 = vec![0.0f32; vocab_size * d_model];
    // Fill yes row with 1.5, no row with -0.5
    for c in 0..d_model {
        weights_f32[(yes_id as usize) * d_model + c] = 1.5;
        weights_f32[(no_id as usize) * d_model + c] = -0.5;
    }

    let weights_u8_f32: &[u8] = unsafe {
        std::slice::from_raw_parts(
            weights_f32.as_ptr() as *const u8,
            weights_f32.len() * std::mem::size_of::<f32>(),
        )
    };

    let final_hidden = vec![1.0f32; d_model];
    let (z_yes, z_no) = evaluate_candidate_logits(
        &final_hidden,
        weights_u8_f32,
        GgmlType::F32,
        d_model,
        yes_id,
        no_id,
    )
    .expect("Logit evaluation failed");

    // z_yes = sum(1.5 * 1.0) = 32 * 1.5 = 48.0
    // z_no = sum(-0.5 * 1.0) = 32 * -0.5 = -16.0
    assert!((z_yes - 48.0).abs() < 1e-4, "z_yes was {}", z_yes);
    assert!((z_no - (-16.0)).abs() < 1e-4, "z_no was {}", z_no);

    let score = compute_rerank_probability(z_yes, z_no);
    assert_eq!(score, 1.0, "Score should be 1.0 for massive yes logit");

    // 2. Test with F16 weights
    let mut weights_f16 = vec![0u16; vocab_size * d_model];
    for c in 0..d_model {
        weights_f16[(yes_id as usize) * d_model + c] = f32_to_f16(2.0);
        weights_f16[(no_id as usize) * d_model + c] = f32_to_f16(1.0);
    }
    let weights_u8_f16: &[u8] = unsafe {
        std::slice::from_raw_parts(
            weights_f16.as_ptr() as *const u8,
            weights_f16.len() * std::mem::size_of::<u16>(),
        )
    };

    let (z_yes_f16, z_no_f16) = evaluate_candidate_logits(
        &final_hidden,
        weights_u8_f16,
        GgmlType::F16,
        d_model,
        yes_id,
        no_id,
    )
    .expect("F16 logit evaluation failed");

    // z_yes = 32 * 2.0 = 64.0, z_no = 32 * 1.0 = 32.0
    assert!((z_yes_f16 - 64.0).abs() < 0.1);
    assert!((z_no_f16 - 32.0).abs() < 0.1);

    // 3. Test Bounds Checks
    // Out of bounds token id
    let err_oob = evaluate_candidate_logits(
        &final_hidden,
        weights_u8_f32,
        GgmlType::F32,
        d_model,
        150, // exceeds vocab_size (100)
        no_id,
    );
    assert!(matches!(err_oob, Err(GeruError::InvalidTensorBounds { .. })));

    // Short final_hidden
    let short_hidden = vec![1.0f32; d_model - 1];
    let err_short = evaluate_candidate_logits(
        &short_hidden,
        weights_u8_f32,
        GgmlType::F32,
        d_model,
        yes_id,
        no_id,
    );
    assert!(matches!(err_short, Err(GeruError::DimensionMismatch { .. })));
}

// 3. Token Attribution Pairing and Normalization (`sum(alpha_t) = 1.0`)

#[test]
fn test_token_attribution_pairing_and_normalization() {
    let tokens = ["The", " quick", " brown", " fox", " jumps"];
    let raw_weights = [0.1f32, 0.4, 0.2, 0.8, 0.5];

    let attributions = pair_token_attributions(&tokens, &raw_weights);
    assert_eq!(attributions.len(), 5);

    // Check strict normalization to 1.000000
    let sum_attrib: f32 = attributions.iter().map(|(_, w)| w).sum();
    assert!(
        (sum_attrib - 1.0).abs() < 1e-6,
        "Attribution sum was {} (expected 1.000000)",
        sum_attrib
    );
    assert_eq!(format!("{:.6}", sum_attrib), "1.000000");

    // Check proportional preservation
    // fox had highest weight (0.8 / 2.0 = 0.40)
    assert_eq!(attributions[3].0, " fox");
    assert!((attributions[3].1 - 0.40).abs() < 1e-6);

    // quick had 0.4 / 2.0 = 0.20
    assert_eq!(attributions[1].0, " quick");
    assert!((attributions[1].1 - 0.20).abs() < 1e-6);

    // Check empty inputs
    let empty_tokens: [&str; 0] = [];
    let empty_weights: [f32; 0] = [];
    assert!(pair_token_attributions(&empty_tokens, &empty_weights).is_empty());

    // Check all-zero weights fallback to uniform 1/N
    let zero_weights = [0.0f32; 4];
    let four_tokens = ["A", "B", "C", "D"];
    let uniform_attrib = pair_token_attributions(&four_tokens, &zero_weights);
    assert_eq!(uniform_attrib.len(), 4);
    for (t, w) in &uniform_attrib {
        assert!((w - 0.25).abs() < 1e-6, "Token {} weight was {}", t, w);
    }
}

#[test]
fn test_extract_document_attributions_from_sequence() {
    // Full sequence: [Sink(0), User_Header(1), Query(2..4), Doc_Header(5), Doc(6..9), Assistant(10)]
    let all_tokens = vec![
        "<|im_start|>", "user\n", "Query:", "rust", "simd\n",
        "Document:", "Galidoc", "GERu", "streams", "layers",
        "<|im_end|>\n",
    ];
    let mut all_weights = vec![0.0f32; all_tokens.len()];
    // Document tokens at indices 6..10
    all_weights[6] = 0.3;
    all_weights[7] = 0.1;
    all_weights[8] = 0.4;
    all_weights[9] = 0.2;

    let doc_attribs = extract_document_attributions(&all_tokens, &all_weights, 6..10);
    assert_eq!(doc_attribs.len(), 4);
    assert_eq!(doc_attribs[0].0, "Galidoc");
    assert_eq!(doc_attribs[1].0, "GERu");
    assert_eq!(doc_attribs[2].0, "streams");
    assert_eq!(doc_attribs[3].0, "layers");

    let sum_w: f32 = doc_attribs.iter().map(|(_, w)| w).sum();
    assert!((sum_w - 1.0).abs() < 1e-6);
    assert_eq!(format!("{:.6}", sum_w), "1.000000");

    // Out of bounds range check
    let empty = extract_document_attributions(&all_tokens, &all_weights, 50..60);
    assert!(empty.is_empty());
}

// 4. RerankerScorer and RerankResult Container

#[test]
fn test_reranker_scorer_and_result() {
    let scorer = RerankerScorer::default();
    assert_eq!(scorer.token_yes_id, RerankerScorer::DEFAULT_YES_ID);
    assert_eq!(scorer.token_no_id, RerankerScorer::DEFAULT_NO_ID);

    // Custom scorer
    let custom = RerankerScorer::new(100, 200);
    assert_eq!(custom.token_yes_id, 100);
    assert_eq!(custom.token_no_id, 200);

    // Scorer from tokenizer
    let metadata = geru_rt::gguf::GgufMetadata::default();
    let tokenizer = GgufTokenizer::from_metadata(&metadata).unwrap();
    let tok_scorer = RerankerScorer::from_tokenizer(&tokenizer);
    assert!(tok_scorer.token_yes_id > 0);
    assert!(tok_scorer.token_no_id > 0);

    // Build RerankResult
    let result = RerankResult::new(3, 0.942)
        .with_early_exit(18)
        .with_attributions(vec![
            ("semantic".to_string(), 0.6),
            ("search".to_string(), 0.4),
        ]);

    assert_eq!(result.candidate_idx, 3);
    assert_eq!(result.score, 0.942);
    assert_eq!(result.early_exited_at_layer, Some(18));
    assert!(result.token_attributions.is_some());
    let att = result.token_attributions.as_ref().unwrap();
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].0, "semantic");
    assert_eq!(att[0].1, 0.6);
}
