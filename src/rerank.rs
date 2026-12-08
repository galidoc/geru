//! # Stage-2 Cross-Encoder Reranker, Probability Calibration & Token Attribution
//!
//! Provides the `RerankerScorer` and `RerankResult` abstractions:
//! - Calibrated binary relevance probability `P(relevant | q, d) = exp(z_yes) / (exp(z_yes) + exp(z_no))` in `(0.0, 1.0)`.
//! - Numerically stable logit evaluation against vocabulary rows `output.weight[token_yes]` and `output.weight[token_no]`.
//! - Token attribution aggregation pairing document tokens with sink-debiased attention weights (`alpha_tilde_t`),
//!   normalizing so `sum(alpha_tilde_t) == 1.0`.

use crate::error::GeruError;
use crate::kernels::vec_dot;
use crate::tokenizer::GgufTokenizer;
use crate::types::GgmlType;

/// Stage-2 Cross-Encoder Rerank candidate output with calibrated score and token attributions.
#[derive(Debug, Clone, PartialEq)]
pub struct RerankResult {
    /// Index of the candidate document in the query batch
    pub candidate_idx: usize,
    /// Calibrated probability P(relevant | q, d) in (0.0, 1.0)
    pub score: f32,
    /// Layer index where early exit occurred, or None if evaluated through final layer
    pub early_exited_at_layer: Option<usize>,
    /// Sink-debiased token attribution scores over document tokens (`sum(alpha_tilde_t) == 1.0`)
    pub token_attributions: Option<Vec<(String, f32)>>,
}

impl RerankResult {
    /// Creates a new reranking result.
    pub fn new(candidate_idx: usize, score: f32) -> Self {
        Self {
            candidate_idx,
            score,
            early_exited_at_layer: None,
            token_attributions: None,
        }
    }

    /// Sets early exit layer index.
    pub fn with_early_exit(mut self, layer: usize) -> Self {
        self.early_exited_at_layer = Some(layer);
        self
    }

    /// Attaches token-level attributions.
    pub fn with_attributions(mut self, attributions: Vec<(String, f32)>) -> Self {
        self.token_attributions = Some(attributions);
        self
    }
}

/// Computes calibrated binary relevance probability from two logits:
/// `P(relevant | q, d) = exp(z_yes) / (exp(z_yes) + exp(z_no))`
///
/// Numerically stable across all floating point ranges via maximum logit subtraction.
pub fn compute_rerank_probability(z_yes: f32, z_no: f32) -> f32 {
    if z_yes.is_nan() || z_no.is_nan() {
        return 0.5;
    }
    if z_yes.is_infinite() || z_no.is_infinite() {
        return if z_yes > z_no {
            1.0
        } else if z_no > z_yes {
            0.0
        } else {
            0.5
        };
    }

    let max_z = z_yes.max(z_no);
    let exp_yes = (z_yes - max_z).exp();
    let exp_no = (z_no - max_z).exp();
    let sum = exp_yes + exp_no;
    if sum > 0.0 {
        exp_yes / sum
    } else {
        0.5
    }
}

/// Evaluates the vocabulary logits for token `"yes"` and token `"no"` by computing
/// dot-products between the final token hidden state `h` in `R^{d_model}`
/// and rows `token_yes_id` and `token_no_id` of the language model head weights.
pub fn evaluate_candidate_logits(
    final_hidden: &[f32],
    output_weight: &[u8],
    ggml_type: GgmlType,
    d_model: usize,
    token_yes_id: u32,
    token_no_id: u32,
) -> Result<(f32, f32), GeruError> {
    if final_hidden.len() < d_model {
        return Err(GeruError::DimensionMismatch {
            expected: vec![d_model as u64],
            actual: vec![final_hidden.len() as u64],
            context: "evaluate_candidate_logits: final_hidden too short".to_string(),
        });
    }

    let bytes_per_row = ggml_type
        .checked_byte_size_for_elements(d_model)
        .ok_or_else(|| {
            GeruError::Custom("evaluate_candidate_logits row_bytes overflow".to_string())
        })?;
    let yes_offset = (token_yes_id as usize)
        .checked_mul(bytes_per_row)
        .ok_or_else(|| GeruError::Custom("evaluate_candidate_logits yes_offset overflow".into()))?;
    let no_offset = (token_no_id as usize)
        .checked_mul(bytes_per_row)
        .ok_or_else(|| GeruError::Custom("evaluate_candidate_logits no_offset overflow".into()))?;
    let yes_end = yes_offset
        .checked_add(bytes_per_row)
        .ok_or_else(|| GeruError::Custom("evaluate_candidate_logits yes_end overflow".into()))?;
    let no_end = no_offset
        .checked_add(bytes_per_row)
        .ok_or_else(|| GeruError::Custom("evaluate_candidate_logits no_end overflow".into()))?;

    if yes_end > output_weight.len() {
        return Err(GeruError::InvalidTensorBounds {
            name: format!("output.weight[row_yes={}]", token_yes_id),
            offset: yes_offset as u64,
            size: bytes_per_row as u64,
            file_size: output_weight.len() as u64,
        });
    }

    if no_end > output_weight.len() {
        return Err(GeruError::InvalidTensorBounds {
            name: format!("output.weight[row_no={}]", token_no_id),
            offset: no_offset as u64,
            size: bytes_per_row as u64,
            file_size: output_weight.len() as u64,
        });
    }

    let row_yes = &output_weight[yes_offset..yes_end];
    let row_no = &output_weight[no_offset..no_end];

    let z_yes = vec_dot(row_yes, ggml_type, &final_hidden[..d_model])?;
    let z_no = vec_dot(row_no, ggml_type, &final_hidden[..d_model])?;

    Ok((z_yes, z_no))
}

/// Pairs document tokens with sink-debiased attention weights (`alpha_tilde_t`),
/// returning `Vec<(String, f32)>` normalized such that `sum(alpha_tilde_t) == 1.0`.
pub fn pair_token_attributions<S: AsRef<str>>(
    doc_tokens: &[S],
    doc_weights: &[f32],
) -> Vec<(String, f32)> {
    let n = doc_tokens.len().min(doc_weights.len());
    if n == 0 {
        return Vec::new();
    }

    let sum_w: f32 = doc_weights[..n].iter().sum();
    let mut attributions = Vec::with_capacity(n);

    if sum_w > 1e-12 {
        let inv_sum = 1.0 / sum_w;
        for i in 0..n {
            let norm_w = doc_weights[i] * inv_sum;
            attributions.push((doc_tokens[i].as_ref().to_string(), norm_w));
        }
    } else {
        // Uniform fallback if all attention was absorbed by sink
        let uniform = 1.0 / (n as f32);
        for tok in &doc_tokens[..n] {
            attributions.push((tok.as_ref().to_string(), uniform));
        }
    }

    attributions
}

/// Extracts document tokens and their sink-debiased attention weights from the full
/// prompt sequence tokens and raw attention weights across `doc_range`.
pub fn extract_document_attributions<S: AsRef<str>>(
    all_tokens: &[S],
    all_weights: &[f32],
    doc_range: std::ops::Range<usize>,
) -> Vec<(String, f32)> {
    let start = doc_range.start.min(all_tokens.len()).min(all_weights.len());
    let end = doc_range.end.min(all_tokens.len()).min(all_weights.len());
    if start >= end {
        return Vec::new();
    }

    let doc_tokens = &all_tokens[start..end];
    let doc_weights = &all_weights[start..end];
    pair_token_attributions(doc_tokens, doc_weights)
}

/// Stage-2 Cross-Encoder Reranker scorer and token attribution engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RerankerScorer {
    /// Token ID for `"yes"` in vocabulary
    pub token_yes_id: u32,
    /// Token ID for `"no"` in vocabulary
    pub token_no_id: u32,
}

impl RerankerScorer {
    /// Canonical Qwen2 / Qwen3 BPE token ID for `"yes"`.
    pub const DEFAULT_YES_ID: u32 = 9454;
    /// Canonical Qwen2 / Qwen3 BPE token ID for `"no"`.
    pub const DEFAULT_NO_ID: u32 = 2753;

    /// Creates a scorer with explicit token IDs.
    pub fn new(token_yes_id: u32, token_no_id: u32) -> Self {
        Self {
            token_yes_id,
            token_no_id,
        }
    }

    /// Discovers `"yes"` and `"no"` token IDs dynamically from `GgufTokenizer`,
    /// falling back to the canonical Qwen constants if not present.
    pub fn from_tokenizer(tokenizer: &GgufTokenizer) -> Self {
        let yes_id = tokenizer
            .token_to_id
            .get("yes")
            .or_else(|| tokenizer.token_to_id.get(" yes"))
            .or_else(|| tokenizer.token_to_id.get("Yes"))
            .or_else(|| tokenizer.token_to_id.get("Ġyes"))
            .copied()
            .unwrap_or(Self::DEFAULT_YES_ID);

        let no_id = tokenizer
            .token_to_id
            .get("no")
            .or_else(|| tokenizer.token_to_id.get(" no"))
            .or_else(|| tokenizer.token_to_id.get("No"))
            .or_else(|| tokenizer.token_to_id.get("Ġno"))
            .copied()
            .unwrap_or(Self::DEFAULT_NO_ID);

        Self {
            token_yes_id: yes_id,
            token_no_id: no_id,
        }
    }

    /// Computes calibrated probability from logits.
    #[inline]
    pub fn compute_rerank_probability(z_yes: f32, z_no: f32) -> f32 {
        compute_rerank_probability(z_yes, z_no)
    }

    /// Evaluates logits for this scorer's target tokens.
    pub fn evaluate_candidate_logits(
        &self,
        final_hidden: &[f32],
        output_weight: &[u8],
        ggml_type: GgmlType,
        d_model: usize,
    ) -> Result<(f32, f32), GeruError> {
        evaluate_candidate_logits(
            final_hidden,
            output_weight,
            ggml_type,
            d_model,
            self.token_yes_id,
            self.token_no_id,
        )
    }

    /// Directly computes the calibrated relevance score `P(relevant | q, d)` in `(0.0, 1.0)`.
    pub fn score_candidate(
        &self,
        final_hidden: &[f32],
        output_weight: &[u8],
        ggml_type: GgmlType,
        d_model: usize,
    ) -> Result<f32, GeruError> {
        let (z_yes, z_no) = self.evaluate_candidate_logits(final_hidden, output_weight, ggml_type, d_model)?;
        Ok(compute_rerank_probability(z_yes, z_no))
    }

    /// Pairs document tokens with attention weights, normalized to 1.0.
    pub fn aggregate_attributions<S: AsRef<str>>(
        &self,
        doc_tokens: &[S],
        doc_weights: &[f32],
    ) -> Vec<(String, f32)> {
        pair_token_attributions(doc_tokens, doc_weights)
    }
}

impl Default for RerankerScorer {
    fn default() -> Self {
        Self {
            token_yes_id: Self::DEFAULT_YES_ID,
            token_no_id: Self::DEFAULT_NO_ID,
        }
    }
}
