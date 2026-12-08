// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Cross-encoder reranking and token-level document attribution extraction.

use crate::attention::execute_gqa_attention_with_positions;
use crate::attention::AttentionMask;
use crate::error::GeruError;
use crate::kernels::fused_residual_add_rmsnorm;
use crate::kernels::fused_rmsnorm;
use crate::kernels::fused_residual_add_rmsnorm_batch;
use crate::kernels::fused_rmsnorm_batch;
use crate::rerank::extract_document_attributions;
use crate::rerank::RerankResult;
use crate::rerank::RerankerScorer;
use crate::types::GgmlType;

use super::config::{FlopCounter, GeruEngine};
use super::encoder::{in_place_rms_norm};
use super::matmul_ops::{evaluate_fused_swiglu_ffn_down_q8_1, evaluate_qkv_projections, fwht_128_f32_rows_in_place_mode, safe_matmul, safe_matmul_kv_pair, safe_matmul_with_q8_1};

impl GeruEngine {
    /// Evaluates Stage-2 Cross-Encoder reranking scores and token-level attributions.
    pub fn rerank(
        &mut self,
        instruct: &str,
        query: &str,
        docs: &[&str],
    ) -> Result<(Vec<RerankResult>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        crate::diagnostics::set_mode_from_str("rerank");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        if docs.is_empty() {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok((Vec::new(), FlopCounter::default()));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let scorer = RerankerScorer::from_tokenizer(&self.tokenizer);
        let tok_vocab = self.tokenizer.id_to_token.len();
        let scorer_ids_in_tok_vocab = self.tokenizer.is_fallback
            || tok_vocab == 0
            || ((scorer.token_yes_id as usize) < tok_vocab
                && (scorer.token_no_id as usize) < tok_vocab);
        let output_desc_opt = if scorer_ids_in_tok_vocab {
            self.model
                .global_tensors
                .output
                .clone()
                .or_else(|| self.model.global_tensors.token_embd.clone())
        } else {
            // Tiny synthetic vocabularies (e.g. 256-token MiniTest) lack "yes"/"no" tokens and are
            // smaller than Qwen's DEFAULT_YES_ID (9454); score via hidden-state fallback instead.
            None
        };

        let d_model = self.scratchpad.d_model;
        let d_ffn = self.scratchpad.d_ffn;
        let n_heads = self.scratchpad.n_heads;
        let n_kv_heads = self.scratchpad.n_kv_heads;
        let head_dim = self.scratchpad.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let eps = if self.model.hyperparams.rms_norm_eps > 0.0 {
            self.model.hyperparams.rms_norm_eps
        } else {
            1e-6
        };
        let num_layers = self.model.layers.len();
        let num_threads = self.config.num_threads;

        // 1. Tokenize all candidate documents and prepare per-candidate state
        struct RerankCandidate {
            candidate_idx: usize,
            token_ids: Vec<u32>,
            doc_range: std::ops::Range<usize>,
            hidden: Vec<f32>,
            last_layer_weights: Option<Vec<f32>>,
            score: f32,
        }

        let mut tok_candidates: Vec<(usize, Vec<u32>, std::ops::Range<usize>)> =
            Vec::with_capacity(docs.len());
        let mut max_seq_len = 0;

        let encode_special_tag = |tag: &str| -> Vec<u32> {
            if let Some(&id) = self.tokenizer.token_to_id.get(tag) {
                vec![id]
            } else {
                let mut ids = self.tokenizer.encode(tag, false);
                if self.tokenizer.add_bos_token {
                    if let Some(bos) = self.tokenizer.bos_token_id {
                        if ids.first().copied() == Some(bos) {
                            ids.remove(0);
                        }
                    }
                }
                ids
            }
        };
        let extend_ordinary_no_bos = |dst: &mut Vec<u32>, text: &str| {
            let mut ids = self.tokenizer.encode_ordinary(text, false);
            if self.tokenizer.add_bos_token {
                if let Some(bos) = self.tokenizer.bos_token_id {
                    if ids.first().copied() == Some(bos) {
                        ids.remove(0);
                    }
                }
            }
            dst.extend(ids);
        };

        let im_start_toks = encode_special_tag("<|im_start|>");
        let im_end_toks = encode_special_tag("<|im_end|>");
        let ctx_len = self.model.hyperparams.context_length;

        for (candidate_idx, &doc) in docs.iter().enumerate() {
            // Encode untrusted instruct/query/doc strictly as ordinary text tokens so
            // special-token strings inside caller text cannot inject ChatML role delimiters.
            let mut prefix_tokens = Vec::new();
            if self.tokenizer.add_bos_token {
                if let Some(bos) = self.tokenizer.bos_token_id {
                    prefix_tokens.push(bos);
                }
            }
            if !instruct.is_empty() {
                prefix_tokens.extend_from_slice(&im_start_toks);
                extend_ordinary_no_bos(&mut prefix_tokens, &format!("system\n{}", instruct));
                prefix_tokens.extend_from_slice(&im_end_toks);
                extend_ordinary_no_bos(&mut prefix_tokens, "\n");
            }
            prefix_tokens.extend_from_slice(&im_start_toks);
            extend_ordinary_no_bos(&mut prefix_tokens, &format!("user\nQuery: {}\nDocument:", query));

            let mut doc_tokens = Vec::new();
            extend_ordinary_no_bos(&mut doc_tokens, &format!(" {}", doc));

            let mut suffix_tokens = Vec::new();
            suffix_tokens.extend_from_slice(&im_end_toks);
            extend_ordinary_no_bos(&mut suffix_tokens, "\n");
            suffix_tokens.extend_from_slice(&im_start_toks);
            extend_ordinary_no_bos(&mut suffix_tokens, "assistant\n");

            let doc_start = prefix_tokens.len();
            let doc_len = doc_tokens.len();
            let doc_end = doc_start + doc_len;
            let doc_range = doc_start..doc_end;

            let mut token_ids = prefix_tokens;
            token_ids.extend(doc_tokens);
            token_ids.extend(suffix_tokens);
            let seq_len = token_ids.len();
            if seq_len == 0 {
                return Err(GeruError::Custom("Empty token sequence in rerank prompt".to_string()));
            }
            if seq_len > ctx_len {
                return Err(GeruError::InvalidConfig(format!(
                    "Rerank candidate sequence length ({seq_len} tokens) exceeds model context_length ({ctx_len})"
                )));
            }

            if seq_len > max_seq_len {
                max_seq_len = seq_len;
            }

            tok_candidates.push((candidate_idx, token_ids, doc_range));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::RerankForward);
        crate::diagnostics::set_pass_dims(max_seq_len, tok_candidates.len());
        if let Some(ref mut gpu) = self.gpu {
            let res = gpu.rerank_tokenized(
                &tok_candidates,
                &self.tokenizer,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
                &output_desc_opt,
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }

        self.ensure_cpu_scratchpad_capacity(max_seq_len, max_seq_len, max_seq_len, true)?;

        let mut total_hidden_bytes = 0u64;
        for (_, token_ids, _) in &tok_candidates {
            let cand_bytes = (token_ids.len() as u64)
                .checked_mul(d_model as u64)
                .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>() as u64))
                .ok_or_else(|| {
                    GeruError::InvalidConfig("Rerank candidate hidden buffer byte size overflow".to_string())
                })?;
            total_hidden_bytes = total_hidden_bytes.checked_add(cand_bytes).ok_or_else(|| {
                GeruError::InvalidConfig("Total rerank candidate hidden buffer byte size overflow".to_string())
            })?;
        }
        if let (Some(cap_mb), Some(plan)) =
            (self.config.effective_max_ram_mb(), self.cpu_residency.as_ref())
        {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let projected_peak = plan.estimated_peak_ram_bytes.saturating_add(total_hidden_bytes);
            if projected_peak > cap_bytes {
                return Err(GeruError::InvalidConfig(format!(
                    "Rerank candidate buffers (+{:.1} MiB) push CPU peak RAM to {:.1} MiB, exceeding --max-ram-mb {cap_mb} MiB",
                    total_hidden_bytes as f64 / (1024.0 * 1024.0),
                    projected_peak as f64 / (1024.0 * 1024.0),
                )));
            }
        }

        let mut candidates: Vec<RerankCandidate> = tok_candidates
            .into_iter()
            .map(|(candidate_idx, token_ids, doc_range)| {
                let seq_len = token_ids.len();
                RerankCandidate {
                    candidate_idx,
                    token_ids,
                    doc_range,
                    hidden: vec![0.0f32; seq_len * d_model],
                    last_layer_weights: None,
                    score: 0.5f32,
                }
            })
            .collect();

        // Gather initial token embeddings into each candidate's hidden state
        for candidate in &mut candidates {
            self.vocab_embedder.gather_embeddings(
                &candidate.token_ids,
                &self.mmap,
                &mut candidate.hidden,
                d_model,
            )?;
        }

        let mut total_flops = FlopCounter::default();

        // 2. Layer-major Transformer Loop: streams each layer from disk ONCE for all candidates
        for l in 0..num_layers {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
            crate::diagnostics::set_layer(l.min(u16::MAX as usize) as u16);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::MmapStream);
            let layer = &self.model.layers[l];
            let next_layer = self.model.layers.get(l + 1);
            let guard = self
                .mmap
                .acquire_layer_guard(layer, next_layer)?;

            let pinned = &self.pinned_norms[l];
            let attn_norm_gamma = &pinned.attn_norm;
            let ffn_norm_gamma = &pinned.ffn_norm;
            let q_norm_gamma = pinned.attn_q_norm.as_deref();
            let k_norm_gamma = pinned.attn_k_norm.as_deref();

            let q_bias = pinned.attn_q_bias.as_deref();
            let k_bias = pinned.attn_k_bias.as_deref();
            let v_bias = pinned.attn_v_bias.as_deref();

            let is_final_layer = l == num_layers - 1;

            for candidate in &mut candidates {
                let seq_len = candidate.token_ids.len();
                self.scratchpad.reset_layer_for_seq_len(seq_len, false);
                self.scratchpad.hidden[..seq_len * d_model].copy_from_slice(&candidate.hidden);

                if !is_final_layer {
                    // Parallelized over tokens
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                    self.scratchpad.ensure_normed_capacity(seq_len);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        &attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    if self.gpu_transform.has_hadamard_role("qkv") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.normed[..seq_len * d_model],
                            d_model,
                            self.gpu_transform.has_hadamard_2pass_role("qkv"),
                        );
                    }
                    total_flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);

                    // Q/K/V biases fused into the GEMM epilogue
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                    evaluate_qkv_projections(
                        &guard,
                        layer,
                        d_model,
                        q_dim,
                        kv_dim,
                        seq_len,
                        &self.scratchpad.normed[..seq_len * d_model],
                        &mut self.scratchpad.q_buf[..seq_len * q_dim],
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        &mut self.scratchpad.v_cache[..seq_len * kv_dim],
                        q_bias,
                        k_bias,
                        v_bias,
                        num_threads,
                        &mut total_flops,
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.scratchpad.corr_scratch,
                        &mut self.unified_scratch,
                        false,
                    )?;

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                    self.rope_table.apply_qk_norm_and_rope_batch(
                        &mut self.scratchpad.q_buf[..seq_len * q_dim],
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        q_norm_gamma,
                        k_norm_gamma,
                        eps,
                        num_threads,
                    )?;
                    if q_norm_gamma.is_some() {
                        total_flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    if k_norm_gamma.is_some() {
                        total_flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                    }
                    total_flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                    execute_gqa_attention_with_positions(
                        &self.scratchpad.q_buf[..seq_len * q_dim],
                        &self.scratchpad.k_cache[..seq_len * kv_dim],
                        &self.scratchpad.v_cache[..seq_len * kv_dim],
                        seq_len,
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        &AttentionMask::Causal,
                        None,
                        &mut self.scratchpad.attn_out[..seq_len * q_dim],
                        false,
                        num_threads,
                    )?;
                    let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                    total_flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                    if self.gpu_transform.has_hadamard_role("wo") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.attn_out[..seq_len * q_dim],
                            q_dim,
                            self.gpu_transform.has_hadamard_2pass_role("wo"),
                        );
                    }
                    safe_matmul(
                        &guard,
                        &layer.attn_output,
                        q_dim,
                        d_model,
                        &self.scratchpad.attn_out[..seq_len * q_dim],
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        &mut self.attn_proj[..seq_len * d_model],
                        num_threads,
                    )?;
                    total_flops.attn_out_flops += 2 * (seq_len as u64) * (d_model as u64) * (q_dim as u64);

                    // Parallelized over tokens + AVX2-vectorized
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                    self.scratchpad.ensure_normed_capacity(seq_len);
                    fused_residual_add_rmsnorm_batch(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        &self.attn_proj[..seq_len * d_model],
                        &ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    if self.gpu_transform.has_hadamard_role("gate_up") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.normed[..seq_len * d_model],
                            d_model,
                            self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                        );
                    }
                    total_flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);

                    // Fused two-stage SwiGLU + W_down (+ in-place residual).
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                    evaluate_fused_swiglu_ffn_down_q8_1(
                        &guard,
                        layer,
                        d_model,
                        d_ffn,
                        seq_len,
                        &self.scratchpad.normed[..seq_len * d_model],
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        None,
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.scratchpad.corr_scratch,
                        &mut self.unified_scratch,
                        (!self.pinned_norms[l].ffn_post_norm.is_empty()).then_some(self.pinned_norms[l].ffn_post_norm.as_slice()),
                        eps,
                        num_threads,
                        &mut total_flops,
                        false,
                        self.gpu_transform.has_hadamard_role("wdown"),
                    )?;

                    candidate.hidden.copy_from_slice(&self.scratchpad.hidden[..seq_len * d_model]);
                } else {
                    let p_last = seq_len - 1;

                    // Parallelized over tokens
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                    self.scratchpad.ensure_normed_capacity(seq_len);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        &attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    if self.gpu_transform.has_hadamard_role("qkv") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.normed[..seq_len * d_model],
                            d_model,
                            self.gpu_transform.has_hadamard_2pass_role("qkv"),
                        );
                    }
                    total_flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);

                    // K and V over the full sequence (quantize-once Q8_1 fast
                    // path + biases fused into the GEMM epilogue).
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                    safe_matmul_kv_pair(
                        &guard,
                        layer,
                        d_model,
                        kv_dim,
                        seq_len,
                        &self.scratchpad.normed[..seq_len * d_model],
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        &mut self.scratchpad.v_cache[..seq_len * kv_dim],
                        k_bias,
                        v_bias,
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        num_threads,
                        false,
                        None,
                    )?;
                    total_flops.qkv_flops += 2 * (seq_len as u64) * (2 * kv_dim as u64) * (d_model as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                    self.rope_table.apply_k_norm_and_rope_batch(
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        k_norm_gamma,
                        eps,
                        num_threads,
                    )?;
                    if k_norm_gamma.is_some() {
                        total_flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                    }
                    total_flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);

                    // Q ONLY for the final token (Q bias fused into the GEMM epilogue)
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                    let normed_last = &self.scratchpad.normed[p_last * d_model..(p_last + 1) * d_model];
                    let q8_1_last = if layer.attn_q.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0) {
                        let nb = d_model.div_ceil(32);
                        if self.scratchpad.q8_1_scratch.len() >= nb {
                            let q_buf = &mut self.scratchpad.q8_1_scratch[..nb];
                            crate::kernels::quantize_matrix_q8_1(normed_last, d_model, q_buf, num_threads)?;
                            Some(&*q_buf)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    safe_matmul_with_q8_1(
                        &guard,
                        &layer.attn_q,
                        d_model,
                        q_dim,
                        normed_last,
                        q8_1_last,
                        None,
                        &mut self.scratchpad.q_buf[..q_dim],
                        q_bias,
                        &mut self.unified_scratch,
                        num_threads,
                    )?;
                    total_flops.qkv_flops += 2 * 1 * (q_dim as u64) * (d_model as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                    if let Some(ref q_gamma) = q_norm_gamma {
                        for h in 0..n_heads {
                            let q_head = &mut self.scratchpad.q_buf[h * head_dim..(h + 1) * head_dim];
                            in_place_rms_norm(q_head, q_gamma, eps);
                        }
                        total_flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    for h in 0..n_heads {
                        let q_head = &mut self.scratchpad.q_buf[h * head_dim..(h + 1) * head_dim];
                        self.rope_table.apply_rope(q_head, p_last, head_dim);
                    }
                    total_flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                    candidate.last_layer_weights = execute_gqa_attention_with_positions(
                        &self.scratchpad.q_buf[..q_dim],
                        &self.scratchpad.k_cache[..seq_len * kv_dim],
                        &self.scratchpad.v_cache[..seq_len * kv_dim],
                        1,
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        &AttentionMask::Bidirectional,
                        Some(&[p_last]),
                        &mut self.scratchpad.attn_out[..q_dim],
                        true,
                        num_threads,
                    )?;
                    total_flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                    if self.gpu_transform.has_hadamard_role("wo") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.attn_out[..q_dim],
                            q_dim,
                            self.gpu_transform.has_hadamard_2pass_role("wo"),
                        );
                    }
                    safe_matmul(
                        &guard,
                        &layer.attn_output,
                        q_dim,
                        d_model,
                        &self.scratchpad.attn_out[..q_dim],
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        &mut self.attn_proj[..d_model],
                        num_threads,
                    )?;
                    total_flops.attn_out_flops += 2 * 1 * (d_model as u64) * (q_dim as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                    let hidden_last =
                        &mut self.scratchpad.hidden[p_last * d_model..(p_last + 1) * d_model];
                    fused_residual_add_rmsnorm(
                        hidden_last,
                        &self.attn_proj[..d_model],
                        &ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..d_model],
                    );
                    if self.gpu_transform.has_hadamard_role("gate_up") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.normed[..d_model],
                            d_model,
                            self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                        );
                    }
                    total_flops.rmsnorm_flops += 5 * (d_model as u64);

                    // Fused two-stage SwiGLU + W_down (N=1 path,
                    // in-place residual fused into the W_down epilogue).
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                    evaluate_fused_swiglu_ffn_down_q8_1(
                        &guard,
                        layer,
                        d_model,
                        d_ffn,
                        1,
                        &self.scratchpad.normed[..d_model],
                        &mut self.scratchpad.hidden[p_last * d_model..(p_last + 1) * d_model],
                        None,
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.scratchpad.corr_scratch,
                        &mut self.unified_scratch,
                        (!self.pinned_norms[l].ffn_post_norm.is_empty()).then_some(self.pinned_norms[l].ffn_post_norm.as_slice()),
                        eps,
                        num_threads,
                        &mut total_flops,
                        false,
                        self.gpu_transform.has_hadamard_role("wdown"),
                    )?;

                    let final_unnormed =
                        &self.scratchpad.hidden[p_last * d_model..(p_last + 1) * d_model];
                    let final_normed = if self.pinned_output_norm.is_empty() {
                        final_unnormed.to_vec()
                    } else if self.model.hyperparams.use_layer_norm {
                        let mut normed = final_unnormed.to_vec();
                        crate::kernels::in_place_layer_norm(
                            &mut normed,
                            &self.pinned_output_norm,
                            self.pinned_output_norm_bias.as_deref(),
                            eps,
                        );
                        total_flops.output_norm_flops += 5 * (d_model as u64);
                        normed
                    } else {
                        let mut normed = vec![0.0f32; d_model];
                        fused_rmsnorm(final_unnormed, &self.pinned_output_norm, eps, &mut normed);
                        total_flops.output_norm_flops += 4 * (d_model as u64);
                        normed
                    };

                    let mut score = 0.5f32;
                    if let Some(ref out_desc) = output_desc_opt {
                        if let Ok(slice) = self.mmap.global_tensor_slice(out_desc) {
                            if let Ok(s) =
                                scorer.score_candidate(&final_normed, slice, out_desc.ggml_type, d_model)
                            {
                                score = s;
                            }
                        }
                    } else {
                        let sum_h: f32 = final_normed.iter().sum();
                        score = (1.0 / (1.0 + (-sum_h * 0.05).exp())).clamp(0.001, 0.999);
                    }
                    candidate.score = score;
                }
            }
        }

        // 3. Assemble results and extract token attributions
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        let mut results = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let mut result = RerankResult::new(candidate.candidate_idx, candidate.score);

            if let Some(ref weights) = candidate.last_layer_weights {
                let all_tokens: Vec<String> = candidate
                    .token_ids
                    .iter()
                    .map(|&tid| self.tokenizer.decode(&[tid]))
                    .collect();
                let doc_attribs =
                    extract_document_attributions(&all_tokens, weights, candidate.doc_range);
                if !doc_attribs.is_empty() {
                    result = result.with_attributions(doc_attribs);
                }
            }

            results.push(result);
        }

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((results, total_flops))
    }
}
