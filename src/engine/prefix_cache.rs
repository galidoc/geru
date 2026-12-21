// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Pinned prefix KV cache construction, prefix-cached embedding, and late chunking.

use crate::attention::execute_gqa_attention_with_positions;
use crate::attention::AttentionMask;
use crate::batch::LateChunkPlan;
use crate::cache::PinnedPrefixKvCache;
use crate::embedding::MultiResEmbedding;
use crate::error::GeruError;
use crate::gguf::PoolingType;
use crate::kernels::fused_residual_add_rmsnorm;
use crate::kernels::fused_rmsnorm;
use crate::kernels::fused_residual_add_rmsnorm_batch;
use crate::kernels::fused_rmsnorm_batch;
use crate::types::GgmlType;

use super::config::{FlopCounter, GeruEngine};
use super::encoder::{in_place_rms_norm};
use super::matmul_ops::{evaluate_fused_swiglu_ffn_down_q8_1, evaluate_qkv_projections, fwht_128_f32_rows_in_place_mode, safe_matmul, safe_matmul_kv_pair, safe_matmul_with_q8_1};

impl GeruEngine {
    /// Pre-computes and pins the `L`-layer Key and Value tensors for static instruction prefixes.
    pub fn build_prefix_cache(
        &mut self,
        prefix_text: &str,
    ) -> Result<PinnedPrefixKvCache, GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        if matches!(
            self.model.hyperparams.pooling_type,
            PoolingType::Cls | PoolingType::Mean
        ) {
            return Err(GeruError::InvalidConfig(format!(
                "Late chunking requires LastToken or None pooling (unsupported for {:?})",
                self.model.hyperparams.pooling_type
            )));
        }
        crate::diagnostics::set_mode_from_str("embed");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let token_ids = self.tokenizer.encode(prefix_text, false);
        let prefix_len = token_ids.len();
        if prefix_len == 0 {
            return Err(GeruError::Custom("Empty prefix text".to_string()));
        }
        let ctx_len = self.model.hyperparams.context_length;
        if prefix_len > ctx_len {
            return Err(GeruError::InvalidConfig(format!(
                "Prefix sequence length ({prefix_len} tokens) exceeds model context_length ({ctx_len})"
            )));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::EmbedForward);
        crate::diagnostics::set_pass_dims(prefix_len, 1);

        if let Some(ref mut gpu) = self.gpu {
            let res = gpu.build_prefix_cache(
                prefix_text,
                &token_ids,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }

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

        self.ensure_cpu_scratchpad_capacity(prefix_len, prefix_len, prefix_len, true)?;

        self.scratchpad.reset_layer_for_seq_len(prefix_len, false);

        self.vocab_embedder
            .gather_embeddings(
                &token_ids,
                &self.mmap,
                &mut self.scratchpad.hidden[..prefix_len * d_model],
                d_model,
            )?;

        let mut cache = PinnedPrefixKvCache::new(
            prefix_text,
            &token_ids,
            num_layers,
            n_kv_heads,
            head_dim,
        );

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

            // Pre-Attn RMSNorm over prefix tokens (parallelized over tokens)
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
            self.scratchpad.ensure_normed_capacity(prefix_len);
            fused_rmsnorm_batch(
                &self.scratchpad.hidden[..prefix_len * d_model],
                &attn_norm_gamma,
                eps,
                &mut self.scratchpad.normed[..prefix_len * d_model],
                d_model,
                num_threads,
            )?;
            if self.gpu_transform.has_hadamard_role("qkv") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.normed[..prefix_len * d_model],
                    d_model,
                    self.gpu_transform.has_hadamard_2pass_role("qkv"),
                );
            }

            // Q, K, V Projections over prefix tokens using fused single-dispatch
            // QKV GEMM with quantize-once and Q/K/V biases fused into the epilogue.
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
            evaluate_qkv_projections(
                &guard,
                layer,
                d_model,
                q_dim,
                kv_dim,
                prefix_len,
                &self.scratchpad.normed[..prefix_len * d_model],
                &mut self.scratchpad.q_buf[..prefix_len * q_dim],
                &mut self.scratchpad.k_cache[..prefix_len * kv_dim],
                &mut self.scratchpad.v_cache[..prefix_len * kv_dim],
                q_bias,
                k_bias,
                v_bias,
                num_threads,
                &mut FlopCounter::default(),
                &mut self.scratchpad.q8_1_scratch,
                &mut self.q8_1_pair_scratch,
                &mut self.scratchpad.corr_scratch,
                &mut self.unified_scratch,
                false,
            )?;

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
            self.rope_table.apply_qk_norm_and_rope_batch(
                &mut self.scratchpad.q_buf[..prefix_len * q_dim],
                &mut self.scratchpad.k_cache[..prefix_len * kv_dim],
                prefix_len,
                n_heads,
                n_kv_heads,
                head_dim,
                q_norm_gamma,
                k_norm_gamma,
                eps,
                num_threads,
            )?;

            cache.store_layer_kv(
                l,
                &self.scratchpad.k_cache[..prefix_len * kv_dim],
                &self.scratchpad.v_cache[..prefix_len * kv_dim],
            )?;

            if l < num_layers - 1 {
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                execute_gqa_attention_with_positions(
                    &self.scratchpad.q_buf[..prefix_len * q_dim],
                    &self.scratchpad.k_cache[..prefix_len * kv_dim],
                    &self.scratchpad.v_cache[..prefix_len * kv_dim],
                    prefix_len,
                    prefix_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    &AttentionMask::Causal,
                    None,
                    &mut self.scratchpad.attn_out[..prefix_len * q_dim],
                    false,
                    num_threads,
                )?;

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                if self.gpu_transform.has_hadamard_role("wo") {
                    fwht_128_f32_rows_in_place_mode(
                        &mut self.scratchpad.attn_out[..prefix_len * q_dim],
                        q_dim,
                        self.gpu_transform.has_hadamard_2pass_role("wo"),
                    );
                }
                safe_matmul(
                    &guard,
                    &layer.attn_output,
                    q_dim,
                    d_model,
                    &self.scratchpad.attn_out[..prefix_len * q_dim],
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                    &mut self.attn_proj[..prefix_len * d_model],
                    num_threads,
                )?;

                // Parallelized over tokens + AVX2-vectorized
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                self.scratchpad.ensure_normed_capacity(prefix_len);
                fused_residual_add_rmsnorm_batch(
                    &mut self.scratchpad.hidden[..prefix_len * d_model],
                    &self.attn_proj[..prefix_len * d_model],
                    &ffn_norm_gamma,
                    eps,
                    &mut self.scratchpad.normed[..prefix_len * d_model],
                    d_model,
                    num_threads,
                )?;
                if self.gpu_transform.has_hadamard_role("gate_up") {
                    fwht_128_f32_rows_in_place_mode(
                        &mut self.scratchpad.normed[..prefix_len * d_model],
                        d_model,
                        self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                    );
                }

                // Fused two-stage SwiGLU + W_down.
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                evaluate_fused_swiglu_ffn_down_q8_1(
                    &guard,
                    layer,
                    d_model,
                    d_ffn,
                    prefix_len,
                    &self.scratchpad.normed[..prefix_len * d_model],
                    &mut self.scratchpad.hidden[..prefix_len * d_model],
                    None,
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.scratchpad.corr_scratch,
                    &mut self.unified_scratch,
                    (!self.pinned_norms[l].ffn_post_norm.is_empty()).then_some(self.pinned_norms[l].ffn_post_norm.as_slice()),
                    eps,
                    num_threads,
                    &mut FlopCounter::default(),
                    false,
                    self.gpu_transform.has_hadamard_role("wdown"),
                )?;
            }
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok(cache)
    }
    /// Evaluates query suffix tokens using a pinned instruction-prefix KV cache.
    pub fn embed_with_prefix_cache(
        &mut self,
        cache: &PinnedPrefixKvCache,
        suffix_text: &str,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        if matches!(
            self.model.hyperparams.pooling_type,
            PoolingType::Cls | PoolingType::Mean
        ) {
            return Err(GeruError::InvalidConfig(format!(
                "Late chunking requires LastToken or None pooling (unsupported for {:?})",
                self.model.hyperparams.pooling_type
            )));
        }
        crate::diagnostics::set_mode_from_str("embed");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let add_eos = self.tokenizer.add_eos_token
            || self.model.hyperparams.pooling_type == PoolingType::LastToken;
        let suffix_tokens = self.tokenizer.encode(suffix_text, add_eos);
        let suffix_len = suffix_tokens.len();
        if suffix_len == 0 {
            return Err(GeruError::Custom("Empty suffix text".to_string()));
        }

        let prefix_len = cache.prefix_len;
        let total_seq_len = prefix_len.checked_add(suffix_len).ok_or_else(|| {
            GeruError::InvalidConfig("Prefix + suffix token count overflow".to_string())
        })?;
        let ctx_len = self.model.hyperparams.context_length;
        if total_seq_len > ctx_len {
            return Err(GeruError::InvalidConfig(format!(
                "Prefix + suffix sequence length ({total_seq_len} tokens) exceeds model context_length ({ctx_len})"
            )));
        }
        let expected_layers = self.model.layers.len();
        let expected_kv_heads = self.model.hyperparams.head_count_kv;
        let expected_head_dim = self.model.hyperparams.head_dim;
        if cache.n_layers != expected_layers
            || cache.n_kv_heads != expected_kv_heads
            || cache.head_dim != expected_head_dim
        {
            return Err(GeruError::InvalidConfig(format!(
                "Prefix cache geometry mismatch: cache=({}, {}, {}), model=({}, {}, {})",
                cache.n_layers,
                cache.n_kv_heads,
                cache.head_dim,
                expected_layers,
                expected_kv_heads,
                expected_head_dim
            )));
        }

        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::EmbedForward);
        crate::diagnostics::set_pass_dims(total_seq_len, 1);

        if let Some(ref mut gpu) = self.gpu {
            gpu.set_mrl_dim(self.config.mrl_dim)?;
            let res = gpu.embed_with_prefix_cache(
                cache,
                &suffix_tokens,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }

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

        self.ensure_cpu_scratchpad_capacity(total_seq_len, total_seq_len, suffix_len, true)?;

        self.scratchpad.reset_layer_for_seq_len(total_seq_len, false);

        self.vocab_embedder
            .gather_embeddings(
                &suffix_tokens,
                &self.mmap,
                &mut self.scratchpad.hidden[prefix_len * d_model..total_seq_len * d_model],
                d_model,
            )?;

        let mut flops = FlopCounter::default();
        let suffix_positions: Vec<usize> = (prefix_len..total_seq_len).collect();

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

            cache.inject_into_scratchpad(l, &mut self.scratchpad)?;

            // Pre-Attn RMSNorm over the suffix tokens (parallelized over tokens)
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
            self.scratchpad.ensure_normed_capacity(total_seq_len);
            fused_rmsnorm_batch(
                &self.scratchpad.hidden[prefix_len * d_model..total_seq_len * d_model],
                &attn_norm_gamma,
                eps,
                &mut self.scratchpad.normed[prefix_len * d_model..total_seq_len * d_model],
                d_model,
                num_threads,
            )?;
            if self.gpu_transform.has_hadamard_role("qkv") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.normed[prefix_len * d_model..total_seq_len * d_model],
                    d_model,
                    self.gpu_transform.has_hadamard_2pass_role("qkv"),
                );
            }
            flops.rmsnorm_flops += (suffix_len as u64) * 4 * (d_model as u64);

            // Q, K, V Projections over the suffix tokens using fused single-dispatch
            // QKV GEMM with quantize-once and Q/K/V biases fused into the epilogue.
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
            evaluate_qkv_projections(
                &guard,
                layer,
                d_model,
                q_dim,
                kv_dim,
                suffix_len,
                &self.scratchpad.normed[prefix_len * d_model..total_seq_len * d_model],
                &mut self.scratchpad.q_buf[..suffix_len * q_dim],
                &mut self.scratchpad.k_cache[prefix_len * kv_dim..total_seq_len * kv_dim],
                &mut self.scratchpad.v_cache[prefix_len * kv_dim..total_seq_len * kv_dim],
                q_bias,
                k_bias,
                v_bias,
                num_threads,
                &mut flops,
                &mut self.scratchpad.q8_1_scratch,
                &mut self.q8_1_pair_scratch,
                &mut self.scratchpad.corr_scratch,
                &mut self.unified_scratch,
                false,
            )?;

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
            self.rope_table.apply_qk_norm_and_rope_batch_with_offset(
                &mut self.scratchpad.q_buf[..suffix_len * q_dim],
                &mut self.scratchpad.k_cache[prefix_len * kv_dim..total_seq_len * kv_dim],
                suffix_len,
                n_heads,
                n_kv_heads,
                head_dim,
                q_norm_gamma,
                k_norm_gamma,
                eps,
                prefix_len,
                num_threads,
            )?;
            if q_norm_gamma.is_some() {
                flops.rope_flops += (suffix_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
            }
            if k_norm_gamma.is_some() {
                flops.rope_flops += (suffix_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
            }
            flops.rope_flops += (suffix_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
            execute_gqa_attention_with_positions(
                &self.scratchpad.q_buf[..suffix_len * q_dim],
                &self.scratchpad.k_cache[..total_seq_len * kv_dim],
                &self.scratchpad.v_cache[..total_seq_len * kv_dim],
                suffix_len,
                total_seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                &AttentionMask::Causal,
                Some(&suffix_positions),
                &mut self.scratchpad.attn_out[..suffix_len * q_dim],
                false,
                num_threads,
            )?;
            flops.gqa_flops += (suffix_len as u64) * (total_seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
            if self.gpu_transform.has_hadamard_role("wo") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.attn_out[..suffix_len * q_dim],
                    q_dim,
                    self.gpu_transform.has_hadamard_2pass_role("wo"),
                );
            }
            safe_matmul(
                &guard,
                &layer.attn_output,
                q_dim,
                d_model,
                &self.scratchpad.attn_out[..suffix_len * q_dim],
                &mut self.scratchpad.q8_1_scratch,
                &mut self.q8_1_pair_scratch,
                &mut self.unified_scratch,
                &mut self.attn_proj[..suffix_len * d_model],
                num_threads,
            )?;
            flops.attn_out_flops += 2 * (suffix_len as u64) * (d_model as u64) * (q_dim as u64);

            // Parallelized over tokens + AVX2-vectorized; the hidden slice
            // starts at `prefix_len` while `attn_proj`/`normed` are indexed from 0.
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
            self.scratchpad.ensure_normed_capacity(suffix_len);
            fused_residual_add_rmsnorm_batch(
                &mut self.scratchpad.hidden[prefix_len * d_model..total_seq_len * d_model],
                &self.attn_proj[..suffix_len * d_model],
                &ffn_norm_gamma,
                eps,
                &mut self.scratchpad.normed[..suffix_len * d_model],
                d_model,
                num_threads,
            )?;
            if self.gpu_transform.has_hadamard_role("gate_up") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.normed[..suffix_len * d_model],
                    d_model,
                    self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                );
            }
            flops.rmsnorm_flops += (suffix_len as u64) * 5 * (d_model as u64);

            // Fused two-stage SwiGLU + W_down (+ in-place residual,
            // hidden rows start at `prefix_len`, activation rows identity).
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
            evaluate_fused_swiglu_ffn_down_q8_1(
                &guard,
                layer,
                d_model,
                d_ffn,
                suffix_len,
                &self.scratchpad.normed[..suffix_len * d_model],
                &mut self.scratchpad.hidden[prefix_len * d_model..total_seq_len * d_model],
                None,
                &mut self.scratchpad.q8_1_scratch,
                &mut self.q8_1_pair_scratch,
                &mut self.scratchpad.corr_scratch,
                &mut self.unified_scratch,
                (!self.pinned_norms[l].ffn_post_norm.is_empty()).then_some(self.pinned_norms[l].ffn_post_norm.as_slice()),
                eps,
                num_threads,
                &mut flops,
                false,
                self.gpu_transform.has_hadamard_role("wdown"),
            )?;
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        let mut final_unnormed = vec![0.0f32; d_model];
        match self.model.hyperparams.pooling_type {
            PoolingType::LastToken | PoolingType::None => {
                let p_final = total_seq_len - 1;
                final_unnormed.copy_from_slice(
                    &self.scratchpad.hidden[p_final * d_model..(p_final + 1) * d_model],
                );
            }
            PoolingType::Cls => {
                final_unnormed.copy_from_slice(&self.scratchpad.hidden[0..d_model]);
            }
            PoolingType::Mean => {
                for p in prefix_len..total_seq_len {
                    let h_p = &self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                    for i in 0..d_model {
                        final_unnormed[i] += h_p[i];
                    }
                }
                let inv_len = 1.0 / (suffix_len as f32);
                for i in 0..d_model {
                    final_unnormed[i] *= inv_len;
                }
            }
        }

        let output_norm_gamma = &self.pinned_output_norm;
        let final_normed = if output_norm_gamma.is_empty() {
            final_unnormed
        } else if self.model.hyperparams.use_layer_norm {
            let mut normed = final_unnormed;
            crate::kernels::in_place_layer_norm(
                &mut normed,
                output_norm_gamma,
                self.pinned_output_norm_bias.as_deref(),
                eps,
            );
            flops.output_norm_flops += 5 * (d_model as u64);
            normed
        } else {
            let mut normed = vec![0.0f32; d_model];
            fused_rmsnorm(&final_unnormed, output_norm_gamma, eps, &mut normed);
            flops.output_norm_flops += 4 * (d_model as u64);
            normed
        };

        let embedding = MultiResEmbedding::from_raw_hidden(&final_normed, d_mrl);
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((embedding, flops))
    }
    /// Single-pass Branched Causal Late Chunking with `N=K` graph slicing on final layer.
    pub fn embed_late_chunks(
        &mut self,
        chunks: &[&str],
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        if matches!(
            self.model.hyperparams.pooling_type,
            PoolingType::Cls | PoolingType::Mean
        ) {
            return Err(GeruError::InvalidConfig(format!(
                "Late chunking requires LastToken or None pooling (unsupported for {:?})",
                self.model.hyperparams.pooling_type
            )));
        }
        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;
        crate::diagnostics::set_mode_from_str("late_chunk");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        if chunks.is_empty() {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok((Vec::new(), FlopCounter::default()));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let plan = LateChunkPlan::plan_late_chunking(chunks, &self.tokenizer);
        let seq_len = plan.total_tokens();
        let ctx_len = self.model.hyperparams.context_length;
        if seq_len > ctx_len {
            return Err(GeruError::InvalidConfig(format!(
                "Late-chunk sequence length ({seq_len} tokens) exceeds model context_length ({ctx_len})"
            )));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LateChunkForward);
        crate::diagnostics::set_pass_dims(seq_len, plan.num_chunks);
        if let Some(ref mut gpu) = self.gpu {
            gpu.set_mrl_dim(self.config.mrl_dim)?;
            let res = gpu.embed_late_chunks(
                chunks,
                &self.tokenizer,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }

        let k_chunks = plan.num_chunks;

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

        self.ensure_cpu_scratchpad_capacity(seq_len, seq_len, seq_len, true)?;

        self.scratchpad.reset_layer_for_seq_len(seq_len, false);

        self.vocab_embedder
            .gather_embeddings(
                &plan.packed_tokens,
                &self.mmap,
                &mut self.scratchpad.hidden[..seq_len * d_model],
                d_model,
            )?;

        let mut flops = FlopCounter::default();
        let branched_mask = plan.attention_mask();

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

            if !is_final_layer {
                // Pre-Attn RMSNorm over the chunk sequence (parallelized over tokens)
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
                flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);

                // Q, K, V Projections using fused single-dispatch QKV GEMM with
                // quantize-once and Q/K/V biases fused into the epilogue.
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
                    &mut flops,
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
                    flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                }
                if k_norm_gamma.is_some() {
                    flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                }
                flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);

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
                    &branched_mask,
                    None,
                    &mut self.scratchpad.attn_out[..seq_len * q_dim],
                    false,
                    num_threads,
                )?;
                let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);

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
                flops.attn_out_flops += 2 * (seq_len as u64) * (d_model as u64) * (q_dim as u64);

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
                flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);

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
                    &mut flops,
                    false,
                    self.gpu_transform.has_hadamard_role("wdown"),
                )?;
            } else {
                // Final Layer L-1: N=K Graph Slicing
                // Pre-Attn RMSNorm over the chunk sequence (parallelized over tokens)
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
                flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);

                // K and V over the full chunk sequence (quantize-once Q8_1 fast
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
                flops.qkv_flops += 2 * (seq_len as u64) * (2 * kv_dim as u64) * (d_model as u64);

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
                    flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                }
                flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);

                let mut k_normed = vec![0.0f32; k_chunks * d_model];
                for (k, &eos_p) in plan.chunk_eos_positions.iter().enumerate() {
                    let src = &self.scratchpad.normed[eos_p * d_model..(eos_p + 1) * d_model];
                    k_normed[k * d_model..(k + 1) * d_model].copy_from_slice(src);
                }

                // Project Q for ONLY the K chunk-final tokens (Q bias fused into GEMM epilogue)
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                let q8_1_chunks = if layer.attn_q.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0) {
                    let needed = k_chunks * d_model.div_ceil(32);
                    if self.scratchpad.q8_1_scratch.len() >= needed {
                        let q_buf = &mut self.scratchpad.q8_1_scratch[..needed];
                        crate::kernels::quantize_matrix_q8_1(&k_normed, d_model, q_buf, num_threads)?;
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
                    &k_normed,
                    q8_1_chunks,
                    None,
                    &mut self.scratchpad.q_buf[..k_chunks * q_dim],
                    q_bias,
                    &mut self.unified_scratch,
                    num_threads,
                )?;
                flops.qkv_flops += 2 * (k_chunks as u64) * (q_dim as u64) * (d_model as u64);

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                for (k, &eos_p) in plan.chunk_eos_positions.iter().enumerate() {
                    if let Some(ref q_gamma) = q_norm_gamma {
                        for h in 0..n_heads {
                            let q_head = &mut self.scratchpad.q_buf
                                [k * q_dim + h * head_dim..k * q_dim + (h + 1) * head_dim];
                            in_place_rms_norm(q_head, q_gamma, eps);
                        }
                        flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    for h in 0..n_heads {
                        let q_head = &mut self.scratchpad.q_buf
                            [k * q_dim + h * head_dim..k * q_dim + (h + 1) * head_dim];
                        self.rope_table.apply_rope(q_head, eos_p, head_dim);
                    }
                    flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                }

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                execute_gqa_attention_with_positions(
                    &self.scratchpad.q_buf[..k_chunks * q_dim],
                    &self.scratchpad.k_cache[..seq_len * kv_dim],
                    &self.scratchpad.v_cache[..seq_len * kv_dim],
                    k_chunks,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    &branched_mask,
                    Some(&plan.chunk_eos_positions),
                    &mut self.scratchpad.attn_out[..k_chunks * q_dim],
                    false,
                    num_threads,
                )?;
                flops.gqa_flops += (k_chunks as u64) * (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                if self.gpu_transform.has_hadamard_role("wo") {
                    fwht_128_f32_rows_in_place_mode(
                        &mut self.scratchpad.attn_out[..k_chunks * q_dim],
                        q_dim,
                        self.gpu_transform.has_hadamard_2pass_role("wo"),
                    );
                }
                safe_matmul(
                    &guard,
                    &layer.attn_output,
                    q_dim,
                    d_model,
                    &self.scratchpad.attn_out[..k_chunks * q_dim],
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                    &mut self.attn_proj[..k_chunks * d_model],
                    num_threads,
                )?;
                flops.attn_out_flops += 2 * (k_chunks as u64) * (d_model as u64) * (q_dim as u64);

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                for (k, &eos_p) in plan.chunk_eos_positions.iter().enumerate() {
                    let h_p = &mut self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model];
                    let delta_k = &self.attn_proj[k * d_model..(k + 1) * d_model];
                    let norm_k = &mut self.scratchpad.normed[k * d_model..(k + 1) * d_model];
                    fused_residual_add_rmsnorm(h_p, delta_k, &ffn_norm_gamma, eps, norm_k);
                }
                if self.gpu_transform.has_hadamard_role("gate_up") {
                    fwht_128_f32_rows_in_place_mode(
                        &mut self.scratchpad.normed[..k_chunks * d_model],
                        d_model,
                        self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                    );
                }
                flops.rmsnorm_flops += (k_chunks as u64) * 5 * (d_model as u64);

                // Fused two-stage SwiGLU + W_down (+ in-place residual;
                // activation rows are the K chunk-final tokens normalized in
                // place, each scatter target row is exclusive).
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                evaluate_fused_swiglu_ffn_down_q8_1(
                    &guard,
                    layer,
                    d_model,
                    d_ffn,
                    k_chunks,
                    &self.scratchpad.normed[..k_chunks * d_model],
                    &mut self.scratchpad.hidden[..],
                    Some(&plan.chunk_eos_positions[..]),
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.scratchpad.corr_scratch,
                    &mut self.unified_scratch,
                    (!self.pinned_norms[l].ffn_post_norm.is_empty()).then_some(self.pinned_norms[l].ffn_post_norm.as_slice()),
                    eps,
                    num_threads,
                    &mut flops,
                    false,
                    self.gpu_transform.has_hadamard_role("wdown"),
                )?;
            }
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        let output_norm_gamma = &self.pinned_output_norm;
        let mut embeddings = Vec::with_capacity(k_chunks);

        for &eos_p in &plan.chunk_eos_positions {
            let chunk_unnormed = &self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model];
            if output_norm_gamma.is_empty() {
                embeddings.push(MultiResEmbedding::from_raw_hidden(chunk_unnormed, d_mrl));
            } else if self.model.hyperparams.use_layer_norm {
                let mut chunk_normed = chunk_unnormed.to_vec();
                crate::kernels::in_place_layer_norm(
                    &mut chunk_normed,
                    output_norm_gamma,
                    self.pinned_output_norm_bias.as_deref(),
                    eps,
                );
                flops.output_norm_flops += 5 * (d_model as u64);
                embeddings.push(MultiResEmbedding::from_raw_hidden(&chunk_normed, d_mrl));
            } else {
                let mut chunk_normed = vec![0.0f32; d_model];
                fused_rmsnorm(chunk_unnormed, output_norm_gamma, eps, &mut chunk_normed);
                flops.output_norm_flops += 4 * (d_model as u64);
                embeddings.push(MultiResEmbedding::from_raw_hidden(&chunk_normed, d_mrl));
            }
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((embeddings, flops))
    }
}
