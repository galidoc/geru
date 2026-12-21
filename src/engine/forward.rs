// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Single-sequence decoder forward pass with Layer-N graph slicing.

use crate::attention::execute_gqa_attention_with_positions;
use crate::attention::{hm_bf16_hd128_supported, hm_f16_k_hd128_supported, hm_f32_hd128_supported};
#[cfg(target_arch = "x86_64")]
use crate::attention::{execute_gqa_attention_head_major_bf16_hd128, execute_gqa_attention_head_major_f16_k_hd128, execute_gqa_attention_head_major_f32_hd128};
use crate::embedding::MultiResEmbedding;
use crate::error::GeruError;
use crate::gguf::PoolingType;
use crate::kernels::fused_residual_add_rmsnorm;
use crate::kernels::fused_rmsnorm;
use crate::kernels::fused_residual_add_rmsnorm_batch;
use crate::kernels::fused_rmsnorm_batch;
use crate::telemetry::rdtsc_start;
use crate::telemetry::rdtsc_end;
use crate::telemetry::LayerCycleProfile;
use crate::types::GgmlType;

use super::config::{FlopCounter, GeruEngine, blockq8_for, rowq8_for, unified_for};
#[cfg(target_arch = "x86_64")]
use super::config::{split_normed_for_hm_bf16, split_normed_for_hm_f16, split_normed_for_hm_f32};
use super::encoder::{in_place_rms_norm};
use super::matmul_ops::{desc_uses_gpu_tc_group128, desc_uses_gpu_tc_row, evaluate_fused_swiglu_ffn_down_q8_1, evaluate_qkv_projections, fwht_128_f32_rows_in_place_mode, pair_zmm_q8_1_enabled, safe_matmul, safe_matmul_kv_pair, safe_matmul_with_q8_1};

impl GeruEngine {
    pub fn embed_tokens_with_profile_and_segments(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        force_full_final_layer: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        crate::diagnostics::set_mode_from_str("embed");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::EmbedForward);
        crate::diagnostics::set_pass_dims(token_ids.len(), 1);
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(GeruError::Custom("Empty token sequence".to_string()));
        }
        let ctx_len = self.model.hyperparams.context_length;
        if seq_len > ctx_len {
            return Err(GeruError::InvalidConfig(format!(
                "Input sequence length ({seq_len} tokens) exceeds model context_length ({ctx_len})"
            )));
        }
        if let Some(tt) = token_type_ids {
            if tt.len() != seq_len {
                return Err(GeruError::Custom(format!(
                    "token_type_ids length {} != token_ids length {}",
                    tt.len(),
                    seq_len
                )));
            }
        }
        let eff_mask = self.effective_attention_mask();
        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;

        if let Some(ref mut gpu) = self.gpu {
            gpu.set_mrl_dim(self.config.mrl_dim)?;
            let prof = crate::telemetry::is_telemetry_enabled();
            let res = gpu.embed_tokens_with_profile_and_segments(
                token_ids,
                token_type_ids,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
                &eff_mask,
                force_full_final_layer,
                prof,
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }

        if self.is_encoder_style() {
            let (emb, flops) = self.embed_tokens_encoder_cpu(token_ids, token_type_ids, &eff_mask)?;
            let profiles = vec![LayerCycleProfile::default(); self.model.layers.len()];
            return Ok((emb, flops, profiles));
        }

        // Dynamically ensure scratchpad and RoPE tape capacity
        self.ensure_cpu_scratchpad_capacity(seq_len, seq_len, seq_len, false)?;

        self.scratchpad.reset_layer_for_seq_len(seq_len, false);
        let mut flops = FlopCounter::default();

        // Every stage-boundary rdtsc in this function is gated behind the
        // deep-profiling flag so the production `embed_tokens` path (which delegates
        // here) carries zero profiling overhead. When profiling is disabled the
        // returned LayerCycleProfiles are zero-valued; callers opt in via
        // `reset_deep_profiler()` (deep profile session) or `embed_with_profile()`.
        let prof = crate::telemetry::is_telemetry_enabled();
        let bc = crate::telemetry::is_breadcrumbs_enabled();

        // Caller-side (thread 0) single-threaded stage work executed OUTSIDE
        // execute_batch_scoped would otherwise be invisible to WorkerThreadTelemetry,
        // corrupting compute_ratio_pct / effective_threads / pool_efficiency_pct.
        // Accumulate it here and flush it into telemetry[0] at the end of the pass.
        let mut caller_serial_cycles: u64 = 0;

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
        let is_last_token_pooling = self.model.hyperparams.pooling_type == PoolingType::LastToken;
        let is_cls_pooling = self.model.hyperparams.pooling_type == PoolingType::Cls;
        let is_slicable_pooling = is_last_token_pooling || is_cls_pooling;
        let num_threads = self.config.num_threads;

        // 1. Gather input token embeddings (thread-0 serial work)
        if bc {
            crate::telemetry::record_stage_breadcrumb(0, crate::telemetry::stage_ids::EMBED_GATHER);
        }
        let t_gather_0 = if prof { rdtsc_start() } else { 0 };
        self.vocab_embedder
            .gather_embeddings(
                token_ids,
                &self.mmap,
                &mut self.scratchpad.hidden,
                d_model,
            )?;
        if prof {
            caller_serial_cycles += rdtsc_end().saturating_sub(t_gather_0);
            // Record the expected touches of the embedding gather.
            let row_bytes = self
                .vocab_embedder
                .token_embd
                .ggml_type
                .byte_size_for_elements(d_model);
            self.tensor_tracker
                .record_touch("token_embd", "input_gather", row_bytes * seq_len, false);
            self.tensor_tracker.record_touch(
                "hidden",
                "input_gather",
                seq_len * d_model * std::mem::size_of::<f32>(),
                true,
            );
        }

        let hm_bf16_ok = hm_bf16_hd128_supported(
            head_dim,
            self.rope_table.head_dim,
            self.rope_table.rope_neox,
            seq_len,
            self.rope_table.max_seq_len,
            &eff_mask,
        );
        let hm_f16_k_ok = !hm_bf16_ok
            && hm_f16_k_hd128_supported(
                head_dim,
                self.rope_table.head_dim,
                self.rope_table.rope_neox,
                seq_len,
                self.rope_table.max_seq_len,
                &eff_mask,
            );
        let hm_f32_ok = !hm_bf16_ok
            && !hm_f16_k_ok
            && hm_f32_hd128_supported(
                head_dim,
                self.rope_table.head_dim,
                self.rope_table.rope_neox,
                seq_len,
                self.rope_table.max_seq_len,
                &eff_mask,
            );

        let mut profiles = Vec::with_capacity(num_layers);

        // 2. Transformer Layer Loop (l = 0..L-1)
        for l in 0..num_layers {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
            crate::diagnostics::set_layer(l.min(u16::MAX as usize) as u16);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::MmapStream);
            let layer_start = if prof { rdtsc_start() } else { 0 };
            let layer = &self.model.layers[l];
            let next_layer = self.model.layers.get(l + 1);

            if bc {
                crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::PREFETCH);
            }
            let t_pre_0 = if prof { rdtsc_start() } else { 0 };
            let guard = self
                .mmap
                .acquire_layer_guard(layer, next_layer)?;
            let t_pre_1 = if prof { rdtsc_end() } else { 0 };
            let prefetch_cycles = t_pre_1.saturating_sub(t_pre_0);
            let prefetch_pool_cycles = guard.prefetch_pool_cycles();

            // Extract weight normalization gammas
            let pinned = &self.pinned_norms[l];
            let attn_norm_gamma = &pinned.attn_norm;
            let ffn_norm_gamma = &pinned.ffn_norm;
            let q_norm_gamma = pinned.attn_q_norm.as_deref();
            let k_norm_gamma = pinned.attn_k_norm.as_deref();

            let q_bias = pinned.attn_q_bias.as_deref();
            let k_bias = pinned.attn_k_bias.as_deref();
            let v_bias = pinned.attn_v_bias.as_deref();

            let is_final_layer = l == num_layers - 1;
            let apply_n1_slicing = is_final_layer
                && is_slicable_pooling
                && !force_full_final_layer
                && seq_len > 1;

            let (attn_norm_cycles, qkv_cycles, mut rope_cycles, mut gqa_cycles, attn_out_cycles, residual_norm_cycles, ffn_cycles, ffn_residual_cycles);

            if !apply_n1_slicing {
                // Standard Multi-Token Layer Evaluation (Tokens 0..N-1)

                let u_q = layer.attn_q.as_ref().and_then(|d| unified_for(&guard, d, d_model, q_dim));
                let u_k = layer.attn_k.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let u_v = layer.attn_v.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let qkv_unified = u_q.is_some() && u_k.is_some() && u_v.is_some();

                let is_q8_0 = !qkv_unified && layer.attn_q.as_ref().map(|d| d.ggml_type == GgmlType::Q8_0).unwrap_or(false);
                let qkv_pair_eligible = !qkv_unified
                    && q_dim % 4 == 0
                    && kv_dim % 4 == 0
                    && pair_zmm_q8_1_enabled(seq_len, d_model, q_dim.max(kv_dim));
                let rq_q = if qkv_pair_eligible {
                    layer.attn_q.as_ref().and_then(|d| rowq8_for(&guard, d, d_model, q_dim, num_threads).ok().flatten())
                } else {
                    None
                };
                let rq_k = if qkv_pair_eligible {
                    layer.attn_k.as_ref().and_then(|d| rowq8_for(&guard, d, d_model, kv_dim, num_threads).ok().flatten())
                } else {
                    None
                };
                let rq_v = if qkv_pair_eligible {
                    layer.attn_v.as_ref().and_then(|d| rowq8_for(&guard, d, d_model, kv_dim, num_threads).ok().flatten())
                } else {
                    None
                };
                let has_q8 = is_q8_0 || rq_q.is_some();
                let has_requant = rq_q.is_some() || rq_k.is_some() || rq_v.is_some();
                let qkv_pair_mode = has_q8 && qkv_pair_eligible;
                let fwht_qkv = self.gpu_transform.has_hadamard_role("qkv");
                let fwht_qkv_2p = self.gpu_transform.has_hadamard_2pass_role("qkv");
                let qkv_prequant = qkv_pair_mode && !fwht_qkv;

                // (a) Pre-Attention RMSNorm (Batch Parallelized across tokens)
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ATTN_NORM);
                }
                let t_norm_0 = if prof { rdtsc_start() } else { 0 };
                if qkv_unified {
                    crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        attn_norm_gamma,
                        eps,
                        fwht_qkv,
                        fwht_qkv_2p,
                        &mut self.unified_scratch,
                        seq_len,
                        d_model,
                        num_threads,
                    )?;
                } else if qkv_prequant {
                    let padded_len = seq_len.div_ceil(8) * 8;
                    let n_blocks_per_tok = d_model.div_ceil(32);
                    let n_pairs_total = (padded_len / 2) * n_blocks_per_tok;
                    if self.q8_1_pair_scratch.len() < n_pairs_total {
                        self.q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
                    }
                    if has_requant && self.scratchpad.corr_scratch.len() < padded_len {
                        self.scratchpad.corr_scratch.resize(padded_len, 0.0);
                    }
                    crate::kernels::fused_rmsnorm_and_quantize_pairs_batch(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        attn_norm_gamma,
                        eps,
                        None,
                        &mut self.q8_1_pair_scratch[..n_pairs_total],
                        if has_requant { Some(&mut self.scratchpad.corr_scratch[..padded_len]) } else { None },
                        d_model,
                        num_threads,
                    )?;
                } else {
                    self.scratchpad.ensure_normed_capacity(seq_len);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                        fwht_qkv,
                        fwht_qkv_2p,
                    );
                }
                flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
                let t_norm_1 = if prof { rdtsc_end() } else { 0 };
                attn_norm_cycles = t_norm_1.saturating_sub(t_norm_0);

                // (b) Q, K, V Projections
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::QKV);
                }
                let t_qkv_0 = if prof { rdtsc_start() } else { 0 };
                if qkv_unified {
                    crate::kernels::matmul_fused_qkv_unified_i8_row(
                        u_q.as_deref().unwrap(),
                        u_k.as_deref().unwrap(),
                        u_v.as_deref().unwrap(),
                        &self.unified_scratch,
                        seq_len,
                        &mut self.scratchpad.q_buf[..seq_len * q_dim],
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        &mut self.scratchpad.v_cache[..seq_len * kv_dim],
                        q_bias,
                        k_bias,
                        v_bias,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (seq_len as u64) * ((q_dim + 2 * kv_dim) as u64) * (d_model as u64);
                } else {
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
                        qkv_prequant,
                    )?;
                }

                // Q/K/V biases are fused into the projection GEMM epilogue by
                // evaluate_qkv_projections; no separate scalar bias sweep needed.
                let t_qkv_1 = if prof { rdtsc_end() } else { 0 };
                qkv_cycles = t_qkv_1.saturating_sub(t_qkv_0);

                // (c) Per-head QK-Norm + RoPE + (d) Grouped-Query Attention (GQA)

                #[cfg(target_arch = "x86_64")]
                let ran_hm_fast = if hm_bf16_ok {
                    if let Some((v_hm_f32, k_hm_bf16, q_bf16)) =
                        split_normed_for_hm_bf16(&mut self.scratchpad.normed, seq_len, seq_len, q_dim, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ROPE);
                        }
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_qkv_rope_and_pack_head_major_bf16(
                            &self.scratchpad.q_buf[..seq_len * q_dim],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            q_bf16,
                            k_hm_bf16,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            0,
                            num_threads,
                        )?;
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::GQA_ATTENTION);
                        }
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_bf16_hd128(
                            q_bf16,
                            k_hm_bf16,
                            v_hm_f32,
                            seq_len,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            None,
                            &mut self.scratchpad.attn_out[..seq_len * q_dim],
                            num_threads,
                        )?;
                        let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                        flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else if hm_f16_k_ok {
                    if let Some((v_hm_f32, k_hm_f16)) =
                        split_normed_for_hm_f16(&mut self.scratchpad.normed, seq_len, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ROPE);
                        }
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_q_rope_and_pack_kv_head_major_f16_k(
                            &mut self.scratchpad.q_buf[..seq_len * q_dim],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            k_hm_f16,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            0,
                            num_threads,
                        )?;
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::GQA_ATTENTION);
                        }
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_f16_k_hd128(
                            &self.scratchpad.q_buf[..seq_len * q_dim],
                            k_hm_f16,
                            v_hm_f32,
                            seq_len,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            None,
                            &mut self.scratchpad.attn_out[..seq_len * q_dim],
                            num_threads,
                        )?;
                        let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                        flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else if hm_f32_ok {
                    if let Some((v_hm_f32, k_hm_f32)) =
                        split_normed_for_hm_f32(&mut self.scratchpad.normed, seq_len, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ROPE);
                        }
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_q_rope_and_pack_kv_head_major_f32(
                            &mut self.scratchpad.q_buf[..seq_len * q_dim],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            k_hm_f32,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            0,
                            num_threads,
                        )?;
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        if bc {
                            crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::GQA_ATTENTION);
                        }
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_f32_hd128(
                            &self.scratchpad.q_buf[..seq_len * q_dim],
                            k_hm_f32,
                            v_hm_f32,
                            seq_len,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            None,
                            &mut self.scratchpad.attn_out[..seq_len * q_dim],
                            num_threads,
                        )?;
                        let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                        flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else {
                    rope_cycles = 0;
                    gqa_cycles = 0;
                    false
                };
                #[cfg(not(target_arch = "x86_64"))]
                let ran_hm_fast = {
                    let _ = (hm_bf16_ok, hm_f16_k_ok, hm_f32_ok);
                    rope_cycles = 0;
                    gqa_cycles = 0;
                    false
                };

                if !ran_hm_fast {
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                    if bc {
                        crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ROPE);
                    }
                    let t_rope_0 = if prof { rdtsc_start() } else { 0 };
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
                    let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                    rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                    if bc {
                        crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::GQA_ATTENTION);
                    }
                    let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                    execute_gqa_attention_with_positions(
                        &self.scratchpad.q_buf[..seq_len * q_dim],
                        &self.scratchpad.k_cache[..seq_len * kv_dim],
                        &self.scratchpad.v_cache[..seq_len * kv_dim],
                        seq_len,
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        &eff_mask,
                        None,
                        &mut self.scratchpad.attn_out[..seq_len * q_dim],
                        false,
                        num_threads,
                    )?;
                    let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                    flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);
                    let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                    gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                }

                // (e) Attention Output Projection (alias onto scratchpad.q_buf)
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::ATTN_OUT);
                }
                let t_out_0 = if prof { rdtsc_start() } else { 0 };
                let u_wo = layer.attn_output.as_ref().and_then(|d| unified_for(&guard, d, q_dim, d_model));
                let use_q_buf_for_proj = (u_wo.is_some()
                    || (qkv_pair_mode && crate::kernels::pair_q8_1_supported()))
                    && self.scratchpad.q_buf.len() >= seq_len * d_model;
                let attn_proj_dest = if use_q_buf_for_proj {
                    &mut self.scratchpad.q_buf[..seq_len * d_model]
                } else {
                    if self.attn_proj.len() < seq_len * d_model {
                        self.attn_proj.resize(seq_len * d_model, 0.0);
                    }
                    &mut self.attn_proj[..seq_len * d_model]
                };
                let fwht_wo = self.gpu_transform.has_hadamard_role("wo");
                let fwht_wo_2p = self.gpu_transform.has_hadamard_2pass_role("wo");
                if let Some(ref uw) = u_wo {
                    crate::kernels::fused_fwht_quantize_unified_row(
                        &self.scratchpad.attn_out[..seq_len * q_dim],
                        fwht_wo,
                        fwht_wo_2p,
                        &mut self.unified_scratch,
                        seq_len,
                        q_dim,
                        num_threads,
                    )?;
                    crate::kernels::matmul_unified_i8_row(
                        uw,
                        &self.unified_scratch,
                        seq_len,
                        attn_proj_dest,
                        pinned.attn_output_bias.as_deref(),
                        false,
                        None,
                        num_threads,
                    )?;
                } else {
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.attn_out[..seq_len * q_dim],
                        q_dim,
                        num_threads,
                        fwht_wo,
                        fwht_wo_2p,
                    );
                    safe_matmul(
                        &guard,
                        &layer.attn_output,
                        q_dim,
                        d_model,
                        &self.scratchpad.attn_out[..seq_len * q_dim],
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        attn_proj_dest,
                        num_threads,
                    )?;
                }
                flops.attn_out_flops +=
                    2 * (seq_len as u64) * (d_model as u64) * (q_dim as u64);
                let t_out_1 = if prof { rdtsc_end() } else { 0 };
                attn_out_cycles = t_out_1.saturating_sub(t_out_0);

                // (f) Residual Add + Pre-FFN RMSNorm
                let u_gate = layer.ffn_gate.as_ref().and_then(|d| unified_for(&guard, d, d_model, d_ffn));
                let u_up = layer.ffn_up.as_ref().and_then(|d| unified_for(&guard, d, d_model, d_ffn));
                let u_down = layer.ffn_down.as_ref().and_then(|d| unified_for(&guard, d, d_ffn, d_model));
                let ffn_post_empty = self.pinned_norms[l].ffn_post_norm.is_empty();
                let ffn_unified = u_gate.is_some()
                    && u_up.is_some()
                    && u_down.as_ref().is_some_and(|w| w.aux_kind == crate::kernels::UnifiedAuxKind::Group128I16)
                    && ffn_post_empty
                    && !layer.ffn_glu_tanh
                    && pinned.ffn_up_bias.is_none()
                    && pinned.ffn_down_bias.is_none();

                let is_ffn_q8_0 = !ffn_unified
                    && layer.ffn_up.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0)
                    && layer.ffn_gate.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0)
                    && layer.ffn_down.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0);

                let nb_model = d_model.div_ceil(32);
                let nb_ffn = d_ffn.div_ceil(32);
                let ffn_pair_mode = seq_len >= 8
                    && d_model % 32 == 0
                    && d_model % 4 == 0
                    && d_ffn % 4 == 0
                    && d_ffn % 32 == 0
                    && is_ffn_q8_0
                    && ffn_post_empty
                    && pair_zmm_q8_1_enabled(seq_len, d_model, d_ffn);
                let fwht_gate_up = self.gpu_transform.has_hadamard_role("gate_up");
                let fwht_gate_up_2p = self.gpu_transform.has_hadamard_2pass_role("gate_up");
                let has_gpu_tc_row_ffn = desc_uses_gpu_tc_row(&guard, layer.ffn_gate.as_ref())
                    || desc_uses_gpu_tc_row(&guard, layer.ffn_up.as_ref())
                    || desc_uses_gpu_tc_group128(&guard, layer.ffn_down.as_ref());
                let ffn_prequant = ffn_pair_mode && !fwht_gate_up && !has_gpu_tc_row_ffn;

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::RESIDUAL_NORM);
                }
                let t_res_0 = if prof { rdtsc_start() } else { 0 };
                if !pinned.attn_post_norm.is_empty() || (!ffn_prequant && !ffn_unified) {
                    self.scratchpad.ensure_normed_capacity(seq_len);
                }
                let attn_proj_src: &[f32] = if use_q_buf_for_proj {
                    &self.scratchpad.q_buf[..seq_len * d_model]
                } else {
                    &self.attn_proj[..seq_len * d_model]
                };
                if let Some(attn_post) = (!pinned.attn_post_norm.is_empty()).then_some(pinned.attn_post_norm.as_slice()) {
                    fused_rmsnorm_batch(
                        attn_proj_src,
                        attn_post,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::add_rows_inplace(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        &self.scratchpad.normed[..seq_len * d_model],
                        num_threads,
                    )?;
                    if ffn_unified {
                        crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                            &self.scratchpad.hidden[..seq_len * d_model],
                            &ffn_norm_gamma,
                            eps,
                            fwht_gate_up,
                            fwht_gate_up_2p,
                            &mut self.unified_scratch,
                            seq_len,
                            d_model,
                            num_threads,
                        )?;
                    } else {
                        fused_rmsnorm_batch(
                            &self.scratchpad.hidden[..seq_len * d_model],
                            &ffn_norm_gamma,
                            eps,
                            &mut self.scratchpad.normed[..seq_len * d_model],
                            d_model,
                            num_threads,
                        )?;
                        crate::kernels::fwht_128_rows_with_mode_parallel(
                            &mut self.scratchpad.normed[..seq_len * d_model],
                            d_model,
                            num_threads,
                            fwht_gate_up,
                            fwht_gate_up_2p,
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 10 * (d_model as u64);
                } else if ffn_unified {
                    crate::kernels::fused_residual_add_rmsnorm_fwht_quantize_unified_row(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        attn_proj_src,
                        &ffn_norm_gamma,
                        eps,
                        fwht_gate_up,
                        fwht_gate_up_2p,
                        &mut self.unified_scratch,
                        seq_len,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                } else if ffn_prequant {
                    let padded_rows_pair = seq_len.div_ceil(8) * 8;
                    let pairs_needed = (padded_rows_pair / 2) * (nb_model + nb_ffn);
                    if self.q8_1_pair_scratch.len() < pairs_needed {
                        self.q8_1_pair_scratch.resize(pairs_needed, crate::kernels::BlockQ8_1Pair::default());
                    }
                    let region_a_pairs_len = (padded_rows_pair / 2) * nb_model;
                    let want_bcorr = layer
                        .ffn_up
                        .as_ref()
                        .map_or(false, |u| blockq8_for(&guard, u, d_model, d_ffn).is_some());
                    let bcorr_opt = if want_bcorr {
                        let needed_bcorr = (padded_rows_pair / 8) * nb_model * 8;
                        if self.scratchpad.corr_scratch.len() < needed_bcorr {
                            self.scratchpad.corr_scratch.resize(needed_bcorr, 0.0f32);
                        }
                        Some(&mut self.scratchpad.corr_scratch[..needed_bcorr])
                    } else {
                        None
                    };
                    crate::kernels::fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        attn_proj_src,
                        &ffn_norm_gamma,
                        eps,
                        None,
                        &mut self.q8_1_pair_scratch[..region_a_pairs_len],
                        None,
                        bcorr_opt,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                } else {
                    fused_residual_add_rmsnorm_batch(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        attn_proj_src,
                        &ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                        fwht_gate_up,
                        fwht_gate_up_2p,
                    );
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                }
                let t_res_1 = if prof { rdtsc_end() } else { 0 };
                residual_norm_cycles = t_res_1.saturating_sub(t_res_0);

                // (g) SwiGLU FFN (Gate/Up GEMMs, SiLU activation, Down projection only)
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::SWIGLU_FFN);
                }
                let t_ffn_0 = if prof { rdtsc_start() } else { 0 };
                if ffn_unified {
                    crate::kernels::matmul_fused_swiglu_fwht128_unified_g128(
                        u_gate.as_deref().unwrap(),
                        u_up.as_deref().unwrap(),
                        &mut self.unified_scratch,
                        seq_len,
                        self.gpu_transform.has_hadamard_role("wdown"),
                        num_threads,
                    )?;
                    flops.ffn_flops += 4 * (seq_len as u64) * (d_ffn as u64) * (d_model as u64)
                        + (seq_len as u64) * 4 * (d_ffn as u64);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                    crate::kernels::matmul_unified_i8_g128_residual_accum(
                        u_down.as_deref().unwrap(),
                        &self.unified_scratch,
                        seq_len,
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        None,
                        true,
                        None,
                        num_threads,
                    )?;
                    flops.ffn_flops += 2 * (seq_len as u64) * (d_model as u64) * (d_ffn as u64)
                        + (seq_len as u64) * (d_model as u64);
                } else {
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
                        ffn_prequant && pinned.attn_post_norm.is_empty(),
                        self.gpu_transform.has_hadamard_role("wdown"),
                    )?;
                }
                let t_ffn_1 = if prof { rdtsc_end() } else { 0 };
                ffn_cycles = t_ffn_1.saturating_sub(t_ffn_0);
                ffn_residual_cycles = 0;

                if prof {
                    // Expected tensor touches of this layer's stages.
                    let f4 = std::mem::size_of::<f32>();
                    let tt = &self.tensor_tracker;
                    tt.record_touch("hidden", "attn_norm", seq_len * d_model * f4, false);
                    tt.record_touch("normed", "attn_norm", seq_len * d_model * f4, true);
                    tt.record_touch("normed", "qkv", seq_len * d_model * f4, false);
                    tt.record_touch("q_buf", "qkv", seq_len * q_dim * f4, true);
                    tt.record_touch("k_cache", "qkv", seq_len * kv_dim * f4, true);
                    tt.record_touch("v_cache", "qkv", seq_len * kv_dim * f4, true);
                    tt.record_touch("q_buf", "rope", seq_len * q_dim * f4, false);
                    tt.record_touch("q_buf", "rope", seq_len * q_dim * f4, true);
                    tt.record_touch("k_cache", "rope", seq_len * kv_dim * f4, false);
                    tt.record_touch("k_cache", "rope", seq_len * kv_dim * f4, true);
                    tt.record_touch("q_buf", "gqa", seq_len * q_dim * f4, false);
                    tt.record_touch("k_cache", "gqa", seq_len * kv_dim * f4, false);
                    tt.record_touch("v_cache", "gqa", seq_len * kv_dim * f4, false);
                    tt.record_touch("attn_out", "gqa", seq_len * q_dim * f4, true);
                    tt.record_touch("attn_out", "attn_out", seq_len * q_dim * f4, false);
                    tt.record_touch("attn_proj", "attn_out", seq_len * d_model * f4, true);
                    tt.record_touch("hidden", "residual_norm", seq_len * d_model * f4, false);
                    tt.record_touch("hidden", "residual_norm", seq_len * d_model * f4, true);
                    tt.record_touch("attn_proj", "residual_norm", seq_len * d_model * f4, false);
                    tt.record_touch("normed", "residual_norm", seq_len * d_model * f4, true);
                    tt.record_touch("normed", "ffn", seq_len * d_model * f4, false);
                    // No FP32 `ffn_act` staging buffer: the fused SwiGLU epilogue
                    // quantizes tile outputs straight into `q8_1_scratch` region B,
                    // which the W_down GEMM then re-reads (read bytes recorded once;
                    // region A quantize + reads are the same counter).
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        seq_len * (d_model.div_ceil(32) + d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        true,
                    );
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        seq_len * (d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        false,
                    );
                    // No `ffn_down_out` staging -- the fused W_down
                    // epilogue accumulates straight into `hidden` (read+write).
                    tt.record_touch("hidden", "ffn", seq_len * d_model * f4, false);
                    tt.record_touch("hidden", "ffn", seq_len * d_model * f4, true);
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        seq_len * (d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        false,
                    );
                }
            } else {
                // Layer L-1 Last-Token (N=1) Graph Slicing
                let p_target = if is_cls_pooling { 0 } else { seq_len - 1 };
                let u_q = layer.attn_q.as_ref().and_then(|d| unified_for(&guard, d, d_model, q_dim));
                let u_k = layer.attn_k.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let u_v = layer.attn_v.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let qkv_unified = u_q.is_some() && u_k.is_some() && u_v.is_some();
                let fwht_qkv = self.gpu_transform.has_hadamard_role("qkv");
                let fwht_qkv_2p = self.gpu_transform.has_hadamard_2pass_role("qkv");

                // 1. Compute Pre-Attn RMSNorm across all tokens 0..N-1 for K and V
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                let t_norm_0 = if prof { rdtsc_start() } else { 0 };
                if qkv_unified {
                    crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        attn_norm_gamma,
                        eps,
                        fwht_qkv,
                        fwht_qkv_2p,
                        &mut self.unified_scratch,
                        seq_len,
                        d_model,
                        num_threads,
                    )?;
                } else {
                    self.scratchpad.ensure_normed_capacity(seq_len);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..seq_len * d_model],
                        attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                        fwht_qkv,
                        fwht_qkv_2p,
                    );
                }
                flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
                let t_norm_1 = if prof { rdtsc_end() } else { 0 };
                attn_norm_cycles = t_norm_1.saturating_sub(t_norm_0);

                // 2. Compute K and V across all tokens 0..N-1 + Q ONLY for p_target
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                let t_qkv_0 = if prof { rdtsc_start() } else { 0 };
                if qkv_unified {
                    crate::kernels::matmul_fused_kv_unified_i8_row(
                        u_k.as_deref().unwrap(),
                        u_v.as_deref().unwrap(),
                        &self.unified_scratch,
                        seq_len,
                        &mut self.scratchpad.k_cache[..seq_len * kv_dim],
                        &mut self.scratchpad.v_cache[..seq_len * kv_dim],
                        k_bias,
                        v_bias,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (seq_len as u64) * (2 * kv_dim as u64) * (d_model as u64);

                    let mut q_tok_bytes = vec![0u8; d_model];
                    let (q_dx, q_u8_biased) = self.unified_scratch.extract_row_token_into(p_target, &mut q_tok_bytes);
                    crate::kernels::matmul_unified_i8_row_slices(
                        u_q.as_deref().unwrap(),
                        1,
                        1,
                        None,
                        &q_tok_bytes,
                        &[q_dx],
                        q_u8_biased,
                        &mut self.scratchpad.q_buf[..q_dim],
                        q_bias,
                        false,
                        None,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * 1 * (q_dim as u64) * (d_model as u64);
                } else {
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

                    // 4. Slicing down to N=1: Compute Q ONLY for the final token p = N-1
                    let is_q8_0 = layer.attn_q.as_ref().map_or(false, |d| {
                        d.ggml_type == GgmlType::Q8_0
                            || guard.requant().map_or(false, |c| c.contains_offset(d.abs_file_offset))
                    });
                    if is_q8_0 {
                        self.scratchpad.ensure_q8_1_capacity(1);
                    }
                    let normed_target = &self.scratchpad.normed[p_target * d_model..(p_target + 1) * d_model];
                    let q8_1_target = if is_q8_0 {
                        let nb = d_model.div_ceil(32);
                        if self.scratchpad.q8_1_scratch.len() >= nb {
                            let q_buf = &mut self.scratchpad.q8_1_scratch[..nb];
                            crate::kernels::quantize_matrix_q8_1(normed_target, d_model, q_buf, num_threads)?;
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
                        normed_target,
                        q8_1_target,
                        None,
                        &mut self.scratchpad.q_buf[..q_dim],
                        q_bias,
                        &mut self.unified_scratch,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * 1 * (q_dim as u64) * (d_model as u64);
                }
                let t_qkv_1 = if prof { rdtsc_end() } else { 0 };
                qkv_cycles = t_qkv_1.saturating_sub(t_qkv_0);

                // 3. Per-head K-Norm + RoPE(K) across all tokens 0..N-1 + Q-Norm and RoPE(Q) + 5. GQA attention
                let hm_bf16_ok = hm_bf16_hd128_supported(
                    head_dim,
                    self.rope_table.head_dim,
                    self.rope_table.rope_neox,
                    seq_len,
                    self.rope_table.max_seq_len,
                    &eff_mask,
                );
                let hm_f16_k_ok = !hm_bf16_ok
                    && hm_f16_k_hd128_supported(
                        head_dim,
                        self.rope_table.head_dim,
                        self.rope_table.rope_neox,
                        seq_len,
                        self.rope_table.max_seq_len,
                        &eff_mask,
                    );
                let hm_f32_ok = !hm_bf16_ok
                    && !hm_f16_k_ok
                    && hm_f32_hd128_supported(
                        head_dim,
                        self.rope_table.head_dim,
                        self.rope_table.rope_neox,
                        seq_len,
                        self.rope_table.max_seq_len,
                        &eff_mask,
                    );

                #[cfg(target_arch = "x86_64")]
                let ran_hm_fast = if hm_bf16_ok {
                    if let Some((v_hm_f32, k_hm_bf16, q_bf16)) =
                        split_normed_for_hm_bf16(&mut self.scratchpad.normed, 1, seq_len, q_dim, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_bf16(
                            &self.scratchpad.q_buf[..q_dim],
                            &[p_target],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            q_bf16,
                            k_hm_bf16,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            num_threads,
                        )?;
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_bf16_hd128(
                            q_bf16,
                            k_hm_bf16,
                            v_hm_f32,
                            1,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            Some(&[p_target]),
                            &mut self.scratchpad.attn_out[..q_dim],
                            num_threads,
                        )?;
                        flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else if hm_f16_k_ok {
                    if let Some((v_hm_f32, k_hm_f16)) =
                        split_normed_for_hm_f16(&mut self.scratchpad.normed, seq_len, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
                            &mut self.scratchpad.q_buf[..q_dim],
                            &[p_target],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            k_hm_f16,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            num_threads,
                        )?;
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_f16_k_hd128(
                            &self.scratchpad.q_buf[..q_dim],
                            k_hm_f16,
                            v_hm_f32,
                            1,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            Some(&[p_target]),
                            &mut self.scratchpad.attn_out[..q_dim],
                            num_threads,
                        )?;
                        flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else if hm_f32_ok {
                    if let Some((v_hm_f32, k_hm_f32)) =
                        split_normed_for_hm_f32(&mut self.scratchpad.normed, seq_len, kv_dim)
                    {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        let t_rope_0 = if prof { rdtsc_start() } else { 0 };
                        self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
                            &mut self.scratchpad.q_buf[..q_dim],
                            &[p_target],
                            &self.scratchpad.k_cache[..seq_len * kv_dim],
                            &self.scratchpad.v_cache[..seq_len * kv_dim],
                            k_hm_f32,
                            v_hm_f32,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            num_threads,
                        )?;
                        if k_norm_gamma.is_some() {
                            flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);
                        if q_norm_gamma.is_some() {
                            flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                        }
                        flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                        let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                        rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                        execute_gqa_attention_head_major_f32_hd128(
                            &self.scratchpad.q_buf[..q_dim],
                            k_hm_f32,
                            v_hm_f32,
                            1,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            &eff_mask,
                            Some(&[p_target]),
                            &mut self.scratchpad.attn_out[..q_dim],
                            num_threads,
                        )?;
                        flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);
                        let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                        gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                        true
                    } else {
                        rope_cycles = 0;
                        gqa_cycles = 0;
                        false
                    }
                } else {
                    rope_cycles = 0;
                    gqa_cycles = 0;
                    false
                };
                #[cfg(not(target_arch = "x86_64"))]
                let ran_hm_fast = {
                    let _ = (hm_bf16_ok, hm_f16_k_ok, hm_f32_ok);
                    rope_cycles = 0;
                    gqa_cycles = 0;
                    false
                };

                if !ran_hm_fast {
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                    let t_rope_0 = if prof { rdtsc_start() } else { 0 };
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

                    if let Some(ref q_gamma) = q_norm_gamma {
                        for h in 0..n_heads {
                            let q_head = &mut self.scratchpad.q_buf[h * head_dim..(h + 1) * head_dim];
                            in_place_rms_norm(q_head, q_gamma, eps);
                        }
                        flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    for h in 0..n_heads {
                        let q_head = &mut self.scratchpad.q_buf[h * head_dim..(h + 1) * head_dim];
                        self.rope_table.apply_rope(q_head, p_target, head_dim);
                    }
                    flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                    let t_rope_1 = if prof { rdtsc_end() } else { 0 };
                    rope_cycles = t_rope_1.saturating_sub(t_rope_0);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                    let t_gqa_0 = if prof { rdtsc_start() } else { 0 };
                    execute_gqa_attention_with_positions(
                        &self.scratchpad.q_buf[..q_dim],
                        &self.scratchpad.k_cache[..seq_len * kv_dim],
                        &self.scratchpad.v_cache[..seq_len * kv_dim],
                        1,
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        &eff_mask,
                        Some(&[p_target]),
                        &mut self.scratchpad.attn_out[..q_dim],
                        false,
                        num_threads,
                    )?;
                    flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);
                    let t_gqa_1 = if prof { rdtsc_end() } else { 0 };
                    gqa_cycles = t_gqa_1.saturating_sub(t_gqa_0);
                }

                // 6. AttnOutput Projection ONLY for final token (alias onto scratchpad.q_buf)
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                let t_out_0 = if prof { rdtsc_start() } else { 0 };
                let u_wo = layer.attn_output.as_ref().and_then(|d| unified_for(&guard, d, q_dim, d_model));
                let use_q_buf_for_proj = self.scratchpad.q_buf.len() >= d_model;
                {
                    let attn_proj_dest: &mut [f32] = if use_q_buf_for_proj {
                        &mut self.scratchpad.q_buf[..d_model]
                    } else {
                        if self.attn_proj.len() < d_model {
                            self.attn_proj.resize(d_model, 0.0);
                        }
                        &mut self.attn_proj[..d_model]
                    };
                    if let Some(ref uw) = u_wo {
                        crate::kernels::fused_fwht_quantize_unified_row(
                            &self.scratchpad.attn_out[..q_dim],
                            self.gpu_transform.has_hadamard_role("wo"),
                            self.gpu_transform.has_hadamard_2pass_role("wo"),
                            &mut self.unified_scratch,
                            1,
                            q_dim,
                            num_threads,
                        )?;
                        crate::kernels::matmul_unified_i8_row(
                            uw,
                            &self.unified_scratch,
                            1,
                            attn_proj_dest,
                            pinned.attn_output_bias.as_deref(),
                            false,
                            None,
                            num_threads,
                        )?;
                    } else {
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
                            attn_proj_dest,
                            num_threads,
                        )?;
                    }
                }
                flops.attn_out_flops += 2 * 1 * (d_model as u64) * (q_dim as u64);
                let t_out_1 = if prof { rdtsc_end() } else { 0 };
                attn_out_cycles = t_out_1.saturating_sub(t_out_0);

                // 7. Residual Add + Pre-FFN RMSNorm ONLY for final token
                let u_gate = layer.ffn_gate.as_ref().and_then(|d| unified_for(&guard, d, d_model, d_ffn));
                let u_up = layer.ffn_up.as_ref().and_then(|d| unified_for(&guard, d, d_model, d_ffn));
                let u_down = layer.ffn_down.as_ref().and_then(|d| unified_for(&guard, d, d_ffn, d_model));
                let ffn_unified = u_gate.is_some()
                    && u_up.is_some()
                    && u_down.as_ref().is_some_and(|w| w.aux_kind == crate::kernels::UnifiedAuxKind::Group128I16)
                    && self.pinned_norms[l].ffn_post_norm.is_empty()
                    && !layer.ffn_glu_tanh
                    && pinned.ffn_up_bias.is_none()
                    && pinned.ffn_down_bias.is_none();
                let fwht_gate_up = self.gpu_transform.has_hadamard_role("gate_up");
                let fwht_gate_up_2p = self.gpu_transform.has_hadamard_2pass_role("gate_up");

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::RESIDUAL_NORM);
                }
                let t_res_0 = if prof { rdtsc_start() } else { 0 };
                let attn_proj_src: &[f32] = if use_q_buf_for_proj {
                    &self.scratchpad.q_buf[..d_model]
                } else {
                    &self.attn_proj[..d_model]
                };
                if let Some(attn_post) = (!pinned.attn_post_norm.is_empty()).then_some(pinned.attn_post_norm.as_slice()) {
                    fused_rmsnorm(
                        attn_proj_src,
                        attn_post,
                        eps,
                        &mut self.scratchpad.normed[..d_model],
                    );
                    {
                        let hidden_target =
                            &mut self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model];
                        let delta = &self.scratchpad.normed[..d_model];
                        for i in 0..d_model {
                            hidden_target[i] += delta[i];
                        }
                    }
                    let hidden_target =
                        &self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model];
                    if ffn_unified {
                        crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                            hidden_target,
                            &ffn_norm_gamma,
                            eps,
                            fwht_gate_up,
                            fwht_gate_up_2p,
                            &mut self.unified_scratch,
                            1,
                            d_model,
                            num_threads,
                        )?;
                    } else {
                        fused_rmsnorm(
                            hidden_target,
                            &ffn_norm_gamma,
                            eps,
                            &mut self.scratchpad.normed[..d_model],
                        );
                        if fwht_gate_up {
                            fwht_128_f32_rows_in_place_mode(
                                &mut self.scratchpad.normed[..d_model],
                                d_model,
                                fwht_gate_up_2p,
                            );
                        }
                    }
                    flops.rmsnorm_flops += 10 * (d_model as u64);
                } else if ffn_unified {
                    let hidden_target =
                        &mut self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model];
                    crate::kernels::fused_residual_add_rmsnorm_fwht_quantize_unified_row(
                        hidden_target,
                        attn_proj_src,
                        &ffn_norm_gamma,
                        eps,
                        fwht_gate_up,
                        fwht_gate_up_2p,
                        &mut self.unified_scratch,
                        1,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += 5 * (d_model as u64);
                } else {
                    let hidden_target =
                        &mut self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model];
                    fused_residual_add_rmsnorm(
                        hidden_target,
                        attn_proj_src,
                        &ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..d_model],
                    );
                    if fwht_gate_up {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.normed[..d_model],
                            d_model,
                            fwht_gate_up_2p,
                        );
                    }
                    flops.rmsnorm_flops += 5 * (d_model as u64);
                }
                let t_res_1 = if prof { rdtsc_end() } else { 0 };
                residual_norm_cycles = t_res_1.saturating_sub(t_res_0);

                // 8. SwiGLU FFN ONLY for final token
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                if bc {
                    crate::telemetry::record_stage_breadcrumb(l, crate::telemetry::stage_ids::SWIGLU_FFN);
                }
                let t_ffn_0 = if prof { rdtsc_start() } else { 0 };
                if ffn_unified {
                    crate::kernels::matmul_fused_swiglu_fwht128_unified_g128(
                        u_gate.as_deref().unwrap(),
                        u_up.as_deref().unwrap(),
                        &mut self.unified_scratch,
                        1,
                        self.gpu_transform.has_hadamard_role("wdown"),
                        num_threads,
                    )?;
                    flops.ffn_flops += 4 * (d_ffn as u64) * (d_model as u64) + 4 * (d_ffn as u64);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                    crate::kernels::matmul_unified_i8_g128_residual_accum(
                        u_down.as_deref().unwrap(),
                        &self.unified_scratch,
                        1,
                        &mut self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model],
                        None,
                        true,
                        None,
                        num_threads,
                    )?;
                    flops.ffn_flops += 2 * (d_model as u64) * (d_ffn as u64) + (d_model as u64);
                } else {
                    evaluate_fused_swiglu_ffn_down_q8_1(
                        &guard,
                        layer,
                        d_model,
                        d_ffn,
                        1,
                        &self.scratchpad.normed[..d_model],
                        &mut self.scratchpad.hidden[p_target * d_model..(p_target + 1) * d_model],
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
                let t_ffn_1 = if prof { rdtsc_end() } else { 0 };
                ffn_cycles = t_ffn_1.saturating_sub(t_ffn_0);
                ffn_residual_cycles = 0;

                if prof {
                    // Expected tensor touches of the N=1 sliced final
                    // layer -- K/V stay full-sequence, Q/attn/FFN are final-token only.
                    let f4 = std::mem::size_of::<f32>();
                    let tt = &self.tensor_tracker;
                    tt.record_touch("hidden", "attn_norm", seq_len * d_model * f4, false);
                    tt.record_touch("normed", "attn_norm", seq_len * d_model * f4, true);
                    tt.record_touch("normed", "qkv", seq_len * d_model * f4, false);
                    tt.record_touch("q_buf", "qkv", q_dim * f4, true);
                    tt.record_touch("k_cache", "qkv", seq_len * kv_dim * f4, true);
                    tt.record_touch("v_cache", "qkv", seq_len * kv_dim * f4, true);
                    tt.record_touch("q_buf", "rope", q_dim * f4, false);
                    tt.record_touch("q_buf", "rope", q_dim * f4, true);
                    tt.record_touch("k_cache", "rope", seq_len * kv_dim * f4, false);
                    tt.record_touch("k_cache", "rope", seq_len * kv_dim * f4, true);
                    tt.record_touch("q_buf", "gqa", q_dim * f4, false);
                    tt.record_touch("k_cache", "gqa", seq_len * kv_dim * f4, false);
                    tt.record_touch("v_cache", "gqa", seq_len * kv_dim * f4, false);
                    tt.record_touch("attn_out", "gqa", q_dim * f4, true);
                    tt.record_touch("attn_out", "attn_out", q_dim * f4, false);
                    tt.record_touch("attn_proj", "attn_out", d_model * f4, true);
                    tt.record_touch("hidden", "residual_norm", d_model * f4, false);
                    tt.record_touch("hidden", "residual_norm", d_model * f4, true);
                    tt.record_touch("attn_proj", "residual_norm", d_model * f4, false);
                    tt.record_touch("normed", "residual_norm", d_model * f4, true);
                    tt.record_touch("normed", "ffn", d_model * f4, false);
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        (d_model.div_ceil(32) + d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        true,
                    );
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        (d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        false,
                    );
                    // No `ffn_down_out` staging -- the fused W_down
                    // epilogue accumulates straight into the final-token
                    // `hidden` row (read+write).
                    tt.record_touch("hidden", "ffn", d_model * f4, false);
                    tt.record_touch("hidden", "ffn", d_model * f4, true);
                    tt.record_touch(
                        "q8_1_scratch",
                        "ffn",
                        (d_ffn / 32) * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
                        false,
                    );
                }
            }

            // LayerWeightGuard dropped here, triggering page eviction under StrictOutOfCore
            let t_evict_0 = if prof { rdtsc_start() } else { 0 };
            drop(guard);
            let t_evict_1 = if prof { rdtsc_end() } else { 0 };
            let evict_cycles = t_evict_1.saturating_sub(t_evict_0);

            let layer_end = if prof { rdtsc_end() } else { 0 };
            let total_cycles = layer_end.saturating_sub(layer_start);

            if prof {
                // Attribute the purely caller-side (thread 0) scalar
                // stages of this layer to the pool's caller telemetry. Parallel
                // stages (qkv GEMMs, rope batch, GQA, attn_out, FFN) are already
                // accounted inside execute_batch_scoped and are not double-counted.
                caller_serial_cycles +=
                    prefetch_cycles.saturating_sub(prefetch_pool_cycles) + evict_cycles;
                // Weight streaming touches of this layer (the evict
                // record documents the unmap event; it touches no bytes itself).
                self.tensor_tracker
                    .record_touch("layer_weights", "prefetch", layer.total_bytes, false);
                self.tensor_tracker.record_touch("layer_weights", "evict", 0, false);
            }

            profiles.push(LayerCycleProfile {
                prefetch_cycles,
                attn_norm_cycles,
                qkv_cycles,
                rope_cycles,
                gqa_cycles,
                attn_out_cycles,
                ffn_cycles,
                residual_norm_cycles,
                ffn_residual_cycles,
                evict_cycles,
                total_cycles,
            });
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        if bc {
            crate::telemetry::record_stage_breadcrumb(num_layers, crate::telemetry::stage_ids::POOLING_OUTPUT_NORM);
        }
        let t_pool_0 = if prof { rdtsc_start() } else { 0 };
        let final_unnormed: &[f32] = match self.model.hyperparams.pooling_type {
            PoolingType::LastToken | PoolingType::None => {
                let p_final = seq_len - 1;
                &self.scratchpad.hidden[p_final * d_model..(p_final + 1) * d_model]
            }
            PoolingType::Cls => &self.scratchpad.hidden[0..d_model],
            PoolingType::Mean => {
                let mean_buf = if self.attn_proj.len() >= d_model {
                    &mut self.attn_proj[..d_model]
                } else {
                    &mut self.scratchpad.q_buf[..d_model]
                };
                mean_buf.fill(0.0);
                for p in 0..seq_len {
                    let h_p = &self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                    for i in 0..d_model {
                        mean_buf[i] += h_p[i];
                    }
                }
                let inv_len = 1.0 / (seq_len as f32);
                for i in 0..d_model {
                    mean_buf[i] *= inv_len;
                }
                mean_buf
            }
        };

        // 4. Apply output_norm RMSNorm
        let output_norm_gamma = &self.pinned_output_norm;
        let final_normed = &mut self.scratchpad.normed[..d_model];
        if output_norm_gamma.is_empty() {
            final_normed.copy_from_slice(final_unnormed);
        } else {
            fused_rmsnorm(final_unnormed, output_norm_gamma, eps, final_normed);
            flops.output_norm_flops += 4 * (d_model as u64);
        }
        if prof {
            caller_serial_cycles += rdtsc_end().saturating_sub(t_pool_0);
            // Expected touches of the final pooling + output_norm epilogue.
            let f4 = std::mem::size_of::<f32>();
            let pool_read = match self.model.hyperparams.pooling_type {
                PoolingType::Mean => seq_len * d_model * f4,
                _ => d_model * f4,
            };
            self.tensor_tracker.record_touch("hidden", "pooling", pool_read, false);
            self.tensor_tracker.record_touch(
                "output_norm_gamma",
                "output_norm",
                self.pinned_output_norm.len() * f4,
                false,
            );
        }

        // 5. Emit MultiResEmbedding container
        let embedding = MultiResEmbedding::from_raw_hidden(final_normed, d_mrl);

        if prof {
            // Flush the accumulated caller-side (thread 0) serial stage
            // cycles into the global pool's caller telemetry so the deep profile
            // attributes them to thread 0's active compute.
            crate::kernels::global_thread_pool().record_caller_serial_cycles(caller_serial_cycles);
        }


        if bc {
            crate::telemetry::reset_stage_breadcrumb();
        }
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((embedding, flops, profiles))
    }
}
