// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Batched sequence embedding with budget-aware and layer-major fused execution.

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
use crate::types::GgmlType;

use super::config::{FlopCounter, GeruEngine, blockq8_for, rowq8_for, unified_for};
#[cfg(target_arch = "x86_64")]
use super::config::{split_normed_for_hm_bf16, split_normed_for_hm_f16, split_normed_for_hm_f32};
use super::encoder::{in_place_rms_norm};
use super::matmul_ops::{desc_uses_gpu_tc_group128, desc_uses_gpu_tc_row, evaluate_fused_swiglu_ffn_down_q8_1, evaluate_qkv_projections, fwht_128_f32_rows_in_place_mode, pair_zmm_q8_1_enabled, safe_matmul, safe_matmul_kv_pair, safe_matmul_with_q8_1};

impl GeruEngine {
    /// Advances a batch of `M` independent text sequences layer-by-layer through the model.
    ///
    /// Streams each layer's weights from SSD into RAM **once** per layer across the entire batch,
    /// reducing SSD read amplification by `M`x while keeping physical DRAM strictly under budget.
    ///
    /// **Token-budget DoS fence**: the scratch allocations of the
    /// fused ragged path scale with `total_tokens = sum(L_b)` of the whole call, so
    /// a single call with arbitrarily many huge documents would grow the
    /// scratchpad unboundedly. This entry point applies the
    /// `GERU_TOTAL_TOKEN_BUDGET` cap: batches within the budget run the exact
    /// monolithic path (one integer compare of added overhead); larger
    /// batches are decomposed by [`crate::batch::plan_token_budget_chunks`]
    /// into sub-batches that reuse the *existing* fused path unchanged and
    /// stitch results and FLOP counters back in original order (byte-identical
    /// per-doc outputs vs monolithic -- see the packer's exactness contract).
    /// A single document larger than the budget is honored one-shot (never
    /// hard-rejected) with a `[GERU]` note.
    ///
    /// **Empty-document semantics**: this is the only ragged entry
    /// point where an `L_b = 0` (empty, pre-tokenized) document is reachable;
    /// without compaction, the sliced final layer
    /// computes `cu_seqlens[b+1] - 1`, which would underflow on a 0-length window.
    /// Therefore empty documents are compacted out of the batch
    /// (as-if-removed) before ANY dispatch (so `budget = 0`, the single-doc
    /// escape, the fast path and the chunked fallback all share one contract),
    /// the compacted batch runs the budget logic, and each empty slot
    /// receives a **defined zero-vector row** with a **zero FLOP
    /// contribution**. Exactness: an empty doc owns zero tokens, so it cannot
    /// perturb the fused stream of its neighbors (0-length windows add no
    /// stream positions; every per-token op and the 8-token group quantizer
    /// see the identical token sequence), so the regular docs in a
    /// with-empties call are byte-identical to the same call WITHOUT the
    /// empties ("as-if removed", pinned by `tests/test_batch_budget.rs`).
    /// The text-level [`Self::embed_batch`] keeps its
    /// reject-empty-tokenization contract (matching the single-doc `embed`
    /// behavior) -- it never delivers an `L_b = 0` sequence downstream.
    ///
    /// **Position correctness fence**: before any of the above, the
    /// batch entry enforces the per-document `L_b <= context_length` bound
    /// (`max_position_embeddings`, read from the open-time
    /// `hyperparams`). A document beyond the model's trained context would
    /// compute with RoPE positions outside it -- wrong output, not slow
    /// output -- so this fence is hard-on: it cannot be disabled by the
    /// budget knob or any env, it applies to the single-document
    /// one-shot escape too (that escape is a RESOURCE escape only), and it
    /// fires BEFORE the budget read, the empty-doc compaction (original
    /// slot indices), the chunked packing and every fused pass. The early
    /// exit mutates no engine state (clean scratchpad/open-reset semantics
    /// verified by tests). Inclusive convention: `L_b == context_length` is
    /// a valid document (positions `0..C-1` all within the trained window).
    pub fn embed_batch(
        &mut self,
        texts: &[&str],
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        crate::diagnostics::set_mode_from_str("batch");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        if texts.is_empty() {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok((Vec::new(), FlopCounter::default()));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let seqs = self
            .tokenizer
            .encode_batch(texts, true, self.config.num_threads)?;
        for tok_ids in &seqs {
            if tok_ids.is_empty() {
                return Err(GeruError::Custom("Empty token sequence in batch".to_string()));
            }
        }
        crate::diagnostics::set_pass_dims(seqs.iter().map(|s| s.len()).sum(), seqs.len());

        self.embed_batch_budgeted(seqs)
    }
    /// Applies the `GERU_TOTAL_TOKEN_BUDGET` DoS cap to a pre-tokenized ragged
    /// batch, then dispatches the sub-batches (or the whole batch) through the
    /// fused single-stream pass (`Self::embed_batch_fused`).
    ///
    /// Public for callers that already hold token IDs (avoids re-tokenization);
    /// ownership is taken so sub-batches are sliced by reference without
    /// copying token streams.
    ///
    /// Entry-point contract (enforced in this order):
    /// 1. **Position fence** (hard-on, cannot be disabled): any document
    ///    with `L_b > context_length` hard-rejects the whole call
    ///    (`Err`, `[GERU]` message naming the offending ORIGINAL slot and
    ///    both numbers); a lone oversized document is rejected too -- the
    ///    single-doc budget escape is explicitly a resource escape and does NOT
    ///    extend to positions. No engine state changes on the reject.
    /// 2. **Empty-doc compaction**: `L_b = 0` docs return defined
    ///    zero-vector rows with zero FLOPs; the rest runs untouched.
    /// 3. **Budget cap** (escapable, `GERU_TOTAL_TOKEN_BUDGET`, `0`=off):
    ///    within budget -> monolithic fused pass; above -> greedy in-order
    ///    chunking, single oversized docs honored one-shot with a `[GERU]`
    ///    note. A doc over the budget but within `context_length` is still
    ///    valid input (resource escape applies); a doc over the context is
    ///    invalid input (correctness fence, never excused).
    pub fn embed_batch_budgeted(
        &mut self,
        mut seqs: Vec<Vec<u32>>,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;
        if seqs.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }

        // Per-document POSITION correctness fence.
        // The `{arch}.context_length` GGUF KV (`src/gguf.rs`, fallback 32768;
        // MiniTest preset generates 32768) caps per-document LOCAL RoPE
        // positions `0..L_b-1` (see `embed_batch_fused`). A document longer
        // than the model's trained context would place positions beyond the
        // trained positional cache -- the computation exists (the rope tape
        // dynamically grows), but it is a WRONG computation, not a slow one.
        // Hence a CORRECTNESS fence, deliberately DISTINCT from the budget
        // read later in this very function: the budget is a
        // scratch-economics resource fence
        // (escapable via env, `0` = off, single oversized docs honored
        // one-shot); the position bound is hard-on, cannot be disabled, and
        // rejects even a lone document (`embed_batch_budgeted` returns
        // Err -- the "never reject oversized" escape does NOT extend here).
        // O(1) integer work per document, evaluated at the batch entry BEFORE
        // budget reads, chunk packing, scratch/rope growth, or any fused
        // pass; the offending document is named with BOTH numbers in a
        // `[GERU]` eprintln mirrored into the returned `GeruError`.
        //
        // Placement note: the fence sits before the empty-doc compaction
        // block because compaction RENUMBERS documents, and the
        // as-if-removed contract promises the caller ORIGINAL slot numbers --
        // reporting the post-compaction index would name a doc that does not
        // exist in the caller's input when empties coexist with an offender.
        // Empty docs themselves can never offend (L_b = 0 <= any bound), so
        // semantics are identical, only earlier and index-faithful. The
        // empty-doc recursion re-enters here on the compacted batch; that
        // re-check is a no-op scan then (the fence already passed on the same lengths).
        //
        // Inclusive convention: reject iff `L_b > context_length`. A document
        // of exactly `context_length` tokens occupies local positions
        // `0..context_length-1` -- every one inside the trained window. This
        // matches the open-time arena convention
        // (`EphemeralKvScratchpad::new(max_seq_len)` allocates row-exact
        // `max_seq_len` rows, src/engine.rs open path), i.e. the last
        // position of a bound-length doc is the representable maximum.
        //
        // State cleanliness: at this point ZERO engine state has
        // been mutated -- the scratchpad/rope/attn_proj growth and the
        // `reset_layer_for_seq_len` re-init all happen only inside
        // `embed_batch_fused` (and its entry points below), which this fence
        // always precedes. Early exit leaves the engine exactly as the
        // caller left it (bit-pinned by `tests/test_batch_budget.rs`).
        //
        // Scope note: the single-sequence entries (`embed_tokens` /
        // `embed_tokens_with_profile`, `embed_with_prefix_cache`,
        // `embed_late_chunks`, `rerank`) dynamically grow the rope
        // tape/scratchpad to caller length; the ragged batch entry enforces
        // the strict position fence.
        let max_positions = self.model.hyperparams.context_length;
        let mut max_doc_len = 0usize;
        let mut max_doc_idx = 0usize;
        for (i, s) in seqs.iter().enumerate() {
            if s.len() > max_doc_len {
                max_doc_len = s.len();
                max_doc_idx = i;
            }
        }
        if max_doc_len > max_positions {
            let msg = format!(
                "[GERU] embed_batch: document #{} (0-based slot {}) of {} tokens exceeds the model's maximum position bound (context_length = {}): RoPE local positions would run 0..{} past the trained window 0..{}; hard-rejected by the position correctness fence (DISTINCT from the escapable GERU_TOTAL_TOKEN_BUDGET resource fence, which never rejects)",
                max_doc_idx + 1,
                max_doc_idx,
                max_doc_len,
                max_positions,
                max_doc_len - 1,
                max_positions.saturating_sub(1)
            );
            eprintln!("{}", msg);
            return Err(GeruError::Custom(msg));
        }

        // Degenerate-document guard: `L_b = 0` documents are compacted
        // out (as-if-removed) before any dispatch, so every path below --
        // `budget == 0`, the single-document escape, the fast path and the
        // chunked fallback -- receives only `L_b >= 1` sequences and the fused
        // path's `cu_seqlens[b+1] - 1` gather never underflows. Terminates:
        // the compacted batch contains no empty sequences, so this branch is
        // skipped on the re-entry call (exactly one extra O(n) scan).
        if seqs.iter().any(|s| s.is_empty()) {
            let d_model = self.scratchpad.d_model;
            // Defined zero-vector result row: an all-zero hidden row through
            // the same `from_raw_hidden` pipeline as every other doc yields
            // fp32/fp16 all-zero, `int8_scale = 0.0`, binary all-clear (the
            // L2 denominator uses the +1e-12 epsilon, so 0 * inv_norm = 0
            // exactly; no NaN/Inf is fabricated).
            let zero_row = MultiResEmbedding::from_raw_hidden(&vec![0.0f32; d_model], d_mrl);
            let nonempty_idx: Vec<usize> =
                (0..seqs.len()).filter(|&i| !seqs[i].is_empty()).collect();
            let compacted: Vec<Vec<u32>> =
                nonempty_idx.iter().map(|&i| std::mem::take(&mut seqs[i])).collect();
            // Recursion is safe (compacted has no empties; see guard above):
            // the budget logic runs on the compacted batch.
            let (core, flops) = self.embed_batch_budgeted(compacted)?;
            let mut core = core.into_iter();
            let mut embeddings = Vec::with_capacity(seqs.len());
            let mut next = 0usize;
            for i in 0..seqs.len() {
                if next < nonempty_idx.len() && nonempty_idx[next] == i {
                    embeddings.push(core.next().expect("one core result per non-empty doc"));
                    next += 1;
                } else {
                    // Defined zero row for the `L_b = 0` document; zero FLOPs
                    // are charged (an empty doc owns no tokens, so no per-
                    // token work exists to account).
                    embeddings.push(zero_row.clone());
                }
            }
            return Ok((embeddings, flops));
        }

        let budget = crate::geru_env::total_token_budget();
        if budget == 0 {
            // Cap explicitly disabled: monolithic fused path.
            return self.embed_batch_fused(&seqs);
        }

        // Degenerate single-document batch: the document IS the whole stream
        // budget; never hard-reject a VALID single request. If it alone
        // exceeds the cap, honor it with a one-shot pass and note loudly.
        // Note: "valid" means at/below the model's position bound -- the
        // position fence above already rejected any doc beyond it, so this
        // escape is genuinely a resource-escape only.
        if seqs.len() == 1 {
            if seqs[0].len() > budget {
                eprintln!(
                    "[GERU] embed_batch: single document of {} tokens alone exceeds GERU_TOTAL_TOKEN_BUDGET={}; honoring it with a one-shot fused pass (verify scratch/RAM headroom)",
                    seqs[0].len(),
                    budget
                );
            }
            return self.embed_batch_fused(&seqs);
        }

        let seq_lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
        let total_tokens: usize = seq_lens.iter().sum();
        // Fast path: one integer compare.
        if total_tokens <= budget {
            return self.embed_batch_fused(&seqs);
        }

        // CHUNKED FALLBACK: greedy in-order packing keeps every fused pass
        // (its scratch allocations and its cu_seqlens window set) within the
        // budget; oversized single documents are still honored one-shot.
        let mut embeddings = Vec::with_capacity(seqs.len());
        let mut flops = FlopCounter::default();
        for chunk in crate::batch::plan_token_budget_chunks(&seq_lens, budget) {
            if chunk.exceeds_budget {
                eprintln!(
                    "[GERU] embed_batch: document #{} of {} tokens alone exceeds GERU_TOTAL_TOKEN_BUDGET={}; honoring it with a one-shot fused pass (verify scratch/RAM headroom)",
                    chunk.start_doc + 1,
                    chunk.total_tokens,
                    budget
                );
            }
            let (chunk_embeddings, chunk_flops) =
                self.embed_batch_fused(&seqs[chunk.start_doc..chunk.end_doc()])?;
            embeddings.extend(chunk_embeddings);
            // FLOP accountancy stitches exactly: every counter is per-token or
            // per-(doc's own causal attention) additive across sub-batches.
            flops.rmsnorm_flops += chunk_flops.rmsnorm_flops;
            flops.qkv_flops += chunk_flops.qkv_flops;
            flops.rope_flops += chunk_flops.rope_flops;
            flops.gqa_flops += chunk_flops.gqa_flops;
            flops.attn_out_flops += chunk_flops.attn_out_flops;
            flops.ffn_flops += chunk_flops.ffn_flops;
            flops.output_norm_flops += chunk_flops.output_norm_flops;
        }
        Ok((embeddings, flops))
    }
    /// Monolithic fused ragged-batch path:
    /// concatenates the pre-tokenized sequences of the sub-batch it receives
    /// into ONE 1-D token stream with `cu_seqlens` and runs one fused pass
    /// over `total_tokens = sum(L_b)`.
    ///
    /// Scratch growth note (accepted behavior): this raw path expands the
    /// scratchpad to `total_tokens.next_power_of_two()`; the budget cap lives
    /// one layer up in [`Self::embed_batch_budgeted`], which guarantees the
    /// `total_tokens` it forwards here stays within the
    /// `GERU_TOTAL_TOKEN_BUDGET` fence (except the explicitly-honored single
    /// oversized document, which is the documented escape that must remain a
    /// working one-shot request rather than a rejection).
    fn embed_batch_fused(
        &mut self,
        seqs: &[Vec<u32>],
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        crate::diagnostics::set_mode_from_str("batch");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::BatchForward);
        crate::diagnostics::set_pass_dims(seqs.iter().map(|s| s.len()).sum(), seqs.len());
        let eff_mask = self.effective_attention_mask();
        if let Some(ref mut gpu) = self.gpu {
            gpu.set_mrl_dim(self.config.mrl_dim)?;
            let res = gpu.embed_batch_fused(
                seqs,
                &mut self.vocab_embedder,
                &self.mmap,
                &self.model.layers,
                self.requant_cache.as_deref(),
                &eff_mask,
            )?;
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
            return Ok(res);
        }
        if self.is_encoder_style() {
            let mut embeddings = Vec::with_capacity(seqs.len());
            let mut flops = FlopCounter::default();
            for doc in seqs {
                let (emb, df) = self.embed_tokens_encoder_cpu(doc, None, &eff_mask)?;
                embeddings.push(emb);
                flops.rmsnorm_flops += df.rmsnorm_flops;
                flops.qkv_flops += df.qkv_flops;
                flops.rope_flops += df.rope_flops;
                flops.gqa_flops += df.gqa_flops;
                flops.attn_out_flops += df.attn_out_flops;
                flops.ffn_flops += df.ffn_flops;
                flops.output_norm_flops += df.output_norm_flops;
            }
            return Ok((embeddings, flops));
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
        let is_last_token_pooling = self.model.hyperparams.pooling_type == PoolingType::LastToken;
        let is_cls_pooling = self.model.hyperparams.pooling_type == PoolingType::Cls;
        let is_slicable_pooling = is_last_token_pooling || is_cls_pooling;
        let num_threads = self.config.num_threads;

        let batch_size = seqs.len();
        let mut cu_seqlens = Vec::with_capacity(batch_size + 1);
        cu_seqlens.push(0);
        let mut total_tokens = 0;
        let mut max_seq_len = 0;
        for s in seqs {
            let len = s.len();
            total_tokens += len;
            cu_seqlens.push(total_tokens);
            if len > max_seq_len {
                max_seq_len = len;
            }
        }

        self.ensure_cpu_scratchpad_capacity(total_tokens, max_seq_len, total_tokens, true)?;

        self.scratchpad.reset_layer_for_seq_len(total_tokens, false);

        // 1. Gather input embeddings for all sequences directly into contiguous scratchpad.hidden
        for m in 0..batch_size {
            let start = cu_seqlens[m];
            let end = cu_seqlens[m + 1];
            let tokens = &seqs[m];
            self.vocab_embedder.gather_embeddings(
                tokens,
                &self.mmap,
                &mut self.scratchpad.hidden[start * d_model..end * d_model],
                d_model,
            )?;
        }

        let mut flops = FlopCounter::default();
        let mut m_normed = vec![0.0f32; batch_size * d_model];

        // 2. Transformer Layer Loop (l = 0..L-1): stream each layer from disk ONCE for all M sequences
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
            let apply_nm_slicing = is_final_layer && is_slicable_pooling;

            if !apply_nm_slicing {
                let u_q = layer.attn_q.as_ref().and_then(|d| unified_for(&guard, d, d_model, q_dim));
                let u_k = layer.attn_k.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let u_v = layer.attn_v.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let qkv_unified = u_q.is_some() && u_k.is_some() && u_v.is_some();

                let is_q8_0 = !qkv_unified && layer.attn_q.as_ref().map(|d| d.ggml_type == GgmlType::Q8_0).unwrap_or(false);
                let qkv_pair_eligible = !qkv_unified
                    && q_dim % 4 == 0
                    && kv_dim % 4 == 0
                    && pair_zmm_q8_1_enabled(total_tokens, d_model, q_dim.max(kv_dim));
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

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                if qkv_unified {
                    crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                        &self.scratchpad.hidden[..total_tokens * d_model],
                        attn_norm_gamma,
                        eps,
                        fwht_qkv,
                        fwht_qkv_2p,
                        &mut self.unified_scratch,
                        total_tokens,
                        d_model,
                        num_threads,
                    )?;
                } else if qkv_prequant {
                    let padded_len = total_tokens.div_ceil(8) * 8;
                    let n_blocks_per_tok = d_model.div_ceil(32);
                    let n_pairs_total = (padded_len / 2) * n_blocks_per_tok;
                    if self.q8_1_pair_scratch.len() < n_pairs_total {
                        self.q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
                    }
                    if has_requant && self.scratchpad.corr_scratch.len() < padded_len {
                        self.scratchpad.corr_scratch.resize(padded_len, 0.0);
                    }
                    crate::kernels::fused_rmsnorm_and_quantize_pairs_batch(
                        &self.scratchpad.hidden[..total_tokens * d_model],
                        attn_norm_gamma,
                        eps,
                        None,
                        &mut self.q8_1_pair_scratch[..n_pairs_total],
                        if has_requant { Some(&mut self.scratchpad.corr_scratch[..padded_len]) } else { None },
                        d_model,
                        num_threads,
                    )?;
                } else {
                    self.scratchpad.ensure_normed_capacity(total_tokens);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..total_tokens * d_model],
                        &attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                        fwht_qkv,
                        fwht_qkv_2p,
                    );
                }
                flops.rmsnorm_flops += (total_tokens as u64) * 4 * (d_model as u64);

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                if qkv_unified {
                    crate::kernels::matmul_fused_qkv_unified_i8_row(
                        u_q.as_deref().unwrap(),
                        u_k.as_deref().unwrap(),
                        u_v.as_deref().unwrap(),
                        &self.unified_scratch,
                        total_tokens,
                        &mut self.scratchpad.q_buf[..total_tokens * q_dim],
                        &mut self.scratchpad.k_cache[..total_tokens * kv_dim],
                        &mut self.scratchpad.v_cache[..total_tokens * kv_dim],
                        q_bias,
                        k_bias,
                        v_bias,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (total_tokens as u64) * ((q_dim + 2 * kv_dim) as u64) * (d_model as u64);
                } else {
                    evaluate_qkv_projections(
                        &guard,
                        layer,
                        d_model,
                        q_dim,
                        kv_dim,
                        total_tokens,
                        &self.scratchpad.normed[..total_tokens * d_model],
                        &mut self.scratchpad.q_buf[..total_tokens * q_dim],
                        &mut self.scratchpad.k_cache[..total_tokens * kv_dim],
                        &mut self.scratchpad.v_cache[..total_tokens * kv_dim],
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

                // Per-head QK-Norm & RoPE + GQA Attention per sequence m
                for m in 0..batch_size {
                    let start = cu_seqlens[m];
                    let end = cu_seqlens[m + 1];
                    let seq_len = end - start;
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
                            split_normed_for_hm_bf16(&mut self.scratchpad.normed, seq_len, seq_len, q_dim, kv_dim)
                        {
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                            self.rope_table.prepare_qkv_rope_and_pack_head_major_bf16(
                                &self.scratchpad.q_buf[start * q_dim..end * q_dim],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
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
                                &mut self.scratchpad.attn_out[start * q_dim..end * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else if hm_f16_k_ok {
                        if let Some((v_hm_f32, k_hm_f16)) =
                            split_normed_for_hm_f16(&mut self.scratchpad.normed, seq_len, kv_dim)
                        {
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                            self.rope_table.prepare_q_rope_and_pack_kv_head_major_f16_k(
                                &mut self.scratchpad.q_buf[start * q_dim..end * q_dim],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                            execute_gqa_attention_head_major_f16_k_hd128(
                                &self.scratchpad.q_buf[start * q_dim..end * q_dim],
                                k_hm_f16,
                                v_hm_f32,
                                seq_len,
                                seq_len,
                                n_heads,
                                n_kv_heads,
                                &eff_mask,
                                None,
                                &mut self.scratchpad.attn_out[start * q_dim..end * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else if hm_f32_ok {
                        if let Some((v_hm_f32, k_hm_f32)) =
                            split_normed_for_hm_f32(&mut self.scratchpad.normed, seq_len, kv_dim)
                        {
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                            self.rope_table.prepare_q_rope_and_pack_kv_head_major_f32(
                                &mut self.scratchpad.q_buf[start * q_dim..end * q_dim],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                            execute_gqa_attention_head_major_f32_hd128(
                                &self.scratchpad.q_buf[start * q_dim..end * q_dim],
                                k_hm_f32,
                                v_hm_f32,
                                seq_len,
                                seq_len,
                                n_heads,
                                n_kv_heads,
                                &eff_mask,
                                None,
                                &mut self.scratchpad.attn_out[start * q_dim..end * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let ran_hm_fast = {
                        let _ = (hm_bf16_ok, hm_f16_k_ok, hm_f32_ok);
                        false
                    };

                    if !ran_hm_fast {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        self.rope_table.apply_qk_norm_and_rope_batch(
                            &mut self.scratchpad.q_buf[start * q_dim..end * q_dim],
                            &mut self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            q_norm_gamma,
                            k_norm_gamma,
                            eps,
                            num_threads,
                        )?;
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        execute_gqa_attention_with_positions(
                            &self.scratchpad.q_buf[start * q_dim..end * q_dim],
                            &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                            &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
                            seq_len,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            &eff_mask,
                            None,
                            &mut self.scratchpad.attn_out[start * q_dim..end * q_dim],
                            false,
                            num_threads,
                        )?;
                    }
                    if q_norm_gamma.is_some() {
                        flops.rope_flops += (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    if k_norm_gamma.is_some() {
                        flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                    }
                    flops.rope_flops += (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);
                    let causal_pairs = ((seq_len * (seq_len + 1)) / 2) as u64;
                    flops.gqa_flops += causal_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);
                }

                // Attention Output Projection once over total_tokens
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                let u_wo = layer.attn_output.as_ref().and_then(|d| unified_for(&guard, d, q_dim, d_model));
                if let Some(ref uw) = u_wo {
                    crate::kernels::fused_fwht_quantize_unified_row(
                        &self.scratchpad.attn_out[..total_tokens * q_dim],
                        self.gpu_transform.has_hadamard_role("wo"),
                        self.gpu_transform.has_hadamard_2pass_role("wo"),
                        &mut self.unified_scratch,
                        total_tokens,
                        q_dim,
                        num_threads,
                    )?;
                    crate::kernels::matmul_unified_i8_row(
                        uw,
                        &self.unified_scratch,
                        total_tokens,
                        &mut self.attn_proj[..total_tokens * d_model],
                        pinned.attn_output_bias.as_deref(),
                        false,
                        None,
                        num_threads,
                    )?;
                } else {
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.attn_out[..total_tokens * q_dim],
                        q_dim,
                        num_threads,
                        self.gpu_transform.has_hadamard_role("wo"),
                        self.gpu_transform.has_hadamard_2pass_role("wo"),
                    );
                    safe_matmul(
                        &guard,
                        &layer.attn_output,
                        q_dim,
                        d_model,
                        &self.scratchpad.attn_out[..total_tokens * q_dim],
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        &mut self.attn_proj[..total_tokens * d_model],
                        num_threads,
                    )?;
                }
                flops.attn_out_flops += 2 * (total_tokens as u64) * (d_model as u64) * (q_dim as u64);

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
                let ffn_pair_mode = total_tokens >= 8
                    && d_model % 32 == 0
                    && d_model % 4 == 0
                    && d_ffn % 4 == 0
                    && d_ffn % 32 == 0
                    && is_ffn_q8_0
                    && ffn_post_empty
                    && pair_zmm_q8_1_enabled(total_tokens, d_model, d_ffn);
                let fwht_gate_up = self.gpu_transform.has_hadamard_role("gate_up");
                let fwht_gate_up_2p = self.gpu_transform.has_hadamard_2pass_role("gate_up");
                let has_gpu_tc_row_ffn = desc_uses_gpu_tc_row(&guard, layer.ffn_gate.as_ref())
                    || desc_uses_gpu_tc_row(&guard, layer.ffn_up.as_ref())
                    || desc_uses_gpu_tc_group128(&guard, layer.ffn_down.as_ref());
                let ffn_prequant = ffn_pair_mode && !fwht_gate_up && !has_gpu_tc_row_ffn;

                // Residual Add + Pre-FFN RMSNorm once over total_tokens
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                if let Some(attn_post) = (!pinned.attn_post_norm.is_empty()).then_some(pinned.attn_post_norm.as_slice()) {
                    self.scratchpad.ensure_normed_capacity(total_tokens);
                    fused_rmsnorm_batch(
                        &self.attn_proj[..total_tokens * d_model],
                        attn_post,
                        eps,
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::add_rows_inplace(
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
                        &self.scratchpad.normed[..total_tokens * d_model],
                        num_threads,
                    )?;
                    if ffn_unified {
                        crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                            &self.scratchpad.hidden[..total_tokens * d_model],
                            &ffn_norm_gamma,
                            eps,
                            fwht_gate_up,
                            fwht_gate_up_2p,
                            &mut self.unified_scratch,
                            total_tokens,
                            d_model,
                            num_threads,
                        )?;
                    } else {
                        fused_rmsnorm_batch(
                            &self.scratchpad.hidden[..total_tokens * d_model],
                            &ffn_norm_gamma,
                            eps,
                            &mut self.scratchpad.normed[..total_tokens * d_model],
                            d_model,
                            num_threads,
                        )?;
                        crate::kernels::fwht_128_rows_with_mode_parallel(
                            &mut self.scratchpad.normed[..total_tokens * d_model],
                            d_model,
                            num_threads,
                            fwht_gate_up,
                            fwht_gate_up_2p,
                        );
                    }
                    flops.rmsnorm_flops += (total_tokens as u64) * 10 * (d_model as u64);
                } else if ffn_unified {
                    crate::kernels::fused_residual_add_rmsnorm_fwht_quantize_unified_row(
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
                        &self.attn_proj[..total_tokens * d_model],
                        &ffn_norm_gamma,
                        eps,
                        fwht_gate_up,
                        fwht_gate_up_2p,
                        &mut self.unified_scratch,
                        total_tokens,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (total_tokens as u64) * 5 * (d_model as u64);
                } else if ffn_prequant {
                    let padded_rows_pair = total_tokens.div_ceil(8) * 8;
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
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
                        &self.attn_proj[..total_tokens * d_model],
                        &ffn_norm_gamma,
                        eps,
                        None,
                        &mut self.q8_1_pair_scratch[..region_a_pairs_len],
                        None,
                        bcorr_opt,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (total_tokens as u64) * 5 * (d_model as u64);
                } else {
                    self.scratchpad.ensure_normed_capacity(total_tokens);
                    fused_residual_add_rmsnorm_batch(
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
                        &self.attn_proj[..total_tokens * d_model],
                        &ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                        fwht_gate_up,
                        fwht_gate_up_2p,
                    );
                    flops.rmsnorm_flops += (total_tokens as u64) * 5 * (d_model as u64);
                }

                // SwiGLU FFN + W_down + in-place residual once over total_tokens
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                if ffn_unified {
                    crate::kernels::matmul_fused_swiglu_fwht128_unified_g128(
                        u_gate.as_deref().unwrap(),
                        u_up.as_deref().unwrap(),
                        &mut self.unified_scratch,
                        total_tokens,
                        self.gpu_transform.has_hadamard_role("wdown"),
                        num_threads,
                    )?;
                    flops.ffn_flops += 4 * (total_tokens as u64) * (d_ffn as u64) * (d_model as u64)
                        + (total_tokens as u64) * 4 * (d_ffn as u64);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                    crate::kernels::matmul_unified_i8_g128_residual_accum(
                        u_down.as_deref().unwrap(),
                        &self.unified_scratch,
                        total_tokens,
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
                        None,
                        true,
                        None,
                        num_threads,
                    )?;
                    flops.ffn_flops += 2 * (total_tokens as u64) * (d_model as u64) * (d_ffn as u64)
                        + (total_tokens as u64) * (d_model as u64);
                } else {
                    evaluate_fused_swiglu_ffn_down_q8_1(
                        &guard,
                        layer,
                        d_model,
                        d_ffn,
                        total_tokens,
                        &self.scratchpad.normed[..total_tokens * d_model],
                        &mut self.scratchpad.hidden[..total_tokens * d_model],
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
            } else {
                // N=M graph slicing on final layer:
                let u_q = layer.attn_q.as_ref().and_then(|d| unified_for(&guard, d, d_model, q_dim));
                let u_k = layer.attn_k.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let u_v = layer.attn_v.as_ref().and_then(|d| unified_for(&guard, d, d_model, kv_dim));
                let qkv_unified = u_q.is_some() && u_k.is_some() && u_v.is_some();
                let fwht_qkv = self.gpu_transform.has_hadamard_role("qkv");
                let fwht_qkv_2p = self.gpu_transform.has_hadamard_2pass_role("qkv");

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
                if qkv_unified {
                    crate::kernels::fused_rmsnorm_fwht_quantize_unified_row(
                        &self.scratchpad.hidden[..total_tokens * d_model],
                        attn_norm_gamma,
                        eps,
                        fwht_qkv,
                        fwht_qkv_2p,
                        &mut self.unified_scratch,
                        total_tokens,
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (total_tokens as u64) * 4 * (d_model as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                    crate::kernels::matmul_fused_kv_unified_i8_row(
                        u_k.as_deref().unwrap(),
                        u_v.as_deref().unwrap(),
                        &self.unified_scratch,
                        total_tokens,
                        &mut self.scratchpad.k_cache[..total_tokens * kv_dim],
                        &mut self.scratchpad.v_cache[..total_tokens * kv_dim],
                        k_bias,
                        v_bias,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (total_tokens as u64) * (2 * kv_dim as u64) * (d_model as u64);

                    let eos_positions: Vec<usize> = (0..batch_size)
                        .map(|m| if is_cls_pooling { cu_seqlens[m] } else { cu_seqlens[m + 1] - 1 })
                        .collect();
                    let mut m_q_bytes = vec![0u8; batch_size * d_model];
                    let mut m_q_scales = vec![0.0f32; batch_size];
                    let is_u8_biased = self.unified_scratch.gather_row_tokens(
                        &eos_positions,
                        &mut m_q_bytes,
                        &mut m_q_scales,
                    );
                    crate::kernels::matmul_unified_i8_row_slices(
                        u_q.as_deref().unwrap(),
                        batch_size,
                        batch_size,
                        None,
                        &m_q_bytes,
                        &m_q_scales,
                        is_u8_biased,
                        &mut self.scratchpad.q_buf[..batch_size * q_dim],
                        q_bias,
                        false,
                        None,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (batch_size as u64) * (q_dim as u64) * (d_model as u64);
                } else {
                    self.scratchpad.ensure_normed_capacity(total_tokens);
                    fused_rmsnorm_batch(
                        &self.scratchpad.hidden[..total_tokens * d_model],
                        &attn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::fwht_128_rows_with_mode_parallel(
                        &mut self.scratchpad.normed[..total_tokens * d_model],
                        d_model,
                        num_threads,
                        fwht_qkv,
                        fwht_qkv_2p,
                    );
                    flops.rmsnorm_flops += (total_tokens as u64) * 4 * (d_model as u64);

                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::QkvProj);
                    safe_matmul_kv_pair(
                        &guard,
                        layer,
                        d_model,
                        kv_dim,
                        total_tokens,
                        &self.scratchpad.normed[..total_tokens * d_model],
                        &mut self.scratchpad.k_cache[..total_tokens * kv_dim],
                        &mut self.scratchpad.v_cache[..total_tokens * kv_dim],
                        k_bias,
                        v_bias,
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        num_threads,
                        false,
                        None,
                    )?;
                    flops.qkv_flops += 2 * (total_tokens as u64) * (2 * kv_dim as u64) * (d_model as u64);

                    for m in 0..batch_size {
                        let eos_p = if is_cls_pooling { cu_seqlens[m] } else { cu_seqlens[m + 1] - 1 };
                        m_normed[m * d_model..(m + 1) * d_model]
                            .copy_from_slice(&self.scratchpad.normed[eos_p * d_model..(eos_p + 1) * d_model]);
                    }

                    let q8_1_batch = if layer.attn_q.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0) {
                        let needed = batch_size * d_model.div_ceil(32);
                        if self.scratchpad.q8_1_scratch.len() >= needed {
                            let q_buf = &mut self.scratchpad.q8_1_scratch[..needed];
                            crate::kernels::quantize_matrix_q8_1(&m_normed[..batch_size * d_model], d_model, q_buf, num_threads)?;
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
                        &m_normed[..batch_size * d_model],
                        q8_1_batch,
                        None,
                        &mut self.scratchpad.q_buf[..batch_size * q_dim],
                        q_bias,
                        &mut self.unified_scratch,
                        num_threads,
                    )?;
                    flops.qkv_flops += 2 * (batch_size as u64) * (q_dim as u64) * (d_model as u64);
                }

                // Per-sequence K-Norm/RoPE + sliced Q-Norm/RoPE + Sliced Attention
                for m in 0..batch_size {
                    let start = cu_seqlens[m];
                    let end = cu_seqlens[m + 1];
                    let seq_len = end - start;
                    let p_target = if is_cls_pooling { 0 } else { seq_len - 1 };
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
                            self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_bf16(
                                &self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                                &[p_target],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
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
                                &mut self.scratchpad.attn_out[m * q_dim..(m + 1) * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else if hm_f16_k_ok {
                        if let Some((v_hm_f32, k_hm_f16)) =
                            split_normed_for_hm_f16(&mut self.scratchpad.normed, seq_len, kv_dim)
                        {
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                            self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
                                &mut self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                                &[p_target],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                            execute_gqa_attention_head_major_f16_k_hd128(
                                &self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                                k_hm_f16,
                                v_hm_f32,
                                1,
                                seq_len,
                                n_heads,
                                n_kv_heads,
                                &eff_mask,
                                Some(&[p_target]),
                                &mut self.scratchpad.attn_out[m * q_dim..(m + 1) * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else if hm_f32_ok {
                        if let Some((v_hm_f32, k_hm_f32)) =
                            split_normed_for_hm_f32(&mut self.scratchpad.normed, seq_len, kv_dim)
                        {
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                            self.rope_table.prepare_kv_and_sliced_q_rope_pack_head_major_f32(
                                &mut self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                                &[p_target],
                                &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                                &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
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
                            crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                            execute_gqa_attention_head_major_f32_hd128(
                                &self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                                k_hm_f32,
                                v_hm_f32,
                                1,
                                seq_len,
                                n_heads,
                                n_kv_heads,
                                &eff_mask,
                                Some(&[p_target]),
                                &mut self.scratchpad.attn_out[m * q_dim..(m + 1) * q_dim],
                                num_threads,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let ran_hm_fast = {
                        let _ = (hm_bf16_ok, hm_f16_k_ok, hm_f32_ok);
                        false
                    };

                    if !ran_hm_fast {
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Rope);
                        self.rope_table.apply_k_norm_and_rope_batch(
                            &mut self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                            seq_len,
                            n_kv_heads,
                            head_dim,
                            k_norm_gamma,
                            eps,
                            num_threads,
                        )?;
                        if let Some(ref q_gamma) = q_norm_gamma {
                            for h in 0..n_heads {
                                let q_head = &mut self.scratchpad.q_buf
                                    [m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
                                in_place_rms_norm(q_head, q_gamma, eps);
                            }
                        }
                        for h in 0..n_heads {
                            let q_head = &mut self.scratchpad.q_buf
                                [m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];
                            self.rope_table.apply_rope(q_head, p_target, head_dim);
                        }
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GqaAttn);
                        execute_gqa_attention_with_positions(
                            &self.scratchpad.q_buf[m * q_dim..(m + 1) * q_dim],
                            &self.scratchpad.k_cache[start * kv_dim..end * kv_dim],
                            &self.scratchpad.v_cache[start * kv_dim..end * kv_dim],
                            1,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            &eff_mask,
                            Some(&[p_target]),
                            &mut self.scratchpad.attn_out[m * q_dim..(m + 1) * q_dim],
                            false,
                            num_threads,
                        )?;
                    }
                    if k_norm_gamma.is_some() {
                        flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                    }
                    flops.rope_flops += (seq_len as u64) * (n_kv_heads as u64) * 3 * (head_dim as u64);
                    if q_norm_gamma.is_some() {
                        flops.rope_flops += (n_heads as u64) * 4 * (head_dim as u64);
                    }
                    flops.rope_flops += (n_heads as u64) * 3 * (head_dim as u64);
                    flops.gqa_flops += (seq_len as u64) * (4 * head_dim as u64 + 3) * (n_heads as u64);
                }

                // Attention Output Projection for M tokens
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
                let u_wo = layer.attn_output.as_ref().and_then(|d| unified_for(&guard, d, q_dim, d_model));
                if let Some(ref uw) = u_wo {
                    crate::kernels::fused_fwht_quantize_unified_row(
                        &self.scratchpad.attn_out[..batch_size * q_dim],
                        self.gpu_transform.has_hadamard_role("wo"),
                        self.gpu_transform.has_hadamard_2pass_role("wo"),
                        &mut self.unified_scratch,
                        batch_size,
                        q_dim,
                        num_threads,
                    )?;
                    crate::kernels::matmul_unified_i8_row(
                        uw,
                        &self.unified_scratch,
                        batch_size,
                        &mut self.attn_proj[..batch_size * d_model],
                        pinned.attn_output_bias.as_deref(),
                        false,
                        None,
                        num_threads,
                    )?;
                } else {
                    if self.gpu_transform.has_hadamard_role("wo") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut self.scratchpad.attn_out[..batch_size * q_dim],
                            q_dim,
                            self.gpu_transform.has_hadamard_2pass_role("wo"),
                        );
                    }
                    safe_matmul(
                        &guard,
                        &layer.attn_output,
                        q_dim,
                        d_model,
                        &self.scratchpad.attn_out[..batch_size * q_dim],
                        &mut self.scratchpad.q8_1_scratch,
                        &mut self.q8_1_pair_scratch,
                        &mut self.unified_scratch,
                        &mut self.attn_proj[..batch_size * d_model],
                        num_threads,
                    )?;
                }
                flops.attn_out_flops += 2 * (batch_size as u64) * (d_model as u64) * (q_dim as u64);

                // Residual Add + Pre-FFN RMSNorm for M tokens
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
                if let Some(attn_post) = (!pinned.attn_post_norm.is_empty()).then_some(pinned.attn_post_norm.as_slice()) {
                    for m in 0..batch_size {
                        let eos_p = if is_cls_pooling { cu_seqlens[m] } else { cu_seqlens[m + 1] - 1 };
                        fused_rmsnorm(
                            &self.attn_proj[m * d_model..(m + 1) * d_model],
                            attn_post,
                            eps,
                            &mut m_normed[m * d_model..(m + 1) * d_model],
                        );
                        {
                            let hidden_last = &mut self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model];
                            let delta = &m_normed[m * d_model..(m + 1) * d_model];
                            for i in 0..d_model {
                                hidden_last[i] += delta[i];
                            }
                        }
                        let hidden_last = &self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model];
                        fused_rmsnorm(
                            hidden_last,
                            &ffn_norm_gamma,
                            eps,
                            &mut m_normed[m * d_model..(m + 1) * d_model],
                        );
                    }
                    flops.rmsnorm_flops += (batch_size as u64) * 10 * (d_model as u64);
                } else {
                    for m in 0..batch_size {
                        let eos_p = if is_cls_pooling { cu_seqlens[m] } else { cu_seqlens[m + 1] - 1 };
                        let hidden_last = &mut self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model];
                        fused_residual_add_rmsnorm(
                            hidden_last,
                            &self.attn_proj[m * d_model..(m + 1) * d_model],
                            &ffn_norm_gamma,
                            eps,
                            &mut m_normed[m * d_model..(m + 1) * d_model],
                        );
                    }
                    flops.rmsnorm_flops += (batch_size as u64) * 5 * (d_model as u64);
                }

                let eos_rows: Vec<usize> =
                    (0..batch_size).map(|m| if is_cls_pooling { cu_seqlens[m] } else { cu_seqlens[m + 1] - 1 }).collect();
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

                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
                if ffn_unified {
                    crate::kernels::fused_fwht_quantize_unified_row(
                        &m_normed[..batch_size * d_model],
                        self.gpu_transform.has_hadamard_role("gate_up"),
                        self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                        &mut self.unified_scratch,
                        batch_size,
                        d_model,
                        num_threads,
                    )?;
                    crate::kernels::matmul_fused_swiglu_fwht128_unified_g128(
                        u_gate.as_deref().unwrap(),
                        u_up.as_deref().unwrap(),
                        &mut self.unified_scratch,
                        batch_size,
                        self.gpu_transform.has_hadamard_role("wdown"),
                        num_threads,
                    )?;
                    flops.ffn_flops += 4 * (batch_size as u64) * (d_ffn as u64) * (d_model as u64)
                        + (batch_size as u64) * 4 * (d_ffn as u64);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                    crate::kernels::matmul_unified_i8_g128_residual_accum(
                        u_down.as_deref().unwrap(),
                        &self.unified_scratch,
                        batch_size,
                        &mut self.scratchpad.hidden[..],
                        None,
                        true,
                        Some(&eos_rows[..]),
                        num_threads,
                    )?;
                    flops.ffn_flops += 2 * (batch_size as u64) * (d_model as u64) * (d_ffn as u64)
                        + (batch_size as u64) * (d_model as u64);
                } else {
                    if self.gpu_transform.has_hadamard_role("gate_up") {
                        fwht_128_f32_rows_in_place_mode(
                            &mut m_normed[..batch_size * d_model],
                            d_model,
                            self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                        );
                    }
                    evaluate_fused_swiglu_ffn_down_q8_1(
                        &guard,
                        layer,
                        d_model,
                        d_ffn,
                        batch_size,
                        &m_normed[..batch_size * d_model],
                        &mut self.scratchpad.hidden[..],
                        Some(&eos_rows[..]),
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
        }

        // 3. Extract and normalize embeddings for all sequences in batch
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        let output_norm_gamma = &self.pinned_output_norm;
        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;
        let mut embeddings = Vec::with_capacity(batch_size);

        for m in 0..batch_size {
            let start = cu_seqlens[m];
            let end = cu_seqlens[m + 1];
            let seq_len = end - start;
            let mut final_unnormed = vec![0.0f32; d_model];
            match self.model.hyperparams.pooling_type {
                PoolingType::LastToken | PoolingType::None => {
                    let eos_p = end - 1;
                    final_unnormed.copy_from_slice(
                        &self.scratchpad.hidden[eos_p * d_model..(eos_p + 1) * d_model],
                    );
                }
                PoolingType::Cls => {
                    final_unnormed.copy_from_slice(
                        &self.scratchpad.hidden[start * d_model..(start + 1) * d_model],
                    );
                }
                PoolingType::Mean => {
                    for p in start..end {
                        let h_p = &self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                        for i in 0..d_model {
                            final_unnormed[i] += h_p[i];
                        }
                    }
                    let inv_len = 1.0 / (seq_len as f32);
                    for i in 0..d_model {
                        final_unnormed[i] *= inv_len;
                    }
                }
            }

            let mut final_normed = vec![0.0f32; d_model];
            if output_norm_gamma.is_empty() {
                final_normed.copy_from_slice(&final_unnormed);
            } else {
                fused_rmsnorm(&final_unnormed, output_norm_gamma, eps, &mut final_normed);
                flops.output_norm_flops += 4 * (d_model as u64);
            }

            embeddings.push(MultiResEmbedding::from_raw_hidden(&final_normed, d_mrl));
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((embeddings, flops))
    }
}
