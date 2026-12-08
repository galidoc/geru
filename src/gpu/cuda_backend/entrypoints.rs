// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Public embedding, batched embedding, prefix caching, late chunking, and reranking entrypoints.

use crate::attention::AttentionMask;
use crate::cache::PinnedPrefixKvCache;
use crate::embedding::MultiResEmbedding;
use crate::engine::FlopCounter;
use crate::error::GeruError;
use crate::gguf::PoolingType;
use crate::memory::MemoryMappedModel;
use crate::rerank::{extract_document_attributions, RerankResult, RerankerScorer};
use crate::scratchpad::VocabEmbedder;
use crate::telemetry::LayerCycleProfile;
use crate::tokenizer::GgufTokenizer;
use crate::types::{GgmlType, TensorDesc};

use crate::gpu::memory::try_plan_factor_l0_seqs;
use crate::gpu::ActiveVramReservation;

use super::buffers::{
    compute_prefix_cache_digest, CudaVramPrefixCache, VramPrefixCaptureDest,
};
use super::engine::CudaGpuEngine;
use super::CUDA_CAUSAL_CHUNK_TOKENS;

impl CudaGpuEngine {
    pub fn embed_tokens_with_profile(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        self.embed_tokens_with_profile_mode(
            token_ids,
            None,
            vocab_embedder,
            mmap,
            attention_mask,
            force_full_final_layer,
            collect_profile,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_tokens_with_profile_and_segments(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        self.embed_tokens_with_profile_mode(
            token_ids,
            token_type_ids,
            vocab_embedder,
            mmap,
            attention_mask,
            force_full_final_layer,
            collect_profile,
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn embed_tokens_unchunked_for_test(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
    ) -> Result<MultiResEmbedding, GeruError> {
        let (emb, _, _) = self.embed_tokens_with_profile_mode(
            token_ids,
            None,
            vocab_embedder,
            mmap,
            attention_mask,
            force_full_final_layer,
            false,
            false,
        )?;
        Ok(emb)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn embed_tokens_with_profile_mode(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
        allow_causal_chunking: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        self.ctx.make_current().map_err(GeruError::Custom)?;
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::EmbedForward);
        crate::diagnostics::set_pass_dims(token_ids.len(), 1);
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(GeruError::Custom("Cannot embed empty token sequence".to_string()));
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
        let f32_in = self.needs_f32_input();
        let will_chunk_causal = allow_causal_chunking
            && !f32_in
            && self.num_layers > 0
            && seq_len > CUDA_CAUSAL_CHUNK_TOKENS
            && matches!(attention_mask, AttentionMask::Causal)
            && !collect_profile;
        let factor_l0_plan = if will_chunk_causal || f32_in {
            None
        } else {
            try_plan_factor_l0_seqs(&[token_ids], seq_len, self.num_layers)
        };
        let transient_req = if will_chunk_causal {
            CUDA_CAUSAL_CHUNK_TOKENS
        } else {
            seq_len
        };
        let need_x_collapse =
            factor_l0_plan.is_some() || (self.use_layer_norm && self.has_output_norm);
        self.ensure_scratch_and_io_capacity(
            seq_len,
            transient_req,
            seq_len,
            need_x_collapse,
            factor_l0_plan.is_some(),
            false,
        )?;
        let gpu_vocab = self.vocab_vram_buf.is_some()
            && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        let mut x_preloaded_to_x_bda = false;
        let tok_ids_u32_arg = if gpu_vocab {
            self.verify_tokens_in_vocab(token_ids)?;
            Some(if let Some(ref plan) = factor_l0_plan {
                plan.unique_ids.as_slice()
            } else {
                token_ids
            })
        } else if will_chunk_causal {
            self.stage_chunked_tokens_to_x_bda(token_ids, vocab_embedder, mmap)?;
            x_preloaded_to_x_bda = true;
            None
        } else {
            if let Some(ref plan) = factor_l0_plan {
                self.stage_tokens_for_pass(&plan.unique_ids, 0, vocab_embedder, mmap)?;
            } else {
                self.stage_tokens_for_pass(token_ids, 0, vocab_embedder, mmap)?;
            }
            None
        };

        let (mask_type, kv_blocked_buf) = match attention_mask {
            AttentionMask::Causal => (0u32, Vec::new()),
            AttentionMask::Bidirectional => (1u32, Vec::new()),
            AttentionMask::BranchedCausal { chunk_eos_positions } => {
                let mut v = vec![0u32; seq_len];
                for &p in chunk_eos_positions {
                    if p < seq_len {
                        v[p] = 1;
                    }
                }
                (2u32, v)
            }
        };

        let is_slicable = matches!(self.pooling_type, PoolingType::LastToken | PoolingType::Cls);
        let apply_n1_slicing = self.num_layers > 0
            && is_slicable
            && !force_full_final_layer
            && seq_len > 1
            && crate::geru_env::gpu_collapse_l1_enabled();
        let n1_target_opt = if apply_n1_slicing {
            Some(if self.pooling_type == PoolingType::Cls {
                0u32
            } else {
                (seq_len - 1) as u32
            })
        } else {
            None
        };
        let target_arr = n1_target_opt.map(|p| [p]);
        let l1_targets_arg = target_arr.as_ref().map(|a| (&a[..], &a[..]));

        let mut layer_profiles = Vec::new();
        let (pooled, _) = self.execute_transformer_pass_inner(
            mmap,
            seq_len,
            seq_len,
            seq_len,
            0,
            0,
            mask_type,
            None,
            if mask_type == 2 { Some(&kv_blocked_buf) } else { None },
            None,
            None,
            1,
            None,
            true,
            false,
            l1_targets_arg,
            factor_l0_plan.as_ref(),
            tok_ids_u32_arg,
            token_type_ids,
            None,
            None,
            None,
            if collect_profile {
                Some(&mut layer_profiles)
            } else {
                None
            },
            allow_causal_chunking,
            x_preloaded_to_x_bda,
        )?;
        let emb = MultiResEmbedding::from_normalized_slice(&pooled);
        let flops = super::VulkanGpuEngine::compute_dense_flops_dims(
            self.d_model,
            self.d_ffn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.num_layers,
            self.has_q_norm,
            self.has_k_norm,
            seq_len,
            seq_len,
            mask_type != 1,
            apply_n1_slicing,
        );
        Ok((emb, flops, layer_profiles))
    }

    pub fn embed_batch_fused(
        &mut self,
        seqs: &[Vec<u32>],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        self.ctx.make_current().map_err(GeruError::Custom)?;
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        if seqs.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        if total_tokens == 0 {
            let zeros = vec![0.0f32; d_mrl];
            return Ok((
                vec![MultiResEmbedding::from_normalized_slice(&zeros); seqs.len()],
                FlopCounter::default(),
            ));
        }
        let gpu_token_cap = if self.d_model >= 2048 { 512usize } else { 1024usize };
        let single_doc_chunk_cap = if matches!(attention_mask, AttentionMask::Causal) {
            gpu_token_cap.min(CUDA_CAUSAL_CHUNK_TOKENS)
        } else {
            gpu_token_cap
        };
        let needs_per_doc = self.has_position_embd
            || matches!(attention_mask, AttentionMask::BranchedCausal { .. })
            || (seqs.len() == 1 && total_tokens > single_doc_chunk_cap);
        if needs_per_doc {
            let mut embeddings = Vec::with_capacity(seqs.len());
            let mut flops = FlopCounter::default();
            let zeros = vec![0.0f32; d_mrl];
            for doc in seqs {
                if doc.is_empty() {
                    embeddings.push(MultiResEmbedding::from_normalized_slice(&zeros));
                    continue;
                }
                let (e, df, _) = self.embed_tokens_with_profile(
                    doc,
                    vocab_embedder,
                    mmap,
                    attention_mask,
                    false,
                    false,
                )?;
                embeddings.push(e);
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
        if total_tokens > gpu_token_cap {
            let seq_lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
            let mut embeddings = Vec::with_capacity(seqs.len());
            let mut flops = FlopCounter::default();
            let zeros = vec![0.0f32; d_mrl];
            for chunk in crate::batch::plan_token_budget_chunks(&seq_lens, gpu_token_cap) {
                let sub = &seqs[chunk.start_doc..chunk.end_doc()];
                if sub.len() == 1 && sub[0].len() > gpu_token_cap {
                    let (e, sub_flops, _) = self.embed_tokens_with_profile(
                        &sub[0],
                        vocab_embedder,
                        mmap,
                        attention_mask,
                        false,
                        false,
                    )?;
                    embeddings.push(e);
                    flops.rmsnorm_flops += sub_flops.rmsnorm_flops;
                    flops.qkv_flops += sub_flops.qkv_flops;
                    flops.rope_flops += sub_flops.rope_flops;
                    flops.gqa_flops += sub_flops.gqa_flops;
                    flops.attn_out_flops += sub_flops.attn_out_flops;
                    flops.ffn_flops += sub_flops.ffn_flops;
                    flops.output_norm_flops += sub_flops.output_norm_flops;
                } else if sub.iter().all(|d| d.is_empty()) {
                    for _ in sub {
                        embeddings.push(MultiResEmbedding::from_normalized_slice(&zeros));
                    }
                } else {
                    let (sub_embs, sub_flops) = self.embed_batch_fused_chunk(
                        sub,
                        vocab_embedder,
                        mmap,
                        attention_mask,
                    )?;
                    embeddings.extend(sub_embs);
                    flops.rmsnorm_flops += sub_flops.rmsnorm_flops;
                    flops.qkv_flops += sub_flops.qkv_flops;
                    flops.rope_flops += sub_flops.rope_flops;
                    flops.gqa_flops += sub_flops.gqa_flops;
                    flops.attn_out_flops += sub_flops.attn_out_flops;
                    flops.ffn_flops += sub_flops.ffn_flops;
                    flops.output_norm_flops += sub_flops.output_norm_flops;
                }
            }
            return Ok((embeddings, flops));
        }
        self.embed_batch_fused_chunk(seqs, vocab_embedder, mmap, attention_mask)
    }

    pub(super) fn embed_batch_fused_chunk(
        &mut self,
        seqs: &[Vec<u32>],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        attention_mask: &AttentionMask,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::BatchForward);
        crate::diagnostics::set_pass_dims(total_tokens, seqs.len());
        if seqs.is_empty() || total_tokens == 0 {
            if self.mrl_dim == Some(0) {
                return Err(GeruError::InvalidConfig(
                    "mrl_dim must be non-zero (got Some(0))".to_string(),
                ));
            }
            let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
            let zeros = vec![0.0f32; d_mrl];
            return Ok((
                vec![MultiResEmbedding::from_normalized_slice(&zeros); seqs.len()],
                FlopCounter::default(),
            ));
        }
        let gpu_vocab = self.vocab_vram_buf.is_some()
            && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        let f32_in = self.needs_f32_input();
        let factor_l0_plan = if f32_in {
            None
        } else {
            try_plan_factor_l0_seqs(seqs, total_tokens, self.num_layers)
        };
        let is_slicable = matches!(self.pooling_type, PoolingType::LastToken | PoolingType::Cls);
        let collapse_l1_allowed = self.num_layers > 0
            && is_slicable
            && (!self.use_layer_norm || self.post_norm)
            && crate::geru_env::gpu_collapse_l1_enabled();
        let apply_l1_collapse = collapse_l1_allowed
            && seqs.len() < total_tokens
            && seqs.iter().all(|d| !d.is_empty());
        self.ensure_scratch_and_io_capacity(
            total_tokens.max(seqs.len()),
            total_tokens.max(seqs.len()),
            total_tokens,
            apply_l1_collapse || factor_l0_plan.is_some() || (self.use_layer_norm && self.has_output_norm),
            factor_l0_plan.is_some(),
            false,
        )?;
        let mut packed_toks = if gpu_vocab && factor_l0_plan.is_none() {
            let mut v = std::mem::take(&mut self.host_token_ids_u32);
            v.clear();
            v.reserve(total_tokens);
            v
        } else {
            Vec::new()
        };
        if gpu_vocab {
            for doc in seqs {
                self.verify_tokens_in_vocab(doc)?;
            }
        } else if let Some(ref plan) = factor_l0_plan {
            self.stage_tokens_for_pass(&plan.unique_ids, 0, vocab_embedder, mmap)?;
        }

        let mut q_positions = std::mem::take(&mut self.host_q_positions);
        q_positions.clear();
        let mut doc_spans = std::mem::take(&mut self.host_doc_spans);
        doc_spans.clear();
        let mut pool_indices = std::mem::take(&mut self.host_pool_indices);
        pool_indices.clear();
        let mut target_indices = std::mem::take(&mut self.host_target_indices);
        target_indices.clear();
        let mut q_slice_positions = std::mem::take(&mut self.host_q_slice_positions);
        q_slice_positions.clear();
        let mut tok_cursor = 0usize;
        for doc in seqs {
            let start = tok_cursor;
            let len = doc.len();
            if len > 0 && factor_l0_plan.is_none() {
                if gpu_vocab {
                    packed_toks.extend_from_slice(doc);
                } else {
                    self.stage_tokens_for_pass(doc, start * self.d_model, vocab_embedder, mmap)?;
                }
            }
            let end = start + len;
            for local_p in 0..len {
                q_positions.push(local_p as u32);
                doc_spans.push(start as u32);
                doc_spans.push(end as u32);
            }
            pool_indices.push(start as u32);
            pool_indices.push(end as u32);
            if apply_l1_collapse {
                let (t_idx, q_pos) = if self.pooling_type == PoolingType::Cls {
                    (start as u32, 0u32)
                } else {
                    ((end - 1) as u32, (len - 1) as u32)
                };
                target_indices.push(t_idx);
                q_slice_positions.push(q_pos);
            }
            tok_cursor = end;
        }
        let (mask_type, kv_blocked_buf) = match attention_mask {
            AttentionMask::Causal => (0u32, Vec::new()),
            AttentionMask::Bidirectional => (1u32, Vec::new()),
            AttentionMask::BranchedCausal { chunk_eos_positions } => {
                let mut v = vec![0u32; total_tokens];
                for &p in chunk_eos_positions {
                    if p < total_tokens {
                        v[p] = 1;
                    }
                }
                (2u32, v)
            }
        };
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        let l1_targets_arg = if apply_l1_collapse {
            Some((target_indices.as_slice(), q_slice_positions.as_slice()))
        } else {
            None
        };
        let (pooled_flat, _) = {
            let tok_ids_u32_arg = if gpu_vocab {
                Some(if let Some(ref plan) = factor_l0_plan {
                    plan.unique_ids.as_slice()
                } else {
                    packed_toks.as_slice()
                })
            } else {
                None
            };
            let pass_res = self.execute_transformer_pass(
                mmap,
                total_tokens,
                total_tokens,
                total_tokens,
                0,
                0,
                mask_type,
                Some(&q_positions),
                if mask_type == 2 {
                    Some(kv_blocked_buf.as_slice())
                } else {
                    None
                },
                Some(&doc_spans),
                Some(&pool_indices),
                seqs.len(),
                None,
                true,
                false,
                l1_targets_arg,
                factor_l0_plan.as_ref(),
                tok_ids_u32_arg,
                None,
                None,
                None,
                false,
                false,
            );
            if gpu_vocab && factor_l0_plan.is_none() {
                self.host_token_ids_u32 = packed_toks;
            }
            self.host_q_positions = q_positions;
            self.host_doc_spans = doc_spans;
            self.host_pool_indices = pool_indices;
            self.host_target_indices = target_indices;
            self.host_q_slice_positions = q_slice_positions;
            pass_res?
        };
        let mut results = Vec::with_capacity(seqs.len());
        for i in 0..seqs.len() {
            results.push(MultiResEmbedding::from_normalized_slice(
                &pooled_flat[i * d_mrl..(i + 1) * d_mrl],
            ));
        }
        let mut flops = FlopCounter::default();
        for doc in seqs {
            let doc_n1 = collapse_l1_allowed && doc.len() > 1;
            let df = super::VulkanGpuEngine::compute_dense_flops_dims(
                self.d_model,
                self.d_ffn,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.num_layers,
                self.has_q_norm,
                self.has_k_norm,
                doc.len(),
                doc.len(),
                mask_type != 1,
                doc_n1,
            );
            flops.rmsnorm_flops += df.rmsnorm_flops;
            flops.qkv_flops += df.qkv_flops;
            flops.rope_flops += df.rope_flops;
            flops.gqa_flops += df.gqa_flops;
            flops.attn_out_flops += df.attn_out_flops;
            flops.ffn_flops += df.ffn_flops;
            flops.output_norm_flops += df.output_norm_flops;
        }
        Ok((results, flops))
    }

    pub fn build_prefix_cache(
        &mut self,
        prefix_text: &str,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<PinnedPrefixKvCache, GeruError> {
        self.ctx.make_current().map_err(GeruError::Custom)?;
        let prefix_len = token_ids.len();
        if prefix_len == 0 {
            return Err(GeruError::Custom("Empty prefix text".to_string()));
        }
        self.clear_prefix_cache();
        self.ensure_scratch_and_io_capacity(prefix_len, prefix_len, prefix_len, false, false, false)?;
        let gpu_vocab = self.vocab_vram_buf.is_some()
            && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        let tok_ids_u32_arg = if gpu_vocab {
            self.verify_tokens_in_vocab(token_ids)?;
            Some(token_ids)
        } else {
            self.stage_tokens_for_pass(token_ids, 0, vocab_embedder, mmap)?;
            None
        };
        let mut cache = PinnedPrefixKvCache::new(
            prefix_text,
            token_ids,
            self.num_layers,
            self.n_kv_heads,
            self.head_dim,
        );
        let pending_vram_buf = if self.num_layers > 0 {
            self.try_alloc_vram_prefix_cache_buf(prefix_len)
        } else {
            None
        };
        if pending_vram_buf.is_some() {
            self.vram_peak_dirty = true;
        }
        let mut pfx_res = ActiveVramReservation::default();
        if let Some((ref buf, _, _, _)) = pending_vram_buf {
            pfx_res.update(buf.bytes);
        }
        let cap_dest = pending_vram_buf.as_ref().map(
            |&(ref _buf, layer_kv_bytes, v_offset_in_layer, layer_stride_bytes)| {
                VramPrefixCaptureDest {
                    base_ptr: _buf.ptr,
                    layer_kv_bytes,
                    v_offset_in_layer,
                    layer_stride_bytes,
                }
            },
        );
        let pass_res = self.execute_transformer_pass_inner(
            mmap,
            prefix_len,
            prefix_len,
            prefix_len,
            0,
            0,
            0,
            None,
            None,
            None,
            None,
            1,
            None,
            true,
            false,
            None,
            None,
            tok_ids_u32_arg,
            None,
            Some(&mut cache),
            None,
            cap_dest,
            None,
            false,
            false,
        );
        if let Err(e) = pass_res {
            if let Some((mut buf, _, _, _)) = pending_vram_buf {
                let api = &self.ctx.api;
                buf.destroy(api);
            }
            return Err(e);
        }
        if let Some((buf, _layer_kv_bytes, v_offset_in_layer, layer_stride_bytes)) = pending_vram_buf
        {
            let id = self.alloc_prefix_cache_id();
            self.vram_prefix_cache = Some(CudaVramPrefixCache {
                id,
                prefix_token_ids: cache.prefix_token_ids.clone(),
                prefix_len: cache.prefix_len,
                n_layers: cache.n_layers,
                n_kv_heads: cache.n_kv_heads,
                head_dim: cache.head_dim,
                kv_digest: compute_prefix_cache_digest(&cache),
                buf,
                v_offset_in_layer,
                layer_stride_bytes,
            });
            self.sync_accounted_vram();
            drop(pfx_res);
            self.configure_l2_pinning();
        }
        Ok(cache)
    }

    pub fn embed_with_prefix_cache(
        &mut self,
        cache: &PinnedPrefixKvCache,
        suffix_tokens: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        self.ctx.make_current().map_err(GeruError::Custom)?;
        let suffix_len = suffix_tokens.len();
        let total_seq_len = cache.prefix_len.checked_add(suffix_len).ok_or_else(|| {
            GeruError::InvalidConfig("Prefix + suffix token count overflow".to_string())
        })?;
        if suffix_len == 0 {
            return Err(GeruError::Custom("Empty suffix text".to_string()));
        }
        if cache.n_layers != self.num_layers
            || cache.n_kv_heads != self.n_kv_heads
            || cache.head_dim != self.head_dim
        {
            return Err(GeruError::Custom(format!(
                "Prefix cache geometry mismatch: cache=({}, {}, {}), engine=({}, {}, {})",
                cache.n_layers,
                cache.n_kv_heads,
                cache.head_dim,
                self.num_layers,
                self.n_kv_heads,
                self.head_dim
            )));
        }
        if cache.per_layer_k.len() != self.num_layers || cache.per_layer_v.len() != self.num_layers {
            return Err(GeruError::Custom(format!(
                "Prefix cache layer count mismatch: k={}, v={}, expected={}",
                cache.per_layer_k.len(),
                cache.per_layer_v.len(),
                self.num_layers
            )));
        }
        let expected_layer_elems = cache
            .prefix_len
            .checked_mul(self.n_kv_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or_else(|| GeruError::InvalidConfig("Prefix cache layer size overflow".to_string()))?;
        for l_idx in 0..self.num_layers {
            if cache.per_layer_k[l_idx].len() < expected_layer_elems
                || cache.per_layer_v[l_idx].len() < expected_layer_elems
            {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![expected_layer_elems as u64],
                    actual: vec![
                        cache.per_layer_k[l_idx].len() as u64,
                        cache.per_layer_v[l_idx].len() as u64,
                    ],
                    context: format!("CUDA prefix cache layer {l_idx} K/V slice too small"),
                });
            }
        }
        let _ = self.ensure_vram_prefix_cache_for(cache)?;
        self.ensure_scratch_and_io_capacity(
            suffix_len,
            suffix_len,
            total_seq_len,
            false,
            false,
            false,
        )?;
        let gpu_vocab = self.vocab_vram_buf.is_some()
            && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        let tok_ids_u32_arg = if gpu_vocab {
            self.verify_tokens_in_vocab(suffix_tokens)?;
            Some(suffix_tokens)
        } else {
            self.stage_tokens_for_pass(suffix_tokens, 0, vocab_embedder, mmap)?;
            None
        };
        let (pooled, _) = self.execute_transformer_pass(
            mmap,
            suffix_len,
            total_seq_len,
            total_seq_len,
            cache.prefix_len,
            cache.prefix_len,
            0,
            None,
            None,
            None,
            None,
            1,
            None,
            true,
            false,
            None,
            None,
            tok_ids_u32_arg,
            None,
            Some(cache),
            None,
            false,
            false,
        )?;
        let emb = MultiResEmbedding::from_normalized_slice(&pooled);
        let flops = super::VulkanGpuEngine::compute_dense_flops_dims(
            self.d_model,
            self.d_ffn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.num_layers,
            self.has_q_norm,
            self.has_k_norm,
            suffix_len,
            total_seq_len,
            true,
            false,
        );
        Ok((emb, flops))
    }

    pub fn embed_late_chunks(
        &mut self,
        chunks: &[&str],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        self.ctx.make_current().map_err(GeruError::Custom)?;
        if chunks.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        let plan = crate::batch::LateChunkPlan::plan_late_chunking(chunks, tokenizer);
        let seq_len = plan.total_tokens();
        let k_chunks = plan.num_chunks;
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LateChunkForward);
        crate::diagnostics::set_pass_dims(seq_len, k_chunks);
        if seq_len == 0 || k_chunks == 0 {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        self.ensure_scratch_and_io_capacity(seq_len, seq_len, seq_len, false, false, false)?;
        let gpu_vocab = self.vocab_vram_buf.is_some()
            && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        let tok_ids_u32_arg = if gpu_vocab {
            self.verify_tokens_in_vocab(&plan.packed_tokens)?;
            Some(plan.packed_tokens.as_slice())
        } else {
            self.stage_tokens_for_pass(&plan.packed_tokens, 0, vocab_embedder, mmap)?;
            None
        };

        let mut kv_blocked = vec![0u32; seq_len];
        let mut pool_indices = Vec::with_capacity(k_chunks * 2);
        for &eos_pos in &plan.chunk_eos_positions {
            if eos_pos < seq_len {
                kv_blocked[eos_pos] = 1;
            }
            pool_indices.push(eos_pos as u32);
            pool_indices.push((eos_pos + 1) as u32);
        }
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        let (pooled_flat, _) = self.execute_transformer_pass(
            mmap,
            seq_len,
            seq_len,
            seq_len,
            0,
            0,
            2,
            None,
            Some(&kv_blocked),
            None,
            Some(&pool_indices),
            k_chunks,
            Some(PoolingType::LastToken),
            true,
            false,
            None,
            None,
            tok_ids_u32_arg,
            None,
            None,
            None,
            false,
            false,
        )?;
        let mut embeddings = Vec::with_capacity(k_chunks);
        for i in 0..k_chunks {
            embeddings.push(MultiResEmbedding::from_normalized_slice(
                &pooled_flat[i * d_mrl..(i + 1) * d_mrl],
            ));
        }
        let mut flops = super::VulkanGpuEngine::compute_dense_flops_dims(
            self.d_model,
            self.d_ffn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.num_layers,
            self.has_q_norm,
            self.has_k_norm,
            seq_len,
            seq_len,
            true,
            false,
        );
        flops.output_norm_flops = (k_chunks as u64) * 4 * (self.d_model as u64);
        Ok((embeddings, flops))
    }

    pub fn rerank_tokenized(
        &mut self,
        candidates: &[(usize, Vec<u32>, std::ops::Range<usize>)],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        output_desc_opt: &Option<TensorDesc>,
    ) -> Result<(Vec<RerankResult>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        self.ctx.make_current().map_err(GeruError::Custom)?;
        if candidates.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::RerankForward);
        let max_seq_len = candidates.iter().map(|c| c.1.len()).max().unwrap_or(0);
        crate::diagnostics::set_pass_dims(max_seq_len, candidates.len());
        let scorer = RerankerScorer::from_tokenizer(tokenizer);
        let mut total_flops = FlopCounter::default();
        let mut results = Vec::with_capacity(candidates.len());

        // Reranker output head expects full un-sliced d_model hidden state; temporarily bypass mrl_dim.
        let saved_mrl = self.mrl_dim.take();
        let run_res: Result<(), GeruError> = (|| {
            for (candidate_idx, token_ids, doc_range) in candidates {
                let seq_len = token_ids.len();
                if seq_len == 0 {
                    return Err(GeruError::Custom(format!(
                        "Cannot rerank empty token sequence for candidate {}",
                        candidate_idx
                    )));
                }
                self.ensure_scratch_and_io_capacity(seq_len, seq_len, seq_len, false, false, true)?;
                let gpu_vocab = self.vocab_vram_buf.is_some()
                    && vocab_embedder.token_embd.ggml_type == GgmlType::BF16
                    && vocab_embedder.embed_scale == 1.0
                    && !vocab_embedder.hot_cache_enabled;
                let tok_ids_u32_arg = if gpu_vocab {
                    self.verify_tokens_in_vocab(token_ids)?;
                    Some(token_ids.as_slice())
                } else {
                    self.stage_tokens_for_pass(token_ids, 0, vocab_embedder, mmap)?;
                    None
                };
                let (final_normed, last_weights) = self.execute_transformer_pass(
                    mmap,
                    seq_len,
                    seq_len,
                    seq_len,
                    0,
                    0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    1,
                    Some(PoolingType::LastToken),
                    false,
                    true,
                    None,
                    None,
                    tok_ids_u32_arg,
                    None,
                    None,
                    None,
                    false,
                    false,
                )?;

                let score = if let Some(ref out_desc) = output_desc_opt {
                    let slice = mmap.global_tensor_slice(out_desc)?;
                    scorer.score_candidate(&final_normed, slice, out_desc.ggml_type, self.d_model)?
                } else {
                    let sum_h: f32 = final_normed.iter().sum();
                    (1.0 / (1.0 + (-sum_h * 0.05).exp())).clamp(0.001, 0.999)
                };
                let mut result = RerankResult::new(*candidate_idx, score);
                if let Some(ref weights) = last_weights {
                    let all_tokens: Vec<String> =
                        token_ids.iter().map(|&tid| tokenizer.decode(&[tid])).collect();
                    let doc_attribs =
                        extract_document_attributions(&all_tokens, weights, doc_range.clone());
                    if !doc_attribs.is_empty() {
                        result = result.with_attributions(doc_attribs);
                    }
                }
                results.push(result);
                let f = super::VulkanGpuEngine::compute_dense_flops_dims(
                    self.d_model,
                    self.d_ffn,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.num_layers,
                    self.has_q_norm,
                    self.has_k_norm,
                    seq_len,
                    seq_len,
                    true,
                    false,
                );
                total_flops.rmsnorm_flops += f.rmsnorm_flops;
                total_flops.qkv_flops += f.qkv_flops;
                total_flops.rope_flops += f.rope_flops;
                total_flops.gqa_flops += f.gqa_flops;
                total_flops.attn_out_flops += f.attn_out_flops;
                total_flops.ffn_flops += f.ffn_flops;
                total_flops.output_norm_flops += f.output_norm_flops;
            }
            Ok(())
        })();
        self.mrl_dim = saved_mrl;
        run_res?;
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok((results, total_flops))
    }
}
