// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Encoder forward pass and pinned layer norm / global embedding table extraction.

use crate::attention::execute_gqa_attention_with_positions;
use crate::attention::AttentionMask;
use crate::embedding::MultiResEmbedding;
use crate::error::GeruError;
use crate::gguf::GgufModel;
use crate::gguf::PoolingType;
use crate::kernels::fused_rmsnorm;
use crate::kernels::fused_residual_add_rmsnorm_batch;
use crate::kernels::fused_rmsnorm_batch;
use crate::quant::dequantize_row_to_f32;
use crate::types::TensorDesc;

use super::config::{FlopCounter, GeruEngine, PinnedLayerNorms};
use super::matmul_ops::{evaluate_fused_swiglu_ffn, evaluate_qkv_projections, fwht_128_f32_rows_in_place, fwht_128_f32_rows_in_place_mode, safe_matmul_biased};

// Helpers for safe tensor slicing and fallback dimension adaptation

#[inline]
pub(super) fn in_place_rms_norm(head: &mut [f32], gamma: &[f32], eps: f32) {
    crate::kernels::in_place_rms_norm(head, gamma, eps);
}

fn extract_bias_from_bytes(data: &[u8], desc: &Option<TensorDesc>, dim: usize) -> Option<Vec<f32>> {
    if let Some(d) = desc {
        let abs_start = d.abs_file_offset as usize;
        let byte_len = d.byte_len as usize;
        if abs_start.checked_add(byte_len).map_or(false, |end| end <= data.len()) {
            let bytes = &data[abs_start..abs_start + byte_len];
            let mut out = vec![0.0f32; dim];
            if dequantize_row_to_f32(bytes, d.ggml_type, 0, dim, &mut out).is_ok() {
                return Some(out);
            }
        }
    }
    None
}

pub(crate) fn extract_gamma_from_bytes(
    data: &[u8],
    desc: &Option<TensorDesc>,
    dim: usize,
    norm_plus_one: bool,
) -> Vec<f32> {
    if let Some(d) = desc {
        let abs_start = d.abs_file_offset as usize;
        let byte_len = d.byte_len as usize;
        if abs_start.checked_add(byte_len).map_or(false, |end| end <= data.len()) {
            let bytes = &data[abs_start..abs_start + byte_len];
            let mut out = vec![0.0f32; dim];
            if dequantize_row_to_f32(bytes, d.ggml_type, 0, dim, &mut out).is_ok() {
                if norm_plus_one {
                    for v in &mut out {
                        *v += 1.0;
                    }
                }
                return out;
            }
        }
    }
    vec![1.0f32; dim]
}

pub struct PinnedEncoderGlobals {
    pub(super) output_norm_bias: Option<Vec<f32>>,
    pub(super) token_embd_norm: Vec<f32>,
    pub(super) token_embd_norm_bias: Option<Vec<f32>>,
    pub(super) position_embd: Vec<f32>,
    pub(super) position_embd_rows: usize,
    pub(super) token_types: Vec<f32>,
    pub(super) token_types_rows: usize,
}

fn check_finite_f32_slice(name: &str, vals: &[f32]) -> Result<(), GeruError> {
    geru_format::validate_f32_scales_slice(vals).map_err(|v| {
        GeruError::Custom(format!(
            "[GERU-SECURITY] non-finite float in '{}' at element {} (bits={:#010x})",
            name, v.element_index, v.raw_bits
        ))
    })
}

pub(super) fn extract_2d_f32_table(
    data: &[u8],
    desc_opt: &Option<TensorDesc>,
    d_model: usize,
    max_ram_mb: Option<u64>,
) -> Result<(Vec<f32>, usize), GeruError> {
    let Some(d) = desc_opt.as_ref() else {
        return Ok((Vec::new(), 0));
    };
    let rows = if d.dims.len() >= 2 && d.dims[0] == d_model as u64 {
        usize::try_from(d.dims[1]).map_err(|_| {
            GeruError::InvalidConfig(format!(
                "Encoder table '{}' row count {} overflows usize",
                geru_format::sanitize_for_terminal(&d.name),
                d.dims[1]
            ))
        })?
    } else {
        return Ok((Vec::new(), 0));
    };
    if rows == 0 {
        return Ok((Vec::new(), 0));
    }
    let elems = rows.checked_mul(d_model).ok_or_else(|| {
        GeruError::InvalidConfig(format!(
            "Encoder table '{}' element count ({} * {}) overflows usize",
            geru_format::sanitize_for_terminal(&d.name),
            rows,
            d_model
        ))
    })?;
    let f32_bytes = (elems as u64).checked_mul(4).ok_or_else(|| {
        GeruError::InvalidConfig(format!(
            "Encoder table '{}' FP32 byte size overflows u64",
            geru_format::sanitize_for_terminal(&d.name)
        ))
    })?;
    if let Some(cap_mb) = max_ram_mb {
        let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
        if f32_bytes > cap_bytes {
            return Err(GeruError::InvalidConfig(format!(
                "--max-ram-mb {} MiB is below '{}' FP32 table footprint ({:.1} MiB)",
                cap_mb,
                geru_format::sanitize_for_terminal(&d.name),
                f32_bytes as f64 / (1024.0 * 1024.0)
            )));
        }
    }
    let abs_start = usize::try_from(d.abs_file_offset).map_err(|_| GeruError::InvalidTensorBounds {
        name: d.name.clone(),
        offset: d.abs_file_offset,
        size: d.byte_len,
        file_size: data.len() as u64,
    })?;
    let byte_len = usize::try_from(d.byte_len).map_err(|_| GeruError::InvalidTensorBounds {
        name: d.name.clone(),
        offset: d.abs_file_offset,
        size: d.byte_len,
        file_size: data.len() as u64,
    })?;
    let end = abs_start
        .checked_add(byte_len)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| GeruError::InvalidTensorBounds {
            name: d.name.clone(),
            offset: d.abs_file_offset,
            size: d.byte_len,
            file_size: data.len() as u64,
        })?;
    let row_bytes = d
        .ggml_type
        .checked_byte_size_for_elements(d_model)
        .ok_or_else(|| {
            GeruError::InvalidConfig(format!(
                "Encoder table '{}' row byte size overflow",
                geru_format::sanitize_for_terminal(&d.name)
            ))
        })?;
    let min_src = rows.checked_mul(row_bytes).ok_or_else(|| {
        GeruError::InvalidConfig(format!(
            "Encoder table '{}' source byte size overflow",
            geru_format::sanitize_for_terminal(&d.name)
        ))
    })?;
    if byte_len < min_src {
        return Err(GeruError::InvalidTensorBounds {
            name: d.name.clone(),
            offset: d.abs_file_offset,
            size: min_src as u64,
            file_size: byte_len as u64,
        });
    }
    let bytes = &data[abs_start..end];
    let mut out = vec![0.0f32; elems];
    for r in 0..rows {
        dequantize_row_to_f32(
            bytes,
            d.ggml_type,
            r,
            d_model,
            &mut out[r * d_model..(r + 1) * d_model],
        )?;
    }
    Ok((out, rows))
}

#[allow(clippy::too_many_arguments)]
pub fn extract_all_pinned_norms_and_encoder_globals(
    model: &GgufModel,
    mmap_data: &[u8],
    d_model: usize,
    d_ffn: usize,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    validate_finite: bool,
) -> Result<(Vec<PinnedLayerNorms>, Vec<f32>, PinnedEncoderGlobals), GeruError> {
    extract_all_pinned_norms_and_encoder_globals_with_cap(
        model,
        mmap_data,
        d_model,
        d_ffn,
        q_dim,
        kv_dim,
        head_dim,
        validate_finite,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_all_pinned_norms_and_encoder_globals_with_cap(
    model: &GgufModel,
    mmap_data: &[u8],
    d_model: usize,
    d_ffn: usize,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    validate_finite: bool,
    max_ram_mb: Option<u64>,
) -> Result<(Vec<PinnedLayerNorms>, Vec<f32>, PinnedEncoderGlobals), GeruError> {
    let norm_plus_one = model.hyperparams.norm_plus_one;
    let opt_check = |name: &str, v: &[f32]| -> Result<(), GeruError> {
        if validate_finite {
            check_finite_f32_slice(name, v)?;
        }
        Ok(())
    };
    let mut pinned_norms = Vec::with_capacity(model.layers.len());
    for layer in &model.layers {
        let attn_norm =
            extract_gamma_from_bytes(mmap_data, &layer.attn_norm, d_model, norm_plus_one);
        opt_check("attn_norm", &attn_norm)?;
        let attn_norm_bias = extract_bias_from_bytes(mmap_data, &layer.attn_norm_bias, d_model);
        if let Some(ref b) = attn_norm_bias {
            opt_check("attn_norm_bias", b)?;
        }
        let ffn_norm =
            extract_gamma_from_bytes(mmap_data, &layer.ffn_norm, d_model, norm_plus_one);
        opt_check("ffn_norm", &ffn_norm)?;
        let ffn_norm_bias = extract_bias_from_bytes(mmap_data, &layer.ffn_norm_bias, d_model);
        if let Some(ref b) = ffn_norm_bias {
            opt_check("ffn_norm_bias", b)?;
        }
        let attn_q_norm = match &layer.attn_q_norm {
            Some(_) => {
                let v = extract_gamma_from_bytes(
                    mmap_data,
                    &layer.attn_q_norm,
                    head_dim,
                    norm_plus_one,
                );
                opt_check("attn_q_norm", &v)?;
                Some(v)
            }
            None => None,
        };
        let attn_k_norm = match &layer.attn_k_norm {
            Some(_) => {
                let v = extract_gamma_from_bytes(
                    mmap_data,
                    &layer.attn_k_norm,
                    head_dim,
                    norm_plus_one,
                );
                opt_check("attn_k_norm", &v)?;
                Some(v)
            }
            None => None,
        };
        let attn_q_bias = extract_bias_from_bytes(mmap_data, &layer.attn_q_bias, q_dim);
        if let Some(ref b) = attn_q_bias {
            opt_check("attn_q_bias", b)?;
        }
        let attn_k_bias = extract_bias_from_bytes(mmap_data, &layer.attn_k_bias, kv_dim);
        if let Some(ref b) = attn_k_bias {
            opt_check("attn_k_bias", b)?;
        }
        let attn_v_bias = extract_bias_from_bytes(mmap_data, &layer.attn_v_bias, kv_dim);
        if let Some(ref b) = attn_v_bias {
            opt_check("attn_v_bias", b)?;
        }
        let attn_output_bias =
            extract_bias_from_bytes(mmap_data, &layer.attn_output_bias, d_model);
        if let Some(ref b) = attn_output_bias {
            opt_check("attn_output_bias", b)?;
        }
        let ffn_up_bias = extract_bias_from_bytes(mmap_data, &layer.ffn_up_bias, d_ffn);
        if let Some(ref b) = ffn_up_bias {
            opt_check("ffn_up_bias", b)?;
        }
        let ffn_down_bias = extract_bias_from_bytes(mmap_data, &layer.ffn_down_bias, d_model);
        if let Some(ref b) = ffn_down_bias {
            opt_check("ffn_down_bias", b)?;
        }
        let attn_post_norm = match &layer.attn_post_norm {
            Some(_) => {
                let v = extract_gamma_from_bytes(
                    mmap_data,
                    &layer.attn_post_norm,
                    d_model,
                    norm_plus_one,
                );
                opt_check("attn_post_norm", &v)?;
                v
            }
            None => Vec::new(),
        };
        let attn_post_norm_bias =
            extract_bias_from_bytes(mmap_data, &layer.attn_post_norm_bias, d_model);
        if let Some(ref b) = attn_post_norm_bias {
            opt_check("attn_post_norm_bias", b)?;
        }
        let ffn_post_norm = match &layer.ffn_post_norm {
            Some(_) => {
                let v = extract_gamma_from_bytes(
                    mmap_data,
                    &layer.ffn_post_norm,
                    d_model,
                    norm_plus_one,
                );
                opt_check("ffn_post_norm", &v)?;
                v
            }
            None => Vec::new(),
        };
        let ffn_post_norm_bias =
            extract_bias_from_bytes(mmap_data, &layer.ffn_post_norm_bias, d_model);
        if let Some(ref b) = ffn_post_norm_bias {
            opt_check("ffn_post_norm_bias", b)?;
        }
        pinned_norms.push(PinnedLayerNorms {
            attn_norm,
            attn_norm_bias,
            ffn_norm,
            ffn_norm_bias,
            attn_q_norm,
            attn_k_norm,
            attn_q_bias,
            attn_k_bias,
            attn_v_bias,
            attn_output_bias,
            ffn_up_bias,
            ffn_down_bias,
            attn_post_norm,
            attn_post_norm_bias,
            ffn_post_norm,
            ffn_post_norm_bias,
        });
    }

    let pinned_output_norm = if model.global_tensors.output_norm.is_some() {
        let v = extract_gamma_from_bytes(
            mmap_data,
            &model.global_tensors.output_norm,
            d_model,
            norm_plus_one,
        );
        opt_check("output_norm", &v)?;
        v
    } else if model.hyperparams.use_layer_norm || model.hyperparams.post_norm {
        Vec::new()
    } else {
        vec![1.0f32; d_model]
    };

    let output_norm_bias =
        extract_bias_from_bytes(mmap_data, &model.global_tensors.output_norm_bias, d_model);
    if let Some(ref b) = output_norm_bias {
        opt_check("output_norm_bias", b)?;
    }
    let token_embd_norm = if model.global_tensors.token_embd_norm.is_some() {
        let v = extract_gamma_from_bytes(
            mmap_data,
            &model.global_tensors.token_embd_norm,
            d_model,
            norm_plus_one,
        );
        opt_check("token_embd_norm", &v)?;
        v
    } else {
        Vec::new()
    };
    let token_embd_norm_bias = extract_bias_from_bytes(
        mmap_data,
        &model.global_tensors.token_embd_norm_bias,
        d_model,
    );
    if let Some(ref b) = token_embd_norm_bias {
        opt_check("token_embd_norm_bias", b)?;
    }
    let (position_embd, position_embd_rows) = extract_2d_f32_table(
        mmap_data,
        &model.global_tensors.position_embd,
        d_model,
        max_ram_mb,
    )?;
    opt_check("position_embd", &position_embd)?;
    let (token_types, token_types_rows) = extract_2d_f32_table(
        mmap_data,
        &model.global_tensors.token_types,
        d_model,
        max_ram_mb,
    )?;
    opt_check("token_types", &token_types)?;

    Ok((
        pinned_norms,
        pinned_output_norm,
        PinnedEncoderGlobals {
            output_norm_bias,
            token_embd_norm,
            token_embd_norm_bias,
            position_embd,
            position_embd_rows,
            token_types,
            token_types_rows,
        },
    ))
}

impl GeruEngine {
    pub(super) fn embed_tokens_encoder_cpu(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        eff_mask: &AttentionMask,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(GeruError::Custom("Empty token sequence".to_string()));
        }
        self.ensure_cpu_scratchpad_capacity(seq_len, seq_len, seq_len, true)?;
        self.scratchpad.reset_layer_for_seq_len(seq_len, false);

        let d_model = self.scratchpad.d_model;
        let d_mrl = super::config::EngineConfig::resolve_mrl_dim(
            self.config.mrl_dim,
            self.effective_embedding_length(),
        )?;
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
        let use_layer_norm = self.model.hyperparams.use_layer_norm;
        let post_norm = self.model.hyperparams.post_norm;
        let has_position_embd =
            self.model.hyperparams.has_position_embd || !self.pinned_position_embd.is_empty();
        let gelu_tanh = self.model.hyperparams.ffn_glu_tanh;

        let mut flops = FlopCounter::default();

        // 1. Gather token embeddings (`vocab_embedder.gather_embeddings` applies `embed_scale`),
        // then add learned position embeddings, `token_types` segment embeddings, and `token_embd_norm`.
        self.vocab_embedder.gather_embeddings(
            token_ids,
            &self.mmap,
            &mut self.scratchpad.hidden,
            d_model,
        )?;
        if !self.pinned_position_embd.is_empty() && self.position_embd_rows > 0 {
            for p in 0..seq_len {
                if p < self.position_embd_rows {
                    let src = &self.pinned_position_embd[p * d_model..(p + 1) * d_model];
                    let dst = &mut self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                    for i in 0..d_model {
                        dst[i] += src[i];
                    }
                }
            }
        }
        if !self.pinned_token_types.is_empty() && self.token_types_rows > 0 {
            for p in 0..seq_len {
                let tt_id = token_type_ids.and_then(|s| s.get(p).copied()).unwrap_or(0) as usize;
                if tt_id < self.token_types_rows {
                    let src = &self.pinned_token_types[tt_id * d_model..(tt_id + 1) * d_model];
                    let dst = &mut self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                    for i in 0..d_model {
                        dst[i] += src[i];
                    }
                }
            }
        }
        if !self.pinned_token_embd_norm.is_empty() {
            let gamma = &self.pinned_token_embd_norm;
            let beta = self.pinned_token_embd_norm_bias.as_deref();
            for p in 0..seq_len {
                crate::kernels::in_place_layer_norm(
                    &mut self.scratchpad.hidden[p * d_model..(p + 1) * d_model],
                    gamma,
                    beta,
                    eps,
                );
            }
            flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
        }

        let mut gate_tmp: Vec<f32> = Vec::new();
        let ffn_act_elems = seq_len
            .checked_mul(d_ffn)
            .ok_or_else(|| GeruError::InvalidConfig("Encoder ffn_act size overflow".to_string()))?;
        let mut ffn_act = vec![0.0f32; ffn_act_elems];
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
            let attn_norm_bias = pinned.attn_norm_bias.as_deref();
            let ffn_norm_gamma = &pinned.ffn_norm;
            let ffn_norm_bias = pinned.ffn_norm_bias.as_deref();
            let q_norm_gamma = pinned.attn_q_norm.as_deref();
            let k_norm_gamma = pinned.attn_k_norm.as_deref();
            let q_bias = pinned.attn_q_bias.as_deref();
            let k_bias = pinned.attn_k_bias.as_deref();
            let v_bias = pinned.attn_v_bias.as_deref();
            let o_bias = pinned.attn_output_bias.as_deref();
            let ffn_up_bias = pinned.ffn_up_bias.as_deref();
            let ffn_down_bias = pinned.ffn_down_bias.as_deref();

            self.scratchpad.ensure_normed_capacity(seq_len);
            if self.attn_proj.len() < seq_len * d_model {
                self.attn_proj.resize(seq_len * d_model, 0.0);
            }

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::RmsNorm);
            if post_norm {
                self.scratchpad.normed[..seq_len * d_model]
                    .copy_from_slice(&self.scratchpad.hidden[..seq_len * d_model]);
            } else if use_layer_norm {
                self.scratchpad.normed[..seq_len * d_model]
                    .copy_from_slice(&self.scratchpad.hidden[..seq_len * d_model]);
                for p in 0..seq_len {
                    crate::kernels::in_place_layer_norm(
                        &mut self.scratchpad.normed[p * d_model..(p + 1) * d_model],
                        attn_norm_gamma,
                        attn_norm_bias,
                        eps,
                    );
                }
                flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
            } else {
                fused_rmsnorm_batch(
                    &self.scratchpad.hidden[..seq_len * d_model],
                    attn_norm_gamma,
                    eps,
                    &mut self.scratchpad.normed[..seq_len * d_model],
                    d_model,
                    num_threads,
                )?;
                flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
            }

            if self.gpu_transform.has_hadamard_role("qkv") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.normed[..seq_len * d_model],
                    d_model,
                    self.gpu_transform.has_hadamard_2pass_role("qkv"),
                );
            }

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
            if has_position_embd {
                if let Some(qg) = q_norm_gamma {
                    for p in 0..seq_len {
                        for h in 0..n_heads {
                            let off = (p * n_heads + h) * head_dim;
                            in_place_rms_norm(
                                &mut self.scratchpad.q_buf[off..off + head_dim],
                                qg,
                                eps,
                            );
                        }
                    }
                    flops.rope_flops +=
                        (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                }
                if let Some(kg) = k_norm_gamma {
                    for p in 0..seq_len {
                        for h in 0..n_kv_heads {
                            let off = (p * n_kv_heads + h) * head_dim;
                            in_place_rms_norm(
                                &mut self.scratchpad.k_cache[off..off + head_dim],
                                kg,
                                eps,
                            );
                        }
                    }
                    flops.rope_flops +=
                        (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                }
            } else {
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
                    flops.rope_flops +=
                        (seq_len as u64) * (n_heads as u64) * 4 * (head_dim as u64);
                }
                if k_norm_gamma.is_some() {
                    flops.rope_flops +=
                        (seq_len as u64) * (n_kv_heads as u64) * 4 * (head_dim as u64);
                }
                flops.rope_flops +=
                    (seq_len as u64) * ((n_heads + n_kv_heads) as u64) * 3 * (head_dim as u64);
            }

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
                eff_mask,
                None,
                &mut self.scratchpad.attn_out[..seq_len * q_dim],
                false,
                num_threads,
            )?;
            let attn_pairs = match eff_mask {
                AttentionMask::Bidirectional => (seq_len * seq_len) as u64,
                _ => ((seq_len * (seq_len + 1)) / 2) as u64,
            };
            flops.gqa_flops += attn_pairs * (4 * head_dim as u64 + 3) * (n_heads as u64);

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::AttnOut);
            if self.gpu_transform.has_hadamard_role("wo") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.attn_out[..seq_len * q_dim],
                    q_dim,
                    self.gpu_transform.has_hadamard_2pass_role("wo"),
                );
            }

            safe_matmul_biased(
                &guard,
                &layer.attn_output,
                q_dim,
                d_model,
                &self.scratchpad.attn_out[..seq_len * q_dim],
                &mut self.scratchpad.q8_1_scratch,
                &mut self.q8_1_pair_scratch,
                &mut self.unified_scratch,
                &mut self.attn_proj[..seq_len * d_model],
                o_bias,
                num_threads,
            )?;
            flops.attn_out_flops += 2 * (seq_len as u64) * (d_model as u64) * (q_dim as u64);

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnNorm);
            if post_norm {
                if use_layer_norm {
                    for p in 0..seq_len {
                        let s = p * d_model;
                        let e = s + d_model;
                        crate::kernels::fused_residual_add_layer_norm(
                            &mut self.scratchpad.normed[s..e],
                            &mut self.scratchpad.hidden[s..e],
                            &self.attn_proj[s..e],
                            attn_norm_gamma,
                            attn_norm_bias,
                            eps,
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                } else {
                    for p in 0..seq_len {
                        let s = p * d_model;
                        let e = s + d_model;
                        crate::kernels::fused_residual_add_rmsnorm(
                            &mut self.scratchpad.hidden[s..e],
                            &self.attn_proj[s..e],
                            attn_norm_gamma,
                            eps,
                            &mut self.scratchpad.normed[s..e],
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
                }
                self.scratchpad.hidden[..seq_len * d_model]
                    .copy_from_slice(&self.scratchpad.normed[..seq_len * d_model]);
            } else {
                if !pinned.attn_post_norm.is_empty() {
                    if use_layer_norm {
                        let bias = pinned.attn_post_norm_bias.as_deref();
                        for p in 0..seq_len {
                            let s = p * d_model;
                            let e = s + d_model;
                            crate::kernels::in_place_layer_norm(
                                &mut self.attn_proj[s..e],
                                &pinned.attn_post_norm,
                                bias,
                                eps,
                            );
                        }
                    } else {
                        for p in 0..seq_len {
                            let s = p * d_model;
                            let e = s + d_model;
                            in_place_rms_norm(&mut self.attn_proj[s..e], &pinned.attn_post_norm, eps);
                        }
                    }
                }
                if use_layer_norm {
                    for p in 0..seq_len {
                        let s = p * d_model;
                        let e = s + d_model;
                        crate::kernels::fused_residual_add_layer_norm(
                            &mut self.scratchpad.normed[s..e],
                            &mut self.scratchpad.hidden[s..e],
                            &self.attn_proj[s..e],
                            ffn_norm_gamma,
                            ffn_norm_bias,
                            eps,
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                } else {
                    fused_residual_add_rmsnorm_batch(
                        &mut self.scratchpad.hidden[..seq_len * d_model],
                        &self.attn_proj[..seq_len * d_model],
                        ffn_norm_gamma,
                        eps,
                        &mut self.scratchpad.normed[..seq_len * d_model],
                        d_model,
                        num_threads,
                    )?;
                    flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
                }
            }

            if self.gpu_transform.has_hadamard_role("gate_up") {
                fwht_128_f32_rows_in_place_mode(
                    &mut self.scratchpad.normed[..seq_len * d_model],
                    d_model,
                    self.gpu_transform.has_hadamard_2pass_role("gate_up"),
                );
            }

            crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnGateUp);
            let has_gate = layer.ffn_gate.is_some()
                || layer
                    .other_tensors
                    .keys()
                    .any(|k| k.ends_with("ffn_gate_up.weight"));
            if !has_gate {
                safe_matmul_biased(
                    &guard,
                    &layer.ffn_up,
                    d_model,
                    d_ffn,
                    &self.scratchpad.normed[..seq_len * d_model],
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                    &mut ffn_act[..seq_len * d_ffn],
                    ffn_up_bias,
                    num_threads,
                )?;
                crate::kernels::in_place_gelu_f32_parallel(
                    &mut ffn_act[..seq_len * d_ffn],
                    gelu_tanh,
                    num_threads,
                )?;
                if self.gpu_transform.has_hadamard_role("wdown") {
                    fwht_128_f32_rows_in_place(&mut ffn_act[..seq_len * d_ffn], d_ffn);
                }
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                safe_matmul_biased(
                    &guard,
                    &layer.ffn_down,
                    d_ffn,
                    d_model,
                    &ffn_act[..seq_len * d_ffn],
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                    &mut self.attn_proj[..seq_len * d_model],
                    ffn_down_bias,
                    num_threads,
                )?;
                flops.ffn_flops += 4 * (seq_len as u64) * (d_model as u64) * (d_ffn as u64)
                    + (seq_len as u64) * 8 * (d_ffn as u64);
            } else {
                if gate_tmp.len() < seq_len * d_ffn {
                    gate_tmp.resize(seq_len * d_ffn, 0.0);
                }
                evaluate_fused_swiglu_ffn(
                    &guard,
                    layer,
                    d_model,
                    d_ffn,
                    seq_len,
                    &self.scratchpad.normed[..seq_len * d_model],
                    &mut ffn_act[..seq_len * d_ffn],
                    &mut gate_tmp[..seq_len * d_ffn],
                    num_threads,
                    &mut flops,
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                )?;
                if self.gpu_transform.has_hadamard_role("wdown") {
                    fwht_128_f32_rows_in_place(&mut ffn_act[..seq_len * d_ffn], d_ffn);
                }
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
                safe_matmul_biased(
                    &guard,
                    &layer.ffn_down,
                    d_ffn,
                    d_model,
                    &ffn_act[..seq_len * d_ffn],
                    &mut self.scratchpad.q8_1_scratch,
                    &mut self.q8_1_pair_scratch,
                    &mut self.unified_scratch,
                    &mut self.attn_proj[..seq_len * d_model],
                    ffn_down_bias,
                    num_threads,
                )?;
                flops.ffn_flops += 2 * (seq_len as u64) * (d_model as u64) * (d_ffn as u64);
            }

            if post_norm {
                if use_layer_norm {
                    for p in 0..seq_len {
                        let s = p * d_model;
                        let e = s + d_model;
                        crate::kernels::fused_residual_add_layer_norm(
                            &mut self.scratchpad.normed[s..e],
                            &mut self.scratchpad.hidden[s..e],
                            &self.attn_proj[s..e],
                            ffn_norm_gamma,
                            ffn_norm_bias,
                            eps,
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 5 * (d_model as u64);
                } else {
                    for p in 0..seq_len {
                        let s = p * d_model;
                        let e = s + d_model;
                        crate::kernels::fused_residual_add_rmsnorm(
                            &mut self.scratchpad.hidden[s..e],
                            &self.attn_proj[s..e],
                            ffn_norm_gamma,
                            eps,
                            &mut self.scratchpad.normed[s..e],
                        );
                    }
                    flops.rmsnorm_flops += (seq_len as u64) * 4 * (d_model as u64);
                }
                self.scratchpad.hidden[..seq_len * d_model]
                    .copy_from_slice(&self.scratchpad.normed[..seq_len * d_model]);
            } else {
                if !pinned.ffn_post_norm.is_empty() {
                    if use_layer_norm {
                        let bias = pinned.ffn_post_norm_bias.as_deref();
                        for p in 0..seq_len {
                            let s = p * d_model;
                            let e = s + d_model;
                            crate::kernels::in_place_layer_norm(
                                &mut self.attn_proj[s..e],
                                &pinned.ffn_post_norm,
                                bias,
                                eps,
                            );
                        }
                    } else {
                        for p in 0..seq_len {
                            let s = p * d_model;
                            let e = s + d_model;
                            in_place_rms_norm(
                                &mut self.attn_proj[s..e],
                                &pinned.ffn_post_norm,
                                eps,
                            );
                        }
                    }
                }
                for i in 0..seq_len * d_model {
                    self.scratchpad.hidden[i] += self.attn_proj[i];
                }
            }
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
        let mut pooled = vec![0.0f32; d_model];
        match self.model.hyperparams.pooling_type {
            PoolingType::LastToken | PoolingType::None => {
                let p_final = seq_len - 1;
                pooled.copy_from_slice(
                    &self.scratchpad.hidden[p_final * d_model..(p_final + 1) * d_model],
                );
            }
            PoolingType::Cls => {
                pooled.copy_from_slice(&self.scratchpad.hidden[0..d_model]);
            }
            PoolingType::Mean => {
                for p in 0..seq_len {
                    let h_p = &self.scratchpad.hidden[p * d_model..(p + 1) * d_model];
                    for i in 0..d_model {
                        pooled[i] += h_p[i];
                    }
                }
                let inv_len = 1.0 / (seq_len as f32);
                for v in &mut pooled {
                    *v *= inv_len;
                }
            }
        }

        if !self.pinned_output_norm.is_empty() {
            if use_layer_norm {
                crate::kernels::in_place_layer_norm(
                    &mut pooled,
                    &self.pinned_output_norm,
                    self.pinned_output_norm_bias.as_deref(),
                    eps,
                );
                flops.output_norm_flops += 5 * (d_model as u64);
            } else {
                let mut out_normed = vec![0.0f32; d_model];
                fused_rmsnorm(&pooled, &self.pinned_output_norm, eps, &mut out_normed);
                pooled = out_normed;
                flops.output_norm_flops += 4 * (d_model as u64);
            }
        }

        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Complete);
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::None);
        Ok((MultiResEmbedding::from_raw_hidden(&pooled, d_mrl), flops))
    }
}
