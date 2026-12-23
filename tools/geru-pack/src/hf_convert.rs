// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Direct HuggingFace `Safetensors` (`BF16`/`F16`/`F32`) + JSON Metadata/Tokenizer -> Standalone
//! Multimodal `.geru` (`v0.1`) Streaming Converter.
//!
//! Preserves native `BF16`/`F16` `token_embd.weight` (`0` subnormal collapse, `16 bits/elem`),
//! widens 1D RMSNorms to exact `F32`, and packs 2D layer GEMM matrices directly from `BF16`
//! (`(u16 as u32) << 16`) into pre-biased `Rowq8TetradU8F32` and `Blockq8TetradU8F16` VNNI panels!

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

use geru_format::{
    keys, AudioModalitySpec, GeneralMetadataSpec, GeruHeader, GeruKvValue, GeruStreamingWriter,
    GeruTensorPlan, GpuTransformSpec, ModalityDomain, StorageEncoding, TensorRole,
    TextModalitySpec, TokenizerMetadataSpec, VisionModalitySpec, FLAG_AUDIO_ENCODER,
    FLAG_LAYER_GROUPED_4K, FLAG_MRL_SUPPORTED, FLAG_TEXT_BACKBONE, FLAG_VISION_ENCODER,
    MODALITY_AUDIO, MODALITY_IMAGE, MODALITY_TEXT,
};
use geru_rt::quant::{bf16_to_f32, f16_to_f32};
use geru_rt::requant::{
    gpu_tc_i8_group128_payload_len_checked, gpu_tc_i8_group128_twin_payload_len_checked,
    gpu_tc_i8_row_payload_len_checked, q8_0_payload_len_checked, requant_16bit_tensor_into,
    requant_16bit_tensor_to_blockq8_panel_into, requant_16bit_tensor_to_rowq8_panel_into,
    requant_f32_tensor_to_blockq8_panel_into, requant_f32_tensor_to_rowq8_panel_into,
    requant_tensor_to_gpu_tc_i8_group128_transformed_into,
    requant_tensor_to_gpu_tc_i8_row_transformed_into,
    requant_tensors_to_gpu_tc_i8_group128_twin_transformed_into, rowq8_payload_len_checked,
    GpuWeightTransform,
};
use geru_rt::types::GgmlType;

use crate::safetensors::{
    parse_json_no_dup_keys, read_guarded_file_bytes, SafetensorsBundle, SafetensorsDtype,
    SafetensorsEntry, MAX_JSON_CONFIG_BYTES,
};
use crate::PackProfile;

/// Summary of a completed `Safetensors` or `GGUF` -> standalone `.geru` conversion.
#[derive(Debug, Clone)]
pub struct StandalonePackReport {
    pub architecture: String,
    pub model_name: String,
    pub source_format: String,
    pub layer_count: u32,
    pub hidden_size: u32,
    pub vocab_size: usize,
    pub tensor_count: usize,
    pub source_bytes: u64,
    pub output_bytes: u64,
    pub layers_region_bytes: u64,
    pub data_section_offset: u64,
    pub elapsed_secs: f64,
    pub header: GeruHeader,
}

#[derive(Debug, Clone)]
struct MappedSourceTensor {
    src_name: String,
    src_up_name: Option<String>,
    canon_name: String,
    modality: ModalityDomain,
    role: TensorRole,
    layer_index: i32,
    target_encoding: StorageEncoding,
    ggml_shape: Vec<u64>,
    role_sort_order: u8,
}

fn st_dtype_to_ggml(dtype: SafetensorsDtype) -> GgmlType {
    match dtype {
        SafetensorsDtype::BF16 => GgmlType::BF16,
        SafetensorsDtype::F16 => GgmlType::F16,
        SafetensorsDtype::F32 => GgmlType::F32,
    }
}

fn parse_blk_norm_layer(canon_name: &str, suffix: &str) -> Option<usize> {
    let rest = canon_name.strip_prefix("blk.")?;
    let idx_str = rest.strip_suffix(suffix)?;
    idx_str.parse::<usize>().ok()
}

fn decode_1d_norm_f32(
    bytes: &[u8],
    dtype: SafetensorsDtype,
    norm_plus_one: bool,
    src_name: &str,
) -> Result<Vec<f32>, String> {
    let safe_name = geru_format::sanitize_for_terminal(src_name);
    let elem_b = match dtype {
        SafetensorsDtype::F32 => 4,
        SafetensorsDtype::F16 | SafetensorsDtype::BF16 => 2,
    };
    if bytes.len() % elem_b != 0 {
        return Err(format!(
            "[GERU-SECURITY] 1D norm tensor '{}' byte length {} is not divisible by {}",
            safe_name,
            bytes.len(),
            elem_b
        ));
    }
    let n = bytes.len() / elem_b;
    let mut out = Vec::with_capacity(n);
    for (i, chunk) in bytes.chunks_exact(elem_b).enumerate() {
        let raw = match dtype {
            SafetensorsDtype::BF16 => bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            SafetensorsDtype::F16 => f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            SafetensorsDtype::F32 => {
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
            }
        };
        if !raw.is_finite() {
            return Err(format!(
                "[GERU-SECURITY] non-finite float ({}) in norm tensor '{}' at index {}",
                raw, safe_name, i
            ));
        }
        out.push(if norm_plus_one { 1.0 + raw } else { raw });
    }
    Ok(out)
}

fn plan_gpu_transform_spec(
    mapped_tensors: &[MappedSourceTensor],
    text_spec: &TextModalitySpec,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
) -> GpuTransformSpec {
    if !use_hadamard {
        return GpuTransformSpec::default();
    }
    let d_model = text_spec.hidden_size as usize;
    let head_dim = text_spec.head_dim as usize;
    let d_ffn = text_spec.ffn_size as usize;
    let n_layers = text_spec.layer_count as usize;
    if d_model == 0 || n_layers == 0 {
        return GpuTransformSpec::default();
    }

    let role_all_gpu_aligned = |roles: &[TensorRole], req_in_dim: Option<usize>| -> bool {
        let mut saw_any = false;
        for m in mapped_tensors {
            if m.layer_index < 0 || !roles.contains(&m.role) {
                continue;
            }
            saw_any = true;
            let in_dim = m.ggml_shape[0] as usize;
            if in_dim == 0 || in_dim % 128 != 0 {
                return false;
            }
            if let Some(exp) = req_in_dim {
                if in_dim != exp {
                    return false;
                }
            }
            if !matches!(
                m.target_encoding,
                StorageEncoding::GpuTcI8Row
                    | StorageEncoding::GpuTcI8Group128
                    | StorageEncoding::UnifiedI8Row
                    | StorageEncoding::UnifiedI8RowG128Aux
            ) {
                return false;
            }
        }
        saw_any
    };

    let has_all_norms = |suffix: &str| -> bool {
        let mut seen = std::collections::HashSet::with_capacity(n_layers.min(4096));
        for m in mapped_tensors {
            if let Some(l) = parse_blk_norm_layer(&m.canon_name, suffix) {
                if l < n_layers && (m.ggml_shape.first().copied().unwrap_or(0) as usize) == d_model {
                    seen.insert(l);
                }
            }
        }
        seen.len() == n_layers
    };

    let qkv_ok = d_model % 128 == 0
        && has_all_norms(".attn_norm.weight")
        && role_all_gpu_aligned(
            &[TensorRole::AttnQ, TensorRole::AttnK, TensorRole::AttnV],
            Some(d_model),
        );
    let wo_ok = head_dim > 0
        && head_dim % 128 == 0
        && role_all_gpu_aligned(&[TensorRole::AttnOut], None);
    let gate_up_ok = d_model % 128 == 0
        && has_all_norms(".ffn_norm.weight")
        && role_all_gpu_aligned(
            &[TensorRole::FfnGate, TensorRole::FfnUp, TensorRole::FfnGateUpTwin],
            Some(d_model),
        );
    let wdown_ok =
        d_ffn % 128 == 0 && role_all_gpu_aligned(&[TensorRole::FfnDown], Some(d_ffn));
    let has_up_bias = mapped_tensors
        .iter()
        .any(|m| m.canon_name.ends_with(".ffn_up.bias"));
    let has_gated_ffn = role_all_gpu_aligned(&[TensorRole::FfnGate], Some(d_model))
        && role_all_gpu_aligned(&[TensorRole::FfnUp], Some(d_model));
    let wdown_2pass_ok = wdown_ok
        && fast_per_row
        && enable_smooth_wdown
        && has_gated_ffn
        && !has_up_bias
        && (256..=16384).contains(&d_ffn);

    let has_layer_norm_bias = mapped_tensors.iter().any(|m| {
        m.canon_name.ends_with(".attn_norm.bias") || m.canon_name.ends_with(".ffn_norm.bias")
    });
    let q_dim = (text_spec.head_count as usize).saturating_mul(head_dim);
    let qkv_2pass_ok = qkv_ok
        && use_hadamard_2pass
        && fast_per_row
        && !has_layer_norm_bias
        && (256..=4096).contains(&d_model);
    let wo_2pass_ok = wo_ok
        && use_hadamard_2pass
        && fast_per_row
        && (256..=4096).contains(&q_dim);
    let gate_up_2pass_ok = gate_up_ok
        && use_hadamard_2pass
        && fast_per_row
        && !has_layer_norm_bias
        && (256..=4096).contains(&d_model);

    let mut roles = Vec::new();
    let mut h2p_roles = Vec::new();
    if qkv_ok {
        roles.push("qkv");
        if qkv_2pass_ok {
            h2p_roles.push("qkv");
        }
    }
    if wo_ok {
        roles.push("wo");
        if wo_2pass_ok {
            h2p_roles.push("wo");
        }
    }
    if gate_up_ok {
        roles.push("gate_up");
        if gate_up_2pass_ok {
            h2p_roles.push("gate_up");
        }
    }
    if wdown_ok {
        roles.push("wdown");
        if wdown_2pass_ok {
            h2p_roles.push("wdown");
        }
    }
    // Fold pre-FFN `gamma_ffn` offline ONLY into `FfnGateUpTwin` (`GpuTcI8Group128`, which has
    // 1 scale per 128-element block matching `H_128`!). Keep `gamma_attn` online (and keep
    // `gamma_ffn` online in `--fast-per-row` split `GpuTcI8Row` mode) so single-scale-per-row
    // weights never amplify inter-block RMSNorm scale differences.
    let has_twin_group128 = mapped_tensors.iter().any(|m| {
        m.role == TensorRole::FfnGateUpTwin && m.target_encoding == StorageEncoding::GpuTcI8Group128
    });
    let gamma_folded = !fast_per_row && gate_up_ok && has_twin_group128;
    let gamma_folded_roles = if gamma_folded {
        "ffn".to_string()
    } else {
        String::new()
    };
    let hadamard_block = if roles.is_empty() { 0 } else { 128 };
    GpuTransformSpec {
        gamma_folded,
        gamma_folded_roles,
        hadamard_block,
        hadamard_roles: roles.join(","),
        hadamard_2pass_roles: h2p_roles.join(","),
    }
}

fn hf_row_l2_norms(
    bytes: &[u8],
    dtype: SafetensorsDtype,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    src_name: &str,
) -> Result<Vec<f32>, String> {
    let safe_name = geru_format::sanitize_for_terminal(src_name);
    let elem_bytes = match dtype {
        SafetensorsDtype::F32 => 4usize,
        SafetensorsDtype::F16 | SafetensorsDtype::BF16 => 2usize,
    };
    let row_bytes = in_dim
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("row byte size overflow on '{}'", safe_name))?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("tensor byte size overflow on '{}'", safe_name))?;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "[GERU-SECURITY] '{}' source {} B < expected {} B",
            safe_name,
            bytes.len(),
            expected_bytes
        ));
    }
    let mut out = vec![0.0f32; rows];
    if rows == 0 || in_dim == 0 {
        return Ok(out);
    }
    let workers = num_threads.clamp(1, rows);
    let rows_per_worker = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut row_base = 0usize;
        let mut rest = out.as_mut_slice();
        while row_base < rows {
            let count = (rows - row_base).min(rows_per_worker);
            let (chunk, next_rest) = rest.split_at_mut(count);
            rest = next_rest;
            let slice = &bytes[row_base * row_bytes..(row_base + count) * row_bytes];
            scope.spawn(move || {
                for local_r in 0..count {
                    let row_slice = &slice[local_r * row_bytes..(local_r + 1) * row_bytes];
                    let mut ss = 0.0f64;
                    match dtype {
                        SafetensorsDtype::BF16 => {
                            for c in row_slice.chunks_exact(2) {
                                let vf = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                                ss += vf * vf;
                            }
                        }
                        SafetensorsDtype::F16 => {
                            for c in row_slice.chunks_exact(2) {
                                let vf = f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                                ss += vf * vf;
                            }
                        }
                        SafetensorsDtype::F32 => {
                            for c in row_slice.chunks_exact(4) {
                                let vf = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                                ss += vf * vf;
                            }
                        }
                    }
                    chunk[local_r] = ss.sqrt() as f32;
                }
            });
            row_base += count;
        }
    });
    Ok(out)
}

fn hf_col_l2_norms(
    bytes: &[u8],
    dtype: SafetensorsDtype,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    src_name: &str,
) -> Result<Vec<f32>, String> {
    let safe_name = geru_format::sanitize_for_terminal(src_name);
    let elem_bytes = match dtype {
        SafetensorsDtype::F32 => 4usize,
        SafetensorsDtype::F16 | SafetensorsDtype::BF16 => 2usize,
    };
    let row_bytes = in_dim
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("row byte size overflow on '{}'", safe_name))?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("tensor byte size overflow on '{}'", safe_name))?;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "[GERU-SECURITY] '{}' source {} B < expected {} B",
            safe_name,
            bytes.len(),
            expected_bytes
        ));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(vec![0.0f32; in_dim]);
    }
    let workers = num_threads.clamp(1, rows);
    let rows_per_worker = rows.div_ceil(workers);
    let mut col_ss = vec![0.0f64; in_dim];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut row_base = 0usize;
        while row_base < rows {
            let count = (rows - row_base).min(rows_per_worker);
            let slice = &bytes[row_base * row_bytes..(row_base + count) * row_bytes];
            handles.push(scope.spawn(move || {
                let mut local_ss = vec![0.0f64; in_dim];
                for local_r in 0..count {
                    let row_slice = &slice[local_r * row_bytes..(local_r + 1) * row_bytes];
                    match dtype {
                        SafetensorsDtype::BF16 => {
                            for (j, c) in row_slice.chunks_exact(2).enumerate() {
                                let vf = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                                local_ss[j] += vf * vf;
                            }
                        }
                        SafetensorsDtype::F16 => {
                            for (j, c) in row_slice.chunks_exact(2).enumerate() {
                                let vf = f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                                local_ss[j] += vf * vf;
                            }
                        }
                        SafetensorsDtype::F32 => {
                            for (j, c) in row_slice.chunks_exact(4).enumerate() {
                                let vf = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                                local_ss[j] += vf * vf;
                            }
                        }
                    }
                }
                local_ss
            }));
            row_base += count;
        }
        for h in handles {
            let local_ss = h.join().expect("col norm worker panicked");
            for (dst, src) in col_ss.iter_mut().zip(local_ss) {
                *dst += src;
            }
        }
    });
    Ok(col_ss.into_iter().map(|s| s.sqrt() as f32).collect())
}

fn validate_hf_src_tensor_finite(
    src_name: &str,
    dtype: SafetensorsDtype,
    data: &[u8],
) -> Result<(), String> {
    let safe = geru_format::sanitize_for_terminal(src_name);
    match dtype {
        SafetensorsDtype::BF16 => geru_format::validate_bf16_scales_bytes(data).map_err(|e| {
            format!(
                "[GERU-SECURITY] non-finite BF16 element in '{}': {:?}",
                safe, e
            )
        }),
        SafetensorsDtype::F16 => geru_format::validate_f16_scales_bytes(data).map_err(|e| {
            format!(
                "[GERU-SECURITY] non-finite F16 element in '{}': {:?}",
                safe, e
            )
        }),
        SafetensorsDtype::F32 => validate_f32_le_finite(src_name, data),
    }
}

fn compute_hf_layer_smooth_wdown_scales(
    bundle: &SafetensorsBundle,
    gate_src_name: &str,
    up_src_name: &str,
    down_src_name: &str,
    d_model: usize,
    d_ffn: usize,
    num_threads: usize,
) -> Result<Vec<f32>, String> {
    let get_bytes = |name: &str| -> Result<(SafetensorsDtype, &[u8]), String> {
        let safe = geru_format::sanitize_for_terminal(name);
        let entry = bundle
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing source tensor '{}'", safe))?;
        let bytes = bundle.tensor_bytes(entry)?;
        validate_hf_src_tensor_finite(name, entry.dtype, bytes)?;
        Ok((entry.dtype, bytes))
    };
    let (gate_ty, gate_bytes) = get_bytes(gate_src_name)?;
    let (up_ty, up_bytes) = get_bytes(up_src_name)?;
    let (down_ty, down_bytes) = get_bytes(down_src_name)?;

    let gate_l2 = hf_row_l2_norms(gate_bytes, gate_ty, d_model, d_ffn, num_threads, gate_src_name)?;
    let up_l2 = hf_row_l2_norms(up_bytes, up_ty, d_model, d_ffn, num_threads, up_src_name)?;
    let down_l2 = hf_col_l2_norms(down_bytes, down_ty, d_ffn, d_model, num_threads, down_src_name)?;

    let mut raw = vec![1.0f64; d_ffn];
    let eps = 1e-12f64;
    for j in 0..d_ffn {
        let g = (gate_l2[j] as f64).max(eps);
        let u = (up_l2[j] as f64).max(eps);
        let dl = (down_l2[j] as f64).max(eps);
        raw[j] = (g * u).sqrt() / dl.powf(1.25);
    }
    let mean_log = raw.iter().map(|&v| v.max(eps).ln()).sum::<f64>() / (d_ffn as f64);
    let inv_gm = (-mean_log).exp();
    Ok(raw
        .into_iter()
        .map(|v| {
            let c = (v * inv_gm).clamp(0.25, 4.0);
            if c.is_finite() && c > 0.0 {
                c as f32
            } else {
                1.0f32
            }
        })
        .collect())
}

/// Converts a HuggingFace `Safetensors` checkpoint directory directly into a standalone `.geru`
/// container using the default unified CPU+GPU zero-copy profile (`geru.layout = "unified_fast_row"`, `H_128`).
pub fn convert_hf_to_standalone_geru(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_options(
        hf_path,
        output_path,
        num_threads,
        PackProfile::Unified,
        true,
    )
}

/// Converts a HuggingFace `Safetensors` checkpoint directory directly into a standalone `.geru`
/// container under the selected [`PackProfile`] (`Unified` or `Gpu`).
pub fn convert_hf_to_standalone_geru_with_profile(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_options(
        hf_path,
        output_path,
        num_threads,
        profile,
        true,
    )
}

/// Converts a HuggingFace `Safetensors` checkpoint directory directly into a standalone `.geru`
/// container under the selected [`PackProfile`] and explicit Hadamard/gamma-fold toggle.
pub fn convert_hf_to_standalone_geru_with_options(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_options_ex(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        false,
    )
}

/// Extended HuggingFace `.safetensors` -> standalone `.geru` converter supporting `fast_per_row`
/// (`GpuTcI8Row` encoding 8 across all 7 linear roles + `H_128`, split gate/up, online `gamma_ffn`).
pub fn convert_hf_to_standalone_geru_with_options_ex(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_options_full(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        false,
    )
}

/// Full HuggingFace `.safetensors` -> standalone `.geru` converter honoring `enable_smooth_wdown`.
pub fn convert_hf_to_standalone_geru_with_options_full(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_options_overwrite(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        true,
    )
}

/// Full HuggingFace `.safetensors` -> standalone `.geru` converter with explicit overwrite control (`--force`).
#[allow(clippy::too_many_arguments)]
pub fn convert_hf_to_standalone_geru_with_options_overwrite(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    overwrite: bool,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_mrl_dims_ex(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        false,
        overwrite,
        &[],
    )
}

/// Extended HuggingFace `.safetensors` -> standalone `.geru` converter supporting opt-in 2-pass `H_128` (`use_hadamard_2pass`).
#[allow(clippy::too_many_arguments)]
pub fn convert_hf_to_standalone_geru_with_options_overwrite_ex(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
    overwrite: bool,
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_mrl_dims_ex(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        use_hadamard_2pass,
        overwrite,
        &[],
    )
}

/// Full HuggingFace `.safetensors` -> standalone `.geru` converter with explicit overwrite and MRL dimension list.
#[allow(clippy::too_many_arguments)]
pub fn convert_hf_to_standalone_geru_with_mrl_dims(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    overwrite: bool,
    mrl_dims: &[u32],
) -> Result<StandalonePackReport, String> {
    convert_hf_to_standalone_geru_with_mrl_dims_ex(
        hf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        false,
        overwrite,
        mrl_dims,
    )
}

/// Full HuggingFace `.safetensors` -> standalone `.geru` converter with opt-in 2-pass `H_128`, overwrite, and MRL dimension list.
#[allow(clippy::too_many_arguments)]
pub fn convert_hf_to_standalone_geru_with_mrl_dims_ex(
    hf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
    overwrite: bool,
    mrl_dims: &[u32],
) -> Result<StandalonePackReport, String> {
    if enable_smooth_wdown && profile == PackProfile::Unified {
        return Err(
            "--fast-per-row-smooth-wdown is incompatible with unified_fast_row".to_string(),
        );
    }
    let fast_per_row = fast_per_row || enable_smooth_wdown || profile == PackProfile::Unified;
    if use_hadamard_2pass && (!use_hadamard || !fast_per_row) {
        return Err(
            "--hadamard-2pass requires Hadamard transform and fast-per-row layout".to_string(),
        );
    }
    let t0 = Instant::now();
    let threads = num_threads.max(1);

    let bundle = SafetensorsBundle::open(hf_path)?;
    let root_dir = &bundle.root_dir;

    let cfg_bytes = bundle.config_bytes.get("config.json").ok_or_else(|| {
        format!(
            "missing required HuggingFace config.json in '{}'",
            geru_format::sanitize_for_terminal(&root_dir.display().to_string())
        )
    })?;
    let cfg_json = parse_json_no_dup_keys(cfg_bytes, "config.json")?;

    let pooling_type = extract_pooling_type_from_bytes(
        bundle
            .config_bytes
            .get("1_Pooling/config.json")
            .map(Vec::as_slice),
        &cfg_json,
    )?;

    // Discover mapped tensors & validate required backbone tensors
    let mapped_tensors = plan_hf_tensors_with_profile_ex(&bundle.tensors, profile, fast_per_row)?;
    let embd_plan = mapped_tensors
        .iter()
        .find(|m| m.role == TensorRole::TokenEmbd && m.layer_index == -1)
        .ok_or_else(|| "missing embed_tokens.weight / token_embd.weight in Safetensors".to_string())?;
    let embd_vocab_size = usize::try_from(embd_plan.ggml_shape[1])
        .map_err(|_| "vocab_size overflows usize".to_string())?;
    if embd_vocab_size == 0 || embd_vocab_size > geru_format::MAX_KV_ARRAY_LEN {
        return Err(format!(
            "[GERU-SECURITY] embed_tokens vocab_size {} invalid or exceeds MAX_KV_ARRAY_LEN ({})",
            embd_vocab_size,
            geru_format::MAX_KV_ARRAY_LEN
        ));
    }
    let embd_hidden_size = u32::try_from(embd_plan.ggml_shape[0])
        .map_err(|_| "hidden_size overflows u32".to_string())?;
    let discovered_layers_i32 = mapped_tensors
        .iter()
        .filter(|m| m.layer_index >= 0)
        .map(|m| m.layer_index + 1)
        .max()
        .unwrap_or(0);
    if discovered_layers_i32 > geru_format::MAX_LAYER_INDEX + 1 {
        return Err(format!(
            "[GERU-SECURITY] discovered layer count {} exceeds MAX_LAYER_INDEX + 1 ({})",
            discovered_layers_i32,
            geru_format::MAX_LAYER_INDEX + 1
        ));
    }
    let discovered_layers = u32::try_from(discovered_layers_i32)
        .map_err(|_| "discovered_layers overflows u32".to_string())?;

    let (general_spec, mut text_spec, extra_text_kv, vision_opt, audio_opt) =
        extract_hf_model_specs(
            root_dir,
            &cfg_json,
            &pooling_type,
            embd_hidden_size,
            discovered_layers,
            &bundle,
        )?;
    crate::validate_mrl_dims_for_hidden(mrl_dims, text_spec.hidden_size)?;
    if !mrl_dims.is_empty() {
        text_spec.mrl_dims = mrl_dims.to_vec();
    }

    let tokenizer_spec = extract_hf_tokenizer_spec_with_cached(
        root_dir,
        &cfg_json,
        embd_vocab_size,
        bundle.config_bytes.get("tokenizer.json").map(Vec::as_slice),
        bundle
            .config_bytes
            .get("tokenizer_config.json")
            .map(Vec::as_slice),
    )?;

    let mut kv_map: BTreeMap<String, GeruKvValue> = BTreeMap::new();
    for (k, v) in general_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }
    for (k, v) in text_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }
    for (k, v) in extra_text_kv {
        kv_map.insert(k, v);
    }
    for (k, v) in tokenizer_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }

    let mut flags = FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K;
    let mut modality_mask = MODALITY_TEXT;
    if !text_spec.mrl_dims.is_empty() {
        flags |= FLAG_MRL_SUPPORTED;
    }
    if let Some(ref vis) = vision_opt {
        flags |= FLAG_VISION_ENCODER;
        modality_mask |= MODALITY_IMAGE;
        for (k, v) in vis.to_kv_entries() {
            kv_map.insert(k, v);
        }
    }
    if let Some(ref aud) = audio_opt {
        flags |= FLAG_AUDIO_ENCODER;
        modality_mask |= MODALITY_AUDIO;
        for (k, v) in aud.to_kv_entries() {
            kv_map.insert(k, v);
        }
    }

    let plans: Vec<GeruTensorPlan> = mapped_tensors
        .iter()
        .map(|m| GeruTensorPlan {
            name: m.canon_name.clone(),
            modality: m.modality,
            role: m.role,
            layer_index: m.layer_index,
            encoding: m.target_encoding,
            shape: m.ggml_shape.clone(),
        })
        .collect();

    let _ = crate::populate_gpu_dma_metadata(&plans, &mut kv_map, &mut flags)?;

    let gpu_transform = plan_gpu_transform_spec(
        &mapped_tensors,
        &text_spec,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        use_hadamard_2pass,
    );
    gpu_transform.write_kv_map(&mut kv_map);

    let mut layer_smooth_scales: std::collections::HashMap<usize, Vec<f32>> =
        std::collections::HashMap::new();
    let has_up_bias = mapped_tensors
        .iter()
        .any(|m| m.canon_name.ends_with(".ffn_up.bias"));
    if profile == PackProfile::Gpu && fast_per_row && enable_smooth_wdown && !has_up_bias {
        let mut by_layer: std::collections::HashMap<
            usize,
            (Option<&MappedSourceTensor>, Option<&MappedSourceTensor>, Option<&MappedSourceTensor>),
        > = std::collections::HashMap::new();
        for m in &mapped_tensors {
            if m.layer_index < 0 || m.target_encoding != StorageEncoding::GpuTcI8Row {
                continue;
            }
            if let Ok(l) = usize::try_from(m.layer_index) {
                let entry = by_layer.entry(l).or_insert((None, None, None));
                match m.role {
                    TensorRole::FfnGate => entry.0 = Some(m),
                    TensorRole::FfnUp => entry.1 = Some(m),
                    TensorRole::FfnDown => entry.2 = Some(m),
                    _ => {}
                }
            }
        }
        for (l, (gate_opt, up_opt, down_opt)) in by_layer {
            if let (Some(gm), Some(um), Some(dm)) = (gate_opt, up_opt, down_opt) {
                let g_in = gm.ggml_shape[0] as usize;
                let g_out = gm.ggml_shape[1] as usize;
                let u_in = um.ggml_shape[0] as usize;
                let u_out = um.ggml_shape[1] as usize;
                let d_in = dm.ggml_shape[0] as usize;
                let d_out = dm.ggml_shape[1] as usize;
                if d_in > 0 && d_in == g_out && d_in == u_out && d_out > 0 && d_out == g_in && d_out == u_in {
                    let s = compute_hf_layer_smooth_wdown_scales(
                        &bundle,
                        &gm.src_name,
                        &um.src_name,
                        &dm.src_name,
                        d_out,
                        d_in,
                        threads,
                    )?;
                    layer_smooth_scales.insert(l, s);
                }
            }
        }
    }

    if profile == PackProfile::Unified {
        kv_map.insert(
            geru_format::keys::GERU_LAYOUT.into(),
            GeruKvValue::String(geru_format::LAYOUT_UNIFIED_FAST_ROW.into()),
        );
        kv_map.insert(
            geru_format::keys::GPU_FAST_PER_ROW.into(),
            GeruKvValue::Bool(true),
        );
        kv_map.insert(
            geru_format::keys::GPU_SMOOTH_WDOWN.into(),
            GeruKvValue::Bool(false),
        );
    } else if profile == PackProfile::Gpu {
        let smooth_wdown_active = !layer_smooth_scales.is_empty();
        let gpu_layout = if smooth_wdown_active {
            geru_format::LAYOUT_GPU_FAST_ROW_SMOOTH
        } else if fast_per_row {
            geru_format::LAYOUT_GPU_FAST_ROW
        } else {
            geru_format::LAYOUT_GROUP128_STRICT
        };
        kv_map.insert(
            geru_format::keys::GERU_LAYOUT.into(),
            GeruKvValue::String(gpu_layout.into()),
        );
        kv_map.insert(
            geru_format::keys::GPU_FAST_PER_ROW.into(),
            GeruKvValue::Bool(fast_per_row),
        );
        kv_map.insert(
            geru_format::keys::GPU_SMOOTH_WDOWN.into(),
            GeruKvValue::Bool(smooth_wdown_active),
        );
    }

    let mut layer_attn_gammas: std::collections::HashMap<usize, Vec<f32>> =
        std::collections::HashMap::new();
    let mut layer_ffn_gammas: std::collections::HashMap<usize, Vec<f32>> =
        std::collections::HashMap::new();
    if gpu_transform.has_gamma_folded_role("attn") || gpu_transform.has_gamma_folded_role("ffn") {
        for m in &mapped_tensors {
            let safe_src_name = geru_format::sanitize_for_terminal(&m.src_name);
            if let Some(l) = parse_blk_norm_layer(&m.canon_name, ".attn_norm.weight") {
                if !gpu_transform.has_gamma_folded_role("attn") {
                    continue;
                }
                let src_entry = bundle
                    .tensors
                    .get(&m.src_name)
                    .ok_or_else(|| format!("missing source tensor '{}'", safe_src_name))?;
                let src_bytes = bundle.tensor_bytes(src_entry)?;
                let vals = decode_1d_norm_f32(
                    src_bytes,
                    src_entry.dtype,
                    text_spec.norm_plus_one,
                    &m.src_name,
                )?;
                if vals.len() != text_spec.hidden_size as usize {
                    return Err(format!(
                        "[GERU-SECURITY] '{}' norm length {} != hidden_size {}",
                        safe_src_name,
                        vals.len(),
                        text_spec.hidden_size
                    ));
                }
                layer_attn_gammas.insert(l, vals);
            } else if let Some(l) = parse_blk_norm_layer(&m.canon_name, ".ffn_norm.weight") {
                if !gpu_transform.has_gamma_folded_role("ffn") {
                    continue;
                }
                let src_entry = bundle
                    .tensors
                    .get(&m.src_name)
                    .ok_or_else(|| format!("missing source tensor '{}'", safe_src_name))?;
                let src_bytes = bundle.tensor_bytes(src_entry)?;
                let vals = decode_1d_norm_f32(
                    src_bytes,
                    src_entry.dtype,
                    text_spec.norm_plus_one,
                    &m.src_name,
                )?;
                if vals.len() != text_spec.hidden_size as usize {
                    return Err(format!(
                        "[GERU-SECURITY] '{}' norm length {} != hidden_size {}",
                        safe_src_name,
                        vals.len(),
                        text_spec.hidden_size
                    ));
                }
                layer_ffn_gammas.insert(l, vals);
            }
        }
    }

    geru_rt::fs_util::tmp_sweep::sweep_stale_near(output_path);

    let mut writer = GeruStreamingWriter::begin(
        output_path,
        flags,
        modality_mask,
        bundle.source_manifest_sha256,
        &kv_map,
        &plans,
    )
    .map_err(|e| format!("failed initializing standalone .geru writer: {}", e))?;

    // Reusable quantization buffer across all tensors -> keeps peak packer heap < 128 MiB!
    let mut work_buf: Vec<u8> = Vec::new();

    for m in &mapped_tensors {
        let safe_src_name = geru_format::sanitize_for_terminal(&m.src_name);
        let safe_canon_name = geru_format::sanitize_for_terminal(&m.canon_name);
        let src_entry = bundle
            .tensors
            .get(&m.src_name)
            .ok_or_else(|| format!("internal error: missing source tensor '{}'", safe_src_name))?;
        let src_bytes = bundle.tensor_bytes(src_entry)?;
        validate_hf_src_tensor_finite(&m.src_name, src_entry.dtype, src_bytes)?;
        let hadamard_128 = gpu_transform.tensor_has_hadamard(m.role);
        let hadamard_2pass = gpu_transform.tensor_has_hadamard_2pass(m.role);
        let l_idx = usize::try_from(m.layer_index).ok();
        let gamma_opt: Option<&[f32]> = if m.role == TensorRole::FfnDown {
            l_idx.and_then(|l| layer_smooth_scales.get(&l).map(|v| v.as_slice()))
        } else if gpu_transform.tensor_has_gamma_folded(m.role) {
            match m.role {
                TensorRole::AttnQ | TensorRole::AttnK | TensorRole::AttnV => {
                    l_idx.and_then(|l| layer_attn_gammas.get(&l).map(|v| v.as_slice()))
                }
                TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnGateUpTwin => {
                    l_idx.and_then(|l| layer_ffn_gammas.get(&l).map(|v| v.as_slice()))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(g) = gamma_opt {
            let expected_in = m.ggml_shape.first().copied().unwrap_or(0) as usize;
            if g.len() != expected_in {
                return Err(format!(
                    "[GERU-SECURITY] folded gamma length {} != input dim {} for '{}'",
                    g.len(),
                    expected_in,
                    safe_canon_name
                ));
            }
        }
        let gpu_xform = GpuWeightTransform {
            gamma: gamma_opt,
            hadamard_128,
            hadamard_2pass,
        };

        match m.target_encoding {
            StorageEncoding::BF16 if src_entry.dtype == SafetensorsDtype::BF16 => {
                // Zero-copy direct stream from BF16 Safetensors mmap to `.geru`!
                writer
                    .write_next_tensor(&m.canon_name, src_bytes)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::F16 if src_entry.dtype == SafetensorsDtype::F16 => {
                writer
                    .write_next_tensor(&m.canon_name, src_bytes)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::F32 if src_entry.dtype == SafetensorsDtype::F32 => {
                writer
                    .write_next_tensor(&m.canon_name, src_bytes)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::F32 => {
                // Losslessly widen 1D norm/bias from BF16 or F16 to IEEE-754 F32
                let elems = src_bytes.len() / 2;
                let out_len = elems
                    .checked_mul(4)
                    .ok_or_else(|| format!("F32 widen size overflow on '{}'", safe_canon_name))?;
                work_buf.clear();
                work_buf.resize(out_len, 0);
                for (i, chunk) in src_bytes.chunks_exact(2).enumerate() {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let f = match src_entry.dtype {
                        SafetensorsDtype::BF16 => bf16_to_f32(u),
                        SafetensorsDtype::F16 => f16_to_f32(u),
                        SafetensorsDtype::F32 => unreachable!(),
                    };
                    if !f.is_finite() {
                        return Err(format!(
                            "[GERU-SECURITY] non-finite float ({}) in source tensor '{}' at index {}",
                            f, safe_src_name, i
                        ));
                    }
                    work_buf[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
                }
                writer
                    .write_next_tensor(&m.canon_name, &work_buf)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::Rowq8TetradU8F32 => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = rowq8_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Rowq8 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match src_entry.dtype {
                    SafetensorsDtype::BF16 => requant_16bit_tensor_to_rowq8_panel_into(
                        src_bytes,
                        GgmlType::BF16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F16 => requant_16bit_tensor_to_rowq8_panel_into(
                        src_bytes,
                        GgmlType::F16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F32 => requant_f32_tensor_to_rowq8_panel_into(
                        src_bytes,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                }
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::Blockq8TetradU8F16 => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = q8_0_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Blockq8 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match src_entry.dtype {
                    SafetensorsDtype::BF16 => requant_16bit_tensor_to_blockq8_panel_into(
                        src_bytes,
                        GgmlType::BF16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F16 => requant_16bit_tensor_to_blockq8_panel_into(
                        src_bytes,
                        GgmlType::F16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F32 => requant_f32_tensor_to_blockq8_panel_into(
                        src_bytes,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                }
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::GpuTcI8Row => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("GpuTcI8Row size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                requant_tensor_to_gpu_tc_i8_row_transformed_into(
                    src_bytes,
                    st_dtype_to_ggml(src_entry.dtype),
                    in_dim,
                    out_dim,
                    threads,
                    gpu_xform,
                    &mut work_buf[..out_len],
                )
                .map_err(|e| e.to_string())?;
                if m.role == TensorRole::FfnUp {
                    if let Some(s) = l_idx.and_then(|l| layer_smooth_scales.get(&l)) {
                        if s.len() == out_dim {
                            let tile_stride = 64usize + 16usize * in_dim;
                            for (j, &sj) in s.iter().enumerate() {
                                let off = (j / 16) * tile_stride + (j % 16) * 4;
                                let d = f32::from_le_bytes(
                                    work_buf[off..off + 4].try_into().unwrap(),
                                );
                                let scaled = d / sj;
                                work_buf[off..off + 4].copy_from_slice(&scaled.to_le_bytes());
                            }
                        }
                    }
                }
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::UnifiedI8Row => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = geru_rt::requant::unified_i8_row_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("UnifiedI8Row size overflow on '{}'", safe_canon_name))?;
                let src_kind =
                    geru_rt::requant::GpuRepackSrcKind::from_ggml_type(st_dtype_to_ggml(src_entry.dtype))
                        .map_err(|e| e.to_string())?;
                work_buf.resize(out_len, 0);
                geru_rt::requant::requant_slice_to_unified_i8_row_into(
                    src_bytes,
                    src_kind,
                    in_dim,
                    out_dim,
                    threads,
                    gpu_xform,
                    &mut work_buf[..out_len],
                )
                .map_err(|e| e.to_string())?;
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::UnifiedI8RowG128Aux => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len =
                    geru_rt::requant::unified_i8_row_g128_aux_payload_len_checked(in_dim, out_dim)
                        .ok_or_else(|| {
                            format!("UnifiedI8RowG128Aux size overflow on '{}'", safe_canon_name)
                        })?;
                let src_kind =
                    geru_rt::requant::GpuRepackSrcKind::from_ggml_type(st_dtype_to_ggml(src_entry.dtype))
                        .map_err(|e| e.to_string())?;
                work_buf.resize(out_len, 0);
                geru_rt::requant::requant_slice_to_unified_i8_row_g128_aux_into(
                    src_bytes,
                    src_kind,
                    in_dim,
                    out_dim,
                    threads,
                    gpu_xform,
                    &mut work_buf[..out_len],
                )
                .map_err(|e| e.to_string())?;
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            StorageEncoding::GpuTcI8Group128 => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                if m.role == TensorRole::FfnGateUpTwin {
                    let up_name = m.src_up_name.as_ref().ok_or_else(|| {
                        format!("internal error: missing up_proj twin for '{}'", safe_canon_name)
                    })?;
                    let safe_up_name = geru_format::sanitize_for_terminal(up_name);
                    let up_entry = bundle.tensors.get(up_name).ok_or_else(|| {
                        format!("internal error: missing source up tensor '{}'", safe_up_name)
                    })?;
                    let up_bytes = bundle.tensor_bytes(up_entry)?;
                    validate_hf_src_tensor_finite(up_name, up_entry.dtype, up_bytes)?;
                    let d_ffn = out_dim / 2;
                    let out_len = gpu_tc_i8_group128_twin_payload_len_checked(in_dim, d_ffn)
                        .ok_or_else(|| {
                            format!("FfnGateUpTwin size overflow on '{}'", safe_canon_name)
                        })?;
                    work_buf.resize(out_len, 0);
                    requant_tensors_to_gpu_tc_i8_group128_twin_transformed_into(
                        src_bytes,
                        st_dtype_to_ggml(src_entry.dtype),
                        up_bytes,
                        st_dtype_to_ggml(up_entry.dtype),
                        in_dim,
                        d_ffn,
                        threads,
                        gpu_xform,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?;
                    writer
                        .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                        .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
                } else {
                    let out_len = gpu_tc_i8_group128_payload_len_checked(in_dim, out_dim)
                        .ok_or_else(|| {
                            format!("GpuTcI8Group128 size overflow on '{}'", safe_canon_name)
                        })?;
                    work_buf.resize(out_len, 0);
                    requant_tensor_to_gpu_tc_i8_group128_transformed_into(
                        src_bytes,
                        st_dtype_to_ggml(src_entry.dtype),
                        in_dim,
                        out_dim,
                        threads,
                        gpu_xform,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?;
                    writer
                        .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                        .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
                }
            }
            StorageEncoding::Q8_0 => {
                let in_dim = usize::try_from(*m.ggml_shape.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*m.ggml_shape.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = q8_0_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Q8_0 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match src_entry.dtype {
                    SafetensorsDtype::BF16 => requant_16bit_tensor_into(
                        src_bytes,
                        GgmlType::BF16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F16 => requant_16bit_tensor_into(
                        src_bytes,
                        GgmlType::F16,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    SafetensorsDtype::F32 => {
                        let expected_bytes = out_dim
                            .checked_mul(in_dim)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or_else(|| format!("F32 size overflow on '{}'", safe_canon_name))?;
                        if src_bytes.len() < expected_bytes {
                            return Err(format!(
                                "truncated F32 tensor '{}' ({} < {} B)",
                                safe_src_name,
                                src_bytes.len(),
                                expected_bytes
                            ));
                        }
                        let n_blocks_per_row = in_dim / 32;
                        let mut vals = [0.0f32; 32];
                        let mut dst34 = [0u8; 34];
                        for r in 0..out_dim {
                            for b in 0..n_blocks_per_row {
                                let base = (r * in_dim + b * 32) * 4;
                                for e in 0..32 {
                                    let o = base + e * 4;
                                    vals[e] = f32::from_le_bytes([
                                        src_bytes[o],
                                        src_bytes[o + 1],
                                        src_bytes[o + 2],
                                        src_bytes[o + 3],
                                    ]);
                                }
                                geru_rt::requant::quantize_f32_block_to_q8_0(&vals, &mut dst34);
                                let dst_o = (r * n_blocks_per_row + b) * 34;
                                work_buf[dst_o..dst_o + 34].copy_from_slice(&dst34);
                            }
                        }
                    }
                }
                writer
                    .write_next_tensor(&m.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            other => {
                return Err(format!(
                    "unsupported target encoding {:?} for '{}'",
                    other, safe_canon_name
                ));
            }
        }
    }

    let hdr = writer
        .finish_with_overwrite(overwrite)
        .map_err(|e| format!("failed finalizing standalone .geru container: {}", e))?;

    Ok(StandalonePackReport {
        architecture: general_spec.architecture,
        model_name: general_spec.name,
        source_format: general_spec.source_format,
        layer_count: text_spec.layer_count,
        hidden_size: text_spec.hidden_size,
        vocab_size: tokenizer_spec.tokens.len(),
        tensor_count: mapped_tensors.len(),
        source_bytes: bundle.total_shards_bytes(),
        output_bytes: hdr.total_file_byte_len,
        layers_region_bytes: hdr.layers_region_byte_len,
        data_section_offset: hdr.data_section_offset,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        header: hdr,
    })
}

fn extract_pooling_type_from_bytes(
    pooling_cfg_bytes: Option<&[u8]>,
    cfg_json: &serde_json::Value,
) -> Result<String, String> {
    if let Some(raw) = pooling_cfg_bytes {
        let pj = parse_json_no_dup_keys(raw, "1_Pooling/config.json")?;
        if pj.get("pooling_mode_lasttoken").and_then(|v| v.as_bool()) == Some(true) {
            return Ok("last".into());
        }
        if pj.get("pooling_mode_mean_tokens").and_then(|v| v.as_bool()) == Some(true) {
            return Ok("mean".into());
        }
        if pj.get("pooling_mode_cls_token").and_then(|v| v.as_bool()) == Some(true) {
            return Ok("cls".into());
        }
    }
    let model_type = cfg_json
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen3")
        .to_ascii_lowercase();
    if model_type.contains("bert") || model_type.contains("nomic") {
        Ok("mean".into())
    } else {
        Ok("last".into())
    }
}

fn extract_hf_model_specs(
    root_dir: &Path,
    cfg_json: &serde_json::Value,
    pooling_type: &str,
    embd_hidden_size: u32,
    discovered_layers: u32,
    bundle: &SafetensorsBundle,
) -> Result<
    (
        GeneralMetadataSpec,
        TextModalitySpec,
        Vec<(String, GeruKvValue)>,
        Option<VisionModalitySpec>,
        Option<AudioModalitySpec>,
    ),
    String,
> {
    let text_cfg = cfg_json.get("text_config").unwrap_or(cfg_json);
    let raw_arch = text_cfg
        .get("model_type")
        .or_else(|| cfg_json.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("qwen3")
        .to_ascii_lowercase();
    let architecture = match raw_arch.as_str() {
        "qwen3_text" => "qwen3".to_owned(),
        "qwen2_text" => "qwen2".to_owned(),
        "gemma3_text" => "gemma3".to_owned(),
        other => other.to_owned(),
    };

    let raw_model_name = root_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let model_name = crate::sanitize_model_name(raw_model_name);

    let dom_dtype = bundle
        .tensors
        .values()
        .next()
        .map(|t| t.dtype)
        .unwrap_or(SafetensorsDtype::BF16);
    let source_format = match dom_dtype {
        SafetensorsDtype::BF16 => "safetensors_bf16",
        SafetensorsDtype::F16 => "safetensors_f16",
        SafetensorsDtype::F32 => "safetensors_f32",
    }
    .to_owned();

    let json_u32 = |v: &serde_json::Value, key: &str| -> Result<Option<u32>, String> {
        match v.get(key) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(val) => {
                let raw = val.as_u64().ok_or_else(|| {
                    format!("config field '{}' must be a non-negative integer", key)
                })?;
                u32::try_from(raw)
                    .map(Some)
                    .map_err(|_| format!("config field '{}' value {} overflows u32", key, raw))
            }
        }
    };

    let hidden_size = json_u32(text_cfg, "hidden_size")?.unwrap_or(embd_hidden_size);
    let layer_count = json_u32(text_cfg, "num_hidden_layers")?.unwrap_or(discovered_layers);
    if layer_count == 0 || layer_count > (geru_format::MAX_LAYER_INDEX as u32 + 1) {
        return Err(format!(
            "[GERU-SECURITY] num_hidden_layers {} out of valid range 1..={}",
            layer_count,
            geru_format::MAX_LAYER_INDEX + 1
        ));
    }
    let head_count = json_u32(text_cfg, "num_attention_heads")?
        .ok_or_else(|| "missing num_attention_heads in config.json".to_string())?;
    if head_count == 0 {
        return Err("[GERU-SECURITY] num_attention_heads must be > 0".to_string());
    }
    let kv_head_count = json_u32(text_cfg, "num_key_value_heads")?.unwrap_or(head_count);
    let head_dim = json_u32(text_cfg, "head_dim")?.unwrap_or_else(|| hidden_size / head_count);
    let ffn_size = json_u32(text_cfg, "intermediate_size")?
        .ok_or_else(|| "missing intermediate_size in config.json".to_string())?;
    let rms_norm_eps = text_cfg
        .get("rms_norm_eps")
        .or_else(|| text_cfg.get("layer_norm_eps"))
        .or_else(|| text_cfg.get("layer_norm_epsilon"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
        return Err(format!(
            "[GERU-SECURITY] rms_norm_eps must be finite and > 0.0, got {}",
            rms_norm_eps
        ));
    }
    let rope_theta = text_cfg
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .or_else(|| {
            text_cfg
                .get("rope_parameters")
                .or_else(|| text_cfg.get("rope_scaling"))
                .and_then(|r| r.get("rope_theta"))
                .and_then(|v| v.as_f64())
        })
        .map(|v| v as f32)
        .unwrap_or_else(|| {
            if architecture.starts_with("qwen") {
                1_000_000.0
            } else {
                10_000.0
            }
        });
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(format!(
            "[GERU-SECURITY] rope_theta must be finite and > 0.0, got {}",
            rope_theta
        ));
    }
    let context_length = json_u32(text_cfg, "max_position_embeddings")?.unwrap_or(32_768);

    let is_gemma = architecture.starts_with("gemma");
    let rope_neox = !architecture.starts_with("llama");
    let embed_scale = if is_gemma {
        (hidden_size as f32).sqrt()
    } else {
        1.0
    };
    let ffn_glu_tanh = is_gemma
        || text_cfg
            .get("hidden_activation")
            .or_else(|| text_cfg.get("hidden_act"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.contains("gelu_pytorch_tanh"));

    let extra_text_kv = vec![
        (keys::TEXT_ROPE_NEOX.to_owned(), GeruKvValue::Bool(rope_neox)),
        (
            keys::TEXT_EMBED_SCALE.to_owned(),
            GeruKvValue::F32(embed_scale),
        ),
        (
            keys::TEXT_FFN_GLU_TANH.to_owned(),
            GeruKvValue::Bool(ffn_glu_tanh),
        ),
    ];

    let vision_opt = cfg_json.get("vision_config").and_then(|vc| {
        let enc_type = vc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("vit")
            .to_owned();
        let v_hidden = vc
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())?;
        let v_layers = vc
            .get("num_hidden_layers")
            .or_else(|| vc.get("depth"))
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())?;
        let v_heads = vc
            .get("num_attention_heads")
            .or_else(|| vc.get("num_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(16)
            .try_into()
            .ok()?;
        let img_size = vc
            .get("image_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(448)
            .try_into()
            .ok()?;
        let patch_size = vc
            .get("patch_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(14)
            .try_into()
            .ok()?;
        let temporal_patch = vc
            .get("temporal_patch_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .try_into()
            .ok()?;
        let spatial_merge = vc
            .get("spatial_merge_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .try_into()
            .ok()?;
        let img_tok_id = cfg_json
            .get("image_token_id")
            .or_else(|| cfg_json.get("image_token_index"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .try_into()
            .ok()?;
        Some(VisionModalitySpec {
            encoder_type: enc_type,
            image_size: [img_size, img_size],
            patch_size: [patch_size, patch_size],
            temporal_patch_size: temporal_patch,
            in_channels: 3,
            hidden_size: v_hidden,
            layer_count: v_layers,
            head_count: v_heads,
            spatial_merge_size: spatial_merge,
            image_mean: [0.485, 0.456, 0.406],
            image_std: [0.229, 0.224, 0.225],
            projector_type: "mlp".into(),
            image_token_id: img_tok_id,
        })
    });

    let audio_opt = cfg_json.get("audio_config").and_then(|ac| {
        let enc_type = ac
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("conformer")
            .to_owned();
        let a_hidden = ac
            .get("d_model")
            .or_else(|| ac.get("hidden_size"))
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())?;
        let a_layers = ac
            .get("encoder_layers")
            .or_else(|| ac.get("num_hidden_layers"))
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())?;
        let a_heads = ac
            .get("encoder_attention_heads")
            .or_else(|| ac.get("num_attention_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(8)
            .try_into()
            .ok()?;
        let aud_tok_id = cfg_json
            .get("audio_token_id")
            .or_else(|| cfg_json.get("audio_token_index"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .try_into()
            .ok()?;
        let n_mels = ac
            .get("num_mel_bins")
            .and_then(|v| v.as_u64())
            .unwrap_or(128)
            .try_into()
            .ok()?;
        Some(AudioModalitySpec {
            encoder_type: enc_type,
            sample_rate: 16_000,
            n_mels,
            n_fft: 400,
            hop_length: 160,
            chunk_seconds: 30.0,
            conv_strides: vec![2, 2],
            hidden_size: a_hidden,
            layer_count: a_layers,
            head_count: a_heads,
            projector_type: "mlp".into(),
            audio_token_id: aud_tok_id,
        })
    });

    let general = GeneralMetadataSpec {
        architecture,
        name: model_name,
        task: "embedding".into(),
        source_format,
    };

    let text = TextModalitySpec {
        hidden_size,
        layer_count,
        head_count,
        kv_head_count,
        head_dim,
        ffn_size,
        rms_norm_eps,
        rope_theta,
        context_length,
        pooling_type: pooling_type.to_owned(),
        mrl_dims: Vec::new(),
        norm_plus_one: is_gemma,
    };

    Ok((general, text, extra_text_kv, vision_opt, audio_opt))
}

/// Extracts exact `TokenizerMetadataSpec` from HF `tokenizer.json`, `tokenizer_config.json`,
/// and `config.json`, matching `convert_hf_to_gguf.py` (`post_processor` TemplateProcessing EOS/BOS,
/// both `["a b"]` and `[["a", "b"]]` merge formats, `[PADxxxx]` unused padding, and `token_types`).
pub fn extract_hf_tokenizer_spec(
    root_dir: &Path,
    cfg_json: &serde_json::Value,
    embed_vocab_size: usize,
) -> Result<TokenizerMetadataSpec, String> {
    extract_hf_tokenizer_spec_with_cached(root_dir, cfg_json, embed_vocab_size, None, None)
}

fn extract_hf_tokenizer_spec_with_cached(
    root_dir: &Path,
    cfg_json: &serde_json::Value,
    embed_vocab_size: usize,
    cached_tok_raw: Option<&[u8]>,
    cached_tok_cfg_raw: Option<&[u8]>,
) -> Result<TokenizerMetadataSpec, String> {
    let tok_owned: Vec<u8>;
    let tok_raw: &[u8] = if let Some(b) = cached_tok_raw {
        b
    } else {
        let tok_json_path = root_dir.join("tokenizer.json");
        if !tok_json_path.exists() {
            return Err(format!(
                "missing required HuggingFace tokenizer.json in '{}'",
                geru_format::sanitize_for_terminal(&root_dir.display().to_string())
            ));
        }
        tok_owned = read_guarded_file_bytes(&tok_json_path, MAX_JSON_CONFIG_BYTES)?;
        &tok_owned
    };
    let tok_json = parse_json_no_dup_keys(tok_raw, "tokenizer.json")?;

    let tok_cfg_json: serde_json::Value = if let Some(b) = cached_tok_cfg_raw {
        parse_json_no_dup_keys(b, "tokenizer_config.json")?
    } else {
        let p = root_dir.join("tokenizer_config.json");
        if p.exists() {
            let b = read_guarded_file_bytes(&p, MAX_JSON_CONFIG_BYTES)?;
            parse_json_no_dup_keys(&b, "tokenizer_config.json")?
        } else {
            serde_json::Value::Object(serde_json::Map::new())
        }
    };

    let model_obj = tok_json
        .get("model")
        .ok_or_else(|| "tokenizer.json missing 'model' object".to_string())?;
    let hf_tok_type = model_obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("BPE");

    // 1. Parse base vocabulary (`model.vocab`) -- either `{token: id}` map (BPE/WordPiece)
    //    or `[[token, score], ...]` array (Unigram/SentencePiece).
    let mut max_id: usize = embed_vocab_size.saturating_sub(1);
    let mut base_vocab: Vec<(u32, String)> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();

    if let Some(vocab_map) = model_obj.get("vocab").and_then(|v| v.as_object()) {
        base_vocab.reserve(vocab_map.len());
        for (tok_str, id_val) in vocab_map {
            let raw_id = id_val.as_u64().ok_or_else(|| {
                format!(
                    "non-u64 vocab ID for token '{}'",
                    geru_format::sanitize_for_terminal(tok_str)
                )
            })?;
            let id = u32::try_from(raw_id).map_err(|_| {
                format!(
                    "vocab ID {} overflows u32 for token '{}'",
                    raw_id,
                    geru_format::sanitize_for_terminal(tok_str)
                )
            })?;
            max_id = max_id.max(id as usize);
            base_vocab.push((id, tok_str.clone()));
        }
    } else if let Some(vocab_arr) = model_obj.get("vocab").and_then(|v| v.as_array()) {
        base_vocab.reserve(vocab_arr.len());
        scores.reserve(vocab_arr.len());
        for (idx, item) in vocab_arr.iter().enumerate() {
            let pair = item
                .as_array()
                .ok_or_else(|| format!("invalid Unigram vocab entry at {} (expected [piece, score] array)", idx))?;
            let tok_str = pair
                .first()
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("invalid Unigram vocab entry at {}", idx))?;
            let sc_f64 = pair
                .get(1)
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let sc = sc_f64 as f32;
            if !sc.is_finite() {
                return Err(format!(
                    "[GERU-SECURITY] non-finite Unigram tokenizer score at index {}: {}",
                    idx, sc_f64
                ));
            }
            let id = u32::try_from(idx)
                .map_err(|_| format!("Unigram vocab index {} overflows u32", idx))?;
            max_id = max_id.max(idx);
            base_vocab.push((id, tok_str.to_owned()));
            scores.push(sc);
        }
    } else {
        return Err("tokenizer.json model.vocab must be an object or array".into());
    }

    // Target vocab count matches `embed_tokens.weight.shape[0]` when >= base+added, or grows if needed
    let target_vocab_size = embed_vocab_size.max(base_vocab.len());
    if target_vocab_size == 0 || target_vocab_size > geru_format::MAX_KV_ARRAY_LEN {
        return Err(format!(
            "[GERU-SECURITY] target_vocab_size {} invalid or exceeds MAX_KV_ARRAY_LEN ({})",
            target_vocab_size,
            geru_format::MAX_KV_ARRAY_LEN
        ));
    }
    let mut tokens: Vec<Option<String>> = vec![None; target_vocab_size];
    let mut token_types: Vec<i32> = vec![5; target_vocab_size]; // 5 = Unused (padded default)

    for (id, tok_str) in base_vocab {
        let idx = id as usize;
        if idx < target_vocab_size {
            tokens[idx] = Some(tok_str);
            token_types[idx] = 1; // 1 = Normal
        }
    }

    // 2. Overlay `added_tokens` from `tokenizer.json`
    if let Some(added_arr) = tok_json.get("added_tokens").and_then(|v| v.as_array()) {
        for item in added_arr {
            let Some(id) = item.get("id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            let special = item
                .get("special")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let Ok(idx) = usize::try_from(id) else {
                continue;
            };
            if idx < target_vocab_size {
                tokens[idx] = Some(content.to_owned());
                // Match convert_hf_to_gguf.py: special==true or `<|...|>` control delimiters -> 3 (Control),
                // non-special user-added tokens -> 4 (UserDefined).
                token_types[idx] =
                    if special || (content.starts_with("<|") && content.ends_with("|>")) {
                        3
                    } else {
                        4
                    };
            }
        }
    }

    // 3. Fill any remaining padded slots (`0..target_vocab_size`) with `[PAD{i}]` (`token_type = 5`)
    let mut final_tokens = Vec::with_capacity(target_vocab_size);
    let mut tok_to_id: HashMap<String, u32> = HashMap::with_capacity(target_vocab_size);
    for (idx, slot) in tokens.into_iter().enumerate() {
        let tok_id = u32::try_from(idx)
            .map_err(|_| format!("tokenizer vocab index {} overflows u32", idx))?;
        let s = slot.unwrap_or_else(|| {
            token_types[idx] = 5;
            format!("[PAD{}]", idx)
        });
        tok_to_id.insert(s.clone(), tok_id);
        final_tokens.push(s);
    }
    if !scores.is_empty() && scores.len() < target_vocab_size {
        scores.resize(target_vocab_size, -1000.0);
    }

    // 4. Parse `model.merges` -- supporting BOTH `["a b"]` and `[["a", "b"]]`.
    let mut merges: Vec<String> = Vec::new();
    if let Some(merges_arr) = model_obj.get("merges").and_then(|v| v.as_array()) {
        merges.reserve(merges_arr.len());
        for (idx, item) in merges_arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                merges.push(s.to_owned());
            } else if let Some(pair) = item.as_array() {
                if pair.len() == 2 {
                    let a = pair[0]
                        .as_str()
                        .ok_or_else(|| format!("merge[{}][0] is not a string", idx))?;
                    let b = pair[1]
                        .as_str()
                        .ok_or_else(|| format!("merge[{}][1] is not a string", idx))?;
                    merges.push(format!("{} {}", a, b));
                } else {
                    return Err(format!(
                        "tokenizer.json merge[{}] array has length {} (expected 2)",
                        idx,
                        pair.len()
                    ));
                }
            } else {
                return Err(format!(
                    "tokenizer.json merge[{}] must be a string or 2-element string array",
                    idx
                ));
            }
        }
    }

    // 5. Determine `model` family (`gpt2` / `llama` / `bert`) and `pre_tokenizer` (`qwen2` / `default`)
    let model_arch = cfg_json
        .get("text_config")
        .unwrap_or(cfg_json)
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let tok_class = tok_cfg_json
        .get("tokenizer_class")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let pre_tok_json_str = tok_json
        .get("pre_tokenizer")
        .map(|v| v.to_string())
        .unwrap_or_default();

    let model_family = if hf_tok_type.eq_ignore_ascii_case("WordPiece") || model_arch.contains("bert")
    {
        "bert".to_owned()
    } else if hf_tok_type.eq_ignore_ascii_case("Unigram")
        || (merges.is_empty() && !scores.is_empty())
    {
        "llama".to_owned()
    } else {
        "gpt2".to_owned()
    };

    let pre_tokenizer = if model_arch.starts_with("qwen")
        || tok_class.contains("Qwen")
        || pre_tok_json_str.contains(r"[^\r\n\p{L}\p{N}]?\p{L}+")
    {
        "qwen2".to_owned()
    } else if model_family == "bert" {
        "bert".to_owned()
    } else {
        "default".to_owned()
    };

    // 6. Resolve special token IDs (`bos`, `eos`, `unk`, `pad`) + `add_bos` / `add_eos`
    let resolve_tok_field = |tc_key: &str, cfg_key: &str| -> Option<u32> {
        let text_cfg = cfg_json.get("text_config").unwrap_or(cfg_json);
        // Prefer explicit integer ID in config.json ONLY if tokenizer_config doesn't explicitly null it,
        // or resolve string/AddedToken from tokenizer_config.json first:
        if let Some(val) = tok_cfg_json.get(tc_key) {
            if val.is_null() {
                // Note: in Qwen3-4B, tokenizer_config has `"bos_token": null` while config.json has `"bos_token_id": 151643`!
                // Check config.json fallback below!
            } else if let Some(s) = val.as_str() {
                if let Some(&id) = tok_to_id.get(s) {
                    return Some(id);
                }
            } else if let Some(content) = val.get("content").and_then(|c| c.as_str()) {
                if let Some(&id) = tok_to_id.get(content) {
                    return Some(id);
                }
            }
        }
        if let Some(id) = text_cfg
            .get(cfg_key)
            .or_else(|| cfg_json.get(cfg_key))
            .and_then(|v| v.as_u64())
        {
            return u32::try_from(id).ok();
        }
        None
    };

    let mut bos_token_id = resolve_tok_field("bos_token", "bos_token_id");
    let mut eos_token_id = resolve_tok_field("eos_token", "eos_token_id");
    let unk_token_id = resolve_tok_field("unk_token", "unk_token_id");
    let pad_token_id = resolve_tok_field("pad_token", "pad_token_id");

    let mut add_bos = tok_cfg_json
        .get("add_bos_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut add_eos = tok_cfg_json
        .get("add_eos_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // 7. Inspect `tokenizer.json` `post_processor` (`TemplateProcessing`) -- overrides `add_bos`/`bos_token_id`
    //    and `add_eos`/`eos_token_id` when `single` wraps sequence `"A"` with `SpecialToken`s!
    //    (Critical for Qwen3-Embedding & Harrier where `eos_token` in config is `<|im_end|>` 151645,
    //    while `TemplateProcessing` appends `<|endoftext|>` 151643!)
    if let Some(pp) = tok_json.get("post_processor") {
        apply_template_processing_overrides(
            pp,
            &tok_to_id,
            &mut bos_token_id,
            &mut eos_token_id,
            &mut add_bos,
            &mut add_eos,
        );
    }

    Ok(TokenizerMetadataSpec {
        model: model_family,
        pre_tokenizer,
        tokens: final_tokens,
        merges,
        scores,
        token_types,
        bos_token_id,
        eos_token_id,
        unk_token_id,
        pad_token_id,
        add_bos,
        add_eos,
    })
}

fn apply_template_processing_overrides(
    pp: &serde_json::Value,
    tok_to_id: &HashMap<String, u32>,
    bos_token_id: &mut Option<u32>,
    eos_token_id: &mut Option<u32>,
    add_bos: &mut bool,
    add_eos: &mut bool,
) {
    let tp_opt = if pp.get("type").and_then(|v| v.as_str()) == Some("TemplateProcessing") {
        Some(pp)
    } else if pp.get("type").and_then(|v| v.as_str()) == Some("Sequence") {
        pp.get("processors")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find(|item| item.get("type").and_then(|v| v.as_str()) == Some("TemplateProcessing"))
            })
    } else {
        None
    };

    let Some(tp) = tp_opt else {
        return;
    };
    let Some(single) = tp.get("single").and_then(|v| v.as_array()) else {
        return;
    };
    let special_map = tp.get("special_tokens");

    let resolve_special_id = |key: &str| -> Option<u32> {
        if let Some(sm) = special_map {
            if let Some(id) = sm
                .get(key)
                .and_then(|entry| entry.get("ids"))
                .and_then(|ids| ids.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_u64())
            {
                return u32::try_from(id).ok();
            }
        }
        tok_to_id.get(key).copied()
    };

    let seq_pos = single.iter().position(|item| {
        item.get("Sequence")
            .and_then(|s| s.get("id"))
            .and_then(|v| v.as_str())
            == Some("A")
    });
    let Some(a_idx) = seq_pos else {
        return;
    };

    if a_idx > 0 {
        if let Some(bos_key) = single[0]
            .get("SpecialToken")
            .and_then(|st| st.get("id"))
            .and_then(|v| v.as_str())
        {
            if let Some(id) = resolve_special_id(bos_key) {
                *add_bos = true;
                *bos_token_id = Some(id);
            }
        }
    }

    if a_idx + 1 < single.len() {
        if let Some(eos_key) = single[single.len() - 1]
            .get("SpecialToken")
            .and_then(|st| st.get("id"))
            .and_then(|v| v.as_str())
        {
            if let Some(id) = resolve_special_id(eos_key) {
                *add_eos = true;
                *eos_token_id = Some(id);
            }
        }
    }
}

/// Maps all HF `Safetensors` entries into canonical GERU/GGML names, roles, encodings, and GGML shapes,
/// sorted into canonical physical layout (`global` tensors first, then `0 .. L-1` contiguous layer blocks).
#[allow(dead_code)]
fn plan_hf_tensors_with_profile(
    tensors: &BTreeMap<String, SafetensorsEntry>,
    profile: PackProfile,
) -> Result<Vec<MappedSourceTensor>, String> {
    plan_hf_tensors_with_profile_ex(tensors, profile, false)
}

fn plan_hf_tensors_with_profile_ex(
    tensors: &BTreeMap<String, SafetensorsEntry>,
    profile: PackProfile,
    fast_per_row: bool,
) -> Result<Vec<MappedSourceTensor>, String> {
    // Detect whether Gemma dual-sandwich norms (`pre_feedforward_layernorm`) are present
    let has_pre_ffw_norm = tensors
        .keys()
        .any(|k| k.ends_with("pre_feedforward_layernorm.weight"));

    let mut out = Vec::with_capacity(tensors.len());
    // Pending per-layer (gate, up) pairs to emit `FfnGateUpTwin` in `PackProfile::Gpu` when aligned.
    let mut layer_gates: HashMap<i32, (String, Vec<u64>)> = HashMap::new();
    let mut layer_ups: HashMap<i32, (String, Vec<u64>)> = HashMap::new();

    for (src_name, entry) in tensors {
        let stripped = strip_hf_model_prefix(src_name);

        // Skip causal LM output head for embedding containers
        if stripped == "lm_head.weight" || stripped == "output.weight" {
            continue;
        }

        // 1. Global tensors (`layer_index == -1`)
        if matches!(
            stripped,
            "embed_tokens.weight"
                | "wte.weight"
                | "embeddings.word_embeddings.weight"
                | "token_embd.weight"
        ) {
            if entry.shape.len() != 2 {
                return Err(format!(
                    "expected 2D embed_tokens.weight, got shape {:?}",
                    entry.shape
                ));
            }
            let ggml_shape = vec![entry.shape[1], entry.shape[0]]; // [hidden_size, vocab_size]
            let target_encoding = match entry.dtype {
                SafetensorsDtype::BF16 => StorageEncoding::BF16,
                SafetensorsDtype::F16 => StorageEncoding::F16,
                SafetensorsDtype::F32 => StorageEncoding::F32,
            };
            out.push(MappedSourceTensor {
                src_name: src_name.clone(),
                src_up_name: None,
                canon_name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                target_encoding,
                ggml_shape,
                role_sort_order: 0,
            });
            continue;
        }

        if matches!(
            stripped,
            "norm.weight"
                | "final_layernorm.weight"
                | "ln_f.weight"
                | "embeddings.LayerNorm.weight"
                | "output_norm.weight"
        ) {
            if entry.shape.len() != 1 {
                return Err(format!(
                    "expected 1D norm.weight, got shape {:?}",
                    entry.shape
                ));
            }
            out.push(MappedSourceTensor {
                src_name: src_name.clone(),
                src_up_name: None,
                canon_name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                target_encoding: StorageEncoding::F32,
                ggml_shape: vec![entry.shape[0]],
                role_sort_order: 1,
            });
            continue;
        }

        // 2. Per-layer text backbone tensors (`layers.{i}.*` or `h.{i}.*` or `blk.{i}.*`)
        if let Some((layer_idx, suffix)) = parse_hf_layer_and_suffix(stripped) {
            if layer_idx > geru_format::MAX_LAYER_INDEX as usize {
                return Err(format!(
                    "[GERU-SECURITY] layer index {} in '{}' exceeds MAX_LAYER_INDEX ({})",
                    layer_idx,
                    geru_format::sanitize_for_terminal(src_name),
                    geru_format::MAX_LAYER_INDEX
                ));
            }
            let i = i32::try_from(layer_idx)
                .map_err(|_| format!("layer index {} overflow", layer_idx))?;

            let choose_row_enc = |shape: &[u64]| -> Result<(StorageEncoding, Vec<u64>), String> {
                if shape.len() != 2 {
                    return Err(format!(
                        "expected 2D linear weight for '{}', got {:?}",
                        geru_format::sanitize_for_terminal(src_name),
                        shape
                    ));
                }
                let in_dim = shape[1];
                let out_dim = shape[0];
                let enc = if profile == PackProfile::Unified
                    && in_dim % 32 == 0
                    && out_dim % 16 == 0
                {
                    StorageEncoding::UnifiedI8Row
                } else if profile == PackProfile::Gpu && in_dim % 32 == 0 && out_dim % 16 == 0 {
                    StorageEncoding::GpuTcI8Row
                } else if in_dim % 32 == 0 && out_dim % 4 == 0 {
                    StorageEncoding::Rowq8TetradU8F32
                } else if in_dim % 32 == 0 {
                    StorageEncoding::Q8_0
                } else {
                    StorageEncoding::F32
                };
                Ok((enc, vec![in_dim, out_dim]))
            };

            let norm_layer_index = -1;

            if matches!(
                suffix,
                "mlp.gate_proj.weight" | "ffn_gate.weight"
            ) {
                if entry.shape.len() != 2 {
                    return Err(format!(
                        "expected 2D MLP weight for '{}', got {:?}",
                        geru_format::sanitize_for_terminal(src_name),
                        entry.shape
                    ));
                }
                layer_gates.insert(i, (src_name.clone(), entry.shape.clone()));
                continue;
            }
            if matches!(suffix, "mlp.up_proj.weight" | "ffn_up.weight") {
                if entry.shape.len() != 2 {
                    return Err(format!(
                        "expected 2D MLP weight for '{}', got {:?}",
                        geru_format::sanitize_for_terminal(src_name),
                        entry.shape
                    ));
                }
                layer_ups.insert(i, (src_name.clone(), entry.shape.clone()));
                continue;
            }

            let require_1d = |role_lbl: &str| -> Result<(), String> {
                if entry.shape.len() != 1 {
                    return Err(format!(
                        "[GERU-SECURITY] expected 1D {} tensor for '{}', got {:?}",
                        role_lbl,
                        geru_format::sanitize_for_terminal(src_name),
                        entry.shape
                    ));
                }
                Ok(())
            };

            let mapped_opt: Option<(String, TensorRole, i32, StorageEncoding, Vec<u64>, u8)> =
                match suffix {
                    "input_layernorm.weight" | "attn_norm.weight" | "ln_1.weight" => {
                        require_1d("attn_norm")?;
                        Some((
                            format!("blk.{}.attn_norm.weight", i),
                            TensorRole::AttnNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            0,
                        ))
                    }
                    "self_attn.q_norm.weight" | "attn_q_norm.weight" => {
                        require_1d("attn_q_norm")?;
                        Some((
                            format!("blk.{}.attn_q_norm.weight", i),
                            TensorRole::AttnQNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            1,
                        ))
                    }
                    "self_attn.k_norm.weight" | "attn_k_norm.weight" => {
                        require_1d("attn_k_norm")?;
                        Some((
                            format!("blk.{}.attn_k_norm.weight", i),
                            TensorRole::AttnKNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            2,
                        ))
                    }
                    "self_attn.q_proj.bias" | "attn_q.bias" => {
                        require_1d("attn_q.bias")?;
                        Some((
                            format!("blk.{}.attn_q.bias", i),
                            TensorRole::AttnQBias,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            3,
                        ))
                    }
                    "self_attn.k_proj.bias" | "attn_k.bias" => {
                        require_1d("attn_k.bias")?;
                        Some((
                            format!("blk.{}.attn_k.bias", i),
                            TensorRole::AttnKBias,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            4,
                        ))
                    }
                    "self_attn.v_proj.bias" | "attn_v.bias" => {
                        require_1d("attn_v.bias")?;
                        Some((
                            format!("blk.{}.attn_v.bias", i),
                            TensorRole::AttnVBias,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            5,
                        ))
                    }
                    "post_attention_layernorm.weight" if has_pre_ffw_norm => {
                        require_1d("post_attention_norm")?;
                        Some((
                            format!("blk.{}.post_attention_norm.weight", i),
                            TensorRole::AttnPostNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            6,
                        ))
                    }
                    "post_attention_layernorm.weight"
                    | "pre_feedforward_layernorm.weight"
                    | "ffn_norm.weight"
                    | "ln_2.weight" => {
                        require_1d("ffn_norm")?;
                        Some((
                            format!("blk.{}.ffn_norm.weight", i),
                            TensorRole::FfnNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            7,
                        ))
                    }
                    "post_feedforward_layernorm.weight" | "post_ffw_norm.weight" => {
                        require_1d("post_ffw_norm")?;
                        Some((
                            format!("blk.{}.post_ffw_norm.weight", i),
                            TensorRole::FfnPostNorm,
                            norm_layer_index,
                            StorageEncoding::F32,
                            entry.shape.clone(),
                            8,
                        ))
                    }
                    "self_attn.q_proj.weight" | "attn_q.weight" => {
                        let (enc, sh) = choose_row_enc(&entry.shape)?;
                        Some((format!("blk.{}.attn_q.weight", i), TensorRole::AttnQ, i, enc, sh, 10))
                    }
                    "self_attn.k_proj.weight" | "attn_k.weight" => {
                        let (enc, sh) = choose_row_enc(&entry.shape)?;
                        Some((format!("blk.{}.attn_k.weight", i), TensorRole::AttnK, i, enc, sh, 11))
                    }
                    "self_attn.v_proj.weight" | "attn_v.weight" => {
                        let (enc, sh) = choose_row_enc(&entry.shape)?;
                        Some((format!("blk.{}.attn_v.weight", i), TensorRole::AttnV, i, enc, sh, 12))
                    }
                    "self_attn.o_proj.weight" | "attn_output.weight" => {
                        let (enc, sh) = choose_row_enc(&entry.shape)?;
                        Some((
                            format!("blk.{}.attn_output.weight", i),
                            TensorRole::AttnOut,
                            i,
                            enc,
                            sh,
                            13,
                        ))
                    }
                    "mlp.down_proj.weight" | "ffn_down.weight" => {
                        let (mut enc, sh) = choose_row_enc(&entry.shape)?;
                        if profile == PackProfile::Unified
                            && sh[0] % 128 == 0
                            && sh[1] % 16 == 0
                        {
                            enc = StorageEncoding::UnifiedI8RowG128Aux;
                        }
                        Some((
                            format!("blk.{}.ffn_down.weight", i),
                            TensorRole::FfnDown,
                            i,
                            enc,
                            sh,
                            16,
                        ))
                    }
                    _ => None,
                };

            if let Some((canon_name, role, layer_idx_out, target_encoding, ggml_shape, role_sort_order)) =
                mapped_opt
            {
                out.push(MappedSourceTensor {
                    src_name: src_name.clone(),
                    src_up_name: None,
                    canon_name,
                    modality: ModalityDomain::TextBackbone,
                    role,
                    layer_index: layer_idx_out,
                    target_encoding,
                    ggml_shape,
                    role_sort_order,
                });
                continue;
            }
        }
    }

    // Emit FFN Gate/Up tensors (paired `FfnGateUpTwin` in Gpu profile when aligned, else split).
    let mut gate_up_layers: Vec<i32> = layer_gates
        .keys()
        .chain(layer_ups.keys())
        .copied()
        .collect();
    gate_up_layers.sort_unstable();
    gate_up_layers.dedup();

    let choose_split_ffn = |shape: &[u64]| -> (StorageEncoding, Vec<u64>) {
        let in_dim = shape[1];
        let out_dim = shape[0];
        let enc = if profile == PackProfile::Unified && in_dim % 32 == 0 && out_dim % 16 == 0 {
            StorageEncoding::UnifiedI8Row
        } else if profile == PackProfile::Gpu && fast_per_row && in_dim % 32 == 0 && out_dim % 16 == 0 {
            StorageEncoding::GpuTcI8Row
        } else if profile == PackProfile::Gpu && !fast_per_row && in_dim % 128 == 0 && out_dim % 16 == 0 {
            StorageEncoding::GpuTcI8Group128
        } else if in_dim % 32 == 0 && out_dim % 4 == 0 {
            StorageEncoding::Blockq8TetradU8F16
        } else if in_dim % 32 == 0 {
            StorageEncoding::Q8_0
        } else {
            StorageEncoding::F32
        };
        (enc, vec![in_dim, out_dim])
    };

    for i in gate_up_layers {
        let g_opt = layer_gates.remove(&i);
        let u_opt = layer_ups.remove(&i);
        match (g_opt, u_opt) {
            (Some((g_src, g_sh)), Some((u_src, u_sh)))
                if profile == PackProfile::Gpu
                    && !fast_per_row
                    && g_sh == u_sh
                    && g_sh[1] % 128 == 0
                    && g_sh[0] % 16 == 0 =>
            {
                let in_dim = g_sh[1];
                let d_ffn = g_sh[0];
                let twin_out_dim = d_ffn
                    .checked_mul(2)
                    .ok_or_else(|| format!("twin d_ffn*2 overflow on layer {}", i))?;
                out.push(MappedSourceTensor {
                    src_name: g_src,
                    src_up_name: Some(u_src),
                    canon_name: format!("blk.{}.ffn_gate_up.weight", i),
                    modality: ModalityDomain::TextBackbone,
                    role: TensorRole::FfnGateUpTwin,
                    layer_index: i,
                    target_encoding: StorageEncoding::GpuTcI8Group128,
                    ggml_shape: vec![in_dim, twin_out_dim],
                    role_sort_order: 14,
                });
            }
            (g_opt, u_opt) => {
                if let Some((g_src, g_sh)) = g_opt {
                    let (enc, sh) = choose_split_ffn(&g_sh);
                    out.push(MappedSourceTensor {
                        src_name: g_src,
                        src_up_name: None,
                        canon_name: format!("blk.{}.ffn_gate.weight", i),
                        modality: ModalityDomain::TextBackbone,
                        role: TensorRole::FfnGate,
                        layer_index: i,
                        target_encoding: enc,
                        ggml_shape: sh,
                        role_sort_order: 14,
                    });
                }
                if let Some((u_src, u_sh)) = u_opt {
                    let (enc, sh) = choose_split_ffn(&u_sh);
                    out.push(MappedSourceTensor {
                        src_name: u_src,
                        src_up_name: None,
                        canon_name: format!("blk.{}.ffn_up.weight", i),
                        modality: ModalityDomain::TextBackbone,
                        role: TensorRole::FfnUp,
                        layer_index: i,
                        target_encoding: enc,
                        ggml_shape: sh,
                        role_sort_order: 15,
                    });
                }
            }
        }
    }

    // Sort strictly: global (`layer_index == -1`) first, then `(modality, layer_index, role_sort_order, canon_name)`
    out.sort_by(|a, b| {
        let a_is_layer = a.layer_index >= 0;
        let b_is_layer = b.layer_index >= 0;
        (
            a_is_layer,
            a.modality,
            a.layer_index,
            a.role_sort_order,
            &a.canon_name,
        )
            .cmp(&(
                b_is_layer,
                b.modality,
                b.layer_index,
                b.role_sort_order,
                &b.canon_name,
            ))
    });

    Ok(out)
}

fn strip_hf_model_prefix(name: &str) -> &str {
    for pfx in [
        "language_model.model.",
        "language_model.",
        "text_model.model.",
        "text_model.",
        "model.",
        "transformer.",
        "encoder.",
    ] {
        if let Some(rest) = name.strip_prefix(pfx) {
            return rest;
        }
    }
    name
}

fn validate_f32_le_finite(src_name: &str, src_bytes: &[u8]) -> Result<(), String> {
    let safe_name = geru_format::sanitize_for_terminal(src_name);
    if src_bytes.len() % 4 != 0 {
        return Err(format!(
            "F32 tensor '{}' byte length {} is not divisible by 4",
            safe_name,
            src_bytes.len()
        ));
    }
    for (i, chunk) in src_bytes.chunks_exact(4).enumerate() {
        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !f.is_finite() {
            return Err(format!(
                "[GERU-SECURITY] non-finite F32 float ({}) in source tensor '{}' at index {}",
                f, safe_name, i
            ));
        }
    }
    Ok(())
}

fn parse_hf_layer_and_suffix(stripped: &str) -> Option<(usize, &str)> {
    for pfx in ["layers.", "layer.", "h.", "blk."] {
        if let Some(rest) = stripped.strip_prefix(pfx) {
            let dot = rest.find('.')?;
            let idx: usize = rest[..dot].parse().ok()?;
            return Some((idx, &rest[dot + 1..]));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::validate_f32_le_finite;

    #[test]
    fn l2_validate_f32_le_finite_rejects_nan_inf_and_unaligned_len() {
        let mut ok_bytes = Vec::new();
        for v in [0.0f32, -1.5, 42.25] {
            ok_bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert!(validate_f32_le_finite("blk.0.attn_norm.weight", &ok_bytes).is_ok());

        let mut nan_bytes = ok_bytes.clone();
        nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        let err_nan = validate_f32_le_finite("blk.0.attn_norm.weight", &nan_bytes).unwrap_err();
        assert!(err_nan.contains("non-finite"), "got: {err_nan}");

        let mut inf_bytes = Vec::new();
        inf_bytes.extend_from_slice(&f32::INFINITY.to_le_bytes());
        let err_inf = validate_f32_le_finite("blk.0.ffn_norm.weight", &inf_bytes).unwrap_err();
        assert!(err_inf.contains("non-finite"), "got: {err_inf}");

        let err_len = validate_f32_le_finite("bad_len", &[1u8, 2, 3]).unwrap_err();
        assert!(err_len.contains("not divisible by 4"), "got: {err_len}");
    }

    #[test]
    fn unigram_vocab_rejects_non_array_entry_instead_of_desyncing_scores() {
        let cfg = serde_json::json!({ "model_type": "xlm-roberta" });
        let tok_raw = br#"{"model":{"type":"Unigram","vocab":[["<unk>",0.0],"not-an-array",["hello",-1.5]]}}"#;
        let tok_cfg_raw = br#"{}"#;
        let err = super::extract_hf_tokenizer_spec_with_cached(
            std::path::Path::new("."),
            &cfg,
            3,
            Some(tok_raw),
            Some(tok_cfg_raw),
        )
        .unwrap_err();
        assert!(
            err.contains("invalid Unigram vocab entry at 1"),
            "expected explicit error on non-array Unigram vocab entry, got: {err}"
        );
    }
}
