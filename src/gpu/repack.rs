//! On-load `.gguf` / `.geru` -> `GpuTcI8` in-memory repacking and standalone `.geru` container writing.
//!
//! Raw `.gguf` opens strictly in-RAM/VRAM with `0` disk writes (`benchmarks/models/` stays clean).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use geru_format::metadata::{
    keys, GeneralMetadataSpec, GeruKvValue, GpuModalitySpec, GpuTransformSpec, TextModalitySpec,
    TokenizerMetadataSpec,
};
use geru_format::{
    GeruContainerView, GeruStreamingWriter, GeruTensorPlan, ModalityDomain, StorageEncoding,
    TensorRole, FLAG_GPU_DMA_READY, FLAG_LAYER_GROUPED_4K, FLAG_MRL_SUPPORTED, FLAG_TEXT_BACKBONE,
    MODALITY_TEXT,
};

use super::memory::{GpuWeightKind, LayerMatrixSpec, LayerPlanGpu};
use crate::engine::PinnedLayerNorms;
use crate::gguf::{GgufModel, PoolingType};
use crate::memory::MemoryMappedModel;
use crate::quant::{bf16_to_f32, f16_to_f32};
use crate::requant::{
    gpu_tc_i8_group128_payload_len_checked, gpu_tc_i8_group128_twin_payload_len_checked,
    gpu_tc_i8_row_payload_len_checked, requant_slice_to_gpu_tc_i8_group128_into,
    requant_slice_to_gpu_tc_i8_row_into, requant_slices_to_gpu_tc_i8_group128_twin_into,
    GpuRepackSrcKind, GpuWeightTransform,
};
use crate::tokenizer::GgufTokenizer;
use crate::types::{GgmlType, TensorDesc};

const GPU_PACK_ALIGNMENT: u64 = 4096;

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuOnloadMatrixRole {
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    FfnGate,
    FfnUp,
    FfnDown,
    FfnGateUpTwin,
}

#[derive(Clone, Debug)]
pub struct GpuOnloadMatrixSource {
    pub role: GpuOnloadMatrixRole,
    pub canon_name: String,
    pub target_encoding: StorageEncoding,
    pub target_kind: GpuWeightKind,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rel_offset_in_layer: u64,
    pub dst_byte_len: usize,
    pub src_abs_offset: u64,
    pub src_byte_len: usize,
    pub src_kind: GpuRepackSrcKind,
    /// Secondary source tensor for `FfnGateUpTwin` (`up` matrix; primary is `gate`).
    pub src2_abs_offset: u64,
    pub src2_byte_len: usize,
    pub src2_kind: Option<GpuRepackSrcKind>,
    pub use_hadamard_128: bool,
    pub use_hadamard_2pass: bool,
    pub fold_ffn_gamma: bool,
    pub copy_raw: bool,
}

#[derive(Clone, Debug)]
pub struct GpuOnloadLayerPlan {
    pub layer_idx: usize,
    pub gpu_plan: LayerPlanGpu,
    pub matrices: Vec<GpuOnloadMatrixSource>,
    pub smooth_wdown: bool,
}

#[derive(Clone, Debug)]
pub struct GpuOnloadPlan {
    pub needs_repack: bool,
    pub fast_per_row: bool,
    pub smooth_wdown: bool,
    pub unified_layout: bool,
    pub gpu_xform: GpuTransformSpec,
    pub layers: Vec<GpuOnloadLayerPlan>,
    pub max_layer_bytes: u64,
}

fn find_gate_up_twin_desc(layer: &crate::gguf::LayerBlock) -> Option<&TensorDesc> {
    layer
        .other_tensors
        .values()
        .find(|d| d.name.ends_with(".ffn_gate_up.weight") || d.name.ends_with("ffn_gate_up.weight"))
}

fn check_2d_align(desc: &TensorDesc, expected_in: usize, expected_out: usize) -> Option<(usize, usize)> {
    if desc.dims.len() != 2 {
        return None;
    }
    let in_dim = desc.dims[0] as usize;
    let out_dim = desc.dims[1] as usize;
    if in_dim != expected_in || out_dim != expected_out {
        return None;
    }
    if in_dim == 0 || out_dim == 0 || in_dim % 32 != 0 || out_dim % 16 != 0 {
        return None;
    }
    Some((in_dim, out_dim))
}

fn resolve_src_kind(
    desc: &TensorDesc,
    enc_by_name: Option<&HashMap<&str, StorageEncoding>>,
) -> Result<(GpuRepackSrcKind, bool), String> {
    if let Some(map) = enc_by_name {
        let enc = map
            .get(desc.name.as_str())
            .copied()
            .ok_or_else(|| format!("Missing .geru TOC encoding for '{}'", desc.name))?;
        match enc {
            StorageEncoding::GpuTcI8Row
            | StorageEncoding::GpuTcI8Group128
            | StorageEncoding::UnifiedI8Row
            | StorageEncoding::UnifiedI8RowG128Aux => {
                return Ok((GpuRepackSrcKind::F16, false)); // Already packed GPU TC
            }
            other => {
                let sk = GpuRepackSrcKind::from_storage_encoding(other)
                    .map_err(|e| format!("'{}': {}", desc.name, e))?;
                return Ok((sk, true));
            }
        }
    }
    let sk = GpuRepackSrcKind::from_ggml_type(desc.ggml_type)
        .map_err(|e| format!("'{}': {}", desc.name, e))?;
    Ok((sk, true))
}

/// Checks whether a model's 2D layer weights are either natively `GpuTcI8*` or eligible for
/// on-load lossless/quantized repack into `GpuTcI8Row` / `GpuTcI8Group128`.
pub fn supports_onload_gpu_tc_i8(
    model: &GgufModel,
    standalone_view: Option<&GeruContainerView<'_>>,
) -> bool {
    let hp = &model.hyperparams;
    let d_model = hp.embedding_length;
    let d_ffn = hp.feed_forward_length;
    let Some(q_dim) = hp.head_count.checked_mul(hp.head_dim) else {
        return false;
    };
    let Some(kv_dim) = hp.head_count_kv.checked_mul(hp.head_dim) else {
        return false;
    };

    if hp.head_dim == 0
        || hp.head_dim > 256
        || hp.head_dim % 2 != 0
        || d_model == 0
        || d_model > 8192
        || q_dim == 0
        || kv_dim == 0
        || q_dim % 16 != 0
        || kv_dim % 16 != 0
        || d_model % 32 != 0
        || d_ffn % 32 != 0
    {
        return false;
    }

    let enc_by_name: Option<HashMap<&str, StorageEncoding>> = standalone_view.map(|v| {
        v.tensors()
            .iter()
            .map(|e| (e.name.as_str(), e.encoding))
            .collect()
    });

    for layer in &model.layers {
        let twin_desc_opt = find_gate_up_twin_desc(layer);

        let check_mat = |opt: Option<&TensorDesc>, ein: usize, eout: usize| -> bool {
            let Some(d) = opt else {
                return false;
            };
            if check_2d_align(d, ein, eout).is_none() {
                return false;
            }
            resolve_src_kind(d, enc_by_name.as_ref()).is_ok()
        };

        if !check_mat(layer.attn_q.as_ref(), d_model, q_dim)
            || !check_mat(layer.attn_k.as_ref(), d_model, kv_dim)
            || !check_mat(layer.attn_v.as_ref(), d_model, kv_dim)
            || !check_mat(layer.attn_output.as_ref(), q_dim, d_model)
            || !check_mat(layer.ffn_down.as_ref(), d_ffn, d_model)
        {
            return false;
        }

        if let Some(twin) = twin_desc_opt {
            if !check_mat(Some(twin), d_model, d_ffn * 2) {
                return false;
            }
        } else if let Some(ref gate) = layer.ffn_gate {
            if !check_mat(Some(gate), d_model, d_ffn) || !check_mat(layer.ffn_up.as_ref(), d_model, d_ffn) {
                return false;
            }
        } else {
            // Non-gated 2-matrix FFN (e.g., BERT / BGE encoder)
            if !check_mat(layer.ffn_up.as_ref(), d_model, d_ffn) {
                return false;
            }
        }
    }
    true
}

/// Plans layer-by-layer on-load repacking geometry and equivalence transform specification
/// (`GpuTcI8Group128` + `FfnGateUpTwin` + `H_128` + optional `gamma_ffn` folding matching `geru-pack`).
#[cfg(test)]
pub fn plan_onload_gpu_repack(
    model: &GgufModel,
    standalone_view: Option<&GeruContainerView<'_>>,
) -> Result<GpuOnloadPlan, String> {
    plan_onload_gpu_repack_with_options(model, standalone_view, false)
}

/// Plans layer-by-layer on-load repacking geometry with optional `fast_per_row` mode
/// (`GpuTcI8Row` encoding 8 across all 7 linear roles + `H_128`, split gate/up, online `gamma_ffn`,
/// keeping `Group128` SwiGLU `W_down` activations with `enable_smooth_wdown = false`).
pub fn plan_onload_gpu_repack_with_options(
    model: &GgufModel,
    standalone_view: Option<&GeruContainerView<'_>>,
    fast_per_row: bool,
) -> Result<GpuOnloadPlan, String> {
    plan_onload_gpu_repack_with_options_ex(model, standalone_view, fast_per_row, true, false)
}

/// Extended on-load GPU repack planner allowing explicit control over `use_hadamard` (`H_128`)
/// and opt-in SmoothQuant `W_down` (`enable_smooth_wdown`).
pub fn plan_onload_gpu_repack_with_options_ex(
    model: &GgufModel,
    standalone_view: Option<&GeruContainerView<'_>>,
    fast_per_row: bool,
    use_hadamard: bool,
    enable_smooth_wdown: bool,
) -> Result<GpuOnloadPlan, String> {
    plan_onload_gpu_repack_with_options_ex2(
        model,
        standalone_view,
        fast_per_row,
        use_hadamard,
        enable_smooth_wdown,
        false,
    )
}

/// Extended on-load GPU repack planner allowing explicit control over `use_hadamard`,
/// `enable_smooth_wdown`, and 2-pass transposed `H_128` (`use_hadamard_2pass`).
pub fn plan_onload_gpu_repack_with_options_ex2(
    model: &GgufModel,
    standalone_view: Option<&GeruContainerView<'_>>,
    fast_per_row: bool,
    use_hadamard: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
) -> Result<GpuOnloadPlan, String> {
    let hp = &model.hyperparams;
    let d_model = hp.embedding_length;
    let d_ffn = hp.feed_forward_length;
    let n_heads = hp.head_count;
    let n_kv_heads = hp.head_count_kv;
    let head_dim = hp.head_dim;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let enc_by_name: Option<HashMap<&str, StorageEncoding>> = standalone_view.map(|v| {
        v.tensors()
            .iter()
            .map(|e| (e.name.as_str(), e.encoding))
            .collect()
    });

    let mut existing_xform = if let Some(v) = standalone_view {
        GpuTransformSpec::from_kv_map(v.kv())
            .map_err(|e| format!("Invalid GPU transform metadata in .geru container: {e}"))?
    } else {
        GpuTransformSpec::default()
    };

    // Determine whether ANY layer tensor requires repacking.
    let mut needs_repack = false;
    if let Some(ref map) = enc_by_name {
        for layer in &model.layers {
            let twin_opt = find_gate_up_twin_desc(layer);
            for d in [
                layer.attn_q.as_ref(),
                layer.attn_k.as_ref(),
                layer.attn_v.as_ref(),
                layer.attn_output.as_ref(),
                layer.ffn_gate.as_ref(),
                layer.ffn_up.as_ref(),
                layer.ffn_down.as_ref(),
                twin_opt,
            ]
            .into_iter()
            .flatten()
            {
                if let Some(enc) = map.get(d.name.as_str()) {
                    if !matches!(
                        enc,
                        StorageEncoding::GpuTcI8Row
                            | StorageEncoding::GpuTcI8Group128
                            | StorageEncoding::UnifiedI8Row
                            | StorageEncoding::UnifiedI8RowG128Aux
                    ) {
                        needs_repack = true;
                    }
                }
            }
        }
    } else {
        needs_repack = !model.layers.is_empty();
    }

    if !needs_repack {
        let existing_layout = standalone_view
            .and_then(|v| v.kv().get(keys::GERU_LAYOUT))
            .and_then(GeruKvValue::as_str);
        let is_unified_layout =
            existing_layout == Some(geru_format::LAYOUT_UNIFIED_FAST_ROW);
        let existing_fast_row = standalone_view
            .and_then(|v| v.kv().get(keys::GPU_FAST_PER_ROW))
            .and_then(GeruKvValue::as_bool)
            .unwrap_or(false);
        let existing_smooth_wdown = if is_unified_layout {
            false
        } else {
            standalone_view
                .and_then(|v| v.kv().get(keys::GPU_SMOOTH_WDOWN))
                .and_then(GeruKvValue::as_bool)
                .unwrap_or(false)
        };
        return Ok(GpuOnloadPlan {
            needs_repack: false,
            fast_per_row: fast_per_row || is_unified_layout || existing_fast_row,
            smooth_wdown: existing_smooth_wdown,
            unified_layout: is_unified_layout,
            gpu_xform: existing_xform,
            layers: Vec::new(),
            max_layer_bytes: 0,
        });
    }

    // Repack equivalence plan matching `tools/geru-pack/src/hf_convert.rs::plan_gpu_transform_spec`.
    let has_gated_ffn = model.layers.iter().all(|l| {
        (l.ffn_gate.is_some() && l.ffn_up.is_some()) || find_gate_up_twin_desc(l).is_some()
    });
    let mut all_qkv_repack = true;
    let mut all_wo_repack = true;
    let mut all_gate_up_repack = true;
    let mut all_wdown_repack = true;
    for l in &model.layers {
        for d in [l.attn_q.as_ref(), l.attn_k.as_ref(), l.attn_v.as_ref()]
            .into_iter()
            .flatten()
        {
            if !resolve_src_kind(d, enc_by_name.as_ref())?.1 {
                all_qkv_repack = false;
            }
        }
        if let Some(d) = l.attn_output.as_ref() {
            if !resolve_src_kind(d, enc_by_name.as_ref())?.1 {
                all_wo_repack = false;
            }
        }
        if let Some(twin) = find_gate_up_twin_desc(l) {
            if !resolve_src_kind(twin, enc_by_name.as_ref())?.1 {
                all_gate_up_repack = false;
            }
        } else {
            for d in [l.ffn_gate.as_ref(), l.ffn_up.as_ref()]
                .into_iter()
                .flatten()
            {
                if !resolve_src_kind(d, enc_by_name.as_ref())?.1 {
                    all_gate_up_repack = false;
                }
            }
        }
        if let Some(d) = l.ffn_down.as_ref() {
            if !resolve_src_kind(d, enc_by_name.as_ref())?.1 {
                all_wdown_repack = false;
            }
        }
    }
    let has_sandwich_post = model
        .layers
        .iter()
        .any(|l| l.attn_post_norm.is_some() || l.ffn_post_norm.is_some());
    let source_has_h_qkv = existing_xform.has_hadamard_role("qkv");
    let source_has_h_wo = existing_xform.has_hadamard_role("wo");
    let source_has_h_gate_up = existing_xform.has_hadamard_role("gate_up");
    let source_has_h_wdown = existing_xform.has_hadamard_role("wdown");
    let source_has_h2p_qkv = existing_xform.has_hadamard_2pass_role("qkv");
    let source_has_h2p_wo = existing_xform.has_hadamard_2pass_role("wo");
    let source_has_h2p_gate_up = existing_xform.has_hadamard_2pass_role("gate_up");
    let source_has_h2p_wdown = existing_xform.has_hadamard_2pass_role("wdown");
    let no_up_bias = !model.layers.iter().any(|l| l.ffn_up_bias.is_some());

    let allow_h_qkv =
        use_hadamard && all_qkv_repack && d_model % 128 == 0 && existing_xform.hadamard_block == 0;
    let allow_h_wo = use_hadamard
        && all_wo_repack
        && head_dim % 128 == 0
        && q_dim % 128 == 0
        && existing_xform.hadamard_block == 0;
    let allow_h_gate_up = use_hadamard
        && all_gate_up_repack
        && d_model % 128 == 0
        && existing_xform.hadamard_block == 0;
    let allow_h_wdown =
        use_hadamard && all_wdown_repack && d_ffn % 128 == 0 && existing_xform.hadamard_block == 0;
    let allow_h2p_qkv = allow_h_qkv
        && use_hadamard_2pass
        && fast_per_row
        && !hp.use_layer_norm
        && (256..=4096).contains(&d_model);
    let allow_h2p_wo = allow_h_wo
        && use_hadamard_2pass
        && fast_per_row
        && (256..=4096).contains(&q_dim);
    let allow_h2p_gate_up = allow_h_gate_up
        && use_hadamard_2pass
        && fast_per_row
        && !hp.use_layer_norm
        && (256..=4096).contains(&d_model);
    let allow_h2p_wdown = allow_h_wdown
        && fast_per_row
        && enable_smooth_wdown
        && has_gated_ffn
        && no_up_bias
        && !source_has_h_wdown
        && (256..=16384).contains(&d_ffn);
    // Never fold `ffn_norm` gamma into already-Hadamard-rotated or non-twin weights,
    // or in `fast_per_row` mode (where single per-row `GpuTcI8Row` scale requires online `gamma_ffn`).
    let allow_fold_ffn = !fast_per_row
        && !hp.use_layer_norm
        && !hp.post_norm
        && !hp.norm_plus_one
        && !has_sandwich_post
        && !existing_xform.has_gamma_folded_role("ffn")
        && !source_has_h_gate_up
        && all_gate_up_repack
        && has_gated_ffn
        && d_model % 128 == 0
        && d_ffn % 16 == 0;

    if existing_xform.hadamard_block == 0 {
        let mut h_roles = Vec::new();
        let mut h2p_roles = Vec::new();
        if allow_h_qkv {
            h_roles.push("qkv".to_string());
            if allow_h2p_qkv {
                h2p_roles.push("qkv".to_string());
            }
        }
        if allow_h_wo {
            h_roles.push("wo".to_string());
            if allow_h2p_wo {
                h2p_roles.push("wo".to_string());
            }
        }
        if allow_h_gate_up {
            h_roles.push("gate_up".to_string());
            if allow_h2p_gate_up {
                h2p_roles.push("gate_up".to_string());
            }
        }
        if allow_h_wdown {
            h_roles.push("wdown".to_string());
            if allow_h2p_wdown {
                h2p_roles.push("wdown".to_string());
            }
        }
        if !h_roles.is_empty() {
            existing_xform.hadamard_block = 128;
            existing_xform.hadamard_roles = h_roles.join(",");
            existing_xform.hadamard_2pass_roles = h2p_roles.join(",");
        }
    }
    if allow_fold_ffn {
        existing_xform.gamma_folded = true;
        if !existing_xform
            .gamma_folded_roles
            .split(',')
            .any(|r| r.trim() == "ffn")
        {
            if existing_xform.gamma_folded_roles.is_empty() {
                existing_xform.gamma_folded_roles = "ffn".to_string();
            } else {
                existing_xform.gamma_folded_roles.push_str(",ffn");
            }
        }
    }

    // Never re-apply H_128 (`H_128^2 = I`) when repacking an already-Hadamard-rotated source container.
    let eff_h_qkv = !source_has_h_qkv && existing_xform.has_hadamard_role("qkv");
    let eff_h_wo = !source_has_h_wo && existing_xform.has_hadamard_role("wo");
    let eff_h_gate_up = !source_has_h_gate_up && existing_xform.has_hadamard_role("gate_up");
    let eff_h_wdown = !source_has_h_wdown && existing_xform.has_hadamard_role("wdown");
    let eff_h2p_qkv = !source_has_h2p_qkv && existing_xform.has_hadamard_2pass_role("qkv");
    let eff_h2p_wo = !source_has_h2p_wo && existing_xform.has_hadamard_2pass_role("wo");
    let eff_h2p_gate_up = !source_has_h2p_gate_up && existing_xform.has_hadamard_2pass_role("gate_up");
    let eff_h2p_wdown = !source_has_h2p_wdown && existing_xform.has_hadamard_2pass_role("wdown");
    let eff_fold_ffn = allow_fold_ffn;

    let mut layer_plans = Vec::with_capacity(model.layers.len());
    let mut max_layer_bytes = 0u64;

    let pick_target = |in_dim: usize, out_dim: usize| -> Result<(StorageEncoding, GpuWeightKind, usize), String> {
        if !fast_per_row && in_dim % 128 == 0 && out_dim % 16 == 0 {
            let len = gpu_tc_i8_group128_payload_len_checked(in_dim, out_dim)
                .ok_or_else(|| format!("GpuTcI8Group128 overflow [{}, {}]", in_dim, out_dim))?;
            Ok((StorageEncoding::GpuTcI8Group128, GpuWeightKind::GpuTcI8Group128, len))
        } else if in_dim % 32 == 0 && out_dim % 16 == 0 {
            let len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim)
                .ok_or_else(|| format!("GpuTcI8Row overflow [{}, {}]", in_dim, out_dim))?;
            Ok((StorageEncoding::GpuTcI8Row, GpuWeightKind::GpuTcI8Row, len))
        } else {
            Err(format!("Unaligned matrix [{}, {}] for GpuTcI8", in_dim, out_dim))
        }
    };

    for (l_idx, layer) in model.layers.iter().enumerate() {
        let mut cursor = 0u64;
        let mut matrices = Vec::with_capacity(7);

        let push_single = |cursor: &mut u64,
                           matrices: &mut Vec<GpuOnloadMatrixSource>,
                           role: GpuOnloadMatrixRole,
                           desc: &TensorDesc,
                           canon_name: String,
                           in_dim: usize,
                           out_dim: usize,
                           use_hadamard_128: bool,
                           use_hadamard_2pass: bool|
         -> Result<LayerMatrixSpec, String> {
            let (src_kind, needs_mat_repack) = resolve_src_kind(desc, enc_by_name.as_ref())?;
            let (enc, kind, dst_byte_len) = if !needs_mat_repack {
                let raw_enc = enc_by_name
                    .as_ref()
                    .and_then(|m| m.get(desc.name.as_str()).copied())
                    .ok_or_else(|| format!("Missing encoding for '{}'", desc.name))?;
                match raw_enc {
                    StorageEncoding::GpuTcI8Group128 => {
                        let len = gpu_tc_i8_group128_payload_len_checked(in_dim, out_dim)
                            .ok_or_else(|| format!("GpuTcI8Group128 overflow [{}, {}]", in_dim, out_dim))?;
                        (StorageEncoding::GpuTcI8Group128, GpuWeightKind::GpuTcI8Group128, len)
                    }
                    StorageEncoding::GpuTcI8Row
                    | StorageEncoding::UnifiedI8Row
                    | StorageEncoding::UnifiedI8RowG128Aux => {
                        let len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim)
                            .ok_or_else(|| format!("GpuTcI8Row overflow [{}, {}]", in_dim, out_dim))?;
                        (StorageEncoding::GpuTcI8Row, GpuWeightKind::GpuTcI8Row, len)
                    }
                    other => {
                        return Err(format!("Unexpected raw GPU encoding {:?} on '{}'", other, desc.name));
                    }
                }
            } else {
                pick_target(in_dim, out_dim)?
            };
            let is_raw_unified = !needs_mat_repack
                && enc_by_name
                    .as_ref()
                    .and_then(|m| m.get(desc.name.as_str()).copied())
                    .is_some_and(|e| {
                        matches!(
                            e,
                            StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux
                        )
                    });
            if !needs_mat_repack
                && ((is_raw_unified && (desc.byte_len as usize) < dst_byte_len)
                    || (!is_raw_unified && desc.byte_len as usize != dst_byte_len))
            {
                return Err(format!(
                    "Raw GPU tensor '{}' byte_len {} != expected {}",
                    desc.name, desc.byte_len, dst_byte_len
                ));
            }
            *cursor = align_up_u64(*cursor, GPU_PACK_ALIGNMENT);
            let rel_off = *cursor;
            *cursor += dst_byte_len as u64;
            matrices.push(GpuOnloadMatrixSource {
                role,
                canon_name,
                target_encoding: enc,
                target_kind: kind,
                in_dim,
                out_dim,
                rel_offset_in_layer: rel_off,
                dst_byte_len,
                src_abs_offset: desc.abs_file_offset,
                src_byte_len: desc.byte_len as usize,
                src_kind,
                src2_abs_offset: 0,
                src2_byte_len: 0,
                src2_kind: None,
                use_hadamard_128: needs_mat_repack && use_hadamard_128,
                use_hadamard_2pass: needs_mat_repack && use_hadamard_2pass,
                fold_ffn_gamma: false,
                copy_raw: !needs_mat_repack,
            });
            Ok(LayerMatrixSpec {
                kind,
                rel_offset_in_layer: rel_off,
                byte_len: dst_byte_len as u64,
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                src_file_offset: desc.abs_file_offset,
            })
        };

        let q_desc = layer
            .attn_q
            .as_ref()
            .ok_or_else(|| format!("Layer {} missing attn_q.weight", l_idx))?;
        let k_desc = layer
            .attn_k
            .as_ref()
            .ok_or_else(|| format!("Layer {} missing attn_k.weight", l_idx))?;
        let v_desc = layer
            .attn_v
            .as_ref()
            .ok_or_else(|| format!("Layer {} missing attn_v.weight", l_idx))?;
        let o_desc = layer
            .attn_output
            .as_ref()
            .ok_or_else(|| format!("Layer {} missing attn_output.weight", l_idx))?;
        let twin_desc_opt = find_gate_up_twin_desc(layer);
        let down_desc = layer
            .ffn_down
            .as_ref()
            .ok_or_else(|| format!("Layer {} missing ffn_down.weight", l_idx))?;

        let q = push_single(
            &mut cursor,
            &mut matrices,
            GpuOnloadMatrixRole::AttnQ,
            q_desc,
            format!("blk.{}.attn_q.weight", l_idx),
            d_model,
            q_dim,
            eff_h_qkv,
            eff_h2p_qkv,
        )?;
        let k = push_single(
            &mut cursor,
            &mut matrices,
            GpuOnloadMatrixRole::AttnK,
            k_desc,
            format!("blk.{}.attn_k.weight", l_idx),
            d_model,
            kv_dim,
            eff_h_qkv,
            eff_h2p_qkv,
        )?;
        let v = push_single(
            &mut cursor,
            &mut matrices,
            GpuOnloadMatrixRole::AttnV,
            v_desc,
            format!("blk.{}.attn_v.weight", l_idx),
            d_model,
            kv_dim,
            eff_h_qkv,
            eff_h2p_qkv,
        )?;
        let o = push_single(
            &mut cursor,
            &mut matrices,
            GpuOnloadMatrixRole::AttnOut,
            o_desc,
            format!("blk.{}.attn_output.weight", l_idx),
            q_dim,
            d_model,
            eff_h_wo,
            eff_h2p_wo,
        )?;

        let mut gate = LayerMatrixSpec::default();
        let mut up = LayerMatrixSpec::default();
        let mut gate_up_twin = None;

        if let (Some(gate_desc), Some(up_desc)) = (layer.ffn_gate.as_ref(), layer.ffn_up.as_ref()) {
            let (g_kind, g_needs_repack) = resolve_src_kind(gate_desc, enc_by_name.as_ref())?;
            let (u_kind, u_needs_repack) = resolve_src_kind(up_desc, enc_by_name.as_ref())?;
            if !fast_per_row && d_model % 128 == 0 && d_ffn % 16 == 0 && g_needs_repack && u_needs_repack {
                let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d_model, d_ffn)
                    .ok_or_else(|| "FfnGateUpTwin length overflow".to_string())?;
                cursor = align_up_u64(cursor, GPU_PACK_ALIGNMENT);
                let rel_off = cursor;
                cursor += twin_len as u64;
                matrices.push(GpuOnloadMatrixSource {
                    role: GpuOnloadMatrixRole::FfnGateUpTwin,
                    canon_name: format!("blk.{}.ffn_gate_up.weight", l_idx),
                    target_encoding: StorageEncoding::GpuTcI8Group128,
                    target_kind: GpuWeightKind::GpuTcI8Group128,
                    in_dim: d_model,
                    out_dim: d_ffn * 2,
                    rel_offset_in_layer: rel_off,
                    dst_byte_len: twin_len,
                    src_abs_offset: gate_desc.abs_file_offset,
                    src_byte_len: gate_desc.byte_len as usize,
                    src_kind: g_kind,
                    src2_abs_offset: up_desc.abs_file_offset,
                    src2_byte_len: up_desc.byte_len as usize,
                    src2_kind: Some(u_kind),
                    use_hadamard_128: eff_h_gate_up,
                    use_hadamard_2pass: false,
                    fold_ffn_gamma: eff_fold_ffn,
                    copy_raw: false,
                });
                gate_up_twin = Some(LayerMatrixSpec {
                    kind: GpuWeightKind::GpuTcI8Group128,
                    rel_offset_in_layer: rel_off,
                    byte_len: twin_len as u64,
                    in_dim: d_model as u32,
                    out_dim: (d_ffn * 2) as u32,
                    src_file_offset: gate_desc.abs_file_offset,
                });
            } else {
                gate = push_single(
                    &mut cursor,
                    &mut matrices,
                    GpuOnloadMatrixRole::FfnGate,
                    gate_desc,
                    format!("blk.{}.ffn_gate.weight", l_idx),
                    d_model,
                    d_ffn,
                    eff_h_gate_up,
                    eff_h2p_gate_up,
                )?;
                up = push_single(
                    &mut cursor,
                    &mut matrices,
                    GpuOnloadMatrixRole::FfnUp,
                    up_desc,
                    format!("blk.{}.ffn_up.weight", l_idx),
                    d_model,
                    d_ffn,
                    eff_h_gate_up,
                    eff_h2p_gate_up,
                )?;
            }
        } else if let Some(twin_desc) = twin_desc_opt {
            let (t_kind, needs_twin_repack) = resolve_src_kind(twin_desc, enc_by_name.as_ref())?;
            if !needs_twin_repack {
                let raw_enc = enc_by_name
                    .as_ref()
                    .and_then(|m| m.get(twin_desc.name.as_str()).copied())
                    .ok_or_else(|| format!("Missing encoding for '{}'", twin_desc.name))?;
                if raw_enc != StorageEncoding::GpuTcI8Group128
                    || d_model % 128 != 0
                    || d_ffn % 16 != 0
                {
                    return Err(format!(
                        "Layer {} raw ffn_gate_up.weight unsupported layout {:?} [{}, {}]",
                        l_idx, raw_enc, d_model, d_ffn * 2
                    ));
                }
                let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d_model, d_ffn)
                    .ok_or_else(|| "FfnGateUpTwin length overflow".to_string())?;
                if twin_desc.byte_len as usize != twin_len {
                    return Err(format!(
                        "Layer {} raw ffn_gate_up.weight byte_len {} != expected {}",
                        l_idx, twin_desc.byte_len, twin_len
                    ));
                }
                cursor = align_up_u64(cursor, GPU_PACK_ALIGNMENT);
                let rel_off = cursor;
                cursor += twin_len as u64;
                matrices.push(GpuOnloadMatrixSource {
                    role: GpuOnloadMatrixRole::FfnGateUpTwin,
                    canon_name: format!("blk.{}.ffn_gate_up.weight", l_idx),
                    target_encoding: StorageEncoding::GpuTcI8Group128,
                    target_kind: GpuWeightKind::GpuTcI8Group128,
                    in_dim: d_model,
                    out_dim: d_ffn * 2,
                    rel_offset_in_layer: rel_off,
                    dst_byte_len: twin_len,
                    src_abs_offset: twin_desc.abs_file_offset,
                    src_byte_len: twin_desc.byte_len as usize,
                    src_kind: t_kind,
                    src2_abs_offset: 0,
                    src2_byte_len: 0,
                    src2_kind: None,
                    use_hadamard_128: false,
                    use_hadamard_2pass: false,
                    fold_ffn_gamma: false,
                    copy_raw: true,
                });
                gate_up_twin = Some(LayerMatrixSpec {
                    kind: GpuWeightKind::GpuTcI8Group128,
                    rel_offset_in_layer: rel_off,
                    byte_len: twin_len as u64,
                    in_dim: d_model as u32,
                    out_dim: (d_ffn * 2) as u32,
                    src_file_offset: twin_desc.abs_file_offset,
                });
            } else {
                if matches!(
                    t_kind,
                    GpuRepackSrcKind::Rowq8TetradU8F32 | GpuRepackSrcKind::Blockq8TetradU8F16
                ) {
                    return Err(format!(
                        "Layer {} ffn_gate_up.weight {:?} cannot be split by byte_len / 2 (tetrad-interleaved layout)",
                        l_idx, t_kind
                    ));
                }
                if twin_desc.byte_len % 2 != 0 {
                    return Err(format!(
                        "Layer {} ffn_gate_up.weight byte_len {} is odd",
                        l_idx, twin_desc.byte_len
                    ));
                }
                let half_bytes = (twin_desc.byte_len / 2) as usize;
                let g_off = twin_desc.abs_file_offset;
                let u_off = g_off + half_bytes as u64;
                if !fast_per_row && d_model % 128 == 0 && d_ffn % 16 == 0 {
                    let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d_model, d_ffn)
                        .ok_or_else(|| "FfnGateUpTwin length overflow".to_string())?;
                    cursor = align_up_u64(cursor, GPU_PACK_ALIGNMENT);
                    let rel_off = cursor;
                    cursor += twin_len as u64;
                    matrices.push(GpuOnloadMatrixSource {
                        role: GpuOnloadMatrixRole::FfnGateUpTwin,
                        canon_name: format!("blk.{}.ffn_gate_up.weight", l_idx),
                        target_encoding: StorageEncoding::GpuTcI8Group128,
                        target_kind: GpuWeightKind::GpuTcI8Group128,
                        in_dim: d_model,
                        out_dim: d_ffn * 2,
                        rel_offset_in_layer: rel_off,
                        dst_byte_len: twin_len,
                        src_abs_offset: g_off,
                        src_byte_len: half_bytes,
                        src_kind: t_kind,
                        src2_abs_offset: u_off,
                        src2_byte_len: half_bytes,
                        src2_kind: Some(t_kind),
                        use_hadamard_128: eff_h_gate_up,
                        use_hadamard_2pass: false,
                        fold_ffn_gamma: eff_fold_ffn,
                        copy_raw: false,
                    });
                    gate_up_twin = Some(LayerMatrixSpec {
                        kind: GpuWeightKind::GpuTcI8Group128,
                        rel_offset_in_layer: rel_off,
                        byte_len: twin_len as u64,
                        in_dim: d_model as u32,
                        out_dim: (d_ffn * 2) as u32,
                        src_file_offset: g_off,
                    });
                } else {
                    let mut gate_split = twin_desc.clone();
                    gate_split.dims = vec![d_model as u64, d_ffn as u64];
                    gate_split.byte_len = half_bytes as u64;
                    let mut up_split = gate_split.clone();
                    up_split.abs_file_offset = u_off;
                    up_split.rel_offset = twin_desc.rel_offset + half_bytes as u64;
                    gate = push_single(
                        &mut cursor,
                        &mut matrices,
                        GpuOnloadMatrixRole::FfnGate,
                        &gate_split,
                        format!("blk.{}.ffn_gate.weight", l_idx),
                        d_model,
                        d_ffn,
                        eff_h_gate_up,
                        eff_h2p_gate_up,
                    )?;
                    up = push_single(
                        &mut cursor,
                        &mut matrices,
                        GpuOnloadMatrixRole::FfnUp,
                        &up_split,
                        format!("blk.{}.ffn_up.weight", l_idx),
                        d_model,
                        d_ffn,
                        eff_h_gate_up,
                        eff_h2p_gate_up,
                    )?;
                }
            }
        } else if layer.ffn_gate.is_some() {
            return Err(format!("Layer {} missing ffn_up.weight", l_idx));
        } else {
            let up_desc = layer
                .ffn_up
                .as_ref()
                .ok_or_else(|| format!("Layer {} missing ffn_up.weight", l_idx))?;
            up = push_single(
                &mut cursor,
                &mut matrices,
                GpuOnloadMatrixRole::FfnUp,
                up_desc,
                format!("blk.{}.ffn_up.weight", l_idx),
                d_model,
                d_ffn,
                eff_h_gate_up,
                eff_h2p_gate_up,
            )?;
        }

        let down = push_single(
            &mut cursor,
            &mut matrices,
            GpuOnloadMatrixRole::FfnDown,
            down_desc,
            format!("blk.{}.ffn_down.weight", l_idx),
            d_ffn,
            d_model,
            eff_h_wdown,
            eff_h2p_wdown,
        )?;

        let smooth_wdown = fast_per_row
            && enable_smooth_wdown
            && has_gated_ffn
            && layer.ffn_up_bias.is_none()
            && !source_has_h_wdown
            && gate.kind == GpuWeightKind::GpuTcI8Row
            && up.kind == GpuWeightKind::GpuTcI8Row
            && down.kind == GpuWeightKind::GpuTcI8Row
            && matrices
                .iter()
                .filter(|m| {
                    matches!(
                        m.role,
                        GpuOnloadMatrixRole::FfnGate
                            | GpuOnloadMatrixRole::FfnUp
                            | GpuOnloadMatrixRole::FfnDown
                    )
                })
                .all(|m| !m.copy_raw);

        let span_len = align_up_u64(cursor, GPU_PACK_ALIGNMENT);
        max_layer_bytes = max_layer_bytes.max(span_len);
        layer_plans.push(GpuOnloadLayerPlan {
            layer_idx: l_idx,
            gpu_plan: LayerPlanGpu {
                layer_idx: l_idx,
                layers_region_start: 0,
                byte_len: span_len,
                pinned_vram_offset: None,
                contiguous_from_layers_region: false,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                gate_up_twin,
                needs_f32_ffn_act: true,
                needs_q8_ffn_act: false,
            },
            matrices,
            smooth_wdown,
        });
    }

    let any_smooth_wdown = layer_plans.iter().any(|l| l.smooth_wdown);
    Ok(GpuOnloadPlan {
        needs_repack: true,
        fast_per_row,
        smooth_wdown: any_smooth_wdown,
        unified_layout: false,
        gpu_xform: existing_xform,
        layers: layer_plans,
        max_layer_bytes,
    })
}

/// Plans GGUF -> unified standalone `.geru` packing (`geru.layout = "unified_fast_row"`,
/// `UnifiedI8Row` (`10`) on Q/K/V/O/Gate/Up and `UnifiedI8RowG128Aux` (`11`) on `W_down`
/// when `in_dim % 128 == 0`, else `UnifiedI8Row`), matching `fast_per_row` (`smooth_wdown=false`) with `H_128` +
/// split gate/up + online `gamma_ffn` + `gpu.smooth_wdown = false`.
pub fn plan_onload_unified_pack_with_options(
    model: &GgufModel,
    use_hadamard: bool,
) -> Result<GpuOnloadPlan, String> {
    plan_onload_unified_pack_with_options_ex(model, use_hadamard, false)
}

/// Plans GGUF -> unified standalone `.geru` packing with optional 2-pass transposed `H_128`.
pub fn plan_onload_unified_pack_with_options_ex(
    model: &GgufModel,
    use_hadamard: bool,
    use_hadamard_2pass: bool,
) -> Result<GpuOnloadPlan, String> {
    let mut plan = plan_onload_gpu_repack_with_options_ex2(
        model,
        None,
        true,
        use_hadamard,
        false,
        use_hadamard_2pass,
    )?;
    plan.unified_layout = true;
    plan.fast_per_row = true;
    plan.smooth_wdown = false;
    for layer_plan in &mut plan.layers {
        for matrix in &mut layer_plan.matrices {
            matrix.target_encoding = if matrix.role == GpuOnloadMatrixRole::FfnDown
                && matrix.in_dim % 128 == 0
                && matrix.out_dim % 16 == 0
            {
                StorageEncoding::UnifiedI8RowG128Aux
            } else {
                StorageEncoding::UnifiedI8Row
            };
        }
    }
    Ok(plan)
}

fn decode_src_block32_f32(
    kind: GpuRepackSrcKind,
    data: &[u8],
    in_dim: usize,
    panel_len: usize,
    row: usize,
    b_idx: usize,
    dst: &mut [f32; 32],
) {
    match kind {
        GpuRepackSrcKind::F16 => {
            let base = (row * in_dim + b_idx * 32) * 2;
            for e in 0..32 {
                let o = base + e * 2;
                dst[e] = f16_to_f32(u16::from_le_bytes([data[o], data[o + 1]]));
            }
        }
        GpuRepackSrcKind::BF16 => {
            let base = (row * in_dim + b_idx * 32) * 2;
            for e in 0..32 {
                let o = base + e * 2;
                dst[e] = bf16_to_f32(u16::from_le_bytes([data[o], data[o + 1]]));
            }
        }
        GpuRepackSrcKind::F32 => {
            let base = (row * in_dim + b_idx * 32) * 4;
            for e in 0..32 {
                let o = base + e * 4;
                dst[e] = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
            }
        }
        GpuRepackSrcKind::Q8_0 => {
            let n_blocks = in_dim / 32;
            let blk_off = (row * n_blocks + b_idx) * 34;
            let d = f16_to_f32(u16::from_le_bytes([data[blk_off], data[blk_off + 1]]));
            let qs = &data[blk_off + 2..blk_off + 34];
            for e in 0..32 {
                dst[e] = (qs[e] as i8 as f32) * d;
            }
        }
        GpuRepackSrcKind::Rowq8TetradU8F32 => {
            let n_blocks = in_dim / 32;
            let t = row >> 2;
            let lane = row & 3;
            let p_off = (t * n_blocks + b_idx) * 128 + lane * 32;
            let s_off = panel_len + row * 4;
            let d = f32::from_le_bytes([data[s_off], data[s_off + 1], data[s_off + 2], data[s_off + 3]]);
            let qs = &data[p_off..p_off + 32];
            for e in 0..32 {
                dst[e] = ((qs[e] as i32) - 128) as f32 * d;
            }
        }
        GpuRepackSrcKind::Blockq8TetradU8F16 => {
            let n_blocks = in_dim / 32;
            let t = row >> 2;
            let lane = row & 3;
            let p_off = (t * n_blocks + b_idx) * 128 + lane * 32;
            let s_off = panel_len + (t * n_blocks + b_idx) * 8 + lane * 2;
            let d = f16_to_f32(u16::from_le_bytes([data[s_off], data[s_off + 1]]));
            let qs = &data[p_off..p_off + 32];
            for e in 0..32 {
                dst[e] = ((qs[e] as i32) - 128) as f32 * d;
            }
        }
    }
}

fn compute_row_l2_norms(
    kind: GpuRepackSrcKind,
    data: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
) -> Result<Vec<f32>, String> {
    let expected = kind
        .expected_byte_len(in_dim, rows)
        .ok_or_else(|| "Row L2 norm source overflow".to_string())?;
    if data.len() < expected {
        return Err(format!("Row L2 norm source {} B < expected {} B", data.len(), expected));
    }
    let panel_len = rows * (in_dim / 32) * crate::kernels::ROWQ8_PANEL_REC_BYTES;
    let n_blocks = in_dim / 32;
    let mut out = vec![0.0f32; rows];
    if rows == 0 || n_blocks == 0 {
        return Ok(out);
    }
    let workers = num_threads.clamp(1, rows);
    let rows_per_worker = rows.div_ceil(workers);
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(workers);
    let mut row_base = 0usize;
    let mut rest = out.as_mut_slice();
    while row_base < rows {
        let count = (rows - row_base).min(rows_per_worker);
        let (chunk, next_rest) = rest.split_at_mut(count);
        rest = next_rest;
        let r0 = row_base;
        tasks.push(Box::new(move || {
            let mut blk = [0.0f32; 32];
            for local_r in 0..count {
                let r = r0 + local_r;
                let mut ss = 0.0f64;
                for b in 0..n_blocks {
                    decode_src_block32_f32(kind, data, in_dim, panel_len, r, b, &mut blk);
                    for &v in &blk {
                        let vf = v as f64;
                        ss += vf * vf;
                    }
                }
                chunk[local_r] = ss.sqrt() as f32;
            }
        }));
        row_base += count;
    }
    crate::kernels::global_thread_pool()
        .execute_batch_scoped(tasks)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

fn compute_col_l2_norms(
    kind: GpuRepackSrcKind,
    data: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
) -> Result<Vec<f32>, String> {
    let expected = kind
        .expected_byte_len(in_dim, rows)
        .ok_or_else(|| "Col L2 norm source overflow".to_string())?;
    if data.len() < expected {
        return Err(format!("Col L2 norm source {} B < expected {} B", data.len(), expected));
    }
    let panel_len = rows * (in_dim / 32) * crate::kernels::ROWQ8_PANEL_REC_BYTES;
    let n_blocks = in_dim / 32;
    let mut col_ss = vec![0.0f64; in_dim];
    if rows == 0 || n_blocks == 0 {
        return Ok(vec![0.0f32; in_dim]);
    }
    let workers = num_threads.clamp(1, rows);
    let rows_per_worker = rows.div_ceil(workers);
    let partials = std::sync::Mutex::new(Vec::with_capacity(workers));
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(workers);
    let mut row_base = 0usize;
    while row_base < rows {
        let count = (rows - row_base).min(rows_per_worker);
        let r0 = row_base;
        let partials_ref = &partials;
        tasks.push(Box::new(move || {
            let mut local_ss = vec![0.0f64; in_dim];
            let mut blk = [0.0f32; 32];
            for local_r in 0..count {
                let r = r0 + local_r;
                for b in 0..n_blocks {
                    decode_src_block32_f32(kind, data, in_dim, panel_len, r, b, &mut blk);
                    let c0 = b * 32;
                    for e in 0..32 {
                        let vf = blk[e] as f64;
                        local_ss[c0 + e] += vf * vf;
                    }
                }
            }
            partials_ref.lock().unwrap().push(local_ss);
        }));
        row_base += count;
    }
    crate::kernels::global_thread_pool()
        .execute_batch_scoped(tasks)
        .map_err(|e| e.to_string())?;
    for ls in partials.into_inner().unwrap() {
        for j in 0..in_dim {
            col_ss[j] += ls[j];
        }
    }
    Ok(col_ss.into_iter().map(|s| s.sqrt() as f32).collect())
}

/// Computes zero-calibration offline SmoothQuant channel scales
/// `s_j = ((||W_gate[j]||_2 * ||W_up[j]||_2)^0.5 / ||W_down[:, j]||_2^1.25)`
/// normalized to geometric mean 1.0 and clamped to `[0.25, 4.0]`.
fn compute_smoothquant_wdown_scales(
    plan: &GpuOnloadLayerPlan,
    data: &[u8],
    num_threads: usize,
) -> Result<Option<Vec<f32>>, String> {
    if !plan.smooth_wdown {
        return Ok(None);
    }
    let find_role = |r: GpuOnloadMatrixRole| plan.matrices.iter().find(|m| m.role == r);
    let (Some(gate_m), Some(up_m), Some(down_m)) = (
        find_role(GpuOnloadMatrixRole::FfnGate),
        find_role(GpuOnloadMatrixRole::FfnUp),
        find_role(GpuOnloadMatrixRole::FfnDown),
    ) else {
        return Ok(None);
    };
    let slice_for = |m: &GpuOnloadMatrixSource| -> Result<&[u8], String> {
        let s = m.src_abs_offset as usize;
        let e = s + m.src_byte_len;
        data.get(s..e)
            .ok_or_else(|| format!("Layer {} '{}' out of mmap bounds", plan.layer_idx, m.canon_name))
    };
    let d_ffn = down_m.in_dim;
    let gate_l2 = compute_row_l2_norms(
        gate_m.src_kind,
        slice_for(gate_m)?,
        gate_m.in_dim,
        gate_m.out_dim,
        num_threads,
    )?;
    let up_l2 = compute_row_l2_norms(
        up_m.src_kind,
        slice_for(up_m)?,
        up_m.in_dim,
        up_m.out_dim,
        num_threads,
    )?;
    let down_l2 = compute_col_l2_norms(
        down_m.src_kind,
        slice_for(down_m)?,
        down_m.in_dim,
        down_m.out_dim,
        num_threads,
    )?;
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
    let out: Vec<f32> = raw
        .into_iter()
        .map(|v| {
            let c = (v * inv_gm).clamp(0.25, 4.0);
            if c.is_finite() && c > 0.0 {
                c as f32
            } else {
                1.0f32
            }
        })
        .collect();
    Ok(Some(out))
}

/// Repacks all 2D weight matrices for one transformer layer into `dst[..plan.gpu_plan.byte_len]`.
pub fn repack_layer_into_slice(
    plan: &GpuOnloadLayerPlan,
    mmap: &MemoryMappedModel,
    pinned_ffn_norm: Option<&[f32]>,
    num_threads: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let needed = plan.gpu_plan.byte_len as usize;
    if dst.len() < needed {
        return Err(format!(
            "Layer {} repack destination buffer {} B < required {} B",
            plan.layer_idx,
            dst.len(),
            needed
        ));
    }
    dst[..needed].fill(0);
    let data = mmap.data();
    let smooth_scales = compute_smoothquant_wdown_scales(plan, data, num_threads)?;

    for mat in &plan.matrices {
        let s1_start = mat.src_abs_offset as usize;
        let s1_end = s1_start
            .checked_add(mat.src_byte_len)
            .ok_or_else(|| format!("Layer {} tensor '{}' offset overflow", plan.layer_idx, mat.canon_name))?;
        let s1 = data.get(s1_start..s1_end).ok_or_else(|| {
            format!(
                "Layer {} tensor '{}' out of mmap bounds ({}..{} vs {})",
                plan.layer_idx,
                mat.canon_name,
                s1_start,
                s1_end,
                data.len()
            )
        })?;

        let dst_start = mat.rel_offset_in_layer as usize;
        let dst_end = dst_start + mat.dst_byte_len;
        let out_slice = &mut dst[dst_start..dst_end];

        if mat.copy_raw {
            if s1.len() != out_slice.len() {
                return Err(format!(
                    "Layer {} raw matrix '{}' len {} != expected {}",
                    plan.layer_idx,
                    mat.canon_name,
                    s1.len(),
                    out_slice.len()
                ));
            }
            out_slice.copy_from_slice(s1);
            continue;
        }

        let gamma_opt = if mat.role == GpuOnloadMatrixRole::FfnDown {
            smooth_scales
                .as_deref()
                .filter(|g| g.len() == mat.in_dim)
        } else if mat.fold_ffn_gamma {
            pinned_ffn_norm.filter(|g| g.len() == mat.in_dim)
        } else {
            None
        };
        let xform = GpuWeightTransform {
            gamma: gamma_opt,
            hadamard_128: mat.use_hadamard_128,
            hadamard_2pass: mat.use_hadamard_2pass,
        };

        match mat.role {
            GpuOnloadMatrixRole::FfnGateUpTwin => {
                let s2_start = mat.src2_abs_offset as usize;
                let s2_end = s2_start
                    .checked_add(mat.src2_byte_len)
                    .ok_or_else(|| format!("Layer {} up offset overflow", plan.layer_idx))?;
                let s2 = data.get(s2_start..s2_end).ok_or_else(|| {
                    format!(
                        "Layer {} up tensor out of mmap bounds ({}..{})",
                        plan.layer_idx, s2_start, s2_end
                    )
                })?;
                let up_kind = mat.src2_kind.unwrap_or(mat.src_kind);
                let half_ffn = mat.out_dim / 2;
                requant_slices_to_gpu_tc_i8_group128_twin_into(
                    s1,
                    mat.src_kind,
                    s2,
                    up_kind,
                    mat.in_dim,
                    half_ffn,
                    num_threads,
                    xform,
                    out_slice,
                )
                .map_err(|e| e.to_string())?;
            }
            _ => match mat.target_kind {
                GpuWeightKind::GpuTcI8Group128 => {
                    requant_slice_to_gpu_tc_i8_group128_into(
                        s1,
                        mat.src_kind,
                        mat.in_dim,
                        mat.out_dim,
                        num_threads,
                        xform,
                        out_slice,
                    )
                    .map_err(|e| e.to_string())?;
                }
                GpuWeightKind::GpuTcI8Row => {
                    requant_slice_to_gpu_tc_i8_row_into(
                        s1,
                        mat.src_kind,
                        mat.in_dim,
                        mat.out_dim,
                        num_threads,
                        xform,
                        out_slice,
                    )
                    .map_err(|e| e.to_string())?;
                    if mat.role == GpuOnloadMatrixRole::FfnUp {
                        if let Some(ref s) = smooth_scales {
                            if s.len() == mat.out_dim {
                                let tile_stride = 64usize + 16usize * mat.in_dim;
                                for (j, &sj) in s.iter().enumerate() {
                                    let off = (j / 16) * tile_stride + (j % 16) * 4;
                                    let d = f32::from_le_bytes(
                                        out_slice[off..off + 4].try_into().unwrap(),
                                    );
                                    let scaled = d / sj;
                                    out_slice[off..off + 4].copy_from_slice(&scaled.to_le_bytes());
                                }
                            }
                        }
                    }
                }
                other => {
                    return Err(format!("Unsupported GPU repack target {:?}", other));
                }
            },
        }
    }

    Ok(())
}

fn global_raw_mmap_slice<'a>(
    mmap: &'a MemoryMappedModel,
    desc: &TensorDesc,
) -> Result<(StorageEncoding, &'a [u8]), String> {
    let raw = mmap.global_tensor_slice(desc).map_err(|e| e.to_string())?;
    let enc = match desc.ggml_type {
        GgmlType::F32 => StorageEncoding::F32,
        GgmlType::F16 => StorageEncoding::F16,
        GgmlType::BF16 => StorageEncoding::BF16,
        GgmlType::Q8_0 => StorageEncoding::Q8_0,
        other => {
            return Err(format!(
                "Standalone .geru: unsupported global tensor '{}' dtype {:?}",
                desc.name, other
            ));
        }
    };
    Ok((enc, raw))
}

fn validate_1d_f32_desc<'a>(
    mmap: &'a MemoryMappedModel,
    desc: &TensorDesc,
) -> Result<&'a [u8], String> {
    let n = desc.num_elements();
    let slice = mmap.global_tensor_slice(desc).map_err(|e| e.to_string())?;
    let need = match desc.ggml_type {
        GgmlType::F32 => n * 4,
        GgmlType::F16 | GgmlType::BF16 => n * 2,
        other => {
            return Err(format!(
                "Unsupported 1D norm/bias dtype {:?} for '{}'",
                other, desc.name
            ));
        }
    };
    if slice.len() < need {
        return Err(format!("1D tensor '{}' truncated ({} < {})", desc.name, slice.len(), need));
    }
    Ok(&slice[..need])
}

fn extract_1d_f32_bytes_into(
    slice: &[u8],
    ggml_type: GgmlType,
    add_one: bool,
    out: &mut Vec<u8>,
) {
    out.clear();
    let delta = if add_one { 1.0f32 } else { 0.0f32 };
    match ggml_type {
        GgmlType::F32 => {
            if !add_one {
                out.extend_from_slice(slice);
            } else {
                out.reserve(slice.len());
                for chunk in slice.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) + delta;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        GgmlType::F16 => {
            out.reserve(slice.len() * 2);
            for chunk in slice.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.extend_from_slice(&(f16_to_f32(bits) + delta).to_le_bytes());
            }
        }
        GgmlType::BF16 => {
            out.reserve(slice.len() * 2);
            for chunk in slice.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.extend_from_slice(&(crate::quant::bf16_to_f32(bits) + delta).to_le_bytes());
            }
        }
        _ => {}
    }
}

enum GlobalStreamSource<'a> {
    MmapRaw(&'a [u8]),
    Mmap1d(&'a [u8], GgmlType, bool),
    F32Slice(&'a [f32]),
    F32Ones(usize),
}

/// Validates that `dims` has at most `MAX_MRL_DIMS_LEN` entries, is strictly ascending and
/// positive, and has no entry exceeding `hidden_size`.
pub fn validate_mrl_dims_for_hidden(dims: &[u32], hidden_size: u32) -> Result<(), String> {
    if dims.len() > crate::gguf::MAX_MRL_DIMS_LEN {
        return Err(format!(
            "mrl_dims length {} exceeds MAX_MRL_DIMS_LEN ({})",
            dims.len(),
            crate::gguf::MAX_MRL_DIMS_LEN
        ));
    }
    let mut prev = 0u32;
    for &d in dims {
        if d == 0 {
            return Err("mrl_dims entries must be positive (got 0)".to_string());
        }
        if d <= prev {
            return Err(format!(
                "mrl_dims must be strictly ascending without duplicates (got {} after {})",
                d, prev
            ));
        }
        if d > hidden_size {
            return Err(format!(
                "mrl_dims entry {} exceeds hidden_size ({})",
                d, hidden_size
            ));
        }
        prev = d;
    }
    Ok(())
}

/// Extracts `mrl_dims` from GGUF metadata (`text.mrl_dims`, `<arch>.mrl_dims`, or `mrl_dims`).
pub fn extract_gguf_mrl_dims(
    meta: &crate::gguf::GgufMetadata,
    architecture: &str,
) -> Result<Vec<u32>, String> {
    let keys_to_try = [
        keys::TEXT_MRL_DIMS.to_string(),
        format!("{architecture}.mrl_dims"),
        "mrl_dims".to_string(),
    ];
    for k in &keys_to_try {
        let Some(val) = meta.get(k) else {
            continue;
        };
        let Some(arr) = val.as_array() else {
            return Err(format!(
                "Invalid GGUF metadata '{}': expected array of positive u32 values",
                geru_format::sanitize_for_terminal(k)
            ));
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let parsed = match item {
                crate::gguf::GgufValue::U32(v) => Some(*v),
                crate::gguf::GgufValue::I32(v) if *v >= 0 => Some(*v as u32),
                crate::gguf::GgufValue::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
                crate::gguf::GgufValue::I64(v) if *v >= 0 && *v <= u32::MAX as i64 => {
                    Some(*v as u32)
                }
                _ => None,
            };
            let Some(v) = parsed else {
                return Err(format!(
                    "Invalid GGUF metadata '{}': contains non-u32 entry",
                    geru_format::sanitize_for_terminal(k)
                ));
            };
            out.push(v);
        }
        return Ok(out);
    }
    Ok(Vec::new())
}

/// Atomically converts a GGUF checkpoint directly into a standalone `.geru` container (`Unified`
/// or `Gpu` profile) binding `source_manifest_sha256`.
#[allow(clippy::too_many_arguments)]
pub fn write_standalone_gguf_geru_atomic<'a>(
    src_path: &Path,
    dest_path: &Path,
    model: &GgufModel,
    tokenizer: &GgufTokenizer,
    mmap: &'a MemoryMappedModel,
    pinned_norms: &'a [PinnedLayerNorms],
    pinned_output_norm: &'a [f32],
    plan: &GpuOnloadPlan,
    num_threads: usize,
    source_manifest_sha256: [u8; 32],
) -> Result<(), String> {
    write_gguf_geru_atomic_impl(
        src_path,
        dest_path,
        model,
        tokenizer,
        mmap,
        pinned_norms,
        pinned_output_norm,
        plan,
        num_threads,
        None,
        Some(source_manifest_sha256),
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn write_standalone_gguf_geru_atomic_with_overwrite<'a>(
    src_path: &Path,
    dest_path: &Path,
    model: &GgufModel,
    tokenizer: &GgufTokenizer,
    mmap: &'a MemoryMappedModel,
    pinned_norms: &'a [PinnedLayerNorms],
    pinned_output_norm: &'a [f32],
    plan: &GpuOnloadPlan,
    num_threads: usize,
    source_manifest_sha256: [u8; 32],
    overwrite: bool,
) -> Result<(), String> {
    write_gguf_geru_atomic_impl(
        src_path,
        dest_path,
        model,
        tokenizer,
        mmap,
        pinned_norms,
        pinned_output_norm,
        plan,
        num_threads,
        None,
        Some(source_manifest_sha256),
        overwrite,
        None,
    )
}

/// Atomically converts a GGUF checkpoint directly into a standalone `.geru` container
/// with explicit overwrite control and optional CLI-configured `mrl_dims`.
#[allow(clippy::too_many_arguments)]
pub fn write_standalone_gguf_geru_atomic_with_mrl_dims<'a>(
    src_path: &Path,
    dest_path: &Path,
    model: &GgufModel,
    tokenizer: &GgufTokenizer,
    mmap: &'a MemoryMappedModel,
    pinned_norms: &'a [PinnedLayerNorms],
    pinned_output_norm: &'a [f32],
    plan: &GpuOnloadPlan,
    num_threads: usize,
    source_manifest_sha256: [u8; 32],
    overwrite: bool,
    explicit_mrl_dims: &[u32],
) -> Result<(), String> {
    write_gguf_geru_atomic_impl(
        src_path,
        dest_path,
        model,
        tokenizer,
        mmap,
        pinned_norms,
        pinned_output_norm,
        plan,
        num_threads,
        None,
        Some(source_manifest_sha256),
        overwrite,
        Some(explicit_mrl_dims),
    )
}

#[allow(clippy::too_many_arguments)]
fn write_gguf_geru_atomic_impl<'a>(
    src_path: &Path,
    dest_path: &Path,
    model: &GgufModel,
    tokenizer: &GgufTokenizer,
    mmap: &'a MemoryMappedModel,
    pinned_norms: &'a [PinnedLayerNorms],
    pinned_output_norm: &'a [f32],
    plan: &GpuOnloadPlan,
    num_threads: usize,
    source_view: Option<&GeruContainerView<'_>>,
    explicit_manifest_sha256: Option<[u8; 32]>,
    overwrite: bool,
    explicit_mrl_dims: Option<&[u32]>,
) -> Result<(), String> {
    let hp = &model.hyperparams;
    let d_model = hp.embedding_length;

    let mut kv = BTreeMap::<String, GeruKvValue>::new();
    let model_name = model
        .metadata
        .get_str("general.name")
        .map(str::to_string)
        .unwrap_or_else(|| {
            src_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("geru-model")
                .to_string()
        });
    let task = model
        .metadata
        .get_str("general.task")
        .map(str::to_string)
        .unwrap_or_else(|| {
            if model.global_tensors.output.is_some() && matches!(hp.pooling_type, PoolingType::None)
            {
                "reranker".to_string()
            } else {
                "embedding".to_string()
            }
        });
    for (k, v) in (GeneralMetadataSpec {
        architecture: hp.architecture.clone(),
        name: model_name,
        task,
        source_format: if src_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            "gguf".to_string()
        } else {
            "geru-cpu".to_string()
        },
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }

    let hidden_size = u32::try_from(d_model)
        .map_err(|_| format!("embedding_length {} overflows u32", d_model))?;
    let mrl_dims = match explicit_mrl_dims {
        Some(dims) if !dims.is_empty() => dims.to_vec(),
        _ => extract_gguf_mrl_dims(&model.metadata, &hp.architecture)?,
    };
    validate_mrl_dims_for_hidden(&mrl_dims, hidden_size)?;
    let has_mrl_dims = !mrl_dims.is_empty();
    let pooling_str = match hp.pooling_type {
        PoolingType::None => "none",
        PoolingType::Mean => "mean",
        PoolingType::Cls => "cls",
        PoolingType::LastToken => "last",
    };
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: model.layers.len() as u32,
        head_count: hp.head_count as u32,
        kv_head_count: hp.head_count_kv as u32,
        head_dim: hp.head_dim as u32,
        ffn_size: hp.feed_forward_length as u32,
        rms_norm_eps: hp.rms_norm_eps,
        rope_theta: hp.rope_freq_base,
        context_length: u32::try_from(hp.context_length)
            .map_err(|_| format!("context_length {} exceeds u32", hp.context_length))?,
        pooling_type: pooling_str.to_string(),
        mrl_dims,
        // All 1D norms (pinned_norms, pinned_output_norm, token_embd_norm) are stored pre-shifted
        // (+1.0 when `hp.norm_plus_one == true`), and folded FFN gammas are `1.0`.
        norm_plus_one: false,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert(keys::TEXT_ROPE_NEOX.into(), GeruKvValue::Bool(hp.rope_neox));
    kv.insert(keys::TEXT_EMBED_SCALE.into(), GeruKvValue::F32(hp.embed_scale));
    kv.insert(keys::TEXT_FFN_GLU_TANH.into(), GeruKvValue::Bool(hp.ffn_glu_tanh));
    kv.insert(keys::TEXT_USE_LAYER_NORM.into(), GeruKvValue::Bool(hp.use_layer_norm));
    kv.insert(keys::TEXT_POST_NORM.into(), GeruKvValue::Bool(hp.post_norm));
    kv.insert(keys::TEXT_HAS_POSITION_EMBD.into(), GeruKvValue::Bool(hp.has_position_embd));
    kv.insert(
        keys::TEXT_ATTENTION_CAUSAL.into(),
        GeruKvValue::Bool(hp.default_causal_attention),
    );

    let tok_spec = match source_view.and_then(|v| TokenizerMetadataSpec::from_kv_map(v.kv()).ok()) {
        Some(spec) => spec,
        None => {
            let tok_model = model
                .metadata
                .get_str("tokenizer.ggml.model")
                .unwrap_or("gpt2")
                .to_string();
            let tok_pre = model
                .metadata
                .get_str("tokenizer.ggml.pre")
                .unwrap_or("default")
                .to_string();
            let merges = model
                .metadata
                .get_string_array("tokenizer.ggml.merges")
                .unwrap_or_default();
            let tok_types = match model.metadata.get("tokenizer.ggml.token_type") {
                Some(crate::gguf::GgufValue::Array(arr))
                    if arr.len() == tokenizer.id_to_token.len() =>
                {
                    arr.iter()
                        .map(|v| match v {
                            crate::gguf::GgufValue::I32(x) => *x,
                            crate::gguf::GgufValue::U32(x) => *x as i32,
                            _ => 1,
                        })
                        .collect()
                }
                _ => vec![1i32; tokenizer.id_to_token.len()],
            };
            let tok_scores = if tokenizer.spm_scores.len() == tokenizer.id_to_token.len() {
                tokenizer.spm_scores.clone()
            } else if let Some(s) = model
                .metadata
                .get_f32_array("tokenizer.ggml.scores")
                .filter(|s| s.len() == tokenizer.id_to_token.len())
            {
                s
            } else {
                vec![0.0f32; tokenizer.id_to_token.len()]
            };
            if let Some((idx, &bad)) = tok_scores.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(format!(
                    "[GERU-SECURITY] non-finite tokenizer.ggml.scores element at {} ({})",
                    idx, bad
                ));
            }
            TokenizerMetadataSpec {
                model: tok_model,
                pre_tokenizer: tok_pre,
                tokens: tokenizer.id_to_token.clone(),
                merges,
                scores: tok_scores,
                token_types: tok_types,
                bos_token_id: tokenizer.bos_token_id,
                eos_token_id: Some(tokenizer.eos_token_id),
                unk_token_id: tokenizer.unk_token_id,
                pad_token_id: tokenizer.pad_token_id,
                add_bos: tokenizer.add_bos_token,
                add_eos: tokenizer.add_eos_token,
            }
        }
    };
    for (k, v) in tok_spec.to_kv_entries() {
        kv.insert(k, v);
    }

    let total_vram: u64 = plan.layers.iter().map(|l| l.gpu_plan.byte_len).sum();
    let has_unified_row = plan.layers.iter().any(|l| {
        l.matrices
            .iter()
            .any(|m| m.target_encoding == StorageEncoding::UnifiedI8Row)
    });
    let has_unified_g128_aux = plan.layers.iter().any(|l| {
        l.matrices
            .iter()
            .any(|m| m.target_encoding == StorageEncoding::UnifiedI8RowG128Aux)
    });
    let all_row = !plan.layers.is_empty()
        && plan.layers.iter().all(|l| {
            l.matrices.iter().all(|m| {
                matches!(
                    m.target_encoding,
                    StorageEncoding::GpuTcI8Row
                        | StorageEncoding::UnifiedI8Row
                        | StorageEncoding::UnifiedI8RowG128Aux
                )
            })
        });
    let panel_encoding = if plan.unified_layout {
        let mut parts = Vec::new();
        if has_unified_row {
            parts.push("unified_i8_row");
        }
        if has_unified_g128_aux {
            parts.push("unified_i8_row_g128_aux");
        }
        if parts.is_empty() {
            "unified_i8_row".to_string()
        } else {
            parts.join("+")
        }
    } else if all_row {
        "gpu_tc_i8_row".to_string()
    } else {
        "gpu_tc_i8_group128".to_string()
    };
    let min_scale_align = if plan.unified_layout || all_row { 64 } else { 32 };
    for (k, v) in (GpuModalitySpec {
        min_payload_align: 4096,
        min_scale_align,
        layers_vram_bytes: total_vram,
        max_layer_vram_bytes: plan.max_layer_bytes,
        panel_encoding: panel_encoding.clone(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    plan.gpu_xform.write_kv_map(&mut kv);
    let smooth_wdown_active = plan.layers.iter().any(|l| l.smooth_wdown);
    let geru_layout = if plan.unified_layout {
        geru_format::LAYOUT_UNIFIED_FAST_ROW
    } else if smooth_wdown_active {
        geru_format::LAYOUT_GPU_FAST_ROW_SMOOTH
    } else if plan.fast_per_row {
        geru_format::LAYOUT_GPU_FAST_ROW
    } else {
        geru_format::LAYOUT_GROUP128_STRICT
    };
    kv.insert(
        keys::GERU_LAYOUT.into(),
        GeruKvValue::String(geru_layout.into()),
    );
    kv.insert(
        keys::GPU_FAST_PER_ROW.into(),
        GeruKvValue::Bool(plan.fast_per_row),
    );
    kv.insert(
        keys::GPU_SMOOTH_WDOWN.into(),
        GeruKvValue::Bool(smooth_wdown_active),
    );

    // Build canonical tensor plan list (`layer_index == -1` FIRST, then ascending `(modality, layer_index)`),
    // keeping zero-copy mmap borrows for large globals (`token_embd`, `position_embd`, `token_types`)
    // instead of buffering multi-hundred-MiB Vec<Vec<u8>> payloads in host RAM.
    let mut tensor_plans: Vec<GeruTensorPlan> = Vec::new();
    let mut global_sources: Vec<GlobalStreamSource<'a>> = Vec::new();

    if let Some(ref desc) = model.global_tensors.token_embd {
        let (enc, raw) = global_raw_mmap_slice(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "token_embd.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::TokenEmbd,
            layer_index: -1,
            encoding: enc,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::MmapRaw(raw));
    }
    if let Some(ref desc) = model.global_tensors.position_embd {
        let (enc, raw) = global_raw_mmap_slice(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "position_embd.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: enc,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::MmapRaw(raw));
    }
    if let Some(ref desc) = model.global_tensors.token_types {
        let (enc, raw) = global_raw_mmap_slice(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "token_types.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: enc,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::MmapRaw(raw));
    }
    if let Some(ref desc) = model.global_tensors.token_embd_norm {
        let raw = validate_1d_f32_desc(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "token_embd_norm.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::Mmap1d(
            raw,
            desc.ggml_type,
            hp.norm_plus_one,
        ));
    }
    if let Some(ref desc) = model.global_tensors.token_embd_norm_bias {
        let raw = validate_1d_f32_desc(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "token_embd_norm.bias".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::Mmap1d(raw, desc.ggml_type, false));
    }
    if model.global_tensors.output_norm.is_some() && !pinned_output_norm.is_empty() {
        tensor_plans.push(GeruTensorPlan {
            name: "output_norm.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::OutputNorm,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: vec![pinned_output_norm.len() as u64],
        });
        global_sources.push(GlobalStreamSource::F32Slice(pinned_output_norm));
    }
    if let Some(ref desc) = model.global_tensors.output_norm_bias {
        let raw = validate_1d_f32_desc(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "output_norm.bias".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::Mmap1d(raw, desc.ggml_type, false));
    }
    if let Some(ref desc) = model.global_tensors.output {
        let (enc, raw) = global_raw_mmap_slice(mmap, desc)?;
        tensor_plans.push(GeruTensorPlan {
            name: "output.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            encoding: enc,
            shape: desc.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::MmapRaw(raw));
    }

    // Store all 1D per-layer norms & biases before `layers_region` (`layer_index = -1`) so
    // `layers_region` holds strictly 2D DMA `GpuTcI8*` matrices.
    let fold_ffn_gamma = plan.gpu_xform.has_gamma_folded_role("ffn");
    let push_1d_f32 = |tensor_plans: &mut Vec<GeruTensorPlan>,
                       global_sources: &mut Vec<GlobalStreamSource<'a>>,
                       name: String,
                       role: TensorRole,
                       vals: &'a [f32]| {
        if vals.is_empty() {
            return;
        }
        tensor_plans.push(GeruTensorPlan {
            name,
            modality: ModalityDomain::SharedGlobal,
            role,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: vec![vals.len() as u64],
        });
        global_sources.push(GlobalStreamSource::F32Slice(vals));
    };
    let push_1d_desc = |tensor_plans: &mut Vec<GeruTensorPlan>,
                        global_sources: &mut Vec<GlobalStreamSource<'a>>,
                        name: String,
                        role: TensorRole,
                        opt: &Option<TensorDesc>|
     -> Result<(), String> {
        let Some(ref d) = opt else {
            return Ok(());
        };
        let raw = validate_1d_f32_desc(mmap, d)?;
        tensor_plans.push(GeruTensorPlan {
            name,
            modality: ModalityDomain::SharedGlobal,
            role,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: d.dims.clone(),
        });
        global_sources.push(GlobalStreamSource::Mmap1d(raw, d.ggml_type, false));
        Ok(())
    };
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let pn = pinned_norms
            .get(l_idx)
            .ok_or_else(|| format!("Missing pinned_norms for layer {}", l_idx))?;
        push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_norm.weight", l_idx), TensorRole::AttnNorm, &pn.attn_norm);
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_norm.bias", l_idx), TensorRole::Custom, &layer.attn_norm_bias)?;
        if let Some(ref qn) = pn.attn_q_norm {
            push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_q_norm.weight", l_idx), TensorRole::AttnQNorm, qn);
        }
        if let Some(ref kn) = pn.attn_k_norm {
            push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_k_norm.weight", l_idx), TensorRole::AttnKNorm, kn);
        }
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_q.bias", l_idx), TensorRole::AttnQBias, &layer.attn_q_bias)?;
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_k.bias", l_idx), TensorRole::AttnKBias, &layer.attn_k_bias)?;
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_v.bias", l_idx), TensorRole::AttnVBias, &layer.attn_v_bias)?;
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.attn_output.bias", l_idx), TensorRole::Custom, &layer.attn_output_bias)?;
        if !pn.attn_post_norm.is_empty() {
            push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.post_attention_norm.weight", l_idx), TensorRole::AttnPostNorm, &pn.attn_post_norm);
        }
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.post_attention_norm.bias", l_idx), TensorRole::Custom, &layer.attn_post_norm_bias)?;

        if fold_ffn_gamma {
            if !pn.ffn_norm.is_empty() {
                tensor_plans.push(GeruTensorPlan {
                    name: format!("blk.{}.ffn_norm.weight", l_idx),
                    modality: ModalityDomain::SharedGlobal,
                    role: TensorRole::FfnNorm,
                    layer_index: -1,
                    encoding: StorageEncoding::F32,
                    shape: vec![pn.ffn_norm.len() as u64],
                });
                global_sources.push(GlobalStreamSource::F32Ones(pn.ffn_norm.len()));
            }
        } else {
            push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.ffn_norm.weight", l_idx), TensorRole::FfnNorm, &pn.ffn_norm);
        }
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.ffn_norm.bias", l_idx), TensorRole::Custom, &layer.ffn_norm_bias)?;
        let canon_gate_bias = format!("blk.{}.ffn_gate.bias", l_idx);
        let gate_bias_desc = layer
            .other_tensors
            .values()
            .find(|d| {
                d.name.ends_with(".ffn_gate.bias")
                    || d.name.ends_with(".feed_forward.w1.bias")
                    || d.name.ends_with(".mlp.gate_proj.bias")
                    || d.name == canon_gate_bias
            })
            .or_else(|| model.global_tensors.other_tensors.get(&canon_gate_bias))
            .or_else(|| model.tensors_by_name.get(&canon_gate_bias))
            .cloned();
        push_1d_desc(
            &mut tensor_plans,
            &mut global_sources,
            canon_gate_bias,
            TensorRole::Custom,
            &gate_bias_desc,
        )?;
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.ffn_up.bias", l_idx), TensorRole::Custom, &layer.ffn_up_bias)?;
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.ffn_down.bias", l_idx), TensorRole::Custom, &layer.ffn_down_bias)?;
        if !pn.ffn_post_norm.is_empty() {
            push_1d_f32(&mut tensor_plans, &mut global_sources, format!("blk.{}.post_ffw_norm.weight", l_idx), TensorRole::FfnPostNorm, &pn.ffn_post_norm);
        }
        push_1d_desc(&mut tensor_plans, &mut global_sources, format!("blk.{}.post_ffw_norm.bias", l_idx), TensorRole::Custom, &layer.ffn_post_norm_bias)?;
    }

    for layer_plan in &plan.layers {
        let layer_idx = layer_plan.layer_idx as i32;
        for matrix in &layer_plan.matrices {
            let role = match matrix.role {
                GpuOnloadMatrixRole::AttnQ => TensorRole::AttnQ,
                GpuOnloadMatrixRole::AttnK => TensorRole::AttnK,
                GpuOnloadMatrixRole::AttnV => TensorRole::AttnV,
                GpuOnloadMatrixRole::AttnOut => TensorRole::AttnOut,
                GpuOnloadMatrixRole::FfnGate => TensorRole::FfnGate,
                GpuOnloadMatrixRole::FfnUp => TensorRole::FfnUp,
                GpuOnloadMatrixRole::FfnDown => TensorRole::FfnDown,
                GpuOnloadMatrixRole::FfnGateUpTwin => TensorRole::FfnGateUpTwin,
            };
            tensor_plans.push(GeruTensorPlan {
                name: matrix.canon_name.clone(),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: layer_idx,
                encoding: matrix.target_encoding,
                shape: vec![matrix.in_dim as u64, matrix.out_dim as u64],
            });
        }
    }

    if plan.unified_layout {
        let (u_layers_vram, u_max_vram) =
            geru_format::plan_layers_region_vram_stats(&tensor_plans, 4096)
                .map_err(|e| format!("Failed computing unified GPU layers VRAM stats: {}", e))?;
        for (k, v) in (GpuModalitySpec {
            min_payload_align: 4096,
            min_scale_align: 64,
            layers_vram_bytes: u_layers_vram,
            max_layer_vram_bytes: u_max_vram,
            panel_encoding,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
    }

    let mut flags = FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY;
    if has_mrl_dims {
        flags |= FLAG_MRL_SUPPORTED;
    }
    let mut writer = GeruStreamingWriter::begin(
        dest_path,
        flags,
        MODALITY_TEXT,
        explicit_manifest_sha256.unwrap_or([0u8; 32]),
        &kv,
        &tensor_plans,
    )
    .map_err(|e| format!("Standalone .geru begin failed: {}", e))?;

    let mut scratch_1d: Vec<u8> = Vec::new();
    for (plan_item, src) in tensor_plans[..global_sources.len()]
        .iter()
        .zip(global_sources)
    {
        let payload: &[u8] = match src {
            GlobalStreamSource::MmapRaw(raw) => raw,
            GlobalStreamSource::Mmap1d(raw, ty, add_one) => {
                extract_1d_f32_bytes_into(raw, ty, add_one, &mut scratch_1d);
                &scratch_1d
            }
            GlobalStreamSource::F32Slice(vals) => {
                scratch_1d.clear();
                scratch_1d.reserve(vals.len() * 4);
                for &x in vals {
                    scratch_1d.extend_from_slice(&x.to_le_bytes());
                }
                &scratch_1d
            }
            GlobalStreamSource::F32Ones(n) => {
                scratch_1d.clear();
                scratch_1d.reserve(n * 4);
                let one = 1.0f32.to_le_bytes();
                for _ in 0..n {
                    scratch_1d.extend_from_slice(&one);
                }
                &scratch_1d
            }
        };
        writer
            .write_next_tensor(&plan_item.name, payload)
            .map_err(|e| format!("Standalone .geru global tensor '{}' write failed: {}", plan_item.name, e))?;
    }
    drop(scratch_1d);

    let mut layer_buf = if plan.unified_layout {
        Vec::new()
    } else {
        vec![0u8; plan.max_layer_bytes as usize]
    };
    let mmap_data = mmap.data();
    for layer_plan in &plan.layers {
        if plan.unified_layout {
            for matrix in &layer_plan.matrices {
                let s1_start = matrix.src_abs_offset as usize;
                let s1_end = s1_start
                    .checked_add(matrix.src_byte_len)
                    .ok_or_else(|| format!("Layer {} '{}' offset overflow", layer_plan.layer_idx, matrix.canon_name))?;
                let s1 = mmap_data.get(s1_start..s1_end).ok_or_else(|| {
                    format!(
                        "Layer {} tensor '{}' out of mmap bounds ({}..{} vs {})",
                        layer_plan.layer_idx, matrix.canon_name, s1_start, s1_end, mmap_data.len()
                    )
                })?;
                let xform = GpuWeightTransform {
                    gamma: None,
                    hadamard_128: matrix.use_hadamard_128,
                    hadamard_2pass: matrix.use_hadamard_2pass,
                };
                let out_len = match matrix.target_encoding {
                    StorageEncoding::UnifiedI8RowG128Aux => {
                        let payload_len = crate::requant::unified_i8_row_g128_aux_payload_len_checked(
                            matrix.in_dim, matrix.out_dim,
                        )
                        .ok_or_else(|| format!("UnifiedI8RowG128Aux overflow on '{}'", matrix.canon_name))?;
                        layer_buf.resize(payload_len, 0);
                        crate::requant::requant_slice_to_unified_i8_row_g128_aux_into(
                            s1,
                            matrix.src_kind,
                            matrix.in_dim,
                            matrix.out_dim,
                            num_threads,
                            xform,
                            &mut layer_buf[..payload_len],
                        )
                        .map_err(|e| e.to_string())?;
                        payload_len
                    }
                    StorageEncoding::UnifiedI8Row => {
                        let payload_len =
                            crate::requant::unified_i8_row_payload_len_checked(matrix.in_dim, matrix.out_dim)
                                .ok_or_else(|| format!("UnifiedI8Row overflow on '{}'", matrix.canon_name))?;
                        layer_buf.resize(payload_len, 0);
                        crate::requant::requant_slice_to_unified_i8_row_into(
                            s1,
                            matrix.src_kind,
                            matrix.in_dim,
                            matrix.out_dim,
                            num_threads,
                            xform,
                            &mut layer_buf[..payload_len],
                        )
                        .map_err(|e| e.to_string())?;
                        payload_len
                    }
                    other => {
                        return Err(format!(
                            "Unsupported unified target encoding {:?} on '{}'",
                            other, matrix.canon_name
                        ));
                    }
                };
                writer
                    .write_next_tensor(&matrix.canon_name, &layer_buf[..out_len])
                    .map_err(|err| format!("Unified .geru layer {} write failed: {}", layer_plan.layer_idx, err))?;
            }
        } else {
            let ffn_g = pinned_norms
                .get(layer_plan.layer_idx)
                .map(|p| p.ffn_norm.as_slice());
            repack_layer_into_slice(layer_plan, mmap, ffn_g, num_threads, &mut layer_buf)?;
            for matrix in &layer_plan.matrices {
                let start = matrix.rel_offset_in_layer as usize;
                let end = start + matrix.dst_byte_len;
                writer
                    .write_next_tensor(&matrix.canon_name, &layer_buf[start..end])
                    .map_err(|err| format!("Standalone .geru layer {} write failed: {}", layer_plan.layer_idx, err))?;
            }
        }
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for matrix in &layer_plan.matrices {
            if matrix.src_byte_len > 0 {
                min_start = min_start.min(matrix.src_abs_offset);
                max_end = max_end.max(matrix.src_abs_offset.saturating_add(matrix.src_byte_len as u64));
            }
            if matrix.src2_byte_len > 0 {
                min_start = min_start.min(matrix.src2_abs_offset);
                max_end =
                    max_end.max(matrix.src2_abs_offset.saturating_add(matrix.src2_byte_len as u64));
            }
        }
        if min_start < max_end {
            mmap.trim_mapped_file_span(min_start as usize, (max_end - min_start) as usize);
        }
    }

    writer
        .finish_with_overwrite(overwrite)
        .map_err(|e| format!("Standalone .geru finish failed: {}", e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use geru_format::metadata::{GeneralMetadataSpec, TextModalitySpec, TokenizerMetadataSpec};
    use geru_format::{FLAG_LAYER_GROUPED_4K, FLAG_MRL_SUPPORTED, FLAG_TEXT_BACKBONE};

    #[test]
    fn plan_onload_gpu_repack_does_not_double_apply_hadamard() {
        let dir = std::env::temp_dir().join(format!("geru_repack_no_double_h_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("already_hadamard.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "test-h128".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        let xform = GpuTransformSpec {
            gamma_folded: false,
            gamma_folded_roles: String::new(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: String::new(),
        };
        xform.write_kv_map(&mut kv);

        // Construct an orthogonal already-rotated weight matrix with an extreme spike in col 0
        // (so H_128(w_rot) != w_rot by a large margin).
        let mut w_rot_f32 = vec![0.0f32; d * d];
        for r in 0..d {
            w_rot_f32[r * d] = if r % 2 == 0 { 1.0 } else { -1.0 };
            w_rot_f32[r * d + 1] = 0.25;
        }
        let w_rot_f16: Vec<u8> = w_rot_f32
            .iter()
            .flat_map(|&v| crate::quant::f32_to_f16(v).to_le_bytes())
            .collect();
        let norm_ones: Vec<u8> = vec![1.0f32; d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_MRL_SUPPORTED | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_rot_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();

        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();
        assert!(plan.needs_repack);
        assert_eq!(plan.gpu_xform.hadamard_block, xform.hadamard_block);
        assert_eq!(plan.gpu_xform.hadamard_roles, xform.hadamard_roles);
        assert!(!plan.gpu_xform.has_gamma_folded_role("ffn"));
        for matrix in &plan.layers[0].matrices {
            assert!(
                !matrix.use_hadamard_128,
                "already-Hadamard tensor '{}' must NOT apply H_128 again",
                matrix.canon_name
            );
        }

        let mut layer_buf = vec![0u8; plan.max_layer_bytes as usize];
        repack_layer_into_slice(&plan.layers[0], &mmap, Some(&vec![1.0f32; d]), 1, &mut layer_buf)
            .unwrap();
        let q_mat = &plan.layers[0].matrices[0];
        let st = &layer_buf[q_mat.rel_offset_in_layer as usize
            ..q_mat.rel_offset_in_layer as usize + q_mat.dst_byte_len];
        // Decode row 0 from GpuTcI8Group128 super-tile (`128/16 = 8` tiles, 2080 B each).
        let scale0 = f16_to_f32(u16::from_le_bytes([st[0], st[1]]));
        let c0 = (st[32] as i8 as f32) * scale0;
        let c1 = (st[33] as i8 as f32) * scale0;
        let c2 = (st[34] as i8 as f32) * scale0;
        assert!(
            (c0 - 1.0).abs() < 0.02 && (c1 - 0.25).abs() < 0.02 && c2.abs() < 0.02,
            "repacked tensor was un-rotated! got c0={} c1={} c2={}",
            c0,
            c1,
            c2
        );

        let tokenizer = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let pinned_norms = vec![PinnedLayerNorms {
            attn_norm: vec![1.0f32; d],
            attn_norm_bias: None,
            ffn_norm: vec![1.0f32; d],
            ffn_norm_bias: None,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            attn_output_bias: None,
            ffn_up_bias: None,
            ffn_down_bias: None,
            attn_post_norm: Vec::new(),
            attn_post_norm_bias: None,
            ffn_post_norm: Vec::new(),
            ffn_post_norm_bias: None,
        }];
        let pinned_output_norm = vec![1.0f32; d];
        let out_path = dir.join("standalone_repacked.geru");
        write_gguf_geru_atomic_impl(
            &src_path,
            &out_path,
            &model,
            &tokenizer,
            &mmap,
            &pinned_norms,
            &pinned_output_norm,
            &plan,
            1,
            Some(&view),
            Some([0x11u8; 32]),
            true,
            None,
        )
        .unwrap();
        let of = crate::fs_util::exclusive_read_open(&out_path).unwrap();
        let ommap = MemoryMappedModel::from_file(&of).unwrap();
        let oview = GeruContainerView::parse_and_validate(ommap.data()).unwrap();
        assert_eq!(
            oview.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_format::LAYOUT_GROUP128_STRICT)
        );

        drop(ommap);
        drop(of);
        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn test_fwht_128_inplace(x: &mut [f32]) {
        debug_assert_eq!(x.len(), 128);
        let mut step = 1usize;
        while step < 128 {
            for base in (0..128).step_by(step * 2) {
                for j in 0..step {
                    let a = x[base + j];
                    let b = x[base + j + step];
                    x[base + j] = a + b;
                    x[base + j + step] = a - b;
                }
            }
            step *= 2;
        }
        let inv = 1.0f32 / (128.0f32).sqrt();
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    #[test]
    fn repack_already_hadamard_with_non_unit_gamma_preserves_matmul_equivalence() {
        let dir = std::env::temp_dir().join(format!("geru_repack_nonunit_gamma_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("hadamard_nonunit_gamma.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "test-h128-nonunit-gamma".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        let xform = GpuTransformSpec {
            gamma_folded: false,
            gamma_folded_roles: String::new(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: String::new(),
        };
        xform.write_kv_map(&mut kv);

        // Non-unit FFN RMSNorm gamma varying strongly across elements.
        let gamma_ffn: Vec<f32> = (0..d)
            .map(|j| 0.25 + 3.75 * ((j % 5) as f32) / 4.0)
            .collect();
        // Original unrotated gate weight matrix W and already-Hadamard container matrix W_rot = W * H_128.
        let mut w_orig = vec![0.0f32; d * d];
        for r in 0..d {
            for c in 0..d {
                w_orig[r * d + c] = (((r * 17 + c * 31 + 5) % 23) as f32 - 11.0) * 0.08;
            }
        }
        let mut w_rot = w_orig.clone();
        for r in 0..d {
            test_fwht_128_inplace(&mut w_rot[r * d..(r + 1) * d]);
        }
        let w_rot_f16: Vec<u8> = w_rot
            .iter()
            .flat_map(|&v| crate::quant::f32_to_f16(v).to_le_bytes())
            .collect();
        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let norm_gamma: Vec<u8> = gamma_ffn.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_MRL_SUPPORTED | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_gamma).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_rot_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();

        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();
        assert!(!plan.gpu_xform.gamma_folded);
        assert!(!plan.gpu_xform.has_gamma_folded_role("ffn"));
        for matrix in &plan.layers[0].matrices {
            assert!(
                !matrix.fold_ffn_gamma,
                "must NOT fold gamma on already-Hadamard '{}'",
                matrix.canon_name
            );
            assert!(
                !matrix.use_hadamard_128,
                "must NOT re-apply H_128 on '{}'",
                matrix.canon_name
            );
        }

        let mut layer_buf = vec![0u8; plan.max_layer_bytes as usize];
        repack_layer_into_slice(&plan.layers[0], &mmap, Some(&gamma_ffn), 1, &mut layer_buf)
            .unwrap();

        let twin_mat = plan.layers[0]
            .matrices
            .iter()
            .find(|m| m.role == GpuOnloadMatrixRole::FfnGateUpTwin)
            .expect("FfnGateUpTwin matrix");
        let twin_bytes = &layer_buf[twin_mat.rel_offset_in_layer as usize
            ..twin_mat.rel_offset_in_layer as usize + twin_mat.dst_byte_len];

        // Activation vector x; runtime applies online gamma BEFORE H_128 because gamma_folded_roles != "ffn".
        let x: Vec<f32> = (0..d).map(|j| (((j * 13 + 3) % 19) as f32 - 9.0) * 0.25).collect();
        let x_gamma: Vec<f32> = x.iter().zip(gamma_ffn.iter()).map(|(a, g)| a * g).collect();
        let mut x_gamma_h = x_gamma.clone();
        test_fwht_128_inplace(&mut x_gamma_h);

        let mut got_vec = vec![0.0f32; d];
        let mut ref_vec = vec![0.0f32; d];
        for strip in 0..(d / 16) {
            // Twin interleaves 2080B gate tile followed by 2080B up tile per 16-row strip.
            let gate_tile = &twin_bytes[strip * 4160..strip * 4160 + 2080];
            for local_r in 0..16 {
                let r = strip * 16 + local_r;
                let scale = f16_to_f32(u16::from_le_bytes([
                    gate_tile[local_r * 2],
                    gate_tile[local_r * 2 + 1],
                ]));
                let mut got = 0.0f32;
                let mut ref_y = 0.0f32;
                for c in 0..d {
                    let sub = c / 32;
                    let elem = c % 32;
                    let off = 32 + sub * 512 + local_r * 32 + elem;
                    let w_rep = (gate_tile[off] as i8 as f32) * scale;
                    got += w_rep * x_gamma_h[c];
                    ref_y += w_orig[r * d + c] * x_gamma[c];
                }
                got_vec[r] = got;
                ref_vec[r] = ref_y;
            }
        }
        let dot: f64 = got_vec.iter().zip(ref_vec.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let ng: f64 = got_vec.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nr: f64 = ref_vec.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (ng * nr);
        let max_err = got_vec.iter().zip(ref_vec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            cos > 0.9999 && max_err < 1.0,
            "repacked already-Hadamard + non-unit gamma matmul diverged: cos={} max_err={}",
            cos,
            max_err
        );

        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_onload_handles_existing_gate_up_twin_and_preserves_reranker_metadata() {
        let dir = std::env::temp_dir().join(format!("geru_repack_twin_meta_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("twin_reranker.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "test-rerank-twin".into(),
            task: "reranker".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "none".into(),
            mrl_dims: vec![64, 128],
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let gate_bias: Vec<u8> = vec![0.125f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w_sq_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.5); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w_twin_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * 2 * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "output.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::Custom,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.bias".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::Custom,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGateUpTwin,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, (2 * d) as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_MRL_SUPPORTED | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("output.weight", &tok_embd).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_gate.bias", &gate_bias).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
        ] {
            sw.write_next_tensor(name, &w_sq_f16).unwrap();
        }
        sw.write_next_tensor("blk.0.ffn_gate_up.weight", &w_twin_f16)
            .unwrap();
        sw.write_next_tensor("blk.0.ffn_down.weight", &w_sq_f16).unwrap();
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        assert!(model.layers[0].ffn_gate.is_none());
        assert!(model.layers[0].ffn_up.is_none());

        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();
        assert!(plan.needs_repack);
        assert!(plan.layers[0].gpu_plan.gate_up_twin.is_some());

        let tokenizer = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let pinned_norms = vec![PinnedLayerNorms {
            attn_norm: vec![1.0f32; d],
            attn_norm_bias: None,
            ffn_norm: vec![1.0f32; d],
            ffn_norm_bias: None,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            attn_output_bias: None,
            ffn_up_bias: None,
            ffn_down_bias: None,
            attn_post_norm: Vec::new(),
            attn_post_norm_bias: None,
            ffn_post_norm: Vec::new(),
            ffn_post_norm_bias: None,
        }];
        let pinned_output_norm = vec![1.0f32; d];
        let out_path = dir.join("standalone_reranker.geru");
        write_gguf_geru_atomic_impl(
            &src_path,
            &out_path,
            &model,
            &tokenizer,
            &mmap,
            &pinned_norms,
            &pinned_output_norm,
            &plan,
            1,
            Some(&view),
            Some([0x22u8; 32]),
            true,
            None,
        )
        .unwrap();

        let sf = crate::fs_util::exclusive_read_open(&out_path).unwrap();
        let smmap = MemoryMappedModel::from_file(&sf).unwrap();
        let sview = GeruContainerView::parse_and_validate(smmap.data()).unwrap();
        let skv = sview.kv();
        assert_eq!(
            skv.get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_format::LAYOUT_GROUP128_STRICT)
        );
        assert_eq!(
            skv.get(keys::GENERAL_TASK).and_then(GeruKvValue::as_str),
            Some("reranker")
        );
        assert_eq!(
            skv.get(keys::TEXT_MRL_DIMS).and_then(GeruKvValue::as_u32_slice),
            Some(&[64u32, 128u32][..])
        );
        let smodel = GgufModel::from_geru_view(&sview).unwrap();
        assert!(smodel.global_tensors.output.is_some());
        assert!(smodel.tensors_by_name.contains_key("blk.0.ffn_gate.bias"));

        drop(smmap);
        drop(sf);
        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn gpt2_test_byte_vocab_256() -> Vec<String> {
        let mut bs: Vec<u8> = (b'!'..=b'~').collect();
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut map = vec![String::new(); 256];
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            map[b as usize] = char::from_u32(c).unwrap().to_string();
        }
        map
    }

    #[test]
    fn sidecar_preserves_standalone_geru_bpe_merges_and_tokenizer_metadata() {
        let dir = std::env::temp_dir().join(format!("geru_repack_bpe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("standalone_bpe.geru");

        let d = 128usize;
        let mut tokens = gpt2_test_byte_vocab_256();
        let extra = ["He", "ll", "llo", "Hello", "\u{0120}w", "\u{0120}wo", "\u{0120}wor", "\u{0120}worl", "\u{0120}world", "<|endoftext|>"];
        for s in extra {
            tokens.push(s.to_string());
        }
        let vocab = tokens.len();
        let merges = vec![
            "H e".to_string(),
            "l l".to_string(),
            "ll o".to_string(),
            "He llo".to_string(),
            "\u{0120} w".to_string(),
            "\u{0120}w o".to_string(),
            "\u{0120}wo r".to_string(),
            "\u{0120}wor l".to_string(),
            "\u{0120}worl d".to_string(),
        ];
        let mut token_types = vec![1i32; vocab];
        token_types[vocab - 1] = 3;
        let scores: Vec<f32> = (0..vocab).map(|i| -(i as f32) * 0.25).collect();

        let tok_spec = TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "qwen2".into(),
            tokens: tokens.clone(),
            merges: merges.clone(),
            scores: scores.clone(),
            token_types: token_types.clone(),
            bos_token_id: Some((vocab - 1) as u32),
            eos_token_id: Some((vocab - 1) as u32),
            unk_token_id: Some(0),
            pad_token_id: Some((vocab - 1) as u32),
            add_bos: false,
            add_eos: true,
        };

        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "synthetic-bpe-test".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in tok_spec.to_kv_entries() {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_MRL_SUPPORTED | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        let src_tok = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let expected_ids = src_tok.encode("Hello world", true);
        assert_eq!(expected_ids.len(), 3, "BPE merges should produce [Hello, Ġworld, eos]");

        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();
        let pinned_norms = vec![PinnedLayerNorms {
            attn_norm: vec![1.0f32; d],
            attn_norm_bias: None,
            ffn_norm: vec![1.0f32; d],
            ffn_norm_bias: None,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            attn_output_bias: None,
            ffn_up_bias: None,
            ffn_down_bias: None,
            attn_post_norm: Vec::new(),
            attn_post_norm_bias: None,
            ffn_post_norm: Vec::new(),
            ffn_post_norm_bias: None,
        }];
        let pinned_output_norm = vec![1.0f32; d];
        let out_path = dir.join("bpe_standalone.geru");
        write_gguf_geru_atomic_impl(
            &src_path,
            &out_path,
            &model,
            &src_tok,
            &mmap,
            &pinned_norms,
            &pinned_output_norm,
            &plan,
            1,
            Some(&view),
            Some([0x33u8; 32]),
            true,
            None,
        )
        .unwrap();

        let sf = crate::fs_util::exclusive_read_open(&out_path).unwrap();
        let smmap = MemoryMappedModel::from_file(&sf).unwrap();
        let sview = GeruContainerView::parse_and_validate(smmap.data()).unwrap();
        let sidecar_tok_spec = TokenizerMetadataSpec::from_kv_map(sview.kv()).unwrap();
        assert_eq!(sidecar_tok_spec.model, tok_spec.model);
        assert_eq!(sidecar_tok_spec.pre_tokenizer, tok_spec.pre_tokenizer);
        assert_eq!(sidecar_tok_spec.merges, tok_spec.merges);
        assert_eq!(sidecar_tok_spec.token_types, tok_spec.token_types);
        assert_eq!(sidecar_tok_spec.scores, tok_spec.scores);
        assert_eq!(sidecar_tok_spec.add_eos, tok_spec.add_eos);
        let sidecar_tok =
            GgufTokenizer::from_geru_metadata(&sidecar_tok_spec, &model.hyperparams.architecture).unwrap();
        assert_eq!(sidecar_tok.encode("Hello world", true), expected_ids);

        drop(smmap);
        drop(sf);
        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_gemma_norm_plus_one_does_not_double_shift() {
        let dir = std::env::temp_dir().join(format!("geru_repack_gemma_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("gemma_norm_plus_one.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "gemma2".into(),
            name: "gemma-norm-test".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "mean".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: true,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        kv.insert(keys::TEXT_USE_LAYER_NORM.into(), GeruKvValue::Bool(false));
        kv.insert(keys::TEXT_POST_NORM.into(), GeruKvValue::Bool(false));
        kv.insert(
            keys::GERU_LAYOUT.into(),
            GeruKvValue::String(geru_format::LAYOUT_GROUP128_STRICT.into()),
        );
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let raw_attn: Vec<f32> = (0..d).map(|i| 0.1 + 0.002 * (i as f32)).collect();
        let raw_ffn: Vec<f32> = (0..d).map(|i| -0.2 + 0.003 * (i as f32)).collect();
        let raw_out: Vec<f32> = (0..d).map(|i| 0.35 - 0.001 * (i as f32)).collect();
        let raw_embd_norm: Vec<f32> = (0..d).map(|i| 0.4 + 0.0025 * (i as f32)).collect();
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let tok_embd: Vec<u8> = (0..vocab * d)
            .map(|i| crate::quant::f32_to_bf16((((i * 7) % 19) as f32 - 9.0) * 0.05))
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let w_f16: Vec<u8> = (0..d * d)
            .map(|i| crate::quant::f32_to_f16((((i * 13) % 23) as f32 - 11.0) * 0.02))
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "token_embd_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::Custom,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_MRL_SUPPORTED | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("token_embd_norm.weight", &to_f32_bytes(&raw_embd_norm))
            .unwrap();
        sw.write_next_tensor("output_norm.weight", &to_f32_bytes(&raw_out)).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &to_f32_bytes(&raw_attn))
            .unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &to_f32_bytes(&raw_ffn))
            .unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        assert!(model.hyperparams.norm_plus_one);
        let tok = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let (pinned_norms, pinned_output_norm, _) =
            crate::engine::extract_all_pinned_norms_and_encoder_globals(
                &model,
                mmap.data(),
                d,
                d,
                d,
                d,
                d,
                true,
            )
            .unwrap();
        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();
        let out_path = dir.join("gemma_standalone.geru");
        write_gguf_geru_atomic_impl(
            &src_path,
            &out_path,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_output_norm,
            &plan,
            1,
            Some(&view),
            Some([0x44u8; 32]),
            true,
            None,
        )
        .unwrap();

        let sf = crate::fs_util::exclusive_read_open(&out_path).unwrap();
        let smmap = MemoryMappedModel::from_file(&sf).unwrap();
        let sview = GeruContainerView::parse_and_validate(smmap.data()).unwrap();
        let stext = TextModalitySpec::from_kv_map(sview.kv()).unwrap();
        assert!(
            !stext.norm_plus_one,
            "sidecar stores pre-shifted norms so norm_plus_one must be false"
        );
        let smodel = GgufModel::from_geru_view(&sview).unwrap();
        let (spinned, sout, _) = crate::engine::extract_all_pinned_norms_and_encoder_globals(
            &smodel,
            smmap.data(),
            d,
            d,
            d,
            d,
            d,
            true,
        )
        .unwrap();

        for i in 0..d {
            assert!((spinned[0].attn_norm[i] - (raw_attn[i] + 1.0)).abs() < 1e-6);
            assert!((spinned[0].ffn_norm[i] - (raw_ffn[i] + 1.0)).abs() < 1e-6);
            assert!((sout[i] - (raw_out[i] + 1.0)).abs() < 1e-6);
        }
        let emb_norm_desc = smodel.global_tensors.token_embd_norm.as_ref().unwrap();
        let emb_norm_got = crate::engine::extract_gamma_from_bytes(
            smmap.data(),
            &Some(emb_norm_desc.clone()),
            d,
            smodel.hyperparams.norm_plus_one,
        );
        for i in 0..d {
            assert!((emb_norm_got[i] - (raw_embd_norm[i] + 1.0)).abs() < 1e-6);
        }

        drop(smmap);
        drop(sf);
        drop(mmap);
        drop(f);

        let mut eng_src = crate::engine::GeruEngine::open(
            &src_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cpu,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut eng_sc = crate::engine::GeruEngine::open(
            &out_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cpu,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let toks = [2u32, 5, 7, 3];
        let (e_src, _) = eng_src.embed_tokens(&toks, false).unwrap();
        let (e_sc, _) = eng_sc.embed_tokens(&toks, false).unwrap();
        let cos = crate::embedding::cosine_similarity_f32(&e_src.fp32, &e_sc.fp32);
        assert!(cos >= 0.999, "Gemma sidecar vs source cos={}", cos);

        drop(eng_sc);
        drop(eng_src);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_per_row_disabled_with_unaligned_in_dim_96_matches_own_sidecar() {
        let dir = std::env::temp_dir().join(format!("geru_repack_unaligned_96_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("unaligned_96.geru");

        let d = 96usize;
        let head_dim = 48usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "unaligned-96".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 2,
            kv_head_count: 2,
            head_dim: head_dim as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];
        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        let tok = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let plan_def = plan_onload_gpu_repack_with_options(&model, Some(&view), false).unwrap();
        assert!(!plan_def.fast_per_row);
        assert!(plan_def.layers[0]
            .matrices
            .iter()
            .all(|m| m.target_encoding == StorageEncoding::GpuTcI8Row));

        let pinned_norms = vec![PinnedLayerNorms {
            attn_norm: vec![1.0f32; d],
            attn_norm_bias: None,
            ffn_norm: vec![1.0f32; d],
            ffn_norm_bias: None,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            attn_output_bias: None,
            ffn_up_bias: None,
            ffn_down_bias: None,
            attn_post_norm: Vec::new(),
            attn_post_norm_bias: None,
            ffn_post_norm: Vec::new(),
            ffn_post_norm_bias: None,
        }];
        let out_def = dir.join("unaligned_def_standalone.geru");
        write_gguf_geru_atomic_impl(
            &src_path,
            &out_def,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &vec![1.0f32; d],
            &plan_def,
            1,
            Some(&view),
            Some([0x55u8; 32]),
            true,
            None,
        )
        .unwrap();

        let of = crate::fs_util::exclusive_read_open(&out_def).unwrap();
        let ommap = MemoryMappedModel::from_file(&of).unwrap();
        let oview = GeruContainerView::parse_and_validate(ommap.data()).unwrap();
        assert_eq!(
            oview.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_format::LAYOUT_GROUP128_STRICT)
        );
        assert_eq!(
            oview.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(false))
        );
        drop(ommap);
        drop(of);

        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_copy_raw_container_disables_global_hadamard_and_gamma_fold_for_partial_role() {
        let dir = std::env::temp_dir().join(format!("geru_repack_mixed_copy_raw_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("mixed_copy_raw.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "mixed-copy-raw".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 2,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let g128_len = gpu_tc_i8_group128_payload_len_checked(d, d).unwrap();
        let mut w_g128 = vec![0u8; g128_len];
        requant_slice_to_gpu_tc_i8_group128_into(
            &w_f16,
            GpuRepackSrcKind::F16,
            d,
            d,
            1,
            GpuWeightTransform::default(),
            &mut w_g128,
        )
        .unwrap();
        let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d, d).unwrap();
        let mut w_twin = vec![0u8; twin_len];
        requant_slices_to_gpu_tc_i8_group128_twin_into(
            &w_f16,
            GpuRepackSrcKind::F16,
            &w_f16,
            GpuRepackSrcKind::F16,
            d,
            d,
            1,
            GpuWeightTransform::default(),
            &mut w_twin,
        )
        .unwrap();

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            // Layer 0: attn_q + ffn_gate_up already packed (copy_raw); attn_k/v/o + ffn_down are F16
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::GpuTcI8Group128,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGateUpTwin,
                layer_index: 0,
                encoding: StorageEncoding::GpuTcI8Group128,
                shape: vec![d as u64, (2 * d) as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            // Layer 1: all F16 (repacked)
            GeruTensorPlan {
                name: "blk.1.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.1.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 1,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.1.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.1.ffn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_q.weight", &w_g128).unwrap();
        sw.write_next_tensor("blk.0.attn_k.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.attn_v.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.attn_output.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.ffn_gate_up.weight", &w_twin).unwrap();
        sw.write_next_tensor("blk.0.ffn_down.weight", &w_f16).unwrap();
        for name in [
            "blk.1.attn_q.weight",
            "blk.1.attn_k.weight",
            "blk.1.attn_v.weight",
            "blk.1.attn_output.weight",
            "blk.1.ffn_gate.weight",
            "blk.1.ffn_up.weight",
            "blk.1.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        let plan = plan_onload_gpu_repack(&model, Some(&view)).unwrap();

        assert!(
            !plan.gpu_xform.has_hadamard_role("qkv"),
            "partially copy_raw qkv must NOT claim global H_128"
        );
        assert!(
            !plan.gpu_xform.has_hadamard_role("gate_up"),
            "partially copy_raw gate_up must NOT claim global H_128"
        );
        assert!(
            !plan.gpu_xform.has_gamma_folded_role("ffn"),
            "partially copy_raw gate_up must NOT claim global gamma_folded"
        );
        assert!(plan.gpu_xform.has_hadamard_role("wo"));
        assert!(plan.gpu_xform.has_hadamard_role("wdown"));

        for m in &plan.layers[1].matrices {
            match m.role {
                GpuOnloadMatrixRole::AttnQ
                | GpuOnloadMatrixRole::AttnK
                | GpuOnloadMatrixRole::AttnV => {
                    assert!(!m.use_hadamard_128, "{} must stay unrotated", m.canon_name);
                }
                GpuOnloadMatrixRole::FfnGateUpTwin => {
                    assert!(!m.use_hadamard_128);
                    assert!(!m.fold_ffn_gamma);
                }
                GpuOnloadMatrixRole::AttnOut | GpuOnloadMatrixRole::FfnDown => {
                    assert!(m.use_hadamard_128);
                }
                _ => {}
            }
        }

        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_onload_repack_rejects_tetrad_twin_split() {
        let dir = std::env::temp_dir().join(format!("geru_repack_twin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("tetrad_twin.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "tetrad-twin-test".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let twin_rowq8_len = crate::requant::rowq8_payload_len_checked(d, 2 * d).unwrap();
        let w_rowq8 = vec![0u8; twin_rowq8_len];

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGateUpTwin,
                layer_index: 0,
                encoding: StorageEncoding::Rowq8TetradU8F32,
                shape: vec![d as u64, (2 * d) as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];

        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_q.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.attn_k.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.attn_v.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.attn_output.weight", &w_f16).unwrap();
        sw.write_next_tensor("blk.0.ffn_gate_up.weight", &w_rowq8).unwrap();
        sw.write_next_tensor("blk.0.ffn_down.weight", &w_f16).unwrap();
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        let err = plan_onload_gpu_repack(&model, Some(&view)).unwrap_err();
        assert!(
            err.contains("cannot be split by byte_len / 2"),
            "unexpected error for tetrad ffn_gate_up: {err}"
        );

        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_per_row_opt_in_smoothquant_wdown_and_sidecar_isolation_rejects_legacy_cache() {
        let dir = std::env::temp_dir().join(format!("geru_repack_smooth_iso_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("model.geru");

        let d = 128usize;
        let vocab = 16usize;
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "smooth-wdown-iso".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: d as u32,
            layer_count: 1,
            head_count: 1,
            kv_head_count: 1,
            head_dim: d as u32,
            ffn_size: d as u32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: (0..vocab).map(|i| format!("t{}", i)).collect(),
            merges: Vec::new(),
            scores: vec![0.0; vocab],
            token_types: vec![1; vocab],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }

        let norm_ones: Vec<u8> = vec![1.0f32; d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_embd: Vec<u8> = vec![0u16; vocab * d].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_f16: Vec<u8> = vec![crate::quant::f32_to_f16(0.25); d * d]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d as u64, vocab as u64],
            },
            GeruTensorPlan {
                name: "output_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_norm.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::FfnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_k.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnK,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_v.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnV,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_output.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnOut,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnUp,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::F16,
                shape: vec![d as u64, d as u64],
            },
        ];
        let mut sw = GeruStreamingWriter::begin(
            &src_path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &tok_embd).unwrap();
        sw.write_next_tensor("output_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &norm_ones).unwrap();
        sw.write_next_tensor("blk.0.ffn_norm.weight", &norm_ones).unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            sw.write_next_tensor(name, &w_f16).unwrap();
        }
        sw.finish().unwrap();

        let f = crate::fs_util::exclusive_read_open(&src_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        let model = GgufModel::from_geru_view(&view).unwrap();
        let tok = GgufTokenizer::from_geru_metadata(
            &TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(),
            &model.hyperparams.architecture,
        )
        .unwrap();
        let pinned_norms = vec![PinnedLayerNorms {
            attn_norm: vec![1.0f32; d],
            attn_norm_bias: None,
            ffn_norm: vec![1.0f32; d],
            ffn_norm_bias: None,
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            attn_output_bias: None,
            ffn_up_bias: None,
            ffn_down_bias: None,
            attn_post_norm: Vec::new(),
            attn_post_norm_bias: None,
            ffn_post_norm: Vec::new(),
            ffn_post_norm_bias: None,
        }];
        let out_norm = vec![1.0f32; d];

        // 1. Default fast_per_row (smooth_wdown == false): GpuTcI8Row W_down + smooth_wdown == false.
        let plan_no_smooth = plan_onload_gpu_repack_with_options(&model, Some(&view), true).unwrap();
        assert!(plan_no_smooth.fast_per_row);
        assert!(!plan_no_smooth.smooth_wdown);
        assert!(!plan_no_smooth.layers[0].smooth_wdown);
        assert_eq!(plan_no_smooth.layers[0].gpu_plan.down.kind, GpuWeightKind::GpuTcI8Row);
        assert_eq!(plan_no_smooth.layers[0].gpu_plan.gate.kind, GpuWeightKind::GpuTcI8Row);
        assert_eq!(plan_no_smooth.layers[0].gpu_plan.up.kind, GpuWeightKind::GpuTcI8Row);

        // 2. Opt-in SmoothQuant W_down: GpuTcI8Row W_down + smooth_wdown == true.
        let plan_smooth =
            plan_onload_gpu_repack_with_options_ex(&model, Some(&view), true, true, true).unwrap();
        assert!(plan_smooth.fast_per_row);
        assert!(plan_smooth.smooth_wdown);
        assert!(plan_smooth.layers[0].smooth_wdown);
        assert_eq!(plan_smooth.layers[0].gpu_plan.down.kind, GpuWeightKind::GpuTcI8Row);

        // 3. Standalone .geru metadata layout tags across gpu_fast_row, gpu_fast_row_smooth, and unified_fast_row.
        let st_fr = dir.join("model_fr.geru");
        let st_smooth = dir.join("model_smooth.geru");
        let st_uni = dir.join("model_unified.geru");
        let plan_uni = plan_onload_unified_pack_with_options(&model, true).unwrap();

        write_gguf_geru_atomic_impl(
            &src_path,
            &st_fr,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &out_norm,
            &plan_no_smooth,
            1,
            Some(&view),
            Some([0x66u8; 32]),
            true,
            None,
        )
        .unwrap();
        write_gguf_geru_atomic_impl(
            &src_path,
            &st_smooth,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &out_norm,
            &plan_smooth,
            1,
            Some(&view),
            Some([0x77u8; 32]),
            true,
            None,
        )
        .unwrap();
        write_gguf_geru_atomic_impl(
            &src_path,
            &st_uni,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &out_norm,
            &plan_uni,
            1,
            Some(&view),
            Some([0x88u8; 32]),
            true,
            None,
        )
        .unwrap();

        for (p, exp_layout, exp_fpr, exp_smooth) in [
            (&st_fr, geru_format::LAYOUT_GPU_FAST_ROW, true, false),
            (&st_smooth, geru_format::LAYOUT_GPU_FAST_ROW_SMOOTH, true, true),
            (&st_uni, geru_format::LAYOUT_UNIFIED_FAST_ROW, true, false),
        ] {
            let rf = crate::fs_util::exclusive_read_open(p).unwrap();
            let rmmap = MemoryMappedModel::from_file(&rf).unwrap();
            let rview = GeruContainerView::parse_and_validate(rmmap.data()).unwrap();
            assert_eq!(
                rview.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
                Some(exp_layout)
            );
            assert_eq!(
                rview.kv().get(keys::GPU_FAST_PER_ROW),
                Some(&GeruKvValue::Bool(exp_fpr))
            );
            assert_eq!(
                rview.kv().get(keys::GPU_SMOOTH_WDOWN),
                Some(&GeruKvValue::Bool(exp_smooth))
            );
        }

        drop(mmap);
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_and_validate_gguf_mrl_dims_covers_valid_and_invalid_metadata() {
        use crate::gguf::{GgufMetadata, GgufValue};

        let mut meta = GgufMetadata::default();
        assert_eq!(extract_gguf_mrl_dims(&meta, "qwen3").unwrap(), Vec::<u32>::new());

        meta.values.insert(
            "mrl_dims".into(),
            GgufValue::Array(vec![GgufValue::U32(32), GgufValue::U32(64)]),
        );
        assert_eq!(extract_gguf_mrl_dims(&meta, "qwen3").unwrap(), vec![32, 64]);

        meta.values.insert(
            "qwen3.mrl_dims".into(),
            GgufValue::Array(vec![GgufValue::I32(16), GgufValue::U64(32), GgufValue::I64(128)]),
        );
        assert_eq!(extract_gguf_mrl_dims(&meta, "qwen3").unwrap(), vec![16, 32, 128]);

        meta.values.insert(
            keys::TEXT_MRL_DIMS.into(),
            GgufValue::Array(vec![GgufValue::U32(64), GgufValue::U32(128)]),
        );
        assert_eq!(extract_gguf_mrl_dims(&meta, "qwen3").unwrap(), vec![64, 128]);

        let mut bad_type = GgufMetadata::default();
        bad_type
            .values
            .insert("qwen3.mrl_dims".into(), GgufValue::String("32,64".into()));
        assert!(extract_gguf_mrl_dims(&bad_type, "qwen3").is_err());

        let mut bad_elem = GgufMetadata::default();
        bad_elem
            .values
            .insert("qwen3.mrl_dims".into(), GgufValue::Array(vec![GgufValue::I32(-1)]));
        assert!(extract_gguf_mrl_dims(&bad_elem, "qwen3").is_err());

        assert!(validate_mrl_dims_for_hidden(&[], 128).is_ok());
        assert!(validate_mrl_dims_for_hidden(&[32, 64, 128], 128).is_ok());
        assert!(validate_mrl_dims_for_hidden(&[0, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[32, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[64, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[32, 129], 128).is_err());
        let too_many: Vec<u32> = (1..=(crate::gguf::MAX_MRL_DIMS_LEN as u32 + 1)).collect();
        assert!(validate_mrl_dims_for_hidden(&too_many, 1024).is_err());
    }
}
