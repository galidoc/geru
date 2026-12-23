// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Existing `GGUF` (`FP16`/`BF16`/`F32`/`Q8_0`) -> Standalone `.geru` (`v0.1`) Converter.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use geru_format::{
    keys, reject_if_symlink, sha256_slices, GeneralMetadataSpec, GeruKvValue, GeruStreamingWriter,
    GeruTensorPlan, ModalityDomain, StorageEncoding, TensorRole, TextModalitySpec,
    TokenizerMetadataSpec, FLAG_LAYER_GROUPED_4K, FLAG_MRL_SUPPORTED, FLAG_TEXT_BACKBONE,
    MODALITY_TEXT,
};
use geru_rt::gguf::{GgufModel, GgufValue, PoolingType};
use geru_rt::quant::{bf16_to_f32, f16_to_f32};
use geru_rt::requant::{
    q8_0_payload_len_checked, quantize_f32_block_to_q8_0, requant_16bit_tensor_into,
    requant_16bit_tensor_to_blockq8_panel_into, requant_16bit_tensor_to_rowq8_panel_into,
    requant_f32_tensor_to_blockq8_panel_into, requant_f32_tensor_to_rowq8_panel_into,
    rowq8_payload_len_checked,
};
use geru_rt::types::{GgmlType, TensorDesc};

use crate::hf_convert::StandalonePackReport;
use crate::PackProfile;

/// Computes the deterministic manifest SHA-256 over the full GGUF `[0..tensor_data_base_offset)`
/// header + KV metadata + tensor info table (TOC).
pub(crate) fn compute_gguf_manifest_sha256_from_parsed(
    file_len: u64,
    bytes: &[u8],
    model: &GgufModel,
) -> [u8; 32] {
    let manifest_end = model
        .tensors_by_name
        .values()
        .next()
        .map(|t| t.abs_file_offset.saturating_sub(t.rel_offset))
        .and_then(|end| usize::try_from(end).ok())
        .map(|end| end.min(bytes.len()))
        .unwrap_or(bytes.len());
    sha256_slices(&[
        b"GERU_GGUF_MANIFEST_V1\0",
        &file_len.to_le_bytes(),
        &bytes[..manifest_end],
    ])
}

/// Computes the deterministic domain-separated `source_manifest_sha256` for a `.gguf` source file.
pub fn compute_gguf_source_manifest(gguf_path: &Path) -> Result<[u8; 32], String> {
    reject_if_symlink(gguf_path).map_err(|e| format!("[GERU-SECURITY] {}", e))?;
    let file = geru_rt::fs_util::exclusive_read_open(gguf_path)
        .map_err(|e| format!("[GERU-SECURITY] failed opening '{}': {}", gguf_path.display(), e))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat failed on '{}': {}", gguf_path.display(), e))?
        .len();
    // SAFETY: read-only mapping over exclusively read-locked GGUF file descriptor.
    let mmap = unsafe {
        memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| format!("mmap failed on '{}': {}", gguf_path.display(), e))?
    };
    let bytes = &mmap[..];
    let model = GgufModel::parse(Cursor::new(bytes))
        .map_err(|e| format!("failed parsing GGUF '{}': {}", gguf_path.display(), e))?;
    Ok(compute_gguf_manifest_sha256_from_parsed(
        file_len, bytes, &model,
    ))
}

#[derive(Debug, Clone)]
struct PlannedGgufTensor {
    desc: TensorDesc,
    canon_name: String,
    modality: ModalityDomain,
    role: TensorRole,
    layer_index: i32,
    target_encoding: StorageEncoding,
}

/// Converts an existing `.gguf` file into a standalone `.geru` (`v0.1`) container
/// using the default unified CPU+GPU layout (`geru.layout = "unified_fast_row"`, `H_128`).
pub fn convert_gguf_to_standalone_geru(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
) -> Result<StandalonePackReport, String> {
    convert_gguf_to_standalone_geru_with_options_ex(
        gguf_path,
        output_path,
        num_threads,
        PackProfile::Unified,
        true,
        true,
    )
}

/// Converts an existing `.gguf` file into a standalone `.geru` (`v0.1`) container:
/// `fast_per_row == true` emits `"unified_fast_row"`; `false` opts out to `"group128_strict"`.
pub fn convert_gguf_to_standalone_geru_with_options(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    fast_per_row: bool,
) -> Result<StandalonePackReport, String> {
    let profile = if fast_per_row {
        PackProfile::Unified
    } else {
        PackProfile::Gpu
    };
    convert_gguf_to_standalone_geru_with_options_ex(
        gguf_path,
        output_path,
        num_threads,
        profile,
        true,
        fast_per_row,
    )
}

/// Extended GGUF -> standalone `.geru` converter honoring `PackProfile` (`Unified` vs `Gpu`),
/// `use_hadamard` (`--no-hadamard`), and `fast_per_row`.
pub fn convert_gguf_to_standalone_geru_with_options_ex(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
) -> Result<StandalonePackReport, String> {
    convert_gguf_to_standalone_geru_with_options_full(
        gguf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        false,
    )
}

/// Full GGUF -> standalone `.geru` converter honoring `PackProfile`, `use_hadamard`,
/// `fast_per_row`, and opt-in SmoothQuant `W_down` (`enable_smooth_wdown`).
pub fn convert_gguf_to_standalone_geru_with_options_full(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
) -> Result<StandalonePackReport, String> {
    convert_gguf_to_standalone_geru_with_options_ex2(
        gguf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        false,
    )
}

/// Extended GGUF -> standalone `.geru` converter with opt-in 2-pass transposed `H_128` (`use_hadamard_2pass`).
pub fn convert_gguf_to_standalone_geru_with_options_ex2(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
) -> Result<StandalonePackReport, String> {
    convert_gguf_to_standalone_geru_with_options_overwrite(
        gguf_path,
        output_path,
        num_threads,
        profile,
        use_hadamard,
        fast_per_row,
        enable_smooth_wdown,
        use_hadamard_2pass,
        true,
    )
}

/// Extended GGUF -> standalone `.geru` converter with explicit overwrite control (`--force`).
#[allow(clippy::too_many_arguments)]
pub fn convert_gguf_to_standalone_geru_with_options_overwrite(
    gguf_path: &Path,
    output_path: &Path,
    num_threads: usize,
    profile: PackProfile,
    use_hadamard: bool,
    fast_per_row: bool,
    enable_smooth_wdown: bool,
    use_hadamard_2pass: bool,
    overwrite: bool,
) -> Result<StandalonePackReport, String> {
    convert_gguf_to_standalone_geru_with_mrl_dims(
        gguf_path,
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

/// Extended GGUF -> standalone `.geru` converter with explicit overwrite and MRL dimension list.
#[allow(clippy::too_many_arguments)]
pub fn convert_gguf_to_standalone_geru_with_mrl_dims(
    gguf_path: &Path,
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
    let effective_fast_per_row =
        fast_per_row || enable_smooth_wdown || profile == PackProfile::Unified;
    if use_hadamard_2pass && (!use_hadamard || !effective_fast_per_row) {
        return Err(
            "--hadamard-2pass requires Hadamard transform and fast-per-row layout".to_string(),
        );
    }

    let t0 = Instant::now();
    let threads = num_threads.max(1);
    let safe_gguf = geru_format::sanitize_for_terminal(&gguf_path.display().to_string());
    let safe_out = geru_format::sanitize_for_terminal(&output_path.display().to_string());

    reject_if_symlink(gguf_path).map_err(|e| format!("[GERU-SECURITY] {}", e))?;
    let file = geru_rt::fs_util::exclusive_read_open(gguf_path)
        .map_err(|e| format!("[GERU-SECURITY] failed opening '{}': {}", safe_gguf, e))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat failed on '{}': {}", safe_gguf, e))?
        .len();
    let mmap = geru_rt::memory::MemoryMappedModel::from_file(&file)
        .map_err(|e| format!("mmap failed on '{}': {}", safe_gguf, e))?;
    let bytes = mmap.data();
    let model = GgufModel::parse(Cursor::new(bytes))
        .map_err(|e| format!("failed parsing GGUF '{}': {}", safe_gguf, e))?;

    let source_manifest_sha256 =
        compute_gguf_manifest_sha256_from_parsed(file_len, bytes, &model);
    let hidden_size = u32::try_from(model.hyperparams.embedding_length)
        .map_err(|_| "hidden_size overflows u32".to_string())?;
    let effective_mrl_dims: Vec<u32> = if !mrl_dims.is_empty() {
        mrl_dims.to_vec()
    } else {
        geru_rt::gpu::repack::extract_gguf_mrl_dims(
            &model.metadata,
            &model.hyperparams.architecture,
        )?
    };
    crate::validate_mrl_dims_for_hidden(&effective_mrl_dims, hidden_size)?;

    if profile == PackProfile::Gpu || profile == PackProfile::Unified {
        if geru_rt::gpu::repack::supports_onload_gpu_tc_i8(&model, None) {
            let tokenizer = geru_rt::tokenizer::GgufTokenizer::from_metadata(&model.metadata)
                .map_err(|e| format!("failed parsing GGUF tokenizer: {}", e))?;
            let hp = &model.hyperparams;
            let q_dim = hp
                .head_count
                .checked_mul(hp.head_dim)
                .ok_or_else(|| "GGUF q_dim overflow".to_string())?;
            let kv_dim = hp
                .head_count_kv
                .checked_mul(hp.head_dim)
                .ok_or_else(|| "GGUF kv_dim overflow".to_string())?;
            let (pinned_norms, pinned_output_norm, _) =
                geru_rt::engine::extract_all_pinned_norms_and_encoder_globals(
                    &model,
                    bytes,
                    hp.embedding_length,
                    hp.feed_forward_length,
                    q_dim,
                    kv_dim,
                    hp.head_dim,
                    true,
                )
                .map_err(|e| format!("failed extracting norms from GGUF: {}", e))?;
            if profile == PackProfile::Unified {
                let onload_plan = geru_rt::gpu::repack::plan_onload_unified_pack_with_options_ex(
                    &model,
                    use_hadamard,
                    use_hadamard_2pass,
                )?;
                geru_rt::gpu::repack::write_standalone_gguf_geru_atomic_with_mrl_dims(
                    gguf_path,
                    output_path,
                    &model,
                    &tokenizer,
                    &mmap,
                    &pinned_norms,
                    &pinned_output_norm,
                    &onload_plan,
                    threads,
                    source_manifest_sha256,
                    overwrite,
                    &effective_mrl_dims,
                )?;
            } else {
                let onload_plan = geru_rt::gpu::repack::plan_onload_gpu_repack_with_options_ex2(
                    &model,
                    None,
                    effective_fast_per_row,
                    use_hadamard,
                    enable_smooth_wdown,
                    use_hadamard_2pass,
                )?;
                geru_rt::gpu::repack::write_standalone_gguf_geru_atomic_with_mrl_dims(
                    gguf_path,
                    output_path,
                    &model,
                    &tokenizer,
                    &mmap,
                    &pinned_norms,
                    &pinned_output_norm,
                    &onload_plan,
                    threads,
                    source_manifest_sha256,
                    overwrite,
                    &effective_mrl_dims,
                )?;
            }
            let out_file = geru_rt::fs_util::exclusive_read_open(output_path)
                .map_err(|e| format!("failed reopening '{}': {}", safe_out, e))?;
            let out_mmap = geru_rt::memory::MemoryMappedModel::from_file(&out_file)
                .map_err(|e| format!("mmap failed on '{}': {}", safe_out, e))?;
            let view = geru_format::GeruContainerView::parse_and_validate(out_mmap.data())
                .map_err(|e| {
                    format!(
                        "output verification failed on '{}': {}",
                        safe_out,
                        e
                    )
                })?;
            let hdr = *view.header();
            let general = geru_format::GeneralMetadataSpec::from_kv_map(view.kv())
                .map_err(|e| e.to_string())?;
            let text = geru_format::TextModalitySpec::from_kv_map(view.kv())
                .map_err(|e| e.to_string())?;
            let tok_meta = extract_gguf_tokenizer_spec(&model)?;
            return Ok(StandalonePackReport {
                architecture: general.architecture,
                model_name: general.name,
                source_format: general.source_format,
                layer_count: text.layer_count,
                hidden_size: text.hidden_size,
                vocab_size: tok_meta.tokens.len(),
                tensor_count: view.tensors().len(),
                source_bytes: file_len,
                output_bytes: hdr.total_file_byte_len,
                layers_region_bytes: hdr.layers_region_byte_len,
                data_section_offset: hdr.data_section_offset,
                elapsed_secs: t0.elapsed().as_secs_f64(),
                header: hdr,
            });
        } else if profile == PackProfile::Unified {
            return Err(format!(
                "Model dimensions in '{}' are not aligned for UnifiedI8Row conversion",
                safe_gguf
            ));
        } else if effective_fast_per_row {
            return Err(format!(
                "Model dimensions in '{}' are not aligned for GpuTcI8Row fast-per-row conversion",
                safe_gguf
            ));
        }
    }

    let hp = &model.hyperparams;
    let raw_model_name = model
        .metadata
        .get_str("general.name")
        .map(|s| s.to_owned())
        .unwrap_or_else(|| {
            gguf_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_owned()
        });
    let model_name = crate::sanitize_model_name(&raw_model_name);

    let embd_desc = model
        .global_tensors
        .token_embd
        .as_ref()
        .ok_or_else(|| "GGUF missing token_embd.weight".to_string())?;
    let source_format = match embd_desc.ggml_type {
        GgmlType::F16 => "gguf_f16",
        GgmlType::BF16 => "gguf_bf16",
        GgmlType::F32 => "gguf_f32",
        GgmlType::Q8_0 => "gguf_q8_0",
        _ => "gguf",
    }
    .to_owned();

    let general_spec = GeneralMetadataSpec {
        architecture: hp.architecture.clone(),
        name: model_name,
        task: "embedding".into(),
        source_format,
    };

    let pooling_str = match hp.pooling_type {
        PoolingType::LastToken => "last",
        PoolingType::Mean => "mean",
        PoolingType::Cls => "cls",
        PoolingType::None => "none",
    }
    .to_owned();

    let text_spec = TextModalitySpec {
        hidden_size: u32::try_from(hp.embedding_length)
            .map_err(|_| "hidden_size overflows u32".to_string())?,
        layer_count: u32::try_from(hp.block_count)
            .map_err(|_| "layer_count overflows u32".to_string())?,
        head_count: u32::try_from(hp.head_count)
            .map_err(|_| "head_count overflows u32".to_string())?,
        kv_head_count: u32::try_from(hp.head_count_kv)
            .map_err(|_| "kv_head_count overflows u32".to_string())?,
        head_dim: u32::try_from(hp.head_dim)
            .map_err(|_| "head_dim overflows u32".to_string())?,
        ffn_size: u32::try_from(hp.feed_forward_length)
            .map_err(|_| "ffn_size overflows u32".to_string())?,
        rms_norm_eps: hp.rms_norm_eps,
        rope_theta: hp.rope_freq_base,
        context_length: u32::try_from(hp.context_length)
            .map_err(|_| "context_length overflows u32".to_string())?,
        pooling_type: pooling_str,
        mrl_dims: effective_mrl_dims,
        norm_plus_one: hp.norm_plus_one,
    };

    let tokenizer_spec = extract_gguf_tokenizer_spec(&model)?;

    let mut kv_map: BTreeMap<String, GeruKvValue> = BTreeMap::new();
    for (k, v) in general_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }
    for (k, v) in text_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }
    kv_map.insert(
        keys::TEXT_ROPE_NEOX.to_owned(),
        GeruKvValue::Bool(hp.rope_neox),
    );
    kv_map.insert(
        keys::TEXT_EMBED_SCALE.to_owned(),
        GeruKvValue::F32(hp.embed_scale),
    );
    kv_map.insert(
        keys::TEXT_FFN_GLU_TANH.to_owned(),
        GeruKvValue::Bool(hp.ffn_glu_tanh),
    );
    for (k, v) in tokenizer_spec.to_kv_entries() {
        kv_map.insert(k, v);
    }

    let planned = plan_gguf_tensors(&model)?;
    let plans: Vec<GeruTensorPlan> = planned
        .iter()
        .map(|p| GeruTensorPlan {
            name: p.canon_name.clone(),
            modality: p.modality,
            role: p.role,
            layer_index: p.layer_index,
            encoding: p.target_encoding,
            shape: p.desc.dims.clone(),
        })
        .collect();

    geru_rt::fs_util::tmp_sweep::sweep_stale_near(output_path);

    let mut flags = FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K;
    if !text_spec.mrl_dims.is_empty() {
        flags |= FLAG_MRL_SUPPORTED;
    }
    let modality_mask = MODALITY_TEXT;
    let _ = crate::populate_gpu_dma_metadata(&plans, &mut kv_map, &mut flags)?;
    let fallback_layout = if profile == PackProfile::Unified {
        geru_format::LAYOUT_UNIFIED_FAST_ROW
    } else if enable_smooth_wdown {
        geru_format::LAYOUT_GPU_FAST_ROW_SMOOTH
    } else if effective_fast_per_row {
        geru_format::LAYOUT_GPU_FAST_ROW
    } else {
        geru_format::LAYOUT_GROUP128_STRICT
    };
    kv_map.insert(
        keys::GERU_LAYOUT.into(),
        GeruKvValue::String(fallback_layout.into()),
    );

    let mut writer = GeruStreamingWriter::begin(
        output_path,
        flags,
        modality_mask,
        source_manifest_sha256,
        &kv_map,
        &plans,
    )
    .map_err(|e| format!("failed initializing standalone .geru writer: {}", e))?;

    let mut work_buf: Vec<u8> = Vec::new();

    let validate_src_gguf_finite = |name: &str, ty: GgmlType, data: &[u8]| -> Result<(), String> {
        let safe = geru_format::sanitize_for_terminal(name);
        match ty {
            GgmlType::F16 => geru_format::validate_f16_scales_bytes(data).map_err(|v| {
                format!(
                    "[GERU-SECURITY] non-finite F16 element in '{}' at index {}",
                    safe, v.element_index
                )
            }),
            GgmlType::BF16 => geru_format::validate_bf16_scales_bytes(data).map_err(|v| {
                format!(
                    "[GERU-SECURITY] non-finite BF16 element in '{}' at index {}",
                    safe, v.element_index
                )
            }),
            GgmlType::F32 => geru_format::validate_f32_scales_bytes(data).map_err(|v| {
                format!(
                    "[GERU-SECURITY] non-finite F32 element in '{}' at index {} (bits={:#010x})",
                    safe, v.element_index, v.raw_bits
                )
            }),
            GgmlType::Q8_0 => geru_format::validate_q8_0_blocks_scales(data).map_err(|v| {
                format!(
                    "[GERU-SECURITY] non-finite Q8_0 block scale in '{}' at block {}",
                    safe, v.element_index
                )
            }),
            _ => Ok(()),
        }
    };

    for p in &planned {
        let safe_desc_name = geru_format::sanitize_for_terminal(&p.desc.name);
        let safe_canon_name = geru_format::sanitize_for_terminal(&p.canon_name);
        let src_start = usize::try_from(p.desc.abs_file_offset)
            .map_err(|_| format!("offset overflow on '{}'", safe_desc_name))?;
        let src_len = usize::try_from(p.desc.byte_len)
            .map_err(|_| format!("byte_len overflow on '{}'", safe_desc_name))?;
        let src_end = src_start
            .checked_add(src_len)
            .ok_or_else(|| format!("slice end overflow on '{}'", safe_desc_name))?;
        let src_bytes = bytes.get(src_start..src_end).ok_or_else(|| {
            format!(
                "[GERU-SECURITY] GGUF tensor '{}' slice [{}..{}] out of bounds (file {} B)",
                safe_desc_name,
                src_start,
                src_end,
                bytes.len()
            )
        })?;
        validate_src_gguf_finite(&p.desc.name, p.desc.ggml_type, src_bytes)?;

        match (p.desc.ggml_type, p.target_encoding) {
            (GgmlType::F16, StorageEncoding::F16)
            | (GgmlType::BF16, StorageEncoding::BF16)
            | (GgmlType::F32, StorageEncoding::F32)
            | (GgmlType::Q8_0, StorageEncoding::Q8_0) => {
                writer
                    .write_next_tensor(&p.canon_name, src_bytes)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            (GgmlType::F16 | GgmlType::BF16, StorageEncoding::F32) => {
                let elems = src_bytes.len() / 2;
                let out_len = elems
                    .checked_mul(4)
                    .ok_or_else(|| format!("F32 widen size overflow on '{}'", safe_canon_name))?;
                work_buf.clear();
                work_buf.resize(out_len, 0);
                for (i, chunk) in src_bytes.chunks_exact(2).enumerate() {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let f = if p.desc.ggml_type == GgmlType::BF16 {
                        bf16_to_f32(u)
                    } else {
                        f16_to_f32(u)
                    };
                    if !f.is_finite() {
                        return Err(format!(
                            "[GERU-SECURITY] non-finite float ({}) in '{}' at index {}",
                            f, safe_desc_name, i
                        ));
                    }
                    work_buf[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
                }
                writer
                    .write_next_tensor(&p.canon_name, &work_buf)
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            (src_ty, StorageEncoding::Rowq8TetradU8F32) => {
                let in_dim = usize::try_from(*p.desc.dims.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*p.desc.dims.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = rowq8_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Rowq8 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match src_ty {
                    GgmlType::F16 | GgmlType::BF16 => requant_16bit_tensor_to_rowq8_panel_into(
                        src_bytes,
                        src_ty,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    GgmlType::F32 => requant_f32_tensor_to_rowq8_panel_into(
                        src_bytes,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    other => {
                        return Err(format!(
                            "cannot pack GGUF {:?} into Rowq8 for '{}'",
                            other, safe_canon_name
                        ))
                    }
                }
                writer
                    .write_next_tensor(&p.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            (src_ty, StorageEncoding::Blockq8TetradU8F16) => {
                let in_dim = usize::try_from(*p.desc.dims.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*p.desc.dims.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                let out_len = q8_0_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Blockq8 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match src_ty {
                    GgmlType::F16 | GgmlType::BF16 => requant_16bit_tensor_to_blockq8_panel_into(
                        src_bytes,
                        src_ty,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    GgmlType::F32 => requant_f32_tensor_to_blockq8_panel_into(
                        src_bytes,
                        in_dim,
                        out_dim,
                        threads,
                        &mut work_buf[..out_len],
                    )
                    .map_err(|e| e.to_string())?,
                    other => {
                        return Err(format!(
                            "cannot pack GGUF {:?} into Blockq8 for '{}'",
                            other, safe_canon_name
                        ))
                    }
                }
                writer
                    .write_next_tensor(&p.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            (GgmlType::F16 | GgmlType::BF16 | GgmlType::F32, StorageEncoding::Q8_0) => {
                let in_dim = usize::try_from(*p.desc.dims.first().unwrap_or(&0))
                    .map_err(|_| format!("in_dim overflow on '{}'", safe_canon_name))?;
                let out_dim = usize::try_from(*p.desc.dims.get(1).unwrap_or(&0))
                    .map_err(|_| format!("out_dim overflow on '{}'", safe_canon_name))?;
                if in_dim == 0 || in_dim % 32 != 0 {
                    return Err(format!(
                        "cannot pack GGUF {:?} into Q8_0 for '{}' with in_dim={} (requires multiple of 32)",
                        p.desc.ggml_type, safe_canon_name, in_dim
                    ));
                }
                let out_len = q8_0_payload_len_checked(in_dim, out_dim)
                    .ok_or_else(|| format!("Q8_0 size overflow on '{}'", safe_canon_name))?;
                work_buf.resize(out_len, 0);
                match p.desc.ggml_type {
                    GgmlType::F16 | GgmlType::BF16 => {
                        let expected_bytes = out_dim
                            .checked_mul(in_dim)
                            .and_then(|n| n.checked_mul(2))
                            .ok_or_else(|| format!("16-bit byte size overflow on '{}'", safe_canon_name))?;
                        if src_bytes.len() < expected_bytes {
                            return Err(format!(
                                "truncated {:?} tensor '{}' ({} < {} B)",
                                p.desc.ggml_type,
                                safe_desc_name,
                                src_bytes.len(),
                                expected_bytes
                            ));
                        }
                        requant_16bit_tensor_into(
                            src_bytes,
                            p.desc.ggml_type,
                            in_dim,
                            out_dim,
                            threads,
                            &mut work_buf[..out_len],
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    GgmlType::F32 => {
                        let expected_bytes = out_dim
                            .checked_mul(in_dim)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or_else(|| format!("F32 byte size overflow on '{}'", safe_canon_name))?;
                        if src_bytes.len() < expected_bytes {
                            return Err(format!(
                                "truncated F32 tensor '{}' ({} < {} B)",
                                safe_desc_name,
                                src_bytes.len(),
                                expected_bytes
                            ));
                        }
                        let n_blocks = out_dim
                            .checked_mul(in_dim)
                            .map(|n| n / 32)
                            .ok_or_else(|| format!("Q8_0 block count overflow on '{}'", safe_canon_name))?;
                        let mut block_vals = [0.0f32; 32];
                        let mut dst34 = [0u8; 34];
                        for blk in 0..n_blocks {
                            let src_blk = &src_bytes[blk * 128..(blk + 1) * 128];
                            for e in 0..32 {
                                let f = f32::from_le_bytes([
                                    src_blk[e * 4],
                                    src_blk[e * 4 + 1],
                                    src_blk[e * 4 + 2],
                                    src_blk[e * 4 + 3],
                                ]);
                                if !f.is_finite() {
                                    return Err(format!(
                                        "[GERU-SECURITY] non-finite float ({}) in '{}' at index {}",
                                        f,
                                        safe_desc_name,
                                        blk * 32 + e
                                    ));
                                }
                                block_vals[e] = f;
                            }
                            quantize_f32_block_to_q8_0(&block_vals, &mut dst34);
                            work_buf[blk * 34..(blk + 1) * 34].copy_from_slice(&dst34);
                        }
                    }
                    _ => unreachable!(),
                }
                writer
                    .write_next_tensor(&p.canon_name, &work_buf[..out_len])
                    .map_err(|e| format!("write failed on '{}': {}", safe_canon_name, e))?;
            }
            (src_ty, dst_enc) => {
                return Err(format!(
                    "unsupported GGUF conversion {:?} -> {:?} for '{}'",
                    src_ty, dst_enc, safe_canon_name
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
        tensor_count: planned.len(),
        source_bytes: file_len,
        output_bytes: hdr.total_file_byte_len,
        layers_region_bytes: hdr.layers_region_byte_len,
        data_section_offset: hdr.data_section_offset,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        header: hdr,
    })
}

fn extract_gguf_tokenizer_spec(model: &GgufModel) -> Result<TokenizerMetadataSpec, String> {
    let md = &model.metadata;
    let tok_model = md
        .get_str("tokenizer.ggml.model")
        .unwrap_or("gpt2")
        .to_owned();
    let pre_tokenizer = md
        .get_str("tokenizer.ggml.pre")
        .unwrap_or("default")
        .to_owned();
    let tokens = md
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens".to_string())?;
    let merges = md
        .get_string_array("tokenizer.ggml.merges")
        .unwrap_or_default();
    let scores = md
        .get_f32_array("tokenizer.ggml.scores")
        .unwrap_or_default();
    if let Some((idx, &val)) = scores.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!(
            "[GERU-SECURITY] non-finite tokenizer.ggml.scores[{}] = {}",
            idx, val
        ));
    }
    let token_types: Vec<i32> = md
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| match x {
                    GgufValue::I32(n) => *n,
                    GgufValue::U32(n) => *n as i32,
                    GgufValue::I16(n) => *n as i32,
                    GgufValue::U16(n) => *n as i32,
                    GgufValue::I8(n) => *n as i32,
                    GgufValue::U8(n) => *n as i32,
                    _ => 1,
                })
                .collect()
        })
        .unwrap_or_else(|| vec![1; tokens.len()]);

    let bos_token_id = md.get_u32("tokenizer.ggml.bos_token_id");
    let eos_token_id = md.get_u32("tokenizer.ggml.eos_token_id");
    let unk_token_id = md.get_u32("tokenizer.ggml.unknown_token_id");
    let pad_token_id = md.get_u32("tokenizer.ggml.padding_token_id");
    let add_bos = md.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false);
    let add_eos = md.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);

    Ok(TokenizerMetadataSpec {
        model: tok_model,
        pre_tokenizer,
        tokens,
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

fn plan_gguf_tensors(model: &GgufModel) -> Result<Vec<PlannedGgufTensor>, String> {
    let mut out = Vec::new();

    if let Some(ref embd) = model.global_tensors.token_embd {
        let enc = match embd.ggml_type {
            GgmlType::F16 => StorageEncoding::F16,
            GgmlType::BF16 => StorageEncoding::BF16,
            GgmlType::F32 => StorageEncoding::F32,
            GgmlType::Q8_0 => StorageEncoding::Q8_0,
            other => {
                return Err(format!(
                    "unsupported GGUF token_embd type {:?}",
                    other
                ))
            }
        };
        out.push(PlannedGgufTensor {
            desc: embd.clone(),
            canon_name: "token_embd.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::TokenEmbd,
            layer_index: -1,
            target_encoding: enc,
        });
    }

    if let Some(ref norm) = model.global_tensors.output_norm {
        out.push(PlannedGgufTensor {
            desc: norm.clone(),
            canon_name: "output_norm.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::OutputNorm,
            layer_index: -1,
            target_encoding: StorageEncoding::F32,
        });
    }

    if let Some(ref tt) = model.global_tensors.token_types {
        let enc = match tt.ggml_type {
            GgmlType::F16 => StorageEncoding::F16,
            GgmlType::BF16 => StorageEncoding::BF16,
            GgmlType::F32 => StorageEncoding::F32,
            GgmlType::Q8_0 => StorageEncoding::Q8_0,
            _ => StorageEncoding::F32,
        };
        out.push(PlannedGgufTensor {
            desc: tt.clone(),
            canon_name: "token_types.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::Custom,
            layer_index: -1,
            target_encoding: enc,
        });
    }

    for layer in &model.layers {
        let i = i32::try_from(layer.layer_idx)
            .map_err(|_| format!("layer_idx {} overflow", layer.layer_idx))?;

        let norm_slots: [(&Option<TensorDesc>, TensorRole, &str); 8] = [
            (&layer.attn_norm, TensorRole::AttnNorm, "attn_norm.weight"),
            (
                &layer.attn_q_norm,
                TensorRole::AttnQNorm,
                "attn_q_norm.weight",
            ),
            (
                &layer.attn_k_norm,
                TensorRole::AttnKNorm,
                "attn_k_norm.weight",
            ),
            (&layer.attn_q_bias, TensorRole::AttnQBias, "attn_q.bias"),
            (&layer.attn_k_bias, TensorRole::AttnKBias, "attn_k.bias"),
            (&layer.attn_v_bias, TensorRole::AttnVBias, "attn_v.bias"),
            (
                &layer.attn_post_norm,
                TensorRole::AttnPostNorm,
                "post_attention_norm.weight",
            ),
            (&layer.ffn_norm, TensorRole::FfnNorm, "ffn_norm.weight"),
        ];
        for (opt, role, suffix) in norm_slots {
            if let Some(ref d) = opt {
                out.push(PlannedGgufTensor {
                    desc: d.clone(),
                    canon_name: format!("blk.{}.{}", i, suffix),
                    modality: ModalityDomain::TextBackbone,
                    role,
                    layer_index: i,
                    target_encoding: StorageEncoding::F32,
                });
            }
        }
        if let Some(ref d) = layer.ffn_post_norm {
            out.push(PlannedGgufTensor {
                desc: d.clone(),
                canon_name: format!("blk.{}.post_ffw_norm.weight", i),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnPostNorm,
                layer_index: i,
                target_encoding: StorageEncoding::F32,
            });
        }

        let gemm_slots: [(&Option<TensorDesc>, TensorRole, &str, bool); 7] = [
            (&layer.attn_q, TensorRole::AttnQ, "attn_q.weight", true),
            (&layer.attn_k, TensorRole::AttnK, "attn_k.weight", true),
            (&layer.attn_v, TensorRole::AttnV, "attn_v.weight", true),
            (
                &layer.attn_output,
                TensorRole::AttnOut,
                "attn_output.weight",
                true,
            ),
            (
                &layer.ffn_gate,
                TensorRole::FfnGate,
                "ffn_gate.weight",
                false,
            ),
            (&layer.ffn_up, TensorRole::FfnUp, "ffn_up.weight", false),
            (
                &layer.ffn_down,
                TensorRole::FfnDown,
                "ffn_down.weight",
                true,
            ),
        ];

        for (opt, role, suffix, prefer_rowq8) in gemm_slots {
            let Some(ref d) = opt else {
                continue;
            };
            let in_dim = d.dims.first().copied().unwrap_or(0);
            let out_dim = d.dims.get(1).copied().unwrap_or(0);
            let panel_ok =
                d.dims.len() == 2 && in_dim > 0 && out_dim > 0 && in_dim % 32 == 0 && out_dim % 4 == 0;
            let enc = match d.ggml_type {
                GgmlType::Q8_0 => StorageEncoding::Q8_0,
                GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 => {
                    if panel_ok {
                        if prefer_rowq8 {
                            StorageEncoding::Rowq8TetradU8F32
                        } else {
                            StorageEncoding::Blockq8TetradU8F16
                        }
                    } else if in_dim > 0 && in_dim % 32 == 0 {
                        StorageEncoding::Q8_0
                    } else {
                        StorageEncoding::F32
                    }
                }
                other => {
                    return Err(format!(
                        "unsupported GGUF GEMM tensor type {:?} on '{}'",
                        other,
                        geru_format::sanitize_for_terminal(&d.name)
                    ))
                }
            };
            out.push(PlannedGgufTensor {
                desc: d.clone(),
                canon_name: format!("blk.{}.{}", i, suffix),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: i,
                target_encoding: enc,
            });
        }
    }

    Ok(out)
}
