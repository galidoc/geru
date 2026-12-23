// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! `geru_pack`: Offline HuggingFace `Safetensors` & `GGUF` -> Standalone `.geru` v0.1 Packer,
//! Inspector, Strictly Validated Verifier, and Mathematical Comparator Library.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod compare;
pub mod gguf_convert;
pub mod hf_convert;
pub mod safetensors;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use geru_format::{
    ct_eq_32, plan_layers_region_vram_stats, sanitize_for_terminal, GeruContainerView, GeruKvValue,
    GeruTensorPlan, GpuModalitySpec, StorageEncoding, TensorRole, DEFAULT_PAGE_ALIGN,
    FLAG_GPU_DMA_READY, FLAG_HAS_SIGNATURE, HEADER_MAGIC, MAX_KV_KEY_LEN, MAX_LAYER_INDEX,
};

/// Parses a comma-separated `--mrl-dims` CLI string into strictly ascending positive dimensions.
pub fn parse_mrl_dims_arg(raw: &str) -> Result<Vec<u32>, String> {
    if raw.trim().is_empty() {
        return Err("mrl_dims argument must not be empty".to_string());
    }
    let mut dims = Vec::new();
    for part in raw.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err("mrl_dims contains an empty entry".to_string());
        }
        if dims.len() >= geru_rt::gguf::MAX_MRL_DIMS_LEN {
            return Err(format!(
                "mrl_dims length exceeds MAX_MRL_DIMS_LEN ({})",
                geru_rt::gguf::MAX_MRL_DIMS_LEN
            ));
        }
        let val: u32 = token
            .parse()
            .map_err(|e| format!("invalid mrl_dims entry '{}': {}", sanitize_for_terminal(token), e))?;
        dims.push(val);
    }
    validate_mrl_dims_for_hidden(&dims, u32::MAX)?;
    Ok(dims)
}

/// Validates that all configured MRL dimensions are strictly ascending, positive, and `<= hidden_size`.
pub fn validate_mrl_dims_for_hidden(dims: &[u32], hidden_size: u32) -> Result<(), String> {
    geru_rt::gpu::repack::validate_mrl_dims_for_hidden(dims, hidden_size)
}

/// Sanitizes an untrusted model display name (`general.name`) by stripping control and BiDi
/// override/isolate characters, enforcing `<= MAX_KV_KEY_LEN` UTF-8 bytes, and falling back to
/// `"model"` when the trimmed result is empty.
pub(crate) fn sanitize_model_name(raw: &str) -> String {
    let mut out = String::new();
    for c in raw.chars() {
        let code = c as u32;
        let is_bidi = matches!(
            code,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E..=0x200F | 0x061C
        );
        if c.is_control() || is_bidi {
            continue;
        }
        if out.len() + c.len_utf8() > MAX_KV_KEY_LEN {
            break;
        }
        out.push(c);
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "model".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Container packing profile selecting layout/encoding optimizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PackProfile {
    /// Default unified CPU+GPU zero-copy layout: `UnifiedI8Row` (`10`) + `UnifiedI8RowG128Aux` (`11`),
    /// `geru.layout = "unified_fast_row"`, `H_128`, split gate/up, online `gamma_ffn`, 1D norms/biases in global prefix.
    #[default]
    Unified,
    /// Opt-out (`--no-fast-per-row`) or SmoothQuant `W_down` (`--fast-per-row-smooth-wdown`) GPU layout (`GpuTcI8Row` / `FfnGateUpTwin`).
    Gpu,
}

/// Summarizes container GPU DMA readiness, `(layers_vram_bytes, max_layer_vram_bytes, layer_count)`,
/// and bounded `8-layer / 2-slot` streaming VRAM budget.
pub fn inspect_gpu_vram_summary(
    view: &GeruContainerView<'_>,
) -> Result<(bool, Option<GpuModalitySpec>, u64, u64, u64, usize), String> {
    let gpu_spec = GpuModalitySpec::from_kv_map(view.kv())
        .map_err(|e| format!("[GERU-SECURITY] invalid gpu.* metadata: {}", e))?;
    let mut layer_indices: BTreeSet<i32> = BTreeSet::new();
    for t in view.tensors() {
        if t.layer_index >= 0 {
            if t.layer_index > MAX_LAYER_INDEX {
                return Err(format!(
                    "[GERU-SECURITY] layer_index {} exceeds MAX_LAYER_INDEX ({})",
                    t.layer_index, MAX_LAYER_INDEX
                ));
            }
            layer_indices.insert(t.layer_index);
        }
    }
    let layer_count = layer_indices.len();
    let mut computed_max = 0u64;
    for &l in &layer_indices {
        if let Some((start, end)) = view.layer_byte_range(l as u32) {
            computed_max = computed_max.max(end.saturating_sub(start));
        }
    }
    let layers_vram = gpu_spec
        .as_ref()
        .map(|g| g.layers_vram_bytes)
        .unwrap_or(view.header().layers_region_byte_len);
    let max_layer_vram = gpu_spec
        .as_ref()
        .map(|g| g.max_layer_vram_bytes)
        .unwrap_or(computed_max);
    let active_slots = layer_count.min(8) as u64;
    let stream_8l_2s_bytes = if layer_count == 0 {
        0
    } else if layer_count <= 8 {
        layers_vram
    } else {
        active_slots.saturating_mul(max_layer_vram)
    };
    Ok((
        view.is_gpu_dma_ready(),
        gpu_spec,
        layers_vram,
        max_layer_vram,
        stream_8l_2s_bytes,
        layer_count,
    ))
}

/// Emits `FLAG_GPU_DMA_READY` and `gpu.*` metadata when layer tensors are page/panel aligned.
pub(crate) fn populate_gpu_dma_metadata(
    plans: &[GeruTensorPlan],
    kv_map: &mut BTreeMap<String, GeruKvValue>,
    flags: &mut u32,
) -> Result<Option<GpuModalitySpec>, String> {
    let (layers_vram_bytes, max_layer_vram_bytes) =
        plan_layers_region_vram_stats(plans, u64::from(DEFAULT_PAGE_ALIGN))
            .map_err(|e| format!("failed computing GPU layers VRAM geometry: {}", e))?;
    if layers_vram_bytes == 0 || max_layer_vram_bytes == 0 {
        return Ok(None);
    }

    let mut has_gpu_tc_row = false;
    let mut has_gpu_tc_group128 = false;
    let mut has_unified_row = false;
    let mut has_unified_g128_aux = false;
    let mut has_twin = false;
    let mut has_rowq8 = false;
    let mut has_blockq8 = false;
    let mut has_q8_0 = false;
    let mut has_dense = false;
    let mut all_layer_tensors_aligned = true;

    for p in plans {
        if p.layer_index < 0 {
            continue;
        }
        if p.role == TensorRole::FfnGateUpTwin {
            has_twin = true;
        }
        match p.encoding {
            StorageEncoding::GpuTcI8Row => {
                has_gpu_tc_row = true;
                if p.shape.len() < 2 || p.shape[0] % 32 != 0 || p.shape[1] % 16 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::GpuTcI8Group128 => {
                has_gpu_tc_group128 = true;
                if p.shape.len() < 2 || p.shape[0] % 128 != 0 || p.shape[1] % 16 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::UnifiedI8Row => {
                has_unified_row = true;
                if p.shape.len() < 2 || p.shape[0] % 32 != 0 || p.shape[1] % 16 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::UnifiedI8RowG128Aux => {
                has_unified_g128_aux = true;
                if p.shape.len() < 2 || p.shape[0] % 128 != 0 || p.shape[1] % 16 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::Rowq8TetradU8F32 => {
                has_rowq8 = true;
                if p.shape.len() < 2 || p.shape[0] % 32 != 0 || p.shape[1] % 4 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::Blockq8TetradU8F16 => {
                has_blockq8 = true;
                if p.shape.len() < 2 || p.shape[0] % 32 != 0 || p.shape[1] % 4 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::Q8_0 => {
                has_q8_0 = true;
                if p.shape.is_empty() || p.shape[0] % 32 != 0 {
                    all_layer_tensors_aligned = false;
                }
            }
            StorageEncoding::F32 | StorageEncoding::F16 | StorageEncoding::BF16 => {
                has_dense = true;
            }
        }
    }

    if !all_layer_tensors_aligned {
        return Ok(None);
    }

    let mut enc_parts: Vec<&'static str> = Vec::new();
    if has_unified_row {
        enc_parts.push("unified_i8_row");
    }
    if has_unified_g128_aux {
        enc_parts.push("unified_i8_row_g128_aux");
    }
    if has_gpu_tc_row {
        enc_parts.push("gpu_tc_i8_row");
    }
    if has_gpu_tc_group128 {
        if has_twin {
            enc_parts.push("gpu_tc_i8_group128_twin");
        } else {
            enc_parts.push("gpu_tc_i8_group128");
        }
    }
    if has_rowq8 {
        enc_parts.push("rowq8_tetrad_u8_f32");
    }
    if has_blockq8 {
        enc_parts.push("blockq8_tetrad_u8_f16");
    }
    if has_q8_0 {
        enc_parts.push("q8_0");
    }
    if enc_parts.is_empty() && has_dense {
        enc_parts.push("dense_fp");
    }
    let panel_encoding = enc_parts.join("+");
    let min_scale_align = if has_gpu_tc_group128 {
        32
    } else if has_gpu_tc_row || has_unified_row || has_unified_g128_aux {
        64
    } else if (has_rowq8 || has_blockq8) && !has_q8_0 {
        128
    } else if has_q8_0 {
        2
    } else {
        4
    };

    let spec = GpuModalitySpec {
        min_payload_align: DEFAULT_PAGE_ALIGN,
        min_scale_align,
        layers_vram_bytes,
        max_layer_vram_bytes,
        panel_encoding,
    };
    *flags |= FLAG_GPU_DMA_READY;
    for (k, v) in spec.to_kv_entries() {
        kv_map.insert(k, v);
    }
    Ok(Some(spec))
}

/// Formats a 32-byte SHA-256 digest as lowercase hex.
pub fn hex_sha256(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

/// Verifies a standalone `.geru` container including optional cryptographic `--source` manifest
/// binding against either an HF `Safetensors` directory or `.gguf`.
pub fn verify_geru_file(geru_path: &Path, explicit_source: Option<&Path>) -> Result<String, String> {
    let file = geru_rt::fs_util::exclusive_read_open(geru_path).map_err(|e| {
        format!(
            "[GERU-SECURITY] failed opening '{}': {}",
            sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(geru_path)),
            e
        )
    })?;
    // SAFETY: read-only memory map over exclusively read-locked file descriptor.
    let mmap = unsafe {
        memmap2::MmapOptions::new().map(&file).map_err(|e| {
            format!(
                "mmap failed on '{}': {}",
                sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(geru_path)),
                e
            )
        })?
    };
    let bytes = &mmap[..];

    if bytes.len() >= 8 && bytes[0..8] == HEADER_MAGIC {
        let view = GeruContainerView::parse_and_validate(bytes)
            .map_err(|e| format!("[GERU-SECURITY] {}", e))?;
        view.verify_full_integrity()
            .map_err(|e| format!("[GERU-SECURITY] {}", e))?;
        let hdr = view.header();
        if (hdr.flags & FLAG_HAS_SIGNATURE) != 0 {
            return Err(
                "[GERU-SECURITY] FLAG_HAS_SIGNATURE is set, but cryptographic signature verification is not implemented in this version"
                    .to_string(),
            );
        }

        let mut source_msg = "<unchecked>".to_string();
        if let Some(src_path) = explicit_source {
            let expected_sha = if src_path.is_dir()
                || src_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                let bundle = safetensors::SafetensorsBundle::open(src_path)?;
                bundle.source_manifest_sha256
            } else {
                gguf_convert::compute_gguf_source_manifest(src_path)?
            };
            if !ct_eq_32(&hdr.source_manifest_sha256, &expected_sha) {
                return Err(format!(
                    "[GERU-SECURITY] source_manifest_sha256 mismatch: container={} vs source({})={}",
                    hex_sha256(&hdr.source_manifest_sha256),
                    sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(src_path)),
                    hex_sha256(&expected_sha)
                ));
            }
            source_msg = format!(
                "VERIFIED ({})",
                sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(src_path))
            );
        }

        let (dma_ready, gpu_spec, layers_vram, max_layer_vram, stream_8l_2s, _) =
            inspect_gpu_vram_summary(&view)?;
        let gpu_tag = if dma_ready {
            format!(
                "DMA_READY(layers={:.2} MiB, max_layer={:.2} MiB, stream_8L_2S={:.2} MiB, enc={})",
                layers_vram as f64 / (1024.0 * 1024.0),
                max_layer_vram as f64 / (1024.0 * 1024.0),
                stream_8l_2s as f64 / (1024.0 * 1024.0),
                gpu_spec
                    .as_ref()
                    .map(|g| sanitize_for_terminal(&g.panel_encoding))
                    .unwrap_or_else(|| "legacy".to_string()),
            )
        } else {
            format!(
                "Legacy(layers={:.2} MiB, max_layer={:.2} MiB, stream_8L_2S={:.2} MiB)",
                layers_vram as f64 / (1024.0 * 1024.0),
                max_layer_vram as f64 / (1024.0 * 1024.0),
                stream_8l_2s as f64 / (1024.0 * 1024.0),
            )
        };

        return Ok(format!(
            "Standalone .geru v{}.{} | Footer=OK | KV={} | Tensors={} | Total={:.2} MiB | LayersRegion={:.2} MiB | GPU={} | Source={}",
            hdr.version_major,
            hdr.version_minor,
            view.kv().len(),
            view.tensors().len(),
            hdr.total_file_byte_len as f64 / (1024.0 * 1024.0),
            hdr.layers_region_byte_len as f64 / (1024.0 * 1024.0),
            gpu_tag,
            source_msg
        ));
    }

    Err(format!(
        "[GERU-SECURITY] unrecognized or unsupported .geru magic in '{}'",
        sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(geru_path))
    ))
}

#[cfg(test)]
mod tests {
    use super::{parse_mrl_dims_arg, validate_mrl_dims_for_hidden};

    #[test]
    fn parse_and_validate_mrl_dims_accepts_valid_and_rejects_malformed() {
        assert_eq!(parse_mrl_dims_arg("32,64,128").unwrap(), vec![32, 64, 128]);
        assert_eq!(parse_mrl_dims_arg(" 32 , 64 , 128 ").unwrap(), vec![32, 64, 128]);
        assert_eq!(parse_mrl_dims_arg("128").unwrap(), vec![128]);

        assert!(validate_mrl_dims_for_hidden(&[], 128).is_ok());
        assert!(validate_mrl_dims_for_hidden(&[32, 64, 128], 128).is_ok());

        for bad in ["", "   ", "32,,64", "32, ,64", "32,", ",32", "0", "0,32", "abc", "32,abc", "-8", "32,32", "64,32"] {
            assert!(
                parse_mrl_dims_arg(bad).is_err(),
                "expected parse_mrl_dims_arg({bad:?}) to fail"
            );
        }

        let too_many_str = (1..=65).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        assert!(parse_mrl_dims_arg(&too_many_str).is_err());

        let too_many_vec: Vec<u32> = (1..=65).collect();
        assert!(validate_mrl_dims_for_hidden(&too_many_vec, 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[0, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[32, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[64, 32], 128).is_err());
        assert!(validate_mrl_dims_for_hidden(&[32, 64, 129], 128).is_err());
    }
}
