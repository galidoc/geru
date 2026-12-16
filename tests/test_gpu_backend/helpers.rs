// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Shared RAII telemetry/env guards and synthetic GGUF/GERU container builders for GPU backend tests.

#[allow(unused_imports)]
use std::collections::BTreeMap;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};

#[allow(unused_imports)]
use geru_rt::attention::AttentionMask;
#[allow(unused_imports)]
use geru_rt::embedding::cosine_similarity_f32;
#[allow(unused_imports)]
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
#[allow(unused_imports)]
use geru_rt::format::{
    plan_layers_region_vram_stats, GeneralMetadataSpec, GeruContainerView, GeruKvValue,
    GeruStreamingWriter, GeruTensorPlan, GpuModalitySpec, ModalityDomain, StorageEncoding,
    TensorRole, TextModalitySpec, TokenizerMetadataSpec, FLAG_GPU_DMA_READY,
    FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
};
#[allow(unused_imports)]
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
#[allow(unused_imports)]
use geru_rt::gpu::VulkanContext;
#[allow(unused_imports)]
use geru_rt::quant::f32_to_bf16;
#[allow(unused_imports)]
use geru_rt::requant::{
    gpu_tc_i8_group128_payload_len_checked, gpu_tc_i8_group128_twin_payload_len_checked,
    gpu_tc_i8_row_payload_len_checked, q8_0_payload_len_checked,
    requant_16bit_tensor_to_blockq8_panel_into, requant_16bit_tensor_to_gpu_tc_i8_group128_into,
    requant_16bit_tensor_to_gpu_tc_i8_row_into, requant_16bit_tensor_to_rowq8_panel_into,
    requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into, rowq8_payload_len_checked,
};
#[allow(unused_imports)]
use geru_rt::types::GgmlType;

pub(super) fn vulkan_non32_subgroup_size() -> Option<u32> {
    VulkanContext::global()
        .ok()
        .map(|c| c.device_info.subgroup_size)
        .filter(|&sg| sg != 32)
}

pub(super) fn active_gpu_is_non32_vulkan() -> bool {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let cuda_avail = !want_vulkan && geru_rt::gpu::cuda_backend::CudaContext::global().is_ok();
    !cuda_avail && vulkan_non32_subgroup_size().is_some()
}

pub(super) fn assert_vulkan_requires_subgroup32<T>(
    res: Result<T, geru_rt::error::GeruError>,
    ctx_label: &str,
) {
    let err = match res {
        Ok(_) => panic!("{ctx_label}: expected subgroup_size == 32 gate error on non-32 Vulkan GPU"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("subgroup_size == 32"),
        "{ctx_label}: unexpected error (expected subgroup_size == 32 gate): {err}"
    );
    eprintln!("[SKIP] {ctx_label}: verified non-32 Vulkan subgroup gate ({err})");
}

pub(super) fn temp_test_path(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "geru_gpu_test_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ))
}

pub(super) struct TelemetryStateGuard(bool);

impl TelemetryStateGuard {
    pub(super) fn new() -> Self {
        Self(geru_rt::telemetry::is_telemetry_enabled())
    }
}

impl Drop for TelemetryStateGuard {
    fn drop(&mut self) {
        geru_rt::telemetry::set_telemetry_enabled(self.0);
    }
}

pub(super) fn configure_cuda_dyn_smem(
    api: &geru_rt::gpu::cuda_sys::CudaApi,
    func: geru_rt::gpu::cuda_sys::CUfunction,
    dyn_smem_bytes: u32,
) {
    if dyn_smem_bytes > 49152 {
        api.func_set_attribute(
            func,
            geru_rt::gpu::cuda_sys::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_smem_bytes as i32,
        )
        .expect("set CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES");
        let _ = api.func_set_attribute(
            func,
            geru_rt::gpu::cuda_sys::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            geru_rt::gpu::cuda_sys::CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
        );
    }
}

pub(super) fn adaptive_harrier_vram_cap_mb_in_test(base_mb: u64) -> u64 {
    let ctx_mib = geru_rt::gpu::cuda_backend::CudaContext::global()
        .map(|c| c.driver_ctx_vram_bytes.div_ceil(1024 * 1024))
        .unwrap_or(96);
    base_mb.max(ctx_mib.saturating_add(176))
}

pub(super) fn compute_gpu_streaming_vram_cap_mb(
    probe: &mut GeruEngine,
    target_layers: usize,
    stream_slots: usize,
) -> u64 {
    let st = probe.gpu_memory_stats().expect("gpu memory stats on probe");
    let is_vulkan = probe.active_backend() == "Vulkan";
    let hp = &probe.model.hyperparams;
    let gpu = probe.gpu.as_ref().expect("gpu engine on probe");
    let aligned = gpu.layer_aligned_bytes();
    let interleaved = gpu.allow_interleaved();
    let cap_mb = geru_rt::budget_mb_for_target_gpu_layers(
        &aligned,
        st.non_layer_vram_bytes,
        target_layers,
        stream_slots,
        interleaved,
    );
    // Vulkan steps its scratch reserve from 8192t down to 4096t when `max_vram_mb <= 4096`.
    // Adjust `non_layer_vram_bytes` by that delta when the unbounded probe used 8192t.
    if is_vulkan && cap_mb <= 4096 && hp.context_length > 4096 {
        let t8 = hp.context_length.min(8192);
        let t4 = hp.context_length.min(4096);
        let res_8192 = geru_rt::gpu::memory::ScratchVramLayout::build(
            0,
            t8,
            t8,
            hp.embedding_length,
            hp.feed_forward_length,
            hp.head_count,
            hp.head_dim,
            hp.head_count_kv,
        )
        .total_bytes;
        let res_4096 = geru_rt::gpu::memory::ScratchVramLayout::build(
            0,
            t4,
            t4,
            hp.embedding_length,
            hp.feed_forward_length,
            hp.head_count,
            hp.head_dim,
            hp.head_count_kv,
        )
        .total_bytes;
        if st.non_layer_vram_bytes >= res_8192 && res_8192 > res_4096 {
            let adjusted_non_layer =
                st.non_layer_vram_bytes.saturating_sub(res_8192 - res_4096);
            return geru_rt::budget_mb_for_target_gpu_layers(
                &aligned,
                adjusted_non_layer,
                target_layers,
                stream_slots,
                interleaved,
            );
        }
    }
    cap_mb
}

pub(super) fn compute_cpu_streaming_ram_cap_mb(
    probe: &GeruEngine,
    target_layers: usize,
    stream_slots: usize,
) -> u64 {
    let plan = probe.cpu_residency_plan().expect("cpu residency plan");
    let layer_bytes: Vec<u64> = probe
        .model
        .layers
        .iter()
        .map(|l| {
            probe
                .requant_cache
                .as_deref()
                .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                .unwrap_or(l.total_bytes as u64)
        })
        .collect();
    geru_rt::budget_mb_for_target_cpu_layers(
        &layer_bytes,
        plan.fixed_overhead_bytes,
        target_layers,
        stream_slots,
    )
}

pub(super) fn build_synthetic_geru_container(path: &Path, layers: usize) {
    build_synthetic_geru_container_sized(path, layers, 64, 128, 4, 2, 16);
}

pub(super) fn build_synthetic_geru_container_sized(
    path: &Path,
    layers: usize,
    d_model: usize,
    d_ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = 264usize;

    let mut tokens = Vec::with_capacity(vocab_size);
    for b in 0..256u32 {
        let ch = char::from_u32(if (33..=126).contains(&b) { b } else { b + 256 }).unwrap();
        tokens.push(ch.to_string());
    }
    tokens.push("Hello".to_string());
    tokens.push("world".to_string());
    tokens.push("Vulkan".to_string());
    tokens.push("GPU".to_string());
    tokens.push("streaming".to_string());
    tokens.push("<|endoftext|>".to_string());
    tokens.push("alpha".to_string());
    tokens.push("beta".to_string());
    let mut token_types = vec![1i32; vocab_size];
    token_types[261] = 3;

    let det_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = bias
                    + (((i.wrapping_mul(17).wrapping_add(salt * 131)) as f32 * 0.037).sin()
                        * scale);
                let bf = f32_to_bf16(v);
                f32::from_bits((bf as u32) << 16)
            })
            .collect()
    };

    let mut tensors = Vec::new();
    tensors.push((
        "token_embd.weight".to_string(),
        TensorRole::TokenEmbd,
        -1i32,
        vec![d_model as u64, vocab_size as u64],
        det_vals(1, d_model * vocab_size, 0.45, 0.0),
    ));
    tensors.push((
        "output_norm.weight".to_string(),
        TensorRole::OutputNorm,
        -1i32,
        vec![d_model as u64],
        det_vals(2, d_model, 0.05, 1.0),
    ));

    for l in 0..layers {
        let li = l as i32;
        let base = 10 + l * 20;
        tensors.push((
            format!("blk.{}.attn_norm.weight", l),
            TensorRole::AttnNorm,
            li,
            vec![d_model as u64],
            det_vals(base + 1, d_model, 0.05, 1.0),
        ));
        tensors.push((
            format!("blk.{}.attn_q_norm.weight", l),
            TensorRole::AttnQNorm,
            li,
            vec![head_dim as u64],
            det_vals(base + 2, head_dim, 0.05, 1.0),
        ));
        tensors.push((
            format!("blk.{}.attn_k_norm.weight", l),
            TensorRole::AttnKNorm,
            li,
            vec![head_dim as u64],
            det_vals(base + 3, head_dim, 0.05, 1.0),
        ));
        tensors.push((
            format!("blk.{}.ffn_norm.weight", l),
            TensorRole::FfnNorm,
            li,
            vec![d_model as u64],
            det_vals(base + 4, d_model, 0.05, 1.0),
        ));
        tensors.push((
            format!("blk.{}.attn_q.weight", l),
            TensorRole::AttnQ,
            li,
            vec![d_model as u64, q_dim as u64],
            det_vals(base + 5, d_model * q_dim, 0.25, 0.0),
        ));
        tensors.push((
            format!("blk.{}.attn_k.weight", l),
            TensorRole::AttnK,
            li,
            vec![d_model as u64, kv_dim as u64],
            det_vals(base + 6, d_model * kv_dim, 0.25, 0.0),
        ));
        tensors.push((
            format!("blk.{}.attn_v.weight", l),
            TensorRole::AttnV,
            li,
            vec![d_model as u64, kv_dim as u64],
            det_vals(base + 7, d_model * kv_dim, 0.25, 0.0),
        ));
        tensors.push((
            format!("blk.{}.attn_output.weight", l),
            TensorRole::AttnOut,
            li,
            vec![q_dim as u64, d_model as u64],
            det_vals(base + 8, q_dim * d_model, 0.20, 0.0),
        ));
        tensors.push((
            format!("blk.{}.ffn_gate.weight", l),
            TensorRole::FfnGate,
            li,
            vec![d_model as u64, d_ffn as u64],
            det_vals(base + 9, d_model * d_ffn, 0.22, 0.0),
        ));
        tensors.push((
            format!("blk.{}.ffn_up.weight", l),
            TensorRole::FfnUp,
            li,
            vec![d_model as u64, d_ffn as u64],
            det_vals(base + 10, d_model * d_ffn, 0.22, 0.0),
        ));
        tensors.push((
            format!("blk.{}.ffn_down.weight", l),
            TensorRole::FfnDown,
            li,
            vec![d_ffn as u64, d_model as u64],
            det_vals(base + 11, d_ffn * d_model, 0.18, 0.0),
        ));
    }

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-gpu-test".to_string(),
        task: "embedding".to_string(),
        source_format: "safetensors_bf16".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: layers as u32,
        head_count: n_heads as u32,
        kv_head_count: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_size: d_ffn as u32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 512,
        pooling_type: "last".to_string(),
        mrl_dims: Vec::new(),
        norm_plus_one: false,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TokenizerMetadataSpec {
        model: "gpt2".to_string(),
        pre_tokenizer: "qwen2".to_string(),
        tokens,
        merges: Vec::new(),
        token_types,
        scores: Vec::new(),
        bos_token_id: Some(261),
        eos_token_id: Some(261),
        unk_token_id: None,
        pad_token_id: Some(261),
        add_bos: false,
        add_eos: true,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(vocab_size as u32));
    kv.insert(
        geru_rt::format::keys::GERU_LAYOUT.to_string(),
        GeruKvValue::String(geru_rt::format::LAYOUT_GROUP128_STRICT.to_string()),
    );

    let mut plans = Vec::with_capacity(tensors.len());
    let mut payloads = Vec::with_capacity(tensors.len());
    for (name, role, layer_idx, dims, vals) in &tensors {
        let modality = if *layer_idx < 0 {
            ModalityDomain::SharedGlobal
        } else {
            ModalityDomain::TextBackbone
        };
        let (enc, bytes) = match role {
            TensorRole::TokenEmbd => {
                let mut b = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                (StorageEncoding::BF16, b)
            }
            TensorRole::OutputNorm
            | TensorRole::AttnNorm
            | TensorRole::AttnQNorm
            | TensorRole::AttnKNorm
            | TensorRole::FfnNorm => {
                let mut b = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (StorageEncoding::F32, b)
            }
            TensorRole::FfnGate | TensorRole::FfnUp => {
                let mut src_bf16 = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    src_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let in_dim = dims[0] as usize;
                let out_dim = dims[1] as usize;
                let plen = q8_0_payload_len_checked(in_dim, out_dim).unwrap();
                let mut out = vec![0u8; plen];
                requant_16bit_tensor_to_blockq8_panel_into(
                    &src_bf16,
                    GgmlType::BF16,
                    in_dim,
                    out_dim,
                    2,
                    &mut out,
                )
                .unwrap();
                (StorageEncoding::Blockq8TetradU8F16, out)
            }
            _ => {
                let mut src_bf16 = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    src_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let in_dim = dims[0] as usize;
                let out_dim = dims[1] as usize;
                let plen = rowq8_payload_len_checked(in_dim, out_dim).unwrap();
                let mut out = vec![0u8; plen];
                requant_16bit_tensor_to_rowq8_panel_into(
                    &src_bf16,
                    GgmlType::BF16,
                    in_dim,
                    out_dim,
                    2,
                    &mut out,
                )
                .unwrap();
                (StorageEncoding::Rowq8TetradU8F32, out)
            }
        };
        plans.push(GeruTensorPlan {
            name: name.clone(),
            modality,
            role: *role,
            layer_index: *layer_idx,
            encoding: enc,
            shape: dims.clone(),
        });
        payloads.push((name.clone(), bytes));
    }

    let (layers_vram_bytes, max_layer_vram_bytes) =
        plan_layers_region_vram_stats(&plans, 4096).unwrap();
    for (k, v) in (GpuModalitySpec {
        min_payload_align: 256,
        min_scale_align: 256,
        layers_vram_bytes,
        max_layer_vram_bytes,
        panel_encoding: "rowq8_blockq8_tetrad_dp4a".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }

    let mut writer = GeruStreamingWriter::begin(
        path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY,
        MODALITY_TEXT,
        [0xCD; 32],
        &kv,
        &plans,
    )
    .expect("begin streaming GPU .geru");
    for (name, payload) in &payloads {
        writer.write_next_tensor(name, payload).expect("write payload");
    }
    writer.finish().expect("finish GPU .geru");
}


pub(super) fn panel_to_f32_reference(panel: &[u8], n: usize, k: usize, is_bq8: bool) -> Vec<f32> {
    use geru_rt::quant::f16_to_f32;
    let total_tetrads = n / 4;
    let n_blocks = k / 32;
    let panel_bytes = total_tetrads * n_blocks * 128;
    let scales = &panel[panel_bytes..];
    let mut out = vec![0.0f32; n * k];
    for t in 0..total_tetrads {
        for b in 0..n_blocks {
            let blk = &panel[(t * n_blocks + b) * 128..];
            for r in 0..4 {
                let row = t * 4 + r;
                let dw = if is_bq8 {
                    let s_off = (t * n_blocks + b) * 8 + r * 2;
                    f16_to_f32(u16::from_le_bytes([scales[s_off], scales[s_off + 1]]))
                } else {
                    f32::from_le_bytes([
                        scales[row * 4],
                        scales[row * 4 + 1],
                        scales[row * 4 + 2],
                        scales[row * 4 + 3],
                    ])
                };
                for q in 0..32 {
                    let u = blk[r * 32 + q];
                    out[row * k + b * 32 + q] = ((u as i32 - 128) as f32) * dw;
                }
            }
        }
    }
    out
}

pub(super) fn build_synthetic_geru_v2_container(path: &Path, layers: usize) {
    build_synthetic_geru_v2_container_with_pooling(path, layers, "last");
}

pub(super) fn build_synthetic_geru_v2_container_with_pooling(path: &Path, layers: usize, pooling_type: &str) {
    build_synthetic_geru_v2_container_custom(path, layers, pooling_type, 128, 128, 4, 2, 32);
}

pub(super) fn build_synthetic_geru_v2_container_custom(
    path: &Path,
    layers: usize,
    pooling_type: &str,
    d_model: usize,
    d_ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = 264usize;

    let mut tokens = Vec::with_capacity(vocab_size);
    for b in 0..256u32 {
        let ch = char::from_u32(if (33..=126).contains(&b) { b } else { b + 256 }).unwrap();
        tokens.push(ch.to_string());
    }
    tokens.push("Hello".to_string());
    tokens.push("world".to_string());
    tokens.push("Vulkan".to_string());
    tokens.push("GPU".to_string());
    tokens.push("streaming".to_string());
    tokens.push("<|endoftext|>".to_string());
    tokens.push("alpha".to_string());
    tokens.push("beta".to_string());
    let mut token_types = vec![1i32; vocab_size];
    token_types[261] = 3;

    let det_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = bias
                    + (((i.wrapping_mul(17).wrapping_add(salt * 131)) as f32 * 0.037).sin()
                        * scale);
                let bf = f32_to_bf16(v);
                f32::from_bits((bf as u32) << 16)
            })
            .collect()
    };
    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        b
    };
    let to_f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    let mut plans = Vec::new();
    let mut payloads = Vec::new();

    // Global prefix (`layer_index = -1`): embeddings + output_norm + ALL per-layer 1D norms
    plans.push(GeruTensorPlan {
        name: "token_embd.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::TokenEmbd,
        layer_index: -1,
        encoding: StorageEncoding::BF16,
        shape: vec![d_model as u64, vocab_size as u64],
    });
    payloads.push((
        "token_embd.weight".to_string(),
        to_bf16_bytes(&det_vals(1, d_model * vocab_size, 0.45, 0.0)),
    ));
    plans.push(GeruTensorPlan {
        name: "output_norm.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::OutputNorm,
        layer_index: -1,
        encoding: StorageEncoding::F32,
        shape: vec![d_model as u64],
    });
    payloads.push((
        "output_norm.weight".to_string(),
        to_f32_bytes(&det_vals(2, d_model, 0.05, 1.0)),
    ));

    for l in 0..layers {
        let base = 10 + l * 20;
        for (name, role, len, salt) in [
            (format!("blk.{}.attn_norm.weight", l), TensorRole::AttnNorm, d_model, base + 1),
            (format!("blk.{}.attn_q_norm.weight", l), TensorRole::AttnQNorm, head_dim, base + 2),
            (format!("blk.{}.attn_k_norm.weight", l), TensorRole::AttnKNorm, head_dim, base + 3),
            (format!("blk.{}.ffn_norm.weight", l), TensorRole::FfnNorm, d_model, base + 4),
        ] {
            plans.push(GeruTensorPlan {
                name: name.clone(),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![len as u64],
            });
            payloads.push((name, to_f32_bytes(&det_vals(salt, len, 0.05, 1.0))));
        }
    }

    // Layers region (`layer_index >= 0`): ONLY quantized 2D GEMM matrices + FfnGateUpTwin
    for l in 0..layers {
        let li = l as i32;
        let base = 10 + l * 20;
        for (name, role, in_d, out_d, salt, scale) in [
            (format!("blk.{}.attn_q.weight", l), TensorRole::AttnQ, d_model, q_dim, base + 5, 0.25f32),
            (format!("blk.{}.attn_k.weight", l), TensorRole::AttnK, d_model, kv_dim, base + 6, 0.25),
            (format!("blk.{}.attn_v.weight", l), TensorRole::AttnV, d_model, kv_dim, base + 7, 0.25),
            (format!("blk.{}.attn_output.weight", l), TensorRole::AttnOut, q_dim, d_model, base + 8, 0.20),
            (format!("blk.{}.ffn_down.weight", l), TensorRole::FfnDown, d_ffn, d_model, base + 11, 0.18),
        ] {
            let src = to_bf16_bytes(&det_vals(salt, in_d * out_d, scale, 0.0));
            let plen = gpu_tc_i8_row_payload_len_checked(in_d, out_d).unwrap();
            let mut out = vec![0u8; plen];
            requant_16bit_tensor_to_gpu_tc_i8_row_into(
                &src,
                GgmlType::BF16,
                in_d,
                out_d,
                2,
                &mut out,
            )
            .unwrap();
            plans.push(GeruTensorPlan {
                name: name.clone(),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: li,
                encoding: StorageEncoding::GpuTcI8Row,
                shape: vec![in_d as u64, out_d as u64],
            });
            payloads.push((name, out));
        }

        let g_src = to_bf16_bytes(&det_vals(base + 9, d_model * d_ffn, 0.22, 0.0));
        let u_src = to_bf16_bytes(&det_vals(base + 10, d_model * d_ffn, 0.22, 0.0));
        let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d_model, d_ffn).unwrap();
        let mut twin_out = vec![0u8; twin_len];
        requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(
            &g_src,
            GgmlType::BF16,
            &u_src,
            GgmlType::BF16,
            d_model,
            d_ffn,
            2,
            &mut twin_out,
        )
        .unwrap();
        let twin_name = format!("blk.{}.ffn_gate_up.weight", l);
        plans.push(GeruTensorPlan {
            name: twin_name.clone(),
            modality: ModalityDomain::TextBackbone,
            role: TensorRole::FfnGateUpTwin,
            layer_index: li,
            encoding: StorageEncoding::GpuTcI8Group128,
            shape: vec![d_model as u64, (d_ffn * 2) as u64],
        });
        payloads.push((twin_name, twin_out));
    }

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-gpu-v2-test".to_string(),
        task: "embedding".to_string(),
        source_format: "safetensors_bf16".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: layers as u32,
        head_count: n_heads as u32,
        kv_head_count: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_size: d_ffn as u32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 512,
        pooling_type: pooling_type.to_string(),
        mrl_dims: Vec::new(),
        norm_plus_one: false,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TokenizerMetadataSpec {
        model: "gpt2".to_string(),
        pre_tokenizer: "qwen2".to_string(),
        tokens,
        merges: Vec::new(),
        token_types,
        scores: Vec::new(),
        bos_token_id: Some(261),
        eos_token_id: Some(261),
        unk_token_id: None,
        pad_token_id: Some(261),
        add_bos: false,
        add_eos: true,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(vocab_size as u32));
    kv.insert(
        geru_rt::format::keys::GERU_LAYOUT.to_string(),
        GeruKvValue::String(geru_rt::format::LAYOUT_GROUP128_STRICT.to_string()),
    );
    let (layers_vram_bytes, max_layer_vram_bytes) =
        plan_layers_region_vram_stats(&plans, 4096).unwrap();
    for (k, v) in (GpuModalitySpec {
        min_payload_align: 4096,
        min_scale_align: 32,
        layers_vram_bytes,
        max_layer_vram_bytes,
        panel_encoding: "gpu_tc_i8_row+gpu_tc_i8_group128_twin".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }

    let mut writer = GeruStreamingWriter::begin(
        path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY,
        MODALITY_TEXT,
        [0xCE; 32],
        &kv,
        &plans,
    )
    .expect("begin streaming v2 .geru");
    for (name, payload) in &payloads {
        writer.write_next_tensor(name, payload).expect("write v2 payload");
    }
    writer.finish().expect("finish v2 .geru");
}


pub(super) struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}
impl EnvVarGuard {
    pub(super) fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe {
            std::env::set_var(key, val);
        }
        Self { key, prev }
    }
}
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}


pub(super) struct TelemetryResetGuard(bool);

impl TelemetryResetGuard {
    pub(super) fn disable() -> Self {
        let prev = geru_rt::telemetry::is_telemetry_enabled();
        geru_rt::telemetry::set_telemetry_enabled(false);
        Self(prev)
    }
}

impl Drop for TelemetryResetGuard {
    fn drop(&mut self) {
        geru_rt::telemetry::set_telemetry_enabled(self.0);
    }
}


#[allow(clippy::too_many_arguments)]
pub(super) fn build_custom_encoder_gguf(
    path: &Path,
    arch: &str,
    d_model: usize,
    d_ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    post_norm: bool,
    with_output_norm: bool,
    gelu_tanh: bool,
    pooling_type_u32: u32,
    emit_head_count_kv: bool,
    fused_qkv: bool,
    use_rms_eps_kv: bool,
    max_pos: usize,
    token_types_rows: usize,
) {
    use geru_rt::quant::f32_to_f16;
    use std::io::Write;
    let head_dim = d_model / n_heads;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let layers = 2usize;
    let vocab_size = 128usize;

    let mut out = Vec::<u8>::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let tokens: Vec<String> = (0..vocab_size)
        .map(|i| {
            if i == 101 {
                "[CLS]".to_string()
            } else if i == 102 {
                "[SEP]".to_string()
            } else {
                format!("tok_{}", i)
            }
        })
        .collect();

    struct CustomEncTensor {
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        rel_offset: u64,
        data: Vec<u8>,
    }

    let make_f32_vec = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i as f32) * 0.137 + seed * 1.73).sin() * 0.15;
                if x.abs() < 1e-4 { 0.05 } else { x }
            })
            .collect()
    };
    let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let make_f32_ones = |n: usize, val: f32| -> Vec<u8> { f32_to_bytes(&vec![val; n]) };
    let f16_vec_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 2);
        for &x in v {
            b.extend_from_slice(&f32_to_f16(x).to_le_bytes());
        }
        b
    };
    let make_f16_bytes = |n: usize, seed: f32| -> Vec<u8> { f16_vec_to_bytes(&make_f32_vec(n, seed)) };

    let mut specs = Vec::<CustomEncTensor>::new();
    let mut cur_off = 0u64;
    let mut push_t = |name: String, dims: Vec<u64>, type_id: u32, data: Vec<u8>| {
        let aligned = (cur_off + 31) & !31;
        cur_off = aligned + data.len() as u64;
        specs.push(CustomEncTensor {
            name,
            dims,
            type_id,
            rel_offset: aligned,
            data,
        });
    };

    push_t("token_embd.weight".into(), vec![d_model as u64, vocab_size as u64], 1, make_f16_bytes(vocab_size * d_model, 0.1));
    push_t("position_embd.weight".into(), vec![d_model as u64, max_pos as u64], 0, f32_to_bytes(&make_f32_vec(max_pos * d_model, 0.2)));
    // Give segment rows strongly distinct signs so any wrong clamp vs skip behavior is amplified.
    let mut tt_vals = Vec::with_capacity(token_types_rows * d_model);
    for r in 0..token_types_rows {
        let sign = if r % 2 == 0 { 0.45f32 } else { -0.65f32 };
        for c in 0..d_model {
            tt_vals.push(sign + ((c as f32) * 0.01).sin() * 0.1);
        }
    }
    push_t("token_types.weight".into(), vec![d_model as u64, token_types_rows as u64], 0, f32_to_bytes(&tt_vals));
    push_t("token_embd_norm.weight".into(), vec![d_model as u64], 0, make_f32_ones(d_model, 1.05));
    push_t("token_embd_norm.bias".into(), vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, 0.4)));
    if with_output_norm {
        push_t("output_norm.weight".into(), vec![d_model as u64], 0, make_f32_ones(d_model, 0.95));
        push_t("output_norm.bias".into(), vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, 0.5)));
    }

    for l in 0..layers {
        let s = (l + 1) as f32 * 0.7;
        let ln1_w = if post_norm { format!("blk.{}.attn_output_norm.weight", l) } else { format!("blk.{}.attn_norm.weight", l) };
        let ln1_b = if post_norm { format!("blk.{}.attn_output_norm.bias", l) } else { format!("blk.{}.attn_norm.bias", l) };
        let ln2_w = if post_norm { format!("blk.{}.layer_output_norm.weight", l) } else { format!("blk.{}.ffn_norm.weight", l) };
        let ln2_b = if post_norm { format!("blk.{}.layer_output_norm.bias", l) } else { format!("blk.{}.ffn_norm.bias", l) };
        push_t(ln1_w, vec![d_model as u64], 0, make_f32_ones(d_model, 1.0 + 0.05 * l as f32));
        push_t(ln1_b, vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, s + 0.1)));

        if fused_qkv {
            let total_qkv = q_dim + 2 * kv_dim;
            let mut qkv_w = Vec::with_capacity(total_qkv * d_model);
            qkv_w.extend(make_f32_vec(q_dim * d_model, s + 1.0));
            qkv_w.extend(make_f32_vec(kv_dim * d_model, s + 1.2));
            qkv_w.extend(make_f32_vec(kv_dim * d_model, s + 1.4));
            push_t(
                format!("blk.{}.attn_qkv.weight", l),
                vec![d_model as u64, total_qkv as u64],
                1,
                f16_vec_to_bytes(&qkv_w),
            );
            let mut qkv_b = Vec::with_capacity(total_qkv);
            qkv_b.extend(make_f32_vec(q_dim, s + 1.1));
            qkv_b.extend(make_f32_vec(kv_dim, s + 1.3));
            qkv_b.extend(make_f32_vec(kv_dim, s + 1.5));
            push_t(
                format!("blk.{}.attn_qkv.bias", l),
                vec![total_qkv as u64],
                0,
                f32_to_bytes(&qkv_b),
            );
        } else {
            push_t(format!("blk.{}.attn_q.weight", l), vec![d_model as u64, q_dim as u64], 1, make_f16_bytes(q_dim * d_model, s + 1.0));
            push_t(format!("blk.{}.attn_q.bias", l), vec![q_dim as u64], 0, f32_to_bytes(&make_f32_vec(q_dim, s + 1.1)));
            push_t(format!("blk.{}.attn_k.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16_bytes(kv_dim * d_model, s + 1.2));
            push_t(format!("blk.{}.attn_k.bias", l), vec![kv_dim as u64], 0, f32_to_bytes(&make_f32_vec(kv_dim, s + 1.3)));
            push_t(format!("blk.{}.attn_v.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16_bytes(kv_dim * d_model, s + 1.4));
            push_t(format!("blk.{}.attn_v.bias", l), vec![kv_dim as u64], 0, f32_to_bytes(&make_f32_vec(kv_dim, s + 1.5)));
        }
        push_t(format!("blk.{}.attn_output.weight", l), vec![q_dim as u64, d_model as u64], 1, make_f16_bytes(q_dim * d_model, s + 1.6));
        push_t(format!("blk.{}.attn_output.bias", l), vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, s + 1.7)));
        push_t(ln2_w, vec![d_model as u64], 0, make_f32_ones(d_model, 0.9 + 0.05 * l as f32));
        push_t(ln2_b, vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, s + 1.8)));
        push_t(format!("blk.{}.ffn_up.weight", l), vec![d_model as u64, d_ffn as u64], 1, make_f16_bytes(d_ffn * d_model, s + 2.0));
        push_t(format!("blk.{}.ffn_up.bias", l), vec![d_ffn as u64], 0, f32_to_bytes(&make_f32_vec(d_ffn, s + 2.1)));
        push_t(format!("blk.{}.ffn_down.weight", l), vec![d_ffn as u64, d_model as u64], 1, make_f16_bytes(d_model * d_ffn, s + 2.2));
        push_t(format!("blk.{}.ffn_down.bias", l), vec![d_model as u64], 0, f32_to_bytes(&make_f32_vec(d_model, s + 2.3)));
    }

    let kv_count = 13u64
        + if emit_head_count_kv { 1 } else { 0 }
        + if gelu_tanh { 1 } else { 0 };
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut out, "general.architecture", arch);
    push_kv_str(&mut out, "general.name", "synthetic-encoder");
    push_kv_u32(&mut out, "general.pooling_type", pooling_type_u32);
    push_kv_u32(&mut out, &format!("{}.block_count", arch), layers as u32);
    push_kv_u32(&mut out, &format!("{}.embedding_length", arch), d_model as u32);
    push_kv_u32(&mut out, &format!("{}.feed_forward_length", arch), d_ffn as u32);
    push_kv_u32(&mut out, &format!("{}.attention.head_count", arch), n_heads as u32);
    if emit_head_count_kv {
        push_kv_u32(&mut out, &format!("{}.attention.head_count_kv", arch), n_kv_heads as u32);
    }
    push_kv_u32(&mut out, &format!("{}.context_length", arch), 64u32);
    let eps_key = if use_rms_eps_kv {
        format!("{}.attention.layer_norm_rms_epsilon", arch)
    } else {
        format!("{}.attention.layer_norm_epsilon", arch)
    };
    push_kv_f32(&mut out, &eps_key, 1e-12);
    if gelu_tanh {
        push_kv_str(&mut out, "general.hidden_act", "gelu_pytorch_tanh");
    }
    push_kv_str(&mut out, "tokenizer.ggml.model", "bert");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }
    push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 101);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 102);

    for sp in &specs {
        push_str(&mut out, &sp.name);
        out.extend_from_slice(&(sp.dims.len() as u32).to_le_bytes());
        for &d in &sp.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&sp.type_id.to_le_bytes());
        out.extend_from_slice(&sp.rel_offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_base = out.len();
    let total_data = specs.last().map(|s| s.rel_offset as usize + s.data.len()).unwrap_or(0);
    out.resize(data_base + total_data, 0);
    for sp in &specs {
        let start = data_base + sp.rel_offset as usize;
        out[start..start + sp.data.len()].copy_from_slice(&sp.data);
    }
    let mut f = std::fs::File::create(path).expect("create custom encoder gguf");
    f.write_all(&out).expect("write custom encoder gguf");
}


pub(super) fn build_synthetic_rerank_gguf(path: &Path, truncated_output_head: bool) {
    use geru_rt::quant::f32_to_f16;
    use std::io::Write;
    let d_model = 128usize;
    let d_ffn = 384usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 32usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let layers = 2usize;
    let vocab_size = 260usize; // 0..255 bytes + 256="yes", 257="no", 258="bos", 259="eos"
    let head_rows = if truncated_output_head { 100usize } else { vocab_size };

    let mut out = Vec::<u8>::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let tokens: Vec<String> = (0..vocab_size)
        .map(|i| match i {
            256 => "yes".to_string(),
            257 => "no".to_string(),
            258 => "<|im_start|>".to_string(),
            259 => "<|im_end|>".to_string(),
            b => char::from_u32(if (33..=126).contains(&b) { b as u32 } else { (b as u32) + 256 })
                .unwrap()
                .to_string(),
        })
        .collect();

    struct RerankTensor {
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        rel_offset: u64,
        data: Vec<u8>,
    }
    let make_f16 = |n: usize, seed: f32| -> Vec<u8> {
        let mut b = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i as f32) * 0.113 + seed * 1.37).sin() * 0.12;
            b.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        b
    };
    let make_f32_ones = |n: usize, val: f32| -> Vec<u8> {
        let mut b = Vec::with_capacity(n * 4);
        for i in 0..n {
            let x = val + ((i as f32) * 0.05).sin() * 0.05;
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };

    let mut specs = Vec::<RerankTensor>::new();
    let mut cur_off = 0u64;
    let mut push_t = |name: String, dims: Vec<u64>, type_id: u32, data: Vec<u8>| {
        let aligned = (cur_off + 31) & !31;
        cur_off = aligned + data.len() as u64;
        specs.push(RerankTensor {
            name,
            dims,
            type_id,
            rel_offset: aligned,
            data,
        });
    };

    push_t("token_embd.weight".into(), vec![d_model as u64, vocab_size as u64], 1, make_f16(vocab_size * d_model, 0.2));
    push_t("output_norm.weight".into(), vec![d_model as u64], 0, make_f32_ones(d_model, 1.0));
    // Distinct yes (row 256) vs no (row 257) head rows so calibrated scores diverge strongly from 0.5.
    let mut head_bytes = make_f16(head_rows * d_model, 0.3);
    if !truncated_output_head {
        for c in 0..d_model {
            let y_b = f32_to_f16(0.15 + ((c as f32) * 0.07).sin() * 0.05).to_le_bytes();
            let n_b = f32_to_f16(-0.15 - ((c as f32) * 0.07).cos() * 0.05).to_le_bytes();
            head_bytes[(256 * d_model + c) * 2..(256 * d_model + c) * 2 + 2].copy_from_slice(&y_b);
            head_bytes[(257 * d_model + c) * 2..(257 * d_model + c) * 2 + 2].copy_from_slice(&n_b);
        }
    }
    push_t("output.weight".into(), vec![d_model as u64, head_rows as u64], 1, head_bytes);

    for l in 0..layers {
        let s = (l + 1) as f32 * 0.5;
        push_t(format!("blk.{}.attn_norm.weight", l), vec![d_model as u64], 0, make_f32_ones(d_model, 1.0));
        push_t(format!("blk.{}.attn_q.weight", l), vec![d_model as u64, q_dim as u64], 1, make_f16(q_dim * d_model, s + 0.1));
        push_t(format!("blk.{}.attn_k.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16(kv_dim * d_model, s + 0.2));
        push_t(format!("blk.{}.attn_v.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16(kv_dim * d_model, s + 0.3));
        push_t(format!("blk.{}.attn_q_norm.weight", l), vec![head_dim as u64], 0, make_f32_ones(head_dim, 1.0));
        push_t(format!("blk.{}.attn_k_norm.weight", l), vec![head_dim as u64], 0, make_f32_ones(head_dim, 1.0));
        push_t(format!("blk.{}.attn_output.weight", l), vec![q_dim as u64, d_model as u64], 1, make_f16(q_dim * d_model, s + 0.4));
        push_t(format!("blk.{}.ffn_norm.weight", l), vec![d_model as u64], 0, make_f32_ones(d_model, 1.0));
        push_t(format!("blk.{}.ffn_gate.weight", l), vec![d_model as u64, d_ffn as u64], 1, make_f16(d_ffn * d_model, s + 0.5));
        push_t(format!("blk.{}.ffn_up.weight", l), vec![d_model as u64, d_ffn as u64], 1, make_f16(d_ffn * d_model, s + 0.6));
        push_t(format!("blk.{}.ffn_down.weight", l), vec![d_ffn as u64, d_model as u64], 1, make_f16(d_model * d_ffn, s + 0.7));
    }

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&14u64.to_le_bytes());
    push_kv_str(&mut out, "general.architecture", "qwen3");
    push_kv_str(&mut out, "general.name", "synthetic-reranker");
    push_kv_u32(&mut out, "qwen3.block_count", layers as u32);
    push_kv_u32(&mut out, "qwen3.embedding_length", d_model as u32);
    push_kv_u32(&mut out, "qwen3.feed_forward_length", d_ffn as u32);
    push_kv_u32(&mut out, "qwen3.attention.head_count", n_heads as u32);
    push_kv_u32(&mut out, "qwen3.attention.head_count_kv", n_kv_heads as u32);
    push_kv_u32(&mut out, "qwen3.attention.key_length", head_dim as u32);
    push_kv_f32(&mut out, "qwen3.rope.freq_base", 1_000_000.0);
    push_kv_f32(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32(&mut out, "qwen3.context_length", 512);
    push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 259);

    for sp in &specs {
        push_str(&mut out, &sp.name);
        out.extend_from_slice(&(sp.dims.len() as u32).to_le_bytes());
        for &d in &sp.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&sp.type_id.to_le_bytes());
        out.extend_from_slice(&sp.rel_offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_base = out.len();
    let total_data = specs.last().map(|s| s.rel_offset as usize + s.data.len()).unwrap_or(0);
    out.resize(data_base + total_data, 0);
    for sp in &specs {
        let start = data_base + sp.rel_offset as usize;
        out[start..start + sp.data.len()].copy_from_slice(&sp.data);
    }
    let mut f = std::fs::File::create(path).expect("create synthetic rerank gguf");
    f.write_all(&out).expect("write synthetic rerank gguf");
}


pub(super) fn build_synthetic_encoder_gguf(
    path: &Path,
    post_norm: bool,
    with_output_norm: bool,
    gelu_tanh: bool,
) {
    use std::io::Write;
    let d_model = 128usize;
    let d_ffn = 256usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let layers = 2usize;
    let vocab_size = 128usize;
    let max_pos = 64usize;

    let mut out = Vec::<u8>::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(if v { 1 } else { 0 });
    };

    let tokens: Vec<String> = (0..vocab_size)
        .map(|i| if i == 101 { "[CLS]".to_string() } else if i == 102 { "[SEP]".to_string() } else { format!("tok_{}", i) })
        .collect();

    struct EncTensorSpec {
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        rel_offset: u64,
        data: Vec<u8>,
    }
    let mut specs: Vec<EncTensorSpec> = Vec::new();
    let mut running = 0u64;
    let make_f32_bytes = |n: usize, seed: f32, is_gamma: bool| -> Vec<u8> {
        let mut b = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = if is_gamma {
                0.9f32 + 0.15f32 * ((i as f32 + seed) * 0.23).sin()
            } else {
                0.08f32 * ((i as f32 + seed) * 0.31).sin()
            };
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };
    let make_f16_bytes = |n: usize, seed: f32| -> Vec<u8> {
        let mut b = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i as f32 * 0.137 + seed).sin()) * 0.2).clamp(-1.0, 1.0);
            b.extend_from_slice(&geru_rt::quant::f32_to_f16(v).to_le_bytes());
        }
        b
    };
    let mut push_t = |name: String, dims: Vec<u64>, type_id: u32, data: Vec<u8>| {
        let aligned = (running + 31) & !31;
        running = aligned + data.len() as u64;
        specs.push(EncTensorSpec {
            name,
            dims,
            type_id,
            rel_offset: aligned,
            data,
        });
    };

    push_t("token_embd.weight".into(), vec![d_model as u64, vocab_size as u64], 1, make_f16_bytes(d_model * vocab_size, 1.1));
    push_t("position_embd.weight".into(), vec![d_model as u64, max_pos as u64], 0, make_f32_bytes(d_model * max_pos, 2.3, false));
    push_t("token_types.weight".into(), vec![d_model as u64, 2], 0, make_f32_bytes(d_model * 2, 7.7, false));
    push_t("token_embd_norm.weight".into(), vec![d_model as u64], 0, make_f32_bytes(d_model, 0.5, true));
    push_t("token_embd_norm.bias".into(), vec![d_model as u64], 0, make_f32_bytes(d_model, 1.9, false));
    if with_output_norm {
        push_t("output_norm.weight".into(), vec![d_model as u64], 0, make_f32_bytes(d_model, 3.1, true));
        push_t("output_norm.bias".into(), vec![d_model as u64], 0, make_f32_bytes(d_model, 4.2, false));
    }

    for l in 0..layers {
        let s = (l + 1) as f32 * 5.0;
        push_t(format!("blk.{}.attn_norm.weight", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 0.1, true));
        push_t(format!("blk.{}.attn_norm.bias", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 0.2, false));
        push_t(format!("blk.{}.attn_q.weight", l), vec![d_model as u64, q_dim as u64], 1, make_f16_bytes(d_model * q_dim, s + 1.0));
        push_t(format!("blk.{}.attn_q.bias", l), vec![q_dim as u64], 0, make_f32_bytes(q_dim, s + 1.1, false));
        push_t(format!("blk.{}.attn_k.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16_bytes(d_model * kv_dim, s + 1.2));
        push_t(format!("blk.{}.attn_k.bias", l), vec![kv_dim as u64], 0, make_f32_bytes(kv_dim, s + 1.3, false));
        push_t(format!("blk.{}.attn_v.weight", l), vec![d_model as u64, kv_dim as u64], 1, make_f16_bytes(d_model * kv_dim, s + 1.4));
        push_t(format!("blk.{}.attn_v.bias", l), vec![kv_dim as u64], 0, make_f32_bytes(kv_dim, s + 1.5, false));
        push_t(format!("blk.{}.attn_output.weight", l), vec![q_dim as u64, d_model as u64], 1, make_f16_bytes(q_dim * d_model, s + 1.6));
        push_t(format!("blk.{}.attn_output.bias", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 1.7, false));
        push_t(format!("blk.{}.ffn_norm.weight", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 2.1, true));
        push_t(format!("blk.{}.ffn_norm.bias", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 2.2, false));
        push_t(format!("blk.{}.ffn_up.weight", l), vec![d_model as u64, d_ffn as u64], 1, make_f16_bytes(d_model * d_ffn, s + 2.3));
        push_t(format!("blk.{}.ffn_up.bias", l), vec![d_ffn as u64], 0, make_f32_bytes(d_ffn, s + 2.4, false));
        push_t(format!("blk.{}.ffn_down.weight", l), vec![d_ffn as u64, d_model as u64], 1, make_f16_bytes(d_ffn * d_model, s + 2.5));
        push_t(format!("blk.{}.ffn_down.bias", l), vec![d_model as u64], 0, make_f32_bytes(d_model, s + 2.6, false));
    }

    let kv_count = 16u64;
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut out, "general.architecture", "bert");
    push_kv_u32(&mut out, "bert.block_count", layers as u32);
    push_kv_u32(&mut out, "bert.embedding_length", d_model as u32);
    push_kv_u32(&mut out, "bert.feed_forward_length", d_ffn as u32);
    push_kv_u32(&mut out, "bert.attention.head_count", n_heads as u32);
    push_kv_u32(&mut out, "bert.attention.head_count_kv", n_kv_heads as u32);
    push_kv_u32(&mut out, "bert.attention.key_length", head_dim as u32);
    push_kv_f32(&mut out, "bert.attention.layer_norm_epsilon", 1e-12);
    push_kv_u32(&mut out, "bert.context_length", max_pos as u32);
    push_kv_u32(&mut out, "bert.pooling_type", 1); // Mean pooling
    push_kv_bool(&mut out, "bert.use_layer_norm", true);
    push_kv_bool(&mut out, "bert.post_norm", post_norm);
    push_kv_bool(&mut out, "bert.attention.causal", false);
    push_kv_u32(&mut out, "general.alignment", 32);
    push_kv_str(&mut out, "tokenizer.ggml.model", "bert");
    // tokenizer.ggml.tokens array
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    out.extend_from_slice(&8u32.to_le_bytes()); // STRING
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }

    if gelu_tanh {
        // Re-encode with 17 KVs if `gelu_tanh` needed: patch kv_count at byte offset 16..24
        let prev_kvc = u64::from_le_bytes(out[16..24].try_into().unwrap());
        out[16..24].copy_from_slice(&(prev_kvc + 1).to_le_bytes());
        push_kv_bool(&mut out, "bert.ffn_glu_tanh", true);
    }

    for sp in &specs {
        push_str(&mut out, &sp.name);
        out.extend_from_slice(&(sp.dims.len() as u32).to_le_bytes());
        for &d in &sp.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&sp.type_id.to_le_bytes());
        out.extend_from_slice(&sp.rel_offset.to_le_bytes());
    }

    let aligned_hdr = (out.len() + 31) & !31;
    out.resize(aligned_hdr, 0);
    let data_base = out.len();
    for sp in &specs {
        let target_len = data_base + sp.rel_offset as usize;
        if out.len() < target_len {
            out.resize(target_len, 0);
        }
        out.extend_from_slice(&sp.data);
    }
    let mut f = std::fs::File::create(path).expect("create synthetic encoder gguf");
    f.write_all(&out).expect("write synthetic encoder gguf");
}


#[allow(clippy::too_many_arguments)]
pub(super) fn build_custom_causal_bf16_gguf(
    path: &Path,
    d_model: usize,
    d_ffn: usize,
    layers: usize,
    include_ffn_gate: bool,
    include_ffn_down_bias: bool,
) {
    use geru_rt::quant::{f32_to_bf16, f32_to_f16};
    use std::io::Write;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = d_model / n_heads;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = 128usize;

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("tok_{}", i)).collect();

    struct CustomCausalTensor {
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        rel_offset: u64,
        data: Vec<u8>,
    }

    let make_f32_vec = |n: usize, seed: f32| -> Vec<f32> {
        let s_bits = seed.to_bits();
        (0..n)
            .map(|i| {
                let mut h = (i as u32)
                    .wrapping_mul(747796405)
                    .wrapping_add(s_bits.wrapping_mul(2891336453));
                h = ((h >> ((h >> 28).wrapping_add(4))) ^ h).wrapping_mul(277803737);
                h ^= h >> 22;
                let u = ((h & 0xFFFF) as f32) / 32767.5 - 1.0;
                u * 0.25
            })
            .collect()
    };
    let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let f16_vec_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 2);
        for &x in v {
            b.extend_from_slice(&f32_to_f16(x).to_le_bytes());
        }
        b
    };
    let bf16_vec_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 2);
        for &x in v {
            b.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
        }
        b
    };

    let mut specs = Vec::<CustomCausalTensor>::new();
    let mut cur_off = 0u64;
    let mut push_t = |name: String, dims: Vec<u64>, type_id: u32, data: Vec<u8>| {
        let aligned = (cur_off + 31) & !31;
        cur_off = aligned + data.len() as u64;
        specs.push(CustomCausalTensor {
            name,
            dims,
            type_id,
            rel_offset: aligned,
            data,
        });
    };

    // BF16 token embeddings (type_id = 30) so `stage_chunked_tokens_to_x_bda` exercises BF16 path.
    push_t(
        "token_embd.weight".into(),
        vec![d_model as u64, vocab_size as u64],
        30,
        bf16_vec_to_bytes(&make_f32_vec(vocab_size * d_model, 0.11)),
    );
    push_t(
        "output_norm.weight".into(),
        vec![d_model as u64],
        0,
        f32_to_bytes(&vec![1.05f32; d_model]),
    );
    push_t(
        "output.weight".into(),
        vec![d_model as u64, vocab_size as u64],
        1,
        f16_vec_to_bytes(&make_f32_vec(vocab_size * d_model, 0.19)),
    );

    for l in 0..layers {
        let s = (l + 1) as f32 * 0.7;
        push_t(format!("blk.{}.attn_norm.weight", l), vec![d_model as u64], 0, f32_to_bytes(&vec![1.0 + 0.05 * l as f32; d_model]));
        push_t(format!("blk.{}.attn_q.weight", l), vec![d_model as u64, q_dim as u64], 1, f16_vec_to_bytes(&make_f32_vec(q_dim * d_model, s + 1.0)));
        push_t(format!("blk.{}.attn_k.weight", l), vec![d_model as u64, kv_dim as u64], 1, f16_vec_to_bytes(&make_f32_vec(kv_dim * d_model, s + 1.2)));
        push_t(format!("blk.{}.attn_v.weight", l), vec![d_model as u64, kv_dim as u64], 1, f16_vec_to_bytes(&make_f32_vec(kv_dim * d_model, s + 1.4)));
        push_t(format!("blk.{}.attn_q_norm.weight", l), vec![head_dim as u64], 0, f32_to_bytes(&vec![1.0f32; head_dim]));
        push_t(format!("blk.{}.attn_k_norm.weight", l), vec![head_dim as u64], 0, f32_to_bytes(&vec![1.0f32; head_dim]));
        push_t(format!("blk.{}.attn_output.weight", l), vec![q_dim as u64, d_model as u64], 1, f16_vec_to_bytes(&make_f32_vec(q_dim * d_model, s + 1.6)));
        push_t(format!("blk.{}.ffn_norm.weight", l), vec![d_model as u64], 0, f32_to_bytes(&vec![0.95 + 0.05 * l as f32; d_model]));
        if include_ffn_gate {
            push_t(format!("blk.{}.ffn_gate.weight", l), vec![d_model as u64, d_ffn as u64], 1, f16_vec_to_bytes(&make_f32_vec(d_ffn * d_model, s + 2.0)));
        }
        push_t(format!("blk.{}.ffn_up.weight", l), vec![d_model as u64, d_ffn as u64], 1, f16_vec_to_bytes(&make_f32_vec(d_ffn * d_model, s + 2.2)));
        push_t(format!("blk.{}.ffn_down.weight", l), vec![d_ffn as u64, d_model as u64], 1, f16_vec_to_bytes(&make_f32_vec(d_model * d_ffn, s + 2.4)));
        if include_ffn_down_bias {
            let bias: Vec<f32> = (0..d_model)
                .map(|i| 0.65 + ((i as f32) * 0.23 + s).sin() * 0.45)
                .collect();
            push_t(format!("blk.{}.ffn_down.bias", l), vec![d_model as u64], 0, f32_to_bytes(&bias));
        }
    }

    let kv_count = 13u64;
    let mut out = Vec::<u8>::new();
    out.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF magic
    out.extend_from_slice(&3u32.to_le_bytes()); // v3
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut out, "general.architecture", "qwen3");
    push_kv_u32(&mut out, "qwen3.block_count", layers as u32);
    push_kv_u32(&mut out, "qwen3.embedding_length", d_model as u32);
    push_kv_u32(&mut out, "qwen3.feed_forward_length", d_ffn as u32);
    push_kv_u32(&mut out, "qwen3.attention.head_count", n_heads as u32);
    push_kv_u32(&mut out, "qwen3.attention.head_count_kv", n_kv_heads as u32);
    push_kv_u32(&mut out, "qwen3.attention.key_length", head_dim as u32);
    push_kv_f32(&mut out, "qwen3.rope.freq_base", 10000.0);
    push_kv_u32(&mut out, "qwen3.context_length", 2048);
    push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for tok in &tokens {
        push_str(&mut out, tok);
    }
    push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 126);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 127);

    for t in &specs {
        push_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.type_id.to_le_bytes());
        out.extend_from_slice(&t.rel_offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_base = out.len();
    out.resize(data_base + cur_off as usize, 0);
    for t in &specs {
        let start = data_base + t.rel_offset as usize;
        out[start..start + t.data.len()].copy_from_slice(&t.data);
    }

    let mut f = std::fs::File::create(path).expect("create causal gguf");
    f.write_all(&out).expect("write causal gguf");
}

