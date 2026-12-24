// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unit tests for the GeruEngine forward pass, norms, and quantization helpers.

use super::*;
use std::path::Path;
use crate::error::GeruError;
use crate::scratchpad::EphemeralKvScratchpad;
use super::config::{enc_globals_f32_elems, estimate_pinned_norms_ram_bytes};
#[cfg(target_arch = "x86_64")]
use super::config::{split_normed_for_hm_bf16};
use super::encoder::{extract_2d_f32_table};
use crate::types::{GgmlType, TensorDesc};

#[test]
fn test_extract_gamma_from_bytes_norm_plus_one_folding() {
    let raw_weights = [0.25f32, -0.5f32, 0.0f32, 1.5f32];
    let mut bytes = Vec::with_capacity(raw_weights.len() * 4);
    for &w in &raw_weights {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let desc = Some(TensorDesc {
        name: "blk.0.attn_norm.weight".to_string(),
        dims: vec![4],
        n_dims: 1,
        ggml_type: GgmlType::F32,
        rel_offset: 0,
        abs_file_offset: 0,
        byte_len: bytes.len() as u64,
    });

    let gamma_standard = extract_gamma_from_bytes(&bytes, &desc, 4, false);
    assert_eq!(gamma_standard, vec![0.25, -0.5, 0.0, 1.5]);

    let gamma_plus_one = extract_gamma_from_bytes(&bytes, &desc, 4, true);
    assert_eq!(gamma_plus_one, vec![1.25, 0.5, 1.0, 2.5]);
}

#[test]
fn gpu_open_skips_unused_cpu_scratchpad_and_attn_proj() {
    let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        return;
    }
    let cfg = EngineConfig {
        device: DevicePreference::Gpu,
        ..Default::default()
    };
    let Ok(engine) = GeruEngine::open(&model_path, cfg) else {
        return;
    };
    assert_eq!(engine.scratchpad.max_seq_len, 0);
    assert_eq!(engine.scratchpad.hidden.capacity(), 0);
    assert_eq!(engine.scratchpad.k_cache.capacity(), 0);
    assert_eq!(engine.scratchpad.v_cache.capacity(), 0);
    assert_eq!(engine.scratchpad.normed.capacity(), 0);
    assert_eq!(engine.scratchpad.q_buf.capacity(), 0);
    assert_eq!(engine.scratchpad.attn_out.capacity(), 0);
    assert_eq!(engine.attn_proj.capacity(), 0);
}

#[test]
fn cpu_bounded_layers_on_gpu_geru_bounds_cache_and_preserves_parity() {
    let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        return;
    }
    let mut eng_all = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open CPU auto on .geru");
    let (emb_all, _) = eng_all
        .embed("Bounded CPU residency parity verification prompt.")
        .expect("embed CPU auto");
    let plan_all = eng_all
        .cpu_residency_plan()
        .expect("CPU residency plan present")
        .clone();
    let layer_bytes: Vec<u64> = eng_all
        .model
        .layers
        .iter()
        .map(|l| {
            eng_all
                .requant_cache
                .as_ref()
                .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                .unwrap_or(l.total_bytes as u64)
        })
        .collect();
    let cap_mb = crate::budget::budget_mb_for_target_cpu_layers(
        &layer_bytes,
        plan_all.fixed_overhead_bytes,
        2,
        2,
    );
    drop(eng_all);

    let mut eng_l2 = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(cap_mb),
            ..Default::default()
        },
    )
    .expect("open CPU bounded MiB on .geru");
    let plan_l2 = eng_l2.cpu_residency_plan().expect("bounded plan");
    assert!(!plan_l2.is_full_resident);
    assert_eq!(plan_l2.resident_layer_cap, 2);

    let rq = eng_l2.requant_cache.as_ref().expect("standalone .geru cache");
    let (eager_rq, eager_bq, lazy_specs) = rq.view_and_spec_counts();
    assert_eq!(eager_rq, 0, "expected 0 eager GpuTcI8Row heap repacks");
    assert_eq!(eager_bq, 0, "expected 0 eager GpuTcI8Group128 heap repacks");
    assert!(
        rq.unified_view_count() > 0 || lazy_specs > 0,
        "expected zero-copy unified_views or deferred gpu_tc_cpu_specs"
    );

    let (emb_l2, _) = eng_l2
        .embed("Bounded CPU residency parity verification prompt.")
        .expect("embed CPU bounded 2-layer MiB");

    let resident_entries = eng_l2.mmap.rowq8_cache_entry_count();
    assert!(
        resident_entries <= 2,
        "bounded 2-layer MiB exceeded resident layer cache cap: {}",
        resident_entries
    );

    let a = &emb_all.fp32;
    let b = &emb_l2.fp32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos >= 0.99999,
        "bounded CPU layers=2 vs all cosine drifted: {}",
        cos
    );
}

fn write_minimal_test_geru_with_layout(path: &Path, layout: Option<&str>) {
    use std::collections::BTreeMap;
    use geru_format::{
        GeneralMetadataSpec, GeruKvValue, GeruStreamingWriter, GeruTensorPlan,
        ModalityDomain, StorageEncoding, TensorRole, TextModalitySpec, TokenizerMetadataSpec,
        FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
    };

    let d_model = 64usize;
    let d_ffn = 128usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 32usize;
    let vocab_size = 8usize;

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-layout-guard".to_string(),
        task: "embedding".to_string(),
        source_format: "safetensors_bf16".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: 1,
        head_count: n_heads as u32,
        kv_head_count: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_size: d_ffn as u32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 256,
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
        tokens: vec![
            "a".into(),
            "b".into(),
            "c".into(),
            "d".into(),
            "e".into(),
            "f".into(),
            "g".into(),
            "<|endoftext|>".into(),
        ],
        merges: Vec::new(),
        token_types: vec![1, 1, 1, 1, 1, 1, 1, 3],
        scores: Vec::new(),
        bos_token_id: Some(7),
        eos_token_id: Some(7),
        unk_token_id: None,
        pad_token_id: Some(7),
        add_bos: false,
        add_eos: true,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(vocab_size as u32));
    if let Some(tag) = layout {
        kv.insert(
            geru_format::keys::GERU_LAYOUT.to_string(),
            GeruKvValue::String(tag.to_string()),
        );
    }

    let ones_f32 = |n: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    };
    let rowq8_zeros = |in_d: usize, out_d: usize| -> Vec<u8> {
        vec![0u8; crate::requant::rowq8_payload_len_checked(in_d, out_d).unwrap()]
    };
    let blockq8_zeros = |in_d: usize, out_d: usize| -> Vec<u8> {
        vec![0u8; crate::requant::q8_0_payload_len_checked(in_d, out_d).unwrap()]
    };

    let specs: Vec<(String, ModalityDomain, TensorRole, i32, StorageEncoding, Vec<u64>, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::BF16,
            vec![d_model as u64, vocab_size as u64],
            vec![0u8; d_model * vocab_size * 2],
        ),
        (
            "output_norm.weight".into(),
            ModalityDomain::SharedGlobal,
            TensorRole::OutputNorm,
            -1,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnNorm,
            0,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_q_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnQNorm,
            0,
            StorageEncoding::F32,
            vec![head_dim as u64],
            ones_f32(head_dim),
        ),
        (
            "blk.0.attn_k_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnKNorm,
            0,
            StorageEncoding::F32,
            vec![head_dim as u64],
            ones_f32(head_dim),
        ),
        (
            "blk.0.ffn_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnNorm,
            0,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_q.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnQ,
            0,
            StorageEncoding::Rowq8TetradU8F32,
            vec![d_model as u64, d_model as u64],
            rowq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_k.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnK,
            0,
            StorageEncoding::Rowq8TetradU8F32,
            vec![d_model as u64, d_model as u64],
            rowq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_v.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnV,
            0,
            StorageEncoding::Rowq8TetradU8F32,
            vec![d_model as u64, d_model as u64],
            rowq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_output.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnOut,
            0,
            StorageEncoding::Rowq8TetradU8F32,
            vec![d_model as u64, d_model as u64],
            rowq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.ffn_gate.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnGate,
            0,
            StorageEncoding::Blockq8TetradU8F16,
            vec![d_model as u64, d_ffn as u64],
            blockq8_zeros(d_model, d_ffn),
        ),
        (
            "blk.0.ffn_up.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnUp,
            0,
            StorageEncoding::Blockq8TetradU8F16,
            vec![d_model as u64, d_ffn as u64],
            blockq8_zeros(d_model, d_ffn),
        ),
        (
            "blk.0.ffn_down.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnDown,
            0,
            StorageEncoding::Rowq8TetradU8F32,
            vec![d_ffn as u64, d_model as u64],
            rowq8_zeros(d_ffn, d_model),
        ),
    ];

    let plans: Vec<GeruTensorPlan> = specs
        .iter()
        .map(|(name, modality, role, layer_index, encoding, shape, _)| GeruTensorPlan {
            name: name.clone(),
            modality: *modality,
            role: *role,
            layer_index: *layer_index,
            encoding: *encoding,
            shape: shape.clone(),
        })
        .collect();

    let mut writer = GeruStreamingWriter::begin(
        path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
        MODALITY_TEXT,
        [0x5A; 32],
        &kv,
        &plans,
    )
    .expect("begin minimal .geru");
    for (name, _, _, _, _, _, payload) in &specs {
        writer
            .write_next_tensor(name, payload)
            .expect("write minimal .geru tensor");
    }
    writer.finish().expect("finish minimal .geru");
}

#[test]
fn no_fast_per_row_flag_conflicts_and_effective_helper() {
    let mut cfg = EngineConfig::default();
    assert!(!cfg.no_fast_per_row);
    assert!(cfg.validate_flags().is_ok());

    cfg.no_fast_per_row = true;
    assert!(cfg.validate_flags().is_ok());
    assert!(!cfg.effective_fast_per_row());
    assert!(!cfg.effective_smooth_wdown());

    cfg.fast_per_row = true;
    let err = cfg.validate_flags().unwrap_err();
    match err {
        GeruError::InvalidConfig(msg) => assert!(msg.contains("--no-fast-per-row")),
        other => panic!("expected InvalidConfig, got {:?}", other),
    }

    cfg.fast_per_row = false;
    cfg.fast_per_row_smooth_wdown = true;
    let err = cfg.validate_flags().unwrap_err();
    match err {
        GeruError::InvalidConfig(msg) => assert!(msg.contains("--fast-per-row-smooth-wdown")),
        other => panic!("expected InvalidConfig, got {:?}", other),
    }
}

#[test]
fn geru_layout_validation_and_engine_open_compatibility() {
    let p = Path::new("synthetic_dummy.geru");

    let missing = validate_container_layout_compat(None, true, p).unwrap_err();
    match missing {
        GeruError::InvalidConfig(msg) => {
            assert!(msg.contains("geru-pack convert"), "msg={msg}");
        }
        other => panic!("expected InvalidConfig, got {:?}", other),
    }
    assert_eq!(
        validate_container_layout_compat(
            Some(&geru_format::GeruKvValue::String(
                geru_format::LAYOUT_GROUP128_STRICT.to_string()
            )),
            true,
            p,
        )
        .unwrap()
        .as_str(),
        geru_format::LAYOUT_GROUP128_STRICT
    );

    let conflict = validate_container_layout_compat(
        Some(&geru_format::GeruKvValue::String(
            geru_format::LAYOUT_UNIFIED_FAST_ROW.to_string(),
        )),
        true,
        p,
    )
    .unwrap_err();
    match conflict {
        GeruError::InvalidConfig(msg) => {
            assert!(msg.contains("unified_fast_row"));
            assert!(msg.contains("geru-pack convert <src> --no-fast-per-row -o <out.geru>"));
        }
        other => panic!("expected InvalidConfig, got {:?}", other),
    }

    let bad_val = validate_container_layout_compat(
        Some(&geru_format::GeruKvValue::String("unknown_layout".to_string())),
        false,
        p,
    )
    .unwrap_err();
    match bad_val {
        GeruError::InvalidConfig(msg) => assert!(msg.contains("unknown_layout")),
        other => panic!("expected InvalidConfig, got {:?}", other),
    }

    let base = std::env::temp_dir().join(format!("geru_layout_guard_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&base);
    let p_fast = base.join("unified.geru");
    let p_strict = base.join("strict.geru");
    let p_legacy = base.join("legacy.geru");
    let p_bad = base.join("bad.geru");

    write_minimal_test_geru_with_layout(&p_fast, Some(geru_format::LAYOUT_UNIFIED_FAST_ROW));
    write_minimal_test_geru_with_layout(&p_strict, Some(geru_format::LAYOUT_GROUP128_STRICT));
    write_minimal_test_geru_with_layout(&p_legacy, None);
    write_minimal_test_geru_with_layout(&p_bad, Some("legacy_unknown_v99"));

    // unified_fast_row + --no-fast-per-row -> InvalidConfig with exact guidance
    match GeruEngine::open(
        &p_fast,
        EngineConfig {
            device: DevicePreference::Cpu,
            no_fast_per_row: true,
            ..Default::default()
        },
    ) {
        Err(GeruError::InvalidConfig(msg)) => {
            assert!(msg.contains("unified_fast_row"));
            assert!(msg.contains("geru-pack convert <src> --no-fast-per-row -o <out.geru>"));
        }
        Ok(_) => panic!("expected Err(InvalidConfig), got Ok"),
        Err(other) => panic!("expected InvalidConfig, got {:?}", other),
    }

    // group128_strict + --no-fast-per-row -> Ok
    assert!(GeruEngine::open(
        &p_strict,
        EngineConfig {
            device: DevicePreference::Cpu,
            no_fast_per_row: true,
            ..Default::default()
        },
    )
    .is_ok());

    // legacy missing geru.layout -> rejected immediately with geru-pack convert instructions
    match GeruEngine::open(
        &p_legacy,
        EngineConfig {
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    ) {
        Err(GeruError::InvalidConfig(msg)) => {
            assert!(msg.contains("geru-pack convert"), "msg={msg}");
        }
        Ok(_) => panic!("expected Err(InvalidConfig) for missing geru.layout"),
        Err(other) => panic!("expected InvalidConfig, got {:?}", other),
    }

    // unrecognized geru.layout -> rejected immediately even without --no-fast-per-row
    match GeruEngine::open(
        &p_bad,
        EngineConfig {
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    ) {
        Err(GeruError::InvalidConfig(msg)) => assert!(msg.contains("legacy_unknown_v99")),
        Ok(_) => panic!("expected Err(InvalidConfig) for unknown geru.layout"),
        Err(other) => panic!("expected InvalidConfig, got {:?}", other),
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn hm_bf16_scratchpad_normed_split_succeeds_for_harrier_and_qwen3() {
    // Harrier-0.6B and Qwen3-4B geometries at seq_len in {32, 512} (plus unaligned 63 -> 64).
    let geometries = [
        ("harrier-0.6b", 1024usize, 3072usize, 16usize, 8usize, 128usize),
        ("qwen3-4b", 2560usize, 9728usize, 32usize, 8usize, 128usize),
    ];
    for (name, d_model, d_ffn, n_heads, n_kv_heads, head_dim) in geometries {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        // GPU-only empty scratchpad starts at 0 bytes; grows lazily on CPU demand.
        let mut sp = EphemeralKvScratchpad::empty_with_dims(
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        assert_eq!(sp.normed.capacity(), 0);

        for req_tokens in [32usize, 63usize, 512usize] {
            if req_tokens > sp.max_seq_len {
                sp = EphemeralKvScratchpad::new(
                    req_tokens.next_power_of_two(),
                    d_model,
                    d_ffn,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                );
            }
            sp.ensure_normed_capacity(req_tokens);
            assert!(
                sp.normed.len() >= req_tokens * d_model,
                "{name} req={req_tokens}: normed too small for standard RMSNorm"
            );
            assert!(
                split_normed_for_hm_bf16(&mut sp.normed, req_tokens, req_tokens, q_dim, kv_dim)
                    .is_some(),
                "{name} req={req_tokens}: full-sequence HM-BF16 split unexpectedly returned None"
            );
            assert!(
                split_normed_for_hm_bf16(&mut sp.normed, 1, req_tokens, q_dim, kv_dim)
                    .is_some(),
                "{name} req={req_tokens}: sliced final-layer HM-BF16 split unexpectedly returned None"
            );
        }
    }
}

#[test]
fn extract_2d_f32_table_enforces_overflow_and_max_ram_cap() {
    let d_model = 64usize;
    let rows = 512usize; // 512 * 64 * 4 = 128 KiB F32
    let desc = Some(crate::types::TensorDesc {
        name: "position_embd.weight".to_string(),
        dims: vec![d_model as u64, rows as u64],
        n_dims: 2,
        ggml_type: GgmlType::F32,
        rel_offset: 0,
        abs_file_offset: 0,
        byte_len: (rows * d_model * 4) as u64,
    });
    let raw = vec![0u8; rows * d_model * 4];
    // Exceeding 0 MiB cap fails before allocating FP32 table
    assert!(extract_2d_f32_table(&raw, &desc, d_model, Some(0)).is_err());

    // Overflowing rows * d_model fails cleanly
    let huge_desc = Some(crate::types::TensorDesc {
        name: "position_embd.weight".to_string(),
        dims: vec![d_model as u64, u64::MAX],
        n_dims: 2,
        ggml_type: GgmlType::F32,
        rel_offset: 0,
        abs_file_offset: 0,
        byte_len: 0,
    });
    assert!(extract_2d_f32_table(&raw, &huge_desc, d_model, None).is_err());

    // estimate_pinned_norms_ram_bytes accounts for enc_globals
    let enc = PinnedEncoderGlobals {
        output_norm_bias: None,
        token_embd_norm: vec![1.0f32; 64],
        token_embd_norm_bias: None,
        position_embd: vec![0.0f32; 1024],
        position_embd_rows: 16,
        token_types: vec![0.0f32; 128],
        token_types_rows: 2,
    };
    let bytes = estimate_pinned_norms_ram_bytes(&[], &[], enc_globals_f32_elems(&enc));
    assert_eq!(bytes, ((64 + 1024 + 128) * 4) as u64);
}

fn write_minimal_test_geru_d32(path: &Path) {
    use std::collections::BTreeMap;
    use geru_format::{
        GeneralMetadataSpec, GeruKvValue, GeruStreamingWriter, GeruTensorPlan,
        ModalityDomain, StorageEncoding, TensorRole, TextModalitySpec, TokenizerMetadataSpec,
        FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
    };

    let d_model = 32usize;
    let d_ffn = 64usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 16usize;
    let vocab_size = 8usize;

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-d32-mrl".to_string(),
        task: "embedding".to_string(),
        source_format: "safetensors_bf16".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: 1,
        head_count: n_heads as u32,
        kv_head_count: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_size: d_ffn as u32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 256,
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
        tokens: vec![
            "a".into(),
            "b".into(),
            "c".into(),
            "d".into(),
            "e".into(),
            "f".into(),
            "g".into(),
            "<|endoftext|>".into(),
        ],
        merges: Vec::new(),
        token_types: vec![1, 1, 1, 1, 1, 1, 1, 3],
        scores: Vec::new(),
        bos_token_id: Some(7),
        eos_token_id: Some(7),
        unk_token_id: None,
        pad_token_id: Some(7),
        add_bos: false,
        add_eos: true,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(vocab_size as u32));
    kv.insert(
        geru_format::keys::GERU_LAYOUT.to_string(),
        GeruKvValue::String(geru_format::LAYOUT_GROUP128_STRICT.to_string()),
    );

    let ones_f32 = |n: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    };
    let blockq8_zeros = |in_d: usize, out_d: usize| -> Vec<u8> {
        vec![0u8; crate::requant::q8_0_payload_len_checked(in_d, out_d).unwrap()]
    };
    let mut tok_embd = vec![0u8; d_model * vocab_size * 2];
    let one_bf16 = 0x3F80u16.to_le_bytes();
    for r in 0..vocab_size {
        for c in 0..d_model {
            let off = (r * d_model + c) * 2;
            tok_embd[off..off + 2].copy_from_slice(&one_bf16);
        }
    }

    let specs: Vec<(String, ModalityDomain, TensorRole, i32, StorageEncoding, Vec<u64>, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::BF16,
            vec![d_model as u64, vocab_size as u64],
            tok_embd,
        ),
        (
            "output_norm.weight".into(),
            ModalityDomain::SharedGlobal,
            TensorRole::OutputNorm,
            -1,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnNorm,
            0,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_q_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnQNorm,
            0,
            StorageEncoding::F32,
            vec![head_dim as u64],
            ones_f32(head_dim),
        ),
        (
            "blk.0.attn_k_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnKNorm,
            0,
            StorageEncoding::F32,
            vec![head_dim as u64],
            ones_f32(head_dim),
        ),
        (
            "blk.0.ffn_norm.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnNorm,
            0,
            StorageEncoding::F32,
            vec![d_model as u64],
            ones_f32(d_model),
        ),
        (
            "blk.0.attn_q.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnQ,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_model as u64],
            blockq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_k.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnK,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_model as u64],
            blockq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_v.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnV,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_model as u64],
            blockq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.attn_output.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::AttnOut,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_model as u64],
            blockq8_zeros(d_model, d_model),
        ),
        (
            "blk.0.ffn_gate.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnGate,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_ffn as u64],
            blockq8_zeros(d_model, d_ffn),
        ),
        (
            "blk.0.ffn_up.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnUp,
            0,
            StorageEncoding::Q8_0,
            vec![d_model as u64, d_ffn as u64],
            blockq8_zeros(d_model, d_ffn),
        ),
        (
            "blk.0.ffn_down.weight".into(),
            ModalityDomain::TextBackbone,
            TensorRole::FfnDown,
            0,
            StorageEncoding::Q8_0,
            vec![d_ffn as u64, d_model as u64],
            blockq8_zeros(d_ffn, d_model),
        ),
    ];

    let plans: Vec<GeruTensorPlan> = specs
        .iter()
        .map(|(name, modality, role, layer_index, encoding, shape, _)| GeruTensorPlan {
            name: name.clone(),
            modality: *modality,
            role: *role,
            layer_index: *layer_index,
            encoding: *encoding,
            shape: shape.clone(),
        })
        .collect();

    let mut writer = GeruStreamingWriter::begin(
        path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
        MODALITY_TEXT,
        [0x5B; 32],
        &kv,
        &plans,
    )
    .expect("begin d32 .geru");
    for (name, _, _, _, _, _, payload) in &specs {
        writer
            .write_next_tensor(name, payload)
            .expect("write d32 .geru tensor");
    }
    writer.finish().expect("finish d32 .geru");
}

#[test]
fn mrl_dim_respects_embedding_length_below_64() {
    let dir = std::env::temp_dir().join(format!("geru_mrl_d32_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("d32.geru");
    write_minimal_test_geru_d32(&model_path);

    for bad_dim in [0usize, 33usize, 64usize] {
        let err = GeruEngine::open(
            &model_path,
            EngineConfig {
                num_threads: 1,
                device: crate::types::DevicePreference::Cpu,
                no_fast_per_row: true,
                mrl_dim: Some(bad_dim),
                ..Default::default()
            },
        )
        .err()
        .unwrap_or_else(|| panic!("expected open to reject mrl_dim={bad_dim}"));
        assert!(matches!(err, GeruError::InvalidConfig(_)), "got {err:?}");
    }

    let mut engine = GeruEngine::open(
        &model_path,
        EngineConfig {
            num_threads: 1,
            device: crate::types::DevicePreference::Cpu,
            no_fast_per_row: true,
            ..Default::default()
        },
    )
    .expect("open d32 engine");
    assert_eq!(engine.scratchpad.d_model, 64);
    assert_eq!(engine.effective_embedding_length(), 32);

    let pfx = crate::cache::PinnedPrefixKvCache::new("a", &[0], 1, 2, 16);

    for bad_dim in [0usize, 33usize, 64usize] {
        engine.config.mrl_dim = Some(bad_dim);
        assert!(matches!(engine.embed("ab"), Err(GeruError::InvalidConfig(_))));
        assert!(matches!(
            engine.embed_batch_budgeted(vec![vec![]]),
            Err(GeruError::InvalidConfig(_))
        ));
        assert!(matches!(
            engine.embed_with_prefix_cache(&pfx, "cd"),
            Err(GeruError::InvalidConfig(_))
        ));
        assert!(matches!(
            engine.embed_late_chunks(&[]),
            Err(GeruError::InvalidConfig(_))
        ));
    }

    for (mrl_opt, expected_len) in [(None, 32usize), (Some(16usize), 16usize)] {
        engine.config.mrl_dim = mrl_opt;
        let (batch, _) = engine
            .embed_batch_budgeted(vec![vec![]])
            .expect("empty-token batch returns d_mrl zero row");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].dim, expected_len);
        assert_eq!(batch[0].fp32.len(), expected_len);
        assert_eq!(
            engine
                .config
                .mrl_dim
                .unwrap_or_else(|| engine.effective_embedding_length()),
            expected_len
        );
    }

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
