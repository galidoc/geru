use std::io::{Cursor, Write};
use byteorder::{LittleEndian, WriteBytesExt};
use geru_rt::gguf::{GgufMetadata, GgufModel, GgufValue, PoolingType};
use geru_rt::error::GeruError;

fn write_kv<W: std::io::Write>(w: &mut W, key: &str, val_type: u32, write_payload: impl FnOnce(&mut W)) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(val_type).unwrap();
    write_payload(w);
}

#[test]
fn test_all_metadata_types() {
    let mut buffer = Vec::new();
    buffer.extend_from_slice(b"GGUF");
    buffer.write_u32::<LittleEndian>(3).unwrap(); // Version 3
    buffer.write_u64::<LittleEndian>(0).unwrap(); // 0 tensors
    buffer.write_u64::<LittleEndian>(13).unwrap(); // 13 metadata keys

    write_kv(&mut buffer, "u8_val", 0, |w| w.write_u8(42).unwrap());
    write_kv(&mut buffer, "i8_val", 1, |w| w.write_i8(-12).unwrap());
    write_kv(&mut buffer, "u16_val", 2, |w| w.write_u16::<LittleEndian>(1000).unwrap());
    write_kv(&mut buffer, "i16_val", 3, |w| w.write_i16::<LittleEndian>(-500).unwrap());
    write_kv(&mut buffer, "u32_val", 4, |w| w.write_u32::<LittleEndian>(100000).unwrap());
    write_kv(&mut buffer, "i32_val", 5, |w| w.write_i32::<LittleEndian>(-200000).unwrap());
    write_kv(&mut buffer, "f32_val", 6, |w| w.write_f32::<LittleEndian>(std::f32::consts::PI).unwrap());
    write_kv(&mut buffer, "bool_val", 7, |w| w.write_u8(1).unwrap());
    write_kv(&mut buffer, "str_val", 8, |w| {
        let s = "geru_rocks";
        w.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        w.write_all(s.as_bytes()).unwrap();
    });
    write_kv(&mut buffer, "arr_str", 9, |w| {
        w.write_u32::<LittleEndian>(8).unwrap(); // Item type: String
        w.write_u64::<LittleEndian>(2).unwrap(); // 2 items
        let s1 = "first";
        w.write_u64::<LittleEndian>(s1.len() as u64).unwrap();
        w.write_all(s1.as_bytes()).unwrap();
        let s2 = "second";
        w.write_u64::<LittleEndian>(s2.len() as u64).unwrap();
        w.write_all(s2.as_bytes()).unwrap();
    });
    write_kv(&mut buffer, "u64_val", 10, |w| w.write_u64::<LittleEndian>(9876543210).unwrap());
    write_kv(&mut buffer, "i64_val", 11, |w| w.write_i64::<LittleEndian>(-9876543210).unwrap());
    write_kv(&mut buffer, "f64_val", 12, |w| w.write_f64::<LittleEndian>(std::f64::consts::E).unwrap());

    let model = GgufModel::parse(Cursor::new(buffer)).expect("Failed to parse metadata test");

    assert_eq!(model.metadata.get("u8_val").unwrap().as_u32().unwrap(), 42);
    assert_eq!(model.metadata.get("u16_val").unwrap().as_u32().unwrap(), 1000);
    assert_eq!(model.metadata.get("u32_val").unwrap().as_u32().unwrap(), 100000);
    assert_eq!(model.metadata.get("u64_val").unwrap().as_u64().unwrap(), 9876543210);
    assert!(model.metadata.get("bool_val").unwrap().as_bool().unwrap());
    assert_eq!(model.metadata.get_str("str_val").unwrap(), "geru_rocks");

    let arr = model.metadata.get_string_array("arr_str").unwrap();
    assert_eq!(arr, vec!["first".to_string(), "second".to_string()]);
}

#[test]
fn test_llama_and_bert_hyperparams() {
    // Test BERT architecture hyperparams
    let mut buffer = Vec::new();
    buffer.extend_from_slice(b"GGUF");
    buffer.write_u32::<LittleEndian>(3).unwrap();
    buffer.write_u64::<LittleEndian>(0).unwrap(); // 0 tensors
    buffer.write_u64::<LittleEndian>(3).unwrap(); // 3 metadata keys

    write_kv(&mut buffer, "general.architecture", 8, |w| {
        let s = "bert";
        w.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        w.write_all(s.as_bytes()).unwrap();
    });
    write_kv(&mut buffer, "bert.block_count", 4, |w| w.write_u32::<LittleEndian>(12).unwrap());
    write_kv(&mut buffer, "bert.embedding_length", 4, |w| w.write_u32::<LittleEndian>(768).unwrap());

    let model = GgufModel::parse(Cursor::new(buffer)).expect("Failed to parse BERT model");
    assert_eq!(model.hyperparams.architecture, "bert");
    assert_eq!(model.hyperparams.block_count, 12);
    assert_eq!(model.hyperparams.embedding_length, 768);
    // BERT defaults to Mean pooling
    assert_eq!(model.hyperparams.pooling_type, PoolingType::Mean);
}

#[test]
fn test_mock_models_backward_compatibility() {
    let mock_candidates = [
        "benchmarks/models/qwen2.5-0.5b-instruct-fp16.gguf",
        "benchmarks/models/qwen2.5-1.5b-instruct-fp16.gguf",
        "benchmarks/models/qwen3-4b-f16.gguf",
    ];

    for path in &mock_candidates {
        if std::path::Path::new(path).exists() {
            println!("Testing mock GGUF file: {}", path);
            let file = std::fs::File::open(path).expect("Failed to open mock GGUF");
            let model = GgufModel::parse(&file).expect("Failed to parse existing mock GGUF");

            assert!(!model.layers.is_empty());
            assert_eq!(model.hyperparams.architecture, "qwen2");

            for layer in &model.layers {
                // Verify all 9 mock tensors are resolved into their canonical fields
                assert!(layer.attn_norm.is_some());
                assert!(layer.attn_q.is_some());
                assert!(layer.attn_k.is_some());
                assert!(layer.attn_v.is_some());
                assert!(layer.attn_output.is_some());
                assert!(layer.ffn_norm.is_some());
                assert!(layer.ffn_gate.is_some());
                assert!(layer.ffn_up.is_some());
                assert!(layer.ffn_down.is_some());

                // Verify file envelope bounds are valid
                assert!(layer.min_file_offset > 0);
                assert!(layer.max_file_offset > layer.min_file_offset);
                assert_eq!(
                    layer.total_bytes,
                    (layer.max_file_offset - layer.min_file_offset) as usize
                );
            }
        }
    }
}

#[test]
fn test_gguf_untrusted_header_rejections() {
    // 1. tensor_count > 1_000_000
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(1_000_001).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 2. metadata_kv_count > 1_000_000
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    buf.write_u64::<LittleEndian>(1_000_001).unwrap();
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 3. n_dims == 0
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap(); // 1 tensor
    buf.write_u64::<LittleEndian>(0).unwrap(); // 0 metadata
    let name = "test_tensor";
    buf.write_u64::<LittleEndian>(name.len() as u64).unwrap();
    buf.extend_from_slice(name.as_bytes());
    buf.write_u32::<LittleEndian>(0).unwrap(); // n_dims = 0
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 4. n_dims > 4
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap(); // 1 tensor
    buf.write_u64::<LittleEndian>(0).unwrap(); // 0 metadata
    buf.write_u64::<LittleEndian>(name.len() as u64).unwrap();
    buf.extend_from_slice(name.as_bytes());
    buf.write_u32::<LittleEndian>(5).unwrap(); // n_dims = 5
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 5. Nested array recursion depth > 2
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap(); // 1 metadata key
    write_kv(&mut buf, "deep_arr", 9, |w| {
        // depth 1: array of array
        w.write_u32::<LittleEndian>(9).unwrap();
        w.write_u64::<LittleEndian>(1).unwrap();
        // depth 2: array of array
        w.write_u32::<LittleEndian>(9).unwrap();
        w.write_u64::<LittleEndian>(1).unwrap();
        // depth 3: exceeds limit 2
        w.write_u32::<LittleEndian>(4).unwrap();
        w.write_u64::<LittleEndian>(1).unwrap();
        w.write_u32::<LittleEndian>(42).unwrap();
    });
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));
}

#[test]
fn test_gguf_hyperparameter_validation() {
    let mut metadata = GgufMetadata::default();
    metadata.values.insert("general.architecture".to_string(), GgufValue::String("qwen2".to_string()));
    metadata.values.insert("qwen2.embedding_length".to_string(), GgufValue::U32(2560));
    metadata.values.insert("qwen2.feed_forward_length".to_string(), GgufValue::U32(6826));
    metadata.values.insert("qwen2.attention.head_count".to_string(), GgufValue::U32(20));
    metadata.values.insert("qwen2.attention.head_count_kv".to_string(), GgufValue::U32(4));
    metadata.values.insert("qwen2.attention.key_length".to_string(), GgufValue::U32(128));

    // Valid
    assert!(GgufModel::extract_hyperparams(&metadata, 28).is_ok());

    // d_model == 0
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.embedding_length".to_string(), GgufValue::U32(0));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // ffn_dim == 0
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.feed_forward_length".to_string(), GgufValue::U32(0));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // n_heads == 0
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.attention.head_count".to_string(), GgufValue::U32(0));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // n_kv_heads == 0
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.attention.head_count_kv".to_string(), GgufValue::U32(0));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // n_heads % n_kv_heads != 0 (e.g. 20 % 7 != 0)
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.attention.head_count_kv".to_string(), GgufValue::U32(7));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // head_dim odd (e.g. 127)
    let mut bad = metadata.clone();
    bad.values.insert("qwen2.attention.key_length".to_string(), GgufValue::U32(127));
    assert!(matches!(GgufModel::extract_hyperparams(&bad, 28), Err(GeruError::InvalidConfig(_))));

    // Non-finite or non-positive rms_norm_eps / rope_freq_base
    let mut bad_eps = metadata.clone();
    bad_eps.values.insert(
        "qwen2.attention.layer_norm_rms_epsilon".to_string(),
        GgufValue::F32(f32::NAN),
    );
    assert!(matches!(GgufModel::extract_hyperparams(&bad_eps, 28), Err(GeruError::InvalidConfig(_))));

    let mut bad_rope = metadata.clone();
    bad_rope.values.insert("qwen2.rope.freq_base".to_string(), GgufValue::F32(-1.0));
    assert!(matches!(GgufModel::extract_hyperparams(&bad_rope, 28), Err(GeruError::InvalidConfig(_))));
}

#[test]
fn test_gguf_version_bounds_overlap_and_budget_rejections() {
    // 1. GGUF version != 2 && version != 3 (e.g. v4) rejected
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(4).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 2. Unfunded string exceeding remaining bytes rejected before allocation
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap();
    buf.write_u64::<LittleEndian>(10_000_000).unwrap();
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // 3. Nested array depth > 1 rejected (2D nested empty array)
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(0).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap();
    write_kv(&mut buf, "nested", 9, |w| {
        w.write_u32::<LittleEndian>(9).unwrap(); // nested array type
        w.write_u64::<LittleEndian>(0).unwrap();
    });
    assert!(matches!(GgufModel::parse(Cursor::new(buf)), Err(GeruError::GgufParseError(_))));

    // Helper for 2-tensor GGUF fixtures
    let build_two_tensor_gguf = |name2: &str, rel_off1: u64, rel_off2: u64, d0: u64, tail_pad: usize| {
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.write_u32::<LittleEndian>(3).unwrap();
        g.write_u64::<LittleEndian>(2).unwrap();
        g.write_u64::<LittleEndian>(0).unwrap();
        for (tname, roff) in [("t1", rel_off1), ("t2_placeholder", rel_off2)] {
            let real_name = if tname == "t2_placeholder" { name2 } else { tname };
            g.write_u64::<LittleEndian>(real_name.len() as u64).unwrap();
            g.extend_from_slice(real_name.as_bytes());
            g.write_u32::<LittleEndian>(1).unwrap();
            g.write_u64::<LittleEndian>(d0).unwrap();
            g.write_u32::<LittleEndian>(0).unwrap(); // F32
            g.write_u64::<LittleEndian>(roff).unwrap();
        }
        while g.len() % 32 != 0 {
            g.push(0);
        }
        g.resize(g.len() + tail_pad, 0);
        g
    };

    // 4. Zero dimension d == 0 rejected
    let zero_dim = build_two_tensor_gguf("t2", 0, 32, 0, 64);
    assert!(matches!(GgufModel::parse(Cursor::new(zero_dim)), Err(GeruError::GgufParseError(_))));

    // 5. Duplicate tensor name rejected
    let dup_name = build_two_tensor_gguf("t1", 0, 32, 4, 64);
    assert!(matches!(GgufModel::parse(Cursor::new(dup_name)), Err(GeruError::GgufParseError(_))));

    // 6. Overlapping tensor byte spans rejected
    let overlap = build_two_tensor_gguf("t2", 0, 8, 4, 64); // each 16 B -> [0..16) overlaps [8..24)
    assert!(matches!(GgufModel::parse(Cursor::new(overlap)), Err(GeruError::GgufParseError(_))));

    // 7. Tensor span exceeding file length rejected
    let oob = build_two_tensor_gguf("t2", 0, 16, 4, 20); // [16..32) exceeds 20 B data section
    assert!(matches!(GgufModel::parse(Cursor::new(oob)), Err(GeruError::GgufParseError(_))));
}

#[test]
fn test_gguf_and_geru_hyperparam_bounds_and_tensor_name_caps() {
    use geru_rt::format::{
        GeruContainerView, GeruContainerWriter, GeruKvValue, ModalityDomain, StorageEncoding,
        TensorRole, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
    };

    // 1. GGUF rejects insane hyperparameter upper bounds
    let build_hp_gguf = |key: &str, val: u32| {
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.write_u32::<LittleEndian>(3).unwrap();
        g.write_u64::<LittleEndian>(0).unwrap();
        g.write_u64::<LittleEndian>(2).unwrap();
        write_kv(&mut g, "general.architecture", 8, |w| {
            let s = "qwen3";
            w.write_u64::<LittleEndian>(s.len() as u64).unwrap();
            w.write_all(s.as_bytes()).unwrap();
        });
        write_kv(&mut g, key, 4, |w| w.write_u32::<LittleEndian>(val).unwrap());
        g
    };

    for (k, bad_val) in [
        ("qwen3.embedding_length", 100_000),
        ("qwen3.feed_forward_length", 1_000_000),
        ("qwen3.attention.head_count", 4_096),
        ("qwen3.attention.key_length", 8_192),
        ("qwen3.block_count", 8_192),
    ] {
        let g = build_hp_gguf(k, bad_val);
        assert!(
            matches!(GgufModel::parse(Cursor::new(g)), Err(GeruError::InvalidConfig(_))),
            "expected GGUF rejection for {k}={bad_val}"
        );
    }

    // 2. GGUF rejects oversized tensor names (> 1024 B) and invalid UTF-8 tensor names
    let build_named_tensor_gguf = |raw_name: &[u8]| {
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.write_u32::<LittleEndian>(3).unwrap();
        g.write_u64::<LittleEndian>(1).unwrap();
        g.write_u64::<LittleEndian>(0).unwrap();
        g.write_u64::<LittleEndian>(raw_name.len() as u64).unwrap();
        g.extend_from_slice(raw_name);
        g.write_u32::<LittleEndian>(1).unwrap();
        g.write_u64::<LittleEndian>(4).unwrap();
        g.write_u32::<LittleEndian>(0).unwrap(); // F32
        g.write_u64::<LittleEndian>(0).unwrap();
        while g.len() % 32 != 0 {
            g.push(0);
        }
        g.resize(g.len() + 32, 0);
        g
    };

    let long_name = vec![b'a'; 1025];
    assert!(matches!(
        GgufModel::parse(Cursor::new(build_named_tensor_gguf(&long_name))),
        Err(GeruError::GgufParseError(_))
    ));
    let invalid_utf8 = b"blk.0.\xff\xfe.weight";
    assert!(matches!(
        GgufModel::parse(Cursor::new(build_named_tensor_gguf(invalid_utf8))),
        Err(GeruError::GgufParseError(_))
    ));

    // 3. Standalone .geru validates upper bounds & positive finite scalars in GgufModel::from_geru_view
    let build_geru_with_kv = |override_key: &str, override_val: GeruKvValue| {
        let mut w = GeruContainerWriter::new();
        w.set_flags(FLAG_TEXT_BACKBONE)
            .set_modality_mask(MODALITY_TEXT);
        w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
            .unwrap();
        w.insert_kv("text.hidden_size", GeruKvValue::U32(64)).unwrap();
        w.insert_kv("text.layer_count", GeruKvValue::U32(1)).unwrap();
        w.insert_kv("text.head_count", GeruKvValue::U32(2)).unwrap();
        w.insert_kv("text.kv_head_count", GeruKvValue::U32(2)).unwrap();
        w.insert_kv("text.head_dim", GeruKvValue::U32(32)).unwrap();
        w.insert_kv("text.ffn_size", GeruKvValue::U32(128)).unwrap();
        w.insert_kv("text.rms_norm_eps", GeruKvValue::F32(1e-6)).unwrap();
        w.insert_kv("text.rope_theta", GeruKvValue::F32(10_000.0)).unwrap();
        w.insert_kv("text.context_length", GeruKvValue::U32(512)).unwrap();
        w.insert_kv(override_key, override_val).unwrap();
        w.add_tensor(
            "token_embd.weight",
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::F16,
            &[64, 4],
            vec![0u8; 64 * 4 * 2],
        )
        .unwrap();
        let bytes = w.build_bytes().unwrap();
        let view = GeruContainerView::parse_and_validate(&bytes).unwrap();
        GgufModel::from_geru_view(&view)
    };

    assert!(build_geru_with_kv("text.hidden_size", GeruKvValue::U32(100_000)).is_err());
    assert!(build_geru_with_kv("text.rms_norm_eps", GeruKvValue::F32(0.0)).is_err());
    assert!(build_geru_with_kv("text.rope_theta", GeruKvValue::F32(-1.0)).is_err());
    assert!(build_geru_with_kv("text.embed_scale", GeruKvValue::F32(0.0)).is_err());
    assert!(build_geru_with_kv("text.context_length", GeruKvValue::U32(0)).is_err());
    assert!(build_geru_with_kv("text.context_length", GeruKvValue::U32(1_048_577)).is_err());
}
