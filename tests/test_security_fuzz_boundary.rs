// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Deterministic mutation-fuzzing and awkward-boundary regression tests for container parsing,
//! GGUF metadata loading, tokenizer ordinary-text isolation, and SIMD/quantization wrappers.

use byteorder::{LittleEndian, WriteBytesExt};
use geru_rt::format::{
    GeruContainerView, GeruContainerWriter, GeruKvValue, ModalityDomain, StorageEncoding,
    TensorRole, FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
};
use geru_rt::gguf::{GgufMetadata, GgufModel, GgufValue};
use geru_rt::kernels::{
    add_rows_inplace, fused_swiglu_activation_in_place, in_place_rms_norm, quantize_matrix_q8_1,
    quantize_row_q8_1, vec_dot_q8_0_q8_1, BlockQ8_1,
};
use geru_rt::tokenizer::GgufTokenizer;
use std::collections::HashMap;
use std::io::Cursor;

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn build_minimal_valid_geru() -> Vec<u8> {
    let mut w = GeruContainerWriter::new();
    w.set_flags(FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K)
        .set_modality_mask(MODALITY_TEXT);
    w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    w.insert_kv("text.hidden_size", GeruKvValue::U32(64)).unwrap();
    w.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::F16,
        &[64, 8],
        vec![0u8; 64 * 8 * 2],
    )
    .unwrap();
    w.build_bytes().unwrap()
}

fn write_gguf_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    buf.write_u64::<LittleEndian>(k.len() as u64).unwrap();
    buf.extend_from_slice(k.as_bytes());
    buf.write_u32::<LittleEndian>(8).unwrap(); // GGUF_TYPE_STRING
    buf.write_u64::<LittleEndian>(v.len() as u64).unwrap();
    buf.extend_from_slice(v.as_bytes());
}

fn write_gguf_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    buf.write_u64::<LittleEndian>(k.len() as u64).unwrap();
    buf.extend_from_slice(k.as_bytes());
    buf.write_u32::<LittleEndian>(4).unwrap(); // GGUF_TYPE_UINT32
    buf.write_u32::<LittleEndian>(v).unwrap();
}

fn write_gguf_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    buf.write_u64::<LittleEndian>(k.len() as u64).unwrap();
    buf.extend_from_slice(k.as_bytes());
    buf.write_u32::<LittleEndian>(6).unwrap(); // GGUF_TYPE_FLOAT32
    buf.write_f32::<LittleEndian>(v).unwrap();
}

fn build_minimal_valid_gguf_v3() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(2).unwrap(); // tensor_count
    buf.write_u64::<LittleEndian>(8).unwrap(); // metadata_kv_count

    write_gguf_kv_str(&mut buf, "general.architecture", "qwen3");
    write_gguf_kv_u32(&mut buf, "qwen3.block_count", 1);
    write_gguf_kv_u32(&mut buf, "qwen3.embedding_length", 32);
    write_gguf_kv_u32(&mut buf, "qwen3.feed_forward_length", 64);
    write_gguf_kv_u32(&mut buf, "qwen3.attention.head_count", 4);
    write_gguf_kv_u32(&mut buf, "qwen3.attention.head_count_kv", 2);
    write_gguf_kv_u32(&mut buf, "qwen3.attention.key_length", 8);
    write_gguf_kv_f32(&mut buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);

    let specs = [
        ("token_embd.weight", vec![32u64, 4], 1u32, 256u64),
        ("output_norm.weight", vec![32u64], 0u32, 128u64),
    ];
    let mut next_off = 0u64;
    for (name, dims, tid, byte_len) in specs {
        let off = next_off;
        next_off = (next_off + byte_len + 31) & !31;
        buf.write_u64::<LittleEndian>(name.len() as u64).unwrap();
        buf.extend_from_slice(name.as_bytes());
        buf.write_u32::<LittleEndian>(dims.len() as u32).unwrap();
        for d in dims {
            buf.write_u64::<LittleEndian>(d).unwrap();
        }
        buf.write_u32::<LittleEndian>(tid).unwrap();
        buf.write_u64::<LittleEndian>(off).unwrap();
    }

    let aligned = (buf.len() + 31) & !31;
    buf.resize(aligned + next_off as usize, 0u8);
    buf
}

fn mutate_seeded(base: &[u8], rng: &mut XorShift64, case_idx: usize) -> Vec<u8> {
    let mut buf = base.to_vec();
    match case_idx % 5 {
        0 => {
            // Prefix truncation across header / KV / TOC boundaries
            let cut = rng.next_usize(buf.len().max(1));
            buf.truncate(cut);
        }
        1 => {
            // Multiple single-byte flips
            let flips = 1 + rng.next_usize(8);
            for _ in 0..flips {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= (rng.next_u64() as u8) | 1;
            }
        }
        2 => {
            // Corrupt 64-bit count / offset words with extreme values
            if buf.len() >= 8 {
                let idx = rng.next_usize(buf.len() - 7);
                let val = match rng.next_usize(4) {
                    0 => u64::MAX,
                    1 => i64::MAX as u64,
                    2 => 1u64 << 62,
                    _ => 0u64,
                };
                buf[idx..idx + 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        3 => {
            // Inject non-finite f32 / invalid UTF-8 high bytes into interior
            let span_start = (rng.next_usize(buf.len())).min(buf.len().saturating_sub(4));
            let pattern = [0xFFu8, 0xFF, 0xC0, 0x7F];
            for (k, &b) in pattern.iter().enumerate() {
                if span_start + k < buf.len() {
                    buf[span_start + k] = b;
                }
            }
        }
        _ => {
            // Splice or extend with arbitrary seeded bytes
            let extra = rng.next_usize(64);
            for _ in 0..extra {
                buf.push(rng.next_u64() as u8);
            }
        }
    }
    buf
}

#[test]
fn test_fuzz_geru_container_mutations_never_panic() {
    let base = build_minimal_valid_geru();
    assert!(GeruContainerView::parse_and_validate(&base).is_ok());

    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    for case_idx in 0..256 {
        let mutated = mutate_seeded(&base, &mut rng, case_idx);
        let _ = GeruContainerView::parse_and_validate(&mutated);
        let _ = GeruContainerView::parse_and_validate_resident(&mutated);
    }
}

#[test]
fn test_fuzz_gguf_parser_mutations_never_panic() {
    let base = build_minimal_valid_gguf_v3();
    assert!(GgufModel::parse(Cursor::new(&base)).is_ok());

    let mut rng = XorShift64(0xD1B5_4A32_D192_ED03);
    for case_idx in 0..256 {
        let mutated = mutate_seeded(&base, &mut rng, case_idx);
        let _ = GgufModel::parse(Cursor::new(&mutated));
    }
}

#[test]
fn test_fuzz_tokenizer_all_families_ordinary_isolation_and_no_panic() {
    let mut families: Vec<(&str, GgufTokenizer, Vec<u32>)> = Vec::new();

    // WordPiece
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".into(), GgufValue::String("bert".into()));
        let toks = vec![
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "<|im_start|>", "<|im_end|>",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        let types = vec![3i32, 3, 3, 3, 1, 1, 3, 3];
        values.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(toks.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert("tokenizer.ggml.unk_token_id".into(), GgufValue::U32(1));
        values.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(7));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
        families.push(("WordPiece", tok, vec![2, 3, 6, 7]));
    }

    // SentencePiece
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".into(), GgufValue::String("llama".into()));
        let toks = vec!["<unk>", "<s>", "</s>", "<", "/", "s", ">", "\u{2581}hi", "hi"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let types = vec![3i32, 3, 3, 1, 1, 1, 1, 1, 1];
        let scores = vec![0.0f32, 0.0, 100.0, -1.0, -1.0, -1.0, -1.0, -0.5, -0.5];
        values.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(toks.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert(
            "tokenizer.ggml.scores".into(),
            GgufValue::Array(scores.into_iter().map(GgufValue::F32).collect()),
        );
        values.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(2));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
        families.push(("SentencePiece", tok, vec![1, 2]));
    }

    // GPT-2 BPE
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".into(), GgufValue::String("gpt2".into()));
        let mut toks: Vec<String> = (0u8..=127u8).map(|b| (b as char).to_string()).collect();
        let im_start = toks.len() as u32;
        toks.push("<|im_start|>".into());
        let im_end = toks.len() as u32;
        toks.push("<|im_end|>".into());
        let mut types = vec![1i32; 128];
        types.extend([3, 3]);
        values.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(toks.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(im_end));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
        families.push(("Gpt2", tok, vec![im_start, im_end]));
    }

    // Byte fallback
    {
        let tok = GgufTokenizer::from_metadata(&GgufMetadata {
            values: HashMap::new(),
        })
        .unwrap();
        families.push(("Fallback", tok, vec![151643, 151644, 151645]));
    }

    let fragments = [
        "hello",
        " world ",
        "[CLS]",
        "[SEP]",
        "<s>",
        "</s>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "日本語™",
        "e\u{0301}",
        "\u{202e}bidi\x1b[31m",
        "aaaaabbbbb",
        "\n\r\t",
    ];

    let mut rng = XorShift64(0x94D0_49BB_1331_11EB);
    for i in 0..128 {
        let mut s = String::new();
        let count = 1 + rng.next_usize(10);
        for _ in 0..count {
            s.push_str(fragments[rng.next_usize(fragments.len())]);
        }
        if i % 16 == 0 {
            s.push_str(&"x".repeat(260));
        }

        for (name, tok, forbidden_ids) in &families {
            let _ = tok.encode(&s, false);
            let ord = tok.encode_ordinary(&s, false);
            for fid in forbidden_ids {
                assert!(
                    !ord.contains(fid),
                    "{name} encode_ordinary emitted forbidden special id {fid} on payload {s:?}"
                );
            }
            let _ = tok.decode(&ord);
        }
    }
}

#[test]
fn test_boundary_simd_elementwise_and_quant_lengths() {
    let lengths = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65];
    for &n in &lengths {
        let mut x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin()).collect();
        let gamma: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32) * 0.03).collect();
        let eps = 1e-5f32;

        // Reference RMSNorm
        let mut ref_rms = x.clone();
        if n > 0 {
            let ss: f32 = ref_rms.iter().map(|v| v * v).sum();
            let scale = 1.0f32 / ((ss / n as f32) + eps).sqrt();
            for (v, &g) in ref_rms.iter_mut().zip(gamma.iter()) {
                *v *= scale * g;
            }
        }
        in_place_rms_norm(&mut x, &gamma, eps);
        for (a, b) in x.iter().zip(ref_rms.iter()) {
            assert!((a - b).abs() < 1e-5, "rms norm mismatch at n={n}: {a} vs {b}");
        }

        // add_rows_inplace
        let mut dst: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
        let src: Vec<f32> = (0..n).map(|i| (i as f32) * -0.15 + 1.0).collect();
        let expected_add: Vec<f32> = dst.iter().zip(src.iter()).map(|(a, b)| a + b).collect();
        add_rows_inplace(&mut dst, &src, 2).unwrap();
        for (a, b) in dst.iter().zip(expected_add.iter()) {
            assert!((a - b).abs() < 1e-5, "add_rows_inplace mismatch at n={n}");
        }

        // fused_swiglu_activation_in_place
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.21).cos() * 2.0).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.5).collect();
        let mut act = up.clone();
        fused_swiglu_activation_in_place(&gate, &mut act).unwrap();
        for i in 0..n {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            let want = silu * up[i];
            assert!(
                (act[i] - want).abs() < 2e-3,
                "swiglu mismatch at n={n}, idx={i}: {} vs {}",
                act[i],
                want
            );
        }

        // quantize_row_q8_1 & quantize_matrix_q8_1 for awkward non-multiple-of-32 lengths
        let n_blocks = n.div_ceil(32);
        let mut blocks = vec![
            BlockQ8_1 {
                d: 0.0,
                s: 0,
                qs: [0; 32],
            };
            n_blocks
        ];
        let qx: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.5 - 3.0) * 0.1).collect();
        quantize_row_q8_1(&qx, &mut blocks);

        if n > 0 {
            let mut m_blocks = vec![
                BlockQ8_1 {
                    d: 0.0,
                    s: 0,
                    qs: [0; 32],
                };
                n_blocks
            ];
            quantize_matrix_q8_1(&qx, n, &mut m_blocks, 2).unwrap();
            let w_bytes = vec![0u8; n_blocks * 34];
            let dot = vec_dot_q8_0_q8_1(&w_bytes, &m_blocks, n);
            assert_eq!(dot, 0.0);
        }
    }

    // Prefix / mismatched / zero-col boundary handling without UB
    let mut bad_dst = [1.0f32; 4];
    add_rows_inplace(&mut bad_dst, &[2.0f32; 3], 1).unwrap();
    assert_eq!(bad_dst, [3.0, 3.0, 3.0, 1.0]);
    let mut bad_act = [5.0f32; 4];
    fused_swiglu_activation_in_place(&[0.0f32; 5], &mut bad_act[..3]).unwrap();
    assert_eq!(bad_act, [0.0, 0.0, 0.0, 5.0]);
    assert!(quantize_matrix_q8_1(&[1.0f32; 4], 0, &mut [], 1).is_err());
    assert!(quantize_matrix_q8_1(&[1.0f32; 64], 32, &mut [], 1).is_err());
}
