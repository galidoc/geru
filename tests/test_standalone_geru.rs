// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! End-to-end integration tests for Standalone Multimodal `.geru` v0.1
//! runtime execution in `GeruEngine`:
//! 1. Zero-copy single-FD opening under `W = 0` (`ElasticPinAll`) and `W = 2` (`StrictOutOfCore`).
//! 2. Verification that `lock_payload_span()` covers strictly `layers_region` and never locks
//!    `token_embd.weight`.
//! 3. Bit-for-bit embedding equivalence between `W = 0` and `W = 2`, and exact parity against a
//!    reference `BF16` `GGUF` model containing identical weights and BPE tokenizer.
//! 4. Defense-in-depth finite-scale & norm sanitization (`NaN` / `+Inf` in `Rowq8` `f32` scales,
//!    `Blockq8` `f16` scales, and 1D `F32` RMSNorm weights) under both `W = 0` (eager) and `W = 2`
//!    (lazy per-layer streaming).

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

use byteorder::{LittleEndian, WriteBytesExt};
use geru_rt::budget::budget_mb_for_target_cpu_layers;
use geru_rt::embedding::cosine_similarity_f32;
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::format::{
    crc32c, reseal_container_metadata, serialize_toc, GeneralMetadataSpec, GeruContainerView,
    GeruKvValue, GeruStreamingWriter, GeruTensorPlan, ModalityDomain, StorageEncoding, TensorRole,
    TextModalitySpec, TokenizerMetadataSpec, FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE,
    MODALITY_TEXT,
};
use geru_rt::quant::f32_to_bf16;
use geru_rt::requant::{
    q8_0_payload_len_checked, requant_16bit_tensor_to_blockq8_panel_into,
    requant_16bit_tensor_to_rowq8_panel_into, rowq8_payload_len_checked,
};
use geru_rt::types::GgmlType;

fn temp_test_path(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("geru_standalone_rt_{}_{}_{}", std::process::id(), tag, n))
}

struct SyntheticQwen3Weights {
    layers: usize,
    d_model: usize,
    d_ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    tokens: Vec<String>,
    merges: Vec<String>,
    token_types: Vec<i32>,
    /// `(canonical_name, role, layer_idx, ggml_dims, f32_values)`
    tensors: Vec<(String, TensorRole, i32, Vec<u64>, Vec<f32>)>,
}

impl SyntheticQwen3Weights {
    fn generate() -> Self {
        Self::generate_with_dims(4, 64, 128, 4, 2, 16)
    }

    fn generate_streaming_sized() -> Self {
        Self::generate_with_dims(4, 512, 1536, 8, 2, 64)
    }

    fn generate_with_dims(
        layers: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab_size = 320usize;

        // Build a self-contained GPT-2 byte-level BPE vocab covering all 256 byte chars + merges + EOS
        let byte_chars = gpt2_byte_vocab_256();
        let mut tokens: Vec<String> = byte_chars;
        // Token 256..260: merged tokens
        // In GPT-2 byte encoding, ' ' is '\u{0120}' ('Ġ'), 'H','e','l','o','w','r','d','t','s' are ASCII.
        tokens.push("He".to_string()); // 256
        tokens.push("ll".to_string()); // 257
        tokens.push("llo".to_string()); // 258
        tokens.push("\u{0120}world".to_string()); // 259 ("Ġw" won't hit unless step-merged, add step merges)
        tokens.pop();
        tokens.push("\u{0120}w".to_string()); // 259
        tokens.push("\u{0120}wo".to_string()); // 260
        tokens.push("<|endoftext|>".to_string()); // 261 = EOS
        while tokens.len() < vocab_size {
            tokens.push(format!("[PAD{}]", tokens.len()));
        }

        let merges = vec![
            "H e".to_string(),
            "l l".to_string(),
            "ll o".to_string(),
            "\u{0120} w".to_string(),
            "\u{0120}w o".to_string(),
        ];

        let mut token_types = vec![1i32; vocab_size];
        token_types[261] = 3; // Control (EOS)
        for t in token_types.iter_mut().skip(262) {
            *t = 5; // Unused PAD
        }

        let mut tensors = Vec::new();
        let det_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = bias + (((i.wrapping_mul(17).wrapping_add(salt * 131)) as f32 * 0.037).sin() * scale);
                    // Snap to exact BF16 grid so BF16 GGUF and BF16 standalone .geru start from identical bits
                    let bf = f32_to_bf16(v);
                    f32::from_bits((bf as u32) << 16)
                })
                .collect()
        };

        tensors.push((
            "token_embd.weight".to_string(),
            TensorRole::TokenEmbd,
            -1,
            vec![d_model as u64, vocab_size as u64],
            det_vals(1, d_model * vocab_size, 0.45, 0.0),
        ));
        tensors.push((
            "output_norm.weight".to_string(),
            TensorRole::OutputNorm,
            -1,
            vec![d_model as u64],
            det_vals(2, d_model, 0.05, 1.0),
        ));

        for l in 0..layers {
            let li = l as i32;
            let base = 10 + l * 20;
            let w_scale = (64.0 / (d_model as f32)).sqrt().min(1.0);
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
                det_vals(base + 5, d_model * q_dim, 0.25 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.attn_k.weight", l),
                TensorRole::AttnK,
                li,
                vec![d_model as u64, kv_dim as u64],
                det_vals(base + 6, d_model * kv_dim, 0.25 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.attn_v.weight", l),
                TensorRole::AttnV,
                li,
                vec![d_model as u64, kv_dim as u64],
                det_vals(base + 7, d_model * kv_dim, 0.25 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.attn_output.weight", l),
                TensorRole::AttnOut,
                li,
                vec![q_dim as u64, d_model as u64],
                det_vals(base + 8, q_dim * d_model, 0.20 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.ffn_gate.weight", l),
                TensorRole::FfnGate,
                li,
                vec![d_model as u64, d_ffn as u64],
                det_vals(base + 9, d_model * d_ffn, 0.22 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.ffn_up.weight", l),
                TensorRole::FfnUp,
                li,
                vec![d_model as u64, d_ffn as u64],
                det_vals(base + 10, d_model * d_ffn, 0.22 * w_scale, 0.0),
            ));
            tensors.push((
                format!("blk.{}.ffn_down.weight", l),
                TensorRole::FfnDown,
                li,
                vec![d_ffn as u64, d_model as u64],
                det_vals(base + 11, d_ffn * d_model, 0.18 * w_scale, 0.0),
            ));
        }

        Self {
            layers,
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            tokens,
            merges,
            token_types,
            tensors,
        }
    }

    fn write_standalone_geru(&self, path: &Path) {
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".to_string(),
            name: "synthetic-qwen3-test".to_string(),
            task: "embedding".to_string(),
            source_format: "safetensors_bf16".to_string(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: self.d_model as u32,
            layer_count: self.layers as u32,
            head_count: self.n_heads as u32,
            kv_head_count: self.n_kv_heads as u32,
            head_dim: self.head_dim as u32,
            ffn_size: self.d_ffn as u32,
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
            tokens: self.tokens.clone(),
            merges: self.merges.clone(),
            token_types: self.token_types.clone(),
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
        kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(self.vocab_size as u32));
        kv.insert(
            geru_rt::format::keys::GERU_LAYOUT.to_string(),
            GeruKvValue::String(geru_rt::format::LAYOUT_GROUP128_STRICT.to_string()),
        );

        let mut plans = Vec::with_capacity(self.tensors.len());
        let mut payloads = Vec::with_capacity(self.tensors.len());

        for (name, role, layer_idx, dims, vals) in &self.tensors {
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

        let mut writer = GeruStreamingWriter::begin(
            path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0xAB; 32],
            &kv,
            &plans,
        )
        .expect("begin streaming standalone .geru");

        for (name, payload) in &payloads {
            writer
                .write_next_tensor(name, payload)
                .expect("write standalone tensor payload");
        }
        writer.finish().expect("finish standalone .geru");
    }

    fn write_reference_bf16_gguf(&self, path: &Path) {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .expect("create synthetic BF16 GGUF");
        let mut w = BufWriter::new(file);

        w.write_all(b"GGUF").unwrap();
        w.write_u32::<LittleEndian>(3).unwrap();
        w.write_u64::<LittleEndian>(self.tensors.len() as u64).unwrap();
        w.write_u64::<LittleEndian>(20).unwrap(); // metadata KV count

        write_gguf_str(&mut w, "general.architecture", "qwen3");
        write_gguf_u32(&mut w, "qwen3.block_count", self.layers as u32);
        write_gguf_u32(&mut w, "qwen3.embedding_length", self.d_model as u32);
        write_gguf_u32(&mut w, "qwen3.feed_forward_length", self.d_ffn as u32);
        write_gguf_u32(&mut w, "qwen3.attention.head_count", self.n_heads as u32);
        write_gguf_u32(&mut w, "qwen3.attention.head_count_kv", self.n_kv_heads as u32);
        write_gguf_u32(&mut w, "qwen3.attention.key_length", self.head_dim as u32);
        write_gguf_f32(&mut w, "qwen3.rope.freq_base", 1_000_000.0);
        write_gguf_f32(&mut w, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        write_gguf_u32(&mut w, "qwen3.context_length", 512);
        write_gguf_u32(&mut w, "qwen3.pooling_type", 3); // LastToken

        write_gguf_str(&mut w, "tokenizer.ggml.model", "gpt2");
        write_gguf_str(&mut w, "tokenizer.ggml.pre", "qwen2");
        write_gguf_str_array(&mut w, "tokenizer.ggml.tokens", &self.tokens);
        write_gguf_str_array(&mut w, "tokenizer.ggml.merges", &self.merges);
        write_gguf_i32_array(&mut w, "tokenizer.ggml.token_type", &self.token_types);
        write_gguf_u32(&mut w, "tokenizer.ggml.bos_token_id", 261);
        write_gguf_u32(&mut w, "tokenizer.ggml.eos_token_id", 261);
        write_gguf_bool(&mut w, "tokenizer.ggml.add_bos_token", false);
        write_gguf_bool(&mut w, "tokenizer.ggml.add_eos_token", true);

        // Tensor descriptors: 1D norms -> F32 (0), 2D weights -> BF16 (30)
        let mut rel_offset = 0u64;
        for (name, _role, _layer_idx, dims, vals) in &self.tensors {
            w.write_u64::<LittleEndian>(name.len() as u64).unwrap();
            w.write_all(name.as_bytes()).unwrap();
            w.write_u32::<LittleEndian>(dims.len() as u32).unwrap();
            for &d in dims {
                w.write_u64::<LittleEndian>(d).unwrap();
            }
            let ggml_ty = if dims.len() == 1 { 0u32 } else { 30u32 }; // F32 vs BF16
            w.write_u32::<LittleEndian>(ggml_ty).unwrap();
            w.write_u64::<LittleEndian>(rel_offset).unwrap();
            let byte_len = if dims.len() == 1 {
                (vals.len() * 4) as u64
            } else {
                (vals.len() * 2) as u64
            };
            rel_offset += (byte_len + 31) & !31;
        }

        let pos = w.stream_position().unwrap();
        let aligned = (pos + 31) & !31;
        if aligned > pos {
            w.write_all(&vec![0u8; (aligned - pos) as usize]).unwrap();
        }

        for (_name, _role, _layer_idx, dims, vals) in &self.tensors {
            let byte_len = if dims.len() == 1 {
                for &v in vals {
                    w.write_f32::<LittleEndian>(v).unwrap();
                }
                vals.len() * 4
            } else {
                for &v in vals {
                    w.write_u16::<LittleEndian>(f32_to_bf16(v)).unwrap();
                }
                vals.len() * 2
            };
            let pad = ((byte_len + 31) & !31) - byte_len;
            if pad > 0 {
                w.write_all(&vec![0u8; pad]).unwrap();
            }
        }
        w.flush().unwrap();
    }
}

fn gpt2_byte_vocab_256() -> Vec<String> {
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

fn write_gguf_str<W: Write>(w: &mut W, key: &str, val: &str) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(8).unwrap();
    w.write_u64::<LittleEndian>(val.len() as u64).unwrap();
    w.write_all(val.as_bytes()).unwrap();
}

fn write_gguf_u32<W: Write>(w: &mut W, key: &str, val: u32) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(4).unwrap();
    w.write_u32::<LittleEndian>(val).unwrap();
}

fn write_gguf_f32<W: Write>(w: &mut W, key: &str, val: f32) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(6).unwrap();
    w.write_f32::<LittleEndian>(val).unwrap();
}

fn write_gguf_bool<W: Write>(w: &mut W, key: &str, val: bool) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(7).unwrap();
    w.write_u8(u8::from(val)).unwrap();
}

fn write_gguf_str_array<W: Write>(w: &mut W, key: &str, vals: &[String]) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(9).unwrap(); // Array
    w.write_u32::<LittleEndian>(8).unwrap(); // String
    w.write_u64::<LittleEndian>(vals.len() as u64).unwrap();
    for s in vals {
        w.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        w.write_all(s.as_bytes()).unwrap();
    }
}

fn write_gguf_i32_array<W: Write>(w: &mut W, key: &str, vals: &[i32]) {
    w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
    w.write_all(key.as_bytes()).unwrap();
    w.write_u32::<LittleEndian>(9).unwrap(); // Array
    w.write_u32::<LittleEndian>(5).unwrap(); // I32
    w.write_u64::<LittleEndian>(vals.len() as u64).unwrap();
    for &v in vals {
        w.write_i32::<LittleEndian>(v).unwrap();
    }
}

/// Mutates bytes inside `tensor_name` of a standalone `.geru` image, updates that tensor's
/// `payload_crc32c` in the TOC, and reseals the header `meta_crc32c` + `meta_sha256`.
fn mutate_tensor_and_reseal<F>(raw_geru: &[u8], tensor_name: &str, mutate_fn: F) -> Vec<u8>
where
    F: FnOnce(&mut [u8]),
{
    let mut img = raw_geru.to_vec();
    let (hdr, mut entries, target_idx) = {
        let view = GeruContainerView::parse_and_validate(&img).expect("parse valid standalone .geru");
        let entries = view.tensors().to_vec();
        let idx = entries
            .iter()
            .position(|t| t.name == tensor_name)
            .unwrap_or_else(|| panic!("tensor '{}' not found", tensor_name));
        (*view.header(), entries, idx)
    };

    let off = entries[target_idx].payload_offset as usize;
    let len = entries[target_idx].payload_byte_len as usize;
    mutate_fn(&mut img[off..off + len]);
    entries[target_idx].payload_crc32c = crc32c(&img[off..off + len]);

    let new_toc = serialize_toc(&entries).expect("re-serialize mutated TOC");
    let toc_off = hdr.toc_offset as usize;
    let toc_len = hdr.toc_byte_len as usize;
    assert_eq!(new_toc.len(), toc_len, "TOC wire length must stay invariant");
    img[toc_off..toc_off + toc_len].copy_from_slice(&new_toc);
    reseal_container_metadata(&mut img).expect("reseal container metadata");
    img
}

fn compute_cpu_layer_bytes(engine: &GeruEngine) -> Vec<u64> {
    engine
        .model
        .layers
        .iter()
        .map(|l| {
            engine
                .requant_cache
                .as_deref()
                .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                .unwrap_or(l.total_bytes as u64)
        })
        .collect()
}

#[test]
fn test_standalone_geru_open_w0_w2_and_gguf_parity() {
    let prompts = [
        "Hello world",
        "Standalone multimodal .geru zero-copy VNNI execution!",
        "12345 + 67890 = 80235",
    ];

    // Part A: Compact synthetic container verifying exact >0.9985 cosine vs unquantized BF16 GGUF
    // and lock_payload_span covering layers_region strictly (excluding token_embd).
    {
        let synth = SyntheticQwen3Weights::generate();
        let geru_path = temp_test_path("qwen3_synth_compact.geru");
        let gguf_path = temp_test_path("qwen3_synth_compact.gguf");
        let gguf_comp_path = PathBuf::from(format!("{}.geru", gguf_path.display()));
        synth.write_standalone_geru(&geru_path);
        synth.write_reference_bf16_gguf(&gguf_path);

        let raw_bytes = std::fs::read(&geru_path).expect("read standalone .geru");
        let view = GeruContainerView::parse_and_validate(&raw_bytes).expect("validate standalone .geru");
        view.verify_full_integrity().expect("verify full integrity");
        let hdr = *view.header();
        let embd_entry = view.tensor("token_embd.weight").expect("token_embd present");
        assert!(
            embd_entry.payload_offset + embd_entry.payload_byte_len <= hdr.layers_region_offset,
            "token_embd.weight must reside strictly before layers_region!"
        );

        let mut eng_w0 = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 2,
                max_ram_mb: None,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open standalone .geru with max_ram_mb=None");

        let rq_w0 = eng_w0
            .requant_cache
            .as_ref()
            .expect("standalone .geru must populate RequantCache");
        assert!(rq_w0.is_standalone());
        assert!(rq_w0.is_file_backed());
        assert!(rq_w0.are_all_scales_validated());

        let (base_ptr, total_len) = rq_w0.payload_span().expect("payload_span");
        let (lock_ptr, lock_len) = rq_w0.lock_payload_span().expect("lock_payload_span");
        assert_eq!(total_len, hdr.total_file_byte_len as usize);
        assert_eq!(
            lock_ptr as usize - base_ptr as usize,
            hdr.layers_region_offset as usize,
            "full-resident lock_payload_span must start strictly at layers_region_offset (excluding token_embd)"
        );
        assert_eq!(
            lock_len,
            hdr.layers_region_byte_len as usize,
            "full-resident lock_payload_span length must equal layers_region_byte_len"
        );

        let mut eng_gguf = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                max_ram_mb: None,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open reference BF16 GGUF");

        for p in &prompts {
            let t_st = eng_w0.tokenizer.encode(p, true);
            let t_gg = eng_gguf.tokenizer.encode(p, true);
            assert_eq!(t_st, t_gg, "tokenizer mismatch for prompt {:?}", p);
            assert_eq!(*t_st.last().unwrap(), 261, "EOS token 261 must be appended");

            let (e_w0, _) = eng_w0.embed(p).expect("W=0 embed");
            let (e_gg, _) = eng_gguf.embed(p).expect("GGUF embed");
            let cos_vs_gguf = cosine_similarity_f32(&e_w0.fp32, &e_gg.fp32);
            assert!(
                cos_vs_gguf > 0.9985,
                "standalone .geru (8-bit Rowq8/Blockq8) vs unquantized BF16 GGUF cosine must exceed 0.9985, got {}",
                cos_vs_gguf
            );
        }

        let (b_w0, _) = eng_w0.embed_batch(&prompts).expect("W=0 embed_batch");
        let (b_gg, _) = eng_gguf.embed_batch(&prompts).expect("GGUF embed_batch");
        for i in 0..prompts.len() {
            let cos = cosine_similarity_f32(&b_w0[i].fp32, &b_gg[i].fp32);
            assert!(cos > 0.9985, "batch item {} cosine vs BF16 GGUF = {}", i, cos);
        }

        drop(eng_w0);
        drop(eng_gguf);
        let _ = std::fs::remove_file(&geru_path);
        let _ = std::fs::remove_file(&gguf_path);
        assert!(
            !gguf_comp_path.exists(),
            "opening GGUF must not emit any .gguf.geru sidecar on disk"
        );
    }

    // Part B: Layer-separable synthetic container verifying bounded max_ram_mb (2 slots) vs full-resident
    // bit-exactness across both single-sequence embed() and layer-major embed_batch().
    let synth = SyntheticQwen3Weights::generate_streaming_sized();
    let geru_path = temp_test_path("qwen3_synth.geru");
    let gguf_path = temp_test_path("qwen3_synth.gguf");
    synth.write_standalone_geru(&geru_path);
    synth.write_reference_bf16_gguf(&gguf_path);

    let mut eng_w0 = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: None,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open standalone .geru sized full resident");
    let plan_w0 = eng_w0.cpu_residency_plan().expect("cpu plan").clone();
    assert!(plan_w0.is_full_resident);
    let geru_layer_bytes = compute_cpu_layer_bytes(&eng_w0);
    let cap_w2_mb =
        budget_mb_for_target_cpu_layers(&geru_layer_bytes, plan_w0.fixed_overhead_bytes, 2, 2);

    let mut eng_w2 = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: Some(cap_w2_mb),
            stream_slots: Some(2),
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open standalone .geru with bounded max_ram_mb");
    let plan_w2 = eng_w2.cpu_residency_plan().expect("w2 cpu plan");
    assert!(!plan_w2.is_full_resident);
    assert_eq!(plan_w2.resident_layer_cap, 2);

    let mut eng_gguf = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: None,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open reference BF16 GGUF");
    let gguf_plan0 = eng_gguf.cpu_residency_plan().expect("gguf plan").clone();
    let gguf_layer_bytes = compute_cpu_layer_bytes(&eng_gguf);
    let gguf_cap2 =
        budget_mb_for_target_cpu_layers(&gguf_layer_bytes, gguf_plan0.fixed_overhead_bytes, 2, 2);
    eng_gguf
        .set_max_ram_mb(Some(gguf_cap2))
        .expect("set_max_ram_mb bounded on BF16 GGUF");
    assert!(!eng_gguf.cpu_residency_plan().unwrap().is_full_resident);

    for p in &prompts {
        let (e_w0, _) = eng_w0.embed(p).expect("W=0 embed");
        let (e_w2, _) = eng_w2.embed(p).expect("W=2 embed");
        let (e_gg, _) = eng_gguf.embed(p).expect("GGUF embed");
        let max_diff_w0_w2 = e_w0
            .fp32
            .iter()
            .zip(e_w2.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff_w0_w2, 0.0,
            "W=0 and W=2 standalone .geru embeddings must match bit-for-bit"
        );
        assert!(cosine_similarity_f32(&e_w0.fp32, &e_gg.fp32) > 0.996);
    }

    let (b_w0, _) = eng_w0.embed_batch(&prompts).expect("W=0 embed_batch");
    let (b_w2, _) = eng_w2.embed_batch(&prompts).expect("W=2 embed_batch");
    let (b_gg, _) = eng_gguf.embed_batch(&prompts).expect("GGUF embed_batch");
    for i in 0..prompts.len() {
        let max_diff = b_w0[i]
            .fp32
            .iter()
            .zip(b_w2[i].fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "batch item {} W=0 vs W=2 mismatch", i);
        assert!(cosine_similarity_f32(&b_w0[i].fp32, &b_gg[i].fp32) > 0.996);
    }

    drop(eng_w0);
    drop(eng_w2);
    drop(eng_gguf);
    let _ = std::fs::remove_file(&geru_path);
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_standalone_geru_scale_poisoning_eager_w0_and_lazy_w2() {
    let synth = SyntheticQwen3Weights::generate_streaming_sized();
    let clean_path = temp_test_path("clean_for_poison.geru");
    synth.write_standalone_geru(&clean_path);

    let (cap_2_mb, clean_bytes) = {
        let probe = GeruEngine::open(
            &clean_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("probe clean standalone .geru");
        let plan = probe.cpu_residency_plan().expect("cpu plan");
        let lb = compute_cpu_layer_bytes(&probe);
        let cap = budget_mb_for_target_cpu_layers(&lb, plan.fixed_overhead_bytes, 2, 2);
        drop(probe);
        let bytes = std::fs::read(&clean_path).expect("read clean standalone .geru");
        let _ = std::fs::remove_file(&clean_path);
        (cap, bytes)
    };

    // Case A: Poison Rowq8 f32 scale at the tail of `blk.2.attn_q.weight` with quiet NaN (0x7FC0_0000)
    // For `[512, 512]`, panel = 512 * (512/32) * 32 = 262144 B, scales follow immediately.
    let poisoned_rowq8 = mutate_tensor_and_reseal(&clean_bytes, "blk.2.attn_q.weight", |payload| {
        let scale_off = (synth.d_model * (synth.n_heads * synth.head_dim)) + 12; // 4th row's f32 scale
        payload[scale_off..scale_off + 4].copy_from_slice(&0x7FC0_0000u32.to_le_bytes());
    });
    let rowq8_path = temp_test_path("poisoned_rowq8_nan.geru");
    std::fs::write(&rowq8_path, &poisoned_rowq8).unwrap();

    // max_ram_mb=None (full resident) MUST reject immediately at open time!
    let err_w0 = match GeruEngine::open(
        &rowq8_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: None,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("full-resident open must reject NaN Rowq8 scale"),
        Err(e) => e.to_string(),
    };
    assert!(
        err_w0.contains("non-finite quantization scale"),
        "unexpected full-resident error: {}",
        err_w0
    );

    // Bounded max_ram_mb MUST open cleanly (lazy validation) and reject when streaming reaches Layer 2!
    let mut eng_w2 = GeruEngine::open(
        &rowq8_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: Some(cap_2_mb),
            stream_slots: Some(2),
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("bounded max_ram_mb open should defer scale validation until layer acquisition");
    assert!(!eng_w2.cpu_residency_plan().unwrap().is_full_resident);
    assert!(!eng_w2.requant_cache.as_ref().unwrap().are_all_scales_validated());
    let err_stream = eng_w2
        .embed("Hello world")
        .expect_err("bounded forward pass must reject poisoned Layer 2 Rowq8 scale")
        .to_string();
    assert!(
        err_stream.contains("non-finite quantization scale"),
        "unexpected bounded stream error: {}",
        err_stream
    );
    drop(eng_w2);
    let _ = std::fs::remove_file(&rowq8_path);

    // Case B: Poison Blockq8 f16 scale in `blk.3.ffn_gate.weight` with +Inf (0x7C00)
    // For `[512, 1536]`, panel = (1536/4) * (512/32) * 128 = 512 * 1536 B, scales follow immediately.
    let poisoned_blockq8 =
        mutate_tensor_and_reseal(&clean_bytes, "blk.3.ffn_gate.weight", |payload| {
            let scale_off = (synth.d_model * synth.d_ffn) + 6;
            payload[scale_off..scale_off + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
        });
    let blockq8_path = temp_test_path("poisoned_blockq8_inf.geru");
    std::fs::write(&blockq8_path, &poisoned_blockq8).unwrap();

    let err_bq_w0 = match GeruEngine::open(
        &blockq8_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: None,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("full-resident open must reject +Inf Blockq8 scale"),
        Err(e) => e.to_string(),
    };
    assert!(
        err_bq_w0.contains("non-finite quantization scale"),
        "unexpected full-resident Blockq8 error: {}",
        err_bq_w0
    );

    let mut eng_bq_w2 = GeruEngine::open(
        &blockq8_path,
        EngineConfig {
            num_threads: 2,
            max_ram_mb: Some(cap_2_mb),
            stream_slots: Some(2),
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("bounded max_ram_mb open should defer Blockq8 scale check");
    assert!(!eng_bq_w2.cpu_residency_plan().unwrap().is_full_resident);
    let err_bq_stream = eng_bq_w2
        .embed("Hello world")
        .expect_err("bounded forward pass must reject poisoned Layer 3 Blockq8 scale")
        .to_string();
    assert!(
        err_bq_stream.contains("non-finite quantization scale"),
        "unexpected bounded Blockq8 stream error: {}",
        err_bq_stream
    );
    drop(eng_bq_w2);
    let _ = std::fs::remove_file(&blockq8_path);
}

#[test]
fn test_standalone_geru_non_finite_1d_norm_rejected_at_open() {
    let synth = SyntheticQwen3Weights::generate();
    let clean_path = temp_test_path("clean_for_norm_poison.geru");
    synth.write_standalone_geru(&clean_path);
    let clean_bytes = std::fs::read(&clean_path).expect("read clean standalone .geru");
    let _ = std::fs::remove_file(&clean_path);

    let poisoned_norm =
        mutate_tensor_and_reseal(&clean_bytes, "blk.1.attn_norm.weight", |payload| {
            payload[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        });
    let norm_path = temp_test_path("poisoned_norm.geru");
    std::fs::write(&norm_path, &poisoned_norm).unwrap();

    for max_ram_mb in [None, Some(128u64)] {
        let err = match GeruEngine::open(
            &norm_path,
            EngineConfig {
                num_threads: 2,
                max_ram_mb,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        ) {
            Ok(_) => panic!("open with max_ram_mb={:?} must reject NaN 1D norm weight", max_ram_mb),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("non-finite float in 'attn_norm'"),
            "unexpected norm error for max_ram_mb={:?}: {}",
            max_ram_mb,
            err
        );
    }

    let _ = std::fs::remove_file(&norm_path);
}

#[test]
fn test_unified_i8_zero_copy_requant_cache_layers_all_and_bounded() {
    use geru_rt::format::{GpuTransformSpec, LAYOUT_UNIFIED_FAST_ROW};
    use geru_rt::requant::{
        requant_slice_to_unified_i8_row_g128_aux_into, requant_slice_to_unified_i8_row_into,
        unified_i8_row_g128_aux_payload_len_checked, unified_i8_row_payload_len_checked,
        GpuRepackSrcKind, GpuWeightTransform,
    };

    let layers = 4usize;
    let d_model = 512usize;
    let d_ffn = 1536usize;
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = 320usize;

    let synth = SyntheticQwen3Weights::generate();
    let det_vals = |salt: usize, n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = ((i.wrapping_mul(17).wrapping_add(salt * 131)) as f32 * 0.037).sin() * scale;
                let bf = f32_to_bf16(v);
                f32::from_bits((bf as u32) << 16)
            })
            .collect()
    };

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-unified-row".to_string(),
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
        tokens: synth.tokens.clone(),
        merges: synth.merges.clone(),
        token_types: synth.token_types.clone(),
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
        GeruKvValue::String(LAYOUT_UNIFIED_FAST_ROW.to_string()),
    );
    GpuTransformSpec {
        gamma_folded: false,
        gamma_folded_roles: String::new(),
        hadamard_block: 128,
        hadamard_roles: "qkv,wo,gate_up,wdown".to_string(),
        hadamard_2pass_roles: String::new(),
    }
    .write_kv_map(&mut kv);

    let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let f32_to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
        }
        out
    };

    let tok_vals = det_vals(1, d_model * vocab_size, 0.4);
    let out_norm_vals: Vec<f32> = (0..d_model).map(|i| 0.9 + 0.001 * (i as f32)).collect();
    let mut plans = vec![
        (
            GeruTensorPlan {
                name: "token_embd.weight".to_string(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::BF16,
                shape: vec![d_model as u64, vocab_size as u64],
            },
            f32_to_bf16_bytes(&tok_vals),
        ),
        (
            GeruTensorPlan {
                name: "output_norm.weight".to_string(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::OutputNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![d_model as u64],
            },
            f32_to_bytes(&out_norm_vals),
        ),
    ];

    for l in 0..layers {
        let li = l as i32;
        let salt = 100 + l * 20;
        let norm_a: Vec<f32> = (0..d_model).map(|i| 0.95 + 0.001 * ((i + l) as f32)).collect();
        let norm_f: Vec<f32> = (0..d_model).map(|i| 0.92 + 0.001 * ((i + l) as f32)).collect();
        let qn: Vec<f32> = (0..head_dim).map(|i| 0.9 + 0.002 * (i as f32)).collect();
        let kn: Vec<f32> = (0..head_dim).map(|i| 0.9 + 0.002 * (i as f32)).collect();

        for (name, role, vals) in [
            (format!("blk.{l}.attn_norm.weight"), TensorRole::AttnNorm, norm_a),
            (format!("blk.{l}.ffn_norm.weight"), TensorRole::FfnNorm, norm_f),
            (format!("blk.{l}.attn_q_norm.weight"), TensorRole::AttnQNorm, qn),
            (format!("blk.{l}.attn_k_norm.weight"), TensorRole::AttnKNorm, kn),
        ] {
            let len = vals.len();
            plans.push((
                GeruTensorPlan {
                    name,
                    modality: ModalityDomain::TextBackbone,
                    role,
                    layer_index: li,
                    encoding: StorageEncoding::F32,
                    shape: vec![len as u64],
                },
                f32_to_bytes(&vals),
            ));
        }

        for (sub, role, in_d, out_d, s_off, g128) in [
            ("attn_q", TensorRole::AttnQ, d_model, q_dim, 1, false),
            ("attn_k", TensorRole::AttnK, d_model, kv_dim, 2, false),
            ("attn_v", TensorRole::AttnV, d_model, kv_dim, 3, false),
            ("attn_output", TensorRole::AttnOut, q_dim, d_model, 4, false),
            ("ffn_gate", TensorRole::FfnGate, d_model, d_ffn, 5, false),
            ("ffn_up", TensorRole::FfnUp, d_model, d_ffn, 6, false),
            ("ffn_down", TensorRole::FfnDown, d_ffn, d_model, 7, true),
        ] {
            let w_f32 = det_vals(salt + s_off, in_d * out_d, 0.15);
            let raw = f32_to_bytes(&w_f32);
            let total_len = if g128 {
                unified_i8_row_g128_aux_payload_len_checked(in_d, out_d).unwrap()
            } else {
                unified_i8_row_payload_len_checked(in_d, out_d).unwrap()
            };
            let mut payload = vec![0u8; total_len];
            let xform = GpuWeightTransform { gamma: None, hadamard_128: true, hadamard_2pass: false };
            if g128 {
                requant_slice_to_unified_i8_row_g128_aux_into(
                    &raw,
                    GpuRepackSrcKind::F32,
                    in_d,
                    out_d,
                    2,
                    xform,
                    &mut payload,
                )
                .unwrap();
            } else {
                requant_slice_to_unified_i8_row_into(
                    &raw,
                    GpuRepackSrcKind::F32,
                    in_d,
                    out_d,
                    2,
                    xform,
                    &mut payload,
                )
                .unwrap();
            }
            plans.push((
                GeruTensorPlan {
                    name: format!("blk.{l}.{sub}.weight"),
                    modality: ModalityDomain::TextBackbone,
                    role,
                    layer_index: li,
                    encoding: if g128 {
                        StorageEncoding::UnifiedI8RowG128Aux
                    } else {
                        StorageEncoding::UnifiedI8Row
                    },
                    shape: vec![in_d as u64, out_d as u64],
                },
                payload,
            ));
        }
    }

    let path = temp_test_path("unified_zero_copy.geru");
    let writer_plans: Vec<GeruTensorPlan> = plans.iter().map(|(p, _)| p.clone()).collect();
    let mut writer = GeruStreamingWriter::begin(
        &path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
        MODALITY_TEXT,
        [0xAB; 32],
        &kv,
        &writer_plans,
    )
    .expect("begin unified .geru");
    for (plan, data) in &plans {
        writer.write_next_tensor(&plan.name, data).expect("write tensor");
    }
    writer.finish().expect("finish unified .geru");

    // 1. Open with max_ram_mb=None (full resident): zero-copy unified_views, 0 rowq8/gpu_tc repacks
    let mut eng_all = GeruEngine::open(
        &path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: None,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open unified max_ram_mb=None");
    let plan_all = eng_all.cpu_residency_plan().expect("cpu plan").clone();
    assert!(plan_all.is_full_resident);
    let layer_bytes = compute_cpu_layer_bytes(&eng_all);
    let cap_2_mb =
        budget_mb_for_target_cpu_layers(&layer_bytes, plan_all.fixed_overhead_bytes, 2, 2);
    let rq_all = eng_all.requant_cache.as_ref().expect("requant cache");
    assert_eq!(rq_all.unified_view_count(), layers * 7);
    let (rq_c, bq_c, spec_c) = rq_all.view_and_spec_counts();
    assert_eq!((rq_c, bq_c, spec_c), (0, 0, 0), "unified must do 0 heap repacks");

    // 2. Open with bounded max_ram_mb targeting 2 layers: ALSO zero-copy unified_views, 0 heap repacks!
    let mut eng_l2 = GeruEngine::open(
        &path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(cap_2_mb),
            stream_slots: Some(2),
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open unified bounded max_ram_mb");
    assert!(!eng_l2.cpu_residency_plan().unwrap().is_full_resident);
    let rq_l2 = eng_l2.requant_cache.as_ref().expect("requant cache l2");
    assert_eq!(rq_l2.unified_view_count(), layers * 7);
    assert_eq!(rq_l2.view_and_spec_counts(), (0, 0, 0));

    let tokens: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 261];
    let (emb_all, _) = eng_all.embed_tokens(&tokens, false).expect("embed all");
    let (emb_l2, _) = eng_l2.embed_tokens(&tokens, false).expect("embed l2");
    let cos = cosine_similarity_f32(&emb_all.fp32, &emb_l2.fp32);
    assert!(cos >= 0.999999, "unified layers=all vs layers=2 mismatch: cos={cos}");

    // Also verify ragged batch path
    let (batch_emb, _) = eng_all
        .embed_batch_budgeted(vec![tokens[..5].to_vec(), tokens.clone()])
        .expect("embed batch");
    let cos_b = cosine_similarity_f32(&emb_all.fp32, &batch_emb[1].fp32);
    assert!(cos_b >= 0.99999, "unified single vs ragged batch mismatch: cos={cos_b}");

    drop(eng_all);
    drop(eng_l2);
    let _ = std::fs::remove_file(&path);
}

