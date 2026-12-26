// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration & security audit tests for `geru-pack`:
//! 1. Direct `Safetensors` (`BF16`) -> standalone `.geru` (`v0.1`) conversion across both
//!    single-file (`model.safetensors`, `"a b"` merges) and multi-shard (`model.safetensors.index.json`,
//!    `[["a", "b"]]` pair-array merges) HuggingFace directories, including `[PADxxxx]` vocabulary
//!    padding, `TemplateProcessing` `add_eos_token` detection, and `1_Pooling/config.json`.
//! 2. Cryptographic `--source` manifest verification (`verify_geru_file`) and tamper detection.
//! 3. `compare_standalone_vs_gguf` 6-stage mathematical audit (`BF16` subnormal preservation vs `FP16`
//!    underflow, `Rowq8` & `Blockq8` VNNI byte/LSB comparison, 1D RMSNorms, tokenizer & E2E cosine).
//! 4. `GGUF` -> standalone `.geru` (`convert_gguf_to_standalone_geru`) roundtrip and parity audit.
//! 5. Adversarial `Safetensors` rejections: overlapping `data_offsets`, truncated shards, `> 64 MiB`
//!    and `u64::MAX` `header_len`, shape/offset mismatch, and symlink / NTFS junction refusal.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use geru_pack::compare::compare_standalone_vs_gguf;
use geru_pack::gguf_convert::{
    convert_gguf_to_standalone_geru, convert_gguf_to_standalone_geru_with_options_ex,
    convert_gguf_to_standalone_geru_with_options_full,
};
use geru_pack::hf_convert::{
    convert_hf_to_standalone_geru, convert_hf_to_standalone_geru_with_options,
    convert_hf_to_standalone_geru_with_options_ex, convert_hf_to_standalone_geru_with_options_full,
    convert_hf_to_standalone_geru_with_profile,
};
use geru_pack::safetensors::{SafetensorsBundle, MAX_SAFETENSORS_HEADER_BYTES};
use geru_pack::{verify_geru_file, PackProfile};
use geru_rt::format::{
    keys, GeruContainerView, GeruKvValue, GpuModalitySpec, GpuTransformSpec, StorageEncoding,
    TensorRole,
};
use geru_rt::embedding::cosine_similarity_f32;
use geru_rt::engine::{EngineConfig, GeruEngine};
use geru_rt::quant::{f32_to_bf16, f32_to_f16};
use serde_json::json;

fn temp_test_dir(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("geru_pack_audit_{}_{}_{}", std::process::id(), tag, n));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

struct SyntheticHfFixture {
    layers: usize,
    d_model: usize,
    d_ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    base_vocab_tokens: Vec<String>,
    full_gguf_tokens: Vec<String>,
    token_types: Vec<i32>,
    merges: Vec<(String, String)>,
    /// `(hf_name, gguf_name, pytorch_shape, ggml_shape, f32_values)`
    tensors: Vec<(String, String, Vec<u64>, Vec<u64>, Vec<f32>)>,
}

impl SyntheticHfFixture {
    fn build() -> Self {
        // Every 2D GEMM weight is >= 1.0 MiB in FP16/BF16 (kv = 512*1024*2B = 1 MiB,
        // q/o/gate/up/down = 1024*1024*2B = 2 MiB) so both standalone .geru and in-RAM
        // GGUF pack exercise 100% real Rowq8 + Blockq8 panel packing in `compare_standalone_vs_gguf`!
        Self::build_with_dims(2, 1024, 1024, 8, 4, 128)
    }

    fn build_tiny() -> Self {
        Self::build_with_dims(1, 64, 128, 4, 2, 16)
    }

    fn build_with_dims(
        layers: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab_size = 320usize; // exceeds 262 base+added tokens to exercise [PADxxxx] unused padding!

        let mut base_vocab_tokens = gpt2_byte_vocab_256();
        base_vocab_tokens.push("He".to_string()); // 256
        base_vocab_tokens.push("ll".to_string()); // 257
        base_vocab_tokens.push("llo".to_string()); // 258
        base_vocab_tokens.push("\u{0120}w".to_string()); // 259
        base_vocab_tokens.push("\u{0120}wo".to_string()); // 260
        // 261 will be added_token `<|endoftext|>` (`special: true`)

        let mut full_gguf_tokens = base_vocab_tokens.clone();
        full_gguf_tokens.push("<|endoftext|>".to_string()); // 261
        while full_gguf_tokens.len() < vocab_size {
            full_gguf_tokens.push(format!("[PAD{}]", full_gguf_tokens.len()));
        }

        let mut token_types = vec![1i32; vocab_size];
        token_types[261] = 3; // Control
        for t in token_types.iter_mut().skip(262) {
            *t = 5; // Unused PAD
        }

        let merges = vec![
            ("H".to_string(), "e".to_string()),
            ("l".to_string(), "l".to_string()),
            ("ll".to_string(), "o".to_string()),
            ("\u{0120}".to_string(), "w".to_string()),
            ("\u{0120}w".to_string(), "o".to_string()),
        ];

        let det_bf16_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    // Sum of 3 deterministic SplitMix64 uniforms -> zero-mean quasi-Gaussian
                    // weights (no artificial single-tone Walsh spike or row cancellation).
                    let mut z = (salt as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let mut u_sum = 0.0f32;
                    for _ in 0..3 {
                        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut x = z;
                        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        x ^= x >> 31;
                        let u = ((x >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) - 0.5;
                        u_sum += u;
                    }
                    let v = bias + u_sum * (scale * 1.15);
                    let bf = f32_to_bf16(v);
                    f32::from_bits((bf as u32) << 16)
                })
                .collect()
        };

        let mut embd_vals = det_bf16_vals(1, vocab_size * d_model, 0.40, 0.0);
        // Inject explicit subnormal (< 2^-14 = 6.1035e-5) and FP16-underflow (< 2^-25 = 2.98e-8) BF16 values
        // into unused rows so `compare_standalone_vs_gguf` exercises subnormal + underflow counters!
        let subnormal_bf = f32_to_bf16(1.5e-5);
        let underflow_bf = f32_to_bf16(1.0e-8);
        embd_vals[300 * d_model] = f32::from_bits((subnormal_bf as u32) << 16);
        embd_vals[300 * d_model + 1] = f32::from_bits((underflow_bf as u32) << 16);

        let mut tensors = Vec::new();
        tensors.push((
            "model.embed_tokens.weight".to_string(),
            "token_embd.weight".to_string(),
            vec![vocab_size as u64, d_model as u64],
            vec![d_model as u64, vocab_size as u64],
            embd_vals,
        ));
        tensors.push((
            "model.norm.weight".to_string(),
            "output_norm.weight".to_string(),
            vec![d_model as u64],
            vec![d_model as u64],
            det_bf16_vals(2, d_model, 0.04, 1.0),
        ));

        for l in 0..layers {
            let s = 20 + l * 20;
            tensors.push((
                format!("model.layers.{}.input_layernorm.weight", l),
                format!("blk.{}.attn_norm.weight", l),
                vec![d_model as u64],
                vec![d_model as u64],
                det_bf16_vals(s + 1, d_model, 0.04, 1.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.q_norm.weight", l),
                format!("blk.{}.attn_q_norm.weight", l),
                vec![head_dim as u64],
                vec![head_dim as u64],
                det_bf16_vals(s + 2, head_dim, 0.04, 1.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.k_norm.weight", l),
                format!("blk.{}.attn_k_norm.weight", l),
                vec![head_dim as u64],
                vec![head_dim as u64],
                det_bf16_vals(s + 3, head_dim, 0.04, 1.0),
            ));
            tensors.push((
                format!("model.layers.{}.post_attention_layernorm.weight", l),
                format!("blk.{}.ffn_norm.weight", l),
                vec![d_model as u64],
                vec![d_model as u64],
                det_bf16_vals(s + 4, d_model, 0.04, 1.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.q_proj.weight", l),
                format!("blk.{}.attn_q.weight", l),
                vec![q_dim as u64, d_model as u64],
                vec![d_model as u64, q_dim as u64],
                det_bf16_vals(s + 5, q_dim * d_model, 0.25, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.k_proj.weight", l),
                format!("blk.{}.attn_k.weight", l),
                vec![kv_dim as u64, d_model as u64],
                vec![d_model as u64, kv_dim as u64],
                det_bf16_vals(s + 6, kv_dim * d_model, 0.25, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.v_proj.weight", l),
                format!("blk.{}.attn_v.weight", l),
                vec![kv_dim as u64, d_model as u64],
                vec![d_model as u64, kv_dim as u64],
                det_bf16_vals(s + 7, kv_dim * d_model, 0.25, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.self_attn.o_proj.weight", l),
                format!("blk.{}.attn_output.weight", l),
                vec![d_model as u64, q_dim as u64],
                vec![q_dim as u64, d_model as u64],
                det_bf16_vals(s + 8, d_model * q_dim, 0.20, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.mlp.gate_proj.weight", l),
                format!("blk.{}.ffn_gate.weight", l),
                vec![d_ffn as u64, d_model as u64],
                vec![d_model as u64, d_ffn as u64],
                det_bf16_vals(s + 9, d_ffn * d_model, 0.22, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.mlp.up_proj.weight", l),
                format!("blk.{}.ffn_up.weight", l),
                vec![d_ffn as u64, d_model as u64],
                vec![d_model as u64, d_ffn as u64],
                det_bf16_vals(s + 10, d_ffn * d_model, 0.22, 0.0),
            ));
            tensors.push((
                format!("model.layers.{}.mlp.down_proj.weight", l),
                format!("blk.{}.ffn_down.weight", l),
                vec![d_model as u64, d_ffn as u64],
                vec![d_ffn as u64, d_model as u64],
                det_bf16_vals(s + 11, d_model * d_ffn, 0.18, 0.0),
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
            base_vocab_tokens,
            full_gguf_tokens,
            token_types,
            merges,
            tensors,
        }
    }

    fn write_hf_configs(&self, dir: &Path, pair_merges_format: bool) {
        let cfg = json!({
            "architectures": ["Qwen3Model"],
            "model_type": "qwen3",
            "hidden_size": self.d_model,
            "intermediate_size": self.d_ffn,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.n_heads,
            "num_key_value_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "bos_token_id": 261,
            "eos_token_id": 261,
            "pad_token_id": 261,
            "torch_dtype": "bfloat16"
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let pool_dir = dir.join("1_Pooling");
        std::fs::create_dir_all(&pool_dir).unwrap();
        let pool_cfg = json!({
            "word_embedding_dimension": self.d_model,
            "pooling_mode_cls_token": false,
            "pooling_mode_mean_tokens": false,
            "pooling_mode_lasttoken": true
        });
        std::fs::write(
            pool_dir.join("config.json"),
            serde_json::to_vec_pretty(&pool_cfg).unwrap(),
        )
        .unwrap();

        let mut vocab_map = serde_json::Map::new();
        for (id, tok) in self.base_vocab_tokens.iter().enumerate() {
            vocab_map.insert(tok.clone(), json!(id as u32));
        }
        let merges_json = if pair_merges_format {
            json!(self
                .merges
                .iter()
                .map(|(a, b)| vec![a.clone(), b.clone()])
                .collect::<Vec<_>>())
        } else {
            json!(self
                .merges
                .iter()
                .map(|(a, b)| format!("{} {}", a, b))
                .collect::<Vec<_>>())
        };

        let tok_json = json!({
            "version": "1.0",
            "added_tokens": [
                {
                    "id": 261,
                    "content": "<|endoftext|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
                        "behavior": "Isolated"
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "<|endoftext|>": { "id": "<|endoftext|>", "ids": [261], "tokens": ["<|endoftext|>"] }
                }
            },
            "model": {
                "type": "BPE",
                "vocab": vocab_map,
                "merges": merges_json
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec_pretty(&tok_json).unwrap(),
        )
        .unwrap();

        let tok_cfg = json!({
            "bos_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "add_bos_token": false
            // Intentionally omit add_eos_token here so TemplateProcessing detection sets add_eos_token = true!
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_vec_pretty(&tok_cfg).unwrap(),
        )
        .unwrap();
    }

    fn write_single_shard_hf_dir(&self, dir: &Path) {
        self.write_hf_configs(dir, false);
        let refs: Vec<(&str, &[u64], &[f32])> = self
            .tensors
            .iter()
            .map(|(hf, _, shape, _, vals)| (hf.as_str(), shape.as_slice(), vals.as_slice()))
            .collect();
        write_bf16_safetensors_file(&dir.join("model.safetensors"), &refs);
    }

    fn write_two_shard_hf_dir(&self, dir: &Path) {
        self.write_hf_configs(dir, true);
        let mid = self.tensors.len() / 2;
        let shard1_name = "model-00001-of-00002.safetensors";
        let shard2_name = "model-00002-of-00002.safetensors";

        let refs1: Vec<(&str, &[u64], &[f32])> = self.tensors[..mid]
            .iter()
            .map(|(hf, _, shape, _, vals)| (hf.as_str(), shape.as_slice(), vals.as_slice()))
            .collect();
        let refs2: Vec<(&str, &[u64], &[f32])> = self.tensors[mid..]
            .iter()
            .map(|(hf, _, shape, _, vals)| (hf.as_str(), shape.as_slice(), vals.as_slice()))
            .collect();

        write_bf16_safetensors_file(&dir.join(shard1_name), &refs1);
        write_bf16_safetensors_file(&dir.join(shard2_name), &refs2);

        let mut weight_map = BTreeMap::new();
        for (hf, _, _, _, _) in &self.tensors[..mid] {
            weight_map.insert(hf.clone(), shard1_name.to_string());
        }
        for (hf, _, _, _, _) in &self.tensors[mid..] {
            weight_map.insert(hf.clone(), shard2_name.to_string());
        }
        let idx_json = json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&idx_json).unwrap(),
        )
        .unwrap();
    }

    fn write_reference_fp16_gguf(&self, path: &Path) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&22u64.to_le_bytes()); // metadata count

        push_gguf_str(&mut buf, "general.architecture", "qwen3");
        push_gguf_str(&mut buf, "general.name", "synthetic-qwen3");
        push_gguf_u32(&mut buf, "qwen3.block_count", self.layers as u32);
        push_gguf_u32(&mut buf, "qwen3.embedding_length", self.d_model as u32);
        push_gguf_u32(&mut buf, "qwen3.feed_forward_length", self.d_ffn as u32);
        push_gguf_u32(&mut buf, "qwen3.attention.head_count", self.n_heads as u32);
        push_gguf_u32(&mut buf, "qwen3.attention.head_count_kv", self.n_kv_heads as u32);
        push_gguf_u32(&mut buf, "qwen3.attention.key_length", self.head_dim as u32);
        push_gguf_f32(&mut buf, "qwen3.rope.freq_base", 1_000_000.0);
        push_gguf_f32(&mut buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        push_gguf_u32(&mut buf, "qwen3.context_length", 8192);
        push_gguf_u32(&mut buf, "qwen3.pooling_type", 3); // LastToken

        let merge_strs: Vec<String> = self
            .merges
            .iter()
            .map(|(a, b)| format!("{} {}", a, b))
            .collect();
        push_gguf_str(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_gguf_str(&mut buf, "tokenizer.ggml.pre", "qwen2");
        push_gguf_str_arr(&mut buf, "tokenizer.ggml.tokens", &self.full_gguf_tokens);
        push_gguf_str_arr(&mut buf, "tokenizer.ggml.merges", &merge_strs);
        push_gguf_i32_arr(&mut buf, "tokenizer.ggml.token_type", &self.token_types);
        push_gguf_u32(&mut buf, "tokenizer.ggml.bos_token_id", 261);
        push_gguf_u32(&mut buf, "tokenizer.ggml.eos_token_id", 261);
        push_gguf_u32(&mut buf, "tokenizer.ggml.padding_token_id", 261);
        push_gguf_bool(&mut buf, "tokenizer.ggml.add_bos_token", false);
        push_gguf_bool(&mut buf, "tokenizer.ggml.add_eos_token", true);

        // 1D norms -> F32 (0), 2D weights -> F16 (1) to replicate convert_hf_to_gguf.py FP16 behavior!
        let mut rel_off = 0u64;
        for (_, gguf_name, _, ggml_dims, vals) in &self.tensors {
            buf.extend_from_slice(&(gguf_name.len() as u64).to_le_bytes());
            buf.extend_from_slice(gguf_name.as_bytes());
            buf.extend_from_slice(&(ggml_dims.len() as u32).to_le_bytes());
            for &d in ggml_dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            let ty = if ggml_dims.len() == 1 { 0u32 } else { 1u32 }; // F32 vs F16
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
            let blen = if ggml_dims.len() == 1 {
                (vals.len() * 4) as u64
            } else {
                (vals.len() * 2) as u64
            };
            rel_off += (blen + 31) & !31;
        }

        while buf.len() % 32 != 0 {
            buf.push(0);
        }

        for (_, _, _, ggml_dims, vals) in &self.tensors {
            let start_len = buf.len();
            if ggml_dims.len() == 1 {
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                for &v in vals {
                    buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            let written = buf.len() - start_len;
            let pad = ((written + 31) & !31) - written;
            buf.resize(buf.len() + pad, 0);
        }

        std::fs::write(path, &buf).expect("write synthetic FP16 GGUF");
    }
}

fn write_bf16_safetensors_file(path: &Path, tensors: &[(&str, &[u64], &[f32])]) {
    let mut header_map = serde_json::Map::new();
    header_map.insert("__metadata__".to_string(), json!({ "format": "pt" }));
    let mut cur_off = 0u64;
    let mut raw_payload = Vec::new();

    for &(name, shape, vals) in tensors {
        let byte_len = (vals.len() * 2) as u64;
        header_map.insert(
            name.to_string(),
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [cur_off, cur_off + byte_len]
            }),
        );
        for &v in vals {
            raw_payload.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        cur_off += byte_len;
    }

    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    let mut f = std::fs::File::create(path).expect("create safetensors shard");
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&raw_payload).unwrap();
    f.flush().unwrap();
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

fn push_gguf_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val.as_bytes());
}

fn push_gguf_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(val));
}

fn push_gguf_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
}

fn push_gguf_i32_arr(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[test]
fn test_single_and_sharded_bf16_safetensors_pack_verify_and_compare() {
    let root = temp_test_dir("hf_pack_compare");
    let single_hf = root.join("hf_single");
    let sharded_hf = root.join("hf_sharded");
    std::fs::create_dir_all(&single_hf).unwrap();
    std::fs::create_dir_all(&sharded_hf).unwrap();

    let fx = SyntheticHfFixture::build();
    fx.write_single_shard_hf_dir(&single_hf);
    fx.write_two_shard_hf_dir(&sharded_hf);

    let single_geru = root.join("single.geru");
    let sharded_geru = root.join("sharded.geru");
    let ref_gguf = root.join("ref_fp16.gguf");
    let report_json = root.join("compare_report.json");
    fx.write_reference_fp16_gguf(&ref_gguf);

    let rep_single = convert_hf_to_standalone_geru(&single_hf, &single_geru, 2)
        .expect("pack single-shard BF16 Safetensors");
    let rep_sharded = convert_hf_to_standalone_geru(&sharded_hf, &sharded_geru, 2)
        .expect("pack two-shard BF16 Safetensors");

    assert_eq!(rep_single.vocab_size, 320);
    assert_eq!(rep_single.tensor_count, rep_sharded.tensor_count);
    assert_eq!(rep_single.output_bytes, rep_sharded.output_bytes);
    assert_eq!(rep_single.layers_region_bytes, rep_sharded.layers_region_bytes);
    assert_eq!(rep_single.data_section_offset, rep_sharded.data_section_offset);
    let single_bytes = std::fs::read(&single_geru).unwrap();
    let sharded_bytes = std::fs::read(&sharded_geru).unwrap();
    let data_off = rep_single.data_section_offset as usize;
    let footer_len = geru_rt::format::FOOTER_SIZE as usize;
    let single_payload_end = single_bytes.len() - footer_len;
    let sharded_payload_end = sharded_bytes.len() - footer_len;
    assert_eq!(
        &single_bytes[data_off..single_payload_end],
        &sharded_bytes[data_off..sharded_payload_end],
        "Packed tensor payloads must be 100% byte-identical across single-shard vs multi-shard!"
    );
    assert_eq!(&single_bytes[single_bytes.len() - 8..], &geru_rt::format::FOOTER_MAGIC);
    assert_eq!(&sharded_bytes[sharded_bytes.len() - 8..], &geru_rt::format::FOOTER_MAGIC);
    assert_ne!(
        &single_bytes[single_payload_end..],
        &sharded_bytes[sharded_payload_end..],
        "Trailing v0.1 GeruFooter must bind distinct source_manifest_sha256 / meta_sha256 digests"
    );
    drop(single_bytes);
    drop(sharded_bytes);

    // Verify cryptographic --source manifest binding
    let ok_single = verify_geru_file(&single_geru, Some(&single_hf)).expect("verify single --source");
    assert!(ok_single.contains("VERIFIED"));
    let ok_sharded =
        verify_geru_file(&sharded_geru, Some(&sharded_hf)).expect("verify sharded --source");
    assert!(ok_sharded.contains("VERIFIED"));

    // Cross-verifying single.geru against sharded_hf must fail source_manifest_sha256 check!
    let mismatch_err = verify_geru_file(&single_geru, Some(&sharded_hf))
        .expect_err("different shard manifest must be rejected");
    assert!(mismatch_err.contains("source_manifest_sha256 mismatch"));

    // Both single-shard and multi-shard standalone .geru must produce bit-identical embeddings
    let mut eng1 = GeruEngine::open(
        &single_geru,
        EngineConfig {
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut eng2 = GeruEngine::open(
        &sharded_geru,
        EngineConfig {
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let (e1, _) = eng1.embed("Hello world test").unwrap();
    let (e2, _) = eng2.embed("Hello world test").unwrap();
    assert_eq!(e1.fp32, e2.fp32, "single-shard vs multi-shard embeddings must match bit-for-bit");
    drop(eng1);
    drop(eng2);

    // Run full 6-stage compare_standalone_vs_gguf audit!
    let cmp = compare_standalone_vs_gguf(&sharded_geru, &ref_gguf, Some(&report_json), 2)
        .expect("compare_standalone_vs_gguf must succeed");
    assert!(report_json.exists(), "JSON audit report must be written");
    assert!(cmp.hyperparams.exact_match, "hyperparams diff: {:?}", cmp.hyperparams.differences);
    assert!(cmp.tokenizer.exact_config_match);
    assert_eq!(cmp.tokenizer.token_strings_exact_matches, 320);
    assert_eq!(cmp.tokenizer.merges_exact_matches, 5);
    assert_eq!(cmp.tokenizer.token_types_exact_matches, 320);
    assert!(cmp.tokenizer.add_eos_standalone);
    assert_eq!(cmp.tokenizer.diverse_prompts_match_pct, 100.0);

    // Verify BF16 subnormal & FP16 underflow detection in token_embd.weight
    assert!(cmp.token_embd.fp16_subnormal_range_elems >= 2);
    assert!(cmp.token_embd.fp16_underflow_to_zero_elems >= 1);
    assert_eq!(cmp.token_embd.normal_range_max_abs_diff, 0.0);

    // Verify default `unified_fast_row` layout: 0 1D tensors in layers_region, UnifiedI8Row + UnifiedI8RowG128Aux
    {
        let raw = std::fs::read(&sharded_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW)
        );
        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv())
            .expect("valid GPU DMA metadata")
            .expect("GPU DMA metadata present");
        assert_eq!(
            gpu_spec.panel_encoding,
            "unified_i8_row+unified_i8_row_g128_aux"
        );
        assert_eq!(gpu_spec.min_scale_align, 64);
        let mut unified_row_count = 0usize;
        let mut unified_g128_aux_count = 0usize;
        for t in view.tensors() {
            if t.layer_index >= 0 {
                assert_eq!(
                    t.n_dims, 2,
                    "1D tensor '{}' must live outside layers_region in unified profile",
                    t.name
                );
            }
            assert_ne!(t.role, TensorRole::FfnGateUpTwin);
            if t.encoding == StorageEncoding::UnifiedI8RowG128Aux {
                unified_g128_aux_count += 1;
            } else if t.encoding == StorageEncoding::UnifiedI8Row {
                unified_row_count += 1;
            }
        }
        assert_eq!(unified_g128_aux_count, 2);
        assert_eq!(unified_row_count, 12);
        let xform = GpuTransformSpec::from_kv_map(view.kv()).expect("valid GPU transform metadata");
        assert!(!xform.gamma_folded);
        assert_eq!(xform.hadamard_block, 128);
        assert_eq!(xform.hadamard_roles, "qkv,wo,gate_up,wdown");
    }

    // Verify `--no-hadamard` disables the Hadamard transform cleanly while preserving GPU-tiled INT8 layout.
    let no_h_geru = root.join("sharded_no_hadamard.geru");
    convert_hf_to_standalone_geru_with_options(
        &sharded_hf,
        &no_h_geru,
        2,
        PackProfile::Gpu,
        false,
    )
    .expect("pack GPU --no-hadamard");
    {
        let raw_noh = std::fs::read(&no_h_geru).unwrap();
        let view_noh = GeruContainerView::parse_and_validate(&raw_noh).unwrap();
        let xform_noh =
            GpuTransformSpec::from_kv_map(view_noh.kv()).expect("valid default GPU transform metadata");
        assert!(!xform_noh.gamma_folded);
        assert_eq!(xform_noh.hadamard_block, 0);
        assert!(xform_noh.hadamard_roles.is_empty());
    }
    let cmp_noh = compare_standalone_vs_gguf(&no_h_geru, &ref_gguf, None, 2)
        .expect("compare --no-hadamard vs gguf");
    assert_eq!(cmp_noh.gemm_matrices.overall.matrix_count, 14);
    assert_eq!(cmp_noh.gemm_matrices.overall.within_1_lsb_pct, 100.0);

    // Verify 1D norms & GEMM quantized panels (`UnifiedI8Row` + `UnifiedI8RowG128Aux` vs `H_128`-transformed reference)
    assert_eq!(cmp.norms_1d.max_abs_diff, 0.0);
    assert_eq!(cmp.gemm_matrices.overall.matrix_count, 14);
    assert_eq!(cmp.gemm_matrices.overall.within_1_lsb_pct, 100.0);
    assert!(
        cmp.gemm_matrices.overall.dequant_cosine_min > 0.99999,
        "unexpectedly low dequant_cosine_min: {}",
        cmp.gemm_matrices.overall.dequant_cosine_min
    );
    assert!(cmp.end_to_end_embeddings.all_tokens_identical);
    // Verify sharded unified .geru matches CPU vs GPU closely even without host VNNI
    {
        let p = "Q4 FY2026 Consolidated Revenue: $14,892.4M (+18.7% YoY); Operating Margin 34.2%; Free Cash Flow $4.12B.";
        let mut es_c = GeruEngine::open(
            &sharded_geru,
            EngineConfig {
                num_threads: 2,
                device: geru_rt::engine::DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let (ac, _) = es_c.embed(p).unwrap();
        match GeruEngine::open(
            &sharded_geru,
            EngineConfig {
                num_threads: 2,
                device: geru_rt::engine::DevicePreference::Gpu,
                ..Default::default()
            },
        ) {
            Ok(mut es_g) => {
                let (ag, _) = es_g.embed(p).unwrap();
                let cos_cg = cosine_similarity_f32(&ac.fp32, &ag.fp32);
                assert!(cos_cg > 0.999, "unified CPU vs GPU cosine={} < 0.999", cos_cg);
            }
            Err(e) if e.to_string().contains("[GERU-GPU]") => {}
            Err(e) => panic!("unexpected GPU open failure: {}", e),
        }
    }
    if geru_rt::kernels::has_vnni() {
        let worst = cmp
            .end_to_end_embeddings
            .per_prompt
            .iter()
            .min_by(|a, b| a.cosine_similarity.total_cmp(&b.cosine_similarity));
        assert!(
            cmp.end_to_end_embeddings.cosine_mean > 0.9985
                && cmp.end_to_end_embeddings.cosine_min > 0.998,
            "unified standalone vs fp16 GGUF cosine_mean={} cosine_min={} (expected mean > 0.9985, min > 0.998, worst={:?})",
            cmp.end_to_end_embeddings.cosine_mean,
            cmp.end_to_end_embeddings.cosine_min,
            worst
        );
    }

    // CLI layout & profile tests:
    // (a) default `geru-pack convert` emits `geru.layout = "unified_fast_row"`
    // (b) `--no-fast-per-row` emits `geru.layout = "group128_strict"`
    // (c) `--profile cpu` exits 3 (retired)
    // (d) `--no-fast-per-row --fast-per-row-smooth-wdown` exits 3 (mutually exclusive)
    let cli_default_out = root.join("cli_default_unified.geru");
    let st_def = std::process::Command::new(env!("CARGO_BIN_EXE_geru-pack"))
        .args([
            "convert",
            sharded_hf.to_str().unwrap(),
            "-o",
            cli_default_out.to_str().unwrap(),
        ])
        .output()
        .expect("run geru-pack convert default");
    assert!(st_def.status.success(), "default convert failed: {:?}", st_def);
    {
        let raw = std::fs::read(&cli_default_out).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW)
        );
    }

    let cli_strict_out = root.join("cli_no_fpr_strict.geru");
    let st_strict = std::process::Command::new(env!("CARGO_BIN_EXE_geru-pack"))
        .args([
            "convert",
            sharded_hf.to_str().unwrap(),
            "--no-fast-per-row",
            "-o",
            cli_strict_out.to_str().unwrap(),
        ])
        .output()
        .expect("run geru-pack convert --no-fast-per-row");
    assert!(st_strict.status.success(), "--no-fast-per-row convert failed: {:?}", st_strict);
    {
        let raw = std::fs::read(&cli_strict_out).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_GROUP128_STRICT)
        );
    }

    let cli_profile_cpu_out = root.join("cli_retired_profile_cpu.geru");
    let st_prof = std::process::Command::new(env!("CARGO_BIN_EXE_geru-pack"))
        .args([
            "convert",
            sharded_hf.to_str().unwrap(),
            "--profile",
            "cpu",
            "-o",
            cli_profile_cpu_out.to_str().unwrap(),
        ])
        .output()
        .expect("run geru-pack convert --profile cpu");
    assert_eq!(st_prof.status.code(), Some(3), "expected exit 3 for --profile cpu");
    assert!(!cli_profile_cpu_out.exists());

    let cli_conflict_out = root.join("cli_conflict.geru");
    let st_conf = std::process::Command::new(env!("CARGO_BIN_EXE_geru-pack"))
        .args([
            "convert",
            ref_gguf.to_str().unwrap(),
            "--no-fast-per-row",
            "--fast-per-row-smooth-wdown",
            "-o",
            cli_conflict_out.to_str().unwrap(),
        ])
        .output()
        .expect("run geru-pack convert conflicting flags");
    assert_eq!(st_conf.status.code(), Some(3), "expected exit 3 for conflicting flags");
    assert!(!cli_conflict_out.exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_gguf_to_standalone_geru_conversion() {
    let root = temp_test_dir("gguf_roundtrip");
    let fx = SyntheticHfFixture::build();
    let gguf_path = root.join("model_fp16.gguf");
    let standalone_out = root.join("from_gguf_standalone.geru");
    let sidecar_out = root.join("model_fp16.gguf.geru");
    fx.write_reference_fp16_gguf(&gguf_path);

    // 1. Convert GGUF -> standalone v0.1 .geru
    let rep = convert_gguf_to_standalone_geru(&gguf_path, &standalone_out, 2)
        .expect("convert GGUF to standalone .geru");
    assert_eq!(rep.vocab_size, 320);
    let verify_st =
        verify_geru_file(&standalone_out, Some(&gguf_path)).expect("verify GGUF standalone .geru");
    assert!(verify_st.contains("VERIFIED"));

    // 2. Verify identical embeddings between standalone .geru and in-RAM GGUF pack
    let cfg = EngineConfig {
        num_threads: 2,
        ..Default::default()
    };
    let mut eng_st = GeruEngine::open(&standalone_out, cfg.clone()).unwrap();
    let mut eng_gg = GeruEngine::open(&gguf_path, cfg).unwrap();
    assert!(
        !sidecar_out.exists(),
        "opening GGUF must not emit any .gguf.geru sidecar on disk"
    );
    let (e_st, _) = eng_st.embed("Hello world roundtrip").unwrap();
    let (e_gg, _) = eng_gg.embed("Hello world roundtrip").unwrap();
    let cos = cosine_similarity_f32(&e_st.fp32, &e_gg.fp32);
    if geru_rt::kernels::has_vnni() {
        assert!(
            cos > 0.9985,
            "GGUF->standalone unified .geru vs GGUF in-RAM cosine must exceed 0.9985, got {}",
            cos
        );
    } else {
        // On non-VNNI hosts, FP16 GGUF executes unquantized F16 while standalone executes unified Q8
        assert!(cos > 0.985, "expected Q8 vs F16 cosine > 0.985, got {}", cos);
    }
    let mut eng_st_cpu = GeruEngine::open(
        &standalone_out,
        EngineConfig {
            num_threads: 2,
            device: geru_rt::engine::DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let (e_st_cpu, _) = eng_st_cpu.embed("Hello world roundtrip").unwrap();
    let cos_st_cpu = cosine_similarity_f32(&e_st.fp32, &e_st_cpu.fp32);
    let min_cos = if eng_st.active_backend() == "CUDA" {
        0.9990
    } else {
        0.9995
    };
    assert!(
        cos_st_cpu > min_cos,
        "standalone .geru {} vs CPU cos={} <= {}",
        eng_st.active_backend(),
        cos_st_cpu,
        min_cos
    );
    drop(eng_st);
    drop(eng_st_cpu);
    drop(eng_gg);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_adversarial_safetensors_security_rejections() {
    let root = temp_test_dir("adversarial_st");

    // 1. Overlapping data_offsets between two tensors -> MUST reject
    {
        let dir = root.join("overlap");
        std::fs::create_dir_all(&dir).unwrap();
        let hdr = json!({
            "t_a": { "dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32] },
            "t_b": { "dtype": "BF16", "shape": [4, 4], "data_offsets": [16, 48] }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr_bytes);
        raw.resize(raw.len() + 64, 0);
        std::fs::write(dir.join("model.safetensors"), &raw).unwrap();

        let err = match SafetensorsBundle::open(&dir) {
            Ok(_) => panic!("overlapping data_offsets must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.contains("overlapping Safetensors data_offsets"),
            "unexpected error: {}",
            err
        );
    }

    // 2. Truncated shard (data_offsets[1] extends past EOF) -> MUST reject
    {
        let dir = root.join("truncated");
        std::fs::create_dir_all(&dir).unwrap();
        let hdr = json!({
            "t_a": { "dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128] }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr_bytes);
        raw.resize(raw.len() + 64, 0); // only 64 B instead of 128 B!
        std::fs::write(dir.join("model.safetensors"), &raw).unwrap();

        let err = match SafetensorsBundle::open(&dir) {
            Ok(_) => panic!("truncated shard must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.contains("truncated payload"),
            "unexpected error: {}",
            err
        );
    }

    // 3. header_len > 64 MiB DoS cap AND u64::MAX overflow -> MUST reject before allocation
    {
        let dir_dos = root.join("dos_hdr");
        std::fs::create_dir_all(&dir_dos).unwrap();
        let huge_len = MAX_SAFETENSORS_HEADER_BYTES + 8;
        std::fs::write(dir_dos.join("model.safetensors"), huge_len.to_le_bytes()).unwrap();
        let err_dos = match SafetensorsBundle::open(&dir_dos) {
            Ok(_) => panic!(">64 MiB header_len must be rejected"),
            Err(e) => e,
        };
        assert!(
            err_dos.contains("exceeds 64 MiB DoS cap"),
            "unexpected error: {}",
            err_dos
        );

        let dir_ovf = root.join("ovf_hdr");
        std::fs::create_dir_all(&dir_ovf).unwrap();
        std::fs::write(dir_ovf.join("model.safetensors"), u64::MAX.to_le_bytes()).unwrap();
        let err_ovf = match SafetensorsBundle::open(&dir_ovf) {
            Ok(_) => panic!("u64::MAX header_len must be rejected"),
            Err(e) => e,
        };
        assert!(
            err_ovf.contains("exceeds 64 MiB DoS cap") || err_ovf.contains("overflow"),
            "unexpected error: {}",
            err_ovf
        );
    }

    // 4. Shape * dtype byte mismatch -> MUST reject
    {
        let dir = root.join("shape_mismatch");
        std::fs::create_dir_all(&dir).unwrap();
        let hdr = json!({
            "t_a": { "dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 64] }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr_bytes);
        raw.resize(raw.len() + 64, 0);
        std::fs::write(dir.join("model.safetensors"), &raw).unwrap();

        let err = match SafetensorsBundle::open(&dir) {
            Ok(_) => panic!("shape*dtype mismatch must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.contains("data_offsets span"),
            "unexpected error: {}",
            err
        );
    }

    // 5. Symlink / NTFS directory junction refusal -> MUST reject with [GERU-SECURITY]
    {
        let real_dir = root.join("real_hf");
        std::fs::create_dir_all(&real_dir).unwrap();
        SyntheticHfFixture::build_tiny().write_single_shard_hf_dir(&real_dir);

        let link_dir = root.join("reparse_hf");
        let created = create_dir_link_or_junction(&real_dir, &link_dir);
        assert!(created, "directory symlink/junction creation must succeed");

        let err = match SafetensorsBundle::open(&link_dir) {
            Ok(_) => panic!("reparse/symlink HF directory must be refused"),
            Err(e) => e,
        };
        assert!(
            err.contains("[GERU-SECURITY]")
                && (err.contains("reparse") || err.contains("symlink")),
            "unexpected symlink error: {}",
            err
        );

        remove_dir_link_or_junction(&link_dir);
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(windows)]
fn create_dir_link_or_junction(target: &Path, link: &Path) -> bool {
    if std::os::windows::fs::symlink_dir(target, link).is_ok() {
        return true;
    }
    std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(unix)]
fn create_dir_link_or_junction(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn remove_dir_link_or_junction(link: &Path) {
    let _ = std::fs::remove_dir(link);
}

#[cfg(unix)]
fn remove_dir_link_or_junction(link: &Path) {
    let _ = std::fs::remove_file(link);
}

#[test]
fn test_gguf_odd_out_dim_to_q8_0_and_gpu_profile_hadamard_toggles() {
    let root = temp_test_dir("odd_dim_gguf_convert");

    // Part (a): F32 & F16 GGUF tensors with out_dim % 4 != 0 (`q_dim = kv_dim = 34`, `in_dim = 64`)
    // must convert cleanly to `StorageEncoding::Q8_0` without hitting unsupported-conversion Err.
    for (tag, type_id) in [("f16", 1u32), ("f32", 0u32)] {
        let gguf_path = root.join(format!("odd_out_{}.gguf", tag));
        let out_geru = root.join(format!("odd_out_{}.geru", tag));
        let d_model = 64usize;
        let head_dim = 34usize;
        let q_dim = 34usize;
        let kv_dim = 34usize;
        let d_ffn = 128usize;
        let vocab_size = 32usize;
        let tokens: Vec<String> = (0..vocab_size).map(|i| format!("t{}", i)).collect();

        let make_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
            (0..n)
                .map(|i| bias + (((i * 19 + salt * 41) % 53) as f32 - 26.0) * scale)
                .collect()
        };
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let to_2d_bytes = |v: &[f32]| -> Vec<u8> {
            if type_id == 0 {
                to_f32_bytes(v)
            } else {
                v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
            }
        };

        let mut specs: Vec<(String, Vec<u64>, u32, u64, Vec<u8>)> = Vec::new();
        let mut rel = 0u64;
        let mut push_t = |name: &str, dims: Vec<u64>, ty: u32, data: Vec<u8>| {
            let blen = data.len() as u64;
            specs.push((name.to_string(), dims, ty, rel, data));
            rel += (blen + 31) & !31;
        };
        push_t(
            "token_embd.weight",
            vec![d_model as u64, vocab_size as u64],
            type_id,
            to_2d_bytes(&make_vals(1, d_model * vocab_size, 0.02, 0.0)),
        );
        push_t(
            "output_norm.weight",
            vec![d_model as u64],
            0,
            to_f32_bytes(&vec![1.0f32; d_model]),
        );
        push_t(
            "blk.0.attn_norm.weight",
            vec![d_model as u64],
            0,
            to_f32_bytes(&vec![1.0f32; d_model]),
        );
        push_t(
            "blk.0.ffn_norm.weight",
            vec![d_model as u64],
            0,
            to_f32_bytes(&vec![1.0f32; d_model]),
        );
        push_t(
            "blk.0.attn_q.weight",
            vec![d_model as u64, q_dim as u64],
            type_id,
            to_2d_bytes(&make_vals(2, d_model * q_dim, 0.02, 0.0)),
        );
        push_t(
            "blk.0.attn_k.weight",
            vec![d_model as u64, kv_dim as u64],
            type_id,
            to_2d_bytes(&make_vals(3, d_model * kv_dim, 0.02, 0.0)),
        );
        push_t(
            "blk.0.attn_v.weight",
            vec![d_model as u64, kv_dim as u64],
            type_id,
            to_2d_bytes(&make_vals(4, d_model * kv_dim, 0.02, 0.0)),
        );
        push_t(
            "blk.0.attn_output.weight",
            vec![q_dim as u64, d_model as u64],
            type_id,
            to_2d_bytes(&make_vals(5, q_dim * d_model, 0.02, 0.0)),
        );
        push_t(
            "blk.0.ffn_gate.weight",
            vec![d_model as u64, d_ffn as u64],
            type_id,
            to_2d_bytes(&make_vals(6, d_model * d_ffn, 0.02, 0.0)),
        );
        push_t(
            "blk.0.ffn_up.weight",
            vec![d_model as u64, d_ffn as u64],
            type_id,
            to_2d_bytes(&make_vals(7, d_model * d_ffn, 0.02, 0.0)),
        );
        push_t(
            "blk.0.ffn_down.weight",
            vec![d_ffn as u64, d_model as u64],
            type_id,
            to_2d_bytes(&make_vals(8, d_ffn * d_model, 0.02, 0.0)),
        );

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());
        push_gguf_str(&mut buf, "general.architecture", "qwen3");
        push_gguf_str(&mut buf, "general.name", "odd-q8-0");
        push_gguf_u32(&mut buf, "general.pooling_type", 3);
        push_gguf_u32(&mut buf, "qwen3.block_count", 1);
        push_gguf_u32(&mut buf, "qwen3.embedding_length", d_model as u32);
        push_gguf_u32(&mut buf, "qwen3.feed_forward_length", d_ffn as u32);
        push_gguf_u32(&mut buf, "qwen3.attention.head_count", 1);
        push_gguf_u32(&mut buf, "qwen3.attention.head_count_kv", 1);
        push_gguf_u32(&mut buf, "qwen3.attention.key_length", head_dim as u32);
        push_gguf_f32(&mut buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        push_gguf_u32(&mut buf, "qwen3.context_length", 128);
        push_gguf_str(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_gguf_str(&mut buf, "tokenizer.ggml.pre", "default");
        push_gguf_str_arr(&mut buf, "tokenizer.ggml.tokens", &tokens);

        for (name, dims, ty, off, _) in &specs {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, _, _, data) in &specs {
            buf.extend_from_slice(data);
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        std::fs::write(&gguf_path, &buf).unwrap();

        convert_gguf_to_standalone_geru_with_options_ex(
            &gguf_path,
            &out_geru,
            2,
            PackProfile::Gpu,
            true,
            false,
        )
        .expect("F16/F32 out_dim%4!=0 GGUF conversion must succeed");
        let raw_out = std::fs::read(&out_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw_out).unwrap();
        for tname in ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"] {
            let entry = view
                .tensors()
                .iter()
                .find(|t| t.name == tname)
                .unwrap_or_else(|| panic!("missing {}", tname));
            assert_eq!(entry.encoding, StorageEncoding::Q8_0, "{} encoding", tname);
        }
        let mut eng_gg = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut eng_ge = GeruEngine::open(
            &out_geru,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let (e_gg, _) = eng_gg.embed_tokens(&[1, 3, 5], false).unwrap();
        let (e_ge, _) = eng_ge.embed_tokens(&[1, 3, 5], false).unwrap();
        let cos = cosine_similarity_f32(&e_gg.fp32, &e_ge.fp32);
        assert!(cos >= 0.995, "odd out_dim Q8_0 {} cos={}", tag, cos);
    }

    // Part (b): Aligned GGUF with `PackProfile::Gpu` + `use_hadamard` (true/false) + `fast_per_row` (false/true)
    let fx = SyntheticHfFixture::build();
    let gguf_aligned = root.join("aligned_fp16.gguf");
    fx.write_reference_fp16_gguf(&gguf_aligned);
    let mut eng_ref = GeruEngine::open(
        &gguf_aligned,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let (emb_ref, _) = eng_ref.embed("Hello world test").unwrap();

    for &(hadamard, fpr, expect_panel) in &[
        (true, false, "gpu_tc_i8_group128"),
        (false, false, "gpu_tc_i8_group128"),
        (true, true, "gpu_tc_i8_row"),
        (false, true, "gpu_tc_i8_row"),
    ] {
        let out_p = root.join(format!("aligned_h{}_fpr{}.geru", hadamard as u8, fpr as u8));
        convert_gguf_to_standalone_geru_with_options_ex(
            &gguf_aligned,
            &out_p,
            2,
            PackProfile::Gpu,
            hadamard,
            fpr,
        )
        .unwrap();
        let raw_o = std::fs::read(&out_p).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw_o).unwrap();
        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv()).unwrap().unwrap();
        assert_eq!(gpu_spec.panel_encoding, expect_panel);
        let xform = GpuTransformSpec::from_kv_map(view.kv()).unwrap();
        if hadamard {
            assert_eq!(xform.hadamard_block, 128);
            assert!(!xform.hadamard_roles.is_empty());
        } else {
            assert_eq!(xform.hadamard_block, 0);
            assert!(xform.hadamard_roles.is_empty());
        }
        let mut eng_c = GeruEngine::open(
            &out_p,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                num_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let (emb_c, _) = eng_c.embed("Hello world test").unwrap();
        let cos = cosine_similarity_f32(&emb_ref.fp32, &emb_c.fp32);
        assert!(
            cos >= 0.9985,
            "GGUF PackProfile::Gpu h={} fpr={} cos={}",
            hadamard,
            fpr,
            cos
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_gemma_norm_plus_one_gguf_convert_gpu_and_fast_per_row_parity() {
    let root = temp_test_dir("gemma_norm_plus_one_gguf");
    let gguf_path = root.join("gemma_synth.gguf");

    let d = 128usize;
    let vocab = 32usize;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{}", i)).collect();
    let raw_attn: Vec<f32> = (0..d).map(|i| 0.12 + 0.002 * (i as f32)).collect();
    let raw_ffn: Vec<f32> = (0..d).map(|i| -0.18 + 0.003 * (i as f32)).collect();
    let raw_out: Vec<f32> = (0..d).map(|i| 0.25 - 0.0015 * (i as f32)).collect();
    let raw_embd_norm: Vec<f32> = (0..d).map(|i| 0.3 + 0.001 * (i as f32)).collect();
    let make_vals = |salt: usize, n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + salt * 37) % 47) as f32 - 23.0) * scale)
            .collect()
    };
    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let to_f16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
    };

    let mut specs: Vec<(String, Vec<u64>, u32, u64, Vec<u8>)> = Vec::new();
    let mut rel = 0u64;
    let mut push_t = |name: &str, dims: Vec<u64>, ty: u32, data: Vec<u8>| {
        let blen = data.len() as u64;
        specs.push((name.to_string(), dims, ty, rel, data));
        rel += (blen + 31) & !31;
    };
    push_t(
        "token_embd.weight",
        vec![d as u64, vocab as u64],
        1,
        to_f16_bytes(&make_vals(1, d * vocab, 0.03)),
    );
    push_t(
        "token_embd_norm.weight",
        vec![d as u64],
        0,
        to_f32_bytes(&raw_embd_norm),
    );
    push_t("output_norm.weight", vec![d as u64], 0, to_f32_bytes(&raw_out));
    push_t(
        "blk.0.attn_norm.weight",
        vec![d as u64],
        0,
        to_f32_bytes(&raw_attn),
    );
    push_t(
        "blk.0.ffn_norm.weight",
        vec![d as u64],
        0,
        to_f32_bytes(&raw_ffn),
    );
    for (s, name) in [
        (2, "blk.0.attn_q.weight"),
        (3, "blk.0.attn_k.weight"),
        (4, "blk.0.attn_v.weight"),
        (5, "blk.0.attn_output.weight"),
        (6, "blk.0.ffn_gate.weight"),
        (7, "blk.0.ffn_up.weight"),
        (8, "blk.0.ffn_down.weight"),
    ] {
        push_t(
            name,
            vec![d as u64, d as u64],
            1,
            to_f16_bytes(&make_vals(s, d * d, 0.02)),
        );
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&14u64.to_le_bytes());
    push_gguf_str(&mut buf, "general.architecture", "gemma2");
    push_gguf_str(&mut buf, "general.name", "gemma-norm-gguf");
    push_gguf_u32(&mut buf, "general.pooling_type", 1);
    push_gguf_u32(&mut buf, "gemma2.block_count", 1);
    push_gguf_u32(&mut buf, "gemma2.embedding_length", d as u32);
    push_gguf_u32(&mut buf, "gemma2.feed_forward_length", d as u32);
    push_gguf_u32(&mut buf, "gemma2.attention.head_count", 1);
    push_gguf_u32(&mut buf, "gemma2.attention.head_count_kv", 1);
    push_gguf_u32(&mut buf, "gemma2.attention.key_length", d as u32);
    push_gguf_f32(&mut buf, "gemma2.attention.layer_norm_rms_epsilon", 1e-6);
    push_gguf_u32(&mut buf, "gemma2.context_length", 128);
    push_gguf_str(&mut buf, "tokenizer.ggml.model", "gpt2");
    push_gguf_str(&mut buf, "tokenizer.ggml.pre", "default");
    push_gguf_str_arr(&mut buf, "tokenizer.ggml.tokens", &tokens);
    for (name, dims, ty, off, _) in &specs {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for (_, _, _, _, data) in &specs {
        buf.extend_from_slice(data);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    std::fs::write(&gguf_path, &buf).unwrap();

    let mut eng_cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let toks = [2u32, 4, 6, 8];
    let (e_cpu, _) = eng_cpu.embed_tokens(&toks, false).unwrap();

    for fpr in [false, true] {
        let out_geru = root.join(format!("gemma_gpu_fpr{}.geru", fpr as u8));
        convert_gguf_to_standalone_geru_with_options_ex(
            &gguf_path,
            &out_geru,
            2,
            PackProfile::Gpu,
            true,
            fpr,
        )
        .unwrap();
        let raw_o = std::fs::read(&out_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw_o).unwrap();
        let text = geru_rt::format::TextModalitySpec::from_kv_map(view.kv()).unwrap();
        assert!(!text.norm_plus_one, "norm_plus_one must be false after pre-shifting");
        let model = geru_rt::gguf::GgufModel::from_geru_view(&view).unwrap();
        let (pn, pout, _) = geru_rt::engine::extract_all_pinned_norms_and_encoder_globals(
            &model,
            &raw_o,
            d,
            d,
            d,
            d,
            d,
            true,
        )
        .unwrap();
        for i in 0..d {
            assert!((pn[0].attn_norm[i] - (raw_attn[i] + 1.0)).abs() < 1e-6);
            assert!((pn[0].ffn_norm[i] - (raw_ffn[i] + 1.0)).abs() < 1e-6);
            assert!((pout[i] - (raw_out[i] + 1.0)).abs() < 1e-6);
        }

        let mut eng_out = GeruEngine::open(
            &out_geru,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let (e_out, _) = eng_out.embed_tokens(&toks, false).unwrap();
        let cos = cosine_similarity_f32(&e_cpu.fp32, &e_out.fp32);
        assert!(cos >= 0.9980, "Gemma GGUF convert fpr={} CPU cos={}", fpr, cos);

        if let Ok(mut eng_gpu) = GeruEngine::open(
            &out_geru,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Gpu,
                num_threads: 1,
                ..Default::default()
            },
        ) {
            let (e_gpu, _) = eng_gpu.embed_tokens(&toks, false).unwrap();
            let cos_g = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
            assert!(cos_g >= 0.9980, "Gemma GGUF convert fpr={} GPU cos={}", fpr, cos_g);
        }
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_hf_fast_per_row_metadata_and_runtime_parity() {
    use geru_rt::gpu::memory::GpuWeightKind;

    let root = temp_test_dir("hf_fast_per_row_audit");
    let hf_dir = root.join("hf");
    std::fs::create_dir_all(&hf_dir).unwrap();
    let fx = SyntheticHfFixture::build();
    fx.write_single_shard_hf_dir(&hf_dir);

    let ref_gguf = root.join("ref.gguf");
    fx.write_reference_fp16_gguf(&ref_gguf);

    // 1. HF PackProfile::Gpu stamps geru.layout="group128_strict", gpu.fast_per_row=false, gpu.smooth_wdown=false.
    let hf_def_geru = root.join("hf_gpu_default.geru");
    convert_hf_to_standalone_geru_with_profile(&hf_dir, &hf_def_geru, 2, PackProfile::Gpu)
        .expect("pack HF PackProfile::Gpu");
    {
        let raw = std::fs::read(&hf_def_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(false))
        );
        assert_eq!(
            view.kv().get(keys::GPU_SMOOTH_WDOWN),
            Some(&GeruKvValue::Bool(false))
        );
    }

    // 2. HF PackProfile::Gpu with fast_per_row=true stamps gpu.fast_per_row=true, gpu.smooth_wdown=false,
    //    and keeps FfnDown as GpuTcI8Row (+ H_128, smooth_wdown=false).
    let hf_fpr_geru = root.join("hf_gpu_fpr.geru");
    convert_hf_to_standalone_geru_with_options_ex(
        &hf_dir,
        &hf_fpr_geru,
        2,
        PackProfile::Gpu,
        true,
        true,
    )
    .expect("pack HF --profile gpu --fast-per-row");
    {
        let raw = std::fs::read(&hf_fpr_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(true))
        );
        assert_eq!(
            view.kv().get(keys::GPU_SMOOTH_WDOWN),
            Some(&GeruKvValue::Bool(false))
        );
        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv()).unwrap().unwrap();
        assert_eq!(gpu_spec.panel_encoding, "gpu_tc_i8_row");
        let xform = GpuTransformSpec::from_kv_map(view.kv()).unwrap();
        assert!(!xform.gamma_folded);
        assert_eq!(xform.hadamard_block, 128);
        assert_eq!(xform.hadamard_roles, "qkv,wo,gate_up,wdown");

        let down_tensors: Vec<_> = view
            .tensors()
            .iter()
            .filter(|t| t.role == TensorRole::FfnDown)
            .collect();
        assert_eq!(down_tensors.len(), fx.layers);
        for dt in down_tensors {
            assert_eq!(dt.encoding, StorageEncoding::GpuTcI8Row);
        }
        assert!(!view
            .tensors()
            .iter()
            .any(|t| t.role == TensorRole::FfnGateUpTwin));
    }

    // 3. HF Unified + SmoothQuant must fail loudly, while HF PackProfile::Gpu + enable_smooth_wdown
    //    packs gpu_fast_row_smooth + 2-pass wdown Hadamard + SmoothQuant W_down scales directly from BF16.
    let rejected_unified_geru = root.join("hf_unified_smooth_rejected.geru");
    let unified_err = convert_hf_to_standalone_geru_with_options_full(
        &hf_dir,
        &rejected_unified_geru,
        2,
        PackProfile::Unified,
        true,
        true,
        true,
    )
    .expect_err("HF Unified + smooth_wdown must fail loudly");
    assert!(
        unified_err.contains("incompatible with unified_fast_row"),
        "unexpected HF unified smooth_wdown error: {unified_err}"
    );
    assert!(!rejected_unified_geru.exists());

    let hf_smooth_geru = root.join("hf_gpu_smooth.geru");
    convert_hf_to_standalone_geru_with_options_full(
        &hf_dir,
        &hf_smooth_geru,
        2,
        PackProfile::Gpu,
        true,
        true,
        true,
    )
    .expect("pack HF --profile gpu --fast-per-row-smooth-wdown");
    verify_geru_file(&hf_smooth_geru, Some(&hf_dir)).expect("verify HF smooth_wdown .geru");
    {
        let raw = std::fs::read(&hf_smooth_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT),
            Some(&GeruKvValue::String("gpu_fast_row_smooth".to_string()))
        );
        assert_eq!(
            view.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(true))
        );
        assert_eq!(
            view.kv().get(keys::GPU_SMOOTH_WDOWN),
            Some(&GeruKvValue::Bool(true))
        );
        let xform = GpuTransformSpec::from_kv_map(view.kv()).unwrap();
        assert_eq!(xform.hadamard_block, 128);
        assert_eq!(xform.hadamard_roles, "qkv,wo,gate_up,wdown");
        assert_eq!(xform.hadamard_2pass_roles, "wdown");
    }
    let cpu_fallback_err = match GeruEngine::open(
        &hf_smooth_geru,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            num_threads: 2,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("CPU open must reject 2-pass wdown SmoothQuant .geru"),
        Err(e) => e.to_string(),
    };
    assert!(
        cpu_fallback_err.contains("CUDA") && cpu_fallback_err.contains("wdown"),
        "unexpected CPU rejection for 2-pass wdown .geru: {cpu_fallback_err}"
    );

    // 4. Runtime execution parity on hf_fpr_geru and hf_smooth_geru across m=32 and m=72 (>= 64 row_m128 threshold).
    let mut eng_cpu = GeruEngine::open(
        &ref_gguf,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    if let Ok(mut eng_gpu) = GeruEngine::open(
        &hf_fpr_geru,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    ) {
        if eng_gpu.active_backend() == "CUDA" {
            assert_eq!(
                eng_gpu.gpu_smooth_wdown(),
                Some(false),
                "HF --fast-per-row .geru must keep smooth_wdown=false at runtime"
            );
        }
        assert_eq!(
            eng_gpu.gpu_down_weight_kinds(),
            Some(vec![GpuWeightKind::GpuTcI8Row; fx.layers])
        );
        for seq_len in [32usize, 72usize] {
            let toks: Vec<u32> = (0..seq_len)
                .map(|i| 1 + ((i * 7 + 3) % (fx.vocab_size - 2)) as u32)
                .collect();
            let (e_cpu, _) = eng_cpu.embed_tokens(&toks, false).unwrap();
            let (e_gpu, _) = eng_gpu.embed_tokens(&toks, false).unwrap();
            let cos = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
            assert!(
                cos >= 0.9985,
                "HF --fast-per-row backend={} m={} cos={} < 0.9985",
                eng_gpu.active_backend(),
                seq_len,
                cos
            );
        }
    }
    if let Ok(mut eng_gpu_smooth_hf) = GeruEngine::open(
        &hf_smooth_geru,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    ) {
        if eng_gpu_smooth_hf.active_backend() == "CUDA" {
            assert_eq!(
                eng_gpu_smooth_hf.gpu_smooth_wdown(),
                Some(true),
                "HF --fast-per-row-smooth-wdown .geru must engage smooth_wdown=true on CUDA"
            );
            assert_eq!(
                eng_gpu_smooth_hf.gpu_down_weight_kinds(),
                Some(vec![GpuWeightKind::GpuTcI8Row; fx.layers])
            );
            for seq_len in [32usize, 72usize] {
                let toks: Vec<u32> = (0..seq_len)
                    .map(|i| 1 + ((i * 7 + 3) % (fx.vocab_size - 2)) as u32)
                    .collect();
                let (e_cpu, _) = eng_cpu.embed_tokens(&toks, false).unwrap();
                let (e_gpu, _) = eng_gpu_smooth_hf.embed_tokens(&toks, false).unwrap();
                let cos = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
                assert!(
                    cos >= 0.9985,
                    "HF --fast-per-row-smooth-wdown CUDA m={} cos={} < 0.9985",
                    seq_len,
                    cos
                );
            }
        }
    }

    // 5. GGUF -> standalone .geru with opt-in SmoothQuant W_down stamps gpu.smooth_wdown=true and passes runtime parity.
    let gguf_smooth_geru = root.join("gguf_smooth.geru");
    convert_gguf_to_standalone_geru_with_options_full(
        &ref_gguf,
        &gguf_smooth_geru,
        2,
        PackProfile::Gpu,
        true,
        true,
        true,
    )
    .expect("pack GGUF --fast-per-row-smooth-wdown");
    {
        let raw = std::fs::read(&gguf_smooth_geru).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(true))
        );
        assert_eq!(
            view.kv().get(keys::GPU_SMOOTH_WDOWN),
            Some(&GeruKvValue::Bool(true))
        );
    }
    if let Ok(mut eng_gpu_smooth) = GeruEngine::open(
        &gguf_smooth_geru,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    ) {
        if eng_gpu_smooth.active_backend() == "CUDA" {
            assert_eq!(
                eng_gpu_smooth.gpu_smooth_wdown(),
                Some(true),
                "GGUF --fast-per-row-smooth-wdown .geru must engage smooth_wdown=true at runtime"
            );
        }
        let toks: Vec<u32> = (0..72usize)
            .map(|i| 1 + ((i * 7 + 3) % (fx.vocab_size - 2)) as u32)
            .collect();
        let (e_cpu, _) = eng_cpu.embed_tokens(&toks, false).unwrap();
        let (e_gpu, _) = eng_gpu_smooth.embed_tokens(&toks, false).unwrap();
        let cos = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
        assert!(
            cos >= 0.9985,
            "GGUF --fast-per-row-smooth-wdown backend={} m=72 cos={} < 0.9985",
            eng_gpu_smooth.active_backend(),
            cos
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_unified_profile_hf_and_gguf_packing_invariants_and_parity() {
    use geru_rt::gpu::memory::GpuWeightKind;

    let root = temp_test_dir("unified_profile_audit");
    let hf_dir = root.join("hf");
    std::fs::create_dir_all(&hf_dir).unwrap();
    let fx = SyntheticHfFixture::build();
    fx.write_single_shard_hf_dir(&hf_dir);

    let ref_gguf = root.join("ref.gguf");
    fx.write_reference_fp16_gguf(&ref_gguf);

    // 0. CLI `--no-fast-per-row --fast-per-row-smooth-wdown` and retired `--profile` must exit with code 3.
    let reject_out = root.join("rejected.geru");
    let cli_reject = std::process::Command::new(env!("CARGO_BIN_EXE_geru-pack"))
        .args([
            "convert",
            ref_gguf.to_str().unwrap(),
            "--no-fast-per-row",
            "--fast-per-row-smooth-wdown",
            "-o",
            reject_out.to_str().unwrap(),
        ])
        .output()
        .expect("run geru-pack CLI");
    assert_eq!(
        cli_reject.status.code(),
        Some(3),
        "expected exit 3, got {:?}",
        cli_reject.status
    );
    assert!(!reject_out.exists());

    // 1. PackProfile::Gpu without --fast-per-row must emit geru.layout = "group128_strict".
    let hf_strict = root.join("hf_strict.geru");
    convert_hf_to_standalone_geru_with_profile(&hf_dir, &hf_strict, 2, PackProfile::Gpu)
        .expect("pack HF group128_strict");
    {
        let raw = std::fs::read(&hf_strict).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_GROUP128_STRICT)
        );
    }

    let gg_strict = root.join("gg_strict.geru");
    convert_gguf_to_standalone_geru_with_options_ex(
        &ref_gguf,
        &gg_strict,
        2,
        PackProfile::Gpu,
        true,
        false,
    )
    .expect("pack GGUF group128_strict");
    {
        let raw = std::fs::read(&gg_strict).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_GROUP128_STRICT)
        );
    }

    // Helper verifying UnifiedI8Row/UnifiedI8RowG128Aux invariants and exact trailing sum checks.
    let assert_unified_container = |path: &Path| {
        let raw = std::fs::read(path).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        view.verify_full_integrity().unwrap();
        assert_eq!(
            view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
            Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW)
        );
        assert_eq!(
            view.kv().get(keys::GPU_FAST_PER_ROW),
            Some(&GeruKvValue::Bool(true))
        );
        assert_eq!(
            view.kv().get(keys::GPU_SMOOTH_WDOWN),
            Some(&GeruKvValue::Bool(false))
        );
        let xform = GpuTransformSpec::from_kv_map(view.kv()).unwrap();
        assert!(!xform.gamma_folded);
        assert_eq!(xform.hadamard_block, 128);
        assert_eq!(xform.hadamard_roles, "qkv,wo,gate_up,wdown");

        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv()).unwrap().unwrap();
        assert_eq!(
            gpu_spec.panel_encoding,
            "unified_i8_row+unified_i8_row_g128_aux"
        );
        assert!(gpu_spec.layers_vram_bytes < view.layers_region_slice().len() as u64);

        for t in view.tensors() {
            if t.layer_index < 0 {
                continue;
            }
            assert_ne!(t.role, TensorRole::FfnGateUpTwin);
            let payload = &raw[t.payload_offset as usize
                ..(t.payload_offset + t.payload_byte_len) as usize];
            let in_dim = t.dims[0] as usize;
            let out_dim = t.dims[1] as usize;
            let srel = t.scales_rel_offset as usize;
            let tile_stride = 64 + 16 * in_dim;
            let n_blocks = in_dim / 32;
            if t.role == TensorRole::FfnDown {
                assert_eq!(t.encoding, StorageEncoding::UnifiedI8RowG128Aux);
                let k_groups = in_dim / 128;
                for r in 0..out_dim {
                    let tile = &payload[(r / 16) * tile_stride + 64..(r / 16 + 1) * tile_stride];
                    let r_in = r % 16;
                    for g in 0..k_groups {
                        let mut sum = 0i16;
                        for sub in 0..4 {
                            let b = g * 4 + sub;
                            for &qb in &tile[b * 512 + r_in * 32..b * 512 + (r_in + 1) * 32] {
                                sum += (qb as i8) as i16;
                            }
                        }
                        let off = srel + (r * k_groups + g) * 2;
                        let got = i16::from_le_bytes([payload[off], payload[off + 1]]);
                        assert_eq!(got, sum, "{} row {} g {}", t.name, r, g);
                    }
                }
            } else {
                assert_eq!(t.encoding, StorageEncoding::UnifiedI8Row);
                for r in 0..out_dim {
                    let tile = &payload[(r / 16) * tile_stride + 64..(r / 16 + 1) * tile_stride];
                    let r_in = r % 16;
                    let mut sum = 0i32;
                    for b in 0..n_blocks {
                        for &qb in &tile[b * 512 + r_in * 32..b * 512 + (r_in + 1) * 32] {
                            sum += (qb as i8) as i32;
                        }
                    }
                    let off = srel + r * 4;
                    let got = i32::from_le_bytes([
                        payload[off],
                        payload[off + 1],
                        payload[off + 2],
                        payload[off + 3],
                    ]);
                    assert_eq!(got, sum, "{} row {}", t.name, r);
                }
            }
        }
    };

    // 2. PackProfile::Unified on HF Safetensors
    let hf_unified = root.join("hf_unified.geru");
    convert_hf_to_standalone_geru_with_profile(&hf_dir, &hf_unified, 2, PackProfile::Unified)
        .expect("pack HF unified");
    let v_hf = verify_geru_file(&hf_unified, Some(&hf_dir)).expect("verify HF unified");
    assert!(v_hf.contains("VERIFIED"));
    assert_unified_container(&hf_unified);
    let cmp = compare_standalone_vs_gguf(&hf_unified, &ref_gguf, None, 2)
        .expect("compare HF unified vs ref GGUF");
    assert!(cmp.end_to_end_embeddings.cosine_mean >= 0.9985);

    // 3. PackProfile::Unified on GGUF
    let gg_unified = root.join("gg_unified.geru");
    convert_gguf_to_standalone_geru_with_options_ex(
        &ref_gguf,
        &gg_unified,
        2,
        PackProfile::Unified,
        true,
        true,
    )
    .expect("pack GGUF unified");
    let v_gg = verify_geru_file(&gg_unified, Some(&ref_gguf)).expect("verify GGUF unified");
    assert!(v_gg.contains("VERIFIED"));
    assert_unified_container(&gg_unified);

    // 4. End-to-end CPU + GPU parity vs ref GGUF
    let mut eng_ref = GeruEngine::open(
        &ref_gguf,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let (emb_ref, _) = eng_ref.embed("Hello unified world!").unwrap();

    for (tag, path) in [("hf_unified", &hf_unified), ("gg_unified", &gg_unified)] {
        let mut eng_cpu = GeruEngine::open(
            path,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                num_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let (emb_cpu, _) = eng_cpu.embed("Hello unified world!").unwrap();
        let cos_cpu = cosine_similarity_f32(&emb_ref.fp32, &emb_cpu.fp32);
        assert!(cos_cpu >= 0.9985, "{} CPU cos={}", tag, cos_cpu);

        if let Ok(mut eng_gpu) = GeruEngine::open(
            path,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Gpu,
                num_threads: 2,
                ..Default::default()
            },
        ) {
            let (emb_gpu, _) = eng_gpu.embed("Hello unified world!").unwrap();
            let cos_gpu = cosine_similarity_f32(&emb_ref.fp32, &emb_gpu.fp32);
            assert!(cos_gpu >= 0.9985, "{} GPU cos={}", tag, cos_gpu);
            if eng_gpu.active_backend() == "CUDA" {
                assert_eq!(eng_gpu.gpu_smooth_wdown(), Some(false));
                assert_eq!(
                    eng_gpu.gpu_down_weight_kinds(),
                    Some(vec![GpuWeightKind::GpuTcI8Row; fx.layers])
                );
            }
        }
    }

    // 5. Fallback when W_down in_dim % 128 != 0 (in_dim = 96, % 32 == 0) -> UnifiedI8Row (10)
    let fallback_hf = root.join("hf_fallback_96");
    std::fs::create_dir_all(&fallback_hf).unwrap();
    let fx96 = SyntheticHfFixture::build_with_dims(1, 128, 96, 4, 2, 32);
    fx96.write_single_shard_hf_dir(&fallback_hf);
    let fallback_unified = root.join("hf_fallback_96_unified.geru");
    convert_hf_to_standalone_geru_with_profile(
        &fallback_hf,
        &fallback_unified,
        2,
        PackProfile::Unified,
    )
    .expect("pack HF unified with W_down fallback");
    {
        let raw = std::fs::read(&fallback_unified).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw).unwrap();
        let down = view.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!(down.encoding, StorageEncoding::UnifiedI8Row);
        let gpu_spec = GpuModalitySpec::from_kv_map(view.kv()).unwrap().unwrap();
        assert_eq!(gpu_spec.panel_encoding, "unified_i8_row");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_pack_security_regressions_dup_json_dos_names_and_gguf_manifest() {
    use geru_pack::gguf_convert::compute_gguf_source_manifest;
    use geru_pack::safetensors::{parse_json_no_dup_keys, validate_safe_rel_filename};

    // 1. Duplicate JSON keys rejected at top level and nested level
    assert!(parse_json_no_dup_keys(br#"{"a":1,"a":2}"#, "test").is_err());
    assert!(parse_json_no_dup_keys(br#"{"outer":{"x":1,"x":2}}"#, "test").is_err());
    assert!(parse_json_no_dup_keys(br#"{"a":1,"b":{"x":2}}"#, "test").is_ok());

    // 2. Windows DOS device names, trailing dots/spaces, and control chars rejected in shard index
    for bad in [
        "CON",
        "con.safetensors",
        "NUL.safetensors",
        "LPT1.safetensors",
        "COM9",
        "shard.safetensors.",
        "shard.safetensors ",
        "bad\x07.safetensors",
    ] {
        assert!(
            validate_safe_rel_filename(bad).is_err(),
            "expected rejection for '{}'",
            bad
        );
    }
    assert!(validate_safe_rel_filename("model-00001-of-00002.safetensors").is_ok());

    // 3. compute_gguf_source_manifest detects mutations > 64 KiB inside GGUF KV metadata (< data_base_offset)
    let dir = std::env::temp_dir().join(format!("geru_pack_gguf_man_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("big_meta.gguf");
    let big_str = "A".repeat(80 * 1024); // pushes tensor TOC past 64 KiB
    let mut g = Vec::new();
    g.extend_from_slice(b"GGUF");
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    g.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV
    let key = "general.padding_meta";
    g.extend_from_slice(&(key.len() as u64).to_le_bytes());
    g.extend_from_slice(key.as_bytes());
    g.extend_from_slice(&8u32.to_le_bytes()); // String
    g.extend_from_slice(&(big_str.len() as u64).to_le_bytes());
    g.extend_from_slice(big_str.as_bytes());
    let tname = "output_norm.weight";
    g.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    g.extend_from_slice(tname.as_bytes());
    g.extend_from_slice(&1u32.to_le_bytes());
    g.extend_from_slice(&4u64.to_le_bytes());
    g.extend_from_slice(&0u32.to_le_bytes()); // F32
    g.extend_from_slice(&0u64.to_le_bytes()); // rel_offset
    while g.len() % 32 != 0 {
        g.push(0);
    }
    let data_base = g.len();
    assert!(data_base > 80 * 1024);
    g.resize(data_base + 16, 0);

    std::fs::write(&gguf_path, &g).unwrap();
    let digest_a = compute_gguf_source_manifest(&gguf_path).unwrap();

    // Flip a byte at 75 KiB (past legacy 64 KiB cap, inside metadata < data_base)
    g[75 * 1024] ^= 0x01;
    std::fs::write(&gguf_path, &g).unwrap();
    let digest_b = compute_gguf_source_manifest(&gguf_path).unwrap();
    assert_ne!(digest_a, digest_b, "GGUF manifest must cover full [0..data_base)");

    // 4. verify_geru_file rejects FLAG_HAS_SIGNATURE containers fail-closed
    let mut sw = geru_format::GeruContainerWriter::new();
    sw.set_flags(geru_format::FLAG_TEXT_BACKBONE)
        .set_modality_mask(geru_format::MODALITY_TEXT)
        .set_signature([0x11; 16], [0x22; 64]);
    sw.insert_kv("general.architecture", geru_format::GeruKvValue::String("qwen3".into()))
        .unwrap();
    sw.add_tensor(
        "token_embd.weight",
        geru_format::ModalityDomain::SharedGlobal,
        geru_format::TensorRole::TokenEmbd,
        -1,
        geru_format::StorageEncoding::F16,
        &[4, 2],
        vec![0u8; 16],
    )
    .unwrap();
    let signed_path = dir.join("signed_rejected.geru");
    std::fs::write(&signed_path, sw.build_bytes().unwrap()).unwrap();
    let verify_err = geru_pack::verify_geru_file(&signed_path, None)
        .expect_err("verify_geru_file must reject FLAG_HAS_SIGNATURE");
    assert!(verify_err.contains("FLAG_HAS_SIGNATURE"), "got: {verify_err}");

    // 5. Windows reserved names with trailing space before extension and COM0/LPT0/CONIN$ rejected
    for extra_bad in ["CON .safetensors", "COM0.safetensors", "LPT0.safetensors", "CONIN$.safetensors"] {
        assert!(
            validate_safe_rel_filename(extra_bad).is_err(),
            "expected rejection for '{extra_bad}'"
        );
    }

    // 6. convert_hf_to_standalone_geru_with_options_overwrite(..., false) refuses to clobber existing file
    let fx = SyntheticHfFixture::build();
    let hf_dir = dir.join("hf_src");
    std::fs::create_dir_all(&hf_dir).unwrap();
    fx.write_single_shard_hf_dir(&hf_dir);
    let out_geru = dir.join("no_clobber.geru");
    std::fs::write(&out_geru, b"existing").unwrap();
    let clobber_err = geru_pack::hf_convert::convert_hf_to_standalone_geru_with_options_overwrite(
        &hf_dir,
        &out_geru,
        1,
        geru_pack::PackProfile::Unified,
        false,
        false,
        false,
        false,
    )
    .expect_err("overwrite=false must refuse to overwrite existing output");
    assert!(!clobber_err.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_geru_pack_mrl_dims_cli_and_roundtrip() {
    let dir = temp_test_dir("mrl_dims_cli");
    let gguf_path = dir.join("minitest_128.gguf");
    geru_rt::generator::generate_canonical_gguf_v3(
        &gguf_path,
        geru_rt::generator::ModelArchPreset::MiniTest,
        Some(1),
        Some(128),
    )
    .expect("generate MiniTest GGUF");

    let fx = SyntheticHfFixture::build_with_dims(1, 128, 256, 4, 2, 32);
    let hf_dir = dir.join("hf_128");
    std::fs::create_dir_all(&hf_dir).unwrap();
    fx.write_single_shard_hf_dir(&hf_dir);

    let bin = env!("CARGO_BIN_EXE_geru-pack");

    // GGUF and HF conversions with explicit --mrl-dims 32,64,128
    let gguf_mrl_geru = dir.join("gguf_mrl.geru");
    let hf_mrl_geru = dir.join("hf_mrl.geru");
    for (src, dst) in [(&gguf_path, &gguf_mrl_geru), (&hf_dir, &hf_mrl_geru)] {
        let out = std::process::Command::new(bin)
            .arg("convert")
            .arg(src)
            .arg("-o")
            .arg(dst)
            .arg("--mrl-dims")
            .arg("32,64,128")
            .arg("--threads")
            .arg("1")
            .arg("--force")
            .output()
            .expect("run geru-pack convert with --mrl-dims");
        assert!(
            out.status.success(),
            "geru-pack convert failed for {}: {}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("[32, 64, 128]"),
            "expected configured MRL dims in convert summary, got:\n{stdout}"
        );

        let bytes = std::fs::read(dst).unwrap();
        let view = GeruContainerView::parse_and_validate(&bytes).unwrap();
        assert_ne!(
            view.header().flags & geru_rt::format::FLAG_MRL_SUPPORTED,
            0,
            "FLAG_MRL_SUPPORTED must be set on {}",
            dst.display()
        );
        let text_spec = geru_rt::format::TextModalitySpec::from_kv_map(view.kv()).unwrap();
        assert_eq!(text_spec.mrl_dims, vec![32, 64, 128]);

        let inspect_out = std::process::Command::new(bin)
            .arg("inspect")
            .arg(dst)
            .output()
            .expect("run geru-pack inspect");
        assert!(inspect_out.status.success());
        let inspect_stdout = String::from_utf8_lossy(&inspect_out.stdout);
        assert!(
            inspect_stdout.contains("FLAG_MRL_SUPPORTED")
                && inspect_stdout.contains("mrl_supported=true")
                && inspect_stdout.contains("[32, 64, 128]"),
            "unexpected inspect output:\n{inspect_stdout}"
        );
    }

    // Default conversions without --mrl-dims keep FLAG_MRL_SUPPORTED clear and text.mrl_dims empty
    let gguf_def_geru = dir.join("gguf_default.geru");
    let hf_def_geru = dir.join("hf_default.geru");
    for (src, dst) in [(&gguf_path, &gguf_def_geru), (&hf_dir, &hf_def_geru)] {
        let out = std::process::Command::new(bin)
            .arg("convert")
            .arg(src)
            .arg("-o")
            .arg(dst)
            .arg("--threads")
            .arg("1")
            .arg("--force")
            .output()
            .expect("run geru-pack convert without --mrl-dims");
        assert!(
            out.status.success(),
            "default geru-pack convert failed for {}: {}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(dst).unwrap();
        let view = GeruContainerView::parse_and_validate(&bytes).unwrap();
        assert_eq!(
            view.header().flags & geru_rt::format::FLAG_MRL_SUPPORTED,
            0,
            "FLAG_MRL_SUPPORTED must be clear on default {}",
            dst.display()
        );
        let text_spec = geru_rt::format::TextModalitySpec::from_kv_map(view.kv()).unwrap();
        assert!(text_spec.mrl_dims.is_empty());

        let inspect_out = std::process::Command::new(bin)
            .arg("inspect")
            .arg(dst)
            .output()
            .expect("run geru-pack inspect on default");
        assert!(inspect_out.status.success());
        let inspect_stdout = String::from_utf8_lossy(&inspect_out.stdout);
        assert!(
            inspect_stdout.contains("mrl_supported=false") && inspect_stdout.contains("[]"),
            "unexpected default inspect output:\n{inspect_stdout}"
        );
    }

    // Reject mrl_dims exceeding hidden_size (128) or unsorted CLI input
    let gguf_bad_err = geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims(
        &gguf_path,
        &dir.join("gguf_bad.geru"),
        1,
        PackProfile::Unified,
        true,
        true,
        false,
        false,
        true,
        &[32, 256],
    )
    .expect_err("GGUF conversion with mrl_dims > hidden_size must fail");
    assert!(gguf_bad_err.contains("hidden_size"), "got: {gguf_bad_err}");

    let hf_bad_err = geru_pack::hf_convert::convert_hf_to_standalone_geru_with_mrl_dims(
        &hf_dir,
        &dir.join("hf_bad.geru"),
        1,
        PackProfile::Unified,
        true,
        true,
        false,
        true,
        &[32, 256],
    )
    .expect_err("HF conversion with mrl_dims > hidden_size must fail");
    assert!(hf_bad_err.contains("hidden_size"), "got: {hf_bad_err}");

    let bad_cli = std::process::Command::new(bin)
        .arg("convert")
        .arg(&gguf_path)
        .arg("-o")
        .arg(dir.join("bad_cli.geru"))
        .arg("--mrl-dims")
        .arg("64,32")
        .arg("--force")
        .output()
        .expect("run geru-pack convert with unsorted --mrl-dims");
    assert!(!bad_cli.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

fn patch_gguf_with_u32_array_kv(src_gguf: &Path, dst_gguf: &Path, key: &str, values: &[u32]) {
    let raw = std::fs::read(src_gguf).expect("read source gguf");
    assert!(raw.len() >= 24 && &raw[0..4] == b"GGUF");
    let tensor_count = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let kv_count = u64::from_le_bytes(raw[16..24].try_into().unwrap());

    let parsed = geru_rt::gguf::GgufModel::parse(std::io::Cursor::new(&raw)).expect("parse gguf");
    let data_start = parsed.tensor_data_base_offset as usize;

    let marker = {
        let mut m = Vec::with_capacity(8 + 17);
        m.extend_from_slice(&(17u64).to_le_bytes());
        m.extend_from_slice(b"token_embd.weight");
        m
    };
    let tensor_info_start = raw[24..data_start]
        .windows(marker.len())
        .position(|w| w == marker.as_slice())
        .map(|rel| 24 + rel)
        .expect("locate token_embd.weight in GGUF tensor info table");

    let mut pos = tensor_info_start;
    for _ in 0..tensor_count {
        let name_len = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8 + name_len;
        let n_dims = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4 + n_dims * 8 + 4 + 8;
    }
    let tensor_info_end = pos;

    let mut kv_entry = Vec::new();
    kv_entry.extend_from_slice(&(key.len() as u64).to_le_bytes());
    kv_entry.extend_from_slice(key.as_bytes());
    kv_entry.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
    kv_entry.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
    kv_entry.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for &v in values {
        kv_entry.extend_from_slice(&v.to_le_bytes());
    }

    let mut out = Vec::with_capacity(raw.len() + kv_entry.len() + 32);
    out.extend_from_slice(&raw[..tensor_info_start]);
    out[16..24].copy_from_slice(&(kv_count + 1).to_le_bytes());
    out.extend_from_slice(&kv_entry);
    out.extend_from_slice(&raw[tensor_info_start..tensor_info_end]);
    let aligned_end = (out.len() + 31) & !31;
    out.resize(aligned_end, 0);
    out.extend_from_slice(&raw[data_start..]);
    std::fs::write(dst_gguf, out).expect("write patched gguf");
}

fn write_cpu_fallback_gguf(path: &Path, mrl_dims: Option<(&str, &[u32])>) {
    use std::io::Write;

    let d_model = 48u32; // Not divisible by 32 -> exercises CPU conversion path in gguf_convert.rs
    let d_ffn = 48u32;
    let n_heads = 2u32;
    let n_kv_heads = 2u32;
    let head_dim = 24u32;
    let vocab_size = 4u32;

    let mut out = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_str_arr = |buf: &mut Vec<u8>, k: &str, vals: &[&str]| {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    };

    let tensors: [(&str, Vec<u64>, u32, usize); 14] = [
        ("token_embd.weight", vec![d_model as u64, vocab_size as u64], 0, (d_model * vocab_size * 4) as usize),
        ("output_norm.weight", vec![d_model as u64], 0, (d_model * 4) as usize),
        ("blk.0.attn_norm.weight", vec![d_model as u64], 0, (d_model * 4) as usize),
        ("blk.0.attn_q.weight", vec![d_model as u64, d_model as u64], 0, (d_model * d_model * 4) as usize),
        ("blk.0.attn_k.weight", vec![d_model as u64, d_model as u64], 0, (d_model * d_model * 4) as usize),
        ("blk.0.attn_v.weight", vec![d_model as u64, d_model as u64], 0, (d_model * d_model * 4) as usize),
        ("blk.0.attn_q_norm.weight", vec![head_dim as u64], 0, (head_dim * 4) as usize),
        ("blk.0.attn_k_norm.weight", vec![head_dim as u64], 0, (head_dim * 4) as usize),
        ("blk.0.attn_output.weight", vec![d_model as u64, d_model as u64], 0, (d_model * d_model * 4) as usize),
        ("blk.0.ffn_norm.weight", vec![d_model as u64], 0, (d_model * 4) as usize),
        ("blk.0.ffn_gate.weight", vec![d_model as u64, d_ffn as u64], 0, (d_model * d_ffn * 4) as usize),
        ("blk.0.ffn_up.weight", vec![d_model as u64, d_ffn as u64], 0, (d_model * d_ffn * 4) as usize),
        ("blk.0.ffn_down.weight", vec![d_ffn as u64, d_model as u64], 0, (d_ffn * d_model * 4) as usize),
        ("output.weight", vec![d_model as u64, 1], 0, (d_model * 4) as usize),
    ];

    let kv_count = 16u64 + u64::from(mrl_dims.is_some());
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut out, "general.architecture", "qwen3");
    push_kv_u32(&mut out, "qwen3.block_count", 1);
    push_kv_u32(&mut out, "qwen3.embedding_length", d_model);
    push_kv_u32(&mut out, "qwen3.feed_forward_length", d_ffn);
    push_kv_u32(&mut out, "qwen3.attention.head_count", n_heads);
    push_kv_u32(&mut out, "qwen3.attention.head_count_kv", n_kv_heads);
    push_kv_u32(&mut out, "qwen3.attention.key_length", head_dim);
    push_kv_f32(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_f32(&mut out, "qwen3.rope.freq_base", 1_000_000.0);
    push_kv_u32(&mut out, "qwen3.context_length", 128);
    push_kv_u32(&mut out, "general.alignment", 32);
    push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
    push_kv_str_arr(&mut out, "tokenizer.ggml.tokens", &["a", "b", "c", "<|endoftext|>"]);
    push_kv_str_arr(&mut out, "tokenizer.ggml.merges", &[]);
    push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 3);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 3);
    if let Some((k, vals)) = mrl_dims {
        push_str(&mut out, k);
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut rel_off = 0u64;
    for (name, dims, type_id, byte_len) in &tensors {
        let aligned_off = (rel_off + 31) & !31;
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&type_id.to_le_bytes());
        out.extend_from_slice(&aligned_off.to_le_bytes());
        rel_off = aligned_off + (*byte_len as u64);
    }

    let aligned_hdr = (out.len() + 31) & !31;
    out.resize(aligned_hdr, 0);
    let data_base = out.len();
    let total_data = (rel_off as usize + 31) & !31;
    out.resize(data_base + total_data, 0);
    let mut f = std::fs::File::create(path).expect("create cpu fallback gguf");
    f.write_all(&out).expect("write cpu fallback gguf");
}

#[test]
fn test_gguf_metadata_mrl_dims_fallback_and_validation() {
    let dir = temp_test_dir("gguf_meta_mrl_dims");
    let base_gguf = dir.join("base.gguf");
    geru_rt::generator::generate_canonical_gguf_v3(
        &base_gguf,
        geru_rt::generator::ModelArchPreset::MiniTest,
        Some(1),
        Some(128),
    )
    .expect("generate MiniTest GGUF");

    let valid_gguf = dir.join("with_valid_mrl.gguf");
    patch_gguf_with_u32_array_kv(&base_gguf, &valid_gguf, "qwen3.mrl_dims", &[32, 64, 128]);

    // GPU/Unified repack paths inherit and validate GGUF metadata `mrl_dims`.
    for (label, profile, use_hadamard, fast_per_row) in [
        ("unified", PackProfile::Unified, true, true),
        ("gpu", PackProfile::Gpu, false, false),
    ] {
        let out_geru = dir.join(format!("valid_{label}.geru"));
        geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims(
            &valid_gguf,
            &out_geru,
            1,
            profile,
            use_hadamard,
            fast_per_row,
            false,
            false,
            true,
            &[],
        )
        .unwrap_or_else(|e| panic!("{label} valid metadata mrl_dims failed: {e}"));

        let f = geru_rt::fs_util::exclusive_read_open(&out_geru).unwrap();
        let mmap = geru_rt::memory::MemoryMappedModel::from_file(&f).unwrap();
        let view = geru_rt::format::GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        assert_ne!(
            view.header().flags & geru_rt::format::FLAG_MRL_SUPPORTED,
            0,
            "{label} should set FLAG_MRL_SUPPORTED from GGUF metadata"
        );
        let text_spec = geru_rt::format::TextModalitySpec::from_kv_map(view.kv()).unwrap();
        assert_eq!(text_spec.mrl_dims, vec![32, 64, 128]);
    }

    // CPU conversion fallback path (non-32-aligned hidden_size=48) also inherits metadata `mrl_dims`.
    let cpu_valid_gguf = dir.join("cpu_valid_mrl.gguf");
    write_cpu_fallback_gguf(&cpu_valid_gguf, Some(("qwen3.mrl_dims", &[16, 32])));
    let cpu_out_geru = dir.join("cpu_valid.geru");
    geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims(
        &cpu_valid_gguf,
        &cpu_out_geru,
        1,
        PackProfile::Gpu,
        false,
        false,
        false,
        false,
        true,
        &[],
    )
    .expect("cpu fallback valid metadata mrl_dims");
    {
        let f = geru_rt::fs_util::exclusive_read_open(&cpu_out_geru).unwrap();
        let mmap = geru_rt::memory::MemoryMappedModel::from_file(&f).unwrap();
        let view = geru_rt::format::GeruContainerView::parse_and_validate(mmap.data()).unwrap();
        assert_ne!(view.header().flags & geru_rt::format::FLAG_MRL_SUPPORTED, 0);
        let text_spec = geru_rt::format::TextModalitySpec::from_kv_map(view.kv()).unwrap();
        assert_eq!(text_spec.mrl_dims, vec![16, 32]);
    }

    // Invalid metadata mrl_dims (unsorted, zero, duplicate, > hidden_size) fail on both repack and CPU paths.
    for (tag, bad_dims, bad_cpu_dims) in [
        ("zero", vec![0u32, 64], vec![0u32, 32]),
        ("unsorted", vec![64u32, 32], vec![32u32, 16]),
        ("dup", vec![32u32, 32], vec![16u32, 16]),
        ("oob", vec![32u32, 256], vec![16u32, 64]),
    ] {
        let bad_gguf = dir.join(format!("bad_{tag}.gguf"));
        patch_gguf_with_u32_array_kv(&base_gguf, &bad_gguf, "qwen3.mrl_dims", &bad_dims);

        for (label, profile, use_hadamard, fast_per_row) in [
            ("unified", PackProfile::Unified, true, true),
            ("gpu", PackProfile::Gpu, false, false),
        ] {
            let err = geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims(
                &bad_gguf,
                &dir.join(format!("bad_{tag}_{label}.geru")),
                1,
                profile,
                use_hadamard,
                fast_per_row,
                false,
                false,
                true,
                &[],
            )
            .expect_err(&format!("{tag} ({label}) invalid metadata mrl_dims must fail"));
            assert!(!err.is_empty());
        }

        let bad_cpu_gguf = dir.join(format!("bad_cpu_{tag}.gguf"));
        write_cpu_fallback_gguf(&bad_cpu_gguf, Some(("qwen3.mrl_dims", &bad_cpu_dims)));
        let err = geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims(
            &bad_cpu_gguf,
            &dir.join(format!("bad_cpu_{tag}.geru")),
            1,
            PackProfile::Gpu,
            false,
            false,
            false,
            false,
            true,
            &[],
        )
        .expect_err(&format!("{tag} (cpu) invalid metadata mrl_dims must fail"));
        assert!(!err.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
