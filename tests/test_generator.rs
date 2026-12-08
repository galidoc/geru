//! Unit tests for Canonical GGUF v3 Model Generator.

use std::fs;
use std::path::PathBuf;
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
use geru_rt::gguf::GgufModel;
use geru_rt::tokenizer::{GgufTokenizer, TOKEN_EOS_QWEN, TOKEN_IM_START, TOKEN_IM_END};
use geru_rt::types::GgmlType;

fn temp_model_path(suffix: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("geru_test_{}_{}_{}.gguf", suffix, std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    p
}

#[test]
fn test_generate_canonical_minitest() {
    let path = temp_model_path("minitest");
    let result = generate_canonical_gguf_v3(&path, ModelArchPreset::MiniTest, None, None);
    assert!(result.is_ok(), "Generation must succeed: {:?}", result.err());
    let bytes_written = result.unwrap();
    assert!(bytes_written > 0);

    // Verify file exists and has expected size
    let file_meta = fs::metadata(&path).expect("Model file must exist");
    assert_eq!(file_meta.len(), bytes_written);

    // Load and inspect through GgufModel parser
    let model = GgufModel::load(&path).expect("Canonical model must parse successfully");

    // 1. Hyperparams
    assert_eq!(model.hyperparams.architecture, "qwen3");
    assert_eq!(model.hyperparams.block_count, 2);
    assert_eq!(model.hyperparams.embedding_length, 128);
    assert_eq!(model.hyperparams.feed_forward_length, 384);
    assert_eq!(model.hyperparams.head_count, 4);
    assert_eq!(model.hyperparams.head_count_kv, 2);
    assert_eq!(model.hyperparams.head_dim, 32);
    assert_eq!(model.hyperparams.rms_norm_eps, 1e-6);
    assert_eq!(model.hyperparams.rope_freq_base, 1_000_000.0);
    assert_eq!(model.hyperparams.context_length, 32768);

    // 2. Global Tensors
    let token_embd = model.global_tensors.token_embd.as_ref().expect("token_embd.weight must exist");
    assert_eq!(token_embd.dims, vec![128, 256]);
    assert_eq!(token_embd.ggml_type, GgmlType::F16);

    let output_norm = model.global_tensors.output_norm.as_ref().expect("output_norm.weight must exist");
    assert_eq!(output_norm.dims, vec![128]);
    assert_eq!(output_norm.ggml_type, GgmlType::F32);

    let output = model.global_tensors.output.as_ref().expect("output.weight must exist");
    assert_eq!(output.dims, vec![128, 256]);
    assert_eq!(output.ggml_type, GgmlType::F16);

    // 3. Per-Layer Tensors
    assert_eq!(model.layers.len(), 2);
    for (l, layer) in model.layers.iter().enumerate() {
        assert_eq!(layer.layer_idx, l);
        assert!(layer.min_file_offset < layer.max_file_offset);
        assert!(layer.total_bytes > 0);

        let attn_norm = layer.attn_norm.as_ref().expect("attn_norm.weight");
        assert_eq!(attn_norm.dims, vec![128]);
        assert_eq!(attn_norm.ggml_type, GgmlType::F32);

        // Q: [d_model, n_heads * head_dim] = [128, 4 * 32 = 128]
        let attn_q = layer.attn_q.as_ref().expect("attn_q.weight");
        assert_eq!(attn_q.dims, vec![128, 128]);
        assert_eq!(attn_q.ggml_type, GgmlType::F16);

        // K: [d_model, n_kv_heads * head_dim] = [128, 2 * 32 = 64]
        let attn_k = layer.attn_k.as_ref().expect("attn_k.weight");
        assert_eq!(attn_k.dims, vec![128, 64]);
        assert_eq!(attn_k.ggml_type, GgmlType::F16);

        // V: [d_model, n_kv_heads * head_dim] = [128, 64]
        let attn_v = layer.attn_v.as_ref().expect("attn_v.weight");
        assert_eq!(attn_v.dims, vec![128, 64]);
        assert_eq!(attn_v.ggml_type, GgmlType::F16);

        // Q-norm: [head_dim] = [32]
        let q_norm = layer.attn_q_norm.as_ref().expect("attn_q_norm.weight");
        assert_eq!(q_norm.dims, vec![32]);
        assert_eq!(q_norm.ggml_type, GgmlType::F32);

        // K-norm: [head_dim] = [32]
        let k_norm = layer.attn_k_norm.as_ref().expect("attn_k_norm.weight");
        assert_eq!(k_norm.dims, vec![32]);
        assert_eq!(k_norm.ggml_type, GgmlType::F32);

        // Attention Output: [n_heads * head_dim, d_model] = [128, 128]
        let attn_out = layer.attn_output.as_ref().expect("attn_output.weight");
        assert_eq!(attn_out.dims, vec![128, 128]);
        assert_eq!(attn_out.ggml_type, GgmlType::F16);

        // FFN Norm: [d_model] = [128]
        let ffn_norm = layer.ffn_norm.as_ref().expect("ffn_norm.weight");
        assert_eq!(ffn_norm.dims, vec![128]);
        assert_eq!(ffn_norm.ggml_type, GgmlType::F32);

        // Gate: [d_model, d_ffn] = [128, 384]
        let ffn_gate = layer.ffn_gate.as_ref().expect("ffn_gate.weight");
        assert_eq!(ffn_gate.dims, vec![128, 384]);
        assert_eq!(ffn_gate.ggml_type, GgmlType::F16);

        // Up: [d_model, d_ffn] = [128, 384]
        let ffn_up = layer.ffn_up.as_ref().expect("ffn_up.weight");
        assert_eq!(ffn_up.dims, vec![128, 384]);
        assert_eq!(ffn_up.ggml_type, GgmlType::F16);

        // Down: [d_ffn, d_model] = [384, 128]
        let ffn_down = layer.ffn_down.as_ref().expect("ffn_down.weight");
        assert_eq!(ffn_down.dims, vec![384, 128]);
        assert_eq!(ffn_down.ggml_type, GgmlType::F16);
    }

    // 4. Tokenizer Metadata
    let tok = GgufTokenizer::from_metadata(&model.metadata).expect("Tokenizer extraction must succeed");
    assert!(!tok.is_fallback);
    assert_eq!(tok.eos_token_id, 255);
    assert!(tok.add_eos_token);
    assert!(!tok.bpe_ranks.is_empty());
    assert_eq!(tok.token_to_id.get(TOKEN_EOS_QWEN), Some(&255));
    assert!(tok.token_to_id.contains_key(TOKEN_IM_START));
    assert!(tok.token_to_id.contains_key(TOKEN_IM_END));

    let _ = fs::remove_file(&path);
}

#[test]
fn test_generate_canonical_qwen3_4b_geometry() {
    let path = temp_model_path("qwen3_4b");
    // Generate 1 layer with vocab size 128 for rapid testing
    let result = generate_canonical_gguf_v3(&path, ModelArchPreset::Qwen3_4B, Some(1), Some(128));
    assert!(result.is_ok());

    let model = GgufModel::load(&path).expect("Qwen3-4B must load");
    assert_eq!(model.hyperparams.architecture, "qwen3");
    assert_eq!(model.hyperparams.embedding_length, 2560);
    assert_eq!(model.hyperparams.feed_forward_length, 9728);
    assert_eq!(model.hyperparams.head_count, 32);
    assert_eq!(model.hyperparams.head_count_kv, 8);
    assert_eq!(model.hyperparams.head_dim, 128);

    let l0 = &model.layers[0];
    // Qwen3-4B Q projection: [d_model, 32 * 128 = 4096]
    assert_eq!(l0.attn_q.as_ref().unwrap().dims, vec![2560, 4096]);
    // K projection: [d_model, 8 * 128 = 1024]
    assert_eq!(l0.attn_k.as_ref().unwrap().dims, vec![2560, 1024]);
    // V projection: [d_model, 8 * 128 = 1024]
    assert_eq!(l0.attn_v.as_ref().unwrap().dims, vec![2560, 1024]);
    // Q-norm: [128]
    assert_eq!(l0.attn_q_norm.as_ref().unwrap().dims, vec![128]);
    // K-norm: [128]
    assert_eq!(l0.attn_k_norm.as_ref().unwrap().dims, vec![128]);
    // Attention Output: [4096, 2560]
    assert_eq!(l0.attn_output.as_ref().unwrap().dims, vec![4096, 2560]);
    // SwiGLU: [2560, 9728] and [9728, 2560]
    assert_eq!(l0.ffn_gate.as_ref().unwrap().dims, vec![2560, 9728]);
    assert_eq!(l0.ffn_up.as_ref().unwrap().dims, vec![2560, 9728]);
    assert_eq!(l0.ffn_down.as_ref().unwrap().dims, vec![9728, 2560]);

    let _ = fs::remove_file(&path);
}
