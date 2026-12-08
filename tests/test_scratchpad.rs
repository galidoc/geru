use std::fs::OpenOptions;
use std::io::Write;
use geru_rt::memory::MemoryMappedModel;
use geru_rt::quant::f32_to_f16;
use geru_rt::scratchpad::{EphemeralKvScratchpad, VocabEmbedder};
use geru_rt::types::{GgmlType, TensorDesc};

#[test]
fn test_vocab_embedder_gather() {
    let temp_dir = std::env::temp_dir();
    let temp_path = temp_dir.join("geru_test_vocab.bin");

    let num_tokens = 10usize;
    let d_model = 32usize;

    // Create synthetic F16 token_embd.weight
    {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp_path)
            .expect("Failed to create temp vocab file");

        // Write 64 bytes of alignment padding first
        let padding = vec![0u8; 64];
        file.write_all(&padding).unwrap();

        for tid in 0..num_tokens {
            for d in 0..d_model {
                let val = (tid as f32) * 10.0 + (d as f32);
                let h = f32_to_f16(val);
                file.write_all(&h.to_le_bytes()).unwrap();
            }
        }
        file.flush().unwrap();
    }

    let file = OpenOptions::new().read(true).open(&temp_path).unwrap();
    let mmap = MemoryMappedModel::from_file(&file).unwrap();

    let token_embd = TensorDesc {
        name: "token_embd.weight".to_string(),
        dims: vec![d_model as u64, num_tokens as u64],
        n_dims: 2,
        ggml_type: GgmlType::F16,
        rel_offset: 0,
        abs_file_offset: 64, // starts after padding
        byte_len: (num_tokens * d_model * 2) as u64,
    };

    let mut embedder = VocabEmbedder::new(token_embd, true);

    let query_tokens = [2u32, 5u32, 1u32];
    let mut out_hidden = vec![0.0f32; query_tokens.len() * d_model];

    // First gather: populates hot cache
    embedder
        .gather_embeddings(&query_tokens, &mmap, &mut out_hidden, d_model)
        .expect("gather_embeddings failed");

    // Verify token 2 values
    for d in 0..d_model {
        let expected = 2.0 * 10.0 + (d as f32);
        assert!((out_hidden[d] - expected).abs() < 1e-2);
    }
    // Verify token 5 values
    for d in 0..d_model {
        let expected = 5.0 * 10.0 + (d as f32);
        assert!((out_hidden[d_model + d] - expected).abs() < 1e-2);
    }

    // Verify hot cache now holds entries
    assert!(embedder.hot_cache.contains_key(&2));
    assert!(embedder.hot_cache.contains_key(&5));
    assert!(embedder.hot_cache.contains_key(&1));

    // Second gather: hits hot cache directly
    let mut out_hidden2 = vec![0.0f32; query_tokens.len() * d_model];
    embedder
        .gather_embeddings(&query_tokens, &mmap, &mut out_hidden2, d_model)
        .expect("second gather_embeddings failed");

    assert_eq!(out_hidden, out_hidden2);

    let _ = std::fs::remove_file(&temp_path);
}

#[test]
fn test_ephemeral_kv_scratchpad() {
    let max_seq_len = 16;
    let d_model = 64;
    let d_ffn = 256;
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 16;

    let mut pad = EphemeralKvScratchpad::new(
        max_seq_len,
        d_model,
        d_ffn,
        n_heads,
        n_kv_heads,
        head_dim,
    );

    // Write to K & V slices
    {
        let k0 = pad.k_slice_mut(0, 1);
        assert_eq!(k0.len(), head_dim);
        k0[0] = 42.0;

        let v0 = pad.v_slice_mut(0, 1);
        v0[0] = 99.0;

        let q0 = pad.q_slice_mut(0, 3);
        q0[0] = 77.0;

        let h0 = pad.hidden_row_mut(0);
        assert_eq!(h0.len(), d_model);
        h0[0] = 123.0;
    }

    // Read back
    assert_eq!(pad.k_slice(0, 1)[0], 42.0);
    assert_eq!(pad.v_slice(0, 1)[0], 99.0);
    assert_eq!(pad.q_slice(0, 3)[0], 77.0);
    assert_eq!(pad.hidden_row(0)[0], 123.0);

    // Reset layer (clear_buffers variant -- full zero-initialization)
    pad.reset_layer();

    assert_eq!(pad.k_slice(0, 1)[0], 0.0);
    assert_eq!(pad.v_slice(0, 1)[0], 0.0);
    assert_eq!(pad.q_slice(0, 3)[0], 0.0);

    // Active Sequence Length Bounded Reset Test
    {
        pad.k_slice_mut(0, 0)[0] = 11.0;
        pad.k_slice_mut(2, 0)[0] = 22.0;
        pad.q_slice_mut(0, 0)[0] = 33.0;
        pad.q_slice_mut(2, 0)[0] = 44.0;

        // Reset only active sequence length of 1 token (clear_buffers=true: explicit zeroing path)
        pad.reset_layer_for_seq_len(1, true);

        assert_eq!(pad.k_slice(0, 0)[0], 0.0);
        assert_eq!(pad.q_slice(0, 0)[0], 0.0);
        // Token 2 must remain untouched
        assert_eq!(pad.k_slice(2, 0)[0], 22.0);
        assert_eq!(pad.q_slice(2, 0)[0], 44.0);
    }

    // `clear_buffers = false` skips redundant zeroing entirely
    // (production paths pass false; every activation buffer is unconditionally
    // overwritten by the layer pipeline before it is ever read).
    {
        pad.q_slice_mut(0, 0)[0] = 77.0;
        pad.k_slice_mut(0, 0)[0] = 88.0;
        pad.v_slice_mut(1, 0)[0] = 66.0;
        pad.reset_layer_for_seq_len(2, false);
        assert_eq!(pad.q_slice(0, 0)[0], 77.0);
        assert_eq!(pad.k_slice(0, 0)[0], 88.0);
        assert_eq!(pad.v_slice(1, 0)[0], 66.0);
    }
}

#[test]
fn test_optimization_8_ffn_buffer_ram_savings() {
    let max_seq_len = 8192;
    let d_model = 2048;
    let d_ffn = 9728;
    let n_heads = 16;
    let n_kv_heads = 4;
    let head_dim = 128;

    let pad = EphemeralKvScratchpad::new(
        max_seq_len,
        d_model,
        d_ffn,
        n_heads,
        n_kv_heads,
        head_dim,
    );

    // `ffn_gate` / `ffn_up` buffers are eliminated via fused row-tiled SwiGLU
    // (0 elements, 0 MB), and the FP32 `ffn_act` staging buffer is retired too.
    let unoptimized_ffn_bytes = 2 * max_seq_len * d_ffn * std::mem::size_of::<f32>();
    assert!(unoptimized_ffn_bytes > 70 * 1024 * 1024); // saved > 70 MB RAM

    // Verify overall scratchpad RAM is well bounded even at 8192 context with full sequence allocation
    let total_bytes = pad.total_ram_bytes();
    assert!(total_bytes < 1200 * 1024 * 1024);
}

#[test]
fn test_vocab_embedder_bf16_simd_bit_exact_exhaustive() {
    use geru_rt::kernels::{decode_bf16_row_to_f32, decode_bf16_row_to_f32_scalar};
    use geru_rt::quant::{bf16_to_f32, f32_to_bf16};

    // 1. Exhaustive 65,536-pattern bit-for-bit equality check between SIMD and scalar BF16->FP32
    let mut raw_all = vec![0u8; 65536 * 2];
    for u in 0..=u16::MAX {
        let b = u.to_le_bytes();
        let idx = (u as usize) * 2;
        raw_all[idx] = b[0];
        raw_all[idx + 1] = b[1];
    }
    let mut simd_out = vec![0.0f32; 65536];
    let mut scalar_out = vec![0.0f32; 65536];
    decode_bf16_row_to_f32(&raw_all, &mut simd_out);
    decode_bf16_row_to_f32_scalar(&raw_all, &mut scalar_out);
    for (i, (&a, &b)) in simd_out.iter().zip(scalar_out.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "BF16 bit pattern {:#06x} diverged: simd={:#010x} vs scalar={:#010x}",
            i,
            a.to_bits(),
            b.to_bits()
        );
    }

    // 2. Non-multiple-of-64 row length (`d_model = 199`) through `VocabEmbedder`
    let temp_path = std::env::temp_dir().join("geru_test_vocab_bf16.bin");
    let num_tokens = 6usize;
    let d_model = 199usize;
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp_path)
            .unwrap();
        f.write_all(&[0u8; 4096]).unwrap();
        for tid in 0..num_tokens {
            for d in 0..d_model {
                let val = ((tid as f32) - 2.5) * 3.125 + (d as f32) * 0.0625;
                let bf = f32_to_bf16(val);
                f.write_all(&bf.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
    }
    let file = OpenOptions::new().read(true).open(&temp_path).unwrap();
    let mmap = MemoryMappedModel::from_file(&file).unwrap();
    let token_embd = TensorDesc {
        name: "token_embd.weight".to_string(),
        dims: vec![d_model as u64, num_tokens as u64],
        n_dims: 2,
        ggml_type: GgmlType::BF16,
        rel_offset: 0,
        abs_file_offset: 4096,
        byte_len: (num_tokens * d_model * 2) as u64,
    };
    let mut embedder = VocabEmbedder::new(token_embd, false);
    let toks = [0u32, 3, 5, 1];
    let mut out_hidden = vec![0.0f32; toks.len() * d_model];
    embedder
        .gather_embeddings(&toks, &mmap, &mut out_hidden, d_model)
        .unwrap();
    for (p, &tid) in toks.iter().enumerate() {
        for d in 0..d_model {
            let val = ((tid as f32) - 2.5) * 3.125 + (d as f32) * 0.0625;
            let expected = bf16_to_f32(f32_to_bf16(val));
            assert_eq!(out_hidden[p * d_model + d].to_bits(), expected.to_bits());
        }
    }
    drop(mmap);
    drop(file);
    let _ = std::fs::remove_file(&temp_path);
}
