//! Unit tests for Layer-Major Batching & Single-Pass Branched Causal Late Chunking.

use geru_rt::batch::{LateChunkPlan, LayerMajorBatch};
use geru_rt::gguf::GgufMetadata;
use geru_rt::tokenizer::GgufTokenizer;
use geru_rt::embedding::cosine_similarity_f32;

#[test]
fn test_layer_major_batch_allocation_and_indexing() {
    let d_model = 64;
    // Batch of 3 variable-length sequences
    let seq0 = vec![101, 102, 103];                // length 3
    let seq1 = vec![201, 202, 203, 204, 205, 206, 207]; // length 7
    let seq2 = vec![301, 302, 303, 304, 305];      // length 5

    let sequences = vec![seq0, seq1, seq2];
    let mut batch = LayerMajorBatch::new(sequences, d_model);

    assert_eq!(batch.batch_size, 3);
    assert!(!batch.is_empty());
    assert_eq!(batch.seq_lens, vec![3, 7, 5]);
    assert_eq!(batch.total_tokens(), 15);
    assert_eq!(batch.max_seq_len(), 7);
    assert_eq!(batch.d_model, 64);

    // Verify buffer shapes
    assert_eq!(batch.hiddens[0].len(), 3 * d_model);
    assert_eq!(batch.hiddens[1].len(), 7 * d_model);
    assert_eq!(batch.hiddens[2].len(), 5 * d_model);

    // Residual buffers are omitted (hidden state updates happen in place)
    assert!(batch.residuals.is_empty());

    // Verify RAM bytes calculation (50% reduction from eliminating dead residuals)
    let ram_bytes = batch.total_ram_bytes();
    let expected_floats_bytes = 15 * d_model * std::mem::size_of::<f32>();
    assert!(ram_bytes >= expected_floats_bytes);

    // Test token access and mutation
    // Mutate token 2 of sequence 1
    if let Some(tok_hidden) = batch.token_hidden_mut(1, 2) {
        assert_eq!(tok_hidden.len(), d_model);
        tok_hidden[0] = 42.0;
        tok_hidden[d_model - 1] = 99.0;
    } else {
        panic!("token_hidden_mut(1, 2) should return Some");
    }

    // Verify via immutable access
    let tok_hidden_read = batch.token_hidden(1, 2).expect("token_hidden(1, 2) must exist");
    assert_eq!(tok_hidden_read[0], 42.0);
    assert_eq!(tok_hidden_read[d_model - 1], 99.0);

    // Out of bounds checks
    assert!(batch.token_hidden(1, 7).is_none()); // seq 1 has length 7, idx 7 is out of bounds
    assert!(batch.token_hidden(3, 0).is_none()); // seq 3 is out of bounds
    assert!(batch.token_hidden_mut(0, 10).is_none());

    // Sequence buffer access
    assert_eq!(batch.sequence_hidden(0).unwrap().len(), 3 * d_model);
    assert!(batch.sequence_residual(2).is_none());
    assert!(batch.sequence_hidden(5).is_none());
}

#[test]
fn test_layer_major_batch_empty() {
    let batch = LayerMajorBatch::new(Vec::new(), 128);
    assert_eq!(batch.batch_size, 0);
    assert!(batch.is_empty());
    assert_eq!(batch.total_tokens(), 0);
    assert_eq!(batch.max_seq_len(), 0);
    assert_eq!(batch.d_model, 128);
    assert!(batch.token_hidden(0, 0).is_none());
}

#[test]
fn test_late_chunk_plan_packing_and_virtual_eos() {
    let metadata = GgufMetadata::default();
    let tokenizer = GgufTokenizer::from_metadata(&metadata).expect("Fallback tokenizer must succeed");
    let eos_id = tokenizer.eos_token_id;

    let chunks = [
        "Introduction to out of core inference",
        "Grouped query attention mechanics and KV cache reuse",
        "Matryoshka representation learning and binary embeddings",
    ];

    let plan = LateChunkPlan::plan_late_chunking(&chunks, &tokenizer);

    assert_eq!(plan.num_chunks, 3);
    assert!(!plan.is_empty());
    assert_eq!(plan.chunk_eos_positions.len(), 3);
    assert_eq!(plan.chunk_boundaries.len(), 3);

    // Check virtual EOS insertion and positions
    for (k, &eos_pos) in plan.chunk_eos_positions.iter().enumerate() {
        assert_eq!(
            plan.packed_tokens[eos_pos], eos_id,
            "Virtual EOS token at pos {} must equal tokenizer eos_token_id ({})",
            eos_pos, eos_id
        );

        let (start, end) = plan.chunk_boundaries[k];
        assert_eq!(eos_pos, end, "Virtual EOS must directly follow chunk content");

        // Document tokens before this EOS
        let doc_tokens = &plan.packed_tokens[start..end];
        let expected_tokens = tokenizer.encode(chunks[k], false);
        assert_eq!(doc_tokens, &expected_tokens[..], "Chunk {} tokens mismatch", k);
    }

    // Verify sequence total length
    let sum_doc_tokens: usize = plan.chunk_boundaries.iter().map(|(s, e)| e - s).sum();
    assert_eq!(plan.total_tokens(), sum_doc_tokens + 3); // 3 virtual EOS tokens

    // Verify AttentionMask configuration
    let mask = plan.attention_mask();
    let eos0 = plan.chunk_eos_positions[0];
    let eos1 = plan.chunk_eos_positions[1];
    let eos2 = plan.chunk_eos_positions[2];

    // Document tokens in chunk 1 (e.g. boundary 1 start) attending to document tokens in chunk 0: allowed
    let chunk1_first_token = plan.chunk_boundaries[1].0;
    assert!(mask.is_allowed(chunk1_first_token, 0));

    // Document token in chunk 1 attending to intermediate virtual EOS 0: disallowed!
    assert!(
        !mask.is_allowed(chunk1_first_token, eos0),
        "Document tokens must ignore intermediate virtual EOS markers"
    );

    // Document token attending to subsequent virtual EOS 1: disallowed (causal)
    assert!(!mask.is_allowed(chunk1_first_token, eos1));

    // Virtual EOS 0 attending to document tokens in Chunk 0: allowed
    assert!(mask.is_allowed(eos0, 0));
    assert!(mask.is_allowed(eos0, eos0 - 1));

    // Virtual EOS 1 attending to document tokens in Chunk 0 and Chunk 1: allowed
    assert!(mask.is_allowed(eos1, 0));
    assert!(mask.is_allowed(eos1, chunk1_first_token));

    // Virtual EOS 1 attending to intermediate virtual EOS 0: disallowed
    assert!(!mask.is_allowed(eos1, eos0));

    // Virtual EOS 2 attending to self: allowed
    assert!(mask.is_allowed(eos2, eos2));
}

#[test]
fn test_late_chunk_extract_chunk_embeddings_full_sequence() {
    let metadata = GgufMetadata::default();
    let tokenizer = GgufTokenizer::from_metadata(&metadata).unwrap();

    let chunks = ["Alpha chunk", "Beta chunk", "Gamma chunk"];
    let plan = LateChunkPlan::plan_late_chunking(&chunks, &tokenizer);

    let n_tokens = plan.total_tokens();
    let d_model = 32;
    let d_mrl = 16;

    // Simulate full sequence hidden activations [N, d_model]
    let mut full_hiddens = vec![0.0f32; n_tokens * d_model];

    // Put distinct unique non-zero orthogonal signatures at each virtual EOS position
    for (k, &eos_pos) in plan.chunk_eos_positions.iter().enumerate() {
        let start = eos_pos * d_model;
        // Chunk k has peak at dimension k
        full_hiddens[start + k] = 10.0 * (k as f32 + 1.0);
        full_hiddens[start + 15] = 2.0; // Shared baseline dimension
    }

    // Extract chunk embeddings
    let chunk_vecs = plan.extract_chunk_embeddings(&full_hiddens, d_mrl);
    assert_eq!(chunk_vecs.len(), 3);

    for (k, vec) in chunk_vecs.iter().enumerate() {
        assert_eq!(vec.len(), d_mrl);

        // Verify exact L2 normalization: ||vec||_2 == 1.0
        let norm: f32 = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "Chunk {} vector must be strictly L2-normalized: norm={}",
            k, norm
        );

        // Verify chunk-specific signature was captured
        assert!(
            vec[k] > 0.5,
            "Chunk {} vector dimension {} must have high activation, got {}",
            k, k, vec[k]
        );
    }

    // Verify vectors from different chunks are distinct
    let sim_0_1 = cosine_similarity_f32(&chunk_vecs[0], &chunk_vecs[1]);
    let sim_0_2 = cosine_similarity_f32(&chunk_vecs[0], &chunk_vecs[2]);
    let sim_1_2 = cosine_similarity_f32(&chunk_vecs[1], &chunk_vecs[2]);

    assert!(sim_0_1 < 0.9, "Distinct chunks must produce distinct embeddings");
    assert!(sim_0_2 < 0.9);
    assert!(sim_1_2 < 0.9);

    // MultiResEmbedding extraction
    let multi_res = plan.extract_chunk_multi_res(&full_hiddens, d_mrl);
    assert_eq!(multi_res.len(), 3);
    for mr in &multi_res {
        assert_eq!(mr.dim, d_mrl);
        assert_eq!(mr.fp32.len(), d_mrl);
        assert_eq!(mr.fp16.len(), d_mrl);
        assert_eq!(mr.int8.len(), d_mrl);
        assert_eq!(mr.binary_u64.len(), 1); // 16 dims fit in 1 u64 word
    }
}

#[test]
fn test_late_chunk_extract_chunk_embeddings_pre_sliced_eos() {
    let metadata = GgufMetadata::default();
    let tokenizer = GgufTokenizer::from_metadata(&metadata).unwrap();

    let chunks = ["Doc chunk 1", "Doc chunk 2"];
    let plan = LateChunkPlan::plan_late_chunking(&chunks, &tokenizer);

    let k = plan.num_chunks; // 2
    let d_model = 64;
    let d_mrl = 32;

    // Simulate pre-sliced virtual EOS activations [K, d_model] directly from Layer L-1
    let mut presliced_eos = vec![0.0f32; k * d_model];
    // Chunk 0
    presliced_eos[0] = 5.0;
    presliced_eos[1] = 5.0;
    // Chunk 1
    presliced_eos[d_model + 2] = 8.0;
    presliced_eos[d_model + 3] = 8.0;

    let chunk_vecs = plan.extract_chunk_embeddings(&presliced_eos, d_mrl);
    assert_eq!(chunk_vecs.len(), 2);

    for (chunk_idx, vec) in chunk_vecs.iter().enumerate() {
        assert_eq!(vec.len(), d_mrl);
        let norm: f32 = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        if chunk_idx == 0 {
            assert!((vec[0] - (0.5f32).sqrt()).abs() < 1e-4);
            assert!((vec[1] - (0.5f32).sqrt()).abs() < 1e-4);
            assert_eq!(vec[2], 0.0);
        } else {
            assert_eq!(vec[0], 0.0);
            assert!((vec[2] - (0.5f32).sqrt()).abs() < 1e-4);
            assert!((vec[3] - (0.5f32).sqrt()).abs() < 1e-4);
        }
    }
}
