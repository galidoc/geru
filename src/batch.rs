//! # Layer-Major Multi-Chunk Batching & Single-Pass Branched Causal Late Chunking
//!
//! Provides the execution containers and graph-planning structures for high-throughput
//! out-of-core batch inference and single-pass document late chunking:
//! - **Layer-Major Batching (`LayerMajorBatch`)**:
//!   Advances a batch of `M` independent sequences layer-by-layer through the model.
//!   Streams each layer's weights from disk exactly once per forward pass, reducing
//!   SSD read amplification by `M`x while keeping peak RAM under the strict budget.
//! - **Single-Pass Branched Causal Late Chunking (`LateChunkPlan`)**:
//!   Packs multiple document chunks separated by virtual pooling tokens into a single sequence:
//!   `[Chunk_0, EOS_0, Chunk_1, EOS_1, ..., Chunk_{K-1}, EOS_{K-1}]`.
//!   Uses the `BranchedCausal` mask so document tokens causally attend only within document flow
//!   (ignoring intermediate virtual EOS markers), while each `EOS_k` attends to all document tokens
//!   up to the end of `Chunk_k`. At the final layer, extracts `K` context-aware chunk vectors
//!   in a single forward pass without re-encoding overlapping context.

use crate::attention::AttentionMask;
use crate::embedding::MultiResEmbedding;
use crate::tokenizer::GgufTokenizer;

/// Helper function to L2-normalize a floating-point slice.
#[inline]
fn l2_normalize(slice: &[f32]) -> Vec<f32> {
    if slice.is_empty() {
        return Vec::new();
    }
    let sum_sq: f32 = slice.iter().map(|&x| x * x).sum();
    let inv_norm = 1.0 / (sum_sq + 1e-12).sqrt();
    slice.iter().map(|&x| x * inv_norm).collect()
}

// Layer-Major Batch Container

/// Container managing a batch of `M` input sequences advancing layer-by-layer through the model.
///
/// In standard sequence-major inference, processing `M` sequences requires streaming all `L` layers
/// from SSD `M` times (`M * L` layer stream events). In Layer-Major Batching,
/// each layer `l in 0..L` is loaded from disk into RAM **once**, all `M` sequences are
/// advanced through layer `l`, and the layer is then evicted. This achieves an `M`x reduction
/// in SSD read traffic and total I/O time while maintaining a flat, sub-1GB memory footprint.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerMajorBatch {
    /// Number of sequences in the batch (`M`).
    pub batch_size: usize,
    /// Input token IDs per sequence: `[M, seq_len_m]`.
    pub sequences: Vec<Vec<u32>>,
    /// Length of each sequence in tokens: `[M]`.
    pub seq_lens: Vec<usize>,
    /// Current hidden state `H^(l)_m` in `R^{seq_len_m x d_model}` for each sequence `m`.
    pub hiddens: Vec<Vec<f32>>,
    /// Residual connection accumulator buffer `R^(l)_m` in `R^{seq_len_m x d_model}` for each sequence `m`.
    pub residuals: Vec<Vec<f32>>,
    /// Model embedding dimension `d_model`.
    pub d_model: usize,
}

impl LayerMajorBatch {
    /// Initializes a new layer-major batch for `M` token sequences.
    ///
    /// Allocates contiguous zeroed working buffers for hidden states and residual connections
    /// according to each sequence's length and the model embedding dimension `d_model`.
    pub fn new(sequences: Vec<Vec<u32>>, d_model: usize) -> Self {
        let batch_size = sequences.len();
        let seq_lens: Vec<usize> = sequences.iter().map(|s| s.len()).collect();

        let hiddens: Vec<Vec<f32>> = seq_lens
            .iter()
            .map(|&len| {
                let elems = len
                    .checked_mul(d_model)
                    .expect("LayerMajorBatch hidden buffer size overflow");
                vec![0.0f32; elems]
            })
            .collect();

        // Do not allocate unused residual buffers (kernels use in-place fused residual addition).
        let residuals = Vec::new();

        Self {
            batch_size,
            sequences,
            seq_lens,
            hiddens,
            residuals,
            d_model,
        }
    }

    /// Returns the total number of tokens across all sequences in the batch:
    /// `sum_{m=0}^{M-1} seq_len_m`.
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.seq_lens.iter().sum()
    }

    /// Returns the maximum sequence length among all sequences in the batch:
    /// `max_m seq_len_m`.
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.seq_lens.iter().copied().max().unwrap_or(0)
    }

    /// Returns `true` if the batch contains zero sequences.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batch_size == 0
    }

    /// Returns the total active RAM allocated by hidden state and residual buffers in bytes.
    pub fn total_ram_bytes(&self) -> usize {
        let hidden_floats: usize = self.hiddens.iter().map(|v| v.len()).sum();
        let residual_floats: usize = self.residuals.iter().map(|v| v.len()).sum();
        let float_bytes = (hidden_floats + residual_floats) * std::mem::size_of::<f32>();
        let overhead = self.batch_size * (std::mem::size_of::<Vec<f32>>() + std::mem::size_of::<Vec<u32>>());
        float_bytes + overhead
    }

    /// Returns an immutable reference to the full hidden state buffer of sequence `seq_idx`.
    #[inline]
    pub fn sequence_hidden(&self, seq_idx: usize) -> Option<&[f32]> {
        self.hiddens.get(seq_idx).map(|v| v.as_slice())
    }

    /// Returns a mutable reference to the full hidden state buffer of sequence `seq_idx`.
    #[inline]
    pub fn sequence_hidden_mut(&mut self, seq_idx: usize) -> Option<&mut [f32]> {
        self.hiddens.get_mut(seq_idx).map(|v| v.as_mut_slice())
    }

    /// Returns an immutable reference to the residual accumulator buffer of sequence `seq_idx`.
    #[inline]
    pub fn sequence_residual(&self, seq_idx: usize) -> Option<&[f32]> {
        self.residuals.get(seq_idx).map(|v| v.as_slice())
    }

    /// Returns a mutable reference to the residual accumulator buffer of sequence `seq_idx`.
    #[inline]
    pub fn sequence_residual_mut(&mut self, seq_idx: usize) -> Option<&mut [f32]> {
        self.residuals.get_mut(seq_idx).map(|v| v.as_mut_slice())
    }

    /// Returns an immutable slice of length `d_model` representing the hidden state
    /// of token `token_idx` in sequence `seq_idx`.
    #[inline]
    pub fn token_hidden(&self, seq_idx: usize, token_idx: usize) -> Option<&[f32]> {
        if seq_idx < self.batch_size && token_idx < self.seq_lens[seq_idx] {
            let start = token_idx * self.d_model;
            Some(&self.hiddens[seq_idx][start..start + self.d_model])
        } else {
            None
        }
    }

    /// Returns a mutable slice of length `d_model` representing the hidden state
    /// of token `token_idx` in sequence `seq_idx`.
    #[inline]
    pub fn token_hidden_mut(&mut self, seq_idx: usize, token_idx: usize) -> Option<&mut [f32]> {
        if seq_idx < self.batch_size && token_idx < self.seq_lens[seq_idx] {
            let start = token_idx * self.d_model;
            Some(&mut self.hiddens[seq_idx][start..start + self.d_model])
        } else {
            None
        }
    }
}

// Single-Pass Branched Causal Late Chunking Plan

/// Execution plan for Single-Pass Branched Causal Late Chunking.
///
/// In standard chunking, embedding `K` overlapping document chunks requires `K` independent
/// forward passes over repeated text tokens. With Branched Causal Late Chunking:
/// 1. All `K` chunks are packed into a single sequence with virtual EOS tokens separating them:
///    `[Chunk_0, EOS_0, Chunk_1, EOS_1, ..., Chunk_{K-1}, EOS_{K-1}]`.
/// 2. The `BranchedCausal` attention mask ensures document tokens attend causally only to prior
///    document tokens (completely ignoring intermediate virtual EOS tokens), preserving unmodified
///    causal language modeling dynamics across chunk boundaries.
/// 3. Each virtual `EOS_k` attends to all document tokens from the start of the document up to the
///    end of `Chunk_k`, pooling context bidirectionally/causally across the preceding chunk window.
/// 4. At the final layer `L-1`, only the `K` virtual EOS positions are extracted and L2-normalized,
///    producing `K` context-enriched chunk embeddings in a single forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct LateChunkPlan {
    /// Packed token sequence combining all chunks and intermediate virtual EOS tokens:
    /// `[Chunk_0, EOS_0, Chunk_1, EOS_1, ..., Chunk_{K-1}, EOS_{K-1}]`.
    pub packed_tokens: Vec<u32>,
    /// Indices in `packed_tokens` corresponding to each chunk's virtual EOS token.
    pub chunk_eos_positions: Vec<usize>,
    /// Token start and end ranges `(start, end)` for the document content of each chunk.
    pub chunk_boundaries: Vec<(usize, usize)>,
    /// Total number of chunks (`K`).
    pub num_chunks: usize,
}

impl LateChunkPlan {
    /// Plans single-pass branched causal late chunking for a list of document chunk texts.
    ///
    /// Tokenizes each chunk text without an EOS token, appends the tokens to the packed sequence,
    /// registers the chunk boundary, and appends a virtual `eos_token_id`.
    pub fn plan_late_chunking(chunks: &[&str], tokenizer: &GgufTokenizer) -> Self {
        let num_chunks = chunks.len();
        let mut packed_tokens = Vec::new();
        let mut chunk_eos_positions = Vec::with_capacity(num_chunks);
        let mut chunk_boundaries = Vec::with_capacity(num_chunks);

        for &chunk in chunks {
            let start = packed_tokens.len();
            let tokens = tokenizer.encode(chunk, false);
            packed_tokens.extend(tokens);
            let end = packed_tokens.len();
            chunk_boundaries.push((start, end));

            let eos_pos = packed_tokens.len();
            packed_tokens.push(tokenizer.eos_token_id);
            chunk_eos_positions.push(eos_pos);
        }

        Self {
            packed_tokens,
            chunk_eos_positions,
            chunk_boundaries,
            num_chunks,
        }
    }

    /// Returns the `BranchedCausal` attention mask configured with the virtual EOS positions
    /// of this late chunking plan.
    #[inline]
    pub fn attention_mask(&self) -> AttentionMask {
        AttentionMask::BranchedCausal {
            chunk_eos_positions: self.chunk_eos_positions.clone(),
        }
    }

    /// Returns the total number of tokens in the packed sequence (all chunks + `K` virtual EOS tokens).
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.packed_tokens.len()
    }

    /// Returns `true` if the plan contains zero chunks.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_chunks == 0
    }

    /// Extracts and L2-normalizes chunk embeddings from final layer hidden activations.
    ///
    /// Supports both:
    /// - **Full sequence activations**: `pooled_hiddens` of length `N * d_model`
    ///   (where `N = total_tokens`), extracting vectors at each `chunk_eos_positions[k]`.
    /// - **Pre-sliced virtual EOS activations**: `pooled_hiddens` of length `K * d_model`
    ///   (where `K = num_chunks`), extracting vectors sequentially for each chunk `k`.
    ///
    /// Slices each extracted vector to Matryoshka dimension `d_mrl` and applies Euclidean L2
    /// normalization:
    /// `e_k = h_k[0..d_mrl] / ||h_k[0..d_mrl]||_2`
    pub fn extract_chunk_embeddings(&self, pooled_hiddens: &[f32], d_mrl: usize) -> Vec<Vec<f32>> {
        let k = self.num_chunks;
        if k == 0 || pooled_hiddens.is_empty() {
            return Vec::new();
        }

        let n = self.packed_tokens.len();
        let mut result = Vec::with_capacity(k);

        // Case A: Full sequence activations [N, d_model]
        if n > 0 && pooled_hiddens.len() >= n && pooled_hiddens.len().is_multiple_of(n) {
            let d_model = pooled_hiddens.len() / n;
            let d_slice = d_mrl.min(d_model);
            for &eos_pos in &self.chunk_eos_positions {
                if eos_pos < n {
                    let start = eos_pos * d_model;
                    let raw_slice = &pooled_hiddens[start..start + d_slice];
                    result.push(l2_normalize(raw_slice));
                } else {
                    result.push(vec![0.0f32; d_slice]);
                }
            }
        // Case B: Pre-sliced virtual EOS activations [K, d_model]
        } else if pooled_hiddens.len().is_multiple_of(k) {
            let d_model = pooled_hiddens.len() / k;
            let d_slice = d_mrl.min(d_model);
            for chunk_idx in 0..k {
                let start = chunk_idx * d_model;
                let raw_slice = &pooled_hiddens[start..start + d_slice];
                result.push(l2_normalize(raw_slice));
            }
        // Case C: Fallback graceful slicing
        } else {
            let d_model = pooled_hiddens.len() / k.max(1);
            let d_slice = d_mrl.min(d_model);
            for chunk_idx in 0..k {
                let start = (chunk_idx * d_model).min(pooled_hiddens.len());
                let end = (start + d_slice).min(pooled_hiddens.len());
                result.push(l2_normalize(&pooled_hiddens[start..end]));
            }
        }

        result
    }

    /// Extracts multi-resolution representations (`FP32`, `FP16`, `INT8`, `1-Bit` sign binary)
    /// for each chunk embedding using [`MultiResEmbedding`].
    pub fn extract_chunk_multi_res(&self, pooled_hiddens: &[f32], d_mrl: usize) -> Vec<MultiResEmbedding> {
        let float_vecs = self.extract_chunk_embeddings(pooled_hiddens, d_mrl);
        float_vecs
            .into_iter()
            .map(|v| MultiResEmbedding::from_normalized_slice(&v))
            .collect()
    }
}

// Total-Token DoS Budget Packer

/// One sub-batch slice produced by the `GERU_TOTAL_TOKEN_BUDGET` greedy
/// packer ([`plan_token_budget_chunks`]).
///
/// The exposed field semantics are intentionally plain indices so the engine
/// can slice its pre-tokenized `Vec<Vec<u32>>` directly:
/// `seqs[start_doc .. end_doc()]` is the fused-pass input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenBudgetChunk {
    /// Index of the first document of this sub-batch in the parent batch.
    pub start_doc: usize,
    /// Number of contiguous documents in this sub-batch (always `>= 1`).
    pub num_docs: usize,
    /// Sum of the member documents' token lengths (`= sum(L_b)` over the slice).
    pub total_tokens: usize,
    /// `true` when this sub-batch is a **single** document whose length alone
    /// exceeds the budget. Such a sub-batch must never be hard-rejected: the
    /// engine honors it with a one-shot fused pass (scratch grows to that one
    /// document instead of the whole batch) and emits a `[GERU]` note.
    pub exceeds_budget: bool,
}

impl TokenBudgetChunk {
    /// Index one past the last document of this sub-batch in the parent batch.
    #[inline]
    pub fn end_doc(&self) -> usize {
        self.start_doc + self.num_docs
    }
}

/// Greedy in-order packer for the `GERU_TOTAL_TOKEN_BUDGET` DoS cap:
/// partitions a ragged batch by document token lengths
/// into contiguous sub-batches, each satisfying `sum(L_b) <= budget`.
///
/// # Algorithm
/// Documents are consumed strictly in batch order (stable, deterministic, and
/// fairness-preserving for server queues; no length-sorted reordering that
/// would change cu_seqlens semantics per pass beyond the split points):
/// * a document with `L_b > budget` becomes its own sub-batch marked
///   [`exceeded`](TokenBudgetChunk::exceeds_budget) -- packing can never
///   satisfy it and the engine must honor it one-shot rather than reject;
/// * otherwise the packer keeps appending adjacent documents until the next
///   one would push the running total over `budget`, then closes the sub-batch.
/// * zero-length documents (`L_b = 0`)
///   are admitted at any running total (`0 <= budget - total` whenever
///   `total <= budget`): a zero-cost doc never triggers a split and can be
///   packed into the current sub-batch (or form an all-zero-cost sub-batch
///   with `total_tokens = 0`, still legal). The loop index strictly advances
///   in every iteration, so zeros -- including a run of zeros exactly at an
///   exhausted total -- CANNOT cause an infinite loop or an empty chunk (the
///   first doc of a chunk is always consumed by the `seq_lens[start] <=
///   budget` oversized check or the first greedy append). `budget == 0`
///   returns before any loop. The engine compacts `L_b = 0` docs upstream
///   (`engine::embed_batch_budgeted`), so in practice the packer receives no
///   zeros, but the public contract above is pinned by
///   `tests/test_batch_budget.rs`.
///
/// # Exactness contract (byte-identity vs the monolithic batch)
/// Splitting into sub-batches is numerics-neutral off the one cross-token
/// coupling, attention, which is strictly per-sequence in the fused ragged
/// path (`cu_seqlens`-sliced causal windows): every layer op is row-local
/// (RMS-norm / per-row QK-norm / GEMM per-token rows / per-row q8_1
/// quantization) or per-sequence-slice (RoPE, GQA attention, pooling).
/// Therefore doc `b`'s output is identical whether it runs in a sub-batch or
/// in the monolithic pass, and each FLOP counter is per-token / per-causal
/// pair additive, so stitched counters equal the monolithic counters exactly.
///
/// Only `embed_batch`'s independent-sequence path satisfies this contract;
/// `embed_late_chunks` deliberately does **NOT** use this packer (its
/// `BranchedCausal` mask lets later chunks attend earlier chunks inside one
/// packed stream -- a cross-document architectural coupling, so chunking would
/// change semantics), and the `rerank` engine path never *concatenates*
/// candidates into a shared pass input: it runs a layer-major loop whose
/// attention and GEMM rows are strictly per-candidate over each candidate's
/// private `hidden` buffer, so the shared fused-pass scratchpad grows with the
/// single largest candidate (`max_seq_len`), not with `sum(L_b)` -- unlike the
/// fused batch path, there is no per-call `total_tokens` monolith to fence
/// (the sum-sized per-candidate `hidden` heap is an inherent rerank layout
/// cost outside the fused-batch scratchpad fence; likewise `embed_with_prefix_cache`
/// serves ONE request per call -- prefix+suffix -- and belongs to the same
/// one-shot class as an oversized single document rather than a batch).
///
/// `budget == 0` disables the cap: one monolithic sub-batch is returned.
/// An empty `seq_lens` slice yields an empty chunk list.
pub fn plan_token_budget_chunks(seq_lens: &[usize], budget: usize) -> Vec<TokenBudgetChunk> {
    let mut chunks = Vec::new();
    if seq_lens.is_empty() {
        return chunks;
    }
    if budget == 0 {
        // Cap disabled (`GERU_TOTAL_TOKEN_BUDGET=0`): monolithic behavior,
        // one chunk covering every document.
        chunks.push(TokenBudgetChunk {
            start_doc: 0,
            num_docs: seq_lens.len(),
            total_tokens: seq_lens.iter().sum(),
            exceeds_budget: false,
        });
        return chunks;
    }

    let mut i = 0usize;
    while i < seq_lens.len() {
        let start = i;
        if seq_lens[i] > budget {
            // Single document larger than the budget: honor it alone
            // (progress is guaranteed -- exactly one document per chunk).
            chunks.push(TokenBudgetChunk {
                start_doc: start,
                num_docs: 1,
                total_tokens: seq_lens[i],
                exceeds_budget: true,
            });
            i += 1;
            continue;
        }
        // Greedy append while the running total stays within budget.
        // `seq_lens[start] <= budget` is established above, so at least one
        // document enters this sub-batch (each sub-batch is non-empty).
        let mut total = 0usize;
        while i < seq_lens.len() && seq_lens[i] <= budget - total {
            total += seq_lens[i];
            i += 1;
        }
        chunks.push(TokenBudgetChunk {
            start_doc: start,
            num_docs: i - start,
            total_tokens: total,
            exceeds_budget: false,
        });
    }
    chunks
}
