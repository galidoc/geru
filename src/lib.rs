// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! # GERu: High-Performance Out-of-Core GGUF v2/v3 Runtime Library
//!
//! Sub-1GB RAM streaming inference engine for unmodified GGUF foundation models.

#![deny(unsafe_op_in_unsafe_fn)]

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::excessive_precision,
    clippy::identity_op,
    clippy::needless_borrow,
    clippy::needless_lifetimes,
    clippy::unnecessary_map_or,
    clippy::manual_clamp,
    clippy::map_entry,
    clippy::derivable_impls,
    clippy::needless_bool,
    clippy::approx_constant
)]

pub mod error;
pub mod types;
pub mod quant;
pub mod kernels;
pub mod gguf;
pub mod memory;
pub mod requant;
pub mod fs_util;
pub mod budget;
pub mod warm_ahead;
pub mod tokenizer;
pub mod scratchpad;
pub mod attention;
pub mod cache;
pub mod batch;
pub mod engine;
pub mod embedding;
pub mod rerank;
pub mod c_api;
pub mod generator;
pub mod telemetry;
pub mod profiler;
pub mod geru_env;
pub mod gpu;
pub mod layer_bench;
pub mod doctor;
pub mod diagnostics;

pub use geru_format as format;
pub use error::GeruError;
pub use types::{DevicePreference, GgmlType, TensorDesc};
pub use quant::{
    f16_to_f32, f32_to_f16, bf16_to_f32, f32_to_bf16,
    BlockQ8_0, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ6K,
    dequantize_row_to_f32, vec_dot_quant_f32,
};
pub use kernels::{
    has_avx2, has_fma, has_f16c,
    vec_dot, vec_dot_f16, vec_dot_f32, vec_dot_bf16, vec_dot_q8_0, vec_dot_q4_0, vec_dot_q4_k, vec_dot_q6_k,
    vec_dot_f16_4tok, vec_dot_q8_0_4tok, vec_dot_q4_0_4tok,
    gemm_ukernel_f16_3r_4t, gemm_ukernel_bf16_3r_4t, gemm_ukernel_f32_3r_4t,
    gemm_ukernel_q8_0_3r_4t, gemm_ukernel_q4_0_3r_4t,
    gemm_ukernel_q8_0_q8_1_3r_4t, vec_dot_q8_0_q8_1_4tok,
    BlockQ8_1, quantize_row_q8_1, quantize_row_q8_1_scalar, vec_dot_q8_0_q8_1,
    CanonicalFormat,
    has_avx512f, has_avx512vl, has_avx512vnni, has_vnni,
    matmul_row_tiled, ThreadPool, global_thread_pool, DisjointOutputBuffer,
    fused_rmsnorm, fused_residual_add_rmsnorm,
    fused_rmsnorm_and_quantize_pairs_batch, fused_residual_add_rmsnorm_and_quantize_pairs_batch,
    fused_swiglu_activation, fused_swiglu_activation_in_place,
};
pub use gguf::{
    GgufModel, GgufMetadata, GgufValue,
    ModelHyperparams, LayerBlock, GlobalTensors, PoolingType,
};
pub use memory::{MemoryMappedModel, LayerWeightGuard};
pub use budget::{
    budget_mb_for_target_cpu_layers, budget_mb_for_target_gpu_layers, estimate_cpu_fixed_ram_bytes,
    plan_cpu_layer_residency, probe_free_ram, CpuResidencyPlan, LayerMassTable,
};
pub use warm_ahead::{WarmAheadHandle, DEFAULT_BUDGET_BYTES};
pub use tokenizer::{
    GgufTokenizer, TokenizerModel, PreTokenizerType,
    bytes_to_unicode, unicode_to_bytes,
    bytes_to_unicode_str, unicode_str_to_bytes,
    gpt2_pre_tokenize,
    TOKEN_EOS_QWEN, TOKEN_IM_START, TOKEN_IM_END,
};
pub use scratchpad::{VocabEmbedder, EphemeralKvScratchpad};
pub use attention::{
    RopeTable, apply_rope, AttentionMask, execute_gqa_attention,
    execute_gqa_attention_with_positions, compute_sink_debiased_weights,
    DEFAULT_ROPE_THETA,
};
pub use cache::PinnedPrefixKvCache;
pub use batch::{LayerMajorBatch, LateChunkPlan};
pub use engine::{
    EngineConfig, FlopCounter, GeruEngine, PinnedLayerNorms,
};
pub use embedding::{
    MultiResEmbedding,
    cosine_similarity_f32,
    dot_similarity_int8,
    hamming_similarity_binary,
    hamming_distance_binary,
};
pub use rerank::{
    RerankResult, RerankerScorer,
    compute_rerank_probability, evaluate_candidate_logits,
    pair_token_attributions, extract_document_attributions,
};
pub use c_api::{
    geru_version, geru_error_message, geru_compute_rerank_score,
    geru_cosine_similarity, geru_hamming_similarity, geru_hamming_distance,
    geru_dot_similarity_int8, GeruEngineHandle, geru_engine_open, geru_engine_embed,
    geru_engine_rerank, geru_engine_free,
    GERU_SUCCESS, GERU_ERR_NULL_PTR, GERU_ERR_PARSE_ERROR, GERU_ERR_ENGINE_ERROR,
    GeruErrorCode,
};
pub use generator::{
    ModelArchPreset,
    generate_canonical_gguf_v3,
    generate_canonical_gguf_v3_with_context_length,

};
pub use telemetry::{
    ProcessMemoryTracker, MemorySnapshot, get_self_memory_snapshot,
    ProcessCpuTracker, CpuSample, pin_current_thread_to_last_core, detect_cpu_brand_string,
    rdtsc, rdtsc_start, rdtsc_end, cycles_to_us, estimate_cpu_freq_ghz,
    format_cycles_with_commas, LayerCycleProfile,
};
pub use profiler::{
    AsyncProfiler, ProfilerSummary, TelemetrySample, generate_python_script,
};

