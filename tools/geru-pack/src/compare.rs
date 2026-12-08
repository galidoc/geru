// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Exhaustive `Safetensors -> standalone .geru` vs `reference .gguf`
//! Mathematical & Structural Comparison Audit (`geru-pack compare`).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use geru_format::{
    GeruContainerView, GpuTransformSpec, StorageEncoding, TensorRole, TokenizerMetadataSpec,
    HEADER_MAGIC,
};
use geru_rt::engine::{EngineConfig, GeruEngine};
use geru_rt::gguf::GgufModel;
use geru_rt::quant::{bf16_to_f32, f16_to_f32, f32_to_f16};
use geru_rt::requant::transform_row_gamma_hadamard_ex_f64;
use geru_rt::tokenizer::GgufTokenizer;
use geru_rt::types::{GgmlType, TensorDesc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
pub struct HyperparamAudit {
    pub exact_match: bool,
    pub standalone_arch: String,
    pub gguf_arch: String,
    pub layer_count: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rms_norm_eps_standalone: f32,
    pub rms_norm_eps_gguf: f32,
    pub rope_theta_standalone: f32,
    pub rope_theta_gguf: f32,
    pub context_length_standalone: usize,
    pub context_length_gguf: usize,
    pub pooling_standalone: String,
    pub pooling_gguf: String,
    pub differences: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizerAudit {
    pub exact_config_match: bool,
    pub vocab_size_standalone: usize,
    pub vocab_size_gguf: usize,
    pub token_strings_exact_matches: usize,
    pub token_strings_match_pct: f64,
    pub merges_count_standalone: usize,
    pub merges_count_gguf: usize,
    pub merges_exact_matches: usize,
    pub merges_match_pct: f64,
    pub token_types_exact_matches: usize,
    pub token_types_match_pct: f64,
    pub bos_id_standalone: Option<u32>,
    pub bos_id_gguf: Option<u32>,
    pub eos_id_standalone: Option<u32>,
    pub eos_id_gguf: Option<u32>,
    pub pad_id_standalone: Option<u32>,
    pub pad_id_gguf: Option<u32>,
    pub add_bos_standalone: bool,
    pub add_bos_gguf: bool,
    pub add_eos_standalone: bool,
    pub add_eos_gguf: bool,
    pub diverse_prompts_total: usize,
    pub diverse_prompts_exact_matches: usize,
    pub diverse_prompts_match_pct: f64,
    pub oracle_suite_found: bool,
    pub oracle_prompts_total: usize,
    pub oracle_exact_vs_gguf: usize,
    pub oracle_exact_vs_gguf_pct: f64,
    pub oracle_exact_vs_hf: usize,
    pub oracle_exact_vs_hf_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenEmbdAudit {
    pub standalone_encoding: String,
    pub gguf_type: String,
    pub vocab_rows: usize,
    pub hidden_dim: usize,
    pub total_elements: u64,
    pub exact_f32_equal_elements: u64,
    pub exact_f32_equal_pct: f64,
    pub fp16_subnormal_range_elems: u64,
    pub fp16_underflow_to_zero_elems: u64,
    pub normal_range_max_abs_diff: f64,
    pub subnormal_range_max_abs_diff: f64,
    pub overall_max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub non_zero_rows: usize,
    pub mean_row_cosine: f64,
    pub min_row_cosine: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Norms1dAudit {
    pub tensor_count: usize,
    pub total_elements: u64,
    pub exact_f32_equal_tensors: usize,
    pub max_abs_diff: f64,
    pub mean_cosine: f64,
    pub min_cosine: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GemmFamilySummary {
    pub family: String,
    pub matrix_count: usize,
    pub total_elements: u64,
    pub exact_u8_byte_matches: u64,
    pub exact_u8_byte_match_pct: f64,
    pub within_1_lsb_elements: u64,
    pub within_1_lsb_pct: f64,
    pub within_2_lsb_elements: u64,
    pub within_2_lsb_pct: f64,
    pub max_abs_dq: i32,
    pub scale_count: u64,
    pub exact_scale_matches: u64,
    pub exact_scale_match_pct: f64,
    pub mean_rel_scale_diff: f64,
    pub max_rel_scale_diff: f64,
    pub dequant_cosine_mean: f64,
    pub dequant_cosine_p05: f64,
    pub dequant_cosine_min: f64,
    pub min_cosine_tensor: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GemmQuantAudit {
    pub companion_provenance: String,
    pub overall: GemmFamilySummary,
    pub rowq8_tetrad_u8_f32: GemmFamilySummary,
    pub blockq8_tetrad_u8_f16: GemmFamilySummary,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptEmbeddingDiff {
    pub label: String,
    pub token_len: usize,
    pub tokens_identical: bool,
    pub cosine_similarity: f64,
    pub l2_distance: f64,
    pub linf_max_abs_diff: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EndToEndEmbeddingAudit {
    pub prompt_count: usize,
    pub all_tokens_identical: bool,
    pub cosine_mean: f64,
    pub cosine_p05: f64,
    pub cosine_min: f64,
    pub l2_distance_mean: f64,
    pub l2_distance_max: f64,
    pub linf_max_abs_diff: f64,
    pub standalone_open_ms: f64,
    pub gguf_open_ms: f64,
    pub per_prompt: Vec<PromptEmbeddingDiff>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompareAuditReport {
    pub standalone_path: String,
    pub standalone_bytes: u64,
    pub standalone_layers_region_bytes: u64,
    pub reference_gguf_path: String,
    pub reference_gguf_bytes: u64,
    pub elapsed_secs: f64,
    pub hyperparams: HyperparamAudit,
    pub tokenizer: TokenizerAudit,
    pub token_embd: TokenEmbdAudit,
    pub norms_1d: Norms1dAudit,
    pub gemm_matrices: GemmQuantAudit,
    pub end_to_end_embeddings: EndToEndEmbeddingAudit,
}

#[derive(Deserialize)]
struct MinimalOracleSuite {
    texts: Vec<String>,
    hf_token_ids: Vec<Vec<u32>>,
}

#[derive(Clone)]
struct PerMatrixStat {
    name: String,
    encoding: StorageEncoding,
    elems: u64,
    exact_u8: u64,
    within_1: u64,
    within_2: u64,
    max_dq: i32,
    scale_count: u64,
    exact_scales: u64,
    rel_scale_sum: f64,
    max_rel_scale: f64,
    dequant_cosine: f64,
}

const MAX_COMPARE_THREADS: usize = 256;

/// Runs the full 6-stage `Safetensors -> standalone .geru` vs `reference .gguf` comparison audit.
pub fn compare_standalone_vs_gguf(
    standalone_path: &Path,
    gguf_path: &Path,
    json_out: Option<&Path>,
    num_threads: usize,
) -> Result<CompareAuditReport, String> {
    let t0 = Instant::now();
    let threads = num_threads.clamp(1, MAX_COMPARE_THREADS);

    // 1. Open and validate standalone `.geru`
    let st_file = geru_rt::fs_util::exclusive_read_open(standalone_path)
        .map_err(|e| format!("failed opening standalone '{}': {}", standalone_path.display(), e))?;
    // SAFETY: read-only mapping over exclusively read-locked `.geru` handle.
    let st_mmap = unsafe {
        memmap2::MmapOptions::new()
            .map(&st_file)
            .map_err(|e| format!("mmap failed on '{}': {}", standalone_path.display(), e))?
    };
    if st_mmap.len() < 8 || st_mmap[0..8] != HEADER_MAGIC {
        return Err(format!(
            "'{}' is not a standalone .geru container",
            standalone_path.display()
        ));
    }
    let st_view = GeruContainerView::parse_and_validate(&st_mmap[..])
        .map_err(|e| format!("standalone .geru validation failed: {}", e))?;
    st_view
        .verify_full_integrity()
        .map_err(|e| format!("standalone .geru integrity verification failed: {}", e))?;
    let st_model = GgufModel::from_geru_view_with_options(&st_view, false)
        .map_err(|e| format!("GgufModel::from_geru_view failed: {}", e))?;
    let st_tok_spec = TokenizerMetadataSpec::from_kv_map(st_view.kv())
        .map_err(|e| format!("TokenizerMetadataSpec::from_kv_map failed: {}", e))?;
    let st_tokenizer = GgufTokenizer::from_geru_metadata(&st_tok_spec, &st_model.hyperparams.architecture)
        .map_err(|e| format!("standalone tokenizer init failed: {}", e))?;

    // 2. Open reference `.gguf` and build in-RAM requant view for weight audit
    let gg_file = geru_rt::fs_util::exclusive_read_open(gguf_path)
        .map_err(|e| format!("failed opening reference GGUF '{}': {}", gguf_path.display(), e))?;
    let gg_bytes_len = gg_file
        .metadata()
        .map_err(|e| format!("stat failed on '{}': {}", gguf_path.display(), e))?
        .len();
    // SAFETY: read-only mapping over exclusively read-locked `.gguf` handle.
    let gg_mmap = unsafe {
        memmap2::MmapOptions::new()
            .map(&gg_file)
            .map_err(|e| format!("mmap failed on '{}': {}", gguf_path.display(), e))?
    };
    let gg_raw_model = GgufModel::parse(Cursor::new(&gg_mmap[..]))
        .map_err(|e| format!("GGUF parse failed on '{}': {}", gguf_path.display(), e))?;
    let gg_tokenizer = GgufTokenizer::from_metadata(&gg_raw_model.metadata)
        .map_err(|e| format!("GGUF tokenizer init failed: {}", e))?;

    let mut gg_requant_model = gg_raw_model.clone();
    let gg_cache = geru_rt::requant::plan_and_build_requant_force(
        &mut gg_requant_model,
        &gg_mmap[..],
        threads,
    )
    .map_err(|e| format!("reference GGUF requant build failed: {}", e))?;

    // Stage 1: Hyperparameters & pooling audit
    let hyperparams = audit_hyperparams(&st_model, &gg_raw_model);

    // Stage 2: Tokenizer exact match audit (including all 442 Golden Oracle texts when available)
    let tokenizer = audit_tokenizers(
        &st_tok_spec,
        &st_tokenizer,
        &gg_raw_model,
        &gg_tokenizer,
        gguf_path,
    );

    // Stage 3: `token_embd.weight` BF16 vs FP16 audit
    let token_embd = audit_token_embd(&st_view, &st_mmap[..], &gg_raw_model, &gg_mmap[..], threads)?;

    // Stage 4: 1D RMSNorm weights audit
    let norms_1d = audit_1d_norms(&st_view, &st_mmap[..], &gg_raw_model, &gg_mmap[..])?;

    // Stage 5: All quantized layer GEMM matrices audit
    let gemm_matrices = audit_gemm_matrices(
        &st_view,
        &st_mmap[..],
        &gg_raw_model,
        &gg_mmap[..],
        gg_cache.as_ref(),
        threads,
    )?;

    // Drop mmaps before opening full GeruEngine instances for Stage 6 so peak RAM stays minimal
    let st_total_bytes = st_view.header().total_file_byte_len;
    let st_layers_bytes = st_view.header().layers_region_byte_len;
    drop(gg_cache);
    drop(gg_mmap);
    drop(gg_file);
    drop(st_mmap);
    drop(st_file);

    // Stage 6: End-to-End `GeruEngine` embedding cosine similarity audit
    let end_to_end_embeddings =
        audit_end_to_end_embeddings(standalone_path, gguf_path, threads)?;

    let report = CompareAuditReport {
        standalone_path: geru_rt::fs_util::display_repo_relative(standalone_path),
        standalone_bytes: st_total_bytes,
        standalone_layers_region_bytes: st_layers_bytes,
        reference_gguf_path: geru_rt::fs_util::display_repo_relative(gguf_path),
        reference_gguf_bytes: gg_bytes_len,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        hyperparams,
        tokenizer,
        token_embd,
        norms_1d,
        gemm_matrices,
        end_to_end_embeddings,
    };

    if let Some(out_p) = json_out {
        geru_format::reject_if_symlink(out_p)
            .map_err(|e| format!("[GERU-SECURITY] {}", e))?;
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                geru_format::create_dir_all_checked(parent).map_err(|e| {
                    format!(
                        "failed creating parent dir for '{}': {}",
                        geru_format::sanitize_for_terminal(&out_p.to_string_lossy()),
                        e
                    )
                })?;
            }
        }
        let json_str = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("JSON serialization failed: {}", e))?;
        let (tmp_path, mut tmp_file) = geru_format::create_unique_tmp_file(out_p)
            .map_err(|e| format!("failed staging JSON report '{}': {}", out_p.display(), e))?;
        use std::io::Write as _;
        if let Err(e) = tmp_file.write_all(json_str.as_bytes()).and_then(|_| tmp_file.sync_all()) {
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("failed writing JSON report '{}': {}", out_p.display(), e));
        }
        drop(tmp_file);
        geru_format::commit_tmp_atomic(&tmp_path, out_p)
            .map_err(|e| format!("failed committing JSON report '{}': {}", out_p.display(), e))?;
    }

    Ok(report)
}

fn audit_hyperparams(st: &GgufModel, gg: &GgufModel) -> HyperparamAudit {
    let a = &st.hyperparams;
    let b = &gg.hyperparams;
    let mut diffs = Vec::new();

    if a.architecture != b.architecture {
        diffs.push(format!("architecture: '{}' vs '{}'", a.architecture, b.architecture));
    }
    if a.block_count != b.block_count {
        diffs.push(format!("block_count: {} vs {}", a.block_count, b.block_count));
    }
    if a.embedding_length != b.embedding_length {
        diffs.push(format!(
            "embedding_length: {} vs {}",
            a.embedding_length, b.embedding_length
        ));
    }
    if a.feed_forward_length != b.feed_forward_length {
        diffs.push(format!(
            "feed_forward_length: {} vs {}",
            a.feed_forward_length, b.feed_forward_length
        ));
    }
    if a.head_count != b.head_count {
        diffs.push(format!("head_count: {} vs {}", a.head_count, b.head_count));
    }
    if a.head_count_kv != b.head_count_kv {
        diffs.push(format!(
            "head_count_kv: {} vs {}",
            a.head_count_kv, b.head_count_kv
        ));
    }
    if a.head_dim != b.head_dim {
        diffs.push(format!("head_dim: {} vs {}", a.head_dim, b.head_dim));
    }
    if (a.rms_norm_eps - b.rms_norm_eps).abs() > 1e-12 {
        diffs.push(format!(
            "rms_norm_eps: {} vs {}",
            a.rms_norm_eps, b.rms_norm_eps
        ));
    }
    if (a.rope_freq_base - b.rope_freq_base).abs() > 1e-3 {
        diffs.push(format!(
            "rope_freq_base: {} vs {}",
            a.rope_freq_base, b.rope_freq_base
        ));
    }
    if a.pooling_type != b.pooling_type {
        diffs.push(format!(
            "pooling_type: {:?} vs {:?}",
            a.pooling_type, b.pooling_type
        ));
    }
    if a.rope_neox != b.rope_neox {
        diffs.push(format!("rope_neox: {} vs {}", a.rope_neox, b.rope_neox));
    }
    if a.norm_plus_one != b.norm_plus_one {
        diffs.push(format!(
            "norm_plus_one: {} vs {}",
            a.norm_plus_one, b.norm_plus_one
        ));
    }

    HyperparamAudit {
        exact_match: diffs.is_empty(),
        standalone_arch: a.architecture.clone(),
        gguf_arch: b.architecture.clone(),
        layer_count: a.block_count,
        hidden_size: a.embedding_length,
        ffn_size: a.feed_forward_length,
        head_count: a.head_count,
        head_count_kv: a.head_count_kv,
        head_dim: a.head_dim,
        rms_norm_eps_standalone: a.rms_norm_eps,
        rms_norm_eps_gguf: b.rms_norm_eps,
        rope_theta_standalone: a.rope_freq_base,
        rope_theta_gguf: b.rope_freq_base,
        context_length_standalone: a.context_length,
        context_length_gguf: b.context_length,
        pooling_standalone: format!("{:?}", a.pooling_type),
        pooling_gguf: format!("{:?}", b.pooling_type),
        differences: diffs,
    }
}

fn audit_tokenizers(
    st_spec: &TokenizerMetadataSpec,
    st_tok: &GgufTokenizer,
    gg_model: &GgufModel,
    gg_tok: &GgufTokenizer,
    gguf_path: &Path,
) -> TokenizerAudit {
    let v_st = st_tok.id_to_token.len();
    let v_gg = gg_tok.id_to_token.len();
    let min_v = v_st.min(v_gg);
    let max_v = v_st.max(v_gg).max(1);

    let mut tok_matches = 0usize;
    for i in 0..min_v {
        if st_tok.id_to_token[i] == gg_tok.id_to_token[i] {
            tok_matches += 1;
        }
    }

    let gg_merges = gg_model
        .metadata
        .get_string_array("tokenizer.ggml.merges")
        .unwrap_or_default();
    let m_st = st_spec.merges.len();
    let m_gg = gg_merges.len();
    let min_m = m_st.min(m_gg);
    let max_m = m_st.max(m_gg).max(1);
    let mut merge_matches = 0usize;
    for i in 0..min_m {
        if st_spec.merges[i] == gg_merges[i] {
            merge_matches += 1;
        }
    }

    let gg_token_types: Vec<i32> = gg_model
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| x.as_u32().map(|u| u as i32).unwrap_or(1))
                .collect()
        })
        .unwrap_or_else(|| vec![1; v_gg]);
    let mut type_matches = 0usize;
    let min_t = st_spec.token_types.len().min(gg_token_types.len());
    for i in 0..min_t {
        if st_spec.token_types[i] == gg_token_types[i] {
            type_matches += 1;
        }
    }

    let diverse = diverse_audit_prompts();
    let mut div_exact = 0usize;
    for (_, text) in &diverse {
        if st_tok.encode(text, true) == gg_tok.encode(text, true) {
            div_exact += 1;
        }
    }

    // Auto-discover Golden Oracle `suite_spec.json` (`442` texts) if present
    let mut oracle_found = false;
    let mut oracle_total = 0usize;
    let mut oracle_vs_gg = 0usize;
    let mut oracle_vs_hf = 0usize;

    if let Some(suite_path) =
        discover_oracle_suite_spec(gguf_path, gg_model.hyperparams.embedding_length, gg_model.hyperparams.block_count, v_gg)
    {
        if let Ok(raw) = crate::safetensors::read_guarded_file_bytes(
            &suite_path,
            crate::safetensors::MAX_JSON_CONFIG_BYTES,
        ) {
            if let Ok(suite) = serde_json::from_slice::<MinimalOracleSuite>(&raw) {
                oracle_found = true;
                oracle_total = suite.texts.len();
                for (idx, txt) in suite.texts.iter().enumerate() {
                    let ids_st = st_tok.encode(txt, true);
                    let ids_gg = gg_tok.encode(txt, true);
                    if ids_st == ids_gg {
                        oracle_vs_gg += 1;
                    }
                    if idx < suite.hf_token_ids.len() && ids_st == suite.hf_token_ids[idx] {
                        oracle_vs_hf += 1;
                    }
                }
            }
        }
    }

    let exact_config_match = v_st == v_gg
        && tok_matches == v_gg
        && m_st == m_gg
        && merge_matches == m_gg
        && st_tok.eos_token_id == gg_tok.eos_token_id
        && st_tok.add_bos_token == gg_tok.add_bos_token
        && st_tok.add_eos_token == gg_tok.add_eos_token
        && div_exact == diverse.len()
        && (!oracle_found || (oracle_vs_gg == oracle_total && oracle_vs_hf == oracle_total));

    TokenizerAudit {
        exact_config_match,
        vocab_size_standalone: v_st,
        vocab_size_gguf: v_gg,
        token_strings_exact_matches: tok_matches,
        token_strings_match_pct: (tok_matches as f64) * 100.0 / (max_v as f64),
        merges_count_standalone: m_st,
        merges_count_gguf: m_gg,
        merges_exact_matches: merge_matches,
        merges_match_pct: if m_st == 0 && m_gg == 0 {
            100.0
        } else {
            (merge_matches as f64) * 100.0 / (max_m as f64)
        },
        token_types_exact_matches: type_matches,
        token_types_match_pct: (type_matches as f64) * 100.0 / (max_v as f64),
        bos_id_standalone: st_tok.bos_token_id,
        bos_id_gguf: gg_tok.bos_token_id,
        eos_id_standalone: Some(st_tok.eos_token_id),
        eos_id_gguf: Some(gg_tok.eos_token_id),
        pad_id_standalone: st_tok.pad_token_id,
        pad_id_gguf: gg_tok.pad_token_id,
        add_bos_standalone: st_tok.add_bos_token,
        add_bos_gguf: gg_tok.add_bos_token,
        add_eos_standalone: st_tok.add_eos_token,
        add_eos_gguf: gg_tok.add_eos_token,
        diverse_prompts_total: diverse.len(),
        diverse_prompts_exact_matches: div_exact,
        diverse_prompts_match_pct: (div_exact as f64) * 100.0 / (diverse.len().max(1) as f64),
        oracle_suite_found: oracle_found,
        oracle_prompts_total: oracle_total,
        oracle_exact_vs_gguf: oracle_vs_gg,
        oracle_exact_vs_gguf_pct: if oracle_total > 0 {
            (oracle_vs_gg as f64) * 100.0 / (oracle_total as f64)
        } else {
            100.0
        },
        oracle_exact_vs_hf: oracle_vs_hf,
        oracle_exact_vs_hf_pct: if oracle_total > 0 {
            (oracle_vs_hf as f64) * 100.0 / (oracle_total as f64)
        } else {
            100.0
        },
    }
}

fn discover_oracle_suite_spec(
    _gguf_path: &Path,
    hidden_dim: usize,
    block_count: usize,
    vocab_size: usize,
) -> Option<PathBuf> {
    let model_dir_name = match (hidden_dim, block_count, vocab_size) {
        (1024, 28, v) if v >= 150_000 => "harrier",
        (2560, 36, v) if v >= 150_000 => "qwen3_4b",
        (4096, 36, v) if v >= 150_000 => "qwen3_8b",
        _ => return None,
    };
    let mut candidates = vec![geru_rt::fs_util::resolve_oracle_dir()
        .join(model_dir_name)
        .join("suite_spec.json")];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(
            cwd.join("benchmarks")
                .join(".cache")
                .join("oracle")
                .join(model_dir_name)
                .join("suite_spec.json"),
        );
    }
    candidates.into_iter().find(|p| p.exists())
}

fn audit_token_embd(
    st_view: &GeruContainerView,
    st_bytes: &[u8],
    gg_model: &GgufModel,
    gg_bytes: &[u8],
    num_threads: usize,
) -> Result<TokenEmbdAudit, String> {
    let st_entry = st_view
        .tensor("token_embd.weight")
        .ok_or_else(|| "standalone .geru missing token_embd.weight".to_string())?;
    let gg_desc = gg_model
        .global_tensors
        .token_embd
        .as_ref()
        .ok_or_else(|| "reference GGUF missing token_embd.weight".to_string())?;

    if st_entry.active_dims().len() != 2 {
        return Err(format!(
            "expected 2D standalone token_embd, got {:?}",
            st_entry.active_dims()
        ));
    }
    let hidden_dim = usize::try_from(st_entry.dims[0])
        .map_err(|_| "token_embd hidden_dim overflows usize".to_string())?;
    let vocab_rows = usize::try_from(st_entry.dims[1])
        .map_err(|_| "token_embd vocab_rows overflows usize".to_string())?;
    if gg_desc.dims.len() != 2
        || gg_desc.dims[0] != hidden_dim as u64
        || gg_desc.dims[1] != vocab_rows as u64
    {
        return Err(format!(
            "token_embd shape mismatch: standalone [{}, {}] vs GGUF {:?}",
            hidden_dim, vocab_rows, gg_desc.dims
        ));
    }

    let st_slice = st_view
        .tensor_bytes(st_entry)
        .map_err(|e| format!("standalone token_embd slice error: {}", e))?;
    let _ = st_bytes;
    let gg_start = usize::try_from(gg_desc.abs_file_offset)
        .map_err(|_| "GGUF token_embd offset overflows usize".to_string())?;
    let gg_len = usize::try_from(gg_desc.byte_len)
        .map_err(|_| "GGUF token_embd byte_len overflows usize".to_string())?;
    let gg_end = gg_start
        .checked_add(gg_len)
        .ok_or_else(|| "GGUF token_embd end offset overflow".to_string())?;
    let gg_slice = gg_bytes
        .get(gg_start..gg_end)
        .ok_or_else(|| "GGUF token_embd slice out of bounds".to_string())?;

    let st_enc = st_entry.encoding;
    let gg_ty = gg_desc.ggml_type;

    #[derive(Default)]
    struct ChunkAcc {
        exact_eq: u64,
        fp16_subnormal: u64,
        fp16_underflow_zero: u64,
        normal_max_diff: f64,
        subnormal_max_diff: f64,
        overall_max_diff: f64,
        abs_diff_sum: f64,
        non_zero_rows: usize,
        row_cos_sum: f64,
        row_cos_min: f64,
    }

    let workers = num_threads.clamp(1, vocab_rows.max(1));
    let rows_per_worker = vocab_rows.div_ceil(workers);
    let fp16_normal_min: f64 = 6.103_515_625e-5; // 2^-14

    let chunk_results: Vec<ChunkAcc> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let r0 = w * rows_per_worker;
            let r1 = (r0 + rows_per_worker).min(vocab_rows);
            if r0 >= r1 {
                break;
            }
            handles.push(s.spawn(move || {
                let mut acc = ChunkAcc {
                    row_cos_min: 1.0,
                    ..Default::default()
                };
                for r in r0..r1 {
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for c in 0..hidden_dim {
                        let idx = r * hidden_dim + c;
                        let va = decode_elem_f32_storage(st_slice, st_enc, idx) as f64;
                        let vb = decode_elem_f32_gguf(gg_slice, gg_ty, idx) as f64;
                        if va.to_bits() == vb.to_bits() || (va == 0.0 && vb == 0.0) {
                            acc.exact_eq += 1;
                        }
                        let diff = (va - vb).abs();
                        acc.abs_diff_sum += diff;
                        if diff > acc.overall_max_diff {
                            acc.overall_max_diff = diff;
                        }
                        let abs_a = va.abs();
                        if abs_a > 0.0 && abs_a < fp16_normal_min {
                            acc.fp16_subnormal += 1;
                            if vb == 0.0 {
                                acc.fp16_underflow_zero += 1;
                            }
                            if diff > acc.subnormal_max_diff {
                                acc.subnormal_max_diff = diff;
                            }
                        } else if diff > acc.normal_max_diff {
                            acc.normal_max_diff = diff;
                        }
                        dot += va * vb;
                        na += va * va;
                        nb += vb * vb;
                    }
                    if na > 0.0 && nb > 0.0 {
                        let cos = (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0);
                        acc.non_zero_rows += 1;
                        acc.row_cos_sum += cos;
                        if cos < acc.row_cos_min {
                            acc.row_cos_min = cos;
                        }
                    }
                }
                acc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_elements = (vocab_rows as u64) * (hidden_dim as u64);
    let mut exact_eq = 0u64;
    let mut subnormal = 0u64;
    let mut underflow_zero = 0u64;
    let mut normal_max = 0.0f64;
    let mut sub_max = 0.0f64;
    let mut overall_max = 0.0f64;
    let mut diff_sum = 0.0f64;
    let mut nz_rows = 0usize;
    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;

    for c in chunk_results {
        exact_eq += c.exact_eq;
        subnormal += c.fp16_subnormal;
        underflow_zero += c.fp16_underflow_zero;
        normal_max = normal_max.max(c.normal_max_diff);
        sub_max = sub_max.max(c.subnormal_max_diff);
        overall_max = overall_max.max(c.overall_max_diff);
        diff_sum += c.abs_diff_sum;
        nz_rows += c.non_zero_rows;
        cos_sum += c.row_cos_sum;
        if c.non_zero_rows > 0 {
            cos_min = cos_min.min(c.row_cos_min);
        }
    }

    Ok(TokenEmbdAudit {
        standalone_encoding: format!("{:?}", st_enc),
        gguf_type: format!("{:?}", gg_ty),
        vocab_rows,
        hidden_dim,
        total_elements,
        exact_f32_equal_elements: exact_eq,
        exact_f32_equal_pct: (exact_eq as f64) * 100.0 / (total_elements.max(1) as f64),
        fp16_subnormal_range_elems: subnormal,
        fp16_underflow_to_zero_elems: underflow_zero,
        normal_range_max_abs_diff: normal_max,
        subnormal_range_max_abs_diff: sub_max,
        overall_max_abs_diff: overall_max,
        mean_abs_diff: diff_sum / (total_elements.max(1) as f64),
        non_zero_rows: nz_rows,
        mean_row_cosine: if nz_rows > 0 {
            cos_sum / (nz_rows as f64)
        } else {
            1.0
        },
        min_row_cosine: cos_min,
    })
}

fn audit_1d_norms(
    st_view: &GeruContainerView,
    _st_bytes: &[u8],
    gg_model: &GgufModel,
    gg_bytes: &[u8],
) -> Result<Norms1dAudit, String> {
    let mut pairs: Vec<(String, &TensorDesc)> = Vec::new();
    if let Some(ref d) = gg_model.global_tensors.output_norm {
        pairs.push(("output_norm.weight".into(), d));
    }
    for layer in &gg_model.layers {
        let i = layer.layer_idx;
        for (opt, suffix) in [
            (&layer.attn_norm, "attn_norm.weight"),
            (&layer.attn_q_norm, "attn_q_norm.weight"),
            (&layer.attn_k_norm, "attn_k_norm.weight"),
            (&layer.attn_post_norm, "post_attention_norm.weight"),
            (&layer.ffn_norm, "ffn_norm.weight"),
            (&layer.ffn_post_norm, "post_ffw_norm.weight"),
        ] {
            if let Some(ref d) = opt {
                pairs.push((format!("blk.{}.{}", i, suffix), d));
            }
        }
    }

    let mut total_elements = 0u64;
    let mut exact_tensors = 0usize;
    let mut max_abs_diff = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;

    for (canon_name, gg_desc) in &pairs {
        let st_entry = st_view
            .tensor(canon_name)
            .ok_or_else(|| format!("standalone .geru missing 1D norm '{}'", canon_name))?;
        let st_slice = st_view
            .tensor_bytes(st_entry)
            .map_err(|e| format!("slice error on '{}': {}", canon_name, e))?;
        if st_entry.active_dims().len() != 1
            || gg_desc.dims.len() != 1
            || st_entry.dims[0] != gg_desc.dims[0]
        {
            return Err(format!(
                "1D norm shape mismatch on '{}': standalone {:?} vs GGUF {:?}",
                canon_name,
                st_entry.active_dims(),
                gg_desc.dims
            ));
        }
        let n = usize::try_from(st_entry.dims[0])
            .map_err(|_| format!("1D norm '{}' length overflows usize", canon_name))?;
        let st_elem_bytes = match st_entry.encoding {
            StorageEncoding::F32 => 4usize,
            StorageEncoding::F16 | StorageEncoding::BF16 => 2usize,
            other => {
                return Err(format!(
                    "unsupported 1D norm encoding {:?} on '{}'",
                    other, canon_name
                ));
            }
        };
        let gg_elem_bytes = match gg_desc.ggml_type {
            GgmlType::F32 => 4usize,
            GgmlType::F16 | GgmlType::BF16 => 2usize,
            other => {
                return Err(format!(
                    "unsupported GGUF 1D norm type {:?} on '{}'",
                    other, canon_name
                ));
            }
        };
        let expected_st_bytes = n
            .checked_mul(st_elem_bytes)
            .ok_or_else(|| format!("1D norm '{}' byte size overflow", canon_name))?;
        if st_slice.len() < expected_st_bytes {
            return Err(format!(
                "standalone 1D norm '{}' byte length {} < expected {}",
                canon_name,
                st_slice.len(),
                expected_st_bytes
            ));
        }
        let gg_start = usize::try_from(gg_desc.abs_file_offset)
            .map_err(|_| format!("GGUF 1D norm '{}' offset overflows usize", canon_name))?;
        let gg_len = usize::try_from(gg_desc.byte_len)
            .map_err(|_| format!("GGUF 1D norm '{}' length overflows usize", canon_name))?;
        let gg_end = gg_start
            .checked_add(gg_len)
            .ok_or_else(|| format!("GGUF 1D norm '{}' end offset overflow", canon_name))?;
        let gg_slice = gg_bytes
            .get(gg_start..gg_end)
            .ok_or_else(|| format!("GGUF 1D norm '{}' out of bounds", canon_name))?;
        let expected_gg_bytes = n
            .checked_mul(gg_elem_bytes)
            .ok_or_else(|| format!("GGUF 1D norm '{}' byte size overflow", canon_name))?;
        if gg_slice.len() < expected_gg_bytes {
            return Err(format!(
                "GGUF 1D norm '{}' byte length {} < expected {}",
                canon_name,
                gg_slice.len(),
                expected_gg_bytes
            ));
        }
        total_elements += n as u64;
        let mut all_eq = true;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;

        for idx in 0..n {
            let va = decode_elem_f32_storage(st_slice, st_entry.encoding, idx) as f64;
            let vb = decode_elem_f32_gguf(gg_slice, gg_desc.ggml_type, idx) as f64;
            if va.to_bits() != vb.to_bits() && !(va == 0.0 && vb == 0.0) {
                all_eq = false;
            }
            let d = (va - vb).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        if all_eq {
            exact_tensors += 1;
        }
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        cos_sum += cos;
        cos_min = cos_min.min(cos);
    }

    Ok(Norms1dAudit {
        tensor_count: pairs.len(),
        total_elements,
        exact_f32_equal_tensors: exact_tensors,
        max_abs_diff,
        mean_cosine: if !pairs.is_empty() {
            cos_sum / (pairs.len() as f64)
        } else {
            1.0
        },
        min_cosine: cos_min,
    })
}

enum GemmRefJob<'a> {
    Packed(&'a [u8]),
    NativeQ8_0(&'a [u8]),
    Transformed {
        gg_slice: &'a [u8],
        gg_ty: GgmlType,
        gamma: Option<Vec<f32>>,
        hadamard_128: bool,
        hadamard_2pass: bool,
    },
}

fn decode_st_norm_f32(
    st_view: &GeruContainerView,
    canon_name: &str,
    norm_plus_one: bool,
) -> Result<Option<Vec<f32>>, String> {
    let Some(entry) = st_view.tensor(canon_name) else {
        return Ok(None);
    };
    let bytes = st_view
        .tensor_bytes(entry)
        .map_err(|e| format!("failed reading norm '{}': {}", canon_name, e))?;
    let mut out = match entry.encoding {
        StorageEncoding::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<f32>>(),
        StorageEncoding::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect::<Vec<f32>>(),
        StorageEncoding::BF16 => bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect::<Vec<f32>>(),
        other => {
            return Err(format!(
                "unsupported 1D norm encoding {:?} on '{}'",
                other, canon_name
            ));
        }
    };
    if norm_plus_one {
        for v in &mut out {
            *v += 1.0;
        }
    }
    Ok(Some(out))
}

fn expected_standalone_gemm_payload_len(
    encoding: StorageEncoding,
    in_dim: usize,
    raw_out_dim: usize,
    canon_name: &str,
) -> Result<usize, String> {
    if in_dim == 0 || in_dim % 32 != 0 {
        return Err(format!(
            "standalone GEMM '{}' has in_dim={} not divisible by 32",
            canon_name, in_dim
        ));
    }
    let n_blocks = in_dim / 32;
    let panel_len = raw_out_dim
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(|| format!("panel length overflow on '{}'", canon_name))?;
    match encoding {
        StorageEncoding::Rowq8TetradU8F32 => {
            if raw_out_dim == 0 || raw_out_dim % 4 != 0 {
                return Err(format!(
                    "standalone Rowq8 tensor '{}' has out_dim={} not divisible by 4",
                    canon_name, raw_out_dim
                ));
            }
            let scales = raw_out_dim
                .checked_mul(4)
                .ok_or_else(|| format!("Rowq8 scale length overflow on '{}'", canon_name))?;
            panel_len
                .checked_add(scales)
                .ok_or_else(|| format!("Rowq8 total length overflow on '{}'", canon_name))
        }
        StorageEncoding::Blockq8TetradU8F16 => {
            if raw_out_dim == 0 || raw_out_dim % 4 != 0 {
                return Err(format!(
                    "standalone Blockq8 tensor '{}' has out_dim={} not divisible by 4",
                    canon_name, raw_out_dim
                ));
            }
            let scales = raw_out_dim
                .checked_mul(n_blocks)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("Blockq8 scale length overflow on '{}'", canon_name))?;
            panel_len
                .checked_add(scales)
                .ok_or_else(|| format!("Blockq8 total length overflow on '{}'", canon_name))
        }
        StorageEncoding::GpuTcI8Row
        | StorageEncoding::UnifiedI8Row
        | StorageEncoding::UnifiedI8RowG128Aux => {
            if raw_out_dim == 0 || raw_out_dim % 16 != 0 {
                return Err(format!(
                    "standalone {:?} tensor '{}' has out_dim={} not divisible by 16",
                    encoding, canon_name, raw_out_dim
                ));
            }
            let row_tiles = raw_out_dim / 16;
            let tile_bytes = in_dim
                .checked_mul(16)
                .and_then(|v| v.checked_add(64))
                .ok_or_else(|| format!("tile byte size overflow on '{}'", canon_name))?;
            row_tiles
                .checked_mul(tile_bytes)
                .ok_or_else(|| format!("payload byte size overflow on '{}'", canon_name))
        }
        StorageEncoding::GpuTcI8Group128 => {
            if raw_out_dim == 0 || raw_out_dim % 16 != 0 || in_dim % 128 != 0 {
                return Err(format!(
                    "standalone GpuTcI8Group128 tensor '{}' has invalid shape [{}, {}]",
                    canon_name, in_dim, raw_out_dim
                ));
            }
            let row_tiles = raw_out_dim / 16;
            let col_groups = in_dim / 128;
            row_tiles
                .checked_mul(col_groups)
                .and_then(|v| v.checked_mul(2080))
                .ok_or_else(|| format!("Group128 payload overflow on '{}'", canon_name))
        }
        StorageEncoding::Q8_0 => raw_out_dim
            .checked_mul(n_blocks)
            .and_then(|v| v.checked_mul(34))
            .ok_or_else(|| format!("Q8_0 payload overflow on '{}'", canon_name)),
        other => Err(format!(
            "unsupported standalone GEMM encoding {:?} on '{}'",
            other, canon_name
        )),
    }
}

fn audit_gemm_matrices(
    st_view: &GeruContainerView,
    _st_bytes: &[u8],
    gg_raw_model: &GgufModel,
    gg_bytes: &[u8],
    gg_cache: Option<&geru_rt::requant::RequantCache>,
    num_threads: usize,
) -> Result<GemmQuantAudit, String> {
    let gpu_transform = GpuTransformSpec::from_kv_map(st_view.kv())
        .map_err(|e| format!("GpuTransformSpec::from_kv_map failed: {}", e))?;
    let norm_plus_one = st_view
        .kv()
        .get(geru_format::keys::TEXT_NORM_PLUS_ONE)
        .and_then(|v| match v {
            geru_format::GeruKvValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);

    let mut jobs: Vec<(String, &geru_format::GeruTensorEntry, &[u8], Option<usize>, GemmRefJob<'_>)> =
        Vec::new();
    let companion_provenance = match gg_cache {
        Some(cache) => cache.provenance.clone(),
        None => "gguf-native-q8_0".to_string(),
    };

    for layer in &gg_raw_model.layers {
        let i = layer.layer_idx;
        let attn_gamma = if gpu_transform.has_gamma_folded_role("attn") {
            decode_st_norm_f32(st_view, &format!("blk.{}.attn_norm.weight", i), norm_plus_one)?
        } else {
            None
        };
        let ffn_gamma = if gpu_transform.has_gamma_folded_role("ffn") {
            decode_st_norm_f32(st_view, &format!("blk.{}.ffn_norm.weight", i), norm_plus_one)?
        } else {
            None
        };

        for (opt, suffix, fallback_role) in [
            (&layer.attn_q, "attn_q.weight", TensorRole::AttnQ),
            (&layer.attn_k, "attn_k.weight", TensorRole::AttnK),
            (&layer.attn_v, "attn_v.weight", TensorRole::AttnV),
            (&layer.attn_output, "attn_output.weight", TensorRole::AttnOut),
            (&layer.ffn_gate, "ffn_gate.weight", TensorRole::FfnGate),
            (&layer.ffn_up, "ffn_up.weight", TensorRole::FfnUp),
            (&layer.ffn_down, "ffn_down.weight", TensorRole::FfnDown),
        ] {
            let Some(ref gg_desc) = opt else {
                continue;
            };
            let canon_name = format!("blk.{}.{}", i, suffix);
            let (st_entry, twin_part) = if let Some(e) = st_view.tensor(&canon_name) {
                (e, None)
            } else if suffix == "ffn_gate.weight" || suffix == "ffn_up.weight" {
                let twin_name = format!("blk.{}.ffn_gate_up.weight", i);
                let twin_entry = st_view.tensor(&twin_name).ok_or_else(|| {
                    format!(
                        "standalone .geru missing '{}' (and twin '{}')",
                        canon_name, twin_name
                    )
                })?;
                if twin_entry.role != TensorRole::FfnGateUpTwin {
                    return Err(format!(
                        "standalone '{}' has unexpected role {:?}",
                        twin_name, twin_entry.role
                    ));
                }
                let part = if suffix == "ffn_gate.weight" { 0 } else { 1 };
                (twin_entry, Some(part))
            } else {
                return Err(format!("standalone .geru missing '{}'", canon_name));
            };
            let st_payload = st_view
                .tensor_bytes(st_entry)
                .map_err(|e| format!("standalone payload error on '{}': {}", canon_name, e))?;

            if st_entry.active_dims().len() != 2 {
                return Err(format!(
                    "expected 2D standalone GEMM '{}', got {:?}",
                    canon_name,
                    st_entry.active_dims()
                ));
            }
            let st_in_dim = usize::try_from(st_entry.dims[0])
                .map_err(|_| format!("GEMM '{}' in_dim overflows usize", canon_name))?;
            let st_raw_out_dim = usize::try_from(st_entry.dims[1])
                .map_err(|_| format!("GEMM '{}' out_dim overflows usize", canon_name))?;
            let st_eff_out_dim = if twin_part.is_some() {
                if st_entry.encoding != StorageEncoding::GpuTcI8Group128 {
                    return Err(format!(
                        "twin tensor '{}' requires GpuTcI8Group128 encoding (got {:?})",
                        canon_name, st_entry.encoding
                    ));
                }
                if st_raw_out_dim % 2 != 0 {
                    return Err(format!(
                        "twin tensor '{}' has odd out_dim {}",
                        canon_name, st_raw_out_dim
                    ));
                }
                let half = st_raw_out_dim / 2;
                if half == 0 || half % 16 != 0 {
                    return Err(format!(
                        "twin tensor '{}' half out_dim {} must be non-zero and divisible by 16",
                        canon_name, half
                    ));
                }
                half
            } else {
                st_raw_out_dim
            };

            let eff_role = if twin_part.is_some() {
                fallback_role
            } else {
                st_entry.role
            };
            let hadamard_128 = gpu_transform.tensor_has_hadamard(eff_role);
            let hadamard_2pass = gpu_transform.tensor_has_hadamard_2pass(eff_role);
            let gamma_opt = if gpu_transform.tensor_has_gamma_folded(eff_role) {
                match eff_role {
                    TensorRole::AttnQ | TensorRole::AttnK | TensorRole::AttnV => attn_gamma.clone(),
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnGateUpTwin => {
                        ffn_gamma.clone()
                    }
                    _ => None,
                }
            } else {
                None
            };

            let ref_job = if gamma_opt.is_some() || hadamard_128 {
                if st_entry.active_dims().len() != 2
                    || gg_desc.dims.len() != 2
                    || gg_desc.dims[0] != st_in_dim as u64
                    || gg_desc.dims[1] != st_eff_out_dim as u64
                {
                    return Err(format!(
                        "GEMM shape mismatch on '{}': standalone [{}, {}] vs GGUF {:?}",
                        canon_name, st_in_dim, st_eff_out_dim, gg_desc.dims
                    ));
                }
                if let Some(ref g) = gamma_opt {
                    if g.len() != st_in_dim {
                        return Err(format!(
                            "transformed audit gamma length mismatch on '{}': {} vs in_dim {}",
                            canon_name,
                            g.len(),
                            st_in_dim
                        ));
                    }
                }
                if (hadamard_128 || hadamard_2pass) && st_in_dim % 128 != 0 {
                    return Err(format!(
                        "transformed audit Hadamard requires in_dim % 128 == 0 on '{}' (got {})",
                        canon_name, st_in_dim
                    ));
                }
                if hadamard_2pass && st_in_dim < 256 {
                    return Err(format!(
                        "transformed audit 2-pass Hadamard requires in_dim >= 256 on '{}' (got {})",
                        canon_name, st_in_dim
                    ));
                }
                let gg_elems = st_in_dim
                    .checked_mul(st_eff_out_dim)
                    .ok_or_else(|| format!("GGUF element count overflow on '{}'", canon_name))?;
                let gg_expected_len = gg_desc
                    .ggml_type
                    .checked_byte_size_for_elements(gg_elems)
                    .ok_or_else(|| format!("GGUF byte size overflow on '{}'", canon_name))?;
                let gg_start = usize::try_from(gg_desc.abs_file_offset)
                    .map_err(|_| format!("GGUF offset overflow on '{}'", canon_name))?;
                let gg_len = usize::try_from(gg_desc.byte_len)
                    .map_err(|_| format!("GGUF byte length overflow on '{}'", canon_name))?;
                let gg_end = gg_start
                    .checked_add(gg_len)
                    .ok_or_else(|| format!("GGUF end offset overflow on '{}'", canon_name))?;
                let gg_slice = gg_bytes
                    .get(gg_start..gg_end)
                    .ok_or_else(|| format!("GGUF tensor '{}' out of bounds", canon_name))?;
                if gg_slice.len() < gg_expected_len {
                    return Err(format!(
                        "GGUF tensor '{}' slice too short: {} B < expected {} B",
                        canon_name,
                        gg_slice.len(),
                        gg_expected_len
                    ));
                }
                if !matches!(
                    st_entry.encoding,
                    StorageEncoding::GpuTcI8Row
                        | StorageEncoding::UnifiedI8Row
                        | StorageEncoding::UnifiedI8RowG128Aux
                        | StorageEncoding::GpuTcI8Group128
                ) {
                    return Err(format!(
                        "transformed audit only supports GPU v2 encodings on '{}' (got {:?})",
                        canon_name, st_entry.encoding
                    ));
                }
                let expected_st_len = expected_standalone_gemm_payload_len(
                    st_entry.encoding,
                    st_in_dim,
                    st_raw_out_dim,
                    &canon_name,
                )?;
                if st_payload.len() < expected_st_len {
                    return Err(format!(
                        "standalone payload too short on '{}': {} B < expected {} B",
                        canon_name,
                        st_payload.len(),
                        expected_st_len
                    ));
                }
                GemmRefJob::Transformed {
                    gg_slice,
                    gg_ty: gg_desc.ggml_type,
                    gamma: gamma_opt,
                    hadamard_128,
                    hadamard_2pass,
                }
            } else {
                match gg_cache {
                    Some(cache) => {
                        if gg_desc.dims.len() != 2
                            || gg_desc.dims[0] != st_in_dim as u64
                            || gg_desc.dims[1] != st_eff_out_dim as u64
                        {
                            return Err(format!(
                                "GEMM shape mismatch on '{}': standalone [{}, {}] vs GGUF {:?}",
                                canon_name, st_in_dim, st_eff_out_dim, gg_desc.dims
                            ));
                        }
                        let gg_payload = cache
                            .lookup(gg_desc.abs_file_offset)
                            .ok_or_else(|| format!("reference RequantCache missing '{}'", canon_name))?;
                        let expected_st_len = expected_standalone_gemm_payload_len(
                            st_entry.encoding,
                            st_in_dim,
                            st_raw_out_dim,
                            &canon_name,
                        )?;
                        let expected_gg_len = match st_entry.encoding {
                            StorageEncoding::Rowq8TetradU8F32
                            | StorageEncoding::Blockq8TetradU8F16
                            | StorageEncoding::Q8_0 => expected_st_len,
                            StorageEncoding::GpuTcI8Row
                            | StorageEncoding::UnifiedI8Row
                            | StorageEncoding::UnifiedI8RowG128Aux => {
                                expected_standalone_gemm_payload_len(
                                    StorageEncoding::Rowq8TetradU8F32,
                                    st_in_dim,
                                    st_eff_out_dim,
                                    &canon_name,
                                )?
                            }
                            StorageEncoding::GpuTcI8Group128 => {
                                expected_standalone_gemm_payload_len(
                                    StorageEncoding::Blockq8TetradU8F16,
                                    st_in_dim,
                                    st_eff_out_dim,
                                    &canon_name,
                                )?
                            }
                            other => {
                                return Err(format!(
                                    "unsupported encoding {:?} in packed compare for '{}'",
                                    other, canon_name
                                ));
                            }
                        };
                        if gg_payload.len() < expected_gg_len {
                            return Err(format!(
                                "reference RequantCache payload too short on '{}': {} B < expected {} B",
                                canon_name,
                                gg_payload.len(),
                                expected_gg_len
                            ));
                        }
                        if matches!(
                            st_entry.encoding,
                            StorageEncoding::Rowq8TetradU8F32
                                | StorageEncoding::Blockq8TetradU8F16
                                | StorageEncoding::Q8_0
                        ) && st_payload.len() != gg_payload.len()
                        {
                            return Err(format!(
                                "packed payload length mismatch on '{}': standalone {} B vs GGUF companion {} B",
                                canon_name,
                                st_payload.len(),
                                gg_payload.len()
                            ));
                        }
                        if st_payload.len() < expected_st_len {
                            return Err(format!(
                                "standalone payload too short on '{}': {} B < expected {} B",
                                canon_name,
                                st_payload.len(),
                                expected_st_len
                            ));
                        }
                        GemmRefJob::Packed(gg_payload)
                    }
                    None => {
                        if gg_desc.ggml_type != GgmlType::Q8_0 {
                            return Err(format!(
                                "reference GGUF tensor '{}' has unsupported type {:?} without RequantCache",
                                canon_name, gg_desc.ggml_type
                            ));
                        }
                        if gg_desc.dims.len() != 2
                            || gg_desc.dims[0] != st_in_dim as u64
                            || gg_desc.dims[1] != st_eff_out_dim as u64
                        {
                            return Err(format!(
                                "GEMM shape mismatch on '{}': standalone [{}, {}] vs GGUF {:?}",
                                canon_name, st_in_dim, st_eff_out_dim, gg_desc.dims
                            ));
                        }
                        let in_dim = st_in_dim;
                        let out_dim = st_eff_out_dim;
                        if in_dim % 32 != 0 {
                            return Err(format!(
                                "GEMM '{}' has in_dim={} not divisible by 32",
                                canon_name, in_dim
                            ));
                        }
                        let n_blocks = in_dim / 32;
                        let expected_gg_len = out_dim
                            .checked_mul(n_blocks)
                            .and_then(|v| v.checked_mul(34))
                            .ok_or_else(|| format!("GGUF Q8_0 byte length overflow on '{}'", canon_name))?;
                        let gg_start = usize::try_from(gg_desc.abs_file_offset)
                            .map_err(|_| format!("GGUF offset overflow on '{}'", canon_name))?;
                        let gg_len = usize::try_from(gg_desc.byte_len)
                            .map_err(|_| format!("GGUF byte length overflow on '{}'", canon_name))?;
                        let gg_end = gg_start
                            .checked_add(gg_len)
                            .ok_or_else(|| format!("GGUF end offset overflow on '{}'", canon_name))?;
                        let gg_slice = gg_bytes
                            .get(gg_start..gg_end)
                            .ok_or_else(|| format!("GGUF tensor '{}' out of bounds", canon_name))?;
                        if gg_slice.len() != expected_gg_len {
                            return Err(format!(
                                "GGUF Q8_0 payload length mismatch on '{}': got {} B, expected {} B ([{}, {}])",
                                canon_name,
                                gg_slice.len(),
                                expected_gg_len,
                                in_dim,
                                out_dim
                            ));
                        }
                        let expected_st_len = expected_standalone_gemm_payload_len(
                            st_entry.encoding,
                            in_dim,
                            st_raw_out_dim,
                            &canon_name,
                        )?;
                        if st_payload.len() < expected_st_len {
                            return Err(format!(
                                "standalone payload too short on '{}': {} B < expected {} B",
                                canon_name,
                                st_payload.len(),
                                expected_st_len
                            ));
                        }
                        GemmRefJob::NativeQ8_0(gg_slice)
                    }
                }
            };
            jobs.push((canon_name, st_entry, st_payload, twin_part, ref_job));
        }
    }

    if jobs.is_empty() {
        return Err("no comparable GEMM matrices found between standalone .geru and reference GGUF".to_string());
    }

    let workers = num_threads.clamp(1, jobs.len());
    let per_worker = jobs.len().div_ceil(workers);

    let all_stats: Vec<PerMatrixStat> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in jobs.chunks(per_worker) {
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (name, entry, st_buf, twin_part, ref_job) in chunk {
                    let stat = match ref_job {
                        GemmRefJob::Packed(gg_buf) => {
                            compare_single_packed_matrix(name, entry, st_buf, gg_buf, *twin_part)
                        }
                        GemmRefJob::NativeQ8_0(gg_slice) => {
                            compare_standalone_matrix_vs_q8_0(
                                name, entry, st_buf, gg_slice, *twin_part,
                            )
                        }
                        GemmRefJob::Transformed {
                            gg_slice,
                            gg_ty,
                            gamma,
                            hadamard_128,
                            hadamard_2pass,
                        } => compare_standalone_transformed_vs_gguf(
                            name,
                            entry,
                            st_buf,
                            gg_slice,
                            *gg_ty,
                            *twin_part,
                            gamma.as_deref(),
                            *hadamard_128,
                            *hadamard_2pass,
                        ),
                    };
                    local.push(stat);
                }
                local
            }));
        }
        let mut flat = Vec::with_capacity(jobs.len());
        for h in handles {
            flat.extend(h.join().unwrap());
        }
        flat
    });

    let overall = summarize_gemm_family("all_gemm_matrices", &all_stats, |_| true);
    let rowq8 = summarize_gemm_family("rowq8_tetrad_u8_f32", &all_stats, |s| {
        matches!(
            s.encoding,
            StorageEncoding::Rowq8TetradU8F32
                | StorageEncoding::GpuTcI8Row
                | StorageEncoding::UnifiedI8Row
                | StorageEncoding::UnifiedI8RowG128Aux
        )
    });
    let blockq8 = summarize_gemm_family("blockq8_tetrad_u8_f16", &all_stats, |s| {
        matches!(
            s.encoding,
            StorageEncoding::Blockq8TetradU8F16 | StorageEncoding::GpuTcI8Group128
        )
    });

    Ok(GemmQuantAudit {
        companion_provenance,
        overall,
        rowq8_tetrad_u8_f32: rowq8,
        blockq8_tetrad_u8_f16: blockq8,
    })
}

#[derive(Default)]
struct MatrixDiffAcc {
    exact_u8: u64,
    within_1: u64,
    within_2: u64,
    max_dq: i32,
    exact_scales: u64,
    rel_scale_sum: f64,
    max_rel_scale: f64,
    dot: f64,
    na: f64,
    nb: f64,
}

impl MatrixDiffAcc {
    #[inline]
    fn record_scale(&mut self, sa: f64, sb: f64, bit_eq: bool) {
        if bit_eq || (sa == 0.0 && sb == 0.0) {
            self.exact_scales += 1;
        } else {
            let denom = sa.abs().max(sb.abs()).max(1e-12);
            let rel = (sa - sb).abs() / denom;
            self.rel_scale_sum += rel;
            if rel > self.max_rel_scale {
                self.max_rel_scale = rel;
            }
        }
    }

    #[inline]
    fn record_dq(&mut self, qa: i32, qb: i32) {
        let dq = (qa - qb).abs();
        if dq == 0 {
            self.exact_u8 += 1;
        }
        if dq <= 1 {
            self.within_1 += 1;
        }
        if dq <= 2 {
            self.within_2 += 1;
        }
        if dq > self.max_dq {
            self.max_dq = dq;
        }
    }

    #[inline]
    fn record_q8_block(
        &mut self,
        ua: u16,
        ub: u16,
        qa_bytes: &[u8],
        qb_bytes: &[u8],
        a_is_u8_128: bool,
        b_is_u8_128: bool,
    ) {
        let sa = f16_to_f32(ua) as f64;
        let sb = f16_to_f32(ub) as f64;
        self.record_scale(sa, sb, ua == ub);

        let mut q_dot = 0i64;
        let mut qa_sq = 0i64;
        let mut qb_sq = 0i64;
        for e in 0..32 {
            let qa = if a_is_u8_128 {
                (qa_bytes[e] as i32) - 128
            } else {
                (qa_bytes[e] as i8) as i32
            };
            let qb = if b_is_u8_128 {
                (qb_bytes[e] as i32) - 128
            } else {
                (qb_bytes[e] as i8) as i32
            };
            self.record_dq(qa, qb);
            q_dot += (qa as i64) * (qb as i64);
            qa_sq += (qa as i64) * (qa as i64);
            qb_sq += (qb as i64) * (qb as i64);
        }
        self.dot += (q_dot as f64) * sa * sb;
        self.na += (qa_sq as f64) * sa * sa;
        self.nb += (qb_sq as f64) * sb * sb;
    }

    fn into_stat(
        self,
        name: &str,
        encoding: StorageEncoding,
        elems: u64,
        scale_count: u64,
    ) -> PerMatrixStat {
        let dequant_cosine = if self.na > 0.0 && self.nb > 0.0 {
            (self.dot / (self.na.sqrt() * self.nb.sqrt())).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        PerMatrixStat {
            name: name.to_owned(),
            encoding,
            elems,
            exact_u8: self.exact_u8,
            within_1: self.within_1,
            within_2: self.within_2,
            max_dq: self.max_dq,
            scale_count,
            exact_scales: self.exact_scales,
            rel_scale_sum: self.rel_scale_sum,
            max_rel_scale: self.max_rel_scale,
            dequant_cosine,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_standalone_transformed_vs_gguf(
    name: &str,
    entry: &geru_format::GeruTensorEntry,
    st_buf: &[u8],
    gg_slice: &[u8],
    gg_ty: GgmlType,
    twin_part: Option<usize>,
    gamma_opt: Option<&[f32]>,
    hadamard_128: bool,
    hadamard_2pass: bool,
) -> PerMatrixStat {
    let in_dim = entry.dims[0] as usize;
    let out_dim = if twin_part.is_some() {
        (entry.dims[1] as usize) / 2
    } else {
        entry.dims[1] as usize
    };
    let n_blocks = in_dim / 32;
    let elems = (in_dim as u64) * (out_dim as u64);
    let mut acc = MatrixDiffAcc::default();
    let mut ref_row = vec![0.0f64; in_dim];

    let decode_ref_row = |r: usize, dst: &mut [f64]| {
        match gg_ty {
            GgmlType::F16 => {
                let r_off = r * in_dim * 2;
                for c in 0..in_dim {
                    let o = r_off + c * 2;
                    dst[c] = f16_to_f32(u16::from_le_bytes([gg_slice[o], gg_slice[o + 1]])) as f64;
                }
            }
            GgmlType::BF16 => {
                let r_off = r * in_dim * 2;
                for c in 0..in_dim {
                    let o = r_off + c * 2;
                    dst[c] = bf16_to_f32(u16::from_le_bytes([gg_slice[o], gg_slice[o + 1]])) as f64;
                }
            }
            GgmlType::F32 => {
                let r_off = r * in_dim * 4;
                for c in 0..in_dim {
                    let o = r_off + c * 4;
                    dst[c] = f32::from_le_bytes([
                        gg_slice[o],
                        gg_slice[o + 1],
                        gg_slice[o + 2],
                        gg_slice[o + 3],
                    ]) as f64;
                }
            }
            GgmlType::Q8_0 => {
                for b in 0..n_blocks {
                    let g_off = (r * n_blocks + b) * 34;
                    let d = f16_to_f32(u16::from_le_bytes([gg_slice[g_off], gg_slice[g_off + 1]]))
                        as f64;
                    for e in 0..32 {
                        dst[b * 32 + e] = ((gg_slice[g_off + 2 + e] as i8) as f64) * d;
                    }
                }
            }
            _ => dst.fill(0.0),
        }
        transform_row_gamma_hadamard_ex_f64(dst, gamma_opt, hadamard_128, hadamard_2pass);
    };

    let scale_count: u64;
    match entry.encoding {
        StorageEncoding::GpuTcI8Row
        | StorageEncoding::UnifiedI8Row
        | StorageEncoding::UnifiedI8RowG128Aux => {
            let n_tiles = out_dim / 16;
            let tile_stride = 64 + 16 * in_dim;
            scale_count = out_dim as u64;
            for t in 0..n_tiles {
                let st_tile = &st_buf[t * tile_stride..(t + 1) * tile_stride];
                for r_in_tile in 0..16 {
                    let r = t * 16 + r_in_tile;
                    decode_ref_row(r, &mut ref_row);
                    let sa = f32::from_le_bytes(
                        st_tile[r_in_tile * 4..(r_in_tile + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as f64;
                    let mut ref_amax = 0.0f32;
                    for &v in &ref_row {
                        let a = (v as f32).abs();
                        if a > ref_amax {
                            ref_amax = a;
                        }
                    }
                    let sb_f32 = ref_amax / 127.0f32;
                    let sb = sb_f32 as f64;
                    acc.record_scale(sa, sb, sa.to_bits() == sb.to_bits());
                    for blk in 0..n_blocks {
                        let pa = &st_tile[64 + blk * 512 + r_in_tile * 32..];
                        for e in 0..32 {
                            let qa = (pa[e] as i8) as i32;
                            let wa = (qa as f64) * sa;
                            let wb_unq = ref_row[blk * 32 + e];
                            let qb = if sb > 0.0 {
                                ((wb_unq as f32) / sb_f32).round().clamp(-127.0, 127.0) as i32
                            } else {
                                0
                            };
                            let wb = (qb as f64) * sb;
                            acc.record_dq(qa, qb);
                            acc.dot += wa * wb;
                            acc.na += wa * wa;
                            acc.nb += wb * wb;
                        }
                    }
                }
            }
        }
        StorageEncoding::GpuTcI8Group128 => {
            let n_tiles = out_dim / 16;
            let k_groups = in_dim / 128;
            let st_stride = if twin_part.is_some() { 4160 } else { 2080 };
            let st_off_in_stride = twin_part.unwrap_or(0) * 2080;
            scale_count = (n_tiles * k_groups * 16) as u64;
            for t in 0..n_tiles {
                for r_in_tile in 0..16 {
                    let r = t * 16 + r_in_tile;
                    decode_ref_row(r, &mut ref_row);
                    for kg in 0..k_groups {
                        let st_base = (t * k_groups + kg) * st_stride + st_off_in_stride;
                        let st = &st_buf[st_base..st_base + 2080];
                        let ua = u16::from_le_bytes([st[r_in_tile * 2], st[r_in_tile * 2 + 1]]);
                        let sa = f16_to_f32(ua) as f64;
                        let grp_slice = &ref_row[kg * 128..(kg + 1) * 128];
                        let mut grp_amax = 0.0f32;
                        for &v in grp_slice {
                            let a = (v as f32).abs();
                            if a > grp_amax {
                                grp_amax = a;
                            }
                        }
                        let sb_raw = grp_amax / 127.0f32;
                        let ub = if sb_raw == 0.0 { 0 } else { f32_to_f16(sb_raw) };
                        let sb = f16_to_f32(ub) as f64;
                        acc.record_scale(sa, sb, ua == ub);
                        for sub in 0..4 {
                            let pa = &st[32 + sub * 512 + r_in_tile * 32..];
                            for e in 0..32 {
                                let qa = (pa[e] as i8) as i32;
                                let wa = (qa as f64) * sa;
                                let wb_unq = grp_slice[sub * 32 + e];
                                let qb = if sb > 0.0 {
                                    ((wb_unq as f32) / (sb as f32)).round().clamp(-127.0, 127.0) as i32
                                } else {
                                    0
                                };
                                let wb = (qb as f64) * sb;
                                acc.record_dq(qa, qb);
                                acc.dot += wa * wb;
                                acc.na += wa * wa;
                                acc.nb += wb * wb;
                            }
                        }
                    }
                }
            }
        }
        _ => {
            scale_count = 0;
        }
    }

    acc.into_stat(name, entry.encoding, elems, scale_count)
}

fn compare_single_packed_matrix(
    name: &str,
    entry: &geru_format::GeruTensorEntry,
    st_buf: &[u8],
    gg_buf: &[u8],
    twin_part: Option<usize>,
) -> PerMatrixStat {
    let in_dim = entry.dims[0] as usize;
    let out_dim = if twin_part.is_some() {
        (entry.dims[1] as usize) / 2
    } else {
        entry.dims[1] as usize
    };
    let n_blocks = in_dim / 32;
    let tetrads = out_dim / 4;
    let elems = (in_dim as u64) * (out_dim as u64);

    let mut acc = MatrixDiffAcc::default();
    let scale_count: u64;

    match entry.encoding {
        StorageEncoding::GpuTcI8Row
        | StorageEncoding::UnifiedI8Row
        | StorageEncoding::UnifiedI8RowG128Aux => {
            let panel_len = out_dim * n_blocks * 32;
            let gg_panel = &gg_buf[..panel_len];
            let gg_scales = &gg_buf[panel_len..panel_len + out_dim * 4];
            let n_tiles = out_dim / 16;
            let tile_stride = 64 + 16 * in_dim;
            scale_count = out_dim as u64;

            for t in 0..n_tiles {
                let st_tile = &st_buf[t * tile_stride..(t + 1) * tile_stride];
                for r_in_tile in 0..16 {
                    let r = t * 16 + r_in_tile;
                    let sa = f32::from_le_bytes(
                        st_tile[r_in_tile * 4..(r_in_tile + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as f64;
                    let sb =
                        f32::from_le_bytes(gg_scales[r * 4..(r + 1) * 4].try_into().unwrap())
                            as f64;
                    acc.record_scale(sa, sb, sa.to_bits() == sb.to_bits());
                    let tet = t * 4 + (r_in_tile / 4);
                    let lane = r_in_tile & 3;
                    let mut q_dot = 0i64;
                    let mut qa_sq = 0i64;
                    let mut qb_sq = 0i64;
                    for blk in 0..n_blocks {
                        let st_r = &st_tile[64 + blk * 512 + r_in_tile * 32..];
                        let gg_base = (tet * n_blocks + blk) * 128 + lane * 32;
                        let gg_r = &gg_panel[gg_base..gg_base + 32];
                        for e in 0..32 {
                            let qa = (st_r[e] as i8) as i32;
                            let qb = (gg_r[e] as i32) - 128;
                            acc.record_dq(qa, qb);
                            q_dot += (qa as i64) * (qb as i64);
                            qa_sq += (qa as i64) * (qa as i64);
                            qb_sq += (qb as i64) * (qb as i64);
                        }
                    }
                    acc.dot += (q_dot as f64) * sa * sb;
                    acc.na += (qa_sq as f64) * sa * sa;
                    acc.nb += (qb_sq as f64) * sb * sb;
                }
            }
        }
        StorageEncoding::GpuTcI8Group128 => {
            let panel_len = out_dim * n_blocks * 32;
            let gg_panel = &gg_buf[..panel_len];
            let gg_scales = &gg_buf[panel_len..panel_len + out_dim * n_blocks * 2];
            let n_tiles = out_dim / 16;
            let k_groups = in_dim / 128;
            let st_stride = if twin_part.is_some() { 4160 } else { 2080 };
            let st_off_in_stride = twin_part.unwrap_or(0) * 2080;
            scale_count = (n_tiles * k_groups * 16) as u64;

            for t in 0..n_tiles {
                for kg in 0..k_groups {
                    let st_base = (t * k_groups + kg) * st_stride + st_off_in_stride;
                    let st = &st_buf[st_base..st_base + 2080];
                    for r_in_tile in 0..16 {
                        let ua = u16::from_le_bytes([
                            st[r_in_tile * 2],
                            st[r_in_tile * 2 + 1],
                        ]);
                        let sa = f16_to_f32(ua) as f64;
                        let tet = t * 4 + (r_in_tile / 4);
                        let lane = r_in_tile & 3;
                        let mut max_sb = 0.0f64;
                        let mut max_ub = 0u16;
                        for sub in 0..4 {
                            let blk = kg * 4 + sub;
                            let s_step = (tet * n_blocks + blk) * 8;
                            let p_step = (tet * n_blocks + blk) * 128;
                            let ub = u16::from_le_bytes([
                                gg_scales[s_step + lane * 2],
                                gg_scales[s_step + lane * 2 + 1],
                            ]);
                            let sb = f16_to_f32(ub) as f64;
                            if sb.abs() >= max_sb {
                                max_sb = sb.abs();
                                max_ub = ub;
                            }
                            let pa = &st[32 + sub * 512 + r_in_tile * 32..];
                            let pb = &gg_panel[p_step + lane * 32..p_step + (lane + 1) * 32];
                            for e in 0..32 {
                                let qa = (pa[e] as i8) as i32;
                                let qb = (pb[e] as i32) - 128;
                                let wa = (qa as f64) * sa;
                                let wb = (qb as f64) * sb;
                                let qb_equiv = if sa > 0.0 {
                                    (wb / sa).round().clamp(-127.0, 127.0) as i32
                                } else {
                                    0
                                };
                                acc.record_dq(qa, qb_equiv);
                                acc.dot += wa * wb;
                                acc.na += wa * wa;
                                acc.nb += wb * wb;
                            }
                        }
                        acc.record_scale(sa, max_sb, ua == max_ub);
                    }
                }
            }
        }
        StorageEncoding::Rowq8TetradU8F32 => {
            let panel_len = out_dim * n_blocks * 32;
            let st_panel = &st_buf[..panel_len];
            let gg_panel = &gg_buf[..panel_len];
            let st_scales = &st_buf[panel_len..panel_len + out_dim * 4];
            let gg_scales = &gg_buf[panel_len..panel_len + out_dim * 4];

            scale_count = out_dim as u64;
            let mut st_row_s = vec![0.0f64; out_dim];
            let mut gg_row_s = vec![0.0f64; out_dim];
            for r in 0..out_dim {
                let sa = f32::from_le_bytes(st_scales[r * 4..r * 4 + 4].try_into().unwrap()) as f64;
                let sb = f32::from_le_bytes(gg_scales[r * 4..r * 4 + 4].try_into().unwrap()) as f64;
                st_row_s[r] = sa;
                gg_row_s[r] = sb;
                acc.record_scale(sa, sb, sa.to_bits() == sb.to_bits());
            }

            for t in 0..tetrads {
                for lane in 0..4 {
                    let r = t * 4 + lane;
                    let sa = st_row_s[r];
                    let sb = gg_row_s[r];
                    let mut q_dot = 0i64;
                    let mut qa_sq = 0i64;
                    let mut qb_sq = 0i64;
                    for blk in 0..n_blocks {
                        let base = (t * n_blocks + blk) * 128 + lane * 32;
                        let pa = &st_panel[base..base + 32];
                        let pb = &gg_panel[base..base + 32];
                        for e in 0..32 {
                            let qa = (pa[e] as i32) - 128;
                            let qb = (pb[e] as i32) - 128;
                            acc.record_dq(qa, qb);
                            q_dot += (qa as i64) * (qb as i64);
                            qa_sq += (qa as i64) * (qa as i64);
                            qb_sq += (qb as i64) * (qb as i64);
                        }
                    }
                    acc.dot += (q_dot as f64) * sa * sb;
                    acc.na += (qa_sq as f64) * sa * sa;
                    acc.nb += (qb_sq as f64) * sb * sb;
                }
            }
        }
        StorageEncoding::Blockq8TetradU8F16 => {
            let panel_len = out_dim * n_blocks * 32;
            let st_panel = &st_buf[..panel_len];
            let gg_panel = &gg_buf[..panel_len];
            let st_scales = &st_buf[panel_len..panel_len + out_dim * n_blocks * 2];
            let gg_scales = &gg_buf[panel_len..panel_len + out_dim * n_blocks * 2];

            scale_count = (out_dim * n_blocks) as u64;

            for t in 0..tetrads {
                for blk in 0..n_blocks {
                    let s_step = (t * n_blocks + blk) * 8;
                    let p_step = (t * n_blocks + blk) * 128;
                    for lane in 0..4 {
                        let ua = u16::from_le_bytes([
                            st_scales[s_step + lane * 2],
                            st_scales[s_step + lane * 2 + 1],
                        ]);
                        let ub = u16::from_le_bytes([
                            gg_scales[s_step + lane * 2],
                            gg_scales[s_step + lane * 2 + 1],
                        ]);
                        let pa = &st_panel[p_step + lane * 32..p_step + (lane + 1) * 32];
                        let pb = &gg_panel[p_step + lane * 32..p_step + (lane + 1) * 32];
                        acc.record_q8_block(ua, ub, pa, pb, true, true);
                    }
                }
            }
        }
        _ => {
            // Fallback Q8_0 34B block comparison
            let total_blocks = out_dim * n_blocks;
            scale_count = total_blocks as u64;
            for b_idx in 0..total_blocks {
                let oa = &st_buf[b_idx * 34..(b_idx + 1) * 34];
                let ob = &gg_buf[b_idx * 34..(b_idx + 1) * 34];
                let ua = u16::from_le_bytes([oa[0], oa[1]]);
                let ub = u16::from_le_bytes([ob[0], ob[1]]);
                acc.record_q8_block(ua, ub, &oa[2..34], &ob[2..34], false, false);
            }
        }
    }

    acc.into_stat(name, entry.encoding, elems, scale_count)
}

fn compare_standalone_matrix_vs_q8_0(
    name: &str,
    entry: &geru_format::GeruTensorEntry,
    st_buf: &[u8],
    gg_slice: &[u8],
    twin_part: Option<usize>,
) -> PerMatrixStat {
    let in_dim = entry.dims[0] as usize;
    let out_dim = if twin_part.is_some() {
        (entry.dims[1] as usize) / 2
    } else {
        entry.dims[1] as usize
    };
    let n_blocks = in_dim / 32;
    let tetrads = out_dim / 4;
    let elems = (in_dim as u64) * (out_dim as u64);

    let mut acc = MatrixDiffAcc::default();
    let scale_count: u64;

    match entry.encoding {
        StorageEncoding::GpuTcI8Row
        | StorageEncoding::UnifiedI8Row
        | StorageEncoding::UnifiedI8RowG128Aux => {
            let n_tiles = out_dim / 16;
            let tile_stride = 64 + 16 * in_dim;
            scale_count = out_dim as u64;
            for t in 0..n_tiles {
                let st_tile = &st_buf[t * tile_stride..(t + 1) * tile_stride];
                for r_in_tile in 0..16 {
                    let r = t * 16 + r_in_tile;
                    let sa = f32::from_le_bytes(
                        st_tile[r_in_tile * 4..(r_in_tile + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as f64;
                    let mut max_sb_row = 0.0f64;
                    for blk in 0..n_blocks {
                        let pa = &st_tile[64 + blk * 512 + r_in_tile * 32..];
                        let gg_off = (r * n_blocks + blk) * 34;
                        let gg_blk = &gg_slice[gg_off..gg_off + 34];
                        let ub = u16::from_le_bytes([gg_blk[0], gg_blk[1]]);
                        let sb = f16_to_f32(ub) as f64;
                        max_sb_row = max_sb_row.max(sb.abs());
                        for e in 0..32 {
                            let qa = (pa[e] as i8) as i32;
                            let qb = (gg_blk[2 + e] as i8) as i32;
                            let wa = (qa as f64) * sa;
                            let wb = (qb as f64) * sb;
                            let qb_equiv = if sa > 0.0 {
                                (wb / sa).round().clamp(-127.0, 127.0) as i32
                            } else {
                                0
                            };
                            acc.record_dq(qa, qb_equiv);
                            acc.dot += wa * wb;
                            acc.na += wa * wa;
                            acc.nb += wb * wb;
                        }
                    }
                    acc.record_scale(sa, max_sb_row, sa.to_bits() == max_sb_row.to_bits());
                }
            }
        }
        StorageEncoding::GpuTcI8Group128 => {
            let n_tiles = out_dim / 16;
            let k_groups = in_dim / 128;
            let st_stride = if twin_part.is_some() { 4160 } else { 2080 };
            let st_off_in_stride = twin_part.unwrap_or(0) * 2080;
            scale_count = (n_tiles * k_groups * 16) as u64;
            for t in 0..n_tiles {
                for kg in 0..k_groups {
                    let st_base = (t * k_groups + kg) * st_stride + st_off_in_stride;
                    let st = &st_buf[st_base..st_base + 2080];
                    for r_in_tile in 0..16 {
                        let r = t * 16 + r_in_tile;
                        let ua = u16::from_le_bytes([
                            st[r_in_tile * 2],
                            st[r_in_tile * 2 + 1],
                        ]);
                        let sa = f16_to_f32(ua) as f64;
                        let mut max_sb = 0.0f64;
                        let mut max_ub = 0u16;
                        for sub in 0..4 {
                            let blk = kg * 4 + sub;
                            let pa = &st[32 + sub * 512 + r_in_tile * 32..];
                            let gg_off = (r * n_blocks + blk) * 34;
                            let gg_blk = &gg_slice[gg_off..gg_off + 34];
                            let ub = u16::from_le_bytes([gg_blk[0], gg_blk[1]]);
                            let sb = f16_to_f32(ub) as f64;
                            if sb.abs() >= max_sb {
                                max_sb = sb.abs();
                                max_ub = ub;
                            }
                            for e in 0..32 {
                                let qa = (pa[e] as i8) as i32;
                                let qb = (gg_blk[2 + e] as i8) as i32;
                                let wa = (qa as f64) * sa;
                                let wb = (qb as f64) * sb;
                                let qb_equiv = if sa > 0.0 {
                                    (wb / sa).round().clamp(-127.0, 127.0) as i32
                                } else {
                                    0
                                };
                                acc.record_dq(qa, qb_equiv);
                                acc.dot += wa * wb;
                                acc.na += wa * wa;
                                acc.nb += wb * wb;
                            }
                        }
                        acc.record_scale(sa, max_sb, ua == max_ub);
                    }
                }
            }
        }
        StorageEncoding::Blockq8TetradU8F16 => {
            let panel_len = out_dim * n_blocks * 32;
            let st_panel = &st_buf[..panel_len];
            let st_scales = &st_buf[panel_len..panel_len + out_dim * n_blocks * 2];
            scale_count = (out_dim * n_blocks) as u64;

            for t in 0..tetrads {
                for blk in 0..n_blocks {
                    let s_step = (t * n_blocks + blk) * 8;
                    let p_step = (t * n_blocks + blk) * 128;
                    for lane in 0..4 {
                        let r = t * 4 + lane;
                        let ua = u16::from_le_bytes([
                            st_scales[s_step + lane * 2],
                            st_scales[s_step + lane * 2 + 1],
                        ]);
                        let pa = &st_panel[p_step + lane * 32..p_step + (lane + 1) * 32];
                        let gg_off = (r * n_blocks + blk) * 34;
                        let gg_blk = &gg_slice[gg_off..gg_off + 34];
                        let ub = u16::from_le_bytes([gg_blk[0], gg_blk[1]]);
                        acc.record_q8_block(ua, ub, pa, &gg_blk[2..34], true, false);
                    }
                }
            }
        }
        StorageEncoding::Rowq8TetradU8F32 => {
            let panel_len = out_dim * n_blocks * 32;
            let st_panel = &st_buf[..panel_len];
            let st_scales = &st_buf[panel_len..panel_len + out_dim * 4];
            scale_count = out_dim as u64;

            for t in 0..tetrads {
                for lane in 0..4 {
                    let r = t * 4 + lane;
                    let sa = f32::from_le_bytes(st_scales[r * 4..r * 4 + 4].try_into().unwrap()) as f64;
                    let mut max_sb_row = 0.0f64;
                    for blk in 0..n_blocks {
                        let base = (t * n_blocks + blk) * 128 + lane * 32;
                        let pa = &st_panel[base..base + 32];
                        let gg_off = (r * n_blocks + blk) * 34;
                        let gg_blk = &gg_slice[gg_off..gg_off + 34];
                        let ub = u16::from_le_bytes([gg_blk[0], gg_blk[1]]);
                        let sb = f16_to_f32(ub) as f64;
                        max_sb_row = max_sb_row.max(sb.abs());
                        for e in 0..32 {
                            let qa = (pa[e] as i32) - 128;
                            let qb = (gg_blk[2 + e] as i8) as i32;
                            let wa = (qa as f64) * sa;
                            let wb = (qb as f64) * sb;
                            let qb_equiv = if sa > 0.0 {
                                (wb / sa).round().clamp(-128.0, 127.0) as i32
                            } else {
                                0
                            };
                            acc.record_dq(qa, qb_equiv);
                            acc.dot += wa * wb;
                            acc.na += wa * wa;
                            acc.nb += wb * wb;
                        }
                    }
                    acc.record_scale(sa, max_sb_row, sa.to_bits() == max_sb_row.to_bits());
                }
            }
        }
        _ => {
            // Direct Q8_0 34B block comparison
            let total_blocks = out_dim * n_blocks;
            scale_count = total_blocks as u64;
            for b_idx in 0..total_blocks {
                let oa = &st_buf[b_idx * 34..(b_idx + 1) * 34];
                let ob = &gg_slice[b_idx * 34..(b_idx + 1) * 34];
                let ua = u16::from_le_bytes([oa[0], oa[1]]);
                let ub = u16::from_le_bytes([ob[0], ob[1]]);
                acc.record_q8_block(ua, ub, &oa[2..34], &ob[2..34], false, false);
            }
        }
    }

    acc.into_stat(name, entry.encoding, elems, scale_count)
}

fn summarize_gemm_family<F>(
    family: &str,
    stats: &[PerMatrixStat],
    pred: F,
) -> GemmFamilySummary
where
    F: Fn(&PerMatrixStat) -> bool,
{
    let sub: Vec<&PerMatrixStat> = stats.iter().filter(|s| pred(s)).collect();
    if sub.is_empty() {
        return GemmFamilySummary {
            family: family.to_owned(),
            matrix_count: 0,
            total_elements: 0,
            exact_u8_byte_matches: 0,
            exact_u8_byte_match_pct: 100.0,
            within_1_lsb_elements: 0,
            within_1_lsb_pct: 100.0,
            within_2_lsb_elements: 0,
            within_2_lsb_pct: 100.0,
            max_abs_dq: 0,
            scale_count: 0,
            exact_scale_matches: 0,
            exact_scale_match_pct: 100.0,
            mean_rel_scale_diff: 0.0,
            max_rel_scale_diff: 0.0,
            dequant_cosine_mean: 1.0,
            dequant_cosine_p05: 1.0,
            dequant_cosine_min: 1.0,
            min_cosine_tensor: String::new(),
        };
    }

    let mut total_elems = 0u64;
    let mut exact_u8 = 0u64;
    let mut within_1 = 0u64;
    let mut within_2 = 0u64;
    let mut max_dq = 0i32;
    let mut scale_count = 0u64;
    let mut exact_scales = 0u64;
    let mut rel_scale_sum = 0.0f64;
    let mut max_rel_scale = 0.0f64;
    let mut cosines = Vec::with_capacity(sub.len());
    let mut min_cos = 1.0f64;
    let mut min_name = String::new();

    for s in &sub {
        total_elems += s.elems;
        exact_u8 += s.exact_u8;
        within_1 += s.within_1;
        within_2 += s.within_2;
        max_dq = max_dq.max(s.max_dq);
        scale_count += s.scale_count;
        exact_scales += s.exact_scales;
        rel_scale_sum += s.rel_scale_sum;
        max_rel_scale = max_rel_scale.max(s.max_rel_scale);
        cosines.push(s.dequant_cosine);
        if s.dequant_cosine <= min_cos || min_name.is_empty() {
            min_cos = s.dequant_cosine;
            min_name = s.name.clone();
        }
    }
    let cos_mean = cosines.iter().sum::<f64>() / (cosines.len() as f64);
    cosines.sort_by(|a, b| a.total_cmp(b));
    let p05_idx = ((cosines.len() - 1) as f64 * 0.05).floor() as usize;
    let cos_p05 = cosines[p05_idx];

    GemmFamilySummary {
        family: family.to_owned(),
        matrix_count: sub.len(),
        total_elements: total_elems,
        exact_u8_byte_matches: exact_u8,
        exact_u8_byte_match_pct: (exact_u8 as f64) * 100.0 / (total_elems.max(1) as f64),
        within_1_lsb_elements: within_1,
        within_1_lsb_pct: (within_1 as f64) * 100.0 / (total_elems.max(1) as f64),
        within_2_lsb_elements: within_2,
        within_2_lsb_pct: (within_2 as f64) * 100.0 / (total_elems.max(1) as f64),
        max_abs_dq: max_dq,
        scale_count,
        exact_scale_matches: exact_scales,
        exact_scale_match_pct: (exact_scales as f64) * 100.0 / (scale_count.max(1) as f64),
        mean_rel_scale_diff: rel_scale_sum / (scale_count.max(1) as f64),
        max_rel_scale_diff: max_rel_scale,
        dequant_cosine_mean: cos_mean,
        dequant_cosine_p05: cos_p05,
        dequant_cosine_min: min_cos,
        min_cosine_tensor: min_name,
    }
}

fn audit_end_to_end_embeddings(
    standalone_path: &Path,
    gguf_path: &Path,
    num_threads: usize,
) -> Result<EndToEndEmbeddingAudit, String> {
    let prompts = diverse_audit_prompts();
    let raw_texts: Vec<&str> = prompts.iter().map(|(_, s)| s.as_str()).collect();

    // Bound host working set to <= 1280 MiB so even 4B + 4B side-by-side stays memory-bounded.
    let make_cfg = || EngineConfig {
        num_threads,
        max_ram_mb: Some(1280),
        mrl_dim: None,
        ..Default::default()
    };

    let t_st = Instant::now();
    let mut st_engine = GeruEngine::open(standalone_path, make_cfg())
        .map_err(|e| format!("GeruEngine::open(standalone) failed: {}", e))?;
    let standalone_open_ms = t_st.elapsed().as_secs_f64() * 1000.0;
    let st_tokens: Vec<Vec<u32>> = raw_texts
        .iter()
        .map(|t| st_engine.tokenizer.encode(t, true))
        .collect();
    let (st_embs, _) = st_engine
        .embed_batch(&raw_texts)
        .map_err(|e| format!("standalone embed_batch failed: {}", e))?;
    drop(st_engine);

    let t_gg = Instant::now();
    let mut gg_engine = GeruEngine::open(gguf_path, make_cfg())
        .map_err(|e| format!("GeruEngine::open(gguf) failed: {}", e))?;
    let gguf_open_ms = t_gg.elapsed().as_secs_f64() * 1000.0;
    let gg_tokens: Vec<Vec<u32>> = raw_texts
        .iter()
        .map(|t| gg_engine.tokenizer.encode(t, true))
        .collect();
    let (gg_embs, _) = gg_engine
        .embed_batch(&raw_texts)
        .map_err(|e| format!("gguf embed_batch failed: {}", e))?;
    drop(gg_engine);

    let mut per_prompt = Vec::with_capacity(prompts.len());
    let mut cosines = Vec::with_capacity(prompts.len());
    let mut l2s = Vec::with_capacity(prompts.len());
    let mut linf_global = 0.0f64;
    let mut all_tok_eq = true;

    for idx in 0..prompts.len() {
        let tok_eq = st_tokens[idx] == gg_tokens[idx];
        if !tok_eq {
            all_tok_eq = false;
        }
        let va = &st_embs[idx].fp32;
        let vb = &gg_embs[idx].fp32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut l2_sq = 0.0f64;
        let mut linf = 0.0f64;
        for (&a, &b) in va.iter().zip(vb.iter()) {
            let fa = a as f64;
            let fb = b as f64;
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
            let d = (fa - fb).abs();
            l2_sq += d * d;
            if d > linf {
                linf = d;
            }
        }
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let l2 = l2_sq.sqrt();
        cosines.push(cos);
        l2s.push(l2);
        linf_global = linf_global.max(linf);
        per_prompt.push(PromptEmbeddingDiff {
            label: prompts[idx].0.clone(),
            token_len: st_tokens[idx].len(),
            tokens_identical: tok_eq,
            cosine_similarity: cos,
            l2_distance: l2,
            linf_max_abs_diff: linf,
        });
    }

    let cos_mean = cosines.iter().sum::<f64>() / (cosines.len() as f64);
    let mut sorted_cos = cosines.clone();
    sorted_cos.sort_by(|a, b| a.total_cmp(b));
    let cos_min = sorted_cos[0];
    let cos_p05 = sorted_cos[((sorted_cos.len() - 1) as f64 * 0.05).floor() as usize];
    let l2_mean = l2s.iter().sum::<f64>() / (l2s.len() as f64);
    let l2_max = l2s.iter().copied().fold(0.0f64, f64::max);

    Ok(EndToEndEmbeddingAudit {
        prompt_count: prompts.len(),
        all_tokens_identical: all_tok_eq,
        cosine_mean: cos_mean,
        cosine_p05: cos_p05,
        cosine_min: cos_min,
        l2_distance_mean: l2_mean,
        l2_distance_max: l2_max,
        linf_max_abs_diff: linf_global,
        standalone_open_ms,
        gguf_open_ms,
        per_prompt,
    })
}

#[inline]
fn decode_q8_0_elem(slice: &[u8], idx: usize) -> f32 {
    let blk = idx / 32;
    let lane = idx % 32;
    let base = blk * 34;
    if let Some(b) = slice.get(base..base + 34) {
        let scale = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        scale * ((b[2 + lane] as i8) as f32)
    } else {
        0.0
    }
}

#[inline]
fn decode_elem_f32_storage(slice: &[u8], enc: StorageEncoding, idx: usize) -> f32 {
    match enc {
        StorageEncoding::BF16 => {
            let o = idx * 2;
            bf16_to_f32(u16::from_le_bytes([slice[o], slice[o + 1]]))
        }
        StorageEncoding::F16 => {
            let o = idx * 2;
            f16_to_f32(u16::from_le_bytes([slice[o], slice[o + 1]]))
        }
        StorageEncoding::F32 => {
            let o = idx * 4;
            f32::from_le_bytes([slice[o], slice[o + 1], slice[o + 2], slice[o + 3]])
        }
        StorageEncoding::Q8_0 => decode_q8_0_elem(slice, idx),
        _ => 0.0,
    }
}

#[inline]
fn decode_elem_f32_gguf(slice: &[u8], ty: GgmlType, idx: usize) -> f32 {
    match ty {
        GgmlType::BF16 => {
            let o = idx * 2;
            bf16_to_f32(u16::from_le_bytes([slice[o], slice[o + 1]]))
        }
        GgmlType::F16 => {
            let o = idx * 2;
            f16_to_f32(u16::from_le_bytes([slice[o], slice[o + 1]]))
        }
        GgmlType::F32 => {
            let o = idx * 4;
            f32::from_le_bytes([slice[o], slice[o + 1], slice[o + 2], slice[o + 3]])
        }
        GgmlType::Q8_0 => decode_q8_0_elem(slice, idx),
        _ => 0.0,
    }
}

fn diverse_audit_prompts() -> Vec<(String, String)> {
    let long_doc = "Modern CPU-native semantic vector retrieval relies on cache-conscious memory hierarchies, \
        AVX-512 VNNI pre-biased int8 dot-product accumulation, exact rotary position embeddings, and zero-trust \
        cryptographic container validation. ".repeat(14);
    vec![
        (
            "short_query_en".into(),
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: How does AVX-512 VNNI accelerate int8 transformer inference?".into(),
        ),
        (
            "biomedical_scifact".into(),
            "mRNA vaccines elicit potent neutralizing antibody and CD8+ T-cell responses against SARS-CoV-2 spike glycoproteins.".into(),
        ),
        (
            "rust_systems_code".into(),
            "pub unsafe fn vpdpbusd_tetrad(acc: __m512i, u8_w: __m512i, i8_x: __m512i) -> __m512i { _mm512_dpbusd_epi32(acc, u8_w, i8_x) }".into(),
        ),
        (
            "latex_math_physics".into(),
            "The normalized cosine similarity is \\cos(\\theta) = \\frac{\\langle u, v \\rangle}{\\|u\\|_2 \\|v\\|_2} \\in [-1, 1] with BF16 dynamic range 2^{-126}.".into(),
        ),
        (
            "multilingual_cjk_emoji".into(),
            "多模态语义嵌入引擎支持中文、日本語、한국어、العربية — zero-copy mmap 🚀🔬✨!".into(),
        ),
        (
            "whitespace_punctuation_edge".into(),
            "   \t\n  123,456.789 --- 'quoted' \"double\" [brackets] {json: true, null_val: null}\r\n".into(),
        ),
        (
            "financial_sec_table".into(),
            "Q4 FY2026 Consolidated Revenue: $14,892.4M (+18.7% YoY); Operating Margin 34.2%; Free Cash Flow $4.12B.".into(),
        ),
        (
            "long_512_context".into(),
            long_doc,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use geru_format::{ModalityDomain, TensorRole};
    use geru_rt::quant::f32_to_f16;

    fn make_entry(encoding: StorageEncoding, in_dim: u64, out_dim: u64) -> geru_format::GeruTensorEntry {
        geru_format::GeruTensorEntry {
            name: "blk.0.attn_q.weight".to_string(),
            modality: ModalityDomain::TextBackbone,
            role: TensorRole::AttnQ,
            layer_index: 0,
            encoding,
            n_dims: 2,
            dims: [in_dim, out_dim, 0, 0, 0, 0],
            payload_offset: 0,
            payload_byte_len: 0,
            scales_rel_offset: 0,
            scales_byte_len: 0,
            payload_crc32c: 0,
        }
    }

    fn build_q8_0_matrix(in_dim: usize, out_dim: usize) -> Vec<u8> {
        let n_blocks = in_dim / 32;
        let mut gg = Vec::with_capacity(out_dim * n_blocks * 34);
        for r in 0..out_dim {
            for blk in 0..n_blocks {
                let d_f16 = f32_to_f16(0.25 * ((r + 1) as f32) * ((blk + 1) as f32));
                gg.extend_from_slice(&d_f16.to_le_bytes());
                for e in 0..32 {
                    let q = (((r * 17 + blk * 11 + e * 5) % 200) as i32 - 100) as i8;
                    gg.push(q as u8);
                }
            }
        }
        gg
    }

    #[test]
    fn decode_q8_0_element_matches_for_storage_and_gguf() {
        let gg = build_q8_0_matrix(64, 1);
        for idx in [0usize, 15, 31, 32, 47, 63] {
            let va = decode_elem_f32_storage(&gg, StorageEncoding::Q8_0, idx);
            let vb = decode_elem_f32_gguf(&gg, GgmlType::Q8_0, idx);
            assert_eq!(va.to_bits(), vb.to_bits());
            let blk = idx / 32;
            let lane = idx % 32;
            let d = f16_to_f32(u16::from_le_bytes([gg[blk * 34], gg[blk * 34 + 1]]));
            let q = (gg[blk * 34 + 2 + lane] as i8) as f32;
            assert!((va - d * q).abs() < 1e-6);
        }
    }

    #[test]
    fn compare_vs_q8_0_blockq8_and_direct_q8_0_are_exact() {
        let in_dim = 64;
        let out_dim = 4;
        let n_blocks = in_dim / 32;
        let gg = build_q8_0_matrix(in_dim, out_dim);

        let direct_stat = compare_standalone_matrix_vs_q8_0(
            "blk.0.attn_q.weight",
            &make_entry(StorageEncoding::Q8_0, in_dim as u64, out_dim as u64),
            &gg,
            &gg,
            None,
        );
        assert_eq!(direct_stat.exact_u8, (in_dim * out_dim) as u64);
        assert_eq!(direct_stat.exact_scales, (out_dim * n_blocks) as u64);
        assert_eq!(direct_stat.max_dq, 0);
        assert!((direct_stat.dequant_cosine - 1.0).abs() < 1e-12);

        let panel_len = out_dim * n_blocks * 32;
        let mut bq = vec![0u8; panel_len + out_dim * n_blocks * 2];
        for blk in 0..n_blocks {
            let s_step = blk * 8;
            let p_step = blk * 128;
            for lane in 0..4 {
                let gg_off = (lane * n_blocks + blk) * 34;
                bq[panel_len + s_step + lane * 2] = gg[gg_off];
                bq[panel_len + s_step + lane * 2 + 1] = gg[gg_off + 1];
                for e in 0..32 {
                    bq[p_step + lane * 32 + e] = gg[gg_off + 2 + e] ^ 0x80;
                }
            }
        }
        let bq_stat = compare_standalone_matrix_vs_q8_0(
            "blk.0.attn_q.weight",
            &make_entry(StorageEncoding::Blockq8TetradU8F16, in_dim as u64, out_dim as u64),
            &bq,
            &gg,
            None,
        );
        assert_eq!(bq_stat.exact_u8, (in_dim * out_dim) as u64);
        assert_eq!(bq_stat.exact_scales, (out_dim * n_blocks) as u64);
        assert_eq!(bq_stat.max_dq, 0);
        assert!((bq_stat.dequant_cosine - 1.0).abs() < 1e-12);
    }

    #[test]
    fn compare_vs_q8_0_rowq8_computes_cosine_and_row_scale() {
        let in_dim = 64;
        let out_dim = 4;
        let n_blocks = in_dim / 32;
        let gg = build_q8_0_matrix(in_dim, out_dim);

        let panel_len = out_dim * n_blocks * 32;
        let mut rq = vec![0u8; panel_len + out_dim * 4];
        for lane in 0..4 {
            let mut max_abs = 0.0f64;
            for blk in 0..n_blocks {
                let gg_off = (lane * n_blocks + blk) * 34;
                let sb = f16_to_f32(u16::from_le_bytes([gg[gg_off], gg[gg_off + 1]])) as f64;
                for e in 0..32 {
                    let qb = (gg[gg_off + 2 + e] as i8) as f64;
                    max_abs = max_abs.max((qb * sb).abs());
                }
            }
            let sa = (max_abs / 127.0) as f32;
            rq[panel_len + lane * 4..panel_len + lane * 4 + 4].copy_from_slice(&sa.to_le_bytes());
            for blk in 0..n_blocks {
                let gg_off = (lane * n_blocks + blk) * 34;
                let sb = f16_to_f32(u16::from_le_bytes([gg[gg_off], gg[gg_off + 1]])) as f64;
                let p_off = blk * 128 + lane * 32;
                for e in 0..32 {
                    let wb = ((gg[gg_off + 2 + e] as i8) as f64) * sb;
                    let qi = (wb / (sa as f64)).round().clamp(-127.0, 127.0) as i32;
                    rq[p_off + e] = (qi + 128) as u8;
                }
            }
        }

        let rq_stat = compare_standalone_matrix_vs_q8_0(
            "blk.0.attn_q.weight",
            &make_entry(StorageEncoding::Rowq8TetradU8F32, in_dim as u64, out_dim as u64),
            &rq,
            &gg,
            None,
        );
        assert_eq!(rq_stat.scale_count, out_dim as u64);
        assert_eq!(rq_stat.exact_u8, (in_dim * out_dim) as u64);
        assert_eq!(rq_stat.max_dq, 0);
        assert!(rq_stat.dequant_cosine > 0.9999);
    }
}

