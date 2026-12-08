// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! # `geru-parity`: 5-Pillar Golden-Oracle Parity Harness
//!
//! Re-verifies `GeruEngine` against SHA-256 verified upstream HuggingFace Safetensors
//! Golden Oracles (`microsoft/harrier-oss-v1-0.6b`, `Qwen/Qwen3-Embedding-4B`, and
//! `Qwen/Qwen3-Embedding-8B`) in a single command.
//!
//! Evaluates 5 parity pillars:
//! 1. **Pillar 1 -- Tokenizer & Checksum Audit**: SHA-256 manifest verification + `GgufTokenizer`
//!    vs. HuggingFace `AutoTokenizer` exact match rate across all texts & adversarial edge cases,
//!    executing both **Token-ID-Locked** (`embed_batch_budgeted` / `embed_tokens`) and
//!    **End-to-End** (`embed_batch` / `embed`) pipelines.
//! 2. **Pillar 2 -- Stratified Geometric Fidelity & MRL**: Cosine similarity (`Mean`, `Std`, `p50`,
//!    `p05`, `p01`, `Min`), Angular error (degrees), unit-vector L2 RMSE, elementwise L_inf,
//!    and Matryoshka (`MRL`) dimension slices (`128, 256, 512, 1024, full`) across length & domain strata.
//! 3. **Pillar 3 -- MTEB `STSBenchmark` Human-Ground-Truth Evaluation**: Tie-aware Spearman rank
//!    correlation (`rho * 100`), Pearson (`r * 100`), `delta_Spearman` vs. Oracle,
//!    and full pairwise similarity matrix correlation & max drift.
//! 4. **Pillar 4 -- BEIR `SciFact` Retrieval & ANN Neighbor Agreement**: `nDCG@10`, `MRR@10`,
//!    `Recall@10`, `Recall@50` against human `qrels`, plus `Top-1 Exact Match`, `Top-10 Overlap`,
//!    and bidirectional `Self-Retrieval@1` against the HF Safetensors Oracle index.
//! 5. **Pillar 5 -- Fast CI Regression Gate**: Configurable pass/fail gates and optional `.f32` /
//!    `.json` artifact export for multi-lane ablation (`rowq8`, `q8_0`, `f16_native`).

#![deny(unsafe_op_in_unsafe_fn)]

use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{:08x}", word));
    }
    out
}

// Golden Oracle Schemas

#[derive(Debug, Deserialize)]
struct OracleManifest {
    model_id: String,
    upstream_commit_sha: String,
    dim: usize,
    num_texts: usize,
    #[allow(dead_code)]
    total_tokens: usize,
    primary_oracle_file: String,
    primary_oracle_dtype: String,
    primary_oracle_sha256: String,
    secondary_oracle_file: Option<String>,
    secondary_oracle_dtype: Option<String>,
    secondary_oracle_sha256: Option<String>,
    suite_spec_sha256: String,
}

#[derive(Debug, Deserialize)]
struct SuiteSpec {
    model_key: String,
    num_unique_texts: usize,
    texts: Vec<String>,
    text_roles: Vec<String>,
    hf_token_ids: Vec<Vec<u32>>,
    sanity_anchor: SanityAnchorSpec,
    pillar1_edge_cases: Vec<EdgeCaseItem>,
    pillar2_stratified: Vec<Pillar2Item>,
    #[serde(default)]
    pillar2_long_context: Vec<Pillar2Item>,
    pillar3_sts: Vec<StsPairItem>,
    pillar4_beir: BeirSpec,
}

#[derive(Debug, Deserialize)]
struct SanityAnchorSpec {
    query_indices: Vec<usize>,
    doc_indices: Vec<usize>,
    published_scores: Option<Vec<Vec<f64>>>,
}

#[derive(Debug, Deserialize)]
struct EdgeCaseItem {
    #[allow(dead_code)]
    id: String,
    category: String,
    text_idx: usize,
}

#[derive(Debug, Deserialize)]
struct Pillar2Item {
    #[allow(dead_code)]
    id: String,
    stratum: String,
    domain: String,
    #[allow(dead_code)]
    hf_tokens: usize,
    text_idx: usize,
}

#[derive(Debug, Deserialize)]
struct StsPairItem {
    #[allow(dead_code)]
    pair_id: String,
    score: f64,
    #[allow(dead_code)]
    quintile: usize,
    idx1: usize,
    idx2: usize,
}

#[derive(Debug, Deserialize)]
struct BeirQueryItem {
    query_id: String,
    text_idx: usize,
}

#[derive(Debug, Deserialize)]
struct BeirDocItem {
    doc_id: String,
    text_idx: usize,
}

#[derive(Debug, Deserialize)]
struct BeirSpec {
    queries: Vec<BeirQueryItem>,
    corpus: Vec<BeirDocItem>,
    qrels: HashMap<String, HashMap<String, i32>>,
}

// Output Report Schemas

#[derive(Debug, Clone, Serialize)]
struct TokenizerMismatchDetail {
    text_idx: usize,
    role: String,
    hf_len: usize,
    geru_len: usize,
    hf_first_diff_pos: usize,
    hf_slice: Vec<u32>,
    geru_slice: Vec<u32>,
    e2e_vs_oracle_cosine: f64,
    locked_vs_oracle_cosine: f64,
    text_preview: String,
}

#[derive(Debug, Clone, Serialize)]
struct TokenizerAuditSummary {
    total_texts: usize,
    exact_matches: usize,
    exact_match_rate_pct: f64,
    edge_case_total: usize,
    edge_case_exact_matches: usize,
    edge_case_match_rate_pct: f64,
    edge_category_rates: HashMap<String, (usize, usize, f64)>,
    mismatches_sample: Vec<TokenizerMismatchDetail>,
}

#[derive(Debug, Clone, Serialize)]
struct GeometrySummary {
    count: usize,
    cosine_mean: f64,
    cosine_std: f64,
    cosine_p50: f64,
    cosine_p05: f64,
    cosine_p01: f64,
    cosine_min: f64,
    angular_mean_deg: f64,
    angular_p99_deg: f64,
    angular_max_deg: f64,
    l2_mean: f64,
    l2_rmse: f64,
    linf_max: f64,
}

#[derive(Debug, Clone, Serialize)]
struct StsSummary {
    num_pairs: usize,
    oracle_spearman_x100: f64,
    geru_spearman_x100: f64,
    delta_spearman_x100: f64,
    oracle_pearson_x100: f64,
    geru_pearson_x100: f64,
    delta_pearson_x100: f64,
    pair_cos_spearman_x100: f64,
    pair_cos_pearson_x100: f64,
    pair_cos_mean_abs_drift: f64,
    pair_cos_max_abs_drift: f64,
    full_matrix_pearson_x100: f64,
    full_matrix_max_abs_drift: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BeirSummary {
    num_queries: usize,
    num_corpus: usize,
    oracle_ndcg_at_10: f64,
    geru_ndcg_at_10: f64,
    delta_ndcg_at_10: f64,
    oracle_mrr_at_10: f64,
    geru_mrr_at_10: f64,
    delta_mrr_at_10: f64,
    oracle_recall_at_10: f64,
    geru_recall_at_10: f64,
    oracle_recall_at_50: f64,
    geru_recall_at_50: f64,
    top1_exact_neighbor_match_pct: f64,
    top10_ann_overlap_pct: f64,
    corpus_self_retrieval_at_1_geru_to_oracle_pct: f64,
    corpus_self_retrieval_at_1_oracle_to_geru_pct: f64,
    all442_self_retrieval_at_1_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RawVectorHealth {
    count: usize,
    non_finite_count: usize,
    min_norm: f64,
    max_norm: f64,
    max_unit_norm_err: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ModeEvaluation {
    mode_name: String,
    exec_seconds: f64,
    raw_health: RawVectorHealth,
    overall_all_442: GeometrySummary,
    pillar1_edge_cases_geometry: GeometrySummary,
    pillar2_overall: GeometrySummary,
    long_context_geometry: Option<GeometrySummary>,
    pillar2_by_stratum: HashMap<String, GeometrySummary>,
    pillar2_by_domain: HashMap<String, GeometrySummary>,
    mrl_dimensions: Vec<(usize, GeometrySummary)>,
    pillar3_sts: StsSummary,
    pillar4_beir: BeirSummary,
    sanity_matrix: Vec<Vec<f64>>,
    sanity_max_diff_vs_published: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct FullModelParityReport {
    geru_version: String,
    model_id: String,
    model_key: String,
    gguf_path: String,
    lane: String,
    backend: String,
    gpu_device: Option<String>,
    peak_vram_mib: Option<f64>,
    threads: usize,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    subset_mode: String,
    evaluated_indices: Option<Vec<usize>>,
    upstream_commit_sha: String,
    oracle_dtype: String,
    oracle_sha256_verified: bool,
    suite_spec_sha256_verified: bool,
    engine_open_ms: f64,
    single_vs_batch_p2_check: Option<GeometrySummary>,
    single_doc_raw_health: Option<RawVectorHealth>,
    single_doc_vs_oracle: Option<GeometrySummary>,
    single_doc_vs_b1_batch: Option<GeometrySummary>,
    single_doc_vs_batch: Option<GeometrySummary>,
    pillar1_tokenizer_audit: TokenizerAuditSummary,
    token_id_locked: ModeEvaluation,
    end_to_end: ModeEvaluation,
    gates_passed: bool,
    gate_notes: Vec<String>,
}

// Statistical & Information Retrieval Math Helpers

fn l2_normalize_slice(v: &[f32]) -> Vec<f64> {
    let mut sum_sq = 0.0f64;
    for &x in v {
        let xf = x as f64;
        sum_sq += xf * xf;
    }
    let inv = if sum_sq > 0.0 {
        1.0 / sum_sq.sqrt()
    } else {
        0.0
    };
    v.iter().map(|&x| (x as f64) * inv).collect()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn anchor_delta_and_min_cos(
    batch_a: &[geru_rt::embedding::MultiResEmbedding],
    single_a: &geru_rt::embedding::MultiResEmbedding,
    batch_b: &[geru_rt::embedding::MultiResEmbedding],
    single_b: &geru_rt::embedding::MultiResEmbedding,
) -> (f32, f64, f64) {
    let mut max_delta = 0.0f32;
    let mut min_cos = 1.0f64;
    let mut cos_sum = 0.0f64;
    let mut count = 0usize;
    for (ea, eb) in batch_a
        .iter()
        .zip(batch_b.iter())
        .chain(std::iter::once((single_a, single_b)))
    {
        for (&a, &b) in ea.fp32.iter().zip(eb.fp32.iter()) {
            max_delta = max_delta.max((a - b).abs());
        }
        let ua = l2_normalize_slice(&ea.fp32);
        let ub = l2_normalize_slice(&eb.fp32);
        let cos = dot_f64(&ua, &ub).clamp(-1.0, 1.0);
        min_cos = min_cos.min(cos);
        cos_sum += cos;
        count += 1;
    }
    let mean_cos = if count > 0 { cos_sum / count as f64 } else { 1.0 };
    (max_delta, min_cos, mean_cos)
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, val);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn compute_geometry(
    oracle_rows: &[Vec<f32>],
    cand_rows: &[Vec<f32>],
    indices: &[usize],
    mrl_dim: usize,
) -> GeometrySummary {
    let n = indices.len();
    if n == 0 {
        return GeometrySummary {
            count: 0,
            cosine_mean: 0.0,
            cosine_std: 0.0,
            cosine_p50: 0.0,
            cosine_p05: 0.0,
            cosine_p01: 0.0,
            cosine_min: 0.0,
            angular_mean_deg: 0.0,
            angular_p99_deg: 0.0,
            angular_max_deg: 0.0,
            l2_mean: 0.0,
            l2_rmse: 0.0,
            linf_max: 0.0,
        };
    }

    let mut cosines = Vec::with_capacity(n);
    let mut angles = Vec::with_capacity(n);
    let mut l2s = Vec::with_capacity(n);
    let mut l2_sq_sum = 0.0f64;
    let mut linf_max = 0.0f64;

    for &idx in indices {
        let d = mrl_dim.min(oracle_rows[idx].len()).min(cand_rows[idx].len());
        let u = l2_normalize_slice(&oracle_rows[idx][..d]);
        let v = l2_normalize_slice(&cand_rows[idx][..d]);

        let cos = dot_f64(&u, &v);
        let clipped = cos.clamp(-1.0, 1.0);
        let deg = clipped.acos() * (180.0 / std::f64::consts::PI);

        let mut dist_sq = 0.0f64;
        for (&ui, &vi) in u.iter().zip(v.iter()) {
            let diff = (ui - vi).abs();
            if diff > linf_max {
                linf_max = diff;
            }
            dist_sq += diff * diff;
        }
        cosines.push(cos);
        angles.push(deg);
        l2s.push(dist_sq.sqrt());
        l2_sq_sum += dist_sq;
    }

    let cos_mean = cosines.iter().sum::<f64>() / (n as f64);
    let cos_var = if n > 1 {
        cosines
            .iter()
            .map(|&c| (c - cos_mean) * (c - cos_mean))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };

    let mut cos_sorted = cosines.clone();
    cos_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut ang_sorted = angles.clone();
    ang_sorted.sort_by(|a, b| a.total_cmp(b));

    GeometrySummary {
        count: n,
        cosine_mean: cos_mean,
        cosine_std: cos_var.sqrt(),
        cosine_p50: percentile_sorted(&cos_sorted, 50.0),
        cosine_p05: percentile_sorted(&cos_sorted, 5.0),
        cosine_p01: percentile_sorted(&cos_sorted, 1.0),
        cosine_min: cos_sorted[0],
        angular_mean_deg: angles.iter().sum::<f64>() / (n as f64),
        angular_p99_deg: percentile_sorted(&ang_sorted, 99.0),
        angular_max_deg: *ang_sorted.last().unwrap_or(&0.0),
        l2_mean: l2s.iter().sum::<f64>() / (n as f64),
        l2_rmse: (l2_sq_sum / (n as f64)).sqrt(),
        linf_max,
    }
}

fn check_raw_vector_health(rows: &[Vec<f32>], indices: &[usize]) -> RawVectorHealth {
    if indices.is_empty() {
        return RawVectorHealth {
            count: 0,
            non_finite_count: 0,
            min_norm: 0.0,
            max_norm: 0.0,
            max_unit_norm_err: 0.0,
        };
    }

    let mut non_finite_count = 0usize;
    let mut finite_count = 0usize;
    let mut min_norm = f64::INFINITY;
    let mut max_norm = f64::NEG_INFINITY;
    let mut max_unit_norm_err = 0.0f64;

    for &idx in indices {
        let row = &rows[idx];
        let all_finite = row.iter().all(|x| x.is_finite());
        let sum_sq: f64 = row
            .iter()
            .map(|&x| {
                let xf = x as f64;
                xf * xf
            })
            .sum();
        let norm = sum_sq.sqrt();
        if !all_finite || !norm.is_finite() {
            non_finite_count += 1;
            continue;
        }
        finite_count += 1;
        if norm < min_norm {
            min_norm = norm;
        }
        if norm > max_norm {
            max_norm = norm;
        }
        let err = (norm - 1.0).abs();
        if err > max_unit_norm_err {
            max_unit_norm_err = err;
        }
    }

    if finite_count == 0 {
        min_norm = 0.0;
        max_norm = 0.0;
        max_unit_norm_err = 0.0;
    }

    RawVectorHealth {
        count: indices.len(),
        non_finite_count,
        min_norm,
        max_norm,
        max_unit_norm_err,
    }
}

fn raw_health_passes_gate(health: &RawVectorHealth) -> bool {
    health.non_finite_count == 0
        && health.max_unit_norm_err.is_finite()
        && health.max_unit_norm_err <= 1e-3
}

fn cross_regime_floor_for_dim(dim: usize) -> f64 {
    if dim < 2048 {
        0.9990
    } else {
        0.9975
    }
}

fn evaluate_geometry_gates(
    label: &str,
    geom: &GeometrySummary,
    mean_floor: f64,
    p01_floor: Option<f64>,
    min_floor: f64,
) -> (bool, Vec<String>) {
    let mut ok = true;
    let mut notes = Vec::new();

    if !geom.cosine_mean.is_finite() || geom.cosine_mean < mean_floor {
        ok = false;
        notes.push(format!(
            "FAIL: {} mean cosine {:.6} < {:.4} floor",
            label, geom.cosine_mean, mean_floor
        ));
    } else {
        notes.push(format!(
            "PASS: {} mean cosine = {:.6} >= {:.4} floor",
            label, geom.cosine_mean, mean_floor
        ));
    }

    if let Some(p01_f) = p01_floor {
        if !geom.cosine_p01.is_finite() || geom.cosine_p01 < p01_f {
            ok = false;
            notes.push(format!(
                "FAIL: {} p01 cosine {:.6} < {:.4} tail floor",
                label, geom.cosine_p01, p01_f
            ));
        } else {
            notes.push(format!(
                "PASS: {} p01 cosine = {:.6} >= {:.4} tail floor",
                label, geom.cosine_p01, p01_f
            ));
        }
    }

    if !geom.cosine_min.is_finite() || geom.cosine_min < min_floor {
        ok = false;
        notes.push(format!(
            "FAIL: {} min cosine {:.6} < {:.4} tail floor",
            label, geom.cosine_min, min_floor
        ));
    } else {
        notes.push(format!(
            "PASS: {} min cosine = {:.6} >= {:.4} tail floor",
            label, geom.cosine_min, min_floor
        ));
    }

    (ok, notes)
}

fn build_single_doc_slice(
    spec: &SuiteSpec,
    eval_list: &[usize],
    single_doc_full: bool,
) -> Vec<usize> {
    if single_doc_full {
        let mut out = eval_list.to_vec();
        out.sort_unstable();
        out.dedup();
        return out;
    }

    let eval_set: HashSet<usize> = eval_list.iter().copied().collect();
    let mut set: HashSet<usize> = HashSet::new();

    for &idx in &spec.sanity_anchor.query_indices {
        if eval_set.contains(&idx) {
            set.insert(idx);
        }
    }
    for &idx in &spec.sanity_anchor.doc_indices {
        if eval_set.contains(&idx) {
            set.insert(idx);
        }
    }

    let mut seen_cats: HashSet<&str> = HashSet::new();
    for ec in &spec.pillar1_edge_cases {
        if eval_set.contains(&ec.text_idx) && seen_cats.insert(ec.category.as_str()) {
            set.insert(ec.text_idx);
        }
    }

    let mut seen_strata: HashSet<&str> = HashSet::new();
    for p2 in &spec.pillar2_stratified {
        if eval_set.contains(&p2.text_idx) && seen_strata.insert(p2.stratum.as_str()) {
            set.insert(p2.text_idx);
        }
    }

    for p2lc in &spec.pillar2_long_context {
        if eval_set.contains(&p2lc.text_idx) {
            set.insert(p2lc.text_idx);
        }
    }

    let mut out: Vec<usize> = set.into_iter().collect();
    out.sort_unstable();
    out
}

fn parse_jsonl_line(line: &str) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("Invalid JSONL line: {}", e))?;
    match val {
        serde_json::Value::String(s) => Ok(s),
        serde_json::Value::Object(mut map) => match map.remove("text") {
            Some(serde_json::Value::String(s)) => Ok(s),
            Some(_) => Err("JSONL object field 'text' must be a string".to_string()),
            None => Err("JSONL object missing required string field 'text'".to_string()),
        },
        _ => Err("JSONL line must be a JSON string or an object with a 'text' field".to_string()),
    }
}

fn truncate_tokens_preserve_eos(
    tokens: Vec<u32>,
    max_tokens: usize,
    eos_token_id: u32,
) -> (Vec<u32>, bool) {
    if tokens.len() <= max_tokens {
        return (tokens, false);
    }
    if max_tokens == 0 {
        return (Vec::new(), true);
    }
    let mut out = Vec::with_capacity(max_tokens);
    out.extend_from_slice(&tokens[..max_tokens - 1]);
    out.push(eos_token_id);
    (out, true)
}

fn pearson_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mx = x[..n].iter().sum::<f64>() / (n as f64);
    let my = y[..n].iter().sum::<f64>() / (n as f64);
    let (mut num, mut dx2, mut dy2) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom > 0.0 {
        num / denom
    } else {
        0.0
    }
}

/// Tie-aware average-rank (midrank) transformation matching `scipy.stats.rankdata(..., method='average')`.
fn midranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));

    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]] == vals[order[i]] {
            j += 1;
        }
        // 1-based average rank of [i..j] is (i + 1 + j) / 2.0
        let avg_rank = ((i + 1 + j) as f64) * 0.5;
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn spearman_corr(x: &[f64], y: &[f64]) -> f64 {
    let rx = midranks(x);
    let ry = midranks(y);
    pearson_corr(&rx, &ry)
}

fn evaluate_sts(
    oracle_unit: &[Vec<f64>],
    cand_unit: &[Vec<f64>],
    sts_pairs: &[StsPairItem],
) -> StsSummary {
    let mut human = Vec::with_capacity(sts_pairs.len());
    let mut oracle_cos = Vec::with_capacity(sts_pairs.len());
    let mut cand_cos = Vec::with_capacity(sts_pairs.len());
    let mut unique_sts_set = HashSet::new();

    let mut pair_abs_drift_sum = 0.0f64;
    let mut pair_max_drift = 0.0f64;

    for p in sts_pairs {
        human.push(p.score);
        let oc = dot_f64(&oracle_unit[p.idx1], &oracle_unit[p.idx2]);
        let cc = dot_f64(&cand_unit[p.idx1], &cand_unit[p.idx2]);
        let drift = (oc - cc).abs();
        pair_abs_drift_sum += drift;
        if drift > pair_max_drift {
            pair_max_drift = drift;
        }
        oracle_cos.push(oc);
        cand_cos.push(cc);
        unique_sts_set.insert(p.idx1);
        unique_sts_set.insert(p.idx2);
    }

    let mut uniq_idxs: Vec<usize> = unique_sts_set.into_iter().collect();
    uniq_idxs.sort_unstable();
    let m = uniq_idxs.len();
    let mut mat_oracle = Vec::with_capacity(m * (m.saturating_sub(1)) / 2);
    let mut mat_cand = Vec::with_capacity(m * (m.saturating_sub(1)) / 2);
    let mut full_max_drift = 0.0f64;
    for a in 0..m {
        for b in (a + 1)..m {
            let ia = uniq_idxs[a];
            let ib = uniq_idxs[b];
            let oc = dot_f64(&oracle_unit[ia], &oracle_unit[ib]);
            let cc = dot_f64(&cand_unit[ia], &cand_unit[ib]);
            let d = (oc - cc).abs();
            if d > full_max_drift {
                full_max_drift = d;
            }
            mat_oracle.push(oc);
            mat_cand.push(cc);
        }
    }

    let o_sp = spearman_corr(&oracle_cos, &human) * 100.0;
    let g_sp = spearman_corr(&cand_cos, &human) * 100.0;
    let o_pe = pearson_corr(&oracle_cos, &human) * 100.0;
    let g_pe = pearson_corr(&cand_cos, &human) * 100.0;

    StsSummary {
        num_pairs: sts_pairs.len(),
        oracle_spearman_x100: o_sp,
        geru_spearman_x100: g_sp,
        delta_spearman_x100: g_sp - o_sp,
        oracle_pearson_x100: o_pe,
        geru_pearson_x100: g_pe,
        delta_pearson_x100: g_pe - o_pe,
        pair_cos_spearman_x100: spearman_corr(&oracle_cos, &cand_cos) * 100.0,
        pair_cos_pearson_x100: pearson_corr(&oracle_cos, &cand_cos) * 100.0,
        pair_cos_mean_abs_drift: pair_abs_drift_sum / (sts_pairs.len().max(1) as f64),
        pair_cos_max_abs_drift: pair_max_drift,
        full_matrix_pearson_x100: pearson_corr(&mat_oracle, &mat_cand) * 100.0,
        full_matrix_max_abs_drift: full_max_drift,
    }
}

fn rank_corpus_for_query(q_vec: &[f64], corpus: &[(&str, &[f64])]) -> Vec<usize> {
    let mut scored: Vec<(usize, f64)> = corpus
        .iter()
        .enumerate()
        .map(|(i, (_, d_vec))| (i, dot_f64(q_vec, d_vec)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().map(|(i, _)| i).collect()
}

fn ir_metrics_for_rankings(
    rankings: &[Vec<usize>],
    queries: &[BeirQueryItem],
    corpus: &[BeirDocItem],
    qrels: &HashMap<String, HashMap<String, i32>>,
) -> (f64, f64, f64, f64) {
    let mut ndcg10_sum = 0.0f64;
    let mut mrr10_sum = 0.0f64;
    let mut rec10_sum = 0.0f64;
    let mut rec50_sum = 0.0f64;
    let n_q = queries.len().max(1) as f64;

    for (q_idx, q) in queries.iter().enumerate() {
        let Some(rel_map) = qrels.get(&q.query_id) else {
            continue;
        };
        let ranked = &rankings[q_idx];

        // DCG@10 & IDCG@10
        let mut dcg10 = 0.0f64;
        for (rank_pos, &c_idx) in ranked.iter().take(10).enumerate() {
            let rel = *rel_map.get(&corpus[c_idx].doc_id).unwrap_or(&0);
            if rel > 0 {
                let gain = ((1u32 << (rel as u32)) - 1) as f64;
                dcg10 += gain / ((rank_pos + 2) as f64).log2();
            }
        }
        let mut ideal_rels: Vec<i32> = rel_map.values().copied().filter(|&r| r > 0).collect();
        ideal_rels.sort_by(|a, b| b.cmp(a));
        let mut idcg10 = 0.0f64;
        for (rank_pos, rel) in ideal_rels.iter().take(10).enumerate() {
            let gain = ((1u32 << (*rel as u32)) - 1) as f64;
            idcg10 += gain / ((rank_pos + 2) as f64).log2();
        }
        if idcg10 > 0.0 {
            ndcg10_sum += dcg10 / idcg10;
        }

        // MRR@10
        for (rank_pos, &c_idx) in ranked.iter().take(10).enumerate() {
            if *rel_map.get(&corpus[c_idx].doc_id).unwrap_or(&0) > 0 {
                mrr10_sum += 1.0 / ((rank_pos + 1) as f64);
                break;
            }
        }

        // Recall@10 and Recall@50
        let total_pos = ideal_rels.len().max(1) as f64;
        let hits10 = ranked
            .iter()
            .take(10)
            .filter(|&&c_idx| *rel_map.get(&corpus[c_idx].doc_id).unwrap_or(&0) > 0)
            .count() as f64;
        let hits50 = ranked
            .iter()
            .take(50)
            .filter(|&&c_idx| *rel_map.get(&corpus[c_idx].doc_id).unwrap_or(&0) > 0)
            .count() as f64;
        rec10_sum += hits10 / total_pos;
        rec50_sum += hits50 / total_pos;
    }

    (
        ndcg10_sum / n_q,
        mrr10_sum / n_q,
        rec10_sum / n_q,
        rec50_sum / n_q,
    )
}

fn self_retrieval_at_1(queries: &[&[f64]], index: &[&[f64]]) -> f64 {
    let n = queries.len().min(index.len());
    if n == 0 {
        return 0.0;
    }
    let mut hits = 0usize;
    for i in 0..n {
        let mut best_j = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (j, target) in index.iter().enumerate() {
            let s = dot_f64(queries[i], target);
            if s > best_s {
                best_s = s;
                best_j = j;
            }
        }
        if best_j == i {
            hits += 1;
        }
    }
    (hits as f64) * 100.0 / (n as f64)
}

fn evaluate_beir(
    oracle_unit: &[Vec<f64>],
    cand_unit: &[Vec<f64>],
    beir: &BeirSpec,
) -> BeirSummary {
    let oracle_corpus: Vec<(&str, &[f64])> = beir
        .corpus
        .iter()
        .map(|d| (d.doc_id.as_str(), oracle_unit[d.text_idx].as_slice()))
        .collect();
    let cand_corpus: Vec<(&str, &[f64])> = beir
        .corpus
        .iter()
        .map(|d| (d.doc_id.as_str(), cand_unit[d.text_idx].as_slice()))
        .collect();

    let oracle_rankings: Vec<Vec<usize>> = beir
        .queries
        .iter()
        .map(|q| rank_corpus_for_query(&oracle_unit[q.text_idx], &oracle_corpus))
        .collect();
    let cand_rankings: Vec<Vec<usize>> = beir
        .queries
        .iter()
        .map(|q| rank_corpus_for_query(&cand_unit[q.text_idx], &cand_corpus))
        .collect();

    let (o_ndcg10, o_mrr10, o_rec10, o_rec50) =
        ir_metrics_for_rankings(&oracle_rankings, &beir.queries, &beir.corpus, &beir.qrels);
    let (g_ndcg10, g_mrr10, g_rec10, g_rec50) =
        ir_metrics_for_rankings(&cand_rankings, &beir.queries, &beir.corpus, &beir.qrels);

    let mut top1_matches = 0usize;
    let mut top10_overlap_sum = 0.0f64;
    for (o_rk, g_rk) in oracle_rankings.iter().zip(cand_rankings.iter()) {
        if o_rk.first() == g_rk.first() {
            top1_matches += 1;
        }
        let o_top10: HashSet<usize> = o_rk.iter().take(10).copied().collect();
        let overlap = g_rk.iter().take(10).filter(|idx| o_top10.contains(idx)).count();
        top10_overlap_sum += (overlap as f64) / 10.0;
    }

    let n_q = beir.queries.len().max(1) as f64;
    let o_corp_vecs: Vec<&[f64]> = beir.corpus.iter().map(|d| oracle_unit[d.text_idx].as_slice()).collect();
    let g_corp_vecs: Vec<&[f64]> = beir.corpus.iter().map(|d| cand_unit[d.text_idx].as_slice()).collect();

    let o_all_vecs: Vec<&[f64]> = oracle_unit.iter().map(|v| v.as_slice()).collect();
    let g_all_vecs: Vec<&[f64]> = cand_unit.iter().map(|v| v.as_slice()).collect();

    BeirSummary {
        num_queries: beir.queries.len(),
        num_corpus: beir.corpus.len(),
        oracle_ndcg_at_10: o_ndcg10,
        geru_ndcg_at_10: g_ndcg10,
        delta_ndcg_at_10: g_ndcg10 - o_ndcg10,
        oracle_mrr_at_10: o_mrr10,
        geru_mrr_at_10: g_mrr10,
        delta_mrr_at_10: g_mrr10 - o_mrr10,
        oracle_recall_at_10: o_rec10,
        geru_recall_at_10: g_rec10,
        oracle_recall_at_50: o_rec50,
        geru_recall_at_50: g_rec50,
        top1_exact_neighbor_match_pct: (top1_matches as f64) * 100.0 / n_q,
        top10_ann_overlap_pct: top10_overlap_sum * 100.0 / n_q,
        corpus_self_retrieval_at_1_geru_to_oracle_pct: self_retrieval_at_1(&g_corp_vecs, &o_corp_vecs),
        corpus_self_retrieval_at_1_oracle_to_geru_pct: self_retrieval_at_1(&o_corp_vecs, &g_corp_vecs),
        all442_self_retrieval_at_1_pct: self_retrieval_at_1(&g_all_vecs, &o_all_vecs),
    }
}

fn build_subset_indices(spec: &SuiteSpec, subset_mode: &str) -> Option<Vec<usize>> {
    match subset_mode {
        "full" => None,
        "ablation" => {
            let mut set: HashSet<usize> = HashSet::new();
            for &idx in &spec.sanity_anchor.query_indices {
                set.insert(idx);
            }
            for &idx in &spec.sanity_anchor.doc_indices {
                set.insert(idx);
            }
            for ec in &spec.pillar1_edge_cases {
                set.insert(ec.text_idx);
            }
            for p2 in &spec.pillar2_stratified {
                set.insert(p2.text_idx);
            }
            for p2lc in &spec.pillar2_long_context {
                set.insert(p2lc.text_idx);
            }
            // 6 pairs per quintile = 30 stratified STS pairs (60 texts)
            let mut q_counts = [0usize; 5];
            for pair in &spec.pillar3_sts {
                let q = pair.quintile.min(4);
                if q_counts[q] < 6 {
                    q_counts[q] += 1;
                    set.insert(pair.idx1);
                    set.insert(pair.idx2);
                }
            }
            let mut out: Vec<usize> = set.into_iter().collect();
            out.sort_unstable();
            Some(out)
        }
        "quick" => {
            let mut set: HashSet<usize> = HashSet::new();
            for &idx in &spec.sanity_anchor.query_indices {
                set.insert(idx);
            }
            for &idx in &spec.sanity_anchor.doc_indices {
                set.insert(idx);
            }
            // 1 adversarial edge case per category (6 categories)
            let mut seen_cats: HashSet<&str> = HashSet::new();
            for ec in &spec.pillar1_edge_cases {
                if seen_cats.insert(ec.category.as_str()) {
                    set.insert(ec.text_idx);
                }
            }
            // 1 item per length stratum (short, medium, long)
            let mut seen_strata: HashSet<&str> = HashSet::new();
            for p2 in &spec.pillar2_stratified {
                if seen_strata.insert(p2.stratum.as_str()) {
                    set.insert(p2.text_idx);
                }
            }
            // 1 STS pair per quintile = 5 pairs (10 texts) spanning human scores 0.0..5.0
            let mut q_counts = [0usize; 5];
            for pair in &spec.pillar3_sts {
                let q = pair.quintile.min(4);
                if q_counts[q] < 1 {
                    q_counts[q] += 1;
                    set.insert(pair.idx1);
                    set.insert(pair.idx2);
                }
            }
            let mut out: Vec<usize> = set.into_iter().collect();
            out.sort_unstable();
            Some(out)
        }
        _ => None,
    }
}

fn evaluate_mode(
    mode_name: &str,
    exec_seconds: f64,
    dim: usize,
    spec: &SuiteSpec,
    oracle_rows: &[Vec<f32>],
    cand_rows: &[Vec<f32>],
    active_subset: Option<&HashSet<usize>>,
) -> ModeEvaluation {
    let n = oracle_rows.len();
    let all_indices: Vec<usize> = match active_subset {
        None => (0..n).collect(),
        Some(set) => {
            let mut v: Vec<usize> = set.iter().copied().collect();
            v.sort_unstable();
            v
        }
    };
    let raw_health = check_raw_vector_health(cand_rows, &all_indices);
    let overall_all_442 = compute_geometry(oracle_rows, cand_rows, &all_indices, dim);

    let edge_indices: Vec<usize> = spec
        .pillar1_edge_cases
        .iter()
        .map(|e| e.text_idx)
        .filter(|idx| active_subset.is_none_or(|s| s.contains(idx)))
        .collect();
    let pillar1_edge_cases_geometry = compute_geometry(oracle_rows, cand_rows, &edge_indices, dim);

    let p2_all_indices: Vec<usize> = spec
        .pillar2_stratified
        .iter()
        .map(|p| p.text_idx)
        .filter(|idx| active_subset.is_none_or(|s| s.contains(idx)))
        .collect();
    let pillar2_overall = compute_geometry(oracle_rows, cand_rows, &p2_all_indices, dim);

    let lc_indices: Vec<usize> = spec
        .pillar2_long_context
        .iter()
        .map(|p| p.text_idx)
        .filter(|idx| active_subset.is_none_or(|s| s.contains(idx)))
        .collect();
    let long_context_geometry = if lc_indices.is_empty() {
        None
    } else {
        Some(compute_geometry(oracle_rows, cand_rows, &lc_indices, dim))
    };

    let mut by_stratum_idxs: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_domain_idxs: HashMap<String, Vec<usize>> = HashMap::new();
    for item in &spec.pillar2_stratified {
        if active_subset.is_some_and(|s| !s.contains(&item.text_idx)) {
            continue;
        }
        by_stratum_idxs
            .entry(item.stratum.clone())
            .or_default()
            .push(item.text_idx);
        by_domain_idxs
            .entry(item.domain.clone())
            .or_default()
            .push(item.text_idx);
    }

    let mut pillar2_by_stratum = HashMap::new();
    for (k, idxs) in by_stratum_idxs {
        pillar2_by_stratum.insert(k, compute_geometry(oracle_rows, cand_rows, &idxs, dim));
    }
    let mut pillar2_by_domain = HashMap::new();
    for (k, idxs) in by_domain_idxs {
        pillar2_by_domain.insert(k, compute_geometry(oracle_rows, cand_rows, &idxs, dim));
    }

    let mut mrl_dims: Vec<usize> = vec![128, 256, 512, 1024, 2048]
        .into_iter()
        .filter(|&d| d < dim)
        .collect();
    mrl_dims.push(dim);
    let mrl_dimensions: Vec<(usize, GeometrySummary)> = mrl_dims
        .into_iter()
        .map(|d_mrl| (d_mrl, compute_geometry(oracle_rows, cand_rows, &p2_all_indices, d_mrl)))
        .collect();

    let oracle_unit: Vec<Vec<f64>> = oracle_rows.iter().map(|r| l2_normalize_slice(r)).collect();
    let cand_unit: Vec<Vec<f64>> = cand_rows.iter().map(|r| l2_normalize_slice(r)).collect();

    let active_sts: Vec<StsPairItem> = spec
        .pillar3_sts
        .iter()
        .filter(|p| active_subset.is_none_or(|s| s.contains(&p.idx1) && s.contains(&p.idx2)))
        .map(|p| StsPairItem {
            pair_id: p.pair_id.clone(),
            score: p.score,
            quintile: p.quintile,
            idx1: p.idx1,
            idx2: p.idx2,
        })
        .collect();
    let pillar3_sts = evaluate_sts(&oracle_unit, &cand_unit, &active_sts);

    let has_full_beir = active_subset.is_none_or(|s| {
        spec.pillar4_beir.queries.iter().all(|q| s.contains(&q.text_idx))
            && spec.pillar4_beir.corpus.iter().all(|d| s.contains(&d.text_idx))
    });
    let pillar4_beir = if has_full_beir {
        evaluate_beir(&oracle_unit, &cand_unit, &spec.pillar4_beir)
    } else {
        let o_sub: Vec<&[f64]> = all_indices.iter().map(|&i| oracle_unit[i].as_slice()).collect();
        let g_sub: Vec<&[f64]> = all_indices.iter().map(|&i| cand_unit[i].as_slice()).collect();
        BeirSummary {
            num_queries: 0,
            num_corpus: 0,
            oracle_ndcg_at_10: 0.0,
            geru_ndcg_at_10: 0.0,
            delta_ndcg_at_10: 0.0,
            oracle_mrr_at_10: 0.0,
            geru_mrr_at_10: 0.0,
            delta_mrr_at_10: 0.0,
            oracle_recall_at_10: 0.0,
            geru_recall_at_10: 0.0,
            oracle_recall_at_50: 0.0,
            geru_recall_at_50: 0.0,
            top1_exact_neighbor_match_pct: 0.0,
            top10_ann_overlap_pct: 0.0,
            corpus_self_retrieval_at_1_geru_to_oracle_pct: 0.0,
            corpus_self_retrieval_at_1_oracle_to_geru_pct: 0.0,
            all442_self_retrieval_at_1_pct: self_retrieval_at_1(&g_sub, &o_sub),
        }
    };

    let mut sanity_matrix = Vec::new();
    for &qi in &spec.sanity_anchor.query_indices {
        let mut row = Vec::new();
        for &di in &spec.sanity_anchor.doc_indices {
            row.push(dot_f64(&cand_unit[qi], &cand_unit[di]));
        }
        sanity_matrix.push(row);
    }
    let sanity_max_diff_vs_published = spec.sanity_anchor.published_scores.as_ref().map(|pub_mat| {
        let mut max_d = 0.0f64;
        for (r1, r2) in sanity_matrix.iter().zip(pub_mat.iter()) {
            for (&a, &b) in r1.iter().zip(r2.iter()) {
                let d = (a - b).abs();
                if d > max_d {
                    max_d = d;
                }
            }
        }
        max_d
    });

    ModeEvaluation {
        mode_name: mode_name.to_string(),
        exec_seconds,
        raw_health,
        overall_all_442,
        pillar1_edge_cases_geometry,
        pillar2_overall,
        long_context_geometry,
        pillar2_by_stratum,
        pillar2_by_domain,
        mrl_dimensions,
        pillar3_sts,
        pillar4_beir,
        sanity_matrix,
        sanity_max_diff_vs_published,
    }
}

// Binary Float32 I/O

fn read_f32_matrix(bytes: &[u8], rows: usize, dim: usize) -> Result<Vec<Vec<f32>>, String> {
    let expected = rows * dim * 4;
    if bytes.len() != expected {
        return Err(format!(
            "Oracle .f32 byte length mismatch: got {}, expected {} ({}x{})",
            bytes.len(),
            expected,
            rows,
            dim
        ));
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = Vec::with_capacity(dim);
        let base = r * dim * 4;
        for c in 0..dim {
            let off = base + c * 4;
            let val = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            row.push(val);
        }
        out.push(row);
    }
    Ok(out)
}

fn write_f32_matrix(path: &Path, mat: &[Vec<f32>]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let total_elems: usize = mat.iter().map(|r| r.len()).sum();
    let mut buf = Vec::with_capacity(total_elems * 4);
    for row in mat {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, buf)
}

// Model Parity Execution

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerSelection {
    Auto,
    Standalone,
    Gguf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OracleDtypeSelection {
    Bf16,
    Primary,
    Fp32,
}

impl OracleDtypeSelection {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "primary" => Ok(Self::Primary),
            "fp32" | "float32" | "f32" => Ok(Self::Fp32),
            other => Err(format!(
                "Unsupported --oracle-dtype '{}': expected bf16, primary, or fp32",
                other
            )),
        }
    }
}

fn select_oracle_artifact<'a>(
    manifest: &'a OracleManifest,
    sel: OracleDtypeSelection,
) -> Result<(&'a str, &'a str, &'a str), String> {
    let matches_bf16 = |dtype: &str, file: &str| {
        let d = dtype.to_ascii_lowercase();
        let f = file.to_ascii_lowercase();
        d.contains("bfloat16") || f.contains("bf16")
    };
    let matches_fp32 = |dtype: &str, file: &str| {
        let d = dtype.to_ascii_lowercase();
        let f = file.to_ascii_lowercase();
        d.contains("float32") || f.contains("fp32")
    };

    let primary = (
        manifest.primary_oracle_file.as_str(),
        manifest.primary_oracle_dtype.as_str(),
        manifest.primary_oracle_sha256.as_str(),
    );
    let secondary = match (
        manifest.secondary_oracle_file.as_deref(),
        manifest.secondary_oracle_dtype.as_deref(),
        manifest.secondary_oracle_sha256.as_deref(),
    ) {
        (Some(f), Some(d), Some(s)) => Some((f, d, s)),
        _ => None,
    };

    match sel {
        OracleDtypeSelection::Primary => Ok(primary),
        OracleDtypeSelection::Bf16 => {
            if matches_bf16(primary.1, primary.0) {
                Ok(primary)
            } else if let Some(sec) = secondary.filter(|s| matches_bf16(s.1, s.0)) {
                Ok(sec)
            } else {
                Ok(primary)
            }
        }
        OracleDtypeSelection::Fp32 => {
            if matches_fp32(primary.1, primary.0) {
                Ok(primary)
            } else if let Some(sec) = secondary.filter(|s| matches_fp32(s.1, s.0)) {
                Ok(sec)
            } else {
                Err(format!(
                    "Model manifest for '{}' does not contain an fp32 oracle artifact",
                    manifest.model_id
                ))
            }
        }
    }
}

fn validate_container_selection(
    path: &Path,
    container_selection: ContainerSelection,
) -> Result<(), Box<dyn std::error::Error>> {
    match container_selection {
        ContainerSelection::Standalone => {
            use std::io::Read;
            let mut magic = [0u8; 8];
            let mut f = geru_rt::fs_util::exclusive_read_open(path)?;
            f.read_exact(&mut magic)?;
            if magic != geru_format::HEADER_MAGIC {
                return Err(format!(
                    "--standalone requires a standalone .geru (v0.1) container, got '{}'",
                    path.display()
                )
                .into());
            }
        }
        ContainerSelection::Gguf => {
            use std::io::Read;
            let mut magic = [0u8; 4];
            let mut f = geru_rt::fs_util::exclusive_read_open(path)?;
            f.read_exact(&mut magic)?;
            if &magic != b"GGUF" {
                return Err(format!(
                    "--gguf requires a GGUF v2/v3 model container, got '{}'",
                    path.display()
                )
                .into());
            }
        }
        ContainerSelection::Auto => {}
    }
    Ok(())
}

fn evaluate_mode_strict_gates(
    mode_label: &str,
    mode: &ModeEvaluation,
    subset_mode: &str,
    gates_passed: &mut bool,
    gate_notes: &mut Vec<String>,
) {
    if !raw_health_passes_gate(&mode.raw_health) {
        *gates_passed = false;
        gate_notes.push(format!(
            "FAIL: {} raw vector health non_finite={} max_unit_norm_err={:.3e} (> 1e-3 or non-finite)",
            mode_label, mode.raw_health.non_finite_count, mode.raw_health.max_unit_norm_err
        ));
    } else {
        gate_notes.push(format!(
            "PASS: {} raw vector health non_finite=0 max_unit_norm_err={:.3e} (<= 1e-3)",
            mode_label, mode.raw_health.max_unit_norm_err
        ));
    }

    let (geom_ok, geom_notes) = evaluate_geometry_gates(
        mode_label,
        &mode.overall_all_442,
        0.9985,
        Some(0.9975),
        0.9900,
    );
    if !geom_ok {
        *gates_passed = false;
    }
    gate_notes.extend(geom_notes);

    let mut mrl_failures = Vec::new();
    let mut mrl_checked = 0usize;
    for (mrl_dim, geom) in &mode.mrl_dimensions {
        if geom.count == 0 {
            continue;
        }
        mrl_checked += 1;
        if !geom.cosine_mean.is_finite()
            || !geom.cosine_min.is_finite()
            || geom.cosine_mean < 0.9975
            || geom.cosine_min < 0.9900
        {
            mrl_failures.push(format!(
                "d={}(mean={:.6},min={:.6})",
                mrl_dim, geom.cosine_mean, geom.cosine_min
            ));
        }
    }
    if !mrl_failures.is_empty() {
        *gates_passed = false;
        gate_notes.push(format!(
            "FAIL: {} MRL slice gates (< 0.9975 mean or < 0.9900 min): {}",
            mode_label,
            mrl_failures.join(", ")
        ));
    } else if mrl_checked > 0 {
        gate_notes.push(format!(
            "PASS: {} MRL slice gates (all {} dims >= 0.9975 mean & >= 0.9900 min)",
            mode_label, mrl_checked
        ));
    }

    if let Some(ref lc) = mode.long_context_geometry {
        if lc.count > 0 {
            let (lc_ok, lc_notes) = evaluate_geometry_gates(
                &format!("{} Long-Context", mode_label),
                lc,
                0.9980,
                None,
                0.9900,
            );
            if !lc_ok {
                *gates_passed = false;
            }
            gate_notes.extend(lc_notes);
        }
    }

    if mode.pillar4_beir.all442_self_retrieval_at_1_pct < 100.0 {
        *gates_passed = false;
        gate_notes.push(format!(
            "FAIL: {} Top-1 Self-Retrieval agreement {:.2}% < 100.00% floor",
            mode_label, mode.pillar4_beir.all442_self_retrieval_at_1_pct
        ));
    } else {
        gate_notes.push(format!(
            "PASS: {} Top-1 Self-Retrieval agreement = 100.00%",
            mode_label
        ));
    }

    if mode.pillar4_beir.num_queries > 0 {
        if mode.pillar4_beir.top10_ann_overlap_pct < 95.0 {
            *gates_passed = false;
            gate_notes.push(format!(
                "FAIL: {} BEIR Top-10 ANN overlap {:.2}% < 95.00% floor",
                mode_label, mode.pillar4_beir.top10_ann_overlap_pct
            ));
        } else {
            gate_notes.push(format!(
                "PASS: {} BEIR Top-10 ANN overlap = {:.2}% (>= 95.00% floor)",
                mode_label, mode.pillar4_beir.top10_ann_overlap_pct
            ));
        }
    }

    if mode.pillar3_sts.num_pairs > 0 {
        let d = mode.pillar3_sts.delta_spearman_x100;
        if subset_mode == "full" {
            if !d.is_finite() || d.abs() > 0.50 {
                *gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: {} STS |ΔSpearman| = {:.4} pts (> 0.50 hard floor)",
                    mode_label,
                    d.abs()
                ));
            } else if d.abs() > 0.20 {
                gate_notes.push(format!(
                    "WARN: {} STS ΔSpearman = {:+.4} pts (0.20 < |Δ| <= 0.50; 90-pair diagnostic variance)",
                    mode_label, d
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: {} STS ΔSpearman = {:+.4} pts (|Δ| <= 0.20 pts)",
                    mode_label, d
                ));
            }
        } else if !d.is_finite() || d.abs() > 0.20 {
            gate_notes.push(format!(
                "WARN: {} STS ΔSpearman = {:+.4} pts ({}-pair subset diagnostic only)",
                mode_label, d, mode.pillar3_sts.num_pairs
            ));
        } else {
            gate_notes.push(format!(
                "PASS: {} STS ΔSpearman = {:+.4} pts ({}-pair subset)",
                mode_label, d, mode.pillar3_sts.num_pairs
            ));
        }
    }
}

struct ParityRunArgs {
    gguf_path: PathBuf,
    oracle_model_dir: PathBuf,
    lane: String,
    threads: usize,
    subset_mode: String,
    locked_only: bool,
    single_doc_full: bool,
    check_single_vs_batch: bool,
    dump_dir: Option<PathBuf>,
    container_selection: ContainerSelection,
    oracle_dtype: OracleDtypeSelection,
    check_bounded_determinism: bool,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    allow_shared_vram: bool,
    device: DevicePreference,
    gpu_device: Option<String>,
    strict_cuda: bool,
    fast_per_row: bool,
    fast_per_row_smooth_wdown: bool,
    no_fast_per_row: bool,
}

fn run_model_parity(args: &ParityRunArgs) -> Result<FullModelParityReport, Box<dyn std::error::Error>> {
    validate_container_selection(&args.gguf_path, args.container_selection)?;

    // 1. Load & cryptographically verify Oracle Manifest + Suite Spec + .f32 vectors
    let manifest_bytes = std::fs::read(args.oracle_model_dir.join("manifest.json"))?;
    let manifest: OracleManifest = serde_json::from_slice(&manifest_bytes)?;

    let spec_bytes = std::fs::read(args.oracle_model_dir.join("suite_spec.json"))?;
    let spec_sha = sha256_hex(&spec_bytes);
    let suite_spec_sha256_verified = spec_sha == manifest.suite_spec_sha256;
    if !suite_spec_sha256_verified {
        return Err(format!(
            "suite_spec.json SHA-256 mismatch: got {}, expected {}",
            spec_sha, manifest.suite_spec_sha256
        )
        .into());
    }
    let spec: SuiteSpec = serde_json::from_slice(&spec_bytes)?;

    let (oracle_file, oracle_dtype_label, oracle_expected_sha256) =
        select_oracle_artifact(&manifest, args.oracle_dtype)?;
    let oracle_dtype_label = oracle_dtype_label.to_string();
    let oracle_f32_bytes = std::fs::read(args.oracle_model_dir.join(oracle_file))?;
    let oracle_sha = sha256_hex(&oracle_f32_bytes);
    let oracle_sha256_verified = oracle_sha == oracle_expected_sha256;
    if !oracle_sha256_verified {
        return Err(format!(
            "{} SHA-256 mismatch: got {}, expected {}",
            oracle_file, oracle_sha, oracle_expected_sha256
        )
        .into());
    }
    let oracle_rows = read_f32_matrix(&oracle_f32_bytes, manifest.num_texts, manifest.dim)?;

    // 2. Open GeruEngine for requested precision lane
    let f16_requant = match args.lane.as_str() {
        "f16_native" => Some(false),
        "q8_0" | "rowq8" => None,
        other => return Err(format!("Unsupported --lane '{}': expected rowq8, q8_0, or f16_native", other).into()),
    };

    let cfg = EngineConfig {
        num_threads: args.threads,
        max_ram_mb: args.max_ram_mb,
        max_vram_mb: args.max_vram_mb,
        allow_shared_vram: args.allow_shared_vram,
        mrl_dim: None,
        f16_requant,
        device: args.device,
        gpu_device: args.gpu_device.clone(),
        strict_cuda: args.strict_cuda,
        fast_per_row: args.fast_per_row,
        fast_per_row_smooth_wdown: args.fast_per_row_smooth_wdown,
        no_fast_per_row: args.no_fast_per_row,
        ..Default::default()
    };

    let t_open = Instant::now();
    let mut engine = match GeruEngine::open(&args.gguf_path, cfg) {
        Ok(e) => e,
        Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
            eprintln!("[ERROR] {}", msg);
            std::process::exit(3);
        }
        Err(e) => return Err(e.into()),
    };
    let engine_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let active_backend = engine.active_backend().to_string();
    let gpu_device = engine.gpu_device_info().map(|d| d.name.clone());

    // 3. Tokenize ALL 442 texts with GgufTokenizer::encode(text, true) (< 15 ms!)
    let mut geru_token_ids: Vec<Vec<u32>> = Vec::with_capacity(spec.num_unique_texts);
    for txt in &spec.texts {
        geru_token_ids.push(engine.tokenizer.encode(txt, true));
    }

    let evaluated_indices = build_subset_indices(&spec, &args.subset_mode);
    let active_set: Option<HashSet<usize>> = evaluated_indices
        .as_ref()
        .map(|v| v.iter().copied().collect());
    let eval_list: Vec<usize> = match &evaluated_indices {
        None => (0..spec.num_unique_texts).collect(),
        Some(v) => v.clone(),
    };

    // 4. Execute Mode A: Token-ID-Locked (feeding exact HF `input_ids`)
    let t_locked = Instant::now();
    let mut locked_rows = vec![vec![0.0f32; manifest.dim]; spec.num_unique_texts];
    if evaluated_indices.is_none() {
        let (locked_res, _) = engine.embed_batch_budgeted(spec.hf_token_ids.clone())?;
        for (idx, emb) in locked_res.into_iter().enumerate() {
            locked_rows[idx] = emb.fp32;
        }
    } else {
        let sub_tokens: Vec<Vec<u32>> = eval_list.iter().map(|&idx| spec.hf_token_ids[idx].clone()).collect();
        let (locked_res, _) = engine.embed_batch_budgeted(sub_tokens)?;
        for (&idx, emb) in eval_list.iter().zip(locked_res.into_iter()) {
            locked_rows[idx] = emb.fp32;
        }
    }
    let locked_sec = t_locked.elapsed().as_secs_f64();

    // 5. Execute Mode B: End-to-End (`GgufTokenizer` tokens -> `GeruEngine`)
    let mut e2e_rows = locked_rows.clone();
    let e2e_sec = if args.locked_only {
        0.0
    } else {
        let mismatched_eval: Vec<usize> = eval_list
            .iter()
            .copied()
            .filter(|&idx| geru_token_ids[idx] != spec.hf_token_ids[idx])
            .collect();
        if mismatched_eval.is_empty() {
            println!(
                "[Mode B] End-to-End == Token-ID-Locked (100% token match across {} evaluated texts; reusing locked vectors)",
                eval_list.len()
            );
            0.0
        } else {
            let t_e2e = Instant::now();
            let raw_refs: Vec<&str> = mismatched_eval
                .iter()
                .map(|&idx| spec.texts[idx].as_str())
                .collect();
            let (e2e_res, _) = engine.embed_batch(&raw_refs)?;
            for (&idx, emb) in mismatched_eval.iter().zip(e2e_res.into_iter()) {
                e2e_rows[idx] = emb.fp32;
            }
            t_e2e.elapsed().as_secs_f64()
        }
    };

    // 5b. Always execute real production B=1 single-doc path (final-layer N=1 slicing + CUDA Graph replay)
    let single_doc_indices = build_single_doc_slice(&spec, &eval_list, args.single_doc_full);
    let (
        single_doc_raw_health,
        single_doc_vs_oracle,
        single_doc_vs_b1_batch,
        single_doc_vs_batch,
    ) = if single_doc_indices.is_empty() {
        (None, None, None, None)
    } else {
        let mut single_doc_rows = vec![vec![0.0f32; manifest.dim]; spec.num_unique_texts];
        let mut b1_batch_rows = vec![vec![0.0f32; manifest.dim]; spec.num_unique_texts];
        for &idx in &single_doc_indices {
            let (emb, _) = if args.locked_only {
                engine.embed_tokens(&spec.hf_token_ids[idx], false)?
            } else {
                engine.embed(&spec.texts[idx])?
            };
            single_doc_rows[idx] = emb.fp32;

            let (b1_embs, _) = if args.locked_only {
                engine.embed_batch_budgeted(vec![spec.hf_token_ids[idx].clone()])?
            } else {
                engine.embed_batch(&[spec.texts[idx].as_str()])?
            };
            let b1_emb = b1_embs
                .into_iter()
                .next()
                .ok_or("Empty B=1 batch result")?;
            b1_batch_rows[idx] = b1_emb.fp32;
        }
        let raw_health = check_raw_vector_health(&single_doc_rows, &single_doc_indices);
        let vs_oracle = compute_geometry(
            &oracle_rows,
            &single_doc_rows,
            &single_doc_indices,
            manifest.dim,
        );
        let vs_b1_batch = compute_geometry(
            &b1_batch_rows,
            &single_doc_rows,
            &single_doc_indices,
            manifest.dim,
        );
        let vs_batch = compute_geometry(
            &locked_rows,
            &single_doc_rows,
            &single_doc_indices,
            manifest.dim,
        );
        (
            Some(raw_health),
            Some(vs_oracle),
            Some(vs_b1_batch),
            Some(vs_batch),
        )
    };

    // Optional diagnostic: check isolated single-sequence `embed_tokens` vs ragged-batch `embed_batch_budgeted`
    // across active Pillar 2 Stratified items!
    let single_vs_batch_p2_check = if args.check_single_vs_batch {
        let mut single_rows = vec![vec![0.0f32; manifest.dim]; spec.num_unique_texts];
        let p2_indices: Vec<usize> = spec
            .pillar2_stratified
            .iter()
            .map(|p| p.text_idx)
            .filter(|idx| active_set.as_ref().is_none_or(|s| s.contains(idx)))
            .collect();
        for &idx in &p2_indices {
            let (emb, _) = engine.embed_tokens(&spec.hf_token_ids[idx], true)?;
            single_rows[idx] = emb.fp32;
        }
        let geom = compute_geometry(&single_rows, &locked_rows, &p2_indices, manifest.dim);
        println!("[P2 Single vs Batch] Cosine Mean = {:.8}, Min = {:.8}", geom.cosine_mean, geom.cosine_min);
        Some(geom)
    } else {
        None
    };

    // 6. Pillar 1 Tokenizer Audit (HF AutoTokenizer vs GgufTokenizer across ALL 442 texts!)
    let mut exact_matches = 0usize;
    let mut mismatches_all = Vec::new();
    for i in 0..spec.num_unique_texts {
        let hf_ids = &spec.hf_token_ids[i];
        let gr_ids = &geru_token_ids[i];
        if hf_ids == gr_ids {
            exact_matches += 1;
        } else {
            let first_diff = hf_ids
                .iter()
                .zip(gr_ids.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| hf_ids.len().min(gr_ids.len()));
            let lo = first_diff.saturating_sub(2);
            let hf_slice = hf_ids[lo..hf_ids.len().min(first_diff + 6)].to_vec();
            let gr_slice = gr_ids[lo..gr_ids.len().min(first_diff + 6)].to_vec();

            let is_eval = active_set.as_ref().is_none_or(|s| s.contains(&i));
            let (e2e_cos, lck_cos) = if is_eval {
                let u_ora = l2_normalize_slice(&oracle_rows[i]);
                let u_e2e = l2_normalize_slice(&e2e_rows[i]);
                let u_lck = l2_normalize_slice(&locked_rows[i]);
                (dot_f64(&u_ora, &u_e2e), dot_f64(&u_ora, &u_lck))
            } else {
                (1.0, 1.0)
            };
            let preview: String = spec.texts[i].chars().take(90).collect();

            mismatches_all.push(TokenizerMismatchDetail {
                text_idx: i,
                role: spec.text_roles[i].clone(),
                hf_len: hf_ids.len(),
                geru_len: gr_ids.len(),
                hf_first_diff_pos: first_diff,
                hf_slice,
                geru_slice: gr_slice,
                e2e_vs_oracle_cosine: e2e_cos,
                locked_vs_oracle_cosine: lck_cos,
                text_preview: preview,
            });
        }
    }

    let mut edge_exact = 0usize;
    let mut cat_counts: HashMap<String, (usize, usize)> = HashMap::new();
    for ec in &spec.pillar1_edge_cases {
        let entry = cat_counts.entry(ec.category.clone()).or_insert((0, 0));
        entry.1 += 1;
        if spec.hf_token_ids[ec.text_idx] == geru_token_ids[ec.text_idx] {
            edge_exact += 1;
            entry.0 += 1;
        }
    }
    let edge_category_rates: HashMap<String, (usize, usize, f64)> = cat_counts
        .into_iter()
        .map(|(k, (ok, tot))| (k, (ok, tot, (ok as f64) * 100.0 / (tot.max(1) as f64))))
        .collect();

    mismatches_all.sort_by(|a, b| a.e2e_vs_oracle_cosine.total_cmp(&b.e2e_vs_oracle_cosine));
    let mismatches_sample: Vec<TokenizerMismatchDetail> = mismatches_all.into_iter().take(40).collect();

    let pillar1_tokenizer_audit = TokenizerAuditSummary {
        total_texts: spec.num_unique_texts,
        exact_matches,
        exact_match_rate_pct: (exact_matches as f64) * 100.0 / (spec.num_unique_texts as f64),
        edge_case_total: spec.pillar1_edge_cases.len(),
        edge_case_exact_matches: edge_exact,
        edge_case_match_rate_pct: (edge_exact as f64) * 100.0 / (spec.pillar1_edge_cases.len().max(1) as f64),
        edge_category_rates,
        mismatches_sample,
    };

    // 7. Statistical & IR Evaluation for Token-ID-Locked and End-to-End
    let token_id_locked = evaluate_mode(
        "token_id_locked",
        locked_sec,
        manifest.dim,
        &spec,
        &oracle_rows,
        &locked_rows,
        active_set.as_ref(),
    );
    let end_to_end = evaluate_mode(
        if args.locked_only { "skipped_locked_only" } else { "end_to_end" },
        e2e_sec,
        manifest.dim,
        &spec,
        &oracle_rows,
        &e2e_rows,
        active_set.as_ref(),
    );

    // 8. Check Production Acceptance Gates
    let mut gate_notes = Vec::new();
    let mut gates_passed = true;

    evaluate_mode_strict_gates(
        "Token-ID-Locked",
        &token_id_locked,
        &args.subset_mode,
        &mut gates_passed,
        &mut gate_notes,
    );

    if !args.locked_only {
        evaluate_mode_strict_gates(
            "End-to-End",
            &end_to_end,
            &args.subset_mode,
            &mut gates_passed,
            &mut gate_notes,
        );

        if pillar1_tokenizer_audit.exact_match_rate_pct < 100.0 {
            gates_passed = false;
            gate_notes.push(format!(
                "FAIL: Tokenizer exact match {:.2}% < 100.00% floor ({}/{} matched)",
                pillar1_tokenizer_audit.exact_match_rate_pct,
                pillar1_tokenizer_audit.exact_matches,
                pillar1_tokenizer_audit.total_texts
            ));
        } else {
            gate_notes.push(format!(
                "PASS: Tokenizer exact match = 100.00% ({}/{} matched)",
                pillar1_tokenizer_audit.exact_matches, pillar1_tokenizer_audit.total_texts
            ));
        }
    }

    match (
        &single_doc_raw_health,
        &single_doc_vs_b1_batch,
        &single_doc_vs_batch,
        &single_doc_vs_oracle,
    ) {
        (Some(sd_health), Some(sd_b1_batch), Some(sd_packed_batch), Some(sd_oracle)) => {
            if !raw_health_passes_gate(sd_health) {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: B=1 Single-Doc raw vector health non_finite={} max_unit_norm_err={:.3e} (> 1e-3 or non-finite)",
                    sd_health.non_finite_count, sd_health.max_unit_norm_err
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: B=1 Single-Doc raw vector health non_finite=0 max_unit_norm_err={:.3e} (N={})",
                    sd_health.max_unit_norm_err, sd_health.count
                ));
            }

            if !sd_b1_batch.cosine_min.is_finite() || sd_b1_batch.cosine_min < 0.9999 {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: B=1 Single-Doc vs B=1 Batch min cosine {:.6} < 0.9999 floor (mean={:.6})",
                    sd_b1_batch.cosine_min, sd_b1_batch.cosine_mean
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: B=1 Single-Doc vs B=1 Batch min cosine = {:.6} (mean={:.6}) >= 0.9999 floor",
                    sd_b1_batch.cosine_min, sd_b1_batch.cosine_mean
                ));
            }

            let cross_regime_floor = cross_regime_floor_for_dim(manifest.dim);
            if !sd_packed_batch.cosine_min.is_finite()
                || sd_packed_batch.cosine_min < cross_regime_floor
            {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: B=1 Single-Doc vs Packed Batch (cross-regime D={}) min cosine {:.6} < {:.4} floor (mean={:.6})",
                    manifest.dim,
                    sd_packed_batch.cosine_min,
                    cross_regime_floor,
                    sd_packed_batch.cosine_mean
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: B=1 Single-Doc vs Packed Batch (cross-regime D={}) min cosine = {:.6} (mean={:.6}) >= {:.4} floor",
                    manifest.dim,
                    sd_packed_batch.cosine_min,
                    sd_packed_batch.cosine_mean,
                    cross_regime_floor
                ));
            }

            let oracle_mean_floor = if sd_oracle.count >= 100 { 0.9985 } else { 0.9980 };
            let (sd_ok, sd_notes) = evaluate_geometry_gates(
                "B=1 Single-Doc vs Oracle",
                sd_oracle,
                oracle_mean_floor,
                None,
                0.9900,
            );
            if !sd_ok {
                gates_passed = false;
            }
            gate_notes.extend(sd_notes);
        }
        _ if !eval_list.is_empty() => {
            gates_passed = false;
            gate_notes.push("FAIL: B=1 Single-Doc pass produced no results".to_string());
        }
        _ => {}
    }

    enum BoundedDetPlan {
        GpuBounded {
            bounded_vram_mb: u64,
            cur_label: String,
            cmp_label: String,
        },
        GpuAutoFull {
            cur_label: String,
            cmp_label: String,
        },
        CpuBounded {
            bounded_ram_mb: u64,
            cur_label: String,
            cmp_label: String,
        },
        CpuAutoFull {
            cur_label: String,
            cmp_label: String,
        },
    }

    let slots = geru_rt::geru_env::stream_slots()
        .unwrap_or(geru_rt::memory::DEFAULT_STREAM_SLOTS)
        .clamp(2, geru_rt::memory::MAX_STREAM_SLOTS);
    let has_prepacked_requant = engine.requant_cache.is_some();
    let peak_vram_mib = engine.gpu_memory_stats().map(|s| s.peak_vram_mib);

    let bounded_det_check = if args.check_bounded_determinism {
        let mut anchor_idxs: Vec<usize> = spec
            .sanity_anchor
            .query_indices
            .iter()
            .chain(spec.sanity_anchor.doc_indices.iter())
            .copied()
            .filter(|idx| active_set.as_ref().is_none_or(|s| s.contains(idx)))
            .collect();
        if let Some(short_p2) = spec
            .pillar2_stratified
            .iter()
            .find(|p| p.stratum == "short" && active_set.as_ref().is_none_or(|s| s.contains(&p.text_idx)))
        {
            anchor_idxs.push(short_p2.text_idx);
        }
        if let Some(long_p2) = spec
            .pillar2_stratified
            .iter()
            .find(|p| p.stratum == "long" && active_set.as_ref().is_none_or(|s| s.contains(&p.text_idx)))
        {
            anchor_idxs.push(long_p2.text_idx);
        }
        anchor_idxs.sort_unstable();
        anchor_idxs.dedup();

        let det_plan = if engine.gpu.is_some() {
            let st1 = engine
                .gpu_memory_stats()
                .ok_or("GPU active but gpu_memory_stats() returned None")?;
            let gpu_ref = engine.gpu.as_ref().unwrap();
            let aligned = gpu_ref.layer_aligned_bytes();
            let interleaved = gpu_ref.allow_interleaved();
            let num_layers = aligned.len();
            if st1.is_resident && num_layers > 2 {
                let target_layers = if num_layers > 8 {
                    8
                } else {
                    (num_layers / 2).max(2).min(num_layers - 1)
                };
                let bounded_vram_mb = geru_rt::budget_mb_for_target_gpu_layers(
                    &aligned,
                    st1.non_layer_vram_bytes,
                    target_layers,
                    slots,
                    interleaved,
                );
                Some(BoundedDetPlan::GpuBounded {
                    bounded_vram_mb,
                    cur_label: format!(
                        "vram={} (resident {}/{})",
                        geru_rt::geru_env::format_memory_budget_label(args.max_vram_mb),
                        st1.pinned_layer_count,
                        num_layers
                    ),
                    cmp_label: format!("vram={} MiB (~{}L)", bounded_vram_mb, target_layers),
                })
            } else if !st1.is_resident && args.max_vram_mb.is_some() {
                Some(BoundedDetPlan::GpuAutoFull {
                    cur_label: format!(
                        "vram={}",
                        geru_rt::geru_env::format_memory_budget_label(args.max_vram_mb)
                    ),
                    cmp_label: "vram=auto".to_string(),
                })
            } else {
                None
            }
        } else {
            let plan1 = engine
                .cpu_residency_plan()
                .ok_or("CPU active but cpu_residency_plan() returned None")?
                .clone();
            let layer_bytes: Vec<u64> = engine
                .model
                .layers
                .iter()
                .map(|l| {
                    engine
                        .requant_cache
                        .as_ref()
                        .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                        .unwrap_or(l.total_bytes as u64)
                })
                .collect();
            let num_layers = layer_bytes.len();
            if plan1.is_full_resident && num_layers > 1 {
                let target_layers = if num_layers > 8 {
                    8
                } else if num_layers > 2 {
                    (num_layers / 2).max(2).min(num_layers - 1)
                } else {
                    1
                };
                let bounded_ram_mb = geru_rt::budget_mb_for_target_cpu_layers(
                    &layer_bytes,
                    plan1.fixed_overhead_bytes,
                    target_layers,
                    slots,
                );
                Some(BoundedDetPlan::CpuBounded {
                    bounded_ram_mb,
                    cur_label: format!(
                        "ram={} (resident {}/{})",
                        geru_rt::geru_env::format_memory_budget_label(args.max_ram_mb),
                        plan1.pinned_layers,
                        num_layers
                    ),
                    cmp_label: format!("ram={} MiB (~{}L)", bounded_ram_mb, target_layers),
                })
            } else if !plan1.is_full_resident && args.max_ram_mb.is_some() {
                Some(BoundedDetPlan::CpuAutoFull {
                    cur_label: format!(
                        "ram={}",
                        geru_rt::geru_env::format_memory_budget_label(args.max_ram_mb)
                    ),
                    cmp_label: "ram=auto".to_string(),
                })
            } else {
                None
            }
        };

        if let (Some(plan), false) = (det_plan, anchor_idxs.is_empty()) {
            let anchor_tokens: Vec<Vec<u32>> = anchor_idxs
                .iter()
                .map(|&idx| spec.hf_token_ids[idx].clone())
                .collect();
            let (all_batch_res, _) = engine.embed_batch_budgeted(anchor_tokens.clone())?;
            let (all_single_res, _) = engine.embed_tokens(&anchor_tokens[0], false)?;
            Some((plan, anchor_tokens, all_batch_res, all_single_res))
        } else {
            None
        }
    } else {
        None
    };

    // Release Run 1 locks/VRAM cleanly before opening Run 2 bounded-memory verifier.
    drop(engine);

    if let Some((det_plan, anchor_tokens, all_batch_res, all_single_res)) = bounded_det_check {
        let (run2_vram_mb, run2_ram_mb, cur_label, cmp_label, is_gpu_run2, expect_bounded) =
            match &det_plan {
                BoundedDetPlan::GpuBounded {
                    bounded_vram_mb,
                    cur_label,
                    cmp_label,
                } => (
                    Some(*bounded_vram_mb),
                    args.max_ram_mb,
                    cur_label.clone(),
                    cmp_label.clone(),
                    true,
                    true,
                ),
                BoundedDetPlan::GpuAutoFull {
                    cur_label,
                    cmp_label,
                } => (
                    None,
                    args.max_ram_mb,
                    cur_label.clone(),
                    cmp_label.clone(),
                    true,
                    false,
                ),
                BoundedDetPlan::CpuBounded {
                    bounded_ram_mb,
                    cur_label,
                    cmp_label,
                } => (
                    args.max_vram_mb,
                    Some(*bounded_ram_mb),
                    cur_label.clone(),
                    cmp_label.clone(),
                    false,
                    true,
                ),
                BoundedDetPlan::CpuAutoFull {
                    cur_label,
                    cmp_label,
                } => (
                    args.max_vram_mb,
                    None,
                    cur_label.clone(),
                    cmp_label.clone(),
                    false,
                    false,
                ),
            };

        let cfg_run2 = EngineConfig {
            num_threads: args.threads,
            max_ram_mb: run2_ram_mb,
            max_vram_mb: run2_vram_mb,
            allow_shared_vram: args.allow_shared_vram,
            mrl_dim: None,
            f16_requant,
            device: args.device,
            gpu_device: args.gpu_device.clone(),
            strict_cuda: args.strict_cuda,
            fast_per_row: args.fast_per_row,
            fast_per_row_smooth_wdown: args.fast_per_row_smooth_wdown,
            no_fast_per_row: args.no_fast_per_row,
            ..Default::default()
        };
        let mut engine_run2 = match GeruEngine::open(&args.gguf_path, cfg_run2) {
            Ok(e) => e,
            Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
                eprintln!("[ERROR] {}", msg);
                std::process::exit(3);
            }
            Err(e) => return Err(e.into()),
        };

        if expect_bounded {
            if is_gpu_run2 {
                let st2 = engine_run2
                    .gpu_memory_stats()
                    .ok_or("Run 2 GPU active but gpu_memory_stats() returned None")?;
                assert!(
                    !st2.is_resident,
                    "Gate (3) invariant failed: Run 2 with max_vram_mb={:?} remained full-resident ({}/{} layers)",
                    run2_vram_mb,
                    st2.pinned_layer_count,
                    st2.pinned_layer_count + st2.pinned_ram_layer_count + st2.nvme_stream_layer_count
                );
            } else {
                let plan2 = engine_run2
                    .cpu_residency_plan()
                    .ok_or("Run 2 CPU active but cpu_residency_plan() returned None")?;
                assert!(
                    !plan2.is_full_resident,
                    "Gate (3) invariant failed: Run 2 with max_ram_mb={:?} remained full-resident ({}/{} layers)",
                    run2_ram_mb,
                    plan2.pinned_layers,
                    plan2.num_layers
                );
            }
        }

        let (run2_batch_res, _) = engine_run2.embed_batch_budgeted(anchor_tokens.clone())?;
        let (run2_single_res, _) = engine_run2.embed_tokens(&anchor_tokens[0], false)?;

        let (max_bounded_delta, min_cross_cos, mean_cross_cos) = anchor_delta_and_min_cos(
            &all_batch_res,
            &all_single_res,
            &run2_batch_res,
            &run2_single_res,
        );

        if is_gpu_run2 || !expect_bounded || has_prepacked_requant || args.lane != "rowq8" {
            drop(engine_run2);
            if max_bounded_delta != 0.0 {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: {} vs {} determinism max |Δ| = {:.8e} != 0.0 ({} anchor texts)",
                    cur_label,
                    cmp_label,
                    max_bounded_delta,
                    anchor_tokens.len()
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: {} vs {} determinism max |Δ| = {:.8} across {} anchor texts (batch + single)",
                    cur_label,
                    cmp_label,
                    max_bounded_delta,
                    anchor_tokens.len()
                ));
            }
        } else {
            if !(mean_cross_cos.is_finite()
                && min_cross_cos.is_finite()
                && mean_cross_cos >= 0.9985
                && min_cross_cos >= 0.9980)
            {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: Q8_0 runtime-pack cross-lane ({} Rowq8 vs {} Q8_0) mean_cos = {:.6} (< 0.9985) or min_cos = {:.6} (< 0.9980), max |Δ| = {:.8e} across {} anchor texts",
                    cur_label,
                    cmp_label,
                    mean_cross_cos,
                    min_cross_cos,
                    max_bounded_delta,
                    anchor_tokens.len()
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: Q8_0 runtime-pack cross-lane ({} Rowq8 vs {} Q8_0) mean_cos = {:.6} (>= 0.9985), min_cos = {:.6} (>= 0.9980), max |Δ| = {:.8e} across {} anchor texts",
                    cur_label,
                    cmp_label,
                    mean_cross_cos,
                    min_cross_cos,
                    max_bounded_delta,
                    anchor_tokens.len()
                ));
            }

            // Release bounded pages/locks cleanly before opening unbounded Q8_0 verifier.
            drop(engine_run2);

            let rowq8_guard = EnvVarGuard::set("GERU_ROWQ8", "0");
            let cfg_q8_all = EngineConfig {
                num_threads: args.threads,
                max_ram_mb: None,
                max_vram_mb: args.max_vram_mb,
                allow_shared_vram: args.allow_shared_vram,
                mrl_dim: None,
                f16_requant,
                device: args.device,
                gpu_device: args.gpu_device.clone(),
                strict_cuda: args.strict_cuda,
                fast_per_row: args.fast_per_row,
                fast_per_row_smooth_wdown: args.fast_per_row_smooth_wdown,
                no_fast_per_row: args.no_fast_per_row,
                ..Default::default()
            };
            let mut engine_q8_all = match GeruEngine::open(&args.gguf_path, cfg_q8_all) {
                Ok(e) => e,
                Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
                    eprintln!("[ERROR] {}", msg);
                    std::process::exit(3);
                }
                Err(e) => return Err(e.into()),
            };
            let (q8_all_batch_res, _) = engine_q8_all.embed_batch_budgeted(anchor_tokens.clone())?;
            let (q8_all_single_res, _) = engine_q8_all.embed_tokens(&anchor_tokens[0], false)?;
            drop(rowq8_guard);
            drop(engine_q8_all);

            let (max_q8_stream_delta, _, _) = anchor_delta_and_min_cos(
                &q8_all_batch_res,
                &q8_all_single_res,
                &run2_batch_res,
                &run2_single_res,
            );
            if max_q8_stream_delta != 0.0 {
                gates_passed = false;
                gate_notes.push(format!(
                    "FAIL: Q8_0 streaming determinism (ram=auto Q8_0 vs {} Q8_0) max |Δ| = {:.8e} != 0.0 ({} anchor texts)",
                    cmp_label,
                    max_q8_stream_delta,
                    anchor_tokens.len()
                ));
            } else {
                gate_notes.push(format!(
                    "PASS: Q8_0 streaming determinism (ram=auto Q8_0 vs {} Q8_0) max |Δ| = {:.8} across {} anchor texts (batch + single)",
                    cmp_label,
                    max_q8_stream_delta,
                    anchor_tokens.len()
                ));
            }
        }
    }

    let report = FullModelParityReport {
        geru_version: env!("CARGO_PKG_VERSION").to_string(),
        model_id: manifest.model_id,
        model_key: spec.model_key.clone(),
        gguf_path: geru_rt::fs_util::display_repo_relative(&args.gguf_path),
        lane: args.lane.clone(),
        backend: active_backend,
        gpu_device,
        peak_vram_mib,
        threads: args.threads,
        max_vram_mb: args.max_vram_mb,
        max_ram_mb: args.max_ram_mb,
        subset_mode: args.subset_mode.clone(),
        evaluated_indices,
        upstream_commit_sha: manifest.upstream_commit_sha,
        oracle_dtype: oracle_dtype_label,
        oracle_sha256_verified,
        suite_spec_sha256_verified,
        engine_open_ms,
        single_vs_batch_p2_check,
        single_doc_raw_health,
        single_doc_vs_oracle,
        single_doc_vs_b1_batch,
        single_doc_vs_batch,
        pillar1_tokenizer_audit,
        token_id_locked,
        end_to_end,
        gates_passed,
        gate_notes,
    };

    if let Some(ref dump_root) = args.dump_dir {
        let model_dump = dump_root.join(&spec.model_key);
        std::fs::create_dir_all(&model_dump)?;
        let stem = match (args.max_vram_mb, args.max_ram_mb) {
            (None, None) => format!("geru_{}", args.lane),
            (Some(v), None) => format!("geru_{}_vram{}m", args.lane, v),
            (None, Some(r)) => format!("geru_{}_ram{}m", args.lane, r),
            (Some(v), Some(r)) => format!("geru_{}_vram{}m_ram{}m", args.lane, v, r),
        };
        write_f32_matrix(&model_dump.join(format!("{}_locked.f32", stem)), &locked_rows)?;
        if !args.locked_only {
            write_f32_matrix(&model_dump.join(format!("{}_e2e.f32", stem)), &e2e_rows)?;
        }
        std::fs::write(
            model_dump.join(format!("{}_report.json", stem)),
            serde_json::to_string_pretty(&report)?,
        )?;
    }

    Ok(report)
}

fn print_report_summary(r: &FullModelParityReport) {
    println!("==========================================================================================================");
    println!(
        " GERu v{} 5-PILLAR GOLDEN ORACLE PARITY REPORT - {} [lane={}, {}T, vram={}, ram={}, mode={}]",
        r.geru_version,
        r.model_id,
        r.lane,
        r.threads,
        geru_rt::geru_env::format_memory_budget_label(r.max_vram_mb),
        geru_rt::geru_env::format_memory_budget_label(r.max_ram_mb),
        r.subset_mode
    );
    println!("==========================================================================================================");
    println!(
        "  Model Container : {} | Backend: {}{}",
        r.gguf_path,
        r.backend,
        match (&r.gpu_device, r.peak_vram_mib) {
            (Some(g), Some(v)) => format!(" ({}, Peak VRAM: {:.2} MiB)", g, v),
            (Some(g), None) => format!(" ({})", g),
            _ => String::new(),
        }
    );
    let commit_short: String = r.upstream_commit_sha.chars().take(12).collect();
    println!(
        "  Upstream Commit : {} | Oracle: {} (SHA-256 Verified: {})",
        commit_short,
        r.oracle_dtype,
        r.oracle_sha256_verified && r.suite_spec_sha256_verified
    );
    println!(
        "  Timing          : Open = {:.1} ms | Locked Batch ({} texts) = {:.2} s | End-to-End Batch = {:.2} s",
        r.engine_open_ms,
        r.token_id_locked.overall_all_442.count,
        r.token_id_locked.exec_seconds,
        r.end_to_end.exec_seconds
    );
    println!("----------------------------------------------------------------------------------------------------------");
    println!(
        "  [Pillar 1] Tokenizer Exact Match : {}/{} ({:.2}%) overall | {}/{} ({:.2}%) adversarial edge cases",
        r.pillar1_tokenizer_audit.exact_matches,
        r.pillar1_tokenizer_audit.total_texts,
        r.pillar1_tokenizer_audit.exact_match_rate_pct,
        r.pillar1_tokenizer_audit.edge_case_exact_matches,
        r.pillar1_tokenizer_audit.edge_case_total,
        r.pillar1_tokenizer_audit.edge_case_match_rate_pct
    );
    let lk = &r.token_id_locked.overall_all_442;
    let e2 = &r.end_to_end.overall_all_442;
    println!(
        "  [Pillar 2] Cosine (Locked, N={}) : Mean={:.6} ± {:.6} | p50={:.6} | p05={:.6} | p01={:.6} | Min={:.6}",
        lk.count, lk.cosine_mean, lk.cosine_std, lk.cosine_p50, lk.cosine_p05, lk.cosine_p01, lk.cosine_min
    );
    println!(
        "             Raw Health (Locked)   : NonFinite={} | Norm=[{:.6}, {:.6}] | MaxUnitNormErr={:.3e}",
        r.token_id_locked.raw_health.non_finite_count,
        r.token_id_locked.raw_health.min_norm,
        r.token_id_locked.raw_health.max_norm,
        r.token_id_locked.raw_health.max_unit_norm_err
    );
    println!(
        "             Angular / L2 / Linf   : Angle Mean={:.3}° (Max={:.3}°) | L2 RMSE={:.6} | L_inf={:.6}",
        lk.angular_mean_deg, lk.angular_max_deg, lk.l2_rmse, lk.linf_max
    );
    if r.end_to_end.mode_name != "skipped_locked_only" {
        println!(
            "             Cosine (End-to-End)   : Mean={:.6} ± {:.6} | p50={:.6} | p05={:.6} | p01={:.6} | Min={:.6}",
            e2.cosine_mean, e2.cosine_std, e2.cosine_p50, e2.cosine_p05, e2.cosine_p01, e2.cosine_min
        );
        println!(
            "             Raw Health (E2E)      : NonFinite={} | Norm=[{:.6}, {:.6}] | MaxUnitNormErr={:.3e}",
            r.end_to_end.raw_health.non_finite_count,
            r.end_to_end.raw_health.min_norm,
            r.end_to_end.raw_health.max_norm,
            r.end_to_end.raw_health.max_unit_norm_err
        );
    }
    if let (Some(sd_h), Some(sd_b1), Some(sd_b), Some(sd_o)) = (
        &r.single_doc_raw_health,
        &r.single_doc_vs_b1_batch,
        &r.single_doc_vs_batch,
        &r.single_doc_vs_oracle,
    ) {
        let dim = r.token_id_locked.mrl_dimensions.last().map(|(d, _)| *d).unwrap_or(0);
        let cross_floor = cross_regime_floor_for_dim(dim);
        println!(
            "  [B=1 Prod] Single-Doc (N={:<3})    : vs B=1 Batch Mean={:.6}, Min={:.6} | vs Packed Batch Mean={:.6}, Min={:.6} (floor={:.4})",
            sd_h.count,
            sd_b1.cosine_mean,
            sd_b1.cosine_min,
            sd_b.cosine_mean,
            sd_b.cosine_min,
            cross_floor
        );
        println!(
            "             Single-Doc vs Oracle  : Mean={:.6}, Min={:.6} | NonFinite={}, NormErr={:.3e}",
            sd_o.cosine_mean,
            sd_o.cosine_min,
            sd_h.non_finite_count,
            sd_h.max_unit_norm_err
        );
    }
    if let Some(ref lc) = r.token_id_locked.long_context_geometry {
        println!(
            "  [Long-Ctx] Locked (N={:<3})        : Mean={:.6} | p01={:.6} | Min={:.6}",
            lc.count, lc.cosine_mean, lc.cosine_p01, lc.cosine_min
        );
    }
    let s_lk = &r.token_id_locked.pillar3_sts;
    let s_e2 = &r.end_to_end.pillar3_sts;
    println!(
        "  [Pillar 3] STSBenchmark (diagnostic sanity check): Oracle Spearman={:.2} | Locked={:.2} (Δ={:+.3}) | E2E={:.2} (Δ={:+.3}) [{} pairs]",
        s_lk.oracle_spearman_x100,
        s_lk.geru_spearman_x100,
        s_lk.delta_spearman_x100,
        s_e2.geru_spearman_x100,
        s_e2.delta_spearman_x100,
        s_lk.num_pairs
    );
    let b_lk = &r.token_id_locked.pillar4_beir;
    let b_e2 = &r.end_to_end.pillar4_beir;
    if b_lk.num_queries > 0 {
        println!(
            "  [Pillar 4] BEIR SciFact (diagnostic sanity check): Oracle nDCG@10={:.4} | Locked={:.4} (Δ={:+.4}) | E2E={:.4} (Δ={:+.4})",
            b_lk.oracle_ndcg_at_10,
            b_lk.geru_ndcg_at_10,
            b_lk.delta_ndcg_at_10,
            b_e2.geru_ndcg_at_10,
            b_e2.delta_ndcg_at_10
        );
        println!(
            "             Cross-Index Self@1/ANN: Locked Top-1={:.1}%, Top-10={:.1}%, Self@1={:.1}% | E2E Top-1={:.1}%, Top-10={:.1}%",
            b_lk.top1_exact_neighbor_match_pct,
            b_lk.top10_ann_overlap_pct,
            b_lk.all442_self_retrieval_at_1_pct,
            b_e2.top1_exact_neighbor_match_pct,
            b_e2.top10_ann_overlap_pct
        );
    } else {
        println!(
            "  [Pillar 4] Cross-Index Self@1      : Locked Self@1={:.1}% | E2E Self@1={:.1}% (run full suite for 140-doc SciFact IR)",
            b_lk.all442_self_retrieval_at_1_pct,
            b_e2.all442_self_retrieval_at_1_pct
        );
    }
    for note in &r.gate_notes {
        println!("  [Gate] {}", note);
    }
    println!("==========================================================================================================\n");
}

#[derive(Debug, Serialize)]
struct EmbedJsonlMeta {
    count: usize,
    dim: usize,
    raw_norm_err: f64,
    non_finite_count: usize,
    truncated_count: usize,
    backend: String,
    device: String,
    exec_seconds: f64,
}

struct EmbedJsonlArgs {
    model_path: PathBuf,
    embed_jsonl: PathBuf,
    output_f32: PathBuf,
    single_doc: bool,
    batch_size: usize,
    batch_token_cap: usize,
    truncate_tokens: Option<usize>,
    lane: String,
    threads: usize,
    container_selection: ContainerSelection,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    allow_shared_vram: bool,
    device: DevicePreference,
    gpu_device: Option<String>,
    strict_cuda: bool,
    fast_per_row: bool,
    fast_per_row_smooth_wdown: bool,
    no_fast_per_row: bool,
}

fn run_embed_jsonl(args: &EmbedJsonlArgs) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::BufRead;

    if args.batch_size == 0 {
        return Err("--batch-size must be >= 1".into());
    }
    if args.batch_token_cap == 0 {
        return Err("--batch-token-cap must be >= 1".into());
    }
    validate_container_selection(&args.model_path, args.container_selection)?;

    let f16_requant = match args.lane.as_str() {
        "f16_native" => Some(false),
        "q8_0" | "rowq8" => None,
        other => {
            return Err(format!(
                "Unsupported --lane '{}': expected rowq8, q8_0, or f16_native",
                other
            )
            .into())
        }
    };

    let file = std::fs::File::open(&args.embed_jsonl)?;
    let reader = std::io::BufReader::new(file);
    let mut texts = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let text = parse_jsonl_line(trimmed)
            .map_err(|e| format!("Line {}: {}", line_idx + 1, e))?;
        texts.push(text);
    }

    let cfg = EngineConfig {
        num_threads: args.threads,
        max_ram_mb: args.max_ram_mb,
        max_vram_mb: args.max_vram_mb,
        allow_shared_vram: args.allow_shared_vram,
        mrl_dim: None,
        f16_requant,
        device: args.device,
        gpu_device: args.gpu_device.clone(),
        strict_cuda: args.strict_cuda,
        fast_per_row: args.fast_per_row,
        fast_per_row_smooth_wdown: args.fast_per_row_smooth_wdown,
        no_fast_per_row: args.no_fast_per_row,
        ..Default::default()
    };

    let mut engine = match GeruEngine::open(&args.model_path, cfg) {
        Ok(e) => e,
        Err(geru_rt::error::GeruError::InvalidConfig(msg)) => {
            eprintln!("[ERROR] {}", msg);
            std::process::exit(3);
        }
        Err(e) => return Err(e.into()),
    };

    let active_backend = engine.active_backend().to_string();
    let device_label = engine
        .gpu_device_info()
        .map(|d| d.name.clone())
        .unwrap_or_else(|| active_backend.clone());
    let ctx_len = engine.model.hyperparams.context_length;
    let effective_max = args.truncate_tokens.map_or(ctx_len, |t| t.min(ctx_len)).max(1);
    let eos_id = engine.tokenizer.eos_token_id;
    let model_dim = engine.model.hyperparams.embedding_length;

    let t_embed = Instant::now();
    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
    let mut truncated_count = 0usize;

    if !texts.is_empty() {
        let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let raw_tokenized = engine
            .tokenizer
            .encode_batch(&text_refs, true, args.threads)?;
        let mut tokenized = Vec::with_capacity(raw_tokenized.len());
        let mut was_truncated = Vec::with_capacity(raw_tokenized.len());
        for seq in raw_tokenized {
            let (mut trunc_seq, did_trunc) =
                truncate_tokens_preserve_eos(seq, effective_max, eos_id);
            if trunc_seq.is_empty() {
                trunc_seq.push(eos_id);
            }
            if did_trunc {
                truncated_count += 1;
            }
            tokenized.push(trunc_seq);
            was_truncated.push(did_trunc);
        }

        if args.single_doc {
            for idx in 0..texts.len() {
                let (emb, _) = if was_truncated[idx] {
                    engine.embed_tokens(&tokenized[idx], false)?
                } else {
                    engine.embed(&texts[idx])?
                };
                rows[idx] = emb.fp32;
            }
        } else {
            let mut idx = 0usize;
            while idx < tokenized.len() {
                if tokenized[idx].len() > args.batch_token_cap {
                    let (emb, _) = engine.embed_tokens(&tokenized[idx], false)?;
                    rows[idx] = emb.fp32;
                    idx += 1;
                    continue;
                }

                let start = idx;
                let mut chunk_tokens = 0usize;
                let mut chunk_seqs = Vec::new();
                while idx < tokenized.len()
                    && tokenized[idx].len() <= args.batch_token_cap
                    && chunk_seqs.len() < args.batch_size
                    && chunk_tokens + tokenized[idx].len() <= args.batch_token_cap
                {
                    chunk_tokens += tokenized[idx].len();
                    chunk_seqs.push(std::mem::take(&mut tokenized[idx]));
                    idx += 1;
                }
                let (embs, _) = engine.embed_batch_budgeted(chunk_seqs)?;
                for (offset, emb) in embs.into_iter().enumerate() {
                    rows[start + offset] = emb.fp32;
                }
            }
        }
    }
    let exec_seconds = t_embed.elapsed().as_secs_f64();

    let all_indices: Vec<usize> = (0..rows.len()).collect();
    let health = check_raw_vector_health(&rows, &all_indices);
    let actual_dim = rows.first().map(|r| r.len()).unwrap_or(model_dim);

    write_f32_matrix(&args.output_f32, &rows)?;
    let meta = EmbedJsonlMeta {
        count: rows.len(),
        dim: actual_dim,
        raw_norm_err: health.max_unit_norm_err,
        non_finite_count: health.non_finite_count,
        truncated_count,
        backend: active_backend,
        device: device_label,
        exec_seconds,
    };
    let meta_path = args.output_f32.with_extension("meta.json");
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;

    if !raw_health_passes_gate(&health) {
        eprintln!(
            "[ERROR] Raw vector health check failed on emitted embeddings: non_finite_count={}, max_unit_norm_err={:.3e}",
            health.non_finite_count, health.max_unit_norm_err
        );
        std::process::exit(1);
    }

    println!(
        "[embed-jsonl] Wrote {}x{} f32 vectors to {} (meta={}, truncated={}, raw_norm_err={:.3e}, {:.2}s)",
        meta.count,
        meta.dim,
        args.output_f32.display(),
        meta_path.display(),
        meta.truncated_count,
        meta.raw_norm_err,
        meta.exec_seconds
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = std::env::args().collect();

    let mut oracle_root = geru_rt::fs_util::resolve_oracle_dir();
    let mut models_root = geru_rt::fs_util::resolve_models_dir();
    let mut only_model: Option<String> = None;
    let mut custom_gguf: Option<PathBuf> = None;
    let mut custom_oracle_dir: Option<PathBuf> = None;
    let mut lane = "rowq8".to_string();
    let mut threads: usize = 8;
    let mut max_vram_mb: Option<u64> = None;
    let mut max_ram_mb: Option<u64> = None;
    let mut allow_shared_vram = false;
    let mut subset_mode = "full".to_string();
    let mut locked_only = false;
    let mut single_doc_full = false;
    let mut check_single_vs_batch = false;
    let mut dump_dir: Option<PathBuf> = None;
    let mut strict_gates = false;
    let mut container_selection = ContainerSelection::Auto;
    let mut oracle_dtype = OracleDtypeSelection::Bf16;
    let mut device = DevicePreference::Auto;
    let mut gpu_device: Option<String> = None;
    let mut strict_cuda = false;
    let mut fast_per_row = false;
    let mut fast_per_row_smooth_wdown = false;
    let mut no_fast_per_row = false;
    let mut embed_jsonl: Option<PathBuf> = None;
    let mut output_f32: Option<PathBuf> = None;
    let mut single_doc = false;
    let mut batch_size: usize = 32;
    let mut batch_token_cap: usize = 1024;
    let mut truncate_tokens: Option<usize> = None;

    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: cargo run --release --bin geru-parity -- [OPTIONS]");
                println!("Options:");
                println!("  --standalone                  Require standalone .geru (v0.1) models (default when .geru exists in --models-dir)");
                println!("  --gguf                        Explicitly evaluate *-q8_0.gguf / GGUF models");
                println!("  --device <auto|gpu|cuda|vulkan|cpu> Compute backend (default: auto)");
                println!("  --gpu-device <index|uuid>     Target GPU ordinal or 16-byte UUID across CUDA/Vulkan/NVML");
                println!("  --strict-cuda                 Fail loudly instead of downgrading to Vulkan/CPU");
                println!("  --fast-per-row                Opt-in pure-s32 All-Row (GpuTcI8Row + H_128, online gamma_ffn, Group128 W_down activations) repack/execution");
                println!("                                (in-RAM on-load repack for .gguf; existing Group128 .geru keeps twin FFN)");
                println!("  --fast-per-row-smooth-wdown   Opt-in SmoothQuant W_down + F16/amax SwiGLU-to-row_m128 bridge (implies --fast-per-row; in-RAM on-load repack for .gguf)");
                println!("  --no-fast-per-row             Opt out of unified_fast_row; mutually exclusive with --fast-per-row*");
                println!("  --verbose                     Emit single-line [GERU-GPU] residency banner to stderr");
                println!("  --oracle-dtype <bf16|primary|fp32> Reference HF Safetensors oracle dtype (default: bf16)");
                println!("  --quick                       Fast <30s Golden Oracle check across both models (full 884-text tokenizer audit + stratified vector slice)");
                println!("  --ablation-subset             145-text stratified ablation slice (Sanity + Edge + Pillar 2 + 30 STS pairs)");
                println!("  --locked-only                 Evaluate Token-ID-Locked kernel parity only (skip redundant E2E pass)");
                println!("  --single-doc-full             Run B=1 production single-doc check across all evaluated texts");
                println!("  --only <harrier|qwen3_4b|qwen3_8b> Run only one model from the Golden Oracle suite");
                println!("  --oracle-root <dir>           Root oracle folder (default: auto-resolved via GERU_ORACLE_DIR / benchmarks/.cache/oracle)");
                println!("  --models-root|--models-dir <dir> Directory containing .geru / .gguf models (default: auto-resolved via GERU_MODELS_DIR / benchmarks/models)");
                println!("  --model <path>                Custom single .geru or .gguf path (use with --oracle-model-dir or --embed-jsonl)");
                println!("  --oracle-model-dir <dir>      Custom single model oracle directory");
                println!("  --lane <rowq8|q8_0|f16_native> Precision lane (default: rowq8)");
                println!("  --threads <N>                 Worker thread count (default: 8)");
                println!("  --max-vram-mb <MiB|auto>      Process-total GPU VRAM ceiling in MiB or 'auto' (default: auto)");
                println!("  --max-ram-mb <MiB|auto>       Host System RAM ceiling in MiB or 'auto' (default: auto)");
                println!("  --allow-shared-vram           Allow full GPU residency to spill into shared host memory");
                println!("  --check-single-vs-batch       Also verify single-seq embed_tokens vs ragged batch on Pillar 2");
                println!("  --dump-dir <dir>              Export raw .f32 vectors and full JSON report");
                println!("  --strict-gates                Enforce all parity floors + full vs bounded-memory determinism and exit non-zero on failure");
                println!("  --embed-jsonl <in.jsonl>      Embed JSONL texts ({{\"text\": \"...\"}} or \"...\") and write raw f32 matrix + .meta.json");
                println!("  --output-f32 <out.f32>        Output raw little-endian f32 matrix path for --embed-jsonl");
                println!("  --single-doc                  Strict B=1 production mode for --embed-jsonl (calls engine.embed per text)");
                println!("  --batch-size <N>              Max docs per chunk for --embed-jsonl (default: 32)");
                println!("  --batch-token-cap <T>         Max tokens per chunk for --embed-jsonl (default: 1024)");
                println!("  --truncate-tokens <N>         Max tokens per doc (EOS-preserving) for --embed-jsonl (clamped to context_length)");
                return Ok(());
            }
            "--quick" => {
                subset_mode = "quick".to_string();
            }
            "--ablation-subset" => {
                subset_mode = "ablation".to_string();
            }
            "--locked-only" => {
                locked_only = true;
            }
            "--single-doc-full" => {
                single_doc_full = true;
            }
            "--only" => {
                i += 1;
                only_model = argv.get(i).cloned();
            }
            "--oracle-root" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    oracle_root = PathBuf::from(v);
                }
            }
            "--models-root" | "--models-dir" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    models_root = PathBuf::from(v);
                }
            }
            "--model" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    custom_gguf = Some(PathBuf::from(v));
                }
            }
            "--oracle-model-dir" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    custom_oracle_dir = Some(PathBuf::from(v));
                }
            }
            "--lane" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    lane = v.clone();
                }
            }
            "--threads" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    threads = v.parse()?;
                }
            }
            "--max-vram-mb" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    max_vram_mb = geru_rt::geru_env::parse_memory_budget_mb_arg(v, "--max-vram-mb")
                        .map_err(|e| format!("Invalid --max-vram-mb value: {e}"))?;
                } else {
                    return Err("Missing value for --max-vram-mb".into());
                }
            }
            "--max-ram-mb" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    max_ram_mb = geru_rt::geru_env::parse_memory_budget_mb_arg(v, "--max-ram-mb")
                        .map_err(|e| format!("Invalid --max-ram-mb value: {e}"))?;
                } else {
                    return Err("Missing value for --max-ram-mb".into());
                }
            }
            "--allow-shared-vram" => {
                allow_shared_vram = true;
            }
            "--check-single-vs-batch" => {
                check_single_vs_batch = true;
            }
            "--dump-dir" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    dump_dir = Some(PathBuf::from(v));
                }
            }
            "--strict-gates" => {
                strict_gates = true;
            }
            "--standalone" => {
                container_selection = ContainerSelection::Standalone;
            }
            "--gguf" => {
                container_selection = ContainerSelection::Gguf;
            }
            "--device" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    device = DevicePreference::parse(v)?;
                }
            }
            "--gpu-device" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    geru_rt::types::GpuDeviceSelector::parse(v)?;
                    gpu_device = Some(v.clone());
                }
            }
            "--strict-cuda" => {
                strict_cuda = true;
            }
            "--fast-per-row" => {
                fast_per_row = true;
            }
            "--fast-per-row-smooth-wdown" => {
                fast_per_row = true;
                fast_per_row_smooth_wdown = true;
            }
            "--no-fast-per-row" => {
                no_fast_per_row = true;
            }
            "--verbose" => {
                std::env::set_var("GERU_GPU_VERBOSE", "1");
            }
            "--oracle-dtype" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    oracle_dtype = OracleDtypeSelection::parse(v)?;
                }
            }
            "--embed-jsonl" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    embed_jsonl = Some(PathBuf::from(v));
                } else {
                    return Err("Missing value for --embed-jsonl".into());
                }
            }
            "--output-f32" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    output_f32 = Some(PathBuf::from(v));
                } else {
                    return Err("Missing value for --output-f32".into());
                }
            }
            "--single-doc" => {
                single_doc = true;
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    batch_size = v.parse()?;
                } else {
                    return Err("Missing value for --batch-size".into());
                }
            }
            "--batch-token-cap" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    batch_token_cap = v.parse()?;
                } else {
                    return Err("Missing value for --batch-token-cap".into());
                }
            }
            "--truncate-tokens" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    truncate_tokens = Some(v.parse()?);
                } else {
                    return Err("Missing value for --truncate-tokens".into());
                }
            }
            other => {
                return Err(format!("Unknown CLI flag: {}", other).into());
            }
        }
        i += 1;
    }

    if no_fast_per_row && (fast_per_row || fast_per_row_smooth_wdown) {
        eprintln!(
            "[ERROR] Flag conflict: --no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown."
        );
        std::process::exit(3);
    }

    // Configure process-level feature gates BEFORE any GeruEngine / OnceLock touches them.
    if lane == "q8_0" {
        std::env::set_var("GERU_ROWQ8", "0");
    }

    if let Some(in_jsonl) = embed_jsonl {
        let model_path = custom_gguf
            .ok_or("--embed-jsonl requires --model <path>")?;
        let out_f32 = output_f32
            .ok_or("--embed-jsonl requires --output-f32 <out.f32>")?;
        return run_embed_jsonl(&EmbedJsonlArgs {
            model_path,
            embed_jsonl: in_jsonl,
            output_f32: out_f32,
            single_doc,
            batch_size,
            batch_token_cap,
            truncate_tokens,
            lane,
            threads,
            container_selection,
            max_vram_mb,
            max_ram_mb,
            allow_shared_vram,
            device,
            gpu_device,
            strict_cuda,
            fast_per_row,
            fast_per_row_smooth_wdown,
            no_fast_per_row,
        });
    }

    let mut targets: Vec<(PathBuf, PathBuf)> = Vec::new();
    if let (Some(gguf), Some(odir)) = (custom_gguf, custom_oracle_dir) {
        targets.push((gguf, odir));
    } else {
        let resolve_default_model = |geru_name: &str, gguf_name: &str| -> PathBuf {
            let geru_cand = models_root.join(geru_name);
            let gguf_cand = models_root.join(gguf_name);
            match container_selection {
                ContainerSelection::Standalone => geru_cand,
                ContainerSelection::Gguf => gguf_cand,
                ContainerSelection::Auto => {
                    if lane != "f16_native" && geru_cand.exists() {
                        geru_cand
                    } else {
                        gguf_cand
                    }
                }
            }
        };
        if only_model.as_deref().is_none_or(|m| m == "harrier") {
            targets.push((
                resolve_default_model("harrier-oss-v1-0.6b.geru", "harrier-oss-v1-0.6b-q8_0.gguf"),
                oracle_root.join("harrier"),
            ));
        }
        if only_model.as_deref().is_none_or(|m| m == "qwen3_4b") {
            targets.push((
                resolve_default_model("Qwen3-Embedding-4B.geru", "Qwen3-Embedding-4B-q8_0.gguf"),
                oracle_root.join("qwen3_4b"),
            ));
        }
        let qwen3_8b_model =
            resolve_default_model("Qwen3-Embedding-8B.geru", "Qwen3-Embedding-8B-q8_0.gguf");
        let qwen3_8b_oracle = oracle_root.join("qwen3_8b");
        if only_model.as_deref() == Some("qwen3_8b")
            || (only_model.is_none()
                && qwen3_8b_model.exists()
                && qwen3_8b_oracle.join("manifest.json").exists())
        {
            targets.push((qwen3_8b_model, qwen3_8b_oracle));
        }
    }

    if targets.is_empty() {
        return Err("No target models matched --only filter".into());
    }

    let mut any_failed = false;
    for (gguf_path, oracle_model_dir) in targets {
        let run_args = ParityRunArgs {
            gguf_path,
            oracle_model_dir,
            lane: lane.clone(),
            threads,
            subset_mode: subset_mode.clone(),
            locked_only,
            single_doc_full,
            check_single_vs_batch,
            dump_dir: dump_dir.clone(),
            container_selection,
            oracle_dtype,
            check_bounded_determinism: strict_gates,
            max_vram_mb,
            max_ram_mb,
            allow_shared_vram,
            device,
            gpu_device: gpu_device.clone(),
            strict_cuda,
            fast_per_row,
            fast_per_row_smooth_wdown,
            no_fast_per_row,
        };
        let report = run_model_parity(&run_args)?;
        print_report_summary(&report);
        if !report.gates_passed {
            any_failed = true;
        }
    }

    if strict_gates {
        if any_failed {
            if subset_mode == "quick" {
                eprintln!("[QUICK SMOKE] ONE OR MORE QUICK SMOKE CHECKS FAILED");
            } else {
                eprintln!("[STRICT GATES] ONE OR MORE STRICT PARITY GATES FAILED");
            }
            std::process::exit(1);
        } else if subset_mode == "quick" {
            println!("[QUICK SMOKE] ALL QUICK SMOKE CHECKS PASSED (22-text stratified slice; run without --quick for full strict parity gates)");
        } else {
            println!("[STRICT GATES] ALL STRICT GATES PASSED");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_geom(mean: f64, p01: f64, min: f64) -> GeometrySummary {
        GeometrySummary {
            count: 100,
            cosine_mean: mean,
            cosine_std: 0.0001,
            cosine_p50: mean,
            cosine_p05: p01,
            cosine_p01: p01,
            cosine_min: min,
            angular_mean_deg: 0.0,
            angular_p99_deg: 0.0,
            angular_max_deg: 0.0,
            l2_mean: 0.0,
            l2_rmse: 0.0,
            linf_max: 0.0,
        }
    }

    #[test]
    fn test_raw_vector_health_valid_unnormalized_and_non_finite() {
        let rows = vec![
            vec![1.0f32, 0.0],
            vec![0.6f32, 0.8],
            vec![2.0f32, 0.0],
            vec![f32::NAN, 0.0],
            vec![f32::INFINITY, 1.0],
        ];

        let valid = check_raw_vector_health(&rows, &[0, 1]);
        assert_eq!(valid.count, 2);
        assert_eq!(valid.non_finite_count, 0);
        assert!((valid.min_norm - 1.0).abs() < 1e-6);
        assert!((valid.max_norm - 1.0).abs() < 1e-6);
        assert!(valid.max_unit_norm_err < 1e-6);
        assert!(raw_health_passes_gate(&valid));

        let unnorm = check_raw_vector_health(&rows, &[0, 2]);
        assert_eq!(unnorm.count, 2);
        assert_eq!(unnorm.non_finite_count, 0);
        assert!((unnorm.max_norm - 2.0).abs() < 1e-6);
        assert!((unnorm.max_unit_norm_err - 1.0).abs() < 1e-6);
        assert!(!raw_health_passes_gate(&unnorm));

        let non_finite = check_raw_vector_health(&rows, &[0, 1, 3, 4]);
        assert_eq!(non_finite.count, 4);
        assert_eq!(non_finite.non_finite_count, 2);
        assert!((non_finite.min_norm - 1.0).abs() < 1e-6);
        assert!((non_finite.max_norm - 1.0).abs() < 1e-6);
        assert!(!raw_health_passes_gate(&non_finite));
    }

    #[test]
    fn test_jsonl_line_parsing() {
        assert_eq!(
            parse_jsonl_line(r#"{"text": "hello world"}"#).unwrap(),
            "hello world"
        );
        assert_eq!(
            parse_jsonl_line(r#"{"id": 42, "text": "query: test"}"#).unwrap(),
            "query: test"
        );
        assert_eq!(
            parse_jsonl_line(r#""plain string line""#).unwrap(),
            "plain string line"
        );
        assert!(parse_jsonl_line(r#"{"missing": "text"}"#).is_err());
        assert!(parse_jsonl_line(r#"{"text": 123}"#).is_err());
        assert!(parse_jsonl_line("not json").is_err());
    }

    #[test]
    fn test_truncate_tokens_preserve_eos() {
        let eos = 151643u32;
        let (unchanged, trunc0) = truncate_tokens_preserve_eos(vec![10, 20, eos], 5, eos);
        assert!(!trunc0);
        assert_eq!(unchanged, vec![10, 20, eos]);

        let (exact, trunc1) = truncate_tokens_preserve_eos(vec![10, 20, 30, eos], 4, eos);
        assert!(!trunc1);
        assert_eq!(exact, vec![10, 20, 30, eos]);

        let (sliced, trunc2) = truncate_tokens_preserve_eos(vec![10, 20, 30, 40, 50, eos], 4, eos);
        assert!(trunc2);
        assert_eq!(sliced, vec![10, 20, 30, eos]);
        assert_eq!(sliced.len(), 4);
        assert_eq!(sliced.last().copied(), Some(eos));

        let (one, trunc3) = truncate_tokens_preserve_eos(vec![10, 20, eos], 1, eos);
        assert!(trunc3);
        assert_eq!(one, vec![eos]);
    }

    #[test]
    fn test_tail_gate_evaluation() {
        let passing = make_geom(0.9990, 0.9980, 0.9950);
        let (ok_pass, _) = evaluate_geometry_gates("Locked", &passing, 0.9985, Some(0.9975), 0.9900);
        assert!(ok_pass);

        let fail_p01 = make_geom(0.9990, 0.9970, 0.9950);
        let (ok_p01, notes_p01) =
            evaluate_geometry_gates("Locked", &fail_p01, 0.9985, Some(0.9975), 0.9900);
        assert!(!ok_p01, "p01 < 0.9975 must fail even when mean >= 0.9985");
        assert!(notes_p01.iter().any(|n| n.starts_with("FAIL:") && n.contains("p01")));

        let fail_min = make_geom(0.9990, 0.9980, 0.9850);
        let (ok_min, notes_min) =
            evaluate_geometry_gates("Locked", &fail_min, 0.9985, Some(0.9975), 0.9900);
        assert!(!ok_min, "min < 0.9900 must fail even when mean >= 0.9985");
        assert!(notes_min.iter().any(|n| n.starts_with("FAIL:") && n.contains("min")));
    }

    #[test]
    fn test_cross_regime_floor_for_dim() {
        assert_eq!(cross_regime_floor_for_dim(1024), 0.9990);
        assert_eq!(cross_regime_floor_for_dim(1536), 0.9990);
        assert_eq!(cross_regime_floor_for_dim(2048), 0.9975);
        assert_eq!(cross_regime_floor_for_dim(2560), 0.9975);
    }
}
