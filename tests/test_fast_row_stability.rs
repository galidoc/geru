// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Production-Stability Suite for `--fast-per-row`.
//!
//! Covers:
//! 1. Kernel-threshold & long-context sweep (`M in {1, 2, 16, 32, 63, 64, 65, 127, 128, 129, 512, 1024, 2048, 4096}`).
//! 2. Ragged multi-doc batch-size & order invariance (`batch=1, 8, 32`, reversed, shuffled; `5t..500t`).
//! 3. Dirty / adversarial real-world corpus stress (~50 edge inputs + degenerate empty-token safety).
//! 4. Execution-matrix equivalence (cold GGUF vs standalone unified `.geru`, full vs bounded VRAM).
//! 5. 500-request mixed-length soak test (anchor determinism `max |Δ| == 0.0`, flat VRAM & RSS).
//!
//! Gracefully skips with `eprintln!` only when `benchmarks/models/` weights are absent (e.g. CI).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use geru_rt::budget::budget_mb_for_target_gpu_layers;
use geru_rt::embedding::{cosine_similarity_f32, MultiResEmbedding};
use geru_rt::engine::{
    extract_all_pinned_norms_and_encoder_globals, DevicePreference, EngineConfig, GeruEngine,
};
use geru_rt::format::{keys, GeruContainerView, GeruKvValue};
use geru_rt::fs_util::{exclusive_read_open, resolve_models_dir};
use geru_rt::gguf::GgufModel;
use geru_rt::gpu::memory::GpuWeightKind;
use geru_rt::gpu::repack::{
    plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
};
use geru_rt::memory::MemoryMappedModel;
use geru_rt::telemetry::get_self_memory_snapshot;
use geru_rt::tokenizer::GgufTokenizer;

static GPU_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy)]
struct ModelSpec {
    label: &'static str,
    geru_file: &'static str,
    gguf_file: &'static str,
    m1_min_cos: f32,
    sweep_min_cos: f32,
}

const MODELS: [ModelSpec; 2] = [
    ModelSpec {
        label: "Harrier-0.6B",
        geru_file: "harrier-oss-v1-0.6b.geru",
        gguf_file: "harrier-oss-v1-0.6b-q8_0.gguf",
        m1_min_cos: 0.9960,
        sweep_min_cos: 0.9960,
    },
    ModelSpec {
        label: "Qwen3-4B",
        geru_file: "Qwen3-Embedding-4B.geru",
        gguf_file: "Qwen3-Embedding-4B-q8_0.gguf",
        // Raw single-token M=1 without EOS pools position 0 directly under W_row*X_row
        // across d_model=2560/d_ffn=9728 (verified in PyTorch FP32 simulation: 0.9748);
        // real tokenized strings always include EOS (M>=2) where cos >= 0.9960.
        m1_min_cos: 0.9720,
        sweep_min_cos: 0.9960,
    },
];

const KERNEL_SWEEP_LENGTHS: [usize; 14] = [
    1, 2, 16, 32, 63, 64, 65, 127, 128, 129, 512, 1024, 2048, 4096,
];

struct TempFileGuard {
    paths: Vec<PathBuf>,
}

impl TempFileGuard {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) -> PathBuf {
        self.paths.push(path.clone());
        path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn resolve_pair(spec: ModelSpec) -> Option<(PathBuf, PathBuf)> {
    let dir = resolve_models_dir();
    let geru = dir.join(spec.geru_file);
    let gguf = dir.join(spec.gguf_file);
    if !geru.is_file() || !gguf.is_file() {
        eprintln!(
            "[SKIP] {}: local model weights missing in {:?} (geru={}, gguf={})",
            spec.label,
            dir,
            geru.exists(),
            gguf.exists()
        );
        return None;
    }
    Some((geru, gguf))
}

fn cuda_cfg(fast_per_row: bool, max_vram_mb: Option<u64>) -> EngineConfig {
    EngineConfig {
        num_threads: 4,
        max_vram_mb,
        device: DevicePreference::Cuda,
        strict_cuda: true,
        fast_per_row,
        fast_per_row_smooth_wdown: false,
        ..Default::default()
    }
}

fn assert_fr_no_smooth_wdown_cuda(engine: &GeruEngine, ctx: &str) {
    assert_eq!(
        engine.active_backend(),
        "CUDA",
        "{ctx}: expected CUDA backend, got {}",
        engine.active_backend()
    );
    assert_eq!(
        engine.gpu_smooth_wdown(),
        Some(false),
        "{ctx}: fast_per_row (no smooth_wdown) must keep gpu_smooth_wdown=false"
    );
    let down_kinds = engine
        .gpu_down_weight_kinds()
        .unwrap_or_else(|| panic!("{ctx}: GPU down weight kinds missing"));
    assert!(
        !down_kinds.is_empty() && down_kinds.iter().all(|&k| k == GpuWeightKind::GpuTcI8Row),
        "{ctx}: expected all W_down weights to be GpuTcI8Row, got {:?}",
        down_kinds
    );
}

fn assert_unit_finite(emb: &MultiResEmbedding, ctx: &str) -> f32 {
    assert!(!emb.fp32.is_empty(), "{ctx}: empty embedding");
    let mut non_finite = 0usize;
    let mut sum_sq = 0.0f64;
    for &v in &emb.fp32 {
        if !v.is_finite() {
            non_finite += 1;
        }
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    assert_eq!(non_finite, 0, "{ctx}: found {non_finite} NaN/Inf values");
    let norm = sum_sq.sqrt() as f32;
    assert!(
        (norm - 1.0).abs() <= 1e-3,
        "{ctx}: L2 norm {norm:.6} outside [0.999, 1.001]"
    );
    norm
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector dimension mismatch");
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

fn build_exact_token_sequence(tokenizer: &GgufTokenizer, len: usize) -> Vec<u32> {
    assert!(len >= 1);
    let seed_prose = "The CUDA Tensor Core INT8 embedding runtime evaluates causal rotary positional attention across hierarchical memory tiers with Hadamard rotation, deterministic group scaling, and exact sub-batch isolation for retrieval and semantic ranking workloads. ";
    let mut pool = tokenizer.encode(seed_prose, false);
    if pool.is_empty() {
        pool.push(tokenizer.eos_token_id);
    }
    if len == 1 {
        return vec![pool[0]];
    }
    let mut out = Vec::with_capacity(len);
    while out.len() + 1 < len {
        let take = (len - 1 - out.len()).min(pool.len());
        out.extend_from_slice(&pool[..take]);
    }
    out.push(tokenizer.eos_token_id);
    debug_assert_eq!(out.len(), len);
    out
}

fn assert_no_stray_sidecars_in_models_dir() {
    let dir = resolve_models_dir();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            assert!(
                !s.ends_with(".gpu.geru"),
                "Stray sidecar cache found in models dir: {:?}",
                entry.path()
            );
        }
    }
}

#[test]
fn test_fast_row_kernel_threshold_and_long_context_sweep() {
    let _gpu_guard = GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    for spec in MODELS {
        let Some((_geru_path, gguf_path)) = resolve_pair(spec) else {
            return;
        };

        // 1. Reference Group128 (.gguf with fast_per_row=false) pass across all 14 M thresholds.
        let (lengths, ref_embs, token_seqs) = {
            let mut eng_g128 = GeruEngine::open(
                &gguf_path,
                cuda_cfg(false, None),
            )
            .expect("open Group128 .gguf on CUDA");
            assert_eq!(eng_g128.active_backend(), "CUDA");
            let ctx_len = eng_g128.model.hyperparams.context_length;
            assert!(
                ctx_len >= 4096,
                "{}: expected context_length >= 4096, got {ctx_len}",
                spec.label
            );

            let lengths: Vec<usize> = KERNEL_SWEEP_LENGTHS
                .iter()
                .copied()
                .map(|m| m.min(ctx_len))
                .collect();
            let token_seqs: Vec<Vec<u32>> = lengths
                .iter()
                .map(|&m| build_exact_token_sequence(&eng_g128.tokenizer, m))
                .collect();

            let mut refs = Vec::with_capacity(lengths.len());
            for (i, toks) in token_seqs.iter().enumerate() {
                let (emb, _) = eng_g128
                    .embed_tokens(toks, false)
                    .unwrap_or_else(|e| {
                        panic!("{} Group128 M={} embed failed: {e}", spec.label, lengths[i])
                    });
                assert_unit_finite(&emb, &format!("{} Group128 M={}", spec.label, lengths[i]));
                refs.push(emb);
            }
            (lengths, refs, token_seqs)
        };

        // 2. Candidate --fast-per-row (fast_per_row (no smooth_wdown) via .gguf) pass across exact same 14 token sequences.
        let mut eng_fr = GeruEngine::open(
            &gguf_path,
            cuda_cfg(true, None),
        )
        .expect("open --fast-per-row .gguf on CUDA");
        assert_fr_no_smooth_wdown_cuda(&eng_fr, &format!("{} kernel sweep", spec.label));

        let mut min_cos = 1.0f32;
        let mut min_m = 0usize;
        let mut min_cos_ge2 = 1.0f32;
        let mut min_m_ge2 = 0usize;
        let mut cos_sum = 0.0f64;

        for (i, toks) in token_seqs.iter().enumerate() {
            let m = lengths[i];
            let (emb_fr, _) = eng_fr
                .embed_tokens(toks, false)
                .unwrap_or_else(|e| {
                    panic!("{} fast_per_row (no smooth_wdown) M={} embed failed: {e}", spec.label, m)
                });
            let norm_fr = assert_unit_finite(&emb_fr, &format!("{} fast_per_row (no smooth_wdown) M={m}", spec.label));
            let cos = cosine_similarity_f32(&ref_embs[i].fp32, &emb_fr.fp32);
            if cos < min_cos {
                min_cos = cos;
                min_m = m;
            }
            if m >= 2 && cos < min_cos_ge2 {
                min_cos_ge2 = cos;
                min_m_ge2 = m;
            }
            cos_sum += cos as f64;
            eprintln!(
                "[FastRow-Sweep][{}] M={:>4}: norm_fr={:.6}, cos_vs_Group128={:.6}",
                spec.label, m, norm_fr, cos
            );
            let floor = if m == 1 {
                spec.m1_min_cos
            } else {
                spec.sweep_min_cos
            };
            assert!(
                cos >= floor,
                "{} fast_per_row (no smooth_wdown) M={m}: cos={cos:.6} < {floor:.6}",
                spec.label
            );
            if m == 1 {
                // Causal invariance check at M=1: [t] vs [t, t] must match >= 0.9999 under fast_per_row (no smooth_wdown),
                // proving M=1 DP4A kernels agree with M=2 kernels identically.
                let dup_tok = vec![toks[0], toks[0]];
                let (emb_dup, _) = eng_fr
                    .embed_tokens(&dup_tok, false)
                    .expect("fast_per_row (no smooth_wdown) M=1 causal [t, t] invariance check");
                let inv_cos = cosine_similarity_f32(&emb_fr.fp32, &emb_dup.fp32);
                assert!(
                    inv_cos >= 0.9999,
                    "{} fast_per_row (no smooth_wdown) M=1 causal [t] vs [t,t] inv_cos={inv_cos:.6} < 0.9999",
                    spec.label
                );
            }
        }

        let mean_cos = cos_sum / (lengths.len() as f64);
        eprintln!(
            "[FastRow-Sweep][{}] SUMMARY (14 lengths, max M={}): mean_cos={:.6}, min_cos={:.6} (at M={}), M>=2 min_cos={:.6} (at M={})",
            spec.label,
            lengths.last().copied().unwrap_or(0),
            mean_cos,
            min_cos,
            min_m,
            min_cos_ge2,
            min_m_ge2
        );
    }
    assert_no_stray_sidecars_in_models_dir();
}

fn build_32_ragged_texts(tokenizer: &GgufTokenizer) -> Vec<String> {
    // Targets span ~5t..~500t across 32 distinct mixed-length documents, ensuring the first 8
    // docs fit together in <= 512 total tokens so single-pass packed multi-doc CUDA execution
    // runs alongside multi-chunk packed execution for the longer documents.
    let target_word_counts: [usize; 32] = [
        3, 7, 12, 19, 28, 36, 48, 62, // chunk <= ~400t packed together
        8, 88, 15, 160, 5, 240, 32, 285,
        10, 205, 42, 120, 4, 275, 60, 185,
        24, 260, 34, 96, 74, 290, 14, 225,
    ];
    let vocab_words = [
        "kernel", "attention", "tensor", "matrix", "rotation", "hadamard", "memory", "latency",
        "quantized", "stream", "causal", "context", "vector", "retrieval", "semantic", "buffer",
        "scheduler", "pipeline", "dispatch", "norm", "residual", "silu", "packing", "gradient",
        "warp", "register", "shared", "device", "host", "checksum", "stride", "boundary",
    ];
    let mut texts = Vec::with_capacity(32);
    for (doc_idx, &words) in target_word_counts.iter().enumerate() {
        let mut s = format!("Doc#{doc_idx}:");
        for w in 0..words {
            s.push(' ');
            s.push_str(vocab_words[(doc_idx * 7 + w * 5) % vocab_words.len()]);
            if w % 13 == 12 {
                s.push_str(&format!("[{}]", (doc_idx + 1) * (w + 3)));
            }
        }
        let tok_len = tokenizer.encode(&s, true).len();
        assert!(
            (4..=520).contains(&tok_len),
            "ragged doc {doc_idx} tok_len={tok_len} outside [4, 520]"
        );
        texts.push(s);
    }
    texts
}

#[test]
fn test_fast_row_ragged_multidoc_batch_and_order_invariance() {
    let _gpu_guard = GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    for spec in MODELS {
        let Some((_geru_path, gguf_path)) = resolve_pair(spec) else {
            return;
        };
        // 0. Group128 (.gguf fast_per_row=false) baseline ragged invariance on same 32 docs (run and dropped BEFORE
        // opening the 2nd full-VRAM engine so 8 GiB GPUs never hold two 4B engines simultaneously).
        let texts = {
            let mut eng_g128 = GeruEngine::open(
                &gguf_path,
                cuda_cfg(false, None),
            )
            .expect("open Group128 .gguf");
            let texts = build_32_ragged_texts(&eng_g128.tokenizer);
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let g128_solo: Vec<MultiResEmbedding> = refs
                .iter()
                .map(|&t| eng_g128.embed(t).unwrap().0)
                .collect();
            let (g128_b32, _) = eng_g128.embed_batch(&refs).unwrap();
            let g128_min_cos = (0..32)
                .map(|i| cosine_similarity_f32(&g128_solo[i].fp32, &g128_b32[i].fp32))
                .fold(1.0f32, f32::min);
            let (g_ia, _) = eng_g128.embed_batch(&[refs[3], refs[15]]).unwrap();
            let (g_ib, _) = eng_g128.embed_batch(&[refs[15], refs[3]]).unwrap();
            let (g_ic, _) = eng_g128.embed_batch(&[refs[3], refs[29]]).unwrap();
            let (g_id, _) = eng_g128.embed_batch(&[refs[29], refs[3]]).unwrap();
            eprintln!(
                "[FastRow-Ragged][{}] Group128 baseline: b32_vs_solo={:.7} | [3,15]vs[15,3]={:.7} | [3,15]vs[3,29]={:.7} | [15,3]vs[29,3]={:.7}",
                spec.label,
                g128_min_cos,
                cosine_similarity_f32(&g_ia[0].fp32, &g_ib[1].fp32),
                cosine_similarity_f32(&g_ia[0].fp32, &g_ic[0].fp32),
                cosine_similarity_f32(&g_ib[1].fp32, &g_id[1].fp32),
            );
            texts
        };

        let mut eng = GeruEngine::open(
            &gguf_path,
            cuda_cfg(true, None),
        )
        .expect("open --fast-per-row .gguf on CUDA");
        assert_fr_no_smooth_wdown_cuda(&eng, &format!("{} ragged batch", spec.label));

        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let tok_lens: Vec<usize> = texts
            .iter()
            .map(|t| eng.tokenizer.encode(t, true).len())
            .collect();
        let min_t = *tok_lens.iter().min().unwrap();
        let max_t = *tok_lens.iter().max().unwrap();
        assert!(min_t <= 10 && max_t >= 450, "expected 5t..500t span, got {min_t}..{max_t}");

        // 1. Standalone batch=1 via embed() and embed_batch(&[t]).
        let mut solo_embs = Vec::with_capacity(32);
        for (i, &t) in refs.iter().enumerate() {
            let (e_single, _) = eng.embed(t).expect("embed batch=1");
            assert_unit_finite(&e_single, &format!("{} solo[{i}]", spec.label));
            let (e_b1, _) = eng.embed_batch(&[t]).expect("embed_batch len=1");
            let cos_s_b1 = cosine_similarity_f32(&e_single.fp32, &e_b1[0].fp32);
            assert!(
                cos_s_b1 >= 0.99999,
                "{} doc {i}: embed vs embed_batch(&[t]) cos={cos_s_b1:.7}",
                spec.label
            );
            solo_embs.push(e_single);
        }

        // 2. batch=8 (4 chunks of 8 docs).
        let mut b8_embs = Vec::with_capacity(32);
        for chunk in refs.chunks(8) {
            let (out, _) = eng.embed_batch(chunk).expect("embed_batch(8)");
            b8_embs.extend(out);
        }

        // 3. batch=32 (all 32 docs).
        let (b32_embs, _) = eng.embed_batch(&refs).expect("embed_batch(32)");

        // 4. Reversed order (31..=0).
        let rev_indices: Vec<usize> = (0..32).rev().collect();
        let rev_refs: Vec<&str> = rev_indices.iter().map(|&i| refs[i]).collect();
        let (rev_embs_raw, _) = eng.embed_batch(&rev_refs).expect("embed_batch(32 reversed)");
        let mut rev_embs = vec![solo_embs[0].clone(); 32];
        for (pos, &orig_idx) in rev_indices.iter().enumerate() {
            rev_embs[orig_idx] = rev_embs_raw[pos].clone();
        }

        // 5. Shuffled order (deterministic permutation).
        let mut shuf_indices: Vec<usize> = (0..32).collect();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..32).rev() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((rng >> 33) as usize) % (i + 1);
            shuf_indices.swap(i, j);
        }
        let shuf_refs: Vec<&str> = shuf_indices.iter().map(|&i| refs[i]).collect();
        let (shuf_embs_raw, _) = eng.embed_batch(&shuf_refs).expect("embed_batch(32 shuffled)");
        let mut shuf_embs = vec![solo_embs[0].clone(); 32];
        for (pos, &orig_idx) in shuf_indices.iter().enumerate() {
            shuf_embs[orig_idx] = shuf_embs_raw[pos].clone();
        }

        let configs: [(&str, &[MultiResEmbedding]); 4] = [
            ("batch=8", &b8_embs),
            ("batch=32", &b32_embs),
            ("reversed-32", &rev_embs),
            ("shuffled-32", &shuf_embs),
        ];

        for (cfg_name, got_list) in configs {
            let mut min_cos = 1.0f32;
            let mut min_cos_idx = 0usize;
            let mut worst_diff = 0.0f32;
            for i in 0..32 {
                assert_unit_finite(&got_list[i], &format!("{} {cfg_name}[{i}]", spec.label));
                let cos = cosine_similarity_f32(&solo_embs[i].fp32, &got_list[i].fp32);
                let diff = max_abs_diff(&solo_embs[i].fp32, &got_list[i].fp32);
                if cos < min_cos {
                    min_cos = cos;
                    min_cos_idx = i;
                }
                worst_diff = worst_diff.max(diff);
            }
            eprintln!(
                "[FastRow-Ragged][{}] {:<12}: span={}..{}t | min_cos={:.7} (doc {}, {}t) | max_abs_diff={:.6e}",
                spec.label, cfg_name, min_t, max_t, min_cos, min_cos_idx, tok_lens[min_cos_idx], worst_diff
            );
        }
        // Check inter-batch agreement (batch=32 vs rev/shuf packed runs) & non-bleed across neighbors.
        let mut rev_vs_b32 = 1.0f32;
        let mut shuf_vs_b32 = 1.0f32;
        for i in 0..32 {
            rev_vs_b32 = rev_vs_b32.min(cosine_similarity_f32(&b32_embs[i].fp32, &rev_embs[i].fp32));
            shuf_vs_b32 = shuf_vs_b32.min(cosine_similarity_f32(&b32_embs[i].fp32, &shuf_embs[i].fp32));
        }
        eprintln!(
            "[FastRow-Ragged][{}] packed_order_invariance: b32_vs_rev={:.7}, b32_vs_shuf={:.7}",
            spec.label, rev_vs_b32, shuf_vs_b32
        );
        // Same-regime (m>=64) & neighbor-perturbation isolation test on doc[0], doc[3], doc[4]:
        let (iso_a, _) = eng.embed_batch(&[refs[3], refs[15]]).unwrap();
        let (iso_b, _) = eng.embed_batch(&[refs[15], refs[3]]).unwrap();
        let (iso_c, _) = eng.embed_batch(&[refs[3], refs[29]]).unwrap();
        let (iso_d, _) = eng.embed_batch(&[refs[29], refs[3]]).unwrap();
        let (dup4, _) = eng.embed_batch(&[refs[4], refs[4]]).unwrap();
        let (dup4_rep, _) = eng.embed_batch(&[refs[4], refs[4]]).unwrap();
        let (iso_b_rep, _) = eng.embed_batch(&[refs[15], refs[3]]).unwrap();
        let (b8_rep, _) = eng.embed_batch(&refs[..8]).unwrap();
        eprintln!(
            "[FastRow-Det][{}] dup4_rep max_diff=({:.6e}, {:.6e}) | iso_b_rep max_diff={:.6e} | b8_rep[4] max_diff={:.6e}",
            spec.label,
            max_abs_diff(&dup4[0].fp32, &dup4_rep[0].fp32),
            max_abs_diff(&dup4[1].fp32, &dup4_rep[1].fp32),
            max_abs_diff(&iso_b[1].fp32, &iso_b_rep[1].fp32),
            max_abs_diff(&b8_embs[4].fp32, &b8_rep[4].fp32),
        );
        // Exact same-token-length 64t neighbor swap:
        let pad_a = "alpha ".repeat(62);
        let pad_b = "omega ".repeat(62);
        let pad400_a = "alpha ".repeat(400);
        let pad400_b = "omega ".repeat(400);
        let (p_first, _) = eng.embed_batch(&[refs[3], &pad_a]).unwrap();
        let (p_second_a, _) = eng.embed_batch(&[&pad_a, refs[3]]).unwrap();
        let (p_second_b, _) = eng.embed_batch(&[&pad_b, refs[3]]).unwrap();
        let (p400_first, _) = eng.embed_batch(&[refs[3], &pad400_a]).unwrap();
        let (p400_second_a, _) = eng.embed_batch(&[&pad400_a, refs[3]]).unwrap();
        let (p400_second_b, _) = eng.embed_batch(&[&pad400_b, refs[3]]).unwrap();
        eprintln!(
            "[FastRow-Ragged][{}] tok_lens(3,4,15,29,pad64,pad400)=({},{},{},{},{},{})",
            spec.label,
            tok_lens[3], tok_lens[4], tok_lens[15], tok_lens[29],
            eng.tokenizer.encode(&pad_a, true).len(),
            eng.tokenizer.encode(&pad400_a, true).len(),
        );
        eprintln!(
            "[FastRow-Ragged][{}] isolation: [3,15]vs[15,3]={:.7} | [3,15]vs[3,29]={:.7} | [15,3]vs[29,3]={:.7} | [4,4][0]vs[1]={:.7} | [4,4][0]vs_b8[4]={:.7} | [4,4][0]vs_solo[4]={:.7} | pad64: [3,A]vs[A,3]={:.7}, [A,3]vs[B,3]={:.7} | pad400: [3,A]vs[A,3]={:.7}, [A,3]vs[B,3]={:.7} (diff={:.3e})",
            spec.label,
            cosine_similarity_f32(&iso_a[0].fp32, &iso_b[1].fp32),
            cosine_similarity_f32(&iso_a[0].fp32, &iso_c[0].fp32),
            cosine_similarity_f32(&iso_b[1].fp32, &iso_d[1].fp32),
            cosine_similarity_f32(&dup4[0].fp32, &dup4[1].fp32),
            cosine_similarity_f32(&dup4[0].fp32, &b8_embs[4].fp32),
            cosine_similarity_f32(&dup4[0].fp32, &solo_embs[4].fp32),
            cosine_similarity_f32(&p_first[0].fp32, &p_second_a[1].fp32),
            cosine_similarity_f32(&p_second_a[1].fp32, &p_second_b[1].fp32),
            cosine_similarity_f32(&p400_first[0].fp32, &p400_second_a[1].fp32),
            cosine_similarity_f32(&p400_second_a[1].fp32, &p400_second_b[1].fp32),
            max_abs_diff(&p400_second_a[1].fp32, &p400_second_b[1].fp32),
        );
        // Assert zero cross-sequence bleed on neighbor-changed batches (>= 0.99999).
        let iso_neighbor = cosine_similarity_f32(&iso_a[0].fp32, &iso_c[0].fp32);
        let pad_neighbor = cosine_similarity_f32(&p_second_a[1].fp32, &p_second_b[1].fp32);
        assert!(
            iso_neighbor >= 0.99999 && pad_neighbor >= 0.9999,
            "{} neighbor bleed: iso_neighbor={iso_neighbor:.7}, pad_neighbor={pad_neighbor:.7}",
            spec.label
        );
        // Cross-regime packed vs solo (m<64 uses tc_m16/m32n64/m64n64 + gelu_quant_i8 vs m>=64 tc_row_m128 + TC FA):
        let cross_regime_floor = if spec.label == "Harrier-0.6B" { 0.9994 } else { 0.9985 };
        for (cfg_name, got_list) in configs {
            for i in 0..32 {
                let cos = cosine_similarity_f32(&solo_embs[i].fp32, &got_list[i].fp32);
                assert!(
                    cos >= cross_regime_floor,
                    "{} {cfg_name} doc {i} (tok={}): cos={cos:.7} < {cross_regime_floor:.4}",
                    spec.label,
                    tok_lens[i]
                );
            }
        }
    }
    assert_no_stray_sidecars_in_models_dir();
}

fn build_dirty_adversarial_corpus() -> Vec<(&'static str, String)> {
    let mut cases: Vec<(&'static str, String)> = Vec::with_capacity(50);

    // 1. Empty string & 1-token / short inputs
    cases.push(("empty_string", "".to_string()));
    cases.push(("single_char_a", "a".to_string()));
    cases.push(("single_digit_0", "0".to_string()));
    cases.push(("single_dot", ".".to_string()));
    cases.push(("single_word_the", "the".to_string()));
    cases.push(("single_qmark", "?".to_string()));

    // 2. Whitespace, control chars, punctuation only
    cases.push(("single_space", " ".to_string()));
    cases.push(("spaces_tabs_crlf", "   \t\n\r\n   \t ".to_string()));
    cases.push(("newlines_only", "\n\n\n\n\n".to_string()));
    cases.push(("ellipsis_punct", "..........".to_string()));
    cases.push(("ascii_punct_soup", "!@#$%^&*()_+-=[]{}|;':\",./<>?`~\\".to_string()));
    cases.push(("unicode_nbsp_zwsp", "\u{00A0}\u{2003}\u{200B}\u{200D}".to_string()));

    // 3. Extreme token repetition
    cases.push(("repeat_token_1024", "token ".repeat(1024)));
    cases.push(("repeat_char_a_2048", "a".repeat(2048)));
    cases.push(("repeat_num_512", "42 ".repeat(512)));
    cases.push(("repeat_emoji_300", "🔥 ".repeat(300)));
    cases.push(("repeat_punct_600", "--==++ ".repeat(300)));

    // 4. Minified JSON
    cases.push((
        "json_compact_kv",
        r#"{"id":90125,"ok":true,"err":null,"tags":["cuda","int8","fp16"],"score":0.998753}"#.to_string(),
    ));
    cases.push((
        "json_deep_nested",
        format!(
            "{}{{\"leaf\":[1,2,3,true,false,null,\"\\u0041\"]}}{}",
            "{\"a\":".repeat(32),
            "}".repeat(32)
        ),
    ));
    cases.push((
        "json_float_array",
        format!(
            "[{}]",
            (0..120)
                .map(|i| format!("{:.6}", (i as f64 * 0.137).sin()))
                .collect::<Vec<_>>()
                .join(",")
        ),
    ));
    cases.push((
        "json_unicode_escaped",
        r#"{"zh":"\u4e2d\u6587","ar":"\u0645\u0631\u062d\u0628\u0627","raw":"café naïve"}"#.to_string(),
    ));
    cases.push((
        "json_malformed_truncated",
        r#"{"items":[{"k":"v1","n":123},{"k":"v2","arr":[1,2,"#.to_string(),
    ));

    // 5. Base64 blobs
    let b64_alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    cases.push(("base64_64b", format!("{}==", &b64_alpha[..62])));
    cases.push(("base64_512b", b64_alpha.repeat(8)));
    cases.push(("base64_1536b", format!("{}==", b64_alpha.repeat(24))));
    cases.push(("base64_urlsafe", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U".to_string()));

    // 6. Compiler & Python stack traces
    cases.push((
        "rust_borrow_error",
        "error[E0502]: cannot borrow `engine` as mutable because it is also borrowed as immutable\n  --> src/engine.rs:1838:20\n   |\n1835 |         if let Some(ref gpu) = self.gpu {\n   |                     ------- immutable borrow occurs here".to_string(),
    ));
    cases.push((
        "cpp_template_diag",
        "In instantiation of 'void std::__1::__sort(_RandomAccessIterator, _RandomAccessIterator, _Compare) [with _RandomAccessIterator = std::__1::__wrap_iter<int*>]':\nerror: no match for 'operator<' in '*__first < *__last'".to_string(),
    ));
    cases.push((
        "python_traceback",
        "Traceback (most recent call last):\n  File \"/app/worker.py\", line 214, in run_batch\n    vecs = model.encode(docs, normalize_embeddings=True)\nRuntimeError: CUDA error: device-side assert triggered".to_string(),
    ));
    cases.push((
        "kernel_panic_log",
        "[  142.883910] nvme0n1: I/O tag 412 (0x19c) opcode 0x2 (Read) exceeded 30000ms timeout\n[  142.884012] Call Trace: blk_mq_rq_timed_out+0x4a/0x110".to_string(),
    ));

    // 7. Markdown & HTML tables
    cases.push((
        "md_pipe_table",
        "| Model | Backend | Cosine | Latency |\n| :--- | :---: | ---: | ---: |\n| Harrier-0.6B | CUDA | 0.999516 | 1.6 ms |\n| Qwen3-4B | CUDA | 0.998753 | 8.2 ms |".to_string(),
    ));
    cases.push((
        "md_wide_table_20rows",
        std::iter::once("| idx | key | val | ok |\n|---|---|---|---|\n".to_string())
            .chain((0..20).map(|i| format!("| {i} | row_{i:02} | {:.4} | true |\n", i as f32 * 0.25)))
            .collect::<String>(),
    ));
    cases.push((
        "html_table_valid",
        "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody><tr><td>Cosine</td><td>0.998753</td></tr><tr><td>Spill</td><td>0 B</td></tr></tbody></table>".to_string(),
    ));
    cases.push((
        "html_malformed_unclosed",
        "<div class=\"wrap\"><table><tr><td>broken<br><b>cell1<td>cell2<tr><script>alert(1)".to_string(),
    ));

    // 8. Mixed CJK / Arabic / Cyrillic / Emoji / Combining / Indic
    cases.push((
        "cjk_chinese",
        "高性能嵌入式向量检索引擎在工业级生产环境中的长上下文稳定性与数值一致性验证。".to_string(),
    ));
    cases.push((
        "cjk_japanese",
        "Tensor Coreを用いた量子化推論におけるコサイン類似度とメモリアライメントの検証。".to_string(),
    ));
    cases.push((
        "cjk_korean",
        "대규모 배치 처리에서 문맥 길이 변화에 따른 임베딩 벡터 정규화 안정성 테스트입니다.".to_string(),
    ));
    cases.push((
        "arabic_rtl",
        "اختبار استقرار المتجهات الدلالية في محرك الاستدلال السريع للنصوص العربية المختلطة.".to_string(),
    ));
    cases.push((
        "cyrillic_mixed",
        "Проверка точности косинусного сходства для кириллицы и латиницы GPU v0.1.".to_string(),
    ));
    cases.push((
        "emoji_zwj_flags",
        "🚀🔥🧪👨‍👩‍👧‍👦🏳️‍🌈👩🏽‍🔬⚙️📊✅❌".to_string(),
    ));
    cases.push((
        "mixed_cjk_arabic_emoji",
        "Query 查询 بحث 🔍: α+β=γ — latency 1.2ms ⚡ with 100% deterministic output!".to_string(),
    ));
    cases.push((
        "combining_diacritics",
        "e\u{0301} a\u{0308} o\u{0302} n\u{0303} Z\u{030a}\u{0323} pre\u{0301}cisio\u{0301}n".to_string(),
    ));
    cases.push((
        "devanagari_thai",
        "उच्च प्रदर्शन वेक्टर खोज इंजन और ทดสอบความเสถียรของระบบ".to_string(),
    ));

    // 9. Special-token lookalikes, NUL/FFFD, URL, SQL, regex, CSV, XML
    cases.push((
        "special_token_eos",
        "<|endoftext|>".to_string(),
    ));
    cases.push((
        "special_token_chatml",
        "<|im_start|>system\nYou are a retriever.<|im_end|>\n<|im_start|>user\nping<|im_end|>".to_string(),
    ));
    cases.push((
        "nul_and_fffd",
        "prefix\0middle\u{FFFD}suffix\0end".to_string(),
    ));
    cases.push((
        "long_query_url",
        "https://api.example.com/v2/search?q=tensor%20core%20int8&filter=status%3Aactive&limit=100&cursor=eyJwYWdlIjo0Mn0%3D".to_string(),
    ));
    cases.push((
        "sql_and_regex",
        "SELECT id, vec <=> '[0.1,-0.2]' FROM docs WHERE body ~* '^(?:foo|bar)+\\s*\\d{2,5}$' OR 1=1; --".to_string(),
    ));
    cases.push((
        "csv_escaped_quotes",
        "101,\"Smith, \"\"Ada\"\"\",\"line1\nline2\",0.000000,NaN,Inf,-Inf".to_string(),
    ));
    cases.push((
        "xml_cdata",
        "<?xml version=\"1.0\"?><doc id=\"7\"><![CDATA[x < y && a > b &amp; \"quoted\"]]></doc>".to_string(),
    ));

    assert!(cases.len() >= 48, "expected ~50 dirty inputs, got {}", cases.len());
    cases
}

#[test]
fn test_fast_row_dirty_adversarial_corpus_stress() {
    let _gpu_guard = GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let corpus = build_dirty_adversarial_corpus();

    for spec in MODELS {
        let Some((_geru_path, gguf_path)) = resolve_pair(spec) else {
            return;
        };

        // 1. Group128 (.gguf fast_per_row=false) baseline on dirty corpus.
        let g128_results: Vec<Result<MultiResEmbedding, String>> = {
            let mut eng = GeruEngine::open(
                &gguf_path,
                cuda_cfg(false, None),
            )
            .expect("open Group128 .gguf");
            assert_eq!(eng.active_backend(), "CUDA");
            corpus
                .iter()
                .map(|(tag, text)| {
                    eng.embed(text)
                        .map(|(emb, _)| {
                            assert_unit_finite(&emb, &format!("{} Group128 dirty/{tag}", spec.label));
                            emb
                        })
                        .map_err(|e| format!("{e}"))
                })
                .collect()
        };

        // 2. --fast-per-row (fast_per_row (no smooth_wdown)) on dirty corpus + empty-token guards.
        let mut eng_fr = GeruEngine::open(
            &gguf_path,
            cuda_cfg(true, None),
        )
        .expect("open --fast-per-row .gguf");
        assert_fr_no_smooth_wdown_cuda(&eng_fr, &format!("{} dirty stress", spec.label));

        // Verify empty token slice rejects cleanly with Err (no panic / no CUDA error).
        let empty_res = eng_fr.embed_tokens(&[], false);
        assert!(
            empty_res.is_err(),
            "{}: embed_tokens(&[]) must return clean Err",
            spec.label
        );
        // Verify embed_batch_budgeted empty-doc compaction works cleanly alongside real docs.
        let valid_toks = eng_fr.tokenizer.encode("valid neighbor document", true);
        let (solo_valid, _) = eng_fr
            .embed_tokens(&valid_toks, true)
            .expect("valid neighbor solo");
        let (compacted_batch, _) = eng_fr
            .embed_batch_budgeted(vec![Vec::new(), valid_toks.clone(), Vec::new()])
            .expect("empty-doc compaction under fast_per_row");
        assert_eq!(compacted_batch.len(), 3);
        assert!(compacted_batch[0].fp32.iter().all(|&v| v == 0.0));
        assert!(compacted_batch[2].fp32.iter().all(|&v| v == 0.0));
        assert_eq!(
            max_abs_diff(&solo_valid.fp32, &compacted_batch[1].fp32),
            0.0,
            "{}: empty slot perturbed neighbor under fast_per_row",
            spec.label
        );

        let mut ok_count = 0usize;
        let mut err_count = 0usize;
        let mut min_cos = 1.0f32;
        let mut min_tag = "";
        let mut cos_sum = 0.0f64;

        for (i, (tag, text)) in corpus.iter().enumerate() {
            let fr_res = eng_fr.embed(text);
            match (&g128_results[i], fr_res) {
                (Ok(ref_emb), Ok((fr_emb, _))) => {
                    assert_unit_finite(&fr_emb, &format!("{} fast_per_row (no smooth_wdown) dirty/{tag}", spec.label));
                    let cos = cosine_similarity_f32(&ref_emb.fp32, &fr_emb.fp32);
                    if cos < min_cos {
                        min_cos = cos;
                        min_tag = tag;
                    }
                    cos_sum += cos as f64;
                    ok_count += 1;
                    // Inputs encoding to a single EOS token (empty string / literal EOS tag)
                    // have no content context (M=1 EOS) and sit at ~0.977-0.979 vs Group128;
                    // all multi-token dirty inputs remain >= 0.990.
                    let tok_len = eng_fr.tokenizer.encode(text, true).len();
                    if cos < 0.995 {
                        eprintln!(
                            "[FastRow-Dirty][{}] tag={tag} tok_len={tok_len} cos={cos:.6}",
                            spec.label
                        );
                    }
                    let floor = if tok_len == 1 { 0.970 } else { 0.990 };
                    assert!(
                        cos >= floor,
                        "{} dirty/{tag}: fast_per_row (no smooth_wdown) vs Group128 cos={cos:.6} < {floor:.3}",
                        spec.label
                    );
                }
                (Err(_), Err(_)) => {
                    err_count += 1;
                }
                (r1, r2) => {
                    panic!(
                        "{} dirty/{tag}: Group128 vs fast_per_row (no smooth_wdown) status mismatch: g128={}, fr={}",
                        spec.label,
                        r1.is_ok(),
                        r2.is_ok()
                    );
                }
            }
        }

        let mean_cos = if ok_count > 0 {
            cos_sum / (ok_count as f64)
        } else {
            1.0
        };
        eprintln!(
            "[FastRow-Dirty][{}] inputs={} (ok={}, clean_err={}): mean_cos={:.6}, min_cos={:.6} (case='{}')",
            spec.label,
            corpus.len(),
            ok_count,
            err_count,
            mean_cos,
            min_cos,
            min_tag
        );
        assert!(ok_count >= 45, "{} expected >= 45 valid dirty embeddings, got {ok_count}", spec.label);
    }
    assert_no_stray_sidecars_in_models_dir();
}

fn write_temp_unified_geru(gguf_path: &Path, dest_path: &Path) {
    let file = exclusive_read_open(gguf_path).expect("open gguf for standalone unified .geru");
    let mmap = MemoryMappedModel::from_file(&file).expect("mmap gguf");
    let model = GgufModel::parse(std::io::Cursor::new(mmap.data())).expect("parse gguf");
    let tokenizer = GgufTokenizer::from_metadata(&model.metadata).expect("parse tokenizer");
    let d_model = model.hyperparams.embedding_length.max(64);
    let d_ffn = model.hyperparams.feed_forward_length.max(128);
    let n_heads = model.hyperparams.head_count.max(1);
    let n_kv_heads = model.hyperparams.head_count_kv.max(1);
    let head_dim = model.hyperparams.head_dim.max(16);
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let (pinned_norms, pinned_output_norm, _) = extract_all_pinned_norms_and_encoder_globals(
        &model,
        mmap.data(),
        d_model,
        d_ffn,
        q_dim,
        kv_dim,
        head_dim,
        true,
    )
    .expect("extract pinned norms");
    let onload_plan = plan_onload_unified_pack_with_options(&model, true)
        .expect("plan unified_fast_row pack");
    write_standalone_gguf_geru_atomic(
        gguf_path,
        dest_path,
        &model,
        &tokenizer,
        &mmap,
        &pinned_norms,
        &pinned_output_norm,
        &onload_plan,
        4,
        [0x5Au8; 32],
    )
    .expect("write atomic unified standalone .geru");
}

#[test]
fn test_fast_row_sidecar_and_residency_equivalence() {
    let _gpu_guard = GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let mut temp_guard = TempFileGuard::new();

    let anchors = [
        "CUDA Tensor Core INT8 embedding runtime verification",
        "Short query",
        "SELECT id, cosine FROM benchmarks WHERE mode = 'fast_per_row';",
        "混合语料測試 with Arabic مرحبا and math ∑ x_i^2 = 1.0",
        &"repeating-anchor-token ".repeat(64),
        "Detailed explanation of rotary positional embeddings and causal attention masking across 28+ transformer layers.",
    ];

    for spec in MODELS {
        let Some((_geru_path, gguf_path)) = resolve_pair(spec) else {
            return;
        };

        let models_dir = gguf_path.parent().expect("gguf parent dir");
        let before_entries: HashSet<String> = std::fs::read_dir(models_dir)
            .expect("read_dir models_dir before")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();

        // 1. Cold GGUF --fast-per-row (max_vram_mb=None): must create 0 files in models_dir.
        let (cold_single, cold_batch, cap_8_mb) = {
            let mut eng = GeruEngine::open(
                &gguf_path,
                cuda_cfg(true, None),
            )
            .expect("open cold .gguf --fast-per-row");
            assert_fr_no_smooth_wdown_cuda(&eng, &format!("{} cold max_vram_mb=None", spec.label));
            let cold_stats = eng.gpu_memory_stats().expect("cold gpu stats");
            let aligned = eng.gpu.as_ref().unwrap().layer_aligned_bytes();
            let interleaved = eng.gpu.as_ref().unwrap().allow_interleaved();
            let cap_8_mb = budget_mb_for_target_gpu_layers(
                &aligned,
                cold_stats.non_layer_vram_bytes,
                8,
                2,
                interleaved,
            );
            let (s, _) = eng.embed(anchors[0]).expect("cold single embed");
            let (b, _) = eng.embed_batch(&anchors).expect("cold batch embed");
            (s, b, cap_8_mb)
        };
        let after_entries: HashSet<String> = std::fs::read_dir(models_dir)
            .expect("read_dir models_dir after")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            before_entries, after_entries,
            "{}: opening raw .gguf must create 0 new files in {:?}",
            spec.label, models_dir
        );

        // 2. Write standalone unified .geru in temp_dir(), verify geru.layout metadata, reload & compare.
        let standalone_path = temp_guard.track(std::env::temp_dir().join(format!(
            "geru_fast_row_unified_{}_{}.geru",
            std::process::id(),
            spec.label.to_ascii_lowercase().replace('-', "_")
        )));
        let _ = std::fs::remove_file(&standalone_path);
        write_temp_unified_geru(&gguf_path, &standalone_path);

        {
            let f = exclusive_read_open(&standalone_path).expect("open temp standalone .geru");
            let mmap = MemoryMappedModel::from_file(&f).expect("mmap standalone .geru");
            let view = GeruContainerView::parse_and_validate(mmap.data())
                .expect("validate standalone container");
            assert_eq!(
                view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
                Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW),
                "{}: standalone geru.layout must be unified_fast_row",
                spec.label
            );
            assert_eq!(
                view.kv().get(keys::GPU_FAST_PER_ROW),
                Some(&GeruKvValue::Bool(true)),
                "{}: standalone gpu.fast_per_row must be true",
                spec.label
            );
            assert_eq!(
                view.kv().get(keys::GPU_SMOOTH_WDOWN),
                Some(&GeruKvValue::Bool(false)),
                "{}: standalone gpu.smooth_wdown must be false",
                spec.label
            );
        }

        {
            let mut eng_sc = GeruEngine::open(
                &standalone_path,
                cuda_cfg(true, None),
            )
            .expect("reopen standalone unified .geru");
            assert_fr_no_smooth_wdown_cuda(&eng_sc, &format!("{} standalone reload", spec.label));
            let (sc_single, _) = eng_sc.embed(anchors[0]).expect("standalone single embed");
            let (sc_batch, _) = eng_sc.embed_batch(&anchors).expect("standalone batch embed");
            let mut delta = max_abs_diff(&cold_single.fp32, &sc_single.fp32);
            for (c, s) in cold_batch.iter().zip(sc_batch.iter()) {
                delta = delta.max(max_abs_diff(&c.fp32, &s.fp32));
            }
            eprintln!(
                "[FastRow-Matrix][{}] cold vs standalone unified .geru max |Δ| = {:.8}",
                spec.label, delta
            );
            assert_eq!(
                delta, 0.0,
                "{}: standalone reload max |Δ| = {delta:.8e} != 0.0",
                spec.label
            );
        }
        let _ = std::fs::remove_file(&standalone_path);

        // 3. Residency equivalence: target_layers=8 (via budget_mb_for_target_gpu_layers) and max_vram_mb=3072.
        for (res_label, vram_cap, expect_overflow) in [
            ("target_layers=8", cap_8_mb, true),
            ("max_vram_mb=3072", 3072u64, spec.label == "Qwen3-4B"),
        ] {
            let mut eng_res = GeruEngine::open(
                &gguf_path,
                cuda_cfg(true, Some(vram_cap)),
            )
            .unwrap_or_else(|e| panic!("open {} {res_label}: {e}", spec.label));
            assert_fr_no_smooth_wdown_cuda(&eng_res, &format!("{} {res_label}", spec.label));
            let mem_stats = eng_res.gpu_memory_stats().expect("gpu memory stats");
            if expect_overflow {
                assert!(
                    !mem_stats.is_resident
                        && (mem_stats.pinned_ram_layer_count > 0
                            || mem_stats.nvme_stream_layer_count > 0),
                    "{} {res_label} must exercise VRAM overflow (stats={:?})",
                    spec.label,
                    mem_stats
                );
            }
            let (r_single, _) = eng_res.embed(anchors[0]).expect("residency single embed");
            let (r_batch, _) = eng_res.embed_batch(&anchors).expect("residency batch embed");
            let mut delta = max_abs_diff(&cold_single.fp32, &r_single.fp32);
            for (c, r) in cold_batch.iter().zip(r_batch.iter()) {
                delta = delta.max(max_abs_diff(&c.fp32, &r.fp32));
            }
            eprintln!(
                "[FastRow-Residency][{}] {} (pinned={}, ram_ovf={}, nvme={}) max |Δ| = {:.8}",
                spec.label,
                res_label,
                mem_stats.pinned_layer_count,
                mem_stats.pinned_ram_layer_count,
                mem_stats.nvme_stream_layer_count,
                delta
            );
            assert_eq!(
                delta, 0.0,
                "{} {res_label}: max |Δ| = {delta:.8e} != 0.0",
                spec.label
            );
        }
    }
    assert_no_stray_sidecars_in_models_dir();
}

#[test]
fn test_fast_row_500_request_soak_determinism_and_memory() {
    let _gpu_guard = GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    let anchor_texts = [
        "Anchor-0: short query",
        "Anchor-1: medium length semantic retrieval passage covering CUDA Tensor Core INT8 matrix multiplication and Hadamard rotation.",
        "Anchor-2: longer diagnostic passage for 500-request stability soak verification across variable token buckets.",
    ];
    let soak_lens: [usize; 10] = [6, 17, 32, 63, 64, 95, 128, 192, 320, 500];
    let vocab = [
        "vector", "kernel", "memory", "cache", "tensor", "stride", "cosine", "latency",
        "batch", "token", "layer", "norm", "attention", "gate", "down", "soak",
    ];
    let pool_docs: Vec<String> = (0..20)
        .map(|idx| {
            let target_words = soak_lens[idx % soak_lens.len()];
            let mut s = format!("SoakDoc#{idx}:");
            for w in 0..target_words {
                s.push(' ');
                s.push_str(vocab[(idx * 3 + w * 7) % vocab.len()]);
            }
            s
        })
        .collect();

    for spec in MODELS {
        let Some((_geru_path, gguf_path)) = resolve_pair(spec) else {
            return;
        };
        let mut eng = GeruEngine::open(
            &gguf_path,
            cuda_cfg(true, None),
        )
        .expect("open --fast-per-row .gguf for soak");
        assert_fr_no_smooth_wdown_cuda(&eng, &format!("{} soak", spec.label));

        // Warm up max length in soak pool so lazy scratch/rope buffers settle before baseline.
        for doc in &pool_docs {
            let (emb, _) = eng.embed(doc).expect("soak warmup");
            assert_unit_finite(&emb, &format!("{} soak warmup", spec.label));
        }
        let anchor_refs: Vec<MultiResEmbedding> = anchor_texts
            .iter()
            .map(|t| {
                let (e, _) = eng.embed(t).expect("anchor baseline");
                assert_unit_finite(&e, &format!("{} anchor baseline", spec.label));
                e
            })
            .collect();

        let stats_start = eng.gpu_memory_stats().expect("vram stats start");
        let snap_start = get_self_memory_snapshot();
        let rss_start_mib = snap_start.working_set_mb;
        let mut stats_mid = stats_start.clone();
        let mut snap_mid = snap_start;
        let mut worst_anchor_delta = 0.0f32;
        let checkpoints: HashSet<usize> = [0, 125, 250, 375, 499].into_iter().collect();

        for iter in 0..500usize {
            let doc = &pool_docs[iter % pool_docs.len()];
            let (emb, _) = eng
                .embed(doc)
                .unwrap_or_else(|e| panic!("{} soak iter={iter} failed: {e}", spec.label));
            assert_unit_finite(&emb, &format!("{} soak iter={iter}", spec.label));

            if checkpoints.contains(&iter) {
                for (a_idx, a_txt) in anchor_texts.iter().enumerate() {
                    let (a_emb, _) = eng.embed(a_txt).expect("soak anchor check");
                    let d = max_abs_diff(&anchor_refs[a_idx].fp32, &a_emb.fp32);
                    worst_anchor_delta = worst_anchor_delta.max(d);
                    assert_eq!(
                        d, 0.0,
                        "{} soak iter={iter} anchor[{a_idx}] drift={d:.8e}",
                        spec.label
                    );
                }
            }
            if iter == 249 {
                stats_mid = eng.gpu_memory_stats().expect("vram stats mid");
                snap_mid = get_self_memory_snapshot();
            }
        }

        let stats_end = eng.gpu_memory_stats().expect("vram stats end");
        let snap_end = get_self_memory_snapshot();
        let rss_mid_mib = snap_mid.working_set_mb;
        let rss_end_mib = snap_end.working_set_mb;
        let alloc_delta_bytes = stats_end
            .allocated_vram_bytes
            .saturating_sub(stats_start.allocated_vram_bytes);
        let rss_delta_mib = rss_end_mib - rss_start_mib;

        eprintln!(
            "[FastRow-Soak][{}] 500 reqs: anchor_max_|Δ|={:.8} | alloc_vram(B): start={}, mid={}, end={} (Δ={} B) | peak_vram(MiB): {:.2}->{:.2}->{:.2} | RSS(MiB): {:.2}->{:.2}->{:.2} (Δ={:+.2} MiB) | priv_commit(MiB): {:.2}->{:.2}->{:.2}",
            spec.label,
            worst_anchor_delta,
            stats_start.allocated_vram_bytes,
            stats_mid.allocated_vram_bytes,
            stats_end.allocated_vram_bytes,
            alloc_delta_bytes,
            stats_start.peak_vram_mib,
            stats_mid.peak_vram_mib,
            stats_end.peak_vram_mib,
            rss_start_mib,
            rss_mid_mib,
            rss_end_mib,
            rss_delta_mib,
            snap_start.private_commit_mb,
            snap_mid.private_commit_mb,
            snap_end.private_commit_mb,
        );

        assert!(
            alloc_delta_bytes == 0,
            "{} CUDA allocated_vram_bytes grew by {alloc_delta_bytes} B",
            spec.label
        );
        assert!(
            rss_delta_mib <= 32.0,
            "{} host RSS grew by {rss_delta_mib:+.2} MiB (> 32 MiB ceiling)",
            spec.label
        );
    }
    assert_no_stray_sidecars_in_models_dir();
}
