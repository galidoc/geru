//! Token budget tests: the ragged `total_tokens` DoS budget for
//! `embed_batch` and the chunked fallback.
//!
//! Two layers are pinned:
//!
//! 1. **Packer** (`batch::plan_token_budget_chunks`) -- pure deterministic
//!    math: strict in-order consumption, non-empty contiguous chunks that each
//!    satisfy `sum(L_b) <= budget` (or are a single `exceeds_budget` document),
//!    `budget == 0` disabling the cap, empty input.
//!
//! 2. **Engine exactness invariant ("as-if rebatch")** -- a chunked pass must
//!    be byte-identical to re-submitting the same chunk docs as their own
//!    batch(es), and FLOP counters (per-token / per-causal-pair additive)
//!    must stitch exactly. Per-doc byte-identity vs the *oversized monolithic*
//!    pass is NOT the invariant and CANNOT be: the fused-pair 8-token group
//!    quantizer packs the whole concatenated stream, so a group's max-abs
//!    scale can absorb the neighboring doc's tokens at doc boundaries in the
//!    monolithic pass, while a sub-batch re-quantizes those tail/head tokens
//!    with padding. Both groupings are valid; the chunk decomposition
//!    replicates only the as-if-rebatch grouping.
//!    The tests force a tiny budget in-process (`GERU_TOTAL_TOKEN_BUDGET`,
//!    read per call per the `geru_env::var_guess` convention -- no OnceLock
//!    caching) through a synthetic MiniTest model and compare BIT PATTERNS
//!    (`f32::to_bits`) of every `MultiResEmbedding` payload, plus the full
//!    `FlopCounter`.
//!
//! Deliberately out of scope (by design in `src/engine/`):
//! `embed_late_chunks` (cross-document `BranchedCausal` coupling -- chunking
//! would CHANGE semantics), `rerank` (never concatenates candidates), and
//! `embed_with_prefix_cache` (single request per call).

use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
use geru_rt::{FlopCounter, MultiResEmbedding, batch::plan_token_budget_chunks};

/// Serializes every env-touching test (the budget is read per call).
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Building block of the synthetic batches: deterministic pseudo-random token
/// ids well inside the 256-token MiniTest vocab (avoiding the 253..=255
/// im_start/im_end/eos specials).
fn synthetic_tokens(len: usize, seed: u64) -> Vec<u32> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 250 + 1) as u32
        })
        .collect()
}

/// Model + the persisted requant shadow (`<fname>.geru`), for cleanup.
fn clean_model_files(path: &std::path::Path) {
    let _ = std::fs::remove_file(path);
    if let Some(fname) = path.file_name() {
        let _ = std::fs::remove_file(path.with_file_name(format!("{}.geru", fname.to_string_lossy())));
    }
}

fn make_mini_test_model(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("geru_batch_budget_{}.gguf", tag));
    clean_model_files(&path);
    let size = generate_canonical_gguf_v3(&path, ModelArchPreset::MiniTest, None, None)
        .expect("MiniTest GGUF generation");
    assert!(size > 0);
    path
}

fn open_mini_test(tag: &str) -> (GeruEngine, std::path::PathBuf) {
    let path = make_mini_test_model(tag);
    let engine = GeruEngine::open(&path, EngineConfig::default()).expect("MiniTest open");
    (engine, path)
}

fn open_mini_test_cpu(tag: &str) -> (GeruEngine, std::path::PathBuf) {
    let path = make_mini_test_model(tag);
    let engine = GeruEngine::open(
        &path,
        EngineConfig {
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("MiniTest CPU open");
    (engine, path)
}

/// In-process env override with restore-on-drop -- the budget is parsed per
/// call (`geru_env::total_token_budget`), so setting it before the call is the
/// supported timing.
struct BudgetGuard {
    original: Option<String>,
}

impl BudgetGuard {
    fn set(value: &str) -> Self {
        let original = std::env::var("GERU_TOTAL_TOKEN_BUDGET").ok();
        std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", value);
        BudgetGuard { original }
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        match self.original.take() {
            Some(v) => std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", v),
            None => std::env::remove_var("GERU_TOTAL_TOKEN_BUDGET"),
        }
    }
}

/// Byte-identity comparison of every `MultiResEmbedding` payload (bit patterns,
/// so even a NaN payload cannot hide).
fn assert_res_identical(a: &MultiResEmbedding, b: &MultiResEmbedding, what: &str) {
    assert_eq!(
        a.fp32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.fp32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "{}: fp32 payload NOT byte-identical",
        what
    );
    assert_eq!(a.int8, b.int8, "{}: int8 payload NOT identical", what);
    assert_eq!(
        a.int8_scale.to_bits(),
        b.int8_scale.to_bits(),
        "{}: int8_scale NOT identical",
        what
    );
    assert_eq!(
        a.binary_u64, b.binary_u64,
        "{}: binary payload NOT identical",
        what
    );
}

// 1. Packer unit tests

/// Field-wise FlopCounter aggregation for stitching (engine.rs exposes the
/// public fields but no `Add` impl).
fn add_flops(dst: &mut FlopCounter, src: &FlopCounter) {
    dst.rmsnorm_flops += src.rmsnorm_flops;
    dst.qkv_flops += src.qkv_flops;
    dst.rope_flops += src.rope_flops;
    dst.gqa_flops += src.gqa_flops;
    dst.attn_out_flops += src.attn_out_flops;
    dst.ffn_flops += src.ffn_flops;
    dst.output_norm_flops += src.output_norm_flops;
}

#[test]
fn test_budget_packer_mixed_skew_greedy_in_order() {
    let lens = [3usize, 9, 17, 40, 65, 128, 200, 5, 33];
    let budget = 129usize; // deliberately non-power-of-two, small vs sum=500

    let chunks = plan_token_budget_chunks(&lens, budget);
    assert!(!chunks.is_empty());

    // Each chunk is within budget, or is exactly one oversized document.
    for (n, c) in chunks.iter().enumerate() {
        assert!(c.num_docs >= 1, "chunk {} is empty", n);
        if c.exceeds_budget {
            assert_eq!(c.num_docs, 1, "exceeds_budget chunk {} must be a single doc", n);
            assert!(lens[c.start_doc] > budget, "chunk {} mislabeled oversized", n);
        } else {
            assert!(c.total_tokens <= budget, "chunk {} exceeds the budget", n);
        }
        assert_eq!(
            c.total_tokens,
            lens[c.start_doc..c.end_doc()].iter().sum::<usize>(),
            "chunk {} total_tokens must equal Î£ L_b of its slice",
            n
        );
    }

    // Contiguity + full coverage in original order.
    let mut cursor = 0usize;
    for c in &chunks {
        assert_eq!(c.start_doc, cursor, "chunks must pack strictly in order");
        cursor = c.end_doc();
    }
    assert_eq!(cursor, lens.len(), "chunks must cover every document exactly once");

    // Expected greedy layout for these lens (independent hand derivation):
    // [3,9,17,40]=69 (65 would make 134>129) | [65] (128 would make 193>129)
    // | [128] | [200] oversized-single | [5,33]=38.
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(
        layout,
        vec![
            (0, 4, 69, false),
            (4, 1, 65, false),
            (5, 1, 128, false),
            (6, 1, 200, true),
            (7, 2, 38, false),
        ],
        "greedy in-order packing layout mismatch"
    );
}

#[test]
fn test_budget_packer_degenerate_single_doc_and_zero_budget() {
    // budget == 0 disables the cap: one monolithic chunk, not oversized.
    let chunks = plan_token_budget_chunks(&[4usize, 2, 8], 0);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0], geru_rt::batch::TokenBudgetChunk {
        start_doc: 0,
        num_docs: 3,
        total_tokens: 14,
        exceeds_budget: false,
    });

    // A single document longer than the budget: exactly one chunk, flagged.
    let chunks = plan_token_budget_chunks(&[300usize], 128);
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].exceeds_budget);
    assert_eq!(chunks[0].num_docs, 1);

    // Every document oversized -> one chunk per document, order preserved.
    let chunks = plan_token_budget_chunks(&[70usize, 80, 90], 64);
    let layout: Vec<(usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 1, true), (1, 1, true), (2, 1, true)]);

    // Exact-boundary fit must NOT split.
    let chunks = plan_token_budget_chunks(&[64usize, 64], 64);
    assert_eq!(chunks.len(), 2);
    for c in &chunks {
        assert!(!c.exceeds_budget && c.total_tokens == 64);
    }

    // Empty input.
    assert!(plan_token_budget_chunks(&[], 128).is_empty());

    // Single tiny doc, large budget.
    let chunks = plan_token_budget_chunks(&[5usize], 1024);
    assert_eq!(chunks.len(), 1);
    assert!(!chunks[0].exceeds_budget);
}

// 2. Engine exactness: chunked == as-if-rebatch reference (bit patterns +
//    FLOP stitching). NOTE: byte-identity vs the oversized MONOLITHIC pass is
//    physically unattainable -- in a monolithic fused pass, the 8-token group
//    quantization groups can span document boundaries (a group's max-abs scale
//    absorbs the neighboring doc's tokens), so sub-batch re-quantization is a
//    different (equally valid) grouping. The invariant is then: chunk
//    decomposition == the same docs submitted as their own batches ("as-if
//    rebatch", and per-doc identity holds only for docs whose groups do not
//    cross a chunk cut).

#[test]
fn test_engine_batch_chunks_equal_rebatch_reference() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("identity");

    // 9 docs, sum(L_b) = 500; budget 129 forces 5 sub-batches incl. one
    // oversized single-document chunk.
    let lens = [3usize, 9, 17, 40, 65, 128, 200, 5, 33];
    let seqs: Vec<Vec<u32>> =
        lens.iter().enumerate().map(|(i, &l)| synthetic_tokens(l, 0x9E3779B97F4A7C15 + i as u64)).collect();
    let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
    assert_eq!(total_tokens, 500);

    // Reference: AS-IF REBATCH -- each chunk re-submitted as its own batch
    // (budget disabled -> monolithic path per reference call).
    let chunks = plan_token_budget_chunks(&lens, 129);
    let mut rebatch_stitched: Vec<MultiResEmbedding> = Vec::new();
    let mut flops_rebatch = FlopCounter::default();
    for c in &chunks {
        let slice: Vec<Vec<u32>> = seqs[c.start_doc..c.end_doc()].to_vec();
        let (mut res, flops) = engine.embed_batch_budgeted(slice).expect("rebatch reference");
        add_flops(&mut flops_rebatch, &flops);
        rebatch_stitched.append(&mut res);
    }

    // Chunked fallback: tiny budget -> decomposed passes.
    let _budget = BudgetGuard::set("129");
    let (chunked, flops_chunked) =
        engine.embed_batch_budgeted(seqs.clone()).expect("chunked pass");
    assert_eq!(chunked.len(), rebatch_stitched.len(), "stitching must preserve document count");
    for (m, c) in rebatch_stitched.iter().zip(chunked.iter()) {
        assert_res_identical(m, c, "chunked pass vs as-if-rebatch reference");
    }
    assert_eq!(
        flops_rebatch, flops_chunked,
        "FLOP counters must stitch exactly (compare() includes every field)"
    );

    // Fast path: a budget the whole batch fits under must equal the
    // unbudgeted monolithic pass bit-for-bit (one integer compare of overhead,
    // same monolithic path).
    let _mono = BudgetGuard::set("0");
    let (mono, flops_mono) = engine.embed_batch_budgeted(seqs.clone()).expect("monolithic pass");
    drop(_mono);

    let _fat = BudgetGuard::set("4096");
    let (fast, flops_fast) = engine.embed_batch_budgeted(seqs).expect("fast-path pass");
    for (m, f) in mono.iter().zip(fast.iter()) {
        assert_res_identical(m, f, "fast path");
    }
    assert_eq!(flops_mono, flops_fast, "fast-path FLOPs must equal monolithic");

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_engine_single_doc_over_budget_honored_one_shot() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("single");

    // ONE document of 200 tokens, budget 129 -> honored, never hard-rejected.
    let seq = synthetic_tokens(200, 0xD1B54A32D192ED03);

    let _disabler = BudgetGuard::set("0");
    let (mono, flops_mono) = engine.embed_batch_budgeted(vec![seq.clone()]).expect("reference");
    drop(_disabler);

    let _budget = BudgetGuard::set("129");
    let (honored, flops_honored) =
        engine.embed_batch_budgeted(vec![seq.clone()]).expect("single oversized doc");

    assert_eq!(honored.len(), 1);
    assert_res_identical(&honored[0], &mono[0], "single oversized doc one-shot");
    assert_eq!(flops_honored, flops_mono);

    // The public text entry point takes the same escape (never rejects).
    let long_text: String = "abdefghijklmnop".repeat(40); // >= 1 token per char class
    let (r_budget, _) = engine.embed_batch(&[long_text.as_str()]).expect("text-over-budget");
    drop(_budget);
    let _disabler = BudgetGuard::set("0");
    let (r_mono, _) = engine.embed_batch(&[long_text.as_str()]).expect("text reference");
    assert_eq!(r_budget.len(), r_mono.len());
    assert_res_identical(&r_budget[0], &r_mono[0], "text single oversized doc");

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_engine_text_batch_budgeted_identity_and_empty() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("texts");

    // Mixed-skew texts; each ASCII char is <= 1 token, so all three are > 32.
    let texts: [&str; 3] = [
        "abdefghijklmnopqrstu",
        "vwxyz0123456789+-*/=<>",
        "short",
    ];

    let _disabler = BudgetGuard::set("0");
    let (mono, flops_mono) = engine.embed_batch(&texts).expect("text monolithic");
    drop(_disabler);
    assert_eq!(mono.len(), 3);
    assert!(flops_mono.total_flops() > 0);

    // The chunker decomposes these lens into single-doc chunks at budget 24,
    // so the reference is each doc as its own batch (as-if rebatch).
    let _budget = BudgetGuard::set("24"); // forces per-doc passes
    let (chunked, flops_chunked) = engine.embed_batch(&texts).expect("text chunked");
    let mut rebatch_stitched: Vec<MultiResEmbedding> = Vec::new();
    let mut flops_rebatch = FlopCounter::default();
    drop(_budget);
    for text in texts.iter() {
        let _disabler = BudgetGuard::set("0");
        let (mut res, flops) = engine.embed_batch(std::slice::from_ref(text)).expect("rebatch ref");
        add_flops(&mut flops_rebatch, &flops);
        rebatch_stitched.append(&mut res);
        drop(_disabler);
    }
    assert_eq!(chunked.len(), rebatch_stitched.len(), "text stitch count");
    for (m, c) in rebatch_stitched.iter().zip(chunked.iter()) {
        assert_res_identical(m, c, "text chunked vs as-if-rebatch reference");
    }
    assert_eq!(
        flops_rebatch, flops_chunked,
        "text batch FLOP counters must stitch exactly"
    );

    // 0 docs -> unchanged (empty, zero flops) in both entry points.
    let (empty, flops_empty) = engine
        .embed_batch_budgeted(Vec::new())
        .expect("empty token batch");
    assert!(empty.is_empty());
    assert_eq!(flops_empty, FlopCounter::default());
    let (empty_texts, _) = engine.embed_batch(&[]).expect("empty text batch");
    assert!(empty_texts.is_empty());

    drop(engine);
    clean_model_files(&path);
}

/// The default budget constant must be resolvable from the registry docs:
/// 32,768 (32 KiB-token fence), and the env override must win over it.
#[test]
fn test_budget_default_and_env_override_plus_default_value() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        geru_rt::geru_env::EMBED_TOTAL_TOKEN_BUDGET_DEFAULT,
        32 * 1024,
        "EMBED_TOTAL_TOKEN_BUDGET_DEFAULT must be 32,768 tokens"
    );
    // Unset -> default (restored by guard even if the test env is odd-limit).
    let had = std::env::var("GERU_TOTAL_TOKEN_BUDGET").ok();
    std::env::remove_var("GERU_TOTAL_TOKEN_BUDGET");
    assert_eq!(geru_rt::geru_env::total_token_budget(), 32 * 1024);
    std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", "9");
    assert_eq!(geru_rt::geru_env::total_token_budget(), 9);
    std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", "0"); // legal off-switch
    assert_eq!(geru_rt::geru_env::total_token_budget(), 0);
    // Garbage value fails open to the documented default (var_guess parse-fail
    // -> unwrap_or(default)); it must NOT disable or panic.
    std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", "not-a-number");
    assert_eq!(geru_rt::geru_env::total_token_budget(), 32 * 1024);
    match had {
        Some(v) => std::env::set_var("GERU_TOTAL_TOKEN_BUDGET", v),
        None => std::env::remove_var("GERU_TOTAL_TOKEN_BUDGET"),
    }
}

// 3. Degenerate-document semantics for the ragged path.
//
// An `L_b = 0` (empty) document in the fused batch must not underflow the
// sliced final layer's `cu_seqlens[b+1] - 1` gather -- which would panic when
// the empty doc sits first/last/alone or silently corrupt neighbors in middle
// placement via wrapped residual/FFN scatter. Defined semantics (engine.rs
// `embed_batch_budgeted`): empty docs are compacted out as-if-removed before
// every dispatch path (budget=0 / single-doc escape / fast / chunked); each
// empty slot returns a defined ZERO row with ZERO FLOPs.
//
// Exactness note: with compaction, the regular docs of a with-empties call
// are the literally identical computation to the same batch without the
// empties -- this is achievable because an empty doc owns ZERO stream tokens
// (0-length cu windows add no stream positions), so the "as-if removed"
// property is exact for outputs AND flops, unlike the L_b=1 case where
// removing the doc shifts later stream offsets and re-packs the fused-pair
// 8-token quantizer groups (removal changes its neighbors' quantization scales
// -- grouped-quantizer physics, same class as the monolith-vs-chunk split;
// hence only bit-STABILITY across identical runs is pinned for L_b=1, never
// an as-if-removed identity).

/// A defined empty-document result row must be exactly zero in every
/// multi-resolution payload (fp32/fp16 zero bits, int8 all 0,
/// int8_scale = +0.0, binary all-clear) with a real (non-slot) dim.
fn assert_zero_row(e: &MultiResEmbedding, what: &str) {
    assert!(e.dim > 0, "{}: zero row must still be a real d_mrl row", what);
    assert!(
        e.fp32.iter().all(|&x| x.to_bits() == 0f32.to_bits()),
        "{}: fp32 payload of an empty-doc row must be exactly +0.0",
        what
    );
    assert!(
        e.fp16.iter().all(|&x| x == 0u16),
        "{}: fp16 payload of an empty-doc row must be exactly +0.0",
        what
    );
    assert!(
        e.int8.iter().all(|&x| x == 0),
        "{}: int8 payload of an empty-doc row must be all 0",
        what
    );
    assert_eq!(
        e.int8_scale.to_bits(),
        0f32.to_bits(),
        "{}: int8_scale of an empty-doc row must be exactly +0.0",
        what
    );
    assert!(
        e.binary_u64.iter().all(|&w| w == 0),
        "{}: binary payload of an empty-doc row must be all-clear",
        what
    );
}

#[test]
fn test_engine_empty_docs_as_if_removed_neutral() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("empty_batch");

    let a = synthetic_tokens(9, 0xA17A1);
    let b = synthetic_tokens(7, 0xB2B27);
    let c = synthetic_tokens(12, 0xC3C33);
    // Empties at positions 0, middle, and last: [E, A, E, B, C, E].
    let with_empties: Vec<Vec<u32>> = vec![Vec::new(), a.clone(), Vec::new(), b.clone(), c.clone(), Vec::new()];

    // Reference: the SAME batch WITHOUT the empties ("as-if removed").
    let _disabler = BudgetGuard::set("0");
    let (refs, flops_ref) = engine
        .embed_batch_budgeted(vec![a.clone(), b.clone(), c.clone()])
        .expect("without-empties monolithic reference");
    assert_eq!(refs.len(), 3);

    // (i) budget = 0: raw monolithic dispatch.
    let (got, flops_got) =
        engine.embed_batch_budgeted(with_empties.clone()).expect("with-empties (budget 0)");
    assert_eq!(got.len(), 6, "one row per ORIGINAL slot, empties included");
    for (slot, ref_idx) in [(1usize, 0usize), (3, 1), (4, 2)] {
        assert_res_identical(&got[slot], &refs[ref_idx], "regular doc with empties present == as-if-removed");
    }
    assert_zero_row(&got[0], "empty slot 0");
    assert_zero_row(&got[2], "empty slot 2");
    assert_zero_row(&got[5], "empty slot 5");
    assert_eq!(
        flops_got, flops_ref,
        "an empty doc must contribute ZERO flops (outputs AND counters as-if-removed)"
    );
    drop(_disabler);

    // (ii) Fast path (total <= budget): same contract one compare later.
    let _fat = BudgetGuard::set("4096");
    let (got_fast, flops_fast) =
        engine.embed_batch_budgeted(with_empties.clone()).expect("with-empties (fast path)");
    for (slot, ref_idx) in [(1usize, 0usize), (3, 1), (4, 2)] {
        assert_res_identical(&got_fast[slot], &refs[ref_idx], "fast path regular doc == as-if-removed");
    }
    for slot in [0usize, 2, 5] {
        assert_zero_row(&got_fast[slot], "fast path empty slot");
    }
    assert_eq!(flops_fast, flops_ref, "fast path zero FLOP contribution");
    drop(_fat);

    // (iii) The degenerate ALL-empty batch: every slot a zero row, no fused
    // pass at all, default (zero) flops.
    let dis2 = BudgetGuard::set("0");
    let (all_empty, flops_all) = engine
        .embed_batch_budgeted(vec![Vec::new(), Vec::new(), Vec::new()])
        .expect("all-empty batch");
    assert_eq!(all_empty.len(), 3);
    for e in all_empty.iter() {
        assert_zero_row(e, "all-empty slot");
    }
    assert_eq!(flops_all, FlopCounter::default(), "all-empty batch runs no fused pass");
    drop(dis2);

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_engine_single_token_docs_l1_defined_and_bit_stable() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("single_layer");

    // L_b = 1 docs (cu windows of length exactly 1; LastToken pooling picks
    // eos_p = cu[b] = the doc's own single token, p_target = seq_len-1 = 0 --
    // no underflow) mixed between regular docs, budget disabled so the raw
    // ragged path is exercised directly.
    let seqs = vec![
        synthetic_tokens(9, 0x9A901),
        synthetic_tokens(1, 0x1111B),
        synthetic_tokens(7, 0x7C77D),
        synthetic_tokens(1, 0x1212F),
    ];
    let _disabler = BudgetGuard::set("0");

    // Double run of the identical batch MUST be bit-stable (identical runs
    // share identical stream offsets, so grouped-quantizer physics cannot
    // drift -- this pins "well-defined", NOT an as-if-removed identity).
    let (r1, f1) = engine.embed_batch_budgeted(seqs.clone()).expect("L=1 run 1");
    let (r2, f2) = engine.embed_batch_budgeted(seqs.clone()).expect("L=1 run 2");
    assert_eq!(r1.len(), 4, "window length exactly 1 must yield its own row");
    for (x, y) in r1.iter().zip(r2.iter()) {
        assert_res_identical(x, y, "L_b=1 doc bit-stability across identical runs");
    }
    assert_eq!(f1, f2, "L_b=1 batch FLOPs bit-stable too");

    // A lone single-token document is equally well-defined on its own.
    let (single, _) = engine
        .embed_batch_budgeted(vec![synthetic_tokens(1, 0x1E1E5)])
        .expect("lone L=1 doc");
    assert_eq!(single.len(), 1);
    let bits: Vec<u32> = single[0].fp32.iter().map(|x| x.to_bits()).collect();
    assert!(
        bits.iter().any(|b| *b != 0),
        "an L=1 doc is a REAL (non-empty) document: its row must not be the zero row"
    );

    // L=1 docs must also survive the chunked path with zeros in the lens.
    drop(_disabler);
    let _budget = BudgetGuard::set("10");
    let (l1_chunked, f_chunk_a) = engine
        .embed_batch_budgeted(seqs.clone())
        .expect("L=1 batch through the tiny-budget chunked path");
    let (l1_chunked2, f_chunk_b) = engine
        .embed_batch_budgeted(seqs.clone())
        .expect("L=1 chunked repeat");
    assert_eq!(l1_chunked.len(), 4);
    for (x, y) in l1_chunked.iter().zip(l1_chunked2.iter()) {
        assert_res_identical(x, y, "L=1 chunked bit-stability");
    }
    assert_eq!(f_chunk_a, f_chunk_b);

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_budget_packer_zero_length_docs() {
    // Zero-cost docs interleave; budget 12; hand-derived greedy layout:
    // [0,5,0,0,7] pack to sum=12 (the running 0s never split the chunk), then
    // the next doc (12 tokens) would push 24 > 12 -> close; it forms its own
    // exact-fit chunk. NO infinite loop (i advances every append).
    let lens = [0usize, 5, 0, 0, 7, 12];
    let chunks = plan_token_budget_chunks(&lens, 12);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 5, 12, false), (5, 1, 12, false)]);

    // An all-zero-cost chunk is legal (sum(L_b) = 0 <= budget) and must still
    // terminate: three zeros at once.
    let chunks = plan_token_budget_chunks(&[0usize, 0, 0], 5);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 3, 0, false)]);

    // Zeros around an oversized doc: the zero NEVER gets absorbed into the
    // oversized single-document chunk (that stays exactly one doc).
    let lens = [7usize, 0];
    let chunks = plan_token_budget_chunks(&lens, 3);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 1, 7, true), (1, 1, 0, false)]);
    let lens = [0usize, 7, 0];
    let chunks = plan_token_budget_chunks(&lens, 3);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 1, 0, false), (1, 1, 7, true), (2, 1, 0, false)]);

    // Budget exactly consumed by a doc sequence with zeros trailing it: the
    // trailing zeros must NOT be split off (`0 <= budget - total` holds even
    // at an exhausted total).
    let chunks = plan_token_budget_chunks(&[3usize, 0, 0, 4], 7);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 4, 7, false)]);

    // budget == 0 (cap off): zeros ride the monolithic chunk unchanged.
    let chunks = plan_token_budget_chunks(&[0usize, 0, 0], 0);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 3, 0, false)]);
    let chunks = plan_token_budget_chunks(&[5usize, 0, 9], 0);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|c| (c.start_doc, c.num_docs, c.total_tokens, c.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 3, 14, false)]);

    // In-order legality property for every zero-interleaved case above.
    for (lens, budget) in [
        (&[0usize, 5, 0, 0, 7, 12][..], 12usize),
        (&[0usize, 0, 0][..], 5),
        (&[7usize, 0][..], 3),
        (&[0usize, 7, 0][..], 3),
        (&[3usize, 0, 0, 4][..], 7),
        (&[0usize, 0, 0][..], 0),
        (&[5usize, 0, 9][..], 0),
    ] {
        let chunks = plan_token_budget_chunks(lens, budget);
        let mut cursor = 0usize;
        for (n, c) in chunks.iter().enumerate() {
            assert!(c.num_docs >= 1, "zero-interleaved case {:?}/{budget}: chunk {} empty", lens, n);
            if c.exceeds_budget {
                assert_eq!(c.num_docs, 1, "chunk {} oversized-single mislabeled", n);
                assert!(lens[c.start_doc] > budget);
            } else if budget > 0 {
                // budget == 0 means the cap is OFF (monolithic chunk) -- no
                // budget constraint applies to it by construction.
                assert!(c.total_tokens <= budget, "chunk {} over budget", n);
            }
            assert_eq!(
                c.total_tokens,
                lens[c.start_doc..c.end_doc()].iter().sum::<usize>(),
                "chunk {} Σ mismatch",
                n
            );
            assert_eq!(c.start_doc, cursor, "chunk {} must pack strictly in order", n);
            cursor = c.end_doc();
        }
        assert_eq!(cursor, lens.len(), "chunks must cover every doc exactly once");
    }
}

#[test]
fn test_engine_chunk_cut_lands_between_empty_docs() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("budget_cut");

    let a = synthetic_tokens(5, 0xA55A1);
    let b = synthetic_tokens(4, 0xB44B2);
    let c = synthetic_tokens(6, 0xC66C3);
    // Original order: [E, E, A, B, E, C] -- compacted lens are [5, 4, 6].
    // Hand-derived placements at budget 9: A+B = 9 (budget EXACTLY consumed
    // by the A/B sub-batch whose boundary sits immediately AFTER the E,E run
    // -- i.e. the cut lands between the empty docs and C), then C alone.
    let with_empties: Vec<Vec<u32>> =
        vec![Vec::new(), Vec::new(), a.clone(), b.clone(), Vec::new(), c.clone()];

    // The packer arithmetic must confirm the cut placement on the compacted
    // lens (engine never hands it zeros -- compaction is upstream).
    let chunks = geru_rt::batch::plan_token_budget_chunks(&[5usize, 4, 6], 9);
    let layout: Vec<(usize, usize, usize, bool)> =
        chunks.iter().map(|ch| (ch.start_doc, ch.num_docs, ch.total_tokens, ch.exceeds_budget)).collect();
    assert_eq!(layout, vec![(0, 2, 9, false), (2, 1, 6, false)]);

    // Reference: same compacted batch, same budget, NO empties (identical
    // chunk decomposition -- empties must not alter the cut layout either).
    let _budget = BudgetGuard::set("9");
    let (refs, flops_ref) = engine
        .embed_batch_budgeted(vec![a.clone(), b.clone(), c.clone()])
        .expect("cut reference");
    let (got, flops_got) =
        engine.embed_batch_budgeted(with_empties.clone()).expect("empties at a chunk cut");
    assert_eq!(got.len(), 6);
    for (slot, ref_idx) in [(2usize, 0usize), (3, 1), (5, 2)] {
        assert_res_identical(&got[slot], &refs[ref_idx], "regular doc across an empty-run cut == as-if-removed");
    }
    for slot in [0usize, 1, 4] {
        assert_zero_row(&got[slot], "empty slot at cut");
    }
    assert_eq!(flops_got, flops_ref, "zero FLOP contribution through the cut");
    drop(_budget);

    // Alternative budget where the cut lands right ON the empty slots'
    // original window (doc order [E, A(9), E] with budget 9: compacted lens
    // [9] = one single exact-budget doc chunk; the empties surround it).
    let a9 = synthetic_tokens(9, 0x99A15);
    let (res, _) = engine
        .embed_batch_budgeted(vec![Vec::new(), a9.clone(), Vec::new()])
        .expect("empties around an exactly-budget single-doc chunk");
    assert_eq!(res.len(), 3);
    assert_zero_row(&res[0], "empty before exact-budget doc");
    assert_zero_row(&res[2], "empty after exact-budget doc");
    let _disabler = BudgetGuard::set("0");
    let (ref9, _) = engine
        .embed_batch_budgeted(vec![a9.clone()])
        .expect("a9 monolithic reference");
    assert_res_identical(&res[1], &ref9[0], "exact-budget doc between empties == its own batch");

    drop(engine);
    clean_model_files(&path);
}

// 4. Per-document position correctness fence (`L_b <= context_length`).
//
// `max_position_embeddings` IS the GGUF `{arch}.context_length` KV
// (`src/gguf.rs`, fallback 32768; the MiniTest preset generates 32768). RoPE
// applies per-document LOCAL positions 0..L_b-1 on the ragged concat path, so
// a document beyond the trained context computes with positions the model was
// never trained on -- wrong output, not slow output. Hence the fence is
// hard-on (no env, no budget escape) and rejects EVEN A LONE DOCUMENT
// (`embed_batch_budgeted` -> Err), which is exactly where it DIFFERS from the
// total-token budget escape ("never reject oversized" = resource escape only;
// this distinction is enforced by `geru_env` + the engine doc comments).
//
// Reject-path economics: the fence is evaluated O(1)-per-doc at batch entry
// BEFORE scratch growth, chunk packing, or any fused pass, so an over-bound
// doc is dismissed without allocating/running O(L_b^2) attention or growing
// the 32k-token scratch.

/// The MiniTest preset's written `{arch}.context_length` (generator.rs).
const MINI_POSITION_BOUND: usize = 32 * 1024;

/// MiniTest with a small custom `{arch}.context_length` (test-support
/// override in `generator.rs::generate_canonical_gguf_v3_with_context_length`)
/// so the fence's PASS side (boundary-inclusive doc + regular chunk passes)
/// is observable cheaply.
fn open_mini_test_ctx(tag: &str, ctx: u32) -> (GeruEngine, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!("geru_batch_posfence_{}.gguf", tag));
    clean_model_files(&path);
    let size = geru_rt::generator::generate_canonical_gguf_v3_with_context_length(
        &path,
        ModelArchPreset::MiniTest,
        None,
        None,
        Some(ctx),
    )
    .expect("MiniTest (custom context_length) GGUF generation");
    assert!(size > 0);
    let engine = GeruEngine::open(&path, EngineConfig::default()).expect("MiniTest open");
    (engine, path)
}

#[test]
fn test_batch_single_doc_over_context_rejected_even_one_shot() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("single_doc");

    // ONE document just over the preset bound (+1 token): "just +1..+50 tokens"
    // edge case -- cheap REJECT, the pre-check dismisses it before any
    // 32k-token fused pass could run (no O(L_b^2) attention, no 32768->65536
    // scratch growth, no OOM class on the reject path).
    let seq = synthetic_tokens(MINI_POSITION_BOUND + 1, 0x7951A);

    // (i) Resource cap fully disabled (budget = 0): the correctness fence
    // is NOT escapable -- Err even though the token-budget cap is off entirely.
    let _disabler = BudgetGuard::set("0");
    let err = engine
        .embed_batch_budgeted(vec![seq.clone()])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(&format!("{} tokens", MINI_POSITION_BOUND + 1)),
        "fence error must name the doc length: {}",
        err
    );
    assert!(
        err.contains(&MINI_POSITION_BOUND.to_string()),
        "fence error must name the model bound: {}",
        err
    );
    assert!(
        err.contains("context_length"),
        "fence error must name the bound's source: {}",
        err
    );
    assert!(
        err.contains("0-based slot 0"),
        "fence error must name the offending doc index: {}",
        err
    );
    drop(_disabler);

    // (ii) Single-doc budget escape (budget 129 < doc length): STILL Err.
    // The "never reject oversized" budget escape is a RESOURCE escape and does
    // NOT extend to positions (by engine context-length policy).
    let _budget = BudgetGuard::set("129");
    let err = engine
        .embed_batch_budgeted(vec![seq.clone()])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("position correctness fence"),
        "{}",
        err
    );
    drop(_budget);

    // (iii) Text-level entry rejects through the same fence with the same
    // message class (the shared policy beside the tokenized API).
    let long_text = "a".repeat(MINI_POSITION_BOUND + 100); // >= bound+100 tokens (no 'a' merge in the MiniTest merges table)
    let err = engine
        .embed_batch(&[long_text.as_str()])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("position correctness fence"),
        "text entry must share the fence message class: {}",
        err
    );

    // (iv) State-cleanliness check: after three rejected calls, a VALID call
    // is bit-identical to the same call on a freshly opened engine -- nothing
    // half-written leaked into the scratchpad/rope tape before the fence (it
    // only ever reads seqs + open-time model metadata; scratch growth lives
    // inside embed_batch_fused, always downstream of the fence).
    let valid = vec![synthetic_tokens(9, 0xFA9C1), synthetic_tokens(5, 0xFA9C2)];
    let (after, flops_after) = engine
        .embed_batch_budgeted(valid.clone())
        .expect("valid call after rejects");
    drop(engine);
    let (mut fresh, _) = open_mini_test("fresh_single");
    let (reference, _) = fresh.embed_batch_budgeted(valid.clone()).expect("fresh reference");
    assert_eq!(after.len(), reference.len());
    for (x, y) in after.iter().zip(reference.iter()) {
        assert_res_identical(x, y, "valid call after rejects == fresh engine");
    }
    assert!(flops_after.total_flops() > 0);
    drop(fresh);

    clean_model_files(&path);
}

#[test]
fn test_batch_boundary_inclusive_doc_at_context_passes() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test_ctx("ctx_bound", 512);

    // Convention evidence (inclusive): local positions run 0..L_b-1, so a
    // doc of EXACTLY context_length tokens occupies 0..511 -- every position
    // inside the trained window; the open-time arena convention allocates
    // row-exact `max_seq_len` rows (`EphemeralKvScratchpad::new`, engine.rs
    // open path), so the last position of a bound-length doc is the
    // representable maximum, not an overflow.
    let at_bound = synthetic_tokens(512, 0x7B01);
    let (res_at, flops_at) = engine
        .embed_batch_budgeted(vec![at_bound.clone()])
        .expect("a doc EXACTLY at the bound must PASS (inclusive fence)");
    assert_eq!(res_at.len(), 1);
    assert!(flops_at.total_flops() > 0, "boundary doc must be REAL computed work");
    assert!(
        res_at[0].fp32.iter().any(|&x| x.to_bits() != 0),
        "boundary doc's embedding must be a nonzero row"
    );
    assert!(res_at[0].dim > 0);

    // One past the bound -> Err (the fence's exclusive side).
    let over = synthetic_tokens(513, 0x7B02);
    let err = engine
        .embed_batch_budgeted(vec![over.clone()])
        .unwrap_err()
        .to_string();
    assert!(err.contains("513 tokens"), "{}", err);
    assert!(err.contains("context_length = 512"), "{}", err);

    // A boundary-exact doc inside a ragged batch passes equally (the
    // per-doc max, not total_tokens, owns the fence).
    let small = synthetic_tokens(9, 0x7B03);
    let (two, _) = engine
        .embed_batch_budgeted(vec![at_bound.clone(), small.clone()])
        .expect("boundary doc within a ragged batch");
    assert_eq!(two.len(), 2);
    if engine.active_backend() == "CUDA" {
        // On CUDA, [512] uses unchunked single-pass (L1 collapse + cross-layer norm fuse) while
        // [512, 9] (= 521 > CUDA_CAUSAL_CHUNK_TOKENS=512) triggers 512t causal chunking -> 1 ULP drift.
        let max_diff = two[0]
            .fp32
            .iter()
            .zip(res_at[0].fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-5,
            "CUDA 512t chunked vs unchunked boundary doc drift too large: {}",
            max_diff
        );
        let (two_again, _) = engine
            .embed_batch_budgeted(vec![at_bound.clone(), small])
            .expect("boundary batch determinism");
        assert_res_identical(&two[0], &two_again[0], "CUDA boundary batch deterministic");
    } else {
        assert_res_identical(&two[0], &res_at[0], "boundary doc identical in batch vs alone");
    }

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_batch_oversized_doc_in_mixed_batch_names_original_slot() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test_ctx("ctx_mixed", 512);

    // Original slots: [E, small(10), over(513), small(7), E] with bound 512.
    // The fence reports the CALLER'S ORIGINAL slot 2 -- NOT the compacted
    // doc index (1) that empty-compaction would produce (the fence sits
    // pre-compaction precisely for this index fidelity; engine.rs placement
    // note). Empties themselves never offend (L_b = 0 <= bound).
    let small_a = synthetic_tokens(10, 0x1A101);
    let over = synthetic_tokens(513, 0x2B202);
    let small_b = synthetic_tokens(7, 0x3C303);
    let batch: Vec<Vec<u32>> =
        vec![Vec::new(), small_a.clone(), over.clone(), small_b.clone(), Vec::new()];

    // Default budget would ALLOW the small docs and honor the oversized one;
    // the position fence must still reject -- correct results can't exist.
    let err = engine.embed_batch_budgeted(batch.clone()).unwrap_err().to_string();
    assert!(
        err.contains("0-based slot 2"),
        "must name the caller's ORIGINAL slot: {}",
        err
    );
    assert!(err.contains("513 tokens"), "{}", err);
    assert!(err.contains("context_length = 512"), "{}", err);

    // Same rejection with the resource cap OFF (budget = 0): fence
    // independence from the budget knob.
    let _disabler = BudgetGuard::set("0");
    let err = engine.embed_batch_budgeted(batch).unwrap_err().to_string();
    assert!(err.contains("0-based slot 2"), "{}", err);
    drop(_disabler);

    // The SAME batch minus the offender flows through compaction normally
    // (empty-doc compaction intact: zero rows for the empties, exactness vs
    // reference unchanged by the fence's presence).
    let _budget = BudgetGuard::set("4096");
    let (ok_res, ok_flops) = engine
        .embed_batch_budgeted(vec![Vec::new(), small_a.clone(), small_b.clone(), Vec::new()])
        .expect("same batch without the offender must pass");
    assert_eq!(ok_res.len(), 4);
    assert_zero_row(&ok_res[0], "offender-free slot 0");
    assert_zero_row(&ok_res[3], "offender-free slot 3");
    drop(_budget);
    let _disabler = BudgetGuard::set("0");
    let (refs, _) = engine
        .embed_batch_budgeted(vec![small_a.clone(), small_b])
        .expect("as-if-removed reference");
    drop(_disabler);
    assert_res_identical(&ok_res[1], &refs[0], "doc1 == as-if-removed reference");
    assert_res_identical(&ok_res[2], &refs[1], "doc2 == as-if-removed reference");
    assert!(ok_flops.total_flops() > 0);

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_batch_fence_fires_before_any_chunk_pass_in_huge_batch() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test_ctx("ctx_chunk", 512);

    // A batch that WOULD decompose into several chunk passes at a tiny
    // budget (sum(L_b) = 120 > 50, greedy packing would cut ~3 chunks), plus an
    // over-bound doc wedged INSIDE at original slot 11.
    let many: Vec<Vec<u32>> = (0..20)
        .map(|i| synthetic_tokens(6, 0x51A0 + i as u64))
        .collect();
    let over = synthetic_tokens(513, 0x51FF);
    let mut batch: Vec<Vec<u32>> = Vec::with_capacity(21);
    batch.extend_from_slice(&many[..11]);
    batch.push(over.clone());
    batch.extend_from_slice(&many[11..]);

    let _budget = BudgetGuard::set("50");
    let err = engine.embed_batch_budgeted(batch).unwrap_err().to_string();
    // The error IS the fence message (the same `[GERU]` class the engine
    // eprintlns before returning; eprintln-side output is mirrored into the
    // returned error by construction -- engine.rs builds one `msg`, prints,
    // then returns it). The budget packer's own `[GERU] ... chunk exceeds
    // budget` note can never have fired: the fence returns BEFORE
    // `plan_token_budget_chunks` and before ANY `embed_batch_fused` pass --
    // "error before first pass", zero chunk passes executed.
    assert!(
        err.starts_with("[GERU] embed_batch: document #12 (0-based slot 11)"),
        "fence message must name original slot with both numbering schemes: {}",
        err
    );
    assert!(err.contains("513 tokens"), "{}", err);
    assert!(err.contains("context_length = 512"), "{}", err);
    assert!(err.contains("position correctness fence"), "{}", err);

    // Post-reject the engine still chunks correctly with the SAME tiny
    // budget (no poisoned scratch/rope state from the rejected call).
    let (chunked, flops_chunked) = engine
        .embed_batch_budgeted(many.clone())
        .expect("chunked pass after a fence reject");
    drop(_budget);
    let (mut fresh, _) = open_mini_test_ctx("ctx_chunk_ref", 512);
    let _disabler = BudgetGuard::set("0");
    let mut stitched: Vec<MultiResEmbedding> = Vec::new();
    let mut flops_ref = FlopCounter::default();
    let lens: Vec<usize> = many.iter().map(|s| s.len()).collect();
    for c in plan_token_budget_chunks(&lens, 50) {
        let slice: Vec<Vec<u32>> = many[c.start_doc..c.end_doc()].to_vec();
        let (mut res, f) = fresh.embed_batch_budgeted(slice).expect("as-if-rebatch ref");
        add_flops(&mut flops_ref, &f);
        stitched.append(&mut res);
    }
    drop(_disabler);
    assert_eq!(chunked.len(), stitched.len());
    for (x, y) in chunked.iter().zip(stitched.iter()) {
        assert_res_identical(x, y, "post-reject chunked pass == fresh as-if-rebatch");
    }
    assert_eq!(flops_chunked, flops_ref, "post-reject chunked FLOPs stitch exactly");
    drop(fresh);

    drop(engine);
    clean_model_files(&path);
}

// 5. Ragged bit-exactness matrix ("random `cu_seqlens` partitions").
//
// WHAT IS PROVABLE. The tempting invariant -- "a doc inside a ragged
// concat batch must bitwise-equal the SAME doc alone" -- is NOT generally
// sound, for the same fused-pair physics documented above: a doc is quantized
// as part of the CONCATENATED stream, so its quantizer/pipeline grouping
// composition depends on how the batch is assembled. Solo-vs-batch is
// therefore only pinned where the composition is provably (or, below, probe-
// sampled empirically) identical, never as a general law.
//
// SOUND invariants pinned by this section (each holds for EVERY call shape
// tested, random or fixed):
//   1. Same-stream determinism (extended here to random `cu_seqlens`
//      partitions of 3-6 docs, aligned AND ragged lens): the identical batch --
//      same docs, same order, same lens -- run TWICE is bitwise identical (all
//      `MultiResEmbedding` payloads + `FlopCounter`), on a reused warm engine
//      AND on a freshly opened engine (call-history, engine-lifetime and
//      engine-instance independence). Any drift here is a nondeterminism bug,
//      not numerics.
//   2. 8-aligned, small-batch zone: with every doc length a multiple of
//      8 (`L_b % 8 == 0`), the grouped-quantizer spans never cross doc
//      boundaries in either composition, and for batches of 1-3 aligned
//      docs the per-doc output IS bitwise-equal to the same doc embedded
//      alone.
//   3. Stream-twin law extended (`[A, empty, B] == [A, B]`, section 3
//      above): empties own ZERO stream tokens, so with-empties calls are
//      the literally-identical computation to the compacted call -- now
//      property-tested over 20 RANDOM compositions (random slot counts,
//      random lengths, random empty placements) through BOTH dispatch
//      paths (budget 0 monolithic AND tiny-budget chunked passes with
//      random budget sizes, so chunk cuts land at random places relative
//      to the empties), outputs AND flops.
//   4. rerank per-candidate identity: unlike `embed_batch`, `rerank`
//      NEVER concatenates candidates -- each (prefix+doc+suffix) candidate
//      is its own full stream with its own local positions and its own
//      scratchpad reset per layer (engine.rs rerank loop). So a candidate's
//      score/attributions in a batch ARE the as-if-solo values BITWISE,
//      and batch rank order == solo rank order. Plus same-stream determinism for
//      rerank batches, and batch FLOPs == sum(solo FLOPs).
//   5. prefix-cache stability: `embed_with_prefix_cache` runs the QKV
//      GROUP quantizer over the SUFFIX ONLY (suffix-relative activation
//      rows; engine.rs passes `normed[prefix_len..]`), so the concat-stream
//      equivalence cannot even be stated here. What IS sound: double-run
//      bitwise, suffix result independent of engine lineage, cache-rebuild
//      purity (a fresh `build_prefix_cache` of the same prefix yields the
//      identical suffix embedding), call-ORDER purity (A,B vs B,A), and
//      budget-independence (the path is single-request-per-call; the global
//      token budget does not reach it). Suffix-relative quantization also
//      means the "prefix-aligned 8-group spanning" property does NOT exist
//      by construction -- documented, not asserted.
//   6. late-chunks determinism: `embed_late_chunks` builds one
//      packed stream with `BranchedCausal` cross-doc coupling, so its
//      outputs are stream-composition values exactly like same-stream
//      determinism -- pinned double-run bitwise + identical FLOPs, nothing
//      stronger.
//
// UNSOUND invariants (documented with evidence, NOT asserted):
//   (a) General "per-doc == in-batch" bitwise: false even for 8-aligned lens
//       once the batch grows -- a fixed 4 x 8-token assembly reproduced a
//       deterministic <=1.49e-8 fp32 ULP drift vs each doc solo, whose
//       PRESENCE is token-content dependent (seed 0x77 drifted on all 4 docs,
//       seed 0x71 agreed on all 4). The control below pins the drift's only
//       safe aspects: it is deterministic (double-run bitwise) and ULP-scale
//       (< 2e-8 fp32), i.e. tile-composition rounding -- never cross-doc
//       corruption (which would poison neighbors' rows without bound).
//   (b) Chunked == oversized MONOLITH bitwise (pinned as as-if-rebatch
//       instead, section 2 above).
//   (c) Concatenated-embed == prefix-cache suffix equivalence (see (5) above).
//
// Randomization discipline: `BatchDeterminismRng` is the same LCG family as
// `synthetic_tokens` -- seed-fixed, no external rng crate, deterministic
// across runs; every random case also ASSERTS invariants, it never just
// prints. Budget: MiniTest is tiny; the whole section stays well under
// 2 min in release.

/// Deterministic LCG (same constants as `synthetic_tokens`) for the ragged
/// randomized matrix -- seed-stable, crate-free.
struct BatchDeterminismRng {
    state: u64,
}

impl BatchDeterminismRng {
    fn new(seed: u64) -> Self {
        BatchDeterminismRng { state: seed | 1 }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    fn below(&mut self, bound: usize) -> usize {
        ((self.next_u64() >> 33) % (bound as u64)) as usize
    }
    /// Same token-id distribution as `synthetic_tokens` (this file's
    /// building block).
    fn tokens(&mut self, len: usize) -> Vec<u32> {
        (0..len)
            .map(|_| ((self.next_u64() >> 33) % 250 + 1) as u32)
            .collect()
    }
}

/// The aligned length alphabet for the 8-aligned zone (all multiples of 8).
const ALIGNED_BATCH_SIZES: [usize; 7] = [8, 16, 24, 32, 40, 48, 64];

#[test]
fn test_ragged_determinism_matrix_random_partitions() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("det_stream");
    let _disabler = BudgetGuard::set("0");
    let (mut fresh_engine, _) = open_mini_test("det_fresh");

    // Six random length-vectors: 3-6 docs, alternating 8-aligned and
    // fully-ragged lens (the matrix axes: partition shape x alignment).
    let mut rng = BatchDeterminismRng::new(0x10AF00D);
    let mut doc_axis = 0usize;
    let mut lens_axis = 0usize;
    for case in 0..6usize {
        let n_docs = [3usize, 6, 4, 6, 5, 3][case];
        let aligned = case % 2 == 0;
        let lens: Vec<usize> = (0..n_docs)
            .map(|_| {
                if aligned {
                    ALIGNED_BATCH_SIZES[rng.below(ALIGNED_BATCH_SIZES.len())]
                } else {
                    1 + rng.below(60)
                }
            })
            .collect();
        let seqs: Vec<Vec<u32>> = lens.iter().map(|&l| rng.tokens(l)).collect();
        doc_axis += n_docs;
        lens_axis += 1;

        // Double-run on the reused (warm) engine -- bitwise identical.
        let (r1, f1) = engine.embed_batch_budgeted(seqs.clone()).expect("warm run 1");
        let (r2, f2) = engine.embed_batch_budgeted(seqs.clone()).expect("warm run 2");
        assert_eq!(r1.len(), n_docs, "one row per doc (case {} lens {:?})", case, lens);
        for x in r1.iter() {
            assert!(x.fp32.iter().any(|&v| v.to_bits() != 0), "real (non-empty) doc row");
        }
        for (x, y) in r1.iter().zip(r2.iter()) {
            assert_res_identical(x, y, "same-batch double-run must be bitwise identical");
        }
        assert_eq!(f1, f2, "double-run FLOPs identical");

        // A freshly opened engine must land on the same bits (engine
        // instance/lifetime independence of the deterministic path).
        let (r3, f3) = fresh_engine.embed_batch_budgeted(seqs).expect("fresh-engine run");
        for (x, y) in r1.iter().zip(r3.iter()) {
            assert_res_identical(x, y, "fresh engine == reused engine (bitwise)");
        }
        assert_eq!(f1, f3, "fresh-engine FLOPs identical");
    }
    assert_eq!(
        lens_axis, 6,
        "6 compositions × (3+6+4+6+5+3) = {} docs covered by the alignment matrix",
        doc_axis
    );

    drop(engine);
    drop(fresh_engine);
    clean_model_files(&path);
}

#[test]
fn test_aligned_small_batch_solo_equals_in_batch() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test_cpu("align_8");

    // For batches of 1-3 8-ALIGNED docs, the concatenated stream's
    // fused-pair grouping of each doc's tokens is composition-invariant, and
    // the per-doc pipeline (per-doc RoPE windows, per-doc attention, sliced
    // last layer) is identical -- so in-batch == solo BITWISE, for every doc
    // position.
    let shapes: [Vec<usize>; 12] = [
        vec![8, 8],
        vec![16, 16],
        vec![24, 8],
        vec![40, 16],
        vec![32, 32],
        vec![8, 16],
        vec![16, 8],
        vec![8, 24],
        vec![8, 24, 40],
        vec![16, 8, 32],
        vec![24, 32, 8],
        vec![16, 16, 16],
    ];
    let mut rng = BatchDeterminismRng::new(0x10A11);
    let _disabler = BudgetGuard::set("0");

    for (case, lens) in shapes.iter().enumerate() {
        for &l in lens {
            assert_eq!(l % 8, 0, "zone lens must be 8-aligned");
        }
        let seqs: Vec<Vec<u32>> = lens.iter().map(|&l| rng.tokens(l)).collect();

        // Reference: each doc embedded ALONE (its own batch).
        let mut solo = Vec::with_capacity(lens.len());
        let mut solo_flops = FlopCounter::default();
        for s in &seqs {
            let (mut res, f) = engine
                .embed_batch_budgeted(vec![s.clone()])
                .expect("aligned zone solo reference");
            add_flops(&mut solo_flops, &f);
            solo.append(&mut res);
        }

        // The full ragged batch: every doc must bitwise-equal its solo row,
        // and the FLOP counters must equal the stitched solo accounting.
        let (batch, flops_batch) = engine.embed_batch_budgeted(seqs).expect("aligned zone batch");
        assert_eq!(batch.len(), lens.len());
        for (b, s) in batch.iter().zip(solo.iter()) {
            assert_res_identical(b, s, "in-batch doc == solo doc (8-aligned ≤3 docs)");
        }
        assert_eq!(
            flops_batch, solo_flops,
            "batch FLOPs == Σ solo FLOPs (case {} lens {:?})",
            case, lens
        );
    }

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_aligned_batch4_ulpscale_composition_noise_control() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test_cpu("noise_1");
    let _disabler = BudgetGuard::set("0");

    // Negative control header comment (see the ragged matrix doc block).
    // Fixed 4 x 8 8-ALIGNED assembly; the token content here is the
    // 0x77-family content (the class where the drift was captured).
    let seq = synthetic_tokens(8, 0x77);
    let seqs = vec![seq.clone(), seq.clone(), seq.clone(), seq.clone()];

    // (i) Whatever the composition rounding does, it is DETERMINISTIC:
    //     double-run bitwise identical on the warm engine, bitwise identical
    //     on a freshly opened engine, identical FLOPs.
    let (b1, f1) = engine.embed_batch_budgeted(seqs.clone()).expect("noise batch 1");
    let (b2, f2) = engine.embed_batch_budgeted(seqs.clone()).expect("noise batch 2");
    assert_eq!(b1.len(), 4);
    for (x, y) in b1.iter().zip(b2.iter()) {
        assert_res_identical(x, y, "batch-4 double-run deterministic");
    }
    assert_eq!(f1, f2, "double-run FLOPs identical");
    drop(engine);
    drop(_disabler);
    {
        let (mut engine2, _) = open_mini_test_cpu("noise_2");
        let _d2 = BudgetGuard::set("0");
        let (b3, _) = engine2
            .embed_batch_budgeted(seqs.clone())
            .expect("noise batch fresh engine");
        for (x, y) in b1.iter().zip(b3.iter()) {
            assert_res_identical(x, y, "batch-4 fresh engine deterministic");
        }
        drop(engine2);
    }

    // (ii) The drift is ULP-SCALE fp32 noise (probe max 1.49e-8), i.e. tile
    //      composition rounding -- never cross-doc corruption. Pin the bound:
    //      EVERY doc's in-batch row stays within 2e-8 (abs) of a fresh solo
    //      run of the same doc.
    let (mut engine3, path3) = open_mini_test_cpu("noise_3");
    for (d, b) in b1.iter().enumerate() {
        let (solo, _) = engine3
            .embed_batch_budgeted(vec![seq.clone()])
            .expect("bound-check solo");
        let max_diff: f32 = solo[0]
            .fp32
            .iter()
            .zip(b.fp32.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-8,
            "cross-composition divergence on doc {} must be ULP-scale fp32 noise, not corruption (max {})",
            d,
            max_diff
        );
        // And the row is a real embedding either way.
        assert!(b.fp32.iter().any(|&v| v.to_bits() != 0));
        assert!(b.dim > 0);
    }
    drop(engine3);
    clean_model_files(&path3);

    clean_model_files(&path);
}

#[test]
fn test_stream_twin_random_compositions() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("twin_stream");

    // Stream-twin law ([A, empty, B] == [A, B]) extended to RANDOM
    // compositions -- random doc counts, random lengths (incl. L=1
    // single-token docs), random empty placements, and BOTH dispatch paths
    // (budget 0 monolithic and tiny random budgets -> chunked passes whose
    // cuts land at random offsets relative to the empty runs). Because a
    // chunked comparison must reuse the SAME chunk decomposition on both
    // sides, the reference is the same compacted batch under the SAME
    // budget (identical compacted lens => identical greedy packing => the
    // as-if-rebatch relation holds regardless of the budget size).
    let mut rng = BatchDeterminismRng::new(0x10BEEF);
    let mut twin_cases = 0usize;

    for case in 0..20usize {
        let n_docs = 1 + rng.below(6); // 1..=6
        let mut lens: Vec<usize> = Vec::with_capacity(n_docs);
        for _ in 0..n_docs {
            if rng.below(10) < 4 {
                lens.push(0); // random empty placement
            } else {
                lens.push(1 + rng.below(40));
            }
        }
        if !lens.iter().any(|&l| l == 0) {
            let at = rng.below(lens.len());
            lens[at] = 0; // force at least one empty
        }
        if lens.iter().all(|&l| l == 0) {
            let at = rng.below(lens.len());
            lens[at] = 1 + rng.below(40); // keep one regular doc
        }
        let seqs: Vec<Vec<u32>> =
            lens.iter().map(|&l| if l == 0 { Vec::new() } else { rng.tokens(l) }).collect();

        // Budget 0 (monolithic) on even cases, tiny random budget on odd
        // ones (chunked path with random cuts).
        let budget = if case % 2 == 0 { 0 } else { 6 + rng.below(40) };
        let _budget = BudgetGuard::set(&budget.to_string());

        let (got, flops_got) =
            engine.embed_batch_budgeted(seqs.clone()).expect("with-empties pass");

        // Reference: the compacted batch (empties removed, order kept),
        // SAME budget, so chunking matches.
        let nonempty: Vec<Vec<u32>> =
            seqs.iter().filter(|s| !s.is_empty()).cloned().collect();
        let (refs, flops_ref) =
            engine.embed_batch_budgeted(nonempty).expect("compacted reference");
        assert_eq!(got.len(), lens.len(), "one row per ORIGINAL slot");
        let mut next = 0usize;
        for (slot, l) in lens.iter().enumerate() {
            if *l == 0 {
                assert_zero_row(&got[slot], "random-twin empty slot");
            } else {
                assert_res_identical(
                    &got[slot],
                    &refs[next],
                    "random stream-twin: regular doc == as-if-removed",
                );
                next += 1;
            }
        }
        assert_eq!(
            flops_got, flops_ref,
            "empty docs contribute ZERO flops through chunking too (case {})",
            case
        );
        drop(_budget);
        twin_cases += 1;
    }
    assert_eq!( twin_cases, 20, "20 random compositions swept");

    // Fixed corners the sampler may not hit: all-empty batch under a
    // NON-zero budget (no fused pass, zero flops), and the mirror
    // compositions [∅,A] vs [A,∅] at a tiny budget.
    {
        let _dis2 = BudgetGuard::set("33");
        let (all_empty, flops_all) = engine
            .embed_batch_budgeted(vec![Vec::new(), Vec::new(), Vec::new()])
            .expect("all-empty under budget");
        assert_eq!(all_empty.len(), 3);
        for e in all_empty.iter() {
            assert_zero_row(e, "all-empty corner");
        }
        assert_eq!(flops_all, FlopCounter::default());

        let a = synthetic_tokens(9, 0xCA11);
        let _dis3 = BudgetGuard::set("5");
        let (front, _) = engine
            .embed_batch_budgeted(vec![Vec::new(), a.clone()])
            .expect("[E,A] corner");
        let (back, _) = engine
            .embed_batch_budgeted(vec![a.clone(), Vec::new()])
            .expect("[A,E] corner");
        drop(_dis3);
        let _dis4 = BudgetGuard::set("0");
        let (solo_ref, _) = engine
            .embed_batch_budgeted(vec![a.clone()])
            .expect("corner solo ref");
        assert_zero_row(&front[0], "[E,A] empty row");
        assert_res_identical(&front[1], &solo_ref[0], "[E,A] == [A]");
        assert_zero_row(&back[1], "[A,E] empty row");
        assert_res_identical(&back[0], &solo_ref[0], "[A,E] == [A]");
    }

    drop(engine);
    clean_model_files(&path);
}

#[test]
fn test_rerank_batch_equals_solo_and_is_deterministic() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("rerank_stream");

    // `rerank` computes each candidate as its OWN full stream (never
    // concatenating the cross-encoder pairs), so the batch is structurally
    // an as-if-solo decomposition -- every candidate's score and attribution
    // payload in a batch must bitwise-equal the same candidate reranked
    // alone. Corpus: random-ish lengths from 2 to ~180 chars (token lens
    // vary with the mixed alphanumeric alphabet).
    let mut rng = BatchDeterminismRng::new(0x10C0DE);
    let alphabet: Vec<char> =
        "abcdefghijklmnopqrstuvwxyz0123456789 -,".chars().collect();
    let lens_chars = [2usize, 5, 30, 60, 90, 130, 180];
    let docs: Vec<String> = lens_chars
        .iter()
        .map(|&n| (0..n).map(|_| alphabet[rng.below(alphabet.len())]).collect())
        .collect();
    let doc_refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    let instruct = "Rank the documents by relevance to the query.";
    let query = "streaming inference engine memory budget";

    let (batch, flops_batch) = engine
        .rerank(instruct, query, &doc_refs)
        .expect("rerank batch");
    assert_eq!(batch.len(), doc_refs.len());
    assert!(flops_batch.total_flops() > 0);

    // Rank order + per-candidate identity.
    let mut solo_flops = FlopCounter::default();
    let mut solo_scores: Vec<geru_rt::rerank::RerankResult> = Vec::with_capacity(doc_refs.len());
    for d in doc_refs.iter() {
        let (solo, f) = engine
            .rerank(instruct, query, std::slice::from_ref(d))
            .expect("solo rerank");
        add_flops(&mut solo_flops, &f);
        solo_scores.push(solo[0].clone());
    }
    // Batch results are sorted best-first with candidate_idx mapping back.
    let mut seen = std::collections::HashSet::new();
    for (rank, r) in batch.iter().enumerate() {
        assert!(
            seen.insert(r.candidate_idx),
            "candidate_idx {} duplicated across the sorted batch",
            r.candidate_idx
        );
        if rank > 0 {
            assert!(
                batch[rank - 1].score >= r.score,
                "batch must stay sorted descending (rank {})",
                rank
            );
        }
        let solo = &solo_scores[r.candidate_idx];
        assert_eq!(
            solo.score.to_bits(),
            r.score.to_bits(),
            "candidate {} score NOT bitwise-equal to its solo rerank",
            r.candidate_idx
        );
        assert_eq!(
            solo.token_attributions, r.token_attributions,
            "candidate {} attribution payload NOT identical to solo",
            r.candidate_idx
        );
        assert_eq!(
            solo.early_exited_at_layer, r.early_exited_at_layer,
            "candidate {} early-exit layer must match solo",
            r.candidate_idx
        );
    }
    assert_eq!(seen.len(), doc_refs.len(), "every candidate ranked exactly once");
    assert_eq!(
        flops_batch, solo_flops,
        "rerank batch FLOPs == Σ solo candidate FLOPs (candidates never share work)"
    );

    // Double-run on the same engine bitwise; then a fresh
    // engine also bitwise.
    let (batch2, flops_batch2) = engine
        .rerank(instruct, query, &doc_refs)
        .expect("rerank double-run");
    drop(engine);
    assert_eq!(
        flops_batch, flops_batch2,
        "rerank double-run FLOPs identical"
    );
    for (x, y) in batch.iter().zip(batch2.iter()) {
        assert_eq!(x.score.to_bits(), y.score.to_bits(), "rerank double-run");
        assert_eq!(
            x.token_attributions, y.token_attributions,
            "rerank attributions double-run"
        );
    }

    let (mut fresh, _path2) = open_mini_test("rerank_fresh");
    let (batch3, _) = fresh
        .rerank(instruct, query, &doc_refs)
        .expect("rerank fresh-engine");
    for (x, y) in batch.iter().zip(batch3.iter()) {
        assert_eq!(x.score.to_bits(), y.score.to_bits(), "rerank fresh engine");
        assert_eq!(
            x.token_attributions, y.token_attributions,
            "rerank fresh attributions"
        );
    }
    drop(fresh);
    clean_model_files(&_path2);
    clean_model_files(&path);
}

#[test]
fn test_prefix_cache_bit_stability_order_purity_budget_independence() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine_a, path) = open_mini_test("prefix_a");

    let prefix_text = "System instruction: answer only from the document.\n";
    let suffix_a = "What is out-of-core streaming?";
    let suffix_b = "GPU kernels are one path.";

    // (i) double-run on the SAME cache instance -- bitwise identical.
    let cache = engine_a
        .build_prefix_cache(prefix_text)
        .expect("build_prefix_cache");
    assert!(cache.prefix_len > 0);
    let (a1, f_a1) = engine_a
        .embed_with_prefix_cache(&cache, suffix_a)
        .expect("prefix-cache suffix A run 1");
    let (a2, f_a2) = engine_a
        .embed_with_prefix_cache(&cache, suffix_a)
        .expect("prefix-cache suffix A run 2");
    assert_res_identical(&a1, &a2, "prefix-cache double-run bitwise");
    assert_eq!(f_a1, f_a2, "prefix-cache double-run FLOPs identical");

    // (ii) CALL-ORDER purity: the OTHER suffix between two A calls must not
    // perturb A (the cache is read-only KV, injected fresh per layer).
    let (b1, _) = engine_a
        .embed_with_prefix_cache(&cache, suffix_b)
        .expect("prefix-cache suffix B run 1");
    let (a3, _) = engine_a
        .embed_with_prefix_cache(&cache, suffix_a)
        .expect("prefix-cache suffix A after B");
    assert_res_identical(&a1, &a3, "call-order purity (A,B,A): A unaffected");

    // (iii) Fresh-rebuild purity + engine-lineage independence: a fresh
    // engine, a FRESH build_prefix_cache of the same prefix, and the
    // REVERSED call order (B first) must land on the same bits for both
    // suffixes.
    let (mut engine_b, _path_b) = open_mini_test("prefix_b");
    let cache_2 = engine_b
        .build_prefix_cache(prefix_text)
        .expect("fresh engine rebuild");
    let (b2, _) = engine_b
        .embed_with_prefix_cache(&cache_2, suffix_b)
        .expect("reversed order B first");
    let (a4, _) = engine_b
        .embed_with_prefix_cache(&cache_2, suffix_a)
        .expect("reversed order A second");
    assert_res_identical(
        &b1, &b2,
        "suffix B: fresh cache + reversed order == original",
    );
    assert_res_identical(
        &a1, &a4,
        "suffix A: fresh cache + reversed order == original",
    );

    // (iv) Budget independence: the global token budget is a
    // ragged-batch fence and must not touch this single-request path.
    let suffix_c = "Explain the chunked fallback semantics.";
    let (c_ref, _) = engine_a
        .embed_with_prefix_cache(&cache, suffix_c)
        .expect("prefix-cache suffix C budget-0");
    let _budget = BudgetGuard::set("7"); // would chunk any batch path
    let (c_tiny, _) = engine_a
        .embed_with_prefix_cache(&cache, suffix_c)
        .expect("prefix-cache suffix C under tiny budget");
    drop(_budget);
    assert_res_identical(
        &c_ref,
        &c_tiny,
        "prefix-cache path ignores GERU_TOTAL_TOKEN_BUDGET (single request per call)",
    );

    drop(engine_a);
    drop(engine_b);
    clean_model_files(&path);
    clean_model_files(&_path_b);
}

#[test]
fn test_late_chunks_double_run_bit_stable() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut engine, path) = open_mini_test("late_chunks");

    // `embed_late_chunks` packs all chunks into ONE stream and couples
    // them with `BranchedCausal` -- semantics-local by design, so only
    // determinism is pinned (double-run bitwise on the warm engine AND on a
    // fresh engine), plus byte-stable FLOPs. Nothing as-if-removed or
    // per-chunk-solo may be claimed here (cross-chunk attention is the
    // feature -- see the header out-of-scope note for this entry).
    let chunks = [
        "First chunk introduces the runtime internals.",
        "Second chunk covers quantized GEMM kernels.",
        "Third chunk details memory maps and streaming.",
        "Fourth chunk is a tiny tail.",
    ];
    let _disabler = BudgetGuard::set("0");
    let (c1, f1) = engine.embed_late_chunks(&chunks).expect("late-chunks run 1");
    let (c2, f2) = engine.embed_late_chunks(&chunks).expect("late-chunks run 2");
    assert_eq!(c1.len(), chunks.len());
    for (x, y) in c1.iter().zip(c2.iter()) {
        assert_res_identical(x, y, "late-chunks double-run bitwise");
    }
    assert_eq!(f1, f2, "late-chunks double-run FLOPs identical");
    for e in c1.iter() {
        assert!(e.dim > 0);
        assert!(e.fp32.iter().any(|&v| v.to_bits() != 0), "real chunk row");
    }
    drop(_disabler);

    // Fresh-engine lineage independence for the identical chunks.
    drop(engine);
    let (mut fresh, _p2) = open_mini_test("late_fresh");
    let _dis2 = BudgetGuard::set("0");
    let (c3, _) = fresh
        .embed_late_chunks(&chunks)
        .expect("late-chunks fresh engine");
    for (x, y) in c1.iter().zip(c3.iter()) {
        assert_res_identical(x, y, "late-chunks fresh engine bitwise");
    }
    drop(_dis2);
    drop(fresh);

    clean_model_files(&path);
    clean_model_files(&_p2);
}

