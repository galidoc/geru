//! # Deterministic-mode report sections
//!
//! Renders the append-only markdown sections that `--deterministic` adds to
//! the benchmark MDs (legend, analytic work deck, variance/drift table,
//! llama-normalized FLOP/s headline, protocol integrity, deck-vs-engine
//! reconciliation). The generic-mode report body is never modified; these
//! sections are appended so the standard mode stays byte-compatible for
//! existing consumers.

use super::deck::{DRIFT_CV_ALARM_PCT, WorkDeck};
use super::protocol::ClockSnapshot;
use crate::deck::format_bytes_human;
use crate::deck::format_flops_human;

use std::fmt::Write as _;

/// Engine-per-stage FLOP counter mirrored from `geru_rt::engine::FlopCounter`
/// (serialized into the `WORKER_JSON` payload; the engine type itself does not
/// implement serde).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StageFlopsSnapshot {
    pub rmsnorm_flops: u64,
    pub qkv_flops: u64,
    pub rope_flops: u64,
    pub gqa_flops: u64,
    pub attn_out_flops: u64,
    pub ffn_flops: u64,
    pub output_norm_flops: u64,
}

impl StageFlopsSnapshot {
    pub fn total(&self) -> u64 {
        self.rmsnorm_flops
            + self.qkv_flops
            + self.rope_flops
            + self.gqa_flops
            + self.attn_out_flops
            + self.ffn_flops
            + self.output_norm_flops
    }
}

/// Latency statistics of a benchmark cell, including the CV% drift metric.
#[derive(Debug, Clone)]
pub struct CellStats {
    pub engine: String,
    pub tokens: usize,
    pub threads: usize,
    pub reps: usize,
    pub p50_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub cv_pct: f64,
    /// Whether this cell exceeded the drift-alarm threshold.
    pub drift_alarm: bool,
    /// p50-anchored work rate: `deck.total_flops / (p50 / 1000)`.
    pub flops_per_sec: f64,
}

/// Coefficient of variation is computed by the main report pipeline from the
/// aggregated cell mean/std (`cv = sigma / mean * 100`). Single-rep / zero-mean inputs
/// yield 0.0 (no drift signal).
pub fn cv_from_std_dev(std: f64, mean: f64) -> f64 {
    if mean <= 0.0 || std < 0.0 {
        0.0
    } else {
        (std / mean) * 100.0
    }
}

/// Per-cell protocol-integrity stamp, taken at every cell start.
#[derive(Debug, Clone)]
pub struct CellIntegrityStamp {
    pub engine: String,
    pub tokens: usize,
    pub threads: usize,
    pub boost_state: String,
    pub clock: Option<ClockSnapshot>,
}

/// Deck-vs-engine reconciliation sample for the GERu leg (last rep of a cell).
#[derive(Debug, Clone)]
pub struct ReconciliationSample {
    pub tokens: usize,
    pub threads: usize,
    pub deck_total_flops: u64,
    pub engine_stage_flops: StageFlopsSnapshot,
}

/// One llama-normalized headline row.
#[derive(Debug, Clone)]
pub struct HeadlineRow {
    pub tokens: usize,
    pub threads: usize,
    pub geru_engine_label: &'static str,
    /// llama.cpp FLOP/s (deck over llama p50 latency).
    pub llama_flops_per_sec: f64,
    /// GERu FLOP/s (deck over GERu p50 latency).
    pub geru_flops_per_sec: f64,
}

/// `deck FLOPs / wall seconds` -- deterministic numerator over noisy clock.
pub fn flops_per_sec(deck_total_flops: u64, latency_p50_ms: f64) -> f64 {
    if latency_p50_ms <= 0.0 {
        return 0.0;
    }
    deck_total_flops as f64 / (latency_p50_ms / 1e3)
}

/// Header of the deterministic appendix + cross-engine comparison legend.
pub fn render_legend(benchmark_mode_label: &str, elevated: bool, _boost_note: &str) -> String {
    let mut md = String::new();
    md.push_str("---\n\n");
    md.push_str("## Deterministic Mode Appendix\n\n");
    md.push_str(&format!(
        "**Pinned protocol window:** {} (coverage mode: `{}`).\n\n",
        if elevated {
            "ENGAGED (measurement window with boost mode pinned to Disable; graph restore in the integrity log)"
        } else {
            "detection-only (no admin elevation available for this shell; boost state observed/read-only)"
        },
        benchmark_mode_label
    ));
    md.push_str("### Cross-Engine Comparison Legend\n\n");
    md.push_str("1. **Work-deck equality is deterministic, not measured.** The analytic work deck below derives from the loaded GGUF tensor inventory only; because llama.cpp and GERu load the same model weights, the deck is identical for both engines **by construction**. Any algorithmic property of the deck is a shared, engine-independent denominator.\n");
    md.push_str("2. **Per-cell headline metric:** llama-normalized ratio of FLOP/s. The deck is the deterministic denominator, wall-time is the noisy numerator, so `FLOP/s = deck_total / wall_time` per engine; the ratio `GERu/llama.cpp` is mathematically the llama-normalized inverse-latency ratio (identical aggregation to the existing latency ratios) now computed over the deterministic work denominator.\n");
    md.push_str("3. **Stage-level attribution is GERu-side only.** GERu maintains an internal RDTSC per-stage ledger and reports it (see the standard-mode stage sections); llama.cpp exposes **no stage ledger** through `llama-bench`, so llama.cpp contributes end-to-end totals only. No stage-level llama numbers are implied or reconstructed.\n");
    md.push_str("4. **llama.cpp is invoked exactly as in standard mode** (same `llama-bench` CLI, same matrix cells); under `--deterministic` the only change is that the same measurement happens inside the same pinned protocol window as GERu.\n");
    md.push_str("5. **Work-deck semantics.** For every stage the deck quotes (a) FLOPs via the engine's `_flops` call-site formulas (reconciled below against the engine's live `FlopCounter`), (b) quant-aware weight bytes read from the GGUF tensor descriptors (Q8_0: 34 bytes per 32-element block), (c) arithmetic intensity = FLOPs/bytes. Norm/weight vectors are excluded from per-pass weight bytes (the engine pins them once at open, not per pass); the token-embedding gather is charged `tokens × row_bytes` assuming one distinct row per token. Activation/cache bytes are excluded.\n\n");
    md
}

/// The analytic work deck table. The deck content is produced once per token
/// length and stamped into BOTH engine legs, so the two leg sections carry
/// byte-identical tables by construction (contract 4a).
pub fn render_deck_section(leg: &str, decks: &[(usize, WorkDeck)]) -> String {
    let mut md = String::new();
    md.push_str(&format!("### Analytic Deterministic Work Deck: {leg} leg\n\n"));
    md.push_str("*Derived from the unmodified GGUF tensor inventory (`GgufModel::parse`) with zero engine execution; engine-independent by construction. This table is identical to the other engine leg when both engines load the same GGUF; compare byte-for-byte when reconciling runs.*\n\n");
    for (_tokens, deck) in decks {
        let _ = write!(
            md,
            "#### Deck specified for {} tokens ({} layers, pooling `{}`, final-layer folded to N=1: {})\n\n",
            deck.tokens,
            deck.n_layers,
            deck.pooling,
            deck.final_layer_n1
        );
        let _ = write!(
            md,
            "Dims (engine-open resolution): d_model={} d_ffn={} H_q={} H_kv={} d_head={} q_dim={} kv_dim={}\n\n",
            deck.dims.model,
            deck.dims.ffn,
            deck.dims.heads,
            deck.dims.kv_heads,
            deck.dims.head_dim,
            deck.dims.q_dim,
            deck.dims.kv_dim
        );
        md.push_str("| Stage | FLOPs (one forward pass) | Weight Bytes Read | Arithmetic Intensity (FLOP/B) |\n");
        md.push_str("|:---|---:|---:|---:|\n");
        for row in &deck.rows {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {:.2} |",
                row.stage,
                format_flops_human(row.flops),
                format_bytes_human(row.weight_bytes),
                row.arithmetic_intensity
            );
        }
        let _ = write!(
            md,
            "| **TOTAL** | **{}** | **{}** | **{:.2}** |\n\n",
            format_flops_human(deck.total_flops),
            format_bytes_human(deck.total_weight_bytes),
            deck.total_flops as f64 / deck.total_weight_bytes.max(1) as f64
        );
    }
    md
}

/// Per-cell variance / drift table (contract 3).
pub fn render_variance_section(cells: &[CellStats]) -> String {
    let mut md = String::new();
    md.push_str("### Per-Cell Variance & Drift Instrumentation\n\n");
    md.push_str(&format!(
        "Repetitions per cell: p50 + min + max + CV% (coefficient of variation). Drift notice threshold: CV% > {DRIFT_CV_ALARM_PCT:.0}.\n\n"
    ));
    md.push_str("| Cell (tokens × threads) | Engine | Reps | p50 (ms) | Min (ms) | Max (ms) | Mean (ms) | σ (ms) | CV% | FLOP/s (deck/p50) | Drift |\n");
    md.push_str("|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n");
    for c in cells {
        let _ = writeln!(
            md,
            "| p{}×t{} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} GFLOP/s | {} |",
            c.tokens,
            c.threads,
            c.engine,
            c.reps,
            c.p50_ms,
            c.min_ms,
            c.max_ms,
            c.mean_ms,
            c.std_ms,
            c.cv_pct,
            c.flops_per_sec / 1e9,
            if c.drift_alarm { "Drift notice" } else { "-" }
        );
    }
    md.push('\n');

    let alarms: Vec<&CellStats> = cells.iter().filter(|c| c.drift_alarm).collect();
    if alarms.is_empty() {
        let _ = write!(
            md,
            "No drift notice triggered: every cell reproduced within CV% <= {:.0}%.\n\n",
            DRIFT_CV_ALARM_PCT
        );
    } else {
        md.push_str(&format!(
            "Drift notice: {} cell(s) exceeded the CV% > {:.0}% threshold. These cells may reflect higher variance; review the protocol integrity record below (boost state, clocks) before drawing conclusions:\n\n",
            alarms.len(),
            DRIFT_CV_ALARM_PCT
        ));
        for a in &alarms {
            let _ = writeln!(
                md,
                "- `{}` cell p{}×t{}: CV% = {:.2}, spread max-min = {:.2} ms",
                a.engine,
                a.tokens,
                a.threads,
                a.cv_pct,
                a.max_ms - a.min_ms
            );
        }
        md.push('\n');
    }
    md
}

/// Protocol integrity section (contract 3).
pub fn render_integrity_section(
    narrative: &str,
    stamps: &[CellIntegrityStamp],
    observed_envs: &[(String, String)],
) -> String {
    let mut md = String::new();
    md.push_str("### Protocol Integrity Record\n\n");
    md.push_str(narrative);
    md.push_str("\n\n");
    md.push_str("Boost mode per cell + CPU clock snapshot (per-cell start stamp):\n\n");
    md.push_str("| Cell | Engine | Power Boost Policy at cell start | CPU Clock Snapshot |\n");
    md.push_str("|:---:|:---:|:---|:---|\n");
    for s in stamps {
        let clock = s
            .clock
            .as_ref()
            .map_or("unavailable".to_string(), ClockSnapshot::format);
        let _ = writeln!(
            md,
            "| p{}×t{} | {} | {} | {} |",
            s.tokens, s.threads, s.engine, s.boost_state, clock
        );
    }
    md.push('\n');

    md.push_str("Reader / preload state observed in the harness environment:\n\n");
    md.push_str("| Environment Variable | Observed Value |\n|:---|:---|\n");
    for (key, val) in observed_envs {
        let _ = writeln!(md, "| `{key}` | `{val}` |");
    }
    md.push('\n');
    md
}

/// Deck-vs-engine reconciliation for the GERu leg (contract 1).
pub fn render_reconciliation_section(
    decks: &[(usize, WorkDeck)],
    samples: &[ReconciliationSample],
) -> String {
    let mut md = String::new();
    md.push_str("### Deck vs GERu Engine Internal `FlopCounter` Reconciliation\n\n");
    md.push_str(
        "The deck must equal the FLOP counter the engine executes internally, because every deck term mirrors one engine `_flops` accounting expression. Reconciliation runs per cell (last repetition within the cell); equality is asserted per stage; any divergence is logged honestly rather than masked.\n\n",
    );
    md.push_str("| Tokens | Threads | Deck Total (analytic) | GERu Engine Total (live counter) | Δ ops |\n");
    md.push_str("|:---:|:---:|---:|---:|---:|\n");
    let mut last_by_tokens: Vec<&ReconciliationSample> = Vec::new();
    for sample in samples {
        let delta = sample.engine_stage_flops.total() as i128 - sample.deck_total_flops as i128;
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} |",
            sample.tokens,
            sample.threads,
            sample.deck_total_flops,
            sample.engine_stage_flops.total(),
            if delta >= 0 {
                format!("+{delta}")
            } else {
                format!("{delta}")
            }
        );
        if !last_by_tokens.iter().any(|p| p.tokens == sample.tokens) {
            last_by_tokens.push(sample);
        }
    }
    md.push('\n');

    for sample in &last_by_tokens {
        if let Some((_, deck)) = decks.iter().find(|(t, _)| *t == sample.tokens) {
            let _ = write!(md, "Per-stage view (tokens = {}):\n\n", sample.tokens);
            let rows = [
                ("rmsnorm (attn_norm + pre-FFN residual norm)", deck.stage_flops.rmsnorm_attn + deck.stage_flops.rmsnorm_residual, sample.engine_stage_flops.rmsnorm_flops),
                ("qkv", deck.stage_flops.qkv, sample.engine_stage_flops.qkv_flops),
                ("rope (QK-norm + rotations)", deck.stage_flops.rope, sample.engine_stage_flops.rope_flops),
                ("gqa", deck.stage_flops.gqa, sample.engine_stage_flops.gqa_flops),
                ("attn_out", deck.stage_flops.attn_out, sample.engine_stage_flops.attn_out_flops),
                ("ffn (fused gate/up + W_down)", deck.stage_flops.ffn, sample.engine_stage_flops.ffn_flops),
                ("output_norm", deck.stage_flops.output_norm, sample.engine_stage_flops.output_norm_flops),
            ];
            md.push_str("| Stage | Deck analytic | GERu counter | Aligned |\n|:---|---:|---:|:---:|\n");
            for (name, deck_v, eng_v) in rows {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} |",
                    name,
                    deck_v,
                    eng_v,
                    if deck_v == eng_v { "aligned" } else { "mismatch" }
                );
            }
            let total_ok = deck.stage_flops.total() == sample.engine_stage_flops.total();
            let _ = writeln!(md, "\nTotal: deck {} ops vs engine {} ops -> **{}**\n",
                deck.stage_flops.total(),
                sample.engine_stage_flops.total(),
                if total_ok { "aligned (delta = 0 flops)" } else { "mismatch: see per-stage table above" });
        }
    }
    md
}

/// llama-normalized deterministic headline (contract 4b).
pub fn render_headline_section(rows: &[HeadlineRow]) -> String {
    let mut md = String::new();
    md.push_str("## llama-Normalized Work-Rate Headline (deterministic denominator)\n\n");
    md.push_str("Both engines execute the SAME deck (GGUF-derived). `FLOP/s = deck_total / p50_wall_clock`; ratios use identical aggregation as standard-mode latency ratios, now attached to the deterministic denominator.\n\n");
    md.push_str("| Tokens | Threads | Engine | llama.cpp FLOP/s | GERu FLOP/s | llama-Normalized Headline |\n");
    md.push_str("|:---:|:---:|:---:|---:|---:|---:|\n");
    for r in rows {
        let ratio = if r.llama_flops_per_sec > 0.0 {
            r.geru_flops_per_sec / r.llama_flops_per_sec
        } else {
            0.0
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.2} GFLOP/s | {:.2} GFLOP/s | **{:.2}×** |",
            r.tokens,
            r.threads,
            r.geru_engine_label,
            r.llama_flops_per_sec / 1e9,
            r.geru_flops_per_sec / 1e9,
            ratio
        );
    }
    md.push('\n');
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cv_of_zero_or_negative_mean_is_zero() {
        assert_eq!(cv_from_std_dev(1.0, 0.0), 0.0);
        assert_eq!(cv_from_std_dev(1.0, -5.0), 0.0);
        assert_eq!(cv_from_std_dev(-1.0, 5.0), 0.0);
    }

    #[test]
    fn cv_of_two_element_sample() {
        // Sample 4,6: mean 5, sample var 2, std sqrt(2) -> CV = 28.284...
        assert!((cv_from_std_dev(2f64.sqrt(), 5.0) - 28.284_271).abs() < 1e-5);
    }

    #[test]
    fn flops_per_sec_divides_by_millis() {
        // 1000 FLOPs in 10 ms = 100,000 FLOP/s.
        assert_eq!(flops_per_sec(1000, 10.0), 100_000.0);
        assert_eq!(flops_per_sec(1000, 0.0), 0.0);
    }

    #[test]
    fn stage_snapshot_totals_match_engine_semantics() {
        let s = StageFlopsSnapshot {
            rmsnorm_flops: 1,
            qkv_flops: 2,
            rope_flops: 3,
            gqa_flops: 4,
            attn_out_flops: 5,
            ffn_flops: 6,
            output_norm_flops: 7,
        };
        assert_eq!(s.total(), 28);
    }
}
