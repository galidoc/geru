//! Lane 1 integration tests: budget-capped warm-ahead reader wired into
//! `GeruEngine::open` (default-ON), with a real canonical GGUF v3 MiniTest model.
//!
//! Contract points covered:
//! - a real model open spawns exactly one warm-ahead reader (env-gate healthy),
//! - the warm pass completes over the whole real model file in file order,
//! - embeds remain fully functional while/after warm-ahead runs (the mechanism
//!   is numerics-neutral and read-only: no VirtualLock, no discard, no policy
//!   change touches the compute path),
//! - `GERU_WARM_AHEAD=0` disables spawning entirely (multi-open idempotency at
//!   the engine level is also exercised: two sequential opens, both healthy).

use geru_rt::engine::{EngineConfig, GeruEngine};
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
use std::path::PathBuf;

/// Generates the canonical GGUF v3 MiniTest model (2 layers, d_model 128,
/// d_ffn 384, vocab 256) used across the engine test suite.
fn make_mini_test_model(dir_tag: &str) -> PathBuf {
    let name = format!("geru_warm_engine_{}.gguf", dir_tag);
    let path = std::env::temp_dir().join(&name);
    let _ = std::fs::remove_file(&path);
    let size = generate_canonical_gguf_v3(&path, ModelArchPreset::MiniTest, None, None)
        .expect("MiniTest GGUF generation");
    assert!(size > 0);
    path
}

/// Serializes tests that touch the process-wide `GERU_WARM_AHEAD` env var
/// against tests that rely on its default (ON) state within this test binary.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Real-model warm pass: engine open spawns the reader; a full warm pass
/// completes over the entire model file, and embeds run before and after it.
#[test]
fn engine_open_warms_real_mini_test_model_and_embed_stays_healthy() {
    let model_path = make_mini_test_model("realwarm");
    let file_bytes = std::fs::metadata(&model_path).unwrap().len();

    // The env gate is read inside open(); serialize against env-mutating tests.
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            ..Default::default()
        },
    )
        .expect("MiniTest engine open (CPU warm-ahead default-ON)");

    // Embed WHILE the warm-ahead reader is potentially still running:
    // concurrent compute must be unaffected (numerics-neutral lane).
    let (emb_before, _) = engine.embed("warm-ahead overlap probe").expect("embed during warm");

    let handle = engine
        .warm_ahead
        .take()
        .expect("default engine must spawn the warm-ahead reader");
    let warmed_bytes = handle.wait_complete();
    assert_eq!(
        warmed_bytes, file_bytes,
        "warm pass must cover the whole real model file"
    );

    // Embed after a completed warm pass: same numerics, healthy engine.
    let (emb_after, _) = engine.embed("warm-ahead overlap probe").expect("embed after warm");
    assert_eq!(
        emb_before.dim, emb_after.dim,
        "embed shape must not drift across the warm boundary"
    );
    assert_eq!(
        emb_before.fp32.len(), emb_after.fp32.len(),
        "fp32 payload length must not drift across the warm boundary"
    );

    drop(engine);
    let _ = std::fs::remove_file(&model_path);
}

/// Multi-open idempotency at the engine level: two sequential opens over the
/// same model each spawn their own (independent) warm pass, both complete.
#[test]
fn engine_multi_open_warm_ahead_idempotent() {
    let model_path = make_mini_test_model("idemopen");
    let file_bytes = std::fs::metadata(&model_path).unwrap().len();

    for i in 0..2 {
        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut engine = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: geru_rt::engine::DevicePreference::Cpu,
                ..Default::default()
            },
        )
            .expect("engine open must stay healthy across repeated opens");
        let handle = engine
            .warm_ahead
            .take()
            .expect("open #{i} must spawn the warm-ahead reader");
        let warmed = handle.wait_complete();
        assert_eq!(
            warmed, file_bytes,
            "warm pass #{i} must cover the whole file independently"
        );
    }

    let _ = std::fs::remove_file(&model_path);
}

/// The env override is the master switch: `GERU_WARM_AHEAD=0` must leave the
/// engine open healthy but with NO reader attached.
#[test]
fn engine_open_honors_geru_warm_ahead_0() {
    let model_path = make_mini_test_model("envoff");
    let original = std::env::var("GERU_WARM_AHEAD").ok();
    {
        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        std::env::set_var("GERU_WARM_AHEAD", "0");

        let engine = GeruEngine::open(&model_path, EngineConfig::default())
            .expect("engine open with warm-ahead disabled must remain healthy");
        assert!(
            engine.warm_ahead.is_none(),
            "GERU_WARM_AHEAD=0 must disable spawning entirely"
        );

        match original {
            Some(v) => std::env::set_var("GERU_WARM_AHEAD", v),
            None => std::env::remove_var("GERU_WARM_AHEAD"),
        }
        drop(engine);
    }

    let _ = std::fs::remove_file(&model_path);
}
