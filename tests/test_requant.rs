// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! In-RAM F16 requant auto-dispatch tests for legacy `.gguf` fallback loading.
//!
//! Covers:
//! * quant-class detection: synthetic `F16` GGUF triggers in-RAM requant without writing any
//!   `.gguf.geru` sidecar to disk; `Q8_0` GGUF leaves native Q8_0 kernels untouched,
//! * parity anchor of in-RAM requant embeddings against the convert-based `F16` path (`cos >= 0.99`),
//! * bit-deterministic reproducibility across multiple opens.

use geru_rt::embedding::cosine_similarity_f32;
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};

const PROMPT: &str = "Galidoc is a modern local-first multimodal information retrieval platform powered by AI embeddings and vector search.";

fn temp_gguf_path(tag: &str) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "geru_requant_test_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn config(requant: Option<bool>, threads: usize) -> EngineConfig {
    EngineConfig {
        num_threads: threads,
        mrl_dim: None,
        f16_requant: requant,
        attention_mask: geru_rt::attention::AttentionMask::Causal,
        device: DevicePreference::Cpu,
        ..Default::default()
    }
}

/// Synthetic F16 GGUF + requant default-ON: engages in-RAM requant for all 2*7 GEMM tensors,
/// emits no `.gguf.geru` sidecar on disk, and matches the native F16 fallback path (`cos >= 0.99`).
#[test]
fn requant_synthetic_f16_gguf_auto_dispatch_and_parity() {
    let gguf_path = temp_gguf_path("f16_parity");
    let sidecar_path = std::path::PathBuf::from(format!("{}.geru", gguf_path.display()));
    let _ = std::fs::remove_file(&sidecar_path);

    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::Qwen3_0_6B, Some(2), Some(256))
        .expect("generate synthetic F16 GGUF");

    let req_engine = if geru_rt::kernels::has_vnni() {
        let eng = GeruEngine::open(&gguf_path, config(None, 4))
            .expect("open synthetic F16 GGUF (auto requant)");
        assert!(
            eng.requant_engaged,
            "F16 GGUF must auto-engage in-RAM requant dispatch on VNNI hosts"
        );
        eng
    } else {
        let auto_eng = GeruEngine::open(&gguf_path, config(None, 4))
            .expect("open synthetic F16 GGUF (non-VNNI auto check)");
        assert!(
            !auto_eng.requant_engaged,
            "f16_requant=None must remain disengaged on non-VNNI hosts"
        );
        drop(auto_eng);
        let forced = GeruEngine::open(&gguf_path, config(Some(true), 4))
            .expect("open synthetic F16 GGUF (explicit f16_requant=Some(true))");
        assert!(
            forced.requant_engaged,
            "f16_requant=Some(true) must engage in-RAM requant on AVX2 hosts"
        );
        forced
    };
    let mut req_engine = req_engine;
    assert!(
        !sidecar_path.exists(),
        "opening F16 GGUF must never write a .gguf.geru sidecar to disk"
    );

    let cache = req_engine
        .requant_cache
        .as_ref()
        .expect("in-RAM requant cache required");
    let (tensor_count, cache_bytes, _build_ms) = cache.stats();
    assert_eq!(
        tensor_count, 14,
        "2 layers x 7 GEMM tensors must all requantize"
    );
    assert!(cache_bytes > 0);
    assert!(!cache.provenance.is_empty());

    let (req_emb, _flops) = req_engine.embed(PROMPT).expect("embed requant");
    assert_eq!(req_emb.dim, 1024);
    assert!(req_emb.fp32.iter().all(|v| v.is_finite()));
    let norm: f32 = req_emb.fp32.iter().map(|&v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit L2 norm, got {}", norm);
    drop(req_engine);

    let mut nat_engine =
        GeruEngine::open(&gguf_path, config(Some(false), 4))
            .expect("open synthetic F16 GGUF (native fallback)");
    assert!(
        !nat_engine.requant_engaged,
        "f16_requant=false must not engage requant"
    );
    assert!(nat_engine.requant_cache.is_none());

    let (nat_emb, _) = nat_engine.embed(PROMPT).expect("embed native");
    let cos = cosine_similarity_f32(&req_emb.fp32, &nat_emb.fp32);
    println!("[REQUANT-TEST] synthetic 2L F16 requant vs native cosine = {:.8}", cos);
    assert!(
        cos >= 0.990,
        "in-RAM requant parity vs native F16 must be >= 0.990, got {:.8}",
        cos
    );

    drop(nat_engine);
    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&sidecar_path);
}

/// Deterministic in-RAM build contract: opening the same F16 GGUF twice yields identical embeddings.
#[test]
fn requant_open_is_deterministic_in_ram() {
    let gguf_path = temp_gguf_path("deterministic");
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::Qwen3_0_6B, Some(2), Some(256))
        .expect("generate synthetic F16 GGUF");

    let mut a = GeruEngine::open(&gguf_path, config(Some(true), 4))
        .expect("open A");
    let mut b = GeruEngine::open(&gguf_path, config(Some(true), 4))
        .expect("open B");
    let (ea, _) = a.embed(PROMPT).expect("embed A");
    let (eb, _) = b.embed(PROMPT).expect("embed B");
    assert_eq!(ea.fp32, eb.fp32, "in-RAM requant must be bit-deterministic across opens");

    drop(a);
    drop(b);
    let _ = std::fs::remove_file(&gguf_path);
}

/// Q8_0 model + requant enabled: classifies ZERO requantizable tensors so native Q8_0 stays untouched.
#[test]
fn requant_q8_0_model_untouched() {
    let models_dir = geru_rt::fs_util::resolve_models_dir();
    let model_path = std::env::var("STEPC_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            let harrier_q8 = models_dir.join("harrier-oss-v1-0.6b-q8_0.gguf");
            if harrier_q8.exists() {
                harrier_q8
            } else {
                models_dir.join("Qwen3-Embedding-4B-q8_0.gguf")
            }
        });
    if !model_path.exists() {
        eprintln!("[skip] Q8_0 model not present: {}", model_path.display());
        return;
    }

    let mut engine = GeruEngine::open(
        &model_path,
        config(Some(true), 4),
    )
    .expect("open Q8_0 model");
    assert!(
        !engine.requant_engaged,
        "Q8_0 model must never engage the F16 requant dispatch"
    );
    assert!(
        engine.requant_cache.is_none(),
        "no requant cache entries for native Q8_0 weights"
    );
    let (emb, _flops) = engine.embed(PROMPT).expect("embed");
    assert!(emb.fp32.iter().all(|v| v.is_finite()));
}

#[test]
fn requant_f16_and_q8_0_simd_matches_scalar_exact() {
    use geru_rt::kernels::{
        amax_f16_bytes, amax_q8_0_row, requant_f16_row_to_rowq8_panel_lane,
        requant_q8_0_to_rowq8, requant_q8_0_to_rowq8_panel,
    };
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use geru_rt::requant::{
        quantize_f16_block_to_q8_0, requant_16bit_tensor_into,
        requant_16bit_tensor_to_blockq8_panel_into, requant_16bit_tensor_to_rowq8_panel_into,
    };
    use geru_rt::types::GgmlType;

    // Deterministic synthetic F16 tensor [in_dim=288, rows=8] including zero row and subnormals.
    let in_dim = 288usize;
    let rows = 8usize;
    let n_blocks = in_dim / 32;
    let mut f16_bytes = vec![0u8; rows * in_dim * 2];
    for r in 0..rows {
        if r == 3 {
            continue; // exact zero row
        }
        for c in 0..in_dim {
            let val = if (r * in_dim + c) % 17 == 0 {
                0.0f32
            } else {
                let s = ((r * 31 + c * 7) % 255) as f32 - 127.0;
                s * 0.015625
            };
            let h = f32_to_f16(val);
            let off = (r * in_dim + c) * 2;
            f16_bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
        }
    }

    // 1. Verify quantize_f16_block_to_q8_0 and requant_16bit_tensor_into against scalar reference.
    let mut q8_out = vec![0u8; rows * n_blocks * 34];
    requant_16bit_tensor_into(&f16_bytes, GgmlType::F16, in_dim, rows, 2, &mut q8_out).unwrap();
    for r in 0..rows {
        for b in 0..n_blocks {
            let s = &f16_bytes[(r * in_dim + b * 32) * 2..(r * in_dim + (b + 1) * 32) * 2];
            let mut src_u16 = [0u16; 32];
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for e in 0..32 {
                let h = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
                src_u16[e] = h;
                let v = f16_to_f32(h);
                vals[e] = v;
                amax = amax.max(v.abs());
            }
            let mut scalar34 = [0u8; 34];
            if amax > 0.0 {
                let d = amax / 127.0;
                let id = 1.0 / d;
                let db = f32_to_f16(d);
                scalar34[0] = (db & 0xFF) as u8;
                scalar34[1] = (db >> 8) as u8;
                for e in 0..32 {
                    scalar34[2 + e] = ((vals[e] * id).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            let mut blk_out = [0u8; 34];
            quantize_f16_block_to_q8_0(&src_u16, &mut blk_out);
            assert_eq!(blk_out, scalar34, "quantize_f16_block_to_q8_0 mismatch r={} b={}", r, b);
            let off = (r * n_blocks + b) * 34;
            assert_eq!(&q8_out[off..off + 34], &scalar34, "requant_16bit_tensor_into mismatch r={} b={}", r, b);
        }
    }

    // 2. Verify Blockq8 panel bit-exactness vs Q8_0.
    let mut bq_out = vec![0u8; rows * n_blocks * 34];
    requant_16bit_tensor_to_blockq8_panel_into(&f16_bytes, GgmlType::F16, in_dim, rows, 2, &mut bq_out).unwrap();
    let panel_len = rows * n_blocks * 32;
    for t in 0..(rows / 4) {
        for lane in 0..4 {
            let r = t * 4 + lane;
            for b in 0..n_blocks {
                let q_off = (r * n_blocks + b) * 34;
                let p_off = (t * n_blocks + b) * 128 + lane * 32;
                let s_off = panel_len + (t * n_blocks + b) * 8 + lane * 2;
                assert_eq!(&bq_out[s_off..s_off + 2], &q8_out[q_off..q_off + 2]);
                for k in 0..32 {
                    assert_eq!(bq_out[p_off + k], q8_out[q_off + 2 + k] ^ 0x80);
                }
            }
        }
    }

    // 3. Verify Rowq8 F16 path + amax_f16_bytes + requant_f16_row_to_rowq8_panel_lane.
    let mut rq_out = vec![0u8; panel_len + rows * 4];
    requant_16bit_tensor_to_rowq8_panel_into(&f16_bytes, GgmlType::F16, in_dim, rows, 2, &mut rq_out).unwrap();
    for r in 0..rows {
        let row_src = &f16_bytes[r * in_dim * 2..(r + 1) * in_dim * 2];
        let mut scalar_amax = 0.0f32;
        for c in 0..in_dim {
            let h = u16::from_le_bytes([row_src[c * 2], row_src[c * 2 + 1]]);
            scalar_amax = scalar_amax.max(f16_to_f32(h).abs());
        }
        assert_eq!(amax_f16_bytes(row_src).to_bits(), scalar_amax.to_bits());
        let dr = f32::from_le_bytes(rq_out[panel_len + r * 4..panel_len + (r + 1) * 4].try_into().unwrap());
        assert_eq!(dr.to_bits(), (scalar_amax / 127.0).to_bits());

        let t = r / 4;
        let lane = r % 4;
        let mut lane_check = vec![0u8; n_blocks * 128];
        if dr > 0.0 {
            requant_f16_row_to_rowq8_panel_lane(row_src, n_blocks, 1.0 / dr, &mut lane_check, lane);
            for b in 0..n_blocks {
                let p_off = (t * n_blocks + b) * 128 + lane * 32;
                assert_eq!(&rq_out[p_off..p_off + 32], &lane_check[b * 128 + lane * 32..b * 128 + (lane + 1) * 32]);
            }
        }
    }

    // 4. Verify Q8_0 -> Rowq8 (row & panel) amax and bit-exactness.
    let rq_q8_row = requant_q8_0_to_rowq8(&q8_out, in_dim, rows, "test", 2).unwrap();
    let rq_q8_panel = requant_q8_0_to_rowq8_panel(&q8_out, in_dim, rows, "test", 2).unwrap();
    assert_eq!(rq_q8_row.row_scales.as_slice(), rq_q8_panel.row_scales.as_slice());
    let q8_panel_bytes = rq_q8_panel.tetrad_panel_bytes().unwrap();
    for r in 0..rows {
        let row_q8 = &q8_out[r * n_blocks * 34..(r + 1) * n_blocks * 34];
        let mut scalar_amax = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row_q8[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for &q in &blk[2..34] {
                scalar_amax = scalar_amax.max((d * (q as i8 as f32)).abs());
            }
        }
        assert_eq!(amax_q8_0_row(row_q8, n_blocks).to_bits(), scalar_amax.to_bits());
        let t = r / 4;
        let lane = r % 4;
        for b in 0..n_blocks {
            let r_off = r * n_blocks * 34 + b * 34 + 2;
            let p_off = (t * n_blocks + b) * 128 + lane * 32;
            assert_eq!(
                &rq_q8_row.bytes.as_slice()[r_off..r_off + 32],
                &q8_panel_bytes[p_off..p_off + 32]
            );
        }
    }
}

#[test]
#[should_panic]
fn requant_f16_row_to_q8_0_rejects_n_blocks_overflow() {
    geru_rt::kernels::requant_f16_row_to_q8_0(&[], &mut [], 1usize << 58);
}

#[test]
#[should_panic]
fn requant_f16_tetrad_to_blockq8_rejects_n_blocks_overflow() {
    geru_rt::kernels::requant_f16_tetrad_to_blockq8(&[], 1usize << 58, &mut [], &mut []);
}

#[test]
#[should_panic]
fn requant_f16_row_to_rowq8_panel_lane_rejects_n_blocks_overflow() {
    geru_rt::kernels::requant_f16_row_to_rowq8_panel_lane(&[], 1usize << 58, 1.0, &mut [], 0);
}

#[test]
#[should_panic]
fn amax_q8_0_row_rejects_n_blocks_overflow() {
    let _ = geru_rt::kernels::amax_q8_0_row(&[], 1usize << 59);
}

#[test]
#[should_panic]
fn requant_q8_0_row_with_inv_scale_rejects_n_blocks_overflow() {
    geru_rt::kernels::requant_q8_0_row_with_inv_scale(&[], &mut [], 1usize << 59, 1.0);
}

#[test]
#[should_panic]
fn requant_q8_0_row_to_panel_lane_rejects_n_blocks_overflow() {
    geru_rt::kernels::requant_q8_0_row_to_panel_lane(&[], 1usize << 59, 1.0, &mut [], 0);
}

#[test]
fn requant_and_amax_nan_inf_simd_matches_scalar_all_lanes() {
    use geru_rt::kernels::{
        amax_f16_bytes, amax_q8_0_row, quantize_f16_u16_block_to_q8_0,
        requant_f16_row_to_q8_0, requant_f16_row_to_rowq8_panel_lane,
        requant_f16_tetrad_to_blockq8, requant_q8_0_row_to_panel_lane,
        requant_q8_0_row_with_inv_scale,
    };
    use geru_rt::quant::{f16_to_f32, f32_to_f16};

    const F16_PINF: u16 = 0x7C00;
    const F16_NINF: u16 = 0xFC00;
    const F16_QNAN: u16 = 0x7E00;
    const F16_SNAN: u16 = 0x7C01;

    fn scalar_quantize_f16_block(src_u16: &[u16; 32]) -> [u8; 34] {
        let mut amax = 0.0f32;
        let mut has_non_finite = false;
        let mut vals = [0.0f32; 32];
        for (i, &h) in src_u16.iter().enumerate() {
            let v = f16_to_f32(h);
            vals[i] = v;
            if !v.is_finite() {
                has_non_finite = true;
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let mut dst = [0u8; 34];
        if amax == 0.0f32 || !amax.is_finite() || has_non_finite {
            return dst;
        }
        let d = amax / 127.0f32;
        let id = 1.0f32 / d;
        let d_bits = f32_to_f16(d);
        dst[0] = (d_bits & 0xFF) as u8;
        dst[1] = (d_bits >> 8) as u8;
        for i in 0..32 {
            dst[2 + i] = ((vals[i] * id).round().clamp(-127.0f32, 127.0f32) as i8) as u8;
        }
        dst
    }

    // 1. Test NaN (at every lane index 0..32) and +-Inf on F16 -> Q8_0 and Blockq8.
    let mut base_u16 = [0u16; 32];
    for i in 0..32 {
        base_u16[i] = f32_to_f16((i as f32 - 15.5) * 0.25);
    }

    for &special in &[F16_QNAN, F16_SNAN, F16_PINF, F16_NINF] {
        for lane in 0..32 {
            let mut blk = base_u16;
            blk[lane] = special;
            let expected = scalar_quantize_f16_block(&blk);
            assert_eq!(expected, [0u8; 34]);

            let mut out_blk = [0xAAu8; 34];
            quantize_f16_u16_block_to_q8_0(&blk, &mut out_blk);
            assert_eq!(out_blk, expected, "block quant mismatch special={:#06x} lane={}", special, lane);

            // Multi-block row: [bad block, finite block, bad block]
            let mut row_bytes = Vec::with_capacity(3 * 64);
            for &h in &blk {
                row_bytes.extend_from_slice(&h.to_le_bytes());
            }
            for &h in &base_u16 {
                row_bytes.extend_from_slice(&h.to_le_bytes());
            }
            for &h in &blk {
                row_bytes.extend_from_slice(&h.to_le_bytes());
            }
            let mut row_q8 = vec![0xAAu8; 3 * 34];
            requant_f16_row_to_q8_0(&row_bytes, &mut row_q8, 3);
            assert_eq!(&row_q8[0..34], &expected);
            assert_eq!(&row_q8[34..68], &scalar_quantize_f16_block(&base_u16));
            assert_eq!(&row_q8[68..102], &expected);

            // Tetrad Blockq8: lane 0..3 gets bad block, others finite.
            let mut tetrad = vec![0u8; 4 * 64];
            for r in 0..4 {
                let src_row = if r == (lane % 4) { &blk } else { &base_u16 };
                for (e, &h) in src_row.iter().enumerate() {
                    let off = r * 64 + e * 2;
                    tetrad[off..off + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            let mut panel = vec![0u8; 128];
            let mut scales = vec![0xAAu8; 8];
            requant_f16_tetrad_to_blockq8(&tetrad, 1, &mut panel, &mut scales);
            let bad_r = lane % 4;
            assert_eq!(&scales[bad_r * 2..bad_r * 2 + 2], &[0u8, 0u8]);
            assert_eq!(&panel[bad_r * 32..(bad_r + 1) * 32], &[0x80u8; 32]);
        }
    }

    // 2. Test amax_f16_bytes across every lane and multiple lengths (8, 9, 31, 32, 33, 64).
    for &n in &[8usize, 9, 31, 32, 33, 64] {
        let mut f16_vals = vec![0u16; n];
        for (i, slot) in f16_vals.iter_mut().enumerate() {
            *slot = f32_to_f16(((i % 19) as f32 - 9.0) * 0.5);
        }
        for pos in 0..n {
            for &special in &[F16_QNAN, F16_SNAN, F16_PINF, F16_NINF] {
                let mut vals = f16_vals.clone();
                vals[pos] = special;
                let mut bytes = Vec::with_capacity(n * 2);
                let mut scalar_amax = 0.0f32;
                for &h in &vals {
                    bytes.extend_from_slice(&h.to_le_bytes());
                    let a = f16_to_f32(h).abs();
                    if a > scalar_amax {
                        scalar_amax = a;
                    }
                }
                let got = amax_f16_bytes(&bytes);
                assert_eq!(
                    got.to_bits(),
                    scalar_amax.to_bits(),
                    "amax_f16_bytes mismatch n={} pos={} special={:#06x}: got={} expected={}",
                    n, pos, special, got, scalar_amax
                );
            }
        }
    }

    // 3. Test requant_f16_row_to_rowq8_panel_lane with NaN / +-Inf and extreme idr.
    for &idr in &[1.0f32, 0.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut row_bytes = Vec::with_capacity(64);
        let mut src_u16 = [0u16; 32];
        for i in 0..32 {
            src_u16[i] = match i % 5 {
                0 => F16_QNAN,
                1 => F16_PINF,
                2 => F16_NINF,
                3 => f32_to_f16(0.0),
                _ => f32_to_f16((i as f32) - 16.0),
            };
            row_bytes.extend_from_slice(&src_u16[i].to_le_bytes());
        }
        let mut panel = vec![0u8; 128];
        requant_f16_row_to_rowq8_panel_lane(&row_bytes, 1, idr, &mut panel, 2);
        for e in 0..32 {
            let v = f16_to_f32(src_u16[e]);
            let qi = (v * idr).round() as i32;
            let expected = (qi.clamp(-127, 127) + 128) as u8;
            assert_eq!(
                panel[2 * 32 + e],
                expected,
                "requant_f16_row_to_rowq8_panel_lane mismatch idr={} e={}",
                idr, e
            );
        }
    }

    // 4. Test amax_q8_0_row, requant_q8_0_row_with_inv_scale, requant_q8_0_row_to_panel_lane.
    let n_blocks = 10usize;
    let mut q8_row = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let d_bits = match b {
            1 => F16_QNAN,
            4 => F16_PINF,
            8 => F16_NINF,
            9 => F16_SNAN,
            _ => f32_to_f16(0.25 + (b as f32) * 0.1),
        };
        q8_row[b * 34..b * 34 + 2].copy_from_slice(&d_bits.to_le_bytes());
        for k in 0..32 {
            // Include q = 0 so +-Inf * 0.0 exercises NaN generation inside block_q8_0_amax_vec.
            let q = if k == b { 0i8 } else { ((k as i8) - 16).clamp(-127, 127) };
            q8_row[b * 34 + 2 + k] = q as u8;
        }
    }

    let mut scalar_amax_q8 = 0.0f32;
    for b in 0..n_blocks {
        let blk = &q8_row[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..34] {
            let w = (d * q as i8 as f32).abs();
            if w > scalar_amax_q8 {
                scalar_amax_q8 = w;
            }
        }
    }
    assert_eq!(amax_q8_0_row(&q8_row, n_blocks).to_bits(), scalar_amax_q8.to_bits());

    // Also test finite + NaN-only Q8_0 row (ignoring Inf blocks).
    let mut q8_nan_only = q8_row.clone();
    for b in [4usize, 8usize] {
        let d_bits = f32_to_f16(0.5);
        q8_nan_only[b * 34..b * 34 + 2].copy_from_slice(&d_bits.to_le_bytes());
    }
    let mut scalar_amax_nan_only = 0.0f32;
    for b in 0..n_blocks {
        let blk = &q8_nan_only[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..34] {
            let w = (d * q as i8 as f32).abs();
            if w > scalar_amax_nan_only {
                scalar_amax_nan_only = w;
            }
        }
    }
    assert_eq!(
        amax_q8_0_row(&q8_nan_only, n_blocks).to_bits(),
        scalar_amax_nan_only.to_bits()
    );

    for &idr in &[0.5f32, 0.0f32, f32::NAN] {
        let mut row_out = vec![0u8; n_blocks * 34];
        let mut panel_out = vec![0u8; n_blocks * 128];
        requant_q8_0_row_with_inv_scale(&q8_row, &mut row_out, n_blocks, idr);
        requant_q8_0_row_to_panel_lane(&q8_row, n_blocks, idr, &mut panel_out, 3);
        for b in 0..n_blocks {
            let blk = &q8_row[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            assert_eq!(&row_out[b * 34..b * 34 + 2], &blk[0..2]);
            for (k, &q) in blk[2..34].iter().enumerate() {
                let v = d * q as i8 as f32;
                let qi = (v * idr).round() as i32;
                let expected = (qi.clamp(-127, 127) + 128) as u8;
                assert_eq!(row_out[b * 34 + 2 + k], expected, "row_out mismatch b={} k={} idr={}", b, k, idr);
                assert_eq!(panel_out[b * 128 + 3 * 32 + k], expected, "panel_out mismatch b={} k={} idr={}", b, k, idr);
            }
        }
    }
}
