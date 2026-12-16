// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unit tests for CUDA graph keys, launch errors, residency planning, and kernel dispatch.

    use super::*;

    pub(super) static DISABLE_STREAMK: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    static CUDA_UNIT_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn cuda_test_lock() -> std::sync::MutexGuard<'static, ()> {
        CUDA_UNIT_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn sample_graph_key() -> CudaGraphKey {
        CudaGraphKey {
            seq_len: 16,
            kv_len: 16,
            kv_stride: 16,
            kv_write_offset: 0,
            pos_offset: 0,
            mask_type: 1,
            pool_code: 0,
            pool_num_items: 1,
            mrl_dim: Some(256),
            has_output_norm: true,
            do_l2_norm: true,
            capture_rerank_weights: false,
            n1_target_opt: Some(15),
            eff_p_target: Some(15),
            l1_multi_count: 0,
            factor_l0_u: None,
            aux_q_pos_len: 0,
            has_token_type_ids: false,
            aux_kv_blocked_len: 0,
            aux_doc_span_len: 0,
            aux_pool_idx_len: 0,
            imma_per_row: false,
            use_gpu_vocab_gather: true,
            x_preloaded_to_x_bda: false,
            disable_streamk: false,
            is_resident: true,
            pinned_layers: 4,
            pinned_ram_layers: 0,
            stream_slots: 0,
            prefix_cache_id: 0,
            prefix_len: 0,
        }
    }

    #[test]
    fn cuda_graph_key_distinguishes_mrl_dim_and_eff_p_target() {
        let base = sample_graph_key();
        let mut diff_mrl = base;
        diff_mrl.mrl_dim = Some(512);
        assert_ne!(base, diff_mrl);

        let mut none_mrl = base;
        none_mrl.mrl_dim = None;
        assert_ne!(base, none_mrl);

        let mut diff_eff_p = base;
        diff_eff_p.eff_p_target = Some(7);
        assert_ne!(base, diff_eff_p);

        let mut diff_res = base;
        diff_res.is_resident = false;
        assert_ne!(base, diff_res);

        let mut diff_pinned = base;
        diff_pinned.pinned_layers = 2;
        assert_ne!(base, diff_pinned);

        let mut diff_ram = base;
        diff_ram.pinned_ram_layers = 2;
        assert_ne!(base, diff_ram);

        let mut diff_slots = base;
        diff_slots.stream_slots = 2;
        assert_ne!(base, diff_slots);

        let mut diff_pfx_id = base;
        diff_pfx_id.prefix_cache_id = 1;
        assert_ne!(base, diff_pfx_id);

        let mut diff_pfx_len = base;
        diff_pfx_len.prefix_len = 8;
        assert_ne!(base, diff_pfx_len);

        let mut diff_tt = base;
        diff_tt.has_token_type_ids = true;
        assert_ne!(base, diff_tt);

        let mut diff_preload = base;
        diff_preload.x_preloaded_to_x_bda = true;
        assert_ne!(base, diff_preload);

        let mut diff_streamk = base;
        diff_streamk.disable_streamk = true;
        assert_ne!(base, diff_streamk);
    }

    #[test]
    fn cuda_launch_error_propagates_without_panic() {
        let _cuda_guard = cuda_test_lock();
        let cell = std::cell::Cell::new(None);
        CudaGpuEngine::record_cu_launch_rc(&cell, 700, 4, 1, 1, 256, 1024);
        // Preserves first error if another subsequent kernel also fails
        CudaGpuEngine::record_cu_launch_rc(&cell, 1, 8, 1, 1, 128, 0);
        let err = CudaGpuEngine::take_launch_error_from(&cell).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("cuLaunchKernel failed rc=700"), "got: {msg}");
        assert!(CudaGpuEngine::take_launch_error_from(&cell).is_ok());

        if let Ok(ctx) = CudaContext::global() {
            if ctx.make_current().is_ok() {
                let mut null_params: [*mut c_void; 1] = [ptr::null_mut()];
                // SAFETY: Intentional negative test passing a null `CUfunction` to exercise error capture.
                let rc = unsafe {
                    (ctx.api.cu_launch_kernel)(
                        ptr::null_mut(),
                        1,
                        1,
                        1,
                        32,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        null_params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                };
                assert_ne!(rc, CUDA_SUCCESS);
                CudaGpuEngine::record_cu_launch_rc(&cell, rc, 1, 1, 1, 32, 0);
                assert!(CudaGpuEngine::take_launch_error_from(&cell).is_err());
            }
        }
    }

    #[test]
    fn cuda_chunked_1024t_causal_matches_unchunked_on_real_kernels() {
        let _cuda_guard = cuda_test_lock();
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
        if !model_path.exists() {
            return;
        }
        let mut engine = match crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        let cos_of = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut max_diff = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
                max_diff = max_diff.max((x - y).abs());
            }
            (dot / (na.sqrt() * nb.sqrt()), max_diff)
        };

        let (cuda, vocab, mmap, mask) = engine
            .split_gpu_cuda_for_test()
            .expect("expected CUDA backend");

        let tokens: Vec<u32> = (0..1024)
            .map(|i| 100 + (i * 7) as u32)
            .collect();

        // 1. Production path (Stream-K ON): verify 512t-chunked causal prefill caps transient
        // buffers at 512t while staying accurate (<1e-5 at 2 layers, >=0.9993 at 28 layers despite
        // M=512 vs M=1024 Stream-K FP32 summation order + i8 rounding boundaries).
        let (chunked_emb, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, false, false)
            .expect("chunked 1024t embed");
        assert_eq!(
            cuda.scratch.capacity_transient_tokens, CUDA_CAUSAL_CHUNK_TOKENS,
            "chunked 1024t causal pass must keep transient buffers capped at 512t"
        );
        assert!(cuda.scratch.capacity_tokens >= 1024);

        let ref_emb = cuda
            .embed_tokens_unchunked_for_test(&tokens, vocab, mmap, mask, false)
            .expect("unchunked 1024t reference");
        let (prod_cos, prod_diff) = cos_of(&chunked_emb.fp32, &ref_emb.fp32);
        let prod_floor = if cuda.ctx.arch_profile.sm_count >= 64 { 0.9980 } else { 0.9993 };
        assert!(
            prod_cos >= prod_floor,
            "28-layer production 1024t chunked cosine {prod_cos} < {prod_floor} (diff={prod_diff:.6e})"
        );

        let orig_layers = cuda.num_layers;
        cuda.num_layers = 1;
        cuda.clear_graph_cache();
        let (c1, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, false, false)
            .expect("1-layer chunked 1024t");
        let u1 = cuda
            .embed_tokens_unchunked_for_test(&tokens, vocab, mmap, mask, false)
            .expect("1-layer unchunked 1024t");
        let (cos_1l, diff_1l) = cos_of(&c1.fp32, &u1.fp32);
        assert!(
            cos_1l >= 0.99999 && diff_1l < 1e-5,
            "1-layer Stream-K 1024t chunked vs unchunked: cos={cos_1l}, diff={diff_1l:.6e}"
        );
        cuda.num_layers = 2;
        cuda.clear_graph_cache();
        let (c2, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, false, false)
            .expect("2-layer chunked 1024t");
        let u2 = cuda
            .embed_tokens_unchunked_for_test(&tokens, vocab, mmap, mask, false)
            .expect("2-layer unchunked 1024t");
        cuda.num_layers = orig_layers;
        cuda.clear_graph_cache();
        let (cos_2l, diff_2l) = cos_of(&c2.fp32, &u2.fp32);
        assert!(
            cos_2l >= 0.99999 && diff_2l < 5e-4,
            "2-layer Stream-K 1024t chunked vs unchunked: cos={cos_2l}, diff={diff_2l:.6e}"
        );

        // 2. Real English >1000t causal prompt: chunked CUDA vs CPU FP32 ground truth
        let long_prose: String = (0..64)
            .map(|i| {
                format!(
                    "Record {i}: orbital spectrometer registered {} peak at harmonic {}.\n",
                    (i * 41 + 9) % 500,
                    (i * 17 + 2) % 31
                )
            })
            .collect();
        let mut cpu_eng = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open CPU");
        let real_toks = {
            let mut v = cpu_eng.tokenizer.encode(&long_prose, true);
            assert!(v.len() > 640, "expected >640 real tokens, got {}", v.len());
            v.truncate(1024);
            v
        };
        let (cpu_real_emb, _) = cpu_eng.embed_tokens(&real_toks, true).expect("cpu real >512t");
        drop(cpu_eng);

        let (cuda, vocab, mmap, mask) = engine
            .split_gpu_cuda_for_test()
            .expect("expected CUDA backend");
        let (cuda_real_emb, _, _) = cuda
            .embed_tokens_with_profile(&real_toks, vocab, mmap, mask, false, false)
            .expect("cuda real chunked");
        let (real_cos, _) = cos_of(&cuda_real_emb.fp32, &cpu_real_emb.fp32);
        assert!(
            real_cos >= 0.9992,
            "real prose >512t chunked CUDA vs CPU cosine {real_cos} < 0.9992"
        );

        // 3. Exact deterministic K-summation check (disable Stream-K cross-split FP32 non-associativity):
        // verifies full 28-layer 1024t chunked (both LastToken-sliced and full L-1) and AutoHybrid streamed
        // match non-chunked 1024t execution to <1e-5 (bit-exact 0.0 on matching L1 slicing).
        struct StreamKGuard;
        impl Drop for StreamKGuard {
            fn drop(&mut self) {
                DISABLE_STREAMK.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        DISABLE_STREAMK.store(true, std::sync::atomic::Ordering::Relaxed);
        let _sk_guard = StreamKGuard;

        let (det_chunked, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, false, false)
            .expect("det chunked 1024t");
        let (det_chunked_full_l1, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, true, false)
            .expect("det chunked full L-1 1024t");
        let det_ref = cuda
            .embed_tokens_unchunked_for_test(&tokens, vocab, mmap, mask, false)
            .expect("det unchunked 1024t");

        let (dc, dd) = cos_of(&det_chunked.fp32, &det_ref.fp32);
        assert!(
            dc >= 0.99999 && dd < 1e-5,
            "deterministic 28-layer 1024t chunked_sliced vs unchunked: cos={dc}, diff={dd:.6e}"
        );
        let (dcf, ddf) = cos_of(&det_chunked_full_l1.fp32, &det_ref.fp32);
        assert!(
            dcf >= 0.99999 && ddf < 5e-4,
            "deterministic 28-layer 1024t chunked_full_l1 vs unchunked: cos={dcf}, diff={ddf:.6e}"
        );
        let stream_cap_mb = {
            let st_det = engine.gpu_memory_stats().expect("stats det");
            let aligned = engine
                .gpu
                .as_ref()
                .unwrap()
                .layer_aligned_bytes();
            crate::budget::budget_mb_for_target_gpu_layers(
                &aligned,
                st_det.non_layer_vram_bytes,
                4,
                2,
                true,
            )
        };
        drop(engine);

        // 4. Non-gpu-vocab (`max-vram-mb` streamed) chunked causal path also matches
        let mut stream_eng = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(stream_cap_mb),
                ..Default::default()
            },
        )
        .expect("open streamed CUDA");
        let (scuda, svocab, smmap, smask) = stream_eng
            .split_gpu_cuda_for_test()
            .expect("expected CUDA backend");
        assert!(scuda.vocab_vram_buf.is_none());
        let (stream_emb, _, _) = scuda
            .embed_tokens_with_profile(&tokens, svocab, smmap, smask, false, false)
            .expect("streamed chunked 1024t embed");
        let (scos, sdiff) = cos_of(&stream_emb.fp32, &det_ref.fp32);
        assert!(
            scos >= 0.99999 && sdiff < 1e-5,
            "AutoHybrid streamed chunked 1024t vs unchunked: cos={scos}, diff={sdiff:.6e}"
        );
        drop(_sk_guard);
    }

    #[test]
    fn cuda_8192t_chunked_causal_caps_scratch_vram() {
        let _cuda_guard = cuda_test_lock();
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
        if !model_path.exists() {
            return;
        }
        let mut engine = match crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        let (cuda, vocab, mmap, mask) = engine
            .split_gpu_cuda_for_test()
            .expect("expected CUDA backend");

        let tokens: Vec<u32> = (0..8192)
            .map(|i| 100 + ((i * 53 + (i % 19) * 11) % 8192) as u32)
            .collect();
        let (emb, _, _) = cuda
            .embed_tokens_with_profile(&tokens, vocab, mmap, mask, false, false)
            .expect("chunked 8192t embed");

        assert_eq!(cuda.scratch.capacity_transient_tokens, CUDA_CAUSAL_CHUNK_TOKENS);
        assert!(cuda.scratch.capacity_tokens >= 8192);
        assert_eq!(cuda.scratch.gate_bda, 0);
        assert_eq!(cuda.scratch.x_collapse_bda, 0);
        assert_eq!(cuda.scratch.aux_attn_weights_bda, 0);
        assert!(
            cuda.scratch_buf.bytes < 90 * 1024 * 1024,
            "expected Harrier 8192t scratch_buf < 90 MiB, got {} MiB",
            cuda.scratch_buf.bytes as f64 / (1024.0 * 1024.0)
        );
        assert!(
            cuda.io_out_pinned.bytes < 16 * 1024 * 1024,
            "expected io_out_pinned < 16 MiB at 8192t causal, got {} MiB",
            cuda.io_out_pinned.bytes as f64 / (1024.0 * 1024.0)
        );
        let norm_sq: f32 = emb.fp32.iter().map(|x| x * x).sum();
        assert!((norm_sq.sqrt() - 1.0).abs() < 1e-3, "8192t norm={}", norm_sq.sqrt());
        eprintln!(
            "[CUDA-8192T-DIET] Harrier-0.6B 8192t scratch_vram={:.2} MiB, io_in={:.2} MiB, io_out={:.2} MiB",
            cuda.scratch_buf.bytes as f64 / (1024.0 * 1024.0),
            cuda.io_in_pinned.bytes as f64 / (1024.0 * 1024.0),
            cuda.io_out_pinned.bytes as f64 / (1024.0 * 1024.0),
        );
    }

    /// Adapts a target `--max-vram-mb` cap upward on GPUs whose CUDA driver context
    /// overhead exceeds the ~96-112 MiB baseline (e.g., ~390 MiB on RTX 4090),
    /// while preserving the exact `base_mb` cap on smaller-context GPUs.
    fn adaptive_harrier_vram_cap_mb(base_mb: u64) -> u64 {
        let ctx_mib = CudaContext::global()
            .map(|c| c.driver_ctx_vram_bytes.div_ceil(1024 * 1024))
            .unwrap_or(96);
        base_mb.max(ctx_mib.saturating_add(144))
    }

    #[test]
    fn cuda_fixed1_and_3tier_autohybrid_live_parity() {
        let _cuda_guard = cuda_test_lock();
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
        if !model_path.exists() {
            return;
        }
        let Ok(mut eng_ref) = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(2048),
                ..Default::default()
            },
        ) else {
            return;
        };
        let prompt = "Live verification of Fixed(1) single-slot DMA and 3-tier AutoHybrid cascade.";
        let (emb_ref, _) = eng_ref.embed(prompt).expect("embed ref");
        // Force 1 sync slot via tight --max-vram-mb (non_layer_vram + 1 layer + graph_reserve)
        let (f1_cap_mb, cap_3t_mb, cap_3t_ram_mb) = {
            let stats_ref = eng_ref.gpu_memory_stats().expect("stats ref");
            assert!(stats_ref.is_resident, "Harrier must fit resident under 2048 MiB");
            let aligned = eng_ref
                .gpu
                .as_ref()
                .unwrap()
                .layer_aligned_bytes();
            let f1 = crate::budget::budget_mb_for_target_gpu_layers(
                &aligned,
                stats_ref.non_layer_vram_bytes,
                1,
                2,
                true,
            );
            let t3 = crate::budget::budget_mb_for_target_gpu_layers(
                &aligned,
                stats_ref.non_layer_vram_bytes,
                4,
                2,
                true,
            );
            let ram_3t = (crate::budget::GPU_HOST_BASE_OVERHEAD_BYTES
                + stats_ref.staging_host_bytes)
                .div_ceil(1024 * 1024)
                + 8 * 15;
            (f1, t3, ram_3t)
        };
        drop(eng_ref);

        let mut eng_f1 = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(f1_cap_mb),
                ..Default::default()
            },
        )
        .expect("open CUDA 1-slot");
        let f1_stats = eng_f1.gpu_memory_stats().expect("stats 1-slot");
        assert_eq!(f1_stats.pinned_layer_count, 0);
        assert_eq!(f1_stats.stream_slot_count, 1);
        let (emb_f1, _) = eng_f1.embed(prompt).expect("embed 1-slot");
        drop(eng_f1);

        // Force 4 layers in VRAM (2 pinned + 2 async ring) and ~8 in Tier 2 + ~18 in Tier 3 NVMe.
        let mut eng_3t = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(cap_3t_mb),
                max_ram_mb: Some(cap_3t_ram_mb),
                ..Default::default()
            },
        )
        .expect("open CUDA 3-tier waterfall");
        let st_3t = eng_3t.gpu_memory_stats().expect("stats 3-tier");
        assert!(!st_3t.is_resident);
        assert!(
            st_3t.pinned_ram_layer_count > 0 && st_3t.nvme_stream_layer_count > 0,
            "expected mixed Tier 2 ({}) + Tier 3 ({}) layers",
            st_3t.pinned_ram_layer_count,
            st_3t.nvme_stream_layer_count
        );
        let (emb_3t, _) = eng_3t.embed(prompt).expect("embed 3-tier");

        for (name, cand) in [("Fixed(1)", &emb_f1), ("3-tier AutoHybrid", &emb_3t)] {
            let a = &cand.fp32;
            let b = &emb_ref.fp32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos >= 0.99999, "{name} parity cosine {cos} < 0.99999");
        }
    }

    #[test]
    fn cuda_visible_devices_ordinal_remapping_preserves_driver_order() {
        let u0 = [0x11u8; 16];
        let u1 = [0x22u8; 16];
        let lookup = |d: i32| match d {
            0 => Some(u0),
            1 => Some(u1),
            _ => None,
        };

        // Unset -> all driver ordinals.
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(2, None, lookup).unwrap(),
            vec![0, 1]
        );
        // Empty / "-1" / "0,-1" parsed via geru_env::parse_cuda_visible_devices_str.
        let empty = crate::geru_env::parse_cuda_visible_devices_str("-1");
        assert!(
            CudaContext::resolve_visible_ordinals_with_uuids(1, Some(&empty), lookup).is_err()
        );
        let zero_stop = crate::geru_env::parse_cuda_visible_devices_str("0,-1");
        assert_eq!(zero_stop, vec!["0".to_string()]);
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(1, Some(&zero_stop), lookup).unwrap(),
            vec![0]
        );
        // CUDA_VISIBLE_DEVICES=1 -> nvcuda exposes dev_count=1 at remapped ordinal 0.
        let one = crate::geru_env::parse_cuda_visible_devices_str("1");
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(1, Some(&one), lookup).unwrap(),
            vec![0]
        );
        // CUDA_VISIBLE_DEVICES=1,2 -> nvcuda exposes dev_count=2 at remapped ordinals [0, 1].
        let one_two = crate::geru_env::parse_cuda_visible_devices_str("1,2");
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(2, Some(&one_two), lookup).unwrap(),
            vec![0, 1]
        );
        // CUDA_VISIBLE_DEVICES=1,0 -> driver already swapped them to [0, 1]; must NOT swap back to [1, 0].
        let one_zero = crate::geru_env::parse_cuda_visible_devices_str("1,0");
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(2, Some(&one_zero), lookup).unwrap(),
            vec![0, 1]
        );
        // UUID selector matches exact visible ordinal.
        let uuid_str = crate::types::format_gpu_uuid(&u1);
        let uuid_entries = crate::geru_env::parse_cuda_visible_devices_str(&uuid_str);
        assert_eq!(
            CudaContext::resolve_visible_ordinals_with_uuids(2, Some(&uuid_entries), lookup)
                .unwrap(),
            vec![1]
        );
    }

    #[test]
    fn cuda_poisoned_teardown_and_launch_err_poison_behavior() {
        let _cuda_guard = cuda_test_lock();
        if std::env::var("GERU_GPU_BACKEND")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"))
        {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "geru_cuda_poison_teardown_{}.gguf",
            std::process::id()
        ));
        crate::generator::generate_canonical_gguf_v3(
            &path,
            crate::generator::ModelArchPreset::MiniTest,
            Some(1),
            Some(128),
        )
        .expect("generate MiniTest 1L GGUF");
        let eng_res = crate::engine::GeruEngine::open(
            &path,
            crate::engine::EngineConfig {
                num_threads: 2,
                device: crate::types::DevicePreference::Cuda,
                ..Default::default()
            },
        );
        let Ok(mut eng) = eng_res else {
            let _ = std::fs::remove_file(&path);
            return;
        };
        {
            let (cuda, _, _, _) = eng.split_gpu_cuda_for_test().expect("CUDA backend");
            cuda.last_launch_err.set(Some(CudaLaunchError {
                rc: CUDA_ERROR_LAUNCH_TIMEOUT,
                gx: 1,
                gy: 1,
                gz: 1,
                threads: 64,
                shared_mem_bytes: 0,
            }));
            let err = cuda
                .take_launch_error()
                .expect_err("fatal launch error must return Err");
            let msg = err.to_string();
            assert!(
                msg.contains("702") && (msg.contains("WDDM") || msg.contains("TDR")),
                "expected WDDM TDR guidance on fatal launch error, got: {msg}"
            );
            assert!(cuda.ctx.is_poisoned(), "fatal launch rc must poison CudaContext");
            assert!(cuda.ctx.make_current().is_err(), "poisoned make_current must fail");
            cuda.ctx.bind_for_teardown();
            cuda.clear_graph_cache();
            cuda.clear_prefix_cache();
        }
        drop(eng);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cuda_interleaved_autohybrid_tier2_tier3_nvme_parity() {
        let _cuda_guard = cuda_test_lock();
        let model_path = std::path::Path::new("benchmarks/models/Qwen3-Embedding-4B.geru");
        if !model_path.exists() {
            eprintln!("SKIP Tier-3 NVMe parity test: model missing");
            return;
        }
        let open_eng = |vram_mb: Option<u64>, max_ram_mb: Option<u64>| {
            crate::engine::GeruEngine::open(
                model_path,
                crate::engine::EngineConfig {
                    device: crate::engine::DevicePreference::Cuda,
                    strict_cuda: true,
                    max_vram_mb: vram_mb,
                    max_ram_mb,
                    ..Default::default()
                },
            )
        };

        let mut all_eng = match open_eng(None, None) {
            Ok(e) => e,
            Err(e) if e.to_string().contains("[GERU-GPU]") => {
                eprintln!("SKIP Tier-3 NVMe parity test: {e}");
                return;
            }
            Err(e) => panic!("open Qwen3-4B: {e:?}"),
        };
        let tok32: Vec<u32> = (0..32).map(|i| 100 + (i as u32 % 500)).collect();
        let tok512: Vec<u32> = (0..512).map(|i| 100 + (i as u32 % 500)).collect();
        let ref32 = all_eng.embed_tokens(&tok32, true).expect("all 32t").0.fp32;
        let ref512 = all_eng.embed_tokens(&tok512, true).expect("all 512t").0.fp32;
        drop(all_eng);

        let checks: &[(&str, Option<u64>)] = &[
            ("tier2_only", None),
            ("mixed_tier2_tier3", Some(450)),
            ("tier3_pure_nvme", Some(96)),
        ];
        for &(label, max_ram_mb) in checks {
            let mut eng = open_eng(Some(3072), max_ram_mb).expect("open Qwen3-4B");
            {
                let (cuda, _, _, _) = eng
                    .split_gpu_cuda_for_test()
                    .expect("expected CUDA engine");
                let st = cuda.memory_stats();
                let alloc_mib = st.allocated_vram_bytes as f64 / (1024.0 * 1024.0);
                assert!(
                    alloc_mib <= 3072.0,
                    "{label}: allocated VRAM {alloc_mib:.2} MiB exceeds 3072 MiB"
                );
                assert!(
                    st.peak_vram_mib <= 3072.0,
                    "{label}: process peak VRAM {:.2} MiB exceeds 3072 MiB (process-total VRAM budget)",
                    st.peak_vram_mib
                );
                assert!(
                    (24..36).contains(&cuda.pinned_layers),
                    "{label}: unexpected pinned_layers={}",
                    cuda.pinned_layers
                );
                assert_eq!(cuda.stream_slots, 2, "{label}: expected 2 stream slots");
                let overflow = 36 - cuda.pinned_layers;
                let expected_overflow =
                    crate::gpu::build_layer_residency_schedule(36, cuda.pinned_layers, true).1;
                assert_eq!(
                    cuda.overflow_layer_indices, expected_overflow,
                    "{label}: expected interleaved overflow indices"
                );
                assert_eq!(
                    cuda.pinned_overflow_layers.len() + cuda.nvme_stream_layers,
                    overflow,
                    "{label}: Tier-2 + Tier-3 must sum to overflow"
                );
                match label {
                    "tier2_only" => assert_eq!(cuda.nvme_stream_layers, 0),
                    "mixed_tier2_tier3" => {
                        assert!(!cuda.pinned_overflow_layers.is_empty() && cuda.nvme_stream_layers > 0);
                    }
                    "tier3_pure_nvme" => assert_eq!(cuda.pinned_overflow_layers.len(), 0),
                    _ => {}
                }
            }
            for (tag, toks, ref_vec) in [("32t", &tok32, &ref32), ("512t", &tok512, &ref512)] {
                // Run twice to exercise both graph capture/ungraphed and replay.
                let _ = eng.embed_tokens(toks, true).expect("pass 1");
                let emb = eng.embed_tokens(toks, true).expect("pass 2").0.fp32;
                let max_diff = emb
                    .iter()
                    .zip(ref_vec.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("[{label} {tag}] max|Δ| vs all-VRAM = {max_diff:.8}");
                assert!(
                    max_diff <= 1e-5,
                    "{label} {tag}: max_diff {max_diff} > 1e-5"
                );
            }
            let st_after = eng.gpu_memory_stats().expect("stats after embed");
            assert!(
                st_after.peak_vram_mib <= 3072.0,
                "{label}: post-inference process peak VRAM {:.2} MiB exceeds 3072 MiB (process-total VRAM budget)",
                st_after.peak_vram_mib
            );
        }
    }

    #[test]
    fn cuda_active_engine_vram_guard_and_runtime_growth_cap() {
        let _cuda_guard = cuda_test_lock();
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
        if !model_path.exists() {
            return;
        }
        let baseline_active = active_engine_vram_bytes();
        let mut eng1 = match crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        let st1 = eng1.gpu_memory_stats().expect("eng1 stats");
        assert!(st1.allocated_vram_bytes > 400 * 1024 * 1024);
        assert_eq!(
            active_engine_vram_bytes(),
            baseline_active + st1.allocated_vram_bytes,
            "ACTIVE_ENGINE_VRAM_BYTES must match Engine 1 buffer allocations"
        );

        // Opening a 2nd capped engine while Engine 1 (>400 MiB) is live must fail cleanly.
        let cap_mb = adaptive_harrier_vram_cap_mb(384);
        let err_res = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(cap_mb),
                ..Default::default()
            },
        );
        assert!(
            err_res.is_err(),
            "2nd capped {cap_mb} MiB engine must reject while Engine 1 consumes >400 MiB"
        );
        assert_eq!(
            active_engine_vram_bytes(),
            baseline_active + st1.allocated_vram_bytes,
            "failed open must not leak ACTIVE_ENGINE_VRAM_BYTES"
        );

        drop(eng1);
        assert_eq!(
            active_engine_vram_bytes(),
            baseline_active,
            "dropping Engine 1 must release ACTIVE_ENGINE_VRAM_BYTES"
        );

        let mut eng2 = crate::engine::GeruEngine::open(
            &model_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                max_vram_mb: Some(cap_mb),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{cap_mb} MiB streamed CUDA opens cleanly after Engine 1 drops: {e:?}"));
        let st2 = eng2.gpu_memory_stats().expect("eng2 stats");
        assert_eq!(
            active_engine_vram_bytes(),
            baseline_active + st2.allocated_vram_bytes
        );

        // Runtime scratch growth that would breach max_vram_mb must fail cleanly before allocating.
        {
            let (cuda2, _, _, _) = eng2.split_gpu_cuda_for_test().expect("CUDA eng2");
            let grow_err = cuda2.ensure_scratch_and_io_capacity(65536, 65536, 65536, false, false, false);
            assert!(
                grow_err.is_err(),
                "runtime 64k-token scratch growth must fail under {cap_mb} MiB cap"
            );
            assert_eq!(
                active_engine_vram_bytes(),
                baseline_active + cuda2.current_allocated_vram_bytes()
            );
        }
        drop(eng2);
        assert_eq!(active_engine_vram_bytes(), baseline_active);
    }

    #[test]
    fn needs_aux_for_pass_covers_row_m128_qdim_and_dp4a_without_unnecessary_g128_loads() {
        let _cuda_guard = cuda_test_lock();
        let models_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benchmarks/models");
        let geru_path = models_dir.join("harrier-oss-v1-0.6b.geru");
        if geru_path.exists() {
            let mut eng_def = match crate::engine::GeruEngine::open(
                &geru_path,
                crate::engine::EngineConfig {
                    device: crate::types::DevicePreference::Cuda,
                    ..Default::default()
                },
            ) {
                Ok(e) => e,
                Err(_) => return,
            };
            if let Some((cuda, _, _, _)) = eng_def.split_gpu_cuda_for_test() {
                assert!(
                    !cuda.needs_aux_for_pass_when_unloaded(32),
                    "harrier.geru 32t stays below m>=64 row_m128 threshold"
                );
                assert!(
                    cuda.needs_aux_for_pass_when_unloaded(64),
                    "harrier.geru has GpuTcI8Row on Q/K/V/O/Down so seq>=64 must preload Aux"
                );
                assert!(
                    cuda.needs_aux_for_pass_when_unloaded(512),
                    "harrier.geru 512t must preload Aux for row_m128"
                );
            }
        }

        let gguf_path = models_dir.join("harrier-oss-v1-0.6b-q8_0.gguf");
        if !gguf_path.exists() {
            return;
        }
        let mut eng_g128 = match crate::engine::GeruEngine::open(
            &gguf_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                fast_per_row: false,
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        if let Some((cuda, _, _, _)) = eng_g128.split_gpu_cuda_for_test() {
            assert!(
                !cuda.needs_aux_for_pass_when_unloaded(32),
                "pure Group128 32t must not require Aux preload"
            );
            let need_512 = (512u64) * (cuda.d_ffn as u64) * 4u64;
            assert_eq!(
                cuda.needs_aux_for_pass_when_unloaded(512),
                cuda.ctx.arch_profile.is_ampere_plus()
                    || need_512 > cuda.splitk_partial_buf.bytes,
                "pure Group128 512t must require Aux iff SM 8.0+ (d128 FA in Aux) or gate+up m64n64 scratch exceeds splitk_partial_buf"
            );
        }
        drop(eng_g128);

        let mut eng_row = match crate::engine::GeruEngine::open(
            &gguf_path,
            crate::engine::EngineConfig {
                device: crate::types::DevicePreference::Cuda,
                fast_per_row: true,
                ..Default::default()
            },
        ) {
            Ok(e) => e,
            Err(_) => return,
        };
        if let Some((cuda, _, _, _)) = eng_row.split_gpu_cuda_for_test() {
            assert!(
                !cuda.needs_aux_for_pass_when_unloaded(32),
                "fast_per_row 32t stays below m>=64 row_m128 threshold"
            );
            assert!(
                cuda.needs_aux_for_pass_when_unloaded(64),
                "fast_per_row seq>=64 must require Aux preload for row_m128"
            );
        }
    }

    #[test]
    fn cuda_device_supports_imma_classifies_turing_and_other_skus() {
        // Non-Tensor-Core Turing TU116/TU117 (SM 7.5) -> false
        for name in [
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1660 SUPER",
            "NVIDIA GeForce GTX 1660 Ti",
            "NVIDIA T600",
            "Quadro T1000",
            "NVIDIA GeForce MX450",
        ] {
            assert!(
                !cuda_device_supports_imma(7, 5, name),
                "expected IMMA unsupported for SM 7.5 GPU `{name}`"
            );
        }

        // Tensor-Core-equipped Turing TU102/TU104/TU106 (SM 7.5) -> true
        for name in [
            "NVIDIA GeForce RTX 2060 SUPER",
            "NVIDIA GeForce RTX 2070",
            "Tesla T4",
            "NVIDIA T4",
            "Quadro RTX 4000",
            "NVIDIA TITAN RTX",
        ] {
            assert!(
                cuda_device_supports_imma(7, 5, name),
                "expected IMMA supported for SM 7.5 GPU `{name}`"
            );
        }

        // Ampere / Ada / Blackwell -> true
        assert!(cuda_device_supports_imma(8, 6, "NVIDIA GeForce RTX 3060"));
        assert!(cuda_device_supports_imma(8, 9, "NVIDIA GeForce RTX 4090"));
        assert!(cuda_device_supports_imma(12, 0, "NVIDIA GeForce RTX 5090"));

        // Pre-Turing Pascal (SM 6.1) -> false
        assert!(!cuda_device_supports_imma(6, 1, "NVIDIA GeForce GTX 1080 Ti"));
    }
