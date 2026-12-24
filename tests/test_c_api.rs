//! # Integration Tests for C-ABI Foreign Function Interface (FFI)
//!
//! Validates:
//! 1. `geru_version` returns valid null-terminated UTF-8 string matching `CARGO_PKG_VERSION`.
//! 2. `geru_error_message` returns valid human-readable diagnostic messages.
//! 3. `geru_compute_rerank_score` calculates calibrated probabilities across FFI.
//! 4. `geru_cosine_similarity` calculates SIMD dot products and handles null pointers gracefully.
//! 5. `geru_hamming_similarity` calculates normalized similarity and handles null pointers gracefully.
//! 6. `geru_engine_open` and `geru_engine_free` lifecycle safety.

use std::ffi::{c_void, CStr, CString};
use std::ptr;

use geru_rt::c_api::{
    geru_compute_rerank_score, geru_cosine_similarity, geru_dot_similarity_int8,
    geru_engine_active_backend, geru_engine_embed, geru_engine_free,
    geru_engine_get_gpu_memory_stats, geru_engine_open, geru_engine_rerank, geru_error_message,
    geru_hamming_distance, geru_hamming_similarity, geru_last_error_message,
    geru_open_options_default, geru_version, GeruGpuMemoryStats, GeruOpenOptions, GERU_DEVICE_CPU,
    GERU_DEVICE_GPU, GERU_ERR_ENGINE_ERROR, GERU_ERR_INVALID_INPUT, GERU_ERR_NULL_PTR,
    GERU_SUCCESS,
};
use geru_rt::embedding::MultiResEmbedding;

#[test]
fn test_c_api_version_and_diagnostics() {
    let ver_ptr = geru_version();
    assert!(!ver_ptr.is_null());

    let c_str = unsafe { CStr::from_ptr(ver_ptr) };
    let ver_str = c_str.to_str().expect("Valid UTF-8 version");
    assert_eq!(ver_str, env!("CARGO_PKG_VERSION"));
    assert_eq!(ver_str.split('-').next().unwrap_or("").split('.').count(), 3);

    // Test error messages
    let msg_success = unsafe { CStr::from_ptr(geru_error_message(GERU_SUCCESS)) };
    assert_eq!(msg_success.to_str().unwrap(), "Success");

    let msg_null = unsafe { CStr::from_ptr(geru_error_message(GERU_ERR_NULL_PTR)) };
    assert_eq!(msg_null.to_str().unwrap(), "Null pointer argument");
}

#[test]
fn test_c_api_compute_rerank_score() {
    // Equal logits
    assert_eq!(geru_compute_rerank_score(5.0, 5.0), 0.5);

    // Large yes logit -> 1.0
    assert_eq!(geru_compute_rerank_score(250.0, -250.0), 1.0);

    // Large no logit -> 0.0
    assert_eq!(geru_compute_rerank_score(-250.0, 250.0), 0.0);

    // Realistic logits
    let score = geru_compute_rerank_score(2.1, 0.4);
    assert!(score > 0.8 && score < 0.9);
}

#[test]
fn test_c_api_cosine_similarity() {
    let dim = 128;
    let raw_a: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.1).sin()).collect();
    let raw_b: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.1).cos()).collect();

    let emb_a = MultiResEmbedding::from_raw_hidden(&raw_a, dim);
    let emb_b = MultiResEmbedding::from_raw_hidden(&raw_b, dim);

    // Call across C-ABI
    let sim_c = geru_cosine_similarity(emb_a.fp32.as_ptr(), emb_b.fp32.as_ptr(), dim);
    let sim_rust = emb_a.cosine_similarity(&emb_b);

    assert!(
        (sim_c - sim_rust).abs() < 1e-6,
        "C-ABI cosine similarity mismatch: C={}, Rust={}",
        sim_c,
        sim_rust
    );

    // Self similarity across C-ABI
    let self_sim = geru_cosine_similarity(emb_a.fp32.as_ptr(), emb_a.fp32.as_ptr(), dim);
    assert!((self_sim - 1.0).abs() < 1e-6);

    // Null pointer and edge cases: MUST NOT PANIC
    assert_eq!(geru_cosine_similarity(ptr::null(), emb_b.fp32.as_ptr(), dim), 0.0);
    assert_eq!(geru_cosine_similarity(emb_a.fp32.as_ptr(), ptr::null(), dim), 0.0);
    assert_eq!(geru_cosine_similarity(ptr::null(), ptr::null(), dim), 0.0);
    assert_eq!(geru_cosine_similarity(emb_a.fp32.as_ptr(), emb_b.fp32.as_ptr(), 0), 0.0);
}

#[test]
fn test_c_api_hamming_similarity_and_distance() {
    let dim = 256;
    let raw_a: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.25).sin()).collect();
    let raw_b: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.25).cos()).collect();

    let emb_a = MultiResEmbedding::from_raw_hidden(&raw_a, dim);
    let emb_b = MultiResEmbedding::from_raw_hidden(&raw_b, dim);

    // Hamming similarity across C-ABI
    let sim_c = geru_hamming_similarity(emb_a.binary_u64.as_ptr(), emb_b.binary_u64.as_ptr(), dim);
    let sim_rust = emb_a.hamming_similarity(&emb_b);

    assert!(
        (sim_c - sim_rust).abs() < 1e-6,
        "C-ABI Hamming similarity mismatch: C={}, Rust={}",
        sim_c,
        sim_rust
    );

    // Hamming distance across C-ABI
    let dist_c = geru_hamming_distance(emb_a.binary_u64.as_ptr(), emb_b.binary_u64.as_ptr(), dim);
    let dist_rust = emb_a.hamming_distance(&emb_b);
    assert_eq!(dist_c, dist_rust);

    // Self similarity
    assert_eq!(
        geru_hamming_similarity(emb_a.binary_u64.as_ptr(), emb_a.binary_u64.as_ptr(), dim),
        1.0
    );
    assert_eq!(
        geru_hamming_distance(emb_a.binary_u64.as_ptr(), emb_a.binary_u64.as_ptr(), dim),
        0
    );

    // Null pointer and edge cases: MUST NOT PANIC
    assert_eq!(geru_hamming_similarity(ptr::null(), emb_b.binary_u64.as_ptr(), dim), 0.0);
    assert_eq!(geru_hamming_similarity(emb_a.binary_u64.as_ptr(), ptr::null(), dim), 0.0);
    assert_eq!(geru_hamming_similarity(ptr::null(), ptr::null(), dim), 0.0);
    assert_eq!(geru_hamming_similarity(emb_a.binary_u64.as_ptr(), emb_b.binary_u64.as_ptr(), 0), 0.0);
}

#[test]
fn test_c_api_dot_similarity_int8() {
    let dim = 128;
    let raw_a: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.13).sin()).collect();
    let raw_b: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.17).cos()).collect();

    let emb_a = MultiResEmbedding::from_raw_hidden(&raw_a, dim);
    let emb_b = MultiResEmbedding::from_raw_hidden(&raw_b, dim);

    let sim_c = geru_dot_similarity_int8(
        emb_a.int8.as_ptr(),
        emb_a.int8_scale,
        emb_b.int8.as_ptr(),
        emb_b.int8_scale,
        dim,
    );
    let sim_rust = emb_a.int8_similarity(&emb_b);

    assert!(
        (sim_c - sim_rust).abs() < 1e-6,
        "C-ABI INT8 similarity mismatch: C={}, Rust={}",
        sim_c,
        sim_rust
    );

    // Null pointer safety
    assert_eq!(
        geru_dot_similarity_int8(ptr::null(), 1.0, emb_b.int8.as_ptr(), 1.0, dim),
        0.0
    );
}

#[test]
fn test_c_api_engine_lifecycle() {
    // 1. Null pointer tests
    let mut handle: *mut c_void = ptr::null_mut();
    let err_null_path = geru_engine_open(ptr::null(), ptr::null(), &mut handle);
    assert_eq!(err_null_path, GERU_ERR_NULL_PTR);

    let fake_path = CString::new("non_existent_model.gguf").unwrap();
    let err_null_out = geru_engine_open(fake_path.as_ptr(), ptr::null(), ptr::null_mut());
    assert_eq!(err_null_out, GERU_ERR_NULL_PTR);

    // Non-existent file must fail gracefully
    let err_open = geru_engine_open(fake_path.as_ptr(), ptr::null(), &mut handle);
    assert_eq!(err_open, GERU_ERR_ENGINE_ERROR);
    let last_err_main = unsafe { CStr::from_ptr(geru_last_error_message()) }
        .to_str()
        .unwrap()
        .to_string();
    assert!(!last_err_main.is_empty(), "expected non-empty thread-local error message");

    // Verify thread-local isolation: another thread starts with empty error and cannot race/clobber main thread's pointer
    let main_ptr_before = geru_last_error_message();
    std::thread::spawn(|| {
        let other_init = unsafe { CStr::from_ptr(geru_last_error_message()) }.to_str().unwrap();
        assert_eq!(other_init, "");
        let mut h2: *mut c_void = ptr::null_mut();
        assert_eq!(geru_engine_open(ptr::null(), ptr::null(), &mut h2), GERU_ERR_NULL_PTR);
        let other_err = unsafe { CStr::from_ptr(geru_last_error_message()) }.to_str().unwrap();
        assert!(other_err.contains("null pointer"));
    })
    .join()
    .unwrap();
    assert_eq!(geru_last_error_message(), main_ptr_before);
    let last_err_after = unsafe { CStr::from_ptr(main_ptr_before) }.to_str().unwrap();
    assert_eq!(last_err_after, last_err_main);

    // 2. Generate canonical real model in temp_dir with vocab covering DEFAULT_YES_ID (9454) for rerank.
    let model_path = std::env::temp_dir().join(format!("test_c_api_mini_{}.gguf", std::process::id()));
    let _ = std::fs::remove_file(&model_path);
    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::MiniTest,
        None,
        Some(10000),
    )
    .expect("Failed to generate test mini model");

    let model_path_c = CString::new(model_path.to_str().unwrap()).unwrap();

    // 3. Open real model via C-ABI
    let mut open_opts = geru_open_options_default();
    open_opts.max_ram_mb = 512;
    open_opts.num_threads = 2;
    let res = geru_engine_open(model_path_c.as_ptr(), &open_opts, &mut handle);
    assert_eq!(res, GERU_SUCCESS, "geru_engine_open failed");
    assert!(!handle.is_null());

    // 4. Run geru_engine_embed via C-ABI
    let prompt_c = CString::new("Testing GERU C-ABI embedding inference").unwrap();
    let mut out_fp32 = vec![0.0f32; 128];
    let mut written_len = 0usize;

    // Test null checks in embed
    assert_eq!(
        geru_engine_embed(ptr::null_mut(), prompt_c.as_ptr(), 64, out_fp32.as_mut_ptr(), 128, &mut written_len),
        GERU_ERR_NULL_PTR
    );
    assert_eq!(
        geru_engine_embed(handle, ptr::null(), 64, out_fp32.as_mut_ptr(), 128, &mut written_len),
        GERU_ERR_NULL_PTR
    );
    assert_eq!(
        geru_engine_embed(handle, prompt_c.as_ptr(), 64, ptr::null_mut(), 128, &mut written_len),
        GERU_ERR_NULL_PTR
    );

    // Valid embed with MRL truncation to 64
    let embed_res = geru_engine_embed(
        handle,
        prompt_c.as_ptr(),
        64,
        out_fp32.as_mut_ptr(),
        out_fp32.len(),
        &mut written_len,
    );
    assert_eq!(embed_res, GERU_SUCCESS, "geru_engine_embed failed");
    assert_eq!(written_len, 64);

    // Verify L2 normalized output
    let norm: f32 = out_fp32[..written_len].iter().map(|&x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-5,
        "Embedding L2 norm should be 1.00000, got {}",
        norm
    );

    // 5. Run geru_engine_rerank via C-ABI
    let instruct_c = CString::new("Determine if doc answers query").unwrap();
    let query_c = CString::new("What is GERU?").unwrap();
    let doc_c = CString::new("GERU is a streaming sub-1GB runtime.").unwrap();
    let mut score = 0.0f32;

    let rerank_res = geru_engine_rerank(
        handle,
        instruct_c.as_ptr(),
        query_c.as_ptr(),
        doc_c.as_ptr(),
        &mut score,
    );
    assert_eq!(rerank_res, GERU_SUCCESS, "geru_engine_rerank failed");
    assert!(
        (0.0..=1.0).contains(&score),
        "Score must be in [0, 1], got {}",
        score
    );

    // 6. Free handle via C-ABI
    geru_engine_free(handle);

    // Double free or null free must be safe
    geru_engine_free(ptr::null_mut());

    // Clean up temporary model and any shadow cache artifacts
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(format!("{}.geru", model_path.display()));
}

#[test]
fn test_c_api_open_options_and_gpu_residency() {
    let target_dir = std::env::temp_dir();
    let model_path = target_dir.join("test_c_api_options_mini.gguf");
    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::MiniTest,
        Some(4),
        Some(256),
    )
    .expect("Failed to generate options test model");

    let model_path_c = CString::new(model_path.to_str().unwrap()).unwrap();
    let mut handle: *mut c_void = ptr::null_mut();

    // 1. Validate invalid struct_size & device_preference rejection
    let mut bad_opts = geru_open_options_default();
    bad_opts.struct_size = 4;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &bad_opts, &mut handle),
        GERU_ERR_INVALID_INPUT
    );

    let mut bad_dev = geru_open_options_default();
    bad_dev.device_preference = 99;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &bad_dev, &mut handle),
        GERU_ERR_INVALID_INPUT
    );

    // 2. Reject impossible tiny CPU max_ram_mb=1 and CPU + max_vram_mb>0 with GERU_ERR_INVALID_INPUT
    let mut impossible_cpu_ram = geru_open_options_default();
    impossible_cpu_ram.device_preference = GERU_DEVICE_CPU;
    impossible_cpu_ram.max_ram_mb = 1;
    impossible_cpu_ram.num_threads = 2;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &impossible_cpu_ram, &mut handle),
        GERU_ERR_INVALID_INPUT,
        "impossible max_ram_mb=1 on CPU must map InvalidConfig to GERU_ERR_INVALID_INPUT"
    );
    assert!(handle.is_null());

    let mut cpu_with_vram = geru_open_options_default();
    cpu_with_vram.device_preference = GERU_DEVICE_CPU;
    cpu_with_vram.max_vram_mb = 128;
    cpu_with_vram.num_threads = 2;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &cpu_with_vram, &mut handle),
        GERU_ERR_INVALID_INPUT,
        "GERU_DEVICE_CPU combined with max_vram_mb>0 must return GERU_ERR_INVALID_INPUT"
    );
    assert!(handle.is_null());

    // 3. Open explicit CPU via options & inspect backend + GPU stats refusal
    let mut cpu_opts = geru_open_options_default();
    cpu_opts.device_preference = GERU_DEVICE_CPU;
    cpu_opts.max_ram_mb = 256;
    cpu_opts.num_threads = 2;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &cpu_opts, &mut handle),
        GERU_SUCCESS
    );
    let backend_ptr = geru_engine_active_backend(handle);
    assert!(!backend_ptr.is_null());
    assert_eq!(unsafe { CStr::from_ptr(backend_ptr) }.to_str().unwrap(), "CPU");

    let mut gpu_stats = GeruGpuMemoryStats::default();
    assert_eq!(
        geru_engine_get_gpu_memory_stats(handle, &mut gpu_stats),
        GERU_ERR_INVALID_INPUT
    );
    geru_engine_free(handle);

    // 4. Open GPU via options with max_vram_mb + max_ram_mb + allow_shared_vram if GPU exists on host
    handle = ptr::null_mut();
    let mut gpu_opts = geru_open_options_default();
    gpu_opts.device_preference = GERU_DEVICE_GPU;
    gpu_opts.max_vram_mb = 512;
    gpu_opts.max_ram_mb = 128;
    gpu_opts.allow_shared_vram = 1;
    gpu_opts.num_threads = 2;
    let gpu_available =
        geru_engine_open(model_path_c.as_ptr(), &gpu_opts, &mut handle) == GERU_SUCCESS;
    if gpu_available {
        let gpu_backend = unsafe { CStr::from_ptr(geru_engine_active_backend(handle)) }
            .to_str()
            .unwrap();
        assert!(gpu_backend == "Vulkan" || gpu_backend == "CUDA");
        assert_eq!(
            geru_engine_get_gpu_memory_stats(handle, &mut gpu_stats),
            GERU_SUCCESS
        );
        assert_eq!(
            gpu_stats.pinned_layer_count
                + gpu_stats.pinned_ram_layer_count
                + gpu_stats.nvme_stream_layer_count,
            4
        );
        geru_engine_free(handle);
    }

    // 5. Reject impossible max_vram_mb = 1 cleanly (GERU_ERR_INVALID_INPUT when GPU is available),
    //    then verify default GeruOpenOptions (max_ram_mb == 0 / auto) keeps Tier-2 Pinned Host RAM
    //    enabled under a feasible tight VRAM cap.
    handle = ptr::null_mut();
    let mut default_gpu_opts = geru_open_options_default();
    default_gpu_opts.device_preference = GERU_DEVICE_GPU;
    default_gpu_opts.max_vram_mb = 1;
    default_gpu_opts.num_threads = 2;
    let tiny_vram_res =
        geru_engine_open(model_path_c.as_ptr(), &default_gpu_opts, &mut handle);
    if gpu_available {
        assert_eq!(
            tiny_vram_res, GERU_ERR_INVALID_INPUT,
            "impossible max_vram_mb=1 must return GERU_ERR_INVALID_INPUT via C API"
        );
    } else {
        assert_ne!(
            tiny_vram_res, GERU_SUCCESS,
            "impossible max_vram_mb=1 must be rejected via C API"
        );
    }

    let harrier_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if harrier_path.exists() {
        let harrier_c = CString::new(harrier_path.to_str().unwrap()).unwrap();
        default_gpu_opts.max_vram_mb = 384;
        if geru_engine_open(harrier_c.as_ptr(), &default_gpu_opts, &mut handle) == GERU_SUCCESS {
            assert_eq!(
                geru_engine_get_gpu_memory_stats(handle, &mut gpu_stats),
                GERU_SUCCESS
            );
            assert_eq!(
                gpu_stats.pinned_layer_count
                    + gpu_stats.pinned_ram_layer_count
                    + gpu_stats.nvme_stream_layer_count,
                28
            );
            assert!(
                gpu_stats.pinned_ram_layer_count > 0,
                "default max_ram_mb==0 (auto) must not disable Tier-2 pinned RAM: {:?}",
                gpu_stats
            );
            geru_engine_free(handle);
        }
    } else {
        for tight_mb in [128u64, 160, 192, 224, 256, 320, 384] {
            default_gpu_opts.max_vram_mb = tight_mb;
            if geru_engine_open(model_path_c.as_ptr(), &default_gpu_opts, &mut handle) == GERU_SUCCESS {
                assert_eq!(
                    geru_engine_get_gpu_memory_stats(handle, &mut gpu_stats),
                    GERU_SUCCESS
                );
                assert_eq!(
                    gpu_stats.pinned_layer_count
                        + gpu_stats.pinned_ram_layer_count
                        + gpu_stats.nvme_stream_layer_count,
                    4
                );
                if gpu_stats.pinned_ram_layer_count > 0 {
                    geru_engine_free(handle);
                    break;
                }
                geru_engine_free(handle);
                handle = ptr::null_mut();
            }
        }
    }

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(format!("{}.geru", model_path.display()));
}

#[test]
fn test_c_api_open_options_fast_per_row_and_smooth_wdown_abi() {
    let defaults = geru_open_options_default();
    assert_eq!(defaults.struct_size, std::mem::size_of::<GeruOpenOptions>());
    assert_eq!(defaults.max_ram_mb, 0);
    assert_eq!(defaults.max_vram_mb, 0);
    assert_eq!(defaults.allow_shared_vram, 0);
    assert_eq!(defaults.fast_per_row, 0);
    assert_eq!(defaults.fast_per_row_smooth_wdown, 0);

    let model_path = std::env::temp_dir().join(format!(
        "test_c_api_fast_row_flags_{}.gguf",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&model_path);
    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::MiniTest,
        Some(2),
        Some(256),
    )
    .expect("generate MiniTest GGUF");
    let model_path_c = CString::new(model_path.to_str().unwrap()).unwrap();
    let prompt_c = CString::new("C API ABI and smooth_wdown flag check").unwrap();

    // Invalid struct_size must be rejected loudly.
    let mut bad_opts = defaults;
    bad_opts.struct_size = 4;
    let mut handle: *mut c_void = ptr::null_mut();
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &bad_opts, &mut handle),
        GERU_ERR_INVALID_INPUT
    );
    assert!(handle.is_null());

    // Clean GeruOpenOptions on CPU with auto memory budgets (max_ram_mb=0, max_vram_mb=0) must open and embed.
    let mut cpu_opts = defaults;
    cpu_opts.device_preference = GERU_DEVICE_CPU;
    cpu_opts.num_threads = 2;
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &cpu_opts, &mut handle),
        GERU_SUCCESS
    );
    let mut out_fp32 = vec![0.0f32; 128];
    let mut written_len = 0usize;
    assert_eq!(
        geru_engine_embed(
            handle,
            prompt_c.as_ptr(),
            0,
            out_fp32.as_mut_ptr(),
            out_fp32.len(),
            &mut written_len,
        ),
        GERU_SUCCESS
    );
    assert_eq!(written_len, 128);
    geru_engine_free(handle);

    // fast_per_row=1 (fast_per_row_smooth_wdown=0) and fast_per_row_smooth_wdown=1
    for &(fpr, smooth_wdown) in &[
        (1i32, 0i32),
        (0i32, 1i32),
        (1i32, 1i32),
    ] {
        handle = ptr::null_mut();
        let mut opts = defaults;
        opts.device_preference = GERU_DEVICE_GPU;
        opts.num_threads = 2;
        opts.fast_per_row = fpr;
        opts.fast_per_row_smooth_wdown = smooth_wdown;
        if geru_engine_open(model_path_c.as_ptr(), &opts, &mut handle) == GERU_SUCCESS
        {
            let mut vec_out = vec![0.0f32; 128];
            let mut wlen = 0usize;
            assert_eq!(
                geru_engine_embed(
                    handle,
                    prompt_c.as_ptr(),
                    0,
                    vec_out.as_mut_ptr(),
                    vec_out.len(),
                    &mut wlen,
                ),
                GERU_SUCCESS
            );
            assert_eq!(wlen, 128);
            let norm: f32 = vec_out.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
            geru_engine_free(handle);
        }
    }

    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_c_api_int8_dot_no_i32_overflow() {
    // 200_000 elements * (127 * 127) = 3.2258e9 > i32::MAX; must accumulate in i64 without wraparound.
    let len = 200_000usize;
    let a = vec![127i8; len];
    let b = vec![127i8; len];
    let scale = 1e-4f32;
    let sim = geru_dot_similarity_int8(a.as_ptr(), scale, b.as_ptr(), scale, len);
    let expected = (len as f64) * 127.0 * 127.0 * (scale as f64) * (scale as f64);
    assert!(sim.is_finite() && sim > 0.0, "must not wrap negative: got {sim}");
    assert!(
        ((sim as f64) - expected).abs() < 1e-3,
        "got {sim}, expected {expected}"
    );
}

#[test]
fn test_c_api_mrl_bounds_and_engine_parity() {
    let model_path = std::env::temp_dir().join(format!(
        "test_c_api_mrl_bounds_{}.gguf",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&model_path);
    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::MiniTest,
        Some(1),
        Some(128),
    )
    .expect("generate MiniTest GGUF");
    let model_path_c = CString::new(model_path.to_str().unwrap()).unwrap();
    let prompt = "C API MRL bounds and parity";
    let prompt_c = CString::new(prompt).unwrap();

    let mut opts = geru_open_options_default();
    opts.device_preference = GERU_DEVICE_CPU;
    opts.num_threads = 1;
    let mut handle: *mut c_void = ptr::null_mut();
    assert_eq!(
        geru_engine_open(model_path_c.as_ptr(), &opts, &mut handle),
        GERU_SUCCESS
    );
    assert!(!handle.is_null());

    // Out-of-bounds MRL dim (> d_model=128) must fail and populate geru_last_error_message()
    let mut out_fp32 = vec![0.0f32; 256];
    let mut written_len = 0usize;
    let err_rc = geru_engine_embed(
        handle,
        prompt_c.as_ptr(),
        129,
        out_fp32.as_mut_ptr(),
        out_fp32.len(),
        &mut written_len,
    );
    assert_ne!(err_rc, GERU_SUCCESS);
    assert_eq!(err_rc, GERU_ERR_INVALID_INPUT);
    let err_ptr = geru_last_error_message();
    assert!(!err_ptr.is_null());
    // SAFETY: geru_last_error_message returns a valid NUL-terminated TLS CString pointer.
    let err_msg = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
    assert!(
        err_msg.contains("129") && err_msg.contains("128"),
        "unexpected geru_last_error_message: {err_msg}"
    );

    // Valid MRL dims (32, 64) and 0 (full 128) must match GeruEngine CPU output
    let mut rust_eng = geru_rt::engine::GeruEngine::open(
        &model_path,
        geru_rt::engine::EngineConfig {
            num_threads: 1,
            device: geru_rt::engine::DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open GeruEngine CPU");

    for &(c_mrl, rust_mrl, expected_len) in &[
        (32usize, Some(32usize), 32usize),
        (64usize, Some(64usize), 64usize),
        (0usize, None, 128usize),
    ] {
        written_len = 0;
        let rc = geru_engine_embed(
            handle,
            prompt_c.as_ptr(),
            c_mrl,
            out_fp32.as_mut_ptr(),
            out_fp32.len(),
            &mut written_len,
        );
        assert_eq!(rc, GERU_SUCCESS, "geru_engine_embed failed for c_mrl={c_mrl}");
        assert_eq!(written_len, expected_len);

        rust_eng.config.mrl_dim = rust_mrl;
        let (rust_emb, _) = rust_eng.embed(prompt).expect("rust embed");
        assert_eq!(rust_emb.fp32.len(), expected_len);
        let max_diff = out_fp32[..written_len]
            .iter()
            .zip(rust_emb.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "c_mrl={c_mrl} max_diff={max_diff}");
    }

    geru_engine_free(handle);
    let _ = std::fs::remove_file(&model_path);
}
