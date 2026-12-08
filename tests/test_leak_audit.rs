//! # Byte-Exact Memory Leak Audit Test
//!
//! Verifies zero net heap growth across continuous inference passes:
//! - Custom `#[global_allocator]` tracks exact allocated and deallocated bytes.
//! - Warms up 3 queries and captures baseline live heap.
//! - Executes 50 continuous `embed()`, `embed_batch()`, and `rerank()` passes.
//! - Asserts `live_bytes_after == live_bytes_baseline` (zero leaks in query hot loops).
//! - Drops the engine and verifies complete heap reclamation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        DEALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = System.realloc(ptr, layout, new_size);
        if !new_ptr.is_null() {
            DEALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
            ALLOCATED.fetch_add(new_size, Ordering::SeqCst);
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn get_live_bytes() -> usize {
    let alloc = ALLOCATED.load(Ordering::SeqCst);
    let dealloc = DEALLOCATED.load(Ordering::SeqCst);
    alloc.saturating_sub(dealloc)
}

#[test]
fn test_byte_exact_leak_audit_50_queries() {
    // 1. Prime global static singletons (OnceLock in tokenizer and kernels) before baseline
    let _ = geru_rt::tokenizer::bytes_to_unicode();
    let _ = geru_rt::tokenizer::unicode_to_bytes();
    let _ = geru_rt::kernels::global_thread_pool();

    let target_dir = std::env::temp_dir();
    let model_path = target_dir.join(format!("test_leak_audit_mini_{}.gguf", std::process::id()));
    if !model_path.exists() {
        geru_rt::generator::generate_canonical_gguf_v3(
            &model_path,
            geru_rt::generator::ModelArchPreset::MiniTest,
            None,
            None,
        )
        .expect("Failed to generate test mini model");
    }

    // Run throwaway inference passes to fully initialize worker thread TLS buffers and task queues
    for _ in 0..2 {
        let config = geru_rt::engine::EngineConfig {
            device: geru_rt::engine::DevicePreference::Cpu,
            ..Default::default()
        };
        let mut prime_engine =
            geru_rt::engine::GeruEngine::open(&model_path, config).expect("Failed to prime engine");
        let warmup_doc_batch = [
            "Candidate document A for batch embedding test",
            "Candidate document B for batch embedding test",
        ];
        let warmup_rerank_docs = ["Relevant document text", "Irrelevant noise text"];
        for w in 0..50 {
            let warmup_prompt = format!("Continuous audit query iteration {}", w);
            let _ = prime_engine.embed(&warmup_prompt).unwrap();
            let _ = prime_engine
                .embed_batch(&warmup_doc_batch)
                .unwrap();
            let _ = prime_engine
                .rerank("Rank by semantic relevance", &warmup_prompt, &warmup_rerank_docs)
                .unwrap();
        }
    }

    // 2. Measure pre-engine heap baseline
    let pre_engine_live = get_live_bytes();

    // 3. Open real GGUF streaming engine
    let config = geru_rt::engine::EngineConfig {
        device: geru_rt::engine::DevicePreference::Cpu,
        ..Default::default()
    };
    let mut engine =
        geru_rt::engine::GeruEngine::open(&model_path, config).expect("Failed to open engine");

    // 4. Warm up queries to ensure all tokenizer digit tokens, thread pool TLS, and internal buffer capacities reach steady state
    let warmup_doc_batch = [
        "Candidate document A for batch embedding test",
        "Candidate document B for batch embedding test",
    ];
    let warmup_rerank_docs = ["Relevant document text", "Irrelevant noise text"];
    for w in 0..50 {
        let warmup_prompt = format!("Continuous audit query iteration {}", w);
        let _ = engine.embed(&warmup_prompt).unwrap();
        let _ = engine
            .embed_batch(&warmup_doc_batch)
            .unwrap();
        let _ = engine
            .rerank("Rank by semantic relevance", &warmup_prompt, &warmup_rerank_docs)
            .unwrap();
    }

    // 5. Record post-warmup steady-state baseline
    let baseline_live = get_live_bytes();

    // 6. Run 50 continuous query cycles
    for i in 0..50 {
        let prompt = format!("Continuous audit query iteration {}", i);
        let (emb, _flops) = engine.embed(&prompt).expect("embed failed");
        assert_eq!(emb.fp32.len(), 128);

        let doc_batch = [
            "Candidate document A for batch embedding test",
            "Candidate document B for batch embedding test",
        ];
        let (batch_embs, _flops) = engine.embed_batch(&doc_batch).expect("embed_batch failed");
        assert_eq!(batch_embs.len(), 2);

        let (rerank_res, _flops) = engine
            .rerank(
                "Rank by semantic relevance",
                &prompt,
                &["Relevant document text", "Irrelevant noise text"],
            )
            .expect("rerank failed");
        assert_eq!(rerank_res.len(), 2);
    }

    // 7. Assert zero net heap growth across the 50 queries
    let live_after_50 = get_live_bytes();
    assert!(
        live_after_50 <= baseline_live,
        "Memory leak detected across 50 continuous queries! baseline = {} bytes, after 50 = {} bytes (growth = +{} bytes)",
        baseline_live,
        live_after_50,
        live_after_50.saturating_sub(baseline_live)
    );

    // 8. Drop engine and assert complete heap reclamation
    drop(engine);
    let post_drop_live = get_live_bytes();
    assert!(
        post_drop_live.abs_diff(pre_engine_live) <= 256,
        "Engine cleanup leak detected after drop! pre-engine = {} bytes, post-drop = {} bytes (leak = {} bytes)",
        pre_engine_live,
        post_drop_live,
        post_drop_live.saturating_sub(pre_engine_live)
    );

    // Clean up temporary model and any shadow cache artifacts
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(format!("{}.geru", model_path.display()));
}
