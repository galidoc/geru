use geru_rt::cache::PinnedPrefixKvCache;
use geru_rt::scratchpad::EphemeralKvScratchpad;

#[test]
fn test_pinned_prefix_cache_lifecycle() {
    let prefix_text = "Instruct: Retrieve documents answering the question\nQuery:";
    let token_ids = vec![101, 2045, 1996, 321]; // 4 tokens
    let n_layers = 4;
    let n_kv_heads = 2;
    let head_dim = 16;

    let mut cache = PinnedPrefixKvCache::new(
        prefix_text,
        &token_ids,
        n_layers,
        n_kv_heads,
        head_dim,
    );

    assert_eq!(cache.prefix_len, 4);
    assert_eq!(cache.n_layers, 4);
    assert_eq!(cache.n_kv_heads, 2);
    assert_eq!(cache.head_dim, 16);

    let layer_elements = cache.prefix_len * n_kv_heads * head_dim; // 4 * 2 * 16 = 128 floats

    // Populate layer 0 and layer 1 with test patterns
    let k0: Vec<f32> = (0..layer_elements).map(|i| i as f32 + 1.0).collect();
    let v0: Vec<f32> = (0..layer_elements).map(|i| (i as f32 + 1.0) * 10.0).collect();
    cache.store_layer_kv(0, &k0, &v0).unwrap();

    let k1: Vec<f32> = (0..layer_elements).map(|i| (i as f32) * 2.0).collect();
    let v1: Vec<f32> = (0..layer_elements).map(|i| (i as f32) * 20.0).collect();
    cache.store_layer_kv(1, &k1, &v1).unwrap();

    // Verify ram_bytes() computation
    let bytes = cache.ram_bytes();
    assert!(bytes > layer_elements * 4 * 2 * n_layers);
    println!("Cache RAM footprint for 4 layers: {} bytes ({:.2} KB)", bytes, bytes as f64 / 1024.0);

    // 2. Inject into scratchpad
    let max_seq_len = 16;
    let d_model = 64;
    let d_ffn = 256;
    let n_heads = 4;
    let mut scratchpad = EphemeralKvScratchpad::new(
        max_seq_len,
        d_model,
        d_ffn,
        n_heads,
        n_kv_heads,
        head_dim,
    );

    // Inject layer 0
    cache.inject_into_scratchpad(0, &mut scratchpad).unwrap();

    // Verify token 0, kv head 0
    let k_t0_kv0 = scratchpad.k_slice(0, 0);
    assert_eq!(k_t0_kv0[0], 1.0);
    assert_eq!(k_t0_kv0[15], 16.0);

    let v_t0_kv0 = scratchpad.v_slice(0, 0);
    assert_eq!(v_t0_kv0[0], 10.0);
    assert_eq!(v_t0_kv0[15], 160.0);

    // Verify token 3, kv head 1
    // offset in layer_elements = (3 * 2 + 1) * 16 = 7 * 16 = 112
    let k_t3_kv1 = scratchpad.k_slice(3, 1);
    assert_eq!(k_t3_kv1[0], 113.0);
    let v_t3_kv1 = scratchpad.v_slice(3, 1);
    assert_eq!(v_t3_kv1[0], 1130.0);

    // 3. Serialization and Deserialization round-trip
    let serialized = cache.save_to_bytes();
    assert!(serialized.len() > 100);

    let loaded = PinnedPrefixKvCache::load_from_bytes(&serialized).unwrap();
    assert_eq!(cache, loaded);
}

#[test]
fn test_pinned_prefix_cache_rejects_truncated_kv_and_non_finite_floats() {
    let mut cache = PinnedPrefixKvCache::new("hello world", &[1, 2, 3, 4], 1, 1, 4);
    cache.store_layer_kv(0, &vec![1.0; 16], &vec![2.0; 16]).unwrap();
    let valid = cache.save_to_bytes();

    // 1. Truncate inside KV payload while total_kv_bytes <= valid.len()
    let truncated = &valid[..valid.len() - 4];
    assert!(PinnedPrefixKvCache::load_from_bytes(truncated).is_err());

    // 2. Non-finite float (NaN) injected in KV payload
    let mut bad_nan = valid.clone();
    let n = bad_nan.len();
    bad_nan[n - 4..n].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(PinnedPrefixKvCache::load_from_bytes(&bad_nan).is_err());
}
