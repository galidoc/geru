use geru_rt::types::{GgmlType, TensorDesc};
use geru_rt::error::GeruError;

#[test]
fn test_all_ggml_types_byte_sizing() {
    let types = [
        (GgmlType::F32, 1, 4),
        (GgmlType::F16, 1, 2),
        (GgmlType::BF16, 1, 2),
        (GgmlType::I8, 1, 1),
        (GgmlType::I16, 1, 2),
        (GgmlType::I32, 1, 4),
        (GgmlType::Q4_0, 32, 18),
        (GgmlType::Q4_1, 32, 20),
        (GgmlType::Q8_0, 32, 34),
        (GgmlType::Q4_K, 256, 144),
        (GgmlType::Q6_K, 256, 210),
    ];

    for (t, exp_elems, exp_bytes) in types {
        assert_eq!(t.block_elements(), exp_elems, "Mismatch for {:?}", t);
        assert_eq!(t.block_bytes(), exp_bytes, "Mismatch for {:?}", t);

        // Test 0 elements -> 0 bytes
        assert_eq!(t.byte_size_for_elements(0), 0);

        // Test exact 1 block
        assert_eq!(t.byte_size_for_elements(exp_elems), exp_bytes);

        // Test 10 blocks
        assert_eq!(t.byte_size_for_elements(exp_elems * 10), exp_bytes * 10);

        // Test partial block padding
        if exp_elems > 1 {
            assert_eq!(t.byte_size_for_elements(1), exp_bytes);
            assert_eq!(t.byte_size_for_elements(exp_elems + 1), exp_bytes * 2);
        }
    }
}

#[test]
fn test_qwen_tensor_shapes() {
    // Qwen3-4B F16 gate weight: [2560, 9728]
    let desc = TensorDesc {
        name: "blk.0.ffn_gate.weight".to_string(),
        dims: vec![2560, 9728],
        n_dims: 2,
        ggml_type: GgmlType::F16,
        rel_offset: 0,
        abs_file_offset: 32,
        byte_len: 2560 * 9728 * 2,
    };
    assert_eq!(desc.cols(), 2560);
    assert_eq!(desc.rows(), 9728);
    assert_eq!(desc.num_elements(), 24_903_680);
    assert_eq!(desc.byte_len, 49_807_360);

    // Qwen3-4B Q4_K gate weight: [2560, 9728]
    let q4k_bytes = GgmlType::Q4_K.byte_size_for_elements(2560 * 9728);
    // (24903680 / 256) * 144 = 97280 * 144 = 14,008,320 bytes (~14 MB vs 49.8 MB)
    assert_eq!(q4k_bytes, 97280 * 144);
}

#[test]
fn test_error_display_and_source() {
    let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
    let err: GeruError = io_err.into();
    assert!(format!("{}", err).contains("file not found"));

    let parse_err = GeruError::GgufParseError("invalid magic".to_string());
    assert!(format!("{}", parse_err).contains("invalid magic"));

    let type_err = GeruError::UnsupportedType(42);
    assert!(format!("{}", type_err).contains("42"));
}

#[test]
fn test_gpu_device_selector_non_ascii_utf8_no_panic() {
    use geru_rt::types::GpuDeviceSelector;

    for raw in ["🦀gpu-1234", "€€€€", "üabc-def0", "GPU-🦀"] {
        assert!(
            GpuDeviceSelector::parse(raw).is_err(),
            "non-ASCII selector '{raw}' must return Err without panicking"
        );
    }
}
