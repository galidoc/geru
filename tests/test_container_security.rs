// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Untrusted-input security & multimodal specification tests for the
//! `.geru` v0.1 container format (`crates/geru-format`).

use geru_rt::format::{
    crc32c_slices, reseal_container_metadata, serialize_toc, AudioModalitySpec,
    GeneralMetadataSpec, GeruContainerView, GeruContainerWriter, GeruFooter, GeruFormatError,
    GeruHeader, GeruKvValue, GeruTensorEntry, ModalityDomain, StorageEncoding, TensorRole,
    TextModalitySpec, TokenizerMetadataSpec, VisionModalitySpec, FLAG_AUDIO_ENCODER,
    FLAG_LAYER_GROUPED_4K, FLAG_MRL_SUPPORTED, FLAG_MULTIMODAL_PROJECTOR, FLAG_TEXT_BACKBONE,
    FLAG_VISION_ENCODER, FOOTER_MAGIC, FOOTER_SIZE, FORMAT_VERSION_MAJOR, FORMAT_VERSION_MINOR,
    HEADER_MAGIC, HEADER_SIZE, MODALITY_AUDIO, MODALITY_FUSION, MODALITY_IMAGE, MODALITY_TEXT,
    MODALITY_VIDEO,
};
use std::path::{Path, PathBuf};

fn temp_test_path(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("geru_sec_{}_{}_{}", std::process::id(), tag, n))
}

/// Builds a clean valid `.geru` v0.1 container in memory for mutation testing.
fn build_minimal_valid_container() -> Vec<u8> {
    let mut w = GeruContainerWriter::new();
    w.set_flags(FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K)
        .set_modality_mask(MODALITY_TEXT);
    w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    w.insert_kv("text.hidden_size", GeruKvValue::U32(64)).unwrap();

    // Global embedding [64, 8] F16 = 1024 B
    w.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::F16,
        &[64, 8],
        vec![0u8; 64 * 8 * 2],
    )
    .unwrap();

    // Layer 0 Rowq8 [64, 4]: panel = 4 * 2 * 32 = 256 B, scales = 4 * 4 = 16 B -> 272 B
    let mut rq_payload = vec![0x80u8; 256];
    for _ in 0..4 {
        rq_payload.extend_from_slice(&0.015625f32.to_le_bytes());
    }
    w.add_tensor(
        "blk.0.attn_q.weight",
        ModalityDomain::TextBackbone,
        TensorRole::AttnQ,
        0,
        StorageEncoding::Rowq8TetradU8F32,
        &[64, 4],
        rq_payload.clone(),
    )
    .unwrap();
    w.add_tensor(
        "blk.0.attn_k.weight",
        ModalityDomain::TextBackbone,
        TensorRole::AttnK,
        0,
        StorageEncoding::Rowq8TetradU8F32,
        &[64, 4],
        rq_payload,
    )
    .unwrap();

    w.build_bytes().expect("valid .geru v0.1 container")
}

#[test]
fn test_01_dos_unfunded_kv_and_toc_counts_rejected_before_alloc() {
    // 1a. Inflated kv_count (u32::MAX) resealed -> DosLimitExceeded
    let mut bad_kv = build_minimal_valid_container();
    bad_kv[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    reseal_container_metadata(&mut bad_kv).unwrap();
    let err = GeruContainerView::parse_and_validate(&bad_kv).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::DosLimitExceeded { .. }),
        "expected DosLimitExceeded for u32::MAX kv_count, got {:?}",
        err
    );

    // 1b. Unfunded kv_count within MAX_KV_COUNT (e.g. 2000 entries in ~60 B KV section)
    let mut unfunded_kv = build_minimal_valid_container();
    unfunded_kv[28..32].copy_from_slice(&2000u32.to_le_bytes());
    reseal_container_metadata(&mut unfunded_kv).unwrap();
    let err = GeruContainerView::parse_and_validate(&unfunded_kv).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::DosLimitExceeded { .. }),
        "expected DosLimitExceeded for unfunded kv_count, got {:?}",
        err
    );

    // 1c. Inflated tensor_count (u32::MAX) resealed -> DosLimitExceeded
    let mut bad_toc = build_minimal_valid_container();
    bad_toc[64..68].copy_from_slice(&u32::MAX.to_le_bytes());
    reseal_container_metadata(&mut bad_toc).unwrap();
    let err = GeruContainerView::parse_and_validate(&bad_toc).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::DosLimitExceeded { .. }),
        "expected DosLimitExceeded for u32::MAX tensor_count, got {:?}",
        err
    );

    // 1d. Unfunded tensor_count within MAX_TENSORS (500 tensors in ~360 B TOC)
    let mut unfunded_toc = build_minimal_valid_container();
    unfunded_toc[64..68].copy_from_slice(&500u32.to_le_bytes());
    reseal_container_metadata(&mut unfunded_toc).unwrap();
    let err = GeruContainerView::parse_and_validate(&unfunded_toc).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::DosLimitExceeded { .. }),
        "expected DosLimitExceeded for unfunded tensor_count, got {:?}",
        err
    );
}

#[test]
fn test_02_integer_overflow_u64_offsets_and_dimension_products_rejected() {
    // 2a. Overflowing 5D tensor dimensions in GeruTensorEntry::expected_geometry
    let entry = GeruTensorEntry {
        name: "vision.patch_3d.weight".into(),
        modality: ModalityDomain::VisionEncoder,
        role: TensorRole::VisionPatchConv3d,
        layer_index: -1,
        encoding: StorageEncoding::F16,
        n_dims: 5,
        dims: [1 << 20, 1 << 20, 1 << 20, 1 << 10, 8, 0],
        payload_offset: 4096,
        payload_byte_len: 4096,
        scales_rel_offset: 0,
        scales_byte_len: 0,
        payload_crc32c: 0,
    };
    assert!(
        matches!(
            entry.expected_geometry(),
            Err(GeruFormatError::ArithmeticOverflow(_))
        ),
        "expected ArithmeticOverflow on huge 5D product"
    );

    // 2b. Container header u64 section overflow (`kv_offset = u64::MAX - 16`, `kv_byte_len = 64`)
    let mut ovf = build_minimal_valid_container();
    ovf[32..40].copy_from_slice(&(u64::MAX - 16).to_le_bytes());
    ovf[40..48].copy_from_slice(&64u64.to_le_bytes());
    let err = GeruContainerView::parse_and_validate(&ovf).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::ArithmeticOverflow(_)),
        "expected ArithmeticOverflow on kv_offset + kv_byte_len, got {:?}",
        err
    );
}

#[test]
fn test_03_overlapping_tensor_intervals_rejected_nlogn() {
    // Point `blk.0.attn_k.weight` to the exact same `payload_offset` as `blk.0.attn_q.weight`.
    let valid = build_minimal_valid_container();
    let view = GeruContainerView::parse_and_validate(&valid).unwrap();
    let mut entries = view.tensors().to_vec();
    assert_eq!(entries.len(), 3);
    entries[2].payload_offset = entries[1].payload_offset; // exact overlap inside layers_region!
    let new_toc = serialize_toc(&entries).unwrap();
    assert_eq!(new_toc.len() as u64, view.header().toc_byte_len);

    let mut mutated = valid.clone();
    let toc_off = view.header().toc_offset as usize;
    mutated[toc_off..toc_off + new_toc.len()].copy_from_slice(&new_toc);
    reseal_container_metadata(&mut mutated).unwrap();

    let err = GeruContainerView::parse_and_validate(&mutated).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::OverlappingTensorPayloads { .. }),
        "expected OverlappingTensorPayloads, got {:?}",
        err
    );
}

#[test]
fn test_04_header_and_toc_aliasing_payload_start_rejected() {
    // Global tensor `payload_offset = 0` (aliases header!)
    let valid = build_minimal_valid_container();
    let (new_toc, toc_off) = {
        let view = GeruContainerView::parse_and_validate(&valid).unwrap();
        let mut entries = view.tensors().to_vec();
        entries[0].payload_offset = 0;
        (serialize_toc(&entries).unwrap(), view.header().toc_offset as usize)
    };

    let mut mutated = valid;
    mutated[toc_off..toc_off + new_toc.len()].copy_from_slice(&new_toc);
    reseal_container_metadata(&mut mutated).unwrap();

    let err = GeruContainerView::parse_and_validate(&mutated).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::InvalidSectionBounds(_)),
        "expected InvalidSectionBounds when payload_offset == 0, got {:?}",
        err
    );
}

#[test]
fn test_05_unaligned_payload_offset_rejected_even_for_small_tensors() {
    // Small 1024 B tensor placed at 4160 (64 B aligned, NOT 4096 B aligned) -> must reject
    let valid = build_minimal_valid_container();
    let (new_toc, toc_off) = {
        let view = GeruContainerView::parse_and_validate(&valid).unwrap();
        let mut entries = view.tensors().to_vec();
        entries[0].payload_offset = 4160;
        (serialize_toc(&entries).unwrap(), view.header().toc_offset as usize)
    };

    let mut mutated = valid;
    mutated[toc_off..toc_off + new_toc.len()].copy_from_slice(&new_toc);
    reseal_container_metadata(&mut mutated).unwrap();

    let err = GeruContainerView::parse_and_validate(&mutated).unwrap_err();
    assert!(
        matches!(err, GeruFormatError::UnalignedPayload { .. }),
        "expected UnalignedPayload for 4160 offset, got {:?}",
        err
    );
}

#[test]
fn test_06_duplicate_tensor_names_and_kv_keys_rejected() {
    // 6a. Writer-level rejection of duplicate tensor names
    let mut w = GeruContainerWriter::new();
    w.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::F16,
        &[64, 4],
        vec![0u8; 512],
    )
    .unwrap();
    let dup_t = w
        .add_tensor(
            "token_embd.weight",
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::F16,
            &[64, 4],
            vec![0u8; 512],
        )
        .unwrap_err();
    assert!(matches!(dup_t, GeruFormatError::DuplicateTensorName(_)));

    // 6b. Hand-crafted binary TOC with duplicate tensor names -> DuplicateTensorName
    let valid = build_minimal_valid_container();
    let (mut entries, toc_off, toc_end) = {
        let view = GeruContainerView::parse_and_validate(&valid).unwrap();
        let to = view.header().toc_offset as usize;
        (
            view.tensors().to_vec(),
            to,
            to + view.header().toc_byte_len as usize,
        )
    };
    assert_eq!(entries[1].name.len(), entries[2].name.len());
    entries[2].name = entries[1].name.clone();
    let mut mutated = valid;
    let needle = b"blk.0.attn_k.weight";
    let rel_pos = mutated[toc_off..toc_end]
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    mutated[toc_off + rel_pos..toc_off + rel_pos + needle.len()]
        .copy_from_slice(b"blk.0.attn_q.weight");
    reseal_container_metadata(&mut mutated).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&mutated),
        Err(GeruFormatError::DuplicateTensorName(_))
    ));

    // 6c. Hand-crafted KV section with duplicate key -> DuplicateKvKey
    let mut raw_kv = Vec::new();
    for _ in 0..2 {
        raw_kv.extend_from_slice(&(8u16).to_le_bytes());
        raw_kv.extend_from_slice(b"dup.key1");
        raw_kv.push(2u8); // U32
        raw_kv.extend_from_slice(&42u32.to_le_bytes());
    }
    let parsed_dup_kv = geru_rt::format::parse_kv_table(&raw_kv, 2);
    assert!(matches!(
        parsed_dup_kv,
        Err(GeruFormatError::DuplicateKvKey(_))
    ));
}

#[test]
fn test_07_path_traversal_slashes_nul_and_control_chars_rejected() {
    let hostile_names = [
        "../etc/passwd",
        "blk..0.attn_q.weight",
        "blk/0/attn_q.weight",
        "blk\\0\\attn_q.weight",
        "blk\0attn_q.weight",
        "blk\nattn_q.weight",
        ".leading_dot",
        "space in name",
    ];
    for &bad in &hostile_names {
        assert!(
            geru_rt::format::validate_tensor_name(bad).is_err(),
            "validate_tensor_name must reject {:?}",
            bad
        );
    }

    // Wire-inject a 19-byte path-traversal name ("../etc/passwd_xxxxx") into TOC
    let injected = "../etc/passwd_xxxxx";
    assert_eq!(injected.len(), "blk.0.attn_q.weight".len());

    let valid = build_minimal_valid_container();
    let (toc_off, toc_end) = {
        let view = GeruContainerView::parse_and_validate(&valid).unwrap();
        let mut entries = view.tensors().to_vec();
        entries[1].name = injected.to_string();
        // Defense-in-depth: even `serialize_toc` refuses hostile tensor names!
        assert!(matches!(
            serialize_toc(&entries),
            Err(GeruFormatError::InvalidIdentifier { .. })
        ));
        let to = view.header().toc_offset as usize;
        (to, to + view.header().toc_byte_len as usize)
    };
    let mut mutated = valid;
    let needle = b"blk.0.attn_q.weight";
    let rel_name_off = mutated[toc_off..toc_end]
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    mutated[toc_off + rel_name_off..toc_off + rel_name_off + injected.len()]
        .copy_from_slice(injected.as_bytes());
    reseal_container_metadata(&mut mutated).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&mutated),
        Err(GeruFormatError::InvalidIdentifier { .. })
    ));
}

#[test]
fn test_08_non_finite_nan_and_inf_scales_rejected() {
    // 8a. Rowq8 f32 NaN / +Inf / -Inf rejected at pack time AND resident/layer open
    for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut w = GeruContainerWriter::new();
        let mut rq = vec![0x80u8; 256];
        rq.extend_from_slice(&0.01f32.to_le_bytes());
        rq.extend_from_slice(&bad_f32.to_le_bytes());
        rq.extend_from_slice(&0.01f32.to_le_bytes());
        rq.extend_from_slice(&0.01f32.to_le_bytes());
        let err = w
            .add_tensor(
                "blk.0.attn_q.weight",
                ModalityDomain::TextBackbone,
                TensorRole::AttnQ,
                0,
                StorageEncoding::Rowq8TetradU8F32,
                &[64, 4],
                rq,
            )
            .unwrap_err();
        assert!(matches!(err, GeruFormatError::NonFiniteScale { .. }));
    }

    // 8b. Blockq8 f16 (+Inf=0x7C00, -Inf=0xFC00, qNaN=0x7E00) & Q8_0 f16 NaN rejected
    for bad_f16 in [0x7C00u16, 0xFC00u16, 0x7E00u16] {
        let mut w = GeruContainerWriter::new();
        // [64, 4] Blockq8: panel = 256 B, scales = 4 * 2 * 2 = 16 B
        let mut bq = vec![0x80u8; 256 + 16];
        bq[256..258].copy_from_slice(&bad_f16.to_le_bytes());
        assert!(matches!(
            w.add_tensor(
                "blk.0.ffn_gate.weight",
                ModalityDomain::TextBackbone,
                TensorRole::FfnGate,
                0,
                StorageEncoding::Blockq8TetradU8F16,
                &[64, 4],
                bq,
            ),
            Err(GeruFormatError::NonFiniteScale { .. })
        ));

        let mut q8 = vec![0u8; 2 * 34];
        q8[34..36].copy_from_slice(&bad_f16.to_le_bytes());
        assert!(matches!(
            w.add_tensor(
                "blk.0.ffn_up.weight",
                ModalityDomain::TextBackbone,
                TensorRole::FfnUp,
                0,
                StorageEncoding::Q8_0,
                &[64, 1],
                q8,
            ),
            Err(GeruFormatError::NonFiniteScale { .. })
        ));
    }

    // 8c. Post-pack tampering of Rowq8 scale -> caught by parse_and_validate_resident & validate_layer_scales
    let mut tampered = build_minimal_valid_container();
    let view = GeruContainerView::parse_and_validate(&tampered).unwrap();
    let q_entry = view.tensor("blk.0.attn_q.weight").unwrap().clone();
    let scale_abs = (q_entry.payload_offset + q_entry.scales_rel_offset) as usize;
    tampered[scale_abs..scale_abs + 4].copy_from_slice(&f32::NAN.to_le_bytes());

    assert!(matches!(
        GeruContainerView::parse_and_validate_resident(&tampered),
        Err(GeruFormatError::NonFiniteScale { .. })
    ));
    let lazy_view = GeruContainerView::parse_and_validate(&tampered).unwrap();
    assert!(matches!(
        lazy_view.validate_layer_scales(ModalityDomain::TextBackbone, 0),
        Err(GeruFormatError::NonFiniteScale { .. })
    ));
}

#[test]
fn test_09_one_bit_flip_caught_by_crc32c_and_sha256() {
    let valid = build_minimal_valid_container();
    let view = GeruContainerView::parse_and_validate(&valid).unwrap();
    view.verify_full_integrity().unwrap();

    // 9a. 1-bit flip in Header (`flags` at byte 16), KV byte, and TOC byte -> MetadataCrcMismatch
    for flip_idx in [
        16usize,
        view.header().kv_offset as usize + 4,
        view.header().toc_offset as usize + 6,
    ] {
        let mut m = valid.clone();
        m[flip_idx] ^= 0x01;
        assert!(matches!(
            GeruContainerView::parse_and_validate(&m),
            Err(GeruFormatError::MetadataCrcMismatch { .. })
        ));
    }

    // 9b. Forged CRC32C (attacker updates CRC32C after flipping TOC byte, without valid SHA-256) -> MetadataSha256Mismatch!
    let mut forged_crc = valid.clone();
    let toc_off = view.header().toc_offset as usize;
    forged_crc[toc_off + 6] ^= 0x01;
    let saved_sha: [u8; 32] = forged_crc[108..140].try_into().unwrap();
    reseal_container_metadata(&mut forged_crc).unwrap();
    forged_crc[108..140].copy_from_slice(&saved_sha); // restore stale SHA-256 while keeping valid CRC32C!
    assert!(matches!(
        GeruContainerView::parse_and_validate(&forged_crc),
        Err(GeruFormatError::MetadataSha256Mismatch { .. })
    ));

    // 9c. 1-bit flip in payload -> caught by verify_full_integrity()
    let p_off = view.tensors()[0].payload_offset as usize;
    let mut payload_flip = valid;
    payload_flip[p_off] ^= 0x80;
    let v2 = GeruContainerView::parse_and_validate(&payload_flip).unwrap();
    assert!(matches!(
        v2.verify_full_integrity(),
        Err(GeruFormatError::PayloadCrcMismatch { .. })
    ));
}

#[test]
fn test_10_truncated_and_trailing_garbage_files_rejected_o1() {
    let valid = build_minimal_valid_container();

    // 10a. Truncated by 1 byte -> TruncatedFile
    let truncated = &valid[..valid.len() - 1];
    assert!(matches!(
        GeruContainerView::parse_and_validate(truncated),
        Err(GeruFormatError::TruncatedFile { .. })
    ));

    // 10b. Truncated inside 256 B header -> TruncatedFile
    assert!(matches!(
        GeruContainerView::parse_and_validate(&valid[..100]),
        Err(GeruFormatError::TruncatedFile { .. })
    ));

    // 10c. Trailing garbage appended -> FileLengthMismatch
    let mut trailing = valid;
    trailing.extend_from_slice(&[0u8; 4096]);
    assert!(matches!(
        GeruContainerView::parse_and_validate(&trailing),
        Err(GeruFormatError::FileLengthMismatch { .. })
    ));
}

#[test]
fn test_11_version_enforcement_exact_v0_1_only() {
    // 11a. Default v0.1 container MUST be accepted
    let mut w = GeruContainerWriter::new();
    w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    w.add_tensor(
        "output_norm.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::OutputNorm,
        -1,
        StorageEncoding::F32,
        &[64],
        vec![0u8; 256],
    )
    .unwrap();
    let v0_1_bytes = w.build_bytes().unwrap();
    let parsed = GeruContainerView::parse_and_validate(&v0_1_bytes).expect("v0.1 valid");
    assert_eq!(parsed.header().version_major, 0);
    assert_eq!(parsed.header().version_minor, 1);

    // 11b. version_minor = 2 (v0.2) MUST be rejected under exact v0.1 enforcement
    let mut v0_2 = v0_1_bytes.clone();
    v0_2[8..10].copy_from_slice(&0u16.to_le_bytes());
    v0_2[10..12].copy_from_slice(&2u16.to_le_bytes());
    reseal_container_metadata(&mut v0_2).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&v0_2),
        Err(GeruFormatError::UnsupportedVersion { major: 0, minor: 2 })
    ));

    // 11c. version_minor = 0 (v0.0) MUST be rejected immediately
    let mut v0_0 = v0_1_bytes.clone();
    v0_0[8..10].copy_from_slice(&0u16.to_le_bytes());
    v0_0[10..12].copy_from_slice(&0u16.to_le_bytes());
    reseal_container_metadata(&mut v0_0).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&v0_0),
        Err(GeruFormatError::UnsupportedVersion { major: 0, minor: 0 })
    ));

    // 11d. Unreleased future version_major = 1 (v1.0) MUST be rejected immediately
    let mut v1_0 = v0_1_bytes;
    v1_0[8..10].copy_from_slice(&1u16.to_le_bytes());
    v1_0[10..12].copy_from_slice(&0u16.to_le_bytes());
    reseal_container_metadata(&mut v1_0).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&v1_0),
        Err(GeruFormatError::UnsupportedVersion { major: 1, minor: 0 })
    ));
}

#[test]
fn test_12_multimodal_text_vision_audio_roundtrip_and_layers_region_separation() {
    assert_eq!(HEADER_SIZE, 256);
    assert_eq!(FOOTER_SIZE, 64);
    assert_eq!(
        GeruHeader::from_bytes(&build_minimal_valid_container())
            .unwrap()
            .to_bytes()
            .len(),
        256
    );

    let general = GeneralMetadataSpec {
        architecture: "qwen3_omni_embed".into(),
        name: "Qwen3-Omni-Embedding-4B".into(),
        task: "multimodal-embedding".into(),
        source_format: "safetensors".into(),
    };
    let text = TextModalitySpec {
        hidden_size: 2560,
        layer_count: 36,
        head_count: 32,
        kv_head_count: 8,
        head_dim: 128,
        ffn_size: 9728,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 32_768,
        pooling_type: "last_token".into(),
        mrl_dims: vec![256, 512, 1024, 2560],
        norm_plus_one: false,
    };
    let tok = TokenizerMetadataSpec {
        model: "gpt2".into(),
        pre_tokenizer: "qwen2".into(),
        tokens: vec![
            "<pad>".into(),
            "<|endoftext|>".into(),
            "<|image_pad|>".into(),
            "<|audio_pad|>".into(),
        ],
        merges: vec!["a b".into()],
        scores: vec![0.0, 0.0, 0.0, 0.0],
        token_types: vec![3, 3, 3, 3],
        bos_token_id: None,
        eos_token_id: Some(1),
        unk_token_id: None,
        pad_token_id: Some(0),
        add_bos: false,
        add_eos: true,
    };
    let vision = VisionModalitySpec {
        encoder_type: "qwen2_vl".into(),
        image_size: [448, 448],
        patch_size: [14, 14],
        temporal_patch_size: 2,
        in_channels: 3,
        hidden_size: 1280,
        layer_count: 32,
        head_count: 16,
        spatial_merge_size: 2,
        image_mean: [0.48145466, 0.4578275, 0.40821073],
        image_std: [0.26862954, 0.26130258, 0.27577711],
        projector_type: "spatial_merge_mlp".into(),
        image_token_id: 2,
    };
    let audio = AudioModalitySpec {
        encoder_type: "whisper".into(),
        sample_rate: 16_000,
        n_mels: 128,
        n_fft: 400,
        hop_length: 160,
        chunk_seconds: 30.0,
        conv_strides: vec![1, 2],
        hidden_size: 1280,
        layer_count: 32,
        head_count: 20,
        projector_type: "linear_gelu_linear".into(),
        audio_token_id: 3,
    };

    let mut w = GeruContainerWriter::new();
    w.set_flags(
        FLAG_TEXT_BACKBONE
            | FLAG_VISION_ENCODER
            | FLAG_AUDIO_ENCODER
            | FLAG_MULTIMODAL_PROJECTOR
            | FLAG_MRL_SUPPORTED
            | FLAG_LAYER_GROUPED_4K,
    )
    .set_modality_mask(
        MODALITY_TEXT | MODALITY_IMAGE | MODALITY_AUDIO | MODALITY_VIDEO | MODALITY_FUSION,
    )
    .set_source_manifest_sha256([0xAB; 32])
    .set_signature([0x11; 16], [0x22; 64]);

    w.insert_kv_entries(general.to_kv_entries()).unwrap();
    w.insert_kv_entries(text.to_kv_entries()).unwrap();
    w.insert_kv_entries(tok.to_kv_entries()).unwrap();
    w.insert_kv_entries(vision.to_kv_entries()).unwrap();
    w.insert_kv_entries(audio.to_kv_entries()).unwrap();

    // Exercise remaining KV types (`I32`, `U64`, `I64`, `F64`, `Bytes`, `ArrayU64`)
    w.insert_kv("custom.i32", GeruKvValue::I32(-42)).unwrap();
    w.insert_kv("custom.u64", GeruKvValue::U64(1u64 << 48))
        .unwrap();
    w.insert_kv("custom.i64", GeruKvValue::I64(-9_999_999_999))
        .unwrap();
    w.insert_kv("custom.f64", GeruKvValue::F64(std::f64::consts::PI))
        .unwrap();
    w.insert_kv("custom.bytes", GeruKvValue::Bytes(vec![1, 2, 3, 4, 5]))
        .unwrap();
    w.insert_kv("custom.u64_arr", GeruKvValue::ArrayU64(vec![10, 20, 30]))
        .unwrap();

    // Add tensors intentionally OUT OF ORDER (layer first, global middle, vision/audio 3D/4D/5D)
    // to prove `GeruContainerWriter` groups globals (`layer == -1`) outside `layers_region`!
    let mut rq_64x4 = vec![0x80u8; 256];
    for _ in 0..4 {
        rq_64x4.extend_from_slice(&0.02f32.to_le_bytes());
    }
    w.add_tensor(
        "text.blk.0.attn_q.weight",
        ModalityDomain::TextBackbone,
        TensorRole::AttnQ,
        0,
        StorageEncoding::Rowq8TetradU8F32,
        &[64, 4],
        rq_64x4.clone(),
    )
    .unwrap();
    w.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::BF16,
        &[64, 32],
        vec![0u8; 64 * 32 * 2],
    )
    .unwrap();
    // 4D Vision Conv2D [14, 14, 3, 16] F16
    w.add_tensor(
        "vision.patch_conv2d.weight",
        ModalityDomain::VisionEncoder,
        TensorRole::VisionPatchConv2d,
        -1,
        StorageEncoding::F16,
        &[14, 14, 3, 16],
        vec![0u8; 14 * 14 * 3 * 16 * 2],
    )
    .unwrap();
    // 5D Video/Vision Conv3D [14, 14, 2, 3, 8] F16
    w.add_tensor(
        "vision.patch_conv3d.weight",
        ModalityDomain::VisionEncoder,
        TensorRole::VisionPatchConv3d,
        -1,
        StorageEncoding::F16,
        &[14, 14, 2, 3, 8],
        vec![0u8; 14 * 14 * 2 * 3 * 8 * 2],
    )
    .unwrap();
    // 3D Audio Conv1D [3, 128, 16] F16
    w.add_tensor(
        "audio.conv1.weight",
        ModalityDomain::AudioEncoder,
        TensorRole::AudioConv1d,
        -1,
        StorageEncoding::F16,
        &[3, 128, 16],
        vec![0u8; 3 * 128 * 16 * 2],
    )
    .unwrap();
    // Vision encoder layer 0 + Audio encoder layer 0 + Pooling MRL head
    w.add_tensor(
        "vision.blk.0.attn_q.weight",
        ModalityDomain::VisionEncoder,
        TensorRole::AttnQ,
        0,
        StorageEncoding::Rowq8TetradU8F32,
        &[64, 4],
        rq_64x4.clone(),
    )
    .unwrap();
    w.add_tensor(
        "audio.blk.0.attn_q.weight",
        ModalityDomain::AudioEncoder,
        TensorRole::AttnQ,
        0,
        StorageEncoding::Rowq8TetradU8F32,
        &[64, 4],
        rq_64x4,
    )
    .unwrap();
    w.add_tensor(
        "pooling.mrl_256.weight",
        ModalityDomain::PoolingOrHead,
        TensorRole::MrlLinear,
        -1,
        StorageEncoding::F16,
        &[64, 4],
        vec![0u8; 64 * 4 * 2],
    )
    .unwrap();

    let out_file = temp_test_path("multimodal_v0_1.geru");
    w.write_atomic(&out_file).expect("atomic write multimodal .geru");
    let disk_bytes = std::fs::read(&out_file).unwrap();
    let _ = std::fs::remove_file(&out_file);

    let view = GeruContainerView::parse_and_validate_resident(&disk_bytes)
        .expect("parse_and_validate_resident");
    view.verify_full_integrity().expect("verify_full_integrity");

    assert_eq!(GeneralMetadataSpec::from_kv_map(view.kv()).unwrap(), general);
    assert_eq!(TextModalitySpec::from_kv_map(view.kv()).unwrap(), text);
    assert_eq!(TokenizerMetadataSpec::from_kv_map(view.kv()).unwrap(), tok);
    assert_eq!(VisionModalitySpec::from_kv_map(view.kv()).unwrap(), vision);
    assert_eq!(AudioModalitySpec::from_kv_map(view.kv()).unwrap(), audio);
    assert_eq!(view.kv().get("custom.i32").unwrap().as_i32(), Some(-42));
    assert_eq!(
        view.kv().get("custom.u64").unwrap().as_u64(),
        Some(1u64 << 48)
    );
    assert_eq!(
        view.kv().get("custom.i64").unwrap().as_i64(),
        Some(-9_999_999_999)
    );
    assert_eq!(
        view.kv().get("custom.u64_arr").unwrap().as_u64_slice(),
        Some(&[10u64, 20, 30][..])
    );

    // Verify EVERY tensor is 4096 B page-aligned AND `layers_region` strictly separates
    // global embeddings/convs/projectors from layer blocks!
    let lr_start = view.header().layers_region_offset;
    let lr_end = lr_start + view.header().layers_region_byte_len;
    assert!(lr_start >= view.header().data_section_offset);
    assert_eq!(lr_start % 4096, 0);
    assert_eq!(view.header().layers_region_byte_len % 4096, 0);

    for t in view.tensors() {
        assert_eq!(
            t.payload_offset % 4096,
            0,
            "tensor {} offset {} not 4096-B aligned",
            t.name,
            t.payload_offset
        );
        let t_end = t.payload_offset + t.payload_byte_len;
        if t.layer_index >= 0 {
            assert!(
                t.payload_offset >= lr_start && t_end <= lr_end,
                "layer tensor {} must reside inside layers_region",
                t.name
            );
        } else {
            assert!(
                t_end <= lr_start || t.payload_offset >= lr_end,
                "global tensor {} must NOT reside inside layers_region (prevents pinning token_embd!)",
                t.name
            );
        }
    }
}

#[cfg(windows)]
fn try_create_reparse_or_symlink(target_dir: &Path, link_path: &Path) -> bool {
    // NTFS directory junctions (`mklink /J`) require ZERO elevation on Windows and create
    // a genuine `IO_REPARSE_TAG_MOUNT_POINT` reparse point (`file_type().is_symlink() == true`).
    let status = std::process::Command::new("cmd")
        .args([
            "/C",
            "mklink",
            "/J",
            &link_path.to_string_lossy(),
            &target_dir.to_string_lossy(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    status.map(|s| s.success()).unwrap_or(false)
}

#[cfg(unix)]
fn try_create_reparse_or_symlink(target_dir: &Path, link_path: &Path) -> bool {
    std::os::unix::fs::symlink(target_dir, link_path).is_ok()
}

#[test]
fn test_13_filesystem_hardening_create_new_collision_and_symlink_refusal() {
    let dir = temp_test_path("fs_guard_dir");
    std::fs::create_dir_all(&dir).unwrap();

    // 13a. Pre-existing `.tmp` file MUST be refused via `CREATE_NEW` (`create_new(true)`)
    let pre_existing = dir.join("planted.geru.tmp");
    std::fs::write(&pre_existing, b"attacker planted tmp").unwrap();
    assert!(
        geru_rt::format::create_exclusive_tmp_file(&pre_existing).is_err(),
        "geru_format::create_exclusive_tmp_file must fail on pre-existing path"
    );
    assert!(
        geru_rt::fs_util::create_exclusive_tmp_file(&pre_existing).is_err(),
        "geru_rt::fs_util::create_exclusive_tmp_file must fail on pre-existing path"
    );
    assert_eq!(
        std::fs::read(&pre_existing).unwrap(),
        b"attacker planted tmp",
        "CREATE_NEW failure must not clobber pre-existing file"
    );

    // 13b. Real OS symlink / NTFS junction reparse point refusal
    let real_target = dir.join("real_target_dir");
    std::fs::create_dir_all(&real_target).unwrap();
    let link_path = dir.join("reparse_link");
    assert!(
        try_create_reparse_or_symlink(&real_target, &link_path),
        "must create OS symlink or NTFS junction for reparse-point security test"
    );

    assert!(
        geru_rt::format::reject_if_symlink(&link_path).is_err(),
        "geru_format::reject_if_symlink must refuse symlink/reparse point"
    );
    assert!(
        geru_rt::fs_util::reject_if_symlink(&link_path).is_err(),
        "geru_rt::fs_util::reject_if_symlink must refuse symlink/reparse point"
    );
    assert!(
        geru_rt::fs_util::exclusive_read_open(&link_path).is_err(),
        "exclusive_read_open must refuse symlink/reparse point"
    );

    let mut w = GeruContainerWriter::new();
    w.add_tensor(
        "norm.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::OutputNorm,
        -1,
        StorageEncoding::F32,
        &[16],
        vec![0u8; 64],
    )
    .unwrap();
    assert!(
        w.write_atomic(&link_path).is_err(),
        "GeruContainerWriter::write_atomic must refuse symlink/reparse destination"
    );

    // Clean up junction/symlink first without following into real_target
    let _ = std::fs::remove_dir(&link_path).or_else(|_| std::fs::remove_file(&link_path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_14_geru_footer_inverse_magic_and_authentication() {
    fn recompute_footer_crc(buf: &mut [u8], fstart: usize) {
        let crc = crc32c_slices(&[&buf[fstart..fstart + 48], &buf[fstart + 52..fstart + 64]]);
        buf[fstart + 48..fstart + 52].copy_from_slice(&crc.to_le_bytes());
    }

    // 14a. Header/footer magic constants are generic pre-release v0.1 and exact byte-for-byte inverses
    assert_eq!(FORMAT_VERSION_MAJOR, 0);
    assert_eq!(FORMAT_VERSION_MINOR, 1);
    assert_eq!(&HEADER_MAGIC, b"GERU\x00\r\n\x1a");
    assert_eq!(&FOOTER_MAGIC, b"\x1a\n\r\x00UREG");
    let reversed_header: Vec<u8> = HEADER_MAGIC.iter().copied().rev().collect();
    assert_eq!(&FOOTER_MAGIC[..], &reversed_header[..]);
    assert_eq!(FOOTER_SIZE, 64);

    let valid = build_minimal_valid_container();
    assert!(valid.len() >= 4096 + 64);
    let fstart = valid.len() - FOOTER_SIZE as usize;
    assert_eq!(fstart % 4096, 0);
    assert_eq!(&valid[valid.len() - 8..], &FOOTER_MAGIC);

    let view = GeruContainerView::parse_and_validate(&valid).unwrap();
    let expected_footer = GeruFooter::new_sealed(fstart as u64, view.header().meta_sha256);
    assert_eq!(view.footer(), &expected_footer);
    assert_eq!(view.footer().footer_size, 64);
    assert_eq!(view.footer().footer_offset, fstart as u64);
    assert_eq!(view.footer().meta_sha256, view.header().meta_sha256);
    assert_eq!(view.footer().magic, FOOTER_MAGIC);

    // 14b. Corrupting trailing FOOTER_MAGIC -> InvalidFooterMagic
    let mut bad_magic = valid.clone();
    bad_magic[valid.len() - 1] ^= 0x01;
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_magic),
        Err(GeruFormatError::InvalidFooterMagic(_))
    ));

    // 14c. Flipping a footer byte without updating footer_crc32c -> FooterCrcMismatch
    let mut bad_crc = valid.clone();
    bad_crc[fstart + 4] ^= 0x01; // flip _reserved0 bit
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_crc),
        Err(GeruFormatError::FooterCrcMismatch { .. })
    ));

    // 14d. Resealed tampered footer_size != 64 -> InvalidFooter
    let mut bad_size = valid.clone();
    bad_size[fstart..fstart + 4].copy_from_slice(&128u32.to_le_bytes());
    recompute_footer_crc(&mut bad_size, fstart);
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_size),
        Err(GeruFormatError::InvalidFooter(_))
    ));

    // 14e. Resealed non-zero reserved bytes in v0.1 footer -> NonZeroReservedOrPadding
    for byte_idx in [fstart + 4, fstart + 52] {
        let mut bad_rsv = valid.clone();
        bad_rsv[byte_idx] = 0x01;
        recompute_footer_crc(&mut bad_rsv, fstart);
        assert!(matches!(
            GeruContainerView::parse_and_validate(&bad_rsv),
            Err(GeruFormatError::NonZeroReservedOrPadding(_))
        ));
    }

    // 14f. Resealed mismatched footer.footer_offset -> InvalidFooter
    let mut bad_off = valid.clone();
    let bogus_off = (fstart as u64).saturating_sub(4096);
    bad_off[fstart + 8..fstart + 16].copy_from_slice(&bogus_off.to_le_bytes());
    recompute_footer_crc(&mut bad_off, fstart);
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_off),
        Err(GeruFormatError::InvalidFooter(_))
    ));

    // 14g. Resealed mismatched footer.meta_sha256 echo -> FooterDigestMismatch
    let mut bad_sha = valid;
    bad_sha[fstart + 16] ^= 0x01;
    recompute_footer_crc(&mut bad_sha, fstart);
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_sha),
        Err(GeruFormatError::FooterDigestMismatch)
    ));
}

#[test]
fn test_15_layer_index_cap_canonical_offsets_and_signature_fail_closed() {
    use geru_rt::format::{
        parse_kv_table, serialize_kv_table, GeruStreamingWriter, GeruTensorPlan,
        FLAG_HAS_SIGNATURE, MAX_KV_ARRAY_LEN, MAX_LAYER_INDEX,
    };

    // 15a. layer_index > MAX_LAYER_INDEX (4_096) rejected in writer and view
    let mut w = GeruContainerWriter::new();
    w.set_flags(FLAG_TEXT_BACKBONE).set_modality_mask(MODALITY_TEXT);
    w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    let err = w.add_tensor(
        "blk.4097.attn_norm.weight",
        ModalityDomain::TextBackbone,
        TensorRole::AttnNorm,
        MAX_LAYER_INDEX + 1,
        StorageEncoding::F32,
        &[64],
        vec![0u8; 64 * 4],
    );
    assert!(matches!(err, Err(GeruFormatError::InvalidTensorGeometry { .. })));

    // 15b. Canonical offsets enforced (kv_offset == 256, toc_offset == kv_end, data_section_offset == aligned(toc_end))
    let valid = build_minimal_valid_container();
    let mut non_canon_kv_off = valid.clone();
    let kv_off = u64::from_le_bytes(non_canon_kv_off[32..40].try_into().unwrap()) as usize;
    let kv_len = u64::from_le_bytes(non_canon_kv_off[40..48].try_into().unwrap()) as usize;
    let toc_off = u64::from_le_bytes(non_canon_kv_off[48..56].try_into().unwrap()) as usize;
    let toc_len = u64::from_le_bytes(non_canon_kv_off[56..64].try_into().unwrap()) as usize;
    let data_off = u64::from_le_bytes(non_canon_kv_off[72..80].try_into().unwrap()) as usize;
    let shift = 64usize;
    assert!(toc_off + toc_len + shift <= data_off);
    let orig_meta = non_canon_kv_off[kv_off..toc_off + toc_len].to_vec();
    non_canon_kv_off[kv_off..kv_off + shift].fill(0);
    non_canon_kv_off[kv_off + shift..toc_off + toc_len + shift].copy_from_slice(&orig_meta);
    non_canon_kv_off[32..40].copy_from_slice(&((kv_off + shift) as u64).to_le_bytes());
    non_canon_kv_off[48..56].copy_from_slice(&((kv_off + shift + kv_len) as u64).to_le_bytes());
    reseal_container_metadata(&mut non_canon_kv_off).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&non_canon_kv_off),
        Err(GeruFormatError::InvalidSectionBounds(_))
    ));

    // 15c. FLAG_HAS_SIGNATURE rejected fail-closed in streaming writer, and unsigned containers cannot carry signature bytes
    let dir = temp_test_path("sig_reject");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut kv = std::collections::BTreeMap::new();
    kv.insert("general.architecture".into(), GeruKvValue::String("qwen3".into()));
    let plans = vec![GeruTensorPlan {
        name: "token_embd.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::TokenEmbd,
        layer_index: -1,
        encoding: StorageEncoding::F16,
        shape: vec![4, 2],
    }];
    let sig_err = GeruStreamingWriter::begin(
        &dir.join("signed.geru"),
        FLAG_TEXT_BACKBONE | FLAG_HAS_SIGNATURE,
        MODALITY_TEXT,
        [0u8; 32],
        &kv,
        &plans,
    );
    assert!(sig_err.is_err());

    let mut bad_unsigned_sig = valid.clone();
    bad_unsigned_sig[172] = 0xAA; // signer_key_id non-zero while FLAG_HAS_SIGNATURE == 0
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_unsigned_sig),
        Err(GeruFormatError::UnexpectedSignatureBytes)
    ));

    // 15d. Unknown flags ([16..20]), unknown modality bits ([20..24]), zero tensor_count rejected
    let cur_flags = u32::from_le_bytes(valid[16..20].try_into().unwrap());
    let mut bad_flags = valid.clone();
    bad_flags[16..20].copy_from_slice(&(cur_flags | (1 << 30)).to_le_bytes());
    reseal_container_metadata(&mut bad_flags).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_flags),
        Err(GeruFormatError::NonZeroReservedOrPadding(_))
    ));

    let mut bad_mod = valid.clone();
    bad_mod[20..24].copy_from_slice(&(MODALITY_TEXT | (1 << 20)).to_le_bytes());
    reseal_container_metadata(&mut bad_mod).unwrap();
    assert!(matches!(
        GeruContainerView::parse_and_validate(&bad_mod),
        Err(GeruFormatError::NonZeroReservedOrPadding(_))
    ));

    let mut zero_tensors = valid.clone();
    zero_tensors[64..68].copy_from_slice(&0u32.to_le_bytes());
    reseal_container_metadata(&mut zero_tensors).unwrap();
    assert!(GeruContainerView::parse_and_validate(&zero_tensors).is_err());

    // 15e. KV array len > MAX_KV_ARRAY_LEN rejected before allocation
    let mut raw_kv = serialize_kv_table(&kv).unwrap();
    raw_kv.extend_from_slice(&4u16.to_le_bytes());
    raw_kv.extend_from_slice(b"test");
    raw_kv.push(10u8); // TAG_ARRAY_STRING
    raw_kv.extend_from_slice(&((MAX_KV_ARRAY_LEN as u32) + 1).to_le_bytes());
    assert!(matches!(
        parse_kv_table(&raw_kv, 2),
        Err(GeruFormatError::DosLimitExceeded { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_16_bf16_nan_intertensor_padding_and_terminal_sanitization() {
    use geru_rt::format::{
        create_unique_tmp_file, sanitize_for_terminal, validate_bf16_scales_bytes,
    };

    // 16a. BF16 NaN / Inf checker catches non-finite values
    let valid_bf16 = [0x80u8, 0x3F, 0x00, 0xBF]; // 1.0, -0.5
    assert!(validate_bf16_scales_bytes(&valid_bf16).is_ok());
    let nan_bf16 = [0x80u8, 0x3F, 0xC1, 0x7F]; // NaN (0x7FC1)
    assert!(validate_bf16_scales_bytes(&nan_bf16).is_err());
    let inf_bf16 = [0x80u8, 0xFF]; // -Inf (0xFF80)
    assert!(validate_bf16_scales_bytes(&inf_bf16).is_err());

    // 16b. Terminal sanitization neutralizes ANSI escapes, control chars, and Unicode BiDi overrides
    let dirty = "model\x1b[31m_bad\n\r\u{202E}evil\u{2066}\u{200F}\u{061C}";
    let clean = sanitize_for_terminal(dirty);
    assert!(!clean.contains('\x1b'));
    assert!(!clean.contains('\n'));
    assert!(!clean.contains('\u{202E}'));
    assert!(!clean.contains('\u{2066}'));
    assert!(!clean.contains('\u{200F}'));
    assert!(!clean.contains('\u{061C}'));

    // 16c. Ascii allowlist rejects ANSI escape in geru.layout & non-finite eps in TextModalitySpec
    let mut bad_layout = GeruContainerWriter::new();
    bad_layout
        .insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    let _ = bad_layout.insert_kv("geru.layout", GeruKvValue::String("unified\x1b[31m".into()));
    let _ = bad_layout.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::F16,
        &[64, 4],
        vec![0u8; 64 * 4 * 2],
    );
    let ok_or_err = bad_layout
        .build_bytes()
        .and_then(|bytes| GeruContainerView::parse_and_validate(&bytes).map(|_| ()));
    assert!(matches!(ok_or_err, Err(GeruFormatError::MetadataSchemaError(_))));

    let mut bad_text_kv = std::collections::BTreeMap::new();
    bad_text_kv.insert("text.hidden_size".into(), GeruKvValue::U32(64));
    bad_text_kv.insert("text.layer_count".into(), GeruKvValue::U32(1));
    bad_text_kv.insert("text.head_count".into(), GeruKvValue::U32(2));
    bad_text_kv.insert("text.kv_head_count".into(), GeruKvValue::U32(2));
    bad_text_kv.insert("text.head_dim".into(), GeruKvValue::U32(32));
    bad_text_kv.insert("text.ffn_size".into(), GeruKvValue::U32(128));
    bad_text_kv.insert("text.rms_norm_eps".into(), GeruKvValue::F32(f32::NAN));
    bad_text_kv.insert("text.rope_theta".into(), GeruKvValue::F32(10_000.0));
    bad_text_kv.insert("text.context_length".into(), GeruKvValue::U32(512));
    assert!(TextModalitySpec::from_kv_map(&bad_text_kv).is_err());

    // 16d. Non-zero inter-tensor padding caught by verify_full_integrity
    let mut padded = build_minimal_valid_container();
    let view_ok = GeruContainerView::parse_and_validate(&padded).unwrap();
    let first_t = &view_ok.tensors()[0];
    let pad_byte_pos = (view_ok.header().data_section_offset + first_t.payload_offset + first_t.payload_byte_len) as usize;
    let footer_start = padded.len() - FOOTER_SIZE as usize;
    if pad_byte_pos < footer_start {
        padded[pad_byte_pos] = 0xAA;
        let view_bad = GeruContainerView::parse_and_validate(&padded).unwrap();
        assert!(matches!(
            view_bad.verify_full_integrity(),
            Err(GeruFormatError::NonZeroReservedOrPadding(_))
        ));
    }

    // 16e. Unique tmp file creation avoids clobbering across concurrent calls
    let dir = temp_test_path("uniq_tmp");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dest = dir.join("model.geru");
    let (p1, f1) = create_unique_tmp_file(&dest).unwrap();
    let (p2, f2) = create_unique_tmp_file(&dest).unwrap();
    assert_ne!(p1, p2);
    drop(f1);
    drop(f2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_geru_container_non_finite_kv_array_caps_flags_and_no_clobber() {
    use geru_rt::format::{GeruStreamingWriter, GeruTensorPlan};

    // 1a. GeruKvValue::write_into rejects non-finite F32, F64, and ArrayF32 upfront
    for (key, bad_val) in [
        ("bad.f32", GeruKvValue::F32(f32::NAN)),
        ("bad.f64", GeruKvValue::F64(f64::INFINITY)),
        ("bad.arr", GeruKvValue::ArrayF32(vec![1.0, f32::NEG_INFINITY])),
    ] {
        let mut w = GeruContainerWriter::new();
        w.set_flags(FLAG_TEXT_BACKBONE).set_modality_mask(MODALITY_TEXT);
        w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
            .unwrap();
        w.insert_kv(key, bad_val).unwrap();
        w.add_tensor(
            "token_embd.weight",
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::F16,
            &[8, 4],
            vec![0u8; 8 * 4 * 2],
        )
        .unwrap();
        assert!(
            matches!(w.build_bytes(), Err(GeruFormatError::InvalidKvStream(_))),
            "expected write_into rejection for non-finite KV '{key}'"
        );
    }

    // 1b. GeruKvValue::read_from also rejects non-finite F32, F64, and ArrayF32 in raw KV bytes
    for (key, placeholder, needle, bad_bytes) in [
        (
            "bad.f32",
            GeruKvValue::F32(1.234567f32),
            1.234567f32.to_le_bytes().to_vec(),
            f32::NAN.to_le_bytes().to_vec(),
        ),
        (
            "bad.f64",
            GeruKvValue::F64(1.234567890123f64),
            1.234567890123f64.to_le_bytes().to_vec(),
            f64::INFINITY.to_le_bytes().to_vec(),
        ),
        (
            "bad.arr",
            GeruKvValue::ArrayF32(vec![1.0f32, -2.5f32]),
            (-2.5f32).to_le_bytes().to_vec(),
            f32::NEG_INFINITY.to_le_bytes().to_vec(),
        ),
    ] {
        let mut w = GeruContainerWriter::new();
        w.set_flags(FLAG_TEXT_BACKBONE).set_modality_mask(MODALITY_TEXT);
        w.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
            .unwrap();
        w.insert_kv(key, placeholder).unwrap();
        w.add_tensor(
            "token_embd.weight",
            ModalityDomain::SharedGlobal,
            TensorRole::TokenEmbd,
            -1,
            StorageEncoding::F16,
            &[8, 4],
            vec![0u8; 8 * 4 * 2],
        )
        .unwrap();
        let mut bytes = w.build_bytes().unwrap();
        let kv_off = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let kv_len = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let kv_slice = &mut bytes[kv_off..kv_off + kv_len];
        let pos = kv_slice
            .windows(needle.len())
            .position(|win| win == needle.as_slice())
            .expect("placeholder float pattern in KV section");
        kv_slice[pos..pos + bad_bytes.len()].copy_from_slice(&bad_bytes);
        reseal_container_metadata(&mut bytes).unwrap();
        assert!(
            GeruContainerView::parse_and_validate(&bytes).is_err(),
            "expected read_from rejection for non-finite KV '{key}'"
        );
    }

    // 2. TextModalitySpec rejects > 64 mrl_dims and invalid embed_scale
    let mut kv = std::collections::BTreeMap::new();
    kv.insert("text.hidden_size".into(), GeruKvValue::U32(64));
    kv.insert("text.layer_count".into(), GeruKvValue::U32(1));
    kv.insert("text.head_count".into(), GeruKvValue::U32(2));
    kv.insert("text.kv_head_count".into(), GeruKvValue::U32(2));
    kv.insert("text.head_dim".into(), GeruKvValue::U32(32));
    kv.insert("text.ffn_size".into(), GeruKvValue::U32(128));
    kv.insert("text.rms_norm_eps".into(), GeruKvValue::F32(1e-6));
    kv.insert("text.rope_theta".into(), GeruKvValue::F32(10_000.0));
    kv.insert("text.context_length".into(), GeruKvValue::U32(512));
    kv.insert("text.mrl_dims".into(), GeruKvValue::ArrayU32(vec![32; 65]));
    assert!(TextModalitySpec::from_kv_map(&kv).is_err());

    kv.remove("text.mrl_dims");
    kv.insert("text.embed_scale".into(), GeruKvValue::F32(0.0));
    assert!(TextModalitySpec::from_kv_map(&kv).is_err());

    // 3. GeruStreamingWriter::begin rejects unknown flag / modality bits upfront
    let dir = temp_test_path("no_clobber_flags");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dest = dir.join("out.geru");
    let mut kv_ok = std::collections::BTreeMap::new();
    kv_ok.insert("general.architecture".into(), GeruKvValue::String("qwen3".into()));
    let plans = vec![GeruTensorPlan {
        name: "token_embd.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::TokenEmbd,
        layer_index: -1,
        encoding: StorageEncoding::F16,
        shape: vec![8, 4],
    }];
    assert!(GeruStreamingWriter::begin(&dest, 1 << 30, MODALITY_TEXT, [0u8; 32], &kv_ok, &plans).is_err());
    assert!(GeruStreamingWriter::begin(&dest, FLAG_TEXT_BACKBONE, 1 << 30, [0u8; 32], &kv_ok, &plans).is_err());

    // 4. write_atomic_with_overwrite(..., false) & finish_with_overwrite(false) refuse to clobber
    let mut b = GeruContainerWriter::new();
    b.set_flags(FLAG_TEXT_BACKBONE).set_modality_mask(MODALITY_TEXT);
    b.insert_kv("general.architecture", GeruKvValue::String("qwen3".into()))
        .unwrap();
    b.add_tensor(
        "token_embd.weight",
        ModalityDomain::SharedGlobal,
        TensorRole::TokenEmbd,
        -1,
        StorageEncoding::F16,
        &[8, 4],
        vec![0u8; 8 * 4 * 2],
    )
    .unwrap();
    b.write_atomic_with_overwrite(&dest, false).unwrap();
    assert!(b.write_atomic_with_overwrite(&dest, false).is_err());

    let mut sw = GeruStreamingWriter::begin(&dest, FLAG_TEXT_BACKBONE, MODALITY_TEXT, [0u8; 32], &kv_ok, &plans).unwrap();
    sw.write_next_tensor("token_embd.weight", &vec![0u8; 8 * 4 * 2])
        .unwrap();
    assert!(sw.finish_with_overwrite(false).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_fs_guard_trailing_sep_and_kv_write_limits() {
    use geru_rt::format::{
        commit_tmp_no_clobber, create_unique_tmp_file, serialize_kv_table, MAX_KV_ARRAY_LEN,
    };

    // Trailing separator / dot-segment destinations must be rejected before tmp file creation
    let dir = temp_test_path("fs_guard_trailing");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for bad_str in [
        format!("{}/", dir.display()),
        format!("{}\\", dir.display()),
        format!("{}/.", dir.display()),
        format!("{}\\.", dir.display()),
        ".".to_string(),
        "..".to_string(),
    ] {
        let p = std::path::PathBuf::from(bad_str);
        let err = create_unique_tmp_file(&p).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    // serialize_kv_table rejects oversized arrays before allocation/serialization
    let mut big_kv = std::collections::BTreeMap::new();
    big_kv.insert(
        "oversize".to_string(),
        GeruKvValue::ArrayU32(vec![0u32; MAX_KV_ARRAY_LEN + 1]),
    );
    assert!(matches!(
        serialize_kv_table(&big_kv),
        Err(GeruFormatError::DosLimitExceeded { .. })
    ));

    // Windows: commit_tmp_no_clobber rejects interior NUL UTF-16 code units before MoveFileExW
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        let (tmp_p, tmp_f) = create_unique_tmp_file(&dir.join("nul_src.geru")).unwrap();
        drop(tmp_f);
        let mut wide: Vec<u16> = dir.join("bad").as_os_str().encode_wide().collect();
        wide.push(0);
        wide.extend(OsString::from("_tail.geru").as_os_str().encode_wide());
        let nul_dest = std::path::PathBuf::from(OsString::from_wide(&wide));
        let err = commit_tmp_no_clobber(&tmp_p, &nul_dest).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(!tmp_p.exists(), "tmp file should be cleaned up on interior-NUL error");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_general_name_allows_printable_utf8_and_rejects_control_bidi() {
    use geru_rt::format::{parse_kv_table, serialize_kv_table};

    let mut kv_ok = std::collections::BTreeMap::new();
    kv_ok.insert(
        geru_rt::format::keys::GENERAL_NAME.to_string(),
        GeruKvValue::String("Qwen3 — 日本語™".to_string()),
    );
    let bytes = serialize_kv_table(&kv_ok).expect("printable UTF-8 general.name must serialize");
    let parsed = parse_kv_table(&bytes, 1).expect("printable UTF-8 general.name must parse");
    assert_eq!(
        parsed.get(geru_rt::format::keys::GENERAL_NAME),
        Some(&GeruKvValue::String("Qwen3 — 日本語™".to_string()))
    );

    let mut kv_ansi = std::collections::BTreeMap::new();
    kv_ansi.insert(
        geru_rt::format::keys::GENERAL_NAME.to_string(),
        GeruKvValue::String("evil\x1b[31mmodel".to_string()),
    );
    assert!(
        serialize_kv_table(&kv_ansi).is_err(),
        "control/ANSI sequences must still be rejected in general.name"
    );

    let mut kv_bidi = std::collections::BTreeMap::new();
    kv_bidi.insert(
        geru_rt::format::keys::GENERAL_NAME.to_string(),
        GeruKvValue::String("model\u{202e}name".to_string()),
    );
    assert!(
        serialize_kv_table(&kv_bidi).is_err(),
        "BiDi override characters must still be rejected in general.name"
    );
}
