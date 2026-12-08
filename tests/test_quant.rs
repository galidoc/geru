use geru_rt::quant::{
    f16_to_f32, f32_to_f16, bf16_to_f32, f32_to_bf16,
    BlockQ8_0, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ6K,
    dequantize_row_to_f32, vec_dot_quant_f32,
};
use geru_rt::types::GgmlType;

#[test]
fn test_block_struct_sizes() {
    assert_eq!(std::mem::size_of::<BlockQ8_0>(), 34);
    assert_eq!(std::mem::size_of::<BlockQ4_0>(), 18);
    assert_eq!(std::mem::size_of::<BlockQ4_1>(), 20);
    assert_eq!(std::mem::size_of::<BlockQ4K>(), 144);
    assert_eq!(std::mem::size_of::<BlockQ6K>(), 210);
}

#[test]
fn test_f16_round_trip() {
    let test_values = [
        0.0f32, -0.0f32, 1.0f32, -1.0f32, 0.5f32, -0.5f32,
        65504.0f32, // max f16
        -65504.0f32,
        0.000061035156f32, // min normal f16
        1.5f32, std::f32::consts::PI, -std::f32::consts::E,
    ];

    for &val in &test_values {
        let h = f32_to_f16(val);
        let back = f16_to_f32(h);
        let diff = (val - back).abs();
        let max_err = val.abs() * 0.002 + 1e-6;
        assert!(diff <= max_err, "f16 mismatch for {}: got {}, diff {}", val, back, diff);
    }

    // Test Inf
    let inf_h = f32_to_f16(f32::INFINITY);
    assert_eq!(f16_to_f32(inf_h), f32::INFINITY);

    // Test -Inf
    let neg_inf_h = f32_to_f16(f32::NEG_INFINITY);
    assert_eq!(f16_to_f32(neg_inf_h), f32::NEG_INFINITY);

    // Test NaN
    let nan_h = f32_to_f16(f32::NAN);
    assert!(f16_to_f32(nan_h).is_nan());
}

#[test]
fn test_bf16_round_trip() {
    let test_values = [0.0f32, -0.0f32, 1.0f32, -1.0f32, 100.0f32, 0.001f32, 1e20f32];
    for &val in &test_values {
        let b = f32_to_bf16(val);
        let back = bf16_to_f32(b);
        let diff = (val - back).abs();
        let max_err = val.abs() * 0.01 + 1e-6;
        assert!(diff <= max_err, "bf16 mismatch for {}: got {}", val, back);
    }
}

#[test]
fn test_dequantize_f32_f16_bf16() {
    let cols = 64;
    let ref_f32: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.1) - 3.2).collect();

    // 1. F32
    let mut f32_bytes = Vec::new();
    for &v in &ref_f32 {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out_f32 = vec![0.0f32; cols];
    dequantize_row_to_f32(&f32_bytes, GgmlType::F32, 0, cols, &mut out_f32).unwrap();
    assert_eq!(ref_f32, out_f32);

    // 2. F16
    let mut f16_bytes = Vec::new();
    for &v in &ref_f32 {
        let h = f32_to_f16(v);
        f16_bytes.extend_from_slice(&h.to_le_bytes());
    }
    let mut out_f16 = vec![0.0f32; cols];
    dequantize_row_to_f32(&f16_bytes, GgmlType::F16, 0, cols, &mut out_f16).unwrap();
    for i in 0..cols {
        assert!((ref_f32[i] - out_f16[i]).abs() < 1e-2);
    }

    // 3. BF16
    let mut bf16_bytes = Vec::new();
    for &v in &ref_f32 {
        let b = f32_to_bf16(v);
        bf16_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let mut out_bf16 = vec![0.0f32; cols];
    dequantize_row_to_f32(&bf16_bytes, GgmlType::BF16, 0, cols, &mut out_bf16).unwrap();
    for i in 0..cols {
        assert!((ref_f32[i] - out_bf16[i]).abs() < 5e-2);
    }
}

#[test]
fn test_dequantize_q8_0() {
    let cols = 64; // 2 blocks of 32
    let mut block0_bytes = Vec::new();
    let d0 = f32_to_f16(0.5);
    block0_bytes.extend_from_slice(&d0.to_le_bytes());
    for i in 0..32 {
        block0_bytes.push(i as u8); // 0..31
    }

    let mut block1_bytes = Vec::new();
    let d1 = f32_to_f16(1.0);
    block1_bytes.extend_from_slice(&d1.to_le_bytes());
    for i in 0..32 {
        block1_bytes.push((-10i8 + i as i8) as u8);
    }

    let mut q8_bytes = Vec::new();
    q8_bytes.extend(block0_bytes);
    q8_bytes.extend(block1_bytes);

    let mut out = vec![0.0f32; cols];
    dequantize_row_to_f32(&q8_bytes, GgmlType::Q8_0, 0, cols, &mut out).unwrap();

    // Check block 0: (i as f32) * 0.5
    for i in 0..32 {
        assert!((out[i] - (i as f32 * 0.5)).abs() < 1e-3);
    }
    // Check block 1: (-10 + i) * 1.0
    for i in 0..32 {
        assert!((out[32 + i] - (-10.0 + i as f32)).abs() < 1e-3);
    }
}

#[test]
fn test_dequantize_q4_0() {
    let cols = 32; // 1 block of 32
    let mut q4_bytes = Vec::new();
    let d = f32_to_f16(0.25);
    q4_bytes.extend_from_slice(&d.to_le_bytes());
    // 16 bytes: each byte has low nibble (elem i) and high nibble (elem i + 16)
    for i in 0..16 {
        let low = (i % 16) as u8; // 0..15 -> (low - 8) = -8..+7
        let high = ((15 - i) % 16) as u8;
        q4_bytes.push(low | (high << 4));
    }

    let mut out = vec![0.0f32; cols];
    dequantize_row_to_f32(&q4_bytes, GgmlType::Q4_0, 0, cols, &mut out).unwrap();

    for i in 0..16 {
        let expected_low = (i as f32 - 8.0) * 0.25;
        let expected_high = ((15 - i) as f32 - 8.0) * 0.25;
        assert!((out[i] - expected_low).abs() < 1e-3);
        assert!((out[i + 16] - expected_high).abs() < 1e-3);
    }
}

#[test]
fn test_vec_dot_product() {
    let cols = 64;
    let mut q8_bytes = Vec::new();
    let d = f32_to_f16(1.0);
    for _ in 0..2 {
        q8_bytes.extend_from_slice(&d.to_le_bytes());
        for i in 0..32 {
            q8_bytes.push((i + 1) as u8); // 1..32
        }
    }

    let x: Vec<f32> = vec![1.0; cols];
    let dot = vec_dot_quant_f32(&q8_bytes, GgmlType::Q8_0, &x).unwrap();

    // Sum of 1..32 is (32 * 33) / 2 = 528. Two blocks = 1056.
    assert!((dot - 1056.0).abs() < 1e-2);
}

#[test]
fn test_dequantize_q4_1() {
    let cols = 32;
    let mut q4_1_bytes = Vec::new();
    let d = f32_to_f16(0.5);
    let m = f32_to_f16(-2.0);
    q4_1_bytes.extend_from_slice(&d.to_le_bytes());
    q4_1_bytes.extend_from_slice(&m.to_le_bytes());
    for i in 0..16 {
        let low = (i % 16) as u8;
        let high = ((i + 1) % 16) as u8;
        q4_1_bytes.push(low | (high << 4));
    }

    let mut out = vec![0.0f32; cols];
    dequantize_row_to_f32(&q4_1_bytes, GgmlType::Q4_1, 0, cols, &mut out).unwrap();

    for i in 0..16 {
        let exp_low = (i as f32) * 0.5 - 2.0;
        let exp_high = (((i + 1) % 16) as f32) * 0.5 - 2.0;
        assert!((out[i] - exp_low).abs() < 1e-3);
        assert!((out[i + 16] - exp_high).abs() < 1e-3);
    }
}

#[test]
fn test_dequantize_k_quants() {
    let cols = 256;

    // 1. Q4_K block
    let block_q4k = BlockQ4K {
        d: f32_to_f16(1.0),
        dmin: f32_to_f16(0.5),
        scales: [1u8; 12],
        qs: [0x12u8; 128], // low nibble = 2, high nibble = 1
    };
    let q4k_bytes = unsafe {
        std::slice::from_raw_parts(
            &block_q4k as *const BlockQ4K as *const u8,
            std::mem::size_of::<BlockQ4K>(),
        )
    };
    let mut out_q4k = vec![0.0f32; cols];
    dequantize_row_to_f32(q4k_bytes, GgmlType::Q4_K, 0, cols, &mut out_q4k).unwrap();
    // All 256 elements should be valid finite floats
    for &v in &out_q4k {
        assert!(v.is_finite());
    }

    // 2. Q6_K block
    let block_q6k = BlockQ6K {
        ql: [0x55u8; 128],
        qh: [0x22u8; 64],
        scales: [2i8; 16],
        d: f32_to_f16(0.5),
    };
    let q6k_bytes = unsafe {
        std::slice::from_raw_parts(
            &block_q6k as *const BlockQ6K as *const u8,
            std::mem::size_of::<BlockQ6K>(),
        )
    };
    let mut out_q6k = vec![0.0f32; cols];
    dequantize_row_to_f32(q6k_bytes, GgmlType::Q6_K, 0, cols, &mut out_q6k).unwrap();
    for &v in &out_q6k {
        assert!(v.is_finite());
    }
}

#[test]
fn test_f16_bf16_nan_and_rtne() {
    // 1. BF16 NaN must return 0x7fc0
    let nan_bf16 = f32_to_bf16(f32::NAN);
    assert_eq!(nan_bf16, 0x7fc0);

    // 2. F16 Round to Nearest Even
    // 1.0 in f32 is 0x3f800000.
    // 1.0 + 2^-14 = 1.0 + 0.00006103515625 = 0x3f800800 (tie case between 1.0 and 1.0 + 2^-10)
    // In f32, bit 12 is 1 (0x800 in low 13 bits: 0x1000). Bit 13 is 0 (even).
    // Tie rounds to even -> rounds down to 1.0 (0x3c00).
    let f_tie_even = f32::from_bits(0x3f801000); // bit 13 is 0, bit 12 is 1, lower bits 0 (exact tie to even)
    let h_even = f32_to_f16(f_tie_even);
    assert_eq!(h_even & 1, 0, "Exact tie must round to even (lsb 0)");

    let f_tie_odd = f32::from_bits(0x3f803000); // bit 13 is 1, bit 12 is 1, lower bits 0 (exact tie to odd)
    let h_odd = f32_to_f16(f_tie_odd);
    assert_eq!(h_odd & 1, 0, "Exact tie must round to even (increments to even)");
}

#[test]
fn test_vec_dot_trailing_blocks() {
    // cols = 35 (32 in block 0, 3 in block 1)
    let cols = 35;
    let x = vec![1.0f32; cols];

    // Q8_0: 2 blocks = 68 bytes
    let mut q8_bytes = Vec::new();
    let d = f32_to_f16(1.0);
    for _ in 0..2 {
        q8_bytes.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            q8_bytes.push(2u8); // each item = 2.0
        }
    }
    let dot = vec_dot_quant_f32(&q8_bytes, GgmlType::Q8_0, &x).unwrap();
    // 35 elements * 2.0 * 1.0 = 70.0
    assert!((dot - 70.0).abs() < 1e-2);

    // Q4_0: 2 blocks = 36 bytes
    let mut q4_0_bytes = Vec::new();
    for _ in 0..2 {
        q4_0_bytes.extend_from_slice(&d.to_le_bytes());
        for _ in 0..16 {
            // low nibble: 10 - 8 = 2. high nibble: 10 - 8 = 2
            q4_0_bytes.push(0xAA);
        }
    }
    let dot_q4_0 = vec_dot_quant_f32(&q4_0_bytes, GgmlType::Q4_0, &x).unwrap();
    // 35 elements * 2.0 * 1.0 = 70.0
    assert!((dot_q4_0 - 70.0).abs() < 1e-2);

    // Q4_1: 2 blocks = 40 bytes
    let mut q4_1_bytes = Vec::new();
    let m = f32_to_f16(0.0);
    for _ in 0..2 {
        q4_1_bytes.extend_from_slice(&d.to_le_bytes()); // d = 1.0
        q4_1_bytes.extend_from_slice(&m.to_le_bytes()); // m = 0.0
        for _ in 0..16 {
            // low nibble: 3. high nibble: 3
            q4_1_bytes.push(0x33);
        }
    }
    let dot_q4_1 = vec_dot_quant_f32(&q4_1_bytes, GgmlType::Q4_1, &x).unwrap();
    // 35 elements * 3.0 * 1.0 = 105.0
    assert!((dot_q4_1 - 105.0).abs() < 1e-2);
}

#[test]
fn test_f16_decode_exhaustive_65536_bit_patterns() {
    use geru_rt::embedding::MultiResEmbedding;
    use geru_rt::kernels::{decode_f16_bytes_to_f32, decode_f16_slice_to_f32};

    let all_u16: Vec<u16> = (0u32..=65535).map(|v| v as u16).collect();
    let mut all_bytes = Vec::with_capacity(65536 * 2);
    for &h in &all_u16 {
        all_bytes.extend_from_slice(&h.to_le_bytes());
    }

    let mut out_slice = vec![0.0f32; 65536];
    let mut out_bytes = vec![0.0f32; 65536];
    let mut out_row = vec![0.0f32; 65536];

    decode_f16_slice_to_f32(&all_u16, &mut out_slice);
    decode_f16_bytes_to_f32(&all_bytes, &mut out_bytes);
    dequantize_row_to_f32(&all_bytes, GgmlType::F16, 0, 65536, &mut out_row).unwrap();

    // Verify MultiResEmbedding::dequantize_fp16 as well.
    let emb = MultiResEmbedding {
        fp32: Vec::new(),
        fp16: all_u16.clone(),
        int8: Vec::new(),
        int8_scale: 0.0,
        binary_u64: Vec::new(),
        dim: 65536,
    };
    let out_emb = emb.dequantize_fp16();

    for (idx, &h) in all_u16.iter().enumerate() {
        let is_nan = (h & 0x7fff) > 0x7c00;
        if is_nan {
            assert!(out_slice[idx].is_nan(), "slice NaN failed for 0x{:04x}", h);
            assert!(out_bytes[idx].is_nan(), "bytes NaN failed for 0x{:04x}", h);
            assert!(out_row[idx].is_nan(), "row NaN failed for 0x{:04x}", h);
            assert!(out_emb[idx].is_nan(), "emb NaN failed for 0x{:04x}", h);
        } else {
            let expected_bits = f16_to_f32(h).to_bits();
            assert_eq!(
                out_slice[idx].to_bits(),
                expected_bits,
                "slice mismatch for h=0x{:04x}: got 0x{:08x}, expected 0x{:08x}",
                h,
                out_slice[idx].to_bits(),
                expected_bits
            );
            assert_eq!(
                out_bytes[idx].to_bits(),
                expected_bits,
                "bytes mismatch for h=0x{:04x}",
                h
            );
            assert_eq!(
                out_row[idx].to_bits(),
                expected_bits,
                "row mismatch for h=0x{:04x}",
                h
            );
            assert_eq!(
                out_emb[idx].to_bits(),
                expected_bits,
                "emb mismatch for h=0x{:04x}",
                h
            );
        }
    }
}

fn scalar_ref_dequant_f16(bytes: &[u8], cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])))
        .collect()
}

fn scalar_ref_dequant_q8_0(bytes: &[u8], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cols];
    let n_blocks = cols / 32;
    for b in 0..n_blocks {
        let blk = &bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..32 {
            out[b * 32 + i] = (blk[2 + i] as i8 as f32) * d;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let blk = &bytes[n_blocks * 34..(n_blocks + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..rem {
            out[n_blocks * 32 + i] = (blk[2 + i] as i8 as f32) * d;
        }
    }
    out
}

fn scalar_ref_dequant_q4_0(bytes: &[u8], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cols];
    let n_blocks = cols / 32;
    for b in 0..n_blocks {
        let blk = &bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..16 {
            let v = blk[2 + i];
            out[b * 32 + i] = ((v & 0x0F) as i8 - 8) as f32 * d;
            out[b * 32 + i + 16] = ((v >> 4) as i8 - 8) as f32 * d;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let blk = &bytes[n_blocks * 18..(n_blocks + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut temp = [0.0f32; 32];
        for i in 0..16 {
            let v = blk[2 + i];
            temp[i] = ((v & 0x0F) as i8 - 8) as f32 * d;
            temp[i + 16] = ((v >> 4) as i8 - 8) as f32 * d;
        }
        out[n_blocks * 32..cols].copy_from_slice(&temp[..rem]);
    }
    out
}

fn scalar_ref_dequant_q4_1(bytes: &[u8], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cols];
    let n_blocks = cols / 32;
    for b in 0..n_blocks {
        let blk = &bytes[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        for i in 0..16 {
            let v = blk[4 + i];
            out[b * 32 + i] = ((v & 0x0F) as f32) * d + m;
            out[b * 32 + i + 16] = ((v >> 4) as f32) * d + m;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let blk = &bytes[n_blocks * 20..(n_blocks + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut temp = [0.0f32; 32];
        for i in 0..16 {
            let v = blk[4 + i];
            temp[i] = ((v & 0x0F) as f32) * d + m;
            temp[i + 16] = ((v >> 4) as f32) * d + m;
        }
        out[n_blocks * 32..cols].copy_from_slice(&temp[..rem]);
    }
    out
}

fn scalar_ref_dequant_q4_k_block(bp: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
    let min = f16_to_f32(u16::from_le_bytes([bp[2], bp[3]]));
    let q = &bp[4..16];
    let qs = &bp[16..144];
    let get_sm = |j: usize| -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    };
    let mut is = 0;
    for g in 0..4 {
        let (sc0, m0) = get_sm(is);
        let (sc1, m1) = get_sm(is + 1);
        let d0 = d * (sc0 as f32);
        let min0 = min * (m0 as f32);
        let d1 = d * (sc1 as f32);
        let min1 = min * (m1 as f32);
        let q_sub = &qs[g * 32..(g + 1) * 32];
        let out_base = g * 64;
        for l in 0..32 {
            let v = q_sub[l];
            out[out_base + l] = d0 * ((v & 0x0F) as f32) - min0;
            out[out_base + 32 + l] = d1 * ((v >> 4) as f32) - min1;
        }
        is += 2;
    }
    out
}

fn scalar_ref_dequant_q6_k_block(bp: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let ql = &bp[0..128];
    let qh = &bp[128..192];
    let scales = &bp[192..208];
    let d = f16_to_f32(u16::from_le_bytes([bp[208], bp[209]]));
    for n in 0..2 {
        let ql_offset = n * 64;
        let qh_offset = n * 32;
        let sc_offset = n * 8;
        let out_offset = n * 128;
        for l in 0..32 {
            let is = l / 16;
            let ql0 = ql[ql_offset + l];
            let ql1 = ql[ql_offset + 32 + l];
            let qhv = qh[qh_offset + l];
            let q1 = ((ql0 & 0x0F) | ((qhv & 3) << 4)) as i8 - 32;
            let q2 = ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) as i8 - 32;
            let sc1 = (scales[sc_offset + is] as i8) as f32;
            let sc2 = (scales[sc_offset + is + 2] as i8) as f32;
            let sc3 = (scales[sc_offset + is + 4] as i8) as f32;
            let sc4 = (scales[sc_offset + is + 6] as i8) as f32;
            out[out_offset + l] = d * sc1 * (q1 as f32);
            out[out_offset + l + 32] = d * sc2 * (q2 as f32);
            out[out_offset + l + 64] = d * sc3 * (q3 as f32);
            out[out_offset + l + 96] = d * sc4 * (q4 as f32);
        }
    }
    out
}

#[test]
fn test_dequantize_row_zero_ulp_across_lengths_and_alignment() {
    use geru_rt::kernels::{decode_f16_bytes_to_f32, decode_f16_slice_to_f32};
    use geru_rt::quant::{dequantize_block_q4_k, dequantize_block_q6_k};

    let lengths = [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257, 289, 513];

    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u8
    };

    // Build deterministic non-NaN F16 scales + payload bytes for each format.
    let safe_f16_bytes = |rng: &mut dyn FnMut() -> u8| -> [u8; 2] {
        loop {
            let b0 = rng();
            let b1 = rng();
            let h = u16::from_le_bytes([b0, b1]);
            if (h & 0x7fff) <= 0x7c00 {
                return [b0, b1];
            }
        }
    };

    for &cols in &lengths {
        // 1. F16 (slice + unaligned byte buffer)
        let mut f16_u16 = Vec::with_capacity(cols);
        let mut f16_bytes = vec![0u8; 1]; // 1-byte leading offset to force unaligned load
        for _ in 0..cols {
            let [b0, b1] = safe_f16_bytes(&mut next_u8);
            f16_u16.push(u16::from_le_bytes([b0, b1]));
            f16_bytes.push(b0);
            f16_bytes.push(b1);
        }
        let f16_unaligned = &f16_bytes[1..];
        let ref_f16 = scalar_ref_dequant_f16(f16_unaligned, cols);
        let mut out_f16_row = vec![0.0f32; cols];
        let mut out_f16_slice = vec![0.0f32; cols];
        let mut out_f16_bytes = vec![0.0f32; cols];
        dequantize_row_to_f32(f16_unaligned, GgmlType::F16, 0, cols, &mut out_f16_row).unwrap();
        decode_f16_slice_to_f32(&f16_u16, &mut out_f16_slice);
        decode_f16_bytes_to_f32(f16_unaligned, &mut out_f16_bytes);
        for i in 0..cols {
            assert_eq!(out_f16_row[i].to_bits(), ref_f16[i].to_bits(), "F16 row cols={} idx={}", cols, i);
            assert_eq!(out_f16_slice[i].to_bits(), ref_f16[i].to_bits(), "F16 slice cols={} idx={}", cols, i);
            assert_eq!(out_f16_bytes[i].to_bits(), ref_f16[i].to_bits(), "F16 bytes cols={} idx={}", cols, i);
        }

        // 2. Q8_0 (with 1-byte unaligned prefix)
        let n_b32 = cols.div_ceil(32);
        let mut q8_bytes = vec![0u8; 1 + n_b32 * 34];
        for b in 0..n_b32 {
            let [s0, s1] = safe_f16_bytes(&mut next_u8);
            q8_bytes[1 + b * 34] = s0;
            q8_bytes[1 + b * 34 + 1] = s1;
            for k in 0..32 {
                q8_bytes[1 + b * 34 + 2 + k] = next_u8();
            }
        }
        let q8_slice = &q8_bytes[1..];
        let ref_q8 = scalar_ref_dequant_q8_0(q8_slice, cols);
        let mut out_q8 = vec![0.0f32; cols];
        dequantize_row_to_f32(q8_slice, GgmlType::Q8_0, 0, cols, &mut out_q8).unwrap();
        for i in 0..cols {
            assert_eq!(out_q8[i].to_bits(), ref_q8[i].to_bits(), "Q8_0 cols={} idx={}", cols, i);
        }

        // 3. Q4_0
        let mut q4_0_bytes = vec![0u8; 1 + n_b32 * 18];
        for b in 0..n_b32 {
            let [s0, s1] = safe_f16_bytes(&mut next_u8);
            q4_0_bytes[1 + b * 18] = s0;
            q4_0_bytes[1 + b * 18 + 1] = s1;
            for k in 0..16 {
                q4_0_bytes[1 + b * 18 + 2 + k] = next_u8();
            }
        }
        let q4_0_slice = &q4_0_bytes[1..];
        let ref_q4_0 = scalar_ref_dequant_q4_0(q4_0_slice, cols);
        let mut out_q4_0 = vec![0.0f32; cols];
        dequantize_row_to_f32(q4_0_slice, GgmlType::Q4_0, 0, cols, &mut out_q4_0).unwrap();
        for i in 0..cols {
            assert_eq!(out_q4_0[i].to_bits(), ref_q4_0[i].to_bits(), "Q4_0 cols={} idx={}", cols, i);
        }

        // 4. Q4_1
        let mut q4_1_bytes = vec![0u8; 1 + n_b32 * 20];
        for b in 0..n_b32 {
            let [d0, d1] = safe_f16_bytes(&mut next_u8);
            let [m0, m1] = safe_f16_bytes(&mut next_u8);
            q4_1_bytes[1 + b * 20] = d0;
            q4_1_bytes[1 + b * 20 + 1] = d1;
            q4_1_bytes[1 + b * 20 + 2] = m0;
            q4_1_bytes[1 + b * 20 + 3] = m1;
            for k in 0..16 {
                q4_1_bytes[1 + b * 20 + 4 + k] = next_u8();
            }
        }
        let q4_1_slice = &q4_1_bytes[1..];
        let ref_q4_1 = scalar_ref_dequant_q4_1(q4_1_slice, cols);
        let mut out_q4_1 = vec![0.0f32; cols];
        dequantize_row_to_f32(q4_1_slice, GgmlType::Q4_1, 0, cols, &mut out_q4_1).unwrap();
        for i in 0..cols {
            assert_eq!(out_q4_1[i].to_bits(), ref_q4_1[i].to_bits(), "Q4_1 cols={} idx={}", cols, i);
        }

        // 5. Q4_K
        let n_b256 = cols.div_ceil(256);
        let mut q4_k_bytes = vec![0u8; 1 + n_b256 * 144];
        for b in 0..n_b256 {
            let [d0, d1] = safe_f16_bytes(&mut next_u8);
            let [m0, m1] = safe_f16_bytes(&mut next_u8);
            let off = 1 + b * 144;
            q4_k_bytes[off] = d0;
            q4_k_bytes[off + 1] = d1;
            q4_k_bytes[off + 2] = m0;
            q4_k_bytes[off + 3] = m1;
            for k in 4..144 {
                q4_k_bytes[off + k] = next_u8();
            }
        }
        let q4_k_slice = &q4_k_bytes[1..];
        let mut out_q4_k = vec![0.0f32; cols];
        dequantize_row_to_f32(q4_k_slice, GgmlType::Q4_K, 0, cols, &mut out_q4_k).unwrap();
        for b in 0..n_b256 {
            let bp = &q4_k_slice[b * 144..(b + 1) * 144];
            let ref_blk = scalar_ref_dequant_q4_k_block(bp);
            let block = BlockQ4K::from_slice(bp);
            let mut blk_out = [0.0f32; 256];
            dequantize_block_q4_k(&block, &mut blk_out);
            let count = (cols - b * 256).min(256);
            for k in 0..count {
                assert_eq!(out_q4_k[b * 256 + k].to_bits(), ref_blk[k].to_bits(), "Q4_K row cols={} b={} k={}", cols, b, k);
                assert_eq!(blk_out[k].to_bits(), ref_blk[k].to_bits(), "Q4_K blk cols={} b={} k={}", cols, b, k);
            }
        }

        // 6. Q6_K
        let mut q6_k_bytes = vec![0u8; 1 + n_b256 * 210];
        for b in 0..n_b256 {
            let off = 1 + b * 210;
            for k in 0..208 {
                q6_k_bytes[off + k] = next_u8();
            }
            let [d0, d1] = safe_f16_bytes(&mut next_u8);
            q6_k_bytes[off + 208] = d0;
            q6_k_bytes[off + 209] = d1;
        }
        let q6_k_slice = &q6_k_bytes[1..];
        let mut out_q6_k = vec![0.0f32; cols];
        dequantize_row_to_f32(q6_k_slice, GgmlType::Q6_K, 0, cols, &mut out_q6_k).unwrap();
        for b in 0..n_b256 {
            let bp = &q6_k_slice[b * 210..(b + 1) * 210];
            let ref_blk = scalar_ref_dequant_q6_k_block(bp);
            let block = BlockQ6K::from_slice(bp);
            let mut blk_out = [0.0f32; 256];
            dequantize_block_q6_k(&block, &mut blk_out);
            let count = (cols - b * 256).min(256);
            for k in 0..count {
                assert_eq!(out_q6_k[b * 256 + k].to_bits(), ref_blk[k].to_bits(), "Q6_K row cols={} b={} k={}", cols, b, k);
                assert_eq!(blk_out[k].to_bits(), ref_blk[k].to_bits(), "Q6_K blk cols={} b={} k={}", cols, b, k);
            }
        }
    }
}

#[ignore]
#[test]
fn bench_f16_q8_0_dequant_and_requant_throughput() {
    use geru_rt::requant::requant_16bit_tensor_into;
    use std::hint::black_box;
    use std::time::Instant;

    let cols = 4096usize;
    let iters = 20_000usize;
    let mut out = vec![0.0f32; cols];

    // 1. F16 row dequant (4096 elems)
    let f16_bytes: Vec<u8> = (0..cols)
        .flat_map(|i| f32_to_f16((i as f32) * 0.01 - 20.0).to_le_bytes())
        .collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        for (i, d) in out.iter_mut().enumerate() {
            *d = f16_to_f32(u16::from_le_bytes([f16_bytes[i * 2], f16_bytes[i * 2 + 1]]));
        }
        black_box(&out);
    }
    let f16_scalar_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..iters {
        dequantize_row_to_f32(&f16_bytes, GgmlType::F16, 0, cols, &mut out).unwrap();
        black_box(&out);
    }
    let f16_simd_s = t1.elapsed().as_secs_f64();

    // 2. Q8_0 row dequant (4096 elems = 128 blocks)
    let n_b = cols / 32;
    let mut q8_bytes = Vec::with_capacity(n_b * 34);
    for b in 0..n_b {
        q8_bytes.extend_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for k in 0..32 {
            q8_bytes.push(((b + k) % 127) as u8);
        }
    }
    let t2 = Instant::now();
    for _ in 0..iters {
        for b in 0..n_b {
            let blk = &q8_bytes[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let sub = &mut out[b * 32..(b + 1) * 32];
            for i in 0..32 {
                sub[i] = (blk[2 + i] as i8 as f32) * d;
            }
        }
        black_box(&out);
    }
    let q8_scalar_s = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    for _ in 0..iters {
        dequantize_row_to_f32(&q8_bytes, GgmlType::Q8_0, 0, cols, &mut out).unwrap();
        black_box(&out);
    }
    let q8_simd_s = t3.elapsed().as_secs_f64();

    // 3. Requant F16 -> Q8_0 (1024 x 4096 tensor, 12 threads)
    let rq_rows = 1024usize;
    let mut rq_src = Vec::with_capacity(rq_rows * cols * 2);
    for _ in 0..rq_rows {
        rq_src.extend_from_slice(&f16_bytes);
    }
    let mut rq_dst = vec![0u8; rq_rows * n_b * 34];
    let t4 = Instant::now();
    requant_16bit_tensor_into(&rq_src, GgmlType::F16, cols, rq_rows, 12, &mut rq_dst).unwrap();
    let rq_s = t4.elapsed().as_secs_f64();

    let f16_elems = (cols * iters) as f64;
    println!(
        "[MICROBENCH] F16  4096-elem dequant: scalar={:.2} Gelem/s ({:.2} ms) vs F16C={:.2} Gelem/s ({:.2} ms) -> {:.2}x",
        f16_elems / f16_scalar_s / 1e9,
        f16_scalar_s * 1e3,
        f16_elems / f16_simd_s / 1e9,
        f16_simd_s * 1e3,
        f16_scalar_s / f16_simd_s
    );
    println!(
        "[MICROBENCH] Q8_0 4096-elem dequant: scalar={:.2} Gelem/s ({:.2} ms) vs F16C+AVX2={:.2} Gelem/s ({:.2} ms) -> {:.2}x",
        f16_elems / q8_scalar_s / 1e9,
        q8_scalar_s * 1e3,
        f16_elems / q8_simd_s / 1e9,
        q8_simd_s * 1e3,
        q8_scalar_s / q8_simd_s
    );
    println!(
        "[MICROBENCH] Requant F16->Q8_0 (1024x4096, 12T): {:.2} ms ({:.2} GB/s dst)",
        rq_s * 1e3,
        (rq_dst.len() as f64) / rq_s / 1e9
    );
}
