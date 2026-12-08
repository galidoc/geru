use std::collections::HashMap;
use geru_rt::gguf::{GgufMetadata, GgufValue};
use geru_rt::tokenizer::{
    GgufTokenizer, TokenizerModel, PreTokenizerType,
    bytes_to_unicode, unicode_to_bytes,
    bytes_to_unicode_str, unicode_str_to_bytes,
    gpt2_pre_tokenize,
    TOKEN_EOS_QWEN, TOKEN_IM_START, TOKEN_IM_END,
};

#[test]
fn test_fallback_tokenizer_when_metadata_empty() {
    let metadata = GgufMetadata::default();
    let tok = GgufTokenizer::from_metadata(&metadata).expect("Fallback tokenizer must succeed");

    assert!(tok.is_fallback);
    assert_eq!(tok.model_family, TokenizerModel::Fallback);
    assert_eq!(tok.eos_token_id, 151643);

    // Encode plain text
    let text = "Hello world";
    let encoded = tok.encode(text, true);

    // Last token must be EOS
    assert_eq!(encoded.last().copied(), Some(151643));

    // Decode back
    let decoded = tok.decode(&encoded);
    assert_eq!(decoded, format!("{}{}", text, TOKEN_EOS_QWEN));
}

#[test]
fn test_special_token_splitting_and_preservation() {
    let metadata = GgufMetadata::default();
    let tok = GgufTokenizer::from_metadata(&metadata).unwrap();

    let prompt = format!(
        "{}system\nYou are helpful{}user\nHello!{}",
        TOKEN_IM_START, TOKEN_IM_END, TOKEN_EOS_QWEN
    );

    let encoded = tok.encode(&prompt, false);

    // Must find the IDs of the special tokens
    assert!(encoded.contains(&151644)); // <|im_start|>
    assert!(encoded.contains(&151645)); // <|im_end|>
    assert!(encoded.contains(&151643)); // <|endoftext|>

    // Decode back
    let decoded = tok.decode(&encoded);
    assert_eq!(decoded, prompt);
}

#[test]
fn test_synthetic_bpe_merges() {
    let mut values = HashMap::new();
    let tokens = vec![
        "t".to_string(),
        "h".to_string(),
        "e".to_string(),
        "th".to_string(),
        "the".to_string(),
        TOKEN_EOS_QWEN.to_string(),
    ];
    let merges = vec![
        "t h".to_string(),  // rank 0: t + h -> th
        "th e".to_string(), // rank 1: th + e -> the
    ];

    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufValue::Array(merges.into_iter().map(GgufValue::String).collect()),
    );
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(5));

    let metadata = GgufMetadata { values };
    let tok = GgufTokenizer::from_metadata(&metadata).unwrap();
    assert!(!tok.is_fallback);

    let encoded = tok.encode("the", true);
    // "the" should merge to token ID 4, followed by EOS (ID 5)
    assert_eq!(encoded, vec![4, 5]);

    let decoded = tok.decode(&encoded);
    assert_eq!(decoded, format!("the{}", TOKEN_EOS_QWEN));
}

#[test]
fn test_bytes_to_unicode_bijection() {
    let b2u = bytes_to_unicode();
    let u2b = unicode_to_bytes();

    // Exactly 256 unique mappings
    assert_eq!(b2u.len(), 256);
    assert_eq!(u2b.len(), 256);

    // Check bijection invariant: u2b[b2u[b]] == b
    for b in 0..=255u8 {
        let ch = b2u.get(&b).copied().expect("All 256 bytes must have mapping");
        let rev = u2b.get(&ch).copied().expect("All mapped chars must reverse");
        assert_eq!(b, rev, "Bijection failed for byte {}", b);
    }

    // Specific standard GPT-2 / Qwen character points
    assert_eq!(*b2u.get(&0x20).unwrap(), 'Ġ');  // 0x20 (space) -> 'Ġ' (\u{0120})
    assert_eq!(*b2u.get(&0x0A).unwrap(), 'Ċ');  // 0x0A (newline) -> 'Ċ' (\u{010A})
    assert_eq!(*b2u.get(&0x09).unwrap(), 'ĉ');  // 0x09 (tab) -> 'ĉ' (\u{0109})
    assert_eq!(*b2u.get(&b'a').unwrap(), 'a');  // Printable ASCII directly maps
    assert_eq!(*b2u.get(&b'Z').unwrap(), 'Z');
    assert_eq!(*b2u.get(&b'0').unwrap(), '0');

    // Round-trip arbitrary byte slices
    let raw_test_bytes = vec![
        0x00, 0x01, 0x0A, 0x0D, 0x20, 0x41, 0x7E, 0x7F, 0x80, 0x9F, 0xA0, 0xC3, 0xA9, 0xFF,
    ];
    let encoded_str = bytes_to_unicode_str(&raw_test_bytes);
    let decoded_bytes = unicode_str_to_bytes(&encoded_str);
    assert_eq!(raw_test_bytes, decoded_bytes);
}

#[test]
fn test_gpt2_qwen_pre_tokenization_leading_whitespace() {
    // 1. Basic word splitting with leading whitespace
    let chunks = gpt2_pre_tokenize("Hello world", PreTokenizerType::Default);
    assert_eq!(chunks, vec!["Hello", " world"]);

    // 2. Contractions
    let text = "It's a test! Don't panic...";
    let chunks = gpt2_pre_tokenize(text, PreTokenizerType::Default);
    assert_eq!(
        chunks,
        vec!["It", "'s", " a", " test", "!", " Don", "'t", " panic", "..."]
    );

    // 3. Numbers and punctuation
    let text_nums = "Count: 123 456";
    let chunks_nums = gpt2_pre_tokenize(text_nums, PreTokenizerType::Default);
    assert_eq!(chunks_nums, vec!["Count", ":", " 123", " 456"]);

    // 4. Consecutive spaces split via \s+(?!\S) then attached leading whitespace
    let text_spaces = "hello   world";
    let chunks_spaces = gpt2_pre_tokenize(text_spaces, PreTokenizerType::Default);
    assert_eq!(chunks_spaces, vec!["hello", "  ", " world"]);

    // 5. Qwen2 digit splitting: individual numeric digits (\p{N})
    let qwen_nums = gpt2_pre_tokenize("Count: 123 456", PreTokenizerType::Qwen2);
    assert_eq!(qwen_nums, vec!["Count", ":", " ", "1", "2", "3", " ", "4", "5", "6"]);

    // 6. Qwen2 non-letter/non-digit prefix attachment [^\r\n\p{L}\p{N}]?\p{L}+
    let qwen_prefix = gpt2_pre_tokenize("snake_case_identifier", PreTokenizerType::Qwen2);
    assert_eq!(qwen_prefix, vec!["snake", "_case", "_identifier"]);

    let qwen_query = gpt2_pre_tokenize("Query:What is the capital", PreTokenizerType::Qwen2);
    assert_eq!(qwen_query, vec!["Query", ":What", " is", " the", " capital"]);

    // 7. Qwen2 trailing newlines absorption in punctuation ?[^\s\p{L}\p{N}]+[\r\n]*
    let qwen_newlines = gpt2_pre_tokenize("{\n", PreTokenizerType::Qwen2);
    assert_eq!(qwen_newlines, vec!["{\n"]);

    let qwen_leading = gpt2_pre_tokenize("   Leading", PreTokenizerType::Qwen2);
    assert_eq!(qwen_leading, vec!["  ", " Leading"]);
}

#[test]
fn test_gpt2_qwen_byte_encoded_bpe_encoding_and_decoding() {
    let mut values = HashMap::new();
    values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("gpt2".to_string()),
    );

    // Standard vocabulary with byte-encoded token for " world" -> "Ġworld"
    let tokens = vec![
        "Hello".to_string(),       // ID 0
        "Ġworld".to_string(),      // ID 1
        TOKEN_EOS_QWEN.to_string(), // ID 2
    ];
    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));

    let metadata = GgufMetadata { values };
    let tok = GgufTokenizer::from_metadata(&metadata).expect("Tokenizer creation should succeed");

    assert_eq!(tok.model_family, TokenizerModel::Gpt2);

    // "Hello world" -> chunks: ["Hello", " world"]
    // "Hello" matches ID 0
    // " world" -> bytes_to_unicode_str(" world") = "Ġworld" -> matches ID 1
    let encoded = tok.encode("Hello world", true);
    assert_eq!(encoded, vec![0, 1, 2]);

    // Decoding [0, 1] without EOS
    let decoded = tok.decode(&encoded[0..2]);
    assert_eq!(decoded, "Hello world");

    // Decoding with EOS
    let decoded_with_eos = tok.decode(&encoded);
    assert_eq!(decoded_with_eos, format!("Hello world{}", TOKEN_EOS_QWEN));
}

#[test]
fn test_dynamic_special_tokens() {
    let mut values = HashMap::new();
    let tokens = vec![
        "Hello".to_string(),               // 0
        "Ġworld".to_string(),              // 1
        "<|custom_ctrl|>".to_string(),     // 2 (Special token via token_type)
        "[CLS]".to_string(),               // 3 (Special token via bracket matching)
        "[SEP]".to_string(),               // 4 (Special token via bracket matching)
        "<s>".to_string(),                 // 5
        "</s>".to_string(),                // 6
        TOKEN_EOS_QWEN.to_string(),         // 7
    ];
    let token_types = vec![
        1u32, 1, 3, 3, 3, 3, 3, 3, // 3 = Control/special token
    ];

    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert(
        "tokenizer.ggml.token_type".to_string(),
        GgufValue::Array(token_types.into_iter().map(GgufValue::U32).collect()),
    );
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(7));

    let metadata = GgufMetadata { values };
    let tok = GgufTokenizer::from_metadata(&metadata).expect("Metadata parse must succeed");

    // Verify all special tokens are discovered
    assert!(tok.special_tokens.contains(&"<|custom_ctrl|>".to_string()));
    assert!(tok.special_tokens.contains(&"[CLS]".to_string()));
    assert!(tok.special_tokens.contains(&"[SEP]".to_string()));
    assert!(tok.special_tokens.contains(&"<s>".to_string()));
    assert!(tok.special_tokens.contains(&"</s>".to_string()));
    assert!(tok.special_tokens.contains(&TOKEN_EOS_QWEN.to_string()));

    // Encode text containing interspersed special tokens
    let text = "<s>Hello [CLS]<|custom_ctrl|> world</s>";
    let encoded = tok.encode(text, false);

    // Verify special token IDs are preserved atomically
    assert!(encoded.contains(&2)); // <|custom_ctrl|>
    assert!(encoded.contains(&3)); // [CLS]
    assert!(encoded.contains(&5)); // <s>
    assert!(encoded.contains(&6)); // </s>

    // Round-trip decoding should preserve the special tokens intact
    let decoded = tok.decode(&encoded);
    assert!(decoded.contains("<|custom_ctrl|>"));
    assert!(decoded.contains("[CLS]"));
    assert!(decoded.contains("<s>"));
    assert!(decoded.contains("</s>"));
}

#[test]
fn test_sentencepiece_and_wordpiece_dispatch() {
    // 1. SentencePiece Dispatch (LLaMA style with ' ' / \u{2581})
    let mut spm_values = HashMap::new();
    spm_values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    let spm_tokens = vec![
        "<unk>".to_string(),          // 0
        "<s>".to_string(),            // 1
        "</s>".to_string(),           // 2
        "Hello".to_string(),          // 3
        "\u{2581}world".to_string(),  // 4 (" world")
    ];
    spm_values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(spm_tokens.into_iter().map(GgufValue::String).collect()),
    );
    spm_values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));

    let spm_tok = GgufTokenizer::from_metadata(&GgufMetadata { values: spm_values }).unwrap();
    assert_eq!(spm_tok.model_family, TokenizerModel::SentencePiece);

    let spm_encoded = spm_tok.encode("Hello world", false);
    assert_eq!(spm_encoded, vec![3, 4]);
    let spm_decoded = spm_tok.decode(&spm_encoded);
    assert_eq!(spm_decoded, "Hello world");

    // 2. WordPiece Dispatch (BERT style with '##')
    let mut wp_values = HashMap::new();
    wp_values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("bert".to_string()),
    );
    let wp_tokens = vec![
        "[UNK]".to_string(),   // 0
        "[CLS]".to_string(),   // 1
        "[SEP]".to_string(),   // 2
        "play".to_string(),    // 3
        "##ing".to_string(),   // 4
    ];
    wp_values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(wp_tokens.into_iter().map(GgufValue::String).collect()),
    );
    wp_values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));

    let wp_tok = GgufTokenizer::from_metadata(&GgufMetadata { values: wp_values }).unwrap();
    assert_eq!(wp_tok.model_family, TokenizerModel::WordPiece);

    let wp_encoded = wp_tok.encode("playing", false);
    assert_eq!(wp_encoded, vec![3, 4]);
    let wp_decoded = wp_tok.decode(&wp_encoded);
    assert_eq!(wp_decoded, "playing");
}

#[test]
fn test_prompt_formatters() {
    // 1. Asymmetric query
    let query_str = GgufTokenizer::format_query("retrieve legal notes", "patent claim 1");
    assert_eq!(
        query_str,
        "Instruct: retrieve legal notes\nQuery:patent claim 1<|endoftext|>"
    );

    // 2. GERu document anchor
    let doc_str = GgufTokenizer::format_document_geru("This is a patent document.");
    assert_eq!(doc_str, "- This is a patent document.<|endoftext|>");

    // 3. Rerank prompt
    let rerank_str = GgufTokenizer::format_rerank_prompt("system rule", "query 1", "doc 1");
    assert!(rerank_str.contains("<|im_start|>system\nsystem rule<|im_end|>"));
    assert!(rerank_str.contains("<|im_start|>user\nQuery: query 1\nDocument: doc 1<|im_end|>"));
    assert!(rerank_str.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn test_add_bos_token_behavior() {
    let mut values = HashMap::new();
    let tokens = vec![
        "<s>".to_string(),          // 0
        "</s>".to_string(),         // 1
        "hello".to_string(),        // 2
    ];
    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(0));
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(1));
    values.insert("tokenizer.ggml.add_bos_token".to_string(), GgufValue::Bool(true));

    let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
    assert!(tok.add_bos_token);
    assert_eq!(tok.bos_token_id, Some(0));

    // Encoding "hello" with add_eos = true should produce [0, 2, 1]
    let enc = tok.encode("hello", true);
    assert_eq!(enc, vec![0, 2, 1]);

    // If input already starts with <s>, it should not duplicate <s>
    let enc_already_bos = tok.encode("<s>hello", false);
    assert_eq!(enc_already_bos, vec![0, 2]);

    // Empty text with add_bos_token = true and add_eos = false -> vec![0]
    let enc_empty = tok.encode("", false);
    assert_eq!(enc_empty, vec![0]);
}

#[test]
fn test_sentencepiece_scores_merge_derivation() {
    let mut values = HashMap::new();
    values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    // Tokens without merges, but with scores
    let tokens = vec![
        "<unk>".to_string(),          // 0
        "<s>".to_string(),            // 1
        "</s>".to_string(),           // 2
        "f".to_string(),              // 3
        "o".to_string(),              // 4
        "fo".to_string(),             // 5 (f + o, score 10.0)
        "foo".to_string(),            // 6 (fo + o, score 20.0)
    ];
    let scores = vec![
        0.0f32, // <unk>
        0.0,    // <s>
        0.0,    // </s>
        1.0,    // f
        1.0,    // o
        10.0,   // fo
        20.0,   // foo
    ];

    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert(
        "tokenizer.ggml.scores".to_string(),
        GgufValue::Array(scores.into_iter().map(GgufValue::F32).collect()),
    );
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));

    let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
    assert_eq!(tok.model_family, TokenizerModel::SentencePiece);
    // SPM merge priorities load as per-token `spm_scores` (llama
    // `llm_tokenizer_spm` semantics), NOT as a pair-rank table.
    assert!(!tok.spm_scores.is_empty());
    assert!(tok.bpe_ranks.is_empty());

    // "foo" should merge to token ID 6
    let enc = tok.encode("foo", false);
    assert_eq!(enc, vec![6]);
}

#[test]
fn test_nfc_kana_dakuten_and_singletons() {
    use geru_rt::tokenizer::normalize_nfc;

    // Japanese Kana NFD (base + U+3099 / U+309A) -> precomposed NFC
    assert_eq!(normalize_nfc("か\u{3099}").as_ref(), "が");
    assert_eq!(normalize_nfc("ハ\u{309A}ソコン").as_ref(), "パソコン");
    assert_eq!(normalize_nfc("ウ\u{3099}ィキペテ\u{3099}ィア").as_ref(), "ヴィキペディア");

    // Singleton canonical decompositions (U+2126 OHM, U+212B ANGSTROM)
    assert_eq!(normalize_nfc("100\u{2126}").as_ref(), "100Ω");
    assert_eq!(normalize_nfc("10\u{212B}").as_ref(), "10Å");
}

#[test]
fn test_qwen2_roman_numeral_nl_splits_as_single_number() {
    // Unicode Letter_Number (Nl) like Roman numerals Ⅰ (U+2160), Ⅱ (U+2161), Ⅲ (U+2162)
    // have General_Category = Nl (\p{N}, NOT \p{L}), so Qwen2 pre-tokenization must
    // split each Roman numeral individually under the `\p{N}` single-digit rule.
    let chunks = gpt2_pre_tokenize("Phase ⅠⅡⅢabc", PreTokenizerType::Qwen2);
    assert_eq!(chunks, vec!["Phase", " ", "Ⅰ", "Ⅱ", "Ⅲ", "abc"]);
}

#[test]
fn test_encode_batch_parallel_deterministic_parity() {
    let metadata = GgufMetadata::default();
    let tok = GgufTokenizer::from_metadata(&metadata).expect("Fallback tokenizer");

    let sample_docs: Vec<String> = (0..37)
        .map(|i| {
            format!(
                "{}doc #{i}: Café क\u{3099} 100\u{2126} Phase ⅠⅡⅢ — parallel BPE stress test {}{}",
                if i % 3 == 0 { TOKEN_IM_START } else { "" },
                "alpha beta gamma ".repeat((i % 7) + 1),
                if i % 3 == 0 { TOKEN_IM_END } else { "" },
            )
        })
        .collect();
    let refs: Vec<&str> = sample_docs.iter().map(String::as_str).collect();

    for &add_eos in &[false, true] {
        let expected: Vec<Vec<u32>> = refs.iter().map(|t| tok.encode(t, add_eos)).collect();

        // Short batch (< 4) sequential fast path
        let short_got = tok.encode_batch(&refs[..3], add_eos, 8).unwrap();
        assert_eq!(short_got, expected[..3]);

        // Threshold boundary (= 4) and full ragged batch (37 docs) across thread counts
        let boundary_got = tok.encode_batch(&refs[..4], add_eos, 8).unwrap();
        assert_eq!(boundary_got, expected[..4]);

        for &threads in &[1usize, 2, 4, 8] {
            let got = tok.encode_batch(&refs, add_eos, threads).unwrap();
            assert_eq!(got, expected, "mismatch for threads={threads}, add_eos={add_eos}");
        }
    }
}

#[test]
fn test_tokenizer_security_wordpiece_cap_empty_special_and_encode_ordinary() {
    let mut values = HashMap::new();
    values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("bert".to_string()),
    );
    let wp_tokens = vec![
        "[PAD]".to_string(),
        "[UNK]".to_string(),
        "hello".to_string(),
        "".to_string(), // empty special token entry must be filtered safely
        "<|im_start|>".to_string(),
        "<|im_end|>".to_string(),
    ];
    let wp_types = vec![3i32, 3, 1, 3, 3, 3];
    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(wp_tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert(
        "tokenizer.ggml.token_type".to_string(),
        GgufValue::Array(wp_types.into_iter().map(GgufValue::I32).collect()),
    );
    values.insert("tokenizer.ggml.unk_token_id".to_string(), GgufValue::U32(1));
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(5));

    let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();

    // 1. Empty special tokens must never cause infinite loops in split_special_tokens
    let segs = tok.split_special_tokens("hello <|im_start|> world");
    assert!(segs.iter().any(|&(is_sp, s)| is_sp && s == "<|im_start|>"));

    // 2. WordPiece words > 200 chars must immediately map to [UNK] (id 1)
    let huge_word = "a".repeat(250);
    assert_eq!(tok.encode(&huge_word, false), vec![1]);

    // 3. encode_ordinary must NOT emit special token IDs (4 or 5) for literal delimiter text
    let ordinary_ids = tok.encode_ordinary("<|im_start|>hello<|im_end|>", false);
    assert!(!ordinary_ids.contains(&4));
    assert!(!ordinary_ids.contains(&5));
}

#[test]
fn test_tokenizer_special_split_linear_oob_decode_and_nan_scores() {
    // 1. Many special tokens over long text without matches must run fast & match cleanly,
    // and decode() must ignore OOB token IDs in O(1).
    let mut values = HashMap::new();
    values.insert(
        "tokenizer.ggml.model".to_string(),
        GgufValue::String("llama".to_string()),
    );
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut types = vec![3i32, 3, 3];
    let mut scores = vec![0.0f32, 0.0, 0.0];
    for i in 0..128 {
        tokens.push(format!("<|special_tok_{i}|>"));
        types.push(3);
        scores.push(if i == 5 { f32::NAN } else { -(i as f32) });
    }
    values.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    values.insert(
        "tokenizer.ggml.token_type".to_string(),
        GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
    );
    values.insert(
        "tokenizer.ggml.scores".to_string(),
        GgufValue::Array(scores.into_iter().map(GgufValue::F32).collect()),
    );
    values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));

    let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();
    let long_input = format!(
        "{}<|special_tok_99|>{}",
        "plain_text_prefix_".repeat(500),
        "tail_text_".repeat(500)
    );
    let segs = tok.split_special_tokens(&long_input);
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[1], (true, "<|special_tok_99|>"));

    assert_eq!(tok.decode(&[u32::MAX, 999_999, 1]), "<s>");
}

#[test]
fn test_encode_ordinary_blocks_special_tokens_across_all_families() {
    // 1. WordPiece with whitespace-delimited special tokens (`[SEP]`, `<|im_end|>`, `<|im_start|>`)
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".to_string(), GgufValue::String("bert".to_string()));
        let tokens = vec![
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "<|im_start|>", "<|im_end|>",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        let types = vec![3i32, 3, 3, 3, 1, 3, 3];
        values.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert("tokenizer.ggml.unk_token_id".to_string(), GgufValue::U32(1));
        values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(6));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();

        let ordinary = tok.encode_ordinary("hello <|im_start|> [SEP] <|im_end|>", false);
        assert!(ordinary.contains(&4));
        assert!(!ordinary.contains(&3), "WordPiece encode_ordinary leaked [SEP]");
        assert!(!ordinary.contains(&5), "WordPiece encode_ordinary leaked <|im_start|>");
        assert!(!ordinary.contains(&6), "WordPiece encode_ordinary leaked <|im_end|>");

        let privileged = tok.encode("hello <|im_start|> [SEP] <|im_end|>", false);
        assert!(privileged.contains(&3) && privileged.contains(&5) && privileged.contains(&6));
    }

    // 2. SentencePiece with mergeable special tokens (`</s>`)
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".to_string(), GgufValue::String("llama".to_string()));
        let tokens = vec!["<unk>", "<s>", "</s>", "<", "/", "s", ">", "hi"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let types = vec![3i32, 3, 3, 1, 1, 1, 1, 1];
        let scores = vec![0.0f32, 0.0, 100.0, -1.0, -1.0, -1.0, -1.0, -1.0];
        values.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert(
            "tokenizer.ggml.scores".to_string(),
            GgufValue::Array(scores.into_iter().map(GgufValue::F32).collect()),
        );
        values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(2));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();

        let ordinary = tok.encode_ordinary("</s>hi", false);
        assert!(!ordinary.contains(&2), "SPM encode_ordinary leaked </s>");
        assert!(tok.encode("</s>hi", false).contains(&2));
    }

    // 3. Fallback & GPT-2 BPE
    {
        let mut values = HashMap::new();
        values.insert("tokenizer.ggml.model".to_string(), GgufValue::String("gpt2".to_string()));
        let mut tokens: Vec<String> = (0u8..=127u8).map(|b| (b as char).to_string()).collect();
        let im_start_id = tokens.len() as u32;
        tokens.push("<|im_start|>".to_string());
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".to_string());
        let mut types = vec![1i32; 128];
        types.extend([3, 3]);
        values.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        );
        values.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        values.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(im_end_id));
        let tok = GgufTokenizer::from_metadata(&GgufMetadata { values }).unwrap();

        let ordinary = tok.encode_ordinary("<|im_start|>hi<|im_end|>", false);
        assert!(!ordinary.contains(&im_start_id));
        assert!(!ordinary.contains(&im_end_id));
        let privileged = tok.encode("<|im_start|>hi<|im_end|>", false);
        assert!(privileged.contains(&im_start_id) && privileged.contains(&im_end_id));

        let fb = GgufTokenizer::from_metadata(&GgufMetadata {
            values: HashMap::new(),
        })
        .unwrap();
        let fb_ord = fb.encode_ordinary("<|im_start|>abc<|im_end|>", false);
        assert!(!fb_ord.contains(&151644));
        assert!(!fb_ord.contains(&151645));
        let fb_priv = fb.encode("<|im_start|>abc<|im_end|>", false);
        assert!(fb_priv.contains(&151644) && fb_priv.contains(&151645));
    }
}
