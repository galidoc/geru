//! # Native GGUF-Embedded BPE Tokenizer & Asymmetric Prompt Engine
//!
//! Loads vocabulary (`tokenizer.ggml.tokens`), scores (`tokenizer.ggml.scores`),
//! merge rules (`tokenizer.ggml.merges`), token types (`tokenizer.ggml.token_type`),
//! and special token IDs directly from GGUF metadata.
//!
//! Provides:
//! - **GPT-2 / Qwen / LLaMA 3 Byte-to-Unicode Bijective Mapping** (`bytes_to_unicode`):
//!   Standard 256-entry table mapping raw bytes `0..=255` to printable Unicode characters
//!   (`0x20 -> 'Ġ'`, `0x0A -> 'Ċ'`) preserving whitespace and control characters.
//! - **GPT-2 / Qwen Pre-Tokenization** (`gpt2_pre_tokenize`):
//!   Splits input text into word chunks attaching leading whitespace to subsequent words
//!   (`"Hello world" -> ["Hello", " world"] -> ["Hello", "Ġworld"]`).
//! - **Model Family Dispatch** (`TokenizerModel`):
//!   - `Gpt2`: Byte-level BPE with byte-to-unicode mapping (GPT-2, Qwen2, Qwen3, LLaMA 3).
//!   - `SentencePiece`: Underscore `' '` (`\u{2581}`) prefix BPE (LLaMA 1 & 2, Mistral).
//!   - `WordPiece`: Continuation `"##"` subword tokenization (BERT, ModernBERT).
//!   - `Fallback`: Byte-level fallback ASCII tokenizer for minimal mock models.
//! - **Dynamic Special Token Extraction**:
//!   Extracts control tokens from `tokenizer.ggml.token_type` (type = 3) and scans for
//!   standard bracketed tokens (`<|...|>`, `[CLS]`, `[SEP]`, `<s>`, `</s>`, etc.).

mod nfc;
pub use nfc::normalize_nfc;

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::error::GeruError;
use crate::gguf::{GgufMetadata, GgufValue};

/// Canonical special token strings used across foundation model families.
pub const TOKEN_EOS_QWEN: &str = "<|endoftext|>";
pub const TOKEN_IM_START: &str = "<|im_start|>";
pub const TOKEN_IM_END: &str = "<|im_end|>";

// 1. Byte-to-Unicode Bijective Mapping (GPT-2 / Qwen / LLaMA 3 Standard)

static BYTE_TO_UNICODE_MAP: LazyLock<HashMap<u8, char>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(256);
    let mut bs = Vec::with_capacity(256);

    for b in 33..=126u8 {
        bs.push(b);
    }
    for b in 161..=172u8 {
        bs.push(b);
    }
    for b in 174..=255u8 {
        bs.push(b);
    }

    let mut cs = Vec::with_capacity(256);
    for &b in &bs {
        cs.push(b as u32);
    }

    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    for (b, c) in bs.into_iter().zip(cs) {
        map.insert(b, char::from_u32(c).expect("Valid Unicode scalar"));
    }
    map
});

static UNICODE_TO_BYTE_MAP: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    let mut map = HashMap::with_capacity(256);
    for (&b, &c) in BYTE_TO_UNICODE_MAP.iter() {
        map.insert(c, b);
    }
    map
});

static BYTE_TO_UNICODE_TABLE: LazyLock<[char; 256]> = LazyLock::new(|| {
    let mut tbl = ['\0'; 256];
    for (&b, &c) in BYTE_TO_UNICODE_MAP.iter() {
        tbl[b as usize] = c;
    }
    tbl
});

static UNICODE_TO_BYTE_TABLE: LazyLock<[Option<u8>; 512]> = LazyLock::new(|| {
    let mut tbl = [None; 512];
    for (&b, &c) in BYTE_TO_UNICODE_MAP.iter() {
        let code = c as usize;
        if code < 512 {
            tbl[code] = Some(b);
        }
    }
    tbl
});

/// Returns the standard 256-entry byte-to-unicode bijective mapping table used by GPT-2, Qwen, and LLaMA 3.
///
/// Maps raw byte values `0..=255` to printable Unicode characters so that arbitrary binary/UTF-8 data
/// can be represented as valid Unicode text without whitespace loss or control character ambiguity:
/// - ASCII graphic chars `33..=126` (`'!'` to `'~'`), Latin-1 chars `161..=172` (`'¡'` to `'¬'`),
///   and `174..=255` (`'®'` to `'ÿ'`) map directly to their identical Unicode code points.
/// - Control characters, whitespace (`0x20 -> 'Ġ'`, `0x0A -> 'Ċ'`), DEL, and soft-hyphen
///   map bijectively to Unicode points starting at `256` (`0x0100`).
pub fn bytes_to_unicode() -> HashMap<u8, char> {
    BYTE_TO_UNICODE_MAP.clone()
}

/// Returns the inverse mapping table from printable Unicode characters back to raw byte values `0..=255`.
pub fn unicode_to_bytes() -> HashMap<char, u8> {
    UNICODE_TO_BYTE_MAP.clone()
}

/// Returns a reference to the static 256-entry array mapping `u8` index directly to `char`.
#[inline]
pub fn bytes_to_unicode_table() -> &'static [char; 256] {
    &BYTE_TO_UNICODE_TABLE
}

/// Converts a raw byte slice into its bijective byte-encoded Unicode representation.
pub fn bytes_to_unicode_str(bytes: &[u8]) -> String {
    let tbl = &*BYTE_TO_UNICODE_TABLE;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(tbl[b as usize]);
    }
    s
}

/// Reverses a byte-encoded Unicode representation back into raw bytes.
pub fn unicode_str_to_bytes(s: &str) -> Vec<u8> {
    let rev_tbl = &*UNICODE_TO_BYTE_TABLE;
    let mut bytes = Vec::with_capacity(s.len());
    let mut tmp = [0u8; 4];
    for c in s.chars() {
        let code = c as usize;
        if code < 512 {
            if let Some(b) = rev_tbl[code] {
                bytes.push(b);
                continue;
            }
        }
        if let Some(&b) = UNICODE_TO_BYTE_MAP.get(&c) {
            bytes.push(b);
        } else {
            bytes.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
        }
    }
    bytes
}

// 2. GPT-2 / Qwen Pre-Tokenization

/// Pre-tokenizer splitting strategy for BPE tokenizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreTokenizerType {
    /// Standard GPT-2 pre-tokenization grouping numbers together.
    #[default]
    Default,
    /// GPT-2 alias for standard pre-tokenization.
    Gpt2,
    /// Qwen2 / Qwen3 pre-tokenization: splits individual numeric digits (\p{N}).
    Qwen2,
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let u = c as u32;
    if u < 0x0300 {
        return false;
    }
    (0x0300..=0x036F).contains(&u)
        || (0x0483..=0x0489).contains(&u)
        || (0x0591..=0x05BD).contains(&u)
        || (0x05BF..=0x05C7).contains(&u)
        || (0x0610..=0x061A).contains(&u)
        || (0x064B..=0x065F).contains(&u)
        || u == 0x0670
        || (0x06D6..=0x06ED).contains(&u)
        // Devanagari (keep 0x093D Avagraha Lo as letter)
        || (0x0900..=0x0903).contains(&u)
        || (0x093A..=0x093C).contains(&u)
        || (0x093E..=0x094F).contains(&u)
        || (0x0951..=0x0957).contains(&u)
        || (0x0962..=0x0963).contains(&u)
        // Bengali (keep 0x09BD Avagraha Lo as letter)
        || (0x0981..=0x0983).contains(&u)
        || u == 0x09BC
        || (0x09BE..=0x09CD).contains(&u)
        || u == 0x09D7
        || (0x09E2..=0x09E3).contains(&u)
        || u == 0x09FE
        // Gurmukhi (keep 0x0A72..=0x0A74 Lo as letters)
        || (0x0A01..=0x0A03).contains(&u)
        || u == 0x0A3C
        || (0x0A3E..=0x0A4D).contains(&u)
        || u == 0x0A51
        || (0x0A70..=0x0A71).contains(&u)
        || u == 0x0A75
        // Gujarati (keep 0x0ABD Avagraha Lo as letter)
        || (0x0A81..=0x0A83).contains(&u)
        || u == 0x0ABC
        || (0x0ABE..=0x0ACD).contains(&u)
        || (0x0AE2..=0x0AE3).contains(&u)
        || (0x0AFA..=0x0AFF).contains(&u)
        // Oriya (keep 0x0B3D Avagraha Lo as letter)
        || (0x0B01..=0x0B03).contains(&u)
        || u == 0x0B3C
        || (0x0B3E..=0x0B4D).contains(&u)
        || (0x0B55..=0x0B57).contains(&u)
        || (0x0B62..=0x0B63).contains(&u)
        // Tamil (keep 0x0B83 Aytham Lo as letter)
        || u == 0x0B82
        || (0x0BBE..=0x0BCD).contains(&u)
        || u == 0x0BD7
        // Telugu (keep 0x0C3D Avagraha Lo as letter)
        || (0x0C00..=0x0C04).contains(&u)
        || u == 0x0C3C
        || (0x0C3E..=0x0C4D).contains(&u)
        || (0x0C55..=0x0C56).contains(&u)
        || (0x0C62..=0x0C63).contains(&u)
        // Kannada (keep 0x0CBD Avagraha Lo as letter)
        || (0x0C81..=0x0C83).contains(&u)
        || u == 0x0CBC
        || (0x0CBE..=0x0CCD).contains(&u)
        || (0x0CD5..=0x0CD6).contains(&u)
        || (0x0CE2..=0x0CE3).contains(&u)
        // Malayalam (keep 0x0D3D Avagraha Lo & 0x0D4E Dot Reph Lo as letters)
        || (0x0D00..=0x0D03).contains(&u)
        || (0x0D3B..=0x0D3C).contains(&u)
        || (0x0D3E..=0x0D4D).contains(&u)
        || u == 0x0D57
        || (0x0D62..=0x0D63).contains(&u)
        // Sinhala
        || (0x0D81..=0x0D83).contains(&u)
        || u == 0x0DCA
        || (0x0DCF..=0x0DDF).contains(&u)
        || (0x0DF2..=0x0DF3).contains(&u)
        // Thai (keep 0x0E30, 0x0E32..=0x0E33 Lo as letters)
        || u == 0x0E31
        || (0x0E34..=0x0E3A).contains(&u)
        || (0x0E47..=0x0E4E).contains(&u)
        // Lao (keep 0x0EB0, 0x0EB2..=0x0EB3, 0x0EBD Lo as letters)
        || u == 0x0EB1
        || (0x0EB4..=0x0EBC).contains(&u)
        || (0x0EC8..=0x0ECD).contains(&u)
        // Tibetan (keep 0x0F88..=0x0F8C Lo as letters)
        || (0x0F18..=0x0F19).contains(&u)
        || u == 0x0F35
        || u == 0x0F37
        || u == 0x0F39
        || (0x0F3E..=0x0F3F).contains(&u)
        || (0x0F71..=0x0F84).contains(&u)
        || (0x0F86..=0x0F87).contains(&u)
        || (0x0F8D..=0x0FBC).contains(&u)
        || u == 0x0FC6
        // Myanmar (keep Lo consonants/independent vowels as letters)
        || (0x102B..=0x103E).contains(&u)
        || (0x1056..=0x1059).contains(&u)
        || (0x105E..=0x1060).contains(&u)
        || (0x1062..=0x1064).contains(&u)
        || (0x1067..=0x106D).contains(&u)
        || (0x1071..=0x1074).contains(&u)
        || (0x1082..=0x108D).contains(&u)
        || u == 0x108F
        || (0x109A..=0x109D).contains(&u)
        // Combining Diacritical Marks Extended / Supplement / Symbols / Kana / Variation / Half
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0x302A..=0x302F).contains(&u)
        || (0x3099..=0x309A).contains(&u)
        || (0xFE00..=0xFE0F).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric() && !is_combining_mark(c)
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_whitespace(c: char) -> bool {
    c.is_whitespace()
}

#[inline]
fn is_punct(c: char) -> bool {
    !is_whitespace(c) && !is_letter(c) && !is_number(c)
}

/// Splits input text into word chunks preserving leading whitespace attached to words.
///
/// Implements standard pre-tokenization:
/// - Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`) are split as distinct chunks.
/// - Leading whitespace is attached to subsequent words (`"Hello world" -> ["Hello", " world"]`).
/// - When `pre_type == PreTokenizerType::Qwen2`, implements the full Qwen2/Qwen3 pre-tokenization regex:
///   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn gpt2_pre_tokenize<'a>(text: &'a str, pre_type: PreTokenizerType) -> Vec<&'a str> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut result = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let is_qwen = pre_type == PreTokenizerType::Qwen2;

    let mut cursor = 0;
    while cursor < len {
        // Branch 1: Contractions
        let rem_bytes = &bytes[cursor..];
        if rem_bytes.len() >= 2 && rem_bytes[0] == b'\'' {
            let b1 = rem_bytes[1];
            let eq1 = if is_qwen {
                b1.eq_ignore_ascii_case(&b's')
                    || b1.eq_ignore_ascii_case(&b't')
                    || b1.eq_ignore_ascii_case(&b'm')
                    || b1.eq_ignore_ascii_case(&b'd')
            } else {
                b1 == b's' || b1 == b't' || b1 == b'm' || b1 == b'd'
            };
            if eq1 {
                result.push(&text[cursor..cursor + 2]);
                cursor += 2;
                continue;
            }
            if rem_bytes.len() >= 3 {
                let b2 = rem_bytes[2];
                let is_re = if is_qwen {
                    b1.eq_ignore_ascii_case(&b'r') && b2.eq_ignore_ascii_case(&b'e')
                } else {
                    b1 == b'r' && b2 == b'e'
                };
                let is_ve = if is_qwen {
                    b1.eq_ignore_ascii_case(&b'v') && b2.eq_ignore_ascii_case(&b'e')
                } else {
                    b1 == b'v' && b2 == b'e'
                };
                let is_ll = if is_qwen {
                    b1.eq_ignore_ascii_case(&b'l') && b2.eq_ignore_ascii_case(&b'l')
                } else {
                    b1 == b'l' && b2 == b'l'
                };
                if is_re || is_ve || is_ll {
                    result.push(&text[cursor..cursor + 3]);
                    cursor += 3;
                    continue;
                }
            }
        }

        let c1 = text[cursor..].chars().next().unwrap();
        let c1_len = c1.len_utf8();

        if is_qwen {
            // Qwen2 / Qwen3 pre-tokenization regex:
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

            // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if is_letter(c1) {
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_letter(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            } else if c1 != '\r' && c1 != '\n' && !is_number(c1) && !is_letter(c1) {
                let next_start = cursor + c1_len;
                if next_start < len {
                    let c2 = text[next_start..].chars().next().unwrap();
                    if is_letter(c2) {
                        let mut end = next_start + c2.len_utf8();
                        for c in text[end..].chars() {
                            if is_letter(c) {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        result.push(&text[cursor..end]);
                        cursor = end;
                        continue;
                    }
                }
            }

            // Branch 3: \p{N}
            if is_number(c1) {
                result.push(&text[cursor..cursor + c1_len]);
                cursor += c1_len;
                continue;
            }

            // Branch 4: ?[^\s\p{L}\p{N}]+[\r\n]*
            if c1 == ' ' {
                let next_start = cursor + 1;
                if next_start < len {
                    let c2 = text[next_start..].chars().next().unwrap();
                    if is_punct(c2) {
                        let mut end = next_start + c2.len_utf8();
                        for c in text[end..].chars() {
                            if is_punct(c) {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        for c in text[end..].chars() {
                            if c == '\r' || c == '\n' {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        result.push(&text[cursor..end]);
                        cursor = end;
                        continue;
                    }
                }
            } else if is_punct(c1) {
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_punct(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                for c in text[end..].chars() {
                    if c == '\r' || c == '\n' {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            }

            // Branch 5: \s*[\r\n]+
            if is_whitespace(c1) {
                let mut has_newline = false;
                for c in text[cursor..].chars() {
                    if is_whitespace(c) {
                        if c == '\r' || c == '\n' {
                            has_newline = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if has_newline {
                    let mut end = cursor;
                    for c in text[end..].chars() {
                        if is_whitespace(c) && c != '\r' && c != '\n' {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    for c in text[end..].chars() {
                        if c == '\r' || c == '\n' {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    result.push(&text[cursor..end]);
                    cursor = end;
                    continue;
                }

                // Branch 6: \s+(?!\S)
                let mut end = cursor;
                let mut chars_iter = text[cursor..].chars().peekable();
                while let Some(c) = chars_iter.next() {
                    if is_whitespace(c) {
                        if let Some(&next_c) = chars_iter.peek() {
                            if !is_whitespace(next_c) {
                                break;
                            }
                        }
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                if end > cursor {
                    result.push(&text[cursor..end]);
                    cursor = end;
                    continue;
                }

                // Branch 7: \s+
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_whitespace(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            }

            // Fallback
            result.push(&text[cursor..cursor + c1_len]);
            cursor += c1_len;
        } else {
            // GPT-2 regex:
            // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+

            if c1 == ' ' {
                let next_start = cursor + 1;
                if next_start < len {
                    let c2 = text[next_start..].chars().next().unwrap();
                    if is_letter(c2) {
                        let mut end = next_start + c2.len_utf8();
                        for c in text[end..].chars() {
                            if is_letter(c) {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        result.push(&text[cursor..end]);
                        cursor = end;
                        continue;
                    } else if is_number(c2) {
                        let mut end = next_start + c2.len_utf8();
                        for c in text[end..].chars() {
                            if is_number(c) {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        result.push(&text[cursor..end]);
                        cursor = end;
                        continue;
                    } else if is_punct(c2) {
                        let mut end = next_start + c2.len_utf8();
                        for c in text[end..].chars() {
                            if is_punct(c) {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        result.push(&text[cursor..end]);
                        cursor = end;
                        continue;
                    }
                }
            } else if is_letter(c1) {
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_letter(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            } else if is_number(c1) {
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_number(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            } else if is_punct(c1) {
                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_punct(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            }

            if is_whitespace(c1) {
                let mut end = cursor;
                let mut chars_iter = text[cursor..].chars().peekable();
                while let Some(c) = chars_iter.next() {
                    if is_whitespace(c) {
                        if let Some(&next_c) = chars_iter.peek() {
                            if !is_whitespace(next_c) {
                                break;
                            }
                        }
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                if end > cursor {
                    result.push(&text[cursor..end]);
                    cursor = end;
                    continue;
                }

                let mut end = cursor + c1_len;
                for c in text[end..].chars() {
                    if is_whitespace(c) {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                result.push(&text[cursor..end]);
                cursor = end;
                continue;
            }

            result.push(&text[cursor..cursor + c1_len]);
            cursor += c1_len;
        }
    }

    result
}

/// Standalone helper forwarding to `gpt2_pre_tokenize` with `PreTokenizerType::Default`.
pub fn gpt2_pre_tokenize_default(text: &str) -> Vec<&str> {
    gpt2_pre_tokenize(text, PreTokenizerType::Default)
}

// 3. Model Family Dispatch

/// Model architecture family for tokenization dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModel {
    /// Byte-level BPE with bytes_to_unicode mapping (GPT-2, Qwen, Qwen2, Qwen3, LLaMA 3).
    Gpt2,
    /// SentencePiece BPE with prefix space character ' ' (\u{2581}) (LLaMA 1 & 2, Mistral).
    SentencePiece,
    /// WordPiece with '##' subword continuation tokens (BERT).
    WordPiece,
    /// Fallback byte-level ASCII tokenizer for minimal mock models.
    Fallback,
}

// 4. Complete GGUF Tokenizer

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct StringPair(pub String, pub String);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct StrPair<'a>(pub &'a str, pub &'a str);

pub trait PairKey {
    fn parts(&self) -> (&str, &str);
}

impl PairKey for StringPair {
    fn parts(&self) -> (&str, &str) {
        (&self.0, &self.1)
    }
}

impl<'a> PairKey for StrPair<'a> {
    fn parts(&self) -> (&str, &str) {
        (self.0, self.1)
    }
}

impl<'a> std::borrow::Borrow<dyn PairKey + 'a> for StringPair {
    fn borrow(&self) -> &(dyn PairKey + 'a) {
        self
    }
}

impl<'a> std::hash::Hash for dyn PairKey + 'a {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl<'a> PartialEq for dyn PairKey + 'a {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl<'a> Eq for dyn PairKey + 'a {}

/// Complete GGUF BPE, WordPiece, SentencePiece, and fallback byte-level tokenizer.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    /// Token string to unique token ID.
    pub token_to_id: HashMap<String, u32>,
    /// Token ID to token string.
    pub id_to_token: Vec<String>,
    /// Merge pair to priority rank for BPE.
    pub bpe_ranks: HashMap<(String, String), usize>,
    /// Fast zero-allocation lookup table for BPE merge pairs.
    bpe_ranks_fast: HashMap<StringPair, usize>,
    /// Per-token SentencePiece merge-priority scores
    /// (`tokenizer.ggml.scores`), used by the llama-style SPM bigram merge.
    /// Empty for non-SPM vocabularies.
    pub spm_scores: Vec<f32>,
    /// Beginning of sequence token ID.
    pub bos_token_id: Option<u32>,
    /// End of sequence token ID (defaults to 151643 for Qwen `<|endoftext|>`).
    pub eos_token_id: u32,
    /// Padding token ID.
    pub pad_token_id: Option<u32>,
    /// Unknown token ID.
    pub unk_token_id: Option<u32>,
    /// Whether to automatically prepend bos_token_id during encoding.
    pub add_bos_token: bool,
    /// Whether to automatically append eos_token_id during encoding.
    pub add_eos_token: bool,
    /// Whether this tokenizer is using the byte-level fallback table.
    pub is_fallback: bool,
    /// Model architecture family (GPT-2/Qwen, SentencePiece, WordPiece, or Fallback).
    pub model_family: TokenizerModel,
    /// Pre-tokenization splitting strategy.
    pub pre_tokenizer_type: PreTokenizerType,
    /// Dynamically discovered special/control tokens, sorted by descending string length.
    pub special_tokens: Vec<String>,
    /// Token IDs belonging to special/control tokens (suppressed in `encode_ordinary`).
    special_token_ids: std::collections::HashSet<u32>,
    /// Pre-computed byte-to-unicode bijection table.
    pub byte_to_unicode: HashMap<u8, char>,
    /// Pre-computed unicode-to-byte bijection table.
    pub unicode_to_byte: HashMap<char, u8>,
}


// llama.cpp-style SPM tokenizer internals (`llm_tokenizer_spm`).

/// Work-queue job of the SPM bigram merge. Pop order mirrors llama's
/// `llm_bigram_spm` comparator: HIGHEST score first, ties pop the smallest
/// `left` first. `score_key` maps f32 total order onto u64.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SpmBigramJob {
    score: u64,
    left: usize,
    size: usize,
}

impl Ord for SpmBigramJob {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for SpmBigramJob {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Maps an f32 onto u64 preserving total order (NaNs sort at 0, -Inf below all finite values).
#[inline]
fn spm_score_key(f: f32) -> u64 {
    if f.is_nan() {
        return 0;
    }
    let b = f.to_bits();
    if b & 0x8000_0000 != 0 {
        // negative band: invert bits so negatives sort below +0.0
        (!b) as u64
    } else {
        (b | 0x8000_0000) as u64
    }
}


impl GgufTokenizer {
    /// Constructs a tokenizer from GGUF metadata.
    ///
    /// Dynamically discovers:
    /// - Model family via `tokenizer.ggml.model` or `general.architecture`.
    /// - Vocabulary and BPE merges.
    /// - Special / control tokens from `tokenizer.ggml.token_type` array (type = 3)
    ///   and pattern scans (`<|...|>`, `[CLS]`, `[SEP]`, `<s>`, etc.).
    /// - Fallback byte-level ASCII tokenizer when metadata tokens are absent.
    pub fn from_metadata(metadata: &GgufMetadata) -> Result<Self, GeruError> {
        let eos_token_id = metadata
            .get_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(151643); // Canonical Qwen <|endoftext|>

        let bos_token_id = metadata.get_u32("tokenizer.ggml.bos_token_id");
        let pad_token_id = metadata.get_u32("tokenizer.ggml.padding_token_id");
        let unk_token_id = metadata.get_u32("tokenizer.ggml.unknown_token_id");
        let add_bos_token = metadata
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false);
        let add_eos_token = metadata
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or_else(|| {
                let arch = metadata.get_str("general.architecture").unwrap_or("");
                arch.starts_with("qwen3")
            });

        if let Some(tokens) = metadata.get_string_array("tokenizer.ggml.tokens") {
            let merges = metadata
                .get_string_array("tokenizer.ggml.merges")
                .unwrap_or_default();
            let scores = metadata
                .get_f32_array("tokenizer.ggml.scores")
                .unwrap_or_default();
            let model_type_str = metadata
                .get_str("tokenizer.ggml.model")
                .unwrap_or_else(|| {
                    metadata
                        .get_str("general.architecture")
                        .unwrap_or("gpt2")
                });
            let architecture = metadata.get_str("general.architecture").unwrap_or("");
            let pre_tok_str = metadata.get_str("tokenizer.ggml.pre").unwrap_or("");
            let token_types: Option<Vec<i32>> = match metadata.get("tokenizer.ggml.token_type") {
                Some(GgufValue::Array(type_arr)) => Some(
                    type_arr
                        .iter()
                        .map(|v| v.as_u32().map_or(1, |u| u as i32))
                        .collect(),
                ),
                _ => None,
            };

            Self::from_raw_parts(
                tokens,
                &merges,
                &scores,
                token_types.as_deref(),
                model_type_str,
                pre_tok_str,
                architecture,
                bos_token_id,
                eos_token_id,
                pad_token_id,
                unk_token_id,
                add_bos_token,
                add_eos_token,
            )
        } else {
            Self::build_fallback_byte_tokenizer(
                bytes_to_unicode(),
                unicode_to_bytes(),
                bos_token_id,
                eos_token_id,
                pad_token_id,
                unk_token_id,
                add_bos_token,
                add_eos_token,
            )
        }
    }

    /// Constructs a `GgufTokenizer` directly from standalone `.geru` v0.1 binary KV metadata
    /// (`geru_format::TokenizerMetadataSpec`) with zero GGUF or JSON dependency.
    pub fn from_geru_metadata(
        spec: &geru_format::TokenizerMetadataSpec,
        architecture: &str,
    ) -> Result<Self, GeruError> {
        let eos_token_id = spec.eos_token_id.unwrap_or(151643);
        let bos_token_id = spec.bos_token_id;
        let pad_token_id = spec.pad_token_id;
        let unk_token_id = spec.unk_token_id;
        let add_bos_token = spec.add_bos;
        let add_eos_token = spec.add_eos;

        if spec.tokens.is_empty() {
            return Self::build_fallback_byte_tokenizer(
                bytes_to_unicode(),
                unicode_to_bytes(),
                bos_token_id,
                eos_token_id,
                pad_token_id,
                unk_token_id,
                add_bos_token,
                add_eos_token,
            );
        }

        let model_str = if spec.model.is_empty() {
            architecture
        } else {
            spec.model.as_str()
        };
        let token_types_opt = if spec.token_types.is_empty() {
            None
        } else {
            Some(spec.token_types.as_slice())
        };

        Self::from_raw_parts(
            spec.tokens.clone(),
            &spec.merges,
            &spec.scores,
            token_types_opt,
            model_str,
            &spec.pre_tokenizer,
            architecture,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            add_bos_token,
            add_eos_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_raw_parts(
        tokens: Vec<String>,
        merges: &[String],
        scores: &[f32],
        token_types: Option<&[i32]>,
        model_type_raw: &str,
        pre_tok_raw: &str,
        architecture: &str,
        bos_token_id: Option<u32>,
        eos_token_id: u32,
        pad_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        add_bos_token: bool,
        add_eos_token: bool,
    ) -> Result<Self, GeruError> {
        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes();

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
        }

        let mut bpe_ranks = HashMap::with_capacity(merges.len());
        for (rank, merge_str) in merges.iter().enumerate() {
            let mut parts = merge_str.split_whitespace();
            if let (Some(first), Some(second)) = (parts.next(), parts.next()) {
                bpe_ranks.insert((first.to_string(), second.to_string()), rank);
            }
        }

        let model_type_str = model_type_raw.to_lowercase();
        let pre_tok_lower = pre_tok_raw.to_lowercase();
        let arch_lower = architecture.to_lowercase();

        // SPM piece-score path: llama.cpp's SPM tokenizer is a
        // score-driven bigram merge over `tokenizer.ggml.scores` (see
        // llama-vocab.cpp `llm_tokenizer_spm`), NOT a pair-rank BPE.
        let spm_scores: Vec<f32> = scores.to_vec();
        let is_spm_family = (model_type_str.contains("llama") && !model_type_str.contains("llama3"))
            || model_type_str.contains("mistral")
            || model_type_str.contains("spm");

        if bpe_ranks.is_empty() && !is_spm_family && !scores.is_empty() {
            let mut scored_indices: Vec<usize> = (0..tokens.len().min(scores.len())).collect();
            scored_indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

            let mut rank = 0;
            for idx in scored_indices {
                let tok = &tokens[idx];
                if tok.chars().count() >= 2 {
                    for split_idx in 1..tok.len() {
                        if tok.is_char_boundary(split_idx) {
                            let left = &tok[..split_idx];
                            let right = &tok[split_idx..];
                            if token_to_id.contains_key(left) && token_to_id.contains_key(right) {
                                let pair = (left.to_string(), right.to_string());
                                if !bpe_ranks.contains_key(&pair) {
                                    bpe_ranks.insert(pair, rank);
                                    rank += 1;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        let model_family = if model_type_str.contains("bert") || model_type_str.contains("wordpiece") {
            TokenizerModel::WordPiece
        } else if is_spm_family {
            TokenizerModel::SentencePiece
        } else {
            TokenizerModel::Gpt2
        };

        let pre_tokenizer_type = if model_type_str.contains("qwen")
            || arch_lower.starts_with("qwen")
            || pre_tok_lower.contains("qwen")
        {
            PreTokenizerType::Qwen2
        } else {
            PreTokenizerType::Default
        };

        // Discover special tokens using O(1) HashSet deduplication
        let mut special_tokens: Vec<String> = Vec::new();
        let mut special_seen: std::collections::HashSet<String> = std::collections::HashSet::new();

        // 1. Check token_types array if present (type 3 = control/special, type 4 = user-defined added tokens)
        let mut has_token_type = false;
        if let Some(type_arr) = token_types {
            has_token_type = true;
            for (id, &t_type) in type_arr.iter().enumerate() {
                if t_type == 3 || t_type == 4 {
                    if let Some(tok_str) = tokens.get(id) {
                        if !tok_str.is_empty() && special_seen.insert(tok_str.clone()) {
                            special_tokens.push(tok_str.clone());
                        }
                    }
                }
            }
        }

        // 2. Only if token_type array was absent (e.g. mock metadata or legacy models), fallback to bracket pattern scan & canonical candidates
        if !has_token_type {
            for tok in &tokens {
                if !tok.is_empty() && is_bracketed_special_token(tok) && special_seen.insert(tok.clone()) {
                    special_tokens.push(tok.clone());
                }
            }
            let canonical_candidates = [
                TOKEN_EOS_QWEN,
                TOKEN_IM_START,
                TOKEN_IM_END,
                "<s>",
                "</s>",
                "<unk>",
                "<pad>",
                "[CLS]",
                "[SEP]",
                "[UNK]",
                "[PAD]",
                "[MASK]",
            ];
            for &canonical in &canonical_candidates {
                if token_to_id.contains_key(canonical) && special_seen.insert(canonical.to_string()) {
                    special_tokens.push(canonical.to_string());
                }
            }
        }

        if let Some(bos) = bos_token_id {
            if let Some(tok) = tokens.get(bos as usize) {
                if !tok.is_empty() && special_seen.insert(tok.clone()) {
                    special_tokens.push(tok.clone());
                }
            }
        }
        if let Some(tok) = tokens.get(eos_token_id as usize) {
            if !tok.is_empty() && special_seen.insert(tok.clone()) {
                special_tokens.push(tok.clone());
            }
        }

        // Sort by descending length so longest tokens match first during pre-splitting
        special_tokens.retain(|s| !s.is_empty());
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.len()));

        let mut special_token_ids: std::collections::HashSet<u32> =
            std::collections::HashSet::with_capacity(special_tokens.len() + 2);
        for tok in &special_tokens {
            if let Some(&id) = token_to_id.get(tok) {
                special_token_ids.insert(id);
            }
        }
        if let Some(bos) = bos_token_id {
            special_token_ids.insert(bos);
        }
        special_token_ids.insert(eos_token_id);

        let mut bpe_ranks_fast = HashMap::with_capacity(bpe_ranks.len());
        for ((first, second), &rank) in &bpe_ranks {
            bpe_ranks_fast.insert(StringPair(first.clone(), second.clone()), rank);
        }

        Ok(Self {
            token_to_id,
            id_to_token: tokens,
            bpe_ranks,
            bpe_ranks_fast,
            spm_scores,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            add_bos_token,
            add_eos_token,
            is_fallback: false,
            model_family,
            pre_tokenizer_type,
            special_tokens,
            special_token_ids,
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_fallback_byte_tokenizer(
        b2u: HashMap<u8, char>,
        u2b: HashMap<char, u8>,
        bos_token_id: Option<u32>,
        eos_token_id: u32,
        pad_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        add_bos_token: bool,
        add_eos_token: bool,
    ) -> Result<Self, GeruError> {
        let mut id_to_token = Vec::with_capacity(260);
        let mut token_to_id = HashMap::with_capacity(260);

        for b in 0..=255u8 {
            let s = (b as char).to_string();
            token_to_id.insert(s.clone(), b as u32);
            id_to_token.push(s);
        }

        token_to_id.insert(TOKEN_EOS_QWEN.to_string(), eos_token_id);
        token_to_id.insert(TOKEN_IM_START.to_string(), 151644);
        token_to_id.insert(TOKEN_IM_END.to_string(), 151645);

        let mut special_tokens = vec![
            TOKEN_EOS_QWEN.to_string(),
            TOKEN_IM_START.to_string(),
            TOKEN_IM_END.to_string(),
        ];
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.len()));

        let mut special_token_ids: std::collections::HashSet<u32> =
            [eos_token_id, 151644, 151645].into_iter().collect();
        if let Some(bos) = bos_token_id {
            special_token_ids.insert(bos);
        }

        Ok(Self {
            token_to_id,
            id_to_token,
            bpe_ranks: HashMap::new(),
            bpe_ranks_fast: HashMap::new(),
            spm_scores: Vec::new(),
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            add_bos_token,
            add_eos_token,
            is_fallback: true,
            model_family: TokenizerModel::Fallback,
            pre_tokenizer_type: PreTokenizerType::Default,
            special_tokens,
            special_token_ids,
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
        })
    }

    #[inline]
    fn lookup_token_id(&self, tok: &str, allow_special: bool) -> Option<u32> {
        let id = self.token_to_id.get(tok).copied()?;
        if !allow_special && self.special_token_ids.contains(&id) {
            return None;
        }
        Some(id)
    }

    #[inline]
    fn safe_oov_fallback_id(&self, candidate: u32, allow_special: bool) -> Option<u32> {
        let vocab_len = self.id_to_token.len();
        let in_bounds = vocab_len == 0 || (candidate as usize) < vocab_len;
        if allow_special {
            return Some(if in_bounds {
                candidate
            } else {
                self.pad_token_id.unwrap_or(0)
            });
        }
        if in_bounds && !self.special_token_ids.contains(&candidate) {
            return Some(candidate);
        }
        if let Some(pad) = self.pad_token_id {
            if !self.special_token_ids.contains(&pad) {
                return Some(pad);
            }
        }
        (0..vocab_len as u32).find(|id| !self.special_token_ids.contains(id))
    }

    #[inline]
    fn encode_regular_segment(&self, segment: &str, token_ids: &mut Vec<u32>, allow_special: bool) {
        if self.is_fallback {
            self.encode_greedy_or_bytes(segment, token_ids, allow_special);
            return;
        }
        match self.model_family {
            TokenizerModel::Gpt2 => {
                let chunks = gpt2_pre_tokenize(segment, self.pre_tokenizer_type);
                for chunk in chunks {
                    self.encode_gpt2_chunk(chunk, token_ids, allow_special);
                }
            }
            TokenizerModel::SentencePiece => {
                self.encode_sentencepiece(segment, token_ids, allow_special);
            }
            TokenizerModel::WordPiece => {
                self.encode_wordpiece(segment, token_ids, allow_special);
            }
            TokenizerModel::Fallback => {
                self.encode_greedy_or_bytes(segment, token_ids, allow_special);
            }
        }
    }

    /// Encodes untrusted/ordinary text into token IDs WITHOUT matching special tokens.
    ///
    /// Any special-token-like syntax in `text` (e.g. `<|im_start|>`, `<|im_end|>`) is encoded
    /// strictly as ordinary literal characters/subwords, preventing special-token injection.
    pub fn encode_ordinary(&self, text: &str, add_eos: bool) -> Vec<u32> {
        let norm = normalize_nfc(text);
        let text_norm: &str = norm.as_ref();
        if text_norm.is_empty() {
            let mut res = Vec::new();
            if self.add_bos_token {
                if let Some(bos) = self.bos_token_id {
                    res.push(bos);
                }
            }
            if add_eos {
                res.push(self.eos_token_id);
            }
            return res;
        }

        let mut token_ids = Vec::new();
        self.encode_regular_segment(text_norm, &mut token_ids, false);

        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if token_ids.first().copied() != Some(bos) {
                    token_ids.insert(0, bos);
                }
            }
        }

        if add_eos && token_ids.last().copied() != Some(self.eos_token_id) {
            token_ids.push(self.eos_token_id);
        }

        token_ids
    }

    /// Encodes arbitrary text into token IDs based on the model family.
    ///
    /// Preserves dynamically extracted special tokens atomically,
    /// performs model-family pre-tokenization and BPE/WordPiece merging,
    /// and optionally prepends `bos_token_id` and appends `eos_token_id`.
    pub fn encode(&self, text: &str, add_eos: bool) -> Vec<u32> {
        let norm = normalize_nfc(text);
        let text_norm: &str = norm.as_ref();
        if text_norm.is_empty() {
            let mut res = Vec::new();
            if self.add_bos_token {
                if let Some(bos) = self.bos_token_id {
                    res.push(bos);
                }
            }
            if add_eos {
                res.push(self.eos_token_id);
            }
            return res;
        }

        let mut token_ids = Vec::new();

        // 1. Pre-split on all dynamic special tokens
        let segments = self.split_special_tokens(text_norm);

        for (is_special, segment) in segments {
            if is_special {
                if let Some(&id) = self.token_to_id.get(segment) {
                    token_ids.push(id);
                } else if segment == TOKEN_EOS_QWEN {
                    token_ids.push(self.eos_token_id);
                }
            } else {
                self.encode_regular_segment(segment, &mut token_ids, true);
            }
        }

        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if token_ids.first().copied() != Some(bos) {
                    token_ids.insert(0, bos);
                }
            }
        }

        if add_eos && token_ids.last().copied() != Some(self.eos_token_id) {
            token_ids.push(self.eos_token_id);
        }

        token_ids
    }

    /// Encodes a batch of texts in parallel on the global `ThreadPool` when `texts.len() >= 4`
    /// and `num_threads > 1`, preserving 100% deterministic `0..texts.len()` slot
    /// ordering and delegating each document to single-text [`Self::encode`] unchanged.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        add_eos: bool,
        num_threads: usize,
    ) -> Result<Vec<Vec<u32>>, GeruError> {
        if texts.len() < 4 || num_threads <= 1 {
            return Ok(texts.iter().map(|t| self.encode(t, add_eos)).collect());
        }

        let pool = crate::kernels::global_thread_pool();
        let workers = pool
            .effective_worker_count(num_threads)
            .min(texts.len())
            .min(crate::kernels::MAX_STACK_TASKS);
        if workers <= 1 {
            return Ok(texts.iter().map(|t| self.encode(t, add_eos)).collect());
        }

        let n = texts.len();
        let mut seqs: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
        let seqs_ptr = seqs.as_mut_ptr() as usize;
        let next_idx = std::sync::atomic::AtomicUsize::new(0);

        let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] =
            std::array::from_fn(|_| None);
        for slot in tasks.iter_mut().take(workers) {
            let next_ref = &next_idx;
            *slot = Some(move || loop {
                let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let encoded = self.encode(texts[idx], add_eos);
                // SAFETY: `next_idx.fetch_add(1)` assigns each `idx < n` to at most one worker,
                // so `(seqs_ptr as *mut Vec<u32>).add(idx)` is uniquely owned for the duration
                // of this write, and `execute_batch_scoped_slice` joins all workers with
                // Release/Acquire synchronization before `seqs` is read on the caller thread.
                unsafe {
                    *(seqs_ptr as *mut Vec<u32>).add(idx) = encoded;
                }
            });
        }

        pool.execute_batch_scoped_slice(&mut tasks[..workers])?;
        Ok(seqs)
    }

    /// Decodes a sequence of token IDs back into a String according to the model family.
    pub fn decode(&self, token_ids: &[u32]) -> String {
        let mut byte_buf: Vec<u8> = Vec::new();

        for &id in token_ids {
            if id == self.eos_token_id {
                if let Some(tok) = self.id_to_token.get(id as usize) {
                    byte_buf.extend_from_slice(tok.as_bytes());
                } else {
                    byte_buf.extend_from_slice(TOKEN_EOS_QWEN.as_bytes());
                }
            } else if let Some(tok) = self.id_to_token.get(id as usize) {
                if self.special_tokens.contains(tok) {
                    byte_buf.extend_from_slice(tok.as_bytes());
                } else {
                    match self.model_family {
                        TokenizerModel::Gpt2 => {
                            let bytes = unicode_str_to_bytes(tok);
                            byte_buf.extend_from_slice(&bytes);
                        }
                        TokenizerModel::SentencePiece => {
                            let s = tok.replace('\u{2581}', " ");
                            byte_buf.extend_from_slice(s.as_bytes());
                        }
                        TokenizerModel::WordPiece => {
                            if let Some(stripped) = tok.strip_prefix("##") {
                                byte_buf.extend_from_slice(stripped.as_bytes());
                            } else {
                                if !byte_buf.is_empty() && byte_buf.last() != Some(&b' ') {
                                    byte_buf.push(b' ');
                                }
                                byte_buf.extend_from_slice(tok.as_bytes());
                            }
                        }
                        TokenizerModel::Fallback => {
                            byte_buf.extend_from_slice(tok.as_bytes());
                        }
                    }
                }
            } else if self.is_fallback {
                match id {
                    151644 => byte_buf.extend_from_slice(TOKEN_IM_START.as_bytes()),
                    151645 => byte_buf.extend_from_slice(TOKEN_IM_END.as_bytes()),
                    _ => {}
                }
            }
        }

        String::from_utf8_lossy(&byte_buf).to_string()
    }

    /// Splits text into alternating regular and special token slices using dynamic special tokens.
    pub fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<(bool, &'a str)> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<(&str, usize)> = self
            .special_tokens
            .iter()
            .filter_map(|s| {
                let spec = s.as_str();
                if spec.is_empty() {
                    None
                } else {
                    text.find(spec).map(|pos| (spec, pos))
                }
            })
            .collect();
        if candidates.is_empty() {
            return vec![(false, text)];
        }

        let mut result = Vec::new();
        let mut cursor = 0usize;

        while cursor < text.len() {
            if candidates.is_empty() {
                result.push((false, &text[cursor..]));
                break;
            }
            let mut earliest_pos = usize::MAX;
            let mut matched_len = 0usize;
            let mut i = 0usize;

            while i < candidates.len() {
                let (spec, mut pos) = candidates[i];
                if pos < cursor {
                    if let Some(rel) = text[cursor..].find(spec) {
                        pos = cursor + rel;
                        candidates[i].1 = pos;
                    } else {
                        candidates.swap_remove(i);
                        continue;
                    }
                }
                if pos < earliest_pos || (pos == earliest_pos && spec.len() > matched_len) {
                    earliest_pos = pos;
                    matched_len = spec.len();
                }
                i += 1;
            }

            if earliest_pos == usize::MAX {
                result.push((false, &text[cursor..]));
                break;
            }
            if earliest_pos > cursor {
                result.push((false, &text[cursor..earliest_pos]));
            }
            let next_cursor = earliest_pos + matched_len;
            result.push((true, &text[earliest_pos..next_cursor]));
            cursor = next_cursor;
        }

        result
    }

    #[inline]
    fn get_bpe_rank(&self, left: &str, right: &str) -> Option<usize> {
        if !self.bpe_ranks_fast.is_empty() {
            let key = StrPair(left, right);
            self.bpe_ranks_fast.get(&key as &dyn PairKey).copied()
        } else {
            self.bpe_ranks.get(&(left.to_string(), right.to_string())).copied()
        }
    }

    /// Encodes a single GPT-2 / Qwen pre-tokenized chunk using byte-to-unicode mapping and BPE.
    fn encode_gpt2_chunk(&self, chunk: &str, out: &mut Vec<u32>, allow_special: bool) {
        if chunk.is_empty() {
            return;
        }

        // Convert chunk bytes to byte-encoded Unicode representation
        let u_str = bytes_to_unicode_str(chunk.as_bytes());

        // 1. Direct vocabulary lookup (exact match on byte-encoded string or raw chunk)
        if let Some(id) = self.lookup_token_id(&u_str, allow_special) {
            out.push(id);
            return;
        }
        if let Some(id) = self.lookup_token_id(chunk, allow_special) {
            out.push(id);
            return;
        }

        if self.bpe_ranks.is_empty() {
            self.encode_greedy_or_bytes(&u_str, out, allow_special);
            return;
        }

        // 2. Split into unicode characters using byte ranges in u_str (zero String clones)
        let mut char_ranges: Vec<(usize, usize)> = Vec::with_capacity(u_str.len());
        {
            let mut offs = 0usize;
            for c in u_str.chars() {
                let len = c.len_utf8();
                char_ranges.push((offs, offs + len));
                offs += len;
            }
        }
        let n_syms = char_ranges.len();
        if n_syms == 0 {
            return;
        }

        let run_start: Vec<usize> = char_ranges.iter().map(|r| r.0).collect();
        let mut run_end: Vec<usize> = char_ranges.iter().map(|r| r.1).collect();
        let mut prev: Vec<i32> = (0..n_syms as i32).map(|i| i - 1).collect();
        let mut next: Vec<i32> = {
            let mut v: Vec<i32> = (1..n_syms as i32).collect();
            v.push(-1);
            v
        };
        let mut alive = vec![true; n_syms];
        let mut version = vec![0u32; n_syms];

        // 3. O(n log n) BPE merging via min-heap ordered by (rank, left_idx)
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(usize, usize, u32, u32, usize)>> =
            std::collections::BinaryHeap::with_capacity(n_syms);
        for l in 0..n_syms.saturating_sub(1) {
            let r = l + 1;
            let left_slice = &u_str[run_start[l]..run_end[l]];
            let right_slice = &u_str[run_start[r]..run_end[r]];
            if let Some(rank) = self.get_bpe_rank(left_slice, right_slice) {
                heap.push(std::cmp::Reverse((rank, l, 0, 0, r)));
            }
        }

        while let Some(std::cmp::Reverse((_rank, l, ver_l, ver_r, r))) = heap.pop() {
            if !alive[l] || !alive[r] || next[l] != r as i32 || version[l] != ver_l || version[r] != ver_r {
                continue;
            }

            // Merge l and r: l absorbs r
            run_end[l] = run_end[r];
            alive[r] = false;
            version[l] = version[l].wrapping_add(1);
            let rr = next[r];
            next[l] = rr;
            if rr != -1 {
                prev[rr as usize] = l as i32;
            }

            if prev[l] != -1 {
                let p = prev[l] as usize;
                let left_slice = &u_str[run_start[p]..run_end[p]];
                let right_slice = &u_str[run_start[l]..run_end[l]];
                if let Some(new_rank) = self.get_bpe_rank(left_slice, right_slice) {
                    heap.push(std::cmp::Reverse((new_rank, p, version[p], version[l], l)));
                }
            }
            if rr != -1 {
                let r_idx = rr as usize;
                let left_slice = &u_str[run_start[l]..run_end[l]];
                let right_slice = &u_str[run_start[r_idx]..run_end[r_idx]];
                if let Some(new_rank) = self.get_bpe_rank(left_slice, right_slice) {
                    heap.push(std::cmp::Reverse((new_rank, l, version[l], version[r_idx], r_idx)));
                }
            }
        }

        // 4. Output token IDs
        let mut curr = 0i32;
        while curr != -1 {
            let sym = &u_str[run_start[curr as usize]..run_end[curr as usize]];
            if let Some(id) = self.lookup_token_id(sym, allow_special) {
                out.push(id);
            } else {
                self.encode_greedy_or_bytes(sym, out, allow_special);
            }
            curr = next[curr as usize];
        }
    }

    /// Encodes a segment using SentencePiece prefix underscore convention.
    /// Implements a llama.cpp-style SPM tokenizer (`llm_tokenizer_spm`,
    /// llama-vocab.cpp). `segment` is already normalized (spaces escaped to
    /// U+2581 by the same rule as llama's `escape_whitespace`). The merge is
    /// score-driven: adjacent symbol runs whose concatenation IS a vocabulary
    /// token queue a job scored by that token's `tokenizer.ggml.scores` value;
    /// the queue pops the highest score first (ties: smallest left index), the
    /// merge refreshes neighboring joins, and surviving runs emit directly,
    /// recurse through `rev_merge` (left-first), or fall back to `<0xXX>` byte
    /// tokens - llama's `resegment` contract, iteratively.
    fn encode_sentencepiece(&self, segment: &str, out: &mut Vec<u32>, allow_special: bool) {
        let spm_text: String = segment.replace(' ', "\u{2581}");

        // Mock/synthetic SPM vocabularies without GGUF score arrays have no
        // merge priorities -- llama.cpp would byte-fallback through `<0xXX>` tokens
        // they do not even contain; keep the legacy longest-prefix greedy
        // fallback so tiny test fixtures stay self-consistent.
        if self.spm_scores.is_empty() {
            self.encode_greedy_or_bytes(&spm_text, out, allow_special);
            return;
        }
        // UTF-8 char chain: byte-slice anchors and doubly-linked ids (char idx).
        let mut char_ranges: Vec<(usize, usize)> = Vec::with_capacity(spm_text.len());
        {
            let mut offs = 0usize;
            for c in spm_text.chars() {
                let len = c.len_utf8();
                char_ranges.push((offs, offs + len));
                offs += len;
            }
        }
        let n_syms = char_ranges.len();
        if n_syms == 0 {
            return;
        }
        let run_start: Vec<usize> = char_ranges.iter().map(|r| r.0).collect();
        let mut run_end: Vec<usize> = char_ranges.iter().map(|r| r.1).collect();
        let mut prev: Vec<i32> = (0..n_syms as i32).map(|i| i - 1).collect();
        let mut next: Vec<i32> = {
            let mut v: Vec<i32> = (1..n_syms as i32).collect();
            v.push(-1);
            v
        };
        let mut alive: Vec<bool> = vec![true; n_syms];
        let mut work_queue: std::collections::BinaryHeap<SpmBigramJob> = std::collections::BinaryHeap::new();
        let mut rev_merge: HashMap<(usize, usize), (usize, usize)> = HashMap::new();

        // llama `try_add_bigram`: only joins whose WHOLE text is a vocab token
        // earn a queue slot / rev_merge record.
        macro_rules! try_add_bigram {
            ($l:expr, $r:expr) => {
                if $l >= 0 && $r >= 0 {
                    let l = $l as usize;
                    let r = $r as usize;
                    if l < n_syms && r < n_syms && run_end[l] == run_start[r] {
                        let start = run_start[l];
                        let end = run_end[r];
                        let text = &spm_text[start..end];
                        if let Some(tok) = self.lookup_token_id(text, allow_special) {
                            if let Some(&score) = self.spm_scores.get(tok as usize) {
                                work_queue.push(SpmBigramJob {
                                    score: spm_score_key(score),
                                    left: l,
                                    size: end - start,
                                });
                                rev_merge.insert((start, end), (l, r));
                            }
                        }
                    }
                }
            };
        }

        for i in 1..n_syms {
            try_add_bigram!((i - 1) as i32, i as i32);
        }

        while let Some(job) = work_queue.pop() {
            let l = job.left;
            if !alive[l] || next[l] < 0 {
                continue;
            }
            let r = next[l] as usize;
            // stale checks (llama: either side already merged away, or the
            // chain sizes no longer match the queued job).
            if !alive[r] {
                continue;
            }
            let l_size = run_end[l] - run_start[l];
            let r_size = run_end[r] - run_start[r];
            if l_size + r_size != job.size {
                continue;
            }
            // merge the right run into the left one and relink
            run_end[l] = run_end[r];
            alive[r] = false;
            next[l] = next[r];
            let nextr = next[r];
            if nextr >= 0 {
                prev[nextr as usize] = l as i32;
            }
            try_add_bigram!(prev[l], l as i32);
            try_add_bigram!(l as i32, next[l]);
        }

        // Emit in chain order (llama resegments each surviving top-level symbol
        // AFTER the previous one, and each recursively left-first).
        let mut todo: Vec<(usize, usize)> = Vec::new();
        for i in 0..n_syms {
            if !alive[i] {
                continue;
            }
            todo.clear();
            todo.push((run_start[i], run_end[i]));
            while let Some((start, end)) = todo.pop() {
                let text = &spm_text[start..end];
                if let Some(tok) = self.lookup_token_id(text, allow_special) {
                    out.push(tok);
                    continue;
                }
                if let Some(&(l, r)) = rev_merge.get(&(start, end)) {
                    // push right first so the left constituent pops (llama binds
                    // `rev_merge[text] = (left, right)` at queue time)
                    todo.push((run_start[r], run_end[r]));
                    todo.push((run_start[l], run_end[l]));
                    continue;
                }
                // byte fallback: `<0xXX>` tokens, one per byte (llama byte_to_token)
                const HEX: [u8; 16] = *b"0123456789ABCDEF";
                for &byt in spm_text.as_bytes()[start..end].iter() {
                    let buf = format!(
                        "<0x{}{}>",
                        HEX[(byt >> 4) as usize] as char,
                        HEX[(byt & 15) as usize] as char
                    );
                    if let Some(&tok) = self.token_to_id.get(&buf) {
                        out.push(tok);
                    }
                }
            }
        }
        let _ = (prev, next, alive);
    }

    /// Encodes a segment using WordPiece (BERT) subword matching.
    fn encode_wordpiece(&self, segment: &str, out: &mut Vec<u32>, allow_special: bool) {
        const MAX_INPUT_CHARS_PER_WORD: usize = 200;
        let mut sub_scratch = String::new();
        let mut chars: Vec<char> = Vec::new();
        let mut sub_tokens: Vec<u32> = Vec::new();

        for word in segment.split_whitespace() {
            if let Some(id) = self.lookup_token_id(word, allow_special) {
                out.push(id);
                continue;
            }

            chars.clear();
            for (idx, ch) in word.chars().enumerate() {
                if idx >= MAX_INPUT_CHARS_PER_WORD {
                    chars.push(ch);
                    break;
                }
                chars.push(ch);
            }
            if chars.len() > MAX_INPUT_CHARS_PER_WORD {
                if let Some(unk_id) = self.unk_token_id.or_else(|| self.token_to_id.get("[UNK]").copied()) {
                    out.push(unk_id);
                } else {
                    out.push(self.pad_token_id.unwrap_or(0));
                }
                continue;
            }

            let mut start = 0;
            let mut is_bad = false;
            sub_tokens.clear();

            while start < chars.len() {
                let mut end = chars.len();
                let mut cur_substr_id = None;

                while start < end {
                    sub_scratch.clear();
                    if start > 0 {
                        sub_scratch.push_str("##");
                    }
                    for &ch in &chars[start..end] {
                        sub_scratch.push(ch);
                    }
                    if let Some(id) = self.lookup_token_id(sub_scratch.as_str(), allow_special) {
                        cur_substr_id = Some(id);
                        break;
                    }
                    end -= 1;
                }

                if let Some(id) = cur_substr_id {
                    sub_tokens.push(id);
                    start = end;
                } else {
                    is_bad = true;
                    break;
                }
            }

            if is_bad {
                if let Some(unk_id) = self.unk_token_id.or_else(|| self.token_to_id.get("[UNK]").copied()) {
                    out.push(unk_id);
                } else {
                    self.encode_greedy_or_bytes(word, out, allow_special);
                }
            } else {
                out.extend_from_slice(&sub_tokens);
            }
        }
    }

    /// Byte-level fallback or greedy character lookup for minimal models.
    fn encode_greedy_or_bytes(&self, segment: &str, out: &mut Vec<u32>, allow_special: bool) {
        let mut chars = segment;
        while !chars.is_empty() {
            let mut matched = false;
            let max_check = chars.len().min(32);
            for len in (1..=max_check).rev() {
                if chars.is_char_boundary(len) {
                    let sub = &chars[..len];
                    if let Some(id) = self.lookup_token_id(sub, allow_special) {
                        out.push(id);
                        chars = &chars[len..];
                        matched = true;
                        break;
                    }
                }
            }

            if !matched {
                let first_ch = chars.chars().next().unwrap();
                let ch_len = first_ch.len_utf8();
                let mut buf = [0u8; 4];
                let ch_str = first_ch.encode_utf8(&mut buf);

                if let Some(id) = self.lookup_token_id(ch_str, allow_special) {
                    out.push(id);
                } else if let Some(&raw_b) = self.unicode_to_byte.get(&first_ch) {
                    let mut b_buf = [0u8; 4];
                    let byte_ch = raw_b as char;
                    let byte_str = byte_ch.encode_utf8(&mut b_buf);
                    if let Some(id) = self.lookup_token_id(byte_str, allow_special) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_token_id {
                        out.push(unk);
                    } else if let Some(fallback_id) =
                        self.safe_oov_fallback_id(raw_b as u32, allow_special)
                    {
                        out.push(fallback_id);
                    }
                } else if let Some(unk) = self.unk_token_id {
                    out.push(unk);
                } else if let Some(fallback_id) =
                    self.safe_oov_fallback_id(first_ch as u32, allow_special)
                {
                    out.push(fallback_id);
                }
                chars = &chars[ch_len..];
            }
        }
    }

    // Standard Prompt Formatters

    /// Formats an asymmetric query for embedding models: `"Instruct: {task}\nQuery:{query}<|endoftext|>"`.
    pub fn format_query(task: &str, query: &str) -> String {
        if task.is_empty() {
            format!("Query:{}<|endoftext|>", query)
        } else {
            format!("Instruct: {}\nQuery:{}<|endoftext|>", task, query)
        }
    }

    /// Formats a GERu Position-0 Attention Sink Anchor document: `"- {doc}<|endoftext|>"`.
    pub fn format_document_geru(doc: &str) -> String {
        format!("- {}<|endoftext|>", doc)
    }

    /// Formats a cross-encoder rerank prompt using the canonical ChatML template.
    pub fn format_rerank_prompt(instruct: &str, query: &str, doc: &str) -> String {
        if instruct.is_empty() {
            format!(
                "<|im_start|>user\nQuery: {}\nDocument: {}<|im_end|>\n<|im_start|>assistant\n",
                query, doc
            )
        } else {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\nQuery: {}\nDocument: {}<|im_end|>\n<|im_start|>assistant\n",
                instruct, query, doc
            )
        }
    }
}

fn is_bracketed_special_token(s: &str) -> bool {
    if s.starts_with("<0x") {
        return false;
    }
    (s.starts_with("<|") && s.ends_with("|>") && s.len() >= 4)
        || (s.starts_with('<') && s.ends_with('>') && s.len() >= 3 && !s.contains(' '))
        || (s.starts_with('[')
            && s.ends_with(']')
            && s.len() >= 3
            && s[1..s.len() - 1]
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
}
