// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Constant-time Bearer token authentication helpers.

/// Compares two byte slices in constant time with respect to the expected secret bytes.
pub fn constant_time_eq(expected: &[u8], provided: &[u8]) -> bool {
    let mut diff = expected.len() ^ provided.len();
    for (i, &exp_byte) in expected.iter().enumerate() {
        let prov_byte = if i < provided.len() { provided[i] } else { 0 };
        diff |= (exp_byte ^ prov_byte) as usize;
    }
    core::hint::black_box(diff) == 0
}

/// Verifies an HTTP `Authorization` header against an optional configured Bearer API key.
///
/// When `expected_key` is `None`, authentication is disabled and all requests are authorized.
pub fn authorize_bearer(expected_key: Option<&str>, auth_header: Option<&str>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    let Some(header) = auth_header else {
        return false;
    };
    let Some(prefix) = header.get(..7) else {
        return false;
    };
    if !prefix.eq_ignore_ascii_case("bearer ") {
        return false;
    }
    let token = &header[7..];
    if token.is_empty() {
        return false;
    }
    constant_time_eq(expected.as_bytes(), token.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_matches_exact_bytes_only() {
        assert!(constant_time_eq(b"secret-123", b"secret-123"));
        assert!(!constant_time_eq(b"secret-123", b"secret-124"));
        assert!(!constant_time_eq(b"secret-123", b"secret-12"));
        assert!(!constant_time_eq(b"secret-123", b"secret-1234"));
        assert!(!constant_time_eq(b"secret-123", b""));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn authorize_bearer_handles_optional_and_case_insensitive_scheme() {
        assert!(authorize_bearer(None, None));
        assert!(authorize_bearer(None, Some("Basic abc")));

        assert!(authorize_bearer(Some("tok-xyz"), Some("Bearer tok-xyz")));
        assert!(authorize_bearer(Some("tok-xyz"), Some("bearer tok-xyz")));
        assert!(!authorize_bearer(Some("tok-xyz"), None));
        assert!(!authorize_bearer(Some("tok-xyz"), Some("Bearer ")));
        assert!(!authorize_bearer(Some("tok-xyz"), Some("Bearer wrong")));
        assert!(!authorize_bearer(Some("tok-xyz"), Some("Basic tok-xyz")));
        assert!(!authorize_bearer(Some("tok-xyz"), Some("Bearer tok-xyz ")));
    }
}
