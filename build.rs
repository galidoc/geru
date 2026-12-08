// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

use std::path::Path;
use std::process::Command;

fn read_git_short_sha() -> String {
    let Ok(out) = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
    else {
        return "unknown".to_string();
    };
    if !out.status.success() {
        return "unknown".to_string();
    }
    let trimmed = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_alphanumeric()) {
        "unknown".to_string()
    } else {
        trimmed
    }
}

fn emit_git_rerun_watches() {
    let head_path = Path::new(".git/HEAD");
    if !head_path.is_file() {
        return;
    }
    println!("cargo:rerun-if-changed=.git/HEAD");
    if let Ok(head_contents) = std::fs::read_to_string(head_path) {
        let trimmed = head_contents.trim();
        if let Some(ref_rel) = trimmed.strip_prefix("ref: ") {
            let ref_rel = ref_rel.trim();
            if !ref_rel.is_empty() && !ref_rel.contains("..") && !ref_rel.starts_with('/') {
                let ref_disk = Path::new(".git").join(ref_rel);
                if ref_disk.is_file() {
                    println!("cargo:rerun-if-changed=.git/{}", ref_rel.replace('\\', "/"));
                }
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    emit_git_rerun_watches();

    let git_sha = read_git_short_sha();
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());

    println!("cargo:rustc-env=GERU_BUILD_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=GERU_BUILD_TARGET={target}");
    println!("cargo:rustc-env=GERU_BUILD_PROFILE={profile}");
}
