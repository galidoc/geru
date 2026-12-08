"""Generate and SHA-256 verify PyTorch Golden Oracle reference embeddings from HuggingFace Safetensors.

Uses official HuggingFace Transformers (`AutoTokenizer`, `AutoModel`, `last_token_pool`,
`F.normalize`) on PyTorch CPU:
- `harrier` (`microsoft/harrier-oss-v1-0.6b`): `torch.float32` primary oracle + `torch.bfloat16` baseline
- `qwen3_4b` (`Qwen/Qwen3-Embedding-4B`): `torch.bfloat16` primary oracle (`low_cpu_mem_usage=True`)
- `qwen3_8b` (`Qwen/Qwen3-Embedding-8B`): `torch.bfloat16` primary oracle (`low_cpu_mem_usage=True`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from common import (
    display_repo_relative,
    load_manifest,
    resolve_hf_model_dir,
    resolve_models_dir,
    resolve_oracle_dir,
    sha256_bytes,
    sha256_file,
)
from build_corpus import build_for_models
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Official last-token EOS pooling from Harrier and Qwen3-Embedding model cards."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def _rss_mib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def oracle_is_valid(model_oracle_dir: Path) -> bool:
    """Check whether `manifest.json`, `suite_spec.json`, and oracle `.f32` files exist and pass SHA-256."""
    manifest_path = model_oracle_dir / "manifest.json"
    spec_path = model_oracle_dir / "suite_spec.json"
    if not manifest_path.is_file() or not spec_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    emb_path = model_oracle_dir / manifest["primary_oracle_file"]
    if not emb_path.is_file():
        return False
    if sha256_file(spec_path) != manifest["suite_spec_sha256"]:
        return False
    if sha256_file(emb_path) != manifest["primary_oracle_sha256"]:
        return False
    sec_file = manifest.get("secondary_oracle_file")
    if sec_file:
        sec_path = model_oracle_dir / sec_file
        sec_sha = manifest.get("secondary_oracle_sha256")
        if not sec_path.is_file() or not sec_sha or sha256_file(sec_path) != sec_sha:
            return False
    return True


def select_device(requested: str, model_key: str) -> str:
    """Resolve torch execution device (`cuda` or `cpu`) with VRAM guard for `auto`."""
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")
        return "cuda"
    if requested != "auto":
        raise ValueError(f"Unsupported --device value: {requested}")
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"
    min_gib = 4.0 if model_key == "harrier" else (18.0 if model_key == "qwen3_8b" else 12.0)
    free_gib = free_bytes / (1024 ** 3)
    if free_gib >= min_gib:
        return "cuda"
    print(
        f"[ORACLE] Auto-device fallback to CPU for {model_key}: "
        f"free CUDA VRAM {free_gib:.2f} GiB < required {min_gib:.1f} GiB.",
        flush=True,
    )
    return "cpu"


@torch.no_grad()
def run_hf_oracle_pass(
    hf_dir: Path,
    texts: list[str],
    expected_token_ids: list[list[int]],
    dtype: torch.dtype,
    label: str,
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Run exact PyTorch AutoModel inference grouped cleanly by equal sequence length (zero padding)."""
    print(
        f"\n[ORACLE] Loading {label} from {display_repo_relative(hf_dir)} (dtype={dtype}, device={device}, RSS={_rss_mib():.1f} MiB)...",
        flush=True,
    )
    t_load = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir), padding_side="left")
    for idx, (txt, exp_ids) in enumerate(zip(texts, expected_token_ids)):
        got_ids = tokenizer.encode(txt, add_special_tokens=True)
        if got_ids != exp_ids:
            raise RuntimeError(
                f"AutoTokenizer mismatch at text {idx}: got {got_ids[:8]} vs expected {exp_ids[:8]}"
            )
    print(f"  [VERIFIED] AutoTokenizer matched suite_spec token IDs on {len(texts)}/{len(texts)} items.", flush=True)

    model = None
    try:
        try:
            model = AutoModel.from_pretrained(
                str(hf_dir),
                dtype=dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
        except (TypeError, ValueError, RuntimeError):
            model = AutoModel.from_pretrained(
                str(hf_dir),
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
        model = model.to(device)
        model.eval()
        load_sec = time.perf_counter() - t_load
        peak_rss = _rss_mib()
        dim = int(model.config.hidden_size)
        out_embs = np.zeros((len(expected_token_ids), dim), dtype=np.float32)

        by_len: dict[int, list[int]] = {}
        for idx, ids in enumerate(expected_token_ids):
            by_len.setdefault(len(ids), []).append(idx)

        batches: list[list[int]] = []
        for seq_len in sorted(by_len.keys()):
            idxs = by_len[seq_len]
            if seq_len > 512:
                max_bs = 1
            else:
                max_bs = 4 if seq_len <= 128 else (2 if seq_len <= 256 else 1)
            for start in range(0, len(idxs), max_bs):
                batches.append(idxs[start : start + max_bs])

        t0 = time.perf_counter()
        done_items = 0
        done_tokens = 0
        total_tokens = sum(len(ids) for ids in expected_token_ids)

        for b_i, batch_idxs in enumerate(batches):
            input_ids = torch.tensor([expected_token_ids[i] for i in batch_idxs], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            pooled = last_token_pool(outputs.last_hidden_state, attention_mask)
            normed = F.normalize(pooled.to(torch.float32), p=2, dim=1)
            out_embs[batch_idxs] = normed.cpu().numpy()

            done_items += len(batch_idxs)
            done_tokens += int(input_ids.numel())
            peak_rss = max(peak_rss, _rss_mib())
            if (b_i + 1) % 25 == 0 or done_items == len(expected_token_ids):
                elapsed = time.perf_counter() - t0
                tok_s = done_tokens / max(elapsed, 1e-6)
                print(
                    f"  [{label}] {done_items:3d}/{len(expected_token_ids)} texts | "
                    f"{done_tokens:5d}/{total_tokens} tok ({tok_s:6.1f} tok/s, RSS={_rss_mib():.0f} MiB)",
                    flush=True,
                )

        test_idx = batches[0][0]
        single_ids = torch.tensor([expected_token_ids[test_idx]], dtype=torch.long, device=device)
        single_mask = torch.ones_like(single_ids, dtype=torch.long, device=device)
        single_out = model(input_ids=single_ids, attention_mask=single_mask)
        single_emb = F.normalize(
            last_token_pool(single_out.last_hidden_state, single_mask).to(torch.float32), p=2, dim=1
        )[0].cpu().numpy()
        batch_vs_single_cos = float(np.dot(out_embs[test_idx], single_emb))
        batch_vs_single_linf = float(np.max(np.abs(out_embs[test_idx] - single_emb)))

        stats = {
            "label": label,
            "dtype": str(dtype),
            "device": device,
            "dim": dim,
            "num_texts": len(expected_token_ids),
            "total_tokens": total_tokens,
            "load_seconds": round(load_sec, 3),
            "compute_seconds": round(time.perf_counter() - t0, 3),
            "peak_rss_mib": round(peak_rss, 1),
            "equal_len_batch_vs_single_cos": batch_vs_single_cos,
            "equal_len_batch_vs_single_linf": batch_vs_single_linf,
        }
        return out_embs, stats
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            f"CUDA out of memory while running {label} on {device}; retry with `--device cpu`."
        ) from exc
    finally:
        if model is not None:
            del model
        del tokenizer
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_sanity_anchor(spec: dict, embs: np.ndarray, label: str) -> dict:
    """Compute README sanity query-document cosine similarity matrix."""
    sa = spec["sanity_anchor"]
    sim_matrix = (embs[sa["query_indices"]] @ embs[sa["doc_indices"]].T).tolist()
    result: dict = {"computed_matrix": sim_matrix}
    if sa.get("published_scores") is not None:
        max_diff = float(
            np.max(np.abs(np.array(sim_matrix, dtype=np.float64) - np.array(sa["published_scores"], dtype=np.float64)))
        )
        print(f"  [README DIFF - {label}]: max |computed - published| = {max_diff:.6f}", flush=True)
        result["published_matrix"] = sa["published_scores"]
        result["max_abs_diff_vs_published"] = max_diff
    return result


def generate_for_model(
    model_key: str,
    spec: dict,
    oracle_root: Path,
    models_dir: Path,
    force: bool,
    device: str = "auto",
    fp32_only: bool = False,
) -> None:
    """Generate and cryptographically seal PyTorch oracle pack for `model_key`."""
    model_oracle_dir = oracle_root / model_key
    if not force and oracle_is_valid(model_oracle_dir):
        print(
            f"[ORACLE] SHA-256 verified existing oracle pack in {display_repo_relative(model_oracle_dir)}",
            flush=True,
        )
        return

    build_for_models(only=model_key, force=force, output_dir=oracle_root)
    suite_spec_path = model_oracle_dir / "suite_spec.json"
    suite_spec = json.loads(suite_spec_path.read_text(encoding="utf-8"))
    hf_dir = resolve_hf_model_dir(spec["hf_subdir"], models_dir=models_dir)
    actual_device = select_device(device, model_key)
    long_context_count = len(suite_spec.get("pillar2_long_context", []))

    if model_key == "harrier":
        embs_fp32, stats_fp32 = run_hf_oracle_pass(
            hf_dir,
            suite_spec["texts"],
            suite_spec["hf_token_ids"],
            torch.float32,
            "harrier-0.6b-fp32",
            device=actual_device,
        )
        sanity_fp32 = check_sanity_anchor(suite_spec, embs_fp32, "harrier-0.6b-fp32")
        fp32_bytes = embs_fp32.astype("<f4").tobytes()
        (model_oracle_dir / "oracle_fp32.f32").write_bytes(fp32_bytes)

        manifest_out: dict = {
            "model_id": spec["repo_id"],
            "upstream_commit_sha": spec["commit_sha"],
            "upstream_files": spec["files"],
            "torch_version": torch.__version__,
            "device": actual_device,
            "suite_version": 2,
            "long_context_count": long_context_count,
            "dim": spec["hidden_size"],
            "num_texts": suite_spec["num_unique_texts"],
            "total_tokens": suite_spec["total_hf_tokens"],
            "primary_oracle_file": "oracle_fp32.f32",
            "primary_oracle_dtype": "torch.float32",
            "primary_oracle_sha256": sha256_bytes(fp32_bytes),
            "suite_spec_sha256": sha256_bytes(suite_spec_path.read_bytes()),
            "fp32_run_stats": stats_fp32,
            "sanity_anchor_fp32": sanity_fp32,
        }

        if not fp32_only:
            embs_bf16, stats_bf16 = run_hf_oracle_pass(
                hf_dir,
                suite_spec["texts"],
                suite_spec["hf_token_ids"],
                torch.bfloat16,
                "harrier-0.6b-bf16",
                device=actual_device,
            )
            sanity_bf16 = check_sanity_anchor(suite_spec, embs_bf16, "harrier-0.6b-bf16")
            bf16_bytes = embs_bf16.astype("<f4").tobytes()
            (model_oracle_dir / "oracle_bf16.f32").write_bytes(bf16_bytes)
            manifest_out.update(
                {
                    "secondary_oracle_file": "oracle_bf16.f32",
                    "secondary_oracle_dtype": "torch.bfloat16",
                    "secondary_oracle_sha256": sha256_bytes(bf16_bytes),
                    "bf16_run_stats": stats_bf16,
                    "sanity_anchor_bf16": sanity_bf16,
                }
            )
    else:
        bf16_label = "qwen3-8b-bf16" if model_key == "qwen3_8b" else f"{model_key.replace('_', '-')}-bf16"
        embs_bf16, stats_bf16 = run_hf_oracle_pass(
            hf_dir,
            suite_spec["texts"],
            suite_spec["hf_token_ids"],
            torch.bfloat16,
            bf16_label,
            device=actual_device,
        )
        sanity_bf16 = check_sanity_anchor(suite_spec, embs_bf16, bf16_label)
        bf16_bytes = embs_bf16.astype("<f4").tobytes()
        (model_oracle_dir / "oracle_bf16.f32").write_bytes(bf16_bytes)

        manifest_out = {
            "model_id": spec["repo_id"],
            "upstream_commit_sha": spec["commit_sha"],
            "upstream_files": spec["files"],
            "torch_version": torch.__version__,
            "device": actual_device,
            "suite_version": 2,
            "long_context_count": long_context_count,
            "dim": spec["hidden_size"],
            "num_texts": suite_spec["num_unique_texts"],
            "total_tokens": suite_spec["total_hf_tokens"],
            "primary_oracle_file": "oracle_bf16.f32",
            "primary_oracle_dtype": "torch.bfloat16",
            "primary_oracle_sha256": sha256_bytes(bf16_bytes),
            "suite_spec_sha256": sha256_bytes(suite_spec_path.read_bytes()),
            "bf16_run_stats": stats_bf16,
            "sanity_anchor_bf16": sanity_bf16,
        }

    (model_oracle_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify PyTorch Golden Oracle reference packs.")
    parser.add_argument("--only", choices=["harrier", "qwen3_4b", "qwen3_8b", "all"], default="all")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch intra-op CPU threads (default: 8).")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device for PyTorch oracle pass (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target oracle directory (default: benchmarks/.cache/oracle).",
    )
    parser.add_argument(
        "--fp32-only",
        action="store_true",
        help="Generate only FP32 oracle for harrier (useful for fast CPU smoke verification).",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate oracle vectors even if SHA-256 matches.")
    parser.add_argument("--verify-only", action="store_true", help="Fail unless sealed oracle packs already verify.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    oracle_root = args.output_dir if args.output_dir is not None else resolve_oracle_dir()
    models_dir = resolve_models_dir()
    manifest = load_manifest()["models"]
    targets = [k for k in manifest.keys() if k in ("harrier", "qwen3_4b", "qwen3_8b")] if args.only == "all" else [args.only]

    print(
        f"[ORACLE DIR] {display_repo_relative(oracle_root)} (PyTorch {torch.__version__}, device={args.device})",
        flush=True,
    )
    for key in targets:
        if args.verify_only:
            if not oracle_is_valid(oracle_root / key):
                raise FileNotFoundError(
                    f"Oracle pack invalid or missing in {display_repo_relative(oracle_root / key)}. Run `pixi run oracle --only {key}`."
                )
            print(f"[ORACLE OK] {display_repo_relative(oracle_root / key)} verified.", flush=True)
        else:
            generate_for_model(
                key,
                manifest[key],
                oracle_root,
                models_dir,
                args.force,
                device=args.device,
                fp32_only=args.fp32_only,
            )


if __name__ == "__main__":
    main()
