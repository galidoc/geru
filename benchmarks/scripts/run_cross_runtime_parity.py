"""Run full 5-pillar direct cross-runtime parity against the PyTorch BF16 golden oracle.

Evaluates all N=451 prompts from `benchmarks/.cache/oracle/<model>/suite_spec.json`
and `oracle_bf16.f32` across CPU (`geru_cpu`, `llamacpp_cpu`) and GPU (`geru_cuda`,
`llamacpp_cuda`, `tei_gpu`, `vllm_offline_gpu`, `vllm_gpu`) runtimes, evaluating each runtime on:
  - Pillar 1: Tokenizer Exact Match (451/451 overall + 36/36 adversarial edge cases;
              `vllm_gpu` uses `AutoTokenizer` when available)
  - Pillar 2: Cosine Distribution (Mean/p50/p05/p01/Min vs BF16 Oracle), Raw Health
              (NaN/Inf, Max Norm Err), MRL Slice Floors, and Long-Context (N=9)
  - Pillar 3: Mini-STSBenchmark (90 pairs, Spearman*100 vs Oracle)
  - Pillar 4: Mini-BEIR SciFact (40 queries / 140 docs: nDCG@10, Top-1, Top-10 ANN)
              + 451-Prompt Cross-Index Self-Retrieval@1
  - Pillar 5: B=1 Single-Doc vs Batched Consistency (cross-regime B>=2 batching;
              GERu evaluates `*_e2e.f32` alongside B=1 vs batched checks, while HTTP
              and offline baselines score B=1 directly)

Uses Python standard library only in the main process so it runs cleanly under
both local Pixi and host Python 3, delegating vLLM calls to `--vllm-python`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from common import detect_geru_version, scrub_payload, scrub_text  # noqa: E402
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "manifests" / "models.json"
VERSIONS_PATH = REPO_ROOT / "benchmarks" / "manifests" / "versions.json"
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"
DEFAULT_LLAMACPP_DIR = REPO_ROOT / "benchmarks" / "runtimes" / "llama-cpp-cuda"
DEFAULT_LLAMACPP_CPU_DIR = REPO_ROOT / "benchmarks" / "runtimes" / "llama-cpp"
DEFAULT_GERU_BIN_DIR = REPO_ROOT / "target" / "release"
DEFAULT_TEI_BIN = Path("/usr/local/bin/text-embeddings-router")
DEFAULT_VLLM_PYTHON = Path("/opt/vllm-venv/bin/python")

GPU_RUNTIME_ORDER = (
    "geru_cuda",
    "llamacpp_cuda",
    "tei_gpu",
    "vllm_offline_gpu",
    "vllm_gpu",
)
CPU_RUNTIME_ORDER = (
    "geru_cpu",
    "llamacpp_cpu",
)
RUNTIME_ORDER = GPU_RUNTIME_ORDER + CPU_RUNTIME_ORDER

TIER1_MEAN_FLOOR = 0.9985
TIER1_P01_FLOOR = 0.9975
TIER1_MIN_FLOOR = 0.9900
TIER1_NORM_ERR_MAX = 1e-3
MRL_MEAN_FLOOR = 0.9975
MRL_MIN_FLOOR = 0.9900
LONG_CTX_MEAN_FLOOR = 0.9980
LONG_CTX_MIN_FLOOR = 0.9900
STS_WARN_DELTA = 0.20
STS_HARD_DELTA = 0.50
BEIR_ANN_TOP10_FLOOR = 95.0
SELF_RET_FLOOR = 100.0

_OFFLINE_PARITY_PREFIX = "GERU_CROSS_PARITY_WORKER_JSON:"


def _normalize_tei_dtype(dtype: str) -> str:
    return "float16" if dtype in ("half", "bfloat16") else dtype


def _precision_label_for_dtype(dtype: str) -> str:
    if dtype == "bfloat16":
        return "BF16"
    if dtype in ("float16", "half"):
        return "FP16"
    return "FP32"


def _runtime_display_meta(runtime_id: str, dtype: str) -> tuple[str, str, str]:
    prec = _precision_label_for_dtype(dtype)
    tei_prec = _precision_label_for_dtype(_normalize_tei_dtype(dtype))
    mapping = {
        "geru_cuda": ("GERu CUDA PTX (unified_fast_row)", "INT8", "CLI"),
        "geru_cpu": ("GERu CPU (unified_fast_row)", "INT8", "CLI"),
        "llamacpp_cuda": ("llama.cpp CUDA (-fa on -ngl 99 Q8_0)", "Q8_0", "HTTP Keep-Alive"),
        "llamacpp_cpu": ("llama.cpp CPU (Q8_0)", "Q8_0", "HTTP Keep-Alive"),
        "tei_gpu": (f"TEI {tei_prec} FlashAttn-2", tei_prec, "HTTP Keep-Alive"),
        "vllm_offline_gpu": (f"vLLM {prec} Offline (LLM.embed)", prec, "Offline Python"),
        "vllm_gpu": (f"vLLM {prec} Serve (/v1/embeddings)", prec, "HTTP Keep-Alive"),
    }
    return mapping[runtime_id]


def resolve_models_dir() -> Path:
    env_dir = os.environ.get("GERU_MODELS_DIR", "").strip()
    return Path(env_dir) if env_dir else REPO_ROOT / "benchmarks" / "models"


def resolve_oracle_dir() -> Path:
    env_dir = os.environ.get("GERU_ORACLE_DIR", "").strip()
    return Path(env_dir) if env_dir else REPO_ROOT / "benchmarks" / ".cache" / "oracle"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile_sorted(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile matching `src/bin/geru_parity.rs::percentile_sorted`."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _read_f32_matrix(path: Path, rows: int, dim: int) -> list[list[float]]:
    expected_bytes = rows * dim * 4
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Unexpected .f32 size at {path}: expected {expected_bytes} bytes ({rows}x{dim}), got {actual_bytes}"
        )
    raw = path.read_bytes()
    flat = struct.unpack(f"<{rows * dim}f", raw)
    return [list(flat[i * dim : (i + 1) * dim]) for i in range(rows)]


def _write_f32_matrix(path: Path, vectors: list[list[float]]) -> None:
    if not vectors:
        path.write_bytes(b"")
        return
    dim = len(vectors[0])
    flat: list[float] = []
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"Inconsistent vector dim {len(vec)} != {dim}")
        flat.extend(vec)
    path.write_bytes(struct.pack(f"<{len(flat)}f", *flat))


def load_verified_bf16_oracle(
    oracle_dir: Path, model_key: str, expected_dim: int
) -> tuple[dict[str, Any], list[list[float]], dict[str, Any]]:
    """Load and SHA-256 verify `suite_spec.json` and `oracle_bf16.f32` against `manifest.json`."""
    model_oracle_dir = oracle_dir / model_key
    manifest_path = model_oracle_dir / "manifest.json"
    spec_path = model_oracle_dir / "suite_spec.json"
    oracle_path = model_oracle_dir / "oracle_bf16.f32"

    for p in (manifest_path, spec_path, oracle_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing oracle file: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(spec_path) != manifest["suite_spec_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {spec_path}")

    expected_oracle_sha: str | None = None
    if manifest.get("primary_oracle_file") == "oracle_bf16.f32":
        expected_oracle_sha = manifest.get("primary_oracle_sha256")
    elif manifest.get("secondary_oracle_file") == "oracle_bf16.f32":
        expected_oracle_sha = manifest.get("secondary_oracle_sha256")
    if not expected_oracle_sha:
        raise RuntimeError(f"Could not find oracle_bf16.f32 SHA-256 in {manifest_path}")
    if sha256_file(oracle_path) != expected_oracle_sha:
        raise RuntimeError(f"SHA-256 mismatch on {oracle_path}")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    texts = [str(t) for t in spec.get("texts") or []]
    n_texts = len(texts)
    if n_texts == 0 or n_texts != int(manifest.get("num_texts", n_texts)):
        raise RuntimeError(f"Invalid prompt count ({n_texts}) in {spec_path}")

    oracle_vecs = _read_f32_matrix(oracle_path, n_texts, expected_dim)
    return spec, oracle_vecs, manifest


def build_token_budget_batches(
    spec: dict[str, Any], max_docs: int = 16, max_tokens: int = 4096, max_paired_tokens: int = 6144
) -> list[list[int]]:
    """Group all text indices into multi-doc batches (`len >= 2`) within server token limits."""
    n_texts = len(spec.get("texts") or [])
    hf_toks = spec.get("hf_token_ids") or []
    lengths = [len(hf_toks[i]) if i < len(hf_toks) else 128 for i in range(n_texts)]

    batches: list[list[int]] = []
    cur: list[int] = []
    cur_toks = 0
    for idx in range(n_texts):
        tlen = lengths[idx]
        if cur and (len(cur) >= max_docs or cur_toks + tlen > max_tokens):
            batches.append(cur)
            cur = []
            cur_toks = 0
        cur.append(idx)
        cur_toks += tlen
    if cur:
        batches.append(cur)

    # Ensure every single doc runs inside a B>=2 batch (cross-regime consistency check).
    singles = [bi for bi, grp in enumerate(batches) if len(grp) == 1]
    for bi in singles:
        if len(batches[bi]) != 1:
            continue
        doc_idx = batches[bi][0]
        donor_picked = False
        # Borrow 1 short doc from the largest multi-doc batch whose addition fits max_paired_tokens.
        for dj, grp in sorted(enumerate(batches), key=lambda x: len(x[1]), reverse=True):
            if dj == bi or len(grp) <= 2:
                continue
            cand_pos = min(range(len(grp)), key=lambda k: lengths[grp[k]])
            donor_idx = grp[cand_pos]
            if lengths[doc_idx] + lengths[donor_idx] <= max_paired_tokens:
                batches[bi].append(grp.pop(cand_pos))
                donor_picked = True
                break
        if not donor_picked and len(batches) >= 2:
            # Merge into smallest other batch if removing doesn't violate cap
            for dj, grp in sorted(enumerate(batches), key=lambda x: sum(lengths[i] for i in x[1])):
                if dj != bi and sum(lengths[i] for i in grp) + lengths[doc_idx] <= max_paired_tokens:
                    grp.append(doc_idx)
                    batches[bi].clear()
                    break
    return [b for b in batches if b]


def _l2_normalize_vec(vec: list[float]) -> list[float]:
    norm_sq = sum(float(x) * float(x) for x in vec)
    if norm_sq <= 0.0 or not math.isfinite(norm_sq):
        return [0.0] * len(vec)
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(x) * inv for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _is_valid_finite(vec: list[float] | None, dim: int) -> bool:
    return vec is not None and len(vec) == dim and all(math.isfinite(x) for x in vec)


def _cosine_f64_slice(a: list[float], b: list[float], slice_dim: int) -> float | None:
    na = math.sqrt(sum(float(x) * float(x) for x in a[:slice_dim]))
    nb = math.sqrt(sum(float(y) * float(y) for y in b[:slice_dim]))
    if na == 0.0 or nb == 0.0:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a[:slice_dim], b[:slice_dim]))
    cos = dot / (na * nb)
    return cos if math.isfinite(cos) else None


def _compute_geometry_subset(
    oracle_vecs: list[list[float]],
    candidate_vecs: list[list[float] | None],
    indices: list[int],
    slice_dim: int,
    expected_dim: int,
) -> dict[str, Any]:
    cosines: list[tuple[float, int]] = []
    missing_or_invalid = 0
    for idx in indices:
        vec = candidate_vecs[idx]
        if not _is_valid_finite(vec, expected_dim):
            missing_or_invalid += 1
            continue
        assert vec is not None
        cos = _cosine_f64_slice(vec, oracle_vecs[idx], slice_dim)
        if cos is None:
            missing_or_invalid += 1
            continue
        cosines.append((cos, idx))
    vals = [c for c, _ in cosines]
    svals = sorted(vals)
    min_pair = min(cosines, key=lambda p: p[0]) if cosines else (None, None)
    return {
        "valid_count": len(vals),
        "expected_count": len(indices),
        "missing_or_invalid": missing_or_invalid,
        "mean": statistics.fmean(vals) if vals else None,
        "std": statistics.stdev(vals) if len(vals) >= 2 else (0.0 if len(vals) == 1 else None),
        "p50": percentile_sorted(svals, 50.0) if vals else None,
        "p05": percentile_sorted(svals, 5.0) if vals else None,
        "p01": percentile_sorted(svals, 1.0) if vals else None,
        "min": min_pair[0],
        "worst_doc_index": min_pair[1],
    }


def _midranks(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x)
    dy = sum((b - my) ** 2 for b in y)
    den = math.sqrt(dx * dy)
    return num / den if den > 0.0 else 0.0


def _spearman_x100(x: list[float], y: list[float]) -> float:
    return _pearson(_midranks(x), _midranks(y)) * 100.0


def evaluate_pillar1_tokenizer(
    *,
    spec: dict[str, Any],
    cand_token_ids: list[list[int] | None] | None,
    parsed_geru_tok: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate exact token-ID match across N=451 overall + 36 adversarial edge cases."""
    if parsed_geru_tok is not None:
        m_all, t_all, m_adv, t_adv = parsed_geru_tok
        return {
            "supported": True,
            "matched": m_all,
            "total": t_all,
            "pct": (100.0 * m_all / t_all) if t_all else 0.0,
            "adv_matched": m_adv,
            "adv_total": t_adv,
            "mismatches_sample": [],
            "pass": t_all > 0 and m_all == t_all,
        }

    hf_tokens: list[list[int]] = spec.get("hf_token_ids") or []
    n_total = len(hf_tokens)
    edge_items = spec.get("pillar1_edge_cases") or []
    edge_by_idx = {int(e["text_idx"]): str(e.get("category", "")) for e in edge_items}

    if cand_token_ids is None:
        return {
            "supported": False,
            "matched": 0,
            "total": n_total,
            "pct": 0.0,
            "adv_matched": 0,
            "adv_total": len(edge_items),
            "mismatches_sample": [],
            "pass": False,
        }

    matched = 0
    adv_matched = 0
    mismatches: list[dict[str, Any]] = []
    for idx, ref_ids in enumerate(hf_tokens):
        got = cand_token_ids[idx] if idx < len(cand_token_ids) else None
        ok = got == ref_ids
        if ok:
            matched += 1
            if idx in edge_by_idx:
                adv_matched += 1
        elif len(mismatches) < 8:
            mismatches.append(
                {
                    "index": idx,
                    "category": edge_by_idx.get(idx, "corpus"),
                    "ref_len": len(ref_ids),
                    "got_len": len(got) if got is not None else None,
                    "preview": str(spec["texts"][idx]).replace("\n", "\\n")[:70],
                }
            )

    return {
        "supported": True,
        "matched": matched,
        "total": n_total,
        "pct": (100.0 * matched / n_total) if n_total else 0.0,
        "adv_matched": adv_matched,
        "adv_total": len(edge_by_idx),
        "mismatches_sample": mismatches,
        "pass": n_total > 0 and matched == n_total,
    }


def evaluate_pillar3_sts(
    oracle_unit: list[list[float]],
    cand_unit: list[list[float] | None],
    sts_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact STSBenchmark Spearman parity matching `src/bin/geru_parity.rs::evaluate_sts`."""
    if not sts_pairs:
        return {"num_pairs": 0, "status": "PASS", "pass": True}

    human: list[float] = []
    oracle_cos: list[float] = []
    cand_cos: list[float] = []
    missing = 0
    for item in sts_pairs:
        i1, i2 = int(item["idx1"]), int(item["idx2"])
        human.append(float(item["score"]))
        oracle_cos.append(_dot(oracle_unit[i1], oracle_unit[i2]))
        c1, c2 = cand_unit[i1], cand_unit[i2]
        if c1 is None or c2 is None:
            missing += 1
        else:
            cand_cos.append(_dot(c1, c2))

    o_sp = _spearman_x100(oracle_cos, human)
    if missing > 0 or len(cand_cos) != len(oracle_cos):
        return {
            "num_pairs": len(sts_pairs),
            "missing_or_invalid": missing,
            "oracle_spearman": o_sp,
            "cand_spearman": None,
            "delta_spearman": None,
            "status": "FAIL",
            "pass": False,
        }

    c_sp = _spearman_x100(cand_cos, human)
    delta = c_sp - o_sp
    abs_d = abs(delta)
    if not math.isfinite(delta) or abs_d > STS_HARD_DELTA:
        status = "FAIL"
    elif abs_d > STS_WARN_DELTA:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "num_pairs": len(sts_pairs),
        "missing_or_invalid": 0,
        "oracle_spearman": o_sp,
        "cand_spearman": c_sp,
        "delta_spearman": delta,
        "status": status,
        "pass": status != "FAIL",
    }


def _evaluate_rankings_ir(
    rankings: list[list[int]],
    queries: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
) -> float:
    ndcg10_sum = 0.0
    for q_idx, q in enumerate(queries):
        rel_map = qrels.get(str(q["query_id"]), {})
        ranked = rankings[q_idx]
        dcg10 = 0.0
        for pos, c_idx in enumerate(ranked[:10]):
            rel = int(rel_map.get(str(corpus[c_idx]["doc_id"]), 0))
            if rel > 0:
                dcg10 += float((1 << rel) - 1) / math.log2(pos + 2)
        ideal = sorted((int(r) for r in rel_map.values() if int(r) > 0), reverse=True)
        idcg10 = sum(float((1 << rel) - 1) / math.log2(pos + 2) for pos, rel in enumerate(ideal[:10]))
        if idcg10 > 0.0:
            ndcg10_sum += dcg10 / idcg10
    return ndcg10_sum / max(1, len(queries))


def evaluate_pillar4_beir(
    oracle_unit: list[list[float]],
    cand_unit: list[list[float] | None],
    beir: dict[str, Any],
) -> dict[str, Any]:
    """Exact SciFact BEIR nDCG@10, Top-1, Top-10 ANN overlap, and N=451 Self-Retrieval@1."""
    queries = beir.get("queries") or []
    corpus = beir.get("corpus") or []
    qrels = beir.get("qrels") or {}

    # Full-corpus self-retrieval@1 (every doc vs every doc)
    n_docs = len(oracle_unit)
    self_hits = 0
    for i in range(n_docs):
        qi = cand_unit[i]
        if qi is None:
            continue
        best_j = -1
        best_s = -1e300
        for j, oi in enumerate(oracle_unit):
            s = _dot(qi, oi)
            if s > best_s:
                best_s = s
                best_j = j
        if best_j == i:
            self_hits += 1
    self_ret_pct = (100.0 * self_hits / n_docs) if n_docs else 0.0

    # Check if all BEIR queries & corpus docs exist finitely
    invalid_beir = sum(1 for q in queries if cand_unit[int(q["text_idx"])] is None) + sum(
        1 for d in corpus if cand_unit[int(d["text_idx"])] is None
    )

    oracle_corp = [oracle_unit[int(d["text_idx"])] for d in corpus]
    oracle_rankings: list[list[int]] = []
    for q in queries:
        qv = oracle_unit[int(q["text_idx"])]
        scored = [(_dot(qv, dv), ci) for ci, dv in enumerate(oracle_corp)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        oracle_rankings.append([ci for _, ci in scored])
    o_ndcg10 = _evaluate_rankings_ir(oracle_rankings, queries, corpus, qrels)

    cand_rankings: list[list[int]] = []
    for q in queries:
        qv = cand_unit[int(q["text_idx"])]
        scored: list[tuple[float, int]] = []
        for ci, d in enumerate(corpus):
            dv = cand_unit[int(d["text_idx"])]
            sim = _dot(qv, dv) if (qv is not None and dv is not None) else -1e9
            scored.append((sim, ci))
        scored.sort(key=lambda x: (-x[0], x[1]))
        cand_rankings.append([ci for _, ci in scored])
    c_ndcg10 = _evaluate_rankings_ir(cand_rankings, queries, corpus, qrels)

    top1_hits = 0
    top10_sum = 0.0
    top10_denom = float(max(1, min(10, len(corpus))))
    for o_rk, c_rk in zip(oracle_rankings, cand_rankings):
        if o_rk[:1] == c_rk[:1]:
            top1_hits += 1
        o_top10 = set(o_rk[:10])
        top10_sum += sum(1 for ci in c_rk[:10] if ci in o_top10) / top10_denom

    n_q = max(1, len(queries))
    top1_pct = 100.0 * top1_hits / n_q
    top10_ann_pct = 100.0 * top10_sum / n_q
    passed = (
        invalid_beir == 0
        and self_ret_pct >= SELF_RET_FLOOR
        and top10_ann_pct >= BEIR_ANN_TOP10_FLOOR
    )
    return {
        "num_queries": len(queries),
        "num_corpus": len(corpus),
        "invalid_beir_vecs": invalid_beir,
        "oracle_ndcg10": o_ndcg10,
        "cand_ndcg10": c_ndcg10,
        "delta_ndcg10": c_ndcg10 - o_ndcg10,
        "top1_pct": top1_pct,
        "top10_ann_pct": top10_ann_pct,
        "self_ret_at_1_pct": self_ret_pct,
        "pass": passed,
    }


def evaluate_pillar5_batch(
    *,
    single_vecs: list[list[float] | None],
    batched_vecs: list[list[float] | None] | None,
    expected_dim: int,
    parsed_geru_p5: tuple[float, float] | None = None,
    batch_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate B=1 Single-Doc vs Batched (`B>=2`) consistency against the direct parity cross-regime floor."""
    floor = 0.9990 if expected_dim < 2048 else 0.9975
    if parsed_geru_p5 is not None:
        mean_cos, min_cos = parsed_geru_p5
        return {
            "floor": floor,
            "mean": mean_cos,
            "min": min_cos,
            "worst_doc_index": None,
            "errors": 0,
            "pass": min_cos >= floor,
        }

    if batched_vecs is None:
        return {"floor": floor, "mean": None, "min": None, "worst_doc_index": None, "errors": 0, "pass": False}

    cosines: list[tuple[float, int]] = []
    err_cnt = len(batch_errors or [])
    for idx in range(len(single_vecs)):
        s_vec = single_vecs[idx]
        b_vec = batched_vecs[idx]
        if not _is_valid_finite(s_vec, expected_dim) or not _is_valid_finite(b_vec, expected_dim):
            err_cnt += 1
            continue
        assert s_vec is not None and b_vec is not None
        cos = _cosine_f64_slice(s_vec, b_vec, expected_dim)
        if cos is None:
            err_cnt += 1
            continue
        cosines.append((cos, idx))

    vals = [c for c, _ in cosines]
    min_pair = min(cosines, key=lambda p: p[0]) if cosines else (None, None)
    mean_v = statistics.fmean(vals) if vals else None
    min_v = min_pair[0]
    ok = (
        err_cnt == 0
        and len(cosines) == len(single_vecs)
        and min_v is not None
        and min_v >= floor
    )
    return {
        "floor": floor,
        "mean": mean_v,
        "min": min_v,
        "worst_doc_index": min_pair[1],
        "errors": err_cnt,
        "pass": ok,
    }


def evaluate_against_oracle(
    *,
    spec: dict[str, Any],
    oracle_vecs: list[list[float]],
    candidate_vecs: list[list[float] | None],
    expected_dim: int,
    doc_errors: list[dict[str, Any]] | None = None,
    cand_token_ids: list[list[int] | None] | None = None,
    parsed_geru_tok: tuple[int, int, int, int] | None = None,
    batched_vecs: list[list[float] | None] | None = None,
    batch_errors: list[dict[str, Any]] | None = None,
    parsed_geru_p5: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute full 5-Pillar direct parity metrics and verdicts against `oracle_bf16.f32`."""
    texts = [str(t) for t in spec["texts"]]
    n_total = len(oracle_vecs)
    if len(candidate_vecs) != n_total or len(texts) != n_total:
        raise ValueError("Mismatched oracle / text / candidate lengths")

    error_count = len(doc_errors) if doc_errors else 0
    explicit_err_indices = {int(e["index"]) for e in (doc_errors or [])}
    non_finite_elements = 0
    non_finite_vectors = 0
    max_unit_norm_err = 0.0
    valid_cosines: list[tuple[float, int]] = []

    for idx in range(n_total):
        vec = candidate_vecs[idx]
        if vec is None or len(vec) != expected_dim:
            if idx not in explicit_err_indices:
                error_count += 1
            continue

        bad_elems = sum(1 for x in vec if not math.isfinite(x))
        if bad_elems > 0:
            non_finite_vectors += 1
            non_finite_elements += bad_elems
            continue

        cand_norm = math.sqrt(sum(float(x) * float(x) for x in vec))
        norm_err = abs(cand_norm - 1.0)
        if norm_err > max_unit_norm_err:
            max_unit_norm_err = norm_err

        cos = _cosine_f64_slice(vec, oracle_vecs[idx], expected_dim)
        if cos is None:
            non_finite_vectors += 1
            non_finite_elements += 1
            continue
        valid_cosines.append((cos, idx))

    valid_count = len(valid_cosines)
    cos_vals = [c for c, _ in valid_cosines]
    sorted_cos = sorted(cos_vals)

    cosine_mean = statistics.fmean(cos_vals) if cos_vals else None
    cosine_std = statistics.stdev(cos_vals) if len(cos_vals) >= 2 else (0.0 if len(cos_vals) == 1 else None)
    cosine_p50 = percentile_sorted(sorted_cos, 50.0) if cos_vals else None
    cosine_p05 = percentile_sorted(sorted_cos, 5.0) if cos_vals else None
    cosine_p01 = percentile_sorted(sorted_cos, 1.0) if cos_vals else None

    worst_doc_index: int | None = None
    worst_doc_preview: str | None = None
    cosine_min: float | None = None
    if valid_cosines:
        cosine_min, worst_doc_index = min(valid_cosines, key=lambda pair: pair[0])
        raw_preview = texts[worst_doc_index].replace("\r", " ").replace("\n", "\\n")
        worst_doc_preview = raw_preview[:80]

    raw_health_pass = (
        valid_count == n_total
        and error_count == 0
        and non_finite_vectors == 0
        and non_finite_elements == 0
        and math.isfinite(max_unit_norm_err)
        and max_unit_norm_err <= TIER1_NORM_ERR_MAX
    )
    mean_pass = cosine_mean is not None and math.isfinite(cosine_mean) and cosine_mean >= TIER1_MEAN_FLOOR
    p01_pass = cosine_p01 is not None and math.isfinite(cosine_p01) and cosine_p01 >= TIER1_P01_FLOOR
    min_pass = cosine_min is not None and math.isfinite(cosine_min) and cosine_min >= TIER1_MIN_FLOOR

    oracle_unit = [_l2_normalize_vec(v) for v in oracle_vecs]
    cand_unit: list[list[float] | None] = [
        _l2_normalize_vec(v) if _is_valid_finite(v, expected_dim) else None  # type: ignore[arg-type]
        for v in candidate_vecs
    ]

    # Pillar 1: Tokenizer
    pillar1 = evaluate_pillar1_tokenizer(
        spec=spec, cand_token_ids=cand_token_ids, parsed_geru_tok=parsed_geru_tok
    )

    # Pillar 2 MRL & Long-Ctx
    p2_strat_indices = [int(item["text_idx"]) for item in (spec.get("pillar2_stratified") or [])]
    mrl_dims = [d for d in (128, 256, 512, 1024, 2048) if d < expected_dim] + [expected_dim]
    mrl_slices: list[dict[str, Any]] = []
    mrl_pass = len(p2_strat_indices) > 0
    for d_mrl in mrl_dims:
        geom = _compute_geometry_subset(oracle_vecs, candidate_vecs, p2_strat_indices, d_mrl, expected_dim)
        ok_slice = (
            geom["missing_or_invalid"] == 0
            and geom["mean"] is not None
            and geom["mean"] >= MRL_MEAN_FLOOR
            and geom["min"] is not None
            and geom["min"] >= MRL_MIN_FLOOR
        )
        mrl_slices.append({"dim": d_mrl, "mean": geom["mean"], "min": geom["min"], "pass": ok_slice})
        if not ok_slice:
            mrl_pass = False

    lc_indices = [int(item["text_idx"]) for item in (spec.get("pillar2_long_context") or [])]
    if lc_indices:
        lc_geom = _compute_geometry_subset(oracle_vecs, candidate_vecs, lc_indices, expected_dim, expected_dim)
        lc_pass = (
            lc_geom["missing_or_invalid"] == 0
            and lc_geom["mean"] is not None
            and lc_geom["mean"] >= LONG_CTX_MEAN_FLOOR
            and lc_geom["min"] is not None
            and lc_geom["min"] >= LONG_CTX_MIN_FLOOR
        )
        long_ctx = {**lc_geom, "pass": lc_pass}
    else:
        long_ctx = {"expected_count": 0, "valid_count": 0, "mean": None, "p01": None, "min": None, "pass": True}

    # Pillar 3: STSBenchmark
    pillar3 = evaluate_pillar3_sts(oracle_unit, cand_unit, spec.get("pillar3_sts") or [])

    # Pillar 4: BEIR SciFact + Self-Retrieval@1
    pillar4 = evaluate_pillar4_beir(oracle_unit, cand_unit, spec.get("pillar4_beir") or {})

    # Pillar 5: B=1 vs Batched
    pillar5 = evaluate_pillar5_batch(
        single_vecs=candidate_vecs,
        batched_vecs=batched_vecs,
        expected_dim=expected_dim,
        parsed_geru_p5=parsed_geru_p5,
        batch_errors=batch_errors,
    )

    oracle_gates = {
        "raw_health": raw_health_pass,
        "p1_tokenizer": pillar1["pass"],
        "p2_mean_ge_0_9985": mean_pass,
        "p2_p01_ge_0_9975": p01_pass,
        "p2_min_ge_0_9900": min_pass,
        "p2_mrl": mrl_pass,
        "p2_long_ctx": long_ctx["pass"],
        "p3_sts": pillar3["pass"],
        "p4_beir": pillar4["pass"],
    }
    all_gates = {**oracle_gates, "p5_b1_vs_batch": pillar5["pass"]}

    failed_oracle_gates = [name for name, ok in oracle_gates.items() if not ok]
    failed_gates = [name for name, ok in all_gates.items() if not ok]

    p1_total = int(pillar1.get("total") or 0)
    p1_matched = int(pillar1.get("matched") or 0)
    tokenizer_match_pct = (p1_matched / p1_total * 100.0) if p1_total > 0 else None

    return {
        "evaluated_count": valid_count,
        "expected_count": n_total,
        "n_prompts": n_total,
        "n_long": int(long_ctx.get("expected_count") or 0),
        "error_count": error_count,
        "non_finite_vectors": non_finite_vectors,
        "non_finite_elements": non_finite_elements,
        "max_unit_norm_err": max_unit_norm_err if valid_count > 0 else None,
        "cosine_mean": cosine_mean,
        "cosine_std": cosine_std,
        "cosine_sd": cosine_std,
        "cosine_p50": cosine_p50,
        "cosine_p05": cosine_p05,
        "cosine_p01": cosine_p01,
        "cosine_min": cosine_min,
        "long_cosine_mean": long_ctx.get("mean"),
        "long_cosine_sd": long_ctx.get("std"),
        "self_retrieval_at_1_pct": pillar4.get("self_ret_at_1_pct"),
        "tokenizer_match_pct": tokenizer_match_pct,
        "max_bounded_drift": None,
        "worst_doc_index": worst_doc_index,
        "worst_doc_preview": worst_doc_preview,
        "pillar1_tokenizer": pillar1,
        "pillar2_mrl": {"slices": mrl_slices, "pass": mrl_pass},
        "pillar2_long_context": long_ctx,
        "pillar3_sts": pillar3,
        "pillar4_beir": pillar4,
        "pillar5_batch": pillar5,
        "gates": all_gates,
        "failed_oracle_gates": failed_oracle_gates,
        "failed_gates": failed_gates,
        "tier1_oracle_pass": len(failed_oracle_gates) == 0,
        "tier1_pass": len(failed_gates) == 0,
        "doc_errors_sample": (doc_errors or [])[:10],
    }


def _wait_for_gpu_idle(max_used_mib: float = 200.0, timeout_s: float = 30.0) -> None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return
    deadline = time.perf_counter() + timeout_s
    while True:
        try:
            res = subprocess.run(
                [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            used_vals = []
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        used_vals.append(float(parts[1]))
                    except ValueError:
                        pass
            if sum(used_vals) <= max_used_mib:
                return
        except Exception:
            return
        if time.perf_counter() >= deadline:
            return
        time.sleep(0.5)


def _probe_http_ready(proc: subprocess.Popen[Any], health_url: str, log_path: Path, timeout_s: int = 300) -> None:
    parsed = urlparse(health_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path or "/health"
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
            raise RuntimeError(f"Server exited early ({rc}):\n{tail}")
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("GET", path)
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            if 200 <= resp.status < 300:
                return
            last_err = f"HTTP {resp.status}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
    raise TimeoutError(f"Server not ready at {health_url} within {timeout_s}s ({last_err}):\n{tail}")


def _http_post_json(
    conn_box: list[http.client.HTTPConnection],
    host: str,
    port: int,
    path: str,
    payload: Any,
) -> tuple[http.client.HTTPConnection, bytes | None, str | None]:
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    body_bytes = json.dumps(payload).encode("utf-8")
    conn = conn_box[0]
    last_exc: str | None = None
    for _attempt in range(2):
        try:
            conn.request("POST", path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300:
                conn_box[0] = conn
                return conn, raw, None
            last_exc = f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:250]}"
            if 400 <= resp.status < 500:
                conn_box[0] = conn
                return conn, None, last_exc
        except (http.client.HTTPException, OSError, BrokenPipeError) as exc:
            last_exc = str(exc)
            conn.close()
            conn = http.client.HTTPConnection(host, port, timeout=180)
            conn_box[0] = conn
    return conn, None, last_exc or "unknown HTTP error"


def _parse_embedding_batch_response(raw: bytes, endpoint: str, count: int, expected_dim: int) -> list[list[float] | None]:
    parsed = json.loads(raw.decode("utf-8"))
    if endpoint.endswith("/v1/embeddings"):
        items = sorted(parsed["data"], key=lambda item: int(item.get("index", 0)))
        raw_vecs = [item["embedding"] for item in items]
    else:
        raw_vecs = parsed
    if not isinstance(raw_vecs, list) or len(raw_vecs) != count:
        raise RuntimeError(f"Expected {count} batch embeddings, got {type(raw_vecs).__name__}")
    out: list[list[float] | None] = []
    for vec_raw in raw_vecs:
        if not isinstance(vec_raw, list) or len(vec_raw) != expected_dim:
            out.append(None)
        else:
            out.append([float(x) if x is not None else float("nan") for x in vec_raw])
    return out


def _embed_http_full_suite(
    *,
    base_url: str,
    endpoint: str,
    model_name: str,
    spec: dict[str, Any],
    expected_dim: int,
    label: str,
    tokenize_kind: str | None,
) -> tuple[
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[int] | None] | None,
]:
    texts = [str(t) for t in spec["texts"]]
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    full_path = f"{parsed.path.rstrip('/')}{endpoint}"

    conn_box = [http.client.HTTPConnection(host, port, timeout=180)]
    b1_vecs: list[list[float] | None] = [None] * len(texts)
    b1_errs: list[dict[str, Any]] = []
    batch_vecs: list[list[float] | None] = [None] * len(texts)
    batch_errs: list[dict[str, Any]] = []
    tok_ids: list[list[int] | None] | None = [None] * len(texts) if tokenize_kind else None

    try:
        # 1. Pillar 1 tokenization if server provides /tokenize
        if tokenize_kind and tok_ids is not None:
            for idx, text in enumerate(texts):
                if tokenize_kind == "llamacpp":
                    tok_payload: dict[str, Any] = {"content": text, "add_special": True, "parse_special": True}
                elif tokenize_kind == "vllm":
                    tok_payload = {"model": model_name, "prompt": text, "add_special_tokens": True}
                else:
                    tok_payload = {"inputs": text, "add_special_tokens": True}
                _, raw_t, err_t = _http_post_json(conn_box, host, port, f"{parsed.path.rstrip('/')}/tokenize", tok_payload)
                if raw_t is not None and err_t is None:
                    try:
                        parsed_t = json.loads(raw_t.decode("utf-8"))
                        if tokenize_kind in ("llamacpp", "vllm"):
                            tok_ids[idx] = [int(t) for t in parsed_t["tokens"]]
                        else:
                            tok_ids[idx] = [int(t["id"]) for t in parsed_t[0]]
                    except Exception:
                        tok_ids[idx] = None

        # 2. B=1 single-request pass (all N=451 texts)
        for idx, text in enumerate(texts):
            payload = (
                {"input": [text], "model": model_name}
                if endpoint.endswith("/v1/embeddings")
                else {"inputs": [text]}
            )
            _, raw_resp, last_exc = _http_post_json(conn_box, host, port, full_path, payload)
            if raw_resp is None:
                b1_errs.append({"index": idx, "error": last_exc or "unknown HTTP error"})
                continue
            try:
                vecs = _parse_embedding_batch_response(raw_resp, endpoint, 1, expected_dim)
                if vecs[0] is None:
                    b1_errs.append({"index": idx, "error": f"expected dim {expected_dim}"})
                else:
                    b1_vecs[idx] = vecs[0]
            except Exception as exc:
                b1_errs.append({"index": idx, "error": f"decode failure: {exc}"})

            if (idx + 1) % 150 == 0 or idx + 1 == len(texts):
                print(f"    [{label} B=1] {idx + 1}/{len(texts)} embedded", flush=True)

        # 3. Batched pass (all N=451 texts in multi-doc batches, B>=2)
        batches = build_token_budget_batches(spec)
        done_b = 0
        for grp in batches:
            batch_texts = [texts[i] for i in grp]
            payload = (
                {"input": batch_texts, "model": model_name}
                if endpoint.endswith("/v1/embeddings")
                else {"inputs": batch_texts}
            )
            _, raw_resp, last_exc = _http_post_json(conn_box, host, port, full_path, payload)
            if raw_resp is None:
                for i in grp:
                    batch_errs.append({"index": i, "error": f"batch fail: {last_exc}"})
            else:
                try:
                    vecs = _parse_embedding_batch_response(raw_resp, endpoint, len(grp), expected_dim)
                    for offset, doc_idx in enumerate(grp):
                        if vecs[offset] is None:
                            batch_errs.append({"index": doc_idx, "error": f"expected dim {expected_dim}"})
                        else:
                            batch_vecs[doc_idx] = vecs[offset]
                except Exception as exc:
                    for i in grp:
                        batch_errs.append({"index": i, "error": f"batch decode failure: {exc}"})
            done_b += len(grp)
        print(f"    [{label} Batched] {done_b}/{len(texts)} embedded ({len(batches)} batches)", flush=True)
    finally:
        conn_box[0].close()

    return b1_vecs, b1_errs, batch_vecs, batch_errs, tok_ids


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_versions_manifest() -> dict[str, Any]:
    if not VERSIONS_PATH.is_file():
        return {}
    try:
        return json.loads(VERSIONS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _check_docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


def _resolve_parity_exec_mode(
    requested_mode: str,
    *,
    native_available: bool,
    docker_available: bool,
) -> str:
    """Resolve `auto|native|docker` for HTTP parity baselines."""
    if requested_mode in ("native", "docker"):
        return requested_mode
    if native_available:
        return "native"
    if docker_available:
        return "docker"
    return "native"


def _resolve_docker_gpu_idx(env: dict[str, str], gpu_device: int | str | None = None) -> str:
    if gpu_device is not None and str(gpu_device).strip():
        return str(gpu_device).strip()
    vis = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis.lower() not in ("all", "void", "none"):
        first = vis.split(",")[0].strip()
        if first:
            return first
    return "0"


def _build_tei_server_cmd(
    *,
    exec_mode: str,
    hf_dir: Path,
    dtype: str,
    max_model_len: int,
    port: int,
    threads: int,
    tei_bin: Path,
    tei_image: str | None,
    gpu_idx: str,
    cache_dir: Path | None = None,
) -> tuple[list[str], str, str | None]:
    """Build TEI HTTP server command, returning `(srv_cmd, model_name, docker_cid)`."""
    tei_dtype = _normalize_tei_dtype(dtype)
    if exec_mode == "docker":
        versions = _load_versions_manifest()
        img = tei_image or str(
            versions.get("tei", {}).get(
                "default_gpu_image",
                "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1",
            )
        )
        cid = f"geru-parity-tei-{os.getpid()}-{port}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            cid,
            "--network",
            "host",
            "--cpus",
            str(threads),
            "--gpus",
            f"device={gpu_idx}",
            "-v",
            f"{hf_dir.resolve().as_posix()}:/model:ro",
            "-e",
            "HOME=/tmp",
            "-e",
            "CUDA_VISIBLE_DEVICES=0",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-e",
            f"OMP_NUM_THREADS={threads}",
            "-e",
            f"RAYON_NUM_THREADS={threads}",
            "-e",
            f"MKL_NUM_THREADS={threads}",
            "-e",
            f"OPENBLAS_NUM_THREADS={threads}",
        ]
        if cache_dir is not None and cache_dir.is_dir():
            cmd.extend(["-v", f"{cache_dir.resolve().as_posix()}:/cache:ro", "-e", "HF_HOME=/cache/hf"])
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}", "-e", "USER=geru"])
        cmd.extend(
            [
                img,
                "--model-id",
                "/model",
                "--dtype",
                tei_dtype,
                "--pooling",
                "last-token",
                "--max-client-batch-size",
                "32",
                "--max-batch-tokens",
                str(max_model_len),
                "--hostname",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        )
        return cmd, "/model", cid

    cmd = [
        str(tei_bin),
        "--model-id",
        str(hf_dir),
        "--dtype",
        tei_dtype,
        "--pooling",
        "last-token",
        "--max-client-batch-size",
        "32",
        "--max-batch-tokens",
        str(max_model_len),
        "--hostname",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    return cmd, str(hf_dir), None


def _build_vllm_server_cmd(
    *,
    exec_mode: str,
    hf_dir: Path,
    dtype: str,
    max_model_len: int,
    port: int,
    threads: int,
    vllm_python: Path,
    vllm_image: str | None,
    vllm_gpu_memory_utilization: float,
    gpu_idx: str,
    cache_dir: Path | None = None,
) -> tuple[list[str], str, str | None]:
    """Build vLLM OpenAI HTTP server command, returning `(srv_cmd, model_name, docker_cid)`."""
    if exec_mode == "docker":
        versions = _load_versions_manifest()
        img = vllm_image or str(versions.get("vllm", {}).get("docker_image", "vllm/vllm-openai:v0.34.0"))
        cid = f"geru-parity-vllm-{os.getpid()}-{port}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            cid,
            "--network",
            "host",
            "--ipc=host",
            "--cpus",
            str(threads),
            "--gpus",
            f"device={gpu_idx}",
            "-v",
            f"{hf_dir.resolve().as_posix()}:/model:ro",
            "-e",
            "HOME=/tmp",
            "-e",
            "CUDA_VISIBLE_DEVICES=0",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-e",
            f"OMP_NUM_THREADS={threads}",
            "-e",
            f"RAYON_NUM_THREADS={threads}",
            "-e",
            f"MKL_NUM_THREADS={threads}",
            "-e",
            f"OPENBLAS_NUM_THREADS={threads}",
        ]
        if cache_dir is not None and cache_dir.is_dir():
            cmd.extend(["-v", f"{cache_dir.resolve().as_posix()}:/cache:ro", "-e", "HF_HOME=/cache/hf"])
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}", "-e", "USER=geru"])
        cmd.extend(
            [
                img,
                "--model",
                "/model",
                "--runner",
                "pooling",
                "--convert",
                "embed",
                "--dtype",
                dtype,
                "--max-model-len",
                str(max_model_len),
                "--gpu-memory-utilization",
                str(vllm_gpu_memory_utilization),
                "--no-enable-prefix-caching",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        )
        return cmd, "/model", cid

    cmd = [
        str(vllm_python),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(hf_dir),
        "--runner",
        "pooling",
        "--convert",
        "embed",
        "--dtype",
        dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(vllm_gpu_memory_utilization),
        "--no-enable-prefix-caching",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    return cmd, str(hf_dir), None


def _run_geru_parity(
    *,
    model_key: str,
    hidden_size: int,
    n_texts: int,
    geru_bin_dir: Path,
    device: str,
    threads: int,
    bounded_ram_mb: int | None = None,
) -> tuple[
    list[list[float] | None],
    tuple[int, int, int, int] | None,
    tuple[float, float] | None,
    float | None,
]:
    geru_parity_bin = geru_bin_dir / ("geru-parity.exe" if sys.platform.startswith("win") else "geru-parity")
    if not geru_parity_bin.is_file():
        raise FileNotFoundError(f"Missing geru-parity binary: {geru_parity_bin}")

    dump_root = Path(tempfile.mkdtemp(prefix="geru_cross_parity_dump_"))
    try:
        cmd = [
            str(geru_parity_bin),
            "--only",
            model_key,
            "--standalone",
            "--single-doc-full",
            "--device",
            device,
            "--threads",
            str(threads),
            "--strict-gates",
            "--dump-dir",
            str(dump_root),
        ]
        if device == "cuda":
            cmd.append("--strict-cuda")
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        model_dump_dir = dump_root / model_key
        f32_files = sorted(model_dump_dir.glob("*_e2e.f32")) if model_dump_dir.is_dir() else []
        if not f32_files:
            raise RuntimeError(
                f"geru-parity did not produce *_e2e.f32 (rc={res.returncode}):\n{res.stdout[-1000:]}\n{res.stderr[-1000:]}"
            )
        vecs = _read_f32_matrix(f32_files[0], n_texts, hidden_size)

        parsed_tok: tuple[int, int, int, int] | None = None
        m_tok = re.search(
            r"Tokenizer Exact Match\s*:\s*(\d+)/(\d+)\s*\([^)]*\)\s*overall\s*\|\s*(\d+)/(\d+)\s*(?:\([^)]*\)\s*)?adversarial",
            res.stdout,
        )
        if m_tok:
            parsed_tok = (int(m_tok.group(1)), int(m_tok.group(2)), int(m_tok.group(3)), int(m_tok.group(4)))

        parsed_p5: tuple[float, float] | None = None
        m_p5 = re.search(r"vs Packed Batch Mean=([0-9.]+),\s*Min=([0-9.]+)", res.stdout)
        if m_p5:
            parsed_p5 = (float(m_p5.group(1)), float(m_p5.group(2)))

        max_bounded_drift: float | None = None
        if device == "cpu" and bounded_ram_mb is not None and bounded_ram_mb > 0:
            bounded_dump = dump_root / "bounded"
            b_cmd = [
                str(geru_parity_bin),
                "--only",
                model_key,
                "--standalone",
                "--single-doc-full",
                "--device",
                "cpu",
                "--threads",
                str(threads),
                "--max-ram-mb",
                str(bounded_ram_mb),
                "--dump-dir",
                str(bounded_dump),
            ]
            subprocess.run(b_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            b_dir = bounded_dump / model_key
            b_files = sorted(b_dir.glob("*_e2e.f32")) if b_dir.is_dir() else []
            if b_files:
                b_vecs = _read_f32_matrix(b_files[0], n_texts, hidden_size)
                drifts: list[float] = []
                for uv, bv in zip(vecs, b_vecs):
                    cos = _cosine_f64_slice(uv, bv, hidden_size)
                    if cos is not None:
                        drifts.append(max(0.0, 1.0 - cos))
                if drifts:
                    max_bounded_drift = max(drifts)

        return [v for v in vecs], parsed_tok, parsed_p5, max_bounded_drift
    finally:
        shutil.rmtree(dump_root, ignore_errors=True)


def _run_http_server_runtime(
    *,
    runtime_id: str,
    srv_cmd: list[str],
    base_url: str,
    endpoint: str,
    model_name: str,
    spec: dict[str, Any],
    expected_dim: int,
    env: dict[str, str],
    tokenize_kind: str | None,
    docker_cid: str | None = None,
) -> tuple[
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[int] | None] | None,
]:
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False) as tf:
        log_path = Path(tf.name)
    proc: subprocess.Popen[Any] | None = None
    try:
        if docker_cid:
            subprocess.run(["docker", "rm", "-f", docker_cid], capture_output=True)
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                srv_cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
            )
            _probe_http_ready(proc=proc, health_url=f"{base_url}/health", log_path=log_path, timeout_s=300)
            return _embed_http_full_suite(
                base_url=base_url,
                endpoint=endpoint,
                model_name=model_name,
                spec=spec,
                expected_dim=expected_dim,
                label=runtime_id,
                tokenize_kind=tokenize_kind,
            )
    finally:
        if docker_cid:
            subprocess.run(["docker", "rm", "-f", docker_cid], capture_output=True, timeout=15)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_path.unlink(missing_ok=True)


def _run_vllm_offline_runtime(
    *,
    model_dir: Path,
    oracle_dir: Path,
    model_key: str,
    expected_dim: int,
    dtype: str,
    max_model_len: int,
    vllm_python: Path,
    n_texts: int,
    env: dict[str, str],
) -> tuple[
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[float] | None],
    list[dict[str, Any]],
    list[list[int] | None],
]:
    with tempfile.TemporaryDirectory(prefix="vllm_offline_parity_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        out_b1_f32 = tmp_dir / "vectors_b1.f32"
        out_batch_f32 = tmp_dir / "vectors_batch.f32"
        out_meta = tmp_dir / "meta.json"
        cmd = [
            str(vllm_python),
            str(Path(__file__).resolve()),
            "--internal-vllm-offline-parity-worker",
            "--worker-model-dir",
            str(model_dir),
            "--worker-oracle-dir",
            str(oracle_dir),
            "--worker-model-key",
            model_key,
            "--worker-dtype",
            dtype,
            "--worker-max-model-len",
            str(max_model_len),
            "--worker-expected-dim",
            str(expected_dim),
            "--worker-out-f32",
            str(out_b1_f32),
            "--worker-out-batch-f32",
            str(out_batch_f32),
            "--worker-out-meta",
            str(out_meta),
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        if res.returncode != 0 or not out_meta.is_file() or not out_b1_f32.is_file() or not out_batch_f32.is_file():
            raise RuntimeError(
                f"vllm_offline_gpu worker failed (rc={res.returncode}):\n{res.stdout[-1000:]}\n{res.stderr[-1500:]}"
            )
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        b1_matrix = _read_f32_matrix(out_b1_f32, n_texts, expected_dim)
        batch_matrix = _read_f32_matrix(out_batch_f32, n_texts, expected_dim)
        b1_err_idx = {int(e["index"]) for e in meta.get("doc_errors", [])}
        batch_err_idx = {int(e["index"]) for e in meta.get("batch_errors", [])}
        b1_vecs: list[list[float] | None] = [None if i in b1_err_idx else b1_matrix[i] for i in range(n_texts)]
        batch_vecs: list[list[float] | None] = [None if i in batch_err_idx else batch_matrix[i] for i in range(n_texts)]
        tok_ids: list[list[int] | None] = meta.get("token_ids", [None] * n_texts)
        return b1_vecs, meta.get("doc_errors", []), batch_vecs, meta.get("batch_errors", []), tok_ids


def _run_hf_tokenize_via_vllm_python(
    *,
    model_dir: Path,
    oracle_dir: Path,
    model_key: str,
    vllm_python: Path,
    env: dict[str, str],
) -> list[list[int] | None]:
    with tempfile.TemporaryDirectory(prefix="vllm_tok_parity_") as tmp_dir_str:
        out_json = Path(tmp_dir_str) / "tok.json"
        cmd = [
            str(vllm_python),
            str(Path(__file__).resolve()),
            "--internal-vllm-tokenize-worker",
            "--worker-model-dir",
            str(model_dir),
            "--worker-oracle-dir",
            str(oracle_dir),
            "--worker-model-key",
            model_key,
            "--worker-out-meta",
            str(out_json),
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        if res.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"vLLM tokenizer worker failed: {res.stderr[-800:]}")
        return json.loads(out_json.read_text(encoding="utf-8"))["token_ids"]


def run_vllm_tokenize_worker(args: argparse.Namespace) -> int:
    spec_path = Path(args.worker_oracle_dir) / args.worker_model_key / "suite_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    texts = [str(t) for t in spec["texts"]]
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(args.worker_model_dir))
    token_ids = [tok.encode(t, add_special_tokens=True) for t in texts]
    Path(args.worker_out_meta).write_text(json.dumps({"token_ids": token_ids}), encoding="utf-8")
    return 0


def run_vllm_offline_parity_worker(args: argparse.Namespace) -> int:
    """Subprocess entrypoint run under `--vllm-python` for N=451 B=1 + Batched + Tokenizer parity."""
    oracle_dir = Path(args.worker_oracle_dir)
    spec_path = oracle_dir / args.worker_model_key / "suite_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    texts = [str(t) for t in spec["texts"]]
    dim = int(args.worker_expected_dim)

    from vllm import LLM  # type: ignore

    llm_kwargs: dict[str, Any] = {
        "model": str(args.worker_model_dir),
        "dtype": args.worker_dtype,
        "enable_prefix_caching": False,
        "max_model_len": int(args.worker_max_model_len),
    }
    try:
        llm = LLM(runner="pooling", convert="embed", **llm_kwargs)
    except TypeError:
        llm = LLM(task="embed", **llm_kwargs)

    tok = llm.get_tokenizer()
    token_ids = [list(tok.encode(t, add_special_tokens=True)) for t in texts]

    # 1. B=1 single-doc pass (llm.embed([text]) one doc at a time for genuine B=1 vs Batch check)
    b1_vectors: list[list[float]] = [[0.0] * dim for _ in range(len(texts))]
    doc_errors: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        try:
            out1 = llm.embed([text], use_tqdm=False)
            vec = [float(x) if x is not None else float("nan") for x in out1[0].outputs.embedding]
            if len(vec) != dim:
                doc_errors.append({"index": idx, "error": f"expected dim {dim}, got {len(vec)}"})
            else:
                b1_vectors[idx] = vec
        except Exception as exc1:
            doc_errors.append({"index": idx, "error": str(exc1)})
        if (idx + 1) % 150 == 0 or idx + 1 == len(texts):
            print(f"    [vllm_offline_gpu B=1] {idx + 1}/{len(texts)} embedded", flush=True)

    # 2. Batched pass across token-budgeted batches (B>=2)
    batch_vectors: list[list[float]] = [[0.0] * dim for _ in range(len(texts))]
    batch_errors: list[dict[str, Any]] = []
    batches = build_token_budget_batches(spec)
    done_b = 0
    for grp in batches:
        chunk_texts = [texts[i] for i in grp]
        try:
            outs = llm.embed(chunk_texts, use_tqdm=False)
            if len(outs) != len(chunk_texts):
                raise RuntimeError(f"Expected {len(chunk_texts)} outputs, got {len(outs)}")
            for offset, item in enumerate(outs):
                doc_idx = grp[offset]
                vec = [float(x) if x is not None else float("nan") for x in item.outputs.embedding]
                if len(vec) != dim:
                    batch_errors.append({"index": doc_idx, "error": f"expected dim {dim}, got {len(vec)}"})
                else:
                    batch_vectors[doc_idx] = vec
        except Exception as exc_b:
            for doc_idx in grp:
                batch_errors.append({"index": doc_idx, "error": f"batch fail: {exc_b}"})
        done_b += len(grp)
    print(f"    [vllm_offline_gpu Batched] {done_b}/{len(texts)} embedded ({len(batches)} batches)", flush=True)

    _write_f32_matrix(Path(args.worker_out_f32), b1_vectors)
    _write_f32_matrix(Path(args.worker_out_batch_f32), batch_vectors)
    Path(args.worker_out_meta).write_text(
        json.dumps({"doc_errors": doc_errors, "batch_errors": batch_errors, "token_ids": token_ids}),
        encoding="utf-8",
    )
    print(f"{_OFFLINE_PARITY_PREFIX}{json.dumps({'count': len(texts), 'errors': len(doc_errors), 'batch_errors': len(batch_errors)})}", flush=True)
    return 0


def _format_num(val: float | None, fmt: str = "{:.6f}") -> str:
    return fmt.format(val) if val is not None and math.isfinite(val) else "-"


_WIN_ABS_PATH_RE = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)[^\s\"'`(),;<>|]+")
_UNIX_ABS_PATH_RE = re.compile(r"(?<![:\w])/(?:home|Users|root|tmp|var|mnt|workspace)(?:/[^\s\"'`(),;<>|]*)*")


def _redact_external_paths(text: str) -> str:
    """Replace repo paths with relative paths and external local paths with `<external-path>/<name>`."""
    if not text:
        return text
    out = text
    try:
        repo_res = REPO_ROOT.resolve()
        for prefix in (str(repo_res) + os.sep, repo_res.as_posix() + "/", str(repo_res), repo_res.as_posix()):
            if prefix in out:
                out = out.replace(prefix, "")
    except OSError:
        pass
    out = _WIN_ABS_PATH_RE.sub(
        lambda m: f"<external-path>/{PureWindowsPath(m.group(0)).name}" if PureWindowsPath(m.group(0)).name else "<external-path>",
        out,
    )
    out = _UNIX_ABS_PATH_RE.sub(
        lambda m: f"<external-path>/{PurePosixPath(m.group(0)).name}" if PurePosixPath(m.group(0)).name else "<external-path>",
        out,
    )
    return out


def _repo_rel_or_redacted(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return f"<external-path>/{path.name}" if path.name else "<external-path>"


def render_markdown_report(report: dict[str, Any]) -> str:
    results = report.get("results", [])
    counts = sorted(
        {
            int(r.get("expected_count") or (r.get("pillar1_tokenizer") or {}).get("total") or 0)
            for r in results
            if (r.get("expected_count") or (r.get("pillar1_tokenizer") or {}).get("total"))
        }
    )
    if len(counts) == 1:
        tok_col = f"P1 Tok (`{counts[0]}`)"
        tok_gate = f"{counts[0]}/{counts[0]}"
    elif counts:
        tok_col = "P1 Tok"
        tok_gate = "all"
    else:
        tok_col = "P1 Tok (`451`)"
        tok_gate = "451/451"

    os_label = report.get("os") or f"{platform.system()} {platform.release()} ({platform.machine()})"
    devices = sorted({str(r.get("oracle_device") or "").upper() for r in results if r.get("oracle_device")})
    dev_str = ", ".join(devices) if devices else str(report.get("device") or "CPU / GPU")
    precs = sorted({str(r.get("precision_label") or "") for r in results if r.get("precision_label")})
    prec_str = ", ".join(precs) if precs else str(report.get("dtype_requested") or "N/A")

    lines: list[str] = [
        "# Cross-Runtime Direct Parity Report (vs. PyTorch BF16 Oracle)",
        "",
        f"- **Generated:** `{report.get('generated_utc', 'unknown')}`",
        f"- **GERu version:** `{report.get('geru_version', 'unknown')}`",
        f"- **Environment:** {os_label} | Oracle device: {dev_str} | Precision(s): {prec_str}",
        f"- **Reference Oracle:** `benchmarks/.cache/oracle/<model>/oracle_bf16.f32` (`torch.bfloat16`, SHA-256 verified)",
        f"- **Direct Parity Gates:** `P1` Tok `{tok_gate}`, `P2` RawHealth (`Err=0`, `NaN=0`, `Norm<=1e-3`) + `Mean>={TIER1_MEAN_FLOOR:.4f}` + `p01>={TIER1_P01_FLOOR:.4f}` + `Min>={TIER1_MIN_FLOOR:.4f}` + `MRL` + `LongCtx`, `P3` STS `|Delta|<={STS_HARD_DELTA:.2f}`, `P4` `SelfRet=100%` & `Top10 ANN>={BEIR_ANN_TOP10_FLOOR:.0f}%`, `P5` `B=1 vs Batch` (`0.9990` / `0.9975`)",
        "",
        "## Combined 5-Pillar Matrix (All Models & Runtimes)",
        "",
        f"| Model | Runtime | Prec | {tok_col} | P2 Mean | p01 | Min | NaN (v/e) | P2 MRL | Long-Ctx Min | P3 STS DeltaSp | P4 nDCG@10 (ANN% / Self%) | P5 B=1 vs Batch Min | Oracle (P1-P4) | All 5 Pillars |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|---|",
    ]

    for row in results:
        if row.get("status") == "crashed":
            lines.append(
                f"| {row['model_display']} | {row['runtime_display']} | {row['precision_label']} | - | - | - | - | - | - | - | - | - | - | CRASH | CRASH |"
            )
            continue

        p1 = row.get("pillar1_tokenizer", {})
        p2_mrl = row.get("pillar2_mrl", {})
        p2_lc = row.get("pillar2_long_context", {})
        p3 = row.get("pillar3_sts", {})
        p4 = row.get("pillar4_beir", {})
        p5 = row.get("pillar5_batch", {})

        p1_str = f"{p1.get('matched', 0)}/{p1.get('total', 0)} (`{p1.get('adv_matched', 0)}/{p1.get('adv_total', 0)}`)"
        nan_str = f"{row.get('non_finite_vectors', 0)}/{row.get('non_finite_elements', 0)}"
        mrl_str = "PASS" if p2_mrl.get("pass") else "FAIL"
        lc_str = _format_num(p2_lc.get("min"))
        sts_d = p3.get("delta_spearman")
        sts_str = f"{sts_d:+.3f} ({p3.get('status', '')})" if sts_d is not None and math.isfinite(sts_d) else f"FAIL ({p3.get('status', '')})"
        p4_str = (
            f"{_format_num(p4.get('cand_ndcg10'), '{:.4f}')} "
            f"({ _format_num(p4.get('top10_ann_pct'), '{:.1f}') }% / { _format_num(p4.get('self_ret_at_1_pct'), '{:.1f}') }%)"
        )
        p5_str = f"{_format_num(p5.get('min'))} (`{'PASS' if p5.get('pass') else 'FAIL'}`)"

        oracle_verdict = "PASS" if row.get("tier1_oracle_pass") else f"FAIL ({', '.join(row.get('failed_oracle_gates') or [])})"
        full_verdict = "PASS" if row.get("tier1_pass") else f"FAIL ({', '.join(row.get('failed_gates') or [])})"

        lines.append(
            f"| {row['model_display']} | {row['runtime_display']} | {row['precision_label']} | {p1_str} | "
            f"{_format_num(row.get('cosine_mean'))} | {_format_num(row.get('cosine_p01'))} | {_format_num(row.get('cosine_min'))} | "
            f"{nan_str} | {mrl_str} | {lc_str} | {sts_str} | {p4_str} | {p5_str} | {oracle_verdict} | {full_verdict} |"
        )

    lines.extend(["", "## Detailed Pillar Breakdown & Diagnostics", ""])
    for row in results:
        if row.get("status") == "crashed":
            err_clean = _redact_external_paths(str(row.get("crash_error", "")))
            lines.append(f"- **{row['model_key']} / {row['runtime_id']}**: CRASHED: `{err_clean}`")
            continue
        p1 = row.get("pillar1_tokenizer", {})
        p2_lc = row.get("pillar2_long_context", {})
        p5 = row.get("pillar5_batch", {})
        norm_str = f"{row['max_unit_norm_err']:.3e}" if row.get("max_unit_norm_err") is not None else "-"
        lines.append(
            f"- **{row['model_key']} / {row['runtime_id']}** ({row.get('wall_time_s', 0.0):.2f}s): "
            f"N={row.get('evaluated_count')}/{row.get('expected_count')}, p50=`{_format_num(row.get('cosine_p50'))}`, "
            f"p05=`{_format_num(row.get('cosine_p05'))}`, worst_idx=`{row.get('worst_doc_index')}`, "
            f"LongCtx Mean=`{_format_num(p2_lc.get('mean'))}`, P5 Mean=`{_format_num(p5.get('mean'))}`, "
            f"NormErr=`{norm_str}`"
        )
        if p1.get("mismatches_sample"):
            m0 = p1["mismatches_sample"][0]
            lines.append(f"  - Tokenizer mismatch example: idx=`{m0['index']}` (`{m0['category']}`): `{m0['preview']}`")
    lines.append("")
    return "\n".join(lines)


def merge_reports(json_paths: list[Path], manifest_models: dict[str, Any]) -> dict[str, Any]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    os_val: str | None = None
    geru_ver: str | None = None
    for p in json_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if os_val is None and data.get("os"):
            os_val = str(data["os"])
        if geru_ver is None and data.get("geru_version"):
            geru_ver = str(data["geru_version"])
        for row in data.get("results", []):
            by_key[(row["model_key"], row["runtime_id"])] = row

    model_order = list(manifest_models.keys())
    runtime_rank = {rt: idx for idx, rt in enumerate(RUNTIME_ORDER)}
    model_rank = {mk: idx for idx, mk in enumerate(model_order)}
    ordered = sorted(
        by_key.values(),
        key=lambda r: (model_rank.get(r["model_key"], 999), runtime_rank.get(r["runtime_id"], 999)),
    )
    return {
        "schema_version": 2,
        "geru_version": geru_ver or detect_geru_version(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": os_val or f"{platform.system()} {platform.release()} ({platform.machine()})",
        "oracle_reference": "oracle_bf16.f32",
        "merged_from": [_repo_rel_or_redacted(p) for p in json_paths],
        "results": ordered,
    }


def run_self_test() -> int:
    """Offline validation of all 5 direct parity pillars, NaN/Inf handling, batch builder, and merging."""
    with tempfile.TemporaryDirectory(prefix="geru_cross_parity_selftest_") as td:
        root = Path(td)
        odir = root / "oracle" / "toy"
        odir.mkdir(parents=True)
        n_docs, dim = 20, 128
        texts = [f"doc {i}\nline2" for i in range(n_docs)]
        hf_toks = [[1, 2, 3] if i != 0 else [1] * 3000 for i in range(n_docs)]
        spec_obj = {
            "model_key": "toy",
            "num_unique_texts": n_docs,
            "texts": texts,
            "hf_token_ids": hf_toks,
            "pillar1_edge_cases": [{"id": "e0", "category": "nfc", "text_idx": 1}],
            "pillar2_stratified": [{"id": f"s{i}", "text_idx": i} for i in range(4)],
            "pillar2_long_context": [{"id": "lc0", "text_idx": 0}],
            "pillar3_sts": [
                {"pair_id": "p0", "score": 0.1, "quintile": 0, "idx1": 0, "idx2": 1},
                {"pair_id": "p1", "score": 0.5, "quintile": 2, "idx1": 2, "idx2": 3},
                {"pair_id": "p2", "score": 0.9, "quintile": 4, "idx1": 4, "idx2": 5},
            ],
            "pillar4_beir": {
                "queries": [{"query_id": "q0", "text_idx": 6}],
                "corpus": [{"doc_id": "d0", "text_idx": 6}, {"doc_id": "d1", "text_idx": 7}],
                "qrels": {"q0": {"d0": 2}},
            },
        }
        spec_path = odir / "suite_spec.json"
        spec_path.write_bytes(json.dumps(spec_obj).encode("utf-8"))

        # Orthogonal-ish unit vectors so self-retrieval@1 == 100%
        oracle_vecs: list[list[float]] = []
        for i in range(n_docs):
            v = [0.0] * dim
            v[i % dim] = 1.0
            oracle_vecs.append(v)
        oracle_path = odir / "oracle_bf16.f32"
        _write_f32_matrix(oracle_path, oracle_vecs)

        manifest = {
            "num_texts": n_docs,
            "primary_oracle_file": "oracle_bf16.f32",
            "primary_oracle_sha256": sha256_file(oracle_path),
            "suite_spec_sha256": sha256_file(spec_path),
        }
        (odir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        loaded_spec, loaded_vecs, _ = load_verified_bf16_oracle(root / "oracle", "toy", dim)
        batches = build_token_budget_batches(loaded_spec)
        assert all(len(b) >= 2 for b in batches), f"single-doc batch remained: {batches}"
        assert sorted(i for b in batches for i in b) == list(range(n_docs))

        good_res = evaluate_against_oracle(
            spec=loaded_spec,
            oracle_vecs=loaded_vecs,
            candidate_vecs=[list(v) for v in loaded_vecs],
            expected_dim=dim,
            cand_token_ids=[list(t) for t in hf_toks],
            batched_vecs=[list(v) for v in loaded_vecs],
        )
        assert good_res["tier1_oracle_pass"] is True
        assert good_res["tier1_pass"] is True
        assert good_res["n_prompts"] == n_docs
        assert good_res["n_long"] == 1
        assert good_res["cosine_sd"] == 0.0
        assert good_res["long_cosine_mean"] == 1.0
        assert good_res["long_cosine_sd"] == 0.0
        assert good_res["self_retrieval_at_1_pct"] == 100.0
        assert good_res["tokenizer_match_pct"] == 100.0
        assert good_res["pillar1_tokenizer"]["pass"] is True
        assert good_res["pillar2_mrl"]["pass"] is True
        assert good_res["pillar2_long_context"]["pass"] is True
        assert good_res["pillar3_sts"]["pass"] is True
        assert good_res["pillar4_beir"]["pass"] is True
        assert good_res["pillar5_batch"]["pass"] is True

        # Fail case: tokenizer mismatch + NaN + batch drift
        bad_cands: list[list[float] | None] = [list(v) for v in loaded_vecs]
        bad_cands[5] = [float("nan")] + [0.0] * (dim - 1)
        bad_toks: list[list[int] | None] = [list(t) for t in hf_toks]
        bad_toks[1] = [999]
        bad_batch: list[list[float] | None] = [list(v) for v in loaded_vecs]
        bad_batch[2] = [0.5] + [0.0] * (dim - 1)
        bad_res = evaluate_against_oracle(
            spec=loaded_spec,
            oracle_vecs=loaded_vecs,
            candidate_vecs=bad_cands,
            expected_dim=dim,
            cand_token_ids=bad_toks,
            batched_vecs=bad_batch,
        )
        assert bad_res["tier1_oracle_pass"] is False
        assert bad_res["tier1_pass"] is False
        assert "p1_tokenizer" in bad_res["failed_gates"]
        assert "raw_health" in bad_res["failed_gates"]
        assert "p5_b1_vs_batch" in bad_res["failed_gates"]
        assert abs(percentile_sorted([0.990, 1.000], 1.0) - 0.9901) < 1e-12

        row_a = {
            "model_key": "harrier",
            "model_display": "Harrier",
            "runtime_id": "vllm_gpu",
            "runtime_display": "vLLM",
            "precision_label": "BF16",
            "oracle_device": "cuda",
            **good_res,
        }
        fake_unix_path = "/" + "home/alice/secret/model.geru"
        fake_win_path = "C:\\Us" + "ers\\Alice\\secret.bin"
        fake_crashed = {
            "model_key": "qwen3_4b",
            "model_display": "Qwen3-4B",
            "runtime_id": "tei_gpu",
            "runtime_display": "TEI",
            "precision_label": "FP16",
            "status": "crashed",
            "crash_error": f"Failed opening {fake_unix_path} and {fake_win_path}",
        }
        b1 = root / "b1.json"
        b1.write_text(json.dumps({"geru_version": "0.1.0", "results": [row_a, fake_crashed]}), encoding="utf-8")
        merged = merge_reports([b1], {"harrier": {}, "qwen3_4b": {}})
        assert merged["geru_version"] == "0.1.0", merged.get("geru_version")
        assert merged["merged_from"] == ["<external-path>/b1.json"], merged["merged_from"]
        md = render_markdown_report(merged)
        assert "- **GERu version:** `0.1.0`" in md
        assert "\u2014" not in md and "\u2013" not in md, "Cross-runtime parity report contains em/en-dash"
        assert "P1 Tok (`20`)" in md and "`20/20`" in md
        assert "Oracle (P1-P4)" in md and "All 5 Pillars" in md
        assert "CRASHED: `" in md
        assert fake_unix_path not in md and fake_win_path not in md
        assert "<external-path>/model.geru" in md and "<external-path>/secret.bin" in md

        # --no-markdown flag parsing
        ns_nomd = parse_args(["--no-markdown", "--json-out", str(root / "out.json")])
        assert ns_nomd.no_markdown is True
        ns_jsononly = parse_args(["--json-only"])
        assert ns_jsononly.no_markdown is True

        # Docker/native mode selection and command builders
        assert _resolve_parity_exec_mode("auto", native_available=True, docker_available=True) == "native"
        assert _resolve_parity_exec_mode("auto", native_available=False, docker_available=True) == "docker"
        assert _resolve_parity_exec_mode("auto", native_available=False, docker_available=False) == "native"
        assert _resolve_parity_exec_mode("docker", native_available=True, docker_available=False) == "docker"
        assert _resolve_parity_exec_mode("native", native_available=False, docker_available=True) == "native"

        ns_dkr = parse_args([
            "--exec-mode", "docker",
            "--tei-image", "ghcr.io/example/tei:test",
            "--vllm-image", "vllm/vllm-openai:test",
            "--vllm-gpu-memory-utilization", "0.75",
            "--threads", "6",
        ])
        assert ns_dkr.exec_mode == "docker"
        assert ns_dkr.tei_image == "ghcr.io/example/tei:test"
        assert ns_dkr.vllm_image == "vllm/vllm-openai:test"
        assert ns_dkr.vllm_gpu_memory_utilization == 0.75
        assert ns_dkr.threads == 6

        fake_hf = root / "hf_model"
        fake_hf.mkdir()
        tei_cmd, tei_mid, tei_cid = _build_tei_server_cmd(
            exec_mode="docker",
            hf_dir=fake_hf,
            dtype="bfloat16",
            max_model_len=8192,
            port=18081,
            threads=6,
            tei_bin=DEFAULT_TEI_BIN,
            tei_image="ghcr.io/example/tei:test",
            gpu_idx="1",
            cache_dir=None,
        )
        assert tei_cmd[:3] == ["docker", "run", "--rm"]
        assert tei_cid is not None and tei_mid == "/model"
        assert "--gpus" in tei_cmd and "device=1" in tei_cmd
        assert "--cpus" in tei_cmd and "6" in tei_cmd
        for thr_var in ("OMP_NUM_THREADS=6", "RAYON_NUM_THREADS=6", "MKL_NUM_THREADS=6", "OPENBLAS_NUM_THREADS=6"):
            assert thr_var in tei_cmd
        assert f"{fake_hf.resolve().as_posix()}:/model:ro" in tei_cmd
        assert "--port" in tei_cmd and "18081" in tei_cmd
        assert "ghcr.io/example/tei:test" in tei_cmd

        vllm_cmd, vllm_mid, vllm_cid = _build_vllm_server_cmd(
            exec_mode="docker",
            hf_dir=fake_hf,
            dtype="bfloat16",
            max_model_len=8192,
            port=18082,
            threads=6,
            vllm_python=DEFAULT_VLLM_PYTHON,
            vllm_image="vllm/vllm-openai:test",
            vllm_gpu_memory_utilization=0.75,
            gpu_idx="2",
            cache_dir=None,
        )
        assert vllm_cmd[:3] == ["docker", "run", "--rm"]
        assert vllm_cid is not None and vllm_mid == "/model"
        assert "--gpus" in vllm_cmd and "device=2" in vllm_cmd
        assert "--cpus" in vllm_cmd and "6" in vllm_cmd
        assert "--gpu-memory-utilization" in vllm_cmd and "0.75" in vllm_cmd
        for thr_var in ("OMP_NUM_THREADS=6", "RAYON_NUM_THREADS=6", "MKL_NUM_THREADS=6", "OPENBLAS_NUM_THREADS=6"):
            assert thr_var in vllm_cmd
        assert f"{fake_hf.resolve().as_posix()}:/model:ro" in vllm_cmd
        assert "--port" in vllm_cmd and "18082" in vllm_cmd

        _, nat_mid, nat_cid = _build_tei_server_cmd(
            exec_mode="native",
            hf_dir=fake_hf,
            dtype="bfloat16",
            max_model_len=8192,
            port=18083,
            threads=6,
            tei_bin=DEFAULT_TEI_BIN,
            tei_image=None,
            gpu_idx="0",
        )
        assert nat_cid is None and nat_mid == str(fake_hf)

        # Bounded-drift guard: --bounded-caps none must not fall back to determinism line
        assert _parse_bounded_caps_arg("none") == {}
        from unittest import mock as _mock
        fake_bin_dir = root / "bin"
        fake_bin_dir.mkdir()
        fake_parity_exe = fake_bin_dir / ("geru-parity.exe" if sys.platform.startswith("win") else "geru-parity")
        fake_parity_exe.write_text("", encoding="utf-8")

        def _fake_geru_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            ddir = Path(cmd[cmd.index("--dump-dir") + 1]) / "toy"
            ddir.mkdir(parents=True, exist_ok=True)
            _write_f32_matrix(ddir / "toy_e2e.f32", oracle_vecs)
            out_txt = (
                "Tokenizer Exact Match : 20/20 (100.00%) overall | 1/1 (100.00%) adversarial\n"
                "determinism max |x - y| = 1.25e-06\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out_txt, stderr="")

        with _mock.patch.object(subprocess, "run", side_effect=_fake_geru_run):
            _, _, _, no_cap_drift = _run_geru_parity(
                model_key="toy",
                hidden_size=dim,
                n_texts=n_docs,
                geru_bin_dir=fake_bin_dir,
                device="cpu",
                threads=4,
                bounded_ram_mb=None,
            )
            assert no_cap_drift is None, f"Expected None when bounded_ram_mb is None, got {no_cap_drift}"

    print("run_cross_runtime_parity.py --self-test PASSED", flush=True)
    return 0


def _parse_bounded_caps_arg(raw: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            val = int(v.strip())
            if val > 0:
                out[k.strip()] = val
        except ValueError:
            continue
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-runtime Full 5-Pillar N=451 parity vs PyTorch BF16 oracle.")
    parser.add_argument("--models", default="all", help="Comma-separated model keys or 'all'.")
    parser.add_argument("--runtimes", default="all", help="Comma-separated runtime IDs or 'all'.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Default device when --runtimes is 'all'.")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "half"))
    parser.add_argument("--geru-bin-dir", type=Path, default=DEFAULT_GERU_BIN_DIR)
    parser.add_argument("--llamacpp-dir", type=Path, default=DEFAULT_LLAMACPP_DIR)
    parser.add_argument("--llamacpp-cpu-dir", type=Path, default=DEFAULT_LLAMACPP_CPU_DIR)
    parser.add_argument("--tei-bin", type=Path, default=DEFAULT_TEI_BIN)
    parser.add_argument("--vllm-python", type=Path, default=DEFAULT_VLLM_PYTHON)
    parser.add_argument(
        "--exec-mode",
        default="auto",
        choices=("auto", "native", "docker"),
        help="Execution mode for TEI/vLLM HTTP baselines (default: auto).",
    )
    parser.add_argument("--tei-image", default=None, help="Docker image for TEI GPU.")
    parser.add_argument("--vllm-image", default=None, help="Docker image for vLLM GPU.")
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vLLM --gpu-memory-utilization (default: 0.85).",
    )
    parser.add_argument("--gpu-device", default=None, help="Optional GPU device index or UUID for Docker --gpus.")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bounded-caps", default="", help="Optional model=MiB map for CPU bounded-RAM drift check.")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument(
        "--no-markdown",
        "--json-only",
        dest="no_markdown",
        action="store_true",
        help="Write structured JSON and logs only (do not emit Markdown files).",
    )
    parser.add_argument("--merge-json", nargs="+", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")

    parser.add_argument("--internal-vllm-offline-parity-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--internal-vllm-tokenize-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-model-dir", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-oracle-dir", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-model-key", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-dtype", default="bfloat16", help=argparse.SUPPRESS)
    parser.add_argument("--worker-max-model-len", type=int, default=8192, help=argparse.SUPPRESS)
    parser.add_argument("--worker-expected-dim", type=int, default=1024, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out-f32", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out-batch-f32", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out-meta", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.internal_vllm_offline_parity_worker:
        return run_vllm_offline_parity_worker(args)
    if args.internal_vllm_tokenize_worker:
        return run_vllm_tokenize_worker(args)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_models: dict[str, Any] = manifest["models"]

    if args.merge_json:
        merged = scrub_payload(merge_reports(args.merge_json, manifest_models))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        if not args.no_markdown:
            md_text = scrub_text(render_markdown_report(merged))
            if args.md_out:
                args.md_out.parent.mkdir(parents=True, exist_ok=True)
                args.md_out.write_text(md_text, encoding="utf-8")
            print(md_text, flush=True)
        return 0

    models_dir = resolve_models_dir()
    oracle_dir = resolve_oracle_dir()

    selected_models = (
        list(manifest_models.keys())
        if args.models.strip().lower() == "all"
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    for m in selected_models:
        if m not in manifest_models:
            raise SystemExit(f"Unknown model key '{m}' (available: {', '.join(manifest_models.keys())})")

    default_runtimes = CPU_RUNTIME_ORDER if args.device == "cpu" else GPU_RUNTIME_ORDER
    selected_runtimes = (
        list(default_runtimes)
        if args.runtimes.strip().lower() == "all"
        else [r.strip() for r in args.runtimes.split(",") if r.strip()]
    )
    for r in selected_runtimes:
        if r not in RUNTIME_ORDER:
            raise SystemExit(f"Unknown runtime '{r}' (available: {', '.join(RUNTIME_ORDER)})")

    bounded_caps = _parse_bounded_caps_arg(args.bounded_caps)

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["GERU_MODELS_DIR"] = str(models_dir)
    env["GERU_ORACLE_DIR"] = str(oracle_dir)
    for thr_var in (
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[thr_var] = str(args.threads)

    docker_avail_cache: bool | None = None

    def _has_docker() -> bool:
        nonlocal docker_avail_cache
        if docker_avail_cache is None:
            docker_avail_cache = _check_docker_available()
        return docker_avail_cache

    gpu_idx = _resolve_docker_gpu_idx(env, args.gpu_device)

    results: list[dict[str, Any]] = []
    for model_key in selected_models:
        model_meta = manifest_models[model_key]
        hidden_size = int(model_meta["hidden_size"])
        hf_dir = models_dir / "hf_official" / model_meta["hf_subdir"]
        gguf_path = models_dir / model_meta["q8_0_gguf_filename"]

        spec, oracle_vecs, oracle_manifest = load_verified_bf16_oracle(oracle_dir, model_key, hidden_size)
        oracle_device = str(
            oracle_manifest.get("device")
            or (oracle_manifest.get("bf16_run_stats") or {}).get("device")
            or "unknown"
        )
        n_texts = len(spec["texts"])
        print(f"\n=== Model: {model_key} ({model_meta['display_name']}, D={hidden_size}, N={n_texts}) ===", flush=True)

        for runtime_id in selected_runtimes:
            if not runtime_id.endswith("_cpu"):
                _wait_for_gpu_idle()
            rt_display, prec_label, iface_label = _runtime_display_meta(runtime_id, args.dtype)
            print(f"  -> Running {model_key} / {runtime_id} ({prec_label}) [5-Pillar]...", flush=True)
            t0 = time.perf_counter()
            row: dict[str, Any] = {
                "model_key": model_key,
                "model_display": model_meta["display_name"],
                "runtime_id": runtime_id,
                "runtime_display": rt_display,
                "precision_label": prec_label,
                "interface_label": iface_label,
                "oracle_device": oracle_device,
            }
            try:
                cand_toks: list[list[int] | None] | None = None
                parsed_tok: tuple[int, int, int, int] | None = None
                parsed_p5: tuple[float, float] | None = None
                max_bounded_drift: float | None = None
                batched_vecs: list[list[float] | None] | None = None
                batch_errs: list[dict[str, Any]] = []
                errs: list[dict[str, Any]] = []

                if runtime_id in ("geru_cuda", "geru_cpu"):
                    g_dev = "cpu" if runtime_id == "geru_cpu" else "cuda"
                    cands, parsed_tok, parsed_p5, max_bounded_drift = _run_geru_parity(
                        model_key=model_key,
                        hidden_size=hidden_size,
                        n_texts=n_texts,
                        geru_bin_dir=args.geru_bin_dir,
                        device=g_dev,
                        threads=args.threads,
                        bounded_ram_mb=bounded_caps.get(model_key) if g_dev == "cpu" else None,
                    )
                elif runtime_id in ("llamacpp_cuda", "llamacpp_cpu"):
                    is_cpu_lcpp = runtime_id == "llamacpp_cpu"
                    lcpp_dir = args.llamacpp_cpu_dir if (is_cpu_lcpp and args.llamacpp_cpu_dir.is_dir()) else args.llamacpp_dir
                    srv_bin = lcpp_dir / ("llama-server.exe" if sys.platform.startswith("win") else "llama-server")
                    if not srv_bin.is_file():
                        raise FileNotFoundError(f"Missing llama-server: {srv_bin}")
                    port = _find_free_port()
                    srv_cmd = [
                        str(srv_bin),
                        "-m",
                        str(gguf_path),
                        "-ngl",
                        "0" if is_cpu_lcpp else "99",
                        "-fa",
                        "on",
                        "-t",
                        str(args.threads),
                        "--embedding",
                        "--pooling",
                        "last",
                        "-c",
                        str(args.max_model_len),
                        "-b",
                        str(args.max_model_len),
                        "-ub",
                        str(args.max_model_len),
                        "--no-cache-prompt",
                        "--cache-ram",
                        "0",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                    ]
                    lcpp_env = env.copy()
                    if sys.platform.startswith("linux"):
                        cur_ld = lcpp_env.get("LD_LIBRARY_PATH", "")
                        lcpp_env["LD_LIBRARY_PATH"] = (
                            f"{lcpp_dir}:{cur_ld}" if cur_ld else str(lcpp_dir)
                        )
                    cands, errs, batched_vecs, batch_errs, cand_toks = _run_http_server_runtime(
                        runtime_id=runtime_id,
                        srv_cmd=srv_cmd,
                        base_url=f"http://127.0.0.1:{port}",
                        endpoint="/v1/embeddings",
                        model_name=str(gguf_path),
                        spec=spec,
                        expected_dim=hidden_size,
                        env=lcpp_env,
                        tokenize_kind="llamacpp",
                    )
                elif runtime_id == "tei_gpu":
                    tei_mode = _resolve_parity_exec_mode(
                        args.exec_mode,
                        native_available=args.tei_bin.is_file(),
                        docker_available=_has_docker() if args.exec_mode == "auto" else False,
                    )
                    if tei_mode == "native" and not args.tei_bin.is_file():
                        raise FileNotFoundError(f"Missing TEI binary: {args.tei_bin}")
                    port = _find_free_port()
                    srv_cmd, srv_model_name, docker_cid = _build_tei_server_cmd(
                        exec_mode=tei_mode,
                        hf_dir=hf_dir,
                        dtype=args.dtype,
                        max_model_len=args.max_model_len,
                        port=port,
                        threads=args.threads,
                        tei_bin=args.tei_bin,
                        tei_image=args.tei_image,
                        gpu_idx=gpu_idx,
                        cache_dir=CACHE_DIR,
                    )
                    cands, errs, batched_vecs, batch_errs, cand_toks = _run_http_server_runtime(
                        runtime_id=runtime_id,
                        srv_cmd=srv_cmd,
                        base_url=f"http://127.0.0.1:{port}",
                        endpoint="/embed",
                        model_name=srv_model_name,
                        spec=spec,
                        expected_dim=hidden_size,
                        env=env,
                        tokenize_kind="tei",
                        docker_cid=docker_cid,
                    )
                elif runtime_id == "vllm_offline_gpu":
                    if not args.vllm_python.is_file():
                        raise FileNotFoundError(f"Missing vLLM Python: {args.vllm_python}")
                    cands, errs, batched_vecs, batch_errs, cand_toks = _run_vllm_offline_runtime(
                        model_dir=hf_dir,
                        oracle_dir=oracle_dir,
                        model_key=model_key,
                        expected_dim=hidden_size,
                        dtype=args.dtype,
                        max_model_len=args.max_model_len,
                        vllm_python=args.vllm_python,
                        n_texts=n_texts,
                        env=env,
                    )
                elif runtime_id == "vllm_gpu":
                    vllm_mode = _resolve_parity_exec_mode(
                        args.exec_mode,
                        native_available=args.vllm_python.is_file(),
                        docker_available=_has_docker() if args.exec_mode == "auto" else False,
                    )
                    if vllm_mode == "native" and not args.vllm_python.is_file():
                        raise FileNotFoundError(f"Missing vLLM Python: {args.vllm_python}")
                    if args.vllm_python.is_file():
                        tok_py = args.vllm_python
                        vllm_tok_kind: str | None = None
                    elif importlib.util.find_spec("transformers") is not None:
                        tok_py = Path(sys.executable)
                        vllm_tok_kind = None
                    else:
                        tok_py = None
                        vllm_tok_kind = "vllm"
                    if tok_py is not None:
                        cand_toks = _run_hf_tokenize_via_vllm_python(
                            model_dir=hf_dir,
                            oracle_dir=oracle_dir,
                            model_key=model_key,
                            vllm_python=tok_py,
                            env=env,
                        )
                    port = _find_free_port()
                    srv_cmd, srv_model_name, docker_cid = _build_vllm_server_cmd(
                        exec_mode=vllm_mode,
                        hf_dir=hf_dir,
                        dtype=args.dtype,
                        max_model_len=args.max_model_len,
                        port=port,
                        threads=args.threads,
                        vllm_python=args.vllm_python,
                        vllm_image=args.vllm_image,
                        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                        gpu_idx=gpu_idx,
                        cache_dir=CACHE_DIR,
                    )
                    cands, errs, batched_vecs, batch_errs, http_toks = _run_http_server_runtime(
                        runtime_id=runtime_id,
                        srv_cmd=srv_cmd,
                        base_url=f"http://127.0.0.1:{port}",
                        endpoint="/v1/embeddings",
                        model_name=srv_model_name,
                        spec=spec,
                        expected_dim=hidden_size,
                        env=env,
                        tokenize_kind=vllm_tok_kind,
                        docker_cid=docker_cid,
                    )
                    if cand_toks is None and http_toks is not None:
                        cand_toks = http_toks
                else:
                    raise ValueError(f"Unsupported runtime: {runtime_id}")

                metrics = evaluate_against_oracle(
                    spec=spec,
                    oracle_vecs=oracle_vecs,
                    candidate_vecs=cands,
                    expected_dim=hidden_size,
                    doc_errors=errs,
                    cand_token_ids=cand_toks,
                    parsed_geru_tok=parsed_tok,
                    batched_vecs=batched_vecs,
                    batch_errors=batch_errs,
                    parsed_geru_p5=parsed_p5,
                )
                row.update(metrics)
                row["max_bounded_drift"] = max_bounded_drift
                row["status"] = "ok"
                row["wall_time_s"] = round(time.perf_counter() - t0, 3)
                print(
                    f"     done in {row['wall_time_s']}s | Tok={row['pillar1_tokenizer']['matched']}/{row['pillar1_tokenizer']['total']} "
                    f"Mean={_format_num(row['cosine_mean'])} Min={_format_num(row['cosine_min'])} "
                    f"P5={_format_num(row['pillar5_batch']['min'])} | Oracle={'PASS' if row['tier1_oracle_pass'] else 'FAIL'} "
                    f"All5={'PASS' if row['tier1_pass'] else 'FAIL'}",
                    flush=True,
                )
            except Exception as exc:
                row["status"] = "crashed"
                row["tier1_oracle_pass"] = False
                row["tier1_pass"] = False
                row["failed_oracle_gates"] = ["crashed"]
                row["failed_gates"] = ["crashed"]
                row["crash_error"] = str(exc)
                row["wall_time_s"] = round(time.perf_counter() - t0, 3)
                print(f"     CRASHED in {row['wall_time_s']}s: {exc}", flush=True)
            results.append(row)

    report = {
        "schema_version": 2,
        "geru_version": detect_geru_version(geru_bin_dir=args.geru_bin_dir),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "oracle_reference": "oracle_bf16.f32",
        "dtype_requested": args.dtype,
        "results": results,
    }
    clean_report = scrub_payload(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(clean_report, indent=2), encoding="utf-8")
    if not args.no_markdown:
        md_text = scrub_text(render_markdown_report(clean_report))
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md_text, encoding="utf-8")
        print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
