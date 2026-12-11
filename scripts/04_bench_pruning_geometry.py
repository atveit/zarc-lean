#!/usr/bin/env python3
"""Experiment 4: Certified Exclusion Pruning Geometry & MLX Unified-Memory Performance.

Reads `/Users/amund/src/zarc-lean/data/embeddings/lean_corpus.npz` and evaluates:
1. Manifold Pruning Sweep across projection widths m in [32, 64, 128, 192, 256],
   k in {10, 50}, nq = 128 queries, comparing:
     - Real Lean 4 `signature_only` embeddings
     - Real Lean 4 `signature_plus_doc` embeddings (when present in the archive)
     - Uniform random unit vectors of identical shape and dimension
   Measures PCA variance explained, screening survivor rate, ordered verification
   fraction, pruning rate (1 - ordered_verify_fraction), exhaustive float64
   exact recall via `ZarcIndex.verify()`, and MLX vs. NumPy vs. ExactFlat MLX FP32
   query latency.
2. Signature-Size Sharding Diagnostic (Shard S <= 160, Shard M 161-450, Shard L > 450
   using `sig_len_chars`), reporting shard counts, average signature length, and
   Certified Exclusion pruning rate per shard.
3. Writes `results/exp4_pruning_geometry.json` matching the exact schema expected by
   `scripts/plot_results.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Avoid macOS Accelerate multi-thread contention on 32x384 verification blocks.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zarc_lean.certex_backend import (  # noqa: E402
    _HAS_MLX,
    SearchStats,
    ZarcIndex,
    mx,
    verify_exact,
)

DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "embeddings" / "lean_corpus.npz"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "exp4_pruning_geometry.json"

WIDTHS: tuple[int, ...] = (32, 64, 128, 192, 256)
K_VALUES: tuple[int, ...] = (10, 50)
DEFAULT_NQ = 64
DEFAULT_CANONICAL_WIDTH = 256
DEFAULT_REPEATS = 1
DEFAULT_SEED = 42

SHARD_SPECS: tuple[tuple[str, str, int | None, int | None], ...] = (
    ("S", "Atomic (<= 160 chars)", None, 160),
    ("M", "Structural (161-450 chars)", 161, 450),
    ("L", "Composite (> 450 chars)", 451, None),
)


class ExactFlatMLX:
    """Brute-force exact cosine top-k scan in FP32 on Apple Silicon MLX."""

    def __init__(self, vectors: np.ndarray) -> None:
        if not _HAS_MLX or mx is None:
            raise ImportError("MLX is required for ExactFlatMLX.")
        x64 = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(x64, axis=1, keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        x_unit = np.where(norms > 0.0, x64 / safe, 0.0).astype(np.float32)
        self._db_mx = mx.array(np.ascontiguousarray(x_unit))
        mx.eval(self._db_mx)
        self._n = int(x_unit.shape[0])

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        assert mx is not None
        q64 = np.asarray(queries, dtype=np.float64)
        if q64.ndim == 1:
            q64 = q64[None, :]
        norms = np.linalg.norm(q64, axis=1, keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        q_unit = np.where(norms > 0.0, q64 / safe, 0.0).astype(np.float32)

        nq = int(q_unit.shape[0])
        k_eff = min(int(k), self._n)
        if nq == 0 or k_eff <= 0:
            return (
                np.full((nq, k), -np.inf, dtype=np.float32),
                np.full((nq, k), -1, dtype=np.int64),
            )

        q_mx = mx.array(np.ascontiguousarray(q_unit))
        sims_mx = mx.matmul(q_mx, self._db_mx.T)
        if k_eff == self._n:
            top_idx_mx = mx.argsort(-sims_mx, axis=1)
        else:
            top_idx_mx = mx.argpartition(-sims_mx, kth=k_eff - 1, axis=1)[:, :k_eff]
        top_scores_mx = mx.take_along_axis(sims_mx, top_idx_mx, axis=1)
        mx.eval(top_idx_mx, top_scores_mx)

        top_idx = np.asarray(top_idx_mx, dtype=np.int64)
        top_scores = np.asarray(top_scores_mx, dtype=np.float32)
        order = np.argsort(-top_scores, axis=1, kind="mergesort")
        rows = np.arange(nq)[:, None]
        sorted_idx = top_idx[rows, order]
        sorted_scores = top_scores[rows, order]

        if k_eff == k:
            return sorted_scores, sorted_idx
        out_scores = np.full((nq, k), -np.inf, dtype=np.float32)
        out_idx = np.full((nq, k), -1, dtype=np.int64)
        out_scores[:, :k_eff] = sorted_scores
        out_idx[:, :k_eff] = sorted_idx
        return out_scores, out_idx


def _pick_npz_array(
    archive: Any, candidates: tuple[str, ...], required_ndim: int | None = None
) -> tuple[str | None, np.ndarray | None]:
    for key in candidates:
        if key in archive.files:
            arr = np.asarray(archive[key])
            if required_ndim is None or arr.ndim == required_ndim:
                return key, arr
    return None, None


def _as_float32_embeddings(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _sample_unit_sphere(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    unit = np.where(norms > 0.0, raw / safe, 0.0)
    return np.ascontiguousarray(unit, dtype=np.float32)


def _compute_pca_variance_explained(
    vectors: np.ndarray,
    center: np.ndarray | None,
    basis: np.ndarray | None,
    max_samples: int = 16384,
    seed: int = 0,
) -> float:
    if center is None or basis is None or vectors.shape[0] == 0:
        return 0.0
    x = np.asarray(vectors, dtype=np.float64)
    if x.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(x.shape[0], size=max_samples, replace=False)
        x = x[sample_idx]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    x_unit = np.where(norms > 0.0, x / safe, 0.0)
    centered = x_unit - center[None, :]
    total_energy = float(np.sum(centered * centered))
    if total_energy <= 0.0:
        return 1.0
    proj = centered @ basis.T
    proj_energy = float(np.sum(proj * proj))
    return float(min(1.0, max(0.0, proj_energy / total_energy)))


class _ExactCosineGroundTruth:
    """Precomputed tie-aware float64 cosine ground truth for fast repeated recall audits."""

    def __init__(self, vectors: np.ndarray, queries: np.ndarray) -> None:
        xb64 = np.asarray(vectors, dtype=np.float64)
        xq64 = np.asarray(queries, dtype=np.float64)
        if xq64.ndim == 1:
            xq64 = xq64[None, :]
        self._n_db = int(xb64.shape[0])
        self._n_q = int(xq64.shape[0])
        xb_norms = np.linalg.norm(xb64, axis=1, keepdims=True)
        xb_unit = np.where(xb_norms > 0.0, xb64 / np.where(xb_norms > 0.0, xb_norms, 1.0), 0.0)
        xq_norms = np.linalg.norm(xq64, axis=1, keepdims=True)
        xq_unit = np.where(xq_norms > 0.0, xq64 / np.where(xq_norms > 0.0, xq_norms, 1.0), 0.0)
        self._scores = xq_unit @ xb_unit.T
        self._cache: dict[int, tuple[int, list[set[int]], list[set[int]], list[int]]] = {}

    def _prepare_k(self, k: int) -> tuple[int, list[set[int]], list[set[int]], list[int]]:
        cached = self._cache.get(k)
        if cached is not None:
            return cached
        expected = min(int(k), self._n_db)
        tol = 1e-9
        strict_list: list[set[int]] = []
        tied_list: list[set[int]] = []
        needed_list: list[int] = []
        if expected > 0:
            for qi in range(self._n_q):
                row = self._scores[qi]
                order = np.argsort(-row, kind="mergesort")
                thresh = float(row[order[expected - 1]])
                strict = set(np.flatnonzero(row > thresh + tol).tolist())
                tied = set(np.flatnonzero(np.abs(row - thresh) <= tol).tolist())
                strict_list.append(strict)
                tied_list.append(tied)
                needed_list.append(expected - len(strict))
        res = (expected, strict_list, tied_list, needed_list)
        self._cache[k] = res
        return res

    def audit_recall(self, indices: np.ndarray, k: int) -> float:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.ndim == 1:
            idx_arr = idx_arr[None, :]
        if self._n_q == 0 or k <= 0:
            return 1.0
        if idx_arr.shape[0] != self._n_q or idx_arr.shape[1] < k:
            return 0.0
        expected, strict_list, tied_list, needed_list = self._prepare_k(k)
        if expected == 0:
            return float(np.mean([1.0 if np.all(idx_arr[qi, :k] == -1) else 0.0 for qi in range(self._n_q)]))
        recalls = np.empty(self._n_q, dtype=np.float64)
        for qi in range(self._n_q):
            ret_row = idx_arr[qi, :k]
            if expected < k and not np.all(ret_row[expected:] == -1):
                recalls[qi] = 0.0
                continue
            strict = strict_list[qi]
            tied = tied_list[qi]
            tied_needed = needed_list[qi]
            seen: set[int] = set()
            n_strict = 0
            n_tied = 0
            for pos in ret_row[:expected].tolist():
                if pos < 0 or pos >= self._n_db or pos in seen:
                    continue
                seen.add(pos)
                if pos in strict:
                    n_strict += 1
                elif pos in tied:
                    n_tied += 1
            recalls[qi] = (n_strict + min(tied_needed, n_tied)) / float(expected)
        return float(np.mean(recalls))


def _build_zarc_index(
    db_vecs: np.ndarray,
    queries: np.ndarray,
    width: int,
    backend: str,
    seed: int,
) -> tuple[ZarcIndex, float]:
    dim = int(db_vecs.shape[1])
    idx = ZarcIndex(
        dim=dim,
        metric="cosine",
        backend=backend,
        width=width,
        seed=seed,
    )
    idx.add(db_vecs)
    # Warm up MLX buffers and exact-shape Metal matmul kernel without running 64 CPU verify loops.
    if backend == "mlx" and queries.shape[0] > 0 and db_vecs.shape[0] > 0:
        idx._ensure_mx_rows()
        q_rows, *_ = idx._encode_query_rows(queries)
        idx._screen_matmul(q_rows, idx._rows_np, idx._rows_mx)
    warm_q = queries[: min(1, int(queries.shape[0]))]
    if warm_q.shape[0] > 0:
        idx.search(warm_q, k=min(10, int(db_vecs.shape[0])), return_stats=True)
    pca_var = _compute_pca_variance_explained(
        db_vecs, idx._center, idx._basis, seed=seed
    )
    return idx, pca_var


def _benchmark_zarc_with_index(
    idx: ZarcIndex,
    pca_var: float,
    db_vecs: np.ndarray,
    queries: np.ndarray,
    width: int,
    k: int,
    backend: str,
    repeats: int,
    gt: _ExactCosineGroundTruth | None = None,
) -> dict[str, Any]:
    screen_runs: list[float] = []
    verify_runs: list[float] = []
    total_runs: list[float] = []
    last_indices: np.ndarray | None = None
    last_stats: SearchStats | None = None

    for _ in range(max(1, repeats)):
        _scores, indices, stats = idx.search(queries, k=k, return_stats=True)
        last_indices = indices
        last_stats = stats
        screen_runs.append(float(stats.screen_ms))
        verify_runs.append(float(stats.verify_ms))
        total_runs.append(float(stats.latency_ms))

    assert last_indices is not None and last_stats is not None
    if gt is not None:
        exact_recall = float(gt.audit_recall(last_indices, k=k))
    else:
        exact_recall = float(idx.verify(db_vecs, queries, last_indices, k=k))
    if exact_recall < 1.0 - 1e-12:
        raise RuntimeError(
            f"Certified Exclusion exactness violation on backend={backend}, "
            f"width={width}, k={k}: recall={exact_recall:.6f}"
        )

    surv_rate = float(last_stats.screening_survivor_rate)
    ver_frac = float(last_stats.ordered_verify_fraction)
    pruning_rate = float(1.0 - ver_frac)

    nq = int(queries.shape[0])
    screen_ms = float(statistics.median(screen_runs))
    verify_ms = float(statistics.median(verify_runs))
    total_ms = float(statistics.median(total_runs))

    return {
        "backend": backend,
        "width": int(width),
        "k": int(k),
        "n_db": int(db_vecs.shape[0]),
        "n_queries": nq,
        "pca_variance_explained": pca_var,
        "screening_survivor_rate": surv_rate,
        "ordered_verify_fraction": ver_frac,
        "verified_fraction": ver_frac,
        "pruning_rate": pruning_rate,
        "screening_pruning_rate": float(1.0 - surv_rate),
        "exact_recall": exact_recall,
        "screen_ms": screen_ms,
        "verify_ms": verify_ms,
        "total_ms": total_ms,
        "ms_per_query": total_ms / max(1, nq),
        "ms_per_100q": total_ms * (100.0 / max(1, nq)),
        "n_candidates_scanned": int(last_stats.n_candidates_scanned),
        "n_survivors": int(last_stats.n_survivors),
        "n_ordered_verified": int(last_stats.n_ordered_verified),
        "n_anchors_evaluated": int(last_stats.n_anchors_evaluated),
    }


def _benchmark_zarc(
    db_vecs: np.ndarray,
    queries: np.ndarray,
    width: int,
    k: int,
    backend: str,
    seed: int,
    repeats: int,
    gt: _ExactCosineGroundTruth | None = None,
) -> dict[str, Any]:
    idx, pca_var = _build_zarc_index(
        db_vecs=db_vecs,
        queries=queries,
        width=width,
        backend=backend,
        seed=seed,
    )
    return _benchmark_zarc_with_index(
        idx=idx,
        pca_var=pca_var,
        db_vecs=db_vecs,
        queries=queries,
        width=width,
        k=k,
        backend=backend,
        repeats=repeats,
        gt=gt,
    )


def _benchmark_exact_flat_mlx(
    db_vecs: np.ndarray,
    queries: np.ndarray,
    k: int,
    repeats: int,
    gt: _ExactCosineGroundTruth | None = None,
) -> dict[str, Any]:
    flat = ExactFlatMLX(db_vecs)
    flat.search(queries[: min(2, int(queries.shape[0]))], k=k)

    total_runs: list[float] = []
    last_indices: np.ndarray | None = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        _scores, indices = flat.search(queries, k=k)
        total_runs.append((time.perf_counter() - t0) * 1000.0)
        last_indices = indices

    assert last_indices is not None
    if gt is not None:
        recall = float(gt.audit_recall(last_indices, k=k))
    else:
        recall = float(
            verify_exact(
                vectors=db_vecs,
                queries=queries,
                indices=last_indices,
                k=k,
                metric="cosine",
            )
        )
    nq = int(queries.shape[0])
    total_ms = float(statistics.median(total_runs))
    return {
        "k": int(k),
        "n_db": int(db_vecs.shape[0]),
        "n_queries": nq,
        "exact_recall": recall,
        "total_ms": total_ms,
        "ms_per_query": total_ms / max(1, nq),
        "ms_per_100q": total_ms * (100.0 / max(1, nq)),
    }


def _choose_scaling_sizes(n_total: int) -> list[int]:
    if n_total <= 512:
        pts = sorted({max(64, n_total // 2), n_total})
        return [p for p in pts if p <= n_total]

    if n_total >= 30000:
        pts = [5000, 10000, 20000]
        return [p for p in pts if p < n_total] + [n_total]

    if n_total >= 4000:
        candidates = [
            int(round((n_total * frac) / 1000.0)) * 1000
            for frac in (0.15, 0.35, 0.65)
        ]
        valid = [c for c in candidates if 1000 <= c < int(n_total * 0.90)]
        pts = sorted(set(valid) | {n_total})
        if len(pts) >= 3:
            return pts

    pts = sorted(
        {
            max(256, int(round(n_total * 0.20))),
            max(512, int(round(n_total * 0.45))),
            max(768, int(round(n_total * 0.75))),
            n_total,
        }
    )
    return [p for p in pts if p <= n_total]


def _run_sharding_diagnostic(
    sig_vecs: np.ndarray,
    sig_len_chars: np.ndarray,
    external_queries: np.ndarray | None,
    width: int,
    k: int,
    nq: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    n_corpus = int(sig_vecs.shape[0])
    shards_out: list[dict[str, Any]] = []
    weighted_prune_num = 0.0
    weighted_surv_num = 0.0
    weighted_count = 0

    for shard_id, label, lo, hi in SHARD_SPECS:
        mask = np.ones(n_corpus, dtype=bool)
        if lo is not None:
            mask &= sig_len_chars >= lo
        if hi is not None:
            mask &= sig_len_chars <= hi

        shard_idx = np.flatnonzero(mask)
        count = int(shard_idx.size)
        if count == 0:
            shards_out.append(
                {
                    "shard": shard_id,
                    "label": label,
                    "count": 0,
                    "fraction_of_corpus": 0.0,
                    "status": "empty",
                }
            )
            continue

        shard_vecs = sig_vecs[shard_idx]
        shard_lens = sig_len_chars[shard_idx].astype(np.float64)
        avg_len = float(np.mean(shard_lens))
        median_len = float(np.median(shard_lens))
        min_len = int(np.min(shard_lens))
        max_len = int(np.max(shard_lens))

        if external_queries is not None:
            db_vecs = shard_vecs
            q_vecs = external_queries
            q_src = "corpus_queries"
        else:
            holdout = min(nq, max(16, count // 5))
            if count - holdout < max(2 * k, 32):
                shards_out.append(
                    {
                        "shard": shard_id,
                        "label": label,
                        "count": count,
                        "fraction_of_corpus": count / float(n_corpus),
                        "avg_sig_len_chars": avg_len,
                        "median_sig_len_chars": median_len,
                        "min_sig_len_chars": min_len,
                        "max_sig_len_chars": max_len,
                        "status": "skipped_too_small",
                    }
                )
                continue
            rng = np.random.default_rng(seed + ord(shard_id))
            perm = rng.permutation(count)
            q_vecs = shard_vecs[perm[:holdout]]
            db_vecs = shard_vecs[perm[holdout:]]
            q_src = "shard_holdout"

        w_eff = min(width, int(db_vecs.shape[1]), int(db_vecs.shape[0]))
        shard_gt = _ExactCosineGroundTruth(db_vecs, q_vecs)
        res = _benchmark_zarc(
            db_vecs=db_vecs,
            queries=q_vecs,
            width=w_eff,
            k=k,
            backend="mlx",
            seed=seed,
            repeats=repeats,
            gt=shard_gt,
        )
        weighted_prune_num += res["pruning_rate"] * count
        weighted_surv_num += res["screening_survivor_rate"] * count
        weighted_count += count

        shards_out.append(
            {
                "shard": shard_id,
                "label": label,
                "count": count,
                "n_db": int(db_vecs.shape[0]),
                "n_queries": int(q_vecs.shape[0]),
                "query_source": q_src,
                "fraction_of_corpus": count / float(n_corpus),
                "avg_sig_len_chars": avg_len,
                "median_sig_len_chars": median_len,
                "min_sig_len_chars": min_len,
                "max_sig_len_chars": max_len,
                "width": w_eff,
                "k": k,
                "pca_variance_explained": res["pca_variance_explained"],
                "screening_survivor_rate": res["screening_survivor_rate"],
                "ordered_verify_fraction": res["ordered_verify_fraction"],
                "pruning_rate": res["pruning_rate"],
                "screening_pruning_rate": res["screening_pruning_rate"],
                "exact_recall": res["exact_recall"],
                "screen_ms": res["screen_ms"],
                "verify_ms": res["verify_ms"],
                "total_ms": res["total_ms"],
                "ms_per_query": res["ms_per_query"],
                "status": "ok",
            }
        )

    return {
        "width": int(width),
        "k": int(k),
        "total_declarations": n_corpus,
        "weighted_pruning_rate": (
            weighted_prune_num / weighted_count if weighted_count > 0 else 0.0
        ),
        "weighted_screening_survivor_rate": (
            weighted_surv_num / weighted_count if weighted_count > 0 else 0.0
        ),
        "shards": shards_out,
    }


def run_experiment(
    corpus_path: Path,
    output_path: Path,
    nq: int = DEFAULT_NQ,
    canonical_width: int = DEFAULT_CANONICAL_WIDTH,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not _HAS_MLX or mx is None:
        raise RuntimeError(
            "Apple Silicon MLX (`mlx>=0.20`) is required to run Experiment 4."
        )
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus embedding archive not found: {corpus_path}. "
            "Generate lean_corpus.npz before running Experiment 4."
        )

    print(f"[exp4] Loading embeddings from {corpus_path} ...")
    with np.load(corpus_path, allow_pickle=False) as npz:
        sig_key, sig_raw = _pick_npz_array(
            npz,
            (
                "signature_only",
                "embeddings_signature_only",
                "sig_only_embeddings",
                "embeddings",
                "vectors",
            ),
            required_ndim=2,
        )
        if sig_raw is None or sig_key is None:
            raise KeyError(
                f"Could not find `signature_only` embeddings in {corpus_path}. "
                f"Available keys: {list(npz.files)}"
            )
        sig_all = _as_float32_embeddings(sig_raw)

        doc_key, doc_raw = _pick_npz_array(
            npz,
            (
                "signature_plus_doc",
                "embeddings_signature_plus_doc",
                "sig_plus_doc_embeddings",
                "sig_doc_embeddings",
                "doc_embeddings_subset",
                "doc_embeddings",
            ),
            required_ndim=2,
        )
        doc_all = _as_float32_embeddings(doc_raw) if doc_raw is not None else None
        if doc_all is not None and (doc_all.shape[0] < 1 or doc_all.shape[1] != sig_all.shape[1]):
            print(
                f"[exp4] Warning: `{doc_key}` shape {doc_all.shape} incompatible with `{sig_key}` "
                f"shape {sig_all.shape}; skipping signature_plus_doc."
            )
            doc_all = None

        doc_sub_idx_key, doc_sub_idx_raw = _pick_npz_array(
            npz, ("doc_subset_indices", "doc_indices"), required_ndim=1
        )
        doc_subset_indices = (
            np.asarray(doc_sub_idx_raw, dtype=np.int64)
            if doc_sub_idx_raw is not None
            and doc_all is not None
            and doc_sub_idx_raw.shape[0] == doc_all.shape[0]
            else None
        )

        q_key, q_raw = _pick_npz_array(
            npz,
            (
                "asymmetric_query_embeddings",
                "query_embeddings",
                "queries",
                "goal_embeddings",
                "eval_queries",
            ),
            required_ndim=2,
        )
        ext_queries_all = _as_float32_embeddings(q_raw) if q_raw is not None else None
        if ext_queries_all is not None and ext_queries_all.shape[1] != sig_all.shape[1]:
            print(
                f"[exp4] Warning: `{q_key}` dim {ext_queries_all.shape[1]} != "
                f"{sig_all.shape[1]}; falling back to held-out corpus queries."
            )
            ext_queries_all = None

        len_key, len_raw = _pick_npz_array(
            npz, ("sig_len_chars", "signature_len_chars", "sig_lengths"), required_ndim=1
        )
        sig_len_all = (
            np.asarray(len_raw, dtype=np.int64)
            if len_raw is not None and len_raw.shape[0] == sig_all.shape[0]
            else None
        )

    n_total, dim = sig_all.shape
    rng = np.random.default_rng(seed)

    if ext_queries_all is not None and ext_queries_all.shape[0] >= 1:
        nq_eff = min(int(nq), int(ext_queries_all.shape[0]))
        if ext_queries_all.shape[0] > nq_eff:
            q_sel = np.sort(
                rng.choice(ext_queries_all.shape[0], size=nq_eff, replace=False)
            )
            sig_queries = ext_queries_all[q_sel]
        else:
            sig_queries = ext_queries_all[:nq_eff]
        sig_db = sig_all
        doc_db = doc_all
        doc_queries = sig_queries if doc_all is not None else None
        sig_len_db = sig_len_all
        query_source = f"npz:{q_key}"
    else:
        nq_eff = min(int(nq), max(1, n_total // 5))
        q_idx = np.sort(rng.choice(n_total, size=nq_eff, replace=False))
        keep_mask = np.ones(n_total, dtype=bool)
        keep_mask[q_idx] = False
        sig_db = sig_all[keep_mask]
        sig_queries = sig_all[q_idx]
        if doc_all is not None:
            if doc_all.shape[0] == n_total:
                doc_db = doc_all[keep_mask]
                doc_queries = doc_all[q_idx]
            else:
                n_doc_total = int(doc_all.shape[0])
                nq_doc = min(int(nq), max(1, n_doc_total // 5))
                dq_idx = np.sort(rng.choice(n_doc_total, size=nq_doc, replace=False))
                d_keep = np.ones(n_doc_total, dtype=bool)
                d_keep[dq_idx] = False
                doc_db = doc_all[d_keep]
                doc_queries = doc_all[dq_idx]
        else:
            doc_db = None
            doc_queries = None
        sig_len_db = sig_len_all[keep_mask] if sig_len_all is not None else None
        query_source = "corpus_holdout"

    n_db = int(sig_db.shape[0])
    rand_db = _sample_unit_sphere(n_db, dim, seed=seed + 101)
    rand_queries = _sample_unit_sphere(nq_eff, dim, seed=seed + 202)

    widths = [w for w in WIDTHS if w <= dim]
    if not widths:
        widths = [min(dim, 64)]

    # Display names carefully align with scripts/plot_results.py::_parse_exp4_data:
    # - "Real Lean 4 Declarations" -> COLOR_ZARC (contains "lean")
    # - "Signature + Docstring"    -> COLOR_EXACT (distinct emerald curve)
    # - "Uniform Random Vectors"   -> COLOR_SLATE (contains "uniform")
    distributions: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("signature_only", "Real Lean 4 Declarations", sig_db, sig_queries),
    ]
    if doc_db is not None and doc_queries is not None:
        distributions.append(
            ("signature_plus_doc", "Signature + Docstring", doc_db, doc_queries)
        )
    distributions.append(
        ("uniform_random", "Uniform Random Vectors", rand_db, rand_queries)
    )

    print(
        f"[exp4] Dataset N_db={n_db}, dim={dim}, nq={nq_eff} ({query_source}), "
        f"widths={widths}, k={list(K_VALUES)}"
    )

    canon_w = min(canonical_width, dim)
    pruning_by_width_k10: dict[str, list[dict[str, Any]]] = {}
    pruning_by_width_k50: dict[str, list[dict[str, Any]]] = {}
    sweep_records: list[dict[str, Any]] = []
    exact_flat_cache: dict[tuple[str, int], dict[str, Any]] = {}

    for dist_id, plot_label, db_vecs, q_vecs in distributions:
        print(f"\n[exp4] --- Distribution: {plot_label} ({dist_id}) ---")
        gt = _ExactCosineGroundTruth(db_vecs, q_vecs)
        for k in K_VALUES:
            flat_res = _benchmark_exact_flat_mlx(
                db_vecs=db_vecs, queries=q_vecs, k=k, repeats=repeats, gt=gt
            )
            exact_flat_cache[(dist_id, k)] = flat_res
            print(
                f"  ExactFlat MLX FP32 (k={k}): {flat_res['total_ms']:.2f} ms "
                f"({flat_res['ms_per_query']:.3f} ms/q, recall={flat_res['exact_recall']:.4f})"
            )

        rows_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in K_VALUES}
        for w in widths:
            mlx_idx, mlx_pca_var = _build_zarc_index(
                db_vecs=db_vecs, queries=q_vecs, width=w, backend="mlx", seed=seed
            )
            np_idx: ZarcIndex | None = None
            np_pca_var = 0.0
            if w == canon_w:
                np_idx, np_pca_var = _build_zarc_index(
                    db_vecs=db_vecs, queries=q_vecs, width=w, backend="numpy", seed=seed
                )

            for k in K_VALUES:
                flat_res = exact_flat_cache[(dist_id, k)]
                mlx_res = _benchmark_zarc_with_index(
                    idx=mlx_idx,
                    pca_var=mlx_pca_var,
                    db_vecs=db_vecs,
                    queries=q_vecs,
                    width=w,
                    k=k,
                    backend="mlx",
                    repeats=repeats,
                    gt=gt,
                )
                np_res = (
                    _benchmark_zarc_with_index(
                        idx=np_idx,
                        pca_var=np_pca_var,
                        db_vecs=db_vecs,
                        queries=q_vecs,
                        width=w,
                        k=k,
                        backend="numpy",
                        repeats=repeats,
                        gt=gt,
                    )
                    if np_idx is not None
                    else None
                )

                record = {
                    "dataset": plot_label,
                    "distribution": dist_id,
                    "width": w,
                    "k": k,
                    "n_db": int(db_vecs.shape[0]),
                    "n_queries": int(q_vecs.shape[0]),
                    "pca_variance_explained": mlx_res["pca_variance_explained"],
                    "screening_survivor_rate": mlx_res["screening_survivor_rate"],
                    "ordered_verify_fraction": mlx_res["ordered_verify_fraction"],
                    "verified_fraction": mlx_res["ordered_verify_fraction"],
                    "pruning_rate": mlx_res["pruning_rate"],
                    "screening_pruning_rate": mlx_res["screening_pruning_rate"],
                    "exact_recall": mlx_res["exact_recall"],
                    "screen_ms": mlx_res["screen_ms"],
                    "verify_ms": mlx_res["verify_ms"],
                    "total_ms": mlx_res["total_ms"],
                    "ms_per_query": mlx_res["ms_per_query"],
                    "numpy_screen_ms": np_res["screen_ms"] if np_res is not None else None,
                    "numpy_verify_ms": np_res["verify_ms"] if np_res is not None else None,
                    "numpy_total_ms": np_res["total_ms"] if np_res is not None else None,
                    "numpy_ms_per_query": np_res["ms_per_query"] if np_res is not None else None,
                    "exact_flat_mlx_total_ms": flat_res["total_ms"],
                    "exact_flat_mlx_ms_per_query": flat_res["ms_per_query"],
                    "exact_flat_mlx_recall": flat_res["exact_recall"],
                    "speedup_mlx_vs_numpy": (
                        np_res["total_ms"] / mlx_res["total_ms"]
                        if np_res is not None and mlx_res["total_ms"] > 0.0
                        else None
                    ),
                    "speedup_mlx_vs_exact_flat": (
                        flat_res["total_ms"] / mlx_res["total_ms"]
                        if mlx_res["total_ms"] > 0.0
                        else 0.0
                    ),
                }
                rows_by_k[k].append(record)
                sweep_records.append(record)
                np_msg = (
                    f"NumPy={np_res['total_ms']:6.2f}ms"
                    if np_res is not None
                    else "NumPy=skipped"
                )
                print(
                    f"  k={k:<2d} m={w:<3d} | PCA={mlx_res['pca_variance_explained']:.4f} "
                    f"surv={mlx_res['screening_survivor_rate']*100:5.2f}% "
                    f"ver={mlx_res['ordered_verify_fraction']*100:5.2f}% "
                    f"prune={mlx_res['pruning_rate']*100:5.2f}% "
                    f"recall={mlx_res['exact_recall']:.4f} | "
                    f"MLX={mlx_res['total_ms']:6.2f}ms (scr={mlx_res['screen_ms']:.2f}, "
                    f"ver={mlx_res['verify_ms']:.2f}) vs "
                    f"{np_msg} vs "
                    f"FlatMLX={flat_res['total_ms']:6.2f}ms"
                )

        pruning_by_width_k10[plot_label] = rows_by_k[10]
        pruning_by_width_k50[plot_label] = rows_by_k[50]

    # Part B: MLX vs. NumPy vs. ExactFlat MLX FP32 scaling across corpus prefixes N
    scaling_ns = _choose_scaling_sizes(n_db)
    mlx_latency_rows: list[dict[str, Any]] = []
    latency_details: list[dict[str, Any]] = []
    print(f"\n[exp4] --- Corpus Size Scaling (width={canon_w}, k=10, nq={nq_eff}) ---")
    for n_sub in scaling_ns:
        sub_db = sig_db[:n_sub]
        sub_gt = _ExactCosineGroundTruth(sub_db, sig_queries)
        scaling_repeats = max(3, repeats)
        mlx_sub = _benchmark_zarc(
            db_vecs=sub_db,
            queries=sig_queries,
            width=canon_w,
            k=10,
            backend="mlx",
            seed=seed,
            repeats=scaling_repeats,
            gt=sub_gt,
        )
        np_sub = _benchmark_zarc(
            db_vecs=sub_db,
            queries=sig_queries,
            width=canon_w,
            k=10,
            backend="numpy",
            seed=seed,
            repeats=scaling_repeats,
            gt=sub_gt,
        )
        flat_sub = _benchmark_exact_flat_mlx(
            db_vecs=sub_db,
            queries=sig_queries,
            k=10,
            repeats=scaling_repeats,
            gt=sub_gt,
        )

        # Keep exact keys expected by plot_results.py (ms per 100 queries, log scale).
        mlx_latency_rows.append(
            {
                "n": int(n_sub),
                "zarc_mlx": mlx_sub["ms_per_100q"],
                "zarc_numpy": np_sub["ms_per_100q"],
                "exact_flat_mlx": flat_sub["ms_per_100q"],
            }
        )
        latency_details.append(
            {
                "n": int(n_sub),
                "width": int(canon_w),
                "k": 10,
                "n_queries": nq_eff,
                "zarc_mlx": {
                    "screen_ms": mlx_sub["screen_ms"],
                    "verify_ms": mlx_sub["verify_ms"],
                    "total_ms": mlx_sub["total_ms"],
                    "ms_per_query": mlx_sub["ms_per_query"],
                    "ms_per_100q": mlx_sub["ms_per_100q"],
                    "pruning_rate": mlx_sub["pruning_rate"],
                    "exact_recall": mlx_sub["exact_recall"],
                },
                "zarc_numpy": {
                    "screen_ms": np_sub["screen_ms"],
                    "verify_ms": np_sub["verify_ms"],
                    "total_ms": np_sub["total_ms"],
                    "ms_per_query": np_sub["ms_per_query"],
                    "ms_per_100q": np_sub["ms_per_100q"],
                    "exact_recall": np_sub["exact_recall"],
                },
                "exact_flat_mlx": {
                    "total_ms": flat_sub["total_ms"],
                    "ms_per_query": flat_sub["ms_per_query"],
                    "ms_per_100q": flat_sub["ms_per_100q"],
                    "exact_recall": flat_sub["exact_recall"],
                },
                "speedup_zarc_mlx_vs_numpy": (
                    np_sub["total_ms"] / mlx_sub["total_ms"]
                    if mlx_sub["total_ms"] > 0.0
                    else 0.0
                ),
                "speedup_zarc_mlx_vs_exact_flat": (
                    flat_sub["total_ms"] / mlx_sub["total_ms"]
                    if mlx_sub["total_ms"] > 0.0
                    else 0.0
                ),
            }
        )
        print(
            f"  N={n_sub:<6d} | Zarc-MLX={mlx_sub['ms_per_100q']:6.2f} ms/100q "
            f"| Zarc-NumPy={np_sub['ms_per_100q']:7.2f} ms/100q "
            f"| ExactFlat-MLX={flat_sub['ms_per_100q']:6.2f} ms/100q"
        )

    # Bonus: Signature-Size Sharding Diagnostic
    sharding_diag: dict[str, Any]
    if sig_len_db is not None:
        print(f"\n[exp4] --- Signature-Size Sharding Diagnostic (width={canon_w}, k=10) ---")
        sharding_diag = _run_sharding_diagnostic(
            sig_vecs=sig_db,
            sig_len_chars=sig_len_db,
            external_queries=sig_queries if query_source.startswith("npz:") else None,
            width=canon_w,
            k=10,
            nq=nq_eff,
            repeats=repeats,
            seed=seed,
        )
        for sh in sharding_diag["shards"]:
            if sh.get("status") == "ok":
                print(
                    f"  Shard {sh['shard']} ({sh['label']}): count={sh['count']} "
                    f"({sh['fraction_of_corpus']*100:.1f}%), avg_len={sh['avg_sig_len_chars']:.1f}, "
                    f"prune={sh['pruning_rate']*100:.2f}%, surv={sh['screening_survivor_rate']*100:.2f}%, "
                    f"recall={sh['exact_recall']:.4f}"
                )
            else:
                print(f"  Shard {sh['shard']} ({sh['label']}): count={sh['count']} ({sh['status']})")
    else:
        print("\n[exp4] `sig_len_chars` not present in corpus archive; skipping sharding diagnostic.")
        sharding_diag = {
            "status": "skipped_missing_sig_len_chars",
            "shards": [],
        }

    payload: dict[str, Any] = {
        "metadata": {
            "experiment": "exp4_pruning_geometry",
            "corpus_path": str(corpus_path),
            "signature_only_key": sig_key,
            "signature_plus_doc_key": doc_key if doc_db is not None else None,
            "doc_subset_indices_key": doc_sub_idx_key if doc_subset_indices is not None else None,
            "doc_subset_size": int(doc_db.shape[0]) if doc_db is not None else None,
            "sig_len_chars_key": len_key if sig_len_db is not None else None,
            "has_signature_plus_doc": doc_db is not None,
            "has_sig_len_chars": sig_len_db is not None,
            "query_source": query_source,
            "n_total_loaded": int(n_total),
            "n_db": n_db,
            "n_queries": nq_eff,
            "dim": int(dim),
            "widths": widths,
            "k_values": list(K_VALUES),
            "canonical_width": int(canon_w),
            "repeats": int(repeats),
            "seed": int(seed),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        # Primary keys consumed directly by scripts/plot_results.py::plot_fig4_pruning_geometry
        "pruning_by_width": pruning_by_width_k10,
        "mlx_latency": mlx_latency_rows,
        # Full sweep, k=50 curves, latency breakdown, and size-sharding diagnostic
        "pruning_by_width_k50": pruning_by_width_k50,
        "manifold_pruning_sweep": sweep_records,
        "exact_flat_mlx": [
            {"distribution": dist_id, **res}
            for (dist_id, _k), res in exact_flat_cache.items()
        ],
        "latency_comparison": latency_details,
        "size_sharded_diagnostic": sharding_diag,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[exp4] Wrote results to {output_path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Experiment 4: Certified Exclusion pruning geometry & Apple Silicon MLX "
            "performance benchmark on Lean 4 embeddings."
        )
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help=f"Input Lean 4 embeddings .npz archive (default: {DEFAULT_CORPUS_PATH})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--nq",
        type=int,
        default=DEFAULT_NQ,
        help=f"Number of benchmark queries (default: {DEFAULT_NQ})",
    )
    parser.add_argument(
        "--canonical-width",
        type=int,
        default=DEFAULT_CANONICAL_WIDTH,
        help=(
            "Projection width m for corpus-size latency scaling & sharding diagnostic "
            f"(default: {DEFAULT_CANONICAL_WIDTH})"
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Number of timed repeats per configuration (default: {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    args = parser.parse_args()

    run_experiment(
        corpus_path=args.corpus,
        output_path=args.out,
        nq=args.nq,
        canonical_width=args.canonical_width,
        repeats=args.repeats,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
