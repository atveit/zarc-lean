"""Comprehensive pytest suite for zarc_lean.certex_backend (ZarcIndex)."""

from __future__ import annotations

import platform

import numpy as np
import pytest

from zarc_lean import SearchStats, ZarcIndex, kDeletedLo, verify_exact
from zarc_lean.certex_backend import _exact_scores_f64, _round_up_fp16


def _make_clustered(
    n: int,
    dim: int,
    n_clusters: int = 24,
    noise: float = 0.04,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = rng.integers(0, n_clusters, size=n)
    xb = centers[assign] + noise * rng.standard_normal((n, dim)).astype(np.float32)
    return xb, centers


def _available_backends() -> list[str]:
    backends = ["numpy"]
    try:
        import mlx.core  # noqa: F401

        if platform.system() == "Darwin" and platform.machine() == "arm64":
            backends.insert(0, "mlx")
    except Exception:
        pass
    return backends


BACKENDS = _available_backends()


def test_backend_auto_and_errors() -> None:
    idx_auto = ZarcIndex(dim=64, metric="cosine", backend="auto")
    if "mlx" in BACKENDS:
        assert idx_auto.backend == "mlx"
    else:
        assert idx_auto.backend in {"cuda_libcertex", "numpy"}

    with pytest.raises(ValueError, match="metric"):
        ZarcIndex(dim=64, metric="manhattan")
    with pytest.raises(ValueError, match="backend"):
        ZarcIndex(dim=64, backend="unknown")
    with pytest.raises(ValueError, match="dim"):
        ZarcIndex(dim=0)

    try:
        import certex  # noqa: F401
    except ImportError:
        try:
            import libcertex  # noqa: F401
        except ImportError:
            with pytest.raises(ImportError, match="libcertex"):
                ZarcIndex(dim=64, backend="cuda_libcertex")


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dist_kind", ["random", "clustered"])
def test_exact_recall_random_and_clustered(
    metric: str, backend: str, dist_kind: str
) -> None:
    dim = 192
    n = 2000
    nq = 30
    k = 10
    rng = np.random.default_rng(123)

    if dist_kind == "clustered":
        xb, centers = _make_clustered(n, dim, n_clusters=24, noise=0.03, seed=11)
        xq = centers[rng.integers(0, len(centers), size=nq)] + 0.03 * rng.standard_normal(
            (nq, dim)
        ).astype(np.float32)
    else:
        xb = rng.standard_normal((n, dim)).astype(np.float32)
        xq = rng.standard_normal((nq, dim)).astype(np.float32)

    idx = ZarcIndex(dim=dim, metric=metric, backend=backend, seed=0)
    ids = idx.add(xb)
    assert np.array_equal(ids, np.arange(n, dtype=np.int64))

    scores, indices, stats = idx.search(xq, k=k, return_stats=True)
    assert isinstance(stats, SearchStats)
    assert scores.shape == (nq, k)
    assert indices.shape == (nq, k)
    assert indices.dtype == np.int64
    assert idx.verify(xb, xq, indices, k=k) == 1.0

    # Verify return_stats=False matches
    scores2, indices2 = idx.search(xq, k=k, return_stats=False)
    assert np.array_equal(indices, indices2)
    assert np.allclose(scores, scores2, equal_nan=True)

    # Check sort order
    if metric in {"cosine", "ip"}:
        assert np.all(scores[:, :-1] >= scores[:, 1:] - 1e-6)
    else:
        assert np.all(scores[:, :-1] <= scores[:, 1:] + 1e-6)

    # Check telemetry fields & pruning efficiency on clustered manifold
    assert stats.scanned_partition_fraction == pytest.approx(1.0)
    assert stats.latency_ms >= 0.0
    assert 0.0 <= stats.ordered_verify_fraction <= stats.screening_survivor_rate <= 1.0
    if dist_kind == "clustered":
        assert stats.screening_survivor_rate < 0.5
        assert stats.ordered_verify_fraction < stats.screening_survivor_rate


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_certificate_lower_bound_soundness(metric: str, backend: str) -> None:
    dim = 192
    n = 400
    nq = 20
    rng = np.random.default_rng(2026)

    raw = rng.standard_normal((n, dim))
    scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(n, 1))
    xb = (raw / np.linalg.norm(raw, axis=1, keepdims=True) * scales).astype(np.float32)

    q_raw = rng.standard_normal((nq, dim))
    q_scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(nq, 1))
    xq = (q_raw / np.linalg.norm(q_raw, axis=1, keepdims=True) * q_scales).astype(
        np.float32
    )

    idx = ZarcIndex(dim=dim, metric=metric, backend=backend, width=80, seed=0)
    idx.add(xb)
    assert idx.width == 80
    assert idx.padded_width == 128

    lambdas = idx.compute_lower_bounds(xq)
    assert lambdas.shape == (nq, n)
    for qi in range(nq):
        s_exact, _, _ = _exact_scores_f64(xq[qi], xb, metric)
        assert np.all(lambdas[qi] <= s_exact + 1e-12), (
            f"Lower bound violated for {metric}: max diff = {np.max(lambdas[qi] - s_exact)}"
        )


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("partition_labels", [True, False])
def test_label_and_allowed_labels_filtering(
    metric: str, backend: str, partition_labels: bool
) -> None:
    dim = 128
    n = 3000
    nq = 24
    k = 10
    rng = np.random.default_rng(77)

    xb, centers = _make_clustered(n, dim, n_clusters=16, noise=0.05, seed=31)
    # Use string labels resembling Lean namespaces
    namespaces = [f"Mathlib.Mod{i}" for i in range(10)]
    labels = [namespaces[i] for i in rng.integers(0, 10, size=n)]
    # Force one sparse namespace (< k)
    labels[3] = "Mathlib.Sparse"
    labels[19] = "Mathlib.Sparse"
    labels[41] = "Mathlib.Sparse"

    xq = centers[rng.integers(0, len(centers), size=nq)] + 0.05 * rng.standard_normal(
        (nq, dim)
    ).astype(np.float32)

    idx = ZarcIndex(
        dim=dim,
        metric=metric,
        backend=backend,
        partition_labels=partition_labels,
        seed=0,
    )
    idx.add(xb, labels=labels)

    # 1. Single scalar label
    _, idx_scalar, st_scalar = idx.search(
        xq, k=k, label="Mathlib.Mod2", return_stats=True
    )
    assert idx.verify(xb, xq, idx_scalar, k=k, label="Mathlib.Mod2") == 1.0
    if partition_labels:
        assert st_scalar.scanned_partition_fraction < 0.20

    # 2. Per-query label sequence (including sparse & missing)
    q_labels = [namespaces[i] for i in rng.integers(0, 10, size=nq)]
    q_labels[0] = "Mathlib.Sparse"
    q_labels[1] = "Mathlib.NonExistent"
    scores_pq, idx_pq = idx.search(xq, k=k, label=q_labels)
    assert idx.verify(xb, xq, idx_pq, k=k, label=q_labels) == 1.0
    assert set(idx_pq[0, :3].tolist()) == {3, 19, 41}
    assert np.all(idx_pq[0, 3:] == -1)
    assert np.all(idx_pq[1] == -1)
    pad_expected = np.inf if metric == "l2" else -np.inf
    assert np.all(scores_pq[0, 3:] == pad_expected)
    assert np.all(scores_pq[1] == pad_expected)

    # 3. Shared allowed_labels (imported Lean modules)
    imported = {"Mathlib.Mod0", "Mathlib.Mod4", "Mathlib.Mod7"}
    _, idx_allow, st_allow = idx.search(
        xq, k=k, allowed_labels=imported, return_stats=True
    )
    assert idx.verify(xb, xq, idx_allow, k=k, allowed_labels=imported) == 1.0
    if partition_labels:
        assert 0.15 < st_allow.scanned_partition_fraction < 0.45

    # 4. Per-query allowed_labels (few unique sets + >32 unique sets)
    per_q_allowed = [
        {namespaces[j] for j in rng.choice(10, size=3, replace=False)}
        for _ in range(nq)
    ]
    per_q_allowed[0] = set()  # empty allowed set
    _, idx_pqa = idx.search(xq, k=k, allowed_labels=per_q_allowed)
    assert idx.verify(xb, xq, idx_pqa, k=k, allowed_labels=per_q_allowed) == 1.0
    assert np.all(idx_pqa[0] == -1)

    # Exercise >32 unique per-query allowed sets (union-partition path)
    nq_many = 40
    xq_many = centers[rng.integers(0, len(centers), size=nq_many)]
    per_q_many = [
        [namespaces[i % 10], namespaces[(i + 1) % 10], f"Extra{i}"]
        for i in range(nq_many)
    ]
    _, idx_many = idx.search(xq_many, k=k, allowed_labels=per_q_many)
    assert idx.verify(xb, xq_many, idx_many, k=k, allowed_labels=per_q_many) == 1.0

    # 5. Combined label + allowed_labels (match & conflict)
    _, idx_comb_ok = idx.search(
        xq, k=k, label="Mathlib.Mod4", allowed_labels=imported
    )
    assert (
        idx.verify(xb, xq, idx_comb_ok, k=k, label="Mathlib.Mod4", allowed_labels=imported)
        == 1.0
    )
    _, idx_comb_empty = idx.search(
        xq, k=k, label="Mathlib.Mod1", allowed_labels=imported
    )
    assert np.all(idx_comb_empty == -1)
    assert (
        idx.verify(
            xb, xq, idx_comb_empty, k=k, label="Mathlib.Mod1", allowed_labels=imported
        )
        == 1.0
    )


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_tombstone_deletes_and_incremental_inserts(metric: str, backend: str) -> None:
    dim = 128
    k = 10
    nq = 24
    rng = np.random.default_rng(909)

    xb1 = rng.standard_normal((800, dim)).astype(np.float32)
    lbl1 = rng.integers(0, 6, size=800, dtype=np.int64)
    xq = rng.standard_normal((nq, dim)).astype(np.float32)

    idx = ZarcIndex(dim=dim, metric=metric, backend=backend, seed=0)
    ids1 = idx.add(xb1, labels=lbl1)
    assert np.array_equal(ids1, np.arange(800, dtype=np.int64))

    all_xb = xb1.copy()
    all_lbl = lbl1.copy()
    removed_mask = np.zeros(800, dtype=bool)

    _, ret1 = idx.search(xq, k=k)
    assert idx.verify(all_xb, xq, ret1, k=k, removed_mask=removed_mask) == 1.0

    # Round 1 delete: remove ALL current top-1s + random 200 vectors
    top1_r1 = np.unique(ret1[:, 0])
    extra_del = rng.choice(800, size=200, replace=False)
    del_r1 = np.unique(np.concatenate([top1_r1, extra_del]))
    idx.remove(del_r1)
    removed_mask[del_r1] = True

    assert idx.n_total == 800
    assert idx.n_live == 800 - len(del_r1)
    assert np.all(idx.removed[del_r1])
    assert idx.screening_rows is not None
    L = idx.width + 1
    assert np.all(idx.screening_rows[del_r1, L + 3] == kDeletedLo)
    assert kDeletedLo == np.float16(-60000.0)

    # Querying with deleted vectors themselves must never return deleted IDs
    q_del = np.vstack([xb1[del_r1[:6]], xq])
    _, ret_after_del = idx.search(q_del, k=k)
    assert set(del_r1.tolist()).isdisjoint(ret_after_del.ravel().tolist())
    assert idx.verify(all_xb, q_del, ret_after_del, k=k, removed_mask=removed_mask) == 1.0

    # Round 2 insert: 15x larger norms triggering alpha rescaling (tombstones must survive!)
    xb2 = 15.0 * rng.standard_normal((300, dim)).astype(np.float32)
    lbl2 = rng.integers(0, 6, size=300, dtype=np.int64)
    ids2 = idx.add(xb2, labels=lbl2)
    assert np.array_equal(ids2, np.arange(800, 1100, dtype=np.int64))

    all_xb = np.concatenate([all_xb, xb2], axis=0)
    all_lbl = np.concatenate([all_lbl, lbl2], axis=0)
    removed_mask = np.concatenate([removed_mask, np.zeros(300, dtype=bool)])

    assert np.all(idx.screening_rows[del_r1, L + 3] == kDeletedLo)

    _, ret2 = idx.search(xq, k=k)
    assert idx.verify(all_xb, xq, ret2, k=k, removed_mask=removed_mask) == 1.0

    # Filtered search after delete + insert + >12.5% partition growth + rebuild_projection
    q_labels = rng.integers(0, 6, size=nq, dtype=np.int64)
    _, ret2_filt = idx.search(xq, k=k, label=q_labels)
    assert (
        idx.verify(all_xb, xq, ret2_filt, k=k, label=q_labels, removed_mask=removed_mask)
        == 1.0
    )

    idx.rebuild_projection()
    assert np.all(idx.screening_rows[del_r1, L + 3] == kDeletedLo)
    _, ret_rebuilt = idx.search(xq, k=k, allowed_labels=[1, 3, 5])
    assert (
        idx.verify(
            all_xb, xq, ret_rebuilt, k=k, allowed_labels=[1, 3, 5], removed_mask=removed_mask
        )
        == 1.0
    )


def test_custom_ids_and_1d_query() -> None:
    rng = np.random.default_rng(44)
    dim = 64
    xb1 = rng.standard_normal((50, dim)).astype(np.float32)
    ids1 = np.arange(100, 150, dtype=np.int64) * 2  # 200, 202, ..., 298
    lbl1 = rng.integers(0, 3, size=50, dtype=np.int64)

    idx = ZarcIndex(dim=dim, metric="cosine", backend=BACKENDS[0])
    ret_ids1 = idx.add(xb1, labels=lbl1, ids=ids1)
    assert np.array_equal(ret_ids1, ids1)

    xb2 = rng.standard_normal((20, dim)).astype(np.float32)
    lbl2 = rng.integers(0, 3, size=20, dtype=np.int64)
    ret_ids2 = idx.add(xb2, labels=lbl2)
    assert np.array_equal(ret_ids2, np.arange(299, 319, dtype=np.int64))

    with pytest.raises(ValueError, match="Duplicate"):
        idx.add(xb2[:2], ids=[200, 999])

    idx.remove([200, 204, 300])
    all_xb = np.vstack([xb1, xb2])
    q1d = rng.standard_normal(dim).astype(np.float32)
    scores, indices = idx.search(q1d, k=5, allowed_labels=[0, 2])
    assert scores.shape == (1, 5)
    assert indices.shape == (1, 5)
    assert idx.verify(all_xb, q1d, indices, k=5, allowed_labels=[0, 2]) == 1.0


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
def test_adversarial_edge_cases(metric: str) -> None:
    rng = np.random.default_rng(515)
    dim = 48

    # Ties, duplicates, zero vectors, tiny 1e-25 vectors, mixed norms 1e-3..1e3
    base = rng.standard_normal(dim).astype(np.float32)
    dups = np.repeat(base[None, :], 20, axis=0)
    zeros = np.zeros((10, dim), dtype=np.float32)
    tiny = rng.standard_normal((15, dim)).astype(np.float32) * 1e-25
    normal = rng.standard_normal((255, dim)).astype(np.float32)
    scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(255, 1)).astype(np.float32)
    xb = np.vstack([dups, zeros, tiny, normal * scales])

    xq = np.vstack(
        [
            base[None, :],
            np.zeros((2, dim), dtype=np.float32),
            rng.standard_normal((3, dim)).astype(np.float32) * 1e6,  # query overflow
            rng.standard_normal((10, dim)).astype(np.float32),
        ]
    )

    idx = ZarcIndex(dim=dim, metric=metric, backend=BACKENDS[0], width=16, anchor_stride=8)
    idx.add(xb)
    _, indices = idx.search(xq, k=10)
    assert idx.verify(xb, xq, indices, k=10) == 1.0


def test_verify_detects_errors_and_up16_soundness() -> None:
    vals = np.array(
        [0.0, 1e-30, 1e-12, 2.0**-25, 2.0**-14, 0.1, 1.0, 63.999, 2047.5],
        dtype=np.float64,
    )
    up = _round_up_fp16(vals)
    assert up.dtype == np.float16
    assert np.all(up.astype(np.float64) >= vals)

    rng = np.random.default_rng(99)
    xb = rng.standard_normal((60, 16)).astype(np.float64)
    xq = rng.standard_normal((4, 16)).astype(np.float64)
    idx = ZarcIndex(dim=16, metric="l2", backend="numpy")
    idx.add(xb)
    _, good = idx.search(xq, k=5)
    assert idx.verify(xb, xq, good, k=5) == 1.0

    bad_dup = good.copy()
    bad_dup[0, 1] = bad_dup[0, 0]
    assert idx.verify(xb, xq, bad_dup, k=5) < 1.0

    rem = np.zeros(60, dtype=bool)
    rem[good[0, 0]] = True
    assert idx.verify(xb, xq, good, k=5, removed_mask=rem) < 1.0
    assert verify_exact(xb, xq, good, k=5, metric="l2", removed_mask=rem) < 1.0


def test_empty_index_single_remove_and_shared_allowed_labels_len_eq_nq() -> None:
    idx = ZarcIndex(dim=16, metric="cosine", backend=BACKENDS[0])
    q_empty = np.ones((3, 16), dtype=np.float32)
    s0, i0, st0 = idx.search(q_empty, k=4, return_stats=True)
    assert np.all(i0 == -1)
    assert np.all(s0 == -np.inf)
    assert st0.scanned_partition_fraction == 0.0

    rng = np.random.default_rng(7)
    xb = rng.standard_normal((60, 16)).astype(np.float32)
    lbls = [f"M{i % 5}" for i in range(60)]
    idx.add(xb, labels=lbls)
    idx.remove(0)  # single int remove
    assert idx.n_live == 59

    # Shared list of 3 scalar labels when nq == 3 must be treated as shared allowed_labels
    allowed = ["M0", "M1", "M2"]
    _, i1 = idx.search(q_empty, k=5, allowed_labels=allowed)
    assert idx.verify(xb, q_empty, i1, k=5, allowed_labels=allowed) == 1.0

