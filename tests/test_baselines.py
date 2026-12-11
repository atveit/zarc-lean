"""Unit tests for zarc_lean.baselines."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

try:
    from zarc_lean import baselines as _baselines
except ModuleNotFoundError:
    _baselines_path = Path(__file__).resolve().parents[1] / "src" / "zarc_lean" / "baselines.py"
    _spec = importlib.util.spec_from_file_location("zarc_lean_baselines", _baselines_path)
    assert _spec is not None and _spec.loader is not None
    _baselines = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_baselines)

ExactFloat64Oracle = _baselines.ExactFloat64Oracle
HNSWFilteredIndex = _baselines.HNSWFilteredIndex
duplicate_pair_recall = _baselines.duplicate_pair_recall
find_approx_duplicate_pairs = _baselines.find_approx_duplicate_pairs
find_exact_duplicate_pairs = _baselines.find_exact_duplicate_pairs
latency_summary = _baselines.latency_summary
measure_search_latency = _baselines.measure_search_latency
rank_band_recall = _baselines.rank_band_recall
recall_at_k = _baselines.recall_at_k


def _unit_vecs(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    vecs = rng.normal(size=(n, dim))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def test_exact_oracle_spaces_and_zero_vector() -> None:
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    cos_oracle = ExactFloat64Oracle("cosine").build(vecs)
    ids, dists = cos_oracle.search(q, k=4)
    assert ids.shape == (1, 4)
    assert ids[0].tolist() == [0, 1, 2, 3]
    assert np.allclose(dists[0], [0.0, 0.2, 1.0, 1.0])

    ip_vecs = np.array([[2.0, 0.0], [0.5, 0.0], [-1.0, 0.0]], dtype=np.float64)
    ip_oracle = ExactFloat64Oracle("ip").build(ip_vecs)
    ip_ids, ip_dists = ip_oracle.search(np.array([[1.0, 0.0]]), k=3)
    assert ip_ids[0].tolist() == [0, 1, 2]
    assert np.allclose(ip_dists[0], [-1.0, 0.5, 2.0])

    l2_oracle = ExactFloat64Oracle("l2").build(ip_vecs)
    l2_ids, l2_dists = l2_oracle.search(np.array([[0.6, 0.0]]), k=3)
    assert l2_ids[0].tolist() == [1, 0, 2]
    assert np.allclose(l2_dists[0], [0.01, 1.96, 2.56])


def test_exact_oracle_filtering_and_tombstones() -> None:
    rng = np.random.default_rng(7)
    vecs = _unit_vecs(rng, 20, 8)
    labels = np.arange(20) % 4

    oracle = ExactFloat64Oracle("cosine").build(vecs, labels=labels)
    q = vecs[0:2]

    ids_single, _ = oracle.search_filtered(q, k=3, allowed_labels=0)
    assert ids_single.shape == (2, 3)
    for row in ids_single:
        assert all(labels[idx] == 0 for idx in row)

    ids_per_q, _ = oracle.search_filtered(q, k=6, allowed_labels=[{1}, {2, 3}])
    assert all(labels[idx] == 1 for idx in ids_per_q[0] if idx >= 0)
    assert ids_per_q[0, 5] == -1  # Only 5 items have label 1.
    assert all(labels[idx] in {2, 3} for idx in ids_per_q[1])

    # Tombstone via removed_mask override and mark_deleted.
    mask = np.zeros(20, dtype=bool)
    mask[0] = True
    ids_masked, _ = oracle.search(vecs[0:1], k=2, removed_mask=mask)
    assert 0 not in ids_masked[0]

    oracle.mark_deleted([0, 4])
    assert oracle.tombstone_count == 2
    assert oracle.active_count == 18
    ids_after_del, _ = oracle.search_filtered(vecs[0:1], k=5, allowed_labels=0)
    assert set(ids_after_del[0].tolist()) == {8, 12, 16, -1}

    # Re-add / update un-deletes ID 0 and appends new ID 20.
    oracle.add_items(np.vstack([vecs[0], vecs[1]]), ids=[0, 20], labels=[0, 0])
    assert oracle.total_count == 21
    assert oracle.tombstone_count == 1  # Only ID 4 remains deleted.


def test_exact_oracle_exact_ranks() -> None:
    vecs = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.43588989],
            [0.7, 0.71414284],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    labels = np.array([1, 0, 1, 1])
    oracle = ExactFloat64Oracle("cosine").build(vecs, labels=labels)
    ranks = oracle.exact_ranks(
        queries=np.array([[1.0, 0.0]]),
        target_ids=[[2, 3, 1]],
        allowed_labels=1,
    )
    # Within label=1, order is [0 (rank 1), 2 (rank 2), 3 (rank 3)]; ID 1 is filtered out.
    assert ranks == [{2: 2, 3: 3}]


def test_hnsw_filtered_search_modes_and_padding() -> None:
    rng = np.random.default_rng(42)
    n, dim = 200, 16
    vecs = _unit_vecs(rng, n, dim).astype(np.float32)
    labels = np.arange(n) % 10

    oracle = ExactFloat64Oracle("cosine").build(vecs, labels=labels)
    hnsw = HNSWFilteredIndex("cosine", random_seed=42, num_threads=1).build(
        vecs, labels=labels, M=16, ef_construction=200, space="cosine"
    )

    queries = vecs[:10]
    true_unfiltered, _ = oracle.search(queries, k=10)
    pred_unfiltered, _ = hnsw.search(queries, k=10, ef_search=64)
    assert recall_at_k(pred_unfiltered, true_unfiltered, k=10) >= 0.95

    # Both filter_callback and post_filter should return only allowed labels.
    allowed = {2, 5}
    true_filt, _ = oracle.search_filtered(queries, k=5, allowed_labels=allowed)
    pred_cb, _ = hnsw.search_filtered(
        queries, k=5, allowed_labels=allowed, ef_search=64, mode="filter_callback"
    )
    pred_post, _ = hnsw.search_filtered(
        queries,
        k=5,
        allowed_labels=allowed,
        ef_search=64,
        mode="post_filter",
        oversample=10,
    )
    for row in pred_cb:
        assert all(labels[idx] in allowed for idx in row if idx >= 0)
    for row in pred_post:
        assert all(labels[idx] in allowed for idx in row if idx >= 0)
    assert recall_at_k(pred_cb, true_filt, k=5) >= 0.90

    # Per-query label filter with fewer matching items than k -> -1 padding, no crash.
    sparse_labels = np.zeros(n, dtype=np.int64)
    sparse_labels[:3] = 7
    hnsw_sparse = HNSWFilteredIndex("l2", random_seed=1, num_threads=1).build(
        vecs, labels=sparse_labels, M=16, ef_construction=100, space="l2"
    )
    pred_sparse, dists_sparse = hnsw_sparse.search_filtered(
        queries[:2], k=5, allowed_labels=[{7}, {99}], ef_search=32, mode="filter_callback"
    )
    assert pred_sparse.shape == (2, 5)
    assert set(pred_sparse[0, :3].tolist()).issubset({0, 1, 2})
    assert pred_sparse[0, 3:].tolist() == [-1, -1]
    assert np.all(np.isinf(dists_sparse[0, 3:]))
    assert pred_sparse[1].tolist() == [-1, -1, -1, -1, -1]


def test_hnsw_hoisting_churn_and_resize() -> None:
    rng = np.random.default_rng(123)
    n, dim = 150, 16
    vecs = _unit_vecs(rng, n, dim).astype(np.float32)
    labels = np.arange(n) % 3

    oracle = ExactFloat64Oracle("cosine").build(vecs, labels=labels)
    hnsw = HNSWFilteredIndex("cosine", random_seed=123, num_threads=1).build(
        vecs, labels=labels, M=16, ef_construction=200, allow_replace_deleted=False
    )

    # Delete 60 items (idempotent repeat delete included) and add 40 new items (triggers resize).
    to_delete = list(range(0, 60))
    hnsw.mark_deleted(to_delete)
    hnsw.mark_deleted(0)  # Idempotent.
    oracle.mark_deleted(to_delete)

    new_vecs = _unit_vecs(rng, 40, dim).astype(np.float32)
    new_ids = np.arange(n, n + 40)
    new_labels = new_ids % 3
    hnsw.add_items(new_vecs, ids=new_ids, labels=new_labels)
    oracle.add_items(new_vecs, ids=new_ids, labels=new_labels)

    assert hnsw.tombstone_count == 60
    assert hnsw.active_count == 130
    assert hnsw.total_count == 190
    assert math.isclose(hnsw.tombstone_ratio, 60 / 190)

    queries = _unit_vecs(rng, 20, dim).astype(np.float32)
    true_ids, _ = oracle.search(queries, k=10)
    pred_ids, _ = hnsw.search(queries, k=10, ef_search=64)
    assert np.all(pred_ids >= 0)
    # Deleted IDs must never appear in results.
    assert not (set(pred_ids.ravel().tolist()) & set(to_delete))
    assert recall_at_k(pred_ids, true_ids, k=10) >= 0.85


def test_metrics_recall_rank_bands_and_latency() -> None:
    pred = np.array([[10, 20, 30, -1], [40, 50, 60, 70]])
    true_rect = np.array([[10, 99, 30, 88], [40, 50, 11, 12]])
    assert math.isclose(recall_at_k(pred, true_rect, k=2), (0.5 + 1.0) / 2)
    assert math.isclose(recall_at_k(pred, true_rect, k=4), (0.5 + 0.5) / 2)

    # Ragged true premises per query.
    ragged_true = [[10, 30, 999], [40]]
    assert math.isclose(recall_at_k(pred, ragged_true, k=3), (2 / 3 + 1.0) / 2)

    # Rank-band recall: both dict and list-of-pairs inputs.
    true_ranks_dict = [{10: 2, 999: 15, 30: 35}, {40: 1, 888: 20}]
    band_scores = rank_band_recall(pred, true_ranks_dict)
    assert math.isclose(band_scores[(1, 10)], 1.0)
    assert math.isclose(band_scores[(11, 25)], 0.0)
    assert math.isclose(band_scores[(26, 50)], 1.0)

    true_ranks_pairs = [[(10, 2), (999, 15)], [(40, 1)]]
    band_scores_2 = rank_band_recall(
        pred, true_ranks_pairs, bands=((1, 10), (11, 25), (26, 50))
    )
    assert math.isclose(band_scores_2[(1, 10)], 1.0)
    assert math.isclose(band_scores_2[(11, 25)], 0.0)
    assert math.isnan(band_scores_2[(26, 50)])

    summary = latency_summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(summary["mean"], 3.0)
    assert math.isclose(summary["p50"], 3.0)
    assert summary["p95"] >= summary["p50"]
    assert summary["p99"] >= summary["p95"]

    with pytest.raises(ValueError):
        latency_summary([])


def test_cross_paper_duplicate_harness_and_latency_timer() -> None:
    # Construct two cross-paper near-duplicate pairs and one same-paper duplicate pair.
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],      # id 0, paper 100
            [0.99, 0.14, 0.0, 0.0],    # id 1, paper 200 -> cross-paper dup with 0 (~0.990)
            [0.98, 0.19, 0.0, 0.0],    # id 2, paper 100 -> same-paper with 0 (ignored!), cross-paper with 1
            [0.0, 1.0, 0.0, 0.0],      # id 3, paper 100
            [0.0, 0.995, 0.10, 0.0],   # id 4, paper 300 -> cross-paper dup with 3
            [0.0, 0.0, 1.0, 0.0],      # id 5, paper 400 -> isolated
        ],
        dtype=np.float32,
    )
    paper_ids = np.array([100, 200, 100, 100, 300, 400])

    exact_pairs = find_exact_duplicate_pairs(vecs, paper_ids, threshold=0.95)
    assert exact_pairs == {(0, 1), (1, 2), (3, 4)}

    hnsw = HNSWFilteredIndex("cosine", random_seed=7, num_threads=1).build(
        vecs, M=16, ef_construction=100
    )
    approx_pairs = find_approx_duplicate_pairs(
        hnsw, vecs, paper_ids, threshold=0.95, k=5, ef_search=32
    )
    assert approx_pairs == exact_pairs
    assert math.isclose(duplicate_pair_recall(exact_pairs, approx_pairs), 1.0)
    assert math.isclose(duplicate_pair_recall([(0, 1), (3, 4)], [(1, 0)]), 0.5)

    # Deleting id 0 removes (0, 1) from both exact and approx active pairs.
    hnsw.mark_deleted(0)
    mask = np.array([True, False, False, False, False, False])
    exact_after = find_exact_duplicate_pairs(vecs, paper_ids, threshold=0.95, removed_mask=mask)
    approx_after = find_approx_duplicate_pairs(
        hnsw, vecs, paper_ids, threshold=0.95, k=5, ef_search=32
    )
    assert exact_after == {(1, 2), (3, 4)}
    assert approx_after == exact_after

    results, times_ms = measure_search_latency(
        lambda q: hnsw.search(q, k=3, ef_search=16), vecs[:3], warmup=1, per_query=True
    )
    assert len(results) == 3
    assert len(times_ms) == 3
    assert all(t >= 0.0 for t in times_ms)


def test_ip_custom_ids_and_direct_oracle_init() -> None:
    rng = np.random.default_rng(99)
    vecs = rng.normal(size=(40, 12)).astype(np.float32)
    ids = np.arange(1000, 1040)
    labels = np.array([i % 4 for i in range(40)])
    removed_mask = np.zeros(40, dtype=bool)
    removed_mask[0] = True

    oracle = ExactFloat64Oracle(
        space="ip", vectors=vecs, labels=labels, removed_mask=removed_mask, ids=ids
    )
    hnsw = HNSWFilteredIndex("ip", random_seed=99, num_threads=1).build(
        vecs, labels=labels, ids=ids, M=16, ef_construction=100, space="ip"
    )
    hnsw.mark_deleted(1000)

    q = vecs[1:4]
    true_ids, _ = oracle.search_filtered(q, k=5, allowed_labels={1, 2})
    pred_ids, _ = hnsw.search_filtered(
        q, k=5, allowed_labels={1, 2}, ef_search=64, mode="filter_callback"
    )
    assert 1000 not in true_ids.ravel().tolist()
    assert 1000 not in pred_ids.ravel().tolist()
    assert recall_at_k(pred_ids, true_ids, k=5) >= 0.90


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        ExactFloat64Oracle("euclidean")
    with pytest.raises(ValueError):
        HNSWFilteredIndex("euclidean")

    hnsw = HNSWFilteredIndex("cosine")
    with pytest.raises(RuntimeError):
        hnsw.search(np.ones((1, 4), dtype=np.float32), k=2)

    hnsw.build(np.ones((5, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        hnsw.search_filtered(np.ones((1, 4), dtype=np.float32), mode="invalid_mode")
    with pytest.raises(ValueError):
        hnsw.search(np.ones((1, 3), dtype=np.float32), k=2)
    with pytest.raises(KeyError):
        hnsw.mark_deleted(999)
