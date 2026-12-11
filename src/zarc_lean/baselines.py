"""HNSW baselines, exact float64 oracle, evaluation metrics, and churn/duplicate utilities."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import hnswlib
import numpy as np

_VALID_SPACES = ("cosine", "ip", "l2")
_VALID_FILTER_MODES = ("filter_callback", "post_filter")


def _validate_space(space: str) -> str:
    if space not in _VALID_SPACES:
        raise ValueError(f"Unsupported space {space!r}; expected one of {_VALID_SPACES}.")
    return space


def _as_2d_array(vectors: Any, dtype: np.dtype[Any] | type[np.floating[Any]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=dtype)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D vector array, got shape {arr.shape}.")
    return np.ascontiguousarray(arr)


def _normalize_rows_f64(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return np.where(norms == 0.0, 0.0, vectors / safe_norms)


def _normalize_ids(ids: Any) -> list[int]:
    if isinstance(ids, (int, np.integer)):
        return [int(ids)]
    arr = np.asarray(ids, dtype=np.int64).ravel()
    return [int(x) for x in arr]


def _normalize_allowed_labels(
    allowed_labels: Any,
    num_queries: int,
) -> tuple[bool, list[set[int] | None]]:
    """Normalize allowed_labels into (is_global, per_query_label_sets)."""
    if allowed_labels is None:
        return True, [None] * num_queries

    if isinstance(allowed_labels, (int, np.integer)):
        label_set = {int(allowed_labels)}
        return True, [label_set] * num_queries

    if isinstance(allowed_labels, (set, frozenset)):
        label_set = {int(x) for x in allowed_labels}
        return True, [label_set] * num_queries

    if isinstance(allowed_labels, np.ndarray):
        if allowed_labels.ndim == 0:
            label_set = {int(allowed_labels.item())}
            return True, [label_set] * num_queries
        if allowed_labels.ndim == 1:
            label_set = {int(x) for x in allowed_labels.tolist()}
            return True, [label_set] * num_queries
        if allowed_labels.ndim == 2:
            if allowed_labels.shape[0] != num_queries:
                raise ValueError(
                    f"Per-query allowed_labels has {allowed_labels.shape[0]} rows, "
                    f"expected {num_queries}."
                )
            return False, [{int(x) for x in row.tolist()} for row in allowed_labels]
        raise ValueError(f"Unsupported allowed_labels ndarray shape: {allowed_labels.shape}.")

    seq = list(allowed_labels)
    if not seq:
        return True, [set()] * num_queries

    # Sequence of scalars -> global label filter; sequence of collections/None -> per-query.
    first = seq[0]
    if isinstance(first, (int, np.integer)):
        label_set = {int(x) for x in seq}
        return True, [label_set] * num_queries

    if len(seq) != num_queries:
        raise ValueError(
            f"Per-query allowed_labels length {len(seq)} does not match num_queries {num_queries}."
        )
    per_query: list[set[int] | None] = []
    for item in seq:
        if item is None:
            per_query.append(None)
        elif isinstance(item, (int, np.integer)):
            per_query.append({int(item)})
        else:
            per_query.append({int(x) for x in item})
    return False, per_query


def _pad_row(
    ids: np.ndarray,
    dists: np.ndarray,
    k: int,
    dist_dtype: np.dtype[Any] | type[np.floating[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(ids)
    out_ids = np.full(k, -1, dtype=np.int64)
    out_dists = np.full(k, np.inf, dtype=dist_dtype)
    take = min(n, k)
    if take > 0:
        out_ids[:take] = ids[:take]
        out_dists[:take] = dists[:take]
    return out_ids, out_dists


def _canonical_pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class ExactFloat64Oracle:
    """Exhaustive float64 exact top-k oracle with label filtering and tombstone masking."""

    def __init__(
        self,
        space: str = "cosine",
        vectors: Any | None = None,
        labels: Any | None = None,
        removed_mask: Any | None = None,
        ids: Any | None = None,
    ) -> None:
        self.space = _validate_space(space)
        self._vectors = np.empty((0, 0), dtype=np.float64)
        self._norm_vectors = np.empty((0, 0), dtype=np.float64)
        self._labels = np.empty(0, dtype=np.int64)
        self._ids = np.empty(0, dtype=np.int64)
        self._removed_mask = np.empty(0, dtype=bool)
        self._id_to_row: dict[int, int] = {}
        self._next_id = 0
        if vectors is not None:
            self.build(
                vectors=vectors,
                labels=labels,
                space=self.space,
                removed_mask=removed_mask,
                ids=ids,
            )

    def build(
        self,
        vectors: Any,
        labels: Any | None = None,
        space: str | None = None,
        removed_mask: Any | None = None,
        ids: Any | None = None,
    ) -> ExactFloat64Oracle:
        if space is not None:
            self.space = _validate_space(space)

        vecs = _as_2d_array(vectors, np.float64)
        n = vecs.shape[0]
        lbls = (
            np.zeros(n, dtype=np.int64)
            if labels is None
            else np.asarray(labels, dtype=np.int64).ravel()
        )
        if lbls.shape[0] != n:
            raise ValueError(f"labels length {lbls.shape[0]} != vectors length {n}.")

        item_ids = (
            np.arange(n, dtype=np.int64)
            if ids is None
            else np.asarray(ids, dtype=np.int64).ravel()
        )
        if item_ids.shape[0] != n:
            raise ValueError(f"ids length {item_ids.shape[0]} != vectors length {n}.")
        if len(set(item_ids.tolist())) != n:
            raise ValueError("Duplicate item IDs provided to ExactFloat64Oracle.build.")

        if removed_mask is None:
            mask = np.zeros(n, dtype=bool)
        else:
            mask = np.asarray(removed_mask, dtype=bool).ravel()
            if mask.shape[0] != n:
                raise ValueError(f"removed_mask length {mask.shape[0]} != vectors length {n}.")

        self._vectors = vecs
        self._norm_vectors = _normalize_rows_f64(vecs) if self.space == "cosine" else vecs
        self._labels = lbls
        self._ids = item_ids
        self._removed_mask = mask
        self._id_to_row = {int(item_id): row for row, item_id in enumerate(item_ids.tolist())}
        self._next_id = int(item_ids.max()) + 1 if n > 0 else 0
        return self

    def add_items(
        self,
        vectors: Any,
        ids: Any | None = None,
        labels: Any | None = None,
    ) -> None:
        vecs = _as_2d_array(vectors, np.float64)
        n_new, dim = vecs.shape
        if n_new == 0:
            return
        if self._vectors.shape[0] > 0 and dim != self._vectors.shape[1]:
            raise ValueError(f"Vector dim {dim} != index dim {self._vectors.shape[1]}.")

        if ids is None:
            new_ids = np.arange(self._next_id, self._next_id + n_new, dtype=np.int64)
        else:
            new_ids = np.asarray(ids, dtype=np.int64).ravel()
            if new_ids.shape[0] != n_new:
                raise ValueError(f"ids length {new_ids.shape[0]} != vectors length {n_new}.")

        new_labels = (
            np.zeros(n_new, dtype=np.int64)
            if labels is None
            else np.asarray(labels, dtype=np.int64).ravel()
        )
        if new_labels.shape[0] != n_new:
            raise ValueError(f"labels length {new_labels.shape[0]} != vectors length {n_new}.")

        if self._vectors.shape[0] == 0:
            self.build(vecs, labels=new_labels, ids=new_ids)
            return

        # Separate updates to existing IDs vs appends of unseen IDs.
        append_rows: list[int] = []
        for idx, item_id in enumerate(new_ids.tolist()):
            if item_id in self._id_to_row:
                row = self._id_to_row[item_id]
                self._vectors[row] = vecs[idx]
                if self.space == "cosine":
                    self._norm_vectors[row] = _normalize_rows_f64(vecs[idx : idx + 1])[0]
                self._labels[row] = new_labels[idx]
                self._removed_mask[row] = False
            else:
                append_rows.append(idx)

        if append_rows:
            app_vecs = vecs[append_rows]
            app_ids = new_ids[append_rows]
            app_labels = new_labels[append_rows]
            start_row = self._vectors.shape[0]
            self._vectors = np.vstack([self._vectors, app_vecs])
            if self.space == "cosine":
                self._norm_vectors = np.vstack(
                    [self._norm_vectors, _normalize_rows_f64(app_vecs)]
                )
            else:
                self._norm_vectors = self._vectors
            self._labels = np.concatenate([self._labels, app_labels])
            self._ids = np.concatenate([self._ids, app_ids])
            self._removed_mask = np.concatenate(
                [self._removed_mask, np.zeros(len(append_rows), dtype=bool)]
            )
            for offset, item_id in enumerate(app_ids.tolist()):
                self._id_to_row[item_id] = start_row + offset

        self._next_id = max(self._next_id, int(new_ids.max()) + 1)

    def mark_deleted(self, ids: Any) -> None:
        for item_id in _normalize_ids(ids):
            if item_id not in self._id_to_row:
                raise KeyError(f"Unknown item ID {item_id} in ExactFloat64Oracle.mark_deleted.")
            self._removed_mask[self._id_to_row[item_id]] = True

    def set_removed_mask(self, removed_mask: Any) -> None:
        mask = np.asarray(removed_mask, dtype=bool).ravel()
        if mask.shape[0] != self._vectors.shape[0]:
            raise ValueError(
                f"removed_mask length {mask.shape[0]} != corpus size {self._vectors.shape[0]}."
            )
        self._removed_mask = mask.copy()

    @property
    def total_count(self) -> int:
        return int(self._vectors.shape[0])

    @property
    def tombstone_count(self) -> int:
        return int(np.sum(self._removed_mask))

    @property
    def active_count(self) -> int:
        return self.total_count - self.tombstone_count

    @property
    def removed_mask(self) -> np.ndarray:
        return self._removed_mask

    def _compute_distances(self, queries_f64: np.ndarray, cand_rows: np.ndarray) -> np.ndarray:
        q_count = queries_f64.shape[0]
        n_cand = len(cand_rows)
        if self.space == "cosine":
            q_norm = _normalize_rows_f64(queries_f64)
            c_norm = self._norm_vectors[cand_rows]
            sims = q_norm @ c_norm.T
            return np.clip(1.0 - sims, 0.0, 2.0)
        if self.space == "ip":
            return 1.0 - (queries_f64 @ self._vectors[cand_rows].T)

        # Squared L2 in float64 without catastrophic cancellation, chunked to cap memory.
        c_vecs = self._vectors[cand_rows]
        dim = queries_f64.shape[1]
        chunk_q = max(1, 16_000_000 // max(n_cand * max(dim, 1), 1))
        dists = np.empty((q_count, n_cand), dtype=np.float64)
        for start in range(0, q_count, chunk_q):
            end = min(start + chunk_q, q_count)
            diff = queries_f64[start:end, np.newaxis, :] - c_vecs[np.newaxis, :, :]
            dists[start:end] = np.sum(diff * diff, axis=-1)
        return dists

    def _resolve_mask(self, removed_mask: Any | None) -> np.ndarray:
        if removed_mask is None:
            return self._removed_mask
        mask = np.asarray(removed_mask, dtype=bool).ravel()
        if mask.shape[0] != self._vectors.shape[0]:
            raise ValueError(
                f"removed_mask length {mask.shape[0]} != corpus size {self._vectors.shape[0]}."
            )
        return mask

    def search(
        self,
        queries: Any,
        k: int = 10,
        allowed_labels: Any | None = None,
        removed_mask: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}.")
        q_arr = _as_2d_array(queries, np.float64)
        num_q = q_arr.shape[0]
        if num_q == 0 or k == 0 or self._vectors.shape[0] == 0:
            return np.full((num_q, k), -1, dtype=np.int64), np.full(
                (num_q, k), np.inf, dtype=np.float64
            )
        if q_arr.shape[1] != self._vectors.shape[1]:
            raise ValueError(f"Query dim {q_arr.shape[1]} != index dim {self._vectors.shape[1]}.")

        mask = self._resolve_mask(removed_mask)
        active_rows = np.flatnonzero(~mask)
        if len(active_rows) == 0:
            return np.full((num_q, k), -1, dtype=np.int64), np.full(
                (num_q, k), np.inf, dtype=np.float64
            )

        is_global, per_query_labels = _normalize_allowed_labels(allowed_labels, num_q)
        out_ids = np.full((num_q, k), -1, dtype=np.int64)
        out_dists = np.full((num_q, k), np.inf, dtype=np.float64)

        if is_global:
            allowed_set = per_query_labels[0]
            if allowed_set is not None:
                if not allowed_set:
                    return out_ids, out_dists
                label_mask = np.isin(self._labels[active_rows], list(allowed_set))
                cand_rows = active_rows[label_mask]
            else:
                cand_rows = active_rows
            if len(cand_rows) == 0:
                return out_ids, out_dists

            dists = self._compute_distances(q_arr, cand_rows)
            cand_ids = self._ids[cand_rows]
            for qi in range(num_q):
                order = np.lexsort((cand_ids, dists[qi]))
                top = order[:k]
                out_ids[qi], out_dists[qi] = _pad_row(
                    cand_ids[top], dists[qi, top], k, np.float64
                )
            return out_ids, out_dists

        # Per-query label filter: compute all active distances once, then mask per query.
        all_dists = self._compute_distances(q_arr, active_rows)
        active_labels = self._labels[active_rows]
        active_ids = self._ids[active_rows]
        for qi in range(num_q):
            q_allowed = per_query_labels[qi]
            if q_allowed is None:
                sub_mask = np.ones(len(active_rows), dtype=bool)
            elif not q_allowed:
                continue
            else:
                sub_mask = np.isin(active_labels, list(q_allowed))
            if not np.any(sub_mask):
                continue
            sub_ids = active_ids[sub_mask]
            sub_dists = all_dists[qi, sub_mask]
            order = np.lexsort((sub_ids, sub_dists))
            top = order[:k]
            out_ids[qi], out_dists[qi] = _pad_row(sub_ids[top], sub_dists[top], k, np.float64)
        return out_ids, out_dists

    def search_filtered(
        self,
        queries: Any,
        k: int = 10,
        allowed_labels: Any | None = None,
        removed_mask: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.search(
            queries=queries,
            k=k,
            allowed_labels=allowed_labels,
            removed_mask=removed_mask,
        )

    def exact_ranks(
        self,
        queries: Any,
        target_ids: Sequence[Iterable[int]],
        allowed_labels: Any | None = None,
        removed_mask: Any | None = None,
    ) -> list[dict[int, int]]:
        """Return 1-indexed exact ranks for each query's target IDs within the active pool."""
        q_arr = _as_2d_array(queries, np.float64)
        num_q = q_arr.shape[0]
        if len(target_ids) != num_q:
            raise ValueError(
                f"target_ids length {len(target_ids)} does not match num_queries {num_q}."
            )
        if self.active_count == 0 or num_q == 0:
            return [{} for _ in range(num_q)]

        ranked_ids, _ = self.search(
            q_arr,
            k=self._vectors.shape[0],
            allowed_labels=allowed_labels,
            removed_mask=removed_mask,
        )
        results: list[dict[int, int]] = []
        for qi in range(num_q):
            targets = {int(t) for t in target_ids[qi]}
            rank_map: dict[int, int] = {}
            if targets:
                for pos, item_id in enumerate(ranked_ids[qi].tolist()):
                    if item_id < 0:
                        break
                    if item_id in targets:
                        rank_map[item_id] = pos + 1
                        if len(rank_map) == len(targets):
                            break
            results.append(rank_map)
        return results


class HNSWFilteredIndex:
    """Wrapper around hnswlib.Index supporting filter_callback, post_filter, and churn."""

    def __init__(
        self,
        space: str = "cosine",
        random_seed: int = 100,
        num_threads: int = -1,
    ) -> None:
        self.space = _validate_space(space)
        self.random_seed = int(random_seed)
        self.num_threads = int(num_threads)
        self.index: hnswlib.Index | None = None
        self.dim: int = 0
        self.M: int = 16
        self.ef_construction: int = 200
        self.allow_replace_deleted: bool = False
        self._id_to_label: dict[int, int] = {}
        self._active_ids: set[int] = set()
        self._deleted_ids: set[int] = set()
        self._next_id: int = 0

    def build(
        self,
        vectors: Any,
        labels: Any | None = None,
        M: int = 16,
        ef_construction: int = 200,
        space: str | None = None,
        ids: Any | None = None,
        allow_replace_deleted: bool = False,
    ) -> HNSWFilteredIndex:
        if space is not None:
            self.space = _validate_space(space)

        vecs = _as_2d_array(vectors, np.float32)
        n, dim = vecs.shape
        lbls = (
            np.zeros(n, dtype=np.int64)
            if labels is None
            else np.asarray(labels, dtype=np.int64).ravel()
        )
        if lbls.shape[0] != n:
            raise ValueError(f"labels length {lbls.shape[0]} != vectors length {n}.")

        item_ids = (
            np.arange(n, dtype=np.int64)
            if ids is None
            else np.asarray(ids, dtype=np.int64).ravel()
        )
        if item_ids.shape[0] != n:
            raise ValueError(f"ids length {item_ids.shape[0]} != vectors length {n}.")
        if len(set(item_ids.tolist())) != n:
            raise ValueError("Duplicate item IDs provided to HNSWFilteredIndex.build.")

        self.dim = dim
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.allow_replace_deleted = bool(allow_replace_deleted)

        idx = hnswlib.Index(space=self.space, dim=dim)
        idx.init_index(
            max_elements=max(n, 1),
            M=self.M,
            ef_construction=self.ef_construction,
            random_seed=self.random_seed,
            allow_replace_deleted=self.allow_replace_deleted,
        )
        if n > 0:
            idx.add_items(vecs, item_ids, num_threads=self.num_threads)

        self.index = idx
        self._id_to_label = {
            int(item_id): int(lbl)
            for item_id, lbl in zip(item_ids.tolist(), lbls.tolist(), strict=True)
        }
        self._active_ids = set(self._id_to_label.keys())
        self._deleted_ids = set()
        self._next_id = int(item_ids.max()) + 1 if n > 0 else 0
        return self

    def _require_built(self) -> hnswlib.Index:
        if self.index is None:
            raise RuntimeError("HNSWFilteredIndex is not built yet; call build() first.")
        return self.index

    def add_items(
        self,
        vectors: Any,
        ids: Any | None = None,
        labels: Any | None = None,
    ) -> None:
        idx = self._require_built()
        vecs = _as_2d_array(vectors, np.float32)
        n_new, dim = vecs.shape
        if n_new == 0:
            return
        if dim != self.dim:
            raise ValueError(f"Vector dim {dim} != index dim {self.dim}.")

        if ids is None:
            new_ids = np.arange(self._next_id, self._next_id + n_new, dtype=np.int64)
        else:
            new_ids = np.asarray(ids, dtype=np.int64).ravel()
            if new_ids.shape[0] != n_new:
                raise ValueError(f"ids length {new_ids.shape[0]} != vectors length {n_new}.")

        new_labels = (
            np.zeros(n_new, dtype=np.int64)
            if labels is None
            else np.asarray(labels, dtype=np.int64).ravel()
        )
        if new_labels.shape[0] != n_new:
            raise ValueError(f"labels length {new_labels.shape[0]} != vectors length {n_new}.")

        id_list = [int(x) for x in new_ids.tolist()]
        unseen_count = sum(1 for item_id in id_list if item_id not in self._id_to_label)
        needed = idx.get_current_count() + unseen_count
        if needed > idx.get_max_elements():
            idx.resize_index(max(needed, idx.get_max_elements() * 2))

        idx.add_items(vecs, new_ids, num_threads=self.num_threads)
        for item_id, lbl in zip(id_list, new_labels.tolist(), strict=True):
            self._id_to_label[item_id] = int(lbl)
            self._active_ids.add(item_id)
            self._deleted_ids.discard(item_id)
        self._next_id = max(self._next_id, max(id_list) + 1)

    def mark_deleted(self, ids: Any) -> None:
        idx = self._require_built()
        for item_id in _normalize_ids(ids):
            if item_id not in self._id_to_label:
                raise KeyError(f"Unknown item ID {item_id} in HNSWFilteredIndex.mark_deleted.")
            if item_id in self._deleted_ids:
                continue
            idx.mark_deleted(item_id)
            self._deleted_ids.add(item_id)
            self._active_ids.discard(item_id)

    @property
    def active_count(self) -> int:
        return len(self._active_ids)

    @property
    def tombstone_count(self) -> int:
        return len(self._deleted_ids)

    @property
    def total_count(self) -> int:
        if self.index is None:
            return 0
        return int(self.index.get_current_count())

    @property
    def tombstone_ratio(self) -> float:
        total = self.total_count
        return 0.0 if total == 0 else self.tombstone_count / total

    def _query_single_with_fallback(
        self,
        query_row: np.ndarray,
        k: int,
        predicate: Callable[[int], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self._require_built()
        if k <= 0 or self.active_count == 0:
            return np.full(k, -1, dtype=np.int64), np.full(k, np.inf, dtype=np.float32)

        k_try = min(k, self.active_count)
        try:
            ids, dists = idx.knn_query(
                query_row,
                k=k_try,
                num_threads=1,
                filter=predicate,
            )
            return _pad_row(
                ids[0].astype(np.int64, copy=False),
                dists[0].astype(np.float32, copy=False),
                k,
                np.float32,
            )
        except RuntimeError:
            pass

        # Graph fragmentation or selective filter yielded < k_try nodes: binary search max reachable.
        lo, hi = 1, k_try - 1
        best_ids = np.empty(0, dtype=np.int64)
        best_dists = np.empty(0, dtype=np.float32)
        while lo <= hi:
            mid = (lo + hi) // 2
            try:
                ids, dists = idx.knn_query(
                    query_row,
                    k=mid,
                    num_threads=1,
                    filter=predicate,
                )
                best_ids = ids[0].astype(np.int64, copy=False)
                best_dists = dists[0].astype(np.float32, copy=False)
                lo = mid + 1
            except RuntimeError:
                hi = mid - 1
        return _pad_row(best_ids, best_dists, k, np.float32)

    def _run_knn_batch(
        self,
        queries_f32: np.ndarray,
        k: int,
        predicate: Callable[[int], bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self._require_built()
        num_q = queries_f32.shape[0]
        if k <= 0 or num_q == 0 or self.active_count == 0:
            return np.full((num_q, k), -1, dtype=np.int64), np.full(
                (num_q, k), np.inf, dtype=np.float32
            )

        if k <= self.active_count:
            try:
                ids, dists = idx.knn_query(
                    queries_f32,
                    k=k,
                    num_threads=self.num_threads,
                    filter=predicate,
                )
                return ids.astype(np.int64, copy=False), dists.astype(np.float32, copy=False)
            except RuntimeError:
                pass

        out_ids = np.full((num_q, k), -1, dtype=np.int64)
        out_dists = np.full((num_q, k), np.inf, dtype=np.float32)
        for qi in range(num_q):
            out_ids[qi], out_dists[qi] = self._query_single_with_fallback(
                queries_f32[qi : qi + 1], k=k, predicate=predicate
            )
        return out_ids, out_dists

    def _count_matching_active(self, allowed_set: set[int]) -> int:
        id_to_label = self._id_to_label
        return sum(1 for item_id in self._active_ids if id_to_label[item_id] in allowed_set)

    def _make_predicate(self, allowed_set: set[int]) -> Callable[[int], bool]:
        id_to_label = self._id_to_label
        return lambda item_id: id_to_label.get(item_id) in allowed_set

    def search_filtered(
        self,
        queries: Any,
        k: int = 10,
        allowed_labels: Any | None = None,
        ef_search: int = 64,
        mode: str = "filter_callback",
        oversample: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        if mode not in _VALID_FILTER_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {_VALID_FILTER_MODES}.")
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}.")
        if oversample < 1:
            raise ValueError(f"oversample must be >= 1, got {oversample}.")

        idx = self._require_built()
        q_arr = _as_2d_array(queries, np.float32)
        num_q = q_arr.shape[0]
        if num_q == 0 or k == 0 or self.active_count == 0:
            return np.full((num_q, k), -1, dtype=np.int64), np.full(
                (num_q, k), np.inf, dtype=np.float32
            )
        if q_arr.shape[1] != self.dim:
            raise ValueError(f"Query dim {q_arr.shape[1]} != index dim {self.dim}.")

        idx.set_ef(int(ef_search))
        is_global, per_query_labels = _normalize_allowed_labels(allowed_labels, num_q)

        if mode == "post_filter":
            k_fetch = min(k * int(oversample), self.active_count)
            raw_ids, raw_dists = self._run_knn_batch(q_arr, k=k_fetch, predicate=None)
            out_ids = np.full((num_q, k), -1, dtype=np.int64)
            out_dists = np.full((num_q, k), np.inf, dtype=np.float32)
            id_to_label = self._id_to_label
            for qi in range(num_q):
                q_allowed = per_query_labels[qi]
                if q_allowed is None:
                    kept_ids = [int(x) for x in raw_ids[qi].tolist() if x >= 0][:k]
                    kept_dists = [
                        float(d)
                        for x, d in zip(raw_ids[qi].tolist(), raw_dists[qi].tolist(), strict=True)
                        if x >= 0
                    ][:k]
                else:
                    kept_ids = []
                    kept_dists = []
                    for item_id, dist in zip(
                        raw_ids[qi].tolist(), raw_dists[qi].tolist(), strict=True
                    ):
                        if item_id >= 0 and id_to_label.get(item_id) in q_allowed:
                            kept_ids.append(item_id)
                            kept_dists.append(float(dist))
                            if len(kept_ids) == k:
                                break
                out_ids[qi], out_dists[qi] = _pad_row(
                    np.asarray(kept_ids, dtype=np.int64),
                    np.asarray(kept_dists, dtype=np.float32),
                    k,
                    np.float32,
                )
            return out_ids, out_dists

        # mode == "filter_callback"
        if is_global:
            allowed_set = per_query_labels[0]
            if allowed_set is None:
                return self._run_knn_batch(q_arr, k=k, predicate=None)
            matching_count = self._count_matching_active(allowed_set)
            if matching_count == 0:
                return np.full((num_q, k), -1, dtype=np.int64), np.full(
                    (num_q, k), np.inf, dtype=np.float32
                )
            predicate = self._make_predicate(allowed_set)
            k_cap = min(k, matching_count)
            cap_ids, cap_dists = self._run_knn_batch(q_arr, k=k_cap, predicate=predicate)
            if k_cap == k:
                return cap_ids, cap_dists
            out_ids = np.full((num_q, k), -1, dtype=np.int64)
            out_dists = np.full((num_q, k), np.inf, dtype=np.float32)
            out_ids[:, :k_cap] = cap_ids
            out_dists[:, :k_cap] = cap_dists
            return out_ids, out_dists

        out_ids = np.full((num_q, k), -1, dtype=np.int64)
        out_dists = np.full((num_q, k), np.inf, dtype=np.float32)
        for qi in range(num_q):
            q_allowed = per_query_labels[qi]
            if q_allowed is None:
                out_ids[qi], out_dists[qi] = self._query_single_with_fallback(
                    q_arr[qi : qi + 1], k=k, predicate=None
                )
                continue
            matching_count = self._count_matching_active(q_allowed)
            if matching_count == 0:
                continue
            predicate = self._make_predicate(q_allowed)
            k_cap = min(k, matching_count)
            row_ids, row_dists = self._query_single_with_fallback(
                q_arr[qi : qi + 1], k=k_cap, predicate=predicate
            )
            out_ids[qi, :k_cap] = row_ids
            out_dists[qi, :k_cap] = row_dists
        return out_ids, out_dists

    def search(
        self,
        queries: Any,
        k: int = 10,
        ef_search: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.search_filtered(
            queries=queries,
            k=k,
            allowed_labels=None,
            ef_search=ef_search,
            mode="filter_callback",
        )


def recall_at_k(
    pred_indices: Any,
    true_indices: Any,
    k: int | None = None,
) -> float:
    """Compute mean Recall@k across queries, ignoring negative sentinel IDs (-1)."""
    pred_arr = np.asarray(pred_indices, dtype=np.int64)
    if pred_arr.ndim == 1:
        pred_rows = [pred_arr]
    elif pred_arr.ndim == 2:
        pred_rows = list(pred_arr)
    else:
        raise ValueError(f"pred_indices must be 1D or 2D, got shape {pred_arr.shape}.")

    num_q = len(pred_rows)
    if num_q == 0:
        return 0.0

    # Handle rectangular 2D true_indices (oracle top-N) vs 1D single-target vs ragged lists.
    is_rectangular_true = False
    try:
        true_arr = np.asarray(true_indices, dtype=np.int64)
        if true_arr.ndim == 1:
            if pred_arr.ndim == 1:
                true_rows: list[Sequence[int]] = [true_arr.tolist()]
                is_rectangular_true = True
            else:
                if len(true_arr) != num_q:
                    raise ValueError(
                        f"true_indices length {len(true_arr)} != pred_indices length {num_q}."
                    )
                true_rows = [[int(x)] for x in true_arr.tolist()]
        elif true_arr.ndim == 2:
            if len(true_arr) != num_q:
                raise ValueError(
                    f"true_indices length {len(true_arr)} != pred_indices length {num_q}."
                )
            true_rows = [row.tolist() for row in true_arr]
            is_rectangular_true = True
        else:
            raise ValueError(f"true_indices must be 1D or 2D, got shape {true_arr.shape}.")
    except ValueError as exc:
        if "inhomogeneous" not in str(exc):
            raise
        true_rows = [list(row) for row in true_indices]
        if len(true_rows) != num_q:
            raise ValueError(
                f"true_indices length {len(true_rows)} != pred_indices length {num_q}."
            ) from exc

    recalls: list[float] = []
    for pred_row, true_row in zip(pred_rows, true_rows, strict=True):
        k_eff = len(pred_row) if k is None else int(k)
        if k_eff <= 0:
            raise ValueError(f"k must be positive, got {k_eff}.")
        pred_set = {int(x) for x in pred_row[:k_eff].tolist() if int(x) >= 0}
        true_slice = true_row[:k_eff] if is_rectangular_true else true_row
        true_set = {int(x) for x in true_slice if int(x) >= 0}
        if not true_set:
            continue
        recalls.append(len(pred_set & true_set) / len(true_set))

    return float(np.mean(recalls)) if recalls else 0.0


def rank_band_recall(
    pred_indices: Any,
    true_ranks_per_query: Sequence[Mapping[int, int] | Iterable[tuple[int, int]]],
    bands: Sequence[tuple[int, int]] = ((1, 10), (11, 25), (26, 50)),
) -> dict[tuple[int, int], float]:
    """Measure what fraction of true premises in each exact-rank band survive in pred_indices."""
    pred_arr = np.asarray(pred_indices, dtype=np.int64)
    if pred_arr.ndim == 1:
        pred_rows = [pred_arr]
    elif pred_arr.ndim == 2:
        pred_rows = list(pred_arr)
    else:
        raise ValueError(f"pred_indices must be 1D or 2D, got shape {pred_arr.shape}.")

    if len(pred_rows) != len(true_ranks_per_query):
        raise ValueError(
            f"pred_indices length {len(pred_rows)} != "
            f"true_ranks_per_query length {len(true_ranks_per_query)}."
        )

    band_list = [(int(lo), int(hi)) for lo, hi in bands]
    hits: dict[tuple[int, int], int] = {band: 0 for band in band_list}
    totals: dict[tuple[int, int], int] = {band: 0 for band in band_list}

    for pred_row, true_ranks in zip(pred_rows, true_ranks_per_query, strict=True):
        pred_set = {int(x) for x in pred_row.tolist() if int(x) >= 0}
        items = (
            true_ranks.items() if isinstance(true_ranks, Mapping) else list(true_ranks)
        )
        for premise_id_raw, rank_raw in items:
            premise_id = int(premise_id_raw)
            rank = int(rank_raw)
            for band in band_list:
                lo, hi = band
                if lo <= rank <= hi:
                    totals[band] += 1
                    if premise_id in pred_set:
                        hits[band] += 1

    return {
        band: (hits[band] / totals[band] if totals[band] > 0 else math.nan)
        for band in band_list
    }


def _extract_pair_set(pairs: Iterable[Sequence[int | float]]) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for pair in pairs:
        a = int(pair[0])
        b = int(pair[1])
        if a != b:
            out.add(_canonical_pair(a, b))
    return out


def duplicate_pair_recall(
    exact_pairs: Iterable[Sequence[int | float]],
    approx_pairs: Iterable[Sequence[int | float]],
) -> float:
    """Compute recall of cross-paper duplicate pairs found by approx search vs exact."""
    exact_set = _extract_pair_set(exact_pairs)
    if not exact_set:
        return 1.0
    approx_set = _extract_pair_set(approx_pairs)
    return len(exact_set & approx_set) / len(exact_set)


def latency_summary(times_ms: Any) -> dict[str, float]:
    """Return mean, p50, p95, and p99 latency statistics in milliseconds."""
    arr = np.asarray(times_ms, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("times_ms must be non-empty.")
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def _resolve_duplicate_inputs(
    n: int,
    paper_ids: Any,
    ids: Any | None,
    removed_mask: Any | None,
    active_ids_filter: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    papers = np.asarray(paper_ids).ravel()
    if papers.shape[0] != n:
        raise ValueError(f"paper_ids length {papers.shape[0]} != vectors length {n}.")

    item_ids = (
        np.arange(n, dtype=np.int64)
        if ids is None
        else np.asarray(ids, dtype=np.int64).ravel()
    )
    if item_ids.shape[0] != n:
        raise ValueError(f"ids length {item_ids.shape[0]} != vectors length {n}.")

    if removed_mask is None:
        active_mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(removed_mask, dtype=bool).ravel()
        if mask.shape[0] != n:
            raise ValueError(f"removed_mask length {mask.shape[0]} != vectors length {n}.")
        active_mask = ~mask

    if active_ids_filter is not None:
        active_mask &= np.array(
            [int(x) in active_ids_filter for x in item_ids.tolist()], dtype=bool
        )
    return papers, item_ids, np.flatnonzero(active_mask)


def find_exact_duplicate_pairs(
    vectors: Any,
    paper_ids: Any,
    threshold: float = 0.9,
    ids: Any | None = None,
    removed_mask: Any | None = None,
) -> set[tuple[int, int]]:
    """Find all cross-paper pairs (id_a < id_b) with float64 cosine >= threshold."""
    vecs = _as_2d_array(vectors, np.float64)
    n = vecs.shape[0]
    if n < 2:
        return set()

    papers, item_ids, active_rows = _resolve_duplicate_inputs(
        n=n, paper_ids=paper_ids, ids=ids, removed_mask=removed_mask
    )
    if len(active_rows) < 2:
        return set()

    normed = _normalize_rows_f64(vecs[active_rows])
    sims = normed @ normed.T
    active_ids = item_ids[active_rows]
    active_papers = papers[active_rows]

    pairs: set[tuple[int, int]] = set()
    rows_i, rows_j = np.where(np.triu(sims >= threshold, k=1))
    for i, j in zip(rows_i.tolist(), rows_j.tolist(), strict=True):
        if active_papers[i] != active_papers[j]:
            pairs.add(_canonical_pair(int(active_ids[i]), int(active_ids[j])))
    return pairs


def find_approx_duplicate_pairs(
    index: HNSWFilteredIndex,
    vectors: Any,
    paper_ids: Any,
    threshold: float = 0.9,
    k: int = 50,
    ef_search: int = 64,
    ids: Any | None = None,
    removed_mask: Any | None = None,
) -> set[tuple[int, int]]:
    """Query an HNSW index per active vector to discover cross-paper near-duplicates."""
    vecs = _as_2d_array(vectors, np.float32)
    n = vecs.shape[0]
    if n < 2 or index.active_count < 2:
        return set()

    papers, item_ids, active_rows = _resolve_duplicate_inputs(
        n=n,
        paper_ids=paper_ids,
        ids=ids,
        removed_mask=removed_mask,
        active_ids_filter=index._active_ids,
    )
    if len(active_rows) < 2:
        return set()

    id_to_paper = {
        int(item_id): paper
        for item_id, paper in zip(item_ids[active_rows].tolist(), papers[active_rows].tolist(), strict=True)
    }
    id_to_row = {int(item_id): row for row, item_id in enumerate(item_ids.tolist())}
    normed_f64 = (
        _normalize_rows_f64(vecs.astype(np.float64)) if index.space != "cosine" else None
    )

    nbr_ids, nbr_dists = index.search_filtered(
        vecs[active_rows],
        k=k,
        allowed_labels=None,
        ef_search=ef_search,
        mode="filter_callback",
    )

    pairs: set[tuple[int, int]] = set()
    for pos, row_a in enumerate(active_rows.tolist()):
        id_a = int(item_ids[row_a])
        paper_a = papers[row_a]
        for id_b_raw, dist_raw in zip(
            nbr_ids[pos].tolist(), nbr_dists[pos].tolist(), strict=True
        ):
            id_b = int(id_b_raw)
            if id_b < 0 or id_b == id_a or id_b not in id_to_paper:
                continue
            if id_to_paper[id_b] == paper_a:
                continue
            if index.space == "cosine":
                cos_sim = 1.0 - float(dist_raw)
            else:
                assert normed_f64 is not None
                row_b = id_to_row[id_b]
                cos_sim = float(np.dot(normed_f64[row_a], normed_f64[row_b]))
            if cos_sim >= threshold:
                pairs.add(_canonical_pair(id_a, id_b))
    return pairs


def measure_search_latency(
    search_fn: Callable[[np.ndarray], Any],
    queries: Any,
    warmup: int = 1,
    per_query: bool = True,
) -> tuple[Any, list[float]]:
    """Time search_fn on queries and return (last_result, times_ms)."""
    q_arr = np.asarray(queries)
    if q_arr.ndim == 1:
        q_arr = q_arr[np.newaxis, :]
    if q_arr.shape[0] == 0:
        raise ValueError("queries must be non-empty.")

    for _ in range(max(0, int(warmup))):
        search_fn(q_arr[0:1] if per_query else q_arr)

    times_ms: list[float] = []
    if per_query:
        results: list[Any] = []
        for qi in range(q_arr.shape[0]):
            t0 = time.perf_counter()
            res = search_fn(q_arr[qi : qi + 1])
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            results.append(res)
        return results, times_ms

    t0 = time.perf_counter()
    res = search_fn(q_arr)
    times_ms.append((time.perf_counter() - t0) * 1000.0)
    return res, times_ms
