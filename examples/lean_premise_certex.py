"""Lean 4 premise selection & live PaperLib hoisting with CertEx / ZarcIndex.

Demonstrates the verified ``hpdic/libcertex`` CUDA 12.9 integration pattern AND
runs live on Apple Silicon (``zarc_lean.ZarcIndex(backend="mlx")``) or CPU
(``backend="numpy"``) when ``certex`` is not installed:

  1. Capturing returned sequential ``int64`` IDs:
         lemma_ids = index.add(lemma_embeddings, labels=axiom_tier_ids)
  2. Filtered cosine top-k search returning descending similarities and ``-1`` padding:
         similarities, indices = index.search(goal_embeddings, k=32, labels=clean_axiom_labels)
  3. ``labels=`` (1D ``int32`` equality, e.g. ``axiom_tier == 0``) vs. ``filter=``
     (2D boolean mask for compound predicates such as ``import_cone & axiom_clean``).
  4. Live PaperLib hoisting without rebuilding a graph:
         index.remove(hoisted_old_ids)
         hoisted_new_ids = index.add(new_paperlib_embeddings, labels=new_axiom_tier_ids)
  5. Auditing exactness cleanly with ``metric="cosine"`` over the live filtered
     slice (``certex.verify(..., metric="cosine")`` / ``zarc_lean.verify_exact(..., metric="cosine")``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Optional, Tuple

import numpy as np

# Allow running directly as `python examples/lean_premise_certex.py` without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from zarc_lean import SearchStats, ZarcIndex, verify_exact

DIM = 384
TOP_K = 32

# Lean 4 axiom tiers (1D int32 labels for certex.Index equality partitioning)
TIER_AXIOM_CLEAN = 0      # Standard Lean axioms only: propext, Classical.choice, Quot.sound
TIER_MEGATHEOREM = 1      # Depends on custom @[megatheorem] axiom declaration
TIER_SORRY_TAINTED = 2    # Depends on sorryAx
TIER_SPARSE_ALT = 3       # Small specialized tactic-lib tier (< TOP_K) for -1 padding check

TIER_NAMES = {
    TIER_AXIOM_CLEAN: "axiom_clean",
    TIER_MEGATHEOREM: "megatheorem",
    TIER_SORRY_TAINTED: "sorry_tainted",
    TIER_SPARSE_ALT: "sparse_tactic_lib",
}


@dataclass(frozen=True)
class LemmaRecord:
    """Lean 4 declaration metadata keyed by sequential internal int64 index ID."""

    internal_id: int
    full_name: str
    paper_id: str
    import_cone_id: int
    axiom_tier: int
    live: bool = True


def detect_libcertex() -> Tuple[Optional[Any], str]:
    """Return ``(certex_module, reason)`` when Linux + CUDA SM >= 8.0 + certex exist."""
    if not sys.platform.startswith("linux"):
        return None, f"platform={sys.platform!r} (hpdic/libcertex requires Linux + CUDA 12.9)"

    try:
        import certex  # type: ignore[import-not-found]
    except ImportError:
        return None, "optional package 'certex' (hpdic/libcertex) is not installed"

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return certex, "Linux detected with 'certex' installed (torch absent for GPU check)"

    if not torch.cuda.is_available():
        return None, "CUDA GPU is not available"

    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < (8, 0):
        return None, f"CUDA compute capability {major}.{minor} < 8.0"

    return certex, f"Linux + CUDA SM {major}.{minor} with hpdic/libcertex"


class _ZarcLeanFallbackIndex:
    """Apple Silicon MLX / NumPy fallback matching the verified ``certex.Index`` call pattern.

    Delegates ``add()``, ``remove()``, and 1D ``labels=`` equality search directly to
    ``zarc_lean.ZarcIndex(backend="auto")`` (which picks ``"mlx"`` on Apple Silicon M-series
    and ``"numpy"`` elsewhere), and supports 2D boolean ``filter=`` masks for compound
    predicates such as ``import_cone & axiom_clean``.
    """

    def __init__(self, dim: int, backend: str = "auto") -> None:
        self._dim = int(dim)
        self._zarc = ZarcIndex(
            dim=self._dim,
            metric="cosine",
            backend=backend,
            width="auto",
            anchor_stride=16,
            partition_labels=True,
            seed=0,
        )
        self._raw_norm64: list[np.ndarray] = []
        self._live: list[bool] = []
        self.last_stats: Optional[SearchStats] = None

    @property
    def backend_name(self) -> str:
        return self._zarc.backend

    def add(
        self,
        vectors: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x32 = np.ascontiguousarray(vectors, dtype=np.float32)
        lbl32 = None if labels is None else np.asarray(labels, dtype=np.int32).ravel()
        ids = self._zarc.add(x32, labels=lbl32)

        x64 = np.asarray(x32, dtype=np.float64)
        norms = np.linalg.norm(x64, axis=1, keepdims=True)
        x64_unit = np.where(norms > 0.0, x64 / np.maximum(norms, 1e-30), 0.0)
        for row in x64_unit:
            self._raw_norm64.append(row)
            self._live.append(True)
        return ids

    def remove(self, ids: np.ndarray | list[int] | int) -> None:
        id_arr = np.atleast_1d(np.asarray(ids, dtype=np.int64)).ravel()
        self._zarc.remove(id_arr)
        for eid in id_arr.tolist():
            if 0 <= eid < len(self._live):
                self._live[eid] = False

    def search(
        self,
        queries: np.ndarray,
        k: int = TOP_K,
        labels: Optional[np.ndarray] = None,
        filter: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if labels is not None and filter is not None:
            raise ValueError("Pass either 1D int32 `labels=` or boolean `filter=`, not both.")

        q32 = np.ascontiguousarray(queries, dtype=np.float32)
        if q32.ndim == 1:
            q32 = q32[None, :]

        if filter is None:
            q_lbl = None if labels is None else np.asarray(labels, dtype=np.int32).ravel()
            sims, indices, stats = self._zarc.search(
                q32, k=k, label=q_lbl, return_stats=True
            )
            self.last_stats = stats
            return sims, indices

        # Compound boolean predicate path (`filter=` of shape (nq, n_total) or (n_total,))
        mask = np.asarray(filter, dtype=bool)
        if mask.ndim == 1:
            mask = np.broadcast_to(mask[None, :], (q32.shape[0], mask.shape[0]))
        if mask.shape != (q32.shape[0], len(self._live)):
            raise ValueError(
                f"Expected filter shape ({q32.shape[0]}, {len(self._live)}), got {mask.shape}"
            )

        live_arr = np.asarray(self._live, dtype=bool)
        xb_unit = np.asarray(self._raw_norm64, dtype=np.float64)
        xq64 = np.asarray(q32, dtype=np.float64)
        q_norms = np.linalg.norm(xq64, axis=1, keepdims=True)
        xq_unit = np.where(q_norms > 0.0, xq64 / np.maximum(q_norms, 1e-30), 0.0)

        nq = q32.shape[0]
        out_sims = np.full((nq, k), -np.inf, dtype=np.float32)
        out_idx = np.full((nq, k), -1, dtype=np.int64)
        for qi in range(nq):
            elig = np.flatnonzero(live_arr & mask[qi])
            if elig.size == 0:
                continue
            cos = np.clip(xb_unit[elig] @ xq_unit[qi], -1.0, 1.0)
            take = min(k, elig.size)
            order = np.lexsort((elig, -cos))[:take]
            out_idx[qi, :take] = elig[order]
            out_sims[qi, :take] = cos[order].astype(np.float32)

        return out_sims, out_idx


def create_lean_index(dim: int = DIM) -> Tuple[Any, Optional[Any], str]:
    """Create ``certex.Index`` on Linux+CUDA or ``zarc_lean.ZarcIndex`` (MLX/NumPy) locally."""
    certex_mod, reason = detect_libcertex()
    if certex_mod is not None:
        try:
            index = certex_mod.Index(dim=dim, metric="cosine", storage="host")
            return (
                index,
                certex_mod,
                f"certex.Index(dim={dim}, metric='cosine', storage='host') [{reason}]",
            )
        except Exception as exc:
            reason = f"certex.Index init failed ({exc}); using ZarcIndex fallback"

    fallback = _ZarcLeanFallbackIndex(dim=dim, backend="auto")
    return (
        fallback,
        None,
        f"zarc_lean.ZarcIndex(dim={dim}, metric='cosine', backend={fallback.backend_name!r}) [{reason}]",
    )


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-12), dtype=np.float32)


def generate_lean_corpus(
    dim: int = DIM,
    seed: int = 2026,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Generate manifold-structured Lean 4 declaration cards and proof-goal queries.

    Returns:
      - lemma_embeddings: (N, dim) float32 unit vectors
      - axiom_tier_ids: (N,) int32 (0=axiom_clean, 1=megatheorem, 2=sorry_tainted, 3=sparse_alt)
      - import_cone_ids: (N,) int32 module import-cone IDs (0..7)
      - goal_embeddings: (Q, dim) float32 goal queries
      - goal_cone_ids: (Q,) int32 target import-cone ID per goal
      - duplicate_pair_indices: (M, 2) int64 pairs of near-duplicate cross-paper lemmas to hoist
      - new_paperlib_embeddings: (M, dim) float32 refactored PaperLib declarations
      - new_axiom_tier_ids: (M,) int32 (all TIER_AXIOM_CLEAN)
    """
    rng = np.random.default_rng(seed)
    n_main = 2400
    n_sparse = 14  # < TOP_K=32 to verify -1 padding on sparse label slices
    n_total = n_main + n_sparse
    n_cones = 8

    # Low-rank mathematical manifold (rank 24) mirroring Mathlib/formal-papers structure
    intrinsic_rank = 24
    basis, _ = np.linalg.qr(rng.standard_normal((dim, intrinsic_rank)))
    cone_centers = rng.standard_normal((n_cones, intrinsic_rank)) * 2.2

    import_cone_ids = np.concatenate(
        [
            rng.integers(0, n_cones, size=n_main, dtype=np.int32),
            np.zeros(n_sparse, dtype=np.int32),
        ]
    )
    axiom_tier_ids = np.concatenate(
        [
            rng.choice(
                [TIER_AXIOM_CLEAN, TIER_MEGATHEOREM, TIER_SORRY_TAINTED],
                size=n_main,
                p=[0.65, 0.25, 0.10],
            ).astype(np.int32),
            np.full(n_sparse, TIER_SPARSE_ALT, dtype=np.int32),
        ]
    )

    latent = cone_centers[import_cone_ids] + rng.standard_normal((n_total, intrinsic_rank)) * 0.45
    raw_lemmas = latent @ basis.T + rng.standard_normal((n_total, dim)) * 0.04

    # Plant 12 near-duplicate cross-paper lemma pairs (PaperA vs PaperB) to hoist into PaperLib
    clean_pool = np.flatnonzero(axiom_tier_ids == TIER_AXIOM_CLEAN)
    chosen = rng.choice(clean_pool, size=24, replace=False)
    duplicate_pairs = chosen.reshape(12, 2).astype(np.int64)
    for a_id, b_id in duplicate_pairs:
        # Make PaperB lemma a near-duplicate of PaperA lemma (cosine ~0.995)
        raw_lemmas[b_id] = raw_lemmas[a_id] + rng.standard_normal(dim) * 0.01
        import_cone_ids[b_id] = import_cone_ids[a_id]

    lemma_embeddings = _l2_normalize(raw_lemmas)

    # Hoisted PaperLib canonical lemmas (midpoint of each duplicate pair, all axiom_clean)
    hoisted_raw = 0.5 * (raw_lemmas[duplicate_pairs[:, 0]] + raw_lemmas[duplicate_pairs[:, 1]])
    new_paperlib_embeddings = _l2_normalize(hoisted_raw)
    new_axiom_tier_ids = np.full(len(duplicate_pairs), TIER_AXIOM_CLEAN, dtype=np.int32)

    # 24 proof-goal queries across the 8 import cones
    n_queries = 24
    goal_cone_ids = np.repeat(np.arange(n_cones, dtype=np.int32), 3)
    q_latent = cone_centers[goal_cone_ids] + rng.standard_normal((n_queries, intrinsic_rank)) * 0.35
    goal_embeddings = _l2_normalize(q_latent @ basis.T + rng.standard_normal((n_queries, dim)) * 0.04)

    return (
        lemma_embeddings,
        axiom_tier_ids,
        import_cone_ids,
        goal_embeddings,
        goal_cone_ids,
        duplicate_pairs,
        new_paperlib_embeddings,
        new_axiom_tier_ids,
    )


def audit_live_filtered_slice(
    certex_mod: Optional[Any],
    all_embeddings: np.ndarray,
    all_tiers: np.ndarray,
    live_mask: np.ndarray,
    queries: np.ndarray,
    query_tiers: np.ndarray,
    search_indices: np.ndarray,
    tier_to_audit: int = TIER_AXIOM_CLEAN,
) -> float:
    """Audit exactness with explicit ``metric="cosine"`` over the live filtered slice.

    Why remapping + explicit ``metric="cosine"`` matter for ``certex.verify``:
      1. ``certex.verify`` defaults to ``metric="l2"``; cosine indexes MUST pass
         ``metric="cosine"`` explicitly.
      2. ``certex.verify`` computes unfiltered ground truth over its first argument,
         so global IDs from a multi-tier / tombstoned index must be remapped to
         ``local_indices`` inside ``all_embeddings[live_tier_ids]``.
    """
    q_mask = query_tiers == tier_to_audit
    slice_queries = np.ascontiguousarray(queries[q_mask], dtype=np.float32)
    global_idx_slice = search_indices[q_mask]

    live_tier_ids = np.flatnonzero(live_mask & (all_tiers == tier_to_audit))
    live_slice_docs = np.ascontiguousarray(all_embeddings[live_tier_ids], dtype=np.float32)

    global_to_local = {int(gid): lid for lid, gid in enumerate(live_tier_ids.tolist())}
    local_indices = np.full_like(global_idx_slice, -1, dtype=np.int64)
    for r in range(global_idx_slice.shape[0]):
        for c in range(global_idx_slice.shape[1]):
            gid = int(global_idx_slice[r, c])
            if gid >= 0:
                if gid not in global_to_local:
                    raise AssertionError(
                        f"Disallowed or hoisted/tombstoned ID leaked: id={gid} (tier={tier_to_audit})"
                    )
                local_indices[r, c] = global_to_local[gid]

    if certex_mod is not None and hasattr(certex_mod, "verify"):
        return float(
            certex_mod.verify(live_slice_docs, slice_queries, local_indices, metric="cosine")
        )

    return float(
        verify_exact(
            live_slice_docs,
            slice_queries,
            local_indices,
            k=global_idx_slice.shape[1],
            metric="cosine",
        )
    )


def assert_cosine_invariants(
    similarities: np.ndarray,
    indices: np.ndarray,
    expected_elig_counts: np.ndarray,
    allowed_mask_per_query: np.ndarray,
    k: int,
) -> None:
    """Verify descending cosine similarities, exact hit count, -1 padding, and zero leaks."""
    for qi in range(indices.shape[0]):
        row_ids = indices[qi]
        row_sims = similarities[qi]
        expected_valid = min(k, int(expected_elig_counts[qi]))
        valid_count = int(np.count_nonzero(row_ids >= 0))
        assert valid_count == expected_valid, (
            f"Query {qi}: expected {expected_valid} results, got {valid_count}"
        )
        if expected_valid < k:
            assert np.all(row_ids[expected_valid:] == -1), "Missing slots must be padded with -1"

        valid_ids = row_ids[:expected_valid]
        valid_sims = row_sims[:expected_valid]
        assert np.all(allowed_mask_per_query[qi, valid_ids]), (
            f"Query {qi}: returned ID outside allowed live mask"
        )
        assert len(set(valid_ids.tolist())) == expected_valid, "Duplicate IDs returned"
        assert np.all(np.diff(valid_sims) <= 1e-5), "Cosine similarities must be descending"


def main() -> None:
    t0 = time.perf_counter()
    index, certex_mod, backend_desc = create_lean_index(dim=DIM)
    print(f"[Backend] {backend_desc}")

    (
        lemma_embeddings,
        axiom_tier_ids,
        import_cone_ids,
        goal_embeddings,
        goal_cone_ids,
        duplicate_pairs,
        new_paperlib_embeddings,
        new_axiom_tier_ids,
    ) = generate_lean_corpus(dim=DIM, seed=2026)

    # -----------------------------------------------------------------------
    # 1. Ingest Lean 4 declarations & capture returned sequential int64 IDs
    # -----------------------------------------------------------------------
    lemma_ids = np.asarray(
        index.add(lemma_embeddings, labels=axiom_tier_ids), dtype=np.int64
    )
    assert lemma_ids.dtype == np.int64
    assert np.array_equal(lemma_ids, np.arange(len(lemma_embeddings), dtype=np.int64))

    registry: dict[int, LemmaRecord] = {}
    for iid in lemma_ids.tolist():
        tier = int(axiom_tier_ids[iid])
        cone = int(import_cone_ids[iid])
        paper_id = f"Paper_{cone:02d}" if tier != TIER_SPARSE_ALT else "TacticLib_Sparse"
        registry[iid] = LemmaRecord(
            internal_id=iid,
            full_name=f"{paper_id}.{TIER_NAMES[tier]}_lemma_{iid:04d}",
            paper_id=paper_id,
            import_cone_id=cone,
            axiom_tier=tier,
            live=True,
        )

    all_embeddings = lemma_embeddings.copy()
    all_tiers = axiom_tier_ids.copy()
    all_cones = import_cone_ids.copy()
    live_mask = np.ones(len(lemma_embeddings), dtype=bool)
    print(
        f"[Ingest] Indexed {len(lemma_ids)} Lean 4 declarations (dim={DIM}, metric='cosine', "
        f"axiom_clean={int(np.count_nonzero(all_tiers == TIER_AXIOM_CLEAN))})."
    )

    # -----------------------------------------------------------------------
    # 2. Single-attribute search via `labels=` (1D int32 equality)
    #    - Cosine metric returns descending similarities!
    # -----------------------------------------------------------------------
    clean_axiom_labels = np.full(len(goal_embeddings), TIER_AXIOM_CLEAN, dtype=np.int32)
    similarities, indices = index.search(goal_embeddings, k=TOP_K, labels=clean_axiom_labels)

    clean_mask = np.broadcast_to(
        (live_mask & (all_tiers == TIER_AXIOM_CLEAN))[None, :],
        (len(goal_embeddings), len(all_embeddings)),
    )
    assert_cosine_invariants(
        similarities,
        indices,
        expected_elig_counts=np.count_nonzero(clean_mask, axis=1),
        allowed_mask_per_query=clean_mask,
        k=TOP_K,
    )

    if getattr(index, "last_stats", None) is not None:
        st: SearchStats = index.last_stats
        print(
            f"[Search labels=axiom_clean] k={TOP_K}, backend={st.backend}, "
            f"pruned={st.pruning_rate * 100:.1f}%, verified={st.ordered_verify_fraction * 100:.1f}%, "
            f"partition_scanned={st.scanned_partition_fraction * 100:.1f}%, "
            f"top1_sim={similarities[0, 0]:.5f} >= top32_sim={similarities[0, -1]:.5f}"
        )
    else:
        print(
            f"[Search labels=axiom_clean] k={TOP_K}, "
            f"top1_sim={similarities[0, 0]:.5f} >= top32_sim={similarities[0, -1]:.5f}"
        )

    # Sparse label padding check (`TIER_SPARSE_ALT` has 14 declarations < k=32)
    sparse_q = goal_embeddings[:2]
    sparse_lbls = np.full(2, TIER_SPARSE_ALT, dtype=np.int32)
    sparse_sims, sparse_idx = index.search(sparse_q, k=TOP_K, labels=sparse_lbls)
    assert int(np.count_nonzero(sparse_idx[0] >= 0)) == 14
    assert np.all(sparse_idx[0, 14:] == -1)
    print(f"[Padding Check] Sparse tier (14 live < k={TOP_K}): 14 hits, {TOP_K - 14} '-1' slots.")

    # Audit exactness over live clean slice + full verify_exact
    pre_slice_recall = audit_live_filtered_slice(
        certex_mod=certex_mod,
        all_embeddings=all_embeddings,
        all_tiers=all_tiers,
        live_mask=live_mask,
        queries=goal_embeddings,
        query_tiers=clean_axiom_labels,
        search_indices=indices,
        tier_to_audit=TIER_AXIOM_CLEAN,
    )
    pre_full_recall = verify_exact(
        all_embeddings,
        goal_embeddings,
        indices,
        k=TOP_K,
        metric="cosine",
        db_labels=all_tiers,
        label=clean_axiom_labels,
        removed_mask=~live_mask,
    )
    assert pre_slice_recall == 1.0
    assert pre_full_recall == 1.0
    print(
        f"[Audit Pre-Hoist] live_slice_verify(metric='cosine')={pre_slice_recall:.4f}, "
        f"verify_exact={pre_full_recall:.4f}"
    )

    # -----------------------------------------------------------------------
    # 3. `labels=` (1D int32 equality) vs `filter=` (boolean mask for compound predicates)
    #    Here we enforce: (import_cone == goal_cone) AND (axiom_tier == TIER_AXIOM_CLEAN)
    # -----------------------------------------------------------------------
    compound_mask = (
        (all_cones[None, :] == goal_cone_ids[:, None])
        & (all_tiers[None, :] == TIER_AXIOM_CLEAN)
        & live_mask[None, :]
    )
    comp_sims, comp_indices = index.search(goal_embeddings, k=TOP_K, filter=compound_mask)
    assert_cosine_invariants(
        comp_sims,
        comp_indices,
        expected_elig_counts=np.count_nonzero(compound_mask, axis=1),
        allowed_mask_per_query=compound_mask,
        k=TOP_K,
    )
    # Exactness audit on compound filtered result per query
    for qi in range(len(goal_embeddings)):
        elig_ids = np.flatnonzero(compound_mask[qi])
        gid_to_lid = {int(g): l for l, g in enumerate(elig_ids.tolist())}
        row = comp_indices[qi]
        local_row = np.array([gid_to_lid.get(int(g), -1) for g in row.tolist()], dtype=np.int64)
        q_exact = verify_exact(
            all_embeddings[elig_ids],
            goal_embeddings[qi : qi + 1],
            local_row[None, :],
            k=TOP_K,
            metric="cosine",
        )
        assert q_exact == 1.0
    print(
        f"[Search filter=(import_cone & axiom_clean)] Mean eligible={np.mean(np.count_nonzero(compound_mask, axis=1)):.1f}/query, "
        f"exact Recall@{TOP_K}=1.0000"
    )

    # -----------------------------------------------------------------------
    # 4. Live PaperLib hoisting: remove duplicate lemmas + insert hoisted PaperLib lemmas
    # -----------------------------------------------------------------------
    hoisted_old_ids = np.sort(duplicate_pairs.ravel()).astype(np.int64)
    n_before = len(all_embeddings)

    index.remove(hoisted_old_ids)
    hoisted_new_ids = np.asarray(
        index.add(new_paperlib_embeddings, labels=new_axiom_tier_ids),
        dtype=np.int64,
    )
    assert hoisted_new_ids[0] == n_before, "Internal IDs must never reuse tombstoned slots"

    live_mask[hoisted_old_ids] = False
    for rid in hoisted_old_ids.tolist():
        rec = registry[rid]
        registry[rid] = LemmaRecord(
            internal_id=rec.internal_id,
            full_name=rec.full_name,
            paper_id=rec.paper_id,
            import_cone_id=rec.import_cone_id,
            axiom_tier=rec.axiom_tier,
            live=False,
        )

    hoisted_cones = all_cones[duplicate_pairs[:, 0]]
    for offset, iid in enumerate(hoisted_new_ids.tolist()):
        registry[iid] = LemmaRecord(
            internal_id=iid,
            full_name=f"PaperLib.hoisted_shared_lemma_{offset:02d}",
            paper_id="PaperLib",
            import_cone_id=int(hoisted_cones[offset]),
            axiom_tier=int(new_axiom_tier_ids[offset]),
            live=True,
        )

    all_embeddings = np.vstack([all_embeddings, new_paperlib_embeddings])
    all_tiers = np.concatenate([all_tiers, new_axiom_tier_ids])
    all_cones = np.concatenate([all_cones, hoisted_cones])
    live_mask = np.concatenate([live_mask, np.ones(len(hoisted_new_ids), dtype=bool)])

    print(
        f"[Hoisting] Removed {len(hoisted_old_ids)} duplicate lemmas; "
        f"added {len(hoisted_new_ids)} PaperLib lemmas "
        f"(ntotal={len(all_embeddings)}, nlive={int(np.count_nonzero(live_mask))})."
    )

    # -----------------------------------------------------------------------
    # 5. Post-hoisting retrieval + adversarial tombstone & PaperLib self-hit audit
    # -----------------------------------------------------------------------
    adversarial_old_q = all_embeddings[hoisted_old_ids[:4]]
    paperlib_self_q = new_paperlib_embeddings[:4]
    post_queries = np.vstack([adversarial_old_q, paperlib_self_q, goal_embeddings])
    post_clean_labels = np.full(len(post_queries), TIER_AXIOM_CLEAN, dtype=np.int32)

    post_sims, post_indices = index.search(post_queries, k=TOP_K, labels=post_clean_labels)
    post_clean_mask = np.broadcast_to(
        (live_mask & (all_tiers == TIER_AXIOM_CLEAN))[None, :],
        (len(post_queries), len(all_embeddings)),
    )
    assert_cosine_invariants(
        post_sims,
        post_indices,
        expected_elig_counts=np.count_nonzero(post_clean_mask, axis=1),
        allowed_mask_per_query=post_clean_mask,
        k=TOP_K,
    )

    hoisted_old_set = set(hoisted_old_ids.tolist())
    leaked = [int(x) for x in post_indices.ravel().tolist() if x in hoisted_old_set]
    assert not leaked, f"Removed duplicate IDs leaked into search results: {leaked}"

    for qi in range(4):
        assert post_indices[4 + qi, 0] == hoisted_new_ids[qi], (
            f"Expected hoisted PaperLib ID {hoisted_new_ids[qi]} at rank 0, got {post_indices[4 + qi, 0]}"
        )

    post_slice_recall = audit_live_filtered_slice(
        certex_mod=certex_mod,
        all_embeddings=all_embeddings,
        all_tiers=all_tiers,
        live_mask=live_mask,
        queries=post_queries,
        query_tiers=post_clean_labels,
        search_indices=post_indices,
        tier_to_audit=TIER_AXIOM_CLEAN,
    )
    post_full_recall = verify_exact(
        all_embeddings,
        post_queries,
        post_indices,
        k=TOP_K,
        metric="cosine",
        db_labels=all_tiers,
        label=post_clean_labels,
        removed_mask=~live_mask,
    )
    assert post_slice_recall == 1.0
    assert post_full_recall == 1.0

    top_hit = registry[int(post_indices[4, 0])]
    elapsed_s = time.perf_counter() - t0
    print(
        f"[Sample Hoisted Hit] query=4 -> id={top_hit.internal_id}, "
        f"decl={top_hit.full_name}, sim={post_sims[4, 0]:.6f}"
    )
    print(
        f"[Audit Post-Hoist] live_slice_verify(metric='cosine')={post_slice_recall:.4f}, "
        f"verify_exact={post_full_recall:.4f}, tombstoned_leaks=0 (elapsed={elapsed_s:.2f}s)"
    )


if __name__ == "__main__":
    main()
