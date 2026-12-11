#!/usr/bin/env python3
"""Experiment 3: Cross-Paper Lemma Deduplication & Live Hoisting Churn.

Reads ``data/embeddings/lean_corpus.npz`` and ``metadata.json`` and evaluates:
  Phase A — Real Cross-Paper Near-Duplicate Discovery:
    Compares Zarc (exact certified exclusion) vs HNSW (ef=32, 64, 128) in both
    in-traversal filtered and global top-k cross-paper search across cosine
    thresholds tau in [0.85, 0.90, 0.92, 0.95], and exports 5 concrete real
    cross-paper near-duplicate lemma pairs.
  Phase B — Live Hoisting into PaperLib Churn Replay (0% -> 50% cumulative churn):
    Replays 10 iterative hoisting steps (0%, 5%, ..., 50% cumulative churn) on
    ~18,000 active declarations, measuring Filtered Recall@10 vs float64 oracle,
    query latency (ms), deleted-ID leak count (must be 0), and tombstone memory
    overhead for Zarc (FP16 tombstones), HNSW (mark_deleted,
    allow_replace_deleted=False), and HNSW (allow_replace_deleted=True).

Writes results in the exact schema expected by ``scripts/plot_results.py`` to
``results/exp3_dedup_hoisting.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zarc_lean.baselines import (  # noqa: E402
    ExactFloat64Oracle,
    HNSWFilteredIndex,
    duplicate_pair_recall,
    latency_summary,
    recall_at_k,
)
from zarc_lean.certex_backend import ZarcIndex  # noqa: E402
from zarc_lean.lean_parser import parse_lean_file  # noqa: E402

THRESHOLDS: tuple[float, ...] = (0.85, 0.90, 0.92, 0.95)
HNSW_EF_VALUES: tuple[int, ...] = (32, 64, 128)
CHURN_STEPS: int = 10
CHURN_STEP_FRAC: float = 0.05

_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
_SIG_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|[0-9]+|[^\sA-Za-z0-9_]")
_BOILERPLATE_SHORT_NAMES = frozenset(
    {"main", "hello", "test", "example", "aux", "foo", "bar", "dummy", "tmp"}
)

_DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("algebra", ("algebra", "group", "ring", "field", "monoid", "module", "polynomial")),
    ("analysis", ("analysis", "calculus", "deriv", "normed", "banach", "hilbert", "limit")),
    ("topology", ("topology", "topological", "compact", "continuous", "metric", "open")),
    ("measure", ("measure", "integral", "borel", "lebesgue", "measurable")),
    ("number_theory", ("numbertheory", "prime", "padic", "modular", "zmod", "divisib")),
    ("linear_algebra", ("linearalgebra", "matrix", "tensor", "eigen", "basis", "vector")),
    ("combinatorics", ("combinatorics", "graph", "finset", "fintype", "simplegraph", "perm")),
    ("probability", ("probability", "condexp", "martingale", "indep", "stochastic")),
    ("category", ("category", "functor", "monad", "sheaf", "adjunction", "colimit")),
    ("geometry", ("geometry", "manifold", "euclidean", "convex", "affine", "innerproduct")),
    ("order", ("order", "lattice", "filter", "galois", "complete", "monotone")),
)


@dataclass(frozen=True)
class DeclRecord:
    """Normalized metadata record for one Lean 4 declaration in the corpus."""

    idx: int
    full_name: str
    short_name: str
    namespace: str
    kind: str
    signature: str
    imports: tuple[str, ...]
    file_path: str
    paper_id: str
    library_kind: str
    axiom_tier: int
    uses_sorry: bool
    sig_len_chars: int = 0
    topic: str = ""
    module_name: str = ""

    @property
    def is_axiom_clean(self) -> bool:
        return self.axiom_tier == 0 and not self.uses_sorry


class _SignatureResolver:
    """Lazily resolve Lean 4 signatures from raw `.lean` files when omitted from metadata.json."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self._raw_2021_dir = repo_root / "data" / "raw" / "formal-papers-2021"
        self._raw_paperlib_root = repo_root / "data" / "raw" / "formal-papers"
        self._file_cache: dict[tuple[str, str], dict[str, str]] = {}

    def get(self, rec: DeclRecord) -> str:
        if rec.signature:
            return rec.signature
        if not rec.file_path:
            return ""
        cache_key = (rec.library_kind, rec.file_path)
        sig_map = self._file_cache.get(cache_key)
        if sig_map is None:
            sig_map = {}
            root = self._raw_paperlib_root if rec.library_kind == "paperlib" else self._raw_2021_dir
            lean_path = root / rec.file_path
            if lean_path.is_file():
                try:
                    parsed = parse_lean_file(lean_path, root=root, library_kind=rec.library_kind)
                    for d in parsed:
                        if d.full_name and d.signature:
                            sig_map.setdefault(d.full_name, d.signature)
                        if d.short_name and d.signature:
                            sig_map.setdefault(f"__short__:{d.short_name}", d.signature)
                except Exception:
                    sig_map = {}
            self._file_cache[cache_key] = sig_map
        return sig_map.get(rec.full_name) or sig_map.get(f"__short__:{rec.short_name}", "")


class _ReplaceAwareHNSWIndex(HNSWFilteredIndex):
    """HNSWFilteredIndex that activates ``replace_deleted=True`` on insertion."""

    def __init__(
        self,
        space: str = "cosine",
        random_seed: int = 100,
        num_threads: int = -1,
    ) -> None:
        super().__init__(space=space, random_seed=random_seed, num_threads=num_threads)
        self._unreclaimed_tombstones: int = 0

    def build(self, *args: Any, **kwargs: Any) -> _ReplaceAwareHNSWIndex:
        super().build(*args, **kwargs)
        self._unreclaimed_tombstones = 0
        return self

    def mark_deleted(self, ids: Any) -> None:
        before = len(self._deleted_ids)
        super().mark_deleted(ids)
        self._unreclaimed_tombstones += len(self._deleted_ids) - before

    def add_items(
        self,
        vectors: Any,
        ids: Any | None = None,
        labels: Any | None = None,
    ) -> None:
        if not self.allow_replace_deleted:
            super().add_items(vectors, ids=ids, labels=labels)
            return

        idx = self._require_built()
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs[np.newaxis, :]
        vecs = np.ascontiguousarray(vecs)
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
        reclaimed = min(unseen_count, self._unreclaimed_tombstones)
        needed = idx.get_current_count() + max(0, unseen_count - reclaimed)
        if needed > idx.get_max_elements():
            idx.resize_index(max(needed, idx.get_max_elements() * 2))

        # Single-threaded replacement avoids hnswlib concurrent replace_deleted races.
        idx.add_items(vecs, new_ids, num_threads=1, replace_deleted=True)
        self._unreclaimed_tombstones -= reclaimed
        for item_id, lbl in zip(id_list, new_labels.tolist(), strict=True):
            self._id_to_label[item_id] = int(lbl)
            self._active_ids.add(item_id)
            self._deleted_ids.discard(item_id)
        self._next_id = max(self._next_id, max(id_list) + 1)

    @property
    def hnsw_tombstone_slots(self) -> int:
        return self._unreclaimed_tombstones


def _normalize_rows_f64(vecs: np.ndarray) -> np.ndarray:
    x64 = np.asarray(vecs, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(norms > 0.0, x64 / safe, 0.0)


def _derive_paper_id(raw_pid: str, file_path: str, library_kind: str) -> str:
    pid = raw_pid.strip()
    if pid:
        return pid
    m = _ARXIV_RE.search(file_path)
    if m:
        return m.group(1)
    if library_kind == "paperlib":
        return "PaperLib"
    if file_path:
        parts = Path(file_path).parts
        return parts[0] if len(parts) > 1 else Path(file_path).stem
    return ""


def _load_corpus(data_dir: Path) -> tuple[np.ndarray, list[DeclRecord]]:
    """Load corpus embeddings and metadata records from ``lean_corpus.npz`` & ``metadata.json``."""
    npz_path = data_dir / "lean_corpus.npz"
    meta_path = data_dir / "metadata.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing embeddings file: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with np.load(npz_path, allow_pickle=False) as npz:
        emb_key = None
        for candidate in ("embeddings", "corpus_embeddings", "doc_embeddings", "vectors", "X", "arr_0"):
            if candidate in npz.files:
                emb_key = candidate
                break
        if emb_key is None:
            if len(npz.files) == 1:
                emb_key = npz.files[0]
            else:
                raise KeyError(f"Could not infer embedding array key from {npz.files}")
        embeddings = np.asarray(npz[emb_key], dtype=np.float64)
        npz_sig_len: np.ndarray | None = None
        for len_key in ("sig_len_chars", "signature_len_chars", "sig_lengths"):
            if len_key in npz.files:
                arr = np.asarray(npz[len_key], dtype=np.int64)
                if arr.ndim == 1 and arr.shape[0] == embeddings.shape[0]:
                    npz_sig_len = arr
                    break

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {embeddings.shape}")

    with meta_path.open("r", encoding="utf-8") as fh:
        raw_meta = json.load(fh)

    if isinstance(raw_meta, dict):
        raw_list = None
        for key in ("declarations", "records", "items", "metadata", "docs", "corpus"):
            if isinstance(raw_meta.get(key), list):
                raw_list = raw_meta[key]
                break
        if raw_list is None:
            raise KeyError(f"Could not locate declaration list in metadata dict keys {list(raw_meta)}")
    elif isinstance(raw_meta, list):
        raw_list = raw_meta
    else:
        raise TypeError(f"Unsupported metadata.json top-level type: {type(raw_meta).__name__}")

    if len(raw_list) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata count ({len(raw_list)}) != embedding rows ({embeddings.shape[0]})"
        )

    records: list[DeclRecord] = []
    for i, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise TypeError(f"Metadata row {i} must be a dict, got {type(item).__name__}")
        full_name = str(item.get("full_name") or item.get("name") or item.get("decl_name") or f"decl_{i}")
        short_name = str(item.get("short_name") or full_name.rsplit(".", 1)[-1])
        namespace = str(item.get("namespace") or "")
        kind = str(item.get("kind") or "lemma")
        signature = str(item.get("signature") or item.get("type") or item.get("type_sig") or "")
        imports_raw = item.get("imports") or ()
        imports = tuple(str(x) for x in imports_raw) if isinstance(imports_raw, (list, tuple)) else ()
        file_path = str(item.get("file_path") or "")
        library_kind = str(item.get("library_kind") or "paper")
        paper_id = _derive_paper_id(str(item.get("paper_id") or ""), file_path, library_kind)
        axiom_tier = int(item.get("axiom_tier", 0))
        uses_sorry = bool(item.get("uses_sorry", False))
        sig_len_raw = item.get("sig_len_chars")
        if sig_len_raw is not None:
            sig_len_chars = int(sig_len_raw)
        elif npz_sig_len is not None:
            sig_len_chars = int(npz_sig_len[i])
        else:
            sig_len_chars = len(signature.strip())
        topic = str(item.get("topic") or "")
        module_name = str(item.get("module_name") or "")
        records.append(
            DeclRecord(
                idx=i,
                full_name=full_name,
                short_name=short_name,
                namespace=namespace,
                kind=kind,
                signature=signature,
                imports=imports,
                file_path=file_path,
                paper_id=paper_id,
                library_kind=library_kind,
                axiom_tier=axiom_tier,
                uses_sorry=uses_sorry,
                sig_len_chars=sig_len_chars,
                topic=topic,
                module_name=module_name,
            )
        )

    return embeddings, records


def _normalized_sig_tokens(signature: str) -> set[str]:
    """Tokenize a Lean signature and strip single-letter local binder identifiers."""
    tokens: set[str] = set()
    for tok in _SIG_TOKEN_RE.findall(signature):
        low = tok.lower()
        # Drop single-character ASCII variable names to reduce alpha-renaming noise.
        if len(low) == 1 and "a" <= low <= "z":
            continue
        tokens.add(low)
    return tokens


def _signature_token_jaccard(sig_a: str, sig_b: str) -> float:
    toks_a = _normalized_sig_tokens(sig_a)
    toks_b = _normalized_sig_tokens(sig_b)
    if not toks_a and not toks_b:
        return 0.0
    union = toks_a | toks_b
    return len(toks_a & toks_b) / len(union) if union else 0.0


def _is_boilerplate_decl(decl: DeclRecord) -> bool:
    sig_len = decl.sig_len_chars if decl.sig_len_chars > 0 else len(decl.signature.strip())
    if sig_len < 40:
        return True
    if decl.short_name.lower() in _BOILERPLATE_SHORT_NAMES:
        return True
    return False


def _is_boilerplate_pair(
    a: DeclRecord,
    b: DeclRecord,
    sig_resolver: _SignatureResolver | None = None,
) -> bool:
    if a.paper_id == b.paper_id:
        return True
    if a.full_name == b.full_name:
        return True
    if a.short_name == b.short_name:
        sig_a = sig_resolver.get(a) if sig_resolver is not None else a.signature
        sig_b = sig_resolver.get(b) if sig_resolver is not None else b.signature
        if (
            sig_a.strip()
            and sig_b.strip()
            and " ".join(sig_a.split()) == " ".join(sig_b.split())
        ):
            return True
    return False


def _select_stratified_queries(
    paper_records: list[DeclRecord],
    n_queries: int,
    rng: np.random.Generator,
) -> list[int]:
    """Select stratified non-trivial helper lemmas from formal-papers-2021 across papers."""
    def _eligible(r: DeclRecord, kinds: set[str], prefer_2021: bool) -> bool:
        if _is_boilerplate_decl(r) or not r.paper_id or r.kind not in kinds:
            return False
        if prefer_2021 and "formal-papers-2021" in r.file_path:
            return True
        if prefer_2021 and _ARXIV_RE.search(r.paper_id):
            return True
        return not prefer_2021

    cand_pos = [pos for pos, r in enumerate(paper_records) if _eligible(r, {"lemma"}, prefer_2021=True)]
    if len(cand_pos) < n_queries:
        cand_pos = [pos for pos, r in enumerate(paper_records) if _eligible(r, {"lemma", "theorem"}, prefer_2021=True)]
    if len(cand_pos) < n_queries:
        cand_pos = [pos for pos, r in enumerate(paper_records) if _eligible(r, {"lemma", "theorem"}, prefer_2021=False)]
    if not cand_pos:
        raise RuntimeError("No eligible non-trivial paper helper lemmas found for Phase A.")

    by_paper: dict[str, list[int]] = {}
    for pos in cand_pos:
        by_paper.setdefault(paper_records[pos].paper_id, []).append(pos)

    paper_keys = list(by_paper.keys())
    rng.shuffle(paper_keys)
    for k in paper_keys:
        rng.shuffle(by_paper[k])

    target = min(n_queries, len(cand_pos))
    selected: list[int] = []
    while len(selected) < target:
        progressed = False
        for pk in paper_keys:
            bucket = by_paper[pk]
            if bucket:
                selected.append(bucket.pop())
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
    return selected


def _evaluate_cross_paper_candidates(
    query_positions: list[int],
    cand_id_matrix: np.ndarray,
    paper_vecs_unit: np.ndarray,
    paper_records: list[DeclRecord],
    thresholds: tuple[float, ...],
    sig_resolver: _SignatureResolver | None = None,
) -> tuple[dict[float, set[tuple[int, int]]], dict[tuple[int, int], float]]:
    """Convert retrieved IDs into thresholded cross-paper pair sets and cosine map."""
    pairs_by_tau: dict[float, set[tuple[int, int]]] = {t: set() for t in thresholds}
    pair_cos_map: dict[tuple[int, int], float] = {}

    for qi, q_pos in enumerate(query_positions):
        q_rec = paper_records[q_pos]
        q_vec = paper_vecs_unit[q_pos]
        for cid_raw in cand_id_matrix[qi].tolist():
            cid = int(cid_raw)
            if cid < 0 or cid == q_pos or cid >= len(paper_records):
                continue
            c_rec = paper_records[cid]
            if _is_boilerplate_pair(q_rec, c_rec, sig_resolver=sig_resolver):
                continue
            cos_sim = float(np.dot(q_vec, paper_vecs_unit[cid]))
            key = (q_pos, cid) if q_pos < cid else (cid, q_pos)
            pair_cos_map[key] = cos_sim
            for tau in thresholds:
                if cos_sim >= tau:
                    pairs_by_tau[tau].add(key)

    return pairs_by_tau, pair_cos_map


def _select_concrete_examples(
    exact_pairs_all: set[tuple[int, int]],
    pair_cos_map: dict[tuple[int, int], float],
    paper_records: list[DeclRecord],
    zarc_pairs: set[tuple[int, int]],
    hnsw_filt_ef64_pairs: set[tuple[int, int]],
    hnsw_glob_ef64_pairs: set[tuple[int, int]],
    n_examples: int = 5,
    sig_resolver: _SignatureResolver | None = None,
) -> list[dict[str, Any]]:
    """Pick 5 diverse, real cross-paper near-duplicate lemma pairs for the blog."""
    scored: list[tuple[tuple[int, int, float, float], tuple[int, int]]] = []
    for a_pos, b_pos in exact_pairs_all:
        rec_a = paper_records[a_pos]
        rec_b = paper_records[b_pos]
        sig_a = sig_resolver.get(rec_a) if sig_resolver is not None else rec_a.signature
        sig_b = sig_resolver.get(rec_b) if sig_resolver is not None else rec_b.signature
        cos_sim = pair_cos_map[(a_pos, b_pos)]
        tok_overlap = _signature_token_jaccard(sig_a, sig_b)
        is_arxiv = int(bool(_ARXIV_RE.search(rec_a.paper_id) and _ARXIV_RE.search(rec_b.paper_id)))
        missed_by_hnsw = int(
            (a_pos, b_pos) not in hnsw_glob_ef64_pairs or (a_pos, b_pos) not in hnsw_filt_ef64_pairs
        )
        # Prefer authentic arXiv pairs with strong semantic similarity and readable signatures.
        score = (is_arxiv, missed_by_hnsw, round(cos_sim, 4), tok_overlap)
        scored.append((score, (a_pos, b_pos)))

    scored.sort(key=lambda item: item[0], reverse=True)

    chosen: list[dict[str, Any]] = []
    used_paper_pairs: set[tuple[str, str]] = set()
    used_decls: set[int] = set()
    for _, (a_pos, b_pos) in scored:
        rec_a = paper_records[a_pos]
        rec_b = paper_records[b_pos]
        pp_key = tuple(sorted((rec_a.paper_id, rec_b.paper_id)))
        if pp_key in used_paper_pairs or a_pos in used_decls or b_pos in used_decls:
            continue
        used_paper_pairs.add(pp_key)
        used_decls.update((a_pos, b_pos))
        sig_a = sig_resolver.get(rec_a) if sig_resolver is not None else rec_a.signature
        sig_b = sig_resolver.get(rec_b) if sig_resolver is not None else rec_b.signature
        cos_sim = pair_cos_map[(a_pos, b_pos)]
        tok_overlap = _signature_token_jaccard(sig_a, sig_b)
        chosen.append(
            {
                "rank": len(chosen) + 1,
                "cosine_similarity": round(cos_sim, 6),
                "signature_token_overlap": round(tok_overlap, 6),
                "paper_a_id": rec_a.paper_id,
                "paper_b_id": rec_b.paper_id,
                "decl_a_full_name": rec_a.full_name,
                "decl_b_full_name": rec_b.full_name,
                "decl_a_short_name": rec_a.short_name,
                "decl_b_short_name": rec_b.short_name,
                "decl_a_kind": rec_a.kind,
                "decl_b_kind": rec_b.kind,
                "decl_a_signature": sig_a,
                "decl_b_signature": sig_b,
                "decl_a_file_path": rec_a.file_path,
                "decl_b_file_path": rec_b.file_path,
                "found_by_zarc": (a_pos, b_pos) in zarc_pairs,
                "found_by_hnsw_filtered_ef64": (a_pos, b_pos) in hnsw_filt_ef64_pairs,
                "found_by_hnsw_global_ef64": (a_pos, b_pos) in hnsw_glob_ef64_pairs,
            }
        )
        if len(chosen) >= n_examples:
            break
    return chosen


def run_phase_a(
    embeddings: np.ndarray,
    records: list[DeclRecord],
    backend: str,
    n_queries: int,
    dedup_k: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Phase A: Cross-Paper Near-Duplicate Discovery on formal-papers-2021."""
    rng = np.random.default_rng(seed)
    sig_resolver = _SignatureResolver(REPO_ROOT)

    paper_indices = [
        r.idx for r in records if r.library_kind == "paper" and r.paper_id and not _is_boilerplate_decl(r)
    ]
    if len(paper_indices) < 200:
        raise RuntimeError(
            f"Too few non-trivial paper declarations ({len(paper_indices)}) for Phase A."
        )

    paper_records = [records[i] for i in paper_indices]
    paper_vecs_f64 = np.ascontiguousarray(embeddings[paper_indices], dtype=np.float64)
    paper_vecs_f32 = np.ascontiguousarray(paper_vecs_f64, dtype=np.float32)
    paper_vecs_unit = _normalize_rows_f64(paper_vecs_f64)

    unique_papers = sorted({r.paper_id for r in paper_records})
    paper_to_int = {pid: idx for idx, pid in enumerate(unique_papers)}
    paper_labels = np.asarray([paper_to_int[r.paper_id] for r in paper_records], dtype=np.int64)
    all_paper_codes = set(range(len(unique_papers)))

    query_positions = _select_stratified_queries(paper_records, n_queries=n_queries, rng=rng)
    q_vecs_f64 = paper_vecs_f64[query_positions]
    q_vecs_f32 = paper_vecs_f32[query_positions]
    per_query_allowed = [all_paper_codes - {int(paper_labels[pos])} for pos in query_positions]

    # Build Oracle, Zarc, and HNSW over the paper corpus.
    oracle = ExactFloat64Oracle("cosine").build(paper_vecs_f64, labels=paper_labels)

    zarc_idx = ZarcIndex(
        dim=paper_vecs_f64.shape[1],
        metric="cosine",
        backend=backend,
        partition_labels=True,
        seed=seed,
    )
    zarc_idx.add(paper_vecs_f64, labels=paper_labels)

    hnsw_idx = HNSWFilteredIndex("cosine", random_seed=seed, num_threads=-1).build(
        paper_vecs_f32, labels=paper_labels, M=16, ef_construction=200
    )

    # Exact top-k cross-paper oracle ground truth.
    oracle_ids, _ = oracle.search_filtered(
        q_vecs_f64, k=dedup_k, allowed_labels=per_query_allowed
    )
    exact_pairs_by_tau, pair_cos_map = _evaluate_cross_paper_candidates(
        query_positions, oracle_ids, paper_vecs_unit, paper_records, THRESHOLDS, sig_resolver=sig_resolver
    )

    # Zarc exact filtered cross-paper search.
    t0 = time.perf_counter()
    _, zarc_ids = zarc_idx.search(q_vecs_f64, k=dedup_k, allowed_labels=per_query_allowed)
    zarc_ms_per_q = ((time.perf_counter() - t0) * 1000.0) / max(1, len(query_positions))
    zarc_pairs_by_tau, _ = _evaluate_cross_paper_candidates(
        query_positions, zarc_ids, paper_vecs_unit, paper_records, THRESHOLDS, sig_resolver=sig_resolver
    )

    # HNSW filtered (in-traversal callback) and global top-k (oversample=1) across ef in {32, 64, 128}.
    method_pairs: dict[str, dict[float, set[tuple[int, int]]]] = {"zarc_exact": zarc_pairs_by_tau}
    method_latency: dict[str, float] = {"zarc_exact": zarc_ms_per_q}

    for ef in HNSW_EF_VALUES:
        t0 = time.perf_counter()
        filt_ids, _ = hnsw_idx.search_filtered(
            q_vecs_f32,
            k=dedup_k,
            allowed_labels=per_query_allowed,
            ef_search=ef,
            mode="filter_callback",
        )
        filt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(query_positions))
        filt_pairs, _ = _evaluate_cross_paper_candidates(
            query_positions, filt_ids, paper_vecs_unit, paper_records, THRESHOLDS, sig_resolver=sig_resolver
        )
        key_filt = f"hnsw_in_traversal_ef{ef}"
        method_pairs[key_filt] = filt_pairs
        method_latency[key_filt] = filt_ms

        t0 = time.perf_counter()
        glob_ids, _ = hnsw_idx.search_filtered(
            q_vecs_f32,
            k=dedup_k,
            allowed_labels=per_query_allowed,
            ef_search=ef,
            mode="post_filter",
            oversample=1,
        )
        glob_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(query_positions))
        glob_pairs, _ = _evaluate_cross_paper_candidates(
            query_positions, glob_ids, paper_vecs_unit, paper_records, THRESHOLDS, sig_resolver=sig_resolver
        )
        key_glob = f"hnsw_post_filter_ef{ef}"
        method_pairs[key_glob] = glob_pairs
        method_latency[key_glob] = glob_ms

    dedup_discovery: list[dict[str, Any]] = []
    for tau in THRESHOLDS:
        exact_set = exact_pairs_by_tau[tau]
        overlaps = [
            _signature_token_jaccard(
                sig_resolver.get(paper_records[a]),
                sig_resolver.get(paper_records[b]),
            )
            for a, b in exact_set
        ]
        methods_entry: dict[str, dict[str, Any]] = {}
        for mkey, pmap in method_pairs.items():
            found_set = pmap[tau]
            methods_entry[mkey] = {
                "recall": round(duplicate_pair_recall(exact_set, found_set), 6),
                "n_found_pairs": len(exact_set & found_set),
                "latency_ms_per_query": round(method_latency[mkey], 4),
            }
        dedup_discovery.append(
            {
                "label": f"τ ≥ {tau:.2f}",
                "threshold": tau,
                "n_queries": len(query_positions),
                "n_exact_pairs": len(exact_set),
                "mean_sig_token_overlap": round(float(np.mean(overlaps)) if overlaps else 0.0, 4),
                "methods": methods_entry,
            }
        )

    min_tau = THRESHOLDS[0]
    examples = _select_concrete_examples(
        exact_pairs_all=exact_pairs_by_tau[min_tau],
        pair_cos_map=pair_cos_map,
        paper_records=paper_records,
        zarc_pairs=method_pairs["zarc_exact"][min_tau],
        hnsw_filt_ef64_pairs=method_pairs["hnsw_in_traversal_ef64"][min_tau],
        hnsw_glob_ef64_pairs=method_pairs["hnsw_post_filter_ef64"][min_tau],
        n_examples=5,
        sig_resolver=sig_resolver,
    )

    summary = {
        "n_paper_corpus": len(paper_records),
        "n_unique_papers": len(unique_papers),
        "n_queries": len(query_positions),
        "dedup_k": dedup_k,
        "zarc_backend": zarc_idx.backend,
    }
    return dedup_discovery, examples, summary


def _infer_domain_bucket(rec: DeclRecord) -> int:
    """Assign a balanced deterministic domain bucket ID in [0, 14] for filtering."""
    haystack = " ".join(
        [
            rec.topic,
            rec.module_name,
            rec.namespace,
            rec.full_name,
            " ".join(rec.imports),
            rec.signature[:120],
            rec.file_path,
        ]
    ).lower()
    for bucket_id, (_, keywords) in enumerate(_DOMAIN_RULES):
        if any(kw in haystack for kw in keywords):
            return bucket_id
    # Sub-shard fallback declarations across 4 buckets to keep selectivity ~6-10%.
    pid = rec.paper_id or rec.file_path or rec.full_name
    return len(_DOMAIN_RULES) + (zlib.crc32(pid.encode("utf-8")) % 4)


def _churn_label(domain: int, library_kind: str, is_clean: bool) -> int:
    if not is_clean:
        return 200 + domain
    if library_kind == "paperlib":
        return 100 + domain
    return domain


def _measure_hnsw_node_bytes(dim: int, m_param: int) -> int:
    # hnswlib: float32 vector + level-0 links (2*M*4) + linklist header (4) + label (8) + avg upper links (~M*4)
    return int(dim * 4 + (2 * m_param + 1) * 4 + 8 + m_param * 4)


def _count_deleted_leaks(pred_ids: np.ndarray, removed_set: set[int]) -> int:
    if not removed_set:
        return 0
    return int(sum(1 for x in pred_ids.ravel().tolist() if int(x) >= 0 and int(x) in removed_set))


def run_phase_b(
    embeddings: np.ndarray,
    records: list[DeclRecord],
    backend: str,
    corpus_size: int,
    n_eval_queries: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Phase B: Live Hoisting into PaperLib Churn Replay (0% -> 50% cumulative churn)."""
    rng = np.random.default_rng(seed + 101)
    n_total = len(records)
    dim = int(embeddings.shape[1])

    # Reserve held-out evaluation queries (axiom-clean theorems/lemmas with len >= 40).
    clean_theorems = [
        r.idx
        for r in records
        if r.library_kind == "paper"
        and r.is_axiom_clean
        and r.kind in {"lemma", "theorem"}
        and not _is_boilerplate_decl(r)
    ]
    if len(clean_theorems) < n_eval_queries:
        clean_theorems = [r.idx for r in records if r.kind in {"lemma", "theorem"}]
    rng.shuffle(clean_theorems)
    eval_query_orig_ids = clean_theorems[: min(n_eval_queries, len(clean_theorems))]
    eval_set = set(eval_query_orig_ids)

    # Build initial active corpus of ~15k-20k declarations (all paperlib + sampled papers).
    paperlib_pool = [r.idx for r in records if r.library_kind == "paperlib" and r.idx not in eval_set]
    paper_pool = [r.idx for r in records if r.library_kind != "paperlib" and r.idx not in eval_set]
    rng.shuffle(paper_pool)

    target_n = min(corpus_size, len(paperlib_pool) + len(paper_pool))
    init_orig_ids = (paperlib_pool + paper_pool)[:target_n]
    n_init = len(init_orig_ids)
    if n_init < 1000:
        raise RuntimeError(f"Insufficient declarations ({n_init}) for Phase B churn replay.")

    init_vecs_f64 = np.ascontiguousarray(embeddings[init_orig_ids], dtype=np.float64)
    init_vecs_f32 = np.ascontiguousarray(init_vecs_f64, dtype=np.float32)
    init_ids = np.arange(n_init, dtype=np.int64)

    init_domains = np.asarray([_infer_domain_bucket(records[i]) for i in init_orig_ids], dtype=np.int64)
    init_labels = np.asarray(
        [
            _churn_label(int(dom), records[orig_i].library_kind, records[orig_i].is_axiom_clean)
            for dom, orig_i in zip(init_domains.tolist(), init_orig_ids, strict=True)
        ],
        dtype=np.int64,
    )

    eval_queries_f64 = np.ascontiguousarray(embeddings[eval_query_orig_ids], dtype=np.float64)
    eval_queries_f32 = np.ascontiguousarray(eval_queries_f64, dtype=np.float32)
    eval_domains = [_infer_domain_bucket(records[i]) for i in eval_query_orig_ids]
    eval_allowed_labels = [{d, 100 + d} for d in eval_domains]

    # Select 50% of initial corpus (preferring per-paper lemmas) to hoist across 10 steps.
    paper_slots = [slot for slot, orig_i in enumerate(init_orig_ids) if records[orig_i].library_kind != "paperlib"]
    if len(paper_slots) < int(0.5 * n_init):
        extra = [slot for slot in range(n_init) if slot not in set(paper_slots)]
        paper_slots.extend(extra)
    rng.shuffle(paper_slots)

    step_batch_size = max(1, int(round(CHURN_STEP_FRAC * n_init)))
    max_removable = min(len(paper_slots), step_batch_size * CHURN_STEPS)
    hoist_slots = paper_slots[:max_removable]

    # Build all 4 systems identically at 0% churn.
    m_hnsw = 16
    ef_eval = 64
    hnsw_node_bytes = _measure_hnsw_node_bytes(dim, m_hnsw)

    oracle = ExactFloat64Oracle("cosine").build(init_vecs_f64, labels=init_labels, ids=init_ids)
    zarc_idx = ZarcIndex(
        dim=dim,
        metric="cosine",
        backend=backend,
        partition_labels=True,
        seed=seed,
    )
    zarc_idx.add(init_vecs_f64, labels=init_labels, ids=init_ids)

    hnsw_tomb = _ReplaceAwareHNSWIndex("cosine", random_seed=seed, num_threads=-1).build(
        init_vecs_f32, labels=init_labels, ids=init_ids, M=m_hnsw, ef_construction=200,
        allow_replace_deleted=False,
    )
    hnsw_repl = _ReplaceAwareHNSWIndex("cosine", random_seed=seed, num_threads=-1).build(
        init_vecs_f32, labels=init_labels, ids=init_ids, M=m_hnsw, ef_construction=200,
        allow_replace_deleted=True,
    )

    removed_ids_set: set[int] = set()
    next_hoisted_id = n_init
    checkpoints: list[dict[str, Any]] = []

    for step in range(CHURN_STEPS + 1):
        if step > 0:
            s_start = (step - 1) * step_batch_size
            s_end = min(step * step_batch_size, len(hoist_slots))
            batch_old_ids = np.asarray(hoist_slots[s_start:s_end], dtype=np.int64)
            if batch_old_ids.size > 0:
                removed_ids_set.update(int(x) for x in batch_old_ids.tolist())

                # Hoist refactored lemmas into PaperLib with updated axiom-clean labels (100 + domain).
                n_batch = int(batch_old_ids.size)
                jitter = rng.normal(scale=0.015, size=(n_batch, dim))
                hoisted_vecs_f64 = _normalize_rows_f64(
                    _normalize_rows_f64(init_vecs_f64[batch_old_ids]) + jitter
                )
                hoisted_vecs_f32 = np.ascontiguousarray(hoisted_vecs_f64, dtype=np.float32)
                hoisted_ids = np.arange(next_hoisted_id, next_hoisted_id + n_batch, dtype=np.int64)
                next_hoisted_id += n_batch
                hoisted_labels = np.asarray(
                    [100 + int(init_domains[int(old_id)]) for old_id in batch_old_ids.tolist()],
                    dtype=np.int64,
                )

                oracle.mark_deleted(batch_old_ids)
                oracle.add_items(hoisted_vecs_f64, ids=hoisted_ids, labels=hoisted_labels)

                zarc_idx.remove(batch_old_ids)
                zarc_idx.add(hoisted_vecs_f64, labels=hoisted_labels, ids=hoisted_ids)

                hnsw_tomb.mark_deleted(batch_old_ids)
                hnsw_tomb.add_items(hoisted_vecs_f32, ids=hoisted_ids, labels=hoisted_labels)

                hnsw_repl.mark_deleted(batch_old_ids)
                hnsw_repl.add_items(hoisted_vecs_f32, ids=hoisted_ids, labels=hoisted_labels)

        oracle_ids, _ = oracle.search_filtered(
            eval_queries_f64, k=10, allowed_labels=eval_allowed_labels
        )

        # Evaluate Zarc (both batched throughput and per-query latency).
        t_batch0 = time.perf_counter()
        _, zarc_pred = zarc_idx.search(
            eval_queries_f64, k=10, allowed_labels=eval_allowed_labels
        )
        zarc_batch_ms_per_q = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, len(eval_queries_f64))
        zarc_idx.search(eval_queries_f64[0:1], k=10, allowed_labels=[eval_allowed_labels[0]])
        zarc_q_times: list[float] = []
        for qi in range(len(eval_queries_f64)):
            t_q0 = time.perf_counter()
            zarc_idx.search(eval_queries_f64[qi : qi + 1], k=10, allowed_labels=[eval_allowed_labels[qi]])
            zarc_q_times.append((time.perf_counter() - t_q0) * 1000.0)
        zarc_lat = latency_summary(zarc_q_times)

        def _eval_hnsw(idx_obj: _ReplaceAwareHNSWIndex) -> tuple[np.ndarray, dict[str, float]]:
            q_times: list[float] = []
            preds: list[np.ndarray] = []
            # Warmup 1 query
            idx_obj.search_filtered(
                eval_queries_f32[0:1],
                k=10,
                allowed_labels=[eval_allowed_labels[0]],
                ef_search=ef_eval,
                mode="filter_callback",
            )
            for qi in range(len(eval_queries_f32)):
                t_q0 = time.perf_counter()
                ids_q, _ = idx_obj.search_filtered(
                    eval_queries_f32[qi : qi + 1],
                    k=10,
                    allowed_labels=[eval_allowed_labels[qi]],
                    ef_search=ef_eval,
                    mode="filter_callback",
                )
                q_times.append((time.perf_counter() - t_q0) * 1000.0)
                preds.append(ids_q[0])
            return np.vstack(preds), latency_summary(q_times)

        tomb_pred, tomb_lat = _eval_hnsw(hnsw_tomb)
        repl_pred, repl_lat = _eval_hnsw(hnsw_repl)

        zarc_tombstones = zarc_idx.n_total - zarc_idx.n_live
        zarc_tomb_bytes = int(zarc_tombstones * zarc_idx.padded_width * 2)  # FP16 screening rows
        zarc_total_bytes = int(zarc_idx.n_total * zarc_idx.padded_width * 2)

        tomb_slots = hnsw_tomb.hnsw_tombstone_slots
        tomb_bytes = int(tomb_slots * hnsw_node_bytes)
        tomb_total_bytes = int(hnsw_tomb.total_count * hnsw_node_bytes)

        repl_slots = hnsw_repl.hnsw_tombstone_slots
        repl_bytes = int(repl_slots * hnsw_node_bytes)
        repl_total_bytes = int(hnsw_repl.total_count * hnsw_node_bytes)

        churn_pct = int(round((len(removed_ids_set) / n_init) * 100.0))
        ckpt = {
            "churn_pct": churn_pct,
            "step": step,
            "n_removed_cumulative": len(removed_ids_set),
            "n_added_cumulative": next_hoisted_id - n_init,
            "n_active_corpus": oracle.active_count,
            "n_eval_queries": len(eval_queries_f64),
            "methods": {
                "zarc_exact": {
                    "recall_at_10": round(recall_at_k(zarc_pred, oracle_ids, k=10), 6),
                    "latency_ms": round(zarc_lat["mean"], 4),
                    "latency_p50_ms": round(zarc_lat["p50"], 4),
                    "latency_p95_ms": round(zarc_lat["p95"], 4),
                    "latency_p99_ms": round(zarc_lat["p99"], 4),
                    "batch_latency_ms_per_query": round(zarc_batch_ms_per_q, 4),
                    "deleted_id_leaks": _count_deleted_leaks(zarc_pred, removed_ids_set),
                    "tombstone_count": int(zarc_tombstones),
                    "active_count": int(zarc_idx.n_live),
                    "total_count": int(zarc_idx.n_total),
                    "tombstone_memory_bytes": zarc_tomb_bytes,
                    "tombstone_overhead_mb": round(zarc_tomb_bytes / (1024.0 * 1024.0), 4),
                    "tombstone_overhead_pct": round(
                        (zarc_tomb_bytes / zarc_total_bytes * 100.0) if zarc_total_bytes else 0.0, 2
                    ),
                },
                "hnsw_tombstone_ef64": {
                    "recall_at_10": round(recall_at_k(tomb_pred, oracle_ids, k=10), 6),
                    "latency_ms": round(tomb_lat["mean"], 4),
                    "latency_p50_ms": round(tomb_lat["p50"], 4),
                    "latency_p95_ms": round(tomb_lat["p95"], 4),
                    "latency_p99_ms": round(tomb_lat["p99"], 4),
                    "deleted_id_leaks": _count_deleted_leaks(tomb_pred, removed_ids_set),
                    "tombstone_count": int(tomb_slots),
                    "active_count": int(hnsw_tomb.active_count),
                    "total_count": int(hnsw_tomb.total_count),
                    "tombstone_memory_bytes": tomb_bytes,
                    "tombstone_overhead_mb": round(tomb_bytes / (1024.0 * 1024.0), 4),
                    "tombstone_overhead_pct": round(
                        (tomb_bytes / tomb_total_bytes * 100.0) if tomb_total_bytes else 0.0, 2
                    ),
                },
                "hnsw_replace_deleted_ef64": {
                    "recall_at_10": round(recall_at_k(repl_pred, oracle_ids, k=10), 6),
                    "latency_ms": round(repl_lat["mean"], 4),
                    "latency_p50_ms": round(repl_lat["p50"], 4),
                    "latency_p95_ms": round(repl_lat["p95"], 4),
                    "latency_p99_ms": round(repl_lat["p99"], 4),
                    "deleted_id_leaks": _count_deleted_leaks(repl_pred, removed_ids_set),
                    "tombstone_count": int(repl_slots),
                    "active_count": int(hnsw_repl.active_count),
                    "total_count": int(hnsw_repl.total_count),
                    "tombstone_memory_bytes": repl_bytes,
                    "tombstone_overhead_mb": round(repl_bytes / (1024.0 * 1024.0), 4),
                    "tombstone_overhead_pct": round(
                        (repl_bytes / repl_total_bytes * 100.0) if repl_total_bytes else 0.0, 2
                    ),
                },
            },
        }
        checkpoints.append(ckpt)

    summary = {
        "n_initial_active": n_init,
        "n_eval_queries": len(eval_queries_f64),
        "n_steps": CHURN_STEPS,
        "step_batch_size": step_batch_size,
        "hnsw_ef_search": ef_eval,
        "hnsw_bytes_per_node_est": hnsw_node_bytes,
        "zarc_padded_width": int(zarc_idx.padded_width),
        "zarc_backend": zarc_idx.backend,
    }
    return checkpoints, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 3: Cross-Paper Lemma Deduplication & Live Hoisting Churn"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "embeddings",
        help="Directory containing lean_corpus.npz and metadata.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "exp3_dedup_hoisting.json",
        help="Output JSON path (default: results/exp3_dedup_hoisting.json)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "cuda_libcertex", "mlx", "numpy"),
        help="Zarc execution backend (default: auto)",
    )
    parser.add_argument(
        "--n-queries",
        type=int,
        default=800,
        help="Number of formal-papers-2021 helper lemma queries in Phase A (500-1000)",
    )
    parser.add_argument(
        "--dedup-k",
        type=int,
        default=20,
        help="Top-k cross-paper candidates retrieved per query in Phase A (default: 20)",
    )
    parser.add_argument(
        "--churn-corpus-size",
        type=int,
        default=18000,
        help="Initial active corpus size for Phase B churn replay (default: 18000)",
    )
    parser.add_argument(
        "--churn-queries",
        type=int,
        default=200,
        help="Number of held-out evaluation queries in Phase B (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42)",
    )
    args = parser.parse_args()

    embeddings, records = _load_corpus(args.data_dir)
    print(f"Loaded {len(records)} declarations (dim={embeddings.shape[1]}) from {args.data_dir}")

    dedup_discovery, example_pairs, phase_a_summary = run_phase_a(
        embeddings=embeddings,
        records=records,
        backend=args.backend,
        n_queries=args.n_queries,
        dedup_k=args.dedup_k,
        seed=args.seed,
    )
    print(
        f"Phase A complete: {phase_a_summary['n_queries']} queries across "
        f"{phase_a_summary['n_unique_papers']} papers"
    )

    hoisting_churn, phase_b_summary = run_phase_b(
        embeddings=embeddings,
        records=records,
        backend=args.backend,
        corpus_size=args.churn_corpus_size,
        n_eval_queries=args.churn_queries,
        seed=args.seed,
    )
    print(
        f"Phase B complete: {phase_b_summary['n_steps']} churn steps "
        f"(0% -> {hoisting_churn[-1]['churn_pct']}%)"
    )

    payload = {
        "metadata": {
            "experiment": "exp3_dedup_hoisting",
            "data_dir": str(args.data_dir),
            "n_total_corpus": len(records),
            "embedding_dim": int(embeddings.shape[1]),
            "seed": args.seed,
            "phase_a": phase_a_summary,
            "phase_b": phase_b_summary,
        },
        "dedup_discovery": dedup_discovery,
        "example_duplicate_pairs": example_pairs,
        "hoisting_churn": hoisting_churn,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
