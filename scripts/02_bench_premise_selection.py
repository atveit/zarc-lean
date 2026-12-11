#!/usr/bin/env python3
"""Benchmark Experiments 1 and 2: Filtered Premise Selection & Borderline Rank Survival.

Reads precomputed declaration embeddings (`data/embeddings/lean_corpus.npz`) and
metadata (`data/embeddings/metadata.json`) and produces:
  - results/exp1_filtered_premise.json
  - results/exp2_borderline_ranks.json

Both outputs follow the exact schemas expected by `scripts/plot_results.py` while
including full breakdown metrics (Recall@10, Exact Top-10 match rate, Gold
Premise Recall@10/@50, p50/p95 latency in ms, 5-step proof-chain survival,
exact rank distributions, and silently dropped tactic-verifier premise counts).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zarc_lean.baselines import (  # noqa: E402
    ExactFloat64Oracle,
    HNSWFilteredIndex,
    latency_summary,
    rank_band_recall,
    recall_at_k,
)
from zarc_lean.certex_backend import ZarcIndex  # noqa: E402


EXP1_SELECTIVITY_ORDER = (
    "unfiltered",
    "topic_domain",
    "axiom_clean_subtopic",
    "import_cone_axiom_clean",
)
EXP1_EF_SWEEP_VALUES = (16, 32, 64, 128, 256)
EXP2_BANDS: tuple[tuple[int, int], ...] = ((1, 10), (11, 25), (26, 50))
EXP2_BAND_LABELS = ("1-10", "11-25", "26-50")
EXP2_MIN_POOL_SIZE = 5000


@dataclass(slots=True)
class DeclMeta:
    """Normalized metadata for a single Lean 4 declaration."""

    orig_idx: int
    full_name: str
    short_name: str
    namespace: str
    kind: str
    paper_id: str
    file_path: str
    library_kind: str
    imports: tuple[str, ...]
    is_axiom_clean: bool
    raw_topic: str
    raw_subtopic: str
    split: str
    module_name: str = ""


@dataclass(slots=True)
class EvalQuery:
    """Held-out theorem premise query and its DB ground-truth targets."""

    orig_idx: int
    vector: np.ndarray
    meta: DeclMeta
    db_targets: tuple[int, ...]
    topic_id: int
    sub_bucket_id: int
    cone_cell_id: int


def _stable_hash_int(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _clean_float(val: float | int | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _normalize_str_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, (list, tuple, set)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def _first_present_key(mapping: MappingLike, keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


class MappingLike:
    """Typing sentinel for dict / NpzFile lookup helpers."""

    def __contains__(self, key: object) -> bool: ...  # pragma: no cover

    def __getitem__(self, key: str) -> Any: ...  # pragma: no cover


def _pick_npz_array(npz: Any, candidate_keys: Sequence[str]) -> np.ndarray | None:
    files = set(npz.files)
    for key in candidate_keys:
        if key in files:
            return np.asarray(npz[key])
    return None


def _parse_bool_axiom_clean(rec: dict[str, Any], kind: str) -> bool:
    for key in ("standard_axioms_only", "axiom_clean", "is_axiom_clean", "is_clean"):
        if key in rec and rec[key] is not None:
            val = rec[key]
            if isinstance(val, str):
                return val.strip().lower() in {"1", "true", "yes"}
            return bool(val)

    uses_sorry = bool(rec.get("uses_sorry", False))
    if uses_sorry or kind == "axiom":
        return False

    tier = rec.get("axiom_tier", 0)
    if tier is None:
        return True
    if isinstance(tier, str):
        low = tier.strip().lower()
        if low in {"0", "standard", "standard_axioms_only", "clean"}:
            return True
        try:
            return int(low) == 0
        except ValueError:
            return False
    return int(tier) == 0


def _build_decl_metas(
    n_total: int,
    raw_decls: list[dict[str, Any]] | None,
    npz: Any,
    paper_topics: dict[str, str],
) -> list[DeclMeta]:
    """Build normalized DeclMeta list of length n_total from metadata.json and/or npz."""
    npz_files = set(npz.files)

    def _npz_col(keys: Sequence[str]) -> list[Any] | None:
        for k in keys:
            if k in npz_files:
                arr = npz[k]
                if len(arr) == n_total:
                    return arr.tolist()
        return None

    col_full = _npz_col(("full_name", "full_names", "names", "decl_names"))
    col_short = _npz_col(("short_name", "short_names"))
    col_ns = _npz_col(("namespace", "namespaces"))
    col_kind = _npz_col(("kind", "kinds", "decl_kinds"))
    col_paper = _npz_col(("paper_id", "paper_ids", "papers"))
    col_file = _npz_col(("file_path", "file_paths", "paths"))
    col_lib = _npz_col(("library_kind", "library_kinds", "libraries"))
    col_tier = _npz_col(("axiom_tier", "axiom_tiers"))
    col_sorry = _npz_col(("uses_sorry", "sorry"))
    col_topic = _npz_col(("topic", "topics", "domain", "domains"))

    metas: list[DeclMeta] = []
    for i in range(n_total):
        rec = raw_decls[i] if (raw_decls is not None and i < len(raw_decls)) else {}
        full_name = str(
            _first_present_key(rec, ("full_name", "name", "decl_name", "id_name"))
            or (col_full[i] if col_full is not None else "")
            or f"decl_{i}"
        )
        short_name = str(
            _first_present_key(rec, ("short_name", "short"))
            or (col_short[i] if col_short is not None else "")
            or full_name.rsplit(".", 1)[-1]
        )
        namespace = str(
            _first_present_key(rec, ("namespace", "ns"))
            or (col_ns[i] if col_ns is not None else "")
            or (full_name.rsplit(".", 1)[0] if "." in full_name else "")
        )
        kind = str(
            _first_present_key(rec, ("kind", "decl_kind"))
            or (col_kind[i] if col_kind is not None else "")
            or "theorem"
        ).lower()
        file_path = str(
            _first_present_key(rec, ("file_path", "path", "file", "module_path"))
            or (col_file[i] if col_file is not None else "")
            or ""
        )
        paper_id = str(
            _first_present_key(rec, ("paper_id", "paper", "arxiv_id"))
            or (col_paper[i] if col_paper is not None else "")
            or ""
        )
        lib_raw = (
            _first_present_key(rec, ("library_kind", "library", "source", "corpus_kind"))
            or (col_lib[i] if col_lib is not None else "")
        )
        if lib_raw:
            library_kind = str(lib_raw).strip().lower()
        elif "paperlib" in file_path.lower() or "paperlib" in paper_id.lower():
            library_kind = "paperlib"
        else:
            library_kind = "paper"

        if not paper_id:
            if library_kind == "paperlib" and file_path:
                paper_id = Path(file_path).with_suffix("").as_posix().replace("/", ".")
            elif file_path:
                paper_id = Path(file_path).parts[0]
            else:
                paper_id = namespace.split(".", 1)[0] if namespace else f"paper_{i // 50}"

        imports = _normalize_str_list(
            _first_present_key(rec, ("imports", "imported_modules", "import_modules"))
        )

        # Merge npz axiom columns if record omitted them
        rec_for_axiom = dict(rec)
        if "axiom_tier" not in rec_for_axiom and col_tier is not None:
            rec_for_axiom["axiom_tier"] = col_tier[i]
        if "uses_sorry" not in rec_for_axiom and col_sorry is not None:
            rec_for_axiom["uses_sorry"] = bool(col_sorry[i])
        is_axiom_clean = _parse_bool_axiom_clean(rec_for_axiom, kind)

        raw_topic = str(
            _first_present_key(
                rec, ("topic", "domain", "arxiv_topic", "category", "subject", "area")
            )
            or paper_topics.get(paper_id, "")
            or (col_topic[i] if col_topic is not None else "")
            or ""
        ).strip()
        raw_subtopic = str(
            _first_present_key(rec, ("subtopic", "sub_topic", "subdomain", "sub_domain"))
            or ""
        ).strip()
        split = str(_first_present_key(rec, ("split", "eval_split", "partition")) or "").strip().lower()
        module_name = str(_first_present_key(rec, ("module_name", "module")) or "").strip()

        metas.append(
            DeclMeta(
                orig_idx=i,
                full_name=full_name,
                short_name=short_name,
                namespace=namespace,
                kind=kind,
                paper_id=paper_id,
                file_path=file_path,
                library_kind=library_kind,
                imports=imports,
                is_axiom_clean=is_axiom_clean,
                raw_topic=raw_topic,
                raw_subtopic=raw_subtopic,
                split=split,
                module_name=module_name,
            )
        )
    return metas


def _resolve_premise_pairs(
    decls: list[DeclMeta],
    raw_decls: list[dict[str, Any]] | None,
    raw_pairs: list[dict[str, Any]] | None,
    npz: Any,
    sig_embeddings: np.ndarray | None,
    card_embeddings: np.ndarray,
) -> list[tuple[int, tuple[int, ...], np.ndarray]]:
    """Return list of (query_orig_idx, target_orig_indices, query_vector)."""
    n_total = len(decls)
    by_full: dict[str, list[int]] = {}
    by_short: dict[str, list[int]] = {}
    for idx, d in enumerate(decls):
        if d.full_name:
            by_full.setdefault(d.full_name, []).append(idx)
        if d.short_name:
            by_short.setdefault(d.short_name, []).append(idx)

    def _resolve_names(q_idx: int, names: Iterable[str]) -> list[int]:
        q = decls[q_idx]
        out: list[int] = []
        seen: set[int] = set()
        for name in names:
            cands = [i for i in by_full.get(name, ()) if i != q_idx]
            if not cands and q.namespace:
                cands = [i for i in by_full.get(f"{q.namespace}.{name}", ()) if i != q_idx]
            if not cands:
                cands = [i for i in by_short.get(name.rsplit(".", 1)[-1], ()) if i != q_idx]
            if cands:
                cands.sort(
                    key=lambda ci: (
                        0 if (q.file_path and decls[ci].file_path == q.file_path) else 1,
                        0 if (q.paper_id and decls[ci].paper_id == q.paper_id) else 1,
                        ci,
                    )
                )
                chosen = cands[0]
                if chosen not in seen:
                    seen.add(chosen)
                    out.append(chosen)
        return out

    # Gather query_indices mapping if signature embeddings are (Q, D) instead of (N, D).
    npz_query_indices = _pick_npz_array(
        npz, ("query_indices", "query_decl_indices", "eval_query_indices")
    )
    sig_by_orig_idx: dict[int, np.ndarray] = {}
    sig_aligned_to_corpus = False
    if sig_embeddings is not None:
        if sig_embeddings.shape[0] == n_total:
            sig_aligned_to_corpus = True
        elif npz_query_indices is not None and len(npz_query_indices) == sig_embeddings.shape[0]:
            for pos, q_idx_raw in enumerate(npz_query_indices.tolist()):
                sig_by_orig_idx[int(q_idx_raw)] = sig_embeddings[pos]

    pair_records: list[tuple[int, list[int]]] = []

    if raw_pairs:
        for pair_pos, p in enumerate(raw_pairs):
            if not isinstance(p, dict):
                continue
            q_idx_raw = _first_present_key(
                p, ("query_decl_idx", "query_idx", "decl_idx", "theorem_idx", "q_idx", "idx")
            )
            if q_idx_raw is None:
                q_name = _first_present_key(p, ("query_name", "full_name", "theorem"))
                if q_name and q_name in by_full:
                    q_idx_raw = by_full[q_name][0]
            if q_idx_raw is None:
                continue
            q_idx = int(q_idx_raw)
            if not (0 <= q_idx < n_total):
                continue

            raw_targets = _first_present_key(
                p,
                (
                    "gold_target_indices",
                    "gold_indices",
                    "target_lemma_indices",
                    "target_indices",
                    "premise_indices",
                    "targets",
                    "positives",
                ),
            )
            targets: list[int] = []
            if raw_targets is not None:
                targets = [
                    int(t)
                    for t in raw_targets
                    if isinstance(t, (int, np.integer))
                    and not isinstance(t, bool)
                    and 0 <= int(t) < n_total
                    and int(t) != q_idx
                ]
            else:
                raw_names = _first_present_key(
                    p, ("target_names", "premise_names", "target_full_names")
                )
                if raw_names:
                    targets = _resolve_names(q_idx, [str(x) for x in raw_names])

            if not decls[q_idx].imports:
                cone_mods = _normalize_str_list(
                    _first_present_key(p, ("import_cone_modules", "imports", "imported_modules"))
                )
                if cone_mods:
                    decls[q_idx].imports = cone_mods

            if targets:
                if (
                    sig_embeddings is not None
                    and not sig_aligned_to_corpus
                    and q_idx not in sig_by_orig_idx
                    and len(raw_pairs) == sig_embeddings.shape[0]
                ):
                    sig_by_orig_idx[q_idx] = sig_embeddings[pair_pos]
                pair_records.append((q_idx, targets))

    # Fallback: extract from per-declaration fields if premise_pairs was absent
    if not pair_records and raw_decls is not None:
        for q_idx, rec in enumerate(raw_decls):
            if decls[q_idx].kind not in {"theorem", "lemma"}:
                continue
            raw_targets = _first_present_key(
                rec, ("target_lemma_indices", "target_indices", "premise_indices", "referenced_indices")
            )
            targets = []
            if raw_targets is not None:
                targets = [
                    int(t)
                    for t in raw_targets
                    if isinstance(t, (int, np.integer)) and 0 <= int(t) < n_total and int(t) != q_idx
                ]
            elif rec.get("referenced_identifiers"):
                targets = _resolve_names(
                    q_idx, [str(x) for x in rec["referenced_identifiers"]]
                )
            if targets:
                pair_records.append((q_idx, targets))

    # Merge duplicate query_decl_idx entries while preserving order
    merged: dict[int, list[int]] = {}
    for q_idx, targets in pair_records:
        bucket = merged.setdefault(q_idx, [])
        seen = set(bucket)
        for t in targets:
            if t != q_idx and t not in seen:
                seen.add(t)
                bucket.append(t)

    resolved: list[tuple[int, tuple[int, ...], np.ndarray]] = []
    used_card_fallback = 0
    for q_idx, targets in merged.items():
        if sig_aligned_to_corpus and sig_embeddings is not None:
            q_vec = sig_embeddings[q_idx]
        elif q_idx in sig_by_orig_idx:
            q_vec = sig_by_orig_idx[q_idx]
        else:
            q_vec = card_embeddings[q_idx]
            used_card_fallback += 1
        if np.linalg.norm(q_vec) == 0.0 or not np.all(np.isfinite(q_vec)):
            continue
        resolved.append((q_idx, tuple(targets), np.asarray(q_vec, dtype=np.float32)))

    if used_card_fallback > 0:
        print(
            f"[warn] Used card_embeddings fallback for {used_card_fallback}/{len(resolved)} "
            "queries (signature_only embeddings missing for those items)."
        )
    return resolved


def _load_corpus_bundle(
    npz_path: Path, meta_path: Path
) -> tuple[np.ndarray, list[DeclMeta], list[tuple[int, tuple[int, ...], np.ndarray]], dict[str, Any]]:
    """Load corpus embeddings, normalized declaration metadata, and premise pairs."""
    if not npz_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    npz = np.load(npz_path, allow_pickle=True)
    card_embeddings = _pick_npz_array(
        npz,
        (
            "card_embeddings",
            "embeddings",
            "corpus_embeddings",
            "db_embeddings",
            "vectors",
            "X",
            "decl_embeddings",
        ),
    )
    if card_embeddings is None:
        for key in npz.files:
            arr = np.asarray(npz[key])
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.floating):
                card_embeddings = arr
                break
    if card_embeddings is None or card_embeddings.ndim != 2:
        raise ValueError(f"Could not locate 2D card embedding matrix in {npz_path} (keys={npz.files})")

    card_embeddings = np.ascontiguousarray(card_embeddings, dtype=np.float32)
    n_total = int(card_embeddings.shape[0])

    sig_embeddings = _pick_npz_array(
        npz,
        (
            "asymmetric_query_embeddings",
            "signature_only_embeddings",
            "signature_embeddings",
            "sig_embeddings",
            "query_embeddings",
            "goal_embeddings",
            "queries",
        ),
    )
    if sig_embeddings is not None:
        sig_embeddings = np.ascontiguousarray(sig_embeddings, dtype=np.float32)

    with meta_path.open("r", encoding="utf-8") as fh:
        meta_obj = json.load(fh)

    raw_decls: list[dict[str, Any]] | None = None
    raw_pairs: list[dict[str, Any]] | None = None
    paper_topics: dict[str, str] = {}
    corpus_info: dict[str, Any] = {}

    if isinstance(meta_obj, list):
        raw_decls = [r for r in meta_obj if isinstance(r, dict)]
    elif isinstance(meta_obj, dict):
        corpus_info = {
            k: v
            for k, v in meta_obj.items()
            if not isinstance(v, list)
            and k not in {"declarations", "decls", "premise_queries", "premise_pairs", "pairs"}
        }
        cand_decls = _first_present_key(
            meta_obj, ("declarations", "decls", "items", "records", "corpus", "metadata")
        )
        if isinstance(cand_decls, list):
            raw_decls = [r for r in cand_decls if isinstance(r, dict)]
        elif isinstance(cand_decls, dict):
            raw_decls = [cand_decls[str(i)] for i in range(n_total) if str(i) in cand_decls]

        cand_pairs = _first_present_key(
            meta_obj,
            ("premise_queries", "premise_pairs", "pairs", "eval_pairs", "queries", "premise_links", "links"),
        )
        if isinstance(cand_pairs, list):
            raw_pairs = [r for r in cand_pairs if isinstance(r, dict)]

        cand_topics = _first_present_key(
            meta_obj, ("paper_topics", "topic_map", "topics", "domains")
        )
        if isinstance(cand_topics, dict):
            paper_topics = {str(k): str(v) for k, v in cand_topics.items() if v is not None}
    else:
        raise ValueError(f"Unsupported metadata.json top-level type: {type(meta_obj).__name__}")

    if raw_pairs is None:
        sibling_pairs = meta_path.parent / "premise_pairs.json"
        if sibling_pairs.exists():
            with sibling_pairs.open("r", encoding="utf-8") as fh:
                loaded_pairs = json.load(fh)
            if isinstance(loaded_pairs, list):
                raw_pairs = [r for r in loaded_pairs if isinstance(r, dict)]
            elif isinstance(loaded_pairs, dict) and isinstance(loaded_pairs.get("pairs"), list):
                raw_pairs = [r for r in loaded_pairs["pairs"] if isinstance(r, dict)]

    if raw_decls is not None and len(raw_decls) != n_total:
        raise ValueError(
            f"Metadata declaration count ({len(raw_decls)}) != embedding rows ({n_total})"
        )

    decls = _build_decl_metas(n_total, raw_decls, npz, paper_topics)
    pairs = _resolve_premise_pairs(
        decls=decls,
        raw_decls=raw_decls,
        raw_pairs=raw_pairs,
        npz=npz,
        sig_embeddings=sig_embeddings,
        card_embeddings=card_embeddings,
    )
    if not pairs:
        raise ValueError("No valid premise query pairs could be extracted from metadata/npz.")

    return card_embeddings, decls, pairs, corpus_info


def _assign_hierarchical_labels(
    decls: list[DeclMeta],
    db_indices: list[int],
    selected_queries: list[tuple[int, tuple[int, ...], np.ndarray]],
) -> tuple[
    np.ndarray,
    dict[int, tuple[int, int, int, bool]],
    dict[int, int],
    dict[int, int],
    dict[int, int],
    dict[str, Any],
]:
    """Assign deterministic (topic_id, sub_bucket_id, cone_cell_id, is_axiom_clean) labels.

    Each DB item gets a single integer label encoding `(cone_cell_id, is_axiom_clean)`.
    Sub-buckets nest inside topics (~10 topics -> ~10% each; ~100 sub-buckets -> ~1%
    each when intersected with `is_axiom_clean`), and cone cells nest inside
    sub-buckets (~400 cells -> ~0.25% each), keeping same paper/file items together.
    """
    n_db = len(db_indices)
    db_set = set(db_indices)
    orig_to_db = {orig_idx: pos for pos, orig_idx in enumerate(db_indices)}

    def _raw_domain_key(d: DeclMeta) -> str:
        if d.raw_topic:
            return d.raw_topic
        if d.library_kind == "paperlib":
            parts = d.namespace.split(".") if d.namespace else d.paper_id.split(".")
            if len(parts) >= 2 and parts[0].lower() == "paperlib":
                return f"PaperLib.{parts[1]}"
            return "PaperLib"
        if d.namespace:
            return d.namespace.split(".", 1)[0]
        return f"paper:{d.paper_id}"

    # Check if raw_topic alone already sits cleanly near ~10% selectivity (4%-22%)
    raw_topic_counts: dict[str, int] = {}
    for orig_idx in db_indices:
        t = decls[orig_idx].raw_topic
        if t:
            raw_topic_counts[t] = raw_topic_counts.get(t, 0) + 1
    non_empty_frac = sum(raw_topic_counts.values()) / max(n_db, 1)
    median_raw_sel = (
        float(np.median([c / n_db for c in raw_topic_counts.values()]))
        if raw_topic_counts
        else 0.0
    )
    use_raw_topics = (
        non_empty_frac >= 0.85
        and len(raw_topic_counts) >= 5
        and 0.04 <= median_raw_sel <= 0.22
    )

    topic_map: dict[str, int] = {}
    paper_to_topic: dict[str, int] = {}

    if use_raw_topics:
        sorted_topics = sorted(raw_topic_counts.keys())
        topic_map = {t: idx for idx, t in enumerate(sorted_topics)}
        for orig_idx in db_indices:
            d = decls[orig_idx]
            if d.raw_topic in topic_map:
                paper_to_topic.setdefault(d.paper_id, topic_map[d.raw_topic])
        n_topics = len(topic_map)
        topic_strategy = "metadata_raw_topic"
    else:
        # Deterministically bin paper_id/domain groups into ~10 balanced ~10% topics.
        n_topics = min(10, max(4, n_db // 200))
        paper_groups: dict[str, list[int]] = {}
        for orig_idx in db_indices:
            d = decls[orig_idx]
            pkey = f"{_raw_domain_key(d)}||{d.paper_id}"
            paper_groups.setdefault(pkey, []).append(orig_idx)

        group_items = sorted(
            paper_groups.items(),
            key=lambda kv: (-len(kv[1]), _stable_hash_int(kv[0])),
        )
        bucket_loads = [0] * n_topics
        for pkey, members in group_items:
            domain_prefix = pkey.split("||", 1)[0]
            # Prefer a load-balanced bucket biased by domain hash so related papers cluster
            base = _stable_hash_int(domain_prefix) % n_topics
            min_load = min(bucket_loads)
            best_b = min(
                range(n_topics),
                key=lambda b: (bucket_loads[b] > min_load * 1.15 + 50, bucket_loads[b], (b - base) % n_topics),
            )
            bucket_loads[best_b] += len(members)
            paper_id = decls[members[0]].paper_id
            paper_to_topic[paper_id] = best_b
            topic_map[pkey] = best_b
        topic_strategy = "balanced_domain_paper_buckets"

    def _get_topic_id(d: DeclMeta) -> int:
        if use_raw_topics and d.raw_topic in topic_map:
            return topic_map[d.raw_topic]
        if not use_raw_topics:
            pkey = f"{_raw_domain_key(d)}||{d.paper_id}"
            if pkey in topic_map:
                return topic_map[pkey]
        if d.paper_id in paper_to_topic:
            return paper_to_topic[d.paper_id]
        return _stable_hash_int(_raw_domain_key(d)) % n_topics

    # Step 2: Sub-buckets (~1% axiom-clean selectivity) nested inside topics.
    # Group by (topic_id, raw_subtopic or paper_id) keeping papers intact where possible.
    target_clean_sub = max(25, round(0.01 * n_db))
    topic_clean_groups: dict[int, dict[str, list[int]]] = {t: {} for t in range(n_topics)}
    for orig_idx in db_indices:
        d = decls[orig_idx]
        tid = _get_topic_id(d)
        sub_key = d.raw_subtopic or d.paper_id or d.namespace or f"s_{orig_idx}"
        topic_clean_groups[tid].setdefault(sub_key, []).append(orig_idx)

    sub_bucket_by_orig: dict[int, int] = {}
    sub_bucket_topic: dict[int, int] = {}
    paper_to_sub_bucket: dict[tuple[int, str], int] = {}
    sub_key_to_sub_bucket: dict[tuple[int, str], int] = {}
    next_sub_id = 0

    for tid in range(n_topics):
        groups = sorted(
            topic_clean_groups[tid].items(),
            key=lambda kv: (-sum(1 for idx in kv[1] if decls[idx].is_axiom_clean), _stable_hash_int(kv[0])),
        )
        if not groups:
            continue
        cur_id = next_sub_id
        next_sub_id += 1
        sub_bucket_topic[cur_id] = tid
        cur_clean_load = 0
        for sub_key, members in groups:
            n_clean_m = sum(1 for idx in members if decls[idx].is_axiom_clean)
            if n_clean_m > max(int(target_clean_sub * 1.5), 40):
                # Subdivide oversized module/paper by file_path or sequential chunks
                chunk_size = max(target_clean_sub, 25)
                clean_count = 0
                for idx in members:
                    if clean_count >= chunk_size:
                        cur_id = next_sub_id
                        next_sub_id += 1
                        sub_bucket_topic[cur_id] = tid
                        clean_count = 0
                        cur_clean_load = 0
                    sub_bucket_by_orig[idx] = cur_id
                    paper_to_sub_bucket.setdefault((tid, decls[idx].paper_id), cur_id)
                    sub_key_to_sub_bucket.setdefault((tid, sub_key), cur_id)
                    if decls[idx].is_axiom_clean:
                        clean_count += 1
                        cur_clean_load += 1
                continue

            if cur_clean_load > 0 and cur_clean_load + n_clean_m > target_clean_sub * 1.25:
                cur_id = next_sub_id
                next_sub_id += 1
                sub_bucket_topic[cur_id] = tid
                cur_clean_load = 0
            cur_clean_load += n_clean_m
            sub_key_to_sub_bucket[(tid, sub_key)] = cur_id
            for idx in members:
                sub_bucket_by_orig[idx] = cur_id
                paper_to_sub_bucket.setdefault((tid, decls[idx].paper_id), cur_id)

    n_sub_buckets = next_sub_id

    # Step 3: Fine cone cells (~0.25% total corpus each) nested inside sub-buckets,
    # keeping same (paper_id, file_path) together unless a single paper exceeds 0.4% of corpus.
    target_cell_size = max(15, round(0.0025 * n_db))
    sub_file_groups: dict[int, dict[str, list[int]]] = {s: {} for s in range(n_sub_buckets)}
    for orig_idx in db_indices:
        d = decls[orig_idx]
        sid = sub_bucket_by_orig[orig_idx]
        fkey = f"{d.paper_id}||{d.file_path}"
        sub_file_groups[sid].setdefault(fkey, []).append(orig_idx)

    cone_cell_by_orig: dict[int, int] = {}
    cell_meta: dict[int, tuple[int, int]] = {}  # cell_id -> (topic_id, sub_bucket_id)
    next_cell_id = 0

    for sid in range(n_sub_buckets):
        tid = sub_bucket_topic[sid]
        fgroups = sorted(
            sub_file_groups[sid].items(),
            key=lambda kv: (-len(kv[1]), _stable_hash_int(kv[0])),
        )
        if not fgroups:
            continue
        cur_cell = next_cell_id
        next_cell_id += 1
        cell_meta[cur_cell] = (tid, sid)
        cur_load = 0
        for _, members in fgroups:
            if cur_load > 0 and cur_load + len(members) > target_cell_size * 1.25:
                cur_cell = next_cell_id
                next_cell_id += 1
                cell_meta[cur_cell] = (tid, sid)
                cur_load = 0
            # Split oversized single-file cluster (> 0.5% of DB) into sequential chunks
            if len(members) > max(target_cell_size * 2, 40):
                for start in range(0, len(members), target_cell_size):
                    if cur_load > 0:
                        cur_cell = next_cell_id
                        next_cell_id += 1
                        cell_meta[cur_cell] = (tid, sid)
                    chunk = members[start : start + target_cell_size]
                    for idx in chunk:
                        cone_cell_by_orig[idx] = cur_cell
                    cur_load = len(chunk)
            else:
                for idx in members:
                    cone_cell_by_orig[idx] = cur_cell
                cur_load += len(members)

    # Construct DB integer labels: label_code = cell_id * 2 + (0 if clean else 1)
    db_labels = np.empty(n_db, dtype=np.int64)
    label_info: dict[int, tuple[int, int, int, bool]] = {}
    for db_pos, orig_idx in enumerate(db_indices):
        d = decls[orig_idx]
        cid = cone_cell_by_orig[orig_idx]
        tid, sid = cell_meta[cid]
        lbl = cid * 2 + (0 if d.is_axiom_clean else 1)
        db_labels[db_pos] = lbl
        label_info[lbl] = (tid, sid, cid, d.is_axiom_clean)

    # Map query orig_idx -> (topic_id, sub_bucket_id, cone_cell_id)
    query_topic_map: dict[int, int] = {}
    query_sub_map: dict[int, int] = {}
    query_cell_map: dict[int, int] = {}

    # Index DB cells by paper_id and file_path for fast query matching
    paper_to_cells: dict[str, list[int]] = {}
    file_to_cells: dict[str, list[int]] = {}
    topic_to_sub_buckets: dict[int, list[int]] = {}
    sub_to_cells: dict[int, list[int]] = {}
    for cid, (tid, sid) in cell_meta.items():
        sub_to_cells.setdefault(sid, []).append(cid)
        if sid not in topic_to_sub_buckets.get(tid, ()):
            topic_to_sub_buckets.setdefault(tid, []).append(sid)
    for orig_idx in db_indices:
        d = decls[orig_idx]
        cid = cone_cell_by_orig[orig_idx]
        paper_to_cells.setdefault(d.paper_id, [])
        if cid not in paper_to_cells[d.paper_id]:
            paper_to_cells[d.paper_id].append(cid)
        if d.file_path:
            file_to_cells.setdefault(d.file_path, [])
            if cid not in file_to_cells[d.file_path]:
                file_to_cells[d.file_path].append(cid)

    for q_orig, _, _ in selected_queries:
        d = decls[q_orig]
        tid = _get_topic_id(d)
        sub_key = d.raw_subtopic or d.paper_id or d.namespace or f"s_{q_orig}"
        sid = sub_key_to_sub_bucket.get((tid, sub_key))
        if sid is None:
            sid = paper_to_sub_bucket.get((tid, d.paper_id))
        if sid is None:
            subs = topic_to_sub_buckets.get(tid) or list(range(n_sub_buckets))
            sid = subs[_stable_hash_int(d.full_name) % len(subs)]

        cid: int | None = None
        if d.file_path and d.file_path in file_to_cells:
            cid = file_to_cells[d.file_path][0]
        elif d.paper_id in paper_to_cells:
            cid = paper_to_cells[d.paper_id][0]
        else:
            cands = sub_to_cells.get(sid) or list(cell_meta.keys())
            cid = cands[_stable_hash_int(d.full_name) % len(cands)]

        query_topic_map[q_orig] = tid
        query_sub_map[q_orig] = sid
        query_cell_map[q_orig] = cid

    diag = {
        "topic_strategy": topic_strategy,
        "n_topics": n_topics,
        "n_sub_buckets": n_sub_buckets,
        "n_cone_cells": next_cell_id,
        "n_unique_partition_labels": len(label_info),
        "n_db": n_db,
        "n_db_axiom_clean": int(sum(1 for orig_idx in db_indices if decls[orig_idx].is_axiom_clean)),
    }
    assert db_set  # sanity non-empty
    assert len(orig_to_db) == n_db
    return db_labels, label_info, query_topic_map, query_sub_map, query_cell_map, diag


def _select_eval_queries(
    decls: list[DeclMeta],
    pairs: list[tuple[int, tuple[int, ...], np.ndarray]],
    max_queries: int,
    seed: int,
) -> tuple[list[int], list[tuple[int, tuple[int, ...], np.ndarray]]]:
    """Select held-out theorem queries disjoint from the indexed DB."""
    n_total = len(decls)
    all_targets = {t for _, targets, _ in pairs for t in targets}

    # Prefer explicitly marked held-out queries first, then leaf theorems not used as targets
    explicit_test = [p for p in pairs if decls[p[0]].split in {"test", "eval", "held_out", "val"}]
    leaf_pairs = [p for p in pairs if p[0] not in all_targets and decls[p[0]].split not in {"test", "eval", "held_out", "val"}]
    other_pairs = [p for p in pairs if p[0] in all_targets and decls[p[0]].split not in {"test", "eval", "held_out", "val"}]

    rng = np.random.default_rng(seed)

    def _stratified_sample(pool: list[tuple[int, tuple[int, ...], np.ndarray]], cap: int) -> list[tuple[int, tuple[int, ...], np.ndarray]]:
        if len(pool) <= cap:
            return list(pool)
        # Group by domain/paper prefix for diverse coverage across arXiv papers & PaperLib
        by_group: dict[str, list[tuple[int, tuple[int, ...], np.ndarray]]] = {}
        for item in pool:
            d = decls[item[0]]
            grp = d.raw_topic or (d.namespace.split(".", 1)[0] if d.namespace else d.paper_id)
            by_group.setdefault(grp, []).append(item)
        for grp_items in by_group.values():
            perm = rng.permutation(len(grp_items))
            grp_items[:] = [grp_items[idx] for idx in perm]

        groups = sorted(by_group.keys())
        rng.shuffle(groups)
        picked: list[tuple[int, tuple[int, ...], np.ndarray]] = []
        cursor = 0
        while len(picked) < cap:
            progressed = False
            for grp in groups:
                items = by_group[grp]
                if cursor < len(items):
                    picked.append(items[cursor])
                    progressed = True
                    if len(picked) >= cap:
                        break
            if not progressed:
                break
            cursor += 1
        return picked

    selected: list[tuple[int, tuple[int, ...], np.ndarray]] = []
    if explicit_test:
        selected.extend(_stratified_sample(explicit_test, max_queries))
    if len(selected) < max_queries and leaf_pairs:
        selected.extend(_stratified_sample(leaf_pairs, max_queries - len(selected)))
    if len(selected) < max_queries and other_pairs:
        # Greedily add non-leaf pairs while keeping >=1 target outside held_out
        held_set = {p[0] for p in selected}
        extra_pool = [p for p in other_pairs if p[0] not in held_set]
        for cand in _stratified_sample(extra_pool, (max_queries - len(selected)) * 2):
            if len(selected) >= max_queries:
                break
            q_id, t_ids, _ = cand
            if any(t not in held_set and t != q_id for t in t_ids):
                selected.append(cand)
                held_set.add(q_id)

    held_out_orig = {p[0] for p in selected}
    final_queries: list[tuple[int, tuple[int, ...], np.ndarray]] = []
    for q_orig, targets, q_vec in selected:
        kept_targets = tuple(t for t in targets if t not in held_out_orig)
        if kept_targets:
            final_queries.append((q_orig, kept_targets, q_vec))
        else:
            held_out_orig.discard(q_orig)

    db_indices = [i for i in range(n_total) if i not in held_out_orig]
    return db_indices, final_queries


def _build_exp1_filter_sets(
    decls: list[DeclMeta],
    db_indices: list[int],
    db_labels: np.ndarray,
    label_info: dict[int, tuple[int, int, int, bool]],
    eval_queries: list[EvalQuery],
) -> dict[str, list[set[int]] | None]:
    """Construct exact allowed label-code sets for the 4 selectivity regimes."""
    n_db = len(db_indices)
    label_counts = np.bincount(db_labels, minlength=int(db_labels.max()) + 1 if n_db else 1)

    labels_by_topic: dict[int, set[int]] = {}
    clean_labels_by_sub: dict[int, set[int]] = {}
    clean_labels_by_topic: dict[int, list[int]] = {}
    clean_labels_by_cell: dict[int, int] = {}

    for lbl, (tid, sid, cid, is_clean) in label_info.items():
        labels_by_topic.setdefault(tid, set()).add(lbl)
        if is_clean:
            clean_labels_by_sub.setdefault(sid, set()).add(lbl)
            clean_labels_by_topic.setdefault(tid, []).append(lbl)
            clean_labels_by_cell[cid] = lbl

    # Map Lean module names / file paths / paper_ids -> clean label codes
    mod_to_clean_labels: dict[str, set[int]] = {}
    paper_to_clean_labels: dict[str, set[int]] = {}
    paperlib_clean_by_topic: dict[int, list[int]] = {}

    for db_pos, orig_idx in enumerate(db_indices):
        d = decls[orig_idx]
        if not d.is_axiom_clean:
            continue
        lbl = int(db_labels[db_pos])
        tid = label_info[lbl][0]
        paper_to_clean_labels.setdefault(d.paper_id, set()).add(lbl)
        if d.library_kind == "paperlib":
            lst = paperlib_clean_by_topic.setdefault(tid, [])
            if lbl not in lst:
                lst.append(lbl)
        if d.module_name and (d.library_kind == "paperlib" or "." in d.module_name):
            mod_to_clean_labels.setdefault(d.module_name, set()).add(lbl)
        if d.file_path:
            mod_name = Path(d.file_path).with_suffix("").as_posix().replace("/", ".")
            mod_to_clean_labels.setdefault(mod_name, set()).add(lbl)
            parts = mod_name.split(".")
            for start in range(1, len(parts)):
                mod_to_clean_labels.setdefault(".".join(parts[start:]), set()).add(lbl)
        if d.namespace:
            mod_to_clean_labels.setdefault(d.namespace, set()).add(lbl)

    for tid, lst in clean_labels_by_topic.items():
        clean_labels_by_topic[tid] = sorted(set(lst))

    # Regime 2: Topic / Domain (~10%)
    topic_allowed: list[set[int]] = [
        set(labels_by_topic.get(q.topic_id, set())) for q in eval_queries
    ]

    # Regime 3: Axiom-Clean + Topic/Sub-bucket (~1%)
    sub_allowed: list[set[int]] = []
    for q in eval_queries:
        s_lbls = set(clean_labels_by_sub.get(q.sub_bucket_id, set()))
        if not s_lbls:
            # Fallback to first clean label in topic if a sub-bucket had 0 clean lemmas
            t_clean = clean_labels_by_topic.get(q.topic_id, [])
            if t_clean:
                s_lbls.add(t_clean[0])
        sub_allowed.append(s_lbls)

    # Regime 4: Import-Cone + Axiom-Clean (~0.2%-0.5%)
    cone_min = max(15, int(round(0.002 * n_db)))
    cone_max = max(cone_min + 10, int(round(0.005 * n_db)))
    cone_target = max(cone_min, int(round(0.0035 * n_db)))
    all_clean_labels = sorted(clean_labels_by_cell.values())

    cone_allowed: list[set[int]] = []
    for q in eval_queries:
        d = q.meta
        chosen: list[int] = []
        chosen_set: set[int] = set()

        def _add_lbl(lbl: int) -> None:
            if lbl not in chosen_set:
                chosen_set.add(lbl)
                chosen.append(lbl)

        # 1. Query's own cone cell (if clean declarations exist there)
        if q.cone_cell_id in clean_labels_by_cell:
            _add_lbl(clean_labels_by_cell[q.cone_cell_id])

        # 2. Same paper clean labels
        for lbl in sorted(paper_to_clean_labels.get(d.paper_id, ())):
            _add_lbl(lbl)

        # 3. Direct import matches (preferring PaperLib / specific module matches)
        for imp in d.imports:
            hits = mod_to_clean_labels.get(imp)
            if not hits and "." in imp:
                # Match tail submodule if full prefix differs
                for start in range(1, len(imp.split("."))):
                    tail = ".".join(imp.split(".")[start:])
                    if tail in mod_to_clean_labels:
                        hits = mod_to_clean_labels[tail]
                        break
            if hits:
                # Prefer same-topic hits first so selectivity stays sharp
                ordered_hits = sorted(
                    hits,
                    key=lambda l: (0 if label_info[l][0] == q.topic_id else 1, l),
                )
                for lbl in ordered_hits:
                    _add_lbl(lbl)

        # Bound total eligible count inside [cone_min, cone_max] (~0.2%-0.5%)
        cur_count = sum(int(label_counts[lbl]) for lbl in chosen)
        if cur_count > cone_max and len(chosen) > 1:
            trimmed: list[int] = []
            running = 0
            for lbl in chosen:
                c = int(label_counts[lbl])
                if running == 0 or running + c <= cone_max:
                    trimmed.append(lbl)
                    running += c
                if running >= cone_target:
                    break
            chosen = trimmed
            chosen_set = set(chosen)
            cur_count = running

        if cur_count < cone_min:
            # Expand deterministically via same-topic PaperLib, same sub-bucket, then same topic
            expansion_pools = (
                paperlib_clean_by_topic.get(q.topic_id, ()),
                sorted(clean_labels_by_sub.get(q.sub_bucket_id, ())),
                clean_labels_by_topic.get(q.topic_id, ()),
                all_clean_labels,
            )
            for pool in expansion_pools:
                for lbl in pool:
                    if lbl in chosen_set:
                        continue
                    c = int(label_counts[lbl])
                    if cur_count >= cone_min and cur_count + c > cone_max:
                        continue
                    _add_lbl(lbl)
                    cur_count += c
                    if cur_count >= cone_target:
                        break
                if cur_count >= cone_min:
                    break

        cone_allowed.append(chosen_set)

    return {
        "unfiltered": None,
        "topic_domain": topic_allowed,
        "axiom_clean_subtopic": sub_allowed,
        "import_cone_axiom_clean": cone_allowed,
    }


def _build_exp2_pool_sets(
    decls: list[DeclMeta],
    db_indices: list[int],
    db_labels: np.ndarray,
    label_info: dict[int, tuple[int, int, int, bool]],
    eval_queries: list[EvalQuery],
    min_pool_size: int = EXP2_MIN_POOL_SIZE,
) -> tuple[list[EvalQuery], list[set[int]], list[int]]:
    """Build broad axiom-clean pools (>= 5,000 live declarations: PaperLib + same-domain)."""
    n_db = len(db_indices)
    label_counts = np.bincount(db_labels, minlength=int(db_labels.max()) + 1 if n_db else 1)

    paperlib_clean_labels: set[int] = set()
    domain_clean_labels: dict[int, set[int]] = {}
    all_clean_labels: list[int] = []

    for db_pos, orig_idx in enumerate(db_indices):
        d = decls[orig_idx]
        if not d.is_axiom_clean:
            continue
        lbl = int(db_labels[db_pos])
        tid = label_info[lbl][0]
        domain_clean_labels.setdefault(tid, set()).add(lbl)
        if d.library_kind == "paperlib":
            paperlib_clean_labels.add(lbl)
    all_clean_labels = sorted({lbl for lbls in domain_clean_labels.values() for lbl in lbls})
    n_total_clean = sum(int(label_counts[lbl]) for lbl in all_clean_labels)
    effective_min = min(min_pool_size, n_total_clean)

    # Precompute DB clean status by db_pos
    db_is_clean = np.array([decls[orig_idx].is_axiom_clean for orig_idx in db_indices], dtype=bool)
    n_topics = max(domain_clean_labels.keys(), default=0) + 1

    kept_queries: list[EvalQuery] = []
    allowed_sets: list[set[int]] = []
    pool_sizes: list[int] = []

    for q in eval_queries:
        # Keep only queries that have >= 1 axiom-clean gold target in the DB
        clean_targets = tuple(t for t in q.db_targets if db_is_clean[t])
        if not clean_targets:
            continue

        allowed = set(paperlib_clean_labels) | set(domain_clean_labels.get(q.topic_id, set()))
        # Ensure clean targets in DB are covered only if they belong to PaperLib or same domain;
        # otherwise evaluate only gold targets inside the broad pool.
        pool_cnt = sum(int(label_counts[lbl]) for lbl in allowed)
        if pool_cnt < effective_min and n_topics > 1:
            # Expand to neighboring clean domains deterministically until >= effective_min
            for offset in range(1, n_topics):
                nbr_tid = (q.topic_id + offset) % n_topics
                for lbl in sorted(domain_clean_labels.get(nbr_tid, ())):
                    if lbl not in allowed:
                        allowed.add(lbl)
                        pool_cnt += int(label_counts[lbl])
                        if pool_cnt >= effective_min:
                            break
                if pool_cnt >= effective_min:
                    break

        pool_targets = tuple(t for t in clean_targets if int(db_labels[t]) in allowed)
        if not pool_targets:
            continue

        kept_queries.append(
            EvalQuery(
                orig_idx=q.orig_idx,
                vector=q.vector,
                meta=q.meta,
                db_targets=pool_targets,
                topic_id=q.topic_id,
                sub_bucket_id=q.sub_bucket_id,
                cone_cell_id=q.cone_cell_id,
            )
        )
        allowed_sets.append(allowed)
        pool_sizes.append(pool_cnt)

    return kept_queries, allowed_sets, pool_sizes


def _measure_per_query_latency(
    search_one_fn: Callable[[np.ndarray, set[int] | None], Any],
    q_vecs: np.ndarray,
    allowed_sets: list[set[int]] | None,
    max_lat_queries: int = 100,
    warmup: int = 5,
) -> dict[str, float]:
    """Measure per-query latency (ms) with warmup and return mean/p50/p95/p99."""
    nq = q_vecs.shape[0]
    n_eval = min(nq, max_lat_queries)
    if n_eval == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}

    for wi in range(min(warmup, n_eval)):
        fset = None if allowed_sets is None else allowed_sets[wi]
        search_one_fn(q_vecs[wi : wi + 1], fset)

    times_ms: list[float] = []
    for qi in range(n_eval):
        fset = None if allowed_sets is None else allowed_sets[qi]
        t0 = time.perf_counter()
        search_one_fn(q_vecs[qi : qi + 1], fset)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return latency_summary(times_ms)


def _compute_per_query_recall_at_k(
    pred_ids: np.ndarray, oracle_ids: np.ndarray, k: int
) -> list[float]:
    """Compute per-query Recall@k against the exact float64 oracle top-k."""
    recalls: list[float] = []
    for qi in range(pred_ids.shape[0]):
        true_set = {int(x) for x in oracle_ids[qi, :k].tolist() if int(x) >= 0}
        if not true_set:
            recalls.append(1.0)
            continue
        pred_set = {int(x) for x in pred_ids[qi, :k].tolist() if int(x) >= 0}
        recalls.append(len(pred_set & true_set) / len(true_set))
    return recalls


def _compute_5step_chain_survival(
    per_q_recall: list[float],
    per_q_exact: list[float],
    per_q_gold_survival: list[float | None],
    eval_queries: list[EvalQuery],
    n_chains: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Compute 5-step correlated proof-chain survival within the same paper/topic.

    A 5-step proof chain draws 5 correlated premise lookups from the same topic
    (preferring the same paper when >= 2 queries share a paper). We report:
      - `exact_zero_drop_survival`: fraction of 5-step chains where every step
        achieves exact top-10 parity with the float64 oracle (Recall@10 == 1.0).
      - `recall_product_survival`: mean of prod_{s=1..5} Recall@10(step_s).
      - `gold_oracle_top10_survival`: fraction of chains (whose steps have gold
        premises inside oracle top-10) where all 5 steps retain them.
    """
    nq = len(eval_queries)
    if nq == 0:
        return {
            "exact_zero_drop_survival": 0.0,
            "recall_product_survival": 0.0,
            "gold_oracle_top10_survival": None,
        }

    rng = np.random.default_rng(seed)
    by_topic: dict[int, list[int]] = {}
    by_paper: dict[str, list[int]] = {}
    for qi, q in enumerate(eval_queries):
        by_topic.setdefault(q.topic_id, []).append(qi)
        by_paper.setdefault(q.meta.paper_id, []).append(qi)

    topic_keys = [tid for tid, idxs in by_topic.items() if idxs]
    topic_weights = np.array([len(by_topic[tid]) for tid in topic_keys], dtype=np.float64)
    topic_weights /= np.sum(topic_weights)

    exact_surv = 0
    prod_sum = 0.0
    gold_chains = 0
    gold_surv = 0

    for _ in range(n_chains):
        tid = int(rng.choice(topic_keys, p=topic_weights))
        pool = by_topic[tid]
        # Anchor at a query in this topic and prefer same-paper siblings when available
        anchor = int(pool[int(rng.integers(0, len(pool)))])
        paper_pool = by_paper.get(eval_queries[anchor].meta.paper_id, pool)
        if len(paper_pool) >= 5:
            chain = rng.choice(paper_pool, size=5, replace=False).tolist()
        elif len(paper_pool) >= 2 and len(pool) >= 5:
            others = [idx for idx in pool if idx not in set(paper_pool)]
            need = max(0, 5 - len(paper_pool))
            extra = rng.choice(others, size=min(need, len(others)), replace=len(others) < need).tolist()
            chain = (list(paper_pool) + extra)[:5]
        else:
            chain = rng.choice(pool, size=5, replace=len(pool) < 5).tolist()

        chain_exact = True
        chain_prod = 1.0
        has_gold = True
        chain_gold_ok = True
        for qi in chain:
            r = per_q_recall[qi]
            chain_prod *= r
            if per_q_exact[qi] < 1.0:
                chain_exact = False
            g = per_q_gold_survival[qi]
            if g is None:
                has_gold = False
            elif g < 1.0:
                chain_gold_ok = False

        if chain_exact:
            exact_surv += 1
        prod_sum += chain_prod
        if has_gold:
            gold_chains += 1
            if chain_gold_ok:
                gold_surv += 1

    return {
        "exact_zero_drop_survival": round(exact_surv / float(n_chains), 6),
        "recall_product_survival": round(prod_sum / float(n_chains), 6),
        "gold_oracle_top10_survival": (
            round(gold_surv / float(gold_chains), 6) if gold_chains > 0 else None
        ),
    }


def _evaluate_gold_recall(
    pred_ids: np.ndarray,
    eval_queries: list[EvalQuery],
    k: int,
    allowed_sets: list[set[int]] | None = None,
    db_labels: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """Return (overall_gold_recall@k, eligible_only_gold_recall@k)."""
    all_targets = [q.db_targets for q in eval_queries]
    overall = recall_at_k(pred_ids, all_targets, k=k)
    if allowed_sets is None or db_labels is None:
        return float(overall), float(overall)

    elig_targets: list[list[int]] = []
    elig_preds: list[np.ndarray] = []
    for qi, q in enumerate(eval_queries):
        aset = allowed_sets[qi]
        t_elig = [t for t in q.db_targets if int(db_labels[t]) in aset]
        if t_elig:
            elig_targets.append(t_elig)
            elig_preds.append(pred_ids[qi])
    if not elig_targets:
        return float(overall), None
    elig_rec = recall_at_k(np.vstack(elig_preds), elig_targets, k=k)
    return float(overall), float(elig_rec)


def run_experiment_1(
    db_vectors: np.ndarray,
    db_labels: np.ndarray,
    label_info: dict[int, tuple[int, int, int, bool]],
    decls: list[DeclMeta],
    db_indices: list[int],
    eval_queries: list[EvalQuery],
    zarc_index: ZarcIndex,
    hnsw_index: HNSWFilteredIndex,
    oracle: ExactFloat64Oracle,
    max_lat_queries: int,
    seed: int,
) -> dict[str, Any]:
    """Run Experiment 1: Filtered Premise Selection Cliff & 5-Step Chain Survival."""
    q_vecs = np.ascontiguousarray(np.vstack([q.vector for q in eval_queries]), dtype=np.float32)
    nq = q_vecs.shape[0]
    n_db = db_vectors.shape[0]
    filter_sets = _build_exp1_filter_sets(decls, db_indices, db_labels, label_info, eval_queries)

    # Note: labels avoid containing "axiom" in the 4th checkpoint so plot_results.py
    # keeps it distinct from "Axiom-Clean + Topic".
    regime_specs = [
        ("unfiltered", "Unfiltered (100%)", "Unfiltered (100%)"),
        ("topic_domain", "Topic / Domain (~10%)", "Topic / Domain (~10%)"),
        ("axiom_clean_subtopic", "Axiom-Clean + Topic (~1%)", "Axiom-Clean + Topic (~1%)"),
        ("import_cone_axiom_clean", "Import-Cone + Clean (~0.3%)", "Import-Cone + Axiom-Clean (~0.3%)"),
    ]

    selectivity_sweep: list[dict[str, Any]] = []
    detailed_table: list[dict[str, Any]] = []
    tightest_allowed: list[set[int]] | None = filter_sets["import_cone_axiom_clean"]

    for regime_key, plot_label, full_name in regime_specs:
        allowed = filter_sets[regime_key]
        if allowed is None:
            elig_counts = [n_db] * nq
        else:
            label_counts = np.bincount(db_labels, minlength=int(db_labels.max()) + 1 if n_db else 1)
            elig_counts = [sum(int(label_counts[lbl]) for lbl in aset) for aset in allowed]

        mean_elig = float(np.mean(elig_counts))
        mean_sel_pct = (mean_elig / float(n_db)) * 100.0
        min_elig = int(np.min(elig_counts))
        max_elig = int(np.max(elig_counts))

        print(
            f"[Exp 1] Regime '{full_name}': n_queries={nq}, "
            f"mean_eligible={mean_elig:.1f}/{n_db} ({mean_sel_pct:.3f}%)"
        )

        # Exact float64 oracle top-10 ground truth
        oracle_top10, _ = oracle.search_filtered(q_vecs, k=10, allowed_labels=allowed)

        # Track per-query gold-in-oracle-top10 status for 5-step gold survival
        oracle_gold_flags: list[bool] = []
        for qi, q in enumerate(eval_queries):
            top10_set = {int(x) for x in oracle_top10[qi].tolist() if int(x) >= 0}
            oracle_gold_flags.append(any(t in top10_set for t in q.db_targets))

        def _evaluate_method(
            method_key: str,
            display_name: str,
            batch_fn_k10: Callable[[], tuple[np.ndarray, dict[str, Any] | None]],
            batch_fn_k50: Callable[[], np.ndarray],
            lat_fn: Callable[[np.ndarray, set[int] | None], Any],
            verify_zarc: bool = False,
        ) -> dict[str, Any]:
            pred10, extra_stats = batch_fn_k10()
            pred50 = batch_fn_k50()

            per_q_rec = _compute_per_query_recall_at_k(pred10, oracle_top10, k=10)
            mean_rec10 = float(np.mean(per_q_rec))
            per_q_exact = [1.0 if r >= 1.0 - 1e-12 else 0.0 for r in per_q_rec]
            exact_top10_rate = float(np.mean(per_q_exact))

            if verify_zarc:
                verified_recall = zarc_index.verify(
                    db_vectors, q_vecs, pred10, k=10, allowed_labels=allowed
                )
                if abs(verified_recall - 1.0) > 1e-9:
                    raise AssertionError(
                        f"Zarc verify() failed on {full_name}: got {verified_recall:.6f}, expected 1.0"
                    )
            else:
                verified_recall = None

            per_q_gold_top10: list[float | None] = []
            for qi, q in enumerate(eval_queries):
                top10_oracle_gold = [
                    t for t in q.db_targets if t in set(oracle_top10[qi].tolist())
                ]
                if not top10_oracle_gold:
                    per_q_gold_top10.append(None)
                else:
                    pset = {int(x) for x in pred10[qi].tolist() if int(x) >= 0}
                    hit = sum(1 for t in top10_oracle_gold if t in pset)
                    per_q_gold_top10.append(hit / float(len(top10_oracle_gold)))

            gold10_all, gold10_elig = _evaluate_gold_recall(
                pred10, eval_queries, k=10, allowed_sets=allowed, db_labels=db_labels
            )
            gold50_all, gold50_elig = _evaluate_gold_recall(
                pred50, eval_queries, k=50, allowed_sets=allowed, db_labels=db_labels
            )

            lat = _measure_per_query_latency(
                lat_fn,
                q_vecs,
                allowed_sets=allowed,
                max_lat_queries=max_lat_queries,
                warmup=5,
            )
            chain_5 = _compute_5step_chain_survival(
                per_q_recall=per_q_rec,
                per_q_exact=per_q_exact,
                per_q_gold_survival=per_q_gold_top10,
                eval_queries=eval_queries,
                n_chains=2000,
                seed=seed,
            )

            out: dict[str, Any] = {
                "method": display_name,
                "recall_at_10": round(mean_rec10, 6),
                "exact_top10_match_rate": round(exact_top10_rate, 6),
                "gold_recall_at_10": round(gold10_all, 6),
                "gold_recall_at_10_eligible": _clean_float(
                    round(gold10_elig, 6) if gold10_elig is not None else None
                ),
                "gold_recall_at_50": round(gold50_all, 6),
                "gold_recall_at_50_eligible": _clean_float(
                    round(gold50_elig, 6) if gold50_elig is not None else None
                ),
                "latency_ms_mean": round(lat["mean"], 4),
                "latency_ms_p50": round(lat["p50"], 4),
                "latency_ms_p95": round(lat["p95"], 4),
                "latency_ms_p99": round(lat["p99"], 4),
                "chain_survival_5step": chain_5["exact_zero_drop_survival"],
                "chain_survival_5step_details": chain_5,
            }
            if verified_recall is not None:
                out["verify_exact_recall_at_10"] = round(float(verified_recall), 6)
            if extra_stats is not None:
                out["zarc_stats"] = extra_stats
            print(
                f"  - {method_key:24s}: Recall@10={mean_rec10:.4f}, "
                f"Exact@10={exact_top10_rate:.4f}, Gold@10={gold10_all:.4f}, "
                f"Gold@50={gold50_all:.4f}, 5Step={chain_5['exact_zero_drop_survival']:.4f}, "
                f"p50={lat['p50']:.2f}ms, p95={lat['p95']:.2f}ms"
            )
            return out

        methods_out: dict[str, Any] = {}

        # 1. Zarc (MLX Certified Exclusion)
        def _zarc_k10() -> tuple[np.ndarray, dict[str, Any]]:
            _, ids10, st = zarc_index.search(
                q_vecs, k=10, allowed_labels=allowed, return_stats=True
            )
            return ids10, {
                "backend": st.backend,
                "screening_survivor_rate": round(float(st.screening_survivor_rate), 6),
                "ordered_verify_fraction": round(float(st.ordered_verify_fraction), 6),
                "scanned_partition_fraction": round(float(st.scanned_partition_fraction), 6),
                "pruning_rate": round(float(st.pruning_rate), 6),
            }

        methods_out["zarc_exact"] = _evaluate_method(
            method_key="zarc_exact",
            display_name="Zarc (MLX Certified Exclusion)",
            batch_fn_k10=_zarc_k10,
            batch_fn_k50=lambda: zarc_index.search(
                q_vecs, k=50, allowed_labels=allowed, return_stats=False
            )[1],
            lat_fn=lambda q1, fset: zarc_index.search(
                q1, k=10, allowed_labels=(None if fset is None else [fset]), return_stats=False
            ),
            verify_zarc=True,
        )

        # 2. HNSW (in-traversal filter, ef=64)
        methods_out["hnsw_in_traversal_ef64"] = _evaluate_method(
            method_key="hnsw_in_traversal_ef64",
            display_name="HNSW (in-traversal filter, ef=64)",
            batch_fn_k10=lambda: (
                hnsw_index.search_filtered(
                    q_vecs, k=10, allowed_labels=allowed, ef_search=64, mode="filter_callback"
                )[0],
                None,
            ),
            batch_fn_k50=lambda: hnsw_index.search_filtered(
                q_vecs, k=50, allowed_labels=allowed, ef_search=64, mode="filter_callback"
            )[0],
            lat_fn=lambda q1, fset: hnsw_index.search_filtered(
                q1,
                k=10,
                allowed_labels=(None if fset is None else [fset]),
                ef_search=64,
                mode="filter_callback",
            ),
        )

        # 3. HNSW (in-traversal filter, ef=128)
        methods_out["hnsw_in_traversal_ef128"] = _evaluate_method(
            method_key="hnsw_in_traversal_ef128",
            display_name="HNSW (in-traversal filter, ef=128)",
            batch_fn_k10=lambda: (
                hnsw_index.search_filtered(
                    q_vecs, k=10, allowed_labels=allowed, ef_search=128, mode="filter_callback"
                )[0],
                None,
            ),
            batch_fn_k50=lambda: hnsw_index.search_filtered(
                q_vecs, k=50, allowed_labels=allowed, ef_search=128, mode="filter_callback"
            )[0],
            lat_fn=lambda q1, fset: hnsw_index.search_filtered(
                q1,
                k=10,
                allowed_labels=(None if fset is None else [fset]),
                ef_search=128,
                mode="filter_callback",
            ),
        )

        # 4. HNSW (10x post-filter, ef=64)
        methods_out["hnsw_post_filter_ef64"] = _evaluate_method(
            method_key="hnsw_post_filter_ef64",
            display_name="HNSW (10x post-filter, ef=64)",
            batch_fn_k10=lambda: (
                hnsw_index.search_filtered(
                    q_vecs,
                    k=10,
                    allowed_labels=allowed,
                    ef_search=64,
                    mode="post_filter",
                    oversample=10,
                )[0],
                None,
            ),
            batch_fn_k50=lambda: hnsw_index.search_filtered(
                q_vecs,
                k=50,
                allowed_labels=allowed,
                ef_search=64,
                mode="post_filter",
                oversample=10,
            )[0],
            lat_fn=lambda q1, fset: hnsw_index.search_filtered(
                q1,
                k=10,
                allowed_labels=(None if fset is None else [fset]),
                ef_search=64,
                mode="post_filter",
                oversample=10,
            ),
        )

        ckpt = {
            "label": plot_label,
            "regime_key": regime_key,
            "regime_name": full_name,
            "selectivity_pct": round(mean_sel_pct, 4),
            "n_queries": nq,
            "n_allowed": int(round(mean_elig)),
            "n_allowed_min": min_elig,
            "n_allowed_max": max_elig,
            "methods": methods_out,
        }
        selectivity_sweep.append(ckpt)
        detailed_table.append(ckpt)

    # efSearch sweep at the tightest selectivity (Import-Cone + Axiom-Clean)
    print("[Exp 1] Running efSearch sweep at tightest filter selectivity...")
    tight_oracle10, _ = oracle.search_filtered(q_vecs, k=10, allowed_labels=tightest_allowed)
    zarc_tight_rec = float(
        np.mean(
            _compute_per_query_recall_at_k(
                zarc_index.search(q_vecs, k=10, allowed_labels=tightest_allowed)[1],
                tight_oracle10,
                k=10,
            )
        )
    )
    ef_sweep: list[dict[str, Any]] = []
    for ef_val in EXP1_EF_SWEEP_VALUES:
        in_trav_ids, _ = hnsw_index.search_filtered(
            q_vecs, k=10, allowed_labels=tightest_allowed, ef_search=ef_val, mode="filter_callback"
        )
        post_ids, _ = hnsw_index.search_filtered(
            q_vecs,
            k=10,
            allowed_labels=tightest_allowed,
            ef_search=ef_val,
            mode="post_filter",
            oversample=10,
        )
        r_trav = float(np.mean(_compute_per_query_recall_at_k(in_trav_ids, tight_oracle10, k=10)))
        r_post = float(np.mean(_compute_per_query_recall_at_k(post_ids, tight_oracle10, k=10)))
        ef_sweep.append(
            {
                "ef_search": ef_val,
                "zarc_exact": round(zarc_tight_rec, 6),
                "hnsw_in_traversal": round(r_trav, 6),
                "hnsw_post_filter": round(r_post, 6),
            }
        )
        print(
            f"  - ef={ef_val:3d}: Zarc={zarc_tight_rec:.4f}, "
            f"HNSW-InTrav={r_trav:.4f}, HNSW-Post10x={r_post:.4f}"
        )

    return {
        "experiment": "exp1_filtered_premise_selection_cliff",
        "selectivity_sweep": selectivity_sweep,
        "ef_sweep": ef_sweep,
        "detailed_table": detailed_table,
    }


def run_experiment_2(
    db_vectors: np.ndarray,
    db_labels: np.ndarray,
    label_info: dict[int, tuple[int, int, int, bool]],
    decls: list[DeclMeta],
    db_indices: list[int],
    eval_queries: list[EvalQuery],
    zarc_index: ZarcIndex,
    hnsw_index: HNSWFilteredIndex,
    oracle: ExactFloat64Oracle,
    min_pool_size: int = EXP2_MIN_POOL_SIZE,
) -> dict[str, Any]:
    """Run Experiment 2: Borderline-Rank Premise Survival (Stage-1 Top-50 Pool)."""
    exp2_queries, exp2_allowed, pool_sizes = _build_exp2_pool_sets(
        decls=decls,
        db_indices=db_indices,
        db_labels=db_labels,
        label_info=label_info,
        eval_queries=eval_queries,
        min_pool_size=min_pool_size,
    )
    if not exp2_queries:
        raise ValueError("No eligible queries found for Experiment 2 broad axiom-clean pool.")

    q_vecs = np.ascontiguousarray(np.vstack([q.vector for q in exp2_queries]), dtype=np.float32)
    target_lists = [q.db_targets for q in exp2_queries]
    n_db = db_vectors.shape[0]
    nq = len(exp2_queries)

    print(
        f"[Exp 2] Broad axiom-clean pool: n_queries={nq}, "
        f"mean_pool_size={np.mean(pool_sizes):.1f}/{n_db} "
        f"(min={np.min(pool_sizes)}, max={np.max(pool_sizes)})"
    )

    # Exact float64 ranks of gold premises inside each query's broad axiom-clean pool
    exact_rank_maps = oracle.exact_ranks(
        q_vecs, target_ids=target_lists, allowed_labels=exp2_allowed
    )
    oracle_top50, _ = oracle.search_filtered(q_vecs, k=50, allowed_labels=exp2_allowed)

    all_ranks: list[int] = [
        rank for rmap in exact_rank_maps for rank in rmap.values()
    ]
    if not all_ranks:
        raise ValueError("Oracle exact_ranks returned 0 ranked gold premises in Experiment 2.")

    arr_ranks = np.asarray(all_ranks, dtype=np.int64)
    n_premises = int(arr_ranks.size)
    c_1_10 = int(np.sum((arr_ranks >= 1) & (arr_ranks <= 10)))
    c_11_25 = int(np.sum((arr_ranks >= 11) & (arr_ranks <= 25)))
    c_26_50 = int(np.sum((arr_ranks >= 26) & (arr_ranks <= 50)))
    c_gt_50 = int(np.sum(arr_ranks > 50))

    rank_distribution = {
        "1-10": round(c_1_10 / float(n_premises), 6),
        "11-25": round(c_11_25 / float(n_premises), 6),
        "26-50": round(c_26_50 / float(n_premises), 6),
        ">50": round(c_gt_50 / float(n_premises), 6),
    }
    band_totals = {"1-10": c_1_10, "11-25": c_11_25, "26-50": c_26_50}

    print(
        f"[Exp 2] Exact gold premise rank distribution (n={n_premises}): "
        f"1-10={rank_distribution['1-10']:.3f} ({c_1_10}), "
        f"11-25={rank_distribution['11-25']:.3f} ({c_11_25}), "
        f"26-50={rank_distribution['26-50']:.3f} ({c_26_50}), "
        f">50={rank_distribution['>50']:.3f} ({c_gt_50})"
    )

    def _eval_stage1_top50(
        method_key: str,
        display_name: str,
        pred50: np.ndarray,
        verify_zarc: bool = False,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        if verify_zarc:
            v_rec = zarc_index.verify(
                db_vectors, q_vecs, pred50, k=50, allowed_labels=exp2_allowed
            )
            if abs(v_rec - 1.0) > 1e-9:
                raise AssertionError(f"Exp 2 Zarc verify(k=50) failed: {v_rec:.6f}")

        raw_bands = rank_band_recall(pred50, exact_rank_maps, bands=EXP2_BANDS)
        band_survival: dict[str, float] = {}
        dropped_summary: dict[str, Any] = {}
        for band_tuple, band_lbl in zip(EXP2_BANDS, EXP2_BAND_LABELS):
            rate = raw_bands[band_tuple]
            safe_rate = 0.0 if (rate is None or not math.isfinite(rate)) else float(rate)
            band_survival[band_lbl] = round(safe_rate, 6)
            total_b = band_totals[band_lbl]
            survived_b = int(round(safe_rate * total_b)) if total_b > 0 else 0
            dropped_b = total_b - survived_b
            dropped_summary[band_lbl] = {
                "total": total_b,
                "survived": survived_b,
                "silently_dropped": dropped_b,
                "survival_rate": round(safe_rate, 6),
                "drop_rate": round(1.0 - safe_rate, 6) if total_b > 0 else 0.0,
            }

        # Combined borderline (11-50) & rescuable top-50 (1-50) summaries
        borderline_total = c_11_25 + c_26_50
        borderline_survived = (
            dropped_summary["11-25"]["survived"] + dropped_summary["26-50"]["survived"]
        )
        rescuable_total = c_1_10 + borderline_total
        rescuable_survived = dropped_summary["1-10"]["survived"] + borderline_survived

        oracle_rec50 = float(
            np.mean(_compute_per_query_recall_at_k(pred50, oracle_top50, k=50))
        )
        gold_rec50 = recall_at_k(pred50, target_lists, k=50)

        details = {
            "method": display_name,
            "stage1_recall_at_50_vs_oracle": round(oracle_rec50, 6),
            "gold_premise_recall_at_50": round(float(gold_rec50), 6),
            "bands": dropped_summary,
            "borderline_11_50": {
                "total": borderline_total,
                "survived": borderline_survived,
                "silently_dropped": borderline_total - borderline_survived,
                "survival_rate": round(
                    borderline_survived / float(borderline_total), 6
                )
                if borderline_total > 0
                else None,
            },
            "rescuable_1_50": {
                "total": rescuable_total,
                "survived": rescuable_survived,
                "silently_dropped": rescuable_total - rescuable_survived,
                "survival_rate": round(
                    rescuable_survived / float(rescuable_total), 6
                )
                if rescuable_total > 0
                else None,
            },
        }
        print(
            f"  - {method_key:24s}: Top50_Recall={oracle_rec50:.4f}, "
            f"#1-10={band_survival['1-10']:.3f}, "
            f"#11-25={band_survival['11-25']:.3f}, "
            f"#26-50={band_survival['26-50']:.3f}, "
            f"Dropped(11-50)={borderline_total - borderline_survived}/{borderline_total}"
        )
        return band_survival, details

    zarc_pred50 = zarc_index.search(
        q_vecs, k=50, allowed_labels=exp2_allowed, return_stats=False
    )[1]
    hnsw_ef64_pred50, _ = hnsw_index.search_filtered(
        q_vecs, k=50, allowed_labels=exp2_allowed, ef_search=64, mode="filter_callback"
    )
    hnsw_ef128_pred50, _ = hnsw_index.search_filtered(
        q_vecs, k=50, allowed_labels=exp2_allowed, ef_search=128, mode="filter_callback"
    )
    hnsw_post_pred50, _ = hnsw_index.search_filtered(
        q_vecs,
        k=50,
        allowed_labels=exp2_allowed,
        ef_search=64,
        mode="post_filter",
        oversample=10,
    )

    rank_band_survival: dict[str, dict[str, float]] = {}
    per_method_details: dict[str, Any] = {}

    for key, disp, preds, is_zarc in (
        ("zarc_exact", "Zarc (MLX Certified Exclusion)", zarc_pred50, True),
        ("hnsw_in_traversal_ef64", "HNSW (in-traversal filter, ef=64)", hnsw_ef64_pred50, False),
        ("hnsw_in_traversal_ef128", "HNSW (in-traversal filter, ef=128)", hnsw_ef128_pred50, False),
        ("hnsw_post_filter_ef64", "HNSW (10x post-filter, ef=64)", hnsw_post_pred50, False),
    ):
        surv_map, det = _eval_stage1_top50(key, disp, preds, verify_zarc=is_zarc)
        rank_band_survival[key] = surv_map
        per_method_details[key] = det

    return {
        "experiment": "exp2_borderline_rank_survival",
        "rank_distribution": rank_distribution,
        "rank_band_survival": rank_band_survival,
        "pool_stats": {
            "n_queries": nq,
            "n_gold_premises": n_premises,
            "n_db_total": n_db,
            "mean_pool_size": round(float(np.mean(pool_sizes)), 2),
            "min_pool_size": int(np.min(pool_sizes)),
            "max_pool_size": int(np.max(pool_sizes)),
            "mean_pool_selectivity_pct": round(float(np.mean(pool_sizes)) / float(n_db) * 100.0, 4),
        },
        "rank_distribution_details": {
            "counts": {
                "1-10": c_1_10,
                "11-25": c_11_25,
                "26-50": c_26_50,
                ">50": c_gt_50,
            },
            "median_exact_rank": round(float(np.median(arr_ranks)), 2),
            "mean_exact_rank": round(float(np.mean(arr_ranks)), 2),
            "p90_exact_rank": round(float(np.percentile(arr_ranks, 90)), 2),
            "borderline_11_50_share": round((c_11_25 + c_26_50) / float(n_premises), 6),
        },
        "per_method_details": per_method_details,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Experiments 1 & 2 (Filtered Premise Selection & Borderline Rank Survival)."
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=REPO_ROOT / "data" / "embeddings" / "lean_corpus.npz",
        help="Path to lean_corpus.npz",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=REPO_ROOT / "data" / "embeddings" / "metadata.json",
        help="Path to metadata.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory for exp1_filtered_premise.json and exp2_borderline_ranks.json",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "mlx", "numpy", "cuda_libcertex"),
        help="ZarcIndex execution backend (default: auto)",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=300,
        help="Maximum held-out theorem queries to evaluate (default: 300)",
    )
    parser.add_argument(
        "--max-latency-queries",
        type=int,
        default=100,
        help="Number of queries used for per-query latency timing in Exp 1 (default: 100)",
    )
    parser.add_argument(
        "--exp2-min-pool",
        type=int,
        default=EXP2_MIN_POOL_SIZE,
        help="Minimum broad axiom-clean candidate pool size for Exp 2 (default: 5000)",
    )
    parser.add_argument(
        "--hnsw-m",
        type=int,
        default=16,
        help="HNSW M parameter (default: 16)",
    )
    parser.add_argument(
        "--hnsw-ef-construction",
        type=int,
        default=200,
        help="HNSW ef_construction parameter (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    print(f"Loading corpus from {args.npz} and {args.metadata}...")
    card_embeddings, decls, pairs, corpus_info = _load_corpus_bundle(args.npz, args.metadata)

    # Filter out zero-norm / non-finite DB embeddings safely while tracking index map
    norms = np.linalg.norm(card_embeddings, axis=1)
    valid_mask = (norms > 0.0) & np.all(np.isfinite(card_embeddings), axis=1)
    if not np.all(valid_mask):
        n_bad = int(np.count_nonzero(~valid_mask))
        print(f"[warn] Filtering {n_bad} zero/non-finite card embeddings.")

    db_indices_raw, selected_raw_pairs = _select_eval_queries(
        decls=decls,
        pairs=pairs,
        max_queries=args.max_queries,
        seed=args.seed,
    )
    db_indices = [idx for idx in db_indices_raw if valid_mask[idx]]
    orig_to_db = {orig_idx: pos for pos, orig_idx in enumerate(db_indices)}

    clean_pairs: list[tuple[int, tuple[int, ...], np.ndarray]] = []
    for q_orig, targets, q_vec in selected_raw_pairs:
        kept_t = tuple(t for t in targets if t in orig_to_db)
        if kept_t:
            clean_pairs.append((q_orig, kept_t, q_vec))
    if not clean_pairs:
        raise RuntimeError("No held-out evaluation queries remained after filtering valid DB vectors.")

    (
        db_labels,
        label_info,
        query_topic_map,
        query_sub_map,
        query_cell_map,
        label_diag,
    ) = _assign_hierarchical_labels(decls, db_indices, clean_pairs)

    eval_queries = [
        EvalQuery(
            orig_idx=q_orig,
            vector=q_vec,
            meta=decls[q_orig],
            db_targets=tuple(orig_to_db[t] for t in targets),
            topic_id=query_topic_map[q_orig],
            sub_bucket_id=query_sub_map[q_orig],
            cone_cell_id=query_cell_map[q_orig],
        )
        for q_orig, targets, q_vec in clean_pairs
    ]

    db_vectors = np.ascontiguousarray(card_embeddings[db_indices], dtype=np.float32)
    n_db, dim = db_vectors.shape
    print(
        f"Prepared DB={n_db} declarations (dim={dim}), "
        f"held_out_queries={len(eval_queries)}, "
        f"unique_partition_labels={label_diag['n_unique_partition_labels']}."
    )

    t0 = time.perf_counter()
    zarc_index = ZarcIndex(
        dim=dim,
        metric="cosine",
        backend=args.backend,
        width="auto",
        anchor_stride=16,
        partition_labels=True,
        seed=args.seed,
    )
    zarc_index.add(db_vectors, labels=db_labels)
    zarc_build_s = time.perf_counter() - t0
    print(f"Built ZarcIndex (backend={zarc_index.backend}, width={zarc_index.width}) in {zarc_build_s:.2f}s.")

    t0 = time.perf_counter()
    hnsw_index = HNSWFilteredIndex(space="cosine", random_seed=args.seed).build(
        db_vectors,
        labels=db_labels,
        M=args.hnsw_m,
        ef_construction=args.hnsw_ef_construction,
    )
    hnsw_build_s = time.perf_counter() - t0
    print(
        f"Built HNSWFilteredIndex (M={args.hnsw_m}, ef_construction={args.hnsw_ef_construction}) "
        f"in {hnsw_build_s:.2f}s."
    )

    oracle = ExactFloat64Oracle(space="cosine").build(db_vectors, labels=db_labels)

    exp1_payload = run_experiment_1(
        db_vectors=db_vectors,
        db_labels=db_labels,
        label_info=label_info,
        decls=decls,
        db_indices=db_indices,
        eval_queries=eval_queries,
        zarc_index=zarc_index,
        hnsw_index=hnsw_index,
        oracle=oracle,
        max_lat_queries=args.max_latency_queries,
        seed=args.seed,
    )
    exp1_payload["metadata"] = {
        "corpus_npz": str(args.npz),
        "corpus_metadata": str(args.metadata),
        "corpus_info": corpus_info,
        "n_total_corpus": len(decls),
        "n_db": n_db,
        "n_queries": len(eval_queries),
        "dim": dim,
        "zarc_backend": zarc_index.backend,
        "zarc_width": zarc_index.width,
        "hnsw_M": args.hnsw_m,
        "hnsw_ef_construction": args.hnsw_ef_construction,
        "zarc_build_s": round(zarc_build_s, 3),
        "hnsw_build_s": round(hnsw_build_s, 3),
        "label_diagnostics": label_diag,
    }
    exp1_path = args.results_dir / "exp1_filtered_premise.json"
    _write_json(exp1_path, exp1_payload)
    print(f"Saved Experiment 1 results -> {exp1_path}")

    exp2_payload = run_experiment_2(
        db_vectors=db_vectors,
        db_labels=db_labels,
        label_info=label_info,
        decls=decls,
        db_indices=db_indices,
        eval_queries=eval_queries,
        zarc_index=zarc_index,
        hnsw_index=hnsw_index,
        oracle=oracle,
        min_pool_size=args.exp2_min_pool,
    )
    exp2_payload["metadata"] = {
        "corpus_npz": str(args.npz),
        "corpus_metadata": str(args.metadata),
        "corpus_info": corpus_info,
        "dim": dim,
        "zarc_backend": zarc_index.backend,
        "zarc_width": zarc_index.width,
        "hnsw_M": args.hnsw_m,
        "hnsw_ef_construction": args.hnsw_ef_construction,
        "label_diagnostics": label_diag,
    }
    exp2_path = args.results_dir / "exp2_borderline_ranks.json"
    _write_json(exp2_path, exp2_payload)
    print(f"Saved Experiment 2 results -> {exp2_path}")

    print(f"Completed Experiments 1 & 2 in {time.perf_counter() - t_start:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
