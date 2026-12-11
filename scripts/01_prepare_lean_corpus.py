#!/usr/bin/env python3
"""Prepare, filter, and embed a stratified slice of formal-papers-2021 + PaperLib."""

from __future__ import annotations

import dataclasses
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zarc_lean.lean_parser import (  # noqa: E402
    LeanDeclaration,
    extract_premise_pairs,
    format_asymmetric_query,
    format_declaration_card,
    parse_lean_file,
)

RAW_2021_DIR = REPO_ROOT / "data" / "raw" / "formal-papers-2021"
RAW_PAPERLIB_ROOT = REPO_ROOT / "data" / "raw" / "formal-papers"
RAW_PAPERLIB_DIR = RAW_PAPERLIB_ROOT / "PaperLib"

EMBEDDINGS_DIR = REPO_ROOT / "data" / "embeddings"
RESULTS_DIR = REPO_ROOT / "results"

SEED = 42
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
TOP_10_TOPICS = [
    "math.OC",
    "math.CO",
    "cs.IT",
    "math.NA",
    "math.NT",
    "math.PR",
    "math.AG",
    "math.FA",
    "math.GR",
    "math.ST",
]
PAPERLIB_DOMAINS = [
    "Algebra",
    "Combinatorics",
    "InformationTheory",
    "LinearAlgebra",
    "NumberTheory",
    "Optimization",
    "Probability",
]

TARGET_STD_PAPERS = 250
TARGET_PAPER_DECLS = 16500
TARGET_PAPERLIB_DECLS = 11000
DOC_SUBSET_SIZE = 5000
MAX_PREMISE_QUERIES = 1000

JINA_CODE_MODEL = "jinaai/jina-embeddings-v2-base-code"
BGE_SMALL_MODEL = "BAAI/bge-small-en-v1.5"

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_MEGA_FILE_RE = re.compile(r"(?m)^\s*(?:public\s+)?megatheorem\b|@\[[^\]]*megatheorem")


def _extract_topic(meta: dict[str, Any]) -> str:
    cls = meta.get("classification") or {}
    arxiv_cats = cls.get("arxiv") or []
    if isinstance(arxiv_cats, str):
        arxiv_cats = [arxiv_cats]
    if arxiv_cats:
        topic = str(arxiv_cats[0]).strip()
        return "math.ST" if topic == "stat.TH" else topic

    for src in meta.get("sources") or []:
        venue = str(src.get("venue") or "")
        match = re.search(r"arXiv\s+([A-Za-z-]+(?:\.[A-Za-z-]+)?)", venue)
        if match:
            topic = match.group(1).strip()
            return "math.ST" if topic == "stat.TH" else topic
    return "unknown"


def _scan_2021_papers() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Scan all formal-papers-2021 formalization.yaml files."""
    nonstd_papers: list[dict[str, Any]] = []
    std_by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for yaml_path in sorted(RAW_2021_DIR.glob("*/*/formalization.yaml")):
        meta = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}
        axioms = meta.get("status", {}).get("axioms", []) or []
        is_nonstd = any(ax not in STANDARD_AXIOMS for ax in axioms)
        topic = _extract_topic(meta)
        paper_dir = yaml_path.parent
        record = {
            "paper_id": paper_dir.name,
            "paper_dir": paper_dir,
            "topic": topic,
            "is_nonstd": is_nonstd,
            "axioms": list(axioms),
        }
        if is_nonstd:
            nonstd_papers.append(record)
        else:
            std_by_topic[topic].append(record)

    return nonstd_papers, std_by_topic


def _sample_stratified_std_papers(
    std_by_topic: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    total_target: int = TARGET_STD_PAPERS,
) -> list[dict[str, Any]]:
    """Water-fill stratified sample across TOP_10_TOPICS."""
    pools: dict[str, list[dict[str, Any]]] = {}
    for topic in TOP_10_TOPICS:
        items = list(std_by_topic.get(topic, []))
        rng.shuffle(items)
        pools[topic] = items

    selected: list[dict[str, Any]] = []
    remaining_topics = list(TOP_10_TOPICS)
    remaining_budget = total_target

    while remaining_topics and remaining_budget > 0:
        per_topic = max(1, remaining_budget // len(remaining_topics))
        progressed = False
        next_topics: list[str] = []
        for topic in remaining_topics:
            if remaining_budget <= 0:
                break
            pool = pools[topic]
            take = min(per_topic, len(pool), remaining_budget)
            if take > 0:
                selected.extend(pool[:take])
                pools[topic] = pool[take:]
                remaining_budget -= take
                progressed = True
            if pools[topic]:
                next_topics.append(topic)
        if not progressed:
            break
        remaining_topics = next_topics

    return selected


def _module_name_for_paper_file(lean_path: Path, paper_dir: Path) -> str:
    rel = lean_path.relative_to(paper_dir).with_suffix("")
    return ".".join(rel.parts)


def _toposort_paper_files(
    parsed_files: list[tuple[str, list[LeanDeclaration]]],
) -> list[tuple[str, list[LeanDeclaration]]]:
    """Order a paper's .lean files so imported intra-paper modules come first."""
    mod_to_idx = {mod: idx for idx, (mod, _) in enumerate(parsed_files)}
    n = len(parsed_files)
    deps: list[set[int]] = [set() for _ in range(n)]
    rdeps: list[list[int]] = [[] for _ in range(n)]

    for idx, (mod, decls) in enumerate(parsed_files):
        if not decls:
            continue
        for imp in decls[0].imports:
            dep_idx = mod_to_idx.get(imp)
            if dep_idx is not None and dep_idx != idx and dep_idx not in deps[idx]:
                deps[idx].add(dep_idx)
                rdeps[dep_idx].append(idx)

    indeg = [len(deps[i]) for i in range(n)]
    queue = [i for i in range(n) if indeg[i] == 0]
    order: list[int] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for nxt in rdeps[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(order) < n:
        seen = set(order)
        for i in range(n):
            if i not in seen:
                order.append(i)

    return [parsed_files[i] for i in order]


def _collect_paper_declarations(
    nonstd_papers: list[dict[str, Any]],
    std_papers: list[dict[str, Any]],
) -> tuple[list[LeanDeclaration], dict[str, str], dict[str, str]]:
    """Parse selected 2021 papers, keeping all nonstd decls and water-filling std decls."""
    all_decls: list[LeanDeclaration] = []
    file_to_module: dict[str, str] = {}
    paper_to_topic: dict[str, str] = {}

    # 1. All 20 non-standard-axiom papers (complete)
    for rec in nonstd_papers:
        paper_id = rec["paper_id"]
        paper_dir = rec["paper_dir"]
        paper_to_topic[paper_id] = rec["topic"]
        raw_files: list[tuple[str, list[LeanDeclaration]]] = []
        for lf in sorted(paper_dir.rglob("*.lean")):
            mod = _module_name_for_paper_file(lf, paper_dir)
            decls = parse_lean_file(lf, root=RAW_2021_DIR, library_kind="paper")
            for d in decls:
                d.paper_id = paper_id
                if not d.uses_sorry and d.axiom_tier == 0:
                    d.axiom_tier = 1
                file_to_module[d.file_path] = mod
            if decls:
                raw_files.append((mod, decls))
        for _, decls in _toposort_paper_files(raw_files):
            all_decls.extend(decls)

    nonstd_count = len(all_decls)

    # 2. Stratified standard-axiom papers, water-filled to hit TARGET_PAPER_DECLS
    std_parsed: list[list[LeanDeclaration]] = []
    for rec in std_papers:
        paper_id = rec["paper_id"]
        paper_dir = rec["paper_dir"]
        paper_to_topic[paper_id] = rec["topic"]
        raw_files = []
        for lf in sorted(paper_dir.rglob("*.lean")):
            mod = _module_name_for_paper_file(lf, paper_dir)
            decls = parse_lean_file(lf, root=RAW_2021_DIR, library_kind="paper")
            for d in decls:
                d.paper_id = paper_id
                file_to_module[d.file_path] = mod
            if decls:
                raw_files.append((mod, decls))
        ordered: list[LeanDeclaration] = []
        for _, decls in _toposort_paper_files(raw_files):
            ordered.extend(decls)
        if ordered:
            std_parsed.append(ordered)

    remaining_budget = max(0, TARGET_PAPER_DECLS - nonstd_count)
    # Find water-fill cap per standard paper
    caps = [0] * len(std_parsed)
    active = list(range(len(std_parsed)))
    while active and remaining_budget > 0:
        share = max(1, remaining_budget // len(active))
        next_active = []
        progressed = False
        for idx in active:
            if remaining_budget <= 0:
                break
            avail = len(std_parsed[idx]) - caps[idx]
            give = min(share, avail, remaining_budget)
            if give > 0:
                caps[idx] += give
                remaining_budget -= give
                progressed = True
            if caps[idx] < len(std_parsed[idx]):
                next_active.append(idx)
        if not progressed:
            break
        active = next_active

    for idx, cap in enumerate(caps):
        if cap > 0:
            all_decls.extend(std_parsed[idx][:cap])

    return all_decls, file_to_module, paper_to_topic


def _collect_paperlib_declarations(
    paper_decls: list[LeanDeclaration],
    rng: random.Random,
) -> tuple[list[LeanDeclaration], dict[str, str], dict[str, str]]:
    """Collect PaperLib megatheorem files, imported PaperLib files, and stratified domain sample."""
    imported_mods: set[str] = set()
    for d in paper_decls:
        for imp in d.imports:
            if imp.startswith("PaperLib.") and not imp.startswith("PaperLib.Meta"):
                imported_mods.add(imp)

    mega_paths: list[Path] = []
    domain_pools: dict[str, list[Path]] = defaultdict(list)

    for lf in sorted(RAW_PAPERLIB_DIR.rglob("*.lean")):
        rel = lf.relative_to(RAW_PAPERLIB_DIR)
        domain = rel.parts[0]
        if domain == "Meta" or lf.name == "Meta.lean":
            continue
        mod = ".".join(lf.relative_to(RAW_PAPERLIB_ROOT).with_suffix("").parts)
        txt = lf.read_text(encoding="utf-8", errors="ignore")
        if _MEGA_FILE_RE.search(txt) or mod in imported_mods:
            mega_paths.append(lf)
        elif domain in PAPERLIB_DOMAINS:
            domain_pools[domain].append(lf)

    lib_decls: list[LeanDeclaration] = []
    file_to_module: dict[str, str] = {}
    paper_to_topic: dict[str, str] = {}
    seen_files: set[Path] = set()

    def parse_and_add(lf: Path) -> int:
        if lf in seen_files:
            return 0
        seen_files.add(lf)
        domain = lf.relative_to(RAW_PAPERLIB_DIR).parts[0]
        mod = ".".join(lf.relative_to(RAW_PAPERLIB_ROOT).with_suffix("").parts)
        decls = parse_lean_file(lf, root=RAW_PAPERLIB_ROOT, library_kind="paperlib")
        for d in decls:
            file_to_module[d.file_path] = mod
            paper_to_topic[d.paper_id] = f"PaperLib.{domain}"
        lib_decls.extend(decls)
        return len(decls)

    for lf in mega_paths:
        parse_and_add(lf)

    # Also pull 1-hop PaperLib imports of the megatheorem/imported files while under budget
    one_hop_mods: set[str] = set()
    for d in lib_decls:
        for imp in d.imports:
            if imp.startswith("PaperLib.") and not imp.startswith("PaperLib.Meta"):
                one_hop_mods.add(imp)
    for mod in sorted(one_hop_mods):
        if len(lib_decls) >= TARGET_PAPERLIB_DECLS - 2000:
            break
        candidate = RAW_PAPERLIB_ROOT / Path(*mod.split(".")).with_suffix(".lean")
        if candidate.exists():
            parse_and_add(candidate)

    # Stratified round-robin sampling across the 7 PaperLib domains to reach TARGET_PAPERLIB_DECLS
    for dom in PAPERLIB_DOMAINS:
        rng.shuffle(domain_pools[dom])

    domain_cursors = {dom: 0 for dom in PAPERLIB_DOMAINS}
    while len(lib_decls) < TARGET_PAPERLIB_DECLS:
        progressed = False
        for dom in PAPERLIB_DOMAINS:
            if len(lib_decls) >= TARGET_PAPERLIB_DECLS:
                break
            pool = domain_pools[dom]
            cur = domain_cursors[dom]
            while cur < len(pool) and pool[cur] in seen_files:
                cur += 1
            if cur < len(pool):
                parse_and_add(pool[cur])
                domain_cursors[dom] = cur + 1
                progressed = True
        if not progressed:
            break

    return lib_decls, file_to_module, paper_to_topic


def _build_import_cones(
    decls: list[LeanDeclaration],
    file_to_module: dict[str, str],
) -> tuple[dict[str, set[str]], dict[str, list[int]]]:
    """Compute transitive corpus module import cones and module -> declaration indices."""
    module_imports: dict[str, set[str]] = {}
    module_decl_indices: dict[str, list[int]] = defaultdict(list)

    for idx, d in enumerate(decls):
        mod = file_to_module[d.file_path]
        module_decl_indices[mod].append(idx)
        if mod not in module_imports:
            module_imports[mod] = set(d.imports)

    corpus_mods = set(module_decl_indices.keys())
    cone_cache: dict[str, set[str]] = {}

    for start_mod in corpus_mods:
        visited: set[str] = {start_mod}
        stack = [start_mod]
        while stack:
            cur = stack.pop()
            for imp in module_imports.get(cur, ()):
                if imp in corpus_mods and imp not in visited:
                    visited.add(imp)
                    stack.append(imp)
        cone_cache[start_mod] = visited

    return cone_cache, module_decl_indices


def _build_premise_queries(
    decls: list[LeanDeclaration],
    file_to_module: dict[str, str],
    paper_to_topic: dict[str, str],
    topic_to_id: dict[str, int],
) -> list[dict[str, Any]]:
    """Filter extract_premise_pairs to import-cone reachable targets and rank top queries."""
    raw_pairs = extract_premise_pairs(decls)
    cone_cache, module_decl_indices = _build_import_cones(decls, file_to_module)

    candidates: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for pair in raw_pairs:
        q_idx = pair["query_decl_idx"]
        q = decls[q_idx]
        q_mod = file_to_module[q.file_path]
        cone_mods = cone_cache[q_mod]

        allowed_indices: list[int] = []
        allowed_set: set[int] = set()
        for mod in sorted(cone_mods):
            for idx in module_decl_indices[mod]:
                if idx == q_idx:
                    continue
                if mod == q_mod and idx > q_idx:
                    continue
                allowed_indices.append(idx)
                allowed_set.add(idx)

        gold_indices = [t for t in pair["target_lemma_indices"] if t in allowed_set and t != q_idx]
        if not gold_indices:
            continue

        has_paperlib = any(decls[t].library_kind == "paperlib" for t in gold_indices)
        has_cross_mod = any(file_to_module[decls[t].file_path] != q_mod for t in gold_indices)
        topic = paper_to_topic.get(q.paper_id, "unknown")

        rank_key = (
            1 if has_paperlib else 0,
            1 if has_cross_mod else 0,
            len(gold_indices),
        )
        candidates.append(
            (
                rank_key,
                {
                    "query_idx": q_idx,
                    "gold_target_indices": gold_indices,
                    "gold_indices": gold_indices,
                    "query_name": q.full_name,
                    "target_names": [decls[t].full_name for t in gold_indices],
                    "paper_id": q.paper_id,
                    "topic_id": topic_to_id[topic],
                    "topic": topic,
                    "import_cone_modules": sorted(cone_mods),
                    "allowed_import_cone_indices": allowed_indices,
                    "has_cross_module_target": has_cross_mod,
                    "has_paperlib_target": has_paperlib,
                },
            )
        )

    candidates.sort(key=lambda item: (item[0], -item[1]["query_idx"]), reverse=True)
    selected = [item[1] for item in candidates[:MAX_PREMISE_QUERIES]]
    selected.sort(key=lambda item: item["query_idx"])
    return selected


def _select_doc_subset_indices(
    decls: list[LeanDeclaration],
    premise_queries: list[dict[str, Any]],
    rng: random.Random,
    subset_size: int = DOC_SUBSET_SIZE,
) -> np.ndarray:
    """Select 5,000 cards for Exp 4 docstring ablation, prioritizing docstring-bearing cards."""
    priority: list[int] = []
    seen: set[int] = set()

    for q in premise_queries:
        for idx in [q["query_idx"], *q["gold_target_indices"]]:
            if idx not in seen and decls[idx].docstring:
                seen.add(idx)
                priority.append(idx)

    other_with_doc = [i for i, d in enumerate(decls) if i not in seen and d.docstring]
    rng.shuffle(other_with_doc)
    priority.extend(other_with_doc)

    if len(priority) < subset_size:
        without_doc = [i for i in range(len(decls)) if i not in set(priority)]
        rng.shuffle(without_doc)
        priority.extend(without_doc)

    chosen = sorted(priority[: min(subset_size, len(decls))])
    return np.asarray(chosen, dtype=np.int64)


def _l2_normalize_f32(arr: np.ndarray) -> np.ndarray:
    arr_f32 = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr_f32, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    out = np.where(norms == 0.0, 0.0, arr_f32 / safe)
    return np.ascontiguousarray(out, dtype=np.float32)


def _load_embedding_model_with_benchmark(
    sample_cards: list[str],
    total_cards: int,
) -> tuple[SentenceTransformer, str, int, dict[str, Any]]:
    """Benchmark jina-code on 256 cards; fall back cleanly to bge-small-en-v1.5 if blocked/slow."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_kwargs: dict[str, Any] = {"torch_dtype": torch.float16} if device == "mps" else {}
    bench_info: dict[str, Any] = {"device": device, "jina_attempted": True}

    try:
        t0 = time.perf_counter()
        jina = SentenceTransformer(
            JINA_CODE_MODEL,
            trust_remote_code=True,
            local_files_only=True,
            device=device,
            model_kwargs=model_kwargs,
        )
        jina.max_seq_length = 256
        _ = jina.encode(sample_cards[:8], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
        if device == "mps":
            torch.mps.synchronize()
        t_bench0 = time.perf_counter()
        _ = jina.encode(sample_cards[:256], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        if device == "mps":
            torch.mps.synchronize()
        bench_s = time.perf_counter() - t_bench0
        est_full_s = bench_s * (total_cards / min(256, len(sample_cards)))
        bench_info["jina_256_sec"] = round(bench_s, 3)
        bench_info["jina_est_full_sec"] = round(est_full_s, 2)
        if est_full_s <= 150.0:
            dim = jina.get_sentence_embedding_dimension()
            bench_info["selected_reason"] = "jina_within_150s_budget"
            return jina, JINA_CODE_MODEL, int(dim), bench_info
        bench_info["jina_fallback_reason"] = f"estimated_full_sec={est_full_s:.1f}s > 150s"
    except Exception as exc:
        bench_info["jina_fallback_reason"] = f"{type(exc).__name__}: {exc}"

    t_bge0 = time.perf_counter()
    bge = SentenceTransformer(
        BGE_SMALL_MODEL,
        local_files_only=True,
        device=device,
        model_kwargs=model_kwargs,
    )
    bge.max_seq_length = 256
    _ = bge.encode(sample_cards[:8], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    t_bench0 = time.perf_counter()
    _ = bge.encode(sample_cards[:256], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    bge_bench_s = time.perf_counter() - t_bench0
    bench_info["bge_load_sec"] = round(t_bench0 - t_bge0, 3)
    bench_info["bge_256_sec"] = round(bge_bench_s, 3)
    bench_info["selected_reason"] = "fallback_to_bge_small_en_v1_5"
    dim = bge.get_sentence_embedding_dimension()
    return bge, BGE_SMALL_MODEL, int(dim), bench_info


def main() -> None:
    t_start = time.perf_counter()
    rng = random.Random(SEED)

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Scanning formal-papers-2021 metadata...")
    nonstd_papers, std_by_topic = _scan_2021_papers()
    std_papers = _sample_stratified_std_papers(std_by_topic, rng, total_target=TARGET_STD_PAPERS)
    print(f"  Selected {len(nonstd_papers)} nonstd papers + {len(std_papers)} stratified std papers")

    print("[2/6] Parsing 2021 paper Lean files...")
    paper_decls, paper_file_to_mod, paper_to_topic = _collect_paper_declarations(nonstd_papers, std_papers)
    print(f"  Collected {len(paper_decls)} paper declarations")

    print("[3/6] Parsing PaperLib files (megatheorems + imports + 7-domain sample)...")
    lib_decls, lib_file_to_mod, lib_paper_to_topic = _collect_paperlib_declarations(paper_decls, rng)
    print(f"  Collected {len(lib_decls)} PaperLib declarations")

    decls = paper_decls + lib_decls
    file_to_module = {**paper_file_to_mod, **lib_file_to_mod}
    paper_to_topic.update(lib_paper_to_topic)

    # Build deterministic integer ID maps
    all_topics = sorted({paper_to_topic.get(d.paper_id, "unknown") for d in decls})
    topic_to_id = {t: i for i, t in enumerate(all_topics)}
    id_to_topic = {i: t for t, i in topic_to_id.items()}

    all_papers = sorted({d.paper_id for d in decls})
    paper_to_id = {p: i for i, p in enumerate(all_papers)}
    id_to_paper = {i: p for p, i in paper_to_id.items()}

    print("[4/6] Formatting declaration cards (signature_only & signature_plus_doc)...")
    sig_only_cards: list[str] = []
    sig_plus_doc_cards: list[str] = []
    for d in decls:
        topic_str = paper_to_topic.get(d.paper_id, "unknown")
        no_doc_decl = dataclasses.replace(d, docstring="") if d.docstring else d
        card_no_doc = format_declaration_card(no_doc_decl, topic_hint=topic_str)
        assert "Docstring:" not in card_no_doc
        sig_only_cards.append(card_no_doc)
        sig_plus_doc_cards.append(format_declaration_card(d, topic_hint=topic_str))

    print("[5/6] Extracting real premise-selection queries (import-cone verified)...")
    premise_queries = _build_premise_queries(decls, file_to_module, paper_to_topic, topic_to_id)
    doc_subset_indices = _select_doc_subset_indices(decls, premise_queries, rng, subset_size=DOC_SUBSET_SIZE)
    print(f"  Extracted {len(premise_queries)} premise queries; selected {len(doc_subset_indices)} doc ablation cards")

    print("[6/6] Benchmarking & running embedding model...")
    model, model_name, emb_dim, bench_info = _load_embedding_model_with_benchmark(
        sig_only_cards, total_cards=len(sig_only_cards)
    )
    print(f"  Using embedding model: {model_name} (dim={emb_dim}, device={bench_info['device']})")

    t_emb0 = time.perf_counter()
    raw_embs = model.encode(
        sig_only_cards,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if bench_info["device"] == "mps":
        torch.mps.synchronize()
    t_emb_all = time.perf_counter() - t_emb0

    doc_cards_subset = [sig_plus_doc_cards[int(idx)] for idx in doc_subset_indices]
    t_doc0 = time.perf_counter()
    raw_doc_embs = model.encode(
        doc_cards_subset,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if bench_info["device"] == "mps":
        torch.mps.synchronize()
    t_emb_doc = time.perf_counter() - t_doc0

    asym_query_texts = [
        format_asymmetric_query(decls[q["query_idx"]], include_docstring=False)
        for q in premise_queries
    ]
    raw_query_embs = (
        model.encode(
            asym_query_texts,
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if asym_query_texts
        else np.zeros((0, emb_dim), dtype=np.float32)
    )
    if bench_info["device"] == "mps":
        torch.mps.synchronize()

    embeddings = _l2_normalize_f32(raw_embs)
    doc_embeddings_subset = _l2_normalize_f32(raw_doc_embs)
    asymmetric_query_embeddings = _l2_normalize_f32(raw_query_embs)

    max_norm_err = float(np.max(np.abs(np.linalg.norm(embeddings, axis=1) - 1.0)))

    axiom_tier = np.asarray([d.axiom_tier for d in decls], dtype=np.int32)
    topic_id = np.asarray([topic_to_id[paper_to_topic.get(d.paper_id, "unknown")] for d in decls], dtype=np.int32)
    paper_id_int = np.asarray([paper_to_id[d.paper_id] for d in decls], dtype=np.int32)
    library_kind_int = np.asarray([0 if d.library_kind == "paper" else 1 for d in decls], dtype=np.int32)
    sig_len_chars = np.asarray([len(d.signature) for d in decls], dtype=np.int32)

    npz_path = EMBEDDINGS_DIR / "lean_corpus.npz"
    np.savez_compressed(
        npz_path,
        embeddings=embeddings,
        doc_embeddings_subset=doc_embeddings_subset,
        doc_subset_indices=doc_subset_indices,
        asymmetric_query_embeddings=asymmetric_query_embeddings,
        axiom_tier=axiom_tier,
        topic_id=topic_id,
        paper_id_int=paper_id_int,
        library_kind_int=library_kind_int,
        sig_len_chars=sig_len_chars,
    )

    decl_summaries = [
        {
            "idx": idx,
            "full_name": d.full_name,
            "short_name": d.short_name,
            "kind": d.kind,
            "library_kind": d.library_kind,
            "paper_id": d.paper_id,
            "paper_id_int": int(paper_id_int[idx]),
            "topic": paper_to_topic.get(d.paper_id, "unknown"),
            "topic_id": int(topic_id[idx]),
            "axiom_tier": int(d.axiom_tier),
            "uses_sorry": bool(d.uses_sorry),
            "has_docstring": bool(d.docstring),
            "sig_len_chars": int(sig_len_chars[idx]),
            "file_path": d.file_path,
            "module_name": file_to_module[d.file_path],
            "attributes": list(d.attributes),
        }
        for idx, d in enumerate(decls)
    ]

    metadata_payload = {
        "model_name": model_name,
        "embedding_dim": emb_dim,
        "num_declarations": len(decls),
        "library_kind_map": {"paper": 0, "paperlib": 1},
        "topic_to_id": topic_to_id,
        "id_to_topic": {str(k): v for k, v in id_to_topic.items()},
        "paper_to_id": paper_to_id,
        "id_to_paper": {str(k): v for k, v in id_to_paper.items()},
        "declarations": decl_summaries,
        "premise_queries": premise_queries,
    }
    meta_path = EMBEDDINGS_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Compute rich corpus summary
    kind_counts = Counter(d.kind for d in decls)
    tier_counts = Counter(int(x) for x in axiom_tier.tolist())
    topic_counts = Counter(paper_to_topic.get(d.paper_id, "unknown") for d in decls)
    paperlib_dom_counts = Counter(
        d.paper_id.split(".")[1] for d in lib_decls if len(d.paper_id.split(".")) >= 2
    )
    total_wall = time.perf_counter() - t_start

    summary = {
        "seed": SEED,
        "total_declarations": len(decls),
        "paper_declarations": len(paper_decls),
        "paperlib_declarations": len(lib_decls),
        "num_unique_papers_and_modules": len(all_papers),
        "num_2021_nonstd_papers": len(nonstd_papers),
        "num_2021_std_papers_sampled": len(std_papers),
        "num_2021_std_papers_with_decls": len({d.paper_id for d in paper_decls}) - len(nonstd_papers),
        "declaration_kinds": dict(sorted(kind_counts.items())),
        "axiom_tier_counts": {str(k): v for k, v in sorted(tier_counts.items())},
        "megatheorem_decl_count": sum(1 for d in decls if d.kind == "megatheorem"),
        "megatheorem_corollary_count": sum(1 for d in decls if "megatheorem_corollary" in d.attributes),
        "declarations_with_docstring": sum(1 for d in decls if d.docstring),
        "doc_ablation_subset_size": int(len(doc_subset_indices)),
        "doc_ablation_subset_with_docstring": sum(1 for i in doc_subset_indices if decls[int(i)].docstring),
        "premise_queries": {
            "count": len(premise_queries),
            "with_cross_module_target": sum(1 for q in premise_queries if q["has_cross_module_target"]),
            "with_paperlib_target": sum(1 for q in premise_queries if q["has_paperlib_target"]),
            "avg_gold_targets": round(
                float(np.mean([len(q["gold_target_indices"]) for q in premise_queries])), 3
            )
            if premise_queries
            else 0.0,
            "avg_import_cone_size": round(
                float(np.mean([len(q["allowed_import_cone_indices"]) for q in premise_queries])), 2
            )
            if premise_queries
            else 0.0,
        },
        "topic_declaration_counts": dict(sorted(topic_counts.items())),
        "paperlib_domain_declaration_counts": dict(sorted(paperlib_dom_counts.items())),
        "embedding": {
            "model_name": model_name,
            "embedding_dim": emb_dim,
            "dtype": "float32",
            "max_l2_norm_error": max_norm_err,
            "encode_all_sig_only_sec": round(t_emb_all, 2),
            "encode_doc_subset_sec": round(t_emb_doc, 2),
            "benchmark": bench_info,
        },
        "total_wall_clock_sec": round(total_wall, 2),
        "artifacts": {
            "npz_path": str(npz_path),
            "metadata_path": str(meta_path),
        },
    }
    summary_path = RESULTS_DIR / "corpus_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {total_wall:.2f}s! Summary written to {summary_path}")


if __name__ == "__main__":
    main()
