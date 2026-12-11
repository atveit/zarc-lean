# zarc-lean

Companion benchmark and reference repository for **"Exact Retrieval for Formal Math: Prototyping Zarc on a Slice of Google's Lean 4 Repositories"** ([blog post](https://amund.blog/exact-retrieval-zarc-lean4-formal-math/)).

<p align="center">
  <img src="figures/fig_lean_filtered_premise_cliff.png" alt="Filtered Lean 4 Premise Cliff — Zarc Exact Certified Exclusion vs. Filtered HNSW on 38,591 real declarations from google-deepmind/formal-papers" width="100%" />
</p>

> **Series & Sibling Companions:**
> - **Series Overview:** [Exact Retrieval Across Docs, Code, and Math](https://amund.blog/exact-retrieval-across-docs-code-math/)
> - **RAG Companion:** [atveit/zarc-rag](https://github.com/atveit/zarc-rag)
> - **Code Companion:** [atveit/zarc-code](https://github.com/atveit/zarc-code)

---

## What's Inside

- **Exact Zarc Certified Exclusion ([`src/zarc_lean/certex_backend.py`](src/zarc_lean/certex_backend.py))**
  - Implements Zarc ([arXiv:2611.29252](https://arxiv.org/abs/2611.29252) — Appendices A, B, D, F, K & [`hpdic/libcertex`](https://github.com/hpdic/libcertex)) via `ZarcIndex`, `SearchStats`, `kDeletedLo`, and tie-aware `verify_exact`.
  - Dispatches across `"auto"`, `"cuda_libcertex"`, `"mlx"`, and `"numpy"` backends:
    - Projects vectors onto a PCA basis (`width="auto"` selects `min(dim, 128)` for `dim >= 256`, `min(dim, 64)` otherwise) into `float16` screening rows (`padded_width` multiple of 64) with dual-term norm decomposition and certified error bounds.
    - Casts `float16` screening rows to `float32` on Apple Silicon Metal (`mx.matmul`) for strict FP32 accumulation (with NumPy fallback), then runs block-32 `float64` ordered verification in unified/host memory with certified early stopping.
    - Supports `"cosine"`, `"ip"`, and `"l2"` metrics, label partitioning (`partition_labels=True`, scalar `label`, and `allowed_labels`), and in-place tombstone deletion (`kDeletedLo = -60000.0`).

- **Comment-Aware Lean 4 Parser & Declaration Cards ([`src/zarc_lean/lean_parser.py`](src/zarc_lean/lean_parser.py))**
  - `parse_lean_file` / `parse_lean_source` extract `LeanDeclaration` records from Lean 4 sources such as [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers) (`data/raw/formal-papers`, `data/raw/formal-papers-2021`), tracking `axiom_tier`, `uses_sorry`, `imports`, `paper_id`, and `referenced_identifiers`.
  - `format_declaration_card`, `format_asymmetric_query`, and `extract_premise_pairs` construct signature-only declaration cards and premise-selection pairs without proof-body leakage.

- **Fair Filtered HNSW & Exact Float64 Baselines ([`src/zarc_lean/baselines.py`](src/zarc_lean/baselines.py))**
  - `HNSWFilteredIndex`: wraps `hnswlib.Index` with true in-traversal `filter_callback` functors, `post_filter` overfetching, and live deletion / `allow_replace_deleted` churn tracking.
  - `ExactFloat64Oracle`, `recall_at_k`, `rank_band_recall`, `duplicate_pair_recall`, `find_exact_duplicate_pairs`, `find_approx_duplicate_pairs`, and `measure_search_latency`.

- **Verified `hpdic/libcertex` + Apple Silicon MLX Example ([`examples/lean_premise_certex.py`](examples/lean_premise_certex.py))**
  - Demonstrates the `certex.Index` CUDA 12.9 integration pattern (`add` ID capture, descending cosine `search(..., labels=...)`, `labels=` vs. compound boolean `filter=`, live `PaperLib` hoisting via `remove()` + `add()`, and `metric="cosine"` live-slice auditing) and runs live on Apple Silicon via `ZarcIndex(backend="mlx")` (or `"numpy"` fallback).

- **Lean 4.36.0 Kernel `#print axioms` Audit ([`lean_verify/AuditDemo.lean`](lean_verify/AuditDemo.lean), [`scripts/run_lean_kernel_check.py`](scripts/run_lean_kernel_check.py))**
  - Zero-dependency Lean 4 verification demo compiled with Lean `4.36.0`, confirming via `#print axioms` (`results/lean_kernel_audit.json`) that hoisted `PaperLib.hoisted_sum_double_eq` and refactored `PaperA.refactored_energy_sum` / `PaperB.refactored_degree_sum` rely strictly on standard axioms (`propext`, `Quot.sound`) while `PaperC.downstream_bound` remains isolated with `Megatheorem.prime_gap_bound` (`no_sorry_ax: true`).

---

## Quickstart

### 1. Environment & Tests (`uv` + `pytest`)

```bash
# Create virtualenv and install zarc-lean (use `.[dev]` instead of `.[mlx,dev]` on Linux/CPU)
uv venv && uv pip install -e ".[mlx,dev]"

# Run unit tests (Zarc exactness, Lean parser, HNSW/oracle baselines)
.venv/bin/pytest
```

On Linux x86-64 with CUDA 12.9 and an NVIDIA GPU (`SM >= 8.0`), install PyTorch `cu129` before `certex` / `libcertex`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu129
pip install libcertex
```

### 2. Run the `certex` + MLX Premise & Hoisting Example

```bash
.venv/bin/python examples/lean_premise_certex.py
```

### 3. Run the Lean 4.36.0 Kernel Axiom Audit

```bash
.venv/bin/python scripts/run_lean_kernel_check.py
```

### 4. Run the Benchmark Pipeline (`01_`–`04_`) & Plot Figures

```bash
for s in scripts/0[1-4]_*.py; do .venv/bin/python "$s"; done
.venv/bin/python scripts/plot_results.py
```

`scripts/plot_results.py` reads `results/exp1_filtered_premise.json` through `results/exp4_pruning_geometry.json` and writes the four PNG figures under `figures/`.

---

## Production `hpdic/libcertex` CUDA 12.9 Pattern

Key details for `certex.Index` (`hpdic/libcertex`) when selecting Lean 4 premises under axiom and import-cone constraints:

1. **Capture returned `int64` IDs:** `lemma_ids = index.add(lemma_embeddings, labels=axiom_tier_ids)` returns sequential internal `int64` IDs for downstream `remove()` calls during `PaperLib` hoisting.
2. **Cosine returns descending similarities:** `similarities, indices = index.search(goal_embeddings, k=32, labels=clean_axiom_labels)` returns `(similarities, indices)` with missing slots padded as `-1` when fewer than `k` eligible lemmas exist.
3. **`labels=` vs. `filter=`:** `labels=` evaluates 1D `int32` equality (`db_label == query_label`, ideal for a single partition attribute such as `axiom_tier == 0`), whereas `filter=` accepts a boolean mask `(n_queries, n_total)` for compound predicates like `import_cone & axiom_clean`.
4. **Live `PaperLib` hoisting:** `index.remove(hoisted_old_ids)` tombstones duplicate paper lemmas in place, followed by `hoisted_new_ids = index.add(new_paperlib_embeddings, labels=new_axiom_tier_ids)`.
5. **Audit with explicit `metric="cosine"` over the live slice:** `certex.verify` defaults to `metric="l2"` and evaluates unfiltered ground truth over its first argument, so remap returned `indices` to local positions inside `lemma_embeddings[live_clean_ids]` and pass `metric="cosine"`.

---

## Benchmark Summary

Evaluated on **38,591** real Lean `v4.36.0` declarations (`16,500` from `270` `formal-papers-2021` papers + `22,091` across `7` `PaperLib` domains; `31,635` standard-axiom vs. `6,956` tier-1; `0` `sorry`; `1,000` real cross-module premise queries) embedded with `BAAI/bge-small-en-v1.5` (`384`-d) on Apple M2 Max MLX/MPS (`90.9s`):

| Experiment | Regime / Condition | Zarc MLX (Exact) | HNSW In-Traversal (`ef=64` / `ef=128`) | HNSW 10× Post-Filter (`ef=64`) |
| :--- | :--- | :---: | :---: | :---: |
| **1. Filtered Premise Cliff** | `Import-Cone + Axiom-Clean` (`0.402%`, `154/38,291`) | **`1.0000`** Recall@10 (`0.59 ms` p50, `1.0000` 5-step) | `0.9990` (`20.80 ms` p50, `35×`) / `0.9990` (`473.5 ms` p50, `802×`) | `0.3610` (`4.04 ms` p50, `0.0025` 5-step) |
| **2. Borderline `#11–#50` Survival** | Axiom-clean pool (`23,605` mean, `197` top-50 gold) | **`197/197` (`100.0%`)**, `0` dropped (`100/100` in `#11–#50`) | `173/197` (`87.8%`, `14/100` dropped in `#11–#50`) / `181/197` (`91.9%`) | `188/197` (`95.4%`, `9` dropped) |
| **3. Cross-Paper Dedup (Phase A)** | `14,073` paper decls, `800` queries ($\tau \ge 0.85$ / $0.90$ / $0.92$) | **`1.0000`** across all $\tau$ | `0.9846` / `0.9934` / `0.9967` (`ef=64`) | `0.5842` / `0.7003` / `0.8188` |
| **3. Live Hoisting Churn (Phase B)** | `0% → 50%` churn (`9,000` tombstones) | **`1.0000`**, `0` leaks, **`3.30 MB`** FP16 tombstones (`4.53×` smaller) | `0.9990`, `171.7 ms` mean, `14.93 MB` graph tombstones | `0.9935` (`replace_deleted`), `86.2 ms` mean |
| **4. Pruning Geometry (`m=256, k=10`)** | Real Lean `signature_only` vs. `Uniform Random` | **`99.55%`** pruned (`3.11%` screen surv, `0.45%` FP64) vs. `6.49%` random | — | — |
| **4. Size-Sharding (`m=256, k=10`)** | `Shard S` (`75.0%`) / `M` (`22.2%`) / `L` (`2.8%`) | **`99.47%`** / **`98.68%`** / **`94.21%`** pruned (`3.75%` / `8.05%` / `25.12%` surv) | — | — |
| **Lean `4.36.0` Kernel Audit** | `lean_verify/AuditDemo.lean` (`#print axioms`) | Passed (`0.5862s`, `sorry_detected: false`, clean separation) | — | — |

### 1. Filtered Lean 4 Premise Cliff
![Filtered Lean 4 Premise Cliff](figures/fig_lean_filtered_premise_cliff.png)

### 2. Borderline Premise Rank Survival (`#11–50`)
![Borderline Rank Survival](figures/fig_lean_borderline_rank_survival.png)

### 3. Cross-Paper Deduplication & Live `PaperLib` Hoisting Churn
![Cross-Paper Deduplication and Live Hoisting Churn](figures/fig_lean_dedup_hoisting_churn.png)

### 4. Certified Exclusion Pruning Geometry & MLX Latency
![Certified Exclusion Pruning Geometry](figures/fig_lean_pruning_geometry.png)

---

## Hardware & Scale Notes

- **Apple Silicon MLX `float32` accumulation:** On Apple Silicon Metal/MLX, `float16 @ float16` matrix multiplication can accumulate internally in `float16`, violating Zarc's strict `float32` accumulation error bound (`gamma = 16 * P * 2^-24`). `ZarcIndex._screen_matmul` explicitly casts `float16` screening rows to `float32` before `mx.matmul` so Metal accumulates strictly in `float32` while unified memory avoids PCIe copies during `float64` verification. On Linux CUDA with `hpdic/libcertex`, NVIDIA Tensor Cores (`SM >= 8.0`) natively accumulate `FP16 -> FP32` without this cast.
- **Scale trade-off (`<500k` vs. `1M–1B` declarations):** For a single Lean repository or moderate Mathlib/formal-papers slice (`<500k` declarations), exhaustive flat `float32`/`float64` matrix multiplication already runs in milliseconds; Zarc's immediate advantage over HNSW at this scale is eliminating graph build/rebuild overhead, filtered dead-ends, and silent drops in the `#11–50` tactic-verifier band. At `1M–1B` scale across multi-project proof corpora where full-precision vectors exceed GPU VRAM, Zarc keeps compact `float16` PCA screening rows on GPU (`width + 5` padded columns) and full-precision vectors in host/unified memory with 100% exact `Recall@k`.

---

## License

MIT — see [LICENSE](LICENSE).
