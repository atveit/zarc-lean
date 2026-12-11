"""Exact Certified-Exclusion (Zarc / CertEx) retrieval engine for zarc-lean.

Implements Zarc (arXiv:2611.29252 Appendix A, B, D, F, K & hpdic/libcertex)
with:
  - Backend dispatch: ``"auto"`` | ``"cuda_libcertex"`` | ``"mlx"`` | ``"numpy"``
  - FP16 lifted projection + dual-term norm decomposition + tight mathematical
    FP16-quantization & FP32-accumulation certified error bounds
  - Strict FP32 accumulation over FP16 screening rows (MLX Metal GPU or NumPy)
  - Early-stopping ordered float64 host-RAM verification
  - Label-partitioned exact filtering (single ``label`` and ``allowed_labels``)
  - In-place tombstone deletion (``removed[x] = True``, ``kDeletedLo = -60000.0``)
  - Exhaustive float64 tie-aware exact recall audit (``ZarcIndex.verify``)
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

try:
    import certex as _certex_mod  # type: ignore[import-not-found]
except ImportError:
    try:
        import libcertex as _certex_mod  # type: ignore[import-not-found]
    except ImportError:
        _certex_mod = None

try:
    import mlx.core as mx  # type: ignore[import-not-found]

    _HAS_MLX = True
except Exception:  # pragma: no cover - optional outside Apple Silicon
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False


kDeletedLo: np.float16 = np.float16(-60000.0)

_VALID_METRICS = ("cosine", "ip", "l2")
_VALID_BACKENDS = ("auto", "cuda_libcertex", "mlx", "numpy")
_SVD_MAX_SAMPLES = 8192
_NORM_FLOOR = 1e-30
_FP16_SAFE_SCALE_FACTOR = 64.0
_UNLABELED_CODE = -1
_MISSING_LABEL_CODE = -2

_CUDA_INSTALL_MSG = (
    "The CUDA `certex` / `libcertex` package is not installed.\n"
    "Install PyTorch CUDA and libcertex on Linux x86-64 with an NVIDIA GPU (SM >= 8.0):\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cu129\n"
    "  pip install libcertex"
)

_MLX_INSTALL_MSG = (
    "The `mlx` package is not installed or unavailable on this platform.\n"
    "On Apple Silicon macOS, install with:\n"
    "  pip install mlx>=0.20"
)


@dataclass(frozen=True)
class SearchStats:
    """Instrumentation returned by ``ZarcIndex.search(..., return_stats=True)``."""

    screening_survivor_rate: float
    ordered_verify_fraction: float
    scanned_partition_fraction: float
    latency_ms: float
    n_queries: int = 0
    n_live: int = 0
    n_candidates_scanned: int = 0
    n_survivors: int = 0
    n_ordered_verified: int = 0
    n_anchors_evaluated: int = 0
    pruning_rate: float = 1.0
    screen_ms: float = 0.0
    verify_ms: float = 0.0
    backend: str = "numpy"

    @property
    def survivor_rate(self) -> float:
        """Alias for ``screening_survivor_rate``."""
        return self.screening_survivor_rate

    @property
    def verified_fraction(self) -> float:
        """Alias for ``ordered_verify_fraction``."""
        return self.ordered_verify_fraction

    def to_dict(self) -> dict[str, Any]:
        """Return stats as a plain dictionary."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if key == "survivor_rate":
            return self.screening_survivor_rate
        if key == "verified_fraction":
            return self.ordered_verify_fraction
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (
            hasattr(self, key) or key in {"survivor_rate", "verified_fraction"}
        )


def _resolve_backend(backend: str) -> str:
    """Resolve requested backend string into concrete execution backend."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
        )
    if backend == "auto":
        if _certex_mod is not None:
            return "cuda_libcertex"
        if (
            _HAS_MLX
            and platform.system() == "Darwin"
            and platform.machine() == "arm64"
        ):
            return "mlx"
        return "numpy"
    if backend == "cuda_libcertex":
        if _certex_mod is None:
            raise ImportError(_CUDA_INSTALL_MSG)
        return "cuda_libcertex"
    if backend == "mlx":
        if not _HAS_MLX:
            raise ImportError(_MLX_INSTALL_MSG)
        return "mlx"
    return "numpy"


def _round_up_fp16(values: np.ndarray | float) -> np.ndarray:
    """Round non-negative float64 values upward to float16 (never rounds down)."""
    v64 = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore"):
        f16 = (v64 * (1.0 + 2.0**-10)).astype(np.float16)
    below = (f16.astype(np.float64) < v64) & np.isfinite(f16)
    if np.any(below):
        f16 = f16.copy()
        while np.any(below):
            f16[below] = np.nextafter(
                np.maximum(f16[below], np.float16(0.0)),
                np.float16(np.inf),
            )
            below = (f16.astype(np.float64) < v64) & np.isfinite(f16)
    return f16


def _normalize_rows_f64(x64: np.ndarray) -> np.ndarray:
    """Unit-normalize rows in float64, keeping zero-norm rows as zeros."""
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(norms > 0.0, x64 / safe, 0.0)


def _normalize_rows_f64_to_f32(x: np.ndarray) -> np.ndarray:
    """Normalize rows in float64 (avoiding squared-norm underflow) then cast to float32."""
    x64 = np.asarray(x, dtype=np.float64)
    return np.ascontiguousarray(_normalize_rows_f64(x64), dtype=np.float32)


def _exact_scores_f64(
    q: np.ndarray,
    xb: np.ndarray,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact float64 (s_min, sort_key, public_score) for one query q against xb.

    - ``s_min``: certified minimization objective:
        l2: ||q - x||^2
        cosine: 2 - 2 * cos(q, x)
        ip: ||q||^2 - 2 * <q, x>
    - ``sort_key``: ascending key avoiding cancellation for cosine/ip:
        l2: ||q - x||^2
        cosine: -cos(q, x)
        ip: -<q, x>
    - ``public_score``: user-facing score (l2 ascending; cosine/ip descending).
    """
    q64 = np.asarray(q, dtype=np.float64)
    x64 = np.asarray(xb, dtype=np.float64)
    if x64.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    if metric == "l2":
        diff = x64 - q64[None, :]
        s = np.einsum("ij,ij->i", diff, diff)
        return s, s, s
    if metric == "cosine":
        qn = float(np.linalg.norm(q64))
        xn = np.linalg.norm(x64, axis=1)
        denom = qn * xn
        dots = x64 @ q64
        cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
        cos = np.clip(cos, -1.0, 1.0)
        s = 2.0 - 2.0 * cos
        return s, -cos, cos
    if metric == "ip":
        q_sq = float(np.dot(q64, q64))
        ip = x64 @ q64
        s = q_sq - 2.0 * ip
        return s, -ip, ip
    raise ValueError(f"Unsupported metric: {metric!r}")


def _pad_ids(ids: np.ndarray, k: int) -> np.ndarray:
    """Pad 1D int64 ID array to length k with -1."""
    if len(ids) == k:
        return ids.astype(np.int64, copy=False)
    out = np.full(k, -1, dtype=np.int64)
    out[: len(ids)] = ids
    return out


def _is_scalar_label(val: Any) -> bool:
    return isinstance(val, (int, np.integer, str, bytes))


def verify_exact(
    vectors: np.ndarray,
    queries: np.ndarray,
    indices: np.ndarray,
    k: int | None = None,
    metric: str = "cosine",
    db_labels: Sequence[Any] | np.ndarray | None = None,
    label: Any | Sequence[Any] | np.ndarray | None = None,
    allowed_labels: Iterable[Any] | Sequence[Iterable[Any]] | None = None,
    removed_mask: np.ndarray | Sequence[int] | None = None,
    ext_to_int: dict[int, int] | None = None,
) -> float:
    """Exhaustive float64 tie-aware exact recall@k audit.

    Verifies that for every query:
      1. Padding slots (when fewer than ``k`` eligible live vectors exist) are ``-1``.
      2. Returned IDs are valid, unique, live, and satisfy all label / allowed_labels
         predicates.
      3. Returned exact float64 scores match the exhaustive top-k float64 ground
         truth within ``1e-9`` (tie-aware at the k-th boundary).

    Returns the mean recall@k across all queries in ``[0.0, 1.0]``.
    """
    if metric not in _VALID_METRICS:
        raise ValueError(f"metric must be one of {_VALID_METRICS}, got {metric!r}")

    xb64 = np.asarray(vectors, dtype=np.float64)
    xq64 = np.asarray(queries, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int64)

    if xq64.ndim == 1:
        xq64 = xq64[None, :]
    if idx_arr.ndim == 1:
        idx_arr = idx_arr[None, :]

    n_db = xb64.shape[0]
    n_q = xq64.shape[0]
    if n_q == 0:
        return 1.0
    k_eff = idx_arr.shape[1] if k is None else int(k)
    if k_eff <= 0:
        return 1.0
    if idx_arr.shape[0] != n_q or idx_arr.shape[1] < k_eff:
        return 0.0

    rem = np.zeros(n_db, dtype=bool)
    if removed_mask is not None:
        rm_arr = np.asarray(removed_mask)
        if rm_arr.dtype == bool and rm_arr.shape == (n_db,):
            rem = rm_arr.copy()
        else:
            for raw_id in rm_arr.astype(np.int64).ravel().tolist():
                pos = ext_to_int.get(raw_id, -1) if ext_to_int is not None else raw_id
                if 0 <= pos < n_db:
                    rem[pos] = True

    db_lbl_list: list[Any] | None = None
    if db_labels is not None:
        if isinstance(db_labels, np.ndarray):
            db_lbl_list = db_labels.tolist()
        else:
            db_lbl_list = list(db_labels)
        if len(db_lbl_list) != n_db:
            raise ValueError(
                f"db_labels length {len(db_lbl_list)} != n_db {n_db}"
            )

    # Parse query label filter (None, scalar, or per-query sequence)
    per_query_label: list[Any] | None = None
    if label is not None:
        if db_lbl_list is None:
            raise ValueError("Cannot verify label filter without stored labels")
        if _is_scalar_label(label):
            per_query_label = [label] * n_q
        else:
            lbl_seq = list(label)
            if len(lbl_seq) != n_q:
                raise ValueError(f"label length {len(lbl_seq)} != n_queries {n_q}")
            per_query_label = lbl_seq

    # Parse allowed_labels filter (None, shared collection, or per-query sequence of collections)
    per_query_allowed: list[set[Any]] | None = None
    if allowed_labels is not None:
        if db_lbl_list is None:
            raise ValueError("Cannot verify allowed_labels filter without stored labels")
        if isinstance(allowed_labels, (set, frozenset)) or isinstance(
            allowed_labels, np.ndarray
        ):
            shared = set(
                allowed_labels.tolist()
                if isinstance(allowed_labels, np.ndarray)
                else allowed_labels
            )
            per_query_allowed = [shared] * n_q
        else:
            seq = list(allowed_labels)
            if len(seq) == n_q and seq and not _is_scalar_label(seq[0]):
                per_query_allowed = [set(s.tolist() if isinstance(s, np.ndarray) else s) for s in seq]
            elif len(seq) == 0:
                per_query_allowed = [set()] * n_q
            else:
                shared = set(seq)
                per_query_allowed = [shared] * n_q

    higher_better = metric in {"cosine", "ip"}
    tol = 1e-9
    xb_unit64 = _normalize_rows_f64(xb64) if metric == "cosine" else None
    xq_unit64 = _normalize_rows_f64(xq64) if metric == "cosine" else None

    recalls = np.empty(n_q, dtype=np.float64)
    for qi in range(n_q):
        elig = ~rem
        if per_query_label is not None and db_lbl_list is not None:
            ql = per_query_label[qi]
            elig &= np.asarray([dl == ql for dl in db_lbl_list], dtype=bool)
        if per_query_allowed is not None and db_lbl_list is not None:
            aset = per_query_allowed[qi]
            elig &= np.asarray([dl in aset for dl in db_lbl_list], dtype=bool)

        elig_rows = np.flatnonzero(elig)
        n_elig = int(elig_rows.shape[0])
        expected = min(k_eff, n_elig)
        ret_row = idx_arr[qi, :k_eff]

        if expected == 0:
            recalls[qi] = 1.0 if np.all(ret_row == -1) else 0.0
            continue

        if expected < k_eff and not np.all(ret_row[expected:] == -1):
            recalls[qi] = 0.0
            continue

        if metric == "l2":
            diff = xb64[elig_rows] - xq64[qi][None, :]
            gt_scores = np.einsum("ij,ij->i", diff, diff)
            order = np.argsort(gt_scores, kind="mergesort")
        elif metric == "cosine":
            assert xb_unit64 is not None and xq_unit64 is not None
            gt_scores = xb_unit64[elig_rows] @ xq_unit64[qi]
            order = np.argsort(-gt_scores, kind="mergesort")
        else:
            gt_scores = xb64[elig_rows] @ xq64[qi]
            order = np.argsort(-gt_scores, kind="mergesort")

        thresh = float(gt_scores[order[expected - 1]])
        if higher_better:
            strictly_better = set(elig_rows[gt_scores > thresh + tol].tolist())
            tied = set(elig_rows[np.abs(gt_scores - thresh) <= tol].tolist())
        else:
            strictly_better = set(elig_rows[gt_scores < thresh - tol].tolist())
            tied = set(elig_rows[np.abs(gt_scores - thresh) <= tol].tolist())
        tied_needed = expected - len(strictly_better)

        seen: set[int] = set()
        n_strict = 0
        n_tied = 0
        for raw_id in ret_row[:expected].tolist():
            pos = ext_to_int.get(raw_id, -1) if ext_to_int is not None else raw_id
            if pos < 0 or pos >= n_db or not elig[pos] or pos in seen:
                continue
            seen.add(pos)
            if pos in strictly_better:
                n_strict += 1
            elif pos in tied:
                n_tied += 1

        recalls[qi] = (n_strict + min(tied_needed, n_tied)) / float(expected)

    return float(np.mean(recalls))


class ZarcIndex:
    """Exact Certified-Exclusion k-NN index supporting CUDA libcertex, MLX, and NumPy."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        backend: str = "auto",
        width: int | str = "auto",
        anchor_stride: int = 16,
        partition_labels: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if metric not in _VALID_METRICS:
            raise ValueError(f"metric must be one of {_VALID_METRICS}, got {metric!r}")
        if anchor_stride < 1:
            raise ValueError(f"anchor_stride must be >= 1, got {anchor_stride}")

        self._dim = int(dim)
        self._metric = metric
        self._backend = _resolve_backend(backend)
        self._anchor_stride = int(anchor_stride)
        self._partition_labels = bool(partition_labels)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        if width == "auto":
            self._width = min(self._dim, 128) if self._dim >= 256 else min(self._dim, 64)
        elif isinstance(width, (int, np.integer)):
            w = int(width)
            if not (1 <= w <= self._dim):
                raise ValueError(f"width must be in [1, {self._dim}], got {w}")
            self._width = w
        else:
            raise ValueError(f"width must be 'auto' or int, got {width!r}")

        self._L = self._width + 1
        req_cols = self._width + 5
        self._P = 64 if req_cols <= 64 else ((req_cols + 63) // 64) * 64

        self._gamma = 16.0 * self._P * (2.0**-24)
        self._eps = math.ceil((self._gamma + 2.0**-22) / (2.0**-11)) * (2.0**-11)
        eta = 2.0 * (self._dim + 16) * (2.0**-24)
        self._delta_cos = 2.0 * eta * (2.0 + eta) if self._metric == "cosine" else 0.0

        # External ID <-> internal sequential slot mapping
        self._next_auto_id: int = 0
        self._all_sequential_ids: bool = True
        self._ext_to_int: dict[int, int] = {}
        self._int_to_ext: list[int] = []

        # Label encoding (supports ints and strings uniformly)
        self._label_to_code: dict[Any, int] = {}
        self._raw_labels: list[Any] = []
        self._label_codes: np.ndarray = np.empty(0, dtype=np.int64)
        self._removed: np.ndarray = np.empty(0, dtype=bool)

        # CUDA libcertex delegate (used only when backend == "cuda_libcertex")
        self._cuda_index: Any = None
        if self._backend == "cuda_libcertex":
            cx_metric = "l2" if metric == "cosine" else metric
            self._cuda_index = _certex_mod.Index(
                dim=self._dim,
                metric=cx_metric,
                width=self._width,
                anchor_stride=self._anchor_stride,
                partition_labels=self._partition_labels,
                seed=self._seed,
                device="cuda",
            )

        # Fitted PCA state (MLX / NumPy backends)
        self._fitted = False
        self._center: np.ndarray | None = None
        self._basis: np.ndarray | None = None
        self._alpha: float = 1.0
        self._max_a_limit: float = 0.0

        # Host storage
        self._raw_x: np.ndarray | None = None  # (n_total, D) float32 or float64
        self._raw_norms_64: np.ndarray | None = None
        self._work_x: np.ndarray | None = None  # (n_total, D) float32

        # Screening rows and per-vector bounds
        self._rows_np: np.ndarray | None = None  # (n_total, P) float16
        self._rows_mx: Any = None  # mx.array (n_total, P) float16
        self._rows_mx_dirty: bool = True

        self._b_norm: np.ndarray | None = None
        self._b_err: np.ndarray | None = None
        self._abs_low: np.ndarray | None = None
        self._nu: np.ndarray | None = None

        # Maxima over live rows
        self._M_norm: float = 0.0
        self._M_err: float = 0.0
        self._M_low: float = 0.0
        self._M_high: float = 0.0
        self._M_nu: float = 0.0

        # Label partitions
        self._partitioned_n: int = 0
        self._partitions_dirty: bool = True
        self._part_ids: dict[int, np.ndarray] = {}
        self._part_rows_np: dict[int, np.ndarray] = {}
        self._part_rows_mx: dict[int, Any] = {}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def width(self) -> int:
        return self._width

    @property
    def padded_width(self) -> int:
        return self._P

    @property
    def n_total(self) -> int:
        return len(self._int_to_ext)

    @property
    def n_live(self) -> int:
        if self._removed.size == 0:
            return 0
        return int(np.count_nonzero(~self._removed))

    @property
    def removed(self) -> np.ndarray:
        """Copy of the boolean tombstone mask over internal slots."""
        return self._removed.copy()

    @property
    def screening_rows(self) -> np.ndarray | None:
        """Underlying FP16 screening matrix of shape (n_total, P)."""
        return self._rows_np

    @staticmethod
    def _normalize_label_key(lbl: Any) -> Any:
        if isinstance(lbl, (int, np.integer)):
            return int(lbl)
        return lbl

    def _encode_added_labels(self, labels: Sequence[Any] | np.ndarray | None, n_new: int) -> np.ndarray:
        if labels is None:
            self._raw_labels.extend([None] * n_new)
            return np.full(n_new, _UNLABELED_CODE, dtype=np.int64)

        lbl_seq = labels.tolist() if isinstance(labels, np.ndarray) else list(labels)
        if len(lbl_seq) != n_new:
            raise ValueError(f"labels length {len(lbl_seq)} != n {n_new}")

        codes = np.empty(n_new, dtype=np.int64)
        for i, raw_lbl in enumerate(lbl_seq):
            if raw_lbl is None:
                self._raw_labels.append(None)
                codes[i] = _UNLABELED_CODE
            else:
                key = self._normalize_label_key(raw_lbl)
                code = self._label_to_code.get(key)
                if code is None:
                    code = len(self._label_to_code)
                    self._label_to_code[key] = code
                self._raw_labels.append(key)
                codes[i] = code
        return codes

    def _lookup_label_code(self, lbl: Any) -> int:
        if lbl is None:
            return _MISSING_LABEL_CODE
        key = self._normalize_label_key(lbl)
        return self._label_to_code.get(key, _MISSING_LABEL_CODE)

    def _fit_pca(self, work_x: np.ndarray) -> None:
        n = work_x.shape[0]
        if n > _SVD_MAX_SAMPLES:
            idx = self._rng.choice(n, size=_SVD_MAX_SAMPLES, replace=False)
            sample = work_x[idx].astype(np.float64)
        else:
            sample = work_x.astype(np.float64)

        if self._metric == "ip":
            center = np.zeros(self._dim, dtype=np.float64)
        else:
            center = np.mean(sample, axis=0)

        centered = sample - center
        m = self._width
        d = self._dim

        if sample.shape[0] >= m and d <= 2048:
            cov = centered.T @ centered
            _, eigvecs = np.linalg.eigh(cov)
            basis = eigvecs[:, -m:][:, ::-1].T.copy()
        else:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            r = vt.shape[0]
            if r >= m:
                basis = vt[:m].copy()
            else:
                basis = np.empty((m, d), dtype=np.float64)
                basis[:r] = vt
                extra = self._rng.standard_normal((d, m - r))
                if r > 0:
                    extra = extra - vt.T @ (vt @ extra)
                q_extra, _ = np.linalg.qr(extra, mode="reduced")
                basis[r:] = q_extra[:, : m - r].T

        self._center = center
        self._basis = np.ascontiguousarray(basis, dtype=np.float64)
        self._fitted = True

    def _lift_rows(self, work_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute lifted vectors ell(x) = [V(x - c), r(x)] and squared norms a(x)."""
        assert self._center is not None and self._basis is not None
        z = work_x.astype(np.float64) - self._center
        a = np.einsum("ij,ij->i", z, z)
        proj = z @ self._basis.T
        proj_sq = np.einsum("ij,ij->i", proj, proj)
        # Take max of direct residual norm and norm-difference to avoid cancellation.
        resid = z - proj @ self._basis
        r_direct = np.linalg.norm(resid, axis=1)
        r_diff = np.sqrt(np.maximum(0.0, a - proj_sq))
        r = np.maximum(r_direct, r_diff)

        ell = np.empty((work_x.shape[0], self._L), dtype=np.float64)
        ell[:, : self._width] = proj
        ell[:, self._width] = r
        return ell, a

    def _encode_db_rows(
        self, work_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = work_x.shape[0]
        ell, a = self._lift_rows(work_x)

        inv_alpha = 1.0 / self._alpha
        ell_scaled = ell * inv_alpha
        ell_hat = ell_scaled.astype(np.float16)
        ell_hat_64 = ell_hat.astype(np.float64)

        err_vec = np.linalg.norm(ell_scaled - ell_hat_64, axis=1)
        norm_orig = np.linalg.norm(ell_scaled, axis=1)
        norm_hat = np.linalg.norm(ell_hat_64, axis=1)

        b_norm_16 = _round_up_fp16(norm_orig)
        b_err_arg = err_vec + self._gamma * np.maximum(norm_orig, norm_hat) * (1.0 + 2.0**-10)
        b_err_16 = _round_up_fp16(b_err_arg)

        if self._metric == "ip":
            h_16 = np.zeros(n, dtype=np.float16)
            l_16 = np.zeros(n, dtype=np.float16)
            nu = np.zeros(n, dtype=np.float64)
        else:
            half_a = 0.5 * a * (inv_alpha * inv_alpha)
            h_16 = half_a.astype(np.float16)
            h_64 = h_16.astype(np.float64)
            l_16 = (half_a - h_64).astype(np.float16)
            l_64 = l_16.astype(np.float64)
            rem = np.abs(half_a - h_64 - l_64)
            eps_slack = (self._eps * (1.0 + self._gamma) - self._gamma) * np.maximum(0.0, h_64)
            nu = np.maximum(0.0, rem - eps_slack)

        rows = np.zeros((n, self._P), dtype=np.float16)
        rows[:, : self._L] = ell_hat
        rows[:, self._L] = b_norm_16
        rows[:, self._L + 1] = b_err_16
        rows[:, self._L + 2] = -h_16
        rows[:, self._L + 3] = -l_16

        b_norm = b_norm_16.astype(np.float64)
        b_err = b_err_16.astype(np.float64)
        abs_low = np.abs(l_16.astype(np.float64))
        abs_high = np.abs(h_16.astype(np.float64))
        return rows, b_norm, b_err, abs_low, abs_high, nu

    def _recompute_maxima(self) -> None:
        if self.n_live == 0 or self._rows_np is None:
            self._M_norm = 0.0
            self._M_err = 0.0
            self._M_low = 0.0
            self._M_high = 0.0
            self._M_nu = 0.0
            return
        live = ~self._removed
        assert (
            self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._nu is not None
        )
        self._M_norm = float(np.max(self._b_norm[live]))
        self._M_err = float(np.max(self._b_err[live]))
        self._M_low = float(np.max(self._abs_low[live]))
        self._M_high = float(np.max(np.abs(self._rows_np[live, self._L + 2].astype(np.float64))))
        self._M_nu = float(np.max(self._nu[live]))

    def _rebuild_all_rows(self) -> None:
        assert self._work_x is not None
        rows, b_norm, b_err, abs_low, _, nu = self._encode_db_rows(self._work_x)
        if np.any(self._removed):
            rows[self._removed, self._L + 3] = kDeletedLo
        self._rows_np = rows
        self._b_norm = b_norm
        self._b_err = b_err
        self._abs_low = abs_low
        self._nu = nu
        self._recompute_maxima()
        self._rows_mx_dirty = True
        self._partitions_dirty = True
        self._partitioned_n = 0

    def rebuild_projection(self) -> None:
        """Refit PCA projection basis and scale alpha on currently live vectors."""
        if self._backend == "cuda_libcertex" or self._work_x is None or self.n_live == 0:
            return
        live = ~self._removed
        self._fit_pca(self._work_x[live])
        assert self._center is not None
        z_live = self._work_x[live].astype(np.float64) - self._center
        max_a = float(np.max(np.einsum("ij,ij->i", z_live, z_live)))
        self._max_a_limit = max(max_a * 1.25, _NORM_FLOOR)
        self._alpha = math.sqrt(self._max_a_limit) / _FP16_SAFE_SCALE_FACTOR
        self._rebuild_all_rows()

    def add(
        self,
        vectors: np.ndarray,
        labels: Sequence[Any] | np.ndarray | None = None,
        ids: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Add vectors (and optional labels / explicit integer IDs), returning assigned int64 IDs."""
        x_arr = np.asarray(vectors)
        if x_arr.ndim == 1:
            if x_arr.shape[0] == 0:
                return np.empty(0, dtype=np.int64)
            if x_arr.shape[0] != self._dim:
                raise ValueError(f"Expected vector of dim {self._dim}, got shape {x_arr.shape}")
            x_arr = x_arr[None, :]
        elif x_arr.ndim != 2 or x_arr.shape[1] != self._dim:
            raise ValueError(f"Expected shape (n, {self._dim}), got {x_arr.shape}")

        n_new = x_arr.shape[0]
        if n_new == 0:
            return np.empty(0, dtype=np.int64)

        start_slot = self.n_total
        if ids is None:
            ext_ids = np.arange(
                self._next_auto_id, self._next_auto_id + n_new, dtype=np.int64
            )
            if self._next_auto_id != start_slot:
                self._all_sequential_ids = False
            self._next_auto_id += n_new
        else:
            ext_ids = np.asarray(ids, dtype=np.int64).ravel()
            if ext_ids.shape[0] != n_new:
                raise ValueError(f"ids length {ext_ids.shape[0]} != n {n_new}")
            seen_batch: set[int] = set()
            for eid in ext_ids.tolist():
                if eid < 0:
                    raise ValueError(f"ids must be non-negative (got {eid})")
                if eid in self._ext_to_int or eid in seen_batch:
                    raise ValueError(f"Duplicate vector id: {eid}")
                seen_batch.add(eid)
            if self._all_sequential_ids and not np.array_equal(
                ext_ids, np.arange(start_slot, start_slot + n_new, dtype=np.int64)
            ):
                self._all_sequential_ids = False
            max_eid = int(np.max(ext_ids))
            self._next_auto_id = max(self._next_auto_id, max_eid + 1)

        new_codes = self._encode_added_labels(labels, n_new)

        for offset, eid in enumerate(ext_ids.tolist()):
            slot = start_slot + offset
            self._ext_to_int[eid] = slot
            self._int_to_ext.append(eid)

        self._label_codes = np.concatenate([self._label_codes, new_codes])
        self._removed = np.concatenate([self._removed, np.zeros(n_new, dtype=bool)])

        raw_new = (
            np.ascontiguousarray(x_arr, dtype=np.float64)
            if x_arr.dtype == np.float64
            else np.ascontiguousarray(x_arr, dtype=np.float32)
        )
        work_new = (
            _normalize_rows_f64_to_f32(raw_new)
            if self._metric == "cosine"
            else np.ascontiguousarray(raw_new, dtype=np.float32)
        )

        if self._raw_x is None:
            self._raw_x = raw_new
            self._raw_norms_64 = np.linalg.norm(raw_new.astype(np.float64), axis=1)
        else:
            if raw_new.dtype == np.float64 and self._raw_x.dtype != np.float64:
                self._raw_x = self._raw_x.astype(np.float64)
            elif self._raw_x.dtype == np.float64 and raw_new.dtype != np.float64:
                raw_new = raw_new.astype(np.float64)
            self._raw_x = np.concatenate([self._raw_x, raw_new], axis=0)
            assert self._raw_norms_64 is not None
            self._raw_norms_64 = np.concatenate(
                [self._raw_norms_64, np.linalg.norm(raw_new.astype(np.float64), axis=1)],
                axis=0,
            )

        if self._backend == "cuda_libcertex":
            if labels is not None:
                self._cuda_index.add(work_new, labels=new_codes)
            else:
                self._cuda_index.add(work_new)
            return ext_ids

        if not self._fitted:
            self._fit_pca(work_new)
            assert self._center is not None
            z_init = work_new.astype(np.float64) - self._center
            max_a = float(np.max(np.einsum("ij,ij->i", z_init, z_init)))
            self._max_a_limit = max(max_a * 1.25, _NORM_FLOOR)
            self._alpha = math.sqrt(self._max_a_limit) / _FP16_SAFE_SCALE_FACTOR

            rows, b_norm, b_err, abs_low, abs_high, nu = self._encode_db_rows(work_new)
            self._work_x = work_new
            self._rows_np = rows
            self._b_norm = b_norm
            self._b_err = b_err
            self._abs_low = abs_low
            self._nu = nu
            self._M_norm = float(np.max(b_norm))
            self._M_err = float(np.max(b_err))
            self._M_low = float(np.max(abs_low))
            self._M_high = float(np.max(abs_high))
            self._M_nu = float(np.max(nu))
            self._rows_mx_dirty = True
            self._partitions_dirty = True
            return ext_ids

        assert (
            self._center is not None
            and self._work_x is not None
            and self._rows_np is not None
            and self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._nu is not None
        )

        self._work_x = np.concatenate([self._work_x, work_new], axis=0)
        z_new = work_new.astype(np.float64) - self._center
        new_max_a = float(np.max(np.einsum("ij,ij->i", z_new, z_new)))
        if new_max_a > self._max_a_limit:
            self._max_a_limit = max(new_max_a * 1.25, _NORM_FLOOR)
            self._alpha = math.sqrt(self._max_a_limit) / _FP16_SAFE_SCALE_FACTOR
            self._rebuild_all_rows()
        else:
            rows_new, b_norm_new, b_err_new, abs_low_new, abs_high_new, nu_new = (
                self._encode_db_rows(work_new)
            )
            self._rows_np = np.concatenate([self._rows_np, rows_new], axis=0)
            self._b_norm = np.concatenate([self._b_norm, b_norm_new], axis=0)
            self._b_err = np.concatenate([self._b_err, b_err_new], axis=0)
            self._abs_low = np.concatenate([self._abs_low, abs_low_new], axis=0)
            self._nu = np.concatenate([self._nu, nu_new], axis=0)

            self._M_norm = max(self._M_norm, float(np.max(b_norm_new)))
            self._M_err = max(self._M_err, float(np.max(b_err_new)))
            self._M_low = max(self._M_low, float(np.max(abs_low_new)))
            self._M_high = max(self._M_high, float(np.max(abs_high_new)))
            self._M_nu = max(self._M_nu, float(np.max(nu_new)))
            self._rows_mx_dirty = True

        return ext_ids

    def remove(self, ids: int | Sequence[int] | np.ndarray) -> None:
        """Tombstone-delete vector IDs (``removed[x] = True``, sentinel ``-60000.0``)."""
        if self.n_total == 0:
            return
        id_arr = np.atleast_1d(np.asarray(ids, dtype=np.int64)).ravel()
        if id_arr.size == 0:
            return

        slots: list[int] = []
        for eid in id_arr.tolist():
            slot = self._ext_to_int.get(eid)
            if slot is not None and not self._removed[slot]:
                self._removed[slot] = True
                slots.append(slot)

        if not slots:
            return

        slot_arr = np.asarray(slots, dtype=np.int64)
        if self._backend == "cuda_libcertex":
            self._cuda_index.remove(slot_arr)
            return

        if self._rows_np is not None:
            self._rows_np[slot_arr, self._L + 3] = kDeletedLo
        self._rows_mx_dirty = True
        self._partitions_dirty = True
        self._recompute_maxima()

    def _ensure_mx_rows(self) -> None:
        if self._backend == "mlx" and self._rows_mx_dirty and self._rows_np is not None:
            self._rows_mx = mx.array(self._rows_np)
            mx.eval(self._rows_mx)
            self._rows_mx_dirty = False

    def _ensure_partitions(self) -> None:
        if not self._partition_labels or self._rows_np is None:
            return
        n_total = self.n_total
        unpart = n_total - self._partitioned_n
        if (
            not self._partitions_dirty
            and self._partitioned_n > 0
            and unpart <= 0.125 * self._partitioned_n
        ):
            return

        self._part_ids.clear()
        self._part_rows_np.clear()
        self._part_rows_mx.clear()

        live_ids = np.flatnonzero(~self._removed)
        if live_ids.size > 0:
            live_codes = self._label_codes[live_ids]
            order = np.argsort(live_codes, kind="mergesort")
            sorted_ids = live_ids[order]
            sorted_codes = live_codes[order]
            uniq_codes, start_idx = np.unique(sorted_codes, return_index=True)
            end_idx = np.append(start_idx[1:], len(sorted_codes))
            for code, s, e in zip(
                uniq_codes.tolist(), start_idx.tolist(), end_idx.tolist()
            ):
                if code == _UNLABELED_CODE:
                    continue
                pids = sorted_ids[s:e]
                prows = np.ascontiguousarray(self._rows_np[pids], dtype=np.float16)
                self._part_ids[code] = pids
                self._part_rows_np[code] = prows
                if self._backend == "mlx":
                    pmx = mx.array(prows)
                    mx.eval(pmx)
                    self._part_rows_mx[code] = pmx

        self._partitioned_n = n_total
        self._partitions_dirty = False

    def _gather_partition_subset(
        self, codes: Iterable[int], live_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Any]:
        """Gather live IDs and FP16 screening rows for a set of label codes."""
        assert self._rows_np is not None
        tail_start = self._partitioned_n
        n_total = self.n_total
        tail_ids = (
            np.arange(tail_start, n_total, dtype=np.int64)
            if tail_start < n_total
            else np.empty(0, dtype=np.int64)
        )
        tail_live = (
            tail_ids[live_mask[tail_ids]]
            if tail_ids.size > 0
            else np.empty(0, dtype=np.int64)
        )

        code_list = sorted(set(c for c in codes if c >= 0))
        if not code_list:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, self._P), dtype=np.float16),
                None,
            )

        # Single label fast path can reuse cached MLX tensor directly if tail has no matches.
        if len(code_list) == 1:
            code = code_list[0]
            part_ids = self._part_ids.get(code, np.empty(0, dtype=np.int64))
            tail_match = (
                tail_live[self._label_codes[tail_live] == code]
                if tail_live.size > 0
                else np.empty(0, dtype=np.int64)
            )
            if part_ids.size > 0 and tail_match.size == 0:
                if np.any(~live_mask[part_ids]):
                    keep = live_mask[part_ids]
                    return (
                        part_ids[keep],
                        np.ascontiguousarray(self._part_rows_np[code][keep], dtype=np.float16),
                        None,
                    )
                return part_ids, self._part_rows_np[code], self._part_rows_mx.get(code)
            if part_ids.size == 0 and tail_match.size == 0:
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty((0, self._P), dtype=np.float16),
                    None,
                )

        id_chunks: list[np.ndarray] = []
        row_chunks: list[np.ndarray] = []
        for code in code_list:
            pids = self._part_ids.get(code)
            if pids is not None and pids.size > 0:
                prows = self._part_rows_np[code]
                if np.any(~live_mask[pids]):
                    keep = live_mask[pids]
                    pids = pids[keep]
                    prows = prows[keep]
                if pids.size > 0:
                    id_chunks.append(pids)
                    row_chunks.append(prows)
            if tail_live.size > 0:
                tmatch = tail_live[self._label_codes[tail_live] == code]
                if tmatch.size > 0:
                    id_chunks.append(tmatch)
                    row_chunks.append(self._rows_np[tmatch])

        if not id_chunks:
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, self._P), dtype=np.float16),
                None,
            )
        comb_ids = id_chunks[0] if len(id_chunks) == 1 else np.concatenate(id_chunks)
        comb_rows = (
            np.ascontiguousarray(row_chunks[0], dtype=np.float16)
            if len(row_chunks) == 1
            else np.ascontiguousarray(np.concatenate(row_chunks, axis=0), dtype=np.float16)
        )
        return comb_ids, comb_rows, None

    def _encode_query_rows(
        self, xq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._center is not None and self._basis is not None
        q_work = (
            _normalize_rows_f64_to_f32(xq)
            if self._metric == "cosine"
            else np.asarray(xq, dtype=np.float32)
        )

        ell_q, a_q = self._lift_rows(q_work)
        nq = xq.shape[0]
        ell_q_scaled = ell_q / self._alpha
        with np.errstate(over="ignore", invalid="ignore"):
            ell_q_hat = ell_q_scaled.astype(np.float16)
            ell_q_hat_64 = ell_q_hat.astype(np.float64)
            c_err_16 = _round_up_fp16(np.linalg.norm(ell_q_scaled - ell_q_hat_64, axis=1))
            c_norm_16 = _round_up_fp16(np.linalg.norm(ell_q_hat_64, axis=1))

        q_rows = np.zeros((nq, self._P), dtype=np.float16)
        q_rows[:, : self._L] = ell_q_hat
        q_rows[:, self._L] = c_err_16
        q_rows[:, self._L + 1] = c_norm_16
        q_rows[:, self._L + 2] = np.float16(1.0 - self._eps)
        q_rows[:, self._L + 3] = np.float16(1.0)

        c_err_64 = c_err_16.astype(np.float64)
        c_norm_64 = c_norm_16.astype(np.float64)
        overflow_mask = ~(
            np.all(np.isfinite(q_rows), axis=1)
            & np.isfinite(a_q)
            & np.isfinite(c_err_64)
            & np.isfinite(c_norm_64)
        )
        return q_rows, a_q, c_err_64, c_norm_64, overflow_mask

    def _screen_matmul(
        self, q_rows: np.ndarray, db_rows_np: np.ndarray, db_rows_mx: Any = None
    ) -> np.ndarray:
        """Compute v(q, x) = <row(q), row(x)> with strict FP32 accumulation."""
        if q_rows.shape[0] == 0 or db_rows_np.shape[0] == 0:
            return np.empty((q_rows.shape[0], db_rows_np.shape[0]), dtype=np.float32)
        if self._backend == "mlx":
            # Cast FP16 screening rows to FP32 before matmul so Metal accumulates in FP32.
            q_mx = mx.array(q_rows).astype(mx.float32)
            db_mx = (
                mx.array(db_rows_np).astype(mx.float32)
                if db_rows_mx is None
                else db_rows_mx.astype(mx.float32)
            )
            out_mx = mx.matmul(q_mx, db_mx.T)
            mx.eval(out_mx)
            return np.asarray(out_mx, dtype=np.float32)
        return q_rows.astype(np.float32) @ db_rows_np.astype(np.float32).T

    def _compute_lambda_for_candidates(
        self,
        v_vec: np.ndarray,
        cand_ids: np.ndarray,
        a_q_i: float,
        c_err_i: float,
        c_norm_i: float,
    ) -> np.ndarray:
        """Compute certified lower bound lambda(q, x) for candidate internal slots."""
        assert (
            self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._nu is not None
        )
        alpha_sq = self._alpha * self._alpha
        a_q_tilde = a_q_i / alpha_sq
        err_term = (
            self._gamma
            * (
                c_err_i * self._b_norm[cand_ids]
                + c_norm_i * self._b_err[cand_ids]
                + self._abs_low[cand_ids]
            )
            + self._nu[cand_ids]
        )
        lb = alpha_sq * (a_q_tilde - 2.0 * (v_vec.astype(np.float64) + err_term))
        if self._metric == "cosine":
            lb = lb - self._delta_cos
        lb = lb - (1e-9 * np.abs(lb) + 1e-30)
        if self._metric in {"l2", "cosine"}:
            lb = np.maximum(0.0, lb)
        return lb

    def compute_lower_bounds(self, queries: np.ndarray) -> np.ndarray:
        """Compute certified lower bounds lambda(q, x) for all stored slots."""
        if self._backend == "cuda_libcertex":
            raise NotImplementedError("compute_lower_bounds is not supported on cuda_libcertex")
        xq_arr = np.asarray(queries)
        if xq_arr.ndim == 1:
            xq_arr = xq_arr[None, :]
        if self.n_total == 0:
            return np.empty((xq_arr.shape[0], 0), dtype=np.float64)

        self._ensure_mx_rows()
        assert self._rows_np is not None
        q_rows, a_q, c_err, c_norm, overflow_mask = self._encode_query_rows(xq_arr)
        v_mat = self._screen_matmul(q_rows, self._rows_np, self._rows_mx)
        all_ids = np.arange(self.n_total, dtype=np.int64)
        out = np.empty((xq_arr.shape[0], self.n_total), dtype=np.float64)
        for qi in range(xq_arr.shape[0]):
            if overflow_mask[qi]:
                out[qi, :] = -np.inf if self._metric == "ip" else 0.0
            else:
                out[qi, :] = self._compute_lambda_for_candidates(
                    v_mat[qi], all_ids, float(a_q[qi]), float(c_err[qi]), float(c_norm[qi])
                )
        return out

    def _select_anchor_positions(self, n_elig: int, k: int) -> np.ndarray:
        min_anchors = max(2 * k, 32)
        if n_elig <= min_anchors:
            return np.arange(n_elig, dtype=np.int64)
        n_strided = (n_elig + self._anchor_stride - 1) // self._anchor_stride
        if n_strided >= min_anchors:
            return np.arange(0, n_elig, self._anchor_stride, dtype=np.int64)
        return np.linspace(0, n_elig - 1, min_anchors, dtype=np.int64)

    def _block_exact_f64(
        self,
        q64: np.ndarray,
        q_norm_64: float,
        q_sq_64: float,
        blk_slots: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact float64 (s_min, sort_key, public_score) for a block of slots."""
        assert self._raw_x is not None and self._raw_norms_64 is not None
        xb64 = self._raw_x[blk_slots].astype(np.float64)
        if self._metric == "l2":
            diff = xb64 - q64[None, :]
            s = np.einsum("ij,ij->i", diff, diff)
            return s, s, s
        if self._metric == "cosine":
            denom = q_norm_64 * self._raw_norms_64[blk_slots]
            dots = xb64 @ q64
            cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
            cos = np.clip(cos, -1.0, 1.0)
            return 2.0 - 2.0 * cos, -cos, cos
        ip = xb64 @ q64
        return q_sq_64 - 2.0 * ip, -ip, ip

    def _slots_to_ext_ids(self, slots: np.ndarray) -> np.ndarray:
        if self._all_sequential_ids:
            return slots.astype(np.int64, copy=False)
        return np.asarray([self._int_to_ext[s] for s in slots.tolist()], dtype=np.int64)

    def _verify_one_query(
        self,
        q_raw: np.ndarray,
        k: int,
        elig_slots: np.ndarray,
        v_elig: np.ndarray | None,
        a_q_i: float,
        c_err_i: float,
        c_norm_i: float,
        mu_q_i: float,
        overflow: bool,
        precomputed_anchors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        """Run screening threshold + early-stopping ordered float64 verification.

        Returns ``(scores_k, ext_ids_k, n_survivors, n_ordered_verified, n_anchors)``.
        """
        assert self._raw_x is not None
        fill_val = -np.inf if self._metric in {"cosine", "ip"} else np.inf
        n_elig = int(elig_slots.size)
        if n_elig == 0:
            return (
                np.full(k, fill_val, dtype=np.float32),
                np.full(k, -1, dtype=np.int64),
                0,
                0,
                0,
            )

        q64 = np.asarray(q_raw, dtype=np.float64)
        q_norm_64 = float(np.linalg.norm(q64))
        q_sq_64 = float(np.dot(q64, q64))
        min_anchors = max(2 * k, 32)

        # Small eligible pool or FP16 query overflow: exact float64 directly.
        if n_elig <= min_anchors or overflow or v_elig is None:
            _, sort_keys, pub_scores = self._block_exact_f64(
                q64, q_norm_64, q_sq_64, elig_slots
            )
            take = min(k, n_elig)
            order = np.lexsort((self._slots_to_ext_ids(elig_slots), sort_keys))[:take]
            out_scores = np.full(k, fill_val, dtype=np.float32)
            out_scores[:take] = pub_scores[order].astype(np.float32)
            out_ids = _pad_ids(self._slots_to_ext_ids(elig_slots[order]), k)
            return out_scores, out_ids, n_elig, n_elig, 0

        # Step 1: Anchor distances in float64 to establish initial top-k upper bound u_k
        if precomputed_anchors is not None:
            anchor_slots, anchor_s, anchor_keys, anchor_pub, anchor_mask = precomputed_anchors
        else:
            apos = self._select_anchor_positions(n_elig, k)
            anchor_slots = elig_slots[apos]
            anchor_s, anchor_keys, anchor_pub = self._block_exact_f64(
                q64, q_norm_64, q_sq_64, anchor_slots
            )
            anchor_mask = None

        n_anchors = int(anchor_slots.size)
        take_a = min(k, n_anchors)
        a_ord = np.lexsort((self._slots_to_ext_ids(anchor_slots), anchor_keys))[:take_a]
        best_slots = anchor_slots[a_ord].copy()
        best_keys = anchor_keys[a_ord].copy()
        best_s = anchor_s[a_ord].copy()
        best_pub = anchor_pub[a_ord].copy()

        if n_anchors == n_elig:
            out_scores = np.full(k, fill_val, dtype=np.float32)
            out_scores[:take_a] = best_pub.astype(np.float32)
            return out_scores, _pad_ids(self._slots_to_ext_ids(best_slots), k), 0, 0, n_anchors

        u_raw = float(best_s[-1])
        alpha_sq = self._alpha * self._alpha
        u_bound = u_raw + 1e-4 * abs(u_raw) + 1e-6 * alpha_sq + self._delta_cos
        theta_i = 0.5 * ((a_q_i - u_bound) / alpha_sq) - mu_q_i
        theta_i -= 1e-6 * abs(theta_i) + 1e-9

        # Step 2: Certified screening pass v(q, x) >= theta(q)
        surv_mask = v_elig >= theta_i
        surv_slots = elig_slots[surv_mask]
        surv_v = v_elig[surv_mask]
        n_survivors = int(surv_slots.size)

        if n_survivors == 0:
            out_scores = np.full(k, fill_val, dtype=np.float32)
            out_scores[:take_a] = best_pub.astype(np.float32)
            return out_scores, _pad_ids(self._slots_to_ext_ids(best_slots), k), 0, 0, n_anchors

        # Step 3: Per-survivor certified lower bounds lambda(q, x), excluding anchors
        lambdas = self._compute_lambda_for_candidates(
            surv_v, surv_slots, a_q_i, c_err_i, c_norm_i
        )
        if anchor_mask is not None:
            non_anchor = ~anchor_mask[surv_slots]
        else:
            non_anchor = ~np.isin(surv_slots, anchor_slots, assume_unique=True)

        eval_slots = surv_slots[non_anchor]
        eval_lambdas = lambdas[non_anchor]
        if eval_slots.size == 0:
            out_scores = np.full(k, fill_val, dtype=np.float32)
            out_scores[:take_a] = best_pub.astype(np.float32)
            return (
                out_scores,
                _pad_ids(self._slots_to_ext_ids(best_slots), k),
                n_survivors,
                0,
                n_anchors,
            )

        order = np.argsort(eval_lambdas, kind="mergesort")
        eval_slots = eval_slots[order]
        eval_lambdas = eval_lambdas[order]

        # Step 4: Ordered float64 verification in blocks of 32 with certified early exit
        b_k_s = float(best_s[-1]) if len(best_slots) == k else np.inf
        block_size = 32
        n_verified = 0
        n_eval = int(eval_slots.size)
        for start in range(0, n_eval, block_size):
            if len(best_slots) == k and eval_lambdas[start] > b_k_s:
                break
            end = min(start + block_size, n_eval)
            blk_slots = eval_slots[start:end]
            blk_s, blk_keys, blk_pub = self._block_exact_f64(
                q64, q_norm_64, q_sq_64, blk_slots
            )
            n_verified += int(end - start)

            comb_slots = np.concatenate([best_slots, blk_slots])
            comb_keys = np.concatenate([best_keys, blk_keys])
            comb_s = np.concatenate([best_s, blk_s])
            comb_pub = np.concatenate([best_pub, blk_pub])

            take = min(k, comb_slots.size)
            top_idx = np.lexsort((self._slots_to_ext_ids(comb_slots), comb_keys))[:take]
            best_slots = comb_slots[top_idx]
            best_keys = comb_keys[top_idx]
            best_s = comb_s[top_idx]
            best_pub = comb_pub[top_idx]
            if len(best_slots) == k:
                b_k_s = float(best_s[-1])

        out_scores = np.full(k, fill_val, dtype=np.float32)
        m = len(best_slots)
        out_scores[:m] = best_pub.astype(np.float32)
        return (
            out_scores,
            _pad_ids(self._slots_to_ext_ids(best_slots), k),
            n_survivors,
            n_verified,
            n_anchors,
        )

    def _parse_query_filters(
        self,
        nq: int,
        label: Any | Sequence[Any] | np.ndarray | None,
        allowed_labels: Iterable[Any] | Sequence[Iterable[Any]] | None,
    ) -> tuple[list[int] | None, list[set[int]] | None]:
        """Parse `label` and `allowed_labels` into per-query internal code filters."""
        q_label_codes: list[int] | None = None
        if label is not None:
            if _is_scalar_label(label):
                code = self._lookup_label_code(label)
                q_label_codes = [code] * nq
            else:
                seq = label.tolist() if isinstance(label, np.ndarray) else list(label)
                if len(seq) != nq:
                    raise ValueError(f"label length {len(seq)} != n_queries {nq}")
                q_label_codes = [self._lookup_label_code(v) for v in seq]

        q_allowed_codes: list[set[int]] | None = None
        if allowed_labels is not None:
            if isinstance(allowed_labels, (set, frozenset, np.ndarray)):
                vals = (
                    allowed_labels.tolist()
                    if isinstance(allowed_labels, np.ndarray)
                    else allowed_labels
                )
                shared = {
                    c for c in (self._lookup_label_code(v) for v in vals) if c >= 0
                }
                q_allowed_codes = [shared] * nq
            else:
                seq = list(allowed_labels)
                if len(seq) == nq and seq and not _is_scalar_label(seq[0]):
                    q_allowed_codes = []
                    for item in seq:
                        vals = item.tolist() if isinstance(item, np.ndarray) else item
                        q_allowed_codes.append(
                            {
                                c
                                for c in (self._lookup_label_code(v) for v in vals)
                                if c >= 0
                            }
                        )
                else:
                    shared = {
                        c for c in (self._lookup_label_code(v) for v in seq) if c >= 0
                    }
                    q_allowed_codes = [shared] * nq

        return q_label_codes, q_allowed_codes

    def _search_cuda(
        self,
        xq_arr: np.ndarray,
        k: int,
        q_label_codes: list[int] | None,
        q_allowed_codes: list[set[int]] | None,
        t_start: float,
    ) -> tuple[np.ndarray, np.ndarray, SearchStats]:
        nq = xq_arr.shape[0]
        q_work = (
            _normalize_rows_f64_to_f32(xq_arr)
            if self._metric == "cosine"
            else np.ascontiguousarray(xq_arr, dtype=np.float32)
        )
        kwargs: dict[str, Any] = {}
        n_total = self.n_total
        if q_label_codes is not None and q_allowed_codes is None:
            kwargs["query_labels"] = np.asarray(q_label_codes, dtype=np.int64)
        elif q_allowed_codes is not None:
            fmask = np.zeros((nq, n_total), dtype=bool)
            live_mask = ~self._removed
            for qi in range(nq):
                allowed = q_allowed_codes[qi]
                if q_label_codes is not None:
                    ql = q_label_codes[qi]
                    if ql < 0 or ql not in allowed:
                        continue
                    fmask[qi] = live_mask & (self._label_codes == ql)
                else:
                    if allowed:
                        fmask[qi] = live_mask & np.isin(self._label_codes, list(allowed))
            kwargs["filter"] = fmask

        raw_scores, raw_indices = self._cuda_index.search(q_work, k, **kwargs)
        raw_scores = np.asarray(raw_scores, dtype=np.float32)
        raw_indices = np.asarray(raw_indices, dtype=np.int64)

        out_indices = np.full((nq, k), -1, dtype=np.int64)
        valid = raw_indices >= 0
        if np.any(valid):
            int_to_ext_arr = np.asarray(self._int_to_ext, dtype=np.int64)
            out_indices[valid] = int_to_ext_arr[raw_indices[valid]]

        if self._metric == "cosine":
            out_scores = np.where(valid, 1.0 - 0.5 * raw_scores, -np.inf).astype(
                np.float32
            )
        else:
            out_scores = raw_scores

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        stats = SearchStats(
            screening_survivor_rate=float("nan"),
            ordered_verify_fraction=float("nan"),
            scanned_partition_fraction=float("nan"),
            latency_ms=latency_ms,
            n_queries=nq,
            n_live=self.n_live,
            backend="cuda_libcertex",
        )
        return out_scores, out_indices, stats

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        label: Any | Sequence[Any] | np.ndarray | None = None,
        allowed_labels: Iterable[Any] | Sequence[Iterable[Any]] | None = None,
        return_stats: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, SearchStats]:
        """Exact top-k search via Certified Exclusion.

        Parameters
        ----------
        queries : array-like of shape (nq, dim) or (dim,)
        k : int, default=10
        label : optional scalar label or length-nq sequence of per-query labels
        allowed_labels : optional collection of allowed labels (shared or per-query)
        return_stats : bool, default=False
            When True, returns ``(scores, indices, SearchStats)``.
        """
        t_total_start = time.perf_counter()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        xq_arr = np.asarray(queries)
        if xq_arr.ndim == 1:
            xq_arr = xq_arr[None, :]
        if xq_arr.ndim != 2 or xq_arr.shape[1] != self._dim:
            raise ValueError(
                f"Expected query shape (nq, {self._dim}), got {xq_arr.shape}"
            )
        nq = xq_arr.shape[0]
        fill_val = -np.inf if self._metric in {"cosine", "ip"} else np.inf
        out_scores = np.full((nq, k), fill_val, dtype=np.float32)
        out_indices = np.full((nq, k), -1, dtype=np.int64)

        q_label_codes, q_allowed_codes = self._parse_query_filters(
            nq, label, allowed_labels
        )

        n_live = self.n_live
        if nq == 0 or n_live == 0:
            latency_ms = (time.perf_counter() - t_total_start) * 1000.0
            stats = SearchStats(
                screening_survivor_rate=0.0,
                ordered_verify_fraction=0.0,
                scanned_partition_fraction=0.0,
                latency_ms=latency_ms,
                n_queries=nq,
                n_live=n_live,
                backend=self._backend,
            )
            return (out_scores, out_indices, stats) if return_stats else (out_scores, out_indices)

        if self._backend == "cuda_libcertex":
            s_c, i_c, st_c = self._search_cuda(
                xq_arr, k, q_label_codes, q_allowed_codes, t_total_start
            )
            return (s_c, i_c, st_c) if return_stats else (s_c, i_c)

        assert self._raw_x is not None and self._rows_np is not None
        live_mask = ~self._removed

        t_screen0 = time.perf_counter()
        q_rows, a_q, c_err, c_norm, overflow_mask = self._encode_query_rows(xq_arr)
        mu_q = (
            self._gamma
            * (c_err * self._M_norm + c_norm * self._M_err + self._M_low)
            + self._M_nu
        )
        screen_acc_s = time.perf_counter() - t_screen0
        verify_acc_s = 0.0

        total_scanned = 0
        total_partition_scanned = 0
        total_survivors = 0
        total_verified = 0
        total_anchors = 0

        use_partitions = self._partition_labels and (
            q_label_codes is not None or q_allowed_codes is not None
        )

        if use_partitions:
            t_p0 = time.perf_counter()
            self._ensure_partitions()
            screen_acc_s += time.perf_counter() - t_p0

            # Compute effective allowed label code set per query.
            effective_sets: list[frozenset[int]] = []
            for qi in range(nq):
                if q_label_codes is not None:
                    ql = q_label_codes[qi]
                    if ql < 0 or (
                        q_allowed_codes is not None and ql not in q_allowed_codes[qi]
                    ):
                        effective_sets.append(frozenset())
                    else:
                        effective_sets.append(frozenset((ql,)))
                else:
                    assert q_allowed_codes is not None
                    effective_sets.append(frozenset(q_allowed_codes[qi]))

            # Group queries with identical partition code sets for batched screening.
            group_map: dict[frozenset[int], list[int]] = {}
            for qi, fset in enumerate(effective_sets):
                if fset:
                    group_map.setdefault(fset, []).append(qi)

            if len(group_map) <= 32:
                for fset, q_idx_list in group_map.items():
                    q_idx = np.asarray(q_idx_list, dtype=np.int64)
                    part_slots, part_rows_np, part_rows_mx = self._gather_partition_subset(
                        fset, live_mask
                    )
                    n_part = int(part_slots.size)
                    if n_part == 0:
                        continue

                    if n_part <= max(2 * k, 32):
                        t_v0 = time.perf_counter()
                        for qi in q_idx_list:
                            s_q, i_q, n_surv, n_ver, n_anc = self._verify_one_query(
                                xq_arr[qi],
                                k,
                                part_slots,
                                None,
                                float(a_q[qi]),
                                float(c_err[qi]),
                                float(c_norm[qi]),
                                float(mu_q[qi]),
                                bool(overflow_mask[qi]),
                            )
                            out_scores[qi] = s_q
                            out_indices[qi] = i_q
                            total_scanned += n_part
                            total_partition_scanned += n_part
                            total_survivors += n_surv
                            total_verified += n_ver
                            total_anchors += n_anc
                        verify_acc_s += time.perf_counter() - t_v0
                        continue

                    t_s0 = time.perf_counter()
                    v_sub = self._screen_matmul(q_rows[q_idx], part_rows_np, part_rows_mx)
                    screen_acc_s += time.perf_counter() - t_s0

                    t_v0 = time.perf_counter()
                    for local_j, qi in enumerate(q_idx_list):
                        s_q, i_q, n_surv, n_ver, n_anc = self._verify_one_query(
                            xq_arr[qi],
                            k,
                            part_slots,
                            v_sub[local_j],
                            float(a_q[qi]),
                            float(c_err[qi]),
                            float(c_norm[qi]),
                            float(mu_q[qi]),
                            bool(overflow_mask[qi]),
                        )
                        out_scores[qi] = s_q
                        out_indices[qi] = i_q
                        total_scanned += n_part
                        total_partition_scanned += n_part
                        total_survivors += n_surv
                        total_verified += n_ver
                        total_anchors += n_anc
                    verify_acc_s += time.perf_counter() - t_v0
            else:
                # Many distinct per-query allowed sets: one batched GEMM over union of partitions.
                union_codes: set[int] = set()
                for fset in group_map:
                    union_codes.update(fset)
                union_slots, union_rows_np, union_rows_mx = self._gather_partition_subset(
                    union_codes, live_mask
                )
                if union_slots.size > 0:
                    t_s0 = time.perf_counter()
                    v_union = self._screen_matmul(q_rows, union_rows_np, union_rows_mx)
                    screen_acc_s += time.perf_counter() - t_s0
                    union_codes_arr = self._label_codes[union_slots]

                    t_v0 = time.perf_counter()
                    for qi in range(nq):
                        fset = effective_sets[qi]
                        if not fset:
                            continue
                        keep = np.isin(union_codes_arr, list(fset))
                        elig_slots = union_slots[keep]
                        n_elig = int(elig_slots.size)
                        if n_elig == 0:
                            continue
                        s_q, i_q, n_surv, n_ver, n_anc = self._verify_one_query(
                            xq_arr[qi],
                            k,
                            elig_slots,
                            v_union[qi, keep],
                            float(a_q[qi]),
                            float(c_err[qi]),
                            float(c_norm[qi]),
                            float(mu_q[qi]),
                            bool(overflow_mask[qi]),
                        )
                        out_scores[qi] = s_q
                        out_indices[qi] = i_q
                        total_scanned += n_elig
                        total_partition_scanned += int(union_slots.size)
                        total_survivors += n_surv
                        total_verified += n_ver
                        total_anchors += n_anc
                    verify_acc_s += time.perf_counter() - t_v0
        else:
            # Global scan (unfiltered, or partition_labels=False)
            t_s0 = time.perf_counter()
            self._ensure_mx_rows()
            v_all = self._screen_matmul(q_rows, self._rows_np, self._rows_mx)
            screen_acc_s += time.perf_counter() - t_s0

            live_slots = np.flatnonzero(live_mask)
            unfiltered = q_label_codes is None and q_allowed_codes is None

            t_v0 = time.perf_counter()
            if unfiltered and live_slots.size > 0:
                n_elig = int(live_slots.size)
                apos = self._select_anchor_positions(n_elig, k)
                anchor_slots = live_slots[apos]
                anchor_mask = np.zeros(self.n_total, dtype=bool)
                anchor_mask[anchor_slots] = True

                xb_a = self._raw_x[anchor_slots].astype(np.float64)
                xq_64 = xq_arr.astype(np.float64)
                if self._metric == "l2":
                    a_sq = np.einsum("ij,ij->i", xb_a, xb_a)
                    q_sq = np.einsum("ij,ij->i", xq_64, xq_64)
                    anc_s_mat = np.maximum(
                        0.0, q_sq[:, None] + a_sq[None, :] - 2.0 * (xq_64 @ xb_a.T)
                    )
                    anc_key_mat = anc_s_mat
                    anc_pub_mat = anc_s_mat
                elif self._metric == "cosine":
                    qn = np.linalg.norm(xq_64, axis=1, keepdims=True)
                    assert self._raw_norms_64 is not None
                    xn = self._raw_norms_64[anchor_slots][None, :]
                    denom = qn * xn
                    dots = xq_64 @ xb_a.T
                    cos_mat = np.clip(
                        np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0),
                        -1.0,
                        1.0,
                    )
                    anc_s_mat = 2.0 - 2.0 * cos_mat
                    anc_key_mat = -cos_mat
                    anc_pub_mat = cos_mat
                else:
                    q_sq = np.einsum("ij,ij->i", xq_64, xq_64)
                    ip_mat = xq_64 @ xb_a.T
                    anc_s_mat = q_sq[:, None] - 2.0 * ip_mat
                    anc_key_mat = -ip_mat
                    anc_pub_mat = ip_mat

                for qi in range(nq):
                    s_q, i_q, n_surv, n_ver, n_anc = self._verify_one_query(
                        xq_arr[qi],
                        k,
                        live_slots,
                        v_all[qi, live_slots],
                        float(a_q[qi]),
                        float(c_err[qi]),
                        float(c_norm[qi]),
                        float(mu_q[qi]),
                        bool(overflow_mask[qi]),
                        precomputed_anchors=(
                            anchor_slots,
                            anc_s_mat[qi],
                            anc_key_mat[qi],
                            anc_pub_mat[qi],
                            anchor_mask,
                        ),
                    )
                    out_scores[qi] = s_q
                    out_indices[qi] = i_q
                    total_scanned += n_elig
                    total_partition_scanned += n_live
                    total_survivors += n_surv
                    total_verified += n_ver
                    total_anchors += n_anc
            else:
                for qi in range(nq):
                    mask_i = live_mask
                    if q_label_codes is not None:
                        ql = q_label_codes[qi]
                        if ql < 0:
                            total_partition_scanned += n_live
                            continue
                        mask_i = mask_i & (self._label_codes == ql)
                    if q_allowed_codes is not None:
                        allowed = q_allowed_codes[qi]
                        if not allowed:
                            total_partition_scanned += n_live
                            continue
                        mask_i = mask_i & np.isin(self._label_codes, list(allowed))

                    elig_slots = np.flatnonzero(mask_i)
                    n_elig = int(elig_slots.size)
                    total_partition_scanned += n_live
                    if n_elig == 0:
                        continue
                    s_q, i_q, n_surv, n_ver, n_anc = self._verify_one_query(
                        xq_arr[qi],
                        k,
                        elig_slots,
                        v_all[qi, elig_slots],
                        float(a_q[qi]),
                        float(c_err[qi]),
                        float(c_norm[qi]),
                        float(mu_q[qi]),
                        bool(overflow_mask[qi]),
                    )
                    out_scores[qi] = s_q
                    out_indices[qi] = i_q
                    total_scanned += n_elig
                    total_survivors += n_surv
                    total_verified += n_ver
                    total_anchors += n_anc
            verify_acc_s += time.perf_counter() - t_v0

        latency_ms = (time.perf_counter() - t_total_start) * 1000.0
        surv_rate = (total_survivors / total_scanned) if total_scanned > 0 else 0.0
        ver_frac = (total_verified / total_scanned) if total_scanned > 0 else 0.0
        part_frac = total_partition_scanned / float(nq * n_live)
        stats = SearchStats(
            screening_survivor_rate=surv_rate,
            ordered_verify_fraction=ver_frac,
            scanned_partition_fraction=part_frac,
            latency_ms=latency_ms,
            n_queries=nq,
            n_live=n_live,
            n_candidates_scanned=total_scanned,
            n_survivors=total_survivors,
            n_ordered_verified=total_verified,
            n_anchors_evaluated=total_anchors,
            pruning_rate=1.0 - surv_rate,
            screen_ms=screen_acc_s * 1000.0,
            verify_ms=verify_acc_s * 1000.0,
            backend=self._backend,
        )
        return (out_scores, out_indices, stats) if return_stats else (out_scores, out_indices)

    def verify(
        self,
        vectors: np.ndarray,
        queries: np.ndarray,
        indices: np.ndarray,
        k: int,
        label: Any | Sequence[Any] | np.ndarray | None = None,
        allowed_labels: Iterable[Any] | Sequence[Iterable[Any]] | None = None,
        removed_mask: np.ndarray | Sequence[int] | None = None,
        labels: Sequence[Any] | np.ndarray | None = None,
    ) -> float:
        """Exhaustive float64 exact recall@k audit against ground truth."""
        n_db = int(np.asarray(vectors).shape[0])
        matches_index = n_db == self.n_total

        db_labels: Sequence[Any] | np.ndarray | None
        if labels is not None:
            db_labels = labels
        elif matches_index:
            db_labels = self._raw_labels
        else:
            db_labels = None

        eff_removed = removed_mask
        if eff_removed is None and matches_index and np.any(self._removed):
            eff_removed = self._removed

        ext_map = (
            None
            if (not matches_index or self._all_sequential_ids)
            else self._ext_to_int
        )

        return verify_exact(
            vectors=vectors,
            queries=queries,
            indices=indices,
            k=k,
            metric=self._metric,
            db_labels=db_labels,
            label=label,
            allowed_labels=allowed_labels,
            removed_mask=eff_removed,
            ext_to_int=ext_map,
        )
