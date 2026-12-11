"""zarc-lean: Exact Certified-Exclusion (Zarc / CertEx) vector retrieval for Lean 4."""

from .certex_backend import (
    SearchStats,
    ZarcIndex,
    kDeletedLo,
    verify_exact,
)

__all__ = [
    "SearchStats",
    "ZarcIndex",
    "kDeletedLo",
    "verify_exact",
]
