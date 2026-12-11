"""Tests for Lean 4 kernel verification (`lean_verify/AuditDemo.lean` and `scripts/run_lean_kernel_check.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_BIN = Path("/Users/amund/.elan/bin/lean")
AUDIT_LEAN = REPO_ROOT / "lean_verify" / "AuditDemo.lean"
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "run_lean_kernel_check.py"
AUDIT_JSON = REPO_ROOT / "results" / "lean_kernel_audit.json"


def test_audit_demo_passes_lean_kernel() -> None:
    """Verify `lean_verify/AuditDemo.lean` type-checks cleanly under Lean 4."""
    assert LEAN_BIN.exists(), f"Expected Lean binary at {LEAN_BIN}"
    assert AUDIT_LEAN.exists(), f"Expected Lean source at {AUDIT_LEAN}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(AUDIT_LEAN)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in combined
    assert "'PaperLib.hoisted_sum_double_eq' depends on axioms:" in combined
    assert "'PaperC.downstream_bound' depends on axioms:" in combined
    assert "Megatheorem.prime_gap_bound" in combined


def test_run_lean_kernel_check_script() -> None:
    """Verify `scripts/run_lean_kernel_check.py` passes and emits valid audit JSON."""
    assert AUDIT_SCRIPT.exists(), f"Expected audit script at {AUDIT_SCRIPT}"

    proc = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Kernel check script failed:\n{proc.stdout}\n{proc.stderr}"
    assert AUDIT_JSON.exists(), f"Expected audit JSON at {AUDIT_JSON}"

    payload = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    assert payload["status"] == "passed"
    assert payload["sorry_detected"] is False
    assert all(payload["checks"].values())
    assert payload["groups"]["standard_axioms_only"] == [
        "PaperLib.hoisted_sum_double_eq",
        "PaperA.refactored_energy_sum",
        "PaperB.refactored_degree_sum",
    ]
    assert payload["groups"]["uses_megatheorem"] == ["PaperC.downstream_bound"]
