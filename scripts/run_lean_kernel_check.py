#!/usr/bin/env python3
"""Run Lean 4 kernel verification on lean_verify/AuditDemo.lean and audit #print axioms."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LEAN_BIN = Path("/Users/amund/.elan/bin/lean")
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
EXPECTED_STANDARD_THEOREMS = (
    "PaperLib.hoisted_sum_double_eq",
    "PaperA.refactored_energy_sum",
    "PaperB.refactored_degree_sum",
)
EXPECTED_MEGATHEOREM_THEOREMS = {
    "PaperC.downstream_bound": {"Megatheorem.prime_gap_bound"},
}

DEPENDS_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
NO_AXIOMS_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms\s*$")


def resolve_lean_binary() -> str:
    if LEAN_BIN.exists():
        return str(LEAN_BIN)
    found = shutil.which("lean")
    if found:
        return found
    raise FileNotFoundError(f"Lean binary not found at {LEAN_BIN} or in PATH")


def parse_print_axioms(output: str) -> dict[str, list[str]]:
    """Parse Lean 4 `#print axioms` lines into `{theorem_name: [axioms]}`."""
    parsed: dict[str, list[str]] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_dep = DEPENDS_RE.match(line)
        if m_dep:
            name = m_dep.group(1)
            axioms = [ax.strip() for ax in m_dep.group(2).split(",") if ax.strip()]
            parsed[name] = axioms
            continue
        m_none = NO_AXIOMS_RE.match(line)
        if m_none:
            parsed[m_none.group(1)] = []
    return parsed


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    lean_file = repo_root / "lean_verify" / "AuditDemo.lean"
    out_file = repo_root / "results" / "lean_kernel_audit.json"

    lean_bin = resolve_lean_binary()
    version_proc = subprocess.run(
        [lean_bin, "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    lean_version = version_proc.stdout.strip()

    t0 = time.monotonic()
    proc = subprocess.run(
        [lean_bin, str(lean_file)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.monotonic() - t0, 4)

    combined_output = "\n".join(
        part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
    )
    parsed = parse_print_axioms(combined_output)

    theorems_report: list[dict[str, object]] = []
    standard_group: list[str] = []
    megatheorem_group: list[str] = []
    sorry_detected = "sorryAx" in combined_output

    all_expected = list(EXPECTED_STANDARD_THEOREMS) + list(EXPECTED_MEGATHEOREM_THEOREMS)
    all_present = all(name in parsed for name in all_expected)

    standard_clean = True
    megatheorem_verified = True

    for name, axioms in parsed.items():
        axiom_set = set(axioms)
        uses_sorry = "sorryAx" in axiom_set
        if uses_sorry:
            sorry_detected = True
        custom_axioms = sorted(ax for ax in axiom_set if ax not in STANDARD_AXIOMS)

        if name in EXPECTED_STANDARD_THEOREMS:
            if custom_axioms or uses_sorry:
                standard_clean = False
                classification = "unexpected_axioms"
            else:
                classification = "standard_axioms_only"
                standard_group.append(name)
        elif name in EXPECTED_MEGATHEOREM_THEOREMS:
            expected_custom = EXPECTED_MEGATHEOREM_THEOREMS[name]
            if uses_sorry or set(custom_axioms) != expected_custom:
                megatheorem_verified = False
                classification = "unexpected_axioms"
            else:
                classification = "uses_megatheorem"
                megatheorem_group.append(name)
        else:
            classification = "unclassified"

        theorems_report.append(
            {
                "theorem": name,
                "axioms": axioms,
                "custom_axioms": custom_axioms,
                "uses_sorry": uses_sorry,
                "classification": classification,
            }
        )

    checks = {
        "exit_code_zero": proc.returncode == 0,
        "no_sorry_ax": not sorry_detected,
        "all_expected_theorems_present": all_present,
        "standard_theorems_clean": standard_clean,
        "megatheorem_separation_verified": megatheorem_verified,
    }
    passed = all(checks.values())

    audit_summary = {
        "status": "passed" if passed else "failed",
        "lean_binary": lean_bin,
        "lean_version": lean_version,
        "source_file": str(lean_file.relative_to(repo_root)),
        "exit_code": proc.returncode,
        "elapsed_seconds": elapsed,
        "standard_axioms_allowed": sorted(STANDARD_AXIOMS),
        "expected_megatheorem_axioms": sorted(
            {ax for axs in EXPECTED_MEGATHEOREM_THEOREMS.values() for ax in axs}
        ),
        "sorry_detected": sorry_detected,
        "groups": {
            "standard_axioms_only": standard_group,
            "uses_megatheorem": megatheorem_group,
        },
        "theorems": theorems_report,
        "checks": checks,
        "raw_output": combined_output.splitlines(),
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8")

    print(f"Lean version: {lean_version}")
    print(f"Compiled {lean_file.relative_to(repo_root)} in {elapsed:.3f}s (exit={proc.returncode})")
    for line in audit_summary["raw_output"]:
        print(f"  {line}")
    print(f"Checks: {json.dumps(checks)}")
    print(f"Audit written to: {out_file}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
