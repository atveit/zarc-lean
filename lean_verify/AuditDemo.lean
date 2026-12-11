/-
  AuditDemo.lean
  Self-contained Lean 4 kernel verification demo (zero external dependencies).
  Demonstrates:
    1. A hoisted `PaperLib` shared lemma proved using only standard Lean axioms (or zero axioms).
    2. Two papers (`PaperA`, `PaperB`) refactoring duplicate helper lemmas to call `PaperLib`.
    3. A `@[megatheorem]`-style custom axiom declaration (`Megatheorem.prime_gap_bound`)
       and a downstream theorem (`PaperC.downstream_bound`) that depends on it.
    4. `#print axioms` kernel-certified dependency output for audit verification.
-/

namespace PaperLib

/-- Sum of the first `n` positive even numbers: `2 + 4 + ... + 2n`. -/
def sumDouble : Nat → Nat
  | 0 => 0
  | n + 1 => sumDouble n + 2 * (n + 1)

/-- Hoisted shared lemma proved using only standard Lean axioms (`propext`). -/
theorem hoisted_sum_double_eq (n : Nat) : sumDouble n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumDouble, ih]
    -- Expand both sides using standard `Nat` algebra lemmas.
    rw [Nat.add_mul n 1 (n + 1 + 1), Nat.mul_add n (n + 1) 1, Nat.mul_one, Nat.one_mul]
    rw [Nat.mul_add 2 n 1, Nat.two_mul, Nat.mul_one]
    simp only [Nat.add_assoc]

end PaperLib

namespace PaperA

/-- Paper A originally proved a local helper for `sumDouble`; refactored to call `PaperLib`. -/
theorem refactored_energy_sum (k : Nat) :
    PaperLib.sumDouble k + k = k * (k + 2) := by
  rw [PaperLib.hoisted_sum_double_eq]
  rw [Nat.mul_add, Nat.mul_add]
  omega

end PaperA

namespace PaperB

/-- Paper B independently needed an equivalent scaled identity; refactored to call `PaperLib`. -/
theorem refactored_degree_sum (m : Nat) :
    PaperLib.sumDouble (2 * m) = 2 * m * (2 * m + 1) :=
  PaperLib.hoisted_sum_double_eq (2 * m)

/-- Cross-paper consistency: Paper B can directly reuse Paper A's refactored identity via `PaperLib`. -/
theorem equivalent_to_paperA (m : Nat) :
    PaperLib.sumDouble m + m = m * (m + 2) :=
  PaperA.refactored_energy_sum m

end PaperB

namespace Megatheorem

/--
  Custom `@[megatheorem]`-style axiom declaration (analogous to DeepMind `formal-papers`),
  representing an unproved upstream mathematical claim assumed by downstream formalization.
-/
axiom prime_gap_bound : ∀ n : Nat, 1 ≤ n → ∃ p : Nat, n < p ∧ p ≤ 2 * n

end Megatheorem

namespace PaperC

/-- Downstream theorem combining the hoisted `PaperLib` lemma with the `@[megatheorem]` axiom. -/
theorem downstream_bound (n : Nat) (hn : 1 ≤ n) :
    ∃ p : Nat, n + PaperLib.sumDouble n < p + n * (n + 1) ∧ p ≤ 2 * n := by
  obtain ⟨p, hp_gt, hp_le⟩ := Megatheorem.prime_gap_bound n hn
  refine ⟨p, ?_, hp_le⟩
  rw [PaperLib.hoisted_sum_double_eq]
  omega

end PaperC

#print axioms PaperLib.hoisted_sum_double_eq
#print axioms PaperA.refactored_energy_sum
#print axioms PaperB.refactored_degree_sum
#print axioms PaperC.downstream_bound
