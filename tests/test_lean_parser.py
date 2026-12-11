"""Comprehensive unit tests for `zarc_lean.lean_parser`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zarc_lean.lean_parser import (
    LeanDeclaration,
    extract_premise_pairs,
    format_asymmetric_query,
    format_declaration_card,
    parse_lean_file,
    parse_lean_source,
)


def test_nested_namespaces_sections_and_root_escape() -> None:
    src = """
    import Mathlib.Data.Nat.Basic
    import Init.Core

    namespace Outer.Inner

    section Helpers

    theorem local_thm : True := trivial

    section
    lemma Sub.nested_lemma : 1 = 1 := rfl
    end

    end Helpers

    theorem _root_.top_level_escape : 0 = 0 := rfl

    end Inner

    theorem outer_only : True := trivial

    end Outer
    """
    decls = parse_lean_source(src, file_path="Paper/Main.lean", paper_id="2401.00001")
    assert [d.full_name for d in decls] == [
        "Outer.Inner.local_thm",
        "Outer.Inner.Sub.nested_lemma",
        "top_level_escape",
        "Outer.outer_only",
    ]
    assert decls[0].namespace == "Outer.Inner"
    assert decls[0].short_name == "local_thm"
    assert decls[1].namespace == "Outer.Inner.Sub"
    assert decls[1].short_name == "nested_lemma"
    assert decls[2].namespace == ""
    assert decls[2].short_name == "top_level_escape"
    assert decls[3].namespace == "Outer"
    assert decls[3].short_name == "outer_only"
    assert decls[0].imports == ["Mathlib.Data.Nat.Basic", "Init.Core"]


def test_attributes_modifiers_and_axiom_tiers() -> None:
    src = """
    @[megatheorem, simp, ext (iff := false)]
    @[local inline, to_additive add_version]
    private noncomputable theorem mega_thm (n : ℕ) : n + 0 = n := by
      exact Nat.add_zero n

    @[simp]
    protected lemma std_lemma : True := trivial

    axiom my_choice (α : Type*) [Nonempty α] : α

    theorem unfinished_mega : ∀ n : ℕ, n = n := by
      intro n
      sorry
    """
    decls = parse_lean_source(src)
    assert len(decls) == 4

    mega, std, ax, unfin = decls
    assert mega.kind == "theorem"
    assert mega.attributes == ["megatheorem", "simp", "ext", "inline", "to_additive"]
    assert mega.axiom_tier == 1
    assert mega.uses_sorry is False

    assert std.kind == "lemma"
    assert std.attributes == ["simp"]
    assert std.axiom_tier == 0
    assert std.uses_sorry is False

    assert ax.kind == "axiom"
    assert ax.axiom_tier == 1
    assert ax.proof_body == ""
    assert ax.signature == "(α : Type*) [Nonempty α] : α"

    assert unfin.uses_sorry is True
    assert unfin.axiom_tier == 2


def test_unicode_quantifiers_and_multiline_signatures() -> None:
    src = """
    /-- Continuity equivalence for normed spaces. -/
    theorem continuous_equiv.{u, v}
        {α : Type u} {β : Type v}
        [TopologicalSpace α] [TopologicalSpace β]
        (e : α ≃ₜ β) :
        ∀ (x : α), ∃ (y : β), e x = y ∧ (∀ z : α, x = z → e z = y) := by
      intro x
      refine ⟨e x, rfl, ?_⟩
      intro z hz
      subst hz
      rfl
    """
    decls = parse_lean_source(src)
    assert len(decls) == 1
    d = decls[0]
    assert d.docstring == "Continuity equivalence for normed spaces."
    assert d.short_name == "continuous_equiv"
    assert "∀ (x : α), ∃ (y : β), e x = y ∧ (∀ z : α, x = z → e z = y)" in d.signature
    assert "α ≃ₜ β" in d.signature
    assert "\n" not in d.signature
    assert "refine" not in d.signature
    assert "subst" not in d.signature
    assert "refine" in d.proof_body


def test_nested_comments_docstrings_and_sorry_false_positives() -> None:
    src = """
    /-! Module docstring should NOT attach to first declaration. -/

    /- Outer comment
       /- Nested comment with fake declaration:
          theorem fake_inside_comment : False := by sorry
       -/
       -- Another fake: lemma fake2 : False := sorry
       Still inside outer comment!
    -/

    /-- Real docstring with /- nested note -/ inside. -/
    theorem clean_thm
        -- comment inside signature
        (s : String := "sorry := fake")
        /- block comment inside signature -/
        (sorry_helper : Nat) :
        sorry_helper = sorry_helper := by
      -- sorry (commented out)
      /- sorry in block comment -/
      have _msg := "sorry in string"
      rfl

    open Classical in
    theorem after_open : True := trivial

    /-- Docstring on ignored instance should not leak. -/
    instance instDummy : Inhabited Nat where
      default := 0

    theorem after_instance : 0 = 0 := rfl
    """
    decls = parse_lean_source(src)
    assert [d.short_name for d in decls] == [
        "clean_thm",
        "after_open",
        "after_instance",
    ]
    clean = decls[0]
    assert "Real docstring" in clean.docstring
    assert clean.uses_sorry is False
    assert clean.axiom_tier == 0
    assert "comment inside signature" not in clean.signature
    assert "block comment inside signature" not in clean.signature
    assert '"sorry := fake"' in clean.signature
    assert decls[1].docstring == ""
    assert decls[2].docstring == ""


def test_balanced_delimiters_guillemets_and_let_in_signature() -> None:
    src = """
    theorem «a := b where c»
        (cfg : Nat := 0)
        (nested : Prod Nat Nat := (1, 2))
        {rec_cfg : Unit := ()} :
        let x := 1; x = 1 := by
      rfl

    def fib : Nat → Nat
      | 0 => 0
      | 1 => 1
      | n + 2 => fib n + fib (n + 1)

    structure Point (α : Type*) where
      x : α
      y : α := x
    deriving Repr

    class RingLike (α : Type*) extends Add α where
      zero : α

    inductive Color : Type
      | red : Color
      | blue : Color
    """
    decls = parse_lean_source(src)
    assert [(d.kind, d.short_name) for d in decls] == [
        ("theorem", "a := b where c"),
        ("def", "fib"),
        ("structure", "Point"),
        ("class", "RingLike"),
        ("inductive", "Color"),
    ]
    thm, fib, pt, cls, ind = decls
    assert "let x := 1; x = 1" in thm.signature
    assert "rfl" not in thm.signature
    assert thm.proof_body.startswith("by")
    assert "rfl" in thm.proof_body

    assert fib.signature == "Nat → Nat"
    assert "| 0 => 0" in fib.proof_body

    assert pt.signature == "(α : Type*)"
    assert "x : α" in pt.proof_body

    assert cls.signature == "(α : Type*) extends Add α"
    assert "zero : α" in cls.proof_body

    assert ind.signature == "Type"
    assert "| red : Color" in ind.proof_body


def test_where_clause_stays_with_parent_declaration() -> None:
    src = """
    def sum_up (n : Nat) : Nat :=
      go n 0
    where
      private go : Nat → Nat → Nat
      | 0, acc => acc
      | k + 1, acc => go k (acc + k + 1)

    theorem next_decl : True := trivial
    """
    decls = parse_lean_source(src)
    assert [d.short_name for d in decls] == ["sum_up", "next_decl"]
    assert decls[0].signature == "(n : Nat) : Nat"
    assert "private go" in decls[0].proof_body
    assert "private go" not in decls[0].signature


def test_cards_and_asymmetric_query_have_zero_proof_leakage() -> None:
    src = """
    namespace Analysis

    /-- Triangle inequality helper. -/
    @[megatheorem, simp]
    theorem norm_triangle (x y : ℝ) : |x + y| ≤ |x| + |y| := by
      exact abs_add_le_secret_proof_token x y

    end Analysis
    """
    decls = parse_lean_source(src, file_path="2405.01234/Norms.lean", paper_id="2405.01234")
    decl = decls[0]

    card = format_declaration_card(decl, topic_hint="real-analysis")
    assert "[theorem] Analysis.norm_triangle" in card
    assert "namespace=Analysis" in card
    assert "paper=2405.01234" in card
    assert "attrs=megatheorem,simp" in card
    assert "topic=real-analysis" in card
    assert "Triangle inequality helper." in card
    assert "(x y : ℝ) : |x + y| ≤ |x| + |y|" in card
    assert "abs_add_le_secret_proof_token" not in card

    query_no_doc = format_asymmetric_query(decl, include_docstring=False)
    assert query_no_doc.startswith(
        "Retrieve Lean 4 lemmas whose type signature helps prove this goal state:\n"
    )
    assert "(x y : ℝ) : |x + y| ≤ |x| + |y|" in query_no_doc
    assert "Triangle inequality helper." not in query_no_doc
    assert "abs_add_le_secret_proof_token" not in query_no_doc

    query_with_doc = format_asymmetric_query(decl, include_docstring=True)
    assert "Triangle inequality helper." in query_with_doc
    assert "abs_add_le_secret_proof_token" not in query_with_doc


def test_parse_lean_file_paper_and_paperlib_ids(tmp_path: Path) -> None:
    papers_root = tmp_path / "papers"
    arxiv_file = papers_root / "2403.12345v2" / "Sections" / "Main.lean"
    arxiv_file.parent.mkdir(parents=True)
    arxiv_file.write_text("theorem t1 : True := trivial\n", encoding="utf-8")

    paper_decls = parse_lean_file(arxiv_file, root=papers_root, library_kind="paper")
    assert len(paper_decls) == 1
    assert paper_decls[0].paper_id == "2403.12345v2"
    assert paper_decls[0].library_kind == "paper"
    assert paper_decls[0].file_path == "2403.12345v2/Sections/Main.lean"

    lib_root = tmp_path / "paperlib"
    lib_file = lib_root / "PaperLib" / "Analysis" / "Fourier.lean"
    lib_file.parent.mkdir(parents=True)
    lib_file.write_text("lemma fourier_unit : True := trivial\n", encoding="utf-8")

    lib_decls = parse_lean_file(lib_file, root=lib_root, library_kind="paperlib")
    assert len(lib_decls) == 1
    assert lib_decls[0].paper_id == "PaperLib.Analysis.Fourier"
    assert lib_decls[0].library_kind == "paperlib"


def test_extract_premise_pairs_matching_and_filtering() -> None:
    src = """
    namespace Algebra.Ring

    lemma helper_comm (a b : Nat) : a + b = b + a := Nat.add_comm a b

    def scale (n : Nat) : Nat := n + n

    theorem target_main (a b : Nat) : a + b + 0 = b + a := by
      rw [Nat.add_zero]
      have h := helper_comm a b
      let _s := Algebra.Ring.scale a
      exact h

    end Algebra.Ring

    namespace Other
    lemma helper_comm (x : Nat) : x = x := rfl
    end Other

    theorem cross_ns_thm (a b : Nat) : a + b = b + a := by
      exact Algebra.Ring.helper_comm a b
    """
    decls = parse_lean_source(src, file_path="Paper/Alg.lean", paper_id="2401.99999")
    pairs = extract_premise_pairs(decls)

    by_query = {p["query_name"]: p for p in pairs}

    # helper_comm uses Nat.add_comm which isn't in `decls`, so no pair emitted for it
    assert "Algebra.Ring.helper_comm" not in by_query

    # scale is a `def`, not a theorem/lemma query
    assert "Algebra.Ring.scale" not in by_query

    # target_main should resolve `helper_comm` (to Algebra.Ring.helper_comm, NOT Other.helper_comm)
    # and `Algebra.Ring.scale`, while ignoring tactics `rw`, `have`, `let`, `exact`, and self.
    target_pair = by_query["Algebra.Ring.target_main"]
    assert target_pair["target_names"] == ["Algebra.Ring.helper_comm", "Algebra.Ring.scale"]
    assert target_pair["query_decl_idx"] not in target_pair["target_lemma_indices"]

    # cross_ns_thm uses qualified Algebra.Ring.helper_comm
    cross_pair = by_query["cross_ns_thm"]
    assert cross_pair["target_names"] == ["Algebra.Ring.helper_comm"]


def test_extract_premise_pairs_avoids_self_reference() -> None:
    decls = [
        LeanDeclaration(
            full_name="Ns.rec_thm",
            short_name="rec_thm",
            namespace="Ns",
            kind="theorem",
            signature="True",
            proof_body="exact rec_thm",
            referenced_identifiers=["rec_thm", "Ns.rec_thm", "rw", "exact"],
        )
    ]
    assert extract_premise_pairs(decls) == []


def test_mutual_block_class_inductive_and_suffix_matching() -> None:
    src = """
    namespace Math.Core

    mutual
      def isEven : Nat → Bool
        | 0 => true
        | n + 1 => isOdd n

      def isOdd : Nat → Bool
        | 0 => false
        | n + 1 => isEven n
    end

    class inductive MyDecidable (p : Prop) : Type
      | isFalse : ¬ p → MyDecidable p
      | isTrue : p → MyDecidable p

    theorem even_zero_ok : isEven 0 = true := by
      have _ := @isOdd 0
      rfl

    theorem even_uses_both : isEven 0 = true := by
      have _ := isEven 0
      have _ := @isOdd 0
      rfl

    end Math.Core

    theorem outside_uses_suffix : True := by
      have h := Core.even_zero_ok
      exact trivial
    """
    decls = parse_lean_source(src)
    assert [(d.kind, d.full_name) for d in decls] == [
        ("def", "Math.Core.isEven"),
        ("def", "Math.Core.isOdd"),
        ("class", "Math.Core.MyDecidable"),
        ("theorem", "Math.Core.even_zero_ok"),
        ("theorem", "Math.Core.even_uses_both"),
        ("theorem", "outside_uses_suffix"),
    ]
    assert "_" not in decls[3].referenced_identifiers
    assert "isEven" not in decls[3].referenced_identifiers

    pairs = extract_premise_pairs(decls)
    by_query = {p["query_name"]: p["target_names"] for p in pairs}
    assert by_query["Math.Core.even_zero_ok"] == ["Math.Core.isOdd"]
    assert by_query["Math.Core.even_uses_both"] == ["Math.Core.isEven", "Math.Core.isOdd"]
    assert by_query["outside_uses_suffix"] == ["Math.Core.even_zero_ok"]
