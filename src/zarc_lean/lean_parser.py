"""Fast, comment-aware Lean 4 declaration card extractor and proof-dependency parser."""

from __future__ import annotations

import inspect
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "LeanDeclaration",
    "extract_premise_pairs",
    "format_asymmetric_query",
    "format_declaration_card",
    "parse_lean_file",
    "parse_lean_source",
]

DECL_KINDS: frozenset[str] = frozenset(
    {"theorem", "lemma", "def", "abbrev", "structure", "class", "inductive", "axiom", "megatheorem"}
)

MODIFIER_KEYWORDS: frozenset[str] = frozenset(
    {"private", "protected", "noncomputable", "unsafe", "partial", "nonrec", "meta", "public"}
)

# Keywords that unambiguously start a new top-level command when seen at line start
# and bracket depth 0.
_UNAMBIGUOUS_TOP_LEVEL_KEYWORDS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "structure",
        "class",
        "inductive",
        "axiom",
        "megatheorem",
        "namespace",
        "section",
        "mutual",
        "end",
        "import",
        "example",
        "instance",
        "opaque",
        "macro",
        "macro_rules",
        "syntax",
        "elab",
        "declare_syntax_cat",
        "initialize",
        "builtin_initialize",
    }
)

# Starters that may also appear indented inside `where` or `open ... in` blocks,
# so they only terminate a preceding declaration when col <= decl_col.
_INDENT_GATED_TOP_LEVEL_STARTERS: frozenset[str] = frozenset(
    {
        "private",
        "protected",
        "noncomputable",
        "unsafe",
        "partial",
        "nonrec",
        "meta",
        "public",
        "open",
        "variable",
        "universe",
        "set_option",
        "attribute",
        "export",
        "prelude",
        "init_quot",
    }
)

_SCOPED_IN_COMMANDS: frozenset[str] = frozenset(
    {"open", "variable", "universe", "set_option", "attribute"}
)

_LEAN_KEYWORDS_AND_TACTICS: frozenset[str] = frozenset(
    {
        # Core language keywords & sorts
        "by",
        "fun",
        "let",
        "rec",
        "have",
        "show",
        "in",
        "with",
        "match",
        "if",
        "then",
        "else",
        "do",
        "return",
        "where",
        "calc",
        "from",
        "at",
        "using",
        "only",
        "sorry",
        "admit",
        "true",
        "false",
        "True",
        "False",
        "Type",
        "Prop",
        "Sort",
        "this",
        "it",
        "_",
        "generalizing",
        "motive",
        "forall",
        "exists",
        "nomatch",
        "nofun",
        "deriving",
        "extends",
        "structure",
        "class",
        "inductive",
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "axiom",
        "megatheorem",
        "private",
        "protected",
        "noncomputable",
        "unsafe",
        "partial",
        "public",
        "open",
        "classical",
        "Classical",
        # Built-in & Mathlib core tactics
        "rw",
        "rewrite",
        "erw",
        "simp",
        "simp_all",
        "simp_rw",
        "dsimp",
        "exact",
        "eexact",
        "apply",
        "eapply",
        "fapply",
        "refine",
        "intro",
        "intros",
        "rintro",
        "cases",
        "rcases",
        "induction",
        "obtain",
        "suffices",
        "constructor",
        "left",
        "right",
        "use",
        "rfl",
        "trivial",
        "decide",
        "omega",
        "linarith",
        "nlinarith",
        "ring",
        "ring_nf",
        "abel",
        "group",
        "norm_num",
        "positivity",
        "polyrith",
        "aesop",
        "tauto",
        "contradiction",
        "exfalso",
        "assumption",
        "clear",
        "rename",
        "rename_i",
        "subst",
        "revert",
        "generalize",
        "specialize",
        "ext",
        "funext",
        "congr",
        "symm",
        "trans",
        "change",
        "unfold",
        "push_neg",
        "by_contra",
        "by_cases",
        "split",
        "split_ifs",
        "fin_cases",
        "interval_cases",
        "norm_cast",
        "push_cast",
        "exact_mod_cast",
        "mod_cast",
        "gcongr",
        "rel",
        "convert",
        "filter_upwards",
        "continuity",
        "measurability",
        "fun_prop",
        "done",
        "all_goals",
        "any_goals",
        "try",
        "first",
        "repeat",
        "focus",
        "skip",
        "case",
        "next",
        "swap",
        "rotate_left",
        "rotate_right",
        "pick_goal",
        "set",
        "inhabit",
        "choose",
        "wlog",
        "lift",
        "injection",
        "injections",
        "contradict",
        "trivial",
        "ac_rfl",
        "cc",
        "field_simp",
        "linear_combination",
        "nontriviality",
        "borelize",
        "fconstructor",
        "existsi",
        "refine'",
        "apply'",
        "exact'",
        "congr'",
    }
)

_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
_CHAR_ESCAPE_RE = re.compile(
    r"^'(?:[^'\\\n\r]|\\(?:[nrt\\'\"0]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}))'"
)

_OPEN_BRACKETS = {"(": ")", "[": "]", "{": "}"}
_CLOSE_BRACKETS = {")": "(", "]": "[", "}": "{"}


@dataclass(slots=True)
class LeanDeclaration:
    """Structured representation of a Lean 4 declaration without proof-body leakage in cards."""

    full_name: str
    short_name: str
    namespace: str
    kind: str
    attributes: list[str] = field(default_factory=list)
    docstring: str = ""
    signature: str = ""
    proof_body: str = ""
    imports: list[str] = field(default_factory=list)
    file_path: str = ""
    paper_id: str = ""
    library_kind: str = "paper"
    axiom_tier: int = 0
    uses_sorry: bool = False
    referenced_identifiers: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _Token:
    kind: str  # IDENT, QUOTED_IDENT, NUMBER, STRING, DOCSTRING, COMMENT, OP, PUNCT
    text: str
    start: int
    end: int
    line: int
    col: int
    line_start: bool


def _is_ident_start(ch: str) -> bool:
    if ch == "_" or ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
        return True
    if ord(ch) < 128:
        return False
    if ch in ("λ", "Π", "Σ"):
        return False
    return unicodedata.category(ch).startswith("L")


def _is_ident_part(ch: str) -> bool:
    if _is_ident_start(ch) or ("0" <= ch <= "9") or ch in ("_", "'", "!", "?", "✝"):
        return True
    if ord(ch) < 128:
        return False
    if ch in ("λ", "Π", "Σ"):
        return False
    code = ord(ch)
    if (0x2070 <= code <= 0x209F) or (0x1D62 <= code <= 0x1D6A):
        return True
    return unicodedata.category(ch).startswith(("L", "N"))


def _tokenize_lean(src: str) -> list[_Token]:
    """Single-pass comment/string/guillemet-aware Lean 4 lexer."""
    tokens: list[_Token] = []
    n = len(src)
    i = 0
    line = 1
    col = 0
    at_line_start = True

    def advance_char() -> None:
        nonlocal i, line, col
        if src[i] == "\n":
            line += 1
            col = 0
        else:
            col += 1
        i += 1

    while i < n:
        ch = src[i]

        # Whitespace
        if ch in (" ", "\t", "\r", "\n"):
            if ch == "\n":
                at_line_start = True
            advance_char()
            continue

        # Line comment: -- ...
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            start, tok_line, tok_col = i, line, col
            while i < n and src[i] != "\n":
                advance_char()
            tokens.append(_Token("COMMENT", src[start:i], start, i, tok_line, tok_col, at_line_start))
            continue

        # Block comment / Docstring: /- ... -/ (nested!)
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            start, tok_line, tok_col = i, line, col
            is_doc = (
                i + 2 < n
                and src[i + 2] == "-"
                and not (i + 3 < n and src[i + 3] == "/")
            )
            is_mod_doc = i + 2 < n and src[i + 2] == "!"
            advance_char()
            advance_char()
            if is_doc or is_mod_doc:
                advance_char()
            depth = 1
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "-":
                    depth += 1
                    advance_char()
                    advance_char()
                elif src[i] == "-" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    advance_char()
                    advance_char()
                else:
                    advance_char()
            tok_kind = "DOCSTRING" if is_doc else "COMMENT"
            tokens.append(
                _Token(tok_kind, src[start:i], start, i, tok_line, tok_col, at_line_start)
            )
            if tok_kind == "DOCSTRING":
                at_line_start = False
            continue

        # String literal "..."
        if ch == '"':
            start, tok_line, tok_col = i, line, col
            advance_char()
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    advance_char()
                    advance_char()
                elif src[i] == '"':
                    advance_char()
                    break
                else:
                    advance_char()
            tokens.append(_Token("STRING", src[start:i], start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        # Char literal '...' (only when not preceded by identifier char)
        if ch == "'" and (i == 0 or not _is_ident_part(src[i - 1])):
            m = _CHAR_ESCAPE_RE.match(src[i : i + 10])
            if m:
                start, tok_line, tok_col = i, line, col
                for _ in range(m.end()):
                    advance_char()
                tokens.append(
                    _Token("STRING", src[start:i], start, i, tok_line, tok_col, at_line_start)
                )
                at_line_start = False
                continue

        # Guillemet quoted identifier «...»
        if ch == "«":
            start, tok_line, tok_col = i, line, col
            advance_char()
            while i < n and src[i] != "»":
                advance_char()
            if i < n and src[i] == "»":
                advance_char()
            tokens.append(
                _Token("QUOTED_IDENT", src[start:i], start, i, tok_line, tok_col, at_line_start)
            )
            at_line_start = False
            continue

        # Numbers
        if "0" <= ch <= "9":
            start, tok_line, tok_col = i, line, col
            while i < n and (
                ("0" <= src[i] <= "9")
                or ("a" <= src[i] <= "f")
                or ("A" <= src[i] <= "F")
                or src[i] in ("x", "X", "b", "B", "o", "O", "_")
            ):
                advance_char()
            tokens.append(_Token("NUMBER", src[start:i], start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        # Identifiers
        if _is_ident_start(ch):
            start, tok_line, tok_col = i, line, col
            advance_char()
            while i < n and _is_ident_part(src[i]):
                advance_char()
            tokens.append(_Token("IDENT", src[start:i], start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        # Multi-character operators we care about for structural parsing
        if ch == ":" and i + 1 < n and src[i + 1] == "=":
            start, tok_line, tok_col = i, line, col
            advance_char()
            advance_char()
            tokens.append(_Token("OP", ":=", start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        if ch == "=" and i + 1 < n and src[i + 1] == ">":
            start, tok_line, tok_col = i, line, col
            advance_char()
            advance_char()
            tokens.append(_Token("OP", "=>", start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        # Hash commands (#check, #eval, etc.)
        if ch == "#":
            start, tok_line, tok_col = i, line, col
            advance_char()
            while i < n and _is_ident_part(src[i]):
                advance_char()
            tokens.append(_Token("PUNCT", src[start:i], start, i, tok_line, tok_col, at_line_start))
            at_line_start = False
            continue

        # Single-char punctuation / operator
        start, tok_line, tok_col = i, line, col
        advance_char()
        tokens.append(_Token("PUNCT", ch, start, i, tok_line, tok_col, at_line_start))
        at_line_start = False

    return tokens


def _clean_docstring(raw: str) -> str:
    """Strip outer /-- ... -/ and dedent cleanly."""
    inner = raw
    if inner.startswith("/--"):
        inner = inner[3:]
    if inner.endswith("-/"):
        inner = inner[:-2]
    return inspect.cleandoc(inner).strip()


def _strip_guillemets(name: str) -> str:
    if name.startswith("«") and name.endswith("»") and len(name) >= 2:
        return name[1:-1]
    return name


def _parse_dotted_name(tokens: list[_Token], idx: int) -> tuple[str, list[str], int]:
    """Parse a possibly dotted Lean name starting at tokens[idx].

    Stops before `.{` (universe level annotations) and numeric projections like `.1`.
    Returns `(joined_name, segments, next_idx)`.
    """
    n = len(tokens)
    segments: list[str] = []
    cur = idx
    while cur < n and tokens[cur].kind == "COMMENT":
        cur += 1
    if cur >= n or tokens[cur].kind not in ("IDENT", "QUOTED_IDENT"):
        return "", [], idx

    first = tokens[cur]
    segments.append(_strip_guillemets(first.text))
    last_end = first.end
    cur += 1

    while cur < n:
        if tokens[cur].kind != "PUNCT" or tokens[cur].text != ".":
            break
        dot = tokens[cur]
        if dot.start != last_end:
            break
        if cur + 1 >= n:
            break
        nxt = tokens[cur + 1]
        if nxt.start != dot.end:
            break
        if nxt.kind not in ("IDENT", "QUOTED_IDENT"):
            break
        segments.append(_strip_guillemets(nxt.text))
        last_end = nxt.end
        cur += 2

    return ".".join(segments), segments, cur


def _parse_attribute_block(tokens: list[_Token], idx: int) -> tuple[list[str], int]:
    """Parse an `@[attr1, attr2 (cfg), ...]` block starting at `@`.

    Returns `(attributes, next_idx)` after the closing `]`.
    """
    n = len(tokens)
    # tokens[idx] is '@', tokens[idx + 1] is '['
    cur = idx + 2
    depth = 1
    paren_depth = 0
    brace_depth = 0

    current_chunk: list[_Token] = []
    chunks: list[list[_Token]] = []

    while cur < n and depth > 0:
        tok = tokens[cur]
        if tok.kind == "COMMENT":
            cur += 1
            continue
        if tok.kind == "PUNCT":
            if tok.text == "[":
                depth += 1
            elif tok.text == "]":
                depth -= 1
                if depth == 0:
                    if current_chunk:
                        chunks.append(current_chunk)
                    cur += 1
                    break
            elif tok.text == "(":
                paren_depth += 1
            elif tok.text == ")" and paren_depth > 0:
                paren_depth -= 1
            elif tok.text == "{":
                brace_depth += 1
            elif tok.text == "}" and brace_depth > 0:
                brace_depth -= 1
            elif tok.text == "," and depth == 1 and paren_depth == 0 and brace_depth == 0:
                chunks.append(current_chunk)
                current_chunk = []
                cur += 1
                continue
        current_chunk.append(tok)
        cur += 1

    attrs: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        c_idx = 0
        # Skip optional `local` / `scoped` prefix when followed by an attribute name
        if (
            chunk[0].kind == "IDENT"
            and chunk[0].text in ("local", "scoped")
            and len(chunk) > 1
            and chunk[1].kind in ("IDENT", "QUOTED_IDENT")
        ):
            c_idx = 1
        name, _, _ = _parse_dotted_name(chunk, c_idx)
        if name:
            attrs.append(name)
        elif chunk[c_idx].kind in ("IDENT", "QUOTED_IDENT"):
            attrs.append(_strip_guillemets(chunk[c_idx].text))
    return attrs, cur


def _is_attr_start(tokens: list[_Token], idx: int) -> bool:
    return (
        idx + 1 < len(tokens)
        and tokens[idx].kind == "PUNCT"
        and tokens[idx].text == "@"
        and tokens[idx + 1].kind == "PUNCT"
        and tokens[idx + 1].text == "["
        and tokens[idx].end == tokens[idx + 1].start
    )


def _is_top_level_starter(tokens: list[_Token], idx: int, decl_col: int) -> bool:
    """Return True if tokens[idx] starts a new top-level command at bracket depth 0."""
    tok = tokens[idx]
    if not tok.line_start:
        return False

    if tok.kind == "IDENT":
        if tok.text in _UNAMBIGUOUS_TOP_LEVEL_KEYWORDS:
            return True
        if tok.text in _INDENT_GATED_TOP_LEVEL_STARTERS and tok.col <= decl_col:
            return True
        return False

    if tok.kind == "DOCSTRING" and tok.col <= decl_col:
        return True

    if tok.kind == "PUNCT" and tok.text.startswith("#") and tok.col <= decl_col:
        return True

    if _is_attr_start(tokens, idx) and tok.col <= decl_col:
        return True

    return False


def _normalize_span(
    src: str,
    span_start: int,
    span_end: int,
    tokens: list[_Token],
    tok_start_idx: int,
    tok_end_idx: int,
) -> str:
    """Slice `src[span_start:span_end]`, stripping comments and normalizing non-string whitespace."""
    if span_start >= span_end:
        return ""

    pieces: list[str] = []
    cursor = span_start
    for k in range(tok_start_idx, tok_end_idx):
        tok = tokens[k]
        if tok.end <= span_start:
            continue
        if tok.start >= span_end:
            break
        if tok.kind == "COMMENT":
            s = max(tok.start, span_start)
            e = min(tok.end, span_end)
            if cursor < s:
                pieces.append(re.sub(r"\s+", " ", src[cursor:s]))
            pieces.append(" ")
            cursor = e
        elif tok.kind == "STRING":
            s = max(tok.start, span_start)
            e = min(tok.end, span_end)
            if cursor < s:
                pieces.append(re.sub(r"\s+", " ", src[cursor:s]))
            pieces.append(src[s:e])
            cursor = e

    if cursor < span_end:
        pieces.append(re.sub(r"\s+", " ", src[cursor:span_end]))

    normalized = re.sub(r" {2,}", " ", "".join(pieces)).strip()
    if normalized.startswith(":"):
        normalized = normalized[1:].lstrip()
    return normalized


def _extract_body_identifiers(
    tokens: list[_Token],
    body_start: int,
    body_end: int,
    tok_start_idx: int,
    tok_end_idx: int,
) -> tuple[bool, list[str]]:
    """Scan proof-body tokens for `sorry` and candidate referenced identifiers."""
    uses_sorry = False
    refs: list[str] = []
    seen_refs: set[str] = set()

    idx = tok_start_idx
    while idx < tok_end_idx and tokens[idx].end <= body_start:
        idx += 1

    while idx < tok_end_idx and tokens[idx].start < body_end:
        tok = tokens[idx]
        if tok.kind in ("COMMENT", "STRING", "NUMBER", "DOCSTRING"):
            idx += 1
            continue

        if tok.kind == "IDENT" and tok.text == "sorry":
            uses_sorry = True
            idx += 1
            continue

        if tok.kind in ("IDENT", "QUOTED_IDENT"):
            name, _, next_idx = _parse_dotted_name(tokens, idx)
            if name and name not in _LEAN_KEYWORDS_AND_TACTICS and name not in seen_refs:
                seen_refs.add(name)
                refs.append(name)
            idx = max(next_idx, idx + 1)
            continue

        idx += 1

    return uses_sorry, refs


def _pop_scope_end(scope_stack: list[tuple[str, str | None]], end_name: str) -> None:
    """Pop namespace/section scopes matching `end Foo.Bar` or bare `end`."""
    if not scope_stack:
        return
    if not end_name:
        scope_stack.pop()
        return

    parts = [p for p in end_name.split(".") if p]
    for target in reversed(parts):
        # Find nearest matching scope from top of stack
        match_pos = -1
        for pos in range(len(scope_stack) - 1, -1, -1):
            if scope_stack[pos][1] == target:
                match_pos = pos
                break
        if match_pos != -1:
            del scope_stack[match_pos:]


def _derive_paper_id(path: Path, root: Path, library_kind: str) -> tuple[str, str]:
    """Derive `(file_path, paper_id)` from `path` relative to `root`."""
    try:
        rel = path.relative_to(root)
        file_path_str = rel.as_posix()
        rel_parts = rel.parts
    except ValueError:
        file_path_str = path.as_posix()
        rel_parts = path.parts

    m = _ARXIV_RE.search(file_path_str)
    if m:
        return file_path_str, m.group(1)

    if library_kind == "paperlib":
        module_parts = list(Path(file_path_str).with_suffix("").parts)
        return file_path_str, ".".join(module_parts) if module_parts else path.stem

    if len(rel_parts) > 1:
        return file_path_str, rel_parts[0]
    return file_path_str, path.stem


def _split_signature_and_body(
    kind: str,
    tokens: list[_Token],
    sig_tok_idx: int,
    decl_end_tok_idx: int,
    sig_start_offset: int,
    decl_end_offset: int,
) -> tuple[int, int]:
    """Find `(sig_end_offset, body_start_offset)` splitting signature from proof/body."""
    if kind in ("axiom", "megatheorem"):
        return decl_end_offset, decl_end_offset

    depth = 0
    seen_colon = False
    pending_let_assign = False
    first_pipe_tok: _Token | None = None

    for k in range(sig_tok_idx, decl_end_tok_idx):
        tok = tokens[k]
        if tok.kind in ("COMMENT", "STRING", "DOCSTRING"):
            continue

        if tok.kind == "PUNCT":
            if tok.text in _OPEN_BRACKETS:
                depth += 1
                continue
            if tok.text in _CLOSE_BRACKETS:
                if depth > 0:
                    depth -= 1
                continue

        if depth != 0:
            continue

        if kind in ("structure", "class", "inductive"):
            if tok.kind == "IDENT" and tok.text in ("where", "deriving"):
                return tok.start, tok.end if tok.text == "where" else tok.start
            if tok.kind == "OP" and tok.text == ":=":
                return tok.start, tok.end
            if tok.kind == "PUNCT" and tok.text == "|":
                return tok.start, tok.start
            continue

        # theorem / lemma / def / abbrev
        if tok.kind == "PUNCT" and tok.text == ":" and not seen_colon:
            seen_colon = True
            continue

        if seen_colon and tok.kind == "IDENT" and tok.text in ("let", "have"):
            pending_let_assign = True
            continue

        if tok.kind == "OP" and tok.text == ":=":
            if pending_let_assign:
                pending_let_assign = False
                continue
            return tok.start, tok.end

        if seen_colon and tok.kind == "PUNCT" and tok.text == "|" and first_pipe_tok is None:
            first_pipe_tok = tok

    if first_pipe_tok is not None:
        return first_pipe_tok.start, first_pipe_tok.start

    return decl_end_offset, decl_end_offset


def parse_lean_source(
    source: str,
    file_path: str = "",
    paper_id: str = "",
    library_kind: str = "paper",
) -> list[LeanDeclaration]:
    """Parse Lean 4 source code string into a list of `LeanDeclaration` objects."""
    tokens = _tokenize_lean(source)
    n = len(tokens)

    imports: list[str] = []
    seen_imports: set[str] = set()
    scope_stack: list[tuple[str, str | None]] = []
    decls: list[LeanDeclaration] = []

    pending_doc = ""
    pending_attrs: list[str] = []
    pending_mods: list[str] = []
    decl_start_col: int | None = None

    def reset_pending(clear_doc: bool = True) -> None:
        nonlocal pending_doc, pending_attrs, pending_mods, decl_start_col
        if clear_doc:
            pending_doc = ""
        pending_attrs = []
        pending_mods = []
        decl_start_col = None

    i = 0
    while i < n:
        tok = tokens[i]

        if tok.kind == "COMMENT":
            i += 1
            continue

        if tok.kind == "DOCSTRING":
            pending_doc = _clean_docstring(tok.text)
            i += 1
            continue

        if _is_attr_start(tokens, i):
            if decl_start_col is None:
                decl_start_col = tok.col
            attrs, i = _parse_attribute_block(tokens, i)
            pending_attrs.extend(attrs)
            continue

        if tok.kind == "IDENT" and tok.text in MODIFIER_KEYWORDS:
            # Handle `public import` / `public meta import` / `public section` / `noncomputable section`
            nxt_idx = i + 1
            while nxt_idx < n and (
                tokens[nxt_idx].kind == "COMMENT"
                or (tokens[nxt_idx].kind == "IDENT" and tokens[nxt_idx].text in MODIFIER_KEYWORDS)
            ):
                nxt_idx += 1
            if nxt_idx < n and tokens[nxt_idx].kind == "IDENT" and tokens[nxt_idx].text in ("import", "section"):
                i = nxt_idx
                continue
            if decl_start_col is None:
                decl_start_col = tok.col
            pending_mods.append(tok.text)
            i += 1
            continue

        # Scope and import commands
        if tok.kind == "IDENT" and tok.text == "import":
            reset_pending()
            imp_idx = i + 1
            while imp_idx < n and tokens[imp_idx].kind == "COMMENT":
                imp_idx += 1
            if (
                imp_idx + 1 < n
                and tokens[imp_idx].kind == "IDENT"
                and tokens[imp_idx].text == "all"
                and tokens[imp_idx + 1].line == tokens[imp_idx].line
                and tokens[imp_idx + 1].kind in ("IDENT", "QUOTED_IDENT")
            ):
                imp_idx += 1
            mod_name, _, i = _parse_dotted_name(tokens, imp_idx)
            if mod_name and mod_name not in seen_imports:
                seen_imports.add(mod_name)
                imports.append(mod_name)
            continue

        if tok.kind == "IDENT" and tok.text == "namespace":
            reset_pending()
            ns_name, parts, i = _parse_dotted_name(tokens, i + 1)
            for part in parts:
                scope_stack.append(("namespace", part))
            continue

        if tok.kind == "IDENT" and tok.text == "section":
            reset_pending()
            cur = i + 1
            while cur < n and tokens[cur].kind == "COMMENT":
                cur += 1
            if (
                cur < n
                and tokens[cur].kind in ("IDENT", "QUOTED_IDENT")
                and tokens[cur].line == tok.line
                and tokens[cur].text not in _UNAMBIGUOUS_TOP_LEVEL_KEYWORDS
                and tokens[cur].text not in _INDENT_GATED_TOP_LEVEL_STARTERS
            ):
                sec_name, _, i = _parse_dotted_name(tokens, cur)
                scope_stack.append(("section", sec_name))
            else:
                scope_stack.append(("section", None))
                i += 1
            continue

        if tok.kind == "IDENT" and tok.text == "mutual":
            reset_pending()
            scope_stack.append(("mutual", None))
            i += 1
            continue

        if tok.kind == "IDENT" and tok.text == "end":
            reset_pending()
            cur = i + 1
            while cur < n and tokens[cur].kind == "COMMENT":
                cur += 1
            if (
                cur < n
                and tokens[cur].kind in ("IDENT", "QUOTED_IDENT")
                and tokens[cur].line == tok.line
                and tokens[cur].text not in _UNAMBIGUOUS_TOP_LEVEL_KEYWORDS
                and tokens[cur].text not in _INDENT_GATED_TOP_LEVEL_STARTERS
            ):
                end_name, _, i = _parse_dotted_name(tokens, cur)
                _pop_scope_end(scope_stack, end_name)
            else:
                _pop_scope_end(scope_stack, "")
                i += 1
            continue

        # Target declarations
        if tok.kind == "IDENT" and tok.text in DECL_KINDS:
            kind = tok.text
            eff_col = decl_start_col if decl_start_col is not None else tok.col
            cur = i + 1

            # Handle `class inductive Foo ...`
            if kind == "class":
                peek = cur
                while peek < n and tokens[peek].kind == "COMMENT":
                    peek += 1
                if peek < n and tokens[peek].kind == "IDENT" and tokens[peek].text == "inductive":
                    cur = peek + 1

            raw_name, name_parts, after_name_idx = _parse_dotted_name(tokens, cur)
            if not raw_name:
                reset_pending()
                i += 1
                continue

            active_ns = [name for skind, name in scope_stack if skind == "namespace" and name]
            if name_parts and name_parts[0] == "_root_":
                full_parts = name_parts[1:]
            else:
                full_parts = active_ns + name_parts

            if not full_parts:
                full_parts = [raw_name]
            short_name = full_parts[-1]
            namespace = ".".join(full_parts[:-1])
            full_name = ".".join(full_parts)

            # Find end of declaration (next top-level command at bracket depth 0)
            depth = 0
            decl_end_tok_idx = after_name_idx
            while decl_end_tok_idx < n:
                t = tokens[decl_end_tok_idx]
                if t.kind in ("COMMENT", "STRING", "DOCSTRING"):
                    if depth == 0 and t.kind == "DOCSTRING" and _is_top_level_starter(tokens, decl_end_tok_idx, eff_col):
                        break
                    decl_end_tok_idx += 1
                    continue
                if t.kind == "PUNCT":
                    if t.text in _OPEN_BRACKETS:
                        depth += 1
                        decl_end_tok_idx += 1
                        continue
                    if t.text in _CLOSE_BRACKETS:
                        if depth > 0:
                            depth -= 1
                        decl_end_tok_idx += 1
                        continue
                if depth == 0 and _is_top_level_starter(tokens, decl_end_tok_idx, eff_col):
                    break
                decl_end_tok_idx += 1

            # End character offset excludes trailing comments belonging to the next item
            last_code_idx = decl_end_tok_idx - 1
            while last_code_idx >= after_name_idx and tokens[last_code_idx].kind == "COMMENT":
                last_code_idx -= 1
            sig_start_offset = tokens[after_name_idx - 1].end
            decl_end_offset = (
                tokens[last_code_idx].end if last_code_idx >= after_name_idx else sig_start_offset
            )

            sig_end_offset, body_start_offset = _split_signature_and_body(
                kind=kind,
                tokens=tokens,
                sig_tok_idx=after_name_idx,
                decl_end_tok_idx=decl_end_tok_idx,
                sig_start_offset=sig_start_offset,
                decl_end_offset=decl_end_offset,
            )

            signature = _normalize_span(
                source,
                sig_start_offset,
                sig_end_offset,
                tokens,
                after_name_idx,
                decl_end_tok_idx,
            )
            proof_body = (
                source[body_start_offset:decl_end_offset].strip()
                if body_start_offset < decl_end_offset
                else ""
            )

            uses_sorry, referenced_identifiers = _extract_body_identifiers(
                tokens, body_start_offset, decl_end_offset, after_name_idx, decl_end_tok_idx
            )

            attrs = list(pending_attrs)
            if uses_sorry:
                axiom_tier = 2
            elif (
                kind in ("axiom", "megatheorem")
                or "megatheorem" in attrs
                or "megatheorem_corollary" in attrs
            ):
                axiom_tier = 1
            else:
                axiom_tier = 0

            decls.append(
                LeanDeclaration(
                    full_name=full_name,
                    short_name=short_name,
                    namespace=namespace,
                    kind=kind,
                    attributes=attrs,
                    docstring=pending_doc,
                    signature=signature,
                    proof_body=proof_body,
                    imports=list(imports),
                    file_path=file_path,
                    paper_id=paper_id,
                    library_kind=library_kind,
                    axiom_tier=axiom_tier,
                    uses_sorry=uses_sorry,
                    referenced_identifiers=referenced_identifiers,
                )
            )

            reset_pending()
            i = decl_end_tok_idx
            continue

        # Non-target top-level commands (open, variable, instance, example, #check, etc.)
        cmd_name = tok.text if tok.kind == "IDENT" else ""
        eff_col = decl_start_col if decl_start_col is not None else tok.col
        reset_pending()

        # Skip until next top-level starter (or `in` for scoped commands like `open X in`)
        depth = 0
        j = i + 1
        while j < n:
            t = tokens[j]
            if t.kind in ("COMMENT", "STRING"):
                j += 1
                continue
            if t.kind == "DOCSTRING":
                if depth == 0 and _is_top_level_starter(tokens, j, eff_col):
                    break
                j += 1
                continue
            if t.kind == "PUNCT":
                if t.text in _OPEN_BRACKETS:
                    depth += 1
                    j += 1
                    continue
                if t.text in _CLOSE_BRACKETS:
                    if depth > 0:
                        depth -= 1
                    j += 1
                    continue
            if depth == 0:
                if cmd_name in _SCOPED_IN_COMMANDS and t.kind == "IDENT" and t.text == "in":
                    j += 1
                    break
                if _is_top_level_starter(tokens, j, eff_col):
                    break
            j += 1
        i = j

    return decls


def parse_lean_file(
    path: Path,
    root: Path,
    library_kind: str = "paper",
) -> list[LeanDeclaration]:
    """Read and parse a `.lean` file into `LeanDeclaration` records."""
    path = Path(path)
    root = Path(root)
    source = path.read_text(encoding="utf-8")
    file_path, paper_id = _derive_paper_id(path, root, library_kind)
    return parse_lean_source(
        source=source,
        file_path=file_path,
        paper_id=paper_id,
        library_kind=library_kind,
    )


def format_declaration_card(decl: LeanDeclaration, topic_hint: str = "") -> str:
    """Format a compact canonical declaration card strictly without proof-body leakage."""
    lines = [f"[{decl.kind}] {decl.full_name}"]
    meta_parts = [
        f"library={decl.library_kind}",
        f"paper={decl.paper_id}" if decl.paper_id else "",
        f"namespace={decl.namespace or 'root'}",
        f"axiom_tier={decl.axiom_tier}",
    ]
    if decl.uses_sorry:
        meta_parts.append("sorry=true")
    if decl.attributes:
        meta_parts.append(f"attrs={','.join(decl.attributes)}")
    if topic_hint:
        meta_parts.append(f"topic={topic_hint.strip()}")
    lines.append("Metadata: " + " | ".join(part for part in meta_parts if part))
    if decl.docstring:
        lines.append(f"Docstring: {decl.docstring}")
    lines.append(f"Signature: {decl.signature}")
    return "\n".join(lines)


def format_asymmetric_query(decl: LeanDeclaration, include_docstring: bool = False) -> str:
    """Format a theorem/lemma's goal state as an asymmetric retrieval query (no proof body)."""
    query = (
        "Retrieve Lean 4 lemmas whose type signature helps prove this goal state:\n"
        f"{decl.signature}"
    )
    if include_docstring and decl.docstring:
        query += f"\nContext: {decl.docstring}"
    return query


def _rank_candidates(
    candidates: list[int],
    query_idx: int,
    decls: list[LeanDeclaration],
) -> list[int]:
    """Rank ambiguous short-name matches by locality (same file/before query > same paper)."""
    q = decls[query_idx]

    def score(cand_idx: int) -> tuple[int, int, int, int]:
        c = decls[cand_idx]
        same_file = 0 if (q.file_path and c.file_path == q.file_path) else 1
        defined_before = 0 if (same_file == 0 and cand_idx < query_idx) else 1
        same_ns = 0 if (q.namespace and c.namespace == q.namespace) else 1
        same_paper = 0 if (q.paper_id and c.paper_id == q.paper_id) else 1
        return (same_file, defined_before, same_ns, same_paper)

    return sorted(candidates, key=score)


def extract_premise_pairs(decls: list[LeanDeclaration]) -> list[dict]:
    """Build `(query_decl_idx, target_lemma_indices)` ground-truth pairs from proof references."""
    by_full_name: dict[str, list[int]] = {}
    by_short_name: dict[str, list[int]] = {}
    by_suffix: dict[str, list[int]] = {}

    for idx, decl in enumerate(decls):
        if decl.full_name:
            by_full_name.setdefault(decl.full_name, []).append(idx)
            parts = decl.full_name.split(".")
            for start_pos in range(1, len(parts) - 1):
                suf = ".".join(parts[start_pos:])
                by_suffix.setdefault(suf, []).append(idx)
        if decl.short_name:
            by_short_name.setdefault(decl.short_name, []).append(idx)

    pairs: list[dict] = []
    for q_idx, q in enumerate(decls):
        if q.kind not in ("theorem", "lemma"):
            continue

        # Build enclosing namespace prefixes from innermost to outermost
        ns_prefixes: list[str] = []
        if q.namespace:
            parts = q.namespace.split(".")
            for k in range(len(parts), 0, -1):
                ns_prefixes.append(".".join(parts[:k]))

        target_indices: list[int] = []
        seen_targets: set[int] = set()

        def add_target(cand_idx: int) -> None:
            if cand_idx != q_idx and cand_idx not in seen_targets:
                seen_targets.add(cand_idx)
                target_indices.append(cand_idx)

        for ident in q.referenced_identifiers:
            if not ident or ident in _LEAN_KEYWORDS_AND_TACTICS:
                continue

            # 1. Exact full_name match
            exact_hits = [i for i in by_full_name.get(ident, ()) if i != q_idx]
            if exact_hits:
                add_target(_rank_candidates(exact_hits, q_idx, decls)[0])
                continue

            # 2. Qualified lookup relative to enclosing namespace(s)
            ns_hit: int | None = None
            for prefix in ns_prefixes:
                scoped_hits = [
                    i for i in by_full_name.get(f"{prefix}.{ident}", ()) if i != q_idx
                ]
                if scoped_hits:
                    ns_hit = _rank_candidates(scoped_hits, q_idx, decls)[0]
                    break
            if ns_hit is not None:
                add_target(ns_hit)
                continue

            # 3. Partial qualified suffix match (e.g. `Sub.helper` -> `Namespace.Sub.helper`)
            if "." in ident:
                suffix_hits = [i for i in by_suffix.get(ident, ()) if i != q_idx]
                if suffix_hits:
                    add_target(_rank_candidates(suffix_hits, q_idx, decls)[0])
                    continue

            # 4. Short-name fallback
            short_hits = [i for i in by_short_name.get(ident, ()) if i != q_idx]
            if short_hits:
                add_target(_rank_candidates(short_hits, q_idx, decls)[0])

        if target_indices:
            pairs.append(
                {
                    "query_decl_idx": q_idx,
                    "target_lemma_indices": target_indices,
                    "query_name": q.full_name,
                    "target_names": [decls[i].full_name for i in target_indices],
                }
            )

    return pairs
