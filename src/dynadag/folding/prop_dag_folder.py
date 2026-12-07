"""Soundness-preserving Prop-vs-Type Proof-DAG text folder over Lean InfoTrees.

Core design rationale (Curry-Howard proof irrelevance in Lean 4):
  1. Why fold `Prop` bodies while protecting `Type`/`def`/`let`:
     Once the Lean kernel elaborates a `Prop` subproof (`have h : P := by ...`),
     downstream tactics depend only on its proposition type `P`, never on the
     proof term inside. By contrast, `Type`-valued bindings (`let`/`def`) carry
     computational values whose unfolding/reduction is required for definitional
     equality (`rfl`, `simp`, `decide`). Folding a `Type` body breaks type-checking,
     so `SoundPropDAGFolder` enforces five InfoTree guards (C1 closed, C2
     `Meta.isProp`, C3 zero open-MVar coupling, C4 explicit type, C5 lexical
     containment) to shield all computational definitions unconditionally.
  2. Why comment stubs + Tail Anchoring prevent Stub Refill & `sorry` contagion:
     Replacing bodies with `by sorry` causes autoregressive provers to copy `by
     sorry` into their continuation (`sorry` contagion). Tier 0 therefore emits
     comment stubs (`by /- [VERIFIED_FOLDED:uid] -/`) and keeps `keep_tail_tokens`
     unfolded near the active frontier so the model continues the open goal
     rather than re-proving already-closed subgoals.
  3. Why Tier-1 signature compaction & deterministic splice restoration:
     If Tier-0 folding still exceeds `budget_tokens`, Tier 1 runs a 4-step cascade
     compacting low-relevance non-ancestor hypotheses first. Before final Lean
     verification, `splice_folded_proof` splices every stub back to its exact
     original proof text and flags any missing/tampered stubs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple


StubFormat = Literal["S0", "S1", "S2", "S3", "S0_CLEAN", "S0_BLOCK"]
FoldTier = Literal["tier0", "tier0_plus_tier1"]

_TOP_DECL_RE = re.compile(
    r"^(?:private\s+|protected\s+|noncomputable\s+|@\[[^\]]+\]\s*)*(?:theorem|lemma|example|def)\b"
)
_HEADER_ASSIGN_BY_RE = re.compile(r":=\s*by\b")
_FROM_ASSIGN_RE = re.compile(r"(?:^|[\s:)\]}])from\s*$")
_TRAILING_BY_RE = re.compile(r"(?:^|[\s:)\]}])(by)\s*$")
_MARKER_PRESERVE_RE = re.compile(
    r"--\s*\[(?:compacted|FOLDED):[^\]]+\]"
    r"|--\s*\[VERIFIED_FOLDED:[^\]]+\]"
    r"|/-\s*\[VERIFIED_FOLDED:[^\]]+\]\s*-/"
    r"|/-\s*folded:[^\s-]+\s*-/"
    r"|/-\s*verified\s*-/"
)
_ERR_LOC_RE = re.compile(r"(?:^|\b)L(\d+):(\d+):")
_ERR_IDENT_PATTERNS = (
    re.compile(r"unknown identifier '([^']+)'"),
    re.compile(r"unknown free variable '([^']+)'"),
    re.compile(r"unknown constant '([^']+)'"),
    re.compile(r"unknown identifier (?!')([A-Za-z_][A-Za-z0-9_'.]*)"),
    re.compile(r"unknown free variable (?!')([A-Za-z_][A-Za-z0-9_'.]*)"),
    re.compile(r"unknown constant (?!')([A-Za-z_][A-Za-z0-9_'.]*)"),
)
_PREAMBLE_PREFIXES = (
    "import ",
    "open ",
    "set_option ",
    "universe ",
    "variable ",
    "noncomputable ",
    "attribute ",
)


@dataclass
class FoldPatch:
    """Single reversible span rewrite connecting an emitted stub to its original Lean text."""
    uid: str
    kind: str
    name: str
    rep_start: int
    rep_end: int
    original_text: str
    emitted_text: str
    is_tier1_compaction: bool = False
    tier0_text: str = ""
    decl_name: str = ""


@dataclass
class FoldResult:
    """Output bundle from `SoundPropDAGFolder.fold`, including telemetry and `unfold_map`."""
    folded_code: str
    unfold_map: Dict[str, FoldPatch]
    folded_node_ids: List[str]
    compacted_sig_ids: List[str]
    kept_node_ids: List[str]
    protected_type_ids: List[str]
    protected_mvar_ids: List[str]
    protected_leak_ids: List[str]
    raw_bytes: int
    folded_bytes: int
    raw_tokens: int
    folded_tokens: int
    rho_bytes: float
    rho_tokens: float
    stub_format: StubFormat
    tier: FoldTier
    s2_fallbacks: int = 0
    open_goal_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _normalize_decl_name(name: Any) -> str:
    raw = str(name or "").strip()
    if raw in ("", "this", "_", "[anonymous]"):
        return ""
    return raw


def _format_stub(uid: str, stub_format: StubFormat) -> Tuple[str, bool]:
    """Return `(stub_text, used_s2_fallback)` for verified Prop body replacement."""
    if stub_format == "S0_BLOCK":
        return f"by /- [VERIFIED_FOLDED:{uid}] -/", False
    if stub_format == "S0":
        return f"by -- [VERIFIED_FOLDED:{uid}]", False
    if stub_format == "S0_CLEAN":
        return "by /- verified -/", False
    if stub_format == "S1":
        return f"by sorry /- folded:{uid} -/", False
    if stub_format == "S3":
        return f"by sorry -- [FOLDED:{uid}]", False
    # S2: Only standalone closed helper lemmas without local FVars can hoist safely.
    # For intra-proof local `have` blocks, safely fall back to S0.
    return f"by -- [VERIFIED_FOLDED:{uid}]", True


def _resolve_non_overlapping_outer(nodes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select outermost non-overlapping foldable nodes ordered cleanly."""
    ordered = sorted(
        nodes,
        key=lambda n: (int(n["span_start"]), -(int(n["span_end"]) - int(n["span_start"]))),
    )
    selected: List[Dict[str, Any]] = []
    last_end = -1
    for node in ordered:
        s = int(node["span_start"])
        e = int(node["span_end"])
        if s >= last_end:
            selected.append(node)
            last_end = e
    return selected


def _clean_pp_type(node: Dict[str, Any]) -> str:
    pp = (node.get("explicit_type_pp") or "").strip()
    if pp and "_uniq." not in pp and "_fvar." not in pp:
        return pp
    exp_pp = (node.get("explicit_type_explicit_pp") or "").strip()
    return exp_pp or pp


def _is_char_literal_at(code: str, idx: int) -> int:
    """If `code[idx]` starts a Lean char literal, return end index (exclusive), else -1."""
    n = len(code)
    if idx >= n or code[idx] != "'":
        return -1
    if idx > 0:
        prev = code[idx - 1]
        if prev.isalnum() or prev in "_'.":
            return -1
    if idx + 2 < n and code[idx + 1] not in ("'", "\\", "\n", "\r") and code[idx + 2] == "'":
        return idx + 3
    if idx + 3 < n and code[idx + 1] == "\\" and code[idx + 2] not in ("\n", "\r"):
        j = idx + 3
        limit = min(n, idx + 12)
        while j < limit and code[j] not in ("\n", "\r"):
            if code[j] == "'":
                return j + 1
            j += 1
    return -1


def strip_lean_comments_lexer(code: str) -> str:
    """Lexer-accurate Lean 4 comment stripper handling strings, chars, `--`, and nested `/- ... -/`."""
    out: List[str] = []
    i = 0
    n = len(code)
    stripped_any = False

    while i < n:
        ch = code[i]
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(code[start:i])
            continue

        if ch == "'":
            char_end = _is_char_literal_at(code, i)
            if char_end > 0:
                out.append(code[i:char_end])
                i = char_end
                continue
            out.append(ch)
            i += 1
            continue

        if ch == "-" and i + 1 < n and code[i + 1] == "-":
            stripped_any = True
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and code[i + 1] == "-":
            stripped_any = True
            depth = 1
            i += 2
            while i < n and depth > 0:
                if code[i] == "/" and i + 1 < n and code[i + 1] == "-":
                    depth += 1
                    i += 2
                elif code[i] == "-" and i + 1 < n and code[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            # Preserve token separation if comment sat between non-whitespace on same line
            prev_ch = out[-1][-1] if out and out[-1] else ""
            next_ch = code[i] if i < n else ""
            if prev_ch and prev_ch not in " \t\r\n([{" and next_ch and next_ch not in " \t\r\n)]},.;:":
                out.append(" ")
            continue

        out.append(ch)
        i += 1

    if not stripped_any:
        return code

    cleaned_lines: List[str] = []
    for ln in "".join(out).splitlines(keepends=True):
        if ln.endswith("\n"):
            body = ln[:-1].rstrip(" \t")
            cleaned_lines.append(body + "\n")
        else:
            cleaned_lines.append(ln.rstrip(" \t"))
    res = "".join(cleaned_lines)
    res = re.sub(r"\n{3,}", "\n\n", res)
    return res


def _strip_non_marker_comments(
    code: str,
    strip_comments_fn: Optional[Callable[[str], str]] = None,
) -> str:
    """Strip Lean comments while strictly preserving fold/compaction marker comments."""
    placeholders: List[Tuple[str, str]] = []

    def _stash(match: re.Match[str]) -> str:
        token = f"__DYNADAG_KEEP_MARKER_{len(placeholders)}__"
        placeholders.append((token, match.group(0)))
        return token

    stashed = _MARKER_PRESERVE_RE.sub(_stash, code)
    stripper = strip_comments_fn or strip_lean_comments_lexer
    stripped = stripper(stashed)
    for token, original in placeholders:
        stripped = stripped.replace(token, original)
    return stripped


def _resolve_tier0_span(
    node: Dict[str, Any],
    raw_utf8: bytes,
    stub_format: StubFormat,
) -> Optional[Tuple[int, int, str, str, bool]]:
    """Compute `(rep_start, rep_end, orig_text, emitted_text, s2_fb)` or `None` if skipped."""
    uid = str(node["uid"])
    kind = str(node.get("kind", "have"))
    s = int(node["span_start"])
    bs = int(node["body_start"])
    be = int(node["body_end"])

    if not (0 <= s <= bs < be <= len(raw_utf8)):
        return None

    header_str = raw_utf8[s:bs].decode("utf-8", errors="strict")
    # Term-mode `have h : P from ...`: cannot safely emit `from by ...`
    if _FROM_ASSIGN_RE.search(header_str):
        return None

    # `suffices h : P by ...` or `have h : P by ...` where InfoTree placed body_start after `by`
    m_by = _TRAILING_BY_RE.search(header_str)
    if m_by:
        rep_start = s + len(header_str[: m_by.start(1)].encode("utf-8"))
    else:
        rep_start = bs
    rep_end = be

    has_explicit = bool(node.get("has_explicit_type", True))
    if not has_explicit and kind not in ("suffices", "helper_lemma"):
        return None

    stub_txt, fb = _format_stub(uid, stub_format)
    s2_fb = False
    if fb and kind != "helper_lemma":
        s2_fb = True
    elif stub_format == "S2" and kind == "helper_lemma" and not node.get("has_binders_before_assign", False):
        ty_pp = _clean_pp_type(node)
        if ty_pp and not node.get("dep_fvars"):
            emitted = f"by exact (by sorry : {ty_pp}) /- folded:{uid} -/"
            orig = raw_utf8[rep_start:rep_end].decode("utf-8")
            return rep_start, rep_end, orig, emitted, False
        s2_fb = True

    orig = raw_utf8[rep_start:rep_end].decode("utf-8")
    return rep_start, rep_end, orig, stub_txt, s2_fb


class SoundPropDAGFolder:
    """Implements F(P, G_InfoTree, B): Tier 0 lossless Prop folding + Tier 1 signature selection."""

    def __init__(
        self,
        token_counter: Optional[Callable[[str], int]] = None,
        lambda_decay: float = 0.35,
    ) -> None:
        self.token_counter = token_counter or (lambda s: len(s.split()))
        self.lambda_decay = float(lambda_decay)

    def fold(
        self,
        code: str,
        dag_json: Dict[str, Any],
        budget_tokens: Optional[int] = None,
        stub_format: StubFormat = "S0",
        tier: FoldTier = "tier0",
        min_body_tokens: int = 0,
        keep_tail_tokens: int = 0,
        protected_uids: Optional[Set[str]] = None,
        strip_comments_fn: Optional[Callable[[str], str]] = None,
    ) -> FoldResult:
        """Apply Tier-0 Prop folding and (if over budget) Tier-1 compaction cascade."""
        raw_utf8 = code.encode("utf-8")
        nodes: List[Dict[str, Any]] = list(dag_json.get("nodes", []))
        open_goals: List[Dict[str, Any]] = list(dag_json.get("open_goals", []))
        protected_set: Set[str] = set(protected_uids or ())

        # Why Tail Anchoring: keeping the last `keep_tail_tokens` near the active
        # goal frontier unfolded preserves immediate local tactic context and stops
        # the model from regenerating folded stubs ("stub refill").
        anchor_byte = len(raw_utf8)
        if keep_tail_tokens > 0:
            lines_no_sorry = code.splitlines(keepends=True)
            while lines_no_sorry and lines_no_sorry[-1].strip() in ("", "sorry"):
                lines_no_sorry.pop()
            acc_tok = 0
            anchor_line = len(lines_no_sorry)
            for idx in range(len(lines_no_sorry) - 1, -1, -1):
                acc_tok += self.token_counter(lines_no_sorry[idx])
                anchor_line = idx
                if acc_tok >= keep_tail_tokens:
                    break
            anchor_byte = len("".join(lines_no_sorry[:anchor_line]).encode("utf-8"))

        # Why track protected IDs explicitly: any node that is not `Prop` (C2),
        # shares open metavariables with active goals (C3), or leaks free variables
        # outside its span (C5) is disqualified by the Lean worker and logged here
        # so type/computational definitions are never corrupted.
        protected_type_ids = [n["uid"] for n in nodes if not n.get("is_prop", False)]
        protected_mvar_ids = [n["uid"] for n in nodes if n.get("coupled_open_mvars")]
        protected_leak_ids = [n["uid"] for n in nodes if n.get("leaks_fvars", False)]

        foldable_candidates = [
            n
            for n in nodes
            if n.get("foldable", False)
            and 0 <= int(n.get("body_start", 0)) < int(n.get("body_end", 0)) <= len(raw_utf8)
        ]
        selected_tier0 = _resolve_non_overlapping_outer(foldable_candidates)
        selected_ids = {n["uid"] for n in selected_tier0}
        kept_node_ids = [n["uid"] for n in nodes if n["uid"] not in selected_ids]

        patches: List[FoldPatch] = []
        s2_fallbacks = 0
        skipped_min_body_uids: Set[str] = set()
        for node in selected_tier0:
            uid = str(node["uid"])
            kind = str(node.get("kind", "have"))
            name = str(node.get("name", "this"))
            dname = _normalize_decl_name(name)
            s = int(node["span_start"])
            e = int(node["span_end"])
            be = int(node["body_end"])

            if keep_tail_tokens > 0 and be > anchor_byte:
                kept_node_ids.append(uid)
                continue

            resolved = _resolve_tier0_span(node, raw_utf8, stub_format)
            if resolved is None:
                kept_node_ids.append(uid)
                continue

            rep_start, rep_end, orig, emitted, fb = resolved
            if fb:
                s2_fallbacks += 1

            if min_body_tokens > 0 and self.token_counter(orig) < min_body_tokens:
                kept_node_ids.append(uid)
                skipped_min_body_uids.add(uid)
                continue

            tier0_txt = (
                raw_utf8[s:rep_start].decode("utf-8")
                + emitted
                + raw_utf8[rep_end:e].decode("utf-8")
            )
            patches.append(
                FoldPatch(
                    uid=uid,
                    kind=kind,
                    name=name,
                    rep_start=rep_start,
                    rep_end=rep_end,
                    original_text=orig,
                    emitted_text=emitted,
                    is_tier1_compaction=False,
                    tier0_text=tier0_txt,
                    decl_name=dname,
                )
            )

        tier0_code = self._apply_patches(raw_utf8, patches)
        raw_toks = self.token_counter(code)
        tier0_toks = self.token_counter(tier0_code)

        compacted_sig_ids: List[str] = []
        final_patches = list(patches)
        final_code = tier0_code
        metadata: Dict[str, Any] = {}

        # Tier 1 4-Step Compaction Cascade
        # Why ordered as 4 escalating steps:
        #   Step 1 compacts non-ancestor, lowest-scored `have` hypotheses first;
        #   Step 2 relaxes `min_body_tokens` and folds `suffices`/`helper_lemma`;
        #   Step 3 strips non-marker comments;
        #   Step 4 falls back to `_hard_cap_tail` only as a strict budget safety net.
        if (
            tier == "tier0_plus_tier1"
            and budget_tokens is not None
            and tier0_toks > int(budget_tokens)
        ):
            budget = int(budget_tokens)
            ancestors = self._find_open_ancestors(nodes, open_goals)
            scores = self._score_nodes(nodes, open_goals, ancestors)
            patch_by_uid: Dict[str, FoldPatch] = {p.uid: p for p in final_patches}
            node_by_uid: Dict[str, Dict[str, Any]] = {str(n["uid"]): n for n in selected_tier0}

            def _make_compacted_patch(uid: str) -> Optional[FoldPatch]:
                n = node_by_uid.get(uid)
                if n is None:
                    return None
                s = int(n["span_start"])
                e = int(n["span_end"])
                existing = patch_by_uid.get(uid)
                if existing is not None and existing.tier0_text:
                    t0_txt = existing.tier0_text
                else:
                    res_t0 = _resolve_tier0_span(n, raw_utf8, stub_format)
                    if res_t0 is None:
                        return None
                    rs, re_, _, emit_t0, _ = res_t0
                    t0_txt = (
                        raw_utf8[s:rs].decode("utf-8")
                        + emit_t0
                        + raw_utf8[re_:e].decode("utf-8")
                    )
                orig_full = raw_utf8[s:e].decode("utf-8")
                raw_name = str(n.get("name", "this"))
                return FoldPatch(
                    uid=uid,
                    kind=str(n.get("kind", "have")),
                    name=raw_name,
                    rep_start=s,
                    rep_end=e,
                    original_text=orig_full,
                    emitted_text=f"-- [compacted:{uid}]",
                    is_tier1_compaction=True,
                    tier0_text=t0_txt,
                    decl_name=_normalize_decl_name(raw_name),
                )

            def _apply_compact_uids(candidate_uids: Sequence[str]) -> bool:
                nonlocal final_code, final_patches
                for uid in candidate_uids:
                    cp = _make_compacted_patch(uid)
                    if cp is None:
                        continue
                    patch_by_uid[uid] = cp
                    if uid not in compacted_sig_ids:
                        compacted_sig_ids.append(uid)
                    if uid in kept_node_ids:
                        kept_node_ids.remove(uid)
                    cand_patches = list(patch_by_uid.values())
                    final_code = self._apply_patches(raw_utf8, cand_patches)
                    final_patches = cand_patches
                    if self.token_counter(final_code) <= budget:
                        return True
                return self.token_counter(final_code) <= budget

            # Step 1: Compact Tier-0-folded non-ancestor, non-protected `have`s (lowest score first)
            step1_uids = [
                uid
                for uid in patch_by_uid
                if uid not in ancestors
                and uid not in protected_set
                and node_by_uid[uid].get("kind") == "have"
            ]
            step1_uids.sort(key=lambda uid: scores.get(uid, 0.0))
            done = _apply_compact_uids(step1_uids)

            # Step 2: Relax `min_body_tokens` on non-tail-anchored `have`s, then non-ancestor `suffices`/`helper_lemma`
            if not done:
                step2_haves = [
                    uid
                    for uid in skipped_min_body_uids
                    if uid not in patch_by_uid
                    and uid not in ancestors
                    and uid not in protected_set
                    and node_by_uid[uid].get("kind") == "have"
                    and not (keep_tail_tokens > 0 and int(node_by_uid[uid]["body_end"]) > anchor_byte)
                ]
                step2_haves.sort(key=lambda uid: scores.get(uid, 0.0))
                done = _apply_compact_uids(step2_haves)

            if not done:
                step2_other = [
                    uid
                    for uid, n in node_by_uid.items()
                    if uid not in ancestors
                    and uid not in protected_set
                    and uid not in compacted_sig_ids
                    and n.get("kind") in ("suffices", "helper_lemma")
                    and bool(n.get("is_prop", False))
                    and bool(n.get("foldable", False))
                    and (
                        uid in patch_by_uid
                        or not (keep_tail_tokens > 0 and int(n["body_end"]) > anchor_byte)
                    )
                ]
                step2_other.sort(key=lambda uid: scores.get(uid, 0.0))
                done = _apply_compact_uids(step2_other)

            # Step 3: Strip non-marker comments while preserving `-- [compacted:*]` & `/- [VERIFIED_FOLDED:*] -/`
            if not done:
                stripped_code = _strip_non_marker_comments(
                    final_code, strip_comments_fn=strip_comments_fn
                )
                if stripped_code != final_code:
                    final_code = stripped_code
                    metadata["comments_stripped"] = True
                done = self.token_counter(final_code) <= budget

            # Step 4: Deterministic tail-preserving hard cap strictly <= budget_tokens
            if not done:
                final_code, remaining_patches, truncated_uids = self._hard_cap_tail(
                    final_code,
                    final_patches,
                    budget=budget,
                    protected_uids=protected_set,
                )
                final_patches = remaining_patches
                compacted_sig_ids = [
                    uid for uid in compacted_sig_ids if any(p.uid == uid for p in final_patches)
                ]
                metadata["tail_hard_capped"] = True
                metadata["truncated_uids"] = truncated_uids

        final_toks = self.token_counter(final_code)
        final_bytes = len(final_code.encode("utf-8"))
        unfold_map = {p.uid: p for p in final_patches}
        folded_node_ids = [p.uid for p in final_patches]

        return FoldResult(
            folded_code=final_code,
            unfold_map=unfold_map,
            folded_node_ids=folded_node_ids,
            compacted_sig_ids=compacted_sig_ids,
            kept_node_ids=kept_node_ids,
            protected_type_ids=protected_type_ids,
            protected_mvar_ids=protected_mvar_ids,
            protected_leak_ids=protected_leak_ids,
            raw_bytes=len(raw_utf8),
            folded_bytes=final_bytes,
            raw_tokens=raw_toks,
            folded_tokens=final_toks,
            rho_bytes=final_bytes / max(1, len(raw_utf8)),
            rho_tokens=final_toks / max(1, raw_toks),
            stub_format=stub_format,
            tier=tier,
            s2_fallbacks=s2_fallbacks,
            open_goal_count=len(open_goals),
            metadata=metadata,
        )

    def _hard_cap_tail(
        self,
        code: str,
        patches: Sequence[FoldPatch],
        budget: int,
        protected_uids: Set[str],
    ) -> Tuple[str, List[FoldPatch], List[str]]:
        """Step 4 fallback: keep preamble + final decl header + `-- [TRUNCATED_HISTORY]` + trailing lines <= budget."""
        lines = code.splitlines(keepends=True)
        last_decl = -1
        for idx, ln in enumerate(lines):
            if len(ln) == len(ln.lstrip()) and _TOP_DECL_RE.match(ln):
                last_decl = idx

        if last_decl >= 0:
            preamble_lines = [
                ln for ln in lines[:last_decl] if ln.lstrip().startswith(_PREAMBLE_PREFIXES)
            ]
            decl_tail = "".join(lines[last_decl:])
            m = _HEADER_ASSIGN_BY_RE.search(decl_tail)
            if m is None:
                m = re.search(r":=", decl_tail)
            if m is not None:
                end_pos = m.end()
                if end_pos < len(decl_tail) and decl_tail[end_pos : end_pos + 1] in (" ", "\t"):
                    while end_pos < len(decl_tail) and decl_tail[end_pos] in (" ", "\t"):
                        end_pos += 1
                if end_pos < len(decl_tail) and decl_tail[end_pos] == "\n":
                    end_pos += 1
                header_str = "".join(preamble_lines)
                if header_str and not header_str.endswith("\n\n"):
                    header_str = header_str.rstrip("\n") + "\n\n"
                decl_head = decl_tail[:end_pos]
                if not decl_head.endswith("\n"):
                    decl_head += "\n"
                header_str += decl_head
                body_str = decl_tail[end_pos:]
            else:
                header_str = "".join(preamble_lines) + "".join(lines[last_decl : last_decl + 1])
                if not header_str.endswith("\n"):
                    header_str += "\n"
                body_str = "".join(lines[last_decl + 1 :])
        else:
            header_str = "".join(lines[: min(4, len(lines))])
            if header_str and not header_str.endswith("\n"):
                header_str += "\n"
            body_str = "".join(lines[min(4, len(lines)) :])

        marker = "  -- [TRUNCATED_HISTORY]\n"
        body_lines = body_str.splitlines(keepends=True)

        # Greedily keep trailing lines within budget
        prefix_str = header_str + marker
        prefix_toks = self.token_counter(prefix_str)
        line_tok_ests = [max(1, self.token_counter(ln)) for ln in body_lines]

        tail_start = len(body_lines)
        acc = prefix_toks
        for idx in range(len(body_lines) - 1, -1, -1):
            if acc + line_tok_ests[idx] > budget and tail_start < len(body_lines):
                break
            acc += line_tok_ests[idx]
            tail_start = idx

        # Refine boundary against exact token_counter
        while tail_start < len(body_lines):
            cand = prefix_str + "".join(body_lines[tail_start:])
            if self.token_counter(cand) <= budget:
                break
            tail_start += 1
        while tail_start > 0:
            cand = prefix_str + "".join(body_lines[tail_start - 1 :])
            if self.token_counter(cand) <= budget:
                tail_start -= 1
            else:
                break

        # Prioritize protected_uids lines from truncated middle if budget allows
        protected_lines: List[str] = []
        if protected_uids and tail_start > 0:
            patch_by_uid = {p.uid: p for p in patches}
            prot_needles: List[str] = []
            for puid in protected_uids:
                p = patch_by_uid.get(puid)
                if p is not None:
                    if p.emitted_text:
                        prot_needles.append(p.emitted_text)
                    if p.decl_name:
                        prot_needles.append(p.decl_name)
            if prot_needles:
                for ln in body_lines[:tail_start]:
                    if any(nd in ln for nd in prot_needles):
                        test_cand = (
                            prefix_str
                            + "".join(protected_lines)
                            + ln
                            + "".join(body_lines[tail_start:])
                        )
                        if self.token_counter(test_cand) <= budget:
                            protected_lines.append(ln)

        capped = prefix_str + "".join(protected_lines) + "".join(body_lines[tail_start:])

        # Absolute hard cap guarantee even if header_str + marker itself exceeded tiny budget
        if self.token_counter(capped) > budget:
            if last_decl >= 0:
                import_only = [ln for ln in lines[:last_decl] if ln.lstrip().startswith("import ")]
                alt_header = "".join(import_only) + "".join(lines[last_decl : last_decl + 1])
                if not alt_header.endswith("\n"):
                    alt_header += "\n"
                alt_cand = alt_header + marker + "".join(body_lines[tail_start:])
                if self.token_counter(alt_cand) <= budget:
                    capped = alt_cand
            while self.token_counter(capped) > budget:
                cur_lines = capped.splitlines(keepends=True)
                if len(cur_lines) <= 1:
                    words = capped.split()
                    if len(words) > 1:
                        lo, hi = 1, len(words)
                        best = words[-1]
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            trial = " ".join(words[-mid:])
                            if self.token_counter(trial) <= budget:
                                best = trial
                                lo = mid + 1
                            else:
                                hi = mid - 1
                        capped = best
                    elif len(capped) > 1:
                        capped = capped[max(1, len(capped) // 2) :]
                    break
                # Drop lines just after marker (or from start if no marker lines left)
                drop_idx = 0
                for k_i, k_ln in enumerate(cur_lines):
                    if "[TRUNCATED_HISTORY]" in k_ln and k_i + 1 < len(cur_lines) - 1:
                        drop_idx = k_i + 1
                        break
                cur_lines.pop(drop_idx)
                capped = "".join(cur_lines)

        remaining: List[FoldPatch] = []
        truncated: List[str] = []
        for p in patches:
            if p.emitted_text in capped:
                remaining.append(p)
            else:
                truncated.append(p.uid)
        return capped, remaining, truncated

    @staticmethod
    def _apply_patches(raw_utf8: bytes, patches: Sequence[FoldPatch]) -> str:
        """Apply UTF-8 byte patches in reverse offset order so earlier indices stay valid."""
        buf = bytearray(raw_utf8)
        for p in sorted(patches, key=lambda x: x.rep_start, reverse=True):
            buf[p.rep_start : p.rep_end] = p.emitted_text.encode("utf-8")
        return bytes(buf).decode("utf-8")

    @staticmethod
    def _find_open_ancestors(
        nodes: Sequence[Dict[str, Any]], open_goals: Sequence[Dict[str, Any]]
    ) -> Set[str]:
        """BFS backward from active `open_goals` over `fvars`/`consts` to protect goal ancestors."""
        fvar_to_uid: Dict[str, str] = {}
        const_to_uid: Dict[str, str] = {}
        uid_to_node: Dict[str, Dict[str, Any]] = {}
        for n in nodes:
            uid = str(n["uid"])
            uid_to_node[uid] = n
            if n.get("fvar_id"):
                fvar_to_uid[str(n["fvar_id"])] = uid
            if n.get("kind") == "helper_lemma" and n.get("name"):
                const_to_uid[str(n["name"])] = uid

        ancestors: Set[str] = set()
        queue: List[str] = []
        for g in open_goals:
            for fv in g.get("fvars", []):
                if fv in fvar_to_uid and fvar_to_uid[fv] not in ancestors:
                    ancestors.add(fvar_to_uid[fv])
                    queue.append(fvar_to_uid[fv])
            for c in g.get("consts", []):
                if c in const_to_uid and const_to_uid[c] not in ancestors:
                    ancestors.add(const_to_uid[c])
                    queue.append(const_to_uid[c])

        while queue:
            cur = queue.pop(0)
            n = uid_to_node.get(cur)
            if not n:
                continue
            for fv in n.get("dep_fvars", []):
                u = fvar_to_uid.get(fv)
                if u and u not in ancestors:
                    ancestors.add(u)
                    queue.append(u)
            for c in n.get("used_consts", []):
                u = const_to_uid.get(c)
                if u and u not in ancestors:
                    ancestors.add(u)
                    queue.append(u)
        return ancestors

    def _score_nodes(
        self,
        nodes: Sequence[Dict[str, Any]],
        open_goals: Sequence[Dict[str, Any]],
        ancestors: Set[str],
    ) -> Dict[str, float]:
        """Score nodes by open-goal symbol overlap, direct FVar hit, and recency decay."""
        open_consts: Set[str] = set()
        open_fvars: Set[str] = set()
        for g in open_goals:
            open_consts.update(g.get("consts", []))
            open_fvars.update(g.get("fvars", []))

        scores: Dict[str, float] = {}
        for idx, n in enumerate(nodes):
            uid = str(n["uid"])
            consts = set(n.get("used_consts", []))
            c_overlap = len(consts & open_consts) / (len(consts) + 1.0)
            fv_hit = 1.0 if (n.get("fvar_id") in open_fvars) else 0.0
            dist = 0.0 if uid in ancestors else float(max(1, len(nodes) - idx))
            rec = math.exp(-self.lambda_decay * dist)
            scores[uid] = 0.45 * c_overlap + 0.35 * fv_hit + 0.20 * rec
        return scores

    @staticmethod
    def splice_folded_proof(
        completed_folded_code: str,
        unfold_map: Dict[str, FoldPatch],
        skip_tier1_compacted: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        """Deterministically splice original bodies back; detect any tampered/refilled stubs.

        Why splice before Lean verification:
          The prover sees folded stubs during generation, so the kernel must always
          check the *restored* original proof prefix concatenated with the model's
          continuation. If the model overwrote or altered a stub tag (`stub_refill`),
          restoration fails cleanly instead of silently accepting an unsound gap.
        """
        out = completed_folded_code
        missing_uids: List[str] = []
        restored_uids: List[str] = []
        skipped_tier1_uids: List[str] = []
        # Restore in original uid list order; distinct stub identifiers guarantee unique matches
        for uid, patch in unfold_map.items():
            if skip_tier1_compacted and patch.is_tier1_compaction:
                skipped_tier1_uids.append(uid)
                continue
            if patch.emitted_text in out:
                out = out.replace(patch.emitted_text, patch.original_text, 1)
                restored_uids.append(uid)
            else:
                tag_pat = re.compile(
                    rf"(?:by\s+sorry\s+|by\s+--\s*)?(?:/-\s*folded:{re.escape(uid)}\s*-/|\[VERIFIED_FOLDED:{re.escape(uid)}\]|--\s*\[(?:FOLDED|compacted):{re.escape(uid)}\])"
                )
                m = tag_pat.search(out)
                if m:
                    missing_uids.append(uid)
                else:
                    missing_uids.append(uid)
        info = {
            "all_restored": len(missing_uids) == 0,
            "restored_count": len(restored_uids),
            "missing_uids": missing_uids,
            "skipped_tier1_uids": skipped_tier1_uids,
            "stub_refill_detected": len(missing_uids) > 0,
        }
        return out, info

    @staticmethod
    def uncompact_by_errors(
        code_with_stubs: str,
        unfold_map: Dict[str, FoldPatch],
        errors: Sequence[str],
    ) -> Tuple[str, List[str]]:
        """Error-driven Un-Compaction: restore ONLY Tier-1 `-- [compacted:uid]` signatures on unknown-identifier errors.

        NEVER unfolds Tier-0 `Prop` proof bodies (`by /- [VERIFIED_FOLDED:uid] -/`) on `type mismatch` or any error.

        Why keep Tier-0 `Prop` bodies folded:
          If Lean reports an unknown identifier, only the hypothesis signature was
          missing from context; restoring `tier0_text` re-exposes the type without
          re-inflating the prompt with unnecessary proof-body tokens.
        """
        if not errors or not unfold_map:
            return code_with_stubs, []

        # Precompute line-to-UTF-8-byte-offset table for proximity disambiguation
        lines = code_with_stubs.splitlines(keepends=True)
        line_byte_starts: List[int] = [0]
        acc_b = 0
        for ln in lines:
            acc_b += len(ln.encode("utf-8"))
            line_byte_starts.append(acc_b)

        def _loc_to_byte(line_no: int, col_no: int) -> int:
            idx = max(0, min(len(lines) - 1, line_no - 1)) if lines else 0
            if not lines:
                return 0
            ln_txt = lines[idx]
            col_clamped = max(0, min(len(ln_txt), col_no))
            return line_byte_starts[idx] + len(ln_txt[:col_clamped].encode("utf-8"))

        def _patch_byte_in_stubs(patch: FoldPatch) -> Optional[int]:
            pos = code_with_stubs.find(patch.emitted_text)
            if pos < 0:
                return None
            return len(code_with_stubs[:pos].encode("utf-8"))

        compacted_patches = [
            p
            for p in unfold_map.values()
            if p.is_tier1_compaction and p.emitted_text in code_with_stubs
        ]
        if not compacted_patches:
            return code_with_stubs, []

        selected_uids: List[str] = []
        selected_set: Set[str] = set()

        for err_msg in errors:
            if not err_msg:
                continue
            err_byte: Optional[int] = None
            m_loc = _ERR_LOC_RE.search(err_msg)
            if m_loc:
                err_byte = _loc_to_byte(int(m_loc.group(1)), int(m_loc.group(2)))

            idents: List[str] = []
            for pat in _ERR_IDENT_PATTERNS:
                for m in pat.finditer(err_msg):
                    ident = m.group(1).strip().rstrip(".")
                    if ident and ident not in ("this", "_") and ident not in idents:
                        idents.append(ident)

            for ident in idents:
                # Match compacted patches by exact decl_name (or suffix after dot)
                exact_cands = []
                suffix_cands = []
                ident_tail = ident.split(".")[-1]
                for p in compacted_patches:
                    if p.uid in selected_set:
                        continue
                    dname = p.decl_name or _normalize_decl_name(p.name)
                    if not dname:
                        continue
                    if dname == ident:
                        exact_cands.append(p)
                    elif dname.split(".")[-1] == ident_tail:
                        suffix_cands.append(p)
                cands = exact_cands or suffix_cands
                if not cands:
                    continue

                if len(cands) == 1:
                    chosen = cands[0]
                elif err_byte is not None:
                    # Disambiguate shadowed `have` names by closest preceding position in `code_with_stubs`
                    with_pos: List[Tuple[int, FoldPatch]] = []
                    for p in cands:
                        pb = _patch_byte_in_stubs(p)
                        with_pos.append((pb if pb is not None else p.rep_start, p))
                    preceding = [(pb, p) for pb, p in with_pos if pb <= err_byte]
                    if preceding:
                        chosen = max(preceding, key=lambda x: x[0])[1]
                    else:
                        chosen = min(with_pos, key=lambda x: abs(x[0] - err_byte))[1]
                else:
                    chosen = max(cands, key=lambda p: p.rep_start)

                selected_set.add(chosen.uid)
                selected_uids.append(chosen.uid)

        if not selected_uids:
            return code_with_stubs, []

        out = code_with_stubs
        restored_uids: List[str] = []
        for uid in selected_uids:
            patch = unfold_map[uid]
            replacement = patch.tier0_text if patch.tier0_text else patch.original_text
            if patch.emitted_text in out:
                out = out.replace(patch.emitted_text, replacement, 1)
                patch.emitted_text = replacement
                patch.is_tier1_compaction = False
                restored_uids.append(uid)

        return out, restored_uids
