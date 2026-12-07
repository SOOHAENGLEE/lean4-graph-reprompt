"""Comparison baselines for v32 text-level proof-context folding evaluation.

Why each baseline exists in the 5-way evaluation:
  - `FullContextBaseline` (`Full_History`): Unmodified upper-bound reference that
    exposes the 8 GiB CUDA OOM cliff on long proofs (`L > 3,200` tokens).
  - `StripCommentsBaseline` (`Strip_Comments`): Tests whether simply removing
    human-readable comments frees enough VRAM without structural folding (it still
    OOMs on `L > 3,200` and drops helpful hints on short `L <= 3,200` proofs).
  - `SlidingWindowRecentBaseline` (`Sliding_Window_Recent`): Budget-matched
    (`<= 3,200` tok) recency-only truncation baseline; isolates whether Lean 4
    InfoTree dependency awareness outperforms keeping only imports + recent tail.
  - `SyntacticG1G2FixedBaseline` (`Syntactic_G1G2_Fixed`): Regex/indentation
    `have ... := by sorry` stubber operating WITHOUT Lean `Meta.isProp`, MVar,
    or `C5` guards; isolates both type-checking fragility and `sorry` contagion.
  - `ErrorOnlyPruningBaseline` / `SublemmaIsolationBaseline` /
    `DSPHaveSorryExtractionBaseline`: Auxiliary repair/isolation baselines used in
    unit tests and diagnostic comparisons.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .prop_dag_folder import FoldPatch, _normalize_decl_name, strip_lean_comments_lexer


_HEADER_SPLIT_RE = re.compile(r":=\s*by\b")
_TOP_DECL_RE = re.compile(
    r"^(?:private\s+|protected\s+|noncomputable\s+|@\[[^\]]+\]\s*)*(?:theorem|lemma|example|def)\b"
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
_SYN_HAVE_RE = re.compile(r"^(\s*)(have|haveI)\b(.*)$")
_SYN_NAME_RE = re.compile(r"^\s*(?:have|haveI)\s+([A-Za-z_][A-Za-z0-9_']*)\b")


class FullContextBaseline:
    """Upper-bound context reference: keeps the entire prompt / proof prefix unfolded.

    Why included: Establishes uncompacted prover accuracy on short/medium prompts
    and directly reveals where 8 GiB VRAM fails with CUDA OOM on long contexts.
    """

    name = "Full_Context"

    def transform(self, code: str, **kwargs) -> str:
        return code


class StripCommentsBaseline:
    """Lexer-accurate Lean 4 comment stripper (`-- ...` and nested `/- ... -/`).

    Why included: Tests the simplest semantics-preserving text reduction. Uses a
    full Lean lexer (not naive regex) so `--` or `/-` inside string/char literals
    are untouched, while testing whether comment removal alone avoids CUDA OOM.
    """

    name = "Strip_Comments"

    def transform(self, code: str, **kwargs) -> str:
        return strip_lean_comments_lexer(code)


class SlidingWindowRecentBaseline:
    """Recency-only token-budget baseline keeping preamble, theorem header, and tail.

    Why included: Enforces the exact same `<= 3,200`-token budget as Graph RePrompt
    (zero OOMs), isolating the value of preserving dependency-linked earlier
    declarations/signatures vs. dropping middle context by position alone.
    """

    name = "Sliding_Window_Recent"

    def __init__(self, tokenizer=None) -> None:
        self.tokenizer = tokenizer

    def _count_tokens(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return len(text.split())

    @staticmethod
    def _split_final_header(code: str) -> Tuple[str, str]:
        """Split `(header, body)` at the final top-level `theorem`/`lemma`/`example`/`def` `:= by`."""
        lines = code.splitlines(keepends=True)
        last_decl = -1
        for idx, ln in enumerate(lines):
            if len(ln) == len(ln.lstrip()) and _TOP_DECL_RE.match(ln):
                last_decl = idx

        if last_decl >= 0:
            preamble = [
                ln for ln in lines[:last_decl] if ln.lstrip().startswith(_PREAMBLE_PREFIXES)
            ]
            decl_tail = "".join(lines[last_decl:])
            m = _HEADER_SPLIT_RE.search(decl_tail)
            if m is not None:
                end_pos = m.end()
                while end_pos < len(decl_tail) and decl_tail[end_pos] in (" ", "\t"):
                    end_pos += 1
                if end_pos < len(decl_tail) and decl_tail[end_pos] == "\n":
                    end_pos += 1
                prefix = "".join(preamble)
                if prefix and not prefix.endswith("\n\n"):
                    prefix = prefix.rstrip("\n") + "\n\n"
                return prefix + decl_tail[:end_pos], decl_tail[end_pos:]

        # Fallback: last `:= by` match in file, or first 4 lines
        matches = list(_HEADER_SPLIT_RE.finditer(code))
        if matches:
            m = matches[-1]
            end_pos = m.end()
            while end_pos < len(code) and code[end_pos] in (" ", "\t"):
                end_pos += 1
            if end_pos < len(code) and code[end_pos] == "\n":
                end_pos += 1
            return code[:end_pos], code[end_pos:]

        return "".join(lines[:4]), "".join(lines[4:])

    def transform(self, code: str, budget_tokens: int = 2048, **kwargs) -> str:
        # Why passthrough under budget: matches Graph RePrompt's adaptive trigger so
        # short proofs do not pay truncation overhead or lose the `[TRUNCATED_HISTORY]` boundary.
        budget = int(budget_tokens)
        if self._count_tokens(code) <= budget:
            return code

        header, body = self._split_final_header(code)
        marker = "  -- [TRUNCATED_HISTORY]\n"
        if header and not header.endswith("\n"):
            marker = "\n" + marker

        b_lines = body.splitlines(keepends=True)
        if not b_lines:
            return code

        prefix = header + marker
        prefix_toks = self._count_tokens(prefix)
        if prefix_toks > budget and self.tokenizer is not None:
            # Drop non-import preamble lines if large preamble pushed header over budget
            h_lines = header.splitlines(keepends=True)
            trimmed_h = [
                ln
                for ln in h_lines
                if not ln.lstrip().startswith(("open ", "set_option ", "variable ", "attribute ", "universe "))
            ]
            cand_prefix = "".join(trimmed_h) + ("" if not trimmed_h or trimmed_h[-1].endswith("\n") else "\n") + "  -- [TRUNCATED_HISTORY]\n"
            if self._count_tokens(cand_prefix) <= budget:
                prefix = cand_prefix
                prefix_toks = self._count_tokens(prefix)

        line_toks = [max(1, self._count_tokens(ln)) for ln in b_lines]
        tail_start = len(b_lines)
        acc = prefix_toks
        for idx in range(len(b_lines) - 1, -1, -1):
            if acc + line_toks[idx] > budget and tail_start < len(b_lines):
                break
            acc += line_toks[idx]
            tail_start = idx

        # Exact BPE boundary refinement
        while tail_start < len(b_lines):
            cand = prefix + "".join(b_lines[tail_start:])
            if self._count_tokens(cand) <= budget:
                break
            tail_start += 1
        while tail_start > 0:
            cand = prefix + "".join(b_lines[tail_start - 1 :])
            if self._count_tokens(cand) <= budget:
                tail_start -= 1
            else:
                break

        if tail_start == 0:
            cand = prefix + "".join(b_lines)
            if self._count_tokens(cand) <= budget:
                return code

        return prefix + "".join(b_lines[tail_start:])


class SyntacticG1G2FixedBaseline:
    """Repaired syntactic regex/indentation folder (fixes run_v31 L137-140 non-folding bug).

    Deliberately operates WITHOUT Lean InfoTree Meta.isProp / MVar / C5 checks so
    ablation cleanly isolates the contribution of kernel-exact InfoTree verification.
    """

    name = "Syntactic_G1G2_Fixed"

    def transform_with_map(
        self, code: str, mode: str = "g2_fold_closed", **kwargs
    ) -> Tuple[str, Dict[str, FoldPatch]]:
        # Why emit `:= by sorry /- synN -/` without InfoTree checks:
        # Reproduces standard syntactic subgoal-stubbing (`by sorry`) so ablation can
        # directly measure (1) unsafe folding of non-Prop blocks and (2) `sorry`
        # contagion when a prover sees `by sorry` examples inside its prompt context.
        lines = code.splitlines(keepends=True)
        line_byte_starts: List[int] = [0]
        acc_b = 0
        for ln in lines:
            acc_b += len(ln.encode("utf-8"))
            line_byte_starts.append(acc_b)

        out: List[str] = []
        unfold_map: Dict[str, FoldPatch] = {}
        i = 0
        n = len(lines)
        fold_idx = 0
        while i < n:
            ln = lines[i]
            m = _SYN_HAVE_RE.match(ln.rstrip("\r\n"))
            if not m or ":=" not in ln or i >= n - 1:
                out.append(ln)
                i += 1
                continue

            indent = m.group(1)
            kind = m.group(2)
            indent_w = len(indent.expandtabs(2))
            block_end = i + 1
            if ln.rstrip().endswith("by"):
                j = i + 1
                while j < n:
                    nxt = lines[j]
                    if nxt.strip() == "":
                        j += 1
                        continue
                    nxt_w = len((nxt[: len(nxt) - len(nxt.lstrip())]).expandtabs(2))
                    if nxt_w <= indent_w:
                        break
                    j += 1
                block_end = j

            block_txt = "".join(lines[i:block_end])
            if "sorry" in block_txt or block_end >= n:
                out.append(ln)
                i += 1
                continue

            head_part, _ = ln.split(":=", 1)
            uid = f"syn{fold_idx}"
            fold_idx += 1
            newline = "\n" if ln.endswith("\n") else ""
            emitted_line = f"{head_part}:= by sorry /- {uid} -/{newline}"
            out.append(emitted_line)

            orig_tail = block_txt[len(head_part) :]
            emitted_core = f":= by sorry /- {uid} -/"
            if newline and orig_tail.endswith("\n"):
                orig_core = orig_tail[:-1]
                rep_end = line_byte_starts[block_end] - 1
            else:
                orig_core = orig_tail
                rep_end = line_byte_starts[block_end]

            rep_start = line_byte_starts[i] + len(head_part.encode("utf-8"))
            m_name = _SYN_NAME_RE.match(head_part)
            raw_name = m_name.group(1) if m_name else "this"

            unfold_map[uid] = FoldPatch(
                uid=uid,
                kind=kind,
                name=raw_name,
                rep_start=rep_start,
                rep_end=rep_end,
                original_text=orig_core,
                emitted_text=emitted_core,
                is_tier1_compaction=False,
                tier0_text="",
                decl_name=_normalize_decl_name(raw_name),
            )
            i = block_end
        return "".join(out), unfold_map

    def transform(self, code: str, mode: str = "g2_fold_closed", **kwargs) -> str:
        folded, _ = self.transform_with_map(code, mode=mode, **kwargs)
        return folded


class ErrorOnlyPruningBaseline:
    """Prunes all prior failed drafts/errors, keeping only the latest attempt & compiler error."""

    name = "Error_Only_Pruning"

    def build_repair_prompt(
        self,
        prefix_code: str,
        latest_attempt: Optional[str] = None,
        latest_error: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        if not latest_error:
            return prefix_code, None
        ctx = (
            f"-- [LATEST_ERROR]: {latest_error.strip()}\n"
            f"-- Fix the final open goal without changing earlier verified statements.\n"
        )
        return prefix_code, ctx


class SublemmaIsolationBaseline:
    """APOLLO-inspired lightweight single-GPU failing-subgoal isolation + targeted splice."""

    name = "Sublemma_Isolation"

    def isolate(
        self, code: str, error_line: Optional[int] = None
    ) -> Tuple[str, Optional[Tuple[int, int]]]:
        """Extract imports + local failing `have`/`lemma` subproblem around `error_line`."""
        lines = code.splitlines(keepends=True)
        if not lines:
            return code, None
        imports = [
            ln
            for ln in lines[:12]
            if ln.lstrip().startswith(("import ", "open ", "set_option "))
        ]
        target_idx = max(0, min(len(lines) - 1, (error_line - 1) if error_line else len(lines) - 1))

        start_idx = 0
        for idx in range(target_idx, -1, -1):
            st = lines[idx].lstrip()
            if st.startswith(("have ", "have:", "lemma ", "theorem ")):
                start_idx = idx
                break

        base_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
        end_idx = len(lines)
        if lines[start_idx].lstrip().startswith(("have ", "have:")):
            for idx in range(start_idx + 1, len(lines)):
                cur = lines[idx]
                if cur.strip() == "":
                    continue
                cur_indent = len(cur) - len(cur.lstrip())
                if cur_indent <= base_indent:
                    end_idx = idx
                    break

        isolated_body = "".join(lines[start_idx:end_idx])
        prefix = "".join(imports)
        if lines[start_idx].lstrip().startswith(("have ", "have:")):
            thm_hdr: List[str] = []
            for idx in range(0, start_idx):
                st = lines[idx].lstrip()
                if st.startswith(("theorem ", "lemma ")):
                    j = idx
                    while j < start_idx:
                        thm_hdr.append(lines[j])
                        if ":=" in lines[j]:
                            break
                        j += 1
            prompt = prefix + "\n" + "".join(thm_hdr) + "  -- [APOLLO_ISOLATED_SUBGOAL]\n" + isolated_body
        else:
            prompt = prefix + "\n" + isolated_body
        return prompt, (start_idx, end_idx)


ApolloSublemmaIsolationBaseline = SublemmaIsolationBaseline


class DSPHaveSorryExtractionBaseline:
    """Top-down DSP / DeepSeek-Prover-V2 `have ... sorry` skeleton prompt."""

    name = "DSP_HaveSorry_Extraction"

    def transform(self, code: str, **kwargs) -> str:
        return SyntacticG1G2FixedBaseline().transform(code, mode="dsp_skeleton")
