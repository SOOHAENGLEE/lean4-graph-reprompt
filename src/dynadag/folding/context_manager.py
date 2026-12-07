"""Adaptive 3-Tier InfoTree Graph Context Manager (`AdaptiveGraphContextManager`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from .prop_dag_folder import (
    FoldPatch,
    FoldResult,
    SoundPropDAGFolder,
    StubFormat,
    strip_lean_comments_lexer,
)


FOLDED_STUB_NOTE = (
    "\n\nNote: Earlier verified proof blocks marked `/- [VERIFIED_FOLDED:...] -/` are already checked by Lean 4 "
    "(and `-- [compacted:...]` marks omitted unused hypotheses); write complete real Lean 4 tactics for all "
    "remaining steps and NEVER emit `sorry`, `admit`, `VERIFIED_FOLDED`, or `compacted`."
)


def count_tokens(tokenizer: Any, text: str) -> int:
    """Count BPE tokens consistently with HF tokenizers (or whitespace fallback)."""
    if not text:
        return 0
    if tokenizer is None:
        return len(text.split())
    if hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(text, add_special_tokens=False))
    return int(tokenizer(text))


def format_prefill_prompt(tokenizer: Any, user_msg: str, arm_prefix: str) -> str:
    """Apply chat template (`enable_thinking=False` when supported) + Lean 4 prefill fence."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return templated + "```lean4\n" + arm_prefix
    return user_msg + "\n```lean4\n" + arm_prefix


def extract_partial_prefix(partial_code: str, cut_indent: str = "  ") -> str:
    """Strip the final frontier `sorry` line from `partial_code`, ending cleanly with newline."""
    needle = f"{cut_indent}sorry\n"
    pos = partial_code.rfind(needle)
    if pos >= 0:
        prefix = partial_code[:pos]
    else:
        s_pos = partial_code.rfind("sorry")
        if s_pos >= 0:
            line_start = partial_code.rfind("\n", 0, s_pos)
            prefix = partial_code[: line_start + 1] if line_start >= 0 else ""
        else:
            prefix = partial_code
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    return prefix


def format_full_repair_history_block(history: Sequence[Tuple[str, str]]) -> str:
    """Format full unbounded repair history (used by `Full_History` and `passthrough_full`)."""
    if not history:
        return ""
    parts = [
        f"--- Attempt {r_i} ---\n```lean\n{prev_tail.strip()}\n```\nLean Error:\n{prev_err.strip()}"
        for r_i, (prev_tail, prev_err) in enumerate(history, start=1)
    ]
    return (
        "\n\nPrevious failed proof continuations and Lean 4 compiler diagnostics:\n"
        + "\n".join(parts)
        + "\n\nFix the proof continuation after the already-verified prefix without using `sorry` or `admit`."
    )


def build_repair_history_block(
    history: Sequence[Tuple[str, str]],
    tokenizer: Any,
    max_history_tokens: int,
) -> str:
    """Shared bounded repair-history formatter used identically by `Graph_RePrompt` and `Sliding_Window_Recent`.

    Prioritizes the most recent rounds (`reversed(history)`), fitting as many complete recent
    rounds as possible within `max_history_tokens`. If the single latest round still exceeds
    `max_history_tokens`, truncates its tail/error cleanly to satisfy `<= max_history_tokens`.
    """
    if not history or max_history_tokens <= 0:
        return ""

    header = "\n\nPrevious failed proof continuations and Lean 4 compiler diagnostics:\n"
    footer = "\n\nFix the proof continuation after the already-verified prefix without using `sorry` or `admit`."
    wrapper_toks = count_tokens(tokenizer, header + footer)
    if wrapper_toks >= max_history_tokens:
        return ""

    rounds = [
        (
            r_i,
            f"--- Attempt {r_i} ---\n```lean\n{prev_tail.strip()}\n```\nLean Error:\n{prev_err.strip()}",
            prev_tail.strip(),
            prev_err.strip(),
        )
        for r_i, (prev_tail, prev_err) in enumerate(history, start=1)
    ]

    kept_parts: List[str] = []
    for _, formatted_round, _, _ in reversed(rounds):
        cand_parts = [formatted_round] + kept_parts
        cand_block = header + "\n".join(cand_parts) + footer
        if count_tokens(tokenizer, cand_block) <= max_history_tokens:
            kept_parts = cand_parts
        else:
            break

    if kept_parts:
        return header + "\n".join(kept_parts) + footer

    # Even the single latest round exceeded `max_history_tokens`: shrink tail & error proportionally
    r_i, _, tail_txt, err_txt = rounds[-1]
    avail = max_history_tokens - wrapper_toks - 24
    if avail <= 16:
        return ""

    tail_lines = tail_txt.splitlines()
    err_lines = err_txt.splitlines()
    tail_budget = max(8, avail // 2)
    err_budget = max(8, avail - tail_budget)

    kept_tail_lines: List[str] = []
    for ln in reversed(tail_lines):
        cand = "\n".join([ln] + kept_tail_lines)
        if count_tokens(tokenizer, cand) <= tail_budget:
            kept_tail_lines.insert(0, ln)
        else:
            break
    if not kept_tail_lines and tail_lines:
        kept_tail_lines = [tail_lines[-1][: max(16, tail_budget * 3)]]

    kept_err_lines: List[str] = []
    for ln in err_lines:
        cand = "\n".join(kept_err_lines + [ln])
        if count_tokens(tokenizer, cand) <= err_budget:
            kept_err_lines.append(ln)
        else:
            break
    if not kept_err_lines and err_lines:
        kept_err_lines = [err_lines[0][: max(16, err_budget * 3)]]

    trimmed_round = (
        f"--- Attempt {r_i} ---\n```lean\n"
        + "\n".join(kept_tail_lines)
        + "\n```\nLean Error:\n"
        + "\n".join(kept_err_lines)
    )
    block = header + trimmed_round + footer
    # Final line-trim safety check
    while count_tokens(tokenizer, block) > max_history_tokens and (len(kept_tail_lines) > 1 or len(kept_err_lines) > 1):
        if len(kept_tail_lines) >= len(kept_err_lines) and len(kept_tail_lines) > 1:
            kept_tail_lines.pop(0)
        elif len(kept_err_lines) > 1:
            kept_err_lines.pop()
        else:
            break
        trimmed_round = (
            f"--- Attempt {r_i} ---\n```lean\n"
            + "\n".join(kept_tail_lines)
            + "\n```\nLean Error:\n"
            + "\n".join(kept_err_lines)
        )
        block = header + trimmed_round + footer

    if count_tokens(tokenizer, block) > max_history_tokens:
        return ""
    return block


@dataclass
class ContextBuildResult:
    mode: Literal["passthrough_full", "graph_reprompt"]
    user_msg: str
    arm_prefix: str
    final_prompt: str
    raw_prompt_tokens: int
    final_prompt_tokens: int
    overhead_tokens: int
    code_budget: Optional[int]
    fold_result: Optional[FoldResult]
    unfold_map: Dict[str, FoldPatch] = field(default_factory=dict)
    folded_uids: List[str] = field(default_factory=list)
    compacted_uids: List[str] = field(default_factory=list)
    tail_hard_capped: bool = False
    comments_stripped: bool = False


class AdaptiveGraphContextManager:
    """3-Tier InfoTree Context Controller: Adaptive Trigger + Tier 0 Folding + Tier 1 Compaction."""

    def __init__(
        self,
        trigger_threshold_tokens: int = 3200,
        max_prompt_tokens: int = 3200,
        min_body_tokens: int = 45,
        keep_tail_tokens: int = 250,
        stub_format: StubFormat = "S0_BLOCK",
        max_overhead_tokens: int = 1400,
        lambda_decay: float = 0.35,
    ) -> None:
        self.trigger_threshold_tokens = int(trigger_threshold_tokens)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.min_body_tokens = int(min_body_tokens)
        self.keep_tail_tokens = int(keep_tail_tokens)
        self.stub_format: StubFormat = stub_format
        self.max_overhead_tokens = int(max_overhead_tokens)
        self.lambda_decay = float(lambda_decay)

    def build_prompt_context(
        self,
        partial_code: str,
        dag_json: Dict[str, Any],
        stmt_only: str,
        tokenizer: Any,
        cut_indent: str = "  ",
        history: Optional[Sequence[Tuple[str, str]]] = None,
        uncompacted_uids: Optional[Set[str]] = None,
        partial_prefix: Optional[str] = None,
    ) -> ContextBuildResult:
        raw_prefix = (
            partial_prefix
            if partial_prefix is not None
            else extract_partial_prefix(partial_code, cut_indent=cut_indent)
        )
        base_user_msg = (
            "Complete the following Lean 4 code:\n\n"
            f"```lean4\n{stmt_only.rstrip()}\n```"
        )
        full_history_block = format_full_repair_history_block(history or ())
        full_user_msg = base_user_msg + full_history_block
        full_prompt = format_prefill_prompt(tokenizer, full_user_msg, raw_prefix)
        raw_prompt_tokens = count_tokens(tokenizer, full_prompt)

        # Tier 0 Trigger: Lossless bit-identical passthrough when total prompt <= 3200
        if raw_prompt_tokens <= self.trigger_threshold_tokens:
            prefix_toks = count_tokens(tokenizer, raw_prefix)
            return ContextBuildResult(
                mode="passthrough_full",
                user_msg=full_user_msg,
                arm_prefix=raw_prefix,
                final_prompt=full_prompt,
                raw_prompt_tokens=raw_prompt_tokens,
                final_prompt_tokens=raw_prompt_tokens,
                overhead_tokens=max(0, raw_prompt_tokens - prefix_toks),
                code_budget=None,
                fold_result=None,
                unfold_map={},
                folded_uids=[],
                compacted_uids=[],
                tail_hard_capped=False,
                comments_stripped=False,
            )

        # L > 3200: Activate 3-tier Graph RePrompting strictly <= max_prompt_tokens
        base_with_note_overhead = count_tokens(
            tokenizer,
            format_prefill_prompt(tokenizer, base_user_msg + FOLDED_STUB_NOTE, ""),
        )
        max_hist_cap = max(
            0,
            min(self.max_overhead_tokens, self.max_prompt_tokens - 1800) - base_with_note_overhead,
        )
        history_block = (
            build_repair_history_block(history, tokenizer, max_history_tokens=max_hist_cap)
            if history
            else ""
        )

        overhead_tokens = count_tokens(
            tokenizer,
            format_prefill_prompt(tokenizer, base_user_msg + FOLDED_STUB_NOTE + history_block, ""),
        )
        code_budget = max(256, self.max_prompt_tokens - overhead_tokens)

        folder = SoundPropDAGFolder(
            token_counter=lambda s: count_tokens(tokenizer, s),
            lambda_decay=self.lambda_decay,
        )

        def _run_fold(budget: int) -> Tuple[FoldResult, str, str, str, int]:
            # Account for trailing frontier `sorry\n` in partial_code that will be stripped into arm_prefix
            sorry_suffix = f"{cut_indent}sorry\n"
            sorry_tok_pad = (
                count_tokens(tokenizer, sorry_suffix) if partial_code.endswith(sorry_suffix) else 0
            )
            fold_res = folder.fold(
                partial_code,
                dag_json,
                budget_tokens=budget + sorry_tok_pad,
                stub_format=self.stub_format,
                tier="tier0_plus_tier1",
                min_body_tokens=self.min_body_tokens,
                keep_tail_tokens=self.keep_tail_tokens,
                protected_uids=uncompacted_uids,
                strip_comments_fn=strip_lean_comments_lexer,
            )
            arm_prefix = extract_partial_prefix(fold_res.folded_code, cut_indent=cut_indent)
            has_markers = bool(fold_res.folded_node_ids or fold_res.compacted_sig_ids)
            user_msg = base_user_msg + (FOLDED_STUB_NOTE if has_markers else "") + history_block
            final_prompt = format_prefill_prompt(tokenizer, user_msg, arm_prefix)
            final_toks = count_tokens(tokenizer, final_prompt)
            return fold_res, arm_prefix, user_msg, final_prompt, final_toks

        fold_res, arm_prefix, user_msg, final_prompt, final_toks = _run_fold(code_budget)

        # BPE boundary delta re-fit if chat-template concatenation added a few tokens
        attempts = 0
        while final_toks > self.max_prompt_tokens and attempts < 4:
            attempts += 1
            delta = final_toks - self.max_prompt_tokens
            next_budget = max(32, code_budget - delta - 4)
            if next_budget >= code_budget:
                break
            code_budget = next_budget
            fold_res, arm_prefix, user_msg, final_prompt, final_toks = _run_fold(code_budget)

        return ContextBuildResult(
            mode="graph_reprompt",
            user_msg=user_msg,
            arm_prefix=arm_prefix,
            final_prompt=final_prompt,
            raw_prompt_tokens=raw_prompt_tokens,
            final_prompt_tokens=final_toks,
            overhead_tokens=overhead_tokens,
            code_budget=code_budget,
            fold_result=fold_res,
            unfold_map=fold_res.unfold_map,
            folded_uids=list(fold_res.folded_node_ids),
            compacted_uids=list(fold_res.compacted_sig_ids),
            tail_hard_capped=bool(fold_res.metadata.get("tail_hard_capped", False)),
            comments_stripped=bool(fold_res.metadata.get("comments_stripped", False)),
        )
