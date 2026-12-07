"""5-Way Held-Out Evaluation Runner (Goedel-Prover-V2-8B + Lean v4.15.0, v32 Option B).

Architecture & Fairness Invariants:
- Deterministic stratified held-out slice selection (`1.5k_2.5k:30,2.5k_4.0k:30,gt_4.0k:40,proofnet_probe:20`
  -> N=120 by default, or `full` / `all` for N=220) with persisted slice provenance.
- Strict Stage-A (GPU generation only, zero Lean workers alive) / Stage-B (8B GPU model
  explicitly unloaded before spawning `--lean-workers` parallel `PersistentLeanInfoTreeWorker`
  processes with `/proc/meminfo` `MemAvailable >= 9500 MiB` RAM guard and `rss_limit_mb=5800.0`).
  Why: prevents GPU+Mathlib host RAM contention and WSL2 OOM crashes on 8 GiB hosts.
- 5-arm fairness parity, 1x prefill + `DynamicCache.crop(-extra)` reuse across k=4,
  exact-prompt passthrough deduplication (recording `gpu_ms=0.0` on reused rows—see audit
  docs for standalone reconstructed GPU time), monotonic OOM fast-fail, Idea D error-driven
  Tier-1 signature Un-Compaction, Ctrl-C-safe JSONL resumption, and full stratified +
  statistical summary aggregation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from scipy import stats
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StopStringCriteria,
    StoppingCriteriaList,
)
from transformers.cache_utils import DynamicCache

from dynadag.folding import (
    AdaptiveGraphContextManager,
    FoldPatch,
    PersistentLeanInfoTreeWorker,
    SlidingWindowRecentBaseline,
    SoundPropDAGFolder,
    StripCommentsBaseline,
    SyntacticG1G2FixedBaseline,
    build_repair_history_block,
    count_tokens,
    extract_partial_prefix,
    format_full_repair_history_block,
    format_prefill_prompt,
)


ARMS: Tuple[str, ...] = (
    "Full_History",
    "Sliding_Window_Recent",
    "Syntactic_G1G2_Fixed",
    "Strip_Comments",
    "Graph_RePrompt",
)
BASELINES: Tuple[str, ...] = (
    "Full_History",
    "Sliding_Window_Recent",
    "Syntactic_G1G2_Fixed",
    "Strip_Comments",
)
ERROR_TAXONOMY_KEYS: Tuple[str, ...] = (
    "PASS",
    "oom",
    "stub_refill",
    "sorry_contagion",
    "unknown_identifier",
    "type_mismatch",
    "tactic_failed",
    "syntax_error",
    "timeout_or_other",
)

MODEL_SNAPSHOT_GLOB = "~/.cache/huggingface/hub/models--Goedel-LM--Goedel-Prover-V2-8B/snapshots/*"
DEFAULT_PREPARED_PATH = Path("outputs/autoresearch_v32/splits/test_prepared_n220.json")
DEFAULT_OUT_DIR = Path("outputs/autoresearch_v32/eval_n120")
DEFAULT_SLICE_SPEC = "1.5k_2.5k:30,2.5k_4.0k:30,gt_4.0k:40,proofnet_probe:20"
MAX_LEAN_WORKERS = 6
SHARED_OLEAN_BASE_RAM_MB = 4000.0
PER_WORKER_MARGINAL_RAM_MB = 1200.0
MIN_RAM_FOR_MULTI_LEAN_WORKERS_MB = 5200.0
MIN_RAM_FOR_2_LEAN_WORKERS_MB = MIN_RAM_FOR_MULTI_LEAN_WORKERS_MB
MIN_RAM_DURING_SPAWN_MB = 2500.0
STAGE_B_WORKER_RSS_LIMIT_MB = 5800.0
STAGE_B_WORKER_RSS_ANON_LIMIT_MB = 2500.0

SORRY_RE = re.compile(r"\b(sorry|admit)\b")
SYN_MARKER_RE = re.compile(r"/-\s*syn\d+\s*-/")
STUB_SUBSTRINGS: Tuple[str, ...] = (
    "VERIFIED_FOLDED",
    "folded:",
    "compacted:",
    "TRUNCATED_HISTORY",
    "/- verified -/",
)


@dataclass
class ArmContext:
    arm: str
    mode: str  # "passthrough_full" | "graph_reprompt" | "baseline"
    user_msg: str
    arm_prefix: str
    final_prompt: str
    raw_prompt_tokens: int
    final_prompt_tokens: int
    prompt_sha256: str
    unfold_map: Dict[str, FoldPatch] = field(default_factory=dict)
    folded_uids: List[str] = field(default_factory=list)
    compacted_uids: List[str] = field(default_factory=list)
    tail_hard_capped: bool = False
    comments_stripped: bool = False
    uncompacted_uids_in: List[str] = field(default_factory=list)


def find_model_snapshot(repo_dir_glob: str = MODEL_SNAPSHOT_GLOB) -> str:
    matches = sorted(glob.glob(os.path.expanduser(repo_dir_glob)))
    if not matches:
        raise FileNotFoundError(f"Missing HF snapshot cache matching: {repo_dir_glob}")
    return matches[0]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_host_mem_available_mb(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Return host `MemAvailable` in MiB from `/proc/meminfo` (or `0.0` if unreadable)."""
    try:
        text = meminfo_path.read_text(encoding="utf-8")
    except OSError:
        return 0.0
    m = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", text, flags=re.MULTILINE)
    if not m:
        return 0.0
    return float(int(m.group(1))) / 1024.0


def determine_effective_lean_workers(
    requested_workers: int,
    mem_available_mb: Optional[float] = None,
    min_ram_for_2_workers_mb: float = MIN_RAM_FOR_MULTI_LEAN_WORKERS_MB,
) -> int:
    """Compute safe Lean worker count via shared-`.olean` C1 `MemAvailable` formula."""
    req = max(1, int(requested_workers))
    if req <= 1:
        return 1
    avail = float(mem_available_mb) if mem_available_mb is not None else get_host_mem_available_mb()
    if avail < min_ram_for_2_workers_mb:
        return 1
    return max(
        1,
        min(
            req,
            MAX_LEAN_WORKERS,
            int((avail - SHARED_OLEAN_BASE_RAM_MB) // PER_WORKER_MARGINAL_RAM_MB),
        ),
    )


def _item_stratum(item: Dict[str, Any]) -> str:
    if item.get("dataset_source") == "proofnet_lean4_test":
        return "proofnet_probe"
    return str(item.get("bucket") or item.get("stratum") or "")


def select_deterministic_slice(
    items_all: Sequence[Dict[str, Any]],
    slice_spec: str = DEFAULT_SLICE_SPEC,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically select the FIRST `k` items per stratum in prepared manifest order."""
    spec = (slice_spec or DEFAULT_SLICE_SPEC).strip()
    if spec.lower() in ("all", "full"):
        selected = list(items_all)
        rule = "full_prepared_manifest_order"
    else:
        quotas: List[Tuple[str, int]] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"Invalid --slice-spec entry '{part}'; expected stratum:k")
            st_name, k_str = part.split(":", 1)
            quotas.append((st_name.strip(), int(k_str.strip())))
        if not quotas:
            raise ValueError(f"Empty --slice-spec: '{slice_spec}'")

        selected = []
        seen_uuids: Set[str] = set()
        for st_name, k_quota in quotas:
            if k_quota < 0:
                raise ValueError(f"Negative quota {k_quota} for stratum '{st_name}'")
            pool = [it for it in items_all if _item_stratum(it) == st_name]
            if len(pool) < k_quota:
                raise ValueError(
                    f"Stratum '{st_name}' has only {len(pool)} items, fewer than requested {k_quota}"
                )
            for it in pool[:k_quota]:
                uid = it["uuid"]
                if uid in seen_uuids:
                    raise ValueError(f"Duplicate uuid '{uid}' encountered during slice selection")
                seen_uuids.add(uid)
                selected.append(it)
        rule = "first_k_in_prepared_manifest_order"

    if limit is not None:
        selected = selected[: int(limit)]

    stratum_counts: Dict[str, int] = {}
    for it in selected:
        st = _item_stratum(it)
        stratum_counts[st] = stratum_counts.get(st, 0) + 1

    slice_meta = {
        "slice_spec": spec,
        "selection_rule": rule,
        "limit": limit,
        "n_selected": len(selected),
        "stratum_counts": stratum_counts,
        "selected_uuids": [it["uuid"] for it in selected],
    }
    return selected, slice_meta


def resolve_artifact_prefix(
    slice_spec: str,
    n_items: int,
    summary_prefix: Optional[str] = None,
) -> str:
    if summary_prefix:
        return summary_prefix
    if slice_spec.strip().lower() in ("all", "full") and n_items > 120:
        return "eval_n220"
    return "eval_n120"


def extract_tail_continuation(raw_completion: str, indent_str: str = "  ") -> str:
    """Extract continuation tactics safely and align base indentation to `indent_str`."""
    txt = raw_completion.split("```")[0]
    raw_lines = [ln.rstrip() for ln in txt.splitlines() if not ln.strip().startswith("```")]
    tactic_lines = [
        ln
        for ln in raw_lines
        if ln.strip() and not ln.strip().startswith(("--", "/-", "-/"))
    ]
    if not tactic_lines:
        return f"{indent_str}sorry\n"

    first_nonempty = tactic_lines[0]
    first_ind = len(first_nonempty) - len(first_nonempty.lstrip())
    target_ind = len(indent_str)
    delta = target_ind - first_ind

    out_lines: List[str] = []
    for ln in raw_lines:
        if not ln.strip():
            if out_lines:
                out_lines.append("")
            continue
        if delta == 0:
            out_lines.append(ln)
        elif delta > 0:
            out_lines.append((" " * delta) + ln)
        else:
            cur_ind = len(ln) - len(ln.lstrip())
            new_ind = max(0, cur_ind + delta)
            out_lines.append((" " * new_ind) + ln.lstrip())

    while out_lines and not out_lines[-1].strip():
        out_lines.pop()
    if not out_lines:
        return f"{indent_str}sorry\n"
    return "\n".join(out_lines) + "\n"


def check_sorry_contagion(raw_comp: str, tactics: str) -> bool:
    """Check whether raw completion (before ```) or extracted tactics contain `sorry`/`admit`."""
    check_src = raw_comp.split("```")[0] if raw_comp else tactics
    return bool(SORRY_RE.search(check_src) or SORRY_RE.search(tactics))


def check_stub_refill(
    raw_comp: str,
    tactics: str,
    unfold_map: Optional[Dict[str, FoldPatch]] = None,
    extra_decl_names: Sequence[str] = (),
) -> bool:
    """Detect folded-stub markers, syntactic markers, or re-declarations of folded/compacted names."""
    check_src = raw_comp.split("```")[0] if raw_comp else tactics
    for surface in (check_src, tactics):
        if not surface:
            continue
        for marker in STUB_SUBSTRINGS:
            if marker in surface:
                return True
        if SYN_MARKER_RE.search(surface):
            return True

    decl_names: List[str] = []
    if unfold_map:
        for patch in unfold_map.values():
            dname = (patch.decl_name or "").strip()
            if dname and dname not in ("this", "_", "[anonymous]") and dname not in decl_names:
                decl_names.append(dname)
    for dname in extra_decl_names:
        dn = str(dname or "").strip()
        if dn and dn not in ("this", "_", "[anonymous]") and dn not in decl_names:
            decl_names.append(dn)

    for fn in decl_names:
        pat = re.compile(rf"\b(?:have|lemma)\s+{re.escape(fn)}\b")
        if pat.search(check_src) or pat.search(tactics):
            return True
    return False


def classify_error_category(
    verified: bool,
    oom: bool,
    stub_refill: bool,
    sorry_contagion: bool,
    first_error: str,
    errors: Sequence[str] = (),
) -> str:
    """Map candidate outcome to canonical 9-way error taxonomy in strict priority order."""
    if verified:
        return "PASS"
    if oom:
        return "oom"
    if stub_refill:
        return "stub_refill"
    if sorry_contagion:
        return "sorry_contagion"

    combined = "\n".join([first_error or ""] + list(errors or ())).lower()
    if (
        "unknown identifier" in combined
        or "unknown free variable" in combined
        or "unknown constant" in combined
    ):
        return "unknown_identifier"
    if "type mismatch" in combined or "application type mismatch" in combined:
        return "type_mismatch"
    if (
        "tactic" in combined
        and ("failed" in combined or "unsolved goals" in combined)
        or "unsolved goals" in combined
        or "no goals to be solved" in combined
        or "failed to synthesize" in combined
        or "omega could not prove" in combined
        or "linarith failed" in combined
        or "nlinarith failed" in combined
        or "simp made no progress" in combined
    ):
        return "tactic_failed"
    if (
        "expected" in combined
        or "unexpected token" in combined
        or "unknown tactic" in combined
        or "parse" in combined
        or "syntax" in combined
    ):
        return "syntax_error"
    return "timeout_or_other"


def build_arm_prompt(
    item: Dict[str, Any],
    arm: str,
    tokenizer: Any,
    history: Optional[Sequence[Tuple[str, str]]] = None,
    uncompacted_uids: Optional[Sequence[str] | Set[str]] = None,
    budget_tokens: int = 3200,
    graph_manager: Optional[AdaptiveGraphContextManager] = None,
    trigger_threshold: Optional[int] = None,
) -> ArmContext:
    """Construct exact arm-specific prompt, prefix, and metadata matching SPEC.md §4.2."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm '{arm}'; expected one of {ARMS}")

    partial_code = item["partial_code"]
    cut_indent = item.get("cut_indent", "  ")
    raw_prefix = (
        item["partial_prefix"]
        if item.get("partial_prefix") is not None
        else extract_partial_prefix(partial_code, cut_indent=cut_indent)
    )
    stmt_only = item.get("stmt_only") or partial_code
    base_user_msg = (
        "Complete the following Lean 4 code:\n\n"
        f"```lean4\n{stmt_only.rstrip()}\n```"
    )
    hist_seq = list(history or ())
    full_history_block = format_full_repair_history_block(hist_seq)
    raw_user_msg = base_user_msg + full_history_block
    raw_full_prompt = format_prefill_prompt(tokenizer, raw_user_msg, raw_prefix)
    raw_prompt_tokens = count_tokens(tokenizer, raw_full_prompt)

    if arm == "Full_History":
        return ArmContext(
            arm=arm,
            mode="passthrough_full",
            user_msg=raw_user_msg,
            arm_prefix=raw_prefix,
            final_prompt=raw_full_prompt,
            raw_prompt_tokens=raw_prompt_tokens,
            final_prompt_tokens=raw_prompt_tokens,
            prompt_sha256=sha256_text(raw_full_prompt),
        )

    eff_trigger = trigger_threshold if trigger_threshold is not None else budget_tokens
    if arm == "Sliding_Window_Recent":
        if raw_prompt_tokens <= eff_trigger:
            return ArmContext(
                arm=arm,
                mode="passthrough_full",
                user_msg=raw_user_msg,
                arm_prefix=raw_prefix,
                final_prompt=raw_full_prompt,
                raw_prompt_tokens=raw_prompt_tokens,
                final_prompt_tokens=raw_prompt_tokens,
                prompt_sha256=sha256_text(raw_full_prompt),
            )

        base_overhead = count_tokens(
            tokenizer, format_prefill_prompt(tokenizer, base_user_msg, "")
        )
        max_hist_cap = max(0, min(1400, budget_tokens - 1800) - base_overhead)
        history_block = (
            build_repair_history_block(hist_seq, tokenizer, max_history_tokens=max_hist_cap)
            if hist_seq
            else ""
        )
        user_msg = base_user_msg + history_block
        overhead_tokens = count_tokens(
            tokenizer, format_prefill_prompt(tokenizer, user_msg, "")
        )
        code_budget = max(256, budget_tokens - overhead_tokens)
        sorry_suffix = f"{cut_indent}sorry\n"
        sorry_tok_pad = (
            count_tokens(tokenizer, sorry_suffix)
            if partial_code.endswith(sorry_suffix)
            else 0
        )
        sw = SlidingWindowRecentBaseline(tokenizer=tokenizer)

        def _run_sw(b: int) -> Tuple[str, str, int]:
            sw_code = sw.transform(partial_code, budget_tokens=b + sorry_tok_pad)
            arm_pref = extract_partial_prefix(sw_code, cut_indent=cut_indent)
            fp = format_prefill_prompt(tokenizer, user_msg, arm_pref)
            return arm_pref, fp, count_tokens(tokenizer, fp)

        arm_prefix, final_prompt, final_toks = _run_sw(code_budget)
        attempts = 0
        while final_toks > budget_tokens and attempts < 4:
            attempts += 1
            delta = final_toks - budget_tokens
            next_budget = max(32, code_budget - delta - 4)
            if next_budget >= code_budget:
                break
            code_budget = next_budget
            arm_prefix, final_prompt, final_toks = _run_sw(code_budget)

        if final_toks > budget_tokens:
            pref_lines = arm_prefix.splitlines(keepends=True)
            marker_idx = next(
                (i for i, ln in enumerate(pref_lines) if "[TRUNCATED_HISTORY]" in ln),
                -1,
            )
            while final_toks > budget_tokens and len(pref_lines) > max(1, marker_idx + 2):
                drop_at = marker_idx + 1 if marker_idx >= 0 else 0
                pref_lines.pop(drop_at)
                arm_prefix = "".join(pref_lines)
                final_prompt = format_prefill_prompt(tokenizer, user_msg, arm_prefix)
                final_toks = count_tokens(tokenizer, final_prompt)

        return ArmContext(
            arm=arm,
            mode="baseline",
            user_msg=user_msg,
            arm_prefix=arm_prefix,
            final_prompt=final_prompt,
            raw_prompt_tokens=raw_prompt_tokens,
            final_prompt_tokens=final_toks,
            prompt_sha256=sha256_text(final_prompt),
            tail_hard_capped=("-- [TRUNCATED_HISTORY]" in arm_prefix),
        )

    if arm == "Syntactic_G1G2_Fixed":
        syn_folded, syn_map = SyntacticG1G2FixedBaseline().transform_with_map(partial_code)
        arm_prefix = extract_partial_prefix(syn_folded, cut_indent=cut_indent)
        unbounded_user_msg = base_user_msg + full_history_block
        unbounded_prompt = format_prefill_prompt(tokenizer, unbounded_user_msg, arm_prefix)
        unbounded_tokens = count_tokens(tokenizer, unbounded_prompt)

        if unbounded_tokens <= budget_tokens or not hist_seq:
            user_msg = unbounded_user_msg
            final_prompt = unbounded_prompt
            final_toks = unbounded_tokens
        else:
            base_overhead = count_tokens(
                tokenizer, format_prefill_prompt(tokenizer, base_user_msg, "")
            )
            std_max_hist_cap = max(0, min(1400, budget_tokens - 1800) - base_overhead)
            prefix_and_base_tokens = count_tokens(
                tokenizer, format_prefill_prompt(tokenizer, base_user_msg, arm_prefix)
            )
            if prefix_and_base_tokens <= budget_tokens:
                hist_cap = max(
                    0, min(std_max_hist_cap, budget_tokens - prefix_and_base_tokens)
                )
            else:
                hist_cap = std_max_hist_cap
            history_block = build_repair_history_block(
                hist_seq, tokenizer, max_history_tokens=hist_cap
            )
            user_msg = base_user_msg + history_block
            final_prompt = format_prefill_prompt(tokenizer, user_msg, arm_prefix)
            final_toks = count_tokens(tokenizer, final_prompt)

        return ArmContext(
            arm=arm,
            mode="baseline",
            user_msg=user_msg,
            arm_prefix=arm_prefix,
            final_prompt=final_prompt,
            raw_prompt_tokens=raw_prompt_tokens,
            final_prompt_tokens=final_toks,
            prompt_sha256=sha256_text(final_prompt),
            unfold_map=syn_map,
            folded_uids=list(syn_map.keys()),
        )

    if arm == "Strip_Comments":
        stripped_code = StripCommentsBaseline().transform(partial_code)
        arm_prefix = extract_partial_prefix(stripped_code, cut_indent=cut_indent)
        user_msg = base_user_msg + full_history_block
        final_prompt = format_prefill_prompt(tokenizer, user_msg, arm_prefix)
        final_toks = count_tokens(tokenizer, final_prompt)
        return ArmContext(
            arm=arm,
            mode="baseline",
            user_msg=user_msg,
            arm_prefix=arm_prefix,
            final_prompt=final_prompt,
            raw_prompt_tokens=raw_prompt_tokens,
            final_prompt_tokens=final_toks,
            prompt_sha256=sha256_text(final_prompt),
            comments_stripped=(arm_prefix != raw_prefix),
        )

    # Graph_RePrompt
    # Why Adaptive Passthrough + 3,200 trigger: prompts <= 3,200 tokens fit
    # comfortably below the RTX 4060 Ti WDDM spill knee (measured independently
    # in `goedel8b_vram_probe.json`), so folding only activates above `eff_trigger`.
    eff_trigger = trigger_threshold if trigger_threshold is not None else budget_tokens
    mgr = graph_manager or AdaptiveGraphContextManager(
        trigger_threshold_tokens=eff_trigger,
        max_prompt_tokens=budget_tokens,
        min_body_tokens=45,
        keep_tail_tokens=250,
        stub_format="S0_BLOCK",
        max_overhead_tokens=1400,
        lambda_decay=0.35,
    )
    uncomp_list = list(dict.fromkeys(uncompacted_uids or ()))
    ctx = mgr.build_prompt_context(
        partial_code=partial_code,
        dag_json=item["dag"],
        stmt_only=stmt_only,
        tokenizer=tokenizer,
        cut_indent=cut_indent,
        history=hist_seq,
        uncompacted_uids=set(uncomp_list),
        partial_prefix=raw_prefix,
    )
    return ArmContext(
        arm=arm,
        mode=ctx.mode,
        user_msg=ctx.user_msg,
        arm_prefix=ctx.arm_prefix,
        final_prompt=ctx.final_prompt,
        raw_prompt_tokens=ctx.raw_prompt_tokens,
        final_prompt_tokens=ctx.final_prompt_tokens,
        prompt_sha256=sha256_text(ctx.final_prompt),
        unfold_map=ctx.unfold_map,
        folded_uids=list(ctx.folded_uids),
        compacted_uids=list(ctx.compacted_uids),
        tail_hard_capped=bool(ctx.tail_hard_capped),
        comments_stripped=bool(ctx.comments_stripped),
        uncompacted_uids_in=uncomp_list,
    )


def can_reuse_passthrough(
    arm: str,
    arm_ctx: ArmContext,
    passthrough_gen_cache: Dict[Tuple[str, str], Dict[str, Any]],
    uuid: str,
) -> Optional[Dict[str, Any]]:
    """Return reusable source gen record iff strict passthrough deduplication invariants hold.

    Why: When `Sliding_Window_Recent` or `Graph_RePrompt` operates in `passthrough_full`
    mode with zero folding/stripping/capping, its `prompt_sha256` is bit-identical to
    `Full_History`. Reusing that deterministic generation avoids redundant GPU compute,
    and records `gpu_ms=0.0` + `reused_from_arm="Full_History"` so standalone GPU time
    can be reconstructed cleanly from the source row.
    """
    if arm not in ("Sliding_Window_Recent", "Graph_RePrompt"):
        return None
    if arm_ctx.mode != "passthrough_full":
        return None
    if arm_ctx.unfold_map or arm_ctx.folded_uids or arm_ctx.compacted_uids:
        return None
    if arm_ctx.tail_hard_capped or arm_ctx.comments_stripped:
        return None
    return passthrough_gen_cache.get((uuid, arm_ctx.prompt_sha256))


def check_monotonic_oom(
    key: Tuple[str, str],
    prompt_tokens: int,
    oom_min_tokens: Dict[Tuple[str, str], int],
) -> bool:
    """Fast-fail when `(uuid, arm)` previously OOMed at `<= prompt_tokens`.

    Why Monotonic OOM Fast-Fail: If Turn 1 already triggered `torch.cuda.OutOfMemoryError`
    at `L` tokens, Turn 2 (which appends compiler feedback and has `>= L` tokens under
    the same decoding settings) would deterministically crash CUDA again and risk
    fragmenting the allocator state for subsequent arms.
    """
    prev_oom_toks = oom_min_tokens.get(key)
    return prev_oom_toks is not None and prompt_tokens >= prev_oom_toks


def build_stop_criteria(tokenizer: Any) -> StoppingCriteriaList:
    """Pre-instantiate `StopStringCriteria` for ``` once per tokenizer (G4)."""
    return StoppingCriteriaList(
        [StopStringCriteria(tokenizer=tokenizer, stop_strings=["```"])]
    )


def generate_k_with_prefill_reuse(
    model: Any,
    tokenizer: Any,
    inputs: Dict[str, torch.Tensor],
    k_samples: int = 4,
    max_new_tokens: int = 384,
    turn: int = 1,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
) -> Tuple[List[str], List[int], List[int]]:
    """1x prefill on `[:-1]` + `DynamicCache.crop(-extra)` reuse across `k_samples` (B=1)."""
    prompt_toks = int(inputs["input_ids"].shape[1])
    prefix_len = prompt_toks - 1
    assert prefix_len > 0, "Prompt must have at least 2 tokens for prefill reuse"

    sc = stopping_criteria if stopping_criteria is not None else build_stop_criteria(tokenizer)
    prefix_cache = DynamicCache()
    cands_raw: List[str] = []
    gen_toks_list: List[int] = []
    greedy_ids: List[int] = []
    try:
        pre_out = model(
            input_ids=inputs["input_ids"][:, :prefix_len],
            attention_mask=inputs["attention_mask"][:, :prefix_len],
            past_key_values=prefix_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        del pre_out
        assert prefix_cache.get_seq_length() == prefix_len, (
            f"Expected cache seq_len={prefix_len}, got {prefix_cache.get_seq_length()}"
        )

        for s_idx in range(k_samples):
            extra = prefix_cache.get_seq_length() - prefix_len
            if extra > 0:
                prefix_cache.crop(-extra)
            assert prefix_cache.get_seq_length() == prefix_len

            if s_idx == 0:
                out_seq = model.generate(
                    **inputs,
                    past_key_values=prefix_cache,
                    use_cache=True,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    stopping_criteria=sc,
                    tokenizer=tokenizer,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                greedy_ids = out_seq[0, prompt_toks:].tolist()
            else:
                torch.manual_seed(42 + turn * 1000 + s_idx)
                out_seq = model.generate(
                    **inputs,
                    past_key_values=prefix_cache,
                    use_cache=True,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    stopping_criteria=sc,
                    tokenizer=tokenizer,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            comp = tokenizer.decode(
                out_seq[0, prompt_toks:], skip_special_tokens=True
            )
            cands_raw.append(comp)
            gen_toks_list.append(int(out_seq.shape[1] - prompt_toks))
    finally:
        del prefix_cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return cands_raw, gen_toks_list, greedy_ids


def is_cacheable_lean_response(ver: Dict[str, Any]) -> bool:
    """Exclude transient worker IPC/timeout/JSON errors from C3 sha256 verification cache."""
    err_str = str(ver.get("error") or "")
    if err_str.startswith(("worker_timeout_or_eof", "worker_io_error:", "bad_json:")):
        return False
    if not ver.get("ok", False) and not ver.get("errors") and not ver.get("verified", False):
        return False
    return True


class VerificationCache:
    """Thread-safe `sha256(verify_code)` deduplication cache for Stage B (C3)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: Dict[str, Dict[str, Any]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, code_sha256: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            val = self._store.get(code_sha256)
            if val is not None:
                self.hits += 1
                return copy.deepcopy(val)
            self.misses += 1
            return None

    def put(self, code_sha256: str, ver: Dict[str, Any]) -> bool:
        if not is_cacheable_lean_response(ver):
            return False
        with self._lock:
            self._store[code_sha256] = copy.deepcopy(ver)
        return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


def _format_candidate_error(
    ver: Dict[str, Any],
    stub_refill: bool,
    sorry_contagion: bool,
) -> str:
    errs = ver.get("errors") or []
    if stub_refill:
        return "Invalid continuation: emitted a folded stub placeholder or re-declared/tampered with a folded lemma."
    if sorry_contagion:
        return "Invalid continuation: declaration uses 'sorry' or 'admit'; provide a complete proof without sorry."
    if errs:
        return str(errs[0])[:350]
    if ver.get("has_sorry_ax") or ver.get("has_sorry_warning") or ver.get("uses_sorry") or "sorryAx" in (ver.get("axioms") or []):
        return "Lean verification failed: proof depends on sorryAx."
    return str(ver.get("error") or "proof did not close goal")[:350]


def verify_item_arm_stage_b(
    worker: PersistentLeanInfoTreeWorker,
    item: Dict[str, Any],
    arm: str,
    gen_rec: Dict[str, Any],
    arm_ctx: ArmContext,
    turn: int,
    verify_cache: Optional[VerificationCache] = None,
) -> Dict[str, Any]:
    """Run Stage-B splicing, C3/C4 Lean verification, and Idea D Un-Compaction probe."""
    if gen_rec.get("oom"):
        return {
            "turn": turn,
            "uuid": item["uuid"],
            "arm": arm,
            "oom": True,
            "pass1": False,
            "pass4": False,
            "cand_results": [],
            "verified_code_kind": "none",
            "probe_ran": False,
            "uncompaction_triggered": False,
            "newly_uncompacted_uids": [],
            "error_category": "oom",
            "lean_ms_total": 0.0,
            "worker_rss_mb": round(float(worker.get_rss_mb()), 2) if worker else 0.0,
        }

    cut_indent = item.get("cut_indent", "  ")
    raw_prefix = (
        item["partial_prefix"]
        if item.get("partial_prefix") is not None
        else extract_partial_prefix(item["partial_code"], cut_indent=cut_indent)
    )
    unfold_map = arm_ctx.unfold_map
    compacted_uids = list(arm_ctx.compacted_uids)
    uncompacted_in_set = set(gen_rec.get("uncompacted_uids_in") or arm_ctx.uncompacted_uids_in or ())

    def _verify_with_cache(code: str, req_id: str) -> Tuple[Dict[str, Any], bool]:
        if verify_cache is not None:
            ch = sha256_text(code)
            cached = verify_cache.get(ch)
            if cached is not None:
                return cached, True
            resp = worker.verify(code, req_id=req_id)
            verify_cache.put(ch, resp)
            return resp, False
        return worker.verify(code, req_id=req_id), False

    cand_results: List[Dict[str, Any]] = []
    lean_ms_total = 0.0
    max_rss = 0.0
    ver_full_0_errors: List[str] = []
    verified_code_kind = "partial_prefix"

    for c_idx, raw_comp in enumerate(gen_rec.get("completions", [])):
        tactics = extract_tail_continuation(raw_comp, cut_indent)
        sorry_contagion = check_sorry_contagion(raw_comp, tactics)
        stub_refill = check_stub_refill(raw_comp, tactics, unfold_map=unfold_map)

        completed_arm = arm_ctx.arm_prefix + tactics
        if arm in ("Syntactic_G1G2_Fixed", "Graph_RePrompt") and unfold_map:
            spliced_code, sp_info = SoundPropDAGFolder.splice_folded_proof(
                completed_arm,
                copy.deepcopy(unfold_map),
                skip_tier1_compacted=False,
            )
            if not sp_info.get("all_restored", False):
                stub_refill = True
        else:
            spliced_code = completed_arm

        if arm == "Graph_RePrompt":
            if (
                arm_ctx.mode == "passthrough_full"
                or arm_ctx.tail_hard_capped
                or arm_ctx.comments_stripped
            ):
                verify_code = raw_prefix + tactics
                verified_code_kind = "partial_prefix"
            else:
                verify_code = spliced_code
                verified_code_kind = "spliced_tier0_tier1"
        elif arm == "Syntactic_G1G2_Fixed":
            verify_code = spliced_code
            verified_code_kind = "spliced_syntactic"
        else:
            verify_code = raw_prefix + tactics
            verified_code_kind = "partial_prefix"

        # C4: Skip Lean on guaranteed-failed sorry_contagion / stub_refill EXCEPT
        # Graph_RePrompt c_idx==0 with non-empty compacted_uids (preserve Idea D probe).
        # Why: Even if candidate 0 failed, running Lean extracts exact `unknown identifier`
        # diagnostics so Idea D can restore missing Tier-1 hypothesis signatures on Turn 2.
        force_lean_for_idea_d = (
            arm == "Graph_RePrompt" and bool(compacted_uids) and c_idx == 0
        )
        if (stub_refill or sorry_contagion) and not force_lean_for_idea_d:
            ver = {
                "ok": True,
                "verified": False,
                "errors": [],
                "elapsed_ms": 0.0,
                "worker_rss_mb": 0.0,
                "skipped_c4": True,
            }
            errs: List[str] = []
        else:
            ver, cache_hit = _verify_with_cache(
                verify_code,
                req_id=f"t{turn}_{item['uuid'][:8]}_{arm}_{c_idx}",
            )
            if not cache_hit:
                lean_ms_total += float(ver.get("elapsed_ms", 0.0))
                max_rss = max(max_rss, float(ver.get("worker_rss_mb", 0.0)))
            errs = list(ver.get("errors") or [])

        if c_idx == 0:
            ver_full_0_errors = errs

        has_sorry_kernel = bool(
            ver.get("has_sorry_ax")
            or ver.get("has_sorry_warning")
            or ver.get("uses_sorry")
            or "sorryAx" in (ver.get("axioms") or [])
        )
        verified = (
            bool(ver.get("verified", False))
            and not stub_refill
            and not sorry_contagion
            and not has_sorry_kernel
        )
        first_err = "" if verified else _format_candidate_error(ver, stub_refill, sorry_contagion)
        err_cat = classify_error_category(
            verified=verified,
            oom=False,
            stub_refill=stub_refill,
            sorry_contagion=sorry_contagion,
            first_error=first_err,
            errors=errs,
        )
        cand_results.append(
            {
                "idx": c_idx,
                "verified": verified,
                "stub_refill": stub_refill,
                "sorry_contagion": sorry_contagion,
                "tactics": tactics,
                "first_error": first_err,
                "error_category": err_cat,
            }
        )

    pass1 = bool(cand_results and cand_results[0]["verified"])
    pass4 = any(cr["verified"] for cr in cand_results)
    primary_err_cat = cand_results[0]["error_category"] if cand_results else "timeout_or_other"

    # Idea D: Error-Driven Signature Un-Compaction Probe on candidate 0
    # Why probe with `skip_tier1_compacted=True`: keeps Tier-0 Prop proof bodies
    # folded while leaving Tier-1 compacted markers in place so Lean directly reports
    # which omitted hypothesis identifiers are still referenced by the continuation.
    probe_ran = False
    uncompaction_triggered = False
    newly_uncompacted_uids: List[str] = []

    if arm == "Graph_RePrompt" and compacted_uids and not pass4 and cand_results:
        tactics_0 = cand_results[0]["tactics"]
        probe_errors: List[str] = []
        if not arm_ctx.tail_hard_capped:
            probe_code, _ = SoundPropDAGFolder.splice_folded_proof(
                arm_ctx.arm_prefix + tactics_0,
                copy.deepcopy(unfold_map),
                skip_tier1_compacted=True,
            )
            ver_probe, probe_hit = _verify_with_cache(
                probe_code,
                req_id=f"t{turn}_{item['uuid'][:8]}_{arm}_probe",
            )
            if not probe_hit:
                lean_ms_total += float(ver_probe.get("elapsed_ms", 0.0))
                max_rss = max(max_rss, float(ver_probe.get("worker_rss_mb", 0.0)))
            probe_errors = list(ver_probe.get("errors") or [])
            probe_ran = True

        combined_errors = probe_errors + ver_full_0_errors
        _, restored_uids = SoundPropDAGFolder.uncompact_by_errors(
            arm_ctx.arm_prefix,
            copy.deepcopy(unfold_map),
            combined_errors,
        )
        for uid in restored_uids:
            if uid not in uncompacted_in_set and uid not in newly_uncompacted_uids:
                newly_uncompacted_uids.append(uid)
        uncompaction_triggered = len(newly_uncompacted_uids) > 0

    return {
        "turn": turn,
        "uuid": item["uuid"],
        "arm": arm,
        "oom": False,
        "pass1": pass1,
        "pass4": pass4,
        "cand_results": cand_results,
        "verified_code_kind": verified_code_kind,
        "probe_ran": probe_ran,
        "uncompaction_triggered": uncompaction_triggered,
        "newly_uncompacted_uids": newly_uncompacted_uids,
        "error_category": primary_err_cat,
        "lean_ms_total": round(lean_ms_total, 2),
        "worker_rss_mb": round(max_rss, 2),
    }


def run_stage_b_parallel(
    lean_jobs: Sequence[Tuple[Dict[str, Any], str, Dict[str, Any], ArmContext]],
    turn: int,
    requested_workers: int = 6,
    mem_available_mb: Optional[float] = None,
    worker_factory: Any = None,
    on_result: Optional[Any] = None,
    verify_cache: Optional[VerificationCache] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Verify `lean_jobs` across up to 6 isolated `PersistentLeanInfoTreeWorker` processes (C1+C3+C4)."""
    if not lean_jobs:
        return [], 0

    eff_workers = determine_effective_lean_workers(
        requested_workers=requested_workers,
        mem_available_mb=mem_available_mb,
    )
    if requested_workers > 1 and eff_workers < min(requested_workers, MAX_LEAN_WORKERS):
        avail = mem_available_mb if mem_available_mb is not None else get_host_mem_available_mb()
        print(
            f"[Turn {turn} Stage B] Host MemAvailable={avail:.0f} MiB -> "
            f"C1 capped Lean workers at {eff_workers} (requested {requested_workers}).",
            flush=True,
        )

    factory = worker_factory or (
        lambda: PersistentLeanInfoTreeWorker(
            rss_limit_mb=STAGE_B_WORKER_RSS_LIMIT_MB,
            request_timeout_sec=30.0,
            rss_anon_limit_mb=STAGE_B_WORKER_RSS_ANON_LIMIT_MB,
        )
    )
    cache = verify_cache if verify_cache is not None else VerificationCache()

    workers: List[PersistentLeanInfoTreeWorker] = []
    try:
        w0 = factory()
        w0.ensure_started()
        workers.append(w0)

        for w_idx in range(1, eff_workers):
            if mem_available_mb is not None:
                avail_now = (
                    float(mem_available_mb)
                    - SHARED_OLEAN_BASE_RAM_MB
                    - (w_idx - 1) * PER_WORKER_MARGINAL_RAM_MB
                )
            else:
                avail_now = get_host_mem_available_mb()
            if avail_now < MIN_RAM_DURING_SPAWN_MB:
                print(
                    f"[Turn {turn} Stage B] MemAvailable={avail_now:.0f} MiB < {MIN_RAM_DURING_SPAWN_MB:.0f} MiB "
                    f"before spawning worker {w_idx}; continuing with {len(workers)} worker(s).",
                    flush=True,
                )
                break
            try:
                w_extra = factory()
                w_extra.ensure_started()
                workers.append(w_extra)
            except Exception as exc:
                print(
                    f"[Turn {turn} Stage B] Lean worker {w_idx} failed to spawn ({exc}); "
                    f"continuing with {len(workers)} worker(s).",
                    flush=True,
                )
                break

        actual_workers = len(workers)
        print(
            f"[Turn {turn} Stage B] Active Lean workers={actual_workers} "
            f"(rss_limit={STAGE_B_WORKER_RSS_LIMIT_MB:.0f} MB, "
            f"rss_anon_limit={STAGE_B_WORKER_RSS_ANON_LIMIT_MB:.0f} MB, jobs={len(lean_jobs)})",
            flush=True,
        )

        results_by_idx: List[Optional[Dict[str, Any]]] = [None] * len(lean_jobs)
        if actual_workers == 1:
            for idx, (it, arm, grec, ctx) in enumerate(lean_jobs):
                vrec = verify_item_arm_stage_b(
                    workers[0], it, arm, grec, ctx, turn, verify_cache=cache
                )
                results_by_idx[idx] = vrec
                if on_result is not None:
                    on_result(vrec)
        else:
            job_q: queue.Queue[Optional[Tuple[int, Dict[str, Any], str, Dict[str, Any], ArmContext]]] = queue.Queue()
            for idx, (it, arm, grec, ctx) in enumerate(lean_jobs):
                job_q.put((idx, it, arm, grec, ctx))
            for _ in workers:
                job_q.put(None)

            write_lock = threading.Lock()

            def _worker_loop(worker: PersistentLeanInfoTreeWorker) -> None:
                while True:
                    entry = job_q.get()
                    try:
                        if entry is None:
                            return
                        idx, it, arm, grec, ctx = entry
                        vrec = verify_item_arm_stage_b(
                            worker, it, arm, grec, ctx, turn, verify_cache=cache
                        )
                        results_by_idx[idx] = vrec
                        if on_result is not None:
                            with write_lock:
                                on_result(vrec)
                    finally:
                        job_q.task_done()

            with ThreadPoolExecutor(max_workers=actual_workers) as pool:
                futs = [pool.submit(_worker_loop, w) for w in workers]
                for fut in futs:
                    fut.result()

        print(
            f"[Turn {turn} Stage B] C3 sha256 cache hits={cache.hits} misses={cache.misses} entries={len(cache)}",
            flush=True,
        )
        return [r for r in results_by_idx if r is not None], actual_workers
    finally:
        for w in workers:
            try:
                w.close()
            except Exception:
                pass
        if workers:
            print(f"[Turn {turn} Stage B] Closed {len(workers)} Lean worker(s) cleanly.", flush=True)


def load_jsonl_map(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Load `(uuid, arm) -> row` from a JSONL file, ignoring blank/corrupted trailing lines."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for idx, raw_ln in enumerate(lines):
        ln = raw_ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                print(
                    f"[WARN] Ignoring truncated trailing JSONL line in {path}",
                    flush=True,
                )
                break
            raise
        out[(rec["uuid"], rec["arm"])] = rec
    return out


def _update_turn_state_from_maps(
    items: Sequence[Dict[str, Any]],
    active_arms: Sequence[str],
    turn: int,
    gen_map: Dict[Tuple[str, str], Dict[str, Any]],
    ver_map: Dict[Tuple[str, str], Dict[str, Any]],
    solved: Dict[Tuple[str, str], int],
    histories: Dict[Tuple[str, str], List[Tuple[str, str]]],
    uncompacted_uids: Dict[str, List[str]],
    oom_min_tokens: Dict[Tuple[str, str], int],
) -> None:
    """Update cumulative `solved`, `histories`, `uncompacted_uids`, and `oom_min_tokens` after Turn `turn`."""
    for it in items:
        uid = it["uuid"]
        for arm in active_arms:
            key = (uid, arm)
            grec = gen_map.get(key)
            if grec and grec.get("oom"):
                ptoks = int(grec.get("prompt_tokens", 0))
                if ptoks > 0:
                    oom_min_tokens[key] = min(oom_min_tokens.get(key, 10**9), ptoks)

            if key in solved:
                continue
            vrec = ver_map.get(key)
            if not vrec:
                continue

            if arm == "Graph_RePrompt":
                for new_uid in vrec.get("newly_uncompacted_uids") or []:
                    if new_uid not in uncompacted_uids[uid]:
                        uncompacted_uids[uid].append(new_uid)

            if vrec.get("pass4"):
                solved[key] = turn
            elif vrec.get("cand_results"):
                cr0 = vrec["cand_results"][0]
                histories[key].append(
                    (
                        cr0.get("tactics", ""),
                        cr0.get("first_error") or "proof did not close goal",
                    )
                )
            elif vrec.get("oom"):
                histories[key].append(("", "CUDA OutOfMemoryError on prompt"))


def reconstruct_resume_state(
    items: Sequence[Dict[str, Any]],
    active_arms: Sequence[str],
    out_dir: Path,
    max_turns: int,
) -> Dict[str, Any]:
    """Reconstruct complete multi-turn state from `turn*_gen.jsonl` and `turn*_ver.jsonl`."""
    solved: Dict[Tuple[str, str], int] = {}
    histories: Dict[Tuple[str, str], List[Tuple[str, str]]] = {
        (it["uuid"], arm): [] for it in items for arm in active_arms
    }
    uncompacted_uids: Dict[str, List[str]] = {it["uuid"]: [] for it in items}
    oom_min_tokens: Dict[Tuple[str, str], int] = {}
    all_turn_gen: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    all_turn_ver: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {}

    for turn in range(1, max_turns + 1):
        gmap = load_jsonl_map(out_dir / f"turn{turn}_gen.jsonl")
        vmap = load_jsonl_map(out_dir / f"turn{turn}_ver.jsonl")
        all_turn_gen[turn] = gmap
        all_turn_ver[turn] = vmap
        _update_turn_state_from_maps(
            items=items,
            active_arms=active_arms,
            turn=turn,
            gen_map=gmap,
            ver_map=vmap,
            solved=solved,
            histories=histories,
            uncompacted_uids=uncompacted_uids,
            oom_min_tokens=oom_min_tokens,
        )

    effective_lean_workers_by_turn: Dict[str, int] = {}
    meta_path = out_dir / "stage_b_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            effective_lean_workers_by_turn = dict(
                meta.get("effective_lean_workers_by_turn", {})
            )
        except Exception:
            pass

    return {
        "solved": solved,
        "histories": histories,
        "uncompacted_uids": uncompacted_uids,
        "oom_min_tokens": oom_min_tokens,
        "all_turn_gen": all_turn_gen,
        "all_turn_ver": all_turn_ver,
        "effective_lean_workers_by_turn": effective_lean_workers_by_turn,
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b) * scale."""
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    n = len(arr_a)
    if n == 0 or len(arr_b) != n:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": int(n)}

    diffs = (arr_a - arr_b) * float(scale)
    obs_mean = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": round(obs_mean, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n": int(n),
    }


def exact_mcnemar_test(
    wins_a: Sequence[bool | int],
    wins_b: Sequence[bool | int],
) -> Dict[str, Any]:
    """Exact two-sided McNemar test using `scipy.stats.binomtest` on discordant pairs."""
    a = np.asarray(wins_a, dtype=bool)
    b = np.asarray(wins_b, dtype=bool)
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(n10, n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_both_pass": int(np.sum(a & b)),
        "n_a_only": n10,
        "n_b_only": n01,
        "n_both_fail": int(np.sum((~a) & (~b))),
        "n_discordant": n_disc,
        "p_value": round(p_val, 8),
    }


def wilcoxon_signed_rank_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired continuous/ordinal arrays."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    nonzero = int(np.sum(diff != 0))
    if len(diff) == 0 or nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_nonzero": nonzero,
            "mean_diff": round(float(np.mean(diff)) if len(diff) else 0.0, 4),
        }
    res = stats.wilcoxon(a, b, alternative="two-sided")
    return {
        "statistic": round(float(res.statistic), 4),
        "p_value": round(float(res.pvalue), 8),
        "n_nonzero": nonzero,
        "mean_diff": round(float(np.mean(diff)), 4),
    }


def _empty_taxonomy_counts() -> Dict[str, int]:
    return {k: 0 for k in ERROR_TAXONOMY_KEYS}


def _finalize_taxonomy(counts: Dict[str, int], denom: int) -> Dict[str, Any]:
    return {
        "total": int(denom),
        "counts": dict(counts),
        "pcts": {
            k: round(100.0 * counts[k] / max(1, denom), 4)
            for k in ERROR_TAXONOMY_KEYS
        },
    }


def _percentile_sorted(sorted_vals: Sequence[int | float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return float(sorted_vals[idx])


def _median_sorted(sorted_vals: Sequence[int | float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def _compute_cohort_arm_summary(
    cohort_items: Sequence[Dict[str, Any]],
    arm: str,
    all_turn_gen: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    all_turn_ver: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int,
    k_samples: int,
) -> Dict[str, Any]:
    n_items = len(cohort_items)
    solved_p1: Set[str] = set()
    solved_p4: Set[str] = set()
    oom_unique_uuids: Set[str] = set()
    oom_turn_events = 0
    active_turn_rows = 0

    all_prompt_toks: List[int] = []
    all_peak_vrams: List[float] = []
    total_gpu_ms = 0.0
    total_lean_ms = 0.0
    sorry_contagion_slots = 0
    stub_refill_slots = 0
    total_candidate_slots = 0

    agg_slot_counts = _empty_taxonomy_counts()
    agg_s0_counts = _empty_taxonomy_counts()

    passthrough_count = 0
    folded_count = 0
    tier1_compacted_count = 0
    tail_hard_capped_count = 0
    comments_stripped_count = 0
    uncompaction_triggers = 0
    uncomp_trigger_turn_by_uid: Dict[str, int] = {}
    pass4_turn_by_uid: Dict[str, int] = {}

    turns_out: Dict[str, Any] = {}
    for turn in range(1, max_turns + 1):
        gmap = all_turn_gen.get(turn, {})
        vmap = all_turn_ver.get(turn, {})

        turn_toks: List[int] = []
        turn_ooms = 0
        turn_active = 0
        turn_p1 = 0
        turn_p4 = 0
        turn_slot_counts = _empty_taxonomy_counts()
        turn_s0_counts = _empty_taxonomy_counts()

        for it in cohort_items:
            uid = it["uuid"]
            key = (uid, arm)
            grec = gmap.get(key)
            vrec = vmap.get(key)
            if grec is not None:
                turn_active += 1
                active_turn_rows += 1
                pt = int(grec.get("prompt_tokens", 0))
                turn_toks.append(pt)
                all_prompt_toks.append(pt)
                total_gpu_ms += float(grec.get("gpu_ms", 0.0))
                if not grec.get("oom"):
                    pv = float(grec.get("peak_vram_mb", 0.0))
                    if pv > 0.0:
                        all_peak_vrams.append(pv)
                else:
                    turn_ooms += 1
                    oom_turn_events += 1
                    oom_unique_uuids.add(uid)

                mode = grec.get("mode", "")
                if mode == "passthrough_full":
                    passthrough_count += 1
                if grec.get("folded_uids"):
                    folded_count += 1
                if grec.get("compacted_uids"):
                    tier1_compacted_count += 1
                if grec.get("tail_hard_capped"):
                    tail_hard_capped_count += 1
                if grec.get("comments_stripped"):
                    comments_stripped_count += 1

                total_candidate_slots += k_samples
                if grec.get("oom"):
                    turn_slot_counts["oom"] += k_samples
                    agg_slot_counts["oom"] += k_samples
                    turn_s0_counts["oom"] += 1
                    agg_s0_counts["oom"] += 1

            if vrec is not None:
                total_lean_ms += float(vrec.get("lean_ms_total", 0.0))
                if vrec.get("uncompaction_triggered"):
                    uncompaction_triggers += 1
                    if uid not in uncomp_trigger_turn_by_uid:
                        uncomp_trigger_turn_by_uid[uid] = turn

                if vrec.get("pass1"):
                    turn_p1 += 1
                    solved_p1.add(uid)
                if vrec.get("pass4"):
                    turn_p4 += 1
                    solved_p4.add(uid)
                    if uid not in pass4_turn_by_uid:
                        pass4_turn_by_uid[uid] = turn

                if not vrec.get("oom"):
                    cands = list(vrec.get("cand_results") or [])
                    if cands:
                        s0_cat = cands[0].get("error_category", "timeout_or_other")
                        if s0_cat not in turn_s0_counts:
                            s0_cat = "timeout_or_other"
                        turn_s0_counts[s0_cat] += 1
                        agg_s0_counts[s0_cat] += 1
                    elif grec is not None:
                        turn_s0_counts["timeout_or_other"] += 1
                        agg_s0_counts["timeout_or_other"] += 1

                    for slot_idx in range(k_samples):
                        if slot_idx < len(cands):
                            cr = cands[slot_idx]
                            if cr.get("sorry_contagion"):
                                sorry_contagion_slots += 1
                            if cr.get("stub_refill"):
                                stub_refill_slots += 1
                            cat = cr.get("error_category", "timeout_or_other")
                            if cat not in turn_slot_counts:
                                cat = "timeout_or_other"
                        else:
                            cat = "timeout_or_other"
                        turn_slot_counts[cat] += 1
                        agg_slot_counts[cat] += 1

        turn_toks_sorted = sorted(turn_toks)
        turns_out[f"turn_{turn}"] = {
            "active_items": turn_active,
            "oom_count": turn_ooms,
            "oom_pct": round(100.0 * turn_ooms / max(1, turn_active), 2),
            "mean_prompt_tokens": round(sum(turn_toks) / max(1, len(turn_toks)), 2),
            "median_prompt_tokens": round(_median_sorted(turn_toks_sorted), 2),
            "p90_prompt_tokens": round(_percentile_sorted(turn_toks_sorted, 0.90), 2),
            "max_prompt_tokens": max(turn_toks_sorted) if turn_toks_sorted else 0,
            "total_prompt_tokens": sum(turn_toks),
            "turn_pass1_count": turn_p1,
            "turn_pass1_pct": round(100.0 * turn_p1 / max(1, n_items), 2),
            "turn_pass4_count": turn_p4,
            "turn_pass4_pct": round(100.0 * turn_p4 / max(1, n_items), 2),
            "cum_pass1_count": len(solved_p1),
            "cum_pass1_pct": round(100.0 * len(solved_p1) / max(1, n_items), 2),
            "cum_pass4_count": len(solved_p4),
            "cum_pass4_pct": round(100.0 * len(solved_p4) / max(1, n_items), 2),
            "taxonomy_candidate_slots": _finalize_taxonomy(
                turn_slot_counts, turn_active * k_samples
            ),
            "taxonomy_greedy_s0": _finalize_taxonomy(turn_s0_counts, turn_active),
        }

    uncompaction_rescued_uuids = sorted(
        uid
        for uid, trig_t in uncomp_trigger_turn_by_uid.items()
        if uid in pass4_turn_by_uid and pass4_turn_by_uid[uid] > trig_t
    )
    all_toks_sorted = sorted(all_prompt_toks)

    out: Dict[str, Any] = {
        "n_items": n_items,
        "turns": turns_out,
    }
    for t in range(1, max_turns + 1):
        out[f"turn{t}_pass1_pct"] = turns_out.get(f"turn_{t}", {}).get("cum_pass1_pct", 0.0)
        out[f"turn{t}_pass4_pct"] = turns_out.get(f"turn_{t}", {}).get("cum_pass4_pct", 0.0)

    out.update(
        {
            "final_pass1_count": len(solved_p1),
            "final_pass1_pct": round(100.0 * len(solved_p1) / max(1, n_items), 2),
            "final_pass4_count": len(solved_p4),
            "final_pass4_pct": round(100.0 * len(solved_p4) / max(1, n_items), 2),
            "oom_count": len(oom_unique_uuids),
            "oom_pct": round(100.0 * len(oom_unique_uuids) / max(1, n_items), 2),
            "oom_turn_events": oom_turn_events,
            "oom_turn_event_pct": round(100.0 * oom_turn_events / max(1, active_turn_rows), 2),
            "active_turn_rows": active_turn_rows,
            "mean_prompt_tokens": round(sum(all_prompt_toks) / max(1, len(all_prompt_toks)), 2),
            "median_prompt_tokens": round(_median_sorted(all_toks_sorted), 2),
            "p90_prompt_tokens": round(_percentile_sorted(all_toks_sorted, 0.90), 2),
            "max_prompt_tokens": max(all_toks_sorted) if all_toks_sorted else 0,
            "total_prompt_tokens": sum(all_prompt_toks),
            "mean_peak_vram_mb": round(sum(all_peak_vrams) / max(1, len(all_peak_vrams)), 2),
            "max_peak_vram_mb": round(max(all_peak_vrams) if all_peak_vrams else 0.0, 2),
            "total_gpu_sec": round(total_gpu_ms / 1000.0, 2),
            "total_lean_sec": round(total_lean_ms / 1000.0, 2),
            "sorry_contagion_slots": sorry_contagion_slots,
            "sorry_contagion_pct": round(
                100.0 * sorry_contagion_slots / max(1, total_candidate_slots), 2
            ),
            "stub_refill_slots": stub_refill_slots,
            "stub_refill_pct": round(
                100.0 * stub_refill_slots / max(1, total_candidate_slots), 2
            ),
            "taxonomy_candidate_slots": _finalize_taxonomy(
                agg_slot_counts, total_candidate_slots
            ),
            "taxonomy_greedy_s0": _finalize_taxonomy(agg_s0_counts, active_turn_rows),
            "telemetry": {
                "passthrough_count": passthrough_count,
                "folded_count": folded_count,
                "tier1_compacted_count": tier1_compacted_count,
                "tail_hard_capped_count": tail_hard_capped_count,
                "comments_stripped_count": comments_stripped_count,
                "uncompaction_triggers": uncompaction_triggers,
                "uncompaction_rescued_count": len(uncompaction_rescued_uuids),
                "uncompaction_rescued_uuids": uncompaction_rescued_uuids,
            },
        }
    )
    return out


def aggregate_eval_summary(
    items: Sequence[Dict[str, Any]],
    active_arms: Sequence[str],
    all_turn_gen: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    all_turn_ver: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int = 2,
    k_samples: int = 4,
    budget_tokens: int = 3200,
    prepared_path: Optional[str] = None,
    slice_metadata: Optional[Dict[str, Any]] = None,
    effective_lean_workers_by_turn: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate stratified metrics, error taxonomy, Graph_RePrompt telemetry, and statistical tests."""
    t1_gen = all_turn_gen.get(1, {})
    per_item_list: List[Dict[str, Any]] = []
    per_item_by_uuid: Dict[str, Dict[str, Any]] = {}

    for it in items:
        uid = it["uuid"]
        fh_t1 = t1_gen.get((uid, "Full_History"))
        if fh_t1 is not None:
            t1_full_toks = int(fh_t1["prompt_tokens"])
        else:
            any_t1 = next((t1_gen[(uid, a)] for a in active_arms if (uid, a) in t1_gen), None)
            t1_full_toks = (
                int(any_t1["prompt_tokens"]) if any_t1 else int(it.get("partial_tokens", 0))
            )
        length_regime = "L_le_3200" if t1_full_toks <= budget_tokens else "L_gt_3200"

        arms_item: Dict[str, Any] = {}
        for arm in active_arms:
            key = (uid, arm)
            solved_p1_turn: Optional[int] = None
            solved_p4_turn: Optional[int] = None
            oom_any = False
            toks_seq: List[int] = []
            uncomp_trig_turns: List[int] = []
            for turn in range(1, max_turns + 1):
                grec = all_turn_gen.get(turn, {}).get(key)
                vrec = all_turn_ver.get(turn, {}).get(key)
                if grec is not None:
                    toks_seq.append(int(grec.get("prompt_tokens", 0)))
                    if grec.get("oom"):
                        oom_any = True
                if vrec is not None:
                    if vrec.get("uncompaction_triggered"):
                        uncomp_trig_turns.append(turn)
                    if vrec.get("pass1") and solved_p1_turn is None:
                        solved_p1_turn = turn
                    if vrec.get("pass4") and solved_p4_turn is None:
                        solved_p4_turn = turn

            uncomp_rescued = bool(
                uncomp_trig_turns
                and solved_p4_turn is not None
                and solved_p4_turn > min(uncomp_trig_turns)
            )
            arms_item[arm] = {
                "turn1_prompt_tokens": toks_seq[0] if toks_seq else 0,
                "per_item_mean_prompt_tokens": round(sum(toks_seq) / max(1, len(toks_seq)), 2),
                "final_pass1": solved_p1_turn is not None,
                "final_pass4": solved_p4_turn is not None,
                "solved_turn_pass1": solved_p1_turn,
                "solved_turn_pass4": solved_p4_turn,
                "turn_to_solve": solved_p4_turn if solved_p4_turn is not None else (max_turns + 1),
                "oom_any": oom_any,
                "uncompaction_triggered_turns": uncomp_trig_turns,
                "uncompaction_rescued": uncomp_rescued,
            }

        row = {
            "uuid": uid,
            "bucket": it.get("bucket", it.get("stratum", "")),
            "stratum": _item_stratum(it),
            "dataset_source": it.get("dataset_source", ""),
            "raw_full_tokens": int(it.get("raw_full_tokens", 0)),
            "partial_tokens": int(it.get("partial_tokens", 0)),
            "turn1_full_prompt_tokens": t1_full_toks,
            "length_regime": length_regime,
            "arms": arms_item,
        }
        per_item_list.append(row)
        per_item_by_uuid[uid] = row

    cohorts: Dict[str, List[Dict[str, Any]]] = {
        "overall": list(items),
        "numinamath": [
            it for it in items if it.get("dataset_source") != "proofnet_lean4_test"
        ],
        "1.5k_2.5k": [it for it in items if _item_stratum(it) == "1.5k_2.5k"],
        "2.5k_4.0k": [it for it in items if _item_stratum(it) == "2.5k_4.0k"],
        "gt_4.0k": [it for it in items if _item_stratum(it) == "gt_4.0k"],
        "proofnet_probe": [it for it in items if _item_stratum(it) == "proofnet_probe"],
        "L_le_3200": [
            it for it in items if per_item_by_uuid[it["uuid"]]["length_regime"] == "L_le_3200"
        ],
        "L_gt_3200": [
            it for it in items if per_item_by_uuid[it["uuid"]]["length_regime"] == "L_gt_3200"
        ],
    }

    stratified: Dict[str, Any] = {}
    for cohort_name, cohort_items in cohorts.items():
        cohort_arms: Dict[str, Any] = {}
        for arm in active_arms:
            cohort_arms[arm] = _compute_cohort_arm_summary(
                cohort_items=cohort_items,
                arm=arm,
                all_turn_gen=all_turn_gen,
                all_turn_ver=all_turn_ver,
                max_turns=max_turns,
                k_samples=k_samples,
            )

        pairwise: Dict[str, Any] = {}
        if "Graph_RePrompt" in active_arms and cohort_items:
            g_rows = [per_item_by_uuid[it["uuid"]]["arms"]["Graph_RePrompt"] for it in cohort_items]
            g_p1 = [1 if r["final_pass1"] else 0 for r in g_rows]
            g_p4 = [1 if r["final_pass4"] else 0 for r in g_rows]
            g_t1_tok = [float(r["turn1_prompt_tokens"]) for r in g_rows]
            g_mean_tok = [float(r["per_item_mean_prompt_tokens"]) for r in g_rows]
            g_tts = [float(r["turn_to_solve"]) for r in g_rows]

            for base_arm in BASELINES:
                if base_arm not in active_arms:
                    continue
                b_rows = [per_item_by_uuid[it["uuid"]]["arms"][base_arm] for it in cohort_items]
                b_p1 = [1 if r["final_pass1"] else 0 for r in b_rows]
                b_p4 = [1 if r["final_pass4"] else 0 for r in b_rows]
                b_t1_tok = [float(r["turn1_prompt_tokens"]) for r in b_rows]
                b_mean_tok = [float(r["per_item_mean_prompt_tokens"]) for r in b_rows]
                b_tts = [float(r["turn_to_solve"]) for r in b_rows]

                pairwise[f"Graph_RePrompt_vs_{base_arm}"] = {
                    "n_items": len(cohort_items),
                    "bootstrap_delta_pass1_pct": paired_bootstrap_ci(
                        g_p1, b_p1, n_boot=1000, seed=42, scale=100.0
                    ),
                    "bootstrap_delta_pass4_pct": paired_bootstrap_ci(
                        g_p4, b_p4, n_boot=1000, seed=42, scale=100.0
                    ),
                    "bootstrap_delta_turn1_prompt_tokens": paired_bootstrap_ci(
                        g_t1_tok, b_t1_tok, n_boot=1000, seed=42, scale=1.0
                    ),
                    "bootstrap_delta_mean_prompt_tokens": paired_bootstrap_ci(
                        g_mean_tok, b_mean_tok, n_boot=1000, seed=42, scale=1.0
                    ),
                    "mcnemar_pass1": exact_mcnemar_test(g_p1, b_p1),
                    "mcnemar_pass4": exact_mcnemar_test(g_p4, b_p4),
                    "wilcoxon_turn1_prompt_tokens": wilcoxon_signed_rank_test(g_t1_tok, b_t1_tok),
                    "wilcoxon_mean_prompt_tokens": wilcoxon_signed_rank_test(g_mean_tok, b_mean_tok),
                    "wilcoxon_turn_to_solve": wilcoxon_signed_rank_test(g_tts, b_tts),
                }

        stratified[cohort_name] = {
            "n_items": len(cohort_items),
            "arms": cohort_arms,
            "pairwise_vs_graph_reprompt": pairwise,
        }

    # Turn completeness audit
    turn_completeness: Dict[str, Any] = {}
    prev_unsolved = len(items) * len(active_arms)
    for turn in range(1, max_turns + 1):
        g_n = sum(
            1
            for it in items
            for arm in active_arms
            if (it["uuid"], arm) in all_turn_gen.get(turn, {})
        )
        v_n = sum(
            1
            for it in items
            for arm in active_arms
            if (it["uuid"], arm) in all_turn_ver.get(turn, {})
        )
        solved_this_turn = sum(
            1
            for it in items
            for arm in active_arms
            if all_turn_ver.get(turn, {}).get((it["uuid"], arm), {}).get("pass4", False)
        )
        turn_completeness[f"turn_{turn}"] = {
            "expected_rows": prev_unsolved,
            "gen_rows": g_n,
            "ver_rows": v_n,
            "complete": (g_n == prev_unsolved and v_n == prev_unsolved),
        }
        prev_unsolved = max(0, prev_unsolved - solved_this_turn)

    default_slice_meta = slice_metadata or {
        "slice_spec": DEFAULT_SLICE_SPEC,
        "selection_rule": "first_k_in_prepared_manifest_order",
        "limit": None,
        "n_selected": len(items),
        "stratum_counts": {
            st: len(cohorts[st]) for st in ("1.5k_2.5k", "2.5k_4.0k", "gt_4.0k", "proofnet_probe")
        },
        "selected_uuids": [it["uuid"] for it in items],
    }

    summary: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prepared_path": prepared_path or str(DEFAULT_PREPARED_PATH),
        "model": "Goedel-LM/Goedel-Prover-V2-8B",
        "lean_toolchain": "leanprover/lean4:v4.15.0",
        "n_items": len(items),
        "max_turns": max_turns,
        "k_samples": k_samples,
        "budget_tokens": budget_tokens,
        "arms_order": list(active_arms),
        "error_taxonomy_keys": list(ERROR_TAXONOMY_KEYS),
        "slice_metadata": default_slice_meta,
        "effective_lean_workers_by_turn": dict(effective_lean_workers_by_turn or {}),
        "turn_completeness": turn_completeness,
        "arms": stratified["overall"]["arms"],
        "pairwise_vs_graph_reprompt": stratified["overall"]["pairwise_vs_graph_reprompt"],
        "stratified": stratified,
    }
    per_item_payload: Dict[str, Any] = {
        "created_at": summary["created_at"],
        "n_items": len(items),
        "max_turns": max_turns,
        "k_samples": k_samples,
        "budget_tokens": budget_tokens,
        "arms_order": list(active_arms),
        "slice_metadata": default_slice_meta,
        "items": per_item_list,
    }
    return summary, per_item_payload


def _parse_arms_arg(arms_str: Optional[str]) -> Tuple[str, ...]:
    if not arms_str:
        return ARMS
    requested = [a.strip() for a in arms_str.split(",") if a.strip()]
    for a in requested:
        if a not in ARMS:
            raise ValueError(f"Invalid arm '{a}'; valid arms are {ARMS}")
    return tuple(a for a in ARMS if a in requested)


def _parse_turns_arg(turns_str: Optional[str], max_turns: int) -> List[int]:
    if not turns_str:
        return list(range(1, max_turns + 1))
    turns = sorted({int(t.strip()) for t in turns_str.split(",") if t.strip()})
    for t in turns:
        if t < 1 or t > max_turns:
            raise ValueError(f"Turn {t} out of range 1..{max_turns}")
    return turns


def run_vram_probe(
    out_dir: Path = DEFAULT_OUT_DIR,
    lengths: Sequence[int] = (1500, 3200, 4200, 5000, 6000, 8000),
    gen_tokens: int = 64,
    k_samples: int = 4,
) -> Dict[str, Any]:
    """2-minute Goedel-Prover-V2-8B NF4 GPU VRAM/OOM boundary & throughput probe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = find_model_snapshot()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    stop_criteria = build_stop_criteria(tokenizer)

    probe_rows: List[Dict[str, Any]] = []
    try:
        filler_unit = "  have h_step : a + 1 ≥ 1 := by\n    omega\n"
        for target_len in lengths:
            # Build a realistic Lean prompt and trim/pad input_ids to exact `target_len`
            stmt_only = "import Mathlib\n\ntheorem vram_probe (a : ℕ) : a ≥ 0 := by\n  sorry\n"
            user_msg = f"Complete the following Lean 4 code:\n\n```lean4\n{stmt_only.rstrip()}\n```"
            rep_count = max(8, target_len // 10)
            arm_prefix = (
                "import Mathlib\n\ntheorem vram_probe (a : ℕ) : a ≥ 0 := by\n"
                + (filler_unit * rep_count)
            )
            prompt_str = format_prefill_prompt(tokenizer, user_msg, arm_prefix)
            enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
            ids = enc["input_ids"]
            if ids.shape[1] > target_len:
                ids = ids[:, :target_len]
            elif ids.shape[1] < target_len:
                pad_n = target_len - int(ids.shape[1])
                pad_tok = int(tokenizer.encode(" ", add_special_tokens=False)[0])
                pad_tensor = torch.full((1, pad_n), pad_tok, dtype=ids.dtype)
                ids = torch.cat([ids, pad_tensor], dim=1)
            attn = torch.ones_like(ids)
            actual_len = int(ids.shape[1])
            inputs = {
                "input_ids": ids.to(model.device),
                "attention_mask": attn.to(model.device),
            }

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)
                torch.cuda.synchronize()

            oom_flag = False
            prefill_ms = 0.0
            decode_tok_s = 0.0
            generated_total = 0
            prefix_cache = DynamicCache()
            try:
                prefix_len = actual_len - 1
                with torch.no_grad():
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_pre0 = time.monotonic()
                    pre_out = model(
                        input_ids=inputs["input_ids"][:, :prefix_len],
                        attention_mask=inputs["attention_mask"][:, :prefix_len],
                        past_key_values=prefix_cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    del pre_out
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    prefill_ms = (time.monotonic() - t_pre0) * 1000.0

                    t_dec0 = time.monotonic()
                    for s_idx in range(k_samples):
                        extra = prefix_cache.get_seq_length() - prefix_len
                        if extra > 0:
                            prefix_cache.crop(-extra)
                        if s_idx == 0:
                            out_seq = model.generate(
                                **inputs,
                                past_key_values=prefix_cache,
                                use_cache=True,
                                max_new_tokens=gen_tokens,
                                do_sample=False,
                                stopping_criteria=stop_criteria,
                                tokenizer=tokenizer,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                            )
                        else:
                            torch.manual_seed(42 + 1000 + s_idx)
                            out_seq = model.generate(
                                **inputs,
                                past_key_values=prefix_cache,
                                use_cache=True,
                                max_new_tokens=gen_tokens,
                                do_sample=True,
                                temperature=0.6,
                                top_p=0.95,
                                stopping_criteria=stop_criteria,
                                tokenizer=tokenizer,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                            )
                        generated_total += int(out_seq.shape[1] - actual_len)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dec_sec = max(1e-6, time.monotonic() - t_dec0)
                    decode_tok_s = generated_total / dec_sec
            except torch.cuda.OutOfMemoryError:
                oom_flag = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                del prefix_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024.0 ** 2)
            else:
                peak_vram_mb = 0.0

            row = {
                "L": int(target_len),
                "actual_prompt_tokens": actual_len,
                "peak_vram_mb": round(peak_vram_mb, 2),
                "prefill_ms": round(prefill_ms, 2),
                "decode_tok_s": round(decode_tok_s, 2),
                "generated_tokens": int(generated_total),
                "oom": oom_flag,
            }
            probe_rows.append(row)
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": "Goedel-LM/Goedel-Prover-V2-8B",
        "quantization": "nf4_4bit_double_quant_bfloat16",
        "k_samples": k_samples,
        "max_new_tokens": gen_tokens,
        "results": probe_rows,
    }
    probe_path = out_dir / "goedel8b_vram_probe.json"
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\n=== Goedel-Prover-V2-8B NF4 VRAM/OOM Probe ===", flush=True)
    print(f"{'L':>6} | {'Actual':>6} | {'PeakVRAM(MB)':>12} | {'Prefill(ms)':>11} | {'Dec(tok/s)':>10} | {'OOM':>5}", flush=True)
    print("-" * 66, flush=True)
    for r in probe_rows:
        print(
            f"{r['L']:>6} | {r['actual_prompt_tokens']:>6} | {r['peak_vram_mb']:>12.1f} | "
            f"{r['prefill_ms']:>11.1f} | {r['decode_tok_s']:>10.2f} | {str(r['oom']):>5}",
            flush=True,
        )
    print(f"Saved VRAM probe to {probe_path}", flush=True)
    return payload


def run_full_5way_eval(
    prepared_path: Path = DEFAULT_PREPARED_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    slice_spec: str = DEFAULT_SLICE_SPEC,
    summary_prefix: Optional[str] = None,
    arms: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    max_turns: int = 2,
    turns: Optional[Sequence[int]] = None,
    k_samples: int = 4,
    max_new_tokens: int = 384,
    budget_tokens: int = 3200,
    trigger_threshold: Optional[int] = None,
    lean_workers: int = 6,
    verify_cache_parity: bool = False,
    resume: bool = True,
    summary_only: bool = False,
) -> Dict[str, Any]:
    """Execute or resume the 5-Way evaluation with strict Stage-A/Stage-B isolation."""
    eff_trigger = trigger_threshold if trigger_threshold is not None else budget_tokens
    active_arms = tuple(arms) if arms else ARMS
    selected_turns = sorted(set(turns)) if turns else list(range(1, max_turns + 1))

    with open(prepared_path, "r", encoding="utf-8") as f:
        prep_payload = json.load(f)
    items_all = prep_payload if isinstance(prep_payload, list) else prep_payload["items"]
    items, slice_meta = select_deterministic_slice(
        items_all=items_all,
        slice_spec=slice_spec,
        limit=limit,
    )
    assert len(items) > 0, f"No prepared items selected from {prepared_path}"

    art_prefix = resolve_artifact_prefix(
        slice_spec=slice_spec,
        n_items=len(items),
        summary_prefix=summary_prefix,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_record = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prepared_path": str(prepared_path),
        **slice_meta,
    }
    slice_path = out_dir / f"{art_prefix}_slice.json"
    with open(slice_path, "w", encoding="utf-8") as f:
        json.dump(slice_record, f, indent=2, ensure_ascii=False)

    if resume:
        state = reconstruct_resume_state(items, active_arms, out_dir, max_turns)
        solved = state["solved"]
        histories = state["histories"]
        uncompacted_uids = state["uncompacted_uids"]
        oom_min_tokens = state["oom_min_tokens"]
        all_turn_gen = state["all_turn_gen"]
        all_turn_ver = state["all_turn_ver"]
        effective_lean_workers_by_turn = state["effective_lean_workers_by_turn"]
    else:
        for turn in selected_turns:
            for suffix in ("gen", "ver"):
                p = out_dir / f"turn{turn}_{suffix}.jsonl"
                if p.exists():
                    p.unlink()
        solved = {}
        histories = {(it["uuid"], arm): [] for it in items for arm in active_arms}
        uncompacted_uids = {it["uuid"]: [] for it in items}
        oom_min_tokens = {}
        all_turn_gen = {t: {} for t in range(1, max_turns + 1)}
        all_turn_ver = {t: {} for t in range(1, max_turns + 1)}
        effective_lean_workers_by_turn = {}

    if summary_only:
        summary, per_item_payload = aggregate_eval_summary(
            items=items,
            active_arms=active_arms,
            all_turn_gen=all_turn_gen,
            all_turn_ver=all_turn_ver,
            max_turns=max_turns,
            k_samples=k_samples,
            budget_tokens=budget_tokens,
            prepared_path=str(prepared_path),
            slice_metadata=slice_meta,
            effective_lean_workers_by_turn=effective_lean_workers_by_turn,
        )
        with open(out_dir / f"{art_prefix}_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        with open(out_dir / f"{art_prefix}_per_item.json", "w", encoding="utf-8") as f:
            json.dump(per_item_payload, f, indent=2, ensure_ascii=False)
        return summary

    model_dir = find_model_snapshot()
    cpu_tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if cpu_tok.pad_token_id is None:
        cpu_tok.pad_token_id = cpu_tok.eos_token_id

    graph_mgr = AdaptiveGraphContextManager(
        trigger_threshold_tokens=eff_trigger,
        max_prompt_tokens=budget_tokens,
        min_body_tokens=45,
        keep_tail_tokens=250,
        stub_format="S0_BLOCK",
        max_overhead_tokens=1400,
        lambda_decay=0.35,
    )
    parity_checked = False

    try:
        for turn in selected_turns:
            gen_path = out_dir / f"turn{turn}_gen.jsonl"
            ver_path = out_dir / f"turn{turn}_ver.jsonl"
            existing_gen = all_turn_gen.setdefault(turn, {})
            existing_ver = all_turn_ver.setdefault(turn, {})

            passthrough_gen_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for (_, _), grec in existing_gen.items():
                if (
                    grec.get("mode") == "passthrough_full"
                    and not grec.get("folded_uids")
                    and not grec.get("compacted_uids")
                    and not grec.get("tail_hard_capped")
                    and not grec.get("comments_stripped")
                    and grec.get("prompt_sha256")
                ):
                    pt_key = (grec["uuid"], grec["prompt_sha256"])
                    if pt_key not in passthrough_gen_cache or not grec.get("reused_from_arm"):
                        passthrough_gen_cache[pt_key] = grec

            # ---- Stage A: GPU Generation ONLY (ZERO Lean workers alive) ----
            # Why Stage A/B separation: 8B NF4 weights + KV cache (~6.6-7.4 GiB VRAM)
            # and parallel Mathlib workers (~6 GiB RSS each) compete for host/WSL2 RAM.
            # Running all pending GPU generations first and freeing the model before
            # Stage B prevents cross-subsystem memory contention.
            pending_jobs: List[Tuple[Dict[str, Any], str]] = []
            for it in items:
                for arm in active_arms:
                    key = (it["uuid"], arm)
                    if key in solved or key in existing_gen:
                        continue
                    pending_jobs.append((it, arm))

            if pending_jobs:
                built_jobs: List[Tuple[Dict[str, Any], str, ArmContext]] = []
                need_gpu = False
                for it, arm in pending_jobs:
                    key = (it["uuid"], arm)
                    ctx = build_arm_prompt(
                        item=it,
                        arm=arm,
                        tokenizer=cpu_tok,
                        history=histories[key],
                        uncompacted_uids=uncompacted_uids[it["uuid"]],
                        budget_tokens=budget_tokens,
                        graph_manager=graph_mgr,
                        trigger_threshold=eff_trigger,
                    )
                    built_jobs.append((it, arm, ctx))
                    if not check_monotonic_oom(key, ctx.final_prompt_tokens, oom_min_tokens):
                        if not can_reuse_passthrough(arm, ctx, passthrough_gen_cache, it["uuid"]):
                            need_gpu = True

                model = None
                tokenizer = None
                stop_criteria = None
                if need_gpu:
                    print(
                        f"[Turn {turn} Stage A] Loading Goedel-Prover-V2-8B NF4 for {len(built_jobs)} pending jobs...",
                        flush=True,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.set_per_process_memory_fraction(0.95)
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    )
                    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                    if tokenizer.pad_token_id is None:
                        tokenizer.pad_token_id = tokenizer.eos_token_id
                    model = AutoModelForCausalLM.from_pretrained(
                        model_dir,
                        quantization_config=bnb_cfg,
                        device_map={"": 0},
                        torch_dtype=torch.bfloat16,
                        low_cpu_mem_usage=True,
                        local_files_only=True,
                    )
                    model.eval()
                    stop_criteria = build_stop_criteria(tokenizer)

                try:
                    with open(gen_path, "a", encoding="utf-8") as gf:
                        for it, arm, ctx in built_jobs:
                            uid = it["uuid"]
                            key = (uid, arm)

                            reused_src = can_reuse_passthrough(arm, ctx, passthrough_gen_cache, uid)
                            if reused_src is not None:
                                rec = {
                                    "turn": turn,
                                    "uuid": uid,
                                    "arm": arm,
                                    "prompt_tokens": ctx.final_prompt_tokens,
                                    "prompt_sha256": ctx.prompt_sha256,
                                    "reused_from_arm": reused_src["arm"],
                                    "oom": bool(reused_src["oom"]),
                                    "oom_inferred_monotonic": bool(
                                        reused_src.get("oom_inferred_monotonic", False)
                                    ),
                                    # Why `gpu_ms: 0.0`: marks deduplicated passthrough reuse
                                    # (standalone GPU totals must restore `reused_src["gpu_ms"]`).
                                    "gpu_ms": 0.0,
                                    "peak_vram_mb": reused_src["peak_vram_mb"],
                                    "completions": list(reused_src["completions"]),
                                    "gen_tokens": list(reused_src["gen_tokens"]),
                                    "sorry_contagion_flags": list(reused_src["sorry_contagion_flags"]),
                                    "mode": ctx.mode,
                                    "folded_uids": [],
                                    "compacted_uids": [],
                                    "tail_hard_capped": False,
                                    "comments_stripped": False,
                                    "uncompacted_uids_in": list(ctx.uncompacted_uids_in),
                                }
                                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                gf.flush()
                                existing_gen[key] = rec
                                print(
                                    f"  [T{turn}] {uid[:8]} {arm}: REUSED from {reused_src['arm']} "
                                    f"(tok={ctx.final_prompt_tokens}, sha={ctx.prompt_sha256[:8]})",
                                    flush=True,
                                )
                                continue

                            if check_monotonic_oom(key, ctx.final_prompt_tokens, oom_min_tokens):
                                rec = {
                                    "turn": turn,
                                    "uuid": uid,
                                    "arm": arm,
                                    "prompt_tokens": ctx.final_prompt_tokens,
                                    "prompt_sha256": ctx.prompt_sha256,
                                    "reused_from_arm": None,
                                    "oom": True,
                                    "oom_inferred_monotonic": True,
                                    # Why `gpu_ms: 0.0`: Turn 2 skipped via monotonic OOM fast-fail after
                                    # Turn 1 already crashed CUDA at `<= prompt_tokens` (`oom: True`).
                                    "gpu_ms": 0.0,
                                    "peak_vram_mb": 0.0,
                                    "completions": [],
                                    "gen_tokens": [],
                                    "sorry_contagion_flags": [],
                                    "mode": ctx.mode,
                                    "folded_uids": list(ctx.folded_uids),
                                    "compacted_uids": list(ctx.compacted_uids),
                                    "tail_hard_capped": bool(ctx.tail_hard_capped),
                                    "comments_stripped": bool(ctx.comments_stripped),
                                    "uncompacted_uids_in": list(ctx.uncompacted_uids_in),
                                }
                                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                gf.flush()
                                existing_gen[key] = rec
                                print(
                                    f"  [T{turn}] {uid[:8]} {arm}: MONOTONIC_OOM_SKIP (tok={ctx.final_prompt_tokens})",
                                    flush=True,
                                )
                                continue

                            assert model is not None and tokenizer is not None
                            inputs = tokenizer(
                                ctx.final_prompt,
                                return_tensors="pt",
                                add_special_tokens=False,
                            )
                            prompt_toks = int(inputs["input_ids"].shape[1])
                            inputs = {k: v.to(model.device) for k, v in inputs.items()}

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats(0)
                                torch.cuda.synchronize()

                            oom_flag = False
                            cands_raw: List[str] = []
                            gen_toks_list: List[int] = []
                            t0 = time.monotonic()
                            try:
                                with torch.no_grad():
                                    cands_raw, gen_toks_list, greedy_ids = generate_k_with_prefill_reuse(
                                        model=model,
                                        tokenizer=tokenizer,
                                        inputs=inputs,
                                        k_samples=k_samples,
                                        max_new_tokens=max_new_tokens,
                                        turn=turn,
                                        stopping_criteria=stop_criteria,
                                    )
                                    if verify_cache_parity and not parity_checked:
                                        parity_tokens = min(64, max_new_tokens)
                                        ref_out = model.generate(
                                            **inputs,
                                            max_new_tokens=parity_tokens,
                                            do_sample=False,
                                            stop_strings=["```"],
                                            tokenizer=tokenizer,
                                            pad_token_id=tokenizer.pad_token_id,
                                            eos_token_id=tokenizer.eos_token_id,
                                        )
                                        ref_ids = ref_out[0, prompt_toks : prompt_toks + parity_tokens].tolist()
                                        cached_ids = greedy_ids[: len(ref_ids)]
                                        assert cached_ids == ref_ids, (
                                            f"Cache parity mismatch! cached={cached_ids[:16]} ref={ref_ids[:16]}"
                                        )
                                        print(
                                            f"  [Cache Parity] EXACT MATCH ({len(ref_ids)}/{len(ref_ids)} tokens) on {uid[:8]} ({arm})",
                                            flush=True,
                                        )
                                        parity_checked = True
                            except torch.cuda.OutOfMemoryError:
                                oom_flag = True
                                cands_raw = []
                                gen_toks_list = []
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                                peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024.0 ** 2)
                            else:
                                peak_vram_mb = 0.0
                            gpu_ms = (time.monotonic() - t0) * 1000.0

                            if oom_flag:
                                oom_min_tokens[key] = min(oom_min_tokens.get(key, 10**9), prompt_toks)

                            rec = {
                                "turn": turn,
                                "uuid": uid,
                                "arm": arm,
                                "prompt_tokens": prompt_toks,
                                "prompt_sha256": ctx.prompt_sha256,
                                "reused_from_arm": None,
                                "oom": oom_flag,
                                "oom_inferred_monotonic": False,
                                "gpu_ms": round(gpu_ms, 2),
                                "peak_vram_mb": round(peak_vram_mb, 2),
                                "completions": cands_raw,
                                "gen_tokens": gen_toks_list,
                                "sorry_contagion_flags": [
                                    bool(SORRY_RE.search(c.split("```")[0])) for c in cands_raw
                                ],
                                "mode": ctx.mode,
                                "folded_uids": list(ctx.folded_uids),
                                "compacted_uids": list(ctx.compacted_uids),
                                "tail_hard_capped": bool(ctx.tail_hard_capped),
                                "comments_stripped": bool(ctx.comments_stripped),
                                "uncompacted_uids_in": list(ctx.uncompacted_uids_in),
                            }
                            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            gf.flush()
                            existing_gen[key] = rec

                            if (
                                ctx.mode == "passthrough_full"
                                and not ctx.folded_uids
                                and not ctx.compacted_uids
                                and not ctx.tail_hard_capped
                                and not ctx.comments_stripped
                            ):
                                passthrough_gen_cache[(uid, ctx.prompt_sha256)] = rec

                            print(
                                f"  [T{turn}] {uid[:8]} {arm}: tok={prompt_toks} mode={ctx.mode} "
                                f"oom={oom_flag} vram={peak_vram_mb:.0f}MB gpu={gpu_ms:.0f}ms",
                                flush=True,
                            )
                finally:
                    if model is not None:
                        del model
                    if tokenizer is not None:
                        del tokenizer
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()

            # ---- Stage B: Lean v4.15.0 Verification ONLY (GPU model MUST be unloaded) ----
            # Why unload GPU first: frees CUDA/pinned host buffers so multiple parallel
            # `PersistentLeanInfoTreeWorker` processes can verify candidates safely.
            pending_ver: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []
            for it in items:
                for arm in active_arms:
                    key = (it["uuid"], arm)
                    if key in solved or key in existing_ver:
                        continue
                    if key in existing_gen:
                        pending_ver.append((it, arm, existing_gen[key]))

            if pending_ver:
                oom_jobs: List[Tuple[Dict[str, Any], str]] = []
                reused_jobs: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []
                lean_jobs: List[Tuple[Dict[str, Any], str, Dict[str, Any], ArmContext]] = []

                planned_lean_keys: Set[Tuple[str, str]] = set()
                # First identify OOM vs potential Lean jobs so reused_jobs know which src_arm will exist
                for it, arm, gen_rec in pending_ver:
                    uid = it["uuid"]
                    key = (uid, arm)
                    if gen_rec.get("oom"):
                        oom_jobs.append((it, arm))
                        continue
                    src_arm = gen_rec.get("reused_from_arm")
                    if (
                        src_arm
                        and gen_rec.get("mode") == "passthrough_full"
                        and ((uid, src_arm) in existing_ver or (uid, src_arm) in planned_lean_keys)
                    ):
                        reused_jobs.append((it, arm, gen_rec))
                        continue

                    uncomp_in = (
                        gen_rec.get("uncompacted_uids_in")
                        if "uncompacted_uids_in" in gen_rec
                        else uncompacted_uids[uid]
                    )
                    arm_ctx = build_arm_prompt(
                        item=it,
                        arm=arm,
                        tokenizer=cpu_tok,
                        history=histories[key],
                        uncompacted_uids=uncomp_in,
                        budget_tokens=budget_tokens,
                        graph_manager=graph_mgr,
                        trigger_threshold=eff_trigger,
                    )
                    if gen_rec.get("prompt_sha256"):
                        assert arm_ctx.prompt_sha256 == gen_rec["prompt_sha256"], (
                            f"Stage-B prompt mismatch for {(uid, arm)} turn={turn}: "
                            f"{arm_ctx.prompt_sha256} != {gen_rec['prompt_sha256']}"
                        )
                    lean_jobs.append((it, arm, gen_rec, arm_ctx))
                    planned_lean_keys.add(key)

                with open(ver_path, "a", encoding="utf-8") as vf:
                    for it, arm in oom_jobs:
                        uid = it["uuid"]
                        vrec = {
                            "turn": turn,
                            "uuid": uid,
                            "arm": arm,
                            "oom": True,
                            "pass1": False,
                            "pass4": False,
                            "cand_results": [],
                            "verified_code_kind": "none",
                            "probe_ran": False,
                            "uncompaction_triggered": False,
                            "newly_uncompacted_uids": [],
                            "error_category": "oom",
                            "lean_ms_total": 0.0,
                            "worker_rss_mb": 0.0,
                        }
                        vf.write(json.dumps(vrec, ensure_ascii=False) + "\n")
                        vf.flush()
                        existing_ver[(uid, arm)] = vrec

                    if lean_jobs:
                        def _persist_ver(vrec: Dict[str, Any]) -> None:
                            vf.write(json.dumps(vrec, ensure_ascii=False) + "\n")
                            vf.flush()
                            existing_ver[(vrec["uuid"], vrec["arm"])] = vrec

                        _, actual_workers = run_stage_b_parallel(
                            lean_jobs=lean_jobs,
                            turn=turn,
                            requested_workers=lean_workers,
                            on_result=_persist_ver,
                        )
                        effective_lean_workers_by_turn[f"turn_{turn}"] = actual_workers
                    else:
                        effective_lean_workers_by_turn.setdefault(f"turn_{turn}", 0)

                    for it, arm, gen_rec in reused_jobs:
                        uid = it["uuid"]
                        src_arm = gen_rec["reused_from_arm"]
                        src_ver = existing_ver[(uid, src_arm)]
                        vrec = copy.deepcopy(src_ver)
                        vrec["arm"] = arm
                        vrec["lean_ms_total"] = 0.0
                        vf.write(json.dumps(vrec, ensure_ascii=False) + "\n")
                        vf.flush()
                        existing_ver[(uid, arm)] = vrec

                with open(out_dir / "stage_b_meta.json", "w", encoding="utf-8") as mf:
                    json.dump(
                        {"effective_lean_workers_by_turn": effective_lean_workers_by_turn},
                        mf,
                        indent=2,
                    )

            _update_turn_state_from_maps(
                items=items,
                active_arms=active_arms,
                turn=turn,
                gen_map=existing_gen,
                ver_map=existing_ver,
                solved=solved,
                histories=histories,
                uncompacted_uids=uncompacted_uids,
                oom_min_tokens=oom_min_tokens,
            )
    finally:
        del cpu_tok

    summary, per_item_payload = aggregate_eval_summary(
        items=items,
        active_arms=active_arms,
        all_turn_gen=all_turn_gen,
        all_turn_ver=all_turn_ver,
        max_turns=max_turns,
        k_samples=k_samples,
        budget_tokens=budget_tokens,
        prepared_path=str(prepared_path),
        slice_metadata=slice_meta,
        effective_lean_workers_by_turn=effective_lean_workers_by_turn,
    )
    sum_path = out_dir / f"{art_prefix}_summary.json"
    per_item_path = out_dir / f"{art_prefix}_per_item.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(per_item_path, "w", encoding="utf-8") as f:
        json.dump(per_item_payload, f, indent=2, ensure_ascii=False)
    print(f"\n=== SAVED SUMMARY: {sum_path} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v32 5-Way Held-Out Evaluation Runner (Option B)")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--slice-spec",
        type=str,
        default=DEFAULT_SLICE_SPEC,
        help="Stratified slice spec e.g. '1.5k_2.5k:30,2.5k_4.0k:30,gt_4.0k:40,proofnet_probe:20' or 'full'",
    )
    parser.add_argument(
        "--summary-prefix",
        type=str,
        default=None,
        help="Optional output prefix (default: eval_n120, or eval_n220 when --slice-spec full)",
    )
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated subset of arms")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of items")
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--turns", type=str, default=None, help="Optional comma-separated turns e.g. 1 or 1,2")
    parser.add_argument("--k-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--budget-tokens", type=int, default=3200)
    parser.add_argument(
        "--trigger-threshold",
        type=int,
        default=3200,
        help="Adaptive Trigger token threshold L (default: 3200)",
    )
    parser.add_argument(
        "--lean-workers",
        type=int,
        default=6,
        help="Max parallel Lean Stage-B workers (C1 MemAvailable-guarded, cap 6)",
    )
    parser.add_argument("--verify-cache-parity", action="store_true")
    parser.add_argument(
        "--vram-probe-only",
        action="store_true",
        help="Run 2-min Goedel-Prover-V2-8B NF4 VRAM/OOM boundary probe and exit",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing turn*_gen.jsonl / turn*_ver.jsonl (default: True)",
    )
    parser.add_argument("--summary-only", action="store_true", help="Re-aggregate JSONL outputs only")
    args = parser.parse_args()

    if args.vram_probe_only:
        run_vram_probe(out_dir=args.out_dir)
        return

    arms = _parse_arms_arg(args.arms)
    turns = _parse_turns_arg(args.turns, args.max_turns)
    run_full_5way_eval(
        prepared_path=args.prepared,
        out_dir=args.out_dir,
        slice_spec=args.slice_spec,
        summary_prefix=args.summary_prefix,
        arms=arms,
        limit=args.limit,
        max_turns=args.max_turns,
        turns=turns,
        k_samples=args.k_samples,
        max_new_tokens=args.max_new_tokens,
        budget_tokens=args.budget_tokens,
        trigger_threshold=args.trigger_threshold,
        lean_workers=args.lean_workers,
        verify_cache_parity=args.verify_cache_parity,
        resume=args.resume,
        summary_only=args.summary_only,
    )


if __name__ == "__main__":
    main()
