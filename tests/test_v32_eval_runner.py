"""Black-box acceptance & regression tests for scripts/run_v32_full_5way_eval.py (v32)."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v32_full_5way_eval as eval_runner  # noqa: E402
from dynadag.folding import (  # noqa: E402
    FOLDED_STUB_NOTE,
    AdaptiveGraphContextManager,
    FoldPatch,
    PersistentLeanInfoTreeWorker,
    SoundPropDAGFolder,
    build_repair_history_block,
    format_full_repair_history_block,
    format_prefill_prompt,
)
from transformers import StoppingCriteriaList, StopStringCriteria  # noqa: E402


class FakeChatTokenizer:
    """Deterministic whitespace+punctuation tokenizer with chat_template for fast CPU tests."""

    chat_template = "{{ user_msg }}"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._tok2id: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "omega": 2, "```": 3}
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id2tok.get(int(index), "<unk>")

    def convert_tokens_to_string(self, tokens: Sequence[str]) -> str:
        return " ".join(tokens)

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        content = messages[0]["content"]
        return f"<user>\n{content}\n</user>\n<think>\n\n</think>\n\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        tokens = re.findall(r"\S+|\n", text)
        ids: List[int] = []
        for t in tokens:
            if t not in self._tok2id:
                idx = len(self._tok2id)
                self._tok2id[t] = idx
                self._id2tok[idx] = t
            ids.append(self._tok2id[t])
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in token_ids)

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        add_special_tokens: bool = False,
    ) -> Dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class FakeLeanWorker:
    """Mock PersistentLeanInfoTreeWorker recording verified code payloads & returning scripted responses."""

    def __init__(self, responses: Optional[List[Dict[str, Any]]] = None, fn=None) -> None:
        self.responses = list(responses or [])
        self.fn = fn
        self.calls: List[Tuple[str, str]] = []

    def get_rss_mb(self) -> float:
        return 123.45

    def ensure_started(self) -> None:
        pass

    def close(self) -> None:
        pass

    def verify(self, code: str, req_id: str = "", target_decl: Optional[str] = None) -> Dict[str, Any]:
        self.calls.append((req_id, code))
        if self.fn is not None:
            return self.fn(code, req_id)
        if self.responses:
            return self.responses.pop(0)
        return {
            "verified": False,
            "errors": ["L10:2: tactic 'omega' failed"],
            "elapsed_ms": 12.5,
            "worker_rss_mb": 125.0,
        }


def _make_dag_item(
    uuid: str,
    n_haves: int = 4,
    with_comments: bool = True,
    bucket: str = "1.5k_2.5k",
    dataset_source: str = "numinamath_lean_test",
    body_lines: int = 8,
) -> Dict[str, Any]:
    """Construct a valid Lean 4 partial item with an exact UTF-8 byte-span InfoTree DAG."""
    lines: List[str] = ["import Mathlib\n", "\n"]
    if with_comments:
        lines.append("-- Explanatory proof comment for Strip_Comments baseline\n")
        lines.append("/- Nested block comment -/\n")
    lines.append("theorem demo_thm (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n")

    nodes: List[Dict[str, Any]] = []
    cur_code = "".join(lines)

    for idx in range(n_haves):
        name = f"h_{idx}"
        header = f"  have {name} : a + {idx} ≥ {idx} := by\n"
        inner = "".join(
            [f"    have {name}_sub_{j} : a + {idx} + {j} ≥ {idx} + {j} := by omega\n" for j in range(body_lines)]
        )
        tail = "    omega\n"
        block = header + inner + tail

        span_start = len(cur_code.encode("utf-8"))
        body_start = len((cur_code + header[:-1]).encode("utf-8")) - len("by".encode("utf-8"))
        cur_code += block
        span_end = len((cur_code[:-1]).encode("utf-8"))  # exclude trailing \n

        nodes.append(
            {
                "uid": f"n{idx}",
                "kind": "have",
                "name": name,
                "fvar_id": f"fv_{idx}",
                "span_start": span_start,
                "span_end": span_end,
                "body_start": body_start,
                "body_end": span_end,
                "has_explicit_type": True,
                "is_prop": True,
                "is_closed": True,
                "has_error": False,
                "coupled_open_mvars": [],
                "leaks_fvars": False,
                "foldable": True,
                "dep_fvars": [],
                "used_consts": [f"Const_{idx}"],
            }
        )

    partial_prefix = cur_code
    partial_code = partial_prefix + "  sorry\n"
    stmt_only = "import Mathlib\n\ntheorem demo_thm (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n  sorry\n"
    dag = {
        "ok": True,
        "has_errors": False,
        "nodes": nodes,
        "open_goals": [{"consts": [], "fvars": [], "target_pp": "a + b ≥ 1"}],
    }
    return {
        "uuid": uuid,
        "dataset_source": dataset_source,
        "bucket": bucket,
        "stratum": bucket,
        "raw_full_tokens": 500,
        "partial_tokens": 450,
        "partial_code": partial_code,
        "partial_prefix": partial_prefix,
        "cut_indent": "  ",
        "stmt_only": stmt_only,
        "dag": dag,
    }


def test_01_five_arm_context_builders_and_fairness_parity() -> None:
    """Verify all 5 arm context builders on both short (<=budget) and long (>budget) regimes."""
    tok = FakeChatTokenizer()
    short_item = _make_dag_item("u_short", n_haves=2, body_lines=2, with_comments=True)
    long_item = _make_dag_item("u_long", n_haves=12, body_lines=10, with_comments=True)
    budget = 300  # small deterministic budget so short <= budget and long > budget

    hist = [("  omega", "L10:2: tactic 'omega' failed"), ("  linarith", "L11:2: linarith failed")]

    # --- Short regime (L <= budget): Full_History, Sliding_Window_Recent, Graph_RePrompt must be bit-identical ---
    ctx_fh_s = eval_runner.build_arm_prompt(short_item, "Full_History", tok, history=hist, budget_tokens=budget)
    ctx_sw_s = eval_runner.build_arm_prompt(short_item, "Sliding_Window_Recent", tok, history=hist, budget_tokens=budget)
    ctx_gr_s = eval_runner.build_arm_prompt(short_item, "Graph_RePrompt", tok, history=hist, budget_tokens=budget)
    ctx_sc_s = eval_runner.build_arm_prompt(short_item, "Strip_Comments", tok, history=hist, budget_tokens=budget)
    ctx_syn_s = eval_runner.build_arm_prompt(short_item, "Syntactic_G1G2_Fixed", tok, history=hist, budget_tokens=budget)

    assert ctx_fh_s.final_prompt_tokens <= budget
    assert ctx_fh_s.mode == "passthrough_full"
    assert ctx_sw_s.mode == "passthrough_full"
    assert ctx_gr_s.mode == "passthrough_full"
    assert ctx_sw_s.final_prompt == ctx_fh_s.final_prompt
    assert ctx_gr_s.final_prompt == ctx_fh_s.final_prompt
    assert ctx_sw_s.prompt_sha256 == ctx_fh_s.prompt_sha256
    assert ctx_gr_s.prompt_sha256 == ctx_fh_s.prompt_sha256
    assert FOLDED_STUB_NOTE not in ctx_fh_s.user_msg
    assert FOLDED_STUB_NOTE not in ctx_gr_s.user_msg
    assert ctx_gr_s.unfold_map == {}

    # Strip_Comments strips comments while keeping unbounded full repair history
    assert ctx_sc_s.mode == "baseline"
    assert ctx_sc_s.comments_stripped is True
    assert "Explanatory proof comment" not in ctx_sc_s.arm_prefix
    assert "Nested block comment" not in ctx_sc_s.arm_prefix
    assert format_full_repair_history_block(hist) in ctx_sc_s.user_msg

    # Syntactic_G1G2_Fixed emits `:= by sorry /- synN -/` and no FOLDED_STUB_NOTE
    assert ctx_syn_s.mode == "baseline"
    assert FOLDED_STUB_NOTE not in ctx_syn_s.user_msg
    assert re.search(r":=\s*by\s+sorry\s+/-\s*syn\d+\s*-/", ctx_syn_s.arm_prefix)
    assert len(ctx_syn_s.unfold_map) >= 1

    # --- Long regime (L > 3200 with real 3200 budget for hist_cap parity) ---
    # 260 haves * ~14 tokens per Tier-0 stub -> Tier-0 alone exceeds code_budget (~3050), forcing Tier-1 compaction!
    very_long_item = _make_dag_item("u_3200", n_haves=260, body_lines=3, with_comments=True)
    ctx_fh_l = eval_runner.build_arm_prompt(very_long_item, "Full_History", tok, history=hist, budget_tokens=3200)
    assert ctx_fh_l.raw_prompt_tokens > 3200
    assert ctx_fh_l.arm_prefix == very_long_item["partial_prefix"]
    assert format_full_repair_history_block(hist) in ctx_fh_l.user_msg

    # Sliding_Window_Recent <= 3200, truncated marker, final header preserved
    ctx_sw_l = eval_runner.build_arm_prompt(very_long_item, "Sliding_Window_Recent", tok, history=hist, budget_tokens=3200)
    assert ctx_sw_l.mode == "baseline"
    assert ctx_sw_l.final_prompt_tokens <= 3200
    assert "-- [TRUNCATED_HISTORY]" in ctx_sw_l.arm_prefix
    assert "theorem demo_thm" in ctx_sw_l.arm_prefix
    assert ctx_sw_l.tail_hard_capped is True

    # Syntactic_G1G2_Fixed obeys hist_cap when unbounded prompt exceeds budget_tokens
    long_hist = [(f"  have tmp_{k} : a ≥ 1 := by omega\n" * 40, f"L{k}:2: tactic failed") for k in range(10)]
    ctx_syn_l = eval_runner.build_arm_prompt(very_long_item, "Syntactic_G1G2_Fixed", tok, history=long_hist, budget_tokens=3200)
    assert FOLDED_STUB_NOTE not in ctx_syn_l.user_msg
    unbounded_syn_prompt = format_prefill_prompt(
        tok,
        f"Complete the following Lean 4 code:\n\n```lean4\n{very_long_item['stmt_only'].rstrip()}\n```"
        + format_full_repair_history_block(long_hist),
        ctx_syn_l.arm_prefix,
    )
    assert len(tok.encode(unbounded_syn_prompt)) > 3200
    # History should have been bounded by build_repair_history_block (strictly shorter than unbounded)
    assert len(ctx_syn_l.user_msg) < len(format_full_repair_history_block(long_hist)) + 300

    # Graph_RePrompt <= 3200, respects uncompacted_uids, emits S0_BLOCK / compacted markers
    mgr = AdaptiveGraphContextManager(
        trigger_threshold_tokens=3200,
        max_prompt_tokens=3200,
        min_body_tokens=10,
        keep_tail_tokens=40,
        stub_format="S0_BLOCK",
    )
    ctx_gr_l = eval_runner.build_arm_prompt(
        very_long_item, "Graph_RePrompt", tok, history=hist, budget_tokens=3200, graph_manager=mgr
    )
    assert ctx_gr_l.mode == "graph_reprompt"
    assert ctx_gr_l.final_prompt_tokens <= 3200
    assert FOLDED_STUB_NOTE in ctx_gr_l.user_msg
    assert ctx_gr_l.compacted_uids, "Expected Tier-1 compaction on >3200 item"

    protected = {ctx_gr_l.compacted_uids[0]}
    ctx_gr_prot = eval_runner.build_arm_prompt(
        very_long_item,
        "Graph_RePrompt",
        tok,
        history=hist,
        uncompacted_uids=list(protected),
        budget_tokens=3200,
        graph_manager=mgr,
    )
    assert protected.isdisjoint(set(ctx_gr_prot.compacted_uids))
    assert ctx_gr_prot.uncompacted_uids_in == list(protected)
    assert ctx_gr_prot.final_prompt_tokens <= 3200


def test_02_stage_b_oracle_uncompact_non_mutation_and_no_prop_unfold() -> None:
    """Verify canonical partial_prefix oracle, deepcopy non-mutation of unfold_map, Idea D probe, and no type-mismatch unfold."""
    tok = FakeChatTokenizer()
    item = _make_dag_item("u_stageb", n_haves=14, body_lines=16, with_comments=True)

    # 1) Strip_Comments and Sliding_Window_Recent must verify `item["partial_prefix"] + tactics` as canonical oracle
    for arm in ("Strip_Comments", "Sliding_Window_Recent"):
        ctx = eval_runner.build_arm_prompt(item, arm, tok, budget_tokens=400)
        worker = FakeLeanWorker(
            responses=[
                {"verified": True, "errors": [], "elapsed_ms": 5.0, "worker_rss_mb": 110.0}
            ]
        )
        gen_rec = {"completions": ["  omega\n```"], "uncompacted_uids_in": []}
        vrec = eval_runner.verify_item_arm_stage_b(worker, item, arm, gen_rec, ctx, turn=1)
        assert vrec["pass1"] is True
        assert vrec["pass4"] is True
        assert vrec["verified_code_kind"] == "partial_prefix"
        assert len(worker.calls) == 1
        assert worker.calls[0][1] == item["partial_prefix"] + "  omega\n"

    # 2) Graph_RePrompt with Tier-1 compaction: verify non-mutation of arm_ctx.unfold_map and Idea D probe
    comp_item = _make_dag_item("u_stageb_comp", n_haves=40, body_lines=4, with_comments=False)
    mgr = AdaptiveGraphContextManager(
        trigger_threshold_tokens=300,
        max_prompt_tokens=600,
        min_body_tokens=10,
        keep_tail_tokens=40,
        stub_format="S0_BLOCK",
    )
    ctx_gr = eval_runner.build_arm_prompt(comp_item, "Graph_RePrompt", tok, budget_tokens=600, graph_manager=mgr)
    assert ctx_gr.compacted_uids, "Need Tier-1 compacted uids for Stage-B probe test"
    assert not ctx_gr.tail_hard_capped, "Use non-hard-capped budget so spliced_tier0_tier1 & probe run"

    # Snapshot unfold_map before Stage B
    umap_snapshot = {
        uid: (p.emitted_text, p.is_tier1_compaction, p.decl_name)
        for uid, p in ctx_gr.unfold_map.items()
    }
    first_comp_uid = ctx_gr.compacted_uids[0]
    first_comp_name = ctx_gr.unfold_map[first_comp_uid].decl_name
    tier0_only_uids = [u for u, p in ctx_gr.unfold_map.items() if not p.is_tier1_compaction]

    # Case 2a: probe returns `unknown identifier '<first_comp_name>'` -> triggers uncompaction ONLY for that uid
    def _worker_unknown_ident(code: str, req_id: str) -> Dict[str, Any]:
        if req_id.endswith("_probe"):
            assert f"-- [compacted:{first_comp_uid}]" in code
            for t0_u in tier0_only_uids:
                assert f"VERIFIED_FOLDED:{t0_u}" not in code
            return {
                "verified": False,
                "errors": [f"L40:4: unknown identifier '{first_comp_name}'"],
                "elapsed_ms": 8.0,
                "worker_rss_mb": 115.0,
            }
        # Main spliced verification should have ALL stubs restored (no -- [compacted:*] and no VERIFIED_FOLDED)
        assert "VERIFIED_FOLDED" not in code
        assert "-- [compacted:" not in code
        return {
            "verified": False,
            "errors": ["L40:4: tactic 'omega' failed"],
            "elapsed_ms": 9.0,
            "worker_rss_mb": 115.0,
        }

    worker_probe = FakeLeanWorker(fn=_worker_unknown_ident)
    gen_rec_gr = {"completions": ["  omega\n```"], "uncompacted_uids_in": []}
    vrec_probe = eval_runner.verify_item_arm_stage_b(
        worker_probe, comp_item, "Graph_RePrompt", gen_rec_gr, ctx_gr, turn=1
    )
    assert vrec_probe["verified_code_kind"] == "spliced_tier0_tier1"
    assert vrec_probe["probe_ran"] is True
    assert vrec_probe["uncompaction_triggered"] is True
    assert vrec_probe["newly_uncompacted_uids"] == [first_comp_uid]

    # Critical invariant: arm_ctx.unfold_map MUST NOT be mutated in-place by uncompact_by_errors
    for uid, (em, is_t1, dname) in umap_snapshot.items():
        assert ctx_gr.unfold_map[uid].emitted_text == em
        assert ctx_gr.unfold_map[uid].is_tier1_compaction == is_t1
        assert ctx_gr.unfold_map[uid].decl_name == dname

    # Case 2b: `type mismatch` error on Tier-0 folded node MUST NOT trigger uncompaction or Prop unfolding
    t0_name = ctx_gr.unfold_map[tier0_only_uids[0]].decl_name if tier0_only_uids else "h_last"
    worker_tm = FakeLeanWorker(
        fn=lambda code, req_id: {
            "verified": False,
            "errors": [f"L40:4: type mismatch\n  {t0_name}\nhas type a ≥ 1"],
            "elapsed_ms": 6.0,
            "worker_rss_mb": 112.0,
        }
    )
    vrec_tm = eval_runner.verify_item_arm_stage_b(
        worker_tm, comp_item, "Graph_RePrompt", gen_rec_gr, ctx_gr, turn=1
    )
    assert vrec_tm["probe_ran"] is True
    assert vrec_tm["uncompaction_triggered"] is False
    assert vrec_tm["newly_uncompacted_uids"] == []
    assert vrec_tm["error_category"] == "type_mismatch"

    # Case 2c: Graph_RePrompt with tail_hard_capped=True MUST verify `partial_prefix + tactics` as canonical oracle
    ctx_hc = copy.deepcopy(ctx_gr)
    ctx_hc.tail_hard_capped = True
    worker_hc = FakeLeanWorker(
        responses=[{"verified": True, "errors": [], "elapsed_ms": 4.0, "worker_rss_mb": 110.0}]
    )
    vrec_hc = eval_runner.verify_item_arm_stage_b(
        worker_hc, comp_item, "Graph_RePrompt", gen_rec_gr, ctx_hc, turn=1
    )
    assert vrec_hc["verified_code_kind"] == "partial_prefix"
    assert worker_hc.calls[0][1] == comp_item["partial_prefix"] + "  omega\n"


def test_03_stub_refill_and_sorry_contagion_detection() -> None:
    """Detect double-stub markers, /- synN -/, sorry/admit, and re-declared folded have/lemma names."""
    umap = {
        "n0": FoldPatch(
            uid="n0",
            kind="have",
            name="h_secret",
            rep_start=0,
            rep_end=10,
            original_text=":= by omega",
            emitted_text="by /- [VERIFIED_FOLDED:n0] -/",
            decl_name="h_secret",
        ),
        "n_anon": FoldPatch(
            uid="n_anon",
            kind="have",
            name="this",
            rep_start=11,
            rep_end=20,
            original_text=":= by omega",
            emitted_text="by /- [VERIFIED_FOLDED:n_anon] -/",
            decl_name="this",
        ),
    }

    assert eval_runner.check_stub_refill("  /- [VERIFIED_FOLDED:n0] -/", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  -- [compacted:n0]", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  -- [TRUNCATED_HISTORY]", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  by /- verified -/", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  := by sorry /- syn0 -/", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  /-   syn14 -/", "  omega", umap) is True
    assert eval_runner.check_stub_refill("  have h_secret : a ≥ 1 := by omega", "  have h_secret : a ≥ 1 := by omega", umap) is True
    assert eval_runner.check_stub_refill("  lemma h_secret : True := by trivial", "  omega", umap) is True

    # `this` / `_` should NOT trigger false-positive re-declaration detection
    assert eval_runner.check_stub_refill("  have this : True := by trivial\n  exact this", "  have this : True := by trivial\n  exact this", umap) is False
    assert eval_runner.check_stub_refill("  omega\n```ignored VERIFIED_FOLDED", "  omega", umap) is False

    # sorry/admit contagion detection
    assert eval_runner.check_sorry_contagion("  sorry\n```", "  sorry\n") is True
    assert eval_runner.check_sorry_contagion("  admit\n```", "  admit\n") is True
    assert eval_runner.check_sorry_contagion("  omega\n```sorry", "  omega\n") is False

    # Stage B: C4 skips cand 0 (stub_refill) and rejects cand 1 (sorryAx)
    tok = FakeChatTokenizer()
    item = _make_dag_item("u_tamper", n_haves=3, body_lines=2, with_comments=False)
    ctx_syn = eval_runner.build_arm_prompt(item, "Syntactic_G1G2_Fixed", tok, budget_tokens=3200)
    worker_ok = FakeLeanWorker(
        responses=[
            {"ok": True, "verified": True, "errors": [], "has_sorry_ax": True, "axioms": ["sorryAx"], "elapsed_ms": 2.0, "worker_rss_mb": 100.0},
        ]
    )
    gen_rec = {"completions": ["  have x := by sorry /- syn0 -/\n  omega", "  exact True.intro"], "uncompacted_uids_in": []}
    vrec = eval_runner.verify_item_arm_stage_b(worker_ok, item, "Syntactic_G1G2_Fixed", gen_rec, ctx_syn, turn=1)
    assert len(worker_ok.calls) == 1  # cand 0 skipped by C4!
    assert vrec["pass1"] is False
    assert vrec["pass4"] is False
    assert vrec["cand_results"][0]["stub_refill"] is True
    assert vrec["cand_results"][0]["error_category"] == "stub_refill"
    assert vrec["cand_results"][1]["verified"] is False  # sorryAx kernel flag rejected

    # Strict 9-way error taxonomy priority checks
    assert eval_runner.classify_error_category(True, False, True, True, "unknown identifier 'x'") == "PASS"
    assert eval_runner.classify_error_category(False, True, True, True, "unknown identifier 'x'") == "oom"
    assert eval_runner.classify_error_category(False, False, True, True, "unknown identifier 'x'") == "stub_refill"
    assert eval_runner.classify_error_category(False, False, False, True, "unknown identifier 'x'") == "sorry_contagion"
    assert eval_runner.classify_error_category(False, False, False, False, "unknown free variable 'h'") == "unknown_identifier"
    assert eval_runner.classify_error_category(False, False, False, False, "application type mismatch") == "type_mismatch"
    assert eval_runner.classify_error_category(False, False, False, False, "unsolved goals\n⊢ False") == "tactic_failed"
    assert eval_runner.classify_error_category(False, False, False, False, "unexpected token 'foo'") == "syntax_error"
    assert eval_runner.classify_error_category(False, False, False, False, "heartbeat timeout") == "timeout_or_other"


def test_04_passthrough_dedup_and_monotonic_oom() -> None:
    """Verify exact-prompt passthrough deduplication gates and monotonic OOM fast-fail."""
    tok = FakeChatTokenizer()
    short_item = _make_dag_item("u_pt", n_haves=2, body_lines=2, with_comments=False)

    ctx_fh = eval_runner.build_arm_prompt(short_item, "Full_History", tok, budget_tokens=3200)
    ctx_sw = eval_runner.build_arm_prompt(short_item, "Sliding_Window_Recent", tok, budget_tokens=3200)
    ctx_gr = eval_runner.build_arm_prompt(short_item, "Graph_RePrompt", tok, budget_tokens=3200)
    ctx_sc = eval_runner.build_arm_prompt(short_item, "Strip_Comments", tok, budget_tokens=3200)

    fh_rec = {
        "turn": 1,
        "uuid": "u_pt",
        "arm": "Full_History",
        "prompt_tokens": ctx_fh.final_prompt_tokens,
        "prompt_sha256": ctx_fh.prompt_sha256,
        "oom": False,
        "completions": ["  omega"],
    }
    pt_cache = {("u_pt", ctx_fh.prompt_sha256): fh_rec}

    # Allowed for Sliding_Window_Recent and Graph_RePrompt when mode == "passthrough_full" and sha256 matches
    assert eval_runner.can_reuse_passthrough("Sliding_Window_Recent", ctx_sw, pt_cache, "u_pt") is fh_rec
    assert eval_runner.can_reuse_passthrough("Graph_RePrompt", ctx_gr, pt_cache, "u_pt") is fh_rec

    # Disallowed for Strip_Comments (even when no comments existed so prompt_sha256 happens to match!)
    assert eval_runner.can_reuse_passthrough("Strip_Comments", ctx_sc, pt_cache, "u_pt") is None

    # Disallowed if mode != "passthrough_full" or unfold_map / flags non-empty / sha mismatch
    bad_ctx = copy.deepcopy(ctx_gr)
    bad_ctx.mode = "graph_reprompt"
    assert eval_runner.can_reuse_passthrough("Graph_RePrompt", bad_ctx, pt_cache, "u_pt") is None

    bad_ctx2 = copy.deepcopy(ctx_gr)
    bad_ctx2.unfold_map = {"n0": FoldPatch("n0", "have", "h0", 0, 1, "a", "b")}
    assert eval_runner.can_reuse_passthrough("Graph_RePrompt", bad_ctx2, pt_cache, "u_pt") is None

    bad_ctx3 = copy.deepcopy(ctx_gr)
    bad_ctx3.prompt_sha256 = "0" * 64
    assert eval_runner.can_reuse_passthrough("Graph_RePrompt", bad_ctx3, pt_cache, "u_pt") is None

    # Monotonic OOM fast-fail checks
    oom_min = {("u_pt", "Full_History"): 4200}
    assert eval_runner.check_monotonic_oom(("u_pt", "Full_History"), 4200, oom_min) is True
    assert eval_runner.check_monotonic_oom(("u_pt", "Full_History"), 4800, oom_min) is True
    assert eval_runner.check_monotonic_oom(("u_pt", "Full_History"), 4199, oom_min) is False
    assert eval_runner.check_monotonic_oom(("u_pt", "Graph_RePrompt"), 4800, oom_min) is False


def test_05_resume_state_reconstruction_and_runner_flow(tmp_path: Path) -> None:
    """Verify Ctrl-C-safe JSONL --resume state reconstruction and end-to-end mocked 2-turn runner flow."""
    items = [
        _make_dag_item("u_short", n_haves=2, body_lines=2, with_comments=False, bucket="1.5k_2.5k"),
        _make_dag_item("u_long", n_haves=14, body_lines=16, with_comments=True, bucket="gt_4.0k"),
    ]
    prepared_path = tmp_path / "prepared.json"
    prepared_path.write_text(json.dumps({"items": items}), encoding="utf-8")

    # 5a. Direct reconstruct_resume_state test across turns 1 & 2 (including trailing truncated JSONL line)
    res_dir = tmp_path / "resume_unit"
    res_dir.mkdir()
    t1_gen = [
        {"turn": 1, "uuid": "u_short", "arm": "Full_History", "prompt_tokens": 120, "oom": False},
        {"turn": 1, "uuid": "u_long", "arm": "Full_History", "prompt_tokens": 4100, "oom": True},
        {"turn": 1, "uuid": "u_long", "arm": "Graph_RePrompt", "prompt_tokens": 1800, "oom": False},
    ]
    t1_ver = [
        {
            "turn": 1,
            "uuid": "u_short",
            "arm": "Full_History",
            "oom": False,
            "pass1": True,
            "pass4": True,
            "cand_results": [{"idx": 0, "verified": True, "tactics": "  omega\n", "first_error": "", "error_category": "PASS"}],
            "newly_uncompacted_uids": [],
        },
        {
            "turn": 1,
            "uuid": "u_long",
            "arm": "Full_History",
            "oom": True,
            "pass1": False,
            "pass4": False,
            "cand_results": [],
            "newly_uncompacted_uids": [],
        },
        {
            "turn": 1,
            "uuid": "u_long",
            "arm": "Graph_RePrompt",
            "oom": False,
            "pass1": False,
            "pass4": False,
            "cand_results": [{"idx": 0, "verified": False, "tactics": "  omega\n", "first_error": "unknown identifier 'h_0'", "error_category": "unknown_identifier"}],
            "newly_uncompacted_uids": ["n0"],
        },
    ]
    t2_ver = [
        {
            "turn": 2,
            "uuid": "u_long",
            "arm": "Graph_RePrompt",
            "oom": False,
            "pass1": False,
            "pass4": False,
            "cand_results": [{"idx": 0, "verified": False, "tactics": "  linarith\n", "first_error": "unknown identifier 'h_1'", "error_category": "unknown_identifier"}],
            "newly_uncompacted_uids": ["n1"],
        }
    ]
    (res_dir / "turn1_gen.jsonl").write_text(
        "\n".join(json.dumps(r) for r in t1_gen) + "\n{\"truncated_trailing\": ",
        encoding="utf-8",
    )
    (res_dir / "turn1_ver.jsonl").write_text("\n".join(json.dumps(r) for r in t1_ver) + "\n", encoding="utf-8")
    (res_dir / "turn2_ver.jsonl").write_text("\n".join(json.dumps(r) for r in t2_ver) + "\n", encoding="utf-8")

    state = eval_runner.reconstruct_resume_state(items, eval_runner.ARMS, res_dir, max_turns=3)
    assert state["solved"] == {("u_short", "Full_History"): 1}
    assert state["oom_min_tokens"] == {("u_long", "Full_History"): 4100}
    assert state["uncompacted_uids"]["u_long"] == ["n0", "n1"]
    assert state["histories"][("u_long", "Full_History")] == [("", "CUDA OutOfMemoryError on prompt")]
    assert len(state["histories"][("u_long", "Graph_RePrompt")]) == 2

    # 5b. Full mocked Stage-A / Stage-B 2-turn runner test verifying passthrough reuse, monotonic OOM, and resume
    run_dir = tmp_path / "mock_run"
    tok = FakeChatTokenizer()

    class DummyModel:
        device = "cpu"
        def eval(self):
            return self

    def fake_gen_k(model, tokenizer, inputs, k_samples=4, max_new_tokens=384, turn=1, stopping_criteria=None):
        assert stopping_criteria is not None
        pt = int(inputs["input_ids"].shape[1])
        if pt > 500:
            raise eval_runner.torch.cuda.OutOfMemoryError("Mock CUDA OOM")
        return ["  omega\n```"] * k_samples, [3] * k_samples, [10, 11]

    class FakeWorkerCtx(FakeLeanWorker):
        def __init__(self, *args, **kwargs):
            super().__init__(
                fn=lambda code, req_id: {
                    "verified": ("u_short" in req_id or False),
                    "errors": [] if "u_short" in req_id else ["L10:2: tactic 'omega' failed"],
                    "elapsed_ms": 5.0,
                    "worker_rss_mb": 120.0,
                }
            )

    with (
        patch.object(eval_runner, "find_model_snapshot", return_value="/tmp/mock_model"),
        patch.object(eval_runner.AutoTokenizer, "from_pretrained", return_value=tok),
        patch.object(eval_runner.AutoModelForCausalLM, "from_pretrained", return_value=DummyModel()),
        patch.object(eval_runner, "generate_k_with_prefill_reuse", side_effect=fake_gen_k),
        patch.object(eval_runner, "PersistentLeanInfoTreeWorker", FakeWorkerCtx),
        patch.object(eval_runner, "get_host_mem_available_mb", return_value=12000.0),
    ):
        # Run Turn 1 only first, then resume for Turn 2 (default max_turns=2)
        eval_runner.run_full_5way_eval(
            prepared_path=prepared_path,
            out_dir=run_dir,
            slice_spec="full",
            limit=2,
            turns=[1],
            k_samples=2,
            budget_tokens=320,
            resume=False,
        )
        summary = eval_runner.run_full_5way_eval(
            prepared_path=prepared_path,
            out_dir=run_dir,
            slice_spec="full",
            limit=2,
            turns=[1, 2],
            k_samples=2,
            budget_tokens=320,
            resume=True,
        )

    assert summary["max_turns"] == 2
    assert (run_dir / "eval_n120_slice.json").exists()
    assert (run_dir / "eval_n120_summary.json").exists()
    assert (run_dir / "stage_b_meta.json").exists()

    t1_gen_map = eval_runner.load_jsonl_map(run_dir / "turn1_gen.jsonl")
    t2_gen_map = eval_runner.load_jsonl_map(run_dir / "turn2_gen.jsonl")
    # Passthrough reuse verified on Turn 1 for u_short
    assert t1_gen_map[("u_short", "Sliding_Window_Recent")]["reused_from_arm"] == "Full_History"
    assert t1_gen_map[("u_short", "Graph_RePrompt")]["reused_from_arm"] == "Full_History"
    # u_short solved on Turn 1 across all 5 arms -> Turn 2 must NOT contain u_short
    assert all(uid != "u_short" for (uid, _) in t2_gen_map.keys())
    # u_long Full_History OOMed on Turn 1 (>500 tok) -> Turn 2 must skip via monotonic OOM
    assert t1_gen_map[("u_long", "Full_History")]["oom"] is True
    assert t2_gen_map[("u_long", "Full_History")]["oom_inferred_monotonic"] is True
    assert summary["turn_completeness"]["turn_1"]["complete"] is True
    assert summary["turn_completeness"]["turn_2"]["complete"] is True

    # 5c. --summary-only re-aggregates from disk JSONL without loading model or Lean worker
    (run_dir / "eval_n120_summary.json").unlink()
    summary_reagg = eval_runner.run_full_5way_eval(
        prepared_path=prepared_path,
        out_dir=run_dir,
        slice_spec="full",
        limit=2,
        k_samples=2,
        budget_tokens=320,
        resume=True,
        summary_only=True,
    )
    assert (run_dir / "eval_n120_summary.json").exists()
    assert summary_reagg["arms"]["Graph_RePrompt"]["final_pass4_pct"] == summary["arms"]["Graph_RePrompt"]["final_pass4_pct"]


def test_06_taxonomy_denominators_completeness_and_stats() -> None:
    """Verify 9-way error taxonomy denominators, completeness, telemetry, and statistical tests."""
    items = [
        _make_dag_item("nm_1", bucket="1.5k_2.5k", dataset_source="numinamath_lean_test"),
        _make_dag_item("nm_2", bucket="2.5k_4.0k", dataset_source="numinamath_lean_test"),
        _make_dag_item("nm_3", bucket="gt_4.0k", dataset_source="numinamath_lean_test"),
        _make_dag_item("pn_1", bucket="proofnet_probe", dataset_source="proofnet_lean4_test"),
    ]
    k = 4
    arms = eval_runner.ARMS

    all_turn_gen: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {1: {}, 2: {}}
    all_turn_ver: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {1: {}, 2: {}}

    # Populate Turn 1 for all 4 items * 5 arms = 20 rows
    for it in items:
        uid = it["uuid"]
        t1_fh_toks = 1000 if uid in ("nm_1", "pn_1") else 4000
        for arm in arms:
            is_oom = (arm == "Full_History" and uid == "nm_3")
            toks = t1_fh_toks if arm in ("Full_History", "Strip_Comments") else min(t1_fh_toks, 2900)
            all_turn_gen[1][(uid, arm)] = {
                "turn": 1,
                "uuid": uid,
                "arm": arm,
                "prompt_tokens": toks,
                "oom": is_oom,
                "gpu_ms": 0.0 if is_oom else 100.0,
                "peak_vram_mb": 0.0 if is_oom else 5200.0,
                "mode": "passthrough_full" if t1_fh_toks <= 3200 and arm in ("Full_History", "Sliding_Window_Recent", "Graph_RePrompt") else ("graph_reprompt" if arm == "Graph_RePrompt" else "baseline"),
                "folded_uids": ["n0"] if (arm == "Graph_RePrompt" and t1_fh_toks > 3200) else [],
                "compacted_uids": ["n1"] if (arm == "Graph_RePrompt" and uid == "nm_3") else [],
                "tail_hard_capped": False,
                "comments_stripped": False,
            }
            if is_oom:
                all_turn_ver[1][(uid, arm)] = {
                    "turn": 1, "uuid": uid, "arm": arm, "oom": True,
                    "pass1": False, "pass4": False, "cand_results": [],
                    "uncompaction_triggered": False, "newly_uncompacted_uids": [],
                    "error_category": "oom", "lean_ms_total": 0.0,
                }
            else:
                # nm_1 solves on Turn 1 for all arms
                solved_t1 = (uid == "nm_1")
                trig_uncomp = (arm == "Graph_RePrompt" and uid == "nm_3")
                cands = [
                    {
                        "idx": s,
                        "verified": (solved_t1 and s == 0),
                        "stub_refill": False,
                        "sorry_contagion": (not solved_t1 and s == 2),
                        "tactics": "  omega\n",
                        "first_error": "" if (solved_t1 and s == 0) else "unknown identifier 'h_1'",
                        "error_category": "PASS" if (solved_t1 and s == 0) else ("sorry_contagion" if s == 2 else "unknown_identifier"),
                    }
                    for s in range(k)
                ]
                all_turn_ver[1][(uid, arm)] = {
                    "turn": 1, "uuid": uid, "arm": arm, "oom": False,
                    "pass1": solved_t1, "pass4": solved_t1, "cand_results": cands,
                    "uncompaction_triggered": trig_uncomp,
                    "newly_uncompacted_uids": ["n1"] if trig_uncomp else [],
                    "error_category": cands[0]["error_category"], "lean_ms_total": 20.0,
                }

    # Turn 2: only items unsolved in Turn 1 (3 items * 5 arms = 15 rows on Turn 2)
    for it in items:
        uid = it["uuid"]
        if uid == "nm_1":
            continue
        for arm in arms:
            is_oom = (arm == "Full_History" and uid == "nm_3")
            toks = 4200 if (arm == "Full_History" and uid in ("nm_2", "nm_3")) else 2800
            all_turn_gen[2][(uid, arm)] = {
                "turn": 2, "uuid": uid, "arm": arm, "prompt_tokens": toks,
                "oom": is_oom, "gpu_ms": 50.0, "peak_vram_mb": 5100.0, "mode": "baseline",
            }
            # Graph_RePrompt rescues nm_3 on Turn 2 after Turn 1 uncompaction!
            solved_t2 = (arm == "Graph_RePrompt" and uid == "nm_3")
            cands = [] if is_oom else [
                {
                    "idx": s,
                    "verified": (solved_t2 and s == 1),
                    "stub_refill": (not solved_t2 and s == 3),
                    "sorry_contagion": False,
                    "tactics": "  omega\n",
                    "first_error": "" if (solved_t2 and s == 1) else "tactic failed",
                    "error_category": "PASS" if (solved_t2 and s == 1) else ("stub_refill" if s == 3 else "tactic_failed"),
                }
                for s in range(k)
            ]
            all_turn_ver[2][(uid, arm)] = {
                "turn": 2, "uuid": uid, "arm": arm, "oom": is_oom,
                "pass1": False, "pass4": solved_t2, "cand_results": cands,
                "uncompaction_triggered": False, "newly_uncompacted_uids": [],
                "error_category": "oom" if is_oom else cands[0]["error_category"], "lean_ms_total": 10.0,
            }

    # Test Option B default max_turns=2
    summary, per_item = eval_runner.aggregate_eval_summary(
        items=items, active_arms=arms, all_turn_gen=all_turn_gen, all_turn_ver=all_turn_ver,
        k_samples=k, budget_tokens=3200,
    )

    assert summary["max_turns"] == 2
    assert list(summary["turn_completeness"].keys()) == ["turn_1", "turn_2"]
    assert summary["turn_completeness"]["turn_1"]["complete"] is True
    assert summary["turn_completeness"]["turn_2"]["complete"] is True
    assert summary["turn_completeness"]["turn_1"]["expected_rows"] == 20
    assert summary["turn_completeness"]["turn_2"]["expected_rows"] == 15
    assert "turn3_pass1_pct" not in summary["arms"]["Graph_RePrompt"]

    # Stratification keys present (N-agnostic keys under Option B)
    for key in ("overall", "numinamath", "1.5k_2.5k", "2.5k_4.0k", "gt_4.0k", "proofnet_probe", "L_le_3200", "L_gt_3200"):
        assert key in summary["stratified"]
    assert summary["stratified"]["L_le_3200"]["n_items"] == 2
    assert summary["stratified"]["L_gt_3200"]["n_items"] == 2

    # Error taxonomy denominator invariants across EVERY arm and EVERY turn
    for arm in arms:
        arm_sum = summary["arms"][arm]
        assert sum(arm_sum["taxonomy_candidate_slots"]["counts"].values()) == arm_sum["active_turn_rows"] * k
        assert sum(arm_sum["taxonomy_greedy_s0"]["counts"].values()) == arm_sum["active_turn_rows"]
        assert abs(sum(arm_sum["taxonomy_candidate_slots"]["pcts"].values()) - 100.0) < 1e-2
        assert abs(sum(arm_sum["taxonomy_greedy_s0"]["pcts"].values()) - 100.0) < 1e-2
        for t_key, t_info in arm_sum["turns"].items():
            act = t_info["active_items"]
            assert sum(t_info["taxonomy_candidate_slots"]["counts"].values()) == act * k
            assert sum(t_info["taxonomy_greedy_s0"]["counts"].values()) == act
            if act > 0:
                assert abs(sum(t_info["taxonomy_candidate_slots"]["pcts"].values()) - 100.0) < 1e-2
                assert abs(sum(t_info["taxonomy_greedy_s0"]["pcts"].values()) - 100.0) < 1e-2

    # Uncompaction rescue telemetry
    gr_tel = summary["arms"]["Graph_RePrompt"]["telemetry"]
    assert gr_tel["uncompaction_triggers"] == 1
    assert gr_tel["uncompaction_rescued_count"] == 1
    assert gr_tel["uncompaction_rescued_uuids"] == ["nm_3"]

    # Independent verification of paired bootstrap, McNemar, and Wilcoxon math
    a = [1, 1, 0, 1, 0, 1, 1, 0]
    b = [1, 0, 0, 0, 0, 0, 1, 0]
    mc = eval_runner.exact_mcnemar_test(a, b)
    expected_p = float(stats.binomtest(3, 3, p=0.5, alternative="two-sided").pvalue)
    assert mc["n_a_only"] == 3 and mc["n_b_only"] == 0
    assert abs(mc["p_value"] - expected_p) < 1e-6

    boot = eval_runner.paired_bootstrap_ci(a, b, n_boot=1000, seed=42, scale=100.0)
    rng = np.random.default_rng(42)
    diffs = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * 100.0
    idx = rng.integers(0, len(a), size=(1000, len(a)))
    b_means = np.mean(diffs[idx], axis=1)
    assert abs(boot["mean_diff"] - float(np.mean(diffs))) < 1e-3
    assert abs(boot["ci95_low"] - float(np.percentile(b_means, 2.5))) < 1e-3
    assert abs(boot["ci95_high"] - float(np.percentile(b_means, 97.5))) < 1e-3

    x = [1000.0, 2200.0, 2800.0, 3100.0, 2900.0, 2500.0]
    y = [1000.0, 3500.0, 4200.0, 4800.0, 3900.0, 3100.0]
    wx = eval_runner.wilcoxon_signed_rank_test(x, y)
    wx_ref = stats.wilcoxon(x, y, alternative="two-sided")
    assert abs(wx["p_value"] - float(wx_ref.pvalue)) < 1e-6
    wx_zero = eval_runner.wilcoxon_signed_rank_test([1.0, 2.0], [1.0, 2.0])
    assert wx_zero["p_value"] == 1.0 and wx_zero["n_nonzero"] == 0


def test_07_deterministic_slice_30_30_40_20_and_provenance(tmp_path: Path) -> None:
    """Verify deterministic first-k 30/30/40/20 slice selection, zero cherry-picking, and eval_n120_slice.json."""
    pool: List[Dict[str, Any]] = []
    pools_spec = [
        ("1.5k_2.5k", 75, "numinamath_lean_test"),
        ("2.5k_4.0k", 75, "numinamath_lean_test"),
        ("gt_4.0k", 50, "numinamath_lean_test"),
        ("proofnet_probe", 20, "proofnet_lean4_test"),
    ]
    for st, count, src in pools_spec:
        for i in range(count):
            pool.append(
                _make_dag_item(
                    uuid=f"{st}_{i:03d}",
                    n_haves=2,
                    body_lines=2,
                    with_comments=False,
                    bucket=st,
                    dataset_source=src,
                )
            )

    selected, slice_meta = eval_runner.select_deterministic_slice(pool, eval_runner.DEFAULT_SLICE_SPEC)
    assert len(selected) == 120
    assert slice_meta["selection_rule"] == "first_k_in_prepared_manifest_order"
    assert slice_meta["stratum_counts"] == {
        "1.5k_2.5k": 30,
        "2.5k_4.0k": 30,
        "gt_4.0k": 40,
        "proofnet_probe": 20,
    }
    expected_uuids = (
        [f"1.5k_2.5k_{i:03d}" for i in range(30)]
        + [f"2.5k_4.0k_{i:03d}" for i in range(30)]
        + [f"gt_4.0k_{i:03d}" for i in range(40)]
        + [f"proofnet_probe_{i:03d}" for i in range(20)]
    )
    assert slice_meta["selected_uuids"] == expected_uuids
    assert [it["uuid"] for it in selected] == expected_uuids

    # Deterministic repeat check
    selected_2, slice_meta_2 = eval_runner.select_deterministic_slice(pool, eval_runner.DEFAULT_SLICE_SPEC)
    assert [it["uuid"] for it in selected_2] == expected_uuids
    assert slice_meta_2 == slice_meta

    # Artifact prefix resolution
    assert eval_runner.resolve_artifact_prefix(eval_runner.DEFAULT_SLICE_SPEC, 120) == "eval_n120"
    assert eval_runner.resolve_artifact_prefix("full", 220) == "eval_n220"
    assert eval_runner.resolve_artifact_prefix("full", 120, summary_prefix="custom_n120") == "custom_n120"

    # End-to-end summary_only on N=120 slice writes eval_n120_slice.json and embeds slice_metadata
    prep_path = tmp_path / "prepared_n220.json"
    prep_path.write_text(json.dumps({"items": pool}), encoding="utf-8")
    out_dir = tmp_path / "eval_n120"
    summary = eval_runner.run_full_5way_eval(
        prepared_path=prep_path,
        out_dir=out_dir,
        slice_spec=eval_runner.DEFAULT_SLICE_SPEC,
        summary_only=True,
        resume=False,
    )
    slice_json = json.loads((out_dir / "eval_n120_slice.json").read_text(encoding="utf-8"))
    assert slice_json["n_selected"] == 120
    assert slice_json["selected_uuids"] == expected_uuids
    assert summary["n_items"] == 120
    assert summary["max_turns"] == 2
    assert summary["slice_metadata"]["selected_uuids"] == expected_uuids
    assert (out_dir / "eval_n120_summary.json").exists()
    assert (out_dir / "eval_n120_per_item.json").exists()


def test_08_parallel_stage_b_workers_and_ram_guard(tmp_path: Path) -> None:
    """Verify C1 5-6 worker MemAvailable formula, RssAnon watchdog, rss_limit_mb <= 5800.0, and fallback."""
    assert eval_runner.MAX_LEAN_WORKERS == 6
    assert eval_runner.SHARED_OLEAN_BASE_RAM_MB == 4000.0
    assert eval_runner.PER_WORKER_MARGINAL_RAM_MB == 1200.0
    assert eval_runner.MIN_RAM_FOR_MULTI_LEAN_WORKERS_MB == 5200.0
    assert eval_runner.STAGE_B_WORKER_RSS_LIMIT_MB <= 5800.0
    assert eval_runner.STAGE_B_WORKER_RSS_ANON_LIMIT_MB == 2500.0

    # /proc/meminfo parsing
    meminfo_high = tmp_path / "meminfo_high"
    meminfo_high.write_text("MemTotal:       16384000 kB\nMemAvailable:   12288000 kB\n", encoding="utf-8")
    assert eval_runner.get_host_mem_available_mb(meminfo_high) == 12000.0

    meminfo_low = tmp_path / "meminfo_low"
    meminfo_low.write_text("MemTotal:       16384000 kB\nMemAvailable:    4915200 kB\n", encoding="utf-8")
    assert eval_runner.get_host_mem_available_mb(meminfo_low) == 4800.0

    # C1 shared-.olean formula: max(1, min(req, 6, (avail - 4000) // 1200))
    assert eval_runner.determine_effective_lean_workers(6, mem_available_mb=5199.0) == 1
    assert eval_runner.determine_effective_lean_workers(6, mem_available_mb=6400.0) == 2
    assert eval_runner.determine_effective_lean_workers(6, mem_available_mb=10000.0) == 5
    assert eval_runner.determine_effective_lean_workers(6, mem_available_mb=11200.0) == 6
    assert eval_runner.determine_effective_lean_workers(6, mem_available_mb=18000.0) == 6
    assert eval_runner.determine_effective_lean_workers(4, mem_available_mb=18000.0) == 4
    assert eval_runner.determine_effective_lean_workers(1, mem_available_mb=18000.0) == 1

    tok = FakeChatTokenizer()
    jobs = []
    for idx in range(8):
        it = _make_dag_item(f"par_{idx}", n_haves=2, body_lines=2, with_comments=False)
        ctx = eval_runner.build_arm_prompt(it, "Full_History", tok, budget_tokens=3200)
        grec = {"completions": ["  omega\n```"], "uncompacted_uids_in": []}
        jobs.append((it, "Full_History", grec, ctx))

    class TrackingWorker(FakeLeanWorker):
        def __init__(self, wid: int) -> None:
            super().__init__(
                fn=lambda code, req_id: {
                    "ok": True,
                    "verified": True,
                    "errors": [],
                    "elapsed_ms": 5.0,
                    "worker_rss_mb": 4200.0 + wid,
                }
            )
            self.wid = wid
            self.started = False
            self.closed = False

        def ensure_started(self) -> None:
            self.started = True

        def close(self) -> None:
            self.closed = True

    # 8a. MemAvailable=10,200 MiB, req=6 -> C1 spawns 5 workers; MemAvailable=12,000 MiB -> 6 workers
    for mem_mb, exp_workers in ((10200.0, 5), (12000.0, 6)):
        created_workers: List[TrackingWorker] = []

        def factory_ok():
            w = TrackingWorker(len(created_workers))
            created_workers.append(w)
            return w

        persisted: List[Dict[str, Any]] = []
        results, actual_w = eval_runner.run_stage_b_parallel(
            lean_jobs=jobs,
            turn=1,
            requested_workers=6,
            mem_available_mb=mem_mb,
            worker_factory=factory_ok,
            on_result=lambda r: persisted.append(r),
        )
        assert actual_w == exp_workers
        assert len(created_workers) == exp_workers
        assert all(w.started and w.closed for w in created_workers)
        assert len(results) == 8
        assert [r["uuid"] for r in results] == [f"par_{i}" for i in range(8)]
        assert len(persisted) == 8
        assert all(r["pass1"] is True for r in results)

    # 8b. MemAvailable < 5200 MiB -> automatic fallback to 1 worker
    low_workers: List[TrackingWorker] = []
    results_low, actual_low = eval_runner.run_stage_b_parallel(
        lean_jobs=jobs,
        turn=1,
        requested_workers=6,
        mem_available_mb=4900.0,
        worker_factory=lambda: (low_workers.append(TrackingWorker(len(low_workers))) or low_workers[-1]),
    )
    assert actual_low == 1
    assert len(low_workers) == 1
    assert low_workers[0].closed is True
    assert len(results_low) == 8

    # 8c. Spawn failure on 3rd worker -> graceful fallback to 2 workers
    spawn_calls = 0

    def factory_fail_third():
        nonlocal spawn_calls
        spawn_calls += 1
        if spawn_calls == 3:
            raise RuntimeError("Simulated spawn failure on 3rd Lean worker")
        return TrackingWorker(spawn_calls)

    results_fb, actual_fb = eval_runner.run_stage_b_parallel(
        lean_jobs=jobs,
        turn=1,
        requested_workers=6,
        mem_available_mb=12000.0,
        worker_factory=factory_fail_third,
    )
    assert actual_fb == 2
    assert len(results_fb) == 8

    # 8d. Default worker_factory passes rss_limit_mb <= 5800.0 and rss_anon_limit_mb == 2500.0
    captured_configs: List[Tuple[float, Optional[float]]] = []

    class CapturingWorker(TrackingWorker):
        def __init__(
            self,
            rss_limit_mb: float = 6500.0,
            rss_anon_limit_mb: Optional[float] = None,
            **kwargs: Any,
        ) -> None:
            captured_configs.append((float(rss_limit_mb), rss_anon_limit_mb))
            super().__init__(len(captured_configs))

    with patch.object(eval_runner, "PersistentLeanInfoTreeWorker", CapturingWorker):
        _, actual_cap = eval_runner.run_stage_b_parallel(
            lean_jobs=jobs[:2],
            turn=1,
            requested_workers=6,
            mem_available_mb=10200.0,
        )
    assert actual_cap == 5
    assert len(captured_configs) == 5
    assert all(rss <= 5800.0 and anon == 2500.0 for rss, anon in captured_configs)

    # 8e. PersistentLeanInfoTreeWorker RssAnon watchdog restarts when RssAnon > rss_anon_limit_mb
    class DummyProc:
        pid = 999999

        def __init__(self) -> None:
            import io
            self.stdin = io.StringIO()
            self.stdout = io.StringIO('{"id": "r1", "ok": true, "verified": true, "errors": []}\n')
            self.stderr = io.StringIO()

        def poll(self):
            return None

    w_watch = PersistentLeanInfoTreeWorker(rss_limit_mb=5800.0, rss_anon_limit_mb=2500.0)
    w_watch._proc = DummyProc()  # type: ignore[assignment]
    restart_calls = 0

    def _mock_restart():
        nonlocal restart_calls
        restart_calls += 1

    with (
        patch.object(w_watch, "_readline_with_timeout", return_value='{"id": "r1", "ok": true, "verified": true, "errors": []}'),
        patch.object(w_watch, "get_rss_mb", return_value=4300.0),
        patch.object(w_watch, "get_rss_anon_mb", return_value=2600.0),
        patch.object(w_watch, "restart", side_effect=_mock_restart),
    ):
        resp = w_watch.request({"id": "r1", "mode": "verify", "code": "theorem t : True := trivial"})
    w_watch._proc = None
    assert resp["worker_rss_mb"] == 4300.0
    assert resp["worker_rss_anon_mb"] == 2600.0
    assert restart_calls == 1


def test_09_c3_verification_cache_and_c4_skip_with_idea_d() -> None:
    """Verify C3 sha256 verification cache (excluding transient worker errors) and C4 skip + Idea D guard."""
    # C3: Transient error exclusion
    assert eval_runner.is_cacheable_lean_response({"ok": False, "error": "worker_timeout_or_eof"}) is False
    assert eval_runner.is_cacheable_lean_response({"ok": False, "error": "worker_io_error:Broken pipe"}) is False
    assert eval_runner.is_cacheable_lean_response({"ok": False, "error": "bad_json:Expecting value"}) is False
    assert eval_runner.is_cacheable_lean_response({"ok": False}) is False
    assert eval_runner.is_cacheable_lean_response({"ok": True, "verified": False, "errors": ["tactic failed"]}) is True

    cache = eval_runner.VerificationCache()
    assert cache.put("bad1", {"ok": False, "error": "worker_timeout_or_eof"}) is False
    assert cache.put("bad2", {"ok": False, "error": "worker_io_error:eof"}) is False
    assert cache.put("bad3", {"ok": False, "error": "bad_json:line1"}) is False
    assert len(cache) == 0

    tok = FakeChatTokenizer()
    item = _make_dag_item("u_c3c4", n_haves=3, body_lines=2, with_comments=False)
    ctx_fh = eval_runner.build_arm_prompt(item, "Full_History", tok, budget_tokens=3200)

    # C3: Identical completions share sha256(verify_code) -> worker.verify called once
    worker_c3 = FakeLeanWorker(
        responses=[{"ok": True, "verified": False, "errors": ["L10:2: tactic 'omega' failed"], "elapsed_ms": 15.0, "worker_rss_mb": 110.0}]
    )
    gen_dup = {"completions": ["  omega\n```", "  omega\n```", "  omega\n```"], "uncompacted_uids_in": []}
    vrec_c3 = eval_runner.verify_item_arm_stage_b(
        worker_c3, item, "Full_History", gen_dup, ctx_fh, turn=1, verify_cache=cache
    )
    assert len(worker_c3.calls) == 1
    assert cache.misses == 1
    assert cache.hits == 2
    assert vrec_c3["lean_ms_total"] == 15.0

    # C4: Guaranteed-failed sorry_contagion & stub_refill skip Lean on non-Idea-D arms/candidates
    worker_c4 = FakeLeanWorker()
    gen_c4 = {
        "completions": ["  sorry\n```", "  admit\n```", "  /- [VERIFIED_FOLDED:n0] -/\n  omega\n```"],
        "uncompacted_uids_in": [],
    }
    vrec_c4 = eval_runner.verify_item_arm_stage_b(
        worker_c4, item, "Full_History", gen_c4, ctx_fh, turn=1, verify_cache=cache
    )
    assert len(worker_c4.calls) == 0
    assert vrec_c4["lean_ms_total"] == 0.0
    assert vrec_c4["pass4"] is False
    assert vrec_c4["cand_results"][0]["error_category"] == "sorry_contagion"
    assert vrec_c4["cand_results"][1]["error_category"] == "sorry_contagion"
    assert vrec_c4["cand_results"][2]["error_category"] == "stub_refill"

    # C4 Idea D exception: Graph_RePrompt c_idx==0 with non-empty compacted_uids MUST still call Lean + probe!
    comp_item = _make_dag_item("u_c4_idead", n_haves=40, body_lines=4, with_comments=False)
    mgr = AdaptiveGraphContextManager(
        trigger_threshold_tokens=300,
        max_prompt_tokens=600,
        min_body_tokens=10,
        keep_tail_tokens=40,
        stub_format="S0_BLOCK",
    )
    ctx_gr = eval_runner.build_arm_prompt(comp_item, "Graph_RePrompt", tok, budget_tokens=600, graph_manager=mgr)
    assert ctx_gr.compacted_uids
    first_comp_uid = ctx_gr.compacted_uids[0]
    first_comp_name = ctx_gr.unfold_map[first_comp_uid].decl_name

    worker_idead = FakeLeanWorker(
        fn=lambda code, req_id: {
            "ok": True,
            "verified": False,
            "errors": [f"L40:4: unknown identifier '{first_comp_name}'"],
            "elapsed_ms": 7.0,
            "worker_rss_mb": 115.0,
        }
    )
    # Candidate 0 has `sorry` (sorry_contagion=True) AND references compacted ident; Candidate 1 also has `sorry` (skipped!)
    gen_idead = {"completions": ["  sorry\n```", "  admit\n```"], "uncompacted_uids_in": []}
    vrec_idead = eval_runner.verify_item_arm_stage_b(
        worker_idead, comp_item, "Graph_RePrompt", gen_idead, ctx_gr, turn=1
    )
    # Expect exactly 2 Lean calls: c_idx==0 main + c_idx==0 probe (c_idx==1 skipped by C4!)
    assert len(worker_idead.calls) == 2
    assert vrec_idead["pass1"] is False
    assert vrec_idead["cand_results"][0]["sorry_contagion"] is True
    assert vrec_idead["cand_results"][0]["error_category"] == "sorry_contagion"
    assert vrec_idead["probe_ran"] is True
    assert vrec_idead["uncompaction_triggered"] is True
    assert vrec_idead["newly_uncompacted_uids"] == [first_comp_uid]


def test_10_g4_stop_string_criteria_reuse() -> None:
    """Verify G4 pre-instantiates StopStringCriteria once and reuses it across k_samples."""
    class G4Tokenizer(FakeChatTokenizer):
        def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return "  omega\n"

        def get_vocab(self) -> Dict[str, int]:
            return {"<pad>": 0, "<eos>": 1, "omega": 2, "```": 3}

    tok = G4Tokenizer()
    sc = eval_runner.build_stop_criteria(tok)
    assert isinstance(sc, StoppingCriteriaList)
    assert len(sc) == 1
    assert isinstance(sc[0], StopStringCriteria)

    seen_stopping_criteria: List[Any] = []

    class MockModel:
        def __call__(self, input_ids, attention_mask, past_key_values, use_cache=True, logits_to_keep=1):
            # Populate DynamicCache with prefix_len dummy K/V tensors
            seq_len = int(input_ids.shape[1])
            dummy_k = torch.zeros((1, 1, seq_len, 2))
            dummy_v = torch.zeros((1, 1, seq_len, 2))
            past_key_values.update(dummy_k, dummy_v, layer_idx=0)
            return None

        def generate(self, **kwargs):
            seen_stopping_criteria.append(kwargs.get("stopping_criteria"))
            input_ids = kwargs["input_ids"]
            pv = kwargs["past_key_values"]
            extra_k = torch.zeros((1, 1, 2, 2))
            extra_v = torch.zeros((1, 1, 2, 2))
            pv.update(extra_k, extra_v, layer_idx=0)
            return torch.cat([input_ids, torch.tensor([[2, 2]], dtype=torch.long)], dim=1)

    inputs = tok("import Mathlib\ntheorem t : 1 = 1 := by\n", return_tensors="pt")
    with patch.object(eval_runner, "build_stop_criteria", side_effect=AssertionError("Should not rebuild StopStringCriteria")):
        cands, gen_toks, greedy_ids = eval_runner.generate_k_with_prefill_reuse(
            model=MockModel(),
            tokenizer=tok,
            inputs=inputs,
            k_samples=4,
            max_new_tokens=16,
            turn=1,
            stopping_criteria=sc,
        )
    assert len(cands) == 4
    assert len(gen_toks) == 4
    assert greedy_ids == [2, 2]
    assert len(seen_stopping_criteria) == 4
    assert all(item_sc is sc for item_sc in seen_stopping_criteria)


def test_11_live_lean_sorryax_safety_gate() -> None:
    """Gate 1 Lean safety check: C5 InfoTreeDAGWorker MUST reject `sorry` via sorryAx (`verified == False`)."""
    with PersistentLeanInfoTreeWorker(rss_limit_mb=5800.0, rss_anon_limit_mb=2500.0) as worker:
        ver = worker.verify("import Mathlib\n\ntheorem t_sorry : 1 = 1 := by sorry\n", req_id="gate1_sorryax")
    assert ver["verified"] is False, ver
    assert ver.get("has_sorry_ax") is True or ver.get("has_sorry_warning") is True or "sorryAx" in (ver.get("axioms") or [])
