"""Unit, Lean v4.15.0 kernel, 3-tier context management, and fairness audit tests (v32)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from dynadag.folding import (
    FOLDED_STUB_NOTE,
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
from dynadag.folding.dataset_splits import (
    _bucket_for_uuid,
    _load_qwen3_tokenizer,
    normalize_proofnet_item,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_repo_data(*rel_paths: str) -> Path:
    for rel in rel_paths:
        cand = REPO_ROOT / rel
        if cand.exists():
            return cand
    return REPO_ROOT / rel_paths[0]


PILOT_V2_PATH = _resolve_repo_data(
    "outputs/autoresearch_v32/pilot_n20/pilot_dev_20_v2.json",
    "results/pilot_dev_n20/pilot_dev_20_v2.json",
)
SPLIT_MANIFEST_PATH = _resolve_repo_data(
    "outputs/autoresearch_v32/splits/split_manifest.json",
    "results/splits/split_manifest.json",
)
TEST_PREPARED_PATH = _resolve_repo_data(
    "outputs/autoresearch_v32/splits/test_prepared_n220.json",
    "results/splits/test_prepared_n220.json",
)


@pytest.fixture(scope="module")
def lean_worker():
    with PersistentLeanInfoTreeWorker(rss_limit_mb=6500.0, request_timeout_sec=45.0) as w:
        yield w


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    return _load_qwen3_tokenizer()


def test_01_s0_block_roundtrip_and_kernel_soundness(
    lean_worker: PersistentLeanInfoTreeWorker,
) -> None:
    """S0_BLOCK emits `by /- [VERIFIED_FOLDED:{uid}] -/`, splices 1:1, and passes Lean v4.15.0."""
    prefix = """import Mathlib

lemma helper_add_zero (n : ℕ) : n + 0 = n := by
  simp

theorem s0_block_demo (a b : ℕ) (ha : a > 0) : a + b > 0 := by
  have h1 : a ≥ 1 := by
    omega
  have h2 : a + 0 = a := by
    exact helper_add_zero a
  sorry
"""
    dag = lean_worker.extract_dag(prefix, req_id="v32_t01_dag")
    assert dag["ok"] is True, dag

    folder = SoundPropDAGFolder()
    res = folder.fold(prefix, dag, stub_format="S0_BLOCK", tier="tier0")
    assert len(res.folded_node_ids) >= 3
    for uid in res.folded_node_ids:
        assert f"by /- [VERIFIED_FOLDED:{uid}] -/" in res.folded_code
        patch = res.unfold_map[uid]
        assert patch.tier0_text
        assert patch.is_tier1_compaction is False

    prefix_before_frontier = res.folded_code[: -len("  sorry\n")]
    assert "sorry" not in prefix_before_frontier
    assert "exact helper_add_zero a" not in res.folded_code

    completed = prefix_before_frontier + "  omega\n"
    spliced, sp_info = folder.splice_folded_proof(completed, res.unfold_map)
    assert sp_info["all_restored"] is True
    assert sp_info["stub_refill_detected"] is False
    assert sp_info["missing_uids"] == []

    ver = lean_worker.verify(spliced, target_decl="s0_block_demo", req_id="v32_t01_ver")
    assert ver["verified"] is True, ver
    assert ver["has_sorry_ax"] is False
    assert ver.get("has_sorry_warning", False) is False
    assert set(ver["axioms"]).issubset({"propext", "Classical.choice", "Quot.sound"})

    # Stub-refill tampering detection
    tampered = completed.replace(res.unfold_map[res.folded_node_ids[0]].emitted_text, "by trivial", 1)
    _, sp_tampered = folder.splice_folded_proof(tampered, res.unfold_map)
    assert sp_tampered["stub_refill_detected"] is True
    assert res.folded_node_ids[0] in sp_tampered["missing_uids"]


def test_02_suffices_by_and_from_term_mode_roundtrip(
    lean_worker: PersistentLeanInfoTreeWorker,
) -> None:
    """`suffices ... by` avoids double-`by`; `suffices ... from` stays uncorrupted."""
    prefix = """import Mathlib

theorem suffices_by_demo (a b : ℕ) (ha : a ≥ 1) (hb : b ≥ 1) : a + b ≥ 2 := by
  suffices h_suf : a ≥ 1 by
    have h_inner : a + b ≥ 2 := by
      omega
    exact h_inner
  sorry
"""
    dag = lean_worker.extract_dag(prefix, req_id="v32_t02_dag")
    assert dag["ok"] is True, dag

    folder = SoundPropDAGFolder()
    res = folder.fold(prefix, dag, stub_format="S0_BLOCK", tier="tier0")
    assert "by by" not in res.folded_code
    assert "from by" not in res.folded_code
    assert "suffices h_suf : a ≥ 1 by /- [VERIFIED_FOLDED:" in res.folded_code

    completed = res.folded_code[: -len("  sorry\n")] + "  exact ha\n"
    spliced, sp_info = folder.splice_folded_proof(completed, res.unfold_map)
    assert sp_info["all_restored"] is True
    assert "by by" not in spliced
    assert "from by" not in spliced

    ver = lean_worker.verify(spliced, target_decl="suffices_by_demo", req_id="v32_t02_ver")
    assert ver["verified"] is True, ver
    assert ver["has_sorry_ax"] is False

    # Also verify `suffices ... from` term-mode is never converted to `from by`
    term_suf_code = """import Mathlib

theorem suffices_from_demo (a b : ℕ) (ha : a ≥ 1) (hb : b ≥ 1) : a + b ≥ 2 := by
  suffices h_sf : a ≥ 1 from by
    have h_inner : a + b ≥ 2 := by
      omega
    exact h_inner
  sorry
"""
    dag_sf = lean_worker.extract_dag(term_suf_code, req_id="v32_t02_sf")
    assert dag_sf["ok"] is True, dag_sf
    res_sf = folder.fold(term_suf_code, dag_sf, stub_format="S0_BLOCK", tier="tier0")
    assert "from by /-" not in res_sf.folded_code
    assert "by by" not in res_sf.folded_code
    assert "suffices h_sf : a ≥ 1 from by" in res_sf.folded_code
    ver_sf = lean_worker.verify(
        res_sf.folded_code[: -len("  sorry\n")] + "  exact ha\n",
        target_decl="suffices_from_demo",
        req_id="v32_t02_sf_ver",
    )
    assert ver_sf["verified"] is True, ver_sf
    assert ver_sf["has_sorry_ax"] is False


def test_03_adaptive_graph_context_manager(
    lean_worker: PersistentLeanInfoTreeWorker,
    qwen3_tokenizer,
) -> None:
    """Adaptive Trigger: L <= 3200 bit-identical passthrough; L > 3200 (T1 & T2+) <= 3200."""
    mgr = AdaptiveGraphContextManager()

    # 3a. Short item (L <= 3200) -> bit-identical passthrough_full
    short_code = """import Mathlib

theorem short_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by
  have h1 : a ≥ 1 := by
    omega
  sorry
"""
    short_stmt = "import Mathlib\n\ntheorem short_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n  sorry\n"
    short_dag = lean_worker.extract_dag(short_code, req_id="v32_t03_short")
    assert short_dag["ok"] is True

    hist_short = [("  exact Nat.le_add_right _ _", "type mismatch")]
    res_short = mgr.build_prompt_context(
        partial_code=short_code,
        dag_json=short_dag,
        stmt_only=short_stmt,
        tokenizer=qwen3_tokenizer,
        cut_indent="  ",
        history=hist_short,
    )
    assert res_short.mode == "passthrough_full"
    assert res_short.raw_prompt_tokens <= 3200
    assert res_short.final_prompt_tokens == res_short.raw_prompt_tokens
    assert res_short.unfold_map == {}
    assert res_short.folded_uids == []
    assert res_short.compacted_uids == []
    assert FOLDED_STUB_NOTE not in res_short.user_msg

    expected_user = (
        f"Complete the following Lean 4 code:\n\n```lean4\n{short_stmt.rstrip()}\n```"
        + format_full_repair_history_block(hist_short)
    )
    expected_full_prompt = format_prefill_prompt(
        qwen3_tokenizer,
        expected_user,
        extract_partial_prefix(short_code, "  "),
    )
    assert res_short.final_prompt == expected_full_prompt

    # 3b. Long Turn-1 (L > 3200) -> graph_reprompt <= 3200
    long_haves = []
    for i in range(1, 24):
        long_haves.append(
            f"  have h_{i} : a + {i} ≥ {i} := by\n"
            + "\n".join([f"    have h_{i}_{j} : a + {i} + {j} ≥ {i} + {j} := by omega" for j in range(1, 7)])
            + "\n    omega\n"
        )
    long_code = (
        "import Mathlib\n\n"
        "theorem long_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n"
        + "".join(long_haves)
        + "  sorry\n"
    )
    long_stmt = "import Mathlib\n\ntheorem long_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n  sorry\n"
    long_dag = lean_worker.extract_dag(long_code, req_id="v32_t03_long")
    assert long_dag["ok"] is True

    res_long = mgr.build_prompt_context(
        partial_code=long_code,
        dag_json=long_dag,
        stmt_only=long_stmt,
        tokenizer=qwen3_tokenizer,
        cut_indent="  ",
        history=None,
    )
    assert res_long.raw_prompt_tokens > 3200
    assert res_long.mode == "graph_reprompt"
    assert res_long.final_prompt_tokens <= 3200
    assert count_tokens(qwen3_tokenizer, res_long.final_prompt) <= 3200
    assert FOLDED_STUB_NOTE in res_long.user_msg
    assert "/- [VERIFIED_FOLDED:" in res_long.arm_prefix or "-- [compacted:" in res_long.arm_prefix

    # 3c. Turn-2+ repair-history overflow (L <= 3200 on Turn 1, L > 3200 on Turn 2+)
    med_haves = []
    for i in range(1, 14):
        med_haves.append(
            f"  have hm_{i} : a + {i} ≥ {i} := by\n"
            + "\n".join([f"    have hm_{i}_{j} : a + {i} + {j} ≥ {i} + {j} := by omega" for j in range(1, 5)])
            + "\n    omega\n"
        )
    med_code = (
        "import Mathlib\n\n"
        "theorem med_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n"
        + "".join(med_haves)
        + "  sorry\n"
    )
    med_stmt = "import Mathlib\n\ntheorem med_demo (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n  sorry\n"
    med_dag = lean_worker.extract_dag(med_code, req_id="v32_t03_med")
    assert med_dag["ok"] is True

    res_t1 = mgr.build_prompt_context(
        partial_code=med_code,
        dag_json=med_dag,
        stmt_only=med_stmt,
        tokenizer=qwen3_tokenizer,
        cut_indent="  ",
        history=None,
    )
    assert res_t1.raw_prompt_tokens <= 3200
    assert res_t1.mode == "passthrough_full"

    verbose_attempt = "\n".join([f"  have tmp_{k} : a + {k} ≥ {k} := by omega" for k in range(80)])
    verbose_err = "\n".join([f"L{k}:4: tactic 'omega' failed on goal {k}" for k in range(40)])
    res_t2 = mgr.build_prompt_context(
        partial_code=med_code,
        dag_json=med_dag,
        stmt_only=med_stmt,
        tokenizer=qwen3_tokenizer,
        cut_indent="  ",
        history=[(verbose_attempt, verbose_err), (verbose_attempt, verbose_err)],
    )
    assert res_t2.raw_prompt_tokens > 3200
    assert res_t2.mode == "graph_reprompt"
    assert res_t2.final_prompt_tokens <= 3200
    assert count_tokens(qwen3_tokenizer, res_t2.final_prompt) <= 3200


def test_04_tier1_4step_cascade_on_fa056eda_and_synthetic(
    lean_worker: PersistentLeanInfoTreeWorker,
    qwen3_tokenizer,
) -> None:
    """4-Step Tier 1 Compaction Cascade strictly enforces <= 3200 on ultra-long `fa056eda`, with/without protected_uids."""
    assert PILOT_V2_PATH.exists(), f"Missing pilot data: {PILOT_V2_PATH}"
    pilot_data = json.loads(PILOT_V2_PATH.read_text(encoding="utf-8"))
    items = pilot_data if isinstance(pilot_data, list) else pilot_data.get("items", [])
    fa_matches = [it for it in items if str(it.get("uuid", "")).startswith("fa056eda")]
    assert fa_matches, "fa056eda not found in pilot_dev_20_v2.json"
    fa_item = fa_matches[0]

    dag = lean_worker.extract_dag(fa_item["partial_code"], req_id="v32_t04_fa056eda")
    assert dag["ok"] is True, dag

    mgr = AdaptiveGraphContextManager()
    # 1) Without uncompacted_uids
    res_no_prot = mgr.build_prompt_context(
        partial_code=fa_item["partial_code"],
        dag_json=dag,
        stmt_only=fa_item["stmt_only"],
        tokenizer=qwen3_tokenizer,
        cut_indent=fa_item.get("cut_indent", "  "),
    )
    assert res_no_prot.mode == "graph_reprompt"
    assert res_no_prot.raw_prompt_tokens > 8000
    assert res_no_prot.final_prompt_tokens <= 3200
    assert count_tokens(qwen3_tokenizer, res_no_prot.final_prompt) <= 3200

    # 2) With uncompacted_uids (protected_uids passed BEFORE Tier 1 compaction)
    protected = set(res_no_prot.compacted_uids[:2]) or {
        str(n["uid"]) for n in dag["nodes"] if n.get("foldable")
    }
    protected = set(list(protected)[:2])
    res_with_prot = mgr.build_prompt_context(
        partial_code=fa_item["partial_code"],
        dag_json=dag,
        stmt_only=fa_item["stmt_only"],
        tokenizer=qwen3_tokenizer,
        cut_indent=fa_item.get("cut_indent", "  "),
        uncompacted_uids=protected,
    )
    assert res_with_prot.mode == "graph_reprompt"
    assert res_with_prot.final_prompt_tokens <= 3200
    assert count_tokens(qwen3_tokenizer, res_with_prot.final_prompt) <= 3200
    assert protected.isdisjoint(set(res_with_prot.compacted_uids))

    # 3) Explicit Step 3 (comment stripping preserving markers) & Step 4 (tail hard cap)
    folder = SoundPropDAGFolder(token_counter=lambda s: count_tokens(qwen3_tokenizer, s))
    comment_heavy_prefix = (
        "import Mathlib\n\n"
        + "\n".join([f"-- verbose commentary line {k} explaining mathematical intuition" for k in range(30)])
        + "\ntheorem step34_demo (a : ℕ) : a + 0 = a := by\n"
        + "  have h_small : a ≥ 0 := by\n    omega\n"
        + "  sorry\n"
    )
    dag_c = lean_worker.extract_dag(comment_heavy_prefix, req_id="v32_t04_step34")
    assert dag_c["ok"] is True

    # Step 3 should strip non-marker comments while preserving markers
    fold_step3 = folder.fold(
        comment_heavy_prefix,
        dag_c,
        budget_tokens=80,
        stub_format="S0_BLOCK",
        tier="tier0_plus_tier1",
        min_body_tokens=0,
        keep_tail_tokens=0,
    )
    assert fold_step3.folded_tokens <= 80
    assert fold_step3.metadata.get("comments_stripped") is True
    assert "verbose commentary line" not in fold_step3.folded_code
    for p in fold_step3.unfold_map.values():
        assert p.emitted_text in fold_step3.folded_code

    # Step 4 tight budget forces deterministic tail-preserving hard cap <= budget
    fold_step4 = folder.fold(
        fa_item["partial_code"],
        dag,
        budget_tokens=450,
        stub_format="S0_BLOCK",
        tier="tier0_plus_tier1",
        min_body_tokens=45,
        keep_tail_tokens=250,
        protected_uids=protected,
    )
    assert fold_step4.metadata.get("tail_hard_capped") is True
    assert fold_step4.folded_tokens <= 450
    assert "[TRUNCATED_HISTORY]" in fold_step4.folded_code


def test_05_uncompact_by_errors_and_skip_tier1_splice(
    lean_worker: PersistentLeanInfoTreeWorker,
) -> None:
    """Error-driven Un-Compaction: restores Tier-1 signatures, ignores this/_, disambiguates shadowed names, never unfolds Prop bodies."""
    code = """import Mathlib

theorem uncompact_demo (a b : ℕ) (ha : a ≥ 2) (hb : b ≥ 3) : a + b ≥ 5 := by
  have h_unused : a + 1 ≥ 3 := by
    have h_u1 : a ≥ 2 := by omega
    omega
  have h : a ≥ 1 := by
    have h_a1 : a ≥ 1 := by omega
    omega
  have h : b ≥ 3 := by
    have h_b1 : b ≥ 3 := by omega
    omega
  have h_kept : a ≥ 2 := by
    have h_k1 : a ≥ 2 := by omega
    omega
  have : b ≥ 1 := by
    omega
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="v32_t05_dag")
    assert dag["ok"] is True, dag

    # Anchor only the final anonymous `have :`, compact the earlier `have`s while keeping `h_kept` Tier-0
    folder = SoundPropDAGFolder()
    res = folder.fold(
        code,
        dag,
        budget_tokens=56,
        stub_format="S0_BLOCK",
        tier="tier0_plus_tier1",
        min_body_tokens=0,
        keep_tail_tokens=8,
    )
    assert len(res.compacted_sig_ids) >= 3, f"Expected >=3 compacted haves, got {res.compacted_sig_ids}"

    # Ensure we also have a non-compacted Tier-0 S0_BLOCK patch in unfold_map to test non-unfolding
    tier0_only_uids = [uid for uid, p in res.unfold_map.items() if not p.is_tier1_compaction]
    assert tier0_only_uids, "Expected at least one non-compacted Tier-0 S0_BLOCK patch"
    t0_uid = tier0_only_uids[0]
    t0_stub = res.unfold_map[t0_uid].emitted_text
    assert t0_stub.startswith("by /- [VERIFIED_FOLDED:")

    # 1) skip_tier1_compacted=True keeps Tier-1 `-- [compacted:uid]` omitted for Stage B probe
    completed = res.folded_code[: -len("  sorry\n")] + "  exact Nat.add_le_add ha h\n"
    probe_code, probe_info = folder.splice_folded_proof(
        completed, res.unfold_map, skip_tier1_compacted=True
    )
    assert probe_info["all_restored"] is True
    assert probe_info["stub_refill_detected"] is False
    assert set(probe_info["skipped_tier1_uids"]) == set(res.compacted_sig_ids)
    for cuid in res.compacted_sig_ids:
        assert f"-- [compacted:{cuid}]" in probe_code
    assert res.unfold_map[t0_uid].original_text in probe_code

    ver_probe = lean_worker.verify(probe_code, target_decl="uncompact_demo", req_id="v32_t05_probe")
    assert ver_probe["verified"] is False
    assert any("unknown identifier" in e for e in ver_probe.get("errors", []))

    # 2) Ignore "this" and "_" AND never unfold Prop bodies on `type mismatch`
    umap_noop = copy.deepcopy(res.unfold_map)
    noop_errors = [
        "L5:3: unknown identifier 'this'",
        "L6:3: unknown identifier '_'",
        "L10:4: type mismatch\n  h_kept\nhas type a ≥ 2",
    ]
    out_noop, restored_noop = folder.uncompact_by_errors(res.folded_code, umap_noop, noop_errors)
    assert restored_noop == []
    assert out_noop == res.folded_code
    assert t0_stub in out_noop

    # 3) Disambiguate shadowed `have h` by L<line>:<col>: proximity
    h_compacted_patches = [
        p for p in res.unfold_map.values() if p.is_tier1_compaction and p.decl_name == "h"
    ]
    assert len(h_compacted_patches) == 2, f"Expected 2 shadowed `h` patches, got {h_compacted_patches}"
    h_early, h_late = sorted(h_compacted_patches, key=lambda p: p.rep_start)

    # Error at the bottom (`sorry` line) should restore ONLY the later shadowed `h`, not `h_early`
    lines_stub = res.folded_code.splitlines()
    sorry_line_no = next(i + 1 for i, ln in enumerate(lines_stub) if "sorry" in ln)
    umap_shadow = copy.deepcopy(res.unfold_map)
    out_shadow, restored_shadow = folder.uncompact_by_errors(
        res.folded_code,
        umap_shadow,
        [f"L{sorry_line_no}:8: unknown identifier 'h'"],
    )
    assert restored_shadow == [h_late.uid]
    assert f"-- [compacted:{h_early.uid}]" in out_shadow
    assert f"-- [compacted:{h_late.uid}]" not in out_shadow
    assert umap_shadow[h_late.uid].tier0_text in out_shadow
    assert umap_shadow[h_late.uid].is_tier1_compaction is False
    assert t0_stub in out_shadow  # Prop body still folded!

    # 4) Also verify `unknown free variable` & `unknown constant` patterns
    unused_patch = next(p for p in res.unfold_map.values() if p.decl_name == "h_unused")
    umap_fvar = copy.deepcopy(res.unfold_map)
    out_fvar, restored_fvar = folder.uncompact_by_errors(
        res.folded_code,
        umap_fvar,
        [f"L{sorry_line_no}:5: unknown free variable 'h_unused'"],
    )
    assert restored_fvar == [unused_patch.uid]
    assert umap_fvar[unused_patch.uid].tier0_text in out_fvar

    # Synthetic unknown constant check
    const_patch = FoldPatch(
        uid="n_const",
        kind="helper_lemma",
        name="helper_const_x",
        rep_start=0,
        rep_end=30,
        original_text="lemma helper_const_x : True := by trivial",
        emitted_text="-- [compacted:n_const]",
        is_tier1_compaction=True,
        tier0_text="lemma helper_const_x : True := by /- [VERIFIED_FOLDED:n_const] -/",
        decl_name="helper_const_x",
    )
    umap_const = {"n_const": const_patch}
    out_const, restored_const = folder.uncompact_by_errors(
        "-- [compacted:n_const]\ntheorem t : True := by exact helper_const_x\n",
        umap_const,
        ["L2:29: unknown constant 'helper_const_x'"],
    )
    assert restored_const == ["n_const"]
    assert "by /- [VERIFIED_FOLDED:n_const] -/" in out_const
    assert "trivial" not in out_const  # Prop body NEVER unfolded!


def test_06_baselines_contract(
    lean_worker: PersistentLeanInfoTreeWorker,
    qwen3_tokenizer,
) -> None:
    """Baselines: StripCommentsBaseline lexer accuracy, SlidingWindow final-header split, Syntactic transform_with_map."""
    # 6a. StripCommentsBaseline
    commented_code = r"""import Mathlib

-- Top-level line comment to remove
/- Outer block comment
   /- Nested block comment -/
   still inside outer comment
-/
theorem strip_demo (h' : 1 + 1 = 2) : String.length "-- keep /- nested -/ \"quoted\"" > 0 := by
  let ch : Char := '\'' -- trailing comment
  have h'' : ch = '\'' := rfl
  decide
"""
    stripped = StripCommentsBaseline().transform(commented_code)
    assert "Top-level line comment" not in stripped
    assert "Nested block comment" not in stripped
    assert "trailing comment" not in stripped
    assert '"-- keep /- nested -/ \\"quoted\\""' in stripped
    assert "h' : 1 + 1 = 2" in stripped
    assert "h'' : ch = '\\''" in stripped
    ver_strip = lean_worker.verify(stripped, target_decl="strip_demo", req_id="v32_t06_strip")
    assert ver_strip["verified"] is True, ver_strip

    # 6b. SlidingWindowRecentBaseline splits at FINAL top-level theorem header, not early helper lemma
    multi_lemma_code = (
        "import Mathlib\n\n"
        "lemma early_helper (n : ℕ) : n + 0 = n := by\n"
        "  simp\n\n"
        "theorem final_target (a b : ℕ) (ha : a ≥ 1) : a + b ≥ 1 := by\n"
        + "\n".join([f"  have h_{k} : a + {k} ≥ {k} := by omega" for k in range(1, 35)])
        + "\n  sorry\n"
    )
    sw = SlidingWindowRecentBaseline(tokenizer=qwen3_tokenizer)
    hdr, body = sw._split_final_header(multi_lemma_code)
    assert "theorem final_target" in hdr
    assert "lemma early_helper" not in hdr
    assert "import Mathlib" in hdr

    budget = 110
    sw_out = sw.transform(multi_lemma_code, budget_tokens=budget)
    assert "theorem final_target" in sw_out
    assert "lemma early_helper" not in sw_out
    assert "-- [TRUNCATED_HISTORY]" in sw_out
    assert "h_34" in sw_out
    assert count_tokens(qwen3_tokenizer, sw_out) <= budget
    # Passthrough when already within generous budget
    assert sw.transform(multi_lemma_code, budget_tokens=5000) == multi_lemma_code

    # 6c. SyntacticG1G2FixedBaseline.transform_with_map()
    syn_code = """import Mathlib

theorem syn_demo (a b : ℕ) : a + b = b + a := by
  have h1 : a + 0 = a := by
    simp
  have h2 : b + 0 = b := by
    simp
  sorry
"""
    syn_baseline = SyntacticG1G2FixedBaseline()
    syn_folded, syn_map = syn_baseline.transform_with_map(syn_code)
    assert syn_folded == syn_baseline.transform(syn_code)
    assert len(syn_map) == 2
    assert ":= by sorry /- syn0 -/" in syn_folded
    assert ":= by sorry /- syn1 -/" in syn_folded

    spliced_syn, sp_syn_info = SoundPropDAGFolder.splice_folded_proof(syn_folded, syn_map)
    assert sp_syn_info["all_restored"] is True
    assert spliced_syn == syn_code


def test_07_fairness_and_proofnet_contract(qwen3_tokenizer) -> None:
    """Audit SHA-256 partition rule, ProofNet normalization, and shared repair budget parity."""
    assert _bucket_for_uuid("fa056eda-ad01-5ac2-b519-e6ab97812699") == "dev"
    pn_norm = normalize_proofnet_item(
        {
            "name": "exercise_1_1",
            "split": "test",
            "header": "import Mathlib",
            "formal_statement": "theorem ex1 (x : ℝ) : x = x :=",
            "informal_prefix": "/-- Prove x = x. -/",
        }
    )
    assert pn_norm["dataset_source"] == "proofnet_lean4_test"
    assert pn_norm["cut_indent"] == "  "
    assert pn_norm["stmt_only"] == pn_norm["partial_code"]
    assert "informal_prefix" not in pn_norm["partial_code"]
    assert "Prove x = x" not in pn_norm["partial_code"]
    assert pn_norm["partial_code"].endswith(":= by\n  sorry\n")

    # Identical repair history cap utility
    hist = [("  omega", "L5:2: tactic failed")] * 5
    blk = build_repair_history_block(hist, qwen3_tokenizer, max_history_tokens=120)
    assert count_tokens(qwen3_tokenizer, blk) <= 120


def test_08_m2_split_manifest_and_prepared_audit() -> None:
    """Audit M2 generated `split_manifest.json` and `test_prepared_n220.json` for zero leakage & exact quotas."""
    if not SPLIT_MANIFEST_PATH.exists() or not TEST_PREPARED_PATH.exists():
        pytest.skip("M2 split files not yet generated under outputs/autoresearch_v32/splits/")

    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    prepared = json.loads(TEST_PREPARED_PATH.read_text(encoding="utf-8"))

    dev_items = manifest["dev_items"]
    test_items = manifest["test_items"]
    pn_items = manifest["proofnet_v415_probe"]["probe_items"]

    dev_uuids = {r["uuid"] for r in dev_items}
    test_uuids = {r["uuid"] for r in test_items}
    assert dev_uuids.isdisjoint(test_uuids), "Dev/Test UUID overlap detected!"

    # Partition rule: sha256(uuid) % 100 < 20 for dev; >= 20 for all 200 NuminaMath test items
    for u in dev_uuids:
        assert int(hashlib.sha256(u.encode("utf-8")).hexdigest(), 16) % 100 < 20
    for u in test_uuids:
        assert int(hashlib.sha256(u.encode("utf-8")).hexdigest(), 16) % 100 >= 20

    # Stratified counts: 75 / 75 / 50 + 20 ProofNet = 220
    counts = manifest["stats"]["test_counts"]
    assert counts["1.5k_2.5k"] == 75
    assert counts["2.5k_4.0k"] == 75
    assert counts["gt_4.0k"] == 50
    assert len(test_items) == 200
    assert len(pn_items) == 20

    # Zero duplicate sha1(code)
    all_sha1 = [r["sha1_code"] for r in dev_items + test_items]
    assert len(all_sha1) == len(set(all_sha1)), "Duplicate sha1(code) detected!"

    # Prepared N=220 suite checks
    prep_items = prepared if isinstance(prepared, list) else prepared.get("items", [])
    assert len(prep_items) == 220
    prep_numina = [it for it in prep_items if it.get("dataset_source") != "proofnet_lean4_test"]
    prep_pn = [it for it in prep_items if it.get("dataset_source") == "proofnet_lean4_test"]
    assert len(prep_numina) == 200
    assert len(prep_pn) == 20
    assert {it["uuid"] for it in prep_numina} == test_uuids
    for it in prep_items:
        assert it.get("partial_code")
        assert it.get("partial_prefix") is not None
        assert it.get("stmt_only")
        assert it.get("cut_indent")
        assert isinstance(it.get("dag"), dict)
        assert it["dag"].get("ok") is True
