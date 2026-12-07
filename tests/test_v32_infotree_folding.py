"""Live Lean v4.15.0 + Mathlib unit and round-trip tests for SoundPropDAGFolder (v32)."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pytest

from dynadag.folding import (
    ApolloSublemmaIsolationBaseline,
    DSPHaveSorryExtractionBaseline,
    ErrorOnlyPruningBaseline,
    FullContextBaseline,
    PersistentLeanInfoTreeWorker,
    SlidingWindowRecentBaseline,
    SoundPropDAGFolder,
    SublemmaIsolationBaseline,
    SyntacticG1G2FixedBaseline,
)


@pytest.fixture(scope="module")
def lean_worker():
    with PersistentLeanInfoTreeWorker(rss_limit_mb=6500.0, request_timeout_sec=45.0) as w:
        yield w


def test_01_prop_have_fold_and_lossless_splice(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    prefix = """import Mathlib

lemma helper_zero (n : ℕ) : n + 0 = n := by
  simp

theorem main_demo (a b : ℕ) (ha : a > 0) : a + b > 0 := by
  have h1 : a ≥ 1 := ha
  have : a + 0 = a := by
    exact helper_zero a
  sorry
"""
    dag = lean_worker.extract_dag(prefix, req_id="t01")
    assert dag["ok"] is True
    assert dag["worker_rss_mb"] < 6500.0
    foldable_kinds = [n["kind"] for n in dag["nodes"] if n["foldable"]]
    assert "helper_lemma" in foldable_kinds
    assert foldable_kinds.count("have") >= 2

    folder = SoundPropDAGFolder()
    # 1) Theorem 1 Kernel Equivalence View (S1)
    res_s1 = folder.fold(prefix, dag, stub_format="S1", tier="tier0")
    assert len(res_s1.folded_node_ids) >= 3
    assert "exact helper_zero a" not in res_s1.folded_code
    dag_folded = lean_worker.extract_dag(res_s1.folded_code, req_id="t01_folded")
    assert dag_folded["ok"] is True
    assert not dag_folded["has_errors"], dag_folded["messages"]
    assert len(dag_folded["open_goals"]) >= 1
    folded_targets = [g["target_pp"] for g in dag_folded["open_goals"]]
    assert dag["open_goals"][-1]["target_pp"] in folded_targets

    completed_s1 = res_s1.folded_code[:-len("  sorry\n")] + "  omega\n"
    spliced_s1, sp_info1 = folder.splice_folded_proof(completed_s1, res_s1.unfold_map)
    assert sp_info1["all_restored"] is True
    ver1 = lean_worker.verify(spliced_s1, target_decl="main_demo", req_id="t01_ver1")
    assert ver1["verified"] is True, ver1
    assert ver1["has_sorry_ax"] is False
    assert set(ver1["axioms"]).issubset({"propext", "Classical.choice", "Quot.sound"})

    # 2) Zero-Sorry LLM Prompt View (S0_NoSorry) + Lossless U-Splice
    res_s0 = folder.fold(prefix, dag, stub_format="S0", tier="tier0")
    assert len(res_s0.folded_node_ids) >= 3
    # Zero `sorry` inside folded prefix before frontier
    prefix_before_frontier = res_s0.folded_code[:-len("  sorry\n")]
    assert "sorry" not in prefix_before_frontier
    assert "[VERIFIED_FOLDED:" in prefix_before_frontier
    completed_s0 = prefix_before_frontier + "  omega\n"
    spliced_s0, sp_info0 = folder.splice_folded_proof(completed_s0, res_s0.unfold_map)
    assert sp_info0["all_restored"] is True
    ver0 = lean_worker.verify(spliced_s0, target_decl="main_demo", req_id="t01_ver0")
    assert ver0["verified"] is True, ver0
    assert ver0["has_sorry_ax"] is False


def test_02_type_let_never_folded(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    code = """import Mathlib

theorem let_prop_guard (a : ℕ) : a + 2 > a := by
  let k : ℕ := a + 2
  have hk : k = a + 2 := rfl
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t02")
    assert dag["ok"] is True
    let_nodes = [n for n in dag["nodes"] if n["kind"] == "let"]
    assert len(let_nodes) == 1
    assert let_nodes[0]["is_prop"] is False
    assert let_nodes[0]["foldable"] is False

    res = SoundPropDAGFolder().fold(code, dag, stub_format="S1")
    assert "let k : ℕ := a + 2" in res.folded_code
    assert let_nodes[0]["uid"] in res.protected_type_ids


def test_03_mvar_coupled_never_folded(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    # Existential witness introduces metavariable `?w` refined later; coupled block stays unfolded
    code = """import Mathlib

theorem mvar_coupling_guard : ∃ x : ℕ, x = 7 := by
  refine ⟨?w, ?h⟩
  case w => exact 7
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t03")
    assert dag["ok"] is True
    res = SoundPropDAGFolder().fold(code, dag, stub_format="S1")
    assert "exact 7" in res.folded_code

    # Explicitly test MVar guard when an open MVar appears inside a node's type/proof
    synthetic_dag = {
        "nodes": [
            {
                "uid": "n_mvar",
                "kind": "have",
                "name": "hm",
                "span_start": 48,
                "span_end": 75,
                "body_start": 65,
                "body_end": 75,
                "has_explicit_type": True,
                "is_prop": True,
                "is_closed": False,
                "has_error": False,
                "coupled_open_mvars": ["_uniq.999"],
                "leaks_fvars": False,
                "foldable": False,
            }
        ],
        "open_goals": [],
    }
    res2 = SoundPropDAGFolder().fold(code, synthetic_dag)
    assert "n_mvar" in res2.protected_mvar_ids
    assert res2.folded_node_ids == []


def test_04_escaping_obtain_protected(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    code = """import Mathlib

theorem obtain_escape_guard (h : ∃ k : ℕ, k > 3) : ∃ m : ℕ, m > 2 := by
  obtain ⟨k, hk⟩ := h
  have hk2 : k > 2 := by omega
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t04")
    assert dag["ok"] is True
    obtain_nodes = [n for n in dag["nodes"] if n["kind"] == "obtain"]
    for on in obtain_nodes:
        assert on["foldable"] is False

    res = SoundPropDAGFolder().fold(code, dag)
    assert "obtain ⟨k, hk⟩ := h" in res.folded_code

    # Also test destructuring `have ⟨k, hk⟩ := h` (C5 pattern destructuring guard)
    code_pat = """import Mathlib

theorem have_pat_guard (h : ∃ k : ℕ, k > 3) : ∃ m : ℕ, m > 2 := by
  have ⟨k, hk⟩ := h
  sorry
"""
    dag_pat = lean_worker.extract_dag(code_pat, req_id="t04b")
    assert dag_pat["ok"] is True
    res_pat = SoundPropDAGFolder().fold(code_pat, dag_pat)
    assert "have ⟨k, hk⟩ := h" in res_pat.folded_code


def test_05_typeless_have_safely_skipped(
    lean_worker: PersistentLeanInfoTreeWorker,
) -> None:
    """Upgraded C4: typeless `have h := ...` stays unfolded to prevent pp.explicit explosion."""
    code = """import Mathlib

theorem typeless_guard (a b : ℕ) : a + b = b + a := by
  have hcomm := Nat.add_comm a b
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t05")
    assert dag["ok"] is True
    h_nodes = [n for n in dag["nodes"] if n["name"] == "hcomm"]
    assert len(h_nodes) == 1
    assert h_nodes[0]["has_explicit_type"] is False
    assert h_nodes[0]["foldable"] is False

    folder = SoundPropDAGFolder()
    res = folder.fold(code, dag, stub_format="S0")
    assert "have hcomm := Nat.add_comm a b" in res.folded_code
    assert res.folded_node_ids == []


def test_06_hidden_tactic_deps_captured(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    code = """import Mathlib

theorem linarith_dep_capture (x : ℝ) (hx : x = 2) : x ^ 2 + 1 = 5 := by
  have h1 : x ^ 2 = 4 := by nlinarith [hx]
  have hsum : x ^ 2 + 1 = 5 := by linarith [h1]
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t06")
    assert dag["ok"] is True
    by_name = {n["name"]: n for n in dag["nodes"]}
    assert "h1" in by_name and "hsum" in by_name
    h1_fvar = by_name["h1"]["fvar_id"]
    assert h1_fvar != ""
    assert h1_fvar in by_name["hsum"]["dep_fvars"]


def test_07_real_numinamath_long_proofs_roundtrip(
    lean_worker: PersistentLeanInfoTreeWorker,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parquets = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--AI-MO--NuminaMath-LEAN/snapshots/*/*/*.parquet"
        )
    )
    candidate_codes: list[str] = []
    if parquets:
        import pyarrow.parquet as pq

        table = pq.read_table(parquets[0], columns=["uuid", "formal_ground_truth"])
        for i in range(table.num_rows):
            code = table["formal_ground_truth"][i].as_py() or ""
            if len(code) >= 5500 and "sorry" not in code and code.count("have ") >= 4:
                candidate_codes.append(code)
                if len(candidate_codes) >= 25:
                    break
    else:
        prepared_candidates = [
            repo_root / "outputs/autoresearch_v32/splits/test_prepared_n220.json",
            repo_root / "results/splits/test_prepared_n220.json",
        ]
        prep_path = next((p for p in prepared_candidates if p.exists()), None)
        assert prep_path is not None, (
            "Neither NuminaMath-LEAN parquet in HF cache nor test_prepared_n220.json found"
        )
        data = json.loads(prep_path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("items", [])
        for it in items:
            code = str(it.get("ground_truth_code") or "")
            if len(code) >= 5500 and "sorry" not in code and code.count("have ") >= 4:
                candidate_codes.append(code)
                if len(candidate_codes) >= 25:
                    break

    tested = 0
    for i, code in enumerate(candidate_codes):
        ver_raw = lean_worker.verify(code, req_id=f"nm_raw_{i}")
        if not ver_raw.get("verified", False):
            continue
        dag = lean_worker.extract_dag(code, req_id=f"nm_dag_{i}")
        assert dag["ok"] is True
        folder = SoundPropDAGFolder()
        res = folder.fold(code, dag, stub_format="S1", tier="tier0")
        if not res.folded_node_ids:
            continue
        assert res.rho_bytes < 0.85, f"Expected meaningful compression, got {res.rho_bytes:.3f}"
        spliced, sp_info = folder.splice_folded_proof(res.folded_code, res.unfold_map)
        assert sp_info["all_restored"] is True
        assert spliced == code
        ver_back = lean_worker.verify(spliced, req_id=f"nm_back_{i}")
        assert ver_back["verified"] is True, ver_back
        tested += 1
        if tested >= 5:
            break
    assert tested == 5, f"Only verified {tested}/5 real long NuminaMath-LEAN roundtrips"


def test_08_baselines_and_utf8_roundtrip(lean_worker: PersistentLeanInfoTreeWorker) -> None:
    code = """import Mathlib

-- 다국어 주석과 기호 테스트: ∀ ∃ ℝ ℕ · ∑
theorem utf8_demo (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h₁ : 0 ≤ a + b := by linarith
  have h₂ : a + b ≥ 0 := h₁
  sorry
"""
    dag = lean_worker.extract_dag(code, req_id="t08")
    assert dag["ok"] is True
    folder = SoundPropDAGFolder()
    res = folder.fold(code, dag, stub_format="S0")
    assert "-- 다국어 주석과 기호 테스트: ∀ ∃ ℝ ℕ · ∑" in res.folded_code
    assert "by -- [VERIFIED_FOLDED:" in res.folded_code
    spliced, sp_info = folder.splice_folded_proof(res.folded_code, res.unfold_map)
    assert sp_info["all_restored"] is True
    assert spliced == code

    # Exercise all baselines cleanly
    assert FullContextBaseline().transform(code) == code
    p_eo, ctx_eo = ErrorOnlyPruningBaseline().build_repair_prompt(code, "bad", "tactic failed")
    assert p_eo == code and "LATEST_ERROR" in (ctx_eo or "")
    sw = SlidingWindowRecentBaseline().transform(code, budget_tokens=20)
    assert "theorem utf8_demo" in sw
    syn = SyntacticG1G2FixedBaseline().transform(code)
    assert "/- syn0 -/" in syn
    iso, span = SublemmaIsolationBaseline().isolate(code, error_line=6)
    assert "[APOLLO_ISOLATED_SUBGOAL]" in iso and span is not None
    dsp = DSPHaveSorryExtractionBaseline().transform(code)
    assert "sorry" in dsp
