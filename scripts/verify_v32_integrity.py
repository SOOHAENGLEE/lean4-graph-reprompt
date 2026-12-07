#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent Integrity & Kernel Verifier for v32 3-Tier InfoTree Context Management
(`scripts/verify_v32_integrity.py`).

Enforces SPEC.md §5.1 end-to-end (parameterized for Option B `N=120, max_turns=2` and
expandable to `N=220, max_turns=3`):
  1. Zero-leakage split & prepared suite invariants (`split_manifest.json` + `test_prepared_n220.json`)
     AND deterministic first-k slice provenance (`eval_n120_slice.json` vs `--slice-spec`, zero cherry-picking).
  2. Turn-t completeness, required JSONL schemas, `<= 3200` budget cap on `Graph_RePrompt` &
     `Sliding_Window_Recent`, `passthrough_full` bit-identity when `L <= 3200`, `verified_code_kind`
     invariants, and zero `sorry`/`admit`/stub-refill tampering in any `verified=True` completion.
  3. Independent re-aggregation from raw `turn{t}_gen.jsonl` and `turn{t}_ver.jsonl` against
     `eval_n{N}_summary.json` (all 8 stratified cohorts: `overall_n{N}`, `numinamath_n{N_nm}`,
     `1.5k_2.5k`, `2.5k_4.0k`, `gt_4.0k`, `proofnet_probe`, `L_le_3200`, `L_gt_3200`; per-turn
     Pass@1/Pass@4, OOM counts & turn events, token distributions, VRAM/latency, candidate-slot
     & greedy `s_idx=0` taxonomies, `Graph_RePrompt` telemetry, and paired Bootstrap 95% CI /
     McNemar / Wilcoxon tests). Also validates `eval_n{N}_per_item.json` if present.
  4. Direct Lean `v4.15.0` (`PersistentLeanInfoTreeWorker`) re-verification of winning completions
     (`--reverify-passing` for all, or deterministic `--spot-check N`), confirming `verified=True`
     and zero `sorryAx`.
  5. Contextual row-by-row LaTeX `.tex` table number parity audit against `eval_n{N}_summary.json`
     (`table1_main_5way_n{N}.tex` and `table2_stratified_and_turns.tex`).

Exits 0 iff all assertions pass, and writes `verify_v32_integrity_log.txt`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynadag.folding.infotree_client import PersistentLeanInfoTreeWorker  # noqa: E402

DEFAULT_SLICE_SPEC = "1.5k_2.5k:30,2.5k_4.0k:30,gt_4.0k:40,proofnet_probe:20"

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
TAXONOMY_KEYS: Tuple[str, ...] = (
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

REQUIRED_GEN_KEYS: Set[str] = {
    "turn",
    "uuid",
    "arm",
    "prompt_tokens",
    "prompt_sha256",
    "reused_from_arm",
    "oom",
    "oom_inferred_monotonic",
    "gpu_ms",
    "peak_vram_mb",
    "completions",
    "gen_tokens",
    "sorry_contagion_flags",
    "mode",
    "folded_uids",
    "compacted_uids",
    "tail_hard_capped",
    "comments_stripped",
    "uncompacted_uids_in",
}
REQUIRED_VER_KEYS: Set[str] = {
    "turn",
    "uuid",
    "arm",
    "oom",
    "pass1",
    "pass4",
    "cand_results",
    "verified_code_kind",
    "probe_ran",
    "uncompaction_triggered",
    "newly_uncompacted_uids",
    "error_category",
    "lean_ms_total",
    "worker_rss_mb",
}
REQUIRED_CAND_KEYS: Set[str] = {
    "idx",
    "verified",
    "stub_refill",
    "sorry_contagion",
    "tactics",
    "first_error",
    "error_category",
}

SORRY_RE = re.compile(r"\b(sorry|admit)\b")
SYN_MARKER_RE = re.compile(r"/-\s*syn\d+\s*-/")
STUB_SUBSTRINGS = (
    "VERIFIED_FOLDED",
    "folded:",
    "compacted:",
    "TRUNCATED_HISTORY",
    "/- verified -/",
)

TOL_PCT = 1e-2
TOL_PVAL = 1e-4
TOL_TOK = 0.05


def _load_json(path: Path) -> Dict[str, Any]:
    assert path.exists(), f"Missing required JSON file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _bucket_for_uuid(uid: str) -> str:
    h = int(hashlib.sha256(uid.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if h < 20 else "test"


def _load_jsonl_strict(path: Path, expected_turn: int) -> Dict[Tuple[str, str], Dict[str, Any]]:
    assert path.exists(), f"Missing required JSONL file: {path}"
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, ln in enumerate(f, start=1):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            assert int(obj.get("turn", -1)) == expected_turn, (
                f"{path.name}:{line_no} expected turn={expected_turn}, got {obj.get('turn')}"
            )
            uid = str(obj.get("uuid", ""))
            arm = str(obj.get("arm", ""))
            assert uid and arm in ARMS, f"{path.name}:{line_no} invalid (uuid={uid!r}, arm={arm!r})"
            key = (uid, arm)
            assert key not in records, f"{path.name}:{line_no} duplicate record for {key}"
            records[key] = obj
    return records


def _assert_close(ctx: str, actual: float, expected: float, tol: float) -> None:
    diff = abs(float(actual) - float(expected))
    assert diff <= tol, f"[{ctx}] mismatch: recomputed={actual} vs summary={expected} (|diff|={diff} > tol={tol})"


def _has_forbidden_stub_or_sorry(text: str) -> Optional[str]:
    if SORRY_RE.search(text):
        return "sorry/admit keyword"
    for marker in STUB_SUBSTRINGS:
        if marker in text:
            return f"stub marker '{marker}'"
    if SYN_MARKER_RE.search(text):
        return "syntactic stub marker '/- synN -/'"
    return None


def classify_error_category(
    verified: bool,
    oom: bool = False,
    stub_refill: bool = False,
    sorry_contagion: bool = False,
    first_error: str = "",
) -> str:
    if verified:
        return "PASS"
    if oom:
        return "oom"
    if stub_refill:
        return "stub_refill"
    low = (first_error or "").lower()
    if sorry_contagion or "sorry" in low or "admit" in low or "sorryax" in low:
        return "sorry_contagion"
    if (
        "unknown identifier" in low
        or "unknown constant" in low
        or "unknown free variable" in low
    ):
        return "unknown_identifier"
    if (
        "type mismatch" in low
        or "application type mismatch" in low
        or "function expected" in low
    ):
        return "type_mismatch"
    if (
        "tactic" in low
        or "unsolved goals" in low
        or "failed to synthesize" in low
        or "no goals to be solved" in low
    ):
        return "tactic_failed"
    if "expected" in low or "unexpected token" in low or "invalid syntax" in low:
        return "syntax_error"
    return "timeout_or_other"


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


def _finalize_taxonomy(counts: Dict[str, int], denom: int) -> Dict[str, Any]:
    return {
        "total": int(denom),
        "counts": {k: int(counts[k]) for k in TAXONOMY_KEYS},
        "pcts": {k: round(100.0 * counts[k] / max(1, denom), 4) for k in TAXONOMY_KEYS},
    }


def _paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, Any]:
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


def _exact_mcnemar_test(wins_a: Sequence[bool | int], wins_b: Sequence[bool | int]) -> Dict[str, Any]:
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


def _wilcoxon_signed_rank_test(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, Any]:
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
    p_val = float(res.pvalue)
    return {
        "statistic": round(float(res.statistic), 4),
        "p_value": 1.0 if math.isnan(p_val) else round(p_val, 8),
        "n_nonzero": nonzero,
        "mean_diff": round(float(np.mean(diff)), 4),
    }


def _resolve_eval_file(eval_dir: Path, n_expected: int, suffix: str) -> Path:
    """Resolve `eval_n{n_expected}_{suffix}`, falling back to `eval_n*_{suffix}` or `eval_llamacpp_{suffix}`."""
    exact = eval_dir / f"eval_n{n_expected}_{suffix}"
    if exact.exists():
        return exact
    cands = sorted(eval_dir.glob(f"eval_n*_{suffix}"))
    if len(cands) == 1:
        return cands[0]
    lc_cand = eval_dir / f"eval_llamacpp_{suffix}"
    if lc_cand.exists():
        return lc_cand
    return exact


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Split, Prepared Suite, & Deterministic Slice Provenance
# ---------------------------------------------------------------------------


def verify_splits_and_prepared(
    manifest_path: Path,
    prepared_path: Path,
    log: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    manifest = _load_json(manifest_path)
    prepared = _load_json(prepared_path)
    checks = 0

    dev_items = manifest.get("dev_items", [])
    manifest_test_items = manifest.get("test_items", [])
    pn_probe_items = manifest.get("proofnet_v415_probe", {}).get("probe_items", [])
    prep_items = prepared.get("items", [])

    # Enforce canonical 60/200/20 & N=220 prepared pool invariants whenever evaluating against the real N=220 pool
    is_full_pool = len(prep_items) == 220 or len(manifest_test_items) == 200
    if is_full_pool:
        assert len(dev_items) == 60, f"Expected 60 dev_items, got {len(dev_items)}"
        assert len(manifest_test_items) == 200, f"Expected 200 test_items, got {len(manifest_test_items)}"
        assert len(pn_probe_items) == 20, f"Expected 20 proofnet probe_items, got {len(pn_probe_items)}"
        checks += 3

    dev_uuids = {r["uuid"] for r in dev_items}
    manifest_test_uuids = {r["uuid"] for r in manifest_test_items}
    assert len(dev_uuids) == len(dev_items), "Duplicate UUID in manifest.dev_items"
    assert len(manifest_test_uuids) == len(manifest_test_items), "Duplicate UUID in manifest.test_items"
    assert dev_uuids.isdisjoint(manifest_test_uuids), "Dev/Test UUID leakage in split_manifest.json!"
    assert all(_bucket_for_uuid(u) == "dev" for u in dev_uuids), "Dev UUID violates sha256(uuid)%100 < 20!"
    assert all(_bucket_for_uuid(u) == "test" for u in manifest_test_uuids), "Test UUID violates sha256(uuid)%100 >= 20!"
    checks += 5

    dev_sha1s = {r.get("sha1_code") for r in dev_items if r.get("sha1_code")}
    if len(dev_sha1s) == len(dev_items):
        manifest_test_sha1s = {r.get("sha1_code") for r in manifest_test_items if r.get("sha1_code")}
        assert dev_sha1s.isdisjoint(manifest_test_sha1s), "Dev/Test sha1_code overlap in manifest!"
        checks += 1

    counts = prepared.get("counts", {})
    assert int(counts.get("total", -1)) == len(prep_items), "prepared.counts.total mismatch"
    checks += 1

    if is_full_pool:
        assert len(prep_items) == 220, f"Expected 220 prepared items, got {len(prep_items)}"
        assert int(counts.get("numinamath_total", -1)) == 200
        assert int(counts.get("proofnet_probe", -1)) == 20
        by_b = counts.get("numinamath_by_bucket", {})
        assert by_b.get("1.5k_2.5k") == 75, f"1.5k_2.5k={by_b.get('1.5k_2.5k')}"
        assert by_b.get("2.5k_4.0k") == 75, f"2.5k_4.0k={by_b.get('2.5k_4.0k')}"
        assert by_b.get("gt_4.0k") == 50, f"gt_4.0k={by_b.get('gt_4.0k')}"
        checks += 6

    prep_uuids = set()
    prep_nm_sha1s = set()
    for it in prep_items:
        uid = it["uuid"]
        assert uid not in prep_uuids, f"Duplicate prepared uuid: {uid}"
        prep_uuids.add(uid)
        assert uid not in dev_uuids, f"Dev/Test UUID overlap in prepared suite: {uid}"
        if it.get("dataset_source") == "numinamath_lean_test":
            assert _bucket_for_uuid(uid) == "test", f"NuminaMath test item hashed to dev: {uid}"
            gt = it.get("ground_truth_code") or ""
            actual_sha1 = hashlib.sha1(gt.encode("utf-8")).hexdigest() if gt else it.get("sha1_code", "")
            if it.get("sha1_code") and gt:
                assert actual_sha1 == it["sha1_code"], f"sha1 mismatch for {uid}"
            assert actual_sha1 not in dev_sha1s, f"Dev/Test sha1_code overlap for {uid}"
            assert actual_sha1 not in prep_nm_sha1s, f"Duplicate sha1_code in prepared test: {uid}"
            prep_nm_sha1s.add(actual_sha1)

        for req_k in ("partial_code", "partial_prefix", "cut_indent", "stmt_only", "dag", "stratum"):
            assert req_k in it and it[req_k] is not None, f"Prepared item {uid} missing {req_k}"
        dag = it["dag"]
        assert dag.get("ok") is True, f"Prepared item {uid} has dag.ok != True"
        assert len(dag.get("open_goals", [])) >= 1, f"Prepared item {uid} has 0 open_goals"
        suffix = it["cut_indent"] + "sorry\n"
        assert it["partial_code"].endswith(suffix), f"Prepared item {uid} partial_code missing cut suffix"
        assert it["partial_prefix"] == it["partial_code"][: -len(suffix)], (
            f"Prepared item {uid} partial_prefix != partial_code[:-len(suffix)]"
        )
        checks += 4

    log.append(
        f"[PASS] Splits & Prepared Suite | dev={len(dev_items)} | test_prepared={len(prep_items)} | assertions={checks}"
    )
    return manifest, prepared, checks


def parse_slice_spec(slice_spec: str) -> Optional[List[Tuple[str, int]]]:
    s = slice_spec.strip()
    if not s or s.lower() == "full":
        return None
    quotas: List[Tuple[str, int]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        assert ":" in part, f"Invalid --slice-spec entry {part!r}; expected stratum:count"
        k, v = part.split(":", 1)
        quotas.append((k.strip(), int(v.strip())))
    return quotas


def verify_slice_provenance(
    eval_dir: Path,
    prepared: Dict[str, Any],
    n_expected: int,
    slice_spec: str,
    log: List[str],
) -> Tuple[List[Dict[str, Any]], int]:
    prep_items = prepared["items"]
    quotas = parse_slice_spec(slice_spec)
    checks = 0

    if quotas is None:
        expected_items = list(prep_items)
        expected_counts = dict(
            Counter(it.get("bucket", it.get("stratum", "")) for it in expected_items)
        )
    else:
        expected_items = []
        expected_counts = {}
        for stratum, q in quotas:
            matching = [
                it for it in prep_items if it.get("bucket", it.get("stratum", "")) == stratum
            ]
            assert len(matching) >= q, (
                f"Prepared pool has only {len(matching)} items for stratum {stratum!r}, need {q}"
            )
            chosen = matching[:q]
            expected_items.extend(chosen)
            expected_counts[stratum] = q
            checks += 1

    assert len(expected_items) == n_expected, (
        f"Expected slice size {n_expected}, got {len(expected_items)} from --slice-spec={slice_spec!r}"
    )
    expected_uuids = [it["uuid"] for it in expected_items]
    checks += 1

    slice_path = _resolve_eval_file(eval_dir, n_expected, "slice.json")
    assert slice_path.exists(), f"Missing slice provenance file: {slice_path}"
    slice_obj = _load_json(slice_path)
    assert slice_obj.get("selected_uuids") == expected_uuids, (
        f"Slice provenance mismatch in {slice_path.name}: selected_uuids do not match "
        f"deterministic first-k order from {slice_spec!r} (zero cherry-picking violated!)"
    )
    if "stratum_counts" in slice_obj:
        for st, cnt in expected_counts.items():
            raw_val = slice_obj["stratum_counts"].get(st)
            actual_val = 0 if (raw_val is None and cnt == 0) else (-1 if raw_val is None else int(raw_val))
            assert actual_val == cnt, (
                f"Slice stratum_counts[{st}]={raw_val} != {cnt}"
            )
            checks += 1
    if "selection_rule" in slice_obj and quotas is not None:
        assert slice_obj["selection_rule"] == "first_k_in_prepared_manifest_order", (
            f"Unexpected selection_rule: {slice_obj['selection_rule']!r}"
        )
        checks += 1
    checks += 1

    log.append(
        f"[PASS] Deterministic Slice Provenance | file={slice_path.name} | n={len(expected_items)} | counts={expected_counts} | assertions={checks}"
    )
    return expected_items, checks


# ---------------------------------------------------------------------------
# 2. JSONL Completeness, Schema, Budget, Passthrough Bit-Identity, & Zero Tampering
# ---------------------------------------------------------------------------


def verify_jsonl_checkpoints(
    eval_dir: Path,
    slice_items: Sequence[Dict[str, Any]],
    max_turns: int,
    k_samples: int,
    budget_tokens: int,
    log: List[str],
) -> Tuple[Dict[int, Dict[Tuple[str, str], Dict[str, Any]]], Dict[int, Dict[Tuple[str, str], Dict[str, Any]]], int]:
    all_uuids = [it["uuid"] for it in slice_items]
    expected_turn1_keys = {(uid, arm) for uid in all_uuids for arm in ARMS}
    solved_prior: Set[Tuple[str, str]] = set()

    gen_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    ver_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    checks = 0

    for turn in range(1, max_turns + 1):
        g_map = _load_jsonl_strict(eval_dir / f"turn{turn}_gen.jsonl", expected_turn=turn)
        v_map = _load_jsonl_strict(eval_dir / f"turn{turn}_ver.jsonl", expected_turn=turn)
        expected_keys = expected_turn1_keys - solved_prior
        assert set(g_map.keys()) == expected_keys, (
            f"Turn {turn} gen completeness mismatch: expected={len(expected_keys)}, got={len(g_map)}, "
            f"missing={len(expected_keys - set(g_map.keys()))}, extra={len(set(g_map.keys()) - expected_keys)}"
        )
        assert set(v_map.keys()) == expected_keys, (
            f"Turn {turn} ver completeness mismatch: expected={len(expected_keys)}, got={len(v_map)}, "
            f"missing={len(expected_keys - set(v_map.keys()))}, extra={len(set(v_map.keys()) - expected_keys)}"
        )
        checks += 2

        for key in expected_keys:
            uid, arm = key
            g = g_map[key]
            v = v_map[key]

            missing_g = REQUIRED_GEN_KEYS - set(g.keys())
            missing_v = REQUIRED_VER_KEYS - set(v.keys())
            assert not missing_g, f"T{turn} {key} gen missing keys: {missing_g}"
            assert not missing_v, f"T{turn} {key} ver missing keys: {missing_v}"
            assert g["mode"] in ("passthrough_full", "graph_reprompt", "baseline"), (
                f"T{turn} {key} invalid mode: {g['mode']!r}"
            )
            assert v["verified_code_kind"] in ("partial_prefix", "spliced_tier0_tier1", "spliced_syntactic", "none"), (
                f"T{turn} {key} invalid verified_code_kind: {v['verified_code_kind']!r}"
            )
            assert bool(g["oom"]) == bool(v["oom"]), f"T{turn} {key} gen/ver oom mismatch"
            checks += 4

            if arm in ("Graph_RePrompt", "Sliding_Window_Recent"):
                assert int(g["prompt_tokens"]) <= budget_tokens, (
                    f"T{turn} {key} exceeded budget {budget_tokens}: prompt_tokens={g['prompt_tokens']}"
                )
                checks += 1

            if g["oom"]:
                assert not v["pass1"] and not v["pass4"], f"T{turn} {key} OOM row marked pass1/pass4 True"
                assert g["completions"] == [] and v["cand_results"] == [], f"T{turn} {key} OOM row has completions"
                assert v["error_category"] == "oom", f"T{turn} {key} OOM row error_category != 'oom'"
                assert v["verified_code_kind"] == "none", f"T{turn} {key} OOM verified_code_kind != 'none'"
                checks += 4
            else:
                if arm in ("Full_History", "Sliding_Window_Recent", "Strip_Comments"):
                    assert v["verified_code_kind"] == "partial_prefix", (
                        f"T{turn} {key} expected verified_code_kind='partial_prefix', got {v['verified_code_kind']!r}"
                    )
                elif arm == "Syntactic_G1G2_Fixed":
                    assert v["verified_code_kind"] == "spliced_syntactic", (
                        f"T{turn} {key} expected verified_code_kind='spliced_syntactic', got {v['verified_code_kind']!r}"
                    )
                elif arm == "Graph_RePrompt":
                    expected_kind = (
                        "partial_prefix"
                        if (g["mode"] == "passthrough_full" or g["tail_hard_capped"] or g["comments_stripped"])
                        else "spliced_tier0_tier1"
                    )
                    assert v["verified_code_kind"] == expected_kind, (
                        f"T{turn} {key} expected verified_code_kind={expected_kind!r}, got {v['verified_code_kind']!r}"
                    )

                assert len(g["completions"]) == k_samples, (
                    f"T{turn} {key} expected {k_samples} completions, got {len(g['completions'])}"
                )
                assert len(v["cand_results"]) == k_samples, (
                    f"T{turn} {key} expected {k_samples} cand_results, got {len(v['cand_results'])}"
                )
                for idx, cr in enumerate(v["cand_results"]):
                    missing_c = REQUIRED_CAND_KEYS - set(cr.keys())
                    assert not missing_c, f"T{turn} {key} cand {idx} missing keys: {missing_c}"
                    assert int(cr["idx"]) == idx, f"T{turn} {key} cand idx mismatch"
                    if cr["stub_refill"]:
                        assert cr["error_category"] == "stub_refill", (
                            f"T{turn} {key} cand {idx} stub_refill=True must have error_category='stub_refill', got {cr['error_category']!r}"
                        )
                    elif cr["sorry_contagion"]:
                        assert cr["error_category"] == "sorry_contagion", (
                            f"T{turn} {key} cand {idx} sorry_contagion=True must have error_category='sorry_contagion', got {cr['error_category']!r}"
                        )
                    if cr["verified"]:
                        assert not cr["stub_refill"], f"T{turn} {key} cand {idx} verified=True with stub_refill=True"
                        assert not cr["sorry_contagion"], f"T{turn} {key} cand {idx} verified=True with sorry_contagion=True"
                        assert cr["error_category"] == "PASS", f"T{turn} {key} cand {idx} verified=True with error_category={cr['error_category']}"
                        bad_tac = _has_forbidden_stub_or_sorry(cr["tactics"])
                        assert bad_tac is None, f"T{turn} {key} cand {idx} tactics contain {bad_tac}!"
                        raw_pre = str(g["completions"][idx]).split("```")[0]
                        bad_raw = _has_forbidden_stub_or_sorry(raw_pre)
                        assert bad_raw is None, f"T{turn} {key} cand {idx} raw completion contains {bad_raw}!"
                assert float(v["lean_ms_total"]) >= 0.0, f"T{turn} {key} negative lean_ms_total"
                assert float(v["worker_rss_mb"]) >= 0.0, f"T{turn} {key} negative worker_rss_mb"
                assert bool(v["pass1"]) == bool(v["cand_results"][0]["verified"]), f"T{turn} {key} pass1 mismatch"
                assert bool(v["pass4"]) == any(bool(cr["verified"]) for cr in v["cand_results"]), f"T{turn} {key} pass4 mismatch"
                checks += 10

            src_arm = g.get("reused_from_arm")
            if src_arm is not None:
                assert (uid, src_arm) in g_map, f"T{turn} {key} reused_from_arm={src_arm} missing from gen.jsonl"
                src_g = g_map[(uid, src_arm)]
                src_v = v_map[(uid, src_arm)]
                assert g["prompt_sha256"] == src_g["prompt_sha256"], f"T{turn} {key} reused prompt_sha256 mismatch"
                assert g["completions"] == src_g["completions"], f"T{turn} {key} reused completions mismatch"
                assert v["pass1"] == src_v["pass1"] and v["pass4"] == src_v["pass4"], (
                    f"T{turn} {key} reused pass1/pass4 mismatch"
                )
                checks += 3

        # Passthrough bit-identity check when Full_History <= budget_tokens
        for uid in all_uuids:
            full_key = (uid, "Full_History")
            if full_key not in g_map:
                continue
            full_g = g_map[full_key]
            if int(full_g["prompt_tokens"]) <= budget_tokens:
                for adaptive_arm in ("Graph_RePrompt", "Sliding_Window_Recent"):
                    akey = (uid, adaptive_arm)
                    if akey not in g_map:
                        continue
                    ag = g_map[akey]
                    assert ag["mode"] == "passthrough_full", (
                        f"T{turn} {akey} Full_History={full_g['prompt_tokens']} <= {budget_tokens} "
                        f"but mode={ag['mode']!r}"
                    )
                    assert ag["prompt_tokens"] == full_g["prompt_tokens"], (
                        f"T{turn} {akey} passthrough prompt_tokens {ag['prompt_tokens']} != {full_g['prompt_tokens']}"
                    )
                    assert ag["prompt_sha256"] == full_g["prompt_sha256"], (
                        f"T{turn} {akey} passthrough prompt_sha256 mismatch vs Full_History"
                    )
                    assert ag["folded_uids"] == [] and ag["compacted_uids"] == [], (
                        f"T{turn} {akey} passthrough has non-empty folded/compacted uids"
                    )
                    assert not ag["tail_hard_capped"] and not ag["comments_stripped"], (
                        f"T{turn} {akey} passthrough has tail_hard_capped or comments_stripped"
                    )
                    checks += 5

        for key, v in v_map.items():
            if v["pass4"]:
                solved_prior.add(key)

        gen_by_turn[turn] = g_map
        ver_by_turn[turn] = v_map

    log.append(
        f"[PASS] JSONL Completeness, Schemas, <=3200 Cap & Passthrough Identity | items={len(all_uuids)} | turns=1..{max_turns} | assertions={checks}"
    )
    return gen_by_turn, ver_by_turn, checks


# ---------------------------------------------------------------------------
# 3. Independent Re-Aggregation & Statistical Verification
# ---------------------------------------------------------------------------


def _reaggregate_cohort(
    cohort_items: Sequence[Dict[str, Any]],
    gen_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    ver_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int,
    k_samples: int,
) -> Dict[str, Any]:
    n_items = len(cohort_items)
    arms_out: Dict[str, Any] = {}

    for arm in ARMS:
        turns_out: Dict[str, Any] = {}
        solved_p1: Set[str] = set()
        solved_p4: Set[str] = set()
        oom_unique_uuids: Set[str] = set()
        oom_turn_events = 0
        active_turn_rows = 0

        all_prompt_tokens: List[int] = []
        all_peak_vrams: List[float] = []
        total_gpu_ms = 0.0
        total_lean_ms = 0.0
        sorry_contagion_slots = 0
        stub_refill_slots = 0
        total_candidate_slots = 0

        agg_slot_counts = Counter({k: 0 for k in TAXONOMY_KEYS})
        agg_s0_counts = Counter({k: 0 for k in TAXONOMY_KEYS})

        passthrough_cnt = 0
        folded_cnt = 0
        tier1_compacted_cnt = 0
        tail_hard_capped_cnt = 0
        comments_stripped_cnt = 0
        uncompaction_triggers = 0
        uncomp_trigger_turn_by_uid: Dict[str, int] = {}
        pass4_turn_by_uid: Dict[str, int] = {}

        for turn in range(1, max_turns + 1):
            gmap = gen_by_turn[turn]
            vmap = ver_by_turn[turn]
            t_toks: List[int] = []
            t_oom = 0
            turn_active = 0
            turn_p1 = 0
            turn_p4 = 0
            t_slot_counts = Counter({k: 0 for k in TAXONOMY_KEYS})
            t_s0_counts = Counter({k: 0 for k in TAXONOMY_KEYS})

            for it in cohort_items:
                uid = it["uuid"]
                key = (uid, arm)
                if key not in gmap:
                    continue
                turn_active += 1
                active_turn_rows += 1
                g = gmap[key]
                v = vmap[key]

                ptok = int(g["prompt_tokens"])
                t_toks.append(ptok)
                all_prompt_tokens.append(ptok)
                total_gpu_ms += float(g["gpu_ms"])
                total_lean_ms += float(v["lean_ms_total"])
                total_candidate_slots += k_samples

                if g["mode"] == "passthrough_full":
                    passthrough_cnt += 1
                if g["folded_uids"]:
                    folded_cnt += 1
                if g["compacted_uids"]:
                    tier1_compacted_cnt += 1
                if g["tail_hard_capped"]:
                    tail_hard_capped_cnt += 1
                if g["comments_stripped"]:
                    comments_stripped_cnt += 1
                if v["uncompaction_triggered"]:
                    uncompaction_triggers += 1
                    if uid not in uncomp_trigger_turn_by_uid:
                        uncomp_trigger_turn_by_uid[uid] = turn

                if g["oom"]:
                    t_oom += 1
                    oom_turn_events += 1
                    oom_unique_uuids.add(uid)
                    t_slot_counts["oom"] += k_samples
                    agg_slot_counts["oom"] += k_samples
                    t_s0_counts["oom"] += 1
                    agg_s0_counts["oom"] += 1
                else:
                    pv = float(g["peak_vram_mb"])
                    if pv > 0.0:
                        all_peak_vrams.append(pv)
                    cands = list(v["cand_results"] or [])
                    if cands:
                        s0 = cands[0]
                        cat0 = s0.get("error_category") or classify_error_category(
                            bool(s0.get("verified")),
                            oom=False,
                            stub_refill=bool(s0.get("stub_refill")),
                            sorry_contagion=bool(s0.get("sorry_contagion")),
                            first_error=str(s0.get("first_error", "")),
                        )
                        if cat0 not in t_s0_counts:
                            cat0 = "timeout_or_other"
                    else:
                        cat0 = "timeout_or_other"
                    t_s0_counts[cat0] += 1
                    agg_s0_counts[cat0] += 1

                    for slot_idx in range(k_samples):
                        if slot_idx < len(cands):
                            cr = cands[slot_idx]
                            if cr.get("sorry_contagion"):
                                sorry_contagion_slots += 1
                            if cr.get("stub_refill"):
                                stub_refill_slots += 1
                            cat = cr.get("error_category") or classify_error_category(
                                bool(cr.get("verified")),
                                oom=False,
                                stub_refill=bool(cr.get("stub_refill")),
                                sorry_contagion=bool(cr.get("sorry_contagion")),
                                first_error=str(cr.get("first_error", "")),
                            )
                            if cat not in t_slot_counts:
                                cat = "timeout_or_other"
                        else:
                            cat = "timeout_or_other"
                        t_slot_counts[cat] += 1
                        agg_slot_counts[cat] += 1

                if v["pass1"]:
                    turn_p1 += 1
                    solved_p1.add(uid)
                if v["pass4"]:
                    turn_p4 += 1
                    solved_p4.add(uid)
                    if uid not in pass4_turn_by_uid:
                        pass4_turn_by_uid[uid] = turn

            assert sum(t_slot_counts.values()) == turn_active * k_samples, (
                f"{arm} T{turn} candidate-slot taxonomy sum {sum(t_slot_counts.values())} != {turn_active * k_samples}"
            )
            assert sum(t_s0_counts.values()) == turn_active, (
                f"{arm} T{turn} greedy-s0 taxonomy sum {sum(t_s0_counts.values())} != {turn_active}"
            )
            t_toks_sorted = sorted(t_toks)
            turns_out[f"turn_{turn}"] = {
                "active_items": turn_active,
                "oom_count": t_oom,
                "oom_pct": round(100.0 * t_oom / max(1, turn_active), 2),
                "mean_prompt_tokens": round(sum(t_toks) / max(1, len(t_toks)), 2),
                "median_prompt_tokens": round(_median_sorted(t_toks_sorted), 2),
                "p90_prompt_tokens": round(_percentile_sorted(t_toks_sorted, 0.90), 2),
                "max_prompt_tokens": max(t_toks_sorted) if t_toks_sorted else 0,
                "total_prompt_tokens": sum(t_toks),
                "turn_pass1_count": turn_p1,
                "turn_pass1_pct": round(100.0 * turn_p1 / max(1, n_items), 2),
                "turn_pass4_count": turn_p4,
                "turn_pass4_pct": round(100.0 * turn_p4 / max(1, n_items), 2),
                "cum_pass1_count": len(solved_p1),
                "cum_pass1_pct": round(100.0 * len(solved_p1) / max(1, n_items), 2),
                "cum_pass4_count": len(solved_p4),
                "cum_pass4_pct": round(100.0 * len(solved_p4) / max(1, n_items), 2),
                "taxonomy_candidate_slots": _finalize_taxonomy(dict(t_slot_counts), turn_active * k_samples),
                "taxonomy_greedy_s0": _finalize_taxonomy(dict(t_s0_counts), turn_active),
            }

        rescued_uuids = sorted(
            uid
            for uid, trig_t in uncomp_trigger_turn_by_uid.items()
            if uid in pass4_turn_by_uid and pass4_turn_by_uid[uid] > trig_t
        )
        all_toks_sorted = sorted(all_prompt_tokens)
        out_arm: Dict[str, Any] = {
            "n_items": n_items,
            "turns": turns_out,
            "final_pass1_count": len(solved_p1),
            "final_pass1_pct": round(100.0 * len(solved_p1) / max(1, n_items), 2),
            "final_pass4_count": len(solved_p4),
            "final_pass4_pct": round(100.0 * len(solved_p4) / max(1, n_items), 2),
            "oom_count": len(oom_unique_uuids),
            "oom_pct": round(100.0 * len(oom_unique_uuids) / max(1, n_items), 2),
            "oom_turn_events": oom_turn_events,
            "oom_turn_event_pct": round(100.0 * oom_turn_events / max(1, active_turn_rows), 2),
            "active_turn_rows": active_turn_rows,
            "mean_prompt_tokens": round(sum(all_prompt_tokens) / max(1, len(all_prompt_tokens)), 2),
            "median_prompt_tokens": round(_median_sorted(all_toks_sorted), 2),
            "p90_prompt_tokens": round(_percentile_sorted(all_toks_sorted, 0.90), 2),
            "max_prompt_tokens": max(all_toks_sorted) if all_toks_sorted else 0,
            "total_prompt_tokens": sum(all_prompt_tokens),
            "mean_peak_vram_mb": round(sum(all_peak_vrams) / max(1, len(all_peak_vrams)), 2),
            "max_peak_vram_mb": round(max(all_peak_vrams) if all_peak_vrams else 0.0, 2),
            "total_gpu_sec": round(total_gpu_ms / 1000.0, 2),
            "total_lean_sec": round(total_lean_ms / 1000.0, 2),
            "sorry_contagion_slots": sorry_contagion_slots,
            "sorry_contagion_pct": round(100.0 * sorry_contagion_slots / max(1, total_candidate_slots), 2),
            "stub_refill_slots": stub_refill_slots,
            "stub_refill_pct": round(100.0 * stub_refill_slots / max(1, total_candidate_slots), 2),
            "taxonomy_candidate_slots": _finalize_taxonomy(dict(agg_slot_counts), total_candidate_slots),
            "taxonomy_greedy_s0": _finalize_taxonomy(dict(agg_s0_counts), active_turn_rows),
            "telemetry": {
                "passthrough_count": passthrough_cnt,
                "folded_count": folded_cnt,
                "tier1_compacted_count": tier1_compacted_cnt,
                "tail_hard_capped_count": tail_hard_capped_cnt,
                "comments_stripped_count": comments_stripped_cnt,
                "uncompaction_triggers": uncompaction_triggers,
                "uncompaction_rescued_count": len(rescued_uuids),
                "uncompaction_rescued_uuids": rescued_uuids,
            },
        }
        for t in range(1, max_turns + 1):
            out_arm[f"turn{t}_pass1_pct"] = turns_out[f"turn_{t}"]["cum_pass1_pct"]
            out_arm[f"turn{t}_pass4_pct"] = turns_out[f"turn_{t}"]["cum_pass4_pct"]
        arms_out[arm] = out_arm
    return {"n_items": n_items, "arms": arms_out}


def _reaggregate_pairwise_stats(
    cohort_items: Sequence[Dict[str, Any]],
    gen_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    ver_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int,
) -> Dict[str, Any]:
    if not cohort_items:
        return {}

    def _arm_vectors(arm: str) -> Tuple[List[int], List[int], List[float], List[float], List[float]]:
        p1_vec: List[int] = []
        p4_vec: List[int] = []
        t1_tok_vec: List[float] = []
        mean_tok_vec: List[float] = []
        tts_vec: List[float] = []
        for it in cohort_items:
            uid = it["uuid"]
            s_p1 = False
            s_p4 = False
            win_t = float(max_turns + 1)
            toks: List[float] = []
            for t in range(1, max_turns + 1):
                g = gen_by_turn[t].get((uid, arm))
                v = ver_by_turn[t].get((uid, arm))
                if g is not None:
                    toks.append(float(g["prompt_tokens"]))
                if v is not None:
                    if v["pass1"]:
                        s_p1 = True
                    if v["pass4"] and not s_p4:
                        s_p4 = True
                        win_t = float(t)
            p1_vec.append(1 if s_p1 else 0)
            p4_vec.append(1 if s_p4 else 0)
            t1_tok_vec.append(toks[0] if toks else 0.0)
            mean_tok_vec.append(float(sum(toks) / max(1, len(toks))))
            tts_vec.append(win_t)
        return p1_vec, p4_vec, t1_tok_vec, mean_tok_vec, tts_vec

    gp_p1, gp_p4, gp_t1_tok, gp_mean_tok, gp_tts = _arm_vectors("Graph_RePrompt")
    out: Dict[str, Any] = {}
    for base in BASELINES:
        b_p1, b_p4, b_t1_tok, b_mean_tok, b_tts = _arm_vectors(base)
        out[f"Graph_RePrompt_vs_{base}"] = {
            "n_items": len(cohort_items),
            "bootstrap_delta_pass1_pct": _paired_bootstrap_ci(gp_p1, b_p1, n_boot=1000, seed=42, scale=100.0),
            "bootstrap_delta_pass4_pct": _paired_bootstrap_ci(gp_p4, b_p4, n_boot=1000, seed=42, scale=100.0),
            "bootstrap_delta_turn1_prompt_tokens": _paired_bootstrap_ci(gp_t1_tok, b_t1_tok, n_boot=1000, seed=42, scale=1.0),
            "bootstrap_delta_mean_prompt_tokens": _paired_bootstrap_ci(gp_mean_tok, b_mean_tok, n_boot=1000, seed=42, scale=1.0),
            "mcnemar_pass1": _exact_mcnemar_test(gp_p1, b_p1),
            "mcnemar_pass4": _exact_mcnemar_test(gp_p4, b_p4),
            "wilcoxon_turn1_prompt_tokens": _wilcoxon_signed_rank_test(gp_t1_tok, b_t1_tok),
            "wilcoxon_mean_prompt_tokens": _wilcoxon_signed_rank_test(gp_mean_tok, b_mean_tok),
            "wilcoxon_turn_to_solve": _wilcoxon_signed_rank_test(gp_tts, b_tts),
        }
    return out


def _resolve_cohort_key(strat_json: Dict[str, Any], candidates: Sequence[str]) -> str:
    for c in candidates:
        if c in strat_json:
            return c
    raise AssertionError(f"Missing expected cohort key in summary.stratified; tried {candidates}, found {list(strat_json.keys())}")


def verify_summary_reaggregation(
    eval_dir: Path,
    slice_items: Sequence[Dict[str, Any]],
    gen_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    ver_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int,
    k_samples: int,
    budget_tokens: int,
    log: List[str],
) -> Tuple[Dict[str, Any], int]:
    n_items = len(slice_items)
    summary_path = _resolve_eval_file(eval_dir, n_items, "summary.json")
    summary = _load_json(summary_path)
    assert int(summary["n_items"]) == n_items, f"n_items mismatch: {summary['n_items']} vs {n_items}"
    assert int(summary["max_turns"]) == max_turns, f"max_turns mismatch: {summary['max_turns']} vs {max_turns}"
    assert int(summary["k_samples"]) == k_samples, f"k_samples mismatch: {summary['k_samples']} vs {k_samples}"
    checks = 3

    # Verify embedded slice metadata in summary if present
    slice_meta = summary.get("slice_metadata") or summary.get("slice_provenance")
    if isinstance(slice_meta, dict):
        if "selected_uuids" in slice_meta:
            assert slice_meta["selected_uuids"] == [it["uuid"] for it in slice_items], (
                "summary.slice_metadata.selected_uuids mismatch"
            )
            checks += 1
        if "n_selected" in slice_meta:
            assert int(slice_meta["n_selected"]) == n_items, "summary.slice_metadata.n_selected mismatch"
            checks += 1
    elif "selected_uuids" in summary:
        assert summary["selected_uuids"] == [it["uuid"] for it in slice_items], "summary.selected_uuids mismatch"
        checks += 1

    stage_b_meta_path = eval_dir / "stage_b_meta.json"
    if stage_b_meta_path.exists() and "effective_lean_workers_by_turn" in summary:
        sb_meta = _load_json(stage_b_meta_path)
        eff_map = summary["effective_lean_workers_by_turn"]
        assert eff_map == sb_meta.get("effective_lean_workers_by_turn"), (
            "effective_lean_workers_by_turn mismatch vs stage_b_meta.json"
        )
        for tkey, wcnt in eff_map.items():
            assert 1 <= int(wcnt) <= 6, f"Invalid worker count {wcnt} for {tkey} (expected 1..6 under C1)"
        checks += 1 + len(eff_map)
    elif "effective_lean_workers_by_turn" in summary:
        for tkey, wcnt in summary["effective_lean_workers_by_turn"].items():
            assert 1 <= int(wcnt) <= 6, f"Invalid worker count {wcnt} for {tkey} (expected 1..6 under C1)"
            checks += 1

    nm_items = [it for it in slice_items if it.get("dataset_source") != "proofnet_lean4_test"]
    t1_gen = gen_by_turn[1]
    strat_json = summary.get("stratified", {})

    overall_key = _resolve_cohort_key(strat_json, (f"overall_n{n_items}", "overall_n120", "overall_n220", "overall"))
    numina_key = _resolve_cohort_key(strat_json, (f"numinamath_n{len(nm_items)}", "numinamath_n100", "numinamath_n200", "numinamath"))

    cohorts: Dict[str, List[Dict[str, Any]]] = {
        overall_key: list(slice_items),
        numina_key: nm_items,
        "1.5k_2.5k": [it for it in slice_items if it.get("bucket", it.get("stratum")) == "1.5k_2.5k"],
        "2.5k_4.0k": [it for it in slice_items if it.get("bucket", it.get("stratum")) == "2.5k_4.0k"],
        "gt_4.0k": [it for it in slice_items if it.get("bucket", it.get("stratum")) == "gt_4.0k"],
        "proofnet_probe": [
            it
            for it in slice_items
            if it.get("bucket", it.get("stratum")) == "proofnet_probe"
            or it.get("dataset_source") == "proofnet_lean4_test"
        ],
        "L_le_3200": [it for it in slice_items if int(t1_gen[(it["uuid"], "Full_History")]["prompt_tokens"]) <= budget_tokens],
        "L_gt_3200": [it for it in slice_items if int(t1_gen[(it["uuid"], "Full_History")]["prompt_tokens"]) > budget_tokens],
    }

    def _check_taxonomy(ctx: str, rt: Dict[str, Any], jt: Dict[str, Any]) -> int:
        assert int(jt["total"]) == int(rt["total"]), f"[{ctx}.total] {rt['total']} vs {jt['total']}"
        assert jt["counts"] == rt["counts"], f"[{ctx}.counts] {rt['counts']} vs {jt['counts']}"
        for k in TAXONOMY_KEYS:
            _assert_close(f"{ctx}.pcts.{k}", rt["pcts"][k], jt["pcts"][k], TOL_PCT)
        return 2 + len(TAXONOMY_KEYS)

    def _check_arm_block(ctx: str, recomp: Dict[str, Any], js: Dict[str, Any]) -> int:
        c = 0
        assert int(js["n_items"]) == int(recomp["n_items"]), f"[{ctx}] n_items mismatch"
        c += 1
        pct_keys = [
            f"turn{t}_pass1_pct" for t in range(1, max_turns + 1)
        ] + [
            f"turn{t}_pass4_pct" for t in range(1, max_turns + 1)
        ] + [
            "final_pass1_pct",
            "final_pass4_pct",
            "oom_pct",
            "oom_turn_event_pct",
            "sorry_contagion_pct",
            "stub_refill_pct",
        ]
        for k in pct_keys:
            if k in js:
                _assert_close(f"{ctx}.{k}", recomp[k], js[k], TOL_PCT)
                c += 1
        for k in (
            "final_pass1_count",
            "final_pass4_count",
            "oom_count",
            "oom_turn_events",
            "active_turn_rows",
            "max_prompt_tokens",
            "total_prompt_tokens",
            "sorry_contagion_slots",
            "stub_refill_slots",
        ):
            assert int(js[k]) == int(recomp[k]), f"[{ctx}.{k}] {recomp[k]} vs {js[k]}"
            c += 1
        for k in ("mean_prompt_tokens", "median_prompt_tokens", "p90_prompt_tokens"):
            _assert_close(f"{ctx}.{k}", recomp[k], js[k], TOL_TOK)
            c += 1
        for k in ("mean_peak_vram_mb", "max_peak_vram_mb", "total_gpu_sec", "total_lean_sec"):
            _assert_close(f"{ctx}.{k}", recomp[k], js[k], 0.05)
            c += 1
        assert set(js["turns"].keys()) == set(recomp["turns"].keys()), f"[{ctx}.turns] keys mismatch"
        for tkey, rt in recomp["turns"].items():
            jt = js["turns"][tkey]
            for ik in (
                "active_items",
                "oom_count",
                "max_prompt_tokens",
                "total_prompt_tokens",
                "turn_pass1_count",
                "turn_pass4_count",
                "cum_pass1_count",
                "cum_pass4_count",
            ):
                assert int(jt[ik]) == int(rt[ik]), f"[{ctx}.{tkey}.{ik}] {rt[ik]} vs {jt[ik]}"
                c += 1
            for pk in ("oom_pct", "turn_pass1_pct", "turn_pass4_pct", "cum_pass1_pct", "cum_pass4_pct"):
                _assert_close(f"{ctx}.{tkey}.{pk}", rt[pk], jt[pk], TOL_PCT)
                c += 1
            for tk in ("mean_prompt_tokens", "median_prompt_tokens", "p90_prompt_tokens"):
                _assert_close(f"{ctx}.{tkey}.{tk}", rt[tk], jt[tk], TOL_TOK)
                c += 1
            c += _check_taxonomy(f"{ctx}.{tkey}.taxonomy_candidate_slots", rt["taxonomy_candidate_slots"], jt["taxonomy_candidate_slots"])
            c += _check_taxonomy(f"{ctx}.{tkey}.taxonomy_greedy_s0", rt["taxonomy_greedy_s0"], jt["taxonomy_greedy_s0"])

        c += _check_taxonomy(f"{ctx}.taxonomy_candidate_slots", recomp["taxonomy_candidate_slots"], js["taxonomy_candidate_slots"])
        c += _check_taxonomy(f"{ctx}.taxonomy_greedy_s0", recomp["taxonomy_greedy_s0"], js["taxonomy_greedy_s0"])
        for tk, tv in recomp["telemetry"].items():
            if tk == "uncompaction_rescued_uuids":
                assert sorted(js["telemetry"][tk]) == sorted(tv), f"[{ctx}.telemetry.{tk}]"
            else:
                assert int(js["telemetry"][tk]) == int(tv), f"[{ctx}.telemetry.{tk}] {tv} vs {js['telemetry'][tk]}"
            c += 1
        return c

    def _check_pairwise(ctx: str, rpw: Dict[str, Any], jpw: Dict[str, Any]) -> int:
        c = 0
        assert set(jpw.keys()) == set(rpw.keys()), f"[{ctx}] pairwise keys mismatch"
        c += 1
        for pair_key, rp in rpw.items():
            jp = jpw[pair_key]
            for bkey in ("bootstrap_delta_pass1_pct", "bootstrap_delta_pass4_pct"):
                for fld in ("mean_diff", "ci95_low", "ci95_high"):
                    _assert_close(f"{ctx}.{pair_key}.{bkey}.{fld}", rp[bkey][fld], jp[bkey][fld], TOL_PCT)
                    c += 1
                assert int(jp[bkey]["n"]) == int(rp[bkey]["n"])
                c += 1
            for bkey in ("bootstrap_delta_turn1_prompt_tokens", "bootstrap_delta_mean_prompt_tokens"):
                for fld in ("mean_diff", "ci95_low", "ci95_high"):
                    _assert_close(f"{ctx}.{pair_key}.{bkey}.{fld}", rp[bkey][fld], jp[bkey][fld], TOL_TOK)
                    c += 1
            for mkey in ("mcnemar_pass1", "mcnemar_pass4"):
                for ik in ("n_both_pass", "n_a_only", "n_b_only", "n_both_fail", "n_discordant"):
                    assert int(jp[mkey][ik]) == int(rp[mkey][ik]), f"[{ctx}.{pair_key}.{mkey}.{ik}]"
                    c += 1
                _assert_close(f"{ctx}.{pair_key}.{mkey}.p_value", rp[mkey]["p_value"], jp[mkey]["p_value"], TOL_PVAL)
                c += 1
            for wkey in ("wilcoxon_turn1_prompt_tokens", "wilcoxon_mean_prompt_tokens", "wilcoxon_turn_to_solve"):
                assert int(jp[wkey]["n_nonzero"]) == int(rp[wkey]["n_nonzero"])
                _assert_close(f"{ctx}.{pair_key}.{wkey}.p_value", rp[wkey]["p_value"], jp[wkey]["p_value"], TOL_PVAL)
                _assert_close(f"{ctx}.{pair_key}.{wkey}.mean_diff", rp[wkey]["mean_diff"], jp[wkey]["mean_diff"], TOL_TOK)
                c += 3
        return c

    assert set(cohorts.keys()).issubset(set(strat_json.keys())), (
        f"Missing cohorts in summary.stratified: {set(cohorts.keys()) - set(strat_json.keys())}"
    )
    checks += 1

    for cname, citems in cohorts.items():
        re_c = _reaggregate_cohort(citems, gen_by_turn, ver_by_turn, max_turns, k_samples)
        assert int(strat_json[cname]["n_items"]) == int(re_c["n_items"]), f"[stratified.{cname}.n_items]"
        checks += 1
        for arm in ARMS:
            checks += _check_arm_block(f"stratified.{cname}.{arm}", re_c["arms"][arm], strat_json[cname]["arms"][arm])
        re_pw = _reaggregate_pairwise_stats(citems, gen_by_turn, ver_by_turn, max_turns)
        checks += _check_pairwise(f"stratified.{cname}.pairwise", re_pw, strat_json[cname]["pairwise_vs_graph_reprompt"])

    for arm in ARMS:
        assert summary["arms"][arm] == strat_json[overall_key]["arms"][arm], f"Top-level arms[{arm}] mismatch vs {overall_key}"
        checks += 1
    assert summary["pairwise_vs_graph_reprompt"] == strat_json[overall_key]["pairwise_vs_graph_reprompt"], (
        f"Top-level pairwise_vs_graph_reprompt mismatch vs {overall_key}"
    )
    checks += 1

    per_item_path = _resolve_eval_file(eval_dir, n_items, "per_item.json")
    if per_item_path.exists():
        pi = _load_json(per_item_path)
        assert int(pi["n_items"]) == n_items and len(pi["items"]) == n_items
        for row in pi["items"]:
            uid = row["uuid"]
            for arm in ARMS:
                ar = row["arms"][arm]
                exp_p1 = any(bool(ver_by_turn[t].get((uid, arm), {}).get("pass1")) for t in range(1, max_turns + 1))
                exp_p4 = any(bool(ver_by_turn[t].get((uid, arm), {}).get("pass4")) for t in range(1, max_turns + 1))
                assert bool(ar["final_pass1"]) == exp_p1, f"per_item {uid} {arm} final_pass1 mismatch"
                assert bool(ar["final_pass4"]) == exp_p4, f"per_item {uid} {arm} final_pass4 mismatch"
        checks += n_items * len(ARMS)

    log.append(f"[PASS] Independent Re-Aggregation & Stats vs {summary_path.name} | cohorts=8 | assertions={checks}")
    return summary, checks


# ---------------------------------------------------------------------------
# 4. Direct Lean v4.15.0 Kernel Re-Verification of Winning Proofs
# ---------------------------------------------------------------------------


def reverify_passing_completions(
    slice_items: Sequence[Dict[str, Any]],
    ver_by_turn: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]],
    max_turns: int,
    reverify_all: bool,
    spot_check_n: int,
    log: List[str],
) -> int:
    item_by_uuid = {it["uuid"]: it for it in slice_items}
    winning_cases: List[Tuple[int, str, str, int, str]] = []
    for turn in range(1, max_turns + 1):
        for (uid, arm), vrec in sorted(ver_by_turn[turn].items()):
            for cr in vrec.get("cand_results", []):
                if cr.get("verified"):
                    winning_cases.append((turn, uid, arm, int(cr["idx"]), str(cr["tactics"])))

    if not winning_cases:
        log.append("[INFO] Lean Re-Verification | 0 winning completions present to re-verify.")
        return 0

    if not reverify_all and spot_check_n > 0 and len(winning_cases) > spot_check_n:
        step = max(1, len(winning_cases) // spot_check_n)
        selected = winning_cases[::step][:spot_check_n]
    else:
        selected = winning_cases

    checks = 0
    max_rss = 0.0
    with PersistentLeanInfoTreeWorker(rss_limit_mb=5800.0, request_timeout_sec=35.0) as worker:
        for turn, uid, arm, cidx, tactics in selected:
            it = item_by_uuid[uid]
            canonical_code = it["partial_prefix"] + tactics
            res = worker.verify(canonical_code, req_id=f"reverify_t{turn}_{uid[:8]}_{arm}_{cidx}")
            max_rss = max(max_rss, float(res.get("worker_rss_mb", 0.0)))
            assert res.get("verified") is True, (
                f"Lean re-verify FAILED for T{turn} {uid} {arm} c={cidx}: errors={res.get('errors')}"
            )
            assert not res.get("uses_sorry"), f"Lean re-verify uses_sorry=True for T{turn} {uid} {arm}"
            assert "sorryAx" not in (res.get("axioms") or []), (
                f"Lean re-verify found sorryAx for T{turn} {uid} {arm}: axioms={res.get('axioms')}"
            )
            assert res.get("errors", []) == [], f"Lean re-verify non-empty errors for T{turn} {uid} {arm}"
            checks += 1

    mode_lbl = "ALL" if reverify_all or len(selected) == len(winning_cases) else f"SPOT({len(selected)}/{len(winning_cases)})"
    log.append(
        f"[PASS] Lean v4.15.0 Kernel Re-Verification ({mode_lbl}) | verified={checks} | max_rss={max_rss:.1f} MB"
    )
    return checks


# ---------------------------------------------------------------------------
# 5. LaTeX .tex Table Number Parity Audit
# ---------------------------------------------------------------------------


def _strip_tex_comments(text: str) -> str:
    out_lines: List[str] = []
    for ln in text.splitlines():
        bs = 0
        cut = None
        for idx, ch in enumerate(ln):
            if ch == "\\":
                bs += 1
            elif ch == "%":
                if bs % 2 == 0:
                    cut = idx
                    break
                bs = 0
            else:
                bs = 0
        out_lines.append(ln[:cut] if cut is not None else ln)
    return "\n".join(out_lines)


def _clean_tex_cell(cell: str) -> str:
    s = re.sub(r"\\(?:textbf|underline|emph|mathrm|text)\{([^}]*)\}", r"\1", cell)
    s = s.replace("$", "").replace("\\%", "").replace(",", "").strip()
    return s


def _parse_tex_table_rows(tex_path: Path) -> List[List[str]]:
    raw = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    rows: List[List[str]] = []
    for m in re.finditer(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", raw, flags=re.DOTALL):
        body = m.group(1)
        for line in body.split("\\\\"):
            ln = line.strip()
            if not ln or ln.startswith("\\"):
                continue
            if "&" not in ln:
                continue
            cells = [_clean_tex_cell(c) for c in ln.split("&")]
            rows.append(cells)
    return rows


def _extract_floats(s: str) -> List[float]:
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", s)]


def audit_latex_tables(
    tables_dir: Path,
    summary: Dict[str, Any],
    n_expected: int,
    require_tables: bool,
    log: List[str],
    include_llamacpp: bool = False,
    llamacpp_dir: Optional[Path] = None,
) -> int:
    t1_cand = tables_dir / f"table1_main_5way_n{n_expected}.tex"
    if not t1_cand.exists():
        matches = sorted(tables_dir.glob("table1_main_5way_n*.tex"))
        if matches:
            t1_cand = matches[0]
    t2_path = tables_dir / "table2_stratified_and_turns.tex"
    if not t1_cand.exists() and not t2_path.exists():
        if require_tables:
            raise AssertionError(f"Missing required LaTeX tables under {tables_dir}")
        log.append(f"[INFO] LaTeX tables not found under {tables_dir}; skipping table audit.")
        return 0

    assert t1_cand.exists() and t2_path.exists(), f"Partial LaTeX tables in {tables_dir}"
    # Guard against N=200 extrapolation in N=120 mode
    if n_expected == 120:
        t1_raw = t1_cand.read_text(encoding="utf-8")
        assert "N=120" in t1_raw and "N=200" not in t1_raw, (
            f"{t1_cand.name} must report N=120 without extrapolating to N=200"
        )

    checks = 0
    strat = summary.get("stratified", {})
    pw = summary.get("pairwise_vs_graph_reprompt", {})

    arm_label_map = {
        "Full History": "Full_History",
        "Full\\_History": "Full_History",
        "Sliding Window": "Sliding_Window_Recent",
        "Sliding Window Recent": "Sliding_Window_Recent",
        "Sliding\\_Window\\_Recent": "Sliding_Window_Recent",
        "Syntactic G1/G2": "Syntactic_G1G2_Fixed",
        "Syntactic G1/G2 Fixed": "Syntactic_G1G2_Fixed",
        "Syntactic\\_G1G2\\_Fixed": "Syntactic_G1G2_Fixed",
        "Strip Comments": "Strip_Comments",
        "Strip\\_Comments": "Strip_Comments",
        "Graph RePrompt": "Graph_RePrompt",
        "Graph\\_RePrompt": "Graph_RePrompt",
        "Graph\\_RePrompt (Ours)": "Graph_RePrompt",
        "Graph RePrompt (Ours)": "Graph_RePrompt",
    }

    def _collect_valid_numbers(obj: Any, acc: Set[float]) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _collect_valid_numbers(v, acc)
        elif isinstance(obj, list):
            for v in obj:
                _collect_valid_numbers(v, acc)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            val = float(obj)
            acc.add(round(val, 4))
            acc.add(round(val, 2))
            acc.add(round(val, 1))
            acc.add(round(val, 0))

    for tpath in (t1_cand, t2_path):
        rows = _parse_tex_table_rows(tpath)
        assert len(rows) > 0, f"No data rows parsed from {tpath}"
        for row in rows:
            row_label = row[0]
            matched_arm = None
            for lbl, canonical in arm_label_map.items():
                if lbl.replace("\\_", "_") in row_label.replace("\\_", "_"):
                    matched_arm = canonical
                    break

            allowed: Set[float] = set()
            if matched_arm is not None:
                _collect_valid_numbers(summary["arms"][matched_arm], allowed)
                for cdata in strat.values():
                    if matched_arm in cdata.get("arms", {}):
                        _collect_valid_numbers(cdata["arms"][matched_arm], allowed)
                pair_k = f"Graph_RePrompt_vs_{matched_arm}"
                if pair_k in pw:
                    _collect_valid_numbers(pw[pair_k], allowed)
            else:
                _collect_valid_numbers(summary, allowed)

            for cell in row[1:]:
                if cell in ("--", "---", "N/A", "Ref.", "Ref"):
                    continue
                if "< 0.0001" in cell or "< 10^{-4}" in cell:
                    assert any(abs(v) < 1e-4 for v in allowed), f"No p < 1e-4 in {matched_arm or 'summary'}"
                    checks += 1
                    continue
                for num in _extract_floats(cell):
                    assert any(abs(num - v) <= 0.055 for v in allowed), (
                        f"[{tpath.name}] number {num} in row {row_label!r} (cell={cell!r}) "
                        f"does not match any verified value for {matched_arm or 'summary'}"
                    )
                    checks += 1

    log.append(f"[PASS] LaTeX .tex Table Number Parity Audit | files=2 ({t1_cand.name}, {t2_path.name}) | assertions={checks}")

    if include_llamacpp:
        lc_dir = llamacpp_dir or Path("outputs/autoresearch_v32/eval_llamacpp_systems")
        lc_summary_path = lc_dir / "eval_llamacpp_summary.json"
        t3_path = tables_dir / "table3_llamacpp_serving.tex"
        assert lc_summary_path.exists(), f"Missing Track 2 summary: {lc_summary_path}"
        assert t3_path.exists(), f"Missing Track 2 table: {t3_path}"
        gguf_manifest_path = lc_dir / "gguf_manifest.json"
        assert gguf_manifest_path.exists(), f"Missing required Track 2 gguf_manifest.json: {gguf_manifest_path}"
        gm = _load_json(gguf_manifest_path)
        assert gm.get("gguf_sha256") and int(gm.get("gguf_bytes", 0)) > 0, (
            f"Invalid gguf_manifest.json: {gguf_manifest_path}"
        )
        assert gm.get("quantization") == "Q4_K_M", (
            f"Expected Q4_K_M quantization in {gguf_manifest_path}, got {gm.get('quantization')!r}"
        )
        checks += 2
        lc_summary = _load_json(lc_summary_path)
        t3_checks = 0
        t3_rows = _parse_tex_table_rows(t3_path)
        assert len(t3_rows) > 0, f"No data rows parsed from {t3_path}"
        for row in t3_rows:
            row_label = row[0]
            matched_arm = None
            for lbl, canonical in arm_label_map.items():
                if lbl.replace("\\_", "_") in row_label.replace("\\_", "_"):
                    matched_arm = canonical
                    break
            allowed_lc: Set[float] = set()
            if matched_arm is not None and matched_arm in lc_summary.get("arms", {}):
                _collect_valid_numbers(lc_summary["arms"][matched_arm], allowed_lc)
            else:
                _collect_valid_numbers(lc_summary, allowed_lc)
            for cell in row[1:]:
                if cell in ("--", "---", "N/A", "Ref.", "Ref"):
                    continue
                for num in _extract_floats(cell):
                    assert any(abs(num - v) <= 0.11 for v in allowed_lc), (
                        f"[{t3_path.name}] number {num} in row {row_label!r} (cell={cell!r}) "
                        f"does not match any verified value in {lc_summary_path.name}"
                    )
                    t3_checks += 1
        checks += t3_checks
        log.append(f"[PASS] Track 2 LaTeX .tex Table Number Parity Audit | file={t3_path.name} | assertions={t3_checks}")

    return checks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_verification(
    eval_dir: Path,
    prepared_path: Path,
    manifest_path: Path,
    tables_dir: Path,
    log_out: Path,
    max_turns: int = 2,
    k_samples: int = 4,
    budget_tokens: int = 3200,
    n_expected: int = 120,
    slice_spec: str = DEFAULT_SLICE_SPEC,
    reverify_passing: bool = False,
    spot_check_n: int = 10,
    no_lean: bool = False,
    require_tables: bool = False,
    include_llamacpp: bool = False,
    llamacpp_dir: Optional[Path] = None,
) -> int:
    t0 = time.perf_counter()
    log_lines: List[str] = [
        "=== U-DynaDAG v32 Integrity Verification Report ===",
        f"eval_dir: {eval_dir}",
        f"prepared: {prepared_path}",
        f"manifest: {manifest_path}",
        f"tables_dir: {tables_dir}",
        f"n_expected: {n_expected}, max_turns: {max_turns}, slice_spec: {slice_spec}",
        "",
    ]

    total_checks = 0
    _, prepared, c1 = verify_splits_and_prepared(manifest_path, prepared_path, log_lines)
    total_checks += c1

    slice_items, c_slice = verify_slice_provenance(
        eval_dir, prepared, n_expected=n_expected, slice_spec=slice_spec, log=log_lines
    )
    total_checks += c_slice

    gen_by_turn, ver_by_turn, c2 = verify_jsonl_checkpoints(
        eval_dir, slice_items, max_turns=max_turns, k_samples=k_samples, budget_tokens=budget_tokens, log=log_lines
    )
    total_checks += c2

    summary, c3 = verify_summary_reaggregation(
        eval_dir,
        slice_items,
        gen_by_turn,
        ver_by_turn,
        max_turns=max_turns,
        k_samples=k_samples,
        budget_tokens=budget_tokens,
        log=log_lines,
    )
    total_checks += c3

    if not no_lean:
        c4 = reverify_passing_completions(
            slice_items,
            ver_by_turn,
            max_turns=max_turns,
            reverify_all=reverify_passing,
            spot_check_n=spot_check_n,
            log=log_lines,
        )
        total_checks += c4
    else:
        log_lines.append("[INFO] Lean v4.15.0 Kernel Re-Verification skipped (--no-lean).")

    c5 = audit_latex_tables(
        tables_dir,
        summary,
        n_expected=n_expected,
        require_tables=require_tables,
        log=log_lines,
        include_llamacpp=include_llamacpp,
        llamacpp_dir=llamacpp_dir,
    )
    total_checks += c5

    elapsed = time.perf_counter() - t0
    log_lines.extend(
        [
            "",
            f"ALL_ASSERTIONS_PASSED: total_checks={total_checks}, elapsed_sec={elapsed:.2f}",
        ]
    )
    report = "\n".join(log_lines) + "\n"
    log_out.parent.mkdir(parents=True, exist_ok=True)
    log_out.write_text(report, encoding="utf-8")
    print(report, end="")
    return total_checks


def _default_path(primary: str, fallback: str) -> Path:
    p = Path(primary)
    return p if p.exists() else Path(fallback)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify v32 5-Way evaluation integrity & kernel soundness.")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/eval_n120", "results/eval_n120"),
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/splits/test_prepared_n220.json", "results/splits/test_prepared_n220.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/splits/split_manifest.json", "results/splits/split_manifest.json"),
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/tables", "tables"),
    )
    parser.add_argument(
        "--log-out",
        type=Path,
        default=(
            Path("outputs/autoresearch_v32/repro_bundle/verify_v32_integrity_log.txt")
            if Path("outputs/autoresearch_v32").exists()
            else Path("/tmp/v32_verify_integrity.log")
        ),
    )
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--k-samples", type=int, default=4)
    parser.add_argument("--budget-tokens", type=int, default=3200)
    parser.add_argument("--n-expected", "--expected-n", dest="n_expected", type=int, default=120)
    parser.add_argument("--slice-spec", type=str, default=DEFAULT_SLICE_SPEC)
    parser.add_argument("--reverify-passing", action="store_true")
    parser.add_argument("--spot-check", type=int, default=10)
    parser.add_argument("--no-lean", action="store_true")
    parser.add_argument("--require-tables", action="store_true")
    parser.add_argument("--include-llamacpp", action="store_true")
    parser.add_argument("--llamacpp-dir", type=Path, default=Path("outputs/autoresearch_v32/eval_llamacpp_systems"))
    args = parser.parse_args()

    run_verification(
        eval_dir=args.eval_dir,
        prepared_path=args.prepared,
        manifest_path=args.manifest,
        tables_dir=args.tables_dir,
        log_out=args.log_out,
        max_turns=args.max_turns,
        k_samples=args.k_samples,
        budget_tokens=args.budget_tokens,
        n_expected=args.n_expected,
        slice_spec=args.slice_spec,
        reverify_passing=args.reverify_passing,
        spot_check_n=args.spot_check,
        no_lean=args.no_lean,
        require_tables=args.require_tables,
        include_llamacpp=args.include_llamacpp,
        llamacpp_dir=args.llamacpp_dir,
    )


if __name__ == "__main__":
    main()
