"""Build v32 leak-free Dev/Test split manifest and prepared N=220 test suite (200 NuminaMath-LEAN + 20 ProofNet)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dynadag.folding import PersistentLeanInfoTreeWorker
from dynadag.folding.dataset_splits import (
    DEFAULT_OUTPUT as DEFAULT_MANIFEST_PATH,
    _bucket_for_uuid,
    _find_proofnet_files,
    _load_qwen3_tokenizer,
    build_splits,
    load_numinamath_candidate_pools,
    normalize_proofnet_item,
)


DEFAULT_PREPARED_PATH = Path("outputs/autoresearch_v32/splits/test_prepared_n220.json")
TOP_DECL_RE = re.compile(r"^(?:private\s+|protected\s+)?(?:theorem|lemma)\s+")
ASSIGN_BY_RE = re.compile(r":=\s*by\b")


def _locate_final_decl(code: str) -> Optional[Tuple[List[str], int, int]]:
    """Return (lines, last_decl_line_idx, body_start_line_idx) for the final theorem/lemma."""
    lines = code.splitlines(keepends=True)
    if len(lines) < 10:
        return None
    last_decl = -1
    for idx, ln in enumerate(lines):
        if len(ln) == len(ln.lstrip()) and TOP_DECL_RE.match(ln):
            last_decl = idx
    if last_decl < 0:
        return None

    decl_tail_str = "".join(lines[last_decl:])
    m = ASSIGN_BY_RE.search(decl_tail_str)
    if not m:
        return None

    chars_before = m.end()
    cur = 0
    body_start = last_decl + 1
    for offset_idx, ln in enumerate(lines[last_decl:]):
        cur += len(ln)
        if cur >= chars_before:
            body_start = last_decl + offset_idx + 1
            break
    if body_start >= len(lines):
        return None
    return lines, last_decl, body_start


def _extract_stmt_only(code: str) -> str:
    """Extract preamble imports/opens/variables + final theorem header through `:= by`, ending with `sorry`."""
    loc = _locate_final_decl(code)
    if loc is None:
        return code
    lines, last_decl, _ = loc
    preamble_prefixes = (
        "import ",
        "open ",
        "set_option ",
        "noncomputable ",
        "attribute ",
        "variable ",
    )
    header_lines = [
        ln for ln in lines[:last_decl] if ln.strip().startswith(preamble_prefixes)
    ]
    decl_tail_str = "".join(lines[last_decl:])
    m = ASSIGN_BY_RE.search(decl_tail_str)
    if m is None:
        return code
    stmt_hdr = decl_tail_str[: m.end()].rstrip() + "\n"
    prefix = "".join(header_lines)
    if prefix and not prefix.endswith("\n\n"):
        prefix = prefix.rstrip("\n") + "\n\n"
    return prefix + stmt_hdr + "  sorry\n"


def _make_partial_cut(code: str) -> Optional[Tuple[str, str]]:
    """Fallback cut: replace the tail (~20%) of the final declaration with `sorry` at an indent-clean point."""
    loc = _locate_final_decl(code)
    if loc is None:
        return None
    lines, _, body_start = loc
    if len(lines) - body_start < 10:
        return None

    lo = body_start + max(4, int(0.65 * (len(lines) - body_start)))
    hi = body_start + max(lo + 1, int(0.88 * (len(lines) - body_start)))
    best_cut = None
    best_indent = 999
    for idx in range(lo, min(hi, len(lines) - 1)):
        st = lines[idx].strip()
        if not st or st.startswith(("--", "/-", "|", "case ", "·")):
            continue
        indent = len(lines[idx]) - len(lines[idx].lstrip())
        if indent >= 2 and indent <= best_indent:
            best_indent = indent
            best_cut = idx
    if best_cut is None:
        return None
    indent_str = " " * best_indent
    partial = "".join(lines[:best_cut]) + f"{indent_str}sorry\n"
    return partial, indent_str


def _candidate_tail_cuts(
    code: str, tokenizer: Any
) -> List[Tuple[str, str, int, int]]:
    """Generate ranked deterministic (partial_code, indent_str, tail_tokens, tail_lines) cut candidates."""
    loc = _locate_final_decl(code)
    if loc is None:
        return []
    lines, _, body_start = loc

    skip_prefixes = ("--", "/-", "|", "case ", "·", ".", "}", ")", "]")
    primary: List[Tuple[int, int, int, int, str, str]] = []
    secondary: List[Tuple[int, int, int, int, str, str]] = []
    tertiary: List[Tuple[int, int, int, int, str, str]] = []
    seen_cuts = set()

    for idx in range(body_start, len(lines)):
        st = lines[idx].strip()
        if not st or st.startswith(skip_prefixes):
            continue
        indent = len(lines[idx]) - len(lines[idx].lstrip())
        if indent < 2:
            continue
        tail_str = "".join(lines[idx:])
        tail_tok = len(tokenizer.encode(tail_str, add_special_tokens=False))
        tail_ln = len(lines) - idx
        indent_str = " " * indent
        partial = "".join(lines[:idx]) + f"{indent_str}sorry\n"
        key = (idx, indent_str)
        if key in seen_cuts:
            continue
        seen_cuts.add(key)
        if 40 <= tail_tok <= 280:
            primary.append((indent, abs(tail_tok - 140), tail_tok, tail_ln, partial, indent_str))
        elif 20 <= tail_tok <= 360:
            secondary.append((indent, abs(tail_tok - 140), tail_tok, tail_ln, partial, indent_str))
        elif indent <= 6 and 15 <= tail_tok <= 900:
            tertiary.append((indent, abs(tail_tok - 140), tail_tok, tail_ln, partial, indent_str))

    primary.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    secondary.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    tertiary.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    out: List[Tuple[str, str, int, int]] = []
    added_partials = set()
    for _, _, t_tok, t_ln, partial, ind in primary + secondary + tertiary:
        if partial not in added_partials:
            added_partials.add(partial)
            out.append((partial, ind, t_tok, t_ln))

    fb = _make_partial_cut(code)
    if fb is not None:
        partial, ind = fb
        if partial not in added_partials:
            prefix = partial[: -len(ind + "sorry\n")]
            tail_str = code[len(prefix) :] if code.startswith(prefix) else ""
            t_tok = len(tokenizer.encode(tail_str, add_special_tokens=False)) if tail_str else 0
            t_ln = len(tail_str.splitlines()) if tail_str else 0
            out.append((partial, ind, t_tok, t_ln))

    return out


def _get_mem_available_mb() -> float:
    """Read MemAvailable in MiB from /proc/meminfo."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    parts = ln.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    return 8192.0


def prepare_v32_test_suite(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    out_path: Path = DEFAULT_PREPARED_PATH,
    reuse_manifest: bool = False,
    proofnet_target: int = 20,
    workers: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    test_targets = {"1.5k_2.5k": 75, "2.5k_4.0k": 75, "gt_4.0k": 50}
    mem_avail_mb = _get_mem_available_mb()
    num_workers = (
        max(1, int(workers))
        if workers is not None
        else max(1, min(6, int((mem_avail_mb - 4000.0) // 1200.0)))
    )
    print(
        f"[prepare] MemAvailable={mem_avail_mb:.0f} MB -> using {num_workers} parallel Lean worker(s)",
        flush=True,
    )

    if reuse_manifest and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = build_splits(
            out_path=manifest_path,
            dev_target=60,
            test_targets=test_targets,
            repair_dev_target=20,
            repair_test_target=100,
            proofnet_probe_n=proofnet_target,
        )

    dev_items = manifest["dev_items"]
    manifest_test_items = manifest["test_items"]
    dev_uuids = {r["uuid"] for r in dev_items}
    manifest_test_uuids = {r["uuid"] for r in manifest_test_items}

    # Zero leakage assertions on split_manifest
    assert len(dev_items) == 60, f"Expected 60 dev items, got {len(dev_items)}"
    assert len(manifest_test_items) == 200, f"Expected 200 test items, got {len(manifest_test_items)}"
    assert dev_uuids.isdisjoint(manifest_test_uuids), "Dev/Test UUID overlap detected in manifest!"
    assert all(_bucket_for_uuid(u) == "dev" for u in dev_uuids), "Dev UUID hash >= 20!"
    assert all(_bucket_for_uuid(u) == "test" for u in manifest_test_uuids), "Test UUID hash < 20!"

    tokenizer = _load_qwen3_tokenizer()
    dev_cands, test_cands_by_stratum, pq_path = load_numinamath_candidate_pools(tokenizer)
    cand_by_uuid: Dict[str, Dict[str, Any]] = {}
    for item in dev_cands:
        cand_by_uuid[item["uuid"]] = item
    for pool in test_cands_by_stratum.values():
        for item in pool:
            cand_by_uuid[item["uuid"]] = item

    dev_sha1s = set()
    for d in dev_items:
        s1 = d.get("sha1_code") or hashlib.sha1(cand_by_uuid[d["uuid"]]["code"].encode("utf-8")).hexdigest()
        assert s1 not in dev_sha1s, f"Duplicate sha1(code) in dev: {s1}"
        dev_sha1s.add(s1)

    numinamath_prepared: List[Dict[str, Any]] = []
    seen_test_uuids: set[str] = set()
    seen_test_sha1: set[str] = set()
    attempted_nm = 0
    gt_failed_nm = 0
    cut_failed_nm = 0
    replaced_uuids: List[str] = []
    max_rss_mb = 0.0

    pn_attempted = 0
    pn_failed = 0
    proofnet_prepared: List[Dict[str, Any]] = []

    tls = threading.local()
    workers_lock = threading.Lock()
    tok_lock = threading.Lock()
    created_workers: List[PersistentLeanInfoTreeWorker] = []

    def _get_worker() -> PersistentLeanInfoTreeWorker:
        w = getattr(tls, "worker", None)
        if w is None:
            w = PersistentLeanInfoTreeWorker(
                rss_limit_mb=5800.0,
                rss_anon_limit_mb=2500.0,
                request_timeout_sec=35.0,
            )
            w.ensure_started()
            tls.worker = w
            with workers_lock:
                created_workers.append(w)
        return w

    try:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # 1. Prepare 200 NuminaMath-LEAN test items (75 / 75 / 50)
            for stratum, quota in test_targets.items():
                manifest_for_stratum = [
                    cand_by_uuid[r["uuid"]]
                    for r in manifest_test_items
                    if r["stratum"] == stratum and r["uuid"] in cand_by_uuid
                ]
                manifest_stratum_set = {c["uuid"] for c in manifest_for_stratum}
                fallback_pool = [
                    c for c in test_cands_by_stratum[stratum] if c["uuid"] not in manifest_stratum_set
                ]
                ordered_pool = manifest_for_stratum + fallback_pool

                def _eval_nm_candidate(task: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                    order_idx, cand = task
                    uid = cand["uuid"]
                    gt = cand["code"]
                    sha1_code = cand.get("sha1_code") or hashlib.sha1(gt.encode("utf-8")).hexdigest()
                    in_manifest = uid in manifest_stratum_set
                    w = _get_worker()
                    local_rss = 0.0

                    # Skip redundant verify(gt) for items already verified 260/260 in split_manifest.json
                    if not in_manifest:
                        ver_gt = w.verify(gt, req_id=f"nm_gt_{stratum}_{order_idx}")
                        local_rss = max(local_rss, float(ver_gt.get("worker_rss_mb", 0.0)))
                        if not ver_gt.get("verified", False):
                            return {
                                "status": "gt_failed",
                                "uid": uid,
                                "sha1_code": sha1_code,
                                "in_manifest": in_manifest,
                                "rss": local_rss,
                            }

                    with tok_lock:
                        cands = _candidate_tail_cuts(gt, tokenizer)[:12]
                    if not cands:
                        return {
                            "status": "cut_failed",
                            "uid": uid,
                            "sha1_code": sha1_code,
                            "in_manifest": in_manifest,
                            "rss": local_rss,
                        }

                    stmt_only = _extract_stmt_only(gt)
                    chosen: Optional[Dict[str, Any]] = None
                    for c_idx, (partial_code, cut_indent, tail_tok, tail_ln) in enumerate(cands):
                        suffix = cut_indent + "sorry\n"
                        if not partial_code.endswith(suffix):
                            continue
                        dag = w.extract_dag(partial_code, req_id=f"nm_dag_{stratum}_{order_idx}_{c_idx}")
                        local_rss = max(local_rss, float(dag.get("worker_rss_mb", 0.0)))
                        if (
                            dag.get("ok", False)
                            and not dag.get("has_errors", True)
                            and bool(dag.get("open_goals"))
                            and len(dag.get("nodes", [])) >= 1
                        ):
                            partial_prefix = partial_code[: -len(suffix)]
                            with tok_lock:
                                raw_full_tokens = len(tokenizer.encode(gt, add_special_tokens=False))
                                partial_tokens = len(tokenizer.encode(partial_code, add_special_tokens=False))
                            chosen = {
                                "uuid": uid,
                                "dataset_source": "numinamath_lean_test",
                                "bucket": stratum,
                                "stratum": stratum,
                                "problem_type": cand.get("problem_type", ""),
                                "sha1_code": sha1_code,
                                "raw_full_tokens": raw_full_tokens,
                                "partial_tokens": partial_tokens,
                                "partial_code": partial_code,
                                "partial_prefix": partial_prefix,
                                "cut_indent": cut_indent,
                                "stmt_only": stmt_only,
                                "ground_truth_tail_tokens": tail_tok,
                                "ground_truth_tail_lines": tail_ln,
                                "dag": dag,
                                "ground_truth_code": gt,
                            }
                            break

                    if chosen is None:
                        return {
                            "status": "cut_failed",
                            "uid": uid,
                            "sha1_code": sha1_code,
                            "in_manifest": in_manifest,
                            "rss": local_rss,
                        }
                    return {
                        "status": "ok",
                        "uid": uid,
                        "sha1_code": sha1_code,
                        "in_manifest": in_manifest,
                        "rss": local_rss,
                        "chosen": chosen,
                    }

                stratum_selected: List[Dict[str, Any]] = []
                pool_idx = 0
                while len(stratum_selected) < quota and pool_idx < len(ordered_pool):
                    needed = quota - len(stratum_selected)
                    margin = (num_workers if stratum == "gt_4.0k" else 2) if needed == quota else num_workers
                    batch_target = needed + margin
                    batch: List[Tuple[int, Dict[str, Any]]] = []
                    batch_seen_uids: set[str] = set()
                    batch_seen_sha1: set[str] = set()

                    while len(batch) < batch_target and pool_idx < len(ordered_pool):
                        cand = ordered_pool[pool_idx]
                        cur_idx = pool_idx
                        pool_idx += 1
                        uid = cand["uuid"]
                        if uid in seen_test_uuids or uid in dev_uuids or uid in batch_seen_uids:
                            continue
                        assert _bucket_for_uuid(uid) == "test", f"Leakage: {uid} hashed to dev!"
                        gt = cand["code"]
                        sha1_code = cand.get("sha1_code") or hashlib.sha1(gt.encode("utf-8")).hexdigest()
                        if sha1_code in seen_test_sha1 or sha1_code in dev_sha1s or sha1_code in batch_seen_sha1:
                            continue
                        batch_seen_uids.add(uid)
                        batch_seen_sha1.add(sha1_code)
                        batch.append((cur_idx, cand))

                    if not batch:
                        break

                    results = list(executor.map(_eval_nm_candidate, batch))
                    for res in results:
                        if len(stratum_selected) >= quota:
                            break
                        attempted_nm += 1
                        max_rss_mb = max(max_rss_mb, float(res.get("rss", 0.0)))
                        uid = res["uid"]
                        if res["status"] == "gt_failed":
                            gt_failed_nm += 1
                            if res["in_manifest"]:
                                replaced_uuids.append(uid)
                            continue
                        if res["status"] == "cut_failed":
                            cut_failed_nm += 1
                            if res["in_manifest"]:
                                replaced_uuids.append(uid)
                            continue
                        seen_test_uuids.add(uid)
                        seen_test_sha1.add(res["sha1_code"])
                        stratum_selected.append(res["chosen"])
                        if len(stratum_selected) % 25 == 0:
                            print(
                                f"[prepare:{stratum}] {len(stratum_selected)}/{quota} "
                                f"(attempted={attempted_nm}, rss={max_rss_mb:.0f} MB)",
                                flush=True,
                            )

                assert len(stratum_selected) == quota, (
                    f"Stratum {stratum} only reached {len(stratum_selected)}/{quota}!"
                )
                numinamath_prepared.extend(stratum_selected)

            # 2. Prepare 20 ProofNet-Lean4 probe items from proofnet/test.jsonl
            pn_files = _find_proofnet_files()
            test_jsonls = [p for p in pn_files if p.name == "test.jsonl"]
            assert test_jsonls, f"proofnet/test.jsonl not found among {pn_files}"
            pn_path = test_jsonls[0]

            with open(pn_path, "r", encoding="utf-8") as f:
                pn_records = [json.loads(line) for line in f if line.strip()]

            # If manifest already selected specific probe_items, prioritize their UUID order deterministically
            probe_uuid_order = {
                r["uuid"]: idx
                for idx, r in enumerate(manifest.get("proofnet_v415_probe", {}).get("probe_items", []))
            }
            normalized_pn: List[Dict[str, Any]] = []
            seen_pn_uuids: set[str] = set()
            for rec in pn_records:
                if not (rec.get("formal_statement") or "").strip():
                    continue
                norm = normalize_proofnet_item(rec)
                if norm["uuid"] in seen_pn_uuids:
                    continue
                seen_pn_uuids.add(norm["uuid"])
                normalized_pn.append(norm)

            normalized_pn.sort(
                key=lambda r: (
                    0 if r["uuid"] in probe_uuid_order else 1,
                    probe_uuid_order.get(r["uuid"], 10**9),
                )
            )

            def _eval_pn_candidate(task: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                pn_idx, norm = task
                w = _get_worker()
                partial_code = norm["partial_code"]
                dag = w.extract_dag(partial_code, req_id=f"pn_dag_{pn_idx}")
                local_rss = float(dag.get("worker_rss_mb", 0.0))
                ver = w.verify(partial_code, req_id=f"pn_ver_{pn_idx}")
                local_rss = max(local_rss, float(ver.get("worker_rss_mb", 0.0)))

                ok_dag = (
                    bool(dag.get("ok", False))
                    and not bool(dag.get("has_errors", True))
                    and len(dag.get("open_goals", [])) >= 1
                )
                ok_ver = (
                    bool(ver.get("ok", False))
                    and not bool(ver.get("has_errors", True))
                    and ver.get("errors", []) == []
                )
                if not (ok_dag and ok_ver):
                    return {"ok": False, "rss": local_rss}

                with tok_lock:
                    tok_len = len(tokenizer.encode(partial_code, add_special_tokens=False))
                return {
                    "ok": True,
                    "rss": local_rss,
                    "item": {
                        "uuid": norm["uuid"],
                        "name": norm["name"],
                        "dataset_source": "proofnet_lean4_test",
                        "bucket": "proofnet_probe",
                        "stratum": "proofnet_probe",
                        "sha1_code": hashlib.sha1(partial_code.encode("utf-8")).hexdigest(),
                        "raw_full_tokens": tok_len,
                        "partial_tokens": tok_len,
                        "partial_code": partial_code,
                        "partial_prefix": norm["partial_prefix"],
                        "cut_indent": norm["cut_indent"],
                        "stmt_only": norm["stmt_only"],
                        "header": norm["header"],
                        "formal_statement": norm["formal_statement"],
                        "dag": dag,
                        "ground_truth_code": None,
                    },
                }

            pn_idx = 0
            while len(proofnet_prepared) < proofnet_target and pn_idx < len(normalized_pn):
                needed = proofnet_target - len(proofnet_prepared)
                batch_target = needed + (2 if needed == proofnet_target else num_workers)
                pn_batch = [
                    (pn_idx + offset, norm)
                    for offset, norm in enumerate(normalized_pn[pn_idx : pn_idx + batch_target])
                ]
                pn_idx += len(pn_batch)
                pn_results = list(executor.map(_eval_pn_candidate, pn_batch))
                for res in pn_results:
                    if len(proofnet_prepared) >= proofnet_target:
                        break
                    pn_attempted += 1
                    max_rss_mb = max(max_rss_mb, float(res.get("rss", 0.0)))
                    if not res["ok"]:
                        pn_failed += 1
                        continue
                    proofnet_prepared.append(res["item"])

            assert len(proofnet_prepared) == proofnet_target, (
                f"ProofNet probe only verified {len(proofnet_prepared)}/{proofnet_target}!"
            )
    finally:
        for w in created_workers:
            w.close()

    # Final strict zero-leakage & integrity assertions across all 220 prepared items
    final_nm_uuids = {it["uuid"] for it in numinamath_prepared}
    assert len(numinamath_prepared) == 200
    assert len(proofnet_prepared) == 20
    assert dev_uuids.isdisjoint(final_nm_uuids), "Dev/Test UUID overlap detected!"
    assert all(_bucket_for_uuid(u) == "test" for u in final_nm_uuids), "NuminaMath test partition violation!"
    all_final_sha1 = [it["sha1_code"] for it in numinamath_prepared]
    assert len(all_final_sha1) == len(set(all_final_sha1)), "Duplicate sha1(code) in prepared test items!"
    assert dev_sha1s.isdisjoint(set(all_final_sha1)), "Dev/Test sha1(code) overlap detected!"

    # If any manifest test item was replaced during partial-cut verification, sync split_manifest.json
    if replaced_uuids:
        updated_test_items = []
        for it in numinamath_prepared:
            cand = cand_by_uuid[it["uuid"]]
            updated_test_items.append(
                {
                    "uuid": it["uuid"],
                    "problem_type": it["problem_type"],
                    "qwen3_tokens": it["raw_full_tokens"],
                    "chars": cand["chars"],
                    "have_count": cand["have_count"],
                    "lemma_count": cand["lemma_count"],
                    "stratum": it["stratum"],
                    "formal_statement": cand["formal_statement"],
                    "sha1_code": it["sha1_code"],
                }
            )
        manifest["test_items"] = updated_test_items
        by_stratum = {
            s: [r for r in updated_test_items if r["stratum"] == s]
            for s in ("1.5k_2.5k", "2.5k_4.0k", "gt_4.0k")
        }
        manifest["repair_test_uuids"] = [
            r["uuid"]
            for r in (
                by_stratum["gt_4.0k"][:34]
                + by_stratum["2.5k_4.0k"][:33]
                + by_stratum["1.5k_2.5k"][:33]
            )
        ][:100]
        manifest["stats"]["test_counts"] = {k: len(v) for k, v in by_stratum.items()}
        manifest["stats"]["test_total"] = len(updated_test_items)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(
            f"[prepare] Synced {len(replaced_uuids)} replaced test items into {manifest_path}",
            flush=True,
        )

    bucket_counts = {
        s: sum(1 for it in numinamath_prepared if it["bucket"] == s)
        for s in ("1.5k_2.5k", "2.5k_4.0k", "gt_4.0k")
    }
    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest_path": str(manifest_path),
        "numinamath_parquet_path": str(pq_path),
        "proofnet_jsonl_path": str(pn_path),
        "lean_toolchain": "leanprover/lean4:v4.15.0",
        "tokenizer": "Goedel-LM/Goedel-Prover-V2-8B",
        "counts": {
            "numinamath_total": len(numinamath_prepared),
            "numinamath_by_bucket": bucket_counts,
            "proofnet_probe": len(proofnet_prepared),
            "total": len(numinamath_prepared) + len(proofnet_prepared),
        },
        "verification_stats": {
            "numinamath_attempted": attempted_nm,
            "numinamath_gt_failed": gt_failed_nm,
            "numinamath_cut_failed": cut_failed_nm,
            "replaced_from_manifest": replaced_uuids,
            "proofnet_attempted": pn_attempted,
            "proofnet_failed": pn_failed,
            "max_worker_rss_mb": round(max_rss_mb, 2),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "leakage_checks": {
            "dev_test_uuid_disjoint": True,
            "zero_duplicate_sha1_code": True,
            "all_numinamath_test_hash_ge_20": True,
            "all_proofnet_errors_empty_aside_sorry": True,
        },
        "items": numinamath_prepared + proofnet_prepared,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(
        f"Saved prepared N={payload['counts']['total']} suite to {out_path} "
        f"(buckets={bucket_counts}, proofnet={len(proofnet_prepared)}, "
        f"replaced={len(replaced_uuids)}, elapsed={payload['verification_stats']['elapsed_sec']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_PREPARED_PATH)
    parser.add_argument("--reuse-manifest", action="store_true")
    parser.add_argument("--proofnet-target", type=int, default=20)
    args = parser.parse_args()
    prepare_v32_test_suite(
        manifest_path=args.manifest,
        out_path=args.out,
        reuse_manifest=args.reuse_manifest,
        proofnet_target=args.proofnet_target,
    )


if __name__ == "__main__":
    main()
