"""Deterministic SHA-256 disjoint Dev / Held-Out Test split builder (v32)."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from dynadag.folding import PersistentLeanInfoTreeWorker, SoundPropDAGFolder


NUMINAMATH_SNAPSHOT = "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94"
DEFAULT_OUTPUT = Path("outputs/autoresearch_v32/splits/split_manifest.json")


def _find_numinamath_parquet() -> Path:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--AI-MO--NuminaMath-LEAN/snapshots/*/*/*.parquet"
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"NuminaMath-LEAN parquet not found matching {pattern}")
    return Path(matches[0])


def _find_proofnet_files() -> List[Path]:
    jsonl_pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--UDACA--proofnet-lean4/snapshots/*/proofnet/*.jsonl"
    )
    jsonls = [Path(p) for p in sorted(glob.glob(jsonl_pattern))]
    # Prefer test.jsonl before valid.jsonl
    jsonls.sort(key=lambda p: (0 if p.name == "test.jsonl" else 1, str(p)))
    parquet_pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--UDACA--proofnet-lean4/snapshots/*/*/*.parquet"
    )
    parquets = [Path(p) for p in sorted(glob.glob(parquet_pattern))]
    return jsonls + parquets


_find_proofnet_parquets = _find_proofnet_files


def _load_qwen3_tokenizer() -> AutoTokenizer:
    tok_dir = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Goedel-LM--Goedel-Prover-V2-8B/snapshots/*"
            )
        )
    )[0]
    return AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)


def normalize_proofnet_item(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a ProofNet-Lean4 JSONL/Parquet record per SPEC.md 3.1.D."""
    header = (record.get("header") or "").rstrip()
    formal_statement = (record.get("formal_statement") or "").rstrip()
    name = (record.get("name") or "").strip()
    split = (record.get("split") or "test").strip()
    suffix = " by\n  sorry\n" if formal_statement.endswith(":=") else "\n  sorry\n"
    prefix_hdr = (header + "\n\n") if header else "import Mathlib\n\n"
    partial_code = prefix_hdr + formal_statement + suffix
    cut_indent = "  "
    partial_prefix = partial_code[: -len(cut_indent + "sorry\n")]
    stmt_hash8 = hashlib.sha256(formal_statement.encode("utf-8")).hexdigest()[:8]
    uid = f"proofnet_{split}_{name}_{stmt_hash8}" if name else f"proofnet_{split}_{stmt_hash8}"
    return {
        "uuid": uid,
        "name": name,
        "split": split,
        "header": header,
        "formal_statement": formal_statement,
        "partial_code": partial_code,
        "partial_prefix": partial_prefix,
        "cut_indent": cut_indent,
        "stmt_only": partial_code,
        "dataset_source": "proofnet_lean4_test",
    }


def load_numinamath_candidate_pools(
    tokenizer: Any | None = None,
) -> tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Path]:
    """Load deterministically sorted Dev and stratified Test candidate pools from NuminaMath-LEAN."""
    if tokenizer is None:
        tokenizer = _load_qwen3_tokenizer()
    pq_path = _find_numinamath_parquet()
    table = pq.read_table(
        pq_path,
        columns=["uuid", "problem_type", "formal_statement", "formal_ground_truth"],
    )

    dev_cands: List[Dict[str, Any]] = []
    test_cands_by_stratum: Dict[str, List[Dict[str, Any]]] = {
        "1.5k_2.5k": [],
        "2.5k_4.0k": [],
        "gt_4.0k": [],
    }
    seen_code_hashes = set()

    for i in range(table.num_rows):
        uid = table["uuid"][i].as_py()
        gt = (table["formal_ground_truth"][i].as_py() or "").strip()
        stmt = (table["formal_statement"][i].as_py() or "").strip()
        ptype = table["problem_type"][i].as_py() or ""
        if not uid or not gt or "sorry" in gt:
            continue
        if len(gt) < 2800:
            continue
        if gt.count("have ") + gt.count("lemma ") < 3:
            continue
        code_sig = hashlib.sha1(gt.encode("utf-8")).hexdigest()[:16]
        if code_sig in seen_code_hashes:
            continue
        seen_code_hashes.add(code_sig)

        n_tok = len(tokenizer.encode(gt, add_special_tokens=False))
        if n_tok <= 1500:
            continue

        item = {
            "uuid": uid,
            "problem_type": ptype,
            "qwen3_tokens": n_tok,
            "chars": len(gt),
            "have_count": gt.count("have "),
            "lemma_count": gt.count("lemma "),
            "stratum": _stratum_for_tokens(n_tok),
            "formal_statement": stmt,
            "sha1_code": hashlib.sha1(gt.encode("utf-8")).hexdigest(),
            "code": gt,
        }
        if _bucket_for_uuid(uid) == "dev":
            dev_cands.append(item)
        else:
            test_cands_by_stratum[item["stratum"]].append(item)

    dev_cands.sort(key=lambda x: hashlib.sha256(x["uuid"].encode("utf-8")).hexdigest())
    for k in test_cands_by_stratum:
        test_cands_by_stratum[k].sort(
            key=lambda x: hashlib.sha256(x["uuid"].encode("utf-8")).hexdigest()
        )
    return dev_cands, test_cands_by_stratum, pq_path


def _bucket_for_uuid(uid: str) -> str:
    h = int(hashlib.sha256(uid.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if h < 20 else "test"


def _stratum_for_tokens(n_tok: int) -> str:
    if n_tok < 2500:
        return "1.5k_2.5k"
    if n_tok < 4000:
        return "2.5k_4.0k"
    return "gt_4.0k"


def build_splits(
    out_path: Path = DEFAULT_OUTPUT,
    dev_target: int = 60,
    test_targets: Dict[str, int] | None = None,
    repair_dev_target: int = 20,
    repair_test_target: int = 100,
    proofnet_probe_n: int = 20,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    test_targets = test_targets or {"1.5k_2.5k": 75, "2.5k_4.0k": 75, "gt_4.0k": 50}
    tokenizer = _load_qwen3_tokenizer()
    folder = SoundPropDAGFolder(
        token_counter=lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    )
    dev_cands, test_cands_by_stratum, pq_path = load_numinamath_candidate_pools(tokenizer)

    dev_verified: List[Dict[str, Any]] = []
    test_verified_by_stratum: Dict[str, List[Dict[str, Any]]] = {
        "1.5k_2.5k": [],
        "2.5k_4.0k": [],
        "gt_4.0k": [],
    }
    attempted = 0
    compiled = 0
    max_rss_mb = 0.0
    compile_errors: Dict[str, int] = {}

    with PersistentLeanInfoTreeWorker(rss_limit_mb=6500.0, request_timeout_sec=35.0) as worker:
        def _try_verify_pool(pool: List[Dict[str, Any]], quota: int, out_list: List[Dict[str, Any]], label: str) -> None:
            nonlocal attempted, compiled, max_rss_mb
            for item in pool:
                if len(out_list) >= quota:
                    break
                attempted += 1
                ver = worker.verify(item["code"], req_id=f"{label}_{attempted}")
                max_rss_mb = max(max_rss_mb, float(ver.get("worker_rss_mb", 0.0)))
                if not ver.get("verified", False):
                    err_key = str((ver.get("errors") or [ver.get("error", "unverified")])[0])[:80]
                    compile_errors[err_key] = compile_errors.get(err_key, 0) + 1
                    continue
                dag = worker.extract_dag(item["code"], req_id=f"{label}_dag_{attempted}")
                max_rss_mb = max(max_rss_mb, float(dag.get("worker_rss_mb", 0.0)))
                if not dag.get("ok", False):
                    continue
                fold_res = folder.fold(item["code"], dag, stub_format="S1", tier="tier0")
                compiled += 1
                rec = {k: v for k, v in item.items() if k != "code"}
                rec.update(
                    {
                        "foldable_nodes": len(fold_res.folded_node_ids),
                        "protected_type_nodes": len(fold_res.protected_type_ids),
                        "folded_tokens": fold_res.folded_tokens,
                        "rho_tokens": round(fold_res.rho_tokens, 4),
                        "rho_bytes": round(fold_res.rho_bytes, 4),
                        "verify_ms": ver.get("elapsed_ms"),
                        "dag_ms": dag.get("elapsed_ms"),
                    }
                )
                out_list.append(rec)
                if len(out_list) % 15 == 0:
                    print(
                        f"[{label}] verified {len(out_list)}/{quota} (attempted={attempted}, compiled={compiled}, max_rss={max_rss_mb:.0f} MB)",
                        flush=True,
                    )

        _try_verify_pool(dev_cands, dev_target, dev_verified, "dev")
        for sname, squota in test_targets.items():
            _try_verify_pool(
                test_cands_by_stratum[sname], squota, test_verified_by_stratum[sname], f"test_{sname}"
            )

        # Probe ProofNet-Lean4 statements in v4.15.0 (preferring proofnet/test.jsonl)
        pn_attempted = 0
        pn_passed = 0
        pn_errors: Dict[str, int] = {}
        pn_source_file = ""
        pn_verified_items: List[Dict[str, Any]] = []
        pn_files = _find_proofnet_files()
        if pn_files:
            pn_file = pn_files[0]
            pn_source_file = str(pn_file)
            pn_records: List[Dict[str, Any]] = []
            if pn_file.suffix == ".jsonl":
                with open(pn_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            pn_records.append(json.loads(line))
            else:
                pn_tbl = pq.read_table(pn_file)
                for j in range(pn_tbl.num_rows):
                    pn_records.append({col: pn_tbl[col][j].as_py() for col in pn_tbl.column_names})

            seen_pn_uuids = set()
            for j, raw_rec in enumerate(pn_records):
                if len(pn_verified_items) >= proofnet_probe_n:
                    break
                if not (raw_rec.get("formal_statement") or "").strip():
                    continue
                norm = normalize_proofnet_item(raw_rec)
                if norm["uuid"] in seen_pn_uuids:
                    continue
                seen_pn_uuids.add(norm["uuid"])
                code_pn = norm["partial_code"]
                pn_attempted += 1
                res_pn = worker.extract_dag(code_pn, req_id=f"pn_{j}")
                max_rss_mb = max(max_rss_mb, float(res_pn.get("worker_rss_mb", 0.0)))
                if (
                    res_pn.get("ok", False)
                    and not res_pn.get("has_errors", True)
                    and len(res_pn.get("open_goals", [])) >= 1
                ):
                    pn_passed += 1
                    pn_verified_items.append(
                        {
                            "uuid": norm["uuid"],
                            "name": norm["name"],
                            "split": norm["split"],
                            "dataset_source": norm["dataset_source"],
                            "qwen3_tokens": len(tokenizer.encode(code_pn, add_special_tokens=False)),
                            "formal_statement": norm["formal_statement"],
                            "header": norm["header"],
                            "dag_ms": res_pn.get("elapsed_ms"),
                        }
                    )
                else:
                    ek = str(
                        (res_pn.get("messages") or [{}])[0].get("text", res_pn.get("error", "err"))
                    )[:80]
                    pn_errors[ek] = pn_errors.get(ek, 0) + 1

    test_verified = (
        test_verified_by_stratum["1.5k_2.5k"]
        + test_verified_by_stratum["2.5k_4.0k"]
        + test_verified_by_stratum["gt_4.0k"]
    )
    dev_uuids = {r["uuid"] for r in dev_verified}
    test_uuids = {r["uuid"] for r in test_verified}
    assert dev_uuids.isdisjoint(test_uuids), "Dev/Test UUID overlap detected!"
    all_sha1 = [r["sha1_code"] for r in dev_verified + test_verified]
    assert len(all_sha1) == len(set(all_sha1)), "Duplicate sha1(code) detected across Dev/Test!"
    assert all(
        int(hashlib.sha256(u.encode("utf-8")).hexdigest(), 16) % 100 >= 20 for u in test_uuids
    ), "Test UUID partition invariant violated!"
    assert all(
        int(hashlib.sha256(u.encode("utf-8")).hexdigest(), 16) % 100 < 20 for u in dev_uuids
    ), "Dev UUID partition invariant violated!"

    # Multi-turn repair subsets drawn strictly from respective Dev / Test verified pools
    repair_dev_uuids = [r["uuid"] for r in dev_verified[:repair_dev_target]]
    repair_test_uuids = [
        r["uuid"]
        for r in (
            test_verified_by_stratum["gt_4.0k"][:34]
            + test_verified_by_stratum["2.5k_4.0k"][:33]
            + test_verified_by_stratum["1.5k_2.5k"][:33]
        )
    ][:repair_test_target]
    assert set(repair_dev_uuids).isdisjoint(set(repair_test_uuids))

    rhos_dev = sorted(r["rho_tokens"] for r in dev_verified)
    rhos_test = sorted(r["rho_tokens"] for r in test_verified)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hf_dataset": "AI-MO/NuminaMath-LEAN",
        "hf_parquet_path": str(pq_path),
        "hf_snapshot_hint": NUMINAMATH_SNAPSHOT,
        "lean_toolchain": "leanprover/lean4:v4.15.0",
        "partition_rule": "sha256(uuid) % 100 < 20 => dev; >= 20 => test",
        "stats": {
            "candidate_dev_pool": len(dev_cands),
            "candidate_test_pool": {k: len(v) for k, v in test_cands_by_stratum.items()},
            "attempted": attempted,
            "compiled_verified": compiled,
            "elaboration_rate": round(compiled / max(1, attempted), 4),
            "max_worker_rss_mb": round(max_rss_mb, 2),
            "dev_count": len(dev_verified),
            "test_counts": {k: len(v) for k, v in test_verified_by_stratum.items()},
            "test_total": len(test_verified),
            "repair_dev_count": len(repair_dev_uuids),
            "repair_test_count": len(repair_test_uuids),
            "median_rho_tokens_dev": rhos_dev[len(rhos_dev) // 2] if rhos_dev else None,
            "median_rho_tokens_test": rhos_test[len(rhos_test) // 2] if rhos_test else None,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "proofnet_v415_probe": {
            "source_file": pn_source_file,
            "attempted": pn_attempted,
            "passed_zero_errors": pn_passed,
            "selected_count": len(pn_verified_items),
            "top_errors": dict(sorted(pn_errors.items(), key=lambda x: -x[1])[:5]),
            "probe_items": pn_verified_items,
        },
        "top_compile_errors": dict(sorted(compile_errors.items(), key=lambda x: -x[1])[:8]),
        "dev_items": dev_verified,
        "test_items": test_verified,
        "repair_dev_uuids": repair_dev_uuids,
        "repair_test_uuids": repair_test_uuids,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved split manifest to {out_path} ({json.dumps(manifest['stats'])})")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dev-target", type=int, default=60)
    args = parser.parse_args()
    build_splits(out_path=args.out, dev_target=args.dev_target)


if __name__ == "__main__":
    main()
