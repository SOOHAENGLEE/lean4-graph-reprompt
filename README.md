# Lean 4 InfoTree 3-Tier Adaptive Graph RePrompting

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Lean 4.15.0](https://img.shields.io/badge/Lean-v4.15.0%20%2B%20Mathlib-blue)](https://leanprover-community.github.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2Bcu132-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **TL;DR**: Kernel-guided text-level proof folding eliminates **100% of CUDA OOM crashes (`9 -> 0`, exact McNemar $p = 0.0039$)** and cuts P90 prompt length by **48.8% (`6,205 -> 3,175` tokens)** when running an 8B neural theorem prover (`Goedel-Prover-V2-8B`, 4-bit NF4) on an **8 GiB RTX 4060 Ti** across long Mathlib proofs and multi-turn compiler error repair.

---

## 1. Problem Statement

Open-weight neural theorem provers accumulate long proof prefixes, helper lemmas, and multi-turn Lean compiler feedback. On consumer 8 GiB GPUs, prompts exceeding ~3,200 tokens trigger WDDM memory spill (doubling prefill latency from `1,498 ms` to `3,094 ms`) and culminate in CUDA Out-of-Memory (`OOM`) failures (at `L = 8,000` in the `max_new_tokens=64` hardware probe, and starting at `L = 6,246` in the full `max_new_tokens=384, k=4` evaluation).

Naive text-compression remedies fail for formal verification:
- **Sliding-window tail truncation** discards early theorem declarations, imports, and `Type`/`def` definitions needed to resolve downstream goals.
- **Regex-based `have`-stubbing with `by sorry`** breaks type-checking on computational definitions and induces **`48.25%` `sorry` contagion** (the model copies `by sorry` into its continuation instead of proving the goal).

Our key observation from Curry–Howard proof irrelevance in Lean 4 is that **computational definitions (`Type` / `def` / `let`) must remain intact, whereas kernel-verified `Prop` proof bodies can be safely folded into reversible comment stubs**—provided recent tactics near the active goal frontier stay unfolded (*Tail Anchoring*) and final verification splices generated tactics back into the original unfolded prefix.

---

## 2. Method Overview (3-Stage Pipeline)

```text
Raw Lean 4 Prefix + Compiler Errors
  │
  ├──( L <= 3,200 tok )──▶ Adaptive Passthrough (zero modification, preserves short-proof hints)
  │
  └──( L >  3,200 tok )──▶ [Stage 1] Persistent Lean 4.15.0 InfoTree Extraction & 5 Soundness Guards (C1–C5)
                                       │  (C1 Closed, C2 Meta.isProp, C3 Zero Open-MVar, C4 Explicit Type, C5 Lexical)
                                       ▼
                           [Stage 2] 3-Tier Adaptive Graph RePrompting
                                       ├─ Tier 0: Fold verified Prop bodies -> `by /- [VERIFIED_FOLDED:<uid>] -/`
                                       │          + Tail Anchoring (last 250 tok unfolded to prevent stub-refill)
                                       └─ Tier 1: Compact unused hypothesis signatures by dependency score
                                                  (fallback cascade: relax min_body -> strip comments -> hard tail cap)
                                       ▼
                           [Stage 3] Splice Verification & Error-Driven Un-Compaction (Idea D)
                                       └─ Restore folded stubs into original prefix -> Lean kernel check (0 sorryAx)
                                          On failure, map compiler identifier errors back to compacted UIDs for Turn 2
```

1. **Stage 1 — Kernel InfoTree Extraction & 5 Soundness Guards (`C1`–`C5`)**: `InfoTreeDAGWorker.lean` + [`prop_dag_folder.py`](src/dynadag/folding/prop_dag_folder.py) classify tactic nodes using Lean 4's elaborator state. Only closed `Prop` subproofs with zero open metavariable coupling, explicit types, and lexical containment are eligible for folding; all `Type`/`def`/`let` bindings are unconditionally protected.
2. **Stage 2 — 3-Tier Adaptive Graph RePrompting (`trigger = 3,200` tokens)**: Short prompts (`L <= 3,200`) pass through unchanged. Above `3,200` tokens—chosen from an independent hardware VRAM probe (`goedel8b_vram_probe.json`, `max_new_tokens=64`, OOM at `L = 8,000`; actual `max_new_tokens=384, k=4` eval OOM onset at `L = 6,246`), *not* tuned on the test set—Tier 0 replaces verified `Prop` bodies with `by /- [VERIFIED_FOLDED:<uid>] -/` comment stubs (preventing `sorry` contagion) while keeping the trailing frontier unfolded (`keep_tail_tokens=250`). If still over budget, Tier 1 compacts non-ancestor hypothesis signatures by BFS graph distance and symbol overlap.
3. **Stage 3 — Splice Gate & Error-Driven Un-Compaction**: Every model continuation is spliced back into the original unfolded prefix before final `Lean v4.15.0` verification (`splice_folded_proof`), guaranteeing zero `sorry`/`admit`/stub smuggling. On Turn-1 verification failure, `uncompact_by_errors` parses Lean diagnostics (`unknown identifier`, etc.) to selectively restore compacted signatures in Turn 2 while keeping `Prop` bodies folded.

---

## 3. Main Results (`N=120`, 2 Turns, Best-of-4, 100% Lean v4.15.0 Verified)

All metrics below are computed directly from the single raw JSONL log ([`results/eval_n120/`](results/eval_n120/)) using `Goedel-Prover-V2-8B` (4-bit NF4) on an RTX 4060 Ti (8 GiB), with **503 / 503** passing proofs independently re-verified by `Lean v4.15.0 + Mathlib v4.15.0` ([`docs/integrity_audit.log`](docs/integrity_audit.log)).

![Overall 5-Way Solve Rate and Stratified OOM](figures/fig1_5way_pass_and_oom_stratified.png)
![Hardware WDDM Probe and L>3200 Pareto Frontier](figures/fig4_hardware_probe_and_pareto.png)

### Table A — Symmetric Active-Trigger Cohort (`L > 3,200`, `n=48`)
*Most fair head-to-head comparison: all five methods actively operate on these long prompts.*

| Arm (`L > 3,200`, `n=48`) | Pass@1 (%) | **Pass@4 (%)** | **CUDA OOM (`n` / %)** | Mean / P90 Tok | Max VRAM (MiB) | Non-OOM Row GPU (s) | McNemar $p$ (P@4 vs Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Strip_Comments`** | 22.92 | **35.42** (17/48) | 4 (8.33%) | 5,008.3 / 6,510 | 7,391.4 | 34.91 | $1.0000$ |
| **`Graph_RePrompt (Ours)`** | **22.92** | **33.33** (16/48) | **0 (0.00%)** | 2,696.3 / **3,193** | **6,622.3** | 36.73 | Ref. |
| `Full_History` | 22.92 | 31.25 (15/48) | 9 (18.75%) | 6,054.7 / 7,118 | 7,404.7 | 35.65 | $1.0000$ |
| `Sliding_Window_Recent` | 16.67 | 29.17 (14/48) | **0 (0.00%)** | 2,637.6 / 3,198 | 6,622.5 | 36.34 | $0.6875$ |
| `Syntactic_G1G2_Fixed` | 16.67 | 22.92 (11/48) | 1 (2.08%) | 3,589.9 / 4,674 | 7,257.6 | 26.89 | $0.1250$ |

### Table B — Full Deterministic Held-Out Slice (`N=120`: NuminaMath-LEAN 100 + ProofNet 20)

| Arm (`N=120`) | Overall P@1 (%) | Overall P@4 (%) | Numina P@4 (%) | ProofNet P@4 (%) | OOM (`n` / %) | Mean / P90 Tok | Max VRAM (MiB) | Standalone GPU (s)* | Sorry / Refill (%) | McNemar $p$ (P@4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_History` | **22.50** | 37.50 | 41.00 | 20.00 | 9 / 7.50 | 3,560.9 / 6,205 | 7,404.7 | 6,997.13 | 0.51 / 0.00 | $1.0000$ |
| `Sliding_Window_Recent` | 20.00 | 37.50 | 41.00 | 20.00 | **0 / 0.00** | 2,140.6 / 3,196 | 6,622.5 | 7,679.13 | 1.02 / 0.89 | $1.0000$ |
| `Syntactic_G1G2_Fixed` | 13.33 | 25.00 | 26.00 | 20.00 | 1 / 0.83 | 2,182.0 / 4,027 | 7,257.6 | 6,414.09 | 48.25 / 48.13 | $0.0004$ |
| `Strip_Comments` | 20.83 | 32.50 | 35.00 | 20.00 | 4 / 3.33 | 2,884.8 / 4,762 | 7,391.4 | 7,296.89 | 0.87 / 0.00 | $0.1185$ |
| **`Graph_RePrompt (Ours)`** | **22.50** | **38.33** | **42.00** | 20.00 | **0 / 0.00** | 2,147.6 / **3,175** | **6,622.3** | 7,679.62 | 1.15 / 4.59 | Ref. |

- **Statistically Significant System Gains**: Eliminates all `9 -> 0` CUDA OOM events vs. `Full_History` (two-sided exact McNemar **$p = 0.0039$**), cuts peak GPU VRAM by **`782.4 MiB`** (`7,404.7 -> 6,622.3 MiB`), and reduces Turn-1 mean prompt length by **`-1,257.36` tokens** (Wilcoxon **$p < 10^{-4}$**).
- **Accuracy Significance Note**: Pass@4 accuracy improvements over `Syntactic_G1G2_Fixed` are strongly significant ($p = 0.0004$ overall), whereas Pass@4 differences against `Full_History`, `Sliding_Window_Recent`, and `Strip_Comments` are **not** statistically significant ($p \ge 0.1185$ overall, $p \ge 0.6875$ on `L > 3,200`).

---

## 4. Repository Structure & Quick Start

```text
├── README.md
├── LICENSE                                      # MIT License
├── requirements.txt
├── docs/
│   ├── REPRODUCIBILITY_AND_VERIFICATION.md      # Protocol, split hygiene, SHA-256 manifest, scope pivot
│   ├── FAIRNESS_AND_ETHICS_AUDIT.md             # GPU timing, baseline symmetry, contamination & limits audit
│   ├── CITATIONS_AUDIT.md                       # 26/26 primary-source citation audit
│   ├── verified_references.bib                  # Verified BibTeX entries (arXiv/OpenReview/ACL/PMLR/Springer)
│   └── integrity_audit.log                      # Full Lean v4.15.0 (503/503) re-verification stdout log
├── src/dynadag/folding/                         # Prop-vs-Type folder, context manager, baselines, splits, Lean IPC
├── lean_mathlib_env/                            # Lean v4.15.0 InfoTreeDAGWorker source (no .lake cache)
├── scripts/                                     # Suite prep / 5-way eval / figure+table builder / integrity audit
├── tests/                                       # Unit & fairness test suite (27 tests)
├── results/
│   ├── eval_n120/                               # Raw turn1/2 JSONL logs, summary JSON, VRAM probe, run log
│   ├── pilot_dev_n20/                           # Held-in Dev pilot (N=20) summary and artifacts
│   ├── preliminary_kv_audit/                    # Preliminary 9-way fair KV-cache audit (pivot evidence)
│   └── splits/                                  # SHA-256 split manifest & prepared suite
├── figures/                                     # Publication figures (fig1–fig4 PNG & PDF)
└── tables/                                      # LaTeX booktabs tables (table1–table2)
```

### Quick Start & 1-Line Verification

```bash
git clone https://github.com/SOOHAENGLEE/lean4-graph-reprompt.git
cd lean4-graph-reprompt
pip install -r requirements.txt
```

**1. Instant 1-Line Integrity & Table Parity Audit (`< 1s`, No GPU or Mathlib Required)**  
Independently checks `24,105` assertions across Dev/Test SHA-256 disjointness, JSONL schema completeness, `<= 3,200` budget caps, `passthrough_full` bit-identity, statistical re-aggregation, and LaTeX table number parity:
```bash
PYTHONPATH=src python scripts/verify_v32_integrity.py --no-lean --require-tables --log-out /tmp/v32_audit.log
```

**2. Rebuild Figures & LaTeX Tables (+ Automated Layout Audit)**
```bash
PYTHONPATH=src python scripts/plot_v32_thesis_artifacts.py
```

**3. Full Lean v4.15.0 Kernel Re-Verification (`503/503`) & Unit Tests (`27/27`)**
```bash
(cd lean_mathlib_env && lake exe cache get && lake build InfoTreeDAGWorker)
PYTHONPATH=src python scripts/verify_v32_integrity.py --reverify-passing --require-tables --log-out /tmp/v32_full_lean_audit.log
PYTHONPATH=src pytest -q tests/
```

---

## 5. Limitations & Transparency

1. **Standalone GPU Time Reconstruction (`*`)**: In `results/eval_n120/turn{1,2}_gen.jsonl`, `Graph_RePrompt` and `Sliding_Window_Recent` reused `107` bitwise-identical `passthrough_full` rows (`+4,293.45s`) from `Full_History` and logged `gpu_ms = 0.0` (raw sum `3,386.17s` vs. `6,997.13s`). Reconstructed standalone GPU time is **`7,679.62s` vs. `6,997.13s`** (`Full_History` exited early on 9 OOM items; non-OOM per-row latency on `L > 3,200` is `36.73s` vs. `35.65s`). We make **no** wall-clock speedup claim.
2. **Baseline Symmetry on `L <= 3,200` (`n=72`)**: Adaptive Passthrough is enabled for `Graph_RePrompt` and `Sliding_Window_Recent`, whereas `Strip_Comments` (`30.56%` vs. `41.67%`, exact McNemar $p = 0.0215$) and `Syntactic_G1G2_Fixed` (`26.39%`) transform unconditionally on `L <= 3,200`. On the symmetric `L > 3,200` (`n=48`) cohort, `Strip_Comments` reaches higher raw Pass@4 (`35.42%`) at the cost of `4` OOMs (`8.33%`, P90 `6,510` tok), while `Graph_RePrompt` achieves the highest zero-OOM Pass@4 (`33.33%`, `0` OOMs, P90 `3,193` tok).
3. **Temporal Contamination & Single-Backbone Scope**: `Goedel-Prover-V2-8B` (Aug 2025) was released after `NuminaMath-LEAN` (Apr 2025) and `ProofNet` (2023), so absolute Pass@k scores should not be interpreted as contamination-free generalization. Experiments evaluate a single 8B 4-bit model on a single RTX 4060 Ti using Tail-Cut partial continuations on NuminaMath-LEAN (retaining a median `96.45%` verified prefix and cutting a median `126.0` tokens / `3.63%` / `9` lines at the frontier; `split_manifest.json`'s `median_rho_tokens_test = 0.496` measures the Tier-0 folding compression ratio `final_toks / raw_toks`, not the Tail-Cut prefix fraction).
4. **Folding Fallbacks & Idea-D Telemetry**: Across `L > 3,200`, `Graph_RePrompt` invoked hard tail truncation (`tail_hard_capped`) on `15` rows (`6` in T1, `9` in T2). Error-driven un-compaction (Idea D) triggered `23` times across verification logs (`9` in Turn 1 covering `14` UIDs; `14` in Turn 2 covering `36` UIDs). Only the `9` Turn-1 triggers fed into Turn 2 generation, rescuing `0/9` items (`max_turns=2`).
5. **Preliminary KV-Cache Audit (Pivot Evidence)**: A prior 9-way zero-asymmetry audit (`results/preliminary_kv_audit/TRUTH_TEST_REPORT.md`, `700` pairs / `6,300` GPU forwards) found `0/8` statistically significant Proof-DAG wins over uniform KV baselines, motivating the scope pivot to text-level InfoTree graph reprompting.

---

## 6. Citation

```bibtex
@misc{lee2026lean4graphreprompt,
  title  = {Soundness-Preserving {Prop}-vs-{Type} {InfoTree} Graph RePrompting for Memory-Bounded {Lean} 4 Theorem Proving},
  author = {Lee, Soohaeng},
  year   = {2026},
  note   = {Bachelor's Thesis, Department of Artificial Intelligence, The Catholic University of Korea},
  url    = {https://github.com/SOOHAENGLEE/lean4-graph-reprompt}
}
```
