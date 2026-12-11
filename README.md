# Compiler-Verified Adaptive Proof-DAG Context Re-Prompting for Memory-Bounded Lean 4 Neural Theorem Proving

[![Thesis (PDF)](https://img.shields.io/badge/Thesis-B.S.%202027-b31b1b.svg)](https://github.com/SOOHAENGLEE/lean4-graph-reprompt/releases/tag/v1.0.0-thesis)
[![Lean v4.15.0](https://img.shields.io/badge/Lean-v4.15.0%20%2B%20Mathlib-blue.svg)](https://leanprover-community.github.io/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **TL;DR**: Without additional model training, `Graph_RePrompt` extracts a static dependency DAG from Lean 4's compiler `InfoTree` to cap prompts at $\le 3,200$ tokens on an **8 GiB RTX 4060 Ti** (`Goedel-Prover-V2-8B`, 4-bit NF4, `Lean v4.15.0`). On the symmetric active-trigger long-context cohort (**`L > 3,200`, `N = 48`**), it reduces CUDA OOM crashes from **`9 (18.75%) → 0 (0.00%)`** (exact McNemar $p = 0.0039$), cuts mean prompt length by **55.5% (`6,055 → 2,696` tokens)** (P90 `7,118 → 3,193`), and lowers peak VRAM by **`782.4 MiB` (`7,404.7 → 6,622.3 MiB`)**, with **no statistically significant difference in Pass@4 observed** (**`33.33%` `[16/48]`** vs. `Full_History` `31.25%` `[15/48, p = 1.0000]`, `Sliding_Window_Recent` `29.17%` `[14/48, p = 0.6875]`, `Strip_Comments` `35.42%` `[17/48, p = 1.0000]`). **There is no wall-clock runtime speedup** (`7,679.62s` standalone vs. `6,997.13s` `Full_History`); efficiency gains are strictly scoped to GPU memory stability and prompt token count.

![Hardware WDDM/OOM Cliff and L > 3,200 Pareto Frontier](figures/fig4_hardware_probe_and_pareto.png)
*(a) RTX 4060 Ti 8 GiB WDDM prefill latency knee (`L = 3,200 → 4,200`) and evaluation OOM onset (`L = 6,246`); (b) P90 prompt length vs. Pass@4 Pareto frontier on the symmetric long-context cohort (`L > 3,200`, `N = 48`).*

---

## Overview

In Lean 4 neural theorem proving, long file prefixes and multi-turn compiler error histories rapidly inflate prompt length. On 8 GiB consumer GPUs, prompts beyond `~3,200` tokens spill across WDDM host memory and crash with CUDA Out-of-Memory (`OOM`) once inputs reach `L = 6,246` tokens (`max_new_tokens = 384, k = 4`). Simple text-level heuristics fail in formal verification:
- **Tail truncation (`Sliding_Window_Recent`)** discards early declarations and `Type`/`def` definitions required by downstream subgoals.
- **Regex-based `by sorry` stubbing (`Syntactic_G1G2_Fixed`)** breaks definitional reduction and induces **`50.87%` `sorry` contagion** on `L > 3,200` (`48.25%` overall on `N = 120`).

Grounded in Curry–Howard proof irrelevance in Lean 4, **`Graph_RePrompt`** protects all computational definitions (`Type`/`def`/`let`) and folds only compiler-verified `Prop` proof bodies satisfying four soundness conditions (`foldable(u) = is_prop(u) ∧ closed_body(u) ∧ ¬coupled_open_mvars(u) ∧ ¬leaks_fvars(u)`) into `sorry`-free reversible comment stubs (`by /- [VERIFIED_FOLDED:<uid>] -/`):

```text
Raw Lean 4 Prefix + Compiler Diagnostics
  │
  ├──( L <= 3,200 tok )──▶ Adaptive Passthrough (unmodified; preserves short-proof natural-language hints)
  │
  └──( L >  3,200 tok )──▶ [1] Persistent Lean v4.15.0 InfoTree Extraction & Soundness Guards
                                ▼
                           [2] 3-Tier Adaptive Graph RePrompting
                                ├─ Tier 0: Fold verified Prop bodies -> `by /- [VERIFIED_FOLDED:<uid>] -/`
                                │          + Tail Anchoring (trailing 250 tokens kept unfolded; min_body = 45)
                                └─ Tier 1: Compact non-ancestor hypothesis signatures by dependency score
                                           (4-step cascade: compact -> relax min_body -> strip comments -> hard cap)
                                ▼
                           [3] Deterministic Splice & Lean v4.15.0 Kernel Verification (503/503, 0 sorryAx)
```

---

## Main Results

Because `Graph_RePrompt` and `Sliding_Window_Recent` pass `L <= 3,200` inputs through unchanged while `Strip_Comments` and `Syntactic_G1G2_Fixed` transform every input unconditionally, the **symmetric active-trigger long-context cohort (`L > 3,200`, `N = 48`)** is our primary head-to-head comparison. All numbers are computed directly from [`results/eval_n120/eval_n120_summary.json`](results/eval_n120/eval_n120_summary.json) (`Goedel-Prover-V2-8B` 4-bit NF4, RTX 4060 Ti 8 GiB, `max_turns = 2`, `k = 4`, `503/503` passing proofs re-verified by `Lean v4.15.0`).

| Method (`L > 3,200`, `N = 48`) | Pass@1 (Count) | Pass@4 (Count) | CUDA OOM (Count / %) | Mean / P90 Tokens | Max VRAM (MiB) | McNemar $p$ vs. Ours (Pass@4) |
|---|---:|---:|---:|---:|---:|---:|
| **`Graph_RePrompt (Ours)`** | **22.92% (11/48)** | 33.33% (16/48) | **0 (0.00%)** | 2,696.3 / **3,193** | **6,622.3** | Ref. |
| `Strip_Comments` | 22.92% (11/48) | **35.42% (17/48)** | 4 (8.33%) | 5,008.3 / 6,510 | 7,391.4 | `1.0000` (OOM `p = 0.1250`) |
| `Full_History` | 22.92% (11/48) | 31.25% (15/48) | 9 (18.75%) | 6,054.7 / 7,118 | 7,404.7 | `1.0000` (**OOM `p = 0.0039`**) |
| `Sliding_Window_Recent` | 16.67% (8/48) | 29.17% (14/48) | **0 (0.00%)** | **2,637.6** / 3,198 | 6,622.5 | `0.6875` |
| `Syntactic_G1G2_Fixed` | 16.67% (8/48) | 22.92% (11/48) | 1 (2.08%) | 3,589.9 / 4,674 | 7,257.6 | `0.1250` (`sorry` 50.87%) |

- **Primary Contributions**: Reduces CUDA OOM crashes from `9 → 0` vs. `Full_History` (two-sided exact McNemar $p = 0.0039$), halves prompt length (`6,054.7 → 2,696.3` mean tokens; `7,118 → 3,193` P90), and lowers peak VRAM by `782.4 MiB` (`7,404.7 → 6,622.3 MiB`) with no statistically significant difference in Pass@4 observed against `Full_History` ($p = 1.0000$), `Sliding_Window_Recent` ($p = 0.6875$), and `Strip_Comments` ($p = 1.0000$). The final Tier 1 safeguard (`_hard_cap_tail`) triggered `15` times across Turn 1 (`6`) and Turn 2 (`9`) on `9/48` long-context problems, where earlier prefix text can be truncated.

<details>
<summary>Auxiliary Results (N = 120 Overall, N = 72 Short-Context Asymmetry, Dev Pilot N = 20, and Additional Figures)</summary>

1. **Full Evaluation Slice (`N = 120`: NuminaMath-LEAN 100 + ProofNet 20)**:
   - `Graph_RePrompt`: Pass@1 `22.50% (27/120)`, Pass@4 `38.33% (46/120)`, `0` OOM (`0.00%`), mean `2,147.6` / P90 `3,175` / max `3,198` tokens, max VRAM `6,622.3 MiB`.
   - `Full_History`: Pass@4 `37.50% (45/120)` (vs. Ours $p = 1.0000$; 95% bootstrap CI `[-3.33, +5.00]%p`), `9` OOM (`7.50%`), pooled 196-row mean `3,560.9` vs. `2,147.6` (`-1,413.3` tok; max `26,863`), per-item paired mean diff `-1,285.7` tok (Turn 1 only: `-1,257.4` tok; both Wilcoxon $p < 0.0001$), max VRAM `7,404.7 MiB`.
   - `Sliding_Window_Recent`: Pass@4 `37.50% (45/120)` (vs. Ours $p = 1.0000$), `0` OOM (`0.00%`), mean `2,140.6` / max `3,200` tokens.
   - `Strip_Comments`: Pass@4 `32.50% (39/120)` (vs. Ours $p = 0.1185$), `4` OOM (`3.33%`), mean `2,884.8` / max `22,195` tokens.
   - `Syntactic_G1G2_Fixed`: Pass@4 `25.00% (30/120)` (vs. Ours $p = 0.0004$), `1` OOM (`0.83%`), `sorry` contagion `48.25%`.
2. **Short-Context Asymmetric Cohort (`L <= 3,200`, `N = 72`)**:
   - `Graph_RePrompt` and `Full_History` pass inputs unchanged (`41.67%`, `30/72`), whereas unconditional `Strip_Comments` drops to `30.56% (22/72)` (McNemar $p = 0.0215$), showing the necessity of adaptive passthrough to preserve natural-language proof hints.
3. **Held-in Dev Pilot Ablation (`N = 20`, `max_turns = 3`, `k = 4`, [`results/pilot_dev_n20/pilot_summary.json`](results/pilot_dev_n20/pilot_summary.json))**:
   - `Folded_S1_Sorry` (`by sorry` stub): Pass@1 `5.0%`, Pass@4 `30.0%`, `sorry` contagion `43.23%`, stub refill `47.40%`.
   - `Folded_S0_NoSorry` (`sorry`-free comment stub): Pass@1 `10.0%`, Pass@4 `30.0%`, `sorry` contagion `0.00%`, stub refill `39.13%`.
   - `Folded_Anchored` (`+ Tail Anchoring`, `250` tokens): Pass@1 `25.0%`, Pass@4 `35.0%`, `sorry` contagion `0.00%`, stub refill `3.98%`.
4. **Additional Figures**:
   - [`figures/fig1_5way_pass_and_oom_stratified.png`](figures/fig1_5way_pass_and_oom_stratified.png) — Overall `N = 120` 5-Way solve rates, length-stratified Pass@4, and OOM rates.
   - [`figures/fig2_multiturn_repair_curves.png`](figures/fig2_multiturn_repair_curves.png) — Multi-turn (`Turn 1 → 2`) Greedy/Best-of-4 curves and stage/un-compaction telemetry (`107 / 79 / 35 / 15 / 23 / 0`).
   - [`figures/fig3_prompt_tokens_vram_taxonomy.png`](figures/fig3_prompt_tokens_vram_taxonomy.png) — Prompt token distribution, peak VRAM vs. 8,188 MiB limit, and Greedy outcome taxonomy.

</details>

### Scope & Limitations
- **No Wall-Clock Speedup**: Reconstructed standalone GPU time for `Graph_RePrompt` (`107` reused `passthrough_full` rows adding `4,293.45s` to logged `3,386.17s`) is **`7,679.62s` vs. `6,997.13s`** (`Full_History`, which exited early on 9 OOM items; non-OOM per-row latency on `L > 3,200` is `36.73s` vs. `35.65s`). Efficiency claims apply strictly to VRAM stability and prompt length.
- **Single Quantized Model & Low Statistical Power**: Evaluated solely on 4-bit NF4 `Goedel-Prover-V2-8B` across `N = 120` problems (`N = 48` symmetric long-context), which lacks statistical power to distinguish 1–2 item Pass@4 differences against `Sliding_Window_Recent` or `Strip_Comments` (`p >= 0.6875`). Larger long-context sets and additional models/GPUs are needed for replication.
- **Single-GPU Coarse Threshold Calibration**: The `3,200`-token threshold is calibrated from a single coarse 6-point probe (`1,500–8,000` tokens) on one 8 GiB NVIDIA RTX 4060 Ti and must be re-measured on other hardware/quantization setups.
- **Unablated Components & Unverified Multi-Turn Gains**: Individual contributions of the Tier 1 4-step cascade, node importance scoring (`Score(u)`), and error-driven un-compaction (`0/9` Turn 2 rescues) were not separately ablated in the main evaluation, and Turn 2 Greedy recovery was `0/391` across all 5 arms, leaving multi-turn repair benefits unconfirmed.
- **Temporal Contamination Risk**: `Goedel-Prover-V2-8B` (released Aug 2025) post-dates `NuminaMath-LEAN` (Apr 2025) and `ProofNet` (2023), so absolute Pass@k scores should not be read as contamination-free generalization.

---

## Installation

```bash
git clone https://github.com/SOOHAENGLEE/lean4-graph-reprompt.git
cd lean4-graph-reprompt
pip install -r requirements.txt
```

Optional (required only for live Lean v4.15.0 `InfoTree` extraction and proof re-compilation):
```bash
cd lean_mathlib_env
lake exe cache get
lake build InfoTreeDAGWorker
```

---

## Reproducing Experiments

*(Note: Existing `*_v32_*` script names and `results/`/`docs/` paths are preserved unchanged for 1:1 traceability with Appendix A of the thesis.)*

```bash
# 1. Deterministic SHA-256 Dev (60) / Test (200) split & N=120 slice preparation
PYTHONPATH=src python scripts/prepare_v32_test_suite.py

# 2. Full 5-Way evaluation on RTX 4060 Ti 8 GiB + Lean v4.15.0 (Goedel-Prover-V2-8B 4-bit NF4)
PYTHONPATH=src python scripts/run_v32_full_5way_eval.py

# 3. Rebuild publication figures (figures/fig1–4) & LaTeX tables (tables/table1–2)
PYTHONPATH=src python scripts/plot_v32_thesis_artifacts.py
```

---

## Verification & Integrity

1. **Instant Integrity & Table Parity Audit (`< 1s`, No GPU or Mathlib Required)**:
   ```bash
   PYTHONPATH=src python scripts/verify_v32_integrity.py --no-lean --require-tables --log-out /tmp/v32_audit.log
   ```
   Verifies `24,105` assertions across Dev/Test SHA-256 disjointness, JSONL schema completeness, `<= 3,200` budget caps, `passthrough_full` bit-identity, statistical re-aggregation, and LaTeX table parity.
2. **Full Lean v4.15.0 Kernel Re-Verification (`503/503`) & Unit Tests (`27/27`)**:
   ```bash
   PYTHONPATH=src python scripts/verify_v32_integrity.py --reverify-passing --require-tables --log-out /tmp/v32_full_lean_audit.log
   PYTHONPATH=src pytest -q tests/
   ```

<details>
<summary>Thesis Table & Figure to Raw Log Mapping (Appendix A Reference)</summary>

| Thesis Item | Raw Data / Log Path | Verification Reference |
|---|---|---|
| Table 1, Fig. 4(a) (VRAM Probe) | `results/eval_n120/goedel8b_vram_probe.json`, `results/eval_n120/turn1_gen.jsonl` | RTX 4060 Ti 8 GiB (`L=1500..8000`, OOM at `L=6246`) |
| Table 2 (Dev Pilot `N=20`) | `results/pilot_dev_n20/pilot_summary.json`, `results/pilot_dev_n20/pilot_dev_20_v2.json` | SHA-256 disjoint from Test (`split_manifest.json`) |
| Table 3, Fig. 4(b) (`L>3,200`, `N=48`) | `results/eval_n120/eval_n120_summary.json`, `eval_n120_slice.json`, `eval_n120_per_item.json`, `turn{1,2}_gen.jsonl` | `verify_v32_integrity.py` (`24,608` checks PASS) |
| Table 4, Fig. 1–3 (`N=120`, `N=72`, Errors) | `results/eval_n120/eval_n120_summary.json`, `turn{1,2}_ver.jsonl`, `docs/integrity_audit.log` | `503/503` Lean v4.15.0 kernel re-verified (`0 sorryAx`) |

</details>

- **Reproducibility & Audit Docs**: [Reproducibility Protocol](docs/REPRODUCIBILITY_AND_VERIFICATION.md) · [Fairness & Ethics Audit](docs/FAIRNESS_AND_ETHICS_AUDIT.md) · [Citations Audit (`26/26`)](docs/CITATIONS_AUDIT.md) · [BibTeX](docs/verified_references.bib) · [Kernel Re-Verification Log](docs/integrity_audit.log) · *(Preliminary pre-scope KV-cache diagnostics outside thesis main scope: `results/preliminary_kv_audit/`)*

---

## Citation

```bibtex
@thesis{lee2027graphreprompt,
  author  = {Soohaeng Lee},
  title   = {Compiler-Verified Adaptive Proof-DAG Context Re-Prompting for Memory-Bounded Lean 4 Neural Theorem Proving},
  school  = {The Catholic University of Korea},
  year    = {2027},
  type    = {B.S. Thesis},
  url     = {https://github.com/SOOHAENGLEE/lean4-graph-reprompt}
}
```
