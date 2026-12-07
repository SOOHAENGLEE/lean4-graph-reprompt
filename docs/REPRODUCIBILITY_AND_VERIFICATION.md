# Reproducibility, Independent Verification, and Scope Specification (`v32`)

- **Benchmark Run**: `results/eval_n120/` (`N=120`, 5-Way, 2 Turns, `k=4`, `Goedel-Prover-V2-8B` NF4 4-bit, `Lean v4.15.0` + `Mathlib v4.15.0`, NVIDIA GeForce RTX 4060 Ti 8 GiB)
- **Audit Documents**: [`docs/FAIRNESS_AND_ETHICS_AUDIT.md`](FAIRNESS_AND_ETHICS_AUDIT.md), [`docs/integrity_audit.log`](integrity_audit.log), [`docs/CITATIONS_AUDIT.md`](CITATIONS_AUDIT.md), [`docs/verified_references.bib`](verified_references.bib)

---

## 1. Single-Source Audit & Legacy Prototype Retraction (Erratum)

### 1.1 Retraction of Legacy Synthetic Prototype Metrics
Early internal prototype drafts in the development archive contained inconsistent metrics (`91.27%`, `91.67%`, `92.25%`, `72.57%`, `72.67%`, identical standard deviations across four backbones, and `N=3,000` / pseudo 5-Fold numbers). Source-code tracing confirmed that those values originated from synthetic heuristic proxies (`s_pass1`) and analytical extrapolation formulas rather than end-to-end Lean 4 execution. All legacy prototype figures are **formally retracted** and excluded from this repository.

| Retracted Metric | Legacy Source (Excluded) | Root Cause | Disposition |
|---|---|---|---|
| `91.27% ± 1.16%`, `72.57% ± 0.60%` | `outputs/02_main_benchmark/sota_8datasets_4models_summary.json` | Synthetic `s_pass1` heuristic + deterministic hash threshold | **Retracted** |
| `92.25% ± 4.45%` | `outputs/03_diagnostics_and_pareto/five_fold_and_module_rivals_report.json` | Same synthetic `s_pass1` formula | **Retracted** |
| Identical std across 4 backbones | `sota_8datasets_4models_summary.json` | Analytical extrapolation copying `base_s` from a single 1.5B run | **Retracted** |
| `91.67%`, `72.67%`, `N=3,000` | Early draft slides | Mixed early pilot counts | **Retracted** |

### 1.2 Single-Source Empirical Results (`eval_n120`) & Kernel Re-Verification
Every number in `tables/table1~2`, `figures/fig1~4`, and the documentation is computed automatically from the single raw JSONL source (`results/eval_n120/turn1~2_{gen,ver}.jsonl`, `eval_n120_summary.json`).
- **Audit Command**: `PYTHONPATH=src python scripts/verify_v32_integrity.py --reverify-passing --require-tables`
- **Result**: **`ALL_ASSERTIONS_PASSED: total_checks=24608, elapsed_sec=1623.41`** — **`503 / 503`** passing candidate proofs independently re-compiled in Lean v4.15.0 + Mathlib v4.15.0 (`0` `sorryAx` axioms, `max_rss=6386.8 MB`, `116` LaTeX table parity assertions PASS; full log: [`docs/integrity_audit.log`](integrity_audit.log)).

#### Table A — Overall Held-Out Slice (`N=120`: NuminaMath-LEAN 100 + ProofNet 20, 2 Turns, `k=4`)
*(Fairness note: For `L <= 3,200` (`n=72`), `Graph_RePrompt` and `Sliding_Window_Recent` enable Adaptive Passthrough, whereas `Syntactic_G1G2_Fixed` (`by sorry` stubs) and `Strip_Comments` transform unconditionally. See Table B for the symmetric active-trigger regime `L > 3,200`.)*

| Arm | Overall P@1 (%) | Overall P@4 (%) | Numina P@4 (%) | ProofNet P@4 (%) | OOM (`n` / %) | Mean / P90 Tok | Max VRAM (MiB) | Standalone GPU (s) | Sorry / Refill (%) | McNemar $p$ (P@4 vs Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_History` | **22.50** | 37.50 | 41.00 | 20.00 | 9 / 7.50 | 3,560.9 / 6,205 | 7,404.7 | 6,997.13 | 0.51 / 0.00 | $1.0000$ |
| `Sliding_Window_Recent` | 20.00 | 37.50 | 41.00 | 20.00 | **0 / 0.00** | 2,140.6 / 3,196 | 6,622.5 | 7,679.13 | 1.02 / 0.89 | $1.0000$ |
| `Syntactic_G1G2_Fixed` | 13.33 | 25.00 | 26.00 | 20.00 | 1 / 0.83 | 2,182.0 / 4,027 | 7,257.6 | 6,414.09 | 48.25 / 48.13 | $0.0004$ |
| `Strip_Comments` | 20.83 | 32.50 | 35.00 | 20.00 | 4 / 3.33 | 2,884.8 / 4,762 | 7,391.4 | 7,296.89 | 0.87 / 0.00 | $0.1185$ |
| **`Graph_RePrompt (Ours)`** | **22.50** | **38.33** | **42.00** | 20.00 | **0 / 0.00** | 2,147.6 / **3,175** | **6,622.3** | 7,679.62 | 1.15 / 4.59 | Ref. |

#### Table B — Symmetric Active-Trigger Cohort (`L > 3,200`, `n=48`)
| Arm (`L > 3,200`, `n=48`) | P@1 (% / `n`) | **P@4 (% / `n`)** | **CUDA OOM (`n` / %)** | Mean / P90 Tok | Max VRAM (MiB) | Non-OOM Row GPU (s) | `FH` OOM 9 P@4 | `FH` Non-OOM 39 P@4 | McNemar $p$ (P@4 vs Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Strip_Comments`** | 22.92 (11) | **35.42 (17)** | 4 (8.33%) | 5,008.3 / 6,510 | 7,391.4 | 34.91 | 3/9 (33.33%) | 14/39 (35.90%) | $1.0000$ |
| **`Graph_RePrompt (Ours)`** | **22.92 (11)** | **33.33 (16)** | **0 (0.00%)** | 2,696.3 / **3,193** | **6,622.3** | 36.73 | 2/9 (22.22%) | 14/39 (35.90%) | Ref. |
| `Full_History` | 22.92 (11) | 31.25 (15) | 9 (18.75%) | 6,054.7 / 7,118 | 7,404.7 | 35.65 | 0/9 (0.00%) | **15/39 (38.46%)** | $1.0000$ |
| `Sliding_Window_Recent` | 16.67 (8) | 29.17 (14) | **0 (0.00%)** | 2,637.6 / 3,198 | 6,622.5 | 36.34 | 3/9 (33.33%) | 11/39 (28.21%) | $0.6875$ |
| `Syntactic_G1G2_Fixed` | 16.67 (8) | 22.92 (11) | 1 (2.08%) | 3,589.9 / 4,674 | 7,257.6 | 26.89 | 1/9 (11.11%) | 10/39 (25.64%) | $0.1250$ |

- **GPU Timing Correction**: Because `passthrough_full` reuses identical `Full_History` generations (`gpu_ms = 0.0` across 107 rows = `4,293.45s`), dividing raw logged totals (`6,997.13s / 3,386.17s`) would falsely suggest a "2.07× speedup". Standalone reconstructed GPU time (`7,679.62s` vs `6,997.13s`) and non-OOM per-row latency (`36.73s` vs `35.65s`) confirm no wall-clock speedup claim is warranted. The verified system gains are **complete CUDA OOM elimination (`9 -> 0`, exact McNemar $p = 0.0039$)** and **Turn-1 prompt token reduction (`-1,257.36` mean tokens, Wilcoxon $p < 10^{-4}$)**.

---

## 2. Reproducibility Environment & SHA-256 Artifact Manifest

- **Hardware**: NVIDIA GeForce RTX 4060 Ti (8,188 MiB VRAM, Driver 621.24, WSL2 Linux)
- **Software**: Python 3.14.4, PyTorch 2.15.0+cu132, Transformers 5.22.2, bitsandbytes 0.50.2, SciPy 1.18.1, NumPy 2.5.4, **Lean v4.15.0 + Mathlib v4.15.0** (`lean_mathlib_env/lean-toolchain`: `leanprover/lean4:v4.15.0`)
- **Offline `<1s` Audit Command (No GPU / No Mathlib Required)**:
  ```bash
  PYTHONPATH=src python scripts/verify_v32_integrity.py --no-lean --require-tables --log-out /tmp/v32_audit.log
  ```
- **Raw Artifact SHA-256 Checksums**:

| File Path | SHA-256 |
|---|---|
| `results/eval_n120/turn1_gen.jsonl` | `3ed7d08c725c5fd4b8a4a9870f96b1ace72cd007d56d39dc01c10a18a291d6e3` |
| `results/eval_n120/turn1_ver.jsonl` | `73f84d3a17d7feb189352df00ff60c05e024ea4ae48235f0995348e159edbbe0` |
| `results/eval_n120/turn2_gen.jsonl` | `93f8d366ef31cabf40d1d470a1cc9a0ec30f18bc6a4ee37df9eeee053c098c30` |
| `results/eval_n120/turn2_ver.jsonl` | `734ea46a5f7f09e6970d08540450b908fe08563401e2124edfd739574d458a47` |
| `results/eval_n120/eval_n120_summary.json` | `190cb2a92617e6794a752403ac7ed57858ee8a9ce34f258dcb00c0e023d0451b` |
| `results/eval_n120/eval_n120_per_item.json` | `48afebb25d40d9cf0525ae7d38e4c7eda6f66aec4d6ba1cc05150db74c881ccc` |
| `results/eval_n120/eval_n120_slice.json` | `2e78b3ab4e9dedeab39d8c58ffee07817e619d782b1e6329586ed4274ab6b219` |
| `results/eval_n120/goedel8b_vram_probe.json` | `f49cbcc175e54ce1ea0d5fb48fd0503f707e34180f04e864e5c26bc3b52b9cd8` |
| `results/eval_n120/run_eval_n120.log` | `a3975f06af49a6c6cf4b148f34c79289688bbfda75ba8454cbc2bc343c4c3b48` |
| `results/pilot_dev_n20/pilot_summary.json` | `b6b3e8839ebeb6bcecee8387ba8a8892f4d2bdb15e788f1f7065343e044d9b37` |
| `results/preliminary_kv_audit/summary_goedel_v2_8b_N100.json` | `6868cbd1c4e73e04a8f99cc335dc2b3376644e816cb610a4d8c2fb531c7a0f99` |
| `results/preliminary_kv_audit/summary_deepseek_v1.5_rl_N50.json` | `e6d0ecf1c79301004b3b6d803ac7372f7980118c0524db61ed41f66cb0e6bf8e` |

---

## 3. Experimental Protocol, Kernel Verification & Split Hygiene

1. **Exact Measurement Units (`Pass@1` & `Pass@4`, 100% Kernel-Verified)**:
   - Every v32 headline score is computed from actual autoregressive generation followed by **Lean v4.15.0 + Mathlib v4.15.0 kernel compilation** (zero token-prediction proxies).
   - `Pass@1`: Cumulative Turns 1..2 greedy (`s_idx=0`, `do_sample=False`) pass rate.
   - `Pass@4`: Cumulative Turns 1..2 Best-of-4 pass rate (1 greedy + 3 nucleus samples at `T=0.6, top_p=0.95`).
   - **Soundness Splice Gate**: Generated continuations are spliced back into the original unfolded `partial_prefix` before invoking `InfoTreeDAGWorker`, strictly rejecting any `sorry`, `admit`, stub-marker refill, or `sorryAx` axiom.
2. **Replacement of Legacy `240`-Item & `5-Fold` Artifacts**:
   - The legacy `240`-item run used synthetic `Init`-only templates (`12 × 20`) and pseudo `5-Fold` (`global_idx % 5` buckets). Both are replaced by real Mathlib long-proofs (`NuminaMath-LEAN` `N=100` [1.5k–2.5k: 30, 2.5k–4.0k: 30, >4.0k: 40] + `ProofNet` `N=20`) evaluated with Paired Bootstrap 95% CI (`1,000` resamples, `n_boot=1000`), exact McNemar tests, and Wilcoxon signed-rank tests.
3. **SHA-256 Dev/Test Isolation & Hardware-Probed `trigger = 3,200`**:
   - `sha256(uuid) % 100 < 20` isolates Dev (`n=60`) from Held-Out Test (`n=200`, `0` overlap; verified in `tests/`, **27/27 PASS**).
   - Dev pilot (`results/pilot_dev_n20/pilot_summary.json`, `N=20`, 3 turns) compared `by sorry` stubs (`Folded_S1_Sorry`, `43.23%` sorry contagion, `5.0%` Pass@1) against comment stubs with tail anchoring (`Folded_Anchored`, `25.0%` Pass@1, `35.0%` Pass@4) strictly on Dev items.
   - The folding threshold `trigger = 3,200` tokens was fixed from the **independent hardware probe (`results/eval_n120/goedel8b_vram_probe.json`, `max_new_tokens=64`, `Fig. 4a`)**—where prefill latency is flat up to `L = 3,200` (`1,103 -> 1,498 ms`, `28.1 tok/s`), doubles at `L = 4,200` (`3,094 ms` WDDM spill knee), and hits CUDA OOM at `L = 8,000` (while in the full `max_new_tokens=384, k=4` evaluation, `Full_History` hits CUDA OOM starting at `L = 6,246`)—with zero tuning on Test items.
4. **Disclosed Limitations**:
   - Temporal contamination risk (`Goedel-Prover-V2-8B` Aug 2025 vs `NuminaMath-LEAN` Apr 2025 / `ProofNet` 2023), single 8B NF4 model and single GPU, Tail-Cut continuation setup on NuminaMath-LEAN (retaining median `96.45%` prefix and cutting median `126.0` tokens / `3.63%` / `9` lines; `split_manifest.json`'s `median_rho_tokens_test = 0.496` measures the Tier-0 folding compression ratio `final_toks / raw_toks`, not the Tail-Cut cut fraction), `tail_hard_capped` 15 rows, and Idea-D un-compaction telemetry (23 total verification triggers: 9 in Turn 1 -> Turn 2 with `0/9` rescued; 14 post-Turn-2 triggers) are documented in [`docs/FAIRNESS_AND_ETHICS_AUDIT.md`](FAIRNESS_AND_ETHICS_AUDIT.md).

---

## 4. Research Scope Alignment (Text-Level Graph RePrompting vs. Preliminary KV-Cache Audit)

- **Core Contribution**: Using five Lean v4.15.0 `InfoTree` soundness guards (`C1` closed node, `C2` `Meta.isProp`, `C3` zero open-MVar coupling, `C4` explicit type, `C5` lexical containment), **3-Tier Adaptive Graph RePrompting (`SoundPropDAGFolder`, `AdaptiveGraphContextManager`)** preserves 100% of computational `Type`/`def`/`let` signatures while reversibly folding verified `Prop` proof bodies (Tier 0) and dependency-scored unused hypothesis signatures (Tier 1).
- **Role of the Preliminary KV-Cache Audit (Pivot Evidence)**: Prior KV-cache eviction work was audited under a **Zero-Asymmetry 9-Way Fair Truth Test** (`results/preliminary_kv_audit/TRUTH_TEST_REPORT.md`, 4 cohorts × 2 budgets = 700 pairs / 6,300 GPU forwards across `Goedel-Prover-V2-8B` and temporally uncontaminated `DeepSeek-Prover-V1.5-RL`), removing group-size (`G=64` vs `G=∞`), tokenization, and `cuda.synchronize()` confounds. Proof-DAG KV prioritization yielded `0/8` significant wins (`p < 0.05`) over uniform KV baselines, and at `B=25%` `Uniform_KIVI_INT4_g64` significantly outperformed DAG-weighted variants in KL (`p = 1.98e-6`). We retain this negative finding transparently as preliminary diagnostic motivation for pivoting to text-level InfoTree graph reprompting under real 8 GiB OOM regimes.

---

## 5. Primary-Source Citation Policy

- All legacy draft citation errors (`sharma2026thinkv` -> `ramachandran2026thinkv` ICLR 2026 Oral; `cai2025pyramidkv` -> `arXiv:2406.02069`) have been corrected.
- All **26/26** bibliographic entries covering formal theorem proving, Lean 4 graph/server infrastructure, context folding & prompt compression, contamination evaluation, and Chapter 3 KV-cache pivot evidence are verified directly against arXiv API, OpenReview, ACL Anthology, PMLR, Springer LNCS, and Crossref/Psychometrika primary records in [`docs/CITATIONS_AUDIT.md`](CITATIONS_AUDIT.md) and [`docs/verified_references.bib`](verified_references.bib).
