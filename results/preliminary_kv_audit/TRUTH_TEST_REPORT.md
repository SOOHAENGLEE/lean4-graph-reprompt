# Zero-Asymmetry 9-Way Fair Truth Test — Unvarnished Scientific Verdict

> **VERDICT: `HARD PIVOT` — Do NOT submit the current U-DynaDAG KV-compression paper as-is.**
>
> Under 100% symmetric `G=64` quantization (`4.50b / 2.50b` + exact `ceil(b/64)` header overhead), zero-leakage ablations, joined single-pass tokenization, and live RTX 4060 Ti execution across **4 cohorts × 2 budgets (`700` paired 9-way evaluations = `6,300` GPU forwards on `Goedel-Prover-V2-8B` and `DeepSeek-Prover-V1.5-RL`)**, the core claimed scientific contribution — **Curry-Howard Proof-DAG guidance (`Eq. 1` + `Eq. 2`)** — achieves **0 / 8 statistically significant improvements ($p < 0.05$)** on Top-1, Top-5, Line EM, KL, or JSD over its own zero-DAG ablation (`No_DAG_3Tier_g64`). Furthermore, at **`B = 25%`**, a simple DAG-free `Uniform_KIVI_INT4_g64` baseline **statistically significantly beats** `U_DynaDAG_3Tier_Full_g64` in KL divergence on all 3 `Goedel-Prover-V2-8B` cohorts (**3.15× lower KL on NuminaMath-LEAN, Wilcoxon $p = 1.98 \times 10^{-6}$; 1.65× lower KL on Lean-Workbook, $p = 0.0045$**).

---

## 1. Executive Scorecard Across All 8 Fair Truth-Test Cells

*(Notes: `*` = Contamination-Flagged Goedel-Prover in-family training split; `†` = 100% Temporally Uncontaminated Held-Out Evaluation where Aug 2024 `DeepSeek-Prover-V1.5-RL` strictly predates Apr 2025 `AI-MO/NuminaMath-LEAN`. Negative ΔKL means the first method is closer to `FullKV`.)*

| Cohort & Model | Budget | N | Q3a Pure Eq.1 DAG ΔTop-1 (p) | Q3a ΔKL (p) | Q3b Full DAG ΔTop-1 (p) | Q3b ΔKL (p) | Q1 vs KIVI-INT4 ΔKL (p) | Q2 vs KIVI-3Tier ΔKL (p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A: LeanWorkbook `h>=2` (Goedel-8B)* | 15% | 100 | -0.082% (0.1088) | +0.00015 (0.8239) | -0.121% (0.1088) | +0.00015 (0.8020) | -0.01288 (0.2103) | -0.01029 (0.7478) |
| A: LeanWorkbook `h>=2` (Goedel-8B)* | 25% | 100 | +0.000% (1.0000) | +0.00000 (0.1735) | -0.083% (0.4142) | +0.00001 (0.0738) | +0.00041 (0.0045) | +0.00008 (0.4819) |
| B: LeanWorkbook `h>=0` (Goedel-8B)* | 15% | 100 | +0.000% (1.0000) | +0.00001 (0.6547) | +0.000% (1.0000) | -0.00002 (0.1797) | -0.00054 (0.0092) | -0.01297 (0.2245) |
| B: LeanWorkbook `h>=0` (Goedel-8B)* | 25% | 100 | +0.000% (1.0000) | +0.00000 (0.6547) | +0.000% (1.0000) | -0.00000 (0.1797) | +0.00001 (0.0088) | -0.00010 (0.6817) |
| C1: NuminaMath `h>=2` (Goedel-8B) | 15% | 100 | +0.233% (0.5135) | +0.00085 (0.7284) | +0.122% (0.6981) | +0.00103 (0.3645) | -0.02218 (0.3396) | -0.01164 (0.9694) |
| C1: NuminaMath `h>=2` (Goedel-8B) | 25% | 100 | +0.235% (0.2930) | -0.00009 (0.9469) | +0.343% (0.1849) | +0.00002 (0.6111) | +0.00475 (1.98e-06) | +0.00373 (0.0011) |
| C2: NuminaMath `h>=2` (DeepSeek-V1.5†) | 15% | 50 | -0.408% (0.2710) | -0.00120 (0.6580) | -0.142% (0.6858) | -0.00179 (0.7043) | +0.00077 (0.2223) | +0.00907 (0.0283) |
| C2: NuminaMath `h>=2` (DeepSeek-V1.5†) | 25% | 50 | +0.263% (0.4652) | -0.00035 (0.6339) | +0.445% (0.1088) | -0.00084 (0.2468) | -0.00225 (0.3771) | -0.00075 (0.7240) |

### Plain-English Scientific Decomposition of Where Earlier v30 Gains Actually Came From
1. **~95%+ of the gain over FP16 eviction (`SnapKV_Official`, `PyramidKV_Official`) came purely from `G=64` 4-bit/2-bit KV quantization**, NOT from Proof-DAG structure. On `NuminaMath-LEAN` (`B=15%`, `Goedel-V2-8B`), `SnapKV_Official` gets `KL = 0.40541`, whereas DAG-free `Uniform_KIVI_INT4_g64` drops KL by **6.8×** to `0.05989` (and at `B=25%`, by **76×** from `0.16841` down to `0.00221`).
2. **The previous v30 win over `Uniform_KIVI_INT4` was largely an asymmetric-quantization artifact (`group_size=64` for U-DynaDAG vs. whole-sequence `group_size=∞` for `Uniform_KIVI_INT4`) plus non-DAG scaffolding (`W_O` energy, theorem-root anchor, statement chunking, recency, `mass_comp_alpha=0.35`, and 3-tier INT4/INT2).** Once `Uniform_KIVI_INT4_g64` uses the exact same `group_size=64` grouped quantization:
   - At **`B = 25%`**, `Uniform_KIVI_INT4_g64` already retains ~77% of tokens cleanly in INT4 without destructive INT2 quantization noise or `mass_comp` sink drift — beating `U_DynaDAG_3Tier_Full_g64` in KL on **all 3 `Goedel-V2-8B` cohorts** ($p = 0.0045, 0.0088, 1.98 \times 10^{-6}$).
   - At **`B = 15%`**, `No_DAG_3Tier_g64` (zero DAG!) already captures **100% of the mean-KL gain** over `Uniform_KIVI_INT4_g64` (`0.00865` vs `0.02167` on Cohort A; `0.03668` vs `0.05989` on Cohort C1). Adding the Proof-DAG (`U_DynaDAG_Eq1_Only` / `U_DynaDAG_Full`) slightly *worsens* mean KL on Cohort A (`0.00865 → 0.00880`) and Cohort C1 (`0.03668 → 0.03771`) with zero significant Top-1 gain ($p = 0.11–0.70$).
3. **Pure Eq. 2 Inference-Time Steering (`FullKV_plus_Eq2_DAG_Bias` vs. `FullKV`, and `U_DynaDAG_Full` vs. `U_DynaDAG_Eq1_Only`) is empirically a no-op with measurable systems overhead.** Across all 8 cells, `FullKV_plus_Eq2_DAG_Bias` produces **0.00% Line EM change**, non-significant Top-1 drift (`-0.15%` to `+0.23%`, all $p \ge 0.18$), nonzero KL distortion (`0.00007–0.00098`), **+75 to +241 MB** extra peak VRAM (materializing 4D float SDPA masks), and **+7–10% slower teacher-forcing** (`+0.4–0.6 ms/tok`).

---

## 2. Experimental Protocol, Patch Integrity & Provenance

- **Branch**: `fix/fair-truth-test` (branched from sealed immutable tag `v31-verified-baseline` on `main`).
- **Hardware & Runtime**: `NVIDIA GeForce RTX 4060 Ti (8,188 MiB VRAM)`, `PyTorch 2.15.0+cu132`, `transformers 5.22.2`, `scipy 1.18.1`, `Lean 4.16.0`.
- **Quantization & Bit Accounting**: Exact worst-case `G=64` hardware accounting (`EFF_BITS_FP16 = 16.0`, `EFF_BITS_INT4 = 4.50`, `EFF_BITS_INT2 = 2.50`, plus exact `ceil(b/64)` partial-block K header overhead). Across all 700 samples and all 7 compressed methods, realized bit ratios were **strictly $\le 15.00\%$ at `B=15%` and $\le 25.00\%$ at `B=25%`** (zero overshoot!).
- **Mandatory Unit-Test Gate**: `PYTHONPATH=src .venv-gpu/bin/pytest tests/ -q` -> **13 / 13 passed** (`tests/test_fairness_patches.py`), verifying exact bit accounting, `group_size=64` symmetry, `0.0000` DAG leakage in `No_DAG_3Tier_g64` and `A0_AttnOnly`, `NVIDIA/kvpress` boundary-clean `SnapKV_Official` and `beta=20` `PyramidKV_Official`, float64 log-space JSD without `max(0.0, ...)` (and zero NaN on exact-zero probabilities), non-overflowing McNemar at `n=2000`, parser tabs/binders/typeless/nested scopes/inline-comment-after-`by`, Lean 4 comment-stripped verification (including char literals) + missing-axiom rejection + `NamedTemporaryFile` hygiene, fused-`wqkv` `NotImplementedError`, joined tokenization + `Qwen3` & `Llama` compressed `DynamicCache` zero future-token leakage, `0`-char UTF-8 multi-byte + SentencePiece `<0xHH>` + literal `\ufffd` offset drift, `DeepSeek-Prover-V1` `formal_proof` extraction, and per-step decode stop trimming.
- **Timing & Memory Hygiene**: Every method ran after `torch.cuda.empty_cache()` + `torch.cuda.reset_peak_memory_stats(device)` with `torch.cuda.synchronize()` bracketing teacher-forcing (`synced_tf_ms_per_tok`).

### Raw Artifact SHA-256 Checksums

| Artifact Path | SHA-256 Checksum |
|---|---|
| `outputs/fair_truth_test/checkpoints/cohortA_leanworkbook_minhaves2_goedel-v2-8b_B15.jsonl` | `5556ea397ba8268d53e7625ab9d33f17c47ae67ddf3a87df59ae3f47e4e918d2` |
| `outputs/fair_truth_test/checkpoints/cohortA_leanworkbook_minhaves2_goedel-v2-8b_B25.jsonl` | `68e2bc3c766488cced03ebcd19497e5537ca7cdc6bf6be95b95e2046939dae06` |
| `outputs/fair_truth_test/checkpoints/cohortB_leanworkbook_unfiltered_goedel-v2-8b_B15.jsonl` | `9ffc30384d8b2ea8bd4c9058737bc5dccd9b17c9af730af8bd43403b886ff5ee` |
| `outputs/fair_truth_test/checkpoints/cohortB_leanworkbook_unfiltered_goedel-v2-8b_B25.jsonl` | `d3dcc6d641dd1b499e1300ad2f4805945da93568a38e69bd3c2fd380888138eb` |
| `outputs/fair_truth_test/checkpoints/cohortC1_numinamath_goedel8b_goedel-v2-8b_B15.jsonl` | `b997231d3d6ada351e81423bfdf9c5b7fda5cc12c8832f24b7361c3dfc15f2ed` |
| `outputs/fair_truth_test/checkpoints/cohortC1_numinamath_goedel8b_goedel-v2-8b_B25.jsonl` | `5f1954e1add7d9decfac17531b822670b01ecae513ad44fa6534e21960ab4935` |
| `outputs/fair_truth_test/checkpoints/cohortC2_numinamath_deepseek15_deepseek-v1.5-rl_B15.jsonl` | `1f91e2559b042b6b4c443253e7c3b148e3b9fb59933917b1709e754e022cb0f3` |
| `outputs/fair_truth_test/checkpoints/cohortC2_numinamath_deepseek15_deepseek-v1.5-rl_B25.jsonl` | `7b558b0170c12cc786462b7e5b8a566a18d0d5ddaf77e17b294bb813ab972824` |
| `outputs/fair_truth_test/summary_goedel_v2_8b_N100.json` | `6868cbd1c4e73e04a8f99cc335dc2b3376644e816cb610a4d8c2fb531c7a0f99` |
| `outputs/fair_truth_test/summary_deepseek_v1.5_rl_N50.json` | `e6d0ecf1c79301004b3b6d803ac7372f7980118c0524db61ed41f66cb0e6bf8e` |

---

## 3. Full 9-Way Results & Paired Statistical Tests (All 4 Cohorts × 2 Budgets)

### 1. Cohort A (In-Family Train Split — Contamination-Flagged): `Goedel-LM/Lean-workbook-proofs`, `min_haves=2`, `Goedel-Prover-V2-8B` — **B = 15%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 576.3` tokens, mean target length `L_target = 16.8` tokens, mean `have` count = `3.75` (`zero_have_count = 0/100`), mean DAG fractions: `spine_ident = 0.62%`, `closed_body = 2.55%`, `dead_branch (unused in Eq.1/2) = 14.29%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortA_leanworkbook_minhaves2_goedel-v2-8b_B15.jsonl` (SHA-256: `5556ea397ba8268d...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 84.81 | 98.67 | 22.00 | 0.00000 | 0.00000 | 1.0000 | 6089.3 | 5.74 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 85.04 | 98.77 | 22.00 | 0.00007 | 0.00002 | 1.0011 | 6162.8 | 6.10 |
| `SnapKV_Official` | 14.91% (15.00%) | 82.74 | 98.09 | 17.00 | 0.18057 | 0.03110 | 1.0347 | 6021.4 | 5.48 |
| `PyramidKV_Official` | 14.91% (15.00%) | 79.74 | 97.01 | 14.00 | 0.34841 | 0.05034 | 1.3864 | 5976.1 | 5.91 |
| `Uniform_KIVI_INT4_g64` | 14.89% (14.99%) | 85.37 | 98.96 | 21.00 | 0.02167 | 0.00420 | 0.9776 | 6008.7 | 5.52 |
| `Uniform_KIVI_3Tier_g64` | 14.88% (15.00%) | 85.10 | 98.96 | 21.00 | 0.01909 | 0.00383 | 0.9764 | 6022.9 | 5.51 |
| `No_DAG_3Tier_g64` | 14.88% (15.00%) | 85.32 | 98.64 | 22.00 | 0.00865 | 0.00205 | 0.9886 | 6024.5 | 5.96 |
| `U_DynaDAG_Eq1_Only_g64` | 14.88% (15.00%) | 85.24 | 98.64 | 22.00 | 0.00880 | 0.00209 | 0.9904 | 6024.5 | 5.91 |
| `U_DynaDAG_3Tier_Full_g64` | 14.88% (15.00%) | 85.20 | 98.64 | 22.00 | 0.00880 | 0.00209 | 0.9905 | 6024.5 | 5.96 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | -0.166 [-0.657, +0.316] | 0.4625 | -0.01288 [-0.02651, -0.00310] | 0.2103 | -0.00212 | 0.2546 | +1.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.098 [-0.405, +0.698] | 0.9498 | -0.01029 [-0.02324, -0.00128] | 0.7478 | -0.00174 | 0.8339 | +1.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | -0.082 [-0.183, +0.000] | 0.1088 | +0.00015 [-0.00037, +0.00081] | 0.8239 | +0.00003 | 0.8688 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | -0.121 [-0.297, +0.000] | 0.1088 | +0.00015 [-0.00042, +0.00093] | 0.8020 | +0.00003 | 0.7476 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | +0.232 [+0.000, +0.665] | 0.1797 | +0.00007 [+0.00005, +0.00010] | **5.11e-11** | +0.00002 | 5.13e-10 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | -0.039 [-0.214, +0.097] | 0.6547 | -0.00000 [-0.00013, +0.00015] | 0.3735 | -0.00000 | 0.4908 | +0.00 |

### 2. Cohort A (In-Family Train Split — Contamination-Flagged): `Goedel-LM/Lean-workbook-proofs`, `min_haves=2`, `Goedel-Prover-V2-8B` — **B = 25%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 576.3` tokens, mean target length `L_target = 16.8` tokens, mean `have` count = `3.75` (`zero_have_count = 0/100`), mean DAG fractions: `spine_ident = 0.62%`, `closed_body = 2.55%`, `dead_branch (unused in Eq.1/2) = 14.29%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortA_leanworkbook_minhaves2_goedel-v2-8b_B25.jsonl` (SHA-256: `68e2bc3c766488cc...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 84.81 | 98.67 | 22.00 | 0.00000 | 0.00000 | 1.0000 | 6089.4 | 5.58 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 85.04 | 98.77 | 22.00 | 0.00007 | 0.00002 | 1.0011 | 6163.0 | 6.03 |
| `SnapKV_Official` | 24.93% (25.00%) | 84.56 | 98.84 | 21.00 | 0.08807 | 0.01665 | 0.9763 | 6037.8 | 5.45 |
| `PyramidKV_Official` | 24.93% (25.00%) | 81.97 | 98.02 | 16.00 | 0.18246 | 0.02695 | 1.1333 | 6012.1 | 5.87 |
| `Uniform_KIVI_INT4_g64` | 24.90% (25.00%) | 84.61 | 98.77 | 20.00 | 0.00063 | 0.00016 | 0.9991 | 6083.6 | 5.52 |
| `Uniform_KIVI_3Tier_g64` | 24.91% (25.00%) | 84.58 | 98.77 | 21.00 | 0.00096 | 0.00024 | 0.9929 | 6106.7 | 5.52 |
| `No_DAG_3Tier_g64` | 24.91% (25.00%) | 85.03 | 98.67 | 22.00 | 0.00103 | 0.00026 | 0.9958 | 6108.3 | 5.95 |
| `U_DynaDAG_Eq1_Only_g64` | 24.91% (25.00%) | 85.03 | 98.67 | 22.00 | 0.00103 | 0.00026 | 0.9957 | 6107.6 | 5.95 |
| `U_DynaDAG_3Tier_Full_g64` | 24.91% (25.00%) | 84.94 | 98.67 | 21.00 | 0.00104 | 0.00026 | 0.9957 | 6108.1 | 5.96 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.332 [-0.226, +1.160] | 0.3454 | +0.00041 [+0.00016, +0.00072] | **0.0045** | +0.00010 | 0.0044 | +1.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.366 [-0.143, +1.177] | 0.3454 | +0.00008 [-0.00015, +0.00033] | 0.4819 | +0.00002 | 0.5649 | +0.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.000 [-0.214, +0.214] | 1.0000 | +0.00000 [-0.00016, +0.00011] | 0.1735 | -0.00000 | 0.1660 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | -0.083 [-0.369, +0.143] | 0.4142 | +0.00001 [-0.00014, +0.00013] | 0.0738 | -0.00000 | 0.0779 | -1.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | +0.232 [+0.000, +0.665] | 0.1797 | +0.00007 [+0.00005, +0.00010] | **5.11e-11** | +0.00002 | 5.13e-10 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | -0.083 [-0.250, +0.000] | 0.3173 | +0.00001 [-0.00004, +0.00006] | 0.9885 | +0.00000 | 0.9248 | -1.00 |

### 3. Cohort B (In-Family Train Split — Contamination-Flagged, UNFILTERED): `Goedel-LM/Lean-workbook-proofs`, `min_haves=0`, `Goedel-Prover-V2-8B` — **B = 15%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 489.6` tokens, mean target length `L_target = 19.3` tokens, mean `have` count = `0.06` (`zero_have_count = 97/100`), mean DAG fractions: `spine_ident = 0.00%`, `closed_body = 0.03%`, `dead_branch (unused in Eq.1/2) = 8.33%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortB_leanworkbook_unfiltered_goedel-v2-8b_B15.jsonl` (SHA-256: `9ffc30384d8b2ea8...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 85.26 | 96.30 | 16.00 | 0.00000 | 0.00000 | 1.0000 | 6050.5 | 6.41 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 85.26 | 96.30 | 16.00 | 0.00000 | 0.00000 | 1.0000 | 6110.4 | 7.00 |
| `SnapKV_Official` | 14.89% (15.00%) | 82.26 | 95.90 | 13.00 | 0.12833 | 0.02408 | 1.1294 | 5990.8 | 6.29 |
| `PyramidKV_Official` | 14.89% (15.00%) | 80.82 | 95.94 | 13.00 | 0.21587 | 0.04039 | 1.2779 | 5957.9 | 6.83 |
| `Uniform_KIVI_INT4_g64` | 14.85% (14.99%) | 84.57 | 96.66 | 15.00 | 0.02132 | 0.00488 | 0.9953 | 5983.8 | 6.30 |
| `Uniform_KIVI_3Tier_g64` | 14.86% (14.98%) | 84.52 | 96.92 | 14.00 | 0.03374 | 0.00551 | 1.0332 | 5995.6 | 6.32 |
| `No_DAG_3Tier_g64` | 14.86% (14.98%) | 84.70 | 96.41 | 15.00 | 0.02079 | 0.00410 | 1.0127 | 5997.4 | 6.91 |
| `U_DynaDAG_Eq1_Only_g64` | 14.86% (14.98%) | 84.70 | 96.41 | 15.00 | 0.02081 | 0.00410 | 1.0128 | 5997.4 | 6.91 |
| `U_DynaDAG_3Tier_Full_g64` | 14.86% (14.98%) | 84.70 | 96.41 | 15.00 | 0.02078 | 0.00409 | 1.0131 | 5997.4 | 6.90 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.132 [-0.544, +0.868] | 0.6832 | -0.00054 [-0.01405, +0.01712] | **0.0092** | -0.00079 | 0.0093 | +0.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.174 [-0.283, +0.808] | 0.9165 | -0.01297 [-0.03106, -0.00207] | 0.2245 | -0.00142 | 0.1579 | +1.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.000 [+0.000, +0.000] | 1.0000 | +0.00001 [-0.00001, +0.00005] | 0.6547 | +0.00000 | 0.6547 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | +0.000 [+0.000, +0.000] | 1.0000 | -0.00002 [-0.00004, +0.00000] | 0.1797 | -0.00000 | 0.1797 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | +0.000 [+0.000, +0.000] | 1.0000 | +0.00000 [+0.00000, +0.00000] | 0.1797 | +0.00000 | 0.3173 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | +0.000 [+0.000, +0.000] | 1.0000 | -0.00003 [-0.00008, +0.00000] | 0.1797 | -0.00001 | 0.1797 | +0.00 |

### 4. Cohort B (In-Family Train Split — Contamination-Flagged, UNFILTERED): `Goedel-LM/Lean-workbook-proofs`, `min_haves=0`, `Goedel-Prover-V2-8B` — **B = 25%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 489.6` tokens, mean target length `L_target = 19.3` tokens, mean `have` count = `0.06` (`zero_have_count = 97/100`), mean DAG fractions: `spine_ident = 0.00%`, `closed_body = 0.03%`, `dead_branch (unused in Eq.1/2) = 8.33%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortB_leanworkbook_unfiltered_goedel-v2-8b_B25.jsonl` (SHA-256: `d3dcc6d641dd1b49...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 85.26 | 96.30 | 16.00 | 0.00000 | 0.00000 | 1.0000 | 6050.5 | 6.49 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 85.26 | 96.30 | 16.00 | 0.00000 | 0.00000 | 1.0000 | 6110.4 | 7.02 |
| `SnapKV_Official` | 24.92% (25.00%) | 83.29 | 96.17 | 13.00 | 0.07351 | 0.01382 | 1.0536 | 6004.6 | 6.36 |
| `PyramidKV_Official` | 24.92% (25.00%) | 82.74 | 96.09 | 15.00 | 0.11207 | 0.02193 | 1.1037 | 5988.2 | 6.93 |
| `Uniform_KIVI_INT4_g64` | 24.88% (25.00%) | 84.86 | 96.30 | 15.00 | 0.00156 | 0.00037 | 0.9997 | 6043.4 | 6.41 |
| `Uniform_KIVI_3Tier_g64` | 24.89% (25.00%) | 85.03 | 96.30 | 15.00 | 0.00167 | 0.00042 | 1.0026 | 6061.5 | 6.38 |
| `No_DAG_3Tier_g64` | 24.89% (25.00%) | 84.81 | 96.05 | 15.00 | 0.00158 | 0.00039 | 1.0152 | 6063.4 | 7.00 |
| `U_DynaDAG_Eq1_Only_g64` | 24.89% (25.00%) | 84.81 | 96.05 | 15.00 | 0.00158 | 0.00039 | 1.0151 | 6063.5 | 7.01 |
| `U_DynaDAG_3Tier_Full_g64` | 24.89% (25.00%) | 84.81 | 96.05 | 15.00 | 0.00157 | 0.00039 | 1.0155 | 6063.7 | 7.01 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | -0.051 [-0.390, +0.232] | 0.8658 | +0.00001 [-0.00082, +0.00065] | **0.0088** | +0.00002 | 0.0078 | +0.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | -0.215 [-0.595, +0.107] | 0.1731 | -0.00010 [-0.00058, +0.00041] | 0.6817 | -0.00002 | 0.6824 | +0.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.000 [+0.000, +0.000] | 1.0000 | +0.00000 [-0.00000, +0.00000] | 0.6547 | -0.00000 | 0.3173 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | +0.000 [+0.000, +0.000] | 1.0000 | -0.00000 [-0.00001, +0.00000] | 0.1797 | -0.00000 | 0.1797 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | +0.000 [+0.000, +0.000] | 1.0000 | +0.00000 [+0.00000, +0.00000] | 0.1797 | +0.00000 | 0.3173 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | +0.000 [+0.000, +0.000] | 1.0000 | -0.00001 [-0.00001, +0.00000] | 0.1797 | -0.00000 | 0.1797 | +0.00 |

### 5. Cohort C1 (Cross-Family Human Proofs): `AI-MO/NuminaMath-LEAN` (`complete`, Apr 2025) on `Goedel-Prover-V2-8B` (Aug 2025) — **B = 15%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 578.5` tokens, mean target length `L_target = 12.1` tokens, mean `have` count = `6.86` (`zero_have_count = 0/100`), mean DAG fractions: `spine_ident = 1.43%`, `closed_body = 17.83%`, `dead_branch (unused in Eq.1/2) = 19.24%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortC1_numinamath_goedel8b_goedel-v2-8b_B15.jsonl` (SHA-256: `b997231d3d6ada35...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 78.04 | 95.86 | 17.00 | 0.00000 | 0.00000 | 1.0000 | 6081.1 | 6.42 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 77.96 | 95.75 | 17.00 | 0.00017 | 0.00004 | 1.0017 | 6156.0 | 7.00 |
| `SnapKV_Official` | 14.89% (15.00%) | 70.35 | 91.51 | 14.00 | 0.40541 | 0.06714 | 1.5887 | 6015.8 | 6.25 |
| `PyramidKV_Official` | 14.89% (15.00%) | 66.61 | 88.37 | 9.00 | 0.71545 | 0.10120 | 2.7371 | 5968.6 | 6.71 |
| `Uniform_KIVI_INT4_g64` | 14.85% (14.99%) | 77.02 | 95.39 | 18.00 | 0.05989 | 0.01166 | 1.0167 | 6004.3 | 6.31 |
| `Uniform_KIVI_3Tier_g64` | 14.87% (15.00%) | 76.25 | 95.56 | 14.00 | 0.04934 | 0.01042 | 1.0110 | 6019.5 | 6.28 |
| `No_DAG_3Tier_g64` | 14.87% (15.00%) | 77.16 | 95.27 | 17.00 | 0.03668 | 0.00855 | 0.9981 | 6020.6 | 6.77 |
| `U_DynaDAG_Eq1_Only_g64` | 14.87% (15.00%) | 77.39 | 95.27 | 17.00 | 0.03753 | 0.00876 | 0.9970 | 6020.6 | 6.81 |
| `U_DynaDAG_3Tier_Full_g64` | 14.87% (15.00%) | 77.28 | 95.27 | 17.00 | 0.03771 | 0.00881 | 0.9980 | 6020.6 | 6.84 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.263 [-0.676, +1.223] | 0.5529 | -0.02218 [-0.04846, -0.00009] | 0.3396 | -0.00285 | 0.3504 | -1.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +1.029 [-0.045, +2.108] | 0.0644 | -0.01164 [-0.03010, +0.00235] | 0.9694 | -0.00161 | 0.7323 | +3.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.233 [-0.629, +1.112] | 0.5135 | +0.00085 [-0.00286, +0.00490] | 0.7284 | +0.00021 | 0.8790 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | +0.122 [-0.772, +1.009] | 0.6981 | +0.00103 [-0.00292, +0.00540] | 0.3645 | +0.00026 | 0.6620 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | -0.079 [-0.365, +0.212] | 0.7150 | +0.00017 [+0.00013, +0.00021] | **1.17e-15** | +0.00004 | 5.35e-15 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | -0.111 [-0.306, +0.000] | 0.1797 | +0.00018 [-0.00052, +0.00099] | 0.5552 | +0.00005 | 0.6306 | +0.00 |

### 6. Cohort C1 (Cross-Family Human Proofs): `AI-MO/NuminaMath-LEAN` (`complete`, Apr 2025) on `Goedel-Prover-V2-8B` (Aug 2025) — **B = 25%**

- **Telemetry**: `N = 100`, mean prefix length `L_hist = 578.5` tokens, mean target length `L_target = 12.1` tokens, mean `have` count = `6.86` (`zero_have_count = 0/100`), mean DAG fractions: `spine_ident = 1.43%`, `closed_body = 17.83%`, `dead_branch (unused in Eq.1/2) = 19.24%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortC1_numinamath_goedel8b_goedel-v2-8b_B25.jsonl` (SHA-256: `5f1954e1add7d9de...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 78.04 | 95.86 | 17.00 | 0.00000 | 0.00000 | 1.0000 | 6081.3 | 6.59 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 77.96 | 95.75 | 17.00 | 0.00017 | 0.00004 | 1.0017 | 6156.1 | 7.21 |
| `SnapKV_Official` | 24.92% (25.00%) | 73.94 | 94.96 | 13.00 | 0.16841 | 0.03225 | 1.1202 | 6032.3 | 6.45 |
| `PyramidKV_Official` | 24.92% (25.00%) | 72.01 | 92.83 | 12.00 | 0.39802 | 0.05810 | 1.8004 | 6006.4 | 6.89 |
| `Uniform_KIVI_INT4_g64` | 24.88% (25.00%) | 78.09 | 95.76 | 17.00 | 0.00221 | 0.00060 | 1.0000 | 6079.8 | 6.53 |
| `Uniform_KIVI_3Tier_g64` | 24.89% (25.00%) | 78.17 | 95.96 | 17.00 | 0.00322 | 0.00085 | 0.9956 | 6103.4 | 6.70 |
| `No_DAG_3Tier_g64` | 24.89% (25.00%) | 78.12 | 95.75 | 17.00 | 0.00694 | 0.00158 | 0.9960 | 6108.9 | 7.08 |
| `U_DynaDAG_Eq1_Only_g64` | 24.89% (25.00%) | 78.36 | 96.12 | 17.00 | 0.00684 | 0.00149 | 0.9890 | 6108.6 | 7.09 |
| `U_DynaDAG_3Tier_Full_g64` | 24.89% (25.00%) | 78.47 | 96.01 | 17.00 | 0.00696 | 0.00151 | 0.9912 | 6108.8 | 7.19 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.373 [-0.256, +1.097] | 0.2787 | +0.00475 [+0.00075, +0.01182] | **1.98e-06** | +0.00091 | 1.99e-06 | +0.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.300 [-0.230, +0.880] | 0.3109 | +0.00373 [-0.00031, +0.01098] | **0.0011** | +0.00066 | 0.0019 | +0.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.235 [-0.181, +0.733] | 0.2930 | -0.00009 [-0.00166, +0.00141] | 0.9469 | -0.00008 | 0.9471 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | +0.343 [-0.162, +0.913] | 0.1849 | +0.00002 [-0.00163, +0.00164] | 0.6111 | -0.00007 | 0.7972 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | -0.079 [-0.365, +0.212] | 0.7150 | +0.00017 [+0.00013, +0.00021] | **1.17e-15** | +0.00004 | 5.35e-15 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | +0.108 [-0.185, +0.430] | 0.4652 | +0.00011 [-0.00003, +0.00029] | 0.2033 | +0.00001 | 0.2961 | +0.00 |

### 7. Cohort C2 (100% Temporally Uncontaminated Held-Out): `AI-MO/NuminaMath-LEAN` (`complete`, Apr 2025) on `DeepSeek-Prover-V1.5-RL` (Aug 2024) — **B = 15%**

- **Telemetry**: `N = 50`, mean prefix length `L_hist = 521.3` tokens, mean target length `L_target = 12.3` tokens, mean `have` count = `5.60` (`zero_have_count = 0/50`), mean DAG fractions: `spine_ident = 1.45%`, `closed_body = 14.80%`, `dead_branch (unused in Eq.1/2) = 16.48%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortC2_numinamath_deepseek15_deepseek-v1.5-rl_B15.jsonl` (SHA-256: `1f91e2559b042b6b...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 86.82 | 97.48 | 32.00 | 0.00000 | 0.00000 | 1.0000 | 5396.0 | 5.55 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 86.67 | 97.32 | 32.00 | 0.00098 | 0.00024 | 0.9997 | 5637.1 | 6.00 |
| `SnapKV_Official` | 14.89% (15.00%) | 79.92 | 94.98 | 20.00 | 0.33713 | 0.05145 | 1.8207 | 5217.1 | 5.25 |
| `PyramidKV_Official` | 14.89% (15.00%) | 78.17 | 91.21 | 20.00 | 0.75596 | 0.07776 | 5.2595 | 5069.1 | 5.67 |
| `Uniform_KIVI_INT4_g64` | 14.85% (14.98%) | 85.41 | 97.09 | 26.00 | 0.04984 | 0.01003 | 1.0595 | 5190.8 | 5.27 |
| `Uniform_KIVI_3Tier_g64` | 14.85% (14.98%) | 85.47 | 97.19 | 28.00 | 0.04154 | 0.00899 | 1.0558 | 5241.9 | 5.28 |
| `No_DAG_3Tier_g64` | 14.85% (14.98%) | 86.13 | 96.98 | 28.00 | 0.05240 | 0.00903 | 1.1002 | 5247.2 | 5.73 |
| `U_DynaDAG_Eq1_Only_g64` | 14.85% (14.98%) | 85.72 | 96.98 | 28.00 | 0.05120 | 0.00971 | 1.0865 | 5246.0 | 5.77 |
| `U_DynaDAG_3Tier_Full_g64` | 14.85% (14.98%) | 85.99 | 96.88 | 30.00 | 0.05060 | 0.00944 | 1.0859 | 5246.1 | 5.77 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.578 [-0.929, +2.066] | 0.5333 | +0.00077 [-0.02823, +0.02801] | 0.2223 | -0.00059 | 0.4490 | +4.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.522 [-0.898, +1.911] | 0.4234 | +0.00907 [-0.01799, +0.03565] | **0.0283** | +0.00045 | 0.0321 | +2.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | -0.408 [-1.219, +0.370] | 0.2710 | -0.00120 [-0.01440, +0.01046] | 0.6580 | +0.00068 | 0.4956 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | -0.142 [-0.815, +0.531] | 0.6858 | -0.00179 [-0.01515, +0.00917] | 0.7043 | +0.00041 | 0.5677 | +2.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | -0.148 [-0.667, +0.222] | 0.6547 | +0.00098 [+0.00058, +0.00145] | **5.18e-09** | +0.00024 | 5.17e-09 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | +0.267 [+0.000, +0.756] | 0.1797 | -0.00060 [-0.00187, +0.00051] | 0.2979 | -0.00027 | 0.2232 | +2.00 |

### 8. Cohort C2 (100% Temporally Uncontaminated Held-Out): `AI-MO/NuminaMath-LEAN` (`complete`, Apr 2025) on `DeepSeek-Prover-V1.5-RL` (Aug 2024) — **B = 25%**

- **Telemetry**: `N = 50`, mean prefix length `L_hist = 521.3` tokens, mean target length `L_target = 12.3` tokens, mean `have` count = `5.60` (`zero_have_count = 0/50`), mean DAG fractions: `spine_ident = 1.45%`, `closed_body = 14.80%`, `dead_branch (unused in Eq.1/2) = 16.48%`.
- **Checkpoint**: `outputs/fair_truth_test/checkpoints/cohortC2_numinamath_deepseek15_deepseek-v1.5-rl_B25.jsonl` (SHA-256: `7b558b0170c12cc7...`)

| Method | Realized Bits (Max) | Top-1 (%) | Top-5 (%) | Line EM (%) | KL vs FullKV | JSD vs FullKV | PPL Ratio | Peak VRAM (MB) | Synced TF (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullKV` | 100.00% (100.00%) | 86.82 | 97.48 | 32.00 | 0.00000 | 0.00000 | 1.0000 | 5396.3 | 5.53 |
| `FullKV_plus_Eq2_DAG_Bias` | 100.00% (100.00%) | 86.67 | 97.32 | 32.00 | 0.00098 | 0.00024 | 0.9997 | 5637.5 | 5.94 |
| `SnapKV_Official` | 24.93% (25.00%) | 82.58 | 95.88 | 24.00 | 0.17728 | 0.03117 | 1.4535 | 5270.7 | 5.27 |
| `PyramidKV_Official` | 24.93% (25.00%) | 82.15 | 94.76 | 26.00 | 0.27878 | 0.03660 | 1.8991 | 5196.0 | 5.77 |
| `Uniform_KIVI_INT4_g64` | 24.88% (24.99%) | 86.18 | 97.32 | 28.00 | 0.00531 | 0.00119 | 1.0087 | 5409.2 | 5.41 |
| `Uniform_KIVI_3Tier_g64` | 24.89% (25.00%) | 86.42 | 97.15 | 32.00 | 0.00381 | 0.00096 | 1.0025 | 5482.0 | 5.35 |
| `No_DAG_3Tier_g64` | 24.89% (25.00%) | 86.37 | 97.15 | 32.00 | 0.00391 | 0.00099 | 1.0125 | 5478.2 | 5.82 |
| `U_DynaDAG_Eq1_Only_g64` | 24.89% (25.00%) | 86.64 | 97.15 | 32.00 | 0.00356 | 0.00090 | 1.0092 | 5478.0 | 5.83 |
| `U_DynaDAG_3Tier_Full_g64` | 24.89% (25.00%) | 86.82 | 97.26 | 32.00 | 0.00306 | 0.00077 | 1.0117 | 5477.7 | 5.83 |

**Paired Hypothesis Tests (10,000-Resample Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank $p$):**

| Question (A − B) | ΔTop-1 (%) [95% CI] | Wilcoxon $p$ (Top-1) | ΔKL [95% CI] (neg = A better) | Wilcoxon $p$ (KL) | ΔJSD | Wilcoxon $p$ (JSD) | ΔLine EM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1: `U_DynaDAG_Full` − `Uniform_KIVI_INT4_g64` | +0.637 [-0.104, +1.793] | 0.2733 | -0.00225 [-0.00823, +0.00132] | 0.3771 | -0.00042 | 0.5059 | +4.00 |
| Q2: `U_DynaDAG_Full` − `Uniform_KIVI_3Tier_g64` | +0.402 [+0.000, +0.985] | 0.1088 | -0.00075 [-0.00254, +0.00057] | 0.7240 | -0.00019 | 0.9000 | +0.00 |
| Q3a: `U_DynaDAG_Eq1_Only` − `No_DAG_3Tier_g64` (Pure Eq.1 DAG) | +0.263 [-0.364, +0.943] | 0.4652 | -0.00035 [-0.00146, +0.00064] | 0.6339 | -0.00009 | 0.7045 | +0.00 |
| Q3b: `U_DynaDAG_Full` − `No_DAG_3Tier_g64` (Full DAG Eq.1+2) | +0.445 [+0.000, +1.033] | 0.1088 | -0.00084 [-0.00196, +0.00015] | 0.2468 | -0.00022 | 0.2380 | +0.00 |
| Q4a: `FullKV_plus_Eq2_DAG_Bias` − `FullKV` (Pure Steering) | -0.148 [-0.667, +0.222] | 0.6547 | +0.00098 [+0.00058, +0.00145] | **5.18e-09** | +0.00024 | 5.17e-09 | +0.00 |
| Q4b: `U_DynaDAG_Full` − `U_DynaDAG_Eq1_Only` (Eq.2 Marginal) | +0.182 [+0.000, +0.545] | 0.3173 | -0.00049 [-0.00092, -0.00010] | 0.1898 | -0.00013 | 0.1039 | +0.00 |


---

## 4. Critical Algorithm & Measurement Disclosures

### 4.1 `dead_branch_mask` Is Unused Dead Code (`pi_dag = 1.000 > closed_body 0.650`)
To evaluate the existing U-DynaDAG algorithm faithfully without changing its empirical behavior, `compute_bounded_dag_prior` in `src/dynadag/compression/unified_udynadag.py` was intentionally left unchanged. Inspection confirms:
- `dag_parser.py` marks **`8.3%–19.2%`** of tokens as `dead_branch_mask` (e.g., `14.3%` in Cohort A, `19.2%` in Cohort C1, `16.5%` in Cohort C2).
- `compute_bounded_dag_prior` **never reads `dag_meta.dead_branch_mask`**. Consequently, tokens classified as unreachable "dead branches" receive neutral prior **`pi_dag = 1.000`**, which is strictly **higher** than reachable closed proof bodies (`gamma_body = 0.650`)! Any paper prose claiming dead-branch demotion in Stage 2 (`unified_v27_breakthrough.py`) contradicts the actual code.

### 4.2 BPE Boundary Splice Bug Fixed — `FullKV Line EM` Recovered from `0.0%` to `16%–32%`
In v30, `benchmark_loader.py` appended artificial `"\n  "` to `prefix_text` and stripped leading indentation from `target_tactic`, tokenizing them separately. On Qwen3/Llama-3 byte-level BPE, `"  exact"` tokenizes as `" "` + `" exact"` (a single space-prefixed word token), whereas separate tokenization fed `"  "` followed by unnatural OOD `"exact"`, collapsing `FullKV Line EM` to **`0.0%`**. Switching to raw newline-aligned `prefix_raw` + `target_raw` with **joined single-pass tokenization** (`full_ids == p_ids + t_ids`, zero boundary straddling) immediately recovered `FullKV Line EM` to **`22.00%`** (Cohort A), **`16.00%`** (Cohort B), **`17.00%`** (Cohort C1), and **`32.00%`** (Cohort C2).

### 4.3 `PyramidKV_Official` Upstream `NVIDIA/kvpress` Correction
During Phase 1 verification against upstream `NVIDIA/kvpress` (`kvpress/presses/pyramidkv_press.py`), we confirmed that the true `beta=20` funnel operates on the **history budget outside the observation window** (`hist_budget = b_eff - w_eff`, `min_hist = hist_budget / 20`, `max_hist = 2 * hist_budget - min_hist`, clamped to `seq_len - w_eff`, `b_layer = w_eff + round(max_hist - l * steps)`), falling back cleanly to uniform `b_eff` when `b_eff <= w_eff` (zero short-sequence overshoot at `L=64, B=10%`). Had `min_num = b_eff / 20 >= w_eff` been used without subtracting `w_eff`, `PyramidKV` would have fallen back to flat `SnapKV` on 100% of `L <= 1024` prompts (`b_eff <= 256 < 320`). Notably, even with exact `beta=20` funneling active, `PyramidKV_Official` performs *worse* than `SnapKV_Official` across all 8 Lean 4 cells (e.g., Cohort C1 `B=15%`: Top-1 `66.61%` vs `70.35%`, KL `0.715` vs `0.405`), showing that aggressive top-layer eviction hurts formal theorem proving where upper layers retrieve exact hypothesis identifiers.

---

## 5. Comprehensive Engineering, Architectural, Roofline & Contamination Audit

### (a) Training Data Contamination & Selection-Bias Audit
- **Contamination in `Goedel-LM/Lean-workbook-proofs (train)`**: This corpus is **Goedel-Prover's own in-family training data** and must NEVER be labeled "OOD" for `Goedel-Prover-V2-8B`. Direct audit of the `29,750`-row corpus reveals:
  - `72.73%` statement inequalities and `46.3%` depth-0 single-tactic proofs (corroborating `banach1729/goedel-workbook-lean427`);
  - `74.02%` of all rows contain **zero** `have` declarations (`97/100` in our length-filtered `L_hist >= 64` Cohort B, yielding `spine_frac = 0.000, body_frac = 0.000`);
  - Only `2.59%` contain `>= 2` named `have` declarations (`19.28%` any `have >= 2`). Filtering by `min_haves=2` therefore discards >80–97% of the corpus!
  - Empirical contamination signature: `Goedel-Prover-V2-8B` achieves **`84.81%–85.26%` FullKV Top-1** on Lean-Workbook vs. **`78.04%` (`-6.8%p`)** on cross-family human-authored `NuminaMath-LEAN` (Cohort C1).
- **`DeepSeek-Prover-V1` Extraction Bug Fixed**: Previous runs only got `N=8` from `DeepSeek-Prover-V1` because `_extract_code_from_hf_row` omitted `formal_proof` from the `stmt + body` fallback (silently dropping 3,589 multi-`have` proofs); patched and verified in `test_12`.
- **Verified Zero-Overlap Uncontaminated Benchmarks**: `AI-MO/CombiBench` (100), `UDACA/proofnet-lean4` (357), `deepseek-ai/DeepSeek-ProverBench` (325), and deduplicated `miniF2F-test` & `PutnamBench` are statement-only benchmarks (requiring live end-to-end Lean 4 proof generation rather than next-tactic teacher forcing). For teacher-forcing Truth Testing, **Cohort C2** (`DeepSeek-Prover-V1.5-RL` [Aug 2024] evaluated on `AI-MO/NuminaMath-LEAN` [Apr 2025]) provides **100% temporally guaranteed zero-contamination evaluation** (model strictly predates dataset by 8 months), and reproduces the exact same null Proof-DAG result (`Q3a p = 0.27–0.66`, `Q3b p = 0.11–0.70`).

### (b) Tree-Search (`Pass@k` / SGLang RadixAttention / vLLM Prefix Caching) Incompatibility
Real neural theorem provers execute massive tree search (`Pass@32..Pass@1024`, MCTS / Best-First Search) sharing a common prefix of length $L_P$ across $K$ parallel branches of suffix length $L_S$.
- Because U-DynaDAG performs **per-head, branch-dependent irregular KV eviction**, compressed caches cannot share radix pages across $K$ sibling branches. The exact VRAM inversion threshold where unshared compressed KV exceeds RadixAttention FP16 shared-prefix KV is:
  $$M_{\text{unshared}} > M_{\text{radix}} \iff \rho K (L_P + L_S) > L_P + K L_S \iff \frac{L_P}{L_S} > \frac{K(1 - \rho)}{K\rho - 1}$$
  At $K = 32, \rho = 0.25$, compression **uses MORE VRAM than uncompressed RadixAttention** whenever $L_P / L_S > 3.43$ — directly hurting deep MCTS ($L_P \gg L_S$, causing a $K\rho = 8\times$ prefix memory blowup) while only helping flat Best-of-$N$ ($L_P \ll L_S$).
- Furthermore, per-branch additive `logit_bias` requires $O(K \cdot N_{\text{layers}} \cdot H_{kv} \cdot L_P)$ dense 4D attention-bias tensors, breaking fused FlashAttention-2 / FlashInfer kernels. Our live RTX 4060 Ti measurements directly confirm this penalty even at batch size $K=1$: `FullKV_plus_Eq2_DAG_Bias` adds **+73–75 MB VRAM** on `Goedel-V2-8B` (`+241 MB` on `DeepSeek-V1.5-RL` MHA) and **+7–10% slower teacher-forcing** (`+0.36–0.62 ms/tok`) purely from materializing dense 4D masks.

### (c) DeepSeek Multi-Head Latent Attention (MLA) Incompatibility
- All 6 locally cached models evaluated in this repository (including `DeepSeek-Prover-V2-7B` and `DeepSeek-Prover-V1.5-RL`) use standard **MHA or GQA (`kv_lora_rank = None`)**.
- Frontier `DeepSeek-Prover-V2-671B` uses **MLA** ($d_c = 512$, decoupled RoPE key $d_h^R = 64 \Rightarrow 2.25$ GQA-equivalent KV groups), where all attention heads share a single compressed latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ rather than per-head $K_h, V_h$. Per-head independent top-$k$ token selection is **structurally incompatible with MLA** (duplicating $c_t^{KV}$ per head destroys MLA's 14× compression advantage). Supporting MLA would require head-shared absorbed column norms $\omega_{h,c}^{\text{MLA}} = \|(W_{O,h} W_h^{UV})_{:,c}\|_2 \in \mathbb{R}^{d_c}$ (or Gram factor aggregation across heads) plus dual-path tiering ($c_t^{KV}$ quantized/tiered, $k_t^R$ protected in FP16).

### (d) Hardware Roofline (`QServe` MLSys 2025) & Cross-Model Precision Confounders
- **Naive vs. Fused 4-Bit KV Roofline**: Per `QServe` (Lin et al., *MLSys 2025*, `arXiv:2405.04532`, Table I in Sec. V-C), **naive KV4 dequantization is slower than KV8 (`0.86×–0.90×` throughput)** at short/medium sequence lengths `seq_len = 128..1536`, whereas only **fused QServe KV4 kernels** achieve `1.29×–1.51×` speedup. Our fake-quantization Python path adds **`65.4–93.9 ms`** per-sample compression overhead (`compress_ms` measured across all 8 cells) vs. **`9.6–12.2 ms`** for `SnapKV_Official` and **`25.0–45.0 ms`** for `Uniform_KIVI_INT4_g64`, and does NOT yield real wall-clock decoding speedup at `L <= 1024` without a custom fused CUDA/Triton kernel.
- **Cross-Model Weight Quantization Confounder**: In v30 Axis 3, `4B/7B/8B` models ran in `W4-NF4` (`bitsandbytes`) while `1.5B/1.7B` models ran in native `BF16`, confounding cross-scale comparisons.
- **Async-CUDA Timing Artifact**: v30 omitted `torch.cuda.synchronize()` around forward passes (producing an artificial `2.91×–2.92×` MHA timing artifact). In this Truth Test, `torch.cuda.synchronize()` was enforced before and after every forward pass (`synced_tf_ms_per_tok`), revealing realistic `5.25–7.21 ms/tok` teacher-forcing timings where `U_DynaDAG` is **`+8–10%` slower** than `Uniform_KIVI_INT4_g64` due to the 4D SDPA bias hook.

### (e) UTF-8 Multi-Byte BPE Offset Drift Root Cause & Verified Fix
- Previously, `dag_parser.py` L93–101 reconstructed missing offsets by summing `len(tokenizer.decode([tid]))`. On byte-level BPE tokenizers (Qwen2/Qwen3/Llama-3), multi-byte Lean 4 Unicode symbols (`∃`, `∨`, `ℝ`, `ℕ`, `→`, `↔`, `∧`) split across multiple byte tokens that each decode individually to `\ufffd` (len 1), inflating a 1-char symbol to 2–3 chars and shifting all downstream DAG masks off their true tokens.
- **Fix Verified**: Implemented $O(L)$ `reconstruct_token_offsets_utf8_safe` using self-verified GPT-2 ByteLevel BPE + SentencePiece `<0xHH>` strict UTF-8 completion checks and next-token non-merge lookahead for slow tokenizers (also distinguishing single- and multi-byte literal `\ufffd` in source comments from truncated UTF-8 fragments) and replaced proportional approximations in `run_v31_text_reprompt_and_kv.py`, `run_v30_paper_master_suite.py`, `run_paper_strengthening_kernel.py`, and `run_paper_strengthening_crossarch_longcot.py`. Verified **0-char drift** across all 7 locally cached tokenizers, SentencePiece `<0xHH>`, 3-byte split literal `\ufffd`, and slow wrappers (`test_11`).

### (f) Temporal-Logic Limitation & Replacing "Theater of Verification"
- **Temporal-Logic Flaw (`not-yet-used != dead-forever`)**: Static backward BFS from the current prefix cannot know whether an unused earlier hypothesis `h` will be needed in a *future* tactic step! Hard-deleting BFS-unreachable hypotheses severely damaged Stage 1 `G1` (`51.15%` tokens → `63.95%` Top-1, `KL = 3.3107`), whereas Stage 2 inadvertently bypassed the flaw only because `dead_branch_mask` was never wired into `compute_bounded_dag_prior`.
- **Verification Hygiene**: Legacy mock modules (`pantograph_env.py`, `causal_zone4_kv.py`, `published_baselines.py`, `rivals_16.py`) and their mock test harness (`test_all_modules.py`) were quarantined into `archive_legacy/`, replaced by 13 algorithm-invariant tests in `tests/test_fairness_patches.py` covering bit budgets, quantization symmetry, zero DAG leakage, causality (Qwen3 & Llama), UTF-8/SentencePiece drift, per-step decode stop, and live Lean 4.16.0 axiom hygiene.

---

## 6. Objective Decision: **HARD PIVOT** — Recommended Next Research Directions

Because the Proof-DAG component fails to survive 100% fair controlled ablation at `L <= 1024, B = 15%–25%`, we recommend an **immediate, disciplined pivot** rather than attempting to salvage the current short-context KV-compression framing:

1. **Pivot Option A — Ultra-Long-Context Multi-File / Long-CoT Proof Compression (`L = 4,096–32,768`, `B = 3%–8%`)**: At `L = 490–576` and `B = 15%–25%`, `G=64` INT4 quantization alone already retains `42.4%–79.9%` of all tokens (`45.3%–76.8%` for 3-tier), so attention-based KIVI already retains virtually every needed hypothesis! Proof-DAG selection can only matter in the **eviction-dominated regime** where `total_retained_tokens << L` even *after* INT4 quantization (e.g., `8k–32k` reasoning traces from `Goedel-Prover-V2` / `Kimina-Prover-RL` with `< 10%` effective bit budget) AND only if evaluated via **live Lean 4 Pass@k** on statement-only uncontaminated benchmarks (`CombiBench`, `ProofNet-Lean4`, `MiniF2F-test`, `PutnamBench`).
2. **Pivot Option B — Compiler-Verified Proof-State Context Folding (Text/Prefix-Level, RadixAttention-Compatible)**: Instead of breaking RadixAttention with per-head irregular KV eviction and 4D SDPA masks, use **real Lean 4 MetaM / Pantograph** at subgoal completion boundaries to deterministically fold *compiler-proven* closed `Prop` subgoal bodies (`have h : P := by ...` → `have h : P := by sorry` in prompt history with clean prefix sharing), directly solving both the temporal-logic hazard (exact Lean local context, not heuristic regex BFS) and the RadixAttention VRAM inversion.
3. **Pivot Option C — Head-Shared MLA-Native Quantized KV Compression for Reasoning Models**: Drop the unsupported Proof-DAG claim entirely and target hardware-fused, RadixAttention-compatible, MLA-compatible mixed-precision KV compression — ONLY if backed by a real Triton/CUDA kernel beating QServe's roofline.
