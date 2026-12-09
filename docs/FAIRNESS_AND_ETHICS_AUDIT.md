# 학술적 윤리·공정성 독립 감사 보고서 (v32 3-Tier InfoTree Graph RePrompting)

- **감사 대상 실험**: `results/eval_n120/` (`N=120`, 5-Way, 2 Turns, `k=4`, `Goedel-Prover-V2-8B` NF4 4-bit, `Lean v4.15.0` + `Mathlib v4.15.0`, RTX 4060 Ti 8 GiB)
- **감사 기준일**: 2026-12-06 (공개 검증 저장소 기준)
- **경로 매핑 참고**: 본 저장소의 `results/eval_n120/`, `tables/`, `figures/`는 개발 파이프라인의 `outputs/autoresearch_v32/eval_n120/`, `tables/`, `figures/` 아티팩트와 바이트 단위로 1:1 동일하다.
- **원칙**: 모든 수치는 `results/eval_n120/` (`eval_n120_summary.json`, `turn1_gen.jsonl`, `turn2_gen.jsonl`, `turn1_ver.jsonl`, `turn2_ver.jsonl`, `goedel8b_vram_probe.json`) 및 코드베이스(`src/dynadag/folding/`, `scripts/`)에서 직접 재계산하였으며, 단 하나의 추정치·과장 표현도 허용하지 않는다.

---

## 0. 독립 Lean v4.15.0 커널 전수 재검증 요약 (`integrity_audit.log`)

- **실행 명령**:
  ```bash
  PYTHONPATH=src python scripts/verify_v32_integrity.py --reverify-passing --require-tables
  ```
- **전체 로그 위치**: [`docs/integrity_audit.log`](integrity_audit.log)
- **결과 요약**: **전수 통과 (`ALL_ASSERTIONS_PASSED: total_checks=24608, elapsed_sec=1623.41`)**
  - Splits & Prepared Suite (`dev=60`, `test_prepared=220`): **896 assertions PASS**
  - Deterministic Slice Provenance (`eval_n120_slice.json`, `30/30/40 + 20`): **11 assertions PASS**
  - JSONL Completeness, Schemas, `<=3200` Cap & Passthrough Identity (`turns=1..2`): **16,011 assertions PASS**
  - Independent Re-Aggregation & Stats (`cohorts=8`): **7,071 assertions PASS**
  - **Lean v4.15.0 Kernel Re-Verification (ALL)**: **`503 / 503` 통과 완료** (`sorryAx` 0건, 커널 오류 0건, `max_rss=6386.8 MB`)
  - LaTeX `.tex` Table Number Parity Audit (`table1_main_5way_n120.tex`, `table2_stratified_and_turns.tex`): **116 assertions PASS**

---

## (A) GPU 시간 집계 오류 점검 및 "2.07× 고속" 왜곡 차단 감사

### A.1 원인 진단 (`passthrough_full` 재사용 `gpu_ms = 0.0` 기록)
코드 감사 결과, `scripts/run_v32_full_5way_eval.py`의 Stage A 루프에서 `Sliding_Window_Recent` 및 `Graph_RePrompt`가 `L <= 3,200` 구간(`mode == "passthrough_full"`)에 진입하여 `Full_History`와 **비트 단위 동일 프롬프트(`prompt_sha256` 일치)** 를 생성할 때, GPU 중복 실행을 피하기 위해 `Full_History`의 생성 결과를 재사용하면서 **`"gpu_ms": 0.0`** 으로 기록한다(`"reused_from_arm": "Full_History"`).

이후 집계 함수(`scripts/run_v32_full_5way_eval.py`)가 원시 `gpu_ms`를 그대로 합산하므로:
- `Full_History`의 로그 `total_gpu_sec` = **`6,997.13s`**
- `Graph_RePrompt`의 로그 `total_gpu_sec` = **`3,386.17s`** (`Sliding_Window_Recent` = `3,385.69s`)

이 두 로그 숫자를 단순 나눗셈(`6,997.13 / 3,386.17 = 2.066× ≈ 2.07×`)하여 **"Graph_RePrompt가 Full_History보다 2.07× 빠르다"고 주장하면 심각한 집계 왜곡(오류)** 이 된다. 실제로 `Graph_RePrompt`와 `Sliding_Window_Recent`는 각 **107개 행**(Turn 1: 72행, Turn 2: 35행)을 `Full_History`에서 재사용하여 **`4,293.45s`** 의 실제 GPU 연산 시간이 `0.0s`로 누락되었기 때문이다.

### A.2 실제 단독 실행 환산 GPU 시간 및 `L_gt_3200` 비-OOM 지연 시간 실측
원본 `turn1_gen.jsonl` 및 `turn2_gen.jsonl`에서 재사용된 107행 각각의 원본 `Full_History` `gpu_ms` (`prompt_sha256` 100% 일치 확인)를 복원하여 산출한 **실제 단독 실행 환산 GPU 시간**과 **`L_gt_3200` (48건) 비-OOM 지연 시간**은 다음과 같다.

| Arm | 로그 `total_gpu_sec` (s) | 재사용 행 수 (T1/T2, 누락 시간) | **단독 실행 환산 총 GPU 시간 (s)** | 전체 비-OOM 행 / OOM 행 | `L_gt_3200` 비-OOM 행당 평균 지연 (s) | `L_gt_3200` 비-OOM 문항당 평균 지연 (s) | 공통 39문항 T1 평균 지연 (s) [생성 토큰 합] |
|---|---:|---|---:|---:|---:|---:|---|
| `Full_History` | 6,997.13 | 0 (0/0, 0.00s) | **6,997.13** | 178 / 18 (단조 OOM 9) | 35.65 (n=63행) | 57.59 (비-OOM 39문항) | 31.74 [839.4 tok] |
| `Sliding_Window_Recent` | 3,385.69 | 107 (72/35, +4,293.45s) | **7,679.13** | 197 / 0 | 36.34 (n=82행) | 62.08 (전체 48문항) | 32.28 [886.7 tok] |
| `Syntactic_G1G2_Fixed` | 6,414.09 | 0 (0/0, 0.00s) | **6,414.09** | 212 / 2 (단조 OOM 1) | 26.89 (n=84행) | 48.06 (비-OOM 47문항) | 26.11 [705.8 tok] |
| `Strip_Comments` | 7,296.89 | 0 (0/0, 0.00s) | **7,296.89** | 194 / 8 (단조 OOM 4) | 34.91 (n=72행) | 57.13 (비-OOM 44문항) | 30.43 [820.1 tok] |
| **`Graph_RePrompt (Ours)`** | 3,386.17 | 107 (72/35, +4,293.45s) | **7,679.62** | **196 / 0** | **36.73 (n=81행)** | **61.99 (전체 48문항)** | **32.80 [900.8 tok]** |

**핵심 감사 해석 (왜곡 없는 사실)**:
1. **단독 실행 기준 `Graph_RePrompt`는 `Full_History`보다 빠르지 않다 (`7,679.62s` vs `6,997.13s`, `+9.75%`)**. 그 이유는 (i) `Full_History`는 가장 긴 9개 문항(18행)에서 CUDA OOM으로 조기 크래시(총 OOM 소요 `45.40s`, Turn 2 단조 OOM 9행 `0.00s`)한 반면 `Graph_RePrompt`는 196행 전체를 OOM 없이 완주했고, (ii) `L_gt_3200`의 `Full_History` 비-OOM 공통 39문항 Turn 1 기준에서도 Prefill 시간(하드웨어 프로브 `goedel8b_vram_probe.json` 기준 `L=3,200` `1.50s` vs `L=4,200–5,000` `3.09–3.12s`)보다 `k=4` 자기회귀 Decode 시간(~30s)이 지배적인데 `Graph_RePrompt`가 더 긴 유효 증명 후보(`900.8` vs `839.4` 생성 토큰 합)를 생성했기 때문이다.
2. `Syntactic_G1G2_Fixed`의 지연 시간이 가장 짧은 이유(`26.89s/행`)는 속도가 빨라서가 아니라 `L_gt_3200` 기준 `sorry` 전염(`50.87%`, 전체 `48.25%`)으로 인해 모델이 짧은 `by sorry`를 조기 출력하고 EOS로 종료(`L_gt_3200` 비-OOM 84행 기준 4후보 생성 토큰 합 평균 `719.4` vs `Graph_RePrompt` `1,001.2`)했기 때문이다.
3. **표·문서·그림 전수 점검 결과**: `tables/` (`table1`, `table2`), `figures/` (`fig1`~`fig4`), `scripts/*v32*` 전수 grep 결과 `"2.07× 고속"` 등 잘못된 GPU 가속 주장은 **0건**임을 확인하였다. `Graph_RePrompt`의 시스템 이득은 **"속도 가속"이 아니라 "8 GiB GPU VRAM 상한 내 0% OOM 보장 및 최대 피크 VRAM 782 MiB 절감 (`7,404.7 -> 6,622.3 MiB`), P90 프롬프트 토큰 48.8% 절감 (`6,205 -> 3,175`)"** 으로만 정확히 기술한다.

---

## (B) 베이스라인 대칭성 감사 및 `L_gt_3200` (48건) 공정 핵심 비교

### B.1 `L_le_3200` (`n=72`) 구간의 구현 비대칭성 공개
`scripts/run_v32_full_5way_eval.py`, `src/dynadag/folding/context_manager.py`, `src/dynadag/folding/baselines.py` 코드 감사 결과, 전체 `N=120` 중 Turn 1 원시 프롬프트가 3,200 토큰 이하인 **`L_le_3200` (`n=72`: ProofNet 20건 + NuminaMath 52건)** 에서 5개 Arm 간 다음의 **구조적 비대칭성**이 존재한다:

| Arm | `L_le_3200` (`n=72`) 동작 방식 | 비대칭성 및 `L_le_3200` Pass@4 영향 |
|---|---|---|
| `Full_History` | 원문 무변형 유지 (`passthrough_full`) | 기준선: `41.67%` (30/72) |
| `Graph_RePrompt (Ours)` | **Adaptive Passthrough ON** (`raw_prompt_tokens <= 3200`이면 무변형; 단 Turn 2 이력 누적으로 3,200 초과한 8행은 `graph_reprompt` 발동) | `41.67%` (30/72; `Full_History`와 동률) |
| `Sliding_Window_Recent` | **Adaptive Passthrough ON** (`raw_prompt_tokens <= 3200`이면 무변형; Turn 2 초과 8행만 절단 발동) | `43.06%` (31/72; Turn 2에서 `3,258` 토큰으로 `3,200` 임계값을 초과하여 발동한 1건 `01b25a0f-...` 추가 해결) |
| `Strip_Comments` | **Adaptive Passthrough OFF** — `L <= 3,200` 포함 전 문항에서 주석 무조건 제거 (`L_le_3200` 중 52/72건 변경) | **`30.56%` (22/72, `Full_History` 대비 `-11.11%p`, 순 `-8건`, 정확 McNemar $p=0.0215$)**: VRAM 여유가 있는 단문 증명에서도 자연어 증명 힌트 주석을 삭제해 유의한 성능 하락 |
| `Syntactic_G1G2_Fixed` | **Adaptive Passthrough OFF** — `L <= 3,200` 포함 전 문항에서 정규식으로 `have` 본문을 **`by sorry /- synN -/` 스텁으로 무조건 치환** | **`26.39%` (19/72, `Full_History` 대비 `-15.28%p`)**: `by sorry` 스텁 노출로 인해 후보 슬롯의 `48.25%`에서 `sorry` 전염 발생 |

따라서 전체 `N=120` 합산 표(`Table 1`)에서 `Graph_RePrompt` (`38.33%`)가 `Strip_Comments` (`32.50%`)를 `+5.83%p` 앞서는 효과의 상당 부분은 `L_le_3200`의 Adaptive Passthrough 유무에서 기인하며, 이를 `Table 1` 캡션에 명시적으로 주석 처리하였다.

### B.2 가장 공정한 대칭 비교: `L_gt_3200` (`n=48`) 발동 구간 핵심 성적표
모든 압축·재구성 기법이 실제로 개입하는 **`L_gt_3200` (`n=48`) 발동 구간**이 순수 문맥 관리 성능을 평가하는 가장 공정한 비교 기준이다.

| Arm (`L_gt_3200`, `n=48`) | Pass@1 (% / 건) | **Pass@4 (% / 건)** | **CUDA OOM (건 / %)** | Mean Tok | **P90 Tok** | Max VRAM (MiB) | Sorry / Refill (%) | `FH` OOM 9건 Pass@4 | `FH` 비-OOM 39건 Pass@4 | McNemar $p$ vs Ours (P@4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Strip_Comments`** | 22.92% (11) | **35.42% (17)** | 4 (8.33%) | 5,008.3 | 6,510 | 7,391.4 | 1.88 / 0.00 | 3/9 (33.33%) | 14/39 (35.90%) | $1.0000$ |
| **`Graph_RePrompt (Ours)`** | **22.92% (11)** | **33.33% (16)** | **0 (0.00%)** | 2,696.3 | **3,193** | **6,622.3** | 2.47 / 10.80 | 2/9 (22.22%) | 14/39 (35.90%) | Ref. |
| `Full_History` | 22.92% (11) | 31.25% (15) | 9 (18.75%) | 6,054.7 | 7,118 | 7,404.7 | 0.93 / 0.00 | 0/9 (0.00%) | **15/39 (38.46%)** | $1.0000$ |
| `Sliding_Window_Recent` | 16.67% (8) | 29.17% (14) | **0 (0.00%)** | **2,637.6** | 3,198 | 6,622.5 | 2.13 / 2.13 | 3/9 (33.33%) | 11/39 (28.21%) | $0.6875$ |
| `Syntactic_G1G2_Fixed` | 16.67% (8) | 22.92% (11) | 1 (2.08%) | 3,589.9 | 4,674 | 7,257.6 | 50.87 / 52.03 | 1/9 (11.11%) | 10/39 (25.64%) | $0.1250$ |

**`L_gt_3200` 공정 비교의 정직한 해석**:
1. **비제약 최고 Pass@4는 `Strip_Comments` (`35.42%`, 17/48)** 이나, 토큰 상한 제어가 없어 P90이 `6,510` 토큰까지 치솟고 **4건(`8.33%`)에서 CUDA OOM이 발생**한다.
2. **엄격한 3,200 토큰 상한 및 `0%` OOM(0/48) 조건에서의 최고 성능은 `Graph_RePrompt` (`33.33%` Pass@4, `22.92%` Pass@1)** 이며, 동일 0-OOM 예산 제약의 `Sliding_Window_Recent` (`29.17%` Pass@4, `16.67%` Pass@1) 대비 Pass@4 `+4.17%p`, Pass@1 `+6.25%p` 우세하고, `Full_History` (`31.25%`, OOM 9건) 대비 OOM 9건을 0건으로 완전히 제거(OOM 기준 정확 이측 McNemar **$p = 0.0039$**)하면서 Pass@4 `+2.08%p`를 기록하였다.
3. 특히 `Full_History`가 OOM 나지 않은 39문항(`FH_OK_39`)에서 `Sliding_Window_Recent`는 `38.46% -> 28.21%` (`-10.26%p`, `-4건`)로 크게 하락한 반면 `Graph_RePrompt`는 `35.90%` (`-2.56%p`, `-1건`)로 문맥 보존력이 더 높았다. 다만 `n=48` 표본 크기에서 `Graph_RePrompt`와 `Full_History`/`Sliding_Window`/`Strip_Comments` 간 Pass@4 차이는 **통계적으로 유의하지 않으며 ($p \ge 0.6875$)**, 이 점을 과장 없이 명시한다.

---

## (C) 데이터 누수·시간적 오염·재현성 및 방법론적 한계 감사

1. **Dev/Test SHA-256 완전 분리 및 단위 테스트 검증**:
   - 분할 규칙(`split_manifest.json`): `sha256(uuid) % 100 < 20 => dev` (`n=60`), `>= 20 => test` (`n=200`). 교집합 **`0건`** 확인.
   - 평가 슬라이스(`eval_n120_slice.json`): 테스트 풀(`N=220`: NuminaMath 200 + ProofNet 20)에서 `1.5k_2.5k:30, 2.5k_4.0k:30, gt_4.0k:40, proofnet_probe:20` 순서대로 결정론적 앞 `k`개 절단(체리피킹 0건).
   - 단위 테스트 실행 검증: `PYTHONPATH=src pytest -q tests/` → **`27 / 27` 전수 통과**.
2. **시간적 데이터 오염(Temporal Contamination) 가능성 투명 공개**:
   - 본 실험 백본인 **`Goedel-Prover-V2-8B` (2025년 8월 공개, `arXiv:2508.03613`, ICLR 2026)** 는 평가 코퍼스인 **`AI-MO/NuminaMath-LEAN` (2025년 4월 공개)** 및 **`ProofNet` (2023년 공개)** 보다 **이후 시점에 공개**되었다.
   - 따라서 모델 사전학습/후학습 코퍼스에 해당 정리나 유사 증명이 포함되었을 시간적 오염 가능성을 배제할 수 없다. 본 실험은 5개 Arm이 동일 문항·동일 시드·동일 모델 가중치를 공유하는 쌍대 통제 비교(paired within-item comparison)로 상대적 문맥 관리 효과를 측정하며, 절대 Pass@k 수치를 순수 미지 문제 일반화 성능으로 확대 해석해서는 안 된다. (참고로 예비 KV 감사 `Fair Truth Test` Cohort C2에서는 2024년 8월 `DeepSeek-Prover-V1.5-RL`을 2025년 4월 `NuminaMath-LEAN`에 적용하여 시간적 비오염 검증을 별도 수행하였다.)
3. **단일 모델·단일 하드웨어 한계**:
   - 본 v32 본 실험(`N=120`)은 `Goedel-Prover-V2-8B` (4-bit NF4, RTX 4060 Ti 8 GiB, `max_turns=2`, `k=4`) 단일 백본·단일 양자화 구성에서만 측정되었다. 다른 프로버 계열 및 FP16/BF16 다중 GPU 환경으로의 일반화는 추가 실험이 필요하다.
4. **Tail-Cut 부분 증명 이어쓰기(Continuation) 태스크 한계**:
   - NuminaMath-LEAN 100건은 `prepare_v32_test_suite.py`가 기존 `formal_ground_truth`의 검증된 중간 프론티어에서 절단한 **부분 증명 이어쓰기**(평가 슬라이스 `N=100` 기준 전체 증명의 중앙값 **`96.45%` 프리픽스 유지**, 마지막 중앙값 **`126.0` 토큰 / `3.63%` / `9`줄 절단**; 참고로 `split_manifest.json`의 `median_rho_tokens_test = 0.496`은 Tail-Cut 절단 비율이 아니라 Tier-0 Prop 폴딩 압축률 `final_toks / raw_toks`의 중앙값) 태스크이며, 처음부터 전체 증명을 합성하는 From-Scratch 태스크가 아니다.
   - From-Scratch 프로브인 ProofNet 20건은 평균 프롬프트 길이가 `409.3` 토큰(`P90 = 708`)으로 전원 `L <= 3,200` 구간에 속해 폴딩이 발동하지 않고 5개 Arm 모두 `20.00%` (4/20) 동률을 기록하였다.
5. **폴딩 메커니즘 내부 한계 (텔레메트리 정직 보고)**:
   - `Graph_RePrompt`의 `L_gt_3200` (`n=48`) 구간에서 Tier-0 Prop 폴딩은 총 **`71`행**(T1: `43/48`, T2: `28/33`), Tier-1 시그니처 압축은 총 **`32`행**(T1: `16/48`, T2: `16/33`) 발동하였으며, 이만으로 3,200 토큰 상한을 맞추지 못해 **하드 테일 절단(`tail_hard_capped`)으로 폴백한 사례가 총 15행**(T1: `6/48`, T2: `9/33`) 존재하였다. *(참고: `Fig. 2(c)`에 표시된 전체 `N=120` 기준 총계 **`79`행 / `35`행**에는 초기 `L_le_3200` 구간 문항 중 Turn 2에서 오류 로그 누적으로 `3,200` 토큰을 초과하여 폴딩이 발동한 `8`행[Tier-0 `8`행, Tier-1 `3`행]이 추가로 포함되어 있다.)*
   - 오류 유도 재확장(Idea-D Un-Compaction)은 Turn 1~2 검증 전체에서 총 **`23회` 발동**(Turn 1 검증 **9건** [14 UID] + Turn 2 검증 **14건** [36 UID])하였다. `max_turns=2` 설정상 다음 턴 생성(Turn 1→2)에 실제로 투입된 것은 **Turn 1 발동 9건 (14 UID)** 이며, 이 중 Turn 2에서 추가 해결로 이어진 사례는 **`0/9건`** (`uncompaction_rescued_count = 0`)이었다(나머지 14건은 최종 턴인 Turn 2 검증 단계에서 발생하여 Turn 3이 존재하지 않음).

---

## (D) 구 폐기 수치 및 미검증 참고문헌 잔존 여부 Grep 스캔 감사

아래 패턴으로 공개 검증 저장소 전수 스캔을 수행하였다:
`91.27 | 91.67 | 92.25 | 72.57 | 72.67 | 3,000문항 | 5-Fold | five_fold | sharma2026 | 2.07x | 2.07×`

| 검사 범위 | 탐지 건수 | 상세 내역 및 조치 |
|---|---:|---|
| 활성 v32 코드 (`src/dynadag/folding/`, `scripts/`) | **0건** | 깨끗함 (Legacy 수치·오류 인용 없음) |
| 활성 v32 실험 결과 (`results/eval_n120/`, `tables/`, `figures/`) | **0건** | 깨끗함 (`table1`/`table2` 및 `fig1`~`fig4` 최신화 완료) |
| 공개 저장소 문서 (`README.md`, `docs/*.md`) | 폐기 명시용만 존재 | 레거시 아카이브는 본 저장소에서 전면 배제되었으며, 감사 문서 내에서도 폐기(Retracted) 사유 명시용으로만 기록 |
| 참고문헌 원문 대조 ([`docs/CITATIONS_AUDIT.md`](CITATIONS_AUDIT.md), [`docs/verified_references.bib`](verified_references.bib)) | 미검증 **0건** (**26/26 검증 완료**) | 주제 전환 핵심 문헌(miniCTX, APOLLO, Goedel-Prover-V2, CPL, Kimina Lean Server, Pantograph, LeanGraphSearch, DAPS, Context-Folding/FoldGRPO, ContextWeaver, Spine, LLMLingua-2, RePro), 제2.4절 관련 연구 대비 KV 문헌(ThinKV, KVzip, R-KV, KIVI), 기반 인프라·데이터·통계 문헌(`McNemar 1947`, `Wilcoxon 1945`, `Efron & Tibshirani 1993`) 전원 1차 출처 대조 완료 |
