# Primary-Source Bibliography Audit (`26/26 Verified`)

- **감사 대상**: 학사학위논문 본문 및 참고문헌 `[1]`–`[26]` (26건 전수)
- **감사 일자**: 2026-12-09
- **검증 방법**:
  1. 본문·표·부록 인용 번호 파싱(`[1]`–`[26]`)과 참고문헌 목록 `[1]`–`[26]`의 1:1 완전 일치 확인 (본문 미인용 참고문헌 0건, 목록 누락 인용 0건).
  2. `export.arxiv.org/api/query` (arXiv Atom API), `api.crossref.org/works/<doi>` (Crossref DOI API), ACL Anthology (`.bib`), PMLR (`proceedings.mlr.press`), ICLR/NeurIPS 공식 프로시딩 HTML 메타데이터, OpenLibrary ISBN API를 통한 **저자명(철자·순서)·출판 연도·정확한 논문/도서 제목·학회/저널·페이지·식별자/URL** 1:1 문자열 대조.

---

## 26건 전수 서지 검증 결과표

| # | 논문 표기 1저자 (연도) | 정확한 제목 (1차 출처 대조) | 저자·제목 일치 | 조치 | 1차 출처 URL / API |
|---:|---|---|---|---|---|
| 1 | de Moura, L., & Ullrich, S. (2021) | The Lean 4 Theorem Prover and Programming Language | 2/2 저자·제목 완전 일치 | `MATCH` | https://doi.org/10.1007/978-3-030-79876-5_37 |
| 2 | The mathlib Community (2020) | The Lean Mathematical Library | 저자·제목 완전 일치 (`pp. 367–381`) | `MATCH` | https://doi.org/10.1145/3372885.3373824 |
| 3 | Lin, Y. et al. (2026) | Goedel-Prover-V2: Scaling Formal Theorem Proving with Scaffolded Data Synthesis and Self-Correction | 20/20 저자·제목 완전 일치 (ICLR 2026) | `MATCH` | https://arxiv.org/abs/2508.03613 |
| 4 | Xin, H. et al. (2025) | DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search | 18/18 저자·제목 완전 일치 (ICLR 2025, `Haowei Zhang` 포함) | `MATCH` | https://proceedings.iclr.cc/paper_files/paper/2025/hash/b3b55c366d641c07180c40e4f978f311-Abstract-Conference.html |
| 5 | Wang, H. et al. (2025) | Kimina-Prover Preview: Towards Large Formal Reasoning Models with Reinforcement Learning | 선두 6인+`et al.`(총 40인)·제목 완전 일치 (`NuminaMath-LEAN` 병기) | `MATCH` | https://arxiv.org/abs/2504.11354 |
| 6 | Hu, J., Zhu, T., & Welleck, S. (2025) | miniCTX: Neural Theorem Proving with (Long-)Contexts | 3/3 저자·제목 완전 일치 (ICLR 2025 Oral) | `MATCH` | https://arxiv.org/abs/2408.03350 |
| 7 | Ospanov, A., Farnia, F., & Yousefzadeh, R. (2025) | APOLLO: Automated LLM and Lean Collaboration for Advanced Formal Reasoning | 3/3 저자(`arXiv:2505.05758`)·제목 일치 | `FIXED` (`[Mohit, R.]` 오기 제거) | https://arxiv.org/abs/2505.05758 |
| 8 | Kasaura, K. et al. (2026) | Discovering New Theorems via LLMs with In-Context Proof Learning in Lean | 6/6 저자·제목·페이지(`pp. 40–49`) 완전 일치 (NALOMA 2026) | `MATCH` | https://aclanthology.org/2026.naloma-1.5/ |
| 9 | Dos Santos, M. et al. (2025) | Kimina Lean Server: A High-Performance Lean Server for Large-Scale Verification | 9/9 저자·제목 완전 일치 (MATH-AI@NeurIPS 2025) | `MATCH` | https://arxiv.org/abs/2504.21230 |
| 10 | Aniva, L. et al. (2025) | Pantograph: A Machine-to-Machine Interaction Interface for Advanced Theorem Proving, High Level Reasoning, and Data Extraction in Lean 4 | 5/5 저자·제목·페이지(`pp. 104–123`) 완전 일치 (TACAS 2025) | `MATCH` | https://doi.org/10.1007/978-3-031-90643-5_6 |
| 11 | Xu, Y. et al. (2026) | Lean Graph Search for Formal Theorem Proving | 10/10 저자·제목 완전 일치 (`arXiv` 프리프린트) | `MATCH` | https://arxiv.org/abs/2610.22339 |
| 12 | Chen, Z. et al. (2026) | DAPS: Dependency-Aware Premise Selection for LLM Theorem Proving | 5/5 저자·제목 완전 일치 (NeurIPS 2026) | `MATCH` | https://arxiv.org/abs/2610.41536 |
| 13 | Sun, W. et al. (2026) | Scaling Long-Horizon Agent via Context Folding | 7/7 저자·ICML 2026 PMLR 306 공식 제목·페이지(`pp. 116894–116910`) 완전 일치 *(참고: arXiv `2510.11967` 프리프린트 제목은 `Scaling Long-Horizon LLM Agent via Context-Folding`)* | `FIXED` (PMLR 306 공식 URL 보강 및 arXiv 제목 차이 명시) | https://proceedings.mlr.press/v306/sun26x.html |
| 14 | Wu, Y. et al. (2026) | ContextWeaver: Selective and Dependency-Structured Memory Construction for LLM Agents | 7/7 저자·제목 완전 일치 (`arXiv` 프리프린트) | `MATCH` | https://arxiv.org/abs/2604.23069 |
| 15 | Xiang, J. et al. (2026) | Spine: Compiling Subtask Trees into Structured Context for Long-Horizon Coding Agents | 4/4 저자·제목 완전 일치 (`arXiv` 프리프린트) | `MATCH` | https://arxiv.org/abs/2610.37224 |
| 16 | Pan, Z. et al. (2024) | LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression | 13/13 저자·제목·페이지(`pp. 963–981`) 완전 일치 (Findings of ACL 2024) | `MATCH` | https://doi.org/10.18653/v1/2024.findings-acl.57 |
| 17 | Liu, Z. et al. (2024) | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | 8/8 저자·제목·페이지(`pp. 32332–32344`) 완전 일치 (ICML 2024) | `MATCH` | https://proceedings.mlr.press/v235/liu24bz.html |
| 18 | Kim, J.-H. et al. (2025) | KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction | 6/6 저자·제목 완전 일치 (NeurIPS 2025 Oral) | `MATCH` | https://arxiv.org/abs/2505.23416 |
| 19 | Cai, Z. et al. (2025) | R-KV: Redundancy-aware KV Cache Compression for Reasoning Models | 14/14 저자·제목·페이지(`pp. 67839–67864`) 완전 일치 (NeurIPS 2025) | `MATCH` | https://doi.org/10.52202/085713-2038 |
| 20 | Ramachandran, A. et al. (2026) | ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models | 6/6 저자·제목 완전 일치 (ICLR 2026 Oral) | `MATCH` | https://arxiv.org/abs/2510.01290 |
| 21 | Zhou, X. et al. (2026) | RePro: Proof-Verified Benchmark Rewriting for Reliable Evaluation of LLM Mathematical Problem Solving | 9/9 저자·제목·페이지(`pp. 30112–30137`) 완전 일치 (EMNLP 2026) | `MATCH` | https://doi.org/10.18653/2026.emnlp-main.1322 |
| 22 | Azerbayev, Z. et al. (2023) | ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics | 6/6 저자·제목 완전 일치 (`arXiv` 프리프린트) | `MATCH` | https://arxiv.org/abs/2302.12433 |
| 23 | Dettmers, T. et al. (2023) | QLoRA: Efficient Finetuning of Quantized LLMs | 4/4 저자·제목·페이지(`pp. 10088–10115`) 완전 일치 (NeurIPS 2023) | `MATCH` | https://doi.org/10.52202/075280-0441 |
| 24 | McNemar, Q. (1947) | Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages | 저자·제목·권호(`12(2)`)·페이지(`153–157`) 완전 일치 | `MATCH` | https://doi.org/10.1007/BF02295996 |
| 25 | Wilcoxon, F. (1945) | Individual Comparisons by Ranking Methods | 저자·제목·권호(`1(6)`)·페이지(`80–83`) 완전 일치 | `MATCH` | https://doi.org/10.2307/3001968 |
| 26 | Efron, B., & Tibshirani, R. J. (1993) | An Introduction to the Bootstrap | 저자·제목·출판사(`Chapman & Hall/CRC`)·ISBN(`978-0-412-04231-7`) 일치 | `MATCH` | https://openlibrary.org/isbn/9780412042317 |
