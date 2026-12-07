# Primary-Source Citations Audit (`26/26 Verified`)

- **Audit Date**: 2026-12-07
- **BibTeX File**: [`docs/verified_references.bib`](verified_references.bib)
- **Verification Policy**: **Zero unverified citations.** Every author list, exact title, publication year, official venue/status (including Oral / Poster / Workshop / Preprint distinctions), arXiv ID, and proceedings/DOI URL was cross-checked directly against primary sources (`export.arxiv.org` Atom API, OpenReview, ACL Anthology, PMLR, ICLR/NeurIPS/ICML virtual/proceedings archives, and Springer LNCS).

---

## 1. Summary & Venue Verification Highlights

- **Total Curated Entries**: **26** (`VERIFIED`: **26**, `UNVERIFIED`: **0**)
- **Scope**: Focused bibliography aligned with text-level InfoTree graph reprompting, context folding, formal theorem proving in Lean 4, evaluation rigor, and the core KV-cache compression works motivating the Chapter 3 pivot.
- **Key Venue Clarifications Confirmed from Primary Records**:
  - **Orals**: `miniCTX` (**ICLR 2025 Oral**), `ThinKV` (**ICLR 2026 Oral**), `KVzip` (**NeurIPS 2025 Oral**).
  - **Main Conference Posters**: `APOLLO` (**NeurIPS 2025 Poster**), `Goedel-Prover-V2` (**ICLR 2026 Poster**), `DAPS` (**NeurIPS 2026 Poster**), `Context-Folding` (**ICML 2026 Poster**, PMLR 306:116894–116910), `R-KV` (**NeurIPS 2025 Poster**, Vol. 38).
  - **EMNLP 2026 Main vs. Findings**: `RePro` (`arXiv:2609.00062`) is confirmed in **EMNLP 2026 Main Conference** (`2026.emnlp-main.1322`, pp. 30112–30137), *not* Findings.
  - **Peer-Reviewed Workshops**: `CPL` (`arXiv:2509.14274`) was published in **NALOMA 2026 Workshop** (ACL Anthology `2026.naloma-1.5`, pp. 40–49); `Kimina Lean Server` (`arXiv:2504.21230`) was accepted at the **5th MATH-AI Workshop at NeurIPS 2025**.
  - **Preprint-Only Status (as of Dec 2026)**: `LeanGraphSearch` (`arXiv:2610.22339`), `ContextWeaver` (`arXiv:2604.23069`), and `Spine` (`arXiv:2610.37224`) are cited explicitly as **arXiv preprints** without claiming peer-reviewed conference publication.
  - **Legacy Errata Closed**: Prior draft errors (`sharma2026thinkv` $\to$ `ramachandran2026thinkv` ICLR 2026 Oral; `cai2025pyramidkv` $\to$ `arXiv:2406.02069` preprint) are permanently eliminated.

---

## 2. Complete 26-Entry Primary-Source Verification Table

### Group A — Formal Theorem Proving & Context Dependency (4)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 1 | `hu2025minictx` | Jiewen Hu, Thomas Zhu, Sean Welleck | miniCTX: Neural Theorem Proving with (Long-)Contexts | 2025 | **ICLR 2025 (Oral)** (`arXiv:2408.03350`) | [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b5ef7bcc702a0232b4f1aea2523d0d2-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2408.03350) | `VERIFIED` |
| 2 | `ospanov2025apollo` | Azim Ospanov, Farzan Farnia, Roozbeh Yousefzadeh | APOLLO: Automated LLM and Lean Collaboration for Advanced Formal Reasoning | 2025 | **NeurIPS 2025 (Poster)** (`arXiv:2505.05758`) | [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b77109ad4dd4ba82d07cacd4b24207e-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2505.05758) | `VERIFIED` |
| 3 | `lin2026goedelproverv2` | Yong Lin, Shange Tang, Bohan Lyu, Ziran Yang, Jui-Hui Chung, Haoyu Zhao, Lai Jiang, Yihan Geng, Jiawei Ge, Jingruo Sun, Jiayun Wu, Jiri Gesi, Ximing Lu, David Acuna, Kaiyu Yang, Hongzhou Lin, Yejin Choi, Danqi Chen, Sanjeev Arora, Chi Jin | Goedel-Prover-V2: Scaling Formal Theorem Proving with Scaffolded Data Synthesis and Self-Correction | 2026 | **ICLR 2026 (Poster)** (`arXiv:2508.03613`) | [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/13e8be77982beb73d7ed0bbf122f9f3c-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2508.03613) | `VERIFIED` |
| 4 | `kasaura2026cpl` | Kazumi Kasaura, Naoto Onda, Yuta Oriike, Masaya Taniguchi, Akiyoshi Sannai, Sho Sonoda | Discovering New Theorems via LLMs with In-Context Proof Learning in Lean | 2026 | **NALOMA 2026 Workshop**, pp. 40–49 (`arXiv:2509.14274`) | [ACL Anthology](https://aclanthology.org/2026.naloma-1.5/) · [arXiv](https://arxiv.org/abs/2509.14274) | `VERIFIED` |

### Group B — Lean 4 Graphs & Verification Infrastructure (4)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 5 | `dossantos2025kimina` | Marco Dos Santos, Hugues de Saxcé, Haiming Wang, Ran Wang, Mantas Baksys, Mert Unsal, Junqi Liu, Zhengying Liu, Jia Li | Kimina Lean Server: A High-Performance Lean Server for Large-Scale Verification | 2025 | **5th MATH-AI Workshop at NeurIPS 2025** (`arXiv:2504.21230`) | [NeurIPS Virtual](https://neurips.cc/virtual/2025/131063) · [arXiv](https://arxiv.org/abs/2504.21230) | `VERIFIED` |
| 6 | `aniva2025pantograph` | Leni Aniva, Chuyue Sun, Brando Miranda, Clark Barrett, Sanmi Koyejo | Pantograph: A Machine-to-Machine Interaction Interface for Advanced Theorem Proving, High Level Reasoning, and Data Extraction in Lean 4 | 2025 | **TACAS 2025**, LNCS 15696, pp. 104–123 (`arXiv:2410.16429`) | `DOI:10.1007/978-3-031-90643-5_6` · [arXiv](https://arxiv.org/abs/2410.16429) | `VERIFIED` |
| 7 | `xu2026leangraphsearch` | Yihan Xu, Jia-Chen Gu, Junyi Zhang, Di Wu, Haikang Deng, Po-Nien Kung, Kai-Wei Chang, Amit Sahai, Wei Wang, Nanyun Peng | Lean Graph Search for Formal Theorem Proving | 2026 | **arXiv preprint** (`arXiv:2610.22339`, Oct 2026) | [arXiv](https://arxiv.org/abs/2610.22339) | `VERIFIED` |
| 8 | `chen2026daps` | Zixuan Chen, Wenyuan Jiang, Junling Wang, Mrinmaya Sachan, Yinya Huang | DAPS: Dependency-Aware Premise Selection for LLM Theorem Proving | 2026 | **NeurIPS 2026 (Poster)** (`arXiv:2610.41536`) | [NeurIPS Virtual](https://neurips.cc/virtual/2026/poster/148819) · [arXiv](https://arxiv.org/abs/2610.41536) | `VERIFIED` |

### Group C — Context Folding & Prompt Compression (4)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 9 | `sun2026contextfolding` | Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, Jiecao Chen | Scaling Long-Horizon Agent via Context Folding *(arXiv: Scaling Long-Horizon LLM Agent via Context-Folding)* | 2026 | **ICML 2026 (Poster)**, PMLR 306:116894–116910 (`arXiv:2510.11967`) | [PMLR](https://proceedings.mlr.press/v306/sun26x.html) · [arXiv](https://arxiv.org/abs/2510.11967) | `VERIFIED` |
| 10 | `wu2026contextweaver` | Yating Wu, Yuhao Zhang, Sayan Ghosh, Sourya Basu, Anoop Deoras, Jun Huan, Gaurav Gupta | ContextWeaver: Selective and Dependency-Structured Memory Construction for LLM Agents | 2026 | **arXiv preprint** (`arXiv:2604.23069`, Apr/Oct 2026) | [arXiv](https://arxiv.org/abs/2604.23069) | `VERIFIED` |
| 11 | `xiang2026spine` | Jiahong Xiang, Kunqiu Chen, Lingming Zhang, Yuqun Zhang | Spine: Compiling Subtask Trees into Structured Context for Long-Horizon Coding Agents | 2026 | **arXiv preprint** (`arXiv:2610.37224`, Oct 2026) | [arXiv](https://arxiv.org/abs/2610.37224) | `VERIFIED` |
| 12 | `pan2024llmlingua2` | Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang, Menglin Xia, Xufang Luo, Jue Zhang, Qingwei Lin, Victor Rühle, Yuqing Yang, Chin-Yew Lin, H. Vicky Zhao, Lili Qiu, Dongmei Zhang | LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression | 2024 | **Findings of ACL 2024**, pp. 963–981 (`arXiv:2403.12968`) | `DOI:10.18653/v1/2024.findings-acl.57` · [ACL](https://aclanthology.org/2024.findings-acl.57/) | `VERIFIED` |

### Group D — Data Contamination & Evaluation Rigor (1)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 13 | `zhou2026repro` | Xiyuan Zhou, Zhuoqi Li, Xinlei Wang, Yirui He, Yuhao Wu, Yuheng Cheng, Yan Xu, Junhua Zhao, Jinjin Gu | RePro: Proof-Verified Benchmark Rewriting for Reliable Evaluation of LLM Mathematical Problem Solving | 2026 | **EMNLP 2026 (Main Conference)**, pp. 30112–30137 (`arXiv:2609.00062`) | `DOI:10.18653/2026.emnlp-main.1322` · [ACL](https://aclanthology.org/2026.emnlp-main.1322/) | `VERIFIED` |

### Group E — Chapter 3 Pivot-Evidence KV-Cache Compression Core (4)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 14 | `ramachandran2026thinkv` | Akshat Ramachandran, Marina Neseem, Charbel Sakr, Rangharajan Venkatesan, Brucek Khailany, Tushar Krishna | ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models | 2026 | **ICLR 2026 (Oral)** (`arXiv:2510.01290`) | [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2b502c3629beadda06311386d2c6f73-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2510.01290) | `VERIFIED` |
| 15 | `kim2025kvzip` | Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song | KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction | 2025 | **NeurIPS 2025 (Oral)** (`arXiv:2505.23416`) | [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2505.23416) | `VERIFIED` |
| 16 | `cai2025rkv` | Zefan Cai, Wen Xiao, Hanshi Sun, Cheng Luo, Yikai Zhang, Ke Wan, Yucheng Li, Yeyang Zhou, Li-Wen Chang, Jiuxiang Gu, Zhen Dong, Anima Anandkumar, Abedelkadir Asi, Junjie Hu | R-KV: Redundancy-aware KV Cache Compression for Reasoning Models | 2025 | **NeurIPS 2025 (Poster)**, Vol. 38 (`arXiv:2505.24133`) | `DOI:10.52202/085713-2038` · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/57e0358aed314784cad14a26e1eba642-Abstract-Conference.html) | `VERIFIED` |
| 17 | `liu2024kivi` | Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | 2024 | **ICML 2024**, PMLR 235:32332–32344 (`arXiv:2402.02750`) | [PMLR](https://proceedings.mlr.press/v235/liu24bz.html) · [arXiv](https://arxiv.org/abs/2402.02750) | `VERIFIED` |

### Group F — Foundational Lean 4, Datasets, Quantization & Statistics (9)
| # | BibTeX Key | Exact Authors | Exact Title | Year | Verified Venue / Status | Primary Source URL / DOI | Status |
|---|---|---|---|---:|---|---|---|
| 18 | `demoura2021lean4` | Leonardo de Moura, Sebastian Ullrich | The Lean 4 Theorem Prover and Programming Language | 2021 | **CADE-28**, LNCS 12699, pp. 625–635 | `DOI:10.1007/978-3-030-79876-5_37` | `VERIFIED` |
| 19 | `mathlib2020` | The mathlib Community | The Lean Mathematical Library | 2020 | **CPP 2020**, ACM, pp. 367–381 (`arXiv:1910.09336`) | `DOI:10.1145/3372885.3373824` | `VERIFIED` |
| 20 | `azerbayev2023proofnet` | Zhangir Azerbayev, Bartosz Piotrowski, Hailey Schoelkopf, Edward W. Ayers, Dragomir Radev, Jeremy Avigad | ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics | 2023 | **arXiv preprint** (`arXiv:2302.12433`) | [arXiv](https://arxiv.org/abs/2302.12433) | `VERIFIED` |
| 21 | `wang2025kiminaprover` | Haiming Wang, Mert Unsal, Xiaohan Lin, Mantas Baksys, Junqi Liu, Marco Dos Santos, Flood Sung, Marina Vinyes, Zhenzhe Ying, Zekai Zhu, Jianqiao Lu, Hugues de Saxcé, Bolton Bailey, Chendong Song, Chenjun Xiao, Dehao Zhang, Ebony Zhang, Frederick Pu, Han Zhu, Jiawei Liu, Jonas Bayer, Julien Michel, Longhui Yu, Léo Dreyfus-Schmidt, Lewis Tunstall, Luigi Pagani, Moreira Machado, Pauline Bourigault, Ran Wang, Stanislas Polu, Thibaut Barroyer, Wen-Ding Li, Yazhe Niu, Yann Fleureau, Yangyang Hu, Zhouliang Yu, Zihan Wang, Zhilin Yang, Zhengying Liu, Jia Li | Kimina-Prover Preview: Towards Large Formal Reasoning Models with Reinforcement Learning | 2025 | **arXiv preprint** (`arXiv:2504.11354`, NuminaMath-LEAN source) | [arXiv](https://arxiv.org/abs/2504.11354) | `VERIFIED` |
| 22 | `xin2025deepseekproverv15` | Huajian Xin, Z. Z. Ren, Junxiao Song, Zhihong Shao, Wanjia Zhao, Haocheng Wang, Bo Liu, Liyue Zhang, Xuan Lu, Qiushi Du, Wenjun Gao, Haowei Zhang, Qihao Zhu, Dejian Yang, Zhibin Gou, Z. F. Wu, Fuli Luo, Chong Ruan | DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search | 2025 | **ICLR 2025** (`arXiv:2408.08152`) | [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b3b55c366d641c07180c40e4f978f311-Abstract-Conference.html) | `VERIFIED` |
| 23 | `dettmers2023qlora` | Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer | QLoRA: Efficient Finetuning of Quantized LLMs | 2023 | **NeurIPS 2023**, Vol. 36, pp. 10088–10115 (`arXiv:2305.14314`) | `DOI:10.52202/075280-0441` | `VERIFIED` |
| 24 | `wilcoxon1945individual` | Frank Wilcoxon | Individual Comparisons by Ranking Methods | 1945 | **Biometrics Bulletin**, Vol. 1, No. 6, pp. 80–83 | `DOI:10.2307/3001968` | `VERIFIED` |
| 25 | `efron1993bootstrap` | Bradley Efron, Robert J. Tibshirani | An Introduction to the Bootstrap | 1993 | **Chapman & Hall/CRC**, New York | `ISBN:978-0-412-04231-7` | `VERIFIED` |
| 26 | `mcnemar1947note` | Quinn McNemar | Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages | 1947 | **Psychometrika**, Vol. 12, No. 2, pp. 153–157 | `DOI:10.1007/BF02295996` | `VERIFIED` |

---

## 3. Verified Model & Dataset Provenance (HuggingFace Hub)

- **Main Prover Backbone**: [`Goedel-LM/Goedel-Prover-V2-8B`](https://hf.co/Goedel-LM/Goedel-Prover-V2-8B) (`qwen3`, 8,190.7M params, Apache-2.0, `arXiv:2508.03613`).
- **Temporally Uncontaminated Pivot-Audit Backbone**: [`deepseek-ai/DeepSeek-Prover-V1.5-RL`](https://hf.co/deepseek-ai/DeepSeek-Prover-V1.5-RL) (`llama`, 6,910.4M params, `arXiv:2408.08152`).
- **Primary Evaluation Dataset**: [`project-numina/NuminaMath-LEAN`](https://hf.co/datasets/project-numina/NuminaMath-LEAN) (104.2K rows, Apache-2.0, `arXiv:2504.11354`) + [`ProofNet`](https://arxiv.org/abs/2302.12433) test probe (`N=20`).
