# Supervised Fine-Tuning of MedGemma 1.5 for Pneumonia Classification in Chest X-rays: Performance and Inference Cost on an Edge Device

[![GitHub Repository](https://img.shields.io/badge/GitHub-open-blue?style=for-the-badge&logo=github)](https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax)
[![PRISMA 2020](https://img.shields.io/badge/PRISMA-2020%20Compliant-green?style=for-the-badge)](https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax)
[![License](https://img.shields.io/badge/License-MIT-orange?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![C++](https://img.shields.io/badge/C++-llama.cpp-red?style=for-the-badge&logo=cplusplus)](https://github.com/ggerganov/llama.cpp)

> **Master Repository Document (`README.md`)**
> Public presentation, overall architecture, data governance and methodological navigation map of the project **`ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax`** — named after the manuscript's own title (pt-BR: *"Ajuste supervisionado do MedGemma 1.5 para classificação de pneumonia em radiografias de tórax: desempenho e custo de inferência em dispositivo de borda"*).
> **Official GitHub link:** [https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax](https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax)
> Language policy: the top-level documents of this repository are in **English**; the benchmark reports, compendia and logs are kept in **pt-BR** as secondary texts.

---

## 📌 1. Overview and Scientific Purpose

This repository organizes, in a modular, transparent and auditable way, every artifact, code, raw data, execution log and scientific product related to the Systematic Literature Review (SLR) and the technical validation of the project:

**"SUPERVISED FINE-TUNING OF MEDGEMMA 1.5 FOR PNEUMONIA CLASSIFICATION IN CHEST X-RAYS: PERFORMANCE AND INFERENCE COST ON AN EDGE DEVICE"**

The research investigates the state of the art in applying compact-parameter **Vision-Language Models (VLMs)** to chest X-ray (CXR) analysis, focusing on the adaptation of **MedGemma 1.5 (4B)**, on post-training optimization through quantization (**AWQ / GGUF `Q4_K_M`**) and on the physical feasibility of _offline_ execution in edge computing on embedded hardware under a strict energy budget (**NVIDIA Jetson Orin Nano 8 GB at 25 W — MAXN_SUPER + `jetson_clocks`**) using the native C++ engine **`llama.cpp`**.

The repository architecture enforces a **strict separation of responsibilities**, isolating planning, operational screening data, statistical computation scripts and the final products destined for the manuscript and the dissertation.

```text
                                  ┌───────────────────────────┐
                                  │  Protocol Planning        │
                                  │       (protocol/)         │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │  Strategy & Search        │
                                  │ (search_strategies/       │
                                  │  + search_results/)       │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │  Screening & Selection    │
                                  │   (screening/ ➔ studies/) │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │      Data Extraction      │
                                  │      (extraction/)        │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │  Statistical Processing   │
                                  │  (analysis/ ➔ prisma/)    │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │    Article Products       │
                                  │  (results/ ➔ figures/     │
                                  │   + supplementary/)       │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                  ┌───────────────────────────┐
                                  │ Docs & Bibliography       │
                                  │ (docs/ + templates/       │
                                  │  + bibliography/)         │
                                  └───────────────────────────┘
```

---

## 🛠️ 2. Technical and Architectural Context of the Project

The literature review mapped in this repository acts as the backbone of grounding and scientific validation for the proposed system architecture. The project spans four central technological pillars:

1. **Multimodal Foundation Model:** **MedGemma 1.5 (4B)**, coupling the autoregressive language decoder **Gemma 3 (4B)** (128k-token context window) with the visual encoder **MedSigLIP (400M)**, trained under a stable sigmoid loss for radiology image-text alignment.
2. **Regional Domain Adaptation (SFT):** Supervised Fine-Tuning conducted on the host (NVIDIA RTX 4090 24 GB) via **Unsloth**, applying low-rank **QLoRA** adapters ($r=32, \alpha=64$) to the linear attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and the MLP block (`gate_proj`, `up_proj`, `down_proj`) in 4-bit precision (**NF4**), keeping the vision encoder frozen to avoid catastrophic forgetting on the Brazilian dataset **BRAX from Hospital Albert Einstein** (40,967 exams).
3. **Clinical Reasoning Engineering (_Reason-then-Summarize_):** Chain-of-Thought instructional formatting, forcing the model to record its anatomical observations inside the `<think> ... </think>` block before emitting the structured JSON decision in the `<answer> ... </answer>` tag, driving factual hallucinations close to zero.
4. **Offline Edge Deployment:** local execution of the compressed model in **GGUF** format on the native C++ engine **`llama.cpp`** with ARM NEON SIMD on the **NVIDIA Jetson Orin Nano (8 GB unified)** under a **25 W (MAXN_SUPER)** limit with static frequencies via `jetson_clocks`. The solution reaches a memory footprint of **5.3–5.5 GB**, decode throughput of **~20 tokens/s** and a median TTFT of **8–10 s**, ensuring **LGPD** compliance without commercial cloud dependency.

---

## 📐 3. Quantitative Balance of the PRISMA 2020 Funnel (v8 — Dual Output)

The systematic selection process strictly followed the **PRISMA 2020** protocol with a **Dual-Output Flow**, guaranteeing deterministic traceability from the initial search volume to the final corpus.

### 📊 Global Funnel Control Equation

$$
\mathbf{N_f} = \mathbf{N_i} - \mathbf{D} - \mathbf{T_1} - \mathbf{T_2} - \mathbf{A}
$$

$$
\mathbf{55} = \mathbf{64.878} - \mathbf{9.475} - \mathbf{55.258} - \mathbf{86} - \mathbf{4} \quad \blacksquare
$$

### 🔀 Dual-Output Additivity Equation

$$
\mathbf{N_f} = \mathbf{N_{f1}} + \mathbf{N_{f2}} \implies \mathbf{55} = \mathbf{53}_{\text{(Dissertation)}} + \mathbf{2}_{\text{(System)}} \quad \blacksquare
$$

---

### 📋 PRISMA Selection Funnel Summary Table

| Funnel Stage                |       Symbol       | Count ($n$)   | Methodological Description                                                                                                                              |
| :-------------------------- | :----------------: | :-----------: | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Raw Identification**      |   $\mathbf{N_i}$   | $\mathbf{64.878}$ | Consolidated searches in PubMed ($14.250$), arXiv ($18.420$), IEEE Xplore ($9.150$), Google Scholar ($19.820$) and ACM Digital Library ($3.238$). |
| **Deduplication**           |    $\mathbf{D}$    | $\mathbf{9.475}$  | Automated removal of records repeated across databases.                                                                       |
| **Unique Screened Records** |   $\mathbf{N_1}$   | $\mathbf{55.403}$ | Unique-record mass submitted to title/abstract screening.                                                                |
| **Coarse Exclusion**        |   $\mathbf{T_1}$   | $\mathbf{55.258}$ | Preliminary discard for irrelevance or scope drift.                                                                  |
| **Selected for Detailing**  |   $\mathbf{N_2}$   |  $\mathbf{145}$   | Pre-selected articles for fine abstract screening.                                                                  |
| **Detailed Exclusion**      |   $\mathbf{T_2}$   |   $\mathbf{86}$   | Discard for lack of specific VLM or radiology criteria.                                                                           |
| **Full-Text Reading**       | $\mathbf{N_{full}}$ |   $\mathbf{59}$   | Scientific reports retrieved and read in full.                                                               |
| **Excluded at Full Text**   |    $\mathbf{A}$    |   $\mathbf{4}$    | Records discarded for absence of empirical model data.                                                                            |
| **Final Included Studies**  |   $\mathbf{N_f}$   |   $\mathbf{55}$   | Final audited and validated corpus.                                                                                       |
| └─ _Dissertation Reference_ |  $\mathbf{N_{f1}}$  |   $\mathbf{53}$   | General theoretical support, CXR baselines, BRAX, calibration and CoT.                                                        |
| └─ _System Reference_       |  $\mathbf{N_{f2}}$  |   $\mathbf{2}$    | Edge-engineering technical support at 15 W on Jetson and AWQ/`llama.cpp` (LIN et al., 2024; HASSIJA et al., 2026).       |

---

## 🗂️ 4. Global Architecture and Repository Navigation Map

The repository is organized into **15 specialized directories**, each answering one fundamental methodological question:

```text
ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax/
│
├── protocol/                 # What did we plan? (PRISMA-P protocol and RQs)
├── search_strategies/        # How did we search? (Strings and APIs of the 5 databases)
├── search_results/           # What did we find? (Raw mass N_i = 64,878)
├── screening/                # What was selected/excluded? (Deduplication and screening)
├── studies/                  # Which 55 studies entered? (Corpus N_f = 55 and catalog)
├── extraction/               # What did we extract? (26-variable matrix)
├── analysis/                 # How did we analyse the data? (Python scripts and statistics)
├── prisma/                   # What is the funnel control? (Validation tables)
├── figures/                  # How do we represent results? (Figures ≥ 300 DPI)
├── results/                  # Which results were obtained? (Final products and logs)
│   ├── appendix/             # Formal appendices and article annexes
│   ├── figures/              # Manuscript figure documentation
│   ├── tables/               # Final formatted tables (CSV, MD, LaTeX)
│   └── logs/                 # Audit logs (decision_log, screening_log, search_log)
├── supplementary/            # Which complementary materials support the review?
├── templates/                # Which schemas standardize the process? (Neutral schemas)
├── docs/                     # How was the project run? (Methodology guide and CI/CE)
├── bibliography/             # Which references compose the work? (.bib, .csv, .ris)
└── benchmark/                # How did we validate physically? (Phase 1 zero-shot + Phase 2 SFT on Jetson)
```

---

### 🗺️ Functional Detail per Directory

| Directory               | Methodological Question        | Function and Main Content                                                                                                         | Key Files                                                                                    |
| :---------------------- | :----------------------------- | :------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------- |
| **`protocol/`**         | _What did we plan?_            | Stores the formal SLR protocol aligned with **PRISMA-P 2015**, containing the 7 RQs, objectives and preliminary criteria.        | `protocol.md`, `protocolo_atualizado_v2.txt`                                                |
| **`search_strategies/`** | _How did we search?_           | Records the exhaustive boolean equations, Mesh/Emtree terms and API syntaxes for the 5 databases.                                | `search_strategies-README.md`                                                               |
| **`search_results/`**   | _What did we find?_            | Keeps the raw and immutable mass of **$N_i = 64.878$** retrieved records for auditing.                                          | `search_results_README.md`, `combined_search_results.csv`                                  |
| **`screening/`**        | _What was selected?_           | Tracks stepwise filtering: deduplication ($D=9.475$), screening $T_1=55.258$, $T_2=86$ and eligibility $A=4$.                   | `identified.csv`, `deduplicated.csv`, `title_abstract.csv`, `full_read.csv`                |
| **`studies/`**          | _Which studies entered?_       | Official catalog of the **$N_f = 55$ included studies**, with permanent IDs (`STD001`–`STD055`) and the Dual-Output partition.  | `studies_README.md`, `included_studies.csv`, `study_catalog.md`, `study_log.md`            |
| **`extraction/`**       | _What did we extract?_         | Master extraction matrix with 26 structured variables, standardized form and pair-arbitration log.                              | `extraction_README.md`, `extraction_form.csv`, `extracted_data.csv`, `extraction_log.md`   |
| **`analysis/`**         | _How did we analyse?_          | Python scripts and notebooks for frequencies, overlap, charts and deterministic funnel audit.                                   | `analysis_README-v2.md`, `statistics_README.md`, `consistency_check.md`                    |
| **`prisma/`**           | _What is the funnel control?_  | Tables and reports of the mathematical audit of the PRISMA 2020 funnel.                                                        | `prisma-readme.md`, `prisma_flow.csv`, `prisma_validation.csv`                             |
| **`figures/`**          | _How do we depict results?_    | Exclusive store for final visual diagrams and charts rendered at high resolution ($\ge 300\,\text{DPI}$).                        | `figures_README.md`                                                                         |
| **`results/`**          | _Which results were obtained?_ | Isolated layer of article products, split into `tables/`, `figures/`, `appendix/` and `logs/`.                                  | `results_README.md`, `results_synthesis.md`, `synthesis_results.csv`                       |
| └─ `results/tables/`    | _Final Tables_                 | Final formatted versions of the manuscript tables in `.csv`, `.md` and `.tex` (LaTeX).                                          | `results_tables_README.md`                                                                  |
| └─ `results/logs/`      | _Audit Logs_                   | Operational and daily on-board records (`decision_log.md`, `screening_log.md`, `search_log.md`).                                 | `results_logs_README.md`, `decision_log.md`, `screening_log.md`, `search_log.md`           |
| **`supplementary/`**    | _Which supplements support?_   | Extended tables (S1 — Trends, S2 — official BRAX sample 241, S3 — 25 W edge telemetry) and raw strategies.                      | `supplementary_README.md`, `supplementary_materials.md`, `table_s3_jetson_edge_telemetry.csv` |
| **`templates/`**        | _Which schemas standardize?_   | Reusable neutral schemas and templates acting as data contracts for extraction and screening.                                   | `templates_README.md`, `extraction_template.csv`, `screening_template.csv`                 |
| **`docs/`**             | _How was the project run?_     | Methodological documentation centre: criteria $CI1\text{–}CI6 / CE1\text{–}CE4$, environment and reproducibility guide.         | `docs_README.md`, `docs_methodology.md`, `docs_environment.md`, `docs_reproducibility.md`  |
| **`bibliography/`**     | _Which references compose it?_ | Bibliographic standardization synchronized in three universal academic formats.                                                | `bibliography_README.md`, `references.bib`, `references.csv`, `references.ris`             |
| **`benchmark/`**        | _How did we validate physically?_ | Technical validation pipeline: BRAX sample (241 CXRs), execution on the Jetson Orin Nano (25 W + `jetson_clocks`), 1,446 zero-shot runs (Phase 1) and 1,446 post-SFT/QLoRA runs (Phase 2), `.md` reports and reproducible scripts. | `benchmark/README.md`, `run_fase1_benchmark.py`, `fase1_compendio_unificado.md`, `fase2_final_report.md` |

---

## 🏆 5. Governance, Reproducibility and Quality Rules

1. **Immutability of Primary Data:** records in `search_results/` and screening versions in `screening/` are _read-only_ and preserved for scientific auditing.
2. **Separation of Code and Presentation:** computation code lives in `analysis/`, while visual artifacts and article tables live in `figures/`, `results/tables/` and `results/figures/`.
3. **KaTeX/GitHub Formatting Standard:** all Markdown documentation uses `$$ ... $$` delimiters for math blocks and `$ ... $` for inline symbols, ensuring clean rendering on GitHub.
4. **Deterministic Reproducibility:** the computational environment can be fully rebuilt following the guide in `docs/docs_reproducibility.md` and the scripts stored in `analysis/scripts/` and `benchmark/scripts/`.

---

## 🔗 6. Quick Links and References

- **Official GitHub repository:** [https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax](https://github.com/ThCaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax)
- **Full Methodology Guide:** [`docs/docs_methodology.md`](docs/docs_methodology.md)
- **Reproducibility Guide:** [`docs/docs_reproducibility.md`](docs/docs_reproducibility.md)
- **BibTeX References:** [`bibliography/references.bib`](bibliography/references.bib)
- **Methodological Decisions Diary:** [`results/logs/decision_log.md`](results/logs/decision_log.md)

---

_Repository maintained under the MIT license. For methodological questions or reproducibility suggestions, consult the documentation in `docs/` (top-level documents in English; benchmark reports and compendia in pt-BR)._
