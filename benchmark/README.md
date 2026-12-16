# Validação Técnica — Benchmark Fase 1 e Fase 2 (`benchmark/`)

**Fase 1 (zero-shot):** benchmark completo de **MedGemma 1.5 4B em pneumonia (raio-X de tórax, BRAX v1.1.0)** executado no **NVIDIA Jetson Orin Nano Super 8 GB** sob **25 W (MAXN_SUPER) com `jetson_clocks`** (frequências estáticas, DVFS suprimido), usando `llama.cpp` **`llama-cli`** (build b12842, commit `a43d06ef9`).

**Fase 2 (SFT/QLoRA + reavaliação):** fine-tuning supervisionado no host (RTX 4090) com labels por proxy BRAX — 19.480 exemplos de treino (3,0:1 neg:pos) / 3.668 de validação, 3.654 steps em 3h26m — e reavaliação do **mesmo teste de 241 imagens** no mesmo edge com o runner byte-idêntico, nas quantizações `Q4_K_M` e `UD-equiv Q4_K_XL` exportadas com a receita da Fase 1.

> Parte da **validação técnica** do repositório (pilar "Sistema"); a RSL PRISMA 2020 vive nas pastas `protocol/` → `search_results/` → `screening/` → `analysis/` → `prisma/`.

---

## 1. O que foi executado

| Item | Valor |
| :--- | :--- |
| Amostra oficial | 241 CXRs (201 positivos / 40 negativos; 121 pacientes; razão 5,025:1; seed 3407) |
| Variantes testadas | GGUF `Q4_K_M` (2,49 GB) e UD-`Q4_K_XL` (2,54 GB) + `mmproj-F16` (851 MB) |
| Protocolo | 3 rodadas por imagem (`--temp 0.0`), `-c 4096 -n 2048 -ngl 99`, `--single-turn --perf --no-display-prompt` |
| Votação | maioria simples ≥ 2/3; discordância/JSON inválido → ABSTENÇÃO (penalizada: FN p/ positivos, FP p/ negativos) |
| Telemetria | `tegrastats` a 200 ms: TJ/GPU/CPU, VDD_IN, memória unificada, frequência GPU |
| Volume total | 1.446 runs (723 por variante) · 0 truncamentos · Jaccard semântico 1,000 |
| Resultados | Q4_K_M 51,45% acurácia (7,77 h / 438 kJ) · UD 49,79% (5,80 h / 294 kJ) · McNemar pareado p = 1,000 |

## 1b. Fase 2 — o que foi executado

| Item | Valor |
| :--- | :--- |
| Treino | QLoRA r=32/α=64 NF4 · 7 módulos de texto · bf16 · lr 2e-4 cosine · 3 epochs · seed 3407 · response-only loss (host, RTX 4090) |
| Checkpoint | epoch 3 (eval_loss 0,018073) ≡ `adapter_final`; confirmação por F1 em 500 imagens de validação (gate APPROVED) |
| Export | merge 16-bit → `convert_hf_to_gguf.py --outtype f16` + `--mmproj` → `Q4_K_M` (receita Fase 1) e `UD-equiv Q4_K_XL` (mapa de 444 tensores, remaps declarados) |
| Avaliação | mesmo runner byte-idêntico · 241 imagens × 3 rodadas × 2 variantes = 1.446 runs · 0 erros · 3h58 + 3h22 |
| Resultados | Q4_K_M **65,15%** (sens 72,14%) · UD-equiv **72,61%** (sens 84,08%) · 0 abstenções · 100% unânime/JSON válido/alinhamento clínico · energia −61%/−48% vs Fase 1 |
| McNemar | zero-shot→SFT: p = 0,0027 (Q4) e 4,3×10⁻⁶ (UD) · Q4 vs UD pós-SFT: p = 0,0021 (UD superior) |
| Referência | regra constante positiva (artigo §4.2.1): acc 83,40% / macro-F1 45,48% — as variantes SFT superam a constante em macro-F1 (+4,40 e +4,04 p.p.); em acurácia, a constante supera as quatro configurações |

## 2. Estrutura

```text
benchmark/
├── README.md                  # este guia
├── manifests/
│   ├── fase1_test_manifest.csv        # teste oficial (241 linhas)
│   ├── excluded_patient_ids.txt       # blacklist de 402 PatientIDs (Fase 2 SFT)
│   ├── dataset_audit_summary.json     # auditoria BRAX 325 GB, seed, proporção
│   ├── fase2_train/val_manifest.csv   # dataset supervisionado (19.480 / 3.668)
│   ├── fase2_examples_*.jsonl         # exemplos de treino/validação (Git LFS)
│   └── fase2_dataset_audit_summary.json  # gates + funil (40.967 → 37.057)
├── scripts/                   # pipeline reprodutível (Fase 1 + Fase 2, 26 arquivos)
│   ├── build_fase1_dataset.py         # Fase 1: amostra a partir do BRAX
│   ├── run_fase1_benchmark.py         # motor do benchmark (pty + parser v2) — Fase 1 e reavaliação Fase 2
│   ├── rerun_jetson_pair.sh / rerun_jetson_ud_only.sh / watch_progress.sh   # Fase 1: launchers
│   ├── build_fase2_dataset.py / build_fase2_examples.py     # Fase 2: dataset + JSONL
│   ├── train_fase2_sft.py / smoke_test_stage3.py / check_stage3_multimodal_path.py  # QLoRA (est. 3)
│   ├── confirm_checkpoint_f1.py / run_fase2_confirm_chain.sh  # confirmação por F1 (est. 3b)
│   ├── merge_adapter.py / derive_ud_recipe.py / export_fase2_gguf.sh  # exportação GGUF (est. 4)
│   ├── run_fase2_jetson_pair.sh / watch_progress_fase2.sh    # reavaliação no edge (est. 5)
│   ├── build_fase2_final_report.py / build_fase2_reference_baselines.py
│   ├── check_fase2_partition_disjoint.py / build_fase2_unified_report.py  # análise (est. 6)
│   └── build_*_report.py / build_compendio.py / build_training_report.py  # geradores
└── reports/
    ├── fase1_compendio_unificado.pdf  # ⭐ compêndio único (12 seções)
    ├── fase1_dataset_report.pdf       # preparação da amostra
    ├── fase1_operational_report.pdf   # engenharia operacional
    ├── fase1_final_report.pdf         # resultados + McNemar (Fase 1)
    ├── fase2_final_report.pdf         # resultados + 3 McNemar (Fase 2, pós-SFT)
    ├── relatorio_unificado_fase2.md    # ⭐ compêndio único da Fase 2 (est. 0–6)
    ├── relatorio_treinamento_fase2_sft.md / .pdf   # relatório completo do SFT (est. 0–4)
    ├── fig_perda_lr_fase2.png         # curva de loss/LR do treino
    └── relatorio_tecnico_benchmark_fase1.md
```

Fase 2 — artefatos: `results/tables/table_fase2_overall_metrics_*.csv`, `table_fase2_paired_comparison.csv`, `table_fase2_mcnemar.csv` e `table_fase2_reference_baselines.csv` (regra constante, §4.2.1 do artigo); `results/statistics/fase2_predictions_*.csv`; zips `jetson_q4_k_m_fase2.zip`, `jetson_ud_q4_k_xl_fase2.zip` e `fase2_sft_training.zip` (treino + confirmação) em `results/appendix/` (Git LFS); **1ª versão do artigo** em `results/appendix/MedGemma_SBC_14.12.2026.pdf`. Geradores: `build_fase2_final_report.py` (PDF), `build_fase2_unified_report.py` (compêndio MD), `build_fase2_reference_baselines.py` e `check_fase2_partition_disjoint.py` (auditoria).

Os dados brutos das execuções (raw_runs, consolidated, tegrastats, sumários) estão em `results/tables/`, `results/statistics/` e `results/appendix/` (zips `jetson_*.zip` com as pastas completas, via Git LFS).

## 3. Como reproduzir

Pré-requisitos: BRAX v1.1.0 local (~325 GB), `llama.cpp` build ≥ b12842 com `llama-cli`, Python 3.12, `reportlab` (geração dos PDFs).

```bash
# 1. Construir a amostra oficial (seed 3407) a partir do BRAX
python3 benchmark/scripts/build_fase1_dataset.py

# 2. Executar o benchmark (example: Jetson, Q4_K_M)
python3 benchmark/scripts/run_fase1_benchmark.py \
  --bench-dir . --result-subdir jetson_q4_k_m \
  --model-label "llama.cpp Q4_K_M" --backend llama_cpp --platform jetson \
  --llama-bin /path/to/llama-cli \
  --model /path/to/medgemma-1.5-4b-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-medgemma-1.5-4b-F16.gguf

# 3. Regenerar os relatórios
python3 benchmark/scripts/build_compendio.py

# 4. Regenerar o relatório final da Fase 2 (lê os artefatos da reavaliação pós-SFT)
python3 benchmark/scripts/build_fase2_final_report.py

# 5. Regenerar o compêndio unificado da Fase 2 (stdlib; grava em ~/benchmarks/medgemma_fase2_base/reports/)
python3 benchmark/scripts/build_fase2_unified_report.py
```

Notas de engenharia determinísticas (captura via `pty.fork()` porque o `llama-cli` escreve ao `/dev/tty`; rodapé `--perf` para prefill/decode; parser clínico com fallback sem tags `<answer>`, flag `answer_tag_present`) estão documentadas no §4 do compêndio e no relatório operacional.

## 4. Imagens do teste (dataset restrito — referenciadas, não redistribuídas)

O BRAX v1.1.0 é de **acesso restrito** no PhysioNet (credenciamento/termos do dataset), portanto as 241 PNGs do teste **não são commitadas** — nem no git, nem nos zips — e não devem ser redistribuídas. Elas são **referenciadas** e reproduzíveis:

- `manifests/fase1_test_manifest.csv`: `image_id` → `PatientID` → hierarquia Study/Series/image (UIDs) + `PngPath`/`DicomPath` + `AccessionNumber` — cada imagem re-identificável dentro do BRAX local;
- reconstrução determinística (seed 3407) via `scripts/build_fase1_dataset.py` a partir do BRAX acessado nas condições do PhysioNet;
- os manifestos da Fase 2 (treino/validação) seguem o mesmo padrão de referência (`PngPath` por linha).

Um eventual release Zenodo só levaria as imagens **se os termos de redistirbuição do BRAX o permitirem** (ver `TODO.md`); metadados, manifestos, tabelas, scripts e relatórios não têm essa restrição.
