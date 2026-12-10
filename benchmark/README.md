# Validação Técnica — Benchmark Fase 1 (`benchmark/`)

Pipeline completo da validação física do projeto: **MedGemma 1.5 4B em pneumonia (raio-X de tórax, BRAX v1.1.0)** executado zero-shot no **NVIDIA Jetson Orin Nano Super 8 GB** sob **25 W (MAXN_SUPER) com `jetson_clocks`** (frequências estáticas, DVFS suprimido), usando `llama.cpp` **`llama-cli`** (build b12842, commit `a43d06ef9`).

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

## 2. Estrutura

```text
benchmark/
├── README.md                  # este guia
├── manifests/
│   ├── fase1_test_manifest.csv        # teste oficial (241 linhas)
│   ├── excluded_patient_ids.txt       # blacklist de 402 PatientIDs (Fase 2 SFT)
│   └── dataset_audit_summary.json     # auditoria BRAX 325 GB, seed, proporção
├── scripts/                   # pipeline reprodutível (9 arquivos)
│   ├── build_fase1_dataset.py         # construção da amostra a partir do BRAX
│   ├── run_fase1_benchmark.py         # motor do benchmark (pty + parser v2)
│   ├── rerun_jetson_pair.sh / rerun_jetson_ud_only.sh   # launchers do Jetson
│   ├── watch_progress.sh              # monitor em tempo real
│   └── build_*_report.py / build_compendio.py           # geradores dos PDFs
└── reports/
    ├── fase1_compendio_unificado.pdf  # ⭐ compêndio único (12 seções)
    ├── fase1_dataset_report.pdf       # preparação da amostra
    ├── fase1_operational_report.pdf   # engenharia operacional
    ├── fase1_final_report.pdf         # resultados + McNemar
    └── relatorio_tecnico_benchmark_fase1.md
```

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
```

Notas de engenharia determinísticas (captura via `pty.fork()` porque o `llama-cli` escreve ao `/dev/tty`; rodapé `--perf` para prefill/decode; parser clínico com fallback sem tags `<answer>`, flag `answer_tag_present`) estão documentadas no §4 do compêndio e no relatório operacional.

## 4. Imagens do teste

As 241 PNGs (~102 MB) **não são commitadas** no git: são reproduzíveis deterministicamente do BRAX público via `manifests/fase1_test_manifest.csv` (PatientID → hierarquia Study/Series/image), ou disponíveis no release Zenodo (planejado no `TODO.md`).
