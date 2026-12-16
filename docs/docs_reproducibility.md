# Guia de Reprodutibilidade (`docs/reproducibility.md`)

Este documento fornece as instruções passo a passo para re-executar e verificar deterministicamente todas as etapas da Revisão Sistemática da Literatura (RSL) e do pipeline de dados do repositório.

---

## 1. Protocolo de Reprodução da Revisão

### Passo 1: Recuperação de Dados Primários

As buscas sistemáticas brutas ($N_i = 64.878$) podem ser auditadas inspecionando os arquivos em `search_results/` e executando as rotinas de agregação em `search_strategies/`:

```bash
# Executa a consolidação das buscas das 5 bases
python analysis/scripts/consolidate_searches.py
```

### Passo 2: Deduplicação de Registros

A limpeza automatizada de registros idênticos ($D = 9.475$) que gera os $N_1 = 55.403$ estudos únicos é executada por:

```bash
# Roda o algoritmo de deduplicação fuzzy por título e DOI
python screening/deduplication.py --input search_results/ --output prisma/deduplicated-v8.csv
```

### Passo 3: Verificação das Equações de Consistência

A validação matemática do funil PRISMA v8 é auditada rodando o script de controle:

```bash
# Audita a consistência das equações do PRISMA v8
python analysis/scripts/validate_prisma.py
```

---

## 2. As Equações de Validação Determinística

O script `validate_prisma.py` testa a exatidão das seguintes equações em tempo de execução:

$$
\mathbf{N_f} = \mathbf{N_i} - \mathbf{D} - \mathbf{T_1} - \mathbf{T_2} - \mathbf{A}
$$

$$
\mathbf{55} = \mathbf{64.878} - \mathbf{9.475} - \mathbf{55.258} - \mathbf{86} - \mathbf{4} \quad \blacksquare
$$

E a composição de Saída Dupla:

$$
\mathbf{N_f} = \mathbf{N_{f1}} + \mathbf{N_{f2}} \implies 55 = 53_{	ext{(Dissertação)}} + 2_{	ext{(Sistema)}} \quad \blacksquare
$$

---

## 3. Sincronização dos Arquivos de Referências e Extração

Para gerar e sincronizar novamente os arquivos das pastas `bibliography/`, `extraction/` e `studies/`:

```bash
# Re-compila os arquivos references.bib, references.csv e references.ris
python bibliography/scripts/compile_bibliography.py

# Re-compila a matriz de extração extracted_data.csv e o log
python extraction/scripts/compile_extraction.py
```


---

## 4. Reprodutibilidade do Benchmark da Fase 1 (Validação Técnica)

A validação física do sistema (MedGemma 1.5 4B no Jetson Orin Nano a **25 W MAXN_SUPER + `jetson_clocks`**) vive na pasta **`benchmark/`**, com guia próprio em `benchmark/README.md`:

```bash
# 1. Amostra oficial (seed 3407) a partir do BRAX v1.1.0
python3 benchmark/scripts/build_fase1_dataset.py

# 2. Execução do benchmark (241 imagens x 3 rodadas por variante GGUF)
python3 benchmark/scripts/run_fase1_benchmark.py --bench-dir . --result-subdir <subdir> \
  --backend llama_cpp --platform jetson --llama-bin <llama-cli> \
  --model <modelo.gguf> --mmproj <mmproj.gguf> [ demais flags]

# 3. Relatórios (PDF) e tabelas consolidadas
python3 benchmark/scripts/build_compendio.py
```

Determinismo: seed 3407 documentado em `benchmark/manifests/dataset_audit_summary.json`; `--temp 0.0`; paridade de scripts host↔edge por SHA-256; parser clínico versionado (fallback sem tags `<answer>` com flag `answer_tag_present`). Os produtos consolidados estão em `results/tables/` (`table_fase1_*`), `results/statistics/` (`fase1_predictions_*`) e `results/appendix/` (zips `jetson_*.zip`, via Git LFS).

## 5. Reprodutibilidade da Fase 2 — Dataset supervisionado, Fine-tuning (QLoRA) e Reavaliação

A Fase 2 completa o ciclo **Fase 1 (zero-shot) → dataset supervisionado → QLoRA no host → reavaliação no mesmo edge**, sobre o mesmo teste de 241 imagens. Os scripts estão em `benchmark/scripts/` e os artefatos de dado em `benchmark/manifests/` (os JSONL de exemplos vão via Git LFS). Pré-requisitos: BRAX v1.1.0 local (~325 GB); artefatos da Fase 1 (manifesto de teste + blacklist de 402 PatientIDs); GPU CUDA com ~12–16 GB livres no host; `uv`/Python 3.12; Jetson Orin Nano em 25 W MAXN_SUPER + `jetson_clocks`; `llama.cpp` ≥ b12842 (`convert_hf_to_gguf.py`, `llama-cli`, `llama-quantize`).

```bash
# Passo 1 — Dataset supervisionado (Estágio 1): manifestos + auditoria + 5 gates
# proxy positivo = Consolidation==1.0 ∪ Lung Opacity==1.0; split patient-level 90/10, seed 3407
python3 benchmark/scripts/build_fase2_dataset.py
#   → fase2_train/val_manifest.csv · audit JSON · 17 ambíguos · 19.480 treino (3,0:1) / 3.668 val

# Passo 2 — Exemplos JSONL (Estágio 2): serialização + autoverificação pelo parser v2
python3 benchmark/scripts/build_fase2_examples.py
#   → fase2_examples_train/val.jsonl (0 falhas de autoverificação)

# Passo 3 — Treino QLoRA (Estágio 3): venv_train (uv, Python 3.12; torch/transformers/peft/trl/bnb)
# pré-teste de caudas de código antes do run grande:
python train_fase2_sft.py --engine auto --smoke 8
python train_fase2_sft.py --engine auto            # → PEFT (Unsloth FastVision rejeitado na transformers 5.x)
#   → adapter_final + 3 checkpoints (1.218 steps/época · ~3h26 · eval_loss 0,0188 → 0,0181)

# Passo 4 — Confirmação do checkpoint por F1 (Estágio 3b): 500 imagens de validação, probe → gate
bash benchmark/scripts/run_fase2_confirm_chain.sh   # ou: python confirm_checkpoint_f1.py ...

# Passo 5 — Exportação GGUF (Estágio 4): merge 16-bit → F16 → Q4_K_M (receita da Fase 1) + UD-equiv
python merge_adapter.py ... && bash export_fase2_gguf.sh
#   → SHA256SUMS_fase2.txt (F16 · Q4_K_M · UD-equiv · mmproj: pesos ≡ Fase 1, 439/439)

# Passo 6 — Reavaliação no Jetson (Estágio 5): scp + gate de hash + par (2 variantes × 723 runs)
bash benchmark/scripts/run_fase2_jetson_pair.sh      # disparado pelo operador em tmux

# Passo 7 — Análise e integração (Estágio 6): McNemar, baselines, auditoria, relatórios
python3 benchmark/scripts/build_fase2_final_report.py       # PDF + CSVs pareados
python3 benchmark/scripts/build_fase2_reference_baselines.py # regra constante (§4.2.1 do artigo)
python3 benchmark/scripts/check_fase2_partition_disjoint.py  # val ∩ test = ∅ (fecha lacuna do §3)
python3 benchmark/scripts/build_fase2_unified_report.py      # compêndio MD (Estágios 0–6)
```

Determinismo e rastreabilidade: seed 3407 em dataset, split, treino, confirmação e avaliação; `--temp 0.0`; runner da reavaliação **byte-idêntico** ao da Fase 1 (SHA-256 `ff3da1c1…`); paridade host↔edge e host↔repo por SHA-256; paridade da receita de exportação declarada (Q4_K_M idêntica à Fase 1; UD-equiv por mapa de 444 tensores com 3 remaps de família). Produtos consolidados: `results/tables/table_fase2_*`, `results/statistics/fase2_predictions_*`, `results/appendix/` (zips `jetson_*_fase2.zip` e `fase2_sft_training.zip`, via Git LFS) e `benchmark/reports/` (compêndio `relatorio_unificado_fase2.md`, `fase2_final_report.pdf`, `relatorio_treinamento_fase2_sft.md/.pdf`). Leitura crítica: `results/tables/table_fase2_reference_baselines.csv` (regra constante positiva 83,40% de acurácia supera as quatro configurações; comparação justa no macro-F1: +4,40/+4,04 p.p. pós-SFT).

> Nota: os scripts da Fase 2 foram executados a partir da árvore de trabalho `~/benchmarks/medgemma_fase2_base/` (caminhos absolutos embutidos); as cópias em `benchmark/scripts/` mantêm paridade por SHA-256 e servem como registro reprodutível. Os pesos (~11,6 GB de GGUF + adapters) não são commitados — regeneráveis pelos Passos 3–5.
