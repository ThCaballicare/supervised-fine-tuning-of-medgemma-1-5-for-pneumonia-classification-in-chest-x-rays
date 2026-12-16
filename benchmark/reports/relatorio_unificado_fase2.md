# Relatório Técnico Unificado — Fase 2: QLoRA/PEFT + Reavaliação pós-SFT no Edge

MedGemma 1.5 4B-it · pneumonia em raio-X de tórax (BRAX v1.1.0) · Estágios 0–6 · compêndio único

| Campo | Valor |
|---|---|
| Host (treino) | thx570 — NixOS · RTX 4090 24 GB |
| Edge (avaliação) | thx570nano — Jetson Orin Nano Super 8 GB · 192.168.1.50 |
| Edge (energia) | 25 W MAXN_SUPER + `jetson_clocks` (frequências estáticas) |
| Stack (venv_train) | Python 3.12 · torch 2.14.1+cu130 · transformers 5.18.0 · peft 0.22.0 · bitsandbytes 0.51.0 · trl 1.19.0 · unsloth 2026.12.8 |
| Motor de treino | PEFT (fallback desenhado; Unsloth FastVision rejeitado — incompatível com transformers 5.x) |
| Seed | 3407 (dataset, split, treino, confirmação, avaliação) |
| Teste | 241 imagens (201 pos / 40 neg · 121 pacientes) — idêntico à Fase 1, runner byte-idêntico |
| Vencedor do treino | checkpoint-3654 (≡ adapter_final, que também traz o processor) |
| Repo | `ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax` 0.3.0 — commit `7441ff2` (push + Git LFS) |
| Artigo (1ª versão) | `MedGemma_SBC 14.12.2026.pdf` (32 págs) — em `results/appendix/` da repo |
| Gerado em | 2026-12-15 23:38:13 (local) por `build_fase2_unified_report.py` |

## 1. Resumo executivo

A Fase 2 fechou **de ponta a ponta**: dataset supervisionado (19.480 exemplos de treino, 3.668 de validação, razão neg:pos 3,0:1), treino QLoRA em 3.654 passos sem erro, checkpoint da época 3 ranqueado por eval_loss monótona e confirmado por F1 na validação, exportação GGUF com paridade de receita da Fase 1 e **reavaliação do mesmo teste de 241 imagens no mesmo Jetson** (1.446 runs, 0 erros). A acurácia subiu de **51,45% → 65,15%** (Q4_K_M) e **49,79% → 72,61%** (UD-equiv); a sensibilidade, de **48,26% → 72,14%** e **50,25% → 84,08%**. Os três McNemar pareados são significativos a 5%: zero-shot→SFT **p = 0,0027** (Q4) e **p = 4,3×10⁻⁶** (UD); entre quantizações pós-SFT a **UD-equiv supera a Q4_K_M, p = 0,0021**. Adesão de protocolo salta para **0 abstenções, 100% unânime 3/3, 100% JSON válido e 100% alinhamento clínico** nas duas variantes, com energia **−61%** (Q4) e **−48%** (UD) vs a Fase 1.

## 2. Mapa de estágios (todos concluídos)

| Estágio | O quê | Estado / produto |
|---|---|---|
| 0 | Checagens do host | ✅ `reports/fase2_stage0_environment.md` — GPU livre para o treino, 351 GB, pesos-base HF completos, ferramentas llama.cpp |
| 1 | Dataset SFT | ✅ 19.480 treino (4.870 pos + 14.610 neg) / 3.668 val · 17 ambíguos · 5 gates ✅
| 2 | Exemplos JSONL | ✅ 19.480 + 3.668 exemplos · 0 falhas de autoverificação (parser v2)
| 3 | Treino QLoRA | ✅ 3.654/3.654 passos · 3,44 h · eval_loss monótona → época 3
| 3b | Confirmação por F1 | ✅ 500 imagens de validação · gate **APROVADO** (ver §5) |
| 4 | Exportação GGUF | ✅ F16 · Q4_K_M · UD-equiv · hashes verificados (ver §6) |
| 5 | Benchmark no Jetson | ✅ 1.446 runs · 0 erros · Q4_K_M → 2026-12-13 20:55:59 · UD-equiv → 2026-12-14 00:17:06 |
| 6 | Análise + integração | ✅ 3 McNemar · tabelas · PDF final · repo **0.3.0** (`7441ff2`) |

## 3. Estágio 1 — Dataset supervisionado (BRAX v1.1.0)

| Item | Valor |
|---|---|
| Funil | 40.967 linhas → −1.370 blacklist → −2.523 sem PNG → 37.074 candidatas → −17 ambíguas → **37.057 rótulos elegíveis** |
| Cenários (candidatas) | pos_both 336 · pos_single 5.031 · neg_clean 26.872 · neg_other 4.818
| Treino | 19.480 imagens / 11.787 pacientes do manifesto final (4.870 pos + 14.610 neg = 3,0:1; o campo `train_patients` do audit = 15.398 é o conjunto pré-subamostragem) |
| Subamostra de negativos | de 28.519 → 12.393 neg_clean + 2.217 neg_other |
| Validação | 3.668 imagens / 1.711 pacientes (497 pos + 3.171 neg) |
| Rótulos | proxy positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; estratos de negativo preservados |
| Gates | ✅ blacklist_size_402 · ✅ test_121_patients_subset_of_blacklist · ✅ train_disjoint_from_blacklist · ✅ train_disjoint_from_val · ✅ all_manifest_pngs_exist |
| Auditoria | `fase2_dataset_audit_summary.json` (2026-12-13T01:03:48.503749+00:00, seed 3407) |

## 4. Estágio 3 — Treino QLoRA/PEFT (host, 2026-12-13)

| Hiperparâmetro | Valor |
|---|---|
| LoRA | r=32 · α=64 · NF4 · 238 instâncias casadas de módulos de texto |
| Congelado | MedSigLIP (torre visual) + projetor — validados offline por `check_stage3_multimodal_path.py` |
| Otimização | lr 0.0002 · cosine · warmup 0.03 → warmup_steps=110 · batch efetivo 16 (micro 2 × acum 8) |
| Sequência / épocas / seed | max_seq_len 4096 · 3 · 3407 |
| Loss | somente na resposta (response-only) · bf16 |

| Métrica real | Valor |
|---|---|
| Passos | 3.654/3.654 (3 épocas × 1.218) · 3,44 h (console: 3h26:39) |
| train_loss | 0,02933 · ~4.713 samples/s (fonte: console — Trainer 5.x não persiste) |
| eval_loss por época | época 1: **0,018821** → época 2: **0,018508** → época 3: **0,018073** (estritamente monótona) |
| Ranking | epoch 3 < epoch 2 < epoch 1 → **`checkpoint-3654` ≡ `adapter_final`** vencedor |
| Checkpoints | checkpoint-1218 · checkpoint-2436 · checkpoint-3654 |
| Nota de reconstrução | treino real concluído 2026-12-13 (console: 3654/3654 passos, 3:26:39, train_loss 0.02933, 4.713 samples/s); summary reconstruído de checkpoint-3654/trainer_state.json após AttributeError de res.log_history na escrita (transformers 5.x removeu TrainOutput.log_history). Nada do treino se perdeu: adapter_final + checkpoints por época salvos ANTES do summary.
| Campos perdidos | frozen_modules/collator_stats/peak_vram eram in-memory no run; congelamento e masking validados offline pelo check_stage3_multimodal_path.py

## 5. Estágio 3b — Confirmação por F1 (validação, 500 imagens)

| Item | Valor |
|---|---|
| Amostra | 500 imagens (250 pos + 250 neg, seed 3407) · 1 rodada · host · Q4_K_M + mmproj da Fase 1 |
| Métricas | acc **64,2%** · sens 34,8% · spec **93,6%** · F1(pos) 49,29% |
| Confusão | TP 87 · FN 163 · TN 234 · FP 16 · abstenções 0 |
| Protocolo | valid_json 100,0% · tags `<answer>` 100,0% · latência mediana 2,1 s |
| Gate | **APROVADO** — perfil conservador de triagem (coerente com 3:1 neg:pos e rótulo estrito) |
| ⚠ Comparabilidade | **não comparável** ao teste oficial: classes balanceadas (250/250) vs 201/40; 1 rodada vs 3; host vs Jetson |

## 6. Estágio 4 — Exportação GGUF (paridade de receita com a Fase 1)

| Ficheiro | Tamanho | SHA-256 |
|---|---|---|
| `medgemma-fase2-F16.gguf` | 7,24 GiB | `369db160ef9a…` |
| `medgemma-fase2-Q4_K_M.gguf` | 2,33 GiB | `c4f097528660…` |
| `medgemma-fase2-UD-equiv-Q4_K_XL.gguf` | 1,93 GiB | `69bbc67bd3e3…` |

- **Q4_K_M**: receita idêntica à Fase 1 (`convert_hf_to_gguf.py --outtype f16` + `--mmproj` → `llama-quantize Q4_K_M`, PTQ sem imatrix).
- **UD-equiv Q4_K_XL**: mapa de 444 tensores derivado do GGUF da Fase 1 (`--tensor-type-file`), com 3 remaps declarados (`Q4_K_S`→Q4_K, `Q3_K_L`→Q3_K, `IQ3_XXS`→Q3_K) — preserva a paridade PTQ da Fase 1.
- **mmproj**: paridade declarada em **pesos, não bytes** — 439/439 tensores bit-idênticos ao da Fase 1; metadados divergem (a cópia reconvertida carrega metadados da card local: `e852914d…` vs `5cfd0926…` da Fase 1). O Jetson reutilizou o mmproj da Fase 1.

## 7. Estágio 5 — Benchmark pós-SFT no Jetson (2 variantes × 723 runs)

| Item | Valor |
|---|---|
| Protocolo | mesmo runner byte-idêntico da Fase 1 (`ff3da1c1…`) · 241 imagens × 3 rodadas (`--temp 0.0`, seed 3407) · `-c 4096 -n 2048 -ngl 99` · `llama-cli` b12842 |
| Lançamento | 2026-12-13 16:57 (tmux `fase2_jetson`, disparado pelo operador) |
| Duração | Q4_K_M → **2026-12-13 20:55:59** · UD-equiv → **2026-12-14 00:17:06** · total ≈ 7h20 (metade da projeção: SFT responde em JSON curto) |
| Regime | 25W MAXN_SUPER + jetson_clocks |
| Resultado bruto | 1.446/1.446 runs · 241+241 imagens · **0 erros** · paridade 14/14 ficheiros host↔edge |

### 7.1 Resultados OFFICIAL (teste, 241 imagens / 121 pacientes) — Fase 1 vs Fase 2

| Métrica | F1 Q4_K_M | **F2 Q4_K_M** | F1 UD | **F2 UD** |
|---|---|---|---|---|
| Acurácia (%) | 51,45 | 65,15 | 49,79 | 72,61 |
| IC 95% acurácia | [45,17, 57,69] % | [58,93, 70,88] % | [43,53, 56,06] % | [66,66, 77,86] % |
| TP | 97 | 145 | 101 | 169 |
| FN | 104 | 56 | 100 | 32 |
| TN | 27 | 12 | 19 | 6 |
| FP | 13 | 28 | 21 | 34 |
| Sensibilidade (%) | 48,26 | 72,14 | 50,25 | 84,08 |
| Especificidade (%) | 67,50 | 30,00 | 47,50 | 15,00 |
| Precision+ (%) | 88,18 | 83,82 | 82,79 | 83,25 |
| F1+ (%) | 62,38 | 77,54 | 62,54 | 83,66 |
| Macro-F1 (%) | 46,98 | 49,88 | 43,22 | 49,52 |
| Acc. balanceada (%) | 57,88 | 51,07 | 48,87 | 49,54 |
| Abstenções | 7 | 0 | 15 | 0 |
| Unânime 3/3 (%) | 97,10 | 100,00 | 93,78 | 100,00 |
| JSON válido (%) | 97,10 | 100,00 | 93,78 | 100,00 |
| Truncados (%) | 0,00 | 0,00 | 0,00 | 0,00 |
| Alinhamento clínico (%) | 54,27 | 100,00 | 49,12 | 100,00 |
| Latência mediana (s) | 34,37 | 16,20 | 20,72 | 14,58 |
| TTFT mediana (ms) | 8.164,54 | 8.191,39 | 8.631,24 | 5.971,27 |
| Decode mediano (tok/s) | 20,53 | 20,57 | 20,13 | 18,10 |

### 7.2 Telemetria global (Fase 2)

| Indicador | Q4_K_M | UD-equiv |
|---|---|---|
| Potência média (W) | 11,92 | 12,75 |
| Potência máx (W) | 20,33 | 18,90 |
| Energia total (J) | 170.252 | 153.625 |
| TJ máximo (°C) | 64,2 | 59,5 |
| CPU máx (°C) | 62,2 | 57,3 |
| Memória pico (GB) | 5,47 | 5,02 |
| Utilização GPU média (%) | 32,6 | 43,6 |
| Frequência GPU média (MHz) | 1.016,9 | 1.016,7 |
| Duração total (h) | 3,97 | 3,35 |
| Energia por imagem (J) | 706 | 637 |

### 7.3 Estratos por projeção (Fase 2, acurácia % / n)

| Projeção | n | Q4 acc | UD acc | Q4 sens | UD sens | Q4 esp | UD esp |
|---|---|---|---|---|---|---|---|
| AP | 49 | 75,51 | 75,51 | 100,00 | 100,00 | 0,00 | 0,00 |
| L | 59 | 62,71 | 69,49 | 66,67 | 77,08 | 45,45 | 36,36 |
| PA | 42 | 50,00 | 64,29 | 41,67 | 69,44 | 100,00 | 33,33 |
| RL | 11 | 45,45 | 63,64 | 71,43 | 100,00 | 0,00 | 0,00 |
| n/d | 80 | 71,25 | 78,75 | 76,71 | 86,30 | 14,29 | 0,00 |

## 8. Estágio 6 — McNemar pareado por imagem (binomial exata bilateral)

| Comparação | A | B | n pares | b (só A) | c (só B) | p | Signif. 5% |
|---|---|---|---|---|---|---|---|
| Q4_K_M: zero-shot -> SFT | llama.cpp Q4_K_M (Fase 1) | llama.cpp Q4_K_M (Fase 2 SFT) | 234 | 35 | 66 | 0,002654 | ✅ |
| UD-equiv: zero-shot -> SFT | UD-equiv Q4_K_XL (Fase 1) | UD-equiv Q4_K_XL (Fase 2 SFT) | 226 | 22 | 65 | 4,349×10⁻⁶ | ✅ |
| Fase 2: Q4_K_M vs UD-equiv | Q4_K_M (Fase 2 SFT) | UD-equiv Q4_K_XL (Fase 2 SFT) | 241 | 7 | 25 | 0,002102 | ✅ |

Leituras: o SFT supera o zero-shot **nas duas variantes** (66/101 e 65/87 pares discordantes a favor do SFT); entre quantizações pós-SFT, a **UD-equiv supera a Q4_K_M** (25 vs 7) — na Fase 1 elas empatavam (p = 1,000), logo o fine-tuning **revelou uma superioridade que o zero-shot mascarava**.

### 8.1 Referência de classificação constante (artigo §4.2.1)

| Configuração | Fase | Acurácia (%) | Sens (%) | Esp (%) | Bal. (%) | Macro-F1 (%) | Δ macro-F1 vs const-pos |
|---|---|---|---|---|---|---|---|
| constante_positiva | referência | 83,40 | 100,00 | 0,00 | 50,00 | 45,48 | +0,00 |
| constante_negativa | referência | 16,60 | 0,00 | 100,00 | 50,00 | 14,23 | −31,24 |
| Q4_K_M | Fase 1 | 51,45 | 48,26 | 67,50 | 57,88 | 46,98 | +1,50 |
| UD-Q4_K_XL | Fase 1 | 49,79 | 50,25 | 47,50 | 48,87 | 43,22 | −2,26 |
| Q4_K_M (SFT) | Fase 2 | 65,15 | 72,14 | 30,00 | 51,07 | 49,88 | +4,40 |
| UD-equiv Q4_K_XL (SFT) | Fase 2 | 72,61 | 84,08 | 15,00 | 49,54 | 49,52 | +4,04 |

Leituras: com 201/241 positivos (83,40%), a **regra constante positiva supera em acurácia as quatro configurações** (83,40% vs 72,61% máxima) — o desequilíbrio do teste favorece classificadores que predizem a classe positiva com frequência. Em **macro-F1**, porém, as duas variantes ajustadas superam a referência (49,88 e 49,52 vs 45,48; +4,40 e +4,04 p.p.), enquanto a Q4_K_M zero-shot fica apenas +1,50 e a UD zero-shot **abaixo** (−2,26). A acurácia balanceada permanece ≈ 50% após o ajuste; a maior das quatro condições é a Q4_K_M **sem** ajuste (57,88%). A UD-equiv emitiu **203 decisões positivas** para 201 positivos de referência (34 dos 40 negativos errados) — proximidade dos totais, não equivalência de comportamento com a regra constante.

### 8.2 Separação train/val/test (fecha a lacuna de auditoria do artigo §3)

| Verificação (unidade: PatientID) | Resultado |
|---|---|
| `train_disjoint_val` | ✅ |
| `train_disjoint_test` | ✅ |
| `val_disjoint_test` | ✅ |
| `test_subset_of_blacklist` | ✅ |
| `train_subset_of_complement_blacklist` | ✅ |
| `val_subset_of_complement_blacklist` | ✅ |
| Pacientes | treino 11.787 · validação 1.711 · teste 121 · reserva 402 |

**val ∩ test = ∅** verificada explicitamente (o teste está dentro da reserva de 402, e treino/validação vieram do complementar da reserva) — a verificação que o relatório da Fase 2 não apresentou agora existe como artefato: `results/fase2_partition_disjointness.json` (`check_fase2_partition_disjoint.py`).

### 8.3 McNemar complementar da Fase 1 (artigo §4.3)

| Análise | Pares | b / c (exclusivos) | p exato bilateral | Abstenções |
|---|---|---|---|---|
| Estrita (só pares com decisão válida nas duas variantes) | 219 | 26 / 27 | 1,000000 | 22 pares excluídos — Q4 acertou 9 · UD acertou 4 |
| Penalizada (abstenção conta como erro) | 241 | 35 / 31 | 0,712231 | análise complementar do artigo — empate mantido |

Recalculado a partir das predições por imagem da Fase 1: artefato `results/tables/table_fase1_mcnemar_complementar.csv` (`build_fase1_mcnemar_complementar.py`).

## 9. Cautelas declaradas (para o artigo)

- **Rótulos por proxy**: positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; negativos = ausência do proxy (não 'ausência de pneumonia' Gold-standard).
- **Prevalência do teste**: 201/40 (83% positivos) — a especificidade (30%/15%) mede o ponto operacional numa classe minoritária; na validação balanceada o perfil se inverte (esp 93,6% / sens 34,8%). O ponto operacional do SFT depende da prevalência, não de capacidade clínica.
- **Confirmação ≠ avaliação oficial**: Estágio 3b usa validação balanceada, 1 rodada, host; a avaliação oficial usa o teste fixo, 3 rodadas, Jetson — números não diretamente comparáveis.
- **Paridade do mmproj entre quantizações**: declarada em **pesos** (439/439 bit-idênticos), não em bytes (metadados da card divergem).
- **Proveniência UD**: Fase 1 = build pronto da Unsloth; Fase 2 = build local com o mesmo mapa de 444 tensores e 3 remaps de família declarados.
- **Métricas de console**: `train_runtime` e samples/s vêm do console do run (Trainer 5.x não os persiste); `training_summary.json` reconstruído de `trainer_state.json` (149 registros) — nada do treino se perdeu.
- **Tokens causais / campos in-memory**: congelamento e masking validados offline; campos in-memory (peak VRAM etc.) não persistidos.
- **Treino single-seed** (3407): sem variância entre seeds de treino; a variância de avaliação fica nas 3 rodadas (unânime 100%).
- **Jaccard e alinhamento clínico fora da análise quantitativa do artigo**: os dados consolidados não especificam tokenização, pares comparados, regra de julgamento textual e denominadores — os índices do runner (`mean_semantic_consistency`, `clinical_alignment_pct`) permanecem nos artefatos, mas o artigo os exclui da síntese quantitativa (§3.7.2/3.8.1).
- **Referência constante**: a regra sempre-positiva (83,40% de acurácia) supera as quatro configurações no teste desbalanceado; a comparação justa entre modelos fica no macro-F1 e na acurácia balanceada (ver §8.1).
- **Pareamento por imagem, não por paciente**: múltiplas CXRs do mesmo paciente podem correlacionar erros — ICs e testes podem subestimar a incerteza (artigo §6.1); sem reamostragem por paciente nos dados agregados.
- **Energia refere-se ao Jetson**: exclui o treinamento na RTX 4090 (sessão única por condição, ordem fixa — generalização de energia restrita).
- **Uso de GPU — duas agregações legítimas**: 68% / 48% (artigo e compêndio da Fase 1) são as médias **por imagem** dos cortes de telemetria (67,83% / 48,36%); 66,1% / 53,5% no `fase1_summary_report.json` são o agregado da **sessão inteira**, incluindo os intervalos ociosos entre corridas — mesma execução, janelas distintas.
- **'Taxas brutas' de prefill e geração são medianas**: 182,43 / 174,83 tok/s (prefill) e 20,53 / 20,13 tok/s (geração), citados no artigo e no relatório analítico, são as medianas por imagem; as médias por imagem são 174,98 / 162,34 e 20,52 / 20,11 — mesma execução, agregações distintas.

## 10. Artefatos unificados

### Árvore local (`~/benchmarks/medgemma_fase2_base/`)

```text
manifests/            fase2_train/val_manifest.csv · examples JSONL · audit JSON · ambíguos · recipes UD
scripts/              build_fase2_dataset/examples · train_fase2_sft · confirm_checkpoint_f1 ·
                      merge_adapter · derive_ud_recipe · export_fase2_gguf · launchers · watchers ·
                      build_training_report · build_fase2_final_report · build_fase2_unified_report (este)
results/fase2_sft/    run_v1/ (adapter_final + 3 checkpoints + training_summary) · gguf/ (F16, Q4_K_M,
                      UD-equiv, mmproj, SHA256SUMS_fase2)
results/fase2_confirm/ q4_k_m_epoch3/ (summary + predictions + raw 500) · probe (histórico)
results/jetson_q4_k_m/    7 ficheiros (raw 723 · consolidated 241 · summary CSV/MD/JSON · tegrastats)
results/jetson_ud_q4_k_xl/ idem (723 runs) · comparacao_*.csv · mcnemar_fase2_summary.csv
reports/              Relatorio_Unificado_Fase2.md (este) · Relatorio_Treinamento_Fase2_SFT.md/.pdf ·
                      fase2_final_report.md · fig_perda_lr_fase2.png · stage0 · example inspection
```

### Repo (`ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax` 0.3.0 — `7441ff2`)

| Caminho no repo | Conteúdo |
|---|---|
| `results/tables/table_fase2_overall_metrics_{q4_k_m,ud_q4_k_xl}.csv` | métricas oficiais por variante (todas as linhas, com hw) |
| `results/tables/table_fase2_paired_comparison.csv` | 241 pares pós-SFT: predições, acertos, unanimidade, latências |
| `results/tables/table_fase2_mcnemar.csv` | as 3 comparações pareadas (b, c, p exato) |
| `results/statistics/fase2_predictions_{q4_k_m,ud_q4_k_xl}.csv` | predições por imagem (241 linhas, como a Fase 1) |
| `benchmark/reports/fase2_final_report.md` | relatório final da reavaliação (4 págs no PDF original; `.md` na repo desde 0.3.8) |
| `benchmark/reports/relatorio_treinamento_fase2_sft.md` + `fig_perda_lr_fase2.png` | relatório completo do SFT (est. 0–4) |
| `benchmark/scripts/build_fase2_final_report.py` | gerador reprodutível do PDF |
| `results/appendix/jetson_q4_k_m_fase2.zip` · `jetson_ud_q4_k_xl_fase2.zip` | pastas completas de resultado (Git LFS) |
| `results/appendix/fase2_sft_training.zip` | training_summary + trainer_state + confirmação (Git LFS) |
| `CHANGELOG.md` / `VERSION` | entrada `[0.3.0]` / `0.3.0` |

## 11. Reprodução

```bash
# treino (host, GPU livre; venv_train uv-managed)
python train_fase2_sft.py --engine auto   # → PEFT; --smoke N para pré-teste
python confirm_checkpoint_f1.py …          # Estágio 3b (probe → gate)
bash export_fase2_gguf.sh                  # merge + F16 + Q4_K_M + UD-equiv + sha256
# avaliação (Jetson, tmux; operador dispara)
bash ~/benchmarks/medgemma_fase2_base/scripts/run_fase2_jetson_pair.sh
# relatórios (host)
python3 benchmark/scripts/build_fase2_final_report.py     # PDF + CSVs pareados
python3 scripts/build_fase2_unified_report.py             # este compêndio
```

*Gerado por `build_fase2_unified_report.py` a partir dos artefatos listados em §10 — nenhum número é digitado à mão.*
