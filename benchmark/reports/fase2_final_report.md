# Relatório Final da Fase 2 — Reavaliação pós-SFT no Jetson Orin Nano

> **Versão em Markdown** do `fase2_final_report.pdf` (PDF removido da repo na 0.3.8 — conteúdo preservado; gerador: `benchmark/scripts/build_fase2_final_report.py`).

MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · mesmo teste de 241 imagens (201 pos / 40 neg · 121 pacientes) · 3 rodadas (seed 3407, `--temp 0.0`) · Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks
**Gerado em:** 14/12/2026 14:03 · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50) · runner byte-idêntico ao da Fase 1 (SHA-256 `ff3da1c1…`)

## 1. Resumo executivo

Benchmark pós-SFT completo: 1.446 runs (2 variantes × 723) sem erros. O SFT/QLoRA eleva a acurácia de 51.45% → 65.15% (Q4_K_M) e de 49.79% → 72.61% (UD-equiv), com sensibilidade 48.26% → 72.14% e 50.25% → 84.08%. McNemar zero-shot→SFT: 66 pares discordantes a favor do SFT vs 35 a favor do zero-shot na Q4_K_M (p = 0.0027) e 65 vs 22 na UD-equiv (p = 4.3e-06); diferença significativa a 5% em ambas. Entre quantizações pós-SFT, Q4_K_M 65.15% vs UD-equiv 72.61% (McNemar p = 0.002). Adesão de protocolo salta para 0 abstenções · 100% unânime · 100% JSON válido · 100% alinhamento clínico nas duas variantes, e a energia cai 438→170 kJ e 294→154 kJ.

## 2. Resultados — zero-shot vs SFT (OVERALL, 241 imagens)

| Métrica | F1 Q4_K_M | F2 Q4_K_M (SFT) | F1 UD | F2 UD (SFT) |
|---|---|---|---|---|
| Acurácia (%) | 51.45 | 65.15 | 49.79 | 72.61 |
| Sensibilidade (%) | 48.26 | 72.14 | 50.25 | 84.08 |
| Especificidade (%) | 67.5 | 30.0 | 47.5 | 15.0 |
| Precision positivos (%) | 88.18 | 83.82 | 82.79 | 83.25 |
| F1 positivos (%) | 62.38 | 77.54 | 62.54 | 83.66 |
| Macro-F1 (%) | 46.98 | 49.88 | 43.22 | 49.52 |
| Acurácia balanceada (%) | 57.88 | 51.07 | 48.87 | 49.54 |
| Abstenções | 7 | 0 | 15 | 0 |
| Unânime 3/3 (%) | 97.1 | 100.0 | 93.78 | 100.0 |
| JSON válido (%) | 97.1 | 100.0 | 93.78 | 100.0 |
| Truncamento (%) | 0.0 | 0.0 | 0.0 | 0.0 |
| Alinhamento clínico (%) | 54.27 | 100.0 | 49.12 | 100.0 |
| Latência mediana (s) | 34.372 | 16.2 | 20.717 | 14.583 |
| TTFT mediana (ms) | 8164.54 | 8191.39 | 8631.24 | 5971.27 |
| Decode mediano (tok/s) | 20.53 | 20.57 | 20.13 | 18.1 |
| Potência média (W) | 15.68 | 11.92 | 14.09 | 12.75 |
| TJ máximo (°C) | 64.187 | 64.156 | 66.562 | 59.468 |
| Energia total (J) | 438437.38 | 170251.53 | 294213.74 | 153624.89 |
| Duração total (h) | 7.766 | 3.966 | 5.802 | 3.348 |

IC 95% Wilson (acurácia pós-SFT): Q4_K_M [58.9, 70.9] (157/241) · UD-equiv [66.7, 77.9] (175/241). Energia por imagem: 1819→706 J (Q4_K_M) · 1221→637 J (UD).

## 3. Comparações pareadas por imagem (McNemar exato)

### A — Q4_K_M: zero-shot (Fase 1) vs SFT (Fase 2)

|  | B correta | B errada |
|---|---|---|
| A correta | 89 | 35 |
| A errada | 66 | 44 |

Pares válidos: 234/241 · discordantes: b=35 (só A), c=66 (só B) · binomial exata bilateral: p = 0.002654 → diferença significativa a 5%.

### B — UD-equiv: zero-shot (Fase 1) vs SFT (Fase 2)

|  | B correta | B errada |
|---|---|---|
| A correta | 98 | 22 |
| A errada | 65 | 41 |

Pares válidos: 226/241 · discordantes: b=22 (só A), c=65 (só B) · binomial exata bilateral: p = 4.349e-06 → diferença significativa a 5%.

### C — Fase 2: Q4_K_M vs UD-equiv (ambas pós-SFT)

|  | B correta | B errada |
|---|---|---|
| A correta | 150 | 7 |
| A errada | 25 | 59 |

Pares válidos: 241/241 · discordantes: b=7 (só A), c=25 (só B) · binomial exata bilateral: p = 0.002102 → diferença significativa a 5%.

## 4. Estratos por ViewPosition — Fase 2 (acurácia % / n)

| Projeção | n | Q4 acc | UD acc | Q4 sens | UD sens | Q4 esp | UD esp |
|---|---|---|---|---|---|---|---|
| VIEW_AP | 49 | 75.51 | 75.51 | 100.0 | 100.0 | 0.0 | 0.0 |
| VIEW_L | 59 | 62.71 | 69.49 | 66.67 | 77.08 | 45.45 | 36.36 |
| VIEW_PA | 42 | 50.0 | 64.29 | 41.67 | 69.44 | 100.0 | 33.33 |
| VIEW_RL | 11 | 45.45 | 63.64 | 71.43 | 100.0 | 0.0 | 0.0 |
| VIEW_n/d | 80 | 71.25 | 78.75 | 76.71 | 86.3 | 14.29 | 0.0 |

## 5. Desempenho pareado pós-SFT (médias por imagem, 241 imagens)

| Indicador | Q4_K_M | UD-equiv | ∆ (UD − Q4_K_M) |
|---|---|---|---|
| Wall médio/run (s) | 18.3 | 15.6 | -2.8 |
| TTFT médio (ms) | 10336 | 7114 | -3222 |
| Decode médio (tok/s) | 20.56 | 18.11 | -2.45 |
| Aderência `<answer>` (runs) | 723/723 | 723/723 | +0 |

## 6. Confirmação do checkpoint (Estágio 3b — validação, 500 imagens balanceadas)

Triagem na validação (250 pos / 250 neg, 1 rodada, host, Q4_K_M): acurácia 64.2%, sens 34.8%, esp 93.6%, F1(pos) 49.29%, abstenções 0 — perfil conservador de triagem. Não comparável ao teste oficial (201/40 desbalanceado, 3 rodadas, Jetson): classes, rodadas e plataforma diferem; serve apenas para confirmar o checkpoint e antecipa o ponto operacional.

## 7. Linha do tempo da Fase 2

| # | Etapa | Resultado |
|---|---|---|
| 1 | Dataset SFT (est. 0–1) | 19.480 treino (4.870 pos + 14.610 neg, 3,0:1) / 3.668 val · 17 ambíguas · blacklist 402 pacientes · 5 gates |
| 2 | Exemplos JSONL (est. 2) | 36.654 exemplos · 0 falhas no self-check (parser v2) |
| 3 | QLoRA SFT no host (est. 3) | 3.654/3.654 steps · 3h26m39s · eval_loss 0.0188→0.0185→0.0181 (monótona) · epoch 3 vencedor |
| 4 | Confirmação F1 (est. 3b) | 500 imagens val · acc 64,2% · esp 93,6% · valid_json 100% · gate APPROVED |
| 5 | Export GGUF (est. 4) | merge 16-bit → F16 + Q4_K_M (receita Fase 1) + UD-equiv (mapa 444 tensores) · hashes verificados |
| 6 | Avaliação Jetson (est. 5) | 1.446 runs · 0 erros · 3h58 (Q4) + 3h22 (UD) · paridade 14/14 host↔edge |
| 7 | Consolidação (est. 6) | 3 McNemar exatos · tabelas + PDF · integração repo 0.3.0 |

## 8. Leituras para o artigo

- **Detecção disparou com o SFT:** sensibilidade +23.9 pts (Q4_K_M) e +33.8 pts (UD); F1(pos) 62.38→77.54 e 62.54→83.66 — em teste com 83% de positivos, o fine-tuning faz o modelo enxergar pneumonia onde o zero-shot errava.
- **Custo na classe minoritária:** especificidade caiu para 30,0%/15,0% com só 40 negativos no teste e ponto operacional movido para "presente"; na validação balanceada o perfil é o inverso (esp 93,6% / sens 34,8%) — o ponto operacional do SFT depende da prevalência, não de capacidade clínica.
- **Protocolo de implantação:** 0 abstenções, 100% unânime 3/3, 100% JSON válido e 100% alinhamento clínico nas duas variantes (Fase 1: 2,9–6,2% de abstenções; alinhamento 49–54%) — resultado de adesão formativa em si.
- **Energia e tempo:** −61% (Q4_K_M) e −48% (UD) de energia total; wall por imagem 37.8→18.3 s e 28.3→15.6 s.
- **UD-equiv pós-SFT:** segue mais rápida (wall −15%, TTFT −31%) e mais fria (TJ −4.7 °C) que a Q4_K_M; a escolha entre quantizações passa a pesar energia/latência.
- **Cautelas declaradas:** rótulos por proxy (Consolidation=1.0 ∪ Lung Opacity=1.0); treino single-seed (3407); paridade do mmproj entre quantizações declarada em pesos (439/439), não em bytes; confirmação (val/1 rodada) ≠ avaliação oficial (teste/3 rodadas).
