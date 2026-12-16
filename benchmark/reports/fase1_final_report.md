# Relatório Final da Fase 1 — Benchmark Zero-Shot no Jetson Orin Nano

> **Versão em Markdown** do `fase1_final_report.pdf` (PDF removido da repo na 0.3.8 — conteúdo preservado; gerador: `benchmark/scripts/build_final_report.py`).

MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · par de variantes GGUF em `llama-cli` (build b12842) · Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks
**Gerado em:** 09/12/2026 17:13 · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50)

## 1. Resumo executivo

Benchmark zero-shot completo: 241 imagens (201 positivos / 40 negativos; 121 pacientes) × 3 rodadas (seed 3407, `--temp 0.0`) em cada uma das duas variantes GGUF, 1446 runs totais no edge. A Q4_K_M atingiu acurácia de 51.45% em 7,77 h / 438 kJ; a UD-Q4_K_XL, 49.79% em 5,80 h / 294 kJ com saídas ~40% mais curtas (latência mediana 20.717 s vs 34.372 s). Teste de McNemar sobre 219 pares não-abstenção: 26 discordantes a favor da Q4_K_M vs 27 a favor da UD → p = 1.000 (sem diferença estatisticamente significativa). O host (RTX 4090) permanece ocioso nesta fase — papel reservado à Fase 2 (SFT/QLoRA).

## 2. Resultados — Q4_K_M vs UD-Q4_K_XL (OVERALL, 241 imagens)

| Métrica | Q4_K_M | UD-Q4_K_XL |
|---|---|---|
| Acurácia (%) | 51.45 | 49.79 |
| Sensibilidade (%) | 48.26 | 50.25 |
| Especificidade (%) | 67.5 | 47.5 |
| F1 positivos (%) | 62.38 | 62.54 |
| Macro-F1 (%) | 46.98 | 43.22 |
| Acurácia balanceada (%) | 57.88 | 48.87 |
| Abstenções (%) | 2.9 | 6.22 |
| Unânime 3/3 (%) | 97.1 | 93.78 |
| JSON válido (%) | 97.1 | 93.78 |
| Truncamento (%) | 0.0 | 0.0 |
| Alinhamento clínico (%) | 54.27 | 49.12 |
| Latência mediana (s) | 34.372 | 20.717 |
| TTFT mediana (ms) | 8164.54 | 8631.24 |
| Decode mediano (tok/s) | 20.53 | 20.13 |
| Prefill mediano (tok/s) | 182.43 | 174.83 |
| Potência média (W) | 15.68 | 14.09 |
| TJ máximo (°C) | 64.187 | 66.562 |
| Energia total (J) | 438437.38 | 294213.74 |
| Memória pico (GB) | 5.43 | 5.501 |
| Duração total (h) | 7.766 | 5.802 |

IC 95% Wilson (acurácia): Q4_K_M (45.2, 57.7) · UD (43.5, 56.1).

## 3. Comparação pareada por imagem (McNemar exato)

|  | UD correta | UD errada |
|---|---|---|
| Q4_K_M correta | 89 | 26 |
| Q4_K_M errada | 27 | 77 |

Pares com ambas as predições válidas: 219/241 (abstenção em ≥1 variante: 22 imagens; Q4_K_M: 7 · UD: 15). Discordantes: b=26 (só Q4_K_M acerta), c=27 (só UD acerta). Binomial exata bilateral: p = 1.0000 → sem diferença estatisticamente significativa ao nível de 5%.

## 4. Estratos por ViewPosition (acurácia % / n)

| Projeção | n | Q4_K_M acc | UD acc | Q4_K_M sens | UD sens | Q4_K_M esp | UD esp |
|---|---|---|---|---|---|---|---|
| VIEW_AP | 49 | 57.14 | 55.1 | 56.76 | 56.76 | 58.33 | 50.0 |
| VIEW_L | 59 | 42.37 | 47.46 | 33.33 | 45.83 | 81.82 | 54.55 |
| VIEW_PA | 42 | 61.9 | 57.14 | 58.33 | 52.78 | 83.33 | 83.33 |
| VIEW_RL | 11 | 63.64 | 36.36 | 57.14 | 42.86 | 75.0 | 25.0 |
| VIEW_n/d | 80 | 47.5 | 46.25 | 47.95 | 49.32 | 42.86 | 14.29 |

## 5. Desempenho pareado (médias por imagem, 241 imagens)

| Indicador | Q4_K_M | UD-Q4_K_XL | ∆ (UD − Q4_K_M) |
|---|---|---|---|
| Wall medio/run (s) | 37.8 | 28.3 | -9.5 |
| TTFT medio (ms) | 10348 | 10668 | +320 |
| Decode medio (tok/s) | 20.52 | 20.11 | -0.41 |
| Aderência `<answer>` (runs) | 723/723 | 180/723 | -543 |

## 6. Linha do tempo do que foi feito

| # | Etapa | Resultado |
|---|---|---|
| 1 | Amostra BRAX v1.1.0 (seed 3407) | 241 PNGs (201 pos/100 pac · 40 neg/21 pac), ratio 5,025:1, 106,3 MB; blacklist 402 PatientIDs p/ Fase 2 |
| 2 | Acesso SSH host→edge | chave de auditoria `id_ed25519_audit`; paridade de scripts por SHA-256 |
| 3 | Diagnóstico mtmd-cli (723 runs rc=1) | arquivo íntegro; falha específica do CLI experimental → troca para `llama-cli` canônico |
| 4 | Timings ausentes | `--perf` + rodapé [ Prompt/Generation t/s ]; parser de fallback |
| 5 | stdout vazio (fail-fast exit=0) | console do llama-cli vai ao /dev/tty → captura via `pty.fork()` com controlling terminal |
| 6 | UD sem tags `<answer>` | parser v2: JSON após último `</think>` + flag `answer_tag_present`; regressão na Q4_K_M idêntica (702/723) |
| 7 | Execução Q4_K_M | 241/241 · 723 runs · 7,77 h · 438 kJ · 0 truncamentos |
| 8 | Execução UD-Q4_K_XL | 241/241 · 723 runs · 5,80 h · 294 kJ · 0 truncamentos |
| 9 | Consolidação | rsync edge→host; artefato pareado `comparacao_q4_k_m_vs_ud.csv`; este relatório |

## 7. Artefatos finais

| Caminho | Conteúdo |
|---|---|
| `manifests/` (3 arquivos) | manifest oficial (241 linhas), blacklist (402), auditoria JSON |
| `images/` (241 PNGs) | teste Fase 1, hierarquia BRAX preservada |
| `results/jetson_q4_k_m/` | raw_runs (723), consolidated (241), summary metrics/CSV/MD/JSON, tegrastats |
| `results/jetson_ud_q4_k_xl/` | idem (723 runs) + failed_run_v1/ (histórico mtmd) + partial_run_v2/ |
| `results/comparacao_q4_k_m_vs_ud.csv` | 241 pares por imagem: predições, acertos, unanimidade, latências |
| `reports/` | fase1_dataset_report.pdf · fase1_operational_report.pdf · fase1_final_report.pdf (este) |
| `scripts/` | build_fase1_dataset.py · build_fase1_report.py · run_fase1_benchmark.py · build_ops_report.py · build_final_report.py · watch_progress.sh |

## 8. Leituras para o artigo

- **Paridade entre quantizações:** Q4_K_M e UD-Q4_K_XL empatam em acurácia (McNemar p = 1.000); a escolha entre elas deve pesar energia/latência, não desempenho clínico.
- **Custo energético:** a UD consumiu 294 kJ vs 438 kJ (−33%) — saídas ~40% mais curtas na mesma taxa de decode (~20 tok/s) em 25 W travado.
- **Aderência ao formato:** Q4_K_M seguiu o esquema `<answer>` em 723/723 runs; a UD emite JSON válido sem as tags — parser tolerante preserva a predição e a métrica `answer_tag_present` quantifica a aderência.
- **Estabilidade:** unanimidade 3/3 de 97,1% (Q4_K_M) e 93,8% (UD) mesmo com `--temp 0.0`; zero truncamentos em 1.446 runs com `-n 2048`.
- **Térmico/energético:** TJ máx 64–67 °C e 14–16 W médios — folga ampla do envelope de 25 W; sem throttling (frequências estáticas via jetson_clocks).
- **Sensibilidade ~48–50% em ambas:** o gap de desempenho vs literatura supervised reforça o papel da Fase 2 (SFT/QLoRA no host, com os 402 pacientes em blacklist).

## 9. Próximos passos (Fase 2)

- SFT/QLoRA com MedGemma 1.5 4B no host (RTX 4090), excluídos os 402 PatientIDs da blacklist.
- Reavaliar o mesmo teste de 241 imagens pós-fine-tuning (mesmo parser/protocolo → paridade total).
- Opcional: paridade `host_q4_k_m`/`host_bf16` (diretórios preservados vazios) se o artigo pedir a grade de plataformas.
