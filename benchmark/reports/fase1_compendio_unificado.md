# Compêndio da Fase 1 — Benchmark Zero-Shot no Jetson Orin Nano

> **Versão em Markdown** do `fase1_compendio_unificado.pdf` (PDF removido da repo na 0.3.8 — conteúdo preservado; gerador: `benchmark/scripts/build_compendio.py`).

MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · 241 imagens × 3 rodadas × 2 variantes GGUF = 1.446 runs · Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks
**Gerado em:** 10/12/2026 07:00 · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50)

## 1. Resumo executivo

Fase 1 completa. Amostra oficial: 241 PNGs (201 positivos / 40 negativos; 121 pacientes; razão 5.025:1; seed 3407) a partir de 40,967 registros BRAX, com blacklist de 402 PatientIDs para a Fase 2 (SFT). Motor: `llama-cli` (build b12842), 3 rodadas (`--temp 0.0`), `--perf`, captura pty. Resultados: Q4_K_M 51.45% de acurácia (7,77 h / 438 kJ) e UD-Q4_K_XL 49.79% (5,80 h / 294 kJ, saídas ~40% mais curtas). McNemar pareado: b=26, c=27, p = 1.000 — empate estatístico entre as quantizações. Zero truncamentos em 1.446 runs; unanimidade 3/3 de 97,1% / 93,8%. Host ocioso (reservado à Fase 2).

## 2. Dataset BRAX e coorte oficial

| Etapa | Registros | Pacientes | Observação |
|---|---|---|---|
| Total bruto (`master_spreadsheet_update.csv`) | 40,967 | 18,442 | Base completa (325 GB) |
| Candidatos positivos (1.0) | 774 | 380 | 58 sem PNG válido |
| Candidatos negativos limpos (0.0) | 42 | 22 | 2 cruzados removidos; 2 sem PNG |
| PNG válidos em disco | 756 | 379 | PIL verify |
| Amostra oficial (seed 3407) | 241 | 121 | 201 pos + 40 neg · 106,3 MB |
| Blacklist Fase 2 (SFT) | — | 402 | 380 pos + 22 neg limpos |

Portões: 241 arquivos == 241 linhas do manifest; zero PatientID cruzando classes; 121 pacientes do teste ⊂ 402 da blacklist; hierarquia BRAX preservada.

## 3. Protocolo de execução

| Parâmetro | Valor |
|---|---|
| Motor / build | llama.cpp `llama-cli` b12842 (commit a43d06ef9) — canônico, com `--image`/`--mmproj` |
| Modelos | medgemma-1.5-4b-Q4_K_M.gguf (2,49 GB) e medgemma-1.5-4b-it-UD-Q4_K_XL.gguf (2,54 GB) + mmproj-F16 (851 MB) |
| Flags | `--temp 0.0` · `-c 4096` · `-n 2048` · `-ngl 99` · `--single-turn` · `--perf` · `--no-display-prompt` |
| Repetições / voto | 3 rodadas por imagem; maioria simples ≥ 2/3; discordância 1-1-1 ou JSON inválido → ABSTENÇÃO (penalizada: FN p/ positivos, FP p/ negativos) |
| Parser clínico | último bloco `<think>`/`<answer>` após o eco; fallback JSON pós-`</think>` com flag `answer_tag_present` |
| Telemetria | tegrastats 200 ms: TJ/GPU/CPU, VDD_IN, memória unificada, frequência GPU; jetson_clocks estático |

## 4. Engenharia operacional (correções)

| # | Evento | Desfecho |
|---|---|---|
| 1 | SSH host→edge sem chave | chave `id_ed25519_audit`; paridade de scripts por SHA-256 |
| 2 | UD: 723/723 runs rc=1 (~0,11 s) | arquivo íntegro → falha do mtmd-cli experimental; arquivado em failed_run_v1/ |
| 3 | prefill/decode tps ausentes | mtmd não emite timings; `--perf` + rodapé [ Prompt \| Generation t/s ] |
| 4 | stdout vazio → fail-fast exit=0 | console do llama-cli vai ao /dev/tty → captura via pty.fork() com controlling terminal |
| 5 | UD sem tags `<answer>` | parser v2 (JSON após último `</think>`) + flag `answer_tag_present`; regressão na Q4_K_M idêntica (702/723) |

## 5. Resultados OVERALL (241 imagens, 3 rodadas)

| Métrica | Q4_K_M | UD-Q4_K_XL |
|---|---|---|
| Acurácia (%) | 51.45 | 49.79 |
| Sensibilidade (%) | 48.26 | 50.25 |
| Especificidade (%) | 67.5 | 47.5 |
| Precisão (+) (%) | 88.18 | 82.79 |
| F1 positivos (%) | 62.38 | 62.54 |
| F1 negativos (%) | 31.58 | 23.9 |
| Macro-F1 (%) | 46.98 | 43.22 |
| Acur. balanceada (%) | 57.88 | 48.87 |
| IC95 acurácia − | 45.17 | 43.53 |
| IC95 acurácia + | 57.69 | 56.06 |
| Abstenções (%) | 2.9 | 6.22 |
| Unânime 3/3 (%) | 97.1 | 93.78 |
| JSON válido (%) | 97.1 | 93.78 |
| Truncamento (%) | 0.0 | 0.0 |
| Alinhamento clínico (%) | 54.27 | 49.12 |
| Latência média (s) | 37.788 | 28.285 |
| Latência mediana (s) | 34.372 | 20.717 |
| TTFT médio (ms) | 10348.06 | 10667.64 |
| TTFT mediano (ms) | 8164.54 | 8631.24 |
| Decode mediano (tok/s) | 20.53 | 20.13 |
| Prefill mediano (tok/s) | 182.43 | 174.83 |

Acertos: Q4_K_M 124/241 (IC95 Wilson 45.2–57.7%) · UD 120/241 (43.5–56.1%). Matriz Q4_K_M: TP=97 FN=104 TN=27 FP=13.

## 6. Comparação pareada (McNemar exato)

|  | UD correta | UD errada |
|---|---|---|
| Q4_K_M correta | 89 | 26 |
| Q4_K_M errada | 27 | 77 |

Pares com ambas as predições válidas: 219/241 (abstenção em ≥1 variante: 22). Discordantes b=26 / c=27 → p = 1.0000: sem diferença estatisticamente significativa (α=5%). A escolha entre quantizações deve pesar energia e latência.

## 7. Estratos por ViewPosition (acurácia / sensibilidade / especificidade %)

| Projeção | n | Q4 acc | Q4 sens | Q4 esp | UD acc | UD sens | UD esp | Q4 abst | UD abst |
|---|---|---|---|---|---|---|---|---|---|
| VIEW_AP | 49 | 57.14 | 56.76 | 58.33 | 55.1 | 56.76 | 50.0 | 2.04 | 12.24 |
| VIEW_L | 59 | 42.37 | 33.33 | 81.82 | 47.46 | 45.83 | 54.55 | 0.0 | 3.39 |
| VIEW_PA | 42 | 61.9 | 58.33 | 83.33 | 57.14 | 52.78 | 83.33 | 2.38 | 7.14 |
| VIEW_RL | 11 | 63.64 | 57.14 | 75.0 | 36.36 | 42.86 | 25.0 | 0.0 | 0.0 |
| VIEW_n/d | 80 | 47.5 | 47.95 | 42.86 | 46.25 | 49.32 | 14.29 | 6.25 | 5.0 |

## 8. Estabilidade e robustez

| Indicador | Q4_K_M | UD-Q4_K_XL |
|---|---|---|
| Unânime 3/3 (%) | 97.1 | 93.78 |
| Abstenções (%) | 2.9 | 6.22 |
| JSON válido nas rodadas (%) | 97.1 | 93.78 |
| Truncamentos (de 723) | 0 | 0 |
| Consistência semântica (média Jaccard) | 1.000 | 1.000 |
| Alinhamento clínico `<think>`↔`<answer>` (%) | 54.27 | 49.12 |
| Aderência ao esquema `<answer>` (runs) | 723/723 | 180/723 |

## 9. Telemetria física (médias por imagem, 241 janelas)

| Indicador | Q4_K_M | UD-Q4_K_XL |
|---|---|---|
| TJ médio / mediano / máx (°C) | 60.7 / 60.7 / 64.2 | 61.7 / 61.6 / 66.6 |
| CPU máx (°C) | 62.0 | 64.5 |
| Potência média VDD_IN (W) | 15.91 | 13.44 |
| Potência pico (W) | 20.4 | 20.2 |
| Energia total da sessão (kJ) | 438 | 294 |
| Energia por exame (kJ) | 1.82 | 1.22 |
| Memória unificada pico (GB) | 5.43 | 5.50 |
| GPU média (MHz) / utilização (%) | 1015 / 68 | 1016 / 48 |
| Duração total (h) | 7.766 | 5.802 |

## 10. Mapa de artefatos (host: `~/benchmarks/medgemma_fase1_base/`)

| Caminho | Conteúdo |
|---|---|
| `manifests/` | manifest oficial (241 linhas) · blacklist (402 IDs) · auditoria JSON (seed 3407) |
| `images/` (102 MB) | 241 PNGs do teste (201 pos / 40 neg), hierarquia BRAX preservada |
| `results/jetson_q4_k_m/` (69 MB) | 723 raw_runs · 241 consolidated · 4 sumários · tegrastats · partial_run_v1/v2 |
| `results/jetson_ud_q4_k_xl/` (81 MB) | idem · failed_run_v1 (histórico mtmd) · partial_run_v2 |
| `results/comparacao_q4_k_m_vs_ud.csv` | 241 pares por imagem (predições, acertos, unanimidade, latências) |
| `results/*.zip` | bundles das duas pastas (5,4 MB e 6,8 MB) |
| `results/host_bf16/` · `host_q4_k_m/` | placeholders vazios — Fase 2 (fine-tuning no host) |
| `reports/` | dataset · operacional · final · **compêndio (este arquivo)** |
| `scripts/` | dataset · benchmark · 4 geradores de relatório · launchers Jetson · watch_progress.sh |

## 11. Leituras para o artigo

- **Paridade entre quantizações:** acurácias empatadas no pareado (McNemar p = 1.000); a UD entrega 294 kJ vs 438 kJ (−33%) e latência mediana de 20,7 s vs 34,4 s (−40%) — o critério de escolha recai sobre energia/latência vs especificidade (67,5% vs 47,5%).
- **Sensibilidade zero-shot ~48–50% em ambas** — gap claro frente ao regime supervised, sustentando a Fase 2 (SFT/QLoRA no host com a blacklist de 402 pacientes).
- **Estabilidade notável sob greedy decoding:** consistência semântica Jaccard = 1,000 nas duas variantes; unanimidade ≥ 93%; zero truncamentos com -n 2048.
- **Aderência ao formato distingue os modelos:** Q4_K_M 723/723 com `<answer>`; a UD 180/723 (JSON válido sem tags) — métrica `answer_tag_present` captura isso sem perder predições.
- **Envelope térmico/energético folgado:** TJ máx 64–67 °C e ~13–16 W médios dentro dos 25 W travados; frequência GPU estável em ~1015 MHz (jetson_clocks) — sem throttling.
- **Reprodutibilidade:** scripts com paridade SHA-256 host↔edge, seed 3407 documentado, tudo arquivado (nada apagado), CSVs por imagem para qualquer reanálise.

## 12. Próximos passos (Fase 2 — SFT/QLoRA no host)

- Fine-tuning MedGemma 1.5 4B no host (RTX 4090), excluídos os 402 PatientIDs da blacklist.
- Reavaliar o mesmo teste de 241 imagens pós-tuning com protocolo idêntico (mesmo parser/motor/flags) → paridade total Fase 1 × Fase 2.
- Opcional: paridade host_q4_k_m / host_bf16 (diretórios preservados) se a grade de plataformas for exigida.
