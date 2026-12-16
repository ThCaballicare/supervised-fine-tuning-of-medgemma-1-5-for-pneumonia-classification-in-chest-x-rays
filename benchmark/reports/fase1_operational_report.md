# Relatório Operacional e de Preparação — Fase 1

> **Versão em Markdown** do `fase1_operational_report.pdf` (PDF removido da repo na 0.3.8 — conteúdo preservado; gerador: `benchmark/scripts/build_ops_report.py`).

**Projeto:** Viabilidade de Vision-Language Models (MedGemma 1.5 4B) em Computação de Borda para Análise Auxiliar Offline de Raio-X de Tórax (Pneumonia) — BRAX v1.1.0
**Gerado em:** 08/12/2026 23:48 · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50, Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks)

## 1. Resumo executivo

Esta fase consolida (a) a construção da amostra oficial de benchmark a partir do BRAX v1.1.0 (325 GB; 40,967 registros; 241 PNGs / 121 pacientes; proporção 5.025:1; blacklist de 402 PatientIDs) e (b) a engenharia operacional da execução no edge: correções de motor de inferência, instrumentação de métricas e telemetria, com o lote `jetson_q4_k_m` em execução com métricas completas (2/241 imagens consolidadas no momento desta geração). Nenhum artefato original foi apagado — todas as rodadas superadas foram arquivadas.

## 2. Dataset BRAX e coorte oficial (Fase 1)

| Etapa | Registros | Pacientes | Observação |
|---|---|---|---|
| Total bruto (`master_spreadsheet_update.csv`) | 40,967 | 18,442 | Base completa |
| Candidatos positivos (1.0) | 774 | 380 | 58 sem PNG válido |
| Candidatos negativos limpos (0.0) | 42 | 22 | 2 pacientes cruzados removidos; 2 sem PNG |
| PNG válidos em disco | 756 | 379 | PIL verify (Pillow 13) |
| Amostra oficial (seed 3407) | 241 | 121 | 201 pos + 40 neg |
| Blacklist Fase 2 (SFT) | — | 402 | 380 pos + 22 neg limpos |

Portões de validação: 241 arquivos == 241 linhas do manifest; zero PatientID cruzando classes; 121 pacientes do teste ⊂ 402 da blacklist; 0 linhas sem arquivo físico; hierarquia `/Study/…/image-*.png` preservada; 106,3 MB copiados fisicamente.

## 3. Linha do tempo operacional (engineered corrections)

| # | Evento | Desfecho / evidência |
|---|---|---|
| 1 | Acesso SSH host→edge sem chave | Chave de auditoria (`id_ed25519_audit`, sem passphrase) autorizada via ssh-copy-id; `ssh -o IdentitiesOnly=yes` operacional |
| 2 | Divergência host↔Jetson do script | scp com paridade por SHA-256; hash final da execução: `9fe53785…` |
| 3 | UD-Q4_K_XL: 723/723 runs com rc=1 (~0,11 s) | Arquivo íntegro (sha256 confere) e GGUF v3/444 tensors válido → falha específica do `llama-mtmd-cli` experimental; arquivado em `failed_run_v1/` |
| 4 | prefill/decode tps sempre None | Causa raiz: mtmd-cli não emite timings; `--perf` padrão false; `llama_perf_context_print` existe (llama-context.cpp:5111) |
| 5 | Troca de motor: `llama-mtmd-cli` → `llama-cli` canônico | Suporta `--image`/`--mmproj`; imprime rodapé `--perf` [ Prompt: X t/s \| Generation: Y t/s ]; carrega a UD sem erro |
| 6 | Flags adicionadas: `--perf`, `--no-display-prompt`, `--single-turn` | Anti-trava de stdin; stdout limpo (TTFT true); timings gravados |
| 7 | Console do llama-cli escreve em /dev/tty (stdout vazio → fail-fast exit=0) | Captura via pty; `pty.fork()` com controlling terminal = pty → todo o console capturado |
| 8 | Relançamento final (23:43:58) | run 1: rc=0, prefill 182,5 t/s, decode 20,4 t/s, JSON 3/3; [1/241] unânime; [2/241] em curso |

## 4. Estado verificado da execução (jetson_q4_k_m)

| Indicador (imagem POS-0001, GT=1) | Valor |
|---|---|
| Votos / resultado | [1, 1, 1] → Pneumonia presente (unânime 3/3) |
| Prefill (rodapé `--perf`) | 182,2 tokens/s (média das 3 rodadas) |
| Decode | 20,4 tokens/s |
| TTFT (processo → 1º caractere gerado) | 5,96 s (load + codificação visual mmproj + prefill) |
| Latência por rodada (wall) | ~31 s |
| Memória unificada (pico) | 5,36 GB / 8 GB |
| Temperatura TJ (máx) | 59,6 °C |
| Potência VDD_IN (média/pico janela) | 17,5 W (regime 25 W MAXN_SUPER) |
| Progresso na geração deste relatório | 2 / 241 consolidadas · 8 raw runs |
| ETA estimado | ~6,5 h para as 241 imagens (≈06:30), depois jetson_ud_q4_k_xl |

## 5. Artefatos (criados/arquivados — nada apagado)

| Caminho | Conteúdo |
|---|---|
| `images/positive/` · `images/negative/` | 201 + 40 PNGs (102 MB), hierarquia preservada |
| `manifests/fase1_test_manifest.csv` | 241 linhas com metadados clínicos completos |
| `manifests/excluded_patient_ids.txt` | 402 PatientIDs bloqueados para o SFT |
| `manifests/dataset_audit_summary.json` | Auditoria 325 GB vs amostra, seed, proporção, PNGs ausentes |
| `results/jetson_q4_k_m/` | Lote em curso (raw_runs.jsonl, consolidated_predictions.jsonl, tegrastats.log) |
| `results/jetson_q4_k_m/partial_run_v1/` | 9 imagens (motor mtmd-cli, sem timings) |
| `results/jetson_q4_k_m/partial_run_v2/` | Rodadas mtmd/llama-cli com stdout vazio (arquivadas) |
| `results/jetson_ud_q4_k_xl/failed_run_v1/` | 723 runs rc=1 do mtmd-cli (histórico do diagnóstico) |
| `scripts/` | build_fase1_dataset.py · build_fase1_report.py · run_fase1_benchmark.py · build_ops_report.py · rerun_jetson_pair.sh |
| `reports/` | fase1_dataset_report.pdf · fase1_operational_report.pdf (este arquivo) |

## 6. Notas metodológicas para o artigo

- **Motor de inferência:** `llama-mtmd-cli` (build 12842, commit a43d06ef9) é o CLI experimental multimodal; a execução padrão usa o `llama-cli` canônico da mesma build, com `--perf` (timings internos), `--no-display-prompt` (stdout limpo) e `--single-turn` (saída após uma resposta). O próprio log do mtmd recomenda o `llama-cli` para uso normal.
- **Vazão (prefill/decode):** lida do rodapé `--perf` do próprio motor (`[ Prompt: X t/s | Generation: Y t/s ]`), com parser de timings derivado por cálculo (tokens/ms) como fallback — à prova de mudança de formato de log.
- **TTFT:** tempo do início do processo até o primeiro caractere gerado após o eco do prompt (inclui load do modelo e codificação visual do mmproj via pty capturado).
- **VDD_IN:** potência do módulo inteiro (SoC + GPU + CPU + DRAM), amostrada a cada 200 ms pelo tegrastats; energia por exame = potência média × duração.
- **Parser clínico:** extrai o último bloco `</think>/<answer>` (robusto ao eco do prompt, que contém as tags abertas no template) e normaliza `presente/ausente` (+ sinônimos) para 1/0.
- **Abstenções:** discordância 1-1-1 ou JSON inválido nas 3 rodadas → ABSTENÇÃO, penalizada como FN (positivos) e FP (negativos) na matriz consolidada.
- **Votação:** maioria simples ≥ 2/3 a `--temp 0.0`; concordância unânime 3/3 reportada como indicador de estabilidade.
- **Regime energético:** 25 W (MAXN_SUPER) com `jetson_clocks` (frequências estáticas, DVFS suprimido); estado capturado em `hw_profile_captured` do JSON final.

## 7. Próximos passos

- Monitoramento passivo do `jetson_q4_k_m` (marcos por SSH; alarmes de truncamento, TJ, abstenções).
- `jetson_ud_q4_k_xl` na sequência da mesma cadeia tmux — o `llama-cli` já carregou este GGUF sem erro, portanto a rerun deve completar as 723 runs.
- Execuções do host com paridade de motor: `host_q4_k_m` via `~/llama.cpp/build/bin/llama-cli` (mesmas flags) e `host_bf16` (PyTorch/Transformers BF16).
- rsync de `results/` edge→host; `sudo chown` já encadeado ao final da cadeia tmux.
- Consolidação analítica: métricas pareadas, McNemar/Fisher entre os 4 motores, estratificação por `ViewPosition`, e relatório final do artigo.
