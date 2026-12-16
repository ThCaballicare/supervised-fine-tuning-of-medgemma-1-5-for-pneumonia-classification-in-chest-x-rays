# Relatório de Preparação do Dataset — Fase 1

> **Versão em Markdown** do `fase1_dataset_report.pdf` (PDF removido da repo na 0.3.8 — conteúdo preservado; gerador: `benchmark/scripts/build_fase1_report.py`).

**Projeto:** Viabilidade de Vision-Language Models (MedGemma 1.5 4B) em Computação de Borda para Análise Auxiliar Offline de Raio-X de Tórax (Pneumonia) — BRAX v1.1.0
**Gerado em:** 08/12/2026 21:08 · seed de amostragem = 3407 · Pillow 13.0.0 · host `thx570` (NixOS)

## 1. Resumo executivo

A partir do dataset BRAX v1.1.0 local (325 GB; 40,967 registros / 18,442 pacientes), foi construída a amostra de benchmark da Fase 1 em `~/benchmarks/medgemma_fase1_base/`: 241 radiografias PNG (201 positivas de 100 pacientes e 40 negativas de 21 pacientes), proporção 5.025:1 (pos:neg), 106.3 MB copiados fisicamente. Nenhuma classe contém paciente duplicado entre classes (vazamento bloqueado), e 402 PatientIDs foram reservados (blacklist) para a Fase 2 (SFT/QLoRA). Somente artefatos e cópias foram criados — nada foi apagado.

## 2. Auditoria do BRAX local (325 GB)

| Classe (Pneumonia) | Registros | Pacientes | PNG válidos | Pacientes c/ PNG | Tamanho aprox. |
|---|---|---|---|---|---|
| Positivo  1.0 | 774 | 380 | 716 | 358 | ~317 MB |
| Negativo  0.0 (limpos) | 42 | 22 | 40 | 21 | ~17 MB |
| Incerto  -1.0 | 0 | 0 | — | — | — |
| Sem anotação (vazio) | 40,151 | — | — | — | — |

Excluídos por PNG ausente/ilegível: 58 registros positivos e 2 negativos (listados em `dataset_audit_summary.json`). 2 pacientes negativos também apareciam como positivos e foram removidos da classe 0 (regra anti-vazamento). Validação de PNG: existência + assinatura + decodificação via `PIL.Image.open().verify()` (Pillow 13.0.0).

## 3. Regras aplicadas (protocolo Benchmark1.md)

- **Entrada:** apenas PNG fisicamente presentes e legíveis (hierarquia preservada; redimensionamento 896×896 feito pelo processador do modelo).
- **Positivo (1):** `Pneumonia == 1.0`. **Negativo (0):** `Pneumonia == 0.0` com PatientID ausente de qualquer registro 1.0/-1.0.
- **Exclusões:** registros -1.0 e sem anotação (ausência de menção ≠ exame negativo).
- **Split por paciente:** nenhum PatientID simultaneamente em positivo e negativo.
- **Amostragem:** 100% dos negativos válidos + 100 pacientes positivos sorteados (seed 3407, agrupados por PatientID; todos os PNGs válidos de cada paciente sorteado entram).
- **Blacklist Fase 2:** todos os 402 candidatos (380 pos + 22 neg limpos), incluindo quem não tem PNG.

## 4. Composição da amostra final (manifest oficial)

| Dimensão | Pneumonia 1 (n=201) | Pneumonia 0 (n=40) |
|---|---|---|
| Pacientes | 100 | 21 |
| Sexo F | 113 | 23 |
| Sexo M | 88 | 17 |
| Idade <20 | 124 | 23 |
| Idade 20–39 | 14 | 4 |
| Idade 40–59 | 16 | 3 |
| Idade 60–79 | 18 | 6 |
| Idade 80+ | 20 | 0 |
| Idade n/d | 9 | 4 |
| Views (AP/PA/L/RL/n/d) | 37/36/48/7/73 | 12/6/11/4/7 |

## 5. Artefatos criados (nenhuma exclusão)

| Artefato | Conteúdo |
|---|---|
| `images/positive/` | 201 PNGs · 100 pacientes · hierarquia `<PatientID>/Study/…` preservada |
| `images/negative/` | 40 PNGs · 21 pacientes |
| `manifests/fase1_test_manifest.csv` | 241 linhas · image_id, PatientID, label, rel_path, src_path + metadados clínicos completos |
| `manifests/excluded_patient_ids.txt` | 402 PatientIDs bloqueados para o SFT (Fase 2) |
| `manifests/dataset_audit_summary.json` | auditoria 325 GB vs amostra, seed, proporção, PNGs ausentes |
| `results/{host_bf16, host_q4_k_m, jetson_q4_k_m, jetson_ud_q4_k_xl}/` | diretórios prontos para as 4 execuções |
| `scripts/` | `build_fase1_dataset.py` · `build_fase1_report.py` — pipeline reprodutível (seed 3407) |

## 6. Portões de validação

| Verificação | Resultado |
|---|---|
| Arquivos em `images/` == linhas do manifest | 241 == 241 ✓ |
| Manifest sem PatientID em ambas as classes | 0 pacientes cruzados ✓ |
| Todos os pacientes do manifest na blacklist | 121 ⊂ 402 ✓ |
| Toda linha do manifest tem arquivo físico | 0 ausentes ✓ |
| Amostragem determinística (seed 3407) | 100 pacientes sorteados ✓ |

## 7. Próximos passos (execução do benchmark)

a) rsync de `~/benchmarks/medgemma_fase1_base/` para `thcaballicare@192.168.1.8` (Jetson Orin Nano 8 GB);
b) modo de energia 15 W (`sudo nvpmodel -m 0`);
c) 241 imagens × 3 rodadas × 4 motores (host BF16/Q4_K_M; Jetson Q4_K_M/UD-Q4_K_XL) com telemetria (latência, tokens/s, consumo) em `results/`;
d) métricas clínicas (sensibilidade, especificidade, AUC) zero-shot;
e) Fase 2 (SFT/QLoRA) usando exclusivamente os PatientIDs fora da blacklist.
