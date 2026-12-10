# Relatório Técnico — Preparação e Execução do Benchmark Fase 1 (Modelos Base Zero-Shot)

**Projeto:** Viabilidade de *Vision-Language Models* (MedGemma 1.5 4B) em Computação de Borda para Análise Auxiliar Offline de Raio-X de Tórax (Pneumonia)  
**Data de Consolidação:** 08 de dezembro de 2026  
**Status Atual:** Em execução no dispositivo de borda (`thx570nano` — NVIDIA Jetson Orin Nano 8 GB @ 25 W `MAXN_SUPER` + `jetson_clocks`)

---

## 1. Resumo Executivo

Nesta etapa, o protocolo experimental da **Fase 1 (Avaliação Basal *Zero-Shot*)** foi integralmente alinhado à metodologia do artigo científico, eliminando divergências identificadas na rodada exploratória anterior (como o truncamento em 1.024 tokens, ausência de votação tripla, falta de telemetria de memória/energia e ambiguidade de nomenclatura).

Foram executadas quatro frentes principais:
1. **Auditoria e Curadoria do Dataset BRAX v1.1.0 (325 GB locais):** Construção de uma coorte controlada de **241 radiografias PNG (121 pacientes)** com proporção `5,025:1` (201 positivas e 40 negativas) e isolamento rigoroso de **402 `PatientID`s** (*blacklist*) para impedir vazamento de dados (*data leakage*) no futuro ajuste fino (Fase 2).
2. **Padronização de Nomenclatura das Quantizações:** Distinção explícita entre **`llama.cpp Q4_K_M`** (quantização pós-treinamento padrão gerada via `llama-quantize` a partir dos pesos `F16`) e **`Unsloth UD-Q4_K_XL`** (quantização dinâmica por camada distribuída pela plataforma Unsloth), compartilhando o projetor visual **`mmproj-F16`**.
3. **Remodelagem do Regime Energético e de Clocks:** Padronização da execução embarcada no perfil de potência máxima de **25 W (`MAXN_SUPER`)** combinado ao utilitário **`jetson_clocks`** travado em frequência máxima estática, suprimindo oscilações de escalonamento dinâmico (DVFS).
4. **Instrumentação Completa e Execução Automatizada (`run_fase1_benchmark.py`):** Implementação do pipeline pareado com `temperature = 0.0`, limite de `2.048` tokens, **3 execuções independentes por imagem**, prompt estruturado (`<think>` + `<answer>` JSON), telemetria contínua via `tegrastats` (`200 ms`) e exportação automática de relatórios em JSON, CSV e Markdown.

---

## 2. Auditoria do Dataset BRAX v1.1.0 e Coorte da Fase 1

A partir da base local armazenada no host `thx570` (`~/Documents/physionet.org/files/brax/1.1.0`, totalizando 325 GB, 40.967 registros e 18.442 pacientes), aplicou-se o pipeline determinístico (`seed = 3407`) que preservou integralmente os arquivos originais e gerou uma cópia autocontida em `~/benchmarks/medgemma_fase1_base/`.

### 2.1 Funil de Elegibilidade e Controle Anti-Vazamento

| Categoria / Filtro Aplicado | Registros | Pacientes | Observação Metodológica |
| :--- | :---: | :---: | :--- |
| **Total bruto no `master_spreadsheet_update.csv`** | 40.967 | 18.442 | Base completa BRAX v1.1.0 |
| **Sem anotação de Pneumonia (`NaN` / vazio)** | 40.151 | — | Excluídos (ausência de menção $\neq$ negativo) |
| **Rótulo incerto (`Pneumonia = -1.0`)** | 0 | 0 | Regra de exclusão mantida |
| **Candidatos Positivos (`Pneumonia = 1.0`)** | 774 | 380 | 58 excluídos por PNG ausente/ilegível |
| **Candidatos Negativos (`Pneumonia = 0.0` limpos)** | 42 | 22 | 2 pacientes cruzados removidos; 2 sem PNG |
| **PNGs válidos disponíveis no disco local** | 756 | 379 | 716 positivos (358 pac.) + 40 negativos (21 pac.) |
| **Amostra Oficial Fase 1 (`fase1_test_manifest.csv`)** | **241** | **121** | **201 positivos (100 pac.) + 40 negativos (21 pac.)** |
| **Blacklist reservada (`excluded_patient_ids.txt`)** | — | **402** | $380\text{ pos} + 22\text{ neg}$ bloqueados para o SFT (Fase 2) |

### 2.2 Portões de Validação Aprovados
* **Integridade física:** $241 == 241$ arquivos PNG validados via `PIL.Image.open().verify()` (Pillow 13.0.0), ocupando `106,3 MB` com hierarquia `<PatientID>/Study/.../image-*.png` preservada.
* **Zero vazamento intrapaciente:** Nenhum `PatientID` presente simultaneamente nas classes `1` e `0`; todos os 121 pacientes do conjunto de teste estão estritamente contidos na *blacklist* de 402 pacientes ($121 \subset 402$).

---

## 3. Infraestrutura de Hardware, Software e Variantes Avaliadas

### 3.1 Ambiente de Execução
* **Host (`thx570` — NixOS):** GPU NVIDIA GeForce RTX 4090 (24 GB VRAM GDDR6X), binário `llama-mtmd-cli` (x86_64) e ambiente PyTorch/Transformers em `bfloat16`.
* **Dispositivo de Borda (`thx570nano` — `192.168.1.50`):** NVIDIA Jetson Orin Nano Super Developer Kit (8 GB RAM unificada, CPU ARM Cortex-A78AE, GPU Ampere 1024 núcleos CUDA), Ubuntu 24.04.4 LTS (`aarch64`), motor `llama.cpp` compilado com backend CUDA, configurado em **25 W (`MAXN_SUPER`)** com **`jetson_clocks`** ativo.

### 3.2 Matriz de Modelos Base (*Zero-Shot*)

| Subdiretório de Saída | Rótulo Padronizado | Plataforma | Especificação Técnica |
| :--- | :--- | :--- | :--- |
| `jetson_q4_k_m` | **`llama.cpp Q4_K_M`** | Jetson Orin Nano (25 W) | Quantização PTQ padrão (`llama-quantize`, `2,37 GB`) + `mmproj-F16` (`812 MB`) |
| `jetson_ud_q4_k_xl` | **`Unsloth UD-Q4_K_XL`** | Jetson Orin Nano (25 W) | Quantização dinâmica por camada (`2,54 GB`) + `mmproj-F16` (`812 MB`) |
| `host_q4_k_m` | **`llama.cpp Q4_K_M (Host)`** | Host RTX 4090 | Controle de paridade numérica (`x86_64` vs. `aarch64`) |
| `host_bf16` | **`MedGemma 1.5 4B BF16`** | Host RTX 4090 | Teto de referência não quantizado (`safetensors`, `8,1 GB`) |

---

## 4. Protocolo de Inferência e Métricas Instrumentadas

O script `scripts/run_fase1_benchmark.py` (atualmente em execução no Jetson dentro da sessão `tmux` `bench_25w`) implementa integralmente os requisitos da Seção 3 da metodologia:

### 4.1 Parâmetros de Decodificação e Prompt Estruturado
* **Prompt *Reason-then-Summarize* (Português Brasileiro):** Instrui o modelo a descrever os achados radiográficos visuais entre `<think>` e `</think>` antes de emitir o diagnóstico estruturado em JSON dentro de `<answer>` e `</answer>` (`{"pneumonia": "presente" ou "ausente", "confianca": ..., "achado_principal": ...}`).
* **Controle Estocástico:** `temperature = 0.0`, janela de contexto `c = 4096`, limite de geração `n = 2048` tokens (eliminando o gargalo de truncamento observado em `1.024` tokens) e **3 execuções consecutivas e independentes** por radiografia (`241 × 3 = 723` inferências por modelo).
* **Consolidação por Votação Majoritária:** Decisão final definida por maioria simples ($\ge 2/3$). Discordâncias absolutas entre as 3 rodadas ou falhas de esquema JSON são classificadas como **`ABSTENCAO`** e penalizadas formalmente como erro (`FN` para positivos e `FP` para negativos).

### 4.2 Indicadores Coletados Automaticamente
1. **Eficácia Diagnóstica Clínica:** **Micro F1-Score**, **Macro F1-Score**, F1 Positivo, F1 Negativo, Acurácia Global, Acurácia Balanceada, Sensibilidade (Recall), Especificidade, Precisão (PPV), Intervalos de Confiança de 95% (Wilson) e Matriz de Confusão penalizada, além de estratificação por incidência radiográfica (`ViewPosition`).
2. **Estabilidade e Alinhamento Clínico:** Taxa de concordância unânime (`3/3`), taxa de abstenção, taxa de JSON válido, taxa de truncamento, **Consistência Semântica** inter-rodadas (similaridade de Jaccard entre os textos de `<think>`) e **Alinhamento Clínico** (coerência entre os termos radiográficos em `<think>` e o rótulo JSON em `<answer>`).
3. **Desempenho do Motor (`llama.cpp`):** *Time-to-First-Token* (**TTFT** em ms via *streaming* de `stdout`), velocidade de **Prefill** (`tokens/s`), velocidade de **Decode** (`tokens/s`), contagem de tokens de entrada/saída e latência total por exame (média e mediana em segundos).
4. **Telemetria Física de Hardware (`tegrastats` @ 200 ms):** Baseline *idle* de 15 segundos seguido de amostragem contínua de **Memória Unificada (pico e média em GB)**, **Temperaturas (`TJ`, `GPU`, `CPU` em °C)**, **Potência (`VDD_IN` média e pico em W)**, **Energia consumida por exame (Joules)** e **Frequência/Utilização da GPU (`GR3D_FREQ` em MHz e %)**.

---

## 5. Artefatos de Saída e Próximos Passos

### 5.1 Arquivos Emitidos ao Término de Cada Execução (`results/<subpasta>/`)
* `raw_runs.jsonl`: Log bruto de todas as 723 execuções individuais (respostas completas, tokens, tempos e códigos de retorno).
* `consolidated_predictions.jsonl`: Consolidação incremental das 241 imagens (permite retomada automática).
* `tegrastats.log`: Série temporal completa dos sensores térmicos, energéticos e de memória do Jetson.
* `fase1_summary_report.json`: Relatório estruturado completo (global e por incidência).
* `fase1_summary_metrics.csv`: Tabela consolidada pronta para importação nas tabelas do artigo.
* `fase1_predictions.csv`: Tabela pareada imagem a imagem (`241` linhas) para execução dos testes estatísticos de **McNemar** e **Fisher**.
* `fase1_report.md`: Relatório técnico formatado em Markdown.

### 5.2 Sequência Operacional Pós-Execução no Jetson
1. **Ajustar permissões e transferir resultados do Jetson (`192.168.1.50`) para o Host (`thx570`):**
   ```bash
   # No Jetson:
   sudo chown -R thcaballicare:thcaballicare /home/thcaballicare/benchmarks/medgemma_fase1_base/results

   # No Host:
   rsync -avz --progress thcaballicare@192.168.1.50:~/benchmarks/medgemma_fase1_base/results/ ~/benchmarks/medgemma_fase1_base/results/
   ```
2. **Executar as variantes de referência no Host (`thx570`):** Rodar `host_q4_k_m` e `host_bf16` sobre o mesmo `fase1_test_manifest.csv` para fechar a comparação pareada da Fase 1.
3. **Atualizar a Seção 4 do Artigo e iniciar a Fase 2 (SFT/QLoRA):** Utilizar exclusivamente os `PatientID`s fora de `excluded_patient_ids.txt` para o treinamento supervisionado na RTX 4090.