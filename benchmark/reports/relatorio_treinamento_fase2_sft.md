
# Relatório Técnico — Treinamento QLoRA/PEFT da Fase 2


MedGemma 1.5 4B-it · SFT em radiografias de tórax (BRAX v1.1.0) · pneumonia (proxy de consolidação)


| Campo | Valor |
|---|---|
| Host | thx570 — NixOS · RTX 4090 24 GB |
| Stack (venv_train) | Python 3.12.14 · torch 2.14.1+cu130 · transformers 5.18.0 · peft 0.22.0 · bitsandbytes 0.51.0 · trl 1.19.0 · unsloth 2026.12.8 |
| Motor | PEFT/QLoRA (fallback desenhado; Unsloth FastVision rejeitado — ver §5) |
| Seed | 3407 (dataset, split, treino, confirmação) |
| Dataset | BRAX v1.1.0 local — 38.621 PNG válidos, 17.496 pacientes |
| Vencedor | checkpoint-3654 (≡ adapter_final, que também traz o processor) |
| Gerado em | 2026-12-15 23:34:48 (local) por build_training_report.py |


## 1. Resumo executivo


O SFT completou **3.654/3.654 passos** (3 épocas × 1.218), **3h26:39** (train_runtime 12.400 s, fonte: console — não persistido pelo Trainer 5.x), com **train_loss 0,02933** e **4.713 samples/s** (conferência: 58,440 linhas × 3 épocas / 12.400 s = 4.713/s). A **eval_loss decresceu de forma estritamente monótona** entre épocas (0,018821 → 0,018508 → **0,018073**), ranqueando a **época 3 ≡ `adapter_final`** como vencedora. A exportação produziu F16, Q4_K_M (receita idêntica à Fase 1) e UD-equivalente (mapa de 444 tensores com três remaps declarados), com **mmproj de pesos bit-idênticos** ao da Fase 1. A confirmação por F1 (500 imagens de validação, 1 rodada, host) fechou com **tags 500/500, JSON válido 100%, zero abstenções, F1(pos) 49,29%, sens 34,8% / spec 93,6%** — gate de sanidade **APROVADO**. Perfil: triagem conservadora, coerente com a razão 3:1 neg:pos e o rótulo estrito; a sensibilidade no conjunto de teste fica sob vigilância no Estágio 5.


## 2. Especificação travada (Fase 2)


| Item | Decisão |
|---|---|
| Rótulos | híbridos: proxy positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; negativos = sem proxy (estratificados `neg_clean` = No Finding==1.0 e `neg_other`) |
| Resposta | `<answer>` + JSON de 3 chaves — valores `"presente"/"ausente"`, `confianca` estrita (`alta/media/baixa`), `achado_principal` curto |
| Split | patient-level 90/10, seed 3407; teste fixo da Fase 1 (121 pacientes ⊂ blacklist de 402) fora de tudo |
| Razão treino | 3:1 neg:pos — **alcançada: 3,0** (14.610 neg / 4.870 pos) |
| LoRA/QLoRA | r=32, α=64, NF4 · 7 tipos de módulo de texto casados em 238 instâncias |
| Congelado | MedSigLIP (torre visual) + projetor — intocados |
| Precisão/otimização | bf16 · lr 2e-4 · cosine · warmup 0,03 → **warmup_steps=110** (derivado; `warmup_ratio` removido na transformers 5.x) |
| Batch | efetivo 16 (micro 2 × grad_accum 8) |
| Sequência | max_seq_len 4096 — teto nunca alcançado (máx medido ≈ 500 tok; rope suporta 131.072) |
| Épocas / seed | 3 · 3407 |
| Loss | somente na resposta (response-only) |


## 3. Estágios e timestamps reais


| Estágio | Janela (horário local) | Produtos |
|---|---|---|
| 0–1 · Dataset | 2026-12-12 22:03:48 (audit UTC→local) | manifests train/val + auditoria (gates ✅) |
| 2 · JSONL | 2026-12-12 22:04 | 19.480 + 3.668 exemplos · 0 falhas de autoverificação (parser v2) |
| 3 · Treinamento | 2026-12-13 01:48:30 (≈, derivado) → 2026-12-13 05:15:10 | adapter_final + 3 checkpoints · 3.654 passos |
| 4 · Merge/export | 2026-12-13 12:00:19 → 12:03 (GGUFs) | merged_hf 8,6 GB · F16 · Q4_K_M · UD-equiv · SHA256SUMS |
| 3b · Confirmação F1 | 12:06 (probes) → 12:25:47 (corrida) | 500 imagens · summary + predictions + 500 raw |


### 3.1 Funil do dataset (auditoria)


| Etapa | Contagem |
|---|---|
| Linhas totais da master | 40,967 |
| − blacklist (402 pacientes) | −1,370 |
| − PNG ausente | −2,523 |
| = candidatos válidos (pré-ambíguos) | 37,074 |
| − ambíguos (−1.0 em CONS/OP) | −17 |
| = registros elegíveis para rotulação | 37,057 |
| Cenários | pos_both 336 · pos_single 5031 · neg_clean 26,872 · neg_other 4,818 |
| Treino | 19,480 linhas / 11,787 pacientes do manifesto final (4,870 pos + 14,610 neg = 3.0:1); campo `train_patients` do audit = 15,398 é o conjunto pré-subamostragem |
| Validação | 3,668 linhas / 1,711 pacientes (497 pos + 3,171 neg) |


Gates: `blacklist_size_402` ✅ · `test_121_patients_subset_of_blacklist` ✅ · `train_disjoint_from_blacklist` ✅ · `train_disjoint_from_val` ✅ · `all_manifest_pngs_exist` ✅


## 4. O treinamento real (2026-12-13)


| Métrica (console) | Valor |
|---|---|
| Passos | 3.654 / 3.654 |
| train_runtime | 3h26:39 = 12,400 s (inclui as 1069 s de eval nas fronteiras) |
| train_loss (média) | 0,02933 |
| Throughput | 4.713 samples/s (console) |
| Sample-passos | 58,464 (3.654 × 16) · linhas processadas 58,440 (3 × 19.480) |


### 4.1 Linha do tempo por época (âncoras = mtime dos checkpoints)


| Marco | Horário real | Intervalo | Inclui eval |
|---|---|---|---|
| Início (≈ derivado: 05:15:10 − 12.400 s) | 2026-12-13 01:48:30 | — | — |
| checkpoint-1218 (época 1) | 2026-12-13 03:00:11 | 1h11m41s | 365 s |
| checkpoint-2436 (época 2) | 2026-12-13 04:07:36 | 1h07m25s | 352 s |
| checkpoint-3654 (época 3) | 2026-12-13 05:15:10 | 1h07m34s | 352 s |
| adapter_final (+ processor) | 2026-12-13 05:15:11 | — | — |


Épocas uniformes (~1h07 cada após a primeira, que acumula o warmup/compilação e a eval inicial). Treinamento puro ≈ 11.331 s (12.400 − evals) ≈ 3,10 s/passo (derivados).


### 4.2 Trajetória de perda


| Marco | loss | grad_norm | learning rate |
|---|---|---|---|
| Início (step 25) | 1.00443 | 1.0616 | 4.364e-05 |
| Fim (step 3.650) | 0.01875 | 0.0903 | 9.8e-10 |


LR do step 25 = 4,36e-5 = 24/110 × 2e-4 — **exatamente o warmup linear** (off-by-one de logging). Médias por época (registros de logging): época 1: 0.0472 · época 2: 0.0217 · época 3: 0.0195. Eval_loss estritamente decrescente: 0,018821 → 0,018508 (−1,6%) → 0,018073 (−2,3%) — sem sinal de overfit.


![Perda de treino e agenda de LR (curvas geradas do `trainer_state.json`, 149 registros).](fig_perda_lr_fase2.png)

*Perda de treino e agenda de LR (curvas geradas do `trainer_state.json`, 149 registros).*


### 4.3 Seleção do checkpoint


Ranking por eval_loss: época 3 (0.018073) > época 2 (0.018508) > época 1 (0.018821) → vencedor: **checkpoint-3654 (≡ adapter_final, que também traz o processor)**. Confirmação por F1 na §6.


### 4.4 Campos perdidos in-memory (divulgados)


frozen_modules/collator_stats/peak_vram eram in-memory no run; congelamento e masking validados offline pelo check_stage3_multimodal_path.py Overhead de dados ~24 ms/amostra (≈ 4 min/época); a radiografia de 240 MP é redimensionada para 896×896 como qualquer PNG (orçamento limitado).


## 5. Repertório de execuções reais (2026-12-12/13)


| Run | Ocorrência | Correção / decisão | Validação pré-rerun |
|---|---|---|---|
| 0 | Queda de energia antes do fim da época 1 | Nada persistido (1º save só no fim da época 1); recomeço do zero, sem limpeza | — |
| pré | `warmup_ratio` removido na transformers 5.x | `warmup_steps = round(0,03 × 3.654) = 110`, igual nos dois motores | registrado no summary |
| 1 | `DecompressionBombError` (Pillow) — radiografia de 1024×234.949 px (240,6 MP; única no conjunto: treino 1 · val 0) | `Image.MAX_IMAGE_PIXELS = None` via `open_image_rgb()` nos dois motores | faixa redimensionada para 896×896 no check CPU |
| 2 | Unsloth `FastVisionModel` × Gemma3 × transformers 5.18 → `ValueError('purely quantized models')` | `--engine auto` caiu para **PEFT como desenhado** (banner, mesmos hiperparâmetros); o “max 2048” do Unsloth é informativo | — |
| 3 | Kernel Triton `bmm_outer_product` crashava na init do driver — NixOS sem `/sbin/ldconfig` | `TRITON_LIBCUDA_PATH=/run/opengl-driver/lib` | operação exata replicada na GPU |
| 4 | `get_block_sequence_ids_for_mask` (cópia compilada do Unsloth) → IndexError sob torch.compile | Não passar `token_type_ids` → caminho causal padrão (`create_masks_for_generate`); diferença semântica (256 tokens de imagem causais, não bidirecionais-no-bloco) **declarada para a metodologia**; alternativa `TORCH_COMPILE_DISABLE=1` preservada | path validado em CPU |
| 5 | Treino COMPLETOU; crash só na escrita do metadado (`TrainOutput.log_history` ausente na 5.x) | `trainer.state.log_history` (defensivo); summary **reconstruído** às 12:00:03 de `checkpoint-3654/trainer_state.json` — nada se perdeu (save antes do summary) | novo `--smoke N`: cauda completa testada em minutos |


Também pré-treino: `remove_unused_columns=False` (5.x poda colunas fora da assinatura do forward) e colator levando `pixel_values` (extras aceitos pelo forward). Camadas de pré-teste: smoke CPU (`smoke_test_stage3.py` APROVADO) → check multimodal CPU (`check_stage3_multimodal_path.py`) → cauda GPU (`--smoke 4`).


## 6. Confirmação por F1 (Estágio 3b) — 2026-12-13


Protocolo: 250 pos + 250 neg da validação (seed 3407), **1 rodada** por imagem, host com os flags da Fase 1 (`llama-cli`, temp 0, `-c 4096 -n 2048 -ngl 99`), `medgemma-fase2-Q4_K_M.gguf` + **mmproj da Fase 1** (flag default — mesmo par que a Fase 1 usou). Parser v2 por importação; abstenção penalizada.


### 6.1 Auditoria independente (recalcado do CSV × summary do script)


| Verificação | Summary | Recalcado | Status |
|---|---|---|---|
| Matriz TP/TN/FP/FN | 87/234/16/163 | 87/234/16/163 | ✅ |
| n / estratos | n=500 | n=500 (250+250) | ✅ |
| Tags <answer> | 100.0% | 500/500 | ✅ |
| valid_json | 100.0% | 500/500 | ✅ |
| Abstenções | 0 | 0 | ✅ |
| Latência mediana | 2.1 s | 2.10 s | ✅ |


### 6.2 Resultados e leitura


| Métrica | Fase 2 (val, 1 rodada, host) |
|---|---|
| accuracy | 64.2% |
| sensibilidade | 34.8% |
| especificidade | 93.6% |
| F1 (positivos) | 49.29% |
| abstenções / JSON / tags | 0 / 100% / 100% |


Comparação de contexto (não diretamente comparável — validação ≠ teste fixo de 241; 1 rodada ≠ 3):


| Variante (Fase 1, Jetson 25 W, 3 rodadas, n=241) | acc | sens | spec | F1(pos) | abstenções |
|---|---|---|---|---|---|
| Q4_K_M | 51,45% | 48,26% | 67,5% | 62,38% | 2,9% |
| UD-Q4_K_XL | 49,79% | 50,25% | 47,5% | 62,54% | 6,2% |
| **Fase 2 Q4_K_M (SFT)** | 64,2% | 34,8% | 93,6% | 49,29% | **0%** |


Leitura: o formato foi **integralmente corrigido** pela SFT (base: abstenções de 2,9–6,2%; SFT: zero). O classificador equilibrado da Fase 1 convergiu para triagem **conservadora** (spec ≫ sens), coerente com a razão 3:1 e o rótulo estrito. Exemplo de resposta crua: `{"pneumonia": "ausente", "confianca": "alta", "achado_principal": "campos pulmonares limpos"}`.


Probes: as duas primeiras sondas (4 imagens) abortaram por **OOM de VRAM** ao carregar o mmproj (811 MiB) com o strata ocupando ~19–20 GB — diagnóstico gravado em `raw/`; com o strata parado a corrida fechou limpa em ~17,5 min.


## 7. Exportação (Estágio 4) — 2026-12-13


Merge 16-bit (`merged_hf`, 8,6 GB) → `convert_hf_to_gguf.py --outtype f16` (mesmo conversor da Fase 1) → `llama-quantize … Q4_K_M` **sem imatrix, receita idêntica da Fase 1** → UD-equivalente via `--tensor-type-file`. O parser de override do build b12842 aceita apenas tipos **sem sufixo** e gateia os IQ por imatrix; a receita reproduz o mapa de **444 tensores** da UD da Fase 1 com três remaps declarados: `Q4_K_S`→base Q4_K_M (46) · `Q3_K_L`→Q3_K (30) · `IQ3_XXS`→Q3_K (20, preservando a paridade PTQ sem imatrix). Conferência: `manifests/ud_tensor_map_fase2_result.txt`.


**mmproj:** pesos **bit-idênticos** ao da Fase 1 (gguf-py: 439/439 tensores com nomes/dtypes/shapes/bytes iguais); divergem apenas **metadados** (a cópia da Fase 1 traz `general.basename/finetune/license/tags` do card do repo Unsloth). A confirmação já usou o mmproj da Fase 1 com o texto da Fase 2 → paridade de emparelhamento validada; a Jetson reutiliza a cópia local (mesmos pesos → mesma codificação visual em F16).


| Artefato | sha256 (início) |
|---|---|
| medgemma-fase2-F16.gguf | 369db160ef9a3304… |
| medgemma-fase2-Q4_K_M.gguf | c4f0975286607f78… |
| medgemma-fase2-UD-equiv-Q4_K_XL.gguf | 69bbc67bd3e3e056… |
| mmproj-medgemma-fase2-F16.gguf | e852914d5ba02fa4… |
| mmproj-medgemma-1.5-4b-F16.gguf | 5cfd092673f75ba1… |


## 8. Reprodutibilidade


- `scripts/train_fase2_sft.py` — treino (motores auto→PEFT; `--smoke N`)
- `scripts/merge_adapter.py` + `scripts/export_fase2_gguf.sh` — merge e GGUFs
- `scripts/derive_ud_recipe.py` — derivador do mapa de 444 tensores (remaps declarados)
- `scripts/confirm_checkpoint_f1.py` — confirmação por F1 (pty + parser v2; raw persistido)
- `scripts/build_training_report.py` — este relatório
- Manifests: `fase2_train_manifest.csv`, `fase2_val_manifest.csv`, `fase2_examples_{train,val}.jsonl`, auditoria com `inputs_sha256`
- Hashes: `results/fase2_sft/gguf/SHA256SUMS_fase2.txt`


```text
venv_train/bin/python scripts/train_fase2_sft.py --smoke 4        # cauda em minutos
venv_train/bin/python scripts/merge_adapter.py …  &&  bash scripts/export_fase2_gguf.sh
venv_train/bin/python scripts/confirm_checkpoint_f1.py \
  --gguf results/fase2_sft/gguf/medgemma-fase2-Q4_K_M.gguf --label q4_k_m_epoch3
```


## 9. Notas para o artigo (Estágios 6–7)


- Tokens de imagem **causais** (não bidirecionais-no-bloco) — diferença semântica declarada (torre/projetor congelados; inference causal de todo modo).
- Proveniência UD: Fase 1 = build pronto do repo; Fase 2 = build local com o mesmo mapa de 444 tensores e remaps de família.
- mmproj: paridade de **pesos** (439/439), metadados divergentes — declarar como pesos, não como bytes.
- Campos in-memory perdidos (frozen/collator/peak-VRAM) validados offline — disclosed.
- train_runtime e samples/s do console (Trainer 5.x não persiste) — fonte registrada.
- Confirmação ≠ avaliação oficial (val/1 rodada vs teste fixo/3 rodadas) — não comparar diretamente.
- Checklist do `.docx` (Seções 3.3.3 e 4.8, 6 itens): seq 2048→4096; split 80/10/10→90/10 + teste fixo; proxy/razão/masking; loss + critério F1; fallback Unsloth→PEFT; proveniência UD.


## Apêndice A — Trechos do log (`trainer_state.json`, 149 registros)


```text
primeiro treino: {"epoch": 0.02053388090349076, "grad_norm": 1.0616469383239746, "learning_rate": 4.3636363636363636e-05, "loss": 1.0044324493408203, "step": 25}
último treino:  {"epoch": 2.9971252566735114, "grad_norm": 0.09031906723976135, "learning_rate": 9.822490580124744e-10, "loss": 0.018745260238647463, "step": 3650}
eval: {"step": 1218, "epoch": 1.0, "eval_loss": 0.018821220844984055, "eval_runtime": 365.193}
eval: {"step": 2436, "epoch": 2.0, "eval_loss": 0.01850833371281624, "eval_runtime": 352.2221}
eval: {"step": 3654, "epoch": 3.0, "eval_loss": 0.01807336136698723, "eval_runtime": 352.1588}
```


## Apêndice B — Timestamps dos artefatos (mtime real)


| Artefato | mtime |
|---|---|
| checkpoint-1218 | 2026-12-13 03:00:11 |
| checkpoint-2436 | 2026-12-13 04:07:36 |
| checkpoint-3654 | 2026-12-13 05:15:10 |
| adapter_final | 2026-12-13 05:15:11 |
| training_summary.json (reconstruído) | 2026-12-13 12:00:03 |
| merged_hf/ | 2026-12-13 12:00:19 |
| confirm_predictions.csv / summary | 2026-12-13 12:25:47 |
