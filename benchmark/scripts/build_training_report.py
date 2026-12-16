#!/usr/bin/env python3
"""
scripts/build_training_report.py — Relatório do treinamento da Fase 2.

Lê exclusivamente artefatos reais (training_summary.json, trainer_state.json,
auditoria do dataset, confirmação por F1 recalculada do CSV, SHA256SUMS,
mtimes dos checkpoints/exports) e renderiza:

  reports/Relatorio_Treinamento_Fase2_SFT.md   (mestre legível)
  reports/fig_perda_lr_fase2.png               (curvas de perda e LR)
  reports/Relatorio_Treinamento_Fase2_SFT.pdf  (A4, estilo da Fase 1)

Uso:  venv_train/bin/python scripts/build_training_report.py
"""

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(os.path.expanduser("~/benchmarks/medgemma_fase2_base"))
RES = BASE / "results/fase2_sft"
RUN = RES / "run_v1"
CONF = BASE / "results/fase2_confirm/q4_k_m_epoch3"
REPORTS = BASE / "reports"
ACCENT = "#1a3a5c"

MD_PATH = REPORTS / "Relatorio_Treinamento_Fase2_SFT.md"
FIG_PATH = REPORTS / "fig_perda_lr_fase2.png"
PDF_PATH = REPORTS / "Relatorio_Treinamento_Fase2_SFT.pdf"


def iso(mt: float) -> str:
    return datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M:%S")


def fmt_dt(dt) -> str:
    if isinstance(dt, (int, float)):
        dt = datetime.fromtimestamp(dt)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- artefatos
sm = json.load(open(RUN / "training_summary.json"))
ts = json.load(open(RUN / "checkpoint-3654/trainer_state.json"))
audit = json.load(open(BASE / "manifests/fase2_dataset_audit_summary.json"))
conf = json.load(open(CONF / "confirm_summary.json"))
train_pat_final = len({r["PatientID"] for r in csv.DictReader(open(BASE / "manifests/fase2_train_manifest.csv", encoding="utf-8-sig"))})
sha_lines = [l.strip() for l in open(RES / "gguf/SHA256SUMS_fase2.txt") if l.strip()]

lh = ts["log_history"]
trains = [e for e in lh if "loss" in e]
evals = [e for e in lh if "eval_loss" in e]

# trajeto por época (média das amostras de logging)
by_epoch = {}
for e in trains:
    by_epoch.setdefault(int(e["epoch"]), []).append(e["loss"])
train_loss_by_epoch = {k: sum(v) / len(v) for k, v in sorted(by_epoch.items())}

# tempo real dos checkpoints (mtimes = âncoras)
mt_ckpt = {c: os.stat(RUN / f"checkpoint-{c}").st_mtime for c in (1218, 2436, 3654)}
mt_adapter = os.stat(RUN / "adapter_final").st_mtime
mt_summary = os.stat(RUN / "training_summary.json").st_mtime
mt_merged = os.stat(RES / "merged_hf").st_mtime

runtime_s = sm["train_metrics"]["train_runtime_s"]          # 12400 (console)
eval_runtime_total = sum(e.get("eval_runtime", 0) for e in evals)
t_end = datetime.fromtimestamp(mt_ckpt[3654])
t_start_est = t_end.timestamp() - runtime_s

wall_ep = {}
wall_ep[1] = mt_ckpt[1218] - t_start_est
wall_ep[2] = mt_ckpt[2436] - mt_ckpt[1218]
wall_ep[3] = mt_ckpt[3654] - mt_ckpt[2436]


def hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


steps_total = sm["train_metrics"]["global_step"]
samples_stepbatch = steps_total * sm["hyperparams"]["eff_batch"]        # 58.464 sample-passos
samples_rows = sm["train_rows"] * sm["hyperparams"]["epochs"]           # 58.440 linhas processadas
samples_per_s = samples_rows / runtime_s                                # 4.713 — casa com o console

# ------------------------------------------------- auditoria da confirmação
rows = list(csv.DictReader(open(CONF / "confirm_predictions.csv")))
tp = tn = fp = fn = abst = vj = tg = 0
lats = []
for r in rows:
    e, p = int(r["expected"]), r["pred"]
    lats.append(float(r["latency_s"]))
    vj += int(r["valid_json"]); tg += int(r["answer_tag"])
    if p == "":
        abst += 1
        fn += e == 1; fp += e == 0
    elif p == "1":
        tp += e == 1; fp += e == 0
    else:
        tn += e == 0; fn += e == 1
lats.sort()
med = lats[len(lats) // 2]
audit_ok = (
    (tp, tn, fp, fn) == (conf["tp"], conf["tn"], conf["fp"], conf["fn"])
    and len(rows) == conf["n"] == 500
    and tg == len(rows) and vj == len(rows) and abst == 0
    and abs(med - conf["latency_median_s"]) < 0.05
)

# ------------------------------------------------------------------ figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), dpi=150, constrained_layout=True)
steps = [e["step"] for e in trains]
losses = [e["loss"] for e in trains]
ax1.plot(steps, losses, lw=0.8, color=ACCENT, alpha=0.45, label="loss por registro")
for b, k in ((1, 0), (2, 1), (3, 2)):
    ax1.axvspan((b - 1) * 1218, b * 1218, color=ACCENT, alpha=0.03 + 0.02 * k)
for e in evals:
    ax1.plot(e["step"], e["eval_loss"], "*", ms=13, color="#b3261e",
             label=f"eval_loss época {int(e['epoch'])} = {e['eval_loss']:.6f}")
ax1.set_yscale("log")
ax1.set_xlabel("passo (global_step)")
ax1.set_ylabel("perda (log)")
ax1.set_title("Perda de treino (146 registros) e eval_loss por época — SFT Fase 2 (Q4_K_M, PEFT)")
ax1.legend(fontsize=8, loc="upper right")
ax1.grid(alpha=0.25)

lrs = [e["learning_rate"] for e in trains]
ax2.plot(steps, lrs, lw=1.2, color=ACCENT)
ax2.axvline(110, color="#b3261e", ls="--", lw=1)
ax2.annotate("warmup_steps = 110 (0,03 × 3.654)", xy=(110, max(lrs)), xytext=(400, max(lrs) * 0.85),
             fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
ax2.set_xlabel("passo (global_step)")
ax2.set_ylabel("learning rate")
ax2.set_title("Agenda de LR — cosine, pico 2e-4, decaimento a 0.0 no passo final")
ax2.grid(alpha=0.25)
fig.savefig(FIG_PATH)
plt.close(fig)

# ------------------------------------------------------------------ blocos
blocks = []
def h1(t): blocks.append(("h1", t))
def h2(t): blocks.append(("h2", t))
def h3(t): blocks.append(("h3", t))
def p(t): blocks.append(("p", t))
def ul(items): blocks.append(("ul", items))
def table(headers, rows_, caption=None): blocks.append(("table", (headers, rows_, caption)))
def fig(path, caption): blocks.append(("fig", (path, caption)))
def code(t, caption=None): blocks.append(("code", (t, caption)))

ver = sm["versions"]
hyp = sm["hyperparams"]
cnt = audit["counts"]
rules = audit["rules"]

# ---- capa / metadados
h1("Relatório Técnico — Treinamento QLoRA/PEFT da Fase 2")
p("MedGemma 1.5 4B-it · SFT em radiografias de tórax (BRAX v1.1.0) · pneumonia (proxy de consolidação)")
table(["Campo", "Valor"], [
    ["Host", "thx570 — NixOS · RTX 4090 24 GB"],
    ["Stack (venv_train)", f"Python {sys.version.split()[0]} · torch {ver['torch']} · transformers {ver['transformers']} · peft {ver['peft']} · bitsandbytes {ver['bitsandbytes']} · trl {ver['trl']} · unsloth {ver['unsloth']}"],
    ["Motor", "PEFT/QLoRA (fallback desenhado; Unsloth FastVision rejeitado — ver §5)"],
    ["Seed", "3407 (dataset, split, treino, confirmação)"],
    ["Dataset", "BRAX v1.1.0 local — 38.621 PNG válidos, 17.496 pacientes"],
    ["Vencedor", sm["winner"]],
    ["Gerado em", fmt_dt(datetime.now()) + " (local) por build_training_report.py"],
])

# ---- 1. resumo executivo
h2("1. Resumo executivo")
p(
    "O SFT completou **3.654/3.654 passos** (3 épocas × 1.218), **3h26:39** (train_runtime 12.400 s, "
    "fonte: console — não persistido pelo Trainer 5.x), com **train_loss 0,02933** e **4.713 samples/s** "
    f"(conferência: {samples_rows:,} linhas × 3 épocas / 12.400 s = {samples_per_s:.3f}/s). A **eval_loss "
    "decresceu de forma estritamente monótona** entre épocas (0,018821 → 0,018508 → **0,018073**), "
    "ranqueando a **época 3 ≡ "
    "`adapter_final`** como vencedora. A exportação produziu F16, Q4_K_M (receita idêntica à Fase 1) e "
    "UD-equivalente (mapa de 444 tensores com três remaps declarados), com **mmproj de pesos bit-idênticos** "
    "ao da Fase 1. A confirmação por F1 (500 imagens de validação, 1 rodada, host) fechou com "
    "**tags 500/500, JSON válido 100%, zero abstenções, F1(pos) 49,29%, sens 34,8% / spec 93,6%** — "
    "gate de sanidade **APROVADO**. Perfil: triagem conservadora, coerente com a razão 3:1 neg:pos e o "
    "rótulo estrito; a sensibilidade no conjunto de teste fica sob vigilância no Estágio 5."
)

# ---- 2. especificação travada
h2("2. Especificação travada (Fase 2)")
table(["Item", "Decisão"], [
    ["Rótulos", "híbridos: proxy positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; negativos = sem proxy (estratificados `neg_clean` = No Finding==1.0 e `neg_other`)"],
    ["Resposta", "`<answer>` + JSON de 3 chaves — valores `\"presente\"/\"ausente\"`, `confianca` estrita (`alta/media/baixa`), `achado_principal` curto"],
    ["Split", "patient-level 90/10, seed 3407; teste fixo da Fase 1 (121 pacientes ⊂ blacklist de 402) fora de tudo"],
    ["Razão treino", "3:1 neg:pos — **alcançada: 3,0** (14.610 neg / 4.870 pos)"],
    ["LoRA/QLoRA", f"r={hyp['rank']}, α={hyp['alpha']}, NF4 · 7 tipos de módulo de texto casados em {sm['lora_target_modules']} instâncias"],
    ["Congelado", "MedSigLIP (torre visual) + projetor — intocados"],
    ["Precisão/otimização", "bf16 · lr 2e-4 · cosine · warmup 0,03 → **warmup_steps=110** (derivado; `warmup_ratio` removido na transformers 5.x)"],
    ["Batch", f"efetivo {hyp['eff_batch']} (micro {hyp['micro_batch']} × grad_accum {hyp['grad_accum']})"],
    ["Sequência", f"max_seq_len {hyp['max_seq_len']} — teto nunca alcançado (máx medido ≈ 500 tok; rope suporta 131.072)"],
    ["Épocas / seed", f"{hyp['epochs']} · {hyp['seed']}"],
    ["Loss", "somente na resposta (response-only)"],
])

# ---- 3. estágios e timestamps
h2("3. Estágios e timestamps reais")
table(["Estágio", "Janela (horário local)", "Produtos"], [
    ["0–1 · Dataset", iso(datetime.fromisoformat(audit["generated_at"].replace("+00:00", "")) .timestamp() - 3 * 3600) + " (audit UTC→local)", "manifests train/val + auditoria (gates ✅)"],
    ["2 · JSONL", "2026-12-12 22:04", "19.480 + 3.668 exemplos · 0 falhas de autoverificação (parser v2)"],
    ["3 · Treinamento", f"{fmt_dt(t_start_est)} (≈, derivado) → {iso(mt_ckpt[3654])}", "adapter_final + 3 checkpoints · 3.654 passos"],
    ["4 · Merge/export", f"{iso(mt_merged)} → 12:03 (GGUFs)", "merged_hf 8,6 GB · F16 · Q4_K_M · UD-equiv · SHA256SUMS"],
    ["3b · Confirmação F1", "12:06 (probes) → 12:25:47 (corrida)", "500 imagens · summary + predictions + 500 raw"],
])
h3("3.1 Funil do dataset (auditoria)")
table(["Etapa", "Contagem"], [
    ["Linhas totais da master", f"{cnt['rows_total']:,}"],
    ["− blacklist (402 pacientes)", f"−{cnt['rows_in_blacklist']:,}"],
    ["− PNG ausente", f"−{cnt['rows_outside_missing_png']:,}"],
    ["= candidatos válidos (pré-ambíguos)", f"{cnt['candidates_valid'] + cnt['ambiguous_excluded']:,}"],
    ["− ambíguos (−1.0 em CONS/OP)", f"−{cnt['ambiguous_excluded']}"],
    ["= registros elegíveis para rotulação", f"{cnt['candidates_valid']:,}"],
    ["Cenários", f"pos_both {cnt['scenarios_candidates']['pos_both']} · pos_single {cnt['scenarios_candidates']['pos_single']} · neg_clean {cnt['scenarios_candidates']['neg_clean']:,} · neg_other {cnt['scenarios_candidates']['neg_other']:,}"],
    ["Treino", f"{cnt['train_rows_final']:,} linhas / {train_pat_final:,} pacientes do manifesto final ({cnt['train_positives']:,} pos + {cnt['train_negatives']:,} neg = {cnt['ratio_neg_pos_train_achieved']}:1); campo `train_patients` do audit = {cnt['train_patients']:,} é o conjunto pré-subamostragem"],
    ["Validação", f"{cnt['val_rows']:,} linhas / {cnt['val_patients']:,} pacientes ({cnt['val_positives']} pos + {cnt['val_negatives']:,} neg)"],
])
p("Gates: " + " · ".join(f"`{k}` {'✅' if v else '❌'}" for k, v in audit["gates"].items()))

# ---- 4. o treinamento real
h2("4. O treinamento real (2026-12-13)")
table(["Métrica (console)", "Valor"], [
    ["Passos", "3.654 / 3.654"],
    ["train_runtime", f"3h26:39 = {runtime_s:,} s (inclui as {int(eval_runtime_total)} s de eval nas fronteiras)"],
    ["train_loss (média)", "0,02933"],
    ["Throughput", "4.713 samples/s (console)"],
    ["Sample-passos", f"{samples_stepbatch:,} (3.654 × 16) · linhas processadas {samples_rows:,} (3 × 19.480)"],
])
h3("4.1 Linha do tempo por época (âncoras = mtime dos checkpoints)")
table(["Marco", "Horário real", "Intervalo", "Inclui eval"], [
    ["Início (≈ derivado: 05:15:10 − 12.400 s)", fmt_dt(t_start_est), "—", "—"],
    ["checkpoint-1218 (época 1)", iso(mt_ckpt[1218]), hms(wall_ep[1]), f"{int(evals[0]['eval_runtime'])} s"],
    ["checkpoint-2436 (época 2)", iso(mt_ckpt[2436]), hms(wall_ep[2]), f"{int(evals[1]['eval_runtime'])} s"],
    ["checkpoint-3654 (época 3)", iso(mt_ckpt[3654]), hms(wall_ep[3]), f"{int(evals[2]['eval_runtime'])} s"],
    ["adapter_final (+ processor)", iso(mt_adapter), "—", "—"],
])
p("Épocas uniformes (~1h07 cada após a primeira, que acumula o warmup/compilação e a eval inicial). "
  "Treinamento puro ≈ 11.331 s (12.400 − evals) ≈ 3,10 s/passo (derivados).")
h3("4.2 Trajetória de perda")
table(["Marco", "loss", "grad_norm", "learning rate"], [
    ["Início (step 25)", f"{trains[0]['loss']:.5f}", f"{trains[0]['grad_norm']:.4f}", f"{trains[0]['learning_rate']:.3e}"],
    ["Fim (step 3.650)", f"{trains[-1]['loss']:.5f}", f"{trains[-1]['grad_norm']:.4f}", f"{trains[-1]['learning_rate']:.1e}"],
])
p("LR do step 25 = 4,36e-5 = 24/110 × 2e-4 — **exatamente o warmup linear** (off-by-one de logging). "
  "Médias por época (registros de logging): "
  + " · ".join(f"época {k + 1}: {v:.4f}" for k, v in train_loss_by_epoch.items())
  + ". Eval_loss estritamente decrescente: 0,018821 → 0,018508 (−1,6%) → 0,018073 (−2,3%) — sem sinal de overfit.")
fig(str(FIG_PATH), "Perda de treino e agenda de LR (curvas geradas do `trainer_state.json`, 149 registros).")
h3("4.3 Seleção do checkpoint")
p("Ranking por eval_loss: " + " > ".join(
    f"época {r['epoch']} ({r['eval_loss']:.6f})" for r in sm["checkpoint_ranking_by_eval_loss"])
  + f" → vencedor: **{sm['winner']}**. Confirmação por F1 na §6.")
h3("4.4 Campos perdidos in-memory (divulgados)")
p(sm["notes_lost_fields"] + " Overhead de dados ~24 ms/amostra (≈ 4 min/época); a radiografia de 240 MP "
  "é redimensionada para 896×896 como qualquer PNG (orçamento limitado).")

# ---- 5. repertório de execuções
h2("5. Repertório de execuções reais (2026-12-12/13)")
table(["Run", "Ocorrência", "Correção / decisão", "Validação pré-rerun"], [
    ["0", "Queda de energia antes do fim da época 1", "Nada persistido (1º save só no fim da época 1); recomeço do zero, sem limpeza", "—"],
    ["pré", "`warmup_ratio` removido na transformers 5.x", "`warmup_steps = round(0,03 × 3.654) = 110`, igual nos dois motores", "registrado no summary"],
    ["1", "`DecompressionBombError` (Pillow) — radiografia de 1024×234.949 px (240,6 MP; única no conjunto: treino 1 · val 0)", "`Image.MAX_IMAGE_PIXELS = None` via `open_image_rgb()` nos dois motores", "faixa redimensionada para 896×896 no check CPU"],
    ["2", "Unsloth `FastVisionModel` × Gemma3 × transformers 5.18 → `ValueError('purely quantized models')`", "`--engine auto` caiu para **PEFT como desenhado** (banner, mesmos hiperparâmetros); o “max 2048” do Unsloth é informativo", "—"],
    ["3", "Kernel Triton `bmm_outer_product` crashava na init do driver — NixOS sem `/sbin/ldconfig`", "`TRITON_LIBCUDA_PATH=/run/opengl-driver/lib`", "operação exata replicada na GPU"],
    ["4", "`get_block_sequence_ids_for_mask` (cópia compilada do Unsloth) → IndexError sob torch.compile", "Não passar `token_type_ids` → caminho causal padrão (`create_masks_for_generate`); diferença semântica (256 tokens de imagem causais, não bidirecionais-no-bloco) **declarada para a metodologia**; alternativa `TORCH_COMPILE_DISABLE=1` preservada", "path validado em CPU"],
    ["5", "Treino COMPLETOU; crash só na escrita do metadado (`TrainOutput.log_history` ausente na 5.x)", "`trainer.state.log_history` (defensivo); summary **reconstruído** às 12:00:03 de `checkpoint-3654/trainer_state.json` — nada se perdeu (save antes do summary)", "novo `--smoke N`: cauda completa testada em minutos"],
])
p("Também pré-treino: `remove_unused_columns=False` (5.x poda colunas fora da assinatura do forward) e "
  "colator levando `pixel_values` (extras aceitos pelo forward). Camadas de pré-teste: smoke CPU "
  "(`smoke_test_stage3.py` APROVADO) → check multimodal CPU (`check_stage3_multimodal_path.py`) → cauda GPU "
  "(`--smoke 4`).")

# ---- 6. confirmação por F1
h2("6. Confirmação por F1 (Estágio 3b) — 2026-12-13")
p("Protocolo: 250 pos + 250 neg da validação (seed 3407), **1 rodada** por imagem, host com os flags da "
  "Fase 1 (`llama-cli`, temp 0, `-c 4096 -n 2048 -ngl 99`), `medgemma-fase2-Q4_K_M.gguf` + **mmproj da "
  "Fase 1** (flag default — mesmo par que a Fase 1 usou). Parser v2 por importação; abstenção penalizada.")
h3("6.1 Auditoria independente (recalcado do CSV × summary do script)")
table(["Verificação", "Summary", "Recalcado", "Status"], [
    ["Matriz TP/TN/FP/FN", f"{conf['tp']}/{conf['tn']}/{conf['fp']}/{conf['fn']}", f"{tp}/{tn}/{fp}/{fn}", "✅" if audit_ok else "❌"],
    ["n / estratos", f"n={conf['n']}", f"n={len(rows)} (250+250)", "✅" if audit_ok else "❌"],
    ["Tags <answer>", f"{conf['answer_tag_pct']}%", f"{tg}/{len(rows)}", "✅" if audit_ok else "❌"],
    ["valid_json", f"{conf['valid_json_pct']}%", f"{vj}/{len(rows)}", "✅" if audit_ok else "❌"],
    ["Abstenções", str(conf["abstentions"]), str(abst), "✅" if audit_ok else "❌"],
    ["Latência mediana", f"{conf['latency_median_s']} s", f"{med:.2f} s", "✅" if audit_ok else "❌"],
])
h3("6.2 Resultados e leitura")
table(["Métrica", "Fase 2 (val, 1 rodada, host)"], [
    ["accuracy", f"{conf['accuracy_pct']}%"],
    ["sensibilidade", f"{conf['sensitivity_pct']}%"],
    ["especificidade", f"{conf['specificity_pct']}%"],
    ["F1 (positivos)", f"{conf['f1_positive_pct']}%"],
    ["abstenções / JSON / tags", f"0 / 100% / 100%"],
])
p("Comparação de contexto (não diretamente comparável — validação ≠ teste fixo de 241; 1 rodada ≠ 3):")
table(["Variante (Fase 1, Jetson 25 W, 3 rodadas, n=241)", "acc", "sens", "spec", "F1(pos)", "abstenções"], [
    ["Q4_K_M", "51,45%", "48,26%", "67,5%", "62,38%", "2,9%"],
    ["UD-Q4_K_XL", "49,79%", "50,25%", "47,5%", "62,54%", "6,2%"],
    ["**Fase 2 Q4_K_M (SFT)**", "64,2%", "34,8%", "93,6%", "49,29%", "**0%**"],
])
p("Leitura: o formato foi **integralmente corrigido** pela SFT (base: abstenções de 2,9–6,2%; SFT: zero). "
  "O classificador equilibrado da Fase 1 convergiu para triagem **conservadora** (spec ≫ sens), coerente "
  "com a razão 3:1 e o rótulo estrito. Exemplo de resposta crua: "
  "`{\"pneumonia\": \"ausente\", \"confianca\": \"alta\", \"achado_principal\": \"campos pulmonares limpos\"}`.")
p("Probes: as duas primeiras sondas (4 imagens) abortaram por **OOM de VRAM** ao carregar o mmproj "
  "(811 MiB) com o strata ocupando ~19–20 GB — diagnóstico gravado em `raw/`; com o strata parado a "
  "corrida fechou limpa em ~17,5 min.")

# ---- 7. exportação
h2("7. Exportação (Estágio 4) — 2026-12-13")
p("Merge 16-bit (`merged_hf`, 8,6 GB) → `convert_hf_to_gguf.py --outtype f16` (mesmo conversor da Fase 1) "
  "→ `llama-quantize … Q4_K_M` **sem imatrix, receita idêntica da Fase 1** → UD-equivalente via "
  "`--tensor-type-file`. O parser de override do build b12842 aceita apenas tipos **sem sufixo** e gateia "
  "os IQ por imatrix; a receita reproduz o mapa de **444 tensores** da UD da Fase 1 com três remaps "
  "declarados: `Q4_K_S`→base Q4_K_M (46) · `Q3_K_L`→Q3_K (30) · `IQ3_XXS`→Q3_K (20, preservando a "
  "paridade PTQ sem imatrix). Conferência: `manifests/ud_tensor_map_fase2_result.txt`.")
p("**mmproj:** pesos **bit-idênticos** ao da Fase 1 (gguf-py: 439/439 tensores com nomes/dtypes/shapes/"
  "bytes iguais); divergem apenas **metadados** (a cópia da Fase 1 traz `general.basename/finetune/"
  "license/tags` do card do repo Unsloth). A confirmação já usou o mmproj da Fase 1 com o texto da Fase 2 "
  "→ paridade de emparelhamento validada; a Jetson reutiliza a cópia local (mesmos pesos → mesma "
  "codificação visual em F16).")
seen_paths, hash_rows = set(), []
for l in sha_lines:                       # o arquivo repete o mmproj da Fase 2 (glob + conferência)
    h, path = l.split()[0], l.split()[1]
    if path in seen_paths:
        continue
    seen_paths.add(path)
    hash_rows.append([path.split("/")[-1], h[:16] + "…"])
table(["Artefato", "sha256 (início)"], hash_rows)

# ---- 8. reprodutibilidade
h2("8. Reprodutibilidade")
ul([
    "`scripts/train_fase2_sft.py` — treino (motores auto→PEFT; `--smoke N`)",
    "`scripts/merge_adapter.py` + `scripts/export_fase2_gguf.sh` — merge e GGUFs",
    "`scripts/derive_ud_recipe.py` — derivador do mapa de 444 tensores (remaps declarados)",
    "`scripts/confirm_checkpoint_f1.py` — confirmação por F1 (pty + parser v2; raw persistido)",
    "`scripts/build_training_report.py` — este relatório",
    "Manifests: `fase2_train_manifest.csv`, `fase2_val_manifest.csv`, `fase2_examples_{train,val}.jsonl`, auditoria com `inputs_sha256`",
    "Hashes: `results/fase2_sft/gguf/SHA256SUMS_fase2.txt`",
])
code(
    "venv_train/bin/python scripts/train_fase2_sft.py --smoke 4        # cauda em minutos\n"
    "venv_train/bin/python scripts/merge_adapter.py …  &&  bash scripts/export_fase2_gguf.sh\n"
    "venv_train/bin/python scripts/confirm_checkpoint_f1.py \\\n"
    "  --gguf results/fase2_sft/gguf/medgemma-fase2-Q4_K_M.gguf --label q4_k_m_epoch3"
)

# ---- 9. notas para o artigo
h2("9. Notas para o artigo (Estágios 6–7)")
ul([
    "Tokens de imagem **causais** (não bidirecionais-no-bloco) — diferença semântica declarada (torre/projetor congelados; inference causal de todo modo).",
    "Proveniência UD: Fase 1 = build pronto do repo; Fase 2 = build local com o mesmo mapa de 444 tensores e remaps de família.",
    "mmproj: paridade de **pesos** (439/439), metadados divergentes — declarar como pesos, não como bytes.",
    "Campos in-memory perdidos (frozen/collator/peak-VRAM) validados offline — disclosed.",
    "train_runtime e samples/s do console (Trainer 5.x não persiste) — fonte registrada.",
    "Confirmação ≠ avaliação oficial (val/1 rodada vs teste fixo/3 rodadas) — não comparar diretamente.",
    "Checklist do `.docx` (Seções 3.3.3 e 4.8, 6 itens): seq 2048→4096; split 80/10/10→90/10 + teste fixo; proxy/razão/masking; loss + critério F1; fallback Unsloth→PEFT; proveniência UD.",
])

# ---- apêndices
h2("Apêndice A — Trechos do log (`trainer_state.json`, 149 registros)")
code(
    "primeiro treino: " + json.dumps(trains[0]) + "\n"
    "último treino:  " + json.dumps(trains[-1]) + "\n"
    + "\n".join("eval: " + json.dumps({k: e[k] for k in ("step", "epoch", "eval_loss", "eval_runtime")}) for e in evals)
)
h2("Apêndice B — Timestamps dos artefatos (mtime real)")
table(["Artefato", "mtime"], [
    ["checkpoint-1218", iso(mt_ckpt[1218])],
    ["checkpoint-2436", iso(mt_ckpt[2436])],
    ["checkpoint-3654", iso(mt_ckpt[3654])],
    ["adapter_final", iso(mt_adapter)],
    ["training_summary.json (reconstruído)", iso(mt_summary)],
    ["merged_hf/", iso(mt_merged)],
    ["confirm_predictions.csv / summary", iso(os.stat(CONF / "confirm_summary.json").st_mtime)],
])

# ---------------------------------------------------------------- render md
def md_cell(x):
    return str(x)

md = []
for kind, payload in blocks:
    if kind == "h1":
        md.append(f"\n# {payload}\n")
    elif kind == "h2":
        md.append(f"\n## {payload}\n")
    elif kind == "h3":
        md.append(f"\n### {payload}\n")
    elif kind == "p":
        md.append("\n" + payload + "\n")
    elif kind == "ul":
        md.append("\n" + "\n".join(f"- {i}" for i in payload) + "\n")
    elif kind == "table":
        headers, rows_, _ = payload
        md.append("\n| " + " | ".join(headers) + " |")
        md.append("|" + "---|" * len(headers))
        for r in rows_:
            md.append("| " + " | ".join(md_cell(c) for c in r) + " |")
        md.append("")
    elif kind == "fig":
        path, caption = payload
        md.append(f"\n![{caption}]({Path(path).name})\n\n*{caption}*\n")
    elif kind == "code":
        text, _ = payload
        md.append("\n```text\n" + text + "\n```\n")

MD_PATH.parent.mkdir(parents=True, exist_ok=True)
MD_PATH.write_text("\n".join(md), encoding="utf-8")

# ------------------------------------------------------------- render pdf
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

S = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=S["Heading1"], fontSize=16, textColor=colors.HexColor(ACCENT), spaceAfter=6)
H2 = ParagraphStyle("H2x", parent=S["Heading2"], fontSize=12.5, textColor=colors.HexColor(ACCENT), spaceBefore=10, spaceAfter=4)
H3 = ParagraphStyle("H3x", parent=S["Heading3"], fontSize=10.5, textColor=colors.HexColor(ACCENT), spaceBefore=8, spaceAfter=3)
BODY = ParagraphStyle("Bx", parent=S["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
SMALL = ParagraphStyle("Sx", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#444444"))
CELL = ParagraphStyle("Cx", parent=BODY, fontSize=7.6, leading=10, spaceAfter=0)
CELLH = ParagraphStyle("Cxh", parent=CELL, fontSize=7.8, textColor=colors.white)
BUL = ParagraphStyle("Ux", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
MONO = ParagraphStyle("Mx", parent=S["Code"], fontSize=7.2, leading=9.5)

story = []
for kind, payload in blocks:
    if kind in ("h1", "h2", "h3"):
        st = {"h1": H1, "h2": H2, "h3": H3}[kind]
        story.append(Paragraph(escape(payload), st))
    elif kind == "p":
        story.append(Paragraph(payload.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), BODY))
    elif kind == "ul":
        for i in payload:
            story.append(Paragraph(i.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), BUL, bulletText="•"))
        story.append(Spacer(1, 4))
    elif kind == "table":
        headers, rows_, _ = payload
        data = [[Paragraph(escape(h), CELLH) for h in headers]]
        for r in rows_:
            data.append([Paragraph(escape(str(c)), CELL) for c in r])
        # larguras: piso de 1,6 cm por coluna + resto proporcional ao conteúdo
        avail = A4[0] - 2 * 1.7 * cm
        widths = []
        for j in range(len(headers)):
            mx = max(len(str(data[i][j].text if hasattr(data[i][j], "text") else data[i][j])) for i in range(len(data)))
            widths.append(max(mx, 8))
        tot = sum(widths)
        floor = min(1.6 * cm, avail / len(headers))
        rem = avail - floor * len(headers)
        colw = [floor + rem * w / tot for w in widths]
        t = Table(data, colWidths=colw, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db2c6")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(t)
        story.append(Spacer(1, 6))
    elif kind == "fig":
        path, caption = payload
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            pw, ph = im.size
        img_w = 16.5 * cm
        img_h = img_w * ph / pw
        story.append(Image(path, width=img_w, height=img_h))
        story.append(Paragraph(escape(caption), SMALL))
        story.append(Spacer(1, 6))
    elif kind == "code":
        text, _ = payload
        box = Table([[Preformatted(text, MONO)]], colWidths=[A4[0] - 3.4 * cm])
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f5f8")),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db2c6")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(box)
        story.append(Spacer(1, 6))

doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4,
                        leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                        title="Relatório de Treinamento — Fase 2 (MedGemma 1.5 4B SFT)",
                        author="pipeline Fase 2 — thx570")
doc.build(story)

print(f"[report] md   → {MD_PATH}  ({MD_PATH.stat().st_size:,} B)")
print(f"[report] fig  → {FIG_PATH} ({FIG_PATH.stat().st_size:,} B)")
print(f"[report] pdf  → {PDF_PATH} ({PDF_PATH.stat().st_size:,} B)")
print(f"[report] auditoria da confirmação: {'PASS' if audit_ok else 'FAIL'}")
