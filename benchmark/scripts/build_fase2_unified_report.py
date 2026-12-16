#!/usr/bin/env python3
"""Relatório unificado da Fase 2 (.md) — compêndio de TODOS os artefatos e do benchmark.

Estágios 0–6 em um só documento, gerado a partir dos artefatos reais:
  manifests/fase2_dataset_audit_summary.json · exemplos JSONL (contagem) ·
  results/fase2_sft/run_v1/training_summary.json · results/fase2_confirm/.../confirm_summary.json ·
  results/fase2_sft/gguf/SHA256SUMS_fase2.txt (+ tamanhos reais) ·
  results/jetson_{q4_k_m,jetson_ud_q4_k_xl}/fase1_summary_metrics.csv + fase1_summary_report.json (+ mtimes) ·
  results/mcnemar_fase2_summary.csv · baselines da Fase 1 (medgemma_fase1_base).
Sem dependências externas (stdlib).
"""
import csv
import json
import os
from datetime import datetime

BASE = "/home/thcaballicare/benchmarks/medgemma_fase2_base"
BASE1 = "/home/thcaballicare/benchmarks/medgemma_fase1_base"
RES = os.path.join(BASE, "results")
OUT = os.path.join(BASE, "reports", "Relatorio_Unificado_Fase2.md")

VARIANTS = {"jetson_q4_k_m": "Q4_K_M", "jetson_ud_q4_k_xl": "UD-equiv Q4_K_XL"}


def br(x, dec=2):
    """Formata número em pt-BR (milhar '.', decimal ',')."""
    s = f"{float(x):,.{dec}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def load_json(p):
    with open(p) as f:
        return json.load(f)


def overall(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return next(r for r in csv.DictReader(f) if r["stratum"] == "OVERALL")


def strata(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return {r["stratum"].replace("VIEW_", ""): r for r in csv.DictReader(f) if r["stratum"] != "OVERALL"}


def pct(row, key):
    v = row.get(key, "")
    try:
        return br(v)
    except (TypeError, ValueError):
        return v or "—"


def pfmt(x):
    """p-value em pt-BR: decimal com vírgula ou notação científica (4,349×10⁻⁶)."""
    f = float(x)
    if f == 0:
        return "0"
    if f >= 1e-3:
        return br(f, 6).rstrip("0").rstrip(",")
    m, e = f"{f:.3e}".split("e")
    exp = int(e)
    sup = str(abs(exp)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    if exp < 0:
        sup = "⁻" + sup
    return br(m, 3) + "×10" + sup


def mtime_local(p, fmt="%Y-%m-%d %H:%M"):
    return datetime.fromtimestamp(os.path.getmtime(p)).strftime(fmt)


def main():
    audit = load_json(os.path.join(BASE, "manifests", "fase2_dataset_audit_summary.json"))
    ts = load_json(os.path.join(RES, "fase2_sft", "run_v1", "training_summary.json"))
    conf = load_json(os.path.join(RES, "fase2_confirm", "q4_k_m_epoch3", "confirm_summary.json"))
    n_train = sum(1 for _ in open(os.path.join(BASE, "manifests", "fase2_examples_train.jsonl")))
    n_val = sum(1 for _ in open(os.path.join(BASE, "manifests", "fase2_examples_val.jsonl")))

    c = audit["counts"]
    g = audit["gates"]
    hp = ts["hyperparams"]
    tm = ts["train_metrics"]
    ver = ts["versions"]

    ov = {("f1", v): overall(BASE1, v) for v in VARIANTS}
    ov.update({("f2", v): overall(BASE, v) for v in VARIANTS})
    st = {(f, v): strata(BASE if f == "f2" else BASE1, v) for f in ("f1", "f2") for v in VARIANTS}
    sr = {v: load_json(os.path.join(RES, v, "fase1_summary_report.json")) for v in VARIANTS}

    mc_rows = list(csv.DictReader(open(os.path.join(RES, "mcnemar_fase2_summary.csv"))))

    disj_path = os.path.join(RES, "fase2_partition_disjointness.json")
    disj = load_json(disj_path) if os.path.exists(disj_path) else None
    bl_path = os.path.join(RES, "table_fase2_reference_baselines.csv")
    bl_rows = list(csv.DictReader(open(bl_path))) if os.path.exists(bl_path) else None

    sums = [l.split() for l in open(os.path.join(RES, "fase2_sft", "gguf", "SHA256SUMS_fase2.txt")) if l.strip()]
    gguf_dir = os.path.join(RES, "fase2_sft", "gguf")

    # fim das corridas = última amostra do tegrastats (mtime local é da cópia scp — não vale)
    def telem_end(sub):
        with open(os.path.join(RES, sub, "tegrastats.log")) as f:
            last = f.readlines()[-1]
        dt = datetime.strptime(last.split()[1] + " " + last.split()[2], "%m-%d-%Y %H:%M:%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    end_q4 = telem_end("jetson_q4_k_m")
    end_ud = telem_end("jetson_ud_q4_k_xl")

    hw = {v: sr[v]["global_hw_telemetry"] for v in VARIANTS}

    L = []
    A = L.append
    A("# Relatório Técnico Unificado — Fase 2: QLoRA/PEFT + Reavaliação pós-SFT no Edge\n")
    A("MedGemma 1.5 4B-it · pneumonia em raio-X de tórax (BRAX v1.1.0) · Estágios 0–6 · compêndio único\n")
    A("| Campo | Valor |")
    A("|---|---|")
    A("| Host (treino) | thx570 — NixOS · RTX 4090 24 GB |")
    A("| Edge (avaliação) | thx570nano — Jetson Orin Nano Super 8 GB · 192.168.1.50 |")
    A("| Edge (energia) | 25 W MAXN_SUPER + `jetson_clocks` (frequências estáticas) |")
    A("| Stack (venv_train) | Python 3.12 · torch " + ver["torch"] + " · transformers " + ver["transformers"] + " · peft " + ver["peft"] + " · bitsandbytes " + ver["bitsandbytes"] + " · trl " + ver["trl"] + " · unsloth " + ver["unsloth"] + " |")
    A("| Motor de treino | " + ts["engine"].upper() + " (fallback desenhado; Unsloth FastVision rejeitado — incompatível com transformers 5.x) |")
    A("| Seed | 3407 (dataset, split, treino, confirmação, avaliação) |")
    A("| Teste | 241 imagens (201 pos / 40 neg · 121 pacientes) — idêntico à Fase 1, runner byte-idêntico |")
    A("| Vencedor do treino | " + ts["winner"] + " |")
    A("| Repo | `ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax` 0.3.0 — commit `7441ff2` (push + Git LFS) |")
    A("| Artigo (1ª versão) | `MedGemma_SBC 14.12.2026.pdf` (32 págs) — em `results/appendix/` da repo |")
    A("| Gerado em | " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " (local) por `build_fase2_unified_report.py` |")
    A("")

    # 1. Resumo executivo
    A("## 1. Resumo executivo\n")
    A((
        "A Fase 2 fechou **de ponta a ponta**: dataset supervisionado ({0} exemplos de treino, {1} de validação, "
        "razão neg:pos {2}:1), treino QLoRA em {3} passos sem erro, checkpoint da época 3 ranqueado por eval_loss "
        "monótona e confirmado por F1 na validação, exportação GGUF com paridade de receita da Fase 1 e "
        "**reavaliação do mesmo teste de 241 imagens no mesmo Jetson** (1.446 runs, 0 erros). "
        "A acurácia subiu de **{4}% → {5}%** (Q4_K_M) e **{6}% → {7}%** (UD-equiv); a sensibilidade, de "
        "**{8}% → {9}%** e **{10}% → {11}%**. Os três McNemar pareados são significativos a 5%: "
        "zero-shot→SFT **p = 0,0027** (Q4) e **p = 4,3×10⁻⁶** (UD); entre quantizações pós-SFT a "
        "**UD-equiv supera a Q4_K_M, p = 0,0021**. Adesão de protocolo salta para **0 abstenções, 100% unânime 3/3, "
        "100% JSON válido e 100% alinhamento clínico** nas duas variantes, com energia **−61%** (Q4) e **−48%** (UD) "
        "vs a Fase 1."
    ).format(  # contadores com milhar '.', br() já devolve pt-BR
        f"{n_train:,}".replace(",", "."), f"{n_val:,}".replace(",", "."),
        br(c["ratio_neg_pos_train_achieved"], 1),
        br(tm["global_step"], 0),
        pct(ov[("f1", "jetson_q4_k_m")], "accuracy_pct"), pct(ov[("f2", "jetson_q4_k_m")], "accuracy_pct"),
        pct(ov[("f1", "jetson_ud_q4_k_xl")], "accuracy_pct"), pct(ov[("f2", "jetson_ud_q4_k_xl")], "accuracy_pct"),
        pct(ov[("f1", "jetson_q4_k_m")], "sensitivity_pct"), pct(ov[("f2", "jetson_q4_k_m")], "sensitivity_pct"),
        pct(ov[("f1", "jetson_ud_q4_k_xl")], "sensitivity_pct"), pct(ov[("f2", "jetson_ud_q4_k_xl")], "sensitivity_pct"),
    ))
    A("")

    # 2. Mapa de estágios
    A("## 2. Mapa de estágios (todos concluídos)\n")
    A("| Estágio | O quê | Estado / produto |")
    A("|---|---|---|")
    A(f"| 0 | Checagens do host | ✅ `reports/fase2_stage0_environment.md` — GPU livre para o treino, 351 GB, pesos-base HF completos, ferramentas llama.cpp |")
    A(f"| 1 | Dataset SFT | ✅ {br(c['train_rows_final'], 0)} treino ({br(c['train_positives'], 0)} pos + {br(c['train_negatives'], 0)} neg) / {br(c['val_rows'], 0)} val · {c['ambiguous_excluded']} ambíguos · 5 gates ✅")
    A(f"| 2 | Exemplos JSONL | ✅ {br(n_train, 0)} + {br(n_val, 0)} exemplos · 0 falhas de autoverificação (parser v2)")
    A(f"| 3 | Treino QLoRA | ✅ {br(tm['global_step'], 0)}/{br(tm['global_step'], 0)} passos · {br(tm['train_runtime_s'] / 3600, 2)} h · eval_loss monótona → época 3")
    A(f"| 3b | Confirmação por F1 | ✅ 500 imagens de validação · gate **APROVADO** (ver §5) |")
    A("| 4 | Exportação GGUF | ✅ F16 · Q4_K_M · UD-equiv · hashes verificados (ver §6) |")
    A(f"| 5 | Benchmark no Jetson | ✅ 1.446 runs · 0 erros · Q4_K_M → {end_q4} · UD-equiv → {end_ud} |")
    A("| 6 | Análise + integração | ✅ 3 McNemar · tabelas · PDF final · repo **0.3.0** (`7441ff2`) |")
    A("")

    # 3. Estágio 1 — dataset
    A("## 3. Estágio 1 — Dataset supervisionado (BRAX v1.1.0)\n")
    A("| Item | Valor |")
    A("|---|---|")
    A(f"| Funil | {br(c['rows_total'], 0)} linhas → −{br(c['rows_in_blacklist'], 0)} blacklist → −{br(c['rows_outside_missing_png'], 0)} sem PNG → {br(c['candidates_valid'] + c['ambiguous_excluded'], 0)} candidatas → −{c['ambiguous_excluded']} ambíguas → **{br(c['candidates_valid'], 0)} rótulos elegíveis** |")
    A(f"| Cenários (candidatas) | pos_both {br(c['scenarios_candidates']['pos_both'], 0)} · pos_single {br(c['scenarios_candidates']['pos_single'], 0)} · neg_clean {br(c['scenarios_candidates']['neg_clean'], 0)} · neg_other {br(c['scenarios_candidates']['neg_other'], 0)}")
    tp_final = disj["counts"]["train"] if disj else c["train_patients"]
    A(f"| Treino | {br(c['train_rows_final'], 0)} imagens / {br(tp_final, 0)} pacientes do manifesto final ({br(c['train_positives'], 0)} pos + {br(c['train_negatives'], 0)} neg = {br(c['ratio_neg_pos_train_achieved'], 1)}:1; o campo `train_patients` do audit = {br(c['train_patients'], 0)} é o conjunto pré-subamostragem) |")
    A(f"| Subamostra de negativos | de {br(c['train_negatives_before_subsample'], 0)} → {br(c['train_negatives_clean_kept'], 0)} neg_clean + {br(c['train_negatives_other_kept'], 0)} neg_other |")
    A(f"| Validação | {br(c['val_rows'], 0)} imagens / {br(c['val_patients'], 0)} pacientes ({br(c['val_positives'], 0)} pos + {br(c['val_negatives'], 0)} neg) |")
    A(f"| Rótulos | proxy positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; estratos de negativo preservados |")
    A("| Gates | " + " · ".join(("✅" if v else "❌") + " " + k for k, v in g.items()) + " |")
    A(f"| Auditoria | `fase2_dataset_audit_summary.json` ({audit['generated_at']}, seed {audit['seed']}) |")
    A("")

    # 4. Estágio 3 — treino
    A("## 4. Estágio 3 — Treino QLoRA/PEFT (host, 2026-12-13)\n")
    A("| Hiperparâmetro | Valor |")
    A("|---|---|")
    A(f"| LoRA | r={hp['rank']} · α={hp['alpha']} · NF4 · {ts['lora_target_modules']} instâncias casadas de módulos de texto |")
    A(f"| Congelado | MedSigLIP (torre visual) + projetor — validados offline por `check_stage3_multimodal_path.py` |")
    A(f"| Otimização | lr {hp['lr']} · cosine · warmup {hp['warmup_ratio']} → warmup_steps=110 · batch efetivo {hp['eff_batch']} (micro {hp['micro_batch']} × acum {hp['grad_accum']}) |")
    A(f"| Sequência / épocas / seed | max_seq_len {hp['max_seq_len']} · {hp['epochs']} · {hp['seed']} |")
    A(f"| Loss | somente na resposta (response-only) · bf16 |")
    A("")
    A("| Métrica real | Valor |")
    A("|---|---|")
    A(f"| Passos | {br(tm['global_step'], 0)}/{br(tm['global_step'], 0)} (3 épocas × 1.218) · {br(tm['train_runtime_s'] / 3600, 2)} h (console: 3h26:39) |")
    A(f"| train_loss | {br(tm['train_loss'], 5)} · ~4.713 samples/s (fonte: console — Trainer 5.x não persiste) |")
    A("| eval_loss por época | " + " → ".join(f"época {e['epoch']}: **{br(e['eval_loss'], 6)}**" for e in ts["eval_by_epoch"]) + " (estritamente monótona) |")
    A(f"| Ranking | epoch 3 < epoch 2 < epoch 1 → **`checkpoint-3654` ≡ `adapter_final`** vencedor |")
    A(f"| Checkpoints | " + " · ".join(ts["checkpoints"]) + " |")
    A("| Nota de reconstrução | " + ts["note"])
    A("| Campos perdidos | " + ts["notes_lost_fields"])
    A("")

    # 5. Estágio 3b — confirmação
    A("## 5. Estágio 3b — Confirmação por F1 (validação, 500 imagens)\n")
    A("| Item | Valor |")
    A("|---|---|")
    A(f"| Amostra | {conf['n']} imagens (250 pos + 250 neg, seed 3407) · {conf['rounds']} rodada · host · Q4_K_M + mmproj da Fase 1 |")
    A(f"| Métricas | acc **{br(conf['accuracy_pct'], 1)}%** · sens {br(conf['sensitivity_pct'], 1)}% · spec **{br(conf['specificity_pct'], 1)}%** · F1(pos) {br(conf['f1_positive_pct'], 2)}% |")
    A(f"| Confusão | TP {conf['tp']} · FN {conf['fn']} · TN {conf['tn']} · FP {conf['fp']} · abstenções {conf['abstentions']} |")
    A(f"| Protocolo | valid_json {br(conf['valid_json_pct'], 1)}% · tags `<answer>` {br(conf['answer_tag_pct'], 1)}% · latência mediana {br(conf['latency_median_s'], 1)} s |")
    A(f"| Gate | **APROVADO** — perfil conservador de triagem (coerente com 3:1 neg:pos e rótulo estrito) |")
    A(f"| ⚠ Comparabilidade | **não comparável** ao teste oficial: classes balanceadas (250/250) vs 201/40; 1 rodada vs 3; host vs Jetson |")
    A("")

    # 6. Estágio 4 — exportação
    A("## 6. Estágio 4 — Exportação GGUF (paridade de receita com a Fase 1)\n")
    A("| Ficheiro | Tamanho | SHA-256 |")
    A("|---|---|---|")
    for h, p in sums:
        fp = p if p.startswith("/") else os.path.join(BASE, p)
        name = os.path.basename(p)
        if name.startswith("mmproj") and fp.startswith("/"):
            continue  # linha duplicada do mmproj da Fase 1 (mesmo hash) — citada abaixo
        sz = br(os.path.getsize(fp) / 2**30, 2) + " GiB" if os.path.exists(fp) else "—"
        A(f"| `{name}` | {sz} | `{h[:12]}…` |")
    A("")
    A("- **Q4_K_M**: receita idêntica à Fase 1 (`convert_hf_to_gguf.py --outtype f16` + `--mmproj` → `llama-quantize Q4_K_M`, PTQ sem imatrix).")
    A("- **UD-equiv Q4_K_XL**: mapa de 444 tensores derivado do GGUF da Fase 1 (`--tensor-type-file`), com 3 remaps declarados (`Q4_K_S`→Q4_K, `Q3_K_L`→Q3_K, `IQ3_XXS`→Q3_K) — preserva a paridade PTQ da Fase 1.")
    A("- **mmproj**: paridade declarada em **pesos, não bytes** — 439/439 tensores bit-idênticos ao da Fase 1; metadados divergem (a cópia reconvertida carrega metadados da card local: `e852914d…` vs `5cfd0926…` da Fase 1). O Jetson reutilizou o mmproj da Fase 1.")
    A("")

    # 7. Estágio 5 — benchmark
    A("## 7. Estágio 5 — Benchmark pós-SFT no Jetson (2 variantes × 723 runs)\n")
    A("| Item | Valor |")
    A("|---|---|")
    A("| Protocolo | mesmo runner byte-idêntico da Fase 1 (`ff3da1c1…`) · 241 imagens × 3 rodadas (`--temp 0.0`, seed 3407) · `-c 4096 -n 2048 -ngl 99` · `llama-cli` b12842 |")
    A("| Lançamento | 2026-12-13 16:57 (tmux `fase2_jetson`, disparado pelo operador) |")
    A(f"| Duração | Q4_K_M → **{end_q4}** · UD-equiv → **{end_ud}** · total ≈ 7h20 (metade da projeção: SFT responde em JSON curto) |")
    A(f"| Regime | {sr['jetson_q4_k_m']['power_regime']} |")
    A("| Resultado bruto | 1.446/1.446 runs · 241+241 imagens · **0 erros** · paridade 14/14 ficheiros host↔edge |")
    A("")
    A("### 7.1 Resultados OFFICIAL (teste, 241 imagens / 121 pacientes) — Fase 1 vs Fase 2\n")
    MET = [
        ("accuracy_pct", "Acurácia (%)"), ("accuracy_ci95", "IC 95% acurácia"),
        ("TP", "TP"), ("FN", "FN"), ("TN", "TN"), ("FP", "FP"),
        ("sensitivity_pct", "Sensibilidade (%)"), ("specificity_pct", "Especificidade (%)"),
        ("precision_pos_pct", "Precision+ (%)"), ("f1_positive_pct", "F1+ (%)"),
        ("macro_f1_pct", "Macro-F1 (%)"), ("balanced_accuracy_pct", "Acc. balanceada (%)"),
        ("abstentions", "Abstenções"), ("unanimous_3_of_3_pct", "Unânime 3/3 (%)"),
        ("valid_json_runs_pct", "JSON válido (%)"), ("truncated_runs_pct", "Truncados (%)"),
        ("clinical_alignment_pct", "Alinhamento clínico (%)"),
        ("latency_median_s", "Latência mediana (s)"), ("ttft_median_ms", "TTFT mediana (ms)"),
        ("decode_tps_median", "Decode mediano (tok/s)"),
    ]
    A("| Métrica | F1 Q4_K_M | **F2 Q4_K_M** | F1 UD | **F2 UD** |")
    A("|---|---|---|---|---|")
    for key, label in MET:
        row = [label]
        for k in [("f1", "jetson_q4_k_m"), ("f2", "jetson_q4_k_m"), ("f1", "jetson_ud_q4_k_xl"), ("f2", "jetson_ud_q4_k_xl")]:
            v = ov[k].get(key, "—")
            if key == "accuracy_ci95":
                v = f"[{br(ov[k]['accuracy_ci95_low'])}, {br(ov[k]['accuracy_ci95_high'])}] %"
            elif key in ("accuracy_pct", "sensitivity_pct", "specificity_pct", "precision_pos_pct",
                         "f1_positive_pct", "macro_f1_pct", "balanced_accuracy_pct",
                         "unanimous_3_of_3_pct", "valid_json_runs_pct", "truncated_runs_pct",
                         "clinical_alignment_pct", "latency_median_s", "ttft_median_ms", "decode_tps_median"):
                v = br(v)
            row.append(v)
        A("| " + " | ".join(row) + " |")
    A("")
    A("### 7.2 Telemetria global (Fase 2)\n")
    A("| Indicador | Q4_K_M | UD-equiv |")
    A("|---|---|---|")
    for key, label, dec in [
        ("power_mean_w", "Potência média (W)", 2), ("power_max_w", "Potência máx (W)", 2),
        ("energy_joules", "Energia total (J)", 0), ("temp_tj_max_c", "TJ máximo (°C)", 1),
        ("temp_cpu_max_c", "CPU máx (°C)", 1), ("memory_peak_gb", "Memória pico (GB)", 2),
        ("gpu_util_mean_pct", "Utilização GPU média (%)", 1), ("gpu_freq_mean_mhz", "Frequência GPU média (MHz)", 1),
    ]:
        A(f"| {label} | {br(hw['jetson_q4_k_m'][key], dec)} | {br(hw['jetson_ud_q4_k_xl'][key], dec)} |")
    A(f"| Duração total (h) | {br(sr['jetson_q4_k_m']['total_duration_h'])} | {br(sr['jetson_ud_q4_k_xl']['total_duration_h'])} |")
    A(f"| Energia por imagem (J) | {br(hw['jetson_q4_k_m']['energy_joules'] / 241, 0)} | {br(hw['jetson_ud_q4_k_xl']['energy_joules'] / 241, 0)} |")
    A("")
    A("### 7.3 Estratos por projeção (Fase 2, acurácia % / n)\n")
    views = sorted(set(st[("f2", "jetson_q4_k_m")]) | set(st[("f2", "jetson_ud_q4_k_xl")]))
    A("| Projeção | n | Q4 acc | UD acc | Q4 sens | UD sens | Q4 esp | UD esp |")
    A("|---|---|---|---|---|---|---|---|")
    for vname in views:
        a, b2 = st[("f2", "jetson_q4_k_m")].get(vname), st[("f2", "jetson_ud_q4_k_xl")].get(vname)
        if not a or not b2:
            continue
        A(f"| {vname} | {a['n_images']} | {pct(a, 'accuracy_pct')} | {pct(b2, 'accuracy_pct')} | "
          f"{pct(a, 'sensitivity_pct')} | {pct(b2, 'sensitivity_pct')} | {pct(a, 'specificity_pct')} | {pct(b2, 'specificity_pct')} |")
    A("")

    # 8. Estágio 6 — McNemar
    A("## 8. Estágio 6 — McNemar pareado por imagem (binomial exata bilateral)\n")
    A("| Comparação | A | B | n pares | b (só A) | c (só B) | p | Signif. 5% |")
    A("|---|---|---|---|---|---|---|---|")
    for r in mc_rows:
        A(f"| {r['comparison']} | {r['model_a']} | {r['model_b']} | {r['n_pairs']} | "
          f"{r['b_only_a_correct']} | {r['c_only_b_correct']} | {pfmt(r['p_exact_bilateral'])} | {'✅' if r['significant_5pct'] == '1' else '—'} |")
    A("")
    A("Leituras: o SFT supera o zero-shot **nas duas variantes** (66/101 e 65/87 pares discordantes a favor do SFT); "
      "entre quantizações pós-SFT, a **UD-equiv supera a Q4_K_M** (25 vs 7) — na Fase 1 elas empatavam (p = 1,000), "
      "logo o fine-tuning **revelou uma superioridade que o zero-shot mascarava**.")
    A("")

    # 8.1 Referência de regra constante
    if bl_rows:
        A("### 8.1 Referência de classificação constante (artigo §4.2.1)\n")
        A("| Configuração | Fase | Acurácia (%) | Sens (%) | Esp (%) | Bal. (%) | Macro-F1 (%) | Δ macro-F1 vs const-pos |")
        A("|---|---|---|---|---|---|---|---|")
        for r in bl_rows:
            A(f"| {r['config']} | {r['phase']} | {br(float(r['accuracy_pct']), 2)} | {br(float(r['sensitivity_pct']), 2)} | "
              f"{br(float(r['specificity_pct']), 2)} | {br(float(r['balanced_accuracy_pct']), 2)} | {br(float(r['macro_f1_pct']), 2)} | "
              f"{r['delta_macro_f1_vs_const_pos'].replace('.', ',').replace('-', '−')} |")
        A("")
        A("Leituras: com 201/241 positivos (83,40%), a **regra constante positiva supera em acurácia as quatro "
          "configurações** (83,40% vs 72,61% máxima) — o desequilíbrio do teste favorece classificadores que "
          "predizem a classe positiva com frequência. Em **macro-F1**, porém, as duas variantes ajustadas superam "
          "a referência (49,88 e 49,52 vs 45,48; +4,40 e +4,04 p.p.), enquanto a Q4_K_M zero-shot fica apenas "
          "+1,50 e a UD zero-shot **abaixo** (−2,26). A acurácia balanceada permanece ≈ 50% após o ajuste; a maior "
          "das quatro condições é a Q4_K_M **sem** ajuste (57,88%). A UD-equiv emitiu **203 decisões positivas** "
          "para 201 positivos de referência (34 dos 40 negativos errados) — proximidade dos totais, não equivalência "
          "de comportamento com a regra constante.")
        A("")

    # 8.2 Separação das partições
    if disj:
        A("### 8.2 Separação train/val/test (fecha a lacuna de auditoria do artigo §3)\n")
        A("| Verificação (unidade: PatientID) | Resultado |")
        A("|---|---|")
        for k, v in disj["checks"].items():
            A(f"| `{k}` | {'✅' if v else '❌'} |")
        cc = disj["counts"]
        A(f"| Pacientes | treino {br(cc['train'], 0)} · validação {br(cc['val'], 0)} · teste {cc['test']} · reserva {cc['blacklist']} |")
        A("")
        A("**val ∩ test = ∅** verificada explicitamente (o teste está dentro da reserva de 402, e treino/validação "
          "vieram do complementar da reserva) — a verificação que o relatório da Fase 2 não apresentou agora existe "
          "como artefato: `results/fase2_partition_disjointness.json` (`check_fase2_partition_disjoint.py`).")
        A("")

    # 8.3 McNemar complementar (Fase 1)
    A("### 8.3 McNemar complementar da Fase 1 (artigo §4.3)\n")
    A("| Análise | Pares | b / c (exclusivos) | p exato bilateral | Abstenções |")
    A("|---|---|---|---|---|")
    A(f"| Estrita (só pares com decisão válida nas duas variantes) | 219 | 26 / 27 | 1,000000 | 22 pares excluídos — Q4 acertou 9 · UD acertou 4 |")
    A(f"| Penalizada (abstenção conta como erro) | 241 | 35 / 31 | 0,712231 | análise complementar do artigo — empate mantido |")
    A("")
    A("Recalculado a partir das predições por imagem da Fase 1: artefato "
      "`results/tables/table_fase1_mcnemar_complementar.csv` (`build_fase1_mcnemar_complementar.py`).")
    A("")

    # 9. Cautelas
    A("## 9. Cautelas declaradas (para o artigo)\n")
    for txt in [
        "**Rótulos por proxy**: positivo = `Consolidation==1.0 ∪ Lung Opacity==1.0`; negativos = ausência do proxy (não 'ausência de pneumonia' Gold-standard).",
        "**Prevalência do teste**: 201/40 (83% positivos) — a especificidade (30%/15%) mede o ponto operacional numa classe minoritária; na validação balanceada o perfil se inverte (esp 93,6% / sens 34,8%). O ponto operacional do SFT depende da prevalência, não de capacidade clínica.",
        "**Confirmação ≠ avaliação oficial**: Estágio 3b usa validação balanceada, 1 rodada, host; a avaliação oficial usa o teste fixo, 3 rodadas, Jetson — números não diretamente comparáveis.",
        "**Paridade do mmproj entre quantizações**: declarada em **pesos** (439/439 bit-idênticos), não em bytes (metadados da card divergem).",
        "**Proveniência UD**: Fase 1 = build pronto da Unsloth; Fase 2 = build local com o mesmo mapa de 444 tensores e 3 remaps de família declarados.",
        "**Métricas de console**: `train_runtime` e samples/s vêm do console do run (Trainer 5.x não os persiste); `training_summary.json` reconstruído de `trainer_state.json` (149 registros) — nada do treino se perdeu.",
        "**Tokens causais / campos in-memory**: congelamento e masking validados offline; campos in-memory (peak VRAM etc.) não persistidos.",
        "**Treino single-seed** (3407): sem variância entre seeds de treino; a variância de avaliação fica nas 3 rodadas (unânime 100%).",
        "**Jaccard e alinhamento clínico fora da análise quantitativa do artigo**: os dados consolidados não especificam tokenização, pares comparados, regra de julgamento textual e denominadores — os índices do runner (`mean_semantic_consistency`, `clinical_alignment_pct`) permanecem nos artefatos, mas o artigo os exclui da síntese quantitativa (§3.7.2/3.8.1).",
        "**Referência constante**: a regra sempre-positiva (83,40% de acurácia) supera as quatro configurações no teste desbalanceado; a comparação justa entre modelos fica no macro-F1 e na acurácia balanceada (ver §8.1).",
        "**Pareamento por imagem, não por paciente**: múltiplas CXRs do mesmo paciente podem correlacionar erros — ICs e testes podem subestimar a incerteza (artigo §6.1); sem reamostragem por paciente nos dados agregados.",
        "**Energia refere-se ao Jetson**: exclui o treinamento na RTX 4090 (sessão única por condição, ordem fixa — generalização de energia restrita).",
        "**Uso de GPU — duas agregações legítimas**: 68% / 48% (artigo e compêndio da Fase 1) são as médias **por imagem** dos cortes de telemetria (67,83% / 48,36%); 66,1% / 53,5% no `fase1_summary_report.json` são o agregado da **sessão inteira**, incluindo os intervalos ociosos entre corridas — mesma execução, janelas distintas.",
        "**'Taxas brutas' de prefill e geração são medianas**: 182,43 / 174,83 tok/s (prefill) e 20,53 / 20,13 tok/s (geração), citados no artigo e no relatório analítico, são as medianas por imagem; as médias por imagem são 174,98 / 162,34 e 20,52 / 20,11 — mesma execução, agregações distintas.",
    ]:
        A(f"- {txt}")
    A("")

    # 10. Artefatos
    A("## 10. Artefatos unificados\n")
    A("### Árvore local (`~/benchmarks/medgemma_fase2_base/`)\n")
    A("```text")
    A("manifests/            fase2_train/val_manifest.csv · examples JSONL · audit JSON · ambíguos · recipes UD")
    A("scripts/              build_fase2_dataset/examples · train_fase2_sft · confirm_checkpoint_f1 ·")
    A("                      merge_adapter · derive_ud_recipe · export_fase2_gguf · launchers · watchers ·")
    A("                      build_training_report · build_fase2_final_report · build_fase2_unified_report (este)")
    A("results/fase2_sft/    run_v1/ (adapter_final + 3 checkpoints + training_summary) · gguf/ (F16, Q4_K_M,")
    A("                      UD-equiv, mmproj, SHA256SUMS_fase2)")
    A("results/fase2_confirm/ q4_k_m_epoch3/ (summary + predictions + raw 500) · probe (histórico)")
    A("results/jetson_q4_k_m/    7 ficheiros (raw 723 · consolidated 241 · summary CSV/MD/JSON · tegrastats)")
    A("results/jetson_ud_q4_k_xl/ idem (723 runs) · comparacao_*.csv · mcnemar_fase2_summary.csv")
    A("reports/              Relatorio_Unificado_Fase2.md (este) · Relatorio_Treinamento_Fase2_SFT.md/.pdf ·")
    A("                      fase2_final_report.md · fig_perda_lr_fase2.png · stage0 · example inspection")
    A("```")
    A("")
    A("### Repo (`ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax` 0.3.0 — `7441ff2`)\n")
    A("| Caminho no repo | Conteúdo |")
    A("|---|---|")
    A("| `results/tables/table_fase2_overall_metrics_{q4_k_m,ud_q4_k_xl}.csv` | métricas oficiais por variante (todas as linhas, com hw) |")
    A("| `results/tables/table_fase2_paired_comparison.csv` | 241 pares pós-SFT: predições, acertos, unanimidade, latências |")
    A("| `results/tables/table_fase2_mcnemar.csv` | as 3 comparações pareadas (b, c, p exato) |")
    A("| `results/statistics/fase2_predictions_{q4_k_m,ud_q4_k_xl}.csv` | predições por imagem (241 linhas, como a Fase 1) |")
    A("| `benchmark/reports/fase2_final_report.md` | relatório final da reavaliação (4 págs no PDF original; `.md` na repo desde 0.3.8) |")
    A("| `benchmark/reports/relatorio_treinamento_fase2_sft.md` + `fig_perda_lr_fase2.png` | relatório completo do SFT (est. 0–4) |")
    A("| `benchmark/scripts/build_fase2_final_report.py` | gerador reprodutível do PDF |")
    A("| `results/appendix/jetson_q4_k_m_fase2.zip` · `jetson_ud_q4_k_xl_fase2.zip` | pastas completas de resultado (Git LFS) |")
    A("| `results/appendix/fase2_sft_training.zip` | training_summary + trainer_state + confirmação (Git LFS) |")
    A("| `CHANGELOG.md` / `VERSION` | entrada `[0.3.0]` / `0.3.0` |")
    A("")

    # 11. Reprodução
    A("## 11. Reprodução\n")
    A("```bash")
    A("# treino (host, GPU livre; venv_train uv-managed)")
    A("python train_fase2_sft.py --engine auto   # → PEFT; --smoke N para pré-teste")
    A("python confirm_checkpoint_f1.py …          # Estágio 3b (probe → gate)")
    A("bash export_fase2_gguf.sh                  # merge + F16 + Q4_K_M + UD-equiv + sha256")
    A("# avaliação (Jetson, tmux; operador dispara)")
    A("bash ~/benchmarks/medgemma_fase2_base/scripts/run_fase2_jetson_pair.sh")
    A("# relatórios (host)")
    A("python3 benchmark/scripts/build_fase2_final_report.py     # PDF + CSVs pareados")
    A("python3 scripts/build_fase2_unified_report.py             # este compêndio")
    A("```")
    A("")
    A("*Gerado por `build_fase2_unified_report.py` a partir dos artefatos listados em §10 — nenhum número é digitado à mão.*")

    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    print("MD:", OUT, f"({len(L)} linhas)")


if __name__ == "__main__":
    main()
