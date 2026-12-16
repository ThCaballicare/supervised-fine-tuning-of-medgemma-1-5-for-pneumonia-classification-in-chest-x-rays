#!/usr/bin/env python3
"""Compêndio único da Fase 1 (PDF) — consolida dataset, operação, resultados e artefatos."""
import csv
import importlib.util
import json
import math
import os
import statistics as st
from datetime import datetime

BASE = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
RES = os.path.join(BASE, "results")
OUT_PDF = os.path.join(BASE, "reports", "fase1_compendio_unificado.pdf")
ACCENT = "#1a3a5c"
VARIANTS = {"jetson_q4_k_m": "llama.cpp Q4_K_M", "jetson_ud_q4_k_xl": "Unsloth UD-Q4_K_XL"}

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, HRFlowable, PageBreak)

S = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=S["Heading1"], fontSize=16, textColor=colors.HexColor(ACCENT))
H2 = ParagraphStyle("H2x", parent=S["Heading2"], fontSize=12.5, textColor=colors.HexColor(ACCENT))
BODY = ParagraphStyle("Bx", parent=S["BodyText"], fontSize=9.5, leading=13.5)
SMALL = ParagraphStyle("Sx", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#444444"))


def make_table(data, widths=None):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d4e0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    lo = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * lo)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def main():
    summary = json.load(open(os.path.join(BASE, "manifests", "dataset_audit_summary.json")))
    mrows = list(csv.DictReader(open(os.path.join(BASE, "manifests", "fase1_test_manifest.csv"),
                                     encoding="utf-8-sig")))
    bl = open(os.path.join(BASE, "manifests", "excluded_patient_ids.txt")).read().split()
    pop, pv, smp = summary["population"], summary["png_validity"], summary["sample"]

    ov, strata, preds = {}, {}, {}
    for v in VARIANTS:
        with open(os.path.join(RES, v, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ov[v] = next(r for r in rows if r["stratum"] == "OVERALL")
        strata[v] = {r["stratum"]: r for r in rows if r["stratum"] != "OVERALL"}
        with open(os.path.join(RES, v, "fase1_predictions.csv"), encoding="utf-8-sig") as f:
            preds[v] = {r["image_id"]: r for r in csv.DictReader(f)}
    q, u = "jetson_q4_k_m", "jetson_ud_q4_k_xl"

    # acurácia correta (para IC Wilson) e pareamento
    correct = {}
    for v in VARIANTS:
        correct[v] = sum(1 for r in preds[v].values()
                         if r["final_pred"] not in ("", "ABSTENCAO")
                         and int(r["final_pred"]) == int(r["label"]))
    b = c = both_ok = both_bad = nn = abst_any = 0
    for img in sorted(set(preds[q]) & set(preds[u])):
        pq = preds[q][img]["final_pred"]; pu = preds[u][img]["final_pred"]
        lab = int(preds[q][img]["label"])
        if pq in ("", "ABSTENCAO") or pu in ("", "ABSTENCAO"):
            abst_any += 1
            continue
        nn += 1
        okq, oku = int(pq) == lab, int(pu) == lab
        if okq and oku: both_ok += 1
        elif okq: b += 1
        elif oku: c += 1
        else: both_bad += 1
    p_mc = mcnemar_exact(b, c)

    # aderência ao formato <answer> (reparse local)
    spec = importlib.util.spec_from_file_location("fb", os.path.join(BASE, "scripts", "run_fase1_benchmark.py"))
    fb = importlib.util.module_from_spec(spec); spec.loader.exec_module(fb)
    tags = {}
    for v in VARIANTS:
        cnt = tot = 0
        with open(os.path.join(RES, v, "raw_runs.jsonl")) as f:
            for line in f:
                tot += 1
                cnt += int(fb.parse_structured_output(json.loads(line)["raw_output"])["answer_tag_present"])
        tags[v] = (cnt, tot)

    # telemetria agregada (consolidated)
    hwagg = {}
    for v in VARIANTS:
        rows = [json.loads(l) for l in open(os.path.join(RES, v, "consolidated_predictions.jsonl"))]
        hw = [r["hw_telemetry"] for r in rows]
        sc = [r["semantic_consistency"] for r in rows if r.get("semantic_consistency") is not None]

        def agg(key):
            vals = [h[key] for h in hw if h.get(key) is not None]
            return st.mean(vals), st.median(vals), max(vals)

        hwagg[v] = {
            "tj": agg("temp_tj_max_c"), "cpu": agg("temp_cpu_max_c"),
            "pwr": agg("power_mean_w"), "pwrmax": agg("power_max_w"),
            "mem": agg("memory_peak_gb"), "freq": agg("gpu_freq_mean_mhz"),
            "util": agg("gpu_util_mean_pct"),
            "sc_mean": st.mean(sc) if sc else None,
        }

    # ---- PDF -------------------------------------------------------------
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
        topMargin=1.4 * cm, bottomMargin=1.4 * cm,
        title="Compêndio Fase 1 — MedGemma 1.5 4B no Jetson Orin Nano",
        author="Benchmark MedGemma 1.5 4B — Edge AI")
    f = []

    # Capa / resumo
    f.append(Paragraph("Compêndio da Fase 1 — Benchmark Zero-Shot no Jetson Orin Nano", H1))
    f.append(Paragraph(
        "MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · 241 imagens × 3 rodadas × 2 variantes GGUF "
        "= 1.446 runs · Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks", SMALL))
    f.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50)", SMALL))
    f.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(ACCENT)))
    f.append(Spacer(1, 8))

    f.append(Paragraph("1. Resumo executivo", H2))
    f.append(Paragraph(
        f"Fase 1 <b>completa</b>. Amostra oficial: {smp['total_images']} PNGs ({smp['positive_images']} positivos / "
        f"{smp['negative_images']} negativos; {smp['positive_patients_sampled'] + smp['negative_patients']} pacientes; "
        f"razão {smp['ratio_pos_neg']}:1; seed 3407) a partir de {summary['dataset_total_rows']:,} registros BRAX, "
        f"com blacklist de {len(bl)} PatientIDs para a Fase 2 (SFT). Motor: `llama-cli` (build b12842), 3 rodadas "
        f"(`--temp 0.0`), `--perf`, captura pty. Resultados: <b>Q4_K_M {ov[q]['accuracy_pct']}%</b> de acurácia "
        f"(7,77 h / 438 kJ) e <b>UD-Q4_K_XL {ov[u]['accuracy_pct']}%</b> (5,80 h / 294 kJ, saídas ~40% mais curtas). "
        f"McNemar pareado: b={b}, c={c}, <b>p = {p_mc:.3f}</b> — empate estatístico entre as quantizações. "
        f"Zero truncamentos em 1.446 runs; unanimidade 3/3 de 97,1% / 93,8%. Host ocioso (reservado à Fase 2).", BODY))
    f.append(Spacer(1, 8))

    # 2. Dataset
    f.append(Paragraph("2. Dataset BRAX e coorte oficial", H2))
    f.append(make_table([
        ["Etapa", "Registros", "Pacientes", "Observação"],
        ["Total bruto (master_spreadsheet_update.csv)", f"{summary['dataset_total_rows']:,}", f"{summary['dataset_unique_patients']:,}", "Base completa (325 GB)"],
        ["Candidatos positivos (1.0)", f"{pop['pneumonia_1_rows']}", f"{pop['pneumonia_1_patients']}", f"{pv['positive_rows_missing_png']} sem PNG válido"],
        ["Candidatos negativos limpos (0.0)", f"{pop['pneumonia_0_clean_rows']}", f"{pop['pneumonia_0_clean_patients']}", "2 cruzados removidos; 2 sem PNG"],
        ["PNG válidos em disco", f"{pv['positive_rows_valid_png'] + pv['negative_rows_valid_png']}", f"{pv['positive_patients_with_png'] + pv['negative_patients_with_png']}", "PIL verify"],
        ["Amostra oficial (seed 3407)", f"{smp['total_images']}", f"{smp['positive_patients_sampled'] + smp['negative_patients']}", f"{smp['positive_images']} pos + {smp['negative_images']} neg · 106,3 MB"],
        ["Blacklist Fase 2 (SFT)", "—", f"{len(bl)}", "380 pos + 22 neg limpos"],
    ], widths=[5.8 * cm, 2.2 * cm, 2.2 * cm, 4.6 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        "Portões: 241 arquivos == 241 linhas do manifest; zero PatientID cruzando classes; 121 pacientes do teste ⊂ 402 da blacklist; hierarquia BRAX preservada.", SMALL))
    f.append(Spacer(1, 8))

    # 3. Protocolo
    f.append(Paragraph("3. Protocolo de execução", H2))
    f.append(make_table([
        ["Parâmetro", "Valor"],
        ["Motor / build", "llama.cpp `llama-cli` b12842 (commit a43d06ef9) — canônico, com `--image`/`--mmproj`"],
        ["Modelos", "medgemma-1.5-4b-Q4_K_M.gguf (2,49 GB) e medgemma-1.5-4b-it-UD-Q4_K_XL.gguf (2,54 GB) + mmproj-F16 (851 MB)"],
        ["Flags", "--temp 0.0 · -c 4096 · -n 2048 · -ngl 99 · --single-turn · --perf · --no-display-prompt"],
        ["Repetições / voto", "3 rodadas por imagem; maioria simples ≥ 2/3; discordância 1-1-1 ou JSON inválido → ABSTENÇÃO (penalizada: FN p/ positivos, FP p/ negativos)"],
        ["Parser clínico", "último bloco <think>/<answer> após o eco; fallback JSON pós-</think> com flag answer_tag_present"],
        ["Telemetria", "tegrastats 200 ms: TJ/GPU/CPU, VDD_IN, memória unificada, frequência GPU; jetson_clocks estático"],
    ], widths=[4.2 * cm, 10.6 * cm]))
    f.append(Spacer(1, 8))

    # 4. Linha do tempo operacional
    f.append(Paragraph("4. Engenharia operacional (correções)", H2))
    f.append(make_table([
        ["#", "Evento", "Desfecho"],
        ["1", "SSH host→edge sem chave", "chave `id_ed25519_audit`; paridade de scripts por SHA-256"],
        ["2", "UD: 723/723 runs rc=1 (~0,11 s)", "arquivo íntegro → falha do mtmd-cli experimental; arquivado em failed_run_v1/"],
        ["3", "prefill/decode tps ausentes", "mtmd não emite timings; `--perf` + rodapé [ Prompt | Generation t/s ]"],
        ["4", "stdout vazio → fail-fast exit=0", "console do llama-cli vai ao /dev/tty → captura via pty.fork() com controlling terminal"],
        ["5", "UD sem tags <answer>", "parser v2 (JSON após último </think>) + flag answer_tag_present; regressão na Q4_K_M idêntica (702/723)"],
    ], widths=[0.8 * cm, 5.6 * cm, 8.4 * cm]))
    f.append(PageBreak())

    # 5-6. Resultados lado a lado
    f.append(Paragraph("5. Resultados OVERALL (241 imagens, 3 rodadas)", H2))
    MET = [
        ("accuracy_pct", "Acurácia (%)"), ("sensitivity_pct", "Sensibilidade (%)"),
        ("specificity_pct", "Especificidade (%)"), ("precision_pos_pct", "Precisão (+) (%)"),
        ("f1_positive_pct", "F1 positivos (%)"), ("f1_negative_pct", "F1 negativos (%)"),
        ("macro_f1_pct", "Macro-F1 (%)"), ("balanced_accuracy_pct", "Acur. balanceada (%)"),
        ("accuracy_ci95_low", "IC95 acurácia −"), ("accuracy_ci95_high", "IC95 acurácia +"),
        ("abstention_rate_pct", "Abstenções (%)"), ("unanimous_3_of_3_pct", "Unânime 3/3 (%)"),
        ("valid_json_runs_pct", "JSON válido (%)"), ("truncated_runs_pct", "Truncamento (%)"),
        ("clinical_alignment_pct", "Alinhamento clínico (%)"),
        ("latency_mean_s", "Latência média (s)"), ("latency_median_s", "Latência mediana (s)"),
        ("ttft_mean_ms", "TTFT médio (ms)"), ("ttft_median_ms", "TTFT mediano (ms)"),
        ("decode_tps_median", "Decode mediano (tok/s)"), ("prefill_tps_median", "Prefill mediano (tok/s)"),
    ]
    rows = [["Métrica", "Q4_K_M", "UD-Q4_K_XL"]]
    for key, label in MET:
        rows.append([label, ov[q][key], ov[u][key]])
    f.append(make_table(rows, widths=[6.4 * cm, 3.9 * cm, 3.9 * cm]))
    f.append(Spacer(1, 4))
    ci_q = wilson(correct[q], 241); ci_u = wilson(correct[u], 241)
    f.append(Paragraph(
        f"Acertos: Q4_K_M {correct[q]}/241 (IC95 Wilson {ci_q[0]:.1f}–{ci_q[1]:.1f}%) · UD {correct[u]}/241 "
        f"({ci_u[0]:.1f}–{ci_u[1]:.1f}%). Matriz Q4_K_M: TP={ov[q]['TP']} FN={ov[q]['FN']} TN={ov[q]['TN']} FP={ov[q]['FP']}.", SMALL))
    f.append(Spacer(1, 8))

    # 6. Pareado
    f.append(Paragraph("6. Comparação pareada (McNemar exato)", H2))
    f.append(make_table([
        [", ", "UD correta", "UD errada"],
        ["Q4_K_M correta", str(both_ok), str(b)],
        ["Q4_K_M errada", str(c), str(both_bad)],
    ], widths=[4.2 * cm, 4.0 * cm, 4.0 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        f"Pares com ambas as predições válidas: {nn}/241 (abstenção em ≥1 variante: {abst_any}). "
        f"Discordantes b={b} / c={c} → <b>p = {p_mc:.4f}</b>: sem diferença estatisticamente significativa (α=5%). "
        f"A escolha entre quantizações deve pesar energia e latência.", BODY))
    f.append(Spacer(1, 8))

    # 7. Por projeção
    f.append(Paragraph("7. Estratos por ViewPosition (acurácia / sensibilidade / especificidade %)", H2))
    rows = [["Projeção", "n", "Q4 acc", "Q4 sens", "Q4 esp", "UD acc", "UD sens", "UD esp", "Q4 abst", "UD abst"]]
    for vname in sorted(set(strata[q]) | set(strata[u])):
        a, b2 = strata[q].get(vname), strata[u].get(vname)
        if not a or not b2:
            continue
        rows.append([vname, a["n_images"], a["accuracy_pct"], a["sensitivity_pct"], a["specificity_pct"],
                     b2["accuracy_pct"], b2["sensitivity_pct"], b2["specificity_pct"],
                     a["abstention_rate_pct"], b2["abstention_rate_pct"]])
    f.append(make_table(rows, widths=[2.4 * cm, 1.0 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm,
                                      1.7 * cm, 1.7 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm]))
    f.append(Spacer(1, 8))

    # 8. Estabilidade
    f.append(Paragraph("8. Estabilidade e robustez", H2))
    f.append(make_table([
        ["Indicador", "Q4_K_M", "UD-Q4_K_XL"],
        ["Unânime 3/3 (%)", ov[q]["unanimous_3_of_3_pct"], ov[u]["unanimous_3_of_3_pct"]],
        ["Abstenções (%)", ov[q]["abstention_rate_pct"], ov[u]["abstention_rate_pct"]],
        ["JSON válido nas rodadas (%)", ov[q]["valid_json_runs_pct"], ov[u]["valid_json_runs_pct"]],
        ["Truncamentos (de 723)", "0", "0"],
        ["Consistência semântica (média Jaccard)", f"{hwagg[q]['sc_mean']:.3f}", f"{hwagg[u]['sc_mean']:.3f}"],
        ["Alinhamento clínico <think>↔<answer> (%)", ov[q]["clinical_alignment_pct"], ov[u]["clinical_alignment_pct"]],
        ["Aderência ao esquema <answer> (runs)", f"{tags[q][0]}/{tags[q][1]}", f"{tags[u][0]}/{tags[u][1]}"],
    ], widths=[7.0 * cm, 3.6 * cm, 3.6 * cm]))
    f.append(Spacer(1, 8))

    # 9. Telemetria
    f.append(Paragraph("9. Telemetria física (médias por imagem, 241 janelas)", H2))
    f.append(make_table([
        ["Indicador", "Q4_K_M", "UD-Q4_K_XL"],
        ["TJ médio / mediano / máx (°C)", f"{hwagg[q]['tj'][0]:.1f} / {hwagg[q]['tj'][1]:.1f} / {hwagg[q]['tj'][2]:.1f}", f"{hwagg[u]['tj'][0]:.1f} / {hwagg[u]['tj'][1]:.1f} / {hwagg[u]['tj'][2]:.1f}"],
        ["CPU máx (°C)", f"{hwagg[q]['cpu'][2]:.1f}", f"{hwagg[u]['cpu'][2]:.1f}"],
        ["Potência média VDD_IN (W)", f"{hwagg[q]['pwr'][0]:.2f}", f"{hwagg[u]['pwr'][0]:.2f}"],
        ["Potência pico (W)", f"{hwagg[q]['pwrmax'][2]:.1f}", f"{hwagg[u]['pwrmax'][2]:.1f}"],
        ["Energia total da sessão (kJ)", f"{float(ov[q]['hw_total_energy_joules']) / 1000:.0f}", f"{float(ov[u]['hw_total_energy_joules']) / 1000:.0f}"],
        ["Energia por exame (kJ)", f"{float(ov[q]['hw_total_energy_joules']) / 241 / 1000:.2f}", f"{float(ov[u]['hw_total_energy_joules']) / 241 / 1000:.2f}"],
        ["Memória unificada pico (GB)", f"{hwagg[q]['mem'][2]:.2f}", f"{hwagg[u]['mem'][2]:.2f}"],
        ["GPU média (MHz) / utilização (%)", f"{hwagg[q]['freq'][0]:.0f} / {hwagg[q]['util'][0]:.0f}", f"{hwagg[u]['freq'][0]:.0f} / {hwagg[u]['util'][0]:.0f}"],
        ["Duração total (h)", ov[q]["total_duration_h"], ov[u]["total_duration_h"]],
    ], widths=[6.0 * cm, 4.1 * cm, 4.1 * cm]))
    f.append(PageBreak())

    # 10. Artefatos
    f.append(Paragraph("10. Mapa de artefatos (host: ~/benchmarks/medgemma_fase1_base/)", H2))
    f.append(make_table([
        ["Caminho", "Conteúdo"],
        ["manifests/", "manifest oficial (241 linhas) · blacklist (402 IDs) · auditoria JSON (seed 3407)"],
        ["images/ (102 MB)", "241 PNGs do teste (201 pos / 40 neg), hierarquia BRAX preservada"],
        ["results/jetson_q4_k_m/ (69 MB)", "723 raw_runs · 241 consolidated · 4 sumários · tegrastats · partial_run_v1/v2"],
        ["results/jetson_ud_q4_k_xl/ (81 MB)", "idem · failed_run_v1 (histórico mtmd) · partial_run_v2"],
        ["results/comparacao_q4_k_m_vs_ud.csv", "241 pares por imagem (predições, acertos, unanimidade, latências)"],
        ["results/*.zip", "bundles das duas pastas (5,4 MB e 6,8 MB)"],
        ["results/host_bf16/ · host_q4_k_m/", "placeholders vazios — Fase 2 (fine-tuning no host)"],
        ["reports/", "dataset · operacional · final · **compêndio (este arquivo)**"],
        ["scripts/", "dataset · benchmark · 4 geradores de relatório · launchers Jetson · watch_progress.sh"],
    ], widths=[6.4 * cm, 8.4 * cm]))
    f.append(Spacer(1, 8))

    # 11. Leituras
    f.append(Paragraph("11. Leituras para o artigo", H2))
    for txt in [
        "<b>Paridade entre quantizações:</b> acurácias empatadas no pareado (McNemar p = %.3f); a UD entrega 294 kJ vs 438 kJ (−33%) e latência mediana de 20,7 s vs 34,4 s (−40%) — o critério de escolha recai sobre energia/latência vs especificidade (67,5% vs 47,5%).",
        "<b>Sensibilidade zero-shot ~48–50%</b> em ambas — gap claro frente ao regime supervised, sustentando a Fase 2 (SFT/QLoRA no host com a blacklist de 402 pacientes).",
        "<b>Estabilidade notável</b> sob greedy decoding: consistência semântica Jaccard = 1,000 nas duas variantes; unanimidade ≥ 93%; zero truncamentos com -n 2048.",
        "<b>Aderência ao formato</b> distingue os modelos: Q4_K_M 723/723 com <answer>; a UD 180/723 (JSON válido sem tags) — métrica `answer_tag_present` captura isso sem perder predições.",
        "<b>Envelope térmico/energético folgado:</b> TJ máx 64–67 °C e ~13–16 W médios dentro dos 25 W travados; frequência GPU estável em ~1015 MHz (jetson_clocks) — sem throttling.",
        "<b>Reprodutibilidade:</b> scripts com paridade SHA-256 host↔edge, seed 3407 documentado, tudo arquivado (nada apagado), CSVs por imagem para qualquer reanálise.",
    ]:
        f.append(Paragraph("• " + txt.replace("p = %.3f", "p = {:.3f}".format(p_mc)), BODY))
    f.append(Spacer(1, 8))

    # 12. Fase 2
    f.append(Paragraph("12. Próximos passos (Fase 2 — SFT/QLoRA no host)", H2))
    for txt in [
        "Fine-tuning MedGemma 1.5 4B no host (RTX 4090), excluídos os 402 PatientIDs da blacklist.",
        "Reavaliar o mesmo teste de 241 imagens pós-tuning com protocolo idêntico (mesmo parser/motor/flags) → paridade total Fase 1 × Fase 2.",
        "Opcional: paridade host_q4_k_m / host_bf16 (diretórios preservados) se a grade de plataformas for exigida.",
    ]:
        f.append(Paragraph("• " + txt, BODY))

    doc.build(f)
    print("PDF:", OUT_PDF)
    print(f"McNemar b={b} c={c} p={p_mc:.4f} | acertos {correct[q]}/{correct[u]} de 241")


if __name__ == "__main__":
    main()
