#!/usr/bin/env python3
"""Relatório final da Fase 2 (PDF + CSVs pareados) — avaliação pós-SFT no Jetson.

Comparações pareadas por imagem (McNemar exato, bilateral):
  A) zero-shot → SFT na Q4_K_M        (Fase 1 vs Fase 2)
  B) zero-shot → SFT na UD-equiv Q4_K_XL (Fase 1 vs Fase 2)
  C) Q4_K_M vs UD-equiv, ambas pós-SFT (Fase 2 entre si)
"""
import csv
import importlib.util
import json
import math
import os
from datetime import datetime

BASE = os.path.expanduser("~/benchmarks/medgemma_fase2_base")
BASE1 = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
RES = os.path.join(BASE, "results")
VARIANTS = {"jetson_q4_k_m": "llama.cpp Q4_K_M", "jetson_ud_q4_k_xl": "UD-equiv Q4_K_XL"}
OUT_PDF = os.path.join(BASE, "reports", "fase2_final_report.pdf")
OUT_PAIR_F2 = os.path.join(RES, "comparacao_fase2_q4km_vs_ud.csv")
OUT_SFT_Q4 = os.path.join(RES, "comparacao_fase1_vs_fase2_q4km.csv")
OUT_SFT_UD = os.path.join(RES, "comparacao_fase1_vs_fase2_ud.csv")
OUT_MC = os.path.join(RES, "mcnemar_fase2_summary.csv")
ACCENT = "#1a3a5c"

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
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d4e0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def mcnemar_exact(b: int, c: int) -> float:
    """Teste binomial exato bilateral (H0: p=0.5) sobre os pares discordantes."""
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
    return (max(0.0, c - h), min(1.0, c + h))


def load_predictions(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_predictions.csv"), encoding="utf-8-sig") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_overall(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return next(r for r in csv.DictReader(f) if r["stratum"] == "OVERALL")


def load_strata(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return {r["stratum"]: r for r in csv.DictReader(f) if r["stratum"] != "OVERALL"}


def parse_pred(r):
    v = r["final_pred"]
    return None if v in ("", "ABSTENCAO") else int(v)


def pair_stats(pa, pb, labels):
    """Retorna (b: só A acerta, c: só B acerta, both_ok, both_bad, n_pares)."""
    b = c = both_ok = both_bad = n = 0
    for lab, a, b_ in labels:
        if a is None or b_ is None:
            continue
        n += 1
        oka, okb = a == lab, b_ == lab
        if oka and okb:
            both_ok += 1
        elif oka:
            b += 1
        elif okb:
            c += 1
        else:
            both_bad += 1
    return b, c, both_ok, both_bad, n


def main():
    q, u = "jetson_q4_k_m", "jetson_ud_q4_k_xl"
    preds = {
        ("f1", q): load_predictions(BASE1, q),
        ("f1", u): load_predictions(BASE1, u),
        ("f2", q): load_predictions(BASE, q),
        ("f2", u): load_predictions(BASE, u),
    }
    ov = {
        ("f1", q): load_overall(BASE1, q),
        ("f1", u): load_overall(BASE1, u),
        ("f2", q): load_overall(BASE, q),
        ("f2", u): load_overall(BASE, u),
    }
    st = {(f, v): load_strata(BASE if f == "f2" else BASE1, v) for f in ("f1", "f2") for v in VARIANTS}

    common = sorted(set(preds[("f1", q)]) & set(preds[("f1", u)]) & set(preds[("f2", q)]) & set(preds[("f2", u)]))
    n_img = len(common)

    # ---- McNemar A: Q4_K_M zero-shot → SFT -------------------------------
    labels_q4 = [(int(preds[("f1", q)][i]["label"]), parse_pred(preds[("f1", q)][i]),
                  parse_pred(preds[("f2", q)][i])) for i in common]
    bA, cA, okA, badA, nA = pair_stats(None, None, labels_q4)   # b = só F1 acerta? -> inverte
    # convenção: A = zero-shot, B = SFT
    bA, cA, okA, badA, nA = pair_stats(None, None, [(l, a, b_) for l, a, b_ in labels_q4])

    rowsA = []
    for i in common:
        r1, r2 = preds[("f1", q)][i], preds[("f2", q)][i]
        p1, p2 = parse_pred(r1), parse_pred(r2)
        lab = int(r1["label"])
        rowsA.append({
            "image_id": i, "patient_id": r1["PatientID"], "view": r1["ViewPosition"], "label": lab,
            "zeroshot_pred": "" if p1 is None else p1, "sft_pred": "" if p2 is None else p2,
            "zeroshot_correct": int(p1 is not None and p1 == lab),
            "sft_correct": int(p2 is not None and p2 == lab),
            "sft_unanimous": r2["unanimous_3_of_3"],
            "sft_wall_s": r2["mean_wall_time_s"], "sft_ttft_ms": r2["mean_ttft_ms"],
            "sft_decode_tps": r2["mean_decode_tps"],
        })
    with open(OUT_SFT_Q4, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rowsA[0].keys())); w.writeheader(); w.writerows(rowsA)

    # ---- McNemar B: UD zero-shot → SFT ------------------------------------
    labels_ud = [(int(preds[("f1", u)][i]["label"]), parse_pred(preds[("f1", u)][i]),
                  parse_pred(preds[("f2", u)][i])) for i in common]
    bB, cB, okB, badB, nB = pair_stats(None, None, labels_ud)

    rowsB = []
    for i in common:
        r1, r2 = preds[("f1", u)][i], preds[("f2", u)][i]
        p1, p2 = parse_pred(r1), parse_pred(r2)
        lab = int(r1["label"])
        rowsB.append({
            "image_id": i, "patient_id": r1["PatientID"], "view": r1["ViewPosition"], "label": lab,
            "zeroshot_pred": "" if p1 is None else p1, "sft_pred": "" if p2 is None else p2,
            "zeroshot_correct": int(p1 is not None and p1 == lab),
            "sft_correct": int(p2 is not None and p2 == lab),
            "sft_unanimous": r2["unanimous_3_of_3"],
            "sft_wall_s": r2["mean_wall_time_s"], "sft_ttft_ms": r2["mean_ttft_ms"],
            "sft_decode_tps": r2["mean_decode_tps"],
        })
    with open(OUT_SFT_UD, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rowsB[0].keys())); w.writeheader(); w.writerows(rowsB)

    # ---- McNemar C: Q4_K_M vs UD-equiv, ambas pós-SFT ---------------------
    rowsC = []
    bC = cC = okC = badC = nC = 0
    wall_q = wall_u = ttft_q = ttft_u = dec_q = dec_u = 0.0
    for i in common:
        rq, ru = preds[("f2", q)][i], preds[("f2", u)][i]
        pq, pu = parse_pred(rq), parse_pred(ru)
        lab = int(rq["label"])
        okq = pq is not None and pq == lab
        oku = pu is not None and pu == lab
        if pq is not None and pu is not None:
            nC += 1
            if okq and oku:
                okC += 1
            elif okq:
                bC += 1
            elif oku:
                cC += 1
            else:
                badC += 1
        wall_q += float(rq["mean_wall_time_s"]); wall_u += float(ru["mean_wall_time_s"])
        ttft_q += float(rq["mean_ttft_ms"]); ttft_u += float(ru["mean_ttft_ms"])
        dec_q += float(rq["mean_decode_tps"]); dec_u += float(ru["mean_decode_tps"])
        rowsC.append({
            "image_id": i, "patient_id": rq["PatientID"], "view": rq["ViewPosition"], "label": lab,
            "q4km_pred": "" if pq is None else pq, "ud_pred": "" if pu is None else pu,
            "q4km_correct": int(okq), "ud_correct": int(oku),
            "q4km_unanimous": rq["unanimous_3_of_3"], "ud_unanimous": ru["unanimous_3_of_3"],
            "q4km_wall_s": rq["mean_wall_time_s"], "ud_wall_s": ru["mean_wall_time_s"],
            "q4km_ttft_ms": rq["mean_ttft_ms"], "ud_ttft_ms": ru["mean_ttft_ms"],
            "q4km_decode_tps": rq["mean_decode_tps"], "ud_decode_tps": ru["mean_decode_tps"],
        })
    with open(OUT_PAIR_F2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rowsC[0].keys())); w.writeheader(); w.writerows(rowsC)

    pA = mcnemar_exact(bA, cA)
    pB = mcnemar_exact(bB, cB)
    pC = mcnemar_exact(bC, cC)

    # ---- resumo McNemar ----------------------------------------------------
    # convenção: b = pares em que só A acerta; c = pares em que só B acerta
    mc_rows = [
        {"comparison": "Q4_K_M: zero-shot -> SFT", "model_a": "llama.cpp Q4_K_M (Fase 1)",
         "model_b": "llama.cpp Q4_K_M (Fase 2 SFT)", "n_pairs": nA,
         "b_only_a_correct": bA, "c_only_b_correct": cA,
         "p_exact_bilateral": f"{pA:.4g}", "significant_5pct": int(pA < 0.05)},
        {"comparison": "UD-equiv: zero-shot -> SFT", "model_a": "UD-equiv Q4_K_XL (Fase 1)",
         "model_b": "UD-equiv Q4_K_XL (Fase 2 SFT)", "n_pairs": nB,
         "b_only_a_correct": bB, "c_only_b_correct": cB,
         "p_exact_bilateral": f"{pB:.4g}", "significant_5pct": int(pB < 0.05)},
        {"comparison": "Fase 2: Q4_K_M vs UD-equiv", "model_a": "Q4_K_M (Fase 2 SFT)",
         "model_b": "UD-equiv Q4_K_XL (Fase 2 SFT)", "n_pairs": nC,
         "b_only_a_correct": bC, "c_only_b_correct": cC,
         "p_exact_bilateral": f"{pC:.4g}", "significant_5pct": int(pC < 0.05)},
    ]
    with open(OUT_MC, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys())); w.writeheader(); w.writerows(mc_rows)

    # ---- aderência ao formato <answer> (reparse local dos raw_runs) --------
    spec = importlib.util.spec_from_file_location(
        "fb", os.path.join(BASE1, "scripts", "run_fase1_benchmark.py"))
    fb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fb)
    tags = {}
    for v in VARIANTS:
        cnt = tot = 0
        with open(os.path.join(RES, v, "raw_runs.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                tot += 1
                cnt += int(fb.parse_structured_output(r["raw_output"])["answer_tag_present"])
        tags[v] = (cnt, tot)

    # ---- números derivados --------------------------------------------------
    corr = {k: int(ov[k]["TP"]) + int(ov[k]["TN"]) for k in ov}
    e_per_img = {k: float(ov[k]["hw_total_energy_joules"]) / n_img for k in ov}

    # ---- PDF ---------------------------------------------------------------
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        title="Relatório Final — Fase 2 MedGemma/BRAX pós-SFT (Jetson)",
        author="Benchmark MedGemma 1.5 4B — Edge AI")
    f = []

    f.append(Paragraph("Relatório Final da Fase 2 — Reavaliação pós-SFT no Jetson Orin Nano", H1))
    f.append(Paragraph(
        "MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · mesmo teste de 241 imagens "
        "(201 pos / 40 neg · 121 pacientes) · 3 rodadas (seed 3407, `--temp 0.0`) · "
        "Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks",
        SMALL))
    f.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} · host `thx570` (NixOS, RTX 4090) · "
        f"edge `thx570nano` (192.168.1.50) · runner byte-idêntico ao da Fase 1 (SHA-256 `ff3da1c1…`)",
        SMALL))
    f.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(ACCENT)))
    f.append(Spacer(1, 8))

    # 1. Resumo executivo
    f.append(Paragraph("1. Resumo executivo", H2))
    f.append(Paragraph(
        f"Benchmark pós-SFT <b>completo</b>: 1.446 runs (2 variantes × 723) sem erros. "
        f"O SFT/QLoRA eleva a acurácia de <b>{ov[('f1', q)]['accuracy_pct']}% → {ov[('f2', q)]['accuracy_pct']}%</b> "
        f"(Q4_K_M) e de <b>{ov[('f1', u)]['accuracy_pct']}% → {ov[('f2', u)]['accuracy_pct']}%</b> (UD-equiv), "
        f"com sensibilidade {ov[('f1', q)]['sensitivity_pct']}% → {ov[('f2', q)]['sensitivity_pct']}% e "
        f"{ov[('f1', u)]['sensitivity_pct']}% → {ov[('f2', u)]['sensitivity_pct']}%. "
        f"McNemar zero-shot→SFT: {cA} pares discordantes a favor do SFT vs {bA} a favor do zero-shot na Q4_K_M "
        f"(p = {pA:.2g}) e {cB} vs {bB} na UD-equiv (p = {pB:.2g})"
        f"{'; diferença significativa a 5% em ambas' if pA < 0.05 and pB < 0.05 else ''}. "
        f"Entre quantizações pós-SFT, Q4_K_M {ov[('f2', q)]['accuracy_pct']}% vs UD-equiv {ov[('f2', u)]['accuracy_pct']}% "
        f"(McNemar p = {pC:.3f}). Adesão de protocolo salta para <b>0 abstenções · 100% unânime · 100% JSON válido · "
        f"100% alinhamento clínico</b> nas duas variantes, e a energia cai {438437.38 / 1000:.0f}→{float(ov[('f2', q)]['hw_total_energy_joules']) / 1000:.0f} kJ e "
        f"{294213.74 / 1000:.0f}→{float(ov[('f2', u)]['hw_total_energy_joules']) / 1000:.0f} kJ.",
        BODY))
    f.append(Spacer(1, 6))

    # 2. Resultados lado a lado (Fase 1 vs Fase 2)
    f.append(Paragraph("2. Resultados — zero-shot vs SFT (OVERALL, 241 imagens)", H2))
    MET = [
        ("accuracy_pct", "Acurácia (%)"),
        ("sensitivity_pct", "Sensibilidade (%)"),
        ("specificity_pct", "Especificidade (%)"),
        ("precision_pos_pct", "Precision positivos (%)"),
        ("f1_positive_pct", "F1 positivos (%)"),
        ("macro_f1_pct", "Macro-F1 (%)"),
        ("balanced_accuracy_pct", "Acurácia balanceada (%)"),
        ("abstentions", "Abstenções"),
        ("unanimous_3_of_3_pct", "Unânime 3/3 (%)"),
        ("valid_json_runs_pct", "JSON válido (%)"),
        ("truncated_runs_pct", "Truncamento (%)"),
        ("clinical_alignment_pct", "Alinhamento clínico (%)"),
        ("latency_median_s", "Latência mediana (s)"),
        ("ttft_median_ms", "TTFT mediana (ms)"),
        ("decode_tps_median", "Decode mediano (tok/s)"),
        ("hw_power_mean_w", "Potência média (W)"),
        ("hw_temp_tj_max_c", "TJ máximo (°C)"),
        ("hw_total_energy_joules", "Energia total (J)"),
        ("total_duration_h", "Duração total (h)"),
    ]
    rows = [["Métrica", "F1 Q4_K_M", "F2 Q4_K_M (SFT)", "F1 UD", "F2 UD (SFT)"]]
    for key, label in MET:
        rows.append([label, ov[("f1", q)][key], ov[("f2", q)][key],
                     ov[("f1", u)][key], ov[("f2", u)][key]])
    f.append(make_table(rows, widths=[5.8 * cm, 2.6 * cm, 3.0 * cm, 2.6 * cm, 3.0 * cm]))
    f.append(Spacer(1, 4))
    wq = wilson(corr[("f2", q)], n_img)
    wu = wilson(corr[("f2", u)], n_img)
    f.append(Paragraph(
        f"IC 95% Wilson (acurácia pós-SFT): Q4_K_M [{wq[0] * 100:.1f}, {wq[1] * 100:.1f}] "
        f"({corr[('f2', q)]}/{n_img}) · UD-equiv [{wu[0] * 100:.1f}, {wu[1] * 100:.1f}] ({corr[('f2', u)]}/{n_img}). "
        f"Energia por imagem: {e_per_img[('f1', q)]:.0f}→{e_per_img[('f2', q)]:.0f} J (Q4_K_M) · "
        f"{e_per_img[('f1', u)]:.0f}→{e_per_img[('f2', u)]:.0f} J (UD).", SMALL))
    f.append(Spacer(1, 8))

    # 3. McNemar pareado (3 comparações)
    f.append(Paragraph("3. Comparações pareadas por imagem (McNemar exato)", H2))
    for title, (b_, c_, ok, bad, nn_, p_) in [
        ("A — Q4_K_M: zero-shot (Fase 1) vs SFT (Fase 2)", (bA, cA, okA, badA, nA, pA)),
        ("B — UD-equiv: zero-shot (Fase 1) vs SFT (Fase 2)", (bB, cB, okB, badB, nB, pB)),
        ("C — Fase 2: Q4_K_M vs UD-equiv (ambas pós-SFT)", (bC, cC, okC, badC, nC, pC)),
    ]:
        f.append(Paragraph(title, BODY))
        f.append(make_table([
            [", ", "B correta", "B errada"],
            ["A correta", str(ok), str(b_)],
            ["A errada", str(c_), str(bad)],
        ], widths=[4.2 * cm, 4.0 * cm, 4.0 * cm]))
        f.append(Spacer(1, 2))
        f.append(Paragraph(
            f"Pares válidos: {nn_}/{n_img} · discordantes: b={b_} (só A), c={c_} (só B) · "
            f"binomial exata bilateral: <b>p = {p_:.4g}</b> → "
            f"{('diferença significativa a 5%' if p_ < 0.05 else 'sem diferença significativa a 5%')}.", SMALL))
        f.append(Spacer(1, 6))
    f.append(PageBreak())

    # 4. Por projeção radiográfica (Fase 2)
    f.append(Paragraph("4. Estratos por ViewPosition — Fase 2 (acurácia % / n)", H2))
    views = sorted(set(st[("f2", q)]) | set(st[("f2", u)]))
    rows = [["Projeção", "n", "Q4 acc", "UD acc", "Q4 sens", "UD sens", "Q4 esp", "UD esp"]]
    for vname in views:
        a, b2 = st[("f2", q)].get(vname), st[("f2", u)].get(vname)
        if not a or not b2:
            continue
        rows.append([vname, a["n_images"], a["accuracy_pct"], b2["accuracy_pct"],
                     a["sensitivity_pct"], b2["sensitivity_pct"],
                     a["specificity_pct"], b2["specificity_pct"]])
    f.append(make_table(rows, widths=[3.0 * cm, 1.2 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm]))
    f.append(Spacer(1, 8))

    # 5. Desempenho pareado pós-SFT
    f.append(Paragraph("5. Desempenho pareado pós-SFT (médias por imagem, 241 imagens)", H2))
    f.append(make_table([
        ["Indicador", "Q4_K_M", "UD-equiv", "Δ (UD − Q4_K_M)"],
        ["Wall médio/run (s)", f"{wall_q / n_img:.1f}", f"{wall_u / n_img:.1f}", f"{(wall_u - wall_q) / n_img:+.1f}"],
        ["TTFT médio (ms)", f"{ttft_q / n_img:.0f}", f"{ttft_u / n_img:.0f}", f"{(ttft_u - ttft_q) / n_img:+.0f}"],
        ["Decode médio (tok/s)", f"{dec_q / n_img:.2f}", f"{dec_u / n_img:.2f}", f"{(dec_u - dec_q) / n_img:+.2f}"],
        ["Aderência <answer> (runs)", f"{tags[q][0]}/{tags[q][1]}", f"{tags[u][0]}/{tags[u][1]}",
         f"{tags[u][0] - tags[q][0]:+d}"],
    ], widths=[5.4 * cm, 2.8 * cm, 2.8 * cm, 3.2 * cm]))
    f.append(Spacer(1, 8))

    # 6. Confirmação (Estágio 3b) — contexto, não comparável
    conf = json.load(open(os.path.join(RES, "fase2_confirm", "q4_k_m_epoch3", "confirm_summary.json")))
    f.append(Paragraph("6. Confirmação do checkpoint (Estágio 3b — validação, 500 imagens balanceadas)", H2))
    f.append(Paragraph(
        f"Triagem na validação (250 pos / 250 neg, 1 rodada, host, Q4_K_M): acurácia <b>{conf['accuracy_pct']}%</b>, "
        f"sens {conf['sensitivity_pct']}%, esp <b>{conf['specificity_pct']}%</b>, F1(pos) {conf['f1_positive_pct']}%, "
        f"abstenções {conf['abstentions']} — perfil conservador de triagem. "
        f"<i>Não comparável</i> ao teste oficial (201/40 desbalanceado, 3 rodadas, Jetson): classes, rodadas e "
        f"plataforma diferem; serve apenas para confirmar o checkpoint e antecipa o ponto operacional.",
        BODY))
    f.append(Spacer(1, 8))

    # 7. Linha do tempo da Fase 2
    f.append(Paragraph("7. Linha do tempo da Fase 2", H2))
    f.append(make_table([
        ["#", "Etapa", "Resultado"],
        ["1", "Dataset SFT (est. 0–1)", "19.480 treino (4.870 pos + 14.610 neg, 3,0:1) / 3.668 val · 17 ambíguas · blacklist 402 pacientes · 5 gates"],
        ["2", "Exemplos JSONL (est. 2)", "36.654 exemplos · 0 falhas no self-check (parser v2)"],
        ["3", "QLoRA SFT no host (est. 3)", "3.654/3.654 steps · 3h26m39s · eval_loss 0.0188→0.0185→0.0181 (monótona) · epoch 3 vencedor"],
        ["4", "Confirmação F1 (est. 3b)", "500 imagens val · acc 64,2% · esp 93,6% · valid_json 100% · gate APPROVED"],
        ["5", "Export GGUF (est. 4)", "merge 16-bit → F16 + Q4_K_M (receita Fase 1) + UD-equiv (mapa 444 tensores) · hashes verificados"],
        ["6", "Avaliação Jetson (est. 5)", "1.446 runs · 0 erros · 3h58 (Q4) + 3h22 (UD) · paridade 14/14 host↔edge"],
        ["7", "Consolidação (est. 6)", "3 McNemar exatos · tabelas + PDF · integração repo 0.3.0"],
    ], widths=[0.9 * cm, 4.6 * cm, 8.7 * cm]))
    f.append(Spacer(1, 8))

    # 8. Leituras para o artigo
    f.append(Paragraph("8. Leituras para o artigo", H2))
    for txt in [
        "<b>Detecção disparou com o SFT:</b> sensibilidade +%.1f pts (Q4_K_M) e +%.1f pts (UD); F1(pos) %.2f→%.2f e %.2f→%.2f — em teste com 83%% de positivos, o fine-tuning faz o modelo enxergar pneumonia onde o zero-shot errava." % (
            float(ov[("f2", q)]["sensitivity_pct"]) - float(ov[("f1", q)]["sensitivity_pct"]),
            float(ov[("f2", u)]["sensitivity_pct"]) - float(ov[("f1", u)]["sensitivity_pct"]),
            float(ov[("f1", q)]["f1_positive_pct"]), float(ov[("f2", q)]["f1_positive_pct"]),
            float(ov[("f1", u)]["f1_positive_pct"]), float(ov[("f2", u)]["f1_positive_pct"])),
        "<b>Custo na classe minoritária:</b> especificidade caiu para 30,0%%/15,0%% com só 40 negativos no teste e ponto operacional movido para \"presente\"; na validação balanceada o perfil é o inverso (esp 93,6%%/sens 34,8%%) — o ponto operacional do SFT depende da prevalência, não de capacidade clínica.",
        "<b>Protocolo de implantação:</b> 0 abstenções, 100%% unânime 3/3, 100%% JSON válido e 100%% alinhamento clínico nas duas variantes (Fase 1: 2,9–6,2%% de abstenções; alinhamento 49–54%%) — resultado de adesão formativa em si.",
        "<b>Energia e tempo:</b> −%.0f%% (Q4_K_M) e −%.0f%% (UD) de energia total; wall por imagem %.1f→%.1f s e %.1f→%.1f s." % (
            100 * (1 - float(ov[("f2", q)]["hw_total_energy_joules"]) / 438437.38),
            100 * (1 - float(ov[("f2", u)]["hw_total_energy_joules"]) / 294213.74),
            float(ov[("f1", q)]["latency_mean_s"]), float(ov[("f2", q)]["latency_mean_s"]),
            float(ov[("f1", u)]["latency_mean_s"]), float(ov[("f2", u)]["latency_mean_s"])),
        "<b>UD-equiv pós-SFT:</b> segue mais rápida (wall −%.0f%%, TTFT −%.0f%%) e mais fria (TJ −%.1f °C) que a Q4_K_M; a escolha entre quantizações passa a pesar energia/latência." % (
            100 * (wall_q - wall_u) / wall_q, 100 * (ttft_q - ttft_u) / ttft_q,
            float(ov[("f2", q)]["hw_temp_tj_max_c"]) - float(ov[("f2", u)]["hw_temp_tj_max_c"])),
        "<b>Cautelas declaradas:</b> rótulos por proxy (Consolidation=1.0 ∪ Lung Opacity=1.0); treino single-seed (3407); paridade do mmproj entre quantizações declarada em pesos (439/439), não em bytes; confirmação (val/1 rodada) ≠ avaliação oficial (teste/3 rodadas).",
    ]:
        f.append(Paragraph("• " + txt, BODY))

    doc.build(f)
    print("PDF:", OUT_PDF)
    print("CSVs:", OUT_PAIR_F2, OUT_SFT_Q4, OUT_SFT_UD, OUT_MC)
    print(f"McNemar A (Q4 F1→F2): b={bA} c={cA} p={pA:.4g} | B (UD F1→F2): b={bB} c={cB} p={pB:.4g} | C (F2 Q4 vs UD): b={bC} c={cC} p={pC:.4g}")
    print(f"tags: Q4 {tags[q]} | UD {tags[u]}")


if __name__ == "__main__":
    main()
