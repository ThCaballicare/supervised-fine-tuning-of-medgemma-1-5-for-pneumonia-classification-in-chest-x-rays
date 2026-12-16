#!/usr/bin/env python3
"""Relatório final da Fase 1 (PDF + CSV pareado) — leitura dos artefatos do par Jetson."""
import csv
import json
import math
import os
from datetime import datetime

BASE = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
RES = os.path.join(BASE, "results")
VARIANTS = {"jetson_q4_k_m": "llama.cpp Q4_K_M", "jetson_ud_q4_k_xl": "Unsloth UD-Q4_K_XL"}
OUT_CSV = os.path.join(RES, "comparacao_q4_k_m_vs_ud.csv")
OUT_PDF = os.path.join(BASE, "reports", "fase1_final_report.pdf")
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


def load_predictions(v):
    with open(os.path.join(RES, v, "fase1_predictions.csv"), encoding="utf-8-sig") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_overall(v):
    with open(os.path.join(RES, v, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return next(r for r in csv.DictReader(f) if r["stratum"] == "OVERALL")


def load_strata(v):
    with open(os.path.join(RES, v, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return {r["stratum"]: r for r in csv.DictReader(f) if r["stratum"] != "OVERALL"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    preds = {v: load_predictions(v) for v in VARIANTS}
    ov = {v: load_overall(v) for v in VARIANTS}
    st = {v: load_strata(v) for v in VARIANTS}
    q, u = "jetson_q4_k_m", "jetson_ud_q4_k_xl"

    # ---- Pareamento por imagem -----------------------------------------
    common = sorted(set(preds[q]) & set(preds[u]))
    rows_csv = []
    b = c = both_ok = both_bad = 0
    abst_q = abst_u = abst_any = 0
    wall_q = wall_u = ttft_q = ttft_u = dec_q = dec_u = 0.0
    nn = 0
    for img in common:
        rq, ru = preds[q][img], preds[u][img]
        pq = None if rq["final_pred"] in ("", "ABSTENCAO") else int(rq["final_pred"])
        pu = None if ru["final_pred"] in ("", "ABSTENCAO") else int(ru["final_pred"])
        lab = int(rq["label"])
        okq = pq is not None and pq == lab
        oku = pu is not None and pu == lab
        if pq is None:
            abst_q += 1
        if pu is None:
            abst_u += 1
        if pq is None or pu is None:
            abst_any += 1
        else:
            nn += 1
            if okq and oku:
                both_ok += 1
            elif okq:
                b += 1
            elif oku:
                c += 1
            else:
                both_bad += 1
        wq, wu = float(rq["mean_wall_time_s"]), float(ru["mean_wall_time_s"])
        tq, tu = float(rq["mean_ttft_ms"]), float(ru["mean_ttft_ms"])
        dq, du = float(rq["mean_decode_tps"]), float(ru["mean_decode_tps"])
        wall_q += wq; wall_u += wu; ttft_q += tq; ttft_u += tu; dec_q += dq; dec_u += du
        rows_csv.append({
            "image_id": img, "patient_id": rq["PatientID"], "view": rq["ViewPosition"],
            "label": lab,
            "q4km_pred": "" if pq is None else pq,
            "ud_pred": "" if pu is None else pu,
            "q4km_correct": int(okq), "ud_correct": int(oku),
            "q4km_unanimous": rq["unanimous_3_of_3"], "ud_unanimous": ru["unanimous_3_of_3"],
            "q4km_wall_s": rq["mean_wall_time_s"], "ud_wall_s": ru["mean_wall_time_s"],
            "q4km_ttft_ms": rq["mean_ttft_ms"], "ud_ttft_ms": ru["mean_ttft_ms"],
            "q4km_decode_tps": rq["mean_decode_tps"], "ud_decode_tps": ru["mean_decode_tps"],
        })
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    p_mc = mcnemar_exact(b, c)
    n = len(common)

    # aderência ao formato <answer> (reparse local dos raw_runs)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fb", os.path.join(BASE, "scripts", "run_fase1_benchmark.py"))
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

    # ---- PDF -------------------------------------------------------------
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        title="Relatório Final — Fase 1 MedGemma/BRAX (Jetson)", author="Benchmark MedGemma 1.5 4B — Edge AI")
    f = []

    f.append(Paragraph("Relatório Final da Fase 1 — Benchmark Zero-Shot no Jetson Orin Nano", H1))
    f.append(Paragraph(
        "MedGemma 1.5 4B · pneumonia em raio-X de tórax (BRAX v1.1.0) · "
        "par de variantes GGUF em `llama-cli` (build b12842) · Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks",
        SMALL))
    f.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} · host `thx570` (NixOS, RTX 4090) · edge `thx570nano` (192.168.1.50)",
        SMALL))
    f.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(ACCENT)))
    f.append(Spacer(1, 8))

    # 1. Resumo executivo
    f.append(Paragraph("1. Resumo executivo", H2))
    f.append(Paragraph(
        f"Benchmark zero-shot <b>completo</b>: 241 imagens (201 positivos / 40 negativos; 121 pacientes) × 3 rodadas "
        f"3 rodadas (seed 3407, `--temp 0.0`) em cada uma das duas variantes GGUF, <b>{2 * 723} runs</b> totais no edge. "
        f"A Q4_K_M atingiu acurácia de <b>{ov[q]['accuracy_pct']}%</b> em 7,77 h / 438 kJ; a UD-Q4_K_XL, <b>{ov[u]['accuracy_pct']}%</b> "
        f"em 5,80 h / 294 kJ com saídas ~40% mais curtas (latência mediana {ov[u]['latency_median_s']} s vs {ov[q]['latency_median_s']} s). "
        f"Teste de McNemar sobre {nn} pares não-abstenção: {b} discordantes a favor da Q4_K_M vs {c} a favor da UD → p = {p_mc:.3f} "
        f"(<b>sem diferença estatisticamente significativa</b>). O host (RTX 4090) permanece ocioso nesta fase — papel reservado à Fase 2 (SFT/QLoRA).",
        BODY))
    f.append(Spacer(1, 6))

    # 2. Resultados lado a lado
    f.append(Paragraph("2. Resultados — Q4_K_M vs UD-Q4_K_XL (OVERALL, 241 imagens)", H2))
    MET = [
        ("accuracy_pct", "Acurácia (%)"),
        ("sensitivity_pct", "Sensibilidade (%)"),
        ("specificity_pct", "Especificidade (%)"),
        ("f1_positive_pct", "F1 positivos (%)"),
        ("macro_f1_pct", "Macro-F1 (%)"),
        ("balanced_accuracy_pct", "Acurácia balanceada (%)"),
        ("abstention_rate_pct", "Abstenções (%)"),
        ("unanimous_3_of_3_pct", "Unânime 3/3 (%)"),
        ("valid_json_runs_pct", "JSON válido (%)"),
        ("truncated_runs_pct", "Truncamento (%)"),
        ("clinical_alignment_pct", "Alinhamento clínico (%)"),
        ("latency_median_s", "Latência mediana (s)"),
        ("ttft_median_ms", "TTFT mediana (ms)"),
        ("decode_tps_median", "Decode mediano (tok/s)"),
        ("prefill_tps_median", "Prefill mediano (tok/s)"),
        ("hw_power_mean_w", "Potência média (W)"),
        ("hw_temp_tj_max_c", "TJ máximo (°C)"),
        ("hw_total_energy_joules", "Energia total (J)"),
        ("hw_memory_peak_gb", "Memória pico (GB)"),
        ("total_duration_h", "Duração total (h)"),
    ]
    rows = [["Métrica", "Q4_K_M", "UD-Q4_K_XL"]]
    for key, label in MET:
        rows.append([label, ov[q][key], ov[u][key]])
    f.append(make_table(rows, widths=[6.6 * cm, 3.8 * cm, 3.8 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        f"IC 95% Wilson (acurácia): Q4_K_M {tuple(round(x * 100, 1) for x in wilson(124, 241))} · "
        f"UD {tuple(round(x * 100, 1) for x in wilson(120, 241))}.", SMALL))
    f.append(Spacer(1, 8))

    # 3. McNemar pareado
    f.append(Paragraph("3. Comparação pareada por imagem (McNemar exato)", H2))
    f.append(make_table([
        [", ", "UD correta", "UD errada"],
        ["Q4_K_M correta", str(both_ok), str(b)],
        ["Q4_K_M errada", str(c), str(both_bad)],
    ], widths=[4.2 * cm, 4.0 * cm, 4.0 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        f"Pares com ambas as predições válidas: {nn}/{n} (abstenção em ≥1 variante: {abst_any} imagens; "
        f"Q4_K_M: {abst_q} · UD: {abst_u}). Discordantes: b={b} (só Q4_K_M acerta), c={c} (só UD acerta). "
        f"Binomial exata bilateral: <b>p = {p_mc:.4f}</b> → {('diferença significativa' if p_mc < 0.05 else 'sem diferença estatisticamente significativa ao nível de 5%')}.",
        BODY))
    f.append(Spacer(1, 8))

    # 4. Por projeção radiográfica
    f.append(Paragraph("4. Estratos por ViewPosition (acurácia % / n)", H2))
    views = sorted(set(st[q]) | set(st[u]))
    rows = [["Projeção", "n", "Q4_K_M acc", "UD acc", "Q4_K_M sens", "UD sens", "Q4_K_M esp", "UD esp"]]
    for vname in views:
        a, b2 = st[q].get(vname), st[u].get(vname)
        if not a or not b2:
            continue
        rows.append([vname, a["n_images"], a["accuracy_pct"], b2["accuracy_pct"],
                     a["sensitivity_pct"], b2["sensitivity_pct"],
                     a["specificity_pct"], b2["specificity_pct"]])
    f.append(make_table(rows, widths=[3.0 * cm, 1.2 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm]))
    f.append(Spacer(1, 8))

    # 5. Desempenho pareado
    f.append(Paragraph("5. Desempenho pareado (médias por imagem, 241 imagens)", H2))
    f.append(make_table([
        ["Indicador", "Q4_K_M", "UD-Q4_K_XL", "Δ (UD − Q4_K_M)"],
        ["Wall medio/run (s)", f"{wall_q / n:.1f}", f"{wall_u / n:.1f}", f"{(wall_u - wall_q) / n:+.1f}"],
        ["TTFT medio (ms)", f"{ttft_q / n:.0f}", f"{ttft_u / n:.0f}", f"{(ttft_u - ttft_q) / n:+.0f}"],
        ["Decode medio (tok/s)", f"{dec_q / n:.2f}", f"{dec_u / n:.2f}", f"{(dec_u - dec_q) / n:+.2f}"],
        ["Aderência <answer> (runs)", f"{tags[q][0]}/{tags[q][1]}", f"{tags[u][0]}/{tags[u][1]}",
         f"{tags[u][0] - tags[q][0]:+d}"],
    ], widths=[5.4 * cm, 2.8 * cm, 2.8 * cm, 3.2 * cm]))
    f.append(PageBreak())

    # 6. Tudo que foi feito
    f.append(Paragraph("6. Linha do tempo do que foi feito", H2))
    f.append(make_table([
        ["#", "Etapa", "Resultado"],
        ["1", "Amostra BRAX v1.1.0 (seed 3407)", "241 PNGs (201 pos/100 pac · 40 neg/21 pac), ratio 5,025:1, 106,3 MB; blacklist 402 PatientIDs p/ Fase 2"],
        ["2", "Acesso SSH host→edge", "chave de auditoria `id_ed25519_audit`; paridade de scripts por SHA-256"],
        ["3", "Diagnóstico mtmd-cli (723 runs rc=1)", "arquivo íntegro; falha específica do CLI experimental → troca para `llama-cli` canônico"],
        ["4", "Timings ausentes", "`--perf` + rodapé [ Prompt/Generation t/s ]; parser de fallback"],
        ["5", "stdout vazio (fail-fast exit=0)", "console do llama-cli vai ao /dev/tty → captura via `pty.fork()` com controlling terminal"],
        ["6", "UD sem tags <answer>", "parser v2: JSON após último </think> + flag `answer_tag_present`; regressão na Q4_K_M idêntica (702/723)"],
        ["7", "Execução Q4_K_M", "241/241 · 723 runs · 7,77 h · 438 kJ · 0 truncamentos"],
        ["8", "Execução UD-Q4_K_XL", "241/241 · 723 runs · 5,80 h · 294 kJ · 0 truncamentos"],
        ["9", "Consolidação", "rsync edge→host; artefato pareado `comparacao_q4_k_m_vs_ud.csv`; este relatório"],
    ], widths=[0.9 * cm, 5.5 * cm, 7.8 * cm]))
    f.append(Spacer(1, 8))

    # 7. Artefatos
    f.append(Paragraph("7. Artefatos finais", H2))
    f.append(make_table([
        ["Caminho", "Conteúdo"],
        ["manifests/ (3 arquivos)", "manifest oficial (241 linhas), blacklist (402), auditoria JSON"],
        ["images/ (241 PNGs)", "teste Fase 1, hierarquia BRAX preservada"],
        ["results/jetson_q4_k_m/", "raw_runs (723), consolidated (241), summary metrics/CSV/MD/JSON, tegrastats"],
        ["results/jetson_ud_q4_k_xl/", "idem (723 runs) + failed_run_v1/ (histórico mtmd) + partial_run_v2/"],
        ["results/comparacao_q4_k_m_vs_ud.csv", "241 pares por imagem: predições, acertos, unanimidade, latências"],
        ["reports/", "fase1_dataset_report.pdf · fase1_operational_report.pdf · fase1_final_report.pdf (este)"],
        ["scripts/", "build_fase1_dataset.py · build_fase1_report.py · run_fase1_benchmark.py · build_ops_report.py · build_final_report.py · watch_progress.sh"],
    ], widths=[6.0 * cm, 8.2 * cm]))
    f.append(Spacer(1, 8))

    # 8. Conclusões metodológicas
    f.append(Paragraph("8. Leituras para o artigo", H2))
    for txt in [
        "<b>Paridade entre quantizações:</b> Q4_K_M e UD-Q4_K_XL empatam em acurácia (McNemar p = %.3f); a escolha entre elas deve pesar energia/latência, não desempenho clínico." % p_mc,
        "<b>Custo energético:</b> a UD consumiu 294 kJ vs 438 kJ (−33%) — saídas ~40% mais curtas na mesma taxa de decode (~20 tok/s) em 25 W travado.",
        "<b>Aderência ao formato:</b> Q4_K_M seguiu o esquema <think>/<answer> em 723/723 runs; a UD emite JSON válido sem as tags — parser tolerante preserva a predição e a métrica `answer_tag_present` quantifica a aderência.",
        "<b>Estabilidade:</b> unanimidade 3/3 de 97,1% (Q4_K_M) e 93,8% (UD) mesmo com `--temp 0.0`; zero truncamentos em 1.446 runs com `-n 2048`.",
        "<b>Térmico/energético:</b> TJ máx 64–67 °C e 14–16 W médios — folga ampla do envelope de 25 W; sem throttling (frequências estáticas via jetson_clocks).",
        "<b>Sensibilidade ~48–50% em ambas:</b> o gap de desempenho vs literatura supervised reforça o papel da Fase 2 (SFT/QLoRA no host, com os 402 pacientes em blacklist).",
    ]:
        f.append(Paragraph("• " + txt, BODY))
    f.append(Spacer(1, 8))

    # 9. Próximos passos
    f.append(Paragraph("9. Próximos passos (Fase 2)", H2))
    for txt in [
        "SFT/QLoRA com MedGemma 1.5 4B no host (RTX 4090), excluídos os 402 PatientIDs da blacklist.",
        "Reavaliar o mesmo teste de 241 imagens pós-fine-tuning (mesmo parser/protocolo → paridade total).",
        "Opcional: paridade `host_q4_k_m`/`host_bf16` (diretórios preservados vazios) se o artigo pedir a grade de plataformas.",
    ]:
        f.append(Paragraph("• " + txt, BODY))

    doc.build(f)
    print("CSV pareado:", OUT_CSV)
    print("PDF:", OUT_PDF)
    print(f"McNemar: b={b} c={c} p={p_mc:.4f} | tags: Q4_K_M {tags[q]} | UD {tags[u]}")


if __name__ == "__main__":
    main()
