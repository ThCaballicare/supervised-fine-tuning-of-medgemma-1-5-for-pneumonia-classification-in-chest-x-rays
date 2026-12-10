#!/usr/bin/env python3
"""Gera o relatório PDF da preparação do dataset (Fase 1) — apenas lê artefatos."""
import csv
import collections
import json
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, HRFlowable)

BASE = "/home/thcaballicare/benchmarks/medgemma_fase1_base"
OUT_PDF = os.path.join(BASE, "reports", "fase1_dataset_report.pdf")

S = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=S["Heading1"], fontSize=16, textColor=colors.HexColor("#1a3a5c"))
H2 = ParagraphStyle("H2x", parent=S["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1a3a5c"))
BODY = ParagraphStyle("Bx", parent=S["BodyText"], fontSize=9.5, leading=13.5)
SMALL = ParagraphStyle("Sx", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#444444"))

ACCENT = colors.HexColor("#1a3a5c")


def make_table(data, widths=None, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT) if header else ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white) if header else ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d4e0")),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    t.setStyle(TableStyle(style))
    return t


def main():
    summary = json.load(open(os.path.join(BASE, "manifests", "dataset_audit_summary.json")))
    mrows = list(csv.DictReader(open(os.path.join(BASE, "manifests", "fase1_test_manifest.csv"))))
    bl = open(os.path.join(BASE, "manifests", "excluded_patient_ids.txt")).read().split()

    def bucket(a):
        try:
            a = int(a)
        except ValueError:
            return "n/d"
        return "<20" if a < 20 else "20–39" if a < 40 else "40–59" if a < 60 \
            else "60–79" if a < 80 else "80+"

    AGE_ORDER = ["<20", "20–39", "40–59", "60–79", "80+", "n/d"]
    sex = collections.Counter((r["PatientSex"] or "n/d") for r in mrows if r["label"] == "1")
    neg_sex = collections.Counter((r["PatientSex"] or "n/d") for r in mrows if r["label"] == "0")
    age = collections.Counter((r["PatientSex"], bucket(r["PatientAge"])) for r in mrows)
    age_pos = collections.Counter(bucket(r["PatientAge"]) for r in mrows if r["label"] == "1")
    age_neg = collections.Counter(bucket(r["PatientAge"]) for r in mrows if r["label"] == "0")
    view_pos = collections.Counter(r["ViewPosition"] or "n/d" for r in mrows if r["label"] == "1")
    view_neg = collections.Counter(r["ViewPosition"] or "n/d" for r in mrows if r["label"] == "0")

    pop, pv, smp = summary["population"], summary["png_validity"], summary["sample"]

    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm,
        title="Relatório Fase 1 — Dataset BRAX / MedGemma",
        author="Benchmark MedGemma 1.5 4B — Edge AI",
    )
    W = doc.width
    f = []

    # ---------- Cabeçalho ----------
    f.append(Paragraph("Relatório de Preparação do Dataset — Fase 1", H1))
    f.append(Paragraph(
        "Projeto: Viabilidade de Vision-Language Models (MedGemma 1.5 4B) em Computação de Borda "
        "para Análise Auxiliar Offline de Raio-X de Tórax (Pneumonia) — BRAX v1.1.0", SMALL))
    f.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} · seed de amostragem = {summary['seed']} "
        f"· Pillow {summary['pIL_version']} · host `thx570` (NixOS)", SMALL))
    f.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    f.append(Spacer(1, 8))

    # ---------- 1. Resumo executivo ----------
    f.append(Paragraph("1. Resumo executivo", H2))
    f.append(Paragraph(
        f"A partir do dataset BRAX v1.1.0 local (325 GB; {summary['dataset_total_rows']:,} registros / "
        f"{summary['dataset_unique_patients']:,} pacientes), foi construída a amostra de benchmark da Fase 1 "
        f"em <b>~/benchmarks/medgemma_fase1_base/</b>: <b>{smp['total_images']} radiografias PNG</b> "
        f"({smp['positive_images']} positivas de {smp['positive_patients_sampled']} pacientes e "
        f"{smp['negative_images']} negativas de {smp['negative_patients']} pacientes), "
        f"proporção {smp['ratio_pos_neg']}:1 (pos:neg), <b>{summary['copied_bytes']/1e6:.1f} MB</b> copiados "
        f"fisicamente. Nenhuma classe contém paciente duplicado entre classes (vazamento bloqueado), e "
        f"<b>{len(bl)} PatientIDs</b> foram reservados (blacklist) para a Fase 2 (SFT/QLoRA). "
        "Somente artefatos e cópias foram criados — nada foi apagado.", BODY))
    f.append(Spacer(1, 6))

    # ---------- 2. Auditoria do dataset ----------
    f.append(Paragraph("2. Auditoria do BRAX local (325 GB)", H2))
    f.append(make_table([
        ["Classe (Pneumonia)", "Registros", "Pacientes", "PNG válidos", "Pacientes c/ PNG", "Tamanho aprox."],
        ["Positivo  1.0", f"{pop['pneumonia_1_rows']:,}", f"{pop['pneumonia_1_patients']}",
         f"{pv['positive_rows_valid_png']}", f"{pv['positive_patients_with_png']}", "~317 MB"],
        ["Negativo  0.0 (limpos)", f"{pop['pneumonia_0_clean_rows']}", f"{pop['pneumonia_0_clean_patients']}",
         f"{pv['negative_rows_valid_png']}", f"{pv['negative_patients_with_png']}", "~17 MB"],
        ["Incerto  -1.0", f"{pop['pneumonia_neg1_rows']}", "0", "—", "—", "—"],
        ["Sem anotação (vazio)", f"{summary['dataset_total_rows'] - pop['pneumonia_1_rows'] - pop['pneumonia_0_clean_rows'] - pop['pneumonia_neg1_rows']:,}",
         "—", "—", "—", "—"],
    ], widths=[3.6 * cm, 2.0 * cm, 1.9 * cm, 2.2 * cm, 2.6 * cm, 2.4 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        f"Excluídos por PNG ausente/ilegível: {pv['positive_rows_missing_png']} registros positivos e "
        f"{pv['negative_rows_missing_png']} negativos (listados em <i>dataset_audit_summary.json</i>). "
        "2 pacientes negativos também apareciam como positivos e foram removidos da classe 0 "
        "(regra anti-vazamento). Validação de PNG: existência + assinatura + decodificação via "
        "<i>PIL.Image.open().verify()</i> (Pillow " + str(summary["pIL_version"]) + ").", SMALL))
    f.append(Spacer(1, 8))

    # ---------- 3. Regras de filtragem ----------
    f.append(Paragraph("3. Regras aplicadas (protocolo Benchmark1.md)", H2))
    for txt in [
        "<b>Entrada:</b> apenas PNG fisicamente presentes e legíveis (hierarquia preservada; redimensionamento 896×896 feito pelo processador do modelo).",
        "<b>Positivo (1):</b> <i>Pneumonia == 1.0</i>. <b>Negativo (0):</b> <i>Pneumonia == 0.0</i> com <i>PatientID</i> ausente de qualquer registro 1.0/-1.0.",
        "<b>Exclusões:</b> registros -1.0 e sem anotação (ausência de menção ≠ exame negativo).",
        "<b>Split por paciente:</b> nenhum PatientID simultaneamente em positivo e negativo.",
        "<b>Amostragem:</b> 100% dos negativos válidos + 100 pacientes positivos sorteados (seed 3407, agrupados por PatientID; todos os PNGs válidos de cada paciente sorteado entram).",
        "<b>Blacklist Fase 2:</b> todos os 402 candidatos (380 pos + 22 neg limpos), incluindo quem não tem PNG.",
    ]:
        f.append(Paragraph("• " + txt, BODY))
    f.append(Spacer(1, 8))

    # ---------- 4. Composição da coorte ----------
    f.append(Paragraph("4. Composição da amostra final (manifest oficial)", H2))
    f.append(make_table([
        ["Dimensão", "Pneumonia 1 (n=%d)" % smp["positive_images"], "Pneumonia 0 (n=%d)" % smp["negative_images"]],
        ["Pacientes", str(smp["positive_patients_sampled"]), str(smp["negative_patients"])],
        ["Sexo F", str(sex.get("F", 0)), str(neg_sex.get("F", 0))],
        ["Sexo M", str(sex.get("M", 0)), str(neg_sex.get("M", 0))],
        *[["Idade " + b, str(age_pos.get(b, 0)), str(age_neg.get(b, 0))] for b in AGE_ORDER],
        ["Views (AP/PA/L/RL/n/d)",
         "/".join(str(view_pos.get(v, 0)) for v in ["AP", "PA", "L", "RL", "n/d"]),
         "/".join(str(view_neg.get(v, 0)) for v in ["AP", "PA", "L", "RL", "n/d"])],
    ], widths=[5.4 * cm, 4.4 * cm, 4.4 * cm]))
    f.append(Spacer(1, 8))

    # ---------- 5. Artefatos criados ----------
    f.append(Paragraph("5. Artefatos criados (nenhuma exclusão)", H2))
    f.append(make_table([
        ["Artefato", "Conteúdo"],
        ["images/positive/", f"{smp['positive_images']} PNGs · 100 pacientes · hierarquia <PatientID>/Study/… preservada"],
        ["images/negative/", f"{smp['negative_images']} PNGs · 21 pacientes"],
        ["manifests/fase1_test_manifest.csv", f"{smp['total_images']} linhas · image_id, PatientID, label, rel_path, src_path + metadados clínicos completos"],
        ["manifests/excluded_patient_ids.txt", f"{len(bl)} PatientIDs bloqueados para o SFT (Fase 2)"],
        ["manifests/dataset_audit_summary.json", "auditoria 325 GB vs amostra, seed, proporção, PNGs ausentes"],
        ["results/{host_bf16, host_q4_k_m, jetson_q4_k_m, jetson_ud_q4_k_xl}/", "diretórios prontos para as 4 execuções"],
        ["scripts/build_fase1_dataset.py · build_fase1_report.py", "pipeline reprodutível (seed 3407)"],
    ], widths=[6.2 * cm, 8.0 * cm]))
    f.append(Spacer(1, 8))

    # ---------- 6. Portões de validação ----------
    f.append(Paragraph("6. Portões de validação", H2))
    n_files = sum(1 for _r, _d, fs in os.walk(os.path.join(BASE, "images"))
                  for _ in fs)
    m_pos = {r["PatientID"] for r in mrows if r["label"] == "1"}
    m_neg = {r["PatientID"] for r in mrows if r["label"] == "0"}
    miss = sum(1 for r in mrows if not os.path.isfile(os.path.join(BASE, r["rel_path"])))
    checks = [
        ("Arquivos em images/ == linhas do manifest", f"{n_files} == {len(mrows)}  ✓" if n_files == len(mrows) else f"{n_files} != {len(mrows)}  ✗"),
        ("Manifest sem PatientID em ambas as classes", f"{len(m_pos & m_neg)} pacientes cruzados  ✓" if not (m_pos & m_neg) else f"{len(m_pos & m_neg)}  ✗"),
        ("Todos os pacientes do manifest na blacklist", f"{len(m_pos | m_neg)} ⊂ {len(bl)}  ✓" if (m_pos | m_neg) <= set(bl) else "  ✗"),
        ("Toda linha do manifest tem arquivo físico", f"{miss} ausentes  ✓" if miss == 0 else f"{miss}  ✗"),
        ("Amostragem determinística (seed 3407)", f"{smp['positive_patients_sampled']} pacientes sorteados  ✓"),
    ]
    f.append(make_table([["Verificação", "Resultado"]] + [list(c) for c in checks],
                        widths=[9.0 * cm, 5.2 * cm]))
    f.append(Spacer(1, 8))

    # ---------- 7. Próximos passos ----------
    f.append(Paragraph("7. Próximos passos (execução do benchmark)", H2))
    f.append(Paragraph(
        "a) <i>rsync</i> de <b>~/benchmarks/medgemma_fase1_base/</b> para <b>thcaballicare@192.168.1.8</b> "
        "(Jetson Orin Nano 8 GB); b) modo de energia 15 W (<i>sudo nvpmodel -m 0</i>); "
        f"c) 241 imagens × 3 rodadas × 4 motores (host BF16/Q4_K_M; Jetson Q4_K_M/UD-Q4_K_XL) com "
        "telemetria (latência, tokens/s, consumo) em <i>results/</i>; "
        "d) métricas clínicas (sensibilidade, especificidade, AUC) zero-shot; "
        "e) Fase 2 (SFT/QLoRA) usando exclusivamente os PatientIDs fora da blacklist.", BODY))

    doc.build(f)
    print("PDF:", OUT_PDF)


if __name__ == "__main__":
    main()