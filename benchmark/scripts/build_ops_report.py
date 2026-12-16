#!/usr/bin/env python3
"""Relatório operacional + de preparação da Fase 1 (PDF) — somente leitura dos artefatos."""
import csv
import json
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, HRFlowable, PageBreak)

BASE = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
OUT_PDF = os.path.join(BASE, "reports", "fase1_operational_report.pdf")
ACCENT = colors.HexColor("#1a3a5c")

S = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=S["Heading1"], fontSize=16, textColor=ACCENT)
H2 = ParagraphStyle("H2x", parent=S["Heading2"], fontSize=12.5, textColor=ACCENT)
BODY = ParagraphStyle("Bx", parent=S["BodyText"], fontSize=9.5, leading=13.5)
SMALL = ParagraphStyle("Sx", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#444444"))


def make_table(data, widths=None):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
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


def main():
    summary = json.load(open(os.path.join(BASE, "manifests", "dataset_audit_summary.json")))
    mrows = list(csv.DictReader(open(os.path.join(BASE, "manifests", "fase1_test_manifest.csv"))))
    bl = open(os.path.join(BASE, "manifests", "excluded_patient_ids.txt")).read().split()
    pop, pv, smp = summary["population"], summary["png_validity"], summary["sample"]

    # estado vivo da execução (Jetson, via SSH) — best-effort
    live = {}
    try:
        import subprocess
        out = subprocess.check_output(
            ["ssh", "-i", os.path.expanduser("~/.ssh/id_ed25519_audit"),
             "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "IdentitiesOnly=yes",
             os.environ.get("USER", "user") + "@192.168.1.50",
             "R=~/benchmarks/medgemma_fase1_base/results/jetson_q4_k_m;"
             "wc -l < $R/consolidated_predictions.jsonl 2>/dev/null;"
             "wc -l < $R/raw_runs.jsonl 2>/dev/null"],
            text=True).split()
        live["consolidated"] = int(out[0]) if out[0].isdigit() else 0
        live["raw"] = int(out[1]) if len(out) > 1 and out[1].isdigit() else 0
    except Exception:
        pass

    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        title="Relatório Operacional — Fase 1 MedGemma/BRAX", author="Benchmark MedGemma 1.5 4B — Edge AI")
    f = []
    W = doc.width

    f.append(Paragraph("Relatório Operacional e de Preparação — Fase 1", H1))
    f.append(Paragraph(
        "Projeto: Viabilidade de Vision-Language Models (MedGemma 1.5 4B) em Computação de Borda "
        "para Análise Auxiliar Offline de Raio-X de Tórax (Pneumonia) — BRAX v1.1.0", SMALL))
    f.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} · host `thx570` (NixOS, RTX 4090) · "
        f"edge `thx570nano` (192.168.1.50, Jetson Orin Nano Super 8 GB @ 25 W MAXN_SUPER + jetson_clocks)",
        SMALL))
    f.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    f.append(Spacer(1, 8))

    # 1. Resumo executivo
    f.append(Paragraph("1. Resumo executivo", H2))
    prog = live.get("consolidated")
    f.append(Paragraph(
        f"Esta fase consolida (a) a construção da amostra oficial de benchmark a partir do BRAX v1.1.0 "
        f"(325 GB; {summary['dataset_total_rows']:,} registros; {smp['total_images']} PNGs / "
        f"{smp['positive_patients_sampled'] + smp['negative_patients']} pacientes; proporção "
        f"{smp['ratio_pos_neg']}:1; blacklist de {len(bl)} PatientIDs) e (b) a engenharia operacional da "
        f"execução no edge: correções de motor de inferência, instrumentação de métricas e telemetria, "
        f"com o lote <b>jetson_q4_k_m</b> em execução com métricas completas"
        + (f" ({prog}/241 imagens consolidadas no momento desta geração)" if prog is not None else "")
        + ". Nenhum artefato original foi apagado — todas as rodadas superadas foram arquivadas.", BODY))
    f.append(Spacer(1, 6))

    # 2. Dataset
    f.append(Paragraph("2. Dataset BRAX e coorte oficial (Fase 1)", H2))
    f.append(make_table([
        ["Etapa", "Registros", "Pacientes", "Observação"],
        ["Total bruto (master_spreadsheet_update.csv)", f"{pop['pneumonia_1_rows'] + pop['pneumonia_0_clean_rows'] + pop['pneumonia_neg1_rows'] + (summary['dataset_total_rows'] - pop['pneumonia_1_rows'] - pop['pneumonia_0_clean_rows'] - pop['pneumonia_neg1_rows']):,}", f"{summary['dataset_unique_patients']:,}", "Base completa"],
        ["Candidatos positivos (1.0)", f"{pop['pneumonia_1_rows']}", f"{pop['pneumonia_1_patients']}", f"{pv['positive_rows_missing_png']} sem PNG válido"],
        ["Candidatos negativos limpos (0.0)", f"{pop['pneumonia_0_clean_rows']}", f"{pop['pneumonia_0_clean_patients']}", "2 pacientes cruzados removidos; 2 sem PNG"],
        ["PNG válidos em disco", f"{pv['positive_rows_valid_png'] + pv['negative_rows_valid_png']}", f"{pv['positive_patients_with_png'] + pv['negative_patients_with_png']}", "PIL verify (Pillow 13)"],
        ["Amostra oficial (seed 3407)", f"{smp['total_images']}", f"{smp['positive_patients_sampled'] + smp['negative_patients']}", f"{smp['positive_images']} pos + {smp['negative_images']} neg"],
        ["Blacklist Fase 2 (SFT)", "—", f"{len(bl)}", "380 pos + 22 neg limpos"],
    ], widths=[5.6 * cm, 2.2 * cm, 2.2 * cm, 4.2 * cm]))
    f.append(Spacer(1, 4))
    f.append(Paragraph(
        "Portões de validação: 241 arquivos == 241 linhas do manifest; zero PatientID cruzando classes; "
        "121 pacientes do teste ⊂ 402 da blacklist; 0 linhas sem arquivo físico; hierarquia "
        "<PatientID>/Study/…/image-*.png preservada; 106,3 MB copiados fisicamente.", SMALL))
    f.append(Spacer(1, 8))

    # 3. Linha do tempo operacional
    f.append(Paragraph("3. Linha do tempo operacional (engineered corrections)", H2))
    f.append(make_table([
        ["#", "Evento", "Desfecho / evidência"],
        ["1", "Acesso SSH host→edge sem chave", "Chave de auditoria (`id_ed25519_audit`, sem passphrase) autorizada via ssh-copy-id; `ssh -o IdentitiesOnly=yes` operacional"],
        ["2", "Divergência host↔Jetson do script", "scp com paridade por SHA-256; hash final da execução: `9fe53785…`"],
        ["3", "UD-Q4_K_XL: 723/723 runs com rc=1 (~0,11 s)", "Arquivo íntegro (sha256 confere) e GGUF v3/444 tensors válido → falha específica do `llama-mtmd-cli` experimental; arquivado em `failed_run_v1/`"],
        ["4", "prefill/decode tps sempre None", "Causa raiz: mtmd-cli não emite timings; `--perf` padrão false; `llama_perf_context_print` existe (llama-context.cpp:5111)"],
        ["5", "Troca de motor: `llama-mtmd-cli` → `llama-cli` canônico", "Suporta `--image`/`--mmproj`; imprime rodapé `--perf` [ Prompt: X t/s | Generation: Y t/s ]; carrega a UD sem erro"],
        ["6", "Flags adicionadas: `--perf`, `--no-display-prompt`, `--single-turn`", "Anti-trava de stdin; stdout limpo (TTFT true); timings gravados"],
        ["7", "Console do llama-cli escreve em /dev/tty (stdout vazio → fail-fast exit=0)", "Captura via pty; `pty.fork()` com controlling terminal = pty → todo o console capturado"],
        ["8", "Relançamento final (23:43:58)", "run 1: rc=0, prefill 182,5 t/s, decode 20,4 t/s, JSON 3/3; [1/241] unânime; [2/241] em curso"],
    ], widths=[0.9 * cm, 6.3 * cm, 7.0 * cm]))
    f.append(Spacer(1, 8))

    # 4. Estado da execução
    f.append(Paragraph("4. Estado verificado da execução (jetson_q4_k_m)", H2))
    f.append(make_table([
        ["Indicador (imagem POS-0001, GT=1)", "Valor"],
        ["Votos / resultado", "[1, 1, 1] → Pneumonia presente (unânime 3/3)"],
        ["Prefill (rodapé --perf)", "182,2 tokens/s (média das 3 rodadas)"],
        ["Decode", "20,4 tokens/s"],
        ["TTFT (processo → 1º caractere gerado)", "5,96 s (load + codificação visual mmproj + prefill)"],
        ["Latência por rodada (wall)", "~31 s"],
        ["Memória unificada (pico)", "5,36 GB / 8 GB"],
        ["Temperatura TJ (máx)", "59,6 °C"],
        ["Potência VDD_IN (média/pico janela)", "17,5 W (regime 25 W MAXN_SUPER)"],
        ["Progresso na geração deste relatório", f"{prog if prog is not None else '—'} / 241 consolidadas · {live.get('raw', '—')} raw runs"],
        ["ETA estimado", "~6,5 h para as 241 imagens (≈06:30), depois jetson_ud_q4_k_xl"],
    ], widths=[7.4 * cm, 6.8 * cm]))
    f.append(Spacer(1, 8))

    # 5. Artefatos
    f.append(Paragraph("5. Artefatos (criados/arquivados — nada apagado)", H2))
    f.append(make_table([
        ["Caminho", "Conteúdo"],
        ["images/positive/ · images/negative/", f"{smp['positive_images']} + {smp['negative_images']} PNGs (102 MB), hierarquia preservada"],
        ["manifests/fase1_test_manifest.csv", f"{len(mrows)} linhas com metadados clínicos completos"],
        ["manifests/excluded_patient_ids.txt", f"{len(bl)} PatientIDs bloqueados para o SFT"],
        ["manifests/dataset_audit_summary.json", "Auditoria 325 GB vs amostra, seed, proporção, PNGs ausentes"],
        ["results/jetson_q4_k_m/", "Lote em curso (raw_runs.jsonl, consolidated_predictions.jsonl, tegrastats.log)"],
        ["results/jetson_q4_k_m/partial_run_v1/", "9 imagens (motor mtmd-cli, sem timings)"],
        ["results/jetson_q4_k_m/partial_run_v2/", "Rodadas mtmd/llama-cli com stdout vazio (arquivadas)"],
        ["results/jetson_ud_q4_k_xl/failed_run_v1/", "723 runs rc=1 do mtmd-cli (histórico do diagnóstico)"],
        ["scripts/", "build_fase1_dataset.py · build_fase1_report.py · run_fase1_benchmark.py · build_ops_report.py · rerun_jetson_pair.sh"],
        ["reports/", "fase1_dataset_report.pdf · fase1_operational_report.pdf (este arquivo)"],
    ], widths=[6.0 * cm, 8.2 * cm]))
    f.append(PageBreak())

    # 6. Notas metodológicas
    f.append(Paragraph("6. Notas metodológicas para o artigo", H2))
    for txt in [
        "<b>Motor de inferência:</b> `llama-mtmd-cli` (build 12842, commit a43d06ef9) é o CLI experimental multimodal; a execução padrão usa o `llama-cli` canônico da mesma build, com `--perf` (timings internos), `--no-display-prompt` (stdout limpo) e `--single-turn` (saída após uma resposta). O próprio log do mtmd recomenda o `llama-cli` para uso normal.",
        "<b>Vazão (prefill/decode):</b> lida do rodapé `--perf` do próprio motor (`[ Prompt: X t/s | Generation: Y t/s ]`), com parser de timings derivado por cálculo (tokens/ms) como fallback — à prova de mudança de formato de log.",
        "<b>TTFT:</b> tempo do início do processo até o primeiro caractere gerado após o eco do prompt (inclui load do modelo e codificação visual do mmproj via pty capturado).",
        "<b>VDD_IN:</b> potência do módulo inteiro (SoC + GPU + CPU + DRAM), amostrada a cada 200 ms pelo tegrastats; energia por exame = potência média × duração.",
        "<b>Parser clínico:</b> extrai o último bloco `<think>/<answer>` (robusto ao eco do prompt, que contém as tags abertas no template) e normaliza `presente/ausente` (+ sinônimos) para 1/0.",
        "<b>Abstenções:</b> discordância 1-1-1 ou JSON inválido nas 3 rodadas → ABSTENÇÃO, penalizada como FN (positivos) e FP (negativos) na matriz consolidada.",
        "<b>Votação:</b> maioria simples ≥ 2/3 a `--temp 0.0`; concordância unânime 3/3 reportada como indicador de estabilidade.",
        "<b>Regime energético:</b> 25 W (MAXN_SUPER) com `jetson_clocks` (frequências estáticas, DVFS suprimido); estado capturado em `hw_profile_captured` do JSON final.",
    ]:
        f.append(Paragraph("• " + txt, BODY))
    f.append(Spacer(1, 8))

    # 7. Próximos passos
    f.append(Paragraph("7. Próximos passos", H2))
    for txt in [
        "Monitoramento passivo do `jetson_q4_k_m` (marcos por SSH; alarmes de truncamento, TJ, abstenções).",
        "`jetson_ud_q4_k_xl` na sequência da mesma cadeia tmux — o `llama-cli` já carregou este GGUF sem erro, portanto a rerun deve completar as 723 runs.",
        "Execuções do host com paridade de motor: `host_q4_k_m` via `~/llama.cpp/build/bin/llama-cli` (mesmas flags) e `host_bf16` (PyTorch/Transformers BF16).",
        "rsync de `results/` edge→host; `sudo chown` já encadeado ao final da cadeia tmux.",
        "Consolidação analítica: métricas pareadas, McNemar/Fisher entre os 4 motores, estratificação por `ViewPosition`, e relatório final do artigo.",
    ]:
        f.append(Paragraph("• " + txt, BODY))

    doc.build(f)
    print("PDF:", OUT_PDF)


if __name__ == "__main__":
    main()