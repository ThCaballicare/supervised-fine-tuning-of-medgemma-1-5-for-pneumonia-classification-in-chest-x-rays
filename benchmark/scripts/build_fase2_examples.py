#!/usr/bin/env python3
"""
import os
scripts/build_fase2_examples.py — Fase 2, Estágio 2
Monta os exemplos de treino/validação (JSONL) a partir dos manifestos do Estágio 1:

- turno `user`: PROMPT_TEMPLATE LITERAL da Fase 1 (importado de
  run_fase1_benchmark.py — fonte única da verdade);
- turno `assistant`: <think> com síntese determinística por regras (3 cenários,
  2 fraseologias variantes cada, seleção determinística via seed 3407) +
  <answer> com o JSON de 3 chaves no formato do prompt;
- autoverificação: cada alvo passa pelo parse_structured_output() da Fase 1 e
  deve sair com valid_json, pred_label correto, answer_tag_present e
  clinically_aligned — fail-fast com listagem das falhas.

Somente stdlib. Criar/arquivar — nada é apagado.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

BASE = Path(os.path.expanduser("~/benchmarks/medgemma_fase2_base"))
MANIFESTS = BASE / "manifests"
REPORTS = BASE / "reports"
BRAX = os.path.expanduser("~/Documents/physionet.org/files/brax/1.1.0")
SEED = 3407

FASE1_SCRIPTS = os.path.expanduser("~/supervised-fine-tuning-of-medgemma-1-5-for-pneumonia-classification-in-chest-x-rays/benchmark/scripts")
sys.path.insert(0, FASE1_SCRIPTS)
from run_fase1_benchmark import (  # noqa: E402
    PROMPT_TEMPLATE, POS_TERMS, NEG_TERMS, parse_structured_output,
)

LABEL_PT = {
    "No Finding": "nenhum achado",
    "Enlarged Cardiomediastinum": "aumento cardiomediastínico",
    "Cardiomegaly": "cardiomegalia",
    "Lung Lesion": "lesão pulmonar",
    "Lung Opacity": "opacidade pulmonar",
    "Edema": "edema",
    "Consolidation": "consolidação",
    "Pneumonia": "pneumonia",
    "Atelectasis": "atelectasia",
    "Pneumothorax": "pneumotórax",
    "Pleural Effusion": "derrame pleural",
    "Pleural Other": "achado pleural diverso",
    "Fracture": "fratura",
    "Support Devices": "dispositivos de suporte",
}


def assoc_fragment(labels_present: str) -> str:
    """Fragmento determinístico de achados associados (positivos, exceto proxy)."""
    names = [LABEL_PT[c] for c in labels_present.split(";") if c
             and c not in ("Consolidation", "Lung Opacity", "No Finding", "Pneumonia")]
    if not names:
        return ""
    return "Registram-se ainda: " + ", ".join(names) + ". "


def think_positive(core: str, labels_present: str) -> list[str]:
    assoc = assoc_fragment(labels_present)
    return [
        ("Avaliação sistemática da radiografia de tórax. Observam-se sinais de "
         + core + ", compatíveis com processo alveolar. " + assoc
         + "O conjunto dos achados é compatível com pneumonia."),
        ("Análise sistemática do exame radiográfico. Destaca-se " + core
         + " em campo pulmonar, padrão de processo pneumoniaico. " + assoc
         + "A impressão radiográfica é de pneumonia presente no exame."),
    ]


def think_negative_clean() -> list[str]:
    return [
        ("Avaliação sistemática da radiografia de tórax. Campos pulmonares limpos, "
         "sem consolidação focal e sem opacidades parenquimatosas. Seios costofrênicos "
         "sem derrame pleural ou pneumotórax. Silhueta cardiomediastinal e esqueleto "
         "torácico preservados. Ausência de achados sugestivos de pneumonia."),
        ("Análise sistemática do exame. Parênquima pulmonar sem infiltrado, campos "
         "limpos e transparentes. Sem consolidação e sem opacidade. Silhueta "
         "cardiomediastinal dentro da normalidade. Sem critérios radiográficos de "
         "pneumonia."),
    ]


def think_negative_other(names: list[str]) -> list[str]:
    lst = ", ".join(names)
    return [
        ("Avaliação sistemática da radiografia de tórax. Parênquima pulmonar sem "
         "consolidação focal e sem opacidades. Registram-se achados associados: "
         + lst + ". Sem critérios radiográficos para pneumonia."),
        ("Análise sistemática do exame. Campos pulmonares sem opacidade e sem "
         "infiltrado. Achados associados presentes: " + lst
         + ". Quadros de pneumonia não caracterizados no exame."),
    ]


def build_think(row: dict) -> str:
    scenario = row["scenario"]
    labels_present = row["labels_present"]
    if scenario in ("pos_both", "pos_single"):
        core = row["achado_principal"]  # já é a frase clínica correta
        variants = think_positive(core, labels_present)
    elif scenario == "neg_clean":
        variants = think_negative_clean()
    elif scenario == "neg_other":
        names = [LABEL_PT[c] for c in labels_present.split(";") if c
                 and c not in ("Consolidation", "Lung Opacity", "No Finding", "Pneumonia")]
        if not names:
            # neg_other sem achados explícitos → usa prosa de negativo limpo (documentado)
            variants = think_negative_clean()
        else:
            variants = think_negative_other(names)
    else:
        raise ValueError(f"cenário desconhecido: {scenario}")
    vidx = int(hashlib.sha256((str(SEED) + row["PngPath"]).encode()).hexdigest(), 16) % len(variants)
    return variants[vidx]


def build_target(row: dict) -> str:
    think = build_think(row)
    answer = {
        "pneumonia": row["verdict"],
        "confianca": row["confianca"],
        "achado_principal": row["achado_principal"],
    }
    ans_json = json.dumps(answer, ensure_ascii=False)
    return f"<think>\n{think}\n</think>\n<answer>\n{ans_json}\n</answer>"


def self_check(target: str, expected_pred: int) -> dict:
    res = parse_structured_output(target)
    ok = (res["valid_json"] and res["pred_label"] == expected_pred
          and res["answer_tag_present"] and res["clinically_aligned"])
    return {"ok": ok, **res}


def process(manifest_path: Path, out_jsonl: Path) -> dict:
    n = n_ok = n_fail = 0
    per_scenario = {}
    failures = []
    with open(manifest_path, newline="") as fh, open(out_jsonl, "w") as out:
        for row in csv.DictReader(fh):
            n += 1
            target = build_target(row)
            expected = 1 if row["verdict"] == "presente" else 0
            chk = self_check(target, expected)
            sc = row["scenario"]
            per_scenario.setdefault(sc, {"n": 0, "fail": 0})
            per_scenario[sc]["n"] += 1
            if chk["ok"]:
                n_ok += 1
            else:
                n_fail += 1
                per_scenario[sc]["fail"] += 1
                if len(failures) < 10:
                    failures.append({"scenario": sc, "row": row["RowIdx"], "check": chk,
                                     "target": target})
            ex = {
                "images": [f"{BRAX}/{row['PngPath']}"],
                "messages": [
                    {"role": "user", "content": PROMPT_TEMPLATE},
                    {"role": "assistant", "content": target},
                ],
                "meta": {
                    "row_idx": row["RowIdx"], "patient_id": row["PatientID"],
                    "scenario": sc, "verdict": row["verdict"],
                    "confianca": row["confianca"],
                    "achado_principal": row["achado_principal"],
                },
            }
            out.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return {"total": n, "ok": n_ok, "fail": n_fail,
            "per_scenario": per_scenario, "failures": failures}


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    train_res = process(MANIFESTS / "fase2_train_manifest.csv",
                        MANIFESTS / "fase2_examples_train.jsonl")
    val_res = process(MANIFESTS / "fase2_val_manifest.csv",
                      MANIFESTS / "fase2_examples_val.jsonl")

    assert train_res["fail"] == 0, "falhas de autoverificação no treino: " + json.dumps(
        train_res["failures"], ensure_ascii=False, indent=2)
    assert val_res["fail"] == 0, "falhas de autoverificação na validação: " + json.dumps(
        val_res["failures"], ensure_ascii=False, indent=2)

    # ---------- inspeção humana (5–10 exemplos, um por cenário) ----------
    picks = []
    seen = set()
    with open(MANIFESTS / "fase2_examples_train.jsonl") as fh:
        for line in fh:
            ex = json.loads(line)
            sc = ex["meta"]["scenario"]
            if sc not in seen:
                seen.add(sc)
                picks.append(ex)
            if len(picks) >= 4:
                break
    # acrescenta mais 2 por cenário já visto, para amostra de 8
    extra = []
    with open(MANIFESTS / "fase2_examples_train.jsonl") as fh:
        for line in fh:
            ex = json.loads(line)
            if ex["meta"]["scenario"] in seen:
                extra.append(ex)
            if len(extra) >= 8:
                break
    picks = extra[:8]

    lines = [
        "# Inspeção de exemplos — Fase 2, Estágio 2",
        "",
        f"Autoverificação (parser v2 da Fase 1): treino {train_res['ok']}/{train_res['total']} OK"
        f" · validação {val_res['ok']}/{val_res['total']} OK · falhas: 0",
        "",
        "## Contagens por cenário",
        "",
        "| Cenário | Treino | Falhas |",
        "|---|---|---|",
    ]
    for sc, d in sorted(train_res["per_scenario"].items()):
        lines.append(f"| {sc} | {d['n']} | {d['fail']} |")
    lines.append("| val | " + str(val_res["total"]) + " | " + str(val_res["fail"]) + " |")
    lines += ["", "## Amostra (8 exemplos de treino)", ""]
    for ex in picks:
        m = ex["meta"]
        lines += [
            f"### [{m['scenario']}] paciente `{m['patient_id']}` (linha {m['row_idx']})",
            "",
            "**user (PROMPT_TEMPLATE literal da Fase 1):**",
            "",
            "```text",
            PROMPT_TEMPLATE.strip(),
            "```",
            "",
            "**assistant (alvo):**",
            "",
            "```text",
            ex["messages"][1]["content"],
            "```",
            "",
        ]
    (REPORTS / "fase2_example_inspection.md").write_text("\n".join(lines), encoding="utf-8")

    print("== FASE 2 — ESTÁGIO 2 concluído ==")
    print(f"  treino: {train_res['ok']}/{train_res['total']} exemplos OK (0 falhas)")
    print(f"  validação: {val_res['ok']}/{val_res['total']} exemplos OK (0 falhas)")
    for sc, d in sorted(train_res["per_scenario"].items()):
        print(f"    {sc}: {d['n']}")
    print(f"  inspeção: {REPORTS / 'fase2_example_inspection.md'}")
    print(f"  jsonl: {MANIFESTS / 'fase2_examples_train.jsonl'} | {MANIFESTS / 'fase2_examples_val.jsonl'}")


if __name__ == "__main__":
    main()
