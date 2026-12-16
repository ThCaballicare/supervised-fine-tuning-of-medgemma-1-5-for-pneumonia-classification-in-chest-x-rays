#!/usr/bin/env python3
"""McNemar complementar da Fase 1 (artigo §4.3).

Recalcula, a partir das predições por imagem já consolidadas na repo, as duas
análises pareadas Q4_K_M × UD-Q4_K_XL citadas no manuscrito:

  - estrita     — só os pares com decisão válida nas duas variantes (219 pares);
    as 22 abstenções (≥1 variante) são excluídas do teste (Q4 acertou 9 · UD 4);
  - penalizada  — abstenção conta como erro; cobre todos os 241 pares
    (análise complementar do artigo, p = 0,712).

Saída: results/tables/table_fase1_mcnemar_complementar.csv (stdlib apenas).
"""
import os
import csv
from math import comb
from pathlib import Path

REPO = Path(os.path.expanduser("~/supervised-fine-tuning-of-medgemma-1-5-for-pneumonia-classification-in-chest-x-rays"))
PRED = REPO / "results/statistics"
OUT = REPO / "results/tables/table_fase1_mcnemar_complementar.csv"


def load(variant: str):
    with open(PRED / f"fase1_predictions_{variant}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mcnemar_p_exact(b: int, c: int) -> float:
    """Teste exato bilateral de McNemar (α = 0,05 no manuscrito)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) * 2 ** (-n))


q4, ud = load("q4_k_m"), load("ud_q4_k_xl")
assert len(q4) == len(ud) == 241, f"esperava 241 pares; veio {len(q4)} × {len(ud)}"

excluded = q4_ex = ud_ex = b_strict = c_strict = b_pen = c_pen = 0
for a, u in zip(q4, ud):
    a_ok = a["outcome_code"] in ("TP", "TN")
    u_ok = u["outcome_code"] in ("TP", "TN")
    if a_ok and not u_ok:
        b_pen += 1
    elif u_ok and not a_ok:
        c_pen += 1
    if a["outcome_code"] == "ABSTENCAO" or u["outcome_code"] == "ABSTENCAO":
        excluded += 1
        q4_ex += int(a_ok)
        ud_ex += int(u_ok)
    else:
        if a_ok and not u_ok:
            b_strict += 1
        elif u_ok and not a_ok:
            c_strict += 1

rows = [
    {
        "analysis": "strict_mcnemar_valid_pairs",
        "n_pairs": 241 - excluded,
        "b_exclusive_q4": b_strict,
        "c_exclusive_ud": c_strict,
        "p_exact_two_sided": f"{mcnemar_p_exact(b_strict, c_strict):.6f}",
        "pairs_with_abstention": excluded,
        "q4_correct_in_abstained": q4_ex,
        "ud_correct_in_abstained": ud_ex,
        "note": "teste primário do artigo — pares com decisão válida nas duas variantes",
    },
    {
        "analysis": "penalized_mcnemar_all_241",
        "n_pairs": 241,
        "b_exclusive_q4": b_pen,
        "c_exclusive_ud": c_pen,
        "p_exact_two_sided": f"{mcnemar_p_exact(b_pen, c_pen):.6f}",
        "pairs_with_abstention": excluded,
        "q4_correct_in_abstained": q4_ex,
        "ud_correct_in_abstained": ud_ex,
        "note": "análise complementar do artigo — abstenção conta como erro (p = 0,712)",
    },
]

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

for r in rows:
    print(f"{r['analysis']}: n={r['n_pairs']} b={r['b_exclusive_q4']} c={r['c_exclusive_ud']} p={r['p_exact_two_sided']}")
print("OUT:", OUT)
