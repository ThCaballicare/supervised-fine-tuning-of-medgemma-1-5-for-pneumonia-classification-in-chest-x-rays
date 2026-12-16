#!/usr/bin/env python3
"""Referência de classificação constante (artigo §4.2.1) + delta de macro-F1
das quatro configurações. Calculado dos rótulos reais do teste (201 pos/40 neg)
e dos summaries oficiais das quatro corridas.

Artefato: results/table_fase2_reference_baselines.csv
"""
import csv
import json
import os

BASE = os.path.expanduser("~/benchmarks/medgemma_fase2_base")
BASE1 = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
OUT = os.path.join(BASE, "results", "table_fase2_reference_baselines.csv")


def rule_metrics(labels, preds):
    """labels/preds: listas 0/1 sem abstenção. Métricas com a mesma convenção do runner."""
    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
    tn = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 0)
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
    n = len(labels)
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1p = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    f1n = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return {"accuracy_pct": 100 * (tp + tn) / n, "sensitivity_pct": 100 * sens,
            "specificity_pct": 100 * spec, "balanced_accuracy_pct": 100 * (sens + spec) / 2,
            "macro_f1_pct": 100 * (f1p + f1n) / 2, "TP": tp, "FN": fn, "TN": tn, "FP": fp}


def overall(base, sub):
    with open(os.path.join(base, "results", sub, "fase1_summary_metrics.csv"), encoding="utf-8-sig") as f:
        return next(r for r in csv.DictReader(f) if r["stratum"] == "OVERALL")


def main():
    # rótulos do teste (mesma fonte das corridas)
    with open(os.path.join(BASE1, "results", "jetson_q4_k_m", "fase1_predictions.csv"), encoding="utf-8-sig") as f:
        labels = [int(r["label"]) for r in csv.DictReader(f)]
    n = len(labels)
    P = sum(labels)
    N = n - P

    pos = rule_metrics(labels, [1] * n)   # regra constante positiva
    neg = rule_metrics(labels, [0] * n)   # regra constante negativa

    configs = [
        ("Fase 1", "Q4_K_M", "llama.cpp Q4_K_M", overall(BASE1, "jetson_q4_k_m")),
        ("Fase 1", "UD-Q4_K_XL", "Unsloth UD-Q4_K_XL", overall(BASE1, "jetson_ud_q4_k_xl")),
        ("Fase 2", "Q4_K_M (SFT)", "llama.cpp Q4_K_M (Fase 2 SFT)", overall(BASE, "jetson_q4_k_m")),
        ("Fase 2", "UD-equiv Q4_K_XL (SFT)", "UD-equiv Q4_K_XL (Fase 2 SFT)", overall(BASE, "jetson_ud_q4_k_xl")),
    ]

    rows = []
    for name, metrics, note in [
        ("constante_positiva", pos, f"prediz pneumonia em todas as {n} imagens"),
        ("constante_negativa", neg, f"prediz ausente em todas as {n} imagens"),
    ]:
        rows.append({"config": name, "phase": "referência", "variant": "—",
                     "accuracy_pct": f"{metrics['accuracy_pct']:.2f}",
                     "sensitivity_pct": f"{metrics['sensitivity_pct']:.2f}",
                     "specificity_pct": f"{metrics['specificity_pct']:.2f}",
                     "balanced_accuracy_pct": f"{metrics['balanced_accuracy_pct']:.2f}",
                     "macro_f1_pct": f"{metrics['macro_f1_pct']:.2f}",
                     "delta_macro_f1_vs_const_pos": f"{metrics['macro_f1_pct'] - pos['macro_f1_pct']:+.2f}",
                     "note": note})
    for phase, variant, label, ov in configs:
        m = float(ov["macro_f1_pct"])
        rows.append({"config": variant, "phase": phase, "variant": label,
                     "accuracy_pct": ov["accuracy_pct"], "sensitivity_pct": ov["sensitivity_pct"],
                     "specificity_pct": ov["specificity_pct"],
                     "balanced_accuracy_pct": ov["balanced_accuracy_pct"],
                     "macro_f1_pct": ov["macro_f1_pct"],
                     "delta_macro_f1_vs_const_pos": f"{m - pos['macro_f1_pct']:+.2f}",
                     "note": f"n={n} ({P} pos / {N} neg)"})

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # conferência contra o artigo (§4.2.1: 83,40 / 100 / 0 / 50,00 / 45,48; deltas +1,50 e −2,26)
    expect = {"accuracy_pct": "83.40", "sensitivity_pct": "100.00", "specificity_pct": "0.00",
              "balanced_accuracy_pct": "50.00", "macro_f1_pct": "45.48"}
    ok = all(f"{pos[k]:.2f}" == v for k, v in expect.items())
    print(f"regra constante positiva: acc {pos['accuracy_pct']:.2f} | sens {pos['sensitivity_pct']:.2f} | "
          f"spec {pos['specificity_pct']:.2f} | bal {pos['balanced_accuracy_pct']:.2f} | macroF1 {pos['macro_f1_pct']:.2f}")
    print(f"regra constante negativa: acc {neg['accuracy_pct']:.2f} | macroF1 {neg['macro_f1_pct']:.2f}")
    print(f"delta macroF1: " + " · ".join(f"{r['variant'].split(' (')[0]} {r['phase']}: {r['delta_macro_f1_vs_const_pos']}" for r in rows[2:]))
    print("conferência vs artigo §4.2.1:", "PASS" if ok else "FAIL")
    print("OUT:", OUT)


if __name__ == "__main__":
    main()
