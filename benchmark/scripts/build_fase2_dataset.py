#!/usr/bin/env python3
"""
scripts/build_fase2_dataset.py — Fase 2, Estágio 1
Constrção do conjunto de treino/validação do SFT (MedGemma 1.5 4B, pneumonia) a
partir do BRAX v1.1.0 local, EXCLUINDO integralmente a blacklist de 402
PatientIDs da Fase 1 (blindagem anti-vazamento: o teste de 241 imagens está
dentro dessa blacklist).

Regras travadas (plano Fase 2, sessão 2026-12-11/12):
- Positivo ("presente"):  Consolidation == 1.0  OU  Lung Opacity == 1.0  (proxy).
- Negativo ("ausente"):   nenhum rótulo proxy positivo (CONS != 1.0 e OP != 1.0;
                          blank = não positivo). Estratos: neg_clean (No Finding=1.0)
                          e neg_other (demais). NOTA: a regra estrita
                          "CONS==0.0 ∧ OP==0.0" colapsa no BRAX (só 19 linhas
                          globais têm Consolidation=0.0 — blank = não mencionado);
                          a operacionalização acima preserva a mesma intenção.
- Ambíguo: -1.0 (incerteza explícita) em CONS/OP → excluído do SFT efetivo, contado.
- Cenários: pos_both / pos_single / neg_clean (No Finding=1.0) / neg_other.
- Confiança (estrita): "alta"  ⇔ (pos_both) OU (neg_clean);
                       "media" ⇔ (pos_single) OU (neg_other).
- achado_principal: "consolidação e opacidade pulmonar" / "consolidação pulmonar" /
  "opacidade pulmonar" / "campos pulmonares limpos" / "achados associados: …" /
  "sem achados associados registrados".
- Split patient-level 90/10 (seed 3407); subamostragem de negativos APENAS no
  treino, até 3:1 (neg:pos), estratificada entre neg_clean/neg_other.
- Gates fail-fast: train ∩ blacklist = ∅; train ∩ val = ∅; teste ⊆ blacklist;
  todo PngPath do manifesto existe em disco.

Somente stdlib. Criar/arquivar — nada é apagado.
"""

import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

BRAX = Path("/home/thcaballicare/Documents/physionet.org/files/brax/1.1.0")
MASTER = BRAX / "master_spreadsheet_update.csv"
REPO_MANIFESTS = Path("/home/thcaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax/benchmark/manifests")
BLACKLIST_FILE = REPO_MANIFESTS / "excluded_patient_ids.txt"
TEST_MANIFEST = REPO_MANIFESTS / "fase1_test_manifest.csv"

OUT_DIR = Path("/home/thcaballicare/benchmarks/medgemma_fase2_base/manifests")
SEED = 3407
RATIO_NEG_POS = 3
VAL_FRACTION = 0.10

LABEL_COLS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Lesion",
    "Lung Opacity", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
    "Support Devices",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    blacklist = {ln.strip() for ln in BLACKLIST_FILE.read_text().splitlines() if ln.strip()}
    assert len(blacklist) == 402, f"blacklist esperada 402, obtida {len(blacklist)}"

    test_pats = set()
    with open(TEST_MANIFEST, newline="") as fh:
        for row in csv.DictReader(fh):
            test_pats.add(row["PatientID"])
    assert len(test_pats) == 121, f"teste esperada 121 pacientes, obtido {len(test_pats)}"
    assert test_pats <= blacklist, "pacientes de teste não contidos na blacklist"

    # ---------- varredura da planilha-mestra ----------
    candidates = []          # linhas fora da blacklist com PNG válido e veredito definido
    ambiguous = []           # veredito indeterminável
    n_rows = n_in_bl = n_missing_png = 0
    counters = {
        "pos_both": 0, "pos_single": 0, "neg_clean": 0, "neg_other": 0,
        "ambiguous_cons_or_op": 0,
    }

    with open(MASTER, newline="") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            n_rows += 1
            pid = row["PatientID"]
            if pid in blacklist:
                n_in_bl += 1
                continue
            png = (row.get("PngPath") or "").strip()
            if not png or not os.path.isfile(BRAX / png):
                n_missing_png += 1
                continue

            cons = (row.get("Consolidation") or "").strip()
            op = (row.get("Lung Opacity") or "").strip()
            nf = (row.get("No Finding") or "").strip()

            if cons == "1.0" or op == "1.0":
                verdict = "presente"
                scenario = "pos_both" if (cons == "1.0" and op == "1.0") else "pos_single"
                if scenario == "pos_both":
                    conf, achado = "alta", "consolidação e opacidade pulmonar"
                elif cons == "1.0":
                    conf, achado = "media", "consolidação pulmonar"
                else:
                    conf, achado = "media", "opacidade pulmonar"
            elif cons == "-1.0" or op == "-1.0":
                scenario = "ambiguous"
                counters["ambiguous_cons_or_op"] += 1
                ambiguous.append({
                    "RowIdx": idx, "PatientID": pid, "PngPath": png,
                    "Consolidation": cons, "LungOpacity": op, "NoFinding": nf,
                    "reason": "-1.0 (incerteza explícita) em CONS/OP",
                })
                continue
            else:
                # Negativo operacional: nenhum rótulo proxy positivo (blank = não positivo).
                # Estrato: neg_clean (No Finding=1.0) x neg_other (demais).
                verdict = "ausente"
                if nf == "1.0":
                    scenario = "neg_clean"
                    conf, achado = "alta", "campos pulmonares limpos"
                else:
                    scenario = "neg_other"
                    conf = "media"
                    others = [c for c in LABEL_COLS
                              if c not in ("Consolidation", "Lung Opacity", "No Finding")
                              and (row.get(c) or "").strip() == "1.0"]
                    if others:
                        pt = {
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
                        achado = "achados associados: " + ", ".join(pt[c] for c in others)
                    else:
                        achado = "sem achados associados registrados"

            counters[scenario] += 1
            labels_present = [c for c in LABEL_COLS if (row.get(c) or "").strip() == "1.0"]
            candidates.append({
                "RowIdx": idx, "PatientID": pid, "PngPath": png,
                "verdict": verdict, "scenario": scenario,
                "confianca": conf, "achado_principal": achado,
                "labels_present": ";".join(labels_present),
                "Consolidation": cons, "LungOpacity": op, "NoFinding": nf,
            })

    # ---------- split patient-level 90/10 ----------
    patients = sorted({c["PatientID"] for c in candidates})
    rng = random.Random(SEED)
    shuffled = patients[:]
    rng.shuffle(shuffled)
    n_val_pat = max(1, round(len(shuffled) * VAL_FRACTION))
    val_pats = set(shuffled[:n_val_pat])
    train_pats = set(shuffled[n_val_pat:])
    assert not (val_pats & train_pats), "sobreposição train/val"
    assert not (train_pats & blacklist), "treino invade a blacklist"

    rows_train = [c for c in candidates if c["PatientID"] in train_pats]
    rows_val = [c for c in candidates if c["PatientID"] in val_pats]

    # ---------- subamostragem 3:1 de negativos (somente treino, estratificada) ----------
    pos_train = [c for c in rows_train if c["verdict"] == "presente"]
    neg_train = [c for c in rows_train if c["verdict"] == "ausente"]
    neg_clean = [c for c in neg_train if c["scenario"] == "neg_clean"]
    neg_other = [c for c in neg_train if c["scenario"] == "neg_other"]
    target_neg = RATIO_NEG_POS * len(pos_train)
    kept_clean = kept_other = None
    if len(neg_train) > target_neg and (neg_clean or neg_other):
        tot = len(neg_clean) + len(neg_other)
        kept_clean = min(len(neg_clean), int(round(target_neg * len(neg_clean) / tot)))
        kept_other = min(len(neg_other), target_neg - kept_clean)
        kept_clean = max(kept_clean, 0)
        kept_other = max(kept_other, 0)
        # Completar rateio: se um estrato ficou abaixo da cota, completa com o outro
        deficit = target_neg - (kept_clean + kept_other)
        if deficit > 0:
            spare_clean = len(neg_clean) - kept_clean
            spare_other = len(neg_other) - kept_other
            take_clean = min(spare_clean, deficit)
            kept_clean += take_clean
            deficit -= take_clean
            kept_other += min(spare_other, deficit)
        neg_clean_sel = rng.sample(neg_clean, kept_clean) if kept_clean < len(neg_clean) else neg_clean
        neg_other_sel = rng.sample(neg_other, kept_other) if kept_other < len(neg_other) else neg_other
        neg_train_sel = neg_clean_sel + neg_other_sel
    else:
        neg_train_sel = neg_train
    rows_train_final = pos_train + neg_train_sel

    # ---------- manifestos ----------
    cols = ["RowIdx", "PatientID", "PngPath", "split", "verdict", "scenario",
            "confianca", "achado_principal", "labels_present",
            "Consolidation", "LungOpacity", "NoFinding"]

    def write_manifest(path: Path, rows, split: str) -> None:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for c in sorted(rows, key=lambda r: (r["PatientID"], r["RowIdx"])):
                r = dict(c)
                r["split"] = split
                w.writerow({k: r[k] for k in cols})

    write_manifest(OUT_DIR / "fase2_train_manifest.csv", rows_train_final, "train")
    write_manifest(OUT_DIR / "fase2_val_manifest.csv", rows_val, "val")

    with open(OUT_DIR / "fase2_ambiguous_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["RowIdx", "PatientID", "PngPath",
                                           "Consolidation", "LungOpacity", "NoFinding", "reason"])
        w.writeheader()
        for a in ambiguous:
            w.writerow(a)

    # ---------- gates finais ----------
    for manifest, split in (("fase2_train_manifest.csv", "train"), ("fase2_val_manifest.csv", "val")):
        with open(OUT_DIR / manifest, newline="") as fh:
            ids = {r["PatientID"] for r in csv.DictReader(fh)}
        assert ids <= (train_pats if split == "train" else val_pats)
        for r in csv.DictReader(open(OUT_DIR / manifest, newline="")):
            assert os.path.isfile(BRAX / r["PngPath"]), f"PNG ausente: {r['PngPath']}"
    assert not ({c["PatientID"] for c in rows_train_final} & {c["PatientID"] for c in rows_val})
    assert not ({c["PatientID"] for c in rows_train_final} & blacklist)

    pos_n = sum(1 for c in rows_train_final if c["verdict"] == "presente")
    neg_n = sum(1 for c in rows_train_final if c["verdict"] == "ausente")
    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "stage": "fase2_estagio1",
        "source_root": str(BRAX),
        "master_spreadsheet": str(MASTER),
        "inputs_sha256": {
            "master_spreadsheet_update.csv": sha256_file(MASTER),
            "excluded_patient_ids.txt": sha256_file(BLACKLIST_FILE),
            "fase1_test_manifest.csv": sha256_file(TEST_MANIFEST),
        },
        "rules": {
            "positive": "Consolidation==1.0 or Lung Opacity==1.0",
            "negative": "nenhum rótulo proxy positivo (CONS!=1.0 e OP!=1.0; blank = nao positivo)",
            "negative_strata": "neg_clean: No Finding==1.0 | neg_other: demais",
            "ambiguous": "-1.0 (incerteza explicita) em CONS/OP — excluído do SFT efetivo",
            "confidence": "alta ⇔ pos_both ou neg_clean; media ⇔ pos_single ou neg_other",
            "ratio_neg_pos_train": RATIO_NEG_POS,
            "split": f"patient-level {int((1-VAL_FRACTION)*100)}/{int(VAL_FRACTION*100)}, seed {SEED}",
        },
        "counts": {
            "rows_total": n_rows,
            "rows_in_blacklist": n_in_bl,
            "rows_outside_missing_png": n_missing_png,
            "candidates_valid": len(candidates),
            "ambiguous_excluded": len(ambiguous),
            "scenarios_candidates": counters,
            "train_patients": len(train_pats),
            "val_patients": len(val_pats),
            "train_rows_final": len(rows_train_final),
            "train_positives": pos_n,
            "train_negatives": neg_n,
            "train_negatives_before_subsample": len(neg_train),
            "train_negatives_clean_kept": kept_clean if kept_clean is not None else len(neg_clean),
            "train_negatives_other_kept": kept_other if kept_other is not None else len(neg_other),
            "val_rows": len(rows_val),
            "val_positives": sum(1 for c in rows_val if c["verdict"] == "presente"),
            "val_negatives": sum(1 for c in rows_val if c["verdict"] == "ausente"),
        },
        "gates": {
            "blacklist_size_402": True,
            "test_121_patients_subset_of_blacklist": True,
            "train_disjoint_from_blacklist": True,
            "train_disjoint_from_val": True,
            "all_manifest_pngs_exist": True,
        },
    }
    audit["counts"]["ratio_neg_pos_train_achieved"] = round(neg_n / pos_n, 3) if pos_n else None
    with open(OUT_DIR / "fase2_dataset_audit_summary.json", "w") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    print("== FASE 2 — ESTÁGIO 1 concluído ==")
    for k, v in audit["counts"].items():
        print(f"  {k}: {v}")
    print("  artefatos:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"    {f}")


if __name__ == "__main__":
    main()
