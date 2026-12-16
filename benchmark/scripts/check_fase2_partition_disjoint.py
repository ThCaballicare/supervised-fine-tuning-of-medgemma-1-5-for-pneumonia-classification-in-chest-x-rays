#!/usr/bin/env python3
"""Fecha a lacuna de auditoria apontada no artigo (§3): verificação explícita da
separação patient-level entre TREINO, VALIDAÇÃO e o TESTE da Fase 1, além da
inclusão do teste na reserva (blacklist) de 402 PatientIDs.

Artefato: results/fase2_partition_disjointness.json
"""
import csv
import json
import os
from datetime import datetime

BASE = os.path.expanduser("~/benchmarks/medgemma_fase2_base")
BASE1 = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
OUT = os.path.join(BASE, "results", "fase2_partition_disjointness.json")


def patient_ids(path, col="PatientID"):
    with open(path, encoding="utf-8-sig") as f:
        return {r[col] for r in csv.DictReader(f)}


def main():
    train = patient_ids(os.path.join(BASE, "manifests", "fase2_train_manifest.csv"))
    val = patient_ids(os.path.join(BASE, "manifests", "fase2_val_manifest.csv"))
    test = patient_ids(os.path.join(BASE1, "manifests", "fase1_test_manifest.csv"))
    blacklist = {l.strip() for l in open(os.path.join(BASE1, "manifests", "excluded_patient_ids.txt")) if l.strip()}

    res = {
        "generated_at": datetime.now().isoformat(),
        "unit": "PatientID",
        "counts": {"train": len(train), "val": len(val), "test": len(test), "blacklist": len(blacklist)},
        "checks": {
            "train_disjoint_val": not (train & val),
            "train_disjoint_test": not (train & test),
            "val_disjoint_test": not (val & test),          # lacuna do artigo (§3)
            "test_subset_of_blacklist": test <= blacklist,
            "train_subset_of_complement_blacklist": not (train & blacklist),
            "val_subset_of_complement_blacklist": not (val & blacklist),
        },
        "overlaps": {
            "train_val": sorted(train & val)[:10],
            "train_test": sorted(train & test)[:10],
            "val_test": sorted(val & test)[:10],
        },
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    ok = all(res["checks"].values())
    for k, v in res["checks"].items():
        print(("✅" if v else "❌"), k)
    print(f"|train|={len(train)} |val|={len(val)} |test|={len(test)} |blacklist|={len(blacklist)}")
    print("OUT:", OUT, "→", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
