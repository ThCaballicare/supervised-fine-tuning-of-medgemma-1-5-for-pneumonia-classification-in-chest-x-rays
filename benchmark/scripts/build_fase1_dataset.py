#!/usr/bin/env python3
"""
FASE 1 — Construção do dataset de benchmark MedGemma (BRAX v1.1.0).

Regras (protocolo Benchmark1.md):
  * Entrada: PNGs fisicamente presentes e válidos (PIL.Image.open + verify).
  * Positivo (1): Pneumonia == "1.0".
  * Negativo (0): Pneumonia == "0.0" e PatientID ausente de qualquer "1.0"/"-1.0".
  * Excluir "-1.0" e vazios.
  * Sem vazamento: nenhum PatientID em positive e negative simultaneamente.
  * Blacklist: TODOS os 402 pacientes candidatos (380 pos + 22 neg limpos).
  * Amostragem: seed=3407; 100% dos negativos válidos + 100 pacientes
    positivos sorteados (agrupados por PatientID, com TODOS os PNGs válidos).

Somente cria artefatos e cópias — nada é apagado.
"""
import csv
import json
import os
import random
import shutil
import sys
from datetime import datetime, timezone

try:
    from PIL import Image
    PIL_VERSION = Image.__version__ if hasattr(Image, "__version__") else "ok"
except ImportError:
    Image = None
    PIL_VERSION = None

SEED = 3407
N_PATIENTS_POS = 100

ROOT = os.path.expanduser("~/Documents/physionet.org/files/brax/1.1.0")
OUT = os.path.expanduser("~/benchmarks/medgemma_fase1_base")
CSV_MASTER = os.path.join(ROOT, "master_spreadsheet_update.csv")

MANIFEST_DIR = os.path.join(OUT, "manifests")
IMAGES_DIR = os.path.join(OUT, "images")


def png_valid(path: str) -> bool:
    """PNG presente, não-truncado e decodificável (PIL quando disponível)."""
    if not os.path.isfile(path) or os.path.getsize(path) <= 1000:
        return False
    if Image is None:
        with open(path, "rb") as fh:
            return fh.read(8) == b"\x89PNG\r\n\x1a\n"
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def main() -> int:
    # ---------------- Auditoria do CSV mestre ----------------
    with open(CSV_MASTER, newline="") as fh:
        rows = list(csv.DictReader(fh))

    pos_pat, neg_pat, unc_pat = set(), set(), set()
    for r in rows:
        p = r["Pneumonia"].strip()
        if p == "1.0":
            pos_pat.add(r["PatientID"])
        elif p == "0.0":
            neg_pat.add(r["PatientID"])
        elif p == "-1.0":
            unc_pat.add(r["PatientID"])
    neg_clean_pat = neg_pat - pos_pat - unc_pat

    pos_rows = [r for r in rows if r["Pneumonia"].strip() == "1.0"]
    neg_rows = [r for r in rows if r["Pneumonia"].strip() == "0.0"
                and r["PatientID"] in neg_clean_pat]

    # ---------------- Validação física dos PNGs ----------------
    pos_ok, neg_ok = [], []
    pos_missing, neg_missing = [], []
    for r in pos_rows:
        (pos_ok if png_valid(os.path.join(ROOT, r["PngPath"])) else pos_missing).append(r)
    for r in neg_rows:
        (neg_ok if png_valid(os.path.join(ROOT, r["PngPath"])) else neg_missing).append(r)

    pos_ok_by_pat = {}
    for r in pos_ok:
        pos_ok_by_pat.setdefault(r["PatientID"], []).append(r)
    neg_ok_pats = {r["PatientID"] for r in neg_ok}

    # ---------------- Amostragem ----------------
    rng = random.Random(SEED)
    sampled_pats = sorted(rng.sample(sorted(pos_ok_by_pat), N_PATIENTS_POS))
    sampled_pos_rows = [r for p in sampled_pats for r in pos_ok_by_pat[p]]

    # ---------------- Blacklist (todos os candidatos) ----------------
    blacklist = sorted(pos_pat | neg_clean_pat)

    # ---------------- Cópia física ----------------
    copied_bytes = 0
    copied_files = 0
    for label, src_rows in (("positive", sampled_pos_rows), ("negative", neg_ok)):
        dst_class = os.path.join(IMAGES_DIR, label)
        for r in src_rows:
            src = os.path.join(ROOT, r["PngPath"])
            # preserva hierarquia sob images/: <PatientID>/Study_.../image-*.png
            rel = r["PngPath"]  # ex.: images/id_x/Study_y/Series_z/image-w.png
            dst = os.path.join(dst_class, os.path.relpath(rel, "images"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            r["_rel_path"] = os.path.relpath(dst, OUT)
            r["_src_path"] = rel
            copied_bytes += os.path.getsize(dst)
            copied_files += 1

    # ---------------- Manifests ----------------
    manifest_cols = ["image_id", "PatientID", "label", "rel_path", "src_path"] + [
        c for c in rows[0].keys() if c not in ("_rel_path", "_src_path")
    ]
    seq = {"positive": 0, "negative": 0}
    manifest_path = os.path.join(MANIFEST_DIR, "fase1_test_manifest.csv")
    with open(manifest_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=manifest_cols, extrasaction="ignore")
        w.writeheader()
        for label, src_rows in (("positive", sampled_pos_rows), ("negative", neg_ok)):
            for r in src_rows:
                seq[label] += 1
                row = {c: r.get(c, "") for c in manifest_cols}
                row["image_id"] = f"{label[:3].upper()}-{seq[label]:04d}"
                row["label"] = "1" if label == "positive" else "0"
                row["rel_path"] = r["_rel_path"]
                row["src_path"] = r["_src_path"]
                w.writerow(row)

    with open(os.path.join(MANIFEST_DIR, "excluded_patient_ids.txt"), "w") as fh:
        fh.write("\n".join(blacklist) + "\n")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "pIL_version": PIL_VERSION,
        "source_root": ROOT,
        "dataset_total_rows": len(rows),
        "dataset_unique_patients": len({r["PatientID"] for r in rows}),
        "population": {
            "pneumonia_1_rows": len(pos_rows),
            "pneumonia_1_patients": len(pos_pat),
            "pneumonia_0_clean_rows": len(neg_rows),
            "pneumonia_0_clean_patients": len(neg_clean_pat),
            "pneumonia_neg1_rows": sum(1 for r in rows if r["Pneumonia"].strip() == "-1.0"),
        },
        "png_validity": {
            "positive_rows_valid_png": len(pos_ok),
            "positive_patients_with_png": len(pos_ok_by_pat),
            "positive_rows_missing_png": len(pos_missing),
            "negative_rows_valid_png": len(neg_ok),
            "negative_patients_with_png": len(neg_ok_pats),
            "negative_rows_missing_png": len(neg_missing),
        },
        "sample": {
            "positive_patients_sampled": len(sampled_pats),
            "positive_images": len(sampled_pos_rows),
            "negative_patients": len(neg_ok_pats),
            "negative_images": len(neg_ok),
            "total_images": len(sampled_pos_rows) + len(neg_ok),
            "ratio_pos_neg": round(len(sampled_pos_rows) / len(neg_ok), 3),
        },
        "blacklist_patients": len(blacklist),
        "copied_files": copied_files,
        "copied_bytes": copied_bytes,
        "missing_png_positive": [r["PngPath"] for r in pos_missing],
        "missing_png_negative": [r["PngPath"] for r in neg_missing],
    }
    with open(os.path.join(MANIFEST_DIR, "dataset_audit_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---------------- Gate de validação ----------------
    errors = []
    n_pos_files = sum(1 for _ in _walk(os.path.join(IMAGES_DIR, "positive")))
    n_neg_files = sum(1 for _ in _walk(os.path.join(IMAGES_DIR, "negative")))
    if n_pos_files != len(sampled_pos_rows):
        errors.append(f"positive files {n_pos_files} != manifest {len(sampled_pos_rows)}")
    if n_neg_files != len(neg_ok):
        errors.append(f"negative files {n_neg_files} != manifest {len(neg_ok)}")
    with open(manifest_path, newline="") as fh:
        mrows = list(csv.DictReader(fh))
    m_pos = {r["PatientID"] for r in mrows if r["label"] == "1"}
    m_neg = {r["PatientID"] for r in mrows if r["label"] == "0"}
    if m_pos & m_neg:
        errors.append(f"leak: {len(m_pos & m_neg)} patients in both classes")
    if not set(m_pos | m_neg) <= set(blacklist):
        errors.append("manifest patients not fully blacklisted")
    if len(sampled_pats) != N_PATIENTS_POS:
        errors.append("wrong positive patient count")

    print(json.dumps(summary["sample"], indent=2))
    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"VALIDATION OK — {len(mrows)} imagens, {len(m_pos)+len(m_neg)} pacientes, "
          f"blacklist {len(blacklist)} IDs, {copied_bytes/1e6:.1f} MB copiados.")
    return 0


def _walk(d):
    for root, _dirs, files in os.walk(d):
        for f in files:
            yield os.path.join(root, f)


if __name__ == "__main__":
    sys.exit(main())