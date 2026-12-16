#!/usr/bin/env python3
"""
scripts/confirm_checkpoint_f1.py — Fase 2, Estágio 3b
Confirmação por F1: gera, no HOST (llama-cli, flags da Fase 1), uma subamostra
de validação (até 250 positivos + 250 negativos, seed 3407, 1 rodada por
imagem) com o GGUF candidato e pontua com o parser v2 da Fase 1.

Regra de abstenção idêntica à Fase 1: JSON inválido/sem predição → ABSTENÇÃO
penalizada (FN para positivos, FP para negativos).

Antes de gastar ~13,5 h na Jetson, isto verifica: aderência às tags
<answer>, ausência de regressão de formato e sanidade de sensibilidade/
especificidade do checkpoint ranqueado pela validation loss.

Uso:
  venv_train/bin/python scripts/confirm_checkpoint_f1.py \
      --gguf results/fase2_sft/gguf/medgemma-fase2-Q4_K_M.gguf \
      --label q4_k_m_epoch3
"""

import argparse
import csv
import json
import os
import pty
import random
import select
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("/home/thcaballicare/benchmarks/medgemma_fase2_base")
BRAX = Path("/home/thcaballicare/Documents/physionet.org/files/brax/1.1.0")
FASE1_SCRIPTS = "/home/thcaballicare/ajuste-supervisionado-do-medgemma-1-5-para-classificacao-de-pneumonia-em-radiografias-de-torax/benchmark/scripts"
sys.path.insert(0, FASE1_SCRIPTS)
from run_fase1_benchmark import PROMPT_TEMPLATE, parse_structured_output  # noqa: E402


def run_llama_cli(bin_path: str, model: str, mmproj: str, image: str, timeout: float):
    cmd = [bin_path, "-m", model, "--mmproj", mmproj, "--image", image,
           "--temp", "0.0", "-c", "4096", "-n", "2048", "-ngl", "99",
           "--single-turn", "--perf", "--no-display-prompt", "-p", PROMPT_TEMPLATE]
    t0 = time.perf_counter()
    pid, master = pty.fork()
    if pid == 0:
        os.execvp(cmd[0], cmd)
    buf = b""
    while True:
        left = timeout - (time.perf_counter() - t0)
        if left <= 0:
            os.kill(pid, 15)
            break
        r, _, _ = select.select([master], [], [], min(left, 5.0))
        if r:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
        else:
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                break
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    os.close(master)
    return buf.decode("utf-8", "replace"), time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj", default="/home/thcaballicare/models/mmproj-medgemma-1.5-4b-F16.gguf")
    ap.add_argument("--llama-bin", default="/home/thcaballicare/llama.cpp/build/bin/llama-cli")
    ap.add_argument("--label", required=True)
    ap.add_argument("--manifest", default=str(BASE / "manifests/fase2_val_manifest.csv"))
    ap.add_argument("--limit-pos", type=int, default=250)
    ap.add_argument("--limit-neg", type=int, default=250)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = Path(args.out) if args.out else BASE / "results/fase2_confirm" / args.label
    out.mkdir(parents=True, exist_ok=True)

    pos, neg = [], []
    with open(args.manifest, newline="") as fh:
        for row in csv.DictReader(fh):
            (pos if row["verdict"] == "presente" else neg).append(row)
    rng = random.Random(args.seed)
    sample = (rng.sample(pos, min(len(pos), args.limit_pos))
              + rng.sample(neg, min(len(neg), args.limit_neg)))
    rng.shuffle(sample)
    print(f"[confirm] {len(sample)} imagens (pos={sum(1 for r in sample if r['verdict']=='presente')}, "
          f"neg={sum(1 for r in sample if r['verdict']=='ausente')}) — 1 rodada cada")

    tp = fn = fp = tn = 0
    tags = valid = 0
    latencies = []
    with open(out / "confirm_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["PatientID", "PngPath", "expected", "pred", "abstention",
                    "valid_json", "answer_tag", "latency_s"])
        for i, row in enumerate(sample, 1):
            png = str(BRAX / row["PngPath"])
            raw, lat = run_llama_cli(args.llama_bin, args.gguf, args.mmproj, png, args.timeout)
            latencies.append(lat)
            # auditoria: saída bruta por imagem (pty: inclui o log de load)
            rawdir = out / "raw"
            rawdir.mkdir(parents=True, exist_ok=True)
            (rawdir / f"{i:04d}_{row['PatientID']}.txt").write_text(raw)
            res = parse_structured_output(raw)
            exp = 1 if row["verdict"] == "presente" else 0
            pred = res["pred_label"]
            abst = pred is None
            if res["valid_json"]:
                valid += 1
            if res["answer_tag_present"]:
                tags += 1
            if abst:
                if exp == 1:
                    fn += 1          # abstenção penalizada: FN
                else:
                    fp += 1          # abstenção penalizada: FP
            elif pred == 1 and exp == 1:
                tp += 1
            elif pred == 0 and exp == 0:
                tn += 1
            elif pred == 1 and exp == 0:
                fp += 1
            else:
                fn += 1
            w.writerow([row["PatientID"], row["PngPath"], exp,
                        pred if pred is not None else "", int(abst),
                        int(res["valid_json"]), int(res["answer_tag_present"]),
                        round(lat, 2)])
            if i % 25 == 0:
                print(f"  {i}/{len(sample)} concluídas")

    n = len(sample)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / n if n else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    summary = {
        "label": args.label,
        "gguf": args.gguf,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy_pct": round(100 * acc, 2),
        "sensitivity_pct": round(100 * sens, 2),
        "specificity_pct": round(100 * spec, 2),
        "f1_positive_pct": round(100 * f1, 2),
        "valid_json_pct": round(100 * valid / n, 2) if n else 0.0,
        "answer_tag_pct": round(100 * tags / n, 2) if n else 0.0,
        "latency_median_s": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else None,
        "rounds": 1,
        "note": "confirmação de triagem (1 rodada); avaliação oficial = 3 rodadas na Jetson",
    }
    # abstenções reais: contadas diretamente
    abst_n = 0
    with open(out / "confirm_predictions.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["abstention"] == "1":
                abst_n += 1
    summary["abstentions"] = abst_n
    with open(out / "confirm_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"[confirm] {args.label}: acc {summary['accuracy_pct']}% · "
          f"sens {summary['sensitivity_pct']}% · spec {summary['specificity_pct']}% · "
          f"F1 {summary['f1_positive_pct']}% · abstenções {abst_n}/{n} · "
          f"tags {summary['answer_tag_pct']}%")
    print(f"[confirm] artefatos em {out}")


if __name__ == "__main__":
    main()
