#!/usr/bin/env bash
# watch_progress_fase2.sh [subdir] — progresso em tempo real do lote Fase 2 (Jetson -> host)
# Uso (no HOST):  bash ~/benchmarks/medgemma_fase2_base/scripts/watch_progress_fase2.sh
#                 bash ~/benchmarks/medgemma_fase2_base/scripts/watch_progress_fase2.sh jetson_ud_q4_k_xl
SUB="${1:-jetson_q4_k_m}"
B=/home/thcaballicare/benchmarks/medgemma_fase2_base/results
ssh -i ~/.ssh/id_ed25519_audit -o IdentitiesOnly=yes \
  thcaballicare@192.168.1.50 \
  "tail -n 2 -F $B/$SUB/consolidated_predictions.jsonl" \
| python3 -u -c '
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        c = json.loads(line)
    except Exception:
        continue
    hw = c.get("hw_telemetry", {})
    print("%s  GT=%s  votes=%s  -> %-9s  %ss  dec=%s tok/s  prefill=%s  TJ=%sC  Pwr=%sW  Mem=%sGB" % (
        c["image_id"], c["label"], c["votes"], str(c["final_pred"]),
        c["mean_wall_time_s"], c["mean_decode_tps"], c["mean_prefill_tps"],
        hw.get("temp_tj_max_c"), hw.get("power_mean_w"), hw.get("memory_peak_gb")))
'
