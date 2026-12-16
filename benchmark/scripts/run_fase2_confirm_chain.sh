#!/usr/bin/env bash
# Fase 2 — Estágio 3b (confirmação por F1 do checkpoint ranqueado).
# Sonda 2+2 → gate de sanidade → corrida cheia 250+250 (1 rodada, host).
# Pensado para systemd-run --user --scope: sobrevive ao stop do strata
# (KillMode=control-group mataria filhos diretos da sessão).
set -euo pipefail
cd /home/thcaballicare/benchmarks/medgemma_fase2_base
PY=venv_train/bin/python
GGUF=results/fase2_sft/gguf/medgemma-fase2-Q4_K_M.gguf
LOGDIR=results/fase2_confirm
mkdir -p "$LOGDIR"

# Liberar VRAM: strata ~19–20 GB; a run (Q4_K_M + mmproj + KV 4096) pede ~4–5 GB.
# Grace period para a última mensagem da sessão chegar antes do freeze.
echo "[chain] $(date -Is) — aguardando 60 s e parando o strata (liberar VRAM)"
sleep 60
systemctl --user stop strata || true
sleep 5
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader | tee "$LOGDIR/chain_vram.txt"

echo "[chain] $(date -Is) — sonda 2+2 (valida o GGUF fundido no llama-cli)"
"$PY" scripts/confirm_checkpoint_f1.py --gguf "$GGUF" --label probe_q4_k_m_v2 \
  --limit-pos 2 --limit-neg 2 --out "$LOGDIR/probe_q4_k_m_v2" \
  2>&1 | tee "$LOGDIR/probe_q4_k_m_v2.log"

tag=$(grep -o '"answer_tag_pct": [0-9.]*' "$LOGDIR/probe_q4_k_m_v2/confirm_summary.json" | awk '{print $2}')
if awk -v t="${tag:-0}" 'BEGIN{exit !(t>=50)}'; then
  echo "[chain] probe OK (answer_tag ${tag}% >= 50%) — iniciando corrida cheia 250+250"
else
  echo "[chain] PROBE FALHOU (answer_tag ${tag:-?}% < 50%) — abortando antes da corrida cheia"
  exit 1
fi

echo "[chain] $(date -Is) — corrida cheia (host, 250 pos + 250 neg, 1 rodada)"
"$PY" scripts/confirm_checkpoint_f1.py --gguf "$GGUF" --label q4_k_m_epoch3 \
  2>&1 | tee "$LOGDIR/confirm_q4_k_m_epoch3.log"
echo "[chain] $(date -Is) — concluída"
