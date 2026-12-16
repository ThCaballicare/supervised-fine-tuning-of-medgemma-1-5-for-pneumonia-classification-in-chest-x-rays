#!/usr/bin/env bash
# ============================================================================
# scripts/export_fase2_gguf.sh — Fase 2, Estágio 4b
# Exportação GGUF do modelo fundido pós-SFT, com paridade de receita da Fase 1:
#   1) convert_hf_to_gguf.py (f16) — mesmo conversor da Fase 1 (LLM + mmproj);
#   2) Q4_K_M  — MESMO comando `llama-quantize` da Fase 1 (PTQ padrão, sem
#      imatrix):  llama-quantize F16.gguf out.gguf Q4_K_M
#   3) UD-equivalente — `--tensor-type-file` com o mapa de tensores promovidos
#      da UD-Q4_K_XL da Fase 1 (receita por construção; ver derive_ud_recipe.py)
#   4) sha256 de tudo (+ conferência do mmproj vs. o da Fase 1)
#
# Uso:
#   bash scripts/export_fase2_gguf.sh [MERGED_DIR] [OUT_DIR]
#   (defaults: results/fase2_sft/merged_hf → results/fase2_sft/gguf)
# ============================================================================
set -euo pipefail

BASE=/home/thcaballicare/benchmarks/medgemma_fase2_base
LLAMA=/home/thcaballicare/llama.cpp
UD_REF=/home/thcaballicare/models/unsloth-gguf/medgemma-1.5-4b-it-UD-Q4_K_XL.gguf
MMPROJ_F1=/home/thcaballicare/models/mmproj-medgemma-1.5-4b-F16.gguf

MERGED="${1:-$BASE/results/fase2_sft/merged_hf}"
OUT="${2:-$BASE/results/fase2_sft/gguf}"
RECIPE="$BASE/manifests/ud_tensor_recipe_phase1.txt"
# o conversor precisa de torch/gguf → python da venv (o sistema não tem torch)
PY="${PY:-$BASE/venv_train/bin/python}"

mkdir -p "$OUT"

echo "== 1/4 conversão HF → GGUF f16 (LLM + mmproj) =="
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$MERGED" \
  --outfile "$OUT/medgemma-fase2-F16.gguf" --outtype f16
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$MERGED" \
  --outfile "$OUT/mmproj-medgemma-fase2-F16.gguf" --outtype f16 --mmproj

echo "== 2/4 Q4_K_M (mesmo comando da Fase 1) =="
"$LLAMA/build/bin/llama-quantize" "$OUT/medgemma-fase2-F16.gguf" \
  "$OUT/medgemma-fase2-Q4_K_M.gguf" Q4_K_M

echo "== 3/4 UD-equivalente (mapa de tensores da UD da Fase 1) =="
"$PY" "$BASE/scripts/derive_ud_recipe.py" "$UD_REF" "$RECIPE"
"$LLAMA/build/bin/llama-quantize" --tensor-type-file "$RECIPE" \
  "$OUT/medgemma-fase2-F16.gguf" "$OUT/medgemma-fase2-UD-equiv-Q4_K_XL.gguf" Q4_K_M

echo "== 4/4 hashes =="
sha256sum "$OUT"/*.gguf | tee "$OUT/SHA256SUMS_fase2.txt"
sha256sum "$MMPROJ_F1" "$OUT/mmproj-medgemma-fase2-F16.gguf" \
  | tee -a "$OUT/SHA256SUMS_fase2.txt"

echo "== concluído: $OUT =="
ls -lh "$OUT"
