#!/usr/bin/env bash
# Fase 2 — Par de variantes na Jetson (25 W MAXN_SUPER + jetson_clocks).
# Espelho do harness da Fase 1 (rerun_jetson_pair.sh), com o MESMO runner
# byte-a-byte (sha256 ff3da1c1… — paridade host↔Jetson verificada em
# 2026-12-13) e a mesma tree de teste (manifest + 241 imagens da Fase 1).
#
# Disparo (no terminal da Jetson, dentro de tmux):
#   tmux new -s fase2_jetson
#   bash ~/benchmarks/medgemma_fase2_base/scripts/run_fase2_jetson_pair.sh
#
# Saídas: ~/benchmarks/medgemma_fase2_base/results/jetson_q4_k_m/ e
#         ~/benchmarks/medgemma_fase2_base/results/jetson_ud_q4_k_xl/
# (os nomes de leaf repetem os da Fase 1 porque --result-subdir tem choices
#  fixas no runner; as FASES se separam pela árvore, e os --model-label
#  carries o rótulo da Fase 2.)
set -u
B2=/home/thcaballicare/benchmarks/medgemma_fase2_base
B1=/home/thcaballicare/benchmarks/medgemma_fase1_base
RUN="$B1/scripts/run_fase1_benchmark.py"
S=/home/thcaballicare/llama.cpp/build/bin/llama-cli
M=/home/thcaballicare/models/medgemma

echo "== regime energético (25 W MAXN_SUPER + jetson_clocks) =="
MODE_TXT=$(nvpmodel -q 2>/dev/null | head -2)   # leitura sem root (registro)
echo "$MODE_TXT"
if echo "$MODE_TXT" | grep -q "MAXN_SUPER"; then
  # Já ativo: com o golden image context criado, o nvpmodel -m pede reboot
  # MESMO pedindo o modo atual — só aplicar quando o modo for outro.
  echo "[power] MAXN_SUPER já ativo — nvpmodel -m ignorado (sem prompt de reboot)"
else
  sudo nvpmodel -m 2
fi
sudo jetson_clocks                            # idempotente: frequências estáticas
sudo jetson_clocks --show | head -6

echo "== hashes (gate pré-disparo) =="
(cd "$B2" && sha256sum -c SHA256SUMS_jetson.txt) || { echo "FALHA DE HASH — abortando"; exit 1; }

echo "== variante 1/2: Q4_K_M da Fase 2 (SFT) =="
sudo python3 "$RUN" \
  --bench-dir "$B2" --result-subdir jetson_q4_k_m \
  --model-label "llama.cpp Q4_K_M (Fase 2 SFT)" --backend llama_cpp --platform jetson \
  --llama-bin "$S" --model "$M/medgemma-fase2-Q4_K_M.gguf" \
  --mmproj "$M/mmproj-medgemma-1.5-4b-F16.gguf" \
  --repeats 3

echo "== variante 2/2: UD-equivalente da Fase 2 (SFT) =="
sudo python3 "$RUN" \
  --bench-dir "$B2" --result-subdir jetson_ud_q4_k_xl \
  --model-label "llama.cpp UD-equiv Q4_K_XL (Fase 2 SFT)" --backend llama_cpp --platform jetson \
  --llama-bin "$S" --model "$M/medgemma-fase2-UD-equiv-Q4_K_XL.gguf" \
  --mmproj "$M/mmproj-medgemma-1.5-4b-F16.gguf" \
  --repeats 3

sudo chown -R thcaballicare:thcaballicare "$B2/results"
echo "== par da Fase 2 concluída — retomar no host para o Estágio 6 =="
