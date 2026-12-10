#!/usr/bin/env bash
set -u
B=/home/thcaballicare/benchmarks/medgemma_fase1_base
S=/home/thcaballicare/llama.cpp/build/bin/llama-cli
M=/home/thcaballicare/models/medgemma
sudo python3 "$B/scripts/run_fase1_benchmark.py" \
  --bench-dir "$B" --result-subdir jetson_ud_q4_k_xl \
  --model-label "Unsloth UD-Q4_K_XL" --backend llama_cpp --platform jetson \
  --llama-bin "$S" --model "$M/medgemma-1.5-4b-it-UD-Q4_K_XL.gguf" --mmproj "$M/mmproj-medgemma-1.5-4b-F16.gguf"
sudo chown -R thcaballicare:thcaballicare "$B/results"
