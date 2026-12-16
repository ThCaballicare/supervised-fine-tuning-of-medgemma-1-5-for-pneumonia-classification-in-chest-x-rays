# Estágio 0 — Checagens de ambiente (host `thx570`) — 2026-12-12

Verificações de leitura única antes da construção dos artefatos da Fase 2.

| Item | Resultado |
|---|---|
| GPU | RTX 4090 24 GB — **20.857 MiB em uso** no momento da checagem: `strata` (runtime do agente, 18.808 MiB) + browser/compositor (~2 GB). **Liberar antes do Estágio 3** (treino pede ~12–16 GB livres). |
| Disco | `/home` 932 GB total · **351 GB livres** ✅ (necessário ~30–40 GB) |
| Python do sistema | 3.14.10 (perfil do usuário) — sem wheels garantidas para torch/unsloth → **venv via `uv` com Python 3.12** (padrão do `docs/environment.md`) |
| Ferramentas | `uv` ✅ (`~/.local/bin/uv`), `nix` ✅ |
| Pesos-base (HF) | `~/models/medgemma-1.5-4b-it/` **completo** (8,1 GB): `config.json`, 2 shards safetensors + index, `preprocessor_config.json`, `processor_config.json`, `chat_template.jinja`, tokenizer ✅ |
| Artefatos Fase 1 | `~/models/`: `medgemma-1.5-4b-F16.gguf` (7,77 GB), `medgemma-1.5-4b-Q4_K_M.gguf` (2,49 GB), `mmproj-medgemma-1.5-4b-F16.gguf` (851 MB) · `~/models/unsloth-gguf/`: `medgemma-1.5-4b-it-UD-Q4_K_XL.gguf` (2,54 GB) + `mmproj-F16.gguf` (851 MB) — **proveniência UD confirmada: build pronto da Unsloth** |
| llama.cpp | `~/llama.cpp` (build b12842): `convert_hf_to_gguf.py` ✅, `llama-cli` ✅, `llama-quantize` ✅, `llama-imatrix` ✅ |
| Receita Q4_K_M (Fase 1) | Confirmada no histórico: `convert_hf_to_gguf.py --outtype f16` → `llama-quantize F16.gguf out.gguf Q4_K_M` (PTQ padrão, **sem imatrix**) — paridade exata planejada para a Fase 2 |
| Tipos do `llama-quantize` | **Sem família XL** (lista: Q1_0…Q8_0, IQxx, MXFP4_MOE, COPY) → UD-equivalente via `--tensor-type-file` (mapa derivado do GGUF da Fase 1) |
| `llama-gguf` (binário) | Asserta em modo leitura neste build (`mode must be r or w`) → parser GGUF v3 em Python puro em `derive_ud_recipe.py` |
| Runner da Fase 1 | `run_fase1_benchmark.py` importa apenas stdlib → `PROMPT_TEMPLATE`, `POS_TERMS`, `NEG_TERMS` e `parse_structured_output` reutilizáveis por importação ✅ |
| Flags de inferência (Fase 1) | Confirmadas no código: `-m … --mmproj … --image … --temp 0.0 -c 4096 -n 2048 -ngl 99 --single-turn --perf --no-display-prompt -p PROMPT` (captura via `pty.fork()`) |

**Conclusão:** ambiente apto; únicos pré-requisitos pendentes = GPU livre (Estágio 3) e venv 3.12 com a pilha de treino (seção 4.0 do `README_fase2.md`).