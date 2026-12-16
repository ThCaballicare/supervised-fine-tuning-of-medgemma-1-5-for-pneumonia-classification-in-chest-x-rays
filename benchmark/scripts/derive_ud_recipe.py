#!/usr/bin/env python3
"""
scripts/derive_ud_recipe.py — Fase 2, Estágio 4 (apoio)
Extrai, do GGUF UD-Q4_K_XL da Fase 1, o mapa tensor→tipo e emite uma receita
`--tensor-type-file` para o `llama-quantize` (paridade de receita por construção:
os tensores promovidos ficam nos mesmos tipos do build original da Unsloth).

Parser GGUF v3 em Python puro (zero dependências). O mapa id→nome de tipos é
lido em tempo real de `llama-quantize --help` (auto-adaptável ao build).

Uso:
  python3 scripts/derive_ud_recipe.py \
      /home/thcaballicare/models/unsloth-gguf/medgemma-1.5-4b-it-UD-Q4_K_XL.gguf \
      manifests/ud_tensor_recipe_phase1.txt
"""

import re
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

LLAMA_QUANTIZE = "/home/thcaballicare/llama.cpp/build/bin/llama-quantize"

# Parser de override do build b12842 (sondado em 2026-12-13): aceita
# F32/BF16/Q2_K…Q8_0/IQxx SEM sufixo; REJEITA os sufixos _S/_M/_L
# (Q4_K_S, Q3_K_L, …), IQ3_M, MXFP4_MOE, COPY e ids numéricos — apesar de o
# --help listá-los. Remap para as aliases aceitas mais próximas:
#   Q4_K_S → Q4_K (≡ Q4_K_M: coincide com a base posicional → sai da receita,
#            coberta pelo quantizador base; resultado idêntico ao override)
#   Q3_K_L → Q3_K (≡ Q3_K_M: um degrau abaixo do original — declarado)
#   IQ3_XXS → Q3_K: o build gateia os IQ por imatrix ("this quantization
#             requires an imatrix!" — verificado em run real); a Fase 1 foi
#             PTQ sem imatrix, então a classe 3-bit mais próxima sem imatrix
#             (Q3_K ≡ Q3_K_M) preserva a intenção e a paridade de receita.
REMAP = {"Q4_K_S": "Q4_K", "Q3_K_L": "Q3_K", "IQ3_XXS": "Q3_K"}
BASE_TYPES = {"Q4_K", "Q4_K_M"}   # cobertas pela base Q4_K_M posicional


def type_id_map() -> dict:
    """Lê `llama-quantize --help` e constrói {id: nome} (ex.: 7 -> Q8_0)."""
    out = subprocess.run([LLAMA_QUANTIZE, "--help"], capture_output=True, text=True).stdout
    m = {}
    for line in out.splitlines():
        hit = re.match(r"\s*(\d+)\s+or\s+([A-Z0-9_]+)", line)
        if hit:
            m.setdefault(int(hit.group(1)), hit.group(2))
    return m


def read_string(f, ) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def skip_value(f, t: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.read(sizes[t])
    elif t == 8:                       # string
        read_string(f)
    elif t == 9:                       # array
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            skip_value(f, et)
    else:
        raise ValueError(f"tipo de KV desconhecido: {t}")


def tensor_types(path: Path) -> list:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("magic GGUF ausente")
        version = struct.unpack("<I", f.read(4))[0]
        if version not in (2, 3):
            raise ValueError(f"versão GGUF não suportada: {version}")
        tensor_count = struct.unpack("<Q", f.read(8))[0]
        kv_count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(kv_count):
            read_string(f)                                   # chave
            t = struct.unpack("<I", f.read(4))[0]            # tipo
            skip_value(f, t)                                 # valor
        out = []
        for _ in range(tensor_count):
            name = read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            for _ in range(n_dims):
                struct.unpack("<Q", f.read(8))               # dims
            t = struct.unpack("<I", f.read(4))[0]
            struct.unpack("<Q", f.read(8))                   # offset
            out.append((name, t))
    return out


def main() -> None:
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    id2name = type_id_map()
    tensors = tensor_types(src)

    lines, dist, remapped = [], Counter(), Counter()
    for name, tid in tensors:
        tname = id2name.get(tid, f"TYPE_{tid}")
        dist[tname] += 1
        if tname in REMAP:
            remapped[tname] += 1
            tname = REMAP[tname]
        if tname not in BASE_TYPES:
            lines.append(f"{name}={tname}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ud-recipe] {src.name}: {len(tensors)} tensores")
    for tname, n in dist.most_common():
        print(f"    {tname}: {n}")
    for orig, n in remapped.most_common():
        print(f"[ud-recipe] remap: {orig} → {REMAP[orig]} × {n}")
    print(f"[ud-recipe] promovidos (fora da base k-quant): {len(lines)} → {dst}")


if __name__ == "__main__":
    main()
