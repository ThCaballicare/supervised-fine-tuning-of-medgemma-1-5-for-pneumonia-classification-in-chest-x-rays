#!/usr/bin/env python3
"""
scripts/merge_adapter.py — Fase 2, Estágio 4a
Fusão (merge) do adaptador QLoRA nos pesos-base em 16 bits e gravação do
diretório HF fundido (entrada do conversor GGUF).

Predefinição em CPU (128 GB de RAM) para não depender da GPU livre.

Uso:
  venv_train/bin/python scripts/merge_adapter.py \
      --adapter results/fase2_sft/run_v1/adapter_final \
      --base /home/thcaballicare/models/medgemma-1.5-4b-it \
      --out results/fase2_sft/merged_hf
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="/home/thcaballicare/models/medgemma-1.5-4b-it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration
    from peft import PeftModel

    base = Gemma3ForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.bfloat16,
        device_map=args.device if args.device == "cuda" else None,
    )
    proc = AutoProcessor.from_pretrained(args.base)

    merged = PeftModel.from_pretrained(base, args.adapter)
    merged = merged.merge_and_unload()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    proc.save_pretrained(out)

    files = sorted(p.name for p in out.iterdir())
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    summary = {"files": files, "total_bytes": total,
               "base": args.base, "adapter": args.adapter}
    with open(out / "merge_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[merge] fundido em {out} · {total/1e9:.2f} GB · {len(files)} arquivos")


if __name__ == "__main__":
    main()
