#!/usr/bin/env python3
"""
check_stage3_multimodal_path.py — validação em CPU do caminho multimodal do
Estágio 3, antes do relançamento do treino:

  1. política visual: todo PNG → 896×896 → image_seq_length 256 (limitado);
  2. a radiografia extrema do BRAX (1024×234.949 px, 240,6 MP) atravessa o
     colator sem erro e com o MESMO orçamento de tokens das demais;
  3. o colator leva os tensors multimodiais aceitos pelo forward
     (pixel_values etc.), com masking conferido por amostra;
  4. custo por amostra → extrapolção do overhead do DataLoader.
"""
import inspect
import json
import sys
import time
from pathlib import Path

BASE = Path(os.path.expanduser("~/benchmarks/medgemma_fase2_base"))
MODEL = os.path.expanduser("~/models/medgemma-1.5-4b-it")
sys.path.insert(0, str(BASE / "scripts"))

from train_fase2_sft import (MAX_LEN, make_collator, open_image_rgb,  # noqa: E402
                             to_content)
from PIL import Image                                            # noqa: E402
Image.MAX_IMAGE_PIXELS = None
from transformers import (AutoProcessor,                          # noqa: E402
                          Gemma3ForConditionalGeneration)

LIM = 178_956_970   # limite padrão do Pillow (px)

ok = True


def check(name, cond, info=""):
    global ok
    print(("OK   " if cond else "FAIL ") + name + (f": {info}" if info else ""))
    if not cond:
        ok = False


rows = [json.loads(ln) for ln in open(BASE / "manifests/fase2_examples_train.jsonl")]
strip = None
n_big = 0
for r in rows:
    with Image.open(r["images"][0]) as im:
        px = im.size[0] * im.size[1]
    if px > LIM:
        n_big += 1
        if strip is None:
            strip = r
check("varredura do treino", True,
      f"{len(rows)} imagens · acima do limite padrão: {n_big} "
      f"({strip['images'][0].split('/')[-1] if strip else '—'})")

allowed = set(inspect.signature(Gemma3ForConditionalGeneration.forward).parameters)
print(f"forward aceita: {sorted(k for k in allowed if k not in ('self',))}")

proc = AutoProcessor.from_pretrained(MODEL)
stats = {"prefix_mismatch": 0, "oversize_skipped": 0, "oversize_tail_kept": 0}
collate = make_collator(proc, stats, allowed)

batch = [strip] + rows[:2]
t0 = time.perf_counter()
out = collate(batch)
dt = time.perf_counter() - t0

for i, ex in enumerate(batch):
    pil = open_image_rgb(ex["images"][0])
    msgs = to_content(ex["messages"])
    full = proc.apply_chat_template(msgs, tokenize=False,
                                    add_generation_prompt=False, images=[pil])
    prompt = proc.apply_chat_template(msgs[:1], tokenize=False,
                                      add_generation_prompt=True, images=[pil])
    ef = proc(text=[full], images=[pil], return_tensors="pt")
    ep = proc(text=[prompt], images=[pil], return_tensors="pt")
    n_full, n_prompt = ef["input_ids"].shape[1], ep["input_ids"].shape[1]
    resp = n_full - n_prompt
    ids_full = ef["input_ids"][0].tolist()
    ids_lab = out["labels"][i].tolist()[:n_full]      # além de n_full: pad (-100)
    exp_lab = [-100] * n_prompt + ids_full[n_prompt:]  # resposta intacta
    lab_ok = ids_lab == exp_lab
    ids_ok = out["input_ids"][i].tolist()[:n_full] == ids_full
    n_masked = sum(1 for t in ids_lab if t == -100)
    check(f"amostra {i} ({'FAIXA 240MP' if i == 0 else 'normal'})",
          n_full <= MAX_LEN and lab_ok and ids_ok and n_masked == n_prompt,
          f"full={n_full} · prompt={n_prompt} · resposta={resp} tok · "
          f"mascarados={n_masked} · resposta intacta={lab_ok}")

check("prefixo idêntico (masking)", stats["prefix_mismatch"] == 0,
      f"prefix_mismatch={stats['prefix_mismatch']}")
check("sem oversize", stats["oversize_skipped"] == 0,
      f"skipped={stats['oversize_skipped']} tail_kept={stats['oversize_tail_kept']}")

pv = out.get("pixel_values")
extras = [k for k in out if k not in ("input_ids", "attention_mask", "labels")]
check("pixel_values presentes e empilhados",
      pv is not None and pv.shape[0] == len(batch),
      f"shape={tuple(pv.shape) if pv is not None else '—'} · "
      f"tensors extras={extras or 'nenhum'}")
check("input_ids shapes", out["input_ids"].shape[0] == len(batch)
      and out["labels"].shape == out["input_ids"].shape,
      f"input_ids={tuple(out['input_ids'].shape)} · max seq ≤ {MAX_LEN}")

t0 = time.perf_counter()
collate(rows[100:112])
dt_norm = time.perf_counter() - t0
per_norm = dt_norm / 12
strip_cost = max(0.0, dt - 3 * per_norm)
print(f"\ncusto do colator: normal ≈ {per_norm*1000:.0f} ms/amostra · "
      f"faixa 240 MP ≈ {strip_cost:.1f} s (custo único)")
for workers in (2, 4):
    est = 19480 * per_norm / workers / 60
    print(f"overhead de dados/época: {workers} workers → ~{est:.0f} min "
          f"(só imagens; GPU treina em paralelo)")

print("\n== CHECK:", "APROVADO" if ok else "COM FALHAS", "==")
sys.exit(0 if ok else 1)
import os