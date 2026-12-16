#!/usr/bin/env python3
"""Smoke test (CPU) do Estágio 3 — valida imports e a premissa de masking
(prompt-only é prefixo exato do encode completo) antes do treino na GPU."""
import os
import json
import sys
from pathlib import Path

BASE = Path(os.path.expanduser("~/benchmarks/medgemma_fase2_base"))
MODEL = os.path.expanduser("~/models/medgemma-1.5-4b-it")

ok = True


def check(name, fn):
    global ok
    try:
        info = fn()
        print(f"OK   {name}: {info}")
    except Exception as exc:
        ok = False
        print(f"FAIL {name}: {exc!r}")


def imports():
    import torch, transformers, peft, bitsandbytes, accelerate, trl
    from transformers import (AutoProcessor, Gemma3ForConditionalGeneration,
                              BitsAndBytesConfig, Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    return (f"torch {torch.__version__} · transformers {transformers.__version__} · "
            f"peft {peft.__version__} · bnb {bitsandbytes.__version__}")


def unsloth_imports():
    import unsloth
    from unsloth import FastVisionModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from trl import SFTTrainer, SFTConfig
    return f"unsloth {unsloth.__version__} — FastVisionModel/SFT ok"


def config_layers():
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    arch = cfg.get("architectures")
    tc = cfg.get("text_config", {})
    n = tc.get("num_hidden_layers") or cfg.get("num_hidden_layers")
    return f"architectures={arch} · text_config.num_hidden_layers={n}"


def _to_content(msgs):
    """Normaliza mensagens para o template multimodal: turno user recebe um
    item de imagem antes do texto (transformers 5.x exige contagem de itens
    de imagem == imagens fornecidas)."""
    out = []
    for m in msgs:
        c = m["content"]
        if isinstance(c, str):
            if m["role"] == "user":
                c = [{"type": "image"}, {"type": "text", "text": c}]
            else:
                c = [{"type": "text", "text": c}]
        out.append({"role": m["role"], "content": c})
    return out


def processor_and_masking():
    from transformers import AutoProcessor
    from PIL import Image
    proc = AutoProcessor.from_pretrained(MODEL)
    ex = json.loads(open(BASE / "manifests/fase2_examples_train.jsonl").readline())
    pil = Image.open(ex["images"][0]).convert("RGB")
    msgs = _to_content(ex["messages"])
    full_txt = proc.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=False, images=[pil])
    prompt_txt = proc.apply_chat_template(msgs[:1], tokenize=False,
                                           add_generation_prompt=True, images=[pil])
    enc_full = proc(text=[full_txt], images=[pil], return_tensors="pt")
    enc_prompt = proc(text=[prompt_txt], images=[pil], return_tensors="pt")
    n_full = enc_full["input_ids"].shape[1]
    n_prompt = enc_prompt["input_ids"].shape[1]
    import torch
    same = torch.equal(enc_full["input_ids"][0, :n_prompt], enc_prompt["input_ids"][0])
    pad = proc.tokenizer.pad_token_id
    labels = enc_full["input_ids"][0].clone()
    labels[:n_prompt] = -100
    n_resp = int((labels != -100).sum())
    return (f"full={n_full} tok · prompt={n_prompt} tok · prefixo idêntico={same} · "
            f"resposta mascarada={n_resp} tok · pad_token_id={pad}")


check("imports principais", imports)
check("imports unsloth/trl", unsloth_imports)
check("config.json (Gemma3, camadas)", config_layers)
check("processor + premissa de masking", processor_and_masking)

print("== SMOKE TEST:", "APROVADO" if ok else "COM FALHAS", "==")
sys.exit(0 if ok else 1)
