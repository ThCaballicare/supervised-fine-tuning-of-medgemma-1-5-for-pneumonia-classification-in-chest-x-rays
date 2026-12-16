#!/usr/bin/env python3
"""
scripts/train_fase2_sft.py — Fase 2, Estágio 3
SFT (QLoRA) do MedGemma 1.5 4B no host (RTX 4090), com os hiperparâmetros
travados no plano da Fase 2:

  QLoRA r=32, alpha=64, NF4 (4-bit), 7 módulos de texto
  (q/k/v/o_proj + gate/up/down_proj), MedSigLIP congelado, bf16,
  lr 2e-4 cosine, warmup_ratio 0.03, batch efetivo 16, 3 épocas,
  max_seq_len 4096, seed 3407, checkpoints por época,
  loss mascarada (train_on_responses_only: só o turno assistant).

Motores:
  --engine auto   (padrão) tenta Unsloth; em qualquer falha, cai para PEFT
                  com um banner explícito (mesmos hiperparâmetros).
  --engine peft   caminho verificado (transformers + peft + bitsandbytes).
  --engine unsloth exige o wrapper (falha dura se indisponível).
  --smoke N     modo fumaça: N passos + o MESMO caminho final (save + summary),
                sem eval/checkpoints — teste de cauda em minutos, não em horas.

Compatibilidade (run real 2026-12-12/13, transformers 5.18 + Pillow 13):
  - warmup_ratio foi removido no 5.x → warmup_steps derivado do MESMO ratio
    (0.03 × ~3.654 passos ≈ 110), igual nos dois motores;
  - radiografias de até ~240 MP no BRAX → Pillow MAX_IMAGE_PIXELS desativado
    (open_image_rgb), pois o limite padrão dispara DecompressionBombError;
  - remove_unused_columns=False: o colator lê o exemplo cru (images/messages);
    com o padrão True o 5.x poda as colunas fora da assinatura do forward
    (KeyError 'images' no worker do DataLoader);
  - colator leva pixel_values (sem ele o Gemma3 não injeta os 256 tokens de
    imagem); token_type_ids fica FORA: a cópia compilada do Unsloth quebra na
    helper de blocos de imagem → caminho causal padrão
    (create_masks_for_generate);
  - NixOS: /sbin/ldconfig inexistente → o driver do Triton crashava na init
    (FileNotFoundError no RoPE) → TRITON_LIBCUDA_PATH=/run/opengl-driver/lib;
  - Run 5 (cauda pós-treino): TrainOutput.log_history sumiu no 5.x →
    trainer.state.log_history (defensivo via getattr); --smoke N passa a
    testar a cauda inteira (save + summary) em minutos.

Avaliação por época = validation loss no split de validação (distribuição
natural). A confirmação por F1 (Estágio 3b) roda depois, em
confirm_checkpoint_f1.py.

Uso (GPU livre):
  venv_train/bin/python scripts/train_fase2_sft.py \
      --train-jsonl manifests/fase2_examples_train.jsonl \
      --val-jsonl   manifests/fase2_examples_val.jsonl \
      --model /home/thcaballicare/models/medgemma-1.5-4b-it \
      --out results/fase2_sft/run_v1
"""

import argparse
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

# NixOS: /sbin/ldconfig não existe → o driver do Triton crashava na init
# (FileNotFoundError). TRITON_LIBCUDA_PATH é o knob que faz libcuda_dirs()
# pular o ldconfig e usar direto o libcuda.so.1 do driver NVIDIA.
if os.path.isdir("/run/opengl-driver/lib"):
    os.environ.setdefault("TRITON_LIBCUDA_PATH", "/run/opengl-driver/lib")

try:
    import unsloth  # noqa: F401 — deve ser importado antes de trl/transformers/peft
except ImportError:      # máquina sem unsloth: caminho PEFT segue válido
    unsloth = None

BASE = Path("/home/thcaballicare/benchmarks/medgemma_fase2_base")

MAX_LEN = 4096
MICRO_BATCH = 2
EFF_BATCH = 16
LR = 2e-4
WARMUP = 0.03
EPOCHS = 3
SEED = 3407
RANK = 32
ALPHA = 64

TARGET_RE = re.compile(
    r"layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))$"
)


def load_jsonl(path: Path):
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def to_content(msgs):
    """Normaliza mensagens para o template multimodal (transformers 5.x exige
    contagem de itens de imagem == imagens fornecidas): o turno user recebe um
    item {"type": "image"} antes do texto."""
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


def open_image_rgb(path):
    """Abre PNG como RGB. O BRAX traz radiografias de até ~240 MP; o limite
    padrão do Pillow (~179 MP) dispara DecompressionBombError — desativado,
    são imagens legítimas, não bomb DOS."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return Image.open(path).convert("RGB")


def make_collator(processor, stats, allowed):
    """Colator com masking (só o turno assistant) que TAMBÉM leva os tensors
    multimodiais (pixel_values etc.) aceitos pelo forward do modelo — sem eles
    o Gemma3 não injeta os 256 tokens de imagem. Todo PNG é redimensionado
    pelo processor para 896×896 (image_seq_length = 256), então o orçamento
    de tokens é limitado independentemente da resolução original.
    Overflow > MAX_LEN: amostra pulada e contada (nunca truncada porca, pois
    fatiar os ids desalinharia os tokens de imagem)."""
    import torch

    def collate(batch):
        ids_l, mask_l, lab_l, extras, oversize = [], [], [], [], []
        for ex in batch:
            pil = open_image_rgb(ex["images"][0])
            msgs = to_content(ex["messages"])
            full_txt = processor.apply_chat_template(
                msgs, tokenize=False,
                add_generation_prompt=False, images=[pil])
            prompt_txt = processor.apply_chat_template(
                msgs[:1], tokenize=False,
                add_generation_prompt=True, images=[pil])
            enc_full = processor(text=[full_txt], images=[pil], return_tensors="pt")
            enc_prompt = processor(text=[prompt_txt], images=[pil], return_tensors="pt")
            n_prompt = min(enc_prompt["input_ids"].shape[1],
                           enc_full["input_ids"].shape[1])
            if not torch.equal(enc_full["input_ids"][0, :n_prompt],
                               enc_prompt["input_ids"][0]):
                stats["prefix_mismatch"] += 1
            ids = enc_full["input_ids"][0]
            mask = enc_full["attention_mask"][0]
            labels = ids.clone()
            labels[:n_prompt] = -100
            # token_type_ids fica FORA de propósito: ele marca os blocos de
            # imagem (valores {0,1}) e roteia create_masks_for_vision_model;
            # a cópia compilada do Unsloth quebra nessa helper (IndexError sob
            # torch.compile, sem fallback). Sem ele o modelo usa o caminho
            # causal padrão (create_masks_for_generate) — a diferença recai só
            # sobre o padrão de atenção dos 256 tokens de imagem (causal em
            # vez de bidirecional-no-bloco). Declarado no README.
            extra = {k: v[0] for k, v in enc_full.items()
                     if k in allowed
                     and k not in ("input_ids", "attention_mask", "labels",
                                   "token_type_ids")}
            if ids.shape[0] > MAX_LEN:
                stats["oversize_skipped"] += 1
                oversize.append((ids, mask, labels, extra))
                continue
            ids_l.append(ids); mask_l.append(mask); lab_l.append(labels)
            extras.append(extra)

        if not ids_l:                       # overflow extremo (nunca visto nos dados):
            ids, mask, labels, extra = oversize[0]     # mantém a cauda (resposta)
            ids, mask, labels = ids[-MAX_LEN:], mask[-MAX_LEN:], labels[-MAX_LEN:]
            ids_l.append(ids); mask_l.append(mask); lab_l.append(labels)
            extras.append(extra)
            stats["oversize_tail_kept"] += 1

        L = max(t.numel() for t in ids_l)
        pad = processor.tokenizer.pad_token_id
        out_ids = torch.full((len(ids_l), L), pad, dtype=torch.long)
        out_mask = torch.zeros((len(ids_l), L), dtype=torch.long)
        out_lab = torch.full((len(ids_l), L), -100, dtype=torch.long)
        for i, (t, m, l) in enumerate(zip(ids_l, mask_l, lab_l)):
            out_ids[i, :t.numel()] = t
            out_mask[i, :t.numel()] = m
            out_lab[i, :l.numel()] = l
        out = {"input_ids": out_ids, "attention_mask": out_mask, "labels": out_lab}
        keys = sorted({k for e in extras for k in e})
        for k in keys:
            ts = [e[k] for e in extras if k in e]
            same = all(t.shape == ts[0].shape for t in ts[1:])
            out[k] = torch.stack(ts, 0) if same else torch.cat(ts, 0)
        return out

    return collate


# ---------------------------------------------------------------- PEFT path
def run_peft(args) -> dict:
    import torch
    from transformers import (AutoProcessor, Gemma3ForConditionalGeneration,
                              BitsAndBytesConfig, Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    processor = AutoProcessor.from_pretrained(args.model)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model, quantization_config=bnb, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # encoder visual + projetor congelados
    frozen = 0
    for name, mod in model.named_modules():
        if "vision_tower" in name or "multi_modal" in name:
            mod.requires_grad_(False)
            frozen += 1

    targets = [n for n, _ in model.named_modules()
               if "vision_tower" not in n and "multi_modal" not in n and TARGET_RE.search(n)]
    n_layers = getattr(model.config.text_config, "num_hidden_layers", None) \
        or model.config.num_hidden_layers
    assert len(targets) == n_layers * 7, \
        f"alvos LoRA esperados {n_layers * 7}, obtidos {len(targets)}"

    lora = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.05,
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # ---------------- colator com masking (só o turno assistant) -------------
    import inspect
    # assinatura da CLASSE base (o forward do wrapper PEFT pode ser *args/**kwargs)
    allowed = set(inspect.signature(Gemma3ForConditionalGeneration.forward).parameters)
    stats = {"prefix_mismatch": 0, "oversize_skipped": 0, "oversize_tail_kept": 0}
    collate = make_collator(processor, stats, allowed)

    class RowSet(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]

    train_ds = RowSet(load_jsonl(Path(args.train_jsonl)))
    val_ds = RowSet(load_jsonl(Path(args.val_jsonl)))

    # transformers 5.x: warmup_ratio foi removido → derivar o MESMO 3% em passos
    steps_per_epoch = math.ceil(len(train_ds) / EFF_BATCH)
    warmup_steps = max(1, round(WARMUP * steps_per_epoch * EPOCHS))

    out_dir = str(args.out) + ("_smoke" if args.smoke else "")
    ta = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=EPOCHS,
        max_steps=(args.smoke if args.smoke else -1),
        per_device_train_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=EFF_BATCH // MICRO_BATCH,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy=("no" if args.smoke else "epoch"),
        save_strategy=("no" if args.smoke else "epoch"),
        logging_steps=25,
        seed=SEED,
        data_seed=SEED,
        save_total_limit=None,          # arquivar, nunca apagar
        report_to=[],
        # o colator consome o exemplo cru (images/messages) — sem isto o 5.x
        # poda as colunas fora da assinatura do forward (KeyError no worker)
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate, args=ta)

    t0 = time.time()
    res = trainer.train()
    wall = time.time() - t0

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter_final")
    processor.save_pretrained(out / "adapter_final")

    summary = {
        "engine": "peft",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "hyperparams": {"rank": RANK, "alpha": ALPHA, "nf4": True, "lr": LR,
                        "scheduler": "cosine", "warmup_ratio": WARMUP,
                        "warmup_steps": warmup_steps,
                        "eff_batch": EFF_BATCH, "epochs": EPOCHS,
                        "max_seq_len": MAX_LEN, "seed": SEED},
        "lora_target_modules": len(targets),
        "frozen_modules": frozen,
        "train_rows": len(train_ds), "val_rows": len(val_ds),
        "collator_stats": stats,
        "wall_seconds": round(wall, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "smoke_steps": args.smoke,
        "train_metrics": dict(getattr(res, "metrics", {}) or {}),
        # transformers 5.x: TrainOutput.log_history sumiu → estado do Trainer
        "log_history": list(getattr(trainer.state, "log_history", []) or []),
        "versions": {"torch": torch.__version__},
    }
    with open(out / "training_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"[peft] treino concluído em {wall/3600:.2f} h · pico VRAM "
          f"{summary['peak_vram_gb']} GB · adapter em {out/'adapter_final'}")
    return summary


# ------------------------------------------------------------ Unsloth path
def run_unsloth(args) -> dict:
    import torch
    from unsloth import FastVisionModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from trl import SFTTrainer, SFTConfig
    from datasets import load_dataset

    model, processor = FastVisionModel.from_pretrained(
        args.model, load_in_4bit=True, dtype=torch.bfloat16)
    FastVisionModel.for_training(model)
    processor = get_chat_template(processor, chat_template="gemma3")

    def add_image(ex):
        ex["messages"] = to_content(ex["messages"])
        ex["image"] = open_image_rgb(ex["images"][0])
        return ex

    ds = load_dataset("json", data_files=args.train_jsonl, split="train").map(add_image)
    dv = load_dataset("json", data_files=args.val_jsonl, split="train").map(add_image)

    # transformers 5.x: warmup_ratio foi removido → derivar o MESMO 3% em passos
    steps_per_epoch = math.ceil(len(ds) / EFF_BATCH)
    warmup_steps = max(1, round(WARMUP * steps_per_epoch * EPOCHS))

    cfg = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=EFF_BATCH // MICRO_BATCH,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        max_seq_length=MAX_LEN,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        logging_steps=25,
        seed=SEED,
        dataset_num_proc=4,
        report_to=[],
        remove_unused_columns=False,   # colator consome o exemplo cru
    )
    trainer = SFTTrainer(model=model, train_dataset=ds, eval_dataset=dv,
                         processing_class=processor, args=cfg)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )
    res = trainer.train()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out / "adapter_final")
    processor.save_pretrained(out / "adapter_final")
    return {"engine": "unsloth", "log_history": res.log_history,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-jsonl", default=str(BASE / "manifests/fase2_examples_train.jsonl"))
    ap.add_argument("--val-jsonl", default=str(BASE / "manifests/fase2_examples_val.jsonl"))
    ap.add_argument("--model", default="/home/thcaballicare/models/medgemma-1.5-4b-it")
    ap.add_argument("--out", default=str(BASE / "results/fase2_sft/run_v1"))
    ap.add_argument("--engine", choices=["auto", "peft", "unsloth"], default="auto")
    ap.add_argument("--smoke", type=int, default=0, metavar="PASSOS",
                    help="modo fumaça: treina só N passos, sem eval/checkpoints, "
                         "e percorre o MESMO caminho final (save + summary) — "
                         "captura drift de API em minutos em vez de horas")
    args = ap.parse_args()

    if args.engine in ("auto", "unsloth"):
        try:
            import unsloth  # noqa: F401
            summary = run_unsloth(args)
            print("[unsloth] caminho concluído.")
            return
        except Exception as exc:  # fallback explícito
            if args.engine == "unsloth":
                raise
            print(f"[auto] Unsloth indisponível/falhou ({exc!r}) — caindo para PEFT "
                  f"com os mesmos hiperparâmetros.")
    run_peft(args)


if __name__ == "__main__":
    main()
