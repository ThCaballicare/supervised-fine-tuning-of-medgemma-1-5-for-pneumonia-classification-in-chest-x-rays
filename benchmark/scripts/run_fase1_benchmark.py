#!/usr/bin/env python3
"""
scripts/run_fase1_benchmark.py
Benchmark Fase 1 (Modelos Base Zero-Shot) — Host (RTX 4090) e Edge (Jetson Orin Nano 8GB @ MAXN_SUPER + jetson_clocks).

Características:
- Apenas consulta e registra (read-only) o estado ativo de nvpmodel e jetson_clocks.
- 3 execuções independentes por imagem com --temp 0.0 e -n 2048.
- Saída estruturada <think>...</think> + JSON em <answer>...</answer> (captura do último bloco).
- Parser de timing resiliente (deriva prefill/decode tps via tokens/ms) + tempo de encoding do mmproj.
- Persistência de stderr_tail e trava fail-fast em caso de falha do motor.
- Emite relatórios finais em JSON, CSV (pareado por imagem + resumo) e Markdown (.md).
"""

import argparse
import csv
import json
import math
import re
import os
import pty
import select
import signal
import subprocess
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# ================= PROMPT ESTRUTURADO (SEÇÃO 3.3.3.3) =================
PROMPT_TEMPLATE = (
    "Analise esta radiografia de tórax e avalie a presença de pneumonia.\n"
    "Primeiro, descreva objetivamente seus achados radiográficos dentro das tags "
    "<think> e </think>.\n"
    "Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags "
    "<answer> e </answer>, seguindo exatamente este formato:\n"
    '{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", '
    '"achado_principal": "resumo curto"}'
)
# ======================================================================

POS_TERMS = {
    "pneumonia", "consolidacao", "consolidação", "infiltrado", "opacidade",
    "opacidades", "broncograma", "foco", "focos", "alveolar", "intersticial",
    "velamento", "condensacao", "condensação"
}
NEG_TERMS = {
    "normal", "normais", "limpos", "transparentes", "sem infiltrado",
    "sem consolidacao", "sem consolidação", "sem opacidade", "sem opacidades",
    "ausencia de pneumonia", "ausência de pneumonia", "preservada", "preservados"
}


class HardwareMonitor:
    """Coleta telemetria contínua via tegrastats (Jetson) ou nvidia-smi (Host)."""

    def __init__(self, log_path: Path, platform_mode: str, interval_ms: int = 200):
        self.log_path = log_path
        self.platform_mode = platform_mode
        self.interval_ms = interval_ms
        self.proc = None
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.platform_mode == "jetson":
            cmd = ["tegrastats", "--interval", str(self.interval_ms)]
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
            )
            self._thread = threading.Thread(target=self._read_jetson, daemon=True)
            self._thread.start()
        else:
            self._thread = threading.Thread(target=self._poll_host_gpu, daemon=True)
            self._thread.start()

    def _read_jetson(self):
        with self.log_path.open("a", encoding="utf-8") as f:
            for line in self.proc.stdout:
                if self._stop.is_set():
                    break
                ts = time.time()
                f.write(f"{ts:.3f} {line}")
                parsed = self._parse_tegrastats(line)
                parsed["ts"] = ts
                self.samples.append(parsed)

    def _poll_host_gpu(self):
        with self.log_path.open("a", encoding="utf-8") as f:
            while not self._stop.is_set():
                ts = time.time()
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu,clocks.gr",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    ).strip()
                    parts = [p.strip() for p in out.split(",")]
                    sample = {
                        "ts": ts,
                        "ram_used_mb": float(parts[0]),
                        "ram_total_mb": float(parts[1]),
                        "temp_gpu_c": float(parts[2]),
                        "temp_tj_c": float(parts[2]),
                        "power_w": float(parts[3]),
                        "gpu_util_pct": float(parts[4]),
                        "gpu_freq_mhz": float(parts[5]),
                    }
                    self.samples.append(sample)
                    f.write(f"{ts:.3f} {out}\n")
                except Exception:
                    pass
                time.sleep(self.interval_ms / 1000.0)

    @staticmethod
    def _parse_tegrastats(line: str) -> dict:
        data = {}
        ram_m = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
        if ram_m:
            data["ram_used_mb"] = int(ram_m.group(1))
            data["ram_total_mb"] = int(ram_m.group(2))

        for sensor in ("CPU", "GPU", "SOC0", "SOC1", "SOC2", "TJ"):
            tm = re.search(rf"{sensor}@([\d.]+)C", line, flags=re.IGNORECASE)
            if tm:
                data[f"temp_{sensor.lower()}_c"] = float(tm.group(1))

        pwr_m = re.search(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW/(\d+)mW", line)
        if pwr_m:
            data["power_w"] = int(pwr_m.group(1)) / 1000.0
            data["power_avg_w"] = int(pwr_m.group(2)) / 1000.0

        gpu_m = re.search(r"GR3D_FREQ\s+(\d+)%(?:@\[?(\d+)\]?)?", line)
        if gpu_m:
            data["gpu_util_pct"] = int(gpu_m.group(1))
            if gpu_m.group(2):
                data["gpu_freq_mhz"] = int(gpu_m.group(2))

        emc_m = re.search(r"EMC_FREQ\s+(\d+)%(?:@\[?(\d+)\]?)?", line)
        if emc_m and emc_m.group(2):
            data["emc_freq_mhz"] = int(emc_m.group(2))

        return data

    def slice_stats(self, t_start: float, t_end: float) -> dict:
        sub = [s for s in self.samples if t_start <= s.get("ts", 0) <= t_end]
        if not sub:
            return {}
        rams = [s["ram_used_mb"] for s in sub if "ram_used_mb" in s]
        tjs = [s["temp_tj_c"] for s in sub if "temp_tj_c" in s]
        gpus = [s["temp_gpu_c"] for s in sub if "temp_gpu_c" in s]
        cpus = [s["temp_cpu_c"] for s in sub if "temp_cpu_c" in s]
        pwrs = [s["power_w"] for s in sub if "power_w" in s]
        gfreqs = [s["gpu_freq_mhz"] for s in sub if "gpu_freq_mhz" in s]
        gutils = [s["gpu_util_pct"] for s in sub if "gpu_util_pct" in s]

        dt_s = max(0.0, t_end - t_start)
        mean_pwr = (sum(pwrs) / len(pwrs)) if pwrs else None

        return {
            "memory_peak_gb": round(max(rams) / 1024.0, 3) if rams else None,
            "memory_mean_gb": round((sum(rams) / len(rams)) / 1024.0, 3) if rams else None,
            "temp_tj_max_c": max(tjs) if tjs else None,
            "temp_tj_mean_c": round(sum(tjs) / len(tjs), 2) if tjs else None,
            "temp_gpu_max_c": max(gpus) if gpus else None,
            "temp_cpu_max_c": max(cpus) if cpus else None,
            "power_mean_w": round(mean_pwr, 2) if mean_pwr is not None else None,
            "power_max_w": round(max(pwrs), 2) if pwrs else None,
            "energy_joules": round(mean_pwr * dt_s, 2) if mean_pwr is not None else None,
            "gpu_freq_mean_mhz": round(sum(gfreqs) / len(gfreqs), 1) if gfreqs else None,
            "gpu_freq_min_mhz": min(gfreqs) if gfreqs else None,
            "gpu_util_mean_pct": round(sum(gutils) / len(gutils), 1) if gutils else None,
        }

    def stop(self):
        self._stop.set()
        if self.proc:
            self.proc.send_signal(signal.SIGINT)
            self.proc.wait(timeout=3)


def capture_jetson_hw_state() -> dict:
    """Apenas lê e registra o estado atual do nvpmodel e jetson_clocks (sem modificar nada)."""
    state = {"nvpmodel": "unavailable", "jetson_clocks_show": []}
    try:
        out = subprocess.check_output(["nvpmodel", "-q"], text=True, stderr=subprocess.STDOUT).strip()
        state["nvpmodel"] = out
        print(f"[INFO] Estado nvpmodel capturado:\n{out}")
    except Exception as e:
        print(f"[AVISO] Não foi possível ler nvpmodel -q: {e}")

    try:
        jc_out = subprocess.check_output(
            ["jetson_clocks", "--show"], text=True, stderr=subprocess.STDOUT
        ).strip()
        state["jetson_clocks_show"] = jc_out.splitlines()
        print("[INFO] Estado jetson_clocks --show capturado com sucesso.")
    except Exception as e:
        print(f"[AVISO] Não foi possível ler jetson_clocks --show: {e}")

    return state


def parse_llama_perf(stderr_text: str, max_tokens: int) -> dict:
    """Extrai métricas de desempenho do llama.cpp derivando tokens/s diretamente de tokens / ms."""
    perf = {
        "load_time_ms": None,
        "mmproj_encode_ms": None,
        "prompt_eval_tokens": None,
        "prompt_eval_time_ms": None,
        "prefill_tps": None,
        "eval_tokens": None,
        "eval_time_ms": None,
        "decode_tps": None,
        "total_time_ms": None,
        "truncated": False,
    }
    m_load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", stderr_text)
    if m_load:
        perf["load_time_ms"] = float(m_load.group(1))

    m_mmproj = re.search(r"mtmd batch encoding done in\s*([\d.]+)\s*ms", stderr_text)
    if m_mmproj:
        perf["mmproj_encode_ms"] = float(m_mmproj.group(1))

    m_pe = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens",
        stderr_text,
    )
    if m_pe:
        pe_ms = float(m_pe.group(1))
        pe_tok = int(m_pe.group(2))
        perf["prompt_eval_time_ms"] = pe_ms
        perf["prompt_eval_tokens"] = pe_tok
        if pe_ms > 0:
            perf["prefill_tps"] = round(pe_tok / (pe_ms / 1000.0), 2)

    m_ev = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)",
        stderr_text,
    )
    if m_ev:
        ev_ms = float(m_ev.group(1))
        ev_tok = int(m_ev.group(2))
        perf["eval_time_ms"] = ev_ms
        perf["eval_tokens"] = ev_tok
        if ev_ms > 0:
            perf["decode_tps"] = round(ev_tok / (ev_ms / 1000.0), 2)

    m_tot = re.search(r"total time\s*=\s*([\d.]+)\s*ms", stderr_text)
    if m_tot:
        perf["total_time_ms"] = float(m_tot.group(1))

    if perf["eval_tokens"] is not None and perf["eval_tokens"] >= (max_tokens - 1):
        perf["truncated"] = True

    return perf


def parse_structured_output(raw_output: str) -> dict:
    think_ms = re.findall(r"<think>(.*?)</think>", raw_output, flags=re.DOTALL | re.IGNORECASE)
    # Gera do modelo = texto apos o ULTIMO </think> (o eco do prompt vem antes
    # e contem as tags soltas do template, que nao valem como resposta).
    gen = raw_output.rsplit("</think>", 1)[-1]
    ans_ms = re.findall(r"<answer>(.*?)</answer>", gen, flags=re.DOTALL | re.IGNORECASE)

    think_text = think_ms[-1].strip() if think_ms else ""
    ans_raw = ans_ms[-1].strip() if ans_ms else ""
    answer_tag_present = bool(ans_ms)
    if not ans_raw:
        # Fallback: modelo emite o JSON direto, sem <answer>
        m_fb = re.search(r"\{.*?\}", gen, flags=re.DOTALL)
        ans_raw = m_fb.group(0) if m_fb else ""

    pred_label = None
    conf = None
    achado = None
    valid_json = False

    if ans_raw:
        json_m = re.search(r"\{.*\}", ans_raw, flags=re.DOTALL)
        if json_m:
            try:
                obj = json.loads(json_m.group(0))
                pneu_val = str(obj.get("pneumonia", "")).strip().lower()
                if pneu_val in {"presente", "positivo", "sim", "1"}:
                    pred_label = 1
                    valid_json = True
                elif pneu_val in {"ausente", "negativo", "nao", "não", "0"}:
                    pred_label = 0
                    valid_json = True
                conf = str(obj.get("confianca", "")).strip().lower()
                achado = str(obj.get("achado_principal", "")).strip()
            except json.JSONDecodeError:
                valid_json = False

    aligned = None
    if valid_json and think_text:
        t_low = think_text.lower()
        has_pos = any(term in t_low for term in POS_TERMS)
        has_neg = any(term in t_low for term in NEG_TERMS)
        if pred_label == 1:
            aligned = bool(has_pos and not has_neg)
        elif pred_label == 0:
            aligned = bool(has_neg or not has_pos)

    return {
        "valid_json": valid_json,
        "answer_tag_present": answer_tag_present,
        "pred_label": pred_label,
        "confianca": conf,
        "achado_principal": achado,
        "think_text": think_text,
        "think_len_chars": len(think_text),
        "clinically_aligned": aligned,
    }


def jaccard_similarity(texts: list[str]) -> float:
    valid = [set(re.findall(r"\w+", t.lower())) for t in texts if t.strip()]
    if len(valid) < 2:
        return 0.0
    pairs = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            union = valid[i] | valid[j]
            pairs.append(len(valid[i] & valid[j]) / len(union) if union else 1.0)
    return round(sum(pairs) / len(pairs), 4)


class LlamaCppRunner:
    def __init__(self, bin_path: str, model_path: str, mmproj_path: str, max_tokens: int):
        self.bin_path = bin_path
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.max_tokens = max_tokens

    def infer(self, image_path: str) -> dict:
        cmd = [
            self.bin_path,
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "--image", image_path,
            "--temp", "0.0",
            "-c", "4096",
            "-n", str(self.max_tokens),
            "-ngl", "99",
            "--single-turn",
            "--perf",
            "--no-display-prompt",
            "-p", PROMPT_TEMPLATE,
        ]
        t0 = time.perf_counter()
        pid, master = pty.fork()
        if pid == 0:
            os.execvp(cmd[0], cmd)
        buf = ""
        prompt_seen = False
        first_tok_t = None
        while True:
            r, _w, _x = select.select([master], [], [], 600)
            if not r:
                break
            try:
                data = os.read(master, 4096)
            except OSError:
                break
            if not data:
                break
            chunk = data.decode("utf-8", errors="replace")
            chunk = chunk.replace("\r\n", "\n").replace("\r", "")
            chunk = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", chunk)
            if not prompt_seen:
                buf += chunk
                if PROMPT_TEMPLATE in buf:
                    prompt_seen = True
            else:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                buf += chunk
        _pid, status = os.waitpid(pid, 0)
        ret_code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)
        t1 = time.perf_counter()
        try:
            os.close(master)
        except OSError:
            pass

        raw_out = buf
        stderr_tail = buf[-3000:]

        if ret_code != 0 or not raw_out.strip():
            raise RuntimeError(
                f"Falha no motor llama-cli (exit={ret_code}) para {image_path}:\n{stderr_tail}"
            )

        perf = parse_llama_perf(buf, self.max_tokens)
        m_foot = re.search(
            r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]", buf
        )
        if m_foot:
            perf["prefill_tps"] = float(m_foot.group(1))
            perf["decode_tps"] = float(m_foot.group(2))
        parsed = parse_structured_output(raw_out)
        ttft_ms = round((first_tok_t - t0) * 1000.0, 2) if first_tok_t else None

        return {
            "return_code": ret_code,
            "wall_time_s": round(t1 - t0, 3),
            "ttft_ms": ttft_ms,
            "perf": perf,
            "parsed": parsed,
            "raw_output": raw_out,
            "stderr_tail": stderr_tail,
        }


class HfBf16Runner:
    """Runner PyTorch/Transformers em BF16 para o Host RTX 4090."""

    def __init__(self, model_dir: str, max_tokens: int):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.torch = torch
        self.max_tokens = max_tokens
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def infer(self, image_path: str) -> dict:
        from PIL import Image
        from transformers import TextIteratorStreamer

        img = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": PROMPT_TEMPLATE},
                ],
            }
        ]
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        t_prefill_end = time.perf_counter()

        streamer = TextIteratorStreamer(
            self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_tokens,
            do_sample=False,
            streamer=streamer,
        )

        thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()

        first_tok_t = None
        chunks = []
        for text_piece in streamer:
            if first_tok_t is None and text_piece:
                first_tok_t = time.perf_counter()
            chunks.append(text_piece)
        thread.join()
        t1 = time.perf_counter()

        raw_out = "".join(chunks)
        eval_tokens = len(self.processor.tokenizer.encode(raw_out, add_special_tokens=False))
        prefill_ms = (t_prefill_end - t0) * 1000.0
        decode_ms = max(1e-3, (t1 - (first_tok_t or t_prefill_end)) * 1000.0)

        perf = {
            "load_time_ms": self.load_time_ms,
            "mmproj_encode_ms": None,
            "prompt_eval_tokens": prompt_tokens,
            "prompt_eval_time_ms": round(prefill_ms, 2),
            "prefill_tps": round(prompt_tokens / (prefill_ms / 1000.0), 2),
            "eval_tokens": eval_tokens,
            "eval_time_ms": round(decode_ms, 2),
            "decode_tps": round(eval_tokens / (decode_ms / 1000.0), 2),
            "total_time_ms": round((t1 - t0) * 1000.0, 2),
            "truncated": eval_tokens >= (self.max_tokens - 1),
        }
        parsed = parse_structured_output(raw_out)
        ttft_ms = round((first_tok_t - t0) * 1000.0, 2) if first_tok_t else None

        return {
            "return_code": 0,
            "wall_time_s": round(t1 - t0, 3),
            "ttft_ms": ttft_ms,
            "perf": perf,
            "parsed": parsed,
            "raw_output": raw_out,
            "stderr_tail": "",
        }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2))


def compute_metrics(rows: list[dict]) -> dict:
    total = len(rows)
    tp = fn = tn = fp = abstentions = unanimous = aligned_ok = aligned_total = 0

    for r in rows:
        gt = r["label"]
        pred = r["final_pred"]
        if r["unanimous_3_of_3"]:
            unanimous += 1
        if r["alignment_rate"] is not None:
            aligned_total += 1
            if r["alignment_rate"] >= 0.66:
                aligned_ok += 1

        if pred is None:  # Abstenção penalizada como erro (Seção 3.1)
            abstentions += 1
            if gt == 1:
                fn += 1
            else:
                fp += 1
        elif pred == 1 and gt == 1:
            tp += 1
        elif pred == 0 and gt == 1:
            fn += 1
        elif pred == 0 and gt == 0:
            tn += 1
        elif pred == 1 and gt == 0:
            fp += 1

    acc = (tp + tn) / total if total else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec_pos = tp / (tp + fp) if (tp + fp) else 0.0
    f1_pos = (2 * prec_pos * sens / (prec_pos + sens)) if (prec_pos + sens) else 0.0
    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    f1_neg = (2 * prec_neg * spec / (prec_neg + spec)) if (prec_neg + spec) else 0.0
    macro_f1 = (f1_pos + f1_neg) / 2.0
    micro_f1 = acc

    sem_scores = [r["semantic_consistency"] for r in rows]
    latencies = sorted(r["mean_wall_time_s"] for r in rows)
    decodes = sorted(r["mean_decode_tps"] for r in rows if r["mean_decode_tps"] is not None)
    prefills = sorted(r["mean_prefill_tps"] for r in rows if r["mean_prefill_tps"] is not None)
    ttfts = sorted(r["mean_ttft_ms"] for r in rows if r["mean_ttft_ms"] is not None)
    mmprojs = sorted(r["mean_mmproj_ms"] for r in rows if r.get("mean_mmproj_ms") is not None)
    eval_toks = sorted(r["mean_eval_tokens"] for r in rows if r.get("mean_eval_tokens") is not None)
    prompt_toks = sorted(r["mean_prompt_tokens"] for r in rows if r.get("mean_prompt_tokens") is not None)

    def median(lst):
        return lst[len(lst) // 2] if lst else None

    total_runs = total * 3
    trunc_runs = sum(r.get("truncated_runs", 0) for r in rows)
    valid_json_runs = sum(r.get("valid_json_runs", 0) for r in rows)

    return {
        "n_images": total,
        "n_patients": len({r["PatientID"] for r in rows}),
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "abstentions": abstentions,
        "abstention_rate_pct": round((abstentions / total) * 100, 2) if total else 0.0,
        "valid_coverage_pct": round(((total - abstentions) / total) * 100, 2) if total else 0.0,
        "valid_json_runs_pct": round((valid_json_runs / total_runs) * 100, 2) if total_runs else 0.0,
        "truncated_runs_pct": round((trunc_runs / total_runs) * 100, 2) if total_runs else 0.0,
        "unanimous_3_of_3_pct": round((unanimous / total) * 100, 2) if total else 0.0,
        "accuracy_pct": round(acc * 100, 2),
        "accuracy_ci95": wilson_ci(tp + tn, total),
        "sensitivity_pct": round(sens * 100, 2),
        "sensitivity_ci95": wilson_ci(tp, tp + fn),
        "specificity_pct": round(spec * 100, 2),
        "specificity_ci95": wilson_ci(tn, tn + fp),
        "precision_pos_pct": round(prec_pos * 100, 2),
        "f1_positive_pct": round(f1_pos * 100, 2),
        "f1_negative_pct": round(f1_neg * 100, 2),
        "macro_f1_pct": round(macro_f1 * 100, 2),
        "micro_f1_pct": round(micro_f1 * 100, 2),
        "balanced_accuracy_pct": round(((sens + spec) / 2.0) * 100, 2),
        "mean_semantic_consistency": round(sum(sem_scores) / len(sem_scores), 4) if sem_scores else 0.0,
        "clinical_alignment_pct": round((aligned_ok / aligned_total) * 100, 2) if aligned_total else 0.0,
        "prompt_tokens_median": median(prompt_toks),
        "eval_tokens_median": median(eval_toks),
        "latency_mean_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "latency_median_s": median(latencies),
        "mmproj_encode_median_ms": median(mmprojs),
        "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
        "ttft_median_ms": median(ttfts),
        "decode_tps_mean": round(sum(decodes) / len(decodes), 2) if decodes else None,
        "decode_tps_median": median(decodes),
        "prefill_tps_mean": round(sum(prefills) / len(prefills), 2) if prefills else None,
        "prefill_tps_median": median(prefills),
    }


def export_csv_and_markdown_reports(
    out_dir: Path, final_report: dict, consolidated_rows: list[dict]
):
    """Exporta relatórios em CSV (pareado + resumo) e Markdown (.md)."""
    pred_csv = out_dir / "fase1_predictions.csv"
    pred_fields = [
        "image_id", "PatientID", "ViewPosition", "label",
        "vote_1", "vote_2", "vote_3", "final_pred", "outcome_code",
        "unanimous_3_of_3", "semantic_consistency", "alignment_rate",
        "truncated_runs", "valid_json_runs",
        "mean_prompt_tokens", "mean_eval_tokens",
        "mean_wall_time_s", "mean_mmproj_ms", "mean_ttft_ms",
        "mean_prefill_tps", "mean_decode_tps",
        "memory_peak_gb", "temp_tj_max_c", "temp_gpu_max_c", "temp_cpu_max_c",
        "power_mean_w", "power_max_w", "energy_joules", "gpu_freq_mean_mhz",
    ]
    with pred_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        for r in consolidated_rows:
            gt = r["label"]
            pred = r["final_pred"]
            if pred is None:
                outcome = "ABSTENCAO"
            elif pred == 1 and gt == 1:
                outcome = "TP"
            elif pred == 0 and gt == 0:
                outcome = "TN"
            elif pred == 1 and gt == 0:
                outcome = "FP"
            else:
                outcome = "FN"

            votes = r.get("votes", [None, None, None])
            hw = r.get("hw_telemetry", {})
            writer.writerow({
                "image_id": r["image_id"],
                "PatientID": r["PatientID"],
                "ViewPosition": r["ViewPosition"],
                "label": gt,
                "vote_1": votes[0] if len(votes) > 0 else None,
                "vote_2": votes[1] if len(votes) > 1 else None,
                "vote_3": votes[2] if len(votes) > 2 else None,
                "final_pred": pred if pred is not None else "ABSTENCAO",
                "outcome_code": outcome,
                "unanimous_3_of_3": r["unanimous_3_of_3"],
                "semantic_consistency": r["semantic_consistency"],
                "alignment_rate": r["alignment_rate"],
                "truncated_runs": r["truncated_runs"],
                "valid_json_runs": r["valid_json_runs"],
                "mean_prompt_tokens": r.get("mean_prompt_tokens"),
                "mean_eval_tokens": r.get("mean_eval_tokens"),
                "mean_wall_time_s": r["mean_wall_time_s"],
                "mean_mmproj_ms": r.get("mean_mmproj_ms"),
                "mean_ttft_ms": r["mean_ttft_ms"],
                "mean_prefill_tps": r["mean_prefill_tps"],
                "mean_decode_tps": r["mean_decode_tps"],
                "memory_peak_gb": hw.get("memory_peak_gb"),
                "temp_tj_max_c": hw.get("temp_tj_max_c"),
                "temp_gpu_max_c": hw.get("temp_gpu_max_c"),
                "temp_cpu_max_c": hw.get("temp_cpu_max_c"),
                "power_mean_w": hw.get("power_mean_w"),
                "power_max_w": hw.get("power_max_w"),
                "energy_joules": hw.get("energy_joules"),
                "gpu_freq_mean_mhz": hw.get("gpu_freq_mean_mhz"),
            })

    summary_csv = out_dir / "fase1_summary_metrics.csv"
    strata = [("OVERALL", final_report["overall_metrics"])] + [
        (f"VIEW_{v}", m) for v, m in final_report["metrics_by_view"].items()
    ]
    base_keys = [k for k in final_report["overall_metrics"].keys() if not k.endswith("_ci95")]
    summary_fields = (
        ["model_label", "platform", "power_regime", "stratum"]
        + base_keys
        + [
            "accuracy_ci95_low", "accuracy_ci95_high",
            "sensitivity_ci95_low", "sensitivity_ci95_high",
            "specificity_ci95_low", "specificity_ci95_high",
            "hw_memory_peak_gb", "hw_temp_tj_max_c", "hw_temp_gpu_max_c",
            "hw_power_mean_w", "hw_power_max_w", "hw_total_energy_joules",
            "hw_gpu_freq_mean_mhz", "total_duration_h",
        ]
    )
    ghw = final_report.get("global_hw_telemetry", {})
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for stratum_name, m in strata:
            row_dict = {
                "model_label": final_report["model_label"],
                "platform": final_report["platform"],
                "power_regime": final_report["power_regime"],
                "stratum": stratum_name,
                "accuracy_ci95_low": m["accuracy_ci95"][0],
                "accuracy_ci95_high": m["accuracy_ci95"][1],
                "sensitivity_ci95_low": m["sensitivity_ci95"][0],
                "sensitivity_ci95_high": m["sensitivity_ci95"][1],
                "specificity_ci95_low": m["specificity_ci95"][0],
                "specificity_ci95_high": m["specificity_ci95"][1],
                "hw_memory_peak_gb": ghw.get("memory_peak_gb"),
                "hw_temp_tj_max_c": ghw.get("temp_tj_max_c"),
                "hw_temp_gpu_max_c": ghw.get("temp_gpu_max_c"),
                "hw_power_mean_w": ghw.get("power_mean_w"),
                "hw_power_max_w": ghw.get("power_max_w"),
                "hw_total_energy_joules": ghw.get("energy_joules"),
                "hw_gpu_freq_mean_mhz": ghw.get("gpu_freq_mean_mhz"),
                "total_duration_h": final_report["total_duration_h"],
            }
            for k in base_keys:
                row_dict[k] = m.get(k)
            writer.writerow(row_dict)

    md_path = out_dir / "fase1_report.md"
    om = final_report["overall_metrics"]
    idle = final_report.get("idle_telemetry", {})
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    md_lines = [
        f"# Relatório Técnico de Benchmark — Fase 1 ({final_report['model_label']})",
        "",
        f"* **Data de consolidação:** {now_str}",
        f"* **Plataforma / Regime Energético:** `{final_report['platform']}` — **{final_report['power_regime']}**",
        f"* **Arquivo do Modelo:** `{final_report['model_path']}`",
        f"* **Projetor Visual (`mmproj`):** `{final_report['mmproj_path'] or 'N/A (HF BF16 integrado)'}`",
        f"* **Parâmetros de Decodificação:** `temp = {final_report['temperature']}`, `max_tokens = {final_report['max_tokens']}`, `repeats = {final_report['repeats']}` (votação majoritária $\\ge 2/3$)",
        f"* **Duração Total da Execução:** `{final_report['total_duration_h']} h` ({om['n_images']} imagens / {om['n_patients']} pacientes)",
        "",
        "---",
        "",
        "## 1. Desempenho Diagnóstico Clínico (Pneumonia — Penalização de Abstenções)",
        "",
        "| Métrica | Valor | IC 95% (Wilson) | Observação Metodológica |",
        "| :--- | :---: | :---: | :--- |",
        f"| **Micro F1-Score** | **{om['micro_f1_pct']}%** | [{om['accuracy_ci95'][0]}–{om['accuracy_ci95'][1]}] | Variável primária global |",
        f"| **Macro F1-Score** | **{om['macro_f1_pct']}%** | — | Média não ponderada (F1+ e F1−) |",
        f"| **F1-Score (Pneumonia +)** | **{om['f1_positive_pct']}%** | — | Classe positiva (n = {om['TP'] + om['FN']}) |",
        f"| **F1-Score (Pneumonia −)** | **{om['f1_negative_pct']}%** | — | Classe negativa (n = {om['TN'] + om['FP']}) |",
        f"| **Acurácia Global** | **{om['accuracy_pct']}%** | [{om['accuracy_ci95'][0]}–{om['accuracy_ci95'][1]}] | {om['TP'] + om['TN']}/{om['n_images']} acertos |",
        f"| **Acurácia Balanceada** | **{om['balanced_accuracy_pct']}%** | — | Média (Sensibilidade + Especificidade) |",
        f"| **Sensibilidade (Recall)** | **{om['sensitivity_pct']}%** | [{om['sensitivity_ci95'][0]}–{om['sensitivity_ci95'][1]}] | VP / (VP + FN) |",
        f"| **Especificidade** | **{om['specificity_pct']}%** | [{om['specificity_ci95'][0]}–{om['specificity_ci95'][1]}] | VN / (VN + FP) |",
        f"| **Precisão (PPV)** | **{om['precision_pos_pct']}%** | — | VP / (VP + FP) |",
        "",
        "### Matriz de Confusão Consolidada (com Abstenções Penalizadas)",
        "",
        "| Classe de Referência | Predito: Presente (+) | Predito: Ausente (−) | Abstenções (penalizadas) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Pneumonia Presente (1)** | **{om['TP']}** (VP) | **{om['FN']}** (FN total) | incluídas em FN |",
        f"| **Pneumonia Ausente (0)** | **{om['FP']}** (FP total) | **{om['TN']}** (VN) | incluídas em FP |",
        "",
        f"* **Total de Abstenções Consolidadas:** `{om['abstentions']}/{om['n_images']}` (**{om['abstention_rate_pct']}%**) | **Cobertura Válida:** **{om['valid_coverage_pct']}%**",
        "",
        "---",
        "",
        "## 2. Estabilidade Estocástica, Raciocínio (`<think>`) e Schema JSON (`<answer>`)",
        "",
        "| Indicador de Qualidade Estrutural | Resultado |",
        "| :--- | :---: |",
        f"| **Concordância Unânime (3/3 rodadas a T=0)** | **{om['unanimous_3_of_3_pct']}%** |",
        f"| **Consistência Semântica Inter-Rodadas (Jaccard)** | **{om['mean_semantic_consistency']}** |",
        f"| **Alinhamento Clínico (`<think>` ↔ `<answer>`)** | **{om['clinical_alignment_pct']}%** |",
        f"| **Taxa de JSON Válido (todas as rodadas)** | **{om['valid_json_runs_pct']}%** |",
        f"| **Taxa de Truncamento (`>= {final_report['max_tokens'] - 1}` tokens)** | **{om['truncated_runs_pct']}%** |",
        "",
        "---",
        "",
        "## 3. Desempenho Computacional do Motor de Inferência",
        "",
        "| Indicador de Inferência | Mediana | Média | Unidade |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tokens de Entrada (Prompt + Imagem)** | {om['prompt_tokens_median']} | — | tokens |",
        f"| **Tokens Gerados (Saída)** | {om['eval_tokens_median']} | — | tokens |",
        f"| **Codificação Visual (`mmproj`)** | {om['mmproj_encode_median_ms']} | — | ms |",
        f"| **TTFT (Time-to-First-Token)** | {om['ttft_median_ms']} | {om['ttft_mean_ms']} | ms |",
        f"| **Velocidade de Prefill** | {om['prefill_tps_median']} | {om['prefill_tps_mean']} | tokens/s |",
        f"| **Velocidade de Decode** | **{om['decode_tps_median']}** | **{om['decode_tps_mean']}** | tokens/s |",
        f"| **Latência Total por Exame** | **{om['latency_median_s']}** | **{om['latency_mean_s']}** | s |",
        "",
        "---",
        "",
        "## 4. Telemetria Física de Hardware (25 W `MAXN_SUPER` + `jetson_clocks`)",
        "",
        "| Parâmetro Físico | Baseline Idle (15s) | Durante Benchmark | Unidade |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Memória Unificada / VRAM (Pico)** | {idle.get('memory_peak_gb')} | **{ghw.get('memory_peak_gb')}** | GB |",
        f"| **Memória Unificada / VRAM (Média)** | {idle.get('memory_mean_gb')} | {ghw.get('memory_mean_gb')} | GB |",
        f"| **Temperatura Junção `TJ` (Máxima)** | {idle.get('temp_tj_max_c')} | **{ghw.get('temp_tj_max_c')}** | °C |",
        f"| **Temperatura Junção `TJ` (Média)** | {idle.get('temp_tj_mean_c')} | {ghw.get('temp_tj_mean_c')} | °C |",
        f"| **Temperatura `GPU` (Máxima)** | {idle.get('temp_gpu_max_c')} | {ghw.get('temp_gpu_max_c')} | °C |",
        f"| **Temperatura `CPU` (Máxima)** | {idle.get('temp_cpu_max_c')} | {ghw.get('temp_cpu_max_c')} | °C |",
        f"| **Potência `VDD_IN` (Média)** | {idle.get('power_mean_w')} | **{ghw.get('power_mean_w')}** | W |",
        f"| **Potência `VDD_IN` (Pico)** | {idle.get('power_max_w')} | **{ghw.get('power_max_w')}** | W |",
        f"| **Frequência GPU `GR3D` (Média / Mín)** | {idle.get('gpu_freq_mean_mhz')} | {ghw.get('gpu_freq_mean_mhz')} / {ghw.get('gpu_freq_min_mhz')} | MHz |",
        f"| **Energia Total Consumida no Lote** | — | **{ghw.get('energy_joules')}** | Joules |",
        "",
        "---",
        "",
        "## 5. Estratificação por Incidência Radiográfica (`ViewPosition`)",
        "",
        "| Incidência | Imagens | Acurácia (%) | Sensib. (%) | Especif. (%) | Micro F1 (%) | Macro F1 (%) | Abstenções (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for view_name, vm in final_report["metrics_by_view"].items():
        md_lines.append(
            f"| **{view_name}** | {vm['n_images']} | {vm['accuracy_pct']} | "
            f"{vm['sensitivity_pct']} | {vm['specificity_pct']} | "
            f"{vm['micro_f1_pct']} | {vm['macro_f1_pct']} | {vm['abstention_rate_pct']} |"
        )

    md_lines.append("")
    with md_path.open("w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-subdir",
        required=True,
        choices=["host_bf16", "host_q4_k_m", "jetson_q4_k_m", "jetson_ud_q4_k_xl"],
        help="Subpasta destino dentro de results/",
    )
    parser.add_argument(
        "--model-label",
        required=True,
        help="Rótulo técnico padronizado ('llama.cpp Q4_K_M' ou 'Unsloth UD-Q4_K_XL')",
    )
    parser.add_argument("--backend", required=True, choices=["llama_cpp", "hf_bf16"])
    parser.add_argument("--platform", required=True, choices=["jetson", "host"])
    parser.add_argument("--model", required=True, help="Caminho para .gguf ou diretório HF")
    parser.add_argument("--mmproj", default="", help="Caminho para mmproj-F16.gguf")
    parser.add_argument("--llama-bin", default="", help="Caminho para llama-mtmd-cli")
    parser.add_argument(
        "--bench-dir",
        default="~/benchmarks/medgemma_fase1_base",
        help="Diretório base da Fase 1",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    hw_profile_info = {}
    if args.platform == "jetson":
        hw_profile_info = capture_jetson_hw_state()

    bench_dir = Path(args.bench_dir).expanduser().resolve()
    manifest_path = bench_dir / "manifests" / "fase1_test_manifest.csv"
    out_dir = bench_dir / "results" / args.result_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_jsonl = out_dir / "raw_runs.jsonl"
    consolidated_jsonl = out_dir / "consolidated_predictions.jsonl"
    hw_log = out_dir / ("tegrastats.log" if args.platform == "jetson" else "nvidia_smi.log")

    with manifest_path.open("r", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))

    done_ids = set()
    consolidated_rows = []
    if consolidated_jsonl.is_file():
        with consolidated_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                done_ids.add(obj["image_id"])
                consolidated_rows.append(obj)

    if args.backend == "llama_cpp":
        runner = LlamaCppRunner(args.llama_bin, args.model, args.mmproj, args.max_tokens)
    else:
        runner = HfBf16Runner(args.model, args.max_tokens)

    monitor = HardwareMonitor(hw_log, platform_mode=args.platform, interval_ms=200)
    monitor.start()
    print("[INFO] Coletando 15s de baseline idle de hardware...")
    t_idle_0 = time.time()
    time.sleep(15)
    idle_stats = monitor.slice_stats(t_idle_0, time.time())

    t_exp_0 = time.time()
    try:
        for idx, row in enumerate(samples, start=1):
            img_id = row["image_id"]
            if img_id in done_ids:
                continue

            img_path = str(bench_dir / row["rel_path"])
            gt_label = int(float(row["label"]))
            view_pos = (
                row.get("ViewPosition")
                or row.get("vista")
                or row.get("view")
                or "n/d"
            ).strip()

            runs = []
            t_img_0 = time.time()
            for r_idx in range(1, args.repeats + 1):
                res = runner.infer(img_path)
                res["image_id"] = img_id
                res["run_idx"] = r_idx
                runs.append(res)
                with runs_jsonl.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(res, ensure_ascii=False) + "\n")
            t_img_1 = time.time()

            hw_stats = monitor.slice_stats(t_img_0, t_img_1)

            votes = [r["parsed"]["pred_label"] for r in runs if r["parsed"]["pred_label"] is not None]
            counts = Counter(votes)
            final_pred = None
            if counts:
                top_label, top_cnt = counts.most_common(1)[0]
                if top_cnt >= 2:
                    final_pred = top_label

            unanimous = len(votes) == args.repeats and len(set(votes)) == 1
            sem_cons = jaccard_similarity([r["parsed"]["think_text"] for r in runs])

            align_vals = [
                1.0 if r["parsed"]["clinically_aligned"] else 0.0
                for r in runs
                if r["parsed"]["clinically_aligned"] is not None
            ]
            align_rate = round(sum(align_vals) / len(align_vals), 3) if align_vals else None

            valid_ttfts = [r["ttft_ms"] for r in runs if r["ttft_ms"] is not None]
            valid_mmproj = [r["perf"]["mmproj_encode_ms"] for r in runs if r["perf"].get("mmproj_encode_ms") is not None]
            valid_dec = [r["perf"]["decode_tps"] for r in runs if r["perf"]["decode_tps"] is not None]
            valid_pre = [r["perf"]["prefill_tps"] for r in runs if r["perf"]["prefill_tps"] is not None]
            valid_etok = [r["perf"]["eval_tokens"] for r in runs if r["perf"]["eval_tokens"] is not None]
            valid_ptok = [r["perf"]["prompt_eval_tokens"] for r in runs if r["perf"]["prompt_eval_tokens"] is not None]

            summary_row = {
                "image_id": img_id,
                "PatientID": row["PatientID"],
                "ViewPosition": view_pos,
                "label": gt_label,
                "votes": [r["parsed"]["pred_label"] for r in runs],
                "final_pred": final_pred,
                "unanimous_3_of_3": unanimous,
                "semantic_consistency": sem_cons,
                "alignment_rate": align_rate,
                "truncated_runs": sum(1 for r in runs if r["perf"]["truncated"]),
                "valid_json_runs": sum(1 for r in runs if r["parsed"]["valid_json"]),
                "mean_prompt_tokens": round(sum(valid_ptok) / len(valid_ptok), 1) if valid_ptok else None,
                "mean_eval_tokens": round(sum(valid_etok) / len(valid_etok), 1) if valid_etok else None,
                "mean_wall_time_s": round(sum(r["wall_time_s"] for r in runs) / len(runs), 3),
                "mean_mmproj_ms": round(sum(valid_mmproj) / len(valid_mmproj), 2) if valid_mmproj else None,
                "mean_ttft_ms": round(sum(valid_ttfts) / len(valid_ttfts), 2) if valid_ttfts else None,
                "mean_decode_tps": round(sum(valid_dec) / len(valid_dec), 2) if valid_dec else None,
                "mean_prefill_tps": round(sum(valid_pre) / len(valid_pre), 2) if valid_pre else None,
                "hw_telemetry": hw_stats,
            }

            consolidated_rows.append(summary_row)
            with consolidated_jsonl.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(summary_row, ensure_ascii=False) + "\n")

            print(
                f"[{idx}/{len(samples)}] {img_id} | GT={gt_label} | Votes={summary_row['votes']} "
                f"-> Pred={final_pred} | {summary_row['mean_wall_time_s']}s | "
                f"Dec={summary_row['mean_decode_tps']} tok/s | "
                f"Pwr={hw_stats.get('power_mean_w')}W | "
                f"Mem={hw_stats.get('memory_peak_gb')}GB | TJ={hw_stats.get('temp_tj_max_c')}C"
            )
    finally:
        monitor.stop()

    t_exp_1 = time.time()

    by_view = defaultdict(list)
    for r in consolidated_rows:
        by_view[r["ViewPosition"]].append(r)

    final_report = {
        "result_subdir": args.result_subdir,
        "model_label": args.model_label,
        "backend": args.backend,
        "platform": args.platform,
        "power_regime": "25W MAXN_SUPER + jetson_clocks" if args.platform == "jetson" else "Host RTX 4090",
        "hw_profile_captured": hw_profile_info,
        "model_path": args.model,
        "mmproj_path": args.mmproj,
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "total_duration_h": round((t_exp_1 - t_exp_0) / 3600.0, 3),
        "idle_telemetry": idle_stats,
        "global_hw_telemetry": monitor.slice_stats(t_exp_0, t_exp_1),
        "overall_metrics": compute_metrics(consolidated_rows),
        "metrics_by_view": {v: compute_metrics(sub) for v, sub in sorted(by_view.items())},
    }

    report_path = out_dir / "fase1_summary_report.json"
    with report_path.open("w", encoding="utf-8") as rf:
        json.dump(final_report, rf, indent=2, ensure_ascii=False)

    export_csv_and_markdown_reports(out_dir, final_report, consolidated_rows)

    print("\n================ RELATÓRIOS GERADOS COM SUCESSO ================")
    print(f"JSON   : {report_path}")
    print(f"CSV 1  : {out_dir / 'fase1_summary_metrics.csv'}")
    print(f"CSV 2  : {out_dir / 'fase1_predictions.csv'}")
    print(f"MD     : {out_dir / 'fase1_report.md'}")


if __name__ == "__main__":
    main()