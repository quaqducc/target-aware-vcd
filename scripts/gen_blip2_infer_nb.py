#!/usr/bin/env python3
"""Generate notebooks/infer_eval_blip2_opt.ipynb — runs BLIP-2 OPT-2.7B inference
for Regular / VCD / LGVCD / ICD, then evaluates with CHAIRStrict."""

from __future__ import annotations
import json
from itertools import count
from pathlib import Path

_id = count(1)

def _id_str():
    return f"cell{next(_id):04d}"

def md(*lines):
    source = [l + ("\n" if i < len(lines) - 1 else "") for i, l in enumerate(lines)]
    return {"cell_type": "markdown", "id": _id_str(), "metadata": {}, "source": source}

def code(src: str):
    src = src.strip("\n")
    return {
        "cell_type": "code", "execution_count": None, "id": _id_str(),
        "metadata": {}, "outputs": [], "source": [src],
    }

def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cell source strings
# ─────────────────────────────────────────────────────────────────────────────

CFG = r"""
# ════════════════════════════════════════════════════════════════════════════
#   CONFIGURATION — chỉnh theo môi trường trước khi chạy
# ════════════════════════════════════════════════════════════════════════════
import os
from pathlib import Path

# BLIP-2 OPT model
MODEL_ID = "Salesforce/blip2-opt-2.7b"

# Paths
ROOT          = Path(".").resolve().parent   # repo root (khi chạy từ notebooks/)
IMAGE_DIR     = ROOT / "eval_sets" / "images"        # folder val2014 của COCO
QUESTION_FILE = ROOT / "eval_sets" / "n500" / "questions_500.jsonl"
OUT_DIR       = ROOT / "results" / "blip2_opt"

# LGVCD checkpoint + stats (trained with build_dataset.py + train_lgvcd.py)
LGVCD_CKPT  = ROOT / "checkpoints" / "blip2_opt" / "best.pt"
LGVCD_STATS = ROOT / "data" / "blip2_opt" / "feature_stats.json"

# CHAIR evaluator
COCO_PATH   = ROOT / "eval_instances"
CHAIR_CACHE = ROOT / "chair_strict.pkl"

# Inference hyperparams
BLIP2_PROMPT   = "Describe the image in detail:"   # prompt đầu vào cho OPT
MAX_NEW_TOKENS = 256
NOISE_STEP     = 500       # diffusion noise step (VCD / LGVCD negative branch)
CD_ALPHA       = 0.5       # fixed alpha (VCD / ICD)
TOPK_APC       = 50        # tokens kept by APC constraint
LGVCD_TOPK     = 50        # top-k logits for LGVCD feature extractor
SEED           = 42

# ICD — distorted prompt thay thế BLIP2_PROMPT ở nhánh negative
# (cùng ảnh sạch, nhưng hướng dẫn sai để kích hoạt ảo giác)
ICD_PROMPT = "Please describe the image inaccurately with incorrect object names:"

# Methods to run (comment out bất kỳ method nào muốn bỏ qua)
METHODS = ["regular", "vcd", "lgvcd", "icd"]

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory : {OUT_DIR}")
print(f"Questions        : {QUESTION_FILE}")
""".strip()


INSTALL = r"""
# Chạy cell này chỉ trên Kaggle / Colab
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "transformers", "accelerate", "Pillow",
    "nltk", "tqdm",
], check=True)
import nltk
nltk.download("punkt",                    quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("wordnet",                  quiet=True)
print("Install done")
""".strip()


SETUP = r'''
import sys, json, pickle, warnings, random
from pathlib import Path
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Thêm repo root vào sys.path để import LGVCD controller + CHAIR
root_candidates = [Path("..").resolve(), Path(".").resolve()]
for _r in root_candidates:
    if (_r / "methods").is_dir():
        if str(_r) not in sys.path:
            sys.path.insert(0, str(_r))
        if str(_r / "scripts") not in sys.path:
            sys.path.insert(0, str(_r / "scripts"))
        print(f"Repo root: {_r}")
        break

# ── Reproducibility ───────────────────────────────────────────────────────────
torch.manual_seed(SEED)
random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── Utility: diffusion noise ──────────────────────────────────────────────────
def add_diffusion_noise(image_tensor: torch.Tensor, noise_step: int) -> torch.Tensor:
    betas = torch.linspace(-6, 6, 1000)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas_prod = torch.cumprod(1 - betas, dim=0)
    a = torch.sqrt(alphas_prod[noise_step])
    b = torch.sqrt(1 - alphas_prod[noise_step])
    return a * image_tensor.clone() + b * torch.randn_like(image_tensor)


# ── VCD contrastive decoding + APC ───────────────────────────────────────────
def vcd_apc(pos_logits: torch.Tensor, neg_logits: torch.Tensor,
            alpha: float, topk: int) -> torch.Tensor:
    # (1+alpha)*pos - alpha*neg, giữ topk(pos) tokens (APC)
    cd = (1.0 + alpha) * pos_logits - alpha * neg_logits
    _, top_ids = torch.topk(pos_logits, k=min(topk, pos_logits.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, top_ids, cd.gather(-1, top_ids))
    return apc


def icd_apc(pos_logits: torch.Tensor, neg_logits: torch.Tensor,
            alpha: float, topk: int) -> torch.Tensor:
    # ICD: pos - alpha*neg, giữ topk(pos) tokens
    cd = pos_logits - alpha * neg_logits
    _, top_ids = torch.topk(pos_logits, k=min(topk, pos_logits.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, top_ids, cd.gather(-1, top_ids))
    return apc


print("Utilities loaded.")
'''.strip()


LOAD_MODEL = r"""
from transformers import (
    Blip2ForConditionalGeneration, Blip2Processor,
    AutoImageProcessor, GPT2Tokenizer,
)

# Workaround hai lỗi tương thích khi dùng Blip2Processor.from_pretrained trên HF mới:
#   1. processor_config.json có num_query_tokens → không có trong Blip2Processor.__init__
#   2. tokenizer.json dùng Rust enum format → tokenizers lib không parse được
# Fix: load từng component riêng, bỏ qua các file config bị lỗi.
image_processor = AutoImageProcessor.from_pretrained(MODEL_ID)
tokenizer       = GPT2Tokenizer.from_pretrained(MODEL_ID)   # slow tokenizer, đọc vocab.json
processor       = Blip2Processor(image_processor=image_processor, tokenizer=tokenizer)

model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
)
model.eval()
lm = model.language_model          # OPT backbone
model_device = next(model.parameters()).device
print(f"Loaded {MODEL_ID}  device={model_device}")


# ── Image encoding ────────────────────────────────────────────────────────────
def get_img_embeds(pil_img: Image.Image, noisy: bool = False) -> torch.Tensor:
    # Encode ảnh qua BLIP-2 pipeline: ViT -> Q-Former -> language projection
    # Returns: [1, n_query, lm_hidden]
    px = processor(images=pil_img, return_tensors="pt")["pixel_values"].to(model_device, torch.float16)
    if noisy:
        px = add_diffusion_noise(px.float(), NOISE_STEP).to(px.dtype)
    with torch.no_grad():
        v_out = model.vision_model(pixel_values=px, return_dict=True)
        q_out = model.qformer(
            query_embeds=model.query_tokens.expand(1, -1, -1),
            encoder_hidden_states=v_out.last_hidden_state,
            return_dict=True,
        )
        return model.language_projection(q_out.last_hidden_state)


def build_lm_inputs(img_emb: torch.Tensor, prompt: str):
    # Ghép [img_query_tokens | prompt_tokens], trả về (embeds, attention_mask)
    t_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model_device)
    t_emb = lm.get_input_embeddings()(t_ids)
    embeds = torch.cat([img_emb, t_emb], dim=1)
    mask   = torch.ones(1, embeds.size(1), dtype=torch.long, device=model_device)
    return embeds, mask
""".strip()


LOAD_CONTROLLER = r"""
# ── Load LGVCD controller (tự skip nếu checkpoint không tồn tại) ──────────────
lgvcd_controller = None

if "lgvcd" in METHODS:
    if not LGVCD_CKPT.is_file():
        print(f"WARN: LGVCD checkpoint not found: {LGVCD_CKPT}")
        METHODS = [m for m in METHODS if m != "lgvcd"]
    elif not LGVCD_STATS.is_file():
        print(f"WARN: LGVCD stats not found: {LGVCD_STATS}")
        METHODS = [m for m in METHODS if m != "lgvcd"]
    else:
        from methods.lgvcd.controller import build_controller
        lgvcd_controller = build_controller(
            str(LGVCD_CKPT),
            str(LGVCD_STATS),
            device=str(model_device),
            topk=LGVCD_TOPK,
            max_steps_hint=MAX_NEW_TOKENS,
        )
        print(f"LGVCD controller loaded: {LGVCD_CKPT.name}")

print(f"Methods: {METHODS}")
""".strip()


LOAD_QUESTIONS = r"""
questions = [json.loads(l) for l in open(QUESTION_FILE, encoding="utf-8") if l.strip()]
print(f"Loaded {len(questions)} questions from {QUESTION_FILE.name}")
print("Sample:", questions[0])
""".strip()


INFER_LOOP = r"""
def run_method(method: str) -> dict:
    # Chạy BLIP-2 greedy decode cho 1 method. Ghi output vào OUT_DIR/<method>.jsonl.
    # Trả về dict alpha_traces {qid: [float]} (chỉ LGVCD).
    out_path = OUT_DIR / f"{method}.jsonl"

    # Resume: bỏ qua question_id đã xong
    done_ids: set[int] = set()
    if out_path.is_file():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                done_ids.add(int(json.loads(line)["question_id"]))
    remaining = [q for q in questions if q["question_id"] not in done_ids]
    if not remaining:
        print(f"[{method}] all {len(questions)} already done, skipping.")
        return {}

    print(f"[{method}] running {len(remaining)} samples (done={len(done_ids)}) ...")

    alpha_traces: dict[int, list[float]] = {}
    fout = open(out_path, "a", encoding="utf-8")

    try:
        for sample in tqdm(remaining, desc=method):
            qid      = int(sample["question_id"])
            img_path = IMAGE_DIR / sample["image"]
            pil_img  = Image.open(img_path).convert("RGB")

            # ── encode hình ảnh ───────────────────────────────────────────────
            pos_img_emb = get_img_embeds(pil_img, noisy=False)

            if method == "regular":
                neg_img_emb  = None
                neg_prompt   = None
            elif method in ("vcd", "lgvcd"):
                neg_img_emb  = get_img_embeds(pil_img, noisy=True)
                neg_prompt   = BLIP2_PROMPT        # cùng prompt, ảnh nhiễu
            elif method == "icd":
                neg_img_emb  = get_img_embeds(pil_img, noisy=False)  # ảnh sạch
                neg_prompt   = ICD_PROMPT          # prompt bị distort

            # ── build LM input embeddings ─────────────────────────────────────
            pos_emb, attn = build_lm_inputs(pos_img_emb, BLIP2_PROMPT)
            if neg_img_emb is not None:
                neg_emb, _ = build_lm_inputs(neg_img_emb, neg_prompt)
            else:
                neg_emb = None

            # ── LGVCD: reset per-sample state ─────────────────────────────────
            if method == "lgvcd" and lgvcd_controller is not None:
                lgvcd_controller.begin_sample(max_steps_hint=MAX_NEW_TOKENS)

            # ── initial forward pass ──────────────────────────────────────────
            with torch.no_grad():
                out_p0 = lm(inputs_embeds=pos_emb, attention_mask=attn, use_cache=True)
            past_p = out_p0.past_key_values
            pl     = out_p0.logits[:, -1, :].float()
            attn_len = attn.size(1)   # dùng để extend mask ở các bước sau

            if neg_emb is not None:
                with torch.no_grad():
                    out_n0 = lm(inputs_embeds=neg_emb, attention_mask=attn, use_cache=True)
                past_n = out_n0.past_key_values
                nl     = out_n0.logits[:, -1, :].float()
            else:
                past_n = nl = None

            embed_fn = lm.get_input_embeddings()
            gen_ids  = []
            alphas   = []

            for step in range(MAX_NEW_TOKENS):
                if method == "regular":
                    next_id = int(pl.argmax(dim=-1).item())
                else:
                    # xác định alpha
                    if method == "vcd":
                        alpha = CD_ALPHA
                    elif method == "icd":
                        alpha = CD_ALPHA
                    elif method == "lgvcd":
                        alpha = lgvcd_controller.get_alpha(step, pl[0], nl[0])

                    alphas.append(alpha)

                    # contrastive decoding + APC
                    if method == "icd":
                        logits_cd = icd_apc(pl[0], nl[0], alpha, TOPK_APC)
                    else:
                        logits_cd = vcd_apc(pl[0], nl[0], alpha, TOPK_APC)

                    next_id = int(logits_cd.argmax(dim=-1).item())

                    # LGVCD: commit token thực sự được chọn để cập nhật momentum history
                    if method == "lgvcd":
                        lgvcd_controller.commit_step_features(pl[0], nl[0], next_id)

                gen_ids.append(next_id)
                if next_id == tokenizer.eos_token_id:
                    break

                # ── step forward (KV cache) ───────────────────────────────────
                # OPT cần extend attention mask đầy đủ mỗi bước
                attn_len += 1
                cur_mask = torch.ones(1, attn_len, dtype=torch.long, device=model_device)
                new_tok  = torch.tensor([[next_id]], device=model_device)
                ne       = embed_fn(new_tok)

                with torch.no_grad():
                    op = lm(inputs_embeds=ne, attention_mask=cur_mask,
                            past_key_values=past_p, use_cache=True)
                pl    = op.logits[:, -1, :].float()
                past_p = op.past_key_values

                if past_n is not None:
                    with torch.no_grad():
                        on = lm(inputs_embeds=ne, attention_mask=cur_mask,
                                past_key_values=past_n, use_cache=True)
                    nl    = on.logits[:, -1, :].float()
                    past_n = on.past_key_values

            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            rec  = {"question_id": qid, "text": text}
            if alphas:
                rec["alpha_trace"] = alphas
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if alphas:
                alpha_traces[qid] = alphas

    finally:
        fout.close()

    print(f"[{method}] saved -> {out_path}")
    return alpha_traces


# ── Run all methods ───────────────────────────────────────────────────────────
all_alpha_traces: dict[str, dict] = {}
for method in METHODS:
    traces = run_method(method)
    if traces:
        all_alpha_traces[method] = traces

print("\nAll methods done.")
""".strip()


CHAIR_EVAL = r"""
import pickle

# ── Build / load CHAIRStrict evaluator ───────────────────────────────────────
if CHAIR_CACHE.is_file():
    with open(CHAIR_CACHE, "rb") as f:
        chair = pickle.load(f)
    print(f"Loaded CHAIRStrict from cache: {CHAIR_CACHE.name}")
else:
    from eval_chair import CHAIRStrict
    print("Building CHAIRStrict (khoảng 2 phút lần đầu)...")
    chair = CHAIRStrict(str(COCO_PATH))
    with open(CHAIR_CACHE, "wb") as f:
        pickle.dump(chair, f)
    print(f"Cached to: {CHAIR_CACHE}")

# ── Chạy CHAIR cho từng method ────────────────────────────────────────────────
chair_results: dict[str, dict] = {}

for method in METHODS:
    cap_file = OUT_DIR / f"{method}.jsonl"
    if not cap_file.is_file():
        print(f"[skip] {method} — không tìm thấy file: {cap_file}")
        continue
    print(f"[CHAIR] {method} ...", end=" ", flush=True)
    out = chair.compute_chair(str(cap_file), "question_id", "text")
    m   = out["overall_metrics"]
    chair_results[method] = {
        "CHAIRs":    float(m["CHAIRs"]),
        "CHAIRi":    float(m["CHAIRi"]),
        "Recall":    float(m["Recall"]),
        "Precision": float(m["Precision"]),
        "F1":        float(m["F1"]),
        "Len":       float(m["Len"]),
    }
    r = chair_results[method]
    print(f"CHAIRs={r['CHAIRs']*100:.1f}  CHAIRi={r['CHAIRi']*100:.1f}  "
          f"Recall={r['Recall']*100:.1f}  Prec={r['Precision']*100:.1f}")

print("\nCHAIR evaluation complete.")
""".strip()


RESULTS_TABLE = r"""
import pandas as pd

METHOD_ORDER = ["regular", "vcd", "lgvcd", "icd"]
ordered = [m for m in METHOD_ORDER if m in chair_results]

rows = []
for method in ordered:
    r = chair_results[method]
    rows.append({
        "Method":       method.upper(),
        "CHAIRs ↓ (%)": f"{r['CHAIRs']*100:.1f}",
        "CHAIRi ↓ (%)": f"{r['CHAIRi']*100:.1f}",
        "Recall ↑ (%)": f"{r['Recall']*100:.1f}",
        "Prec ↑ (%)":   f"{r['Precision']*100:.1f}",
        "F1 ↑ (%)":     f"{r['F1']*100:.1f}",
        "Avg Len":      f"{r['Len']:.1f}",
    })
df = pd.DataFrame(rows).set_index("Method")
print("=== BLIP-2 OPT-2.7B — CHAIRStrict, n=500 ===")
print(df.to_string())

# Delta vs Regular
if "regular" in chair_results:
    base = chair_results["regular"]
    print("\n=== Delta vs Regular ===")
    for method in ordered:
        if method == "regular":
            continue
        r = chair_results[method]
        print(
            f"  {method.upper():<8}"
            f"  ΔCHAIRs={( r['CHAIRs']    - base['CHAIRs']    )*100:+.1f} pp"
            f"  ΔCHAIRi={( r['CHAIRi']    - base['CHAIRi']    )*100:+.1f} pp"
            f"  ΔRecall={( r['Recall']     - base['Recall']    )*100:+.1f} pp"
            f"  ΔPrec=  {( r['Precision']  - base['Precision'] )*100:+.1f} pp"
        )
""".strip()


BAR_CHARTS = r"""
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

METHOD_COLORS = {
    "regular": "#888888",
    "vcd":     "#4878CF",
    "lgvcd":   "#E24A33",
    "icd":     "#6ACC65",
}

metrics_cfg = [
    ("CHAIRs",    "CHAIRs ↓",    True),
    ("CHAIRi",    "CHAIRi ↓",    True),
    ("Recall",    "Recall ↑",    False),
    ("Precision", "Precision ↑", False),
]

fig, axes = plt.subplots(1, 4, figsize=(17, 5))
for ax, (key, title, lower_better) in zip(axes, metrics_cfg):
    vals   = [chair_results[m][key] * 100 for m in ordered]
    colors = [METHOD_COLORS.get(m, "#888888") for m in ordered]
    labels = [m.upper() for m in ordered]
    bars   = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="white")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel("%")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.tick_params(axis="x", rotation=20)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    best_idx = vals.index(min(vals) if lower_better else max(vals))
    bars[best_idx].set_edgecolor("gold"); bars[best_idx].set_linewidth(2.5)

plt.suptitle("BLIP-2 OPT-2.7B — CHAIRStrict (n=500)", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()


DELTA_CHART = r"""
import matplotlib.patches as mpatches

if "regular" not in chair_results:
    print("Không có baseline 'regular' — bỏ qua delta chart.")
else:
    base = chair_results["regular"]
    comp = [m for m in ordered if m != "regular"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (key, title, lower_better) in zip(axes, [
        ("CHAIRs", "ΔCHAIR s  (âm = tốt hơn)", True),
        ("Recall",  "ΔRecall   (dương = tốt hơn)", False),
    ]):
        deltas = [(chair_results[m][key] - base[key]) * 100 for m in comp]
        colors = [
            "#6ACC65" if (d < 0 if lower_better else d > 0) else "#E24A33"
            for d in deltas
        ]
        bars = ax.barh([m.upper() for m in comp], deltas, color=colors, edgecolor="white")
        ax.axvline(0, color="black", lw=0.8, linestyle="--")
        ax.set_xlabel("Δ pp vs Regular")
        ax.set_title(title, fontsize=10, fontweight="bold")
        for bar, d in zip(bars, deltas):
            x = bar.get_width()
            ax.text(x + (0.3 if x >= 0 else -0.3), bar.get_y() + bar.get_height() / 2,
                    f"{d:+.1f}", va="center",
                    ha="left" if x >= 0 else "right", fontsize=9)

    green = mpatches.Patch(color="#6ACC65", label="Improvement")
    red   = mpatches.Patch(color="#E24A33", label="Degradation")
    axes[0].legend(handles=[green, red], loc="lower right", fontsize=8)
    plt.suptitle("Delta vs Regular — BLIP-2 OPT-2.7B", fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.show()
""".strip()


ALPHA_TRACE = r"""
import numpy as np

if "lgvcd" not in all_alpha_traces or not all_alpha_traces.get("lgvcd"):
    print("Không có LGVCD alpha traces — chạy inference trước.")
else:
    traces = list(all_alpha_traces["lgvcd"].values())
    max_len = max(len(t) for t in traces)

    arr = np.full((len(traces), max_len), np.nan)
    for i, t in enumerate(traces):
        arr[i, :len(t)] = t

    mean_alpha = np.nanmean(arr, axis=0)
    std_alpha  = np.nanstd(arr, axis=0)
    steps      = np.arange(max_len)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Mean alpha theo step
    axes[0].plot(steps, mean_alpha, color="#E24A33", lw=2)
    axes[0].fill_between(steps,
                         mean_alpha - std_alpha,
                         mean_alpha + std_alpha,
                         alpha=0.2, color="#E24A33")
    axes[0].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[0].set_xlabel("Decode step"); axes[0].set_ylabel("α")
    axes[0].set_title("Mean LGVCD α per step (±1σ)", fontweight="bold")

    # Phân phối alpha
    all_alphas = arr[~np.isnan(arr)]
    axes[1].hist(all_alphas, bins=40, color="#E24A33", alpha=0.8, edgecolor="white")
    axes[1].axvline(all_alphas.mean(), color="black", lw=1.5, linestyle="--",
                    label=f"mean={all_alphas.mean():.3f}")
    axes[1].set_xlabel("α value"); axes[1].set_ylabel("count")
    axes[1].set_title("LGVCD α distribution (all steps)", fontweight="bold")
    axes[1].legend(fontsize=9)

    # Gate activation rate: α > 0 → gate bật (áp dụng CD)
    gate_rate = np.array([np.nanmean(arr[:, s] > 0) for s in range(max_len)])
    axes[2].plot(steps, gate_rate * 100, color="#4878CF", lw=2)
    axes[2].set_xlabel("Decode step"); axes[2].set_ylabel("Gate=1 rate (%)")
    axes[2].set_title("CD gate activation rate per step", fontweight="bold")
    axes[2].set_ylim(0, 105)

    plt.suptitle("LGVCD — Alpha & Gate Analysis (BLIP-2 OPT, n=500)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()

    print(f"Mean α = {all_alphas.mean():.4f}  |  Gate active = {(all_alphas > 0).mean()*100:.1f}%")
""".strip()


CAPTION_COMPARE = r"""
import textwrap

sample_qids    = [q["question_id"] for q in questions[:5]]
method_caps: dict[str, dict[int, str]] = {}

for method in METHODS:
    cap_file = OUT_DIR / f"{method}.jsonl"
    if not cap_file.is_file():
        continue
    caps = {}
    for line in open(cap_file, encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            caps[int(rec["question_id"])] = rec["text"]
    method_caps[method] = caps

for qid in sample_qids:
    print(f"\n{'='*70}")
    print(f"Image: COCO_val2014_{qid:012d}.jpg")
    for method in METHODS:
        cap     = method_caps.get(method, {}).get(qid, "[not available]")
        wrapped = textwrap.fill(cap, width=90, subsequent_indent="          ")
        print(f"  [{method.upper():<8}] {wrapped}")
""".strip()


OBSERVATIONS = r"""
# ════════════════════════════════════════════════════════════════════════════
#   OBSERVATIONS — điền nhận xét sau khi chạy xong
# ════════════════════════════════════════════════════════════════════════════
#
# Ví dụ:
# - LGVCD vs Regular: CHAIRs giảm X pp → gate học bỏ qua CD ở non-onset steps
# - VCD cố định α=0.5: CHAIRs tăng/giảm Y pp → CD không adaptive
# - ICD (distorted prompt): ...
# - Alpha trung bình LGVCD: ~Z → gate chủ yếu tắt/bật CD

print("Điền nhận xét vào cell này sau khi chạy xong.")
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Assemble notebook
# ─────────────────────────────────────────────────────────────────────────────

def build_notebook() -> dict:
    cells = [
        md(
            "# BLIP-2 OPT-2.7B — Inference & CHAIR Evaluation",
            "",
            "**Methods:** Regular · VCD (noisy-image CD) · LGVCD (learned α gate) · ICD (distorted-prompt CD)",
            "",
            "**Architecture:** BLIP-2 = ViT-L/14 + Q-Former (32 query tokens) + OPT-2.7B",
            "",
            "**VCD negative branch:** cùng prompt, ảnh được thêm diffusion noise (step=500)  ",
            "**ICD negative branch:** cùng ảnh sạch, thay `BLIP2_PROMPT` bằng `ICD_PROMPT` (distorted instruction)  ",
            "**LGVCD:** α được dự đoán động mỗi decode step bởi MLP gate+magnitude đã train",
            "",
            "> Chỉnh các đường dẫn trong **cell Config** trước khi chạy.",
        ),

        md("## 1. Configuration"),
        code(CFG),

        md("## 2. Install dependencies *(Kaggle / Colab only)*"),
        code(INSTALL),

        md("## 3. Imports & utilities"),
        code(SETUP),

        md(
            "## 4. Load BLIP-2 OPT-2.7B",
            "",
            "Load model fp16. Gồm `get_img_embeds()` (ViT→Q-Former→projection) "
            "và `build_lm_inputs()` (ghép image query tokens + prompt text).",
        ),
        code(LOAD_MODEL),

        md("## 5. Load LGVCD controller"),
        code(LOAD_CONTROLLER),

        md("## 6. Load questions"),
        code(LOAD_QUESTIONS),

        md(
            "## 7. Run inference",
            "",
            "Chạy tuần tự từng method. Output ghi vào `OUT_DIR/<method>.jsonl`.  ",
            "Notebook **tự resume** nếu đã chạy một phần trước đó.  ",
            "",
            "**Lưu ý BLIP-2 / OPT:** attention mask phải được extend đầy đủ mỗi step "
            "(khác với moondream2 dùng sliding-window). Cell này tự xử lý `attn_len`.",
        ),
        code(INFER_LOOP),

        md("## 8. CHAIR evaluation"),
        code(CHAIR_EVAL),

        md("## 9. Results table"),
        code(RESULTS_TABLE),

        md("## 10. Bar charts — CHAIRs / CHAIRi / Recall / Precision"),
        code(BAR_CHARTS),

        md("## 11. Delta chart (vs Regular)"),
        code(DELTA_CHART),

        md(
            "## 12. LGVCD — Alpha trace analysis",
            "",
            "Phân tích hành vi gate/alpha theo từng decode step trên toàn bộ 500 ảnh.",
        ),
        code(ALPHA_TRACE),

        md("## 13. Caption comparison (5 samples)"),
        code(CAPTION_COMPARE),

        md(
            "## 14. Observations",
            "",
            "*(Điền nhận xét sau khi chạy)*",
        ),
        code(OBSERVATIONS),
    ]
    return nb(cells)


if __name__ == "__main__":
    OUT_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "infer_eval_blip2_opt.ipynb"
    notebook = build_notebook()
    OUT_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Written: {OUT_PATH}")
    print(f"  Cells: {len(notebook['cells'])}")
