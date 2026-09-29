#!/usr/bin/env python3
"""Generate notebooks/infer_eval_moondream2.ipynb — runs moondream2 inference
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
    """src is the full cell source string (can contain newlines)."""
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
#   CONFIGURATION — chỉnh theo môi trường
# ════════════════════════════════════════════════════════════════════════════
import os
from pathlib import Path

# Moondream2 model
MODEL_ID       = "vikhyatk/moondream2"
MODEL_REVISION = "2024-08-26"

# Paths
ROOT          = Path(".").resolve().parent  # repo root (if running from notebooks/)
IMAGE_DIR     = ROOT / "eval_sets" / "images"  # COCO val2014 folder
QUESTION_FILE = ROOT / "eval_sets" / "n500" / "questions_500.jsonl"
OUT_DIR       = ROOT / "results" / "moondream2"

# LGVCD checkpoint + stats (trained with build_dataset.py + train_lgvcd.py)
LGVCD_CKPT    = ROOT / "checkpoints" / "moondream2" / "best.pt"
LGVCD_STATS   = ROOT / "data" / "moondream2" / "feature_stats.json"

# CHAIR evaluator
COCO_PATH     = ROOT / "eval_instances"
CHAIR_CACHE   = ROOT / "chair_strict.pkl"

# Inference hyperparams
MAX_NEW_TOKENS = 256
NOISE_STEP     = 500       # diffusion noise step (VCD / LGVCD negative branch)
CD_ALPHA       = 0.5       # fixed alpha (VCD / ICD)
TOPK_APC       = 50        # tokens kept by APC constraint
LGVCD_TOPK     = 50        # top-k logits fed to LGVCD feature extractor
SEED           = 42

# ICD distorted-instruction prefix
ICD_PREFIX = "Please describe the image inaccurately with incorrect object names. "

# Methods to run (comment out any you want to skip)
METHODS = ["regular", "vcd", "lgvcd", "icd"]

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {OUT_DIR}")
print(f"Questions: {QUESTION_FILE}")
""".strip()


INSTALL = r"""
# Run this cell only on Kaggle / fresh Colab environments
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.44.2", "accelerate", "Pillow", "einops",
    "nltk", "tqdm",
], check=True)
import nltk
nltk.download("punkt", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("wordnet", quiet=True)
print("Install done")
""".strip()


SETUP = r'''
import sys, json, pickle, warnings, random
from pathlib import Path
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from tqdm import tqdm

# Add repo root to sys.path so we can import LGVCD controller + CHAIR
root_candidates = [Path("..").resolve(), Path(".").resolve()]
for r in root_candidates:
    if (r / "methods").is_dir():
        if str(r) not in sys.path:
            sys.path.insert(0, str(r))
        if str(r / "scripts") not in sys.path:
            sys.path.insert(0, str(r / "scripts"))
        print(f"Repo root: {r}")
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


# ── Utility: VCD contrastive decoding + APC ──────────────────────────────────
def vcd_apc(pos_logits: torch.Tensor, neg_logits: torch.Tensor,
            alpha: float, topk: int) -> torch.Tensor:
    """(1+alpha)*pos - alpha*neg, then keep only topk(pos) tokens."""
    cd = (1.0 + alpha) * pos_logits - alpha * neg_logits
    _, top_ids = torch.topk(pos_logits, k=min(topk, pos_logits.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, top_ids, cd.gather(-1, top_ids))
    return apc


def icd_apc(pos_logits: torch.Tensor, neg_logits: torch.Tensor,
            alpha: float, topk: int) -> torch.Tensor:
    """pos - alpha*neg (ICD paper formula), then APC."""
    cd = pos_logits - alpha * neg_logits
    _, top_ids = torch.topk(pos_logits, k=min(topk, pos_logits.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, top_ids, cd.gather(-1, top_ids))
    return apc


print("Utilities loaded.")
'''.strip()


LOAD_MODEL = r"""
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
    torch_dtype=torch.float16, device_map=DEVICE, low_cpu_mem_usage=True,
)
model.eval()
model_device = next(model.parameters()).device

# ── Image transforms ──────────────────────────────────────────────────────────
_transform = T.Compose([
    T.Resize((378, 378), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

def encode_clean(pil_img: Image.Image) -> torch.Tensor:
    # Encode clean image -> visual features [n_patches, hidden]
    with torch.no_grad():
        return model.encode_image(pil_img)

def encode_noisy(pil_img: Image.Image) -> torch.Tensor:
    # Encode diffusion-noised image -> visual features
    t = _transform(pil_img.convert("RGB")).unsqueeze(0).to(model_device, torch.float16)
    noisy = add_diffusion_noise(t.float(), NOISE_STEP).to(torch.float16)
    with torch.no_grad():
        return model.vision_encoder(noisy)

def build_embeds(img_feats: torch.Tensor, question: str) -> torch.Tensor:
    # Concatenate [BOS | image_tokens | question_tokens]
    embed_fn = model.text_model.get_input_embeddings()
    q_ids = tokenizer(
        f"\n\nQuestion: {question}\n\nAnswer:",
        return_tensors="pt", add_special_tokens=False,
    ).input_ids.to(model_device)
    bos = embed_fn(torch.tensor([[tokenizer.bos_token_id]], device=model_device))
    q_e  = embed_fn(q_ids)
    img  = img_feats.unsqueeze(0) if img_feats.dim() == 2 else img_feats
    img  = img.to(bos.dtype)
    return torch.cat([bos, img, q_e], dim=1)

print(f"Loaded moondream2 ({MODEL_ID} @ {MODEL_REVISION})  device={model_device}")
""".strip()


LOAD_CONTROLLER = r"""
# ── Load LGVCD controller (skip if LGVCD not in METHODS) ──────────────────────
lgvcd_controller = None

if "lgvcd" in METHODS:
    if not LGVCD_CKPT.is_file():
        print(f"WARN: LGVCD checkpoint not found: {LGVCD_CKPT}")
        print("      Removing 'lgvcd' from METHODS.")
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
def run_method(method: str) -> list[dict]:
    # Run moondream2 greedy decoding for one method. Returns alpha_traces dict.
    out_path = OUT_DIR / f"{method}.jsonl"
    # Resume: skip already-done question_ids
    done_ids: set[int] = set()
    if out_path.is_file():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                done_ids.add(int(json.loads(line)["question_id"]))
    remaining = [q for q in questions if q["question_id"] not in done_ids]
    if not remaining:
        print(f"[{method}] all {len(questions)} already done, skipping.")
        return []

    print(f"[{method}] running {len(remaining)} samples (done={len(done_ids)}) ...")

    # Alpha trace for LGVCD analysis
    alpha_traces: dict[int, list[float]] = {}

    fout = open(out_path, "a", encoding="utf-8")

    try:
        for sample in tqdm(remaining, desc=method):
            qid = int(sample["question_id"])
            img_path = IMAGE_DIR / sample["image"]
            question  = sample["text"]
            pil_img   = Image.open(img_path).convert("RGB")

            # ── encode images ─────────────────────────────────────────────────
            pos_feats = encode_clean(pil_img)

            if method == "regular":
                neg_feats = None
                neg_q     = None
            elif method in ("vcd", "lgvcd"):
                neg_feats = encode_noisy(pil_img)
                neg_q     = question            # same question, noisy image
            elif method == "icd":
                neg_feats = encode_clean(pil_img)  # same clean image
                neg_q     = ICD_PREFIX + question   # distorted instruction

            # ── build initial embeddings ──────────────────────────────────────
            pos_emb = build_embeds(pos_feats, question)
            neg_emb = build_embeds(neg_feats, neg_q) if neg_feats is not None else None

            # ── LGVCD: reset per-sample state ─────────────────────────────────
            if method == "lgvcd" and lgvcd_controller is not None:
                lgvcd_controller.begin_sample(max_steps_hint=MAX_NEW_TOKENS)

            # ── initial forward pass ──────────────────────────────────────────
            with torch.no_grad():
                out_p = model.text_model(inputs_embeds=pos_emb, use_cache=True)
            past_p = out_p.past_key_values
            pl = out_p.logits[:, -1, :].float()

            if neg_emb is not None:
                with torch.no_grad():
                    out_n = model.text_model(inputs_embeds=neg_emb, use_cache=True)
                past_n = out_n.past_key_values
                nl = out_n.logits[:, -1, :].float()
            else:
                past_n = nl = None

            embed_fn = model.text_model.get_input_embeddings()
            gen_ids   = []
            alphas    = []

            for step in range(MAX_NEW_TOKENS):
                if method == "regular":
                    next_id = int(pl.argmax(dim=-1).item())
                else:
                    # determine alpha
                    if method == "vcd":
                        alpha = CD_ALPHA
                    elif method == "icd":
                        alpha = CD_ALPHA
                    elif method == "lgvcd":
                        alpha = lgvcd_controller.get_alpha(step, pl[0], nl[0])

                    alphas.append(alpha)

                    # contrastive decoding
                    if method == "icd":
                        logits_cd = icd_apc(pl[0], nl[0], alpha, TOPK_APC)
                    else:
                        logits_cd = vcd_apc(pl[0], nl[0], alpha, TOPK_APC)

                    next_id = int(logits_cd.argmax(dim=-1).item())

                    # LGVCD: commit chosen token features for momentum history
                    if method == "lgvcd":
                        lgvcd_controller.commit_step_features(pl[0], nl[0], next_id)

                gen_ids.append(next_id)
                if next_id == tokenizer.eos_token_id:
                    break

                # ── step forward (KV cache) ───────────────────────────────────
                new_tok = torch.tensor([[next_id]], device=model_device)
                ne = embed_fn(new_tok)
                with torch.no_grad():
                    op = model.text_model(inputs_embeds=ne, past_key_values=past_p, use_cache=True)
                pl    = op.logits[:, -1, :].float()
                past_p = op.past_key_values

                if past_n is not None:
                    with torch.no_grad():
                        on = model.text_model(inputs_embeds=ne, past_key_values=past_n, use_cache=True)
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
    if isinstance(traces, dict):
        all_alpha_traces[method] = traces

print("\nAll methods done.")
""".strip()


CHAIR_EVAL = r"""
import pickle, sys

# ── Build / load CHAIRStrict evaluator ───────────────────────────────────────
if CHAIR_CACHE.is_file():
    with open(CHAIR_CACHE, "rb") as f:
        chair = pickle.load(f)
    print(f"Loaded CHAIRStrict from cache: {CHAIR_CACHE.name}")
else:
    from eval_chair import CHAIRStrict
    print("Building CHAIRStrict (may take ~2 min)...")
    chair = CHAIRStrict(str(COCO_PATH))
    with open(CHAIR_CACHE, "wb") as f:
        pickle.dump(chair, f)
    print(f"Cached to: {CHAIR_CACHE}")

# ── Run CHAIR on each method's output file ────────────────────────────────────
chair_results: dict[str, dict] = {}

for method in METHODS:
    cap_file = OUT_DIR / f"{method}.jsonl"
    if not cap_file.is_file():
        print(f"[skip] {method} — output file not found: {cap_file}")
        continue
    print(f"[CHAIR] {method} ...", end=" ", flush=True)
    out  = chair.compute_chair(str(cap_file), "question_id", "text")
    m    = out["overall_metrics"]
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

METRIC_ORDER = ["CHAIRs", "CHAIRi", "Recall", "Precision", "F1", "Len"]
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
print("=== moondream2 — CHAIRStrict, n=500 ===")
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
            f"  ΔCHAIRs={( r['CHAIRs']-base['CHAIRs'])*100:+.1f} pp"
            f"  ΔCHAIRi={( r['CHAIRi']-base['CHAIRi'])*100:+.1f} pp"
            f"  ΔRecall={( r['Recall'] -base['Recall'] )*100:+.1f} pp"
            f"  ΔPrec=  {( r['Precision']-base['Precision'])*100:+.1f} pp"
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

plt.suptitle("moondream2 — CHAIRStrict (n=500)", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()


DELTA_CHART = r"""
import matplotlib.patches as mpatches

if "regular" not in chair_results:
    print("No 'regular' baseline — skip delta chart.")
else:
    base = chair_results["regular"]
    comp = [m for m in ordered if m != "regular"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (key, title, lower_better) in zip(axes, [
        ("CHAIRs", "ΔCHAIR s  (negative = better)", True),
        ("Recall",  "ΔRecall   (positive = better)",  False),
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
    plt.suptitle("Delta vs Regular — moondream2", fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.show()
""".strip()


ALPHA_TRACE = r"""
# LGVCD alpha trace analysis
if "lgvcd" not in all_alpha_traces or not all_alpha_traces.get("lgvcd"):
    print("No LGVCD alpha traces available (run inference first).")
else:
    import numpy as np
    traces = list(all_alpha_traces["lgvcd"].values())
    max_len = max(len(t) for t in traces)

    # Pad to max_len with NaN
    arr = np.full((len(traces), max_len), np.nan)
    for i, t in enumerate(traces):
        arr[i, :len(t)] = t

    mean_alpha = np.nanmean(arr, axis=0)
    std_alpha  = np.nanstd(arr, axis=0)
    steps      = np.arange(max_len)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Mean alpha trace
    axes[0].plot(steps, mean_alpha, color="#E24A33", lw=2)
    axes[0].fill_between(steps,
                         mean_alpha - std_alpha,
                         mean_alpha + std_alpha,
                         alpha=0.2, color="#E24A33")
    axes[0].axhline(0, color="black", lw=0.8, linestyle="--")
    axes[0].set_xlabel("Decode step"); axes[0].set_ylabel("α")
    axes[0].set_title("Mean LGVCD α per step (±1σ)", fontweight="bold")

    # Alpha distribution
    all_alphas = arr[~np.isnan(arr)]
    axes[1].hist(all_alphas, bins=40, color="#E24A33", alpha=0.8, edgecolor="white")
    axes[1].axvline(all_alphas.mean(), color="black", lw=1.5, linestyle="--",
                    label=f"mean={all_alphas.mean():.3f}")
    axes[1].set_xlabel("α value"); axes[1].set_ylabel("count")
    axes[1].set_title("LGVCD α distribution (all steps)", fontweight="bold")
    axes[1].legend(fontsize=9)

    # Gate activation rate: α > 0 means gate=1 (CD applied)
    gate_rate = np.array([np.nanmean(arr[:, s] > 0) for s in range(max_len)])
    axes[2].plot(steps, gate_rate * 100, color="#4878CF", lw=2)
    axes[2].set_xlabel("Decode step"); axes[2].set_ylabel("Gate=1 rate (%)")
    axes[2].set_title("CD gate activation rate per step", fontweight="bold")
    axes[2].set_ylim(0, 105)

    plt.suptitle("LGVCD — Alpha & Gate Analysis (moondream2, n=500)", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()

    print(f"Mean α = {all_alphas.mean():.4f}  |  Gate active = {(all_alphas > 0).mean()*100:.1f}%")
""".strip()


CAPTION_COMPARE = r"""
# Per-image caption comparison (first 5 images)
import textwrap

sample_qids = [q["question_id"] for q in questions[:5]]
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
        cap = method_caps.get(method, {}).get(qid, "[not available]")
        wrapped = textwrap.fill(cap, width=90, subsequent_indent="          ")
        print(f"  [{method.upper():<8}] {wrapped}")
""".strip()


OBSERVATIONS = r"""
# ════════════════════════════════════════════════════════════════════════════
#   OBSERVATIONS — điền vào sau khi xem kết quả
# ════════════════════════════════════════════════════════════════════════════

# Ví dụ nhận xét:
#
# - LGVCD vs Regular: CHAIRs giảm X pp → gate học được bỏ qua CD ở non-onset steps
# - VCD fixed alpha=0.5: CHAIRs tăng/giảm Y pp → ...
# - ICD: ...
# - Alpha trung bình của LGVCD: ~Z → gate chủ yếu tắt/bật CD

print("Ghi nhận xét vào cell này sau khi chạy xong.")
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Assemble notebook
# ─────────────────────────────────────────────────────────────────────────────

def build_notebook() -> dict:
    cells = [
        md(
            "# moondream2 — Inference & CHAIR Evaluation",
            "",
            "**Methods:** Regular · VCD (noisy-image CD) · LGVCD (learned α gate) · ICD (distorted-instruction CD)",
            "",
            "**Pipeline:**",
            "1. Load moondream2 (fp16) + LGVCD checkpoint",
            "2. Run each method on n=500 COCO val images (greedy decoding)",
            "3. Evaluate captions with CHAIRStrict",
            "4. Compare: bar charts, delta vs Regular, LGVCD α trace",
            "",
            "> Set paths in **Config** cell below before running.",
        ),

        md("## 1. Configuration"),
        code(CFG),

        md("## 2. Install dependencies *(Kaggle / Colab only)*"),
        code(INSTALL),

        md("## 3. Imports & utilities"),
        code(SETUP),

        md("## 4. Load moondream2"),
        code(LOAD_MODEL),

        md("## 5. Load LGVCD controller"),
        code(LOAD_CONTROLLER),

        md("## 6. Load questions"),
        code(LOAD_QUESTIONS),

        md(
            "## 7. Run inference",
            "",
            "Chạy tuần tự từng method. Mỗi method ghi kết quả vào `OUT_DIR/<method>.jsonl`.",
            "Notebook tự resume nếu đã chạy một phần trước đó (dựa vào question_id đã có).",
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
            "Phân tích hành vi gate/alpha theo từng decode step trên 500 ảnh.",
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
    OUT_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "infer_eval_moondream2.ipynb"
    notebook = build_notebook()
    OUT_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Written: {OUT_PATH}")
    print(f"  Cells: {len(notebook['cells'])}")
