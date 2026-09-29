#!/usr/bin/env python3
"""Generate evaluation notebooks for LGVCD trained models.

Outputs:
  notebooks/eval_blip2_opt.ipynb
  notebooks/eval_moondream2.ipynb
  notebooks/eval_compare.ipynb
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from itertools import count

_id = count(1)

def _id_str():
    return f"cell{next(_id):04d}"

def md(*lines):
    source = []
    for i, line in enumerate(lines):
        source.append(line + ("\n" if i < len(lines) - 1 else ""))
    return {"cell_type": "markdown", "id": _id_str(), "metadata": {}, "source": source}

def code(*lines):
    source = []
    for i, line in enumerate(lines):
        source.append(line + ("\n" if i < len(lines) - 1 else ""))
    return {"cell_type": "code", "execution_count": None, "id": _id_str(),
            "metadata": {}, "outputs": [], "source": source}

def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.9.0"},
        },
        "cells": cells,
    }


# ── Shared setup code ─────────────────────────────────────────────────────────

SETUP = """\
import sys
from pathlib import Path
ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
    accuracy_score, f1_score, top_k_accuracy_score,
)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
sns.set_theme(style="whitegrid", palette="muted")
""".strip()

LOAD_MODEL = """\
from methods.lgvcd.model import AlphaGateMagnitudeClassifier

ckpt      = torch.load(CKPT, map_location="cpu", weights_only=True)
Z_COLS    = list(ckpt["z_columns"])
ALPHA_GRID = list(ckpt["mag_alpha_grid"])
N_MAG     = len(ALPHA_GRID)
ALPHA_ARR = np.array(ALPHA_GRID)

model = AlphaGateMagnitudeClassifier(in_dim=len(Z_COLS), n_mag_classes=N_MAG)
model.load_state_dict(ckpt["state_dict"], strict=False)
model.eval()
print(f"Checkpoint loaded — best_val_loss={ckpt.get('best_val_loss', float('nan')):.4f}")
print(f"Features ({len(Z_COLS)}): {Z_COLS}")
print(f"Alpha grid ({N_MAG} classes): {ALPHA_GRID[0]} … {ALPHA_GRID[-1]}")
""".strip()

INFERENCE = """\
df   = pd.read_parquet(DATA)
test = df[df["split"] == "test"].reset_index(drop=True)

X = torch.tensor(test[Z_COLS].fillna(0.0).values, dtype=torch.float32)
with torch.no_grad():
    gate_logit, mag_logits = model(X)

gate_prob  = torch.sigmoid(gate_logit).numpy()
mag_prob   = torch.softmax(mag_logits, dim=-1).numpy()
mag_pred   = mag_logits.argmax(dim=-1).numpy()
mag_expect = (mag_prob * ALPHA_ARR).sum(axis=1)   # E[α]

test["gate_prob"]     = gate_prob
test["gate_pred"]     = (gate_prob >= 0.5).astype(int)
test["mag_pred_cls"]  = mag_pred
test["mag_pred_alpha"] = ALPHA_ARR[mag_pred]
test["mag_expect"]    = mag_expect

print(f"Test split: {len(test):,} rows")
print(test["step_type"].value_counts().to_string())
print(f"\\ngate_label distribution:")
print(test["gate_label"].value_counts(dropna=False).to_string())
""".strip()

# ── Dataset overview ──────────────────────────────────────────────────────────

DATASET_OVERVIEW = """\
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 1. Step type breakdown
step_counts = test["step_type"].value_counts()
axes[0].bar(["non-onset", "onset"], [step_counts.get("non_object",0), step_counts.get("object_onset",0)],
            color=["#4878CF","#E24A33"])
axes[0].set_title("Step type")
axes[0].set_ylabel("Count")

# 2. Gate label breakdown (all steps)
gate_counts = test["gate_label"].value_counts().sort_index()
labels = {0: "gate=0\\n(no CD)", 1: "gate=1\\n(apply CD)"}
axes[1].bar([labels.get(k, k) for k in gate_counts.index], gate_counts.values,
            color=["#6ACC65","#E24A33"])
axes[1].set_title("Gate label (all test steps)")

# 3. Chair hallu breakdown on onset steps
onset = test[test["step_type"] == "object_onset"]
hallu_counts = onset["chair_hallu"].value_counts()
axes[2].bar(["correct\\n(hallu=False)", "hallucination\\n(hallu=True)"],
            [hallu_counts.get(False,0), hallu_counts.get(True,0)],
            color=["#6ACC65","#E24A33"])
axes[2].set_title("Hallucination label\\n(onset steps only)")

plt.suptitle(f"Dataset overview — {MODEL}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
print(f"\\nOnset steps: {len(onset):,} / {len(test):,} ({100*len(onset)/len(test):.1f}%)")
print(f"Hallucination rate: {hallu_counts.get(True,0)/max(len(onset),1)*100:.1f}%")
""".strip()

# ── Gate evaluation ───────────────────────────────────────────────────────────

GATE_INFERENCE_SECTION = """\
# Gate evaluation on ALL test steps (gate_label ∈ {0, 1})
y_true = test["gate_label"].astype(int).values
y_prob = test["gate_prob"].values
y_pred = test["gate_pred"].values

# Also on onset-only subset
onset_test = test[test["step_type"] == "object_onset"]
yo_true = onset_test["gate_label"].astype(int).values
yo_prob = onset_test["gate_prob"].values
yo_pred = (yo_prob >= 0.5).astype(int)

print("=== Gate (all test steps) ===")
print(classification_report(y_true, y_pred, target_names=["gate=0","gate=1"]))
print(f"ROC-AUC (all): {roc_auc_score(y_true, y_prob):.4f}")
print(f"AP     (all): {average_precision_score(y_true, y_prob):.4f}")
print()
print("=== Gate (onset steps only) ===")
print(classification_report(yo_true, yo_pred, target_names=["gate=0","gate=1"]))
print(f"ROC-AUC (onset): {roc_auc_score(yo_true, yo_prob):.4f}")
print(f"AP      (onset): {average_precision_score(yo_true, yo_prob):.4f}")
""".strip()

GATE_PLOTS = """\
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Confusion matrix (all steps)
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["pred gate=0","pred gate=1"],
            yticklabels=["true gate=0","true gate=1"], ax=axes[0])
axes[0].set_title("Confusion matrix (all test steps)")

# 2. ROC curve
fpr, tpr, _ = roc_curve(y_true, y_prob)
auc = roc_auc_score(y_true, y_prob)
axes[1].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
axes[1].plot([0,1],[0,1],"--", color="gray", lw=1)
axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
axes[1].set_title("ROC curve")
axes[1].legend()

# 3. Gate probability distribution
bins = np.linspace(0, 1, 31)
axes[2].hist(test.loc[test["gate_label"]==0, "gate_prob"], bins=bins,
             alpha=0.6, label="gate=0 (no CD)", color="#4878CF")
axes[2].hist(test.loc[test["gate_label"]==1, "gate_prob"], bins=bins,
             alpha=0.6, label="gate=1 (apply CD)", color="#E24A33")
axes[2].set_xlabel("Predicted gate probability")
axes[2].set_ylabel("Count")
axes[2].set_title("Gate prob distribution by class")
axes[2].legend()

plt.suptitle(f"Gate head evaluation — {MODEL}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
""".strip()

GATE_THRESHOLD = """\
# Threshold sensitivity: F1 vs threshold
thresholds = np.arange(0.05, 0.96, 0.05)
f1s, precs, recs = [], [], []
for thr in thresholds:
    yp = (y_prob >= thr).astype(int)
    f1s.append(f1_score(y_true, yp, zero_division=0))
    precs.append((yp & y_true).sum() / max(yp.sum(), 1))
    recs.append((yp & y_true).sum() / max(y_true.sum(), 1))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(thresholds, f1s,   lw=2, label="F1",       color="#E24A33")
ax.plot(thresholds, precs, lw=2, label="Precision", color="#4878CF", linestyle="--")
ax.plot(thresholds, recs,  lw=2, label="Recall",    color="#6ACC65", linestyle="--")
best_thr = thresholds[np.argmax(f1s)]
ax.axvline(best_thr, color="gray", lw=1, linestyle=":", label=f"Best F1 threshold = {best_thr:.2f}")
ax.set_xlabel("Gate threshold"); ax.set_ylabel("Score")
ax.set_title(f"Threshold sensitivity — {MODEL}")
ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
plt.tight_layout(); plt.show()
print(f"Best F1={max(f1s):.4f} at threshold={best_thr:.2f}")
""".strip()

# ── Magnitude evaluation ──────────────────────────────────────────────────────

MAG_EVAL = """\
# Magnitude evaluation on onset steps with gate=1 (have valid alpha_class label)
mag_test = test[(test["gate_label"] == 1) & (test["alpha_class"] >= 0)].copy()
print(f"Magnitude eval set: {len(mag_test):,} steps")

y_cls_true  = mag_test["alpha_class"].values
y_cls_pred  = mag_test["mag_pred_cls"].values
y_alpha_true = mag_test["alpha_target"].values
y_alpha_pred = mag_test["mag_pred_alpha"].values
y_alpha_exp  = mag_test["mag_expect"].values

top1 = accuracy_score(y_cls_true, y_cls_pred)
top3 = top_k_accuracy_score(y_cls_true,
       torch.softmax(mag_logits[mag_test.index], dim=-1).numpy(), k=3)
mae_hard = np.abs(y_alpha_true - y_alpha_pred).mean()
mae_soft  = np.abs(y_alpha_true - y_alpha_exp).mean()

print(f"\\nTop-1 accuracy : {top1:.4f} ({top1*100:.1f}%)")
print(f"Top-3 accuracy : {top3:.4f} ({top3*100:.1f}%)")
print(f"MAE (hard argmax): {mae_hard:.4f}")
print(f"MAE (soft expect): {mae_soft:.4f}")

# Direction accuracy: predicted alpha sign matches true alpha sign
sign_acc = np.mean(np.sign(y_alpha_true) == np.sign(y_alpha_pred))
print(f"Sign accuracy (direction): {sign_acc:.4f}")
""".strip()

MAG_PLOTS = """\
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Predicted vs true alpha distribution
bins_a = np.linspace(-4.5, 4.5, 41)
axes[0].hist(y_alpha_true, bins=bins_a, alpha=0.6, label="True α", color="#4878CF")
axes[0].hist(y_alpha_pred, bins=bins_a, alpha=0.6, label="Predicted α", color="#E24A33")
axes[0].set_xlabel("Alpha value"); axes[0].set_ylabel("Count")
axes[0].set_title("Alpha distribution: true vs predicted")
axes[0].legend()

# 2. Scatter: true vs predicted alpha (soft expectation)
axes[1].scatter(y_alpha_true, y_alpha_exp, alpha=0.2, s=10, color="#4878CF")
lim = max(abs(y_alpha_true).max(), abs(y_alpha_exp).max()) * 1.05
axes[1].plot([-lim, lim], [-lim, lim], "r--", lw=1)
axes[1].set_xlabel("True α"); axes[1].set_ylabel("E[α] (soft)")
axes[1].set_title(f"True vs predicted α  (MAE={mae_soft:.3f})")

# 3. Class confusion (binned into 3 groups: negative / near-zero / positive)
def bin_class(alpha):
    if alpha < -0.5: return "negative\\n(α<-0.5)"
    elif alpha > 0.5: return "positive\\n(α>0.5)"
    else:            return "near-zero\\n(-0.5≤α≤0.5)"
bins_true = [bin_class(a) for a in y_alpha_true]
bins_pred = [bin_class(a) for a in y_alpha_pred]
order = ["negative\\n(α<-0.5)", "near-zero\\n(-0.5≤α≤0.5)", "positive\\n(α>0.5)"]
cm_b = confusion_matrix(bins_true, bins_pred, labels=order)
sns.heatmap(cm_b, annot=True, fmt="d", cmap="Blues",
            xticklabels=["neg","near-0","pos"],
            yticklabels=["neg","near-0","pos"], ax=axes[2])
axes[2].set_title("Binned alpha confusion matrix")
axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("True")

plt.suptitle(f"Magnitude head evaluation — {MODEL}", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()

# ── Feature analysis ──────────────────────────────────────────────────────────

FEATURE_DIST = """\
from src.features import FEATURE_COLUMNS

fig, axes = plt.subplots(2, 5, figsize=(18, 7))
axes = axes.flatten()
palette = {0: "#6ACC65", 1: "#E24A33"}

onset_all = test[test["step_type"] == "object_onset"]
for i, feat in enumerate(FEATURE_COLUMNS):
    raw_col = feat  # raw (un-z-scored) not always available; use z-scored
    z_col   = feat + "_z"
    col     = z_col if z_col in test.columns else feat
    for label, grp in onset_all.groupby("gate_label"):
        axes[i].hist(grp[col].dropna(), bins=30, alpha=0.55,
                     label=f"gate={label}", color=palette.get(int(label), "gray"), density=True)
    axes[i].set_title(feat, fontsize=9)
    axes[i].set_xlabel("z-score"); axes[i].tick_params(labelsize=7)
    if i == 0: axes[i].legend(fontsize=7)

plt.suptitle(f"Feature distributions by gate label (onset steps) — {MODEL}",
             fontsize=12, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()

PERM_IMPORTANCE = """\
# Permutation importance: drop in gate AUC when each feature is shuffled
rng = np.random.default_rng(42)
X_np     = test[Z_COLS].fillna(0.0).values
y_true_g = test["gate_label"].astype(int).values

baseline_auc = roc_auc_score(y_true_g, test["gate_prob"].values)
importances  = {}
for i, col in enumerate(Z_COLS):
    X_perm = X_np.copy()
    X_perm[:, i] = rng.permutation(X_perm[:, i])
    with torch.no_grad():
        gl, _ = model(torch.tensor(X_perm, dtype=torch.float32))
    perm_prob = torch.sigmoid(gl).numpy()
    importances[col] = baseline_auc - roc_auc_score(y_true_g, perm_prob)

feat_names = [c.replace("_z","") for c in Z_COLS]
imp_vals   = list(importances.values())

fig, ax = plt.subplots(figsize=(9, 5))
sorted_idx = np.argsort(imp_vals)
ax.barh([feat_names[i] for i in sorted_idx], [imp_vals[i] for i in sorted_idx],
        color=["#E24A33" if v > 0 else "#4878CF" for v in [imp_vals[i] for i in sorted_idx]])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Drop in Gate ROC-AUC when feature shuffled")
ax.set_title(f"Permutation feature importance — {MODEL}")
plt.tight_layout(); plt.show()

print("Feature importances (ΔAUC):")
for k, v in sorted(importances.items(), key=lambda x: -x[1]):
    print(f"  {k.replace('_z',''):25s}  {v:+.5f}")
""".strip()

# ── Summary ───────────────────────────────────────────────────────────────────

SUMMARY = """\
print(f"{'='*55}")
print(f"  LGVCD Evaluation Summary — {MODEL}")
print(f"{'='*55}")
print(f"  Checkpoint best_val_loss : {ckpt.get('best_val_loss', float('nan')):.4f}")
print(f"")
print(f"  Gate (all test steps)")
print(f"    ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
print(f"    Avg Prec : {average_precision_score(y_true, y_prob):.4f}")
print(f"    F1@0.5   : {f1_score(y_true, y_pred, zero_division=0):.4f}")
print(f"    Best F1  : {max(f1s):.4f} @ thr={best_thr:.2f}")
print(f"")
print(f"  Magnitude ({len(mag_test):,} labeled onset steps)")
print(f"    Top-1 acc       : {top1:.4f}")
print(f"    Top-3 acc       : {top3:.4f}")
print(f"    MAE (hard)      : {mae_hard:.4f}")
print(f"    MAE (soft E[α]) : {mae_soft:.4f}")
print(f"    Sign accuracy   : {sign_acc:.4f}")
print(f"{'='*55}")
""".strip()


# ── Per-model notebook builder ────────────────────────────────────────────────

def per_model_nb(model_name: str, display_name: str) -> dict:
    global _id
    _id = count(1)
    cells = [
        md(f"# LGVCD Evaluation — {display_name}",
           "",
           "Đánh giá model gate + magnitude đã train trên test split.",
           "**Sections:** Dataset overview → Gate evaluation → Magnitude evaluation → Feature analysis → Summary"),

        md("## 0. Setup"),
        code(SETUP),
        code(f'MODEL = "{model_name}"\n'
             f'CKPT  = ROOT / f"checkpoints/{{MODEL}}/best.pt"\n'
             f'DATA  = ROOT / f"data/{{MODEL}}/dataset.parquet"'),

        md("## 1. Load Model & Data"),
        code(LOAD_MODEL),
        code(INFERENCE),

        md("## 2. Dataset Overview"),
        code(DATASET_OVERVIEW),

        md("## 3. Gate Head Evaluation",
           "",
           "Gate head: binary classifier trên tất cả steps — quyết định có áp dụng CD hay không.",
           "- `gate=1`: bước này cần CD (onset + hallucination/amplification cần thiết)",
           "- `gate=0`: không cần CD"),
        code(GATE_INFERENCE_SECTION),
        code(GATE_PLOTS),
        code(GATE_THRESHOLD),

        md("## 4. Magnitude Head Evaluation",
           "",
           "Magnitude head: 40-class classifier trên onset steps có gate=1,",
           "dự đoán alpha class trong MAG_ALPHA_GRID (-4.0 … 4.0, step 0.2)."),
        code(MAG_EVAL),
        code(MAG_PLOTS),

        md("## 5. Feature Analysis",
           "",
           "Phân phối các feature theo gate label, và permutation importance."),
        code(FEATURE_DIST),
        code(PERM_IMPORTANCE),

        md("## 6. Summary"),
        code(SUMMARY),
    ]
    return nb(cells)


# ── Comparison notebook ───────────────────────────────────────────────────────

COMPARE_SETUP = """\
import sys
from pathlib import Path
ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    accuracy_score, top_k_accuracy_score, f1_score,
)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
sns.set_theme(style="whitegrid", palette="muted")

from methods.lgvcd.model import AlphaGateMagnitudeClassifier
from src.features import FEATURE_COLUMNS
""".strip()

COMPARE_LOAD = """\
def load_eval(model_name):
    ckpt_path = ROOT / f"checkpoints/{model_name}/best.pt"
    data_path = ROOT / f"data/{model_name}/dataset.parquet"

    ckpt      = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    Z_COLS    = list(ckpt["z_columns"])
    ALPHA_GRID = np.array(list(ckpt["mag_alpha_grid"]))
    N_MAG     = len(ALPHA_GRID)

    model = AlphaGateMagnitudeClassifier(in_dim=len(Z_COLS), n_mag_classes=N_MAG)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()

    df   = pd.read_parquet(data_path)
    test = df[df["split"] == "test"].reset_index(drop=True)
    X    = torch.tensor(test[Z_COLS].fillna(0.0).values, dtype=torch.float32)

    with torch.no_grad():
        gate_logit, mag_logits = model(X)

    gate_prob  = torch.sigmoid(gate_logit).numpy()
    mag_prob   = torch.softmax(mag_logits, dim=-1).numpy()
    mag_pred   = mag_logits.argmax(dim=-1).numpy()
    mag_expect = (mag_prob * ALPHA_GRID).sum(axis=1)

    test["gate_prob"]      = gate_prob
    test["gate_pred"]      = (gate_prob >= 0.5).astype(int)
    test["mag_pred_cls"]   = mag_pred
    test["mag_pred_alpha"] = ALPHA_GRID[mag_pred]
    test["mag_expect"]     = mag_expect

    return test, model, ckpt, Z_COLS, ALPHA_GRID, mag_logits

b2_test,  b2_model,  b2_ckpt,  b2_zcols,  b2_grid,  b2_mag_logits  = load_eval("blip2_opt")
m2_test,  m2_model,  m2_ckpt,  m2_zcols,  m2_grid,  m2_mag_logits  = load_eval("moondream2")
print("BLIP-2 OPT test rows  :", len(b2_test))
print("moondream2 test rows  :", len(m2_test))
""".strip()

COMPARE_METRICS = """\
def compute_gate_metrics(test):
    y_true = test["gate_label"].astype(int).values
    y_prob = test["gate_prob"].values
    y_pred = test["gate_pred"].values
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "ap":      average_precision_score(y_true, y_prob),
        "f1":      f1_score(y_true, y_pred, zero_division=0),
    }

def compute_mag_metrics(test, mag_logits):
    mag_test = test[(test["gate_label"] == 1) & (test["alpha_class"] >= 0)]
    if len(mag_test) == 0:
        return {"top1": 0, "top3": 0, "mae_hard": 0, "mae_soft": 0, "sign_acc": 0, "n": 0}
    y_cls_true  = mag_test["alpha_class"].values
    y_cls_pred  = mag_test["mag_pred_cls"].values
    y_alpha_t   = mag_test["alpha_target"].values
    y_alpha_p   = mag_test["mag_pred_alpha"].values
    y_alpha_exp = mag_test["mag_expect"].values
    top3_probs  = torch.softmax(mag_logits[mag_test.index], dim=-1).numpy()
    return {
        "top1":      accuracy_score(y_cls_true, y_cls_pred),
        "top3":      top_k_accuracy_score(y_cls_true, top3_probs, k=3),
        "mae_hard":  float(np.abs(y_alpha_t - y_alpha_p).mean()),
        "mae_soft":  float(np.abs(y_alpha_t - y_alpha_exp).mean()),
        "sign_acc":  float(np.mean(np.sign(y_alpha_t) == np.sign(y_alpha_p))),
        "n":         len(mag_test),
    }

b2_g  = compute_gate_metrics(b2_test)
m2_g  = compute_gate_metrics(m2_test)
b2_m  = compute_mag_metrics(b2_test, b2_mag_logits)
m2_m  = compute_mag_metrics(m2_test, m2_mag_logits)

rows = [
    ("best_val_loss",          b2_ckpt.get("best_val_loss", float("nan")), m2_ckpt.get("best_val_loss", float("nan"))),
    ("--- Gate ---",           "", ""),
    ("ROC-AUC",                b2_g["roc_auc"], m2_g["roc_auc"]),
    ("Average Precision",      b2_g["ap"],      m2_g["ap"]),
    ("F1 @ thr=0.5",           b2_g["f1"],      m2_g["f1"]),
    ("--- Magnitude ---",       "", ""),
    ("Top-1 accuracy",         b2_m["top1"],    m2_m["top1"]),
    ("Top-3 accuracy",         b2_m["top3"],    m2_m["top3"]),
    ("MAE (hard argmax)",       b2_m["mae_hard"],m2_m["mae_hard"]),
    ("MAE (soft E[α])",         b2_m["mae_soft"],m2_m["mae_soft"]),
    ("Sign accuracy",           b2_m["sign_acc"],m2_m["sign_acc"]),
    ("Labeled onset steps",     b2_m["n"],       m2_m["n"]),
]

summary = pd.DataFrame(rows, columns=["Metric", "BLIP-2 OPT", "moondream2"])
print(summary.to_string(index=False))
""".strip()

COMPARE_ROC = """\
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. ROC curves
for name, test, color in [("BLIP-2 OPT", b2_test, "#4878CF"), ("moondream2", m2_test, "#E24A33")]:
    y_true = test["gate_label"].astype(int).values
    y_prob = test["gate_prob"].values
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name}  AUC={auc:.3f}", color=color)
axes[0].plot([0,1],[0,1],"--", color="gray", lw=1)
axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
axes[0].set_title("ROC curve — Gate head"); axes[0].legend()

# 2. Gate probability distributions
bins = np.linspace(0, 1, 31)
for name, test, color in [("BLIP-2 OPT", b2_test, "#4878CF"), ("moondream2", m2_test, "#E24A33")]:
    axes[1].hist(test.loc[test["gate_label"]==1, "gate_prob"],
                 bins=bins, alpha=0.5, label=f"{name} gate=1", color=color)
axes[1].set_xlabel("Gate probability (gate=1 steps)")
axes[1].set_title("Gate prob on positive steps")
axes[1].legend(fontsize=8)

# 3. Magnitude MAE comparison
metrics = ["Top-1 acc", "Top-3 acc", "Sign acc"]
b2_vals = [b2_m["top1"], b2_m["top3"], b2_m["sign_acc"]]
m2_vals = [m2_m["top1"], m2_m["top3"], m2_m["sign_acc"]]
x = np.arange(len(metrics))
w = 0.35
axes[2].bar(x - w/2, b2_vals, w, label="BLIP-2 OPT", color="#4878CF")
axes[2].bar(x + w/2, m2_vals, w, label="moondream2",  color="#E24A33")
axes[2].set_xticks(x); axes[2].set_xticklabels(metrics)
axes[2].set_ylim(0, 1); axes[2].set_ylabel("Score")
axes[2].set_title("Magnitude head comparison"); axes[2].legend()

plt.suptitle("BLIP-2 OPT vs moondream2 — LGVCD Comparison", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()

COMPARE_FEAT_IMP = """\
def permutation_importance(model, test, z_cols):
    rng = np.random.default_rng(42)
    X_np     = test[z_cols].fillna(0.0).values
    y_true_g = test["gate_label"].astype(int).values
    base_prob = test["gate_prob"].values
    baseline  = roc_auc_score(y_true_g, base_prob)
    imps = {}
    for i, col in enumerate(z_cols):
        X_perm = X_np.copy()
        X_perm[:, i] = rng.permutation(X_perm[:, i])
        with torch.no_grad():
            gl, _ = model(torch.tensor(X_perm, dtype=torch.float32))
        imps[col.replace("_z","")] = baseline - roc_auc_score(y_true_g, torch.sigmoid(gl).numpy())
    return imps

b2_imp = permutation_importance(b2_model, b2_test, b2_zcols)
m2_imp = permutation_importance(m2_model, m2_test, m2_zcols)

feat_names = list(b2_imp.keys())
b2_imp_arr = np.array([b2_imp[f] for f in feat_names])
m2_imp_arr = np.array([m2_imp[f] for f in feat_names])

sort_idx = np.argsort(b2_imp_arr + m2_imp_arr)
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(feat_names))
w = 0.35
ax.barh(y - w/2, b2_imp_arr[sort_idx], w, label="BLIP-2 OPT", color="#4878CF", alpha=0.8)
ax.barh(y + w/2, m2_imp_arr[sort_idx], w, label="moondream2",  color="#E24A33", alpha=0.8)
ax.set_yticks(y); ax.set_yticklabels([feat_names[i] for i in sort_idx])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Drop in Gate ROC-AUC (permutation importance)")
ax.set_title("Feature importance comparison — BLIP-2 OPT vs moondream2")
ax.legend(); plt.tight_layout(); plt.show()
""".strip()

def compare_nb() -> dict:
    global _id
    _id = count(1)
    cells = [
        md("# LGVCD Model Comparison — BLIP-2 OPT vs moondream2",
           "",
           "So sánh hai model LGVCD đã train trên test split của từng model."),

        md("## 0. Setup & Load"),
        code(COMPARE_SETUP),
        code(COMPARE_LOAD),

        md("## 1. Metric Summary Table"),
        code(COMPARE_METRICS),

        md("## 2. Gate Head Comparison",
           "",
           "ROC curves, gate probability distributions."),
        code(COMPARE_ROC),

        md("## 3. Feature Importance Comparison",
           "",
           "Permutation importance: ΔAUC khi shuffle từng feature."),
        code(COMPARE_FEAT_IMP),

        md("## 4. Observations",
           "",
           "*(Điền nhận xét của bạn sau khi chạy notebook)*",
           "",
           "- **moondream2** có dataset lớn hơn 3× → thường converge tốt hơn",
           "- **BLIP-2** có caption lặp lại nhiều → onset steps phân bố khác",
           "- Feature quan trọng nhất: *(xem biểu đồ permutation importance phía trên)*"),
    ]
    return nb(cells)


# ── CHAIR multi-method notebook ──────────────────────────────────────────────

CHAIR_SETUP = r"""
import sys
from pathlib import Path
ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import warnings; warnings.filterwarnings("ignore")
import json, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
sns.set_theme(style="whitegrid")

from eval_chair import CHAIR, CHAIRStrict, load_generated_captions
""".strip()

CHAIR_CONFIG = r"""
# ════════════════════════════════════════════════════════
#   CONFIGURATION — chỉnh sửa phần này theo thực nghiệm
# ════════════════════════════════════════════════════════

# Tên model đang đánh giá (chỉ dùng để đặt tiêu đề)
VLM_MODEL = "Qwen-VL-Chat"

# Đường dẫn COCO và cache CHAIRStrict
COCO_PATH   = ROOT / "eval_instances"
CHAIR_CACHE = ROOT / "chair_strict.pkl"   # CHAIRStrict (mask-only GT)

# ── Caption files (JSONL / JSON) cho từng method ──────────────────────────────
# Mỗi entry: "Tên method" -> Path tới file chứa {"question_id": ..., "text": ...}
# Đặt None nếu chưa có file → method đó sẽ bị bỏ qua khi chạy CHAIR.
CAPTION_FILES: dict[str, Path | None] = {
    "Regular":  None,   # ví dụ: ROOT / "results/qwen/regular.jsonl"
    "VCD":      None,
    "ICD":      None,
    "MaskCD":   None,
    "TAVCD":    None,
    "LGVCD":    None,
}

# Tên key trong mỗi dòng JSON (thường là "question_id" và "text"/"caption")
IMAGE_ID_KEY  = "question_id"
CAPTION_KEY   = "text"

# ── Kết quả đã có sẵn (thủ công / từ lần chạy trước) ────────────────────────
# Nếu CAPTION_FILES[method] = None nhưng có entry ở đây → dùng kết quả này.
# Mỗi giá trị: dict với keys CHAIRs, CHAIRi, Recall, Precision, F1, Len (0–1 scale)
PRELOADED: dict[str, dict] = {
    # Qwen-VL-Chat, n=500, CHAIRStrict, 2026-06-09
    "Regular": dict(CHAIRs=0.338, CHAIRi=0.130, Recall=0.665, Precision=0.811, F1=0.731, Len=42.7),
    "VCD":     dict(CHAIRs=0.344, CHAIRi=0.143, Recall=0.623, Precision=0.800, F1=0.700, Len=39.4),
    "ICD":     dict(CHAIRs=0.358, CHAIRi=0.158, Recall=0.614, Precision=0.779, F1=0.687, Len=51.7),
    "MaskCD":  dict(CHAIRs=0.416, CHAIRi=0.162, Recall=0.632, Precision=0.740, F1=0.682, Len=63.6),
    "TAVCD":   dict(CHAIRs=0.308, CHAIRi=0.123, Recall=0.613, Precision=0.821, F1=0.702, Len=39.7),
    "LGVCD":   dict(CHAIRs=0.306, CHAIRi=0.128, Recall=0.608, Precision=0.822, F1=0.699, Len=39.0),
}

# Thứ tự hiển thị methods trong bảng/biểu đồ
METHOD_ORDER = ["Regular", "VCD", "ICD", "MaskCD", "TAVCD", "LGVCD"]

# Method dùng làm baseline để tính delta
BASELINE = "Regular"

# Màu cho từng method
METHOD_COLORS = {
    "Regular": "#888888",
    "VCD":     "#4878CF",
    "ICD":     "#6ACC65",
    "MaskCD":  "#D65F5F",
    "TAVCD":   "#B47CC7",
    "LGVCD":   "#E24A33",
}
""".strip()

CHAIR_RUN = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 1: Tải CHAIR evaluator
# ════════════════════════════════════════════════════════
if CHAIR_CACHE.is_file():
    with open(CHAIR_CACHE, "rb") as f:
        chair = pickle.load(f)
    if not isinstance(chair, CHAIRStrict):
        print("Cache class mismatch — rebuilding CHAIRStrict...")
        chair = None
    else:
        print(f"Loaded CHAIRStrict from cache: {CHAIR_CACHE}")
else:
    chair = None

if chair is None:
    print(f"Building CHAIRStrict from {COCO_PATH} (may take a few minutes)...")
    chair = CHAIRStrict(str(COCO_PATH))
    with open(CHAIR_CACHE, "wb") as f:
        pickle.dump(chair, f)
    print(f"Cached to {CHAIR_CACHE}")
""".strip()

CHAIR_EVAL = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 2: Chạy CHAIR trên các file có sẵn
# ════════════════════════════════════════════════════════
METRICS_KEYS = ["CHAIRs", "CHAIRi", "Recall", "Precision", "F1", "Len"]

results: dict[str, dict] = {}

for method, cap_path in CAPTION_FILES.items():
    if cap_path is not None and Path(cap_path).is_file():
        print(f"Evaluating {method}: {cap_path} ...")
        out = chair.compute_chair(str(cap_path), IMAGE_ID_KEY, CAPTION_KEY)
        m   = out["overall_metrics"]
        results[method] = {k: float(m.get(k, 0.0)) for k in METRICS_KEYS}
        print(f"  CHAIRs={results[method]['CHAIRs']*100:.1f}  CHAIRi={results[method]['CHAIRi']*100:.1f}"
              f"  Recall={results[method]['Recall']*100:.1f}  n={len(out['sentences'])}")
    elif method in PRELOADED:
        results[method] = dict(PRELOADED[method])
        # Len có thể trong scale khác (nguyên) — normalize nếu cần
        print(f"[pre-loaded] {method}")
    else:
        print(f"[skip] {method} — no file and no preloaded result")

# Sắp xếp theo METHOD_ORDER
ordered_methods = [m for m in METHOD_ORDER if m in results]
print(f"\nMethods available: {ordered_methods}")
""".strip()

CHAIR_TABLE = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 3: Bảng kết quả
# ════════════════════════════════════════════════════════
rows = []
for method in ordered_methods:
    m = results[method]
    rows.append({
        "Method":    method,
        "CHAIRs ↓":  f"{m['CHAIRs']*100:.1f}",
        "CHAIRi ↓":  f"{m['CHAIRi']*100:.1f}",
        "Recall ↑":  f"{m['Recall']*100:.1f}",
        "Precision ↑": f"{m['Precision']*100:.1f}",
        "F1 ↑":      f"{m['F1']*100:.1f}",
        "Len":       f"{m['Len']:.1f}",
    })

df_res = pd.DataFrame(rows).set_index("Method")

# Delta vs baseline
if BASELINE in results:
    base = results[BASELINE]
    delta_rows = []
    for method in ordered_methods:
        m = results[method]
        delta_rows.append({
            "Method":      method,
            "ΔCHAIR s":   f"{(m['CHAIRs']-base['CHAIRs'])*100:+.1f} pp",
            "ΔCHAIR i":   f"{(m['CHAIRi']-base['CHAIRi'])*100:+.1f} pp",
            "ΔRecall":    f"{(m['Recall']-base['Recall'])*100:+.1f} pp",
            "ΔPrecision": f"{(m['Precision']-base['Precision'])*100:+.1f} pp",
            "ΔF1":        f"{(m['F1']-base['F1'])*100:+.1f} pp",
        })
    df_delta = pd.DataFrame(delta_rows).set_index("Method")

print(f"=== CHAIR Evaluation — {VLM_MODEL} ===")
print(df_res.to_string())
print()
if BASELINE in results:
    print(f"=== Delta vs {BASELINE} ===")
    print(df_delta.to_string())
""".strip()

CHAIR_BARS = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 4: Bar charts — 4 metrics chính
# ════════════════════════════════════════════════════════
metrics_cfg = [
    ("CHAIRs", "CHAIRs ↓ (lower is better)", True),
    ("CHAIRi", "CHAIRi ↓ (lower is better)", True),
    ("Recall",    "Recall ↑",    False),
    ("Precision", "Precision ↑", False),
]
fig, axes = plt.subplots(1, 4, figsize=(18, 5))

for ax, (key, title, lower_is_better) in zip(axes, metrics_cfg):
    vals   = [results[m][key] * 100 for m in ordered_methods]
    colors = [METHOD_COLORS.get(m, "#888888") for m in ordered_methods]
    bars   = ax.bar(ordered_methods, vals, color=colors, width=0.6, edgecolor="white")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel("%")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.tick_params(axis='x', rotation=30)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    # highlight best
    best_idx = vals.index(min(vals) if lower_is_better else max(vals))
    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(2.5)

plt.suptitle(f"CHAIR Comparison — {VLM_MODEL}", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()

CHAIR_DELTA = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 5: Delta chart (vs Regular baseline)
# ════════════════════════════════════════════════════════
if BASELINE not in results:
    print(f"No baseline '{BASELINE}' — skip delta chart")
else:
    base = results[BASELINE]
    comp_methods = [m for m in ordered_methods if m != BASELINE]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (key, title, lower_better) in zip(axes, [
        ("CHAIRs", "ΔCHAIR s (negative = better)", True),
        ("Recall",  "ΔRecall  (positive = better)",  False),
    ]):
        deltas = [(results[m][key] - base[key]) * 100 for m in comp_methods]
        colors = ["#6ACC65" if (d < 0 if lower_better else d > 0) else "#E24A33"
                  for d in deltas]
        bars = ax.barh(comp_methods, deltas, color=colors, edgecolor="white")
        ax.axvline(0, color="black", lw=0.8, linestyle="--")
        ax.set_xlabel("Δ pp vs Regular")
        ax.set_title(f"{title}", fontsize=10, fontweight="bold")
        for bar, d in zip(bars, deltas):
            x = bar.get_width()
            ax.text(x + (0.3 if x >= 0 else -0.3), bar.get_y() + bar.get_height()/2,
                    f"{d:+.1f}", va="center", ha="left" if x >= 0 else "right", fontsize=9)

    green_patch = mpatches.Patch(color="#6ACC65", label="Improvement")
    red_patch   = mpatches.Patch(color="#E24A33", label="Degradation")
    axes[0].legend(handles=[green_patch, red_patch], loc="lower right", fontsize=8)
    plt.suptitle(f"Delta vs {BASELINE} — {VLM_MODEL}", fontsize=12, fontweight="bold")
    plt.tight_layout(); plt.show()
""".strip()

CHAIR_RADAR = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 6: Radar chart — full profile của từng method
# ════════════════════════════════════════════════════════
import math

# Normalize mỗi metric về [0,1] sao cho 1 = tốt nhất
def normalize(vals, lower_better):
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return [0.5] * len(vals)
    normed = [(v - mn) / (mx - mn) for v in vals]
    return [1 - n if lower_better else n for n in normed]

radar_metrics = [
    ("CHAIRs", True),
    ("CHAIRi", True),
    ("Recall",    False),
    ("Precision", False),
    ("F1",        False),
]
labels = [k for k, _ in radar_metrics]
N = len(labels)
angles = [2 * math.pi * i / N for i in range(N)] + [0]  # close loop

fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 7))
ax.set_theta_offset(math.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["25", "50", "75", "100"], fontsize=7)

for method in ordered_methods:
    raw_vals = [results[method][k] * 100 for k, _ in radar_metrics]
    all_method_vals = [[results[m][k] * 100 for m in ordered_methods] for k, _ in radar_metrics]
    norms = [normalize([results[m][k]*100 for m in ordered_methods], lb)[ordered_methods.index(method)]
             for (k, lb) in radar_metrics]
    norms += [norms[0]]
    angles_plot = angles
    color = METHOD_COLORS.get(method, "#888888")
    ax.plot(angles_plot, norms, lw=2, label=method, color=color)
    ax.fill(angles_plot, norms, alpha=0.06, color=color)

ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=9)
ax.set_title(f"Method profile — {VLM_MODEL}\n(outer = better)", pad=20, fontsize=12, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()

CHAIR_EXAMPLES = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 7: Per-image examples (chỉ khi chạy từ file)
# ════════════════════════════════════════════════════════
# Chỉ available nếu có ít nhất 1 method được chạy từ file JSONL
# và đã lưu output chi tiết per-sentence.

# Ví dụ: load output của một method đã chạy
# (bạn cần thêm: out = chair.compute_chair(...) và lưu lại)

# Để xem per-image analysis, uncomment và trỏ vào output JSON:
#
# with open("path/to/lgvcd_chair_output.json") as f:
#     lgvcd_out = json.load(f)
#
# hallu_examples = [s for s in lgvcd_out["sentences"] if s["metrics"]["CHAIRs"] == 1]
# for ex in hallu_examples[:5]:
#     print(f"Image {ex['image_id']}: {ex['caption']}")
#     print(f"  Hallucinated: {[w for w,_ in ex['mscoco_hallucinated_words']]}")
#     print()

print("Per-image analysis: uncommment đoạn code trên và trỏ vào CHAIR output JSON file.")
""".strip()

CHAIR_MULTI_MODEL = r"""
# ════════════════════════════════════════════════════════
#   BƯỚC 8: So sánh across models (từ báo cáo)
# ════════════════════════════════════════════════════════
# Dữ liệu từ reports/baseline_comparison.md — cập nhật khi có thêm kết quả

cross_model_data = {
    "Qwen-VL-Chat": {
        "Regular": dict(CHAIRs=33.8, CHAIRi=13.0, Recall=66.5, Precision=81.1),
        "VCD":     dict(CHAIRs=34.4, CHAIRi=14.3, Recall=62.3, Precision=80.0),
        "ICD":     dict(CHAIRs=35.8, CHAIRi=15.8, Recall=61.4, Precision=77.9),
        "MaskCD":  dict(CHAIRs=41.6, CHAIRi=16.2, Recall=63.2, Precision=74.0),
        "TAVCD":   dict(CHAIRs=30.8, CHAIRi=12.3, Recall=61.3, Precision=82.1),
        "LGVCD":   dict(CHAIRs=30.6, CHAIRi=12.8, Recall=60.8, Precision=82.2),
    },
    "Qwen2.5-VL-3B": {
        "Regular": dict(CHAIRs=58.0, CHAIRi=17.8, Recall=68.4, Precision=72.1),
        "VCD":     dict(CHAIRs=59.6, CHAIRi=19.5, Recall=71.1, Precision=68.8),
        "ICD":     dict(CHAIRs=57.8, CHAIRi=18.6, Recall=68.4, Precision=69.8),
        "TAVCD":   dict(CHAIRs=61.0, CHAIRi=22.1, Recall=66.6, Precision=66.6),
        "LGVCD":   dict(CHAIRs=47.0, CHAIRi=16.6, Recall=68.4, Precision=76.0),
    },
    "Qwen2-VL-2B": {
        "Regular": dict(CHAIRs=56.4, CHAIRi=15.7, Recall=73.5, Precision=71.6),
        "VCD":     dict(CHAIRs=56.2, CHAIRi=15.7, Recall=72.5, Precision=70.0),
        "ICD":     dict(CHAIRs=56.4, CHAIRi=15.0, Recall=72.6, Precision=70.3),
        "TAVCD":   dict(CHAIRs=56.6, CHAIRi=19.2, Recall=68.0, Precision=67.0),
        "LGVCD":   dict(CHAIRs=53.4, CHAIRi=14.9, Recall=73.1, Precision=73.7),
    },
    "InternVL2-2B": {
        "Regular": dict(CHAIRs=56.8, CHAIRi=16.0, Recall=70.1, Precision=72.3),
        "VCD":     dict(CHAIRs=53.4, CHAIRi=15.9, Recall=68.9, Precision=72.2),
        "ICD":     dict(CHAIRs=52.8, CHAIRi=16.3, Recall=66.9, Precision=71.7),
        "TAVCD":   dict(CHAIRs=55.4, CHAIRi=16.3, Recall=68.1, Precision=70.5),
        "LGVCD":   dict(CHAIRs=59.0, CHAIRi=16.7, Recall=69.3, Precision=71.0),
    },
}

vlms    = list(cross_model_data.keys())
methods = ["Regular", "VCD", "ICD", "TAVCD", "LGVCD"]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# CHAIRs across models
for method in methods:
    vals = [cross_model_data[vlm].get(method, {}).get("CHAIRs", None) for vlm in vlms]
    vals_plot = [v for v in vals]  # keep None for gaps
    color = METHOD_COLORS.get(method, "#888888")
    xs = [i for i, v in enumerate(vals_plot) if v is not None]
    ys = [v for v in vals_plot if v is not None]
    axes[0].plot(xs, ys, marker="o", lw=2, label=method, color=color)

axes[0].set_xticks(range(len(vlms))); axes[0].set_xticklabels(vlms, rotation=15, ha="right")
axes[0].set_ylabel("CHAIRs (%) ↓"); axes[0].set_title("CHAIRs across models")
axes[0].legend(fontsize=9)

# Precision across models
for method in methods:
    vals = [cross_model_data[vlm].get(method, {}).get("Precision", None) for vlm in vlms]
    color = METHOD_COLORS.get(method, "#888888")
    xs = [i for i, v in enumerate(vals) if v is not None]
    ys = [v for v in vals if v is not None]
    axes[1].plot(xs, ys, marker="o", lw=2, label=method, color=color)

axes[1].set_xticks(range(len(vlms))); axes[1].set_xticklabels(vlms, rotation=15, ha="right")
axes[1].set_ylabel("Precision (%) ↑"); axes[1].set_title("Precision across models")
axes[1].legend(fontsize=9)

plt.suptitle("Cross-model comparison — CHAIRStrict, n=500", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.show()
""".strip()


def chair_nb() -> dict:
    global _id
    _id = count(1)
    cells = [
        md("# CHAIR Evaluation — Multi-method Comparison",
           "",
           "So sánh các phương pháp giảm hallucination trên VLM bằng CHAIRStrict metric.",
           "",
           "**Methods:** Regular · VCD · ICD · MaskCD · TAVCD · LGVCD",
           "",
           "**Hai chế độ:**",
           "- **Từ file JSONL**: trỏ đường dẫn trong `CAPTION_FILES` → tự chạy CHAIR",
           "- **Từ kết quả sẵn**: điền vào `PRELOADED` → dùng số đã có từ báo cáo"),

        md("## 0. Setup"),
        code(CHAIR_SETUP),

        md("## 1. Configuration",
           "",
           "Chỉnh `CAPTION_FILES` (nếu có file để chạy) hoặc `PRELOADED` (kết quả thủ công)."),
        code(CHAIR_CONFIG),

        md("## 2. Load CHAIR Evaluator"),
        code(CHAIR_RUN),

        md("## 3. Run CHAIR Evaluation"),
        code(CHAIR_EVAL),

        md("## 4. Results Table"),
        code(CHAIR_TABLE),

        md("## 5. Bar Charts — CHAIRs / CHAIRi / Recall / Precision"),
        code(CHAIR_BARS),

        md("## 6. Delta Chart (vs Regular)"),
        code(CHAIR_DELTA),

        md("## 7. Radar Chart — Method Profile"),
        code(CHAIR_RADAR),

        md("## 8. Per-image Hallucination Examples",
           "",
           "*(Chỉ available khi chạy từ JSONL file thực sự)*"),
        code(CHAIR_EXAMPLES),

        md("## 9. Cross-model Comparison",
           "",
           "Tổng hợp kết quả từ `reports/baseline_comparison.md` — line chart theo VLM."),
        code(CHAIR_MULTI_MODEL),

        md("## 10. Observations",
           "",
           "*(Điền nhận xét sau khi chạy)*",
           "",
           "- **Regular vs VCD/ICD/MaskCD**: CD cố định alpha thường không cải thiện, thậm chí kém hơn trên model thế hệ mới",
           "- **LGVCD vs TAVCD**: cả hai adaptive approach đều tốt hơn VCD cố định trên Qwen-VL-Chat",
           "- **LGVCD cross-model**: cải thiện tỷ lệ thuận với gate F1 — Qwen2.5 > Qwen2 > InternVL2",
           "- **MaskCD**: CHAIRs tăng mạnh do caption dài hơn (+21 tokens) → nhiều cơ hội hallucinate"),
    ]
    return nb(cells)


# ── Write notebooks ───────────────────────────────────────────────────────────

OUT = Path(__file__).resolve().parents[1] / "notebooks"
OUT.mkdir(exist_ok=True)

notebooks = {
    "eval_blip2_opt.ipynb":  per_model_nb("blip2_opt",  "BLIP-2 OPT"),
    "eval_moondream2.ipynb": per_model_nb("moondream2", "moondream2"),
    "eval_compare.ipynb":    compare_nb(),
    "eval_chair_methods.ipynb": chair_nb(),
}

for fname, content in notebooks.items():
    path = OUT / fname
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Written: {path}")

print("Done.")
