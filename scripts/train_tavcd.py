"""
train_tavcd.py — Train TAVCD AlphaMLP sign head on LLaVA step-logit labels.

Compares four class-imbalance handling strategies on the same train/val/test split:
  plain    — vanilla CrossEntropyLoss
  weighted — CrossEntropyLoss with inverse-frequency class weights
  sampler  — WeightedRandomSampler + plain CE
  focal    — multiclass focal loss (gamma=2)

Best checkpoint per experiment saved to:
  checkpoints/llava/tavcd/<experiment>_best.pt

Usage (from own-method/):
  python scripts/train_tavcd.py --data data/llava/tavcd_dataset.parquet
  python scripts/train_tavcd.py --data data/llava/tavcd_dataset.parquet \\
      --experiment weighted --epochs 60 --lr 1e-3
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd


# ── Reproducibility ───────────────────────────────────────────────────────────

SEED = 42


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Model (mirrors tavcd_core._AlphaMLP) ─────────────────────────────────────

class AlphaMLP(nn.Module):
    def __init__(self, topk: int = 32, input_dim: int | None = None):
        super().__init__()
        if input_dim is None:
            input_dim = 3 * topk + 11
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.sign_head  = nn.Linear(32, 3)
        self.scale_head = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.sign_head(h), self.scale_head(h)


# ── Multiclass Focal Loss ──────────────────────────────────────────────────────

def focal_loss_mc(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiclass focal loss (Lin et al. 2017 extended to N classes)."""
    log_p = F.log_softmax(logits, dim=-1)          # [B, C]
    p     = log_p.exp()                             # [B, C]
    p_t   = p.gather(1, targets.unsqueeze(1)).squeeze(1)   # [B]
    log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
    focal_w = (1.0 - p_t).pow(gamma)
    loss = -focal_w * log_p_t
    if weight is not None:
        w_t = weight[targets]
        loss = loss * w_t
    return loss.mean()


# ── Data split (image-level, stratified on non-neutral) ───────────────────────

def _build_splits(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Image-level split to prevent leakage.
    Stratify so non-neutral images are proportionally distributed.
    """
    rng = np.random.default_rng(seed)

    non_neu_imgs = sorted(df[df["label"] != 1]["image_id"].unique())
    neu_imgs     = sorted(set(df["image_id"].unique()) - set(non_neu_imgs))

    def _split_list(lst: list, val_f: float, test_f: float) -> Tuple[list, list, list]:
        lst = list(rng.permutation(lst))
        n   = len(lst)
        n_test = max(1, round(n * test_f))
        n_val  = max(1, round(n * val_f))
        return lst[n_test + n_val:], lst[n_test:n_test + n_val], lst[:n_test]

    tr_nn, va_nn, te_nn = _split_list(non_neu_imgs, val_frac, test_frac)
    tr_ne, va_ne, te_ne = _split_list(neu_imgs,     val_frac, test_frac)

    tr_imgs = set(tr_nn + tr_ne)
    va_imgs = set(va_nn + va_ne)
    te_imgs = set(te_nn + te_ne)

    train_df = df[df["image_id"].isin(tr_imgs)].copy()
    val_df   = df[df["image_id"].isin(va_imgs)].copy()
    test_df  = df[df["image_id"].isin(te_imgs)].copy()
    return train_df, val_df, test_df


def _to_tensors(
    df: pd.DataFrame,
) -> Tuple[torch.Tensor, torch.Tensor]:
    X = torch.tensor(
        np.stack(df["feature_vec"].values).astype(np.float32), dtype=torch.float32
    )
    y = torch.tensor(df["label"].values.astype(np.int64), dtype=torch.long)
    return X, y




# ── Metrics ───────────────────────────────────────────────────────────────────

def _metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    acc = (preds == targets).float().mean().item()
    m: Dict[str, float] = {"acc": acc}
    for cls, name in [(0, "flip"), (1, "neutral"), (2, "keep")]:
        mask = targets == cls
        if mask.sum() == 0:
            m[f"recall_{name}"] = float("nan")
        else:
            m[f"recall_{name}"] = (preds[mask] == cls).float().mean().item()
    rf = m["recall_flip"]
    rk = m["recall_keep"]
    if rf > 0 and rk > 0:
        m["balance"] = 2 * rf * rk / (rf + rk)
    else:
        m["balance"] = 0.0
    return m


# ── Training config dataclasses ───────────────────────────────────────────────

@dataclass
class DataSplit:
    X_tr: torch.Tensor
    y_tr: torch.Tensor
    X_va: torch.Tensor
    y_va: torch.Tensor
    X_te: torch.Tensor
    y_te: torch.Tensor


@dataclass
class TrainConfig:
    topk: int = 32
    epochs: int = 80
    lr: float = 1e-3
    batch_size: int = 256
    patience: int = 15
    gamma_focal: float = 2.0
    device: str = "cpu"
    out_dir: Optional[Path] = None


# ── Training loop ─────────────────────────────────────────────────────────────

def _train_one(
    experiment: str,
    split: DataSplit,
    cfg: TrainConfig,
) -> Dict[str, float]:
    _seed_all(SEED)

    model = AlphaMLP(topk=cfg.topk, input_dim=split.X_tr.shape[1]).to(cfg.device)
    opt   = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)

    # ── class weights ─────────────────────────────────────────────────────────
    counts = torch.bincount(split.y_tr, minlength=3).float()
    cw = (split.y_tr.shape[0] / (3.0 * counts.clamp_min(1))).to(cfg.device)

    # ── sampler ───────────────────────────────────────────────────────────────
    if experiment == "sampler":
        sample_w = (1.0 / counts.clamp_min(1))[split.y_tr].numpy().astype(np.float64)
        sample_w = sample_w / sample_w.sum()
        sampler  = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w).double(),
            num_samples=len(split.y_tr),
            replacement=True,
        )
        loader = DataLoader(
            TensorDataset(split.X_tr, split.y_tr), batch_size=cfg.batch_size, sampler=sampler
        )
    else:
        loader = DataLoader(
            TensorDataset(split.X_tr, split.y_tr), batch_size=cfg.batch_size, shuffle=True
        )

    def _loss_fn(logits, targets):
        if experiment == "plain" or experiment == "sampler":
            return F.cross_entropy(logits, targets)
        elif experiment == "weighted":
            return F.cross_entropy(logits, targets, weight=cw)
        elif experiment == "focal":
            return focal_loss_mc(logits, targets, gamma=cfg.gamma_focal)
        elif experiment == "focal_weighted":
            return focal_loss_mc(logits, targets, gamma=cfg.gamma_focal, weight=cw)
        else:
            raise ValueError(f"Unknown experiment: {experiment}")

    best_balance = -1.0
    best_state   = None
    stale        = 0
    log_rows: List[Dict] = []

    for epoch in range(cfg.epochs):
        model.train()
        tr_loss = 0.0
        n_batch = 0
        for xb, yb in loader:
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            opt.zero_grad()
            sign_logits, _ = model(xb)
            loss = _loss_fn(sign_logits, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
            n_batch  += 1
        sched.step()

        # ── validation ────────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            xv, yv = split.X_va.to(cfg.device), split.y_va.to(cfg.device)
            sl_va, _ = model(xv)
            va_loss = _loss_fn(sl_va, yv).item()
            va_preds = sl_va.argmax(-1).cpu()
        va_m = _metrics(va_preds, split.y_va)

        log_rows.append({
            "epoch": epoch,
            "tr_loss": tr_loss / max(n_batch, 1),
            "va_loss": va_loss,
            **{f"va_{k}": v for k, v in va_m.items()},
        })

        bal = va_m["balance"]
        if bal > best_balance:
            best_balance = bal
            best_state   = {k: v.cpu() for k, v in model.state_dict().items()}
            stale        = 0
            if epoch % 10 == 0 or bal > 0.5:
                print(f"  [{experiment}] epoch {epoch:3d}  va_balance={bal:.4f}  "
                      f"recall_flip={va_m['recall_flip']:.3f}  "
                      f"recall_keep={va_m['recall_keep']:.3f}  *")
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"  [{experiment}] early stop at epoch {epoch}  "
                      f"best_balance={best_balance:.4f}")
                break

    # ── test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        sl_te, _ = model(split.X_te.to(cfg.device))
        te_preds = sl_te.cpu().argmax(-1)
    te_m = _metrics(te_preds, split.y_te)

    print(f"\n  [{experiment}] TEST  acc={te_m['acc']:.4f}  "
          f"recall_flip={te_m['recall_flip']:.4f}  "
          f"recall_neutral={te_m['recall_neutral']:.4f}  "
          f"recall_keep={te_m['recall_keep']:.4f}  "
          f"balance={te_m['balance']:.4f}")

    # ── save checkpoint ───────────────────────────────────────────────────────
    if cfg.out_dir is not None:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = cfg.out_dir / f"{experiment}_best.pt"
        torch.save({
            "epoch":       _best_epoch(log_rows),
            "model_state": best_state,
            "val_balance": best_balance,
            "topk":        cfg.topk,
            "input_dim":   split.X_tr.shape[1],
            "experiment":  experiment,
            "log":         log_rows,
        }, ckpt_path)
        print(f"  saved -> {ckpt_path}")

    result = {"experiment": experiment, "val_balance": best_balance}
    result.update({f"te_{k}": v for k, v in te_m.items()})
    return result


def _best_epoch(log_rows: List[Dict]) -> int:
    return max(range(len(log_rows)), key=lambda i: log_rows[i]["va_balance"])


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train TAVCD sign MLP with imbalance experiments")
    p.add_argument("--data",       default="data/llava/tavcd_dataset.parquet",
                   help="Parquet dataset from relabel_llava_tavcd.py")
    p.add_argument("--out-dir",    default="checkpoints/llava/tavcd",
                   help="Directory to save per-experiment checkpoints")
    p.add_argument("--experiment", default="all",
                   choices=["plain", "weighted", "sampler", "focal", "focal_weighted", "all"],
                   help="Which experiment to run (default: all)")
    p.add_argument("--topk",       type=int,   default=32)
    p.add_argument("--epochs",     type=int,   default=80)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--batch-size", type=int,   default=256)
    p.add_argument("--patience",   type=int,   default=15)
    p.add_argument("--gamma",      type=float, default=2.0,
                   help="Focal loss gamma (for focal/focal_weighted)")
    p.add_argument("--val-frac",   type=float, default=0.15)
    p.add_argument("--test-frac",  type=float, default=0.15)
    p.add_argument("--oversample-minority", action="store_true", default=False,
                   help="Oversample flip/keep to match neutral count in training set")
    p.add_argument("--device",     default="cpu",
                   help="cpu or cuda")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    _seed_all(SEED)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_parquet(Path(_REPO_ROOT) / args.data)
    print(f"Loaded {len(df):,} rows | "
          f"flip={int((df['label']==0).sum())}  "
          f"neutral={int((df['label']==1).sum())}  "
          f"keep={int((df['label']==2).sum())}")

    train_df, val_df, test_df = _build_splits(
        df, val_frac=args.val_frac, test_frac=args.test_frac
    )
    print(f"Split -> train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    for split_name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        lc = sdf["label"].value_counts().sort_index().to_dict()
        print(f"  {split_name}: flip={lc.get(0,0)}  neutral={lc.get(1,0)}  keep={lc.get(2,0)}")

    if args.oversample_minority:
        rng_os = np.random.default_rng(SEED)
        max_count = train_df["label"].value_counts().max()
        parts = [train_df]
        for cls in [0, 2]:
            cls_rows = train_df[train_df["label"] == cls]
            if len(cls_rows) == 0:
                continue
            n_repeat = max_count - len(cls_rows)
            if n_repeat > 0:
                extra = cls_rows.sample(n=n_repeat, replace=True, random_state=int(rng_os.integers(1e6)))
                parts.append(extra)
        train_df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
        lc2 = train_df["label"].value_counts().sort_index().to_dict()
        print(f"  [oversample] train after: flip={lc2.get(0,0)}  neutral={lc2.get(1,0)}  keep={lc2.get(2,0)}")

    X_tr, y_tr = _to_tensors(train_df)
    X_va, y_va = _to_tensors(val_df)
    X_te, y_te = _to_tensors(test_df)

    split = DataSplit(X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, X_te=X_te, y_te=y_te)
    train_cfg = TrainConfig(
        topk=args.topk,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        patience=args.patience,
        gamma_focal=args.gamma,
        device=args.device,
        out_dir=Path(_REPO_ROOT) / args.out_dir,
    )

    experiments = (
        ["plain", "weighted", "sampler", "focal", "focal_weighted"]
        if args.experiment == "all"
        else [args.experiment]
    )

    # ── Run experiments ───────────────────────────────────────────────────────
    results: List[Dict] = []
    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"Experiment: {exp}")
        print(f"{'='*60}")
        r = _train_one(exp, split, train_cfg)
        results.append(r)

    # ── Comparison table ──────────────────────────────────────────────────────
    if len(results) > 1:
        print(f"\n{'='*60}")
        print("COMPARISON TABLE")
        print(f"{'='*60}")
        hdr = f"{'Experiment':<18}  {'val_bal':>7}  {'te_acc':>6}  "
        hdr += f"{'te_flip':>7}  {'te_neutral':>10}  {'te_keep':>7}  {'te_bal':>7}"
        print(hdr)
        print("-" * len(hdr))
        for r in sorted(results, key=lambda x: -x["te_balance"]):
            rf  = r.get("te_recall_flip",    float("nan"))
            rn  = r.get("te_recall_neutral", float("nan"))
            rk  = r.get("te_recall_keep",    float("nan"))
            bal = r.get("te_balance",        float("nan"))
            vb  = r.get("val_balance",       float("nan"))
            acc = r.get("te_acc",            float("nan"))
            print(f"{r['experiment']:<18}  {vb:7.4f}  {acc:6.4f}  "
                  f"{rf:7.4f}  {rn:10.4f}  {rk:7.4f}  {bal:7.4f}")


if __name__ == "__main__":
    main()
