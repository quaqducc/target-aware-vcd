"""Training loop for LGVCD gate + magnitude MLP.

Losses:
  gate    — focal BCE on object-onset steps (gate_label ∈ {0, 1})
  magnitude — CrossEntropy on steps with alpha label (alpha_class ∈ [0, 9])
  hallu (opt.) — additional BCE on chair_hallu label for onset steps

Checkpoint format is compatible with methods/lgvcd/model.load_checkpoint().
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


MAG_ALPHA_GRID: tuple[float, ...] = (
    -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2,
    -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
     0.2,  0.4,  0.6,  0.8,  1.0,  1.2,  1.4,  1.6,  1.8,  2.0,
     2.2,  2.4,  2.6,  2.8,  3.0,  3.2,  3.4,  3.6,  3.8,  4.0,
)


@dataclass
class TrainConfig:
    variant: str = "gate_multitask_cls"
    model_arch: str = "shared"          # "shared" | "split" (split not yet implemented)
    mag_objective: str = "classification"
    epochs: int = 10
    batch_size: int = 512
    lambda_mag: float = 1.0
    lambda_hallu: float = 0.0
    hallu_pos_weight: float = 1.0
    focal_gamma: float = 2.0
    focal_alpha_pos: float = 0.95
    focal_pos_weight: float = 1.0
    mag_label_smoothing: float = 0.1
    mag_soft_labels: bool = False
    mag_soft_tau: float = 0.5
    use_mag_weighted_sampler: bool = False
    mag_sampler_power: float = 1.0
    early_stopping_patience: int = 0   # 0 = disabled
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_run_name: str = "lgvcd"


def _focal_loss(
    logits,
    targets,
    valid_mask,
    *,
    gamma: float,
    alpha_pos: float,
):
    """Focal BCE over the valid (non-masked) entries."""
    import torch
    import torch.nn.functional as F

    if not valid_mask.any():
        return torch.tensor(0.0, device=logits.device)

    vl = logits[valid_mask]
    vt = targets[valid_mask].float()
    bce = F.binary_cross_entropy_with_logits(vl, vt, reduction="none")
    p = torch.sigmoid(vl)
    pt = torch.where(vt == 1, p, 1.0 - p)
    focal = (1.0 - pt) ** gamma
    alpha = torch.where(vt == 1, torch.full_like(vt, alpha_pos), torch.full_like(vt, 1.0 - alpha_pos))
    return (focal * alpha * bce).mean()


def train_model(
    features_path: Path,
    labels_path: Path,
    stats_path: Path,
    ckpt_path: Path,
    cfg: TrainConfig,
    *,
    dataset_path: Path | None = None,
) -> str:
    """Train and save best checkpoint.  Returns a one-line summary string.

    If dataset_path is given, load the pre-merged dataset.parquet produced by
    build_dataset.py (skips the features+labels merge step).  Otherwise falls
    back to the legacy two-file approach (features_path + labels_path).
    """
    import torch
    import torch.nn as nn
    import pandas as pd
    from torch.utils.data import DataLoader, TensorDataset

    from src.features import FEATURE_COLUMNS
    from methods.lgvcd.model import AlphaGateMagnitudeClassifier

    Z_COLUMNS = [f"{c}_z" for c in FEATURE_COLUMNS]
    N_MAG = len(MAG_ALPHA_GRID)

    # ── Load ──────────────────────────────────────────────────────────────────
    if dataset_path is not None and Path(dataset_path).is_file():
        df = pd.read_parquet(dataset_path)
    else:
        feat_df = pd.read_parquet(features_path)
        lab_df = pd.read_parquet(labels_path)
        df = feat_df.merge(lab_df, on=["question_id", "step_index"], how="inner")

    # Missing columns get safe defaults
    if "gate_label" not in df.columns:
        df["gate_label"] = float("nan")
    if "alpha_class" not in df.columns:
        df["alpha_class"] = -1
    if "chair_hallu" not in df.columns:
        df["chair_hallu"] = False

    # ── Splits ───────────────────────────────────────────────────────────────
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    if val_df.empty:
        # fall back to test split if no val
        val_df = df[df["split"] == "test"].copy()

    def _build(d: pd.DataFrame):
        X = torch.tensor(d[Z_COLUMNS].fillna(0.0).values, dtype=torch.float32)
        gate = torch.tensor(
            d["gate_label"].fillna(-1).astype(float).values, dtype=torch.long
        )
        mag = torch.tensor(
            d["alpha_class"].fillna(-1).astype(float).values, dtype=torch.long
        )
        hallu = torch.tensor(
            d["chair_hallu"].fillna(False).astype(float).values, dtype=torch.float32
        )
        return X, gate, mag, hallu

    X_tr, gate_tr, mag_tr, hallu_tr = _build(train_df)
    X_va, gate_va, mag_va, hallu_va = _build(val_df)

    # ── Model ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlphaGateMagnitudeClassifier(
        in_dim=len(Z_COLUMNS),
        n_mag_classes=N_MAG,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-5
    )
    mag_crit = nn.CrossEntropyLoss(
        label_smoothing=cfg.mag_label_smoothing, ignore_index=-1
    )
    hallu_crit = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(cfg.hallu_pos_weight, device=device)
    )

    # ── Optional wandb ───────────────────────────────────────────────────────
    _wandb = None
    if cfg.wandb_project:
        try:
            import wandb
            _wandb = wandb
            _wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                name=cfg.wandb_run_name,
                config=cfg.__dict__,
            )
        except Exception:
            _wandb = None

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    best_state: dict | None = None
    no_improve_count: int = 0

    train_ds = TensorDataset(X_tr, gate_tr, mag_tr, hallu_tr)
    val_ds = TensorDataset(X_va, gate_va, mag_va, hallu_va)

    for epoch in range(cfg.epochs):
        model.train()
        loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
        running_loss = 0.0
        n_batches = 0

        for X_b, g_b, m_b, h_b in loader:
            X_b, g_b, m_b, h_b = (
                X_b.to(device), g_b.to(device), m_b.to(device), h_b.to(device)
            )
            gate_logit, mag_logits = model(X_b)

            valid_gate = g_b >= 0
            loss_gate = _focal_loss(
                gate_logit, g_b, valid_gate,
                gamma=cfg.focal_gamma, alpha_pos=cfg.focal_alpha_pos
            )
            loss_mag = cfg.lambda_mag * mag_crit(mag_logits, m_b)
            loss = loss_gate + loss_mag

            if cfg.lambda_hallu > 0:
                onset_mask = g_b >= 0
                if onset_mask.any():
                    # hallu auxiliary head uses gate logit (binary signal)
                    loss_hallu = cfg.lambda_hallu * hallu_crit(
                        gate_logit[onset_mask], h_b[onset_mask]
                    )
                    loss = loss + loss_hallu

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # ── Validation ──────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False)
            val_gate_loss = val_mag_loss = 0.0
            nb = 0
            for X_b, g_b, m_b, h_b in val_loader:
                X_b, g_b, m_b = X_b.to(device), g_b.to(device), m_b.to(device)
                gl, ml = model(X_b)
                vm = g_b >= 0
                val_gate_loss += float(
                    _focal_loss(gl, g_b, vm, gamma=cfg.focal_gamma, alpha_pos=cfg.focal_alpha_pos).item()
                )
                val_mag_loss += float(mag_crit(ml, m_b).item())
                nb += 1
            val_loss = val_gate_loss / max(nb, 1) + cfg.lambda_mag * val_mag_loss / max(nb, 1)

        train_avg = running_loss / max(n_batches, 1)
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1

        stop_marker = " *" if improved else (
            f"  [no improve {no_improve_count}/{cfg.early_stopping_patience}]"
            if cfg.early_stopping_patience > 0 else ""
        )
        print(
            f"epoch {epoch+1:>3}/{cfg.epochs}  "
            f"train={train_avg:.4f}  val={val_loss:.4f}{stop_marker}"
        )
        if _wandb:
            _wandb.log({"train_loss": train_avg, "val_loss": val_loss, "epoch": epoch + 1})

        if cfg.early_stopping_patience > 0 and no_improve_count >= cfg.early_stopping_patience:
            print(f"early stopping at epoch {epoch+1} (patience={cfg.early_stopping_patience})")
            break

    if _wandb:
        _wandb.finish()

    # ── Save checkpoint ──────────────────────────────────────────────────────
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state or {k: v.cpu() for k, v in model.state_dict().items()},
            "z_columns": Z_COLUMNS,
            "mag_objective": cfg.mag_objective,
            "mag_alpha_grid": MAG_ALPHA_GRID,
            "variant": cfg.variant,
            "model_arch": cfg.model_arch,
            "best_val_loss": float(best_val_loss),
        },
        ckpt_path,
    )
    return f"best_val_loss={best_val_loss:.4f}  ckpt={ckpt_path}"
