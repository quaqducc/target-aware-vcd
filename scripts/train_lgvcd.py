#!/usr/bin/env python3
"""Step 4: train MLP variant A and/or B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.train import TrainConfig, train_model

DEFAULT_FEATURES = _ROOT / "data" / "features.parquet"
DEFAULT_LABELS = _ROOT / "data" / "labels.parquet"
DEFAULT_STATS = _ROOT / "data" / "feature_stats.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-arch", choices=("shared", "split"), default="shared")
    p.add_argument("--mag-objective", choices=("classification", "regression"), default="classification")
    p.add_argument("--dataset", type=Path, default=None,
                   help="Merged dataset.parquet from build_dataset.py (preferred). "
                        "If given, --features/--labels/--stats are ignored.")
    p.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    p.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lambda-mag", type=float, default=1.0)
    p.add_argument("--lambda-hallu", type=float, default=0.0)
    p.add_argument("--hallu-pos-weight", type=float, default=1.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--focal-alpha-pos", type=float, default=0.95)
    p.add_argument("--focal-pos-weight", type=float, default=1.0)
    p.add_argument("--mag-label-smoothing", type=float, default=0.1)
    p.add_argument("--mag-soft-labels", action="store_true", default=False)
    p.add_argument("--mag-soft-tau", type=float, default=0.5)
    p.add_argument("--use-mag-weighted-sampler", action="store_true", default=False)
    p.add_argument("--mag-sampler-power", type=float, default=1.0)
    p.add_argument("--out-ckpt", type=Path, default=None)
    p.add_argument("--patience", type=int, default=10,
                   help="Early stopping patience (epochs without improvement). 0=disabled.")
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-run-prefix", type=str, default="adaptive-alpha")
    args = p.parse_args()

    if args.out_ckpt is not None:
        ckpt = args.out_ckpt
    else:
        suffix = "cls" if args.mag_objective == "classification" else "reg"
        arch = "split" if args.model_arch == "split" else "shared"
        ckpt = _ROOT / "checkpoints" / "ablations" / f"{suffix}_{arch}" / "best.pt"
    variant = "gate_multitask_cls" if args.mag_objective == "classification" else "gate_multitask_reg"
    cfg = TrainConfig(
        variant=variant,
        model_arch=args.model_arch,
        mag_objective=args.mag_objective,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        batch_size=args.batch_size,
        lambda_mag=args.lambda_mag,
        lambda_hallu=args.lambda_hallu,
        hallu_pos_weight=args.hallu_pos_weight,
        focal_gamma=args.focal_gamma,
        focal_alpha_pos=args.focal_alpha_pos,
        focal_pos_weight=args.focal_pos_weight,
        mag_label_smoothing=args.mag_label_smoothing,
        mag_soft_labels=args.mag_soft_labels,
        mag_soft_tau=args.mag_soft_tau,
        use_mag_weighted_sampler=args.use_mag_weighted_sampler,
        mag_sampler_power=args.mag_sampler_power,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=f"{args.wandb_run_prefix}-{variant}-{args.model_arch}",
    )
    print(f"=== training {variant}/{args.model_arch} -> {ckpt} ===")
    summary = train_model(
        args.features, args.labels, args.stats, ckpt, cfg,
        dataset_path=args.dataset,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
