#!/usr/bin/env python3
"""Step 3: grid-search alpha_target labels (streams logit JSONL)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from transformers import AutoTokenizer

from analysis.lib.logit_iter import iter_logit_samples
from src.artifact_stamp import stamp_artifact
from src.labeling import label_row_for_step
from src.onset import load_chair_evaluator

DEFAULT_LOGITS = (
    _ROOT
    / "data"
    / "runs"
    / "val5000_merged"
    / "logits"
    / "vcd_step_logits_val5000_alpha050.jsonl"
)
DEFAULT_ONSETS = _ROOT / "data" / "onsets.parquet"
DEFAULT_OUT = _ROOT / "data" / "labels.parquet"
DEFAULT_MODEL = "Qwen/Qwen-VL-Chat"
MAG_ALPHA_GRID = (
    -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2,
    -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
     0.2,  0.4,  0.6,  0.8,  1.0,  1.2,  1.4,  1.6,  1.8,  2.0,
     2.2,  2.4,  2.6,  2.8,  3.0,  3.2,  3.4,  3.6,  3.8,  4.0,
)
MAG_CLASS_MAP = {float(a): i for i, a in enumerate(MAG_ALPHA_GRID)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--logits", type=Path, default=DEFAULT_LOGITS)
    p.add_argument("--onsets", type=Path, default=DEFAULT_ONSETS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL)
    p.add_argument("--coco-path", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=_ROOT / "data" / "chair_cache.pkl")
    p.add_argument("--max-samples", type=int, default=0)
    args = p.parse_args()

    if not args.logits.is_file() or not args.onsets.is_file():
        print("FAIL: missing logits or onsets", file=sys.stderr)
        return 1

    onset_df = pd.read_parquet(args.onsets)
    onset_map = {
        (int(r.question_id), int(r.step_index)): (
            str(r.step_type),
            bool(r.chair_hallu),
        )
        for r in onset_df.itertuples(index=False)
    }

    chair = load_chair_evaluator(args.coco_path, args.cache)
    print(f"loading tokenizer {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    rows: list[dict] = []
    n_samples = 0
    for qid, steps in iter_logit_samples(args.logits):
        if args.max_samples and n_samples >= args.max_samples:
            break
        gt_objects = set(chair.imid_to_objects.get(int(qid), set()))
        for step_idx, step in enumerate(steps):
            key = (int(qid), int(step_idx))
            meta = onset_map.get(key)
            if meta is None:
                continue
            step_type, chair_hallu = meta
            lab = label_row_for_step(
                step,
                step_type=step_type,
                chair_hallu=chair_hallu,
                gt_objects=gt_objects,
                chair=chair,
                tokenizer=tokenizer,
            )
            rows.append(
                {
                    "question_id": int(qid),
                    "step_index": int(step_idx),
                    "step_type": step_type,
                    "chair_hallu": chair_hallu,
                    **lab,
                }
            )
        n_samples += 1
        if n_samples % 500 == 0:
            print(f"labeled {n_samples} samples, rows={len(rows):,}")

    df = pd.DataFrame(rows)
    # Multi-task labels for gate + magnitude.
    is_onset = df["step_type"] == "object_onset"
    has_alpha = df["alpha_target"].notna()
    nonzero_alpha = has_alpha & (df["alpha_target"] != 0.0)
    df["gate_label"] = pd.NA
    df.loc[is_onset, "gate_label"] = 0
    df.loc[is_onset & nonzero_alpha, "gate_label"] = 1
    df["has_magnitude_label"] = (is_onset & nonzero_alpha).astype(bool)
    df["alpha_class"] = -1
    cls_vals = df.loc[df["has_magnitude_label"], "alpha_target"].map(MAG_CLASS_MAP)
    if cls_vals.isna().any():
        bad = int(cls_vals.isna().sum())
        print(f"WARN: {bad} rows have non-grid alpha_target; kept as alpha_class=-1")
    df.loc[df["has_magnitude_label"], "alpha_class"] = cls_vals.fillna(-1).astype(int)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    trainable = (df["loss_weight"] > 0) & (df["alpha_target"].notna())
    print(f"=== wrote {args.out} ===")
    print(f"rows={len(df):,} trainable={int(trainable.sum()):,}")
    print(df.loc[trainable, "alpha_target"].describe())
    if "label_status" in df.columns:
        print("\nlabel_status:")
        print(df["label_status"].value_counts(dropna=False).to_string())
    if "feasible_alpha_count" in df.columns:
        ambiguous = (df["feasible_alpha_count"] > 1).sum()
        print(f"\nambiguous_multi_feasible steps: {int(ambiguous):,}")
    if "gate_label" in df.columns:
        g = df[df["gate_label"].notna()]
        print("\n=== gate label (object_onset only) ===")
        print(g["gate_label"].value_counts(dropna=False).to_string())
        print(
            f"gate positives ratio: {100.0 * (g['gate_label'].astype(int) == 1).mean():.2f}%"
        )
    if "has_magnitude_label" in df.columns:
        m = df[df["has_magnitude_label"]]
        print(f"\n=== magnitude labels ===\nrows={len(m):,}")
        if len(m):
            print(m["alpha_class"].value_counts().sort_index().to_string())

    meta = stamp_artifact(
        args.out,
        script="scripts/build_labels.py",
        code_files=[
            _ROOT / "scripts" / "build_labels.py",
            _ROOT / "src" / "labeling.py",
            _ROOT / "src" / "support.py",
            _ROOT / "src" / "onset.py",
        ],
        input_files=[args.logits, args.onsets],
        extra={
            "rows": int(len(df)),
            "trainable_rows": int(trainable.sum()),
            "mag_alpha_grid": list(MAG_ALPHA_GRID),
        },
    )
    print(f"meta: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
