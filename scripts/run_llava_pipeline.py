#!/usr/bin/env python3
"""End-to-end LGVCD training pipeline for LLaVA-1.5-7B logit file.

Reads the flat JSONL (no sample_start markers) produced by the old LLaVA
logit notebook, then runs:
  1. Onset marking (object_onset / non_object per step)
  2. Oracle alpha labeling (grid search over MAG_ALPHA_GRID)
  3. Feature extraction (10 features per step)
  4. Dataset assembly with stratified non-onset sampling
  5. Feature stats (Welford on train split)
  6. Write dataset.parquet + feature_stats.json

Usage:
    python scripts/run_llava_pipeline.py \\
        --logit-file "D:/HUST/Thesis/VCD/Logit Logs Ver 2/llava_vcd_logits.jsonl" \\
        --coco-path "D:/HUST/Thesis/VCD/Final Repo/eval_instances" \\
        --out-dir   "D:/HUST/Thesis/VCD/Final Repo/data/llava"
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from analysis.lib.logit_iter import iter_logit_samples_flat
from src.features import (
    FEATURE_COLUMNS,
    OnlineTrainStats,
    _qid_to_split,
    iter_sample_feature_rows,
    save_feature_stats,
    zscore_row,
)
from src.labeling import label_row_for_step
from src.onset import label_steps_for_caption, labels_to_rows, load_chair_evaluator

NON_ONSET_RATIO = 3
SPLIT_SEED = 42
BATCH_SIZE = 20_000


def _make_schema() -> pa.Schema:
    fields = [
        ("question_id",         pa.int64()),
        ("step_index",          pa.int64()),
        ("chosen_token_id",     pa.int64()),
        ("n_steps",             pa.int64()),
        ("cd_alpha",            pa.float64()),
        ("cd_beta",             pa.float64()),
        ("split",               pa.string()),
        ("step_type",           pa.string()),
        ("chair_hallu",         pa.bool_()),
        ("gate_label",          pa.int64()),
        ("alpha_class",         pa.int64()),
        ("alpha_target",        pa.float64()),
        ("has_magnitude_label", pa.bool_()),
        ("loss_weight",         pa.float64()),
    ]
    for col in FEATURE_COLUMNS:
        fields.append((col, pa.float64()))
        fields.append((f"{col}_z", pa.float64()))
    return pa.schema(fields)


MAG_ALPHA_GRID: tuple[float, ...] = (
    -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2,
    -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
     0.2,  0.4,  0.6,  0.8,  1.0,  1.2,  1.4,  1.6,  1.8,  2.0,
     2.2,  2.4,  2.6,  2.8,  3.0,  3.2,  3.4,  3.6,  3.8,  4.0,
)
MAG_CLASS_MAP = {float(a): i for i, a in enumerate(MAG_ALPHA_GRID)}


def run_pipeline(
    logit_path: Path,
    coco_path: Path,
    out_dir: Path,
    cache_path: Path,
    max_samples: int,
    seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "dataset.parquet"
    out_stats   = out_dir / "feature_stats.json"
    out_onsets  = out_dir / "onsets.parquet"
    out_labels  = out_dir / "labels.parquet"

    # ── Load CHAIR (train+val COCO) ───────────────────────────────────────────
    print("Loading CHAIR evaluator (train+val COCO)...")
    chair = load_chair_evaluator(coco_path, cache_path)
    print(f"  imid_to_objects covers {len(chair.imid_to_objects):,} images")

    # ── Pass 1: onset marking ─────────────────────────────────────────────────
    print("\n=== Pass 1: Mark object onsets ===")
    onset_rows: list[dict] = []
    n_onset_samples = 0

    for sample_idx, (qid, steps) in enumerate(
        tqdm(iter_logit_samples_flat(logit_path), desc="onsets")
    ):
        if max_samples and sample_idx >= max_samples:
            break
        # Space-join tokens so NLTK can parse individual words.
        # LLaVA tokenizer's single-token decode strips leading spaces, so
        # concatenating without separator produces unparseable "Theimagefea..."
        # text. Space-joining trades subword splits ("d ining") for NLTK
        # parsability; CHAIR's substring onset check still finds full-word tokens
        # like "table", "containers", "zebra" correctly.
        step_strs = [str(s.get("chosen_token_str") or "") for s in steps]
        caption = " ".join(step_strs)
        labels = label_steps_for_caption(caption, step_strs, chair, question_id=qid)
        onset_rows.extend(labels_to_rows(qid, labels))
        n_onset_samples += 1
        if n_onset_samples % 1000 == 0:
            print(f"  {n_onset_samples:,} samples, {len(onset_rows):,} step rows")

    onsets_df = pd.DataFrame(onset_rows)
    onsets_df.to_parquet(out_onsets, index=False)
    n_onset = int(onsets_df["is_object_onset"].sum())
    n_hallu = int(onsets_df.loc[onsets_df["is_object_onset"], "chair_hallu"].sum())
    print(f"Saved {out_onsets}")
    print(f"  samples={n_onset_samples:,}  steps={len(onsets_df):,}  onset={n_onset:,}  hallu={n_hallu:,}")

    # ── Pass 2: alpha labeling ────────────────────────────────────────────────
    print("\n=== Pass 2: Build alpha labels ===")
    onset_map: dict[tuple[int, int], tuple[str, bool]] = {
        (int(r.question_id), int(r.step_index)): (str(r.step_type), bool(r.chair_hallu))
        for r in onsets_df.itertuples(index=False)
    }

    label_rows: list[dict] = []
    n_label_samples = 0

    for sample_idx, (qid, steps) in enumerate(
        tqdm(iter_logit_samples_flat(logit_path), desc="labels")
    ):
        if max_samples and sample_idx >= max_samples:
            break
        gt_objects = set(chair.imid_to_objects.get(int(qid), set()))
        for step_idx, step in enumerate(steps):
            meta = onset_map.get((int(qid), step_idx))
            if meta is None:
                continue
            step_type, chair_hallu = meta
            lab = label_row_for_step(
                step,
                step_type=step_type,
                chair_hallu=chair_hallu,
                gt_objects=gt_objects,
                chair=chair,
                tokenizer=None,
            )
            label_rows.append({
                "question_id": int(qid),
                "step_index": step_idx,
                "step_type": step_type,
                "chair_hallu": chair_hallu,
                **lab,
            })
        n_label_samples += 1

    labels_df = pd.DataFrame(label_rows)

    is_onset = labels_df["step_type"] == "object_onset"
    has_alpha = labels_df["alpha_target"].notna()
    nonzero = has_alpha & (labels_df["alpha_target"] != 0.0)
    labels_df["gate_label"] = pd.NA
    labels_df.loc[is_onset, "gate_label"] = 0
    labels_df.loc[is_onset & nonzero, "gate_label"] = 1
    labels_df["has_magnitude_label"] = (is_onset & nonzero).astype(bool)
    labels_df["alpha_class"] = -1
    cls_vals = labels_df.loc[labels_df["has_magnitude_label"], "alpha_target"].map(MAG_CLASS_MAP)
    labels_df.loc[labels_df["has_magnitude_label"], "alpha_class"] = cls_vals.fillna(-1).astype(int)

    labels_df.to_parquet(out_labels, index=False)
    trainable = (labels_df["loss_weight"] > 0) & (labels_df["alpha_target"].notna())
    print(f"Saved {out_labels}")
    print(f"  rows={len(labels_df):,}  trainable={int(trainable.sum()):,}")

    # ── Build wanted set (stratified sampling) ────────────────────────────────
    print("\n=== Building stratified selection ===")
    rng = random.Random(seed)
    onset_by_qid: dict[int, list[int]] = {}
    non_onset_by_qid: dict[int, list[int]] = {}

    for qid_grp, grp in labels_df.groupby("question_id", sort=False):
        is_on = grp["step_type"] == "object_onset"
        onset_by_qid[int(qid_grp)]     = grp.loc[is_on,  "step_index"].tolist()
        non_onset_by_qid[int(qid_grp)] = grp.loc[~is_on, "step_index"].tolist()

    wanted: dict[int, set[int]] = {}
    for qid_k in onset_by_qid:
        n_on = len(onset_by_qid[qid_k])
        if n_on == 0:
            continue
        ni_all = non_onset_by_qid.get(qid_k, [])
        n_sample = min(len(ni_all), max(1, NON_ONSET_RATIO * n_on))
        sampled = rng.sample(ni_all, n_sample) if n_sample < len(ni_all) else ni_all
        wanted[qid_k] = set(onset_by_qid[qid_k]) | set(sampled)

    total_wanted = sum(len(v) for v in wanted.values())
    print(f"  {len(wanted):,} samples, {total_wanted:,} steps selected")

    # ── Flatten labels to lookup ──────────────────────────────────────────────
    onset_set_by_qid: dict[int, set[int]] = {
        qid_k: set(v) for qid_k, v in onset_by_qid.items()
    }
    label_lookup: dict[tuple[int, int], dict] = {}
    for row in labels_df.itertuples(index=False):
        qid_r = int(row.question_id)
        sidx  = int(row.step_index)
        at = row.alpha_target
        label_lookup[(qid_r, sidx)] = {
            "step_type":           str(row.step_type),
            "chair_hallu":         bool(row.chair_hallu),
            "gate_label":          int(row.gate_label) if pd.notna(row.gate_label) else -1,
            "alpha_class":         int(row.alpha_class) if pd.notna(row.alpha_class) else -1,
            "alpha_target":        float(at) if pd.notna(at) else float("nan"),
            "has_magnitude_label": bool(row.has_magnitude_label) if pd.notna(row.has_magnitude_label) else False,
            "loss_weight":         float(row.loss_weight) if pd.notna(row.loss_weight) else 0.0,
        }
    del labels_df

    # ── Pass 3: feature extraction + dataset assembly ─────────────────────────
    print("\n=== Pass 3: Feature extraction ===")
    all_rows: list[dict] = []
    seen_qids: set[int] = set()
    n_feat_samples = 0

    for sample_idx, (qid, steps) in enumerate(
        tqdm(iter_logit_samples_flat(logit_path), desc="features")
    ):
        if max_samples and sample_idx >= max_samples:
            break
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        qid_wanted = wanted.get(int(qid))
        if qid_wanted is None:
            continue

        onset_set = onset_set_by_qid.get(int(qid), set())

        for feat_row in iter_sample_feature_rows(qid, steps, split_seed=SPLIT_SEED):
            step_idx = int(feat_row["step_index"])
            if step_idx not in qid_wanted:
                continue
            lab = label_lookup.get((int(qid), step_idx))
            if lab is None:
                continue
            effective_gate = lab["gate_label"] if step_idx in onset_set else 0
            row = {**feat_row}
            row.update({
                "step_type":           lab["step_type"],
                "chair_hallu":         lab["chair_hallu"],
                "gate_label":          effective_gate,
                "alpha_class":         lab["alpha_class"],
                "alpha_target":        lab["alpha_target"],
                "has_magnitude_label": lab["has_magnitude_label"],
                "loss_weight":         lab["loss_weight"],
            })
            all_rows.append(row)

        n_feat_samples += 1
        if n_feat_samples % 1000 == 0:
            print(f"  {n_feat_samples:,} samples, {len(all_rows):,} rows")

    print(f"Collected {len(all_rows):,} rows from {n_feat_samples:,} samples")

    # ── Welford stats on train split ──────────────────────────────────────────
    print("\nComputing feature stats (train split)...")
    online = OnlineTrainStats()
    for row in all_rows:
        if row["split"] == "train":
            online.update_row(row)
    stats = online.finalize()
    save_feature_stats(stats, out_stats)
    print(f"  Saved {out_stats}  (n_train_steps={stats.n_train_steps:,})")

    # ── Write parquet ─────────────────────────────────────────────────────────
    print(f"Writing {out_parquet} ...")
    schema = _make_schema()
    tmp = out_parquet.with_suffix(".tmp.parquet")
    writer = pq.ParquetWriter(tmp, schema=schema)

    for i in range(0, len(all_rows), BATCH_SIZE):
        batch = all_rows[i: i + BATCH_SIZE]
        cols: dict[str, list] = {f.name: [] for f in schema}
        for r in batch:
            zrow = zscore_row(r, stats)
            cols["question_id"].append(int(r["question_id"]))
            cols["step_index"].append(int(r["step_index"]))
            cols["chosen_token_id"].append(int(r.get("chosen_token_id", -1)))
            cols["n_steps"].append(int(r["n_steps"]))
            cols["cd_alpha"].append(float(r.get("cd_alpha", 0.5)))
            cols["cd_beta"].append(float(r.get("cd_beta", 0.1)))
            cols["split"].append(str(r["split"]))
            cols["step_type"].append(str(r["step_type"]))
            cols["chair_hallu"].append(bool(r.get("chair_hallu", False)))
            cols["gate_label"].append(int(r["gate_label"]))
            cols["alpha_class"].append(int(r.get("alpha_class", -1)))
            at = r.get("alpha_target")
            cols["alpha_target"].append(
                float(at) if at is not None and not (isinstance(at, float) and math.isnan(at)) else float("nan")
            )
            cols["has_magnitude_label"].append(bool(r.get("has_magnitude_label", False)))
            cols["loss_weight"].append(float(r.get("loss_weight", 0.0)))
            for col in FEATURE_COLUMNS:
                cols[col].append(float(r[col]))
                cols[f"{col}_z"].append(float(zrow[f"{col}_z"]))
        writer.write_table(pa.table(cols, schema=schema))

    writer.close()
    if tmp.exists():
        tmp.replace(out_parquet)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_onset_out  = sum(1 for r in all_rows if r["step_type"] == "object_onset")
    n_non_out    = len(all_rows) - n_onset_out
    n_gate1      = sum(1 for r in all_rows if r.get("gate_label") == 1)
    splits_cnt: dict[str, int] = {}
    for r in all_rows:
        splits_cnt[r["split"]] = splits_cnt.get(r["split"], 0) + 1

    print(f"\n=== dataset written: {out_parquet} ===")
    print(f"total={len(all_rows):,}  onset={n_onset_out:,}  non_onset={n_non_out:,}")
    print(f"gate=1={n_gate1:,}  gate=0={len(all_rows) - n_gate1:,}")
    print(f"splits: { {k: f'{v:,}' for k, v in sorted(splits_cnt.items())} }")
    print(f"feature_stats.json -> {out_stats}")


def main() -> int:
    p = argparse.ArgumentParser(description="LLaVA LGVCD dataset pipeline (flat JSONL)")
    p.add_argument("--logit-file", type=Path,
                   default=Path("D:/HUST/Thesis/VCD/Logit Logs Ver 2/llava_vcd_logits.jsonl"))
    p.add_argument("--coco-path",  type=Path,
                   default=Path("D:/HUST/Thesis/VCD/Final Repo/eval_instances"))
    p.add_argument("--out-dir",    type=Path,
                   default=Path("D:/HUST/Thesis/VCD/Final Repo/data/llava"))
    p.add_argument("--cache",      type=Path,
                   default=Path("D:/HUST/Thesis/VCD/Final Repo/data/chair_cache.pkl"))
    p.add_argument("--max-samples", type=int, default=0,
                   help="Limit for debugging (0 = all)")
    p.add_argument("--seed",        type=int, default=42)
    args = p.parse_args()

    logit_path = args.logit_file
    if not logit_path.is_file():
        print(f"error: logit file not found: {logit_path}", file=sys.stderr)
        return 1

    run_pipeline(
        logit_path=logit_path,
        coco_path=args.coco_path,
        out_dir=args.out_dir,
        cache_path=args.cache,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
