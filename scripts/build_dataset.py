#!/usr/bin/env python3
"""Build training dataset: stratified sampling + feature extraction + z-score.

Strategy
--------
- Keep ALL onset steps (with gate_label 0 or 1, full alpha labels).
- Sample up to NON_ONSET_RATIO × onset_count non-onset steps per sample (qid).
  Sampling is uniform within each qid so short captions aren't over-represented.
- Sampled non-onset steps get gate_label = 0 (explicit "don't apply CD" signal).
- Features are computed on-the-fly by streaming zip files. Because momentum
  features require sequential computation, ALL steps of a sample are processed
  but only selected (qid, step_index) pairs are kept.
- Welford stats computed on train-split rows → feature_stats.json.
- Final z-scored dataset written to dataset.parquet.

Output
------
  data/blip2_opt/dataset.parquet      data/blip2_opt/feature_stats.json
  data/moondream2/dataset.parquet     data/moondream2/feature_stats.json

Usage
-----
  python scripts/build_dataset.py \\
    --zips-dir  "D:/HUST/Thesis/VCD/Logit Logs Ver 2" \\
    --zip-glob  "blips2_opt_*.zip" \\
    --labels    data/blip2_opt/labels.parquet \\
    --out-dir   data/blip2_opt

  python scripts/build_dataset.py \\
    --zips-dir  "D:/HUST/Thesis/VCD/Logit Logs Ver 2" \\
    --zip-glob  "moondream2_*.zip" \\
    --labels    data/moondream2/labels.parquet \\
    --out-dir   data/moondream2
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

from analysis.lib.logit_iter import iter_logit_samples_from_zips
from src.features import (
    FEATURE_COLUMNS,
    OnlineTrainStats,
    _qid_to_split,
    iter_sample_feature_rows,
    save_feature_stats,
    zscore_row,
)

NON_ONSET_RATIO = 3   # sample up to 3× onset steps per qid as non-onset negatives
SPLIT_SEED = 42
BATCH_SIZE = 20_000


def _sorted_zip_paths(zips_dir: Path, glob: str) -> list[Path]:
    def _key(p: Path) -> int:
        try:
            return int(p.stem.rsplit("_", 1)[-1])
        except ValueError:
            return 0
    paths = sorted(zips_dir.glob(glob), key=_key)
    if not paths:
        raise FileNotFoundError(f"No files matching '{glob}' in {zips_dir}")
    return paths


def _build_wanted(labels_df: pd.DataFrame, seed: int) -> dict[int, set[int]]:
    """Return {qid: set of step_index to include in dataset}."""
    rng = random.Random(seed)
    wanted: dict[int, set[int]] = {}

    onset_counts: dict[int, int] = {}
    onset_indices: dict[int, list[int]] = {}
    non_onset_indices: dict[int, list[int]] = {}

    for qid, grp in labels_df.groupby("question_id", sort=False):
        is_onset = grp["step_type"] == "object_onset"
        oi = grp.loc[is_onset, "step_index"].tolist()
        ni = grp.loc[~is_onset, "step_index"].tolist()
        onset_counts[int(qid)] = len(oi)
        onset_indices[int(qid)] = oi
        non_onset_indices[int(qid)] = ni

    for qid in onset_counts:
        n_onset = onset_counts[qid]
        n_non_onset_all = len(non_onset_indices[qid])
        n_sample = min(n_non_onset_all, max(1, NON_ONSET_RATIO * n_onset))
        if n_onset == 0:
            continue
        sampled = (
            rng.sample(non_onset_indices[qid], n_sample)
            if n_sample < n_non_onset_all
            else non_onset_indices[qid]
        )
        wanted[qid] = set(onset_indices[qid]) | set(sampled)

    return wanted


def _make_schema() -> pa.Schema:
    fields = [
        ("question_id",       pa.int64()),
        ("step_index",        pa.int64()),
        ("chosen_token_id",   pa.int64()),
        ("n_steps",           pa.int64()),
        ("cd_alpha",          pa.float64()),
        ("cd_beta",           pa.float64()),
        ("split",             pa.string()),
        ("step_type",         pa.string()),
        ("chair_hallu",       pa.bool_()),
        ("gate_label",        pa.int64()),
        ("alpha_class",       pa.int64()),
        ("alpha_target",      pa.float64()),
        ("has_magnitude_label", pa.bool_()),
        ("loss_weight",       pa.float64()),
    ]
    for col in FEATURE_COLUMNS:
        fields.append((col, pa.float64()))
        fields.append((f"{col}_z", pa.float64()))
    return pa.schema(fields)


def _flush_batch(batch: list[dict], stats, schema: pa.Schema, writer: pq.ParquetWriter) -> None:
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


def build_dataset(
    zip_paths: list[Path],
    labels_path: Path,
    out_parquet: Path,
    out_stats: Path,
    seed: int = 42,
) -> None:
    # ── Load labels ──────────────────────────────────────────────────────────
    needed_cols = [
        "question_id", "step_index", "step_type", "chair_hallu",
        "gate_label", "alpha_class", "alpha_target",
        "has_magnitude_label", "loss_weight",
    ]
    print(f"Loading labels from {labels_path} ...")
    labels_df = pd.read_parquet(labels_path, columns=needed_cols)
    total_steps = len(labels_df)
    n_onset = int((labels_df["step_type"] == "object_onset").sum())
    print(f"  total_steps={total_steps:,}  onset={n_onset:,}  "
          f"non_onset={total_steps - n_onset:,}")

    # ── Build per-qid selection ───────────────────────────────────────────────
    print(f"Sampling non-onset steps (ratio {NON_ONSET_RATIO}×) ...")
    wanted = _build_wanted(labels_df, seed=seed)
    total_wanted = sum(len(v) for v in wanted.values())
    print(f"  {len(wanted):,} samples selected, {total_wanted:,} steps total")

    # ── Flatten labels to lookup dict ─────────────────────────────────────────
    onset_set_by_qid: dict[int, set[int]] = {}
    label_lookup: dict[tuple[int, int], dict] = {}

    for row in labels_df.itertuples(index=False):
        qid = int(row.question_id)
        sidx = int(row.step_index)
        if row.step_type == "object_onset":
            onset_set_by_qid.setdefault(qid, set()).add(sidx)
        gl = row.gate_label
        gate_val = int(gl) if pd.notna(gl) else -1
        at = row.alpha_target
        label_lookup[(qid, sidx)] = {
            "step_type":           str(row.step_type),
            "chair_hallu":         bool(row.chair_hallu),
            "gate_label":          gate_val,
            "alpha_class":         int(row.alpha_class) if pd.notna(row.alpha_class) else -1,
            "alpha_target":        float(at) if pd.notna(at) else float("nan"),
            "has_magnitude_label": bool(row.has_magnitude_label) if pd.notna(row.has_magnitude_label) else False,
            "loss_weight":         float(row.loss_weight) if pd.notna(row.loss_weight) else 0.0,
        }

    del labels_df  # free memory

    # ── Stream zips, collect selected rows ───────────────────────────────────
    print("Streaming zips — computing features for selected steps ...")
    all_rows: list[dict] = []
    seen_qids: set[int] = set()
    n_samples = 0

    for qid, steps in iter_logit_samples_from_zips(zip_paths):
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
            # Non-onset sampled steps: gate_label = 0 (explicit negative)
            effective_gate = lab["gate_label"]
            if step_idx not in onset_set:
                effective_gate = 0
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

        n_samples += 1
        if n_samples % 1000 == 0:
            print(f"  {n_samples:,} samples, {len(all_rows):,} rows")

    print(f"Collected {len(all_rows):,} rows from {n_samples:,} samples")

    # ── Welford stats on train split ──────────────────────────────────────────
    print("Computing feature stats on train split ...")
    online = OnlineTrainStats()
    for row in all_rows:
        if row["split"] == "train":
            online.update_row(row)
    stats = online.finalize()
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    save_feature_stats(stats, out_stats)
    print(f"  Saved {out_stats}  (n_train_steps={stats.n_train_steps:,})")

    # ── Write z-scored parquet ────────────────────────────────────────────────
    print(f"Writing {out_parquet} ...")
    schema = _make_schema()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_suffix(".tmp.parquet")

    writer = pq.ParquetWriter(tmp, schema=schema)
    for i in range(0, len(all_rows), BATCH_SIZE):
        _flush_batch(all_rows[i: i + BATCH_SIZE], stats, schema, writer)
    writer.close()
    if tmp.exists():
        tmp.replace(out_parquet)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_onset_out = sum(1 for r in all_rows if r["step_type"] == "object_onset")
    n_non_onset_out = len(all_rows) - n_onset_out
    n_train = sum(1 for r in all_rows if r["split"] == "train")
    n_gate1 = sum(1 for r in all_rows if r.get("gate_label") == 1)
    splits = {}
    for r in all_rows:
        splits[r["split"]] = splits.get(r["split"], 0) + 1

    print(f"\n=== dataset written: {out_parquet} ===")
    print(f"total={len(all_rows):,}  onset={n_onset_out:,}  non_onset={n_non_onset_out:,}")
    print(f"gate=1 (apply CD)={n_gate1:,}  gate=0 (no CD)={len(all_rows) - n_gate1:,}")
    print(f"splits: { {k: f'{v:,}' for k, v in sorted(splits.items())} }")
    print(f"feature_stats.json -> {out_stats}")


def main() -> int:
    p = argparse.ArgumentParser(description="Build sampled + feature-extracted training dataset")
    p.add_argument("--zips-dir",  type=Path, required=True,
                   help="Directory containing zip log files")
    p.add_argument("--zip-glob",  type=str, required=True,
                   help="Glob pattern e.g. 'blips2_opt_*.zip'")
    p.add_argument("--labels",    type=Path, required=True,
                   help="Path to labels.parquet from run_model_label.py")
    p.add_argument("--out-dir",   type=Path, required=True,
                   help="Output directory for dataset.parquet + feature_stats.json")
    p.add_argument("--seed",      type=int, default=42)
    args = p.parse_args()

    zip_paths = _sorted_zip_paths(args.zips_dir, args.zip_glob)
    print(f"Found {len(zip_paths)} zip(s): {[p.name for p in zip_paths]}")

    build_dataset(
        zip_paths=zip_paths,
        labels_path=args.labels,
        out_parquet=args.out_dir / "dataset.parquet",
        out_stats=args.out_dir / "feature_stats.json",
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
