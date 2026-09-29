#!/usr/bin/env python3
"""Build class-balanced LGVCD training dataset for Qwen-VL-Chat 7B.

Differences from build_dataset.py:
  1. Reads from plain JSONL (not zip) — qwen.zip was already converted.
  2. Class-balanced sampling: gate=1 (hallucination onset) kept whole;
     gate=0 (non-hall onset + non-onset) sampled to 1:1 ratio with gate=1.
     This replaces the NON_ONSET_RATIO approach used for blip2/moondream2.

See notes/DATASET_RULES.md for full rationale.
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

from analysis.lib.logit_iter import iter_logit_samples
from src.features import (
    FEATURE_COLUMNS,
    OnlineTrainStats,
    _qid_to_split,
    iter_sample_feature_rows,
    save_feature_stats,
    zscore_row,
)

SPLIT_SEED = 42
BATCH_SIZE = 20_000


def _build_wanted_balanced(labels_df: pd.DataFrame, seed: int) -> dict[int, set[int]]:
    """Class-balanced step selection: gate=1:gate=0 = 1:1.

    gate=1 (onset hallucination steps) — kept in full.
    gate=0 (non-hall onset + non-onset) — sampled to match gate=1 count.
    """
    rng = random.Random(seed)

    is_onset = labels_df["step_type"] == "object_onset"
    has_alpha = labels_df["alpha_target"].notna()
    nonzero_alpha = has_alpha & (labels_df["alpha_target"] != 0.0)

    gate1_mask = is_onset & nonzero_alpha   # hallucination onset → apply CD
    gate0_mask = ~gate1_mask                # everything else → don't apply CD

    gate1_rows = labels_df[gate1_mask]
    gate0_rows = labels_df[gate0_mask]

    n_gate1 = len(gate1_rows)
    n_gate0_target = n_gate1               # 1:1 balance

    # Keep all gate=1 steps
    wanted: dict[int, set[int]] = {}
    for row in gate1_rows.itertuples(index=False):
        qid = int(row.question_id)
        wanted.setdefault(qid, set()).add(int(row.step_index))

    # Sample gate=0 steps proportionally from each question_id
    total_gate0 = len(gate0_rows)
    if n_gate0_target > 0 and total_gate0 > 0:
        for qid, grp in gate0_rows.groupby("question_id", sort=False):
            n_this = max(1, round(n_gate0_target * len(grp) / total_gate0))
            n_this = min(n_this, len(grp))
            sampled = rng.sample(grp["step_index"].tolist(), n_this)
            wanted.setdefault(int(qid), set()).update(int(s) for s in sampled)

    return wanted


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


def _flush_batch(
    batch: list[dict], stats, schema: pa.Schema, writer: pq.ParquetWriter
) -> None:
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
            float(at) if at is not None and not (isinstance(at, float) and math.isnan(at))
            else float("nan")
        )
        cols["has_magnitude_label"].append(bool(r.get("has_magnitude_label", False)))
        cols["loss_weight"].append(float(r.get("loss_weight", 0.0)))
        for col in FEATURE_COLUMNS:
            cols[col].append(float(r[col]))
            cols[f"{col}_z"].append(float(zrow[f"{col}_z"]))
    writer.write_table(pa.table(cols, schema=schema))


def build_dataset(
    logits_path: Path,
    labels_path: Path,
    out_parquet: Path,
    out_stats: Path,
    seed: int = 42,
) -> None:
    # ── Load labels ──────────────────────────────────────────────────────────
    needed = [
        "question_id", "step_index", "step_type", "chair_hallu",
        "gate_label", "alpha_class", "alpha_target",
        "has_magnitude_label", "loss_weight",
    ]
    print(f"Loading labels from {labels_path} ...")
    labels_df = pd.read_parquet(labels_path, columns=needed)
    total_steps = len(labels_df)
    n_onset = int((labels_df["step_type"] == "object_onset").sum())
    print(f"  total_steps={total_steps:,}  onset={n_onset:,}  non_onset={total_steps - n_onset:,}")

    # ── Class-balanced selection ──────────────────────────────────────────────
    print("Building class-balanced step selection (gate=1 : gate=0 = 1:1) ...")
    wanted = _build_wanted_balanced(labels_df, seed=seed)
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

    del labels_df

    # ── Stream JSONL, collect selected rows ───────────────────────────────────
    print(f"Streaming {logits_path.name} — computing features ...")
    all_rows: list[dict] = []
    seen_qids: set[int] = set()
    n_samples = 0

    for qid, steps in iter_logit_samples(logits_path):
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
            # Non-onset sampled steps: force gate_label=0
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
        if n_samples % 500 == 0:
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
    n_gate1 = sum(1 for r in all_rows if r.get("gate_label") == 1)
    n_gate0 = sum(1 for r in all_rows if r.get("gate_label") == 0)
    splits: dict[str, int] = {}
    for r in all_rows:
        splits[r["split"]] = splits.get(r["split"], 0) + 1

    print(f"\n=== dataset written: {out_parquet} ===")
    print(f"total={len(all_rows):,}  onset={n_onset_out:,}  non_onset={n_non_onset_out:,}")
    print(f"gate=1 (apply CD)={n_gate1:,}  gate=0 (no CD)={n_gate0:,}  "
          f"ratio={n_gate1/(n_gate0 or 1):.2f}")
    print(f"splits: { {k: f'{v:,}' for k, v in sorted(splits.items())} }")
    print(f"feature_stats.json -> {out_stats}")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build class-balanced LGVCD dataset for Qwen-VL-Chat 7B"
    )
    p.add_argument("--logits",  type=Path,
                   default=_ROOT / "data/qwen/qwen_logits_part_001.jsonl")
    p.add_argument("--labels",  type=Path,
                   default=_ROOT / "data/qwen/labels.parquet")
    p.add_argument("--out-dir", type=Path,
                   default=_ROOT / "data/qwen")
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()

    build_dataset(
        logits_path=args.logits,
        labels_path=args.labels,
        out_parquet=args.out_dir / "dataset.parquet",
        out_stats=args.out_dir / "feature_stats.json",
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
