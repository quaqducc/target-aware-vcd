#!/usr/bin/env python3
"""
Step 1: stream logit JSONL → features.parquet + feature_stats.json (train z-score).

Two passes over the logit file (streaming, low memory):
  1) Welford stats on train split
  2) Write parquet with raw + z-scored columns

Example:
  python scripts/extract_features.py
  python scripts/extract_features.py --max-samples 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from analysis.lib.logit_iter import iter_logit_samples
from src.features import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    FeatureStats,
    OnlineTrainStats,
    iter_sample_feature_rows,
    load_feature_stats,
    save_feature_stats,
    zscore_row,
)

DEFAULT_LOGIT = (
    _ROOT
    / "data"
    / "runs"
    / "val5000_merged"
    / "logits"
    / "vcd_step_logits_val5000_alpha050.jsonl"
)
DEFAULT_OUT_DIR = _ROOT / "data"
BATCH_ROWS = 20_000


def _pass1_train_stats(
    logit_path: Path,
    *,
    max_samples: Optional[int],
    split_seed: int,
) -> OnlineTrainStats:
    online = OnlineTrainStats()
    n_images = 0
    n_steps = 0

    for sample_idx, (qid, steps) in enumerate(
        tqdm(iter_logit_samples(logit_path), desc="pass1-stats")
    ):
        if max_samples is not None and sample_idx >= max_samples:
            break
        if not steps:
            continue
        n_images += 1
        for row in iter_sample_feature_rows(qid, steps, split_seed=split_seed):
            n_steps += 1
            if row["split"] == "train":
                online.update_row(row)

    print(f"pass1: images={n_images:,} steps={n_steps:,} train_steps={online.n_train_steps:,}")
    return online


def _parquet_schema() -> pa.Schema:
    fields = []
    for name in METADATA_COLUMNS:
        if name == "split":
            fields.append((name, pa.string()))
        else:
            fields.append((name, pa.int64() if name != "cd_alpha" and name != "cd_beta" else pa.float64()))
    # fix cd_alpha/cd_beta as float
    fields = [
        ("question_id", pa.int64()),
        ("step_index", pa.int64()),
        ("chosen_token_id", pa.int64()),
        ("n_steps", pa.int64()),
        ("cd_alpha", pa.float64()),
        ("cd_beta", pa.float64()),
        ("split", pa.string()),
    ]
    for col in FEATURE_COLUMNS:
        fields.append((col, pa.float64()))
        fields.append((f"{col}_z", pa.float64()))
    return pa.schema(fields)


def _rows_to_table(rows: List[Dict[str, Any]]) -> pa.Table:
    cols: Dict[str, List[Any]] = {k: [] for k in METADATA_COLUMNS}
    for c in FEATURE_COLUMNS:
        cols[c] = []
        cols[f"{c}_z"] = []
    for row in rows:
        for k in METADATA_COLUMNS:
            cols[k].append(row[k])
        for c in FEATURE_COLUMNS:
            cols[c].append(float(row[c]))
            cols[f"{c}_z"].append(float(row[f"{c}_z"]))
    return pa.table(cols)


def _pass2_write_parquet(
    logit_path: Path,
    out_parquet: Path,
    stats: FeatureStats,
    *,
    max_samples: Optional[int],
    split_seed: int,
) -> int:
    schema = _parquet_schema()
    tmp_path = out_parquet.with_suffix(".parquet.tmp")
    if tmp_path.is_file():
        tmp_path.unlink()

    writer: Optional[pq.ParquetWriter] = None
    buffer: List[Dict[str, Any]] = []
    n_written = 0

    try:
        for sample_idx, (qid, steps) in enumerate(
            tqdm(iter_logit_samples(logit_path), desc="pass2-write")
        ):
            if max_samples is not None and sample_idx >= max_samples:
                break
            if not steps:
                continue
            for row in iter_sample_feature_rows(qid, steps, split_seed=split_seed):
                row.update(zscore_row(row, stats))
                buffer.append(row)
                if len(buffer) >= BATCH_ROWS:
                    table = _rows_to_table(buffer)
                    if writer is None:
                        out_parquet.parent.mkdir(parents=True, exist_ok=True)
                        writer = pq.ParquetWriter(tmp_path, schema=schema)
                    writer.write_table(table)
                    n_written += len(buffer)
                    buffer.clear()

        if buffer:
            table = _rows_to_table(buffer)
            if writer is None:
                out_parquet.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(tmp_path, schema=schema)
            writer.write_table(table)
            n_written += len(buffer)
    finally:
        if writer is not None:
            writer.close()

    if n_written == 0:
        if tmp_path.is_file():
            tmp_path.unlink()
        raise RuntimeError("no rows written to parquet")

    try:
        tmp_path.replace(out_parquet)
    except OSError:
        alt = out_parquet.with_name("features_complete.parquet")
        if alt.is_file():
            alt.unlink()
        tmp_path.replace(alt)
        print(f"warn: could not replace {out_parquet}; wrote {alt}")
    return n_written


def main() -> int:
    p = argparse.ArgumentParser(description="Extract per-step MLP features (step 1)")
    p.add_argument("--logit-file", type=Path, default=DEFAULT_LOGIT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--pass2-only",
        action="store_true",
        help="Skip pass1; load existing feature_stats.json and only write parquet",
    )
    args = p.parse_args()

    logit_path = args.logit_file if args.logit_file.is_absolute() else _ROOT / args.logit_file
    out_dir = args.out_dir if args.out_dir.is_absolute() else _ROOT / args.out_dir
    if not logit_path.is_file():
        print(f"error: missing logit file {logit_path}", file=sys.stderr)
        return 1

    out_parquet = out_dir / "features.parquet"
    out_stats = out_dir / "feature_stats.json"

    print(f"logit: {logit_path}")
    if args.pass2_only:
        if not out_stats.is_file():
            print(f"error: missing {out_stats} for --pass2-only", file=sys.stderr)
            return 1
        stats = load_feature_stats(out_stats)
        print(f"loaded stats: n_train_steps={stats.n_train_steps:,}")
    else:
        online = _pass1_train_stats(
            logit_path,
            max_samples=args.max_samples,
            split_seed=args.split_seed,
        )
        stats = online.finalize()
        save_feature_stats(stats, out_stats)

    n_rows = _pass2_write_parquet(
        logit_path,
        out_parquet,
        stats,
        max_samples=args.max_samples,
        split_seed=args.split_seed,
    )

    print(f"rows written: {n_rows:,}")
    print(f"features.parquet -> {out_parquet}")
    print(f"feature_stats.json -> {out_stats} (n_train_steps={stats.n_train_steps:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
