#!/usr/bin/env python3
"""Run mark_onsets + build_labels pipeline for any model's logit zips.

Streams directly from zip files — no extraction to disk needed.
Automatically deduplicates samples by question_id across parts.

Usage:
    python scripts/run_model_label.py \
        --zips-dir  "D:/HUST/Thesis/VCD/Logit Logs Ver 2" \
        --zip-glob  "moondream2_*.zip" \
        --coco-path "D:/HUST/Thesis/VCD/Final Repo/eval_instances" \
        --out-dir   "D:/HUST/Thesis/VCD/Final Repo/data/moondream2"
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from analysis.lib.logit_iter import iter_logit_samples_from_zips
from src.labeling import label_row_for_step
from src.onset import label_steps_for_caption, labels_to_rows, load_chair_evaluator


def _load_captions_from_zips(zip_paths: list[Path]) -> dict[int, str]:
    caps: dict[int, str] = {}
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as z:
            ans_name = next(
                (i.filename for i in z.infolist()
                 if "answers" in i.filename and i.filename.endswith(".jsonl")),
                None,
            )
            if ans_name is None:
                continue
            with z.open(ans_name) as fh:
                for raw in fh:
                    rec = json.loads(raw)
                    qid = int(rec["question_id"])
                    if qid not in caps:   # first occurrence wins on duplicate parts
                        caps[qid] = str(rec.get("text") or rec.get("caption") or "")
    return caps


def _sorted_zip_paths(zips_dir: Path, glob: str) -> list[Path]:
    def _sort_key(p: Path) -> int:
        stem = p.stem
        # extract trailing integer from stem, e.g. "moondream2_3" -> 3
        parts = stem.rsplit("_", 1)
        try:
            return int(parts[-1])
        except ValueError:
            return 0

    paths = sorted(zips_dir.glob(glob), key=_sort_key)
    if not paths:
        raise FileNotFoundError(f"No files matching '{glob}' in {zips_dir}")
    return paths


def run_mark_onsets(zip_paths, captions, chair, out_path: Path, max_samples: int = 0):
    rows: list[dict] = []
    n = 0
    seen_qids: set[int] = set()
    for qid, steps in iter_logit_samples_from_zips(zip_paths):
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        if max_samples and n >= max_samples:
            break
        cap = captions.get(qid)
        if cap is None:
            print(f"WARN: no caption for qid={qid}", file=sys.stderr)
            continue
        step_strs = [str(s.get("chosen_token_str") or "") for s in steps]
        labels = label_steps_for_caption(cap, step_strs, chair, question_id=qid)
        rows.extend(labels_to_rows(qid, labels))
        n += 1
        if n % 500 == 0:
            print(f"  mark_onsets: {n} samples, {len(rows):,} steps")

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    onset = df["is_object_onset"].sum()
    hallu = df.loc[df["is_object_onset"], "chair_hallu"].sum()
    print(f"=== onsets written: {out_path} ===")
    print(f"samples={n:,}  steps={len(df):,}  onset={int(onset):,}  hallu={int(hallu):,}")
    return df


def run_build_labels(zip_paths, onsets_df, chair, out_path: Path, max_samples: int = 0,
                     tokenizer=None):
    onset_map = {
        (int(r.question_id), int(r.step_index)): (str(r.step_type), bool(r.chair_hallu))
        for r in onsets_df.itertuples(index=False)
    }

    rows: list[dict] = []
    n = 0
    seen_qids: set[int] = set()
    for qid, steps in iter_logit_samples_from_zips(zip_paths):
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        if max_samples and n >= max_samples:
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
                tokenizer=tokenizer,
            )
            rows.append({"question_id": int(qid), "step_index": step_idx,
                         "step_type": step_type, "chair_hallu": chair_hallu, **lab})
        n += 1
        if n % 500 == 0:
            print(f"  build_labels: {n} samples, {len(rows):,} rows")

    df = pd.DataFrame(rows)
    MAG_ALPHA_GRID = (
        -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2,
        -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
         0.2,  0.4,  0.6,  0.8,  1.0,  1.2,  1.4,  1.6,  1.8,  2.0,
         2.2,  2.4,  2.6,  2.8,  3.0,  3.2,  3.4,  3.6,  3.8,  4.0,
    )
    MAG_CLASS_MAP = {float(a): i for i, a in enumerate(MAG_ALPHA_GRID)}

    is_onset = df["step_type"] == "object_onset"
    has_alpha = df["alpha_target"].notna()
    nonzero = has_alpha & (df["alpha_target"] != 0.0)
    df["gate_label"] = pd.NA
    df.loc[is_onset, "gate_label"] = 0
    df.loc[is_onset & nonzero, "gate_label"] = 1
    df["has_magnitude_label"] = (is_onset & nonzero).astype(bool)
    df["alpha_class"] = -1
    cls_vals = df.loc[df["has_magnitude_label"], "alpha_target"].map(MAG_CLASS_MAP)
    df.loc[df["has_magnitude_label"], "alpha_class"] = cls_vals.fillna(-1).astype(int)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    trainable = (df["loss_weight"] > 0) & (df["alpha_target"].notna())
    print(f"=== labels written: {out_path} ===")
    print(f"rows={len(df):,}  trainable={int(trainable.sum()):,}")
    if "label_status" in df.columns:
        print(df["label_status"].value_counts(dropna=False).to_string())
    return df


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--zips-dir", type=Path, required=True)
    p.add_argument("--zip-glob", type=str, required=True, help="e.g. 'moondream2_*.zip'")
    p.add_argument("--coco-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=_ROOT / "data" / "chair_cache.pkl")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--skip-onsets", action="store_true")
    p.add_argument("--model-path", type=str, default=None,
                   help="HF tokenizer id; required when logs lack pos_topk token_strs")
    args = p.parse_args()

    zip_paths = _sorted_zip_paths(args.zips_dir, args.zip_glob)
    print(f"Found {len(zip_paths)} zip parts: {[p.name for p in zip_paths]}")

    onsets_path = args.out_dir / "onsets.parquet"
    labels_path = args.out_dir / "labels.parquet"

    print("Loading CHAIR evaluator...")
    chair = load_chair_evaluator(args.coco_path, args.cache)

    if args.skip_onsets and onsets_path.is_file():
        print(f"Loading existing onsets from {onsets_path}")
        onsets_df = pd.read_parquet(onsets_path)
    else:
        print("Loading captions from zip answers files...")
        captions = _load_captions_from_zips(zip_paths)
        print(f"  {len(captions):,} captions loaded")
        print("Step 1: mark_onsets...")
        onsets_df = run_mark_onsets(zip_paths, captions, chair, onsets_path, args.max_samples)

    tokenizer = None
    if args.model_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print("Step 2: build_labels...")
    run_build_labels(zip_paths, onsets_df, chair, labels_path, args.max_samples,
                     tokenizer=tokenizer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
