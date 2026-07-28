#!/usr/bin/env python3
"""Step 2: mark object-onset steps from captions + logit token strings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from analysis.lib.logit_iter import iter_logit_samples
from src.onset import label_steps_for_caption, load_chair_evaluator, labels_to_rows, resolve_coco_path

DEFAULT_LOGITS = (
    _ROOT
    / "data"
    / "runs"
    / "val5000_merged"
    / "logits"
    / "vcd_step_logits_val5000_alpha050.jsonl"
)
DEFAULT_ANSWERS = (
    _ROOT
    / "data"
    / "runs"
    / "val5000_merged"
    / "answers"
    / "qwenvl_vcd_val5000_alpha050.jsonl"
)
DEFAULT_OUT = _ROOT / "data" / "onsets.parquet"


def _load_captions(path: Path) -> dict[int, str]:
    import json

    caps: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = int(rec["question_id"])
            caps[qid] = str(rec.get("text") or rec.get("caption") or "")
    return caps


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--logits", type=Path, default=DEFAULT_LOGITS)
    p.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--coco-path", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=_ROOT / "data" / "chair_cache.pkl")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--max-samples", type=int, default=0, help="0 = all")
    args = p.parse_args()

    if not args.logits.is_file():
        print(f"FAIL: missing logits {args.logits}", file=sys.stderr)
        return 1
    if not args.answers.is_file():
        print(f"FAIL: missing answers {args.answers}", file=sys.stderr)
        return 1

    resolve_coco_path(args.coco_path)
    captions = _load_captions(args.answers)
    chair = load_chair_evaluator(args.coco_path, args.cache, rebuild_cache=args.rebuild_cache)

    rows: list[dict] = []
    n_samples = 0
    for qid, steps in iter_logit_samples(args.logits):
        if args.max_samples and n_samples >= args.max_samples:
            break
        cap = captions.get(qid)
        if cap is None:
            print(f"WARN: no caption for question_id={qid}", file=sys.stderr)
            continue
        step_strs = [str(s.get("chosen_token_str") or "") for s in steps]
        labels = label_steps_for_caption(cap, step_strs, chair, question_id=qid)
        rows.extend(labels_to_rows(qid, labels))
        n_samples += 1
        if n_samples % 500 == 0:
            print(f"processed {n_samples} samples, {len(rows):,} steps")

    if not rows:
        print("FAIL: no onset rows produced", file=sys.stderr)
        return 2

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    onset = df["is_object_onset"].sum()
    hallu = df.loc[df["is_object_onset"], "chair_hallu"].sum()
    print(f"=== wrote {args.out} ===")
    print(f"samples={n_samples:,} rows={len(df):,}")
    print(f"object_onset steps={int(onset):,} ({100*onset/len(df):.2f}%)")
    print(f"hallu onsets={int(hallu):,}")
    print(df["step_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
