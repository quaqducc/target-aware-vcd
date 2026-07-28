#!/usr/bin/env python3
"""Compute POPE metrics (Accuracy / Precision / Recall / F1) from prediction files.

Input: JSONL files produced by infer_qwen_pope.py or infer_llava_pope.py.
Each line must have fields: "label" (GT) and "pred_label" (prediction), both "yes"/"no".

Examples:
    # Evaluate all 3 splits
    python scripts/eval_pope.py \\
        --pred-dir outputs/pope \\
        --prefix qwen_pope

    # Evaluate a single file
    python scripts/eval_pope.py \\
        --pred-file outputs/pope/qwen_pope_adversarial.jsonl

    # Compare two model dirs
    python scripts/eval_pope.py --pred-dir outputs/pope --prefix qwen_pope
    python scripts/eval_pope.py --pred-dir outputs/pope --prefix llava_pope
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SPLITS = ("random", "popular", "adversarial")


def compute_metrics(rows: list[dict]) -> dict:
    tp = fp = tn = fn = unknown = 0
    for r in rows:
        gt = r.get("label", "").lower().strip()
        pred = r.get("pred_label", "").lower().strip()
        if pred == "unknown":
            unknown += 1
            pred = "no"  # conservative: unknown → no
        if gt == "yes" and pred == "yes":
            tp += 1
        elif gt == "no" and pred == "yes":
            fp += 1
        elif gt == "no" and pred == "no":
            tn += 1
        elif gt == "yes" and pred == "no":
            fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    yes_ratio = (tp + fp) / total if total else 0.0

    return {
        "total": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "unknown": unknown,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }


def _fmt(v: float) -> str:
    return f"{v * 100:.2f}"


def eval_file(path: Path, split_name: str | None = None) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    m = compute_metrics(rows)
    label = split_name or path.stem
    print(
        f"[{label}]  N={m['total']:,}  "
        f"Acc={_fmt(m['accuracy'])}  "
        f"Prec={_fmt(m['precision'])}  "
        f"Rec={_fmt(m['recall'])}  "
        f"F1={_fmt(m['f1'])}  "
        f"YesRatio={_fmt(m['yes_ratio'])}"
        + (f"  (unknown→no: {m['unknown']})" if m["unknown"] else "")
    )
    return m


def main() -> None:
    args = _build_parser().parse_args()

    if args.pred_file:
        p = Path(args.pred_file)
        if not p.exists():
            sys.exit(f"File not found: {p}")
        eval_file(p)
        return

    pred_dir = Path(args.pred_dir)
    if not pred_dir.exists():
        sys.exit(f"Directory not found: {pred_dir}")

    prefix = args.prefix
    results = {}
    found_any = False
    for split in SPLITS:
        p = pred_dir / f"{prefix}_{split}.jsonl"
        if not p.exists():
            print(f"[{split}] file not found: {p}")
            continue
        found_any = True
        results[split] = eval_file(p, split)

    if not found_any:
        sys.exit(f"No prediction files found in {pred_dir} with prefix '{prefix}'")

    if len(results) > 1:
        # Print average across splits
        keys = ("accuracy", "precision", "recall", "f1", "yes_ratio")
        avg = {k: sum(results[s][k] for s in results) / len(results) for k in keys}
        print(
            f"[average/{len(results)} splits]  "
            f"Acc={_fmt(avg['accuracy'])}  "
            f"Prec={_fmt(avg['precision'])}  "
            f"Rec={_fmt(avg['recall'])}  "
            f"F1={_fmt(avg['f1'])}  "
            f"YesRatio={_fmt(avg['yes_ratio'])}"
        )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute POPE metrics from prediction JSONL files")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pred-file", help="Single prediction JSONL file")
    group.add_argument("--pred-dir", help="Directory containing split prediction files")
    p.add_argument(
        "--prefix",
        default="qwen_pope",
        help="Filename prefix (default: qwen_pope → qwen_pope_random.jsonl etc.)",
    )
    return p


if __name__ == "__main__":
    main()
