#!/usr/bin/env python3
"""Run CHAIRStrict on all .jsonl files in a results directory and print a comparison table.

Usage:
    python scripts/run_chair_compare.py --results-dir results/blip2_opt --model-name "BLIP-2 OPT"
    python scripts/run_chair_compare.py --results-dir results/moondream2 --model-name "moondream2"
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
from eval_chair import CHAIRStrict  # noqa: F401 — pickle needs CHAIRStrict in __main__

METHOD_ORDER = ["regular", "vcd", "lgvcd", "icd", "sid"]


def load_chair(coco_path: Path, cache_path: Path):
    from eval_chair import CHAIRStrict
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            chair = pickle.load(f)
        print(f"Loaded CHAIRStrict from cache: {cache_path}")
    else:
        print(f"Building CHAIRStrict from {coco_path} (first time, ~2 min)...")
        chair = CHAIRStrict(str(coco_path))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(chair, f)
        print(f"Saved cache: {cache_path}")
    return chair


def run_all(results_dir: Path, chair, model_name: str, save_json: Path | None):
    # Collect all method .jsonl files, order by METHOD_ORDER then alphabetical
    all_files = sorted(results_dir.glob("*.jsonl"))
    ordered_names = METHOD_ORDER + sorted(
        {f.stem for f in all_files} - set(METHOD_ORDER)
    )
    files = [results_dir / f"{n}.jsonl" for n in ordered_names
             if (results_dir / f"{n}.jsonl").is_file()]

    if not files:
        print(f"No .jsonl files found in {results_dir}")
        sys.exit(1)

    results: dict[str, dict] = {}
    for cap_file in files:
        method = cap_file.stem
        print(f"  CHAIR [{method}] ...", end=" ", flush=True)
        out = chair.compute_chair(str(cap_file), "question_id", "text")
        m = out["overall_metrics"]
        results[method] = {k: float(m[k]) for k in ("CHAIRs", "CHAIRi", "Recall", "Precision", "F1", "Len")}
        r = results[method]
        print(f"CHAIRs={r['CHAIRs']*100:.1f}  CHAIRi={r['CHAIRi']*100:.1f}  "
              f"Recall={r['Recall']*100:.1f}  Prec={r['Precision']*100:.1f}")

    # Print table
    header = f"\n{'='*72}\n  {model_name} — CHAIRStrict Results\n{'='*72}"
    print(header)
    fmt = "{:<12}  {:>9}  {:>9}  {:>9}  {:>11}  {:>7}  {:>7}"
    print(fmt.format("Method", "CHAIRs↓%", "CHAIRi↓%", "Recall↑%", "Precision↑%", "F1↑%", "AvgLen"))
    print("-" * 72)
    for method, r in results.items():
        print(fmt.format(
            method,
            f"{r['CHAIRs']*100:.1f}",
            f"{r['CHAIRi']*100:.1f}",
            f"{r['Recall']*100:.1f}",
            f"{r['Precision']*100:.1f}",
            f"{r['F1']*100:.1f}",
            f"{r['Len']:.1f}",
        ))

    # Delta vs Regular
    if "regular" in results:
        base = results["regular"]
        print(f"\n{'─'*72}")
        print(f"  Delta vs Regular:")
        print(f"{'─'*72}")
        for method, r in results.items():
            if method == "regular":
                continue
            ds = (r["CHAIRs"] - base["CHAIRs"]) * 100
            di = (r["CHAIRi"] - base["CHAIRi"]) * 100
            dr = (r["Recall"] - base["Recall"]) * 100
            dp = (r["Precision"] - base["Precision"]) * 100
            print(f"  {method:<10}  ΔCHAIRs={ds:+.1f}pp  ΔCHAIRi={di:+.1f}pp"
                  f"  ΔRecall={dr:+.1f}pp  ΔPrec={dp:+.1f}pp")
    print()

    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved: {save_json}")

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, required=True,
                   help="Directory containing <method>.jsonl files")
    p.add_argument("--model-name", type=str, default="Model",
                   help="Display name for the table header")
    p.add_argument("--coco-path", type=Path,
                   default=_ROOT / "eval_instances",
                   help="Directory with instances_train2014.json etc.")
    p.add_argument("--chair-cache", type=Path,
                   default=_ROOT / "chair_strict.pkl")
    p.add_argument("--save-json", type=Path, default=None,
                   help="Optional path to save results as JSON")
    args = p.parse_args()

    chair = load_chair(args.coco_path, args.chair_cache)
    run_all(args.results_dir, chair, args.model_name, args.save_json)


if __name__ == "__main__":
    main()
