#!/usr/bin/env python3
"""Compare overall CHAIR metrics across multiple saved CHAIR JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = ("CHAIRs", "CHAIRi", "Recall", "Precision", "F1", "Len")


def load_overall(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "overall_metrics" not in data:
        raise ValueError(f"{path} missing overall_metrics")
    return data["overall_metrics"]


def fmt(v: float) -> str:
    return f"{100.0 * float(v):.2f}" if v <= 1.0 else f"{float(v):.2f}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pairs",
        nargs="+",
        required=True,
        help="label=path/to/chair.json entries",
    )
    args = p.parse_args()

    rows: list[tuple[str, dict]] = []
    for item in args.pairs:
        if "=" not in item:
            raise SystemExit(f"Invalid pair: {item}. Use label=path")
        label, path_str = item.split("=", 1)
        path = Path(path_str)
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")
        rows.append((label, load_overall(path)))

    print("mode,CHAIRs,CHAIRi,Recall,Precision,F1,Len")
    for label, m in rows:
        print(
            ",".join(
                [label]
                + [fmt(float(m.get(k, 0.0))) for k in METRICS]
            )
        )

    if len(rows) >= 2:
        base_label, base = rows[0]
        for label, m in rows[1:]:
            d_chairi = float(m.get("CHAIRi", 0.0)) - float(base.get("CHAIRi", 0.0))
            d_chairs = float(m.get("CHAIRs", 0.0)) - float(base.get("CHAIRs", 0.0))
            d_recall = float(m.get("Recall", 0.0)) - float(base.get("Recall", 0.0))
            d_len = float(m.get("Len", 0.0)) - float(base.get("Len", 0.0))
            print(
                f"delta({label}-{base_label}): "
                f"CHAIRi={100*d_chairi:+.2f}pp, "
                f"CHAIRs={100*d_chairs:+.2f}pp, "
                f"Recall={100*d_recall:+.2f}pp, "
                f"Len={d_len:+.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

