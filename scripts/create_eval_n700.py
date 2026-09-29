#!/usr/bin/env python3
"""
Create eval_sets/n700/questions_700.jsonl

Strategy: keep all 500 samples from n500 (inference results already exist),
add 200 new images from COCO val2014 not seen in any existing eval set or the
20k logit-logging set (to avoid LGVCD training-set bias).

Seed: 42 (per project CLAUDE.md reproducibility rule).
"""
import json
import random
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[1]
SEED       = 42
N_NEW      = 200        # new samples to add on top of n500
OUTPUT_DIR = ROOT / "eval_sets" / "n700"

EXISTING_SETS = [
    ROOT / "eval_sets" / "n100" / "questions_100.jsonl",
    ROOT / "eval_sets" / "n200" / "questions_200.jsonl",
    ROOT / "eval_sets" / "n500" / "questions_500.jsonl",
    ROOT / "eval_sets" / "questions_20k.jsonl",   # LGVCD training set — exclude
]

INSTANCES_FILE = ROOT / "eval_instances" / "instances_val2014.json"

PROMPT = (
    "Describe this image in detail. "
    "List every object, animal, person, food, vehicle, and furniture item you can see. "
    "For each, briefly mention its color, position, or what it is doing. "
    "Write at least 4 sentences."
)


def load_existing_images(paths: list[Path]) -> set[str]:
    used: set[str] = set()
    for p in paths:
        if not p.is_file():
            print(f"  [skip] not found: {p.name}")
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    used.add(json.loads(line)["image"])
    return used


def load_n500(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    print("Loading existing eval sets to build exclusion list ...")
    excluded = load_existing_images(EXISTING_SETS)
    print(f"  Excluded images: {len(excluded)}")

    print(f"Loading COCO val2014 image list from {INSTANCES_FILE.name} ...")
    with open(INSTANCES_FILE, encoding="utf-8") as f:
        coco_images = json.load(f)["images"]
    print(f"  Total val2014 images: {len(coco_images)}")

    candidates = [
        img["file_name"] for img in coco_images
        if img["file_name"] not in excluded
    ]
    print(f"  Available candidates: {len(candidates)}")

    if len(candidates) < N_NEW:
        raise ValueError(f"Not enough candidates: {len(candidates)} < {N_NEW}")

    random.seed(SEED)
    new_names = sorted(random.sample(candidates, N_NEW))
    print(f"  Sampled {N_NEW} new images (seed={SEED})")

    # Build new records
    new_records = []
    for fname in new_names:
        img_id = int(fname.split("_")[-1].split(".")[0])
        new_records.append({
            "question_id": img_id,
            "image": fname,
            "text": PROMPT,
        })

    # Load n500 records (keep as-is)
    n500_path = ROOT / "eval_sets" / "n500" / "questions_500.jsonl"
    n500_records = load_n500(n500_path)
    print(f"  Loaded n500: {len(n500_records)} samples")

    # Merge and sort by image name (deterministic order)
    all_records = sorted(
        n500_records + new_records,
        key=lambda r: r["image"],
    )
    assert len(all_records) == len(n500_records) + N_NEW, "Duplicate detected!"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "questions_700.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(all_records)} records → {output_path}")

    # Report new-only file (for running inference on just the 200 new samples)
    new_only_path = OUTPUT_DIR / "questions_700_new_only.jsonl"
    with open(new_only_path, "w", encoding="utf-8") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"New-only subset: {len(new_records)} records → {new_only_path}")

    # Summary
    n500_ids = {r["question_id"] for r in n500_records}
    new_ids  = {r["question_id"] for r in new_records}
    print(f"\nSummary:")
    print(f"  n500 samples retained : {len(n500_ids)}")
    print(f"  New samples added     : {len(new_ids)}")
    print(f"  Total n700            : {len(all_records)}")
    print(f"  Overlap               : {len(n500_ids & new_ids)} (should be 0)")
    print(f"\nFirst 3 entries:")
    for r in all_records[:3]:
        print(f"  {r}")


if __name__ == "__main__":
    main()
