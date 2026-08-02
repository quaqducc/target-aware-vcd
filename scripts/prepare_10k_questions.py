"""
Generate eval_sets/n10k/questions_10k.jsonl for logit logging.

Run ONCE on Kaggle (CPU notebook is fine) before starting logit logging sessions:
    python scripts/prepare_10k_questions.py

Requirements:
  - COCO val2014 images at IMAGE_DIR
  - All eval_sets/*/questions_*.jsonl (to exclude from sampling)

Output: eval_sets/n10k/questions_10k.jsonl
  Format per line: {"question_id": int, "image": "COCO_val2014_*.jpg", "text": "..."}
"""

import json
import os
import random
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE_DIR   = "/kaggle/input/coco-2014-val/val2014"
OUTPUT_FILE = "eval_sets/n10k/questions_10k.jsonl"
N_SAMPLES   = 10_000
SEED        = 2025   # fixed seed → reproducible across sessions

PROMPT = (
    "Describe this image in detail. "
    "List every object, animal, person, food, vehicle, and furniture item you can see. "
    "For each, briefly mention its color, position, or what it is doing. "
    "Write at least 4 sentences."
)

EVAL_SET_FILES = [
    "eval_sets/n100/questions_100.jsonl",
    "eval_sets/n200/questions_200.jsonl",
    "eval_sets/n500/questions_500.jsonl",
]
# ─────────────────────────────────────────────────────────────────────────────

def load_excluded_images(eval_files):
    excluded = set()
    for path in eval_files:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                q = json.loads(line)
                excluded.add(q["image"])
    print(f"Excluded {len(excluded)} images from eval sets")
    return excluded


def main():
    excluded = load_excluded_images(EVAL_SET_FILES)

    img_dir = Path(IMAGE_DIR)
    if not img_dir.exists():
        raise FileNotFoundError(f"IMAGE_DIR not found: {IMAGE_DIR}")

    all_images = sorted(img_dir.glob("COCO_val2014_*.jpg"))
    candidates = [img.name for img in all_images if img.name not in excluded]
    print(f"Total val2014 images : {len(all_images)}")
    print(f"Candidates (after exclude): {len(candidates)}")

    if len(candidates) < N_SAMPLES:
        raise ValueError(f"Not enough candidates: {len(candidates)} < {N_SAMPLES}")

    random.seed(SEED)
    selected = random.sample(candidates, N_SAMPLES)
    selected.sort()   # deterministic order

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        for img_name in selected:
            # Extract numeric ID from filename: COCO_val2014_000000XXXXXX.jpg
            img_id = int(img_name.split("_")[-1].split(".")[0])
            record = {
                "question_id": img_id,
                "image": img_name,
                "text": PROMPT,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nSaved {N_SAMPLES} questions → {OUTPUT_FILE}")
    print("First 3 entries:")
    with open(OUTPUT_FILE) as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            print(" ", line.strip())


if __name__ == "__main__":
    main()
