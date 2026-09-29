#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#   vast_run_train.sh — Train LGVCD controller cho Qwen2-VL-2B-Instruct
#
#   Chạy sau vast_setup.sh (val2014 đã sẵn sàng).
#   Sử dụng ảnh val2014 KHÔNG nằm trong eval set (500 ảnh đã exclude).
#
#   Usage:
#     bash vast_run_train.sh [COCO_VAL_DIR] [N_SAMPLES]
#
#     COCO_VAL_DIR : thư mục chứa ảnh val2014 (mặc định /workspace/coco_val2014)
#     N_SAMPLES    : số ảnh training (mặc định 3000)
#
#   Output:
#     checkpoints/lgvcd/qwen2vl2b/best.pt
#     checkpoints/lgvcd/qwen2vl2b/feature_stats.json
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
COCO_DIR="${1:-/workspace/coco_val2014}"
N_SAMPLES="${2:-3000}"

TRAIN_Q="$REPO/data/qwen2vl2b/train_questions.jsonl"
LOG_DIR="$REPO/results/logs"
mkdir -p "$LOG_DIR"

ts() { date '+%H:%M:%S'; }

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [$(ts)] LGVCD Training — Qwen2-VL-2B-Instruct"
echo "  Repo      : $REPO"
echo "  COCO dir  : $COCO_DIR"
echo "  N_SAMPLES : $N_SAMPLES"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Verify COCO images
N_IMGS=$(ls -1 "$COCO_DIR"/*.jpg 2>/dev/null | wc -l)
echo "  COCO images found: $N_IMGS"
if [ "$N_IMGS" -lt 1000 ]; then
    echo "ERROR: not enough images in $COCO_DIR (found $N_IMGS, need 1000+)"
    exit 1
fi

cd "$REPO"

# ── Step 0: Create training question file (exclude eval set) ──────────────────
echo ""
echo "[0/1] Creating training question file ($N_SAMPLES images, excluding eval set)..."
if [ -f "$TRAIN_Q" ]; then
    GOT=$(wc -l < "$TRAIN_Q")
    echo "      Already exists ($GOT lines) — skipping."
else
    python3 - <<PYEOF
import json, random
from pathlib import Path

eval_images = set()
eval_q = Path("$REPO/eval_sets/n500/questions_500.jsonl")
if eval_q.is_file():
    with eval_q.open() as f:
        for line in f:
            if line.strip():
                eval_images.add(json.loads(line)["image"])

all_imgs = sorted(Path("$COCO_DIR").glob("*.jpg"))
train_imgs = [img for img in all_imgs if img.name not in eval_images]
random.seed(42)
random.shuffle(train_imgs)
train_imgs = train_imgs[:$N_SAMPLES]

out = Path("$TRAIN_Q")
out.parent.mkdir(parents=True, exist_ok=True)
question = "Describe the image in detail."
with out.open("w", encoding="utf-8") as f:
    for i, img in enumerate(train_imgs):
        rec = {"question_id": i, "image": img.name, "text": question}
        f.write(json.dumps(rec) + "\n")
print(f"Written {len(train_imgs)} train questions to {out}")
print(f"  (excluded {len(eval_images)} eval images)")
PYEOF
fi

# ── Step 1–5: Full pipeline ───────────────────────────────────────────────────
echo ""
echo "[1/1] Running full build + train pipeline..."
bash scripts/build_train_qwen2vl2b.sh \
    "$COCO_DIR" \
    "$TRAIN_Q" \
    "$N_SAMPLES" \
    2>&1 | tee "$LOG_DIR/train_qwen2vl2b.log"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [$(ts)] Training complete!"
echo ""
echo "  Checkpoint: $REPO/checkpoints/lgvcd/qwen2vl2b/best.pt"
echo "  Stats     : $REPO/checkpoints/lgvcd/qwen2vl2b/feature_stats.json"
echo ""
echo "  Tải về máy local:"
echo "    scp -P PORT root@HOST:$REPO/checkpoints/lgvcd/qwen2vl2b/best.pt ."
echo "    scp -P PORT root@HOST:$REPO/checkpoints/lgvcd/qwen2vl2b/feature_stats.json ."
echo ""
echo "  Sau đó chạy eval:"
echo "    bash vast_run_eval.sh /path/to/coco_val2014 qwen2vl"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
