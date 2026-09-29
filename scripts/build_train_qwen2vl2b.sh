#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#  build_train_qwen2vl2b.sh — Pipeline hoàn chỉnh: logit logging → dataset → train
#
#  Chạy cục bộ với ảnh val2014, hoặc trên Kaggle / vast.ai với train2014.
#
#  Usage (cục bộ):
#    bash scripts/build_train_qwen2vl2b.sh \
#         /path/to/coco_images \
#         /path/to/questions.jsonl \
#         [N_SAMPLES]
#
#  N_SAMPLES: số ảnh để log (mặc định = tất cả trong question file).
#  Sau khi xong, checkpoint sẽ ở: checkpoints/lgvcd/qwen2vl2b/best.pt
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE_DIR="${1:?Usage: $0 /path/to/coco_images [question_file] [N_SAMPLES]}"
QUESTION_FILE="${2:-$REPO/eval_sets/n500/questions_500.jsonl}"
N_SAMPLES="${3:-0}"   # 0 = tất cả

DATASET_DIR="$REPO/data/qwen2vl2b"
OUT_JSONL="$DATASET_DIR/qwen2vl2b_logits_part_001.jsonl"
OUT_ZIP="$DATASET_DIR/qwen2vl2b_logits_part_001.zip"
ANSWERS_JSONL="$DATASET_DIR/answers.jsonl"
ONSETS_PATH="$DATASET_DIR/onsets.parquet"
LABELS_PATH="$DATASET_DIR/labels.parquet"
CKPT_PATH="$REPO/checkpoints/lgvcd/qwen2vl2b/best.pt"

COCO_INSTANCES="$REPO/eval_instances"
CHAIR_CACHE="$REPO/data/chair_cache.pkl"
MODEL_PATH="Qwen/Qwen2-VL-2B-Instruct"

mkdir -p "$DATASET_DIR" "$(dirname "$CKPT_PATH")"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  build_train_qwen2vl2b.sh"
echo "  Image dir : $IMAGE_DIR"
echo "  Questions : $QUESTION_FILE"
echo "  N_SAMPLES : ${N_SAMPLES:-all}"
echo "  Out dir   : $DATASET_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Step 1: Log logits ────────────────────────────────────────────────────────
echo ""
echo "[1/5] Logging per-step VCD logits (Qwen2-VL-2B-Instruct + noisy image)..."
if [ -f "$OUT_JSONL" ] || [ -f "$OUT_ZIP" ]; then
    echo "      JSONL/zip already exists — skipping logit logging."
else
    MAX_SAMPLES_ARG=""
    if [ "$N_SAMPLES" -gt 0 ] 2>/dev/null; then
        MAX_SAMPLES_ARG="--max-samples $N_SAMPLES"
    fi
    python3 scripts/log_logits_qwen2vl2b.py \
        --image-dir "$IMAGE_DIR" \
        --question-file "$QUESTION_FILE" \
        --out-file "$OUT_JSONL" \
        --topk 50 \
        --noise-step 500 \
        --max-new-tokens 200 \
        $MAX_SAMPLES_ARG
fi

# ── Step 2: Extract captions from logit JSONL ─────────────────────────────────
echo ""
echo "[2/5] Extracting generated captions from logit file..."
if [ -f "$ANSWERS_JSONL" ]; then
    echo "      answers.jsonl already exists — skipping."
else
    python3 - <<PYEOF
import json, sys
from pathlib import Path

sys.path.insert(0, "$REPO")
from transformers import AutoTokenizer
from analysis.lib.logit_iter import iter_logit_samples

tokenizer = AutoTokenizer.from_pretrained("$MODEL_PATH", trust_remote_code=True)
out = Path("$ANSWERS_JSONL")
with out.open("w", encoding="utf-8") as f:
    for qid, steps in iter_logit_samples(Path("$OUT_JSONL")):
        token_ids = [s["chosen_token_id"] for s in steps]
        text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        f.write(json.dumps({"question_id": int(qid), "text": text}, ensure_ascii=False) + "\n")
print(f"Written answers to {out}")
PYEOF
fi

# ── Step 3: Mark object-onset steps ──────────────────────────────────────────
echo ""
echo "[3/5] Marking object-onset steps..."
if [ -f "$ONSETS_PATH" ]; then
    echo "      onsets.parquet already exists — skipping."
else
    python3 scripts/mark_onsets.py \
        --logits  "$OUT_JSONL" \
        --answers "$ANSWERS_JSONL" \
        --out     "$ONSETS_PATH" \
        --coco-path "$COCO_INSTANCES" \
        --cache   "$CHAIR_CACHE"
fi

# ── Step 4: Build step labels ─────────────────────────────────────────────────
echo ""
echo "[4a/5] Building step labels..."
if [ -f "$LABELS_PATH" ]; then
    echo "      labels.parquet already exists — skipping."
else
    python3 scripts/build_labels.py \
        --logits    "$OUT_JSONL" \
        --onsets    "$ONSETS_PATH" \
        --out       "$LABELS_PATH" \
        --model-path "$MODEL_PATH" \
        --coco-path  "$COCO_INSTANCES" \
        --cache      "$CHAIR_CACHE"
fi

# Zip logit JSONL if not already done
if [ ! -f "$OUT_ZIP" ] && [ -f "$OUT_JSONL" ]; then
    echo "      Zipping logit JSONL..."
    (cd "$DATASET_DIR" && zip "$(basename "$OUT_ZIP")" "$(basename "$OUT_JSONL")")
fi

# ── Step 4b: Build feature dataset ───────────────────────────────────────────
echo ""
echo "[4b/5] Building feature dataset..."
if [ -f "$DATASET_DIR/dataset.parquet" ]; then
    echo "      dataset.parquet already exists — skipping."
else
    python3 scripts/build_dataset.py \
        --zips-dir "$DATASET_DIR" \
        --zip-glob "qwen2vl2b_logits_part_*.zip" \
        --labels   "$LABELS_PATH" \
        --out-dir  "$DATASET_DIR" \
        2>&1 | tee "$DATASET_DIR/build_dataset.log"
fi

# ── Step 5: Train LGVCD controller ───────────────────────────────────────────
echo ""
echo "[5/5] Training LGVCD controller..."
python3 scripts/train_lgvcd.py \
    --dataset  "$DATASET_DIR/dataset.parquet" \
    --out-ckpt "$CKPT_PATH" \
    --epochs 20 \
    --batch-size 512 \
    --lambda-mag 1.0 \
    --focal-gamma 2.0 \
    2>&1 | tee "$DATASET_DIR/train.log"

# ── Copy feature_stats.json next to checkpoint ────────────────────────────────
if [ -f "$DATASET_DIR/feature_stats.json" ] && \
   [ "$(dirname "$CKPT_PATH")" != "$DATASET_DIR" ]; then
    cp "$DATASET_DIR/feature_stats.json" "$(dirname "$CKPT_PATH")/feature_stats.json"
fi

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  Training done!"
echo "  Checkpoint : $CKPT_PATH"
echo "  Stats      : $(dirname "$CKPT_PATH")/feature_stats.json"
echo ""
echo "  Chạy eval:"
echo "    python scripts/infer_qwen2vl2b.py --method all \\"
echo "      --lgvcd-ckpt $CKPT_PATH \\"
echo "      --lgvcd-stats $(dirname "$CKPT_PATH")/feature_stats.json \\"
echo "      --image-dir $IMAGE_DIR"
echo "════════════════════════════════════════════════════════════════════"
