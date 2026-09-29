#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#   vast_run_eval.sh  — Chạy toàn bộ inference + CHAIR eval trên 500 ảnh
#
#   Usage:
#     bash vast_run_eval.sh /workspace/coco_val2014
#     bash vast_run_eval.sh /workspace/coco_val2014 blip2     # chỉ BLIP-2
#     bash vast_run_eval.sh /workspace/coco_val2014 moondream # chỉ moondream2
#
#   Output:
#     results/blip2_opt/{regular,vcd,lgvcd,icd}.jsonl
#     results/moondream2/{regular,vcd,lgvcd,icd}.jsonl
#     results/blip2_opt/chair_results.json
#     results/moondream2/chair_results.json
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
COCO_DIR="${1:?Usage: $0 /path/to/coco_val2014 [blip2|moondream|all]}"
RUN_TARGET="${2:-all}"   # blip2 | moondream | all

QUESTION_FILE="$REPO_DIR/eval_sets/n500/questions_500.jsonl"
COCO_PATH="$REPO_DIR/eval_instances"
CHAIR_CACHE="$REPO_DIR/chair_strict.pkl"

LOG_DIR="$REPO_DIR/results/logs"
mkdir -p "$LOG_DIR"

# ── timestamp helper ──────────────────────────────────────────────────────────
ts() { date '+%H:%M:%S'; }

banner() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  [$(ts)] $*"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
}

section() {
    echo ""
    echo "  ── [$(ts)] $* ──"
}

# ── Verify basics ─────────────────────────────────────────────────────────────
banner "VCD Eval — 500 images"
echo "  Repo       : $REPO_DIR"
echo "  COCO images: $COCO_DIR"
echo "  Target     : $RUN_TARGET"

if [ ! -f "$QUESTION_FILE" ]; then
    echo "ERROR: question file not found: $QUESTION_FILE" && exit 1
fi
if [ ! -d "$COCO_DIR" ]; then
    echo "ERROR: COCO image dir not found: $COCO_DIR" && exit 1
fi

N_IMGS=$(find "$COCO_DIR" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
echo "  COCO images: $N_IMGS found"
if [ "$N_IMGS" -lt 500 ]; then
    echo "WARNING: fewer than 500 images in $COCO_DIR — some samples may be skipped"
fi

cd "$REPO_DIR"

# ══════════════════════════════════════════════════════════════════════════════
#   BLIP-2 OPT-2.7B
# ══════════════════════════════════════════════════════════════════════════════

run_blip2() {
    banner "BLIP-2 OPT-2.7B — Inference (Regular + VCD + LGVCD + ICD)"
    LOG="$LOG_DIR/blip2_opt_infer.log"

    python scripts/infer_blip2_opt.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$QUESTION_FILE" \
        --out-dir results/blip2_opt \
        --lgvcd-ckpt checkpoints/blip2_opt/best.pt \
        --lgvcd-stats data/blip2_opt/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 \
        --noise-step 500 \
        2>&1 | tee "$LOG"

    section "BLIP-2 OPT — CHAIR evaluation"
    python scripts/run_chair_compare.py \
        --results-dir results/blip2_opt \
        --model-name "BLIP-2 OPT-2.7B" \
        --coco-path "$COCO_PATH" \
        --chair-cache "$CHAIR_CACHE" \
        --save-json results/blip2_opt/chair_results.json \
        2>&1 | tee -a "$LOG"

    echo "[$(ts)] BLIP-2 done. Log: $LOG"
}

# ══════════════════════════════════════════════════════════════════════════════
#   moondream2
# ══════════════════════════════════════════════════════════════════════════════

run_moondream() {
    banner "moondream2 — Inference (Regular + VCD + LGVCD + ICD)"
    LOG="$LOG_DIR/moondream2_infer.log"

    python scripts/infer_moondream2.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$QUESTION_FILE" \
        --out-dir results/moondream2 \
        --lgvcd-ckpt checkpoints/moondream2/best.pt \
        --lgvcd-stats data/moondream2/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 \
        --noise-step 500 \
        --sid-suppress-ratio 0.5 \
        2>&1 | tee "$LOG"

    section "moondream2 — CHAIR evaluation"
    python scripts/run_chair_compare.py \
        --results-dir results/moondream2 \
        --model-name "moondream2" \
        --coco-path "$COCO_PATH" \
        --chair-cache "$CHAIR_CACHE" \
        --save-json results/moondream2/chair_results.json \
        2>&1 | tee -a "$LOG"

    echo "[$(ts)] moondream2 done. Log: $LOG"
}

# ══════════════════════════════════════════════════════════════════════════════
#   Qwen2-VL-2B-Instruct
# ══════════════════════════════════════════════════════════════════════════════

run_qwen2vl() {
    banner "Qwen2-VL-2B-Instruct — Inference (Regular + VCD + LGVCD + ICD)"
    LOG="$LOG_DIR/qwen2vl2b_infer.log"

    python3 scripts/infer_qwen2vl2b.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$QUESTION_FILE" \
        --out-dir results/qwen2vl2b \
        --lgvcd-ckpt checkpoints/lgvcd/qwen2vl2b/best.pt \
        --lgvcd-stats checkpoints/lgvcd/qwen2vl2b/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 --cd-beta 0.1 \
        --noise-step 500 --greedy \
        --sid-suppress-ratio 0.5 \
        2>&1 | tee "$LOG"

    section "Qwen2-VL-2B — CHAIR evaluation"
    python3 scripts/run_chair_compare.py \
        --results-dir results/qwen2vl2b \
        --model-name "Qwen2-VL-2B-Instruct" \
        --coco-path "$COCO_PATH" \
        --chair-cache "$CHAIR_CACHE" \
        --save-json results/qwen2vl2b/chair_results.json \
        2>&1 | tee -a "$LOG"

    echo "[$(ts)] Qwen2-VL-2B done. Log: $LOG"
}

# ══════════════════════════════════════════════════════════════════════════════
#   Dispatch
# ══════════════════════════════════════════════════════════════════════════════

case "$RUN_TARGET" in
    blip2)      run_blip2 ;;
    moondream)  run_moondream ;;
    qwen2vl)    run_qwen2vl ;;
    all)        run_blip2; run_moondream; run_qwen2vl ;;
    *)          echo "Unknown target: $RUN_TARGET (use blip2, moondream, qwen2vl, or all)"; exit 1 ;;
esac

# ── Final summary ─────────────────────────────────────────────────────────────
banner "All evaluations complete"

for model_dir in results/blip2_opt results/moondream2 results/qwen2vl2b; do
    json="$REPO_DIR/$model_dir/chair_results.json"
    if [ -f "$json" ]; then
        echo ""
        echo "  ── $(basename $model_dir) ──"
        python -c "
import json
data = json.load(open('$json'))
print('  {:12s}  {:>9s}  {:>9s}  {:>9s}  {:>11s}'.format(
    'Method', 'CHAIRs%', 'CHAIRi%', 'Recall%', 'Precision%'))
print('  ' + '-'*56)
for m, r in data.items():
    print('  {:12s}  {:>9.1f}  {:>9.1f}  {:>9.1f}  {:>11.1f}'.format(
        m, r['CHAIRs']*100, r['CHAIRi']*100, r['Recall']*100, r['Precision']*100))
"
    fi
done

echo ""
echo "  Logs     : $LOG_DIR/"
echo "  Results  : results/blip2_opt/ | results/moondream2/ | results/qwen2vl2b/"
echo ""
