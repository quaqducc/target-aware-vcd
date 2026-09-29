#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#   vast_run_n700.sh — Eval n700 trên Vast.ai (RTX 3090)
#
#   Chiến lược:
#     • blip2_opt / moondream2 / qwen2vl2b: chạy 200 ảnh mới
#       (questions_700_new_only.jsonl), merge với n500 → n700, CHAIR eval
#     • llava: chạy đầy đủ 700 ảnh với ckpt lgvcd_new
#
#   Usage:
#     cd /root/vcd
#     bash vast_run_n700.sh /root/coco_val2014
#     bash vast_run_n700.sh /root/coco_val2014 llava   # chỉ llava
# ════════════════════════════════════════════════════════════════════════════
set -uo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
COCO_DIR="${1:?Usage: $0 /path/to/coco_val2014 [blip2|moondream|qwen2vl|llava|all]}"
RUN_TARGET="${2:-all}"

Q_NEW_ONLY="$REPO_DIR/eval_sets/n700/questions_700_new_only.jsonl"
Q_700="$REPO_DIR/eval_sets/n700/questions_700.jsonl"
COCO_PATH="$REPO_DIR/eval_instances"
CHAIR_CACHE="$REPO_DIR/chair_strict.pkl"
LOG_DIR="$REPO_DIR/results/logs"
mkdir -p "$LOG_DIR"

METHODS_5=(regular vcd lgvcd icd sid)

ts()     { date '+%H:%M:%S'; }
banner() { echo ""; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; echo "  [$(ts)] $*"; echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
section(){ echo ""; echo "  ── [$(ts)] $* ──"; }

[ -f "$Q_NEW_ONLY" ] || { echo "ERROR: not found: $Q_NEW_ONLY"; exit 1; }
[ -f "$Q_700" ]      || { echo "ERROR: not found: $Q_700"; exit 1; }
[ -d "$COCO_DIR" ]   || { echo "ERROR: COCO dir not found: $COCO_DIR"; exit 1; }

cd "$REPO_DIR"

# ── Merge helper ──────────────────────────────────────────────────────────────
# merge_n700 <model_slug>
# Concatenates n500 + new200 → n700 for each of 5 methods
merge_n700() {
    local model="$1"
    local n500_dir="$REPO_DIR/results/$model"
    local new200_dir="$REPO_DIR/results/$model/new200"
    local n700_dir="$REPO_DIR/results/$model/n700"
    mkdir -p "$n700_dir"
    section "$model — Merging n500 + new200 → n700"
    for method in "${METHODS_5[@]}"; do
        local src500="$n500_dir/${method}.jsonl"
        local src200="$new200_dir/${method}.jsonl"
        local dst="$n700_dir/${method}.jsonl"
        if [ ! -f "$src500" ]; then echo "  SKIP $method: n500 file missing"; continue; fi
        if [ ! -f "$src200" ]; then echo "  SKIP $method: new200 file missing"; continue; fi
        cat "$src500" "$src200" > "$dst"
        echo "  merged $method: $(wc -l < "$dst") lines → $dst"
    done
}

# ── CHAIR eval helper ─────────────────────────────────────────────────────────
chair_eval() {
    local results_dir="$1"
    local model_name="$2"
    local save_json="$3"
    section "$model_name — CHAIR eval"
    python scripts/run_chair_compare.py \
        --results-dir "$results_dir" \
        --model-name "$model_name" \
        --coco-path "$COCO_PATH" \
        --chair-cache "$CHAIR_CACHE" \
        --save-json "$save_json" || echo "  [WARN] CHAIR eval failed for $model_name — continuing"
}

# ══════════════════════════════════════════════════════════════════════════════
#   BLIP-2 OPT-2.7B
# ══════════════════════════════════════════════════════════════════════════════
run_blip2() {
    banner "BLIP-2 OPT-2.7B — 200 new images (all 5 methods)"
    LOG="$LOG_DIR/blip2_opt_n700.log"
    mkdir -p results/blip2_opt/new200

    python scripts/infer_blip2_opt.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$Q_NEW_ONLY" \
        --out-dir results/blip2_opt/new200 \
        --lgvcd-ckpt checkpoints/lgvcd_new/blip2_opt/best.pt \
        --lgvcd-stats checkpoints/lgvcd_new/blip2_opt/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 \
        --noise-step 500 \
        --seed 42 \
        2>&1 | tee "$LOG"

    merge_n700 blip2_opt 2>&1 | tee -a "$LOG"
    chair_eval results/blip2_opt/n700 "BLIP-2 OPT-2.7B (n700)" \
        results/blip2_opt/n700/chair_results.json 2>&1 | tee -a "$LOG"
    echo "[$(ts)] BLIP-2 n700 done."
}

# ══════════════════════════════════════════════════════════════════════════════
#   moondream2
# ══════════════════════════════════════════════════════════════════════════════
run_moondream() {
    banner "moondream2 — 200 new images (all 5 methods)"
    LOG="$LOG_DIR/moondream2_n700.log"
    mkdir -p results/moondream2/new200

    python scripts/infer_moondream2.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$Q_NEW_ONLY" \
        --out-dir results/moondream2/new200 \
        --lgvcd-ckpt checkpoints/lgvcd_new/moondream2/best.pt \
        --lgvcd-stats checkpoints/lgvcd_new/moondream2/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 \
        --noise-step 500 \
        --sid-suppress-ratio 0.5 \
        --seed 42 \
        2>&1 | tee "$LOG"

    merge_n700 moondream2 2>&1 | tee -a "$LOG"
    chair_eval results/moondream2/n700 "moondream2 (n700)" \
        results/moondream2/n700/chair_results.json 2>&1 | tee -a "$LOG"
    echo "[$(ts)] moondream2 n700 done."
}

# ══════════════════════════════════════════════════════════════════════════════
#   Qwen2-VL-2B-Instruct
# ══════════════════════════════════════════════════════════════════════════════
run_qwen2vl() {
    banner "Qwen2-VL-2B-Instruct — 200 new images (all 5 methods)"
    LOG="$LOG_DIR/qwen2vl2b_n700.log"
    mkdir -p results/qwen2vl2b/new200

    python3 scripts/infer_qwen2vl2b.py \
        --method all \
        --image-dir "$COCO_DIR" \
        --question-file "$Q_NEW_ONLY" \
        --out-dir results/qwen2vl2b/new200 \
        --lgvcd-ckpt checkpoints/lgvcd_new/qwen2vl2b/best.pt \
        --lgvcd-stats checkpoints/lgvcd_new/qwen2vl2b/feature_stats.json \
        --max-new-tokens 256 \
        --cd-alpha 0.5 --cd-beta 0.1 \
        --noise-step 500 \
        --greedy \
        --seed 42 \
        2>&1 | tee "$LOG"

    merge_n700 qwen2vl2b 2>&1 | tee -a "$LOG"
    chair_eval results/qwen2vl2b/n700 "Qwen2-VL-2B-Instruct (n700)" \
        results/qwen2vl2b/n700/chair_results.json 2>&1 | tee -a "$LOG"
    echo "[$(ts)] qwen2vl2b n700 done."
}

# ══════════════════════════════════════════════════════════════════════════════
#   LLaVA-1.5-7B — chạy toàn bộ 700 ảnh, 5 methods
# ══════════════════════════════════════════════════════════════════════════════
run_llava() {
    banner "LLaVA-1.5-7B — 700 images, 5 methods (ckpt: lgvcd_new)"
    LOG="$LOG_DIR/llava_n700.log"
    LLAVA_OUT="results/llava/n700"
    mkdir -p "$LLAVA_OUT"

    LLAVA_BASE_ARGS=(
        --model-path llava-hf/llava-1.5-7b-hf
        --image-folder "$COCO_DIR"
        --question-file "$Q_700"
        --greedy
        --seed 42
        --max-new-tokens 256
        --min-new-tokens 64
        --cd-alpha 0.5
        --cd-beta 0.1
        --noise-step 500
        --empty-cache-every 1
    )
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    section "LLaVA — regular"
    python scripts/infer_llava.py \
        "${LLAVA_BASE_ARGS[@]}" \
        --answers-file "$LLAVA_OUT/regular.jsonl" \
        2>&1 | tee "$LOG"

    section "LLaVA — vcd (base CD)"
    python scripts/infer_llava.py \
        "${LLAVA_BASE_ARGS[@]}" \
        --use-cd --cd-method base \
        --answers-file "$LLAVA_OUT/vcd.jsonl" \
        2>&1 | tee -a "$LOG"

    section "LLaVA — lgvcd (lgvcd_new checkpoint)"
    python scripts/infer_llava.py \
        "${LLAVA_BASE_ARGS[@]}" \
        --use-cd --cd-method lgvcd \
        --mlp-checkpoint checkpoints/lgvcd_new/llava/best.pt \
        --mlp-stats checkpoints/lgvcd_new/llava/feature_stats.json \
        --answers-file "$LLAVA_OUT/lgvcd.jsonl" \
        2>&1 | tee -a "$LOG"

    section "LLaVA — icd"
    python scripts/infer_llava.py \
        "${LLAVA_BASE_ARGS[@]}" \
        --use-cd --cd-method icd \
        --answers-file "$LLAVA_OUT/icd.jsonl" \
        2>&1 | tee -a "$LOG"

    section "LLaVA — tavcd"
    python scripts/infer_llava.py \
        "${LLAVA_BASE_ARGS[@]}" \
        --use-cd --cd-method tavcd \
        --tavcd-checkpoint checkpoints/tavcd/llava/best.pt \
        --answers-file "$LLAVA_OUT/tavcd.jsonl" \
        2>&1 | tee -a "$LOG"

    chair_eval "$LLAVA_OUT" "LLaVA-1.5-7B (n700)" \
        "$LLAVA_OUT/chair_results.json" 2>&1 | tee -a "$LOG"
    echo "[$(ts)] LLaVA n700 done."
}

# ══════════════════════════════════════════════════════════════════════════════
#   Dispatch
# ══════════════════════════════════════════════════════════════════════════════
banner "VCD n700 Eval — target: $RUN_TARGET"
echo "  Repo : $REPO_DIR"
echo "  COCO : $COCO_DIR ($(ls -1 "$COCO_DIR"/*.jpg 2>/dev/null | wc -l) images)"

case "$RUN_TARGET" in
    blip2)     run_blip2 ;;
    moondream) run_moondream ;;
    qwen2vl)   run_qwen2vl ;;
    llava)     run_llava ;;
    all)       run_blip2; run_moondream; run_qwen2vl; run_llava ;;
    *)         echo "Unknown target: $RUN_TARGET"; exit 1 ;;
esac

# ── Final summary ─────────────────────────────────────────────────────────────
banner "n700 eval complete"
for entry in \
    "blip2_opt:BLIP-2 OPT-2.7B" \
    "moondream2:moondream2" \
    "qwen2vl2b:Qwen2-VL-2B" \
    "llava:LLaVA-1.5-7B"; do
    model="${entry%%:*}"; label="${entry##*:}"
    json="$REPO_DIR/results/$model/n700/chair_results.json"
    [ -f "$json" ] || continue
    echo ""; echo "  ── $label (n700) ──"
    python3 -c "
import json
data = json.load(open('$json'))
print('  {:8s}  {:>8s}  {:>8s}  {:>8s}'.format('Method','CHAIRs%','CHAIRi%','Recall%'))
print('  ' + '-'*38)
for m, r in data.items():
    print('  {:8s}  {:>8.1f}  {:>8.1f}  {:>8.1f}'.format(m, r['CHAIRs']*100, r['CHAIRi']*100, r['Recall']*100))
"
done
echo ""
echo "  Logs: $LOG_DIR/"
