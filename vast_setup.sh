#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════════
#   vast_setup.sh  — One-shot environment setup trên vast.ai server
#   Chạy một lần sau khi clone repo hoặc scp lên server.
#
#   Usage:
#     bash vast_setup.sh [COCO_IMAGE_DIR]
#     bash vast_setup.sh /workspace/coco_val2014
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
COCO_DIR="${1:-/workspace/coco_val2014}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  VCD Eval Setup"
echo "  Repo  : $REPO_DIR"
echo "  COCO  : $COCO_DIR  (sẽ download nếu chưa có)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 1. Python packages ────────────────────────────────────────────────────────
echo ""
echo "[1/4] Installing Python packages..."
pip install -q \
    "transformers>=4.44.2" \
    "accelerate" \
    "einops" \
    "Pillow" \
    "tqdm" \
    "pandas" \
    "pyarrow" \
    "nltk" \
    "matplotlib" \
    "torch" \
    "torchvision" \
    "qwen-vl-utils"

echo "      Packages installed."

# ── 2. NLTK data ─────────────────────────────────────────────────────────────
echo ""
echo "[2/4] Downloading NLTK data..."
python3 -c "
import nltk
for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger',
            'averaged_perceptron_tagger_eng', 'wordnet', 'omw-1.4']:
    try:
        nltk.download(pkg, quiet=True)
        print(f'  OK: {pkg}')
    except Exception as e:
        print(f'  SKIP {pkg}: {e}')
"

# ── 3. COCO val2014 images ────────────────────────────────────────────────────
echo ""
echo "[3/4] Checking COCO val2014 images..."
if [ -d "$COCO_DIR" ] && [ "$(ls -1 "$COCO_DIR"/*.jpg 2>/dev/null | wc -l)" -gt "1000" ]; then
    echo "      Found $(ls -1 "$COCO_DIR"/*.jpg | wc -l) images in $COCO_DIR — OK"
else
    echo "      Not found. Downloading COCO val2014 (~6.3 GB)..."
    mkdir -p "$COCO_DIR"
    cd "$COCO_DIR"
    wget -q --show-progress \
        http://images.cocodataset.org/zips/val2014.zip \
        -O val2014.zip
    echo "      Extracting..."
    unzip -q val2014.zip
    mv val2014/* . 2>/dev/null || true
    rmdir val2014 2>/dev/null || true
    rm val2014.zip
    cd "$REPO_DIR"
    echo "      COCO val2014 ready: $COCO_DIR"
fi

# ── 4. HuggingFace cache warm (optional dry-run) ─────────────────────────────
echo ""
echo "[4/4] Pre-downloading HuggingFace model configs (weights download on first run)..."
python3 -c "
from huggingface_hub import snapshot_download
import os
cache = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
print(f'  HF cache: {cache}')
# Only download config/tokenizer files (ignore_patterns skips large weight files)
for repo in ['Salesforce/blip2-opt-2.7b', 'vikhyatk/moondream2']:
    try:
        snapshot_download(repo,
            ignore_patterns=['*.bin', '*.safetensors', '*.pt', '*.gguf'],
            local_files_only=False)
        print(f'  Config/tokenizer cached: {repo}')
    except Exception as e:
        print(f'  Skip {repo}: {e}')
" 2>/dev/null || echo "      HF pre-cache skipped (will download on first model.from_pretrained call)"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup complete!"
echo "  Eval (3 models):"
echo "    bash vast_run_eval.sh $COCO_DIR"
echo ""
echo "  Train LGVCD for Qwen2-VL-2B (optional, ~2–3h):"
echo "    bash vast_run_train.sh $COCO_DIR 3000"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
