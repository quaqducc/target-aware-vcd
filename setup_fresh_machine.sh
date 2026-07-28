#!/usr/bin/env bash
# =============================================================
# Full setup on a fresh GPU cloud machine — Python 3.11 venv.
# Usage:
#   bash setup_fresh_machine.sh
#
# Expects:
#   - /workspace/Final Repo.zip   (upload trước khi chạy)
#   - CUDA driver đã cài (vast.ai / runpod đều có sẵn)
# =============================================================
set -e
WORKSPACE=/workspace
REPO="$WORKSPACE/Final Repo"
VENV="$WORKSPACE/venv_qwen"
MODEL="$WORKSPACE/Qwen-VL-Chat"
COCO="$WORKSPACE/coco/val2014"

# ── 1. Unzip repo ────────────────────────────────────────────
echo "=== [1/6] Unzip repo ==="
if [ ! -d "$REPO" ]; then
    unzip -q "$WORKSPACE/Final Repo.zip" -d "$WORKSPACE"
    echo "  Unzipped OK"
else
    echo "  Already exists, skip"
fi

# ── 2. Đảm bảo Python 3.11 có sẵn ──────────────────────────
echo "=== [2/6] Python 3.11 + venv ==="

# Kiểm tra python3.11 sẵn chưa
if ! command -v python3.11 &>/dev/null; then
    echo "  python3.11 not found — installing via deadsnakes PPA..."
    apt-get update -qq
    apt-get install -y -qq software-properties-common
    add-apt-repository -y ppa:deadsnakes/ppa
    apt-get update -qq
    apt-get install -y -qq python3.11 python3.11-venv python3.11-dev
fi
echo "  $(python3.11 --version)"

# Tạo venv với Python 3.11
if [ ! -d "$VENV" ]; then
    python3.11 -m venv "$VENV"
    echo "  venv created at $VENV"
else
    echo "  venv already exists, skip"
fi
source "$VENV/bin/activate"

pip install -q --upgrade pip

# ── PyTorch (CUDA 12.1) — cùng với setup_qwen.sh ────────────
echo "  Installing PyTorch CUDA 12.1..."
pip install -q torch torchvision \
    --index-url https://download.pytorch.org/whl/cu121

# ── Qwen-VL-Chat deps — giống hệt setup_qwen.sh ─────────────
echo "  Installing Qwen-VL-Chat dependencies..."
pip install -q \
    "transformers==4.31.0" \
    "tokenizers==0.13.3" \
    "accelerate==0.21.0" \
    "einops==0.6.1" \
    "tiktoken" \
    "bitsandbytes>=0.43.0" \
    "matplotlib" \
    "Pillow" \
    "tqdm" \
    "numpy" \
    "requests" \
    "pandas>=2.0" \
    "pyarrow>=14.0" \
    "scikit-learn" \
    "pycocotools" \
    "nltk>=3.8" \
    "huggingface_hub>=0.20.0" \
    "wandb>=0.17"

# NLTK data
echo "  Downloading NLTK data..."
python - <<'PYEOF'
import nltk
for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger',
            'averaged_perceptron_tagger_eng', 'wordnet']:
    nltk.download(pkg, quiet=True)
    print(f"  nltk/{pkg} OK")
PYEOF

# Smoke check
python - <<'PYEOF'
import torch, transformers, tiktoken, einops
print(f"  torch        {torch.__version__}  CUDA={torch.cuda.is_available()}")
print(f"  transformers {transformers.__version__}")
print(f"  tiktoken     {tiktoken.__version__}")
print(f"  einops       {einops.__version__}")
PYEOF

# ── 3. Download Qwen-VL-Chat model ───────────────────────────
echo "=== [3/6] Download Qwen-VL-Chat ==="
if [ ! -f "$MODEL/config.json" ]; then
    huggingface-cli download Qwen/Qwen-VL-Chat \
        --local-dir "$MODEL" \
        --local-dir-use-symlinks False
else
    echo "  Model already at $MODEL, skip"
fi

# ── 4. Download COCO val2014 images (Case A) ─────────────────
echo "=== [4/6] Download COCO images ==="
mkdir -p "$COCO"
COCO_BASE="http://images.cocodataset.org/val2014"
for ID in 264420 101636 40881 20147 137578 253624 \
           13220 13333 41633 48196 48692 57222 67213 \
           67959 88031 120648 137830 155732 156372 217957 \
           225225 266151 269280 278032 449594 465591 469609 \
           486175 497514 497555 500703; do
    FNAME=$(printf "COCO_val2014_%012d.jpg" $ID)
    wget -q -nc -P "$COCO" "$COCO_BASE/$FNAME"
done
echo "  $(ls $COCO | wc -l) images ready"

# ── 5. Tạo question file ──────────────────────────────────────
echo "=== [5/6] Create question file ==="
cat > /tmp/q1.jsonl <<'EOF'
{"question_id":264420,"image":"COCO_val2014_000000264420.jpg","text":"Describe this image in detail."}
{"question_id":101636,"image":"COCO_val2014_000000101636.jpg","text":"Describe this image in detail."}
EOF
echo "  /tmp/q1.jsonl ready (2 images)"

# ── 6. Regular inference ──────────────────────────────────────
echo "=== [6/6] Regular inference ==="
cd "$REPO"
TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -u scripts/infer_qwen.py \
    --model-path "$MODEL" \
    --image-folder "$COCO" \
    --question-file /tmp/q1.jsonl \
    --max-new-tokens 200 --greedy \
    --answers-file /tmp/out_regular.jsonl 2>&1 | tee /tmp/infer_log.txt

echo ""
echo "=== Results ==="
python - <<'PYEOF'
import json
for line in open("/tmp/out_regular.jsonl"):
    r = json.loads(line)
    print(f"\n[img {r['question_id']}]")
    print(r['text'])
PYEOF

echo ""
echo "=== Done ==="
echo "Next time: source $VENV/bin/activate"
