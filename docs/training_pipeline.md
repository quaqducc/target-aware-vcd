# Pipeline Huấn Luyện

## Pipeline LGVCD (Qwen hoặc LLaVA)

### 1. Thu thập step logits (GPU)

Chạy inference với `--log-jsonl` để ghi lại top-K logits từng bước khi sinh caption:

```bash
python scripts/infer_qwen.py \
  --model-path Qwen/Qwen-VL-Chat \
  --use-cd --noise-step 500 --cd-alpha 0.5 --cd-beta 0.1 \
  --log-jsonl data/qwen_steps.jsonl --log-topk 50 \
  --question-file MSCOCO_DATA/mscoco_questions_4500.jsonl \
  --answers-file /dev/null
```

### 2. Đánh dấu onset (CPU, ~5 phút)

Xác định các bước mà token COCO object GT xuất hiện lần đầu trong top-K:

```bash
python scripts/mark_onsets.py \
  --logits data/qwen_steps.jsonl \
  --answers data/qwen_answers.jsonl \
  --coco-path MSCOCO_DATA/annotations \
  --out data/qwen_onsets.parquet
```

### 3. Trích xuất đặc trưng (CPU, ~10 phút)

Xây dựng vector đặc trưng 13 chiều từ step logit JSONL:

```bash
python scripts/extract_features.py \
  --logit-file data/qwen_steps.jsonl \
  --out-dir data/qwen/
```

Đầu ra: `data/qwen/features.parquet` + `data/qwen/feature_stats.json`

### 4. Xây dựng nhãn (CPU, ~5 phút)

```bash
python scripts/build_labels.py \
  --logits data/qwen_steps.jsonl \
  --onsets data/qwen_onsets.parquet \
  --out data/qwen/labels.parquet \
  --model-path Qwen/Qwen-VL-Chat \
  --coco-path MSCOCO_DATA/annotations
```

### 5. Huấn luyện MLP (CPU, ~5 phút)

```bash
python scripts/train_lgvcd.py \
  --features data/qwen/features.parquet \
  --labels data/qwen/labels.parquet \
  --stats data/qwen/feature_stats.json \
  --out-ckpt checkpoints/lgvcd/qwen/best.pt
```

---

## Pipeline TAVCD (LLaVA)

### 1. Thu thập step logits (GPU) — giống bước 1 của LGVCD

LLaVA: dùng `infer_llava.py` với `--log-jsonl`.

### 2. Relabel cho TAVCD (CPU, ~20 phút)

```bash
python scripts/relabel_llava_tavcd.py \
  --jsonl data/llava_steps.jsonl \
  --out data/llava/tavcd_dataset.parquet \
  --model-path llava-hf/llava-1.5-7b-hf \
  --topk 32
```

**Lưu ý**: LLaVA logits dùng `neg_topk_mode="independent"` — logit neg căn chỉnh
được suy ra từ contrastive logits qua: `neg = ((1+α)·pos − cd) / α`.

### 3. Huấn luyện TAVCD MLP (CPU, ~3 phút)

```bash
python scripts/train_tavcd.py \
  --data data/llava/tavcd_dataset.parquet \
  --experiment weighted \
  --out-dir checkpoints/tavcd/llava/
```

Dùng `--experiment all` để so sánh tất cả chiến lược xử lý class imbalance.

---

## Inference

### Đánh giá CHAIR

```bash
# LGVCD trên LLaVA
python scripts/infer_llava.py \
  --model-path llava-hf/llava-1.5-7b-hf \
  --use-cd --cd-alpha 0.5 --cd-beta 0.1 \
  --mlp-checkpoint checkpoints/lgvcd/llava/best.pt \
  --mlp-stats data/llava/feature_stats.json \
  --mlp-alpha-clip 0.6 \
  --answers-file outputs/llava_lgvcd.jsonl

# TAVCD trên LLaVA
python scripts/infer_llava.py \
  --model-path llava-hf/llava-1.5-7b-hf \
  --use-cd --cd-method tavcd --cd-alpha 0.5 --cd-beta 0.1 \
  --tavcd-checkpoint checkpoints/tavcd/llava/best.pt \
  --answers-file outputs/llava_tavcd.jsonl

# Tính điểm CHAIR
python scripts/eval_chair.py \
  --answers-file outputs/llava_lgvcd.jsonl \
  --save-path outputs/chair/llava_lgvcd_chair.json
```
