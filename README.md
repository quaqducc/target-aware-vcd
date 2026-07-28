# VCD Thesis — Final Repo

Các phương pháp contrastive decoding thích nghi để giảm ảo giác trong mô hình ngôn ngữ thị giác.

## Phương pháp

| Phương pháp | Mô tả | Nguồn |
|-------------|-------|-------|
| **LGVCD** | MLP gate+magnitude dự đoán alpha theo từng bước từ 13 đặc trưng | Luận văn — phương pháp chính |
| **TAVCD** | MLP sign+scale (107 chiều) dựa trên labeling từ COCO-object onset | Luận văn — mở rộng thích nghi |
| VCD | Contrastive decoding alpha cố định (baseline) | Leng et al. 2023 |
| ICD | Instruction-contrastive decoding | Leng et al. 2024 |
| MaskCD | Che image-head làm nhánh negative | — |

## Cấu trúc Repository

```
checkpoints/
  lgvcd/{qwen,llava,internvl2,qwen2vl2b}/
    best.pt             # Checkpoint LGVCD đã train
    feature_stats.json  # Z-score stats khớp với checkpoint

  tavcd/{qwen,llava,internvl2,qwen2vl2b}/
    best.pt             # Checkpoint TAVCD đã train

methods/
  lgvcd/model.py        # AlphaGateMagnitudeClassifier (gate + magnitude head)
  lgvcd/controller.py   # AdaptiveAlphaController + build_controller()
  tavcd/model.py        # AlphaMLP (sign + scale)
  tavcd/controller.py   # TavcdController

baselines/
  vcd.py                # VCDConfig, build_vcd_negative_image()
  icd.py                # ICDState, build_icd_state()
  maskcd.py             # MaskCDController

vcd_core/               # Patch VCD sampling, noise, logits processor, decode utils

models/
  qwen_vl/              # Model files Qwen-VL-Chat
  llava_v15/            # Patch LLaVA-1.5

scripts/
  infer_qwen.py         # Inference Qwen-VL-Chat (regular / VCD / ICD / MaskCD / LGVCD / TAVCD)
  infer_llava.py        # Inference LLaVA-1.5
  infer_qwen25.py       # Inference Qwen2.5-VL
  infer_internvl2.py    # Inference InternVL2-2B
  train_lgvcd.py        # Huấn luyện MLP LGVCD
  train_tavcd.py        # Huấn luyện MLP TAVCD
  eval_chair.py         # Metric CHAIR (hallucination rate)
  eval_pope.py          # Metric POPE (accuracy / F1 từ prediction JSONL)
  compare_chair_metrics.py  # So sánh CHAIR giữa nhiều run (CSV diff)
  smoke_compare_qwen.py # Quick sanity check: chạy tất cả phương pháp trên 1 ảnh

eval_instances/         # COCO annotations cho CHAIR eval
  captions_val2014.json
  captions_train2014.json
  instances_val2014.json
  instances_train2014.json

eval_sets/              # Question JSONL + ảnh COCO subset
  demo/                 # Demo nhỏ (vài câu hỏi)
  n100/, n200/, n500/   # Subset 100/200/500 câu hỏi
  images/val2014/       # 500 ảnh COCO val2014 (gitignored, không push)

ablations/              # Cấu hình ablation LGVCD + kết quả CHAIR offline
reports/                # Bảng tổng kết kết quả từng phương pháp
docs/                   # Kiến trúc, pipeline huấn luyện, ghi chú thực nghiệm
```

## Bắt đầu nhanh

### Đánh giá CHAIR (Qwen-VL-Chat + LGVCD)

```bash
python scripts/infer_qwen.py \
  --model-path models_ckpt/Qwen-VL-Chat \
  --image-folder eval_sets/images/val2014 \
  --question-file eval_sets/n500/questions_500.jsonl \
  --use-cd --cd-beta 0.1 \
  --mlp-checkpoint checkpoints/lgvcd/qwen/best.pt \
  --mlp-stats checkpoints/lgvcd/qwen/feature_stats.json \
  --mlp-alpha-clip 0.6 \
  --answers-file outputs/qwen_lgvcd.jsonl

python scripts/eval_chair.py \
  --answers-file outputs/qwen_lgvcd.jsonl \
  --coco-path eval_instances \
  --save-path outputs/chair/qwen_lgvcd_chair.json
```

### So sánh nhanh tất cả phương pháp (1 ảnh)

```bash
python scripts/smoke_compare_qwen.py \
  --model-path models_ckpt/Qwen-VL-Chat \
  --image /path/to/image.jpg \
  --question "Describe this image." \
  --mlp-checkpoint checkpoints/lgvcd/qwen/best.pt \
  --mlp-stats checkpoints/lgvcd/qwen/feature_stats.json
```

### Đánh giá POPE

```bash
# Sau khi có JSONL predictions (label + pred_label mỗi dòng):
python scripts/eval_pope.py \
  --pred-dir outputs/pope \
  --prefix qwen_lgvcd

# Hoặc file đơn lẻ:
python scripts/eval_pope.py --pred-file outputs/pope/qwen_lgvcd_random.jsonl
```

### So sánh CHAIR giữa các method

```bash
python scripts/compare_chair_metrics.py \
  --pairs regular=outputs/chair/regular.json \
          vcd=outputs/chair/vcd.json \
          lgvcd=outputs/chair/lgvcd.json
```

### Cài đặt

```bash
# Qwen / InternVL2 / Qwen2.5-VL
pip install -r requirements.txt

# LLaVA-1.5 (thêm transformers>=4.36, bitsandbytes)
pip install -r requirements-llava.txt
```

## Tài liệu

- [Codebase Map](CODEBASE_MAP.md) — mục lục tra cứu nhanh theo chủ đề
- [Defense Mods](DEFENSE_MODS.md) — hướng dẫn thay đổi tham số / thêm print
- [Kiến trúc](docs/architecture.md) — không gian đặc trưng, thiết kế mô hình
- [Pipeline huấn luyện](docs/training_pipeline.md) — lệnh chạy từng bước
- [Ghi chú thực nghiệm](docs/experimental_notes.md) — phát hiện chính, bug đã sửa
- [Ablations](ablations/README.md) — nghiên cứu ablation LGVCD
- [Báo cáo kết quả](reports/) — bảng kết quả từng phương pháp
