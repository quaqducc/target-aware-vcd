# VCD Thesis — Final Repo

> **Bàn giao / Handover:** đọc [HANDOVER.md](HANDOVER.md) trước: tình trạng dự án, cách lấy dữ liệu
> (`scripts/restore_backup.py`), lệnh đã kiểm chứng, các vấn đề đã biết. Một số mô tả bên dưới
> (ví dụ "13 đặc trưng") thuộc phiên bản cũ; code hiện tại dùng 10 đặc trưng.

Các phương pháp contrastive decoding thích nghi để giảm ảo giác trong mô hình ngôn ngữ thị giác.

## Phương pháp

| Phương pháp | Mô tả | Nguồn |
|-------------|-------|-------|
| **LGVCD** | MLP gate+magnitude dự đoán alpha theo từng bước từ 10 đặc trưng (bản luận văn: 13) | Phương pháp chính (bài ICLR gọi là TAVCD) |
| **TAVCD** (trong code) | MLP sign+scale (107 chiều) dựa trên labeling từ COCO-object onset | Phương pháp cũ, khác với TAVCD của bài ICLR |
| VCD | Contrastive decoding alpha cố định (baseline) | Leng et al. 2023 |
| ICD | Instruction-contrastive decoding | Leng et al. 2024 |
| MaskCD | Che image-head làm nhánh negative | — |

## Cấu trúc Repository

```
checkpoints/
  lgvcd/{blip2_opt,llava,moondream2,qwen2vl2b,qwen_chat}/
    best.pt             # Checkpoint LGVCD đã train (10 đặc trưng, lưới alpha 40 lớp)
    feature_stats.json  # Z-score stats khớp với checkpoint

  lgvcd_old/{internvl2,qwen}/   # Bản 13 đặc trưng của luận văn, không dùng được với controller hiện tại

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
  --use-cd --cd-alpha 0.5 --cd-beta 0.1 --noise-step 500 --greedy --seed 42 \
  --mlp-checkpoint checkpoints/lgvcd/qwen_chat/best.pt \
  --mlp-stats checkpoints/lgvcd/qwen_chat/feature_stats.json \
  --answers-file outputs/qwen_lgvcd.jsonl

python scripts/eval_chair.py \
  --cap_file outputs/qwen_lgvcd.jsonl \
  --image_id_key question_id --caption_key text \
  --cache chair_strict.pkl --coco_path eval_instances \
  --save_path outputs/chair/qwen_lgvcd_chair.json
```

### So sánh nhanh tất cả phương pháp (Qwen-VL-Chat)

```bash
python scripts/smoke_compare_qwen.py \
  --coco-images eval_sets/images/val2014 \
  --model-path models_ckpt/Qwen-VL-Chat \
  --only-methods regular,vcd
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

- [Handover](HANDOVER.md) — tài liệu bàn giao đầy đủ (đọc đầu tiên)
- [Data manifest](docs/handover/DATA_MANIFEST.md) — các file dữ liệu ngoài git, checksum, cách khôi phục
- [Codebase Map](CODEBASE_MAP.md) — mục lục tra cứu nhanh theo chủ đề
- [Kiến trúc](docs/architecture.md) — không gian đặc trưng, thiết kế mô hình
- [Pipeline huấn luyện](docs/training_pipeline.md) — lệnh chạy từng bước
- [Ghi chú thực nghiệm](docs/experimental_notes.md) — phát hiện chính, bug đã sửa
- [Ablations](ablations/README.md) — nghiên cứu ablation LGVCD
- [Báo cáo kết quả](reports/) — bảng kết quả từng phương pháp
