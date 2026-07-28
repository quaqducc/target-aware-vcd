# Kết Quả LGVCD

## Phương pháp

LGVCD (Learning-Guided VCD) thay thế alpha cố định trong VCD bằng dự đoán từng bước từ MLP gate+magnitude nhỏ được huấn luyện trên logit traces caption.

- **Gate head**: nhị phân — có kích hoạt CD tại bước này không
- **Magnitude head**: 10-class trên grid alpha rời rạc `[-2.5, -2.0, ..., +2.5]`
- **Alpha lúc inference**: `sigmoid(gate) × E[mag_class]`, clip tại `alpha_clip`
- **Tín hiệu training**: các bước onset nơi token COCO object GT xuất hiện trong top-K logits

## Checkpoints

| Mô hình | Checkpoint | val_loss | Ghi chú |
|---------|-----------|---------|--------|
| Qwen-VL-Chat | `checkpoints/lgvcd/qwen/best.pt` | 0.849 | gate_multitask_cls |
| LLaVA-1.5-7B | `checkpoints/lgvcd/llava/best.pt` | — | gate_multitask_cls |

## Đánh giá CHAIR (Qwen-VL-Chat, n=500, CHAIRStrict, greedy, 2026-06-09)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Len |
|------------|---------|---------|---------|------------|-----|-----|
| Regular | 33.8 | 13.0 | 66.5 | 81.1 | 73.1 | 42.7 |
| VCD (alpha=0.5, beta=0.1) | 34.4 | 14.3 | 62.3 | 80.0 | 70.0 | 39.4 |
| **LGVCD** (alpha_clip=0.6) | **30.6** | **12.8** | 60.8 | **82.2** | 69.9 | 39.0 |

## Đánh giá CHAIR (Qwen2.5-VL-3B-Instruct, n=500, CHAIRStrict, greedy, Kaggle float16, 2026-06-09)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ |
|------------|---------|---------|---------|------------|
| Regular | 58.0 | 17.8 | 68.4 | 72.1 |
| VCD (alpha=0.5, beta=0.1) | 59.6* | 19.5* | 71.1* | 68.8* |
| ICD | 57.8* | 18.6* | 68.4* | 69.8* |
| **LGVCD** (alpha_clip=0.6) | **47.0** | **16.6** | 68.4 | **76.0** |
| TAVCD | 61.0 | 22.1 | 66.6 | 66.6 |

*VCD/ICD từ run B (local eval, regular=55.0) — chia sẻ cùng pattern so với regular của run đó.

## Đánh giá CHAIR (Qwen2-VL-2B-Instruct, n=500, CHAIRStrict, greedy)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | Checkpoint |
|------------|---------|---------|---------|------------|-----------|
| Regular | 56.4 | 15.7 | 73.5 | 71.6 | — |
| VCD | 56.2 | 15.7 | 72.5 | 70.0 | — |
| ICD | 56.4 | 15.0 | 72.6 | 70.3 | — |
| LGVCD *(old)* | 56.6 | 14.6 | 72.7 | 73.0 | Qwen-VL-Chat ckpt, 2026-06-11 |
| **LGVCD** | **53.4** | **14.9** | **73.1** | **73.7** | Qwen2-VL-2B ckpt, 2026-06-15 |

**Với model-specific checkpoint (gate_f1=0.076, mag_acc=0.310):** CHAIRs −3.0 pp, CHAIRi −0.8 pp, Precision +2.1 pp so với Regular. Cải thiện rõ rệt hơn so với dùng checkpoint Qwen-VL-Chat (CHAIRs +0.2 pp).

## Đánh giá CHAIR (InternVL2-2B, n=500, CHAIRStrict, greedy, Kaggle, 2026-06-15)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | Checkpoint |
|------------|---------|---------|---------|------------|-----------|
| Regular | 56.8 | — | — | — | — |
| VCD | 53.4 | — | — | — | — |
| ICD | 52.8 | — | — | — | — |
| LGVCD *(old)* | 58.2 | — | — | — | Qwen-VL-Chat ckpt |
| **LGVCD** | 59.0 | 16.7 | 69.3 | 71.0 | InternVL2-2B ckpt |

**Với model-specific checkpoint (gate_f1=0.035):** CHAIRs +2.2 pp — kém hơn Regular. Gate F1 quá thấp khiến model can thiệp không chính xác trên phần lớn các bước.

## Quan sát chính

**Qwen-VL-Chat:**
- LGVCD giảm CHAIRs 3.2 điểm và CHAIRi 0.2 điểm so với Regular.
- So với VCD: giảm CHAIRs 3.8 điểm, CHAIRi 1.5 điểm — MLP gate chặn được các bước CD gây nhiễu.

**Qwen2.5-VL-3B-Instruct:**
- LGVCD giảm CHAIRs **11.0 điểm** so với Regular (58.0 → 47.0) — cải thiện mạnh hơn so với Qwen-VL-Chat.
- Precision tăng +3.9 pp (72.1 → 76.0); Recall giữ nguyên (68.4).
- VCD và ICD đều kém hơn Regular trên model này — pattern nhất quán với literature.

**Qwen2-VL-2B-Instruct:**
- LGVCD với Qwen-VL-Chat checkpoint: CHAIRs +0.2 (không cải thiện), CHAIRi −1.1 pp, Precision +1.4 pp.
- LGVCD với model-specific checkpoint (gate_f1=0.076): CHAIRs **−3.0 pp**, Precision +2.1 pp — cải thiện rõ rệt khi dùng đúng checkpoint.
- VCD/ICD không cải thiện (pattern giống các model thế hệ mới khác).

**InternVL2-2B:**
- LGVCD với model-specific checkpoint (gate_f1=0.035): CHAIRs +2.2 pp — **kém hơn Regular**.
- Gate F1 cực thấp do chỉ có 8.7% feasible steps và ~226 gate+ training examples — không đủ tín hiệu.
- VCD/ICD standard hiệu quả hơn LGVCD trên model này (−3.4/−4.0 pp).

**Chung:**
- `alpha_clip=0.6` quan trọng: không clip → magnitude lớn làm mất ổn định sinh caption.
- LGVCD hiệu quả tỷ lệ thuận với gate F1: Qwen2.5 (unknown) > Qwen2-VL (0.076) >> InternVL2 (0.035).
- Feasibility rate thấp (<10%) trên các model thế hệ mới là nút thắt cổ chai cơ bản.
- Kết quả LLaVA-1.5-7B chưa có.
