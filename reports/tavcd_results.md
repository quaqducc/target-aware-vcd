# Kết Quả TAVCD

## Phương pháp

TAVCD (Token-Adaptive VCD) dự đoán alpha từng bước dưới dạng tích sign × scale:

- **Sign head**: 3-class — {flip, neutral, keep}
- **Scale head**: sigmoid → w ∈ (0,1), scale thành 2×w ∈ (0,2)
- **Alpha**: `alpha_base × (keep − flip) × 2w`
- **Không gian đặc trưng**: 107 chiều (3K+11, K=32) — hình học top-K căn chỉnh + entropy + lịch sử 5 bước
- **Tín hiệu training**: V3 theorem labeling dùng g* (token GT tốt nhất) vs. h* (token COCO hallucination tốt nhất)

## Nghiên cứu Class Imbalance: Huấn luyện trên LLaVA-1.5

Tập dữ liệu: 4,326 bước từ 5,000 caption LLaVA  
Phân phối class: flip=83 (1.9%), neutral=4,150 (95.9%), keep=93 (2.1%)

| Phương pháp | val_balance | te_recall_flip | te_recall_keep | **te_balance** |
|------------|------------|--------------|--------------|--------------|
| plain (không weighting) | 0.105 | 0.000 | 0.000 | 0.000 |
| sampler (WeightedRandomSampler) | 0.520 | 0.538 | 0.500 | 0.519 |
| focal (gamma=2, không weights) | 0.000 | 0.077 | 0.000 | 0.000 |
| focal_weighted (gamma=2 + weights) | 0.541 | 0.615 | 0.563 | 0.588 |
| **weighted (class_weight CE)** | **0.581** | **0.615** | **0.688** | **0.649** |

**Tốt nhất**: CrossEntropyLoss với class weight tần suất nghịch đảo.  
**Phát hiện chính**: Focal loss đơn thuần thất bại với imbalance 96% — cần kết hợp class weights mới hiệu quả.

## Checkpoints

| Mô hình | Checkpoint | val_balance | Ghi chú |
|---------|-----------|------------|--------|
| Qwen-VL-Chat | `checkpoints/tavcd/qwen/best.pt` | — | topk=32, input_dim=107 |
| LLaVA-1.5-7B | `checkpoints/tavcd/llava/best.pt` | 0.581 | weighted CE, te_balance=0.649 |

## Đánh giá CHAIR (Qwen-VL-Chat, n=500, CHAIRStrict, greedy, 2026-06-09)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Len |
|------------|---------|---------|---------|------------|-----|-----|
| Regular | 33.8 | 13.0 | 66.5 | 81.1 | 73.1 | 42.7 |
| VCD (alpha=0.5, beta=0.1) | 34.4 | 14.3 | 62.3 | 80.0 | 70.0 | 39.4 |
| **TAVCD** | **30.8** | **12.3** | 61.3 | **82.1** | 70.2 | 39.7 |

- TAVCD giảm CHAIRs 3.0 điểm và CHAIRi 0.7 điểm so với Regular; CHAIRi thấp nhất trong tất cả methods.
- Trade-off Recall tương tự LGVCD (~5 điểm thấp hơn Regular).

## Đánh giá CHAIR (Qwen2.5-VL-3B-Instruct, n=500, CHAIRStrict, greedy, Kaggle float16, 2026-06-09)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ |
|------------|---------|---------|---------|------------|
| Regular | 58.0 | 17.8 | 68.4 | 72.1 |
| VCD | 59.6 | 19.5 | 71.1 | 68.8 |
| **LGVCD** | **47.0** | **16.6** | 68.4 | **76.0** |
| TAVCD | 61.0 | 22.1 | 66.6 | 66.6 |

- TAVCD kém hơn Regular (+3.0 CHAIRs) trên Qwen2.5-VL — ngược với kết quả trên Qwen-VL-Chat.
- Khả năng: checkpoint TAVCD được train trên Qwen-VL-Chat logit distribution, không transfer tốt sang Qwen2.5-VL (vocab và visual token format khác).

## Training trên Qwen2-VL-2B và InternVL2-2B (2026-06-15)

Checkpoint mới huấn luyện trực tiếp trên logit traces của từng model:

| Mô hình | val_balance | te_balance | Checkpoint | Strategy |
|---------|------------|-----------|-----------|---------|
| Qwen2-VL-2B | 0.597 | 0.546 | `checkpoints/tavcd/qwen2vl2b/best.pt` | focal_weighted |
| InternVL2-2B | 0.556 | 0.496 | `checkpoints/tavcd/internvl2/best.pt` | focal_weighted |

**focal_weighted** (gamma=2 + class weights) chiến thắng trên cả hai model, nhất quán với kết quả LLaVA-1.5.

## Đánh giá CHAIR (Qwen2-VL-2B-Instruct, n=500, CHAIRStrict, greedy, Kaggle, 2026-06-15)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | Checkpoint |
|------------|---------|---------|---------|------------|-----------|
| Regular | 56.4 | 15.7 | 73.5 | 71.6 | — |
| VCD | 56.2 | 15.7 | 72.5 | 70.0 | — |
| ICD | 56.4 | 15.0 | 72.6 | 70.3 | — |
| TAVCD *(old)* | — | — | — | — | Qwen-VL-Chat ckpt |
| **TAVCD** | 56.6 | 19.2 | 68.0 | 67.0 | Qwen2-VL-2B ckpt |

- TAVCD model-specific: CHAIRs không đổi (+0.2), CHAIRi tăng +3.5 pp, Recall/Precision giảm ~5-4 pp — kém hơn Regular.
- Mặc dù val_balance=0.597 cao nhất trong các model thế hệ mới, model không cải thiện CHAIR khi inference.

## Đánh giá CHAIR (InternVL2-2B, n=500, CHAIRStrict, greedy, Kaggle, 2026-06-15)

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | Checkpoint |
|------------|---------|---------|---------|------------|-----------|
| Regular | 56.8 | — | — | — | — |
| VCD | 53.4 | — | — | — | — |
| ICD | 52.8 | — | — | — | — |
| TAVCD *(old)* | 57.2 | — | — | — | Qwen-VL-Chat ckpt |
| **TAVCD** | **55.4** | **16.3** | 68.1 | 70.5 | InternVL2-2B ckpt |

- TAVCD model-specific: CHAIRs −1.4 pp so với Regular — phương pháp adaptive tốt nhất trên InternVL2.
- Kém hơn VCD/ICD standard (−3.4/−4.0 pp) nhưng cải thiện so với Qwen-VL-Chat checkpoint (+0.4 vs −1.8 pp).

## Kết luận

| Model | TAVCD CHAIRs | vs Regular | vs VCD | Nhận xét |
|-------|------------|-----------|--------|---------|
| Qwen-VL-Chat | 30.8 | −3.0 | −3.6 | Tốt nhất — train/test cùng model |
| Qwen2.5-VL-3B | 61.0 | +3.0 | +1.4 | Cross-model transfer thất bại |
| Qwen2-VL-2B | 56.6 | +0.2 | +0.4 | Model-specific ckpt: không cải thiện |
| InternVL2-2B | 55.4 | −1.4 | +2.0 | Model-specific ckpt: cải thiện nhẹ |

**Xu hướng**: TAVCD hiệu quả nhất trên Qwen-VL-Chat (kiến trúc dạng cũ, attention pattern rõ ràng hơn). Các model thế hệ mới (Qwen2-VL, InternVL2) có logit distribution khác, làm giảm tín hiệu signal cho TAVCD.

## Hạn chế đã biết

1. **Tín hiệu thưa**: Chỉ 176/239,810 bước có nhãn không phải neutral (0.07%) — mô hình kích hoạt rất hiếm.
2. **Suy ngược contrastive**: LLaVA logits thu thập với `neg_topk_mode="independent"` cần đảo ngược toán học (`neg = ((1+α)·pos − cd) / α`) để phục hồi logit neg căn chỉnh cho labeling.
3. **Lỗi entropy NaN**: LLaVA logging ghi NaN entropy — sửa tại training time bằng cách tính entropy top-K từ logit slice có sẵn.
