# Ablation Study — LGVCD Training Variants

## Setup

- **Model**: Qwen-VL-Chat, greedy decoding
- **Eval**: CHAIRStrict, n=200
- **Data**: Qwen logit traces, 33,716 train / 7,308 val steps
- **Base config**: gate_multitask_cls, shared trunk, lr=0.001, batch=512, epochs=12, label_smoothing=0.1

## Kết Quả (n=200, CHAIRStrict)

| Experiment | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | F1 ↑ | Thay đổi so với baseline |
|-----------|---------|---------|---------|-----|------------------------|
| **baseline_shared** | **30.5** | **13.8** | 56.6 | 66.7 | — (best) |
| improve_mag_sampler | 31.5 | **13.5** | 56.0 | 66.3 | WeightedRandomSampler |
| arch_regression | 32.5 | 14.6 | **58.0** | **66.8** | mag head = Linear(64,1) regression |
| arch_hallu_aux | 35.0 | 15.1 | 56.9 | 66.0 | + auxiliary hallu loss (λ=0.2) |
| improve_softlabel_tau05 | 35.0 | 15.0 | 56.3 | 65.9 | soft mag labels (τ=0.5) |
| improve_posw8 | 36.0 | 17.5 | 54.1 | 63.5 | focal_pos_weight=8 |
| improve_smooth025 | 38.5 | 15.2 | 56.4 | 65.5 | label_smoothing=0.25 |

## Phân Tích

### baseline_shared — Optimal

Config mặc định (CE loss + label_smoothing=0.1, shared trunk) cho kết quả tốt nhất về CHAIRs.
Không có improvement nào cải thiện cả CHAIRs lẫn CHAIRi đồng thời.

### improve_mag_sampler — Trade-off

WeightedRandomSampler giúp CHAIRi (-0.3) nhưng làm CHAIRs tệ hơn (+1.0).
Gate kích hoạt nhiều bước hơn → giảm hallucination từng token nhưng tăng câu có hallucination.

### arch_regression — Recall cao, CHAIRs xấu hơn

Regression head sinh ra caption dài hơn (unconstrained magnitude) → Recall tốt nhất (58.0)
nhưng đồng thời CHAIRs tệ hơn baseline (+2.0). Classification grid [-2.5, +2.5] kiểm soát magnitude tốt hơn.

### arch_hallu_aux — Auxiliary loss conflict

Thêm auxiliary hallucination prediction head (λ_hallu=0.2) làm tệ đáng kể (+4.5 CHAIRs).
Hallucination detection và magnitude prediction là hai tín hiệu conflict: gate đã học khi nào kích hoạt CD,
auxiliary head cố "explain" hallucination từ features khác → gradient conflict.

### improve_posw8 — Overtraining gate

focal_pos_weight=8 làm gate kích hoạt quá nhiều, tăng CHAIRi mạnh (+3.7).
Tín hiệu onset vốn đã sparse — overweight positive examples làm model nhạy cảm quá với mọi step.

### improve_smooth025 — Over-smoothing

Label smoothing 0.25 làm mờ signal phân biệt magnitude classes → mất khả năng dự đoán chính xác
cần kích hoạt hay không. CHAIRs cao nhất (38.5), tệ hơn baseline 8.0 điểm.

### improve_softlabel_tau05 — Soft labels không hiệu quả

Soft label với τ=0.5 phân phối mass sang adjacent alpha classes. Với discrete grid [-2.5, +2.5],
adjacent classes mang ý nghĩa vật lý khác biệt → soft assignment không phản ánh uncertainty thực tế.

## Kết Luận

**Gate+magnitude classification với CE + label_smoothing=0.1 là sweet spot.**

1. Classification grid kiểm soát magnitude output tốt hơn regression
2. Standard label smoothing (0.1) đủ để regularize — không cần soft labels
3. Auxiliary objectives và resampling không giúp ích — tín hiệu onset đã clean
4. Checkpoint `checkpoints/lgvcd/qwen/best.pt` (= baseline_shared) là checkpoint tốt nhất
