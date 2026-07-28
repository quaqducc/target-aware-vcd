# Ablations — LGVCD trên Qwen-VL-Chat

## Thiết lập

- **Mô hình**: Qwen-VL-Chat (local)
- **Dữ liệu**: MSCOCO val2014, 500 mẫu seed 42 (CHAIR) / 300 mẫu (offline)
- **Không gian đặc trưng**: 13 chiều (xem `docs/architecture.md`)
- **Dữ liệu training**: val4500 (4,500 ảnh COCO, seed 43)

## Các cấu hình

Xem `configs.json` để biết thông số đầy đủ. Tóm tắt:

| Run | Thay đổi chính | val_loss |
|-----|---------------|---------|
| `baseline_shared` | Shared trunk mặc định, mag_cls | 1.762 |
| `improve_posw8` | focal_pos_weight=8 | — |
| `improve_smooth025` | label_smoothing=0.25 | — |
| `improve_softlabel_tau05` | Soft mag labels tau=0.5 | — |
| `improve_mag_sampler` | WeightedRandomSampler | — |
| `arch_split_trunk` | Trunk gate/mag riêng biệt | — |
| `arch_regression` | Magnitude dưới dạng regression (val_loss tốt nhất=0.47) | 0.470 |
| `arch_hallu_aux` | + Đầu auxiliary hallucination | — |

## Kết quả CHAIR (offline, 300 mẫu)

Xem `results/offline_compare.csv`. Phát hiện chính: cải thiện so với baseline rất khiêm tốn (±0.01 trên CHAIRi).  
`arch_regression` đạt CHAIRs tốt nhất (0.696) nhưng dùng inference path khác.

## Phát hiện chính

1. Không gian 13 chiều nắm bắt đủ tín hiệu để kích hoạt CD đúng bước — thay đổi kiến trúc thêm mang lại hiệu quả giảm dần.
2. 82% ảo giác trong tập dữ liệu này không thể tiếp cận bởi bất kỳ biến thể VCD nào (không có tín hiệu căn chỉnh image–text).
3. Weighted sampler và label smoothing có tác động biên trên CHAIR metrics offline dù cải thiện val_loss.

## Checkpoint cuối

`checkpoints/lgvcd/qwen/best.pt` — `gate_multitask_cls`, `variant_b` (val_loss=0.849).  
Chọn thay vì `arch_regression` vì tương thích với inference path chuẩn.
