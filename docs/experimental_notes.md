# Ghi Chú Thực Nghiệm

Các phát hiện quan trọng và quan sát không rõ ràng tích lũy trong quá trình phát triển.

---

## LLaVA logit collection: neg_topk độc lập

LLaVA step logits được thu thập với `neg_topk_mode="independent"` — 50 token top trong nhánh neg được chọn theo rank logit neg, không theo rank pos. Điều này làm cho việc căn chỉnh đặc trưng trực tiếp không khả thi vì token COCO object xuất hiện trong `pos_topk` hầu như không bao giờ xuất hiện trong `neg_topk` (50 token chồng lấp từ vocab 32K).

**Cách sửa**: Suy ngược logit neg căn chỉnh từ contrastive logits đã lưu:
```
cd = pos + α*(pos − neg)  →  neg = ((1+α)*pos − cd) / α
```
Kiểm tra số học: sai số làm tròn ≤ 0.03 đơn vị logit so với logit neg thực tế.

---

## LLaVA entropy NaN bug

Script thu thập logit LLaVA ghi `entropy.pos = NaN` và `entropy.neg = NaN` cho tất cả các bước. Nguyên nhân gốc: `torch.special.entr()` được gọi trên logit thô thay vì xác suất.

**Ảnh hưởng đến training**: `build_support_from_step()` trong pipeline LGVCD tính lại entropy từ logit thô nên không bị ảnh hưởng. Script relabeling TAVCD (`relabel_llava_tavcd.py`) cũng tính lại entropy top-K từ các logit slice có sẵn.

---

## TAVCD training: early stopping collapse

Dùng `val_recall_flip` làm tiêu chí lưu checkpoint gây collapse ngay epoch 1: mô hình học cách dự đoán "flip" cho tất cả trường hợp không phải neutral → recall_flip=1.0 → lưu checkpoint ngay → patience không bao giờ tăng.

**Cách sửa**: Lưu dựa trên trung bình điều hòa (harmonic mean) của val_recall_flip × val_recall_keep. Tránh collapse về một class và tạo checkpoint cân bằng.

---

## Dữ liệu TAVCD thưa trên LLaVA

Chỉ 176 trong 239,810 bước (0.07%) có nhãn TAVCD không phải neutral. Nguyên nhân: labeling V3 của TAVCD yêu cầu cả g* (token GT tốt nhất) và h* (token COCO hallucination tốt nhất) đều phải nằm trong pos_topk-32. LLaVA captioning chủ yếu sinh token ngữ pháp/fluency nên token COCO object hiếm khi xuất hiện trong top-32.

**Hệ quả**: TAVCD kích hoạt trên <0.1% bước lúc inference → tác động thực tế gần bằng không. LGVCD nên là phương pháp thích nghi chính cho LLaVA.

---

## Class imbalance: weighted CE tốt hơn focal loss

Với 95.9% neutral, focal loss (γ=2) đơn thuần vẫn collapse — class chiếm ưu thế chèn ép gradient signal dù có down-weighting. Thêm class weight tần suất nghịch đảo vào CrossEntropyLoss là đủ và vượt trội tất cả chiến lược khác (test balance: 0.649 vs. 0.588 cho focal_weighted, 0.519 cho sampler-only).

---

## Lỗi ICD attention_mask (vcd_core/sample.py)

`ICDState` lưu `attention_mask_icd` riêng khỏi `model_kwargs_icd` để tránh mask bị ghi đè bởi `_update_model_kwargs_for_generation`. Tuy nhiên, lệnh gọi `prepare_inputs_for_generation` gốc không merge nó lại, khiến nhánh neg dùng sai mask và sinh logit suy thoái.

Đã sửa trong `vcd_core/sample.py` bằng cách merge `attention_mask_icd` tại thời điểm gọi hàm.

---

## LGVCD alpha_clip=0.6

Nếu không clip, đầu magnitude đôi khi dự đoán giá trị alpha cực đoan (ví dụ ±2.5) gây mất ổn định trong vài token đầu khi mô hình đang neo câu trả lời. Clip tại 0.6 thực nghiệm cho CHAIRs tốt nhất.

---

## Tokenizer Qwen vs. LLaVA

Qwen dùng SentencePiece tùy chỉnh; LLaVA-1.5 dùng LLaMA-2 BPE. Mapping từ object word → token_id khác nhau giữa hai mô hình. `_load_gt_tokens()` trong mỗi script inference xử lý điều này đúng cách qua AutoTokenizer tương ứng.
