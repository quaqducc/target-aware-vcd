# Ghi Chú Kiến Trúc

## Không gian đặc trưng LGVCD (13 chiều)

Các cột đặc trưng (z-score chuẩn hóa lúc inference):

| # | Tên | Mô tả |
|---|-----|-------|
| 1 | `delta_H` | H(pos) − H(neg): độ giảm entropy từ nhánh nhiễu |
| 2 | `KL` | KL(pos ‖ neg) trên top-K |
| 3 | `top1_pos_logit` | Logit top-1 thô của nhánh pos |
| 4 | `top1_neg_logit` | Token top-1 pos trên nhánh neg |
| 5 | `spread_pos` | pos logit[0] − pos logit[K-1] |
| 6 | `spread_neg` | neg logit[0] − neg logit[K-1] |
| 7 | `rank_shift` | Sự thay đổi rank của top-1 pos trong phân phối neg |
| 8 | `is_object_onset` | 1 nếu bước này là COCO-object onset |
| 9 | `rel_step` | step / total_steps |
| 10 | `hist_delta_H_mean` | Trung bình ΔH qua 5 bước gần nhất |
| 11 | `hist_KL_mean` | Trung bình KL qua 5 bước gần nhất |
| 12 | `hist_delta_H_std` | Std ΔH qua 5 bước gần nhất |
| 13 | `hist_KL_std` | Std KL qua 5 bước gần nhất |

Lưu ý: tài liệu cũ ghi 14 đặc trưng — đây là lỗi tài liệu. Số thực tế là 13.

## Không gian đặc trưng TAVCD (107 chiều = 3×32 + 11)

| Nhóm | Chiều | Nội dung |
|------|-------|---------|
| (a) pos_norm | K=32 | Logit pos z-scored của K token top |
| (a) neg_norm | K=32 | Logit neg căn chỉnh, cùng token ids, z-scored |
| (a) obj_mask | K=32 | 1 nếu token thuộc từ vựng COCO-80 |
| (b) scalars | 6 | H(p), H(n), H(p^K), H(n^K), sharpness g_t, alpha_0 |
| (c) history | 5 | H̄_pos, sd_H, rho_obj, rho_uniq, tau_t |

## VCD Core (`vcd_core/`)

| File | Trách nhiệm |
|------|------------|
| `sample.py` | Patch `generate()` với CD branching + sửa ICD attention_mask |
| `noise.py` | DDPM forward diffusion (`add_diffusion_noise`) |
| `decode_utils.py` | APC masking, công thức contrastive logit |
| `generation_patch.py` | Tắt cảnh báo kwargs của transformers |
| `hooks.py` | Tiện ích forward-hook cho MaskCD |
| `qwen_tokens.py` | Giải quyết stop token của Qwen |
| `sampling_utils.py` | `extract_step_features`, `zscore_row` cho LGVCD runtime |

## Sửa lỗi ICD attention_mask

`vcd_core/sample.py` dòng ~245: nhánh neg của ICD cần merge `attention_mask_icd` vào `model_kwargs_icd` trước khi gọi `prepare_inputs_for_generation`. Nếu không, mô hình dùng sai mask độ dài chuỗi và sinh kết quả sai.

```python
# Trước (lỗi):
model_inputs_icd = self.prepare_inputs_for_generation(
    icd_state.input_ids_icd, **icd_state.model_kwargs_icd
)
# Sau (đã sửa):
model_inputs_icd = self.prepare_inputs_for_generation(
    icd_state.input_ids_icd,
    **{**icd_state.model_kwargs_icd,
       "attention_mask": icd_state.attention_mask_icd},
)
```
