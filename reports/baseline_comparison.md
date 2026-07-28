# So Sánh Các Phương Pháp

## Tổng quan phương pháp

| Phương pháp | Công thức CD | Nhánh negative |
|------------|-------------|---------------|
| Regular | — | — |
| VCD | `pos + α(pos − neg)` | Ảnh nhiễu (DDPM t=500) |
| ICD | `pos − α·neg_distorted` | Prompt bị distort, cùng ảnh |
| MaskCD | `pos + α(pos − neg)` | Cùng ảnh, image-attn heads bị zeroed |
| LGVCD | VCD + alpha thích nghi | Ảnh nhiễu |
| TAVCD | VCD + alpha sign×scale | Ảnh nhiễu |

## Ghi Chú Triển Khai ICD

- **Distortion prefix**: `"Please describe the image inaccurately with incorrect object names. "`
- **Định dạng LLaVA**: `"USER: <image>\n{prefix}{question} Answer:\nASSISTANT:"`
- **Định dạng Qwen**: `"<img>{image_path}</img>{prefix}{question} Answer:"`
- `attention_mask_icd` được lưu riêng khỏi `model_kwargs_icd` — bản sửa lỗi `vcd_core/sample.py` cần thiết để hoạt động đúng.

## Ghi Chú Triển Khai MaskCD

- Image-attention heads được xác định qua `scripts/profile_qwen_image_heads.py`
- Heads lưu trong JSON, được `MaskCDController` load
- Hooks zeroing output `c_proj` trong forward pass của nhánh neg

## Kết Quả Đánh Giá

### Qwen-VL-Chat — n=500, CHAIRStrict, greedy, 2026-06-09

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Len |
|------------|---------|---------|---------|------------|-----|-----|
| Regular | 33.8 | 13.0 | 66.5 | 81.1 | 73.1 | 42.7 |
| VCD | 34.4 | 14.3 | 62.3 | 80.0 | 70.0 | 39.4 |
| ICD | 35.8 | 15.8 | 61.4 | 77.9 | 68.7 | 51.7 |
| MaskCD | 41.6 | 16.2 | 63.2 | 74.0 | 68.2 | 63.6 |
| TAVCD | **30.8** | **12.3** | 61.3 | 82.1 | 70.2 | 39.7 |
| **LGVCD** | **30.6** | 12.8 | 60.8 | **82.2** | 69.9 | 39.0 |
| Regular | LLaVA | — | — | — | — | — | — |
| VCD | LLaVA | — | — | — | — | — | — |
| ICD | LLaVA | — | — | — | — | — | — |
| LGVCD | LLaVA | — | — | — | — | — | — |
| TAVCD | LLaVA | — | — | — | — | — | — |

### Qwen2.5-VL-3B-Instruct — n=500, CHAIRStrict, greedy

> Hai lần chạy độc lập (A = Kaggle float16; B = local eval). Regular baseline khác nhau ~3 điểm CHAIRs — có thể do seed hoặc loading khác.

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Run | Ngày |
|------------|---------|---------|---------|------------|-----|-----|------|
| Regular | 58.0 | 17.8 | 68.4 | 72.1 | 70.2 | A (Kaggle) | 2026-06-09 |
| **LGVCD** | **47.0** | **16.6** | 68.4 | **76.0** | **72.0** | A (Kaggle) | 2026-06-09 |
| TAVCD | 61.0 | 22.1 | 66.6 | 66.6 | 66.6 | A (Kaggle) | 2026-06-09 |
| Regular | 55.0 | 17.1 | 70.3 | 72.7 | 71.5 | B (local) | 2026-06-10 |
| VCD | 59.6 | 19.5 | **71.1** | 68.8 | 69.9 | B (local) | 2026-06-10 |
| ICD | 57.8 | 18.6 | 68.4 | 69.8 | 69.1 | B (local) | 2026-06-10 |

**Cải thiện LGVCD so với Regular (Run A):** CHAIRs −11.0 pp, CHAIRi −1.2 pp, Precision +3.9 pp.

### Qwen2-VL-2B-Instruct — n=500, CHAIRStrict, greedy

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Checkpoint | Ngày |
|------------|---------|---------|---------|------------|-----|-----------|------|
| Regular | 56.4 | 15.7 | 73.5 | 71.6 | 72.5 | — | 2026-06-11 |
| VCD | 56.2 | 15.7 | 72.5 | 70.0 | 71.2 | — | 2026-06-11 |
| ICD | 56.4 | 15.0 | 72.6 | 70.3 | 71.4 | — | 2026-06-11 |
| LGVCD *(old)* | 56.6 | 14.6 | 72.7 | 73.0 | 72.8 | Qwen-VL-Chat ckpt | 2026-06-11 |
| **LGVCD** | **53.4** | **14.9** | **73.1** | **73.7** | **73.4** | Qwen2-VL-2B ckpt | 2026-06-15 |
| TAVCD | 56.6 | 19.2 | 68.0 | 67.0 | 67.5 | Qwen2-VL-2B ckpt | 2026-06-15 |

- **LGVCD (model-specific)**: CHAIRs −3.0 pp, CHAIRi −0.8 pp, Precision +2.1 pp so với Regular — cải thiện rõ ràng khi dùng checkpoint train trên đúng model.
- **TAVCD**: CHAIRs không đổi, CHAIRi tăng +3.5 pp, Recall/Precision giảm — kém hơn Regular. Consistent với pattern TAVCD trên các model thế hệ mới.

### InternVL2-2B — n=500, CHAIRStrict, greedy

| Phương pháp | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Precision ↑ | F1 ↑ | Checkpoint | Ngày |
|------------|---------|---------|---------|------------|-----|-----------|------|
| Regular | 56.8 | 16.0 | 70.1 | 72.3 | 71.2 | — | 2026-06-26 |
| VCD | 53.4 | 15.9 | 68.9 | 72.2 | 70.5 | — | 2026-06-26 |
| ICD | 52.8 | 16.3 | 66.9 | 71.7 | 69.2 | — | 2026-06-26 |
| LGVCD *(old)* | 58.2 | — | — | — | — | Qwen-VL-Chat ckpt | — |
| TAVCD *(old)* | 57.2 | — | — | — | — | Qwen-VL-Chat ckpt | — |
| LGVCD | 59.0 | 16.7 | 69.3 | 71.0 | 70.1 | InternVL2-2B ckpt | 2026-06-15 |
| **TAVCD** | **55.4** | **16.3** | 68.1 | 70.5 | **69.3** | InternVL2-2B ckpt | 2026-06-15 |

- **TAVCD**: CHAIRs −1.4 pp so với Regular, tốt nhất trong các adaptive methods trên InternVL2.
- **LGVCD**: CHAIRs +2.2 pp — kém hơn Regular. Gate F1 cực thấp (0.035) → model can thiệp sai nhiều bước không cần thiết.

### Ghi chú chung

- **Qwen-VL-Chat**: VCD/ICD/MaskCD kém hơn Regular. LGVCD/TAVCD cải thiện CHAIRs −3.0–3.2 pp, Precision +1.1–1.2 pp.
- **Qwen2.5-VL-3B**: VCD/ICD kém hơn Regular. LGVCD cải thiện mạnh (−11.0 CHAIRs). TAVCD kém hơn Regular — checkpoint domain mismatch.
- **Qwen2-VL-2B**: VCD/ICD không cải thiện. LGVCD (model-specific ckpt) cải thiện −3.0 CHAIRs. TAVCD kém hơn Regular.
- **InternVL2-2B**: VCD/ICD cải thiện mạnh (−3.4/−4.0 CHAIRs). TAVCD (model-specific) cải thiện −1.4 CHAIRs. LGVCD kém hơn Regular do gate F1 quá thấp (0.035).
- Kết quả LLaVA-1.5-7B chưa có.
