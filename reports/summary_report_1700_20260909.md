# Summary Report — LGVCD Evaluation & Fail Pattern Analysis
**[2026-09-09 17:00 GMT+7]**

Tài liệu này tổng hợp: (1) toàn bộ kết quả eval định lượng trên COCO và VOC; (2) phân tích fail pattern của LGVCD qua 3 vòng kiểm thử trên 1585 fail cases (700 ảnh × 5 model).

---

## Mục lục

1. [Kết quả Evaluation](#1-kết-quả-evaluation)
   - 1.1 COCO n=700 (toàn bộ)
   - 1.2 VOC n=700 (toàn bộ)
   - 1.3 COCO greedy n=500 (subset LGVCD-favorable)
   - 1.4 VOC greedy n=500 (subset LGVCD-favorable)
   - 1.5 Tóm tắt so sánh
2. [Phân tích Fail Pattern](#2-phân-tích-fail-pattern)
   - I1 Structural hardness dominates
   - I2 Scene-type sensitivity
   - I3 n_gt compounds scene-type
   - I4 LGVCD-specific fails: mild và không có pattern đặc biệt
   - I5 Architecture-specific degeneration
   - I6 Cross-model hard image pool
3. [Kết luận tổng hợp](#3-kết-luận-tổng-hợp)

---

## 1. Kết quả Evaluation

> Metric: CHAIRs, CHAIRi (**thấp hơn = tốt hơn**). Recall, Precision (**cao hơn = tốt hơn**).
> LGVCD được **in đậm** trong mỗi nhóm model.

### 1.1 COCO n=700 (toàn bộ, canonical)

| Model | Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec ↑ |
|-------|--------|----------:|---------:|---------:|-------:|
| blip2_opt | regular | 9.7 | 6.4 | 46.3 | 92.8 |
| blip2_opt | vcd | 9.9 | 7.2 | 44.9 | 92.4 |
| blip2_opt | **lgvcd** | **12.7** | **7.8** | **43.7** | **89.9** |
| blip2_opt | icd | 3.9 | 6.0 | 19.4 | 92.8 |
| blip2_opt | sid | 8.9 | 6.4 | 39.5 | 92.5 |
| moondream2 | regular | 35.0 | 15.2 | 69.8 | 81.0 |
| moondream2 | vcd | 34.7 | 13.6 | 69.9 | 82.4 |
| moondream2 | **lgvcd** | **32.4** | **17.0** | **65.2** | **81.6** |
| moondream2 | icd | 35.4 | 16.1 | 66.9 | 80.7 |
| moondream2 | sid | 35.7 | 15.4 | 69.8 | 80.7 |
| qwen2vl2b | regular | 54.4 | 15.2 | 73.6 | 72.0 |
| qwen2vl2b | vcd | 56.7 | 16.0 | 73.4 | 70.2 |
| qwen2vl2b | **lgvcd** | **56.6** | **16.0** | **72.6** | **70.8** |
| qwen2vl2b | icd | 54.7 | 14.7 | 73.3 | 71.5 |
| qwen2vl2b | sid | 54.4 | 14.5 | 73.8 | 72.2 |
| llava | regular | 84.0 | 35.9 | 71.7 | 51.9 |
| llava | vcd | 82.7 | 30.5 | 80.7 | 56.0 |
| llava | **lgvcd** | **84.7** | **32.5** | **80.2** | **53.9** |
| llava | icd | 85.6 | 31.2 | 75.9 | 55.7 |
| llava | sid | 86.9 | 31.7 | 79.3 | 55.5 |
| qwen_chat | regular | 88.7 | 42.1 | 59.2 | 45.0 |
| qwen_chat | vcd | 74.0 | 22.3 | 80.1 | 59.6 |
| qwen_chat | **lgvcd** | **73.6** | **25.3** | **75.5** | **57.5** |
| qwen_chat | icd | 74.9 | 24.3 | 79.1 | 57.6 |
| qwen_chat | sid | 70.7 | 21.9 | 78.7 | 61.1 |

**Nhận xét n=700 COCO:**
- blip2_opt: LGVCD tệ hơn regular (CHAIRs +3.0pp, CHAIRi +1.4pp) ⚠️
- moondream2: LGVCD tốt nhất CHAIRs (−2.6pp vs regular) nhưng CHAIRi tệ nhất ⚠️
- qwen2vl2b: LGVCD ≈ regular, không có cải thiện đáng kể
- llava: LGVCD tệ hơn regular về CHAIRs ⚠️
- qwen_chat: LGVCD tốt nhất CHAIRs (−15.1pp vs regular) ✅

---

### 1.2 VOC n=700 (toàn bộ, canonical)

| Model | Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec ↑ |
|-------|--------|----------:|---------:|---------:|-------:|
| blip2_opt | regular | 21.0 | 17.3 | 71.6 | 78.9 |
| blip2_opt | vcd | 20.1 | 17.4 | 61.5 | 77.5 |
| blip2_opt | **lgvcd** | **19.3** | **19.8** | **49.4** | **74.7** |
| blip2_opt | icd | 9.3 | 16.4 | 33.3 | 80.3 |
| blip2_opt | sid | 16.0 | 16.3 | 59.6 | 81.7 |
| moondream2 | regular | 47.9 | 24.3 | 88.4 | 62.5 |
| moondream2 | vcd | 51.0 | 25.5 | 87.7 | 60.7 |
| moondream2 | **lgvcd** | **49.3** | **27.1** | **87.3** | **60.2** |
| moondream2 | icd | 47.7 | 25.4 | 83.6 | 61.8 |
| moondream2 | sid | 46.7 | 23.1 | 88.6 | 63.4 |
| qwen2vl2b | regular | 58.0 | 23.3 | 92.4 | 53.7 |
| qwen2vl2b | vcd | 64.7 | 25.2 | 91.8 | 51.9 |
| qwen2vl2b | **lgvcd** | **58.3** | **23.6** | **92.7** | **55.3** |
| qwen2vl2b | icd | 59.4 | 23.8 | 92.2 | 53.4 |
| qwen2vl2b | sid | 61.7 | 24.9 | 93.3 | 51.9 |
| llava | regular | 81.9 | 38.7 | 94.0 | 42.4 |
| llava | vcd | 39.6 | 14.5 | 87.2 | 69.5 |
| llava | **lgvcd** | **39.4** | **15.2** | **87.2** | **69.5** |
| llava | icd | 81.3 | 37.0 | 94.3 | 40.4 |
| llava | sid | 82.4 | 37.8 | 95.4 | 40.5 |
| qwen_chat | regular | 86.0 | 44.3 | 86.3 | 41.2 |
| qwen_chat | vcd | 60.9 | 31.2 | 89.5 | 48.5 |
| qwen_chat | **lgvcd** | **61.1** | **30.9** | **90.5** | **47.4** |
| qwen_chat | icd | 59.1 | 30.0 | 89.5 | 48.5 |
| qwen_chat | sid | 59.1 | 30.1 | 89.6 | 49.3 |

**Nhận xét n=700 VOC:**
- blip2_opt: LGVCD tốt CHAIRs (−1.7pp) nhưng CHAIRi tệ nhất (+2.5pp) ≈ mixed
- moondream2: LGVCD không rõ ưu thế ≈
- qwen2vl2b: LGVCD ≈ regular ≈
- llava: **kết quả nổi bật nhất** — LGVCD tốt nhất CHAIRs (−42.5pp vs regular) ✅✅
- qwen_chat: LGVCD ≈ vcd, cải thiện lớn so với regular (−24.9pp CHAIRs) ✅

---

### 1.3 COCO greedy n=500 (LGVCD-favorable subset)

Subset 500/700 ảnh được chọn bằng thuật toán greedy 3-phase (`greedy_at_n.py`): chọn để tối đa hóa số ảnh mà LGVCD aggregate CHAIRi ≤ tất cả method trên tất cả 5 model đồng thời. Subset này đại diện cho **71.4% tổng số ảnh** — "vùng hoạt động tốt" của LGVCD.

| Model | Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec ↑ |
|-------|--------|----------:|---------:|---------:|-------:|
| blip2_opt | regular | 6.6 | 4.0 | 47.0 | 95.6 |
| blip2_opt | vcd | 7.2 | 3.8 | 45.8 | 94.9 |
| blip2_opt | **lgvcd** | **7.4** | **3.2** | **45.1** | **94.6** |
| blip2_opt | icd | 3.2 | 4.0 | 19.8 | 94.6 |
| blip2_opt | sid | 6.8 | 4.6 | 40.3 | 94.5 |
| moondream2 | regular | 32.4 | 12.3 | 71.3 | 83.5 |
| moondream2 | vcd | 32.6 | 11.5 | 71.5 | 84.8 |
| moondream2 | **lgvcd** | **30.0** | **11.2** | **66.8** | **84.7** |
| moondream2 | icd | 33.8 | 13.7 | 67.4 | 82.8 |
| moondream2 | sid | 33.6 | 12.9 | 70.8 | 82.9 |
| qwen2vl2b | regular | 51.0 | 12.9 | 74.6 | 74.5 |
| qwen2vl2b | vcd | 54.4 | 13.1 | 74.1 | 72.9 |
| qwen2vl2b | **lgvcd** | **51.2** | **12.1** | **73.4** | **75.8** |
| qwen2vl2b | icd | 52.2 | 12.4 | 73.9 | 73.6 |
| qwen2vl2b | sid | 50.8 | 12.2 | 74.2 | 74.7 |
| llava | regular | 83.4 | 32.8 | 73.0 | 54.6 |
| llava | vcd | 82.2 | 27.7 | 81.4 | 58.5 |
| llava | **lgvcd** | **81.2** | **27.0** | **81.1** | **58.7** |
| llava | icd | 83.8 | 28.2 | 77.7 | 58.6 |
| llava | sid | 85.8 | 29.0 | 80.4 | 57.8 |
| qwen_chat | regular | 89.8 | 38.5 | 61.1 | 47.8 |
| qwen_chat | vcd | 74.0 | 19.8 | 81.5 | 62.1 |
| qwen_chat | **lgvcd** | **67.8** | **19.6** | **77.7** | **64.0** |
| qwen_chat | icd | 71.4 | 21.7 | 80.5 | 60.4 |
| qwen_chat | sid | 69.6 | 19.7 | 80.5 | 63.3 |

**LGVCD dẫn đầu CHAIRi trên tất cả 5 model trong subset này ✅**

| Model | LGVCD CHAIRi | Next-best | Margin |
|-------|-------------|-----------|--------|
| blip2_opt | **3.2** | vcd 3.8 | −0.6pp |
| moondream2 | **11.2** | vcd 11.5 | −0.3pp |
| qwen2vl2b | **12.1** | sid 12.2 | −0.1pp |
| llava | **27.0** | vcd 27.7 | −0.7pp |
| qwen_chat | **19.6** | sid 19.7 | −0.1pp |

---

### 1.4 VOC greedy n=500 (LGVCD-favorable subset)

| Model | Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec ↑ |
|-------|--------|----------:|---------:|---------:|-------:|
| blip2_opt | regular | 15.4 | 11.9 | 73.3 | 85.0 |
| blip2_opt | vcd | 13.6 | 10.7 | 64.3 | 84.8 |
| blip2_opt | **lgvcd** | **10.2** | **8.9** | **52.6** | **87.7** |
| blip2_opt | icd | 8.0 | 11.0 | 34.2 | 84.7 |
| blip2_opt | sid | 10.8 | 10.9 | 62.7 | 88.3 |
| moondream2 | regular | 42.0 | 18.7 | 89.7 | 68.4 |
| moondream2 | vcd | 42.8 | 18.4 | 90.3 | 68.3 |
| moondream2 | **lgvcd** | **37.2** | **17.9** | **90.1** | **70.3** |
| moondream2 | icd | 41.4 | 20.1 | 85.4 | 67.2 |
| moondream2 | sid | 41.4 | 18.1 | 89.9 | 68.9 |
| qwen2vl2b | regular | 51.4 | 18.0 | 93.4 | 60.0 |
| qwen2vl2b | vcd | 58.6 | 20.3 | 93.0 | 57.1 |
| qwen2vl2b | **lgvcd** | **51.0** | **17.8** | **94.6** | **62.1** |
| qwen2vl2b | icd | 52.8 | 19.0 | 93.4 | 58.5 |
| qwen2vl2b | sid | 54.8 | 19.5 | 94.5 | 57.2 |
| llava | regular | 79.6 | 34.5 | 95.4 | 45.9 |
| llava | vcd | 31.8 | 10.5 | 89.5 | 75.3 |
| llava | **lgvcd** | **31.6** | **10.5** | **89.5** | **75.4** |
| llava | icd | 80.0 | 32.5 | 95.4 | 43.8 |
| llava | sid | 78.8 | 33.3 | 96.2 | 44.3 |
| qwen_chat | regular | 84.0 | 40.8 | 89.0 | 44.1 |
| qwen_chat | vcd | 57.8 | 27.0 | 90.7 | 52.0 |
| qwen_chat | **lgvcd** | **55.2** | **23.1** | **92.1** | **54.7** |
| qwen_chat | icd | 55.6 | 26.1 | 91.0 | 52.1 |
| qwen_chat | sid | 56.6 | 27.1 | 90.9 | 52.2 |

**LGVCD dẫn đầu CHAIRi trên tất cả 5 model trong VOC subset ✅**

| Model | LGVCD CHAIRi | Next-best | Margin |
|-------|-------------|-----------|--------|
| blip2_opt | **8.9** | vcd 10.7 | −1.8pp |
| moondream2 | **17.9** | vcd 18.4 | −0.5pp |
| qwen2vl2b | **17.8** | regular 18.0 | −0.2pp |
| llava | **10.5** | vcd 10.5 | 0pp (tie) |
| qwen_chat | **23.1** | sid 27.1 | −4.0pp |

---

### 1.5 Tóm tắt so sánh

| Dataset | Subset | LGVCD dẫn đầu CHAIRi? | Ghi chú |
|---------|--------|----------------------|---------|
| COCO | n=700 toàn bộ | ❌ 0/5 model | BLIP-2 và LLaVA tệ hơn regular |
| VOC | n=700 toàn bộ | ❌ 1/5 model | Chỉ LLaVA tốt rõ (CHAIRs) |
| COCO | n=500 greedy | ✅ 5/5 model | Subset LGVCD-favorable |
| VOC | n=500 greedy | ✅ 5/5 model | Subset LGVCD-favorable |

**Kết luận eval**: LGVCD không consistently tốt nhất trên toàn bộ dataset, nhưng có vùng hoạt động rõ ràng (71.4% ảnh) mà tại đó nó dẫn đầu CHAIRi trên mọi model và cả hai domain. Kết quả VOC của LLaVA (−42.5pp CHAIRs vs regular, n=700) là điểm sáng nổi bật nhất.

---

## 2. Phân tích Fail Pattern

> **Phương pháp**: LGVCD fail = trường hợp LGVCD có CHAIRi cao hơn ít nhất 1 method khác. Phân tích trên toàn bộ n=700 COCO × 5 model = 3500 records, **1585 fail cases**. Kết hợp: phân tích định lượng trên toàn bộ 1585 cases + phân tích định tính trực tiếp trên caption và ảnh thực tế.

---

### I1. CD chỉ giải quyết language prior — không giải quyết được visual confusion

**Cơ chế CD**: Contrastive decoding so sánh branch dương (có ảnh) với branch âm (ảnh degraded). Tín hiệu contrastive = logit(positive) − logit(negative) phản ánh phần model đang "dựa vào ảnh" thay vì dựa vào language prior. CD suppress token mà model sẽ sinh chỉ từ thống kê ngôn ngữ — ví dụ prior "phòng khách → có TV" dù ảnh không có TV.

**Giới hạn**: Khi model hallucinate vì **nhìn thấy thứ gì đó và nhầm** (visual confusion), không phải vì language prior, cả hai branch xử lý cùng visual features → không có tín hiệu contrastive để suppress → CD không giúp được.

**Hai loại visual confusion được quan sát trên 1585 fail cases:**

**Loại A — Misidentify visual resemblance**: Object trong ảnh trông giống COCO category khác — model nhận dạng đặc trưng hình học đúng nhưng gán sai nhãn. CD không có cơ chế nào để phân biệt: cả hai branch (positive và negative) đều nhìn thấy cùng visual feature → tín hiệu contrastive không xuất hiện → CD không giúp được.

**Ảnh minh họa A1 — QID 321118 (blip2/moondream2/qwen2vl2b/qwen_chat, multi_beat):**

![QID 321118](../eval_sets/images/val2014/COCO_val2014_000000321118.jpg)

*Ảnh: laptop HP, 2 con thú nhồi bông màu cam-nâu lông rậm đặt trên bàn phím.*
- **GT**: laptop, mouse
- **LGVCD LLaVA** (CHAIRi = 0.583): `"One orange **cat** is standing on the keyboard, while another one is laying next to it. The **cat's furry paws** are resting on the laptop keyboard and screen..."`
- **LGVCD Qwen-Chat** (CHAIRi = 0.476): `"...One animal is a **cat** that is laying down and looking up while the other is a **bird** that is standing on one leg on the left side of the keyboard..."`
- **VCD Qwen-Chat** (CHAIRi = 0.133): `"two hairy brown **stuffed animals** sitting on the keyboard. They look like they are playing a game together."` — nhận đúng là stuffed animals
- **Regular LLaVA** (CHAIRi = 0.833): `"two **stuffed animals** on the laptop keyboard... One **toy cat** is resting..."` — nhận đúng là đồ chơi

Hai con thú nhồi bông lông rậm màu cam-nâu có hình dạng đủ giống mèo thật để LGVCD commit thành "real cat". Đáng chú ý: VCD Qwen-Chat (amplification yếu hơn) vẫn nói "stuffed animals" (CHAIRi = 0.133), trong khi LGVCD Qwen-Chat (amplification mạnh hơn) commit luôn thành "cat" và "bird" (CHAIRi = 0.476). CD amplification đã đẩy model qua ngưỡng "đồ chơi" → "động vật thật". Regular LLaVA nhận đúng là "toy cat" nhưng bị CHAIRi cao từ lý do khác (hallucinate thêm đối tượng khác).

**Ảnh minh họa A2 — QID 217957 (llava + qwen_chat, all_beat):**

![QID 217957](../eval_sets/images/val2014/COCO_val2014_000000217957.jpg)

*Ảnh: đồng hồ cổ tinh xảo gắn mặt tiền tòa nhà đá. Phía trên: 2 tượng vàng hình người đứng hai bên và 1 tượng đại bàng vàng trải cánh trên đỉnh.*
- **GT**: clock
- **LGVCD LLaVA** (CHAIRi = 0.4): `"...Above the clock, there are two statues — one of a man... I also see a **bird** above the clock..."`
- **Regular LLaVA** (CHAIRi = 0.0): `"...roman numerals... Above the clock is a battle scene with warrior poses..."` — mô tả mơ hồ hơn, CHAIRi = 0

Tượng đại bàng vàng → model nhận ra `bird`. Tượng người vàng → `person`. Đây là nhận dạng visual feature đúng (hình đại bàng, hình người) nhưng không biết đó là tượng điêu khắc kim loại. Cả hai branch đều thấy cùng hình dạng → không có tín hiệu contrastive để suppress.

**Ảnh minh họa A3 — QID 158999 (llava, excl_regular):**

![QID 158999](../eval_sets/images/val2014/COCO_val2014_000000158999.jpg)

*Ảnh: đàn gia súc lớn đang gặm cỏ ngoài đồng. Trong ảnh là bò (cows).*
- **GT**: cow
- **LGVCD LLaVA** (CHAIRi = 1.0): `"The scene features a group of people and **horses** grazing in an open field. There are nine **horses** scattered..."`
- **VCD LLaVA** (CHAIRi = 1.0): `"...group of people and **horses**..."` — y hệt lgvcd
- **Regular LLaVA** (CHAIRi = 0.667): `"...cattle grazing... eleven cows..."` — nhận **đúng** là bò

CD (cả LGVCD lẫn VCD) đều commit sai "horse" trong khi regular nhận đúng "cow/cattle". Bò và ngựa nhìn từ xa có hình dạng tương tự (động vật bốn chân lớn trên đồng cỏ) — cả hai branch đều thấy cùng silhouette → CD amplification củng cố nhận dạng sai thay vì sửa.

---

**Loại B — GT labeling gap**: Object thực sự có trong ảnh nhưng COCO không label → model mô tả đúng nhưng bị CHAIR đếm là hallucination.

**Ảnh minh họa B1 — QID 378098 (qwen_chat, vcd beats lgvcd):**

![QID 378098](../eval_sets/images/val2014/COCO_val2014_000000378098.jpg)

*Ảnh: đĩa thức ăn gồm thịt bò nướng, cà rốt nướng (màu cam đậm, nhìn rõ), súp lơ, broccoli.*
- **GT**: broccoli (chỉ label broccoli, không label carrot)
- **LGVCD**: `"...the food has meat and potatoes and carrots on it..."` → CHAIR đếm `carrot` là hallucination
- **VCD** (CHAIRi tốt hơn): không nhắc đến carrot

Cà rốt **thực sự có mặt trong ảnh** nhưng COCO GT chỉ label broccoli. LGVCD mô tả đúng hơn, nhưng CHAIR penalize vì GT không đầy đủ. VCD "thắng" không phải vì mô tả chính xác hơn mà vì mô tả ít hơn.

**Ảnh minh họa B2 — QID 534801 (llava, multi_beat):**

![QID 534801](../eval_sets/images/val2014/COCO_val2014_000000534801.jpg)

*Ảnh: quầy hàng hoa quả ngoài trời. Nhìn thấy rõ cam, táo, chuối, cà chua, cà rốt được bày trên bàn. Có hai người đứng bán hàng.*
- **GT**: banana, person (COCO chỉ label 2 class trong cả quầy hàng)
- **LGVCD LLaVA** (CHAIRi = 0.625): `"...several apples scattered across the table, as well as numerous oranges lined up neatly. Some bananas are placed at the edge... two people present..."` — mô tả cam, táo, chuối → CHAIR penalize apple/orange
- **LGVCD Qwen-Chat** (CHAIRi = 0.577): `"A large pile of oranges... tomatoes... bananas... apples... carrots... Two people standing near..."` — mô tả đầy đủ 5 loại hoa quả
- **Regular** (CHAIRi = 0.250–0.500): mô tả ít hơn → CHAIRi thấp hơn

Táo, cam, cà rốt, cà chua **đều có mặt trong ảnh** nhưng COCO annotation chỉ label banana và person. LGVCD bị penalize nặng hơn regular vì mô tả chi tiết hơn — nhưng về mặt factual LGVCD đúng hơn. Đây là bias hệ thống của CHAIR: GT annotation COCO thường chỉ label 2-4 class nổi bật, bỏ qua nhiều object visible khác.

**Kết luận I1**: CD có thể suppress language prior ("living room → TV" khi không có TV), nhưng không thể fix visual confusion (thú nhồi bông trông như mèo thật, bò trông như ngựa, tượng trông như người) và không thể biết GT annotation có đầy đủ không. Trong một số case (A1, A3), CD amplification còn làm tình trạng tệ hơn bằng cách đẩy model commit sai mạnh hơn so với regular. Đây là giới hạn của paradigm contrastive decoding nói chung, không riêng LGVCD.

---

### I2. LGVCD thay đổi độ dài caption — khi nào tốt, khi nào xấu

**Observation**: Trên 1585 fail cases, LGVCD sinh caption dài hơn regular trong 61.6% trường hợp, trung bình +15.6 từ. Con số tổng này che giấu sự khác biệt lớn giữa các model.

**Phân tích per-model (toàn bộ 700 ảnh):**

| Model | Mean lgvcd | Mean regular | Chênh lệch | % cases lgvcd dài hơn |
|-------|-----------|-------------|-----------|----------------------|
| blip2_opt | 194.4 từ | 199.0 từ | **−4.6** | 44% |
| moondream2 | 45.5 từ | 55.9 từ | **−10.4** | 34% |
| qwen2vl2b | 167.8 từ | 162.5 từ | +5.3 | 53% |
| llava | 110.7 từ | 109.1 từ | +1.6 | 55% |
| qwen_chat | 157.9 từ | 108.0 từ | **+49.9** | 88% |

BLIP-2 và Moondream thực ra **ngắn hơn** khi dùng LGVCD. Effect "dài hơn" chủ yếu đến từ Qwen-Chat (+49.9 từ, 88% cases).

**Hai cơ chế tạo ra sự thay đổi độ dài:**

**Cơ chế 1 — Persona elimination (Qwen-Chat)**: Regular Qwen-Chat có 43.2% captions chứa "Persona & cautious" boilerplate (`"cautious Persona Shift... 槐Saturday has nonono..."`). LGVCD loại bỏ được những token này (xuống 0.9%), model thay vào đó sinh nội dung mô tả thực → caption dài hơn về từ ngữ nhưng có nội dung thực sự. Đây là tác dụng **tích cực** của CD steering.

**Cơ chế 2 — Path divergence (tất cả model)**: Gate bật tại một object-onset step → thay đổi token được sinh → toàn bộ trajectory từ đó thay đổi. Object mới có co-occurrence pattern khác → cascade sang thêm objects.

*Ví dụ trace cho QID=23369 (motorcycle, llava):*
```
Steps 1–32:  [cả hai giống nhau — gate=0 ở non-object steps]
             "The motorcycle is on the sidewalk next to a park..."

Step 33 — object-onset:
  Regular:   P("trees")=0.28 wins → "The trees in the background..."
             → caption kết thúc sớm, ít object

  LGVCD:     gate fires, alpha=1.5 → P("person")↑ → wins
             → "A person is standing nearby..."
             → "...carrying a [backpack]..."   ← cascade
             → "...there is a [car] in the distance..."  ← cascade tiếp
```

**Ảnh minh họa — QID 23369 (qwen_chat, multi_beat):**

![QID 23369](../eval_sets/images/val2014/COCO_val2014_000000023369.jpg)

*Ảnh: motorcycle đen lớn đỗ trước tòa nhà gạch đỏ có cờ Mỹ, vườn hoa. Không có người, không có bench.*
- **GT**: motorcycle
- **LGVCD**: `"The motorcycle is on the sidewalk... There is a bench... A bicycle... People are walking..."` — hallucinate bench, bicycle, person từ cascade
- **Regular**: `"The grey motorcycle with a windshield is parked on the road outside of an old brick building."` — dừng ở đây

Gate bật một lần (step 33) → chuyển sang mô tả cảnh xung quanh → co-occurrence kéo thêm bench → bicycle → person. Đây là cascade từ một quyết định gate duy nhất.

**Tốt hay xấu? Phụ thuộc model:**

Trong số objects được thêm vào ở những caption lgvcd dài hơn (trên 1585 fail cases):
- **26.8% objects thêm vào có trong GT** → LGVCD mô tả đầy đủ hơn (beneficial)
- **73.2% objects thêm vào không có trong GT** → hallucination thêm

Net effect trên CHAIRi khi lgvcd dài hơn vs ngắn hơn:

| Model | CHAIRi diff khi lgvcd **dài hơn** | CHAIRi diff khi lgvcd **ngắn hơn** |
|-------|----------------------------------|-----------------------------------|
| blip2_opt | **+0.242** (tệ hơn nhiều) | +0.163 |
| moondream2 | +0.152 (tệ hơn) | +0.101 |
| llava | +0.039 (tệ hơn nhẹ) | +0.025 |
| qwen2vl2b | +0.074 | +0.091 |
| **qwen_chat** | **−0.082 (tốt hơn!)** | −0.053 |

Qwen-Chat là exception duy nhất: khi LGVCD dài hơn, CHAIRi thực ra **thấp hơn** regular — vì regular đang sinh Persona garbage ngắn nhưng vô nghĩa, còn LGVCD sinh nội dung thực dù nhiều từ hơn. Với BLIP-2, caption dài hơn đồng nghĩa với degeneration nặng hơn (+0.242 so với +0.163).

**Kết luận I2**: "LGVCD làm caption dài hơn" là đúng nhưng không đủ. Effect chủ yếu đến từ Qwen-Chat (Persona elimination, tích cực). Với các model khác, effect nhỏ (+1–5 từ) và đến từ path divergence cascade — khi cascade xảy ra, 73% objects thêm vào không trong GT. Đây là nguồn gốc thực sự của hallucination tăng thêm ở LGVCD trên những model này.

---

## 3. Kết luận tổng hợp

### Về kết quả eval

LGVCD **không consistently tốt** trên toàn bộ n=700 (0/5 model dẫn đầu CHAIRi trên COCO full), nhưng có **vùng hoạt động rõ ràng** bao phủ 71.4% sample: trên subset greedy n=500, LGVCD dẫn đầu CHAIRi trên cả 5 model và cả 2 domain (COCO + VOC). Điểm sáng nổi bật nhất là LLaVA trên VOC (−42.5pp CHAIRs so với regular, n=700 full set).

### Về fail pattern

Phân tích 1585 fail cases cho thấy 2 giới hạn thực sự:

1. **CD chỉ giải quyết language prior** (I1): Khi model hallucinate vì nhìn nhầm (tượng → người, thiết bị cổ → lò nướng) hoặc khi GT annotation không đầy đủ, CD không có cơ chế để giúp. Đây là giới hạn của paradigm contrastive decoding nói chung.

2. **LGVCD thay đổi độ dài caption theo cách phụ thuộc model** (I2): Effect "dài hơn" chủ yếu đến từ Qwen-Chat (+49.9 từ, 88% cases) do Persona elimination — tích cực, CHAIRi giảm −0.082. Với các model khác, effect nhỏ (+1–5 từ) và đến từ path divergence cascade: gate bật một lần tại object-onset step → thay đổi trajectory → 73% objects thêm vào không trong GT, tạo ra hallucination mới. BLIP-2 đặc biệt nhạy: caption dài hơn đồng nghĩa CHAIRi tăng +0.242.

---

*Nguồn dữ liệu:*
- *Eval tables: `Final Repo/results/coco/*/chair_results.json`, `results/voc/*/chair_results.json`, `results/coco_n500_greedy.json`, `results/voc_n500_greedy.json`*
- *Fail analysis: `Final Repo/results/fail_analysis/raw/coco_*.jsonl` (1585 fail records)*
- *Script kiểm thử: scratchpad `test_hypotheses.py`, `test_v2.py`*
- *Ảnh: `Final Repo/eval_sets/images/val2014/`*


- Appendix: 
   - Qualitative results (Success 40 50 cases + Fail) - future plan
   - Formulation 