# Summary Report — Khi nào LGVCD làm tốt hơn?
**[2026-09-14 13:08 GMT+7]**

Tài liệu này phân tích **success pattern** của LGVCD — điều kiện và cơ chế khiến LGVCD giảm hallucination so với regular và các CD method khác. Phân tích trên toàn bộ n=700 COCO × 5 model = 3500 records.

---

## Mục lục

1. [Tổng quan win rate](#1-tổng-quan-win-rate)
2. [S1: Language prior suppression](#s1-language-prior-suppression--cơ-chế-thành-công-chính)
3. [S2: Qwen-Chat Persona elimination](#s2-qwen-chat-persona-elimination--hiệu-ứng-lớn-nhất)
4. [S3: Category và scene type patterns](#s3-category-và-scene-type-patterns)
5. [Kết luận tổng hợp](#kết-luận-tổng-hợp)

---

## 1. Tổng quan win rate

**Định nghĩa success**: LGVCD CHAIRi < regular CHAIRi trên cùng một ảnh.

| Model | n | lgvcd < reg | tie | lgvcd > reg | Mean margin (when win) |
|-------|---|------------|-----|------------|----------------------|
| blip2_opt | 700 | 48 (7%) | 586 (84%) | 66 (9%) | 0.513 |
| moondream2 | 700 | 151 (22%) | 403 (58%) | 146 (21%) | 0.258 |
| qwen2vl2b | 700 | 250 (36%) | 217 (31%) | 233 (33%) | 0.175 |
| llava | 700 | 330 (47%) | 76 (11%) | 294 (42%) | 0.232 |
| **qwen_chat** | **700** | **488 (70%)** | **42 (6%)** | **170 (24%)** | **0.329** |

**CHAIRi = 0 (perfect score) rate — lgvcd vs regular:**

| Model | lgvcd CHAIRi=0 | regular CHAIRi=0 | Cải thiện |
|-------|---------------|-----------------|----------|
| blip2_opt | 611 (87%) | 632 (90%) | −3pp ⚠️ |
| moondream2 | 473 (68%) | 455 (65%) | +3pp |
| qwen2vl2b | 304 (43%) | 319 (46%) | −3pp ⚠️ |
| llava | 107 (15%) | 112 (16%) | −1pp ≈ |
| **qwen_chat** | **185 (26%)** | **79 (11%)** | **+15pp ✅** |

**Nhận xét**:
- BLIP-2: 84% tie (cả hai đều loop hoặc CHAIRi=0) → không phân biệt được success/fail thực sự
- Qwen-Chat: cải thiện lớn nhất ở mọi thước đo — 70% win rate, margin cao, tỷ lệ CHAIRi=0 tăng gấp đôi
- LLaVA: win ~47% nhưng cũng thua ~42% — hiệu quả không uniform

---

## S1. Language prior suppression — cơ chế thành công chính

**Cơ chế**: Contrastive decoding suppress token xuất phát từ language prior, không phải từ ảnh. Khi prior mạnh và sai, CD hiệu quả → LGVCD giảm CHAIRi đáng kể.

**Pattern nhận diện**: regular CHAIRi = 1.0, lgvcd CHAIRi = 0.0 — tức là regular hallucinate toàn bộ, lgvcd không hallucinate gì.

Các margin = 1.0 cases (perfect win):

| QID | GT | Model | Ví dụ prior sai của regular |
|-----|----|-------|---------------------------|
| 10928 | traffic light | qwen_chat | "traffic light → car → road → street sign" |
| 109005 | elephant | qwen_chat | "elephant → rhino → safari animals" |
| 61658 | broccoli | qwen_chat | Persona garbage override entire caption |
| 110601 | sink, toilet | qwen_chat | Persona garbage |
| 113935 | car, parking meter, traffic light | llava | "brick wall → people walking nearby" |

**Ảnh minh họa S1.1 — QID 391214 (surfboard, llava):**

![QID 391214](../eval_sets/images/val2014/COCO_val2014_000000391214.jpg)

*Ảnh: sóng biển, một người đang lướt sóng trên ván surfboard trắng.*
- **GT**: surfboard, person
- **LGVCD** (CHAIRi = 0.0): `"A surfer is riding one of these waves on top of a white surfboard... The ocean extends all the way to the horizon..."`
- **Regular** (CHAIRi = 0.83): `"...an inflatable surfboard floating on top of the waves. Two people are visible in the water... There's also a [inflatable raft?]..."` — hallucinate thêm objects từ "beach scene" prior

Regular bổ sung "inflatable" và context beach objects không có trong ảnh. LGVCD suppress prior "ocean scene → multiple water objects" → mô tả đúng person + surfboard.

**Ảnh minh họa S1.2 — QID 557357 (broccoli, llava):**

![QID 557357](../eval_sets/images/val2014/COCO_val2014_000000557357.jpg)

*Ảnh: khay rau củ gồm broccoli, súp lơ, Brussels sprouts.*
- **GT**: broccoli
- **LGVCD** (CHAIRi = 0.0): `"...a pan with a mix of vegetables, including broccoli, cauliflower, and Brussels sprouts..."` — không nhắc object nào thuộc COCO 80-class ngoài broccoli
- **Regular** (CHAIRi = 0.80): `"...broccoli. A single square piece of cooling aluminum foil... near the edge of this entree. The items consist of not only the food being served but also possibly their tools for preparation..."` — hallucinate "aluminum foil", tools

Regular thêm "aluminum foil" và vague "tools" từ prior "food preparation tray → utensils". LGVCD suppress được.

**Ảnh minh họa S1.3 — QID 61658 (broccoli, qwen_chat):**

![QID 61658](../eval_sets/images/val2014/COCO_val2014_000000061658.jpg)

*Ảnh: closeup florets broccoli và súp lơ.*
- **GT**: broccoli
- **LGVCD** (CHAIRi = 0.0): `"closeup of some broccoli florets and some white cauliflower with a light colored background and some water droplets on the surface..."`
- **Regular** (CHAIRi = 1.0): `"cauliflower has taken up over half the picture... 资属中望 Towns cautious Persona Shift 播播谷首首首..."` — Persona garbage thay thế nội dung

Regular bị Persona token chiếm toàn bộ caption → CHAIRi = 1.0 vì toàn bộ caption là noise không có object đúng. LGVCD loại bỏ Persona → mô tả vegetables thực sự.

---

## S2. Qwen-Chat Persona elimination — hiệu ứng lớn nhất

**Đây là driver chính của Qwen-Chat success (70% win rate).**

Regular Qwen-Chat có 43.2% captions chứa boilerplate token vô nghĩa. Những token này:
1. Không mô tả object thực → CHAIRi bị tính là sai
2. Thường đi kèm context noise dẫn đến hallucination sau đó
3. Kéo dài caption một cách vô nghĩa

**Định lượng tác động:**

| Metric | Regular | LGVCD | Delta |
|--------|---------|-------|-------|
| Persona token rate | 43.2% | 0.9% | **−42.3pp** |
| CHAIRi = 0 rate | 11% | 26% | **+15pp** |
| Mean CHAIRi | ~0.42 | ~0.25 | **−0.17** |
| Win rate vs regular | — | 70% | — |

**Ví dụ pattern Persona elimination:**

*QID 61658 (xem trên)* — regular: Persona garbage → CHAIRi=1.0; lgvcd: clean description → CHAIRi=0.

*QID 110601 (sink, toilet):*
- **Regular**: `"...grey towels over the bath tub... red and white bath room... hitch_entities yellow tile floor off white counters... car floa..."` — Persona fragments xen kẽ
- **LGVCD**: `"The bathroom is a mess with trash everywhere on the floor. There are many towels... A sink with a mirror over it is in the room... A box of tissues sits on the counter..."` — mô tả coherent, CHAIRi = 0

**Lưu ý quan trọng**: Persona elimination dẫn đến caption dài hơn (+49.9 từ average). Nội dung dài hơn thường giảm CHAIRi (Qwen-Chat CHAIRi diff = −0.082 khi lgvcd dài hơn), nhưng cũng mở rộng không gian để hallucinate trong 24% cases thất bại.

**Win rate Qwen-Chat theo n_gt:**

| n_gt bucket | n | lgvcd wins | mean improvement |
|-------------|---|-----------|-----------------|
| n_gt = 1 | 135 | 101 (75%) | +0.274 |
| n_gt = 2–3 | 346 | 235 (68%) | +0.170 |
| n_gt = 4–6 | 181 | 126 (70%) | +0.150 |
| n_gt ≥ 7 | 38 | 26 (68%) | +0.133 |

Qwen-Chat win nhất quán ở mọi n_gt — Persona elimination là hiệu ứng global, không phụ thuộc scene complexity.

---

## S3. Category và scene type patterns

### S3.1 Win rate theo scene type (lgvcd < regular)

| Scene type | BLIP-2 | Moondream | Qwen2VL | LLaVA | Qwen-Chat |
|-----------|--------|-----------|---------|-------|----------|
| outdoor_vehicle | 5% | 17% | 31% | **51%** | **68%** |
| food_dining | 9% | **31%** | 42% | 40% | **69%** |
| animal | 4% | 12% | 32% | **50%** | **81%** |
| indoor_small | 14% | **41%** | 42% | 46% | **66%** |
| sports | 0% | 14% | 32% | **49%** | **75%** |

**Qwen-Chat: animal scenes có win rate cao nhất (81%)**. Động vật là class có strong language co-occurrence ("lion → savannah → elephant", "horse → rider → fence") — Persona elimination + language prior suppression đồng thời tạo ra win lớn.

**LLaVA: outdoor_vehicle tốt nhất (51%)** — prior mạnh ("car → road → traffic → pedestrian") và CD suppress được phần nào.

**BLIP-2: không có scene type nào có win rate > 15%** — kiến trúc encoder-decoder bị loop từ đầu, CD không thay đổi được pattern cơ bản.

### S3.2 Top GT categories trong success cases (qwen_chat)

| Category | Success rate | Giải thích |
|----------|------------|-----------|
| vase (22/26) | **85%** | Vase đơn lẻ, clear subject, prior language không mạnh |
| bicycle (26/31) | **84%** | Outdoor single object, prior "bicycle → road → cars" bị suppress |
| traffic light (24/29) | **83%** | Single urban object, prior "traffic light → cars → pedestrians" bị suppress |
| cell phone (34/42) | **81%** | Thường cầm tay, prior "phone → person → desk" bị suppress |
| cat (19/24) | **79%** | Animal class, prior "cat → furniture → indoor" bị suppress tốt |
| bus (20/25) | **80%** | Single vehicle, prior "bus → bus stop → people waiting" bị suppress |

**Pattern chung**: Các category đơn lẻ, clear visual identity, nhưng có strong co-occurrence prior → CD suppress prior tốt.

### S3.3 LLaVA top success categories

| Category | Success rate |
|----------|------------|
| wine glass (13/20) | **65%** |
| dog (17/27) | **63%** |
| tv (16/27) | **59%** |
| traffic light (17/29) | **59%** |
| knife (16/28) | **57%** |

LLaVA cũng beneficiary rõ trên single objects với prior context mạnh.

---

## Kết luận tổng hợp

**Hai điều kiện để LGVCD thành công:**

1. **Language prior mạnh và sai** (S1): Model regular hallucinate vì language prior, không vì visual evidence. CD suppress đúng tín hiệu → CHAIRi giảm đáng kể. Hiệu quả nhất khi: prior rõ ràng (outdoor scene → thêm người/xe, food tray → thêm utensils), GT object đơn lẻ và specific.

2. **Regular bị degenerate** (S2, Qwen-Chat specific): Regular Qwen-Chat bị Persona token override → noise cao → LGVCD loại được noise này → improvement lớn. Đây là trường hợp đặc biệt: LGVCD "thắng" không chỉ vì suppress language prior mà còn vì loại bỏ systematic degeneration.

**Hai điều kiện để LGVCD thất bại** (đối chiếu từ fail analysis):
- Visual confusion (thú nhồi bông → mèo thật, bò → ngựa): CD không có tín hiệu để phân biệt
- GT labeling gap: LGVCD mô tả đúng hơn nhưng bị CHAIR phạt

**Model-specific summary:**

| Model | Primary success driver | Win rate |
|-------|----------------------|----------|
| blip2_opt | Không có — cả hai đều loop/CHAIRi=0 | 7% |
| moondream2 | Language prior suppression, food/indoor scenes | 22% |
| qwen2vl2b | Language prior suppression, balanced | 36% |
| llava | Language prior suppression, outdoor/vehicle scenes | 47% |
| **qwen_chat** | **Persona elimination + language prior suppression** | **70%** |

---

*Nguồn dữ liệu:*
- *Fail analysis: `Final Repo/results/fail_analysis/raw/coco_*.jsonl` (700 records × 5 model)*
- *Captions: `Final Repo/results/coco/<model>/<method>.jsonl`*
- *Ảnh: `Final Repo/eval_sets/images/val2014/`*
