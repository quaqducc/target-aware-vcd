# Logit JSONL Format Spec

File này mô tả format của step-logit JSONL mà pipeline LGVCD/TAVCD yêu cầu.

## Cách sinh file

Dùng `LogitJsonlHook` từ `extensions/logit_jsonl.py` (đã tích hợp sẵn vào các script `infer_*.py`):

```bash
python scripts/infer_qwen.py \
  --model-path <path_to_model> \
  --use-cd --cd-alpha 0.5 --cd-beta 0.1 \
  --log-jsonl outputs/steps.jsonl --log-topk 50 \
  --question-file eval_sets/n500/questions_500.jsonl \
  --answers-file outputs/answers.jsonl
```

Nếu tích hợp vào model mới, xem ví dụ trong `scripts/infer_qwen.py` và implement hook tương tự.

---

## Cấu trúc file

File là **JSONL** (mỗi dòng một JSON object). Mỗi sample gồm:

### 1. Dòng marker (bắt đầu sample)

```json
{"sample_start": true, "question_id": 12345}
```

| Field | Type | Bắt buộc | Mô tả |
|-------|------|----------|-------|
| `sample_start` | bool | ✅ | Luôn `true` |
| `question_id` | int | ✅ | ID câu hỏi — phải khớp với field `question_id` trong question JSONL |

### 2. Dòng step (lặp lại cho từng token được decode)

```json
{
  "step": 0,
  "chosen_token_id": 7891,
  "chosen_token_str": " dog",
  "cd_alpha": 0.5,
  "cd_beta": 0.1,
  "neg_topk_mode": "align_pos",
  "pos_topk": {
    "token_ids": [7891, 1234, 5678, ...],
    "logits":    [11.23, 10.85, 9.41, ...],
    "probs":     [0.142, 0.098, 0.071, ...]
  },
  "neg_topk": {
    "token_ids": [7891, 1234, 5678, ...],
    "logits":    [7.12, 8.91, 6.33, ...],
    "probs":     [0.031, 0.058, 0.022, ...]
  },
  ...
}
```

#### Các field bắt buộc (pipeline dùng trực tiếp)

| Field | Type | Mô tả |
|-------|------|-------|
| `step` | int | Index bước decode, bắt đầu từ 0 |
| `chosen_token_id` | int | Token ID được chọn tại bước này |
| `cd_alpha` | float | Giá trị alpha CD dùng tại bước này |
| `cd_beta` | float | Giá trị beta CD |
| `neg_topk_mode` | str | `"align_pos"` (khuyến nghị) hoặc `"independent"` |
| `pos_topk.token_ids` | list[int] | Top-K token IDs theo nhánh pos, **sắp xếp giảm dần theo logit** |
| `pos_topk.logits` | list[float] | Logit pos tương ứng |
| `pos_topk.probs` | list[float] | Softmax prob pos tương ứng |
| `neg_topk.token_ids` | list[int] | Phải **bằng** `pos_topk.token_ids` khi `neg_topk_mode="align_pos"` |
| `neg_topk.logits` | list[float] | Logit neg tại **cùng vị trí** với pos top-K |
| `neg_topk.probs` | list[float] | Softmax prob neg tương ứng |

> **Quan trọng (`align_pos` mode):**  
> `neg_topk.token_ids` = `pos_topk.token_ids` — lấy giá trị neg tại đúng các token top-K của pos, không sort lại theo neg.  
> Công thức CD: `cd_logit[i] = (1 + α) * pos_logit[i] - α * neg_logit[i]`

#### Các field tùy chọn (ghi thêm nếu có, pipeline bỏ qua nếu thiếu)

| Field | Mô tả |
|-------|-------|
| `chosen_token_str` | String decode của token được chọn |
| `chosen_token_logits` | Logit raw của chosen token trên từng nhánh |
| `chosen_token_probs` | Softmax prob của chosen token trên từng nhánh |
| `entropy` | Shannon entropy của từng nhánh |
| `pos_top5_logits` | Top-5 logit pos (debug) |
| `neg_top5_logits` | Top-5 logit neg (debug) |
| `contrastive_pre_apc_topk` | Top-K của contrastive logits trước APC |
| `cd_after_apc_pre_warp_topk` | Top-K sau APC trước warp |
| `vcd_topk` | Top-K VCD final |
| `gt_step_probs` | Prob của GT tokens (chỉ dùng khi có ground truth) |
| `pos_topk.token_strs` | Decoded strings của top-K tokens |

---

## Ví dụ đầy đủ

Xem file mẫu: `eval_sets/sample_logit_steps.jsonl`

```
{"sample_start": true, "question_id": 101}
{"step": 0, "chosen_token_id": 7891, "chosen_token_str": " A", "cd_alpha": 0.5, "cd_beta": 0.1, "neg_topk_mode": "align_pos", "pos_topk": {"token_ids": [7891, ...], "logits": [11.2, ...], "probs": [0.14, ...]}, "neg_topk": {"token_ids": [7891, ...], "logits": [7.1, ...], "probs": [0.03, ...]}, ...}
{"step": 1, "chosen_token_id": 3290, ...}
...
{"sample_start": true, "question_id": 202}
...
```

---

## Checklist tích hợp model mới

- [ ] Có nhánh **pos** (clean image) và **neg** (noisy/masked image) trong forward pass
- [ ] Ghi `sample_start` với đúng `question_id` trước mỗi sample
- [ ] Ghi **mỗi decode step** một dòng JSON
- [ ] `pos_topk.token_ids` sắp xếp giảm dần theo `pos_topk.logits`
- [ ] `neg_topk.token_ids` = `pos_topk.token_ids` (align_pos)
- [ ] `chosen_token_id` phải nằm trong `pos_topk.token_ids` (cần `topk` đủ lớn, khuyến nghị ≥ 50)
- [ ] Tất cả list trong `pos_topk` và `neg_topk` có cùng độ dài `K`

---

## Đọc file trong Python

```python
from analysis.lib.logit_iter import iter_logit_samples

for question_id, steps in iter_logit_samples("outputs/steps.jsonl"):
    print(f"QID={question_id}, n_steps={len(steps)}")
    step0 = steps[0]
    print(step0["pos_topk"]["token_ids"][:5])   # top-5 token ids
    print(step0["chosen_token_id"])
```
