# LGVCD Training Methodology

## Tổng Quan Pipeline

```
logit traces (JSONL)
    → mark_onsets.py     → onsets.parquet      (step nào có COCO object xuất hiện)
    → extract_features.py → features.parquet    (13 features / step)
    → build_labels.py    → labels.parquet       (alpha_target cho mỗi step)
    → train_lgvcd.py     → best.pt              (gate + magnitude MLP)
```

Dữ liệu: **41,024 steps** từ 5,000 VCD caption Qwen-VL-Chat (top-50 logits/step).  
Split: 33,716 train / 7,308 val (stratified 82/18).

---

## 1. Feature Engineering (13 features)

Mỗi decode step được biểu diễn bằng 13 scalar features tính từ top-K logits của
positive branch (ảnh gốc) và negative branch (ảnh nhiễu):

| Feature | Công thức | Ý nghĩa |
|---------|----------|---------|
| `H_pos` | −∑ p·log p (top-K pos) | Entropy của phân phối positive |
| `H_neg` | −∑ q·log q (top-K neg) | Entropy của phân phối negative |
| `delta_H` | H_pos − H_neg | CD có làm tăng hay giảm entropy |
| `KL` | KL(p_pos ∥ p_neg) | Độ diverge giữa hai phân phối |
| `p_pos_max` | max(softmax(pos)) | Confidence của positive branch |
| `p_neg_max` | p_neg tại vị trí top-1 pos | Neg branch cạnh tranh mạnh không |
| `top1_logit_gap` | logit[0] − logit[1] (pos) | Độ rõ ràng của top-1 choice |
| `rank_chosen_pos` | vị trí chosen_token trong pos top-K | Token được chọn đứng đầu không |
| `rank_chosen_neg` | rank của cùng token đó trong neg top-K | Neg branch đánh giá token thế nào |
| `rank_gap` | rank_neg − rank_pos | Token bị neg branch "hạ thấp" không |
| `momentum_delta_H` | mean(delta_H, last 5 steps) | Xu hướng entropy 5 bước trước |
| `momentum_KL` | mean(KL, last 5 steps) | Xu hướng diverge 5 bước trước |
| `rel_position` | step_idx / n_steps | Vị trí tương đối trong caption |

Tất cả features được z-score normalize với mean/std từ tập train (`feature_stats.json`).

**Lý do chọn top-K = 50**: đủ capture long-tail distribution mà không quá costly.  
**Momentum window = 5**: capture ngữ cảnh gần nhất mà không bị ảnh hưởng bởi các
bước quá xa.

---

## 2. Label Generation

### 2.1 Onset Detection (`mark_onsets.py`)

Một step được coi là **onset** nếu token tại bước đó bắt đầu sinh ra một COCO object word
(theo CHAIR evaluator). Có hai loại onset:

- `hallucination onset`: object word không có trong GT image
- `correct onset`: object word có trong GT image

### 2.2 Alpha-Target Labeling (`build_labels.py`)

Với mỗi onset step, tìm `alpha_target` tốt nhất qua grid search trên:

```
MAG_ALPHA_GRID = (-2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5)
```

**Criterion**: alpha_target là giá trị α sao cho contrastive logit
`(1+α)·pos_logit − α·neg_logit` rank GT token (hoặc suppress hallucination token) tốt nhất.

- **Hallucination onset**: alpha_target lớn (>0) → tăng cường CD để suppress hallucination
- **Correct onset**: alpha_target nhỏ hoặc âm → giảm/đảo CD để không suppress GT object
- **Non-onset steps** (đa số): alpha_target = 0 → gate = off

**Kết quả**: 11 classes (bao gồm class 0 = "không kích hoạt") → thực tế model học
10-class magnitude + 1-bit gate riêng biệt.

### 2.3 Class Distribution

Phần lớn steps là non-onset → **class imbalance nghiêm trọng**:

| Loại | Số lượng | % |
|------|---------|---|
| non-onset (gate=off) | ~38,000 | ~93% |
| onset (gate=on) | ~3,000 | ~7% |
| → hallucination onset | ~1,500 | ~3.7% |
| → correct onset | ~1,500 | ~3.7% |

---

## 3. Kiến Trúc Model

### 3.1 Shared Trunk (optimal)

```
Linear(13, 128) → ReLU → Dropout(0.1)
→ Linear(128, 64) → ReLU → Dropout(0.1)
→ head_gate:  Linear(64, 1)   → scalar gate logit
→ head_mag:   Linear(64, 10)  → 10-class magnitude logits
```

**Alpha tại inference**:
```
alpha = sigmoid(gate_logit) × E[mag_class]
      = sigmoid(gate_logit) × Σ softmax(mag_logits) * alpha_grid
```
Clamp tại `alpha_clip = 0.6`.

### 3.2 Split Trunk (arch_split_trunk)

Hai trunk riêng biệt cho gate và magnitude head — không chia sẻ representation.
Kết quả tệ hơn (+2 CHAIRs): shared trunk học được representation chung tốt hơn.

### 3.3 Regression Head (arch_regression)

Thay magnitude 10-class bằng Linear(64, 1) output scalar trực tiếp.
Recall cao hơn (+1.4) nhưng CHAIRs xấu hơn (+2.0) — output unconstrained.

---

## 4. Loss Functions

### 4.1 Gate Loss — Focal Loss

```
L_gate = FocalLoss(gate_logit, gate_label)
       = −α_focal · (1−p)^γ · log(p)
```

- `focal_gamma = 2.0` (standard)
- `focal_alpha_pos = 0.95` (weight cho positive class)
- `focal_pos_weight = 1.0` (baseline; =8.0 trong improve_posw8)

Focal loss được chọn vì class imbalance: non-onset chiếm 93%.
`focal_pos_weight=8` trong `improve_posw8` là overweight → overtrain gate, tăng CHAIRi.

### 4.2 Magnitude Loss — Cross-Entropy + Label Smoothing

```
L_mag = CrossEntropyLoss(mag_logits, mag_label, label_smoothing=0.1)
```

Label smoothing 0.1 regularizes magnitude prediction — ngăn model quá confident
vào một class. Smoothing 0.25 (`improve_smooth025`) làm mờ signal quá mức → tệ nhất.

### 4.3 Tổng Loss

```
L = L_gate + λ_mag · L_mag + λ_hallu · L_hallu
```

- **baseline**: λ_mag=1.0, λ_hallu=0.0 (chỉ gate + magnitude)
- **arch_hallu_aux**: λ_hallu=0.2, hallu_pos_weight=3.0 — thêm auxiliary
  hallucination binary classification. Kết quả xấu hơn (+4.5 CHAIRs):
  hai objective conflict với nhau.

---

## 5. Strategies Chống Class Imbalance

| Strategy | Implementation | Kết quả |
|---------|---------------|---------|
| Focal loss (baseline) | γ=2, α_pos=0.95 | Optimal |
| focal_pos_weight=8 | Tăng weight positive gate | Worse (+3.5 CHAIRs) |
| WeightedRandomSampler | Oversample gate=on steps | CHAIRi tốt hơn (−0.3) nhưng CHAIRs xấu hơn (+1.0) |
| Soft labels τ=0.5 | Phân phối mass sang adjacent mag classes | Worse (+4.5 CHAIRs) |

**Kết luận**: Focal loss với γ=2 đủ để handle imbalance. Aggressive weighting
hay resampling đều làm gate kích hoạt quá nhiều.

---

## 6. Training Config Tốt Nhất

```python
TrainConfig(
    variant       = "gate_multitask_cls",
    model_arch    = "shared",
    mag_objective = "classification",
    lr            = 0.001,
    weight_decay  = 0.0001,
    batch_size    = 512,
    epochs        = 12,
    patience      = 3,           # early stopping
    focal_gamma   = 2.0,
    focal_alpha_pos = 0.95,
    focal_pos_weight = 1.0,
    mag_label_smoothing = 0.1,
    lambda_mag    = 1.0,
    lambda_hallu  = 0.0,
)
```

Checkpoint: `checkpoints/lgvcd/qwen/best.pt`  
Val loss: **0.849** (classification CE, không so sánh với regression)

---

## 7. Feature Normalization

Z-score normalize với stats từ training set:

```
z_feat = (feat − mean_train) / std_train
```

Stats lưu trong `checkpoints/lgvcd/qwen/feature_stats.json` (format: `{"mean": {...}, "std": {...}}`).
**Bắt buộc phải dùng đúng stats của model** — stats từ model khác sẽ cho inference sai.
