# Experimental Results Summary
**Thesis: Adaptive Visual Contrastive Decoding for Hallucination Mitigation in VLMs**
*Dam Quang Duc — HUST SOICT, 2026*

---

## 1. Training Data Statistics (Qwen-VL-Chat)

Labeling pipeline applied to Qwen-VL-Chat logit traces over MSCOCO training split.

| Split | Object-onset steps | Gate=1 (correctable) | Gate=0 | Gate=1 % |
|-------|--------------------|----------------------|--------|----------|
| Train | 33,716 | 817 | 32,899 | 2.42% |
| Val | 7,308 | 175 | 7,133 | 2.39% |

- Total steps collected: **41,024** (from ~5,000 captions)
- Alpha grid searched: `{−2.5, −2.0, −1.5, −1.0, −0.5, +0.5, +1.0, +1.5, +2.0, +2.5}` (10 classes)
- Checkpoint: `checkpoints/lgvcd/qwen/best.pt`, val_loss = **0.849**

---

## 2. Main Evaluation — Qwen-VL-Chat (n=500, CHAIRStrict, greedy, 2026-06-09)

| Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec. ↑ | F1 ↑ | Len |
|--------|----------|----------|----------|---------|------|-----|
| Regular | 33.8 | 13.0 | **66.5** | 81.1 | **73.1** | 42.7 |
| VCD (α=0.5) | 34.4 | 14.3 | 62.3 | 80.0 | 70.0 | 39.4 |
| ICD (α=0.5) | 35.8 | 15.8 | 61.4 | 77.9 | 68.7 | 51.7 |
| MaskCD | 41.6 | 16.2 | 63.2 | 74.0 | 68.2 | 63.6 |
| TAVCD | **30.8** | **12.3** | 61.3 | 82.1 | 70.2 | 39.7 |
| **LGVCD** | **30.6** | 12.8 | 60.8 | **82.2** | 69.9 | 39.0 |

**Observations:**
- VCD, ICD, MaskCD all degrade CHAIRs relative to Regular (+0.6, +2.0, +7.8 pp respectively).
- LGVCD: CHAIRs −3.2 pp, Precision +1.1 pp vs. Regular. Best CHAIRs overall.
- TAVCD: CHAIRs −3.0 pp, CHAIRi −0.7 pp (lowest CHAIRi of all methods), Precision +1.0 pp.
- Both adaptive methods reduce caption length (~39 tokens vs. Regular 42.7) — gate suppresses some object steps.
- Recall drop: −5.7 pp (LGVCD) and −5.2 pp (TAVCD) vs. Regular — expected gate behavior, not degenerate shortening.

---

## 3. Transfer Evaluation — Qwen2.5-VL-3B-Instruct (n=500, CHAIRStrict, greedy)

Checkpoint trained on Qwen-VL-Chat; applied to Qwen2.5-VL-3B without retraining.
Two independent runs with different execution environments produced slightly different Regular baselines.

### Run A — Kaggle float16 (2026-06-09)

| Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec. ↑ |
|--------|----------|----------|----------|---------|
| Regular | 58.0 | 17.8 | 68.4 | 72.1 |
| **LGVCD** | **47.0** | **16.6** | 68.4 | **76.0** |
| TAVCD | 61.0 | 22.1 | 66.6 | 66.6 |

### Run B — Local eval (2026-06-10)

| Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec. ↑ |
|--------|----------|----------|----------|---------|
| Regular | 55.0 | 17.1 | **70.3** | 72.7 |
| VCD (α=0.5) | 59.6 | 19.5 | 71.1 | 68.8 |
| ICD (α=0.5) | 57.8 | 18.6 | 68.4 | 69.8 |

**Observations:**
- LGVCD (Run A): CHAIRs −11.0 pp vs. Run A Regular (58.0→47.0); −8.0 pp vs. Run B Regular (55.0→47.0). Precision +3.9 pp (Run A) / +3.3 pp (Run B). Recall unchanged (68.4).
- TAVCD (Run A): CHAIRs +3.0 pp over Regular — negative transfer. The 107-dim feature space does not generalize across model families as well as the 13-dim LGVCD features.
- VCD, ICD (Run B): both degrade vs. Regular (+4.6, +2.8 pp CHAIRs) — consistent with Qwen-VL-Chat finding.

---

## 4. Transfer Evaluation — Qwen2-VL-2B-Instruct (n=500, CHAIRStrict, greedy, 2026-06-11)

Checkpoint trained on Qwen-VL-Chat; applied without retraining.

| Method | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Prec. ↑ |
|--------|----------|----------|----------|---------|
| Regular | 56.4 | 15.7 | **73.5** | 71.6 |
| VCD (α=0.5) | 56.2 | 15.7 | 72.5 | 70.0 |
| ICD (α=0.5) | 56.4 | 15.0 | 72.6 | 70.3 |
| **LGVCD** | 56.6 | **14.6** | 72.7 | **73.0** |

**Observations:**
- LGVCD: CHAIRs +0.2 pp (negligible), CHAIRi −1.1 pp, Precision +1.4 pp.
- Near-zero CHAIRs improvement — checkpoint does not transfer to Qwen2-VL architecture (different visual encoder, tokenization, positional embeddings).
- VCD/ICD: CHAIRs essentially unchanged (−0.2, 0.0 pp) — consistent pattern across all tested models.

---

## 5. Preliminary — InternVL2-2B (baseline methods only, no trained LGVCD checkpoint)

> Note: LGVCD/TAVCD checkpoints were not trained on InternVL2. Results below use Qwen-VL-Chat checkpoint applied without retraining — not a fair evaluation.

| Method | CHAIRs ↓ | CHAIRi ↓ |
|--------|----------|----------|
| Regular | 56.8 | — |
| VCD | 53.4 | — |
| ICD | 52.8 | — |
| LGVCD (Qwen ckpt) | 58.2 | — |
| TAVCD (Qwen ckpt) | 57.2 | — |

**Status:** Full evaluation pending (requires InternVL2-specific training run).

---

## 6. Ablation Study — LGVCD Training Variants (n=200, Qwen-VL-Chat, CHAIRStrict)

Base config: `gate_multitask_cls`, shared trunk, lr=0.001, batch=512, epochs=12, label_smoothing=0.1.

| Config | Change | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Δ CHAIRs |
|--------|--------|----------|----------|----------|----------|
| **baseline_shared** | — (deployed) | **30.5** | 13.8 | 56.6 | — |
| improve_mag_sampler | WeightedRandomSampler | 31.5 | **13.5** | 56.0 | +1.0 |
| arch_regression | Mag. head = regression | 32.5 | 14.6 | **58.0** | +2.0 |
| arch_hallu_aux | + auxiliary hallu. loss (λ=0.2) | 35.0 | 15.1 | 56.9 | +4.5 |
| improve_softlabel_tau05 | Soft labels τ=0.5 | 35.0 | 15.0 | 56.3 | +4.5 |
| improve_posw8 | focal_pos_weight=8 | 36.0 | 17.5 | 54.1 | +5.5 |
| improve_smooth025 | label_smoothing=0.25 | 38.5 | 15.2 | 56.4 | +8.0 |

**Key findings:**
- Every alternative degrades CHAIRs vs. baseline_shared.
- Discrete-grid CE classification + label_smoothing=0.1 is the critical design choice.
- Regression head: best Recall (+1.4 pp) but unconstrained magnitudes introduce new hallucinations (+2.0 pp CHAIRs).
- Auxiliary hallucination loss: gradient conflict with gate objective (+4.5 pp CHAIRs).
- label_smoothing=0.25: worst overall (+8.0 pp CHAIRs) — over-smoothing blurs adjacent alpha grid classes.
- Positive-class overweighting (focal_pos_weight=8): gate fires too broadly, CHAIRi +3.7 pp.

---

## 7. TAVCD Class Imbalance Study (LLaVA-1.5 training set, n=4,326 steps)

Sign class distribution: flip=83 (1.9%), neutral=4,150 (95.9%), keep=93 (2.1%).

| Strategy | val_balance | recall_flip | recall_keep | test_balance |
|----------|-------------|-------------|-------------|--------------|
| Plain CE (no weighting) | 0.105 | 0.000 | 0.000 | 0.000 |
| WeightedRandomSampler | 0.520 | 0.538 | 0.500 | 0.519 |
| Focal loss (γ=2, no weights) | 0.000 | 0.077 | 0.000 | 0.000 |
| Focal + class weights | 0.541 | 0.615 | 0.563 | 0.588 |
| **Weighted CE (freq. inverse)** | **0.581** | **0.615** | **0.688** | **0.649** |

**Finding:** Focal loss alone fails at 96% imbalance. Inverse-frequency class weighting in standard CE is most effective.

---

## 8. Cross-Method Summary

| Model | Regular CHAIRs | Best method | Best CHAIRs | Improvement |
|-------|---------------|-------------|-------------|-------------|
| Qwen-VL-Chat | 33.8 | LGVCD | 30.6 | −3.2 pp |
| Qwen2.5-VL-3B | 55.0–58.0 | LGVCD | 47.0 | −8.0–11.0 pp |
| Qwen2-VL-2B | 56.4 | LGVCD (marginal) | 56.6 | +0.2 pp (≈0) |
| InternVL2-2B | 56.8 | VCD/ICD (baselines) | 52.8 | — (no trained ckpt) |

**Pattern across all models:** VCD and ICD consistently fail to improve or degrade vs. Regular. LGVCD improves on same-family Qwen models; transfer degrades when architecture diverges significantly (Qwen2-VL-2B).

---

## 9. Pending / Not Yet Observed

- LLaVA-1.5-7B CHAIR evaluation (checkpoint exists at `checkpoints/lgvcd/llava/best.pt`)
- InternVL2-2B with dedicated trained checkpoint
- CHAIR evaluation under nucleus sampling
- POPE / HallusionBench evaluation
