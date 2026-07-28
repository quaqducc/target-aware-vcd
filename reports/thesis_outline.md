# Dàn ý báo cáo Đồ án Tốt nghiệp

**Đề tài**: Adaptive-α MLP for Visual Contrastive Decoding
**Template**: SOICT HUST — 6 chương + Appendix

---

## Abstract (200–350 từ)

- Vấn đề: object hallucination trong VLM, hạn chế α cố định của VCD
- Quan sát thực nghiệm dẫn đến hướng adaptive-α
- Giải pháp: MLP gate-plus-magnitude
- Đóng góp + kết quả tóm tắt

---

## Chapter 1 — Introduction

### 1.1. Problem Statement
- Object hallucination trong VLM là gì
- Tác hại trong ứng dụng thực tế
- Bài toán: giảm hallucination ở tầng decoding (training-free)

### 1.2. Background and Problems of Research
- Họ Contrastive Decoding (VCD, ICD, AGLA, SID, VACoDe)
- Hạn chế chung: α cố định, mặc định dương, can thiệp lên mọi token
- Hai quan sát thực nghiệm khởi đầu trên Qwen-VL

### 1.3. Research Objectives and Conceptual Framework
- Mục tiêu: module nhẹ học α conditional
- Yêu cầu thiết kế (gate + magnitude âm/dương + auto-labeling)
- Conceptual framework
- **Figure 1.1**: pipeline overview

### 1.4. Contributions
1. Phân tích định lượng 3 giới hạn của VCD
2. Adaptive-α MLP với gate-plus-magnitude
3. Pipeline tự động đánh nhãn α từ CHAIR
4. Kết quả empirical trên CHAIR-MSCOCO

### 1.5. Organization of Thesis

---

## Chapter 2 — Literature Review

### 2.1. Scope of Research
- Backbone, hallucination type, methodology scope, dataset

### 2.2. Related Work
- 2.2.1. Visual Contrastive Decoding (VCD gốc)
- 2.2.2. Improvements to the Negative Branch (ICD, AGLA, SID, VACoDe)
- 2.2.3. Critical Analyses (CD-Rethink)
- 2.2.4. Positioning of This Work
- **Bảng 2.1**: so sánh các phương pháp

### 2.3. Vision-Language Models
- Cấu trúc tổng quát VLM
- Qwen-VL specifics
- Cơ chế next-token prediction

### 2.4. Contrastive Decoding Mechanism
- Công thức contrastive
- Vai trò α
- Adaptive plausibility constraint
- **Figure 2.1**: minh họa cơ chế CD

### 2.5. Evaluation Metrics: CHAIR
- CHAIR_s vs CHAIR_i
- Guardrail (Recall, Length)

---

## Chapter 3 — Methodology

### 3.1. Overview
- Triết lý thiết kế: training-free, plug-in
- Pipeline tổng thể
- **Figure 3.1**: kiến trúc tổng quan

### 3.2. Feature Design
- 3.2.1. Design Principles (4 ràng buộc)
- 3.2.2. Shared Support Construction
- 3.2.3. Feature Group A — 11 per-step features
- 3.2.4. Feature Group B — 2 sliding window features
- 3.2.5. Feature Group C — 1 positional feature
- 3.2.6. Z-score Normalization
- **Bảng 3.1**: danh sách 14 features

### 3.3. Output Head: Gate + Magnitude
- 3.3.1. Why Not Single-Head Regression
- 3.3.2. Why Not Sign + Scale Head
- 3.3.3. Proposed Architecture
- 3.3.4. Magnitude as Classification on Discrete Grid
- **Figure 3.2**: kiến trúc gate + magnitude

### 3.4. Automatic Alpha-Labeling Pipeline
- 3.4.1. Step Type Classification (4 loại)
- 3.4.2. Grid-Search for α*
- 3.4.3. Gate Label and Magnitude Label
- 3.4.4. Quality Assurance — Sanity Audit

### 3.5. Multi-Task Loss
- Công thức L_total = L_gate + λ·L_magnitude
- L_gate: binary focal loss
- L_magnitude: cross-entropy 10 lớp
- Decoding inference formula

### 3.6. Engineering Pipeline and Reproducibility
- Sơ đồ pipeline 6 tầng
- Version-stamp mechanism
- **Figure 3.3**: engineering pipeline

---

## Chapter 4 — Empirical Analysis of VCD Limitations

> ⚠️ Đổi tên trong `main.tex` từ "Theoretical Analysis" thành "Empirical Analysis"

### 4.1. Experimental Setup for Analysis
- Backbone, dataset, log configuration
- Quy mô dữ liệu

### 4.2. Finding 1: Unnecessary Intervention at Non-Object Tokens
- Phân bố step type (93.7% non_object)
- Phân tích KL theo step type
- Hệ quả thiết kế → gate
- **Figure 4.1**: step type distribution + KL

### 4.3. Finding 2: The Prevalence of Negative α
- Phân bố α* trên 817 step (73.6% âm)
- Diễn giải: nhánh neg đa số không hallucinatory
- Hệ quả thiết kế → magnitude âm/dương
- **Bảng 4.1**: α distribution by grid value

### 4.4. Finding 3: The 18% Ceiling — Support Coverage Limit
- 4.4.1. Empirical Measurement (gap 6.17 nat, GT ngoài top-50)
- 4.4.2. Theoretical Consequence (α ≈ 49)
- 4.4.3. Re-logging Top-K is Not the Solution
- 4.4.4. Defining the Method's Real Scope
- **Figure 4.2**: kth_logit − best_gt_logit distribution
- **Figure 4.3**: logit_pos − logit_neg of GT distribution

### 4.5. Implications for Method Design
- Mapping 3 findings → 3 thành phần thiết kế ở Chapter 3

---

## Chapter 5 — Numerical Results

### 5.1. Evaluation Parameters
- 5.1.1. Backbone and Dataset
- 5.1.2. MLP Configuration (hyperparameters)
- 5.1.3. Dataset Statistics for Training
- **Bảng 5.1**: dataset stats

### 5.2. Simulation Method
- 5.2.1. Baselines (α=0, α=0.5, α=−0.5, MLP)
- 5.2.2. Decoding Configuration
- 5.2.3. Evaluation Protocol

### 5.3. Main Results: CHAIR Evaluation
- **Bảng 5.2**: bảng kết quả chính
- Phân tích MLP vs α=0 (Pareto improvement)
- Phân tích MLP vs VCD (trade-off)
- Guardrail check (Recall, Length)
- Caption diversity (100% khác baseline)

### 5.4. Ablation Studies
- 5.4.1. Gate Threshold Sweep
- 5.4.2. Alpha Clip Sweep
- 5.4.3. 7-Configuration Ablation
- 5.4.4. Distribution of Predicted α
- **Bảng 5.3**: 7-config ablation

### 5.5. Qualitative Analysis
- **Figure 5.1**: case MLP can thiệp đúng
- **Figure 5.2**: case MLP can thiệp sai
- **Figure 5.3**: case 82% no-feasible

### 5.6. Discussion
- 5.6.1. Within-Scope Performance (đặt vào context trần 18%)
- 5.6.2. Method Limitations
- 5.6.3. Comparison with Existing Methods

---

## Chapter 6 — Conclusions

### 6.1. Summary
- Vấn đề đã giải quyết (3 findings + method + pipeline + results)
- Hạn chế còn tồn đọng (18% scope, dataset nhỏ, 1 backbone, feature saturate)

### 6.2. Suggestion for Future Works
- (a) Mở rộng phạm vi vượt trần 18%
- (b) Cải thiện chất lượng dữ liệu α (DAgger, scale)
- (c) Đánh giá đa dạng hơn (backbone, metric, domain)
- (d) Cải tiến kiến trúc

---

## Appendices

### Appendix A — Graduation Thesis Guidance
*(có sẵn trong template)*

### Appendix B — Use Case Descriptions
*(có sẵn trong template)*

### Appendix C — Bug Analysis
- C.1. Stale Artifact Bug
- C.2. cd_alpha Reset Bug
- C.3. chosen_token Dependency Bug
- C.4. Token-Onset vs Noun-Phrase Feasibility

### Appendix D — Hyperparameter Details
- Bảng tổng hợp hyperparameter

### Appendix E — Reproducibility
- Repo, version, splits, seeds, hardware

---

## Figures (tổng hợp)

| # | Vị trí | Nội dung |
|---|---|---|
| 1.1 | §1.3 | Adaptive-α pipeline overview |
| 2.1 | §2.4 | Contrastive decoding mechanism |
| 3.1 | §3.1 | Architecture overview |
| 3.2 | §3.3.3 | Gate + Magnitude architecture |
| 3.3 | §3.6 | Engineering pipeline |
| 4.1 | §4.2 | Step type + KL distribution |
| 4.2 | §4.4 | kth_logit − best_gt_logit |
| 4.3 | §4.4 | logit_pos − logit_neg of GT |
| 5.1-5.3 | §5.5 | Qualitative caption examples |

## Tables (tổng hợp)

| # | Vị trí | Nội dung |
|---|---|---|
| 2.1 | §2.2 | So sánh VCD-family methods |
| 3.1 | §3.2.3 | Danh sách 14 features |
| 4.1 | §4.3 | α distribution by grid |
| 5.1 | §5.1.3 | Dataset statistics |
| 5.2 | §5.3 | Main CHAIR results |
| 5.3 | §5.4.3 | 7-configuration ablation |
