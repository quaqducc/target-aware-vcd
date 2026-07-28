# Codebase Map — Thông tin truy cập nhanh

---

## PHẦN 1: Kiến trúc LGVCD (mô hình MLP)

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Kiến trúc MLP, số layer, số neuron | `methods/lgvcd/model.py` | class `AlphaGateMagnitudeClassifier` |
| Gate head hoạt động thế nào | `methods/lgvcd/model.py` | `head_gate_logit`, `torch.sigmoid(gate_logit)` |
| Magnitude head, 10 lớp, alpha_grid | `methods/lgvcd/model.py` | `head_mag_logits`, `_GateClassifierRuntime.forward` |
| Công thức `alpha = sigmoid(gate) * E[M]` | `methods/lgvcd/model.py` | `_GateClassifierRuntime.forward` ~dòng 76–86 |
| Tại sao không dùng regression | `methods/lgvcd/model.py` | class `_AlphaGateRegressionCore` (variant bị bỏ) |
| Load checkpoint, phân biệt cls vs reg | `methods/lgvcd/model.py` | hàm `load_checkpoint` |

---

## PHẦN 2: Controller — flow từ feature đến alpha

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Flow LGVCD từ đầu đến cuối | `methods/lgvcd/controller.py` | class `AdaptiveAlphaController` |
| `begin_sample` làm gì | `methods/lgvcd/controller.py` | def `begin_sample` |
| `get_alpha` được gọi khi nào | `methods/lgvcd/controller.py` | def `get_alpha` |
| Commit step features là gì | `methods/lgvcd/controller.py` | def `commit_step_features` |
| Feature → zscore → MLP → scalar | `methods/lgvcd/controller.py` | def `_predict` |
| Khởi tạo controller từ checkpoint | `methods/lgvcd/controller.py` | hàm `build_controller` |

---

## PHẦN 3: 13 Features — đầu vào của MLP

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Danh sách 13 feature | `vcd_core/sampling_utils.py` | dict `return {...}` cuối hàm `extract_step_features` |
| Entropy H_pos, H_neg, delta_H | `vcd_core/sampling_utils.py` | block `# Entropy` trong `extract_step_features` |
| KL divergence | `vcd_core/sampling_utils.py` | dòng `KL = sum(...)` |
| Rank features (rank_gap) | `vcd_core/sampling_utils.py` | block `# Rank` |
| Momentum features | `vcd_core/sampling_utils.py` | block `# Momentum` |
| rel_position (vị trí trong caption) | `vcd_core/sampling_utils.py` | dòng `rel_position = float(step_index) / ...` |
| Z-score normalize feature | `vcd_core/sampling_utils.py` | hàm `zscore_row` |

---

## PHẦN 4: VCD Contrastive Decoding (lõi inference)

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| CD tích hợp vào generate cho InternVL2 | `vcd_core/vcd_logits_processor.py` | class `VCDLogitsProcessor` |
| CD tích hợp vào generate cho Qwen/LLaVA | `vcd_core/sample.py` | hàm `greedy_search` |
| Step 0: prefill negative branch | `vcd_core/vcd_logits_processor.py` | `if self._neg_past_kv is None:` trong `__call__` |
| Step 1+: tại sao dùng `_lm` không phải `model` | `vcd_core/vcd_logits_processor.py` | comment dòng `self._lm = getattr(...)` |
| Công thức APC (cd_beta) | `vcd_core/vcd_logits_processor.py` | block `# APC` — `cutoff = math.log(...)` |
| Công thức CD: `(1+α)*pos - α*neg` | `vcd_core/sample.py` | dòng `contrastive_logits = (1 + cd_alpha) * ...` |
| Thay đổi alpha / cd_beta | CLI `--cd-alpha`, `--cd-beta` | hoặc sửa trực tiếp trong file |

---

## PHẦN 5: Negative Branch — ảnh nhiễu

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Công thức forward diffusion | `vcd_core/noise.py` | hàm `add_diffusion_noise` |
| Tại sao noise_step=500 | `vcd_core/noise.py` | comment giải thích + doc |
| Thay đổi noise_step | CLI `--noise-step` | hoặc sửa trong `noise.py` |

---

## PHẦN 6: Inference Pipeline

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Toàn bộ flow inference Qwen-VL-Chat | `scripts/infer_qwen.py` | vòng lặp chính + `run_inference` |
| Inference InternVL2-2B | `scripts/infer_internvl2.py` | hàm `_build_neg_inputs` |
| Inference Qwen2.5-VL | `scripts/infer_qwen25.py` | — |
| Inference LLaVA | `scripts/infer_llava.py` | — |
| So sánh nhanh các method (Qwen) | `scripts/smoke_compare_qwen.py` | dict `methods` |
| POPE inference (Qwen-VL-Chat) | `scripts/infer_qwen.py` | flag `--pope-dir` (re-use infer pipeline) |
| Tính POPE metrics từ JSONL | `scripts/eval_pope.py` | `--pred-dir` / `--pred-file` / `--prefix` |
| So sánh CHAIR giữa các run | `scripts/compare_chair_metrics.py` | `--pairs label=path.json ...` |

---

## PHẦN 7: Training LGVCD

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Loss function: gate + mag + hallu | `scripts/train_lgvcd.py` | `--lambda-mag`, `--lambda-hallu` |
| Focal loss cho gate | `scripts/train_lgvcd.py` | `--focal-gamma`, `--focal-alpha-pos` |
| Epochs, batch size, model arch | `scripts/train_lgvcd.py` | `--epochs`, `--batch-size`, `--model-arch` |

---

## PHẦN 8: Labeling Pipeline (step_type)

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| object_onset / continuation / non_object | `scripts/mark_onsets.py` | hàm `label_step`, `_is_object_token` |
| Build labels cho toàn dataset | `scripts/build_labels.py` | hàm `main` |
| Extract features offline | `scripts/extract_features.py` | hàm `main` |
| Relabel TAVCD từ VCD captions | `scripts/train_tavcd.py` | `--relabel` flag |

---

## PHẦN 9: Baselines

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| ICD (Instruction-based CD) | `baselines/icd.py` | `build_icd_state`, `ICDConfig` |
| MaskCD | `baselines/maskcd.py` | `build_maskcd_state` |
| VCD | `baselines/vcd.py` | `VCDConfig`, `build_vcd_negative_image` |
| TAVCD | `methods/tavcd/controller.py` | `TavcdController` |

---

## PHẦN 10: Kết quả & Ablation (cho paper)

| Thông tin truy cập | Mở file | Tìm gì |
|---|---|---|
| Kết quả LGVCD các model | `reports/lgvcd_results.md` | — |
| So sánh baseline | `reports/baseline_comparison.md` | — |
| Kết quả TAVCD | `reports/tavcd_results.md` | — |
| Ablation configs | `ablations/configs.json` | hyperparameter từng run |
| Ablation kết quả CSV | `ablations/results/offline_compare.csv` | — |
| Training log | `reports/lgvcd_training.md` | — |

---

## PHẦN 11: Tham số CLI quan trọng

| Tham số | Ý nghĩa | Giá trị mặc định |
|---|---|---|
| `--cd-alpha` | Alpha cố định cho VCD thuần | 0.5 |
| `--cd-beta` | APC cutoff β | 0.1 |
| `--noise-step` | Timestep diffusion cho negative image | 500 |
| `--mlp-alpha-clip` | Giới hạn trên alpha LGVCD | 0.6 |
| `--mlp-checkpoint` | Đường dẫn file `.pt` LGVCD | — |
| `--mlp-stats` | Đường dẫn `feature_stats.json` | — |
| `--max-new-tokens` | Số token tối đa | 200 |
| `--greedy` | Greedy decoding (bật để reproduce) | flag |
| `--seed` | Random seed | 42 |

---

## Quick cheat sheet: sửa gì → 1 dòng

```
alpha cố định    →  vcd_core/sample.py       →  cd_alpha = ...      hoặc  CLI --cd-alpha
cd_beta (APC)    →  vcd_core/sample.py       →  cd_beta = ...       hoặc  CLI --cd-beta
noise_step       →  vcd_core/noise.py        →  add_diffusion_noise()   hoặc  CLI --noise-step
alpha_clip       →  methods/lgvcd/model.py   →  _GateClassifierRuntime  hoặc  CLI --mlp-alpha-clip
in alpha/gate    →  vcd_core/sample.py       →  greedy_search()     →  print sau ctrl.get_alpha(...)
disable APC      →  vcd_core/sample.py       →  bỏ masked_fill(...)
alpha=0 (Regular)→  vcd_core/sample.py       →  cd_alpha = 0.0
gate hard 0/1    →  methods/lgvcd/controller.py  →  build_controller(..., gate_threshold=0.5)
```
