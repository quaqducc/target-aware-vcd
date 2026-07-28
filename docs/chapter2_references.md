# References cho Chapter 2 — Literature Review

Tổng hợp các paper liên quan cho hai section:
- **2.1.1**: Hallucination Mitigation in VLMs (định vị họ VCD trong landscape rộng hơn)
- **2.1.2**: Visual Contrastive Decoding and Its Variants (ưu tiên paper mới + dynamic α)

Mỗi mục có: tên, venue/năm, arXiv ID, GitHub (nếu có), tóm tắt method, lý do relevant.

---

## 2.1.1. Hallucination Mitigation in Vision-Language Models

Ba nhánh chính: training-based, RLHF/DPO-based, decoding-time. Họ VCD thuộc nhánh thứ ba — đây là điểm cần định vị rõ trong báo cáo.

### A. Training-based (instruction tuning, supervised correction)

#### LRV-Instruction (Liu et al., 2023)
- **Paper**: "Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning"
- arXiv: 2306.14565
- GitHub: https://github.com/FuxiaoLiu/LRV-Instruction
- **Method**: Bộ dataset 400k visual instruction với positive + negative samples (nonexistent object manipulation, knowledge manipulation). Fine-tune với robust instruction tuning.
- **Relevance**: đại diện cho hướng "fix hallucination bằng data quality + training".

#### Woodpecker (Yin et al., 2023)
- **Paper**: "Woodpecker: Hallucination Correction for Multimodal Large Language Models"
- arXiv: 2310.16045 (Science China Information Sciences 2024)
- GitHub: https://github.com/BradyFU/Woodpecker
- **Method**: Pipeline 5 bước post-hoc — extract key concepts → ask question → visual knowledge validation → claim generation → correction. Dùng external models (object detector + GPT).
- **Relevance**: đại diện hướng "post-hoc correction với external tools" — tương phản hoàn toàn với training-free decoding của VCD.

#### LURE (Zhou et al., 2024)
- **Paper**: "Analyzing and Mitigating Object Hallucination in Large Vision-Language Models"
- arXiv: 2310.00754 (ICLR 2024)
- GitHub: https://github.com/YiyangZhou/LURE
- **Method**: Train một revisor model dùng GPT-4 distillation, sửa hallucination phrases trong caption đã sinh.
- **Relevance**: revisor-based correction, đại diện supervised post-hoc.

### B. RLHF / Preference-based (DPO, RLAIF, alignment)

#### LLaVA-RLHF (Sun et al., 2023)
- **Paper**: "Aligning Large Multimodal Models with Factually Augmented RLHF"
- arXiv: 2309.14525
- GitHub: https://github.com/llava-rlhf/LLaVA-RLHF
- **Method**: RLHF với factually augmented reward model. Foundation paper cho hướng RL trên VLM.
- **Relevance**: foundational reference cho RLHF nhánh.

#### HA-DPO (Zhao et al., 2023)
- **Paper**: "Beyond Hallucinations: Enhancing LVLMs through Hallucination-Aware Direct Preference Optimization"
- arXiv: 2311.16839
- GitHub: https://github.com/opendatalab/HA-DPO
- **Method**: Build dataset positive (caption đúng) vs negative (caption có hallucination từ GPT-4 detection), DPO trên đó.
- **Relevance**: foundation cho DPO-based hallucination mitigation. Nên trích trong báo cáo như đại diện sớm của hướng này.

#### RLHF-V (Yu et al., 2024)
- **Paper**: "RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback"
- arXiv: 2312.00849 (CVPR 2024)
- GitHub: https://github.com/RLHF-V/RLHF-V
- **Method**: Segment-level human preference, dense DPO trên annotation chi tiết.
- **Relevance**: human-feedback intensive version, contrast với RLAIF.

#### RLAIF-V (Yu et al., 2024)
- **Paper**: "RLAIF-V: Aligning MLLMs through Open-source AI Feedback"
- arXiv: 2405.17220
- GitHub: https://github.com/RLHF-V/RLAIF-V
- **Method**: Divide-and-conquer scoring, open-source AI feedback (28k preference data), iterative DPO.
- **Relevance**: AI feedback thay vì human → đại diện hướng RLAIF.

#### POVID (Zhou et al., 2024)
- **Paper**: "Aligning Modalities in Vision Large Language Models via Preference Fine-tuning"
- arXiv: 2402.11411
- GitHub: https://github.com/YiyangZhou/POVID
- **Method**: Generate dispreferred responses bằng cách distort image + inject hallucination từ GPT-4V. Fine-tune LLaVA-1.5 với 17k preference data.
- **Relevance**: "Preference Optimization in VLLM with AI-Generated Dispreferences" — interesting alternative cách build preference data.

#### HSA-DPO (Xiao et al., 2024)
- **Paper**: "Detecting and Mitigating Hallucination in Large Vision Language Models via Fine-Grained AI Feedback"
- arXiv: 2404.14233
- **Method**: Train hallucination detection model → detect-then-rewrite pipeline → 6k preference data → hallucination severity-aware DPO.
- **Relevance**: severity-aware design — gần với gate idea (prioritize critical cases).

#### mDPO (2024)
- **Paper**: "mDPO: Conditional Preference Optimization for Multimodal Large Language Models"
- arXiv: 2406.11839
- GitHub: https://github.com/luka-group/mDPO
- **Method**: Conditional preference optimization với image preference + anchor terms để preserve visual grounding.
- **Relevance**: modern DPO variant specifically cho VLM.

### C. Decoding-time (training-free) — **vị trí của họ VCD**

#### DoLa (Chuang et al., 2023) — foundation
- **Paper**: "DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models"
- arXiv: 2309.03883 (ICLR 2024)
- GitHub: https://github.com/voidism/DoLa
- **Method**: Contrast logit từ early vs final layers của LLM. Foundation cho mọi contrastive decoding cho LLM.
- **Relevance**: lý thuyết gốc cho contrastive decoding (LLM-only, không phải VLM). Nên cite làm "predecessor" của VCD.

#### OPERA (Huang et al., 2024)
- **Paper**: "OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation"
- arXiv: 2311.17911 (CVPR 2024)
- GitHub: https://github.com/shikiw/OPERA
- **Method**: Beam search với (a) over-trust penalty trên logit knowledge aggregation patterns, (b) retrospection-allocation rollback khi detect.
- **Relevance**: training-free **nhưng không phải contrastive decoding** — đại diện cho hướng "decoding-time khác". Nên cite để đối chiếu với họ VCD.

#### HALC (Chen et al., 2024)
- **Paper**: "HALC: Object Hallucination Reduction via Adaptive Focal-Contrast Decoding"
- arXiv: 2403.00425 (ICML 2024)
- GitHub: https://github.com/BillChan226/HALC
- **Method**: Auto-focal grounding (local) + specialized beam search (global). External grounding model. **Adaptive focal-contrast** — có ý "adaptive" trong tên nhưng adaptive ở scope visual focus, không phải α.
- **Relevance**: hướng "decoding-time với external grounding" — một option vượt qua trần 18% trong future work của bạn.

#### IBD (Zhu et al., 2024)
- **Paper**: "IBD: Alleviating Hallucinations in Large Vision-Language Models via Image-Biased Decoding"
- arXiv: 2402.18476
- **Method**: Fine-tune image-biased LVLM bằng cách amplify attention vào visual tokens → contrast với original LVLM.
- **Relevance**: variant contrastive decoding khác — dùng model finetuned khác làm "neg branch" thay vì input perturbation.

#### VDD (Zhang et al., 2024)
- **Paper**: "Debiasing Multimodal Large Language Models"
- arXiv: 2403.05262
- **Method**: Post-hoc debiasing + debias sampling.
- **Relevance**: training-free debiasing, một option non-contrastive.

---

## 2.1.2. Visual Contrastive Decoding and Its Variants

Sắp xếp theo dòng thời gian + group theo nature, ưu tiên các paper dùng dynamic/adaptive α.

### Original lineage — input/output perturbation cố định α

#### VCD (Leng et al., 2023) — **paper gốc**
- arXiv: 2311.16922 (CVPR 2024 Highlight)
- GitHub: https://github.com/DAMO-NLP-SG/VCD
- **Method**: Gaussian noise vào ảnh đầu vào → nhánh neg. Công thức `(1+α)·logit_pos − α·logit_neg` với α=1 cố định.
- **Relevance**: foundation paper, anchor của Chapter 2 và baseline trong Chapter 5.

#### ICD (Wang et al., 2024)
- arXiv: 2403.18715 (ACL Findings 2024)
- GitHub: https://github.com/p1k0pan/ICD
- **Method**: Instruction perturbation thay vì image — thêm role prompt như "you are a confused assistant" để tạo nhánh neg.
- **Relevance**: variant đầu tiên thay đổi cách tạo neg branch. Baseline tham chiếu cho bạn.

#### AGLA (Lackel et al., 2024)
- arXiv: 2406.12718 (CVPR 2025)
- GitHub: https://github.com/Lackel/AGLA
- **Method**: Assembly of Global and Local Attention. Global = ảnh gốc, local = ảnh được mask theo image-prompt matching. Contrast hai phía.
- **Relevance**: đại diện hướng "tạo neg branch dùng attention" — không phải Gaussian noise. **α vẫn cố định.**

#### VACoDe (Lee et al., 2024)
- arXiv: 2408.00253 (NeurIPS 2024 workshop)
- GitHub: https://github.com/sihyun77/VACoDe
- **Method**: Visual Augmented Contrastive Decoding — automatically chọn loại augmentation tốt nhất theo softmax distance.
- **Relevance**: **chọn augmentation adaptively** nhưng **α vẫn cố định**. Idea adapt được áp dụng ở mức "chọn neg branch", không phải scale tương phản.

#### SID (Huo et al., 2024)
- arXiv: 2408.02032 (ICLR 2025)
- GitHub: https://github.com/huofushuo/SID
- **Method**: Self-Introspective Decoding. Tỉa adaptive vision tokens ở early layer để tạo "hallucinatory" neg branch (ngược với AGLA — không mask theo prompt mà tỉa selectively).
- **Relevance**: **token pruning adaptive** nhưng α cố định.

#### MaskCD (Deng et al., 2025) — bạn đang dùng làm baseline
- arXiv: 2510.02790 (EMNLP Findings 2025)
- GitHub: https://github.com/Deng-Jingyuan (repo cụ thể chưa thấy public)
- **Method**: Identify "image heads" trong LLM backbone (heads chú ý cao vào image tokens), mask chúng để tạo neg branch. Test trên LLaVA-1.5 và **Qwen-VL** với CHAIR/POPE/AMBER/MME.
- **Relevance**: rất phù hợp baseline của bạn vì test trên Qwen-VL. Paper cũng ablation α — claim "even when α takes a large value, MaskCD can still operate stably" → khác với observation của bạn về α cố định bị giới hạn.

### Adaptive/Dynamic α — **đặc biệt quan trọng cho bạn**

Đây là các paper có ý "α theo token/step", trực tiếp competing với project bạn.

#### CATCH (Wu et al., 2024)
- **Paper**: "CATCH: Complementary Adaptive Token-level Contrastive Decoding to Mitigate Hallucinations in LVLMs"
- arXiv: 2411.12713
- **Method**: Information Bottleneck-based, 3 module: Complementary Visual Decoupling (tách image thành dual và residual), Non-Visual Screening (detect hallucination), **Adaptive Token-level Contrastive Decoding (ATCD)** — chọn strategy dựa JSD per token. "Dynamically performed at each token generation step."
- **Relevance**: **paper closest với ý tưởng của bạn** về token-level adaptive. Khác biệt:
  - CATCH: chọn giữa "subtract" và "enhance" dựa JSD threshold
  - Bạn: học α liên tục trên grid 10 giá trị với MLP
  Phải đối chiếu trong Chapter 2 và Chapter 5.

#### Octopus (Suo et al., 2025)
- **Paper**: "Octopus: Alleviating Hallucination via Dynamic Contrastive Decoding"
- arXiv: 2503.00361 (CVPR 2025)
- GitHub: https://github.com/LijunZhang01/Octopus
- **Method**: "Hallucination causes are hybrid and each generative step faces a unique hallucination challenge." Adaptively identify hallucination types per step, chọn giữa các CD strategies (VCD, SID, ICD,...).
- **Relevance**: **same motivation với bạn** ("một α không đủ cho mọi step"). Khác biệt:
  - Octopus: meta-controller chọn giữa CD methods → strategy-level adaptive
  - Bạn: α-level adaptive trong cùng một CD method
  Trong Chapter 2.2.4, viết explicit: "Octopus operates at the strategy level, our work at the parameter level."

#### Mixture of Decoding / MoD (Chen et al., 2025)
- **Paper**: "Mixture of Decoding: An Attention-Inspired Adaptive Decoding Strategy"
- arXiv: 2505.17061
- **Method**: Đánh giá độ tin cậy của model attention vào image tokens → chọn giữa contrastive decoding (khi attention không tin cậy) và regular decoding (khi attention tin cậy). **Adaptive switching theo token.**
- **Relevance**: closest đến ý "gate mechanism" của bạn — adaptive *whether to do CD*. Khác:
  - MoD: gate dựa trên attention reliability
  - Bạn: gate dựa trên 14 distributional features
  Đáng cite làm parallel work.

#### ECD (Friedrich et al., 2025)
- **Paper**: "Efficient Contrastive Decoding with Probabilistic Hallucination Detection"
- arXiv: 2504.12137 (ECML PKDD 2025)
- **Method**: Lightweight meta-classifier predict hallucination probability per token. Contrast token probabilities với hallucination scores theo công thức `(1 + α) log p_θ − α log p_f`. Outperform VCD, ICD trên multiple benchmarks.
- **Relevance**: **second closest paper** đến project bạn. Khác biệt:
  - ECD: classifier predict hallu probability → contrast với log p_f trực tiếp
  - Bạn: MLP predict α conditional → áp vào công thức contrastive standard
  Đây là direct competitor trong Chapter 5.

#### ATED (Anonymous, 2025)
- **Paper**: "Beyond Single Models: Mitigating Multimodal Hallucinations via Adaptive Token Ensemble Decoding"
- arXiv: 2510.18321
- **Method**: Multi-path decoding với multiple models, dynamically chọn và weight token-level outputs theo greedy uncertainty-minimization per step.
- **Relevance**: token-level adaptive ensemble, related nhưng cần multiple models (đắt hơn). Nên nhắc trong Chapter 2.

#### PM (Through the Magnifying Glass, Chen et al., 2025)
- **Paper**: "Through the Magnifying Glass: Adaptive Perception Magnification for Hallucination-Free VLM Decoding"
- arXiv: 2503.10183
- **Method**: Adaptive magnification của perception signals theo step.
- **Relevance**: adaptive theo step, không cùng cơ chế nhưng cùng tinh thần.

### Variants mới — alternative negative branch / retrieval

#### DCD (Wei et al., 2025)
- **Paper**: "Decoupling Contrastive Decoding: Robust Hallucination Mitigation in MLLMs"
- arXiv: 2504.08809 (NeurIPS 2025)
- GitHub: https://github.com/HKUST-LongGroup/DCD
- **Method**: Decouple positive và negative branches với separate fine-tuned projectors. Robust to hyperparameter (α). Support Qwen2.5-VL.
- **Relevance**: cùng family Qwen-VL — có thể chạy đối chiếu trực tiếp. Đáng đưa vào baseline nếu thời gian.

#### RVCD (Lee et al., 2025)
- **Paper**: "Retrieval Visual Contrastive Decoding"
- arXiv link: search "RVCD ACL Findings 2025"
- GitHub: https://github.com/JiHoonLee9898/RVCD
- **Method**: Retrieve external visual references để construct contrastive baseline.
- **Relevance**: hướng "vượt trần 18%" với external grounding — Future Work direction.

#### LayerCD (Sept 2025)
- **Paper**: "LayerCD: Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding"
- arXiv: search "LayerCD 2025"
- **Method**: Layer-level contrast giống DoLa nhưng cho VLM.
- **Relevance**: mới, đáng nhắc trong Related Work timeline.

### Critique của họ contrastive decoding — **bắt buộc cite**

#### Mirage / CD-Rethink (Yin et al., 2025) ⭐
- **Paper**: "The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs?"
- arXiv: 2504.10020 (NeurIPS 2025)
- GitHub: https://github.com/ustc-hyin/cd_rethink
- **Method**: Phân tích phê phán — claim cải thiện trên POPE của VCD/ICD/SID là "highly misleading", performance gains "entirely unrelated to its intended goal". Introduce spurious improvement methods để chứng minh.
- **Relevance**: **đây là paper bạn đã dùng làm nền cho Finding 3**. Nên cite kỹ trong Chapter 2.3 (Critical Analyses) và Chapter 4 (định lượng phê phán này bằng số liệu support coverage 18%).

#### Delve into Visual Contrastive Decoding (Lee et al., 2024)
- arXiv: 2412.06775
- **Method**: Empirical analysis của VCD-family — khi nào work, khi nào không.
- **Relevance**: parallel critique, có thể cite cùng Mirage.

---

## Tóm tắt: paper bắt buộc cite cho project của bạn

Trong Chapter 2 Literature Review, **đây là set tối thiểu**:

**2.1.1 (định vị)**:
- LLaVA-RLHF, HA-DPO, RLHF-V (RLHF nhánh)
- Woodpecker, LURE (post-hoc)
- OPERA, DoLa (decoding-time non-VCD)

**2.1.2 (VCD và variants)**:
- VCD (gốc)
- ICD, AGLA, VACoDe, SID, MaskCD (lineage và baseline của bạn)
- **CATCH, Octopus, MoD, ECD** ⭐ — direct competitors về dynamic α
- DCD, RVCD (variants cùng năm, cùng Qwen-VL ecosystem)
- HALC (adaptive focal-contrast, related naming)
- Mirage/CD-Rethink ⭐ — bắt buộc cho phê phán

## Chiến lược viết Chapter 2

**Section 2.1.1**: viết theo 3 paragraph, mỗi paragraph cho 1 category (training/RLHF/decoding), kết thúc bằng câu định vị: *"Our work belongs to the decoding-time family, building specifically on Visual Contrastive Decoding."*

**Section 2.1.2**: 
- Mở: VCD gốc + công thức + α cố định
- Paragraph 1: variants thay đổi neg branch (ICD, AGLA, SID, VACoDe, MaskCD)
- Paragraph 2: variants với adaptive/dynamic decision making (CATCH, Octopus, MoD, ECD) — **đây là phần phải viết kỹ vì closest đến work của bạn**
- Paragraph 3: critique (Mirage) → dẫn vào Chapter 4

**Positioning statement** ở cuối 2.1.2: 
> "Recent work (CATCH, Octopus, MoD, ECD) explores adaptive decoding from different angles: token-level strategy switching, meta-controller selection between CD methods, attention-based gate, and probabilistic hallucination scoring. Our work occupies a distinct niche — learning conditional α within VCD itself via a lightweight MLP, operating at the hyperparameter level rather than the strategy or detector level. This positions our contribution as orthogonal and potentially complementary to these approaches."
