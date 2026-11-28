# Bàn giao dự án: Adaptive Visual Contrastive Decoding (LGVCD / TAVCD)

Viết ngày 2026-11-28 cho người tiếp nhận dự án. Tác giả đã dừng dự án và **sẽ không có mặt
để trả lời câu hỏi**, nên tài liệu này cố gắng chứa đủ mọi thứ: dự án là gì, từng file nằm ở đâu,
cách dựng môi trường chạy được, lệnh nào thực sự chạy đúng, số liệu nào đáng tin, và cái gì đang hỏng.

Đọc mục 0-3 trước (khoảng 30 phút). Các mục còn lại dùng để tra cứu.

| | |
|---|---|
| Code | repo này, `git@github.com:quaqducc/target-aware-vcd.git` (nhánh `main`) |
| Dữ liệu, bài báo, luận văn | thư mục Google Drive `VCD` (xin quyền truy cập từ chủ sở hữu, Đàm Quang Đức), danh mục chi tiết trong [docs/handover/DATA_MANIFEST.md](docs/handover/DATA_MANIFEST.md) |
| Khôi phục dữ liệu vào repo | `python scripts/restore_backup.py --backup-dir <thư mục tải về> --verify` |
| Đã kiểm chứng ngày 2026-11-28 | khôi phục kèm checksum, tính lại CHAIR cho kết quả đã commit (COCO + VOC), unit test (mục 5) |

---

## Mục lục

0. [Tóm tắt trong 10 dòng](#0-tóm-tắt-trong-10-dòng)
1. [Nghiên cứu trong một trang](#1-nghiên-cứu-trong-một-trang)
2. [Bẫy tên gọi: LGVCD và TAVCD](#2-bẫy-tên-gọi-lgvcd-và-tavcd)
3. [Lấy code và dữ liệu](#3-lấy-code-và-dữ-liệu)
4. [Môi trường](#4-môi-trường)
5. [Kiểm tra môi trường (chỉ cần CPU, ~15 phút)](#5-kiểm-tra-môi-trường-chỉ-cần-cpu-15-phút)
6. [Cách chạy](#6-cách-chạy)
7. [Kết quả: số liệu nằm ở đâu và tin cái nào](#7-kết-quả-số-liệu-nằm-ở-đâu-và-tin-cái-nào)
8. [Vấn đề đã biết (đọc trước khi công bố bất cứ thứ gì)](#8-vấn-đề-đã-biết-đọc-trước-khi-công-bố-bất-cứ-thứ-gì)
9. [Việc còn dang dở và bước tiếp theo nên làm](#9-việc-còn-dang-dở-và-bước-tiếp-theo-nên-làm)
10. [Bản đồ repo](#10-bản-đồ-repo)
11. [Luận văn, bài báo và ghi chú](#11-luận-văn-bài-báo-và-ghi-chú)
12. [Tài khoản, thông tin bí mật, dịch vụ bên ngoài](#12-tài-khoản-thông-tin-bí-mật-dịch-vụ-bên-ngoài)
13. [Lịch sử dự án](#13-lịch-sử-dự-án)

---

## 0. Tóm tắt trong 10 dòng

1. **Vấn đề:** mô hình ngôn ngữ thị giác (VLM) bịa ra vật thể không có trong ảnh khi sinh caption
   (hallucination). Visual Contrastive Decoding (VCD, Leng et al. 2023) giảm hiện tượng này bằng cách
   so sánh logit của model trên ảnh thật với logit trên ảnh đã thêm nhiễu, dùng một hệ số α cố định
   cho mọi token.
2. **Ý tưởng:** dự đoán α cho từng bước giải mã bằng một MLP rất nhỏ (~10K tham số) từ các đặc trưng
   rẻ của hai phân phối logit, để chỉ can thiệp ở những bước có ích.
3. **Phương pháp chính (tên trong code: `lgvcd`):** gate head (có can thiệp hay không) × magnitude head
   (40 lớp, α ∈ [-4, 4] bước 0.2). 10 đặc trưng đầu vào. Mỗi backbone một checkpoint.
4. **Các backbone đã có kết quả:** Qwen-VL-Chat, LLaVA-1.5-7B, Qwen2-VL-2B, BLIP-2 OPT-2.7B,
   Moondream2. Baseline: giải mã thường (regular), VCD, ICD, SID (MaskCD chỉ có một phần).
5. **Đánh giá:** CHAIR (đo ảo giác vật thể) trên 700 ảnh COCO val2014 và 700 ảnh VOC2007 test.
   Toàn bộ caption gốc và điểm số đã commit trong `results/`.
6. **Kết quả, nói thẳng:** trên đủ 700 ảnh, phương pháp **không** tốt hơn VCD α cố định một cách nhất
   quán (mục 7). Bảng chính của bản nháp ICLR dùng một tập con 500 ảnh được chọn sao cho phương pháp
   thắng, và bài không nói điều đó (mục 8.1).
7. **Sản phẩm đã có:** luận văn tốt nghiệp (giữa năm 2026, phiên bản 13 đặc trưng cũ), slide bảo vệ,
   bản nháp ICLR 2027 "TAVCD" (tiếng Anh + tiếng Việt), code này, các checkpoint đã train, khoảng
   110 GB logit và dataset trên Drive.
8. **Tình trạng:** đã dừng. Commit code cuối 2026-09-29, backup 2026-10-02.
9. Code trên GitHub **giống hệt** code trong backup (đã so từng file).
10. Dữ liệu lớn **không** nằm trong git; `scripts/restore_backup.py` đặt chúng vào đúng chỗ.

---

## 1. Nghiên cứu trong một trang

**Quy tắc giải mã VCD** (tại mỗi bước t, cài đặt trong `vcd_core/sample.py`):

```
logit_cd = (1 + α) · logit(x | ảnh) − α · logit(x | ảnh nhiễu)
APC mask: token có logit_pos < log(β) + max(logit_pos) bị gán −inf      (β = 0.1)
ảnh nhiễu: forward diffusion tại bước 500 (vcd_core/noise.py)
```

VCD gốc dùng α = 0.5 cho mọi token. Phân tích của dự án (chương 4 luận văn, `reports/`) cho thấy:

- ~94% bước giải mã không phải token vật thể, nên không cần contrast → cần **gate**.
- Với nhiều bước vật thể, α có thể sửa được ảo giác lại là **số âm** → magnitude phải cho phép cả
  hai dấu.
- Với ~82% ca ảo giác, token đúng thậm chí không nằm trong top-50, nên không α nào thuộc họ VCD
  sửa được (một giới hạn mang tính cấu trúc, "chỉ ~18% với tới được").

**LGVCD / α thích nghi** (`methods/lgvcd/`): ở mỗi bước, tính 10 đặc trưng từ phân phối positive và
negative, chuẩn hóa z-score bằng `feature_stats.json`, rồi chạy MLP:

```
đặc trưng (10): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max, top1_logit_gap,
                momentum_delta_H, momentum_KL, rel_position        (src/features.py)
trunk:  Linear(10→128) → ReLU → Dropout → Linear(128→64) → ReLU → Dropout
gate:   Linear(64→1) → sigmoid
mag:    Linear(64→40) → softmax trên lưới α {−4.0 … 4.0 bước 0.2, không có 0}
α_t  =  sigmoid(gate) · E[α | mag]          (tùy chọn --mlp-alpha-clip, --mlp-gate-threshold)
```

**Nhãn huấn luyện** (`src/labeling.py`, `scripts/build_labels.py`): từ các lần chạy VCD có ghi log
trên ảnh COCO không trùng với tập đánh giá, tìm các bước bắt đầu một từ chỉ vật thể (object onset,
`src/onset.py`), và với mỗi bước tìm α trong lưới đẩy được một token đúng (ground truth) lên hạng 1.
Bước nào không có α nào làm được thì bị loại khỏi loss của magnitude. Loss của gate là focal loss.

---

## 2. Bẫy tên gọi: LGVCD và TAVCD

Cùng một cái tên mang nghĩa khác nhau ở những chỗ khác nhau. Dùng bảng này mỗi khi đọc một file:

| Ở đâu | "LGVCD" nghĩa là | "TAVCD" nghĩa là |
|---|---|---|
| **Code hiện tại** (`checkpoints/lgvcd/`, `methods/lgvcd/`, `--cd-method lgvcd`, `results/*/lgvcd.jsonl`) | phương pháp chính hiện tại: **10 đặc trưng, lưới α 40 lớp** | một phương pháp cũ, khác hẳn: MLP sign×scale, đầu vào 107 chiều (`methods/tavcd/`, `checkpoints/tavcd/`) |
| `checkpoints/lgvcd_old/`, PDF luận văn, `reports/lgvcd_*.md`, `ablations/` | phiên bản đầu: **13 đặc trưng, lưới 10 lớp ±2.5**, chỉ Qwen-VL-Chat | phương pháp sign×scale cũ như trên |
| Bản nháp ICLR 2027 (`vcd-paper/template/iclr2027/`) và tên repo GitHub | - | **phương pháp chính hiện tại** (= `lgvcd` trong code) |

Quy tắc: **code là nguồn sự thật.** Nhiều tài liệu ghi "13 đặc trưng" hoặc "14 đặc trưng"; checkpoint
đang dùng có 10 đặc trưng liệt kê ở trên (xem `feature_stats.json` của chúng).

---

## 3. Lấy code và dữ liệu

### 3.1 Clone

```bash
git clone git@github.com:quaqducc/target-aware-vcd.git
cd target-aware-vcd
```

Có một nhánh chưa merge, `origin/feat/ascd-integration` (5 commit, 2026-09-04): thêm baseline ASCD cho
LLaVA (`baselines/ascd.py`, một score map của hallucination head, sửa `infer_llava.py` và
`vcd_core/sample.py`). Chưa có kết quả nào cho nó. Bỏ qua nếu không cần baseline này.

### 3.2 Tải backup từ Drive

Tải cả thư mục Drive `VCD` vào một thư mục (ví dụ `~/vcd-backup`). Drive sẽ trả về các file tên
`VCD-<timestamp>-1-001.zip ...` cùng vài file lớn có hậu tố `-00N`; cứ để nguyên tên như vậy. Tổng
dung lượng tải: ~32 GB. Từng file là gì: xem [DATA_MANIFEST.md](docs/handover/DATA_MANIFEST.md).

Không cần tải tất cả:

| Bạn muốn | Tải tối thiểu |
|---|---|
| Đọc kết quả, chấm lại CHAIR, viết về dự án | `vcd_eval_sets.zip`, `vcd_results.zip`, `vcd_paper.zip` (~350 MB) |
| Chạy inference / đánh giá phương pháp mới | như trên (+ trọng số model từ Hugging Face) |
| Train lại LGVCD cho BLIP-2 / LLaVA / Moondream2 / Qwen2-VL-2B | + `vcd_data_small.zip`, `vcd_data_qwen2vl2b.zip` |
| Train lại LGVCD cho Qwen-VL-Chat | + `vcd_data_qwen_chat.zip` (giải nén ra 16 GB) |
| Dựng lại nhãn huấn luyện từ log gốc | + `qwen.zip`, `vcd_logit_logs_v2_llava.zip` |
| Tìm hiểu lịch sử trước tháng 7 | + `vcd_root_repo_full_history.bundle` |

### 3.3 Khôi phục vào repo

```bash
python scripts/restore_backup.py --backup-dir ~/vcd-backup --dry-run    # xem file nào đi đâu
python scripts/restore_backup.py --backup-dir ~/vcd-backup --verify     # bộ mặc định, ~7 GB trên đĩa
python scripts/restore_backup.py --backup-dir ~/vcd-backup --only data_qwen_chat raw_logits
```

Nhóm mặc định: `eval_sets` (annotation COCO + 500 ảnh đánh giá), `results_extra` (`chair_strict.pkl`,
`outputs/fail_analysis/` cũ), `data_small`, `data_qwen2vl2b`, `paper` (đặt ở `../vcd-paper/`, ngoài
repo). Nhóm tùy chọn: `data_qwen_chat` (16 GB), `raw_logits` (`data/raw_logits/qwen.zip` giữ nguyên
dạng zip + log LLaVA 14 GB), `raw_chunks` (32 GB, một lần ghi log dạng chunk cũ mà không script hiện
tại nào đọc). `--all` khôi phục tất cả (cần trống ~110 GB).

Script không bao giờ đụng vào file mà git đang theo dõi, nên `git status` vẫn sạch (mọi thứ nó ghi ra
đều nằm trong `.gitignore`). Script chỉ dùng thư viện chuẩn và có test (`tests/test_restore_backup.py`).
Exit code: 0 thành công, 1 thiếu archive, 2 sai checksum, 3 có đường dẫn không an toàn bị bỏ qua.

### 3.4 Những gì không có trong backup

- **Trọng số model:** tải từ Hugging Face (id ở mục 4.3).
- **Ảnh COCO ngoài 500 ảnh đánh giá:** 200 ảnh thêm của tập n=700 và toàn bộ ảnh huấn luyện.
  `bash download_coco.sh <dir>` tải val2014 (6.3 GB); `vast_setup.sh` cũng làm việc này.
- **Ảnh JPEG của VOC2007:** `python scripts/download_voc2007_annotations.py` chỉ tải annotation. Tự
  tải `VOCtest_06-Nov-2007.tar` để có ảnh. Lưu ý file câu hỏi VOC ghi tên ảnh là `000001.JPEG` nhưng
  file thật là `000001.jpg`; trên hệ thống phân biệt hoa thường cần đổi tên hoặc tạo symlink.

---

## 4. Môi trường

### 4.1 Python và venv

Python 3.10+ (code dùng cú pháp `X | None`); tác giả dùng 3.11 trên máy và 3.12 trên Vast.ai.
**Các backbone cần những phiên bản `transformers` xung đột nhau, nên dùng mỗi họ một venv:**

| venv | Backbone | Cài đặt |
|---|---|---|
| `venv-qwen` | Qwen-VL-Chat | `pip install -r requirements.txt` (transformers 4.31.0) + `scikit-learn pycocotools` |
| `venv-llava` | LLaVA-1.5-7B | `pip install -r requirements-llava.txt` (transformers ≥4.36; code đã vá cho 4.45+ và 5.x) |
| `venv-small` | Qwen2-VL-2B, BLIP-2, Moondream2 | `pip install torch "transformers==4.44.2" accelerate einops pandas pyarrow nltk matplotlib qwen-vl-utils` (Moondream2 cần đúng 4.44.2, revision `2024-08-26`) |
| `venv-cpu` | chấm CHAIR, gán nhãn, train MLP, test | `pip install torch numpy pandas pyarrow nltk tqdm pytest wandb` (phiên bản mới nào cũng được) |

Mọi venv dùng để chấm CHAIR cần tải dữ liệu NLTK một lần:

```bash
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','wordnet','omw-1.4']]"
```

Các gói code có dùng nhưng thiếu trong file requirements: `scikit-learn`, `pycocotools`,
`qwen-vl-utils`, `transformers_stream_generator` (notebook Qwen), `timm` và `sentencepiece`
(InternVL2), `bitsandbytes` (LLaVA mặc định chạy 4-bit).

**Windows:** đặt `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`), nếu không các script sẽ lỗi khi in
ký tự `↓`/`Δ`.

### 4.2 Phần cứng

- Train MLP, gán nhãn, chấm CHAIR: CPU là đủ.
- Qwen-VL-Chat 7B fp16: một GPU ≥24 GB (`infer_qwen.py` gọi `.cuda()` cho toàn bộ model).
- LLaVA-1.5-7B: mặc định 4-bit (`--load-in-4bit`), vừa với RTX 3090/A5000 24 GB.
- BLIP-2 ~6 GB, Moondream2 ~4 GB, Qwen2-VL-2B nhỏ.
- Số đo thực tế: LLaVA n=700 trên RTX A5000 mất ~49 phút với giải mã thường và 2-2.5 giờ cho mỗi
  phương pháp contrastive (mỗi token cần hai lần forward).
- Tác giả thuê máy Vast.ai (`vast_*.sh`, đường dẫn `/workspace` và `/root/vcd`) và dùng notebook Kaggle
  (GPU T4) để ghi log logit.

### 4.3 Model

| Tên trong code | Id Hugging Face | Ghi chú |
|---|---|---|
| `qwen_chat` | `Qwen/Qwen-VL-Chat` | cần `trust_remote_code`; bản vá của model nằm trong `models/qwen_vl/` |
| `llava` | `llava-hf/llava-1.5-7b-hf` | bản vá trong `models/llava_v15/` |
| `qwen2vl2b` | `Qwen/Qwen2-VL-2B-Instruct` | |
| `blip2_opt` | `Salesforce/blip2-opt-2.7b` | hardcode trong `infer_blip2_opt.py` |
| `moondream2` | `vikhyatk/moondream2`, revision `2024-08-26` | |
| `internvl2` | `OpenGVLab/InternVL2-2B` (inference) / `InternVL2-1B` (notebook ghi log) | chỉ có checkpoint cũ |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` | chỉ dùng cho thí nghiệm chuyển giao |

Dùng `huggingface-cli download <id> --local-dir models_ckpt/<tên>` rồi truyền
`--model-path models_ckpt/<tên>`, hoặc truyền thẳng id để tự tải.

---

## 5. Kiểm tra môi trường (chỉ cần CPU, ~15 phút)

Các lệnh dưới đây đã chạy ngày 2026-11-28 trên một bản khôi phục mới, và là cách nhanh nhất để chắc
chắn code và dữ liệu khớp nhau.

```bash
# 1. unit test
python -m pytest tests/ -q
#   kỳ vọng: tất cả qua, trừ
#   tests/test_vcd_dry.py::TestLGVCDController::test_checkpoint_exists
#   (test tìm checkpoints/lgvcd/qwen/, thư mục đã đổi tên thành qwen_chat/; vô hại)
#   kết quả thực tế: 1 failed, 58 passed, 4 skipped

# 2. tính lại CHAIR cho caption đã commit và so với điểm đã commit
python scripts/run_chair_compare.py --results-dir results/coco/llava --model-name llava \
    --chair-cache chair_strict.pkl --save-json /tmp/llava_coco.json
python scripts/run_chair_compare.py --results-dir results/voc/llava --model-name llava-voc \
    --chair-cache chair_voc_voc2007_test.pkl --save-json /tmp/llava_voc.json
#   so với results/coco/llava/chair_results.json và results/voc/llava/chair_results.json
#   chênh lệch tuyệt đối lớn nhất quan sát được: 0.0 (COCO LLaVA), 1e-4 (COCO Qwen-VL-Chat), 1.4e-5 (VOC LLaVA)
```

Nếu bước 2 báo `FileNotFoundError: chair_strict.pkl` thì bạn chưa chạy khôi phục; nếu lỗi trong NLTK
thì tải dữ liệu NLTK (mục 4.1).

---

## 6. Cách chạy

Mọi lệnh chạy từ thư mục gốc của repo. Các lệnh dưới đây đã đối chiếu với định nghĩa argparse; một số
lệnh trong `README.md`/`docs/` cũ dùng cờ không tồn tại (liệt kê ở mục 8.4).

### 6.1 Inference cho một backbone và một phương pháp

Cấu hình chuẩn của mọi kết quả n=700 (theo `vcd-paper/notes/EXPERIMENT_LOG.md`):
`--greedy --seed 42 --cd-alpha 0.5 --cd-beta 0.1 --noise-step 500 --max-new-tokens 256`,
`--sid-suppress-ratio 0.5` cho SID, **không** dùng `--mlp-alpha-clip`. Nhật ký không ghi giới hạn
token cho lần chạy Qwen-VL-Chat; mặc định của `infer_qwen.py` là
`--max-new-tokens 512 --min-new-tokens 128`.

**Qwen-VL-Chat** (`scripts/infer_qwen.py`, venv-qwen):

```bash
Q=eval_sets/n700/questions_700.jsonl; IMG=<thư mục ảnh coco val2014>; M=Qwen/Qwen-VL-Chat
COMMON="--model-path $M --image-folder $IMG --question-file $Q --greedy --seed 42"
CD="--use-cd --cd-alpha 0.5 --cd-beta 0.1 --noise-step 500"
python scripts/infer_qwen.py $COMMON                         --answers-file outputs/qwen_chat/regular.jsonl
python scripts/infer_qwen.py $COMMON $CD                     --answers-file outputs/qwen_chat/vcd.jsonl
python scripts/infer_qwen.py $COMMON $CD \
    --mlp-checkpoint checkpoints/lgvcd/qwen_chat/best.pt \
    --mlp-stats checkpoints/lgvcd/qwen_chat/feature_stats.json --answers-file outputs/qwen_chat/lgvcd.jsonl
python scripts/infer_qwen.py $COMMON $CD --cd-method icd     --answers-file outputs/qwen_chat/icd.jsonl
python scripts/infer_qwen.py $COMMON $CD --cd-method sid --sid-suppress-ratio 0.5 --answers-file outputs/qwen_chat/sid.jsonl
# phương pháp cũ: $CD --cd-method tavcd --tavcd-checkpoint checkpoints/tavcd/qwen/best.pt
```

**LLaVA-1.5-7B** (`scripts/infer_llava.py`, venv-llava): các cờ như trên, thêm
`--cd-method {base,lgvcd,icd,tavcd,maskcd,sid}`, `--resume`, `--empty-cache-every 1`. Với LGVCD truyền
`--cd-method lgvcd --mlp-checkpoint checkpoints/lgvcd/llava/best.pt
--mlp-stats checkpoints/lgvcd/llava/feature_stats.json` (đường dẫn stats mặc định
`data/llava/feature_stats.json` chỉ có sau khi khôi phục). Đặt
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**Qwen2-VL-2B, BLIP-2, Moondream2** (`scripts/infer_{qwen2vl2b,blip2_opt,moondream2}.py`, venv-small):
một lệnh chạy cả năm phương pháp và tự chạy tiếp theo `question_id` nếu bị ngắt:

```bash
python scripts/infer_qwen2vl2b.py --image-dir $IMG --question-file $Q --out-dir outputs/qwen2vl2b --method all \
    --lgvcd-ckpt checkpoints/lgvcd/qwen2vl2b/best.pt --lgvcd-stats checkpoints/lgvcd/qwen2vl2b/feature_stats.json
python scripts/infer_blip2_opt.py  --image-dir $IMG --question-file $Q --out-dir outputs/blip2_opt  --method all \
    --lgvcd-ckpt checkpoints/lgvcd/blip2_opt/best.pt  --lgvcd-stats checkpoints/lgvcd/blip2_opt/feature_stats.json
python scripts/infer_moondream2.py --image-dir $IMG --question-file $Q --out-dir outputs/moondream2 --method all \
    --lgvcd-ckpt checkpoints/lgvcd/moondream2/best.pt --lgvcd-stats checkpoints/lgvcd/moondream2/feature_stats.json
```

Luôn truyền tường minh `--lgvcd-ckpt/--lgvcd-stats`: giá trị mặc định trong script BLIP-2 và
Moondream2 trỏ tới đường dẫn không còn tồn tại, và nếu thiếu checkpoint thì script Qwen2-VL sẽ **âm
thầm bỏ** phương pháp lgvcd (hãy xem log).

Đầu ra: mỗi phương pháp một file JSONL, `{question_id, text, ...}`. `question_id` là id ảnh COCO (với
VOC là chỉ số dòng trong `ImageSets/Main/test.txt`).

### 6.2 Đánh giá CHAIR

Một thư mục gồm các file `<method>.jsonl` (cách nên dùng):

```bash
python scripts/run_chair_compare.py --results-dir outputs/qwen_chat --model-name qwen_chat \
    --chair-cache chair_strict.pkl --save-json outputs/qwen_chat/chair_results.json
# VOC: --chair-cache chair_voc_voc2007_test.pkl
```

Một file đơn lẻ:

```bash
python scripts/eval_chair.py --cap_file outputs/qwen_chat/lgvcd.jsonl --image_id_key question_id \
    --caption_key text --cache chair_strict.pkl --coco_path eval_instances --save_path out.json
```

`chair_strict.pkl` lấy từ backup (hoặc dựng lại: `python scripts/eval_chair.py
--build-cache-only --coco_path eval_instances`, ~2 phút). Điểm trong `chair_results.json` ở dạng phân
số; nhân 100 để ra số trong bảng. CHAIR ở đây dùng `CHAIRStrict` (ground truth chỉ từ instance
annotation, chỉ tính danh từ); `--legacy` cho ra CHAIR gốc.

**VOC:** kết quả VOC đã commit dùng 700 ảnh lấy bằng `random.seed(42); random.sample(<các dòng của
questions.jsonl>, 700)` từ `eval_sets/voc/voc2007_test/questions.jsonl`. File 700 dòng này chưa từng
được lưu; dựng lại bằng đúng một dòng Python đó, hoặc lấy id từ `results/voc/<model>/regular.jsonl`.

**POPE:** chỉ có script tính chỉ số (`scripts/eval_pope.py --pred-dir <dir> --prefix <p>`). Repo
không có câu hỏi/ảnh POPE và không có script inference POPE.

### 6.3 Train lại LGVCD

Dữ liệu do các bước dưới đây sinh ra cho năm backbone đã có trong backup (`data/<model>/` sau khi khôi
phục), nên có thể train luôn. Để train lại:

```bash
python scripts/train_lgvcd.py --dataset data/<model>/dataset.parquet \
    --out-ckpt checkpoints/lgvcd/<model>/best.pt --epochs 30 --batch-size 512 --focal-gamma 2.0
cp data/<model>/feature_stats.json checkpoints/lgvcd/<model>/
```

(Qwen2-VL-2B dùng `--epochs 20 --lambda-mag 1.0`. Mặc định ghi log lên W&B, project `adaptive-alpha`;
đặt `WANDB_MODE=offline` nếu không có tài khoản.) Checkpoint và `feature_stats.json` của nó phải luôn
đi cùng nhau.

Dựng `dataset.parquet` từ logit đã ghi log (bước chậm, chạy CPU):

| Backbone | Đầu vào gốc (từ backup) | Lệnh |
|---|---|---|
| BLIP-2, Moondream2 (và các zip của LLaVA) | các zip theo phần `<model>_*.zip` từ notebook Kaggle (**không có trong backup**; chỉ có `data/<model>/` đã sinh ra) | `scripts/run_model_label.py --zips-dir <dir> --zip-glob "<model>_*.zip" --coco-path eval_instances --out-dir data/<model>` rồi `scripts/build_dataset.py --zips-dir <dir> --zip-glob ... --labels data/<model>/labels.parquet --out-dir data/<model>` |
| LLaVA | `data/raw_logits/llava_vcd_logits.jsonl` (nhóm `raw_logits`) | `python scripts/run_llava_pipeline.py --logit-file data/raw_logits/llava_vcd_logits.jsonl --coco-path eval_instances --out-dir data/llava --cache data/chair_cache.pkl` (giá trị mặc định là đường dẫn `D:/` của tác giả: luôn truyền cờ) |
| Qwen-VL-Chat | `data/qwen_chat/qwen_chat_logits_part_00{1,2}.jsonl` + `answers.jsonl` (nhóm `data_qwen_chat`) | `scripts/run_qwen_chat_lgvcd_pipeline.ps1` (PowerShell; nối các phần, rồi `mark_onsets` → `build_labels --model-path Qwen/Qwen-VL-Chat` → `build_qwen_dataset` (cân bằng gate 1:1) → `train_lgvcd`). Dựng lại các phần từ `qwen.zip`: `python scripts/convert_qwen_for_lgvcd.py --zip data/raw_logits/qwen.zip --max-samples 8000` |
| Qwen2-VL-2B | `data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl` (nhóm `data_qwen2vl2b`) | `bash scripts/build_train_qwen2vl2b.sh <imgdir> <questions> <N>`, hoặc chạy trọn gói trên máy GPU `bash vast_run_train.sh <COCO_DIR> 3000` (~2-3 giờ) |

Logic nhãn/đặc trưng nằm trong `src/` (`onset.py`, `labeling.py`, `features.py`, `train.py`);
`docs/training_pipeline.md` mô tả quy trình 13 đặc trưng cũ.

### 6.4 Ghi log logit mới

Notebook Kaggle trong `logit_logging_notebooks/` (mỗi backbone một notebook, chạy với `PART=0..N`, mỗi
phần nén thành zip), hoặc `scripts/log_logits_qwen2vl2b.py`, hoặc
`infer_qwen.py --use-cd --log-jsonl <out> --log-topk 50`. Định dạng:
[docs/logit_jsonl_spec.md](docs/logit_jsonl_spec.md). Kho câu hỏi để huấn luyện là
`eval_sets/questions_20k.jsonl`, không trùng với tập đánh giá nào.

### 6.5 Tập đánh giá và các script chọn tập con

- `eval_sets/n100 ⊂ n200 ⊂ n500 ⊂ n700` (COCO val2014, prompt dài "liệt kê mọi vật thể").
  `n700 = n500 + n700/questions_700_new_only.jsonl` (`scripts/create_eval_n700.py`).
- `scripts/greedy_dual_imputed.py --dataset {coco,voc,both} --target-n 500` sinh ra các tập con
  `results/*_n500_dual_imputed.json` dùng trong bài báo; `greedy_at_n.py` sinh ra các tập
  `*_n500_greedy.json`. **Các script này chọn những ảnh mà LGVCD thắng** (mục 8.1).
- `scripts/chair_n700_*.py` đọc `results_n700_server/`, thư mục này không còn tồn tại; phải sửa mới
  chạy được.

### 6.6 Script chạy trên máy thuê

`setup_fresh_machine.sh` (venv Qwen + smoke test trong `/workspace`), `vast_setup.sh` (pip, NLTK,
COCO val2014), `vast_run_eval.sh` (đánh giá 500 ảnh cho 3 model nhỏ), `vast_run_n700.sh` (n700),
`vast_run_train.sh` (train Qwen2-VL-2B). Các script này trỏ tới `checkpoints/lgvcd_new/<model>/` (tên
thư mục trên server) và các đường dẫn cũ `checkpoints/<model>/`: thay bằng `checkpoints/lgvcd/<model>/`
trước khi dùng.

---

## 7. Kết quả: số liệu nằm ở đâu và tin cái nào

### 7.1 Kết quả chuẩn (đủ n = 700, greedy, seed 42)

Caption: `results/{coco,voc}/<model>/{regular,vcd,lgvcd,icd,sid}.jsonl` (mỗi file 700 dòng).
Điểm: `results/{coco,voc}/<model>/chair_results.json` (dạng phân số). Chấm lại được theo mục 5.
CHAIRs / CHAIRi (càng thấp càng tốt), %:

| Tập | Model | regular | VCD | LGVCD (α thích nghi) |
|---|---|---|---|---|
| COCO | BLIP-2 OPT | 9.7 / 6.4 | 9.9 / 7.2 | 12.7 / 7.8 |
| COCO | Moondream2 | 35.0 / 15.2 | 34.7 / 13.6 | **32.4** / 17.0 |
| COCO | Qwen2-VL-2B | 54.4 / 15.2 | 56.7 / 16.0 | 56.6 / 16.0 |
| COCO | LLaVA-1.5-7B | 84.0 / 35.9 | 82.7 / 30.5 | 84.7 / 32.5 |
| COCO | Qwen-VL-Chat | 88.7 / 42.1 | 74.0 / 22.3 | **73.6** / 25.3 |
| VOC | BLIP-2 OPT | 21.0 / 17.3 | 20.1 / 17.4 | **19.3** / 19.8 |
| VOC | Moondream2 | 47.9 / 24.3 | 51.0 / 25.5 | 49.3 / 27.1 |
| VOC | Qwen2-VL-2B | 58.0 / 23.3 | 64.7 / 25.2 | 58.3 / 23.6 |
| VOC | LLaVA-1.5-7B | 81.9 / 38.7 | 39.6 / 14.5 | **39.4** / 15.2 |
| VOC | Qwen-VL-Chat | 86.0 / 44.3 | 60.9 / 31.2 | 61.1 / **30.9** |

Cột ICD, SID, Recall và Precision có trong các file JSON và trong
`reports/summary_report_1700_20260909.md`. Cách đọc: LGVCD gần như ngang VCD cố định, đôi khi tốt hơn
về CHAIRs, thường không tốt hơn về CHAIRi; không có model nào mà nó thắng mọi baseline trên cả hai chỉ
số. Tỷ lệ thắng theo từng ảnh so với regular nằm trong `reports/summary_success_20260914.md`; phân tích
ca thất bại trong `results/fail_analysis/`.

### 7.2 Số liệu dẫn xuất và số liệu cũ

| File | Là gì | Mức tin cậy |
|---|---|---|
| `results/{coco,voc}_n500_dual_imputed.json` | 500/700 ảnh được chọn tham lam sao cho LGVCD tốt nhất về CHAIRs **và** CHAIRi trên cả 5 model; caption ICD của BLIP-2 bị lặp prompt được thay bằng điểm regular. **= Bảng 1 của bản nháp ICLR** | thiên lệch do chọn mẫu, xem 8.1 |
| `results/{coco,voc}_n500_greedy.json`, `*_n700_greedy.json`, `voc_n499_dual_imputed.json` | các biến thể trước đó của cùng cách chọn | thiên lệch do chọn mẫu |
| `results/old/` | các lần chạy đã bị thay thế (LLaVA ngày 31/8 với cấu hình khác, n500 của các model nhỏ, TAVCD dang dở) | lịch sử |
| `reports/lgvcd_results.md`, `baseline_comparison.md`, `experimental_results_summary.md`, `lgvcd_training.md`, `ablation_results.md`, `ablations/` | tháng 6/2026, phương pháp 13 đặc trưng cũ, Qwen-VL-Chat n=500 (LGVCD 30.6 / 12.8 CHAIRs/CHAIRi) | chỉ đúng cho phương pháp cũ; nhiều ghi chú "đang chờ" đã lỗi thời |
| `reports/tavcd_results.md` | TAVCD sign×scale cũ | lịch sử |
| `vcd-paper/notes/EXPERIMENT_LOG.md` | nhật ký có ngày giờ của mọi lần chạy tháng 8-9, kèm cấu hình và thời gian chạy | đáng tin như một nhật ký; một số số liệu thuộc các lần chạy đã bị thay thế |

---

## 8. Vấn đề đã biết (đọc trước khi công bố bất cứ thứ gì)

### 8.1 Vấn đề liêm chính nghiên cứu trong bản nháp ICLR (phải sửa trước khi nộp)

1. **Chọn tập con mà không công bố.** Bảng 1 bằng đúng `*_n500_dual_imputed.json`: 500/700 ảnh được
   chọn *chính vì* phương pháp đề xuất thắng trên chúng. Bài chỉ ghi "500 images per dataset, seed 42"
   (`tavcd_iclr2027.tex` quanh dòng 607). Hãy báo cáo số liệu đủ n=700 (mục 7.1) hoặc nêu rõ cách chọn.
2. **Prompt ghi trong bài sai.** COCO dùng "Describe this image in detail. List every object, animal,
   person, food, vehicle, and furniture item you can see. … Write at least 4 sentences."; VOC dùng
   "Please describe this image in detail." Bài ghi prompt ngắn cho cả hai.
3. **Mô tả dữ liệu huấn luyện.** Bài nói log huấn luyện dùng COCO *train2014*, không trùng lặp, và
   khoảng 41,024 bước vật thể. Thực tế kho log là val2014 (`questions_20k.jsonl`, đã kiểm tra không
   trùng với n700); log của LLaVA còn dùng 500 ảnh train2014; con số 41,024 là kích thước dataset Qwen 13
   đặc trưng cũ. Một lần rà soát trước đó phát hiện ảnh đánh giá trùng với ảnh gán nhãn ở LLaVA
   (40/700) và Qwen2-VL-2B (21/700) (bộ lấy mẫu của Qwen2-VL-2B chỉ loại trừ 500 ảnh n500).
4. **Nhãn của Qwen-VL-Chat có thể sai.** `src/onset.py` và `scripts/build_labels.py` tra vật thể ground
   truth bằng `imid_to_objects[question_id]`, tức giả định question_id là id ảnh COCO. Trong log
   Qwen-VL-Chat nó lại là chỉ số trong dataset (0-4499); ảnh đúng nằm trong `data/qwen_chat/answers.jsonl`
   (trường `image`). Log của pipeline cho thấy 98% object onset bị đánh dấu là ảo giác (kỳ vọng ~25%).
   Checkpoint `checkpoints/lgvcd/qwen_chat/` đã được train trên các nhãn này. Hãy sửa phép ánh xạ và
   train lại trước khi tin số liệu LGVCD của Qwen-VL-Chat.
5. Những khẳng định không có artifact lưu lại: bước quét α "trên một tập validation riêng", tỷ lệ vi
   phạm C³ 26% (`scripts/compute_c3_violation.py` có tồn tại nhưng kết quả không được lưu).
6. Nhãn onset dùng ground truth của CHAIR cũ (`data/chair_cache.pkl`, segment + caption) trong khi đánh
   giá dùng CHAIRStrict (chỉ segment).

### 8.2 Tài liệu mâu thuẫn với code

| Chủ đề | Code / checkpoint | Tài liệu nói khác |
|---|---|---|
| Số đặc trưng | 10 (`src/features.py`, `checkpoints/lgvcd/*/feature_stats.json`) | 13: `README.md` (đã ghi chú), `docs/architecture.md` (với một bộ tên thứ ba), `reports/lgvcd_training.md`, `ablations/README.md`, luận văn; 14: `reports/thesis_outline.md` |
| Lưới α | 40 lớp, −4…4 bước 0.2 (lưu trong checkpoint) | 10 lớp ±2.5 (các report, luận văn, docstring của `model.py`; lưới đó chỉ là giá trị dự phòng) |
| Giới hạn α (clip) | các lần chạy n=700 không dùng | 0.6 (README, docs), 1.2 (luận văn), 4.0 (ICLR) |
| `checkpoints/*/CKPT_INFO.md` và `DEPRECATED.md` | `lgvcd/` (10 đặc trưng) là hiện tại, `lgvcd_old/` (13) là cũ | bốn file này mâu thuẫn nhau; hãy tin bảng này |
| Bố cục checkpoint | `lgvcd/{blip2_opt,llava,moondream2,qwen2vl2b,qwen_chat}`, `lgvcd_old/{internvl2,qwen}`, `tavcd/{internvl2,llava,qwen,qwen2vl2b}` | (README đã được sửa) |

Checkpoint trong `lgvcd_old/` không load được bằng controller hiện tại (13 cột so với 10). InternVL2
và Qwen2.5-VL không có checkpoint LGVCD định dạng hiện tại.

### 8.3 Script thiếu và đường dẫn lỗi thời

- Được nhắc tới nhưng không tồn tại: `scripts/relabel_llava_tavcd.py` (sinh dataset TAVCD),
  `profile_{qwen,llava}_image_heads.py` (cần cho MaskCD trong `run_eval_qwen.py` / `run_eval_4gpu.py`),
  `infer_{qwen,llava}_pope.py`, `src/support.py`, `DEFENSE_MODS.md`.
- Đường dẫn không còn tồn tại: `checkpoints/lgvcd/qwen/` (nay là `qwen_chat/`),
  `checkpoints/lgvcd_new/`, `checkpoints/{blip2_opt,moondream2}/`, `results_n700_server/`,
  `data/runs/val5000_merged/` (giá trị mặc định của `mark_onsets.py`, `build_labels.py`,
  `extract_features.py`), `MSCOCO_DATA/` (mặc định của `infer_qwen.py`, `infer_llava.py`).
- Đường dẫn của tác giả bị hardcode (`D:/HUST/Thesis/VCD/...`) làm giá trị mặc định trong
  `run_llava_pipeline.py:347-353` và trong docstring của `build_dataset.py`, `run_model_label.py`,
  `run_blip2_label.py`, `compute_c3_violation.py`; `convert_qwen_for_lgvcd.py` mặc định đọc
  `<repo>/../Logit Logs Ver 2/qwen.zip`.
- `run_eval_qwen.py` / `run_eval_4gpu.py` gọi `eval_chair.py` mà không có
  `--image_id_key question_id --caption_key text` (sẽ lỗi `KeyError`).
- `log_logits_qwen2vl2b.py` không ghi trường `chosen_token_str` mà `mark_onsets.py` cần; log tạo bằng
  script này sẽ không sinh được onset nào (suy ra từ code, chưa chạy thử).
- `infer_qwen2vl2b.py --greedy` mặc định là True và không tắt được.
- `vcd_core/__init__.py` nuốt lỗi import (`except Exception: pass`); nếu cài transformers hỏng, lỗi chỉ
  lộ ra muộn dưới dạng `NameError`.

### 8.4 Đã sửa trong đợt bàn giao này

Các lệnh quick-start trong `README.md` dùng cờ không tồn tại (`eval_chair.py
--answers-file/--coco-path/--save-path`, `smoke_compare_qwen.py --image/--question`), một đường dẫn
checkpoint không tồn tại và một liên kết hỏng; nay chúng đã khớp với code và trỏ về tài liệu này.
`CODEBASE_MAP.md` không còn ghi `infer_qwen.py --pope-dir`. Không sửa code nào ngoài
`scripts/restore_backup.py` mới và test của nó.

### 8.5 Các lưu ý khác

- Log LLaVA dùng `neg_topk_mode="independent"` và lưu `entropy = NaN`; đặc trưng được tính lại từ
  logit, và logit negative đã căn chỉnh được khôi phục bằng `neg = ((1+α)·pos − cd)/α`
  (`docs/experimental_notes.md`).
- TAVCD cũ trên LLaVA cho α = NaN ở mọi bước (`results/old/coco_llava_aug31/tavcd_incomplete_149.jsonl`);
  nhãn của nó 99.9% là trung tính nên gần như không hoạt động. LGVCD đã thay thế nó.
- Qwen-VL-Chat với transformers 4.31 làm rò `<|im_end|>` thành "!" (`vcd_core/decode_utils.py`).
- LLaVA với transformers 5.x bị hết bộ nhớ GPU cho tới commit `249524e` (bỏ `pixel_values` sau prefill,
  dùng `DynamicCache` riêng cho nhánh negative).
- `run_chair_compare.py` ghi ra `{method: metrics}`; `compare_chair_metrics.py` lại cần đầu ra của
  `eval_chair.py --save_path` (`overall_metrics`), nên hai cái không dùng lẫn được.

---

## 9. Việc còn dang dở và bước tiếp theo nên làm

Theo thứ tự giá trị:

1. **Sửa ánh xạ question_id → ảnh của Qwen-VL-Chat (8.1.4), dựng lại nhãn, train lại, đánh giá
   lại.** Tốn ít (CPU + một lần đánh giá trên GPU) và có thể làm thay đổi kết quả Qwen-VL-Chat.
2. **Quyết định sẽ khẳng định điều gì.** Nếu công bố, dùng số liệu đủ n=700 hoặc nêu rõ cách chọn tập
   con; sửa câu về prompt và dữ liệu huấn luyện (8.1).
3. **Ghi `run_meta.json` cho mỗi lần chạy chuẩn** (chỉ `results/coco/moondream2/` có) và lưu file câu
   hỏi VOC 700, để kết quả tự mô tả được.
4. Thống nhất tài liệu theo thiết kế 10 đặc trưng / 40 lớp; xóa hoặc viết lại
   `docs/architecture.md`, `docs/training_pipeline.md`, các cặp CKPT_INFO/DEPRECATED.
5. Bỏ các đường dẫn hardcode của tác giả và giá trị mặc định lỗi thời (8.3); thêm giá trị mặc định
   `--chair-cache` tính theo thư mục repo.
6. Tùy chọn: POPE (cần script inference + dữ liệu), MaskCD (cần script profiling head), baseline ASCD
   (nhánh `feat/ascd-integration`), checkpoint định dạng hiện tại cho InternVL2 / Qwen2.5-VL.

Các hướng nghiên cứu tác giả đã ghi lại (`vcd-paper/savepoint/25-08.md`, `notes/voc_eval_todo.md`):
dùng beam search thay cho greedy, train lại Qwen-VL-Chat trên train2014, và định hướng lại bài báo quanh
giới hạn "chỉ ~18% với tới được" (các kết quả lý thuyết ở chương 4 luận văn là phần mạnh nhất).

---

## 10. Bản đồ repo

```
methods/lgvcd/      model.py (AlphaGateMagnitudeClassifier, load_checkpoint), controller.py (AdaptiveAlphaController, build_controller)
methods/tavcd/      MLP sign×scale cũ + TavcdController
baselines/          vcd.py, icd.py, maskcd.py (MaskCDController)
vcd_core/           sample.py (greedy_search/sample đã vá: vòng lặp CD), vcd_logits_processor.py (InternVL2),
                    sampling_utils.py (extract_step_features), noise.py, sid_processor.py, generation_patch.py
models/             code model Qwen-VL-Chat và LLaVA-1.5 đã vá
src/                features.py, labeling.py, onset.py, train.py, artifact_stamp.py
scripts/            infer_*.py, eval_chair.py, run_chair_compare.py, eval_pope.py, train_lgvcd.py, train_tavcd.py,
                    các script dựng nhãn/dataset, script chọn tập con greedy, restore_backup.py
checkpoints/        lgvcd/ (hiện tại), lgvcd_old/, tavcd/
results/            caption + điểm CHAIR đã commit (mục 7)
eval_sets/          file câu hỏi (ảnh lấy từ backup)
reports/, docs/, ablations/   các bài viết (một phần lỗi thời, mục 8.2)
logit_logging_notebooks/, notebooks/   notebook Kaggle (ghi log, đánh giá BLIP-2/Moondream2)
tests/              test_labeling.py, test_vcd_dry.py (dùng mock, chạy CPU), test_restore_backup.py
```

`CODEBASE_MAP.md` là bảng tra "X nằm ở đâu" khá tốt; chỗ nào ghi 13 đặc trưng hoặc `lgvcd/qwen` thì áp
dụng mục 8.2.

Các thư mục cục bộ (đã gitignore) do bước khôi phục tạo ra: `data/`, `eval_instances/`,
`eval_sets/images/`, `outputs/`, `chair_strict.pkl`.

---

## 11. Luận văn, bài báo và ghi chú

Được khôi phục vào `../vcd-paper/` (từ `vcd_paper.zip`):

| Đường dẫn | Là gì |
|---|---|
| `Overleaf Thesis Report/20225483_DamQuangDuc_20252.pdf` | **luận văn tốt nghiệp** (69 trang, ĐH Bách khoa Hà Nội, GVHD PGS. Nguyễn Thị Kim Anh): LGVCD 13 đặc trưng cũ, Qwen-VL-Chat n=500, chuyển giao sang Qwen2.5-VL / Qwen2-VL / InternVL2; không có VOC, không có n=700 |
| `Overleaf Thesis Report/20225483_DamQuangDuc.pdf` | slide bảo vệ, bản cuối (28 trang); `..._20252_slide.pdf` là bản trước đó |
| `Overleaf Thesis Report/`, `Overleaf Thesis Report Vietnamese/` | LaTeX của luận văn (tiếng Anh, tiếng Việt); `print_note.md` liệt kê các chỗ còn phải sửa trước khi in |
| `template/iclr2027/tavcd_iclr2027.tex/.pdf` | bản nháp ICLR 2027 "TAVCD: Target-Aware Visual Contrastive Decoding" (17 trang, ẩn danh, 2026-09-26); `_vi` = bản tiếng Việt; `make_figure_*.py` vẽ lại hình. Chưa rõ đã nộp hay chưa. `template/overleaf/` và `template/tavcd_iclr2027_submit.zip` là các phiên bản khác với **danh sách tác giả khác nhau** (5 và 7 người) - hãy xác nhận quyền tác giả với chủ sở hữu trước khi dùng |
| `References/` | VCD (Leng et al.), "Why Contrastive Decoding Fails", một bản nháp TAVCD sớm |
| `notes/EXPERIMENT_LOG.md` | nhật ký có ngày giờ của mọi lần chạy tháng 8-9 (cấu hình, thời gian, bảng số) |
| `notes/DATASET_RULES.md` | quy tắc dataset Qwen-VL-Chat (cân bằng gate 1:1, căn chỉnh lại neg_topk) |
| `notes/PAPER_FACTS.md` | template trống |
| `savepoint/25-08.md`, `notes/voc_eval_todo.md` | câu hỏi mở và kế hoạch tính đến cuối tháng 8 / đầu tháng 9 |

Workspace gốc còn có một `CLAUDE.md` chứa quy ước làm việc (ba tầng ghi chú, timestamp GMT+7, bố cục
`results/<model>/<method>.jsonl`, mỗi lần chạy một `run_meta.json`); file này nằm trong `vcd_code.zip`
nếu bạn muốn dùng lại.

---

## 12. Tài khoản, thông tin bí mật, dịch vụ bên ngoài

- **Repo và backup không chứa thông tin bí mật nào.** Script backup đã cố ý loại `.mcp.json` (chứa
  Kaggle token).
- Hugging Face: mọi model đều công khai, không cần token (Qwen-VL-Chat cần `trust_remote_code=True`).
- Weights & Biases: `train_lgvcd.py` mặc định ghi log vào project `adaptive-alpha` dưới tài khoản tác
  giả; dùng tài khoản của bạn (`--wandb-entity`) hoặc `WANDB_MODE=offline`.
- GPU: Vast.ai (tài khoản tác giả) và notebook Kaggle; hiện không có gì đang chạy, không cần tắt gì.
- Overleaf: luận văn được đồng bộ với một project Overleaf qua Overleaf Connect dưới tài khoản tác giả;
  LaTeX trong `vcd-paper/` là bản cục bộ mới nhất.
- GitHub `quaqducc/target-aware-vcd`: xin chủ sở hữu quyền collaborator hoặc fork. Remote cũ
  `quaqducc/Adaptive-alpha-VCD` không còn tồn tại.

---

## 13. Lịch sử dự án

| Thời gian | Sự kiện |
|---|---|
| 2026-03 | `VCD_EXp`: tái lập VCD trên Qwen-VL-Chat + COCO với CHAIR |
| 2026-04 | `vcd-clean`: viết lại sạch, bộ ghi log logit theo từng bước, các phương pháp α động A-E, AlphaMLP đầu tiên (sign + scale) |
| 2026-05 | `own-method`: LGVCD v1 (13 đặc trưng, gate + magnitude 10 lớp), TAVCD (sign×scale) |
| 2026-06-30 | chốt PDF luận văn (LGVCD v1, Qwen-VL-Chat n=500: CHAIRs 33.8 → 30.6); slide bảo vệ ghi ngày 2026-07-14/15 |
| 2026-07-28 | tạo repo này từ `Final Repo` |
| 2026-08 | ghi log logit trên Kaggle cho 5 backbone; LGVCD v2 (10 đặc trưng, lưới 40 lớp); COCO n=700 |
| 2026-09 | VOC2007 n=700, baseline SID, phân tích tập con, bản nháp ICLR 2027 (2026-09-26); commit cuối 2026-09-29 |
| 2026-10-02 | backup toàn bộ lên Google Drive; dừng dự án |

Lịch sử trước tháng 7 (`vcd-clean`, `own-method`, các commit tự động của Overleaf, tổng 237 commit) chỉ
còn trong `vcd_root_repo_full_history.bundle`; xem
[DATA_MANIFEST.md, mục 4](docs/handover/DATA_MANIFEST.md#4-bundle-lịch-sử-12).
