# Danh mục dữ liệu - mọi thứ KHÔNG nằm trong git

Repo git chứa code, các checkpoint đã train, các tập câu hỏi đánh giá và các file kết quả
JSON/JSONL cuối cùng. Mọi thứ nặng (annotation và ảnh COCO, log logit theo từng bước, dataset
nhãn/đặc trưng, nguồn luận văn/bài báo, lịch sử workspace cũ) nằm trong một bản backup trên Google
Drive tạo ngày **2026-10-02** từ máy của tác giả (`D:\HUST\Thesis\VCD`). File này liệt kê từng file
backup: bên trong có gì, khôi phục vào đâu, và phần nào của dự án cần đến nó.

> Khôi phục bằng `python scripts/restore_backup.py --backup-dir <thư mục tải về>` (xem
> [HANDOVER.md](../../HANDOVER.md#3-lấy-code-và-dữ-liệu)). Đường dẫn bên trong các file zip tính từ
> thư mục gốc của workspace cũ, nên `Final Repo/...` nghĩa là *thư mục gốc của repo này*.

## 1. Các file trong thư mục Drive `VCD`

Khi tải cả thư mục, Google Drive đóng gói lại thành `VCD-<timestamp>-1-001.zip ... -014.zip`, còn các
file quá lớn được tải riêng kèm hậu tố `-00N` (ví dụ `qwen-003.zip`). Script khôi phục hiểu cả tên gốc
lẫn các file đóng gói này.

| # | File gốc | Dung lượng | Là gì | Khôi phục vào | Cần cho |
|---|---|---:|---|---|---|
| 1 | `vcd_code.zip` | 1.2 MB | Bản chụp repo code (`Final Repo/`) kèm `README.md`, `CLAUDE.md`, `.claude/agents/` của workspace. Giống hệt git `main`, chỉ khác ký tự xuống dòng CRLF | không khôi phục (dùng git) | chỉ để tham khảo |
| 2 | `vcd_results.zip` | 18.5 MB | `reports/`, `results/` (giống git) **cộng thêm** `chair_strict.pkl`, `chair_voc_voc2007_test.pkl`, `outputs/fail_analysis/` | gốc repo: chỉ `chair_strict.pkl` và `outputs/` (nhóm `results_extra`) | **chấm CHAIR trên COCO** (`chair_strict.pkl`), phân tích ca thất bại cũ |
| 3 | `vcd_eval_sets.zip` | 262 MB (0.68 GB giải nén) | `eval_instances/` (4 file JSON captions + instances của COCO 2014) và `eval_sets/images/val2014/` (500 ảnh COCO val2014), cộng các file câu hỏi đã có trong git | gốc repo: chỉ `eval_instances/` và `eval_sets/images/` (nhóm `eval_sets`) | **mọi lần đánh giá CHAIR** |
| 4 | `vcd_data_small.zip` | 45 MB | dataset nhãn `data/{blip2_opt,llava,llava_test,moondream2}/` (`onsets.parquet`, `labels.parquet`, `dataset.parquet`, `feature_stats.json`, log build/train), `data/chair_cache.pkl`; thêm `data_extracted/data/qwen_chat/{answers,train_questions}.jsonl` (bản cũ) | gốc repo (nhóm `data_small`; bỏ qua `data_extracted/`) | train lại LGVCD cho BLIP-2, LLaVA, Moondream2 |
| 5 | `vcd_data_qwen2vl2b.zip` | 1.05 GB | `data/qwen2vl2b/` - `answers.jsonl`, parquet onsets/labels/dataset, `feature_stats.json`, `chair_cache.pkl`, `c3_violation.json`, và log logit gốc nén thành `qwen2vl2b_logits_part_001.zip` (1.0 GB) | gốc repo (nhóm `data_qwen2vl2b`; zip lồng bên trong cũng được giải nén, ~4.6 GB) | train lại LGVCD cho Qwen2-VL-2B |
| 6 | `vcd_data_qwen_chat.zip` | 2.15 GB (16 GB giải nén) | `data/qwen_chat/` - `answers.jsonl`, parquet onsets/labels/dataset, `feature_stats.json`, `c3_violation.json`, log logit gốc `qwen_chat_logits_part_001.jsonl` (11.9 GB) + `part_002.jsonl` (4.2 GB) | gốc repo (nhóm tùy chọn `data_qwen_chat`) | train lại LGVCD cho Qwen-VL-Chat |
| 7 | `data.zip` | 1.47 GB (11.9 GB giải nén) | `data/qwen_chat/` **bản cũ hơn** (`answers.jsonl` 2.4 MB, `train_questions.jsonl`, `qwen_chat_logits_part_001.jsonl`). Đã bị #6 thay thế | không khôi phục mặc định | chỉ để tra lịch sử |
| 8 | `qwen.zip` (tải về thành `qwen-003.zip`) | 9.2 GB (33 GB giải nén) | `qwen_vcd_logits.jsonl` - log logit VCD theo từng bước của Qwen-VL-Chat trên danh sách câu hỏi lớn | chép **nguyên dạng zip** vào `data/raw_logits/qwen.zip` (nhóm tùy chọn `raw_logits`) | dựng lại nhãn Qwen-VL-Chat: `scripts/convert_qwen_for_lgvcd.py --zip data/raw_logits/qwen.zip` |
| 9 | `result_vcd_final.zip` (tải về thành `result_vcd_final-004.zip`) | 8.6 GB (32.5 GB giải nén) | `result_vcd_final/` - 20 chunk LLaVA `llava_vcd_logits_chunk_{0..19}_questions.jsonl` (~0.7 GB mỗi file) và 11 chunk Qwen `qwen_vcd_logits_chunk_{0..10}_questions.jsonl` (~1.65 GB mỗi file) | `data/raw_logits/chunks/` (nhóm tùy chọn `raw_chunks`) | một lần ghi log dạng chunk cũ hơn; không script hiện tại nào đọc |
| 10 | `vcd_logit_logs_v2_llava.zip` (tải về thành `vcd_logit_logs_v2_llava-006.zip`) | 3.6 GB (14.2 GB giải nén) | `Logit Logs Ver 2/llava_vcd_logits.jsonl` - log logit VCD theo từng bước của LLaVA, bộ ghi log "phiên bản 2" | `data/raw_logits/llava_vcd_logits.jsonl` (nhóm tùy chọn `raw_logits`) | dựng lại nhãn LLaVA: `scripts/run_llava_pipeline.py --logit-file ...` |
| 11 | `vcd_paper.zip` | 63 MB | Luận văn (LaTeX tiếng Anh + tiếng Việt, **PDF luận văn đã biên dịch và slide bảo vệ**), bản nháp bài ICLR 2027 (EN + VI, hình và script vẽ hình), bài báo tham khảo, ghi chú nghiên cứu (`notes/`) | `../vcd-paper/` (nhóm `paper`) | viết bài / trích dẫn / bảo vệ |
| 12 | `vcd_root_repo_full_history.bundle` (tải về thành `...-007.bundle`) | 5.8 GB | Toàn bộ lịch sử git (237 commit, 2026-04-28 đến 2026-06-10) của repo workspace cũ: `vcd-clean/`, `own-method/`, `Final Repo/` (giai đoạn đầu), nguồn Overleaf, các zip kết quả lớn | ngoài repo (xem mục 4) | chỉ để tra cứu lịch sử |
| 13 | `MANIFEST.txt`, `backup.log` | <1 KB | Script backup đã đóng gói và loại trừ những gì | - | - |

Cố ý **không** có trong backup (theo `MANIFEST.txt`): các thư mục `.git`, `.mcp.json` (chứa Kaggle
token), cache, file build LaTeX, và hai file trùng (`data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl`
- bản đã giải nén của file `.zip` ở #5 - và `data/qwen_chat/qwen_chat_logits_combined.jsonl`).

Không được backup ở đâu cả: trọng số model (tải từ Hugging Face, xem HANDOVER) và bộ ảnh COCO / VOC
đầy đủ (chỉ có tập 500 ảnh đánh giá ở #3).

## 2. Checksum

Kiểm tra file tải về bằng `sha256sum <file>` (Linux/macOS) hoặc
`Get-FileHash -Algorithm SHA256 <file>` (Windows). Script khôi phục tự kiểm tra các archive bên trong
khi chạy với `--verify`.

File gốc (ổn định, không phụ thuộc cách Drive đóng gói khi tải):

```
6bf72763e9b940ab7057788a8fb2e7e3f0f354d9c2dee653e6ed75085dd398c1  data.zip
1209c38361707d50d60ba54c8395935814fe8cbd89ce4fa351ff0404bd42ed25  vcd_data_qwen_chat.zip
07f7eb96f734bcbc822d482a5c91b5a9f2d8384faee6e58d7d0c7ff153089825  vcd_data_qwen2vl2b.zip
c2b72655813ff594fabf39bf36bd063a8971380795f97c607ea2c4ec5d12bd78  vcd_data_small.zip
476abbc3343c3752f80924e3b3f07fd44f338e4eb925f4760f9154b8530679a9  vcd_code.zip
4393edf0dc002a91340ec1b9eb1ec8754a89a6ed7591ba96b44caed67bd622a6  vcd_results.zip
71077b240dfb5724d4daf3d9ca6dd1fc29b5224e9dbfa8f8c81e2de1a987189f  vcd_paper.zip
38f557ef5755b8dbb57a376a42ccd342c47e87bd301c50560d4c6a2525002a30  vcd_eval_sets.zip
488c5eeab40dd138a31d713b0dc627143735fbc569e839a48101886e02acfc21  MANIFEST.txt
7e4e259f3543f6a8a7675f3eff5541bf3c5a269794236d14c025fd244005e9f9  qwen.zip                       (qwen-003.zip)
083fb279c715fca63bbb60c2ee08a58afa0b942152dc0ea1795807e1c1ad0ce3  result_vcd_final.zip           (result_vcd_final-004.zip)
85147d10744233df808491ae7de8047c466e08cff6003455402342100714a067  vcd_logit_logs_v2_llava.zip    (vcd_logit_logs_v2_llava-006.zip)
436c5101b1716eb319936e82d680cd0b18c8b59f0b6d4eb586d3f2ec95db1532  vcd_root_repo_full_history.bundle
```

## 3. Định dạng log logit theo từng bước (#5, #6, #7, #8, #9, #10)

Mỗi dòng một object JSON. Đặc tả đầy đủ các trường: [docs/logit_jsonl_spec.md](../logit_jsonl_spec.md);
ví dụ 1 mẫu nằm trong `eval_sets/sample_logit_steps.jsonl`.

Mỗi **bản ghi bước** có: `step`, `chosen_token_id`, `chosen_token_str`, `chosen_token_logits` /
`chosen_token_probs` / `entropy` cho 5 giai đoạn của pipeline (`pos`, `neg`, `contrastive_pre_apc`,
`cd_after_apc_pre_warp` (hoặc `vcd_pre_warp`), `vcd`), `cd_alpha` (0.5), `cd_beta` (0.1),
`neg_topk_mode` (`align_pos`), `*_top5_logits`, và phân phối top-**50** `pos_topk`, `neg_topk`,
`contrastive_pre_apc_topk`, `cd_after_apc_pre_warp_topk`, `vcd_topk` (mỗi cái là
`{token_ids, logits, probs, token_strs}`; `neg_topk` được căn theo thứ tự token của `pos`),
`gt_step_probs`.

Cách tách các mẫu khác nhau giữa các file:

| File | Ranh giới mẫu |
|---|---|
| `qwen_vcd_logits.jsonl` (#8), `llava_vcd_logits.jsonl` (#10) | một dòng header `{"question_id": N}` trước mỗi mẫu |
| `qwen_chat_logits_part_*.jsonl` (#6, #7) | một dòng header `{"sample_start": true, "question_id": N}` |
| `*_chunk_K_questions.jsonl` (#9) | **không có header**: mẫu mới bắt đầu ở mỗi `step == 0`, theo thứ tự danh sách câu hỏi của chunk đó |

`question_id` là chỉ số trong danh sách câu hỏi dùng khi ghi log, **không phải** id ảnh COCO. Với
`qwen_chat`, ảnh đúng nằm trong `data/qwen_chat/answers.jsonl` (trường `image`) - xem vấn đề đã biết ở
mục 8 của HANDOVER.

Các file này nặng hàng chục GB. Đọc từng dòng (đừng bao giờ `json.load` cả file), và đọc thẳng từ zip
nếu thiếu ổ đĩa:

```python
import io, json, zipfile
with zipfile.ZipFile("qwen.zip") as z, z.open("qwen_vcd_logits.jsonl") as f:
    for line in io.TextIOWrapper(f, encoding="utf-8"):
        rec = json.loads(line)
```

## 4. Bundle lịch sử (#12)

Một git bundle của repo workspace cấp cao nhất cũ `VCD/.git` (repo mà Overleaf Connect tự commit mỗi
giờ). Đây **không** phải repo code: repo code là repo GitHub này. Chỉ khôi phục nếu cần xem một thí
nghiệm cũ:

```bash
git clone vcd_root_repo_full_history.bundle vcd-history   # ~5.4 GB pack + ~3.5 GB checkout
# hoặc xem mà không checkout:
git clone --bare vcd_root_repo_full_history.bundle vcd-history.git
git -C vcd-history.git ls-tree -r -l --name-only main | less
```

Nội dung của `main` (đỉnh `8324a12`, 2026-06-10):

| Đường dẫn | Dung lượng | Là gì |
|---|---:|---|
| `qwen-logit/own-method_val4500_seed43_full_20260522_133028.zip` | 1.6 GB | một lần chạy own-method sớm trên Qwen (val 4500, seed 43) |
| `vcd-clean/` | 918 MB | bản viết lại VCD đầu tiên trên Qwen-VL-Chat: `vcd/` (bản vá sampling, bộ ghi log logit, các phương pháp `dynamic_alpha/` A-E), `eval/`, `analysis/`, `mlp_alpha/` (thiết kế AlphaMLP đầu tiên), `overleaf/` (bản nháp bài kiểu NeurIPS), `_archive/` |
| `llava-logit-int4/` | 907 MB | kết quả LLaVA INT4 trên server (`server2_full_results.zip`, `server1_merge_inputs_plus_manifest.zip`) |
| `Chair_eval_set/`, `Chair_eval_set.zip`, `Chair_eval_results.zip` | 234 MB | tập đánh giá CHAIR 500 ảnh và kết quả giai đoạn đầu |
| `own-method/` | 7.5 MB | bản cài đặt thế hệ thứ hai (về sau thành `Final Repo`) |
| `Final Repo/` | 4.6 MB | trạng thái ban đầu của repo này |
| `Overleaf Thesis Report/` | 0.8 MB | LaTeX luận văn tính đến tháng 6 (bản cuối nằm trong #11) |
| `2311.16922v1.pdf` | 3.3 MB | bài báo VCD gốc (Leng et al., 2023) |

Nhánh `main` cục bộ khi đó đi trước remote GitHub cũ 202 commit và remote đó không còn tồn tại, nên
bundle này là bản sao duy nhất của phần lịch sử đó.
