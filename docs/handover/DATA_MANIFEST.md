# Data manifest - everything that is NOT in git

The git repo holds code, trained checkpoints, eval question sets and the final result
JSON/JSONL files. Everything heavy (COCO annotations and images, per-step logit logs,
label/feature datasets, the thesis/paper sources, the old workspace history) lives in a
Google Drive backup made on **2026-10-02** from the author's machine
(`D:\HUST\Thesis\VCD`). This file lists every backup file, what is inside it, where it
goes, and which part of the project needs it.

> Restore with `python scripts/restore_backup.py --backup-dir <download dir>` (see
> [HANDOVER.md](../../HANDOVER.md#3-get-the-data)). Paths inside the zips are relative to
> the old workspace root, so `Final Repo/...` means *this repo's root*.

## 1. Files in the Drive folder `VCD`

When you download the whole folder, Google Drive re-packs it into
`VCD-<timestamp>-1-001.zip ... -014.zip`, and files that are too large are downloaded
on their own with a `-00N` suffix (for example `qwen-003.zip`). The restore script
understands both the original names and these wrappers.

| # | Original file | Size | What it is | Restore to | Needed for |
|---|---|---:|---|---|---|
| 1 | `vcd_code.zip` | 1.2 MB | Snapshot of the code repo (`Final Repo/`) plus workspace `README.md`, `CLAUDE.md`, `.claude/agents/`. Identical to git `main` except CRLF line endings | not restored (use git) | reference only |
| 2 | `vcd_results.zip` | 18.5 MB | `reports/`, `results/` (same as git) **plus** `chair_strict.pkl`, `chair_voc_voc2007_test.pkl`, `outputs/fail_analysis/` | repo root: only `chair_strict.pkl` and `outputs/` (category `results_extra`) | **COCO CHAIR scoring** (`chair_strict.pkl`), old failure analysis |
| 3 | `vcd_eval_sets.zip` | 262 MB (0.68 GB raw) | `eval_instances/` (COCO 2014 captions + instances JSON, 4 files) and `eval_sets/images/val2014/` (500 COCO val2014 images), plus the question files already in git | repo root: only `eval_instances/` and `eval_sets/images/` (category `eval_sets`) | **every CHAIR evaluation** |
| 4 | `vcd_data_small.zip` | 45 MB | `data/{blip2_opt,llava,llava_test,moondream2}/` label datasets (`onsets.parquet`, `labels.parquet`, `dataset.parquet`, `feature_stats.json`, build/train logs), `data/chair_cache.pkl`; also `data_extracted/data/qwen_chat/{answers,train_questions}.jsonl` (older copies) | repo root (category `data_small`; `data_extracted/` is skipped) | retraining LGVCD for BLIP-2, LLaVA, Moondream2 |
| 5 | `vcd_data_qwen2vl2b.zip` | 1.05 GB | `data/qwen2vl2b/` - `answers.jsonl`, onsets/labels/dataset parquet, `feature_stats.json`, `chair_cache.pkl`, `c3_violation.json`, and the raw logit log zipped as `qwen2vl2b_logits_part_001.zip` (1.0 GB) | repo root (category `data_qwen2vl2b`; the nested logit zip is also unpacked, ~4.6 GB) | retraining LGVCD for Qwen2-VL-2B |
| 6 | `vcd_data_qwen_chat.zip` | 2.15 GB (16 GB raw) | `data/qwen_chat/` - `answers.jsonl`, onsets/labels/dataset parquet, `feature_stats.json`, `c3_violation.json`, raw logit logs `qwen_chat_logits_part_001.jsonl` (11.9 GB) + `part_002.jsonl` (4.2 GB) | repo root (opt-in category `data_qwen_chat`) | retraining LGVCD for Qwen-VL-Chat |
| 7 | `data.zip` | 1.47 GB (11.9 GB raw) | **Older** `data/qwen_chat/` (`answers.jsonl` 2.4 MB, `train_questions.jsonl`, `qwen_chat_logits_part_001.jsonl`). Superseded by #6 | not restored by default | history only |
| 8 | `qwen.zip` (downloads as `qwen-003.zip`) | 9.2 GB (33 GB raw) | `qwen_vcd_logits.jsonl` - Qwen-VL-Chat per-step VCD logit log over the large question list | copied **zipped** to `data/raw_logits/qwen.zip` (opt-in `raw_logits`) | rebuilding Qwen-VL-Chat labels: `scripts/convert_qwen_for_lgvcd.py --zip data/raw_logits/qwen.zip` |
| 9 | `result_vcd_final.zip` (downloads as `result_vcd_final-004.zip`) | 8.6 GB (32.5 GB raw) | `result_vcd_final/` - 20 LLaVA chunks `llava_vcd_logits_chunk_{0..19}_questions.jsonl` (~0.7 GB each) and 11 Qwen chunks `qwen_vcd_logits_chunk_{0..10}_questions.jsonl` (~1.65 GB each) | `data/raw_logits/chunks/` (opt-in `raw_chunks`) | older chunked logging run; no current script reads it |
| 10 | `vcd_logit_logs_v2_llava.zip` (downloads as `vcd_logit_logs_v2_llava-006.zip`) | 3.6 GB (14.2 GB raw) | `Logit Logs Ver 2/llava_vcd_logits.jsonl` - LLaVA per-step VCD logit log, "version 2" logger | `data/raw_logits/llava_vcd_logits.jsonl` (opt-in `raw_logits`) | rebuilding LLaVA labels: `scripts/run_llava_pipeline.py --logit-file ...` |
| 11 | `vcd_paper.zip` | 63 MB | Thesis (English + Vietnamese LaTeX, **compiled thesis PDF and defense slides**), ICLR 2027 paper draft (EN + VI, figures and figure scripts), reference papers, research notes (`notes/`) | `../vcd-paper/` (category `paper`) | writing / citing / defending |
| 12 | `vcd_root_repo_full_history.bundle` (downloads as `...-007.bundle`) | 5.8 GB | Full git history (237 commits, 2026-04-28 to 2026-06-10) of the old workspace repo: `vcd-clean/`, `own-method/`, `Final Repo/` (early), Overleaf sources, big result zips | outside the repo (see section 4) | archaeology only |
| 13 | `MANIFEST.txt`, `backup.log` | <1 KB | What the backup script packed and excluded | - | - |

Deliberately **not** in the backup (from `MANIFEST.txt`): `.git` folders, `.mcp.json`
(contained a Kaggle token), caches, LaTeX build files, and two duplicates
(`data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl` - it is the unzipped twin of the
`.zip` in #5 - and `data/qwen_chat/qwen_chat_logits_combined.jsonl`).

Not backed up anywhere: model weights (download from Hugging Face, see HANDOVER) and
the full COCO / VOC image sets (only the 500-image eval subset is in #3).

## 2. Checksums

Verify a download with `sha256sum <file>` (Linux/macOS) or
`Get-FileHash -Algorithm SHA256 <file>` (Windows). The restore script verifies the
inner archives automatically with `--verify`.

Original files (stable, independent of how Drive packs the download):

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

## 3. Format of the per-step logit logs (#5, #6, #7, #8, #9, #10)

One JSON object per line. Full field spec: [docs/logit_jsonl_spec.md](../logit_jsonl_spec.md);
a 1-sample example is in `eval_sets/sample_logit_steps.jsonl`.

Every **step record** has: `step`, `chosen_token_id`, `chosen_token_str`,
`chosen_token_logits` / `chosen_token_probs` / `entropy` for the 5 pipeline stages
(`pos`, `neg`, `contrastive_pre_apc`, `cd_after_apc_pre_warp` (or `vcd_pre_warp`),
`vcd`), `cd_alpha` (0.5), `cd_beta` (0.1), `neg_topk_mode` (`align_pos`),
`*_top5_logits`, and top-**50** distributions `pos_topk`, `neg_topk`,
`contrastive_pre_apc_topk`, `cd_after_apc_pre_warp_topk`, `vcd_topk`
(each `{token_ids, logits, probs, token_strs}`; `neg_topk` is aligned to the `pos`
token order), `gt_step_probs`.

How samples are separated differs between files:

| File | Sample boundary |
|---|---|
| `qwen_vcd_logits.jsonl` (#8), `llava_vcd_logits.jsonl` (#10) | a header line `{"question_id": N}` before each sample |
| `qwen_chat_logits_part_*.jsonl` (#6, #7) | a header line `{"sample_start": true, "question_id": N}` |
| `*_chunk_K_questions.jsonl` (#9) | **no header**: a new sample starts at every `step == 0`, in the order of that chunk's question list |

`question_id` is the index into the question list used for logging, **not** the COCO
image id. For `qwen_chat` the correct image is in `data/qwen_chat/answers.jsonl`
(`image` field) - see the known issue in HANDOVER section 8.

These files are tens of GB. Stream them line by line (never `json.load` the whole
file) and read straight from the zip if disk is tight:

```python
import io, json, zipfile
with zipfile.ZipFile("qwen.zip") as z, z.open("qwen_vcd_logits.jsonl") as f:
    for line in io.TextIOWrapper(f, encoding="utf-8"):
        rec = json.loads(line)
```

## 4. The history bundle (#12)

A git bundle of the old top-level workspace repo `VCD/.git` (the one Overleaf Connect
auto-committed to every hour). It is **not** the code repo: the code repo is this
GitHub repository. Restore it only if you need an old experiment:

```bash
git clone vcd_root_repo_full_history.bundle vcd-history   # ~5.4 GB pack + ~3.5 GB checkout
# or, to browse without a checkout:
git clone --bare vcd_root_repo_full_history.bundle vcd-history.git
git -C vcd-history.git ls-tree -r -l --name-only main | less
```

Contents of `main` (tip `8324a12`, 2026-06-10):

| Path | Size | What |
|---|---:|---|
| `qwen-logit/own-method_val4500_seed43_full_20260522_133028.zip` | 1.6 GB | early Qwen own-method run (val 4500, seed 43) |
| `vcd-clean/` | 918 MB | first VCD re-implementation on Qwen-VL-Chat: `vcd/` (sampling patch, logit logger, `dynamic_alpha/` methods A-E), `eval/`, `analysis/`, `mlp_alpha/` (first AlphaMLP design), `overleaf/` (NeurIPS-style paper draft), `_archive/` |
| `llava-logit-int4/` | 907 MB | LLaVA INT4 server results (`server2_full_results.zip`, `server1_merge_inputs_plus_manifest.zip`) |
| `Chair_eval_set/`, `Chair_eval_set.zip`, `Chair_eval_results.zip` | 234 MB | early 500-image CHAIR eval set and results |
| `own-method/` | 7.5 MB | second-generation implementation (became `Final Repo`) |
| `Final Repo/` | 4.6 MB | early state of this repo |
| `Overleaf Thesis Report/` | 0.8 MB | thesis LaTeX as of June (the final version is in #11) |
| `2311.16922v1.pdf` | 3.3 MB | original VCD paper (Leng et al., 2023) |

The local branch `main` was 202 commits ahead of the old GitHub remote and that remote
no longer exists, so this bundle is the only copy of that history.
