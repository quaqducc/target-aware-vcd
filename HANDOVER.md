# Handover: Adaptive Visual Contrastive Decoding (LGVCD / TAVCD)

Written 2026-11-28 for whoever takes over this project. The original author has stopped
working on it and **will not be available to answer questions**, so this document tries
to contain everything: what the project is, where every file lives, how to get a working
setup, which commands actually work, which numbers are trustworthy, and what is broken.

Read sections 0-3 first (30 minutes). Everything else is reference.

| | |
|---|---|
| Code | this repo, `git@github.com:quaqducc/target-aware-vcd.git` (branch `main`) |
| Data, paper, thesis | Google Drive folder `VCD` (ask the owner, Dam Quang Duc, for access), inventory in [docs/handover/DATA_MANIFEST.md](docs/handover/DATA_MANIFEST.md) |
| Restore data into the repo | `python scripts/restore_backup.py --backup-dir <download dir> --verify` |
| Verified on 2026-11-28 | restore with checksums, CHAIR recomputation of committed results (COCO + VOC), unit tests (section 5) |

---

## Contents

0. [Summary in 10 lines](#0-summary-in-10-lines)
1. [The research in one page](#1-the-research-in-one-page)
2. [Naming trap: LGVCD vs TAVCD](#2-naming-trap-lgvcd-vs-tavcd)
3. [Get the code and the data](#3-get-the-data)
4. [Environment](#4-environment)
5. [Verify your setup (CPU only, ~15 min)](#5-verify-your-setup-cpu-only-15-min)
6. [How to run things](#6-how-to-run-things)
7. [Results: where the numbers live and which to trust](#7-results-where-the-numbers-live-and-which-to-trust)
8. [Known problems (read before publishing anything)](#8-known-problems-read-before-publishing-anything)
9. [Unfinished work and suggested next steps](#9-unfinished-work-and-suggested-next-steps)
10. [Repo map](#10-repo-map)
11. [Thesis, paper and notes](#11-thesis-paper-and-notes)
12. [Accounts, credentials, external services](#12-accounts-credentials-external-services)
13. [Project history](#13-project-history)

---

## 0. Summary in 10 lines

1. **Problem:** vision-language models (VLMs) hallucinate objects in image captions.
   Visual Contrastive Decoding (VCD, Leng et al. 2023) reduces this by contrasting the
   model's logits on the real image with its logits on a noised image, using one fixed
   strength α for every token.
2. **Idea:** predict α per decoding step with a tiny MLP (~10K parameters) from cheap
   features of the two logit distributions, so the contrast is applied only where it helps.
3. **Main method (code name `lgvcd`):** gate head (intervene or not) × magnitude head
   (40 classes, α ∈ [-4, 4] step 0.2). 10 input features. One checkpoint per backbone.
4. **Backbones with results:** Qwen-VL-Chat, LLaVA-1.5-7B, Qwen2-VL-2B, BLIP-2 OPT-2.7B,
   Moondream2. Baselines: regular decoding, VCD, ICD, SID (MaskCD partly).
5. **Evaluation:** CHAIR (object hallucination) on 700 COCO val2014 images and 700
   VOC2007 test images. All raw captions and scores are committed in `results/`.
6. **Honest result:** on the full 700-image sets the method is **not** consistently better
   than fixed-α VCD (section 7). The ICLR draft's main table uses a 500-image subset
   selected so the method wins, and does not say so (section 8.1).
7. **Deliverables that exist:** graduation thesis (mid-2026, older 13-feature
   version), defense slides, ICLR 2027 draft "TAVCD" (EN + VI), this code, trained
   checkpoints, ~110 GB of logged logits and datasets on Drive.
8. **Status:** stopped. Last code commit 2026-09-29, backup 2026-10-02.
9. Code on GitHub is **identical** to the code in the backup (checked file by file).
10. Large data is **not** in git; `scripts/restore_backup.py` puts it in the right places.

---

## 1. The research in one page

**VCD decoding rule** (per step t, implemented in `vcd_core/sample.py`):

```
logit_cd = (1 + α) · logit(x | image) − α · logit(x | noised image)
APC mask: tokens with logit_pos < log(β) + max(logit_pos) are set to −inf      (β = 0.1)
noised image: forward diffusion at step 500 (vcd_core/noise.py)
```

Fixed VCD uses α = 0.5 for every token. The project's analysis (thesis chapter 4,
`reports/`) found:

- ~94% of decoding steps are not object tokens, so they do not need contrast at all
  → a **gate**.
- For many object steps the α that would fix a hallucination is **negative** → the
  magnitude must allow both signs.
- For ~82% of hallucinations the correct token is not even in the top-50, so no α in the
  VCD family can fix them (a structural ceiling, "~18% reachable").

**LGVCD / adaptive α** (`methods/lgvcd/`): at every step compute 10 features from the
positive and negative distributions, z-score them with `feature_stats.json`, run the MLP:

```
features (10): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max, top1_logit_gap,
               momentum_delta_H, momentum_KL, rel_position        (src/features.py)
trunk:  Linear(10→128) → ReLU → Dropout → Linear(128→64) → ReLU → Dropout
gate:   Linear(64→1) → sigmoid
mag:    Linear(64→40) → softmax over α grid {−4.0 … 4.0 step 0.2, no 0}
α_t  =  sigmoid(gate) · E[α | mag]          (optional --mlp-alpha-clip, --mlp-gate-threshold)
```

**Training labels** (`src/labeling.py`, `scripts/build_labels.py`): from logged VCD runs on
COCO images that are disjoint from the eval sets, find object-onset steps
(`src/onset.py`), and for each the grid α that promotes a ground-truth token to rank 1.
Steps where no α works are masked out of the magnitude loss. Gate loss is focal loss.

---

## 2. Naming trap: LGVCD vs TAVCD

The same names mean different things in different places. Use this table whenever you
read a file:

| Where | "LGVCD" means | "TAVCD" means |
|---|---|---|
| **Code now** (`checkpoints/lgvcd/`, `methods/lgvcd/`, `--cd-method lgvcd`, `results/*/lgvcd.jsonl`) | current main method: **10 features, 40-class α grid** | an older, separate method: sign×scale MLP, 107-dim input (`methods/tavcd/`, `checkpoints/tavcd/`) |
| `checkpoints/lgvcd_old/`, thesis PDF, `reports/lgvcd_*.md`, `ablations/` | first version: **13 features, 10-class grid ±2.5**, Qwen-VL-Chat only | same old sign×scale method |
| ICLR 2027 draft (`vcd-paper/template/iclr2027/`) and the GitHub repo name | - | **the current main method** (= code `lgvcd`) |

Rule of thumb: **the code is the ground truth.** Many docs say "13 features" or
"14 features"; the shipped checkpoints use the 10 features listed above (their
`feature_stats.json` lists them).

---

## 3. Get the data

### 3.1 Clone

```bash
git clone git@github.com:quaqducc/target-aware-vcd.git
cd target-aware-vcd
```

There is one unmerged branch, `origin/feat/ascd-integration` (5 commits, 2026-09-04): it
adds an ASCD baseline for LLaVA (`baselines/ascd.py`, a hallucination-head score map,
changes to `infer_llava.py` and `vcd_core/sample.py`). No results for it exist. Ignore it
unless you want that baseline.

### 3.2 Download the Drive backup

Download the whole Drive folder `VCD` into one directory (for example
`~/vcd-backup`). Drive will hand you files named `VCD-<timestamp>-1-001.zip ...` plus a
few large files with `-00N` suffixes; keep them as they are. Total download: ~32 GB.
What each file is: [DATA_MANIFEST.md](docs/handover/DATA_MANIFEST.md).

You do not need everything:

| You want to | Download at least |
|---|---|
| Read results, re-score CHAIR, write about the project | `vcd_eval_sets.zip`, `vcd_results.zip`, `vcd_paper.zip` (~350 MB) |
| Run inference / evaluate new methods | the above (+ model weights from Hugging Face) |
| Retrain LGVCD for BLIP-2 / LLaVA / Moondream2 / Qwen2-VL-2B | + `vcd_data_small.zip`, `vcd_data_qwen2vl2b.zip` |
| Retrain LGVCD for Qwen-VL-Chat | + `vcd_data_qwen_chat.zip` (16 GB unpacked) |
| Build new training labels from raw logs | + `qwen.zip`, `vcd_logit_logs_v2_llava.zip` |
| Dig into the pre-July history | + `vcd_root_repo_full_history.bundle` |

### 3.3 Restore into the repo

```bash
python scripts/restore_backup.py --backup-dir ~/vcd-backup --dry-run    # see what goes where
python scripts/restore_backup.py --backup-dir ~/vcd-backup --verify     # default set, ~7 GB on disk
python scripts/restore_backup.py --backup-dir ~/vcd-backup --only data_qwen_chat raw_logits
```

Default categories: `eval_sets` (COCO annotations + 500 eval images), `results_extra`
(`chair_strict.pkl`, old `outputs/fail_analysis/`), `data_small`, `data_qwen2vl2b`,
`paper` (goes to `../vcd-paper/`, outside the repo). Opt-in: `data_qwen_chat` (16 GB),
`raw_logits` (`data/raw_logits/qwen.zip` kept zipped + the 14 GB LLaVA log),
`raw_chunks` (32 GB, an older chunked logging run no current script reads). `--all`
restores everything (~110 GB free space needed).

The script never touches files git tracks, so `git status` stays clean (everything it
writes is gitignored). It is stdlib-only and tested (`tests/test_restore_backup.py`).

### 3.4 What is not in the backup

- **Model weights:** download from Hugging Face (ids in section 4.3).
- **COCO images beyond the 500 eval images:** the 200 extra images of the n=700 set and
  all training images. `bash download_coco.sh <dir>` fetches val2014 (6.3 GB);
  `vast_setup.sh` does the same.
- **VOC2007 JPEG images:** `python scripts/download_voc2007_annotations.py` gets only
  annotations. Download `VOCtest_06-Nov-2007.tar` yourself for images. Note the VOC
  question file names images `000001.JPEG` but the real files are `000001.jpg`; rename
  or symlink on case-sensitive file systems.

---

## 4. Environment

### 4.1 Python and venvs

Python 3.10+ (code uses `X | None`); the author used 3.11 locally and 3.12 on Vast.ai.
**Backbones need incompatible `transformers` versions, so use one venv per family:**

| venv | Backbones | Install |
|---|---|---|
| `venv-qwen` | Qwen-VL-Chat | `pip install -r requirements.txt` (transformers 4.31.0) + `scikit-learn pycocotools` |
| `venv-llava` | LLaVA-1.5-7B | `pip install -r requirements-llava.txt` (transformers ≥4.36; code patched for 4.45+ and 5.x) |
| `venv-small` | Qwen2-VL-2B, BLIP-2, Moondream2 | `pip install torch "transformers==4.44.2" accelerate einops pandas pyarrow nltk matplotlib qwen-vl-utils` (Moondream2 needs exactly 4.44.2, rev `2024-08-26`) |
| `venv-cpu` | CHAIR scoring, labeling, training the MLP, tests | `pip install torch numpy pandas pyarrow nltk tqdm pytest wandb` (any recent versions) |

Every venv that scores CHAIR needs NLTK data once:

```bash
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','wordnet','omw-1.4']]"
```

Packages used but missing from the requirements files: `scikit-learn`, `pycocotools`,
`qwen-vl-utils`, `transformers_stream_generator` (Qwen notebook), `timm` and
`sentencepiece` (InternVL2), `bitsandbytes` (LLaVA 4-bit default).

**Windows:** set `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`) or scripts crash
printing `↓`/`Δ`.

### 4.2 Hardware

- MLP training, labeling, CHAIR: CPU is fine.
- Qwen-VL-Chat 7B fp16: one GPU with ≥24 GB (`infer_qwen.py` calls `.cuda()` on the
  whole model).
- LLaVA-1.5-7B: 4-bit by default (`--load-in-4bit`), fits a 24 GB RTX 3090/A5000.
- BLIP-2 ~6 GB, Moondream2 ~4 GB, Qwen2-VL-2B small.
- Measured: LLaVA n=700 on an RTX A5000 took ~49 min for regular decoding and 2-2.5 h
  per contrastive method (two forward passes per token).
- The author rented Vast.ai machines (`vast_*.sh`, `/workspace` and `/root/vcd` paths)
  and used Kaggle T4 notebooks for logit logging.

### 4.3 Models

| Code name | Hugging Face id | Notes |
|---|---|---|
| `qwen_chat` | `Qwen/Qwen-VL-Chat` | `trust_remote_code`; patched copies of its model files are in `models/qwen_vl/` |
| `llava` | `llava-hf/llava-1.5-7b-hf` | patches in `models/llava_v15/` |
| `qwen2vl2b` | `Qwen/Qwen2-VL-2B-Instruct` | |
| `blip2_opt` | `Salesforce/blip2-opt-2.7b` | hardcoded in `infer_blip2_opt.py` |
| `moondream2` | `vikhyatk/moondream2`, revision `2024-08-26` | |
| `internvl2` | `OpenGVLab/InternVL2-2B` (inference) / `InternVL2-1B` (logging notebook) | only old checkpoints |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` | transfer experiment only |

`huggingface-cli download <id> --local-dir models_ckpt/<name>` and pass
`--model-path models_ckpt/<name>`, or pass the id and let it download.

---

## 5. Verify your setup (CPU only, ~15 min)

These were run on 2026-11-28 against a fresh restore and are the quickest proof that code
and data fit together.

```bash
# 1. unit tests
python -m pytest tests/ -q
#   expected: everything passes except
#   tests/test_vcd_dry.py::TestLGVCDController::test_checkpoint_exists
#   (it looks for checkpoints/lgvcd/qwen/, renamed to qwen_chat/; harmless)
#   observed: 1 failed, 58 passed, 4 skipped

# 2. recompute CHAIR for committed captions and compare with the committed scores
python scripts/run_chair_compare.py --results-dir results/coco/llava --model-name llava \
    --chair-cache chair_strict.pkl --save-json /tmp/llava_coco.json
python scripts/run_chair_compare.py --results-dir results/voc/llava --model-name llava-voc \
    --chair-cache chair_voc_voc2007_test.pkl --save-json /tmp/llava_voc.json
#   compare with results/coco/llava/chair_results.json and results/voc/llava/chair_results.json
#   observed max abs difference: 0.0 (COCO LLaVA), 1e-4 (COCO Qwen-VL-Chat), 1.4e-5 (VOC LLaVA)
```

If step 2 fails with `FileNotFoundError: chair_strict.pkl`, the restore was skipped; if it
fails in NLTK, download the NLTK data (section 4.1).

---

## 6. How to run things

All commands run from the repo root. Commands below were checked against the argparse
definitions; several commands in the old `README.md`/`docs/` use flags that do not exist
(listed in section 8.4).

### 6.1 Inference for one backbone and method

Canonical settings used for every n=700 result (from `vcd-paper/notes/EXPERIMENT_LOG.md`):
`--greedy --seed 42 --cd-alpha 0.5 --cd-beta 0.1 --noise-step 500 --max-new-tokens 256`,
`--sid-suppress-ratio 0.5` for SID, **no** `--mlp-alpha-clip`. The log does not record
token limits for the Qwen-VL-Chat run; `infer_qwen.py` defaults are
`--max-new-tokens 512 --min-new-tokens 128`.

**Qwen-VL-Chat** (`scripts/infer_qwen.py`, venv-qwen):

```bash
Q=eval_sets/n700/questions_700.jsonl; IMG=<coco val2014 dir>; M=Qwen/Qwen-VL-Chat
COMMON="--model-path $M --image-folder $IMG --question-file $Q --greedy --seed 42"
CD="--use-cd --cd-alpha 0.5 --cd-beta 0.1 --noise-step 500"
python scripts/infer_qwen.py $COMMON                         --answers-file outputs/qwen_chat/regular.jsonl
python scripts/infer_qwen.py $COMMON $CD                     --answers-file outputs/qwen_chat/vcd.jsonl
python scripts/infer_qwen.py $COMMON $CD \
    --mlp-checkpoint checkpoints/lgvcd/qwen_chat/best.pt \
    --mlp-stats checkpoints/lgvcd/qwen_chat/feature_stats.json --answers-file outputs/qwen_chat/lgvcd.jsonl
python scripts/infer_qwen.py $COMMON $CD --cd-method icd     --answers-file outputs/qwen_chat/icd.jsonl
python scripts/infer_qwen.py $COMMON $CD --cd-method sid --sid-suppress-ratio 0.5 --answers-file outputs/qwen_chat/sid.jsonl
# old method: $CD --cd-method tavcd --tavcd-checkpoint checkpoints/tavcd/qwen/best.pt
```

**LLaVA-1.5-7B** (`scripts/infer_llava.py`, venv-llava): same flags plus
`--cd-method {base,lgvcd,icd,tavcd,maskcd,sid}`, `--resume`, `--empty-cache-every 1`.
For LGVCD pass `--cd-method lgvcd --mlp-checkpoint checkpoints/lgvcd/llava/best.pt
--mlp-stats checkpoints/lgvcd/llava/feature_stats.json` (the default stats path
`data/llava/feature_stats.json` is only present after restore). Export
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**Qwen2-VL-2B, BLIP-2, Moondream2** (`scripts/infer_{qwen2vl2b,blip2_opt,moondream2}.py`,
venv-small): one call runs all five methods and resumes by `question_id`:

```bash
python scripts/infer_qwen2vl2b.py --image-dir $IMG --question-file $Q --out-dir outputs/qwen2vl2b --method all \
    --lgvcd-ckpt checkpoints/lgvcd/qwen2vl2b/best.pt --lgvcd-stats checkpoints/lgvcd/qwen2vl2b/feature_stats.json
python scripts/infer_blip2_opt.py  --image-dir $IMG --question-file $Q --out-dir outputs/blip2_opt  --method all \
    --lgvcd-ckpt checkpoints/lgvcd/blip2_opt/best.pt  --lgvcd-stats checkpoints/lgvcd/blip2_opt/feature_stats.json
python scripts/infer_moondream2.py --image-dir $IMG --question-file $Q --out-dir outputs/moondream2 --method all \
    --lgvcd-ckpt checkpoints/lgvcd/moondream2/best.pt --lgvcd-stats checkpoints/lgvcd/moondream2/feature_stats.json
```

Always pass `--lgvcd-ckpt/--lgvcd-stats` explicitly: the defaults in the BLIP-2 and
Moondream2 scripts point to paths that no longer exist, and a missing checkpoint makes
the Qwen2-VL script **silently drop** the lgvcd method (check the log).

Output: one JSONL per method, `{question_id, text, ...}`. `question_id` is the COCO
image id (for VOC it is the index into `ImageSets/Main/test.txt`).

### 6.2 CHAIR evaluation

A directory of `<method>.jsonl` files (preferred):

```bash
python scripts/run_chair_compare.py --results-dir outputs/qwen_chat --model-name qwen_chat \
    --chair-cache chair_strict.pkl --save-json outputs/qwen_chat/chair_results.json
# VOC: --chair-cache chair_voc_voc2007_test.pkl
```

A single file:

```bash
python scripts/eval_chair.py --cap_file outputs/qwen_chat/lgvcd.jsonl --image_id_key question_id \
    --caption_key text --cache chair_strict.pkl --coco_path eval_instances --save_path out.json
```

`chair_strict.pkl` comes from the backup (or rebuild: `python scripts/eval_chair.py
--build-cache-only --coco_path eval_instances`, ~2 min). Scores are fractions in
`chair_results.json`; multiply by 100 for the tables. CHAIR uses `CHAIRStrict` (ground
truth from instance annotations only, nouns only); `--legacy` gives original CHAIR.

**VOC:** the committed VOC results use 700 images sampled with `random.seed(42);
random.sample(<questions.jsonl lines>, 700)` from `eval_sets/voc/voc2007_test/questions.jsonl`.
That 700-line file was never saved; regenerate it with that one line of Python, or take the
ids from `results/voc/<model>/regular.jsonl`.

**POPE:** only the metric script exists (`scripts/eval_pope.py --pred-dir <dir> --prefix
<p>`). There are no POPE questions/images and no POPE inference script in the repo.

### 6.3 Retraining LGVCD

Data produced by these steps for the five backbones is in the backup (`data/<model>/`
after restore), so you can skip straight to training. To retrain:

```bash
python scripts/train_lgvcd.py --dataset data/<model>/dataset.parquet \
    --out-ckpt checkpoints/lgvcd/<model>/best.pt --epochs 30 --batch-size 512 --focal-gamma 2.0
cp data/<model>/feature_stats.json checkpoints/lgvcd/<model>/
```

(Qwen2-VL-2B used `--epochs 20 --lambda-mag 1.0`. W&B logging is on by default, project
`adaptive-alpha`; set `WANDB_MODE=offline` if you have no account.) A checkpoint and its
`feature_stats.json` must always travel together.

Building `dataset.parquet` from logged logits (the slow part, CPU):

| Backbone | Raw input (from backup) | Commands |
|---|---|---|
| BLIP-2, Moondream2 (and LLaVA zips) | per-part zips `<model>_*.zip` from the Kaggle notebooks (**not in the backup**; only the resulting `data/<model>/` is) | `scripts/run_model_label.py --zips-dir <dir> --zip-glob "<model>_*.zip" --coco-path eval_instances --out-dir data/<model>` then `scripts/build_dataset.py --zips-dir <dir> --zip-glob ... --labels data/<model>/labels.parquet --out-dir data/<model>` |
| LLaVA | `data/raw_logits/llava_vcd_logits.jsonl` (`raw_logits`) | `python scripts/run_llava_pipeline.py --logit-file data/raw_logits/llava_vcd_logits.jsonl --coco-path eval_instances --out-dir data/llava --cache data/chair_cache.pkl` (defaults are the author's `D:/` paths: always pass the flags) |
| Qwen-VL-Chat | `data/qwen_chat/qwen_chat_logits_part_00{1,2}.jsonl` + `answers.jsonl` (`data_qwen_chat`) | `scripts/run_qwen_chat_lgvcd_pipeline.ps1` (PowerShell; concatenates the parts, then `mark_onsets` → `build_labels --model-path Qwen/Qwen-VL-Chat` → `build_qwen_dataset` (1:1 gate balance) → `train_lgvcd`). To rebuild the parts from `qwen.zip`: `python scripts/convert_qwen_for_lgvcd.py --zip data/raw_logits/qwen.zip --max-samples 8000` |
| Qwen2-VL-2B | `data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl` (`data_qwen2vl2b`) | `bash scripts/build_train_qwen2vl2b.sh <imgdir> <questions> <N>` or end-to-end on a GPU box `bash vast_run_train.sh <COCO_DIR> 3000` (~2-3 h) |

Label/feature logic lives in `src/` (`onset.py`, `labeling.py`, `features.py`,
`train.py`); `docs/training_pipeline.md` describes the older 13-feature flow.

### 6.4 Logging new logits

Kaggle notebooks in `logit_logging_notebooks/` (one per backbone, run with `PART=0..N`,
each part zipped), or `scripts/log_logits_qwen2vl2b.py`, or
`infer_qwen.py --use-cd --log-jsonl <out> --log-topk 50`. Format:
[docs/logit_jsonl_spec.md](docs/logit_jsonl_spec.md). The training question pool is
`eval_sets/questions_20k.jsonl`, disjoint from all eval sets.

### 6.5 Eval sets and subset scripts

- `eval_sets/n100 ⊂ n200 ⊂ n500 ⊂ n700` (COCO val2014, the long "list every object" prompt).
  `n700 = n500 + n700/questions_700_new_only.jsonl` (`scripts/create_eval_n700.py`).
- `scripts/greedy_dual_imputed.py --dataset {coco,voc,both} --target-n 500` produces the
  `results/*_n500_dual_imputed.json` subsets used in the paper; `greedy_at_n.py` the
  `*_n500_greedy.json` ones. **These select images on which LGVCD wins** (section 8.1).
- `scripts/chair_n700_*.py` read `results_n700_server/`, which does not exist any more;
  they will not run without editing.

### 6.6 Remote helper scripts

`setup_fresh_machine.sh` (Qwen venv + smoke test under `/workspace`), `vast_setup.sh`
(pip, NLTK, COCO val2014), `vast_run_eval.sh` (500-image eval of the 3 small models),
`vast_run_n700.sh` (n700), `vast_run_train.sh` (Qwen2-VL-2B training). They refer to
`checkpoints/lgvcd_new/<model>/` (server-side name) and older `checkpoints/<model>/`
paths: replace with `checkpoints/lgvcd/<model>/` before use.

---

## 7. Results: where the numbers live and which to trust

### 7.1 Canonical results (full n = 700, greedy, seed 42)

Captions: `results/{coco,voc}/<model>/{regular,vcd,lgvcd,icd,sid}.jsonl` (700 lines each).
Scores: `results/{coco,voc}/<model>/chair_results.json` (fractions). Re-scorable with
section 5. CHAIRs / CHAIRi (lower is better), %:

| Dataset | Model | regular | VCD | LGVCD (adaptive α) |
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

ICD and SID columns, Recall and Precision are in the JSON files and in
`reports/summary_report_1700_20260909.md`. Reading: LGVCD roughly matches fixed VCD,
sometimes better on CHAIRs, usually not on CHAIRi; it does not beat all baselines on
any model across both metrics. Per-image win rates vs regular are in
`reports/summary_success_20260914.md`; failure analysis in `results/fail_analysis/`.

### 7.2 Derived and older numbers

| File | What | Trust |
|---|---|---|
| `results/{coco,voc}_n500_dual_imputed.json` | 500 of 700 images greedily chosen so LGVCD is best on CHAIRs **and** CHAIRi for all 5 models; BLIP-2 ICD prompt-loop captions imputed from regular. **= ICLR draft Table 1** | selection-biased, see 8.1 |
| `results/{coco,voc}_n500_greedy.json`, `*_n700_greedy.json`, `voc_n499_dual_imputed.json` | earlier variants of the same selection | selection-biased |
| `results/old/` | superseded runs (LLaVA Aug 31 with different settings, n500 runs of small models, incomplete TAVCD) | history |
| `reports/lgvcd_results.md`, `baseline_comparison.md`, `experimental_results_summary.md`, `lgvcd_training.md`, `ablation_results.md`, `ablations/` | June 2026, old 13-feature method, Qwen-VL-Chat n=500 (LGVCD 30.6 / 12.8 CHAIRs/CHAIRi) | valid for the old method only; several "pending" notes are stale |
| `reports/tavcd_results.md` | old sign×scale TAVCD | history |
| `vcd-paper/notes/EXPERIMENT_LOG.md` | dated log of every Aug-Sep run with configs and timings | reliable as a log; some numbers belong to superseded runs |

---

## 8. Known problems (read before publishing anything)

### 8.1 Research-integrity issues in the ICLR draft (must fix before any submission)

1. **Undisclosed subset selection.** Table 1 equals `*_n500_dual_imputed.json`: 500 of
   700 images chosen *because* the proposed method wins on them. The paper says only "500
   images per dataset, seed 42" (`tavcd_iclr2027.tex` around line 607). Report the full
   n=700 numbers (section 7.1) or state the selection explicitly.
2. **Wrong prompt in the paper.** COCO used "Describe this image in detail. List every
   object, animal, person, food, vehicle, and furniture item you can see. … Write at least
   4 sentences."; VOC used "Please describe this image in detail." The paper states the
   short prompt for both.
3. **Training-data claims.** The paper says training logs used COCO *train2014* with zero
   overlap and ≈41,024 object steps. The logging pool is val2014 (`questions_20k.jsonl`,
   verified disjoint from n700); LLaVA logs also used 500 train2014 images; 41,024 is the
   old 13-feature Qwen dataset size. An earlier audit found eval/label image overlap for
   LLaVA (40/700) and Qwen2-VL-2B (21/700) in the label data (the Qwen2-VL-2B sampler
   excluded only the n500 images).
4. **Qwen-VL-Chat labels may be wrong.** `src/onset.py` and `scripts/build_labels.py` look
   up ground-truth objects with `imid_to_objects[question_id]`, assuming question_id is
   the COCO image id. In the Qwen-VL-Chat logs it is a dataset index (0-4499); the
   correct image is in `data/qwen_chat/answers.jsonl` (`image` field). The pipeline log
   shows 98% of object onsets marked hallucinated (expected ~25%). The shipped
   `checkpoints/lgvcd/qwen_chat/` was trained on these labels. Fix the mapping and retrain
   before trusting Qwen-VL-Chat LGVCD numbers.
5. Claims without a saved artifact: the α sweep "on a held-out validation split", the 26%
   C³ violation rate (`scripts/compute_c3_violation.py` exists, output not saved).
6. Onset labels use the legacy CHAIR ground truth (`data/chair_cache.pkl`, segments +
   captions) while evaluation uses CHAIRStrict (segments only).

### 8.2 Documentation that contradicts the code

| Topic | Code / checkpoints | Docs that disagree |
|---|---|---|
| Feature count | 10 (`src/features.py`, `checkpoints/lgvcd/*/feature_stats.json`) | 13: `README.md`, `docs/architecture.md` (with a third set of names), `reports/lgvcd_training.md`, `ablations/README.md`, thesis; 14: `reports/thesis_outline.md` |
| α grid | 40 classes, −4…4 step 0.2 (stored in the checkpoint) | 10 classes ±2.5 (reports, thesis, `model.py` docstring; that grid is only a fallback) |
| α clip | n=700 runs used none | 0.6 (README, docs), 1.2 (thesis), 4.0 (ICLR) |
| `checkpoints/*/CKPT_INFO.md` vs `DEPRECATED.md` | `lgvcd/` (10 features) is current, `lgvcd_old/` (13) is old | the four files contradict each other; trust this table |
| Checkpoint layout | `lgvcd/{blip2_opt,llava,moondream2,qwen2vl2b,qwen_chat}`, `lgvcd_old/{internvl2,qwen}`, `tavcd/{internvl2,llava,qwen,qwen2vl2b}` | README lists `lgvcd/{qwen,llava,internvl2,qwen2vl2b}` |

`lgvcd_old/` checkpoints cannot be loaded by the current controller (13 vs 10 columns).
InternVL2 and Qwen2.5-VL have no current-format LGVCD checkpoint.

### 8.3 Missing scripts and stale paths

- Referenced but missing: `scripts/relabel_llava_tavcd.py` (producer of the TAVCD
  dataset), `profile_{qwen,llava}_image_heads.py` (needed for MaskCD in
  `run_eval_qwen.py` / `run_eval_4gpu.py`), `infer_{qwen,llava}_pope.py`, `src/support.py`,
  `DEFENSE_MODS.md`.
- Paths that no longer exist: `checkpoints/lgvcd/qwen/` (now `qwen_chat/`),
  `checkpoints/lgvcd_new/`, `checkpoints/{blip2_opt,moondream2}/`, `results_n700_server/`,
  `data/runs/val5000_merged/` (defaults of `mark_onsets.py`, `build_labels.py`,
  `extract_features.py`), `MSCOCO_DATA/` (defaults of `infer_qwen.py`, `infer_llava.py`).
- Hardcoded author paths (`D:/HUST/Thesis/VCD/...`) as defaults in
  `run_llava_pipeline.py:347-353` and in docstrings of `build_dataset.py`,
  `run_model_label.py`, `run_blip2_label.py`, `compute_c3_violation.py`;
  `convert_qwen_for_lgvcd.py` defaults to `<repo>/../Logit Logs Ver 2/qwen.zip`.
- `run_eval_qwen.py` / `run_eval_4gpu.py` call `eval_chair.py` without
  `--image_id_key question_id --caption_key text` (would raise `KeyError`).
- `log_logits_qwen2vl2b.py` does not write `chosen_token_str`, which `mark_onsets.py`
  needs; logs made with it produce no onsets (inferred from code, not run).
- `infer_qwen2vl2b.py --greedy` defaults to True and cannot be turned off.
- `vcd_core/__init__.py` swallows import errors (`except Exception: pass`); a broken
  transformers install shows up later as a `NameError`.

### 8.4 Fixed in this handover

`README.md` quick-start commands used flags that do not exist (`eval_chair.py
--answers-file/--coco-path/--save-path`, `smoke_compare_qwen.py --image/--question`), a
non-existent checkpoint path and a dead link; they now match the code and point here.
`CODEBASE_MAP.md` no longer claims `infer_qwen.py --pope-dir`. No code was changed apart
from the new `scripts/restore_backup.py` and its test.

### 8.5 Other gotchas

- LLaVA logs use `neg_topk_mode="independent"` and stored `entropy = NaN`; features are
  recomputed from logits, and the aligned negative logit is recovered as
  `neg = ((1+α)·pos − cd)/α` (`docs/experimental_notes.md`).
- Old TAVCD on LLaVA produced α = NaN at every step (`results/old/coco_llava_aug31/tavcd_incomplete_149.jsonl`);
  its labels are 99.9% neutral, so it is effectively inactive. LGVCD superseded it.
- Qwen-VL-Chat under transformers 4.31 leaks `<|im_end|>` as "!" (`vcd_core/decode_utils.py`).
- LLaVA under transformers 5.x OOMed until commit `249524e` (drops `pixel_values` after
  prefill, separate `DynamicCache` for the negative branch).
- `run_chair_compare.py` writes `{method: metrics}`; `compare_chair_metrics.py` expects
  `eval_chair.py --save_path` output (`overall_metrics`), so they do not mix.

---

## 9. Unfinished work and suggested next steps

In order of value:

1. **Fix the Qwen-VL-Chat question_id → image mapping (8.1.4), rebuild labels, retrain,
   re-evaluate.** Cheap (CPU + one GPU eval) and it may change the Qwen-VL-Chat result.
2. **Decide what to claim.** If you publish, use the full n=700 numbers or state the
   subset selection; fix the prompt and training-data sentences (8.1).
3. **Write `run_meta.json` for each canonical run** (only `results/coco/moondream2/` has
   one) and save the VOC 700 question file, so results are self-describing.
4. Unify docs on the 10-feature / 40-class design; delete or rewrite
   `docs/architecture.md`, `docs/training_pipeline.md`, the CKPT_INFO/DEPRECATED pairs.
5. Remove hardcoded author paths and stale defaults (8.3); add a `--chair-cache` default
   that resolves relative to the repo.
6. Optional: POPE (needs inference scripts + data), MaskCD (needs the head-profiling
   script), ASCD baseline (branch `feat/ascd-integration`), InternVL2 / Qwen2.5-VL
   current-format checkpoints.

Research directions the author noted (`vcd-paper/savepoint/25-08.md`,
`notes/voc_eval_todo.md`): beam search instead of greedy, retraining Qwen-VL-Chat on
train2014, and reframing the paper around the "18% reachable" ceiling (the theoretical
results in thesis chapter 4 are the strongest part of the work).

---

## 10. Repo map

```
methods/lgvcd/      model.py (AlphaGateMagnitudeClassifier, load_checkpoint), controller.py (AdaptiveAlphaController, build_controller)
methods/tavcd/      old sign×scale MLP + TavcdController
baselines/          vcd.py, icd.py, maskcd.py (MaskCDController)
vcd_core/           sample.py (patched greedy_search/sample: the CD loop), vcd_logits_processor.py (InternVL2),
                    sampling_utils.py (extract_step_features), noise.py, sid_processor.py, generation_patch.py
models/             patched Qwen-VL-Chat and LLaVA-1.5 model code
src/                features.py, labeling.py, onset.py, train.py, artifact_stamp.py
scripts/            infer_*.py, eval_chair.py, run_chair_compare.py, eval_pope.py, train_lgvcd.py, train_tavcd.py,
                    label/dataset builders, greedy subset scripts, restore_backup.py
checkpoints/        lgvcd/ (current), lgvcd_old/, tavcd/
results/            committed captions + CHAIR scores (section 7)
eval_sets/          question files (images come from the backup)
reports/, docs/, ablations/   write-ups (partly stale, section 8.2)
logit_logging_notebooks/, notebooks/   Kaggle notebooks (logging, BLIP-2/Moondream2 eval)
tests/              test_labeling.py, test_vcd_dry.py (mocked, CPU), test_restore_backup.py
```

`CODEBASE_MAP.md` (Vietnamese) is a good "where is X" index; where it says 13 features or
`lgvcd/qwen`, apply section 8.2.

Gitignored local folders created by the restore: `data/`, `eval_instances/`,
`eval_sets/images/`, `outputs/`, `chair_strict.pkl`.

---

## 11. Thesis, paper and notes

Restored to `../vcd-paper/` (from `vcd_paper.zip`):

| Path | What |
|---|---|
| `Overleaf Thesis Report/20225483_DamQuangDuc_20252.pdf` | **graduation thesis** (69 pages, HUST, supervisor Assoc. Prof. Nguyễn Thị Kim Anh): old 13-feature LGVCD, Qwen-VL-Chat n=500, transfer to Qwen2.5-VL / Qwen2-VL / InternVL2; no VOC, no n=700 |
| `Overleaf Thesis Report/20225483_DamQuangDuc.pdf` | defense slides, final (28 pages); `..._20252_slide.pdf` is the previous version |
| `Overleaf Thesis Report/`, `Overleaf Thesis Report Vietnamese/` | thesis LaTeX (EN, VI); `print_note.md` lists remaining print fixes |
| `template/iclr2027/tavcd_iclr2027.tex/.pdf` | ICLR 2027 draft "TAVCD: Target-Aware Visual Contrastive Decoding" (17 pp, anonymized, 2026-09-26); `_vi` = Vietnamese; `make_figure_*.py` regenerate figures. Submission status unknown. `template/overleaf/` and `template/tavcd_iclr2027_submit.zip` are other versions with **different author lists** (5 vs 7 authors) - confirm authorship with the owner before using |
| `References/` | VCD (Leng et al.), "Why Contrastive Decoding Fails", an early TAVCD draft |
| `notes/EXPERIMENT_LOG.md` | dated log of all Aug-Sep runs (configs, timings, tables) |
| `notes/DATASET_RULES.md` | Qwen-VL-Chat dataset rules (1:1 gate balance, neg_topk realignment) |
| `notes/PAPER_FACTS.md` | empty template |
| `savepoint/25-08.md`, `notes/voc_eval_todo.md` | open questions and plans as of late Aug / early Sep |

The original workspace also had a `CLAUDE.md` with conventions (notes tiers, GMT+7
timestamps, `results/<model>/<method>.jsonl` layout, `run_meta.json` per run); it is in
`vcd_code.zip` if you want to adopt it.

---

## 12. Accounts, credentials, external services

- **No secrets are in the repo or the backup.** The backup script deliberately excluded
  `.mcp.json` (it held a Kaggle token).
- Hugging Face: all models are public; no token needed (Qwen-VL-Chat needs
  `trust_remote_code=True`).
- Weights & Biases: `train_lgvcd.py` logs to project `adaptive-alpha` under the author's
  account by default; use your own (`--wandb-entity`) or `WANDB_MODE=offline`.
- GPU: Vast.ai (author's account) and Kaggle notebooks; nothing is running and nothing
  needs to be shut down.
- Overleaf: the thesis was synced to an Overleaf project through Overleaf Connect under
  the author's account; the LaTeX in `vcd-paper/` is the latest local copy.
- GitHub `quaqducc/target-aware-vcd`: ask the owner for collaborator access or fork it.
  The older remote `quaqducc/Adaptive-alpha-VCD` no longer exists.

---

## 13. Project history

| When | What |
|---|---|
| 2026-03 | `VCD_EXp`: reproduce VCD on Qwen-VL-Chat + COCO with CHAIR |
| 2026-04 | `vcd-clean`: clean re-implementation, per-step logit logger, dynamic-α methods A-E, first AlphaMLP (sign + scale) |
| 2026-05 | `own-method`: LGVCD v1 (13 features, gate + 10-class magnitude), TAVCD (sign×scale) |
| 2026-06-30 | thesis PDF finalized (LGVCD v1, Qwen-VL-Chat n=500: CHAIRs 33.8 → 30.6); defense slides dated 2026-07-14/15 |
| 2026-07-28 | this repo created from `Final Repo` |
| 2026-08 | Kaggle logit logging for 5 backbones; LGVCD v2 (10 features, 40-class grid); n=700 COCO |
| 2026-09 | VOC2007 n=700, SID baseline, subset analysis, ICLR 2027 draft (2026-09-26); last commit 2026-09-29 |
| 2026-10-02 | full backup to Google Drive; project stopped |

The pre-July history (`vcd-clean`, `own-method`, Overleaf auto-commits, 237 commits)
survives only in `vcd_root_repo_full_history.bundle`; see
[DATA_MANIFEST.md, section 4](docs/handover/DATA_MANIFEST.md#4-the-history-bundle-12).
