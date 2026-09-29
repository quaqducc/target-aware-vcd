#!/usr/bin/env pwsh
# Pipeline: build LGVCD dataset + train checkpoint for Qwen-VL-Chat 7B
# Run from Final Repo root: .\scripts\run_qwen_chat_lgvcd_pipeline.ps1

$ErrorActionPreference = "Stop"
$REPO = Split-Path $PSScriptRoot -Parent
$DATA = "$REPO\data\qwen_chat"
$CKPT = "$REPO\checkpoints\lgvcd\qwen_chat"
$LOG  = "$REPO\results\logs\qwen_chat_pipeline.log"

New-Item -ItemType Directory -Force -Path $DATA | Out-Null
New-Item -ItemType Directory -Force -Path $CKPT | Out-Null
New-Item -ItemType Directory -Force -Path "$REPO\results\logs" | Out-Null

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts  $msg" | Tee-Object -FilePath $LOG -Append
}

Log "=== Qwen-VL-Chat LGVCD pipeline START ==="

# ── Step 1: Concatenate logit parts ──────────────────────────────────────
$COMBINED = "$DATA\qwen_chat_logits_combined.jsonl"
$PART1    = "$DATA\qwen_chat_logits_part_001.jsonl"
$PART2    = "$DATA\qwen_chat_logits_part_002.jsonl"

if (-not (Test-Path $COMBINED)) {
    if (-not (Test-Path $PART1)) {
        Log "ERROR: part_001 not found at $PART1"
        exit 1
    }
    if (-not (Test-Path $PART2)) {
        Log "ERROR: part_002 not found at $PART2"
        exit 1
    }
    Log "Concatenating part_001 + part_002 -> combined (~15GB) ..."
    python -c @"
import shutil, sys
out_path = r'$COMBINED'
parts = [r'$PART1', r'$PART2']
total = 0
with open(out_path, 'wb') as out:
    for p in parts:
        with open(p, 'rb') as f:
            n = shutil.copyfileobj(f, out)
        sz = __import__('os').path.getsize(p)
        total += sz
        print(f'  appended {p} ({sz/1e9:.2f}GB)', flush=True)
print(f'combined size: {__import__(\"os\").path.getsize(out_path)/1e9:.2f}GB', flush=True)
"@
    Log "Combined logit ready."
} else {
    Log "Combined logit already exists, skip concat."
}

# ── Step 2: mark_onsets ───────────────────────────────────────────────────
$ONSETS  = "$DATA\onsets.parquet"
$CHAIR_CACHE = "$REPO\data\chair_cache.pkl"  # reuse existing cache
if (-not (Test-Path $ONSETS)) {
    Log "[2/4] mark_onsets.py ..."
    python "$REPO\scripts\mark_onsets.py" `
        --logits  $COMBINED `
        --answers "$DATA\answers.jsonl" `
        --out     $ONSETS `
        --coco-path "$REPO\eval_instances" `
        --cache   $CHAIR_CACHE 2>&1 | Tee-Object -FilePath $LOG -Append
    if ($LASTEXITCODE -ne 0) { Log "FAIL mark_onsets"; exit 1 }
    Log "mark_onsets done."
} else {
    Log "onsets.parquet exists, skip."
}

# ── Step 3: build_labels ──────────────────────────────────────────────────
$LABELS = "$DATA\labels.parquet"
if (-not (Test-Path $LABELS)) {
    Log "[3/4] build_labels.py ..."
    python "$REPO\scripts\build_labels.py" `
        --logits     $COMBINED `
        --onsets     $ONSETS `
        --out        $LABELS `
        --model-path Qwen/Qwen-VL-Chat `
        --coco-path  "$REPO\eval_instances" `
        --cache      $CHAIR_CACHE 2>&1 | Tee-Object -FilePath $LOG -Append
    if ($LASTEXITCODE -ne 0) { Log "FAIL build_labels"; exit 1 }
    Log "build_labels done."
} else {
    Log "labels.parquet exists, skip."
}

# ── Step 4a: build_qwen_dataset ──────────────────────────────────────────
$DATASET = "$DATA\dataset.parquet"
if (-not (Test-Path $DATASET)) {
    Log "[4a/4] build_qwen_dataset.py ..."
    python "$REPO\scripts\build_qwen_dataset.py" `
        --logits  $COMBINED `
        --labels  $LABELS `
        --out-dir $DATA `
        --seed    42 2>&1 | Tee-Object -FilePath $LOG -Append
    if ($LASTEXITCODE -ne 0) { Log "FAIL build_qwen_dataset"; exit 1 }
    Log "dataset.parquet ready."
} else {
    Log "dataset.parquet exists, skip."
}

# ── Step 4b: train_lgvcd ─────────────────────────────────────────────────
$CKPT_FILE = "$CKPT\best.pt"
if (-not (Test-Path $CKPT_FILE)) {
    Log "[4b/4] train_lgvcd.py ..."
    python "$REPO\scripts\train_lgvcd.py" `
        --dataset    $DATASET `
        --out-ckpt   $CKPT_FILE `
        --epochs     30 `
        --batch-size 512 `
        --focal-gamma 2.0 2>&1 | Tee-Object -FilePath $LOG -Append
    if ($LASTEXITCODE -ne 0) { Log "FAIL train_lgvcd"; exit 1 }
    Log "Checkpoint saved: $CKPT_FILE"
} else {
    Log "Checkpoint exists, skip train."
}

# ── Copy feature_stats ────────────────────────────────────────────────────
Copy-Item -Force "$DATA\feature_stats.json" "$CKPT\feature_stats.json"
Log "feature_stats.json -> $CKPT"

Log "=== PIPELINE DONE ==="
Log "  Checkpoint : $CKPT_FILE"
Log "  Stats      : $CKPT\feature_stats.json"
