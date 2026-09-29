@echo off
REM Pipeline train LGVCD cho Qwen2-VL-2B từ data qwen.zip đã convert
REM Chạy từ thư mục Final Repo: scripts\run_lgvcd_pipeline_qwen.bat

cd /d "%~dp0.."
echo Working dir: %CD%
set DATA=data\qwen2vl2b
set CKPT=checkpoints\lgvcd\qwen2vl2b

REM ── Step 2: mark_onsets ──────────────────────────────────────────────────────
echo.
echo [2/4] mark_onsets.py ...
python scripts\mark_onsets.py ^
    --logits  %DATA%\qwen2vl2b_logits_part_001.jsonl ^
    --answers %DATA%\answers.jsonl ^
    --out     %DATA%\onsets.parquet ^
    --coco-path eval_instances ^
    --cache   %DATA%\chair_cache.pkl ^
    --rebuild-cache
if errorlevel 1 ( echo FAIL mark_onsets & exit /b 1 )

REM ── Step 3: build_labels ─────────────────────────────────────────────────────
echo.
echo [3/4] build_labels.py ...
python scripts\build_labels.py ^
    --logits     %DATA%\qwen2vl2b_logits_part_001.jsonl ^
    --onsets     %DATA%\onsets.parquet ^
    --out        %DATA%\labels.parquet ^
    --model-path Qwen/Qwen-VL-Chat ^
    --coco-path  eval_instances ^
    --cache      %DATA%\chair_cache.pkl
if errorlevel 1 ( echo FAIL build_labels & exit /b 1 )

REM ── Zip JSONL ────────────────────────────────────────────────────────────────
echo.
echo [3b/4] Zipping logit JSONL ...
cd %DATA%
powershell -Command "Compress-Archive -Path qwen2vl2b_logits_part_001.jsonl -DestinationPath qwen2vl2b_logits_part_001.zip -Force"
cd ..\..

REM ── Step 4a: build_dataset ───────────────────────────────────────────────────
echo.
echo [4a/4] build_dataset.py ...
python scripts\build_dataset.py ^
    --zips-dir %DATA% ^
    --zip-glob "qwen2vl2b_logits_part_*.zip" ^
    --labels   %DATA%\labels.parquet ^
    --out-dir  %DATA%
if errorlevel 1 ( echo FAIL build_dataset & exit /b 1 )

REM ── Step 4b: train_lgvcd ─────────────────────────────────────────────────────
echo.
echo [4b/4] train_lgvcd.py ...
mkdir %CKPT% 2>nul
python scripts\train_lgvcd.py ^
    --dataset  %DATA%\dataset.parquet ^
    --out-ckpt %CKPT%\best.pt ^
    --epochs 30 ^
    --batch-size 512 ^
    --focal-gamma 2.0
if errorlevel 1 ( echo FAIL train_lgvcd & exit /b 1 )

REM ── Copy feature_stats ───────────────────────────────────────────────────────
copy /Y %DATA%\feature_stats.json %CKPT%\feature_stats.json

echo.
echo ====================================================
echo  Training complete!
echo  Checkpoint : %CKPT%\best.pt
echo  Stats      : %CKPT%\feature_stats.json
echo ====================================================
