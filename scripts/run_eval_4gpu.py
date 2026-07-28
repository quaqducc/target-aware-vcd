#!/usr/bin/env python3
"""
Orchestrator: dynamic load-balanced LLaVA eval trên N GPU.

Luồng thực thi:
  - GPU 0: profiling image heads (5 samples) → sau đó tham gia worker pool
  - GPU 1-3: kéo task từ queue ngay lập tức

  Priority queue (task được thêm theo thứ tự ưu tiên):
    regular → vcd → tavcd → lgvcd → icd → (maskcd sau khi profiling xong)

  Mỗi khi một GPU xong 1 task, nó tự kéo task tiếp theo từ queue.
  Không GPU nào ngồi không chờ GPU khác.

Usage:
    python scripts/run_eval_4gpu.py \
        --coco-images /workspace/coco/val2014 \
        --outputs     /workspace/outputs \
        [--repo       /workspace/repo] \
        [--model-path llava-hf/llava-1.5-7b-hf] \
        [--n-gpus     4] \
        [--quant      int8] \
        [--n-samples  500] \
        [--profile-samples 5] \
        [--skip-profile] \
        [--only-methods regular,vcd,maskcd]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Thứ tự ưu tiên mặc định — maskcd luôn chạy sau profiling dù ở vị trí nào
DEFAULT_PRIORITY = ["tavcd", "regular", "vcd", "lgvcd", "maskcd", "icd"]
SUPPORTED_N    = {100, 200, 500}


def make_methods(repo: Path, heads_json: str,
                 only: list[str] | None,
                 priority: list[str] | None = None) -> dict[str, list[str]]:
    all_m: dict[str, list[str]] = {
        "regular": [],
        "vcd":  ["--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1"],
        "icd":  ["--use-cd", "--cd-method", "icd", "--cd-alpha", "0.5"],
        "lgvcd": [
            "--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--mlp-checkpoint", str(repo / "checkpoints/lgvcd/llava/best.pt"),
            "--mlp-stats",      str(repo / "checkpoints/lgvcd/llava/feature_stats.json"),
            "--mlp-alpha-clip", "0.6",
        ],
        "tavcd": [
            "--use-cd", "--cd-method", "tavcd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--tavcd-checkpoint", str(repo / "checkpoints/tavcd/llava/best.pt"),
        ],
        "maskcd": [
            "--use-cd", "--cd-method", "maskcd", "--cd-alpha", "0.5",
            "--maskcd-heads", heads_json,
        ],
    }
    order = priority if priority else DEFAULT_PRIORITY
    if only:
        return {k: all_m[k] for k in order if k in only and k in all_m}
    return {k: all_m[k] for k in order if k in all_m}


# ── Worker ─────────────────────────────────────────────────────────────────────

@dataclass
class WorkerContext:
    repo: Path
    coco_images: Path
    outputs: Path
    model_id: str
    quant: str
    extra_flags: Optional[List[str]] = field(default_factory=list)


def worker(gpu_id: int, task_queue: mp.Queue, ctx: WorkerContext) -> None:
    """Kéo task từ queue cho đến khi nhận sentinel (None)."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTORCH_ALLOC_CONF"]   = "expandable_segments:True"

    quant_flags = (
        ["--load-in-8bit", "--no-load-in-4bit"] if ctx.quant == "int8"
        else ["--load-in-4bit"]
    )
    extra_flags = ctx.extra_flags or []

    while True:
        task = task_queue.get()
        if task is None:          # sentinel → thoát
            break

        method, shard_id, extra_args = task
        out_file   = ctx.outputs / f"{method}_shard{shard_id}.jsonl"
        shard_path = ctx.outputs / f"questions_shard{shard_id}.jsonl"

        if out_file.exists() and out_file.stat().st_size > 0:
            print(f"[GPU {gpu_id}] SKIP {method} shard {shard_id}", flush=True)
            continue

        cmd = [
            sys.executable, str(ctx.repo / "scripts/infer_llava.py"),
            "--model-path",     ctx.model_id,
            "--image-folder",   str(ctx.coco_images),
            "--question-file",  str(shard_path),
            "--answers-file",   str(out_file),
            "--max-new-tokens", "200",
            "--min-new-tokens", "64",
            "--greedy",
            "--device-map", "auto",
        ] + quant_flags + extra_flags + extra_args

        print(f"[GPU {gpu_id}] START {method} shard {shard_id}", flush=True)
        result = subprocess.run(cmd, env=env)
        status = "OK" if result.returncode == 0 else f"FAILED ({result.returncode})"
        print(f"[GPU {gpu_id}] DONE  {method} shard {shard_id}: {status}", flush=True)


def profile_heads(repo: Path, coco_images: Path, outputs: Path,
                  model_id: str, n_samples: int) -> str:
    heads_json = str(outputs / "llava_image_heads.json")
    if Path(heads_json).exists():
        print("[profile] heads JSON đã tồn tại, bỏ qua.", flush=True)
        return heads_json

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        sys.executable,
        str(repo / "scripts/profile_llava_image_heads.py"),
        "--model-path",    model_id,
        "--image-folder",  str(coco_images),
        "--question-file", str(repo / "eval_sets/n100/questions_100.jsonl"),
        "--n-samples",     str(n_samples),
        "--threshold",     "0.4",
        "--output-json",   heads_json,
    ]
    print(f"[profile] GPU 0: {n_samples} samples...", flush=True)
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"[profile] FAILED (exit {result.returncode})", flush=True, file=sys.stderr)
    else:
        print(f"[profile] Done -> {heads_json}", flush=True)
    return heads_json


# ── Helpers ────────────────────────────────────────────────────────────────────

def split_questions(repo: Path, outputs: Path, n_samples: int, n_gpus: int) -> list[Path]:
    q_file = repo / f"eval_sets/n{n_samples}/questions_{n_samples}.jsonl"
    if not q_file.exists():
        raise FileNotFoundError(q_file)
    questions  = [json.loads(l) for l in q_file.read_text().splitlines() if l.strip()]
    shard_size = (len(questions) + n_gpus - 1) // n_gpus
    paths = []
    for i in range(n_gpus):
        subset = questions[i * shard_size : (i + 1) * shard_size]
        p = outputs / f"questions_shard{i}.jsonl"
        p.write_text("\n".join(json.dumps(q) for q in subset) + "\n")
        paths.append(p)
        print(f"[split] Shard {i}: {len(subset)} questions")
    return paths


def merge_shards(methods: dict, outputs: Path, n_gpus: int, n_samples: int) -> None:
    print("\n[merge] Merging shards...")
    for method in methods:
        lines = []
        for i in range(n_gpus):
            p = outputs / f"{method}_shard{i}.jsonl"
            if p.exists():
                lines += [l for l in p.read_text().splitlines() if l.strip()]
        (outputs / f"{method}_{n_samples}.jsonl").write_text("\n".join(lines) + "\n")
        print(f"[merge] {method}: {len(lines)} captions")


def build_cache(repo: Path, outputs: Path) -> str:
    cache_path = str(outputs / "chair_strict.pkl")
    if Path(cache_path).exists():
        print("[cache] Already exists.")
        return cache_path
    repo_cache = repo / "chair_strict.pkl"
    if repo_cache.exists():
        shutil.copy(repo_cache, cache_path)
        print("[cache] Copied from repo.")
        return cache_path
    subprocess.run([
        sys.executable, str(repo / "scripts/eval_chair.py"),
        "--build-cache-only",
        "--coco_path", str(repo / "eval_instances"),
        "--cache", cache_path,
    ], check=True)
    return cache_path


def run_chair(methods: dict, outputs: Path, repo: Path,
              cache_path: str, n_samples: int) -> None:
    print("\n[eval] CHAIR...")
    results: dict = {}
    for method in methods:
        cap_file  = outputs / f"{method}_{n_samples}.jsonl"
        save_path = outputs / f"chair_{method}.json"
        if not cap_file.exists():
            print(f"[eval] SKIP {method}: file not found")
            continue
        subprocess.run([
            sys.executable, str(repo / "scripts/eval_chair.py"),
            "--cap_file", str(cap_file), "--cache", cache_path,
            "--save_path", str(save_path),
        ], check=True)
        data = json.loads(save_path.read_text())
        m = data.get("overall_metrics", data)
        results[method] = m

    print(f"\n{'Method':<10} {'CHAIRs':>8} {'CHAIRi':>8}")
    print("-" * 30)
    for method, m in results.items():
        print(f"{method:<10} {m.get('CHAIRs', float('nan')):>8.3f}"
              f" {m.get('CHAIRi', float('nan')):>8.3f}")
    (outputs / "results_summary.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results_summary.json")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-images",     required=True)
    parser.add_argument("--outputs",         required=True)
    parser.add_argument("--repo",            default=str(_REPO_ROOT))
    parser.add_argument("--model-path",      default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--n-gpus",          type=int, default=4)
    parser.add_argument("--quant",           default="int8", choices=["int4", "int8", "fp16"])
    parser.add_argument("--n-samples",       type=int, default=500, choices=sorted(SUPPORTED_N))
    parser.add_argument("--profile-samples", type=int, default=5)
    parser.add_argument("--skip-profile",    action="store_true")
    parser.add_argument("--only-methods",    default=None,
                        help="Comma-separated subset, e.g. regular,vcd,maskcd")
    parser.add_argument("--priority-order",  default=None,
                        help="Thứ tự ưu tiên, e.g. tavcd,regular,vcd,lgvcd,maskcd,icd")
    parser.add_argument("--no-cache",        action="store_true", default=False,
                        help="Tắt KV cache khi generate (chậm hơn nhưng tránh OOM)")
    args = parser.parse_args()

    repo        = Path(args.repo).resolve()
    coco_images = Path(args.coco_images).resolve()
    outputs     = Path(args.outputs).resolve()
    outputs.mkdir(parents=True, exist_ok=True)

    if not coco_images.exists():
        print(f"ERROR: --coco-images not found: {coco_images}", file=sys.stderr)
        return 1
    if args.n_samples not in SUPPORTED_N:
        print(f"ERROR: --n-samples must be one of {sorted(SUPPORTED_N)}", file=sys.stderr)
        return 1

    only     = [m.strip() for m in args.only_methods.split(",")]   if args.only_methods   else None
    priority = [m.strip() for m in args.priority_order.split(",")] if args.priority_order else None
    no_cache_flag = ["--no-use-cache"] if args.no_cache else []
    heads_json = str(outputs / "llava_image_heads.json")
    need_maskcd  = (only is None) or ("maskcd" in only)
    need_profile = need_maskcd and not args.skip_profile and not Path(heads_json).exists()

    print(f"[config] Methods      : {only or priority or DEFAULT_PRIORITY}")
    print(f"[config] GPUs         : {args.n_gpus}")
    print(f"[config] Quant        : {args.quant}")
    print(f"[config] Samples      : {args.n_samples}")
    print(f"[config] Profile      : {'yes (' + str(args.profile_samples) + ' samples)' if need_profile else 'skip'}")

    # Split questions
    shard_paths = split_questions(repo, outputs, args.n_samples, args.n_gpus)

    # Build methods dict (heads_json path biết trước dù file chưa có)
    all_methods   = make_methods(repo, heads_json, only, priority)
    non_maskcd    = {k: v for k, v in all_methods.items() if k != "maskcd"}
    maskcd_only   = {k: v for k, v in all_methods.items() if k == "maskcd"}

    # ── Task queue ────────────────────────────────────────────────────────────
    task_queue: mp.Queue = mp.Queue()

    # Thêm non-maskcd tasks theo priority order (mỗi method: tất cả shards)
    for method, extra_args in non_maskcd.items():
        for shard_id in range(args.n_gpus):
            task_queue.put((method, shard_id, extra_args))

    n_workers = args.n_gpus

    # ── Khởi động workers ─────────────────────────────────────────────────────
    wctx = WorkerContext(
        repo=repo, coco_images=coco_images, outputs=outputs,
        model_id=args.model_path, quant=args.quant,
        extra_flags=no_cache_flag,
    )

    if need_profile:
        # GPU 0: profile trước, rồi mới join worker pool
        # GPU 1-3: worker ngay lập tức
        print(f"\n[start] GPU 0: profiling | GPU 1-{args.n_gpus-1}: inference từ queue")

        side_workers = [
            mp.Process(target=worker, args=(i, task_queue, wctx))
            for i in range(1, args.n_gpus)
        ]
        for w in side_workers:
            w.start()

        # Profiling blocking ở main process (chạy trực tiếp, không cần Process riêng)
        # để sau đó có thể thêm maskcd tasks vào queue trước khi GPU 0 join
        profile_heads(repo, coco_images, outputs, args.model_path, args.profile_samples)

        # Thêm maskcd tasks (nếu cần) vào queue — workers đang chạy có thể pick up
        if maskcd_only and Path(heads_json).exists():
            print("[queue] Thêm maskcd tasks vào queue...")
            for method, extra_args in maskcd_only.items():
                for shard_id in range(args.n_gpus):
                    task_queue.put((method, shard_id, extra_args))

        # Gửi sentinels cho GPU 1-3 (sẽ kết thúc sau khi hết task)
        for _ in range(args.n_gpus - 1):
            task_queue.put(None)

        # GPU 0 join worker pool (chạy synchronously, không dùng Process)
        print("[start] GPU 0 tham gia worker pool...")
        worker(0, task_queue, wctx)

        for w in side_workers:
            w.join()

    else:
        # Không cần profiling: thêm maskcd ngay
        if maskcd_only:
            for method, extra_args in maskcd_only.items():
                for shard_id in range(args.n_gpus):
                    task_queue.put((method, shard_id, extra_args))

        # Sentinels
        for _ in range(n_workers):
            task_queue.put(None)

        print(f"\n[start] {n_workers} GPU chạy từ queue...")
        workers = [
            mp.Process(target=worker, args=(i, task_queue, wctx))
            for i in range(n_workers)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

    # ── Merge + eval ──────────────────────────────────────────────────────────
    merge_shards(all_methods, outputs, args.n_gpus, args.n_samples)
    cache_path = build_cache(repo, outputs)
    run_chair(all_methods, outputs, repo, cache_path, args.n_samples)

    return 0


if __name__ == "__main__":
    sys.exit(main())
