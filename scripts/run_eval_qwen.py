#!/usr/bin/env python3
"""
Orchestrator: dynamic load-balanced Qwen-VL eval trên N GPU.

Methods: regular, vcd, lgvcd, tavcd, icd, maskcd
Priority: regular → vcd → lgvcd → tavcd → icd → maskcd (maskcd sau profiling)

Usage:
    python scripts/run_eval_qwen.py \
        --coco-images /workspace/coco/val2014 \
        --outputs     /workspace/outputs_qwen \
        [--repo       /workspace/repo] \
        [--model-path Qwen/Qwen-VL-Chat] \
        [--n-gpus     4] \
        [--n-samples  200] \
        [--profile-samples 5] \
        [--skip-profile] \
        [--only-methods regular,vcd,lgvcd,tavcd,icd,maskcd]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_PRIORITY = ["regular", "vcd", "lgvcd", "tavcd", "icd", "maskcd"]
SUPPORTED_N = {100, 200, 500}


def make_methods(repo: Path, heads_json: str,
                 only: list[str] | None,
                 priority: list[str] | None = None) -> dict[str, list[str]]:
    all_m: dict[str, list[str]] = {
        "regular": [],
        "vcd": ["--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1"],
        "lgvcd": [
            "--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--mlp-checkpoint", str(repo / "checkpoints/lgvcd/qwen/best.pt"),
            "--mlp-stats",      str(repo / "checkpoints/lgvcd/qwen/feature_stats.json"),
            "--mlp-alpha-clip", "0.6",
        ],
        "tavcd": [
            "--use-cd", "--cd-method", "tavcd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--tavcd-checkpoint", str(repo / "checkpoints/tavcd/qwen/best.pt"),
        ],
        "icd": ["--use-cd", "--cd-method", "icd", "--cd-alpha", "0.5"],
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

def worker(gpu_id: int, task_queue: mp.Queue,
           repo: Path, coco_images: Path, outputs: Path,
           model_id: str, extra_flags: list[str] | None = None) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTORCH_ALLOC_CONF"]   = "expandable_segments:True"
    extra_flags = extra_flags or []

    while True:
        task = task_queue.get()
        if task is None:
            break

        method, shard_id, extra_args = task
        out_file   = outputs / f"{method}_shard{shard_id}.jsonl"
        shard_path = outputs / f"questions_shard{shard_id}.jsonl"

        if out_file.exists() and out_file.stat().st_size > 0:
            print(f"[GPU {gpu_id}] SKIP {method} shard {shard_id}", flush=True)
            continue

        cmd = [
            sys.executable, str(repo / "scripts/infer_qwen.py"),
            "--model-path",     model_id,
            "--image-folder",   str(coco_images),
            "--question-file",  str(shard_path),
            "--answers-file",   str(out_file),
            "--max-new-tokens", "200",
            "--min-new-tokens", "64",
            "--greedy",
        ] + extra_flags + extra_args

        print(f"[GPU {gpu_id}] START {method} shard {shard_id}", flush=True)
        result = subprocess.run(cmd, env=env)
        status = "OK" if result.returncode == 0 else f"FAILED ({result.returncode})"
        print(f"[GPU {gpu_id}] DONE  {method} shard {shard_id}: {status}", flush=True)


def profile_heads(repo: Path, coco_images: Path, outputs: Path,
                  model_id: str, n_samples: int) -> str:
    heads_json = str(outputs / "qwen_image_heads.json")
    if Path(heads_json).exists():
        print("[profile] heads JSON đã tồn tại, bỏ qua.", flush=True)
        return heads_json

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        sys.executable,
        str(repo / "scripts/profile_qwen_image_heads.py"),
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
        print(f"[profile] FAILED (exit {result.returncode})", file=sys.stderr, flush=True)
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
            "--cap_file",  str(cap_file),
            "--cache",     cache_path,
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
    parser.add_argument("--model-path",      default="Qwen/Qwen-VL-Chat")
    parser.add_argument("--n-gpus",          type=int, default=4)
    parser.add_argument("--n-samples",       type=int, default=200, choices=sorted(SUPPORTED_N))
    parser.add_argument("--profile-samples", type=int, default=5)
    parser.add_argument("--skip-profile",    action="store_true")
    parser.add_argument("--only-methods",    default=None,
                        help="Comma-separated, e.g. regular,vcd,lgvcd,tavcd,icd,maskcd")
    parser.add_argument("--priority-order",  default=None)
    args = parser.parse_args()

    repo        = Path(args.repo).resolve()
    coco_images = Path(args.coco_images).resolve()
    outputs     = Path(args.outputs).resolve()
    outputs.mkdir(parents=True, exist_ok=True)

    if not coco_images.exists():
        print(f"ERROR: --coco-images not found: {coco_images}", file=sys.stderr)
        return 1

    only     = [m.strip() for m in args.only_methods.split(",")]   if args.only_methods   else None
    priority = [m.strip() for m in args.priority_order.split(",")] if args.priority_order else None
    heads_json = str(outputs / "qwen_image_heads.json")
    need_maskcd  = (only is None) or ("maskcd" in only)
    need_profile = need_maskcd and not args.skip_profile and not Path(heads_json).exists()

    print(f"[config] Methods  : {only or priority or DEFAULT_PRIORITY}")
    print(f"[config] GPUs     : {args.n_gpus}")
    print(f"[config] Samples  : {args.n_samples}")
    print(f"[config] Profile  : {'yes (' + str(args.profile_samples) + ' samples)' if need_profile else 'skip'}")

    shard_paths = split_questions(repo, outputs, args.n_samples, args.n_gpus)

    all_methods = make_methods(repo, heads_json, only, priority)
    non_maskcd  = {k: v for k, v in all_methods.items() if k != "maskcd"}
    maskcd_only = {k: v for k, v in all_methods.items() if k == "maskcd"}

    task_queue: mp.Queue = mp.Queue()
    for method, extra_args in non_maskcd.items():
        for shard_id in range(args.n_gpus):
            task_queue.put((method, shard_id, extra_args))

    worker_kwargs = dict(repo=repo, coco_images=coco_images, outputs=outputs,
                         model_id=args.model_path)

    if need_profile:
        print(f"\n[start] GPU 0: profiling | GPU 1-{args.n_gpus-1}: inference từ queue")
        side_workers = [
            mp.Process(target=worker, args=(i, task_queue), kwargs=worker_kwargs)
            for i in range(1, args.n_gpus)
        ]
        for w in side_workers:
            w.start()

        profile_heads(repo, coco_images, outputs, args.model_path, args.profile_samples)

        if maskcd_only and Path(heads_json).exists():
            print("[queue] Thêm maskcd tasks vào queue...")
            for method, extra_args in maskcd_only.items():
                for shard_id in range(args.n_gpus):
                    task_queue.put((method, shard_id, extra_args))

        for _ in range(args.n_gpus - 1):
            task_queue.put(None)

        print("[start] GPU 0 tham gia worker pool...")
        worker(0, task_queue, **worker_kwargs)
        for w in side_workers:
            w.join()

    else:
        if maskcd_only:
            for method, extra_args in maskcd_only.items():
                for shard_id in range(args.n_gpus):
                    task_queue.put((method, shard_id, extra_args))
        for _ in range(args.n_gpus):
            task_queue.put(None)

        print(f"\n[start] {args.n_gpus} GPU chạy từ queue...")
        workers = [
            mp.Process(target=worker, args=(i, task_queue), kwargs=worker_kwargs)
            for i in range(args.n_gpus)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

    merge_shards(all_methods, outputs, args.n_gpus, args.n_samples)
    cache_path = build_cache(repo, outputs)
    run_chair(all_methods, outputs, repo, cache_path, args.n_samples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
