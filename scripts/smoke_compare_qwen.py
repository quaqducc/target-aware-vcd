#!/usr/bin/env python3
"""
Chạy 1 sample qua các Qwen-VL methods và in caption để so sánh.

Usage:
    python scripts/smoke_compare_qwen.py \
        --coco-images /workspace/coco/val2014 \
        [--repo       /workspace/repo] \
        [--only-methods regular,vcd,lgvcd,tavcd,icd]
        [--heads-json /workspace/outputs_qwen/qwen_image_heads.json]
        [--question-file /workspace/repo/eval_sets/n100/questions_100.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def run_method(name: str, extra_args: list[str],
               q_file: str, image_folder: str, repo: Path,
               tmp_dir: Path, model_path: str) -> str:
    out_file = tmp_dir / f"{name}.jsonl"
    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable, str(repo / "scripts/infer_qwen.py"),
        "--model-path",     model_path,
        "--image-folder",   image_folder,
        "--question-file",  q_file,
        "--answers-file",   str(out_file),
        "--max-new-tokens", "200",
        "--min-new-tokens", "30",
        "--greedy",
    ] + extra_args

    print(f"  Running {name}...", flush=True)
    result = subprocess.run(cmd, env=env, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        return f"[FAILED]\n{result.stderr[-800:]}"

    if not out_file.exists() or out_file.stat().st_size == 0:
        return "[FAILED — empty output]"

    line = out_file.read_text().splitlines()[0]
    return json.loads(line).get("text", "[no text key]")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-images",   required=True)
    parser.add_argument("--repo",          default=str(_REPO_ROOT))
    parser.add_argument("--model-path",    default="Qwen/Qwen-VL-Chat",
                        help="Local path hoặc HF model ID")
    parser.add_argument("--question-file", default=None)
    parser.add_argument("--only-methods",  default=None,
                        help="Comma-separated, e.g. regular,vcd,tavcd")
    parser.add_argument("--heads-json",    default=None,
                        help="Path tới qwen_image_heads.json cho maskcd")
    args = parser.parse_args()

    repo   = Path(args.repo).resolve()
    q_file = args.question_file or str(repo / "eval_sets/n100/questions_100.jsonl")

    ckpt = lambda p: str(repo / p)
    methods: dict[str, list[str]] = {
        "regular": [],
        "vcd":    ["--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1"],
        "lgvcd":  [
            "--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--mlp-checkpoint", ckpt("checkpoints/lgvcd/qwen/best.pt"),
            "--mlp-stats",      ckpt("checkpoints/lgvcd/qwen/feature_stats.json"),
            "--mlp-alpha-clip", "0.6",
        ],
        "tavcd":  [
            "--use-cd", "--cd-method", "tavcd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--tavcd-checkpoint", ckpt("checkpoints/tavcd/qwen/best.pt"),
        ],
        "icd":    ["--use-cd", "--cd-method", "icd", "--cd-alpha", "0.5"],
    }
    if args.heads_json and Path(args.heads_json).exists():
        methods["maskcd"] = [
            "--use-cd", "--cd-method", "maskcd", "--cd-alpha", "0.5",
            "--maskcd-heads", args.heads_json,
        ]
    else:
        print("(maskcd skipped — no heads JSON)\n")

    if args.only_methods:
        only = [m.strip() for m in args.only_methods.split(",")]
        methods = {k: v for k, v in methods.items() if k in only}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir   = Path(tmp)
        questions = [json.loads(l) for l in Path(q_file).read_text().splitlines() if l.strip()]
        one_q     = tmp_dir / "one.jsonl"
        one_q.write_text(json.dumps(questions[0]) + "\n")

        print(f"Image : {questions[0]['image']}")
        print(f"Prompt: {questions[0]['text'][:80]}...\n")

        results: dict[str, str] = {}
        for name, extra in methods.items():
            results[name] = run_method(name, extra, str(one_q),
                                       args.coco_images, repo, tmp_dir,
                                       args.model_path)

    print("\n" + "=" * 70)
    print("SMOKE COMPARISON — 1 sample (Qwen-VL-Chat)")
    print("=" * 70)
    for name, caption in results.items():
        print(f"\n[{name.upper()}]")
        print(caption)
    print("\n" + "=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
