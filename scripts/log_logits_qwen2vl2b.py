#!/usr/bin/env python3
"""Qwen2-VL-2B-Instruct logit logging — sinh training data cho LGVCD controller.

Chạy VCD manual decode loop, ghi per-step logits (pos_topk aligned + neg_topk aligned)
vào JSONL tương thích với build_dataset.py / iter_logit_samples_from_zips.

Output format (2 loại dòng, tương thích với analysis/lib/logit_iter.py):
  {"sample_start": true, "question_id": N}          ← header mỗi sample
  {"step": N, "chosen_token_id": K, "pos_topk": {...}, "neg_topk": {...}}  ← mỗi bước

neg_topk["token_ids"] == pos_topk["token_ids"]  (neg logits tại cùng vị trí pos)

Usage:
    # Kaggle / vast.ai
    python scripts/log_logits_qwen2vl2b.py \\
        --image-dir /workspace/coco/train2014 \\
        --question-file data/qwen2vl2b/train_questions.jsonl \\
        --out-file data/qwen2vl2b/logits_part_001.jsonl \\
        --topk 50 --max-new-tokens 200 --max-samples 5000

    # Sau đó zip lại:
    zip data/qwen2vl2b/logits_part_001.zip data/qwen2vl2b/logits_part_001.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import torch
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger(__name__)


# ── Noise ─────────────────────────────────────────────────────────────────────

def _add_diffusion_noise(t: torch.Tensor, noise_step: int) -> torch.Tensor:
    betas = torch.linspace(-6, 6, 1000)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas_prod = torch.cumprod(1 - betas, dim=0)
    a = torch.sqrt(alphas_prod[noise_step])
    b = torch.sqrt(1 - alphas_prod[noise_step])
    return a * t.clone() + b * torch.randn_like(t)


# ── Load model ─────────────────────────────────────────────────────────────────

def load_model(model_path: str, device_map: str = "auto"):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        raise ImportError("pip install qwen-vl-utils")

    log.info("Loading %s ...", model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map=device_map,
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    device = next(model.parameters()).device
    log.info("Loaded. device=%s", device)
    return model, processor, process_vision_info, device


# ── Build inputs ───────────────────────────────────────────────────────────────

def _make_inputs(processor, pvi_fn, image_path: str, question: str, device):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text",  "text": question},
    ]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, _ = pvi_fn(msgs)
    return processor(text=[text], images=img_in, return_tensors="pt", padding=True).to(device)


# ── Decode loop ────────────────────────────────────────────────────────────────

def _log_sample(
    model,
    pos_inputs: dict,
    neg_inputs: dict,
    qid: int,
    topk: int,
    max_new_tokens: int,
    device: torch.device,
    fout,
) -> None:
    # Sample header
    fout.write(json.dumps({"sample_start": True, "question_id": int(qid)},
                           ensure_ascii=False) + "\n")

    eos_id = model.config.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]

    # Prefill pos branch
    with torch.no_grad():
        out_p = model(**pos_inputs, use_cache=True)
    past_p = out_p.past_key_values
    pl = out_p.logits[:, -1, :].float()  # [1, vocab]

    # Prefill neg branch
    with torch.no_grad():
        out_n = model(**neg_inputs, use_cache=True)
    past_n = out_n.past_key_values
    nl = out_n.logits[:, -1, :].float()

    k = min(topk, pl.size(-1))

    for step in range(max_new_tokens):
        # Top-k of pos
        pos_vals, pos_ids = torch.topk(pl[0], k)        # sorted descending
        # neg logits at same token positions as pos top-k
        neg_at_pos = nl[0][pos_ids]

        # VCD logits (for choosing next token)
        cd = (1.0 + 0.5) * pl[0] - 0.5 * nl[0]
        # APC: keep only tokens where pl >= log(0.1) + max(pl)
        cutoff = math.log(0.1) + float(pl[0].max())
        cd = torch.where(pl[0] >= cutoff, cd, torch.full_like(cd, float("-inf")))
        next_id = int(cd.argmax().item())

        # Write step record
        rec = {
            "step": step,
            "chosen_token_id": next_id,
            "pos_topk": {
                "token_ids": pos_ids.cpu().tolist(),
                "logits":    pos_vals.cpu().tolist(),
            },
            "neg_topk": {
                "token_ids": pos_ids.cpu().tolist(),    # same positions as pos
                "logits":    neg_at_pos.cpu().tolist(), # neg logits aligned to pos
            },
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if next_id == eos_id:
            break

        # Advance both branches one step
        tok = torch.tensor([[next_id]], device=device)
        with torch.no_grad():
            op = model(input_ids=tok, past_key_values=past_p, use_cache=True)
        pl = op.logits[:, -1, :].float()
        past_p = op.past_key_values

        with torch.no_grad():
            on = model(input_ids=tok, past_key_values=past_n, use_cache=True)
        nl = on.logits[:, -1, :].float()
        past_n = on.past_key_values


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    p = argparse.ArgumentParser(
        description="Qwen2-VL-2B logit logging for LGVCD training data generation"
    )
    p.add_argument("--model-path", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--question-file", type=Path, required=True,
                   help="JSONL: {question_id, image, text}")
    p.add_argument("--out-file", type=Path, required=True,
                   help="Output JSONL (name phải có 'part' để tương thích build_dataset.py)")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)

    # Validate output filename has "part" for build_dataset.py compatibility
    if "part" not in args.out_file.name:
        log.warning(
            "out-file name '%s' does not contain 'part' — "
            "build_dataset.py will not find it inside the zip. "
            "Rename to e.g. 'qwen2vl2b_logits_part_001.jsonl'",
            args.out_file.name
        )

    # Resume: collect already-done question_ids
    done_ids: set[int] = set()
    if args.out_file.is_file():
        with open(args.out_file, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line.strip()) if line.strip() else {}
                if obj.get("sample_start"):
                    done_ids.add(int(obj["question_id"]))
        log.info("Resume: %d samples already done in %s", len(done_ids), args.out_file)

    questions = [json.loads(l) for l in open(args.question_file, encoding="utf-8") if l.strip()]
    if args.max_samples:
        questions = questions[:args.max_samples]
    remaining = [q for q in questions if q["question_id"] not in done_ids]
    log.info("Questions: %d total, %d remaining", len(questions), len(remaining))

    if not remaining:
        log.info("All done.")
        return

    model, processor, pvi_fn, device = load_model(args.model_path, args.device_map)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "a", encoding="utf-8") as fout:
        for sample in tqdm(remaining, desc="log_logits", ncols=90):
            qid = int(sample["question_id"])
            image_path = str(args.image_dir / sample["image"])
            question = sample.get("text", "Describe the image in detail.")

            try:
                pos_inputs = _make_inputs(processor, pvi_fn, image_path, question, device)
                neg_pv = _add_diffusion_noise(
                    pos_inputs["pixel_values"].float(), args.noise_step
                ).to(dtype=pos_inputs["pixel_values"].dtype, device=device)
                neg_inputs = {k: (neg_pv if k == "pixel_values" else v)
                              for k, v in pos_inputs.items()}

                _log_sample(model, pos_inputs, neg_inputs, qid,
                             args.topk, args.max_new_tokens, device, fout)
                fout.flush()
            except Exception as e:
                log.warning("question_id=%s error: %s", qid, e)
                continue

    log.info("Done. Output: %s", args.out_file)
    log.info("")
    log.info("Next steps:")
    log.info("  1. Zip output:")
    log.info("     cd %s && zip %s.zip %s",
             args.out_file.parent, args.out_file.stem, args.out_file.name)
    log.info("  2. Build dataset:")
    log.info("     python scripts/build_dataset.py \\")
    log.info("       --zips-dir %s \\", args.out_file.parent)
    log.info("       --zip-glob '%s.zip' \\", args.out_file.stem)
    log.info("       --labels data/qwen2vl2b/labels.parquet \\")
    log.info("       --out-dir data/qwen2vl2b")
    log.info("  3. Train:")
    log.info("     python scripts/train_lgvcd.py \\")
    log.info("       --dataset data/qwen2vl2b/dataset.parquet \\")
    log.info("       --out-ckpt checkpoints/lgvcd/qwen2vl2b/best.pt")


if __name__ == "__main__":
    main()
