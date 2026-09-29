#!/usr/bin/env python3
"""Qwen2-VL-2B-Instruct inference — Regular / VCD / LGVCD / ICD.

Usage:
    # All methods in one shot
    python scripts/infer_qwen2vl2b.py --method all --image-dir /workspace/coco/val2014

    # Single method
    python scripts/infer_qwen2vl2b.py --method vcd --image-dir /workspace/coco/val2014

    # LGVCD với checkpoint
    python scripts/infer_qwen2vl2b.py --method lgvcd \\
        --lgvcd-ckpt checkpoints/lgvcd/qwen2vl2b/best.pt \\
        --lgvcd-stats checkpoints/lgvcd/qwen2vl2b/feature_stats.json \\
        --image-dir /workspace/coco/val2014
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

log = logging.getLogger(__name__)


# ── Model ──────────────────────────────────────────────────────────────────────

def load_model(model_path: str, device_map: str = "auto", load_in_4bit: bool = False):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        raise ImportError("pip install qwen-vl-utils")

    load_kw: dict = dict(device_map=device_map, torch_dtype=torch.float16)
    if load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4",
        )

    log.info("Loading %s ...", model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **load_kw).eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    device = next(model.parameters()).device
    log.info("Loaded. device=%s", device)
    return model, processor, process_vision_info, device


# ── Input builders ─────────────────────────────────────────────────────────────

def _build_pos_inputs(processor, process_vision_info, image_path: str,
                      question: str, device: torch.device) -> tuple:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text",  "text": question},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs,
                       return_tensors="pt", padding=True).to(device)
    return inputs


def _build_icd_neg_inputs(processor, process_vision_info, image_path: str,
                           question: str, prefix: str, device: torch.device) -> dict:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text",  "text": prefix + question},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    return processor(text=[text], images=image_inputs,
                     return_tensors="pt", padding=True).to(device)


# ── LGVCD state ────────────────────────────────────────────────────────────────

class _LGVCDState:
    """Wrapper cho runtime LGVCD controller — interface với VCDLogitsProcessor."""
    def __init__(self, model, z_columns: list, stats: dict,
                 max_steps_hint: int, alpha_clip: float) -> None:
        self.model = model
        self.z_columns = z_columns
        self.stats = stats
        self.max_steps_hint = max_steps_hint
        self.alpha_clip = alpha_clip
        self.prior_delta_h: list[float] = []
        self.prior_kl: list[float] = []

    def reset(self) -> None:
        self.prior_delta_h = []
        self.prior_kl = []


def _load_lgvcd_state(ckpt_path: Path, stats_path: Path, device: str,
                      max_steps_hint: int, alpha_clip: float) -> _LGVCDState:
    from methods.lgvcd.model import load_checkpoint
    runtime, z_columns = load_checkpoint(str(ckpt_path), device=device, alpha_clip=alpha_clip)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return _LGVCDState(runtime, z_columns, stats, max_steps_hint, alpha_clip)


# ── Noise helper ───────────────────────────────────────────────────────────────

def _add_noise(pixel_values: torch.Tensor, noise_step: int) -> torch.Tensor:
    from vcd_core.noise import add_diffusion_noise
    return add_diffusion_noise(pixel_values.float(), noise_step).to(pixel_values.dtype)


# ── Main inference loop ────────────────────────────────────────────────────────

def run_method(
    method: str,
    questions: list[dict],
    image_dir: Path,
    out_path: Path,
    *,
    model,
    processor,
    process_vision_info,
    device: torch.device,
    lgvcd_state: Optional[_LGVCDState] = None,
    noise_step: int = 500,
    cd_alpha: float = 0.5,
    cd_beta: float = 0.1,
    sid_suppress_ratio: float = 0.5,
    max_new_tokens: int = 256,
    min_new_tokens: int = 1,
    greedy: bool = True,
    repetition_penalty: float = 1.1,
    no_repeat_ngram_size: int = 3,
    icd_prefix: str = "Please describe the image inaccurately with incorrect object names. ",
) -> None:
    from transformers.generation.logits_process import LogitsProcessorList
    from vcd_core.vcd_logits_processor import VCDLogitsProcessor
    from vcd_core.sid_processor import SIDLogitsProcessor

    # Auto-resume
    done_ids: set[int] = set()
    if out_path.is_file():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(int(json.loads(line)["question_id"]))
                except (KeyError, ValueError):
                    pass
    remaining = [q for q in questions if q["question_id"] not in done_ids]
    if not remaining:
        log.info("[%s] all %d done — skipping.", method, len(questions))
        return
    log.info("[%s] %d samples (done=%d) ...", method, len(remaining), len(done_ids))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = open(out_path, "a", encoding="utf-8")
    try:
        for sample in tqdm(remaining, desc=method, ncols=90):
            qid = int(sample["question_id"])
            image_path = str(image_dir / sample["image"])
            question = sample.get("text", "Describe the image in detail.")

            try:
                pos_inputs = _build_pos_inputs(
                    processor, process_vision_info, image_path, question, device
                )
            except Exception as e:
                log.warning("question_id=%s image error: %s", qid, e)
                continue

            logits_processors = LogitsProcessorList()
            if method in ("vcd", "lgvcd"):
                noisy_pv = _add_noise(pos_inputs["pixel_values"], noise_step)
                neg_inputs = {k: (noisy_pv if k == "pixel_values" else v)
                              for k, v in pos_inputs.items()}
                ctrl = None
                if method == "lgvcd" and lgvcd_state is not None:
                    lgvcd_state.reset()
                    ctrl = lgvcd_state
                logits_processors.append(VCDLogitsProcessor(
                    model=model, neg_inputs=neg_inputs,
                    cd_alpha=cd_alpha, cd_beta=cd_beta,
                    alpha_controller=ctrl, topk=50, greedy=greedy,
                ))
            elif method == "icd":
                neg_inputs = _build_icd_neg_inputs(
                    processor, process_vision_info, image_path, question, icd_prefix, device
                )
                logits_processors.append(VCDLogitsProcessor(
                    model=model, neg_inputs=neg_inputs,
                    cd_alpha=cd_alpha, cd_beta=cd_beta, greedy=greedy,
                ))
            elif method == "sid":
                # SIDLogitsProcessor chạy 1 extra forward để capture merged embeddings,
                # tính neg_embeds (suppress vision tokens quan trọng nhất),
                # rồi dùng làm negative branch trong contrastive decoding.
                logits_processors.append(SIDLogitsProcessor(
                    model=model,
                    pos_inputs=pos_inputs,
                    suppress_ratio=sid_suppress_ratio,
                    cd_alpha=cd_alpha,
                    cd_beta=cd_beta,
                ))

            gen_kwargs: dict = dict(
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                logits_processor=logits_processors if logits_processors else None,
            )
            if greedy:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = 0.2
                gen_kwargs["top_p"] = 0.9

            with torch.inference_mode():
                output_ids = model.generate(**pos_inputs, **gen_kwargs)

            prompt_len = pos_inputs["input_ids"].shape[1]
            new_ids = output_ids[0][prompt_len:]
            caption = processor.decode(new_ids, skip_special_tokens=True).strip()

            fout.write(json.dumps({"question_id": qid, "text": caption},
                                   ensure_ascii=False) + "\n")
            fout.flush()
    finally:
        fout.close()
    log.info("[%s] done → %s", method, out_path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    p = argparse.ArgumentParser(description="Qwen2-VL-2B-Instruct inference for CHAIR eval")
    p.add_argument("--method", choices=METHODS_ALL + ["all"], default="all")
    p.add_argument("--model-path", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--question-file", type=Path,
                   default=_ROOT / "eval_sets/n500/questions_500.jsonl")
    p.add_argument("--out-dir", type=Path, default=_ROOT / "results/qwen2vl2b")
    p.add_argument("--lgvcd-ckpt", type=Path,
                   default=_ROOT / "checkpoints/lgvcd/qwen2vl2b/best.pt")
    p.add_argument("--lgvcd-stats", type=Path,
                   default=_ROOT / "checkpoints/lgvcd/qwen2vl2b/feature_stats.json")
    p.add_argument("--lgvcd-alpha-clip", type=float, default=None)
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--cd-alpha", type=float, default=0.5)
    p.add_argument("--cd-beta", type=float, default=0.1)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--min-new-tokens", type=int, default=1)
    p.add_argument("--greedy", action="store_true", default=True)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--icd-prefix", type=str,
                   default="Please describe the image inaccurately with incorrect object names. ")
    p.add_argument("--sid-suppress-ratio", type=float, default=0.5,
                   help="SID: tỷ lệ vision tokens bị suppress (default 0.5 = top-50%%)")
    p.add_argument("--load-in-4bit", action="store_true", default=False)
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = METHODS_ALL if args.method == "all" else [args.method]

    questions = [json.loads(l) for l in open(args.question_file, encoding="utf-8") if l.strip()]
    log.info("Questions: %d from %s", len(questions), args.question_file.name)

    model, processor, process_vision_info, device = load_model(
        args.model_path, device_map=args.device_map, load_in_4bit=args.load_in_4bit
    )

    lgvcd_state = None
    if "lgvcd" in methods:
        if args.lgvcd_ckpt.is_file() and args.lgvcd_stats.is_file():
            mlp_device = "cuda" if torch.cuda.is_available() else "cpu"
            lgvcd_state = _load_lgvcd_state(
                args.lgvcd_ckpt, args.lgvcd_stats,
                device=mlp_device, max_steps_hint=args.max_new_tokens,
                alpha_clip=args.lgvcd_alpha_clip,
            )
            log.info("LGVCD loaded: %s  z_columns=%d", args.lgvcd_ckpt.name,
                     len(lgvcd_state.z_columns))
        else:
            log.warning("LGVCD checkpoint not found → skipping lgvcd")
            methods = [m for m in methods if m != "lgvcd"]

    for method in methods:
        out_path = args.out_dir / f"{method}.jsonl"
        run_method(
            method, questions, args.image_dir, out_path,
            model=model, processor=processor, process_vision_info=process_vision_info,
            device=device, lgvcd_state=lgvcd_state,
            noise_step=args.noise_step, cd_alpha=args.cd_alpha, cd_beta=args.cd_beta,
            sid_suppress_ratio=args.sid_suppress_ratio,
            max_new_tokens=args.max_new_tokens, min_new_tokens=args.min_new_tokens,
            greedy=args.greedy, repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size, icd_prefix=args.icd_prefix,
        )

    log.info("All done. Results in: %s", args.out_dir)


if __name__ == "__main__":
    main()
