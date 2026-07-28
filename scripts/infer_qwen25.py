#!/usr/bin/env python3
"""
Qwen2.5-VL inference với VCD / LGVCD / ICD.

Dùng standard HuggingFace generation + VCDLogitsProcessor thay vì patch greedy_search.

Examples:
    # Regular
    python scripts/infer_qwen25.py \\
        --model-path Qwen/Qwen2.5-VL-3B-Instruct \\
        --image-folder /workspace/chair_eval/val2014 \\
        --question-file /workspace/chair_eval/eval_sets/n500/questions_500.jsonl \\
        --answers-file outputs/qwen25_regular_500.jsonl \\
        --max-new-tokens 200 --min-new-tokens 30 --greedy

    # VCD
    python scripts/infer_qwen25.py ... \\
        --use-cd --cd-alpha 0.5 --cd-beta 0.1

    # LGVCD
    python scripts/infer_qwen25.py ... \\
        --use-cd --cd-alpha 0.5 --cd-beta 0.1 \\
        --mlp-checkpoint checkpoints/lgvcd/qwen25/best.pt \\
        --mlp-stats      checkpoints/lgvcd/qwen25/feature_stats.json \\
        --mlp-alpha-clip 0.6
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import BitsAndBytesConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.image_paths import resolve_mscoco_image_path
from vcd_core.noise import add_diffusion_noise
from vcd_core.decode_utils import is_degenerate_caption, sanitize_caption, strip_instruction_echo

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LGVCD controller shim — holds state needed by VCDLogitsProcessor
# ---------------------------------------------------------------------------

class _LGVCDState:
    def __init__(self, model: torch.nn.Module, z_columns: list, stats: dict,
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
    import json as _json
    runtime, z_columns = load_checkpoint(str(ckpt_path), device=device,
                                          alpha_clip=alpha_clip)
    stats = _json.loads(Path(stats_path).read_text())
    return _LGVCDState(runtime, z_columns, stats, max_steps_hint, alpha_clip)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str, load_in_4bit: bool, device_map: str = "auto") -> tuple:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        raise ImportError("pip install qwen-vl-utils")

    load_kwargs: dict = dict(device_map=device_map, torch_dtype=torch.float16)
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

    log.info("Loading %s ...", model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor, process_vision_info


# ---------------------------------------------------------------------------
# Build inputs for one sample
# ---------------------------------------------------------------------------

@dataclass
class SampleSpec:
    image_path: str
    question: str
    device: torch.device


def _build_inputs(processor, process_vision_info, spec: SampleSpec,
                  noise_step: int | None = None):
    """Return (pos_inputs, neg_pixel_values_or_None) on device."""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": spec.image_path},
            {"type": "text",  "text": spec.question},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        return_tensors="pt",
        padding=True,
    ).to(spec.device)

    neg_pixel_values = None
    if noise_step is not None:
        pv = inputs["pixel_values"]
        neg_pixel_values = add_diffusion_noise(pv.float(), noise_step).to(
            dtype=pv.dtype, device=pv.device
        )

    return inputs, neg_pixel_values


def _build_neg_inputs(pos_inputs: dict, neg_pixel_values: torch.Tensor) -> dict:
    """Swap pixel_values để tạo negative branch input dict."""
    return {k: (neg_pixel_values if k == "pixel_values" else v)
            for k, v in pos_inputs.items()}


# ---------------------------------------------------------------------------
# ICD negative branch
# ---------------------------------------------------------------------------

def _build_icd_neg_inputs(processor, process_vision_info, spec: SampleSpec, prefix: str) -> dict:
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": spec.image_path},
            {"type": "text",  "text": prefix + spec.question},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    return processor(text=[text], images=image_inputs,
                     return_tensors="pt", padding=True).to(spec.device)


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def eval_model(args: argparse.Namespace) -> None:
    from transformers.generation.logits_process import LogitsProcessorList
    from vcd_core.vcd_logits_processor import VCDLogitsProcessor

    model, processor, process_vision_info = load_model(
        args.model_path,
        load_in_4bit=args.load_in_4bit,
    )
    device = next(model.parameters()).device

    # Load questions
    questions = []
    with open(args.question_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    if args.max_samples:
        questions = questions[: args.max_samples]

    # LGVCD state (loaded once)
    lgvcd_state = None
    if args.use_cd and args.mlp_checkpoint:
        mlp_device = args.mlp_device or ("cuda" if torch.cuda.is_available() else "cpu")
        lgvcd_state = _load_lgvcd_state(
            _REPO_ROOT / args.mlp_checkpoint,
            _REPO_ROOT / args.mlp_stats,
            device=mlp_device,
            max_steps_hint=args.max_new_tokens,
            alpha_clip=args.mlp_alpha_clip,
        )
        log.info("LGVCD checkpoint loaded: %s", args.mlp_checkpoint)

    out_path = Path(args.answers_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout:
        for sample in tqdm(questions):
            qid   = sample["question_id"]
            fname = sample["image"]
            question = sample["text"]

            image_path = str(resolve_mscoco_image_path(args.image_folder, fname))

            try:
                noise_step = args.noise_step if (args.use_cd and
                             args.cd_method in ("vcd", "lgvcd")) else None

                spec = SampleSpec(image_path=image_path, question=question, device=device)
                pos_inputs, neg_pv = _build_inputs(
                    processor, process_vision_info, spec, noise_step,
                )
            except Exception as e:
                log.warning("question_id=%s image error: %s", qid, e)
                continue

            # Build LogitsProcessorList
            logits_processors = LogitsProcessorList()
            if args.use_cd:
                if args.cd_method in ("vcd", "lgvcd"):
                    neg_inputs = _build_neg_inputs(pos_inputs, neg_pv)
                    ctrl = None
                    if args.cd_method == "lgvcd" and lgvcd_state is not None:
                        lgvcd_state.reset()
                        ctrl = lgvcd_state
                    logits_processors.append(VCDLogitsProcessor(
                        model=model,
                        neg_inputs=neg_inputs,
                        cd_alpha=args.cd_alpha,
                        cd_beta=args.cd_beta,
                        alpha_controller=ctrl,
                        topk=args.mlp_topk,
                        greedy=args.greedy,
                    ))
                elif args.cd_method == "icd":
                    neg_inputs = _build_icd_neg_inputs(
                        processor, process_vision_info, spec, args.icd_prefix,
                    )
                    logits_processors.append(VCDLogitsProcessor(
                        model=model,
                        neg_inputs=neg_inputs,
                        cd_alpha=args.cd_alpha,
                        cd_beta=args.cd_beta,
                        greedy=args.greedy,
                    ))

            gen_kwargs: dict = dict(
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size or 0,
                logits_processor=logits_processors if logits_processors else None,
            )
            if args.greedy:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p

            with torch.inference_mode():
                output_ids = model.generate(**pos_inputs, **gen_kwargs)

            # Decode only new tokens
            prompt_len = pos_inputs["input_ids"].shape[1]
            new_ids = output_ids[0][prompt_len:]
            caption = processor.decode(new_ids, skip_special_tokens=True).strip()
            caption = sanitize_caption(caption)

            if is_degenerate_caption(caption):
                log.warning("question_id=%s degenerate output (no_alnum), "
                             "new_tokens=%d", qid, len(new_ids))

            record = {
                "question_id": qid,
                "prompt": question,
                "text": caption,
                "model_id": Path(args.model_path).name,
                "image": fname,
                "metadata": {},
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen2.5-VL inference with VCD/LGVCD")
    p.add_argument("--model-path", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--image-folder", required=True)
    p.add_argument("--question-file", required=True)
    p.add_argument("--answers-file",  required=True)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--min-new-tokens", type=int, default=30)
    p.add_argument("--max-samples",    type=int, default=None)
    p.add_argument("--temperature",    type=float, default=0.2)
    p.add_argument("--top-p",          type=float, default=0.9)
    p.add_argument("--greedy",         action="store_true", default=False)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--load-in-4bit",   action="store_true", default=False,
                   help="4-bit NF4 quantization (khuyên dùng trên P100/T4)")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--use-cd",    action="store_true", default=False)
    p.add_argument("--cd-method", choices=["vcd", "lgvcd", "icd"], default="vcd")
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--cd-alpha",   type=float, default=0.5)
    p.add_argument("--cd-beta",    type=float, default=0.1)
    p.add_argument("--icd-prefix", type=str,
                   default="Please describe the image inaccurately with incorrect object names. ")

    p.add_argument("--mlp-checkpoint", type=str, default=None)
    p.add_argument("--mlp-stats",      type=str, default="data/feature_stats.json")
    p.add_argument("--mlp-device",     type=str, default=None)
    p.add_argument("--mlp-topk",       type=int, default=50)
    p.add_argument("--mlp-alpha-clip", type=float, default=0.6)
    return p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args()
    if args.cd_method == "lgvcd" and not args.mlp_checkpoint:
        parser.error("--cd-method lgvcd requires --mlp-checkpoint")
    torch.manual_seed(args.seed)
    eval_model(args)
