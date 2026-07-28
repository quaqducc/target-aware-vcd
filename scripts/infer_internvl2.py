#!/usr/bin/env python3
"""
InternVL2-2B inference với VCD / LGVCD / ICD / TAVCD.

Dùng VCDLogitsProcessor (standard HF approach, không patch greedy_search).
Requires: pip install timm einops

Examples:
    # Regular
    python scripts/infer_internvl2.py \\
        --model-path OpenGVLab/InternVL2-2B \\
        --image-folder /data/coco/val2014 \\
        --question-file eval_sets/n500/questions_500.jsonl \\
        --answers-file outputs/internvl2_regular_500.jsonl \\
        --max-new-tokens 200 --min-new-tokens 30 --greedy

    # VCD
    python scripts/infer_internvl2.py ... \\
        --use-cd --cd-method vcd --cd-alpha 0.5 --cd-beta 0.1

    # LGVCD
    python scripts/infer_internvl2.py ... \\
        --use-cd --cd-method lgvcd \\
        --mlp-checkpoint checkpoints/lgvcd/qwen/best.pt \\
        --mlp-stats      checkpoints/lgvcd/qwen/feature_stats.json \\
        --mlp-alpha-clip 0.6

    # ICD
    python scripts/infer_internvl2.py ... \\
        --use-cd --cd-method icd --cd-alpha 0.5 --cd-beta 0.1

    # TAVCD
    python scripts/infer_internvl2.py ... \\
        --use-cd --cd-method tavcd \\
        --tavcd-checkpoint checkpoints/tavcd/qwen/best.pt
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
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from transformers import BitsAndBytesConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.image_paths import resolve_mscoco_image_path
from vcd_core.noise import add_diffusion_noise
from vcd_core.decode_utils import is_degenerate_caption, sanitize_caption

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# InternVL2 image loading (dynamic tiling, IMAGENET normalisation)
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)
_TILE_SIZE     = 448


def _build_transform() -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((_TILE_SIZE, _TILE_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def _find_closest_aspect_ratio(aspect_ratio: float, target_ratios: list, width: int, height: int) -> tuple:
    best_diff = float("inf")
    best = (1, 1)
    area = width * height
    for r in target_ratios:
        diff = abs(aspect_ratio - r[0] / r[1])
        if diff < best_diff:
            best_diff = diff
            best = r
        elif diff == best_diff and area > 0.5 * _TILE_SIZE * _TILE_SIZE * r[0] * r[1]:
            best = r
    return best


def _dynamic_preprocess(image: Image.Image, max_num: int = 6) -> list[Image.Image]:
    w, h = image.size
    aspect_ratio = w / h
    target_ratios = sorted(
        {(i, j)
         for n in range(1, max_num + 1)
         for i in range(1, n + 1)
         for j in range(1, n + 1)
         if 1 <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )
    rar = _find_closest_aspect_ratio(aspect_ratio, target_ratios, w, h)
    target_w = _TILE_SIZE * rar[0]
    target_h = _TILE_SIZE * rar[1]
    resized = image.resize((target_w, target_h))
    tiles = []
    for i in range(rar[0] * rar[1]):
        box = (
            (i % rar[0]) * _TILE_SIZE,
            (i // rar[0]) * _TILE_SIZE,
            ((i % rar[0]) + 1) * _TILE_SIZE,
            ((i // rar[0]) + 1) * _TILE_SIZE,
        )
        tiles.append(resized.crop(box))
    # thumbnail appended when more than one tile
    if len(tiles) != 1:
        tiles.append(image.resize((_TILE_SIZE, _TILE_SIZE)))
    return tiles


_transform = _build_transform()


def load_internvl_image(image_path: str, max_num: int = 6) -> torch.Tensor:
    """Return [num_tiles, 3, 448, 448] float32 tensor (IMAGENET-normalised)."""
    img = Image.open(image_path).convert("RGB")
    tiles = _dynamic_preprocess(img, max_num=max_num)
    return torch.stack([_transform(t) for t in tiles])


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str, load_in_4bit: bool, device_map: str = "auto") -> tuple:
    from transformers import AutoModel, AutoTokenizer

    load_kwargs: dict = dict(
        device_map=device_map,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        use_flash_attn=False,
    )
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

    log.info("Loading %s ...", model_path)
    model = AutoModel.from_pretrained(model_path, **load_kwargs)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False
    )
    # Required: map <IMG_CONTEXT> → integer token ID for the model to replace correctly
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    return model, tokenizer


# ---------------------------------------------------------------------------
# Build inputs for one sample
# ---------------------------------------------------------------------------

def _make_prompt(question: str, num_image_token: int, num_tiles: int) -> str:
    img_context = "<IMG_CONTEXT>" * num_image_token * num_tiles
    img_str = f"<img>{img_context}</img>"
    return f"<|im_start|>user\n{img_str}\n{question}<|im_end|><|im_start|>assistant\n"


@dataclass
class SampleSpec:
    image_path: str
    question: str
    device: torch.device


def _build_inputs(
    tokenizer,
    spec: SampleSpec,
    num_image_token: int,
    max_tiles: int = 6,
    noise_step: int | None = None,
) -> tuple[dict, torch.Tensor | None]:
    """Return (pos_inputs, neg_pixel_values_or_None)."""
    pixel_values = load_internvl_image(spec.image_path, max_num=max_tiles).to(
        spec.device, dtype=torch.float16
    )
    num_tiles = pixel_values.shape[0]
    prompt = _make_prompt(spec.question, num_image_token, num_tiles)
    enc = tokenizer(prompt, return_tensors="pt")

    pos_inputs = {
        "pixel_values": pixel_values,
        "input_ids": enc.input_ids.to(spec.device),
        "attention_mask": enc.attention_mask.to(spec.device),
    }

    neg_pv = None
    if noise_step is not None:
        neg_pv = add_diffusion_noise(pixel_values.float(), noise_step).to(
            dtype=pixel_values.dtype, device=spec.device
        )

    return pos_inputs, neg_pv


def _build_neg_inputs(pos_inputs: dict, neg_pixel_values: torch.Tensor) -> dict:
    num_tiles = neg_pixel_values.shape[0]
    device = neg_pixel_values.device
    d = {k: (neg_pixel_values if k == "pixel_values" else v)
         for k, v in pos_inputs.items()}
    d["image_flags"] = torch.ones(num_tiles, 1, dtype=torch.long, device=device)
    return d


def _build_icd_neg_inputs(
    tokenizer,
    spec: SampleSpec,
    prefix: str,
    num_image_token: int,
    max_tiles: int = 6,
) -> dict:
    pixel_values = load_internvl_image(spec.image_path, max_num=max_tiles).to(
        spec.device, dtype=torch.float16
    )
    num_tiles = pixel_values.shape[0]
    prompt = _make_prompt(prefix + spec.question, num_image_token, num_tiles)
    enc = tokenizer(prompt, return_tensors="pt")
    return {
        "pixel_values": pixel_values,
        "input_ids": enc.input_ids.to(spec.device),
        "attention_mask": enc.attention_mask.to(spec.device),
        "image_flags": torch.ones(num_tiles, 1, dtype=torch.long, device=spec.device),
    }  # image_flags needed for direct forward() call in VCDLogitsProcessor


# ---------------------------------------------------------------------------
# Output decoding
# ---------------------------------------------------------------------------

def _decode_output(out_ids: torch.Tensor, tokenizer, prompt_len: int) -> str:
    """InternVL2 may return new tokens only (inputs_embeds path) or full sequence."""
    ids = out_ids[0]
    if ids.shape[0] > prompt_len:
        ids = ids[prompt_len:]
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

_ICD_DISTORT_PREFIX = (
    "Please describe the image inaccurately with incorrect object names. "
)


def eval_model(args: argparse.Namespace) -> None:
    from transformers.generation.logits_process import LogitsProcessorList
    from vcd_core.vcd_logits_processor import VCDLogitsProcessor

    model, tokenizer = load_model(args.model_path, load_in_4bit=args.load_in_4bit)
    device = next(model.parameters()).device
    num_image_token = int(model.num_image_token)

    questions = []
    with open(args.question_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    if args.max_samples:
        questions = questions[: args.max_samples]

    # LGVCD controller (loaded once, begin_sample() per image)
    lgvcd_ctrl = None
    if args.use_cd and args.cd_method == "lgvcd":
        from methods.lgvcd.controller import build_controller
        mlp_device = args.mlp_device or ("cuda" if torch.cuda.is_available() else "cpu")
        lgvcd_ctrl = build_controller(
            str(_REPO_ROOT / args.mlp_checkpoint),
            str(_REPO_ROOT / args.mlp_stats),
            device=mlp_device,
            topk=args.mlp_topk,
            max_steps_hint=args.max_new_tokens,
            alpha_clip=args.mlp_alpha_clip,
        )
        log.info("LGVCD checkpoint loaded: %s", args.mlp_checkpoint)

    # TAVCD controller (loaded once, begin_sample() per image)
    tavcd_ctrl = None
    if args.use_cd and args.cd_method == "tavcd":
        from methods.tavcd.controller import TavcdController
        tavcd_ctrl = TavcdController(
            str(_REPO_ROOT / args.tavcd_checkpoint),
            topk=args.tavcd_topk,
            alpha_base=args.cd_alpha,
        )
        log.info("TAVCD checkpoint loaded: %s", args.tavcd_checkpoint)

    out_path = Path(args.answers_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout:
        for sample in tqdm(questions):
            qid      = sample["question_id"]
            fname    = sample["image"]
            question = sample["text"]

            image_path = str(resolve_mscoco_image_path(args.image_folder, fname))

            try:
                noise_step = (
                    args.noise_step
                    if args.use_cd and args.cd_method in ("vcd", "lgvcd", "tavcd")
                    else None
                )
                spec = SampleSpec(image_path=image_path, question=question, device=device)
                pos_inputs, neg_pv = _build_inputs(
                    tokenizer, spec,
                    num_image_token, max_tiles=args.max_tiles, noise_step=noise_step,
                )
            except Exception as e:
                log.warning("question_id=%s image error: %s", qid, e)
                continue

            prompt_len = pos_inputs["input_ids"].shape[1]

            logits_processors = LogitsProcessorList()
            if args.use_cd:
                if args.cd_method in ("vcd", "lgvcd", "tavcd"):
                    neg_inputs = _build_neg_inputs(pos_inputs, neg_pv)
                    alpha_controller = None
                    if args.cd_method == "lgvcd" and lgvcd_ctrl is not None:
                        lgvcd_ctrl.begin_sample(max_steps_hint=args.max_new_tokens)
                        alpha_controller = lgvcd_ctrl
                    elif args.cd_method == "tavcd" and tavcd_ctrl is not None:
                        tavcd_ctrl.begin_sample()
                        alpha_controller = tavcd_ctrl
                    logits_processors.append(VCDLogitsProcessor(
                        model=model,
                        neg_inputs=neg_inputs,
                        cd_alpha=args.cd_alpha,
                        cd_beta=args.cd_beta,
                        alpha_controller=alpha_controller,
                        topk=args.mlp_topk,
                        greedy=args.greedy,
                    ))
                elif args.cd_method == "icd":
                    neg_inputs = _build_icd_neg_inputs(
                        tokenizer, spec, args.icd_prefix,
                        num_image_token, max_tiles=args.max_tiles,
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
                out_ids = model.generate(**pos_inputs, **gen_kwargs)

            caption = _decode_output(out_ids, tokenizer, prompt_len)
            caption = sanitize_caption(caption)

            if is_degenerate_caption(caption):
                log.warning("question_id=%s degenerate output, new_tokens=%d",
                            qid, out_ids.shape[1] - prompt_len)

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
    p = argparse.ArgumentParser(description="InternVL2-2B inference with VCD/LGVCD/ICD/TAVCD")
    p.add_argument("--model-path", default="OpenGVLab/InternVL2-2B")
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
    p.add_argument("--load-in-4bit",   action="store_true", default=False)
    p.add_argument("--seed",           type=int, default=42)
    p.add_argument(
        "--max-tiles",
        type=int,
        default=6,
        help="Max dynamic-resolution tiles per image (default: 6, ~6×448² = ~1.2M pixels).",
    )

    p.add_argument("--use-cd",    action="store_true", default=False)
    p.add_argument(
        "--cd-method",
        choices=["vcd", "lgvcd", "icd", "tavcd"],
        default="vcd",
    )
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--cd-alpha",   type=float, default=0.5)
    p.add_argument("--cd-beta",    type=float, default=0.1)
    p.add_argument(
        "--icd-prefix",
        type=str,
        default=_ICD_DISTORT_PREFIX,
    )

    p.add_argument("--mlp-checkpoint", type=str, default=None,
                   help="LGVCD MLP checkpoint (relative to repo root).")
    p.add_argument("--mlp-stats",      type=str, default="checkpoints/lgvcd/qwen/feature_stats.json")
    p.add_argument("--mlp-device",     type=str, default=None)
    p.add_argument("--mlp-topk",       type=int, default=50)
    p.add_argument("--mlp-alpha-clip", type=float, default=0.6)

    p.add_argument("--tavcd-checkpoint", type=str, default=None,
                   help="TAVCD AlphaMLP checkpoint (relative to repo root).")
    p.add_argument("--tavcd-topk",       type=int, default=32)

    return p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args()

    if args.use_cd and args.cd_method == "lgvcd" and not args.mlp_checkpoint:
        parser.error("--cd-method lgvcd requires --mlp-checkpoint")
    if args.use_cd and args.cd_method == "tavcd" and not args.tavcd_checkpoint:
        parser.error("--cd-method tavcd requires --tavcd-checkpoint")

    torch.manual_seed(args.seed)
    eval_model(args)
