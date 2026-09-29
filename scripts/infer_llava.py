#!/usr/bin/env python3
"""
LLaVA 1.5 7B inference with base VCD + optional per-step logit JSONL.

Default config targets int4 loading for local/Vast efficiency.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from extensions.logit_jsonl import LogitJsonlHook
from models.llava_v15 import (
    patch_llava_drop_pixel_after_prefill,
    patch_llava_prepare_inputs_for_generation_cd,
)
from scripts.image_paths import resolve_mscoco_image_path
from vcd_core import (
    add_diffusion_noise,
    evolve_vcd_sampling,
    is_degenerate_caption,
    sanitize_caption,
    set_min_new_tokens,
)
from vcd_core.generation_patch import patch_validate_model_kwargs

evolve_vcd_sampling()
patch_validate_model_kwargs()

_LOG = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sid_suppress_llava(model, pixel_values: torch.Tensor, suppress_ratio: float = 0.5) -> torch.Tensor:
    """SID negative embedding for LLaVA: suppress top-L2-norm visual tokens after projection."""
    cfg = model.config
    layer = cfg.vision_feature_layer
    strategy = getattr(cfg, "vision_feature_select_strategy", "default")

    with torch.no_grad():
        image_outputs = model.vision_tower(pixel_values, output_hidden_states=True)
        feat = image_outputs.hidden_states[layer]
        if strategy == "default":
            feat = feat[:, 1:]  # drop CLS token
        # Pass feat directly; don't cast to parameter dtype — int4 quantized projectors
        # store weights as uint8 internally but compute in float16 via bitsandbytes.
        projected = model.multi_modal_projector(feat)  # (1, N, hidden_dim)

    importance = projected[0].norm(dim=-1)  # (N,)
    n_suppress = max(1, int(projected.shape[1] * suppress_ratio))
    suppress_idx = importance.topk(n_suppress).indices
    neg = projected.clone()
    neg[0, suppress_idx, :] = 0.0
    return neg


def _build_prompt(question: str) -> str:
    return f"USER: <image>\n{question} Answer:\nASSISTANT:"


def _decode_pred(pred_ids: torch.Tensor, tokenizer, prompt_len: int) -> str:
    ids = pred_ids[prompt_len:].cpu().tolist()
    total_vocab = len(tokenizer)  # SP base + added tokens (e.g. <image> at 32000)
    ids = [i for i in ids if 0 <= i < total_vocab]
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def _load_gt_tokens(instances_file: str, tokenizer) -> dict[int, list]:
    image_gt_tokens: dict[int, list] = {}
    instances_base = os.path.dirname(os.path.expanduser(instances_file))
    instances_files = [
        os.path.join(instances_base, "instances_train2014.json"),
        os.path.join(instances_base, "instances_val2014.json"),
    ]

    image_gt_set: dict[int, set[str]] = defaultdict(set)
    cat_id_to_name: dict[int, str] = {}

    for inst_file in instances_files:
        if not os.path.exists(inst_file):
            _LOG.warning("instances JSON not found, skipping: %s", inst_file)
            continue
        _LOG.info("Loading GT objects from %s", inst_file)
        with open(inst_file, encoding="utf-8") as f:
            instances = json.load(f)
        cat_id_to_name.update({c["id"]: c["name"] for c in instances.get("categories", [])})
        for ann in instances.get("annotations", []):
            name = cat_id_to_name.get(ann["category_id"])
            if name:
                image_gt_set[int(ann["image_id"])].add(name)

    if not image_gt_set:
        return {}

    word_to_token_id: dict[str, int | None] = {}
    for words in image_gt_set.values():
        for word in words:
            if word not in word_to_token_id:
                try:
                    ids = tokenizer.encode(word, add_special_tokens=False)
                    word_to_token_id[word] = int(ids[0]) if ids else None
                except (ValueError, TypeError, RuntimeError) as exc:
                    _LOG.debug("encode failed for GT word=%r: %s", word, exc)
                    word_to_token_id[word] = None

    for imid, words in image_gt_set.items():
        image_gt_tokens[imid] = [
            [word_to_token_id[w], w]
            for w in sorted(words)
            if word_to_token_id.get(w) is not None
        ]

    _LOG.info("Loaded GT tokens for %d images.", len(image_gt_tokens))
    return image_gt_tokens


def _require_llava_imports() -> None:
    try:
        from transformers import (  # type: ignore
            AutoProcessor,
            BitsAndBytesConfig,
            GenerationConfig,
            LlavaForConditionalGeneration,
            set_seed,
        )
    except Exception as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "LLaVA inference requires transformers>=4.36 and bitsandbytes. "
            "Install with: pip install -r requirements-llava.txt"
        ) from exc
    return AutoProcessor, BitsAndBytesConfig, GenerationConfig, LlavaForConditionalGeneration, set_seed


def _first_param_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_ICD_DISTORT_PREFIX = (
    "Please describe the image inaccurately with incorrect object names. "
)


def eval_model(args: argparse.Namespace) -> None:
    (
        AutoProcessor,
        BitsAndBytesConfig,
        GenerationConfig,
        LlavaForConditionalGeneration,
        _,
    ) = _require_llava_imports()

    patch_llava_drop_pixel_after_prefill(LlavaForConditionalGeneration)
    patch_llava_prepare_inputs_for_generation_cd(LlavaForConditionalGeneration)

    model_path = os.path.expanduser(args.model_path)
    processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
    tokenizer = processor.tokenizer

    model_kwargs: dict = {
        "device_map": args.device_map,
        "low_cpu_mem_usage": True,
    }
    if getattr(args, "load_in_8bit", False):
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model_kwargs["quantization_config"] = bnb_config
    elif args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        **model_kwargs,
    ).eval()

    if getattr(model, "generation_config", None) is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)

    image_gt_tokens: dict[int, list] = {}
    if args.instances_file:
        image_gt_tokens = _load_gt_tokens(args.instances_file, tokenizer)

    # MaskCD controller: hooks registered once, activate/deactivate per neg branch
    maskcd_ctrl = None
    if args.use_cd and args.cd_method == "maskcd":
        from baselines.maskcd import MaskCDController
        maskcd_ctrl = MaskCDController(model, heads_json=args.maskcd_heads)
        _LOG.info("MaskCD controller ready.")

    # TAVCD controller: loaded once, begin_sample() called per image
    tavcd_ctrl = None
    if args.use_cd and args.tavcd_checkpoint and args.cd_method == "tavcd":
        from methods.tavcd.controller import TavcdController
        tavcd_ctrl = TavcdController(
            args.tavcd_checkpoint,
            topk=args.tavcd_topk,
            alpha_base=args.cd_alpha,
        )

    question_path = os.path.expanduser(args.question_file)
    questions = [json.loads(line) for line in open(question_path, encoding="utf-8")]
    if args.max_samples and args.max_samples < len(questions):
        questions = questions[: args.max_samples]
        _LOG.info("Using first %d questions (--max-samples).", args.max_samples)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(os.path.abspath(answers_file)), exist_ok=True)

    # Resume: collect already-processed question IDs from existing output.
    done_ids: set[int] = set()
    if args.resume and os.path.exists(answers_file):
        with open(answers_file, encoding="utf-8") as _rf:
            for _rl in _rf:
                try:
                    done_ids.add(json.loads(_rl)["question_id"])
                except Exception:
                    pass
        _LOG.info("Resume: %d/%d questions already done.", len(done_ids), len(questions))

    log_path = os.path.expanduser(args.log_jsonl) if args.log_jsonl else None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("", encoding="utf-8")

    device = _first_param_device(model)

    _file_mode = "a" if args.resume and done_ids else "w"
    with open(answers_file, _file_mode, encoding="utf-8") as ans_file:
        for sample_idx, line in enumerate(tqdm(questions), start=1):
            idx = line["question_id"]
            if idx in done_ids:
                continue
            image_file = line["image"]
            question = line["text"]
            image_path = resolve_mscoco_image_path(args.image_folder, image_file)

            prompt = _build_prompt(question)
            image = Image.open(image_path).convert("RGB")
            enc = processor(text=prompt, images=image, return_tensors="pt")

            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            pixel_values = enc["pixel_values"].to(device, dtype=torch.float16)
            prompt_len = input_ids.size(1)

            pixel_values_cd = (
                add_diffusion_noise(pixel_values, args.noise_step) if args.use_cd else None
            )

            gen_kwargs: dict = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                num_return_sequences=1,
                use_cache=args.use_cache,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=args.repetition_penalty,
            )
            if args.cache_implementation != "none":
                gen_kwargs["cache_implementation"] = args.cache_implementation

            if args.greedy:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p
                if args.top_k is not None:
                    gen_kwargs["top_k"] = args.top_k

            vcd_hooks = []
            alpha_controller = None
            if args.use_cd and args.mlp_checkpoint and args.cd_method in ("base", "lgvcd"):
                from methods.lgvcd.controller import build_controller as build_alpha_controller

                mlp_stats = _REPO_ROOT / args.mlp_stats
                mlp_ckpt = _REPO_ROOT / args.mlp_checkpoint
                mlp_device = args.mlp_device
                if mlp_device is None:
                    mlp_device = "cuda" if torch.cuda.is_available() else "cpu"
                alpha_controller = build_alpha_controller(
                    mlp_ckpt,
                    mlp_stats,
                    device=mlp_device,
                    topk=args.mlp_topk,
                    max_steps_hint=args.max_new_tokens,
                    gate_threshold=args.mlp_gate_threshold,
                    alpha_clip=args.mlp_alpha_clip,
                )
                alpha_controller.begin_sample(max_steps_hint=args.max_new_tokens)
                gen_kwargs["alpha_controller"] = alpha_controller

            if tavcd_ctrl is not None:
                tavcd_ctrl.begin_sample()
                gen_kwargs["alpha_controller"] = tavcd_ctrl

            if args.use_cd and log_path:
                hook = LogitJsonlHook(
                    path=log_path,
                    topk=args.log_topk,
                    batch_idx=0,
                    gt_token_ids=image_gt_tokens.get(idx, []),
                    tokenizer=tokenizer,
                    neg_topk_mode=args.neg_topk_mode,
                )
                hook.write_sample_start(idx)
                vcd_hooks.append(hook)

            if vcd_hooks:
                gen_kwargs["vcd_hooks"] = vcd_hooks

            set_min_new_tokens(args.min_new_tokens)
            _seed_everything(args.seed)
            if args.use_cd:
                if args.cd_method == "sid":
                    sid_neg_emb = _sid_suppress_llava(model, pixel_values, args.sid_suppress_ratio)
                    gen_kwargs["images_cd"] = pixel_values
                    gen_kwargs["sid_emb"] = sid_neg_emb
                    gen_kwargs["sid_module"] = model.multi_modal_projector
                elif args.cd_method != "icd":
                    gen_kwargs["images_cd"] = pixel_values_cd
                gen_kwargs["cd_alpha"] = args.cd_alpha
                gen_kwargs["cd_beta"] = args.cd_beta

            if maskcd_ctrl is not None:
                gen_kwargs["maskcd_controller"] = maskcd_ctrl

            if args.use_cd and args.cd_method == "icd":
                from baselines.icd import ICDState
                distort_prefix = args.icd_prefix
                distorted_prompt = (
                    f"USER: <image>\n{distort_prefix}{question} Answer:\nASSISTANT:"
                )
                icd_enc = processor(
                    text=distorted_prompt, images=image, return_tensors="pt"
                )
                gen_kwargs["icd_state"] = ICDState(
                    input_ids_icd=icd_enc["input_ids"].to(device),
                    attention_mask_icd=icd_enc["attention_mask"].to(device),
                    model_kwargs_base={
                        "pixel_values": pixel_values,
                        "use_cache": args.use_cache,
                    },
                )

            with torch.no_grad():
                pred = model.generate(**gen_kwargs)

            new_token_count = int(pred[0].shape[-1] - prompt_len)
            raw_text = _decode_pred(pred[0], tokenizer, prompt_len)
            text = sanitize_caption(raw_text)
            bad, reason = is_degenerate_caption(text)

            ans_file.write(
                json.dumps(
                    {
                        "question_id": idx,
                        "prompt": prompt,
                        "text": text,
                        "model_id": "llava-1.5-7b",
                        "image": image_file,
                        "metadata": {
                            "raw_text": raw_text if raw_text != text else None,
                            "degenerate": bad,
                            "degenerate_reason": reason if bad else None,
                            "new_tokens": new_token_count,
                            "first_new_token_id": (
                                int(pred[0][prompt_len].item()) if new_token_count > 0 else None
                            ),
                            "load_in_4bit": bool(args.load_in_4bit),
                            "mlp_alpha": (
                                alpha_controller.alpha_trace
                                if alpha_controller is not None
                                else None
                            ),
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            ans_file.flush()

            # Avoid progressive VRAM growth across samples on long runs.
            del enc, input_ids, attention_mask, pixel_values, pixel_values_cd, pred
            if torch.cuda.is_available() and args.empty_cache_every > 0:
                if sample_idx % args.empty_cache_every == 0:
                    torch.cuda.empty_cache()
            gc.collect()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LLaVA 1.5 inference (base VCD + optional JSONL log)")
    p.add_argument("--model-path", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--image-folder", default="MSCOCO_DATA/val2014")
    p.add_argument("--question-file", default="MSCOCO_DATA/mscoco_questions_500.jsonl")
    p.add_argument("--answers-file", default="outputs/llava15_answers.jsonl")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--min-new-tokens", type=int, default=128)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--resume", action="store_true", default=False,
                   help="Append to existing output, skipping already-processed question IDs.")
    p.add_argument("--greedy", action="store_true", default=False)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument(
        "--use-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable KV cache during generation (faster but higher VRAM).",
    )
    p.add_argument(
        "--cache-implementation",
        type=str,
        default="none",
        choices=["none", "offloaded", "offloaded_static", "static", "dynamic", "quantized"],
        help="KV cache backend for newer transformers (use offloaded when OOM).",
    )
    p.add_argument(
        "--empty-cache-every",
        type=int,
        default=1,
        help="Call torch.cuda.empty_cache() every N samples (0 to disable).",
    )
    p.add_argument("--device-map", default="auto", help="HF device_map for model loading.")
    p.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bitsandbytes int4 loading (recommended for 7B local/Vast).",
    )
    p.add_argument(
        "--load-in-8bit",
        action="store_true",
        default=False,
        help="Enable bitsandbytes int8 loading. Takes priority over --load-in-4bit if both set.",
    )
    p.add_argument(
        "--bnb-4bit-quant-type",
        type=str,
        default="nf4",
        choices=["nf4", "fp4"],
    )
    p.add_argument(
        "--bnb-4bit-use-double-quant",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p.add_argument("--use-cd", action="store_true", default=False)
    p.add_argument(
        "--cd-method",
        type=str,
        default="base",
        choices=["base", "lgvcd", "icd", "tavcd", "maskcd", "sid"],
        help="Contrastive decoding variant: base=VCD, lgvcd=LGVCD, icd=ICD, tavcd=TAVCD, maskcd=MaskCD, sid=SID.",
    )
    p.add_argument("--maskcd-heads", type=str, default=None,
                   help="Path to image heads JSON for MaskCD (profile_llava_image_heads.py).")
    p.add_argument("--sid-suppress-ratio", type=float, default=0.5,
                   help="Fraction of visual tokens to zero-out for SID negative branch.")
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--cd-alpha", type=float, default=0.5)
    p.add_argument("--cd-beta", type=float, default=0.1)
    p.add_argument(
        "--icd-prefix",
        type=str,
        default=_ICD_DISTORT_PREFIX,
        help="Distorted instruction prefix for ICD negative branch.",
    )

    p.add_argument("--mlp-checkpoint", type=str, default=None,
                   help="LGVCD MLP checkpoint path (relative to repo root).")
    p.add_argument("--mlp-stats", type=str, default="data/llava/feature_stats.json")
    p.add_argument("--tavcd-checkpoint", type=str, default=None,
                   help="TAVCD AlphaMLP checkpoint path (full path).")
    p.add_argument("--tavcd-topk", type=int, default=32)
    p.add_argument("--mlp-device", type=str, default=None)
    p.add_argument("--mlp-topk", type=int, default=50)
    p.add_argument("--mlp-gate-threshold", type=float, default=None)
    p.add_argument("--mlp-alpha-clip", type=float, default=None)

    p.add_argument(
        "--log-jsonl",
        type=str,
        default=None,
        help="Per-step VCD logit JSONL (requires --use-cd).",
    )
    p.add_argument("--log-topk", type=int, default=50)
    p.add_argument(
        "--neg-topk-mode",
        type=str,
        default="independent",
        choices=["align_pos", "independent"],
        help="For neg branch top-k: align_pos (Qwen-style) or independent (LLaVA target).",
    )
    p.add_argument(
        "--instances-file",
        type=str,
        default=None,
        help="COCO instances JSON dir parent for GT token tracking in JSONL.",
    )
    return p


if __name__ == "__main__":
    _configure_logging()
    parser = _build_parser()
    cli_args = parser.parse_args()
    if cli_args.log_jsonl and not cli_args.use_cd:
        parser.error("--log-jsonl requires --use-cd")
    if cli_args.mlp_checkpoint and not cli_args.use_cd:
        parser.error("--mlp-checkpoint requires --use-cd")
    if cli_args.tavcd_checkpoint and not cli_args.use_cd:
        parser.error("--tavcd-checkpoint requires --use-cd")
    if cli_args.cd_method == "icd" and not cli_args.use_cd:
        parser.error("--cd-method icd requires --use-cd")
    if cli_args.cd_method == "tavcd" and not cli_args.tavcd_checkpoint:
        parser.error("--cd-method tavcd requires --tavcd-checkpoint")
    if cli_args.cd_method == "maskcd" and not cli_args.maskcd_heads:
        parser.error("--cd-method maskcd requires --maskcd-heads")
    _seed_everything(cli_args.seed)
    eval_model(cli_args)
