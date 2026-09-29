#!/usr/bin/env python3
"""
Qwen-VL inference with base VCD + optional per-step logit JSONL.

Thin script aligned with vcd_origin object_hallucination_vqa_qwenvl.py and
vcd-clean eval/infer_qwenvl.py (base VCD only — no MLP / MaskCD / ICD).

Examples:
    # Regular decoding
    python scripts/infer_qwen.py \\
        --model-path Qwen/Qwen-VL-Chat \\
        --image-folder MSCOCO_DATA/val2014 \\
        --question-file MSCOCO_DATA/mscoco_questions_500.jsonl \\
        --answers-file outputs/qwenvl_regular.jsonl

    # VCD + step logit JSONL
    python scripts/infer_qwen.py \\
        --use-cd --noise-step 500 --cd-alpha 0.5 --cd-beta 0.1 \\
        --log-jsonl outputs/vcd_steps.jsonl --log-topk 50 \\
        --instances-file eval_instances/instances_train2014.json \\
        ...

    # VCD + adaptive MLP alpha (server GPU)
    python scripts/infer_qwen.py \\
        --use-cd --noise-step 500 --cd-beta 0.1 \\
        --mlp-checkpoint checkpoints/variant_a/best.pt \\
        --mlp-stats data/feature_stats.json \\
        --log-jsonl outputs/vcd_mlp_steps.jsonl --log-topk 50 \\
        ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig, PreTrainedTokenizerBase, set_seed

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from extensions.logit_jsonl import LogitJsonlHook
from models.qwen_vl.modeling_qwen import QWenLMHeadModel
from vcd_core import (
    add_diffusion_noise,
    evolve_vcd_sampling,
    is_degenerate_caption,
    sanitize_caption,
    strip_instruction_echo,
    set_min_new_tokens,
)
from vcd_core.generation_patch import patch_validate_model_kwargs
from vcd_core.qwen_tokens import qwen_stop_token_ids
from scripts.image_paths import resolve_mscoco_image_path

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


def _sid_suppress_qwen(model, image_tensor: torch.Tensor, suppress_ratio: float = 0.5) -> torch.Tensor:
    """SID negative embedding for Qwen-VL: zero out most important visual tokens by L2 norm.

    Qwen-VL ViT output shape: (1, N, hidden_dim) where N = num visual patch tokens.
    Importance = L2 norm per token; top suppress_ratio fraction is zeroed.
    """
    with torch.no_grad():
        vis_emb = model.transformer.visual(image_tensor)  # (1, N, hidden_dim)
    importance = vis_emb[0].norm(dim=-1)  # (N,)
    n_suppress = max(1, int(vis_emb.shape[1] * suppress_ratio))
    suppress_idx = importance.topk(n_suppress).indices
    neg = vis_emb.clone()
    neg[0, suppress_idx, :] = 0.0
    return neg
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _decode_pred(pred_ids: torch.Tensor, tokenizer: PreTrainedTokenizerBase, prompt_len: int) -> str:
    return tokenizer.decode(
        pred_ids[prompt_len:].cpu(),
        skip_special_tokens=True,
    ).strip()


def _load_gt_tokens(
    instances_file: str,
    tokenizer: PreTrainedTokenizerBase,
) -> dict[int, list]:
    """Map image_id -> [[token_id, category_name], ...] from COCO instances JSON."""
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


def eval_model(args: argparse.Namespace) -> None:
    model_path = os.path.expanduser(args.model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        pad_id = (
            tokenizer.eod_id
            if hasattr(tokenizer, "eod_id") and tokenizer.eod_id is not None
            else tokenizer.eos_token_id
        )
        if pad_id is not None:
            tokenizer.pad_token_id = pad_id

    model = QWenLMHeadModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        low_cpu_mem_usage=False,
    ).cuda().eval()

    if getattr(model, "generation_config", None) is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)

    stop_token_ids = qwen_stop_token_ids(tokenizer)
    if hasattr(tokenizer, "eod_id") and tokenizer.eod_id is not None:
        # Qwen chat templates use eod as sequence end (align with vcd-clean practice).
        model.generation_config.eos_token_id = int(tokenizer.eod_id)

    # MaskCD: register hooks once on the model (before the per-image loop)
    _maskcd_ctrl = None
    if args.use_cd and args.cd_method == "maskcd":
        if not args.maskcd_heads:
            raise ValueError("--cd-method maskcd requires --maskcd-heads <path>")
        from baselines.maskcd import MaskCDController
        _maskcd_ctrl = MaskCDController(model, heads_json=args.maskcd_heads)
        _LOG.info("MaskCD controller initialised from %s", args.maskcd_heads)

    image_gt_tokens: dict[int, list] = {}
    if args.instances_file:
        image_gt_tokens = _load_gt_tokens(args.instances_file, tokenizer)

    question_path = os.path.expanduser(args.question_file)
    questions = [json.loads(line) for line in open(question_path, encoding="utf-8")]
    if args.max_samples and args.max_samples < len(questions):
        questions = questions[: args.max_samples]
        _LOG.info("Using first %d questions (--max-samples).", args.max_samples)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(os.path.abspath(answers_file)), exist_ok=True)

    log_path = os.path.expanduser(args.log_jsonl) if args.log_jsonl else None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("", encoding="utf-8")

    with open(answers_file, "w", encoding="utf-8") as ans_file:
        for line in tqdm(questions):
            idx = line["question_id"]
            image_file = line["image"]
            question = line["text"]

            image_path = resolve_mscoco_image_path(args.image_folder, image_file)
            prompt = "<img>{}</img>{} Answer:".format(image_path, question)
            input_ids = tokenizer([prompt], return_tensors="pt", padding="longest")
            prompt_len = input_ids.input_ids.size(1)

            image_tensor = Image.open(image_path).convert("RGB")
            image_tensor = (
                model.transformer.visual.image_transform(image_tensor)
                .unsqueeze(0)
                .to(model.device)
            )

            image_tensor_cd = (
                add_diffusion_noise(image_tensor, args.noise_step)
                if (args.use_cd and args.cd_method in ("base", "tavcd"))
                else None
            )

            gen_kwargs: dict = dict(
                input_ids=input_ids.input_ids.cuda(),
                attention_mask=input_ids.attention_mask.cuda(),
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                length_penalty=1,
                num_return_sequences=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_token_ids,
                repetition_penalty=args.repetition_penalty,
                images=image_tensor,
            )
            if args.no_repeat_ngram_size and args.no_repeat_ngram_size > 0:
                gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram_size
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
            if args.use_cd and args.mlp_checkpoint:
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

            tavcd_ctrl = None
            if args.use_cd and args.tavcd_checkpoint and args.cd_method == "tavcd":
                from methods.tavcd.controller import TavcdController
                tavcd_ctrl = TavcdController(
                    args.tavcd_checkpoint,
                    topk=args.tavcd_topk,
                    alpha_base=args.cd_alpha,
                )

            if args.use_cd and log_path:
                hook = LogitJsonlHook(
                    path=log_path,
                    topk=args.log_topk,
                    batch_idx=0,
                    gt_token_ids=image_gt_tokens.get(idx, []),
                    tokenizer=tokenizer,
                )
                hook.write_sample_start(idx)
                vcd_hooks.append(hook)

            if vcd_hooks:
                gen_kwargs["vcd_hooks"] = vcd_hooks

            # transformers 4.31 does not pass min_new_tokens into patched sample()
            set_min_new_tokens(args.min_new_tokens)

            _seed_everything(args.seed)
            if args.use_cd:
                gen_kwargs["cd_alpha"] = args.cd_alpha
                gen_kwargs["cd_beta"] = args.cd_beta
                if args.cd_method == "base":
                    gen_kwargs["images_cd"] = image_tensor_cd
                elif args.cd_method == "maskcd":
                    gen_kwargs["maskcd_controller"] = _maskcd_ctrl
                elif args.cd_method == "icd":
                    from baselines.icd import build_icd_state, ICDConfig
                    _icd_state = build_icd_state(
                        image_path=image_path,
                        question=question,
                        tokenizer=tokenizer,
                        model_kwargs_base=gen_kwargs,
                        cfg=ICDConfig(distort_prefix=args.icd_prefix, device=model.device),
                    )
                    gen_kwargs["icd_state"] = _icd_state
                elif args.cd_method == "tavcd":
                    gen_kwargs["images_cd"] = image_tensor_cd
                elif args.cd_method == "sid":
                    # SID: pre-compute suppressed visual embeddings; hook intercepts visual
                    # encoder on the first CD forward pass in sample.py.
                    sid_neg_emb = _sid_suppress_qwen(model, image_tensor, args.sid_suppress_ratio)
                    gen_kwargs["images_cd"] = image_tensor  # triggers CD branch; value unused
                    gen_kwargs["sid_emb"] = sid_neg_emb
                    gen_kwargs["sid_module"] = model.transformer.visual
                if alpha_controller is not None:
                    gen_kwargs["alpha_controller"] = alpha_controller
                if tavcd_ctrl is not None:
                    tavcd_ctrl.begin_sample()
                    gen_kwargs["alpha_controller"] = tavcd_ctrl

            pred = model.generate(**gen_kwargs)
            new_token_count = int(pred[0].shape[-1] - prompt_len)
            raw_text = _decode_pred(pred[0], tokenizer, prompt_len)
            text = strip_instruction_echo(raw_text, question)
            text = sanitize_caption(text)
            bad, reason = is_degenerate_caption(text)

            ans_file.write(
                json.dumps(
                    {
                        "question_id": idx,
                        "prompt": prompt,
                        "text": text,
                        "model_id": "qwen-vl",
                        "image": image_file,
                        "metadata": {
                            "raw_text": raw_text if raw_text != text else None,
                            "degenerate": bad,
                            "degenerate_reason": reason if bad else None,
                            "new_tokens": new_token_count,
                            "first_new_token_id": (
                                int(pred[0][prompt_len].item()) if new_token_count > 0 else None
                            ),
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
            if bad:
                _LOG.warning(
                    "question_id=%s degenerate output (%s), new_tokens=%d",
                    idx,
                    reason,
                    pred[0].shape[-1] - prompt_len,
                )
            ans_file.flush()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen-VL inference (base VCD + optional JSONL log)")
    p.add_argument("--model-path", default="Qwen/Qwen-VL-Chat")
    p.add_argument(
        "--image-folder",
        default="MSCOCO_DATA/val2014",
        help="Folder with COCO images (val2014 for mscoco_questions from val captions).",
    )
    p.add_argument("--question-file", default="MSCOCO_DATA/mscoco_questions_500.jsonl")
    p.add_argument("--answers-file", default="outputs/qwenvl_answers.jsonl")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument(
        "--min-new-tokens",
        type=int,
        default=128,
        help="Block EOS/pad until this many tokens (via set_min_new_tokens in sample).",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--greedy", action="store_true", default=False)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=3,
        help="0 to disable. Reduces repeated n-grams in captions.",
    )

    p.add_argument("--use-cd", action="store_true", default=False)
    p.add_argument(
        "--cd-method",
        choices=["base", "maskcd", "icd", "tavcd", "sid"],
        default="base",
        help=(
            "Contrastive decoding method: "
            "'base' = VCD noisy-image branch (default); "
            "'maskcd' = image-attention head masking (requires --maskcd-heads); "
            "'icd' = distorted-instruction branch; "
            "'tavcd' = token-adaptive VCD with AlphaMLP (requires --tavcd-checkpoint); "
            "'sid' = suppress top visual tokens by L2 norm (SID)."
        ),
    )
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument(
        "--sid-suppress-ratio",
        type=float,
        default=0.5,
        help="Fraction of visual tokens to suppress for SID (default 0.5).",
    )
    p.add_argument("--cd-alpha", type=float, default=0.5)
    p.add_argument("--cd-beta", type=float, default=0.1)
    p.add_argument(
        "--maskcd-heads",
        type=str,
        default=None,
        help="Path to image-head JSON for MaskCD (required when --cd-method maskcd).",
    )
    p.add_argument(
        "--icd-prefix",
        type=str,
        default="Please describe the image inaccurately with incorrect object names. ",
        help="Distorted instruction prefix for ICD negative branch.",
    )

    p.add_argument(
        "--log-jsonl",
        type=str,
        default=None,
        help="Per-step VCD logit JSONL (requires --use-cd).",
    )
    p.add_argument("--log-topk", type=int, default=50)
    p.add_argument(
        "--instances-file",
        type=str,
        default=None,
        help="COCO instances JSON dir parent for GT token tracking in JSONL.",
    )

    p.add_argument(
        "--mlp-checkpoint",
        type=str,
        default=None,
        help="Adaptive-α MLP checkpoint (checkpoints/variant_a/best.pt). Requires --use-cd.",
    )
    p.add_argument(
        "--tavcd-checkpoint",
        type=str,
        default=None,
        help="TAVCD AlphaMLP checkpoint path (full path).",
    )
    p.add_argument("--tavcd-topk", type=int, default=32)
    p.add_argument(
        "--mlp-stats",
        type=str,
        default="data/feature_stats.json",
        help="Feature mean/std JSON used to z-score MLP inputs.",
    )
    p.add_argument(
        "--mlp-device",
        type=str,
        default=None,
        help="Device for MLP inference (default: cuda if available else cpu).",
    )
    p.add_argument(
        "--mlp-topk",
        type=int,
        default=50,
        help="Top-k logits per branch when building online features for MLP.",
    )
    p.add_argument(
        "--mlp-gate-threshold",
        type=float,
        default=None,
        help="Optional hard gate threshold in runtime adapter (e.g., 0.7).",
    )
    p.add_argument(
        "--mlp-alpha-clip",
        type=float,
        default=None,
        help="Optional clamp for predicted alpha_t (e.g., 1.0 => [-1,1]).",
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
    if cli_args.cd_method == "maskcd" and not cli_args.maskcd_heads:
        parser.error("--cd-method maskcd requires --maskcd-heads")
    if cli_args.cd_method == "tavcd" and not cli_args.tavcd_checkpoint:
        parser.error("--cd-method tavcd requires --tavcd-checkpoint")
    if cli_args.cd_method != "base" and cli_args.mlp_checkpoint:
        parser.error("--mlp-checkpoint (LGVCD) is only compatible with --cd-method base")
    set_seed(cli_args.seed)
    eval_model(cli_args)
