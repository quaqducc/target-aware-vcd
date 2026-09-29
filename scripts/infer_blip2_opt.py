#!/usr/bin/env python3
"""BLIP-2 OPT-2.7B inference — Regular / VCD / LGVCD / ICD.

Usage:
    # Single method
    python scripts/infer_blip2_opt.py --method regular --image-dir /data/coco/val2014

    # All methods in one shot
    python scripts/infer_blip2_opt.py --method all --image-dir /data/coco/val2014

    # With LGVCD checkpoint
    python scripts/infer_blip2_opt.py --method lgvcd \\
        --lgvcd-ckpt checkpoints/blip2_opt/best.pt \\
        --lgvcd-stats data/blip2_opt/feature_stats.json \\
        --image-dir /data/coco/val2014
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

# ── Utilities ─────────────────────────────────────────────────────────────────

def add_diffusion_noise(image_tensor: torch.Tensor, noise_step: int) -> torch.Tensor:
    betas = torch.linspace(-6, 6, 1000)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas_prod = torch.cumprod(1 - betas, dim=0)
    a = torch.sqrt(alphas_prod[noise_step])
    b = torch.sqrt(1 - alphas_prod[noise_step])
    return a * image_tensor.clone() + b * torch.randn_like(image_tensor)


def vcd_apc(pos: torch.Tensor, neg: torch.Tensor, alpha: float, topk: int) -> torch.Tensor:
    cd = (1.0 + alpha) * pos - alpha * neg
    _, ids = torch.topk(pos, k=min(topk, pos.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, ids, cd.gather(-1, ids))
    return apc


def icd_apc(pos: torch.Tensor, neg: torch.Tensor, alpha: float, topk: int) -> torch.Tensor:
    cd = pos - alpha * neg
    _, ids = torch.topk(pos, k=min(topk, pos.size(-1)))
    apc = torch.full_like(cd, float("-inf"))
    apc.scatter_(-1, ids, cd.gather(-1, ids))
    return apc


def _sid_neg_emb(pos_emb: torch.Tensor, n_vision_tokens: int, suppress_ratio: float = 0.5) -> torch.Tensor:
    """SID: zero hóa Q-Former query tokens quan trọng nhất để amplify hallucination.

    BLIP-2 sequence layout: [q_1, ..., q_N, text_1, ..., text_M]
    → vision tokens ở positions [0, N) (không có BOS offset).

    Importance = L2 norm của mỗi query token embedding.
    """
    vision_embs = pos_emb[0, :n_vision_tokens, :]  # (N, hidden)
    importance = vision_embs.norm(dim=-1)            # (N,)
    n_suppress = max(1, int(n_vision_tokens * suppress_ratio))
    suppress_idx = importance.topk(n_suppress).indices
    neg = pos_emb.clone()
    neg[0, suppress_idx, :] = 0.0
    return neg


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(device: str):
    from transformers import (Blip2ForConditionalGeneration, Blip2Processor,
                              AutoImageProcessor, GPT2Tokenizer)
    model_id = "Salesforce/blip2-opt-2.7b"
    print(f"Loading {model_id} ...")
    image_processor = AutoImageProcessor.from_pretrained(model_id)
    tokenizer = GPT2Tokenizer.from_pretrained(model_id)
    processor = Blip2Processor(image_processor=image_processor, tokenizer=tokenizer)
    model = Blip2ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map=device,
    ).eval()
    lm = model.language_model
    model_device = next(model.parameters()).device
    print(f"Loaded. device={model_device}")
    return model, lm, processor, tokenizer, model_device


def make_encode_fn(model, processor, tokenizer, lm, model_device, noise_step):
    def get_img_embeds(pil_img: Image.Image, noisy: bool = False) -> torch.Tensor:
        px = processor(images=pil_img, return_tensors="pt")["pixel_values"].to(model_device, torch.float16)
        if noisy:
            px = add_diffusion_noise(px.float(), noise_step).to(px.dtype)
        with torch.no_grad():
            v = model.vision_model(pixel_values=px, return_dict=True)
            q = model.qformer(
                query_embeds=model.query_tokens.expand(1, -1, -1),
                encoder_hidden_states=v.last_hidden_state,
                return_dict=True,
            )
            return model.language_projection(q.last_hidden_state.to(model.language_projection.weight.dtype))

    def build_lm_inputs(img_emb: torch.Tensor, prompt: str):
        t_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model_device)
        t_emb = lm.get_input_embeddings()(t_ids)
        embeds = torch.cat([img_emb, t_emb], dim=1)
        mask = torch.ones(1, embeds.size(1), dtype=torch.long, device=model_device)
        return embeds, mask

    return get_img_embeds, build_lm_inputs


# ── Inference ─────────────────────────────────────────────────────────────────

def run_method(
    method: str,
    questions: list[dict],
    image_dir: Path,
    out_path: Path,
    *,
    lm,
    tokenizer,
    model_device,
    get_img_embeds,
    build_lm_inputs,
    lgvcd_controller=None,
    blip2_prompt: str = "Describe the image in detail:",
    icd_prompt: str = "Please describe the image inaccurately with incorrect object names:",
    cd_alpha: float = 0.5,
    sid_suppress_ratio: float = 0.5,
    topk_apc: int = 50,
    max_new_tokens: int = 256,
) -> None:
    # Resume from existing output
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
        print(f"[{method}] all {len(questions)} done — skipping.")
        return
    print(f"[{method}] {len(remaining)} samples (done={len(done_ids)}) ...")

    eos_id = tokenizer.eos_token_id
    fout = open(out_path, "a", encoding="utf-8")
    try:
        for sample in tqdm(remaining, desc=method, ncols=90):
            qid = int(sample["question_id"])
            pil_img = Image.open(image_dir / sample["image"]).convert("RGB")

            pos_img = get_img_embeds(pil_img, noisy=False)
            if method == "regular":
                neg_img, neg_prompt = None, None
            elif method in ("vcd", "lgvcd"):
                neg_img, neg_prompt = get_img_embeds(pil_img, noisy=True), blip2_prompt
            elif method == "icd":
                neg_img, neg_prompt = get_img_embeds(pil_img, noisy=False), icd_prompt
            else:  # sid — neg_emb build từ pos_emb sau
                neg_img, neg_prompt = None, None

            pos_emb, pos_attn = build_lm_inputs(pos_img, blip2_prompt)

            if method == "sid":
                # Suppress top-suppress_ratio Q-Former query tokens (positions [0, N))
                n_vis = pos_img.shape[1]  # 32 query tokens cho BLIP-2 OPT-2.7B
                neg_emb = _sid_neg_emb(pos_emb, n_vis, sid_suppress_ratio)
                neg_attn = pos_attn.clone()
            elif neg_img is not None:
                neg_emb, neg_attn = build_lm_inputs(neg_img, neg_prompt)
            else:
                neg_emb = neg_attn = None

            if method == "lgvcd" and lgvcd_controller is not None:
                lgvcd_controller.begin_sample(max_steps_hint=max_new_tokens)

            with torch.no_grad():
                out_p0 = lm(inputs_embeds=pos_emb, attention_mask=pos_attn, use_cache=True)
            past_p = out_p0.past_key_values
            pl = out_p0.logits[:, -1, :].float()
            pos_attn_len = pos_attn.size(1)

            if neg_emb is not None:
                with torch.no_grad():
                    out_n0 = lm(inputs_embeds=neg_emb, attention_mask=neg_attn, use_cache=True)
                past_n = out_n0.past_key_values
                nl = out_n0.logits[:, -1, :].float()
                neg_attn_len = neg_attn.size(1)
            else:
                past_n = nl = None
                neg_attn_len = 0

            embed_fn = lm.get_input_embeddings()
            gen_ids, alphas = [], []

            for step in range(max_new_tokens):
                if method == "regular":
                    next_id = int(pl.argmax(dim=-1).item())
                else:
                    if method == "lgvcd" and lgvcd_controller is not None:
                        alpha = lgvcd_controller.get_alpha(step, pl[0], nl[0])
                    else:
                        alpha = cd_alpha
                    alphas.append(alpha)
                    logits_cd = (icd_apc if method == "icd" else vcd_apc)(
                        pl[0], nl[0], alpha, topk_apc
                    )
                    next_id = int(logits_cd.argmax(dim=-1).item())
                    if method == "lgvcd" and lgvcd_controller is not None:
                        lgvcd_controller.commit_step_features(pl[0], nl[0], next_id)

                gen_ids.append(next_id)
                if next_id == eos_id:
                    break

                pos_attn_len += 1
                pos_mask = torch.ones(1, pos_attn_len, dtype=torch.long, device=model_device)
                ne = embed_fn(torch.tensor([[next_id]], device=model_device))
                with torch.no_grad():
                    op = lm(inputs_embeds=ne, attention_mask=pos_mask,
                            past_key_values=past_p, use_cache=True)
                pl = op.logits[:, -1, :].float()
                past_p = op.past_key_values
                if past_n is not None:
                    neg_attn_len += 1
                    neg_mask = torch.ones(1, neg_attn_len, dtype=torch.long, device=model_device)
                    with torch.no_grad():
                        on = lm(inputs_embeds=ne, attention_mask=neg_mask,
                                past_key_values=past_n, use_cache=True)
                    nl = on.logits[:, -1, :].float()
                    past_n = on.past_key_values

            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            rec = {"question_id": qid, "text": text}
            if alphas:
                rec["alpha_mean"] = round(sum(alphas) / len(alphas), 4)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
    finally:
        fout.close()
    print(f"[{method}] done → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="BLIP-2 OPT inference for CHAIR eval")
    p.add_argument("--method", choices=METHODS_ALL + ["all"], default="all")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--question-file", type=Path,
                   default=_ROOT / "eval_sets/n500/questions_500.jsonl")
    p.add_argument("--out-dir", type=Path,
                   default=_ROOT / "results/blip2_opt")
    p.add_argument("--lgvcd-ckpt", type=Path,
                   default=_ROOT / "checkpoints/blip2_opt/best.pt")
    p.add_argument("--lgvcd-stats", type=Path,
                   default=_ROOT / "data/blip2_opt/feature_stats.json")
    p.add_argument("--blip2-prompt", type=str,
                   default="Describe the image in detail:")
    p.add_argument("--icd-prompt", type=str,
                   default="Please describe the image inaccurately with incorrect object names:")
    p.add_argument("--cd-alpha", type=float, default=0.5)
    p.add_argument("--topk-apc", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--sid-suppress-ratio", type=float, default=0.5,
                   help="SID: tỷ lệ Q-Former query tokens bị suppress (default 0.5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    methods = METHODS_ALL if args.method == "all" else [args.method]

    questions = [json.loads(l) for l in open(args.question_file, encoding="utf-8") if l.strip()]
    print(f"Questions: {len(questions)} from {args.question_file.name}")

    model, lm, processor, tokenizer, model_device = load_model(args.device)
    get_img_embeds, build_lm_inputs = make_encode_fn(
        model, processor, tokenizer, lm, model_device, args.noise_step
    )

    # Load LGVCD controller only if needed
    lgvcd_controller = None
    if "lgvcd" in methods:
        if args.lgvcd_ckpt.is_file() and args.lgvcd_stats.is_file():
            from methods.lgvcd.controller import build_controller
            lgvcd_controller = build_controller(
                str(args.lgvcd_ckpt), str(args.lgvcd_stats),
                device=str(model_device), topk=args.topk_apc,
                max_steps_hint=args.max_new_tokens,
            )
            print(f"LGVCD controller loaded: {args.lgvcd_ckpt.name}")
        else:
            print(f"WARN: LGVCD checkpoint not found → skipping lgvcd")
            methods = [m for m in methods if m != "lgvcd"]

    for method in methods:
        out_path = args.out_dir / f"{method}.jsonl"
        run_method(
            method, questions, args.image_dir, out_path,
            lm=lm, tokenizer=tokenizer, model_device=model_device,
            get_img_embeds=get_img_embeds, build_lm_inputs=build_lm_inputs,
            lgvcd_controller=lgvcd_controller,
            blip2_prompt=args.blip2_prompt, icd_prompt=args.icd_prompt,
            cd_alpha=args.cd_alpha, sid_suppress_ratio=args.sid_suppress_ratio,
            topk_apc=args.topk_apc, max_new_tokens=args.max_new_tokens,
        )

    print("\nAll done. Results in:", args.out_dir)


if __name__ == "__main__":
    main()
