#!/usr/bin/env python3
"""moondream2 inference — Regular / VCD / LGVCD / ICD.

Usage:
    python scripts/infer_moondream2.py --method all --image-dir /data/coco/val2014

    python scripts/infer_moondream2.py --method lgvcd \\
        --lgvcd-ckpt checkpoints/moondream2/best.pt \\
        --lgvcd-stats data/moondream2/feature_stats.json \\
        --image-dir /data/coco/val2014
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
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


def _sid_neg_emb(
    pos_emb: torch.Tensor,
    n_vision_tokens: int,
    suppress_ratio: float = 0.5,
) -> torch.Tensor:
    """SID: tạo neg embeddings bằng cách zero hóa vision tokens quan trọng nhất.

    moondream2 sequence layout: [BOS, vis_1, ..., vis_N, Q_1, ..., Q_M]
    → vision token positions: [1, 2, ..., N] (0-indexed trong pos_emb).

    Importance = L2 norm của mỗi vision token embedding.
    Top-suppress_ratio tokens (quan trọng nhất) bị zero hóa → amplify hallucination.
    """
    # Vision tokens ở vị trí 1..N (bỏ qua BOS ở vị trí 0)
    vision_embs = pos_emb[0, 1:1 + n_vision_tokens, :]  # (N, hidden)
    importance = vision_embs.norm(dim=-1)                 # (N,)

    n_suppress = max(1, int(n_vision_tokens * suppress_ratio))
    # local indices trong vùng vision tokens, chuyển sang global với offset +1 (BOS)
    local_idx = importance.topk(n_suppress).indices
    global_pos = local_idx + 1

    neg = pos_emb.clone()
    neg[0, global_pos, :] = 0.0
    return neg


# ── Model loading ─────────────────────────────────────────────────────────────

_MD_TRANSFORM = T.Compose([
    T.Resize((378, 378), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

MODEL_ID = "vikhyatk/moondream2"
MODEL_REVISION = "2024-08-26"


def load_model(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
        torch_dtype=torch.float16, device_map=device, low_cpu_mem_usage=True,
    ).eval()
    model_device = next(model.parameters()).device
    print(f"Loaded. device={model_device}")
    return model, tokenizer, model_device


def make_encode_fn(model, tokenizer, model_device, noise_step):
    def encode_clean(pil_img: Image.Image) -> torch.Tensor:
        with torch.no_grad():
            return model.encode_image(pil_img)

    def encode_noisy(pil_img: Image.Image) -> torch.Tensor:
        t = _MD_TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(model_device, torch.float16)
        noisy = add_diffusion_noise(t.float(), noise_step).to(torch.float16)
        with torch.no_grad():
            return model.vision_encoder(noisy)

    def build_embeds(img_feats: torch.Tensor, question: str) -> torch.Tensor:
        embed_fn = model.text_model.get_input_embeddings()
        q_ids = tokenizer(
            f"\n\nQuestion: {question}\n\nAnswer:",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(model_device)
        bos = embed_fn(torch.tensor([[tokenizer.bos_token_id]], device=model_device))
        q_e = embed_fn(q_ids)
        img = img_feats.unsqueeze(0) if img_feats.dim() == 2 else img_feats
        return torch.cat([bos, img.to(bos.dtype), q_e], dim=1)

    return encode_clean, encode_noisy, build_embeds


# ── Inference ─────────────────────────────────────────────────────────────────

def run_method(
    method: str,
    questions: list[dict],
    image_dir: Path,
    out_path: Path,
    *,
    model,
    tokenizer,
    model_device,
    encode_clean,
    encode_noisy,
    build_embeds,
    lgvcd_controller=None,
    question_text: str | None = None,
    icd_prefix: str = "Please describe the image inaccurately with incorrect object names. ",
    cd_alpha: float = 0.5,
    sid_suppress_ratio: float = 0.5,
    topk_apc: int = 50,
    max_new_tokens: int = 256,
) -> None:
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
            question = question_text or sample["text"]
            pil_img = Image.open(image_dir / sample["image"]).convert("RGB")

            pos_feats = encode_clean(pil_img)
            if method == "regular":
                neg_feats, neg_q = None, None
            elif method in ("vcd", "lgvcd"):
                neg_feats, neg_q = encode_noisy(pil_img), question
            elif method == "icd":
                neg_feats, neg_q = encode_clean(pil_img), icd_prefix + question
            else:  # sid — neg được build từ pos_emb sau khi có pos_feats
                neg_feats, neg_q = None, None

            pos_emb = build_embeds(pos_feats, question)

            if method == "sid":
                # Suppress top-50% important vision tokens trong pos_emb
                neg_emb = _sid_neg_emb(pos_emb, pos_feats.shape[0], sid_suppress_ratio)
            elif neg_feats is not None:
                neg_emb = build_embeds(neg_feats, neg_q)
            else:
                neg_emb = None

            if method == "lgvcd" and lgvcd_controller is not None:
                lgvcd_controller.begin_sample(max_steps_hint=max_new_tokens)

            with torch.no_grad():
                out_p0 = model.text_model(inputs_embeds=pos_emb, use_cache=True)
            past_p = out_p0.past_key_values
            pl = out_p0.logits[:, -1, :].float()

            if neg_emb is not None:
                with torch.no_grad():
                    out_n0 = model.text_model(inputs_embeds=neg_emb, use_cache=True)
                past_n = out_n0.past_key_values
                nl = out_n0.logits[:, -1, :].float()
            else:
                past_n = nl = None

            embed_fn = model.text_model.get_input_embeddings()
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

                ne = embed_fn(torch.tensor([[next_id]], device=model_device))
                with torch.no_grad():
                    op = model.text_model(inputs_embeds=ne, past_key_values=past_p, use_cache=True)
                pl = op.logits[:, -1, :].float()
                past_p = op.past_key_values
                if past_n is not None:
                    with torch.no_grad():
                        on = model.text_model(inputs_embeds=ne, past_key_values=past_n, use_cache=True)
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
    p = argparse.ArgumentParser(description="moondream2 inference for CHAIR eval")
    p.add_argument("--method", choices=METHODS_ALL + ["all"], default="all")
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--question-file", type=Path,
                   default=_ROOT / "eval_sets/n500/questions_500.jsonl")
    p.add_argument("--out-dir", type=Path,
                   default=_ROOT / "results/moondream2")
    p.add_argument("--lgvcd-ckpt", type=Path,
                   default=_ROOT / "checkpoints/moondream2/best.pt")
    p.add_argument("--lgvcd-stats", type=Path,
                   default=_ROOT / "data/moondream2/feature_stats.json")
    p.add_argument("--icd-prefix", type=str,
                   default="Please describe the image inaccurately with incorrect object names. ")
    p.add_argument("--cd-alpha", type=float, default=0.5)
    p.add_argument("--topk-apc", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--noise-step", type=int, default=500)
    p.add_argument("--sid-suppress-ratio", type=float, default=0.5,
                   help="SID: tỷ lệ vision tokens bị suppress (default 0.5 = top-50%%)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    methods = METHODS_ALL if args.method == "all" else [args.method]
    questions = [json.loads(l) for l in open(args.question_file, encoding="utf-8") if l.strip()]
    print(f"Questions: {len(questions)} from {args.question_file.name}")

    model, tokenizer, model_device = load_model(args.device)
    encode_clean, encode_noisy, build_embeds = make_encode_fn(
        model, tokenizer, model_device, args.noise_step
    )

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
            model=model, tokenizer=tokenizer, model_device=model_device,
            encode_clean=encode_clean, encode_noisy=encode_noisy, build_embeds=build_embeds,
            lgvcd_controller=lgvcd_controller,
            icd_prefix=args.icd_prefix, cd_alpha=args.cd_alpha,
            sid_suppress_ratio=args.sid_suppress_ratio,
            topk_apc=args.topk_apc, max_new_tokens=args.max_new_tokens,
        )

    print("\nAll done. Results in:", args.out_dir)


if __name__ == "__main__":
    main()
