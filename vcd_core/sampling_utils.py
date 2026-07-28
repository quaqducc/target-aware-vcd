"""Helpers for robust VCD sampling (min_new_tokens, safe multinomial)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import torch
from torch import nn


def zscore_row(row: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, float]:
    """Z-score normalize một feature dict dùng stats từ feature_stats.json.

    Chuẩn hóa feature về N(0,1) trước khi đưa vào MLP — cần thiết vì
    các feature có scale khác nhau (H ∈ [0,4], rank ∈ [0,50], v.v.).

    Hỗ trợ hai định dạng stats:
      • Dict format (chuẩn, lưu bởi extract_features.py):
            {"mean": {"H_pos": 1.8, ...}, "std": {"H_pos": 0.95, ...}}
        → trả về {key + "_z": value} (thêm hậu tố _z để match z_columns)
      • Array format (legacy):
            {"columns": [...], "mean": [...], "std": [...]}
        → trả về {key + "_z": value}
      • Dict-of-dict format (cũ hơn):
            {"feature_name": {"mean": ..., "std": ...}}
        → trả về {key: value} (không thêm _z)
    """
    result: Dict[str, float] = {}

    if "mean" in stats and isinstance(stats["mean"], dict):
        # Định dạng chuẩn: mean và std là dict key→value
        means_d: dict = stats["mean"]
        stds_d:  dict = stats["std"]
        for key, val in row.items():
            m   = float(means_d.get(key, 0.0))
            std = float(stds_d.get(key, 1.0)) or 1.0   # tránh chia 0
            result[f"{key}_z"] = (float(val) - m) / std

    elif "columns" in stats and isinstance(stats.get("mean"), list):
        # Định dạng array: columns là list tên, mean/std là list số
        col_idx: Dict[str, int] = {c: i for i, c in enumerate(stats["columns"])}
        means_l: list = stats["mean"]
        stds_l:  list = stats["std"]
        for key, val in row.items():
            idx = col_idx.get(key)
            if idx is not None:
                m   = float(means_l[idx])
                std = float(stds_l[idx]) or 1.0
                result[f"{key}_z"] = (float(val) - m) / std
            else:
                result[f"{key}_z"] = float(val)

    else:
        # Legacy: mỗi feature là dict {"mean": ..., "std": ...}
        for key, val in row.items():
            s    = stats.get(key, {})
            mean = float(s.get("mean", 0.0))
            std  = float(s.get("std",  1.0)) or 1.0
            result[key] = (float(val) - mean) / std

    return result


def extract_step_features(
    step_dict: Dict[str, Any],
    *,
    step_index: int,
    n_steps: int,
    prior_delta_h: List[float],
    prior_kl: List[float],
    momentum_k: int = 5,
) -> Dict[str, float]:
    """Tính 13 feature online tại inference time (mirror của pipeline offline).

    Được gọi tại mỗi bước decode để chuẩn bị input cho LGVCD MLP.
    Output dict có 13 key tương ứng với 13 cột trong feature_stats.json.

    Args:
        step_dict:     output của _topk_step_dict — chứa top-k logit pos/neg.
        step_index:    chỉ số bước decode (0-based).
        n_steps:       ước tính tổng bước (dùng tính rel_position).
        prior_delta_h: lịch sử delta_H các bước trước (dùng tính momentum).
        prior_kl:      lịch sử KL các bước trước.
        momentum_k:    cửa sổ trượt cho momentum features.
    """
    import math

    # Giải nén step_dict
    chosen_id  = int(step_dict["chosen_token_id"])
    pos_ids    = step_dict["pos_topk"]["token_ids"]    # list[int], len=k
    pos_logits = step_dict["pos_topk"]["logits"]       # list[float], len=k
    neg_logits = step_dict["neg_topk"]["logits"]       # list[float], len=k, cùng vị trí pos

    k = len(pos_logits)

    # ── Softmax trên top-k ───────────────────────────────────────────────────
    # Tính xác suất gần đúng trên top-k thay vì toàn vocab để tiết kiệm bộ nhớ
    def _softmax(logits: list) -> list:
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps) or 1.0
        return [e / s for e in exps]

    p_pos = _softmax(pos_logits)
    p_neg = _softmax(neg_logits)

    # ── Entropy: H = -Σ p log p ──────────────────────────────────────────────
    # H_pos cao → pos branch không chắc chắn → nguy cơ hallucination cao hơn
    H_pos   = -sum(p * math.log(p + 1e-10) for p in p_pos)
    H_neg   = -sum(p * math.log(p + 1e-10) for p in p_neg)

    # delta_H = H_pos - H_neg: nếu dương → pos "loạn" hơn neg → CD nên mạnh hơn
    delta_H = H_pos - H_neg

    # ── KL divergence: KL(pos || neg) ────────────────────────────────────────
    # Đo khoảng cách giữa hai phân phối — lớn → hai branch bất đồng nhiều
    KL = sum(p * math.log((p + 1e-10) / (q + 1e-10)) for p, q in zip(p_pos, p_neg))

    # ── Xác suất max ─────────────────────────────────────────────────────────
    p_pos_max = max(p_pos)                 # độ tự tin của pos branch
    p_neg_max = p_neg[0]                   # xác suất neg tại token top-1 của pos

    # ── Logit gap top-1 vs top-2 của pos ─────────────────────────────────────
    # Gap lớn → pos rất confident về token đứng đầu
    top1_logit_gap = float(pos_logits[0] - pos_logits[1]) if k > 1 else 0.0

    # ── Rank của chosen token trong hai branch ───────────────────────────────
    # rank_chosen_pos: vị trí token được chọn trong top-k của pos (thường = 0 nếu greedy)
    try:
        rank_chosen_pos = pos_ids.index(chosen_id)
    except ValueError:
        rank_chosen_pos = k   # không nằm trong top-k

    # rank_chosen_neg: rank của cùng vị trí đó khi sắp xếp theo neg logit
    # Nếu neg cũng xếp hạng token này cao → hai branch đồng thuận → ít hallucination
    neg_order = sorted(range(k), key=lambda i: neg_logits[i], reverse=True)
    try:
        rank_chosen_neg = neg_order.index(rank_chosen_pos)
    except ValueError:
        rank_chosen_neg = k

    # rank_gap > 0: neg xếp token này thấp hơn pos → divergence signal
    rank_gap = float(rank_chosen_neg - rank_chosen_pos)

    # ── Momentum: trung bình trượt k bước gần nhất ───────────────────────────
    # Cho model thấy xu hướng gần đây của delta_H và KL
    window_dh = prior_delta_h[-momentum_k:] if prior_delta_h else []
    window_kl = prior_kl[-momentum_k:]      if prior_kl      else []
    momentum_delta_H = sum(window_dh) / len(window_dh) if window_dh else 0.0
    momentum_KL      = sum(window_kl) / len(window_kl) if window_kl else 0.0

    # ── Vị trí tương đối trong caption ──────────────────────────────────────
    # rel_position ≈ 0: đầu caption; ≈ 1: cuối caption
    # Object onset thường xảy ra ở đầu–giữa caption
    rel_position = float(step_index) / float(n_steps) if n_steps > 0 else 0.0

    # Trả về 13 feature (thứ tự phải khớp với feature_stats.json)
    return {
        "H_pos":            H_pos,
        "H_neg":            H_neg,
        "delta_H":          delta_H,
        "KL":               KL,
        "p_pos_max":        p_pos_max,
        "p_neg_max":        p_neg_max,
        "top1_logit_gap":   top1_logit_gap,
        "rank_chosen_pos":  float(rank_chosen_pos),
        "rank_chosen_neg":  float(rank_chosen_neg),
        "rank_gap":         rank_gap,
        "momentum_delta_H": momentum_delta_H,
        "momentum_KL":      momentum_KL,
        "rel_position":     rel_position,
    }


# ---------------------------------------------------------------------------
# min_new_tokens helpers (tránh EOS quá sớm)
# ---------------------------------------------------------------------------

# transformers 4.31 không truyền min_new_tokens vào monkey-patched sample()
# → dùng global state để truyền qua
_MIN_NEW_TOKENS: int = 0


def set_min_new_tokens(n: int) -> None:
    """Đặt số token tối thiểu trước khi cho phép sinh EOS/pad. Gọi trước mỗi generate()."""
    global _MIN_NEW_TOKENS
    _MIN_NEW_TOKENS = int(n) if n else 0


def get_min_new_tokens() -> int:
    return _MIN_NEW_TOKENS


def token_ids_to_block_early_stop(
    eos_token_id: Optional[Union[int, Sequence[int]]],
    pad_token_id: Optional[int],
) -> List[int]:
    """Tập hợp token id cần chặn khi chưa đạt min_new_tokens."""
    blocked: List[int] = []
    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            blocked.append(eos_token_id)
        else:
            blocked.extend(int(x) for x in eos_token_id)
    if pad_token_id is not None:
        blocked.append(int(pad_token_id))
    return list(dict.fromkeys(blocked))   # loại trùng, giữ thứ tự


def apply_min_new_tokens_mask(
    scores: torch.Tensor,
    *,
    generated_len: int,
    initial_len: int,
    min_new_tokens: int,
    blocked_token_ids: Iterable[int],
) -> torch.Tensor:
    """Chặn EOS/pad (và các token dừng) cho đến khi đủ min_new_tokens."""
    if min_new_tokens <= 0:
        return scores
    if generated_len - initial_len >= min_new_tokens:
        return scores
    out = scores.clone()
    for tid in blocked_token_ids:
        if 0 <= tid < out.shape[-1]:
            out[:, tid] = -float("inf")   # loại token này khỏi vùng có thể chọn
    return out


def sample_next_tokens(
    scores: torch.Tensor,
    *,
    fallback_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Multinomial sample với fallback khi VCD/APC tạo ra phân phối suy biến.

    APC có thể set toàn bộ vocab về -inf nếu không có token nào vượt cutoff.
    Fallback về pos scores gốc để tránh NaN / lỗi multinomial.
    """
    probs = nn.functional.softmax(scores, dim=-1)

    # Phát hiện phân phối suy biến: NaN, Inf, hoặc tổng xác suất quá nhỏ
    degenerate = (
        ~torch.isfinite(probs).all(dim=-1)
        | (probs.sum(dim=-1) < 1e-8)
        | torch.isnan(probs).any(dim=-1)
    )

    if degenerate.any():
        # Fallback về pos scores gốc (trước CD) nếu có, hoặc dùng chính scores
        fb = fallback_scores if fallback_scores is not None else scores
        fb_probs = nn.functional.softmax(fb, dim=-1)
        safe_probs = probs.clone()
        for b in range(scores.shape[0]):
            if degenerate[b]:
                if torch.isfinite(fb_probs[b]).all() and fb_probs[b].sum() > 1e-8:
                    safe_probs[b] = fb_probs[b]
                else:
                    # Worst case: one-hot tại argmax của fallback
                    safe_probs[b] = torch.zeros_like(fb_probs[b])
                    safe_probs[b, fb[b].argmax()] = 1.0
        probs = safe_probs

    return torch.multinomial(probs, num_samples=1).squeeze(1)
