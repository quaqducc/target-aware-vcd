#!/usr/bin/env python3
"""Tính exact geometric C³ violation rate từ raw logit JSONL.

Định nghĩa (continuous, không giới hạn grid):
  Tại bước hallu-onset, h = chosen_token (hallucinated).
  D(v) = ell_+(v) - ell_-(v)  (CD gap của token v)
  C³ violated iff D(h) >= D(g) cho MỌI g ≠ h trong top-K
  ⟺ h có CD gap lớn nhất trong top-K
  ⟺ không có α > 0 nào có thể làm h rời rank-1

Xử lý 3 format JSONL:
  - qwen_chat: {"sample_start": True, "question_id": N} header; pos/neg aligned; có chosen_token_logits
  - qwen2vl2b: như qwen_chat header; pos/neg aligned; KHÔNG có chosen_token_logits
  - llava/qwen_log: {"question_id": N} header (no sample_start); pos/neg KHÁC order (dict lookup); có chosen_token_logits

Kết quả báo cáo 2 rate:
  - c3_rate_confirmed_pct : chỉ tính bước có đủ dữ liệu neg cho mọi competitor
  - c3_rate_lower_pct     : conservative (partial → not violated)
  - c3_rate_upper_pct     : optimistic (partial → violated)

Usage:
    python scripts/compute_c3_violation.py --model qwen_chat \\
        --logits data/qwen_chat/qwen_chat_logits_combined.jsonl \\
        --labels data/qwen_chat/labels.parquet

    python scripts/compute_c3_violation.py --model llava \\
        --logits "D:/HUST/Thesis/VCD/Logit Logs Ver 2/llava_vcd_logits.jsonl" \\
        --labels data/llava/labels.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",  required=True)
    p.add_argument("--logits", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out",    type=Path, default=None)
    return p.parse_args()


def _load_hallu_onset_index(labels_path: Path) -> set[tuple[int, int]]:
    """(question_id, step_index) của các bước hallu-onset."""
    df = pd.read_parquet(labels_path)
    mask = (df["step_type"] == "object_onset") & (df["chair_hallu"] == True)
    rows = df[mask][["question_id", "step_index"]]
    return set(zip(rows["question_id"].tolist(), rows["step_index"].tolist()))


def _is_header_row(row: dict) -> tuple[bool, int | None]:
    """True nếu là dòng phân cách câu hỏi; trả về question_id."""
    # Format 1: {"sample_start": True, "question_id": N}
    if row.get("sample_start"):
        return True, int(row["question_id"])
    # Format 2: {"question_id": N} chỉ có 1 key (hoặc không có "step")
    if "step" not in row and "question_id" in row:
        return True, int(row["question_id"])
    return False, None


def _c3_check(step_row: dict, chosen_id: int) -> tuple[bool, bool]:
    """Trả về (violated, is_complete).

    violated    : True nếu D(h) >= D(g) với tất cả g đã kiểm tra.
    is_complete : True nếu tất cả competitor trong pos_topk đều có neg logit.

    Logic:
    - Với pos/neg aligned (cùng token_ids, cùng thứ tự) → dùng positional index.
    - Với pos/neg không aligned → build neg dict; competitor thiếu → incomplete.
    - D(h) lấy từ chosen_token_logits nếu có, fallback tìm trong pos_topk.
    """
    pos_ids    = step_row["pos_topk"]["token_ids"]
    pos_logits = step_row["pos_topk"]["logits"]
    neg_ids    = step_row["neg_topk"]["token_ids"]
    neg_logits = step_row["neg_topk"]["logits"]

    aligned = (pos_ids == neg_ids)
    neg_dict: dict[int, float] = {} if aligned else dict(zip(neg_ids, neg_logits))

    # --- D(h) ---
    if "chosen_token_logits" in step_row:
        clg = step_row["chosen_token_logits"]
        D_h = clg["pos"] - clg["neg"]
    elif aligned:
        try:
            rank_h = pos_ids.index(chosen_id)
        except ValueError:
            return False, False  # chosen không trong top-K
        D_h = pos_logits[rank_h] - neg_logits[rank_h]
    else:
        try:
            rank_h = pos_ids.index(chosen_id)
        except ValueError:
            return False, False
        if chosen_id not in neg_dict:
            return False, False
        D_h = pos_logits[rank_h] - neg_dict[chosen_id]

    # --- Kiểm tra competitors ---
    # Lower bound cho competitor thiếu neg: D(g) > pos(g) - min_neg_topk
    min_neg_logit = min(neg_logits) if not aligned else None

    n_missing = 0
    for i, gid in enumerate(pos_ids):
        if gid == chosen_id:
            continue
        if aligned:
            D_g = pos_logits[i] - neg_logits[i]
        else:
            if gid not in neg_dict:
                # Lower bound: D(g) > pos(g) - min_neg_topk
                D_g_lower = pos_logits[i] - min_neg_logit
                if D_g_lower > D_h:
                    # Chắc chắn D(g) > D(h) → NOT violated
                    return False, False
                # Lower bound không đủ để loại → still missing
                n_missing += 1
                continue
            D_g = pos_logits[i] - neg_dict[gid]

        if D_g > D_h:
            return False, (n_missing == 0)  # có g tốt hơn → NOT violated

    is_complete = (n_missing == 0)
    return True, is_complete   # không tìm thấy g nào tốt hơn → violated


def main() -> int:
    args = _parse_args()
    out  = args.out or (_ROOT / "data" / args.model / "c3_violation.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{args.model}] Loading hallu-onset index...", flush=True)
    pending     = _load_hallu_onset_index(args.labels)
    total_hallu = len(pending)
    print(f"[{args.model}] {total_hallu:,} hallu-onset steps", flush=True)

    n_confirmed_violated = 0  # violated + complete
    n_partial_violated   = 0  # violated + incomplete (upper-bound contribution)
    n_not_violated       = 0  # not violated (at least one g > D(h))
    n_skipped_data       = 0  # chosen not in topk / header parse fail
    cur_qid: int | None  = None

    print(f"[{args.model}] Streaming {args.logits.name} ...", flush=True)
    with open(args.logits, encoding="utf-8") as fh:
        for raw in fh:
            row = json.loads(raw)
            is_hdr, qid = _is_header_row(row)
            if is_hdr:
                cur_qid = qid
                continue
            if cur_qid is None or "step" not in row:
                continue

            key = (cur_qid, int(row["step"]))
            if key not in pending:
                continue

            pending.discard(key)
            chosen_id = int(row["chosen_token_id"])
            violated, complete = _c3_check(row, chosen_id)

            if not violated:
                n_not_violated += 1
            elif complete:
                n_confirmed_violated += 1
            else:
                n_partial_violated += 1

            n_done = n_confirmed_violated + n_partial_violated + n_not_violated
            if n_done % 500 == 0:
                rate_lo = 100 * n_confirmed_violated / n_done
                rate_hi = 100 * (n_confirmed_violated + n_partial_violated) / n_done
                print(f"  done {n_done:,}/{total_hallu:,}  "
                      f"confirmed={n_confirmed_violated}  partial={n_partial_violated}  "
                      f"rate [{rate_lo:.1f}%–{rate_hi:.1f}%]", flush=True)

    n_skipped_jsonl = len(pending)
    n_total         = n_confirmed_violated + n_partial_violated + n_not_violated
    rate_confirmed  = 100 * n_confirmed_violated / (n_confirmed_violated + n_not_violated) if (n_confirmed_violated + n_not_violated) else float("nan")
    rate_lower      = 100 * n_confirmed_violated / n_total if n_total else float("nan")
    rate_upper      = 100 * (n_confirmed_violated + n_partial_violated) / n_total if n_total else float("nan")

    result = {
        "model":                  args.model,
        "total_hallu_onset":      total_hallu,
        "n_total_checked":        n_total,
        "n_skipped_no_jsonl":     n_skipped_jsonl,
        "n_skipped_bad_data":     n_skipped_data,
        "n_confirmed_violated":   n_confirmed_violated,
        "n_partial_violated":     n_partial_violated,
        "n_not_violated":         n_not_violated,
        "c3_rate_confirmed_pct":  round(rate_confirmed, 2),
        "c3_rate_lower_pct":      round(rate_lower, 2),
        "c3_rate_upper_pct":      round(rate_upper, 2),
        "definition": (
            "D(h) >= D(g) for ALL g in top-K [geometric C3]. "
            "confirmed: full data; partial: some neg logits missing (optimistic); "
            "lower/upper: conservative/optimistic bounds."
        ),
    }

    print(f"\n=== {args.model} C3 Geometric Violation ===")
    print(f"  hallu-onset        : {total_hallu:,}")
    print(f"  total checked      : {n_total:,}")
    print(f"  skipped (no JSONL) : {n_skipped_jsonl:,}")
    print(f"  confirmed violated : {n_confirmed_violated:,}")
    print(f"  partial violated   : {n_partial_violated:,}")
    print(f"  not violated       : {n_not_violated:,}")
    print(f"  C3 rate confirmed  : {rate_confirmed:.2f}%")
    print(f"  C3 rate lower      : {rate_lower:.2f}%")
    print(f"  C3 rate upper      : {rate_upper:.2f}%")

    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
