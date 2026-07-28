"""Qwen-VL stop / pad token ids for generation and min_new_tokens masking."""

from __future__ import annotations

from typing import List


def qwen_stop_token_ids(tokenizer) -> List[int]:
    """All token ids that should be treated as early-stop for Qwen-VL."""
    ids: List[int] = []
    for attr in ("eos_token_id", "eod_id", "im_end_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None:
            ids.append(int(tid))
    if getattr(tokenizer, "pad_token_id", None) is not None:
        ids.append(int(tokenizer.pad_token_id))
    return list(dict.fromkeys(ids))
