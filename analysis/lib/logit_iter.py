"""Iterate over VCD step-logit JSONL files, yielding one sample at a time."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def iter_logit_samples(logit_path: Path) -> Iterator[tuple[int, list[dict]]]:
    """Yield (question_id, steps) for each sample in a VCD step-logit JSONL.

    JSONL format (two interleaved record types):
      {"sample_start": true, "question_id": <int>}          ← sample header
      {"step": <int>, "chosen_token_id": <int>,              ← step record
       "pos_topk": {"token_ids": [...], "logits": [...]},
       "neg_topk": {"token_ids": [...], "logits": [...]},
       "chosen_token_str": "...", "cd_alpha": ..., ...}
    """
    current_qid: int | None = None
    current_steps: list[dict] = []

    with open(logit_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if obj.get("sample_start"):
                if current_qid is not None and current_steps:
                    yield current_qid, current_steps
                current_qid = int(obj["question_id"])
                current_steps = []
            else:
                current_steps.append(obj)

    if current_qid is not None and current_steps:
        yield current_qid, current_steps
